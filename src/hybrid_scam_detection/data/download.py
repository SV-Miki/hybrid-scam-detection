"""Загрузка исходных CSV ScamBench с Hugging Face Hub."""

import argparse
import errno
import json
import sys
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from shutil import copyfile
from tempfile import TemporaryDirectory
from warnings import warn

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    HTTPError,
    LocalEntryNotFoundError,
    LocalTokenNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    XetDownloadError,
)

from hybrid_scam_detection.common.file_io import sha256_file
from hybrid_scam_detection.data.constants import (
    COMMIT_HASH,
    DATASET_FOLDERS,
    DATASET_ID,
    DATASET_REVISION,
    MANIFEST_NAME,
)
from hybrid_scam_detection.data.reader import (
    RAW_MANIFEST_VERSION,
    DatasetReadError,
    read_raw_manifest,
)

# Штатный локальный путь и закреплённый снимок.
DEFAULT_OUTPUT_DIR = Path("data/raw")
DEFAULT_REVISION = DATASET_REVISION


class DatasetDownloadError(Exception):
    """Ошибка загрузки датасета с сообщением для пользователя."""


def _hub_error_message(error: Exception) -> str:
    """Преобразует ошибку Hub в сообщение без деталей запроса."""
    if isinstance(error, LocalEntryNotFoundError) and isinstance(
        error.__cause__, HfHubHTTPError
    ):
        error = error.__cause__

    if isinstance(error, LocalTokenNotFoundError):
        return "Требуется локальная авторизация Hugging Face (hf auth login)."

    if isinstance(error, RevisionNotFoundError):
        return "Ревизия ScamBench не найдена. Проверьте значение --revision."

    if isinstance(error, GatedRepoError):
        return "Нет доступа к ScamBench. Проверьте разрешения аккаунта и токена."

    if isinstance(error, HfHubHTTPError):
        status = error.response.status_code

        if status == 401:
            return "Hugging Face отклонил авторизацию. Проверьте вход и доступ."

        if status == 403 or isinstance(error, RepositoryNotFoundError):
            return "ScamBench недоступен. Проверьте разрешения аккаунта и токена."

        return f"Hugging Face вернул ошибку HTTP {status}. Повторите попытку."

    return "Не удалось получить данные с Hugging Face. Проверьте сеть и режим офлайн."


def _expected_csv_files(filenames: list[str]) -> list[PurePosixPath]:
    """Отбирает CSV двух классов из списка файлов ревизии."""
    csv_files = []

    for folder in DATASET_FOLDERS:
        folder_files = [
            PurePosixPath(name)
            for name in filenames
            if fnmatchcase(name, f"{folder}/*.csv")
        ]
        if not folder_files:
            raise DatasetDownloadError(
                f"В ревизии отсутствуют CSV в каталоге {folder}/."
            )
        csv_files.extend(folder_files)

    if any(".." in path.parts or "\\" in path.as_posix() for path in csv_files):
        raise DatasetDownloadError("Hugging Face вернул некорректный путь к CSV.")

    return sorted(set(csv_files))


def _published_manifest(
    revision_dir: Path, revision: str, csv_files: list[PurePosixPath]
) -> Path | None:
    """Проверяет ранее опубликованную копию датасета."""
    if not revision_dir.exists() and not revision_dir.is_symlink():
        return None

    manifest_path = revision_dir / MANIFEST_NAME
    try:
        if revision_dir.is_symlink() or manifest_path.is_symlink():
            raise DatasetReadError(
                "Снимок или manifest является символической ссылкой."
            )
        manifest = read_raw_manifest(manifest_path)
        if manifest.revision != revision or manifest.paths != csv_files:
            raise DatasetReadError(
                "Ревизия или список файлов отличается от данных Hub."
            )
        checksums = manifest.csv_sha256
        for relative_path in csv_files:
            path = (revision_dir / relative_path).resolve()
            if not path.is_relative_to(revision_dir) or not path.is_file():
                raise DatasetReadError(f"Отсутствует CSV снимка {relative_path}.")
            if (
                checksums is not None
                and sha256_file(path) != checksums[relative_path.as_posix()]
            ):
                raise DatasetReadError(
                    f"SHA-256 CSV {relative_path} не совпадает с manifest."
                )
    except DatasetReadError as error:
        raise DatasetDownloadError(f"Локальный каталог ревизии — {error}") from None
    if checksums is None:
        warn("Исторический manifest не содержит ожидаемых SHA-256 CSV.", stacklevel=2)
    return manifest_path


def _publish_snapshot(
    snapshot_dir: Path,
    revision_dir: Path,
    revision: str,
    csv_files: list[PurePosixPath],
) -> Path:
    """Публикует полностью собранную ревизию одним переименованием."""
    if not all((snapshot_dir / path).is_file() for path in csv_files):
        raise DatasetDownloadError("В загруженном снимке отсутствуют ожидаемые CSV.")

    revision_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".scambench-", dir=revision_dir.parent) as temp_dir:
        staging_dir = Path(temp_dir)

        for path in csv_files:
            destination = staging_dir / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(snapshot_dir / path, destination)

        manifest = {
            "dataset_id": DATASET_ID,
            "revision": revision,
            "files": [path.as_posix() for path in csv_files],
            "format_version": RAW_MANIFEST_VERSION,
            "csv_sha256": {
                path.as_posix(): sha256_file(staging_dir / path) for path in csv_files
            },
        }
        (staging_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        try:
            staging_dir.rename(revision_dir)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # Другой процесс мог опубликовать тот же commit во время копирования.
            published = _published_manifest(revision_dir, revision, csv_files)
            if published is None:
                raise
            return published

    return revision_dir / MANIFEST_NAME


def download_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR, revision: str = DEFAULT_REVISION
) -> Path:
    """Загружает ревизию ScamBench и возвращает путь к её manifest."""
    if not revision.strip():
        raise DatasetDownloadError("Укажите непустое значение --revision.")

    try:
        dataset = HfApi().dataset_info(
            DATASET_ID, revision=revision, expand=["sha", "siblings"], token=True
        )
        commit_hash = dataset.sha
        if commit_hash is None or not COMMIT_HASH.fullmatch(commit_hash):
            raise DatasetDownloadError("Hub не вернул полный commit hash ревизии.")

        if COMMIT_HASH.fullmatch(revision) and commit_hash != revision:
            raise DatasetDownloadError(
                "Hub вернул другой commit hash для этой ревизии."
            )

        csv_files = _expected_csv_files(
            [sibling.rfilename for sibling in dataset.siblings or []]
        )
        revision_dir = output_dir.expanduser().resolve() / commit_hash
        published = _published_manifest(revision_dir, commit_hash, csv_files)
        if published is not None:
            return published

        snapshot_dir = Path(
            snapshot_download(
                DATASET_ID,
                repo_type="dataset",
                revision=commit_hash,
                allow_patterns=[f"{folder}/*.csv" for folder in DATASET_FOLDERS],
                token=True,
            )
        )

        return _publish_snapshot(snapshot_dir, revision_dir, commit_hash, csv_files)
    except (
        HTTPError,
        LocalEntryNotFoundError,
        LocalTokenNotFoundError,
        OfflineModeIsEnabled,
        XetDownloadError,
    ) as error:
        raise DatasetDownloadError(_hub_error_message(error)) from None
    except OSError:
        raise DatasetDownloadError(
            "Не удалось прочитать или сохранить файлы. Проверьте пути, права и диск."
        ) from None


def main(argv: list[str] | None = None) -> int:
    """Обрабатывает аргументы командной строки и запускает загрузку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Каталог для ревизий (по умолчанию %(default)s).",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="Ветка, тег или commit hash (по умолчанию %(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        manifest_path = download_dataset(args.output_dir, args.revision)
    except DatasetDownloadError as error:
        print(f"Ошибка загрузки ScamBench. {error}", file=sys.stderr)
        return 1

    print(f"ScamBench готов. Manifest — {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
