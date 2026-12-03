"""Чтение локальных исходных файлов ScamBench по manifest."""

import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath

import pandas as pd

from hybrid_scam_detection.data.constants import (
    CLASS_LABELS,
    COMMIT_HASH,
    DATASET_ID,
    SHA256,
)

RAW_MANIFEST_VERSION = 2


class DatasetReadError(ValueError):
    """Ошибка структуры локального снимка ScamBench."""


@dataclass(frozen=True)
class SourceFile:
    """Исходная таблица с путём и целевым классом."""

    path: PurePosixPath
    target: int
    frame: pd.DataFrame
    sha256: str


@dataclass(frozen=True)
class RawDataset:
    """Локальный снимок исходных таблиц одной ревизии."""

    dataset_id: str
    revision: str
    files: tuple[SourceFile, ...]
    manifest_sha256: str
    integrity_verified: bool = False


@dataclass(frozen=True)
class RawManifest:
    """Проверенные поля manifest и ожидаемые хеши, если они зафиксированы."""

    revision: str
    paths: list[PurePosixPath]
    csv_sha256: dict[str, str] | None
    sha256: str


def _manifest_paths(entries: object) -> list[PurePosixPath]:
    """Проверяет относительные пути из manifest."""
    if not isinstance(entries, list) or not entries:
        raise DatasetReadError("В manifest должен быть непустой список CSV.")

    paths = []

    for entry in entries:
        if not isinstance(entry, str) or "\\" in entry:
            raise DatasetReadError("Некорректный путь CSV в manifest.")

        path = PurePosixPath(entry)
        if (
            path.is_absolute()
            or len(path.parts) < 2
            or path.parts[0] not in CLASS_LABELS
            or path.suffix != ".csv"
            or ".." in path.parts
            or path.as_posix() != entry
        ):
            raise DatasetReadError("Некорректный путь CSV в manifest.")

        paths.append(path)

    if len(set(paths)) != len(paths):
        raise DatasetReadError("В manifest перечислены повторяющиеся пути CSV.")

    return paths


def _read_csv(
    root: Path, relative_path: PurePosixPath, expected_sha: str | None
) -> SourceFile:
    """Читает CSV как строки и проверяет целостность записей."""
    try:
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root):
            raise DatasetReadError("Путь CSV выходит за пределы снимка.")

        contents = path.read_bytes()
        actual_sha = sha256(contents).hexdigest()
        if expected_sha is not None and actual_sha != expected_sha:
            raise DatasetReadError("SHA-256 CSV не совпадает с manifest.")
        with StringIO(contents.decode("utf-8-sig"), newline="") as stream:
            records = csv.reader(stream, strict=True)
            columns = next(records, [])
            if (
                "description" not in columns
                or not all(column.strip() for column in columns)
                or len(set(columns)) != len(columns)
            ):
                raise DatasetReadError("Некорректный заголовок CSV.")

            rows = []

            for record_number, row in enumerate(records, start=2):
                if not row:
                    row = [""] * len(columns)

                if len(row) != len(columns):
                    raise DatasetReadError(
                        f"Неверное число полей в записи {record_number}."
                    )

                rows.append([value if value != "" else pd.NA for value in row])
    except (OSError, UnicodeError):
        raise DatasetReadError(f"Не удалось прочитать CSV {relative_path}.") from None
    except csv.Error:
        raise DatasetReadError(f"Некорректный CSV {relative_path}.") from None
    except DatasetReadError as error:
        raise DatasetReadError(f"{relative_path} — {error}") from None

    frame = pd.DataFrame(rows, columns=columns, dtype=pd.StringDtype())
    return SourceFile(
        relative_path,
        CLASS_LABELS[relative_path.parts[0]],
        frame,
        actual_sha,
    )


def read_raw_manifest(manifest_path: Path) -> RawManifest:
    """Читает исторический или версионированный manifest снимка."""
    try:
        contents = manifest_path.read_bytes()
        manifest = json.loads(contents.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DatasetReadError("Не удалось прочитать manifest JSON.") from None

    if not isinstance(manifest, dict) or manifest.get("dataset_id") != DATASET_ID:
        raise DatasetReadError("Manifest должен относиться к Shouninger/ScamBench.")

    revision = manifest.get("revision")
    if not isinstance(revision, str) or not COMMIT_HASH.fullmatch(revision):
        raise DatasetReadError("Manifest должен содержать полный SHA ревизии.")

    paths = _manifest_paths(manifest.get("files"))
    checksums = None
    if "format_version" in manifest or "csv_sha256" in manifest:
        version = manifest.get("format_version")
        if type(version) is not int or version != RAW_MANIFEST_VERSION:
            raise DatasetReadError("Неизвестная версия manifest исходного снимка.")
        checksums = manifest.get("csv_sha256")
        if (
            not isinstance(checksums, dict)
            or checksums.keys() != {path.as_posix() for path in paths}
            or any(
                not isinstance(value, str) or not SHA256.fullmatch(value)
                for value in checksums.values()
            )
        ):
            raise DatasetReadError(
                "Manifest должен содержать корректные SHA-256 всех CSV."
            )
    return RawManifest(revision, paths, checksums, sha256(contents).hexdigest())


def read_dataset(manifest_path: Path) -> RawDataset:
    """Читает перечисленные CSV и сверяет их с ожидаемыми хешами."""
    manifest_path = manifest_path.expanduser().resolve()
    manifest = read_raw_manifest(manifest_path)
    checksums = manifest.csv_sha256
    files = tuple(
        _read_csv(
            manifest_path.parent,
            path,
            checksums[path.as_posix()] if checksums is not None else None,
        )
        for path in manifest.paths
    )
    return RawDataset(
        DATASET_ID, manifest.revision, files, manifest.sha256, checksums is not None
    )
