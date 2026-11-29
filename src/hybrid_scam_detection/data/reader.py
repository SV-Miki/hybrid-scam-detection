"""Чтение локальных исходных файлов ScamBench по manifest."""

import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath

import pandas as pd

from hybrid_scam_detection.data.constants import CLASS_LABELS, COMMIT_HASH, DATASET_ID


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


def _read_csv(root: Path, relative_path: PurePosixPath) -> SourceFile:
    """Читает CSV как строки и проверяет целостность записей."""
    try:
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root):
            raise DatasetReadError("Путь CSV выходит за пределы снимка.")

        contents = path.read_bytes()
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
        sha256(contents).hexdigest(),
    )


def read_dataset(manifest_path: Path) -> RawDataset:
    """Загружает только CSV, перечисленные в локальном manifest."""
    manifest_path = manifest_path.expanduser().resolve()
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

    files = tuple(
        _read_csv(manifest_path.parent, path)
        for path in _manifest_paths(manifest.get("files"))
    )

    return RawDataset(DATASET_ID, revision, files, sha256(contents).hexdigest())
