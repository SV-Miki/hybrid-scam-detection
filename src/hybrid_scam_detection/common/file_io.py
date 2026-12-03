"""Файловые операции с фиксированным форматом сериализации."""

import csv
import json
from collections.abc import Iterable, Mapping
from hashlib import file_digest
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Вычисляет SHA-256 файла потоково, без загрузки в память."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_csv(
    path: Path, columns: tuple[str, ...], rows: Iterable[Mapping[str, object]]
) -> None:
    """Записывает CSV в UTF-8 с заданной схемой и без преобразования переносов."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def format_json(data: dict[str, Any]) -> str:
    """Форматирует строгий JSON с Unicode и завершающим переводом строки."""
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
