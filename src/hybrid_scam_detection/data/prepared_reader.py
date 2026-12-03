"""Чтение подготовленных таблиц ScamBench и проверка связей."""

import csv
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Any

from hybrid_scam_detection.data.constants import (
    CATEGORIES,
    CLASS_LABELS,
    COMMIT_HASH,
    DATASET_ID,
    SHA256,
)
from hybrid_scam_detection.data.reader import DatasetReadError
from hybrid_scam_detection.data.schemas import MESSAGE_COLUMNS, PREPARED_TABLE_SCHEMAS
from hybrid_scam_detection.data.text_metrics import diagnostic_key

# Для подготовленных записей допустимы также служебные значения категории.
NORMALIZED_CATEGORIES = {*CATEGORIES.values(), "missing", "unknown"}


@dataclass(frozen=True)
class PreparedDataset:
    """Проверенные таблицы одной подготовленной ревизии."""

    dataset_id: str
    revision: str
    manifest_sha256: str
    messages: dict[str, dict[str, str]]
    originals: dict[str, dict[str, str]]
    rewrites: dict[str, dict[str, str]]


def _valid_hash(value: object) -> bool:
    """Проверяет полный SHA-256."""
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _read_manifest(contents: bytes) -> dict[str, Any]:
    """Проверяет поля manifest и набор ожидаемых таблиц."""
    manifest = json.loads(contents.decode("utf-8"))

    if not isinstance(manifest, dict) or manifest.get("dataset_id") != DATASET_ID:
        raise DatasetReadError(
            "Manifest подготовленных данных должен относиться к ScamBench."
        )

    revision = manifest.get("revision")
    rules = manifest.get("rules_version")
    if (
        not isinstance(revision, str)
        or not COMMIT_HASH.fullmatch(revision)
        or not isinstance(rules, str)
        or not rules.strip()
        or not isinstance(manifest.get("parameters"), dict)
    ):
        raise DatasetReadError("Некорректные метаданные подготовленной ревизии.")

    tables = manifest.get("table_sha256")
    source = manifest.get("source_sha256")

    if (
        not isinstance(tables, dict)
        or tables.keys() != PREPARED_TABLE_SCHEMAS.keys()
        or not all(_valid_hash(checksum) for checksum in tables.values())
        or not isinstance(source, dict)
        or not _valid_hash(source.get("manifest"))
        or not isinstance(source.get("csv"), dict)
        or not source["csv"]
        or not all(_valid_hash(checksum) for checksum in source["csv"].values())
    ):
        raise DatasetReadError("Некорректный список контрольных сумм в manifest.")

    return manifest


def _read_table(root: Path, name: str, expected_hash: str) -> dict[str, dict[str, str]]:
    """Проверяет хеш и читает строки CSV без преобразования значений."""
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise DatasetReadError(f"Таблица {name} находится вне подготовленного снимка.")

    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected_hash:
        raise DatasetReadError(f"Контрольная сумма {name} не совпадает.")

    columns = PREPARED_TABLE_SCHEMAS[name]
    rows = {}

    with StringIO(contents.decode("utf-8"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, [])) != columns:
            raise DatasetReadError(f"Некорректные столбцы {name}.")

        for values in reader:
            if len(values) != len(columns):
                raise DatasetReadError(f"Некорректная запись {name}.")

            record_id = values[0]
            if not _valid_hash(record_id) or record_id in rows:
                raise DatasetReadError(f"Некорректный или повторный ID в {name}.")

            rows[record_id] = dict(zip(columns, values, strict=True))

    return rows


def _validate_originals(dataset: PreparedDataset, sources: dict[str, str]) -> None:
    """Сверяет классы, происхождение и связь с каноническими записями."""
    kept = set()
    records = set()

    for row in dataset.originals.values():
        source = PurePosixPath(row["source_file"])
        number = row["source_record"]
        record = (row["source_file"], number)
        if (
            row["source_file"] not in sources
            or len(source.parts) < 2
            or source.parts[0] not in CLASS_LABELS
            or row["target"] != str(CLASS_LABELS[source.parts[0]])
            or row["category"] not in NORMALIZED_CATEGORIES
            or not re.fullmatch(r"[1-9][0-9]*", number)
            or record in records
        ):
            raise DatasetReadError("Некорректный класс или происхождение оригинала.")

        records.add(record)
        canonical_id = row["canonical_message_id"]
        key = diagnostic_key(row["text"])

        match row["status"]:
            case "kept":
                message_id = row["message_id"]
                message = dataset.messages.get(message_id)
                fields = {name: row[name] for name in MESSAGE_COLUMNS}
                if not key or canonical_id != message_id or message != fields:
                    raise DatasetReadError(
                        "Канонический оригинал расходится с таблицей источников."
                    )
                kept.add(message_id)
            case "duplicate":
                anchor = dataset.originals.get(canonical_id)
                group = row["duplicate_group_id"]
                if (
                    canonical_id not in dataset.messages
                    or anchor is None
                    or row["target"] != anchor["target"]
                    or not group
                    or group != anchor["duplicate_group_id"]
                    or not key
                    or key != diagnostic_key(anchor["text"])
                ):
                    raise DatasetReadError("Некорректная связь удалённого дубликата.")
            case "empty" | "conflict":
                if canonical_id or bool(key) != (row["status"] == "conflict"):
                    raise DatasetReadError(
                        "Некорректный статус исключённого оригинала."
                    )
            case _:
                raise DatasetReadError("Неизвестный статус оригинала.")

    if kept != dataset.messages.keys():
        raise DatasetReadError("Не для всех канонических записей найден источник.")


def _validate_rewrites(dataset: PreparedDataset) -> None:
    """Сверяет по одной переформулировке на фактический оригинал."""
    seen = set()

    for row in dataset.rewrites.values():
        original_id = row["original_message_id"]
        original = dataset.originals.get(original_id)
        if (
            original is None
            or original_id in seen
            or row["rewrite_id"] in dataset.originals
            or not row["text"].strip()
            or row["canonical_message_id"] != original["canonical_message_id"]
        ):
            raise DatasetReadError("Некорректная связь переформулировки с оригиналом.")

        seen.add(original_id)


def read_prepared_dataset(manifest_path: Path) -> PreparedDataset:
    """Загружает проверенный подготовленный снимок с исходными текстами."""
    manifest_path = manifest_path.expanduser().resolve()
    try:
        contents = manifest_path.read_bytes()
        manifest = _read_manifest(contents)
        tables = {
            name: _read_table(
                manifest_path.parent, name, manifest["table_sha256"][name]
            )
            for name in PREPARED_TABLE_SCHEMAS
        }
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error):
        raise DatasetReadError(
            "Не удалось прочитать подготовленные manifest и CSV."
        ) from None

    dataset = PreparedDataset(
        DATASET_ID,
        manifest["revision"],
        sha256(contents).hexdigest(),
        tables["messages.csv"],
        tables["source_mapping.csv"],
        tables["rewrites.csv"],
    )
    _validate_originals(dataset, manifest["source_sha256"]["csv"])
    _validate_rewrites(dataset)

    return dataset
