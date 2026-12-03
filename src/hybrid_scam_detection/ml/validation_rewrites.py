"""Формирование парного поднабора переформулировок Validation."""

import csv
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

from hybrid_scam_detection.data.constants import DATASET_ID, SHA256
from hybrid_scam_detection.data.schemas import MAPPING_COLUMNS, PREPARED_REWRITE_COLUMNS
from hybrid_scam_detection.ml.dataset import Partition, TrainingData
from hybrid_scam_detection.ml.metrics import POSITIVE_LABEL

SELECTION_RULE = (
    "Keep rewrites of positive Validation originals only when "
    "original_message_id == canonical_message_id. Sort by rewrite_id. "
    "Require at most one rewrite per original, as in the prepared snapshot."
)


@dataclass(frozen=True)
class RewritePair:
    """Переформулировка и позиция оригинала в утверждённом Validation."""

    original_index: int
    rewrite_id: str
    text: str


def _read_selected_rows(
    path: Path,
    expected_hash: str,
    columns: tuple[str, ...],
    include: Callable[[dict[str, str]], bool],
) -> dict[str, dict[str, str]]:
    """Сверяет хеш таблицы и сохраняет только строки с нужными ID."""
    if path.is_symlink():
        raise ValueError(f"Ожидается обычный файл {path.name}.")

    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected_hash:
        raise ValueError(f"Контрольная сумма {path.name} не совпадает.")

    selected = {}
    seen = set()
    with StringIO(contents.decode("utf-8"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, [])) != columns:
            raise ValueError(f"Некорректные столбцы {path.name}.")
        for values in reader:
            if len(values) != len(columns):
                raise ValueError(f"Некорректная строка {path.name}.")

            record_id = values[0]
            if not SHA256.fullmatch(record_id) or record_id in seen:
                raise ValueError(f"Некорректный или повторный ID в {path.name}.")
            seen.add(record_id)

            row = dict(zip(columns, values, strict=True))
            if include(row):
                selected[record_id] = row

    return selected


def _positive_indices(validation: Partition) -> dict[str, int]:
    """Даёт позиции положительных канонических оригиналов в Validation."""
    return {
        message_id: index
        for index, message_id in enumerate(validation.message_ids)
        if validation.targets[index] == POSITIVE_LABEL
    }


def match_validation_rewrites(
    validation: Partition,
    sources: dict[str, dict[str, str]],
    rewrites: dict[str, dict[str, str]],
) -> tuple[list[RewritePair], dict[str, Any]]:
    """Проверяет происхождение и выбирает переформулировки прямых оригиналов."""
    indices = _positive_indices(validation)
    for message_id, index in indices.items():
        source = sources.get(message_id)
        if source is None or (
            source["status"] != "kept"
            or source["canonical_message_id"] != message_id
            or source["target"] != str(validation.targets[index])
            or source["category"] != validation.categories[index]
            or source["text"] != validation.texts[index]
        ):
            raise ValueError("Оригинал Validation не согласуется с исходной записью.")

    pairs = []
    seen_originals = set()
    aliases = Counter()
    for rewrite_id, row in sorted(rewrites.items()):
        original_id = row["original_message_id"]
        canonical_id = row["canonical_message_id"]
        if canonical_id not in indices and original_id not in indices:
            continue

        source = sources.get(original_id)
        if (
            canonical_id not in indices
            or source is None
            or source["canonical_message_id"] != canonical_id
            or source["target"] != str(POSITIVE_LABEL)
            or rewrite_id in sources
            or not row["text"].strip()
        ):
            raise ValueError("Нарушена связь переформулировки с оригиналом Validation.")

        if original_id != canonical_id:
            if source["status"] != "duplicate":
                raise ValueError("Некорректный статус источника переформулировки.")
            aliases[canonical_id] += 1
            continue

        if canonical_id in seen_originals:
            raise ValueError("Несколько прямых переформулировок одного оригинала.")
        seen_originals.add(canonical_id)
        pairs.append(RewritePair(indices[canonical_id], rewrite_id, row["text"]))

    positives_by_category = Counter(validation.categories[i] for i in indices.values())
    pairs_by_category = Counter(validation.categories[p.original_index] for p in pairs)
    return pairs, {
        "positive_validation_originals": len(indices),
        "paired_originals": len(pairs),
        "selected_rewrites": len(pairs),
        "missing_direct_rewrites": len(indices) - len(pairs),
        "excluded_alias_rewrites": sum(aliases.values()),
        "originals_with_multiple_rewrite_candidates_including_aliases": sum(
            (count + (canonical in seen_originals)) > 1
            for canonical, count in aliases.items()
        ),
        "originals_with_multiple_eligible_rewrites": 0,
        "by_category": {
            category: {
                "positive_originals": count,
                "pairs": pairs_by_category[category],
                "missing_direct_rewrites": count - pairs_by_category[category],
            }
            for category, count in sorted(positives_by_category.items())
        },
    }


def prepare_validation_rewrites(
    data: TrainingData, split_manifest: Path, prepared_manifest: Path
) -> tuple[list[RewritePair], dict[str, Any]]:
    """Связывает подготовленный снимок с разбиением и читает нужные записи."""
    split_bytes = split_manifest.read_bytes()
    prepared_bytes = prepared_manifest.read_bytes()
    split = json.loads(split_bytes)
    prepared = json.loads(prepared_bytes)
    prepared_hash = sha256(prepared_bytes).hexdigest()
    if (
        sha256(split_bytes).hexdigest() != data.manifest_sha256
        or split.get("prepared_manifest_sha256") != prepared_hash
        or prepared.get("dataset_id") != DATASET_ID
        or prepared.get("revision") != data.revision
    ):
        raise ValueError("Подготовленный снимок не соответствует manifest разбиения.")

    positive_ids = _positive_indices(data.validation)
    hashes = prepared["table_sha256"]
    rewrites = _read_selected_rows(
        prepared_manifest.with_name("rewrites.csv"),
        hashes["rewrites.csv"],
        PREPARED_REWRITE_COLUMNS,
        lambda row: (
            row["canonical_message_id"] in positive_ids
            or row["original_message_id"] in positive_ids
        ),
    )
    source_ids = {
        *positive_ids,
        *(row["original_message_id"] for row in rewrites.values()),
    }
    sources = _read_selected_rows(
        prepared_manifest.with_name("source_mapping.csv"),
        hashes["source_mapping.csv"],
        MAPPING_COLUMNS,
        lambda row: row["message_id"] in source_ids,
    )
    pairs, coverage = match_validation_rewrites(data.validation, sources, rewrites)
    return pairs, {
        "dataset_id": DATASET_ID,
        "revision": data.revision,
        "prepared_manifest_sha256": prepared_hash,
        "split_manifest_sha256": data.manifest_sha256,
        "source_sha256": {
            "validation.csv": data.validation.table_sha256,
            "rewrites.csv": hashes["rewrites.csv"],
            "source_mapping.csv": hashes["source_mapping.csv"],
        },
        "selection_rule": SELECTION_RULE,
        "coverage": coverage,
    }
