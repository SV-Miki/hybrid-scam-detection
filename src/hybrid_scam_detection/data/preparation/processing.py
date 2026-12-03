"""Подготовка оригиналов, сохранение их происхождения и связей с версиями."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import pandas as pd

from hybrid_scam_detection.data.categories import normalize_categories
from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.data.duplicates import duplicate_summary
from hybrid_scam_detection.data.reader import RawDataset
from hybrid_scam_detection.data.text_metrics import diagnostic_key

# Версия и правила однозначно описывают происхождение подготовленного снимка.
RULES_VERSION = "1"
RULES = {
    "target": CLASS_LABELS,
    "category": "known aliases; missing or unknown otherwise; raw value kept locally",
    "source_record": "one-based CSV record after header, including empty records",
    "message_id": "SHA-256 of JSON [dataset_id, revision, source_file, source_record]",
    "rewrite_id": "SHA-256 of rewrite: followed by the original message_id",
    "text": "drop missing and whitespace-only originals; preserve all other characters",
    "duplicate_key": "diagnostic_key: Unicode casefold and collapse whitespace",
    "canonical": "first by relative POSIX source path, then numerical source record",
    "conflicts": "exclude the entire normalized group if multiple targets occur",
    "rewrites": "nonblank rewrites stored separately; canonical ID empty if excluded",
}


@dataclass(frozen=True)
class SourceMessage:
    """Исходная запись и её происхождение до выбора канонического текста."""

    message_id: str
    source_file: str
    source_record: int
    target: int
    category: str
    source_category: str | None
    text: str | None
    rewrite: str | None


@dataclass(frozen=True)
class PreparationResult:
    """Три локальные таблицы и сводка без построчных данных."""

    messages: list[dict[str, object]]
    rewrites: list[dict[str, object]]
    source_mapping: list[dict[str, object]]
    summary: dict[str, Any]


def _source_messages(dataset: RawDataset) -> list[SourceMessage]:
    """Читает исходные записи в стабильном порядке по пути и номеру."""
    messages = []

    for source in sorted(dataset.files, key=lambda item: item.path.as_posix()):
        path = source.path.as_posix()
        columns = ["description", "category", "rewrite_description"]
        fields = source.frame.reindex(columns=columns).astype("string")
        fields["normalized_category"] = normalize_categories(fields["category"])

        for number, (text, raw_category, rewrite, category) in enumerate(
            fields.itertuples(index=False, name=None), start=1
        ):
            identity = json.dumps(
                [dataset.dataset_id, dataset.revision, path, number],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            messages.append(
                SourceMessage(
                    message_id=sha256(identity.encode()).hexdigest(),
                    source_file=path,
                    source_record=number,
                    target=source.target,
                    category=category,
                    source_category=None if pd.isna(raw_category) else raw_category,
                    text=None if pd.isna(text) else text,
                    rewrite=None if pd.isna(rewrite) else rewrite,
                )
            )

    return messages


def _distribution(rows: list[SourceMessage]) -> dict[str, Any]:
    """Считает строки по классам и нормализованным категориям."""
    by_class = Counter(row.target for row in rows)
    by_category = Counter((row.category, row.target) for row in rows)
    categories = sorted({row.category for row in rows})

    return {
        "by_class": {label: by_class[target] for label, target in CLASS_LABELS.items()},
        "by_category": {
            category: {
                label: by_category[category, target]
                for label, target in CLASS_LABELS.items()
            }
            for category in categories
        },
    }


def _status(source_id: str, canonical_ids: dict[str, str | None]) -> str:
    """Определяет причину включения или исключения исходной записи."""
    if source_id not in canonical_ids:
        return "empty"

    canonical_id = canonical_ids[source_id]
    if canonical_id is None:
        return "conflict"

    return "kept" if source_id == canonical_id else "duplicate"


def prepare_dataset(dataset: RawDataset) -> PreparationResult:
    """Выбирает канонические оригиналы и сохраняет связи всех исходных записей."""
    sources = _source_messages(dataset)
    exact_keys: dict[str, str] = {}
    normalized_keys: dict[str, str] = {}
    normalized_groups: dict[str, list[SourceMessage]] = defaultdict(list)

    for source in sources:
        if source.text is not None and (key := diagnostic_key(source.text)):
            exact_keys[source.message_id] = source.text
            normalized_keys[source.message_id] = key
            normalized_groups[key].append(source)

    canonical_ids: dict[str, str | None] = {}
    group_ids: dict[str, str] = {}

    for group in normalized_groups.values():
        first_id = group[0].message_id
        targets = {row.target for row in group}
        canonical_id = first_id if len(targets) == 1 else None
        for row in group:
            canonical_ids[row.message_id] = canonical_id
            if len(group) > 1:
                group_ids[row.message_id] = f"dup_{first_id}"

    metadata = pd.DataFrame(
        [
            (row.message_id, row.source_file.split("/", 1)[0], row.category)
            for row in sources
        ],
        columns=["message_id", "class", "category"],
    ).set_index("message_id")
    duplicates = {
        "exact": duplicate_summary(pd.Series(exact_keys, dtype="string"), metadata),
        "normalized": duplicate_summary(
            pd.Series(normalized_keys, dtype="string"), metadata
        ),
    }

    return _assemble_result(dataset, sources, canonical_ids, group_ids, duplicates)


def _assemble_result(
    dataset: RawDataset,
    sources: list[SourceMessage],
    canonical_ids: dict[str, str | None],
    group_ids: dict[str, str],
    duplicates: dict[str, Any],
) -> PreparationResult:
    """Формирует таблицы и агрегирует решения по исходным строкам."""
    messages = []
    mapping = []
    rewrites = []
    kept = []
    statuses: Counter[str] = Counter()
    rewrite_statuses: Counter[str] = Counter()

    for source in sources:
        source_id = source.message_id
        status = _status(source_id, canonical_ids)
        canonical_id = canonical_ids.get(source_id)
        statuses[status] += 1

        values = {
            "message_id": source_id,
            "text": source.text,
            "target": source.target,
            "category": source.category,
        }

        if status == "kept":
            messages.append(values)
            kept.append(source)

        mapping.append(
            {
                **values,
                "source_file": source.source_file,
                "source_record": source.source_record,
                "source_category": source.source_category,
                "canonical_message_id": canonical_id,
                "duplicate_group_id": group_ids.get(source_id),
                "status": status,
            }
        )

        if source.rewrite is not None and source.rewrite.strip():
            rewrites.append(
                {
                    "rewrite_id": sha256(f"rewrite:{source_id}".encode()).hexdigest(),
                    "original_message_id": source_id,
                    "canonical_message_id": canonical_id,
                    "text": source.rewrite,
                }
            )
            rewrite_statuses[status] += 1

    summary = {
        "dataset_id": dataset.dataset_id,
        "revision": dataset.revision,
        "rules_version": RULES_VERSION,
        "rules": RULES,
        "source_rows": len(sources),
        "nonempty_originals_before": len(canonical_ids),
        "messages_after": len(messages),
        "excluded": {
            "empty_rows": statuses["empty"],
            "duplicate_rows": statuses["duplicate"],
            "conflict_groups": duplicates["normalized"]["cross_class"]["groups"],
            "conflict_rows": statuses["conflict"],
        },
        "duplicates": duplicates,
        "distribution": {
            "before": _distribution(sources),
            "after": _distribution(kept),
        },
        "rewrites": {
            "total": len(rewrites),
            "linked_to_source": len(rewrites),
            "linked_to_canonical": rewrite_statuses["kept"]
            + rewrite_statuses["duplicate"],
            "by_original_status": {
                status: rewrite_statuses[status]
                for status in ("kept", "duplicate", "conflict", "empty")
            },
        },
    }

    return PreparationResult(messages, rewrites, mapping, summary)
