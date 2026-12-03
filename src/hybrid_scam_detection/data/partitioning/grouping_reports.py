"""Сохранение агрегатов и локальной диагностики предварительных групп."""

import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from random import Random
from statistics import median
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from hybrid_scam_detection.common.file_io import format_json, write_csv
from hybrid_scam_detection.data.partitioning.constants import REVIEW_FLOOR, THRESHOLDS
from hybrid_scam_detection.data.partitioning.grouping import (
    GroupingResult,
    pair_type,
)
from hybrid_scam_detection.data.partitioning.similarity import SimilarityPair
from hybrid_scam_detection.data.text_metrics import PATTERNS, PHONE, diagnostic_key

# Фиксируем выборку для повторяемой диагностики каждого интервала сходства.
AUDIT_SAMPLE_SIZE = 15
AUDIT_SEED = 42

# Изменяемые детали для локальной проверки совпадений шаблонов.
SLOT_PATTERNS = {
    "money": PATTERNS["money"],
    "phone": PHONE,
    "email": PATTERNS["email"],
    "url": PATTERNS["url"],
    "digits": re.compile(r"\d+(?:[.,]\d+)*"),
}


def _pair_row(result: GroupingResult, pair: SimilarityPair) -> dict[str, object]:
    """Формирует локальную строку сравнения без текста."""
    left = result.documents[pair.left]
    right = result.documents[pair.right]
    return {
        "left_document_id": left.identifier,
        "right_document_id": right.identifier,
        "left_original_id": left.original_id,
        "right_original_id": right.original_id,
        "left_canonical_id": left.canonical_id,
        "right_canonical_id": right.canonical_id,
        "pair_type": pair_type(left, right),
        "intersection": pair.intersection,
        "union": pair.union,
        "jaccard": pair.score,
    }


def _prefix_ratio(left: str, right: str) -> float:
    """Оценивает долю общего префикса относительно меньшей длины."""
    size = min(len(left), len(right))
    prefix = next(
        (i for i, (a, b) in enumerate(zip(left, right, strict=False)) if a != b), size
    )
    return prefix / size if size else 0.0


def _mask_slots(text: str) -> str:
    """Скрывает изменяемые детали для диагностики, без повторной группировки."""
    # Суммы, контакты и цифры используются только для интерпретации выборки.
    for name in ("email", "url", "phone", "digits"):
        text = SLOT_PATTERNS[name].sub(f"<{name}>", text)

    return text


def _audit_pair(result: GroupingResult, pair: SimilarityPair) -> dict[str, object]:
    """Определяет наблюдаемые изменения без раскрытия совпавших фрагментов."""
    left = diagnostic_key(result.documents[pair.left].text)
    right = diagnostic_key(result.documents[pair.right].text)
    differences = {
        f"{name}_changed": Counter(pattern.findall(left))
        != Counter(pattern.findall(right))
        for name, pattern in SLOT_PATTERNS.items()
    }
    masked_left, masked_right = _mask_slots(left), _mask_slots(right)
    left_words, right_words = masked_left.split(), masked_right.split()
    matcher = SequenceMatcher(None, left_words, right_words, autojunk=False)
    blocks = matcher.get_matching_blocks()
    matched_words = sum(block.size for block in blocks)
    shorter_words = min(len(left_words), len(right_words))

    return {
        **_pair_row(result, pair),
        "normalized_identical": left == right,
        "equal_after_masking": left != right and masked_left == masked_right,
        "shared_prefix_at_least_half": _prefix_ratio(left, right) >= 0.5,
        "shared_word_block_at_least_half": (
            shorter_words > 0
            and 2 * max(block.size for block in blocks) >= shorter_words
        ),
        "at_least_20_unmatched_words_on_each_side": shorter_words - matched_words >= 20,
        "masked_word_overlap": matcher.ratio(),
        **differences,
    }


def audit_sample(
    result: GroupingResult,
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    """Отбирает пары по интервалам и известные связи как контрольные примеры."""
    generator = Random(AUDIT_SEED)
    rows = []
    summary = {}
    boundaries = (REVIEW_FLOOR, *THRESHOLDS, 101)
    bands = [
        (
            f"{low / 100:.2f}-{min(high, 100) / 100:.2f}",
            [
                pair
                for pair in result.pairs
                if pair.at_least(low) and not pair.at_least(high)
            ],
        )
        for low, high in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    bands.extend(
        [
            (
                "known_below_0.70",
                [pair for pair in result.known_pairs if not pair.at_least(70)],
            ),
            (
                "known_at_least_0.70",
                [pair for pair in result.known_pairs if pair.at_least(70)],
            ),
        ]
    )

    for band, candidates in bands:
        sample = generator.sample(candidates, min(AUDIT_SAMPLE_SIZE, len(candidates)))
        checked = [_audit_pair(result, pair) for pair in sample]
        rows.extend({"band": band, **row} for row in checked)
        flags = Counter(
            key for row in checked for key, value in row.items() if value is True
        )
        summary[band] = {
            "available": len(candidates),
            "checked": len(sample),
            "pair_types": dict(Counter(str(row["pair_type"]) for row in checked)),
            "signals": dict(sorted(flags.items())),
            "median_masked_word_overlap": (
                median(float(row["masked_word_overlap"]) for row in checked)
                if checked
                else None
            ),
        }

    return {
        "method": "seeded sample by score band; upper bound exclusive except 1.00",
        "seed": AUDIT_SEED,
        "limit_per_band": AUDIT_SAMPLE_SIZE,
        "scope": "lexical evidence only; changes in meaning require contextual review",
        "bands": summary,
    }, rows


def _plot(path: Path, thresholds: list[dict[str, Any]]) -> None:
    """Показывает чувствительность числа и размера групп к порогу."""
    figure = Figure(figsize=(10, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(
        "Предварительные группы и порог Jaccard", fontsize=15, weight="bold"
    )
    left, right = figure.subplots(1, 2)
    x = [row["threshold"] for row in thresholds]

    for ax, key, title in (
        (left, "multi_groups", "Количество групп размером ≥ 2"),
        (right, "largest_group", "Размер крупнейшей группы"),
    ):
        ax.plot(
            x,
            [row[key] for row in thresholds],
            color="#256b9c",
            marker="o",
            linewidth=2.5,
            label="Оригиналы и переформулировки",
        )
        ax.plot(
            x,
            [row["originals_only"][key] for row in thresholds],
            color="#b84a2d",
            marker="s",
            linestyle="--",
            linewidth=2,
            label="Оригиналы и удалённые повторы",
        )
        ax.set(xlabel="Порог Jaccard", title=title, xticks=x)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dbe3ec")

    left.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=165, facecolor="white")


# Локальная диагностика хранит сходство и происхождение пары.
PAIR_COLUMNS = (
    "left_document_id",
    "right_document_id",
    "left_original_id",
    "right_original_id",
    "left_canonical_id",
    "right_canonical_id",
    "pair_type",
    "intersection",
    "union",
    "jaccard",
)

# Внутригрупповые пары ниже порога показывают эффект цепочек.
COMPONENT_COLUMNS = (
    "threshold",
    "group_id",
    "size",
    "pairs_without_direct_edge",
    "canonical_pairs_below_threshold",
    "minimum_canonical_jaccard",
    "minimum_jaccard_without_direct_edge",
)

# Признаки выборочной проверки без записи совпавших фрагментов.
AUDIT_COLUMNS = (
    "band",
    *PAIR_COLUMNS,
    "normalized_identical",
    "equal_after_masking",
    "shared_prefix_at_least_half",
    "shared_word_block_at_least_half",
    "at_least_20_unmatched_words_on_each_side",
    "masked_word_overlap",
    *(f"{name}_changed" for name in SLOT_PATTERNS),
)

# Публичное сравнение порогов содержит только агрегаты.
COMPARE_COLUMNS = (
    "threshold",
    "pairs",
    "original_original",
    "original_rewrite",
    "rewrite_rewrite",
    "canonical_edges",
    "edges_added_by_rewrites",
    "groups",
    "singleton_groups",
    "multi_groups",
    "members_in_multi_groups",
    "largest_group",
    "mixed_target_groups",
    "mixed_category_groups",
    "originals_only_multi_groups",
    "originals_only_largest_group",
    "groups_with_transitive_only_pairs",
    "pairs_without_direct_edge",
    "known_original_rewrite_at_threshold",
)


def write_grouping_reports(
    result: GroupingResult, report_dir: Path, details_dir: Path
) -> None:
    """Сохраняет публичные агрегаты отдельно от построчной диагностики."""
    audit, sampled = audit_sample(result)
    thresholds = result.summary["thresholds"]
    comparison = []

    for row in thresholds:
        flat = {
            **row,
            **row["pairs_by_type"],
            **row["chaining"],
            "originals_only_multi_groups": row["originals_only"]["multi_groups"],
            "originals_only_largest_group": row["originals_only"]["largest_group"],
        }
        comparison.append({key: flat[key] for key in COMPARE_COLUMNS})

    details_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        details_dir / "pairs.csv",
        PAIR_COLUMNS,
        [_pair_row(result, p) for p in result.pairs],
    )
    write_csv(
        details_dir / "known_pairs.csv",
        PAIR_COLUMNS,
        [_pair_row(result, p) for p in result.known_pairs],
    )
    write_csv(
        details_dir / "groups.csv",
        ("threshold", "group_id", "message_id"),
        result.assignments,
    )
    write_csv(details_dir / "components.csv", COMPONENT_COLUMNS, result.components)
    write_csv(details_dir / "audit_sample.csv", AUDIT_COLUMNS, sampled)

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.json").write_text(
        format_json({**result.summary, "audit": audit}),
        encoding="utf-8",
    )
    write_csv(report_dir / "thresholds.csv", COMPARE_COLUMNS, comparison)
    _plot(report_dir / "thresholds.png", thresholds)
