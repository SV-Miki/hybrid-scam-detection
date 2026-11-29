"""Групповое стратифицированное разбиение и проверка его целостности."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from typing import Any

import numpy as np

from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.data.partitioning.constants import (
    ALGORITHM_VERSION,
    CANDIDATES,
    CLASS_WEIGHT,
    FRACTIONS,
    GROUPING_PARAMETERS,
    RANDOM_SEED,
    SIZE_WEIGHT,
    SPLITS,
    SPLITTING_PARAMETERS,
    STRATA_WEIGHT,
    THRESHOLD_PERCENT,
)
from hybrid_scam_detection.data.partitioning.grouping import GroupingGraph
from hybrid_scam_detection.data.prepared_reader import PreparedDataset
from hybrid_scam_detection.data.text_metrics import diagnostic_key

# Ограничение интерпретации публикуется вместе с результатами проверок.
LIMITATION = (
    "Лексическая группировка не гарантирует обнаружение всех семантических связей."
)


class SplitError(ValueError):
    """Некорректное или невозможное разбиение."""


@dataclass(frozen=True)
class SplitResult:
    """Проверенные таблицы выборок, назначения и публичные агрегаты."""

    partitions: dict[str, list[dict[str, str]]]
    assignments: list[dict[str, str]]
    test_rewrites: list[dict[str, str]]
    summary: dict[str, Any]


def _group_membership(
    messages: dict[str, dict[str, str]], groups: list[list[str]]
) -> dict[str, str]:
    """Проверяет полноту компонент и назначает стабильные ID групп."""
    membership = {}

    for group in groups:
        if not group:
            raise SplitError("Обнаружена пустая группа.")

        group_id = min(group)
        for key in group:
            if key not in messages or key in membership:
                raise SplitError("Некорректный состав групп канонических сообщений.")

            membership[key] = group_id

    if membership.keys() != messages.keys():
        raise SplitError("Группы не покрывают все канонические сообщения.")

    return membership


def _feature_matrix(
    dataset: PreparedDataset, groups: list[list[str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Строит групповые счётчики размеров, классов и их сочетаний с категориями."""
    strata = sorted(
        {(row["target"], row["category"]) for row in dataset.messages.values()}
    )
    rows = []

    for group in groups:
        counts = Counter(
            (dataset.messages[key]["target"], dataset.messages[key]["category"])
            for key in group
        )
        scam = sum(number for (target, _), number in counts.items() if target == "1")
        rows.append(
            [len(group), len(group) - scam, scam, *(counts[key] for key in strata)]
        )

    matrix = np.asarray(rows, dtype=np.int64).reshape(-1, 3 + len(strata))
    stratum_weight = STRATA_WEIGHT / max(1, len(strata))
    weights = np.asarray(
        [SIZE_WEIGHT, CLASS_WEIGHT, CLASS_WEIGHT, *([stratum_weight] * len(strata))]
    )
    return matrix, weights


def _seed_class_coverage(order: list[int], matrix: np.ndarray) -> dict[int, int]:
    """Резервирует группы, чтобы каждый класс присутствовал в каждой выборке."""
    mixed, only_non_scam, only_scam = [], [], []

    for group in order:
        _, non_scam, scam = matrix[group, :3]
        if non_scam and scam:
            mixed.append(group)
        elif non_scam:
            only_non_scam.append(group)
        else:
            only_scam.append(group)

    seeds = {}

    for split_index in range(len(SPLITS)):
        if split_index < len(mixed):
            seeds[mixed[split_index]] = split_index
        else:
            pure_index = split_index - len(mixed)
            seeds[only_non_scam[pure_index]] = split_index
            seeds[only_scam[pure_index]] = split_index

    return seeds


def _allocate(
    matrix: np.ndarray, base_weights: np.ndarray
) -> tuple[list[int], int, float]:
    """Выбирает детерминированный вариант по отклонениям распределений."""
    if np.any(np.count_nonzero(matrix[:, 1:3], axis=0) < len(SPLITS)):
        raise SplitError("Для каждого класса нужны как минимум три независимые группы.")

    totals = matrix.sum(axis=0)
    weights = base_weights / totals.astype(float) ** 2
    weighted = matrix * weights
    targets = np.outer(FRACTIONS, totals)
    generator = Random(RANDOM_SEED)
    best = (float("inf"), 0, [])

    for candidate in range(CANDIDATES):
        order = list(range(len(matrix)))
        generator.shuffle(order)
        seeds = _seed_class_coverage(sorted(order, key=lambda i: matrix[i, 0]), matrix)
        gaps = -targets.copy()
        split_indices = [-1] * len(matrix)

        for group, split_index in seeds.items():
            split_indices[group] = split_index
            gaps[split_index] += matrix[group]

        for group in order:
            if group in seeds:
                continue

            # Квадрат вклада самой группы одинаков для всех трёх вариантов.
            split_index = int(np.argmin(gaps @ weighted[group]))
            split_indices[group] = split_index
            gaps[split_index] += matrix[group]

        score = float(np.sum(weights * gaps**2))
        if score < best[0]:
            best = score, candidate, split_indices

    return best[2], best[1], best[0]


def _assignment_rows(
    dataset: PreparedDataset, locations: dict[str, tuple[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Строит назначения всех источников и парный тест устойчивости."""
    assignments = []
    test_rewrites = []

    for record_type, entries in (
        ("original", dataset.originals),
        ("rewrite", dataset.rewrites),
    ):
        for key, row in sorted(entries.items()):
            original_id = row.get("original_message_id", key)
            canonical_id = row["canonical_message_id"]
            split_name, group_id = locations.get(canonical_id, ("", ""))
            assignments.append(
                {
                    "record_id": key,
                    "record_type": record_type,
                    "original_message_id": original_id,
                    "canonical_message_id": canonical_id,
                    "source_status": dataset.originals[original_id]["status"],
                    "split": split_name,
                    "group_id": group_id,
                }
            )

            if (
                record_type == "rewrite"
                and split_name == "test"
                and original_id == canonical_id
            ):
                message = dataset.messages[canonical_id]
                test_rewrites.append(
                    {
                        "message_id": canonical_id,
                        "rewrite_id": key,
                        "text": row["text"],
                        "target": message["target"],
                        "category": message["category"],
                        "group_id": group_id,
                    }
                )

    return assignments, test_rewrites


def _text_overlaps(
    graph: GroupingGraph, locations: dict[str, tuple[str, str]]
) -> dict[str, int]:
    """Считает межвыборочные совпадения по исходному и нормализованному тексту."""
    exact: dict[str, set[str]] = defaultdict(set)
    normalized: dict[str, set[str]] = defaultdict(set)

    for document in graph.documents:
        split_name = locations[document.canonical_id][0]
        exact[document.text].add(split_name)
        normalized[diagnostic_key(document.text)].add(split_name)

    return {
        "exact_text_keys_across_splits": sum(
            len(splits) > 1 for splits in exact.values()
        ),
        "normalized_text_keys_across_splits": sum(
            len(splits) > 1 for splits in normalized.values()
        ),
    }


def _check_lineage(
    dataset: PreparedDataset, result: SplitResult, locations: dict[str, tuple[str, str]]
) -> dict[str, int]:
    """Проверяет происхождение опубликованных назначений и пар."""
    input_ids = dataset.originals.keys() | dataset.rewrites.keys()
    assigned_ids = Counter(row["record_id"] for row in result.assignments)
    invalid_assignments = len(input_ids - assigned_ids.keys())
    invalid_assignments += sum(count - 1 for count in assigned_ids.values())

    for row in result.assignments:
        key = row["record_id"]
        rewrite = dataset.rewrites.get(key)
        original_id = rewrite["original_message_id"] if rewrite is not None else key
        original = dataset.originals.get(original_id)
        if original is None:
            invalid_assignments += 1
            continue

        canonical = original["canonical_message_id"]
        invalid_assignments += (
            row["record_type"] != ("rewrite" if rewrite is not None else "original")
            or row["original_message_id"] != original_id
            or row["canonical_message_id"] != canonical
            or row["source_status"] != original["status"]
            or (row["split"], row["group_id"]) != locations.get(canonical, ("", ""))
        )

    test_ids = {
        key for key, (split_name, _) in locations.items() if split_name == "test"
    }
    eligible = {
        row["rewrite_id"]: row["original_message_id"]
        for row in dataset.rewrites.values()
        if row["original_message_id"] in test_ids
        and row["original_message_id"] == row["canonical_message_id"]
    }
    actual_rewrites = {row["rewrite_id"] for row in result.test_rewrites}
    invalid_test = len(eligible.keys() - actual_rewrites)

    for row in result.test_rewrites:
        key = row["rewrite_id"]
        original_id = eligible.get(key)
        if original_id is None:
            invalid_test += 1
            continue

        original = dataset.messages[original_id]
        invalid_test += (
            row["message_id"] != original_id
            or row["target"] != original["target"]
            or row["category"] != original["category"]
            or row["group_id"] != locations[original_id][1]
            or row["text"] != dataset.rewrites[key]["text"]
        )

    return {
        "invalid_source_or_rewrite_assignments": invalid_assignments,
        "invalid_test_rewrite_links": invalid_test,
        "duplicate_test_rewrite_originals": len(result.test_rewrites)
        - len({row["message_id"] for row in result.test_rewrites}),
    }


def validate_split(
    dataset: PreparedDataset, graph: GroupingGraph, result: SplitResult
) -> dict[str, int]:
    """Проверяет готовые таблицы и все заново найденные текстовые рёбра."""
    membership = _group_membership(dataset.messages, graph.groups)
    id_counts: Counter[str] = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    locations = {}
    invalid_rows = 0

    for split_name in SPLITS:
        rows = result.partitions[split_name]

        if {row["target"] for row in rows} != {"0", "1"}:
            raise SplitError("В каждой выборке должны присутствовать оба класса.")

        for row in rows:
            key, group_id = row["message_id"], row["group_id"]
            id_counts[key] += 1
            group_splits[group_id].add(split_name)
            locations[key] = (split_name, group_id)
            expected = dataset.messages.get(key)
            invalid_rows += expected is None or row != {
                **expected,
                "group_id": membership[key],
            }

    if id_counts.keys() != dataset.messages.keys():
        raise SplitError("Набор ID выборок отличается от подготовленного снимка.")

    checks = {
        "repeated_message_ids": sum(count > 1 for count in id_counts.values()),
        "cross_split_group_ids": sum(
            len(splits) > 1 for splits in group_splits.values()
        ),
        "invalid_canonical_rows": invalid_rows,
        **_text_overlaps(graph, locations),
        "jaccard_pairs_checked": 0,
        "cross_split_jaccard_pairs": 0,
        "cross_group_jaccard_pairs": 0,
    }

    for pair in graph.pairs:
        if not pair.at_least(THRESHOLD_PERCENT):
            continue

        left = locations[graph.documents[pair.left].canonical_id]
        right = locations[graph.documents[pair.right].canonical_id]
        checks["jaccard_pairs_checked"] += 1
        checks["cross_split_jaccard_pairs"] += left[0] != right[0]
        checks["cross_group_jaccard_pairs"] += left[1] != right[1]

    checks.update(_check_lineage(dataset, result, locations))
    failures = [
        name
        for name, count in checks.items()
        if name != "jaccard_pairs_checked" and count
    ]

    if failures:
        raise SplitError("Нарушения разбиения: " + ", ".join(failures))

    return checks


def _distribution(result: SplitResult, dataset: PreparedDataset) -> dict[str, Any]:
    """Сводит размеры и число независимых групп по каждому сочетанию."""
    categories = sorted({row["category"] for row in dataset.messages.values()})
    combinations = [
        (label, str(target), category)
        for label, target in CLASS_LABELS.items()
        for category in categories
    ]
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    groups: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    split_stats = {}

    for split_name, fraction in zip(SPLITS, FRACTIONS, strict=True):
        rows = result.partitions[split_name]
        group_sizes = Counter(row["group_id"] for row in rows)

        for row in rows:
            target, category = row["target"], row["category"]
            counts[target, category][split_name] += 1
            groups[target, category, split_name].add(row["group_id"])

        proportion = len(rows) / len(dataset.messages)
        split_stats[split_name] = {
            "messages": len(rows),
            "share": proportion,
            "target_share": fraction,
            "deviation_percentage_points": 100 * (proportion - fraction),
            "groups": len(group_sizes),
            "singleton_groups": sum(size == 1 for size in group_sizes.values()),
            "multi_groups": sum(size > 1 for size in group_sizes.values()),
            "largest_group": max(group_sizes.values(), default=0),
            "by_class": {
                label: sum(row["target"] == str(target) for row in rows)
                for label, target in CLASS_LABELS.items()
            },
        }

    strata = []

    for label, target, category in combinations:
        size_by_split = {
            split_name: counts[target, category][split_name] for split_name in SPLITS
        }
        groups_by_split = {
            split_name: len(groups[target, category, split_name])
            for split_name in SPLITS
        }
        strata.append(
            {
                "class": label,
                "category": category,
                "total_messages": sum(size_by_split.values()),
                "independent_groups": sum(groups_by_split.values()),
                "by_split": {
                    split_name: {
                        "messages": size_by_split[split_name],
                        "groups": groups_by_split[split_name],
                    }
                    for split_name in SPLITS
                },
            }
        )

    return {"splits": split_stats, "class_category": strata}


def split_dataset(dataset: PreparedDataset, graph: GroupingGraph) -> SplitResult:
    """Размещает целые группы, проверяет утечки и формирует сводку."""
    _group_membership(dataset.messages, graph.groups)
    groups = sorted(sorted(group) for group in graph.groups)
    indices, candidate, score = _allocate(*_feature_matrix(dataset, groups))
    partitions: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    locations = {}

    for group, index in zip(groups, indices, strict=True):
        split_name, group_id = SPLITS[index], group[0]
        for key in group:
            locations[key] = (split_name, group_id)
            partitions[split_name].append(
                {**dataset.messages[key], "group_id": group_id}
            )

    assignments, test_rewrites = _assignment_rows(dataset, locations)
    summary: dict[str, Any] = {}
    result = SplitResult(partitions, assignments, test_rewrites, summary)
    checks = validate_split(dataset, graph, result)
    summary.update(
        {
            "dataset_id": dataset.dataset_id,
            "revision": dataset.revision,
            "prepared_manifest_sha256": dataset.manifest_sha256,
            "algorithm_version": ALGORITHM_VERSION,
            "random_seed": RANDOM_SEED,
            "grouping_parameters": GROUPING_PARAMETERS,
            "splitting_parameters": SPLITTING_PARAMETERS,
            "selected_candidate": candidate,
            "candidate_score": score,
            "grouping": graph.summary,
            **_distribution(result, dataset),
            "assignment_counts": {
                "originals": len(dataset.originals),
                "removed_duplicates": sum(
                    row["status"] == "duplicate" for row in dataset.originals.values()
                ),
                "rewrites": len(dataset.rewrites),
                "unassigned": sum(not row["split"] for row in assignments),
            },
            "test_rewrites": len(test_rewrites),
            "leakage_checks": checks,
            "limitation": LIMITATION,
        }
    )

    return result
