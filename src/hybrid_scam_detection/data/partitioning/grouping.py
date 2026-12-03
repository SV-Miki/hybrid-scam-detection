"""Предварительные группы канонических сообщений по текстовым связям."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from typing import Any

from hybrid_scam_detection.data.partitioning.constants import (
    DEFAULT_BLOCK_SIZE,
    REVIEW_FLOOR,
    THRESHOLDS,
)
from hybrid_scam_detection.data.partitioning.similarity import (
    JaccardIndex,
    SimilarityPair,
)
from hybrid_scam_detection.data.prepared_reader import PreparedDataset

# Тип текстовой пары учитывается отдельно от ребра между каноническими ID.
PAIR_TYPES = ("original_original", "original_rewrite", "rewrite_rewrite")


@dataclass(frozen=True)
class Document:
    """Текст одного представления и его связь с исходной записью."""

    identifier: str
    original_id: str
    canonical_id: str
    text: str
    kind: str


@dataclass(frozen=True)
class GroupingResult:
    """Агрегаты и локальные диагностические записи исследования."""

    summary: dict[str, Any]
    documents: tuple[Document, ...]
    pairs: list[SimilarityPair]
    known_pairs: list[SimilarityPair]
    assignments: list[dict[str, object]]
    components: list[dict[str, object]]


@dataclass(frozen=True)
class GroupingGraph:
    """Компоненты и их исходные текстовые рёбра для заданного порога."""

    groups: list[list[str]]
    documents: tuple[Document, ...]
    pairs: list[SimilarityPair]
    summary: dict[str, Any]


def _documents(dataset: PreparedDataset) -> tuple[Document, ...]:
    """Проецирует оригиналы, повторы и переформулировки на канонические ID."""
    originals = (
        Document(key, key, row["canonical_message_id"], row["text"], "original")
        for key, row in sorted(dataset.originals.items())
        if row["canonical_message_id"]
    )
    rewrites = (
        Document(
            key,
            row["original_message_id"],
            row["canonical_message_id"],
            row["text"],
            "rewrite",
        )
        for key, row in sorted(dataset.rewrites.items())
        if row["canonical_message_id"]
    )
    return (*originals, *rewrites)


def pair_type(left: Document, right: Document) -> str:
    """Возвращает тип сравнения независимо от порядка документов."""
    return "_".join(sorted((left.kind, right.kind)))


def _components(
    owners: tuple[str, ...], edges: set[tuple[str, str]]
) -> list[list[str]]:
    """Объединяет концы рёбер и возвращает компоненты в стабильном порядке."""
    parent = {owner: owner for owner in owners}
    size = dict.fromkeys(owners, 1)

    def root(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]

        return node

    for left, right in sorted(edges):
        left, right = root(left), root(right)
        if left == right:
            continue

        if size[left] < size[right]:
            left, right = right, left

        parent[right] = left
        size[left] += size[right]

    groups: dict[str, list[str]] = defaultdict(list)

    for owner in owners:
        groups[root(owner)].append(owner)

    return sorted(groups.values())


def _component_stats(
    components: list[list[str]], messages: dict[str, dict[str, str]]
) -> dict[str, Any]:
    """Сводит размеры и неоднородность предварительных групп."""
    sizes = Counter(map(len, components))
    largest = max(components, key=len, default=[])

    return {
        "groups": len(components),
        "singleton_groups": sizes[1],
        "multi_groups": len(components) - sizes[1],
        "members_in_multi_groups": sum(
            size * count for size, count in sizes.items() if size > 1
        ),
        "largest_group": max(sizes, default=0),
        "largest_group_by_target": dict(
            sorted(Counter(messages[key]["target"] for key in largest).items())
        ),
        "largest_group_by_category": dict(
            sorted(Counter(messages[key]["category"] for key in largest).items())
        ),
        "size_distribution": dict(sorted(sizes.items())),
        "mixed_target_groups": sum(
            len({messages[key]["target"] for key in group}) > 1 for group in components
        ),
        "mixed_category_groups": sum(
            len({messages[key]["category"] for key in group}) > 1
            for group in components
        ),
    }


def _chain_diagnostics(
    groups: list[list[str]],
    edges: set[tuple[str, str]],
    canonical: dict[str, int],
    index: JaccardIndex,
    threshold: int,
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    """Проверяет прямое сходство канонических текстов внутри компонент."""
    detail = []

    for group in groups:
        if len(group) == 1:
            continue

        below = missing_edges = 0
        weakest = None
        weakest_without_edge = None
        scores = index.score_pairs(
            (canonical[left], canonical[right])
            for left, right in combinations(group, 2)
        )

        for (left, right), pair in zip(combinations(group, 2), scores, strict=True):
            below += not pair.at_least(threshold)
            if weakest is None or pair.score < weakest:
                weakest = pair.score

            if (left, right) not in edges:
                missing_edges += 1
                if weakest_without_edge is None or pair.score < weakest_without_edge:
                    weakest_without_edge = pair.score

        detail.append(
            {
                "threshold": threshold / 100,
                "group_id": group[0],
                "size": len(group),
                "pairs_without_direct_edge": missing_edges,
                "canonical_pairs_below_threshold": below,
                "minimum_canonical_jaccard": weakest,
                "minimum_jaccard_without_direct_edge": weakest_without_edge,
            }
        )

    largest = max(detail, key=lambda row: int(row["size"]), default={})
    largest_stats = {
        name: value
        for name, value in largest.items()
        if name not in ("group_id", "threshold")
    }
    only_transitive_scores = [
        float(score)
        for row in detail
        if (score := row["minimum_jaccard_without_direct_edge"]) is not None
    ]

    return {
        "groups_with_transitive_only_pairs": sum(
            bool(row["pairs_without_direct_edge"]) for row in detail
        ),
        "pairs_without_direct_edge": sum(
            int(row["pairs_without_direct_edge"]) for row in detail
        ),
        "minimum_jaccard_without_direct_edge": min(
            only_transitive_scores, default=None
        ),
        "groups_with_canonical_pair_below_threshold": sum(
            bool(row["canonical_pairs_below_threshold"]) for row in detail
        ),
        "canonical_pairs_below_threshold": sum(
            int(row["canonical_pairs_below_threshold"]) for row in detail
        ),
        "largest_component": largest_stats or None,
    }, detail


def _edges_at_threshold(
    pairs: list[SimilarityPair], documents: tuple[Document, ...], threshold: int
) -> tuple[dict[str, Any], set[tuple[str, str]], set[tuple[str, str]]]:
    """Разделяет текстовые сравнения и уникальные связи канонических записей."""
    by_type: Counter[str] = Counter()
    edges = set()
    original_edges = set()
    alias_pairs = 0

    for pair in pairs:
        if not pair.at_least(threshold):
            continue

        left, right = documents[pair.left], documents[pair.right]
        kind = pair_type(left, right)
        by_type[kind] += 1
        edge = tuple(sorted((left.canonical_id, right.canonical_id)))
        edges.add(edge)
        if kind == "original_original":
            original_edges.add(edge)

        alias_pairs += (
            left.kind == "original" and left.identifier != left.canonical_id
        ) or (right.kind == "original" and right.identifier != right.canonical_id)

    return (
        {
            "pairs": sum(by_type.values()),
            "pairs_by_type": {kind: by_type[kind] for kind in PAIR_TYPES},
            "pairs_involving_removed_original": alias_pairs,
            "canonical_edges": len(edges),
            "edges_added_by_rewrites": len(edges - original_edges),
        },
        edges,
        original_edges,
    )


def _find_similar_documents(
    dataset: PreparedDataset, threshold: int, block_size: int
) -> tuple[tuple[Document, ...], JaccardIndex, list[SimilarityPair]]:
    """Находит текстовые рёбра между разными каноническими записями."""
    documents = _documents(dataset)
    index = JaccardIndex([document.text for document in documents], block_size)
    pairs = sorted(
        index.find_pairs([document.canonical_id for document in documents], threshold),
        key=lambda pair: (pair.left, pair.right),
    )
    return documents, index, pairs


def build_grouping(
    dataset: PreparedDataset, threshold: int, block_size: int = DEFAULT_BLOCK_SIZE
) -> GroupingGraph:
    """Заново строит компоненты подготовленного снимка по одному порогу."""
    documents, _, pairs = _find_similar_documents(dataset, threshold, block_size)
    counts, edges, _ = _edges_at_threshold(pairs, documents, threshold)
    groups = _components(tuple(sorted(dataset.messages)), edges)
    return GroupingGraph(
        groups,
        documents,
        pairs,
        {**counts, **_component_stats(groups, dataset.messages)},
    )


def study_groups(
    dataset: PreparedDataset, block_size: int = DEFAULT_BLOCK_SIZE
) -> GroupingResult:
    """Сравнивает пороги и сохраняет отдельную картину без переформулировок."""
    documents, index, pairs = _find_similar_documents(dataset, REVIEW_FLOOR, block_size)
    owners = tuple(sorted(dataset.messages))
    document_indices = {document.identifier: i for i, document in enumerate(documents)}
    canonical = {key: document_indices[key] for key in owners}
    known = list(
        index.score_pairs(
            (document_indices[doc.original_id], i)
            for i, doc in enumerate(documents)
            if doc.kind == "rewrite"
        )
    )

    thresholds = []
    assignments = []
    components = []

    for threshold in THRESHOLDS:
        pair_counts, edges, original_edges = _edges_at_threshold(
            pairs, documents, threshold
        )
        groups = _components(owners, edges)
        chain_stats, detail = _chain_diagnostics(
            groups, edges, canonical, index, threshold
        )
        components.extend(detail)

        for group in groups:
            assignments.extend(
                {"threshold": threshold / 100, "group_id": group[0], "message_id": key}
                for key in group
            )

        thresholds.append(
            {
                "threshold": threshold / 100,
                **pair_counts,
                **_component_stats(groups, dataset.messages),
                "originals_only": _component_stats(
                    _components(owners, original_edges), dataset.messages
                ),
                "mixed_target_edges": sum(
                    dataset.messages[a]["target"] != dataset.messages[b]["target"]
                    for a, b in edges
                ),
                "known_original_rewrite_at_threshold": sum(
                    pair.at_least(threshold) for pair in known
                ),
                "chaining": chain_stats,
            }
        )

    anchored = Counter(doc.kind for doc in documents)
    scores = sorted(pair.score for pair in known)

    return GroupingResult(
        {
            "dataset_id": dataset.dataset_id,
            "revision": dataset.revision,
            "prepared_manifest_sha256": dataset.manifest_sha256,
            "canonical_originals": len(owners),
            "compared_documents": {
                "canonical_originals": len(owners),
                "removed_originals": anchored["original"] - len(owners),
                "rewrites": anchored["rewrite"],
            },
            "without_canonical": {
                "originals": len(dataset.originals) - anchored["original"],
                "rewrites": len(dataset.rewrites) - anchored["rewrite"],
            },
            "documents_without_5grams": index.empty_rows,
            "known_original_rewrite": {
                "total": len(known),
                "min": min(scores, default=None),
                "mean": sum(scores) / len(scores) if scores else None,
                "median": median(scores) if scores else None,
                "max": max(scores, default=None),
            },
            "method": {
                "metric": "exact Jaccard, binary character 5-grams",
                "normalization": "diagnostic_key",
                "pair_scope": "unique document pairs across different canonical owners",
                "projection": "originals, aliases and rewrites share a canonical owner",
                "component_rule": "connected components over all canonical originals",
                "review_floor": REVIEW_FLOOR / 100,
            },
            "thresholds": thresholds,
        },
        documents,
        pairs,
        known,
        assignments,
        components,
    )
