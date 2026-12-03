"""Проверки офлайн-воспроизведения маршрутизации на синтетических данных."""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from hybrid_scam_detection.hybrid.reports import best_threshold, threshold_rows
from hybrid_scam_detection.hybrid.routing import (
    MISSING_LABEL,
    Family,
    Route,
    error_changes,
    fit_route,
    replay_route,
)
from hybrid_scam_detection.llm.evaluation_cache import EvaluationCache
from hybrid_scam_detection.llm.evaluation_data import EvaluationItem
from hybrid_scam_detection.llm.evaluation_reports import pair_transitions


def test_route_includes_tied_boundary_scores_in_both_subsets() -> None:
    scores = np.array([0.125, 0.25, 0.5, 0.75, 0.875])
    route = fit_route(scores, "symmetric", 0.4)

    assert (route.lower, route.upper) == (0.25, 0.75)
    assert route.mask(scores).tolist() == [False, True, True, True, False]
    rewrites = np.array([0.125, 0.25, 0.875])
    assert route.mask(rewrites).tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("non_scam_only", [1, 1, 1]),
        ("scam_only", [0, 0, 0]),
        ("symmetric", [1, 0, 0]),
    ],
)
def test_routes_respect_ml_side_at_threshold(
    family: Family, expected: list[int]
) -> None:
    scores = np.array([0.25, 0.5, 0.75])
    labels = np.array([1, 0, 0])

    result = replay_route(
        Route(family, 0.1, 0.25), scores, labels, np.zeros(3, dtype=bool)
    )

    assert result.labels.tolist() == expected


def test_fallback_cost_and_error_changes() -> None:
    scores = np.array([0.25, 0.75, 0.25, 0.75, 0.9, 0.75])
    llm = np.array([1, 0, MISSING_LABEL, 0, 0, 0])
    blocked = np.array([False, False, False, True, False, False])
    targets = np.array([1, 1, 0, 1, 1, 0])
    ml = np.array([0, 1, 0, 1, 1, 1])
    result = replay_route(Route("symmetric", 0.2, 0.25), scores, llm, blocked)

    assert result.labels.tolist() == [1, 0, 0, 1, 1, 0]
    assert result.counts(ml) == {
        "routed": 5,
        "routed_fraction": 5 / 6,
        "context_skips": 1,
        "potential_calls": 4,
        "potential_call_fraction": 4 / 6,
        "available_successes": 3,
        "success_over_potential_calls": 3 / 4,
        "fallback": 2,
        "fallback_after_guard": 1,
        "changed_labels": 3,
    }
    assert error_changes(targets, ml, result.labels) == {
        "fixed": 2,
        "fixed_fp": 1,
        "fixed_fn": 1,
        "new": 1,
        "new_fp": 0,
        "new_fn": 1,
        "error_change": -1,
    }


def test_threshold_and_paired_rewrite_counts_stay_separate() -> None:
    items = [
        EvaluationItem("negative", "negative", "original", 0, "example", "Negative"),
        EvaluationItem("positive", "positive", "original", 1, "example", "Positive"),
        EvaluationItem("rewrite", "positive", "rewrite", 1, "example", "Rewritten"),
    ]
    scores = np.array([0.35, 0.5, 0.45])

    rows = {row["threshold"]: row for row in threshold_rows(items, scores)}
    assert rows[0.5]["recall"] == 1.0
    assert rows[0.5]["rewrite_recall"] == 0.0
    assert rows[0.5]["rewrite_fn"] == 1
    assert best_threshold(list(rows.values())) == 0.45

    route = Route("scam_only", 0.05, 0.0)
    labels = replay_route(route, scores, np.array([-1, 0, 1]), np.zeros(3, dtype=bool))
    predictions = dict(
        zip((x.item_id for x in items), labels.labels.tolist(), strict=True)
    )
    assert pair_transitions(items[-1:], predictions)["0_to_0"] == 1


def test_candidate_with_equal_f1_prefers_recall_before_rewrites() -> None:
    rows = [
        {"threshold": 0.45, "f1": 0.9, "recall": 0.8, "rewrite_recall": 1.0},
        {"threshold": 0.55, "f1": 0.9, "recall": 0.9, "rewrite_recall": 0.7},
        {"threshold": 0.65, "f1": 0.9, "recall": 0.9, "rewrite_recall": 0.7},
    ]
    assert best_threshold(rows) == 0.55


def test_read_only_cache_checks_identity_and_leaves_database_unchanged(
    tmp_path: Path,
) -> None:
    path = tmp_path / "results.sqlite3"
    entries = [{"item_id": "sample", "text_sha256": "sample-sha"}]
    with closing(sqlite3.connect(path)) as connection:
        cache = EvaluationCache(connection, "plan", entries)
        record = {"status": "context_guard", "reason": "synthetic"}
        cache.save("sample", record)

    before = path.read_bytes()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        cache = EvaluationCache(connection, "plan", entries, read_only=True)
        assert cache.records == {"sample": record}
        with pytest.raises(ValueError, match="другому плану"):
            EvaluationCache(connection, "wrong-plan", entries, read_only=True)
    assert path.read_bytes() == before
