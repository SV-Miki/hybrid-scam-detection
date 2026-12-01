"""Агрегаты качества, стоимости и ошибок для офлайн-эксперимента."""

from collections import Counter
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hybrid_scam_detection.common.file_io import format_json, write_csv
from hybrid_scam_detection.hybrid.plots import write_plots
from hybrid_scam_detection.hybrid.routing import (
    BUDGETS,
    FAMILIES,
    MISSING_LABEL,
    THRESHOLDS,
    Route,
    error_changes,
    fit_route,
    replay_route,
)
from hybrid_scam_detection.llm.evaluation_data import EvaluationItem
from hybrid_scam_detection.llm.evaluation_reports import (
    SUBSETS,
    metrics,
    pair_transitions,
)
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD

ML_STANDARD = "ml_0.50"
ML_TUNED = "ml_tuned"
LLM_ONLY = "llm_only"
ORACLE = "oracle"
LOAD_CUTOFF_SECONDS = 0.5
ROUTING_BOUNDARY_RULE = (
    "ceil(N_validation * budget); rank by |score-0.5| on eligible side; "
    "include the entire boundary tie; no label-based exclusions"
)


def _predictions(
    items: list[EvaluationItem], labels: NDArray[np.int_]
) -> dict[str, int]:
    """Оставляет только присутствующие решения."""
    return {
        item.item_id: int(label)
        for item, label in zip(items, labels, strict=True)
        if label != MISSING_LABEL
    }


def threshold_rows(
    items: list[EvaluationItem], scores: NDArray[np.float64]
) -> list[dict[str, Any]]:
    """Исследует только согласованную сетку порогов Word TF-IDF."""
    originals = [item for item in items if item.subset == "original"]
    rewrites = [item for item in items if item.subset == "rewrite"]
    rows = []
    for threshold in THRESHOLDS:
        predictions = _predictions(items, (scores >= threshold).astype(int))
        quality = metrics(originals, predictions)
        rewrite = metrics(rewrites, predictions)
        rows.append(
            {
                "threshold": threshold,
                **{
                    key: quality[key]
                    for key in (
                        "precision",
                        "recall",
                        "f1",
                        "accuracy",
                        "tn",
                        "fp",
                        "fn",
                        "tp",
                    )
                },
                "rewrite_recall": rewrite["recall"],
                "rewrite_fn": rewrite["fn"],
            }
        )
    return rows


def best_threshold(rows: list[dict[str, Any]]) -> float:
    """Следует приоритетам F1, Recall оригиналов, Recall rewrites и близости к 0.5."""
    best = max(
        rows,
        key=lambda row: (
            row["f1"] or 0,
            row["recall"] or 0,
            row["rewrite_recall"] or 0,
            -abs(round((row["threshold"] - DECISION_THRESHOLD) * 100)),
        ),
    )
    return float(best["threshold"])


def _quality(
    items: list[EvaluationItem], predictions: dict[str, int]
) -> dict[str, Any]:
    """Дополняет метрики упорядоченной матрицей ошибок."""
    result = metrics(items, predictions)
    return {
        **result,
        "confusion_matrix": [
            [result["tn"], result["fp"]],
            [result["fn"], result["tp"]],
        ],
    }


def _timings(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Отделяет фактические замеры попыток от прокси для прогретых вызовов."""
    new = [record for record in records if record.get("source") != "pilot"]
    pilot = [record for record in records if record.get("source") == "pilot"]
    finished = [
        r["elapsed_seconds"] for r in new if r.get("elapsed_seconds") is not None
    ]
    historic_pilot = [
        r["http_seconds"] for r in pilot if r.get("http_seconds") is not None
    ]
    warm = [
        r["http_seconds"]
        for r in records
        if r["status"] == "success"
        and r.get("http_seconds") is not None
        and r.get("load_seconds") is not None
        and r["load_seconds"] <= LOAD_CUTOFF_SECONDS
    ]
    loaded = [
        r["load_seconds"]
        for r in records
        if r.get("load_seconds") is not None and r["load_seconds"] > LOAD_CUTOFF_SECONDS
    ]

    return {
        "historical_statuses": dict(Counter(r["status"] for r in records)),
        "new_attempts_with_elapsed_seconds": len(finished),
        "new_attempts_elapsed_seconds": sum(finished),
        "pilot_attempts_with_http_seconds": len(historic_pilot),
        "pilot_attempts_http_seconds": sum(historic_pilot),
        "missing_attempt_times": len(records) - len(finished) - len(historic_pilot),
        "successful_warm_http_samples": len(warm),
        "successful_warm_http_mean_seconds": float(np.mean(warm)) if warm else None,
        "successful_warm_http_p50_seconds": float(np.median(warm)) if warm else None,
        "successful_warm_http_p90_seconds": float(np.percentile(warm, 90))
        if warm
        else None,
        "observed_load_events": len(loaded),
        "observed_load_p50_seconds": float(np.median(loaded)) if loaded else None,
    }


def _verify_grid_and_routes(
    preliminary: dict[str, Any],
    routes: list[Route],
    grid: list[dict[str, Any]],
    by_strategy: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Сверяет пороги, точные границы, охват ошибок и действие предохранителя."""
    for row, archived in zip(grid, preliminary["threshold_grid"], strict=True):
        if any(
            not isclose(row[key], value, rel_tol=1e-12, abs_tol=1e-12)
            if isinstance(value, float)
            else row[key] != value
            for key, value in archived.items()
        ):
            raise ValueError(
                "Сетка порогов не воспроизводит предварительное исследование."
            )

    for (route, subset), archived in zip(
        ((route, subset) for route in routes for subset in SUBSETS),
        preliminary["routes"],
        strict=True,
    ):
        row = by_strategy[route.name][subset]
        actual = {
            "family": route.family.removesuffix("_only"),
            "target_budget": route.budget,
            "distance_boundary": route.distance,
            "lower": route.lower,
            "upper": route.upper,
            "subset": f"{subset}s",
            "routed": row["routed"],
            "routed_fp": row["routed_ml_fp"],
            "routed_fn": row["routed_ml_fn"],
            "context_guard_excluded": row["context_skips"],
        }
        if any(value != archived[key] for key, value in actual.items()):
            raise ValueError("Зона не воспроизводит предварительное исследование.")


def _strategy_rows(
    items: list[EvaluationItem],
    scores: NDArray[np.float64],
    targets: NDArray[np.int_],
    llm: NDArray[np.int_],
    blocked: NDArray[np.bool_],
    records: list[dict[str, Any]],
    routes: list[Route],
    tuned_threshold: float,
) -> tuple[
    dict[str, NDArray[np.int_]], dict[str, dict[str, dict[str, Any]]], dict[str, Any]
]:
    """Сводит решение, эффект и стоимость на каждом независимом поднаборе."""
    ml = (scores >= DECISION_THRESHOLD).astype(int)
    tuned = (scores >= tuned_threshold).astype(int)
    oracle = np.where(llm == targets, llm, ml)
    labels = {ML_STANDARD: ml, ML_TUNED: tuned, LLM_ONLY: llm, ORACLE: oracle}
    by_strategy: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in labels}
    timing_reference = {}

    for subset in SUBSETS:
        mask = np.array([x.subset == subset for x in items])
        chosen = [x for x in items if x.subset == subset]
        truth, base, alternative, cached = (
            targets[mask],
            ml[mask],
            tuned[mask],
            llm[mask],
        )
        subset_records = [r for r, use in zip(records, mask, strict=True) if use]
        possible = [r for r in subset_records if r["status"] != "context_guard"]
        timing = _timings(possible)
        timing_reference[subset] = timing
        for name in (ML_STANDARD, ML_TUNED, LLM_ONLY, ORACLE):
            prediction = labels[name][mask]
            predictions = _predictions(chosen, prediction)
            row = _quality(chosen, predictions)
            if name != LLM_ONLY:
                row.update(error_changes(truth, base, prediction))
            by_strategy[name][subset] = row

        for route in routes:
            replay = replay_route(route, scores[mask], cached, blocked[mask])
            if subset == SUBSETS[0]:
                labels.setdefault(route.name, ml.copy())
                by_strategy.setdefault(route.name, {})
            labels[route.name][mask] = replay.labels
            routed_records = [
                r
                for r, call in zip(subset_records, replay.potential_calls, strict=True)
                if call
            ]
            row = _quality(chosen, _predictions(chosen, replay.labels))
            changes = error_changes(truth, base, replay.labels)
            deltas = {
                comparison: {
                    f"{key}_delta": row[key] - by_strategy[name][subset][key]
                    if row[key] is not None
                    else None
                    for key in ("f1", "recall", "precision", "accuracy")
                }
                for comparison, name in (("standard", ML_STANDARD), ("tuned", ML_TUNED))
            }
            calls = len(routed_records)
            warm_mean = timing["successful_warm_http_mean_seconds"]
            measured = _timings(routed_records)
            local_oracle = np.where(replay.used & (cached == truth), cached, base)
            by_strategy[route.name][subset] = {
                **row,
                **changes,
                **replay.counts(base),
                "family": route.family,
                "budget": route.budget,
                "lower": route.lower,
                "upper": route.upper,
                "distance_boundary": route.distance,
                "routed_ml_fp": int(
                    (replay.zone & (base != truth) & (truth == 0)).sum()
                ),
                "routed_ml_fn": int(
                    (replay.zone & (base != truth) & (truth == 1)).sum()
                ),
                "oracle_available_fixes": int(
                    ((base != truth) & (local_oracle == truth)).sum()
                ),
                "fixed_per_potential_call": changes["fixed"] / calls if calls else None,
                "versus_standard": deltas["standard"],
                "versus_tuned": {
                    **error_changes(truth, alternative, replay.labels),
                    **deltas["tuned"],
                },
                "timing": {
                    **measured,
                    "estimated_warm_serial_seconds": (
                        calls * warm_mean if warm_mean is not None else None
                    ),
                },
            }
    return labels, by_strategy, timing_reference


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Пишет объединение полей, оставляя неприменимое пустым."""
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    write_csv(path, columns, rows)


def _comparison_rows(
    results: dict[str, dict[str, dict[str, Any]]],
    pairs: dict[str, dict[str, int]],
    routes: list[Route],
) -> list[dict[str, Any]]:
    """Выносит поля вложенных агрегатов в колонки таблицы."""
    rows = []
    names = [ML_STANDARD, ML_TUNED, LLM_ONLY, *(route.name for route in routes), ORACLE]
    for name in names:
        for subset in SUBSETS:
            summary = results[name][subset]
            row = {k: v for k, v in summary.items() if not isinstance(v, dict | list)}
            for baseline in ("standard", "tuned"):
                for key, value in summary.get(f"versus_{baseline}", {}).items():
                    row[f"vs_{baseline}_{key}"] = value
            timing = summary.get("timing", {})
            row.update({k: v for k, v in timing.items() if not isinstance(v, dict)})
            for status, count in timing.get("historical_statuses", {}).items():
                row[f"historical_{status}"] = count
            rows.append(
                {
                    "strategy": name,
                    "subset": subset,
                    **row,
                    **(pairs[name] if subset == "rewrite" else {}),
                }
            )
    return rows


def write_reports(
    items: list[EvaluationItem],
    scores: NDArray[np.float64],
    entries: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    llm_report: dict[str, Any],
    provenance: dict[str, Any],
    ml_timing: dict[str, float],
    report_dir: Path,
    local_dir: Path,
    *,
    preliminary: dict[str, Any] | None = None,
) -> None:
    """Публикует агрегаты и сохраняет построчные решения отдельно."""
    targets = np.array([item.target for item in items])
    ordered = [records[item.item_id] for item in items]
    blocked = np.array([entry["blocked"] for entry in entries])
    llm = np.array(
        [
            int(row["classification"]["label"] == "scam")
            if row["status"] == "success"
            else MISSING_LABEL
            for row in ordered
        ]
    )
    subsets = {key: [x for x in items if x.subset == key] for key in SUBSETS}
    original_scores = scores[[x.subset == "original" for x in items]]
    routes = [
        fit_route(original_scores, family, budget)
        for family in FAMILIES
        for budget in BUDGETS
    ]
    grid = threshold_rows(items, scores)
    tuned = best_threshold(grid)
    labels, results, timing = _strategy_rows(
        items, scores, targets, llm, blocked, ordered, routes, tuned
    )
    if preliminary is not None:
        _verify_grid_and_routes(preliminary, routes, grid, results)

    predictions = {name: _predictions(items, value) for name, value in labels.items()}
    pairs = {
        name: pair_transitions(subsets["rewrite"], value)
        for name, value in predictions.items()
    }
    common = {}
    for subset, chosen in subsets.items():
        matched = [item for item in chosen if item.item_id in predictions[LLM_ONLY]]
        common[subset] = {
            name: _quality(matched, predictions[name])
            for name in (ML_STANDARD, ML_TUNED, LLM_ONLY)
        }
    prior_names = {ML_STANDARD: "logistic_word_tfidf", LLM_ONLY: "Qwen3"}
    for row in llm_report["comparison"]:
        name = next(
            key for key, archived in prior_names.items() if archived == row["model"]
        )
        actual = (
            common[row["subset"]][name]
            if row["scope"] == "llm_success_only"
            else results[name][row["subset"]]
        )
        if any(actual[key] != value for key, value in row.items() if key in actual):
            raise ValueError("Сопоставление не воспроизводит прежнюю оценку LLM.")
    previous_pairs = llm_report["paired_transitions"]
    if (
        pairs[LLM_ONLY] != previous_pairs["llm_all_pairs"]
        or pairs[ML_STANDARD] != previous_pairs["ml_all_pairs"]
    ):
        raise ValueError("Сопоставление не воспроизводит прежние парные переходы.")

    category_rows = []
    for subset, chosen in subsets.items():
        for category in sorted({item.category for item in chosen}):
            group = [item for item in chosen if item.category == category]
            for name, prediction in predictions.items():
                category_rows.append(
                    {
                        "strategy": name,
                        "subset": subset,
                        "category": category,
                        "scam_planned": sum(item.target for item in group),
                        **metrics(group, prediction),
                    }
                )

    masks = {route.name: route.mask(scores) for route in routes}
    local_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(
        local_dir / "predictions.csv",
        [
            {
                "item_id": item.item_id,
                "original_id": item.original_id,
                "subset": item.subset,
                "target": item.target,
                "word_tfidf_score": float(scores[i]),
                "llm_status": ordered[i]["status"],
                **{
                    name: prediction.get(item.item_id)
                    for name, prediction in predictions.items()
                },
                **{f"route_{name}": bool(mask[i]) for name, mask in masks.items()},
            }
            for i, item in enumerate(items)
        ],
    )

    summary = {
        "provenance": provenance,
        "standard_threshold": DECISION_THRESHOLD,
        "tuned_threshold": tuned,
        "routing_boundary_rule": ROUTING_BOUNDARY_RULE,
        "strategies": results,
        "matched_llm_successes": common,
        "paired_transitions": pairs,
        "ml_batch_timing_seconds": ml_timing,
        "timing_reference_by_subset": timing,
        "timing_notes": (
            "Successful HTTP latency with recorded load <= 0.5 s is a warm-call proxy. "
            "Warm estimates multiply potential calls by the subset warm mean. "
            "Cold startup, failures and queue time are excluded from that estimate. "
            "Historical new series elapsed time and pilot HTTP time are kept separate."
        ),
        "oracle_notes": (
            "The oracle uses the true label to pick a correct cached LLM answer or "
            "keep ML at 0.5. It cannot obtain a new answer or fix a shared error."
        ),
        "limitations": [
            "Comparisons and threshold selection use the same Validation.",
            "Only positive originals have paired rewrites.",
            "Unavailable responses cause fallback. There were no new LLM requests.",
        ],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(report_dir / "threshold_comparison.csv", grid)
    _write_rows(
        report_dir / "strategy_comparison.csv", _comparison_rows(results, pairs, routes)
    )
    _write_rows(report_dir / "category_metrics.csv", category_rows)
    (report_dir / "summary.json").write_text(format_json(summary), encoding="utf-8")
    write_plots(routes, results, report_dir)
