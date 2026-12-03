"""Финальные агрегаты Test для заранее зафиксированных конфигураций."""

import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hybrid_scam_detection.hybrid.routing import (
    MISSING_LABEL,
    error_changes,
    replay_route,
)
from hybrid_scam_detection.llm.evaluation_data import EvaluationItem, freeze_plan
from hybrid_scam_detection.llm.evaluation_reports import (
    SUBSETS,
    _performance,
    _store_json,
    metrics,
    pair_transitions,
)
from hybrid_scam_detection.ml.artifacts import WORD_MODEL_PATH
from hybrid_scam_detection.ml.constants import LOGISTIC_WORD_TFIDF, ML_REPORT_DIR
from hybrid_scam_detection.ml.dataset import TrainingData
from hybrid_scam_detection.ml.evaluation import (
    load_verified_classifier,
    positive_class_scores,
    read_saved_artifacts,
)
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD, evaluate_binary
from hybrid_scam_detection.predictor import HYBRID_ROUTE, ML_THRESHOLD

VALIDATION_HYBRID_REPORT = Path("reports/hybrid/validation/summary.json")
THRESHOLDS = {"ml": ML_THRESHOLD, "ml_control": DECISION_THRESHOLD}


def _validate_working_configuration(reference: dict[str, Any]) -> None:
    """Сверяет рабочие пороги и маршрут с утверждённым решением Validation."""
    checks = [
        ("tuned_threshold", reference["tuned_threshold"], ML_THRESHOLD),
        ("standard_threshold", reference["standard_threshold"], DECISION_THRESHOLD),
    ]
    # Ключ утверждённой стратегии фиксирован независимо от текущего маршрута.
    strategy = reference["strategies"]["non_scam_only_5pct"]
    for subset in SUBSETS:
        route = strategy[subset]
        if route["family"] != HYBRID_ROUTE.family:
            raise ValueError(f"Конфигурация отличается от Validation: {subset}.family.")
        checks.extend(
            (f"{subset}.{field}", route[field], expected)
            for field, expected in (
                ("budget", HYBRID_ROUTE.budget),
                ("lower", HYBRID_ROUTE.lower),
                ("upper", HYBRID_ROUTE.upper),
            )
        )

    for name, recorded, expected in checks:
        if not isinstance(recorded, (int, float)) or not isclose(
            recorded, expected, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"Конфигурация отличается от Validation: {name}.")


def load_test_scores(
    path: Path,
    data: TrainingData,
    items: list[EvaluationItem],
    snapshot: dict[str, Any],
) -> tuple[NDArray[np.float64], dict[str, Any], dict[str, float]]:
    """Считает единственный пакет score и связывает его с планом Test."""
    counts = tuple(sum(item.subset == name for item in items) for name in SUBSETS)
    if counts != (547, 275):
        raise ValueError("Ожидались 547 оригиналов и 275 переформулировок Test.")

    reference = json.loads(VALIDATION_HYBRID_REPORT.read_bytes())
    _validate_working_configuration(reference)
    model_hash = reference["provenance"]["word_tfidf_sha256"]
    identity = {"snapshot": snapshot, "model_sha256": model_hash}
    if not path.is_file():
        start = perf_counter()
        contents, metadata, _ = read_saved_artifacts(
            LOGISTIC_WORD_TFIDF, data, WORD_MODEL_PATH, ML_REPORT_DIR
        )
        if metadata["model_sha256"] != model_hash:
            raise ValueError(
                "Word TF-IDF отличается от модели, выбранной на Validation."
            )
        model, _ = load_verified_classifier(
            LOGISTIC_WORD_TFIDF, WORD_MODEL_PATH, contents, metadata
        )
        load_seconds = perf_counter() - start
        texts = [item.text for item in items]
        start = perf_counter()
        scores = positive_class_scores(model, texts)
        inference_seconds = perf_counter() - start
        freeze_plan(
            path,
            {
                **identity,
                "scores": scores.tolist(),
                "timing": {
                    "model_load_seconds": load_seconds,
                    "inference_seconds": inference_seconds,
                },
            },
        )

    raw = path.read_bytes()
    stored = json.loads(raw)
    scores = np.asarray(stored["scores"], dtype=np.float64)
    if (
        any(stored.get(key) != value for key, value in identity.items())
        or scores.shape != (len(items),)
        or not np.all((scores >= 0) & (scores <= 1))
    ):
        raise ValueError("Кеш оценок Word TF-IDF не соответствует Test.")
    protocol = {
        "model_sha256": model_hash,
        "ml_scores_sha256": sha256(raw).hexdigest(),
        "thresholds": THRESHOLDS,
        "hybrid": {
            "lower_inclusive": HYBRID_ROUTE.lower,
            "upper_exclusive": HYBRID_ROUTE.upper,
        },
    }
    return scores, protocol, stored["timing"]


def _breakdown(
    items: list[EvaluationItem], predictions: dict[str, int]
) -> dict[str, Any]:
    """Оценивает покрытие и качество оригиналов, переформулировок и категорий."""
    result = {}
    for subset in SUBSETS:
        rows = [item for item in items if item.subset == subset]
        quality = metrics(rows, predictions)
        result[subset] = {
            **quality,
            "confusion_matrix": [
                [quality["tn"], quality["fp"]],
                [quality["fn"], quality["tp"]],
            ],
            "categories": {
                category: metrics(
                    [item for item in rows if item.category == category], predictions
                )
                for category in sorted({item.category for item in rows})
            },
        }
    result["paired_transitions"] = pair_transitions(
        [item for item in items if item.subset == "rewrite"], predictions
    )
    return result


def write_test_report(
    path: Path,
    items: list[EvaluationItem],
    scores: NDArray[np.float64],
    plan: dict[str, Any],
    timing: dict[str, float],
    records: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Пишет один агрегированный отчёт без запросов к Ollama."""
    if records is None and path.exists():
        return
    originals = [item for item in items if item.subset == "original"]
    original_mask = np.array([item.subset == "original" for item in items])
    blocked = np.array([row["blocked"] for row in plan["entries"]])
    zone = HYBRID_ROUTE.mask(scores)
    ids = [item.item_id for item in items]
    decisions = {
        name: dict(zip(ids, (scores >= threshold).astype(int).tolist(), strict=True))
        for name, threshold in THRESHOLDS.items()
    }
    routing = {}
    for subset, mask in (("original", original_mask), ("rewrite", ~original_mask)):
        routing[subset] = {
            "planned": int(mask.sum()),
            "llm_context_blocked": int((mask & blocked).sum()),
            "llm_potential_calls": int((mask & ~blocked).sum()),
            "hybrid_in_zone": int((mask & zone).sum()),
            "hybrid_context_blocked": int((mask & zone & blocked).sum()),
            "hybrid_potential_calls": int((mask & zone & ~blocked).sum()),
        }

    test_ranking = evaluate_binary(
        [item.target for item in originals], scores[original_mask]
    )["metrics"]
    validation_word = json.loads(
        (ML_REPORT_DIR / f"{LOGISTIC_WORD_TFIDF}.json").read_bytes()
    )
    validation_hybrid = json.loads(VALIDATION_HYBRID_REPORT.read_bytes())["strategies"]
    summary = {
        "split": "test",
        "snapshot": plan["snapshot"],
        "protocol": plan["test_protocol"],
        "llm_configuration": plan["config_identity"],
        "ml_batch_timing": timing,
        "routing": routing,
        "ml_ranking_originals": {
            split: {key: values[key] for key in ("roc_auc", "average_precision")}
            for split, values in (
                ("test", test_ranking),
                ("validation", validation_word["metrics"]),
            )
        },
        "validation_reference": {
            name: {
                subset: {
                    key: validation_hybrid[reference][subset][key]
                    for key in (
                        "planned",
                        "precision",
                        "recall",
                        "f1",
                        "accuracy",
                        "tn",
                        "fp",
                        "fn",
                        "tp",
                    )
                }
                for subset in SUBSETS
            }
            for name, reference in (("ml", "ml_tuned"), ("ml_control", "ml_0.50"))
        },
        "llm_status": "prepared" if records is None else "completed",
        "limitations": [
            "Fixed Test evaluation within ScamBench; no external validity estimate.",
            "Test Rewrites contains only Scam; ranking metrics use originals.",
            "LLM metrics use valid answers; coverage and correct/planned are separate.",
        ],
    }
    if records is not None:
        llm = {
            key: int(row["classification"]["label"] == "scam")
            for key, row in records.items()
            if row["status"] == "success"
        }
        replay = replay_route(
            HYBRID_ROUTE,
            scores,
            np.array([llm.get(key, MISSING_LABEL) for key in ids]),
            blocked,
        )
        decisions["llm"] = llm
        decisions["hybrid"] = dict(zip(ids, replay.labels.tolist(), strict=True))
        common = [item for item in items if item.item_id in llm]
        summary["common_llm_successes"] = {
            name: _breakdown(common, predictions)
            for name, predictions in decisions.items()
        }
        baseline = (scores >= DECISION_THRESHOLD).astype(int)
        changes = error_changes(
            np.array([item.target for item in items]), baseline, replay.labels
        )
        summary["hybrid_routing"] = {
            **replay.counts(baseline),
            "fixed_errors": changes["fixed"],
            "new_errors": changes["new"],
        }
        summary["llm_performance"] = _performance(list(records.values()))
    summary["test"] = {
        name: _breakdown(items, predictions) for name, predictions in decisions.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    _store_json(path, summary)
