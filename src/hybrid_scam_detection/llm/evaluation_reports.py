"""Агрегаты покрытия, сравнение с ML и результаты парной оценки."""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix

from hybrid_scam_detection.common.file_io import format_json, write_csv
from hybrid_scam_detection.llm.evaluation_cache import STATS
from hybrid_scam_detection.llm.evaluation_data import EvaluationItem
from hybrid_scam_detection.ml.constants import (
    LOGISTIC_WORD_TFIDF,
    ML_REPORT_DIR,
    MODEL_DIR,
)
from hybrid_scam_detection.ml.dataset import TrainingData
from hybrid_scam_detection.ml.evaluation import (
    compare_validation_metrics,
    load_verified_classifier,
    positive_class_scores,
    read_saved_artifacts,
)
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD, evaluate_binary

SUBSETS = ("original", "rewrite")


def _ratio(numerator: int, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def metrics(items: list[EvaluationItem], predictions: dict[str, int]) -> dict[str, Any]:
    """Учитывает покрытие без подстановки метки за отсутствующий ответ."""
    covered = [x for x in items if x.item_id in predictions]
    target = [x.target for x in covered]
    predicted = [predictions[x.item_id] for x in covered]
    if covered:
        tn, fp, fn, tp = map(
            int, confusion_matrix(target, predicted, labels=[0, 1]).ravel()
        )
    else:
        tn = fp = fn = tp = 0
    correct = tn + tp
    only_scam = bool(items) and all(item.subset == "rewrite" for item in items)
    return {
        "planned": len(items),
        "covered": len(covered),
        "coverage": _ratio(len(covered), len(items)),
        "correct": correct,
        "errors": fp + fn,
        "missing": len(items) - len(covered),
        "correct_over_planned": _ratio(correct, len(items)),
        "precision": None if only_scam else _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": None if only_scam else _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": None if only_scam else _ratio(correct, len(covered)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def pair_transitions(
    rewrites: list[EvaluationItem], predictions: dict[str, int]
) -> dict[str, int]:
    """Считает переходы Scam и неполные пары отдельно."""
    counts = {"1_to_1": 0, "1_to_0": 0, "0_to_1": 0, "0_to_0": 0, "incomplete": 0}
    for rewrite in rewrites:
        original = predictions.get(rewrite.original_id)
        changed = predictions.get(rewrite.item_id)
        key = (
            "incomplete"
            if original is None or changed is None
            else (f"{original}_to_{changed}")
        )
        counts[key] += 1
    return counts


def _distribution(values: list[float | int]) -> dict[str, int | float | None]:
    """Сводит только реально присутствующие замеры."""
    return {
        "count": len(values),
        "sum": float(sum(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "mean": float(np.mean(values)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
        "max": float(max(values)) if values else None,
    }


def _performance(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Разделяет HTTP-замеры успехов, длительность попыток и скорость генерации."""
    successful = [r for r in records if r["status"] == "success"]
    speed_pairs = [
        (r["eval_count"], r["eval_seconds"])
        for r in successful
        if r.get("eval_count") is not None and r.get("eval_seconds", 0)
    ]
    fields = {
        key: _distribution([r[key] for r in successful if r.get(key) is not None])
        for key in STATS
    }
    return {
        "statuses": dict(Counter(r["status"] for r in records)),
        "attempt_elapsed_seconds": _distribution(
            [
                r["elapsed_seconds"]
                for r in records
                if r.get("elapsed_seconds") is not None
            ]
        ),
        "stats": fields,
        "tokens_per_second": _ratio(
            sum(tokens for tokens, _ in speed_pairs),
            sum(seconds for _, seconds in speed_pairs),
        ),
        "generation_rate_sample_count": len(speed_pairs),
    }


def _ml_predictions(
    data: TrainingData, rewrites: list[EvaluationItem]
) -> dict[str, int]:
    """Проверяет прежние метрики оригиналов и повторяет TF-IDF на rewrites."""
    name = LOGISTIC_WORD_TFIDF
    path = MODEL_DIR / f"{name}.joblib"
    model_bytes, metadata, saved = read_saved_artifacts(name, data, path, ML_REPORT_DIR)
    for key in ("classifier_parameters", "vectorization"):
        if metadata[key] != saved[key]:
            raise ValueError("Конфигурация Word TF-IDF расходится с отчётом.")
    model, _ = load_verified_classifier(name, path, model_bytes, metadata)
    original_scores = positive_class_scores(model, data.validation.texts)
    actual = evaluate_binary(data.validation.targets, original_scores)
    if compare_validation_metrics(actual, saved):
        raise ValueError(
            "Метрики Word TF-IDF расходятся с исходной оценкой Validation."
        )
    rewrite_scores = positive_class_scores(model, [r.text for r in rewrites])
    return {
        **dict(
            zip(
                data.validation.message_ids,
                (original_scores >= DECISION_THRESHOLD).astype(int).tolist(),
                strict=True,
            )
        ),
        **dict(
            zip(
                (r.item_id for r in rewrites),
                (rewrite_scores >= DECISION_THRESHOLD).astype(int).tolist(),
                strict=True,
            )
        ),
    }


def _compare(
    items: list[EvaluationItem], llm: dict[str, int], ml: dict[str, int]
) -> list[dict[str, Any]]:
    """Формирует три сравнимых строки на каждый поднабор."""
    common = [item for item in items if item.item_id in llm]
    return [
        {"model": "Qwen3", "scope": "all_planned", **metrics(items, llm)},
        {"model": LOGISTIC_WORD_TFIDF, "scope": "all_planned", **metrics(items, ml)},
        {
            "model": LOGISTIC_WORD_TFIDF,
            "scope": "llm_success_only",
            **metrics(common, ml),
        },
    ]


def _errors(
    items: list[EvaluationItem], llm: dict[str, int], ml: dict[str, int]
) -> dict:
    """Различает общие и раздельные ошибки на одинаковых объектах."""
    common = [item for item in items if item.item_id in llm]
    llm_errors = {x.item_id for x in common if llm[x.item_id] != x.target}
    ml_errors = {x.item_id for x in common if ml[x.item_id] != x.target}
    return {
        "compared": len(common),
        "shared": len(llm_errors & ml_errors),
        "llm_only": len(llm_errors - ml_errors),
        "ml_only": len(ml_errors - llm_errors),
        "both_correct": len(common) - len(llm_errors | ml_errors),
    }


def _review_queue(
    items: list[EvaluationItem], llm: dict[str, int], ml: dict[str, int], rule: dict
) -> list[dict[str, str]]:
    """Формирует локальную небольшую очередь по заранее записанному правилу."""
    queue = []
    for subset in SUBSETS:
        buckets: list[list[str]] = [[], [], []]
        for item in items:
            key = item.item_id
            if item.subset != subset or key not in llm:
                continue
            if llm[key] == item.target:
                buckets[2].append(key)
            else:
                buckets[int(ml[key] == item.target)].append(key)
        selected = {key for bucket in buckets for key in bucket[:2]}
        ordered = [x.item_id for x in items if x.subset == subset and x.item_id in llm]
        for key in ordered:
            if len(selected) >= rule["n_per_subset"]:
                break
            selected.add(key)
        for key in ordered:
            if key in selected:
                index = next(i for i, bucket in enumerate(buckets) if key in bucket)
                queue.append(
                    {"item_id": key, "subset": subset, "stratum": rule["strata"][index]}
                )
    return queue


def _store_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(format_json(value), encoding="utf-8")
    temporary.replace(path)


def write_reports(
    data: TrainingData,
    items: list[EvaluationItem],
    records: dict[str, dict[str, Any]],
    plan: dict[str, Any],
    artifact_dir: Path,
    report_dir: Path,
) -> None:
    """Пишет публичные агрегаты и закрытый список примеров для ревью."""
    originals = [x for x in items if x.subset == "original"]
    rewrites = [x for x in items if x.subset == "rewrite"]
    llm = {
        key: int(r["classification"]["label"] == "scam")
        for key, r in records.items()
        if r["status"] == "success"
    }
    ml = _ml_predictions(data, rewrites)
    comparison, categories, overlap = [], [], {}
    for subset, entries in (("original", originals), ("rewrite", rewrites)):
        comparison.extend(
            {"subset": subset, **row} for row in _compare(entries, llm, ml)
        )
        overlap[subset] = {"all": _errors(entries, llm, ml), "by_category": {}}
        for category in sorted({x.category for x in entries}):
            chosen = [x for x in entries if x.category == category]
            categories.extend(
                {"subset": subset, "category": category, **row}
                for row in _compare(chosen, llm, ml)
            )
            overlap[subset]["by_category"][category] = _errors(chosen, llm, ml)

    comparable_rewrites = [
        x for x in rewrites if x.item_id in llm and x.original_id in llm
    ]
    pairs = {
        "llm_all_pairs": pair_transitions(rewrites, llm),
        "ml_all_pairs": pair_transitions(rewrites, ml),
        "ml_on_completed_llm_pairs": pair_transitions(comparable_rewrites, ml),
    }
    new = [r for r in records.values() if r.get("started_at")]
    pilot = [r for r in records.values() if r.get("source") == "pilot"]
    wall = None
    if new:
        last = max(r.get("finished_at", r["started_at"]) for r in new)
        wall = (
            datetime.fromisoformat(last)
            - datetime.fromisoformat(min(r["started_at"] for r in new))
        ).total_seconds()
    queue = _review_queue(items, llm, ml, plan["manual_review"])
    _store_json(
        artifact_dir / "manual_review_queue.json",
        {
            **plan["manual_review"],
            "items": queue,
        },
    )
    summary = {
        "provenance": plan["snapshot"],
        "algorithm_version": plan["algorithm_version"],
        "llm": plan["config_identity"],
        "ml_threshold": DECISION_THRESHOLD,
        "context_method": plan["context_method"],
        "planned": len(items),
        "new_attempts": len(new),
        "pilot_reused": len(pilot),
        "coverage_by_status": dict(Counter(r["status"] for r in records.values())),
        "unavailable_by_reason": dict(
            Counter(r["reason"] for r in records.values() if r["status"] != "success")
        ),
        "comparison": comparison,
        "error_overlap": overlap,
        "paired_transitions": pairs,
        "timing": {
            "new": _performance(new),
            "pilot_historical": _performance(pilot),
            "first_attempt_to_last_finish_seconds_including_pauses": wall,
        },
        "manual_review": {**plan["manual_review"], "queued": len(queue)},
        "limitations": [
            "Context is estimated; stop does not rule out input truncation.",
            "Missing results are left unclassified.",
            "Rewrites inherit Scam labels; only positive-class recall is measured.",
            "Validation only. No threshold selection or hybrid decisions.",
        ],
    }
    review_path = artifact_dir / "manual_review_summary.json"
    if review_path.is_file():
        findings = json.loads(review_path.read_text(encoding="utf-8"))
        keys = {
            "reviewed",
            "grounded",
            "unsupported_claim",
            "concise",
            "redundant_flags",
        }
        if (
            not isinstance(findings, dict)
            or findings.keys() != keys
            or findings["reviewed"] != len(queue)
            or any(
                type(n) is not int or not 0 <= n <= len(queue)
                for n in findings.values()
            )
        ):
            raise ValueError("Некорректные агрегаты ручной проверки.")
        summary["manual_review"]["findings"] = findings

    report_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("comparison.csv", comparison),
        ("category_metrics.csv", categories),
    ):
        path = report_dir / name
        temp = path.with_suffix(".tmp")
        write_csv(temp, tuple(rows[0]), rows)
        temp.replace(path)
    _store_json(report_dir / "summary.json", summary)
