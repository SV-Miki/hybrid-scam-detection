"""Воспроизводит сравнение ML, LLM и девяти каскадов на Validation."""

import argparse
import json
import sqlite3
import sys
from hashlib import sha256
from math import isclose
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hybrid_scam_detection.common.file_io import sha256_file
from hybrid_scam_detection.hybrid.reports import write_reports
from hybrid_scam_detection.llm.evaluate import REPORT_DIR as LLM_REPORT_DIR
from hybrid_scam_detection.llm.evaluate import read_completed_validation
from hybrid_scam_detection.llm.evaluation_data import (
    PREPARED_MANIFEST,
    REWRITES_DIR,
    EvaluationItem,
    load_evaluation_data,
)
from hybrid_scam_detection.ml.constants import (
    LOGISTIC_WORD_TFIDF,
    ML_REPORT_DIR,
    MODEL_DIR,
)
from hybrid_scam_detection.ml.dataset import TrainingData
from hybrid_scam_detection.ml.evaluation import (
    METRIC_TOLERANCE,
    compare_validation_metrics,
    load_verified_classifier,
    positive_class_scores,
    read_saved_artifacts,
)
from hybrid_scam_detection.ml.metrics import evaluate_binary
from hybrid_scam_detection.ml.rewrite_evaluation import REPORT_DIR as REWRITE_REPORT_DIR
from hybrid_scam_detection.ml.rewrite_evaluation import paired_metrics

PRELIMINARY_DIR = Path("artifacts/routing_preliminary/5.5.2b")
REPORT_DIR = Path("reports/hybrid/validation")
LOCAL_DIR = Path("artifacts/hybrid_validation/5.6")


def _same_metric(value: int | float | None, reference: int | float | None) -> bool:
    """Сравнивает величины с допуском прежней проверки ML."""
    if type(value) is int or value is None or reference is None:
        return value == reference
    return isclose(value, reference, abs_tol=METRIC_TOLERANCE, rel_tol=METRIC_TOLERANCE)


def _score(
    data: TrainingData, rewrites: list[EvaluationItem], previous: dict[str, Any]
) -> tuple[NDArray[np.float64], str, dict[str, float]]:
    """Сверяет ML-артефакт и повторяет предсказания для двух поднаборов."""
    name = LOGISTIC_WORD_TFIDF
    path = MODEL_DIR / f"{name}.joblib"
    raw, metadata, saved = read_saved_artifacts(name, data, path, ML_REPORT_DIR)
    if any(
        metadata[key] != saved[key]
        for key in ("classifier_parameters", "vectorization")
    ):
        raise ValueError("Метаданные Word TF-IDF расходятся с параметрами отчёта.")
    if metadata["model_sha256"] != previous["models"][name]["model_sha256"]:
        raise ValueError(
            "Word TF-IDF не совпадает с моделью из оценки переформулировок."
        )

    start = perf_counter()
    model, _ = load_verified_classifier(name, path, raw, metadata)
    load_seconds = perf_counter() - start

    start = perf_counter()
    original_scores = positive_class_scores(model, data.validation.texts)
    original_seconds = perf_counter() - start

    start = perf_counter()
    rewrite_scores = positive_class_scores(model, [item.text for item in rewrites])
    rewrite_seconds = perf_counter() - start

    original = evaluate_binary(data.validation.targets, original_scores)
    indices = {key: i for i, key in enumerate(data.validation.message_ids)}
    paired_originals = original_scores[[indices[item.original_id] for item in rewrites]]
    rewrite = paired_metrics(paired_originals, rewrite_scores)

    reference = next(row for row in previous["comparison"] if row["model_id"] == name)
    if compare_validation_metrics(original, saved) or any(
        not _same_metric(value, reference[key]) for key, value in rewrite.items()
    ):
        raise ValueError("Повторные метрики Word TF-IDF расходятся с прежними.")

    timing = {
        "classifier_load_seconds": load_seconds,
        "original_batch_predict_seconds": original_seconds,
        "rewrite_batch_predict_seconds": rewrite_seconds,
    }
    return (
        np.concatenate((original_scores, rewrite_scores)),
        metadata["model_sha256"],
        timing,
    )


def _check_rewrite_snapshot(rewrite_report: dict[str, Any]) -> None:
    """Сверяет происхождение отчёта о переформулировках с локальным снимком."""
    provenance = rewrite_report["provenance"]
    rewrite_manifest = json.loads((REWRITES_DIR / "manifest.json").read_bytes())
    expected = {
        key: value for key, value in rewrite_manifest.items() if key != "output_sha256"
    }
    if provenance != expected or provenance["prepared_manifest_sha256"] != sha256_file(
        PREPARED_MANIFEST
    ):
        raise ValueError("Происхождение отчёта о переформулировках не совпадает.")


def run() -> None:
    """Выполняет офлайн-анализ и сохраняет только результаты нового исследования."""
    data, items, snapshot = load_evaluation_data()
    rewrites = [item for item in items if item.subset == "rewrite"]
    if (len(data.validation.texts), len(rewrites)) != (548, 276):
        raise ValueError("Ожидались 548 оригиналов и 276 прямых переформулировок.")

    llm_report = json.loads((LLM_REPORT_DIR / "summary.json").read_bytes())
    rewrite_report = json.loads((REWRITE_REPORT_DIR / "summary.json").read_bytes())
    preliminary_path = PRELIMINARY_DIR / "summary.json"
    _check_rewrite_snapshot(rewrite_report)
    plan, records, plan_hash, db_hash = read_completed_validation(
        items, snapshot, llm_report
    )
    scores, model_hash, timing = _score(data, rewrites, rewrite_report)
    provenance = {
        **snapshot,
        "word_tfidf_sha256": model_hash,
        "llm_plan_sha256": plan_hash,
        "llm_sqlite_sha256": db_hash,
        "llm_configuration": plan["config_identity"],
    }
    preliminary = None
    if preliminary_path.is_file():
        raw = preliminary_path.read_bytes()
        preliminary = json.loads(raw)
        if (
            preliminary["model_id"] != LOGISTIC_WORD_TFIDF
            or preliminary["model_sha256"] != model_hash
            or preliminary["snapshot"]
            != {
                **rewrite_report["provenance"],
                "validation_rewrites_csv_sha256": snapshot["rewrites_sha256"],
            }
        ):
            raise ValueError(
                "Происхождение предварительного исследования не совпадает."
            )
        provenance["preliminary_summary_sha256"] = sha256(raw).hexdigest()

    write_reports(
        items,
        scores,
        plan["entries"],
        records,
        llm_report,
        provenance,
        timing,
        REPORT_DIR,
        LOCAL_DIR,
        preliminary=preliminary,
    )


def main(argv: list[str] | None = None) -> int:
    """Запускает исследование без подключения к Ollama."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        run()
    except (OSError, sqlite3.Error, ValueError, KeyError, StopIteration) as error:
        print(f"Не удалось завершить исследование: {error}", file=sys.stderr)
        return 1
    print(f"Агрегированные отчёты записаны в {REPORT_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
