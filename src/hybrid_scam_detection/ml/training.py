"""Обучение на Train, оценка на Validation и сохранение эксперимента."""

from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from warnings import catch_warnings, simplefilter, warn_explicit

import joblib
from catboost import CatBoostClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from hybrid_scam_detection.common.file_io import format_json, sha256_file
from hybrid_scam_detection.data.constants import CLASS_LABELS, DATASET_ID
from hybrid_scam_detection.ml.dataset import Partition, TrainingData
from hybrid_scam_detection.ml.features import (
    COUNT_FEATURE_NAMES,
    FORMAT_FEATURE_DEFINITIONS,
    FORMAT_FEATURE_NAMES,
    STRUCTURED_FEATURE_DEFINITIONS,
    STRUCTURED_FEATURE_NAMES,
)
from hybrid_scam_detection.ml.metrics import (
    DECISION_THRESHOLD,
    POSITIVE_LABEL,
    evaluate_binary,
)
from hybrid_scam_detection.ml.models import (
    LOGISTIC_FORMAT,
    TFIDF_MODEL_IDS,
    create_model,
)


def _partition_summary(partition: Partition) -> dict[str, Any]:
    """Сводит размер выборки и численность каждого класса."""
    counts = Counter(partition.targets)
    return {
        "count": len(partition.targets),
        "class_counts": {name: counts[label] for name, label in CLASS_LABELS.items()},
    }


def _tfidf_summary(transformer: TfidfVectorizer | FeatureUnion) -> dict[str, Any]:
    """Описывает параметры и размерность без выгрузки словарей."""
    is_union = isinstance(transformer, FeatureUnion)
    vectorizers = (
        transformer.transformer_list
        if is_union
        else [(transformer.analyzer, transformer)]
    )
    summary = {}
    for name, vectorizer in vectorizers:
        params = vectorizer.get_params(deep=False)
        params.pop("vocabulary")
        params["dtype"] = params["dtype"].__name__
        summary[name] = {
            "parameters": params,
            "feature_count": len(vectorizer.vocabulary_),
        }

    return {
        "combination": "FeatureUnion" if is_union else None,
        "transformer_weights": transformer.transformer_weights if is_union else None,
        "vectorizers": summary,
        "total_features": sum(item["feature_count"] for item in summary.values()),
    }


def train_and_save(
    data: TrainingData, model_id: str, model_dir: Path, report_dir: Path
) -> dict[str, Any]:
    """Обучает модель, измеряет Validation и сохраняет агрегаты."""
    if set(data.train.targets) != set(CLASS_LABELS.values()):
        raise ValueError("Для обучения в Train должны присутствовать оба класса.")

    model = create_model(model_id)
    # CatBoost принимает список меток, но отклоняет кортеж из читателя.
    targets = list(data.train.targets)
    with catch_warnings(record=True) as recorded:
        simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(data.train.texts, targets)
        training_seconds = perf_counter() - start

    for warning in recorded:
        warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )

    positive_column = model.classes_.tolist().index(POSITIVE_LABEL)
    start = perf_counter()
    probabilities = model.predict_proba(data.validation.texts)
    prediction_seconds = perf_counter() - start
    scores = probabilities[:, positive_column]

    classifier = (
        model.named_steps["classifier"] if isinstance(model, Pipeline) else model
    )
    metadata = {
        "model_id": model_id,
        "classifier_parameters": classifier.get_params(deep=False),
        "dataset_id": DATASET_ID,
        "dataset_revision": data.revision,
        "split_manifest_sha256": data.manifest_sha256,
        "classification_threshold": DECISION_THRESHOLD,
        "library_versions": {
            name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")
        },
    }
    feature_effects = {}
    if isinstance(classifier, LogisticRegression):
        metadata["classifier_parameters"].pop("penalty", None)
        metadata["classifier_parameters"]["regularization"] = "l2"

    if model_id == LOGISTIC_FORMAT:
        metadata["feature_names"] = FORMAT_FEATURE_NAMES
        metadata["feature_definitions"] = FORMAT_FEATURE_DEFINITIONS
        metadata["transformations"] = [
            {"name": "extract_format_features", "features": FORMAT_FEATURE_NAMES},
            {"name": "log1p", "features": COUNT_FEATURE_NAMES},
            {
                "name": "StandardScaler",
                "parameters": model.named_steps["scaler"].get_params(),
            },
        ]
        feature_effects["standardized_coefficients"] = dict(
            zip(FORMAT_FEATURE_NAMES, classifier.coef_[0].tolist(), strict=True)
        )

    if model_id in TFIDF_MODEL_IDS:
        metadata["vectorization"] = _tfidf_summary(model.named_steps["tfidf"])
        metadata["n_iter"] = classifier.n_iter_.tolist()
        metadata["convergence_warning"] = any(
            issubclass(warning.category, ConvergenceWarning) for warning in recorded
        )

    if isinstance(classifier, CatBoostClassifier):
        metadata["library_versions"]["catboost"] = version("catboost")
        metadata["feature_names"] = STRUCTURED_FEATURE_NAMES
        metadata["feature_definitions"] = STRUCTURED_FEATURE_DEFINITIONS
        metadata["resolved_classifier_parameters"] = classifier.get_all_params()
        metadata["tree_count"] = int(classifier.tree_count_)
        feature_effects["feature_importance_method"] = "PredictionValuesChange"
        feature_effects["feature_importances"] = dict(
            zip(
                STRUCTURED_FEATURE_NAMES,
                classifier.feature_importances_.tolist(),
                strict=True,
            )
        )

    report = {
        **metadata,
        **feature_effects,
        "training_split": "train",
        "evaluation_split": "validation",
        "train": _partition_summary(data.train),
        "validation": _partition_summary(data.validation),
        "primary_metric": "f1",
        **evaluate_binary(data.validation.targets, scores),
        "positive_score_range": {
            "min": float(scores.min()),
            "max": float(scores.max()),
        },
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,
    }

    model_path = model_dir / f"{model_id}.joblib"
    metadata_path = model_dir / f"{model_id}.metadata.json"
    report_path = report_dir / f"{model_id}.json"
    for path in (model_path, metadata_path, report_path):
        if path.is_symlink():
            raise ValueError("Выходные файлы не должны быть символическими ссылками.")

        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    metadata["model_sha256"] = sha256_file(model_path)
    metadata_path.write_text(format_json(metadata), encoding="utf-8")
    report_path.write_text(format_json(report), encoding="utf-8")
    return report
