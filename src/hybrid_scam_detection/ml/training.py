"""Обучение на Train, оценка на Validation и сохранение эксперимента."""

from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from warnings import WarningMessage, catch_warnings, simplefilter, warn_explicit

import joblib
import numpy as np
from catboost import CatBoostClassifier
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from hybrid_scam_detection.common.file_io import format_json, sha256_file
from hybrid_scam_detection.data.constants import CLASS_LABELS, DATASET_ID
from hybrid_scam_detection.ml.constants import (
    CATBOOST_STRUCTURED_EMBEDDINGS,
    DEFAULT_BATCH_SIZE,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_MODEL_IDS,
    LOGISTIC_FORMAT,
    TFIDF_MODEL_IDS,
)
from hybrid_scam_detection.ml.dataset import Partition, TrainingData
from hybrid_scam_detection.ml.features import (
    COUNT_FEATURE_NAMES,
    FORMAT_FEATURE_DEFINITIONS,
    FORMAT_FEATURE_NAMES,
    STRUCTURED_FEATURE_DEFINITIONS,
    STRUCTURED_FEATURE_NAMES,
    build_semantic_features,
    semantic_feature_metadata,
)
from hybrid_scam_detection.ml.metrics import (
    DECISION_THRESHOLD,
    POSITIVE_LABEL,
    evaluate_binary,
)
from hybrid_scam_detection.ml.models import create_model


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


type NumericInput = NDArray[np.float32] | NDArray[np.float64]


def _semantic_inputs(
    data: TrainingData, model_id: str, cache_dir: Path
) -> tuple[NumericInput, NumericInput, dict[str, Any]]:
    """Загружает проверенные матрицы и строит входы без запуска энкодера."""
    from hybrid_scam_detection.ml.embedding_cache import (
        cache_model_identity,
        encoder_config,
        load_partition_embeddings,
    )

    start = perf_counter()
    train_vectors, train_info = load_partition_embeddings(data, "train", cache_dir)
    validation_vectors, validation_info = load_partition_embeddings(
        data, "validation", cache_dir
    )
    cache_seconds = perf_counter() - start

    include_structured = model_id == CATBOOST_STRUCTURED_EMBEDDINGS
    start = perf_counter()
    train_input = build_semantic_features(
        data.train.texts, train_vectors, include_structured=include_structured
    )
    validation_input = build_semantic_features(
        data.validation.texts, validation_vectors, include_structured=include_structured
    )
    feature_seconds = perf_counter() - start

    metadata = {
        **semantic_feature_metadata(include_structured=include_structured),
        "input_dtype": str(train_input.dtype),
        "encoder_config": encoder_config(DEFAULT_BATCH_SIZE),
        "embedding_cache": {
            split: cache_model_identity(info)
            for split, info in (("train", train_info), ("validation", validation_info))
        },
        "input_shapes": {
            "train": list(train_input.shape),
            "validation": list(validation_input.shape),
        },
        "cache_load_seconds": cache_seconds,
        "feature_matrix_seconds": feature_seconds,
        "prediction_includes_encoder": False,
        "validation_embedding_generation_reference": validation_info["generation"],
    }

    return train_input, validation_input, metadata


def _semantic_importance(importances: dict[str, float]) -> dict[str, Any]:
    """Готовит компактное публичное представление важностей."""
    structured = {k: v for k, v in importances.items() if k in STRUCTURED_FEATURE_NAMES}
    semantic = {k: v for k, v in importances.items() if k not in structured}
    ranked = sorted(semantic, key=semantic.__getitem__, reverse=True)

    return {
        "structured_feature_importances": structured,
        "importance_group_totals": {
            "structured": sum(structured.values()),
            "embeddings": sum(semantic.values()),
        },
        "embedding_components_used": sum(value > 0 for value in semantic.values()),
        "top_embedding_importances": {name: semantic[name] for name in ranked[:10]},
    }


def _describe_classifier(
    model: DummyClassifier | Pipeline | CatBoostClassifier,
    model_id: str,
    data: TrainingData,
    semantic_metadata: dict[str, Any],
    recorded: list[WarningMessage],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Собирает параметры и результаты диагностики обученной модели."""
    classifier = (
        model.named_steps["classifier"] if isinstance(model, Pipeline) else model
    )
    metadata = {
        **semantic_metadata,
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
        if not semantic_metadata:
            metadata["feature_names"] = STRUCTURED_FEATURE_NAMES
        if not semantic_metadata or model_id == CATBOOST_STRUCTURED_EMBEDDINGS:
            metadata["feature_definitions"] = STRUCTURED_FEATURE_DEFINITIONS
        metadata["resolved_classifier_parameters"] = classifier.get_all_params()
        metadata["tree_count"] = int(classifier.tree_count_)
        feature_effects["feature_importance_method"] = "PredictionValuesChange"
        feature_effects["feature_importances"] = dict(
            zip(
                metadata["feature_names"],
                classifier.feature_importances_.tolist(),
                strict=True,
            )
        )

    return metadata, feature_effects


def _check_output_paths(*paths: Path) -> None:
    """Защищает уже существующие результаты обучения от перезаписи."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ValueError(
                f"Выходной путь уже занят — {path}. "
                "Укажите свободные каталоги через --model-dir и --report-dir."
            )


def train_and_save(
    data: TrainingData,
    model_id: str,
    model_dir: Path,
    report_dir: Path,
    *,
    embedding_cache_dir: Path = EMBEDDING_CACHE_DIR,
) -> dict[str, Any]:
    """Обучает модель, измеряет Validation и сохраняет агрегаты."""
    model_path = model_dir / f"{model_id}.joblib"
    metadata_path = model_dir / f"{model_id}.metadata.json"
    report_path = report_dir / f"{model_id}.json"
    _check_output_paths(model_path, metadata_path, report_path)

    if set(data.train.targets) != set(CLASS_LABELS.values()):
        raise ValueError("Для обучения в Train должны присутствовать оба класса.")

    model = create_model(model_id)
    train_input: tuple[str, ...] | NumericInput = data.train.texts
    validation_input: tuple[str, ...] | NumericInput = data.validation.texts
    semantic_metadata = {}
    if model_id in EMBEDDING_MODEL_IDS:
        train_input, validation_input, semantic_metadata = _semantic_inputs(
            data, model_id, embedding_cache_dir
        )

    # CatBoost принимает список меток, но отклоняет кортеж из читателя.
    targets = list(data.train.targets)
    with catch_warnings(record=True) as recorded:
        simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(train_input, targets)
        training_seconds = perf_counter() - start

    for warning in recorded:
        warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )

    positive_column = model.classes_.tolist().index(POSITIVE_LABEL)
    start = perf_counter()
    probabilities = model.predict_proba(validation_input)
    prediction_seconds = perf_counter() - start
    scores = probabilities[:, positive_column]

    metadata, feature_effects = _describe_classifier(
        model, model_id, data, semantic_metadata, recorded
    )
    report_metadata = metadata.copy()
    if semantic_metadata:
        report_metadata.pop("feature_names")
        metadata.update(feature_effects)
        feature_effects = {
            "feature_importance_method": "PredictionValuesChange",
            **_semantic_importance(feature_effects["feature_importances"]),
        }

    report = {
        **report_metadata,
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

    _check_output_paths(model_path, metadata_path, report_path)
    for path in (model_path, metadata_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    metadata["model_sha256"] = sha256_file(model_path)
    metadata_path.write_text(format_json(metadata), encoding="utf-8")
    report_path.write_text(format_json(report), encoding="utf-8")
    return report
