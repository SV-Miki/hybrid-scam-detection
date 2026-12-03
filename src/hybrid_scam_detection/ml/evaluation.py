"""Повторная оценка сохранённых моделей и агрегированный анализ ошибок."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from catboost import CatBoostClassifier
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from hybrid_scam_detection.common.file_io import format_json, write_csv
from hybrid_scam_detection.data.constants import CATEGORIES, DATASET_ID
from hybrid_scam_detection.ml.artifacts import read_verified_model_bytes
from hybrid_scam_detection.ml.constants import (
    CATBOOST_STRUCTURED,
    CATBOOST_STRUCTURED_EMBEDDINGS,
    DEFAULT_BATCH_SIZE,
    DUMMY_PRIOR,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_MODEL_IDS,
    LOGISTIC_FORMAT,
    LOGISTIC_WORD_CHAR_TFIDF,
    MODEL_IDS,
)
from hybrid_scam_detection.ml.dataset import TrainingData
from hybrid_scam_detection.ml.features import (
    build_semantic_features,
    extract_format_features,
    semantic_feature_metadata,
)
from hybrid_scam_detection.ml.metrics import (
    DECISION_THRESHOLD,
    POSITIVE_LABEL,
    evaluate_binary,
)
from hybrid_scam_detection.ml.plots import PLOT_FILES, write_comparison_plots

# Импортируемые модели имеют одинаковый порог, сравниваем только погрешность вычислений.
METRIC_TOLERANCE = 1e-9
MIN_PROFILE_SIZE = 5
CATEGORY_NAMES = tuple(sorted(set(CATEGORIES.values())))
KNOWN_CATEGORIES = {*CATEGORY_NAMES, "missing", "unknown"}
PUBLIC_FILES = (
    "comparison.csv",
    "category_metrics.csv",
    "error_overlap.csv",
    "summary.json",
    *PLOT_FILES,
)


@dataclass(frozen=True)
class ModelEvaluation:
    """Агрегаты и оценки одной модели для анализа в памяти."""

    comparison: dict[str, Any]
    scores: NDArray[np.float64]
    differences: dict[str, Any]


def _read_object(path: Path) -> dict[str, Any]:
    """Читает JSON-объект с метаданными или агрегатами эксперимента."""
    contents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contents, dict):
        raise ValueError(f"{path.name} должен содержать JSON-объект.")

    return contents


def _check_identity(
    record: dict[str, Any], name: str, data: TrainingData, path: Path
) -> None:
    """Проверяет, что запись соответствует модели и утверждённому разбиению."""
    expected = {
        "model_id": name,
        "dataset_id": DATASET_ID,
        "dataset_revision": data.revision,
        "split_manifest_sha256": data.manifest_sha256,
        "classification_threshold": DECISION_THRESHOLD,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{path.name}: не соответствует поле {key}.")


def compare_validation_metrics(
    actual: dict[str, Any], saved: dict[str, Any]
) -> dict[str, Any]:
    """Определяет расхождения, превышающие погрешность вычислений."""
    saved_metrics = saved.get("metrics")
    if not isinstance(saved_metrics, dict):
        raise ValueError("В исходном отчёте отсутствуют метрики.")

    differences = {}
    for key, value in actual["metrics"].items():
        if key not in saved_metrics:
            raise ValueError(f"В исходном отчёте отсутствует метрика {key}.")

        reference = saved_metrics[key]
        if reference is not None and (
            type(reference) not in (float, int) or not isfinite(reference)
        ):
            raise ValueError(f"Метрика {key} в исходном отчёте имеет неверный тип.")

        if value is None or reference is None:
            matches = reference is value
        else:
            matches = isclose(
                reference, value, abs_tol=METRIC_TOLERANCE, rel_tol=METRIC_TOLERANCE
            )

        if not matches:
            differences[key] = {"saved": reference, "recomputed": value}

    reference_matrix = saved.get("confusion_matrix")
    if (
        not isinstance(reference_matrix, list)
        or len(reference_matrix) != 2
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or any(type(count) is not int or count < 0 for count in row)
            for row in reference_matrix
        )
    ):
        raise ValueError("В исходном отчёте некорректная матрица ошибок.")

    if actual["confusion_matrix"] != reference_matrix:
        differences["confusion_matrix"] = {
            "saved": reference_matrix,
            "recomputed": actual["confusion_matrix"],
        }

    return differences


def _metadata_object(
    parent: dict[str, Any], key: str, model_name: str, *, prefix: str = ""
) -> dict[str, Any]:
    """Читает вложенный объект с диагностикой по имени модели и поля."""
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{model_name}: поле {prefix}{key} должно быть объектом.")

    return value


def semantic_validation_input(
    name: str,
    data: TrainingData,
    metadata: dict[str, Any],
    embeddings: tuple[NDArray[np.float32], dict[str, Any]],
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Сверяет входы Validation с контрактом числового классификатора."""
    from hybrid_scam_detection.ml.embedding_cache import (
        cache_model_identity,
        encoder_config,
    )

    vectors, cache_info = embeddings
    include_structured = name == CATBOOST_STRUCTURED_EMBEDDINGS
    saved_config = _metadata_object(metadata, "encoder_config", name)
    expected_config = {
        key: cache_info[key] for key in encoder_config(DEFAULT_BATCH_SIZE)
    }
    if saved_config != expected_config:
        raise ValueError(f"{name}: не соответствует поле encoder_config.")

    expected = semantic_feature_metadata(include_structured=include_structured)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{name}: не соответствует поле {key}.")

    identity = _metadata_object(metadata, "embedding_cache", name)
    validation_identity = _metadata_object(
        identity, "validation", name, prefix="embedding_cache."
    )
    for key, value in cache_model_identity(cache_info).items():
        if validation_identity.get(key) != value:
            raise ValueError(f"{name}: кеш Validation не соответствует полю {key}.")

    saved_shapes = _metadata_object(metadata, "input_shapes", name)
    validation_shape = saved_shapes.get("validation")
    if (
        not isinstance(validation_shape, list)
        or len(validation_shape) != 2
        or any(type(size) is not int for size in validation_shape)
    ):
        raise ValueError(
            f"{name}: input_shapes.validation должен содержать два целых числа."
        )

    inputs = build_semantic_features(
        data.validation.texts, vectors, include_structured=include_structured
    )
    if validation_shape != list(inputs.shape):
        raise ValueError(f"{name}: не соответствует поле input_shapes.validation.")
    if metadata.get("input_dtype") != str(inputs.dtype):
        raise ValueError(f"{name}: не соответствует поле input_dtype.")

    return inputs


def read_saved_artifacts(
    name: str, data: TrainingData, model_path: Path, report_dir: Path
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Читает согласованные метаданные, отчёт и проверенные байты модели."""
    metadata_path = model_path.with_suffix(".metadata.json")
    report_path = report_dir / f"{name}.json"
    metadata, saved = _read_object(metadata_path), _read_object(report_path)
    _check_identity(metadata, name, data, metadata_path)
    _check_identity(saved, name, data, report_path)
    if saved.get("evaluation_split") != "validation":
        raise ValueError(f"{report_path.name}: ожидался исходный отчёт по Validation.")

    model_bytes = read_verified_model_bytes(model_path, metadata.get("model_sha256"))
    return model_bytes, metadata, saved


def load_verified_classifier(
    name: str, model_path: Path, model_bytes: bytes, metadata: dict[str, Any]
) -> tuple[DummyClassifier | Pipeline | CatBoostClassifier, int]:
    """Десериализует проверенные read_saved_artifacts байты и сверяет модель."""
    if name not in MODEL_IDS:
        raise ValueError(f"Неизвестная модель: {name}.")
    expected_type = (
        DummyClassifier
        if name == DUMMY_PRIOR
        else CatBoostClassifier
        if name in EMBEDDING_MODEL_IDS
        else Pipeline
    )
    model = joblib.load(BytesIO(model_bytes))
    if not isinstance(model, expected_type):
        raise ValueError(f"{model_path.name}: ожидался тип {expected_type.__name__}.")
    classifier = model
    if isinstance(model, Pipeline):
        if name == LOGISTIC_FORMAT:
            steps = {
                "format_features": FunctionTransformer,
                "log_counts": FunctionTransformer,
                "scaler": StandardScaler,
                "classifier": LogisticRegression,
            }
        elif name == CATBOOST_STRUCTURED:
            steps = {
                "structured_features": FunctionTransformer,
                "classifier": CatBoostClassifier,
            }
        else:
            vectorizer_type = (
                FeatureUnion if name == LOGISTIC_WORD_CHAR_TFIDF else TfidfVectorizer
            )
            steps = {"tfidf": vectorizer_type, "classifier": LogisticRegression}
        if any(
            not isinstance(model.named_steps.get(step), step_type)
            for step, step_type in steps.items()
        ):
            raise ValueError(f"{model_path.name}: несовместимые шаги Pipeline.")
        classifier = model.named_steps["classifier"]
    classes = getattr(classifier, "classes_", None)
    if classes is None or set(classes) != {0, 1}:
        raise ValueError(f"{model_path.name}: ожидались классы 0 и 1.")

    # Для TF-IDF размерность берём у классификатора, словари остаются в модели.
    feature_count = 0
    if name != DUMMY_PRIOR:
        # После загрузки CatBoost хранит ширину модели в списке имён признаков.
        feature_count = (
            len(classifier.feature_names_ or [])
            if isinstance(classifier, CatBoostClassifier)
            else getattr(classifier, "n_features_in_", 0)
        )
        expected_count = (
            metadata["vectorization"]["total_features"]
            if "vectorization" in metadata
            else len(metadata["feature_names"])
        )
        if feature_count <= 0 or feature_count != expected_count:
            raise ValueError(
                f"{model_path.name}: число признаков расходится с метаданными."
            )

    return model, int(feature_count)


def positive_class_scores(
    model: DummyClassifier | Pipeline | CatBoostClassifier,
    inputs: Sequence[str] | NDArray[np.float32] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Возвращает оценки Scam из уже проверенного классификатора."""
    column = list(model.classes_).index(POSITIVE_LABEL)
    return model.predict_proba(inputs)[:, column]


def evaluate_saved_model(
    name: str,
    data: TrainingData,
    model_dir: Path,
    report_dir: Path,
    *,
    embedding_cache_dir: Path | None = None,
    validation_embeddings: tuple[NDArray[np.float32], dict[str, Any]] | None = None,
) -> ModelEvaluation:
    """Проверяет артефакт перед загрузкой и оценивает его на Validation."""
    if name not in MODEL_IDS:
        raise ValueError("Неизвестный идентификатор модели.")

    model_path = model_dir / f"{name}.joblib"
    model_bytes, metadata, saved = read_saved_artifacts(
        name, data, model_path, report_dir
    )

    inputs: tuple[str, ...] | NDArray[np.float32] | NDArray[np.float64]
    is_semantic = name in EMBEDDING_MODEL_IDS
    if is_semantic:
        if validation_embeddings is None:
            from hybrid_scam_detection.ml.embedding_cache import (
                load_partition_embeddings,
            )

            validation_embeddings = load_partition_embeddings(
                data, "validation", embedding_cache_dir or EMBEDDING_CACHE_DIR
            )
        inputs = semantic_validation_input(name, data, metadata, validation_embeddings)
    else:
        inputs = data.validation.texts

    model, feature_count = load_verified_classifier(
        name, model_path, model_bytes, metadata
    )
    scores = positive_class_scores(model, inputs)
    actual = evaluate_binary(data.validation.targets, scores)
    differences = compare_validation_metrics(actual, saved)

    comparison = {
        "model_id": name,
        "feature_count": feature_count,
        **actual["metrics"],
        **_confusion_counts(actual["confusion_matrix"]),
        "training_seconds": float(saved["training_seconds"]),
        "prediction_seconds": float(saved["prediction_seconds"]),
        "prediction_input": "numeric_matrix" if is_semantic else "raw_text",
        "cache_load_seconds": saved["cache_load_seconds"] if is_semantic else None,
        "feature_matrix_seconds": saved["feature_matrix_seconds"]
        if is_semantic
        else None,
    }
    return ModelEvaluation(comparison, scores, differences)


def _confusion_counts(matrix: list[list[int]]) -> dict[str, int]:
    """Именует ячейки матрицы при порядке классов [0, 1]."""
    (tn, fp), (fn, tp) = matrix
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def category_metrics(
    name: str,
    targets: NDArray[np.int_],
    categories: NDArray[np.str_],
    scores: NDArray[np.float64],
) -> list[dict[str, Any]]:
    """Считает показатели страт с явным представлением неопределённых метрик."""
    rows = []
    for category in sorted(set(CATEGORY_NAMES) | set(categories.tolist())):
        mask = categories == category
        count = int(mask.sum())
        result = evaluate_binary(targets[mask], scores[mask]) if count else None
        counts = _confusion_counts(
            result["confusion_matrix"] if result else [[0, 0], [0, 0]]
        )
        tn, fp, fn, tp = counts.values()
        rows.append(
            {
                "model_id": name,
                "category": category,
                "count": count,
                "scam": tp + fn,
                "non_scam": tn + fp,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                "accuracy": result["metrics"]["accuracy"] if result else None,
                "roc_auc": result["metrics"]["roc_auc"] if result else None,
                **counts,
            }
        )

    return rows


def error_overlap(
    errors: dict[str, NDArray[np.bool_]],
    targets: NDArray[np.int_] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Считает попарные и общие пересечения ошибок без построчного вывода."""
    pairs = []
    for (left_name, left), (right_name, right) in combinations(errors.items(), 2):
        common = int(np.count_nonzero(left & right))
        union = int(np.count_nonzero(left | right))
        by_outcome = {}
        if targets is not None:
            for outcome, label in (("fp", 0), ("fn", 1)):
                stratum = targets == label
                by_outcome[f"shared_{outcome}"] = int((left & right & stratum).sum())
                by_outcome[f"left_only_{outcome}"] = int(
                    (left & ~right & stratum).sum()
                )
                by_outcome[f"right_only_{outcome}"] = int(
                    (~left & right & stratum).sum()
                )

        pairs.append(
            {
                "left_model": left_name,
                "right_model": right_name,
                "shared_errors": common,
                "left_only": int(left.sum()) - common,
                "right_only": int(right.sum()) - common,
                "union": union,
                "jaccard": common / union if union else None,
                **by_outcome,
            }
        )

    per_row = np.sum(list(errors.values()), axis=0)
    aggregate = {
        "all_models_wrong": int(np.count_nonzero(per_row == len(errors))),
        "any_model_wrong": int(np.count_nonzero(per_row)),
        "per_model": {
            name: {
                "errors": int(mask.sum()),
                "exclusive_errors": int(np.count_nonzero(mask & (per_row == 1))),
            }
            for name, mask in errors.items()
        },
    }
    return pairs, aggregate


def _format_profiles(
    texts: tuple[str, ...],
    targets: NDArray[np.int_],
    evaluations: dict[str, ModelEvaluation],
) -> dict[str, Any]:
    """Сводит длину ошибок и верных ответов в группах с достаточным размером."""
    counts = extract_format_features(texts)[:, :3]
    profiles = {}
    for name, evaluation in evaluations.items():
        predictions = evaluation.scores >= DECISION_THRESHOLD
        masks = {
            "fp": predictions & (targets == 0),
            "fn": ~predictions & (targets == 1),
            "correct": predictions == targets,
        }
        profiles[name] = {
            outcome: dict(
                zip(
                    ("median_chars", "median_words", "median_lines"),
                    np.median(counts[mask], axis=0).tolist(),
                    strict=True,
                )
            )
            if mask.sum() >= MIN_PROFILE_SIZE
            else None
            for outcome, mask in masks.items()
        }

    return profiles


def write_validation_reports(
    data: TrainingData,
    model_dir: Path,
    report_dir: Path,
    output: Path,
    *,
    embedding_cache_dir: Path | None = None,
) -> bool:
    """Оценивает восемь моделей и сохраняет только агрегаты."""
    from hybrid_scam_detection.ml.embedding_cache import (
        load_partition_embeddings,
    )

    if set(data.validation.categories) - KNOWN_CATEGORIES:
        raise ValueError("Validation содержит неизвестные значения категории.")

    if any((output / name).is_symlink() for name in PUBLIC_FILES):
        raise ValueError("Выходные файлы не должны быть символическими ссылками.")

    embeddings = load_partition_embeddings(
        data, "validation", embedding_cache_dir or EMBEDDING_CACHE_DIR
    )
    evaluations = {
        name: evaluate_saved_model(
            name, data, model_dir, report_dir, validation_embeddings=embeddings
        )
        for name in MODEL_IDS
    }
    return _write_comparison(data, evaluations, embeddings[1]["generation"], output)


def _write_comparison(
    data: TrainingData,
    evaluations: dict[str, ModelEvaluation],
    embedding_generation: dict[str, Any],
    output: Path,
) -> bool:
    """Агрегирует оценки и сохраняет сравнительные таблицы и графики."""
    targets = np.asarray(data.validation.targets)
    categories = np.asarray(data.validation.categories)
    comparison = [evaluation.comparison for evaluation in evaluations.values()]
    by_category = [
        row
        for name, evaluation in evaluations.items()
        for row in category_metrics(name, targets, categories, evaluation.scores)
    ]
    errors = {
        name: (evaluation.scores >= DECISION_THRESHOLD) != targets
        for name, evaluation in evaluations.items()
    }
    pairwise, overlap = error_overlap(errors, targets)
    differences = {
        name: evaluation.differences
        for name, evaluation in evaluations.items()
        if evaluation.differences
    }
    summary = {
        "dataset_revision": data.revision,
        "split_manifest_sha256": data.manifest_sha256,
        "split": "validation",
        "count": len(targets),
        "classification_threshold": DECISION_THRESHOLD,
        "verification": {
            "absolute_and_relative_tolerance": METRIC_TOLERANCE,
            "differences": differences,
        },
        "timing": {
            "source": "Исходные одиночные запуски, без повторного бенчмарка.",
            "raw_text": "predict_proba включает преобразования текста.",
            "numeric_matrix": "Замер predict_proba на готовой матрице, без MiniLM.",
            "cache_and_features": "Замеры для Train и Validation вместе, в секундах.",
            "validation_embedding_generation_reference": embedding_generation,
        },
        "limitations": [
            "Validation не является независимой итоговой оценкой.",
            "Переносимость на другие источники сообщений не проверялась.",
            "Малочисленные и одноклассовые категории ограничивают интерпретацию.",
            "Неопределённые метрики обозначены null в JSON и пустым полем в CSV.",
        ],
        "error_summary": overlap,
        "profile_minimum_count": MIN_PROFILE_SIZE,
        "error_format_profiles": _format_profiles(
            data.validation.texts, targets, evaluations
        ),
    }

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("comparison", comparison),
        ("category_metrics", by_category),
        ("error_overlap", pairwise),
    ):
        write_csv(output / f"{name}.csv", tuple(rows[0]), rows)

    (output / "summary.json").write_text(format_json(summary), encoding="utf-8")
    write_comparison_plots(
        output,
        comparison,
        targets,
        {name: evaluation.scores for name, evaluation in evaluations.items()},
        split_name="Validation",
    )

    return not differences
