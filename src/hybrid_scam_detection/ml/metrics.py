"""Метрики бинарной классификации сообщений ScamBench."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hybrid_scam_detection.data.constants import CLASS_LABELS

POSITIVE_LABEL = CLASS_LABELS["Scam"]
DECISION_THRESHOLD = 0.5


def evaluate_binary(targets: ArrayLike, positive_scores: ArrayLike) -> dict[str, Any]:
    """Рассчитывает метрики меток и вероятностей Scam."""
    actual = np.asarray(targets)
    scores = np.asarray(positive_scores)
    if actual.ndim != 1 or scores.shape != actual.shape or actual.size == 0:
        raise ValueError("Нужны непустые одномерные массивы одинаковой длины.")

    if actual.dtype.kind not in "biuf" or not np.isin(actual, [0, 1]).all():
        raise ValueError("Целевые метки должны быть числами 0 или 1.")

    if scores.dtype.kind not in "biuf" or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Оценки Scam должны быть конечными числами от 0 до 1.")

    predictions = (scores >= DECISION_THRESHOLD).astype(int)
    has_positives = bool(np.any(actual == POSITIVE_LABEL))
    has_negatives = bool(np.any(actual != POSITIVE_LABEL))

    return {
        "metrics": {
            "f1": float(
                f1_score(actual, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
            ),
            "precision": float(
                precision_score(
                    actual, predictions, pos_label=POSITIVE_LABEL, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    actual, predictions, pos_label=POSITIVE_LABEL, zero_division=0
                )
            ),
            "accuracy": float(accuracy_score(actual, predictions)),
            "roc_auc": float(roc_auc_score(actual, scores))
            if has_positives and has_negatives
            else None,
            "average_precision": float(
                average_precision_score(actual, scores, pos_label=POSITIVE_LABEL)
            )
            if has_positives
            else None,
            "brier_score": float(
                brier_score_loss(actual, scores, pos_label=POSITIVE_LABEL)
            ),
        },
        "confusion_matrix": confusion_matrix(
            actual, predictions, labels=[0, 1]
        ).tolist(),
    }
