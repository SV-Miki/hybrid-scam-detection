"""Графики сравнения классификаторов на выбранной выборке."""

from collections.abc import Mapping, Sequence
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import color_sequences, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve, roc_curve

from hybrid_scam_detection.ml.constants import (
    CATBOOST_EMBEDDINGS,
    CATBOOST_STRUCTURED,
    CATBOOST_STRUCTURED_EMBEDDINGS,
    DUMMY_PRIOR,
    LOGISTIC_CHAR_TFIDF,
    LOGISTIC_FORMAT,
    LOGISTIC_WORD_CHAR_TFIDF,
    LOGISTIC_WORD_TFIDF,
)
from hybrid_scam_detection.visualization.style import COLORS, PLOT_STYLE

MODEL_LABELS = {
    DUMMY_PRIOR: "Dummy prior",
    LOGISTIC_FORMAT: "Logistic Format",
    LOGISTIC_WORD_TFIDF: "Word TF-IDF",
    LOGISTIC_CHAR_TFIDF: "Char TF-IDF",
    LOGISTIC_WORD_CHAR_TFIDF: "Word + Char TF-IDF",
    CATBOOST_STRUCTURED: "CatBoost Structured",
    CATBOOST_EMBEDDINGS: "CatBoost Embeddings",
    CATBOOST_STRUCTURED_EMBEDDINGS: "CatBoost Structured + Embeddings",
}
PLOT_FILES = (
    "metrics_comparison.png",
    "confusion_matrices.png",
    "roc_curves.png",
    "precision_recall_curves.png",
)


def _figure(size: tuple[float, float], title: str) -> Figure:
    """Готовит фигуру с заголовком для записи в PNG."""
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=15, weight="bold")
    return figure


def _plot_metrics(summary: Sequence[Mapping[str, Any]], split_name: str) -> Figure:
    """Сравнивает F1, Precision, Recall и Brier по моделям."""
    figure = _figure(
        (14, max(4.2, 1.4 + 0.7 * len(summary))), f"Сравнение моделей · {split_name}"
    )
    scores, brier = figure.subplots(ncols=2, gridspec_kw={"width_ratios": [1.4, 1]})
    positions = np.arange(len(summary))
    labels = [MODEL_LABELS.get(row["model_id"], row["model_id"]) for row in summary]
    for name, label, shift, color in (
        ("f1", "F1 Scam", -0.25, COLORS["Non-scam"]),
        ("precision", "Precision", 0, COLORS["Scam"]),
        ("recall", "Recall", 0.25, "#33837b"),
    ):
        bars = scores.barh(
            positions + shift,
            [row[name] for row in summary],
            height=0.22,
            label=label,
            color=color,
        )
        scores.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    # Запас справа нужен для подписей, шкала метрик начинается с нуля.
    scores.set(
        yticks=positions,
        yticklabels=labels,
        xlim=(0, 1.13),
        xticks=np.linspace(0, 1, 6),
        title="F1 Scam, Precision и Recall",
    )
    scores.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3)
    bars = brier.barh(
        positions, [row["brier_score"] for row in summary], height=0.42, color="#33837b"
    )
    brier.bar_label(bars, fmt="%.3f", padding=3)
    brier.set(yticks=positions, yticklabels=labels, title="Brier Score · меньше лучше")
    brier.set_xlim(0, max(row["brier_score"] for row in summary) * 1.22 or 1)
    for axis in (scores, brier):
        axis.invert_yaxis()
        axis.grid(axis="x")

    return figure


def _plot_confusion(summary: Sequence[Mapping[str, Any]], split_name: str) -> Figure:
    """Рисует матрицы ошибок в общей цветовой шкале."""
    columns = min(4 if len(summary) == 8 else 3, len(summary))
    rows = ceil(len(summary) / columns)
    figure = _figure(
        (3.4 * columns, 3.15 * rows + 0.2), f"Матрицы ошибок · {split_name}"
    )
    axes = figure.subplots(rows, columns, squeeze=False)
    maximum = max(row[key] for row in summary for key in ("tn", "fp", "fn", "tp"))
    for axis, row in zip(axes.flat, summary, strict=False):
        matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
        axis.imshow(matrix, vmin=0, vmax=maximum, cmap="Blues")
        for (y, x), value in np.ndenumerate(matrix):
            axis.text(
                x,
                y,
                str(value),
                ha="center",
                va="center",
                color="white" if value > maximum * 0.6 else "#182638",
            )

        axis.set(
            title=MODEL_LABELS.get(row["model_id"], row["model_id"]).replace(
                " + Embeddings", " +\nEmbeddings"
            ),
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Non-scam", "Scam"],
            yticklabels=["Non-scam", "Scam"],
        )

    for axis in axes.flat[len(summary) :]:
        axis.set_visible(False)

    figure.supxlabel("Предсказанный класс")
    figure.supylabel("Фактический класс")
    return figure


def _plot_curve(
    targets: NDArray[np.int_],
    scores: Mapping[str, NDArray[np.float64]],
    metric_values: Mapping[str, float | None],
    split_name: str,
    *,
    precision_recall: bool,
) -> Figure:
    """Строит ROC или PR по оценкам и подписывает сводную метрику."""
    title, metric = (
        ("Precision–Recall", "AP") if precision_recall else ("ROC", "ROC-AUC")
    )
    figure = _figure((10.5, 6), f"{title} · {split_name}")
    axis = figure.subplots()
    # Серый оставляем опорной линии, чтобы она отличалась от моделей в легенде.
    palette = [
        color for index, color in enumerate(color_sequences["tab10"]) if index != 7
    ]
    styles = ("-", "--", "-.", ":")
    for index, (name, predictions) in enumerate(scores.items()):
        value = metric_values[name]
        if value is None:
            continue

        label = f"{MODEL_LABELS.get(name, name)} ({metric} {value:.6f})"
        color = palette[index % len(palette)]
        style = styles[(index + index // len(palette)) % len(styles)]
        if precision_recall:
            precision, recall, _ = precision_recall_curve(targets, predictions)
            # При развороте убывающего recall режим pre сохраняет ступени AP.
            axis.step(
                recall[::-1],
                precision[::-1],
                where="pre",
                label=label,
                color=color,
                linestyle=style,
            )
        else:
            false_positive, true_positive, _ = roc_curve(targets, predictions)
            axis.plot(
                false_positive, true_positive, label=label, color=color, linestyle=style
            )

    if precision_recall:
        axis.axhline(targets.mean(), linestyle=":", color="grey", label="Доля Scam")
        axis.set(xlabel="Recall", ylabel="Precision")
    else:
        axis.plot(
            [0, 1], [0, 1], linestyle=":", color="grey", label="Случайное ранжирование"
        )
        axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate")

    axis.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.03))
    axis.grid()
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    return figure


def write_comparison_plots(
    output: Path,
    summary: Sequence[Mapping[str, Any]],
    targets: NDArray[np.int_],
    scores: Mapping[str, NDArray[np.float64]],
    split_name: str,
) -> None:
    """Сохраняет сравнительный график, матрицы ошибок и две кривые."""
    with rc_context(PLOT_STYLE):
        figures = (
            _plot_metrics(summary, split_name),
            _plot_confusion(summary, split_name),
            _plot_curve(
                targets,
                scores,
                {row["model_id"]: row["roc_auc"] for row in summary},
                split_name,
                precision_recall=False,
            ),
            _plot_curve(
                targets,
                scores,
                {row["model_id"]: row["average_precision"] for row in summary},
                split_name,
                precision_recall=True,
            ),
        )
        for filename, figure in zip(PLOT_FILES, figures, strict=True):
            figure.savefig(output / filename, dpi=165)
