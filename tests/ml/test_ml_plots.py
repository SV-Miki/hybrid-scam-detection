from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score

from hybrid_scam_detection.ml.metrics import evaluate_binary
from hybrid_scam_detection.ml.models import MODEL_IDS, TEXT_MODEL_IDS
from hybrid_scam_detection.ml.plots import (
    MODEL_LABELS,
    PLOT_FILES,
    write_comparison_plots,
)


@pytest.mark.parametrize(
    ("names", "expected_axes"),
    [
        (("single-model",), 1),
        (tuple(reversed(TEXT_MODEL_IDS)), 6),
        (MODEL_IDS, 8),
        ((*TEXT_MODEL_IDS, "future-model-1", "future-model-2"), 8),
    ],
)
def test_comparison_plots_adapt_to_model_count_and_split(
    names: tuple[str, ...],
    expected_axes: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = np.array([0, 1, 0, 1, 0, 1])
    summary = []
    scores = {}
    for index, name in enumerate(names):
        scores[name] = np.roll(np.array([0.1, 0.7, 0.6, 0.3, 0.4, 0.9]), index)
        result = evaluate_binary(targets, scores[name])
        (tn, fp), (fn, tp) = result["confusion_matrix"]
        summary.append(
            {
                "model_id": name,
                **result["metrics"],
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    drawn: dict[str, Figure] = {}
    savefig = Figure.savefig

    def capture(figure: Figure, path: Path, **kwargs: Any) -> None:
        drawn[path.name] = figure
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    write_comparison_plots(tmp_path, summary, targets, scores, "Синтетическая выборка")

    assert set(drawn) == set(PLOT_FILES)
    for name, figure in drawn.items():
        assert "Синтетическая выборка" in figure.texts[0].get_text()
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    metrics = drawn["metrics_comparison.png"].axes[0]
    assert [bar.get_label() for bar in metrics.containers] == [
        "F1 Scam",
        "Precision",
        "Recall",
    ]
    assert metrics.get_xlim()[0] == 0
    matrices = drawn["confusion_matrices.png"].axes
    assert len(matrices) == expected_axes
    assert sum(axis.get_visible() for axis in matrices) == len(names)
    for name in names:
        assert MODEL_LABELS.get(name, name) in {
            axis.get_title().replace("\n", " ") for axis in matrices
        }

    roc = drawn["roc_curves.png"].axes[0].lines
    pr = drawn["precision_recall_curves.png"].axes[0].lines
    assert len(roc) == len(pr) == len(names) + 1
    for name, roc_line, pr_line in zip(names, roc[:-1], pr[:-1], strict=True):
        assert "ROC-AUC" in roc_line.get_label() and "AP " in pr_line.get_label()
        assert roc_line.get_color() == pr_line.get_color()
        assert roc_line.get_linestyle() == pr_line.get_linestyle()

        recall, precision = pr_line.get_data()
        assert pr_line.get_drawstyle() == "steps-pre"
        assert np.all(np.diff(recall) >= 0)
        assert np.sum(np.diff(recall) * precision[1:]) == pytest.approx(
            average_precision_score(targets, scores[name])
        )
