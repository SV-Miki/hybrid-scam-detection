"""Визуализация качества и смены ошибок при маршрутизации."""

from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from hybrid_scam_detection.hybrid.routing import FAMILIES, Family, Route
from hybrid_scam_detection.visualization.style import PLOT_STYLE

FAMILY_STYLES: dict[Family, tuple[str, str, str]] = {
    "symmetric": ("Symmetric", "#256b9c", "o"),
    "non_scam_only": ("Non-scam only", "#087f61", "s"),
    "scam_only": ("Scam only", "#994322", "^"),
}


def _quality_plot(
    routes: list[Route], outcomes: dict[str, dict[str, dict[str, Any]]], path: Path
) -> None:
    """Сопоставляет качество с долей допустимых вызовов."""
    figure = Figure(figsize=(13.3, 4.8), layout="constrained")
    axes = figure.subplots(ncols=3)
    panels = (
        ("original", "f1", "Validation · F1 Scam", 0.94, 0.22),
        ("original", "recall", "Validation · Recall Scam", 0.90, 0.22),
        ("rewrite", "recall", "Validation Rewrites · Recall Scam", 0.50, 0.51),
    )
    for ax, (subset, metric, title, y_min, x_max) in zip(axes, panels, strict=True):
        for family in FAMILIES:
            style, color, marker = FAMILY_STYLES[family]
            points = [outcomes[r.name][subset] for r in routes if r.family == family]
            ax.plot(
                [row["potential_call_fraction"] for row in points],
                [row[metric] for row in points],
                label=style,
                color=color,
                marker=marker,
            )
        baseline = outcomes["ml_0.50"][subset][metric]
        tuned = outcomes["ml_tuned"][subset][metric]
        if baseline == tuned:
            ax.axhline(baseline, color="#434c58", ls="--", label="ML baselines")
        else:
            ax.axhline(baseline, color="#434c58", ls="--", label="ML 0.50")
            ax.axhline(tuned, color="#616772", ls=":", label="ML tuned")
        ax.set_title(title)
        ax.set(
            xlabel="Eligible LLM calls / subset", ylim=(y_min, 1.008), xlim=(0, x_max)
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, fontsize=9)
    figure.suptitle("Cached cascade replay · 5%, 10%, 20% Validation routing budgets")
    figure.savefig(path, dpi=150)


def _errors_plot(
    routes: list[Route], outcomes: dict[str, dict[str, dict[str, Any]]], path: Path
) -> None:
    """Показывает исправленные и добавленные ошибки относительно ML 0.50."""
    figure = Figure(figsize=(12.2, 6.8), layout="constrained")
    axes = figure.subplots(nrows=2, sharex=True)
    positions = np.arange(len(routes))
    heights = [
        [
            [outcomes[route.name][subset][key] for route in routes]
            for key in ("fixed", "new")
        ]
        for subset in ("original", "rewrite")
    ]
    for ax, (fixed, new), title in zip(
        axes, heights, ("Validation originals", "Validation Rewrites"), strict=True
    ):
        for offset, values, label, color in (
            (-0.19, fixed, "Fixed errors", "#087f61"),
            (0.19, new, "New errors", "#b84a2d"),
        ):
            bars = ax.bar(
                positions + offset, values, width=0.36, label=label, color=color
            )
            ax.bar_label(bars, padding=2, fontsize=8)
        ax.set_title(title, loc="left")
        ax.set(ylabel="Objects", ylim=(0, max(*fixed, *new, 1) * 1.21 + 1))
        ax.grid(axis="y")
    axes[0].legend(loc="upper left")
    axes[-1].set_xticks(
        positions,
        [f"{FAMILY_STYLES[r.family][0]}\n{r.budget:.0%}" for r in routes],
    )
    figure.savefig(path, dpi=150)


def write_plots(
    routes: list[Route], outcomes: dict[str, dict[str, dict[str, Any]]], path: Path
) -> None:
    """Сохраняет два агрегированных графика без построчных данных."""
    with mpl.rc_context(PLOT_STYLE):
        _quality_plot(routes, outcomes, path / "quality_vs_calls.png")
        _errors_plot(routes, outcomes, path / "fixed_and_new_errors.png")
