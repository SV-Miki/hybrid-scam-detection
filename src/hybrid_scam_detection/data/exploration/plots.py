"""Построение и сохранение графиков EDA ScamBench."""

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.data.exploration.analysis import EdaResult
from hybrid_scam_detection.data.text_metrics import (
    CHARACTER_METRICS,
    FEATURE_LABELS,
    LENGTH_METRICS,
)
from hybrid_scam_detection.visualization.style import COLORS, PLOT_STYLE


def _figure(width: float, height: float, title: str) -> Figure:
    """Создаёт рисунок для записи PNG без оконного интерфейса."""
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=15, fontweight="bold")
    return figure


def _save_figure(figure: Figure, output_dir: Path, name: str) -> None:
    """Записывает график в PNG."""
    figure.savefig(output_dir / name, dpi=165)


def _plot_class_distribution(report: dict[str, Any], output_dir: Path) -> None:
    """Показывает число оригиналов по классам."""
    figure = _figure(7, 4, "Распределение оригинальных сообщений")
    ax = figure.subplots()
    counts = [entry["originals"] for entry in report["classes"]]
    bars = ax.bar(list(CLASS_LABELS), counts, color=list(COLORS.values()), width=0.55)
    percentages = [
        f"{entry['originals']:,} · {entry['share_pct'] or 0:.2f}%".replace(",", " ")
        for entry in report["classes"]
    ]
    ax.bar_label(bars, labels=percentages, padding=5)
    ax.set_ylim(0, max(counts, default=0) * 1.16 + 1)
    ax.set_ylabel("Сообщения")
    ax.grid(axis="y")
    _save_figure(figure, output_dir, "class_distribution.png")


def _plot_category_distribution(report: dict[str, Any], output_dir: Path) -> None:
    """Показывает число оригиналов в категориях с разбивкой по классам."""
    figure = _figure(9, 5, "Категории оригинальных сообщений по классам")
    ax = figure.subplots()
    categories = report["categories"]
    positions = np.arange(len(categories))

    for label, offset in zip(CLASS_LABELS, (-0.19, 0.19), strict=True):
        values = [item["originals"][label] for item in categories]
        bars = ax.barh(
            positions + offset, values, height=0.33, color=COLORS[label], label=label
        )
        ax.bar_label(
            bars, labels=[str(value) for value in values], padding=4, fontsize=9
        )

    ax.set_yticks(positions, [item["category"] for item in categories])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=10)
    counts = [entry["originals"] for entry in report["classes"]]
    ax.set_xlim(left=0, right=max(12, max(counts, default=0) * 2))
    ax.set_xlabel("Сообщения · симметричная логарифмическая шкала")
    ax.grid(axis="x")
    ax.legend(loc="upper right")
    _save_figure(figure, output_dir, "category_distribution.png")


def _plot_lengths(result: EdaResult, output_dir: Path) -> None:
    """Строит эмпирические функции распределения длины."""
    figure = _figure(10, 4.5, "Распределение длины оригинальных сообщений")

    for ax, metric, title in zip(
        figure.subplots(1, 2, sharey=True),
        LENGTH_METRICS,
        ("Символы", "Слова"),
        strict=True,
    ):
        for label, color in COLORS.items():
            metrics = result.original_metrics
            values = np.sort(
                metrics.loc[metrics["class"].eq(label), metric].to_numpy(dtype=float)
            )
            if values.size:
                ax.step(
                    values,
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    linewidth=2,
                    color=color,
                    label=label,
                )

        ax.set_xlabel(f"{title} · логарифмическая шкала")
        ax.set_xscale("log")
        ax.set_ylabel("Доля сообщений не длиннее X")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid()
        if ax.lines:
            ax.legend(loc="lower right")

    _save_figure(figure, output_dir, "message_lengths.png")


def _percent_bars(
    ax: Axes, labels: list[str], values: dict[str, list[float]], xlabel: str
) -> None:
    """Рисует сравнение процентных показателей по классам."""
    positions = np.arange(len(labels))

    for label, offset in zip(CLASS_LABELS, (-0.18, 0.18), strict=True):
        bars = ax.barh(
            positions + offset,
            values[label],
            height=0.32,
            color=COLORS[label],
            label=label,
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.1f}%" for value in values[label]],
            padding=4,
            fontsize=8,
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    longest_bar = max(value for row in values.values() for value in row)
    ax.set_xlim(0, min(110, max(1, longest_bar) * 1.27))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")


def _plot_features(report: dict[str, Any], output_dir: Path) -> None:
    """Сравнивает эвристические события и средние доли символов."""
    figure = _figure(10, 6.5, "Текстовые характеристики оригиналов по классам")
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
    summary = report["text_by_class"]
    _percent_bars(
        left,
        list(FEATURE_LABELS.values()),
        {
            label: [
                summary[label]["features"][name]["pct"] or 0 for name in FEATURE_LABELS
            ]
            for label in CLASS_LABELS
        },
        "Доля сообщений с признаком",
    )
    _percent_bars(
        right,
        ["Заглавные", "Цифры", "Пунктуация"],
        {
            label: [
                summary[label]["numeric"][name]["mean"] or 0
                for name in CHARACTER_METRICS
            ]
            for label in CLASS_LABELS
        },
        "Средняя доля символов в сообщении",
    )
    left.legend(loc="lower right")
    _save_figure(figure, output_dir, "text_characteristics.png")


def _plot_rewrite_lengths(result: EdaResult, output_dir: Path) -> None:
    """Сопоставляет длины оригинала и переформулировки в каждой паре."""
    lengths = result.paired_lengths
    figure = _figure(
        10,
        4.7,
        f"Длина оригиналов и переформулировок · {len(lengths):,} пар".replace(",", " "),
    )

    for ax, metric, title in zip(
        figure.subplots(1, 2), ("chars", "words"), ("символы", "слова"), strict=True
    ):
        if lengths.empty:
            ax.text(0.5, 0.5, "Нет доступных пар", ha="center", transform=ax.transAxes)
        else:
            original = lengths[f"original_{metric}"]
            rewrite = lengths[f"rewrite_{metric}"]
            bounds = [
                min(original.min(), rewrite.min()) * 0.85,
                max(original.max(), rewrite.max()) * 1.15,
            ]
            density = ax.hexbin(
                original,
                rewrite,
                gridsize=28,
                extent=(*np.log10(bounds), *np.log10(bounds)),
                xscale="log",
                yscale="log",
                mincnt=1,
                bins="log",
                cmap="Blues",
                linewidths=0.25,
            )
            ax.plot(
                bounds,
                bounds,
                linestyle="--",
                color="#b84a2d",
                label="Одинаковая длина",
            )
            ax.set(xscale="log", yscale="log", xlim=bounds, ylim=bounds, aspect="equal")
            ax.legend(loc="upper left")
            figure.colorbar(density, ax=ax, label="Пар в ячейке", shrink=0.82)

        ax.set(xlabel=f"Оригинал · {title}", ylabel=f"Переформулировка · {title}")
        ax.grid()

    _save_figure(figure, output_dir, "rewrite_lengths.png")


def write_plots(result: EdaResult, output_dir: Path) -> None:
    """Сохраняет пять графиков анализа в каталоге отчётов."""
    with rc_context(PLOT_STYLE):
        _plot_class_distribution(result.report, output_dir)
        _plot_category_distribution(result.report, output_dir)
        _plot_lengths(result, output_dir)
        _plot_features(result.report, output_dir)
        _plot_rewrite_lengths(result, output_dir)
