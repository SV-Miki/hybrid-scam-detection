"""Публикация проверенных выборок и агрегированных отчётов."""

import errno
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure

from hybrid_scam_detection.common.file_io import format_json, sha256_file, write_csv
from hybrid_scam_detection.data.constants import CLASS_LABELS, MANIFEST_NAME
from hybrid_scam_detection.data.partitioning.constants import SPLITS
from hybrid_scam_detection.data.partitioning.splitting import SplitError, SplitResult
from hybrid_scam_detection.data.schemas import (
    ASSIGNMENT_COLUMNS,
    PARTITION_COLUMNS,
    TEST_REWRITE_COLUMNS,
)
from hybrid_scam_detection.visualization.style import COLORS, PLOT_STYLE

# Публичная сводка показывает записи и независимые группы по стратам.
DISTRIBUTION_COLUMNS = (
    "split",
    "class",
    "category",
    "messages",
    "groups",
    "stratum_total_messages",
    "stratum_independent_groups",
)

# Подписи выборок на графике следуют порядку SPLITS.
DISPLAY_NAMES = ("Train", "Validation", "Test")


def _write_local(directory: Path, result: SplitResult) -> None:
    """Сохраняет локальные таблицы и контрольные суммы в manifest."""
    for split in SPLITS:
        write_csv(
            directory / f"{split}.csv", PARTITION_COLUMNS, result.partitions[split]
        )

    write_csv(
        directory / "test_rewrites.csv", TEST_REWRITE_COLUMNS, result.test_rewrites
    )
    write_csv(directory / "assignments.csv", ASSIGNMENT_COLUMNS, result.assignments)
    manifest_keys = (
        "dataset_id",
        "revision",
        "prepared_manifest_sha256",
        "algorithm_version",
        "random_seed",
        "grouping_parameters",
        "splitting_parameters",
        "selected_candidate",
    )
    manifest = {
        **{key: result.summary[key] for key in manifest_keys},
        "table_sha256": {
            path.name: sha256_file(path) for path in sorted(directory.iterdir())
        },
    }
    (directory / MANIFEST_NAME).write_text(format_json(manifest), encoding="utf-8")


def _write_plot(path: Path, summary: dict[str, Any]) -> None:
    """Показывает размер выборок и наполнение сочетаний класса и категории."""
    with rc_context(PLOT_STYLE):
        figure = Figure(figsize=(12, 7), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(
            "Train, Validation и Test · ScamBench", fontsize=15, weight="bold"
        )
        classes, categories = figure.subplots(
            1, 2, gridspec_kw={"width_ratios": [0.9, 1.25]}
        )

        x = np.arange(len(SPLITS))
        bottom = np.zeros(len(SPLITS))

        for label in CLASS_LABELS:
            counts = [summary["splits"][name]["by_class"][label] for name in SPLITS]
            bars = classes.bar(
                x, counts, bottom=bottom, color=COLORS[label], label=label
            )
            classes.bar_label(bars, label_type="center", color="white")
            bottom += counts

        classes.set(
            xticks=x,
            xticklabels=DISPLAY_NAMES,
            ylabel="Оригиналы",
            title="Распределение классов",
        )
        classes.grid(axis="y")
        classes.legend()

        strata = summary["class_category"]
        matrix = np.asarray(
            [[row["by_split"][name]["messages"] for name in SPLITS] for row in strata]
        )
        norm = PowerNorm(gamma=0.5, vmin=0, vmax=max(1, int(matrix.max())))
        heatmap = categories.imshow(matrix, cmap="Blues", norm=norm, aspect="auto")

        for (i, j), count in np.ndenumerate(matrix):
            categories.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                color="white" if norm(count) > 0.65 else "#182638",
            )

        labels = [f"{row['class']} · {row['category']}" for row in strata]
        categories.set(
            xticks=x,
            xticklabels=DISPLAY_NAMES,
            yticks=range(len(strata)),
            yticklabels=labels,
            title="Класс и категория",
        )
        figure.colorbar(heatmap, ax=categories, label="Оригиналы")
        figure.savefig(path, dpi=165)


def _write_public(directory: Path, result: SplitResult) -> None:
    """Формирует публичные агрегаты по выборкам и независимым группам."""
    (directory / "summary.json").write_text(
        format_json(result.summary), encoding="utf-8"
    )
    rows = []

    for row in result.summary["class_category"]:
        for split_name in SPLITS:
            rows.append(
                {
                    "split": split_name,
                    "class": row["class"],
                    "category": row["category"],
                    **row["by_split"][split_name],
                    "stratum_total_messages": row["total_messages"],
                    "stratum_independent_groups": row["independent_groups"],
                }
            )

    write_csv(directory / "distribution.csv", DISTRIBUTION_COLUMNS, rows)
    _write_plot(directory / "distribution.png", result.summary)


def _check_existing(stage: Path, destination: Path) -> bool:
    """Разрешает переиспользование только побайтно совпадающего результата."""
    if destination.is_symlink():
        raise SplitError("Выходной каталог является символической ссылкой.")

    if not destination.exists():
        return False

    names = {path.name for path in stage.iterdir()}
    if (
        not destination.is_dir()
        or {path.name for path in destination.iterdir()} != names
    ):
        raise SplitError("Выходной каталог занят. Укажите другой путь.")

    for name in sorted(names):
        candidate = destination / name
        if candidate.is_symlink() or not candidate.is_file():
            raise SplitError("Выходной файл имеет некорректный тип.")

        if sha256_file(candidate) != sha256_file(stage / name):
            raise SplitError("Выходные файлы отличаются. Укажите другой путь.")

    return True


def _publish(stage: Path, destination: Path) -> None:
    """Публикует целый каталог или сверяет результат параллельного запуска."""
    if _check_existing(stage, destination):
        return

    try:
        stage.rename(destination)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise

        if not _check_existing(stage, destination):
            raise


def write_split_results(result: SplitResult, local: Path, public: Path) -> None:
    """Готовит оба комплекта до публикации проверенных результатов."""
    local.parent.mkdir(parents=True, exist_ok=True)
    public.parent.mkdir(parents=True, exist_ok=True)

    with (
        TemporaryDirectory(prefix=".split-", dir=local.parent) as local_tmp,
        TemporaryDirectory(prefix=".split-", dir=public.parent) as public_tmp,
    ):
        local_stage, public_stage = Path(local_tmp), Path(public_tmp)
        _write_local(local_stage, result)
        _write_public(public_stage, result)
        _check_existing(local_stage, local)
        _check_existing(public_stage, public)
        _publish(local_stage, local)
        _publish(public_stage, public)
