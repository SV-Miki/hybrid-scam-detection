"""Окончательная группировка и разбиение подготовленного снимка ScamBench."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from hybrid_scam_detection.data.partitioning.constants import THRESHOLD_PERCENT
from hybrid_scam_detection.data.partitioning.grouping import build_grouping
from hybrid_scam_detection.data.partitioning.split_reports import write_split_results
from hybrid_scam_detection.data.partitioning.splitting import (
    SplitError,
    split_dataset,
)
from hybrid_scam_detection.data.prepared_reader import read_prepared_dataset
from hybrid_scam_detection.data.reader import DatasetReadError

# Построчные выборки и публичные агрегаты публикуются раздельно.
DEFAULT_OUTPUT_DIR = Path("data/splits")
DEFAULT_REPORT_DIR = Path("reports/splitting")


def _validate_paths(source: Path, local: Path, public: Path) -> None:
    """Защищает входные и существующие аналитические артефакты."""
    data = Path("data").resolve()
    report_roots = (
        Path("reports") / name for name in ("eda", "preparation", "grouping")
    )
    protected = (
        source,
        data / "raw",
        data / "processed",
        data / "grouping",
        *(path.resolve() for path in report_roots),
    )
    output, report = local.resolve(), public.resolve()

    if not output.is_relative_to(data) or report.is_relative_to(data):
        raise SplitError("Выборки должны быть в data/, публичный отчёт — вне data/.")

    for path in (output, report):
        if any(
            path.is_relative_to(root) or root.is_relative_to(path) for root in protected
        ):
            raise SplitError(
                "Выходной каталог пересекается с входом или прежними отчётами."
            )

    if output.is_relative_to(report) or report.is_relative_to(output):
        raise SplitError("Для выборок и отчётов нужны раздельные каталоги.")


def main(argv: list[str] | None = None) -> int:
    """Создаёт выборки с фиксированными порогом, долями и seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Подготовленный manifest."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Каталог под data/ для выборок по ревизиям (по умолчанию %(default)s).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Каталог публичных агрегатов (по умолчанию %(default)s).",
    )
    args = parser.parse_args(argv)

    start = perf_counter()
    try:
        manifest = args.manifest.expanduser().resolve()
        dataset = read_prepared_dataset(manifest)
        local = args.output_dir.expanduser().absolute() / dataset.revision
        public = args.report_dir.expanduser().absolute()
        _validate_paths(manifest.parent, local, public)

        graph = build_grouping(dataset, THRESHOLD_PERCENT)
        result = split_dataset(dataset, graph)
        write_split_results(result, local, public)
    except (DatasetReadError, SplitError) as error:
        print(f"Ошибка разбиения. {error}", file=sys.stderr)
        return 1
    except OSError:
        print("Ошибка разбиения. Проверьте пути, права и диск.", file=sys.stderr)
        return 1

    print(f"Выборки сохранены в {local}")
    print(f"Публичный отчёт: {public}. Время: {perf_counter() - start:.2f} с.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
