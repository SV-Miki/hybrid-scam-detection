"""Исследование близких сообщений на локальном подготовленном снимке."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from hybrid_scam_detection.data.partitioning.constants import DEFAULT_BLOCK_SIZE
from hybrid_scam_detection.data.partitioning.grouping import study_groups
from hybrid_scam_detection.data.partitioning.grouping_reports import (
    write_grouping_reports,
)
from hybrid_scam_detection.data.prepared_reader import read_prepared_dataset
from hybrid_scam_detection.data.reader import DatasetReadError

# Детальные результаты сравнения сохраняются рядом с локальными данными.
DEFAULT_REPORT_DIR = Path("reports/grouping")
DEFAULT_DETAILS_DIR = Path("data/grouping")
# Имена файлов нужны для проверки путей перед записью отчётов.
PUBLIC_FILES = ("summary.json", "thresholds.csv", "thresholds.png")
DETAIL_FILES = (
    "pairs.csv",
    "known_pairs.csv",
    "groups.csv",
    "components.csv",
    "audit_sample.csv",
)


def _validate_outputs(source: Path, report_dir: Path, details_dir: Path) -> None:
    """Проверяет раздельное размещение отчётов и сохранность входа."""
    data_root = Path("data").resolve()
    protected = (source, data_root / "raw", data_root / "processed")

    if not details_dir.is_relative_to(data_root):
        raise DatasetReadError(
            "--details-dir должен находиться внутри локального data/."
        )

    if report_dir.is_relative_to(details_dir) or details_dir.is_relative_to(report_dir):
        raise DatasetReadError(
            "Публичные и локальные отчёты требуют раздельных каталогов."
        )

    for directory, files in ((report_dir, PUBLIC_FILES), (details_dir, DETAIL_FILES)):
        if any(directory.is_relative_to(root) for root in protected):
            raise DatasetReadError("Выходные каталоги должны быть вне входных данных.")

        if any((directory / name).is_symlink() for name in files):
            raise DatasetReadError(
                "Выходные файлы не должны быть символическими ссылками."
            )


def main(argv: list[str] | None = None) -> int:
    """Запускает точное сравнение и публикует только агрегированные результаты."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Manifest подготовленной ревизии."
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Каталог агрегатов (по умолчанию %(default)s).",
    )
    parser.add_argument(
        "--details-dir",
        type=Path,
        default=DEFAULT_DETAILS_DIR,
        help="Каталог под data/ для локальных результатов по ревизиям.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help="Число строк в блоке (по умолчанию %(default)s).",
    )
    args = parser.parse_args(argv)

    if args.block_size < 1:
        parser.error("--block-size должен быть положительным.")

    start = perf_counter()
    try:
        manifest = args.manifest.expanduser().resolve()
        dataset = read_prepared_dataset(manifest)
        report_dir = args.report_dir.expanduser().resolve()
        details_dir = (args.details_dir.expanduser() / dataset.revision).resolve()
        _validate_outputs(manifest.parent, report_dir, details_dir)

        search_start = perf_counter()
        result = study_groups(dataset, args.block_size)
        search_seconds = perf_counter() - search_start
        write_grouping_reports(result, report_dir, details_dir)
    except DatasetReadError as error:
        print(f"Ошибка исследования. {error}", file=sys.stderr)
        return 1
    except OSError:
        print("Ошибка исследования. Проверьте пути и доступное место.", file=sys.stderr)
        return 1

    print(f"Агрегаты сохранены в {report_dir}")
    print(f"Точное сравнение и группировка: {search_seconds:.2f} с.")
    print(f"Полный запуск: {perf_counter() - start:.2f} с.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
