"""Сохранение агрегатов и графиков EDA ScamBench из локального manifest."""

import argparse
import sys
from pathlib import Path

from hybrid_scam_detection.data.exploration.analysis import analyze_dataset
from hybrid_scam_detection.data.exploration.reports import write_reports
from hybrid_scam_detection.data.reader import DatasetReadError, read_dataset

# Штатный путь агрегатов исследования.
DEFAULT_OUTPUT_DIR = Path("reports/eda")


def main(argv: list[str] | None = None) -> int:
    """Формирует отчёты по локальной ревизии, указанной пользователем."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Путь к manifest.json."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Каталог результатов (по умолчанию %(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        manifest = args.manifest.expanduser().resolve()
        output_dir = args.output_dir.expanduser().resolve()

        if output_dir.is_relative_to(manifest.parent):
            raise DatasetReadError(
                "Каталог результатов должен быть вне исходной ревизии."
            )

        dataset = read_dataset(manifest)
        result = analyze_dataset(dataset)
        write_reports(result, output_dir)
    except DatasetReadError as error:
        print(f"Ошибка EDA. {error}", file=sys.stderr)
        return 1
    except OSError:
        print("Ошибка EDA. Не удалось сохранить отчёты.", file=sys.stderr)
        return 1

    print(f"Отчёты ScamBench сохранены в {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
