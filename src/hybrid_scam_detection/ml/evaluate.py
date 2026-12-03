"""Сравнение доверенных локальных моделей на утверждённой Validation."""

import argparse
import sys
from pathlib import Path

from hybrid_scam_detection.ml.constants import (
    EMBEDDING_CACHE_DIR,
    ML_REPORT_DIR,
    MODEL_DIR,
    VALIDATION_REPORT_DIR,
)
from hybrid_scam_detection.ml.dataset import read_training_data
from hybrid_scam_detection.ml.evaluation import write_validation_reports


def main(argv: list[str] | None = None) -> int:
    """Проверяет пути, запускает оценку и сообщает о расхождениях."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Manifest разбиения."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="Каталог доверенных joblib и метаданных (%(default)s).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ML_REPORT_DIR,
        help="Каталог исходных отчётов (%(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=VALIDATION_REPORT_DIR,
        help="Каталог сравнения (%(default)s).",
    )
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=EMBEDDING_CACHE_DIR,
        help="Каталог проверенного кеша эмбеддингов (%(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        manifest = args.manifest.expanduser().resolve()
        model_dir = args.model_dir.expanduser().resolve()
        report_dir = args.report_dir.expanduser().resolve()
        output = args.output_dir.expanduser().resolve()
        cache_dir = args.embedding_cache_dir.expanduser().resolve()
        if (
            output.is_relative_to(manifest.parent)
            or output.is_relative_to(model_dir)
            or output.is_relative_to(cache_dir)
            or output == report_dir
        ):
            raise ValueError("Каталог сравнения должен быть отделён от входных файлов.")

        data = read_training_data(manifest)
        matched = write_validation_reports(
            data, model_dir, report_dir, output, embedding_cache_dir=cache_dir
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"Ошибка оценки. {error}", file=sys.stderr)
        return 1

    if not matched:
        print(
            f"Обнаружены расхождения с исходными метриками. Отчёт: {output}",
            file=sys.stderr,
        )
        return 1

    print(f"Метрики сохранённых моделей подтверждены. Отчёты: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
