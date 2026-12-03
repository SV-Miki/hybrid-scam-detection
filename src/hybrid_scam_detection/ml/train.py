"""Запуск обучения классической модели на Train с оценкой на Validation."""

import argparse
import sys
from pathlib import Path

from catboost import CatBoostError

from hybrid_scam_detection.ml.constants import (
    EMBEDDING_CACHE_DIR,
    ML_REPORT_DIR,
    MODEL_DIR,
    MODEL_IDS,
)
from hybrid_scam_detection.ml.dataset import read_training_data
from hybrid_scam_detection.ml.training import train_and_save


def main(argv: list[str] | None = None) -> int:
    """Обрабатывает параметры запуска и сохраняет результаты эксперимента."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Manifest разбиения."
    )
    parser.add_argument("--model", required=True, choices=MODEL_IDS, help="Модель.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help="Каталог для новой модели и метаданных (%(default)s).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ML_REPORT_DIR,
        help="Каталог для нового отчёта (%(default)s).",
    )
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=EMBEDDING_CACHE_DIR,
        help="Каталог проверенного кеша для моделей с эмбеддингами (%(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        manifest = args.manifest.expanduser().resolve()
        model_dir = args.model_dir.expanduser().resolve()
        report_dir = args.report_dir.expanduser().resolve()
        if any(
            path.is_relative_to(manifest.parent) for path in (model_dir, report_dir)
        ):
            raise ValueError("Сохраняйте результаты вне каталога входного снимка.")

        data = read_training_data(manifest)
        report = train_and_save(
            data,
            args.model,
            model_dir,
            report_dir,
            embedding_cache_dir=args.embedding_cache_dir.expanduser().resolve(),
        )
    except (CatBoostError, ValueError, OSError) as error:
        print(f"Ошибка обучения. {error}", file=sys.stderr)
        return 1

    print(
        f"Модель {args.model}. Train: {report['train']['count']}, "
        f"Validation: {report['validation']['count']}."
    )
    report_path = report_dir / f"{args.model}.json"
    print(f"Validation F1: {report['metrics']['f1']:.6f}. Отчёт: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
