"""Подготовка локальной ревизии ScamBench и сохранение агрегированного отчёта."""

import argparse
import errno
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

from hybrid_scam_detection.common.file_io import format_json, sha256_file, write_csv
from hybrid_scam_detection.data.constants import MANIFEST_NAME
from hybrid_scam_detection.data.preparation.processing import (
    RULES,
    RULES_VERSION,
    PreparationResult,
    prepare_dataset,
)
from hybrid_scam_detection.data.reader import DatasetReadError, RawDataset, read_dataset
from hybrid_scam_detection.data.schemas import (
    PREPARED_TABLE_SCHEMAS,
)

# Локальный снимок и публичная сводка имеют отдельные пути.
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_REPORT_DIR = Path("reports/preparation")


class PreparationError(ValueError):
    """Ошибка безопасной публикации подготовленных файлов."""


def _write_revision(
    stage: Path, dataset: RawDataset, result: PreparationResult
) -> None:
    """Сохраняет таблицы и контрольные суммы в промежуточный каталог."""
    tables = {
        "messages.csv": result.messages,
        "rewrites.csv": result.rewrites,
        "source_mapping.csv": result.source_mapping,
    }
    table_hashes = {}

    for name, columns in PREPARED_TABLE_SCHEMAS.items():
        path = stage / name
        write_csv(path, columns, tables[name])
        table_hashes[name] = sha256_file(path)

    metadata = {
        "dataset_id": dataset.dataset_id,
        "revision": dataset.revision,
        "rules_version": RULES_VERSION,
        "parameters": RULES,
        "source_sha256": {
            "manifest": dataset.manifest_sha256,
            "csv": {
                source.path.as_posix(): source.sha256
                for source in sorted(
                    dataset.files, key=lambda item: item.path.as_posix()
                )
            },
        },
        "table_sha256": table_hashes,
    }
    (stage / MANIFEST_NAME).write_text(format_json(metadata), encoding="utf-8")


def _verify_existing(stage: Path, destination: Path) -> None:
    """Разрешает повторный запуск для идентичного набора файлов."""
    names = {path.name for path in stage.iterdir()}
    if (
        destination.is_symlink()
        or not destination.is_dir()
        or {path.name for path in destination.iterdir()} != names
    ):
        raise PreparationError("Выходной каталог занят. Укажите другой --output-dir.")

    for name in names:
        existing = destination / name
        if (
            existing.is_symlink()
            or not existing.is_file()
            or sha256_file(existing) != sha256_file(stage / name)
        ):
            raise PreparationError(
                "Выходные файлы отличаются. Укажите другой --output-dir."
            )


def _publish_revision(
    destination: Path, dataset: RawDataset, result: PreparationResult
) -> None:
    """Публикует полный набор одним переименованием в пределах каталога."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".preparation-", dir=destination.parent
    ) as directory:
        stage = Path(directory)
        _write_revision(stage, dataset, result)

        if destination.exists() or destination.is_symlink():
            _verify_existing(stage, destination)
            return

        try:
            stage.rename(destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise

            _verify_existing(stage, destination)


def _publish_summary(path: Path, summary: dict[str, Any]) -> None:
    """Атомарно обновляет публичную сводку после публикации таблиц."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".summary-", delete=False
    ) as stream:
        temp = Path(stream.name)

    try:
        temp.write_text(format_json(summary), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _validate_paths(revision_dir: Path, summary_path: Path, source_dir: Path) -> None:
    """Защищает сырой снимок и разделяет локальные данные с публичной сводкой."""
    destination = revision_dir.resolve()
    summary = summary_path.resolve()
    raw_root = Path("data/raw").resolve()

    for output in (destination, summary):
        if output.is_relative_to(source_dir) or output.is_relative_to(raw_root):
            raise PreparationError("Выходные пути должны быть вне исходных данных.")

    if source_dir.is_relative_to(destination) or summary.is_relative_to(destination):
        raise PreparationError("Для таблиц, отчёта и источника нужны раздельные пути.")


def main(argv: list[str] | None = None) -> int:
    """Запускает подготовку по локальному manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Исходный manifest."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Каталог для подготовленных ревизий (по умолчанию %(default)s).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Каталог агрегированного отчёта (по умолчанию %(default)s).",
    )
    args = parser.parse_args(argv)

    try:
        manifest = args.manifest.expanduser().resolve()
        dataset = read_dataset(manifest)

        revision_dir = args.output_dir.expanduser().resolve() / dataset.revision
        summary_path = args.report_dir.expanduser().resolve() / "summary.json"
        _validate_paths(revision_dir, summary_path, manifest.parent)

        result = prepare_dataset(dataset)
        _publish_revision(revision_dir, dataset, result)
        _publish_summary(summary_path, result.summary)
    except (DatasetReadError, PreparationError) as error:
        print(f"Ошибка подготовки ScamBench. {error}", file=sys.stderr)
        return 1
    except OSError:
        print(
            "Ошибка подготовки ScamBench. Проверьте пути, права и диск.",
            file=sys.stderr,
        )
        return 1

    print(f"Подготовлено оригиналов: {len(result.messages)}. Отчёт: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
