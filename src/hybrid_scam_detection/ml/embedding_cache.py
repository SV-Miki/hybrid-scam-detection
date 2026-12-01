"""Локальный кеш эмбеддингов Train и Validation и CLI генерации."""

import json
import math
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from hybrid_scam_detection.common.file_io import format_json, sha256_file
from hybrid_scam_detection.ml.constants import (
    CHUNK_OVERLAP,
    CHUNK_STEP,
    DEFAULT_BATCH_SIZE,
    DEVICE,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_DIMENSION,
    EMBEDDING_REPORT_DIR,
    ENCODER_ID,
    ENCODER_REVISION,
    MAX_SEQ_LENGTH,
    TEXT_TOKEN_BUDGET,
    TOKENIZATION_BATCH_SIZE,
)
from hybrid_scam_detection.ml.dataset import Partition, TrainingData, read_training_data
from hybrid_scam_detection.ml.embeddings import (
    EmbeddingResult,
    extract_embeddings,
    load_encoder,
    validate_embeddings,
)

REPORT = EMBEDDING_REPORT_DIR / "embedding_generation.json"
ALGORITHM_VERSION = 1
_MODEL_IDENTITY_FIELDS = (
    "table_sha256",
    "ordered_message_ids_sha256",
    "embedding_file_sha256",
    "message_count",
)


def cache_model_identity(cache_metadata: dict[str, Any]) -> dict[str, Any]:
    """Выбирает поля кеша, связывающие матрицу с обученной моделью."""
    return {key: cache_metadata[key] for key in _MODEL_IDENTITY_FIELDS}


class EmbeddingCacheError(ValueError):
    """Кеш существует, но не соответствует данным или повреждён."""


def encoder_config(batch_size: int) -> dict[str, Any]:
    """Фиксирует параметры вычислений, определяющие совместимость кеша."""
    return {
        "encoder_id": ENCODER_ID,
        "encoder_revision": ENCODER_REVISION,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "dtype": "float32",
        "max_seq_length": MAX_SEQ_LENGTH,
        "window_size": TEXT_TOKEN_BUDGET,
        "overlap": CHUNK_OVERLAP,
        "window_step": CHUNK_STEP,
        "aggregation": "arithmetic_mean",
        "chunk_normalization": "l2",
        "message_normalization": "l2",
        "algorithm_version": ALGORITHM_VERSION,
        "device": DEVICE,
        "batch_size": batch_size,
        "tokenization_batch_size": TOKENIZATION_BATCH_SIZE,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "sentence-transformers",
                "torch",
                "transformers",
                "tokenizers",
                "safetensors",
            )
        },
    }


def _identity(
    data: TrainingData, partition: Partition, split: str, config: dict[str, Any]
) -> dict[str, Any]:
    """Связывает кеш с проверенной таблицей и исходным порядком строк."""
    encoded_ids = json.dumps(
        partition.message_ids, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return {
        **config,
        "dataset_revision": data.revision,
        "manifest_sha256": data.manifest_sha256,
        "table_sha256": partition.table_sha256,
        "ordered_message_ids_sha256": sha256(encoded_ids).hexdigest(),
        "split": split,
        "message_count": len(partition.texts),
    }


def _read_cache(
    matrix_path: Path, metadata_path: Path, expected: dict[str, Any]
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Проверяет метаданные и загружает только те байты, чей хеш совпал."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Некорректный формат метаданных кеша.")

    mismatch = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatch:
        raise ValueError("Несовместимые поля кеша: " + ", ".join(mismatch))

    generation = metadata.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("Отсутствуют данные о генерации кеша.")
    count = generation.get("chunk_count")
    if type(count) is not int or count < expected["message_count"]:
        raise ValueError("Некорректное число частей в метаданных.")
    for key in ("tokenization_seconds", "embedding_seconds"):
        duration = generation.get(key)
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError("Некорректное время генерации в метаданных.")

    contents = matrix_path.read_bytes()
    if sha256(contents).hexdigest() != metadata.get("embedding_file_sha256"):
        raise ValueError("Контрольная сумма матрицы не совпадает.")

    with BytesIO(contents) as stream:
        vectors = np.load(stream, allow_pickle=False)
        if not isinstance(vectors, np.ndarray):
            vectors.close()
            raise ValueError("Ожидалась матрица в формате NPY.")
        validate_embeddings(vectors, expected["message_count"])

    return vectors, metadata


def load_cached_embeddings(
    cache_dir: Path, expected: dict[str, Any]
) -> tuple[NDArray[np.float32], dict[str, Any]] | None:
    """Возвращает совместимый кеш или сообщает, почему его нужно пересоздать."""
    split = expected["split"]
    matrix_path = cache_dir / f"{split}.npy"
    metadata_path = cache_dir / f"{split}.metadata.json"
    if not (
        matrix_path.exists()
        or metadata_path.exists()
        or matrix_path.is_symlink()
        or metadata_path.is_symlink()
    ):
        return None

    try:
        if not all(
            path.is_file() and not path.is_symlink()
            for path in (matrix_path, metadata_path)
        ):
            raise ValueError("Ожидаются два обычных файла кеша.")

        return _read_cache(matrix_path, metadata_path, expected)
    except (OSError, ValueError, EOFError) as exc:
        raise EmbeddingCacheError(
            f"Кеш {split} непригоден: {exc} Запустите генерацию с --force."
        ) from exc


def load_partition_embeddings(
    data: TrainingData,
    split: Literal["train", "validation"],
    cache_dir: Path = EMBEDDING_CACHE_DIR,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Только читает утверждённый кеш указанной выборки."""
    partition = data.train if split == "train" else data.validation
    expected = _identity(data, partition, split, encoder_config(DEFAULT_BATCH_SIZE))
    cached = load_cached_embeddings(cache_dir, expected)
    if cached is None:
        raise EmbeddingCacheError(
            f"Кеш {split} отсутствует. Подготовьте его через "
            "python -m hybrid_scam_detection.ml.embedding_cache "
            "--manifest <manifest> --cache-dir <каталог>."
        )

    return cached


def _save_cache(
    cache_dir: Path, identity: dict[str, Any], result: EmbeddingResult
) -> dict[str, Any]:
    """Публикует матрицу, затем метаданные с хешем её фактических байтов."""
    split = identity["split"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as stage:
        matrix_path = Path(stage) / f"{split}.npy"
        metadata_path = Path(stage) / f"{split}.metadata.json"
        np.save(matrix_path, result.vectors, allow_pickle=False)
        metadata = {
            **identity,
            "embedding_file_sha256": sha256_file(matrix_path),
            "generation": {
                "chunk_count": result.chunk_count,
                "tokenization_seconds": result.tokenization_seconds,
                "embedding_seconds": result.embedding_seconds,
            },
        }
        metadata_path.write_text(format_json(metadata), encoding="utf-8")

        # При прерывании между заменами несовпадение распознаётся по хешу.
        matrix_path.replace(cache_dir / matrix_path.name)
        metadata_path.replace(cache_dir / metadata_path.name)

    return metadata


def generate_embeddings(
    manifest: Path,
    cache_dir: Path = EMBEDDING_CACHE_DIR,
    report_path: Path = REPORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Генерирует недостающие матрицы и публикует агрегаты текущего запуска."""
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным.")

    data = read_training_data(manifest)
    config = encoder_config(batch_size)
    partitions = {"train": data.train, "validation": data.validation}

    started = perf_counter()
    identities = {
        name: _identity(data, partition, name, config)
        for name, partition in partitions.items()
    }
    cached_metadata = {}
    # Проверяем обе выборки до генерации, чтобы не менять файлы при ошибке кеша.
    if not force:
        for name, expected in identities.items():
            cached = load_cached_embeddings(cache_dir, expected)
            if cached is not None:
                _, cached_metadata[name] = cached
                del cached

    cache_lookup_seconds = perf_counter() - started
    encoder = None
    encoder_load_seconds = 0.0
    splits = {}
    for name, partition in partitions.items():
        metadata = cached_metadata.get(name)
        from_cache = metadata is not None
        if metadata is None:
            if encoder is None:
                started = perf_counter()
                encoder = load_encoder(local_files_only=True)
                encoder_load_seconds = perf_counter() - started

            result = extract_embeddings(encoder, partition.texts, batch_size)
            metadata = _save_cache(cache_dir, identities[name], result)

        splits[name] = {
            "status": "cache_hit" if from_cache else "generated",
            "shape": [len(partition.texts), EMBEDDING_DIMENSION],
            "matrix_bytes": (cache_dir / f"{name}.npy").stat().st_size,
            "metadata_bytes": (cache_dir / f"{name}.metadata.json").stat().st_size,
            "generation": metadata["generation"],
        }

    report = {
        "dataset_revision": data.revision,
        "config": config,
        "encoder_loaded": encoder is not None,
        "encoder_load_seconds": encoder_load_seconds,
        "cache_lookup_seconds": cache_lookup_seconds,
        "splits": splits,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_json(report), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    """Запускает офлайн-генерацию или проверку существующего кеша."""
    parser = ArgumentParser(
        description="Кеш эмбеддингов MiniLM для Train и Validation."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=EMBEDDING_CACHE_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Утверждённые обучение и оценка ожидают кеш с размером пакета "
            "%(default)s. Другое значение предназначено для отдельных экспериментов "
            "и создаёт несовместимый с этим профилем кеш."
        ),
    )
    parser.add_argument("--force", action="store_true", help="Пересоздать кеш.")
    args = parser.parse_args(argv)

    try:
        report = generate_embeddings(
            args.manifest,
            args.cache_dir,
            args.report,
            args.batch_size,
            force=args.force,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка генерации эмбеддингов: {exc}\n")

    for name, stats in report["splits"].items():
        print(f"{name}: {stats['status']}, {stats['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
