"""Загрузка MiniLM и извлечение эмбеддингов по окнам токенов."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from transformers import BertTokenizer

from hybrid_scam_detection.ml.constants import (
    CHUNK_OVERLAP,
    CHUNK_STEP,
    DEFAULT_BATCH_SIZE,
    DEVICE,
    EMBEDDING_DIMENSION,
    ENCODER_CACHE,
    ENCODER_ID,
    ENCODER_LICENSE,
    ENCODER_REVISION,
    MAX_SEQ_LENGTH,
    TEXT_TOKEN_BUDGET,
    TOKENIZATION_BATCH_SIZE,
)

__all__ = [
    "CHUNK_OVERLAP",
    "CHUNK_STEP",
    "DEFAULT_BATCH_SIZE",
    "DEVICE",
    "EMBEDDING_DIMENSION",
    "ENCODER_CACHE",
    "ENCODER_ID",
    "ENCODER_LICENSE",
    "ENCODER_REVISION",
    "EmbeddingResult",
    "MAX_SEQ_LENGTH",
    "TEXT_TOKEN_BUDGET",
    "TOKENIZATION_BATCH_SIZE",
    "check_inference",
    "extract_embeddings",
    "load_encoder",
    "validate_embeddings",
]


@dataclass(frozen=True)
class EmbeddingResult:
    """Матрица в порядке сообщений и агрегаты фактического инференса."""

    vectors: NDArray[np.float32]
    chunk_count: int
    tokenization_seconds: float
    embedding_seconds: float


def load_encoder(
    cache_dir: Path = ENCODER_CACHE, *, local_files_only: bool = False
) -> SentenceTransformer:
    """Загружает веса выбранной ревизии на CPU в режиме оценки."""
    encoder = SentenceTransformer(
        ENCODER_ID,
        revision=ENCODER_REVISION,
        cache_folder=str(cache_dir),
        device=DEVICE,
        token=False,
        trust_remote_code=False,
        local_files_only=local_files_only,
        model_kwargs={"use_safetensors": True},
    )
    return encoder.eval()


def _chunk_token_ids(token_ids: list[int], budget: int) -> Iterator[list[int]]:
    """Выдаёт окна до первого окна, которое достигло конца текста."""
    if not token_ids:
        raise ValueError("Текст не дал ни одного токена.")

    step = budget - CHUNK_OVERLAP
    for start in range(0, len(token_ids), step):
        end = start + budget
        yield token_ids[start:end]
        if end >= len(token_ids):
            break


def _prepare_batch(
    tokenizer: BertTokenizer, windows: tuple[list[int], ...]
) -> dict[str, torch.Tensor]:
    """Добавляет специальные токены BERT и дополняет окна справа."""
    width = max(map(len, windows)) + 2
    if width > MAX_SEQ_LENGTH:
        raise ValueError("Окно со специальными токенами превышает лимит MiniLM.")

    input_ids = torch.full(
        (len(windows), width), tokenizer.pad_token_id, dtype=torch.long, device=DEVICE
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, window in enumerate(windows):
        sequence = [tokenizer.cls_token_id, *window, tokenizer.sep_token_id]
        input_ids[row, : len(sequence)] = torch.tensor(sequence, device=DEVICE)
        attention_mask[row, : len(sequence)] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": torch.zeros_like(input_ids),
    }


def validate_embeddings(vectors: NDArray[np.float32], row_count: int) -> None:
    """Проверяет форму, тип и L2-нормы матрицы перед использованием."""
    if vectors.shape != (row_count, EMBEDDING_DIMENSION) or vectors.dtype != np.float32:
        raise ValueError("Некорректная форма или dtype матрицы эмбеддингов.")

    _check_normalizable(vectors)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Эмбеддинги не нормализованы по L2.")


def _check_normalizable(vectors: NDArray[np.float32]) -> None:
    """Отклоняет бесконечные, неопределённые и нулевые векторы."""
    if not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all():
        raise ValueError("Энкодер вернул неконечные или нулевые эмбеддинги.")


@torch.inference_mode()
def extract_embeddings(
    encoder: SentenceTransformer,
    texts: tuple[str, ...],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> EmbeddingResult:
    """Кодирует окна и возвращает один нормализованный вектор на сообщение."""
    if not texts or batch_size < 1:
        raise ValueError("Нужен непустой набор текстов и положительный batch_size.")

    encoder.eval()
    tokenizer = encoder.tokenizer
    max_length = encoder.max_seq_length
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    if (
        max_length != MAX_SEQ_LENGTH
        or max_length - specials != TEXT_TOKEN_BUDGET
        or tokenizer.padding_side != "right"
        or any(
            token is None
            for token in (
                tokenizer.cls_token_id,
                tokenizer.sep_token_id,
                tokenizer.pad_token_id,
            )
        )
        or str(encoder.device) != DEVICE
        or encoder.get_embedding_dimension() != EMBEDDING_DIMENSION
    ):
        raise ValueError(
            "Конфигурация энкодера не соответствует согласованному MiniLM."
        )

    budget = max_length - specials
    sums = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
    counts = np.zeros(len(texts), dtype=np.int64)
    tokenization_seconds = embedding_seconds = 0.0

    # В памяти одновременно держим токены блока текстов и тензоры одного пакета.
    for offset in range(0, len(texts), TOKENIZATION_BATCH_SIZE):
        started = perf_counter()
        token_ids = tokenizer(
            list(texts[offset : offset + TOKENIZATION_BATCH_SIZE]),
            add_special_tokens=False,
            truncation=False,
            padding=False,
            verbose=False,
        )["input_ids"]
        tokenization_seconds += perf_counter() - started

        started = perf_counter()
        if len(token_ids) != min(TOKENIZATION_BATCH_SIZE, len(texts) - offset):
            raise ValueError("Токенизатор изменил количество сообщений в блоке.")
        windows = (
            (row, window)
            for row, ids in enumerate(token_ids, start=offset)
            for window in _chunk_token_ids(ids, budget)
        )
        for batch in batched(windows, batch_size):
            rows, chunks = zip(*batch, strict=True)
            # forward запускает все модули Sentence Transformer, включая pooling.
            features = _prepare_batch(tokenizer, chunks)
            batch_vectors = encoder(features)["sentence_embedding"].float().numpy()
            if batch_vectors.shape != (len(batch), EMBEDDING_DIMENSION):
                raise ValueError("Энкодер вернул некорректную форму пакета.")
            _check_normalizable(batch_vectors)
            batch_vectors = batch_vectors / np.linalg.norm(
                batch_vectors, axis=1, keepdims=True
            )
            np.add.at(sums, list(rows), batch_vectors)
            np.add.at(counts, list(rows), 1)
        embedding_seconds += perf_counter() - started

    started = perf_counter()
    sums /= counts[:, None].astype(np.float32)
    _check_normalizable(sums)
    sums /= np.linalg.norm(sums, axis=1, keepdims=True)
    validate_embeddings(sums, len(texts))
    embedding_seconds += perf_counter() - started
    return EmbeddingResult(
        sums, int(counts.sum()), tokenization_seconds, embedding_seconds
    )


def check_inference(encoder: SentenceTransformer) -> dict[str, object]:
    """Проверяет конечность, размерность и нормы синтетических эмбеддингов."""
    examples = [
        "A doctor is examining a patient at the clinic.",
        "A physician checks a patient in a medical office.",
        "Saturn has an extensive system of icy rings.",
    ]

    with torch.inference_mode():
        vectors = encoder.encode(
            examples, normalize_embeddings=True, show_progress_bar=False
        )

    expected_shape = (len(examples), EMBEDDING_DIMENSION)
    if (
        encoder.get_embedding_dimension() != EMBEDDING_DIMENSION
        or vectors.shape != expected_shape
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Некорректная размерность или значения эмбеддингов.")

    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-6):
        raise ValueError("Эмбеддинги не нормализованы по L2.")

    # Скалярное произведение единичных векторов равно косинусному сходству.
    return {
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "all_finite": True,
        "l2_norms": norms.tolist(),
        "cosine_similar": float(vectors[0] @ vectors[1]),
        "cosine_dissimilar": float(vectors[0] @ vectors[2]),
    }
