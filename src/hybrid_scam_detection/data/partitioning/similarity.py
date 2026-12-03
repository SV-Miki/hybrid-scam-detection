"""Точный блочный Jaccard по бинарным символьным 5-граммам."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from hybrid_scam_detection.data.partitioning.constants import (
    DEFAULT_BLOCK_SIZE,
    NGRAM_LENGTH,
)
from hybrid_scam_detection.data.text_metrics import diagnostic_key


@dataclass(frozen=True)
class SimilarityPair:
    """Сходство пары в виде точного отношения мощностей множеств."""

    left: int
    right: int
    intersection: int
    union: int

    @property
    def score(self) -> float:
        """Возвращает Jaccard; без 5-грамм сходство равно нулю."""
        return self.intersection / self.union if self.union else 0.0

    def at_least(self, percent: int) -> bool:
        """Проверяет порог в процентах без ошибок округления."""
        return self.union > 0 and 100 * self.intersection >= percent * self.union


class JaccardIndex:
    """Хранит разреженные признаки в памяти только на время исследования."""

    def __init__(
        self, texts: Sequence[str], block_size: int = DEFAULT_BLOCK_SIZE
    ) -> None:
        if block_size < 1:
            raise ValueError("Размер блока должен быть положительным.")

        normalized = [diagnostic_key(text) for text in texts]
        self._block_size = block_size
        self._sizes = np.zeros(len(texts), dtype=np.int64)
        self._matrix = None

        if any(len(text) >= NGRAM_LENGTH for text in normalized):
            self._matrix = (
                CountVectorizer(
                    analyzer="char",
                    ngram_range=(NGRAM_LENGTH, NGRAM_LENGTH),
                    lowercase=False,
                    binary=True,
                    dtype=np.int32,
                )
                .fit_transform(normalized)
                .tocsr()
            )
            self._sizes = np.diff(self._matrix.indptr).astype(np.int64)

    @property
    def empty_rows(self) -> int:
        """Считает тексты без доступных 5-грамм."""
        return int(np.count_nonzero(self._sizes == 0))

    def find_pairs(
        self, owners: Sequence[str], minimum_percent: int
    ) -> Iterator[SimilarityPair]:
        """Перебирает уникальные пары разных канонических оригиналов."""
        if len(owners) != len(self._sizes) or not 1 <= minimum_percent <= 100:
            raise ValueError("Некорректные владельцы документов или порог Jaccard.")

        if self._matrix is None:
            return

        _, owner_codes = np.unique(owners, return_inverse=True)
        transposed = self._matrix.T.tocsr()

        for start in range(0, len(owners), self._block_size):
            stop = start + self._block_size
            overlap = (self._matrix[start:stop] @ transposed).tocoo()
            left = overlap.row + start
            right = overlap.col
            union = self._sizes[left] + self._sizes[right] - overlap.data
            hits = (
                (left < right)
                & (owner_codes[left] != owner_codes[right])
                & (100 * overlap.data.astype(np.int64) >= minimum_percent * union)
            )

            for i, j, count, total in zip(
                left[hits], right[hits], overlap.data[hits], union[hits], strict=True
            ):
                yield SimilarityPair(int(i), int(j), int(count), int(total))

    def score_pairs(self, pairs: Iterable[tuple[int, int]]) -> Iterator[SimilarityPair]:
        """Считает прямое сходство для заданных пар, включая нулевые."""
        for block in batched(pairs, self._block_size):
            left, right = np.asarray(block).T
            if self._matrix is None:
                overlap = np.zeros(len(block), dtype=np.int64)
            else:
                shared = self._matrix[left].multiply(self._matrix[right])
                overlap = np.asarray(shared.sum(axis=1)).ravel()

            unions = self._sizes[left] + self._sizes[right] - overlap

            for (i, j), count, total in zip(block, overlap, unions, strict=True):
                yield SimilarityPair(i, j, int(count), int(total))
