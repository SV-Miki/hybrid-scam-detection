"""Проверка токенизации и агрегатов без загрузки энкодера."""

from unittest.mock import Mock

import pytest

from hybrid_scam_detection.ml.dataset import Partition
from hybrid_scam_detection.ml.token_statistics import (
    TOKEN_BATCH_SIZE,
    count_text_tokens,
    estimate_chunks,
    partition_statistics,
    summarize_lengths,
)


def test_token_counts_use_batches_without_truncation() -> None:
    """Сохраняет порядок и отключает специальные токены, padding и truncation."""
    texts = ("one two",) * TOKEN_BATCH_SIZE + ("three",)
    tokenizer = Mock(
        side_effect=[
            {"input_ids": [[1, 2]] * TOKEN_BATCH_SIZE},
            {"input_ids": [[3]]},
        ]
    )

    assert count_text_tokens(tokenizer, texts) == [2] * TOKEN_BATCH_SIZE + [1]
    for call, size in zip(tokenizer.call_args_list, (TOKEN_BATCH_SIZE, 1), strict=True):
        assert len(call.args[0]) == size
        assert not call.kwargs["truncation"]
        assert not call.kwargs["add_special_tokens"]
        assert not call.kwargs["padding"]


def test_length_summary_uses_strict_budget_and_interpolated_percentiles() -> None:
    """Текст длиной ровно в бюджет не попадает в число превышений."""
    stats = summarize_lengths([0, 1, 4, 5, 10], budget=5)

    assert stats["mean"] == 4
    assert stats["median"] == 4
    assert stats["p90"] == pytest.approx(8)
    assert stats["over_budget_count"] == 1
    assert stats["over_budget_fraction"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("overlap", "expected_total", "expected_max"),
    [(0, 14, 3), (32, 16, 3)],
)
def test_chunk_estimates_cover_boundary(
    overlap: int, expected_total: int, expected_max: int
) -> None:
    """Проверяет переход на следующее окно при различном перекрытии."""
    lengths = [0, 253, 254, 255, 476, 477, 508, 509]
    estimates = estimate_chunks(lengths, budget=254, overlap=overlap)

    assert estimates["total_chunks"] == expected_total
    assert estimates["max_chunks"] == expected_max
    assert estimates["relative_extra_load"] == (expected_total - 8) / 8


def test_partition_statistics_keep_class_and_category_alignment() -> None:
    """Связывает длины с исходным порядком классов и категорий."""
    partition = Partition(
        ("short", "longer", "medium"),
        (0, 1, 1),
        ("a", "b", "c"),
        ("x", "y", "z"),
        ("employment", "lottery", "employment"),
        "0" * 64,
    )
    rows = partition_statistics("validation", partition, [1, 6, 3], budget=4)
    groups = {(row["group_by"], row["group"]): row for row in rows}

    assert groups["all", "all"]["count"] == 3
    assert groups["class", "Scam"]["over_budget_count"] == 1
    assert groups["class", "Non-scam"]["max"] == 1
    assert groups["category", "employment"]["mean"] == 2
    assert groups["category", "lottery"]["over_budget_fraction"] == 1
