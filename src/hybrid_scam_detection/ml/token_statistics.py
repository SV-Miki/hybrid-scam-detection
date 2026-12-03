"""Агрегированная статистика токенов Train и Validation."""

from argparse import ArgumentParser
from importlib.metadata import version
from itertools import batched
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from transformers import PreTrainedTokenizerBase

from hybrid_scam_detection.common.file_io import format_json, write_csv
from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.ml.constants import (
    EMBEDDING_REPORT_DIR,
    ENCODER_ID,
    ENCODER_LICENSE,
    ENCODER_REVISION,
)
from hybrid_scam_detection.ml.dataset import Partition, read_training_data
from hybrid_scam_detection.ml.embeddings import check_inference, load_encoder
from hybrid_scam_detection.visualization.style import PLOT_STYLE

# Блочная токенизация ограничивает объём временных списков токенов.
TOKEN_BATCH_SIZE = 64
CHUNK_OVERLAPS = (0, 32)
STAT_COLUMNS = (
    "split",
    "group_by",
    "group",
    "count",
    "min",
    "mean",
    "median",
    "p90",
    "p95",
    "p99",
    "max",
    "over_budget_count",
    "over_budget_fraction",
)


def count_text_tokens(
    tokenizer: PreTrainedTokenizerBase, texts: tuple[str, ...]
) -> list[int]:
    """Считает входные токены отдельно от специальных токенов модели."""
    lengths: list[int] = []
    for batch in batched(texts, TOKEN_BATCH_SIZE):
        tokenized = tokenizer(
            list(batch),
            add_special_tokens=False,
            truncation=False,
            padding=False,
            verbose=False,
        )
        lengths.extend(len(ids) for ids in tokenized["input_ids"])

    return lengths


def summarize_lengths(lengths: list[int], budget: int) -> dict[str, int | float]:
    """Возвращает агрегаты и частоту строгого превышения бюджета."""
    median, p90, p95, p99 = np.percentile(lengths, (50, 90, 95, 99))
    over_budget = sum(length > budget for length in lengths)

    return {
        "count": len(lengths),
        "min": min(lengths),
        "mean": sum(lengths) / len(lengths),
        "median": float(median),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": max(lengths),
        "over_budget_count": over_budget,
        "over_budget_fraction": over_budget / len(lengths),
    }


def estimate_chunks(
    lengths: list[int], budget: int, overlap: int
) -> dict[str, int | float]:
    """Оценивает число окон без формирования частей исходных текстов."""
    if not 0 <= overlap < budget:
        raise ValueError("Перекрытие должно быть меньше положительного бюджета.")

    step = budget - overlap
    # Первое окно вмещает весь бюджет, следующие продвигаются на step токенов.
    counts = [1 + (max(0, length - budget) + step - 1) // step for length in lengths]
    total = sum(counts)

    return {
        "overlap_tokens": overlap,
        "total_chunks": total,
        "mean_chunks": total / len(lengths),
        "max_chunks": max(counts),
        "extra_chunks": total - len(lengths),
        "relative_extra_load": (total - len(lengths)) / len(lengths),
    }


def partition_statistics(
    split: str, partition: Partition, lengths: list[int], budget: int
) -> list[dict[str, object]]:
    """Агрегирует длины по выборке, классам и наблюдаемым категориям."""
    rows: list[dict[str, object]] = [
        {
            "split": split,
            "group_by": "all",
            "group": "all",
            **summarize_lengths(lengths, budget),
        }
    ]

    labels = {target: name for name, target in CLASS_LABELS.items()}
    class_groups: dict[str, list[int]] = {}
    category_groups: dict[str, list[int]] = {}
    for length, target, category in zip(
        lengths, partition.targets, partition.categories, strict=True
    ):
        class_groups.setdefault(labels[target], []).append(length)
        category_groups.setdefault(category, []).append(length)

    for kind, groups in (("class", class_groups), ("category", category_groups)):
        for name, values in sorted(groups.items()):
            rows.append(
                {
                    "split": split,
                    "group_by": kind,
                    "group": name,
                    **summarize_lengths(values, budget),
                }
            )

    return rows


def plot_lengths(
    lengths_by_split: dict[str, list[int]], budget: int, output: Path
) -> None:
    """Сохраняет эмпирическое распределение длин без отсечения хвоста."""
    with rc_context(PLOT_STYLE):
        figure = Figure(figsize=(8.5, 4.8), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for split, lengths in lengths_by_split.items():
            ordered = np.sort(lengths)
            axis.step(
                np.r_[0, ordered],
                np.arange(len(ordered) + 1) / len(ordered),
                where="post",
                label=split.capitalize(),
                linewidth=2,
            )

        axis.axvline(
            budget, color="#b84a2d", linestyle="--", label=f"Бюджет · {budget} токена"
        )
        axis.set(
            title="Распределение длины сообщений ScamBench",
            xlabel="Токены исходного текста",
            ylabel="Доля сообщений не длиннее указанного значения",
            ylim=(0, 1.02),
        )
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlim(left=0)
        axis.grid(axis="y", alpha=0.75)
        axis.legend(loc="upper left")
        figure.savefig(output, dpi=160)


def run_study(manifest: Path, output_dir: Path) -> None:
    """Проверяет энкодер и сохраняет только агрегаты токенизации."""
    data = read_training_data(manifest)
    encoder = load_encoder()
    tokenizer = encoder.tokenizer
    max_length = encoder.max_seq_length
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if max_length is None or max_length <= special_tokens + max(CHUNK_OVERLAPS):
        raise ValueError("Энкодер вернул некорректный бюджет токенов.")

    budget = max_length - special_tokens
    inference = check_inference(encoder)
    lengths_by_split: dict[str, list[int]] = {}
    rows: list[dict[str, object]] = []
    for split, partition in (("train", data.train), ("validation", data.validation)):
        lengths = count_text_tokens(tokenizer, partition.texts)
        lengths_by_split[split] = lengths
        rows.extend(partition_statistics(split, partition, lengths, budget))

    chunk_lengths = {
        **lengths_by_split,
        "combined": lengths_by_split["train"] + lengths_by_split["validation"],
    }
    report = {
        "dataset_revision": data.revision,
        "manifest_sha256": data.manifest_sha256,
        "encoder": {
            "id": ENCODER_ID,
            "revision": ENCODER_REVISION,
            "license": ENCODER_LICENSE,
            "device": str(encoder.device),
            "embedding_dimension": encoder.get_embedding_dimension(),
            "max_seq_length": max_length,
            "tokenizer": type(tokenizer).__name__,
            "tokenizer_is_fast": tokenizer.is_fast,
            "tokenizer_model_max_length": tokenizer.model_max_length,
            "single_text_special_tokens": special_tokens,
            "text_token_budget": budget,
        },
        "versions": {
            name: version(name)
            for name in (
                "sentence-transformers",
                "transformers",
                "tokenizers",
                "torch",
                "huggingface-hub",
                "safetensors",
                "numpy",
            )
        },
        "synthetic_inference": inference,
        "statistics": rows,
        "chunk_estimates": {
            split: [
                estimate_chunks(lengths, budget, overlap) for overlap in CHUNK_OVERLAPS
            ]
            for split, lengths in chunk_lengths.items()
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "token_statistics.json").write_text(
        format_json(report), encoding="utf-8"
    )
    write_csv(output_dir / "token_statistics.csv", STAT_COLUMNS, rows)
    plot_lengths(lengths_by_split, budget, output_dir / "token_lengths.png")


def main() -> None:
    """Запускает исследование по утверждённому manifest разбиения."""
    parser = ArgumentParser(
        description="Исследование длины Train и Validation в токенах."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", default=EMBEDDING_REPORT_DIR, type=Path)
    args = parser.parse_args()
    run_study(args.manifest, args.output_dir)


if __name__ == "__main__":
    main()
