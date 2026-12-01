"""Парная оценка сохранённых моделей на Validation и переформулировках."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from hybrid_scam_detection.common.file_io import format_json, sha256_file, write_csv
from hybrid_scam_detection.data.schemas import TEST_REWRITE_COLUMNS
from hybrid_scam_detection.ml.constants import (
    CATBOOST_STRUCTURED_EMBEDDINGS,
    LOGISTIC_WORD_CHAR_TFIDF,
    LOGISTIC_WORD_TFIDF,
    ML_REPORT_DIR,
    MODEL_DIR,
)
from hybrid_scam_detection.ml.dataset import TrainingData, read_training_data
from hybrid_scam_detection.ml.evaluation import (
    error_overlap,
    load_verified_classifier,
    positive_class_scores,
    read_saved_artifacts,
    semantic_validation_input,
)
from hybrid_scam_detection.ml.features import build_semantic_features
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD
from hybrid_scam_detection.ml.plots import MODEL_LABELS
from hybrid_scam_detection.ml.validation_rewrites import (
    RewritePair,
    prepare_validation_rewrites,
)
from hybrid_scam_detection.visualization.style import COLORS, PLOT_STYLE

CANDIDATES = (
    LOGISTIC_WORD_TFIDF,
    LOGISTIC_WORD_CHAR_TFIDF,
    CATBOOST_STRUCTURED_EMBEDDINGS,
)
REPORT_DIR = ML_REPORT_DIR / "validation_rewrites"


def paired_metrics(
    original: NDArray[np.float64], rewrite: NDArray[np.float64]
) -> dict[str, int | float]:
    """Оценивает распознавание Scam и изменение оценок в каждой паре."""
    if original.ndim != 1 or original.size == 0 or original.shape != rewrite.shape:
        raise ValueError("Нужны одинаковые непустые одномерные массивы оценок.")
    if not all(np.all((values >= 0) & (values <= 1)) for values in (original, rewrite)):
        raise ValueError("Оценки должны быть конечными числами от 0 до 1.")

    original_correct = original >= DECISION_THRESHOLD
    rewrite_correct = rewrite >= DECISION_THRESHOLD
    delta = rewrite - original
    original_recall = float(original_correct.mean())
    rewrite_recall = float(rewrite_correct.mean())

    return {
        "count": original.size,
        "original_correct": int(original_correct.sum()),
        "original_missed": int((~original_correct).sum()),
        "rewrite_correct": int(rewrite_correct.sum()),
        "rewrite_missed": int((~rewrite_correct).sum()),
        "original_recall": original_recall,
        "rewrite_recall": rewrite_recall,
        "recall_change_pp": 100 * (rewrite_recall - original_recall),
        "original_score_mean": float(original.mean()),
        "original_score_median": float(np.median(original)),
        "rewrite_score_mean": float(rewrite.mean()),
        "rewrite_score_median": float(np.median(rewrite)),
        "paired_score_change_mean": float(delta.mean()),
        "paired_score_change_median": float(np.median(delta)),
        "paired_score_change_min": float(delta.min()),
        "paired_score_change_max": float(delta.max()),
        "paired_score_decreases": int((delta < 0).sum()),
        "paired_scores_unchanged": int((delta == 0).sum()),
        "paired_score_increases": int((delta > 0).sum()),
        "correct_to_correct": int((original_correct & rewrite_correct).sum()),
        "correct_to_incorrect": int((original_correct & ~rewrite_correct).sum()),
        "incorrect_to_correct": int((~original_correct & rewrite_correct).sum()),
        "incorrect_to_incorrect": int((~original_correct & ~rewrite_correct).sum()),
    }


def _predict_pairs(
    name: str, data: TrainingData, pairs: list[RewritePair]
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Получает оценки оригиналов и новых текстов из проверенной модели."""
    indices = [pair.original_index for pair in pairs]
    original_texts = tuple(data.validation.texts[index] for index in indices)
    rewrite_texts = tuple(pair.text for pair in pairs)
    model_path = MODEL_DIR / f"{name}.joblib"

    started = perf_counter()
    model_bytes, metadata, saved = read_saved_artifacts(
        name, data, model_path, ML_REPORT_DIR
    )
    for key in ("classifier_parameters", "vectorization", "encoder_config"):
        if metadata.get(key) != saved.get(key):
            raise ValueError(f"{name}: поле {key} расходится с исходным отчётом.")

    model, width = load_verified_classifier(name, model_path, model_bytes, metadata)
    timing: dict[str, Any] = {"classifier_load_seconds": perf_counter() - started}

    original_input: tuple[str, ...] | NDArray[np.float64] = original_texts
    rewrite_input: tuple[str, ...] | NDArray[np.float32] | NDArray[np.float64]
    rewrite_input = rewrite_texts
    if name == CATBOOST_STRUCTURED_EMBEDDINGS:
        from hybrid_scam_detection.ml.embedding_cache import load_partition_embeddings
        from hybrid_scam_detection.ml.embeddings import extract_embeddings, load_encoder

        started = perf_counter()
        cached = load_partition_embeddings(data, "validation")
        validation_input = semantic_validation_input(name, data, metadata, cached)
        original_input = validation_input[indices]
        timing["original_cache_and_features_seconds"] = perf_counter() - started

        started = perf_counter()
        encoder = load_encoder(local_files_only=True)
        timing["encoder_load_seconds"] = perf_counter() - started

        processing_started = perf_counter()
        embeddings = extract_embeddings(encoder, rewrite_texts)
        timing["rewrite_tokenization_seconds"] = embeddings.tokenization_seconds
        timing["rewrite_embedding_seconds"] = embeddings.embedding_seconds
        timing["rewrite_chunks"] = embeddings.chunk_count

        started = perf_counter()
        rewrite_input = build_semantic_features(
            rewrite_texts, embeddings.vectors, include_structured=True
        )
        if (
            rewrite_input.shape != (len(pairs), width)
            or str(rewrite_input.dtype) != (metadata["input_dtype"])
        ):
            raise ValueError("Матрица переформулировок не соответствует модели.")
        timing["rewrite_feature_seconds"] = perf_counter() - started
    else:
        processing_started = perf_counter()

    started = perf_counter()
    rewrite_scores = positive_class_scores(model, rewrite_input)
    finished = perf_counter()
    timing["rewrite_predict_seconds"] = finished - started
    timing["rewrite_processing_seconds"] = finished - processing_started
    timing["rewrite_with_encoder_load_seconds"] = timing[
        "rewrite_processing_seconds"
    ] + timing.get("encoder_load_seconds", 0.0)

    started = perf_counter()
    original_scores = positive_class_scores(model, original_input)
    timing["original_predict_seconds"] = perf_counter() - started

    return (
        original_scores,
        rewrite_scores,
        {
            "model_sha256": metadata["model_sha256"],
            "feature_count": width,
            "encoder_config": metadata.get("encoder_config"),
            "timing": timing,
        },
    )


def _write_recall_plot(rows: list[dict[str, Any]], output: Path) -> None:
    """Сравнивает Recall на исходных парах и переформулировках."""
    with rc_context(PLOT_STYLE):
        figure = Figure(figsize=(9, 3.9), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        positions = np.arange(len(rows))
        for key, label, offset, color in (
            ("original_recall", "Оригиналы", -0.18, COLORS["Non-scam"]),
            ("rewrite_recall", "Переформулировки", 0.18, COLORS["Scam"]),
        ):
            values = [100 * row[key] for row in rows]
            bars = axis.barh(
                positions + offset, values, height=0.31, label=label, color=color
            )
            axis.bar_label(
                bars, labels=[f"{value:.1f}%" for value in values], padding=4
            )

        axis.set(
            title=f"Распознавание Scam на Validation · {rows[0]['count']} пар",
            xlabel="Recall Scam, %",
            yticks=positions,
            yticklabels=[MODEL_LABELS[row["model_id"]] for row in rows],
            xlim=(0, 111),
            xticks=range(0, 101, 20),
        )
        axis.invert_yaxis()
        axis.grid(axis="x")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
        figure.savefig(output, dpi=165)


def _save_local_pairs(
    directory: Path,
    data: TrainingData,
    pairs: list[RewritePair],
    provenance: dict[str, Any],
) -> None:
    """Записывает выборку и её идентичность только в локальные артефакты."""
    validation = data.validation
    path = directory / "validation_rewrites.csv"
    write_csv(
        path,
        TEST_REWRITE_COLUMNS,
        (
            {
                "message_id": validation.message_ids[index],
                "rewrite_id": pair.rewrite_id,
                "text": pair.text,
                "target": validation.targets[index],
                "category": validation.categories[index],
                "group_id": validation.group_ids[index],
            }
            for pair in pairs
            for index in (pair.original_index,)
        ),
    )
    metadata = {**provenance, "output_sha256": {path.name: sha256_file(path)}}
    (directory / "manifest.json").write_text(format_json(metadata), encoding="utf-8")


def run_study(split_manifest: Path, prepared_manifest: Path) -> None:
    """Готовит пары, считает метрики и публикует только агрегаты."""
    data = read_training_data(split_manifest)
    pairs, provenance = prepare_validation_rewrites(
        data, split_manifest, prepared_manifest
    )
    if not pairs:
        raise ValueError("В Validation нет допустимых пар для анализа.")

    categories = np.array([data.validation.categories[p.original_index] for p in pairs])
    category_names = sorted(set(categories))
    comparisons = []
    by_category = []
    pair_scores = []
    model_details = {}
    errors = {"originals": {}, "rewrites": {}}
    for name in CANDIDATES:
        original, rewrite, details = _predict_pairs(name, data, pairs)
        comparisons.append({"model_id": name, **paired_metrics(original, rewrite)})
        model_details[name] = details
        errors["originals"][name] = original < DECISION_THRESHOLD
        errors["rewrites"][name] = rewrite < DECISION_THRESHOLD
        for category in category_names:
            mask = categories == category
            by_category.append(
                {
                    "model_id": name,
                    "category": category,
                    **paired_metrics(original[mask], rewrite[mask]),
                }
            )
        for pair, before, after in zip(pairs, original, rewrite, strict=True):
            pair_scores.append(
                {
                    "model_id": name,
                    "message_id": data.validation.message_ids[pair.original_index],
                    "rewrite_id": pair.rewrite_id,
                    "original_score": float(before),
                    "rewrite_score": float(after),
                    "score_change": float(after - before),
                }
            )

    overlaps = {}
    for subset, masks in errors.items():
        pairwise, totals = error_overlap(masks)
        overlaps[subset] = {"pairwise": pairwise, **totals}

    local = Path("artifacts/validation_rewrites") / data.revision
    local.mkdir(parents=True, exist_ok=True)
    _save_local_pairs(local, data, pairs, provenance)
    write_csv(local / "pair_scores.csv", tuple(pair_scores[0]), pair_scores)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT_DIR / "comparison.csv", tuple(comparisons[0]), comparisons)
    write_csv(REPORT_DIR / "category_metrics.csv", tuple(by_category[0]), by_category)
    summary = {
        "provenance": provenance,
        "classification_threshold": DECISION_THRESHOLD,
        "unit": "One positive Validation original and its direct rewrite.",
        "score_change_direction": "rewrite minus original",
        "comparison": comparisons,
        "models": model_details,
        "error_overlap": overlaps,
        "timing_method": (
            "One batch run per model; classifier loading measured separately. "
            "TF-IDF time includes its fitted vectorizer. MiniLM is loaded once on CPU "
            "from local weights; no rewrite embedding cache. The original semantic "
            "scores use the verified Validation cache. Rewrite processing includes "
            "tokenization through prediction and excludes encoder loading; "
            "rewrite_with_encoder_load_seconds includes that loading."
        ),
        "limitations": [
            "Positive examples only; false positive rates are not observed.",
            "Scores are model outputs without probability calibration.",
            "Validation paired comparison; no test data or threshold selection.",
        ],
    }
    (REPORT_DIR / "summary.json").write_text(format_json(summary), encoding="utf-8")
    _write_recall_plot(comparisons, REPORT_DIR / "recall_comparison.png")


def main() -> None:
    """Запускает исследование на явно указанных локальных manifest."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--prepared-manifest", required=True, type=Path)
    args = parser.parse_args()
    run_study(args.manifest.expanduser(), args.prepared_manifest.expanduser())


if __name__ == "__main__":
    main()
