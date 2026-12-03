"""Агрегированный исследовательский анализ исходных сообщений ScamBench."""

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from hybrid_scam_detection.data.categories import known_category, normalize_categories
from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.data.duplicates import duplicate_summary
from hybrid_scam_detection.data.reader import RawDataset, SourceFile
from hybrid_scam_detection.data.text_metrics import (
    FEATURE_LABELS,
    NUMERIC_METRICS,
    diagnostic_key,
    measure_texts,
)

# Ожидаемая структура служебных аннотаций ScamBench.
ANNOTATION_KEYS = {"persuasion_strategies", "red_flags", "severity_level"}

# Справочник полей для интерпретации публичного отчёта.
FIELD_ROLES = {
    "description": "Оригинальный текст, доступный модели при предсказании.",
    "rewrite_description": "Парная версия сообщения для отдельной оценки устойчивости.",
    "annotation": "Служебная разметка стратегий убеждения, флагов и серьёзности.",
    "category": "Категория сообщения для диагностики и оценки по подгруппам.",
    "dollars_lost": "Заявленная денежная потеря, метаданные о последствиях.",
    "location": "Географические метаданные записи.",
    "date_reported": "Дата и время регистрации записи.",
    "business_name_used": "Название организации, указанное в записи.",
}


@dataclass(frozen=True)
class EdaResult:
    """Агрегаты и числовые наблюдения для построения графиков."""

    report: dict[str, Any]
    original_metrics: pd.DataFrame
    paired_lengths: pd.DataFrame


def _text_state(values: pd.Series) -> dict[str, int]:
    """Различает пустые поля и поля из пробельных символов."""
    return {
        "missing": int(values.isna().sum()),
        "whitespace_only": int(values.str.strip().eq("").sum()),
        "nonempty": int(_nonempty(values).sum()),
    }


def _nonempty(values: pd.Series) -> pd.Series:
    """Отмечает поля, содержащие непробельные символы."""
    return values.str.strip().ne("").fillna(False)


def _categories(source: SourceFile) -> tuple[pd.Series, dict[str, Any]]:
    """Сопоставляет исходные категории с именем файла без публикации значений."""
    frame = source.frame
    expected = known_category(source.path.stem) or "unknown"

    if "category" not in frame:
        return pd.Series("missing", index=frame.index), {
            "column_present": False,
            "filename_category": expected,
            "missing_or_blank": len(frame),
            "unrecognized": 0,
            "mismatched": None,
        }

    categories = normalize_categories(frame["category"])
    present = categories.ne("missing")

    return categories, {
        "column_present": True,
        "filename_category": expected,
        "missing_or_blank": int((~present).sum()),
        "unrecognized": int(categories.eq("unknown").sum()),
        "mismatched": int((present & categories.ne(expected)).sum())
        if expected != "unknown"
        else None,
    }


def _structured_annotations(values: pd.Series) -> dict[str, int]:
    """Проверяет синтаксис JSON и структуру служебной разметки."""
    counts = {"expected_structure": 0, "other_valid_json": 0, "invalid_json": 0}

    for value in values[_nonempty(values)]:
        try:
            obj = json.loads(value)
        except json.JSONDecodeError:
            counts["invalid_json"] += 1
            continue

        if (
            isinstance(obj, dict)
            and set(obj) == ANNOTATION_KEYS
            and isinstance(obj["persuasion_strategies"], list)
            and isinstance(obj["red_flags"], list)
            and isinstance(obj["severity_level"], str)
        ):
            counts["expected_structure"] += 1
        else:
            counts["other_valid_json"] += 1

    return counts


def _column_profile(name: str, values: pd.Series) -> dict[str, Any]:
    """Описывает тип чтения, пропуски и наблюдаемый формат поля."""
    present = values[_nonempty(values)]
    observed = "empty"

    if not present.empty:
        observed = "text"

        if (
            name == "dollars_lost"
            and present.str.fullmatch(r"[+-]?\d+(?:\.\d+)?").all()
        ):
            observed = "numeric"

        if name == "date_reported":
            valid = pd.to_datetime(present, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            observed = "datetime" if valid.notna().all() else "mixed"

        if name == "annotation":
            observed = "serialized_annotation"

        if name == "category":
            observed = "categorical"

    return {
        "name": name,
        "dtype": str(values.dtype),
        "observed_type": observed,
        **_text_state(values),
    }


def _profile_file(source: SourceFile, category_check: dict[str, Any]) -> dict[str, Any]:
    """Формирует сводку схемы и пропусков одного исходного файла."""
    frame = source.frame
    empty = pd.DataFrame({name: ~_nonempty(frame[name]) for name in frame})

    return {
        "file": source.path.as_posix(),
        "class": source.path.parts[0],
        "target": source.target,
        "rows": len(frame),
        "column_count": len(frame.columns),
        "fully_empty_rows": int(empty.all(axis=1).sum()),
        "columns": [_column_profile(name, frame[name]) for name in frame],
        "category_check": category_check,
        "annotation_check": _structured_annotations(frame["annotation"])
        if "annotation" in frame
        else None,
    }


def summarize_numeric(values: pd.Series) -> dict[str, float | None]:
    """Вычисляет среднее и линейно интерполированные квантили."""
    names = ("min", "p05", "p25", "median", "p75", "p95", "max")

    if values.empty:
        return dict.fromkeys((*names, "mean"))

    array = values.to_numpy(dtype=float)
    points = np.percentile(array, [0, 5, 25, 50, 75, 95, 100])

    return {
        **dict(zip(names, points.tolist(), strict=True)),
        "mean": float(array.mean()),
    }


def _feature_summary(metrics: pd.DataFrame) -> dict[str, Any]:
    """Сводит длины, доли символов и частоты эвристических признаков."""
    count = len(metrics)
    present = {feature: int(metrics[feature].sum()) for feature in FEATURE_LABELS}

    return {
        "n": count,
        "numeric": {name: summarize_numeric(metrics[name]) for name in NUMERIC_METRICS},
        "features": {
            name: {"count": hits, "pct": 100 * hits / count if count else None}
            for name, hits in present.items()
        },
    }


def _overlap(original: pd.Series, rewrite: pd.Series) -> dict[str, int]:
    """Считает совпадения текстов между оригиналами и переформулировками."""
    common = set(original) & set(rewrite)
    same_pair = int((original.reindex(rewrite.index).eq(rewrite).fillna(False)).sum())
    originals_per_key = original.value_counts()
    rewrite_hits = rewrite[rewrite.isin(common)]
    paired_hits = original.reindex(rewrite_hits.index).eq(rewrite_hits).fillna(False)
    other_row = rewrite_hits.map(originals_per_key).gt(paired_hits.astype(int))

    return {
        "shared_text_groups": len(common),
        "original_rows": int(original.isin(common).sum()),
        "rewrite_rows": len(rewrite_hits),
        "same_pair_rows": same_pair,
        "rewrite_rows_matching_other_original": int(other_row.sum()),
    }


def _paired_feature_changes(
    original_metrics: pd.DataFrame, rewrite_metrics: pd.DataFrame
) -> dict[str, dict[str, int]]:
    """Считает появления и исчезновения текстовых признаков в паре."""
    changes = {}

    for name in FEATURE_LABELS:
        original = original_metrics[name].astype(bool)
        rewrite = rewrite_metrics[name].astype(bool)
        changes[name] = {
            "gained": int((rewrite & ~original).sum()),
            "lost": int((~rewrite & original).sum()),
        }

    return changes


def _rewrite_summary(
    rows: pd.DataFrame, originals: pd.Series, metrics: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Сравнивает версии на одних и тех же строках исходных таблиц."""
    rewrite_values = rows["rewrite"]
    available_fields = rewrite_values[rows["rewrite_column"]]
    rewrites = rewrite_values[_nonempty(rewrite_values)]
    paired = rewrites[rewrites.index.isin(originals.index)]
    normalized_rewrites = rewrites.map(diagnostic_key)

    rewrite_metrics = measure_texts(paired)
    original_metrics = metrics.loc[paired.index]
    metric_names = list(NUMERIC_METRICS)
    deltas = rewrite_metrics[metric_names] - original_metrics[metric_names]

    paired_lengths = pd.DataFrame(
        {
            "original_chars": original_metrics["characters"],
            "rewrite_chars": rewrite_metrics["characters"],
            "original_words": original_metrics["words"],
            "rewrite_words": rewrite_metrics["words"],
        }
    )

    return {
        "rows_with_column": int(rows["rewrite_column"].sum()),
        "rows_without_column": int((~rows["rewrite_column"]).sum()),
        **_text_state(available_fields),
        "available_pairs": len(paired),
        "rewrites_without_original": len(rewrites) - len(paired),
        "pairs_by_category": rows.loc[paired.index, "category"]
        .value_counts()
        .to_dict(),
        "overlap": {
            "exact": _overlap(originals, rewrites),
            "normalized": _overlap(originals.map(diagnostic_key), normalized_rewrites),
        },
        "rewrite_duplicates_normalized": duplicate_summary(normalized_rewrites, rows),
        "original_in_pairs": _feature_summary(original_metrics),
        "rewrite_in_pairs": _feature_summary(rewrite_metrics),
        "paired_delta": {
            name: summarize_numeric(deltas[name]) for name in NUMERIC_METRICS
        },
        "paired_feature_changes": _paired_feature_changes(
            original_metrics, rewrite_metrics
        ),
        "shorter": int(deltas["characters"].lt(0).sum()),
        "same_character_length": int(deltas["characters"].eq(0).sum()),
        "longer": int(deltas["characters"].gt(0).sum()),
    }, paired_lengths


def _category_distribution(
    rows: pd.DataFrame, metrics: pd.DataFrame
) -> list[dict[str, Any]]:
    """Считает строки и непустые оригиналы по категориям и классам."""
    result = []

    for category in sorted(rows["category"].unique()):
        category_rows = rows[rows["category"].eq(category)]
        counts = {
            label: int((category_rows["class"].eq(label)).sum())
            for label in CLASS_LABELS
        }
        original_counts = {
            label: int(
                (metrics["category"].eq(category) & metrics["class"].eq(label)).sum()
            )
            for label in CLASS_LABELS
        }

        result.append(
            {"category": category, "rows": counts, "originals": original_counts}
        )

    return result


def _collect_rows(dataset: RawDataset) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Собирает строки для анализа и профили исходных файлов."""
    files = []
    frames = []

    for source in dataset.files:
        frame = source.frame
        categories, category_check = _categories(source)
        files.append(_profile_file(source, category_check))

        frames.append(
            pd.DataFrame(
                {
                    "class": source.path.parts[0],
                    "category": categories,
                    "description": frame["description"],
                    "rewrite": frame.get(
                        "rewrite_description",
                        pd.Series(pd.NA, index=frame.index, dtype="string"),
                    ),
                    "rewrite_column": "rewrite_description" in frame,
                },
                index=frame.index,
            )
        )

    return pd.concat(frames, ignore_index=True), files


def _class_distribution(
    rows: pd.DataFrame, metrics: pd.DataFrame
) -> list[dict[str, Any]]:
    """Считает строки, непустые оригиналы и их доли по классам."""
    class_rows = []
    total_originals = len(metrics)

    for label, target in CLASS_LABELS.items():
        subset = rows[rows["class"].eq(label)]
        original_count = int(metrics["class"].eq(label).sum())

        class_rows.append(
            {
                "class": label,
                "target": target,
                "rows": len(subset),
                "originals": original_count,
                "share_pct": 100 * original_count / total_originals
                if total_originals
                else None,
                "descriptions": _text_state(subset["description"]),
            }
        )

    return class_rows


def analyze_dataset(dataset: RawDataset) -> EdaResult:
    """Строит воспроизводимые агрегаты для исходного снимка ScamBench."""
    rows, files = _collect_rows(dataset)
    originals = rows.loc[_nonempty(rows["description"]), "description"]
    metrics = measure_texts(originals).join(rows[["class", "category"]])

    normalized = originals.map(diagnostic_key)
    words = normalized.str.split()
    opening = words[words.str.len().ge(5)].map(lambda tokens: " ".join(tokens[:5]))

    categories = _category_distribution(rows, metrics)
    rewrites, paired_lengths = _rewrite_summary(rows, originals, metrics)

    return EdaResult(
        {
            "dataset_id": dataset.dataset_id,
            "revision": dataset.revision,
            "file_count": len(files),
            "field_roles": FIELD_ROLES,
            "rows": len(rows),
            "fully_empty_rows": sum(file["fully_empty_rows"] for file in files),
            "descriptions": _text_state(rows["description"]),
            "files": files,
            "classes": _class_distribution(rows, metrics),
            "categories": categories,
            "single_class_categories": [
                item["category"]
                for item in categories
                if sum(count > 0 for count in item["originals"].values()) == 1
            ],
            "duplicates": {
                "exact": duplicate_summary(originals, rows),
                "normalized": duplicate_summary(normalized, rows),
                "opening_five_words": duplicate_summary(opening, rows),
            },
            "text_by_class": {
                label: _feature_summary(metrics[metrics["class"].eq(label)])
                for label in CLASS_LABELS
            },
            "text_by_category_and_class": [
                {"category": category, "class": label, **_feature_summary(group)}
                for (category, label), group in metrics.groupby(["category", "class"])
            ],
            "rewrites": rewrites,
            "methodology": {
                "missing": "Пустое поле CSV; пробельные поля посчитаны отдельно.",
                "normalization": "Диагностический casefold и схлопывание пробелов.",
                "words": "Непустые фрагменты, разделённые пробельными символами.",
                "duplicate_rows": "Строки группы. extra_rows — повторы сверх первой.",
                "cross_class": "Разные целевые классы при одинаковом ключе текста.",
                "text_features": "Эвристики. Доли рассчитаны среди непустых текстов.",
                "character_pct": "Средняя по сообщениям доля от полной длины текста.",
                "opening_five_words": "Совпадение первых пяти слов требует проверки.",
                "paired_delta": "Переформулировка минус оригинал в одной строке.",
            },
        },
        metrics,
        paired_lengths,
    )
