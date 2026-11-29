"""Формирование JSON и CSV и запуск генерации графиков EDA."""

from pathlib import Path
from typing import Any

import pandas as pd

from hybrid_scam_detection.common.file_io import format_json
from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.data.exploration.analysis import EdaResult
from hybrid_scam_detection.data.exploration.plots import write_plots
from hybrid_scam_detection.data.text_metrics import FEATURE_LABELS


def _write_csv(output_dir: Path, name: str, rows: list[dict[str, Any]]) -> None:
    """Сохраняет таблицу агрегатов в UTF-8."""
    pd.DataFrame(rows).to_csv(output_dir / name, index=False, float_format="%.6f")


def _write_file_schema(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет схемы файлов и профили столбцов."""
    schema = []

    for file in report["files"]:
        file_info = {
            key: file[key]
            for key in ("file", "class", "rows", "column_count", "fully_empty_rows")
        }
        category_checks = {
            f"category_{key}": value for key, value in file["category_check"].items()
        }
        annotation_checks = {
            f"annotation_{key}": value
            for key, value in (file["annotation_check"] or {}).items()
        }

        schema.extend(
            {**file_info, **column, **category_checks, **annotation_checks}
            for column in file["columns"]
        )

    _write_csv(output_dir, "file_schema.csv", schema)


def _write_distribution_tables(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет численность по классам и категориям."""
    _write_csv(
        output_dir,
        "class_distribution.csv",
        [
            {
                **{k: v for k, v in item.items() if k != "descriptions"},
                **item["descriptions"],
            }
            for item in report["classes"]
        ],
    )

    _write_csv(
        output_dir,
        "category_distribution.csv",
        [
            {
                "category": item["category"],
                "class": label,
                "rows": item["rows"][label],
                "originals": item["originals"][label],
            }
            for item in report["categories"]
            for label in CLASS_LABELS
        ],
    )


def _write_duplicate_table(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет сводку повторов по областям сравнения."""
    duplicates = []

    for mode, summary in report["duplicates"].items():
        for scope in ("all", "cross_class", "cross_category"):
            duplicates.append({"mode": mode, "scope": scope, **summary[scope]})

        for label, counts in summary["within_class"].items():
            duplicates.append(
                {"mode": mode, "scope": "within_class", "class": label, **counts}
            )

    _write_csv(output_dir, "duplicates.csv", duplicates)


def _write_text_tables(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет сводки характеристик оригинальных текстов."""
    grouped = [
        {"class": label, "category": "all", **summary}
        for label, summary in report["text_by_class"].items()
    ] + report["text_by_category_and_class"]

    numeric = []
    features = []

    for group in grouped:
        identifiers = {key: group[key] for key in ("class", "category", "n")}
        numeric.extend(
            {**identifiers, "metric": metric, **stats}
            for metric, stats in group["numeric"].items()
        )
        features.extend(
            {**identifiers, "feature": feature, **stats}
            for feature, stats in group["features"].items()
        )

    _write_csv(output_dir, "text_statistics.csv", numeric)
    _write_csv(output_dir, "text_features.csv", features)


def _write_rewrite_tables(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет парные сравнения оригиналов и переформулировок."""
    rewrites = report["rewrites"]
    original = rewrites["original_in_pairs"]
    rewritten = rewrites["rewrite_in_pairs"]

    _write_csv(
        output_dir,
        "rewrite_numeric.csv",
        [
            {"version": version, "metric": metric, **stats}
            for version, values in (
                ("original", original["numeric"]),
                ("rewrite", rewritten["numeric"]),
                ("paired_delta", rewrites["paired_delta"]),
            )
            for metric, stats in values.items()
        ],
    )

    original_features = original["features"]
    rewrite_features = rewritten["features"]
    feature_changes = rewrites["paired_feature_changes"]
    _write_csv(
        output_dir,
        "rewrite_features.csv",
        [
            {
                "feature": name,
                "original_count": original_features[name]["count"],
                "original_pct": original_features[name]["pct"],
                "rewrite_count": rewrite_features[name]["count"],
                "rewrite_pct": rewrite_features[name]["pct"],
                **feature_changes[name],
            }
            for name in FEATURE_LABELS
        ],
    )


def _write_tables(report: dict[str, Any], output_dir: Path) -> None:
    """Сохраняет сводные таблицы EDA."""
    _write_file_schema(report, output_dir)
    _write_distribution_tables(report, output_dir)
    _write_duplicate_table(report, output_dir)
    _write_text_tables(report, output_dir)
    _write_rewrite_tables(report, output_dir)


def write_reports(result: EdaResult, output_dir: Path) -> None:
    """Сохраняет только агрегаты, таблицы и числовые графики."""
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "report.json").write_text(
        format_json(result.report),
        encoding="utf-8",
    )

    _write_tables(result.report, output_dir)
    write_plots(result, output_dir)
