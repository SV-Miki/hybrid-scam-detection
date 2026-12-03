"""Сохранение агрегатов и графиков EDA."""

from pathlib import Path

from hybrid_scam_detection.common.file_io import format_json
from hybrid_scam_detection.data.exploration.analysis import EdaResult
from hybrid_scam_detection.data.exploration.plots import write_plots


def write_reports(result: EdaResult, output_dir: Path) -> None:
    """Сохраняет агрегированный отчёт и числовые графики."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        format_json(result.report),
        encoding="utf-8",
    )
    write_plots(result, output_dir)
