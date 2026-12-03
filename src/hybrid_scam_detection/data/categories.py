"""Нормализация категорий исходных записей ScamBench."""

import re

import pandas as pd

from hybrid_scam_detection.data.constants import CATEGORIES
from hybrid_scam_detection.data.text_metrics import diagnostic_key


def known_category(value: str) -> str | None:
    """Сопоставляет вариант написания с известной категорией."""
    return CATEGORIES.get(diagnostic_key(re.sub(r"[_-]+", " ", value)))


def normalize_categories(values: pd.Series) -> pd.Series:
    """Различает известные, отсутствующие и нераспознанные категории."""
    present = values.str.strip().ne("").fillna(False)
    known = values.fillna("").map(known_category)
    return known.fillna("unknown").where(present, "missing")
