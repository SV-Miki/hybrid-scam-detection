"""Агрегированная статистика совпадающих ключей сообщений."""

from typing import Any

import pandas as pd

from hybrid_scam_detection.data.constants import CLASS_LABELS


def duplicate_summary(keys: pd.Series, metadata: pd.DataFrame) -> dict[str, Any]:
    """Считает группы совпадений и строки в них по областям сравнения."""
    data = metadata[["class", "category"]].assign(key=keys).dropna(subset=["key"])

    def counts(sizes: pd.Series) -> dict[str, int]:
        return {
            "groups": len(sizes),
            "rows": int(sizes.sum()),
            "extra_rows": int((sizes - 1).sum()),
        }

    groups = data.groupby("key", sort=False).agg(
        size=("class", "size"),
        classes=("class", "nunique"),
        categories=("category", "nunique"),
    )
    groups = groups[groups["size"].gt(1)]

    within_class = {}
    for label in CLASS_LABELS:
        class_keys = data.loc[data["class"].eq(label), "key"]
        sizes = class_keys.value_counts()
        within_class[label] = counts(sizes[sizes.gt(1)])

    return {
        "all": counts(groups["size"]),
        "within_class": within_class,
        "cross_class": counts(groups.loc[groups["classes"].gt(1), "size"]),
        "cross_category": counts(groups.loc[groups["categories"].gt(1), "size"]),
    }
