"""Числовые признаки длины и оформления исходного текста."""

from collections.abc import Sequence
from unicodedata import category

import numpy as np
from numpy.typing import NDArray

from hybrid_scam_detection.data.text_metrics import PATTERNS, PHONE
from hybrid_scam_detection.ml.constants import EMBEDDING_DIMENSION

# Порядок определений соответствует столбцам матрицы и коэффициентам модели.
FORMAT_FEATURE_DEFINITIONS = {
    "char_count": "Число символов Unicode в исходном тексте (len).",
    "word_count": "Число фрагментов, разделённых пробельными символами (split).",
    "line_count": "Число строк по splitlines, без добавочной строки в конце.",
    "uppercase_ratio": "Доля заглавных букв (isupper) среди букв (isalpha).",
    "digit_ratio": "Доля цифр (isdigit) среди всех символов.",
    "punctuation_ratio": "Доля символов категории Unicode P среди всех символов.",
    "whitespace_ratio": "Доля пробельных символов (isspace) среди всех символов.",
}
FORMAT_FEATURE_NAMES = tuple(FORMAT_FEATURE_DEFINITIONS)
COUNT_FEATURE_NAMES = FORMAT_FEATURE_NAMES[:3]

# Для структурированной модели используем те же эвристики, что и в EDA.
STRUCTURED_FEATURE_DEFINITIONS = {
    **FORMAT_FEATURE_DEFINITIONS,
    "has_url": f"Совпадение с шаблоном URL: {PATTERNS['url'].pattern}",
    "has_email": f"Совпадение с шаблоном email: {PATTERNS['email'].pattern}",
    "has_phone": f"Совпадение с шаблоном возможного номера: {PHONE.pattern}",
    "has_money": f"Совпадение с шаблоном суммы: {PATTERNS['money'].pattern}",
    "has_currency_symbol": "Есть хотя бы один символ категории Unicode Sc.",
    "has_list_marker": f"Шаблон маркера списка: {PATTERNS['list_marker'].pattern}",
    "has_html": f"Совпадение с шаблоном HTML: {PATTERNS['html'].pattern}",
}
STRUCTURED_FEATURE_NAMES = tuple(STRUCTURED_FEATURE_DEFINITIONS)


def extract_format_features(texts: Sequence[str]) -> NDArray[np.float64]:
    """Возвращает семь формальных признаков в фиксированном порядке."""
    rows = []
    for text in texts:
        char_count = len(text)
        letters = [char for char in text if char.isalpha()]
        uppercase = sum(char.isupper() for char in letters)
        digits = sum(char.isdigit() for char in text)
        punctuation = sum(category(char).startswith("P") for char in text)
        whitespace = sum(char.isspace() for char in text)

        rows.append(
            (
                char_count,
                len(text.split()),
                len(text.splitlines()),
                uppercase / len(letters) if letters else 0.0,
                digits / char_count if char_count else 0.0,
                punctuation / char_count if char_count else 0.0,
                whitespace / char_count if char_count else 0.0,
            )
        )

    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FORMAT_FEATURE_NAMES))


def log_format_counts(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Применяет log1p к трём счётчикам, сохраняя доли как есть."""
    transformed = features.copy()
    counts = slice(0, len(COUNT_FEATURE_NAMES))
    transformed[:, counts] = np.log1p(features[:, counts])
    return transformed


def extract_structured_features(texts: Sequence[str]) -> NDArray[np.float64]:
    """Дополняет признаки формата семью индикаторами из исходного текста."""
    format_features = extract_format_features(texts)
    flags = [
        (
            bool(PATTERNS["url"].search(text)),
            bool(PATTERNS["email"].search(text)),
            bool(PHONE.search(text)),
            bool(PATTERNS["money"].search(text)),
            any(category(char) == "Sc" for char in text),
            bool(PATTERNS["list_marker"].search(text)),
            bool(PATTERNS["html"].search(text)),
        )
        for text in texts
    ]
    binary_count = len(STRUCTURED_FEATURE_NAMES) - len(FORMAT_FEATURE_NAMES)
    binary_features = np.asarray(flags, dtype=np.float64).reshape(-1, binary_count)
    return np.column_stack((format_features, binary_features))


def semantic_feature_metadata(
    *, include_structured: bool
) -> dict[str, str | int | list[str]]:
    """Описывает числовой вход в порядке столбцов обученной модели."""
    names = [f"embedding_{index:03d}" for index in range(EMBEDDING_DIMENSION)]
    if include_structured:
        names = [*STRUCTURED_FEATURE_NAMES, *names]

    return {
        "input_type": "structured_and_embeddings"
        if include_structured
        else "embeddings",
        "feature_count": len(names),
        "feature_names": names,
    }


def build_semantic_features(
    texts: Sequence[str],
    embeddings: NDArray[np.float32],
    *,
    include_structured: bool,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Формирует числовой вход из выровненных текстов и эмбеддингов."""
    from hybrid_scam_detection.ml.embeddings import validate_embeddings

    validate_embeddings(embeddings, len(texts))
    if not include_structured:
        return embeddings

    structured = extract_structured_features(texts)
    if structured.shape != (len(texts), len(STRUCTURED_FEATURE_NAMES)) or not (
        np.isfinite(structured).all()
    ):
        raise ValueError("Некорректная матрица структурированных признаков.")

    return np.concatenate((structured, embeddings), axis=1)
