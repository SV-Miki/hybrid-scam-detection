"""Эвристические текстовые характеристики для анализа ScamBench."""

import re
import unicodedata

import pandas as pd

# Подписи эвристик для сопоставления таблиц и графиков.
FEATURE_LABELS = {
    "url": "Ссылки",
    "email": "Email",
    "phone": "Возможные телефоны",
    "money": "Денежные суммы",
    "currency_symbol": "Символы валют",
    "multiline": "Несколько строк",
    "list_marker": "Маркер списка",
    "reporting_phrase": "Фраза о произошедшем",
    "placeholder": "Служебный маркер",
    "html": "HTML-разметка",
}
# Эвристики для контактных данных, денежных сумм и формата сообщения.
PATTERNS = {
    "url": re.compile(
        r"(?i)(?<![@\w.])(?:https?://[^\s<>]+|www\.[^\s<>]+|"
        r"(?:[a-z0-9][a-z0-9-]*\.)+(?:com|org|net|gov|edu|io|co|uk)\b)"
    ),
    "email": re.compile(r"(?i)\b[\w.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+\b"),
    "money": re.compile(
        r"(?i)(?:[$€£¥₹]\s*\d|\b(?:USD|EUR|GBP|CAD|AUD)\s*\d|"
        r"\b\d[\d.,]*\s*(?:USD|EUR|GBP|CAD|AUD|dollars?|euros?|pounds?)\b)"
    ),
    "list_marker": re.compile(r"(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]+"),
    "reporting_phrase": re.compile(
        r"(?i)\b(?:i|we) (?:received|got|was contacted|were contacted|applied|"
        r"reported|was told|were told)\b"
    ),
    "placeholder": re.compile(
        r"(?i)\[(?:name|email|phone|url|link|address|redacted|company)[^\]\n]{0,40}\]"
        r"|\b(?:xxx+|redacted)\b"
    ),
    "html": re.compile(r"(?i)</?(?:a|p|div|br|span|html|body)\b"),
}

# Допускаем распространённые разделители номера и ограничиваем его границы.
PHONE = re.compile(
    r"(?<![\w$€£¥₹])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})"
    r"[ .-]?\d{3}[ .-]?\d{4}(?![\w])"
)
# Числовые характеристики, используемые в сводках оригиналов и пар.
CHARACTER_METRICS = ("uppercase_pct", "digit_pct", "punctuation_pct")
LENGTH_METRICS = ("characters", "words")
NUMERIC_METRICS = LENGTH_METRICS + CHARACTER_METRICS


def diagnostic_key(text: str) -> str:
    """Сворачивает регистр и пробельные символы для сравнения."""
    return " ".join(text.casefold().split())


def text_metrics(text: str) -> dict[str, int | float | bool]:
    """Измеряет длину и эвристические свойства текста для EDA."""
    length = len(text)
    counts = {
        "uppercase_pct": sum(char.isupper() for char in text),
        "digit_pct": sum(char.isdigit() for char in text),
        "punctuation_pct": sum(
            unicodedata.category(char).startswith("P") for char in text
        ),
    }

    return {
        "characters": length,
        "words": len(text.split()),
        **{
            name: 100 * count / length if length else 0.0
            for name, count in counts.items()
        },
        **{name: bool(pattern.search(text)) for name, pattern in PATTERNS.items()},
        "phone": bool(PHONE.search(text)),
        "currency_symbol": any(unicodedata.category(char) == "Sc" for char in text),
        "multiline": len(text.splitlines()) > 1,
    }


def measure_texts(texts: pd.Series) -> pd.DataFrame:
    """Строит числовую таблицу без текстов и совпавших фрагментов."""
    return pd.DataFrame(
        (text_metrics(text) for text in texts),
        index=texts.index,
        columns=[*NUMERIC_METRICS, *FEATURE_LABELS],
    )
