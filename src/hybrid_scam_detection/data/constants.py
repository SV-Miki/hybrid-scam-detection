"""Общие константы локального снимка ScamBench."""

import re

# Идентификатор источника и целевой класс по каталогу.
DATASET_ID = "Shouninger/ScamBench"
DATASET_REVISION = "48c8cb284a7f454644f4006103587da13c05a2ed"
CLASS_LABELS = {"Non-scam": 0, "Scam": 1}

# Загрузчик проверяет Scam первым, независимо от порядка классов в отчётах.
DATASET_FOLDERS = ("Scam", "Non-scam")

# Manifest фиксирует ревизию и контрольные суммы воспроизводимых снимков.
MANIFEST_NAME = "manifest.json"
COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")

# Допустимые написания и канонические категории для аналитики.
CATEGORIES = {
    "advance fee loan": "advance fee loan",
    "advance loan fee": "advance fee loan",
    "employment": "employment",
    "imposter": "imposter",
    "investment": "investment",
    "lottery": "lottery",
    "tech support": "tech support",
}
