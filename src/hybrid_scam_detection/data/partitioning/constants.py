"""Параметры группировки и разбиения сообщений."""

# Блоки ограничивают объём промежуточных матриц при точном поиске.
NGRAM_LENGTH = 5
DEFAULT_BLOCK_SIZE = 64

# Исследовательские пороги и нижняя граница выборочной проверки пар.
THRESHOLDS = (70, 80, 85, 90, 95)
REVIEW_FLOOR = 65

# Утверждённый включительный порог для окончательных компонент.
THRESHOLD_PERCENT = 70

# Порядок выборок задаёт также приоритет при равном вкладе группы.
SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)

# Фиксированное состояние генератора и бюджет вариантов для воспроизводимости.
RANDOM_SEED = 42
CANDIDATES = 32
ALGORITHM_VERSION = "1"

# Параметры группировки, записываемые в manifest и сводку.
GROUPING_PARAMETERS = {
    "threshold": THRESHOLD_PERCENT / 100,
    "inclusive": True,
    "metric": "exact binary character n-gram Jaccard",
    "ngram_length": NGRAM_LENGTH,
    "normalization": "diagnostic_key",
    "component_rule": "connected components with alias and rewrite links",
}

# Размеру и каждому классу назначен отдельный вес, категории делят общий вес.
SIZE_WEIGHT = 4
CLASS_WEIGHT = 2
STRATA_WEIGHT = 1

# Параметры стратификации, зафиксированные для повторного запуска.
SPLITTING_PARAMETERS = {
    "method": "seeded shuffled-order greedy stratification with class coverage",
    "fractions": dict(zip(SPLITS, FRACTIONS, strict=True)),
    "candidates": CANDIDATES,
    "objective": (
        "weighted squared deviations of allocated shares from target shares, "
        "summed over splits; each feature divided by its global count before squaring"
    ),
    "weights": {
        "size": SIZE_WEIGHT,
        "per_class": CLASS_WEIGHT,
        "class_category_family_total": STRATA_WEIGHT,
    },
    "class_coverage": "seed each split with small groups covering both classes",
    "ties": "seeded shuffle for equal seed sizes; split order; lowest candidate index",
}
