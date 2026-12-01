"""Создание классификаторов для ML-экспериментов."""

from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from hybrid_scam_detection.ml.constants import (
    CATBOOST_EMBEDDINGS,
    CATBOOST_STRUCTURED,
    CATBOOST_STRUCTURED_EMBEDDINGS,
    DUMMY_PRIOR,
    EMBEDDING_MODEL_IDS,
    LOGISTIC_CHAR_TFIDF,
    LOGISTIC_FORMAT,
    LOGISTIC_WORD_CHAR_TFIDF,
    LOGISTIC_WORD_TFIDF,
    MODEL_IDS,
    TEXT_MODEL_IDS,
    TFIDF_MODEL_IDS,
)
from hybrid_scam_detection.ml.features import (
    extract_format_features,
    extract_structured_features,
    log_format_counts,
)

__all__ = [
    "CATBOOST_EMBEDDINGS",
    "CATBOOST_STRUCTURED",
    "CATBOOST_STRUCTURED_EMBEDDINGS",
    "DUMMY_PRIOR",
    "EMBEDDING_MODEL_IDS",
    "LOGISTIC_CHAR_TFIDF",
    "LOGISTIC_FORMAT",
    "LOGISTIC_WORD_CHAR_TFIDF",
    "LOGISTIC_WORD_TFIDF",
    "MODEL_IDS",
    "TEXT_MODEL_IDS",
    "TFIDF_MODEL_IDS",
    "create_model",
]


def _logistic_classifier() -> LogisticRegression:
    """Возвращает общий классификатор для логистических моделей."""
    # Нулевая доля L1 задаёт L2 без устаревшего параметра penalty.
    return LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        l1_ratio=0.0,
        class_weight=None,
        random_state=42,
    )


def _tfidf_vectorizer(analyzer: str) -> TfidfVectorizer:
    """Создаёт Word или Char TF-IDF с согласованными настройками."""
    is_word = analyzer == "word"
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(1, 2) if is_word else (3, 5),
        min_df=2,
        max_features=50_000 if is_word else 100_000,
        lowercase=True,
        sublinear_tf=True,
        norm="l2",
        stop_words=None,
    )


def _catboost_classifier() -> CatBoostClassifier:
    """Создаёт общий классификатор для трёх наборов признаков."""
    return CatBoostClassifier(
        iterations=500,
        depth=5,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        random_seed=42,
        task_type="CPU",
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        use_best_model=False,
    )


def create_model(model_id: str) -> DummyClassifier | Pipeline | CatBoostClassifier:
    """Создаёт модель с согласованными параметрами."""
    if model_id == DUMMY_PRIOR:
        return DummyClassifier(strategy="prior")

    if model_id == LOGISTIC_FORMAT:
        return Pipeline(
            [
                ("format_features", FunctionTransformer(extract_format_features)),
                ("log_counts", FunctionTransformer(log_format_counts)),
                ("scaler", StandardScaler()),
                ("classifier", _logistic_classifier()),
            ]
        )

    if model_id in TFIDF_MODEL_IDS:
        analyzer = {LOGISTIC_WORD_TFIDF: "word", LOGISTIC_CHAR_TFIDF: "char"}.get(
            model_id
        )
        if analyzer is None:
            vectorizer = FeatureUnion(
                [(name, _tfidf_vectorizer(name)) for name in ("word", "char")]
            )
        else:
            vectorizer = _tfidf_vectorizer(analyzer)

        return Pipeline([("tfidf", vectorizer), ("classifier", _logistic_classifier())])

    if model_id == CATBOOST_STRUCTURED:
        return Pipeline(
            [
                (
                    "structured_features",
                    FunctionTransformer(extract_structured_features),
                ),
                (
                    "classifier",
                    _catboost_classifier(),
                ),
            ]
        )

    if model_id in EMBEDDING_MODEL_IDS:
        return _catboost_classifier()

    raise ValueError(f"Неизвестная модель: {model_id}.")
