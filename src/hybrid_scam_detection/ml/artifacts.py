"""Проверка сохранённых артефактов и загрузка рабочей модели Word TF-IDF."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from hybrid_scam_detection.data.constants import CLASS_LABELS
from hybrid_scam_detection.ml.constants import LOGISTIC_WORD_TFIDF, MODEL_DIR

WORD_MODEL_PATH = MODEL_DIR / f"{LOGISTIC_WORD_TFIDF}.joblib"


def read_verified_model_bytes(path: Path, expected_sha256: object) -> bytes:
    """Проверяет контрольную сумму именно тех байтов, которые будут загружены."""
    if path.is_symlink():
        raise ValueError(f"{path.name}: ожидался обычный локальный файл.")

    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 модели не совпадает.")
    return contents


def load_word_tfidf(path: Path) -> Pipeline:
    """Загружает доверенный локальный joblib по соседним метаданным."""
    model, _ = load_verified_word_tfidf(path)
    return model


def load_verified_word_tfidf(
    path: Path, metadata_path: Path | None = None
) -> tuple[Pipeline, str]:
    """Загружает рабочую модель и возвращает проверенный SHA-256 её байтов."""
    if metadata_path is None:
        metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("model_id") != LOGISTIC_WORD_TFIDF
    ):
        raise ValueError(f"{metadata_path.name}: ожидались метаданные Word TF-IDF.")
    vectorization = metadata.get("vectorization")
    width = (
        vectorization.get("total_features") if isinstance(vectorization, dict) else None
    )
    if type(width) is not int or width <= 0:
        raise ValueError(f"{metadata_path.name}: неверное число признаков.")

    digest = metadata.get("model_sha256")
    if not isinstance(digest, str):
        raise ValueError(f"{metadata_path.name}: отсутствует SHA-256 модели.")
    contents = read_verified_model_bytes(path, digest)
    model = joblib.load(BytesIO(contents))
    if not isinstance(model, Pipeline):
        raise ValueError(f"{path.name}: ожидался Pipeline.")
    vectorizer = model.named_steps.get("tfidf")
    classifier = model.named_steps.get("classifier")
    if (
        not isinstance(vectorizer, TfidfVectorizer)
        or vectorizer.analyzer != "word"
        or not isinstance(classifier, LogisticRegression)
    ):
        raise ValueError(f"{path.name}: ожидались Word TF-IDF и Logistic Regression.")

    check_is_fitted(vectorizer)
    check_is_fitted(classifier)
    if set(model.classes_) != set(CLASS_LABELS.values()):
        raise ValueError(f"{path.name}: ожидались классы 0 и 1.")
    if classifier.n_features_in_ != width or len(vectorizer.vocabulary_) != width:
        raise ValueError(f"{path.name}: число признаков расходится с метаданными.")
    return model, digest
