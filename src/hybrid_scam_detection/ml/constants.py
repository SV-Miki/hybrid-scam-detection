"""Общие идентификаторы, пути и параметры ML-компонента."""

from pathlib import Path

# Идентификаторы артефактов и порядок моделей в сравнительной оценке.
DUMMY_PRIOR = "dummy_prior"
LOGISTIC_FORMAT = "logistic_format"
LOGISTIC_WORD_TFIDF = "logistic_word_tfidf"
LOGISTIC_CHAR_TFIDF = "logistic_char_tfidf"
LOGISTIC_WORD_CHAR_TFIDF = "logistic_word_char_tfidf"
CATBOOST_STRUCTURED = "catboost_structured"
TFIDF_MODEL_IDS = (LOGISTIC_WORD_TFIDF, LOGISTIC_CHAR_TFIDF, LOGISTIC_WORD_CHAR_TFIDF)
CATBOOST_EMBEDDINGS = "catboost_embeddings"
CATBOOST_STRUCTURED_EMBEDDINGS = "catboost_structured_embeddings"
EMBEDDING_MODEL_IDS = (CATBOOST_EMBEDDINGS, CATBOOST_STRUCTURED_EMBEDDINGS)
TEXT_MODEL_IDS = (DUMMY_PRIOR, LOGISTIC_FORMAT, *TFIDF_MODEL_IDS, CATBOOST_STRUCTURED)
MODEL_IDS = (*TEXT_MODEL_IDS, *EMBEDDING_MODEL_IDS)

# Пути по умолчанию для запуска из корня проекта.
MODEL_DIR = Path("artifacts/models")
EMBEDDING_CACHE_DIR = Path("artifacts/embeddings")
ENCODER_CACHE = Path("artifacts/huggingface")
ML_REPORT_DIR = Path("reports/ml")
VALIDATION_REPORT_DIR = ML_REPORT_DIR / "validation"
EMBEDDING_REPORT_DIR = Path("reports/embeddings")

# Фиксированная конфигурация энкодера и нарезки окон.
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_LICENSE = "Apache-2.0"
EMBEDDING_DIMENSION = 384
DEVICE = "cpu"
MAX_SEQ_LENGTH = 256
TEXT_TOKEN_BUDGET = 254
CHUNK_OVERLAP = 32
CHUNK_STEP = TEXT_TOKEN_BUDGET - CHUNK_OVERLAP
DEFAULT_BATCH_SIZE = 32
TOKENIZATION_BATCH_SIZE = 64
