"""Рабочая классификация сообщений в режимах ML, LLM и Hybrid."""

from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Self

import numpy as np
from sklearn.pipeline import Pipeline

from hybrid_scam_detection.hybrid.routing import Route
from hybrid_scam_detection.llm import LLMClassifier, LLMError
from hybrid_scam_detection.ml.artifacts import WORD_MODEL_PATH, load_word_tfidf
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD, POSITIVE_LABEL
from hybrid_scam_detection.schemas import Label, Mode, Prediction

ML_THRESHOLD = 0.45
# Точное расстояние для non_scam_only_5pct из сводки сравнения каскадов.
HYBRID_ROUTE = Route("non_scam_only", budget=0.05, distance=0.2527729183314505)


class Predictor:
    """Переиспользует модель и клиент в течение жизни одного экземпляра."""

    def __init__(
        self,
        model_path: Path = WORD_MODEL_PATH,
        *,
        ml_model: Pipeline | None = None,
        llm_client: LLMClassifier | None = None,
    ) -> None:
        self._model_path = model_path
        self._model = ml_model
        self._llm = llm_client
        self._owns_llm = llm_client is None
        self._lock = Lock()
        self._closed = False

    def close(self) -> None:
        """Закрывает созданный классификатор после завершения запросов."""
        with self._lock:
            self._closed = True
            if self._owns_llm and self._llm is not None:
                self._llm.close()
                self._llm = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def predict(self, text: str, mode: Mode = "ml") -> Prediction:
        """Классифицирует текст и указывает источник итоговой метки."""
        if self._closed:
            raise RuntimeError("Классификатор закрыт.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Для классификации нужна непустая строка.")
        if mode == "llm":
            return self._predict_llm(text, mode)
        if mode not in ("ml", "hybrid"):
            raise ValueError("Неизвестный режим классификации.")

        score = self._predict_score(text)
        threshold = ML_THRESHOLD if mode == "ml" else DECISION_THRESHOLD
        label: Label = "scam" if score >= threshold else "non_scam"
        if mode == "hybrid" and HYBRID_ROUTE.mask(np.array([score]))[0]:
            try:
                return self._predict_llm(text, mode, score)
            except LLMError as error:
                if error.reason == "invalid_input":
                    raise
                return Prediction(
                    mode=mode,
                    label=label,
                    label_source="ml",
                    ml_score=score,
                    fallback_reason=error.reason,
                )
        return Prediction(mode=mode, label=label, label_source="ml", ml_score=score)

    def _predict_score(self, text: str) -> float:
        """Берёт оценку класса Scam из предсказания модели."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Классификатор закрыт.")
            if self._model is None:
                self._model = load_word_tfidf(self._model_path)
            model = self._model

        classes = list(model.classes_)
        if len(classes) != 2 or set(classes) != {0, 1}:
            raise ValueError("Модель должна различать классы 0 и 1.")
        probabilities = np.asarray(model.predict_proba([text]))
        if probabilities.shape != (1, 2):
            raise ValueError("Модель вернула оценки неожиданной размерности.")
        score = float(probabilities[0, classes.index(POSITIVE_LABEL)])
        if not 0 <= score <= 1:
            raise ValueError("Модель вернула недопустимую оценку Scam.")
        return score

    def _predict_llm(
        self, text: str, mode: Mode, ml_score: float | None = None
    ) -> Prediction:
        """Формирует результат из проверенного ответа LLM."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Классификатор закрыт.")
            if self._llm is None:
                self._llm = LLMClassifier()
            llm = self._llm

        result = llm.classify(text).classification
        return Prediction(
            mode=mode,
            label=result.label,
            label_source="llm",
            ml_score=ml_score,
            llm_label=result.label,
            red_flags=result.red_flags,
            explanation=result.explanation,
        )
