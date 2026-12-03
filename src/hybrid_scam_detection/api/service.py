"""Оркестрация рабочего инференса и сведений о моделях."""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from time import perf_counter
from uuid import uuid4

import httpx

from hybrid_scam_detection.api import constants
from hybrid_scam_detection.api.schemas import (
    GenerationInfo,
    HybridInfo,
    LLMInfo,
    MLInfo,
    ModelInfo,
    PredictResponse,
)
from hybrid_scam_detection.llm.config import (
    PROMPT_VERSION,
    STREAM,
    SYSTEM_PROMPT,
    LLMConfig,
)
from hybrid_scam_detection.llm.identity import MODEL_DIGEST, probe_ollama
from hybrid_scam_detection.llm.schemas import LLMClassification
from hybrid_scam_detection.ml.constants import LOGISTIC_WORD_TFIDF
from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD
from hybrid_scam_detection.predictor import HYBRID_ROUTE, ML_THRESHOLD, Predictor
from hybrid_scam_detection.schemas import Mode


def _json_sha256(value: dict[str, object]) -> str:
    """Вычисляет отпечаток JSON в формате финального эксперимента."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(encoded.encode()).hexdigest()


class PredictionService:
    """Переиспользует ресурсы приложения во всех обработчиках."""

    def __init__(
        self,
        predictor: Predictor,
        http_client: httpx.Client,
        llm_config: LLMConfig,
        ml_digest: str,
        max_text_chars: int,
    ) -> None:
        self._predictor = predictor
        self._http = http_client
        self._llm_config = llm_config
        self._ml_digest = ml_digest
        self.max_text_chars = max_text_chars

    def predict(self, text: str, mode: Mode) -> PredictResponse:
        """Измеряет только вызов Predictor и дополняет доменный результат."""
        started = perf_counter()
        prediction = self._predictor.predict(text, mode)
        latency_ms = (perf_counter() - started) * 1000
        return PredictResponse(
            **prediction.model_dump(),
            id=uuid4(),
            created_at=datetime.now(UTC),
            latency_ms=latency_ms,
        )

    def model_info(self) -> ModelInfo:
        """Показывает рабочую конфигурацию и проверенные отпечатки."""
        return ModelInfo(
            ml=MLInfo(
                model_id=LOGISTIC_WORD_TFIDF,
                threshold=ML_THRESHOLD,
                artifact_sha256=self._ml_digest,
                expected_sha256=constants.WORD_TFIDF_SHA256,
                matches_research=self._ml_digest == constants.WORD_TFIDF_SHA256,
            ),
            llm=self._llm_info(),
            hybrid=HybridInfo(
                family=HYBRID_ROUTE.family,
                base_threshold=DECISION_THRESHOLD,
                lower_inclusive=HYBRID_ROUTE.lower,
                upper_exclusive=HYBRID_ROUTE.upper,
                validation_target_budget=HYBRID_ROUTE.budget,
            ),
        )

    def _llm_info(self) -> LLMInfo:
        """Отделяет локальную конфигурацию от сведений, полученных от Ollama."""
        config = self._llm_config
        identity = probe_ollama(
            self._http, config, timeout=constants.OLLAMA_INFO_TIMEOUT_SECONDS
        )
        parameters = {**asdict(config), "stream": STREAM}
        del parameters["base_url"]
        prompt_hash = sha256(SYSTEM_PROMPT.encode()).hexdigest()
        schema_hash = _json_sha256(LLMClassification.model_json_schema())
        local_match = (
            PROMPT_VERSION == constants.RESEARCH_PROMPT_VERSION
            and prompt_hash == constants.PROMPT_SHA256
            and schema_hash == constants.SCHEMA_SHA256
            and _json_sha256(parameters) == constants.LLM_CONFIG_SHA256
        )
        expected = (
            (identity.version, constants.OLLAMA_VERSION),
            (identity.digest, MODEL_DIGEST),
            (identity.template_sha256, constants.TEMPLATE_SHA256),
        )
        matches_research = None
        if (
            not local_match
            or identity.model_present is False
            or any(
                actual is not None and actual != reference
                for actual, reference in expected
            )
        ):
            matches_research = False
        elif all(actual is not None for actual, _ in expected):
            matches_research = True

        return LLMInfo(
            model=config.model,
            prompt_version=PROMPT_VERSION,
            generation=GenerationInfo.model_validate(parameters),
            available=identity.version is not None,
            model_present=identity.model_present,
            ollama_version=identity.version,
            expected_ollama_version=constants.OLLAMA_VERSION,
            model_digest=identity.digest,
            expected_digest=MODEL_DIGEST,
            template_sha256=identity.template_sha256,
            expected_template_sha256=constants.TEMPLATE_SHA256,
            prompt_sha256=prompt_hash,
            schema_sha256=schema_hash,
            matches_research=matches_research,
        )
