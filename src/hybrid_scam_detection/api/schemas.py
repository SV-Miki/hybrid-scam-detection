"""Входные и выходные контракты HTTP API."""

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from hybrid_scam_detection.hybrid.routing import Family
from hybrid_scam_detection.llm.classifier import LLMFailure
from hybrid_scam_detection.schemas import Label, MLScore, Mode, Prediction


class PredictRequest(BaseModel):
    """Сообщение и режим его классификации."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1, description="Текст без преобразований.")
    mode: Mode = "ml"

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, text: str) -> str:
        """Отклоняет пробельный текст, сохраняя допустимый ввод как есть."""
        if not text.strip():
            raise ValueError("Сообщение должно содержать непробельный символ.")
        text.encode("utf-8")
        return text


class PredictResponse(Prediction):
    """Результат инференса с UUID, временем UTC и задержкой."""

    id: UUID
    created_at: AwareDatetime
    latency_ms: float = Field(ge=0, allow_inf_nan=False)


class PredictionRecord(BaseModel):
    """Публичное представление сохранённой строки истории."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    mode: Mode
    label: Label
    label_source: Literal["ml", "llm"]
    ml_score: MLScore | None
    llm_label: Label | None
    fallback_reason: LLMFailure | None
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    created_at: AwareDatetime


class PredictionPage(BaseModel):
    """Страница истории с общим количеством записей."""

    items: list[PredictionRecord]
    total: int
    limit: int
    offset: int


class ErrorResponse(BaseModel):
    """Безопасное для клиента описание ошибки."""

    detail: str


class HealthResponse(BaseModel):
    """Готовность ML и доступность PostgreSQL."""

    status: Literal["ok", "degraded"]
    ml_ready: Literal[True] = True
    db_ready: bool


class MLInfo(BaseModel):
    """Идентичность проверенной при запуске ML-модели."""

    model_id: str
    feature_type: Literal["word_tfidf"] = "word_tfidf"
    threshold: float
    artifact_sha256: str
    expected_sha256: str
    artifact_verified: Literal[True] = True
    matches_research: bool


class GenerationInfo(BaseModel):
    """Параметры запроса классификации к Ollama."""

    temperature: float
    seed: int
    num_ctx: int
    num_predict: int
    think: bool
    stream: bool
    keep_alive: str
    timeout_seconds: float


class LLMInfo(BaseModel):
    """Настроенная и фактически подтверждённая идентичность LLM."""

    model: str
    prompt_version: str
    generation: GenerationInfo
    available: bool
    model_present: bool | None
    ollama_version: str | None
    expected_ollama_version: str
    model_digest: str | None
    expected_digest: str
    template_sha256: str | None
    expected_template_sha256: str
    prompt_sha256: str
    schema_sha256: str
    matches_research: bool | None


class HybridInfo(BaseModel):
    """Правило маршрутизации и fallback для экспериментального режима."""

    family: Family
    base_threshold: float
    lower_inclusive: float
    upper_exclusive: float
    validation_target_budget: float
    fallback: Literal["ml"] = Field(
        default="ml", description="При контролируемом отказе LLM сохраняется метка ML."
    )


class ModelInfo(BaseModel):
    """Описание моделей и рабочих режимов."""

    ml: MLInfo
    llm: LLMInfo
    hybrid: HybridInfo
