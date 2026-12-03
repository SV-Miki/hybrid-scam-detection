"""Строгая схема классификации и статистика завершённого вызова."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

type NonEmptyString = Annotated[str, StringConstraints(min_length=1)]
type NonNegativeInt = Annotated[int, Field(ge=0)]


class LLMClassification(BaseModel):
    """Структурированный результат классификации сообщения."""

    model_config = ConfigDict(strict=True, extra="forbid")

    label: Literal["scam", "non_scam"]
    red_flags: list[NonEmptyString] = Field(max_length=3)
    explanation: NonEmptyString

    @field_validator("red_flags")
    @classmethod
    def validate_red_flags(cls, flags: list[str]) -> list[str]:
        """Отклоняет пустые и повторяющиеся признаки, сохраняя исходный текст."""
        normalized = [" ".join(flag.split()).casefold() for flag in flags]
        if "" in normalized or len(set(normalized)) != len(flags):
            raise ValueError("Признаки должны быть непустыми и различными.")

        return flags

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, explanation: str) -> str:
        """Проверяет, что объяснение содержит хотя бы один непробельный символ."""
        if not explanation.strip():
            raise ValueError("Объяснение не должно быть пустым.")

        return explanation


class OllamaMessage(BaseModel):
    """Часть внешнего ответа с исходной JSON-строкой."""

    model_config = ConfigDict(strict=True)

    role: Literal["assistant"]
    content: str


class OllamaResponse(BaseModel):
    """Используемые поля внешнего ответа /api/chat."""

    model_config = ConfigDict(strict=True)

    message: OllamaMessage
    done: bool
    done_reason: str
    total_duration: NonNegativeInt | None = None
    load_duration: NonNegativeInt | None = None
    prompt_eval_count: NonNegativeInt | None = None
    prompt_eval_cached_count: NonNegativeInt | None = None
    prompt_eval_duration: NonNegativeInt | None = None
    eval_count: NonNegativeInt | None = None
    eval_duration: NonNegativeInt | None = None


@dataclass(frozen=True)
class LLMResult:
    """Классификация и статистика запроса со временем в секундах."""

    classification: LLMClassification
    http_seconds: float
    done_reason: str
    total_seconds: float | None
    load_seconds: float | None
    prompt_eval_count: int | None
    prompt_eval_cached_count: int | None
    prompt_eval_seconds: float | None
    eval_count: int | None
    eval_seconds: float | None

    @property
    def generation_tokens_per_second(self) -> float | None:
        """Возвращает скорость генерации при наличии замеров Ollama."""
        if self.eval_count is None or not self.eval_seconds:
            return None

        return self.eval_count / self.eval_seconds
