"""Режимы и результат рабочего классификатора."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hybrid_scam_detection.llm.classifier import LLMFailure
from hybrid_scam_detection.llm.schemas import LLMClassification

type Mode = Literal["ml", "llm", "hybrid"]
type Label = Literal["scam", "non_scam"]
type MLScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Prediction(BaseModel):
    """Хранит итоговую метку и происхождение решения."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    mode: Mode
    label: Label
    label_source: Literal["ml", "llm"]
    ml_score: MLScore | None = None
    llm_label: Label | None = None
    red_flags: list[str] = Field(default_factory=list)
    explanation: str | None = None
    fallback_reason: LLMFailure | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        """Проверяет согласованность режима, источника и полей ответа."""
        if (self.mode == "llm") != (self.ml_score is None):
            raise ValueError("ML score допустим и обязателен только в ML и Hybrid.")
        if self.mode != "hybrid" and self.label_source != self.mode:
            raise ValueError("Источник решения не соответствует режиму.")
        if self.fallback_reason is not None and (
            self.mode != "hybrid" or self.label_source != "ml"
        ):
            raise ValueError("Fallback допустим только для решения ML в Hybrid.")

        if self.label_source == "llm":
            if self.llm_label != self.label or self.explanation is None:
                raise ValueError("Ожидались согласованная метка и объяснение LLM.")
            LLMClassification(
                label=self.label, red_flags=self.red_flags, explanation=self.explanation
            )
        elif (
            self.llm_label is not None or self.red_flags or self.explanation is not None
        ):
            raise ValueError("Решение ML не содержит ответ LLM.")
        return self
