"""ORM-схема постоянной истории предсказаний."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, Double, Index, String, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Метаданные схемы PostgreSQL для Alembic."""


class PredictionRow(Base):
    """Фиксирует предсказание и служебные поля истории."""

    __tablename__ = "predictions"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    mode: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)
    label_source: Mapped[str] = mapped_column(String)
    ml_score: Mapped[float | None] = mapped_column(Double)
    llm_label: Mapped[str | None] = mapped_column(String)
    fallback_reason: Mapped[str | None] = mapped_column(String)
    latency_ms: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint("mode IN ('ml', 'llm', 'hybrid')", name="ck_predictions_mode"),
        CheckConstraint("label IN ('scam', 'non_scam')", name="ck_predictions_label"),
        CheckConstraint("label_source IN ('ml', 'llm')", name="ck_predictions_source"),
        CheckConstraint(
            "mode = 'hybrid' OR mode = label_source",
            name="ck_predictions_mode_source",
        ),
        CheckConstraint("ml_score BETWEEN 0 AND 1", name="ck_predictions_score_range"),
        CheckConstraint(
            "(mode = 'llm') = (ml_score IS NULL)", name="ck_predictions_score_mode"
        ),
        CheckConstraint(
            "(label_source = 'ml' AND llm_label IS NULL) OR "
            "(label_source = 'llm' AND llm_label IS NOT NULL AND llm_label = label)",
            name="ck_predictions_llm_label",
        ),
        CheckConstraint(
            "fallback_reason IS NULL OR (mode = 'hybrid' AND label_source = 'ml' "
            "AND fallback_reason IN "
            "('context_limit', 'unavailable', 'timeout', 'invalid_response', 'busy'))",
            name="ck_predictions_fallback",
        ),
        CheckConstraint(
            "latency_ms >= 0 AND latency_ms < CAST('Infinity' AS DOUBLE PRECISION)",
            name="ck_predictions_latency",
        ),
        Index("ix_predictions_created_at_id", created_at.desc(), id.desc()),
    )
