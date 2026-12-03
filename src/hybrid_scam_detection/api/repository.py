"""Запись и чтение истории через короткоживущие сессии PostgreSQL."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from hybrid_scam_detection.api.models import PredictionRow
from hybrid_scam_detection.api.schemas import (
    PredictionPage,
    PredictionRecord,
    PredictResponse,
)


class PredictionRepository:
    """Открывает отдельную сессию для каждой операции с историей."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def save(self, prediction: PredictResponse) -> None:
        """Сохраняет разрешённые поля и подтверждает транзакцию."""
        row = PredictionRow(
            id=prediction.id,
            mode=prediction.mode,
            label=prediction.label,
            label_source=prediction.label_source,
            ml_score=prediction.ml_score,
            llm_label=prediction.llm_label,
            fallback_reason=prediction.fallback_reason,
            latency_ms=prediction.latency_ms,
            created_at=prediction.created_at,
        )
        # begin закрывает сессию и откатывает транзакцию при ошибке записи.
        with self._sessions.begin() as session:
            session.add(row)

    def list_page(self, limit: int, offset: int) -> PredictionPage:
        """Читает одну страницу в стабильном порядке и считает строки."""
        statement = (
            select(PredictionRow)
            .order_by(PredictionRow.created_at.desc(), PredictionRow.id.desc())
            .limit(limit)
            .offset(offset)
        )
        with self._sessions() as session:
            total = session.execute(
                select(func.count()).select_from(PredictionRow)
            ).scalar_one()
            items = (
                []
                if offset >= total
                else [
                    PredictionRecord.model_validate(row)
                    for row in session.scalars(statement)
                ]
            )
        return PredictionPage(items=items, total=total, limit=limit, offset=offset)

    def get(self, prediction_id: UUID) -> PredictionRecord | None:
        """Получает запись истории по UUID."""
        with self._sessions() as session:
            row = session.get(PredictionRow, prediction_id)
            return PredictionRecord.model_validate(row) if row is not None else None
