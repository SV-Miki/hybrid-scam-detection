"""Проверка готовности ML-компонента и доступности PostgreSQL."""

from fastapi import APIRouter, Response, status

from hybrid_scam_detection.api.database import database_ready
from hybrid_scam_detection.api.dependencies import EngineDependency
from hybrid_scam_detection.api.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
def health(response: Response, engine: EngineDependency) -> HealthResponse:
    """Проверяет PostgreSQL при уже загруженной ML-модели."""
    if database_ready(engine):
        return HealthResponse(status="ok", db_ready=True)
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="degraded", db_ready=False)
