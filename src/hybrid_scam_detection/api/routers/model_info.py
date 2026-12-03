"""Сведения о загруженных моделях и маршрутизации."""

from fastapi import APIRouter

from hybrid_scam_detection.api.dependencies import ServiceDependency
from hybrid_scam_detection.api.schemas import ModelInfo

router = APIRouter(tags=["Models"])


@router.get("/model/info")
def model_info(service: ServiceDependency) -> ModelInfo:
    """Проверяет идентичность моделей без генерации."""
    return service.model_info()
