"""Получение ресурсов из состояния FastAPI."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import Engine

from hybrid_scam_detection.api.repository import PredictionRepository
from hybrid_scam_detection.api.service import PredictionService


def get_service(request: Request) -> PredictionService:
    """Возвращает сервис, инициализированный при запуске приложения."""
    return request.app.state.prediction_service


ServiceDependency = Annotated[PredictionService, Depends(get_service)]


def get_repository(request: Request) -> PredictionRepository:
    """Возвращает репозиторий с фабрикой независимых сессий."""
    return request.app.state.prediction_repository


def get_engine(request: Request) -> Engine:
    """Возвращает общий Engine для проверки доступности БД."""
    return request.app.state.database_engine


RepositoryDependency = Annotated[PredictionRepository, Depends(get_repository)]
EngineDependency = Annotated[Engine, Depends(get_engine)]
