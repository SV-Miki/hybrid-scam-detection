"""Сборка FastAPI и жизненный цикл ресурсов инференса и PostgreSQL."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pickle import UnpicklingError

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import Client
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from hybrid_scam_detection.api.config import APISettings
from hybrid_scam_detection.api.database import (
    create_database_engine,
    is_database_unavailable,
)
from hybrid_scam_detection.api.repository import PredictionRepository
from hybrid_scam_detection.api.routers import health, model_info, predictions
from hybrid_scam_detection.api.schemas import ErrorResponse
from hybrid_scam_detection.api.service import PredictionService
from hybrid_scam_detection.llm import LLMClassifier, LLMConfig
from hybrid_scam_detection.ml.artifacts import load_verified_word_tfidf
from hybrid_scam_detection.predictor import Predictor

logger = logging.getLogger(__name__)


def create_app(settings: APISettings | None = None) -> FastAPI:
    """Создаёт приложение с общими ресурсами инференса и PostgreSQL."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Загружает ML и управляет ресурсами HTTP-клиента и PostgreSQL."""
        config = settings if settings is not None else APISettings()
        try:
            model, digest = load_verified_word_tfidf(
                config.ml_model_path, config.ml_metadata_path
            )
        except (OSError, ValueError, EOFError, ImportError, UnpicklingError):
            raise RuntimeError(
                "Не удалось загрузить или проверить артефакт Word TF-IDF. "
                "Проверьте модель и её метаданные."
            ) from None

        llm_config = replace(LLMConfig(), base_url=str(config.ollama_base_url))
        with (
            Client(trust_env=False) as client,
            Predictor(
                ml_model=model,
                llm_client=LLMClassifier(llm_config, client=client, single_flight=True),
            ) as predictor,
        ):
            application.state.prediction_service = PredictionService(
                predictor, client, llm_config, digest, config.max_text_chars
            )
            engine = create_database_engine(config)
            application.state.database_engine = engine
            application.state.prediction_repository = PredictionRepository(
                sessionmaker(bind=engine)
            )
            try:
                yield
            finally:
                engine.dispose()
                del application.state.prediction_repository
                del application.state.database_engine
                del application.state.prediction_service

    app = FastAPI(
        title="Hybrid Scam Detection",
        version="1.0.0",
        description=(
            "Демонстрация исследовательских моделей обнаружения мошенничества. "
            "Hybrid — экспериментальный режим. ML score — оценка модели."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        """Возвращает ошибку валидации без содержимого запроса."""
        body = ErrorResponse(detail="Проверьте поля и параметры запроса.")
        return JSONResponse(
            body.model_dump(), status_code=status.HTTP_422_UNPROCESSABLE_CONTENT
        )

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request: Request, error: SQLAlchemyError) -> JSONResponse:
        """Возвращает безопасную ошибку без SQL, параметров и DSN."""
        if is_database_unavailable(error):
            return JSONResponse(
                ErrorResponse(detail="База данных недоступна.").model_dump(),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        logger.error("Внутренняя ошибка БД (%s).", type(error).__name__)
        return JSONResponse(
            ErrorResponse(detail="Внутренняя ошибка сервиса.").model_dump(),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    @app.middleware("http")
    async def handle_unexpected_error(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Изолирует непредвиденные ошибки на границе API."""
        try:
            return await call_next(request)
        except Exception as error:
            # Исходное исключение может содержать фрагмент текста или ответа LLM.
            logger.error("Внутренняя ошибка API (%s).", type(error).__name__)
            body = ErrorResponse(detail="Внутренняя ошибка сервиса.")
            return JSONResponse(
                body.model_dump(), status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

    app.include_router(predictions.router, prefix="/api/v1")
    app.include_router(model_info.router, prefix="/api/v1")
    app.include_router(health.router)
    return app


app = create_app()
