"""HTTP-обработчики предсказаний и их истории."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query, status

from hybrid_scam_detection.api.dependencies import (
    RepositoryDependency,
    ServiceDependency,
)
from hybrid_scam_detection.api.schemas import (
    ErrorResponse,
    PredictionPage,
    PredictionRecord,
    PredictRequest,
    PredictResponse,
)
from hybrid_scam_detection.llm import LLMError

router = APIRouter(tags=["Predictions"])

LLM_ERRORS = {
    "invalid_input": (status.HTTP_422_UNPROCESSABLE_CONTENT, "Некорректное сообщение."),
    "context_limit": (
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "Сообщение превышает допустимый контекст LLM.",
    ),
    "invalid_response": (
        status.HTTP_502_BAD_GATEWAY,
        "Ollama вернула некорректный ответ.",
    ),
    "unavailable": (status.HTTP_503_SERVICE_UNAVAILABLE, "Ollama недоступна."),
    "busy": (status.HTTP_503_SERVICE_UNAVAILABLE, "Ollama уже обрабатывает запрос."),
    "timeout": (
        status.HTTP_504_GATEWAY_TIMEOUT,
        "Истекло время ожидания ответа Ollama.",
    ),
}


def _error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    """Формирует описание ошибок для OpenAPI."""
    return {code: {"model": ErrorResponse} for code in codes}


@router.post(
    "/predict",
    responses=_error_responses(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        status.HTTP_502_BAD_GATEWAY,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_504_GATEWAY_TIMEOUT,
    ),
)
def predict(
    body: PredictRequest, service: ServiceDependency, repository: RepositoryDependency
) -> PredictResponse:
    """Классифицирует сообщение и сохраняет успешный результат."""
    if len(body.text) > service.max_text_chars:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"Максимум {service.max_text_chars} символов.",
        )
    try:
        prediction = service.predict(body.text, body.mode)
    except LLMError as error:
        code, detail = LLM_ERRORS[error.reason]
        raise HTTPException(code, detail) from None
    repository.save(prediction)
    return prediction


@router.get(
    "/predictions",
    responses=_error_responses(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        status.HTTP_503_SERVICE_UNAVAILABLE,
    ),
)
def list_predictions(
    repository: RepositoryDependency,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PredictionPage:
    """Возвращает страницу истории от новых записей к старым."""
    return repository.list_page(limit, offset)


@router.get(
    "/predictions/{id}",
    responses=_error_responses(
        status.HTTP_404_NOT_FOUND,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        status.HTTP_503_SERVICE_UNAVAILABLE,
    ),
)
def get_prediction(
    prediction_id: Annotated[UUID, Path(alias="id")], repository: RepositoryDependency
) -> PredictionRecord:
    """Читает одну сохранённую запись."""
    prediction = repository.get(prediction_id)
    if prediction is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Предсказание не найдено.")
    return prediction
