"""Синхронная классификация сообщений через локальный API Ollama."""

from threading import Lock
from time import perf_counter
from types import TracebackType
from typing import Literal, Self

import httpx
from pydantic import ValidationError

from hybrid_scam_detection.llm.config import STREAM, SYSTEM_PROMPT, LLMConfig
from hybrid_scam_detection.llm.context import estimate_context_size
from hybrid_scam_detection.llm.schemas import (
    LLMClassification,
    LLMResult,
    OllamaResponse,
)

type LLMFailure = Literal[
    "context_limit", "unavailable", "timeout", "invalid_response", "busy"
]


class LLMError(RuntimeError):
    """Контролируемый отказ классификации без исходных данных в сообщении."""

    def __init__(
        self,
        message: str,
        *,
        reason: LLMFailure | Literal["invalid_input"] = "unavailable",
    ) -> None:
        super().__init__(message)
        self.reason = reason


def _seconds(nanoseconds: int | None) -> float | None:
    """Переводит время Ollama в секунды, сохраняя отсутствующие значения."""
    return nanoseconds / 1_000_000_000 if nanoseconds is not None else None


class LLMClassifier:
    """Классифицирует тексты с переиспользованием HTTP-соединения."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        client: httpx.Client | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        single_flight: bool = False,
    ) -> None:
        self.config = config if config is not None else LLMConfig()
        self._system_prompt = system_prompt
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(trust_env=False)
        self._schema = LLMClassification.model_json_schema()
        self._generation_slot = Lock() if single_flight else None

    def close(self) -> None:
        """Закрывает только собственный HTTP-клиент."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def classify(self, text: str) -> LLMResult:
        """Классифицирует непустой текст или поднимает LLMError."""
        if not isinstance(text, str) or not text.strip():
            raise LLMError(
                "Для классификации нужна непустая строка.", reason="invalid_input"
            )

        config = self.config
        estimated = estimate_context_size(text, self._system_prompt, config.num_predict)
        if estimated > config.num_ctx:
            raise LLMError(
                "Сообщение превышает безопасный размер контекста.",
                reason="context_limit",
            )

        url = f"{config.base_url.rstrip('/')}/{config.endpoint.lstrip('/')}"
        payload = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": text},
            ],
            "stream": STREAM,
            "think": config.think,
            "keep_alive": config.keep_alive,
            "format": self._schema,
            "options": {
                "temperature": config.temperature,
                "seed": config.seed,
                "num_ctx": config.num_ctx,
                "num_predict": config.num_predict,
            },
        }

        slot = self._generation_slot
        if slot is not None and not slot.acquire(blocking=False):
            raise LLMError("Ollama уже обрабатывает запрос.", reason="busy")
        started = perf_counter()
        try:
            response = self._client.post(
                url,
                json=payload,
                timeout=config.timeout_seconds,
                follow_redirects=False,
            )
            http_seconds = perf_counter() - started
            response.raise_for_status()
        except httpx.TimeoutException:
            raise LLMError(
                "Истекло время ожидания ответа Ollama.", reason="timeout"
            ) from None
        except httpx.HTTPStatusError as error:
            raise LLMError(
                f"Ollama вернула HTTP {error.response.status_code}."
            ) from None
        except httpx.RequestError:
            raise LLMError("Сетевая ошибка при обращении к Ollama.") from None
        finally:
            if slot is not None:
                slot.release()

        try:
            envelope = OllamaResponse.model_validate(response.json())
        except ValidationError:
            raise LLMError(
                "Некорректная структура ответа Ollama.", reason="invalid_response"
            ) from None
        except ValueError:
            raise LLMError(
                "Ответ Ollama не является корректным JSON.", reason="invalid_response"
            ) from None

        if not envelope.done:
            raise LLMError(
                "Ollama не завершила генерацию ответа.", reason="invalid_response"
            )
        if envelope.done_reason == "length":
            raise LLMError(
                "Ответ Ollama обрезан по лимиту генерации.", reason="invalid_response"
            )
        if envelope.done_reason != "stop":
            raise LLMError(
                "Ollama завершила генерацию с неожиданным состоянием.",
                reason="invalid_response",
            )

        try:
            classification = LLMClassification.model_validate_json(
                envelope.message.content
            )
        except ValidationError:
            # Сообщение Pydantic может содержать текст ответа или его фрагменты.
            raise LLMError(
                "Классификация Ollama не соответствует JSON-схеме.",
                reason="invalid_response",
            ) from None

        return LLMResult(
            classification=classification,
            http_seconds=http_seconds,
            done_reason=envelope.done_reason,
            total_seconds=_seconds(envelope.total_duration),
            load_seconds=_seconds(envelope.load_duration),
            prompt_eval_count=envelope.prompt_eval_count,
            prompt_eval_cached_count=envelope.prompt_eval_cached_count,
            prompt_eval_seconds=_seconds(envelope.prompt_eval_duration),
            eval_count=envelope.eval_count,
            eval_seconds=_seconds(envelope.eval_duration),
        )
