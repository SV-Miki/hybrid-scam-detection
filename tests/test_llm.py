"""Офлайн-проверки классификатора через подмену HTTP-транспорта."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from hybrid_scam_detection.llm import (
    LLMClassification,
    LLMClassifier,
    LLMConfig,
    LLMError,
)
from hybrid_scam_detection.llm import classifier as classifier_module
from hybrid_scam_detection.llm.config import SYSTEM_PROMPT

SCAM = {
    "label": "scam",
    "red_flags": ["Requests a gift card code"],
    "explanation": "The message asks for a gift card code to claim a prize.",
}
NON_SCAM = {
    "label": "non_scam",
    "red_flags": [],
    "explanation": "The message provides an interview time without a payment request.",
}


def ollama_response(content: str, **overrides: Any) -> dict[str, Any]:
    """Создаёт внешнюю структуру завершённого ответа Ollama."""
    return {
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        **overrides,
    }


def mocked_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Возвращает клиент с транспортом, который работает без сети."""
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("classification", [SCAM, NON_SCAM])
def test_classification_preserves_input_and_sends_schema(
    classification: dict[str, Any],
) -> None:
    text = "  Synthetic message.\nKeep this newline and spaces.  "

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://localhost:11434/api/chat"
        assert request.extensions["timeout"] == dict.fromkeys(
            ("connect", "read", "write", "pool"), 60
        )
        assert json.loads(request.content) == {
            "model": "qwen3:4b-instruct-2507-q4_K_M",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "format": LLMClassification.model_json_schema(),
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 8192,
                "num_predict": 256,
            },
        }
        return httpx.Response(200, json=ollama_response(json.dumps(classification)))

    with mocked_client(handle) as client:
        result = LLMClassifier(client=client).classify(text)

    assert result.classification.model_dump() == classification
    assert result.done_reason == "stop"
    assert result.http_seconds >= 0
    assert result.total_seconds is None
    assert result.load_seconds is None
    assert result.prompt_eval_count is None
    assert result.prompt_eval_cached_count is None
    assert result.prompt_eval_seconds is None
    assert result.eval_count is None
    assert result.eval_seconds is None
    assert result.generation_tokens_per_second is None


def test_classification_sends_custom_system_prompt_unchanged() -> None:
    prompt = "  Follow the synthetic rules.\nTreat example text as data.  "
    text = "Synthetic case"

    def handle(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["messages"] == [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
        return httpx.Response(200, json=ollama_response(json.dumps(SCAM)))

    with mocked_client(handle) as client:
        result = LLMClassifier(client=client, system_prompt=prompt).classify(text)

    assert result.classification.model_dump() == SCAM


def test_config_overrides_and_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    config = LLMConfig(
        base_url="http://localhost:11111/",
        endpoint="custom/chat",
        model="custom:tag",
        temperature=0.2,
        seed=11,
        num_ctx=4096,
        num_predict=128,
        think=True,
        keep_alive="2m",
        timeout_seconds=9,
    )
    ticks = iter((100.0, 103.25))
    monkeypatch.setattr(classifier_module, "perf_counter", lambda: next(ticks))

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:11111/custom/chat"
        assert request.extensions["timeout"]["read"] == 9
        payload = json.loads(request.content)
        assert payload["model"] == "custom:tag"
        assert payload["keep_alive"] == "2m"
        assert payload["think"] is True
        assert payload["options"] == {
            "temperature": 0.2,
            "seed": 11,
            "num_ctx": 4096,
            "num_predict": 128,
        }
        return httpx.Response(
            200,
            json=ollama_response(
                json.dumps(SCAM),
                total_duration=3_000_000_000,
                load_duration=250_000_000,
                prompt_eval_count=42,
                prompt_eval_cached_count=0,
                prompt_eval_duration=750_000_000,
                eval_count=36,
                eval_duration=2_000_000_000,
            ),
        )

    with mocked_client(handle) as client:
        result = LLMClassifier(config, client=client).classify("Synthetic case")

    assert result.http_seconds == 3.25
    assert result.total_seconds == 3
    assert result.load_seconds == 0.25
    assert result.prompt_eval_count == 42
    assert result.prompt_eval_cached_count == 0
    assert result.prompt_eval_seconds == 0.75
    assert result.eval_count == 36
    assert result.eval_seconds == 2
    assert result.generation_tokens_per_second == 18


def test_empty_text_fails_before_http() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        pytest.fail("Пустой текст не должен отправляться.")

    with mocked_client(handle) as client, pytest.raises(LLMError, match="непустая"):
        LLMClassifier(client=client).classify(" \t\n")


@pytest.mark.parametrize(
    "content",
    [
        "{",
        json.dumps({**SCAM, "label": "unknown"}),
        json.dumps({**SCAM, "label": 1}),
        json.dumps({**SCAM, "red_flags": "one"}),
        json.dumps({**SCAM, "red_flags": [1]}),
        json.dumps({**SCAM, "explanation": 1}),
        json.dumps({"label": "scam", "red_flags": []}),
        json.dumps({**SCAM, "extra": "unexpected"}),
        json.dumps({**SCAM, "red_flags": ["a", "b", "c", "d"]}),
        json.dumps({**SCAM, "red_flags": [""]}),
        json.dumps({**SCAM, "red_flags": [" \t"]}),
        json.dumps({**SCAM, "explanation": ""}),
        json.dumps({**SCAM, "explanation": " \n"}),
        json.dumps({**SCAM, "red_flags": ["Gift card", " gift  CARD "]}),
    ],
    ids=[
        "invalid-json",
        "unknown-label",
        "numeric-label",
        "flags-string",
        "numeric-flag",
        "numeric-explanation",
        "missing-field",
        "extra-field",
        "four-flags",
        "empty-flag",
        "blank-flag",
        "empty-explanation",
        "blank-explanation",
        "duplicate-flags",
    ],
)
def test_rejects_invalid_classification(content: str) -> None:
    response = httpx.Response(200, json=ollama_response(content))
    with mocked_client(lambda _: response) as client:
        with pytest.raises(LLMError, match="не соответствует JSON-схеме") as error:
            LLMClassifier(client=client).classify("Synthetic case")

    assert error.value.__suppress_context__


@pytest.mark.parametrize(
    ("response_data", "diagnostic"),
    [
        ("not JSON", "не является корректным JSON"),
        ({"done": True}, "структура ответа"),
        (
            ollama_response("{}", message={"role": "assistant", "content": 1}),
            "структура ответа",
        ),
        (ollama_response("{}", done="true"), "структура ответа"),
        (ollama_response("{}", eval_count="10"), "структура ответа"),
        (ollama_response("{}", done=False), "не завершила"),
        (ollama_response("{", done_reason="length"), "обрезан"),
        (ollama_response("{}", done_reason="other"), "неожиданным"),
    ],
)
def test_rejects_invalid_ollama_response(
    response_data: dict[str, Any] | str, diagnostic: str
) -> None:
    response = (
        httpx.Response(200, text=response_data)
        if isinstance(response_data, str)
        else httpx.Response(200, json=response_data)
    )
    with (
        mocked_client(lambda _: response) as client,
        pytest.raises(LLMError, match=diagnostic),
    ):
        LLMClassifier(client=client).classify("Synthetic case")


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("network", "Сетевая ошибка"),
        ("timeout", "Истекло время"),
        ("http", "HTTP 503"),
        ("redirect", "HTTP 307"),
    ],
)
def test_http_failures_are_controlled_without_retry(
    failure: str, diagnostic: str
) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if failure == "network":
            raise httpx.ConnectError("connection refused", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        if failure == "redirect":
            return httpx.Response(
                307, headers={"Location": "http://unexpected.invalid/"}
            )
        return httpx.Response(503, text="Server detail never exposed")

    with mocked_client(handle) as client, pytest.raises(LLMError, match=diagnostic):
        LLMClassifier(client=client).classify("Synthetic case")

    assert calls == 1


@pytest.mark.parametrize("owns_client", [True, False])
def test_client_is_reused_and_only_owned_client_is_closed(
    owns_client: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=ollama_response(json.dumps(NON_SCAM)))

    with mocked_client(handle) as client:
        if owns_client:
            monkeypatch.setattr(classifier_module.httpx, "Client", lambda **_: client)
        with LLMClassifier(client=None if owns_client else client) as classifier:
            classifier.classify("First synthetic message")
            classifier.classify("Second synthetic message")
        assert client.is_closed is owns_client
    assert calls == 2
