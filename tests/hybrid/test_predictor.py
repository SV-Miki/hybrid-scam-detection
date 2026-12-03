"""Офлайн-проверки рабочего классификатора и загрузки артефакта."""

import json
from collections.abc import Iterator
from math import nextafter
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError
from sklearn.pipeline import Pipeline

from hybrid_scam_detection import predictor
from hybrid_scam_detection.llm import LLMClassifier, LLMError
from hybrid_scam_detection.ml import artifacts
from hybrid_scam_detection.schemas import Mode, Prediction

TEXT = "A synthetic message for unit tests."
ANSWER = {
    "label": "scam",
    "red_flags": ["Asks for a gift card code"],
    "explanation": "The sender asks for a gift card code.",
}
LOWER = 0.2472270816685495


def _model(score: float) -> Mock:
    model = Mock(spec=Pipeline)
    # Положительный класс намеренно находится в первом столбце.
    model.classes_ = [1, 0]
    model.predict_proba.return_value = [[score, 1 - score]]
    return model


@pytest.fixture
def llm_client() -> Iterator[tuple[LLMClassifier, Mock]]:
    handler = Mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": json.dumps(ANSWER)},
                "done": True,
                "done_reason": "stop",
            },
        )
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        yield LLMClassifier(client=http), handler


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (0.0, "non_scam"),
        (nextafter(0.45, 0), "non_scam"),
        (0.45, "scam"),
        (1.0, "scam"),
    ],
)
def test_default_mode_is_ml_with_inclusive_threshold(
    score: float, label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_client = Mock(side_effect=AssertionError("Ollama не нужна в ML-only."))
    monkeypatch.setattr(predictor, "LLMClassifier", create_client)
    model = _model(score)

    with predictor.Predictor(ml_model=model) as classifier:
        result = classifier.predict(TEXT)

    assert result.model_dump() == {
        "mode": "ml",
        "label": label,
        "label_source": "ml",
        "ml_score": score,
        "llm_label": None,
        "red_flags": [],
        "explanation": None,
        "fallback_reason": None,
    }
    model.predict_proba.assert_called_once_with([TEXT])
    create_client.assert_not_called()


def test_llm_only_preserves_reply_without_ml(
    llm_client: tuple[LLMClassifier, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    load = Mock(side_effect=AssertionError("ML не нужна в LLM-only."))
    monkeypatch.setattr(predictor, "load_word_tfidf", load)
    llm, handler = llm_client

    with predictor.Predictor(llm_client=llm) as classifier:
        result = classifier.predict(TEXT, "llm")

    assert result.model_dump() == {
        **ANSWER,
        "mode": "llm",
        "label_source": "llm",
        "ml_score": None,
        "llm_label": "scam",
        "fallback_reason": None,
    }
    load.assert_not_called()
    handler.assert_called_once()


@pytest.mark.parametrize(
    ("score", "routed", "label"),
    [
        (nextafter(LOWER, 0), False, "non_scam"),
        (LOWER, True, "scam"),
        (0.45, True, "scam"),
        (nextafter(0.50, 0), True, "scam"),
        (0.50, False, "scam"),
        (nextafter(0.50, 1), False, "scam"),
    ],
)
def test_hybrid_exact_boundaries_and_label_override(
    score: float, routed: bool, label: str, llm_client: tuple[LLMClassifier, Mock]
) -> None:
    llm, handler = llm_client
    with predictor.Predictor(ml_model=_model(score), llm_client=llm) as classifier:
        result = classifier.predict(TEXT, "hybrid")

    assert result.mode == "hybrid"
    assert result.label == label
    assert result.ml_score == score
    assert result.fallback_reason is None
    if routed:
        handler.assert_called_once()
        assert result.label_source == "llm"
        assert result.llm_label == "scam"
        assert result.red_flags == ANSWER["red_flags"]
    else:
        handler.assert_not_called()
        assert result.label_source == "ml"
        assert result.llm_label is None
        assert result.red_flags == []
        assert result.explanation is None


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        (mode, reason)
        for mode in ("hybrid", "llm")
        for reason in ("unavailable", "timeout", "invalid_response", "context_limit")
    ],
)
def test_controlled_llm_errors_and_hybrid_fallback(mode: Mode, reason: str) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if reason == "unavailable":
            raise httpx.ConnectError("offline", request=request)
        if reason == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, json={"invalid": True})

    handler = Mock(side_effect=handle)
    # Только фактический пользовательский промпт превышает контекст.
    options = (
        {"system_prompt": "Example: " + "é" * 4000} if reason == "context_limit" else {}
    )
    score = 0.47
    model = _model(score)
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http,
        predictor.Predictor(
            ml_model=model, llm_client=LLMClassifier(client=http, **options)
        ) as classifier,
    ):
        if mode == "llm":
            with pytest.raises(LLMError) as error:
                classifier.predict(TEXT, mode)
            assert error.value.reason == reason
            model.predict_proba.assert_not_called()
        else:
            assert classifier.predict(TEXT, mode).model_dump() == {
                "mode": "hybrid",
                "label": "non_scam",
                "label_source": "ml",
                "ml_score": score,
                "llm_label": None,
                "red_flags": [],
                "explanation": None,
                "fallback_reason": reason,
            }
    assert handler.call_count == (0 if reason == "context_limit" else 1)


@pytest.mark.parametrize("mode", ["ml", "llm", "hybrid"])
def test_empty_input_rejected_before_inference(mode: Mode) -> None:
    ml, llm = _model(0.35), Mock(spec=LLMClassifier)
    with predictor.Predictor(ml_model=ml, llm_client=llm) as classifier:
        with pytest.raises(ValueError, match="непустая"):
            classifier.predict(" \t\n", mode)
    ml.predict_proba.assert_not_called()
    llm.classify.assert_not_called()


@pytest.mark.parametrize(
    "override",
    [
        {"ml_score": None},
        {"ml_score": "0.3"},
        {"ml_score": float("nan")},
        {"llm_label": "scam"},
        {"red_flags": ["Off-topic"]},
        {"fallback_reason": "timeout"},
        {"mode": "llm"},
        {"label_source": "llm"},
        {"label": "unknown"},
    ],
)
def test_prediction_rejects_inconsistent_fields(override: dict[str, Any]) -> None:
    values = {"mode": "ml", "label": "non_scam", "label_source": "ml", "ml_score": 0.3}
    with pytest.raises(ValidationError):
        Prediction.model_validate({**values, **override})


def test_model_and_owned_client_are_created_once(
    tmp_path: Path,
    llm_client: tuple[LLMClassifier, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(0.35)
    llm, handler = llm_client
    owned = Mock(wraps=llm)
    load = Mock(return_value=model)
    factory = Mock(return_value=owned)
    monkeypatch.setattr(predictor, "load_word_tfidf", load)
    monkeypatch.setattr(predictor, "LLMClassifier", factory)
    model_path = tmp_path / "model.joblib"

    with predictor.Predictor(model_path) as classifier:
        classifier.predict(TEXT)
        factory.assert_not_called()
        classifier.predict(TEXT, "hybrid")
        classifier.predict(TEXT, "llm")
        classifier.predict(TEXT)
    classifier.close()

    load.assert_called_once_with(model_path)
    factory.assert_called_once_with()
    owned.close.assert_called_once_with()
    assert model.predict_proba.call_count == 3
    assert handler.call_count == 2
    with pytest.raises(RuntimeError, match="закрыт"):
        classifier.predict(TEXT)


def test_injected_client_remains_open_after_predictor_close() -> None:
    client = Mock(spec=LLMClassifier)
    with predictor.Predictor(llm_client=client):
        pass
    client.close.assert_not_called()


def test_corrupted_artifact_rejected_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.joblib"
    path.write_bytes(b"invalid bytes")
    path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "model_id": "logistic_word_tfidf",
                "model_sha256": "0" * 64,
                "vectorization": {"total_features": 7},
            }
        )
    )
    deserialize = Mock(side_effect=AssertionError("Контрольная сумма не совпала."))
    monkeypatch.setattr(artifacts.joblib, "load", deserialize)

    with pytest.raises(ValueError, match="SHA-256"):
        predictor.Predictor(path).predict(TEXT)
    deserialize.assert_not_called()
