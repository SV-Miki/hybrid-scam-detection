"""Офлайн-проверки HTTP-контракта, ресурсов и параллельного инференса."""

import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import AdminShutdown, DeadlockDetected
from sklearn.pipeline import Pipeline
from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import OperationalError as DatabaseError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from hybrid_scam_detection.api import constants, main
from hybrid_scam_detection.api.config import APISettings
from hybrid_scam_detection.api.dependencies import get_service
from hybrid_scam_detection.api.repository import PredictionRepository
from hybrid_scam_detection.api.schemas import PredictionPage, PredictionRecord
from hybrid_scam_detection.llm.identity import MODEL_DIGEST
from hybrid_scam_detection.predictor import Predictor
from hybrid_scam_detection.schemas import Prediction

PREDICT = "/api/v1/predict"
HISTORY = "/api/v1/predictions"
MODEL_INFO = "/api/v1/model/info"
MESSAGE = "  A synthetic message.\n"
ROUTED = "Synthetic text in the routing interval."
UNROUTED = "Synthetic text at the exclusive upper boundary."
ANSWER = {"label": "scam", "red_flags": [], "explanation": "Synthetic explanation."}


@pytest.fixture(autouse=True)
def isolate_api_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Отделяет настройки офлайн-тестов от окружения запуска."""
    for name in tuple(os.environ):
        if name.upper().startswith("SCAM_"):
            monkeypatch.delenv(name)


def _chat_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": json.dumps(ANSWER)},
            "done": True,
            "done_reason": "stop",
        },
    )


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, Mock]:
    engine = MagicMock(spec=Engine)
    engine.connect.return_value.__enter__.return_value.scalar.return_value = 1
    repository = Mock(spec=PredictionRepository)
    monkeypatch.setattr(main, "create_database_engine", Mock(return_value=engine))
    monkeypatch.setattr(main, "PredictionRepository", Mock(return_value=repository))
    return engine, repository


@pytest.fixture
def resources(
    monkeypatch: pytest.MonkeyPatch,
    database: tuple[MagicMock, Mock],
) -> Iterator[tuple[Mock, Mock, Mock, httpx.Client]]:
    model = Mock(spec=Pipeline, classes_=[1, 0])

    def scores(texts: list[str]) -> list[list[float]]:
        score = {ROUTED: 0.3, UNROUTED: 0.50}.get(texts[0], 0.46)
        return [[score, 1 - score]]

    model.predict_proba.side_effect = scores
    loader = Mock(return_value=(model, constants.WORD_TFIDF_SHA256))
    offline = httpx.ConnectError("internal socket path")
    transport = Mock(side_effect=offline)
    http = httpx.Client(transport=httpx.MockTransport(transport))
    try:
        monkeypatch.setattr(main, "load_verified_word_tfidf", loader)
        monkeypatch.setattr(main, "Client", Mock(return_value=http))
        yield loader, model, transport, http
    finally:
        http.close()


def test_lifespan_reuses_model_and_client_with_ollama_unavailable(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    monkeypatch: pytest.MonkeyPatch,
    database: tuple[MagicMock, Mock],
) -> None:
    loader, model, transport, http = resources
    engine, repository = database
    factory = Mock(wraps=Predictor)
    monkeypatch.setattr(main, "Predictor", factory)
    settings = APISettings(_env_file=None)
    app = main.create_app(settings)

    assert loader.call_count == 0
    with TestClient(app) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "ml_ready": True,
            "db_ready": True,
        }
        first = client.post(PREDICT, json={"text": MESSAGE})
        second = client.post(PREDICT, json={"text": MESSAGE, "mode": "ml"})
        assert first.status_code == second.status_code == 200
        body = first.json()
        prediction = Prediction.model_validate(
            {key: body[key] for key in Prediction.model_fields}
        )
        assert prediction.mode == prediction.label_source == "ml"
        assert prediction.label == "scam"
        assert prediction.ml_score == 0.46
        assert UUID(body["id"]).version == 4
        assert body["id"] != second.json()["id"]
        assert datetime.fromisoformat(body["created_at"]).utcoffset() == timedelta(0)
        assert body["latency_ms"] >= 0
        assert not http.is_closed
        saved = repository.save.call_args_list[0].args[0]
        assert saved.model_dump(mode="json") == body
        engine.dispose.assert_not_called()
        transport.assert_not_called()
    assert http.is_closed
    assert not hasattr(app.state, "prediction_service")
    loader.assert_called_once_with(settings.ml_model_path, settings.ml_metadata_path)
    factory.assert_called_once()
    assert model.predict_proba.call_count == 2
    model.predict_proba.assert_called_with([MESSAGE])
    assert repository.save.call_count == 2
    engine.dispose.assert_called_once_with()


@pytest.mark.parametrize(
    ("mode", "text", "source", "label", "score"),
    [
        ("llm", MESSAGE, "llm", "scam", None),
        ("hybrid", UNROUTED, "ml", "scam", 0.50),
        ("hybrid", ROUTED, "llm", "scam", 0.3),
    ],
)
def test_llm_and_hybrid_success(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
    mode: str,
    text: str,
    source: str,
    label: str,
    score: float | None,
) -> None:
    _, model, transport, _ = resources
    transport.side_effect = lambda _: _chat_response()
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.post(PREDICT, json={"text": text, "mode": mode})
    assert response.status_code == 200
    body = response.json()
    assert (body["label_source"], body["label"], body["ml_score"]) == (
        source,
        label,
        score,
    )
    assert body["fallback_reason"] is None
    saved = database[1].save.call_args.args[0]
    assert saved.model_dump(mode="json") == body
    if mode == "llm":
        model.predict_proba.assert_not_called()
    if source == "llm":
        transport.assert_called_once()
        request = transport.call_args.args[0]
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["messages"][-1] == {
            "role": "user",
            "content": text,
        }
        assert body["llm_label"] == ANSWER["label"]
        assert body["explanation"] == ANSWER["explanation"]
    else:
        transport.assert_not_called()
        assert body["llm_label"] is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": ""},
        {"text": " \t\n"},
        {"text": 12},
        {"text": "x" * 41},
        {"text": MESSAGE, "mode": "private-invalid-mode"},
    ],
)
def test_rejects_invalid_input(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
    body: dict[str, object],
) -> None:
    _, model, transport, _ = resources
    with TestClient(
        main.create_app(APISettings(_env_file=None, max_text_chars=40))
    ) as client:
        response = client.post(PREDICT, json=body)
    assert response.status_code == 422
    assert set(response.json()) == {"detail"}
    assert "private-invalid-mode" not in response.text
    model.predict_proba.assert_not_called()
    transport.assert_not_called()
    database[1].save.assert_not_called()


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("unavailable", 503),
        ("timeout", 504),
        ("invalid_response", 502),
        ("context_limit", 422),
    ],
)
def test_llm_http_errors_and_no_ml_fallback(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
    reason: str,
    code: int,
) -> None:
    _, model, transport, _ = resources
    secret = "private internal data"
    if reason == "timeout":
        transport.side_effect = httpx.ReadTimeout(secret)
    elif reason == "invalid_response":
        transport.side_effect = lambda _: httpx.Response(200, text=secret)
    text = secret + "x" * 8192 if reason == "context_limit" else MESSAGE
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.post(PREDICT, json={"text": text, "mode": "llm"})
    assert response.status_code == code
    assert secret not in response.text and "socket path" not in response.text
    model.predict_proba.assert_not_called()
    assert transport.call_count == (0 if reason == "context_limit" else 1)
    database[1].save.assert_not_called()


def test_hybrid_falls_back_on_network_failure(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
) -> None:
    _, model, transport, _ = resources
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.post(PREDICT, json={"text": ROUTED, "mode": "hybrid"})
    assert response.status_code == 200
    body = response.json()
    assert (body["label"], body["label_source"], body["fallback_reason"]) == (
        "non_scam",
        "ml",
        "unavailable",
    )
    model.predict_proba.assert_called_once()
    transport.assert_called_once()
    assert database[1].save.call_args.args[0].fallback_reason == "unavailable"


def test_single_llm_slot_shared_with_hybrid_and_released_on_exception(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
) -> None:
    _, _, transport, _ = resources
    entered = Event()
    release = Event()

    def blocked(_request: httpx.Request) -> httpx.Response:
        database[1].save.assert_not_called()
        database[0].connect.assert_not_called()
        entered.set()
        if not release.wait(timeout=5):
            pytest.fail("Тест не освободил запрос LLM.")
        raise httpx.ReadTimeout("synthetic first timeout")

    transport.side_effect = blocked
    with (
        TestClient(main.create_app(APISettings(_env_file=None))) as client,
        ThreadPoolExecutor() as pool,
    ):
        first = pool.submit(client.post, PREDICT, json={"text": MESSAGE, "mode": "llm"})
        assert entered.wait(timeout=5)
        try:
            # Все ответы должны прийти, пока первый запрос ещё удерживает слот.
            busy = pool.submit(
                client.post, PREDICT, json={"text": MESSAGE, "mode": "llm"}
            )
            hybrid = pool.submit(
                client.post, PREDICT, json={"text": ROUTED, "mode": "hybrid"}
            )
            unrouted = pool.submit(
                client.post, PREDICT, json={"text": UNROUTED, "mode": "hybrid"}
            )
            ml = pool.submit(client.post, PREDICT, json={"text": MESSAGE})
            assert busy.result(timeout=2).status_code == 503
            assert hybrid.result(timeout=2).json()["fallback_reason"] == "busy"
            assert unrouted.result(timeout=2).json()["fallback_reason"] is None
            assert ml.result(timeout=2).status_code == 200
            assert not first.done()
            transport.assert_called_once()
        finally:
            release.set()
        assert first.result(timeout=2).status_code == 504
        transport.side_effect = lambda _: _chat_response()
        assert (
            client.post(PREDICT, json={"text": ROUTED, "mode": "hybrid"}).status_code
            == 200
        )
        assert transport.call_count == 2


def test_unexpected_error_is_sanitized(
    resources: tuple[Mock, Mock, Mock, httpx.Client], caplog: pytest.LogCaptureFixture
) -> None:
    service = Mock()
    service.max_text_chars = 100
    service.predict.side_effect = RuntimeError("private internal text /secret/path")
    app = main.create_app(APISettings(_env_file=None))
    app.dependency_overrides[get_service] = lambda: service
    with TestClient(app) as client:
        response = client.post(PREDICT, json={"text": MESSAGE})
    assert response.status_code == 500
    assert "RuntimeError" in caplog.text
    assert all(
        "private internal text" not in text and "/secret/path" not in text
        for text in (response.text, caplog.text)
    )


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (DatabaseError(None, None, OSError("private database detail")), 503),
        (DatabaseError(None, None, AdminShutdown("private database detail")), 503),
        (PoolTimeout("private database detail"), 503),
        (DatabaseError(None, None, DeadlockDetected("private database detail")), 500),
        (
            IntegrityError("private SQL", {"password": "private parameter"}, OSError()),
            500,
        ),
    ],
)
def test_save_failure_is_sanitized(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
    failure: Exception,
    code: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, _, transport, _ = resources
    database[1].save.side_effect = failure
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.post(PREDICT, json={"text": MESSAGE})
    assert response.status_code == code
    assert set(response.json()) == {"detail"}
    assert "private" not in response.text
    assert "private" not in caplog.text
    transport.assert_not_called()


def test_health_degrades_when_database_unavailable(
    resources: tuple[Mock, Mock, Mock, httpx.Client], database: tuple[MagicMock, Mock]
) -> None:
    _, model, transport, _ = resources
    connection = database[0].connect.return_value.__enter__.return_value
    connection.scalar.side_effect = DatabaseError(
        "SELECT 1", None, OSError("private database detail")
    )
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "ml_ready": True,
        "db_ready": False,
    }
    assert str(connection.scalar.call_args.args[0]) == "SELECT 1"
    database[0].connect.return_value.__exit__.assert_called_once()
    model.predict_proba.assert_not_called()
    transport.assert_not_called()


def test_history_endpoints(
    resources: tuple[Mock, Mock, Mock, httpx.Client], database: tuple[MagicMock, Mock]
) -> None:
    repository = database[1]
    record = PredictionRecord(
        id=UUID(int=1),
        mode="llm",
        label="scam",
        label_source="llm",
        ml_score=None,
        llm_label="scam",
        fallback_reason=None,
        latency_ms=1.5,
        created_at=datetime(2026, 12, 2, tzinfo=UTC),
    )
    repository.list_page.return_value = PredictionPage(
        items=[record], total=1, limit=20, offset=0
    )
    repository.get.side_effect = [record, None]
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        page = client.get(HISTORY)
        assert page.status_code == 200
        assert page.json() == {
            "items": [record.model_dump(mode="json")],
            "total": 1,
            "limit": 20,
            "offset": 0,
        }
        detail = client.get(f"{HISTORY}/{record.id}")
        assert detail.status_code == 200
        assert detail.json() == page.json()["items"][0]
        assert {"text", "red_flags", "explanation"}.isdisjoint(detail.json())
        assert client.get(f"{HISTORY}/{UUID(int=2)}").status_code == 404
        repository.list_page.return_value = PredictionPage(
            items=[], total=1, limit=100, offset=90
        )
        empty = client.get(HISTORY, params={"limit": 100, "offset": 90})
        assert empty.status_code == 200
        assert empty.json() == {"items": [], "total": 1, "limit": 100, "offset": 90}
    assert repository.list_page.call_args_list[0].args == (20, 0)
    assert repository.list_page.call_args_list[1].args == (100, 90)
    assert repository.get.call_args_list[0].args == (record.id,)


@pytest.mark.parametrize(
    "path",
    [
        f"{HISTORY}?limit=0",
        f"{HISTORY}?limit=101",
        f"{HISTORY}?limit=bad",
        f"{HISTORY}?offset=-1",
        f"{HISTORY}?offset=bad",
        f"{HISTORY}/private-invalid-uuid",
    ],
)
def test_invalid_history_parameters_do_not_query_database(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    database: tuple[MagicMock, Mock],
    path: str,
) -> None:
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.get(path)
    assert response.status_code == 422
    assert "private-invalid-uuid" not in response.text
    database[1].get.assert_not_called()
    database[1].list_page.assert_not_called()


@pytest.mark.parametrize(
    "status", ["matching", "different", "missing", "unconfirmed", "offline"]
)
def test_model_info_distinguishes_expected_and_confirmed_identifiers(
    resources: tuple[Mock, Mock, Mock, httpx.Client],
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    loader, _, transport, _ = resources
    model, _ = loader.return_value
    actual_ml = "a" * 64 if status == "different" else constants.WORD_TFIDF_SHA256
    loader.return_value = model, actual_ml
    name = "qwen3:4b-instruct-2507-q4_K_M"
    template = "synthetic template"
    monkeypatch.setattr(
        constants, "TEMPLATE_SHA256", sha256(template.encode()).hexdigest()
    )
    actual_digest = "b" * 64 if status == "different" else MODEL_DIGEST

    def read(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == 1.0
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        if request.url.path == "/api/tags":
            if status == "unconfirmed":
                return httpx.Response(200, json={"models": "invalid"})
            rows = (
                [] if status == "missing" else [{"name": name, "digest": actual_digest}]
            )
            return httpx.Response(200, json={"models": rows})
        assert request.url.path == "/api/show"
        assert json.loads(request.content) == {"model": name}
        return httpx.Response(200, json={"template": template})

    if status != "offline":
        transport.side_effect = read
    with TestClient(main.create_app(APISettings(_env_file=None))) as client:
        response = client.get(MODEL_INFO)
    assert response.status_code == 200
    body = response.json()
    ml = body["ml"]
    assert ml["artifact_verified"] and ml["threshold"] == 0.45
    assert ml["artifact_sha256"] == actual_ml
    assert ml["expected_sha256"] == constants.WORD_TFIDF_SHA256
    assert ml["matches_research"] is (status != "different")
    llm = body["llm"]
    assert llm["model"] == name and llm["prompt_version"] == "1"
    assert llm["expected_digest"] == MODEL_DIGEST
    assert llm["available"] is (status != "offline")
    assert llm["ollama_version"] == (None if status == "offline" else "0.40.19")
    if status in ("matching", "different"):
        assert llm["model_present"] is True
        assert llm["model_digest"] == actual_digest
        assert llm["matches_research"] is (status == "matching")
    else:
        assert llm["model_digest"] is None
        assert llm["model_present"] is (False if status == "missing" else None)
        assert llm["matches_research"] is (False if status == "missing" else None)
    assert body["hybrid"] == {
        "family": "non_scam_only",
        "base_threshold": 0.50,
        "lower_inclusive": 0.2472270816685495,
        "upper_exclusive": 0.50,
        "validation_target_budget": 0.05,
        "fallback": "ml",
    }


def test_startup_fails_when_model_cannot_be_loaded(tmp_path: Path) -> None:
    settings = APISettings(_env_file=None, ml_model_path=tmp_path / "missing.joblib")
    with pytest.raises(
        RuntimeError, match="загрузить или проверить артефакт Word TF-IDF"
    ):
        with TestClient(main.create_app(settings)):
            pytest.fail("Приложение запустилось без артефакта.")


def test_settings_read_environment_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text(
        "SCAM_ML_METADATA_PATH=trusted.json\nSCAM_MAX_TEXT_CHARS=42\n"
    )
    monkeypatch.setenv("SCAM_MAX_TEXT_CHARS", "84")
    monkeypatch.setenv("SCAM_OLLAMA_BASE_URL", "http://ollama.internal:11434")
    settings = APISettings()
    assert settings.ml_metadata_path == Path("trusted.json")
    assert settings.max_text_chars == 84
    assert settings.ollama_base_url.host == "ollama.internal"
