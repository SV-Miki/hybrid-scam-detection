"""Опциональные проверки миграций и истории на отдельном PostgreSQL."""

import json
import os
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sqlalchemy import Engine, delete, func, insert, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from alembic import command
from hybrid_scam_detection.api import constants, main
from hybrid_scam_detection.api.config import APISettings
from hybrid_scam_detection.api.database import create_database_engine, database_ready
from hybrid_scam_detection.api.models import PredictionRow
from hybrid_scam_detection.api.repository import PredictionRepository
from hybrid_scam_detection.api.schemas import PredictionRecord, PredictResponse

CREATED_AT = datetime(2026, 12, 2, tzinfo=UTC)
HISTORY_PATH = "/api/v1/predictions"
PRIVATE_FIELDS = {"text", "red_flags", "explanation"}


def _alembic(engine: Engine, operation: str, revision: str) -> None:
    """Запускает миграцию через соединение тестовой базы."""
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        migrate = command.upgrade if operation == "upgrade" else command.downgrade
        migrate(config, revision)


def _test_database_settings(name: str) -> APISettings:
    """Разрешает только отдельную базу и настройки SCAM_TEST_DB_*."""
    if not re.fullmatch(r"test_[a-z0-9_]{1,50}", name):
        pytest.fail("Имя пустой тестовой базы должно начинаться с test_.")
    if name == os.getenv("SCAM_DB_NAME"):
        pytest.fail("Для миграционных тестов требуется отдельная база.")
    return APISettings(_env_file=None, _env_prefix="SCAM_TEST_", db_name=name)


@pytest.fixture(scope="module")
def postgres_settings() -> APISettings:
    """Читает адрес и учётные данные из тестового окружения."""
    name = os.getenv("SCAM_TEST_DB_NAME")
    if name is None:
        pytest.skip("Для теста требуется отдельная база SCAM_TEST_DB_NAME.")
    return _test_database_settings(name)


@pytest.fixture(scope="module")
def postgres(postgres_settings: APISettings) -> Iterator[Engine]:
    """Применяет цикл миграций только на отдельной пустой тестовой базе."""
    engine = create_database_engine(postgres_settings)
    try:
        with engine.connect() as connection:
            if connection.scalar(text("SELECT current_database()")) != (
                postgres_settings.db_name
            ):
                pytest.fail("Подключение ведёт в другую базу.")
        tables = set(inspect(engine).get_table_names())
        if tables - {"alembic_version"}:
            pytest.fail("Миграционные тесты принимают только пустую базу.")
        if tables:
            with engine.connect() as connection:
                if connection.scalar(text("SELECT count(*) FROM alembic_version")):
                    pytest.fail("Тестовая база содержит активную ревизию Alembic.")

        _alembic(engine, "upgrade", "head")
        assert "predictions" in inspect(engine).get_table_names()
        _alembic(engine, "downgrade", "base")
        assert "predictions" not in inspect(engine).get_table_names()
        _alembic(engine, "upgrade", "head")
        try:
            yield engine
        finally:
            _alembic(engine, "downgrade", "base")
    finally:
        engine.dispose()


@pytest.fixture
def clean_history(postgres: Engine) -> None:
    """Очищает историю в уже проверенной отдельной тестовой базе."""
    with postgres.begin() as connection:
        connection.execute(delete(PredictionRow))


def test_database_settings_reject_main_database_and_ignore_app_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("SCAM_TEST_DB_PORT=1234\n", encoding="utf-8")
    monkeypatch.setenv("SCAM_DB_NAME", "test_primary")
    monkeypatch.setenv("SCAM_DB_PORT", "invalid")
    monkeypatch.setenv("SCAM_MAX_TEXT_CHARS", "invalid")
    monkeypatch.setenv("SCAM_TEST_DB_PORT", "5433")
    for name in ("scam_detection", "test_primary"):
        with pytest.raises(pytest.fail.Exception):
            _test_database_settings(name)
    settings = _test_database_settings("test_history")
    assert settings.db_name == "test_history"
    assert settings.db_port == 5433
    monkeypatch.delenv("SCAM_TEST_DB_PORT")
    assert _test_database_settings("test_history").db_port == 55432


@pytest.mark.integration
def test_postgres_migration_creates_private_history(postgres: Engine) -> None:
    assert database_ready(postgres)
    inspector = inspect(postgres)
    assert set(inspector.get_table_names()) == {"alembic_version", "predictions"}
    columns = {
        column["name"]: column for column in inspector.get_columns("predictions")
    }
    assert set(columns) == {
        "id",
        "mode",
        "label",
        "label_source",
        "ml_score",
        "llm_label",
        "fallback_reason",
        "latency_ms",
        "created_at",
    }
    assert {name for name, column in columns.items() if column["nullable"]} == {
        "ml_score",
        "llm_label",
        "fallback_reason",
    }
    assert str(columns["id"]["type"]) == "UUID"
    assert columns["created_at"]["type"].timezone
    assert str(columns["ml_score"]["type"]) == str(columns["latency_ms"]["type"])
    assert str(columns["latency_ms"]["type"]) == "DOUBLE PRECISION"
    assert inspector.get_pk_constraint("predictions")["constrained_columns"] == ["id"]
    checks = inspector.get_check_constraints("predictions")
    assert len(checks) == 9
    assert "ck_predictions_source" in {check["name"] for check in checks}
    (index,) = inspector.get_indexes("predictions")
    assert index["name"] == "ix_predictions_created_at_id"
    assert index["column_names"] == ["created_at", "id"]
    assert index["column_sorting"] == {"created_at": ("desc",), "id": ("desc",)}


@pytest.mark.integration
@pytest.mark.usefixtures("clean_history")
def test_postgres_repository_commit_rollback_and_pagination(postgres: Engine) -> None:
    repository = PredictionRepository(sessionmaker(bind=postgres))
    assert repository.list_page(20, 0).model_dump() == {
        "items": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
    }
    assert repository.get(UUID(int=1)) is None
    ml = PredictResponse(
        id=UUID(int=9),
        mode="ml",
        label="scam",
        label_source="ml",
        ml_score=0.9,
        latency_ms=0.1,
        created_at=CREATED_AT,
    )
    llm = PredictResponse(
        id=UUID(int=1),
        mode="llm",
        label="non_scam",
        label_source="llm",
        llm_label="non_scam",
        explanation="Только для ответа API.",
        red_flags=["Только для ответа API"],
        latency_ms=10.0,
        created_at=CREATED_AT + timedelta(seconds=1),
    )
    hybrid = PredictResponse(
        id=UUID(int=2),
        mode="hybrid",
        label="non_scam",
        label_source="ml",
        ml_score=0.3,
        fallback_reason="busy",
        latency_ms=0.2,
        created_at=llm.created_at,
    )
    repository.save(ml)
    with pytest.raises(IntegrityError):
        repository.save(ml)
    assert postgres.pool.checkedout() == 0
    assert repository.list_page(20, 0).total == 1
    repository.save(llm)
    repository.save(hybrid)

    page = repository.list_page(2, 1)
    assert (page.total, page.limit, page.offset) == (3, 2, 1)
    assert [record.id for record in page.items] == [llm.id, ml.id]
    assert repository.list_page(1, 0).items[0].id == hybrid.id
    assert not repository.list_page(100, 2**64).items
    for prediction in (ml, llm, hybrid):
        record = repository.get(prediction.id)
        assert record is not None
        assert record.model_dump() == prediction.model_dump(
            exclude={"red_flags", "explanation"}
        )


@pytest.mark.integration
@pytest.mark.usefixtures("clean_history")
def test_api_persists_predictions_and_reads_them_after_recreation(
    postgres: Engine,
    postgres_settings: APISettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = main.create_app(postgres_settings)
    model = Mock(spec=Pipeline, classes_=[0, 1])
    model.predict_proba.return_value = [[0.7, 0.3]]
    monkeypatch.setattr(
        main,
        "load_verified_word_tfidf",
        lambda *_: (model, constants.WORD_TFIDF_SHA256),
    )

    def ollama(request: httpx.Request) -> httpx.Response:
        assert app.state.database_engine.pool.checkedout() == 0
        assert request.url.path == "/api/chat"
        if json.loads(request.content)["messages"][-1]["content"] == "Simulate failure":
            return httpx.Response(503)
        classification = {
            "label": "scam",
            "red_flags": ["Only the prediction response contains this"],
            "explanation": "Synthetic explanation.",
        }
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": json.dumps(classification)},
                "done": True,
                "done_reason": "stop",
            },
        )

    monkeypatch.setattr(
        main,
        "Client",
        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(ollama), **kwargs),
    )
    table = PredictionRow.__table__
    count_rows = select(func.count()).select_from(table)
    with postgres.connect() as connection:
        initial_count = connection.execute(count_rows).scalar_one()

    records = {}
    cases = (
        ("ml", "Synthetic message", ("non_scam", "ml", 0.3, None, None)),
        ("llm", "Synthetic message", ("scam", "llm", None, "scam", None)),
        ("hybrid", "Synthetic message", ("scam", "llm", 0.3, "scam", None)),
        ("hybrid", "Simulate failure", ("non_scam", "ml", 0.3, None, "unavailable")),
    )
    with TestClient(app) as client:
        for mode, message, expected in cases:
            response = client.post(
                "/api/v1/predict", json={"text": message, "mode": mode}
            )
            assert response.status_code == 200
            body = response.json()
            assert body["mode"] == mode
            assert (
                tuple(
                    body[key]
                    for key in (
                        "label",
                        "label_source",
                        "ml_score",
                        "llm_label",
                        "fallback_reason",
                    )
                )
                == expected
            )
            if body["label_source"] == "llm":
                assert body["red_flags"] and body["explanation"]
            data = {
                key: value for key, value in body.items() if key not in PRIVATE_FIELDS
            }
            records[UUID(body["id"])] = data
        assert len(records) == len(cases)
        failure = client.post(
            "/api/v1/predict", json={"text": "Simulate failure", "mode": "llm"}
        )
        assert failure.status_code == 503

    with postgres.connect() as connection:
        assert connection.execute(count_rows).scalar_one() == initial_count + len(
            records
        )
        rows = connection.execute(
            select(table).where(table.c.id.in_(records))
        ).mappings()
        stored = {
            row["id"]: PredictionRecord.model_validate(row).model_dump(mode="json")
            for row in rows
        }
    assert stored == records

    with TestClient(main.create_app(postgres_settings)) as client:
        response = client.get(HISTORY_PATH, params={"limit": 100})
        assert response.status_code == 200
        page = response.json()
        assert page["total"] == initial_count + len(records)
        for prediction_id, expected in records.items():
            detail = client.get(f"{HISTORY_PATH}/{prediction_id}")
            assert detail.status_code == 200
            assert detail.json() == expected
            assert expected in page["items"]
        assert all(PRIVATE_FIELDS.isdisjoint(row) for row in page["items"])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"mode": "invalid"}, "ck_predictions_mode"),
        ({"label": "invalid"}, "ck_predictions_label"),
        ({"mode": "hybrid", "label_source": "invalid"}, "ck_predictions_llm_label"),
        ({"mode": "hybrid", "fallback_reason": "unknown"}, "ck_predictions_fallback"),
        ({"fallback_reason": "busy"}, "ck_predictions_fallback"),
        ({"mode": "llm"}, "ck_predictions_mode_source"),
        ({"ml_score": -0.01}, "ck_predictions_score_range"),
        ({"ml_score": float("nan")}, "ck_predictions_score_range"),
        ({"ml_score": None}, "ck_predictions_score_mode"),
        (
            {"mode": "llm", "label_source": "llm", "ml_score": None},
            "ck_predictions_llm_label",
        ),
        ({"llm_label": "scam"}, "ck_predictions_llm_label"),
        ({"latency_ms": -1}, "ck_predictions_latency"),
        ({"latency_ms": float("inf")}, "ck_predictions_latency"),
    ],
)
def test_postgres_rejects_invalid_history_rows(
    postgres: Engine, values: dict[str, object], constraint: str
) -> None:
    row = {
        "id": UUID(int=100),
        "mode": "ml",
        "label": "non_scam",
        "label_source": "ml",
        "ml_score": 0.1,
        "latency_ms": 0.5,
        "created_at": CREATED_AT,
        **values,
    }
    with pytest.raises(IntegrityError) as error, postgres.begin() as connection:
        connection.execute(insert(PredictionRow), row)
    assert error.value.orig.diag.constraint_name == constraint
