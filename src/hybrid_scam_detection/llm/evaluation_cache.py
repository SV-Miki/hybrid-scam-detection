"""Транзакционный журнал оценок LLM и проверка совместимости пилота."""

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from typing import Any

from hybrid_scam_detection.common.file_io import sha256_file
from hybrid_scam_detection.llm.schemas import LLMClassification

STATS = (
    "http_seconds",
    "total_seconds",
    "load_seconds",
    "prompt_eval_count",
    "prompt_eval_cached_count",
    "prompt_eval_seconds",
    "eval_count",
    "eval_seconds",
)
COUNTS = {"prompt_eval_count", "prompt_eval_cached_count", "eval_count"}
ACTIVE_STATUS = {"pending", "success", "failed", "interrupted", "context_guard"}


def json_bytes(value: Any) -> bytes:
    """Сериализует объект для вычисления стабильного SHA-256."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def success_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Повторно проверяет модель ответа, концевой статус и статистику."""
    if record.get("done_reason") != "stop":
        raise ValueError("Нет подтверждения штатного завершения ответа.")
    classification = LLMClassification.model_validate(record.get("classification"))
    stats = {}
    for key in STATS:
        value = record.get(key)
        types = (int,) if key in COUNTS else (float, int)
        if value is not None and (
            type(value) not in types or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"Недопустимое значение статистики {key}.")
        stats[key] = value
    return {
        "classification": classification.model_dump(),
        "done_reason": "stop",
        **stats,
    }


def _validate_record(value: object) -> dict[str, Any]:
    """Проверяет структуру записи и обязательные поля её статуса."""
    if not isinstance(value, dict):
        raise ValueError("Запись кеша должна быть JSON-объектом.")
    status = value.get("status")
    if not isinstance(status, str) or status not in ACTIVE_STATUS:
        raise ValueError("Неизвестный статус кеша.")
    if status == "success":
        success_payload(value)
        if value.get("source") not in ("new", "pilot"):
            raise ValueError("Неизвестный источник успешного ответа.")
    if status in {"failed", "interrupted", "context_guard"} and not isinstance(
        value.get("reason"), str
    ):
        raise ValueError("В записи кеша отсутствует строковое поле reason.")
    if status in {"pending", "interrupted"} and not isinstance(
        value.get("started_at"), str
    ):
        raise ValueError("В записи кеша отсутствует строковое поле started_at.")
    return value


@contextmanager
def exclusive_run(path: Path) -> Iterator[None]:
    """Удерживает блокировку запуска только на время жизни процесса."""
    with path.open("a") as stream:
        try:
            flock(stream, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError("Оценка уже выполняется в этой директории.") from None
        yield


def connect_read_only(path: Path) -> sqlite3.Connection:
    """Открывает существующий журнал SQLite в режиме чтения."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


class EvaluationCache:
    """Хранит результат или причину отсутствия ответа для каждого входа."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        plan_hash: str,
        entries: list[dict[str, Any]],
        *,
        read_only: bool = False,
    ) -> None:
        self.db = connection
        self.inputs = {row["item_id"]: row for row in entries}
        if len(self.inputs) != len(entries):
            raise ValueError("Дубликат идентификатора плана.")
        if self.db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Повреждён SQLite-журнал оценки.")

        with self.db:
            if not read_only:
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS config (slot INTEGER PRIMARY KEY "
                    "CHECK(slot=1), plan_hash TEXT NOT NULL)"
                )
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS outcomes (item_id TEXT PRIMARY KEY, "
                    "text_sha TEXT NOT NULL, payload BLOB NOT NULL, "
                    "checksum TEXT NOT NULL)"
                )
                self.db.execute(
                    "INSERT OR IGNORE INTO config VALUES (1, ?)", (plan_hash,)
                )
            if self.db.execute("SELECT plan_hash FROM config").fetchall() != [
                (plan_hash,)
            ]:
                raise ValueError("Кеш относится к другому плану оценки.")
        self.records = self._read()

    def validate_context_guards(self) -> None:
        """Сверяет контекстный статус каждой сохранённой записи с планом."""
        for key, record in self.records.items():
            if (record["status"] == "context_guard") != self.inputs[key]["blocked"]:
                raise ValueError(
                    "Статус записи не согласуется с предохранителем плана."
                )

    def _read(self) -> dict[str, dict[str, Any]]:
        """Читает только записи с совпадающим входом и контрольной суммой."""
        records = {}
        for key, text_sha, raw, checksum in self.db.execute("SELECT * FROM outcomes"):
            if (
                key not in self.inputs
                or key in records
                or text_sha != self.inputs[key]["text_sha256"]
                or sha256(raw).hexdigest() != checksum
            ):
                raise ValueError("Нарушена целостность записи кеша.")
            records[key] = _validate_record(json.loads(raw))
        return records

    def save(self, key: str, value: dict[str, Any]) -> None:
        """Фиксирует строку транзакционно, позволяя завершить начатый вызов."""
        _validate_record(value)
        existing = self.records.get(key)
        if existing is not None and (
            existing["status"] != "pending" or value["status"] == "pending"
        ):
            raise ValueError("Попытка перезаписать сохранённый результат.")
        raw = json_bytes(value)
        with self.db:
            self.db.execute(
                "INSERT INTO outcomes VALUES (?, ?, ?, ?) "
                "ON CONFLICT(item_id) DO UPDATE SET "
                "payload=excluded.payload, checksum=excluded.checksum",
                (key, self.inputs[key]["text_sha256"], raw, sha256(raw).hexdigest()),
            )
        self.records[key] = value

    def recover(self) -> None:
        """Отмечает неопределённые запросы после сбоя без повторной отправки."""
        for key, value in list(self.records.items()):
            if value["status"] == "pending":
                self.save(
                    key,
                    {
                        **value,
                        "status": "interrupted",
                        "reason": "Interrupted after recording request intent.",
                    },
                )


def import_pilot(
    directory: Path, entries: list[dict[str, Any]], identity: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], int]:
    """Импортирует только совместимые штатно завершённые ответы пилота."""
    required = [
        directory / name for name in ("plan.json", "run_metadata.json", "results.jsonl")
    ]
    if not all(path.is_file() for path in required):
        return {}, 0

    plan_path, meta_path, results_path = required
    legacy_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stable = {key: value for key, value in identity.items() if key != "template_sha256"}
    stable["plan_sha256"] = sha256_file(plan_path)
    schema = meta["schema"]
    if sha256(json_bytes(schema)).hexdigest() != stable["schema_sha256"]:
        return {}, 0
    # Пилот экранировал Unicode в JSON, актуальный журнал хранит его в UTF-8.
    legacy_schema = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    stable["schema_sha256"] = sha256(legacy_schema).hexdigest()
    fixed = {item["item_id"]: item for item in entries}
    if any(meta.get(key) != value for key, value in stable.items()):
        return {}, 0
    requests = legacy_plan["requests"]
    if len({entry["id"] for entry in requests}) != len(requests):
        raise ValueError("Дубликат входа плана пилота.")
    planned = {entry["id"]: entry for entry in requests}

    accepted = {}
    seen = set()
    rejected = 0
    for line in results_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["id"]
        if key in seen:
            raise ValueError("Дубликат результата пилота.")
        seen.add(key)
        if row.get("status") != "ok":
            continue

        entry = fixed.get(key)
        request = planned.get(key)
        if (
            not entry
            or not request
            or entry["blocked"]
            or any(row.get(k) != v for k, v in stable.items())
            or any(
                row.get(k) != request.get(k) or row.get(k) != entry.get(k)
                for k in ("text_sha256", "subset", "original_id", "target", "category")
            )
            or row.get("index") != request.get("index")
        ):
            rejected += 1
            continue

        try:
            outcome = success_payload(row)
        except (KeyError, ValueError):
            rejected += 1
            continue
        accepted[key] = {"status": "success", "source": "pilot", **outcome}
    return accepted, rejected
