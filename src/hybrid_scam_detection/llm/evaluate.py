"""Запускает и возобновляет полную оценку LLM на Validation."""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx

from hybrid_scam_detection.common.file_io import format_json, sha256_file
from hybrid_scam_detection.llm.classifier import LLMClassifier, LLMError
from hybrid_scam_detection.llm.config import (
    PROMPT_VERSION,
    STREAM,
    SYSTEM_PROMPT,
    LLMConfig,
)
from hybrid_scam_detection.llm.evaluation_cache import (
    EvaluationCache,
    exclusive_run,
    import_pilot,
    json_bytes,
    success_payload,
)
from hybrid_scam_detection.llm.evaluation_data import (
    CONTEXT_METHOD,
    REVIEW_RULE,
    EvaluationItem,
    freeze_plan,
    load_evaluation_data,
)
from hybrid_scam_detection.llm.schemas import LLMClassification, LLMResult

ALGORITHM_VERSION = "1"
MODEL_DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
ARTIFACT_DIR = Path("artifacts/llm_validation/5.5.3")
REPORT_DIR = Path("reports/llm/validation")
PILOT_DIR = Path("artifacts/llm_pilot/5.5.2a")


def _server_identity(client: httpx.Client, config: LLMConfig) -> dict[str, str]:
    """Проверяет имя, digest и версию на фактически запущенном сервере."""
    base = config.base_url.rstrip("/")

    def read(path: str) -> dict[str, Any]:
        response = client.get(base + path, timeout=10)
        response.raise_for_status()
        return response.json()

    version = read("/api/version").get("version")
    installed = read("/api/tags")["models"]
    if not isinstance(version, str) or not version:
        raise ValueError("Не удалось подтвердить версию Ollama.")
    if not any(
        row.get("name") == config.model and row.get("digest") == MODEL_DIGEST
        for row in installed
    ):
        raise ValueError("Запущенная Ollama не подтверждает закреплённый digest Qwen.")
    response = client.post(base + "/api/show", json={"model": config.model}, timeout=10)
    response.raise_for_status()
    template = response.json().get("template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Шаблон чата Ollama недоступен.")
    return {
        "ollama_version": version,
        "ollama_model": config.model,
        "ollama_model_digest": MODEL_DIGEST,
        "template_sha256": sha256(template.encode()).hexdigest(),
    }


def execute(
    items: list[EvaluationItem],
    cache: EvaluationCache,
    classify: Callable[[str], LLMResult],
    pilot: dict[str, dict[str, Any]],
    *,
    limit: int | None = None,
    progress: Callable[[str], None] = print,
) -> None:
    """Сохраняет каждый результат, не повторяя завершённые или начатые вызовы."""
    cache.recover()
    for item in items:
        key = item.item_id
        if key in cache.records:
            continue
        if cache.inputs[key]["blocked"]:
            cache.save(
                key,
                {
                    "status": "context_guard",
                    "reason": "Conservative context estimate exceeds num_ctx.",
                },
            )
        elif key in pilot:
            cache.save(key, pilot[key])

    pending = [item for item in items if item.item_id not in cache.records][:limit]
    progress(
        f"План: {len(items)}. Уже зафиксировано: {len(cache.records)}. "
        f"Новых запросов: {len(pending)}."
    )
    for index, item in enumerate(pending, 1):
        key = item.item_id
        submitted = datetime.now(UTC).isoformat()
        cache.save(key, {"status": "pending", "started_at": submitted})
        start = perf_counter()
        try:
            result = classify(item.text)
        except LLMError as error:
            outcome = {"status": "failed", "reason": str(error)}
        else:
            fields = asdict(result)
            fields["classification"] = result.classification.model_dump()
            outcome = {"status": "success", "source": "new", **success_payload(fields)}
        cache.save(
            key,
            {
                **outcome,
                "elapsed_seconds": perf_counter() - start,
                "started_at": submitted,
                "finished_at": datetime.now(UTC).isoformat(),
            },
        )
        if index == 1 or index % 25 == 0 or index == len(pending):
            progress(f"Новых вызовов за этот запуск: {index}/{len(pending)}.")


def main(argv: list[str] | None = None) -> int:
    """Фиксирует план до запроса и повторно проверяет его при возобновлении."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-only", action="store_true", help="Без вызовов Ollama."
    )
    parser.add_argument(
        "--limit", type=int, help="Максимальное число новых попыток за запуск."
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit должен быть положительным целым числом.")

    config = LLMConfig()
    try:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        with exclusive_run(ARTIFACT_DIR / "run.lock"):
            _run(config, report_only=args.report_only, limit=args.limit)
    except (
        httpx.HTTPError,
        LLMError,
        OSError,
        ValueError,
        KeyError,
        sqlite3.Error,
    ) as error:
        print(f"Оценка остановлена: {error}", file=sys.stderr)
        return 1
    return 0


def build_plan(
    items: list[EvaluationItem],
    snapshot: dict[str, Any],
    config: LLMConfig,
    server: dict[str, str],
    *,
    revision: str,
) -> dict[str, Any]:
    """Формирует план из проверенных входов и идентичности сервера."""
    config_identity = {
        **server,
        "revision": revision,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "schema_sha256": sha256(
            json_bytes(LLMClassification.model_json_schema())
        ).hexdigest(),
        "config": {**asdict(config), "stream": STREAM},
    }
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "server": server,
        "config_identity": config_identity,
        "snapshot": snapshot,
        "context_method": CONTEXT_METHOD,
        "manual_review": REVIEW_RULE,
        "order": "Validation CSV order, then Validation Rewrites CSV order.",
        "entries": [item.plan_entry(config) for item in items],
    }


def read_completed_validation(
    items: list[EvaluationItem], snapshot: dict[str, Any], previous: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str, str]:
    """Сверяет конфигурацию, план и все записи журнала без записи в SQLite."""
    config = LLMConfig()
    raw = (ARTIFACT_DIR / "plan.json").read_bytes()
    plan_hash = sha256(raw).hexdigest()
    plan = json.loads(raw)
    server = plan["server"]
    if (
        server["ollama_model"] != config.model
        or server["ollama_model_digest"] != MODEL_DIGEST
        or plan["config_identity"] != previous["llm"]
        or snapshot != previous["provenance"]
        or len(items) != previous["planned"]
        or format_json(
            build_plan(items, snapshot, config, server, revision=snapshot["revision"])
        ).encode()
        != raw
    ):
        raise ValueError("План или конфигурация не совпадают с оценкой LLM.")

    db_path = ARTIFACT_DIR / "results.sqlite3"
    db_hash = sha256_file(db_path)
    with closing(
        sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        records = EvaluationCache(
            db, plan_hash, plan["entries"], read_only=True
        ).records

    entries = plan["entries"]
    if len(records) != len(entries) or any(
        (record := records[entry["item_id"]])["status"] == "pending"
        or (record["status"] == "context_guard") != entry["blocked"]
        for entry in entries
    ):
        raise ValueError("Журнал LLM неполон или не согласуется с предохранителем.")
    if (
        Counter(row["status"] for row in records.values())
        != previous["coverage_by_status"]
        or sha256_file(db_path) != db_hash
    ):
        raise ValueError("Состояние журнала LLM отличается от зафиксированного.")
    return plan, records, plan_hash, db_hash


def _run(config: LLMConfig, *, report_only: bool, limit: int | None = None) -> None:
    """Выполняет план через один HTTP-клиент и формирует агрегаты."""
    data, items, snapshot = load_evaluation_data()
    plan_path = ARTIFACT_DIR / "plan.json"
    db_path = ARTIFACT_DIR / "results.sqlite3"
    if report_only and (not plan_path.is_file() or not db_path.is_file()):
        raise ValueError("Для отчёта нужен зафиксированный план и журнал.")

    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        server = (
            json.loads(plan_path.read_bytes())["server"]
            if report_only
            else _server_identity(client, config)
        )
        plan = build_plan(items, snapshot, config, server, revision=data.revision)
        entries = plan["entries"]
        freeze_plan(plan_path, plan)

        with closing(sqlite3.connect(db_path)) as connection:
            cache = EvaluationCache(connection, sha256_file(plan_path), entries)
            if not report_only:
                pilot_plan = PILOT_DIR / "plan.json"
                pilot = {}
                rejected = 0
                if pilot_plan.is_file():
                    previous = json.loads(pilot_plan.read_bytes())
                    hashes = (
                        "split_manifest_sha256",
                        "validation_sha256",
                        "rewrites_sha256",
                    )
                    if all(previous.get(key) == snapshot[key] for key in hashes):
                        pilot, rejected = import_pilot(
                            PILOT_DIR, entries, plan["config_identity"]
                        )
                print(
                    f"Ответов пилота: {len(pilot)}; отклонено строк: {rejected}.",
                    flush=True,
                )
                with LLMClassifier(config, client=client) as classifier:
                    execute(
                        items,
                        cache,
                        classifier.classify,
                        pilot,
                        limit=limit,
                        progress=lambda message: print(message, flush=True),
                    )
            if len(cache.records) != len(entries) or any(
                r["status"] == "pending" for r in cache.records.values()
            ):
                if limit is not None and not report_only:
                    remaining = len(entries) - len(cache.records)
                    print(
                        f"Порция завершена. Осталось объектов: {remaining}.", flush=True
                    )
                    return
                raise ValueError("Для итогового отчёта завершите обработку плана.")

            from hybrid_scam_detection.llm.evaluation_reports import write_reports

            write_reports(data, items, cache.records, plan, ARTIFACT_DIR, REPORT_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
