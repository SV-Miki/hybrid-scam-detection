"""Запуск, возобновление и отчётность оценки LLM на Validation и Test."""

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
    connect_read_only,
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
    load_test_evaluation_data,
)
from hybrid_scam_detection.llm.identity import MODEL_DIGEST, probe_ollama
from hybrid_scam_detection.llm.schemas import LLMClassification, LLMResult

ALGORITHM_VERSION = "1"
ARTIFACT_DIR = Path("artifacts/llm_validation/5.5.3")
REPORT_DIR = Path("reports/llm/validation")
PILOT_DIR = Path("artifacts/llm_pilot/5.5.2a")
TEST_ARTIFACT_DIR = Path("artifacts/llm_test")
TEST_REPORT = Path("reports/test/summary.json")


def _server_identity(client: httpx.Client, config: LLMConfig) -> dict[str, str]:
    """Проверяет имя, digest и версию на фактически запущенном сервере."""
    identity = probe_ollama(client, config, timeout=10)
    if identity.version is None:
        raise ValueError("Не удалось подтвердить версию Ollama.")
    if identity.digest != MODEL_DIGEST:
        raise ValueError("Запущенная Ollama не подтверждает закреплённый digest Qwen.")
    if identity.template_sha256 is None:
        raise ValueError("Шаблон чата Ollama недоступен.")
    return {
        "ollama_version": identity.version,
        "ollama_model": config.model,
        "ollama_model_digest": identity.digest,
        "template_sha256": identity.template_sha256,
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
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--prepare-only", action="store_true", help="План и ML-оценка Test без Ollama."
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit должен быть положительным целым числом.")
    if args.prepare_only and (
        args.split != "test" or args.report_only or args.limit is not None
    ):
        parser.error("--prepare-only требует --split test без --report-only и --limit.")

    config = LLMConfig()
    artifact_dir = TEST_ARTIFACT_DIR if args.split == "test" else ARTIFACT_DIR
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_run(artifact_dir / "run.lock"):
            _run(
                config,
                report_only=args.report_only,
                limit=args.limit,
                test=args.split == "test",
                prepare_only=args.prepare_only,
            )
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
    with closing(connect_read_only(db_path)) as db:
        cache = EvaluationCache(db, plan_hash, plan["entries"], read_only=True)
        cache.validate_context_guards()
        records = cache.records

    if len(records) != len(plan["entries"]) or any(
        record["status"] == "pending" for record in records.values()
    ):
        raise ValueError("Журнал LLM неполон.")
    if (
        Counter(row["status"] for row in records.values())
        != previous["coverage_by_status"]
        or sha256_file(db_path) != db_hash
    ):
        raise ValueError("Состояние журнала LLM отличается от зафиксированного.")
    return plan, records, plan_hash, db_hash


def _run(
    config: LLMConfig,
    *,
    report_only: bool,
    limit: int | None = None,
    test: bool = False,
    prepare_only: bool = False,
) -> None:
    """Выполняет план через один HTTP-клиент и формирует агрегаты."""
    artifact_dir = TEST_ARTIFACT_DIR if test else ARTIFACT_DIR
    plan_path = artifact_dir / "plan.json"
    db_path = artifact_dir / "results.sqlite3"
    if report_only and (not plan_path.is_file() or not db_path.is_file()):
        raise ValueError("Для отчёта нужен зафиксированный план и журнал.")
    if test:
        from hybrid_scam_detection.llm.final_evaluation import (
            load_test_scores,
            write_test_report,
        )

        if not prepare_only and not plan_path.is_file():
            raise ValueError(
                "Сначала зафиксируйте план через --split test --prepare-only."
            )
        data, items, snapshot = load_test_evaluation_data()
        score_path = artifact_dir / "ml_scores.json"
        if plan_path.is_file() and not score_path.is_file():
            raise ValueError("Утерян кеш ML-оценок зафиксированного плана Test.")
        scores, protocol, timing = load_test_scores(score_path, data, items, snapshot)
    else:
        data, items, snapshot = load_evaluation_data()

    with httpx.Client(trust_env=False, follow_redirects=False) as client:
        if report_only:
            server = json.loads(plan_path.read_bytes())["server"]
        elif prepare_only:
            server = json.loads((ARTIFACT_DIR / "plan.json").read_bytes())["server"]
        else:
            server = _server_identity(client, config)
        plan = build_plan(items, snapshot, config, server, revision=data.revision)
        if test:
            reference = json.loads((REPORT_DIR / "summary.json").read_bytes())["llm"]
            if (
                server["ollama_model_digest"] != MODEL_DIGEST
                or plan["config_identity"] != reference
            ):
                raise ValueError(
                    "Конфигурация Test отличается от зафиксированной Qwen V1."
                )
            plan["order"] = "Test CSV order, then Test Rewrites CSV order."
            plan["test_protocol"] = protocol
            del plan["manual_review"]
        entries = plan["entries"]
        freeze_plan(plan_path, plan)
        if prepare_only:
            write_test_report(TEST_REPORT, items, scores, plan, timing)
            print(f"План Test: {plan_path}. Агрегаты ML: {TEST_REPORT}.")
            return

        connection = (
            connect_read_only(db_path) if report_only else sqlite3.connect(db_path)
        )
        with closing(connection):
            cache = EvaluationCache(
                connection, sha256_file(plan_path), entries, read_only=report_only
            )
            if not report_only:
                pilot_plan = PILOT_DIR / "plan.json"
                pilot = {}
                rejected = 0
                if not test and pilot_plan.is_file():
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

            if test:
                cache.validate_context_guards()
                write_test_report(
                    TEST_REPORT, items, scores, plan, timing, cache.records
                )
            else:
                from hybrid_scam_detection.llm.evaluation_reports import write_reports

                write_reports(
                    data, items, cache.records, plan, ARTIFACT_DIR, REPORT_DIR
                )


if __name__ == "__main__":
    raise SystemExit(main())
