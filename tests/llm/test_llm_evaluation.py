"""Офлайн-проверки фиксации плана, транзакций и возобновления."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from hybrid_scam_detection.llm import evaluate, evaluation_reports, final_evaluation
from hybrid_scam_detection.llm.classifier import LLMError
from hybrid_scam_detection.llm.config import SYSTEM_PROMPT, LLMConfig
from hybrid_scam_detection.llm.evaluate import execute, main
from hybrid_scam_detection.llm.evaluation_cache import (
    EvaluationCache,
    exclusive_run,
    json_bytes,
)
from hybrid_scam_detection.llm.evaluation_data import EvaluationItem, freeze_plan
from hybrid_scam_detection.llm.schemas import LLMClassification, LLMResult
from hybrid_scam_detection.ml.dataset import Partition, TrainingData


def _result() -> LLMResult:
    return LLMResult(
        classification=LLMClassification(
            label="scam", red_flags=[], explanation="Test."
        ),
        http_seconds=0.1,
        done_reason="stop",
        total_seconds=None,
        load_seconds=None,
        prompt_eval_count=12,
        prompt_eval_cached_count=None,
        prompt_eval_seconds=None,
        eval_count=None,
        eval_seconds=None,
    )


def test_context_guard_counts_actual_system_prompt_in_utf8() -> None:
    item = EvaluationItem(
        "sample", "sample", "original", 1, "example", "Synthetic case"
    )
    config = LLMConfig()
    default = item.plan_entry(config)
    suffix = "\nSynthetic demonstration: " + "é" * 4000
    custom = item.plan_entry(config, system_prompt=SYSTEM_PROMPT + suffix)

    assert default["text_sha256"] == custom["text_sha256"]
    assert custom["context_estimate"] - default["context_estimate"] == len(
        suffix.encode()
    )
    assert not default["blocked"]
    assert custom["blocked"]


def test_plan_and_cache_reject_mismatch_and_duplicates(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    freeze_plan(plan, {"identity": 1})
    freeze_plan(plan, {"identity": 1})
    with pytest.raises(ValueError, match="План"):
        freeze_plan(plan, {"identity": 2})

    row = {"item_id": "a", "text_sha256": "hash", "blocked": False}
    with closing(sqlite3.connect(tmp_path / "results.sqlite3")) as db:
        with pytest.raises(ValueError, match="Дубликат"):
            EvaluationCache(db, "plan1", [row, row])
        cache = EvaluationCache(db, "plan1", [row])
        cache.save("a", {"status": "context_guard", "reason": "synthetic"})
        with pytest.raises(ValueError, match="перезаписать"):
            cache.save("a", {"status": "failed", "reason": "synthetic"})
        with pytest.raises(ValueError, match="другому плану"):
            EvaluationCache(db, "plan2", [row])
        with pytest.raises(ValueError, match="целостность"):
            EvaluationCache(db, "plan1", [{**row, "text_sha256": "other"}])
        with db:
            db.execute("UPDATE outcomes SET payload=?", (json.dumps({}).encode(),))
        with pytest.raises(ValueError, match="целостность"):
            EvaluationCache(db, "plan1", [row])


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([], "JSON-объектом"),
        (None, "JSON-объектом"),
        ({"status": "unknown"}, "Неизвестный статус"),
        ({"status": []}, "Неизвестный статус"),
        ({"status": "failed"}, "reason"),
        ({"status": "pending"}, "started_at"),
        ({"status": "success", "done_reason": "stop"}, "LLMClassification"),
    ],
)
def test_cache_rejects_invalid_payload(value: Any, message: str) -> None:
    row = {"item_id": "a", "text_sha256": "text-hash"}
    with closing(sqlite3.connect(":memory:")) as db:
        cache = EvaluationCache(db, "plan", [row])
        if isinstance(value, dict):
            with pytest.raises(ValueError, match=message):
                cache.save("a", value)
            assert db.execute("SELECT count(*) FROM outcomes").fetchone() == (0,)
        payload = json_bytes(value)
        with db:
            db.execute(
                "INSERT INTO outcomes VALUES (?, ?, ?, ?)",
                ("a", "text-hash", payload, sha256(payload).hexdigest()),
            )
        with pytest.raises(ValueError, match=message):
            EvaluationCache(db, "plan", [row])


def test_resume_after_rollback_and_pending_request(tmp_path: Path) -> None:
    items = [EvaluationItem(k, k, "original", 1, "employment", k) for k in "abcde"]
    entries = [
        {
            "item_id": item.item_id,
            "text_sha256": item.text,
            "blocked": item.item_id == "d",
        }
        for item in items
    ]
    path = tmp_path / "cache.sqlite3"
    calls = []

    def classify(text: str) -> LLMResult:
        calls.append(text)
        return _result()

    with closing(sqlite3.connect(path)) as db:
        cache = EvaluationCache(db, "plan", entries)
        execute(items[:1], cache, classify, {})
        cache.save("b", {"status": "pending", "started_at": "time"})
        db.execute("UPDATE outcomes SET checksum='bad' WHERE item_id='a'")
        # Имитируем завершение процесса до commit.
    with closing(sqlite3.connect(path)) as db:
        cache = EvaluationCache(db, "plan", entries)
        execute(
            items,
            cache,
            classify,
            {
                "e": {
                    "status": "success",
                    "source": "pilot",
                    "done_reason": "stop",
                    "classification": _result().classification.model_dump(),
                }
            },
            limit=1,
        )
        execute(items, cache, classify, {})
        assert calls == ["a", "c"]
        assert [cache.records[k]["status"] for k in "abcde"] == [
            "success",
            "interrupted",
            "success",
            "context_guard",
            "success",
        ]
        assert cache.records["e"]["source"] == "pilot"


@pytest.mark.parametrize("limit", ["0", "-1", "1.5", "abc"])
def test_cli_rejects_invalid_limit(limit: str) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--limit", limit])
    assert error.value.code == 2


def test_cli_limits_attempts_and_writes_reports_only_at_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [EvaluationItem(k, k, "original", 1, "employment", k) for k in "abc"]
    partition = Partition((), (), (), (), (), "")
    data = TrainingData("revision", "manifest", partition, partition)
    calls: list[str] = []
    report_calls = []
    probes = []

    def classify(_self: evaluate.LLMClassifier, text: str) -> LLMResult:
        calls.append(text)
        if text == "a":
            raise LLMError("Синтетический отказ.")
        return _result()

    def server_identity(_client: object, _config: LLMConfig) -> dict[str, str]:
        probes.append(True)
        return {"ollama_version": "synthetic"}

    monkeypatch.setattr(evaluate, "ARTIFACT_DIR", tmp_path / "cache")
    monkeypatch.setattr(evaluate, "PILOT_DIR", tmp_path / "pilot")
    monkeypatch.setattr(evaluate, "load_evaluation_data", lambda: (data, items, {}))
    monkeypatch.setattr(evaluate, "_server_identity", server_identity)
    monkeypatch.setattr(evaluate.LLMClassifier, "classify", classify)
    monkeypatch.setattr(
        evaluation_reports,
        "write_reports",
        lambda *args: report_calls.append(dict(args[2])),
    )

    assert main(["--limit", "2"]) == 0
    assert calls == ["a", "b"]
    assert not report_calls
    assert main(["--report-only"]) == 1
    assert main(["--limit", "2"]) == 0
    assert calls == ["a", "b", "c"]
    assert [r["status"] for r in report_calls[0].values()] == [
        "failed",
        "success",
        "success",
    ]
    assert main(["--report-only"]) == 0
    assert report_calls[0] == report_calls[1]
    assert len(probes) == 2


def test_run_lock_rejects_second_writer(tmp_path: Path) -> None:
    lock = tmp_path / "run.lock"
    with exclusive_run(lock), pytest.raises(ValueError, match="уже выполняется"):
        with exclusive_run(lock):
            pytest.fail("Второй писатель получил блокировку.")


def test_unanswered_items_and_paraphrase_transitions() -> None:
    from hybrid_scam_detection.llm.evaluation_reports import metrics, pair_transitions

    originals = [
        EvaluationItem("a", "a", "original", 1, "employment", ""),
        EvaluationItem("b", "b", "original", 1, "employment", ""),
        EvaluationItem("c", "c", "original", 0, "employment", ""),
        EvaluationItem("d", "d", "original", 0, "employment", ""),
    ]
    rewrites = [
        EvaluationItem("ra", "a", "rewrite", 1, "employment", ""),
        EvaluationItem("rb", "b", "rewrite", 1, "employment", ""),
    ]
    labels = {"a": 1, "c": 0, "d": 1, "ra": 0, "rb": 1}
    result = metrics(originals, labels)
    assert result["recall"] == 1
    assert result["precision"] == 0.5
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["coverage"] == 0.75
    assert result["correct_over_planned"] == 0.5
    assert result["fn"] == 0
    assert metrics(rewrites, labels)["recall"] == 0.5
    assert metrics(rewrites, labels)["f1"] is None
    assert pair_transitions(rewrites, labels) == {
        "1_to_1": 0,
        "1_to_0": 1,
        "0_to_1": 0,
        "0_to_0": 0,
        "incomplete": 1,
    }


def test_pilot_unicode_schema_hash_and_identity(tmp_path: Path) -> None:
    from hashlib import sha256

    from hybrid_scam_detection.common.file_io import sha256_file
    from hybrid_scam_detection.llm.evaluation_cache import import_pilot, json_bytes

    schema = LLMClassification.model_json_schema()
    legacy_bytes = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    identity = {
        "prompt_sha256": "prompt",
        "schema_sha256": sha256(json_bytes(schema)).hexdigest(),
    }
    entry = {
        "item_id": "a",
        "original_id": "a",
        "subset": "original",
        "target": 1,
        "category": "employment",
        "text_sha256": "hash",
        "blocked": False,
    }
    request = {"index": 1, "id": "a", **entry}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"requests": [request]}))
    legacy_identity = {
        "prompt_sha256": "prompt",
        "schema_sha256": sha256(legacy_bytes).hexdigest(),
        "plan_sha256": sha256_file(plan),
    }
    assert identity["schema_sha256"] != legacy_identity["schema_sha256"]
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({**legacy_identity, "schema": schema})
    )
    row = {
        **request,
        **legacy_identity,
        "status": "ok",
        "done_reason": "stop",
        "classification": _result().classification.model_dump(),
    }
    log = tmp_path / "results.jsonl"
    log.write_text(json.dumps(row))
    cached, rejected = import_pilot(tmp_path, [entry], identity)
    assert cached["a"]["source"] == "pilot" and rejected == 0

    log.write_text(json.dumps({**row, "text_sha256": "changed"}))
    assert import_pilot(tmp_path, [entry], identity) == ({}, 1)
    log.write_text(json.dumps(row) + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="Дубликат результата пилота"):
        import_pilot(tmp_path, [entry], identity)


def test_timing_tolerates_missing_ollama_counters() -> None:
    from hybrid_scam_detection.llm.evaluation_reports import _performance

    result = _performance(
        [
            {"status": "success", "elapsed_seconds": 2.0, "eval_count": 5},
            {"status": "failed", "elapsed_seconds": 3.0},
            {"status": "interrupted"},
        ]
    )
    assert result["attempt_elapsed_seconds"]["sum"] == 5.0
    assert result["stats"]["eval_count"]["sum"] == 5
    assert result["stats"]["load_seconds"]["sum"] is None
    assert result["tokens_per_second"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("", None),
        ("tuned_threshold", 0.50),
        ("standard_threshold", 0.45),
        ("original.family", "symmetric"),
        ("original.budget", 0.10),
        ("original.lower", 0.247227),
        ("rewrite.upper", 0.51),
    ],
)
def test_working_configuration_matches_approved_validation_route(
    field: str, value: str | float | None
) -> None:
    route = {
        "family": "non_scam_only",
        "budget": 0.05,
        "lower": 0.24722708166854948,
        "upper": 0.50,
    }
    strategy = {"original": route, "rewrite": route.copy()}
    reference = {
        "tuned_threshold": 0.45,
        "standard_threshold": 0.50,
        "strategies": {"non_scam_only_5pct": strategy},
    }
    if not field:
        final_evaluation._validate_working_configuration(reference)
        return

    subset, separator, key = field.partition(".")
    if separator:
        strategy[subset][key] = value
    else:
        reference[field] = value
    with pytest.raises(ValueError, match=field):
        final_evaluation._validate_working_configuration(reference)


def test_test_cli_prepares_and_replays_without_validation_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    validation = tmp_path / "validation"
    validation.mkdir()
    artifacts = tmp_path / "test-artifacts"
    report = tmp_path / "test-report.json"
    server = {"ollama_model_digest": evaluate.MODEL_DIGEST}
    partition = Partition((), (), (), (), (), "")
    data = TrainingData("revision", "manifest", partition, partition)
    items = [
        EvaluationItem("a", "a", "original", 0, "employment", "in zone"),
        EvaluationItem("b", "b", "original", 1, "employment", "x" * 8192),
        EvaluationItem("c", "b", "rewrite", 1, "employment", "failed rewrite"),
        EvaluationItem("d", "d", "original", 1, "employment", "corrected original"),
    ]
    (validation / "plan.json").write_text(json.dumps({"server": server}))
    config = evaluate.build_plan(
        items, {}, LLMConfig(), server, revision=data.revision
    )["config_identity"]
    (validation / "summary.json").write_text(json.dumps({"llm": config}))
    (validation / "logistic_word_tfidf.json").write_text(
        json.dumps({"metrics": {"roc_auc": 1, "average_precision": 1}})
    )
    baseline = dict.fromkeys(
        ("planned", "precision", "recall", "f1", "accuracy", "tn", "fp", "fn", "tp"), 0
    )
    (validation / "hybrid.json").write_text(
        json.dumps(
            {
                "strategies": {
                    name: {"original": baseline, "rewrite": baseline}
                    for name in ("ml_tuned", "ml_0.50")
                }
            }
        )
    )
    monkeypatch.setattr(final_evaluation, "ML_REPORT_DIR", validation)
    monkeypatch.setattr(
        final_evaluation, "VALIDATION_HYBRID_REPORT", validation / "hybrid.json"
    )

    def load_scores(path: Path, *_: object) -> tuple[np.ndarray, dict, dict]:
        if not path.exists():
            path.touch()
        return np.array([0.48, 0.6, 0.3, 0.48]), {"fixed": True}, {}

    calls = []
    probes = []

    def classify(_self: object, text: str) -> LLMResult:
        calls.append(text)
        if text == "failed rewrite":
            raise LLMError("Синтетический отказ.")
        return _result()

    def probe(*_: object) -> dict:
        probes.append(True)
        return server

    def unexpected(*_: object) -> None:
        pytest.fail("Test не должен импортировать исходы Validation.")

    monkeypatch.setattr(final_evaluation, "load_test_scores", load_scores)
    monkeypatch.setattr(evaluate, "ARTIFACT_DIR", validation)
    monkeypatch.setattr(evaluate, "REPORT_DIR", validation)
    monkeypatch.setattr(evaluate, "TEST_ARTIFACT_DIR", artifacts)
    monkeypatch.setattr(evaluate, "TEST_REPORT", report)
    monkeypatch.setattr(evaluate, "PILOT_DIR", validation)
    monkeypatch.setattr(evaluate, "import_pilot", unexpected)
    monkeypatch.setattr(evaluate, "load_evaluation_data", unexpected)
    monkeypatch.setattr(
        evaluate, "load_test_evaluation_data", lambda: (data, items, {"test": "hash"})
    )
    monkeypatch.setattr(evaluate, "_server_identity", probe)
    monkeypatch.setattr(evaluate.LLMClassifier, "classify", classify)

    args = ["--split", "test"]
    assert main([*args, "--prepare-only"]) == 0
    assert json.loads(report.read_bytes())["llm_status"] == "prepared"
    assert not (artifacts / "results.sqlite3").exists()
    assert not calls and not probes

    assert main([*args, "--limit", "1"]) == 0
    assert json.loads(report.read_bytes())["llm_status"] == "prepared"
    assert main([*args, "--limit", "2"]) == 0
    db_path = artifacts / "results.sqlite3"
    db_before = db_path.read_bytes()
    opened_read_only = []
    connect_read_only = evaluate.connect_read_only

    def check_read_only(path: Path) -> sqlite3.Connection:
        connection = connect_read_only(path)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (value INT)")
        opened_read_only.append(path)
        return connection

    def unexpected_recovery(_cache: EvaluationCache) -> None:
        pytest.fail("Формирование отчёта не должно восстанавливать запросы.")

    monkeypatch.setattr(evaluate, "connect_read_only", check_read_only)
    monkeypatch.setattr(EvaluationCache, "recover", unexpected_recovery)
    assert main([*args, "--report-only"]) == 0
    assert opened_read_only == [db_path]
    assert db_path.read_bytes() == db_before
    assert len(probes) == 2
    assert calls == ["in zone", "failed rewrite", "corrected original"]
    assert not (validation / "results.sqlite3").exists()

    summary = json.loads(report.read_bytes())
    assert summary["test"]["llm"]["original"]["covered"] == 2
    assert summary["test"]["hybrid"]["original"]["fp"] == 1
    assert summary["test"]["hybrid"]["rewrite"]["fn"] == 1
    assert summary["hybrid_routing"]["fallback"] == 1
    assert summary["hybrid_routing"]["changed_labels"] == 2
    assert summary["hybrid_routing"]["fixed_errors"] == 1
    assert summary["hybrid_routing"]["new_errors"] == 1
    assert summary["common_llm_successes"]["ml"]["original"]["correct"] == 1

    # Меняем статусы двух объектов местами, сохраняя число контекстных пропусков.
    with closing(sqlite3.connect(db_path)) as db, db:
        for item_id, status in (("b", "failed"), ("c", "context_guard")):
            payload = json_bytes({"status": status, "reason": "synthetic"})
            db.execute(
                "UPDATE outcomes SET payload = ?, checksum = ? WHERE item_id = ?",
                (payload, sha256(payload).hexdigest(), item_id),
            )
    db_mismatch = db_path.read_bytes()
    assert main([*args, "--report-only"]) == 1
    assert "не согласуется с предохранителем плана" in capsys.readouterr().err
    assert db_path.read_bytes() == db_mismatch
    assert json.loads(report.read_bytes()) == summary


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("", ""),
        ("hash", "Контрольная сумма"),
        ("group", "пересекается"),
        ("category", "Неверная связь"),
        ("duplicate", "повторный идентификатор"),
    ],
)
def test_test_input_verifies_hashes_groups_and_rewrite_pairs(
    tmp_path: Path, issue: str, error: str
) -> None:
    import csv
    from hashlib import sha256

    from hybrid_scam_detection.data.constants import DATASET_ID
    from hybrid_scam_detection.data.schemas import (
        PARTITION_COLUMNS,
        TEST_REWRITE_COLUMNS,
    )
    from hybrid_scam_detection.llm.evaluation_data import load_test_evaluation_data

    rw = ("test", "a" * 64, "Synthetic rewrite", "1", issue or "lottery", "test-group")
    if issue != "category":
        rw = (*rw[:4], "lottery", rw[5])
    rows = {
        "train.csv": [
            PARTITION_COLUMNS,
            ("train", "Train", 1, "lottery", "train-group"),
        ],
        "validation.csv": [
            PARTITION_COLUMNS,
            ("validation", "Validation", 0, "lottery", "validation-group"),
        ],
        "test.csv": [
            PARTITION_COLUMNS,
            (
                "test",
                "Test",
                1,
                "lottery",
                "train-group" if issue == "group" else "test-group",
            ),
        ],
        "test_rewrites.csv": [TEST_REWRITE_COLUMNS, rw],
    }
    if issue == "duplicate":
        rows["test_rewrites.csv"].append(rw)
    hashes = {}
    for name, values in rows.items():
        path = tmp_path / name
        with path.open("w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows(values)
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    if issue == "hash":
        hashes["test_rewrites.csv"] = "0" * 64
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": DATASET_ID,
                "revision": "b" * 40,
                "table_sha256": hashes,
            }
        )
    )

    if issue:
        with pytest.raises(ValueError, match=error):
            load_test_evaluation_data(manifest)
    else:
        _, items, snapshot = load_test_evaluation_data(manifest)
        assert [(x.subset, x.original_id) for x in items] == [
            ("original", "test"),
            ("rewrite", "test"),
        ]
        assert snapshot["rewrites_sha256"] == hashes["test_rewrites.csv"]
