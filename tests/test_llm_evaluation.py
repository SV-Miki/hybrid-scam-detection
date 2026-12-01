"""Офлайн-проверки фиксации плана, транзакций и возобновления."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from hybrid_scam_detection.llm import evaluate, evaluation_reports
from hybrid_scam_detection.llm.classifier import LLMError
from hybrid_scam_detection.llm.config import SYSTEM_PROMPT, LLMConfig
from hybrid_scam_detection.llm.evaluate import execute, main
from hybrid_scam_detection.llm.evaluation_cache import EvaluationCache, exclusive_run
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
        cache.save("a", {"status": "context_guard"})
        with pytest.raises(ValueError, match="перезаписать"):
            cache.save("a", {"status": "failed"})
        with pytest.raises(ValueError, match="другому плану"):
            EvaluationCache(db, "plan2", [row])
        with pytest.raises(ValueError, match="целостность"):
            EvaluationCache(db, "plan1", [{**row, "text_sha256": "other"}])
        with db:
            db.execute("UPDATE outcomes SET payload=?", (json.dumps({}).encode(),))
        with pytest.raises(ValueError, match="целостность"):
            EvaluationCache(db, "plan1", [row])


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
