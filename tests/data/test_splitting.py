import csv
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from hybrid_scam_detection.data.partitioning.constants import SPLITS, THRESHOLD_PERCENT
from hybrid_scam_detection.data.partitioning.grouping import build_grouping
from hybrid_scam_detection.data.partitioning.split_reports import write_split_results
from hybrid_scam_detection.data.partitioning.splitting import (
    SplitError,
    split_dataset,
    validate_split,
)
from hybrid_scam_detection.data.prepare import main as prepare
from hybrid_scam_detection.data.prepared_reader import PreparedDataset
from hybrid_scam_detection.data.split import main as split

REVISION = "a" * 40


def unique_text(prefix: str, index: int) -> str:
    """Создаёт синтетический текст с низким сходством между записями."""
    return sha256(f"{prefix}:{index}".encode()).hexdigest()


def synthetic_dataset(non_scam: int = 60, scam: int = 60) -> PreparedDataset:
    """Создаёт редкие страты, межклассовую группу и парные версии повторов."""
    messages, originals, rewrites = {}, {}, {}

    for target, count in (("0", non_scam), ("1", scam)):
        for i in range(count):
            key = f"{target}_{i:03d}"
            category = "lottery" if i == 0 and target == "1" else "employment"
            text = unique_text(target, i)
            if i == 0:
                text = "abcdefghijklmn" if target == "0" else "abcdefghijklmnopq"

            messages[key] = {
                "message_id": key,
                "text": text,
                "target": target,
                "category": category,
            }
            originals[key] = {
                **messages[key],
                "canonical_message_id": key,
                "status": "kept",
            }

            if target == "1":
                alias = f"alias_{key}"
                originals[alias] = {
                    **originals[key],
                    "message_id": alias,
                    "status": "duplicate",
                    "text": f" {text.upper()} ",
                }
                for actual_id in (key, alias):
                    rewrite = f"rewrite_{actual_id}"
                    rewrites[rewrite] = {
                        "rewrite_id": rewrite,
                        "original_message_id": actual_id,
                        "canonical_message_id": key,
                        "text": unique_text(actual_id, i),
                    }

    return PreparedDataset(
        "Shouninger/ScamBench", REVISION, "b" * 64, messages, originals, rewrites
    )


def contents(path: Path) -> dict[str, bytes]:
    """Собирает байты файлов каталога для сравнения."""
    return {file.name: file.read_bytes() for file in path.iterdir()}


def test_reproducible_split_keeps_groups_classes_and_rare_strata() -> None:
    dataset = synthetic_dataset()
    graph = build_grouping(dataset, THRESHOLD_PERCENT, block_size=7)
    result = split_dataset(dataset, graph)
    shuffled_graph = replace(
        graph, groups=[list(reversed(group)) for group in reversed(graph.groups)]
    )

    assert split_dataset(dataset, shuffled_graph) == result

    assert (
        graph.summary["mixed_target_groups"]
        == graph.summary["mixed_category_groups"]
        == 1
    )
    handled = set()
    group_ids = set()

    for name, fraction in zip(SPLITS, (0.7, 0.15, 0.15), strict=True):
        rows = result.partitions[name]
        ids = {row["message_id"] for row in rows}
        groups = {row["group_id"] for row in rows}
        assert len(ids) == len(rows) and ids.isdisjoint(handled)
        assert groups.isdisjoint(group_ids)
        assert abs(len(rows) / len(dataset.messages) - fraction) <= 0.02
        assert {row["target"] for row in rows} == {"0", "1"}
        handled.update(ids)
        group_ids.update(groups)

    assert handled == dataset.messages.keys()
    rare = next(
        row
        for row in result.summary["class_category"]
        if (row["class"], row["category"]) == ("Scam", "lottery")
    )
    assert rare["independent_groups"] == rare["total_messages"] == 1
    assert sorted(count["messages"] for count in rare["by_split"].values()) == [0, 0, 1]


def test_inheritance_and_rewrite_test_only_use_kept_test_originals() -> None:
    dataset = synthetic_dataset()
    graph = build_grouping(dataset, THRESHOLD_PERCENT)
    result = split_dataset(dataset, graph)
    assignment = {row["record_id"]: row for row in result.assignments}

    for key, entry in assignment.items():
        canonical = assignment[entry["canonical_message_id"]]
        assert (entry["split"], entry["group_id"]) == (
            canonical["split"],
            canonical["group_id"],
        )
        if entry["record_type"] == "rewrite":
            assert (
                entry["original_message_id"]
                == dataset.rewrites[key]["original_message_id"]
            )

    test_ids = {
        row["message_id"] for row in result.partitions["test"] if row["target"] == "1"
    }

    assert test_ids
    assert {row["message_id"] for row in result.test_rewrites} == test_ids
    assert len(result.test_rewrites) == len(test_ids)
    assert all(
        row["rewrite_id"] == f"rewrite_{row['message_id']}"
        for row in result.test_rewrites
    )
    assert any(
        row["split"] == "test"
        and row["source_status"] == "duplicate"
        and row["record_type"] == "rewrite"
        for row in result.assignments
    )

    bad_pair = next(
        row
        for row in result.assignments
        if row["record_type"] == "rewrite" and row["split"] == "train"
    )
    invalid = replace(
        result,
        test_rewrites=[
            *result.test_rewrites,
            {**result.test_rewrites[0], "rewrite_id": bad_pair["record_id"]},
        ],
    )

    with pytest.raises(SplitError, match="invalid_test_rewrite_links"):
        validate_split(dataset, graph, invalid)

    bad_assignments = [
        {**row, "split": "validation"} if row == bad_pair else row
        for row in result.assignments
    ]

    with pytest.raises(SplitError, match="invalid_source_or_rewrite_assignments"):
        validate_split(dataset, graph, replace(result, assignments=bad_assignments))


def test_detects_broken_groups_and_cross_split_text_overlap() -> None:
    dataset = synthetic_dataset()
    graph = build_grouping(dataset, THRESHOLD_PERCENT)
    result = split_dataset(dataset, graph)

    assert result.summary["leakage_checks"]["jaccard_pairs_checked"] > 0
    broken_graph = replace(graph, groups=[[key] for key in dataset.messages])
    with pytest.raises(SplitError, match="cross_group_jaccard_pairs"):
        split_dataset(dataset, broken_graph)

    locations = {
        row["message_id"]: name
        for name, rows in result.partitions.items()
        for row in rows
    }
    left = next(
        doc for doc in graph.documents if locations[doc.canonical_id] == "train"
    )
    right = next(
        doc for doc in graph.documents if locations[doc.canonical_id] == "test"
    )
    documents = tuple(
        replace(doc, text="NA") if doc in (left, right) else doc
        for doc in graph.documents
    )

    with pytest.raises(SplitError, match="exact_text_keys_across_splits"):
        validate_split(dataset, replace(graph, documents=documents), result)


@pytest.mark.parametrize("class_sizes", [(0, 0), (30, 2)])
def test_infeasible_class_support(class_sizes: tuple[int, int]) -> None:
    dataset = synthetic_dataset(*class_sizes)
    graph = build_grouping(dataset, THRESHOLD_PERCENT)

    with pytest.raises(SplitError, match="три независимые группы"):
        split_dataset(dataset, graph)


def test_safe_publication_checks_bytes_before_reusing_outputs(tmp_path: Path) -> None:
    dataset = synthetic_dataset(15, 15)
    result = split_dataset(dataset, build_grouping(dataset, THRESHOLD_PERCENT))
    local, public = tmp_path / "local", tmp_path / "public"
    write_split_results(result, local, public)
    first = contents(local), contents(public)
    write_split_results(result, local, public)
    assert first == (contents(local), contents(public))
    manifest = json.loads(first[0]["manifest.json"])
    assert manifest["random_seed"] == 42
    assert manifest["grouping_parameters"]["threshold"] == 0.70

    for name, checksum in manifest["table_sha256"].items():
        assert sha256(first[0][name]).hexdigest() == checksum

    row_id = next(iter(dataset.messages))
    assert row_id.encode() not in first[1]["summary.json"]
    (public / "summary.json").write_bytes(b"existing summary")
    with pytest.raises(SplitError, match="файлы отличаются"):
        write_split_results(result, tmp_path / "new", public)

    assert not (tmp_path / "new").exists()
    assert (public / "summary.json").read_bytes() == b"existing summary"


def test_cli_recomputes_grouping_and_preserves_prepared_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    raw = Path("data/raw") / REVISION
    sources = []

    for label in ("Non-scam", "Scam"):
        relative = f"{label}/Employment.csv"
        path = raw / relative
        path.parent.mkdir(parents=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["description", "category"])
            writer.writerows((unique_text(label, i), "employment") for i in range(12))
        sources.append(relative)

    initial = raw / "manifest.json"
    initial.write_text(
        json.dumps(
            {
                "revision": REVISION,
                "dataset_id": "Shouninger/ScamBench",
                "files": sources,
            }
        ),
        encoding="utf-8",
    )

    assert prepare(["--manifest", str(initial)]) == 0
    source = Path("data/processed") / REVISION
    baseline = contents(source)
    args = ["--manifest", str(source / "manifest.json")]

    assert split([*args, "--output-dir", "data/processed"]) == 1
    assert split([*args, "--report-dir", "reports/preparation"]) == 1
    assert split(args) == 0
    assert split(args) == 0
    assert contents(source) == baseline
    summary = json.loads(
        (Path("reports/splitting") / "summary.json").read_text(encoding="utf-8")
    )

    assert summary["grouping"]["groups"] == 24
    assert sum(split["messages"] for split in summary["splits"].values()) == 24
