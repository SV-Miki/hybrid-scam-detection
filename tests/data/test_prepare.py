import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hybrid_scam_detection.data.preparation.processing import prepare_dataset
from hybrid_scam_detection.data.prepare import main
from hybrid_scam_detection.data.reader import read_dataset

REVISION = "a" * 40
TEXT = '  Synthetic sample, "quoted"\r\nsecond\rthird\nfourth!  '
PROMO = "Promo  example"
REWRITE = " Model example, line one.\nLine two. "


def write_csv(path: Path, rows: list[list[str]]) -> None:
    """Записывает тестовый CSV с исходными переносами строк."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Читает тестовый CSV без преобразования текста."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def file_payloads(directory: Path) -> dict[str, bytes]:
    """Собирает байты файлов тестового каталога."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Создаёт снимок с повторами, конфликтом и разными схемами."""
    root = tmp_path / "raw"
    non_scam = "Non-scam/Employment.csv"
    scam = "Scam/Employment.csv"
    lottery = "Scam/Lottery.csv"
    write_csv(
        root / non_scam,
        [
            ["description", "category", "target"],
            [TEXT, " Employment ", "1"],
            ["Shared sample notice", "employment", "1"],
            ["", "employment", "1"],
        ],
    )
    write_csv(
        root / scam,
        [
            ["category", "description", "rewrite_description", "annotation"],
            ["EMPLOYMENT", PROMO, REWRITE, "synthetic annotation"],
            ["employment", PROMO, "Duplicate paraphrase", ""],
            ["employment", " \t", "No text to pair", ""],
            ["employment", " shared SAMPLE notice ", "Conflicting paraphrase", ""],
            ["unknown synthetic category", "Independent", "", ""],
        ],
    )
    write_csv(
        root / lottery,
        [
            ["description", "rewrite_description", "category"],
            [" PROMO example ", "Cross category paraphrase", "LOTTERY"],
            ["Distinct lottery message", " \t", ""],
        ],
    )

    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": REVISION,
                "files": [lottery, scam, non_scam],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_preparation_uses_source_class_and_preserves_original_bytes(
    manifest: Path,
) -> None:
    dataset = read_dataset(manifest)
    result = prepare_dataset(dataset)
    reordered = prepare_dataset(replace(dataset, files=tuple(reversed(dataset.files))))

    assert result == reordered
    assert [row["text"] for row in result.messages] == [
        TEXT,
        PROMO,
        "Independent",
        "Distinct lottery message",
    ]
    assert [row["target"] for row in result.messages] == [0, 1, 1, 1]
    assert [row["category"] for row in result.messages] == [
        "employment",
        "employment",
        "unknown",
        "missing",
    ]
    assert len({row["message_id"] for row in result.source_mapping}) == 10
    assert all(row["source_record"] >= 1 for row in result.source_mapping)
    assert result.summary["distribution"]["before"]["by_class"] == {
        "Non-scam": 3,
        "Scam": 7,
    }
    assert result.summary["distribution"]["after"]["by_class"] == {
        "Non-scam": 1,
        "Scam": 3,
    }


def test_duplicates_conflicts_and_rewrites_keep_source_links(manifest: Path) -> None:
    result = prepare_dataset(read_dataset(manifest))
    summary = result.summary

    assert summary["source_rows"] == 10
    assert summary["nonempty_originals_before"] == 8
    assert summary["messages_after"] == 4
    assert summary["excluded"] == {
        "empty_rows": 2,
        "duplicate_rows": 2,
        "conflict_groups": 1,
        "conflict_rows": 2,
    }
    assert summary["duplicates"]["exact"]["all"] == {
        "groups": 1,
        "rows": 2,
        "extra_rows": 1,
    }
    assert summary["duplicates"]["normalized"]["all"] == {
        "groups": 2,
        "rows": 5,
        "extra_rows": 3,
    }
    assert summary["duplicates"]["normalized"]["cross_category"]["rows"] == 3
    assert summary["duplicates"]["normalized"]["cross_class"]["rows"] == 2
    assert summary["rewrites"] == {
        "total": 5,
        "linked_to_source": 5,
        "linked_to_canonical": 3,
        "by_original_status": {"kept": 1, "duplicate": 2, "conflict": 1, "empty": 1},
    }

    mapping = {row["text"]: row for row in result.source_mapping}
    duplicates = [row for row in result.source_mapping if row["status"] == "duplicate"]
    retained = next(
        row
        for row in result.source_mapping
        if row["text"] == PROMO and row["status"] == "kept"
    )

    assert {row["source_category"] for row in duplicates} == {"employment", "LOTTERY"}
    assert {row["canonical_message_id"] for row in duplicates} == {
        retained["message_id"]
    }
    assert {row["duplicate_group_id"] for row in duplicates} == {
        retained["duplicate_group_id"]
    }
    assert mapping[" PROMO example "]["category"] == "lottery"
    assert mapping["Shared sample notice"]["canonical_message_id"] is None
    assert (
        mapping["Shared sample notice"]["duplicate_group_id"]
        == mapping[" shared SAMPLE notice "]["duplicate_group_id"]
    )
    assert mapping[" \t"]["status"] == "empty"

    original_by_id = {row["message_id"]: row for row in result.source_mapping}

    assert len({row["rewrite_id"] for row in result.rewrites}) == 5
    assert result.rewrites[0]["text"] == REWRITE
    for rewrite in result.rewrites:
        lineage = original_by_id[rewrite["original_message_id"]]
        assert rewrite["canonical_message_id"] == lineage["canonical_message_id"]


def test_cli_outputs_are_reproducible_and_leave_source_untouched(
    manifest: Path, tmp_path: Path
) -> None:
    original = file_payloads(manifest.parent)
    output, report = tmp_path / "processed", tmp_path / "report"
    args = [
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--report-dir",
        str(report),
    ]

    assert main(args) == 0
    expected = file_payloads(output)
    summary = (report / "summary.json").read_bytes()

    assert main(args) == 0
    assert file_payloads(output) == expected
    assert (report / "summary.json").read_bytes() == summary
    assert file_payloads(manifest.parent) == original

    revision = output / REVISION
    metadata = json.loads((revision / "manifest.json").read_text(encoding="utf-8"))

    assert metadata["revision"] == REVISION
    assert (
        metadata["source_sha256"]["manifest"]
        == hashlib.sha256(original["manifest.json"]).hexdigest()
    )
    assert metadata["source_sha256"]["csv"] == {
        name: hashlib.sha256(blob).hexdigest()
        for name, blob in original.items()
        if name.endswith(".csv")
    }
    assert metadata["table_sha256"] == {
        name: hashlib.sha256((revision / name).read_bytes()).hexdigest()
        for name in ("messages.csv", "rewrites.csv", "source_mapping.csv")
    }
    messages = read_csv(revision / "messages.csv")
    mapping = read_csv(revision / "source_mapping.csv")
    rewrites = read_csv(revision / "rewrites.csv")

    assert list(messages[0]) == ["message_id", "text", "target", "category"]
    assert messages[0]["text"] == TEXT
    assert rewrites[0]["text"] == REWRITE
    assert len(mapping) == 10 and len(rewrites) == 5
    assert messages[0]["message_id"].encode() not in summary
    assert PROMO.encode() not in summary
    assert b"unknown synthetic category" not in summary


def test_cli_rejects_paths_within_input_and_existing_different_output(
    manifest: Path, tmp_path: Path
) -> None:
    source = file_payloads(manifest.parent)
    output, report = tmp_path / "processed", tmp_path / "report"

    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--output-dir",
                str(manifest.parent),
                "--report-dir",
                str(report),
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--output-dir",
                str(output),
                "--report-dir",
                str(manifest.parent),
            ]
        )
        == 1
    )
    assert not output.exists()

    existing = output / REVISION
    existing.mkdir(parents=True)
    data = existing / "messages.csv"
    data.write_bytes(b"existing data")
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--output-dir",
                str(output),
                "--report-dir",
                str(report),
            ]
        )
        == 1
    )
    assert data.read_bytes() == b"existing data"
    assert not report.exists()
    assert file_payloads(manifest.parent) == source


def test_cli_keeps_revisions_separate(manifest: Path, tmp_path: Path) -> None:
    output, report = tmp_path / "processed", tmp_path / "report"
    args = ["--output-dir", str(output), "--report-dir", str(report)]

    assert main(["--manifest", str(manifest), *args]) == 0
    previous = file_payloads(output / REVISION)

    config = json.loads(manifest.read_text(encoding="utf-8"))
    next_revision = "b" * 40
    config["revision"] = next_revision
    second_manifest = manifest.with_name("second.json")
    second_manifest.write_text(json.dumps(config), encoding="utf-8")

    assert main(["--manifest", str(second_manifest), *args]) == 0

    assert file_payloads(output / REVISION) == previous
    earlier = read_csv(output / REVISION / "messages.csv")
    later = read_csv(output / next_revision / "messages.csv")

    assert [row["text"] for row in earlier] == [row["text"] for row in later]
    assert {row["message_id"] for row in earlier}.isdisjoint(
        row["message_id"] for row in later
    )
