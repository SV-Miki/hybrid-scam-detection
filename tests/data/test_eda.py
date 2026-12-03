import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from hybrid_scam_detection.data.eda import main
from hybrid_scam_detection.data.exploration.analysis import analyze_dataset
from hybrid_scam_detection.data.reader import DatasetReadError, read_dataset
from hybrid_scam_detection.data.text_metrics import text_metrics

REVISION = "a" * 40
SCAM_CSV = "Scam/Employment.csv"
NON_SCAM_CSV = "Non-scam/Lottery.csv"
SYNTHETIC_TEXT = "Synthetic message for testing only"


def write_csv(path: Path, rows: list[list[str]]) -> None:
    """Записывает синтетический CSV с корректным экранированием."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Создаёт две синтетические таблицы разных классов."""
    root = tmp_path / "raw"
    write_csv(
        root / SCAM_CSV,
        [
            ["description", "rewrite_description", "category", "annotation"],
            [SYNTHETIC_TEXT, SYNTHETIC_TEXT, "employment", "{}"],
            [SYNTHETIC_TEXT, "Different text", "employment", "{"],
            ["", "Orphan rewrite", "employment", ""],
            [" \t", "", "employment", ""],
            [],
        ],
    )
    write_csv(
        root / NON_SCAM_CSV,
        [
            ["description", "category"],
            ["SYNTHETIC  MESSAGE for testing only", "lottery"],
            ["NA", "lottery"],
        ],
    )
    write_csv(root / "Scam/Imposter.csv", [["ignored"]])

    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": REVISION,
                "files": [SCAM_CSV, NON_SCAM_CSV],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_reads_classes_and_distinct_schemas(manifest: Path) -> None:
    dataset = read_dataset(manifest)

    assert dataset.dataset_id == "Shouninger/ScamBench"
    assert dataset.revision == REVISION
    scam, non_scam = dataset.files

    assert [scam.target, non_scam.target] == [1, 0]
    assert scam.frame.shape == (5, 4)
    assert non_scam.frame.columns.tolist() == ["description", "category"]
    assert pd.isna(scam.frame["description"].iloc[2])
    assert scam.frame["description"].iloc[3] == " \t"
    assert non_scam.frame["description"].iloc[1] == "NA"


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        (None, "Не удалось прочитать CSV"),
        ("category\nlottery\n", "Некорректный заголовок"),
        ("description,description\na,b\n", "Некорректный заголовок"),
        ("description,category\na,b,c\n", "Неверное число полей"),
        ('description,category\n"unclosed', "Некорректный CSV"),
    ],
)
def test_rejects_unreadable_csv(
    manifest: Path, contents: str | None, error: str
) -> None:
    path = manifest.parent / NON_SCAM_CSV
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents, encoding="utf-8")

    with pytest.raises(DatasetReadError, match=error):
        read_dataset(manifest)


@pytest.mark.parametrize(
    "entries", [["Scam/../external.csv"], [SCAM_CSV, SCAM_CSV], []]
)
def test_rejects_invalid_manifest_paths(manifest: Path, entries: list[str]) -> None:
    config = json.loads(manifest.read_text(encoding="utf-8"))
    config["files"] = entries
    manifest.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(DatasetReadError, match="manifest"):
        read_dataset(manifest)


def test_rejects_malformed_manifest(manifest: Path) -> None:
    manifest.write_text("{", encoding="utf-8")

    with pytest.raises(DatasetReadError, match="manifest JSON"):
        read_dataset(manifest)


def test_aggregates_counts_duplicates_and_rewrites(manifest: Path) -> None:
    dataset = read_dataset(manifest)
    report = analyze_dataset(dataset).report

    assert report["rows"] == 7
    assert report["descriptions"] == {"missing": 2, "whitespace_only": 1, "nonempty": 4}
    assert report["fully_empty_rows"] == 1
    assert report["classes"][0]["share_pct"] == 50
    assert report["categories"][0]["originals"] == {"Non-scam": 0, "Scam": 2}
    assert report["single_class_categories"] == ["employment", "lottery"]
    assert report["files"][0]["annotation_check"] == {
        "expected_structure": 0,
        "other_valid_json": 1,
        "invalid_json": 1,
    }
    assert report["duplicates"]["exact"]["all"] == {
        "groups": 1,
        "rows": 2,
        "extra_rows": 1,
    }
    assert report["duplicates"]["exact"]["cross_class"]["groups"] == 0
    normalized = report["duplicates"]["normalized"]
    conflict = {"groups": 1, "rows": 3, "extra_rows": 2}
    assert normalized["cross_class"] == normalized["cross_category"] == conflict
    assert normalized["within_class"]["Scam"]["rows"] == 2
    assert normalized["within_class"]["Non-scam"]["rows"] == 0

    rewrites = report["rewrites"]
    assert rewrites["available_pairs"] == 2
    assert rewrites["missing"] == rewrites["rows_without_column"] == 2
    assert rewrites["rewrites_without_original"] == 1
    assert rewrites["overlap"]["exact"] == {
        "shared_text_groups": 1,
        "original_rows": 2,
        "rewrite_rows": 1,
        "same_pair_rows": 1,
        "rewrite_rows_matching_other_original": 1,
    }
    assert rewrites["overlap"]["normalized"]["original_rows"] == 3
    assert report["text_by_class"]["Scam"]["numeric"]["words"]["median"] == 5
    assert dataset.files[0].frame["description"].iloc[0] == SYNTHETIC_TEXT


def test_text_characteristics() -> None:
    value = (
        "Hi!\nVisit https://example.invalid, mail a@example.invalid. "
        "+1 (202) 555-0110 $25."
    )
    metrics = text_metrics(value)

    assert metrics["characters"] == len(value)
    assert metrics["words"] == 9
    assert metrics["uppercase_pct"] == pytest.approx(200 / len(value))
    assert metrics["digit_pct"] == pytest.approx(1300 / len(value))
    assert metrics["punctuation_pct"] > 0
    assert all(
        metrics[key]
        for key in ("url", "email", "phone", "money", "currency_symbol", "multiline")
    )
    assert not text_metrics("a@example.com")["url"]
    assert not text_metrics("25 people")["money"]


def test_eda_cli_exports_aggregates_only(manifest: Path, tmp_path: Path) -> None:
    output = tmp_path / "results"

    assert main(["--manifest", str(manifest), "--output-dir", str(output)]) == 0
    assert {path.name for path in output.iterdir() if path.suffix != ".png"} == {
        "report.json"
    }
    assert len(list(output.glob("*.png"))) == 5

    for path in output.iterdir():
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert SYNTHETIC_TEXT not in path.read_text(encoding="utf-8")

    assert (
        main(["--manifest", str(manifest), "--output-dir", str(manifest.parent)]) == 1
    )
    assert not (manifest.parent / "report.json").exists()
