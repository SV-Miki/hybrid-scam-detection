import csv
import json
from pathlib import Path

import numpy as np
import pytest

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.constants import DATASET_ID
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml import evaluation
from hybrid_scam_detection.ml.dataset import TrainingData, read_training_data
from hybrid_scam_detection.ml.evaluate import main
from hybrid_scam_detection.ml.evaluation import (
    category_metrics,
    error_overlap,
    evaluate_saved_model,
)
from hybrid_scam_detection.ml.models import DUMMY_PRIOR, MODEL_IDS
from hybrid_scam_detection.ml.training import train_and_save

SECRET = "synthetic secret alpha alpha"


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """Создаёт снимок, где порядок категорий отличается от сортировки."""
    root = tmp_path / "input"
    root.mkdir()
    for name in ("train", "validation"):
        rows = [
            {
                "message_id": f"sample-only-{name}-{i}",
                "group_id": f"{name}-{i}",
                "text": text,
                "category": category,
                "target": target,
            }
            for i, (text, category, target) in enumerate(
                [
                    (SECRET, "tech support", 0),
                    ("alpha beta alpha", "employment", 1),
                    ("gamma beta gamma", "tech support", 1),
                    ("gamma beta gamma", "lottery", 0),
                ]
            )
        ]
        write_csv(root / f"{name}.csv", PARTITION_COLUMNS, rows)

    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": DATASET_ID,
                "revision": "a" * 40,
                "table_sha256": {
                    path.name: sha256_file(path) for path in root.glob("*.csv")
                },
            }
        )
    )
    return manifest


@pytest.fixture
def dummy_artifacts(snapshot: Path, tmp_path: Path) -> tuple[TrainingData, Path, Path]:
    """Готовит локальные доверенные артефакты на синтетических данных."""
    data = read_training_data(snapshot)
    models, reports = tmp_path / "models", tmp_path / "saved"
    train_and_save(data, DUMMY_PRIOR, models, reports)
    return data, models, reports


def test_partitions_preserve_category_alignment(snapshot: Path) -> None:
    data = read_training_data(snapshot)
    expected = [
        (SECRET, 0, "tech support"),
        ("alpha beta alpha", 1, "employment"),
        ("gamma beta gamma", 1, "tech support"),
        ("gamma beta gamma", 0, "lottery"),
    ]
    for partition in (data.train, data.validation):
        assert (
            list(
                zip(
                    partition.texts,
                    partition.targets,
                    partition.categories,
                    strict=True,
                )
            )
            == expected
        )


@pytest.mark.parametrize(
    "key", ["model_id", "dataset_revision", "split_manifest_sha256", "model_sha256"]
)
def test_rejects_mismatched_metadata_before_loading(
    key: str,
    dummy_artifacts: tuple[TrainingData, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, models, reports = dummy_artifacts
    metadata_path = models / "dummy_prior.metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[key] = "incorrect"
    metadata_path.write_text(json.dumps(metadata))

    def unexpected_load(_: object) -> None:
        pytest.fail("Несовместимая модель не должна десериализоваться.")

    monkeypatch.setattr(evaluation.joblib, "load", unexpected_load)
    expected = "SHA-256 модели" if key == "model_sha256" else key
    with pytest.raises(ValueError, match=expected):
        evaluate_saved_model(DUMMY_PRIOR, data, models, reports)


def test_differences_are_detected_without_rewriting_original(
    dummy_artifacts: tuple[TrainingData, Path, Path],
) -> None:
    data, models, reports = dummy_artifacts
    path = reports / "dummy_prior.json"
    record = json.loads(path.read_text())
    record["metrics"]["f1"] = 0.1
    path.write_text(json.dumps(record))
    original = path.read_bytes()

    result = evaluate_saved_model(DUMMY_PRIOR, data, models, reports)

    assert result.differences == {
        "f1": {"saved": 0.1, "recomputed": pytest.approx(2 / 3)}
    }
    assert path.read_bytes() == original


def test_category_metrics_distinguish_missing_and_zero_values() -> None:
    targets = np.array([0, 1, 1, 0, 0])
    scores = np.array([0.2, 0.8, 0.2, 0.1, 0.8])
    categories = np.array(
        ["employment", "employment", "advance fee loan", "lottery", "tech support"]
    )

    rows = {
        row["category"]: row
        for row in category_metrics("synthetic", targets, categories, scores)
    }
    employment = rows["employment"]
    assert [employment[key] for key in ("tn", "fp", "fn", "tp")] == [1, 0, 0, 1]
    assert employment["f1"] == employment["roc_auc"] == 1

    only_scam = rows["advance fee loan"]
    assert only_scam["recall"] == only_scam["f1"] == 0
    assert only_scam["precision"] is None and only_scam["roc_auc"] is None
    assert rows["lottery"]["f1"] is None and rows["lottery"]["recall"] is None
    assert rows["tech support"]["precision"] == rows["tech support"]["f1"] == 0
    assert rows["tech support"]["recall"] is None
    assert rows["investment"]["count"] == 0 and rows["investment"]["accuracy"] is None


def test_overlap_distinguishes_pairwise_and_all_model_exclusive_errors() -> None:
    pairs, totals = error_overlap(
        {
            "a": np.array([True, True, False, True, False]),
            "b": np.array([True, False, True, False, False]),
            "c": np.array([True, True, False, False, False]),
        }
    )

    assert pairs[0] == {
        "left_model": "a",
        "right_model": "b",
        "shared_errors": 1,
        "left_only": 2,
        "right_only": 1,
        "union": 4,
        "jaccard": 0.25,
    }
    assert totals["all_models_wrong"] == 1
    assert totals["any_model_wrong"] == 4
    assert totals["per_model"]["a"] == {"errors": 3, "exclusive_errors": 1}
    assert totals["per_model"]["c"] == {"errors": 2, "exclusive_errors": 0}


def test_cli_writes_only_aggregate_reports(snapshot: Path, tmp_path: Path) -> None:
    data = read_training_data(snapshot)
    models, reports, output = (
        tmp_path / name for name in ("models", "saved", "comparison")
    )
    for model_id in MODEL_IDS:
        train_and_save(data, model_id, models, reports)

    assert (
        main(
            [
                "--manifest",
                str(snapshot),
                "--model-dir",
                str(models),
                "--report-dir",
                str(reports),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    assert {path.name for path in output.iterdir()} == set(evaluation.PUBLIC_FILES)
    for path in output.iterdir():
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        else:
            content = path.read_text()
            assert SECRET not in content
            assert "sample-only" not in content

    with (output / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["model_id"] for row in rows] == list(MODEL_IDS)
    assert rows[0]["feature_count"] == "0"
    assert rows[-1]["feature_count"] == "14"
    report = json.loads((output / "summary.json").read_text())
    assert report["verification"]["differences"] == {}
