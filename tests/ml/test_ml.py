import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pytest

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.reader import DatasetReadError
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml.dataset import read_training_data
from hybrid_scam_detection.ml.metrics import evaluate_binary
from hybrid_scam_detection.ml.train import main

ORIGINAL_TEXT = '  Synthetic "quoted" text\r\nsecond\rthird\nfourth  '


def make_partition(root: Path, name: str, texts: list[str], targets: list[int]) -> None:
    """Создаёт синтетические записи с отдельными служебными полями."""
    rows = (
        {
            "message_id": f"{name}-{index}",
            "text": text,
            "target": target,
            "category": "employment",
            "group_id": f"{name}-group-{index}",
        }
        for index, (text, target) in enumerate(zip(texts, targets, strict=True))
    )
    write_csv(root / f"{name}.csv", PARTITION_COLUMNS, rows)


def update_checksum(manifest: Path, filename: str) -> None:
    """Обновляет хеш, чтобы проверить содержимое после проверки целостности."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["table_sha256"][filename] = sha256_file(manifest.with_name(filename))
    manifest.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Создаёт снимок с Train и Validation без тестовых файлов."""
    root = tmp_path / "splits"
    root.mkdir()
    make_partition(root, "train", [ORIGINAL_TEXT, "NA", "Synthetic offer"], [0, 1, 1])
    make_partition(root, "validation", ["Synthetic notice", "Synthetic claim"], [0, 1])

    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": "a" * 40,
                "table_sha256": {
                    "train.csv": sha256_file(root / "train.csv"),
                    "validation.csv": sha256_file(root / "validation.csv"),
                    "test.csv": "0" * 64,
                    "test_rewrites.csv": "0" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_reader_preserves_text_and_converts_targets(manifest: Path) -> None:
    data = read_training_data(manifest)

    assert data.train.texts == (ORIGINAL_TEXT, "NA", "Synthetic offer")
    assert data.train.targets == (0, 1, 1)
    assert all(type(target) is int for target in data.train.targets)
    assert data.train.categories == ("employment",) * 3
    assert data.train.message_ids == ("train-0", "train-1", "train-2")
    assert data.train.group_ids == (
        "train-group-0",
        "train-group-1",
        "train-group-2",
    )
    assert data.train.table_sha256 == sha256_file(manifest.with_name("train.csv"))
    assert data.validation.texts == ("Synthetic notice", "Synthetic claim")
    assert data.validation.targets == (0, 1)
    assert data.manifest_sha256 == sha256_file(manifest)


def test_reader_rejects_changed_file_before_parsing(manifest: Path) -> None:
    manifest.with_name("validation.csv").write_bytes(b"unverified bytes")

    with pytest.raises(DatasetReadError, match="Контрольная сумма validation.csv"):
        read_training_data(manifest)


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        (b"category", b"metadata", "Некорректная схема"),
        (b"Synthetic notice", b"  ", "неверные данные"),
        (b",0,employment", b",2,employment", "неверные данные"),
        (b"validation-1,", b"validation-0,", "повторяющийся message_id"),
        (b"validation-0,", b"train-0,", "пересекаются по message_id"),
        (b"validation-group-0", b"train-group-0", "пересекаются по group_id"),
    ],
)
def test_reader_validates_verified_data(
    manifest: Path, original: bytes, replacement: bytes, error: str
) -> None:
    table = manifest.with_name("validation.csv")
    table.write_bytes(table.read_bytes().replace(original, replacement, 1))
    update_checksum(manifest, table.name)

    with pytest.raises(DatasetReadError, match=error):
        read_training_data(manifest)


def test_binary_metrics_use_scores_and_include_the_threshold() -> None:
    result = evaluate_binary([0, 0, 0, 1, 1], [0.1, 0.5, 0.9, 0.49, 0.8])

    assert result["confusion_matrix"] == [[1, 2], [1, 1]]
    assert result["metrics"] == pytest.approx(
        {
            "f1": 0.4,
            "precision": 1 / 3,
            "recall": 0.5,
            "accuracy": 0.4,
            "roc_auc": 0.5,
            "average_precision": 0.5,
            "brier_score": 0.27402,
        }
    )


def test_metrics_handle_no_positive_predictions_and_one_class() -> None:
    result = evaluate_binary([0, 1], [0.1, 0.2])
    assert result["confusion_matrix"] == [[1, 0], [1, 0]]
    assert result["metrics"]["precision"] == result["metrics"]["recall"] == 0
    assert result["metrics"]["f1"] == 0
    assert result["metrics"]["roc_auc"] == 1

    negatives = evaluate_binary([0, 0], [0.1, 0.9])
    assert negatives["confusion_matrix"] == [[1, 1], [0, 0]]
    assert negatives["metrics"]["roc_auc"] is None
    assert negatives["metrics"]["average_precision"] is None


@pytest.mark.parametrize(
    ("targets", "scores"),
    [
        ([], []),
        ([0, 1], [0.5]),
        ([[0], [1]], [0.2, 0.8]),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [0.2, float("nan")]),
        ([0, 1], [0.2, 1.1]),
    ],
)
def test_metrics_reject_invalid_inputs(targets: list, scores: list) -> None:
    with pytest.raises(ValueError):
        evaluate_binary(targets, scores)


def test_dummy_cli_fits_train_and_round_trips_model(
    manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    reads = []
    read_bytes = Path.read_bytes

    def track_input(path: Path) -> bytes:
        if path.parent == manifest.parent:
            reads.append(path.name)

        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_input)
    code = main(
        [
            "--manifest",
            str(manifest),
            "--model",
            "dummy_prior",
            "--model-dir",
            str(model_dir),
            "--report-dir",
            str(report_dir),
        ]
    )

    assert code == 0
    assert reads == ["manifest.json", "train.csv", "validation.csv"]
    report_path = report_dir / "dummy_prior.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["evaluation_split"] == "validation"
    assert report["classifier_parameters"]["strategy"] == "prior"
    assert report["confusion_matrix"] == [[0, 1], [0, 1]]
    assert report["train"]["class_counts"] == {"Non-scam": 1, "Scam": 2}
    assert report["validation"]["class_counts"] == {"Non-scam": 1, "Scam": 1}
    assert report["metrics"]["f1"] == pytest.approx(2 / 3)
    assert "Synthetic" not in report_path.read_text(encoding="utf-8")
    assert "train-0" not in report_path.read_text(encoding="utf-8")

    model_path = model_dir / "dummy_prior.joblib"
    model = joblib.load(model_path)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_allclose(
        model.predict_proba(["Unused text", "A different text"])[:, 1], [2 / 3, 2 / 3]
    )
    metadata = json.loads(
        (model_dir / "dummy_prior.metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["model_sha256"] == sha256(model_path.read_bytes()).hexdigest()
