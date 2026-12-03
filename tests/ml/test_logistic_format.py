import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml.dataset import read_training_data
from hybrid_scam_detection.ml.features import (
    COUNT_FEATURE_NAMES,
    FORMAT_FEATURE_NAMES,
    extract_format_features,
    log_format_counts,
)
from hybrid_scam_detection.ml.models import LOGISTIC_FORMAT, create_model
from hybrid_scam_detection.ml.train import main


def test_format_features_preserve_order_and_use_unicode_categories() -> None:
    assert FORMAT_FEATURE_NAMES == (
        "char_count",
        "word_count",
        "line_count",
        "uppercase_ratio",
        "digit_ratio",
        "punctuation_ratio",
        "whitespace_ratio",
    )
    assert COUNT_FEATURE_NAMES == FORMAT_FEATURE_NAMES[:3]

    result = extract_format_features(["Äб ٢—\nⅫ", "1!\r\n", ""])
    np.testing.assert_allclose(
        result,
        [[7, 3, 2, 0.5, 1 / 7, 1 / 7, 2 / 7], [4, 1, 1, 0, 1 / 4, 1 / 4, 0.5], [0] * 7],
    )
    assert extract_format_features([]).shape == (0, 7)


def test_log1p_only_changes_counts_and_preserves_input() -> None:
    counts = extract_format_features(["Hi, all!\nLine 2"])
    transformed = log_format_counts(counts)

    np.testing.assert_array_equal(counts[0, :3], [15, 4, 2])
    np.testing.assert_allclose(transformed[:, :3], np.log1p(counts[:, :3]))
    np.testing.assert_array_equal(transformed[:, 3:], counts[:, 3:])


def test_logistic_pipeline_configuration() -> None:
    model = create_model(LOGISTIC_FORMAT)

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == [
        "format_features",
        "log_counts",
        "scaler",
        "classifier",
    ]
    assert isinstance(model.named_steps["scaler"], StandardScaler)
    assert isinstance(model.named_steps["classifier"], LogisticRegression)
    params = model.named_steps["classifier"].get_params()
    assert params["C"] == 1.0
    assert params["solver"] == "lbfgs"
    assert params["max_iter"] == 1000
    assert params["l1_ratio"] == 0.0
    assert params["class_weight"] is None


def test_cli_scaler_uses_only_train_and_predictions_survive_serialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    contents = {
        "train": ["Hi", "Thank you, friend.", "GET 123!!!\nNOW", "99\n\nLINES"],
        "validation": ["A long synthetic message " * 80, "Short!"],
    }
    for split, texts in contents.items():
        write_csv(
            split_dir / f"{split}.csv",
            PARTITION_COLUMNS,
            (
                {
                    "message_id": f"{split}-{index}",
                    "text": text,
                    "target": index % 2,
                    "category": "employment",
                    "group_id": f"{split}-group-{index}",
                }
                for index, text in enumerate(texts)
            ),
        )

    manifest = split_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": "a" * 40,
                "table_sha256": {
                    p.name: sha256_file(p) for p in split_dir.glob("*.csv")
                },
            }
        ),
        encoding="utf-8",
    )
    data = read_training_data(manifest)
    dump = joblib.dump
    predictions = []

    def capture_dump(model: Pipeline, path: Path) -> list[str]:
        predictions.append(model.predict_proba(data.validation.texts))
        return dump(model, path)

    monkeypatch.setattr(joblib, "dump", capture_dump)
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--model",
                LOGISTIC_FORMAT,
                "--model-dir",
                str(model_dir),
                "--report-dir",
                str(report_dir),
            ]
        )
        == 0
    )

    model = joblib.load(model_dir / "logistic_format.joblib")
    np.testing.assert_array_equal(
        model.predict_proba(data.validation.texts), predictions[0]
    )
    scaler = model.named_steps["scaler"]
    transformed_train = log_format_counts(extract_format_features(data.train.texts))
    assert scaler.n_samples_seen_ == len(data.train.texts)
    np.testing.assert_allclose(scaler.mean_, transformed_train.mean(axis=0))
    np.testing.assert_allclose(scaler.var_, transformed_train.var(axis=0))

    metadata = json.loads((model_dir / "logistic_format.metadata.json").read_text())
    report = json.loads((report_dir / "logistic_format.json").read_text())
    assert metadata["classifier_parameters"]["regularization"] == "l2"
    assert metadata["feature_names"] == list(FORMAT_FEATURE_NAMES)
    assert list(metadata["feature_definitions"]) == list(FORMAT_FEATURE_NAMES)
    assert metadata["transformations"][1] == {
        "name": "log1p",
        "features": list(COUNT_FEATURE_NAMES),
    }
    assert list(report["standardized_coefficients"]) == list(FORMAT_FEATURE_NAMES)
    np.testing.assert_array_equal(
        list(report["standardized_coefficients"].values()),
        model.named_steps["classifier"].coef_[0],
    )
