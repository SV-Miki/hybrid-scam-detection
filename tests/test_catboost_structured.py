import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml import training
from hybrid_scam_detection.ml.features import (
    FORMAT_FEATURE_NAMES,
    STRUCTURED_FEATURE_NAMES,
    extract_format_features,
    extract_structured_features,
)
from hybrid_scam_detection.ml.models import CATBOOST_STRUCTURED, create_model
from hybrid_scam_detection.ml.train import main


def test_structured_features_match_format_and_detect_only_requested_signals() -> None:
    assert STRUCTURED_FEATURE_NAMES == (
        *FORMAT_FEATURE_NAMES,
        "has_url",
        "has_email",
        "has_phone",
        "has_money",
        "has_currency_symbol",
        "has_list_marker",
        "has_html",
    )
    texts = (
        "",
        "https://example.invalid",
        "sample@example.invalid",
        "(202) 555-0147",
        "12 USD",
        "€",
        "- item",
        "<div>",
        "I received a synthetic message.",
    )

    result = extract_structured_features(texts)
    np.testing.assert_array_equal(result[:, :7], extract_format_features(texts))
    np.testing.assert_array_equal(result[1:-1, 7:], np.eye(7))
    np.testing.assert_array_equal(result[0], np.zeros(14))
    np.testing.assert_array_equal(result[-1, 7:], np.zeros(7))
    assert extract_structured_features([]).shape == (0, 14)


def test_catboost_pipeline_matches_approved_configuration() -> None:
    model = create_model(CATBOOST_STRUCTURED)

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["structured_features", "classifier"]
    assert model.named_steps["structured_features"].func is extract_structured_features
    classifier = model.named_steps["classifier"]
    assert isinstance(classifier, CatBoostClassifier)
    assert classifier.get_params() == {
        "iterations": 500,
        "depth": 5,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3.0,
        "loss_function": "Logloss",
        "random_seed": 42,
        "task_type": "CPU",
        "thread_count": 4,
        "verbose": False,
        "allow_writing_files": False,
        "use_best_model": False,
    }


def test_cli_saves_catboost_metadata_and_round_trips_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    train = (
        "Please check the draft.",
        "Thank you for your note.",
        "The meeting starts tomorrow.",
        "URGENT: $200 TODAY!",
        "CALL (202) 555-0147!",
        "CLAIM 20 USD.",
    )
    validation = ("A synthetic reminder.", "<p>CLAIM $10!</p>")
    partitions = {
        "train": (train, [0, 0, 0, 1, 1, 1]),
        "validation": (validation, [0, 1]),
    }
    for split, (texts, targets) in partitions.items():
        write_csv(
            split_dir / f"{split}.csv",
            PARTITION_COLUMNS,
            (
                {
                    "message_id": f"{split}-{index}",
                    "text": text,
                    "target": target,
                    "category": "employment",
                    "group_id": f"{split}-group-{index}",
                }
                for index, (text, target) in enumerate(zip(texts, targets, strict=True))
            ),
        )

    manifest = split_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": "a" * 40,
                "table_sha256": {
                    path.name: sha256_file(path) for path in split_dir.glob("*.csv")
                },
            }
        ),
        encoding="utf-8",
    )

    def short_model(model_id: str) -> Pipeline:
        model = create_model(model_id)
        assert isinstance(model, Pipeline)
        return model.set_params(classifier__iterations=8)

    predictions = []
    dump = joblib.dump

    def capture_dump(model: Pipeline, path: Path) -> list[str]:
        predictions.append(model.predict_proba(validation))
        return dump(model, path)

    monkeypatch.setattr(training, "create_model", short_model)
    monkeypatch.setattr(joblib, "dump", capture_dump)
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--model",
                CATBOOST_STRUCTURED,
                "--model-dir",
                str(model_dir),
                "--report-dir",
                str(report_dir),
            ]
        )
        == 0
    )

    model_path = model_dir / "catboost_structured.joblib"
    model = joblib.load(model_path)
    scores = model.predict_proba(validation)
    np.testing.assert_array_equal(scores, predictions[0])
    assert scores.shape == (2, 2)
    assert np.all((scores >= 0) & (scores <= 1))
    np.testing.assert_allclose(scores.sum(axis=1), 1)

    metadata = json.loads(model_path.with_suffix(".metadata.json").read_text())
    report_path = report_dir / "catboost_structured.json"
    report = json.loads(report_path.read_text())
    assert metadata["model_sha256"] == sha256_file(model_path)
    assert metadata["tree_count"] == report["tree_count"] == 8
    assert metadata["library_versions"]["catboost"]
    assert metadata["classifier_parameters"]["l2_leaf_reg"] == 3.0
    assert "regularization" not in metadata["classifier_parameters"]
    assert "standardized_coefficients" not in report
    assert report["feature_names"] == list(STRUCTURED_FEATURE_NAMES)
    assert list(report["feature_definitions"]) == list(STRUCTURED_FEATURE_NAMES)
    assert report["feature_importance_method"] == "PredictionValuesChange"
    assert list(report["feature_importances"]) == list(STRUCTURED_FEATURE_NAMES)
    np.testing.assert_array_equal(
        list(report["feature_importances"].values()),
        model.named_steps["classifier"].feature_importances_,
    )
    assert validation[0] not in report_path.read_text()
