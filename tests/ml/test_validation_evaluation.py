import csv
import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.constants import DATASET_ID
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml import embedding_cache, evaluation, training
from hybrid_scam_detection.ml.dataset import TrainingData, read_training_data
from hybrid_scam_detection.ml.embeddings import EMBEDDING_DIMENSION, EmbeddingResult
from hybrid_scam_detection.ml.evaluate import main
from hybrid_scam_detection.ml.evaluation import (
    category_metrics,
    error_overlap,
    evaluate_saved_model,
    load_verified_classifier,
)
from hybrid_scam_detection.ml.models import (
    CATBOOST_EMBEDDINGS,
    DUMMY_PRIOR,
    EMBEDDING_MODEL_IDS,
    LOGISTIC_WORD_TFIDF,
    MODEL_IDS,
    TEXT_MODEL_IDS,
)
from hybrid_scam_detection.ml.training import train_and_save

SECRET = "synthetic secret alpha alpha"


@pytest.mark.parametrize("extension", [".joblib", ".metadata.json", ".json"])
def test_training_rejects_existing_output_before_creating_model(
    extension: str, tmp_path: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, reports = tmp_path / "models", tmp_path / "reports"
    occupied = (reports if extension == ".json" else models) / (DUMMY_PRIOR + extension)
    occupied.parent.mkdir()
    occupied.write_bytes(b"existing artifact")

    def unexpected_model(model_id: str) -> None:
        pytest.fail(f"Начато обучение {model_id} при занятом выходном пути.")

    monkeypatch.setattr(training, "create_model", unexpected_model)
    with pytest.raises(ValueError, match="Выходной путь уже занят") as error:
        train_and_save(read_training_data(snapshot), DUMMY_PRIOR, models, reports)
    assert str(occupied) in str(error.value)
    assert occupied.read_bytes() == b"existing artifact"
    assert [p for root in (models, reports) for p in root.glob("*")] == [occupied]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_classifier_rejects_incompatible_loaded_type(
    model_id: str, tmp_path: Path
) -> None:
    stream = BytesIO()
    joblib.dump({"classes_": [0, 1]}, stream)
    with pytest.raises(ValueError, match="ожидался тип"):
        load_verified_classifier(
            model_id, tmp_path / "wrong.joblib", stream.getvalue(), {}
        )


def test_classifier_rejects_pipeline_without_vectorizer(tmp_path: Path) -> None:
    stream = BytesIO()
    joblib.dump(Pipeline([("classifier", LogisticRegression())]), stream)
    with pytest.raises(ValueError, match="несовместимые шаги Pipeline"):
        load_verified_classifier(
            LOGISTIC_WORD_TFIDF, tmp_path / "wrong.joblib", stream.getvalue(), {}
        )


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


@pytest.fixture
def semantic_artifacts(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TrainingData, Path, Path, Path]:
    """Сохраняет классификаторы с синтетическим кешем без MiniLM."""
    cache, models, reports = (tmp_path / name for name in ("cache", "models", "saved"))

    def fake_extract(
        _: object, texts: tuple[str, ...], batch_size: int
    ) -> EmbeddingResult:
        vectors = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        for index, text in enumerate(texts):
            vectors[index, len(text)] = 1
        return EmbeddingResult(vectors, len(texts), 0.0, 0.0)

    with monkeypatch.context() as patch:
        patch.setattr(embedding_cache, "load_encoder", lambda **_: object())
        patch.setattr(embedding_cache, "extract_embeddings", fake_extract)
        embedding_cache.generate_embeddings(snapshot, cache, tmp_path / "cache.json")

    def unexpected_encoder(*args: object, **kwargs: object) -> None:
        pytest.fail("Энкодер не должен запускаться при оценке сохранённых моделей.")

    monkeypatch.setattr(embedding_cache, "load_encoder", unexpected_encoder)
    monkeypatch.setattr(embedding_cache, "extract_embeddings", unexpected_encoder)
    data = read_training_data(snapshot)
    for model_id in EMBEDDING_MODEL_IDS:
        train_and_save(data, model_id, models, reports, embedding_cache_dir=cache)
    return data, models, reports, cache


@pytest.mark.parametrize(
    "field", ["encoder_config", "feature_names", "embedding_cache"]
)
def test_numeric_model_rejects_incompatible_metadata(
    field: str, semantic_artifacts: tuple[TrainingData, Path, Path, Path]
) -> None:
    data, models, reports, cache = semantic_artifacts
    path = models / f"{CATBOOST_EMBEDDINGS}.metadata.json"
    metadata = json.loads(path.read_text())
    expected = field
    if field == "embedding_cache":
        expected = "embedding_file_sha256"
        metadata[field]["validation"][expected] = "incorrect"
    elif field == "feature_names":
        metadata[field].reverse()
    else:
        metadata[field]["overlap"] += 1
    path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match=expected):
        evaluate_saved_model(
            CATBOOST_EMBEDDINGS, data, models, reports, embedding_cache_dir=cache
        )


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("encoder_config", None),
        ("embedding_cache", []),
        ("embedding_cache.validation", None),
        ("input_shapes", None),
        ("input_shapes.validation", {"rows": 4}),
        ("input_shapes.validation", [4.0, 384]),
    ],
)
def test_cli_reports_malformed_semantic_metadata(
    field: str,
    invalid_value: object,
    semantic_artifacts: tuple[TrainingData, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    snapshot: Path,
    tmp_path: Path,
) -> None:
    _, models, reports, cache = semantic_artifacts
    path = models / f"{CATBOOST_EMBEDDINGS}.metadata.json"
    metadata = json.loads(path.read_text())
    parent = metadata
    *parents, key = field.split(".")
    for component in parents:
        parent = parent[component]
    parent[key] = invalid_value
    path.write_text(json.dumps(metadata))

    monkeypatch.setattr(evaluation, "MODEL_IDS", (CATBOOST_EMBEDDINGS,))
    assert (
        main(
            [
                "--manifest",
                str(snapshot),
                "--model-dir",
                str(models),
                "--report-dir",
                str(reports),
                "--embedding-cache-dir",
                str(cache),
                "--output-dir",
                str(tmp_path / "comparison"),
            ]
        )
        == 1
    )
    diagnostic = capsys.readouterr().err
    assert CATBOOST_EMBEDDINGS in diagnostic
    assert field in diagnostic


def test_numeric_model_detects_saved_metric_differences(
    semantic_artifacts: tuple[TrainingData, Path, Path, Path],
) -> None:
    data, models, reports, cache = semantic_artifacts
    path = reports / f"{CATBOOST_EMBEDDINGS}.json"
    report = json.loads(path.read_text())
    report["metrics"]["f1"] = 0.123
    path.write_text(json.dumps(report))
    result = evaluate_saved_model(
        CATBOOST_EMBEDDINGS, data, models, reports, embedding_cache_dir=cache
    )
    assert result.differences.keys() == {"f1"}


def test_cli_writes_only_aggregate_reports(
    snapshot: Path,
    tmp_path: Path,
    semantic_artifacts: tuple[TrainingData, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, models, reports, cache = semantic_artifacts
    output = tmp_path / "comparison"
    original_load = embedding_cache.load_partition_embeddings
    loaded = []

    def track_cache(*args: object) -> tuple:
        loaded.append(args[1])
        return original_load(*args)

    monkeypatch.setattr(embedding_cache, "load_partition_embeddings", track_cache)
    for model_id in TEXT_MODEL_IDS:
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
                "--embedding-cache-dir",
                str(cache),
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
    assert loaded == ["validation"]
    assert [row["model_id"] for row in rows] == list(MODEL_IDS)
    assert rows[0]["feature_count"] == "0"
    assert [row["feature_count"] for row in rows[-3:]] == ["14", "384", "398"]
    with (output / "error_overlap.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 28
    for pair in pairs:
        for field in ("shared", "left_only", "right_only"):
            assert int(pair[f"{field}_errors" if field == "shared" else field]) == (
                int(pair[f"{field}_fp"]) + int(pair[f"{field}_fn"])
            )
    report = json.loads((output / "summary.json").read_text())
    assert report["verification"]["differences"] == {}
