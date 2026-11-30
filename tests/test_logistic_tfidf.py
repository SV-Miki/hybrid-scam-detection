import json
from pathlib import Path
from warnings import warn

import joblib
import numpy as np
import pytest
from scipy.sparse import issparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS
from hybrid_scam_detection.ml.models import (
    LOGISTIC_CHAR_TFIDF,
    LOGISTIC_WORD_CHAR_TFIDF,
    LOGISTIC_WORD_TFIDF,
    TFIDF_MODEL_IDS,
    create_model,
)
from hybrid_scam_detection.ml.train import main

TRAIN = ("Quartz marker", "Quartz parcel", "Delivery marker", "Delivery parcel")
VALIDATION = ("zzzzzz quartz marker", "zzzzzz quartz parcel", "zzzzzz delivery parcel")
EXPECTED_ANALYZERS = {
    LOGISTIC_WORD_TFIDF: ("word",),
    LOGISTIC_CHAR_TFIDF: ("char",),
    LOGISTIC_WORD_CHAR_TFIDF: ("word", "char"),
}


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Создаёт синтетический снимок с лексикой, уникальной для Validation."""
    root = tmp_path / "splits"
    root.mkdir()
    for split, texts in (("train", TRAIN), ("validation", VALIDATION)):
        write_csv(
            root / f"{split}.csv",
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

    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": "a" * 40,
                "table_sha256": {p.name: sha256_file(p) for p in root.glob("*.csv")},
            }
        ),
        encoding="utf-8",
    )
    return path


def vectorizers(model: Pipeline) -> dict[str, TfidfVectorizer]:
    """Возвращает векторизаторы в порядке объединения столбцов."""
    transformer = model.named_steps["tfidf"]
    if isinstance(transformer, FeatureUnion):
        return dict(transformer.transformer_list)

    return {transformer.analyzer: transformer}


@pytest.mark.parametrize("model_id", TFIDF_MODEL_IDS)
def test_configured_vectorizers(model_id: str) -> None:
    model = create_model(model_id)

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["tfidf", "classifier"]
    transformers = vectorizers(model)
    assert tuple(transformers) == EXPECTED_ANALYZERS[model_id]
    for name, vectorizer in transformers.items():
        assert isinstance(vectorizer, TfidfVectorizer)
        params = vectorizer.get_params()
        assert params["analyzer"] == name
        assert params["ngram_range"] == ((1, 2) if name == "word" else (3, 5))
        assert params["min_df"] == 2
        assert params["max_features"] == (50_000 if name == "word" else 100_000)
        assert params["lowercase"] and params["sublinear_tf"] and params["use_idf"]
        assert params["norm"] == "l2" and params["stop_words"] is None
        assert params["token_pattern"] == r"(?u)\b\w\w+\b"
        assert params["tokenizer"] is None

    classifier = model.named_steps["classifier"]
    assert isinstance(classifier, LogisticRegression)
    assert classifier.C == 1.0 and classifier.solver == "lbfgs"
    assert classifier.max_iter == 1000 and classifier.l1_ratio == 0.0
    assert classifier.class_weight is None and classifier.random_state == 42

    if model_id == LOGISTIC_WORD_CHAR_TFIDF:
        union = model.named_steps["tfidf"]
        assert isinstance(union, FeatureUnion)
        assert union.transformer_weights is None


@pytest.mark.parametrize("model_id", TFIDF_MODEL_IDS)
def test_cli_saves_sparse_pipeline_fitted_only_on_train(
    model_id: str, manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    predictions = []
    dump = joblib.dump

    def capture_dump(model: Pipeline, path: Path) -> list[str]:
        predictions.append(model.predict_proba(VALIDATION))
        return dump(model, path)

    monkeypatch.setattr(joblib, "dump", capture_dump)
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--model",
                model_id,
                "--model-dir",
                str(model_dir),
                "--report-dir",
                str(report_dir),
            ]
        )
        == 0
    )

    path = model_dir / f"{model_id}.joblib"
    model = joblib.load(path)
    probabilities = model.predict_proba(VALIDATION)
    np.testing.assert_array_equal(probabilities, predictions[0])
    assert probabilities.shape == (len(VALIDATION), 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    parts = []
    for analyzer, vectorizer in vectorizers(model).items():
        probe = "quartz" if analyzer == "word" else "qua"
        validation_only = "zzzzzz" if analyzer == "word" else "zzz"
        assert validation_only not in vectorizer.vocabulary_
        assert vectorizer.idf_[vectorizer.vocabulary_[probe]] == pytest.approx(
            1 + np.log((len(TRAIN) + 1) / 3)
        )

        matrix = vectorizer.transform(VALIDATION)
        assert issparse(matrix)
        parts.append(matrix)

    combined = model.named_steps["tfidf"].transform(VALIDATION)
    assert issparse(combined)
    offset = 0
    for part in parts:
        end = offset + part.shape[1]
        assert (combined[:, offset:end] != part).nnz == 0
        offset = end

    metadata = json.loads((model_dir / f"{model_id}.metadata.json").read_text())
    report = json.loads((report_dir / f"{model_id}.json").read_text())
    assert metadata["model_sha256"] == sha256_file(path)
    assert report["vectorization"] == metadata["vectorization"]
    assert report["vectorization"]["total_features"] == combined.shape[1] == offset
    assert report["n_iter"] == model.named_steps["classifier"].n_iter_.tolist()
    assert report["convergence_warning"] is False
    assert "standardized_coefficients" not in report
    for analyzer, vectorizer in vectorizers(model).items():
        entry = report["vectorization"]["vectorizers"][analyzer]
        assert entry["feature_count"] == len(vectorizer.vocabulary_)
        params = vectorizer.get_params()
        del params["vocabulary"]
        params["dtype"] = params["dtype"].__name__
        assert entry["parameters"] == json.loads(json.dumps(params))

    assert "quartz" not in json.dumps(report)


def test_convergence_warning_is_reported(
    manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = LogisticRegression.fit

    def fit_with_warning(
        model: LogisticRegression, *args, **kwargs
    ) -> LogisticRegression:
        warn(
            "Синтетическое предупреждение о сходимости",
            ConvergenceWarning,
            stacklevel=2,
        )
        return fit(model, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", fit_with_warning)
    with pytest.warns(ConvergenceWarning):
        assert (
            main(
                [
                    "--manifest",
                    str(manifest),
                    "--model",
                    LOGISTIC_WORD_TFIDF,
                    "--model-dir",
                    str(tmp_path / "models"),
                    "--report-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )

    report = json.loads((tmp_path / f"{LOGISTIC_WORD_TFIDF}.json").read_text())
    assert report["convergence_warning"] is True
