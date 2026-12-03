"""Офлайн-проверки окон, агрегации и кеша эмбеддингов."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
import torch
from catboost import CatBoostClassifier

from hybrid_scam_detection.ml import embedding_cache
from hybrid_scam_detection.ml.dataset import Partition, TrainingData
from hybrid_scam_detection.ml.embeddings import (
    CHUNK_OVERLAP,
    EMBEDDING_DIMENSION,
    MAX_SEQ_LENGTH,
    TEXT_TOKEN_BUDGET,
    _chunk_token_ids,
    _prepare_batch,
    extract_embeddings,
)


class SyntheticTokenizer:
    """Возвращает заранее заданные последовательности токенов."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0
    padding_side = "right"

    def __init__(self, tokens: dict[str, list[int]]) -> None:
        self.tokens = tokens

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        assert not pair
        return 2

    def __call__(self, texts: list[str], **options: bool) -> dict[str, list[list[int]]]:
        assert not options["truncation"]
        assert not options["padding"]
        assert not options["add_special_tokens"]
        return {"input_ids": [self.tokens[text] for text in texts]}


class SyntheticEncoder:
    """Создаёт разные по направлению и масштабу векторы для двух окон."""

    max_seq_length = MAX_SEQ_LENGTH
    device = "cpu"

    def __init__(self, tokens: dict[str, list[int]]) -> None:
        self.tokenizer = SyntheticTokenizer(tokens)
        self.calls = 0

    def eval(self) -> None:
        pass

    def get_embedding_dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def __call__(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        assert torch.is_inference_mode_enabled()
        self.calls += 1
        signals = features["input_ids"][:, 1] == 1
        vectors = torch.zeros((len(signals), EMBEDDING_DIMENSION))
        vectors[signals, :2] = torch.tensor([3.0, 4.0])
        vectors[~signals, :2] = torch.tensor([0.0, 10.0])
        return {"sentence_embedding": vectors}


type CacheRun = tuple[tuple[Path, Path, Path], Mock, Mock, SyntheticEncoder]


@pytest.mark.parametrize(
    ("length", "starts"),
    [(3, [0]), (254, [0]), (255, [0, 222]), (476, [0, 222]), (477, [0, 222, 444])],
)
def test_windows_cover_tokens_exactly(length: int, starts: list[int]) -> None:
    ids = list(range(length))
    windows = list(_chunk_token_ids(ids, TEXT_TOKEN_BUDGET))

    assert windows == [ids[start : start + TEXT_TOKEN_BUDGET] for start in starts]
    assert set().union(*map(set, windows)) == set(ids)
    for previous, following in zip(windows, windows[1:], strict=False):
        assert previous[-CHUNK_OVERLAP:] == following[:CHUNK_OVERLAP]


def test_adds_special_tokens_and_masks_padding() -> None:
    left = list(range(1000, 1000 + TEXT_TOKEN_BUDGET))
    features = _prepare_batch(SyntheticTokenizer({}), (left, [2000, 2001]))

    assert features["input_ids"].shape == (2, MAX_SEQ_LENGTH)
    assert features["input_ids"][0].tolist() == [101, *left, 102]
    assert features["input_ids"][1].tolist() == [101, 2000, 2001, 102] + [0] * 252
    assert features["attention_mask"].sum(dim=1).tolist() == [256, 4]


def test_extract_averages_normalized_chunks_and_preserves_order() -> None:
    encoder = SyntheticEncoder({"long": [1] * 222 + [2] * 33, "a": [2], "b": [1]})
    texts = ("a", "long", "b")
    single = extract_embeddings(encoder, texts, 1)
    batched = extract_embeddings(encoder, texts, 3)

    expected_middle = np.array([0.3, 0.9]) / np.linalg.norm([0.3, 0.9])
    assert single.chunk_count == batched.chunk_count == 4
    assert batched.vectors.dtype == np.float32
    np.testing.assert_allclose(single.vectors, batched.vectors, atol=1e-7)
    np.testing.assert_allclose(
        batched.vectors[:, :2], [[0, 1], expected_middle.tolist(), [0.6, 0.8]]
    )
    np.testing.assert_allclose(np.linalg.norm(batched.vectors, axis=1), 1.0)


def test_extract_rejects_text_without_tokens() -> None:
    encoder = SyntheticEncoder({"nonempty": []})
    with pytest.raises(ValueError, match="не дал ни одного токена"):
        extract_embeddings(encoder, ("nonempty",))


@pytest.fixture
def cache_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CacheRun:
    train = Partition(
        ("a", "b"), (0, 1), ("id-a", "id-b"), ("g1", "g1"), ("c",) * 2, "t"
    )
    validation = Partition(("b",), (1,), ("id-v",), ("g2",), ("c",), "v")
    data = TrainingData("revision", "manifest_sha", train, validation)
    reader = Mock(return_value=data)
    encoder = SyntheticEncoder({"a": [1], "b": [2]})
    loader = Mock(return_value=encoder)
    monkeypatch.setattr(embedding_cache, "read_training_data", reader)
    monkeypatch.setattr(embedding_cache, "load_encoder", loader)

    paths = (tmp_path / "manifest.json", tmp_path / "cache", tmp_path / "report.json")
    run = embedding_cache.generate_embeddings(*paths)
    assert run["splits"]["train"]["status"] == "generated"
    assert run["splits"]["validation"]["status"] == "generated"
    return paths, reader, loader, encoder


def test_cache_hit_loads_matrix_in_order_without_encoder(cache_run: CacheRun) -> None:
    paths, _, loader, encoder = cache_run
    path = paths[1] / "train.npy"
    original = path.read_bytes()
    calls = encoder.calls

    warm = embedding_cache.generate_embeddings(*paths)

    assert warm["encoder_loaded"] is False
    assert {row["status"] for row in warm["splits"].values()} == {"cache_hit"}
    assert encoder.calls == calls
    loader.assert_called_once_with(local_files_only=True)
    assert path.read_bytes() == original
    matrix = np.load(path, allow_pickle=False)
    np.testing.assert_allclose(matrix[:, :2], [[0.6, 0.8], [0, 1]])
    metadata = json.loads((paths[1] / "train.metadata.json").read_text())
    assert "id-a" not in json.dumps(metadata)
    assert metadata["generation"]["chunk_count"] == 2


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("settings", "batch_size"),
        ("table", "table_sha256"),
        ("order", "ordered_message_ids_sha256"),
        ("corrupt", "Контрольная сумма матрицы"),
        ("missing", "Ожидаются два обычных файла"),
    ],
)
def test_cache_rejects_mismatch_and_can_be_forced(
    cache_run: CacheRun, change: str, error: str
) -> None:
    paths, reader, loader, _ = cache_run
    data = reader.return_value
    batch_size = 1 if change == "settings" else 32
    if change == "table":
        reader.return_value = replace(
            data, train=replace(data.train, table_sha256="new")
        )
    if change == "order":
        train = data.train
        reader.return_value = replace(
            data,
            train=replace(
                train,
                texts=train.texts[::-1],
                targets=train.targets[::-1],
                message_ids=train.message_ids[::-1],
            ),
        )
    if change == "corrupt":
        (paths[1] / "train.npy").write_bytes(b"damaged")
    if change == "missing":
        (paths[1] / "train.metadata.json").unlink()

    with pytest.raises(embedding_cache.EmbeddingCacheError, match=error + ".*--force"):
        embedding_cache.generate_embeddings(*paths, batch_size=batch_size)

    loader.assert_called_once()
    result = embedding_cache.generate_embeddings(
        *paths, batch_size=batch_size, force=True
    )
    assert result["splits"]["train"]["status"] == "generated"


@pytest.mark.parametrize("include_structured", [False, True])
def test_train_catboost_from_verified_cache(
    cache_run: CacheRun, monkeypatch: pytest.MonkeyPatch, include_structured: bool
) -> None:
    """Проверяет порядок признаков, обучение и воспроизведение вероятностей."""
    from hybrid_scam_detection.ml import training
    from hybrid_scam_detection.ml.embedding_cache import load_partition_embeddings
    from hybrid_scam_detection.ml.features import (
        STRUCTURED_FEATURE_NAMES,
        build_semantic_features,
        extract_structured_features,
    )
    from hybrid_scam_detection.ml.metrics import evaluate_binary
    from hybrid_scam_detection.ml.models import (
        CATBOOST_EMBEDDINGS,
        CATBOOST_STRUCTURED,
        CATBOOST_STRUCTURED_EMBEDDINGS,
        create_model,
    )

    paths, reader, loader, encoder = cache_run
    manifest, cache_dir, _ = paths
    data = reader.return_value
    validation = replace(
        data.validation,
        texts=("b", "a"),
        targets=(1, 0),
        message_ids=("id-v", "id-w"),
        categories=("c", "c"),
        group_ids=("g2", "g3"),
    )
    reader.return_value = data = replace(data, validation=validation)
    embedding_cache.generate_embeddings(*paths, force=True)
    loader.reset_mock()
    calls = encoder.calls

    model_id = (
        CATBOOST_STRUCTURED_EMBEDDINGS if include_structured else CATBOOST_EMBEDDINGS
    )
    model = create_model(model_id)
    assert isinstance(model, CatBoostClassifier)
    assert model.get_params() == (
        create_model(CATBOOST_STRUCTURED).named_steps["classifier"].get_params()
    )
    model.set_params(iterations=3)
    monkeypatch.setattr(training, "create_model", lambda _: model)

    train_vectors, _ = load_partition_embeddings(data, "train", cache_dir)
    validation_vectors, _ = load_partition_embeddings(data, "validation", cache_dir)
    train_matrix = build_semantic_features(
        data.train.texts, train_vectors, include_structured=include_structured
    )
    validation_matrix = build_semantic_features(
        data.validation.texts, validation_vectors, include_structured=include_structured
    )
    np.testing.assert_array_equal(train_matrix[:, -384:], train_vectors)
    np.testing.assert_array_equal(validation_matrix[:, -384:], validation_vectors)
    if include_structured:
        np.testing.assert_array_equal(
            train_matrix[:, :14], extract_structured_features(data.train.texts)
        )

    original_fit = CatBoostClassifier.fit
    expected_labels = list(data.train.targets)

    def checked_fit(
        estimator: CatBoostClassifier, matrix: np.ndarray, labels: list
    ) -> CatBoostClassifier:
        np.testing.assert_array_equal(matrix, train_matrix)
        assert labels == expected_labels
        return original_fit(estimator, matrix, labels)

    monkeypatch.setattr(CatBoostClassifier, "fit", checked_fit)
    model_dir = manifest.parent / "models"
    report = training.train_and_save(
        data, model_id, model_dir, manifest.parent, embedding_cache_dir=cache_dir
    )
    restored = joblib.load(model_dir / f"{model_id}.joblib")
    probabilities = restored.predict_proba(validation_matrix)
    np.testing.assert_array_equal(probabilities, model.predict_proba(validation_matrix))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    scores = probabilities[:, restored.classes_.tolist().index(1)]
    assert report["metrics"] == evaluate_binary(validation.targets, scores)["metrics"]

    metadata = json.loads((model_dir / f"{model_id}.metadata.json").read_text())
    names = metadata["feature_names"]
    assert tuple(names[:-384]) == (
        STRUCTURED_FEATURE_NAMES if include_structured else ()
    )
    assert names[-384:] == [f"embedding_{index:03d}" for index in range(384)]
    assert metadata["feature_count"] == len(names) == validation_matrix.shape[1]
    assert tuple(metadata["feature_importances"]) == tuple(names)
    assert len(report["top_embedding_importances"]) == 10
    assert sum(report["importance_group_totals"].values()) == pytest.approx(
        sum(restored.feature_importances_)
    )
    assert report["prediction_includes_encoder"] is False
    assert encoder.calls == calls
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("include_structured", "input_type", "count", "dtype"),
    [
        (False, "embeddings", 384, np.float32),
        (True, "structured_and_embeddings", 398, np.float64),
    ],
)
def test_semantic_feature_metadata_matches_matrix(
    include_structured: bool, input_type: str, count: int, dtype: type
) -> None:
    from hybrid_scam_detection.ml.features import (
        STRUCTURED_FEATURE_NAMES,
        build_semantic_features,
        semantic_feature_metadata,
    )

    vectors = np.zeros((1, 384), dtype=np.float32)
    vectors[0, 0] = 1
    inputs = build_semantic_features(
        ("Synthetic",), vectors, include_structured=include_structured
    )
    contract = semantic_feature_metadata(include_structured=include_structured)
    prefix = list(STRUCTURED_FEATURE_NAMES) if include_structured else []
    names = [*prefix, *(f"embedding_{i:03d}" for i in range(384))]
    assert contract == {
        "input_type": input_type,
        "feature_count": count,
        "feature_names": names,
    }
    assert inputs.shape == (1, count) and inputs.dtype == dtype


def test_cache_model_identity_retains_only_binding_fields() -> None:
    identity = {
        "table_sha256": "table",
        "ordered_message_ids_sha256": "ordered ids",
        "embedding_file_sha256": "matrix",
        "message_count": 12,
    }
    cache_metadata = {**identity, "generation": {"chunk_count": 14}, "split": "train"}
    result = embedding_cache.cache_model_identity(cache_metadata)

    assert result == identity
    assert "generation" in cache_metadata
