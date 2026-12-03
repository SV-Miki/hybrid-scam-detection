"""Проверка происхождения пар и метрик без чтения ScamBench."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from hybrid_scam_detection.common.file_io import sha256_file, write_csv
from hybrid_scam_detection.data.constants import DATASET_ID
from hybrid_scam_detection.data.schemas import MAPPING_COLUMNS, PREPARED_REWRITE_COLUMNS
from hybrid_scam_detection.ml.dataset import Partition, TrainingData
from hybrid_scam_detection.ml.rewrite_evaluation import (
    _save_local_pairs,
    paired_metrics,
)
from hybrid_scam_detection.ml.validation_rewrites import prepare_validation_rewrites


def _id(value: str) -> str:
    """Формирует синтетический идентификатор нужного формата."""
    return sha256(value.encode()).hexdigest()


@pytest.fixture
def snapshots(tmp_path: Path) -> tuple[TrainingData, Path, Path]:
    """Создаёт связанные снимки без текстов из реального датасета."""
    validation = Partition(
        ("First synthetic original", "Missing rewrite", "Negative original"),
        (1, 1, 0),
        (_id("first"), _id("missing"), _id("negative")),
        (_id("group 1"), _id("group 2"), _id("group 3")),
        ("employment", "lottery", "employment"),
        "a" * 64,
    )
    data = TrainingData("b" * 40, "", validation, validation)
    prepared, split = tmp_path / "prepared", tmp_path / "split"
    prepared.mkdir()
    split.mkdir()
    for table, columns, rows in (
        (
            "source_mapping.csv",
            MAPPING_COLUMNS,
            [
                {
                    "message_id": validation.message_ids[index],
                    "canonical_message_id": validation.message_ids[index],
                    "status": "kept",
                    "target": validation.targets[index],
                    "category": validation.categories[index],
                    "text": validation.texts[index],
                }
                for index in range(3)
            ]
            + [
                {
                    "message_id": _id("alias"),
                    "canonical_message_id": _id("first"),
                    "status": "duplicate",
                    "target": 1,
                }
            ],
        ),
        (
            "rewrites.csv",
            PREPARED_REWRITE_COLUMNS,
            [
                {
                    "rewrite_id": _id(rewrite),
                    "original_message_id": _id(source),
                    "canonical_message_id": _id(canonical),
                    "text": text,
                }
                for rewrite, source, canonical, text in (
                    ("external-rewrite", "outside", "outside", "Outside Validation"),
                    ("direct-rewrite", "first", "first", "Exact synthetic rewrite\n"),
                    ("alias-rewrite", "alias", "first", "Not a direct original"),
                    ("negative-rewrite", "negative", "negative", "Negative rewrite"),
                )
            ],
        ),
    ):
        write_csv(prepared / table, columns, rows)

    return _link_manifests(data, split / "manifest.json", prepared / "manifest.json")


def _link_manifests(
    data: TrainingData, split: Path, prepared: Path
) -> tuple[TrainingData, Path, Path]:
    """Фиксирует хеши после создания или контролируемого изменения fixture."""
    prepared.write_text(
        json.dumps(
            {
                "dataset_id": DATASET_ID,
                "revision": data.revision,
                "table_sha256": {
                    table: sha256_file(prepared.with_name(table))
                    for table in ("rewrites.csv", "source_mapping.csv")
                },
            }
        ),
        encoding="utf-8",
    )
    split.write_text(
        json.dumps({"prepared_manifest_sha256": sha256_file(prepared)}),
        encoding="utf-8",
    )
    return (
        TrainingData(data.revision, sha256_file(split), data.train, data.validation),
        split,
        prepared,
    )


def test_selects_only_direct_positive_validation_pairs(
    snapshots: tuple[TrainingData, Path, Path], tmp_path: Path
) -> None:
    data, _, _ = snapshots
    pairs, provenance = prepare_validation_rewrites(*snapshots)

    assert len(pairs) == 1
    assert pairs[0].original_index == 0
    assert pairs[0].rewrite_id == _id("direct-rewrite")
    assert provenance["coverage"]["missing_direct_rewrites"] == 1
    assert provenance["coverage"]["excluded_alias_rewrites"] == 1
    assert (
        provenance["coverage"][
            "originals_with_multiple_rewrite_candidates_including_aliases"
        ]
        == 1
    )

    _save_local_pairs(tmp_path, data, pairs, provenance)
    path = tmp_path / "validation_rewrites.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        assert list(csv.DictReader(stream)) == [
            {
                "message_id": _id("first"),
                "rewrite_id": _id("direct-rewrite"),
                "group_id": _id("group 1"),
                "category": "employment",
                "target": "1",
                "text": "Exact synthetic rewrite\n",
            }
        ]
    saved = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert saved["output_sha256"][path.name] == sha256_file(path)


@pytest.mark.parametrize(
    ("alteration", "diagnostic"),
    [
        ("duplicate_id", "повторный ID"),
        ("second_direct", "Несколько прямых"),
        ("missing_source", "связь переформулировки"),
        ("wrong_canonical", "связь переформулировки"),
        ("wrong_category", "исходной записью"),
        ("hash_mismatch", "Контрольная сумма"),
    ],
)
def test_rejects_invalid_lineage_or_ids(
    snapshots: tuple[TrainingData, Path, Path], alteration: str, diagnostic: str
) -> None:
    data, split, prepared = snapshots
    table = prepared.with_name("rewrites.csv")
    if alteration == "wrong_category":
        table = prepared.with_name("source_mapping.csv")
    with table.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        rows = list(reader)
    if alteration in {"duplicate_id", "second_direct"}:
        clone = rows[1].copy()
        if alteration == "second_direct":
            clone["rewrite_id"] = _id("another direct")
        rows.append(clone)
    elif alteration == "missing_source":
        rows[1]["original_message_id"] = _id("unknown")
    elif alteration == "wrong_canonical":
        rows[1]["canonical_message_id"] = _id("outside")
    elif alteration == "wrong_category":
        rows[0]["category"] = "imposter"
    else:
        rows[1]["text"] = "File changed without manifest change"
    write_csv(table, columns, rows)

    if alteration != "hash_mismatch":
        snapshots = _link_manifests(data, split, prepared)
    with pytest.raises(ValueError, match=diagnostic):
        prepare_validation_rewrites(*snapshots)


def test_paired_metrics_use_positive_class_recall_and_inclusive_threshold() -> None:
    original = np.array([0.8, 0.5, 0.2, 0.3, 0.9])
    rewrite = np.array([0.9, 0.49, 0.5, 0.1, 0.7])
    result = paired_metrics(original, rewrite)

    assert result["rewrite_correct"] == 3
    assert result["rewrite_missed"] == 2
    assert result["original_recall"] == result["rewrite_recall"] == 0.6
    assert [
        result[key]
        for key in (
            "correct_to_correct",
            "correct_to_incorrect",
            "incorrect_to_correct",
            "incorrect_to_incorrect",
        )
    ] == [2, 1, 1, 1]
    assert result["paired_score_change_mean"] == pytest.approx(
        (rewrite - original).mean()
    )
    assert result["paired_score_change_median"] == pytest.approx(-0.01)
    assert result["paired_score_decreases"] == 3
    assert not {"f1", "precision", "roc_auc", "average_precision"} & result.keys()


def test_paired_metrics_detects_absolute_recall_drop_and_invalid_pairs() -> None:
    result = paired_metrics(np.array([0.5, 1.0]), np.array([0.49, 0.9]))
    assert result["recall_change_pp"] == -50

    with pytest.raises(ValueError, match="одинаковые"):
        paired_metrics(np.array([0.5]), np.array([0.3, 0.5]))
    with pytest.raises(ValueError, match="конечными"):
        paired_metrics(np.array([0.5]), np.array([np.nan]))
