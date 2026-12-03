"""Чтение утверждённых Train, Validation и Test для обучения и оценки."""

import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

from hybrid_scam_detection.data.constants import (
    CLASS_LABELS,
    COMMIT_HASH,
    DATASET_ID,
    SHA256,
)
from hybrid_scam_detection.data.reader import DatasetReadError
from hybrid_scam_detection.data.schemas import PARTITION_COLUMNS

TARGET_VALUES = {str(label): label for label in CLASS_LABELS.values()}


@dataclass(frozen=True)
class Partition:
    """Тексты, метки, категории и идентификаторы для проверки пересечений."""

    texts: tuple[str, ...]
    targets: tuple[int, ...]
    message_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    categories: tuple[str, ...]
    table_sha256: str


@dataclass(frozen=True)
class TrainingData:
    """Обучающая и валидационная выборки одного снимка."""

    revision: str
    manifest_sha256: str
    train: Partition
    validation: Partition


def _read_partition(path: Path, expected_sha256: str) -> Partition:
    """Проверяет и читает CSV без изменения исходных текстов."""
    if path.is_symlink():
        raise DatasetReadError(f"Ожидается обычный файл {path.name}.")

    try:
        contents = path.read_bytes()
        if sha256(contents).hexdigest() != expected_sha256:
            raise DatasetReadError(f"Контрольная сумма {path.name} не совпадает.")

        texts: list[str] = []
        targets: list[int] = []
        categories: list[str] = []
        message_ids: list[str] = []
        group_ids: list[str] = []
        seen_message_ids: set[str] = set()
        with StringIO(contents.decode("utf-8"), newline="") as stream:
            records = csv.reader(stream, strict=True)
            if tuple(next(records, ())) != PARTITION_COLUMNS:
                raise DatasetReadError(f"Некорректная схема {path.name}.")

            for number, row in enumerate(records, start=2):
                if len(row) != len(PARTITION_COLUMNS):
                    raise DatasetReadError(
                        f"{path.name}, запись {number} — неверная схема."
                    )

                message_id, text, target, category, group_id = row
                if (
                    not text.strip()
                    or target not in TARGET_VALUES
                    or not message_id.strip()
                    or not group_id.strip()
                ):
                    raise DatasetReadError(
                        f"{path.name}, запись {number} — неверные данные."
                    )

                if message_id in seen_message_ids:
                    raise DatasetReadError(
                        f"{path.name} содержит повторяющийся message_id."
                    )

                texts.append(text)
                targets.append(TARGET_VALUES[target])
                categories.append(category)
                message_ids.append(message_id)
                group_ids.append(group_id)
                seen_message_ids.add(message_id)
    except (OSError, UnicodeError, csv.Error):
        raise DatasetReadError(f"Не удалось прочитать {path.name}.") from None

    if not texts:
        raise DatasetReadError(f"{path.name} не содержит сообщений.")

    return Partition(
        tuple(texts),
        tuple(targets),
        tuple(message_ids),
        tuple(group_ids),
        tuple(categories),
        expected_sha256,
    )


def read_training_data(manifest_path: Path) -> TrainingData:
    """Проверяет manifest и загружает только Train и Validation."""
    try:
        contents = manifest_path.read_bytes()
        manifest = json.loads(contents.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DatasetReadError("Не удалось прочитать manifest разбиения.") from None

    if not isinstance(manifest, dict) or manifest.get("dataset_id") != DATASET_ID:
        raise DatasetReadError("Некорректный идентификатор датасета в manifest.")

    revision = manifest.get("revision")
    if not isinstance(revision, str) or COMMIT_HASH.fullmatch(revision) is None:
        raise DatasetReadError("Некорректная ревизия в manifest разбиения.")

    hashes = manifest.get("table_sha256")
    filenames = ("train.csv", "validation.csv")
    if not isinstance(hashes, dict) or any(
        not isinstance(hashes.get(name), str) or SHA256.fullmatch(hashes[name]) is None
        for name in filenames
    ):
        raise DatasetReadError("Manifest должен содержать SHA-256 Train и Validation.")

    train, validation = (
        _read_partition(manifest_path.parent / name, hashes[name]) for name in filenames
    )

    if not set(train.message_ids).isdisjoint(validation.message_ids):
        raise DatasetReadError("Train и Validation пересекаются по message_id.")

    if not set(train.group_ids).isdisjoint(validation.group_ids):
        raise DatasetReadError("Train и Validation пересекаются по group_id.")

    return TrainingData(revision, sha256(contents).hexdigest(), train, validation)


def read_test_partition(
    manifest_path: Path, data: TrainingData
) -> tuple[Partition, str]:
    """Читает Test и возвращает закреплённую контрольную сумму его переформулировок."""
    contents = manifest_path.read_bytes()
    if sha256(contents).hexdigest() != data.manifest_sha256:
        raise DatasetReadError("Manifest разбиения изменился после проверки.")
    hashes = json.loads(contents)["table_sha256"]
    if any(
        not isinstance(hashes.get(name), str) or SHA256.fullmatch(hashes[name]) is None
        for name in ("test.csv", "test_rewrites.csv")
    ):
        raise DatasetReadError(
            "Manifest должен содержать SHA-256 Test и Test Rewrites."
        )

    test = _read_partition(manifest_path.parent / "test.csv", hashes["test.csv"])
    for earlier in (data.train, data.validation):
        if not set(test.message_ids).isdisjoint(earlier.message_ids) or not set(
            test.group_ids
        ).isdisjoint(earlier.group_ids):
            raise DatasetReadError("Test пересекается с Train или Validation.")
    return test, hashes["test_rewrites.csv"]
