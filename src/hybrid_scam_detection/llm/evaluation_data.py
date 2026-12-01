"""Проверка Validation и фиксация входов оценки LLM."""

import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

from hybrid_scam_detection.common.file_io import format_json
from hybrid_scam_detection.data.constants import DATASET_REVISION
from hybrid_scam_detection.data.schemas import TEST_REWRITE_COLUMNS
from hybrid_scam_detection.llm.config import SYSTEM_PROMPT, LLMConfig
from hybrid_scam_detection.llm.context import estimate_context_size
from hybrid_scam_detection.ml.dataset import TrainingData, read_training_data
from hybrid_scam_detection.ml.validation_rewrites import prepare_validation_rewrites

SPLIT_MANIFEST = Path("data/splits") / DATASET_REVISION / "manifest.json"
PREPARED_MANIFEST = Path("data/processed") / DATASET_REVISION / "manifest.json"
REWRITES_DIR = Path("artifacts/validation_rewrites") / DATASET_REVISION
CONTEXT_METHOD = (
    "UTF-8 bytes of message and system prompt, plus 512 template and "
    "256 generation tokens; conservative proxy, not exact tokenization."
)
REVIEW_RULE = {
    "n_per_subset": 6,
    "selection": "First two per stratum, then fill, in planned order.",
    "strata": ["shared error", "LLM-only error", "other successful classification"],
    "criteria": [
        "Whether red flags and explanation are supported by the supplied text.",
        "Whether the response distinguishes reporting from direct solicitation.",
        "Whether it avoids asserting sender authenticity from surface cues.",
        "Whether the explanation is concise and the flags nonredundant.",
    ],
}


@dataclass(frozen=True)
class EvaluationItem:
    """Один проверенный вход с локальным происхождением."""

    item_id: str
    original_id: str
    subset: str
    target: int
    category: str
    text: str

    def plan_entry(
        self, config: LLMConfig, *, system_prompt: str = SYSTEM_PROMPT
    ) -> dict[str, Any]:
        """Фиксирует строку плана без содержания сообщения."""
        estimate = estimate_context_size(self.text, system_prompt, config.num_predict)
        return {
            "item_id": self.item_id,
            "original_id": self.original_id,
            "subset": self.subset,
            "target": self.target,
            "category": self.category,
            "text_sha256": sha256(self.text.encode()).hexdigest(),
            "context_estimate": estimate,
            "blocked": estimate > config.num_ctx,
        }


def load_evaluation_data() -> tuple[TrainingData, list[EvaluationItem], dict[str, Any]]:
    """Сверяет утверждённые Validation и прямые переформулировки."""
    data = read_training_data(SPLIT_MANIFEST)
    pairs, provenance = prepare_validation_rewrites(
        data, SPLIT_MANIFEST, PREPARED_MANIFEST
    )
    manifest_bytes = (REWRITES_DIR / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if any(manifest.get(key) != value for key, value in provenance.items()):
        raise ValueError("Происхождение Validation Rewrites не совпадает.")
    name = "validation_rewrites.csv"
    contents = (REWRITES_DIR / name).read_bytes()
    rewrite_hash = sha256(contents).hexdigest()
    if rewrite_hash != manifest["output_sha256"][name]:
        raise ValueError("Контрольная сумма Validation Rewrites не совпадает.")

    validation = data.validation
    items = [
        EvaluationItem(mid, mid, "original", target, category, text)
        for mid, target, category, text in zip(
            validation.message_ids,
            validation.targets,
            validation.categories,
            validation.texts,
            strict=True,
        )
    ]
    with StringIO(contents.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != TEST_REWRITE_COLUMNS:
            raise ValueError("Неожиданная схема Validation Rewrites.")
        for row, pair in zip(reader, pairs, strict=True):
            i = pair.original_index
            original = items[i]
            expected = {
                "message_id": original.item_id,
                "rewrite_id": pair.rewrite_id,
                "text": pair.text,
                "target": str(original.target),
                "category": original.category,
                "group_id": validation.group_ids[i],
            }
            if row != expected or original.target != 1:
                raise ValueError("Не совпадает проверенная связь переформулировки.")
            items.append(
                EvaluationItem(
                    pair.rewrite_id,
                    original.item_id,
                    "rewrite",
                    1,
                    original.category,
                    pair.text,
                )
            )

    if len({item.item_id for item in items}) != len(items):
        raise ValueError("Дубликат идентификатора оценки.")
    return (
        data,
        items,
        {
            "revision": data.revision,
            "split_manifest_sha256": data.manifest_sha256,
            "validation_sha256": validation.table_sha256,
            "rewrites_sha256": rewrite_hash,
            "rewrites_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        },
    )


def freeze_plan(path: Path, plan: dict[str, Any]) -> None:
    """Публикует план атомарно и отвергает изменение при возобновлении."""
    contents = format_json(plan).encode()
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError("План отличается от зафиксированного.")
        return

    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(contents)
    temporary.replace(path)
