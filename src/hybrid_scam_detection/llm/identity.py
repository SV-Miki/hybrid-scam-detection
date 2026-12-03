"""Подтверждение идентичности локальной Ollama без генерации."""

import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import httpx

from hybrid_scam_detection.llm.config import LLMConfig

MODEL_DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"


@dataclass(frozen=True)
class OllamaIdentity:
    """Данные Ollama, подтверждённые информационными запросами."""

    version: str | None = None
    model_present: bool | None = None
    digest: str | None = None
    template_sha256: str | None = None


def _read_object(
    client: httpx.Client,
    method: str,
    url: str,
    timeout: float,
    *,
    payload: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Читает информационный JSON Ollama, не раскрывая тело ошибки."""
    try:
        response = client.request(
            method, url, json=payload, timeout=timeout, follow_redirects=False
        )
        response.raise_for_status()
        value = response.json()
    except (httpx.HTTPError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def probe_ollama(
    client: httpx.Client, config: LLMConfig, *, timeout: float
) -> OllamaIdentity:
    """Читает версию, список моделей и шаблон установленной модели."""
    base = config.base_url.rstrip("/")
    version = _read_object(client, "GET", base + "/api/version", timeout).get("version")
    if not isinstance(version, str) or not re.fullmatch(
        r"\d+\.\d+\.\d+(?:[-+][\w.+-]{1,64})?", version, flags=re.ASCII
    ):
        return OllamaIdentity()

    models = _read_object(client, "GET", base + "/api/tags", timeout).get("models")
    if not isinstance(models, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("name"), str)
        for row in models
    ):
        return OllamaIdentity(version)
    matches = [row for row in models if row["name"] == config.model]
    if len(matches) != 1:
        return OllamaIdentity(version, model_present=bool(matches))

    digest = matches[0].get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return OllamaIdentity(version, model_present=True)

    template = _read_object(
        client, "POST", base + "/api/show", timeout, payload={"model": config.model}
    ).get("template")
    template_hash = None
    if isinstance(template, str) and template.strip():
        try:
            template_hash = sha256(template.encode()).hexdigest()
        except UnicodeEncodeError:
            # Ответ API не подтверждает корректный текст шаблона.
            pass
    return OllamaIdentity(version, True, digest, template_hash)
