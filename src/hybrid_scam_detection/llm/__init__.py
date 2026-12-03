"""Публичный интерфейс локального LLM-классификатора."""

from hybrid_scam_detection.llm.classifier import LLMClassifier, LLMError
from hybrid_scam_detection.llm.config import LLMConfig
from hybrid_scam_detection.llm.schemas import LLMClassification, LLMResult

__all__ = ["LLMClassification", "LLMClassifier", "LLMConfig", "LLMError", "LLMResult"]
