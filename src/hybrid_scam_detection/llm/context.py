"""Оценка заполнения контекста для рабочего и исследовательского инференса."""

CONTEXT_RESERVE = 512


def estimate_context_size(text: str, system_prompt: str, num_predict: int) -> int:
    """Считает байты UTF-8 и запас для шаблона чата и генерации."""
    return (
        len(text.encode()) + len(system_prompt.encode()) + CONTEXT_RESERVE + num_predict
    )
