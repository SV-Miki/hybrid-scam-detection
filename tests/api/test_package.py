from importlib import import_module


def test_package_is_importable() -> None:
    """Проверяет импорт установленного пакета."""
    assert import_module("hybrid_scam_detection").__file__ is not None
