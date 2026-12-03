"""Подключение Alembic к PostgreSQL с настройками приложения."""

from sqlalchemy import Connection

from alembic import context
from hybrid_scam_detection.api.config import APISettings
from hybrid_scam_detection.api.database import create_database_engine
from hybrid_scam_detection.api.models import Base


def migrate(connection: Connection) -> None:
    """Применяет миграции через открытое соединение."""
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    """Использует настройки окружения или соединение вызывающей стороны."""
    connection = context.config.attributes.get("connection")
    if connection is not None:
        migrate(connection)
        return

    engine = create_database_engine(APISettings())
    try:
        with engine.connect() as connection:
            migrate(connection)
    finally:
        engine.dispose()


if context.is_offline_mode():
    context.configure(
        dialect_name="postgresql", target_metadata=Base.metadata, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    run_online()
