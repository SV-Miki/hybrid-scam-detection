"""Ресурсы синхронного PostgreSQL и проверка подключения."""

from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from hybrid_scam_detection.api.config import APISettings


def create_database_engine(settings: APISettings) -> Engine:
    """Создаёт ограниченный пул с ленивым подключением к PostgreSQL."""
    url = URL.create(
        "postgresql+psycopg",
        username=settings.db_user,
        password=settings.db_password.get_secret_value(),
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=0,
        pool_timeout=3,
        connect_args={"connect_timeout": 3, "options": "-c timezone=UTC"},
        echo=False,
        hide_parameters=True,
    )


def database_ready(engine: Engine) -> bool:
    """Проверяет ответ PostgreSQL и освобождает соединение."""
    try:
        with engine.connect() as connection:
            return connection.scalar(text("SELECT 1")) == 1
    except SQLAlchemyError:
        return False


def is_database_unavailable(error: SQLAlchemyError) -> bool:
    """Распознаёт ошибки подключения, остановку сервера и исчерпание пула."""
    if isinstance(error, SQLAlchemyTimeoutError):
        return True
    if not isinstance(error, DBAPIError):
        return False
    if error.connection_invalidated:
        return True
    sqlstate = getattr(error.orig, "sqlstate", None)
    if sqlstate is None:
        return isinstance(error, OperationalError)
    return sqlstate.startswith(("08", "28")) or sqlstate in {
        "3D000",  # База ещё не создана.
        "53300",
        "57P01",
        "57P02",
        "57P03",
    }
