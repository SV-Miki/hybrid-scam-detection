FROM python:3.12-slim AS build

WORKDIR /app
ENV POETRY_VIRTUALENVS_IN_PROJECT=true

RUN python -m pip install --no-cache-dir poetry==2.2.1
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction

COPY src/ ./src/
RUN poetry build --format wheel --no-interaction \
    && .venv/bin/python -m pip install --no-deps --no-cache-dir dist/*.whl

FROM python:3.12-slim

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv ./.venv
COPY alembic.ini ./
COPY alembic/ ./alembic/

USER app
EXPOSE 8000
CMD ["uvicorn", "hybrid_scam_detection.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "65"]
