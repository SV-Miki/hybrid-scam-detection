"""Создаёт таблицу истории предсказаний."""

import sqlalchemy as sa

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Создаёт историю с инвариантами доменной схемы."""
    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("mode", sa.String(), nullable=False),
        sa.Column("label", sa.String(), nullable=False),
        sa.Column("label_source", sa.String(), nullable=False),
        sa.Column("ml_score", sa.Double(), nullable=True),
        sa.Column("llm_label", sa.String(), nullable=True),
        sa.Column("fallback_reason", sa.String(), nullable=True),
        sa.Column("latency_ms", sa.Double(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "mode IN ('ml', 'llm', 'hybrid')", name="ck_predictions_mode"
        ),
        sa.CheckConstraint(
            "label IN ('scam', 'non_scam')", name="ck_predictions_label"
        ),
        sa.CheckConstraint(
            "label_source IN ('ml', 'llm')", name="ck_predictions_source"
        ),
        sa.CheckConstraint(
            "mode = 'hybrid' OR mode = label_source", name="ck_predictions_mode_source"
        ),
        sa.CheckConstraint(
            "ml_score BETWEEN 0 AND 1", name="ck_predictions_score_range"
        ),
        sa.CheckConstraint(
            "(mode = 'llm') = (ml_score IS NULL)", name="ck_predictions_score_mode"
        ),
        sa.CheckConstraint(
            "(label_source = 'ml' AND llm_label IS NULL) OR "
            "(label_source = 'llm' AND llm_label IS NOT NULL AND llm_label = label)",
            name="ck_predictions_llm_label",
        ),
        sa.CheckConstraint(
            "fallback_reason IS NULL OR (mode = 'hybrid' AND label_source = 'ml' "
            "AND fallback_reason IN "
            "('context_limit', 'unavailable', 'timeout', 'invalid_response', 'busy'))",
            name="ck_predictions_fallback",
        ),
        sa.CheckConstraint(
            "latency_ms >= 0 AND latency_ms < CAST('Infinity' AS DOUBLE PRECISION)",
            name="ck_predictions_latency",
        ),
    )
    op.create_index(
        "ix_predictions_created_at_id",
        "predictions",
        [sa.text("created_at DESC"), sa.text("id DESC")],
    )


def downgrade() -> None:
    """Удаляет историю вместе с её индексом."""
    op.drop_table("predictions")
