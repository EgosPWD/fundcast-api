"""one table for CSV rows and predictions: AI result and real result in funding_rounds

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-08

The `predictions` table is dropped. Its rows cannot become funding_rounds rows: they
have no announced_date and company_domain was optional, both required now.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")
PREDICTION_FIELDS = (
    "origin = 'upload' OR (predicted_amount_usd IS NOT NULL AND predicted_log10 IS NOT NULL "
    "AND user_id IS NOT NULL AND model_version_id IS NOT NULL AND prediction_input IS NOT NULL)"
)


def upgrade() -> None:
    op.add_column("funding_rounds", sa.Column("origin", sa.String(16), nullable=False,
                                              server_default="upload"))
    op.add_column("funding_rounds", sa.Column("predicted_amount_usd", sa.Float()))
    op.add_column("funding_rounds", sa.Column("predicted_log10", sa.Float()))
    op.add_column("funding_rounds", sa.Column("user_id", sa.Integer(),
                                              sa.ForeignKey("users.id")))
    op.add_column("funding_rounds", sa.Column("model_version_id", sa.Integer(),
                                              sa.ForeignKey("model_versions.id")))
    op.add_column("funding_rounds", sa.Column("prediction_input", postgresql.JSONB()))
    op.add_column("funding_rounds", sa.Column("validated_by", sa.Integer(),
                                              sa.ForeignKey("users.id")))
    op.add_column("funding_rounds", sa.Column("validated_at", sa.DateTime(timezone=True)))
    op.create_check_constraint("ck_funding_rounds_origin", "funding_rounds",
                               "origin IN ('upload', 'prediction')")
    op.create_check_constraint("ck_funding_rounds_prediction_fields", "funding_rounds",
                               PREDICTION_FIELDS)
    op.create_index("ix_funding_rounds_origin_user_id_created_at", "funding_rounds",
                    ["origin", "user_id", "created_at"])
    op.drop_index("ix_predictions_user_id_created_at", table_name="predictions")
    op.drop_table("predictions")


def downgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("model_version_id", sa.Integer(), sa.ForeignKey("model_versions.id"),
                  nullable=False),
        sa.Column("input", postgresql.JSONB(), nullable=False),
        sa.Column("estimated_amount_usd", sa.Float(), nullable=False),
        sa.Column("estimated_log10", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=NOW),
    )
    op.create_index("ix_predictions_user_id_created_at", "predictions",
                    ["user_id", "created_at"])
    op.execute("DELETE FROM funding_rounds WHERE origin = 'prediction'")
    op.drop_index("ix_funding_rounds_origin_user_id_created_at", table_name="funding_rounds")
    op.drop_constraint("ck_funding_rounds_prediction_fields", "funding_rounds", type_="check")
    op.drop_constraint("ck_funding_rounds_origin", "funding_rounds", type_="check")
    for column in ("validated_at", "validated_by", "prediction_input", "model_version_id",
                   "user_id", "predicted_log10", "predicted_amount_usd", "origin"):
        op.drop_column("funding_rounds", column)
