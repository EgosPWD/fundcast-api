"""row hash for duplicate detection and duplicated-row counter per uploaded file

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import context, op
from app.domain.entities import ROW_HASH_FIELDS, FundingRound

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _backfill_row_hashes() -> None:
    """Hash the rows already stored, with the same function the API uses on upload.

    If the table already holds the same content twice, only the first row (lowest id)
    gets the hash: the unique index can be created and later uploads still match it.
    Offline (`--sql`) there are no rows to read: the generated script only adds columns.
    """
    if context.is_offline_mode():
        return
    bind = op.get_bind()
    columns = ", ".join(ROW_HASH_FIELDS)
    rows = bind.execute(sa.text(
        f"SELECT id, {columns} FROM funding_rounds ORDER BY id"  # noqa: S608
    )).mappings()
    seen: set[str] = set()
    updates: list[dict[str, object]] = []
    for row in rows:
        values = {name: row[name] for name in ROW_HASH_FIELDS}
        row_hash = FundingRound(**values).row_hash()
        if row_hash in seen:
            continue
        seen.add(row_hash)
        updates.append({"id": row["id"], "row_hash": row_hash})
    if updates:
        bind.execute(sa.text("UPDATE funding_rounds SET row_hash = :row_hash WHERE id = :id"),
                     updates)


def upgrade() -> None:
    op.add_column("training_files", sa.Column("rows_duplicated", sa.Integer(), nullable=False,
                                              server_default="0"))
    op.add_column("funding_rounds", sa.Column("row_hash", sa.String(64), nullable=True))
    _backfill_row_hashes()
    op.create_index("uq_funding_rounds_row_hash", "funding_rounds", ["row_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_funding_rounds_row_hash", table_name="funding_rounds")
    op.drop_column("funding_rounds", "row_hash")
    op.drop_column("training_files", "rows_duplicated")
