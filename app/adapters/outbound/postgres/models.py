"""SQLAlchemy tables (AGENTS.md section 7). Alembic migrations are the source of truth."""

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JsonB = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class TrainingFileRow(Base):
    __tablename__ = "training_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    rows: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_inserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_duplicated: Mapped[int] = mapped_column(Integer, nullable=False, default=0,
                                                 server_default="0")
    rows_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    uploaded_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


# A real round: a CSV row, or a prediction whose real amount a person validated.
UPLOAD, PREDICTION = "upload", "prediction"


class FundingRoundRow(Base):
    """One table for CSV rows and predictions (final exam S3).

    CSV columns without `news_excerpt` (never stored: it leaks the target). `amount_usd`
    is the real result (`resultado_real`) and `predicted_amount_usd` the AI result
    (`resultado_prediccion`): a CSV row has only the real one; a prediction has the AI
    result and gets the real one when a person validates it.
    """

    __tablename__ = "funding_rounds"
    __table_args__ = (
        Index("ix_funding_rounds_company_domain_announced_date", "company_domain",
              "announced_date"),
        # hash_fila: the same CSV row is stored once, even without a round_id.
        Index("uq_funding_rounds_row_hash", "row_hash", unique=True),
        Index("ix_funding_rounds_origin_user_id_created_at", "origin", "user_id",
              "created_at"),
        CheckConstraint("origin IN ('upload', 'prediction')", name="ck_funding_rounds_origin"),
        CheckConstraint(
            "origin = 'upload' OR (predicted_amount_usd IS NOT NULL AND predicted_log10 IS NOT "
            "NULL AND user_id IS NOT NULL AND model_version_id IS NOT NULL AND "
            "prediction_input IS NOT NULL)",
            name="ck_funding_rounds_prediction_fields",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    round_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    announced_date: Mapped[date] = mapped_column(Date, nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    company_name: Mapped[str | None] = mapped_column(String(255))
    company_domain: Mapped[str] = mapped_column(String(255), nullable=False)
    country: Mapped[str | None] = mapped_column(String(100))
    city: Mapped[str | None] = mapped_column(String(100))
    sector: Mapped[str | None] = mapped_column(String(100))
    founded_year: Mapped[int] = mapped_column(Integer, nullable=False)
    stage: Mapped[str] = mapped_column(String(50), nullable=False)
    amount_usd: Mapped[float | None] = mapped_column(Float)
    amount_status: Mapped[str] = mapped_column(String(32), nullable=False)
    lead_investor: Mapped[str | None] = mapped_column(String(255))
    investor_count: Mapped[int | None] = mapped_column(Integer)
    news_mentions: Mapped[int | None] = mapped_column(Integer)
    news_source: Mapped[str | None] = mapped_column(String(255))
    news_url: Mapped[str | None] = mapped_column(String(2048))
    fliar_profile_url: Mapped[str | None] = mapped_column(String(2048))
    training_file_id: Mapped[int | None] = mapped_column(ForeignKey("training_files.id"))
    row_hash: Mapped[str | None] = mapped_column(String(64))
    origin: Mapped[str] = mapped_column(String(16), nullable=False, default=UPLOAD,
                                        server_default=UPLOAD)
    predicted_amount_usd: Mapped[float | None] = mapped_column(Float)
    predicted_log10: Mapped[float | None] = mapped_column(Float)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    # The request exactly as sent (with prev_rounds / prev_amount_usd), for the history.
    prediction_input: Mapped[dict[str, Any] | None] = mapped_column(JsonB)
    validated_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    validated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ModelVersionRow(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        # At most one active model version at a time.
        Index(
            "uq_model_versions_single_active",
            "is_active",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    mae_log: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    rmse_log: Mapped[float] = mapped_column(Float, nullable=False)
    mdape: Mapped[float] = mapped_column(Float, nullable=False)
    coverage: Mapped[float] = mapped_column(Float, nullable=False)
    n_train: Mapped[int] = mapped_column(Integer, nullable=False)
    n_test: Mapped[int] = mapped_column(Integer, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JsonB, nullable=False, default=dict)
    training_file_id: Mapped[int | None] = mapped_column(
        ForeignKey("training_files.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
