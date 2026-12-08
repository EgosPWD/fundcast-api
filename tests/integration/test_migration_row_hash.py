"""Migration 0002 hashes the rows already stored, so later uploads detect them as duplicates."""

import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from app.domain.entities import FundingRound

DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")
ROOT = Path(__file__).resolve().parents[2]
INSERT = text(
    "INSERT INTO funding_rounds (round_id, announced_date, year, company_domain, founded_year, "
    "stage, amount_usd, amount_status) VALUES (:round_id, :announced_date, 2024, 'acme.io', "
    "2020, 'Seed', 1000000, 'verified')"
)


def alembic(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "alembic", *args], cwd=ROOT, check=True,
                   env={**os.environ, "DATABASE_URL": DATABASE_URL}, capture_output=True)


def stored(round_id: str | None) -> FundingRound:
    return FundingRound(round_id=round_id, announced_date=date(2024, 1, 1), year=2024,
                        company_domain="acme.io", founded_year=2020, stage="Seed",
                        amount_usd=1_000_000.0, amount_status="verified")


def test_upgrade_hashes_existing_rows_and_keeps_only_the_first_copy_hashed():
    alembic("upgrade", "head")
    engine = create_engine(DATABASE_URL)
    try:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE predictions, model_versions, funding_rounds, "
                              "training_files, users RESTART IDENTITY CASCADE"))
        alembic("downgrade", "0001")
        with engine.begin() as conn:
            for round_id in ("r1", None, None):
                conn.execute(INSERT, {"round_id": round_id, "announced_date": date(2024, 1, 1)})

        alembic("upgrade", "head")

        with engine.connect() as conn:
            hashes = conn.execute(text(
                "SELECT row_hash FROM funding_rounds ORDER BY id")).scalars().all()
            duplicated = conn.execute(text(
                "SELECT rows_duplicated FROM training_files")).scalars().all()
        assert hashes == [stored("r1").row_hash(), stored(None).row_hash(), None]
        assert duplicated == []
    finally:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE funding_rounds RESTART IDENTITY CASCADE"))
        engine.dispose()
