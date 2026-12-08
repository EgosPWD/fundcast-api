"""Repository tests against a real PostgreSQL migrated with Alembic.

Run with TEST_DATABASE_URL pointing to a disposable database, for example:
TEST_DATABASE_URL=postgresql+psycopg://test:test@localhost:55432/startups_test
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.adapters.outbound.postgres.funding_round_repo import SqlAlchemyFundingRoundRepository
from app.adapters.outbound.postgres.model_repo import SqlAlchemyModelVersionRepository
from app.adapters.outbound.postgres.prediction_repo import SqlAlchemyPredictionRepository
from app.adapters.outbound.postgres.session import make_engine, make_session_factory
from app.adapters.outbound.postgres.training_file_repo import SqlAlchemyTrainingFileRepository
from app.adapters.outbound.postgres.user_repo import SqlAlchemyUserRepository
from app.domain.entities import (
    FundingRound,
    FundingRoundInput,
    ModelMetrics,
    ModelVersion,
    Prediction,
    Role,
    TrainingFile,
    TrainingFileStatus,
    User,
)
from app.domain.errors import EmailAlreadyRegisteredError

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def session_factory():
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True,
                   env={**os.environ, "DATABASE_URL": DATABASE_URL}, capture_output=True)
    engine = make_engine(DATABASE_URL)
    yield make_session_factory(engine)
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_tables(session_factory):
    with session_factory.begin() as session:
        session.execute(text("TRUNCATE predictions, model_versions, funding_rounds, "
                             "training_files, users RESTART IDENTITY CASCADE"))


@pytest.fixture
def users(session_factory):
    return SqlAlchemyUserRepository(session_factory)


@pytest.fixture
def models(session_factory):
    return SqlAlchemyModelVersionRepository(session_factory)


def metrics(mae_log=0.352) -> ModelMetrics:
    return ModelMetrics(mae_log=mae_log, r2=0.62, rmse_log=0.494, mdape=0.525, coverage=0.479)


def new_version(number: int, active: bool = False) -> ModelVersion:
    return ModelVersion(version=number, artifact_path=f"artifacts/model_v{number}.joblib",
                        metrics=metrics(), n_train=12_758, n_test=3_190,
                        params={"model__max_iter": 400}, is_active=active)


class TestUserRepository:
    def test_add_and_fetch_by_email_and_id(self, users):
        saved = users.add(User(email="ana@mail.com", password_hash="h", role=Role.ADMIN))

        assert saved.id is not None and saved.created_at is not None
        assert users.get_by_email("ana@mail.com") == saved
        assert users.get_by_id(saved.id) == saved
        assert users.get_by_email("ghost@mail.com") is None

    def test_duplicate_email_raises_the_domain_error(self, users):
        # Two concurrent sign-ups can both pass RegisterUser's lookup; the unique
        # constraint then decides, and it must surface as a 409, not a 500.
        users.add(User(email="ana@mail.com", password_hash="h"))

        with pytest.raises(EmailAlreadyRegisteredError):
            users.add(User(email="ana@mail.com", password_hash="h2"))

        assert users.get_by_email("ana@mail.com").password_hash == "h"


class TestModelVersionRepository:
    def test_activate_keeps_a_single_active_version(self, models):
        first = models.add(new_version(1, active=True))
        second = models.add(new_version(2))

        models.activate(second.id)

        assert models.get_active().id == second.id
        assert [v.version for v in models.list_all()] == [2, 1]
        assert [v.is_active for v in models.list_all()] == [True, False]
        assert models.next_version_number() == 3
        assert first.params == {"model__max_iter": 400}

    def test_database_rejects_two_active_versions(self, models):
        models.add(new_version(1, active=True))

        with pytest.raises(IntegrityError):
            models.add(new_version(2, active=True))

    def test_empty_repository(self, models):
        assert models.get_active() is None
        assert models.list_all() == []
        assert models.next_version_number() == 1


class TestTrainingFileRepository:
    def test_add_latest_and_status_update(self, session_factory, users):
        files = SqlAlchemyTrainingFileRepository(session_factory)
        admin = users.add(User(email="admin@mail.com", password_hash="h", role=Role.ADMIN))
        files.add(TrainingFile(filename="a.csv", stored_path="up/a.csv", rows=1,
                               uploaded_by=admin.id, status=TrainingFileStatus.LOADED))
        latest = files.add(TrainingFile(filename="b.csv", stored_path="up/b.csv", rows=2,
                                        uploaded_by=admin.id, status=TrainingFileStatus.LOADED))

        files.update_status(latest.id, TrainingFileStatus.FAILED)

        assert files.get_latest().id == latest.id
        assert files.get_by_id(latest.id).status is TrainingFileStatus.FAILED
        assert files.get_by_id(latest.id - 1).status is TrainingFileStatus.LOADED
        assert files.get_by_id(999) is None

    def test_latest_by_status_and_rows_inserted_update(self, session_factory, users):
        files = SqlAlchemyTrainingFileRepository(session_factory)
        admin = users.add(User(email="admin@mail.com", password_hash="h", role=Role.ADMIN))
        loaded = files.add(TrainingFile(filename="a.csv", stored_path="up/a.csv", rows=5,
                                        uploaded_by=admin.id, status=TrainingFileStatus.FAILED,
                                        rows_rejected=1))
        files.add(TrainingFile(filename="b.csv", stored_path="up/b.csv", rows=2,
                               uploaded_by=admin.id, status=TrainingFileStatus.FAILED))

        files.update_status(loaded.id, TrainingFileStatus.LOADED, rows_inserted=3,
                            rows_duplicated=1)

        stored = files.get_by_id(loaded.id)
        assert (stored.status, stored.rows, stored.rows_inserted, stored.rows_duplicated,
                stored.rows_rejected) == (TrainingFileStatus.LOADED, 5, 3, 1, 1)
        assert files.get_latest(TrainingFileStatus.LOADED).id == loaded.id
        assert files.get_latest().id == loaded.id + 1
        files.update_status(loaded.id, TrainingFileStatus.FAILED)
        kept = files.get_by_id(loaded.id)
        assert (kept.rows_inserted, kept.rows_duplicated) == (3, 1)
        assert files.get_latest(TrainingFileStatus.LOADED) is None


class TestPredictionRepository:
    def test_round_trip_and_filtered_pagination(self, session_factory, users, models):
        predictions = SqlAlchemyPredictionRepository(session_factory)
        ana = users.add(User(email="ana@mail.com", password_hash="h"))
        bob = users.add(User(email="bob@mail.com", password_hash="h"))
        version = models.add(new_version(1, active=True))
        round_input = FundingRoundInput(year=2025, founded_year=2021, stage="Seed",
                                        sector="Fintech", country="Chile", prev_amount_usd=1e6)
        for user in (ana, bob, ana, ana):
            predictions.add(Prediction(user_id=user.id, model_version_id=version.id,
                                       input=round_input, estimated_amount_usd=1e6,
                                       estimated_log10=6.0))

        first_page = predictions.list(user_id=ana.id, page=1, size=2)
        second_page = predictions.list(user_id=ana.id, page=2, size=2)

        assert first_page.total == 3
        assert len(first_page.items) == 2 and len(second_page.items) == 1
        assert {p.user_id for p in first_page.items + second_page.items} == {ana.id}
        assert first_page.items[0].id > first_page.items[1].id
        assert first_page.items[0].input == round_input
        assert predictions.list(user_id=None, page=1, size=10).total == 4

    def test_history_stays_readable_when_validation_rules_get_stricter(
        self, session_factory, users, models
    ):
        # A prediction stored before a rule existed (here: founded_year > year) must not
        # make the whole history fail: stored inputs are data, not new requests.
        predictions = SqlAlchemyPredictionRepository(session_factory)
        ana = users.add(User(email="ana@mail.com", password_hash="h"))
        version = models.add(new_version(1, active=True))
        round_input = FundingRoundInput(year=2025, founded_year=2021, stage="Seed",
                                        sector="Fintech", country="Chile")
        saved = predictions.add(Prediction(user_id=ana.id, model_version_id=version.id,
                                           input=round_input, estimated_amount_usd=1e6,
                                           estimated_log10=6.0))
        with session_factory.begin() as session:
            session.execute(text("UPDATE predictions SET input = jsonb_set(input, "
                                 "'{founded_year}', '2030') WHERE id = :id"), {"id": saved.id})

        (item,) = predictions.list(user_id=None, page=1, size=10).items

        assert item.input.founded_year == 2030 and item.input.year == 2025
        assert item.input.stage == "Seed" and item.input.city is None


def funding_round(round_id, domain="acme.io", year=2024, month=1, amount=1_000_000.0, **extra):
    from datetime import date

    data = dict(round_id=round_id, announced_date=date(year, month, 1), year=year,
                company_domain=domain, founded_year=2020, stage="Seed", amount_usd=amount,
                amount_status="verified", sector="Fintech", country="Chile")
    data.update(extra)
    return FundingRound(**data)


class TestFundingRoundRepository:
    def test_city_countries_are_distinct_pairs_without_nulls(self, session_factory):
        repo = SqlAlchemyFundingRoundRepository(session_factory)
        repo.add_many([
            funding_round("r1", country="Chile", city="Santiago"),
            funding_round("r2", country="Chile", city="Santiago"),
            funding_round("r3", country="Chile", city=None),
            funding_round("r4", country=None, city="Lima"),
            funding_round("r5", country="Peru", city="Lima"),
        ])

        assert sorted(repo.city_countries()) == [("Lima", "Peru"), ("Santiago", "Chile")]

    def test_add_many_keeps_file_order_and_skips_repeated_round_ids(self, session_factory):
        repo = SqlAlchemyFundingRoundRepository(session_factory)
        first = [funding_round("r3"), funding_round("r1"), funding_round(None),
                 funding_round("r2", lead_investor="YC", news_source="TechCrunch")]

        assert repo.add_many(first) == 4
        assert repo.add_many([funding_round("r1"), funding_round("r4"), funding_round(None),
                              funding_round(None, amount=2_000_000.0)]) == 2
        rows = repo.list_all()

        assert repo.count() == 6
        assert [r.round_id for r in rows] == ["r3", "r1", None, "r2", "r4", None]
        assert rows[5].amount_usd == 2_000_000.0
        assert [r.id for r in rows] == sorted(r.id for r in rows)
        assert rows[3].lead_investor == "YC" and rows[3].news_source == "TechCrunch"
        assert rows[0].announced_date.year == 2024

    def test_add_many_skips_rows_repeated_inside_the_same_batch(self, session_factory):
        repo = SqlAlchemyFundingRoundRepository(session_factory)

        inserted = repo.add_many([funding_round(None), funding_round("r1"), funding_round(None),
                                  funding_round("r1", amount=5.0)])

        assert inserted == 2
        assert [r.round_id for r in repo.list_all()] == [None, "r1"]

    def test_add_many_inserts_large_batches(self, session_factory):
        repo = SqlAlchemyFundingRoundRepository(session_factory)

        inserted = repo.add_many([funding_round(f"r{i}") for i in range(2_500)])

        assert inserted == repo.count() == 2_500

    def test_history_returns_company_rounds_up_to_year_in_date_order(self, session_factory,
                                                                     users):
        repo = SqlAlchemyFundingRoundRepository(session_factory)
        files = SqlAlchemyTrainingFileRepository(session_factory)
        admin = users.add(User(email="admin@mail.com", password_hash="h", role=Role.ADMIN))
        upload = files.add(TrainingFile(filename="a.csv", stored_path="up/a.csv", rows=1,
                                        uploaded_by=admin.id, status=TrainingFileStatus.LOADED))
        repo.add_many([
            funding_round("b", year=2023, month=6),
            funding_round("a", year=2023, month=2, training_file_id=upload.id),
            funding_round("future", year=2026),
            funding_round("other", domain="other.io", year=2022),
        ])

        history = repo.history("acme.io", up_to_year=2025)

        assert [r.round_id for r in history] == ["a", "b"]
        assert history[0].training_file_id == upload.id
        assert repo.history("missing.io", up_to_year=2025) == []
        assert repo.has_company("acme.io") is True
        assert repo.has_company("missing.io") is False
