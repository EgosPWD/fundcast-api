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
        session.execute(text("TRUNCATE model_versions, funding_rounds, "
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


def prediction_input(**overrides) -> FundingRoundInput:
    from datetime import date

    data = dict(year=2025, announced_date=date(2025, 6, 1), founded_year=2021, stage="Seed",
                sector="Fintech", country="Chile", company_domain="acme.io")
    data.update(overrides)
    return FundingRoundInput(**data)


class TestPredictionRepository:
    def test_round_trip_and_filtered_pagination(self, session_factory, users, models):
        predictions = SqlAlchemyPredictionRepository(session_factory)
        ana = users.add(User(email="ana@mail.com", password_hash="h"))
        bob = users.add(User(email="bob@mail.com", password_hash="h"))
        version = models.add(new_version(1, active=True))
        round_input = prediction_input(prev_amount_usd=1e6)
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
        round_input = prediction_input()
        saved = predictions.add(Prediction(user_id=ana.id, model_version_id=version.id,
                                           input=round_input, estimated_amount_usd=1e6,
                                           estimated_log10=6.0))
        with session_factory.begin() as session:
            session.execute(text("UPDATE funding_rounds SET prediction_input = jsonb_set("
                                 "prediction_input, '{founded_year}', '2030') WHERE id = :id"),
                            {"id": saved.id})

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


class TestSingleTable:
    """Final exam S3/S5: CSV rows and predictions live in funding_rounds; only real values
    (CSV rows and human-validated predictions) reach training and company history."""

    @pytest.fixture
    def setup(self, session_factory, users, models):
        rounds = SqlAlchemyFundingRoundRepository(session_factory)
        predictions = SqlAlchemyPredictionRepository(session_factory)
        ana = users.add(User(email="ana@mail.com", password_hash="h"))
        version = models.add(new_version(1, active=True))
        rounds.add_many([funding_round("r1", month=1), funding_round("r2", amount=None,
                                                                     amount_status="failed_check")])

        def predict(domain="acme.io", estimated=2e6, **extra):
            return predictions.add(Prediction(
                user_id=ana.id, model_version_id=version.id,
                input=prediction_input(company_domain=domain, year=2024,
                                       announced_date=__import__("datetime").date(2024, 9, 1),
                                       **extra),
                estimated_amount_usd=estimated, estimated_log10=6.3))

        return rounds, predictions, predict, ana, session_factory

    def test_concurrent_corrections_keep_each_amount_with_its_validator(self, setup, users):
        # CodeRabbit #19: without a row lock, set_actual reads validated_by before another
        # correction commits; the ORM then skips that "unchanged" column and the row ends
        # with one user's amount and the other user's validated_by.
        import threading
        _, predictions, predict, ana, sessions = setup
        admin = users.add(User(email="admin@mail.com", password_hash="h", role=Role.ADMIN))
        saved = predict()
        predictions.set_actual(saved.id, 1000.0, validated_by=ana.id)
        done = threading.Event()

        def ana_corrects():
            predictions.set_actual(saved.id, 3000.0, validated_by=ana.id)
            done.set()

        with sessions.begin() as admin_session:
            admin_session.execute(text(
                "UPDATE funding_rounds SET amount_usd = 2000, validated_by = :admin "
                "WHERE id = :id"), {"admin": admin.id, "id": saved.id})
            worker = threading.Thread(target=ana_corrects)
            worker.start()
            assert not done.wait(1.0)  # waits for the administrator's transaction
        worker.join(5)

        stored = predictions.get(saved.id)
        assert done.is_set()
        assert (stored.actual_amount_usd, stored.validated_by) == (3000.0, ana.id)

    def test_prediction_is_a_new_funding_rounds_row_with_the_ai_result_only(self, setup):
        rounds, predictions, predict, ana, sessions = setup

        saved = predict()

        with sessions() as session:
            row = session.execute(text(
                "SELECT origin, predicted_amount_usd, amount_usd, amount_status, user_id, "
                "company_domain, announced_date, row_hash FROM funding_rounds WHERE id = :id"),
                {"id": saved.id}).one()
            total = session.execute(text("SELECT count(*) FROM funding_rounds")).scalar_one()
        assert tuple(row)[:6] == ("prediction", 2e6, None, "pending", ana.id, "acme.io")
        assert row.announced_date.isoformat() == "2024-09-01" and row.row_hash is None
        assert total == 3
        csv_rows = {"r1": None, "r2": None}
        with sessions() as session:
            for round_id in csv_rows:
                csv_rows[round_id] = session.execute(text(
                    "SELECT origin, predicted_amount_usd FROM funding_rounds "
                    "WHERE round_id = :r"), {"r": round_id}).one()
        assert all(tuple(r) == ("upload", None) for r in csv_rows.values())

    def test_unvalidated_predictions_never_reach_training_history_or_options(self, setup):
        rounds, predictions, predict, ana, _ = setup
        predict(domain="acme.io")
        predict(domain="ghost.io")

        assert [r.round_id for r in rounds.list_all()] == ["r1", "r2"]
        assert rounds.count() == 2
        assert rounds.has_company("ghost.io") is False
        assert [r.round_id for r in rounds.history("acme.io", 2024)] == ["r1", "r2"]

    def test_validated_prediction_becomes_a_verified_training_row(self, setup):
        rounds, predictions, predict, ana, _ = setup
        first = predict(domain="ghost.io")
        predict(domain="acme.io")

        validated = predictions.set_actual(first.id, 1_750_000.0, validated_by=ana.id)

        assert (validated.actual_amount_usd, validated.validated_by) == (1_750_000.0, ana.id)
        assert validated.validated_at is not None
        assert validated.estimated_amount_usd == 2e6
        assert predictions.get(first.id) == validated
        training = rounds.list_all()
        assert [(r.round_id, r.company_domain) for r in training] == [
            ("r1", "acme.io"), ("r2", "acme.io"), (None, "ghost.io")]
        assert (training[2].amount_usd, training[2].amount_status) == (1_750_000.0, "verified")
        assert rounds.has_company("ghost.io") is True
        assert predictions.get(999) is None

    def test_form_cities_come_only_from_real_rounds(self, setup):
        rounds, predictions, predict, ana, _ = setup
        pending = predict(city="Gotham", country="Chile")

        assert ("Gotham", "Chile") not in rounds.city_countries()

        predictions.set_actual(pending.id, 1_000_000.0, validated_by=ana.id)

        assert ("Gotham", "Chile") in rounds.city_countries()

    def test_a_csv_row_is_never_reachable_as_a_prediction(self, setup):
        rounds, predictions, _, ana, _ = setup
        csv_row = rounds.list_all()[0]

        assert predictions.get(csv_row.id) is None
        with pytest.raises(LookupError):
            predictions.set_actual(csv_row.id, 1.0, validated_by=ana.id)
        assert rounds.list_all()[0].amount_usd == csv_row.amount_usd
