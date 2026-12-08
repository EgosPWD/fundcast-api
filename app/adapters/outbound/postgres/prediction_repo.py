"""Predictions are rows of funding_rounds with origin = 'prediction' (final exam S3)."""

from dataclasses import asdict
from datetime import date
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.adapters.outbound.postgres.models import PREDICTION, FundingRoundRow
from app.domain.entities import FundingRoundInput, Page, Prediction

# Until a person enters the real amount the row is not a usable round; validating it
# makes it `verified`, the status training uses (AGENTS.md section 4).
PENDING, VERIFIED = "pending", "verified"


def _stored_input(row: FundingRoundRow) -> FundingRoundInput:
    data = dict(row.prediction_input or {})
    if isinstance(data.get("announced_date"), str):
        data["announced_date"] = date.fromisoformat(data["announced_date"])
    return FundingRoundInput.from_stored(data)


def _json_input(round_input: FundingRoundInput) -> dict[str, Any]:
    data = asdict(round_input)
    data["announced_date"] = round_input.announced_date.isoformat()
    return data


def _to_domain(row: FundingRoundRow) -> Prediction:
    if row.user_id is None or row.model_version_id is None:
        raise ValueError(f"funding_rounds row {row.id} is not a prediction")
    return Prediction(user_id=row.user_id, model_version_id=row.model_version_id,
                      input=_stored_input(row),
                      estimated_amount_usd=row.predicted_amount_usd or 0.0,
                      estimated_log10=row.predicted_log10 or 0.0,
                      actual_amount_usd=row.amount_usd, validated_by=row.validated_by,
                      validated_at=row.validated_at, id=row.id, created_at=row.created_at)


class SqlAlchemyPredictionRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    def add(self, prediction: Prediction) -> Prediction:
        given = prediction.input
        with self._sessions.begin() as session:
            row = FundingRoundRow(
                origin=PREDICTION,
                announced_date=given.announced_date, year=given.year,
                company_domain=given.company_domain, founded_year=given.founded_year,
                stage=given.stage, sector=given.sector, country=given.country,
                city=given.city, investor_count=given.investor_count,
                lead_investor=given.lead_investor, news_mentions=given.news_mentions,
                news_source=given.news_source,
                amount_usd=None, amount_status=PENDING,
                predicted_amount_usd=prediction.estimated_amount_usd,
                predicted_log10=prediction.estimated_log10,
                user_id=prediction.user_id, model_version_id=prediction.model_version_id,
                prediction_input=_json_input(given),
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return _to_domain(row)

    def get(self, prediction_id: int) -> Prediction | None:
        with self._sessions() as session:
            row = session.get(FundingRoundRow, prediction_id)
            return _to_domain(row) if row is not None and row.origin == PREDICTION else None

    def set_actual(self, prediction_id: int, actual_amount_usd: float,
                   validated_by: int) -> Prediction:
        with self._sessions.begin() as session:
            # Row lock: a concurrent correction waits, so amount and validated_by are
            # always written together by the same request.
            row = session.get(FundingRoundRow, prediction_id, with_for_update=True)
            if row is None or row.origin != PREDICTION:
                raise LookupError(f"prediction {prediction_id} does not exist")
            row.amount_usd = actual_amount_usd
            row.amount_status = VERIFIED
            row.validated_by = validated_by
            row.validated_at = func.now()
            session.flush()
            session.refresh(row)
            return _to_domain(row)

    def list(self, user_id: int | None, page: int, size: int) -> Page[Prediction]:
        query = select(FundingRoundRow).where(FundingRoundRow.origin == PREDICTION)
        count = (select(func.count()).select_from(FundingRoundRow)
                 .where(FundingRoundRow.origin == PREDICTION))
        if user_id is not None:
            query = query.where(FundingRoundRow.user_id == user_id)
            count = count.where(FundingRoundRow.user_id == user_id)
        query = (query.order_by(FundingRoundRow.created_at.desc(), FundingRoundRow.id.desc())
                 .offset((page - 1) * size).limit(size))
        with self._sessions() as session:
            items = [_to_domain(r) for r in session.scalars(query)]
            return Page(items=items, total=session.scalar(count) or 0, page=page, size=size)
