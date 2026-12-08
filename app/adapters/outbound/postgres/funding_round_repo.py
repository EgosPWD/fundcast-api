from dataclasses import asdict

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from app.adapters.outbound.postgres.models import UPLOAD, FundingRoundRow
from app.domain.entities import FundingRound

# 21 columns per row; chunks keep each INSERT far below PostgreSQL's 65,535 parameter limit.
CHUNK_SIZE = 1_000
_STORED_FIELDS = tuple(
    name for name in FundingRound.__dataclass_fields__ if name not in ("id", "created_at")
)
# Real rounds only: CSV rows, and predictions once a person entered their real amount.
# A prediction waiting for it never reaches training, history or the form options.
_REAL = or_(FundingRoundRow.origin == UPLOAD, FundingRoundRow.amount_usd.is_not(None))


def _to_domain(row: FundingRoundRow) -> FundingRound:
    return FundingRound(**{name: getattr(row, name) for name in _STORED_FIELDS},
                        id=row.id, created_at=row.created_at)


class SqlAlchemyFundingRoundRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    def add_many(self, rounds: list[FundingRound]) -> int:
        inserted = 0
        with self._sessions.begin() as session:
            for start in range(0, len(rounds), CHUNK_SIZE):
                values = [
                    {**{k: v for k, v in asdict(r).items() if k in _STORED_FIELDS},
                     "row_hash": r.row_hash()}
                    for r in rounds[start : start + CHUNK_SIZE]
                ]
                # Ids follow the VALUES order, so list_all() keeps the file order.
                # No conflict target: a repeated round_id or row_hash (stored or earlier in
                # the same statement) is skipped and not returned.
                statement = (
                    insert(FundingRoundRow)
                    .values(values)
                    .on_conflict_do_nothing()
                    .returning(FundingRoundRow.id)
                )
                inserted += len(session.execute(statement).all())
        return inserted

    def list_all(self) -> list[FundingRound]:
        with self._sessions() as session:
            rows = session.scalars(select(FundingRoundRow).where(_REAL)
                                   .order_by(FundingRoundRow.id))
            return [_to_domain(r) for r in rows]

    def count(self) -> int:
        with self._sessions() as session:
            return session.scalar(select(func.count()).select_from(FundingRoundRow)
                                  .where(_REAL)) or 0

    def has_company(self, company_domain: str) -> bool:
        query = select(FundingRoundRow.id).where(
            FundingRoundRow.company_domain == company_domain, _REAL
        ).limit(1)
        with self._sessions() as session:
            return session.scalar(query) is not None

    def city_countries(self) -> list[tuple[str, str]]:
        query = (select(FundingRoundRow.city, FundingRoundRow.country)
                 .where(FundingRoundRow.city.is_not(None), FundingRoundRow.country.is_not(None),
                        _REAL)
                 .distinct())
        with self._sessions() as session:
            return [(city, country) for city, country in session.execute(query)]

    def history(self, company_domain: str, up_to_year: int) -> list[FundingRound]:
        query = (
            select(FundingRoundRow)
            .where(FundingRoundRow.company_domain == company_domain,
                   FundingRoundRow.year <= up_to_year, _REAL)
            .order_by(FundingRoundRow.announced_date, FundingRoundRow.id)
        )
        with self._sessions() as session:
            return [_to_domain(r) for r in session.scalars(query)]
