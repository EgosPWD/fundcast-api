from dataclasses import dataclass, field
from typing import Protocol

from app.domain.entities import FundingRound


@dataclass(frozen=True, slots=True)
class ParsedRounds:
    """Rows of a training CSV ready for funding_rounds, in file order."""

    rounds: list[FundingRound] = field(default_factory=list)
    rejected: int = 0


class TrainingDataParser(Protocol):
    def parse(self, path: str) -> ParsedRounds:
        """Read a training CSV as data only (never executes its content).

        Raises InvalidTrainingFileError (HTTP 422) only for an unreadable file or missing
        required columns. Invalid rows are rejected one by one (counted, not returned): a
        missing or unreadable announced_date, a year that differs from it, a non-numeric,
        non-integer or non-finite number, a null founded_year, a negative company age or a
        missing company_domain / stage / amount_status. `news_excerpt` is dropped: it is
        never stored.
        """
        ...
