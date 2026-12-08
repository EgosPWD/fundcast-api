from typing import Protocol

from app.domain.entities import Page, Prediction


class PredictionRepository(Protocol):
    def add(self, prediction: Prediction) -> Prediction:
        """Persist and return the prediction with its id and created_at."""
        ...

    def get(self, prediction_id: int) -> Prediction | None: ...

    def set_actual(self, prediction_id: int, actual_amount_usd: float,
                   validated_by: int) -> Prediction:
        """Store the real amount a person entered; from then on the row is a real round
        (training data and company history). Returns the updated prediction."""
        ...

    def list(self, user_id: int | None, page: int, size: int) -> Page[Prediction]:
        """List predictions, newest first. user_id=None lists every user's."""
        ...
