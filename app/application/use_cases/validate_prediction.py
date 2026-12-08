from app.application.ports.prediction_repo import PredictionRepository
from app.application.ports.token_service import TokenClaims
from app.domain.entities import Prediction, Role, check_actual_amount
from app.domain.errors import NotFoundError


class ValidatePrediction:
    """A person fills the real amount of a prediction by hand (final exam S4).

    A `user` validates only their own predictions, an `admin` any; someone else's
    prediction is reported as not found. A later value replaces the earlier one.
    """

    def __init__(self, predictions: PredictionRepository) -> None:
        self._predictions = predictions

    def execute(self, requester: TokenClaims, prediction_id: int,
                actual_amount_usd: float) -> Prediction:
        amount = check_actual_amount(actual_amount_usd)
        prediction = self._predictions.get(prediction_id)
        if prediction is None or (requester.role is not Role.ADMIN
                                  and prediction.user_id != requester.user_id):
            raise NotFoundError(f"Prediction {prediction_id} not found")
        return self._predictions.set_actual(prediction_id, amount, requester.user_id)
