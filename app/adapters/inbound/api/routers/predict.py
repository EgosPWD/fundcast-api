from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from app.adapters.inbound.api import deps
from app.adapters.inbound.api.schemas import (
    ActualAmountRequest,
    CategoryWarningSchema,
    ErrorResponse,
    PredictionItem,
    PredictionPage,
    PredictRequest,
    PredictResponse,
)
from app.adapters.inbound.api.security import AnyUser
from app.adapters.inbound.api.use_case_ports import (
    ListPredictionsUseCase,
    PredictRoundUseCase,
    ValidatePredictionUseCase,
)
from app.domain.entities import FundingRoundInput, Prediction

router = APIRouter(tags=["predictions"])
AUTH_ERRORS = {401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}}


@router.post("/predict", response_model=PredictResponse,
             responses={**AUTH_ERRORS, 422: {"model": ErrorResponse},
                        503: {"model": ErrorResponse}})
def predict(body: PredictRequest, claims: AnyUser,
            predict_round: Annotated[PredictRoundUseCase, Depends(deps.predict_round)]):
    """Estimate the round amount in USD and store it as a new row of `funding_rounds`
    (AI result filled, real result empty until someone validates it)."""
    outcome = predict_round.execute(claims.user_id, FundingRoundInput(**body.model_dump()))
    estimate = outcome.estimate
    return PredictResponse(
        prediction_id=outcome.prediction.id,
        estimated_amount_usd=estimate.estimated_amount_usd,
        estimated_log10=estimate.estimated_log10,
        range_usd=estimate.range_usd,
        model_version=outcome.model_version,
        warning=estimate.warning,
        warnings=[CategoryWarningSchema(code=w.code, field=w.field, value=w.value)
                  for w in outcome.warnings],
    )


@router.get("/predictions", response_model=PredictionPage,
            responses={**AUTH_ERRORS, 422: {"model": ErrorResponse}})
def list_predictions(
    claims: AnyUser,
    list_use_case: Annotated[ListPredictionsUseCase, Depends(deps.list_predictions)],
    page: Annotated[int, Query(description="1-based page number")] = 1,
    size: Annotated[int, Query(description="items per page, 1-100")] = 20,
):
    """History, newest first: a `user` sees only their own predictions, an `admin` all."""
    result = list_use_case.execute(claims, page=page, size=size)
    return PredictionPage(items=[_item(p) for p in result.items],
                          total=result.total, page=result.page, size=result.size)


@router.patch("/predictions/{prediction_id}/actual", response_model=PredictionItem,
              responses={**AUTH_ERRORS, 404: {"model": ErrorResponse},
                         422: {"model": ErrorResponse}})
def fill_actual_amount(
    body: ActualAmountRequest,
    claims: AnyUser,
    validate: Annotated[ValidatePredictionUseCase, Depends(deps.validate_prediction)],
    prediction_id: Annotated[int, Path(description="id from POST /predict or GET /predictions")],
):
    """Store the real amount of a prediction, entered by hand. A `user` fills only their own
    predictions, an `admin` any. From then on the row is used to retrain."""
    return _item(validate.execute(claims, prediction_id, body.actual_amount_usd))


def _item(p: Prediction) -> PredictionItem:
    if p.id is None:
        raise ValueError("a stored prediction always has an id")
    return PredictionItem(
        id=p.id, user_id=p.user_id, model_version_id=p.model_version_id,
        input=PredictRequest(**asdict(p.input)),
        estimated_amount_usd=p.estimated_amount_usd, estimated_log10=p.estimated_log10,
        actual_amount_usd=p.actual_amount_usd, validated_at=p.validated_at,
        created_at=p.created_at,
    )
