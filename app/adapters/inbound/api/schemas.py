"""HTTP request and response models (AGENTS.md sections 3 and 6)."""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    id: int
    email: str
    role: str
    created_at: datetime | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# A prediction is stored as a funding_rounds row: these limits match its columns, so a value
# the table cannot hold is a 422 instead of a failed INSERT.
_DB_INT = {"ge": -(2**31), "le": 2**31 - 1}


class PredictRequest(BaseModel):
    """What the client sends; the API derives the 14 model columns from it.

    The prediction is stored as a new row of `funding_rounds`, so the round date and the
    company are required. Unknown fields (for example `news_excerpt`) are ignored and
    never stored.
    """

    year: int = Field(examples=[2025], **_DB_INT)
    announced_date: date = Field(examples=["2025-03-14"],
                                 description="Round date; its year must equal `year`")
    founded_year: int = Field(examples=[2021], **_DB_INT)
    stage: str = Field(examples=["Seed"], max_length=50)
    sector: str = Field(examples=["Fintech"], max_length=100)
    country: str = Field(examples=["United States"], max_length=100)
    company_domain: str = Field(examples=["acme.io"], max_length=255,
                                description="Company web domain; it links the company history")
    city: str | None = Field(default=None, examples=["New York"], max_length=100)
    investor_count: int | None = Field(default=None, examples=[3], **_DB_INT)
    lead_investor: str | None = Field(default=None, examples=["Y Combinator"], max_length=255)
    news_mentions: int | None = Field(default=None, examples=[2], **_DB_INT)
    news_source: str | None = Field(default=None, examples=["techcrunch.com"], max_length=255)
    prev_rounds: int | None = Field(default=None, examples=[1])
    prev_amount_usd: float | None = Field(default=None, examples=[1500000])


class CategoryWarningSchema(BaseModel):
    code: str = Field(description="`unknown_category`: the value is treated as unknown")
    field: str
    value: str


class PredictResponse(BaseModel):
    prediction_id: int
    estimated_amount_usd: float
    estimated_log10: float
    range_usd: tuple[float, float]
    model_version: int
    warning: str | None = None
    warnings: list[CategoryWarningSchema] = Field(
        default_factory=list,
        description="One entry per categorical value the model does not know")


class PredictionItem(BaseModel):
    id: int
    user_id: int
    model_version_id: int
    input: PredictRequest
    estimated_amount_usd: float = Field(description="AI result (`resultado_prediccion`)")
    estimated_log10: float
    actual_amount_usd: float | None = Field(
        default=None, description="Real amount entered by a person (`resultado_real`); "
                                  "only validated predictions are used to retrain")
    validated_at: datetime | None = None
    created_at: datetime | None = None


class ActualAmountRequest(BaseModel):
    actual_amount_usd: float = Field(examples=[1750000],
                                     description="Real round amount in USD, greater than 0")


class PredictionPage(BaseModel):
    items: list[PredictionItem]
    total: int
    page: int
    size: int


class MetricsSchema(BaseModel):
    mae_log: float
    r2: float
    rmse_log: float
    mdape: float
    coverage: float


class ModelVersionResponse(BaseModel):
    version: int
    is_active: bool
    metrics: MetricsSchema
    n_train: int
    n_test: int
    params: dict[str, Any]
    training_file_id: int | None = None
    created_at: datetime | None = None


class MetricsResponse(BaseModel):
    active: ModelVersionResponse | None
    versions: list[ModelVersionResponse]


class TrainingFileResponse(BaseModel):
    """Every row sent is counted once: rows = rows_inserted + rows_duplicated + rows_rejected."""

    id: int
    filename: str
    rows: int = Field(description="Rows sent in the file")
    rows_inserted: int = Field(description="New, valid rows stored in funding_rounds")
    rows_duplicated: int = Field(
        description="Valid rows not stored: already in funding_rounds or repeated in the file")
    rows_rejected: int = Field(description="Invalid rows, not stored")
    status: str


class RetrainResponse(BaseModel):
    version: int
    activated: bool
    metrics: MetricsSchema
    n_train: int
    n_test: int
    message: str | None = None


class OptionsResponse(BaseModel):
    """Vocabulary of the ACTIVE model (sorted, case-sensitive); send values as they are.
    Any other text is treated as unknown (average estimate) and reported in `warnings`."""

    stages: list[str]
    sectors: list[str]
    countries: list[str]
    cities_by_country: dict[str, list[str]]
    lead_investors: list[str]
    news_sources: list[str]
    model_version: int


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    detail: str
