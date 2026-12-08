"""POST /predict, GET /predictions and GET /metrics with the real baseline model."""

import math

import pytest

from app.domain.entities import UNDISCLOSED_WARNING
from tests.integration.api.conftest import register_and_login

MINIMAL = {"year": 2025, "announced_date": "2025-03-14", "founded_year": 2021, "stage": "Seed",
           "sector": "Fintech", "country": "United States", "company_domain": "acme.io"}
CONTRACT_EXAMPLE = {**MINIMAL, "city": "New York", "investor_count": 3,
                    "lead_investor": "Y Combinator", "news_mentions": 2,
                    "news_source": "techcrunch.com", "prev_rounds": 1,
                    "prev_amount_usd": 1500000}
RESPONSE_FIELDS = {"prediction_id", "estimated_amount_usd", "estimated_log10", "range_usd",
                   "model_version", "warning", "warnings"}


def assert_valid_estimate(body: dict) -> None:
    assert set(body) == RESPONSE_FIELDS
    assert isinstance(body["prediction_id"], int)
    assert body["model_version"] == 1
    assert math.isfinite(body["estimated_log10"])
    assert body["estimated_amount_usd"] == pytest.approx(10 ** body["estimated_log10"])
    low, high = body["range_usd"]
    assert low == pytest.approx(body["estimated_amount_usd"] / 1.5)
    assert high == pytest.approx(body["estimated_amount_usd"] * 1.5)


def test_predict_with_the_contract_example(api, user_headers):
    response = api.client.post("/predict", json=CONTRACT_EXAMPLE, headers=user_headers)

    assert response.status_code == 200
    body = response.json()
    assert_valid_estimate(body)
    assert body["warning"] is None
    assert 3.0 <= body["estimated_log10"] <= 10.0


def test_predict_with_minimal_fields(api, user_headers):
    response = api.client.post("/predict", json=MINIMAL, headers=user_headers)

    assert response.status_code == 200
    assert_valid_estimate(response.json())


def test_predict_with_explicit_nulls(api, user_headers):
    payload = {**MINIMAL, "city": None, "investor_count": None, "lead_investor": None,
               "news_mentions": None, "news_source": None,
               "prev_rounds": None, "prev_amount_usd": None}

    response = api.client.post("/predict", json=payload, headers=user_headers)

    assert response.status_code == 200
    assert_valid_estimate(response.json())


def test_unknown_categories_do_not_break(api, user_headers):
    payload = {**MINIMAL, "stage": "Series Z", "sector": "Quantum Bakery", "country": "Atlantis",
               "city": "Nowhere", "lead_investor": "Nobody Capital", "news_source": "Blog"}

    response = api.client.post("/predict", json=payload, headers=user_headers)

    assert response.status_code == 200
    assert_valid_estimate(response.json())


def test_undisclosed_stage_returns_the_warning(api, user_headers):
    response = api.client.post("/predict", json={**MINIMAL, "stage": "Undisclosed"},
                               headers=user_headers)

    assert response.status_code == 200
    assert response.json()["warning"] == UNDISCLOSED_WARNING


@pytest.mark.parametrize("missing", ["year", "announced_date", "founded_year", "stage",
                                     "sector", "country", "company_domain"])
def test_predict_without_a_required_field_returns_422(api, user_headers, missing):
    payload = {k: v for k, v in MINIMAL.items() if k != missing}

    response = api.client.post("/predict", json=payload, headers=user_headers)

    assert response.status_code == 422
    assert list(response.json()) == ["detail"]
    assert missing in response.json()["detail"]


@pytest.mark.parametrize("override,message", [
    ({"stage": "   "}, "stage must not be empty"),
    ({"company_domain": "https://"}, "company_domain must not be empty"),
    ({"announced_date": "2024-12-31"}, "announced_date must be in the same year as year"),
    ({"prev_amount_usd": 0}, "prev_amount_usd must be greater than 0"),
    ({"prev_rounds": -1}, "prev_rounds must be greater than or equal to 0"),
    ({"year": 2024, "announced_date": "2024-05-01", "founded_year": 2025},
     "founded_year must not be later than year (company_age would be negative)"),
])
def test_predict_with_a_domain_rule_violation_returns_422(api, user_headers, override, message):
    response = api.client.post("/predict", json={**MINIMAL, **override}, headers=user_headers)

    assert response.status_code == 422
    assert response.json() == {"detail": message}


def test_predict_with_a_wrong_type_returns_422(api, user_headers):
    response = api.client.post("/predict", json={**MINIMAL, "year": "next year"},
                               headers=user_headers)

    assert response.status_code == 422
    assert list(response.json()) == ["detail"]
    assert "year" in response.json()["detail"]


@pytest.mark.parametrize("field, value", [
    ("sector", "x" * 101), ("country", "x" * 101), ("city", "x" * 101), ("stage", "x" * 51),
    ("company_domain", "a" * 253 + ".io"), ("lead_investor", "x" * 256),
    ("news_source", "x" * 256), ("year", 2**31), ("founded_year", -(2**31) - 1),
    ("investor_count", 2**31), ("news_mentions", 2**31),
])
def test_predict_with_a_value_the_table_cannot_store_returns_422(api, user_headers, field,
                                                                 value):
    # The prediction is a funding_rounds row: a value over the column limit must be a 422,
    # not a failed INSERT (500).
    response = api.client.post("/predict", json={**CONTRACT_EXAMPLE, field: value},
                               headers=user_headers)
    history = api.client.get("/predictions", headers=user_headers).json()

    assert response.status_code == 422
    assert field in response.json()["detail"]
    assert history["total"] == 0


def test_predict_accepts_values_at_the_column_limits(api, user_headers):
    body = {**CONTRACT_EXAMPLE, "sector": "x" * 100, "city": "y" * 100, "stage": "z" * 50,
            "lead_investor": "w" * 255, "investor_count": 2**31 - 1}

    response = api.client.post("/predict", json=body, headers=user_headers)

    assert response.status_code == 200


def test_predict_without_an_active_model_returns_503(api, user_headers):
    for version in api.models.versions.values():
        version.is_active = False

    response = api.client.post("/predict", json=MINIMAL, headers=user_headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "No active model version"}


def test_predict_never_stores_news_excerpt(api, user_headers):
    payload = {**MINIMAL, "news_excerpt": "raised $5M in a seed round"}

    response = api.client.post("/predict", json=payload, headers=user_headers)

    assert response.status_code == 200
    stored = api.predictions.items[-1].input
    assert not hasattr(stored, "news_excerpt")


def test_history_is_filtered_per_user_and_admin_sees_all(api, user_headers, admin_headers):
    other_headers = register_and_login(api.client, "other@example.com")
    api.client.post("/predict", json=MINIMAL, headers=user_headers)
    api.client.post("/predict", json={**MINIMAL, "stage": "Series A"}, headers=user_headers)
    api.client.post("/predict", json=CONTRACT_EXAMPLE, headers=other_headers)

    mine = api.client.get("/predictions", headers=user_headers)
    theirs = api.client.get("/predictions", headers=other_headers)
    everything = api.client.get("/predictions", headers=admin_headers)

    assert mine.status_code == theirs.status_code == everything.status_code == 200
    assert mine.json()["total"] == 2
    assert [item["input"]["stage"] for item in mine.json()["items"]] == ["Series A", "Seed"]
    assert theirs.json()["total"] == 1
    assert theirs.json()["items"][0]["input"] == CONTRACT_EXAMPLE
    assert everything.json()["total"] == 3
    assert len({item["user_id"] for item in everything.json()["items"]}) == 2


def test_history_item_has_the_sent_data_and_the_result(api, user_headers):
    predicted = api.client.post("/predict", json=MINIMAL, headers=user_headers).json()

    item = api.client.get("/predictions", headers=user_headers).json()["items"][0]

    assert item["id"] == predicted["prediction_id"]
    assert item["estimated_amount_usd"] == pytest.approx(predicted["estimated_amount_usd"])
    assert item["estimated_log10"] == pytest.approx(predicted["estimated_log10"])
    assert item["model_version_id"] == 1
    assert item["input"]["stage"] == "Seed"
    assert item["input"]["city"] is None
    assert item["input"]["announced_date"] == "2025-03-14"
    assert item["created_at"]
    assert (item["actual_amount_usd"], item["validated_at"]) == (None, None)


def test_history_is_paginated(api, user_headers):
    for _ in range(3):
        api.client.post("/predict", json=MINIMAL, headers=user_headers)

    response = api.client.get("/predictions", params={"page": 2, "size": 2},
                              headers=user_headers)

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["page"], body["size"], len(body["items"])) == (3, 2, 2, 1)


@pytest.mark.parametrize("params,message", [({"page": 0}, "page must be >= 1"),
                                            ({"size": 101}, "size must be between 1 and 100")])
def test_history_with_invalid_paging_returns_422(api, user_headers, params, message):
    response = api.client.get("/predictions", params=params, headers=user_headers)

    assert response.status_code == 422
    assert response.json() == {"detail": message}


def test_options_come_from_the_active_model_with_cities_by_country(api, user_headers):
    response = api.client.get("/options", headers=user_headers)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"stages", "sectors", "countries", "cities_by_country",
                         "lead_investors", "news_sources", "model_version"}
    assert body["model_version"] == 1
    for key in ("stages", "sectors", "countries", "lead_investors", "news_sources"):
        assert body[key] == sorted(body[key]) and "Unknown" not in body[key]
    assert {"Seed", "Series A"} <= set(body["stages"])
    assert "Fintech" in body["sectors"] and "United States" in body["countries"]
    assert "Y Combinator" in body["lead_investors"]
    assert "techcrunch.com" in body["news_sources"] and "TechCrunch" not in body["news_sources"]
    # Only the (city, country) pairs stored in funding_rounds that the model knows.
    assert body["cities_by_country"]["Chile"] == ["Santiago"]
    assert body["cities_by_country"]["United States"] == ["New York"]
    assert "Atlantis City" not in str(body["cities_by_country"])  # country is null
    assert "Gotham" not in str(body["cities_by_country"])  # the model does not know it


def test_predict_warns_about_each_unknown_category(api, user_headers):
    payload = {**MINIMAL, "news_source": "TechCrunch", "city": "Nowhereville"}

    response = api.client.post("/predict", json=payload, headers=user_headers)

    assert response.status_code == 200
    assert response.json()["warnings"] == [
        {"code": "unknown_category", "field": "city", "value": "Nowhereville"},
        {"code": "unknown_category", "field": "news_source", "value": "TechCrunch"}]


def test_predict_without_unknown_categories_has_empty_warnings(api, user_headers):
    response = api.client.post("/predict", json=CONTRACT_EXAMPLE, headers=user_headers)

    assert response.json()["warnings"] == []


def test_predict_normalizes_company_domain_before_storing(api, user_headers):
    payload = {**MINIMAL, "company_domain": "https://WWW.Acme.io/"}

    api.client.post("/predict", json=payload, headers=user_headers)

    assert api.predictions.items[-1].input.company_domain == "acme.io"


def test_options_requires_a_token(api):
    response = api.client.get("/options")

    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}


def test_metrics_returns_the_active_version_and_history(api, user_headers):
    response = api.client.get("/metrics", headers=user_headers)

    assert response.status_code == 200
    body = response.json()
    assert body["active"]["version"] == 1
    assert body["active"]["is_active"] is True
    assert body["active"]["metrics"] == {"mae_log": 0.35, "r2": 0.615, "rmse_log": 0.495,
                                         "mdape": 0.529, "coverage": 0.473}
    assert (body["active"]["n_train"], body["active"]["n_test"]) == (12758, 3190)
    assert [v["version"] for v in body["versions"]] == [1]
    assert "artifact_path" not in body["active"]


class TestFillTheRealAmount:
    """Final exam S4: PATCH /predictions/{id}/actual stores the real amount by hand."""

    def test_owner_fills_the_real_amount_and_the_history_shows_both_results(
            self, api, user_headers):
        predicted = api.client.post("/predict", json=MINIMAL, headers=user_headers).json()

        response = api.client.patch(f"/predictions/{predicted['prediction_id']}/actual",
                                    json={"actual_amount_usd": 1750000}, headers=user_headers)

        assert response.status_code == 200
        body = response.json()
        assert body["id"] == predicted["prediction_id"]
        assert body["actual_amount_usd"] == 1750000
        assert body["estimated_amount_usd"] == pytest.approx(predicted["estimated_amount_usd"])
        assert body["validated_at"]
        item = api.client.get("/predictions", headers=user_headers).json()["items"][0]
        assert item["actual_amount_usd"] == 1750000

    def test_admin_can_fill_any_prediction(self, api, user_headers, admin_headers):
        predicted = api.client.post("/predict", json=MINIMAL, headers=user_headers).json()

        response = api.client.patch(f"/predictions/{predicted['prediction_id']}/actual",
                                    json={"actual_amount_usd": 900000}, headers=admin_headers)

        assert response.status_code == 200

    def test_another_user_gets_404(self, api, user_headers):
        predicted = api.client.post("/predict", json=MINIMAL, headers=user_headers).json()
        other = register_and_login(api.client, "other@example.com")

        response = api.client.patch(f"/predictions/{predicted['prediction_id']}/actual",
                                    json={"actual_amount_usd": 900000}, headers=other)

        assert response.status_code == 404
        assert response.json() == {"detail": f"Prediction {predicted['prediction_id']} not found"}

    @pytest.mark.parametrize("body", [{"actual_amount_usd": 0}, {"actual_amount_usd": -1}])
    def test_non_positive_amount_returns_422(self, api, user_headers, body):
        predicted = api.client.post("/predict", json=MINIMAL, headers=user_headers).json()

        response = api.client.patch(f"/predictions/{predicted['prediction_id']}/actual",
                                    json=body, headers=user_headers)

        assert response.status_code == 422
        assert response.json() == {
            "detail": "actual_amount_usd must be a positive, finite number"}

    def test_requires_a_token(self, api):
        response = api.client.patch("/predictions/1/actual", json={"actual_amount_usd": 1})

        assert response.status_code == 401
