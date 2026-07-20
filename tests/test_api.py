import pytest
from httpx import ASGITransport, AsyncClient

from backend.main import app


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


async def post_prediction(payload: dict) -> object:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/predict", json=payload)


@pytest.mark.anyio
async def test_predict_returns_low_risk_prediction_for_stable_customer() -> None:
    response = await post_prediction(
        {
            "customer_id": "cust_stable_001",
            "tenure_months": 60,
            "monthly_spend": 420,
            "support_tickets_last_90_days": 0,
            "contract_type": "enterprise",
            "late_payments_last_year": 0,
        }
    )

    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "cust_stable_001"
    assert data["prediction"] == "retain"
    assert data["risk_band"] == "low"
    assert 0 <= data["churn_probability"] <= 1
    assert data["model_version"] == "demo-churn-v1"
    assert data["explanation"]


@pytest.mark.anyio
async def test_predict_returns_high_risk_prediction_for_risky_customer() -> None:
    response = await post_prediction(
        {
            "customer_id": "cust_risky_001",
            "tenure_months": 2,
            "monthly_spend": 120,
            "support_tickets_last_90_days": 6,
            "contract_type": "monthly",
            "late_payments_last_year": 3,
        }
    )

    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "at_risk"
    assert data["risk_band"] == "high"
    assert data["churn_probability"] >= 0.65


@pytest.mark.anyio
async def test_predict_rejects_invalid_payload() -> None:
    response = await post_prediction(
        {
            "customer_id": "x",
            "tenure_months": -1,
            "monthly_spend": 0,
            "support_tickets_last_90_days": -4,
            "contract_type": "monthly",
            "late_payments_last_year": 99,
        }
    )

    assert response.status_code == 422
    validation_errors = response.json()["detail"]
    assert len(validation_errors) >= 4


@pytest.mark.anyio
async def test_predict_rejects_blank_customer_id() -> None:
    response = await post_prediction(
        {
            "customer_id": "   ",
            "tenure_months": 12,
            "monthly_spend": 200,
            "support_tickets_last_90_days": 1,
            "contract_type": "annual",
            "late_payments_last_year": 0,
        }
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_openapi_schema_exposes_predict_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "/predict" in schema["paths"]
    assert "PredictionRequest" in schema["components"]["schemas"]
    assert "PredictionResponse" in schema["components"]["schemas"]


@pytest.mark.anyio
async def test_swagger_docs_are_available() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text
