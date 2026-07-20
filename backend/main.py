"""FastAPI demo API for a deterministic ML-style prediction endpoint."""

from enum import Enum
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field


class ContractType(str, Enum):
    """Supported customer contract types."""

    monthly = "monthly"
    annual = "annual"
    enterprise = "enterprise"


class PredictionRequest(BaseModel):
    """Input features for the churn-risk demo model."""

    customer_id: str = Field(
        ...,
        min_length=3,
        max_length=40,
        pattern=r".*\S.*",
        examples=["cust_12345"],
    )
    tenure_months: int = Field(
        ...,
        ge=0,
        le=240,
        description="Months since the customer joined.",
        examples=[18],
    )
    monthly_spend: float = Field(
        ...,
        gt=0,
        le=10000,
        description="Average monthly revenue from the customer.",
        examples=[249.99],
    )
    support_tickets_last_90_days: int = Field(
        ...,
        ge=0,
        le=100,
        description="Support tickets opened in the last 90 days.",
        examples=[2],
    )
    contract_type: ContractType = Field(
        ...,
        description="Current commercial contract type.",
        examples=[ContractType.annual],
    )
    late_payments_last_year: int = Field(
        0,
        ge=0,
        le=12,
        description="Late payments recorded in the last 12 months.",
        examples=[1],
    )


class PredictionResponse(BaseModel):
    """Prediction returned by the demo API."""

    customer_id: str
    prediction: Literal["retain", "watchlist", "at_risk"]
    churn_probability: float = Field(..., ge=0, le=1)
    risk_band: Literal["low", "medium", "high"]
    explanation: list[str]
    model_version: str = "demo-churn-v1"


app = FastAPI(
    title="FastAPI ML Prediction Demo",
    version="1.0.0",
    description=(
        "A compact, CV-friendly FastAPI service with Pydantic validation, "
        "Swagger/OpenAPI docs, and automated tests."
    ),
)


def estimate_churn_probability(features: PredictionRequest) -> tuple[float, list[str]]:
    """Return a deterministic model-like score and human-readable reasons."""

    score = 0.12
    reasons: list[str] = []

    if features.contract_type == ContractType.monthly:
        score += 0.22
        reasons.append("Monthly contracts are easier to cancel.")
    elif features.contract_type == ContractType.annual:
        score += 0.08
        reasons.append("Annual contracts have moderate renewal risk.")
    else:
        score -= 0.05
        reasons.append("Enterprise contracts usually have stronger retention.")

    if features.tenure_months < 6:
        score += 0.18
        reasons.append("Very new customers have not built long-term usage habits.")
    elif features.tenure_months > 36:
        score -= 0.10
        reasons.append("Long-tenured customers are typically more stable.")

    if features.support_tickets_last_90_days >= 5:
        score += 0.20
        reasons.append("Many recent support tickets can signal frustration.")
    elif features.support_tickets_last_90_days >= 2:
        score += 0.09
        reasons.append("Some recent support activity increases churn risk.")

    if features.late_payments_last_year >= 2:
        score += 0.12
        reasons.append("Repeated late payments can indicate account risk.")
    elif features.late_payments_last_year == 1:
        score += 0.05
        reasons.append("One late payment adds slight account risk.")

    if features.monthly_spend >= 750:
        score += 0.06
        reasons.append("High spend accounts can carry higher negotiation risk.")
    elif features.monthly_spend <= 75:
        score += 0.04
        reasons.append("Low spend can indicate limited product adoption.")

    bounded_score = min(max(score, 0.02), 0.95)
    return round(bounded_score, 2), reasons


def classify_risk(probability: float) -> tuple[str, str]:
    """Map a probability to API-facing labels."""

    if probability >= 0.65:
        return "at_risk", "high"
    if probability >= 0.35:
        return "watchlist", "medium"
    return "retain", "low"


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Simple health endpoint for local checks and CI smoke tests."""

    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["prediction"],
    summary="Predict customer churn risk",
)
def predict(features: PredictionRequest) -> PredictionResponse:
    """Predict churn risk from validated customer features."""

    probability, reasons = estimate_churn_probability(features)
    prediction, risk_band = classify_risk(probability)

    return PredictionResponse(
        customer_id=features.customer_id,
        prediction=prediction,
        churn_probability=probability,
        risk_band=risk_band,
        explanation=reasons,
    )
