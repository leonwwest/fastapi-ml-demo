# FastAPI ML Prediction Demo

A compact portfolio project that shows a production-shaped FastAPI API:

- `POST /predict` with Pydantic request and response schemas
- automatic validation and clear `422` responses for invalid input
- generated OpenAPI schema and Swagger UI at `/docs`
- async API tests with `pytest` and `httpx`

The demo uses a deterministic churn-risk scoring function instead of a trained
model, so the API is easy to review while still looking like a realistic ML
service boundary.

## Project Structure

```text
backend/
  main.py
tests/
  test_api.py
requirements.txt
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open the interactive Swagger docs:

```text
http://127.0.0.1:8000/docs
```

## Example Request

```json
{
  "customer_id": "cust_12345",
  "tenure_months": 18,
  "monthly_spend": 249.99,
  "support_tickets_last_90_days": 2,
  "contract_type": "annual",
  "late_payments_last_year": 1
}
```

PowerShell example:

```powershell
$body = @{
  customer_id = "cust_12345"
  tenure_months = 18
  monthly_spend = 249.99
  support_tickets_last_90_days = 2
  contract_type = "annual"
  late_payments_last_year = 1
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -Body $body -ContentType "application/json"
```

## Run Tests

```powershell
pytest
```

## What This Demonstrates

- API design with typed request and response models
- FastAPI validation and OpenAPI generation
- separation between endpoint logic and scoring logic
- reliable automated tests for success, validation, OpenAPI, and docs behavior

## License

MIT
