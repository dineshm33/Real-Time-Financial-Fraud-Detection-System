# Real-Time Financial Fraud Detection

A local, educational fraud-monitoring demo built with FastAPI, scikit-learn, SQLite and a browser dashboard.

## What it does
- Scores each incoming transaction with a trained ML model.
- Classifies transactions as `LOW`, `REVIEW`, or `HIGH` risk.
- Stores transactions and model scores in SQLite.
- Provides a live dashboard that polls the API for new transactions.
- Includes a simulator that generates synthetic transactions for demonstration.

> **Important:** This is a student project, not a production payment-security system. It uses synthetic data and a demonstration model. Do not connect it to real banking/payment systems or make real financial decisions with its scores. Real deployment requires validated datasets, privacy/security reviews, model governance, human review, monitoring, and compliance controls.

## Requirements
- Windows 10/11
- Python 3.10 or newer
- Internet connection for installing packages

## Run on Windows (CMD)
Open CMD in this project folder and run:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
uvicorn app.main:app --reload
```

Open:
- Dashboard: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health

## Try the simulator
In a second CMD window (activate `.venv` first):

```bat
.venv\Scripts\activate
python simulate.py --count 30 --interval 1
```

Watch the dashboard update as synthetic transactions arrive.

## API examples
Submit a transaction:

```bat
curl -X POST http://127.0.0.1:8000/api/transactions -H "Content-Type: application/json" -d "{\"transaction_id\":\"TX-DEMO-001\",\"amount\":9500,\"hour\":2,\"distance_from_home_km\":420,\"failed_attempts_24h\":3,\"merchant_risk\":0.9,\"is_international\":1}"
```

Get recent transactions:

```bat
curl http://127.0.0.1:8000/api/transactions
```

## Project structure
```text
real_time_financial_fraud_detection/
  app/
    main.py
    static/index.html
    static/style.css
    static/app.js
  data/
  models/
  train_model.py
  simulate.py
  requirements.txt
  README.md
```

## Model features
- `amount`
- `hour`
- `distance_from_home_km`
- `failed_attempts_24h`
- `merchant_risk`
- `is_international`

The training script creates a synthetic labeled dataset. Its performance is only a software-demo check; it does not establish real-world fraud-detection accuracy.
