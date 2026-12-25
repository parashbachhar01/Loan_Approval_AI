"""FastAPI application for loan approval predictions and SQLite history."""
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ---------------------------------------------------------------- load model
bundle = joblib.load("model.pkl")
model = bundle["model"]
FEATURES = bundle["features"]

training_data = pd.read_csv("loan_data_clean.csv")
FEATURE_MEDIANS = training_data[FEATURES].median(numeric_only=True).to_dict()

# ---------------------------------------------------------------- database
DB_FILE = "loans.db"


def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                applicant_name TEXT,
                age INTEGER,
                income REAL,
                loan_amount REAL,
                credit_score REAL,
                employment_years REAL,
                existing_debt REAL,
                decision TEXT,
                probability REAL,
                created_at TEXT
            )
            """
        )


init_db()

# ---------------------------------------------------------------- API
app = FastAPI(title="Loan Approval AI")


class Applicant(BaseModel):
    """The shape of data the API accepts (FastAPI validates it automatically)."""
    applicant_name: str = Field(..., min_length=1)
    age: int = Field(..., ge=18, le=100)
    income: float = Field(..., gt=0)
    loan_amount: float = Field(..., gt=0)
    credit_score: float = Field(..., ge=300, le=850)
    employment_years: float = Field(..., ge=0)
    existing_debt: float = Field(..., ge=0)
    annual_interest_rate: float = Field(10.5, ge=0, le=100)
    tenure_years: float = Field(5, gt=0, le=50)


def calculate_emi(principal: float, annual_rate: float, tenure_years: float):
    months = int(round(tenure_years * 12))
    monthly_rate = annual_rate / 100 / 12
    if monthly_rate == 0:
        emi = principal / months
    else:
        emi = principal * monthly_rate * ((1 + monthly_rate) ** months) / (
            (1 + monthly_rate) ** months - 1
        )
    total_payment = emi * months
    return {
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_payment - principal, 2),
        "tenure_months": months,
    }


def build_explanation(row: dict, base_probability: float):
    explanations = []
    for feature in FEATURES:
        counterfactual = row.copy()
        counterfactual[feature] = FEATURE_MEDIANS[feature]

        if feature in {"income", "existing_debt", "loan_amount"}:
            counterfactual["debt_ratio"] = counterfactual["existing_debt"] / counterfactual["income"]
            counterfactual["loan_ratio"] = counterfactual["loan_amount"] / counterfactual["income"]

        counterfactual_X = pd.DataFrame([counterfactual])[FEATURES]
        counterfactual_probability = float(
            model.predict_proba(counterfactual_X)[0][1]
        )
        impact = counterfactual_probability - base_probability
        explanations.append({
            "feature": feature,
            "value": round(row[feature], 4),
            "median": round(FEATURE_MEDIANS[feature], 4),
            "impact": round(impact, 4),
            "effect": "supports approval" if impact > 0 else "supports rejection",
        })

    explanations.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return explanations[:5]


@app.post("/predict")
def predict(a: Applicant):
    # Same feature engineering as in training (very important!)
    row = {
        "age": a.age,
        "income": a.income,
        "loan_amount": a.loan_amount,
        "credit_score": a.credit_score,
        "employment_years": a.employment_years,
        "existing_debt": a.existing_debt,
        "debt_ratio": a.existing_debt / a.income,
        "loan_ratio": a.loan_amount / a.income,
    }
    X = pd.DataFrame([row])[FEATURES]
    prob = float(model.predict_proba(X)[0][1])
    decision = "APPROVED" if prob >= 0.5 else "REJECTED"
    emi = calculate_emi(
        a.loan_amount,
        a.annual_interest_rate,
        a.tenure_years,
    )
    explanations = build_explanation(row, prob)

    if prob >= 0.75:
        risk_level = "LOW"
    elif prob >= 0.50:
        risk_level = "MEDIUM"
    elif prob >= 0.25:
        risk_level = "HIGH"
    else:
        risk_level = "VERY HIGH"

    with get_db() as conn:
        conn.execute(
            """INSERT INTO applications
               (applicant_name, age, income, loan_amount, credit_score,
                employment_years, existing_debt, decision, probability, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (a.applicant_name, a.age, a.income, a.loan_amount, a.credit_score,
             a.employment_years, a.existing_debt, decision, round(prob, 3),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    return {"applicant_name": a.applicant_name, "decision": decision,
            "probability": round(prob, 3),
            "risk_level": risk_level,
            "emi": emi,
            "debt_ratio": round(row["debt_ratio"], 4),
            "loan_ratio": round(row["loan_ratio"], 4),
            "explanation": explanations}


@app.get("/history")
def history(limit: int = 20):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM applications ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/stats")
def stats():
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        approved = conn.execute(
            "SELECT COUNT(*) FROM applications WHERE decision='APPROVED'"
        ).fetchone()[0]
    return {"total": total, "approved": approved, "rejected": total - approved}


# ---------------------------------------------------------------- web page
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")
