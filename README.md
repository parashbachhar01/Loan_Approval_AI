# Loan Approval AI

An AI-powered loan approval system built with Python, FastAPI, and machine
learning. It predicts loan approval or rejection based on applicant financial
details, integrates with SQLite, provides application history and REST API
endpoints, and includes an interactive web interface.

A complete loan approval application built with Python:
**web page -> API -> ML model -> SQLite database**.

## How it works

The user enters loan details in the browser. The browser sends the application
to the FastAPI backend in `main.py`. 

The backend loads the trained model from
`model.pkl`, which was created by `03_train_model.py`, and sends the applicant
data to the model. The model calculates an APPROVED or REJECTED decision.

The backend saves the application and result in the `loans.db` SQLite database,
then returns the decision to the browser for display.

## Application features

- **Loan prediction:** Returns an approval decision, approval probability, and
  risk level based on the applicant's financial details.
- **EMI calculator:** Uses the requested loan amount, annual interest rate, and
  tenure to show the estimated monthly EMI, total interest, and total payment.
- **Decision explanations:** Shows the top five factors affecting the model's
  prediction, along with debt-to-income and loan-to-income ratios.
- **Live statistics:** Displays total applications, approvals, and rejections
  from the database. The counters refresh when the page loads and after a
  successful application.
- **Application history:** Shows the ten most recent saved decisions, including
  applicant details, confidence, and submission time.
- **Interactive data dashboard:** Generates a separate Plotly dashboard from
  the prepared loan dataset; see the optional dashboard step below.

## Setup

Python 3.10 or newer is required.

```bash
# Create the environment once
py -m venv .venv

# Activate it in PowerShell
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt
```

In a new PowerShell terminal, activate the environment again with
`.\.venv\Scripts\Activate.ps1`.

If `pip` reports `Fatal error in launcher` and mentions a different drive or
user profile, the old virtual environment was moved. From this project folder,
use the project's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Continue using `.venv` (not the old `venv`) to run the project.

## Run

Activate the virtual environment, then run each step in order.

### 1. Generate data
```bash
python 01_generate_data.py
```
Creates `loan_data_raw.csv`.

### 2. Clean data and generate charts
```bash
python 02_clean_and_eda.py
```
Creates `loan_data_clean.csv` and charts in `eda_charts/`.

### 3. Train the model
```bash
python 03_train_model.py
```
Creates `model.pkl`.

### 4. Start the application
```bash
python -m uvicorn main:app --reload
```
Open your browser and go to:
* http://127.0.0.1:8000
* http://127.0.0.1:8000/docs

If port 8000 is already in use, start the app on port 8001 with
`python -m uvicorn main:app --reload --port 8001`.

### 5. Generate the optional dashboard
```bash
python 04_dashboard.py
```
Creates `dashboard.html`.

## API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Predict a loan decision, calculate repayment estimates and explanations, and save the application |
| `/history` | GET | Read recent application decisions (20 by default; the web page requests 10) |
| `/stats` | GET | Return total, approved, and rejected application counts |

Example:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"applicant_name\":\"Ram\",\"age\":35,\"income\":60000,\"loan_amount\":12000,\"credit_score\":700,\"employment_years\":8,\"existing_debt\":8000}"
```

## Project files

| File | Purpose |
|---|---|
| `01_generate_data.py` | Generates the raw synthetic dataset |
| `02_clean_and_eda.py` | Cleans data and creates exploratory charts |
| `03_train_model.py` | Trains and saves the model |
| `main.py` | FastAPI backend and SQLite integration |
| `static/index.html` | Web interface |
| `04_dashboard.py` | Generates the interactive dashboard |
| `requirements.txt` | Python dependencies |

This dataset is synthetic. A real lending model requires fairness testing,
legal review, and human oversight.
