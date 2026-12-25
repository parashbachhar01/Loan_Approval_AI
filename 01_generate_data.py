"""Generate a synthetic raw loan dataset."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

age = rng.integers(21, 66, N)
income = rng.normal(55000, 20000, N).clip(12000, 200000).round(0)      # yearly income
loan_amount = rng.normal(15000, 8000, N).clip(1000, 60000).round(0)
credit_score = rng.normal(650, 80, N).clip(300, 850).round(0)
employment_years = (age - 21).clip(0, 40) * rng.uniform(0.2, 0.9, N)
employment_years = employment_years.round(1)
existing_debt = (income * rng.uniform(0, 0.8, N)).round(0)

# The "hidden rule" of the world. A human banker used something like this.
# The ML model will LEARN it from data, we never give the model this formula.
debt_ratio = existing_debt / income
loan_ratio = loan_amount / income
score = (
    (credit_score - 600) / 100
    + employment_years / 20
    - debt_ratio * 2.0
    - loan_ratio * 2.5
    + rng.normal(0, 0.5, N)          # human judgement noise
)
approved = (score > 0).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income,
    "loan_amount": loan_amount,
    "credit_score": credit_score,
    "employment_years": employment_years,
    "existing_debt": existing_debt,
    "approved": approved,
})

# ---- Make the data MESSY on purpose (this is what real data looks like) ----
# 1) missing values
for col, frac in [("income", 0.06), ("credit_score", 0.05), ("employment_years", 0.04)]:
    idx = rng.choice(N, int(N * frac), replace=False)
    df.loc[idx, col] = np.nan

# 2) duplicate rows
dups = df.sample(25, random_state=1)
df = pd.concat([df, dups], ignore_index=True)

# 3) outliers / wrong entries
df.loc[rng.choice(len(df), 4, replace=False), "income"] = 9_999_999
df.loc[rng.choice(len(df), 3, replace=False), "age"] = 150

# 4) shuffle
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("loan_data_raw.csv", index=False)
print(f"Created loan_data_raw.csv with {len(df)} rows")
print(df.head())
