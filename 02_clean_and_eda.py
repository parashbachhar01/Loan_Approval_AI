"""Clean the loan dataset and generate exploratory charts."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # draw charts into files (no window needed)
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("eda_charts", exist_ok=True)
df = pd.read_csv("loan_data_raw.csv")

print("=" * 60)
print("2.1  LOOK AT THE DATA (types, shape)")
print("=" * 60)
print("Shape:", df.shape)
print(df.dtypes, "\n")

# ------------------------------------------------------------------
print("=" * 60)
print("2.2  CLEANING")
print("=" * 60)
print("Missing values per column:\n", df.isna().sum(), "\n")
print("Duplicate rows:", df.duplicated().sum())

# (a) duplicates -> drop
df = df.drop_duplicates()

# (b) wrong values (outliers that are impossible) -> remove
before = len(df)
df = df[(df["age"] <= 100) & (df["income"].isna() | (df["income"] < 1_000_000))]
print("Rows removed for impossible values:", before - len(df))

# (c) missing values -> fill with the median (robust to outliers)
for col in ["income", "credit_score", "employment_years"]:
    median = df[col].median()
    df[col] = df[col].fillna(median)
    print(f"Filled {col} with median = {median}")

# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("2.4  FEATURE ENGINEERING")
print("=" * 60)
# New columns that carry more meaning than the raw ones
df["debt_ratio"] = df["existing_debt"] / df["income"]      # how much of income is already debt
df["loan_ratio"] = df["loan_amount"] / df["income"]        # how big is this loan vs income
print(df[["debt_ratio", "loan_ratio"]].describe().round(2))

# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("3.1  DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df.describe().round(2))
print("\nApproval rate:", round(df["approved"].mean() * 100, 1), "%")

# ------------------------------------------------------------------
print("\n3.2/3.3  CHARTS -> eda_charts/")
sns.set_theme(style="whitegrid")

# Distribution
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.ravel(), ["age", "income", "loan_amount", "credit_score", "debt_ratio", "loan_ratio"]):
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(f"Distribution of {col}")
plt.tight_layout()
plt.savefig("eda_charts/1_distributions.png", dpi=110)
plt.close()

# Outliers (boxplot) split by decision
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, col in zip(axes, ["credit_score", "income", "loan_ratio"]):
    sns.boxplot(data=df, x="approved", y=col, ax=ax)
    ax.set_title(f"{col} vs approved (0 = rejected, 1 = approved)")
plt.tight_layout()
plt.savefig("eda_charts/2_boxplots.png", dpi=110)
plt.close()

# Correlation heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation between columns")
plt.tight_layout()
plt.savefig("eda_charts/3_correlation.png", dpi=110)
plt.close()

# Class balance
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="approved")
plt.title("How many approved vs rejected")
plt.tight_layout()
plt.savefig("eda_charts/4_class_balance.png", dpi=110)
plt.close()

print("Correlation of every column with 'approved':")
print(df.corr()["approved"].sort_values(ascending=False).round(2))

df.to_csv("loan_data_clean.csv", index=False)
print("\nSaved loan_data_clean.csv  (", len(df), "rows )")
