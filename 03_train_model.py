"""Train the loan approval model and save it as model.pkl."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# The exact list of inputs the model expects, in this exact order.
# The API must send the same columns in the same order.
FEATURES = [
    "age", "income", "loan_amount", "credit_score",
    "employment_years", "existing_debt", "debt_ratio", "loan_ratio",
]

df = pd.read_csv("loan_data_clean.csv")
X = df[FEATURES]          # inputs   (questions)
y = df["approved"]        # answer   (what we want to predict)

# Keep 20% of data hidden to test the model honestly
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)          # <-- "learning" happens here

pred = model.predict(X_test)
print("Accuracy on unseen data:", round(accuracy_score(y_test, pred) * 100, 1), "%")
print(classification_report(y_test, pred, target_names=["rejected", "approved"]))

print("Which inputs did the model find most important? (feature selection)")
for name, imp in sorted(zip(FEATURES, model.feature_importances_), key=lambda t: -t[1]):
    print(f"  {name:18s} {imp:.3f}")

joblib.dump({"model": model, "features": FEATURES}, "model.pkl")
print("\nSaved model.pkl")
