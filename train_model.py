"""
train_model.py
--------------
1. Creates a small SYNTHETIC loan dataset (only if the CSV does not exist yet).
2. Cleans the data and trains a Logistic Regression model inside a Pipeline.
3. Prints accuracy and a confusion matrix.
4. Saves the trained pipeline + metrics to loan_model.pkl with Joblib.

Run it with:  python train_model.py

NOTE: The data is artificially generated for an educational demo.
      It is NOT real customer data.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- File locations ----------
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "loan_approval_dataset.csv"
MODEL_PATH = BASE_DIR / "loan_model.pkl"

# ---------- Column definitions (the app imports these too) ----------
NUMERIC_FEATURES = [
    "Applicant_Income",    # monthly income of the applicant
    "Coapplicant_Income",  # monthly income of the co-applicant (0 if none)
    "Loan_Amount",         # in thousands
    "Loan_Term",           # in months
    "Credit_History",      # 1 = good history, 0 = poor history
]
CATEGORICAL_FEATURES = ["Education", "Self_Employed", "Property_Area"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Loan_Status"  # Y = approved, N = rejected


def make_synthetic_dataset(n_rows=600, seed=42):
    """Build a fake loan dataset with realistic-looking patterns."""
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "Applicant_Income": rng.lognormal(8.4, 0.5, n_rows).round(0),
        "Coapplicant_Income": np.where(
            rng.random(n_rows) < 0.45, 0, rng.lognormal(7.6, 0.6, n_rows)
        ).round(0),
        "Loan_Amount": rng.normal(140, 60, n_rows).clip(20, 500).round(0),
        "Loan_Term": rng.choice([120, 180, 240, 300, 360, 480], n_rows,
                                p=[0.03, 0.07, 0.05, 0.05, 0.78, 0.02]),
        "Credit_History": rng.choice([0, 1], n_rows, p=[0.2, 0.8]),
        "Education": rng.choice(["Graduate", "Not Graduate"], n_rows, p=[0.78, 0.22]),
        "Self_Employed": rng.choice(["Yes", "No"], n_rows, p=[0.15, 0.85]),
        "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], n_rows,
                                    p=[0.33, 0.38, 0.29]),
    })

    # Hidden "rule" that decides approval (plus some randomness, like real life)
    total_income = df["Applicant_Income"] + df["Coapplicant_Income"]
    monthly_payment = df["Loan_Amount"] * 1000 / df["Loan_Term"]
    burden = monthly_payment / total_income  # share of income spent on the loan

    score = (
        -1.6
        + 3.0 * df["Credit_History"]
        + 0.6 * (df["Education"] == "Graduate")
        - 0.4 * (df["Self_Employed"] == "Yes")
        + 0.5 * (df["Property_Area"] == "Semiurban")
        - 0.3 * (df["Property_Area"] == "Rural")
        - 9.0 * (burden - 0.08)
    )
    prob_approved = 1 / (1 + np.exp(-score))
    df[TARGET] = np.where(rng.random(n_rows) < prob_approved, "Y", "N")

    # Add a few missing values so we can show how they are handled
    for col in ["Loan_Amount", "Loan_Term", "Credit_History", "Self_Employed"]:
        df.loc[rng.random(n_rows) < 0.03, col] = np.nan

    return df


def build_pipeline():
    """Preprocessing + model in ONE object, so training and prediction match."""
    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", categorical_steps, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def main():
    # 1. Load (or create) the dataset
    if not DATA_PATH.exists():
        print("Dataset not found - creating a synthetic one...")
        make_synthetic_dataset().to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH.name}")
    print(f"Missing values per column:\n{df.isna().sum()[df.isna().sum() > 0]}\n")

    # 2. Split into features (X) and target (y)
    X = df[ALL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # 4. Evaluate
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=["N", "Y"])

    print(f"Accuracy on test data: {accuracy:.1%}")
    print("Confusion matrix (rows = actual, columns = predicted) [N, Y]:")
    print(matrix)

    # 5. Save everything the app needs
    joblib.dump(
        {
            "pipeline": pipeline,
            "accuracy": float(accuracy),
            "confusion_matrix": matrix.tolist(),
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        MODEL_PATH,
    )
    print(f"\nModel saved to {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
