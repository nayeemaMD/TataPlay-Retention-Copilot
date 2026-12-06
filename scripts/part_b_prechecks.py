import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.features import (
    build_feature_frame,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
)


df = build_feature_frame()
raw = pd.read_csv("data/clean/subscribers.csv")

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)


def make_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])


preprocessor = make_preprocessor(
    NUMERIC_FEATURES, CATEGORICAL_FEATURES
)

X_train_transformed = preprocessor.fit_transform(X_train)
X_val_transformed = preprocessor.transform(X_val)

feature_names = preprocessor.get_feature_names_out()

print("PREPROCESSING CHECK")
print("-" * 45)
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)
print("Output feature columns:", len(feature_names))
print("Any missing values after imputation:",
      bool(pd.isna(X_train_transformed).any()))
print("Training age median:",
      preprocessor.named_transformers_["num"]
      .named_steps["imputer"].statistics_[1])
print("Training tenure scaler mean:",
      preprocessor.named_transformers_["num"]
      .named_steps["scaler"].mean_[0])
print("Full-data tenure mean (comparison only):",
      df["tenure_months"].mean())


leakage_X = X.copy()
leakage_X["closure_request_logged"] = raw[
    "closure_request_logged"
].astype("string")
leakage_X["next_cycle_recharge_inr"] = pd.to_numeric(
    raw["next_cycle_recharge_inr"], errors="coerce"
)

leakage_numeric = NUMERIC_FEATURES + [
    "next_cycle_recharge_inr"
]
leakage_categorical = CATEGORICAL_FEATURES + [
    "closure_request_logged"
]

experiments = [
    ("Without leakage", X, NUMERIC_FEATURES, CATEGORICAL_FEATURES),
    ("With leakage", leakage_X, leakage_numeric, leakage_categorical),
]

print("\nLEAKAGE EXPERIMENT")
print("-" * 45)

for name, data, numeric_columns, categorical_columns in experiments:
    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(
            numeric_columns, categorical_columns
        )),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )),
    ])

    pipeline.fit(data.loc[X_train.index], y_train)
    predictions = pipeline.predict(data.loc[X_val.index])

    print(name)
    print("  Validation accuracy:", round(
        accuracy_score(y_val, predictions), 4
    ))
    print("  Validation churn F1:", round(
        f1_score(y_val, predictions, zero_division=0), 4
    ))

print("\nPrechecks completed. No model or output files were saved.")
