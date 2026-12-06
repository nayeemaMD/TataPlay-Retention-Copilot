import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

X_train_val, _, y_train_val, _ = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)

rf = joblib.load("outputs/churn_model.joblib")

feature_names = rf.named_steps["preprocessor"].get_feature_names_out()
importances = rf.named_steps["model"].feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
}).sort_values("importance", ascending=False)

print("RANDOM FOREST — TOP 10 FEATURES")
print(importance_table.head(10).to_string(index=False))

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERIC_FEATURES),
    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
])

lr = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(C=100, max_iter=1000)),
])

lr.fit(X_train_val, y_train_val)

lr_names = lr.named_steps["preprocessor"].get_feature_names_out()
lr_coefficients = lr.named_steps["model"].coef_[0]

coefficient_table = pd.DataFrame({
    "feature": lr_names,
    "coefficient": lr_coefficients,
}).sort_values("coefficient")

print("\nLOGISTIC REGRESSION — STRONGEST NEGATIVE COEFFICIENTS")
print(coefficient_table.head(10).to_string(index=False))

print("\nLOGISTIC REGRESSION — STRONGEST POSITIVE COEFFICIENTS")
print(coefficient_table.tail(10).sort_values(
    "coefficient", ascending=False
).to_string(index=False))

print("\nNo test data used. No files modified.")
