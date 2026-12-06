import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

from scripts.features import (
    build_feature_frame,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
)


df = build_feature_frame()

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, stratify=y_train_val, random_state=42
)


def make_pipeline(model):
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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


results = []

def record(name, model, train_predictions, val_predictions):
    results.append({
        "model": name,
        "train_accuracy": accuracy_score(y_train, train_predictions),
        "validation_accuracy": accuracy_score(y_val, val_predictions),
        "validation_precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "validation_recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "validation_f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
    })


# Always predict that every subscriber stays.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_train = baseline.predict(X_train)
baseline_val = baseline.predict(X_val)
record("Always-stay baseline", baseline, baseline_train, baseline_val)


models = [
    (
        "Logistic Regression",
        LogisticRegression(max_iter=1000)
    ),
    (
        "Unrestricted Decision Tree",
        DecisionTreeClassifier(random_state=42)
    ),
    (
        "Random Forest",
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    ),
]

for name, estimator in models:
    pipeline = make_pipeline(estimator)
    pipeline.fit(X_train, y_train)

    train_predictions = pipeline.predict(X_train)
    val_predictions = pipeline.predict(X_val)

    record(name, pipeline, train_predictions, val_predictions)


print("BASELINE AND MODEL COMPARISON")
print("=" * 75)

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))


print("\nDECISION TREE DEPTH EXPERIMENT")
print("=" * 75)

depth_results = []

for depth in range(1, 11):
    pipeline = make_pipeline(
        DecisionTreeClassifier(max_depth=depth, random_state=42)
    )

    pipeline.fit(X_train, y_train)

    train_predictions = pipeline.predict(X_train)
    val_predictions = pipeline.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "train_accuracy": accuracy_score(y_train, train_predictions),
        "validation_accuracy": accuracy_score(y_val, val_predictions),
        "validation_f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
    })

depth_df = pd.DataFrame(depth_results)
print(depth_df.round(4).to_string(index=False))

print("\nBest tree depth by validation F1:")
print(depth_df.loc[depth_df["validation_f1"].idxmax()].to_dict())

print("\nNo test data used. No files or models saved.")
