import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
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


cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

experiments = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.01, 0.1, 1, 10, 100]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        }
    ),
}

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

print("VALIDATION COST OPTIMIZATION")
print("=" * 65)

for name, (estimator, parameters) in experiments.items():
    search = GridSearchCV(
        make_pipeline(estimator),
        parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    probabilities = search.best_estimator_.predict_proba(X_val)[:, 1]

    rows = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        cost = 1200 * fn + 300 * fp

        rows.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "F1": f1_score(y_val, predictions, zero_division=0),
            "cost_inr": cost,
        })

    results = pd.DataFrame(rows)
    best = results.loc[results["cost_inr"].idxmin()]

    print(f"\n{name}")
    print("Best parameters:", search.best_params_)
    print("Best validation threshold:", best["threshold"])
    print("Minimum validation cost: INR", int(best["cost_inr"]))
    print("Validation confusion counts:")
    print(
        "TN:", int(best["TN"]),
        "FP:", int(best["FP"]),
        "FN:", int(best["FN"]),
        "TP:", int(best["TP"])
    )
    print("Validation F1:", round(best["F1"], 4))

    print("\nCost by threshold:")
    print(results[["threshold", "cost_inr", "F1"]].to_string(index=False))

print("\nNo test data used. No models or files saved.")
