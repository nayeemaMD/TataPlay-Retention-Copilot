import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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
    n_splits=5,
    shuffle=True,
    random_state=42
)

experiments = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {
            "model__C": [0.01, 0.1, 1, 10, 100]
        }
    ),
    "Random Forest": (
        RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),
        {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        }
    ),
}

results = {}

for name, (estimator, parameters) in experiments.items():
    print("\nTUNING:", name)

    search = GridSearchCV(
        estimator=make_pipeline(estimator),
        param_grid=parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
        refit=True
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    val_predictions = best_model.predict(X_val)

    results[name] = {
        "best_model": best_model,
        "best_params": search.best_params_,
        "cv_mean": search.best_score_,
        "cv_std": search.cv_results_["std_test_score"][
            search.best_index_
        ],
        "val_accuracy": accuracy_score(y_val, val_predictions),
        "val_precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "val_recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "val_f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "combinations": len(search.cv_results_["params"]),
        "fits": len(search.cv_results_["params"]) * 5,
    }

    print("Best parameters:", search.best_params_)
    print("CV F1 mean:", round(search.best_score_, 4))
    print("CV F1 std:", round(
        results[name]["cv_std"], 4
    ))
    print("Validation accuracy:", round(
        results[name]["val_accuracy"], 4
    ))
    print("Validation precision:", round(
        results[name]["val_precision"], 4
    ))
    print("Validation recall:", round(
        results[name]["val_recall"], 4
    ))
    print("Validation F1:", round(
        results[name]["val_f1"], 4
    ))
    print("Combinations:", results[name]["combinations"])
    print("CV fits:", results[name]["fits"])


print("\nTUNING SUMMARY")
print("=" * 65)

for name, result in results.items():
    print(
        f"{name}: CV F1 = {result['cv_mean']:.4f} "
        f"+/- {result['cv_std']:.4f}; "
        f"Validation F1 = {result['val_f1']:.4f}"
    )

print("\nNo test data used. No models or output files saved.")
