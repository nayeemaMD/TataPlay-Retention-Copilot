import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.features import (
    build_feature_frame,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"
SCORES_PATH = OUTPUT_DIR / "test_scores.csv"
THRESHOLD = 0.30

if MODEL_PATH.exists() or SCORES_PATH.exists():
    raise FileExistsError(
        "A required output file already exists. Nothing was overwritten."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = build_feature_frame()

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]
subscriber_ids = df["subscriber_id"]

X_train_val, X_test, y_train_val, y_test, ids_train_val, ids_test = (
    train_test_split(
        X, y, subscriber_ids,
        test_size=0.20,
        stratify=y,
        random_state=42
    )
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

def make_pipeline():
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
        ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])


parameter_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5],
}

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

print("TUNING SELECTED MODEL ON TRAINING DATA")
search = GridSearchCV(
    make_pipeline(),
    parameter_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print("CV F1:", round(search.best_score_, 4))

print("\nREFITTING ON TRAIN + VALIDATION")
final_model = search.best_estimator_
final_model.fit(X_train_val, y_train_val)
final_model.decision_threshold_ = THRESHOLD

print("Final training rows:", len(X_train_val))
print("Held-out test rows:", len(X_test))
print("Selected threshold:", THRESHOLD)

print("\nFINAL TEST EVALUATION")
test_probabilities = final_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

cost = 1200 * fn + 300 * fp

print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
print("Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
print("Precision:", round(precision_score(y_test, test_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, test_predictions, zero_division=0), 4))
print("F1:", round(f1_score(y_test, test_predictions, zero_division=0), 4))
print("Business cost: INR", int(cost))

scores = pd.DataFrame({
    "subscriber_id": ids_test.to_numpy(),
    "churn_probability": test_probabilities,
    "churned": y_test.to_numpy(),
})

joblib.dump(final_model, MODEL_PATH)
scores.to_csv(SCORES_PATH, index=False)

print("\nRELOAD VERIFICATION")
loaded_model = joblib.load(MODEL_PATH)
reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

print(
    "Predictions identical:",
    np.array_equal(test_probabilities, reloaded_probabilities)
)
print(
    "Maximum probability difference:",
    float(np.max(np.abs(test_probabilities - reloaded_probabilities)))
)

saved_scores = pd.read_csv(SCORES_PATH)
print("Saved score rows:", len(saved_scores))
print("Saved score columns:", saved_scores.columns.tolist())
print("Duplicate subscriber IDs:", saved_scores["subscriber_id"].duplicated().sum())

print("\nACCEPTANCE CHECKS")
print("Cost <= INR 74160:", cost <= 74160)
print("Recall >= 0.55:", recall_score(y_test, test_predictions) >= 0.55)
print("F1 >= 0.50:", f1_score(y_test, test_predictions) >= 0.50)

print("\nSAVED:")
print(MODEL_PATH)
print(SCORES_PATH)
