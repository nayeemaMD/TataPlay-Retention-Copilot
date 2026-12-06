import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_PATH = "data/clean/subscribers.csv"
TARGET = "next_cycle_recharge_inr"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

df = pd.read_csv(DATA_PATH)

# Only active/non-churned subscribers with a known target are eligible.
eligible = df[
    (df["churned"] == 0) &
    (df[TARGET].notna())
].copy()

X = eligible[FEATURES]
y = eligible[TARGET]

if X.isna().any().any():
    raise ValueError("Missing values found in spend-model features.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("SPEND MODEL DATA")
print("=" * 65)
print("Eligible non-churned subscribers:", len(eligible))
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Features:", FEATURES)

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

models = {
    "Linear Regression": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        None
    ),
    "Ridge": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ]),
        {"model__alpha": alphas}
    ),
    "Lasso": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=10000)),
        ]),
        {"model__alpha": alphas}
    ),
}

fitted_models = {}

print("\nMODEL COMPARISON")
print("=" * 65)

for name, (pipeline, grid) in models.items():
    if grid is not None:
        search = GridSearchCV(
            pipeline,
            grid,
            cv=5,
            scoring="r2",
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        print(f"\n{name}")
        print("Best parameters:", search.best_params_)
        print("Mean CV R2:", round(search.best_score_, 5))
    else:
        fitted = pipeline.fit(X_train, y_train)
        print(f"\n{name}")
        print("No hyperparameter tuning.")

    predictions = fitted.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("Test R2:", round(r2, 5))
    print("Test MAE:", round(mae, 4))
    print("Test RMSE:", round(rmse, 4))

    fitted_models[name] = fitted

# Lasso coefficient inspection.
lasso = fitted_models["Lasso"]
lasso_coefficients = lasso.named_steps["model"].coef_

lasso_table = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": lasso_coefficients,
})

print("\nLASSO COEFFICIENTS")
print(lasso_table.to_string(index=False))
print(
    "Zero coefficients:",
    lasso_table.loc[
        np.isclose(lasso_table["coefficient"], 0),
        "feature"
    ].tolist()
)

# Coefficient stability across five 80% training subsamples.
print("\nCOEFFICIENT STABILITY")
print("=" * 65)

stability_models = {
    "Linear Regression": LinearRegression(),
    "Ridge alpha=30": Ridge(alpha=30),
}

for name, estimator in stability_models.items():
    coefficients = []

    for seed in range(5):
        sample_X = X_train.sample(
            frac=0.80,
            random_state=seed
        )
        sample_y = y_train.loc[sample_X.index]

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        pipeline.fit(sample_X, sample_y)

        hours_index = FEATURES.index("hours_watched_per_week")
        coefficient = pipeline.named_steps["model"].coef_[hours_index]
        coefficients.append(coefficient)

    print(f"\n{name}")
    print("Five standardized coefficients:", np.round(coefficients, 5))
    print("Population standard deviation:", round(float(np.std(coefficients)), 5))

print("\nExperiment complete. No files saved.")
