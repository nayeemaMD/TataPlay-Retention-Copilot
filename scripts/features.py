from pathlib import Path

import numpy as np
import pandas as pd


CUTOFF_DATE = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

TARGET = "churned"


def build_feature_frame(data_dir="data/clean"):
    """
    Build leakage-safe subscriber features using recharge activity
    available on or before the specified cutoff date.

    Returns subscriber_id, the 16 model features, and churned.
    Missing values are preserved for pipeline-based imputation.
    """
    data_path = Path(data_dir)

    subscribers = pd.read_csv(data_path / "subscribers.csv")
    recharges = pd.read_csv(data_path / "recharges.csv")

    cutoff = pd.Timestamp(CUTOFF_DATE)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status"] = (
        recharges["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Only use activity observable by the prediction cutoff.
    recharges = recharges[
        recharges["recharge_date"].notna()
        & (recharges["recharge_date"] <= cutoff)
    ].copy()

    # Count successful and failed recharges separately.
    success = recharges[recharges["status"] == "success"]
    failed = recharges[recharges["status"] == "failed"]

    success_counts = success.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()

    last_success_dates = success.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    features = subscribers[
        ["subscriber_id"] + NUMERIC_FEATURES[:9]
        if False else ["subscriber_id"]
    ].copy()

    # Start with the nine original numeric subscriber attributes.
    for column in NUMERIC_FEATURES[:9]:
        features[column] = pd.to_numeric(
            subscribers[column],
            errors="coerce"
        )

    # Add recharge-derived features.
    features["n_success_6m"] = (
        subscribers["subscriber_id"]
        .map(success_counts)
        .fillna(0)
        .astype(int)
    )

    features["n_failed_6m"] = (
        subscribers["subscriber_id"]
        .map(failed_counts)
        .fillna(0)
        .astype(int)
    )

    last_dates = subscribers["subscriber_id"].map(last_success_dates)

    features["recency_days"] = (
        cutoff - last_dates
    ).dt.days.astype("float64")

    # Add the four categorical features without filling missing values.
    for column in CATEGORICAL_FEATURES:
        features[column] = subscribers[column]

    # Keep the target separate from the model input features.
    features[TARGET] = pd.to_numeric(
        subscribers[TARGET],
        errors="raise"
    ).astype(int)

    expected_columns = (
        ["subscriber_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET]
    )

    return features[expected_columns]


if __name__ == "__main__":
    df = build_feature_frame()

    print("FEATURE ENGINEERING COMPLETED")
    print("Rows:", len(df))
    print("Numeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Total model features:", len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
    print("Missing recency values:", df["recency_days"].isna().sum())
    print("Churned subscribers:", int(df[TARGET].sum()))
    print("Duplicate subscriber IDs:", df["subscriber_id"].duplicated().sum())
    print("\nFeature columns:")
    print(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
