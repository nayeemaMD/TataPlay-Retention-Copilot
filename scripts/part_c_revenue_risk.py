import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

# Load source files.
subscribers = pd.read_csv("data/clean/subscribers.csv")
scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

# Validate source data before doing any calculations.
if len(scores) != 480:
    raise ValueError(f"Expected 480 test scores, found {len(scores)}.")

if scores["subscriber_id"].duplicated().any():
    raise ValueError("Duplicate subscriber IDs in test scores.")

if segments["subscriber_id"].duplicated().any():
    raise ValueError("Duplicate subscriber IDs in segments.")

if scores["churn_probability"].isna().any():
    raise ValueError("Missing churn probabilities.")

if not scores["churn_probability"].between(0, 1).all():
    raise ValueError("Churn probabilities must be between 0 and 1.")

# Fit the selected spend model on all eligible non-churned subscribers.
eligible = subscribers[
    (subscribers["churned"] == 0) &
    subscribers["next_cycle_recharge_inr"].notna()
].copy()

if len(eligible) != 1886:
    raise ValueError(f"Expected 1886 eligible training rows, found {len(eligible)}.")

if eligible[FEATURES].isna().any().any():
    raise ValueError("Missing spend-model feature values.")

spend_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=0.01)),
])

spend_model.fit(
    eligible[FEATURES],
    eligible["next_cycle_recharge_inr"]
)

# Get feature rows for the 480 Part B test subscribers.
test_data = scores[["subscriber_id", "churn_probability", "churned"]].merge(
    subscribers[["subscriber_id"] + FEATURES + ["churned"]],
    on="subscriber_id",
    how="left",
    suffixes=("_score", "_source"),
    validate="one_to_one"
)

if len(test_data) != 480 or test_data[FEATURES].isna().any().any():
    raise ValueError("Test subscriber feature merge failed.")

if not (
    test_data["churned_score"] == test_data["churned_source"]
).all():
    raise ValueError("Churn labels do not match the cleaned subscriber data.")

# Predict next-cycle recharge, including for churned test subscribers.
test_data["predicted_next_recharge_inr"] = spend_model.predict(
    test_data[FEATURES]
)

test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"] *
    test_data["predicted_next_recharge_inr"]
)

# Attach segment names and select the highest-risk 15 subscribers.
test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

if test_data["segment_name"].isna().any():
    raise ValueError("Some test subscribers have no segment assignment.")

test_data = test_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
)

columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned_score",
]

priority = test_data.head(15)[columns].rename(
    columns={"churned_score": "churned"}
)

if len(priority) != 15:
    raise ValueError("Priority list must contain exactly 15 subscribers.")

priority.to_csv("outputs/retention_priority.csv", index=False)

top15_risk = priority["revenue_at_risk_inr"].sum()
all480_risk = test_data["revenue_at_risk_inr"].sum()
top15_churned = int(priority["churned"].sum())

print("REVENUE-AT-RISK PRIORITY LIST SAVED")
print("=" * 65)
print("Test subscribers:", len(test_data))
print("Eligible spend-model training subscribers:", len(eligible))
print("Spend model: Ridge(alpha=0.01)")
print("Priority-list rows:", len(priority))
print("Priority-list columns:", priority.columns.tolist())

print("\nTOP 15 PRIORITY SUBSCRIBERS")
print(priority.to_string(index=False))

print("\nREVENUE-AT-RISK SUMMARY")
print("Top 15 estimated revenue at risk (INR):", round(top15_risk, 2))
print("All 480 estimated revenue at risk (INR):", round(all480_risk, 2))
print("Churned subscribers in top 15:", top15_churned, "/ 15")
print("Acceptance check (at least 9 churned):", top15_churned >= 9)

print("\nDuplicate IDs in priority list:", priority["subscriber_id"].duplicated().sum())
print("Saved: outputs/retention_priority.csv")
