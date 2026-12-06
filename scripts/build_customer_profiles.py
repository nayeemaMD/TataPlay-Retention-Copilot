
import pandas as pd
from pathlib import Path

# File paths
SEGMENT_PATH = Path("outputs/customer_segments.csv")
PREDICTION_PATH = Path("outputs/customer_churn_predictions.csv")
OUTPUT_PATH = Path("outputs/customer_profiles.csv")

# Load datasets
segments = pd.read_csv(SEGMENT_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

print("Segmentation records:", len(segments))
print("Prediction records:", len(predictions))

# Check customer ID uniqueness
print(
    "Duplicate IDs in segmentation:",
    segments["subscriber_id"].duplicated().sum()
)

print(
    "Duplicate IDs in predictions:",
    predictions["subscriber_id"].duplicated().sum()
)

# Merge both datasets
profiles = segments.merge(
    predictions[
        [
            "subscriber_id",
            "actual_churn",
            "predicted_churn",
            "churn_probability",
            "risk_band"
        ]
    ],
    on="subscriber_id",
    how="inner",
    validate="one_to_one"
)

# Verify merge
print("\nMERGE VALIDATION")
print("-" * 40)

print("Matched customers:", len(profiles))

print(
    "Unmatched segmentation customers:",
    len(segments) - len(profiles)
)

# Save combined profiles
profiles.to_csv(OUTPUT_PATH, index=False)

# Display combined summary
print("\nCUSTOMER RISK BY SEGMENT")
print("-" * 40)

summary = pd.crosstab(
    profiles["segment"],
    profiles["risk_band"]
)

print(summary)

print("\nSaved customer profiles to:", OUTPUT_PATH)


# Detailed segment analysis
print("\nDETAILED SEGMENT ANALYSIS")
print("=" * 55)

detailed_summary = profiles.groupby("segment").agg(
    customer_count=("subscriber_id", "count"),
    actual_churn_rate=("churned", "mean"),
    average_churn_probability=("churn_probability", "mean"),
    high_risk_customers=(
        "risk_band",
        lambda x: (x == "High").sum()
    )
)

detailed_summary["high_risk_percentage"] = (
    detailed_summary["high_risk_customers"]
    / detailed_summary["customer_count"] * 100
)

detailed_summary["actual_churn_rate"] *= 100
detailed_summary["average_churn_probability"] *= 100

print(detailed_summary.round(2))


# Verify actual churn labels
print("\nCHURN LABEL CONSISTENCY")

mismatches = (
    profiles["churned"] != profiles["actual_churn"]
).sum()

print("Mismatches:", mismatches)

if mismatches == 0:
    print("SUCCESS: Actual churn labels match perfectly!")
else:
    print("WARNING: Some actual churn labels do not match.")
