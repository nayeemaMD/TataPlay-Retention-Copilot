import pandas as pd
import joblib
from pathlib import Path

# File paths
DATA_PATH=Path("data/processed/features.csv")
MODEL_PATH=Path("outputs/best_model.joblib")
OUTPUT_PATH=Path("outputs/customer_churn_predictions.csv")

# Load dataset and trained model
df=pd.read_csv(DATA_PATH)
model=joblib.load(MODEL_PATH)

# Features used during training
numeric_features=[
    "tenure_months","age","add_on_count",
    "monthly_recharge_inr","hours_watched_per_week",
    "hd_hours_per_week","sports_hours_per_week",
    "channels_watched","support_calls_90d",
    "plan_price_inr","plan_channel_count",
    "total_recharges","n_success_6m","n_failed_6m",
    "recharge_success_rate","average_recharge_amount",
    "recency_days"
]

categorical_features=[
    "city","plan_id","payment_mode",
    "auto_renew","plan_name"
]

features=df[numeric_features+categorical_features]

# Generate predictions
predictions=model.predict(features)
probabilities=model.predict_proba(features)[:,1]

# Create customer-level prediction report
results=pd.DataFrame({
    "subscriber_id":df["subscriber_id"],
    "actual_churn":df["churned"],
    "predicted_churn":predictions,
    "churn_probability":probabilities
})

# Assign risk categories
def assign_risk(probability):
    if probability>=0.70:
        return "High"
    elif probability>=0.40:
        return "Medium"
    else:
        return "Low"

results["risk_band"]=results["churn_probability"].apply(assign_risk)

# Save report
results.to_csv(OUTPUT_PATH,index=False)

# Display summary
print("\nCUSTOMER CHURN PREDICTION SUMMARY")
print("-" *45)

print("Total customers:",len(results))
print("\nRisk category distribution:")
print(results["risk_band"].value_counts())

print("\nPrediction distribution:")
print(results["predicted_churn"].value_counts())

print("\nSample predictions:")
print(results.head(10).to_string(index=False))

print("\nSaved report to:", OUTPUT_PATH)
