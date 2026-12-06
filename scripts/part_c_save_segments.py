import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

model = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

labels = model.fit_predict(X_scaled)

segment_names = {
    0: "Low-Engagement Customers",
    1: "Regular Loyal Customers",
    2: "Premium Engaged Customers",
    3: "At-Risk New Customers",
}

result = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "segment_id": labels,
})

result["segment_name"] = result["segment_id"].map(segment_names)

if len(result) != 2400:
    raise ValueError("Expected exactly 2400 segment records.")

if result["subscriber_id"].duplicated().any():
    raise ValueError("Duplicate subscriber IDs detected.")

if result["segment_name"].isna().any():
    raise ValueError("Unknown segment ID detected.")

result.to_csv("outputs/segments.csv", index=False)

print("SEGMENTS SAVED")
print("Rows:", len(result))
print("Columns:", list(result.columns))
print("\nSegment counts:")
print(result["segment_name"].value_counts().to_string())
print("\nDuplicate IDs:", result["subscriber_id"].duplicated().sum())
