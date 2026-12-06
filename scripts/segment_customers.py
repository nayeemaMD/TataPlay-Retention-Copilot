import pandas as pd
import joblib

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# File paths
DATA_PATH=Path("data/processed/features.csv")
OUTPUT_DIR=Path("outputs")
MODEL_DIR=Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
df=pd.read_csv(DATA_PATH)

# Select behavioral features
features=[
    "tenure_months",
    "add_on_count",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "total_recharges",
    "n_failed_6m",
    "recharge_success_rate",
    "recency_days"
]

X=df[features].copy()

# Handle missing values
imputer=SimpleImputer(strategy="median")
X_imputed=imputer.fit_transform(X)

# Scale features
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X_imputed)

# Evaluate different cluster counts
print("\nEVALUATING CLUSTER COUNTS")
print("-" *40)

for k in range(2,7):
    kmeans=KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels=kmeans.fit_predict(X_scaled)
    score=silhouette_score(X_scaled,labels)

    print(f"K ={k}|Silhouette Score={score:.4f}")

# Initial clustering with 4 clusters
# Selected K=4 as a business-oriented choice.
# K=2 has a slightly higher silhouette score,
# but K=4 provides more actionable customer profiles.

best_k =4

kmeans=KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["segment"]=kmeans.fit_predict(X_scaled)

# Save clustering artifacts
joblib.dump(imputer,MODEL_DIR/"segmentation_imputer.joblib")
joblib.dump(scaler,MODEL_DIR/"segmentation_scaler.joblib")
joblib.dump(kmeans,MODEL_DIR /"customer_segmentation_model.joblib")

# Save customer-level segmentation
df.to_csv(
    OUTPUT_DIR/"customer_segments.csv",
    index=False
)

# Display results
print("\nCUSTOMER SEGMENT DISTRIBUTION")
print("-" *40)
print(df["segment"].value_counts().sort_index())

print("\nSEGMENT FEATURE PROFILES")
print("-" *40)
print(
    df.groupby("segment")[features]
    .mean()
    .round(2)
    .to_string()
)

print("\nSaved customer segments to outputs/customer_segments.csv")
print("Customer segmentation completed!")
