import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/clean/subscribers.csv"

FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

df = pd.read_csv(DATA_PATH)

X = df[FEATURES].copy()

if X.isna().any().any():
    raise ValueError("Missing values found in clustering features.")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("KMEANS EXPERIMENT")
print("=" * 65)
print("Subscribers:", len(df))
print("Clustering features:", FEATURES)
print("Scaled feature shape:", X_scaled.shape)

print("\nK COMPARISON")
print("-" * 65)

metrics = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    metrics.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette,
    })

    print(
        f"K={k}: Inertia={inertia:.2f}, "
        f"Silhouette={silhouette:.4f}"
    )

print("\nCLUSTER PROFILES FOR K=3, 4, 5")
print("=" * 65)

for k in [3, 4, 5]:
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    profile_data = df[FEATURES + ["churned"]].copy()
    profile_data["segment_id"] = labels

    profile = profile_data.groupby("segment_id").agg(
        customer_count=("churned", "size"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    ).round(3)

    profile["churn_rate"] = profile["churn_rate"] * 100

    print(f"\nK = {k}")
    print(profile.to_string())

print("\nNo output files saved. Original data unchanged.")
