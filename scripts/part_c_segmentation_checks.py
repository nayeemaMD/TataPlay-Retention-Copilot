import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X_scaled)

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520,
}])

new_scaled = scaler.transform(new_subscriber)

distances = kmeans.transform(new_scaled)[0]
nearest_cluster = int(np.argmin(distances))
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("NEW SUBSCRIBER ASSIGNMENT")
print("=" * 60)

for cluster_id, distance in enumerate(distances):
    print(f"Segment {cluster_id}: distance = {distance:.4f}")

print("Nearest centroid:", nearest_cluster)
print("KMeans predicted segment:", predicted_cluster)
print(
    "Assignment agrees:",
    nearest_cluster == predicted_cluster
)

print("\nVIEWING FEATURE CORRELATION")
print("=" * 60)

viewing_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

correlations = df[viewing_features].corr()

print(correlations.round(3).to_string())

print("\nPAIRWISE CORRELATIONS WITH ABSOLUTE VALUE > 0.90")

for i in range(len(viewing_features)):
    for j in range(i + 1, len(viewing_features)):
        a = viewing_features[i]
        b = viewing_features[j]
        value = correlations.loc[a, b]

        if abs(value) > 0.90:
            print(f"{a} vs {b}: {value:.3f}")

print("\nNo output files saved. Original data unchanged.")
