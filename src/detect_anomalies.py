"""Detect anomalous orders. Run: python src/detect_anomalies.py"""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
truth = pd.read_csv("data/anomaly_truth.csv")
truth_ids = set(truth.iloc[:, 0])          # first column = order IDs

df["is_anomaly"] = df["order_id"].isin(truth_ids).astype(int)
print("true anomalies in clean data:", df["is_anomaly"].sum(), "of", len(truth_ids))

# Features
df["hour"] = df["order_ts"].dt.hour
df["value_per_item"] = df["order_value_inr"] / df["items"]
features = ["items", "order_value_inr", "value_per_item", "distance_km",
            "prep_time_min", "rider_load", "hour"]

rate = df["is_anomaly"].mean()

# Method 1: Isolation Forest
iso = IsolationForest(n_estimators=300, contamination=rate, random_state=42)
df["iso_flag"] = (iso.fit_predict(df[features]) == -1).astype(int)

# Method 2: simple rule - order value far above the city's normal (robust z-score)
med = df.groupby("city")["order_value_inr"].transform("median")
mad = df.groupby("city")["order_value_inr"].transform(lambda s: (s - s.median()).abs().median())
df["robust_z"] = (df["order_value_inr"] - med) / (1.4826 * mad)
df["rule_flag"] = (df["robust_z"] > 5).astype(int)

for name in ["iso_flag", "rule_flag"]:
    y, p = df["is_anomaly"], df[name]
    print(f"\n{name}: flagged {p.sum()}")
    print(f"  precision: {precision_score(y, p, zero_division=0):.2f}")
    print(f"  recall:    {recall_score(y, p, zero_division=0):.2f}")
    print(f"  F1:        {f1_score(y, p, zero_division=0):.2f}")

df[df["rule_flag"] == 1].to_csv("data/flagged_orders.csv", index=False)

print("\nsaved: data/flagged_orders.csv")
