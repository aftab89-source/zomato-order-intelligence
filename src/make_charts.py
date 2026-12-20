"""Make report charts. Run: python src/make_charts.py"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from cleaning import flag_outliers

OUT = "reports/figures"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
df["hour"] = df["order_ts"].dt.hour
df["dayofweek"] = df["order_ts"].dt.day_of_week
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
cat_cols = ["city", "weather", "payment_mode", "promo_used"]
df[cat_cols] = df[cat_cols].astype(str)

# 1. Delivery time by weather
d = df[df["cancelled"] == 0]
order = ["clear", "rain", "heavy_rain"]
plt.figure(figsize=(6, 4))
plt.boxplot([d.loc[d["weather"] == w, "delivery_time_min"] for w in order], tick_labels=order)
plt.title("Delivery time by weather"); plt.ylabel("minutes")
plt.tight_layout(); plt.savefig(f"{OUT}/delivery_by_weather.png", dpi=120); plt.close()

# 2. Cancel rate by weather
rate = df.groupby("weather")["cancelled"].mean().reindex(order) * 100
plt.figure(figsize=(6, 4))
rate.plot(kind="bar", color="tab:red")
plt.title("Cancellation rate by weather"); plt.ylabel("% cancelled"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(f"{OUT}/cancel_by_weather.png", dpi=120); plt.close()

# 3. Predicted vs actual delivery time (test set = newest 20%)
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min",
            "rider_load", "hour", "dayofweek", "is_weekend"]
d = d.sort_values("order_ts")
cut = int(len(d) * 0.8)
train, test = d.iloc[:cut], d.iloc[cut:]
train, test, _ = flag_outliers(train, test)
model = joblib.load("models/eta_pipeline.joblib")
pred = model.predict(test)
plt.figure(figsize=(5, 5))
plt.scatter(test["delivery_time_min"], pred, s=5, alpha=0.4)
lo, hi = test["delivery_time_min"].min(), test["delivery_time_min"].max()
plt.plot([lo, hi], [lo, hi], "k--")
plt.title("Delivery model: predicted vs actual")
plt.xlabel("actual (min)"); plt.ylabel("predicted (min)")
plt.tight_layout(); plt.savefig(f"{OUT}/delivery_pred_vs_actual.png", dpi=120); plt.close()

# 4. Anomalies
truth = set(pd.read_csv("data/anomaly_truth.csv").iloc[:, 0])
df["is_anomaly"] = df["order_id"].isin(truth)
plt.figure(figsize=(6, 4))
plt.scatter(df.loc[~df["is_anomaly"], "items"], df.loc[~df["is_anomaly"], "order_value_inr"],
            s=5, alpha=0.3, label="normal")
plt.scatter(df.loc[df["is_anomaly"], "items"], df.loc[df["is_anomaly"], "order_value_inr"],
            s=15, color="red", label="anomaly")
plt.title("Anomalous orders"); plt.xlabel("items"); plt.ylabel("order value (INR)"); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/anomalies.png", dpi=120); plt.close()

print("saved 4 charts to", OUT)


