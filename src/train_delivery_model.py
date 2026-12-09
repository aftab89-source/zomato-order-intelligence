"""Train delivery-time model. Run: python src/train_delivery_model.py"""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])

# Only delivered orders have a real delivery time
df = df[df["cancelled"] == 0].copy()

# Time features
df["hour"] = df["order_ts"].dt.hour
df["dayofweek"] = df["order_ts"].dt.day_of_week
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

target = "delivery_time_min"
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min",
            "rider_load", "hour", "dayofweek", "is_weekend"]
cat_cols = ["city", "weather", "payment_mode", "promo_used"]
# Not used: order_id, customer_id, restaurant_id (IDs), cancelled, refund_issued (leaky)

df[cat_cols] = df[cat_cols].astype(str)

# Time-based split: oldest 80% train, newest 20% test
df = df.sort_values("order_ts")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_train, y_train = train[num_cols + cat_cols], train[target]
X_test, y_test = test[num_cols + cat_cols], test[target]

# Baseline: always predict the training mean
base_mae = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))

model = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ], remainder="passthrough", sparse_threshold=0)),
    ("reg", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("train rows:", len(train), "| test rows:", len(test))
print(f"baseline MAE: {base_mae:.2f} min")
print(f"model MAE:    {mean_absolute_error(y_test, pred):.2f} min")
print(f"model R2:     {r2_score(y_test, pred):.3f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/delivery_model.joblib")
print("saved: models/delivery_model.joblib")
