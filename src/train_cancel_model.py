"""Train cancellation model. Run: python src/train_cancel_model.py"""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])

# Time features
df["hour"] = df["order_ts"].dt.hour
df["dayofweek"] = df["order_ts"].dt.day_of_week
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

target = "cancelled"
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min",
            "rider_load", "hour", "dayofweek", "is_weekend"]
cat_cols = ["city", "weather", "payment_mode", "promo_used"]
# Not used: IDs, refund_issued (= cancelled), delivery_time_min (known only after delivery)

df[cat_cols] = df[cat_cols].astype(str)

# Time-based split
df = df.sort_values("order_ts")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_train, y_train = train[num_cols + cat_cols], train[target]
X_test, y_test = test[num_cols + cat_cols], test[target]

model = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ], remainder="passthrough", sparse_threshold=0)),
    ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           class_weight="balanced", random_state=42)),
])
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)

print("train rows:", len(train), "| test rows:", len(test))
print(f"test cancel rate (PR-AUC baseline): {y_test.mean():.3f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}   (0.5 = random)")
print(f"PR-AUC:  {average_precision_score(y_test, proba):.3f}")
print("\n", classification_report(y_test, pred, digits=2))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/cancel_model.joblib")
print("saved: models/cancel_model.joblib")
