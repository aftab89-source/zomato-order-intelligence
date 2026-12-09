"""Clean data/orders.csv -> data/orders_clean.csv
Run from repo root:  python src/clean_orders.py
"""
import numpy as np
import pandas as pd

df = pd.read_csv("data/orders.csv")
print("raw rows:", len(df))

# 1. Exact duplicates
df = df.drop_duplicates().reset_index(drop=True)
print("after dedup:", len(df))

# 2. Mixed date formats
ts = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
ts = ts.fillna(pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce"))
df["order_ts"] = ts
print("unparsed dates:", df["order_ts"].isna().sum())

# 3. City variants
df["city"] = df["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"})
print("cities:", sorted(df["city"].unique()))

# 4. Order value stored as text
df["order_value_inr"] = pd.to_numeric(
    df["order_value_inr"].astype(str).str.replace("INR", "").str.replace(",", "").str.strip(),
    errors="coerce",
)

# 5. Weather "NA" -> missing -> most common value
df["weather"] = df["weather"].replace("NA", np.nan)
df["weather"] = df["weather"].fillna(df["weather"].mode()[0])

# 6. Impossible values
df = df[df["items"] > 0].copy()
df.loc[df["distance_km"] < 0, "distance_km"] = np.nan

# 7. Fill missing numbers with the median
for col in ["distance_km", "rider_load", "prep_time_min"]:
    df[col] = df[col].fillna(df[col].median())

# Note: refund_issued is leaky (it equals cancelled). Keep it here, but drop it before modelling.
# Note: very large orders are kept on purpose because they're the anomalies we'll detect later.

df.to_csv("data/orders_clean.csv", index=False)
print("clean rows:", len(df))
print("missing values left:", int(df.isna().sum().sum()))
