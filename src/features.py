"""Shared feature engineering for Part B. build_features is step 1 of every saved pipeline."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "delivery_time_min"
RESTAURANTS_PATH = "data/restaurants.csv"

# Leakage register (see report). prep_time_min: the actual prep time is only known after
# cooking, so it is EXCLUDED. rider_load: the dispatch system knows it when the order is placed, so it is KEPT.
EXCLUDE = ["order_id", "customer_id", "cancelled", "refund_issued", TARGET,
           "prep_time_min", "order_ts", "restaurant_id"]

PEAK_HOURS = (19, 21)                 # inclusive
DIST_BINS = [-np.inf, 3, 7, np.inf]   # binned feature: short / medium / long
DIST_LABELS = ["short", "medium", "long"]


def build_features(df, freq_counts):
    df = df.copy()
    # (a) join restaurant attributes
    rest = pd.read_csv(RESTAURANTS_PATH)
    df = df.merge(rest, on="restaurant_id", how="left", suffixes=("", "_rest"))
    # (b) hour + peak flag
    ts = pd.to_datetime(df["order_ts"], errors="coerce")
    df["hour"] = ts.dt.hour
    df["is_peak"] = df["hour"].between(*PEAK_HOURS).astype(int)
    # (c) cyclical hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # (d) frequency encoding from TRAINING counts only (unseen id -> 0)
    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0)
    # (e) interaction + binned feature
    is_rain = df["weather"].astype(str).str.contains("rain").astype(int)
    df["distance_x_rain"] = df["distance_km"] * is_rain
    df["distance_band"] = pd.cut(df["distance_km"], DIST_BINS, labels=DIST_LABELS).astype(object)
    # tidy types: bools -> int, categoricals -> object, drop excluded / name-like columns
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(int)
    drop = [c for c in df.columns if c in EXCLUDE or "name" in c.lower()]
    return df.drop(columns=drop)


def eta_val_split(train):
    """The single ETA validation split (80/20, seed 42), reused everywhere."""
    return train_test_split(train, test_size=0.2, random_state=42)
