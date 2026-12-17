"""Part A cleaning functions (used by scripts/partA_clean_and_audit.py)."""
import numpy as np
import pandas as pd

MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
WINDOW = (pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59"))


def load_raw(path="data/orders.csv"):
    """Keep the text NA as text until cleaning step 2; empty cells become missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_count(df):
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[MISS_COLS].isna().sum().sum())


def clean_orders(df):
    """Apply cleaning steps 1-4 in order.
    Returns (clean_df, log_rows, dq) where log_rows = [step, rows, missing cells]."""
    df = df.copy()
    log = [["Raw file", len(df), missing_count(df)]]
    dq = {}

    # Step 1: exact duplicates, keep first occurrence
    dq["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(["Step 1: remove exact duplicates", len(df), missing_count(df)])

    # Step 2: standardise strings
    city_before = df["city"].copy()
    dq["city_variants"] = int(city_before.nunique())
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    dq["city_rows_fixed"] = int((city_before != df["city"]).sum())
    dq["weather_text_na"] = int((df["weather"] == "NA").sum())
    df["weather"] = df["weather"].replace("NA", np.nan)
    log.append(["Step 2: standardise strings (city, text NA in weather)", len(df), missing_count(df)])

    # Step 3: correct types
    val = df["order_value_inr"].astype(str).str.strip()
    dq["value_as_text"] = int(val.str.contains(r"INR|,", regex=True).sum())
    df["order_value_inr"] = pd.to_numeric(
        val.str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    ).astype(float)
    ts = df["order_ts"].astype(str).str.strip()
    iso = pd.to_datetime(ts, format="%Y-%m-%d %H:%M", errors="coerce")
    dmy = pd.to_datetime(ts, format="%d/%m/%Y %H:%M", errors="coerce")
    dq["dayfirst_dates"] = int((iso.isna() & dmy.notna()).sum())
    df["order_ts"] = iso.fillna(dmy)
    dq["timestamps_outside_window"] = int((~df["order_ts"].between(*WINDOW)).sum())
    log.append(["Step 3: correct types (order value, two date formats)", len(df), missing_count(df)])

    # Step 4: impossible values (other missing values are left in place)
    bad_items = df["items"] == 0
    bad_dist = df["distance_km"] < 0
    dq["items_zero"] = int(bad_items.sum())
    dq["negative_distance"] = int(bad_dist.sum())
    df = df[~(bad_items | bad_dist)].reset_index(drop=True)
    log.append(["Step 4: remove impossible values (items = 0, distance lt 0)", len(df), missing_count(df)])

    return df, log, dq


def check_clean(df):
    """Assertions that fail loudly after cleaning."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == CITIES, f"bad cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(*WINDOW).all(), "order_ts outside 2026-01-01 to 2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def flag_outliers(train, test, col="order_value_inr"):
    """IQR fences learned on TRAIN only, applied to both. Rows are kept, not removed."""
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d[col] < lo) | (d[col] > hi)).astype(int)
    return train, test, (lo, hi)


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) learned on TRAIN only, applied to both."""
    fill = {c: float(train[c].median()) for c in ["distance_km", "prep_time_min", "rider_load"]}
    fill["weather"] = train["weather"].mode()[0]
    tr, te = train.fillna(value=fill), test.fillna(value=fill)
    for d in (tr, te):
        assert missing_count(d) == 0, "missing values remain after imputation"
    return tr, te, fill
