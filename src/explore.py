"""Quick look at the cleaned data. Run: python src/explore.py"""
import pandas as pd

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])

print("columns:", list(df.columns))
print("\nshape:", df.shape)
print("\nnumeric summary:\n", df.describe().round(1).T)
print("\norders per city:\n", df["city"].value_counts())
print("\nweather counts:\n", df["weather"].value_counts())
if "cancelled" in df.columns:
    print("\ncancel rate:", round(df["cancelled"].mean() * 100, 2), "%")
