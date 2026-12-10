"""Create the Part B train/test split. Run: python src/make_split.py"""
import pandas as pd

df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
df = df.sort_values("order_ts").reset_index(drop=True)

cut = int(len(df) * 0.8)                      # oldest 80% train, newest 20% test
train, test = df.iloc[:cut], df.iloc[cut:]
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print(f"train: {len(train)} rows, {train['order_ts'].min()} -> {train['order_ts'].max()}")
print(f"test:  {len(test)} rows, {test['order_ts'].min()} -> {test['order_ts'].max()}")
print(f"cancel rate  train {train['cancelled'].mean():.3f}  test {test['cancelled'].mean():.3f}")

# Column check for the restaurant join
rest = pd.read_csv("data/restaurants.csv")
print("\norders columns:     ", list(df.columns))
print("restaurants columns:", list(rest.columns))
print("restaurant_id in orders:", "restaurant_id" in df.columns)
