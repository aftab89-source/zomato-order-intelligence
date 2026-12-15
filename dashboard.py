import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Zomato Order Intelligence", layout="wide")

ROOT = Path(__file__).parent
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

NOTE = "Historical project data; this is not a live customer feed."


@st.cache_data
def load_orders():
    """Read the cleaned orders file."""
    path = ROOT / "data" / "orders_clean.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_resource
def load_model(name):
    """Load a saved model from the models folder (None if missing)."""
    path = ROOT / "models" / name
    if path.exists():
        return joblib.load(path)
    return None


def load_threshold():
    """Read the cancellation cut-off from cancel_threshold.json (default 0.5)."""
    path = ROOT / "models" / "cancel_threshold.json"
    if not path.exists():
        return 0.5
    data = json.loads(path.read_text())
    if isinstance(data, (int, float)):
        return float(data)
    for value in data.values():
        if isinstance(value, (int, float)):
            return float(value)
    return 0.5


df_all = load_orders()
if df_all is None:
    st.error("data/orders_clean.csv not found.")
    st.stop()
df = df_all

# Your column names
CITY = "city"
CANCEL = "cancelled"
ETA = "delivery_time_min"
DIST = "distance_km"

# ---------------- Sidebar menu ----------------
st.sidebar.title("Zomato Dashboard")
page = st.sidebar.radio(
    "Go to page",
    ["Overview", "Delivery time", "Cancellation risk", "Predict an order"],
)

cities = ["All"] + sorted(df[CITY].dropna().unique().tolist())
chosen = st.sidebar.selectbox("City", cities)
if chosen != "All":
    df = df[df[CITY] == chosen]

st.sidebar.caption(NOTE)

st.title("Zomato Order Intelligence")
st.caption(NOTE)

# ---------------- Page 1: Overview ----------------
if page == "Overview":
    st.header("Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{len(df):,}")
    c2.metric("Cities", df[CITY].nunique())
    c3.metric("Cancellation rate", f"{df[CANCEL].mean():.1%}")
    c4.metric("Avg delivery time", f"{df[ETA].mean():.1f} min")

    st.subheader("Orders by city")
    st.bar_chart(df[CITY].value_counts())

    with st.expander("Show columns in the data"):
        st.write(list(df.columns))

# ---------------- Page 2: Delivery time ----------------
elif page == "Delivery time":
    st.header("Delivery time")

    c1, c2, c3 = st.columns(3)
    c1.metric("Average", f"{df[ETA].mean():.1f} min")
    c2.metric("Median", f"{df[ETA].median():.1f} min")
    c3.metric("Slowest 10% take more than", f"{df[ETA].quantile(0.9):.1f} min")

    st.subheader("How long deliveries take")
    bins = pd.cut(df[ETA], bins=range(0, int(df[ETA].max()) + 6, 5))
    counts = bins.value_counts().sort_index()
    counts.index = counts.index.astype(str)
    st.bar_chart(counts)

    st.subheader("Average delivery time by city")
    st.bar_chart(df.groupby(CITY)[ETA].mean().sort_values())

    st.subheader("Average delivery time by distance")
    dist_bins = pd.cut(df[DIST], bins=[0, 2, 4, 6, 8, 10, 15, 100])
    by_dist = df.groupby(dist_bins, observed=True)[ETA].mean()
    by_dist.index = by_dist.index.astype(str) + " km"
    st.bar_chart(by_dist)

# ---------------- Page 3: Cancellation risk ----------------
elif page == "Cancellation risk":
    st.header("Cancellation risk")
    st.write("Which kinds of orders get cancelled most often?")

    c1, c2 = st.columns(2)
    c1.metric("Cancelled orders", f"{int(df[CANCEL].sum()):,}")
    c2.metric("Cancellation rate", f"{df[CANCEL].mean():.1%}")

    def rate_chart(title, groups):
        """Show the cancellation rate (%) for each group."""
        st.subheader(title)
        rates = df.groupby(groups, observed=True)[CANCEL].mean() * 100
        rates.index = rates.index.astype(str)
        st.bar_chart(rates)
        st.caption("Bar height = % of orders cancelled")

    left, right = st.columns(2)
    with left:
        rate_chart("By city", df[CITY])
        if "weather" in df.columns:
            rate_chart("By weather", df["weather"])
        if "promo_used" in df.columns:
            rate_chart("Promo used or not", df["promo_used"])
    with right:
        if "payment_mode" in df.columns:
            rate_chart("By payment mode", df["payment_mode"])
        rate_chart("By distance (km)", pd.cut(df[DIST], bins=[0, 2, 4, 6, 8, 10, 15, 100]))
        if "rider_load" in df.columns:
            rate_chart("By rider load", pd.qcut(df["rider_load"], q=4, duplicates="drop"))

# ---------------- Page 4: Predict an order ----------------
elif page == "Predict an order":
    st.header("Predict an order")
    st.write("Choose the order details, then click **Predict**.")

    eta_model = load_model("eta_pipeline.joblib")
    cancel_model = load_model("cancel_pipeline.joblib")
    threshold = load_threshold()

    # Collect the inputs both models need (read from the models themselves)
    needed = []
    for model in [eta_model, cancel_model]:
        if model is not None and hasattr(model, "feature_names_in_"):
            for name in model.feature_names_in_:
                if name not in needed:
                    needed.append(name)

    if not needed:
        st.error("Could not read the model inputs. Send me this message.")
        st.stop()

    # Build one input box per feature
    HIDE = ["order_id", "customer_id", "restaurant_id",
            "delivery_time_min", "cancelled", "refund_issued"]
    inputs = {}
    for name in needed:
        if name in HIDE and name in df_all.columns:
            inputs[name] = df_all[name].iloc[0]
    shown = [n for n in needed if n not in inputs]
    cols = st.columns(3)
    for i, name in enumerate(shown):
        box = cols[i % 3]

        if name in df_all.columns and not pd.api.types.is_numeric_dtype(df_all[name]):
            options = sorted(df_all[name].dropna().unique().tolist(), key=str)
            inputs[name] = box.selectbox(name, options)
        elif name in df_all.columns and df_all[name].dropna().isin([0, 1]).all():
            inputs[name] = box.selectbox(name, [0, 1])
        elif name in df_all.columns:
            inputs[name] = box.number_input(name, value=float(df_all[name].median()))
        else:
            inputs[name] = box.number_input(name, value=0.0)

    if st.button("Predict"):
        row = pd.DataFrame([inputs])
        r1, r2 = st.columns(2)

        # Delivery time prediction
        if eta_model is not None:
            try:
                eta = eta_model.predict(row[list(eta_model.feature_names_in_)])[0]
                r1.metric("Predicted delivery time", f"{eta:.1f} min")
            except Exception as e:
                r1.error(f"ETA model error: {e}")

        # Cancellation risk prediction
        if cancel_model is not None:
            try:
                prob = cancel_model.predict_proba(
                    row[list(cancel_model.feature_names_in_)]
                )[0][1]
                label = "High risk" if prob >= threshold else "Low risk"
                color = "inverse" if prob >= threshold else "off"
                r2.metric("Cancellation risk", f"{prob:.1%}", label, delta_color=color)
                
                r2.caption(f"High risk if gte {threshold:.0%} (from cancel_threshold.json)")
            except Exception as e:
                r2.error(f"Cancellation model error: {e}")
