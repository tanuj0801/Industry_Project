import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

# -------------------------------------------------
# PAGE SETUP
# -------------------------------------------------
st.set_page_config(page_title="Packaging Optimization", layout="wide")
st.title("📦 Demand Forecasting & Box Procurement Dashboard")

# -------------------------------------------------
# FILE INPUTS
# -------------------------------------------------
st.sidebar.header("📂 Upload Input Files")

def read_file(f):
    if f.name.endswith(".csv"):
        return pd.read_csv(f)
    else:
        return pd.read_excel(f)

sku_file = st.sidebar.file_uploader("SKU Master", ["csv", "xlsx"])
box_file = st.sidebar.file_uploader("Box Master", ["csv", "xlsx"])
demand_file = st.sidebar.file_uploader("Historical Demand", ["csv", "xlsx"])
order_file = st.sidebar.file_uploader("Order Data", ["csv", "xlsx"])

if not all([sku_file, box_file, demand_file, order_file]):
    st.info("Upload all four files to proceed.")
    st.stop()

sku_df = read_file(sku_file)
box_df = read_file(box_file)
demand_df = read_file(demand_file)
order_df = read_file(order_file)

demand_df["date"] = pd.to_datetime(demand_df["date"])
demand_df.set_index("date", inplace=True)

sku_list = sku_df["sku_id"].tolist()

# -------------------------------------------------
# FORECAST OPTIONS
# -------------------------------------------------
st.sidebar.header("🔮 Forecast Options")

forecast_model = st.sidebar.selectbox(
    "Forecasting Method",
    [
        "Mean",
        "Exponential Smoothing (Level)",
        "Exponential Smoothing (Trend)",
        "Exponential Smoothing (Trend + Seasonality)",
        "SARIMA (Trend + Seasonality)"
    ]
)

months = st.sidebar.selectbox("Forecast Horizon (Months)", [1, 2, 3])
days = months * 30

# -------------------------------------------------
# FORECAST LOGIC
# -------------------------------------------------
forecast = {}

for sku in sku_list:
    ts = demand_df[sku]

    if forecast_model == "Mean":
        forecast[sku] = [ts.mean()] * days

    elif forecast_model == "Exponential Smoothing (Level)":
        model = ExponentialSmoothing(ts).fit()
        forecast[sku] = model.forecast(days)

    elif forecast_model == "Exponential Smoothing (Trend)":
        model = ExponentialSmoothing(ts, trend="add").fit()
        forecast[sku] = model.forecast(days)

    elif forecast_model == "Exponential Smoothing (Trend + Seasonality)":
        model = ExponentialSmoothing(
            ts,
            trend="add",
            seasonal="add",
            seasonal_periods=7
        ).fit()
        forecast[sku] = model.forecast(days)

    elif forecast_model == "SARIMA (Trend + Seasonality)":
        model = SARIMAX(
            ts,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        forecast[sku] = model.forecast(days)

# -------------------------------------------------
# DISPLAY FORECAST
# -------------------------------------------------
forecast_df = pd.DataFrame(
    forecast,
    index=pd.date_range(
        demand_df.index.max() + pd.Timedelta(days=1),
        periods=days
    )
)

st.subheader("📈 SKU Demand Forecast")
st.line_chart(forecast_df)

monthly_demand = forecast_df.sum()
st.subheader("📊 Forecasted Demand (Aggregated)")
st.dataframe(monthly_demand.to_frame("Units"))

# -------------------------------------------------
# BOX PROCUREMENT
# -------------------------------------------------
st.subheader("📦 Box Procurement Plan")

sku_vol = dict(zip(sku_df["sku_id"], sku_df["volume_cm3"]))
box_vol = dict(zip(box_df["box_id"], box_df["volume_cm3"]))

box_count = {b: 0 for b in box_vol}

orders = []
for sku, qty in monthly_demand.items():
    orders.extend([[sku]] * int(qty))

np.random.shuffle(orders)

while orders:
    group = orders[:np.random.choice([1, 2, 3])]
    orders = orders[len(group):]

    vol = sum(sku_vol[s[0]] for s in group)
    feasible = [(b, vol / v) for b, v in box_vol.items() if vol <= v]

    if feasible:
        chosen_box = max(feasible, key=lambda x: x[1])[0]
        box_count[chosen_box] += 1

proc_df = pd.DataFrame.from_dict(
    box_count, orient="index", columns=["Boxes Required"]
)

st.bar_chart(proc_df)
st.dataframe(proc_df)
