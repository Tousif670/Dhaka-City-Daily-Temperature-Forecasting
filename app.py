import datetime as dt

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from tensorflow import keras

# ---------------- Page config ----------------
st.set_page_config(
    page_title="Dhaka Temperature Forecast",
    page_icon="🌡️",
    layout="centered",
)

LAT, LON = 23.8103, 90.4125
TIMEZONE = "Asia/Dhaka"
API_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

# Default feature order used in training (used only if the scaler
# does not store feature names itself)
DEFAULT_FEATURES = WEATHER_VARS + ["month_sin", "month_cos"]


# ---------------- Load model and scalers ----------------
@st.cache_resource
def load_artifacts():
    model = keras.models.load_model("weather_model.keras")
    scalers = joblib.load("scalers.pkl")

    feature_scaler, target_scaler, features = None, None, None

    if isinstance(scalers, dict):
        values = list(scalers.values())
        for key, val in scalers.items():
            k = key.lower()
            if "feature" in k and "scaler" in k:
                feature_scaler = val
            elif "target" in k:
                target_scaler = val
            elif k in ("features", "feature_names", "feature_cols", "columns"):
                features = list(val)
        if feature_scaler is None or target_scaler is None:
            scaler_objs = [v for v in values if hasattr(v, "transform")]
            feature_scaler, target_scaler = scaler_objs[0], scaler_objs[1]
    else:
        feature_scaler, target_scaler = scalers[0], scalers[1]
        if len(scalers) > 2:
            features = list(scalers[2])

    if features is None and hasattr(feature_scaler, "feature_names_in_"):
        features = list(feature_scaler.feature_names_in_)
    if features is None:
        features = DEFAULT_FEATURES

    return model, feature_scaler, target_scaler, features


# ---------------- Fetch live data ----------------
@st.cache_data(ttl=3600)
def fetch_recent_weather():
    params = {
        "latitude": LAT,
        "longitude": LON,
        "daily": ",".join(WEATHER_VARS),
        "past_days": 60,
        "forecast_days": 1,
        "timezone": TIMEZONE,
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    daily = response.json()["daily"]

    df = pd.DataFrame(daily)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    df = df.interpolate(method="time").ffill().bfill()

    month = df.index.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    return df


# ---------------- App UI ----------------
st.title("🌡️ Dhaka Daily Temperature Forecast")
st.write(
    "Predicts **tomorrow's mean temperature** in Dhaka using a deep "
    "learning model trained on 30 years of weather data. Live data is "
    "fetched from the Open-Meteo API."
)

with st.sidebar:
    st.header("About the Project")
    st.write("**Models compared:** Persistence baseline, ANN, LSTM, GRU")
    st.write("**Input:** Past 30 days of weather data")
    st.write("**Target:** Next-day mean temperature (°C)")
    st.write("**Data source:** Open-Meteo (ERA5 based)")
    st.write("**Training period:** 1995 to 2018")
    st.write("**Test period:** 2022 to 2025")
    st.caption("Deep Learning Lab Project")

try:
    model, feature_scaler, target_scaler, features = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model or scalers: {e}")
    st.stop()

try:
    df = fetch_recent_weather()
except Exception as e:
    st.error(f"Could not fetch live weather data: {e}")
    st.stop()

missing = [f for f in features if f not in df.columns]
if missing:
    st.error(f"These features are missing from the live data: {missing}")
    st.stop()

# Window length from the model's input shape (fallback 30)
window = model.input_shape[1] or 30
recent = df[features].tail(window)

if len(recent) < window:
    st.error(f"Not enough recent data. Need {window} days.")
    st.stop()

# Scale, predict and convert back to °C
scaled = feature_scaler.transform(recent)
X = np.expand_dims(scaled, axis=0).astype("float32")
pred_scaled = model.predict(X, verbose=0)
pred_temp = float(target_scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0])

last_date = recent.index[-1].date()
tomorrow_date = last_date + dt.timedelta(days=1)
today_temp = float(recent["temperature_2m_mean"].iloc[-1])
change = pred_temp - today_temp

# ---------------- Show prediction ----------------
st.subheader("Forecast")
col1, col2 = st.columns(2)
col1.metric(
    label=f"Predicted Mean Temperature ({tomorrow_date})",
    value=f"{pred_temp:.1f} °C",
    delta=f"{change:+.1f} °C vs {last_date}",
)
col2.metric(
    label=f"Mean Temperature on {last_date}",
    value=f"{today_temp:.1f} °C",
)

# ---------------- Chart ----------------
st.subheader("Last 30 Days and Forecast")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(
    recent.index,
    recent["temperature_2m_mean"],
    marker="o",
    markersize=3,
    label="Actual mean temperature",
)
ax.scatter(
    [pd.Timestamp(tomorrow_date)],
    [pred_temp],
    color="red",
    s=80,
    zorder=5,
    label="Forecast",
)
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.grid(alpha=0.3)
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)

# ---------------- Recent data table ----------------
st.subheader("Recent Weather Data")
show_cols = [c for c in WEATHER_VARS if c in df.columns]
table = recent[show_cols].iloc[::-1].round(1)
table.index = table.index.date
st.dataframe(table, use_container_width=True)

st.caption(
    "Note: The latest day's values may include short-term forecast data "
    "from Open-Meteo. Predictions are for educational purposes."
)
