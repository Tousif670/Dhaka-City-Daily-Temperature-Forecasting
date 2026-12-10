import streamlit as st
import requests
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from datetime import datetime, timedelta

# Set Page Config
st.set_page_config(
    page_title="Dhaka Weather Forecast Dashboard",
    page_icon="☀️",
    layout="wide"
)

# 1. Load cached resources
@st.cache_resource
def load_artifacts():
    # Load the Keras GRU Model
    model = tf.keras.models.load_model('weather_model.keras')
    # Load the feature scaler, target scaler, and feature column ordering
    payload = joblib.load('scalers.pkl')
    return model, payload

try:
    model, payload = load_artifacts()
    scaler_features = payload['scaler_features']
    scaler_target = payload['scaler_target']
    feature_cols = payload['feature_cols']
except Exception as e:
    st.error(f"Error loading serialized model artifacts: {e}")
    st.stop()

# 2. Sidebar Information
st.sidebar.title("📋 Project Information")
st.sidebar.markdown("""
**Dhaka Mean Temperature Forecasting Model**

This dashboard uses a deep learning **GRU Network** to forecast tomorrow's daily mean temperature based on a **30-day sliding lookback sequence** of weather observations.

### Model Architecture Comparison
""")

# Comparison metrics to display
comparison_data = {
    "Model": ["Baseline (Persistence)", "ANN", "LSTM", "GRU (Best)", "Transformer"],
    "Test MAE (°C)": [0.6887, 1.8154, 0.7781, 0.7300, 1.5927],
    "Parameters": [0, 17537, 20801, 16321, 2033],
    "Train Time (s)": [0.0, 21.14, 27.65, 24.79, 25.33]
}
df_comp = pd.DataFrame(comparison_data)
st.sidebar.dataframe(df_comp, hide_index=True)

st.sidebar.info(
    "**Key Insight**: The lookback sensitivity analysis verified that a **14-day window** provides "
    "the absolute optimal context balance (0.7141°C MAE). Long-term sequences (30 & 60 days) "
    "introduce historical weather noise which slightly degrades performance."
)

# 3. Fetch current live data from Open-Meteo
@st.cache_data(ttl=3600)  # Cache data for up to 1 hour
def fetch_recent_weather():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 23.8103,
        "longitude": 90.4125,
        "past_days": 60,
        "forecast_days": 1,
        "timezone": "Asia/Dhaka",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "precipitation_sum",
            "relative_humidity_2m_mean",
            "wind_speed_10m_max"
        ]
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.json()

# Main Content Area
st.title("☀️ Dhaka Temperature Forecast Dashboard")
st.write("Real-time operational forecast powered by an optimized recurrent neural network model trained on over 30 years of meteorological trends.")

try:
    with st.spinner("Fetching live meteorological sequences from Open-Meteo API..."):
        weather_json = fetch_recent_weather()
    
    # Convert response to DataFrame
    daily_raw = weather_json["daily"]
    df_live = pd.DataFrame(daily_raw)
    
    # Clean and parse date index
    df_live['date'] = pd.to_datetime(df_live['time'])
    df_live.set_index('date', inplace=True)
    df_live.drop(columns=['time'], inplace=True)
    
    # Ensure zero nulls
    df_live = df_live.interpolate(method='time')
    
    # Generate cyclical time components matching training
    df_live['month_sin'] = np.sin(2 * np.pi * df_live.index.month / 12.0)
    df_live['month_cos'] = np.cos(2 * np.pi * df_live.index.month / 12.0)
    
    # Ensure we sort the columns exactly matching training schema
    df_prepared = df_live[feature_cols].copy()
    
    # Slide and extract the most recent 30 complete days
    recent_30_days = df_prepared.tail(30)
    
    # Scale features
    scaled_features = scaler_features.transform(recent_30_days)
    model_input = np.expand_dims(scaled_features, axis=0) # Shape: (1, 30, 8)
    
    # 4. Predict Tomorrow's Mean Temp
    scaled_prediction = model.predict(model_input, verbose=0).flatten()
    prediction_celsius = scaler_target.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0]
    
    # Display high-level metric
    tomorrow_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🔮 Next-Day Forecast")
        st.metric(
            label=f
Predicted Mean Temperature ({tomorrow_date})",
            value=f"{prediction_celsius:.2f} °C",
            delta=f"{(prediction_celsius - recent_30_days['temperature_2m_mean'].iloc[-1]):+.2f} °C vs. Today"
        )
        st.write("**Recent Period Metrics:**")
        st.write(f"• Mean Temp Today: {recent_30_days['temperature_2m_mean'].iloc[-1]:.1f} °C")
        st.write(f"• Mean Humidity: {recent_30_days['relative_humidity_2m_mean'].iloc[-1]:.1f}%")
        st.write(f"• Max Wind Speed: {recent_30_days['wind_speed_10m_max'].iloc[-1]:.1f} km/h")
        st.write(f"• Precipitation: {recent_30_days['precipitation_sum'].iloc[-1]:.1f} mm")
        
    with col2:
        st.subheader("📈 Temperature Trend & Forecast")
        # Prepare historical mapping dataframe
        chart_df = recent_30_days[['temperature_2m_mean']].copy()
        chart_df.rename(columns={'temperature_2m_mean': 'Observed Temperature'}, inplace=True)
        
        # Insert prediction row
        pred_date = pd.to_datetime(tomorrow_date)
        chart_df.loc[pred_date] = [prediction_celsius]
        chart_df['Type'] = ['Observed'] * 30 + ['Forecasted']
        
        # Create explicit columns for line chart plotting
        chart_df.reset_index(inplace=True)
        st.line_chart(
            data=chart_df,
            x='date',
            y='Observed Temperature',
            use_container_width=True
        )

    # Data display tabs
    st.markdown("--- ")
    tab1, tab2 = st.tabs(["📊 Recent 30-day Observations Table", "📝 Preprocessing Payload Status"])
    
    with tab1:
        st.subheader("Latest Dhaka Observed Data")
        st.dataframe(recent_30_days, use_container_width=True)
        
    with tab2:
        st.subheader("Scale Mapping Configuration Details")
        st.write("**Ordered Features:**", feature_cols)
        st.write("**Feature Scaler Ranges:**", scaler_features.data_range_)
        st.write("**Target Scaler Minimum Value:**", scaler_target.data_min_)
        st.write("**Target Scaler Maximum Value:**", scaler_target.data_max_)

except Exception as e:
    st.error(f"Failed to process forecast details successfully: {e}")
