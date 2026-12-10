## 🚀 Live Demo

Explore our application here:

[🌤️ Dhaka City Daily Temperature Forecasting](https://dhaka-city-daily-temperature-forecasting.streamlit.app/)


# Dhaka City Daily Temperature Forecasting Using ANN, LSTM and GRU

A deep learning project that forecasts the **next-day mean temperature of Dhaka, Bangladesh** from the previous 30 days of weather data. Three architectures (ANN, LSTM, GRU) are compared against a simple persistence baseline, and the best model is deployed as a live Streamlit web app that fetches real, up-to-date weather data.

🔗 **Live App:** [Add your Streamlit link here](https://your-app-name.streamlit.app)

---

## Problem Statement

Accurate short-term temperature forecasting supports agriculture, public health (heatwave warnings), and energy demand planning in Dhaka, one of the most densely populated cities in the world. This project investigates how well recurrent deep learning models capture the temporal patterns of Dhaka's tropical monsoon climate, and whether they meaningfully outperform a naive "tomorrow = today" baseline.

## Dataset

| Item | Details |
|---|---|
| Source | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis based) |
| Location | Dhaka (23.8103° N, 90.4125° E) |
| Period | 1995-01-01 to 2025-12-31 (daily) |
| Variables | Max, min and mean temperature, precipitation, mean relative humidity, max wind speed |
| Target | Next-day mean temperature (°C) |

The data is publicly available and downloaded directly through the API, so no manual download or API key is required.

## Methodology

**1. Preprocessing**
- Missing values filled with time-based interpolation
- Cyclical month features (`month_sin`, `month_cos`) to capture seasonality
- Chronological split (no shuffling) to prevent data leakage:
  - Train: 1995–2018
  - Validation: 2019–2021
  - Test: 2022–2025
- MinMax scaling fitted on the training set only
- Sliding window of the past 30 days used as input

**2. Models**

| Model | Justification |
|---|---|
| Persistence baseline | Predicts tomorrow = today; a model must beat this to be useful |
| ANN | Feed-forward network with no temporal memory; tests whether sequence modelling is needed |
| LSTM | Gated memory cells capture long-term dependencies in time series |
| GRU | Lighter gated architecture with fewer parameters than LSTM |

All models were trained with the Adam optimizer, MSE loss, and early stopping on validation loss.

**3. Evaluation metrics:** MAE, RMSE (°C) and R² on the unseen test set.

## Results

| Model | MAE (°C) | RMSE (°C) | R² | Parameters | Training Time (s) |
|---|---|---|---|---|---|
| Persistence | – | – | – | – | – |
| ANN | – | – | – | – | – |
| LSTM | – | – | – | – | – |
| GRU | – | – | – | – | – |

*(Fill in with your results from the notebook.)*

**Best model:** _Add model name here_

### Visualizations
Add your plots to an `images/` folder and reference them here:

```markdown
![Actual vs Predicted](images/actual_vs_predicted.png)
![Model Comparison](images/model_comparison.png)
```

## Web Application

The Streamlit app:
- Fetches the last 60 days of live Dhaka weather data from the Open-Meteo Forecast API
- Applies the same preprocessing and scaling used during training
- Predicts tomorrow's mean temperature with the best trained model
- Displays the prediction along with a chart of the recent 30-day temperature trend

## Project Structure

```
dhaka-temperature-forecasting/
├── app.py                 # Streamlit web application
├── requirements.txt       # Python dependencies
├── weather_model.keras    # Trained best model
├── scalers.pkl            # Fitted feature and target scalers
├── notebook.ipynb         # Full training and analysis notebook
└── README.md
```

## How to Run Locally

```bash
git clone https://github.com/your-username/dhaka-temperature-forecasting.git
cd dhaka-temperature-forecasting
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Uses data for a single city only; results may not generalize to other climates
- ERA5 reanalysis data is a modelled estimate, not direct weather-station measurements
- Forecasts only one day ahead; error grows for longer horizons
- Extreme events (cyclones, sudden heatwaves) are rare in the training data and harder to predict
- The live app depends on the availability of the Open-Meteo API

## Future Work

- Multi-day (e.g., 7-day) forecasting
- Multi-city or nationwide models for Bangladesh
- Transformer-based and hybrid CNN-LSTM architectures
- Forecasting air quality (PM2.5) alongside temperature

## Tools & Technologies

Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Streamlit, Google Colab, Open-Meteo API

## Author

**Your Name**
Deep Learning Lab Project, [Your University]
Course Instructor: [Sir's Name]
