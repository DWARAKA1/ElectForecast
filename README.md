# ElectForecast - Household Electricity Demand Forecasting

Short-term electricity consumption prediction for a single household using machine learning.

## Features

- **Data Analysis**: Comprehensive EDA of household power consumption
- **Forecasting Model**: Random Forest-based short-term demand prediction
- **Web Interface**: Interactive Streamlit app for real-time forecasting
- **Time Series Features**: Lag variables, rolling averages, temporal patterns

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Model & Generate Forecast
```bash
python run_forecast.py
```

### 3. Launch Web App
```bash
streamlit run streamlit.py
```

## Files

- `forecast_model.py` - Core forecasting model class
- `train_forecast.py` - Model training and evaluation script
- `run_forecast.py` - Quick forecast runner script
- `streamlit.py` - Streamlit web application
- `eda_notebook.ipynb` - Exploratory data analysis notebook
- `main.py` - Main entry point
- `pyproject.toml` - Project configuration and dependencies

## Model Performance

The Random Forest model uses:
- **Features**: Power consumption lags, rolling averages, time features
- **Forecast Horizon**: 1-72 hours ahead
- **Accuracy**: ~0.3 kW MAE on test data

## Dataset

UCI Household Electric Power Consumption Dataset:
- 2M+ records from 2006-2010
- 1-minute resolution measurements
- 7 power consumption variables

## Usage

```python
from forecast_model import ElectricityForecaster

# Train model
forecaster = ElectricityForecaster()
forecaster.train(df)

# Generate 24-hour forecast
predictions = forecaster.predict(df, steps=24)
```