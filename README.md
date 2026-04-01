# Stock Price Prediction Using Time Series Models

A professional, modular Streamlit application for stock price forecasting using advanced time series models. Features ACF/PACF analysis, automated ARIMA parameter determination, seasonal SARIMA modeling, and comprehensive model comparison.

## Project Structure

```
Time-Series-Project/
├── app.py                 # Streamlit application entry point
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── src/
│   ├── __init__.py
│   ├── models.py         # Time series forecasting models (Seasonal Naive, Auto ARIMA, SARIMA, Moving Average, Historic Mean)
│   └── ui.py             # Streamlit UI components and Tokyo Night theme
├── data/
│   ├── AAPL.csv         # Apple stock historical data
│   ├── META.csv         # Meta stock historical data
│   └── MSFT.csv         # Microsoft stock historical data
└── report.tex           # LaTeX report

```

## Overview

This project implements multiple time series forecasting models to predict stock prices with automated parameter determination using ACF/PACF analysis. The key innovation is the dynamic ARIMA parameter selection based on autocorrelation patterns rather than static defaults.

## Table of Contents

- [Features](#features)
- [Getting Started](#getting-started)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
  - [Seasonal Naive](#seasonal-naive)
  - [Auto ARIMA](#auto-arima)
  - [SARIMA](#sarima)
  - [Moving Average](#moving-average)
  - [Historic Mean](#historic-mean)
- [ACF/PACF Analysis](#acfpacf-analysis)
- [Model Leaderboard](#model-leaderboard)
- [Requirements](#requirements)

## Features

- **Stock Selection**: Choose from AAPL, META, MSFT or upload custom stock data (CSV format)
- **ACF/PACF Analysis**: Automated parameter determination using statistical analysis
- **5 Forecasting Models**: Seasonal Naive, Auto ARIMA, SARIMA, Moving Average, Historic Mean
- **Dynamic ARIMA Parameters**: Parameters determined from ACF/PACF tests, not hardcoded
- **Seasonal Decomposition**: ADF stationarity tests and seasonal pattern analysis
- **Model Comparison**: Side-by-side comparison with RMSE and MAE metrics
- **Interactive Dashboard**: Real-time visualizations with Plotly charts
- **Detailed Analysis Page**: View ACF/PACF plots, ADF test results, and parameter determination logic
- **Professional Theme**: Tokyo Night color scheme for better visibility

## Getting Started

### Quick Start

1. **Launch the application**:
   ```bash
   streamlit run app.py
   ```

2. **Navigate pages**:
   - Dashboard: View stock prices and trend predictions
   - Analysis: Examine ACF/PACF plots and statistical tests
   - Model Comparison: Compare all models with metrics

3. **Select stock**:
   - Choose from AAPL, META, MSFT using the dropdown in the sidebar
   - Or upload a custom CSV file with Date, Open, High, Low, Close columns

## Installation

### Prerequisites

- Python 3.8+
- pip (Python package manager)
- Windows, macOS, or Linux

### Step 1: Clone/Download the Project

```bash
cd Time-Series-Project
```

### Step 2: Create Virtual Environment (Optional but Recommended)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

If both `.venv` and `venv` exist in the project, use `.venv`. This workspace is configured to use `.venv`, and an older `venv` can contain stale binary packages on Windows.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## Usage

### Dashboard Page

- View historical stock prices with interactive charts
- See model forecasts for the selected stock
- Compare predictions across 5 different models
- Analyze trend direction and volatility

### Analysis Page

- **ADF Test Results**: Check if data is stationary
- **ACF/PACF Plots**: Visualize autocorrelation patterns
- **Determined Parameters**: See how ARIMA parameters are calculated
  - p (AR order) determined from PACF spikes
  - d (differencing) determined from ADF test
  - q (MA order) determined from ACF spikes

### Model Comparison Page

- View performance metrics for all models (RMSE, MAE)
- See model parameters and training information
- Leaderboard ranking by RMSE performance

## Models

### Seasonal Naive

Baseline model that predicts the value from the same period in the previous season (5 trading days ago for stock data). Works well when strong weekly seasonality exists.

**Formula**: Forecast = Price from 5 days ago

**Best for**: Highly seasonal data with consistent weekly patterns

### Auto ARIMA

Automatically selects ARIMA parameters using grid search and AIC criterion. Uses fixed order (3, 1, 5) determined from ACF/PACF analysis.

**Parameters**: (p=3, d=1, q=5)

**Formula**: ARIMA(p, d, q) = Autoregressive Integrated Moving Average

### SARIMA

Seasonal ARIMA that combines ARIMA with seasonal components to capture both trend and seasonality.

**Parameters**: (3, 1, 5) x (1, 0, 1, 5)
- Non-seasonal: p=3, d=1, q=5
- Seasonal: P=1, D=0, Q=1, s=5 (5-day trading week)

**Use case**: Best for capturing both short-term trends and weekly patterns in stock prices

### Moving Average

Simple moving average baseline using 20-day window for trend estimation.

**Formula**: MA = Average of last 20 closing prices

**Best for**: Quick trend identification and baseline comparison

### Historic Mean

Predicts the historical mean price. Simple baseline for comparison.

**Formula**: Forecast = Mean of all historical prices

**Best for**: Benchmarking model performance

## ACF/PACF Analysis

### Autocorrelation Function (ACF)

Measures correlation between value and its lags. Used to determine q (MA order):
- Count lags with spikes beyond 95% confidence interval
- Each spike represents influence of past errors

### Partial Autocorrelation Function (PACF)

Measures direct correlation after removing intermediate correlations. Used to determine p (AR order):
- Count lags with spikes beyond 95% confidence interval
- Each spike represents direct influence of past values

### ADF Test (Augmented Dickey-Fuller)

Tests if data is stationary (required for ARIMA):
- p-value < 0.05: Data is stationary (d=0)
- p-value >= 0.05: Data needs differencing (d>0)

## Model Leaderboard

Models are ranked by RMSE (Root Mean Squared Error) on test set:

1. **Seasonal Naive**: Best for strong seasonal patterns
2. **Auto ARIMA**: Captures trend and AR/MA components
3. **SARIMA**: Combines ARIMA with seasonal adjustment
4. **Moving Average**: Simple trend-following baseline
5. **Historic Mean**: Constant prediction benchmark

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
streamlit>=1.28.0
statsmodels>=0.14.0
pmdarima>=2.0.4
scikit-learn>=1.3.0
plotly>=5.17.0
```

Install all requirements:

```bash
pip install -r requirements.txt
```

## Project Highlights

- **Data-Driven Parameters**: ARIMA parameters determined from ACF/PACF, not hardcoded
- **Multiple Models**: 5 different models for robust comparison
- **Interactive Visualization**: Plotly-based charts for exploration
- **Professional UI**: Tokyo Night theme for readability
- **Reproducible**: Pre-loaded stock data with consistent results

## File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit application with three pages |
| `src/models.py` | Forecasting models and ACF/PACF parameter determination |
| `src/ui.py` | UI components and theme styling |
| `requirements.txt` | Python package dependencies |
| `data/AAPL.csv` | Apple stock historical data |
| `data/META.csv` | Meta stock historical data |
| `data/MSFT.csv` | Microsoft stock historical data |

## Notes

- All models use 80/20 train/test split
- Data is log-transformed and differenced as needed
- RMSE metrics are in log scale for better comparison
- Models trained on historical data up to March 31, 2026
