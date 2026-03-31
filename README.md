# Stock Price Prediction Using Time Series Models

A clean, professional repo layout with a Streamlit UI, modular models, and reusable styling components.

## Project structure

- `app.py` : Streamlit application entry point
- `src/models.py` : forecasting model functions (MA, Auto ARIMA, SARIMA)
- `src/ui.py` : Streamlit UI helper functions and themes
- `docs/` : project documentation and usage guides
- `requirements.txt` : production dependencies (lightweight)
- `run_app.bat` : Windows quick-start script

This repository contains code for predicting stock prices using various time series models. The dataset used in this project is from NSE-TATAGLOBAL, which includes historical stock prices. The project demonstrates how to preprocess the data, check for stationarity, and apply different forecasting models including Moving Average, ARIMA, and SARIMA.

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Stock Selection](#stock-selection)
- [Data Import and Preprocessing](#data-import-and-preprocessing)
- [Stationarity Check](#stationarity-check)
- [Model Fitting](#model-fitting)
  - [Moving Average](#moving-average)
  - [ARIMA](#arima)
  - [SARIMA](#sarima)
- [Usage](#usage)
- [License](#license)

## Features

✨ **NEW: Dynamic Stock Selection**
- 📊 Select from multiple stocks via dropdown
- 📤 Upload new stock data files (CSV format)
- 🤖 AI-powered investment analysis with Google Gemini
- 📈 Compare ARIMA, SARIMA, and Moving Average models
- 📉 Technical analysis with ACF/PACF plots
- 💡 30/60/90-day trend analysis and support/resistance levels

## Stock Selection

### Quick Start:
1. Launch the app: `streamlit run app.py`
2. Open sidebar → "📈 Stock Selector"
3. Choose from available stocks, upload a CSV, **or fetch via API**
4. App automatically analyzes selected stock across all pages

### 🔄 Three Ways to Get Stock Data:

#### **Option 1: Select Existing Stock**
- Dropdown → Pick from available stocks
- Fastest option

#### **Option 2: Upload CSV File**
- Sidebar → "📤 Upload New Stock Data"
- File format: Date, Open, High, Low, Close, Volume
- Max date: Today (historical data only)

#### **Option 3: Fetch via API ⭐ NEW**
- Sidebar → "🔍 Fetch Stock Data via API"
- Enter stock ticker (e.g., `AAPL`, `TATASTEEL.NS`, `RELIANCE.NS`)
- Set date range
- Click "📥 Fetch Data from API"
- Data auto-downloads and loads!

**Popular Tickers:**
- US: `AAPL` (Apple), `GOOGL` (Google), `MSFT` (Microsoft), `AMZN` (Amazon)
- India: `TATASTEEL.NS`, `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`

📖 See [API_FETCHING_GUIDE.md](docs/API_FETCHING_GUIDE.md) for 60+ ticker symbols and [TICKER_QUICK_REFERENCE.md](docs/TICKER_QUICK_REFERENCE.md) for quick lookup.

## Prerequisites

Make sure you have the following Python packages installed:

- `pmdarima`
- `statsmodels`
- `prophet`
- `pandas-profiling`
- `seaborn`
- `numpy`
- `matplotlib`
- `sklearn`

You can install these packages using pip:

```bash
pip install pmdarima statsmodels prophet pandas-profiling seaborn numpy matplotlib sklearn
```

## Data Import and Preprocessing

1. **Import Dataset**

   ```python
   data = pd.read_csv(r'C:\Users\admin\Downloads\NSE-TATAGLOBAL.csv')
   ```

2. **Convert Date Column and Reverse Data**

   ```python
   data['Date'] = pd.to_datetime(data.Date, format='%Y-%m-%d')
   data = data.iloc[::-1]
   ```

3. **Set Date Column as Index**

   ```python
   data.set_index('Date', inplace=True)
   ```

## Stationarity Check

The stationarity of the time series is tested using the Augmented Dickey-Fuller (ADF) test. The series is transformed to make it stationary by applying a logarithmic transformation and differencing.

```python
def test_stationarity(timeseries):
    # Transformation to make the data stationary
    timeseries_log = np.log(timeseries)
    timeseries_log_diff = timeseries_log.diff().dropna()
    
    # Plot rolling statistics and perform ADF test
    ...
```

## Model Fitting

### Moving Average

This section uses a moving average method for prediction. The performance is evaluated using Root Mean Squared Error (RMSE).

```python
def moving_avg_prediction(data):
    ...
```

### ARIMA

Auto ARIMA is used for forecasting stock prices. The model automatically selects the best parameters for ARIMA.

```python
def arima_prediction(data):
    ...
```

### SARIMA

The Seasonal ARIMA (SARIMA) model is used to capture seasonality in the time series. The model is fitted with parameters for both non-seasonal and seasonal components.

```python
def sarima_prediction(data):
    ...
```

## Usage

1. **Load Data**

   ```python
   data = pd.read_csv('your_data.csv', parse_dates=True, index_col='Date')
   ```

2. **Run Forecasting Models**

   ```python
   moving_avg_prediction(data)
   arima_prediction(data)
   sarima_prediction(data)
   ```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
