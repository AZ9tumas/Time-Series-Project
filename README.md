# Stock Price Prediction Using Time Series Models

This repository contains code for predicting stock prices using various time series models. The dataset used in this project is from NSE-TATAGLOBAL, which includes historical stock prices. The project demonstrates how to preprocess the data, check for stationarity, and apply different forecasting models including Moving Average, ARIMA, and SARIMA.

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Stock Selection](#stock-selection)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [License](#license)

## Features

✨ **NEW: Dynamic Stock Selection**
- 📊 Select from multiple stocks via dropdown
- 📤 Upload new stock data files (CSV format)
- 🤖 AI-powered investment analysis with Ollama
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

📖 See [API_FETCHING_GUIDE.md](docs/API_FETCHING_GUIDE.md) for 60+ ticker symbols.

## Prerequisites

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Launch the app:
   ```bash
   streamlit run app.py
   ```
2. Open the sidebar and select a stock (dropdown, CSV upload, or API fetch)
3. Explore the four pages:
   - **Dashboard** — price chart, key metrics
   - **Analysis** — seasonal decomposition, ADF stationarity test
   - **Model Comparison** — train & compare Moving Average, ARIMA, SARIMA
   - **AI Insights** — Ollama-powered investment analysis (requires Ollama running locally)

## Project Structure

```
app.py                 # Main Streamlit application
requirements.txt       # Python dependencies
run_app.bat            # Windows one-click startup
README.md
LICENSE
src/
    __init__.py
    models.py          # ML models (MA, ARIMA, SARIMA)
    ui.py              # UI styling & components
docs/
    API_FETCHING_GUIDE.md    # Ticker symbols & API reference
    FEATURES_OVERVIEW.md     # Feature tour & quick start
    TEST_API_FEATURE.md      # Testing guide
```

## License

This project is licensed under the GPL-3.0 License — see the [LICENSE](LICENSE) file for details.
