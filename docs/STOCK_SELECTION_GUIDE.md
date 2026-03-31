# Stock Selection Guide

## Overview
The Stock Price Prediction application now supports dynamic stock selection. You can easily switch between different stocks or add new ones!

## How to Use

### 1. **Select a Stock from Dropdown**
- Open the app at `http://localhost:8501`
- Look at the **left sidebar** under "📈 Stock Selector"
- Click the dropdown to see all available stocks
- Select any stock from the list

**Currently Available Stocks:**
- NSE-TATAGLOBAL (default)

### 2. **Upload a New Stock Data File**
To predict for a different stock:
1. Prepare a CSV file with stock data containing these columns:
   - `Date` (format: YYYY-MM-DD) - e.g., 2023-01-15
   - `Open` - Opening price
   - `High` - Highest price of the day
   - `Low` - Lowest price of the day
   - `Close` - Closing price
   - `Volume` - Trading volume

2. In the sidebar, under "📤 Upload New Stock Data":
   - Click "Browse files"
   - Select your CSV file
   - The file will be saved and automatically selected

3. Example CSV format:
   ```
   Date,Open,High,Low,Close,Volume
   2023-01-02,150.25,152.50,149.80,152.00,1000000
   2023-01-03,152.10,154.25,151.90,153.75,950000
   2023-01-04,153.50,155.00,152.85,154.20,1150000
   ```

### 3. **Where Stock Files Are Stored**
- All uploaded stock files are saved in the `data/` folder
- Files are in CSV format: `data/STOCKNAME.csv`

## Available Features for Each Stock

Once you select or upload a stock, you can explore:

### 📊 Dashboard
- Current stock price
- 30-day price change percentage
- Average price range
- Recent price trends
- Interactive price chart

### 🔍 Analysis
- ACF/PACF plots (autocorrelation analysis)
- Stationarity tests (Augmented Dickey-Fuller)
- Seasonal decomposition
- Trend identification

### 🤖 AI Insights
- AI-powered investment analysis
- 30/60/90-day metrics
- Trend analysis and strength
- Support and resistance levels
- Market momentum assessment
- Risk evaluation

### 📈 Model Comparison
- ARIMA model predictions
- SARIMA model predictions
- Moving Average predictions
- Model performance metrics (MSE, MAE)
- Visual comparison charts

## Data Requirements

✅ **Required columns:**
- Date (in YYYY-MM-DD format)
- Open, High, Low, Close, Volume

✅ **Good to have:**
- At least 30-60 days of historical data for accurate predictions
- More data = better model training

❌ **What to avoid:**
- Missing values in required columns
- Inconsistent date formats
- Non-numeric values in price/volume columns

## Troubleshooting

### "No stock data files found"
- The `data/` folder is empty
- **Solution:** Upload a CSV file using the upload section

### Stock won't load
- CSV file format might be incorrect
- Date column might not be in YYYY-MM-DD format
- **Solution:** Check the CSV format matches the example above

### Wrong predictions
- Insufficient historical data
- Data has gaps or missing values
- **Solution:** Provide more data (ideally 1-2 years of daily data)

## Sample Stock Data File

To get started, you can download stock data from:
- **NSE (Indian stocks):** https://www.nseindia.com/
- **Yahoo Finance:** https://finance.yahoo.com/
- **Google Finance:** https://www.google.com/finance/
- **Alpha Vantage API:** https://www.alphavantage.co/ (free tier available)

Export as CSV with Date, Open, High, Low, Close, Volume columns.

## Tips for Best Results

1. **More Historical Data = Better Predictions**
   - Use 1-2 years of daily data minimum
   - ARIMA/SARIMA models learn patterns from history

2. **Consistent Data Quality**
   - Ensure no missing dates (weekends/holidays are OK)
   - Remove any corrupted rows

3. **Check Date Range**
   - Sidebar shows your data range
   - Confirm it covers the period you want to analyze

4. **Switch Between Stocks Easily**
   - Dropdown at top of sidebar
   - All pages automatically update
   - No manual reloading needed

## Next Steps

- Upload stock data for companies you want to track
- Compare analysis across different stocks
- Use AI insights to make investment decisions
- Monitor predictions vs actual prices
