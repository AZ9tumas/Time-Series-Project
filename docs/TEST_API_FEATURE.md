# 🧪 Test API Fetching Feature

## Step-by-Step Test Guide

### Prerequisites
- App is running at http://localhost:8502
- Ollama running (only needed for AI Insights page)

### Test 1: Fetch Apple Stock (US)

**Steps:**
1. Open app → http://localhost:8502
2. Left sidebar → "🔍 Fetch Stock Data via API"
3. Enter ticker: `AAPL`
4. Leave dates as default (last 1 year)
5. Click "📥 Fetch Data from API"

**Expected Results:**
- ✅ Message: "_Successfully fetched X days of data for AAPL_"
- ✅ Message: "_Data saved as: AAPL.csv_"
- ✅ AAPL appears in dropdown "📊 Select a stock"
- ✅ Dashboard shows Apple stock data
- ✅ All pages (Dashboard, Analysis, AI Insights, Model Comparison) work with AAPL

---

### Test 2: Fetch Indian Stock (Tata Steel)

**Steps:**
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Enter ticker: `TATASTEEL.NS` (note the `.NS` suffix!)
3. Click "📥 Fetch Data from API"

**Expected Results:**
- ✅ Successfully fetches Tata Steel data
- ✅ Saves as TATASTEEL.NS.csv
- ✅ Appears in dropdown
- ✅ All analysis pages work

**Note:** Indian stocks MUST have `.NS` (NSE) or `.BO` (BSE) suffix!

---

### Test 3: Custom Date Range

**Steps:**
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Ticker: `GOOGL`
3. Change dates:
   - Start: 2024-01-01
   - End: 2024-12-31
4. Click "📥 Fetch Data from API"

**Expected Results:**
- ✅ Fetches only 2024 data for Google
- ✅ Data shows approximately 252 trading days
- ✅ Saves as GOOGL.csv

---

### Test 4: Error Handling - Invalid Ticker

**Steps:**
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Enter: `INVALID123TICKER`
3. Click "📥 Fetch Data from API"

**Expected Results:**
- ✅ Error message: "_No data found for ticker_"
- ✅ Helpful hint: "_Check ticker symbol is correct_"
- ✅ No file created
- ✅ No crash, app remains functional

---

### Test 5: Error Handling - Empty Ticker

**Steps:**
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Leave ticker empty
3. Click "📥 Fetch Data from API"

**Expected Results:**
- ✅ Warning: "_Please enter a ticker symbol_"
- ✅ No API call made
- ✅ App functional

---

### Test 6: Switch Between Stocks

**Steps:**
1. Fetch AAPL (Apple)
2. Fetch TATASTEEL.NS (Tata Steel)
3. Fetch GOOGL (Google)
4. Use dropdown to switch between them
5. Monitor Dashboard, Analysis pages

**Expected Results:**
- ✅ All three stocks in dropdown
- ✅ Switching updates all pages instantly
- ✅ Each stock shows correct data
- ✅ Predictions differ for each stock

---

### Test 7: Dashboard with Fetched Data

**After fetching AAPL, navigate to Dashboard:**

**Expected Results:**
- ✅ "Selected Stock: AAPL" appears at top
- ✅ Data range shows correct dates
- ✅ Current price displayed
- ✅ 30-day change percentage shown
- ✅ Price chart displays correctly
- ✅ All 4 metrics show (Current Price, High/Low, 30-day Change)

---

### Test 8: Analysis Page with Fetched Data

**After fetching TATASTEEL.NS, navigate to Analysis:**

**Expected Results:**
- ✅ ACF/PACF plots display
- ✅ Stationarity test (Augmented Dickey-Fuller) shows results
- ✅ Decomposition plot shows trend, seasonality, residuals
- ✅ Data table displays first few rows
- ✅ No errors in console

---

### Test 9: Model Comparison with Fetched Data

**After fetching GOOGLEL, navigate to Model Comparison:**

**Expected Results:**
- ✅ ARIMA model trains and shows predictions
- ✅ SARIMA model trains and shows predictions
- ✅ Moving Average shows predictions
- ✅ Comparison plots display
- ✅ Model metrics (MSE, MAE) calculated
- ✅ Model comparison shows clearly

---

### Test 10: AI Insights with Fetched Data

**After fetching RELIANCE.NS, navigate to AI Insights (with Ollama running):**

**Expected Results:**
- ✅ "Generate AI Report" button functional
- ✅ Connects to Ollama
- ✅ Shows 30/60/90-day analysis
- ✅ Displays trend analysis
- ✅ Shows support/resistance levels
- ✅ AI recommendation appears

---

## Common Issues & Solutions

### Issue: "No data found for ticker"
- ❌ Problem: Ticker symbol wrong
- ✅ Solution: Check spelling, verify on Yahoo Finance
- ✅ Solution: For Indian stocks, add `.NS` suffix

### Issue: Only gets 10-20 data points
- ❌ Problem: Stock is new or had trading halts
- ✅ Solution: Try a different, more established stock
- ✅ Solution: Extend date range (try 5 years)

### Issue: Holidays/Weekends show gaps
- ✅ Normal! yfinance only returns trading days
- ✅ Gaps are expected and handled automatically

### Issue: Files save but don't appear in dropdown
- ✅ Solution: Check `data/` folder for CSV files
- ✅ Solution: Refresh app (Ctrl+R in browser)
- ✅ Solution: Rerun app

---

## Performance Expectations

| Action | Time | Notes |
|--------|------|-------|
| Fetch 1 year AAPL | 2-5 sec | Fast |
| Fetch 5 years TATASTEEL.NS | 3-8 sec | Regular |
| Train ARIMA on fetched data | 5-15 sec | Depends on data size |
| Generate AI report | 10-30 sec | Depends on Ollama speed |

---

## Data File Locations

After fetching, files save to:
```
data/
├── AAPL.csv
├── TATASTEEL.NS.csv
├── GOOGL.csv
├── RELIANCE.NS.csv
├── NSE-TATAGLOBAL.csv
└── SAMPLE_STOCK.csv
```

Each file contains: Date, Open, High, Low, Close, Volume

---

## Verification Checklist

- [ ] App launches successfully
- [ ] Can fetch AAPL (US stock)
- [ ] Can fetch TATASTEEL.NS (Indian stock)
- [ ] Can fetch with custom date range
- [ ] Invalid ticker shows error
- [ ] Can switch between fetched stocks
- [ ] Dashboard displays fetched data
- [ ] Analysis page works with fetched data
- [ ] Model Comparison trains all 3 models
- [ ] AI Insights generates report (if Ollama running)

---

## Next Steps

After passing all tests:
1. Fetch your favorite stocks
2. Compare predictions across different sectors
3. Use AI insights for investment analysis
4. Monitor actual vs predicted prices
5. Adjust date ranges for different time horizons

**Enjoy predicting! 🚀**
