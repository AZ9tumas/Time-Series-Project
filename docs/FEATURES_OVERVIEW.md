# 📊 Stock Price Prediction AI - Complete Feature Overview

## 🎯 What This App Does

Predict stock prices using advanced machine learning models (ARIMA, SARIMA, Moving Average) combined with AI-powered investment analysis.

---

## ✨ Latest Feature: API Stock Data Fetching ⭐

### No More Manual Downloads!

**Old Way:**
1. Download CSV from Yahoo/Google Finance
2. Save to folder
3. Upload to app
4. Wait...

**New Way:**
1. Enter stock ticker: `AAPL` or `TATASTEEL.NS`
2. Click one button: "📥 Fetch Data from API"
3. Done! Data auto-downloads and loads ✅

### How It Works:
```
User enters ticker (e.g., AAPL)
    ↓
App connects to yfinance API
    ↓
yfinance fetches data from Yahoo Finance
    ↓
Data auto-saves to data/AAPL.csv
    ↓
Stock appears in dropdown
    ↓
All pages analyze selected stock
```

---

## 🎮 Three Ways to Load Stock Data

### **1️⃣ Select from Dropdown** (Existing Stocks)
```
Sidebar → "📈 Stock Selector"
Select: NSE-TATAGLOBAL, AAPL, TATASTEEL.NS, etc.
```
✅ **Best for:** Quick switching between known stocks

### **2️⃣ Upload CSV File**
```
Sidebar → "📤 Upload New Stock Data"
Format: Date, Open, High, Low, Close, Volume
```
✅ **Best for:** Custom datasets, private data

### **3️⃣ Fetch via API** ⭐ NEW
```
Sidebar → "🔍 Fetch Stock Data via API"
Enter: AAPL, TATASTEEL.NS, GOOGL, etc.
Set dates → Click → Done!
```
✅ **Best for:** Any publicly traded stock, no manual work

---

## 📑 Four Analysis Pages

### **📊 Dashboard**
**What you see:**
- Current stock price
- 30-day price change (%)
- 52-week high/low
- Average price range
- Interactive price chart
- Volume analysis

**Use case:** Quick stock overview

---

### **🔍 Analysis**
**What you see:**
- ACF/PACF autocorrelation plots
- Stationarity test (ADF)
- Seasonal decomposition (Trend, Seasonality, Residuals)
- Raw data table
- Statistical properties

**Use case:** Understand time series properties before modeling

---

### **🤖 AI Insights** ⭐
**What you see:**
- Market Momentum & Trend Analysis
- Risk Assessment & Volatility
- Investment Recommendation with price targets
- 30/60/90-day metrics
- Support & Resistance levels
- AI-powered analysis using Ollama (local LLM)

**Use case:** Get actionable investment insights powered by AI

**Requirements:** Ollama running locally with Llama2 model

---

### **📈 Model Comparison**
**What you see:**
- ARIMA predictions
- SARIMA predictions  
- Moving Average predictions
- Performance metrics (MSE, MAE)
- Side-by-side comparison charts
- Model accuracy ranking

**Use case:** Compare different forecasting models

---

## 🛠️ Technical Specifications

### **Time Series Models**
- **ARIMA** (AutoRegressive Integrated Moving Average)
- **SARIMA** (Seasonal ARIMA)
- **Moving Average** (Simple trend following)

### **Data Sources**
- User uploads (CSV files)
- **yfinance API** (Yahoo Finance) - NEW!
- Supports 60+ stock exchanges globally

### **Supported Stock Exchanges**
- **US:** NASDAQ, NYSE, AMEX
- **India:** NSE, BSE
- **UK:** LSE
- **Canada:** TSX
- **Japan:** TSE
- **Hong Kong:** HKEX
- **Singapore:** SGX
- **Australia:** ASX
- **And many more...**

### **Technology Stack**
- Frontend: Streamlit
- Backend: Python
- Time Series: statsmodels, pmdarima
- Data Processing: pandas, numpy
- Visualization: matplotlib, seaborn
- ML: scikit-learn
- API: yfinance
- AI: Ollama (local LLM)

---

## 📈 Stock Examples Ready to Use

### **US Tech**
```
AAPL    Apple
MSFT    Microsoft
GOOGL   Google
AMZN    Amazon
TSLA    Tesla
NVDA    Nvidia
META    Meta
```

### **India Blue Chips**
```
RELIANCE.NS      Reliance Industries
TATASTEEL.NS     Tata Steel
TCS.NS           Tata Consulting
INFY.NS          Infosys
HDFCBANK.NS      HDFC Bank
ICICIBANK.NS     ICICI Bank
MARUTI.NS        Maruti Suzuki
```

### **Finance & Banking**
```
JPM             JPMorgan (US)
GS              Goldman Sachs (US)
AXISBANK.NS     Axis Bank (India)
BAJAJFINSV.NS   Bajaj Finance (India)
```

---

## 🚀 Quick Start (5 minutes)

### **Step 1: Start App**
```bash
cd c:\Users\dixit\stock-price-prediction-ARIMA-SARIMA
streamlit run app.py
```

### **Step 2: Fetch Stock Data**
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Enter: `AAPL` (or any ticker)
3. Click "📥 Fetch Data from API"
4. Wait for ✅ confirmation

### **Step 3: Explore Pages**
1. **📊 Dashboard** → See current price & trends
2. **🔍 Analysis** → Understand time series properties
3. **📈 Model Comparison** → See predictions from 3 models
4. **🤖 AI Insights** → Get AI investment analysis (needs Ollama)

---

## 📊 Sample Analysis Workflow

### **Example: Analyze Apple (AAPL)**

```
1. Fetch AAPL data
   Time: 2-5 seconds
   
2. Dashboard
   See: $178.50 current price, +15% in 30 days
   
3. Analysis
   Understand: Non-stationary trend with seasonality
   
4. Model Comparison
   Compare: ARIMA predicts $185, SARIMA $182, MA $179
   Accuracy: SARIMA has lowest error (MAE=2.5)
   
5. AI Insights (Ollama needed)
   "Market shows strong uptrend with 78% confidence.
    Support at $170, Resistance at $190.
    Recommendation: BUY with 6-month target of $195."
```

---

## 💾 File Organization

```
project/
├── app.py                           # Main Streamlit app
├── data/                            # Stock CSV files
│   ├── NSE-TATAGLOBAL.csv
│   ├── AAPL.csv
│   ├── TATASTEEL.NS.csv
│   ├── GOOGL.csv
│   └── SAMPLE_STOCK.csv
├── requirements.txt                 # Python packages
├── README.md                        # Main documentation
├── docs/                            # Documentation files
│   ├── API_FETCHING_GUIDE.md        # 60+ ticker symbols
│   ├── TICKER_QUICK_REFERENCE.md    # Quick lookup
│   ├── STOCK_SELECTION_GUIDE.md     # CSV upload guide
│   ├── STREAMLIT_GUIDE.md           # Streamlit app details
│   ├── FEATURES_OVERVIEW.md         # Feature Overview
│   └── TEST_API_FEATURE.md          # Testing guide
├── src/                             # Source code
│   ├── models.py                    # Model training functions
│   └── ui.py                        # UI rendering elements
---

## ⚙️ Setup Requirements

### **Python Packages**
```
streamlit==1.28.1
pandas>=2.2.0
numpy==1.26.4
matplotlib==3.10.8
seaborn==0.13.2
statsmodels==0.14.6
pmdarima==2.1.1
scikit-learn>=1.4.0
yfinance>=0.2.32      ← NEW for API fetching
requests>=2.31.0
python-dotenv==1.0.0
```

### **Optional: For AI Insights**
- Ollama running locally
- Llama2 model downloaded
- Running at: http://localhost:11434

---

## 🎯 Use Cases

### **1. Investment Research**
```
Fetch RELIANCE.NS → Analyze → Get AI prediction
```

### **2. Compare Stocks**
```
Fetch TATASTEEL.NS, JSWSTEEL.NS, JSASTEEL.NS
Compare models on same sector
```

### **3. Portfolio Monitoring**
```
Fetch 5-10 stocks you own
Monitor predictions vs actual prices
Adjust holdings based on insights
```

### **4. Trading Strategy Development**
```
Test ARIMA vs SARIMA vs MA on different stocks
Find which model works best for your strategy
```

### **5. Educational Learning**
```
Understand time series analysis
Learn ARIMA, SARIMA modeling
Practice with real market data
```

---

## 📚 Documentation Files

| File | Purpose |
|------|---------|
| [README.md](../README.md) | Overview & installation |
| [API_FETCHING_GUIDE.md](API_FETCHING_GUIDE.md) | 60+ ticker symbols, exchanges |
| [TICKER_QUICK_REFERENCE.md](TICKER_QUICK_REFERENCE.md) | Quick ticker lookup |
| [STOCK_SELECTION_GUIDE.md](STOCK_SELECTION_GUIDE.md) | CSV upload instructions |
| [TEST_API_FEATURE.md](TEST_API_FEATURE.md) | Step-by-step testing guide |
| [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) | Streamlit app details |

---

## ⚡ Performance Metrics

| Operation | Time | Notes |
|-----------|------|-------|
| Fetch 1-year data | 2-5 sec | Via yfinance API |
| Load dashboard | <1 sec | Instant |
| Run analysis | 2-3 sec | ACF/PACF computations |
| Train ARIMA | 5-15 sec | Auto parameter selection |
| Train SARIMA | 10-30 sec | Seasonal optimization |
| Train Moving Average | <1 sec | Instant |
| Generate AI report | 10-30 sec | Depends on Ollama |

---

## 🔄 Typical User Journey

```
Day 1: Setup
├─ Install dependencies
├─ Start Ollama (optional)
└─ Launch app

Day 2-3: Exploration
├─ Fetch AAPL, Tesla, Google
├─ Explore Dashboard
├─ Compare models
└─ Read insights

Week 1: Analysis
├─ Analyze favorite stocks
├─ Study AI recommendations
├─ Compare year-over-year
└─ Test different date ranges

Week 2+: Production
├─ Monitor predictions
├─ Track accuracy
├─ Refine strategies
└─ Generate reports
```

---

## 🎓 Learning Resources

### **Understanding Time Series**
- www.statsmodels.org (statsmodels documentation)
- www.machinelearningmastery.com (tutorials)
- www.coursera.org (time series courses)

### **Stock Market Data**
- Yahoo Finance: https://finance.yahoo.com/
- NSE India: https://www.nseindia.com/
- Your broker's data/API

### **Python Libraries**
- yfinance: https://github.com/ranaroussi/yfinance
- statsmodels: https://www.statsmodels.org/
- Streamlit: https://docs.streamlit.io/

---

## 🚀 Next Steps

1. **Try Example Stocks**
   - Fetch AAPL, TATASTEEL.NS, GOOGL
   - Compare predictions

2. **Fetch Your Own Stocks**
   - Company you work for
   - Stocks in your portfolio
   - Competitors in an industry

3. **Deep Dive Analysis**
   - Read API_FETCHING_GUIDE.md
   - Explore different sectors
   - Compare time periods

4. **Advanced Usage**
   - Enable Ollama for AI insights
   - Analyze custom datasets
   - Test with different date ranges

---

## 💡 Pro Tips

✅ **DO:**
- Use 1+ year of data for better predictions
- Compare multiple models
- Check predictions vs actual prices
- Analyze before making investment decisions
- Use large-cap stocks for reliability

❌ **DON'T:**
- Rely solely on model predictions
- Use penny stocks (too volatile)
- Ignore market fundamentals
- Use very short date ranges (<3 months)
- Make investment decisions without research

---

## 🆘 Troubleshooting

**App won't start?**
- Check Python version: 3.8+
- Install requirements: `pip install -r requirements.txt`
- Check port 8501/8502 not in use

**Can't fetch stock data?**
- Check internet connection
- Verify ticker symbol
- For Indian stocks: add `.NS` suffix
- Try a different stock to test connection

**Predictions look wrong?**
- Ensure enough data points (250+)
- Check for stock splits/dividends
- Try different date ranges
- Use larger, established companies

**AI Insights not working?**
- Ollama must be running locally
- Check Ollama at http://localhost:11434
- Ensure Llama2 model is downloaded

---

## 📞 Support

- **yfinance Issues:** https://github.com/ranaroussi/yfinance/issues
- **Streamlit Help:** https://discuss.streamlit.io/
- **Statsmodels Q&A:** https://stackoverflow.com/questions/tagged/statsmodels

---

## 🎉 Summary

This app brings together:
- ⚡ **Real-time data** via yfinance API
- 📊 **Advanced ML models** (ARIMA, SARIMA, MA)
- 🤖 **AI analysis** with Ollama
- 🎨 **Beautiful UI** with Streamlit
- 📈 **Real investment insights**

**Now you have everything to predict stock prices like a pro!** 🚀
