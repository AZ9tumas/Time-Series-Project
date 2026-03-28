# Stock Ticker Symbols & API Fetching Guide

## 🚀 Quick Start

The app now supports **automatic stock data fetching** using yfinance API. No manual downloads needed!

### How It Works:
1. Sidebar → "🔍 Fetch Stock Data via API"
2. Enter a stock ticker (e.g., `AAPL`, `TATASTEEL.NS`)
3. Set date range (default: last 1 year)
4. Click "📥 Fetch Data from API"
5. Data automatically downloads and loads!

---

## 📊 Stock Ticker Symbols

### **US Stocks (NASDAQ, NYSE, AMEX)**

| Company | Ticker | Industry |
|---------|--------|----------|
| Apple | AAPL | Technology |
| Microsoft | MSFT | Technology |
| Google/Alphabet | GOOGL | Technology |
| Amazon | AMZN | E-commerce |
| Tesla | TSLA | Automotive |
| Meta (Facebook) | META | Social Media |
| Nvidia | NVDA | Semiconductors |
| Intel | INTC | Semiconductors |
| Cisco | CSCO | Networking |
| IBM | IBM | Technology |
| JPMorgan Chase | JPM | Finance |
| Goldman Sachs | GS | Finance |
| Coca-Cola | KO | Beverages |
| Pepsi | PEP | Beverages |
| McDonald's | MCD | Food & Beverage |
| Nike | NKE | Apparel |
| Walmart | WMT | Retail |
| Target | TGT | Retail |
| Starbucks | SBUX | Food & Beverage |
| Disney | DIS | Entertainment |

### **Indian Stocks (NSE - Add .NS suffix)**

| Company | Ticker | Industry |
|---------|--------|----------|
| Reliance Industries | RELIANCE.NS | Energy |
| TCS | TCS.NS | IT Services |
| Infosys | INFY.NS | IT Services |
| HDFC Bank | HDFCBANK.NS | Banking |
| ICIC Bank | ICICIBANK.NS | Banking |
| Axis Bank | AXISBANK.NS | Banking |
| SBI | SBIN.NS | Banking |
| Tata Steel | TATASTEEL.NS | Steel |
| Tata Motors | TATAMOTORS.NS | Automotive |
| Maruti Suzuki | MARUTI.NS | Automotive |
| Bajaj Auto | BAJAJAUT.NS | Automotive |
| ITC | ITC.NS | FMCG |
| Nestle India | NESTLEIND.NS | FMCG |
| Hindustan Unilever | HDFCBANK.NS | FMCG |
| Adani Enterprises | ADANIENTERPRISES.NS | Diversified |
| Gail India | GAIL.NS | Energy |
| NTPC | NTPC.NS | Power |
| Coal India | COALINDIA.NS | Mining |
| JSW Steel | JSWSTEEL.NS | Steel |
| Bajaj Finance | BAJAJFINSV.NS | Finance |

### **Indian Stocks (BSE - Add .BO suffix)**

Same companies as NSE but use `.BO` suffix instead:
- `RELIANCE.BO` (BSE version of Reliance)
- `TATASTEEL.BO` (BSE version of Tata Steel)

**Note:** NSE (`.NS`) versions typically have more liquidity. Use NSE versions when available.

### **Global Stocks (Other Exchanges)**

| Region | Company | Ticker | Exchange |
|--------|---------|--------|----------|
| **UK** | HSBC | HSBA.L | LSE |
| **UK** | Shell | SHEL.L | LSE |
| **Canada** | Shopify | SHOP.TO | TSX |
| **Canada** | TD Bank | TD.TO | TSX |
| **Japan** | Toyota | 7203.T | TSE |
| **Japan** | Sony | 6758.T | TSE |
| **Hong Kong** | Alibaba | 9988.HK | HKEX |
| **Singapore** | DBS | D05.SI | SGX |
| **Australia** | BHP | BHP.AX | ASX |

---

## 🔧 How to Find Stock Tickers

### Method 1: **Web Search**
- Google: `"[Company Name] stock ticker"`
- Yahoo Finance: https://finance.yahoo.com/
- Google Finance: https://www.google.com/finance/

### Method 2: **Stock Exchange Websites**
- **NSE (India):** https://www.nseindia.com/
- **BSE (India):** https://www.bseindia.com/
- **NYSE:** https://www.nyse.com/
- **NASDAQ:** https://www.nasdaq.com/

### Method 3: **Common Patterns**
- **US stocks:** Usually 1-4 letters (AAPL, GOOGL, MSFT)
- **Indian stocks:** Company name + `.NS` (TATASTEEL.NS, RELIANCE.NS)
- **London stocks:** Company code + `.L` (HSBA.L)
- **Toronto stocks:** Company code + `.TO` (SHOP.TO)

---

## 📈 Date Range Examples

### **Get Last 1 Year of Data** (Default)
- End Date: Today
- Start Date: 1 year ago
- Good for: ARIMA/SARIMA training

### **Get Last 3 Months**
- Useful for: Short-term trend analysis
- Better for: Volatile stocks

### **Get Last 5 Years**
- Useful for: Long-term patterns
- Better for: More data = more reliable predictions

### **Get Specific Historical Range**
- Example: Jan 1, 2022 - Dec 31, 2023
- Useful for: Comparing year-over-year performance

---

## 🎯 Usage Examples

### **Example 1: Fetch Apple Stock (Last 1 Year)**
```
Ticker: AAPL
Start Date: 2025-03-28 (1 year ago)
End Date: 2026-03-28 (today)
Click: Fetch Data from API
```
✅ Result: AAPL.csv is created and loaded

### **Example 2: Fetch Tata Steel (Last 2 Years)**
```
Ticker: TATASTEEL.NS
Start Date: 2024-03-28
End Date: 2026-03-28
Click: Fetch Data from API
```
✅ Result: TATASTEEL.NS.csv is created and loaded

### **Example 3: Fetch Google (Last 3 Months)**
```
Ticker: GOOGL
Start Date: 2025-12-28
End Date: 2026-03-28
Click: Fetch Data from API
```
✅ Result: GOOGL.csv is created and loaded

---

## ⚠️ Common Mistakes & Solutions

### **Error: "No data found for ticker"**
- ❌ **Problem:** Ticker symbol is incorrect
- ✅ **Solution:** 
  - Verify ticker on Yahoo Finance
  - For Indian stocks, make sure to add `.NS` suffix
  - Check spelling (TATASTEEL not TATA STEEL)

### **Error: "Connection timeout"**
- ❌ **Problem:** Network issue or yfinance server down
- ✅ **Solution:**
  - Check internet connection
  - Wait a moment and try again
  - Try a different ticker first to test connection

### **Very few data points returned**
- ❌ **Problem:** Stock hasn't traded for entire period
- ✅ **Solution:**
  - Reduce date range
  - Use a larger, more established company
  - IPO'd stocks may lack historical data

### **Data looks incorrect**
- ❌ **Problem:** Stock split or dividend adjustment
- ✅ **Solution:**
  - yfinance handles adjustments automatically
  - This is normal behavior

---

## 📊 Best Practices for Predictions

### ✅ For Better Accuracy:
1. **Use 1-2 years minimum data**
   - Standard trading days: ~250/year
   - Recommended: 500+ data points

2. **Choose stable, liquid stocks**
   - Large-cap companies (AAPL, MSFT, RELIANCE.NS)
   - High trading volume

3. **Avoid recent IPOs**
   - Not enough historical data
   - Patterns haven't stabilized

4. **Check for stock splits**
   - yfinance handles this automatically
   - Look for unusual gaps in data manually if concerned

### ❌ Avoid:
- Penny stocks (highly volatile)
- Recently delisted stocks
- Stocks with trading halts
- Extreme date ranges (100+ years)

---

## 🔄 Workflow

```
1. Open App → http://localhost:8502
   ↓
2. Sidebar → "🔍 Fetch Stock Data via API"
   ↓
3. Enter Ticker (e.g., AAPL, TATASTEEL.NS)
   ↓
4. Set Date Range (optional, default: 1 year)
   ↓
5. Click "📥 Fetch Data from API"
   ↓
6. Wait for confirmation message ✅
   ↓
7. Stock auto-loads in dropdown
   ↓
8. Explore on Dashboard, Analysis, AI Insights, Model Comparison
```

---

## 🚀 Advanced Tips

### **Batch Fetch Multiple Stocks**
1. Fetch AAPL (saved as AAPL.csv)
2. Fetch RELIANCE.NS (saved as RELIANCE.NS.csv)
3. Use dropdown to switch between them
4. Compare predictions across stocks

### **Update Existing Stock Data**
1. Fetch the same ticker again with updated date range
2. overwrites the previous data
3. Use the latest data for fresh predictions

### **Export & Share Results**
1. Look in `data/` folder
2. CSV files can be opened in Excel
3. Share data with others

---

## 📞 Troubleshooting Resources

- **yfinance Documentation:** https://github.com/ranaroussi/yfinance
- **Yahoo Finance:** https://finance.yahoo.com/
- **Stock Search:** https://www.google.com/finance/
- **Indian Stocks:** https://www.nseindia.com/

---

## Summary

✨ **The app now supports:**
- ✅ Automatic stock data downloading via ticker
- ✅ No manual CSV files needed
- ✅ Supports 60+ countries & exchanges
- ✅ Historical data from 1980s to present
- ✅ Automatic stock split & dividend adjustments
- ✅ Quick date range selection
- ✅ Thousands of stocks available

**Start predicting any stock you want! 🚀**
