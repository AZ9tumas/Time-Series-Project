import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima.arima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
import requests
import os
from math import ceil
import warnings
import traceback
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="Stock Price Prediction AI", 
    layout="wide", 
    initial_sidebar_state="expanded",
    menu_items={"About": "Stock Price Prediction using ARIMA, SARIMA & AI"}
)

# Initialize Ollama API Check
@st.cache_resource
def check_ollama_running():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            return len(models) > 0
        return False
    except Exception:
        return False

# Custom styling with better readability
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    /* Main background - clean white */
    .main {
        background: #ffffff !important;
        padding: 2rem;
    }
    
    /* Metrics styling - better contrast */
    [data-testid="stMetric"] {
        background: #f8f9fb !important;
        padding: 25px !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
        border: 1px solid #e5e7eb !important;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 36px !important;
        font-weight: 700 !important;
        color: #1f2937 !important;
        letter-spacing: -0.5px !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.5px !important;
    }
    
    [data-testid="stMetricDelta"] {
        color: #059669 !important;
        font-weight: 600 !important;
    }
    
    /* Input elements - clean styling */
    .stSelectbox, .stMultiSelect, input, select {
        border-radius: 8px !important;
        border: 1.5px solid #d1d5db !important;
        background: #ffffff !important;
    }
    
    /* Button styling - vibrant but readable */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 30px !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25) !important;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 20px rgba(59, 130, 246, 0.35) !important;
        background: linear-gradient(135deg, #2563eb 0%, #1e3a8a 100%) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    /* Alert messages - better contrast */
    .stAlert {
        padding: 0 !important;
        margin: 15px 0 !important;
    }
    
    [data-testid="stAlertContainer"] {
        padding: 16px 20px !important;
        border-radius: 10px !important;
        border-left: 4px solid #3b82f6 !important;
        background: #eff6ff !important;
        margin: 15px 0 !important;
    }
    
    /* Success alert - clear green */
    [data-testid="stAlert"]:has-text("✅") {
        background: #ecfdf5 !important;
        border-left: 4px solid #10b981 !important;
    }
    
    div[data-testid="stAlert"]:has-text("✅") p {
        color: #047857 !important;
        font-weight: 500 !important;
        font-size: 15px !important;
    }
    
    /* Info alert - clear blue */
    [data-testid="stAlert"]:has-text("ℹ"), [data-testid="stAlert"]:has-text("Step") {
        background: #eff6ff !important;
        border-left: 4px solid #3b82f6 !important;
    }
    
    div[data-testid="stAlert"]:has-text("ℹ") p,
    div[data-testid="stAlert"]:has-text("Step") p {
        color: #1e40af !important;
        font-weight: 500 !important;
        font-size: 15px !important;
    }
    
    /* Warning alert - clear orange */
    [data-testid="stAlert"]:has-text("⚠"), [data-testid="stAlert"]:has-text("Error") {
        background: #fef3c7 !important;
        border-left: 4px solid #f59e0b !important;
    }
    
    div[data-testid="stAlert"]:has-text("⚠") p,
    div[data-testid="stAlert"]:has-text("Error") p {
        color: #92400e !important;
        font-weight: 500 !important;
        font-size: 15px !important;
    }
    
    /* Error alert - clear red */
    [data-testid="stAlert"]:has-text("❌") {
        background: #fee2e2 !important;
        border-left: 4px solid #ef4444 !important;
    }
    
    div[data-testid="stAlert"]:has-text("❌") p {
        color: #991b1b !important;
        font-weight: 500 !important;
        font-size: 15px !important;
    }
    
    /* Heading styling - dark and readable */
    h1 {
        color: #1f2937 !important;
        font-weight: 800 !important;
        font-size: 2.5rem !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -1px !important;
    }
    
    h2 {
        color: #374151 !important;
        font-weight: 700 !important;
        font-size: 1.8rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    h3 {
        color: #4b5563 !important;
        font-weight: 600 !important;
        font-size: 1.3rem !important;
        margin-top: 1rem !important;
        margin-bottom: 0.75rem !important;
    }
    
    /* Body text - readable */
    p, span, div {
        color: #374151 !important;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
        border: 1px solid #e5e7eb !important;
    }
    
    /* Spinner styling */
    .stSpinner {
        color: #3b82f6 !important;
    }
    
    /* Expander styling - clean */
    .streamlit-expanderHeader {
        background: #f9fafb !important;
        border-radius: 8px !important;
        border: 1px solid #e5e7eb !important;
        color: #1f2937 !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: #f3f4f6 !important;
        border-color: #d1d5db !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #f8fafc !important;
    }
    
    [data-testid="stSidebar"] h1 {
        color: #1f2937 !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #4b5563 !important;
        font-weight: 600 !important;
    }
    
    [data-testid="stSidebar"] [role="radio"] {
        margin: 8px 0 !important;
    }
    
    /* Code block styling */
    code {
        background: #f3f4f6 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        color: #d97706 !important;
        font-size: 0.85rem !important;
    }
    
    /* Divider styling */
    hr {
        border-color: #e5e7eb !important;
    }
</style>
""", unsafe_allow_html=True)

# Title with emoji
col1, col2 = st.columns([0.08, 0.92])
with col1:
    st.markdown("<h1 style='font-size: 3rem; margin: 0;'>📈</h1>", unsafe_allow_html=True)
with col2:
    st.markdown("<h1 style='margin-top: 0.2rem; color: #1f2937;'>Stock Price Prediction AI</h1>", unsafe_allow_html=True)

st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 0%, #1e40af 100%); 
            color: white; padding: 20px; border-radius: 12px; 
            margin-bottom: 1.5rem; font-size: 1.1rem; font-weight: 500; text-align: center;'>
    📊 ARIMA, SARIMA & Moving Average Models with AI-Powered Insights
</div>
""", unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page:", ["📊 Dashboard", "🔍 Analysis", "🤖 AI Insights", "📈 Model Comparison"])

# Load data with better error handling
@st.cache_data
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d')
        data = data.iloc[::-1].reset_index(drop=True)
        data.set_index('Date', inplace=True)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load data
try:
    data = load_data("NSE-TATAGLOBAL.csv")
    if data is None or data.empty:
        st.error("❌ Could not load stock data. Please check NSE-TATAGLOBAL.csv exists and is valid.")
        st.stop()
except FileNotFoundError:
    st.error("❌ NSE-TATAGLOBAL.csv not found. Please ensure the file is in the project directory.")
    st.stop()

# PAGE 1: DASHBOARD
if page == "📊 Dashboard":
    st.header("Dashboard Overview")
    
    # Key metrics
    current_price = data['Open'].iloc[-1]
    prev_30_price = data['Open'].iloc[-30] if len(data) > 30 else data['Open'].iloc[0]
    price_change = ((current_price - prev_30_price) / prev_30_price * 100) if prev_30_price != 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", f"₹{current_price:.2f}", f"{price_change:+.2f}%")
    
    with col2:
        st.metric("30-Day High", f"₹{data['High'].iloc[-30:].max():.2f}")
    
    with col3:
        st.metric("30-Day Low", f"₹{data['Low'].iloc[-30:].min():.2f}")
    
    with col4:
        avg_vol = data['Volume'].iloc[-30:].mean() if 'Volume' in data.columns else 0
        st.metric("Avg Volume (30d)", f"{int(avg_vol/1e6)}M")
    
    st.markdown("---")
    
    # Plot stock price
    try:
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(data.index, data['Open'], linewidth=2.5, color='#667eea', label='Open Price', alpha=0.8)
        if 'High' in data.columns and 'Low' in data.columns:
            ax.fill_between(data.index, data['Low'], data['High'], alpha=0.15, color='#667eea', label='High-Low Range')
        ax.set_title('Historical Stock Price - TATA Global', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price (₹)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting chart: {e}")

# PAGE 2: ANALYSIS
elif page == "🔍 Analysis":
    st.header("Time Series Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Seasonal Decomposition")
        try:
            result = seasonal_decompose(data['Open'], model='multiplicative', period=30)
            fig = plt.figure(figsize=(10, 8))
            result.plot()
            fig.suptitle('Seasonal Decomposition of Stock Price', fontsize=14, fontweight='bold')
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not perform decomposition: {e}")
    
    with col2:
        st.subheader("📈 Stationarity Test (ADF)")
        try:
            timeseries_log = np.log(data['Open'])
            timeseries_log_diff = timeseries_log.diff().dropna()
            
            adft = adfuller(timeseries_log_diff, autolag='AIC')
            output = pd.Series(adft[0:4], index=['Test Statistic', 'p-value', 'Lags Used', 'Observations'])
            for key, value in adft[4].items():
                output[f'Critical Value ({key})'] = value
            
            st.dataframe(output, use_container_width=True)
            
            st.markdown("**Interpretation:**")
            if adft[1] < 0.05:
                st.success("✅ Series is **STATIONARY** (p-value < 0.05)")
                st.info("Series is ready for ARIMA/SARIMA modeling")
            else:
                st.warning("⚠️ Series is **NON-STATIONARY** (p-value ≥ 0.05)")
                st.info("May need differencing before applying ARIMA")
        except Exception as e:
            st.error(f"Error in stationarity test: {e}")

# PAGE 3: AI INSIGHTS
elif page == "🤖 AI Insights":
    st.header("AI-Generated Analysis Report")
    st.markdown("---")
    
    ollama_running = check_ollama_running()
    
    if ollama_running:
        st.markdown("""
<div style='background: linear-gradient(90deg, #10b981 10%, rgba(16, 185, 129, 0.1) 100%); 
            border-left: 5px solid #10b981; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #047857; margin: 0; display: flex; align-items: center;'>
        ✅ Ollama AI is Connected and Ready
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 10%, rgba(59, 130, 246, 0.1) 100%); 
            border-left: 5px solid #3b82f6; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <p style='color: #1e40af; margin: 0; font-size: 1.05rem;'>
        🚀 Click the button below to generate AI-powered stock analysis using local AI
    </p>
</div>
""", unsafe_allow_html=True)
        
        if st.button("🤖 Generate AI Report", use_container_width=True, key="generate_ai"):
            with st.spinner("🔄 AI is analyzing your data..."):
                try:
                    # Prepare comprehensive data summary for AI
                    st.info("📊 Step 1: Preparing detailed analysis data...")
                    
                    current_price = data['Open'].iloc[-1]
                    prev_30 = data['Open'].iloc[-30] if len(data) > 30 else data['Open'].iloc[0]
                    prev_60 = data['Open'].iloc[-60] if len(data) > 60 else data['Open'].iloc[0]
                    prev_90 = data['Open'].iloc[-90] if len(data) > 90 else data['Open'].iloc[0]
                    
                    price_change_30 = ((current_price - prev_30) / prev_30 * 100) if prev_30 != 0 else 0
                    price_change_60 = ((current_price - prev_60) / prev_60 * 100) if prev_60 != 0 else 0
                    price_change_90 = ((current_price - prev_90) / prev_90 * 100) if prev_90 != 0 else 0
                    
                    volatility_30 = data['Open'].iloc[-30:].std()
                    volatility_60 = data['Open'].iloc[-60:].std() if len(data) > 60 else volatility_30
                    
                    max_30 = data['Open'].iloc[-30:].max()
                    min_30 = data['Open'].iloc[-30:].min()
                    max_all_time = data['Open'].max()
                    min_all_time = data['Open'].min()
                    
                    high_30 = data['High'].iloc[-30:].max() if 'High' in data.columns else max_30
                    low_30 = data['Low'].iloc[-30:].min() if 'Low' in data.columns else min_30
                    
                    avg_volume = data['Volume'].iloc[-30:].mean() if 'Volume' in data.columns else 0
                    
                    # Calculate trend
                    recent_prices = data['Open'].iloc[-10:].values
                    trend = "Upward" if recent_prices[-1] > recent_prices[0] else "Downward"
                    trend_strength = abs((recent_prices[-1] - recent_prices[0]) / recent_prices[0] * 100)
                    
                    print(f"[DEBUG] Current Price: {current_price}")
                    print(f"[DEBUG] 30-Day Change: {price_change_30}%")
                    print(f"[DEBUG] 60-Day Change: {price_change_60}%")
                    print(f"[DEBUG] 90-Day Change: {price_change_90}%")
                    print(f"[DEBUG] Trend: {trend} ({trend_strength:.2f}%)")
                    print(f"[DEBUG] Volatility 30d: {volatility_30}, 60d: {volatility_60}")
                    
                    # Display comprehensive debug info
                    with st.expander("📈 Analysis Data Summary"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Current Price", f"₹{current_price:.2f}")
                            st.metric("30-Day High", f"₹{max_30:.2f}")
                            st.metric("52-Week High", f"₹{max_all_time:.2f}")
                        with col2:
                            st.metric("10-Day Trend", f"{trend} {trend_strength:.2f}%")
                            st.metric("30-Day Low", f"₹{min_30:.2f}")
                            st.metric("52-Week Low", f"₹{min_all_time:.2f}")
                        
                        st.write("**Period Performance:**")
                        st.write(f"- 30-Day Change: {price_change_30:+.2f}%")
                        st.write(f"- 60-Day Change: {price_change_60:+.2f}%")
                        st.write(f"- 90-Day Change: {price_change_90:+.2f}%")
                        
                        st.write("**Volatility Metrics:**")
                        st.write(f"- 30-Day Volatility: ₹{volatility_30:.2f}")
                        st.write(f"- 60-Day Volatility: ₹{volatility_60:.2f}")
                        st.write(f"- Avg Daily Volume (30d): {avg_volume/1e6:.2f}M shares")
                    
                    prompt = f"""Provide a DETAILED investment analysis for TATA Global stock with the following structure:

**STOCK DATA:**
Current Price: ₹{current_price:.2f}
30-Day Change: {price_change_30:+.2f}%
60-Day Change: {price_change_60:+.2f}%
90-Day Change: {price_change_90:+.2f}%
Current Trend: {trend} (Strength: {trend_strength:.2f}%)

30-Day Range: ₹{min_30:.2f} - ₹{max_30:.2f}
52-Week Range: ₹{min_all_time:.2f} - ₹{max_all_time:.2f}
52-Week High/Low Range: ₹{max_30:.2f} - ₹{low_30:.2f}

Volatility (30d): ₹{volatility_30:.2f}
Volatility (60d): ₹{volatility_60:.2f}
Avg Daily Volume: {avg_volume/1e6:.2f}M shares
Historical Data Points: {len(data)} days

**ANALYSIS REQUIRED:**

1. **MARKET MOMENTUM & TREND ANALYSIS** (Detailed paragraph):
   - Analyze the current uptrend/downtrend
   - Discuss the strength of the trend using the given percentages
   - Comment on price position relative to 52-week highs/lows
   - Assess the sustainability of the current trend

2. **RISK ASSESSMENT & VOLATILITY** (Detailed paragraph):
   - Evaluate both 30-day and 60-day volatility
   - Discuss what this volatility means for investors
   - Assess the price range and its implications
   - Comment on trading patterns and volume

3. **INVESTMENT RECOMMENDATION** (Detailed paragraph):
   - Provide a clear BUY/HOLD/SELL recommendation with reasoning
   - Suggest price targets or levels to watch
   - Identify key support and resistance levels
   - Give actionable insights for investors
   - Suggest risk management strategies

**FORMAT:** Write 3 comprehensive paragraphs (150-200 words each). Be specific, use the data provided, and give actionable advice."""
                    
                    print(f"[DEBUG] Detailed prompt created, length: {len(prompt)} chars")
                    
                    # Display the prompt being sent
                    with st.expander("🔍 Debug: Prompt Being Sent"):
                        st.code(prompt)
                    
                    # Call Ollama Local API
                    st.info("🔗 Step 2: Connecting to Ollama at http://localhost:11434...")
                    api_url = "http://localhost:11434/api/generate"
                    payload = {
                        "model": "llama2",
                        "prompt": prompt,
                        "stream": False,
                        "temperature": 0.7
                    }
                    
                    print(f"[DEBUG] Sending request to {api_url}")
                    print(f"[DEBUG] Payload: {payload}")
                    
                    response = requests.post(api_url, json=payload, timeout=120)
                    
                    print(f"[DEBUG] Response status code: {response.status_code}")
                    print(f"[DEBUG] Response headers: {response.headers}")
                    
                    response.raise_for_status()
                    
                    result = response.json()
                    print(f"[DEBUG] Response JSON: {result}")
                    print(f"[DEBUG] Response type: {type(result)}")
                    print(f"[DEBUG] Response keys: {result.keys() if isinstance(result, dict) else 'N/A'}")
                    
                    st.success("✅ Step 3: Got response from Ollama!")
                    
                    # Handle both old and new Ollama API formats
                    if isinstance(result, dict):
                        # New format or standard format
                        if "response" in result:
                            report = result.get("response", "No response generated")
                            print(f"[DEBUG] Got response from 'response' key: {type(report)}")
                        else:
                            # Try other possible keys
                            report = str(result)
                            print(f"[DEBUG] Response format unknown, converting to string")
                    else:
                        # Unknown format
                        report = str(result)
                        print(f"[DEBUG] Result is not a dict, converting to string: {type(result)}")
                    
                    print(f"[DEBUG] Final report type: {type(report)}")
                    print(f"[DEBUG] Final report (first 200 chars): {str(report)[:200]}")
                    
                    if not report or report.strip() == "":
                        st.warning("⚠️ Report is empty. Ollama may not have generated content.")
                        st.info(f"Full response data: {result}")
                    else:
                        st.markdown("### 📋 Detailed AI Investment Analysis Report")
                        
                        # Format the report with clean, readable styling
                        st.markdown(f"""
<div style='background: #ffffff; 
            color: #1f2937;
            padding: 40px; 
            border-radius: 15px; 
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            border: 2px solid #3b82f6;
            line-height: 1.9; 
            font-size: 1.05rem; 
            font-weight: 500;'>
<h2 style='color: #1e40af; margin-top: 0; padding-bottom: 15px; border-bottom: 3px solid #3b82f6;'>TATA Global - Stock Analysis</h2>
<div style='color: #1f2937; line-height: 2;'>{report.replace(chr(10), '<br>')}</div>
</div>
""", unsafe_allow_html=True)
                        
                        # Add additional analysis sections
                        st.markdown("---")
                        st.markdown("### 📊 Key Takeaways")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Trend Direction", trend, f"{trend_strength:+.2f}%")
                        with col2:
                            st.metric("Price Range (30d)", f"₹{min_30:.2f} - ₹{max_30:.2f}")
                        with col3:
                            st.metric("Volatility Level", f"₹{volatility_30:.2f}", f"{(volatility_60/volatility_30 - 1)*100:+.1f}% vs 60d")
                    
                except requests.exceptions.ConnectionError as e:
                    print(f"[ERROR] Connection error: {e}")
                    st.error("❌ Cannot connect to Ollama at http://localhost:11434")
                    st.error("**Is Ollama running?** Follow these steps:")
                    st.markdown("""
1. Download Ollama from https://ollama.ai
2. Install and run it
3. Open PowerShell and run: `ollama pull llama2`
4. Restart this app
5. Try again!
                    """)
                    
                except requests.exceptions.Timeout as e:
                    print(f"[ERROR] Timeout error: {e}")
                    st.error("❌ Request timed out (timeout: 120s)")
                    st.info("The Ollama model is taking too long to respond. This usually means:")
                    st.markdown("""
- Model is still loading (first time takes longer)
- Your computer is processing a large prompt
- Ollama needs more time

**Try again in 30 seconds.**
                    """)
                    
                except requests.exceptions.HTTPError as e:
                    print(f"[ERROR] HTTP error: {e}")
                    st.error(f"❌ HTTP Error: {response.status_code}")
                    st.error(f"Response: {response.text}")
                    
                except Exception as e:
                    print(f"[ERROR] Unexpected error: {type(e).__name__}: {e}")
                    import traceback
                    print(traceback.format_exc())
                    st.markdown(f"""
<div style='background: linear-gradient(90deg, #ef4444 10%, rgba(239, 68, 68, 0.1) 100%); 
            border-left: 5px solid #ef4444; padding: 16px 20px; border-radius: 8px;'>
    <p style='color: #991b1b; margin: 0; font-weight: 500;'>
        ❌ Error generating report: {str(e)}
    </p>
</div>
""", unsafe_allow_html=True)
                    
                    # Show detailed debug info
                    with st.expander("🔍 Debug: Full Error Details"):
                        st.error(f"Error Type: {type(e).__name__}")
                        st.error(f"Error Message: {str(e)}")
                        st.code(traceback.format_exc())
    else:
        st.markdown("""
<div style='background: linear-gradient(90deg, #f59e0b 10%, rgba(245, 158, 11, 0.1) 100%); 
            border-left: 5px solid #f59e0b; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #92400e; margin: 0;'>
        ⚠️ Ollama is Not Connected
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
### ⚙️ Setup Guide for Local AI (3 Simple Steps)

#### Step 1: Download & Install Ollama
1. Go to https://ollama.ai
2. Download for Windows
3. Run the installer
4. Ollama will start automatically in the background

#### Step 2: Download the Model
Open **PowerShell** and run:
```powershell
ollama pull llama2
```
- Takes 5-10 minutes
- Downloads ~4GB
- You only need to do this ONCE

#### Step 3: Restart This App
1. Stop Streamlit: Press `Ctrl+C`
2. Run: `streamlit run app.py`
3. Come back to this page
4. Ollama will be detected automatically!

---

### ✨ Why Ollama is Perfect for You

- **No API Keys** - Run directly on your computer
- **Always Available** - No deprecations or shutdowns
- **Completely Free** - No usage limits
- **Works Offline** - After initial setup
- **Your Data Stays Private** - Nothing sent to external servers
- **Uses Your GPU** - if available for faster analysis

### What's Happening?

Hugging Face's free API keeps shutting down model endpoints. Ollama solves this by running everything locally on your computer - completely reliable and always works!

### Models Available in Ollama

- `llama2` (recommended, good balance of speed & quality)
- `mistral` (faster, smaller)
- `neural-chat` (good for conversations)
- `orca-mini` (very fast)

To try a different model, run in PowerShell:
```powershell
ollama pull mistral
```

Then ask me to change the `model: "llama2"` line in the code.

---

**📌 Other Pages:** Dashboard, Analysis, and Model Comparison don't need Ollama and work perfectly!
        """)
        
        # Show debug info
        with st.expander("🔧 Debug Info"):
            st.code(f"Ollama Running: {'✅ Yes' if ollama_running else '❌ No'}\nStatus: {'Ready at http://localhost:11434' if ollama_running else 'Not connected - follow setup guide above'}")


# PAGE 4: MODEL COMPARISON
elif page == "📈 Model Comparison":
    st.header("Forecast Models Comparison")
    
    # Prepare data
    df_new = data[['Open']].copy()
    df_new['Open'] = np.log(df_new['Open'])
    
    train_size = ceil(len(df_new) * 0.9)
    train_set = df_new.iloc[:train_size]
    valid_set = df_new.iloc[train_size:]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Samples", len(train_set))
    with col2:
        st.metric("Validation Samples", len(valid_set))
    with col3:
        st.metric("Total Data Points", len(df_new))
    
    st.markdown("---")
    
    # Model selection
    st.subheader("Select Models to Train:")
    models_to_run = st.multiselect(
        "Choose forecasting models:",
        ["Moving Average", "Auto ARIMA", "SARIMA"],
        default=["Auto ARIMA", "SARIMA"],
        key="model_select"
    )
    
    if not models_to_run:
        st.warning("Please select at least one model")
    else:
        predictions = {}
        rmse_scores = {}
        
        if "Moving Average" in models_to_run:
            st.subheader("1️⃣ Moving Average Model")
            try:
                with st.spinner("Training Moving Average..."):
                    preds_ma = []
                    for i in range(len(valid_set)):
                        a = train_set['Open'][len(train_set) - len(valid_set) + i:].sum() + sum(preds_ma)
                        b = a / len(valid_set)
                        preds_ma.append(b)
                    
                    rms_ma = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - preds_ma), 2)))
                    mae_ma = np.mean(np.abs(np.array(valid_set['Open']) - preds_ma))
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("RMSE", f"{rms_ma:.6f}")
                    with col2:
                        st.metric("MAE", f"{mae_ma:.6f}")
                    
                    predictions['Moving Average'] = preds_ma
                    rmse_scores['Moving Average'] = rms_ma
            except Exception as e:
                st.error(f"Error in Moving Average: {e}")
        
        if "Auto ARIMA" in models_to_run:
            st.subheader("2️⃣ Auto ARIMA Model")
            try:
                with st.spinner("Training Auto ARIMA (this may take a moment)..."):
                    model_arima = auto_arima(train_set['Open'], start_p=0, start_q=0, 
                                            max_p=3, max_q=3, seasonal=False, d=1, 
                                            trace=False, error_action='ignore', suppress_warnings=True)
                    forecast_arima = model_arima.predict(n_periods=len(valid_set))
                    rms_arima = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - forecast_arima), 2)))
                    mae_arima = np.mean(np.abs(np.array(valid_set['Open']) - forecast_arima))
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("RMSE", f"{rms_arima:.6f}")
                    with col2:
                        st.metric("MAE", f"{mae_arima:.6f}")
                    
                    predictions['Auto ARIMA'] = forecast_arima
                    rmse_scores['Auto ARIMA'] = rms_arima
            except Exception as e:
                st.error(f"Error in Auto ARIMA: {e}")
        
        if "SARIMA" in models_to_run:
            st.subheader("3️⃣ SARIMA Model")
            try:
                with st.spinner("Training SARIMA (this may take a moment)..."):
                    model_sarima = SARIMAX(train_set['Open'], order=(1, 1, 1), 
                                          seasonal_order=(1, 1, 1, 12),
                                          enforce_stationarity=False, enforce_invertibility=False)
                    results_sarima = model_sarima.fit(disp=False)
                    forecast_sarima = results_sarima.get_forecast(steps=len(valid_set)).predicted_mean.values
                    rms_sarima = np.sqrt(np.mean(np.power((np.array(valid_set['Open']) - forecast_sarima), 2)))
                    mae_sarima = np.mean(np.abs(np.array(valid_set['Open']) - forecast_sarima))
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("RMSE", f"{rms_sarima:.6f}")
                    with col2:
                        st.metric("MAE", f"{mae_sarima:.6f}")
                    
                    predictions['SARIMA'] = forecast_sarima
                    rmse_scores['SARIMA'] = rms_sarima
            except Exception as e:
                st.error(f"Error in SARIMA: {e}")
        
        # Plot comparison
        if predictions:
            st.markdown("---")
            st.subheader("📊 Forecast Comparison Chart")
            
            fig, ax = plt.subplots(figsize=(16, 7))
            
            ax.plot(train_set.index, train_set['Open'], label='Training Data', 
                   linewidth=2.5, color='gray', alpha=0.7)
            ax.plot(valid_set.index, valid_set['Open'], label='Actual Data', 
                   linewidth=2.5, color='black')
            
            colors = {'Moving Average': '#FF6B6B', 'Auto ARIMA': '#4ECDC4', 'SARIMA': '#45B7D1'}
            for model_name, preds in predictions.items():
                ax.plot(valid_set.index, preds, label=f'{model_name} Forecast', 
                       linewidth=2, linestyle='--', color=colors.get(model_name, '#999'))
            
            ax.set_title('Stock Price Forecast Comparison', fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Log(Price)', fontsize=12)
            ax.legend(loc='best', fontsize=11, framealpha=0.95)
            ax.grid(alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig)
            
            # Show best model
            if rmse_scores:
                best_model = min(rmse_scores, key=rmse_scores.get)
                st.success(f"✅ Best Model: **{best_model}** (RMSE: {rmse_scores[best_model]:.6f})")

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; padding: 30px 20px; background: linear-gradient(90deg, #f0f4ff 0%, #f9fafb 100%); border-radius: 10px; margin-top: 2rem; border-top: 3px solid #667eea;">'
    '<h3 style="color: #1a1a2e; margin: 0 0 10px 0;">Stock Price Prediction with AI</h3>'
    '<p style="color: #666; margin: 0; font-size: 13px; line-height: 1.6;">'
    '<strong>Data Source:</strong> NSE-TATAGLOBAL | '
    '<strong>Models:</strong> ARIMA, SARIMA, Moving Average<br/>'
    '<strong>Powered by:</strong> Streamlit, ARIMA/SARIMA, Groq AI, Python<br/>'
    '<strong>© 2026</strong> - Built with care for stock price forecasting'
    '</p></div>',
    unsafe_allow_html=True
)
