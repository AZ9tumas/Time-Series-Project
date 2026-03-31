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
import yfinance as yf
from datetime import datetime, timedelta
from src.ui import apply_custom_styling, render_main_header, render_sidebar_header, render_footer, render_stock_info_card
from src.models import train_moving_average, train_auto_arima, train_sarima, generate_future_forecast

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
apply_custom_styling()

# Main Title Header
render_main_header()

# Initialize session state for stock selection
if 'selected_stock' not in st.session_state:
    st.session_state.selected_stock = None
if 'current_data' not in st.session_state:
    st.session_state.current_data = None
if 'stock_name' not in st.session_state:
    st.session_state.stock_name = None

# Sidebar for navigation and stock selection
render_sidebar_header()

# Get available stock files
import os
data_folder = "data"
if not os.path.exists(data_folder):
    os.makedirs(data_folder)

# List available CSV files
available_stocks = []
if os.path.exists(data_folder):
    available_stocks = [f[:-4] for f in os.listdir(data_folder) if f.endswith('.csv')]

# Also check for stock in root directory (legacy)
if os.path.exists("NSE-TATAGLOBAL.csv"):
    if "NSE-TATAGLOBAL" not in available_stocks:
        available_stocks.append("NSE-TATAGLOBAL")

# Sort alphabetically
available_stocks = sorted(available_stocks)

# Categorize stocks
us_stocks = [s for s in available_stocks if not any(suffix in s for suffix in ['.NS', '.BO', '.L', '.TO', '.T', '.HK'])]
india_stocks = [s for s in available_stocks if any(suffix in s for suffix in ['.NS', '.BO'])]
other_stocks = [s for s in available_stocks if s not in us_stocks and s not in india_stocks]

# Create tabs for different selection methods
tab1, tab2, tab3 = st.sidebar.tabs(["🎯 Select", "📤 Upload", "🔍 Fetch API"])

# TAB 1: SELECT FROM EXISTING
with tab1:
    if available_stocks:
        # Stock count card
        st.markdown(f"""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 12px; border-radius: 10px; margin-bottom: 15px;
                    box-shadow: 0 2px 8px rgba(102, 126, 234, 0.2);
                    color: white; text-align: center;'>
            <strong style='font-size: 0.95rem;'>📊 {len(available_stocks)} Stock{('s' if len(available_stocks) != 1 else '')} Available</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Create formatted stock list with exchanges
        def get_stock_display(stock_name):
            if any(suffix in stock_name for suffix in ['.NS']):
                return f"🇮🇳 {stock_name} (NSE)"
            elif any(suffix in stock_name for suffix in ['.BO']):
                return f"🇮🇳 {stock_name} (BSE)"
            elif any(suffix in stock_name for suffix in ['.L']):
                return f"🇬🇧 {stock_name} (LSE)"
            elif any(suffix in stock_name for suffix in ['.TO']):
                return f"🇨🇦 {stock_name} (TSX)"
            elif any(suffix in stock_name for suffix in ['.T']):
                return f"🇯🇵 {stock_name} (JPX)"
            elif any(suffix in stock_name for suffix in ['.HK']):
                return f"🇭🇰 {stock_name} (HKEX)"
            else:
                return f"🇺🇸 {stock_name} (NASDAQ)"
        
        # Organize stocks by category for display
        formatted_stocks = [get_stock_display(s) for s in available_stocks]
        
        # Unified dropdown with formatted display
        st.markdown("<div style='font-weight: 600; color: #1f2937; margin-bottom: 8px;'>📌 Select Stock</div>", 
                    unsafe_allow_html=True)
        selected_formatted = st.selectbox(
            "Choose from available stocks",
            formatted_stocks,
            label_visibility="collapsed",
            key="unified_select"
        )
        
        # Extract the actual stock name from formatted display
        if selected_formatted:
            # Get index from formatted list
            selected_idx = formatted_stocks.index(selected_formatted)
            selected_stock = available_stocks[selected_idx]
            
            # Display selected stock info card
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                        padding: 12px; border-radius: 10px; margin-top: 12px;
                        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.2);
                        color: white; text-align: center;'>
                <strong style='font-size: 0.9rem;'>✅ Selected: {selected_formatted}</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            selected_stock = None
            
    else:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); 
                    padding: 14px; border-radius: 10px; 
                    box-shadow: 0 2px 8px rgba(245, 158, 11, 0.2);
                    border-left: 5px solid #d97706;
                    color: #92400e;'>
            <strong style='font-size: 0.95rem;'>📌 No Stocks Yet</strong><br>
            <span style='font-size: 0.85rem; opacity: 0.9;'>📤 Upload CSV or 🔍 Fetch API data to get started</span>
        </div>
        """, unsafe_allow_html=True)
        selected_stock = None

# TAB 2: UPLOAD CSV
with tab2:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%); 
                padding: 12px; border-radius: 10px; margin-bottom: 12px;
                box-shadow: 0 2px 8px rgba(59, 130, 246, 0.2);
                color: white;'>
        <strong style='font-size: 0.95rem;'>📋 CSV Requirements:</strong><br>
        <span style='font-size: 0.85rem; opacity: 0.9;'>
        📅 Date • 💹 Open • 📈 High • 📉 Low • ✅ Close • 📊 Volume
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"],
        help="Upload your stock data CSV with required columns"
    )
    
    if uploaded_file is not None:
        try:
            # Extract filename without extension
            stock_name = uploaded_file.name.split('.')[0]
            file_path = os.path.join(data_folder, uploaded_file.name)
            
            # Save the file
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                        padding: 12px; border-radius: 10px;
                        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.2);
                        color: white; text-align: center;'>
                <strong style='font-size: 0.95rem;'>✅ '{stock_name}' uploaded successfully!</strong>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()
            selected_stock = stock_name
            st.rerun()
        except Exception as e:
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); 
                        padding: 12px; border-radius: 10px;
                        box-shadow: 0 2px 8px rgba(239, 68, 68, 0.2);
                        color: white;'>
                <strong>❌ Error:</strong> {str(e)}
            </div>
            """, unsafe_allow_html=True)

# TAB 3: FETCH VIA API
with tab3:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); 
                padding: 12px; border-radius: 10px; margin-bottom: 12px;
                box-shadow: 0 2px 8px rgba(139, 92, 246, 0.2);
                color: white;'>
        <strong style='font-size: 0.95rem;'>💡 Example Tickers:</strong><br>
        <span style='font-size: 0.85rem; opacity: 0.9;'>
        🇺🇸 AAPL, GOOGL, MSFT • 🇮🇳 TATASTEEL.NS, RELIANCE.NS
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div style='font-weight: 600; color: #1f2937; margin-bottom: 8px;'>🔍 Ticker Symbol</div>", 
                unsafe_allow_html=True)
    ticker_input = st.text_input(
        "Enter ticker symbol",
        placeholder="e.g., AAPL or TATASTEEL.NS",
        help="Stock ticker from any global exchange",
        label_visibility="collapsed"
    )
    
    st.markdown("<div style='font-weight: 600; color: #1f2937; margin-bottom: 8px; margin-top: 12px;'>📅 Date Range</div>", 
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=365), label_visibility="collapsed")
    with col2:
        end_date = st.date_input("End Date", datetime.now(), label_visibility="collapsed")
    
    if st.button("📥 Fetch Data", use_container_width=True, type="primary"):
        if ticker_input.strip():
            with st.spinner(f"✨ Fetching {ticker_input} data..."):
                try:
                    # Fetch data using yfinance
                    data_fetched = yf.download(ticker_input, start=start_date, end=end_date, progress=False)
                    
                    if data_fetched.empty:
                        st.markdown("""
                        <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); 
                                    padding: 12px; border-radius: 10px;
                                    box-shadow: 0 2px 8px rgba(245, 158, 11, 0.2);
                                    border-left: 5px solid #ea580c;
                                    color: #92400e;'>
                            <strong>⚠️ No data found</strong><br>
                            <span style='font-size: 0.9rem;'>Check ticker is correct (e.g., AAPL, TATASTEEL.NS)</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        # Prepare dataframe - extract required columns
                        data_fetched = data_fetched[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
                        
                        # Reset index to convert Date from index to column
                        data_fetched = data_fetched.reset_index()
                        
                        # Ensure Date column is in YYYY-MM-DD format
                        data_fetched['Date'] = data_fetched['Date'].dt.strftime('%Y-%m-%d')
                        
                        # Save to CSV with proper structure
                        file_path = os.path.join(data_folder, f"{ticker_input}.csv")
                        data_fetched.to_csv(file_path, index=False)
                        
                        st.markdown(f"""
                        <div style='background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
                                    padding: 12px; border-radius: 10px;
                                    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.2);
                                    color: white; text-align: center;'>
                            <strong style='font-size: 0.95rem;'>✅ Success! Fetched {len(data_fetched)} days</strong><br>
                            <span style='font-size: 0.85rem; opacity: 0.9;'>📁 Saved as: <strong>{ticker_input}.csv</strong></span>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        selected_stock = ticker_input
                        st.rerun()
                except Exception as e:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); 
                                padding: 12px; border-radius: 10px;
                                box-shadow: 0 2px 8px rgba(239, 68, 68, 0.2);
                                border-left: 5px solid #b91c1c;
                                color: white;'>
                        <strong>❌ Connection Error</strong><br>
                        <span style='font-size: 0.9rem;'>✓ Check internet connection<br>✓ Verify ticker symbol</span>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); 
                        padding: 12px; border-radius: 10px;
                        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.2);
                        border-left: 5px solid #ea580c;
                        color: #92400e; text-align: center;'>
                <strong>⚠️ Enter a ticker symbol</strong>
            </div>
            """, unsafe_allow_html=True)

# Navigation section with improved styling
st.sidebar.markdown("""
<hr style='margin: 20px 0; border: none; height: 2px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);'>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white; padding: 15px; border-radius: 12px; margin-bottom: 15px;
            box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);'>
    <h3 style='margin: 0; font-size: 1.2rem; font-weight: 700;'>📊 Pages</h3>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Select Page",
    ["📊 Dashboard", "🔍 Analysis", "🤖 AI Insights", "📈 Model Comparison"]
)

# Load data with better error handling
@st.cache_data
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        
        # Ensure Date column exists and is properly formatted
        if 'Date' not in data.columns:
            raise ValueError("CSV file must contain a 'Date' column")
        
        # Convert Date to datetime and forcefully drop any unparseable rows (like yfinance ticker tags)
        data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d', errors='coerce')
        data = data.dropna(subset=['Date'])
        # Convert price and volume columns to numeric
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_cols:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Sort by date in chronological order (oldest first) to preserve time-series logic
        data = data.sort_values('Date', ascending=True).reset_index(drop=True)
        
        # Set Date as index
        data.set_index('Date', inplace=True)
        
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load selected stock data
if selected_stock:
    # Try data folder first
    file_path = os.path.join(data_folder, f"{selected_stock}.csv")
    if not os.path.exists(file_path):
        # Check root directory (legacy)
        file_path = f"{selected_stock}.csv"
    
    if os.path.exists(file_path):
        data = load_data(file_path)
        if data is None or data.empty:
            st.error(f"❌ Could not load data for '{selected_stock}'. File may be corrupted.")
            st.stop()
        st.session_state.current_data = data
        st.session_state.stock_name = selected_stock
    else:
        st.error(f"❌ Stock file not found: {selected_stock}")
        st.stop()
else:
    st.error("❌ Please select a stock or upload a CSV file to proceed.")
    st.stop()

# Display selected stock information with enhanced styling
current_price = float(data['Close'].iloc[-1])
prev_price = float(data['Close'].iloc[-5]) if len(data) > 5 else float(data['Close'].iloc[0])
price_change = ((current_price - prev_price) / prev_price * 100) if prev_price != 0 else 0
price_change_color = "#10b981" if price_change >= 0 else "#ef4444"
price_change_arrow = "↑" if price_change >= 0 else "↓"

# Handle date index safely
try:
    first_date = data.index[0]
    last_date = data.index[-1]
    if pd.isna(first_date) or pd.isna(last_date):
        date_str = "Date range unknown"
    else:
        date_str = f"{first_date.strftime('%b %Y')} → {last_date.strftime('%b %Y')}"
except:
    date_str = "Date range unknown"

render_stock_info_card(selected_stock, current_price, price_change, price_change_color, price_change_arrow, date_str, len(data))

# PAGE 1: DASHBOARD
if page == "📊 Dashboard":
    st.header("📊 Dashboard Overview")
    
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
            clean_data = data['Open'].ffill().bfill()
            
            # Dynamically set period to prevent NaN trend on small datasets
            decomp_period = min(30, max(2, len(clean_data) // 2))
            
            # Use additive model to prevent division-by-zero / infinity errors
            result = seasonal_decompose(clean_data, model='additive', period=decomp_period)
            
            # result.plot() returns the figure. Do not create an empty one first!
            fig = result.plot()
            fig.set_size_inches(10, 8)
            # Adjust title to avoid overlapping with subplot titles
            fig.suptitle('Seasonal Decomposition of Stock Price', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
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
                    
                    prompt = f"""Provide a DETAILED investment analysis for {selected_stock} stock with the following structure:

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
                    
                    response = requests.post(api_url, json=payload, timeout=300)
                    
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
<h2 style='color: #1e40af; margin-top: 0; padding-bottom: 15px; border-bottom: 3px solid #3b82f6;'>{selected_stock} - Stock Analysis</h2>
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
                    st.error("❌ Request timed out (timeout: 300s)")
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
                    preds_ma, rms_ma, mae_ma = train_moving_average(train_set, valid_set)
                    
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
                    forecast_arima, rms_arima, mae_arima = train_auto_arima(train_set, valid_set)
                    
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
                    forecast_sarima, rms_sarima, mae_sarima = train_sarima(train_set, valid_set)
                    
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

            st.markdown("---")
            st.subheader("🔮 True Future Forecasting")
            st.markdown("Leverage the mathematically superior model to predict incoming real-world stock prices out-of-sample.")
            
            future_days = st.slider("Select Forecast Horizon (Business Days):", min_value=7, max_value=90, value=30, step=1)
            
            button_col1, button_col2 = st.columns([1, 2])
            with button_col1:
                predict_button = st.button("🚀 Generate Future Projections", use_container_width=True)
                
            if predict_button:
                if not rmse_scores:
                    st.error("Please train at least one model first to run the future forecast.")
                else:
                    best_model = min(rmse_scores, key=rmse_scores.get)
                    with st.spinner(f"Computing {future_days}-day future forecast using {best_model} (100% of data)..."):
                        try:
                            # 100% scale future model
                            future_prices = generate_future_forecast(data, model_type=best_model, days=future_days)
                            
                            # Plotting True Forecast
                            fig2, ax2 = plt.subplots(figsize=(16, 7))
                            
                            # Plot only last 90 days of actual for clarity
                            historical_view = data['Open'].iloc[-90:] if len(data) > 90 else data['Open']
                            ax2.plot(historical_view.index, historical_view.values, label='Recent Historical Prices', 
                                   linewidth=3, color='#111827')
                            
                            # Append last known price point to start of future prices for a seamless line
                            start_connecting_point = pd.Series([historical_view.values[-1]], index=[historical_view.index[-1]])
                            combined_future = pd.concat([start_connecting_point, pd.Series(future_prices)])
                            
                            ax2.plot(combined_future.index, combined_future.values, label=f'AI {future_days}-Day Forecast ({best_model})', 
                                   linewidth=3, linestyle='--', color='#10b981')
                                   
                            # Formatting
                            ax2.set_title(f'{selected_stock} - {future_days}-Day True Out-of-Sample Price Projection', fontsize=16, fontweight='bold', pad=20)
                            ax2.set_xlabel('Date', fontsize=12)
                            ax2.set_ylabel('Stock Price (₹)', fontsize=12)
                            
                            # Highlight the future area
                            ax2.axvspan(historical_view.index[-1], combined_future.index[-1], alpha=0.1, color='#10b981', label='Future Unknown Dates')
                            
                            ax2.legend(loc='best', fontsize=11, framealpha=0.95)
                            ax2.grid(alpha=0.3, linestyle='--')
                            plt.tight_layout()
                            
                            st.pyplot(fig2)
                            
                            # Summary Metrics
                            st.markdown("### 📈 Projected Price Targets")
                            col_t1, col_t2, col_t3 = st.columns(3)
                            with col_t1:
                                st.metric("Current Known Price", f"₹{historical_view.values[-1]:.2f}")
                            with col_t2:
                                st.metric(f"Target in {future_days} Days", f"₹{future_prices.iloc[-1]:.2f}")
                            with col_t3:
                                pct_change = ((future_prices.iloc[-1] - historical_view.values[-1]) / historical_view.values[-1]) * 100
                                st.metric("AI Predicted Change", f"{pct_change:+.2f}%")
                                
                        except Exception as e:
                            st.error(f"Error computing future forecast: {e}")

# Footer
render_footer()
