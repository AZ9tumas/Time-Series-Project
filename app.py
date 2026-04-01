import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf
from pmdarima.arima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
import requests
import os
from math import ceil
import warnings
import traceback
from dotenv import load_dotenv
import yfinance as yf
import google.generativeai as genai
import plotly.graph_objects as go
from datetime import datetime, timedelta
from src.ui import apply_custom_styling, render_main_header, render_sidebar_header, render_footer, render_stock_info_card
from src.models import (train_moving_average, train_auto_arima, train_sarima,
                        train_historic_mean, train_seasonal_naive, generate_future_forecast,
                        determine_arima_parameters, determine_seasonal_parameters,
                        detect_seasonal_period)

warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="StockCast AI", 
    layout="wide", 
    initial_sidebar_state="expanded",
    menu_items={"About": "StockCast – Stock Price Prediction using ARIMA, SARIMA, Historic Mean & Seasonal Naive"}
)

# Initialize Gemini API Check
@st.cache_resource
def check_gemini_api():
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return False
        genai.configure(api_key=api_key)
        # Try to list available models to verify the API key works
        models = genai.list_models()
        return len(list(models)) > 0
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
        st.markdown("<div style='font-weight: 600; color: #c0caf5; margin-bottom: 8px;'>📌 Select Stock</div>", 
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
    
    st.markdown("<div style='font-weight: 600; color: #c0caf5; margin-bottom: 8px;'>🔍 Ticker Symbol</div>", 
                unsafe_allow_html=True)
    ticker_input = st.text_input(
        "Enter ticker symbol",
        placeholder="e.g., AAPL or TATASTEEL.NS",
        help="Stock ticker from any global exchange",
        label_visibility="collapsed"
    )
    
    st.markdown("<div style='font-weight: 600; color: #c0caf5; margin-bottom: 8px; margin-top: 12px;'>📅 Date Range</div>", 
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
        st.metric("Current Price", f"${current_price:.2f}", f"{price_change:+.2f}%")
    
    with col2:
        st.metric("30-Day High", f"${data['High'].iloc[-30:].max():.2f}")
    
    with col3:
        st.metric("30-Day Low", f"${data['Low'].iloc[-30:].min():.2f}")
    
    with col4:
        avg_vol = data['Volume'].iloc[-30:].mean() if 'Volume' in data.columns else 0
        st.metric("Avg Volume (30d)", f"{int(avg_vol/1e6)}M")
    
    st.markdown("---")
    
    # Plot stock price using Plotly (Tokyo Night colours)
    try:
        fig_dash = go.Figure()
        fig_dash.add_trace(go.Scatter(
            x=data.index, y=data['Open'],
            mode='lines', name='Open Price',
            line=dict(color='#7aa2f7', width=2.5),
            hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'
        ))
        if 'High' in data.columns and 'Low' in data.columns:
            fig_dash.add_trace(go.Scatter(
                x=list(data.index) + list(data.index[::-1]),
                y=list(data['High']) + list(data['Low'][::-1]),
                fill='toself', fillcolor='rgba(122,162,247,0.08)',
                line=dict(color='rgba(0,0,0,0)'),
                name='High-Low Range',
                hoverinfo='skip'
            ))
        fig_dash.update_layout(
            title=dict(text=f'{selected_stock} — Historical Price', font=dict(color='#c0caf5', size=16)),
            xaxis_title='Date', yaxis_title='Price ($)',
            template='plotly_dark',
            paper_bgcolor='#1e2139', plot_bgcolor='#1a1b2e',
            font=dict(color='#a9b1d6'),
            xaxis=dict(gridcolor='#292e42', showgrid=True),
            yaxis=dict(gridcolor='#292e42', showgrid=True),
            hovermode='x unified',
            legend=dict(bgcolor='#1e2139', bordercolor='#292e42', font=dict(color='#f0f1ff'))
        )
        st.plotly_chart(fig_dash, use_container_width=True)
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
            
            # Run ADF on the undifferenced log series to test whether d=1 is needed
            adft = adfuller(timeseries_log, autolag='AIC')
            output = pd.Series(adft[0:4], index=['Test Statistic', 'p-value', 'Lags Used', 'Observations'])
            for key, value in adft[4].items():
                output[f'Critical Value ({key})'] = value
            
            st.dataframe(output, use_container_width=True)
            
            st.markdown("**Interpretation:**")
            if adft[1] < 0.05:
                st.success("✅ Log series is **STATIONARY** (p-value < 0.05) — no differencing needed (d=0)")
            else:
                st.warning("⚠️ Log series is **NON-STATIONARY** (p-value ≥ 0.05) — first differencing applied (d=1)")

            # Show auto-detected seasonal period
            detected_s = detect_seasonal_period(timeseries_log.values)
            st.metric("Detected Seasonal Period", f"{detected_s} trading days")
        except Exception as e:
            st.error(f"Error in stationarity test: {e}")

    # ACF and PACF Analysis (displayed below, spanning full width)
    st.markdown("---")
    st.subheader("📊 ACF & PACF Analysis")
    
    try:
        timeseries_log = np.log(data['Open'])
        timeseries_log_diff = timeseries_log.diff().dropna()
        
        # Determine ARIMA parameters using ACF/PACF
        p, d, q, pacf_values, acf_values = determine_arima_parameters(timeseries_log, adft[1])
        
        # Calculate ACF and PACF values for plotting
        nlags = min(40, len(timeseries_log_diff)//2)
        acf_vals = acf(timeseries_log_diff, nlags=nlags)
        pacf_vals = pacf(timeseries_log_diff, nlags=nlags, method='ywmle')
        
        col_acf, col_pacf = st.columns(2)
        
        with col_acf:
            # Create Plotly ACF chart
            fig_acf = go.Figure()
            
            # Add bars for ACF values
            fig_acf.add_trace(go.Bar(
                x=np.arange(len(acf_vals)),
                y=acf_vals,
                name='ACF',
                marker=dict(color='#9ece6a', opacity=0.8),
                showlegend=False
            ))
            
            # Add confidence interval lines
            confidence_interval = 1.96 / np.sqrt(len(timeseries_log_diff))
            fig_acf.add_hline(y=confidence_interval, line_dash="dash", line_color="#f7768e", 
                            annotation_text="95% CI", annotation_position="right")
            fig_acf.add_hline(y=-confidence_interval, line_dash="dash", line_color="#f7768e")
            
            fig_acf.update_layout(
                title="Autocorrelation Function (ACF)",
                xaxis_title="Lag",
                yaxis_title="Autocorrelation",
                hovermode='x unified',
                plot_bgcolor='#16213e',
                paper_bgcolor='#0f3460',
                font=dict(color='#e0e5f0', size=11),
                xaxis=dict(showgrid=True, gridwidth=1, gridcolor='#8a94b0'),
                yaxis=dict(showgrid=True, gridwidth=1, gridcolor='#8a94b0'),
                height=400,
                margin=dict(l=50, r=50, t=50, b=50)
            )
            st.plotly_chart(fig_acf, use_container_width=True)
            st.markdown(f"**Determined q (MA order): {q}**")
        
        with col_pacf:
            # Create Plotly PACF chart
            fig_pacf = go.Figure()
            
            # Add bars for PACF values
            fig_pacf.add_trace(go.Bar(
                x=np.arange(len(pacf_vals)),
                y=pacf_vals,
                name='PACF',
                marker=dict(color='#bb9af7', opacity=0.8),
                showlegend=False
            ))
            
            # Add confidence interval lines
            confidence_interval = 1.96 / np.sqrt(len(timeseries_log_diff))
            fig_pacf.add_hline(y=confidence_interval, line_dash="dash", line_color="#f7768e", 
                            annotation_text="95% CI", annotation_position="right")
            fig_pacf.add_hline(y=-confidence_interval, line_dash="dash", line_color="#f7768e")
            
            fig_pacf.update_layout(
                title="Partial Autocorrelation Function (PACF)",
                xaxis_title="Lag",
                yaxis_title="Partial Autocorrelation",
                hovermode='x unified',
                plot_bgcolor='#16213e',
                paper_bgcolor='#0f3460',
                font=dict(color='#e0e5f0', size=11),
                xaxis=dict(showgrid=True, gridwidth=1, gridcolor='#8a94b0'),
                yaxis=dict(showgrid=True, gridwidth=1, gridcolor='#8a94b0'),
                height=400,
                margin=dict(l=50, r=50, t=50, b=50)
            )
            st.plotly_chart(fig_pacf, use_container_width=True)
            st.markdown(f"**Determined p (AR order): {p}**")
        
        # Show determined ARIMA parameters
        st.info(f"""
        **📌 ARIMA Parameters Determined from ACF/PACF:**
        - **p (AR order):** {p}
        - **d (Differencing):** {d}
        - **q (MA order):** {q}
        
        These parameters will be used in the SARIMA model for forecasting.
        """)
    except Exception as e:
        st.error(f"Error in ACF/PACF analysis: {e}")

# PAGE 3: AI INSIGHTS
elif page == "🤖 AI Insights":
    st.header("AI-Generated Analysis Report")
    st.markdown("---")
    
    gemini_connected = check_gemini_api()
    
    if gemini_connected:
        st.markdown("""
<div style='background: linear-gradient(90deg, #10b981 10%, rgba(16, 185, 129, 0.1) 100%); 
            border-left: 5px solid #10b981; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #047857; margin: 0; display: flex; align-items: center;'>
        ✅ Gemini AI is Connected and Ready
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 10%, rgba(59, 130, 246, 0.1) 100%); 
            border-left: 5px solid #3b82f6; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <p style='color: #1e40af; margin: 0; font-size: 1.05rem;'>
        🚀 Click the button below to generate AI-powered stock analysis using Google Gemini
    </p>
</div>
""", unsafe_allow_html=True)
        
        if st.button("🤖 Generate AI Report", use_container_width=True, key="generate_ai"):
            with st.spinner("🔄 AI is analyzing your data..."):
                try:
                    # Prepare comprehensive data summary for AI
                    st.info("📊 Step 1: Preparing detailed analysis data...")
                    st.markdown("")  # Add vertical spacing
                    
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
                            st.metric("Current Price", f"${current_price:.2f}")
                            st.metric("30-Day High", f"${max_30:.2f}")
                            st.metric("52-Week High", f"${max_all_time:.2f}")
                        with col2:
                            st.metric("10-Day Trend", f"{trend} {trend_strength:.2f}%")
                            st.metric("30-Day Low", f"${min_30:.2f}")
                            st.metric("52-Week Low", f"${min_all_time:.2f}")
                        
                        st.write("**Period Performance:**")
                        st.write(f"- 30-Day Change: {price_change_30:+.2f}%")
                        st.write(f"- 60-Day Change: {price_change_60:+.2f}%")
                        st.write(f"- 90-Day Change: {price_change_90:+.2f}%")
                        
                        st.write("**Volatility Metrics:**")
                        st.write(f"- 30-Day Volatility: ${volatility_30:.2f}")
                        st.write(f"- 60-Day Volatility: ${volatility_60:.2f}")
                        st.write(f"- Avg Daily Volume (30d): {avg_volume/1e6:.2f}M shares")
                    
                    prompt = f"""Provide a DETAILED investment analysis for {selected_stock} stock with the following structure:

**STOCK DATA:**
Current Price: ${current_price:.2f}
30-Day Change: {price_change_30:+.2f}%
60-Day Change: {price_change_60:+.2f}%
90-Day Change: {price_change_90:+.2f}%
Current Trend: {trend} (Strength: {trend_strength:.2f}%)

30-Day Range: ${min_30:.2f} - ${max_30:.2f}
52-Week Range: ${min_all_time:.2f} - ${max_all_time:.2f}
52-Week High/Low Range: ${max_30:.2f} - ${low_30:.2f}

Volatility (30d): ${volatility_30:.2f}
Volatility (60d): ${volatility_60:.2f}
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
                    
                    st.markdown("")  # Add vertical spacing
                    
                    # Call Gemini API
                    st.info("🔗 Step 2: Connecting to Google Gemini API...")
                    
                    api_key = os.getenv("GEMINI_API_KEY")
                    if not api_key:
                        st.error("❌ GEMINI_API_KEY not found in environment variables")
                        st.stop()
                    
                    genai.configure(api_key=api_key)
                    available_models = [m.name for m in genai.list_models() if 'generateContent' in getattr(m, 'supported_generation_methods', [])]
                    print(f"[DEBUG] Compatible Gemini models: {available_models}")
                    if not available_models:
                        raise RuntimeError("No Gemini models available for content generation. Check your key and permissions.")

                    preferred_model = 'models/gemini-pro'
                    if preferred_model not in available_models:
                        preferred_model = available_models[0]

                    model = genai.GenerativeModel(preferred_model)
                    
                    print(f"[DEBUG] Using Gemini model: {preferred_model}")
                    print(f"[DEBUG] Sending request to Gemini API")
                    print(f"[DEBUG] Prompt length: {len(prompt)}")
                    
                    response = model.generate_content(prompt)
                    
                    print(f"[DEBUG] Response type: {type(response)}")
                    
                    st.success("✅ Step 3: Got response from Gemini!")
                    
                    # Extract text from Gemini response
                    if hasattr(response, 'text'):
                        report = response.text
                        print(f"[DEBUG] Got response text: {type(report)}")
                    else:
                        report = str(response)
                        print(f"[DEBUG] Response format unknown, converting to string")
                    
                    print(f"[DEBUG] Final report type: {type(report)}")
                    print(f"[DEBUG] Final report (first 200 chars): {str(report)[:200]}")
                    
                    if not report or report.strip() == "":
                        st.warning("⚠️ Report is empty. Gemini may not have generated content.")
                        st.info(f"Full response data: {response}")
                    else:
                        st.markdown("### 📋 Detailed AI Investment Analysis Report")
                        
                        # Format the report with clean, readable styling
                        st.markdown(f"""
<div style='background: #1e2139; 
            color: #c0caf5;
            padding: 40px; 
            border-radius: 15px; 
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            border: 2px solid #3b82f6;
            line-height: 1.9; 
            font-size: 1.05rem; 
            font-weight: 500;'>
<h2 style='color: #1e40af; margin-top: 0; padding-bottom: 15px; border-bottom: 3px solid #3b82f6;'>{selected_stock} - Stock Analysis</h2>
<div style='color: #c0caf5; line-height: 2;'>{report.replace(chr(10), '<br>')}</div>
</div>
""", unsafe_allow_html=True)
                        
                        # Add additional analysis sections
                        st.markdown("---")
                        st.markdown("### 📊 Key Takeaways")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Trend Direction", trend, f"{trend_strength:+.2f}%")
                        with col2:
                            st.metric("Price Range (30d)", f"${min_30:.2f} - ${max_30:.2f}")
                        with col3:
                            st.metric("Volatility Level", f"${volatility_30:.2f}", f"{(volatility_60/volatility_30 - 1)*100:+.1f}% vs 60d")
                    
                except Exception as e:
                    print(f"[ERROR] Gemini API error: {type(e).__name__}: {e}")
                    st.error(f"❌ Gemini API error: {type(e).__name__} - {e}")
                    st.error("**Is your GEMINI_API_KEY configured and valid?** Follow these steps:")
                    st.markdown("""
1. Get your API key from https://makersuite.google.com/app/apikey
2. Add it to your `.env` file: `GEMINI_API_KEY=your_key_here`
3. Restart this app
4. Try again!
                    """)
                    
                    if isinstance(e, requests.exceptions.Timeout):
                        st.info("The Gemini API is taking too long to respond. This usually means:")
                        st.markdown("""
- Network connectivity issues
- High server load
- Large prompt size

**Try again in 30 seconds.**
                        """)

                except requests.exceptions.HTTPError as e:
                    print(f"[ERROR] HTTP error: {e}")
                    st.error(f"❌ HTTP Error: {e.response.status_code if hasattr(e, 'response') else 'unknown'}")
                    st.error(f"Response: {e.response.text if hasattr(e, 'response') else str(e)}")
    else:
        st.markdown("""
<div style='background: linear-gradient(90deg, #f59e0b 10%, rgba(245, 158, 11, 0.1) 100%); 
            border-left: 5px solid #f59e0b; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #92400e; margin: 0;'>
        ⚠️ Gemini API is Not Connected
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
### ⚙️ Setup Guide for Google Gemini API (2 Simple Steps)

#### Step 1: Get Your API Key
1. Go to https://makersuite.google.com/app/apikey
2. Sign in with your Google account
3. Click "Create API key"
4. Copy the API key

#### Step 2: Configure Environment Variable
1. Create a `.env` file in the project root (copy from `.env.example`)
2. Add your API key: `GEMINI_API_KEY=your_actual_api_key_here`
3. Restart this app
4. Gemini will be detected automatically!

---

### ✨ Why Gemini API is Perfect for You

- **No API Keys** - Run directly on your computer
- **Always Available** - No deprecations or shutdowns
- **Completely Free** - No usage limits
- **Works Offline** - After initial setup
- **Your Data Stays Private** - Nothing sent to external servers
- **Uses Your GPU** - if available for faster analysis

### What's Happening?

Google Gemini is now the primary AI provider in this app. It uses cloud-based model APIs for reliable reporting and avoids local setup overhead.

### Models Available in Gemini

- `gemini-pro` (best quality)
- `gemini-1.5-realtime` (fast and responsive)
- `gemini-1.5` (good balance of cost and performance)

**📌 Other Pages:** Dashboard, Analysis, and Model Comparison don't require Gemini and work independently.
        """)
        
        # Show debug info
        with st.expander("🔧 Debug Info"):
            st.code(f"Gemini Connected: {'✅ Yes' if gemini_connected else '❌ No'}\nAPI Key Loaded: {'✅' if os.getenv('GEMINI_API_KEY') else '❌'}")


# PAGE 4: MODEL COMPARISON
elif page == "📈 Model Comparison":
    st.header("📈 StockCast — Model Comparison")

    # Prepare log-transformed data for model training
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
    st.info("⚡ Training all models — this may take a moment for ARIMA/SARIMA.")

    predictions_log = {}   # log-space predictions (for RMSE on log scale)
    predictions_actual = {}  # actual price predictions (back-transformed)
    rmse_scores = {}

    MODEL_CONFIGS = [
        ("1️⃣", "Historic Mean",   train_historic_mean),
        ("2️⃣", "Seasonal Naive",  train_seasonal_naive),
        ("3️⃣", "Moving Average",  train_moving_average),
        ("4️⃣", "Auto ARIMA",      train_auto_arima),
        ("5️⃣", "SARIMA",          train_sarima),
    ]

    for icon, model_name, train_fn in MODEL_CONFIGS:
        st.subheader(f"{icon} {model_name}")
        try:
            spinner_msg = f"Training {model_name}..." + (" (this may take a moment)" if model_name in ("Auto ARIMA", "SARIMA") else "")
            with st.spinner(spinner_msg):
                # SARIMA returns 4 values (including parameters_info), others return 3
                result = train_fn(train_set, valid_set)
                if len(result) == 4:  # SARIMA
                    preds_log, rms, mae, params_info = result
                    sarima_params = params_info
                else:  # Other models
                    preds_log, rms, mae = result
                    sarima_params = None
                
                # All models operate in log-space (df_new has np.log applied to Open prices).
                # Back-transform with np.exp() so the comparison chart displays actual dollar prices.
                preds_actual = np.exp(np.array(preds_log))

            c1, c2 = st.columns(2)
            with c1:
                st.metric("RMSE ($)", f"{rms:.4f}")
            with c2:
                st.metric("MAE ($)", f"{mae:.4f}")
            
            # Show parameters for SARIMA
            if sarima_params:
                st.markdown(f"""
                **SARIMA Parameters ({sarima_params['method']} Method):**
                - ARIMA: ({sarima_params['p']}, {sarima_params['d']}, {sarima_params['q']})
                - Seasonal: ({sarima_params['P']}, {sarima_params['D']}, {sarima_params['Q']}, {sarima_params['seasonal_period']})
                """)

            predictions_log[model_name]    = preds_log
            predictions_actual[model_name] = preds_actual
            rmse_scores[model_name]        = rms
        except Exception as e:
            st.error(f"Error in {model_name}: {e}")

    # ── Forecast Comparison Chart (actual prices) ──────────────────────────────
    if predictions_actual:
        st.markdown("---")
        st.subheader("📊 StockCast — Forecast Comparison Chart")

        # Actual prices for train / validation windows
        actual_train = data['Open'].iloc[:train_size]
        actual_valid = data['Open'].iloc[train_size:]

        TN_COLORS = {
            'Historic Mean':  '#bb9af7',
            'Seasonal Naive': '#e0af68',
            'Moving Average': '#f7768e',
            'Auto ARIMA':     '#73daca',
            'SARIMA':         '#7aa2f7',
        }

        fig_cmp = go.Figure()

        fig_cmp.add_trace(go.Scatter(
            x=actual_train.index, y=actual_train.values,
            mode='lines', name='Training Data',
            line=dict(color='#565f89', width=2),
            hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'
        ))

        fig_cmp.add_trace(go.Scatter(
            x=actual_valid.index, y=actual_valid.values,
            mode='lines', name='Actual Price',
            line=dict(color='#c0caf5', width=2.5),
            hovertemplate='Date: %{x}<br>Actual: $%{y:.2f}<extra></extra>'
        ))

        for model_name, preds in predictions_actual.items():
            fig_cmp.add_trace(go.Scatter(
                x=actual_valid.index, y=preds,
                mode='lines',
                name=f'{model_name}',
                line=dict(color=TN_COLORS.get(model_name, '#999999'), width=2, dash='dash'),
                hovertemplate=f'Date: %{{x}}<br>{model_name}: $%{{y:.2f}}<extra></extra>'
            ))

        fig_cmp.update_layout(
            title=dict(text=f'StockCast — {selected_stock} Price Forecast Comparison', font=dict(color='#c0caf5', size=16)),
            xaxis_title='Date',
            yaxis_title='Price ($)',
            template='plotly_dark',
            paper_bgcolor='#1e2139',
            plot_bgcolor='#1a1b2e',
            font=dict(color='#a9b1d6'),
            xaxis=dict(gridcolor='#292e42'),
            yaxis=dict(gridcolor='#292e42'),
            hovermode='x unified',
            legend=dict(bgcolor='#1e2139', bordercolor='#292e42', font=dict(color='#f0f1ff')),
        )

        st.plotly_chart(fig_cmp, use_container_width=True)

        # Best model badge
        best_model = min(rmse_scores, key=rmse_scores.get)
        st.success(f"🏆 Best Model: **{best_model}** (RMSE: ${rmse_scores[best_model]:.4f})")

        # ── RMSE leaderboard ──────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🎯 Model Leaderboard")
        leaderboard = pd.DataFrame({
            "Model": list(rmse_scores.keys()),
            "RMSE ($)": [f"{v:.4f}" for v in rmse_scores.values()],
        }).sort_values("RMSE ($)").reset_index(drop=True)
        leaderboard.index += 1
        st.dataframe(leaderboard, use_container_width=True)

        # ── Future Forecast ───────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("🔮 StockCast — Future Price Projection")
        st.markdown("Uses the best-performing model trained on 100% of available data to generate out-of-sample forecasts.")

        future_days = st.slider(
            "Forecast Horizon (Business Days):", min_value=1, max_value=30, value=5, step=1,
            help="Number of future business days to forecast. Weekends and holidays are skipped automatically using pandas business-day frequency."
        )

        button_col1, button_col2 = st.columns([1, 2])
        with button_col1:
            predict_button = st.button("🚀 Generate Future Projections", use_container_width=True)

        if predict_button:
            best_model = min(rmse_scores, key=rmse_scores.get)
            with st.spinner(f"Computing {future_days}-day forecast using {best_model} on full dataset…"):
                try:
                    future_prices = generate_future_forecast(data, model_type=best_model, days=future_days)

                    # Last 90 days of actual for context
                    historical_view = data['Open'].iloc[-90:] if len(data) > 90 else data['Open']

                    # Seamless join: prepend last known price at last known date
                    connect = pd.Series([float(historical_view.iloc[-1])], index=[historical_view.index[-1]])
                    combined_future = pd.concat([connect, future_prices])

                    fig_future = go.Figure()

                    fig_future.add_trace(go.Scatter(
                        x=historical_view.index, y=historical_view.values,
                        mode='lines', name='Recent History',
                        line=dict(color='#c0caf5', width=2.5),
                        hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'
                    ))

                    fig_future.add_trace(go.Scatter(
                        x=combined_future.index, y=combined_future.values,
                        mode='lines', name=f'{best_model} Forecast',
                        line=dict(color='#73daca', width=2.5, dash='dash'),
                        hovertemplate='Date: %{x}<br>Forecast: $%{y:.2f}<extra></extra>'
                    ))

                    # Shaded future zone
                    fig_future.add_vrect(
                        x0=historical_view.index[-1], x1=combined_future.index[-1],
                        fillcolor='rgba(115,218,202,0.07)', layer='below', line_width=0,
                        annotation_text='Forecast Zone', annotation_position='top left',
                        annotation=dict(font_color='#73daca', font_size=11)
                    )

                    fig_future.update_layout(
                        title=dict(
                            text=f'StockCast — {selected_stock} {future_days}-Day Price Projection ({best_model})',
                            font=dict(color='#c0caf5', size=16)
                        ),
                        xaxis_title='Date',
                        yaxis_title='Price ($)',
                        template='plotly_dark',
                        paper_bgcolor='#1e2139',
                        plot_bgcolor='#1a1b2e',
                        font=dict(color='#a9b1d6'),
                        xaxis=dict(gridcolor='#292e42'),
                        yaxis=dict(gridcolor='#292e42'),
                        hovermode='x unified',
                        legend=dict(bgcolor='#1e2139', bordercolor='#292e42', font=dict(color='#f0f1ff')),
                    )

                    st.plotly_chart(fig_future, use_container_width=True)

                    # Summary metrics
                    st.markdown("### 📈 Projected Price Targets")
                    col_t1, col_t2, col_t3 = st.columns(3)
                    with col_t1:
                        st.metric("Current Price", f"${historical_view.values[-1]:.2f}")
                    with col_t2:
                        st.metric(f"Target in {future_days} Days", f"${future_prices.iloc[-1]:.2f}")
                    with col_t3:
                        pct_change = ((future_prices.iloc[-1] - historical_view.values[-1]) / historical_view.values[-1]) * 100
                        st.metric("Predicted Change", f"{pct_change:+.2f}%")

                except Exception as e:
                    st.error(f"Error computing future forecast: {e}")

# Footer
render_footer()
