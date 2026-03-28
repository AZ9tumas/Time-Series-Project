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
from groq import Groq
import os
from math import ceil
import warnings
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

# Initialize Groq client
@st.cache_resource
def get_groq_client():
    try:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "":
            return None
        # Initialize with timeout handling
        client = Groq(api_key=api_key, timeout=30.0)
        return client
    except Exception as e:
        print(f"Groq initialization error: {e}")
        return None

# Custom styling with better colors
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    /* Main background */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
    }
    
    /* Metrics styling */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.2);
        color: white;
        border: none;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 36px;
        font-weight: 700;
        color: white !important;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricLabel"] {
        color: rgba(255, 255, 255, 0.85) !important;
        font-size: 14px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricDelta"] {
        color: rgba(255, 255, 255, 0.95) !important;
        font-weight: 600;
    }
    
    /* Input elements */
    .stSelectbox, .stMultiSelect, input, select {
        border-radius: 8px !important;
        border: 2px solid #e0e0e0 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 30px !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3) !important;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.5) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) !important;
    }
    
    /* Alert messages styling */
    .stAlert {
        padding: 0 !important;
        margin: 15px 0 !important;
    }
    
    [data-testid="stAlertContainer"] {
        padding: 16px 20px !important;
        border-radius: 10px !important;
        border-left: 5px solid #667eea !important;
        background: #f0f4ff !important;
        margin: 15px 0 !important;
    }
    
    /* Success alert */
    [data-testid="stAlert"]:has-text("✅") {
        background: linear-gradient(90deg, #10b981 10%, rgba(16, 185, 129, 0.1) 100%) !important;
        border-left: 5px solid #10b981 !important;
    }
    
    div[data-testid="stAlert"]:has-text("✅") p {
        color: #047857 !important;
        font-weight: 500 !important;
    }
    
    /* Info alert */
    [data-testid="stAlert"]:has-text("ℹ") {
        background: linear-gradient(90deg, #3b82f6 10%, rgba(59, 130, 246, 0.1) 100%) !important;
        border-left: 5px solid #3b82f6 !important;
    }
    
    div[data-testid="stAlert"]:has-text("ℹ") p {
        color: #1e40af !important;
        font-weight: 500 !important;
    }
    
    /* Warning alert */
    [data-testid="stAlert"]:has-text("⚠") {
        background: linear-gradient(90deg, #f59e0b 10%, rgba(245, 158, 11, 0.1) 100%) !important;
        border-left: 5px solid #f59e0b !important;
    }
    
    div[data-testid="stAlert"]:has-text("⚠") p {
        color: #92400e !important;
        font-weight: 500 !important;
    }
    
    /* Error alert */
    [data-testid="stAlert"]:has-text("❌") {
        background: linear-gradient(90deg, #ef4444 10%, rgba(239, 68, 68, 0.1) 100%) !important;
        border-left: 5px solid #ef4444 !important;
    }
    
    div[data-testid="stAlert"]:has-text("❌") p {
        color: #991b1b !important;
        font-weight: 500 !important;
    }
    
    /* Heading styling */
    h1 {
        color: #1a1a2e !important;
        font-weight: 800 !important;
        font-size: 2.5rem !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -1px;
    }
    
    h2 {
        color: #2d2d44 !important;
        font-weight: 700 !important;
        font-size: 1.8rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    h3 {
        color: #404060 !important;
        font-weight: 600 !important;
        font-size: 1.3rem !important;
        margin-top: 1rem !important;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
    }
    
    /* Spinner styling */
    .stSpinner {
        color: #667eea !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(90deg, #f0f4ff 0%, #f9fafb 100%) !important;
        border-radius: 8px !important;
        border: 2px solid #e5e7eb !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(90deg, #e0e7ff 0%, #f3f4f6 100%) !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%) !important;
    }
    
    [data-testid="stSidebar"] h1 {
        color: white !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #e0e0e0 !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stSidebar"] [role="radio"] {
        margin: 8px 0 !important;
    }
    
    /* Code block styling */
    code {
        background: #f5f5f5 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        color: #d63384 !important;
        font-size: 0.85rem !important;
    }
    
    .streamlit-expanderHeader code {
        background: transparent !important;
        color: #667eea !important;
    }
</style>
""", unsafe_allow_html=True)

# Title with emoji
col1, col2 = st.columns([0.08, 0.92])
with col1:
    st.markdown("<h1 style='font-size: 3rem; margin: 0;'>📈</h1>", unsafe_allow_html=True)
with col2:
    st.markdown("<h1 style='margin-top: 0.2rem;'>Stock Price Prediction AI</h1>", unsafe_allow_html=True)

st.markdown("""
<div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
            color: white; padding: 15px; border-radius: 8px; 
            margin-bottom: 1.5rem; font-size: 1.1rem; font-weight: 500;'>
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
    
    client = get_groq_client()
    
    # Check API key status
    api_key_exists = os.getenv("GROQ_API_KEY", "").strip() != ""
    
    if client and api_key_exists:
        st.markdown("""
<div style='background: linear-gradient(90deg, #10b981 10%, rgba(16, 185, 129, 0.1) 100%); 
            border-left: 5px solid #10b981; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #047857; margin: 0; display: flex; align-items: center;'>
        ✅ Groq API is Configured and Ready
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 10%, rgba(59, 130, 246, 0.1) 100%); 
            border-left: 5px solid #3b82f6; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <p style='color: #1e40af; margin: 0; font-size: 1.05rem;'>
        🚀 Click the button below to generate AI-powered stock analysis
    </p>
</div>
""", unsafe_allow_html=True)
        
        if st.button("🤖 Generate AI Report", use_container_width=True, key="generate_ai"):
            with st.spinner("🔄 AI is analyzing your data..."):
                try:
                    # Prepare data summary for AI
                    current_price = data['Open'].iloc[-1]
                    prev_30 = data['Open'].iloc[-30] if len(data) > 30 else data['Open'].iloc[0]
                    price_change = ((current_price - prev_30) / prev_30 * 100) if prev_30 != 0 else 0
                    volatility = data['Open'].iloc[-30:].std()
                    avg_volume = data['Volume'].iloc[-30:].mean() if 'Volume' in data.columns else 0
                    
                    prompt = f"""Provide a 3-paragraph investment analysis for this stock:
                    
Current Price: ₹{current_price:.2f}
30-Day Change: {price_change:+.2f}%
Volatility (30d): ₹{volatility:.2f}
Avg Daily Volume: {avg_volume/1e6:.2f}M shares
Data Points: {len(data)} days

Guidelines:
1. Market Momentum: Analyze recent price trend and direction
2. Risk Assessment: Evaluate volatility and trading patterns
3. Investment Recommendation: Provide actionable insights for investors

Be concise and practical."""
                    
                    message = client.messages.create(
                        model="mixtral-8x7b-32768",
                        max_tokens=1024,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    report = message.content[0].text
                    
                    st.markdown("### 📋 AI Analysis Report")
                    st.markdown(f"""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            color: white; padding: 30px; border-radius: 12px; 
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
            line-height: 1.8; font-size: 1.05rem;'>
{report}
</div>
""", unsafe_allow_html=True)
                    
                except Exception as e:
                    st.markdown(f"""
<div style='background: linear-gradient(90deg, #ef4444 10%, rgba(239, 68, 68, 0.1) 100%); 
            border-left: 5px solid #ef4444; padding: 16px 20px; border-radius: 8px;'>
    <p style='color: #991b1b; margin: 0; font-weight: 500;'>
        ❌ Error generating report: {str(e)}
    </p>
</div>
""", unsafe_allow_html=True)
                    st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 10%, rgba(59, 130, 246, 0.1) 100%); 
            border-left: 5px solid #3b82f6; padding: 16px 20px; border-radius: 8px; margin-top: 10px;'>
    <p style='color: #1e40af; margin: 0;'>
        💡 Try restarting the app (Ctrl+C and run again) or check your API key
    </p>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style='background: linear-gradient(90deg, #f59e0b 10%, rgba(245, 158, 11, 0.1) 100%); 
            border-left: 5px solid #f59e0b; padding: 16px 20px; border-radius: 8px; margin-bottom: 20px;'>
    <h3 style='color: #92400e; margin: 0;'>
        ⚠️ GROQ API Key Not Detected
    </h3>
</div>
""", unsafe_allow_html=True)
        
        st.markdown("""
### ⚙️ Quick Setup Guide

#### Option 1: Configure `.env` File (Recommended)
1. In the project root, create a file called `.env`
2. Add this line:
   ```
   GROQ_API_KEY=your_api_key_here
   ```
3. Replace `your_api_key_here` with your actual Groq API key
4. **Restart the Streamlit app** (Ctrl+C to stop, then `streamlit run app.py`)

#### Option 2: Get a Free Groq API Key
- Visit 🔗 https://console.groq.com/keys
- Sign up with your email (free)
- Create an API key
- Copy it and use in step 1 above

#### Option 3: Restart the App
If you already have the API key in `.env`:
1. **Stop the app**: Press `Ctrl+C` in the terminal
2. **Restart**: Run `streamlit run app.py`

---

**📌 Other Pages:** All other pages (Dashboard, Analysis, Model Comparison) work perfectly without the API key!
        """)
        
        # Show debug info
        with st.expander("🔧 Debug Info"):
            st.code(f"API Key Configured: {api_key_exists}\nClient Status: {'✅ Ready' if client else '❌ Failed'}")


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
