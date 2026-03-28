import streamlit as st

def apply_custom_styling():
    """
    Applies a premium, classy aesthetic to the Streamlit app.
    Features: Minimalist spacing, high-end typography, subtle shadows, and sophisticated color palette.
    """
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        
        * {
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Main background - refined minimal light gray */
        .stApp {
            background-color: #fafbfc !important;
        }
        
        /* Metrics styling - premium glassmorphic cards */
        [data-testid="stMetric"] {
            background: #ffffff !important;
            padding: 24px 28px !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03) !important;
            border: 1px solid rgba(0,0,0,0.04) !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06) !important;
        }
        
        [data-testid="stMetricValue"] {
            font-size: 32px !important;
            font-weight: 700 !important;
            color: #111827 !important;
            letter-spacing: -0.5px !important;
        }
        
        [data-testid="stMetricLabel"] {
            color: #6b7280 !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            text-transform: uppercase !important;
            letter-spacing: 1px !important;
        }
        
        /* Input elements - sophisticated minimal style */
        .stSelectbox > div > div, .stMultiSelect > div, input, select {
            border-radius: 8px !important;
            border: 1px solid #e5e7eb !important;
            background: #ffffff !important;
            color: #1f2937 !important;
            box-shadow: 0 2px 5px rgba(0,0,0,0.01) !important;
        }
        
        .stSelectbox > div > div:focus-within, input:focus {
            border-color: #111827 !important;
            box-shadow: 0 0 0 1px #111827 !important;
        }
        
        /* Button styling - Obsidian / Graphite */
        .stButton > button {
            background: linear-gradient(145deg, #111827 0%, #1f2937 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.6rem 1.5rem !important;
            font-weight: 500 !important;
            letter-spacing: 0.5px;
            font-size: 15px !important;
            box-shadow: 0 4px 10px rgba(17, 24, 39, 0.15) !important;
            transition: all 0.3s ease !important;
            width: 100%;
        }
        
        .stButton > button:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 15px rgba(17, 24, 39, 0.25) !important;
            background: linear-gradient(145deg, #000000 0%, #111827 100%) !important;
        }
        
        /* Refined Headers */
        h1, h2, h3 {
            font-weight: 700 !important;
            letter-spacing: -0.5px !important;
        }
        h2 { font-size: 1.6rem !important; margin-top: 1.5rem !important; }
        
        /* Dataframe styling - clean */
        .dataframe {
            border-radius: 8px !important;
            border: 1px solid #e5e7eb !important;
        }
        
        /* Sidebar styling - soft muted back */
        [data-testid="stSidebar"] {
            background-color: #f3f4f6 !important;
            border-right: 1px solid #e5e7eb !important;
        }
        
        /* Expander styling - seamless */
        .streamlit-expanderHeader {
            background: #ffffff !important;
            border-radius: 8px !important;
            border: 1px solid #e5e7eb !important;
            color: #1f2937 !important;
            font-weight: 500 !important;
        }
        
        /* Premium Alert Overrides */
        [data-testid="stAlertContainer"] {
            border-radius: 8px !important;
            border: 1px solid rgba(0,0,0,0.05) !important;
            box-shadow: 0 2px 8px rgba(0,0,0,0.02) !important;
        }
    </style>
    """, unsafe_allow_html=True)

def render_main_header():
    col1, col2 = st.columns([0.06, 0.94])
    with col1:
        st.markdown("<h1 style='font-size: 2.5rem; margin: 0;'>⚜️</h1>", unsafe_allow_html=True)
    with col2:
        st.markdown("<h1 style='color: #111827; font-weight: 800; letter-spacing: -1px; margin: 0;'>Lumina AI <span style='font-size: 1.2rem; color: #6b7280; font-weight: 400;'>| Quantitative Strategies</span></h1>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: #111827; 
                color: #d1d5db; padding: 16px 24px; border-radius: 8px; 
                margin-top: 10px; margin-bottom: 2rem; font-size: 0.95rem; font-weight: 400; 
                letter-spacing: 0.5px; border-left: 4px solid #d4af37;'>
        Advanced Statistical Forecasting & AI-Powered Market Intelligence
    </div>
    """, unsafe_allow_html=True)

def render_sidebar_header():
    st.sidebar.markdown("""
    <div style='background: #111827; color: #ffffff; padding: 20px; border-radius: 8px; margin-bottom: 20px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1); border-bottom: 3px solid #d4af37;'>
        <div style='margin: 0; font-size: 1.2rem; font-weight: 600; color: #ffffff !important; letter-spacing: 0.5px;'>Control Panel</div>
        <p style='margin: 5px 0 0 0; font-size: 0.8rem; color: #9ca3af;'>Equities Data & Parameters</p>
    </div>
    """, unsafe_allow_html=True)

def render_footer():
    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; padding: 40px 20px; margin-top: 3rem;">'
        '<h3 style="color: #111827; margin: 0 0 10px 0; font-size: 1.1rem; font-weight: 600;">Lumina AI Forecasting Engine</h3>'
        '<p style="color: #6b7280; margin: 0; font-size: 12px; line-height: 1.8; letter-spacing: 0.5px;">'
        'ARIMA • SARIMA • Exponential Moving Averages<br/>'
        'Powered by Scikit-Learn, Streamlit & Local LLMs<br/>'
        '<span style="color: #9ca3af;">High-Fidelity Financial Inference</span>'
        '</p></div>',
        unsafe_allow_html=True
    )

def render_stock_info_card(selected_stock, current_price, price_change, price_change_color, price_change_arrow, date_str, data_len):
    st.markdown(f"""
    <div style='background: #ffffff; padding: 30px; border-radius: 12px; margin-bottom: 2rem;
                box-shadow: 0 10px 30px rgba(0,0,0,0.04); border: 1px solid rgba(0,0,0,0.05);'>
        <div style='display: flex; justify-content: space-between; align-items: baseline;'>
            <div>
                <p style='color: #6b7280; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.5px; margin: 0 0 5px 0;'>Primary Asset</p>
                <h1 style='margin: 0 0 8px 0; font-size: 2.4rem; font-weight: 800; color: #111827 !important; letter-spacing: -1px;'>{selected_stock}</h1>
                <span style='font-size: 0.85rem; color: #6b7280; background: #f3f4f6; padding: 4px 10px; border-radius: 4px; font-weight: 500;'>
                    {date_str} • {data_len} Trading Days
                </span>
            </div>
            <div style='text-align: right;'>
                <div style='font-size: 2.2rem; font-weight: 700; color: #111827;'>${current_price:.2f}</div>
                <div style='font-size: 1.1rem; font-weight: 600; color: {price_change_color}; background: {"rgba(16, 185, 129, 0.1)" if price_change >= 0 else "rgba(239, 68, 68, 0.1)"}; padding: 4px 12px; border-radius: 6px; display: inline-block; margin-top: 5px;'>
                    {price_change_arrow} {abs(price_change):.2f}%
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
