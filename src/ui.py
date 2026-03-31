import streamlit as st

# Tokyo Night colour palette
TN_BG        = "#1a1b2e"
TN_BG_DARK   = "#13141f"
TN_BG_CARD   = "#1e2139"
TN_BG_HL     = "#292e42"
TN_FG        = "#f0f1ff"
TN_FG_DIM    = "#e0e5f0"
TN_COMMENT   = "#8a94b0"
TN_BLUE      = "#7aa2f7"
TN_CYAN      = "#73daca"
TN_PURPLE    = "#bb9af7"
TN_GREEN     = "#9ece6a"
TN_ORANGE    = "#ff9e64"
TN_RED       = "#f7768e"
TN_YELLOW    = "#e0af68"
TN_BORDER    = "#2a2b3d"


def apply_custom_styling():
    """
    Applies the Tokyo Night dark theme to the Streamlit app.
    """
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@300;400;500;600;700&display=swap');

        * {{
            font-family: 'Inter', sans-serif !important;
        }}

        /* ── App Background ── */
        .stApp {{
            background-color: {TN_BG} !important;
            color: {TN_FG} !important;
        }}

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {{
            background-color: {TN_BG_DARK} !important;
            border-right: 1px solid {TN_BORDER} !important;
        }}

        [data-testid="stSidebar"] * {{
            color: {TN_FG_DIM} !important;
        }}

        /* ── Headings ── */
        h1, h2, h3, h4, h5, h6 {{
            color: {TN_FG} !important;
            font-weight: 700 !important;
            letter-spacing: -0.3px !important;
        }}

        p, li, span, label, div {{
            color: {TN_FG_DIM};
        }}

        /* ── Metric cards ── */
        [data-testid="stMetric"] {{
            background: {TN_BG_CARD} !important;
            padding: 20px 24px !important;
            border-radius: 12px !important;
            border: 1px solid {TN_BORDER} !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}

        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 24px rgba(122,162,247,0.12) !important;
        }}

        [data-testid="stMetricValue"] {{
            font-size: 28px !important;
            font-weight: 700 !important;
            color: {TN_CYAN} !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        [data-testid="stMetricLabel"] {{
            color: {TN_COMMENT} !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 1.2px !important;
        }}

        [data-testid="stMetricDelta"] {{
            font-size: 13px !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* ── Input elements ── */
        .stSelectbox > div > div,
        .stMultiSelect > div,
        input, select, textarea {{
            border-radius: 8px !important;
            border: 1px solid {TN_BORDER} !important;
            background: {TN_BG_CARD} !important;
            color: {TN_FG} !important;
        }}

        .stSelectbox > div > div:focus-within, input:focus {{
            border-color: {TN_BLUE} !important;
            box-shadow: 0 0 0 2px rgba(122,162,247,0.25) !important;
        }}

        /* ── Buttons ── */
        .stButton > button {{
            background: linear-gradient(135deg, {TN_BLUE} 0%, {TN_PURPLE} 100%) !important;
            color: {TN_BG_DARK} !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.6rem 1.6rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.5px;
            font-size: 14px !important;
            transition: all 0.25s ease !important;
            width: 100%;
        }}

        .stButton > button:hover {{
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px rgba(122,162,247,0.35) !important;
            filter: brightness(1.1);
        }}

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {{
            background: {TN_BG_DARK} !important;
            border-radius: 10px !important;
            padding: 4px !important;
            gap: 4px;
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px !important;
            color: {TN_COMMENT} !important;
            font-weight: 500 !important;
            padding: 8px 16px !important;
        }}

        .stTabs [aria-selected="true"] {{
            background: {TN_BG_CARD} !important;
            color: {TN_BLUE} !important;
        }}

        /* ── Divider ── */
        hr {{
            border: none !important;
            height: 1px !important;
            background: {TN_BORDER} !important;
            margin: 1.5rem 0 !important;
        }}

        /* ── Expander ── */
        .streamlit-expanderHeader {{
            background: {TN_BG_CARD} !important;
            border-radius: 8px !important;
            border: 1px solid {TN_BORDER} !important;
            color: {TN_FG_DIM} !important;
            font-weight: 500 !important;
        }}

        /* ── Alerts ── */
        [data-testid="stAlertContainer"] {{
            border-radius: 8px !important;
            border-left-width: 4px !important;
        }}

        /* ── Radio ── */
        [data-testid="stRadio"] label {{
            color: {TN_FG_DIM} !important;
        }}

        /* ── Code ── */
        code, pre {{
            font-family: 'JetBrains Mono', monospace !important;
            background: {TN_BG_DARK} !important;
            color: {TN_CYAN} !important;
            border-radius: 6px !important;
        }}

        /* ── Scrollbar ── */
        ::-webkit-scrollbar {{
            width: 6px;
            height: 6px;
        }}
        ::-webkit-scrollbar-track {{ background: {TN_BG_DARK}; }}
        ::-webkit-scrollbar-thumb {{ background: {TN_BG_HL}; border-radius: 3px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: {TN_COMMENT}; }}

        /* ── DataFrame ── */
        .dataframe {{
            background: {TN_BG_CARD} !important;
            border: 1px solid {TN_BORDER} !important;
            border-radius: 8px !important;
            color: {TN_FG} !important;
        }}

        /* ── Spacing fixes for overlapping elements ── */
        [data-testid="stExpander"] {{
            margin-bottom: 16px !important;
        }}

        [data-testid="stAlert"] {{
            margin-bottom: 16px !important;
            margin-top: 12px !important;
        }}

        .streamlit-expanderHeader {{
            margin-bottom: 12px !important;
        }}
    </style>
    """, unsafe_allow_html=True)


def render_main_header():
    st.markdown(f"""
    <div style='display:flex; align-items:center; gap:16px; margin-bottom:8px;'>
        <span style='font-size:2.6rem;'>🛰️</span>
        <div>
            <h1 style='margin:0; font-size:2.2rem; font-weight:800; letter-spacing:-1px;
                       color:{TN_FG};'>
                Stock<span style='color:{TN_BLUE};'>Cast</span>
            </h1>
            <p style='margin:0; color:{TN_COMMENT}; font-size:0.88rem; letter-spacing:1.5px; text-transform:uppercase;'>
                Quantitative Forecasting &amp; AI Market Intelligence
            </p>
        </div>
    </div>
    <div style='height:2px; background:linear-gradient(90deg,{TN_BLUE},{TN_PURPLE},{TN_CYAN}); border-radius:2px; margin-bottom:1.8rem;'></div>
    """, unsafe_allow_html=True)


def render_sidebar_header():
    st.sidebar.markdown(f"""
    <div style='background:{TN_BG_CARD}; color:{TN_FG}; padding:18px 16px; border-radius:10px;
                margin-bottom:16px; border:1px solid {TN_BORDER}; border-top:3px solid {TN_BLUE};'>
        <div style='font-size:1rem; font-weight:700; color:{TN_FG}; letter-spacing:0.5px;'>⚙️ Control Panel</div>
        <p style='margin:4px 0 0 0; font-size:0.78rem; color:{TN_COMMENT};'>Equities Data &amp; Parameters</p>
    </div>
    """, unsafe_allow_html=True)


def render_footer():
    st.markdown("---")
    st.markdown(
        f'<div style="text-align:center; padding:32px 20px; margin-top:2rem;">'
        f'<h3 style="color:{TN_BLUE}; margin:0 0 8px 0; font-size:1rem; font-weight:600; letter-spacing:1px; text-transform:uppercase;">StockCast Forecasting Engine</h3>'
        f'<p style="color:{TN_COMMENT}; margin:0; font-size:11px; line-height:1.9; letter-spacing:0.3px;">'
        f'Auto ARIMA &bull; SARIMA &bull; Historic Mean &bull; Seasonal Naive<br/>'
        f'Powered by Statsmodels, pmdarima, Streamlit &amp; Google Gemini<br/>'
        f'<span style="color:{TN_BORDER};">Tokyo Night Edition</span>'
        f'</p></div>',
        unsafe_allow_html=True
    )


def render_stock_info_card(selected_stock, current_price, price_change, price_change_color, price_change_arrow, date_str, data_len):
    badge_bg = "rgba(158,206,106,0.12)" if price_change >= 0 else "rgba(247,118,142,0.12)"
    st.markdown(f"""
    <div style='background:{TN_BG_CARD}; padding:28px; border-radius:14px; margin-bottom:1.8rem;
                border:1px solid {TN_BORDER}; border-left:4px solid {TN_BLUE};
                box-shadow:0 4px 24px rgba(0,0,0,0.3);'>
        <div style='display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;'>
            <div>
                <p style='color:{TN_COMMENT}; font-size:0.75rem; font-weight:600; text-transform:uppercase;
                           letter-spacing:2px; margin:0 0 6px 0;'>Primary Asset</p>
                <h1 style='margin:0 0 8px 0; font-size:2.2rem; font-weight:800; color:{TN_FG}; letter-spacing:-0.5px;'>{selected_stock}</h1>
                <span style='font-size:0.8rem; color:{TN_COMMENT}; background:{TN_BG_HL}; padding:4px 10px; border-radius:6px; font-weight:500;'>
                    {date_str} &bull; {data_len} Trading Days
                </span>
            </div>
            <div style='text-align:right;'>
                <div style='font-size:2rem; font-weight:700; color:{TN_CYAN}; font-family:"JetBrains Mono",monospace;'>${current_price:.2f}</div>
                <div style='font-size:1rem; font-weight:600; color:{price_change_color}; background:{badge_bg};
                             padding:4px 12px; border-radius:6px; display:inline-block; margin-top:6px;
                             font-family:"JetBrains Mono",monospace;'>
                    {price_change_arrow} {abs(price_change):.2f}%
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

