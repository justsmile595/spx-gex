import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="SPX GEX Pro", layout="wide", initial_sidebar_state="collapsed")

# فرض التصميم الداكن وتنسيق الواجهة مثل الصورة
st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0f1523; border-right: 1px solid #1e293b; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 12px; }
    .kpi-card { background: #111827; border: 1px solid #1e293b; border-radius: 10px; padding: 12px 14px; }
    .kpi-label { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 4px; }
    .kpi-val { font-size: 20px; font-weight: 700; font-family: monospace; }
    .green { color: #22c55e; }
    .red { color: #ef4444; }
    .amber { color: #f59e0b; }
    .cyan { color: #38bdf8; }
    .sub-strip { display: flex; flex-wrap: wrap; gap: 14px; background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 12px; font-family: monospace; }
    .sub-item span { color: #64748b; margin-right: 4px; }
    .gex-table { width: 100%; border-collapse: collapse; font-family: monospace; font-size: 13px; background: #0f1523; border-radius: 8px; overflow: hidden; }
    .gex-table th { background: #111827; color: #94a3b8; padding: 9px 10px; text-align: right; font-size: 11px; border-bottom: 1px solid #1e293b; }
    .gex-table th:first-child { text-align: left; }
    .gex-table td { padding: 7px 10px; text-align: right; border-bottom: 1px solid #161f33; }
    .gex-table td:first-child { text-align: left; font-weight: 700; color: #cbd5e1; }
    .spot-row { border-top: 2px solid #38bdf8 !important; border-bottom: 2px solid #38bdf8 !important; background-color: rgba(56, 189, 248, 0.14) !important; }
    .spot-row td:first-child { color: #38bdf8 !important; }
    .badge-pos { display: inline-block; padding: 2px 8px; border-radius: 99px; background: rgba(34,197,94,0.15); color: #22c55e; font-size: 12px; font-weight: 700; }
    .badge-neg { display: inline-block; padding: 2px 8px; border-radius: 99px; background: rgba(239,68,68,0.15); color: #ef4444; font-size: 12px; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background: #111827; padding: 6px; border-radius: 8px; border: 1px solid #1e293b; }
    .stTabs [data-baseweb="tab"] { color: #94a3b8; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #38bdf8 !important; background: #1e293b; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# دوال الحسابات (Black-Scholes)
def calc_greeks(
