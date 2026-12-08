import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime, timezone, timedelta
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="SPX GEX Pro", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0f1523; border-right: 1px solid #1e293b; }
    .block-container { padding-top: 1rem; padding-bottom: 2rem; }
    .status-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 14px; margin-bottom: 12px; font-size: 12px; font-family: monospace; }
    .badge-delay { padding: 2px 8px; border-radius: 99px; background: rgba(245,158,11,0.15); color: #f59e0b; font-weight: 700; }
    .badge-0dte { padding: 2px 8px; border-radius: 99px; background: rgba(239,68,68,0.18); color: #f87171; font-weight: 700; }
    .badge-dte { padding: 2px 8px; border-radius: 99px; background: rgba(56,189,248,0.15); color: #38bdf8; font-weight: 700; }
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

def calc_greeks_vec(S, K, T, r, sigma):
    valid = (T > 0) & (sigma > 0.001) & (~np.isnan(sigma))
    gamma = np.zeros_like(K, dtype=float)
    vanna = np.zeros_like(K, dtype=float)
    if np.any(valid):
        sqrt_T = np.sqrt(T)
        sig = sigma[valid]
        k_val = K[valid]
        d1 = (np.log(S / k_val) + (r + 0.5 * sig ** 2) * T) / (sig * sqrt_T)
        d2 = d1 - sig * sqrt_T
        pdf_d1 = norm.pdf(d1)
        gamma[valid] = pdf_d1 / (S * sig * sqrt_T)
        vanna[valid] = -pdf_d1 * (d2 / sig)
    return gamma, vanna

def calc_exact_gamma_flip(spot, calls_df, puts_df, T, r):
    c_k = calls_df['strike'].values
    c_oi = calls_df['openInterest'].values
    c_iv = calls_df['impliedVolatility'].values

    p_k = puts_df['strike'].values
    p_oi = puts_df['openInterest'].values
    p_iv = puts_df['impliedVolatility'].values

    grid = np.linspace(spot * 0.94, spot * 1.06, 61)
    net_gex_curve = []
    for s_test in grid:
        cg, _ = calc_greeks_vec(s_test, c_k, T, r, c_iv)
        pg, _ = calc_greeks_vec(s_test, p_k, T, r, p_iv)
        total = np.sum(cg * c_oi * 100 * (s_test ** 2) * 0.01) - np.sum(pg * p_oi * 100 * (s_test ** 2) * 0.01)
        net_gex_curve.append(total)

    net_gex_curve = np.array(net_gex_curve)
    crossings = np.where(np.diff(np.sign(net_gex_curve)) != 0)[0]
    if len(crossings) > 0:
        idx = min(crossings, key=lambda i: abs(grid[i] - spot))
        x1, x2 = grid[idx], grid[idx + 1]
        y1, y2 = net_gex_curve[idx], net_gex_curve[idx + 1]
        if (y2 - y1) != 0:
            return x1 - y1 * (x2 - x1) / (y2 - y1)
        return x1
    return None

def fmt_val(v):
    if abs(v) >= 1e9:
        return f"{v/1e9:,.2f}B"
    elif abs(v) >= 1e6:
        return f"{v/1e6:,.1f}M"
    elif abs(v) >= 1e3:
        return f"{v/1e3:,.1f}K"
    return f"{v:,.0f}"

with st.sidebar:
    st.markdown("### ⚙️ الإعدادات")
    ticker_symbol = st.selectbox("المؤشر / السهم", ["^SPX", "SPY", "QQQ"])
    num_strikes = st.select_slider("عدد السترايكات المعروضة", options=[10, 20, 30, 50, 100], value=20)
    refresh_sec = st.selectbox("تحديث تلقائي (ثانية)", [0, 60, 120, 300], index=1)
    if st.button("🔄 تحديث الآن"):
        st.cache_data.clear()

if refresh_sec > 0:
    st_autorefresh(interval=refresh_sec * 1000, key="gex_pro_refresh")

@st.cache_data(ttl=60)
def get_ticker_info(symbol):
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="5d")
    spot = float(hist['Close'].iloc[-1])
    exps = ticker.options[:8]
    return spot, exps

@st.cache_data(ttl=60)
def build_chain(symbol, exp, spot):
    ticker = yf.Ticker(symbol)
    opt = ticker.option_chain(exp)
    calls = opt.calls.fillna(0).copy()
    puts = opt.puts.fillna(0).copy()

    exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
    today_us = (datetime.now(timezone.utc) - timedelta(hours=5)).date()
    dte = max((exp_date - today_us).days, 0)
    T = max(dte / 365.0, 1 / (365.0 * 6.5))
    r = 0.045

    c_gamma, c_vanna = calc_greeks_vec(spot, calls['strike'].values, T, r, calls['impliedVolatility'].values)
    p_gamma, p_vanna = calc_greeks_vec(spot, puts['strike'].values, T, r, puts['impliedVolatility'].values)

    calls['call_gex'] = c_gamma * calls['openInterest'] * 100 * (spot ** 2) * 0.01
    puts['put_gex'] = -1 * p_gamma * puts['openInterest'] * 100 * (spot ** 2) * 0.01

    calls['call_vanna'] = c_vanna * calls['openInterest'] * 100 * spot * 0.01
    puts['put_vanna'] = -1 * p_vanna * puts['openInterest'] * 100 * spot * 0.01

    calls['call_liq'] = calls['volume'] * calls['lastPrice'] * 100
    puts['put_liq'] = puts['volume'] * puts['lastPrice'] * 100

    df = pd.merge(
        calls[['strike', 'openInterest', 'call_gex', 'call_vanna', 'call_liq']].rename(columns={'openInterest': 'call_oi'}),
        puts[['strike', 'openInterest', 'put_gex', 'put_vanna', 'put_liq']].rename(columns={'openInterest': 'put_oi'}),
        on='strike', how='outer'
    ).fillna(0)

    df['net_gex'] = df['call_gex'] + df['put_gex']
    df['net_vanna'] = df['call_vanna'] + df['put_vanna']
    df['total_liq'] = df['call_liq'] + df['put_liq']

    strikes = df['strike'].values
    c_oi = df['call_oi'].values
    p_oi = df['put_oi'].values
    pains = [np.sum(np.maximum(0, k - strikes) * c_oi) + np.sum(np.maximum(0, strikes - k) * p_oi) for k in strikes]
    max_pain = strikes[int(np.argmin(pains))] if len(strikes) > 0 else spot

    gamma_flip = calc_exact_gamma_flip(spot, calls, puts, T, r)
    return df, max_pain, gamma_flip, dte

def render_heatmap_html(df_sub, spot, net_col, call_col, put_col):
    max_abs = max(df_sub[net_col].abs().max(), 1)
    closest_strike = df_sub.iloc[(df_sub['strike'] - spot).abs().argsort()[:1]]['strike'].values[0]

    rows_html = []
    for _, r in df_sub.iterrows():
        strike = r['strike']
        net = r[net_col]
        c_val = r[call_col]
        p_val = r[put_col]
        liq = r['total_liq']

        intensity = min(abs(net) / max_abs, 1.0) * 0.42
        bg = f"rgba(34, 197, 94, {intensity:.2f})" if net >= 0 else f"rgba(239, 68, 68, {intensity:.2f})"
        net_cls = "green" if net >= 0 else "red"
        is_spot = (strike == closest_strike)
        row_cls = "spot-row" if is_spot else ""
        prefix = "▶ " if is_spot else ""

        rows_html.append(
            f"<tr class='{row_cls}' style='background-color:{bg};'>"
            f"<td>{prefix}{strike:,.0f}</td>"
            f"<td class='{net_cls}' style='font-weight:700;'>{fmt_val(net)}</td>"
            f"<td class='green'>{fmt_val(c_val)}</td>"
            f"<td class='red'>{fmt_val(p_val)}</td>"
            f"<td class='cyan'>{fmt_val(liq)}</td>"
            f"</tr>"
        )

    return (
        "<table class='gex-table'>"
        "<thead><tr><th>STRIKE</th><th>NET</th><th>CALLS</th><th>PUTS</th><th>LIQUIDITY ($)</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )

try:
    spot_price, expirations = get_ticker_info(ticker_symbol)
    ksa_now = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%I:%M:%S %p")

    top_c1, top_c2, top_c3 = st.columns([1.2, 1.5, 1.3])
    with top_c1:
        st.markdown(f"<h3 style='margin:0; color:#f8fafc;'>⚡ {ticker_symbol.replace('^','')} GEX</h3>", unsafe_allow_html=True)
    with top_c2:
        selected_exp = st.selectbox("تاريخ الانتهاء", expirations, label_visibility="collapsed")
    with top_c3:
        st.markdown(f"<div style='text-align:right; font-family:monospace; color:#38bdf8; font-size:18px; font-weight:700; padding-top:4px;'>SPOT: {spot_price:,.2f}</div>", unsafe_allow_html=True)

    df, max_pain, gamma_flip, dte = build_chain(ticker_symbol, selected_exp, spot_price)
    dte_badge = "<span class='badge-0dte'>🔥 0DTE</span>" if dte == 0 else f"<span class='badge-dte'>{dte} DTE</span>"

    st.markdown(f"""
    <div class="status-bar">
        <div><span class="badge-delay">🟡 DELAYED (~15m)</span> &nbsp; {dte_badge}</div>
        <div style="color:#94a3b8;">KSA Update: <b style="color:#e2e8f0;">{ksa_now}</b></div>
    </div>
    """, unsafe_allow_html=True)

    df['dist'] = (df['strike'] - spot_price).abs()
    df_near = df.nsmallest(num_strikes, 'dist').sort_values('strike', ascending=False)

    call_wall = df_near.loc[df_near['call_gex'].idxmax(), 'strike']
    put_wall = df_near.loc[df_near['put_gex'].idxmin(), 'strike']
    magnet = df_near.loc[df_near['net_gex'].idxmax(), 'strike']
    top_liq = df_near.loc[df_near['total_liq'].idxmax(), 'strike']
    total_gex = df['net_gex'].sum()
    total_vanna = df['net_vanna'].sum()

    gex_color = "green" if total_gex >= 0 else "red"
    vanna_color = "green" if total_vanna >= 0 else "red"
    regime_badge = "<span class='badge-pos'>● POSITIVE</span>" if total_gex >= 0 else "<span class='badge-neg'>● NEGATIVE</span>"
    flip_text = f"{gamma_flip:,.1f}" if gamma_flip is not None else "N/A"

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">NET GEX</div>
            <div class="kpi-val {gex_color}">{fmt_val(total_gex)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">REGIME</div>
            <div style="margin-top:4px;">{regime_badge}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">CALL WALL</div>
            <div class="kpi-val green">↑ {call_wall:,.0f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">PUT WALL</div>
            <div class="kpi-val red">↓ {put_wall:,.0f}</div>
        </div>
    </div>
    <div class="sub-strip">
        <div class="sub-item"><span>ZERO GAMMA</span><b class="amber">{flip_text}</b></div>
        <div class="sub-item"><span>NET VANNA</span><b class="{vanna_color}">{fmt_val(total_vanna)}</b></div>
        <div class="sub-item"><span>MAX PAIN</span><b style="color:#e2e8f0;">{max_pain:,.0f}</b></div>
        <div class="sub-item"><span>MAGNET</span><b class="amber">{magnet:,.0f} ●</b></div>
        <div class="sub-item"><span>TOP LIQ</span><b class="cyan">{top_liq:,.0f}</b></div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🔥 GEX Heat", "⚡ Vanna Heat", "📊 Bar Chart"])

    with tab1:
        st.markdown(render_heatmap_html(df_near, spot_price, 'net_gex', 'call_gex', 'put_gex'), unsafe_allow_html=True)

    with tab2:
        st.markdown(render_heatmap_html(df_near, spot_price, 'net_vanna', 'call_vanna', 'put_vanna'), unsafe_allow_html=True)

    with tab3:
        chart_df = df_near[['strike', 'net_gex']].set_index('strike').sort_index()
        chart_df['net_gex'] = chart_df['net_gex'] / 1e6
        st.bar_chart(chart_df, color="#22c55e")

except Exception as e:
    st.error(f"حدث خطأ: {e}")
