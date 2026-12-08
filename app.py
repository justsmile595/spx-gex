import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="SPX GEX Pro", layout="wide")
st.title("📊 منصة تحليل GEX والسيولة (نسخة مجانية)")

# دالة حساب Gamma
def calc_gamma(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0 or pd.isna(sigma):
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))

# الشريط الجانبي
with st.sidebar:
    st.header("إعدادات التحليل")
    ticker_symbol = st.selectbox("المؤشر / السهم", ["^SPX", "SPY", "QQQ"])
    strike_range = st.slider("نطاق السترايكات (± نقطة)", 50, 200, 100, step=25)
    refresh_sec = st.selectbox("تحديث تلقائي كل (ثانية)", [0, 60, 120, 300], index=1)
    if st.button("🔄 تحديث البيانات الآن"):
        st.cache_data.clear()

if refresh_sec > 0:
    st_autorefresh(interval=refresh_sec * 1000, key="gex_free_refresh")

@st.cache_data(ttl=60)
def get_ticker_info(symbol):
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="5d")
    spot = hist['Close'].iloc[-1]
    exps = ticker.options[:6]
    return spot, exps

try:
    spot_price, expirations = get_ticker_info(ticker_symbol)
    selected_exp = st.sidebar.selectbox("تاريخ الانتهاء (Expiration)", expirations)

    @st.cache_data(ttl=60)
    def calculate_gex(symbol, exp, spot):
        ticker = yf.Ticker(symbol)
        opt = ticker.option_chain(exp)
        calls = opt.calls.fillna(0)
        puts = opt.puts.fillna(0)

        exp_date = datetime.strptime(exp, "%Y-%m-%d")
        T = max((exp_date - datetime.now()).days / 365.0, 1/365.0)
        r = 0.045

        calls['gamma'] = calls.apply(lambda row: calc_gamma(spot, row['strike'], T, r, row['impliedVolatility']), axis=1)
        puts['gamma'] = puts.apply(lambda row: calc_gamma(spot, row['strike'], T, r, row['impliedVolatility']), axis=1)

        calls['call_gex'] = calls['gamma'] * calls['openInterest'] * 100 * (spot ** 2) * 0.01
        puts['put_gex'] = -1 * puts['gamma'] * puts['openInterest'] * 100 * (spot ** 2) * 0.01

        calls['call_liq'] = calls['volume'] * calls['lastPrice'] * 100
        puts['put_liq'] = puts['volume'] * puts['lastPrice'] * 100

        df = pd.merge(
            calls[['strike', 'call_gex', 'call_liq']],
            puts[['strike', 'put_gex', 'put_liq']],
            on='strike', how='outer'
        ).fillna(0)

        df['net_gex'] = df['call_gex'] + df['put_gex']
        df['total_liq'] = df['call_liq'] + df['put_liq']
        return df

    df = calculate_gex(ticker_symbol, selected_exp, spot_price)
    df_near = df[(df['strike'] >= spot_price - strike_range) & (df['strike'] <= spot_price + strike_range)].sort_values('strike', ascending=False)

    if df_near.empty:
        st.warning("لا توجد سترايكات في هذا النطاق. جرب توسيع نطاق السترايكات من القائمة الجانبية.")
        st.stop()

    call_wall = df_near.loc[df_near['call_gex'].idxmax(), 'strike']
    put_wall = df_near.loc[df_near['put_gex'].idxmin(), 'strike']
    magnet = df_near.loc[df_near['net_gex'].idxmax(), 'strike']
    top_liq = df_near.loc[df_near['total_liq'].idxmax(), 'strike']
    total_gex = df['net_gex'].sum()

    # الملخص العلوي
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("السعر", f"{spot_price:,.2f}")
    c2.metric("حالة السوق", "Positive 🟢" if total_gex > 0 else "Negative 🔴")
    c3.metric("Call Wall 🧱", f"{call_wall:,.0f}")
    c4.metric("Put Wall 🛡️", f"{put_wall:,.0f}")
    c5.metric("Magnet 🧲", f"{magnet:,.0f}")
    c6.metric("أعلى سيولة 🎯", f"{top_liq:,.0f}")

    st.divider()

    # الجدول الملون بالملايين
    display_df = df_near[['strike', 'net_gex', 'call_gex', 'put_gex', 'total_liq']].copy()
    for col in ['net_gex', 'call_gex', 'put_gex', 'total_liq']:
        display_df[col] = display_df[col] / 1e6

    display_df.columns = ['Strike', 'Net GEX ($M)', 'Calls GEX ($M)', 'Puts GEX ($M)', 'السيولة ($M)']

    styled_df = (
        display_df.style
        .background_gradient(subset=['Net GEX ($M)'], cmap='RdYlGn')
        .background_gradient(subset=['السيولة ($M)'], cmap='Blues')
        .format({
            'Strike': '{:,.0f}',
            'Net GEX ($M)': '${:,.2f}M',
            'Calls GEX ($M)': '${:,.2f}M',
            'Puts GEX ($M)': '${:,.2f}M',
            'السيولة ($M)': '${:,.2f}M'
        })
    )
    st.dataframe(styled_df, use_container_width=True, height=650, hide_index=True)

except Exception as e:
    st.error(f"حدث خطأ: {e}")
