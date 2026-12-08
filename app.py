import streamlit as st
import requests
import pandas as pd
import numpy as np
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="SPX GEX Live", layout="wide")
st.title("⚡ منصة تحليل GEX والسيولة (فوري - Polygon)")

API_KEY = "KdaPiFkG1l6_jmNZCT0VviYopzdaDfij"

with st.sidebar:
    st.header("إعدادات التحليل")
    ticker_symbol = st.selectbox("المؤشر / السهم", ["I:SPX", "SPY", "QQQ"])
    exp_date = st.text_input("تاريخ الانتهاء (YYYY-MM-DD)", placeholder="مثال: 2026-12-08")
    strike_range = st.slider("نطاق السترايكات (± نقطة)", 50, 200, 100, step=25)
    refresh_sec = st.selectbox("تحديث تلقائي كل (ثانية)", [0, 30, 60, 120], index=2)

if refresh_sec > 0:
    st_autorefresh(interval=refresh_sec * 1000, key="gex_refresh")

# دالة جلب السعر الحالي مع بديل احتياطي
def get_spot_price(symbol, key):
    if symbol.startswith("I:"):
        url = f"https://api.polygon.io/v3/snapshot/indices?ticker.any_of={symbol}&apiKey={key}"
        res = requests.get(url).json()
        if "results" in res and len(res["results"]) > 0 and "value" in res["results"][0]:
            return res["results"][0]["value"]
    else:
        url = f"https://api.polygon.io/v2/last/trade/{symbol}?apiKey={key}"
        res = requests.get(url).json()
        if "results" in res and "p" in res["results"]:
            return res["results"]["p"]

    # بديل احتياطي (آخر إغلاق) في حال الباقة ما تدعم الفوري للمؤشر
    fallback_url = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/prev?apiKey={key}"
    res_fb = requests.get(fallback_url).json()
    if "results" in res_fb and len(res_fb["results"]) > 0:
        return res_fb["results"][0]["c"]
    
    raise ValueError(f"رد Polygon للسعر: {res.get('message', res)}")

# دالة جلب سلسلة عقود الأوبشن
def fetch_polygon_options(symbol, key, expiration=None):
    opt_symbol = symbol.replace("I:", "")
    url = f"https://api.polygon.io/v3/snapshot/options/{opt_symbol}?limit=250&apiKey={key}"
    if expiration:
        url += f"&expiration_date={expiration}"
    
    all_results = []
    while url:
        res = requests.get(url).json()
        if "results" in res:
            all_results.extend(res["results"])
        else:
            raise ValueError(f"رد Polygon للعقود: {res.get('message', res)}")
        next_url = res.get("next_url")
        url = f"{next_url}&apiKey={key}" if next_url else None
        if len(all_results) >= 1000:
            break
    return all_results

try:
    spot_price = get_spot_price(ticker_symbol, API_KEY)
    raw_data = fetch_polygon_options(ticker_symbol, API_KEY, exp_date if exp_date else None)

    if not raw_data:
        st.error("لم يتم العثور على عقود لهذا التاريخ.")
        st.stop()

    rows = []
    for item in raw_data:
        details = item.get("details", {})
        greeks = item.get("greeks", {})
        day = item.get("day", {})
        
        strike = details.get("strike_price", 0)
        ctype = details.get("contract_type", "")
        gamma = greeks.get("gamma", 0) or 0
        oi = item.get("open_interest", 0) or 0
        vol = day.get("volume", 0) or 0
        last_price = day.get("close", 0) or item.get("last_quote", {}).get("midpoint", 0) or 0

        gex = gamma * oi * 100 * (spot_price ** 2) * 0.01
        if ctype == "put":
            gex = -gex
        liq = vol * last_price * 100

        rows.append({"strike": strike, "type": ctype, "gex": gex, "liq": liq})

    df_raw = pd.DataFrame(rows)
    calls = df_raw[df_raw['type'] == 'call'].groupby('strike')[['gex', 'liq']].sum().rename(columns={'gex': 'call_gex', 'liq': 'call_liq'})
    puts = df_raw[df_raw['type'] == 'put'].groupby('strike')[['gex', 'liq']].sum().rename(columns={'gex': 'put_gex', 'liq': 'put_liq'})
    
    df = pd.merge(calls, puts, on='strike', how='outer').fillna(0).reset_index()
    df['net_gex'] = df['call_gex'] + df['put_gex']
    df['total_liq'] = df['call_liq'] + df['put_liq']

    df_near = df[(df['strike'] >= spot_price - strike_range) & (df['strike'] <= spot_price + strike_range)].sort_values('strike', ascending=False)

    call_wall = df_near.loc[df_near['call_gex'].idxmax(), 'strike']
    put_wall = df_near.loc[df_near['put_gex'].idxmin(), 'strike']
    magnet = df_near.loc[df_near['net_gex'].idxmax(), 'strike']
    top_liq = df_near.loc[df_near['total_liq'].idxmax(), 'strike']
    total_gex = df['net_gex'].sum()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("السعر", f"{spot_price:,.2f}")
    c2.metric("حالة السوق", "Positive 🟢" if total_gex > 0 else "Negative 🔴")
    c3.metric("Call Wall 🧱", f"{call_wall:,.0f}")
    c4.metric("Put Wall 🛡️", f"{put_wall:,.0f}")
    c5.metric("Magnet 🧲", f"{magnet:,.0f}")
    c6.metric("أعلى سيولة 🎯", f"{top_liq:,.0f}")

    st.divider()

    display_df = df_near[['strike', 'net_gex', 'call_gex', 'put_gex', 'total_liq']].copy()
    for col in ['net_gex', 'call_gex', 'put_gex', 'total_liq']:
        display_df[col] = display_df[col] / 1e6

    display_df.columns = ['Strike', 'Net GEX ($M)', 'Calls GEX ($M)', 'Puts GEX ($M)', 'السيولة اللحظية ($M)']

    styled_df = (
        display_df.style
        .background_gradient(subset=['Net GEX ($M)'], cmap='RdYlGn')
        .background_gradient(subset=['السيولة اللحظية ($M)'], cmap='Blues')
        .format({
            'Strike': '{:,.0f}',
            'Net GEX ($M)': '${:,.2f}M',
            'Calls GEX ($M)': '${:,.2f}M',
            'Puts GEX ($M)': '${:,.2f}M',
            'السيولة اللحظية ($M)': '${:,.2f}M'
        })
    )
    st.dataframe(styled_df, use_container_width=True, height=650, hide_index=True)

except Exception as e:
    st.error(f"تفاصيل الخطأ: {e}")
