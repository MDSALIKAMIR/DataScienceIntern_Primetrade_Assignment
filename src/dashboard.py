"""
dashboard.py
------------
Lightweight Streamlit dashboard to explore trader performance vs market
sentiment interactively.

Run with:
    streamlit run src/dashboard.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import plotly.express as px

import preprocessing as prep
import metrics as met

st.set_page_config(page_title="Trader Performance vs Market Sentiment", layout="wide")


@st.cache_data
def load_data():
    fg_raw, trades_raw = prep.load_raw_data()
    fg_clean = prep.clean_fear_greed(fg_raw)
    trades_clean = prep.clean_trades(trades_raw)
    merged = prep.merge_datasets(trades_clean, fg_clean)
    daily_account = met.build_daily_account_metrics(merged)
    daily_market = met.build_daily_market_metrics(daily_account, merged)
    account_summary = met.build_account_summary(daily_account)
    return merged, daily_account, daily_market, account_summary


st.title("📊 Trader Performance vs Market Sentiment")
st.caption("Hyperliquid trading data vs the Bitcoin Fear/Greed Index — Primetrade.ai Data Science Assignment")

with st.spinner("Loading and processing data..."):
    merged, daily_account, daily_market, account_summary = load_data()

# ---- Sidebar filters ----
st.sidebar.header("Filters")
regimes = st.sidebar.multiselect(
    "Sentiment regime",
    options=["Fear", "Neutral", "Greed"],
    default=["Fear", "Neutral", "Greed"],
)
date_min, date_max = daily_market["date"].min(), daily_market["date"].max()
date_range = st.sidebar.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

filtered = daily_market[daily_market["sentiment_regime"].isin(regimes)]
if len(date_range) == 2:
    filtered = filtered[(filtered["date"] >= date_range[0]) & (filtered["date"] <= date_range[1])]

# ---- KPI row ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Net PnL", f"${filtered['net_pnl'].sum():,.0f}")
col2.metric("Avg Daily Win Rate", f"{filtered['win_rate'].mean() * 100:.1f}%")
col3.metric("Avg Trades / Trader / Day", f"{filtered['trades_per_trader'].mean():.1f}")
col4.metric("Active Trading Days", f"{filtered['date'].nunique()}")

st.divider()

# ---- Charts ----
tab1, tab2, tab3, tab4 = st.tabs(["Sentiment & PnL", "Behavior", "Trader Segments", "Raw Tables"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(filtered.sort_values("date"), x="date", y="sentiment_value",
                       title="Sentiment Index Over Time")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered, x="sentiment_regime", y="net_pnl",
                      color="sentiment_regime", title="Daily Net PnL by Sentiment Regime",
                      category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]})
        st.plotly_chart(fig, use_container_width=True)

    fig = px.line(filtered.sort_values("date"), x="date", y="cum_net_pnl",
                   title="Cumulative Net PnL Over Time")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(filtered, x="sentiment_regime", y="trades_per_trader", color="sentiment_regime",
                      title="Trades per Trader by Sentiment",
                      category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]})
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(filtered, x="sentiment_regime", y="avg_trade_size_usd", color="sentiment_regime",
                      title="Avg Trade Size by Sentiment", log_y=True,
                      category_orders={"sentiment_regime": ["Fear", "Neutral", "Greed"]})
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(account_summary, x="trades_per_active_day", y="overall_win_rate",
                          size="total_volume_usd", color="total_net_pnl", log_x=True,
                          color_continuous_scale="RdYlGn",
                          title="Trader Archetypes: Frequency vs Win Rate")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        seg = account_summary.groupby("frequency_segment")["total_net_pnl"].mean().reset_index()
        fig = px.bar(seg, x="frequency_segment", y="total_net_pnl", title="Avg Lifetime PnL by Frequency Segment")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Account Summary Table")
    st.dataframe(account_summary, use_container_width=True)

with tab4:
    st.subheader("Daily Market Metrics")
    st.dataframe(filtered, use_container_width=True)
    st.download_button("Download filtered data as CSV", filtered.to_csv(index=False), "daily_market_filtered.csv")

st.divider()
st.caption("Built with Streamlit · Data: Hyperliquid historical trades + Bitcoin Fear/Greed Index")
