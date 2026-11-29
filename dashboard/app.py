"""
Grock Interactive Dashboard
Modern dark theme • Risk metrics • Positions • Equity
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
import random
import os
from dotenv import load_dotenv

load_dotenv("config/.env")

st.set_page_config(
    page_title="Grock | Bitget Futures Bot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS - Dark modern style
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .metric-card {
        background: linear-gradient(145deg, #1a1f2e, #141824);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2a3142;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .positive { color: #00d4aa; }
    .negative { color: #ff4d6d; }
    h1, h2, h3 { color: #e0e6ed !important; }
    .stMetric label { color: #8b95a5 !important; }
</style>
""", unsafe_allow_html=True)


def generate_mock_equity(days=30):
    """Mock equity curve for demo (paper starting balance = 1000 USDT)"""
    dates = pd.date_range(end=datetime.now(), periods=days*24, freq="H")
    equity = float(os.getenv("PAPER_BALANCE", 1000))
    floor = equity * 0.8
    step = max(8.0, equity * 0.01)
    data = []
    for d in dates:
        equity += random.uniform(-step, step * 1.5)
        data.append({"timestamp": d, "equity": max(floor, equity)})
    return pd.DataFrame(data)


def main():
    st.title("⚡ Grock Dashboard")
    st.caption("Bitget Futures • Risk Manager • Self-Improving Bot")

    # Sidebar
    with st.sidebar:
        st.header("Control Panel")
        mode = st.selectbox("Mode", ["Paper", "Live"], index=0)
        symbol = st.selectbox("Symbol", ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"])
        st.divider()
        st.subheader("Risk Settings")
        risk_per_trade = st.slider("Max Risk / Trade %", 0.5, 3.0, 1.0, 0.1)
        max_daily_loss = st.slider("Max Daily Loss %", 1.0, 10.0, 3.0, 0.5)
        max_positions = st.number_input("Max Open Positions", 1, 10, 3)
        st.divider()
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()
        st.info("Paper mode active by default.\nNo real orders are sent.")

    # Top metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    equity = 10432.50
    daily_pnl = 187.30
    open_pos = 1
    win_rate = 58.3
    risk_status = "OK"

    with col1:
        st.metric("Equity", f"${equity:,.2f}", f"+{daily_pnl:.2f} today")
    with col2:
        st.metric("Daily PnL", f"${daily_pnl:,.2f}", f"+{daily_pnl/equity*100:.2f}%")
    with col3:
        st.metric("Open Positions", open_pos, "Max 3")
    with col4:
        st.metric("Win Rate", f"{win_rate}%", "Last 30 trades")
    with col5:
        st.metric("Risk Status", risk_status, "Circuit breaker OK")

    st.divider()

    # Main content
    left, right = st.columns([2, 1])

    with left:
        st.subheader("Equity Curve")
        eq_df = generate_mock_equity(14)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=eq_df["timestamp"],
            y=eq_df["equity"],
            mode="lines",
            fill="tozeroy",
            line=dict(color="#00d4aa", width=2),
            fillcolor="rgba(0, 212, 170, 0.1)",
            name="Equity"
        ))
        fig.update_layout(
            template="plotly_dark",
            height=350,
            margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#1f2937"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Risk Manager")
        st.markdown(f"""
        <div class="metric-card">
            <p><b>Max Risk / Trade</b><br><span style="font-size:1.4em">{risk_per_trade}%</span></p>
            <p><b>Max Daily Loss</b><br><span style="font-size:1.4em">{max_daily_loss}%</span></p>
            <p><b>Open Positions</b><br><span style="font-size:1.4em">{open_pos} / {max_positions}</span></p>
            <p><b>Status</b><br><span class="positive">● Active</span></p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Current Signal")
        st.success("**LONG** — SMA Cross\n\nEntry ~ $61,240\nSL: $60,320 | TP: $63,080")

    st.divider()

    # Positions & History
    tab1, tab2, tab3 = st.tabs(["Open Positions", "Trade History", "Strategy Status"])

    with tab1:
        positions = pd.DataFrame([
            {
                "Symbol": "BTC/USDT:USDT",
                "Side": "LONG",
                "Size": 0.12,
                "Entry": 61240,
                "Mark": 61480,
                "PnL": "+28.80",
                "PnL %": "+0.39%",
                "SL": 60320,
                "TP": 63080,
                "Strategy": "sma_cross",
            }
        ])
        st.dataframe(positions, use_container_width=True, hide_index=True)

    with tab2:
        history = pd.DataFrame([
            {"Time": "2026-11-28 12:15", "Symbol": "BTC", "Side": "LONG", "PnL": "+142.50", "Strategy": "rsi_mean_reversion"},
            {"Time": "2026-11-28 09:40", "Symbol": "ETH", "Side": "SHORT", "PnL": "-38.20", "Strategy": "sma_cross"},
            {"Time": "2026-11-27 22:10", "Symbol": "BTC", "Side": "LONG", "PnL": "+89.10", "Strategy": "sma_cross"},
            {"Time": "2026-11-27 16:55", "Symbol": "SOL", "Side": "LONG", "PnL": "+54.30", "Strategy": "rsi_mean_reversion"},
        ])
        st.dataframe(history, use_container_width=True, hide_index=True)

    with tab3:
        st.write("**Active Strategies**")
        st.code("""
SMA Cross        → Fast 9 / Slow 21    | Status: Watching
RSI Mean Revert  → 14 period (30/70)   | Status: Watching
        """)
        st.info("More strategies can be added easily in the `strategies/` folder.")

    st.divider()
    st.caption(f"Grock v0.1 • Last update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • Mode: {mode}")


if __name__ == "__main__":
    main()
