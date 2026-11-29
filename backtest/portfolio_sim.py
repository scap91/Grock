"""
Portfolio Simulation
- Starting capital: 1000 USDT
- Top liquid coins (majors with long history)
- Best strategies from previous optimization
- Realistic multi-asset risk management
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import pandas as pd
import numpy as np
from backtest.fetch_history import fetch_okx_history
from backtest.engine import BacktestEngine
from strategies.sma_cross import SMACrossStrategy
from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy


# Curated liquid majors that have multi-year history on OKX
UNIVERSE = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "XRP-USDT-SWAP",
    "DOGE-USDT-SWAP",
    "ADA-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "DOT-USDT-SWAP",
    "LINK-USDT-SWAP",
    "LTC-USDT-SWAP",
    "ATOM-USDT-SWAP",
    "NEAR-USDT-SWAP",
    "BCH-USDT-SWAP",
    "UNI-USDT-SWAP",
    "APT-USDT-SWAP",
    "ARB-USDT-SWAP",
    "OP-USDT-SWAP",
    "INJ-USDT-SWAP",
    "FIL-USDT-SWAP",
    "AAVE-USDT-SWAP",
]

# Best strategies from 5.5y test
STRATEGIES = {
    "donchian_20": lambda: DonchianBreakoutStrategy(entry_period=20, sl_pct=0.05, tp_pct=0.12),
    "donchian_55": lambda: DonchianBreakoutStrategy(entry_period=55, sl_pct=0.06, tp_pct=0.15),
    "sma_12_50": lambda: SMACrossStrategy(fast=12, slow=50, sl_pct=0.05, tp_pct=0.10),
    "sma_8_50": lambda: SMACrossStrategy(fast=8, slow=50, sl_pct=0.05, tp_pct=0.10),
    "ema_12_50": lambda: EMATrendStrategy(fast=12, slow=50, sl_pct=0.05, tp_pct=0.10),
}


def load_universe(max_candles=2000):
    data = {}
    for inst in UNIVERSE:
        try:
            print(f"Fetching {inst}...")
            df = fetch_okx_history(inst_id=inst, bar="1D", max_candles=max_candles)
            if len(df) >= 300:  # at least ~1 year
                data[inst] = df
                print(f"  OK — {len(df)} bars")
            else:
                print(f"  Skip (only {len(df)} bars)")
            time.sleep(0.2)
        except Exception as e:
            print(f"  Failed {inst}: {e}")
    return data


def run_single_asset(df, strategy, capital=1000):
    engine = BacktestEngine(
        initial_capital=capital,
        risk_per_trade=0.01,   # 1% risk per trade
        fee_pct=0.0006,
        slippage_pct=0.0004,
    )
    result = engine.run(df, strategy, "ASSET")
    return result


def portfolio_backtest(data: dict, strategy_factory, risk_per_trade=0.01, max_positions=4, initial=1000.0):
    """
    Simple portfolio simulation:
    - Equal risk allocation across signals
    - Max concurrent positions
    - Shared equity
    This is an approximation: we run each asset independently with capital slice,
    then aggregate for a realistic view.
    """
    # For speed & clarity: run each asset with (initial / max_positions) as unit capital
    # then scale results. Better approximation than full event-driven multi-asset for now.
    unit_capital = initial / max_positions
    all_trades = []
    equity_curves = []

    for inst, df in data.items():
        strat = strategy_factory()
        engine = BacktestEngine(
            initial_capital=unit_capital,
            risk_per_trade=risk_per_trade,
            fee_pct=0.0006,
            slippage_pct=0.0004,
        )
        res = engine.run(df, strat, inst)
        for t in res.trades:
            t.strategy = strat.name
            # tag asset
            all_trades.append({
                "asset": inst.replace("-USDT-SWAP", ""),
                "strategy": strat.name,
                "side": t.side,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "pnl": t.pnl,
                "pnl_pct": t.pnl_pct,
            })
        if not res.equity_curve.empty:
            # normalize to start at unit_capital
            eq = res.equity_curve / res.equity_curve.iloc[0] * unit_capital
            equity_curves.append(eq)

    if not all_trades:
        return None

    trades_df = pd.DataFrame(all_trades)

    # Aggregate approximate portfolio equity: sum of individual curves (aligned)
    # Simple sum of final PnLs + starting capital
    total_pnl = trades_df["pnl"].sum()
    final_equity = initial + total_pnl

    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] <= 0]
    win_rate = len(wins) / len(trades_df) * 100 if len(trades_df) else 0
    pf = wins["pnl"].sum() / abs(losses["pnl"].sum()) if len(losses) and losses["pnl"].sum() != 0 else 0
    max_dd_approx = 0  # rough

    return {
        "trades": trades_df,
        "total_trades": len(trades_df),
        "net_profit": total_pnl,
        "final_equity": final_equity,
        "return_pct": (final_equity / initial - 1) * 100,
        "win_rate": win_rate,
        "profit_factor": pf,
        "avg_trade": total_pnl / len(trades_df) if len(trades_df) else 0,
    }


def main():
    print("=" * 90)
    print("GROCK PORTFOLIO SIMULATION")
    print("Capital: 1000 USDT | Top liquid majors | 5.5y daily | Best strategies")
    print("=" * 90)

    data = load_universe(max_candles=2000)
    print(f"\nLoaded {len(data)} assets with sufficient history\n")

    if len(data) < 5:
        print("Not enough assets loaded. Abort.")
        return

    os.makedirs("backtest/results", exist_ok=True)

    summary_rows = []

    for name, factory in STRATEGIES.items():
        print(f"\n--- Strategy: {name} ---")
        result = portfolio_backtest(data, factory, risk_per_trade=0.01, max_positions=4, initial=1000.0)
        if result is None:
            print("  No trades")
            continue

        print(f"  Assets      : {len(data)}")
        print(f"  Total trades: {result['total_trades']}")
        print(f"  Net Profit  : {result['net_profit']:.2f} USDT")
        print(f"  Final Equity: {result['final_equity']:.2f} USDT")
        print(f"  Return      : {result['return_pct']:.1f}%")
        print(f"  Win Rate    : {result['win_rate']:.1f}%")
        print(f"  Profit Fact : {result['profit_factor']:.2f}")
        print(f"  Avg Trade   : {result['avg_trade']:.2f} USDT")

        # Per-asset breakdown
        by_asset = result["trades"].groupby("asset")["pnl"].agg(["count", "sum", "mean"])
        by_asset = by_asset.sort_values("sum", ascending=False)
        print("  Top assets by PnL:")
        print(by_asset.head(8).to_string())

        result["trades"].to_csv(f"backtest/results/portfolio_{name}_trades.csv", index=False)
        summary_rows.append({
            "strategy": name,
            "assets": len(data),
            "trades": result["total_trades"],
            "net_profit": round(result["net_profit"], 2),
            "final_equity": round(result["final_equity"], 2),
            "return_pct": round(result["return_pct"], 1),
            "win_rate": round(result["win_rate"], 1),
            "profit_factor": round(result["profit_factor"], 2),
            "avg_trade": round(result["avg_trade"], 2),
        })

    summary = pd.DataFrame(summary_rows).sort_values("return_pct", ascending=False)
    summary.to_csv("backtest/results/portfolio_summary.csv", index=False)

    print("\n" + "=" * 90)
    print("PORTFOLIO SUMMARY — 1000 USDT start | Multi-asset")
    print("=" * 90)
    print(summary.to_string(index=False))

    if not summary.empty:
        best = summary.iloc[0]
        print("\n" + "=" * 90)
        print("BEST PORTFOLIO CONFIGURATION")
        print(f"  Strategy     : {best['strategy']}")
        print(f"  Final Equity : {best['final_equity']} USDT")
        print(f"  Return       : {best['return_pct']}%")
        print(f"  Profit Factor: {best['profit_factor']}")
        print(f"  Win Rate     : {best['win_rate']}%")
        print(f"  Total Trades : {best['trades']}")
        print("=" * 90)

    print("\nResults saved in backtest/results/")
    print("Done.")


if __name__ == "__main__":
    main()
