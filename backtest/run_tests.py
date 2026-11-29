"""
Fast but meaningful strategy test suite using Bitget data.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from itertools import product
from backtest.fetch_binance import fetch_binance_ohlcv
from backtest.engine import BacktestEngine
from strategies.sma_cross import SMACrossStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.bollinger_breakout import BollingerBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.macd_momentum import MACDMomentumStrategy
from strategies.donchian_breakout import DonchianBreakoutStrategy


def run_single(strategy, df, engine):
    result = engine.run(df, strategy, "BTC")
    m = result.metrics
    m["strategy"] = strategy.name
    return m


def main():
    print("=" * 80)
    print("GROCK STRATEGY TEST SUITE (Bitget BTCUSDT-M 15m)")
    print("=" * 80)

    df = fetch_binance_ohlcv("BTCUSDT", "15m", 800)
    print(f"Bars loaded: {len(df)}\n")

    engine = BacktestEngine(initial_capital=10000, risk_per_trade=0.01, fee_pct=0.0004, slippage_pct=0.0002)
    results = []

    # Reduced but still useful grids
    print("1/6 SMA Cross...")
    for fast, slow, sl, tp in product([8, 9, 12], [21, 26, 34], [0.012, 0.015], [0.025, 0.03]):
        if fast >= slow: continue
        m = run_single(SMACrossStrategy(fast, slow, sl, tp), df, engine)
        m.update({"params": f"fast={fast},slow={slow},sl={sl},tp={tp}", "family": "trend"})
        results.append(m)

    print("2/6 RSI...")
    for period, os_, ob, sl, tp in product([10, 14], [25, 30], [70, 75], [0.012, 0.015], [0.025, 0.03]):
        m = run_single(RSIMeanReversionStrategy(period, os_, ob, sl, tp), df, engine)
        m.update({"params": f"period={period},os={os_},ob={ob},sl={sl},tp={tp}", "family": "mean_reversion"})
        results.append(m)

    print("3/6 Bollinger...")
    for period, std, sl, tp in product([20], [1.8, 2.0, 2.2], [0.012, 0.015], [0.025, 0.03]):
        m = run_single(BollingerBreakoutStrategy(period, std, sl, tp), df, engine)
        m.update({"params": f"period={period},std={std},sl={sl},tp={tp}", "family": "breakout"})
        results.append(m)

    print("4/6 EMA Trend...")
    for fast, slow, sl, tp in product([12], [26], [0.012, 0.015, 0.02], [0.03, 0.04]):
        m = run_single(EMATrendStrategy(fast, slow, sl, tp), df, engine)
        m.update({"params": f"fast={fast},slow={slow},sl={sl},tp={tp}", "family": "trend"})
        results.append(m)

    print("5/6 MACD...")
    for fast, slow, sig, sl, tp in product([12], [26], [9], [0.012, 0.015], [0.025, 0.03]):
        m = run_single(MACDMomentumStrategy(fast, slow, sig, sl, tp), df, engine)
        m.update({"params": f"fast={fast},slow={slow},signal={sig},sl={sl},tp={tp}", "family": "momentum"})
        results.append(m)

    print("6/6 Donchian...")
    for period, sl, tp in product([20, 25], [0.015, 0.02], [0.03, 0.04]):
        m = run_single(DonchianBreakoutStrategy(period, sl_pct=sl, tp_pct=tp), df, engine)
        m.update({"params": f"period={period},sl={sl},tp={tp}", "family": "breakout"})
        results.append(m)

    ranked = pd.DataFrame(results)
    ranked = ranked[ranked["total_trades"] >= 12].copy()
    ranked = ranked.sort_values("edge_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked)+1))

    os.makedirs("backtest/results", exist_ok=True)
    ranked.to_csv("backtest/results/strategy_ranking.csv", index=False)

    print("\n" + "="*95)
    print(f"TOP STRATEGIES BY EDGE SCORE  ({len(results)} tested, {len(ranked)} passed filter)")
    print("="*95)
    cols = ["rank","strategy","family","params","total_trades","net_profit","win_rate","profit_factor","max_drawdown","edge_score"]
    print(ranked[cols].head(15).to_string(index=False))

    print("\n--- BEST PER FAMILY ---")
    for fam in ranked["family"].unique():
        b = ranked[ranked["family"]==fam].iloc[0]
        print(f"{fam:15} | {b['strategy']:20} | Edge {b['edge_score']:.3f} | PF {b['profit_factor']:.2f} | WR {b['win_rate']:.1f}% | PnL {b['net_profit']}")

    # OOS check
    print("\n" + "="*95)
    print("OUT-OF-SAMPLE (last 30%)")
    print("="*95)
    split = int(len(df)*0.7)
    test_df = df.iloc[split:].reset_index(drop=True)
    print(f"OOS bars: {len(test_df)}")

    oos = []
    for _, row in ranked.head(8).iterrows():
        name, params_str = row["strategy"], row["params"]
        p = dict(x.split("=") for x in params_str.split(","))
        try:
            if name == "sma_cross":
                s = SMACrossStrategy(int(p["fast"]), int(p["slow"]), float(p["sl"]), float(p["tp"]))
            elif name == "rsi_mean_reversion":
                s = RSIMeanReversionStrategy(int(p["period"]), float(p["os"]), float(p["ob"]), float(p["sl"]), float(p["tp"]))
            elif name == "bollinger_breakout":
                s = BollingerBreakoutStrategy(int(p["period"]), float(p["std"]), float(p["sl"]), float(p["tp"]))
            elif name == "ema_trend":
                s = EMATrendStrategy(int(p["fast"]), int(p["slow"]), float(p["sl"]), float(p["tp"]))
            elif name == "macd_momentum":
                s = MACDMomentumStrategy(int(p["fast"]), int(p["slow"]), int(p["signal"]), float(p["sl"]), float(p["tp"]))
            elif name == "donchian_breakout":
                s = DonchianBreakoutStrategy(int(p["period"]), sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            else:
                continue
            m = run_single(s, test_df, engine)
            m.update({"strategy": name, "params": params_str})
            oos.append(m)
        except Exception as e:
            print(f"  skip {name}: {e}")

    if oos:
        oos_df = pd.DataFrame(oos).sort_values("edge_score", ascending=False)
        print(oos_df[["strategy","params","total_trades","net_profit","win_rate","profit_factor","max_drawdown","edge_score"]].to_string(index=False))
        oos_df.to_csv("backtest/results/oos_results.csv", index=False)
        best = oos_df.iloc[0]
        print("\n" + "="*95)
        print("BEST OUT-OF-SAMPLE STRATEGY (recommended)")
        print(f"  {best['strategy']}  →  {best['params']}")
        print(f"  Edge: {best['edge_score']} | PF: {best['profit_factor']} | WR: {best['win_rate']}% | PnL: {best['net_profit']} | MaxDD: {best['max_drawdown']}%")
        print("="*95)

    print("\nResults saved in backtest/results/")
    print("Done.")

if __name__ == "__main__":
    main()
