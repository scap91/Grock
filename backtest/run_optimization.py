"""
Run full strategy optimization + Walk-Forward on real Bitget data.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from loguru import logger
from dotenv import load_dotenv

from core.exchange import BitgetClient
from backtest.optimizer import StrategyOptimizer

load_dotenv("config/.env")


def fetch_data(symbol: str = "BTC/USDT:USDT", timeframe: str = "15m", limit: int = 1500) -> pd.DataFrame:
    client = BitgetClient(mode="paper")
    ohlcv = client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    logger.info(f"Fetched {len(df)} candles for {symbol} ({timeframe})")
    return df


def main():
    symbol = "BTC/USDT:USDT"
    timeframe = "15m"

    logger.info("=== GROCK FULL STRATEGY OPTIMIZER + WALK-FORWARD ===")
    df = fetch_data(symbol, timeframe, limit=1500)

    optimizer = StrategyOptimizer(initial_capital=10000, risk_per_trade=0.01)

    # 1. Full in-sample ranking
    ranked = optimizer.run_full_optimization(df, symbol="BTC")

    os.makedirs("backtest/results", exist_ok=True)

    if not ranked.empty:
        print("\n" + "="*90)
        print("TOP 15 STRATEGIES BY EDGE SCORE (In-Sample)")
        print("="*90)
        cols = ["rank", "strategy", "family", "params", "total_trades", "net_profit",
                "win_rate", "profit_factor", "expectancy", "max_drawdown", "sharpe", "edge_score"]
        available_cols = [c for c in cols if c in ranked.columns]
        print(ranked[available_cols].head(15).to_string(index=False))
        ranked.to_csv("backtest/results/strategy_ranking.csv", index=False)
        logger.success("Full ranking saved to backtest/results/strategy_ranking.csv")
    else:
        logger.warning("No strategies passed filters on full data.")

    # 2. Walk-Forward
    print("\n" + "="*90)
    print("WALK-FORWARD ANALYSIS (70% train / 30% out-of-sample)")
    print("="*90)
    wf = optimizer.walk_forward(df, symbol="BTC", train_ratio=0.7, top_n=8)

    if "error" in wf:
        print(wf["error"])
        return

    print("\n--- Top strategies on TRAIN set ---")
    train = wf["train_ranking"]
    print(train[["rank", "strategy", "params", "edge_score", "profit_factor", "win_rate"]].head(8).to_string(index=False))

    print("\n--- Out-of-Sample results of top strategies ---")
    oos = wf["oos_results"]
    if not oos.empty:
        print(oos[["strategy", "params", "total_trades", "net_profit", "win_rate",
                   "profit_factor", "max_drawdown", "edge_score"]].to_string(index=False))
        oos.to_csv("backtest/results/walk_forward_oos.csv", index=False)
        logger.success("OOS results saved")

        best = wf["best_oos"]
        if best:
            print("\n" + "="*90)
            print("BEST OUT-OF-SAMPLE STRATEGY (recommended for live)")
            print(f"  Strategy : {best['strategy']}")
            print(f"  Params   : {best['params']}")
            print(f"  Edge     : {best.get('edge_score')} | PF: {best.get('profit_factor')} | WR: {best.get('win_rate')}%")
            print(f"  Net PnL  : {best.get('net_profit')} | MaxDD: {best.get('max_drawdown')}%")
            print("="*90)
    else:
        print("No OOS results generated.")


if __name__ == "__main__":
    main()
