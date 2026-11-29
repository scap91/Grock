"""
Full Strategy Optimizer + Ranking + Walk-Forward
Tests all major strategy families with parameter combinations.
"""

import itertools
import pandas as pd
from typing import List, Dict
from loguru import logger

from backtest.engine import BacktestEngine
from strategies.sma_cross import SMACrossStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.bollinger_breakout import BollingerBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.macd_momentum import MACDMomentumStrategy
from strategies.donchian_breakout import DonchianBreakoutStrategy


class StrategyOptimizer:
    def __init__(self, initial_capital: float = 10000.0, risk_per_trade: float = 0.01):
        self.engine = BacktestEngine(initial_capital=initial_capital, risk_per_trade=risk_per_trade)

    def _run_and_collect(self, strategy, df: pd.DataFrame, symbol: str, extra: dict) -> dict:
        result = self.engine.run(df, strategy, symbol)
        metrics = result.metrics
        metrics.update(extra)
        metrics["strategy"] = strategy.name
        return metrics

    def optimize_sma(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = [(f, s, sl, tp) for f in [5, 8, 9, 12, 15]
                  for s in [18, 21, 26, 34, 50] if f < s
                  for sl in [0.01, 0.012, 0.015, 0.02]
                  for tp in [0.02, 0.025, 0.03, 0.04]]
        logger.info(f"SMA Cross: {len(combos)} combinations")
        results = []
        for fast, slow, sl, tp in combos:
            strat = SMACrossStrategy(fast=fast, slow=slow, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"fast={fast},slow={slow},sl={sl},tp={tp}",
                "family": "trend"
            }))
        return results

    def optimize_rsi(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = list(itertools.product([7, 10, 14, 21], [20, 25, 30], [70, 75, 80],
                                        [0.01, 0.012, 0.015], [0.02, 0.025, 0.03]))
        logger.info(f"RSI Mean Reversion: {len(combos)} combinations")
        results = []
        for period, os_, ob, sl, tp in combos:
            strat = RSIMeanReversionStrategy(period=period, oversold=os_, overbought=ob, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"period={period},os={os_},ob={ob},sl={sl},tp={tp}",
                "family": "mean_reversion"
            }))
        return results

    def optimize_bollinger(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = list(itertools.product([15, 20, 25], [1.8, 2.0, 2.2], [0.01, 0.012, 0.015], [0.025, 0.03, 0.04]))
        logger.info(f"Bollinger Breakout: {len(combos)} combinations")
        results = []
        for period, std, sl, tp in combos:
            strat = BollingerBreakoutStrategy(period=period, std_dev=std, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"period={period},std={std},sl={sl},tp={tp}",
                "family": "breakout"
            }))
        return results

    def optimize_ema(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = [(f, s, sl, tp) for f in [8, 12, 15] for s in [21, 26, 34] if f < s
                  for sl in [0.012, 0.015, 0.02] for tp in [0.025, 0.03, 0.04]]
        logger.info(f"EMA Trend: {len(combos)} combinations")
        results = []
        for fast, slow, sl, tp in combos:
            strat = EMATrendStrategy(fast=fast, slow=slow, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"fast={fast},slow={slow},sl={sl},tp={tp}",
                "family": "trend"
            }))
        return results

    def optimize_macd(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = list(itertools.product([8, 12], [21, 26], [7, 9], [0.012, 0.015], [0.025, 0.03, 0.035]))
        logger.info(f"MACD Momentum: {len(combos)} combinations")
        results = []
        for fast, slow, signal, sl, tp in combos:
            strat = MACDMomentumStrategy(fast=fast, slow=slow, signal=signal, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"fast={fast},slow={slow},signal={signal},sl={sl},tp={tp}",
                "family": "momentum"
            }))
        return results

    def optimize_donchian(self, df: pd.DataFrame, symbol: str = "BTC") -> List[Dict]:
        combos = list(itertools.product([15, 20, 25, 30], [0.015, 0.02, 0.025], [0.03, 0.04, 0.05]))
        logger.info(f"Donchian Breakout: {len(combos)} combinations")
        results = []
        for period, sl, tp in combos:
            strat = DonchianBreakoutStrategy(entry_period=period, sl_pct=sl, tp_pct=tp)
            results.append(self._run_and_collect(strat, df, symbol, {
                "params": f"period={period},sl={sl},tp={tp}",
                "family": "breakout"
            }))
        return results

    def rank_strategies(self, all_results: List[Dict], min_trades: int = 20) -> pd.DataFrame:
        df = pd.DataFrame(all_results)
        if df.empty:
            return df
        df = df[df["total_trades"] >= min_trades].copy()
        df = df.sort_values("edge_score", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
        return df

    def run_full_optimization(self, df: pd.DataFrame, symbol: str = "BTC") -> pd.DataFrame:
        logger.info("=== FULL STRATEGY OPTIMIZATION (all families) ===")
        all_results = []
        all_results += self.optimize_sma(df, symbol)
        all_results += self.optimize_rsi(df, symbol)
        all_results += self.optimize_bollinger(df, symbol)
        all_results += self.optimize_ema(df, symbol)
        all_results += self.optimize_macd(df, symbol)
        all_results += self.optimize_donchian(df, symbol)

        ranked = self.rank_strategies(all_results)
        logger.info(f"Optimization complete. {len(ranked)} strategies passed filters.")
        return ranked

    def walk_forward(self, df: pd.DataFrame, symbol: str = "BTC",
                     train_ratio: float = 0.7, top_n: int = 5) -> Dict:
        split = int(len(df) * train_ratio)
        train_df = df.iloc[:split].copy().reset_index(drop=True)
        test_df = df.iloc[split:].copy().reset_index(drop=True)

        logger.info(f"Walk-Forward: Train {len(train_df)} bars | Test {len(test_df)} bars")

        ranked = self.run_full_optimization(train_df, symbol)
        if ranked.empty:
            return {"error": "No strategies passed on train set"}

        top = ranked.head(top_n)
        oos_results = []

        for _, row in top.iterrows():
            name = row["strategy"]
            params_str = row["params"]
            strat = self._rebuild_strategy(name, params_str)
            if strat is None:
                continue
            result = self.engine.run(test_df, strat, symbol)
            metrics = result.metrics
            metrics["strategy"] = name
            metrics["params"] = params_str
            metrics["phase"] = "out_of_sample"
            oos_results.append(metrics)

        oos_df = pd.DataFrame(oos_results).sort_values("edge_score", ascending=False) if oos_results else pd.DataFrame()
        return {
            "train_ranking": ranked.head(15),
            "oos_results": oos_df,
            "best_oos": oos_df.iloc[0].to_dict() if not oos_df.empty else None,
        }

    def _rebuild_strategy(self, name: str, params_str: str):
        try:
            p = dict(item.split("=") for item in params_str.split(","))
            if name == "sma_cross":
                return SMACrossStrategy(fast=int(p["fast"]), slow=int(p["slow"]),
                                        sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            if name == "rsi_mean_reversion":
                return RSIMeanReversionStrategy(period=int(p["period"]), oversold=float(p["os"]),
                                                overbought=float(p["ob"]), sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            if name == "bollinger_breakout":
                return BollingerBreakoutStrategy(period=int(p["period"]), std_dev=float(p["std"]),
                                                 sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            if name == "ema_trend":
                return EMATrendStrategy(fast=int(p["fast"]), slow=int(p["slow"]),
                                        sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            if name == "macd_momentum":
                return MACDMomentumStrategy(fast=int(p["fast"]), slow=int(p["slow"]),
                                            signal=int(p["signal"]), sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
            if name == "donchian_breakout":
                return DonchianBreakoutStrategy(entry_period=int(p["period"]),
                                                sl_pct=float(p["sl"]), tp_pct=float(p["tp"]))
        except Exception as e:
            logger.warning(f"Could not rebuild {name}: {e}")
        return None
