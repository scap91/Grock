"""
RSI Mean Reversion Strategy
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class RSIMeanReversionStrategy(BaseStrategy):
    name = "rsi_mean_reversion"

    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70, sl_pct: float = 0.012, tp_pct: float = 0.025):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def _rsi(self, series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.period + 5:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        df["rsi"] = self._rsi(df["close"], self.period)

        rsi = df["rsi"].iloc[-1]
        prev_rsi = df["rsi"].iloc[-2]
        price = df["close"].iloc[-1]

        # Oversold → Long
        if prev_rsi < self.oversold and rsi >= self.oversold:
            return Signal(
                side="long",
                strength=0.75,
                entry_price=price,
                stop_loss=price * (1 - self.sl_pct),
                take_profit=price * (1 + self.tp_pct),
                reason=f"RSI crossed above {self.oversold} (was {prev_rsi:.1f})",
            )

        # Overbought → Short
        if prev_rsi > self.overbought and rsi <= self.overbought:
            return Signal(
                side="short",
                strength=0.75,
                entry_price=price,
                stop_loss=price * (1 + self.sl_pct),
                take_profit=price * (1 - self.tp_pct),
                reason=f"RSI crossed below {self.overbought} (was {prev_rsi:.1f})",
            )

        return Signal(side="flat", reason=f"RSI={rsi:.1f} neutral")
