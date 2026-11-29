"""
Bollinger Band Breakout Strategy
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class BollingerBreakoutStrategy(BaseStrategy):
    name = "bollinger_breakout"

    def __init__(self, period: int = 20, std_dev: float = 2.0, sl_pct: float = 0.012, tp_pct: float = 0.03):
        self.period = period
        self.std_dev = std_dev
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.period + 5:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        df["sma"] = df["close"].rolling(self.period).mean()
        df["std"] = df["close"].rolling(self.period).std()
        df["upper"] = df["sma"] + self.std_dev * df["std"]
        df["lower"] = df["sma"] - self.std_dev * df["std"]

        prev_close = df["close"].iloc[-2]
        curr_close = df["close"].iloc[-1]
        upper = df["upper"].iloc[-1]
        lower = df["lower"].iloc[-1]
        mid = df["sma"].iloc[-1]

        # Breakout above upper band
        if prev_close <= df["upper"].iloc[-2] and curr_close > upper:
            return Signal(
                side="long",
                strength=0.7,
                entry_price=curr_close,
                stop_loss=mid,  # stop at middle band
                take_profit=curr_close * (1 + self.tp_pct),
                reason=f"Breakout above upper Bollinger ({self.period},{self.std_dev})",
            )

        # Breakdown below lower band
        if prev_close >= df["lower"].iloc[-2] and curr_close < lower:
            return Signal(
                side="short",
                strength=0.7,
                entry_price=curr_close,
                stop_loss=mid,
                take_profit=curr_close * (1 - self.tp_pct),
                reason=f"Breakdown below lower Bollinger ({self.period},{self.std_dev})",
            )

        return Signal(side="flat", reason="No breakout")
