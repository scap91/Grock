"""
EMA Trend Following Strategy
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class EMATrendStrategy(BaseStrategy):
    name = "ema_trend"

    def __init__(self, fast: int = 12, slow: int = 26, sl_pct: float = 0.015, tp_pct: float = 0.035):
        self.fast = fast
        self.slow = slow
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.slow + 10:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        df["ema_fast"] = df["close"].ewm(span=self.fast, adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=self.slow, adjust=False).mean()

        curr_fast = df["ema_fast"].iloc[-1]
        curr_slow = df["ema_slow"].iloc[-1]
        prev_fast = df["ema_fast"].iloc[-2]
        prev_slow = df["ema_slow"].iloc[-2]
        price = df["close"].iloc[-1]

        # Strong trend filter: price above/below both EMAs
        if prev_fast <= prev_slow and curr_fast > curr_slow and price > curr_fast:
            return Signal(
                side="long",
                strength=0.85,
                entry_price=price,
                stop_loss=price * (1 - self.sl_pct),
                take_profit=price * (1 + self.tp_pct),
                reason=f"EMA{self.fast} crossed above EMA{self.slow} + price confirmation",
            )

        if prev_fast >= prev_slow and curr_fast < curr_slow and price < curr_fast:
            return Signal(
                side="short",
                strength=0.85,
                entry_price=price,
                stop_loss=price * (1 + self.sl_pct),
                take_profit=price * (1 - self.tp_pct),
                reason=f"EMA{self.fast} crossed below EMA{self.slow} + price confirmation",
            )

        return Signal(side="flat", reason="No EMA trend signal")
