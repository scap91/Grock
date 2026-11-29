"""
SMA Crossover Strategy
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class SMACrossStrategy(BaseStrategy):
    name = "sma_cross"

    def __init__(self, fast: int = 9, slow: int = 21, sl_pct: float = 0.015, tp_pct: float = 0.03):
        self.fast = fast
        self.slow = slow
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.slow + 5:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        df["sma_fast"] = df["close"].rolling(self.fast).mean()
        df["sma_slow"] = df["close"].rolling(self.slow).mean()

        prev_fast = df["sma_fast"].iloc[-2]
        prev_slow = df["sma_slow"].iloc[-2]
        curr_fast = df["sma_fast"].iloc[-1]
        curr_slow = df["sma_slow"].iloc[-1]
        price = df["close"].iloc[-1]

        # Bullish cross
        if prev_fast <= prev_slow and curr_fast > curr_slow:
            return Signal(
                side="long",
                strength=0.8,
                entry_price=price,
                stop_loss=price * (1 - self.sl_pct),
                take_profit=price * (1 + self.tp_pct),
                reason=f"SMA{self.fast} crossed above SMA{self.slow}",
            )

        # Bearish cross
        if prev_fast >= prev_slow and curr_fast < curr_slow:
            return Signal(
                side="short",
                strength=0.8,
                entry_price=price,
                stop_loss=price * (1 + self.sl_pct),
                take_profit=price * (1 - self.tp_pct),
                reason=f"SMA{self.fast} crossed below SMA{self.slow}",
            )

        return Signal(side="flat", reason="No cross")
