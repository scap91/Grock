"""
Donchian Channel Breakout (Turtle-style)
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class DonchianBreakoutStrategy(BaseStrategy):
    name = "donchian_breakout"

    def __init__(self, entry_period: int = 20, exit_period: int = 10, sl_pct: float = 0.02, tp_pct: float = 0.04):
        self.entry_period = entry_period
        self.exit_period = exit_period
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.entry_period + 5:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        df["upper"] = df["high"].rolling(self.entry_period).max()
        df["lower"] = df["low"].rolling(self.entry_period).min()

        prev_close = df["close"].iloc[-2]
        curr_close = df["close"].iloc[-1]
        upper = df["upper"].iloc[-2]  # previous completed channel
        lower = df["lower"].iloc[-2]
        price = curr_close

        if prev_close <= upper and curr_close > upper:
            return Signal(
                side="long",
                strength=0.75,
                entry_price=price,
                stop_loss=price * (1 - self.sl_pct),
                take_profit=price * (1 + self.tp_pct),
                reason=f"Donchian {self.entry_period} upper breakout",
            )

        if prev_close >= lower and curr_close < lower:
            return Signal(
                side="short",
                strength=0.75,
                entry_price=price,
                stop_loss=price * (1 + self.sl_pct),
                take_profit=price * (1 - self.tp_pct),
                reason=f"Donchian {self.entry_period} lower breakout",
            )

        return Signal(side="flat", reason="No Donchian breakout")
