"""
MACD Momentum Strategy
"""

import pandas as pd
from strategies.base import BaseStrategy, Signal


class MACDMomentumStrategy(BaseStrategy):
    name = "macd_momentum"

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9, sl_pct: float = 0.014, tp_pct: float = 0.03):
        self.fast = fast
        self.slow = slow
        self.signal_period = signal
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.slow + self.signal_period + 5:
            return Signal(side="flat", reason="Not enough data")

        df = df.copy()
        ema_fast = df["close"].ewm(span=self.fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=self.slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow
        df["signal"] = df["macd"].ewm(span=self.signal_period, adjust=False).mean()
        df["hist"] = df["macd"] - df["signal"]

        prev_hist = df["hist"].iloc[-2]
        curr_hist = df["hist"].iloc[-1]
        price = df["close"].iloc[-1]

        # Bullish momentum cross
        if prev_hist <= 0 and curr_hist > 0:
            return Signal(
                side="long",
                strength=0.8,
                entry_price=price,
                stop_loss=price * (1 - self.sl_pct),
                take_profit=price * (1 + self.tp_pct),
                reason="MACD histogram crossed above zero",
            )

        # Bearish momentum cross
        if prev_hist >= 0 and curr_hist < 0:
            return Signal(
                side="short",
                strength=0.8,
                entry_price=price,
                stop_loss=price * (1 + self.sl_pct),
                take_profit=price * (1 - self.tp_pct),
                reason="MACD histogram crossed below zero",
            )

        return Signal(side="flat", reason="No MACD cross")
