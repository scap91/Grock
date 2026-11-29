"""
Market Regime Detector
Classifies market as TREND_UP, TREND_DOWN, RANGE, HIGH_VOL
"""

import pandas as pd
import numpy as np
from enum import Enum


class Regime(Enum):
    TREND_UP = "trend_up"
    TREND_DOWN = "trend_down"
    RANGE = "range"
    HIGH_VOL = "high_vol"
    UNKNOWN = "unknown"


class RegimeDetector:
    def __init__(self, sma_period: int = 50, atr_period: int = 14, atr_mult: float = 1.5):
        self.sma_period = sma_period
        self.atr_period = atr_period
        self.atr_mult = atr_mult

    def _atr(self, df: pd.DataFrame, period: int) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    def detect(self, df: pd.DataFrame) -> Regime:
        if len(df) < self.sma_period + 10:
            return Regime.UNKNOWN

        df = df.copy()
        df["sma"] = df["close"].rolling(self.sma_period).mean()
        df["atr"] = self._atr(df, self.atr_period)
        df["atr_sma"] = df["atr"].rolling(50).mean()

        price = df["close"].iloc[-1]
        sma = df["sma"].iloc[-1]
        atr = df["atr"].iloc[-1]
        atr_sma = df["atr_sma"].iloc[-1]

        # Slope of SMA (simple)
        sma_slope = df["sma"].iloc[-1] - df["sma"].iloc[-10]

        # High volatility
        if atr_sma > 0 and atr > atr_sma * self.atr_mult:
            return Regime.HIGH_VOL

        # Trend detection
        dist_pct = (price - sma) / sma

        if dist_pct > 0.02 and sma_slope > 0:
            return Regime.TREND_UP
        if dist_pct < -0.02 and sma_slope < 0:
            return Regime.TREND_DOWN

        return Regime.RANGE

    def allowed_strategies(self, regime: Regime) -> list:
        """Which strategy families work best in each regime"""
        mapping = {
            Regime.TREND_UP: ["ema_trend", "sma_cross", "macd_momentum", "donchian_breakout"],
            Regime.TREND_DOWN: ["ema_trend", "sma_cross", "macd_momentum", "donchian_breakout"],
            Regime.RANGE: ["rsi_mean_reversion", "bollinger_breakout"],
            Regime.HIGH_VOL: ["donchian_breakout", "bollinger_breakout"],
            Regime.UNKNOWN: ["sma_cross", "rsi_mean_reversion"],
        }
        return mapping.get(regime, [])
