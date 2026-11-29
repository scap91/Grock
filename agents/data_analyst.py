"""
Data Analyst — regime, ATR/vol, data quality. Does not vote direction.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from agents.types import ROLE_DATA, SIDE_NA, Opinion, bar_timestamp, clamp01
from core.regime import Regime, RegimeDetector


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    value = tr.rolling(period).mean().iloc[-1]
    return float(value) if np.isfinite(value) else 0.0


def _gap_ratio(df: pd.DataFrame, lookback: int = 30) -> float:
    """Fraction of day-gaps larger than ~1.5 calendar days in recent bars."""
    if len(df) < 3 or "timestamp" not in df.columns:
        return 0.0
    ts = pd.to_datetime(df["timestamp"].iloc[-lookback:])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    deltas = ts.diff().dt.total_seconds().dropna() / 86400.0
    if len(deltas) == 0:
        return 0.0
    return float((deltas > 1.5).mean())


class DataAnalyst:
    """Feature pack + quality Opinion (side_bias = n/a)."""

    def __init__(
        self,
        regime_detector: Optional[RegimeDetector] = None,
        stale_hours: float = 36.0,
        min_bars: int = 60,
        quality_floor: float = 0.45,
    ):
        self.regime_detector = regime_detector or RegimeDetector()
        self.stale_hours = stale_hours
        self.min_bars = min_bars
        self.quality_floor = quality_floor

    def analyze(
        self,
        symbol: str,
        df: pd.DataFrame,
        *,
        now: Optional[pd.Timestamp] = None,
        force_stale: Optional[bool] = None,
    ) -> Opinion:
        bar_ts = bar_timestamp(df)
        reasons: list[str] = []
        features: dict = {}

        if df is None or len(df) < self.min_bars:
            return Opinion(
                role=ROLE_DATA,
                symbol=symbol,
                bar_ts=bar_ts,
                side_bias=SIDE_NA,
                p=0.1,
                size_hint=0.0,
                reasons=["insufficient_bars"],
                features={"bars": 0 if df is None else len(df), "stale": True, "quality": 0.1},
            )

        regime = self.regime_detector.detect(df)
        atr = _atr(df)
        close = float(df["close"].iloc[-1])
        sma50 = float(df["close"].rolling(50).mean().iloc[-1]) if len(df) >= 50 else close
        sma_slope = float(df["close"].rolling(50).mean().iloc[-1] - df["close"].rolling(50).mean().iloc[-10]) if len(df) >= 60 else 0.0
        dist_sma = (close - sma50) / sma50 if sma50 else 0.0
        atr_pct = atr / close if close else 0.0
        gap = _gap_ratio(df)

        stale = bool(force_stale) if force_stale is not None else self._is_stale(df, now)
        if stale:
            reasons.append("stale_bar")
        if gap > 0.15:
            reasons.append("gap_risk")
        if regime == Regime.UNKNOWN:
            reasons.append("regime_unknown")
        if atr_pct <= 0:
            reasons.append("atr_unavailable")

        # Quality: start high, penalize stale/gaps/short history
        quality = 1.0
        if stale:
            quality -= 0.55
        quality -= min(0.35, gap * 1.2)
        if len(df) < 100:
            quality -= 0.1
        if regime == Regime.UNKNOWN:
            quality -= 0.15
        if atr_pct <= 0:
            quality -= 0.2
        quality = clamp01(quality)

        if quality >= 0.75:
            reasons.append("data_ok")
        elif quality < self.quality_floor:
            reasons.append("quality_below_floor")

        features = {
            "regime": regime.value,
            "atr": round(atr, 6),
            "atr_pct": round(atr_pct, 6),
            "sma50": round(sma50, 6),
            "sma_slope": round(sma_slope, 6),
            "dist_sma": round(dist_sma, 6),
            "stale": stale,
            "gap_ratio": round(gap, 4),
            "bars": int(len(df)),
            "quality": round(quality, 4),
            "close": round(close, 6),
        }
        return Opinion(
            role=ROLE_DATA,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=SIDE_NA,
            p=quality,
            size_hint=0.0,
            reasons=reasons or ["features_ok"],
            features=features,
        )

    def _is_stale(self, df: pd.DataFrame, now: Optional[pd.Timestamp]) -> bool:
        last = df["timestamp"].iloc[-1]
        last = pd.Timestamp(last)
        if getattr(last, "tzinfo", None) is None:
            last = last.tz_localize("UTC")
        else:
            last = last.tz_convert("UTC")
        ref = now if now is not None else pd.Timestamp.now(tz="UTC")
        if getattr(ref, "tzinfo", None) is None:
            ref = ref.tz_localize("UTC")
        return (ref - last) > pd.Timedelta(hours=self.stale_hours)
