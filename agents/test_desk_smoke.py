"""Lightweight smoke checks for Trader Desk (no network, no keys)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents import Chief, ChiefConfig, SentimentResearcher
from agents.sentiment_researcher import SentimentResearcher as SR
from risk.manager import RiskConfig, RiskManager


def _df(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    rets = rng.normal(0.001, 0.015, n)
    close = 100 * np.cumprod(1 + rets)
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(1e3, 1e4, n),
        }
    )


def test_sentiment_unavailable_fail_open():
    op = SR(sentiment=None, fail_open=True).research("BTC/USDT:USDT", _df())
    assert op.role == "sentiment"
    assert op.side_bias == "flat"
    assert "sentiment_unavailable" in op.reasons
    assert op.inputs.get("fail_open") is True


def test_chief_decide_deterministic():
    risk = RiskManager(RiskConfig(max_open_positions=6))
    chief = Chief(
        risk,
        config=ChiefConfig(),
        sentiment_researcher=SentimentResearcher(None, fail_open=True),
        leverage=7,
    )
    df = _df(160, seed=7)
    a = chief.decide("BTC/USDT:USDT", df, 1000.0, force_stale=False, now=df["timestamp"].iloc[-1])
    b = chief.decide("BTC/USDT:USDT", df, 1000.0, force_stale=False, now=df["timestamp"].iloc[-1])
    assert a.side == b.side
    assert a.size == b.size
    assert a.action == b.action
    assert "sentiment" in a.opinions
    assert "sentiment_unavailable" in a.opinions["sentiment"].reasons


def test_chief_fail_closed_stale():
    risk = RiskManager(RiskConfig())
    chief = Chief(risk, sentiment_researcher=SentimentResearcher(None, fail_open=True))
    df = _df(100)
    d = chief.decide("ETH/USDT:USDT", df, 1000.0, force_stale=True)
    assert d.side == "flat"
    assert d.action == "hold"
    assert any("stale" in r for r in d.reasons)


if __name__ == "__main__":
    test_sentiment_unavailable_fail_open()
    test_chief_decide_deterministic()
    test_chief_fail_closed_stale()
    print("ok")
