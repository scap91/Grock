"""
X Sentiment Researcher — Opinion from X/Twitter crowd signals.

Wraps core.x_sentiment.XSentiment as a desk professional reporting to Chief
(veto / size-cap), not a silent side-effect.

Backtest-safe: without API keys or cache → neutral Opinion with reason
`sentiment_unavailable` (**fail-open** for research/IS-OOS so replays run).
Live paper may still apply veto/size-cap when a strong contrary score exists.
No secrets in repo — keys via env only.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from agents.types import (
    ROLE_SENTIMENT,
    SIDE_FLAT,
    SIDE_LONG,
    SIDE_SHORT,
    Opinion,
    bar_timestamp,
    clamp01,
)
from core.x_sentiment import BLOCK, XSentiment, coin_of


class SentimentResearcher:
    """
    role=sentiment specialist.

    fail_open=True (default): missing key/cache → flat Opinion, Chief does not
    hard-block (IS/OOS safe). Live can still soft size-cap on prolonged absence
    when `size_cap_when_unavailable` is set by Chief config.
    """

    def __init__(
        self,
        sentiment: Optional[XSentiment] = None,
        *,
        fail_open: bool = True,
        block_threshold: float = BLOCK,
    ):
        self.sentiment = sentiment
        self.fail_open = fail_open
        self.block_threshold = block_threshold

    def research(
        self,
        symbol: str,
        df: Optional[pd.DataFrame] = None,
        *,
        refresh: bool = False,
    ) -> Opinion:
        bar_ts = bar_timestamp(df) if df is not None else None
        src = self.sentiment

        if src is None:
            return self._unavailable(symbol, bar_ts, detail="no_provider")

        if refresh:
            try:
                src.refresh_if_stale()
            except Exception:  # noqa: BLE001
                return self._unavailable(symbol, bar_ts, detail="refresh_error")

        if not getattr(src, "enabled", True):
            return self._unavailable(symbol, bar_ts, detail="disabled")

        cache = getattr(src, "_cache", None) or {}
        if cache.get("error") in ("no key",) or not cache.get("items"):
            # Missing key or empty — fail-open for research
            detail = cache.get("error") or "empty_cache"
            return self._unavailable(symbol, bar_ts, detail=str(detail))

        coin = coin_of(symbol)
        row = next((item for item in cache.get("items") or [] if item.get("symbol") == coin), None)
        if not row:
            return self._unavailable(symbol, bar_ts, detail="symbol_missing")

        score = float(row.get("score") or 0.0)
        score = max(-1.0, min(1.0, score))
        raw_bias = row.get("bias")
        if raw_bias not in (SIDE_LONG, SIDE_SHORT, SIDE_FLAT):
            if score > 0.35:
                raw_bias = SIDE_LONG
            elif score < -0.35:
                raw_bias = SIDE_SHORT
            else:
                raw_bias = SIDE_FLAT

        # Conviction p from |score|; mild at flat
        p = clamp01(abs(score))
        if raw_bias == SIDE_FLAT:
            p = min(p, 0.35)

        reasons = [
            f"x_score={score:+.2f}",
            f"x_bias={raw_bias}",
        ]
        note = str(row.get("note") or "").strip()
        if note:
            reasons.append(note[:120])

        # Size hint: stronger crowd → allow fuller size when aligned; contrary handled by Chief
        size_hint = clamp01(0.5 + 0.5 * abs(score)) if raw_bias != SIDE_FLAT else 0.5

        return Opinion(
            role=ROLE_SENTIMENT,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=raw_bias,
            p=p,
            size_hint=size_hint,
            reasons=reasons,
            inputs={
                "score": score,
                "bias": raw_bias,
                "block_threshold": self.block_threshold,
                "note": note[:240],
                "fail_open": self.fail_open,
                "available": True,
            },
        )

    def _unavailable(self, symbol: str, bar_ts: Any, detail: str = "") -> Opinion:
        reasons = ["sentiment_unavailable"]
        if detail:
            reasons.append(detail)
        return Opinion(
            role=ROLE_SENTIMENT,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=SIDE_FLAT,
            p=0.0,
            size_hint=1.0 if self.fail_open else 0.5,  # fail-open: no size haircut
            reasons=reasons,
            inputs={
                "available": False,
                "fail_open": self.fail_open,
                "detail": detail,
            },
        )
