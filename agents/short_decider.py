"""
Short Decider — P(short) from breakout/trend-down votes. Does not open positions.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from agents.strategy_inputs import StrategyVote, collect_votes, votes_as_inputs
from agents.types import ROLE_SHORT, SIDE_FLAT, SIDE_SHORT, Invalidation, Opinion, bar_timestamp, clamp01


class ShortDecider:
    def __init__(
        self,
        strategies: list | None = None,
        *,
        min_bias_p: float = 0.14,
        vote_scale: float = 0.55,
        agree_step: float = 0.09,
        regime_boost: float = 0.09,
    ):
        self.strategies = strategies
        self.min_bias_p = min_bias_p
        self.vote_scale = vote_scale
        self.agree_step = agree_step
        self.regime_boost = regime_boost

    def decide(
        self,
        symbol: str,
        df: pd.DataFrame,
        data_opinion: Optional[Opinion] = None,
        votes: Optional[list[StrategyVote]] = None,
    ) -> Opinion:
        bar_ts = bar_timestamp(df)
        votes = votes if votes is not None else collect_votes(df, self.strategies)
        shorts = [v for v in votes if v.side == "short"]
        n = max(len(votes), 1)
        denom = max(n * self.vote_scale, 1.0)
        raw = sum(v.strength for v in shorts) / denom
        agree_boost = min(0.28, self.agree_step * max(0, len(shorts) - 1))
        p = clamp01(raw + agree_boost)

        regime = (data_opinion.features or {}).get("regime") if data_opinion else None
        if regime == "trend_down":
            p = clamp01(p + self.regime_boost)
        elif regime == "trend_up":
            p = clamp01(p * 0.55)

        size_hint = 0.0
        inv: Optional[Invalidation] = None
        reasons: list[str] = []
        entry = stop = tp = None

        if shorts:
            best = max(shorts, key=lambda v: v.strength)
            entry = best.entry_price
            stop = best.stop_loss
            tp = best.take_profit
            size_hint = clamp01(0.35 + 0.65 * best.strength * (len(shorts) / n))
            if stop is not None:
                inv = Invalidation(price=float(stop), rule=f"short_sl:{best.name}")
            reasons = [f"{v.name}:{v.reason}" for v in shorts[:4]]
            reasons.append(f"short_votes={len(shorts)}/{n}")
        else:
            reasons.append("no_short_votes")
            p = min(p, 0.15)

        bias = SIDE_SHORT if p >= self.min_bias_p and shorts else SIDE_FLAT
        return Opinion(
            role=ROLE_SHORT,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=bias,
            p=p,
            size_hint=size_hint if bias == SIDE_SHORT else 0.0,
            invalidation=inv,
            reasons=reasons,
            inputs={
                "votes": votes_as_inputs(votes),
                "entry_price": entry,
                "stop_loss": stop,
                "take_profit": tp,
                "n_short": len(shorts),
            },
        )
