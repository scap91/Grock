"""
Long Decider — P(long) from trend/breakout strategy votes. Does not open positions.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from agents.strategy_inputs import StrategyVote, collect_votes, votes_as_inputs
from agents.types import ROLE_LONG, SIDE_FLAT, SIDE_LONG, Invalidation, Opinion, bar_timestamp, clamp01


class LongDecider:
    def __init__(self, strategies: list | None = None):
        self.strategies = strategies

    def decide(
        self,
        symbol: str,
        df: pd.DataFrame,
        data_opinion: Optional[Opinion] = None,
        votes: Optional[list[StrategyVote]] = None,
    ) -> Opinion:
        bar_ts = bar_timestamp(df)
        votes = votes if votes is not None else collect_votes(df, self.strategies)
        longs = [v for v in votes if v.side == "long"]
        n = max(len(votes), 1)
        raw = sum(v.strength for v in longs) / n
        # Boost when multiple independents agree
        agree_boost = min(0.25, 0.08 * max(0, len(longs) - 1))
        p = clamp01(raw + agree_boost)

        regime = (data_opinion.features or {}).get("regime") if data_opinion else None
        if regime == "trend_up":
            p = clamp01(p + 0.08)
        elif regime == "trend_down":
            p = clamp01(p * 0.55)

        size_hint = 0.0
        inv: Optional[Invalidation] = None
        reasons: list[str] = []
        entry = stop = tp = None

        if longs:
            # Prefer strongest long vote for levels
            best = max(longs, key=lambda v: v.strength)
            entry = best.entry_price
            stop = best.stop_loss
            tp = best.take_profit
            size_hint = clamp01(0.35 + 0.65 * best.strength * (len(longs) / n))
            if stop is not None:
                inv = Invalidation(price=float(stop), rule=f"long_sl:{best.name}")
            reasons = [f"{v.name}:{v.reason}" for v in longs[:4]]
            reasons.append(f"long_votes={len(longs)}/{n}")
        else:
            reasons.append("no_long_votes")
            p = min(p, 0.15)

        bias = SIDE_LONG if p >= 0.25 and longs else SIDE_FLAT
        return Opinion(
            role=ROLE_LONG,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=bias,
            p=p,
            size_hint=size_hint if bias == SIDE_LONG else 0.0,
            invalidation=inv,
            reasons=reasons,
            inputs={
                "votes": votes_as_inputs(votes),
                "entry_price": entry,
                "stop_loss": stop,
                "take_profit": tp,
                "n_long": len(longs),
            },
        )
