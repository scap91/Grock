"""
Neutral Decider — P(flat) from chop, disagreement, stale, low edge.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from agents.strategy_inputs import StrategyVote, collect_votes
from agents.types import ROLE_NEUTRAL, SIDE_FLAT, Opinion, bar_timestamp, clamp01


class NeutralDecider:
    def decide(
        self,
        symbol: str,
        df: pd.DataFrame,
        data_opinion: Optional[Opinion] = None,
        long_opinion: Optional[Opinion] = None,
        short_opinion: Optional[Opinion] = None,
        votes: Optional[list[StrategyVote]] = None,
    ) -> Opinion:
        bar_ts = bar_timestamp(df)
        votes = votes if votes is not None else collect_votes(df)
        reasons: list[str] = []
        p = 0.25  # baseline wait bias

        feats = (data_opinion.features or {}) if data_opinion else {}
        if feats.get("stale"):
            p += 0.45
            reasons.append("stale")
        if float(feats.get("gap_ratio") or 0) > 0.15:
            p += 0.15
            reasons.append("gaps")
        if data_opinion and data_opinion.p < 0.45:
            p += 0.25
            reasons.append("poor_data_quality")

        regime = feats.get("regime")
        if regime == "range":
            p += 0.12
            reasons.append("range_chop")
        if regime == "high_vol":
            p += 0.08
            reasons.append("high_vol_caution")
        if regime == "unknown":
            p += 0.2
            reasons.append("regime_unknown")

        p_long = long_opinion.p if long_opinion else 0.0
        p_short = short_opinion.p if short_opinion else 0.0
        if p_long >= 0.4 and p_short >= 0.4 and abs(p_long - p_short) < 0.15:
            p += 0.35
            reasons.append("long_short_disagreement")

        n_dir = sum(1 for v in votes if v.side in ("long", "short"))
        if n_dir == 0:
            p += 0.3
            reasons.append("no_directional_votes")
        elif n_dir == 1:
            p += 0.05
            reasons.append("single_vote_only")

        # News-risk stub (no calendar wired): mild flat bias placeholder
        reasons.append("news_risk_stub")

        p = clamp01(p)
        if not reasons:
            reasons.append("neutral_default")

        return Opinion(
            role=ROLE_NEUTRAL,
            symbol=symbol,
            bar_ts=bar_ts,
            side_bias=SIDE_FLAT,
            p=p,
            size_hint=0.0,
            reasons=reasons,
            inputs={"p_long": p_long, "p_short": p_short, "n_directional": n_dir},
        )
