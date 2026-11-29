"""
Neutral Decider — P(flat) from chop, disagreement, stale, low edge.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from agents.strategy_inputs import StrategyVote, collect_votes
from agents.types import ROLE_NEUTRAL, SIDE_FLAT, Opinion, bar_timestamp, clamp01


class NeutralDecider:
    """P(flat). Thresholds are IS-calibrated; keep fail-closed on stale/poor data."""

    def __init__(
        self,
        *,
        baseline: float = 0.15,
        range_boost: float = 0.08,
        high_vol_boost: float = 0.06,
        unknown_boost: float = 0.15,
        disagreement_boost: float = 0.28,
        no_vote_boost: float = 0.18,
        single_vote_boost: float = 0.02,
        quality_floor: float = 0.42,
    ):
        self.baseline = baseline
        self.range_boost = range_boost
        self.high_vol_boost = high_vol_boost
        self.unknown_boost = unknown_boost
        self.disagreement_boost = disagreement_boost
        self.no_vote_boost = no_vote_boost
        self.single_vote_boost = single_vote_boost
        self.quality_floor = quality_floor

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
        p = float(self.baseline)

        feats = (data_opinion.features or {}) if data_opinion else {}
        if feats.get("stale"):
            p += 0.45
            reasons.append("stale")
        if float(feats.get("gap_ratio") or 0) > 0.15:
            p += 0.15
            reasons.append("gaps")
        if data_opinion and data_opinion.p < self.quality_floor:
            p += 0.25
            reasons.append("poor_data_quality")

        regime = feats.get("regime")
        if regime == "range":
            p += self.range_boost
            reasons.append("range_chop")
        if regime == "high_vol":
            p += self.high_vol_boost
            reasons.append("high_vol_caution")
        if regime == "unknown":
            p += self.unknown_boost
            reasons.append("regime_unknown")

        p_long = long_opinion.p if long_opinion else 0.0
        p_short = short_opinion.p if short_opinion else 0.0
        if p_long >= 0.4 and p_short >= 0.4 and abs(p_long - p_short) < 0.15:
            p += self.disagreement_boost
            reasons.append("long_short_disagreement")

        n_dir = sum(1 for v in votes if v.side in ("long", "short"))
        if n_dir == 0:
            p += self.no_vote_boost
            reasons.append("no_directional_votes")
        elif n_dir == 1:
            p += self.single_vote_boost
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
