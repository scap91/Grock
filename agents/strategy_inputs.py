"""
Existing Grok-freeze strategies as raw votes for Long/Short/Neutral deciders.

Strategies are inputs — they do not open positions; the Chief decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.sma_cross import SMACrossStrategy


@dataclass
class StrategyVote:
    name: str
    side: str  # long | short | flat
    strength: float
    entry_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    reason: str


def default_strategy_pool() -> list:
    """Same families as bot/main.py freeze pools, all consulted for votes."""
    return [
        DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.15),
        DonchianBreakoutStrategy(55, sl_pct=0.06, tp_pct=0.18),
        EMATrendStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
        SMACrossStrategy(8, 50, sl_pct=0.05, tp_pct=0.12),
        SMACrossStrategy(12, 50, sl_pct=0.06, tp_pct=0.12),
        RSIMeanReversionStrategy(14, 30, 70, sl_pct=0.03, tp_pct=0.06),
        RSIMeanReversionStrategy(10, 25, 75, sl_pct=0.03, tp_pct=0.05),
    ]


def collect_votes(df: pd.DataFrame, strategies: list | None = None) -> list[StrategyVote]:
    pool = strategies if strategies is not None else default_strategy_pool()
    votes: list[StrategyVote] = []
    for strat in pool:
        label = getattr(strat, "name", strat.__class__.__name__)
        # Disambiguate multiple instances of same family
        if hasattr(strat, "entry_period"):
            label = f"{label}_{strat.entry_period}"
        elif hasattr(strat, "fast") and hasattr(strat, "slow"):
            label = f"{label}_{strat.fast}_{strat.slow}"
        elif hasattr(strat, "period"):
            label = f"{label}_{strat.period}"
        try:
            sig = strat.generate_signal(df)
        except Exception as exc:  # noqa: BLE001 — vote fail → flat
            votes.append(
                StrategyVote(label, "flat", 0.0, None, None, None, f"error:{exc}")
            )
            continue
        votes.append(
            StrategyVote(
                name=label,
                side=sig.side,
                strength=float(getattr(sig, "strength", 0.0) or 0.0),
                entry_price=sig.entry_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                reason=sig.reason or "",
            )
        )
    return votes


def votes_as_inputs(votes: list[StrategyVote]) -> dict:
    return {v.name: {"side": v.side, "strength": round(v.strength, 3), "reason": v.reason} for v in votes}
