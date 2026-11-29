"""
Chief — aggregates specialist Opinions + RiskManager → TradeDecision.

Hard gates fail-closed on stale / poor data. X sentiment is fail-open when
unavailable (research/IS-OOS); when available, contrary crowd can veto or
size-cap. Only Chief talks to RiskManager / execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from agents.data_analyst import DataAnalyst
from agents.long_decider import LongDecider
from agents.neutral_decider import NeutralDecider
from agents.sentiment_researcher import SentimentResearcher
from agents.short_decider import ShortDecider
from agents.strategy_inputs import collect_votes, default_strategy_pool
from agents.types import (
    ROLE_CHIEF,
    SIDE_FLAT,
    SIDE_LONG,
    SIDE_SHORT,
    Opinion,
    TradeDecision,
    clamp01,
)
from risk.manager import RiskManager


@dataclass
class ChiefConfig:
    # Defaults calibrated on IS (see backtest/calibrate_desk_is.py); freeze before OOS.
    w_long: float = 1.0
    w_short: float = 1.0
    w_neutral: float = 0.72  # was 1.1 — less flat bias so thin vote edge can clear
    theta: float = 0.14  # was 0.28 — min directional score to open
    quality_min: float = 0.42
    disagreement_eps: float = 0.12
    atr_period: int = 14
    atr_sl_floor_mult: float = 1.2
    atr_tp_mult: float = 4.0
    # Sentiment: fail-open when unavailable; veto/size-cap when contrary
    sentiment_veto: bool = True
    sentiment_size_cap: float = 0.5  # multiply size when soft conflict
    size_cap_when_unavailable_live: float = 1.0  # 1.0 = no haircut (research default)
    size_hint_floor: float = 0.18  # was hard-coded 0.15


class Chief:
    def __init__(
        self,
        risk: RiskManager,
        *,
        config: Optional[ChiefConfig] = None,
        data_analyst: Optional[DataAnalyst] = None,
        long_decider: Optional[LongDecider] = None,
        short_decider: Optional[ShortDecider] = None,
        neutral_decider: Optional[NeutralDecider] = None,
        sentiment_researcher: Optional[SentimentResearcher] = None,
        leverage: int = 7,
        strategies: list | None = None,
    ):
        self.risk = risk
        self.config = config or ChiefConfig()
        self.leverage = leverage
        self.strategies = strategies if strategies is not None else default_strategy_pool()
        self.data_analyst = data_analyst or DataAnalyst()
        self.long_decider = long_decider or LongDecider(self.strategies)
        self.short_decider = short_decider or ShortDecider(self.strategies)
        self.neutral_decider = neutral_decider or NeutralDecider()
        self.sentiment_researcher = sentiment_researcher or SentimentResearcher(fail_open=True)

    def decide(
        self,
        symbol: str,
        df: pd.DataFrame,
        equity: float,
        *,
        peak_blocked: bool = False,
        force_stale: Optional[bool] = None,
        now: Optional[pd.Timestamp] = None,
        refresh_sentiment: bool = False,
        allow_open: bool = True,
    ) -> TradeDecision:
        cfg = self.config
        votes = collect_votes(df, self.strategies)

        data_op = self.data_analyst.analyze(symbol, df, now=now, force_stale=force_stale)
        long_op = self.long_decider.decide(symbol, df, data_op, votes=votes)
        short_op = self.short_decider.decide(symbol, df, data_op, votes=votes)
        neutral_op = self.neutral_decider.decide(
            symbol, df, data_op, long_op, short_op, votes=votes
        )
        sent_op = self.sentiment_researcher.research(
            symbol, df, refresh=refresh_sentiment
        )

        opinions = {
            "data": data_op,
            "long": long_op,
            "short": short_op,
            "neutral": neutral_op,
            "sentiment": sent_op,
        }
        reasons: list[str] = []

        # --- Hard gates (fail-closed) ---
        if not allow_open:
            return self._flat(opinions, reasons + ["allow_open=false"], "hold")

        if peak_blocked:
            return self._flat(opinions, reasons + ["peak_dd_halt"], "hold")

        can, why = self.risk.can_open_position()
        if not can:
            return self._flat(opinions, reasons + [f"risk:{why}"], "hold")

        stale = bool((data_op.features or {}).get("stale"))
        if stale:
            return self._flat(opinions, reasons + ["fail_closed:stale_bar"], "hold")

        if data_op.p < cfg.quality_min:
            return self._flat(opinions, reasons + ["fail_closed:data_quality"], "hold")

        regime = (data_op.features or {}).get("regime", "unknown")
        floor = cfg.size_hint_floor
        s_long = cfg.w_long * long_op.p * max(long_op.size_hint, floor) * self._align(SIDE_LONG, regime)
        s_short = cfg.w_short * short_op.p * max(short_op.size_hint, floor) * self._align(SIDE_SHORT, regime)
        s_flat = cfg.w_neutral * neutral_op.p

        # Disagreement → force flat pressure
        if (
            long_op.p >= 0.4
            and short_op.p >= 0.4
            and abs(long_op.p - short_op.p) < cfg.disagreement_eps
        ):
            s_flat = max(s_flat, max(s_long, s_short) + 0.05)
            reasons.append("disagreement_flat")

        scores = {
            "S_long": round(s_long, 4),
            "S_short": round(s_short, 4),
            "S_flat": round(s_flat, 4),
            "theta": cfg.theta,
            "regime": regime,
        }

        best_dir = max(s_long, s_short)
        if s_flat >= best_dir or best_dir < cfg.theta:
            reasons.append("flat_wins" if s_flat >= best_dir else "below_theta")
            return TradeDecision(
                side=SIDE_FLAT,
                size=0.0,
                action="hold",
                reason="; ".join(reasons) or "flat",
                reasons=reasons,
                scores=scores,
                opinions=opinions,
            )

        side = SIDE_LONG if s_long >= s_short else SIDE_SHORT
        winner = long_op if side == SIDE_LONG else short_op
        reasons.append(f"chief_side={side}")

        # --- Sentiment: veto / size-cap (fail-open if unavailable) ---
        size_mult = 1.0
        sent_available = bool((sent_op.inputs or {}).get("available"))
        if not sent_available:
            reasons.append("sentiment_unavailable")
            size_mult *= cfg.size_cap_when_unavailable_live
        else:
            score = float((sent_op.inputs or {}).get("score") or 0.0)
            thr = float((sent_op.inputs or {}).get("block_threshold") or 0.4)
            contrary = (side == SIDE_LONG and score <= -thr) or (side == SIDE_SHORT and score >= thr)
            aligned = (side == SIDE_LONG and score >= thr) or (side == SIDE_SHORT and score <= -thr)
            soft = (side == SIDE_LONG and score < 0) or (side == SIDE_SHORT and score > 0)
            if contrary and cfg.sentiment_veto:
                reasons.append(f"sentiment_veto:{score:+.2f}")
                return TradeDecision(
                    side=SIDE_FLAT,
                    size=0.0,
                    action="hold",
                    reason="; ".join(reasons),
                    reasons=reasons,
                    scores=scores,
                    opinions=opinions,
                )
            if soft and not aligned:
                size_mult *= cfg.sentiment_size_cap
                reasons.append(f"sentiment_size_cap:{score:+.2f}")
            elif aligned:
                reasons.append(f"sentiment_aligned:{score:+.2f}")

        entry, stop, tp = self._levels(df, side, winner, data_op)
        if entry is None or stop is None or entry <= 0:
            return self._flat(opinions, reasons + ["missing_levels"], "hold", scores)

        qty = self.risk.calculate_position_size(equity, entry, stop, self.leverage)
        qty = float(qty) * clamp01(winner.size_hint) * size_mult
        qty = round(max(0.0, qty), 6)
        if qty <= 0:
            return self._flat(opinions, reasons + ["size_zero"], "hold", scores)

        reasons.append(f"size_hint={winner.size_hint:.2f}")
        if winner.invalidation and winner.invalidation.rule:
            reasons.append(f"inv={winner.invalidation.rule}")

        chief_op = Opinion(
            role=ROLE_CHIEF,
            symbol=symbol,
            bar_ts=data_op.bar_ts,
            side_bias=side,
            p=clamp01(best_dir),
            size_hint=clamp01(winner.size_hint * size_mult),
            invalidation=winner.invalidation,
            reasons=reasons,
            inputs={"scores": scores},
        )
        opinions["chief"] = chief_op

        return TradeDecision(
            side=side,
            size=qty,
            entry_price=entry,
            stop_loss=stop,
            take_profit=tp,
            size_hint=clamp01(winner.size_hint * size_mult),
            action="open",
            reason="; ".join(reasons),
            reasons=reasons,
            scores=scores,
            opinions=opinions,
        )

    def should_close(
        self,
        symbol: str,
        df: pd.DataFrame,
        side: str,
        stop_loss: float,
        *,
        invalidation_price: Optional[float] = None,
    ) -> Optional[TradeDecision]:
        """Optional Chief close when invalidation is hit (exits still owned by ATR path)."""
        if df is None or len(df) == 0:
            return None
        high = float(df["high"].iloc[-1])
        low = float(df["low"].iloc[-1])
        level = invalidation_price if invalidation_price is not None else stop_loss
        hit = (side == SIDE_LONG and low <= level) or (side == SIDE_SHORT and high >= level)
        if not hit:
            return None
        return TradeDecision(
            side=SIDE_FLAT,
            size=0.0,
            action="close",
            reason=f"chief_invalidation@{level}",
            reasons=["invalidation_hit"],
        )

    def _align(self, side: str, regime: str) -> float:
        # Light IS-tuned align: slightly less punitive on range / counter-trend.
        if regime in ("unknown",):
            return 0.8
        if side == SIDE_LONG and regime == "trend_down":
            return 0.55
        if side == SIDE_SHORT and regime == "trend_up":
            return 0.55
        if side == SIDE_LONG and regime == "trend_up":
            return 1.12
        if side == SIDE_SHORT and regime == "trend_down":
            return 1.12
        if regime == "range":
            return 0.92
        if regime == "high_vol":
            return 0.85
        return 1.0

    def _levels(
        self,
        df: pd.DataFrame,
        side: str,
        winner: Opinion,
        data_op: Opinion,
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        entry = (winner.inputs or {}).get("entry_price")
        stop = (winner.inputs or {}).get("stop_loss")
        tp = (winner.inputs or {}).get("take_profit")
        close = float(df["close"].iloc[-1])
        atr = float((data_op.features or {}).get("atr") or 0.0)
        if not atr or not np.isfinite(atr):
            h, l, c = df["high"], df["low"], df["close"]
            tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(self.config.atr_period).mean().iloc[-1] or 0.0)

        entry = float(entry) if entry else close
        if stop is None:
            stop = entry - 2 * atr if side == SIDE_LONG else entry + 2 * atr
        else:
            stop = float(stop)
        # ATR floor on stop distance
        dist = abs(entry - stop)
        min_dist = atr * self.config.atr_sl_floor_mult if atr > 0 else 0.0
        if min_dist and dist < min_dist:
            stop = entry - min_dist if side == SIDE_LONG else entry + min_dist
        if tp is None and atr > 0:
            tp = entry + self.config.atr_tp_mult * atr if side == SIDE_LONG else entry - self.config.atr_tp_mult * atr
        elif tp is not None:
            tp = float(tp)
        return entry, stop, tp

    def _flat(
        self,
        opinions: dict,
        reasons: list[str],
        action: str = "hold",
        scores: Optional[dict] = None,
    ) -> TradeDecision:
        return TradeDecision(
            side=SIDE_FLAT,
            size=0.0,
            action=action,
            reason="; ".join(reasons) or "flat",
            reasons=reasons,
            scores=scores or {},
            opinions=opinions,
        )
