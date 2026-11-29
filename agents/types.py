"""
Trader Desk shared schemas.

Deterministic Opinion / TradeDecision contracts used by live paper and
backtests. Same OHLCV → same Opinion → same decision (no LLM per bar).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


ROLE_DATA = "data"
ROLE_LONG = "long"
ROLE_SHORT = "short"
ROLE_NEUTRAL = "neutral"
ROLE_SENTIMENT = "sentiment"
ROLE_CHIEF = "chief"

SIDE_LONG = "long"
SIDE_SHORT = "short"
SIDE_FLAT = "flat"
SIDE_NA = "n/a"


@dataclass
class Invalidation:
    price: Optional[float] = None
    rule: Optional[str] = None

    def to_dict(self) -> dict:
        return {"price": self.price, "rule": self.rule}


@dataclass
class Opinion:
    """Specialist opinion contract (plan §2)."""

    role: str  # data | long | short | neutral | sentiment | chief
    symbol: str
    bar_ts: Any
    side_bias: str  # long | short | flat | n/a
    p: float  # 0..1 (data: quality confidence; sentiment: conviction)
    size_hint: float = 0.0  # 0..1 (data: unused)
    invalidation: Optional[Invalidation] = None
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)  # Data Analyst
    inputs: dict = field(default_factory=dict)  # strategy votes / sentiment raw

    def __post_init__(self) -> None:
        self.p = float(max(0.0, min(1.0, self.p)))
        self.size_hint = float(max(0.0, min(1.0, self.size_hint)))

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.invalidation is None:
            d["invalidation"] = {}
        else:
            d["invalidation"] = self.invalidation.to_dict()
        d["bar_ts"] = str(self.bar_ts)
        return d


@dataclass
class TradeDecision:
    """Chief output: single actionable decision for the symbol."""

    side: str  # long | short | flat
    size: float  # base-asset qty (0 if flat)
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    size_hint: float = 0.0
    action: str = "hold"  # open | close | hold
    reason: str = ""
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    opinions: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "size": self.size,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "size_hint": self.size_hint,
            "action": self.action,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "scores": dict(self.scores),
            "opinions": {
                k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in self.opinions.items()
            },
        }


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def bar_timestamp(df) -> Any:
    if df is None or len(df) == 0:
        return None
    return df["timestamp"].iloc[-1]
