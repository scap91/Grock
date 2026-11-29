"""IS-only Chief threshold sweep (no OOS peek).

Tunes theta / w_neutral on the in-sample window only, then prints ranked configs.
OOS must be validated separately once with frozen defaults.

    STATE_DIR=data python -m backtest.calibrate_desk_is
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import ChiefConfig
from backtest.run_desk_is_oos import (
    INITIAL,
    IS_DAYS,
    OOS_DAYS,
    SYMBOLS,
    WARMUP,
    run_window,
)
from core.market_data import load_history


def _load_frames() -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    root = Path(__file__).resolve().parents[1]
    data_dir = os.getenv("DATA_DIR", "")
    state_dir = os.getenv("STATE_DIR", str(root / "data"))
    horizon_days = IS_DAYS + OOS_DAYS + WARMUP + 5
    start_ms = int(
        (pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timedelta(days=horizon_days)).timestamp()
        * 1000
    )
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        frame, source = load_history(symbol, start_ms, data_dir or None, state_dir, allow_public=True)
        frames[symbol] = frame
        print(f"loaded {symbol}: {source} bars={len(frame)}")
    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    oos_start = last - pd.Timedelta(days=OOS_DAYS)
    is_start = oos_start - pd.Timedelta(days=IS_DAYS)
    return frames, is_start, oos_start, last


def _score_is(row: dict) -> float:
    """Rank IS configs: need trade count + edge; punish deep DD."""
    trades = int(row.get("trades") or 0)
    pf = row.get("profit_factor")
    exp = float(row.get("expectancy") or 0.0)
    ret = float(row.get("return_pct") or 0.0)
    dd = abs(float(row.get("max_drawdown_pct") or 0.0))
    if pf is None:
        pf = 0.0
    # Soft targets: ~120+ IS trades (~30/y) maps to OOS ≥30 hope; PF≥1.1; exp>0
    trade_term = min(trades, 200) / 120.0
    pf_term = min(float(pf), 2.5) / 1.1
    exp_term = 1.0 if exp > 0 else max(0.0, 1.0 + exp / 50.0)
    ret_term = max(0.0, min(ret, 40.0) / 10.0)
    dd_pen = max(0.0, dd - 25.0) / 10.0
    return trade_term + pf_term + exp_term + 0.5 * ret_term - dd_pen


def main() -> None:
    frames, is_start, oos_start, last = _load_frames()
    is_end = oos_start - pd.Timedelta(days=1)
    print(f"IS-only calibrate {is_start.date()} → {is_end.date()} (OOS held out until {last.date()})")

    base = ChiefConfig()
    # Compact IS grid around the loosened region (full factorial is too slow).
    grid: list[ChiefConfig] = [
        replace(base, theta=0.10, w_neutral=0.55),
        replace(base, theta=0.12, w_neutral=0.65),
        replace(base, theta=0.14, w_neutral=0.72),
        replace(base, theta=0.14, w_neutral=0.85),
        replace(base, theta=0.16, w_neutral=0.72),
        replace(base, theta=0.18, w_neutral=0.72),
        replace(base, theta=0.18, w_neutral=0.85),
        # Prior ultra-selective defaults (reference only)
        ChiefConfig(
            w_neutral=1.1,
            theta=0.28,
            quality_min=0.45,
            disagreement_eps=0.15,
            size_hint_floor=0.15,
        ),
    ]

    rows = []
    for i, cfg in enumerate(grid):
        print(f"[{i+1}/{len(grid)}] theta={cfg.theta} w_N={cfg.w_neutral} ...", flush=True)
        summary = run_window(frames, is_start, is_end, chief_config=cfg)
        brief = {k: v for k, v in summary.items() if k not in ("equity", "trade_sample")}
        brief["theta"] = cfg.theta
        brief["w_neutral"] = cfg.w_neutral
        brief["score"] = round(_score_is(brief), 3)
        rows.append(brief)
        print(
            f"  trades={brief.get('trades')} PF={brief.get('profit_factor')} "
            f"exp={brief.get('expectancy')} ret={brief.get('return_pct')}% "
            f"dd={brief.get('max_drawdown_pct')} score={brief['score']}",
            flush=True,
        )

    rows.sort(key=lambda r: r["score"], reverse=True)
    out = Path(__file__).resolve().parents[1] / "backtest" / "results" / "desk_is_calibrate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "is_window": {"start": str(is_start.date()), "end": str(is_end.date())},
        "oos_held_out": {"start": str(oos_start.date()), "end": str(last.date())},
        "initial_equity": INITIAL,
        "base_config": asdict(base),
        "ranked": rows,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    print("TOP 5:")
    for r in rows[:5]:
        print(
            json.dumps(
                {
                    "theta": r["theta"],
                    "w_neutral": r["w_neutral"],
                    "trades": r.get("trades"),
                    "profit_factor": r.get("profit_factor"),
                    "expectancy": r.get("expectancy"),
                    "return_pct": r.get("return_pct"),
                    "max_drawdown_pct": r.get("max_drawdown_pct"),
                    "score": r["score"],
                }
            )
        )


if __name__ == "__main__":
    main()
