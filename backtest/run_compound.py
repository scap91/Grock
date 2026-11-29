"""Same trades rules, size either on the starting 10,000 or on the whole account.

compound 0: the next order is sized as if the account were still 10,000.
compound 1: 100% of the marked result sizes the next order.
The pause, the trail and the fees do not change. Margin still cannot exceed
what the account actually has at 7x.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.run_is_oos import INITIAL, IS_DAYS, OOS_DAYS, SYMBOLS, run_window
from core.market_data import load_history

KEEP = (
    "return_pct",
    "end_equity",
    "max_drawdown_pct",
    "sharpe",
    "trades",
    "profit_factor",
    "win_rate_pct",
    "avg_gross",
    "peak_gross",
    "fees",
    "paused_days",
    "net_profit",
)


def brief(report: dict) -> dict:
    out = {k: report.get(k) for k in KEEP}
    if "size" in report:
        out["opened_at_cap"] = report["size"].get("opened_at_cap")
        out["skipped_crumb"] = report["size"].get("skipped_crumb")
    out["equity"] = report.get("equity", [])
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    state_dir = os.getenv("STATE_DIR", str(root / "data"))
    frames = {}
    for symbol in SYMBOLS:
        frame, _source = load_history(symbol, 0, None, state_dir, allow_public=False)
        frames[symbol] = frame
    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    oos_start = last - pd.Timedelta(days=OOS_DAYS)
    is_start = oos_start - pd.Timedelta(days=IS_DAYS)
    is_end = oos_start - pd.Timedelta(days=1)

    jobs = [
        ("oos", "risk1", 0.0, oos_start, last),
        ("oos", "risk1", 1.0, oos_start, last),
        ("oos", "polymarket", 0.0, oos_start, last),
        ("oos", "polymarket", 1.0, oos_start, last),
        ("is", "risk1", 0.0, is_start, is_end),
        ("is", "risk1", 1.0, is_start, is_end),
    ]
    rows = []
    for window, mode, compound, start, end in jobs:
        print(f"running {window} {mode} compound={compound}", flush=True)
        report = run_window(frames, start, end, size_mode=mode, compound=compound)
        item = {"window": window, "mode": mode, "compound": compound, **brief(report)}
        rows.append(item)
        shown = {k: v for k, v in item.items() if k != "equity"}
        print(json.dumps(shown), flush=True)

    def pair(window: str, mode: str) -> dict:
        a = next(r for r in rows if r["window"] == window and r["mode"] == mode and r["compound"] == 0.0)
        b = next(r for r in rows if r["window"] == window and r["mode"] == mode and r["compound"] == 1.0)
        added = round(b["end_equity"] - a["end_equity"], 2)
        base = a["net_profit"]
        return {
            "fixed": {k: a[k] for k in KEEP},
            "full": {k: b[k] for k in KEEP},
            "added_usdt": added,
            "added_on_start_pct": round(added / INITIAL * 100, 2),
            "share_of_full_profit": None if b["net_profit"] == 0 else round(added / b["net_profit"], 3),
            "fixed_profit": base,
            "equity_fixed": a["equity"],
            "equity_full": b["equity"],
        }

    payload = {
        "start_equity": INITIAL,
        "note": "0% tiene la size dei primi 10.000. 100% la ricalcola sul capitale a mark. La differenza è solo questo.",
        "oos": {
            "start": str(oos_start.date()),
            "end": str(last.date()),
            "risk1": pair("oos", "risk1"),
            "polymarket": pair("oos", "polymarket"),
        },
        "in_sample": {
            "start": str(is_start.date()),
            "end": str(is_end.date()),
            "risk1": pair("is", "risk1"),
        },
    }
    dest = root / "backtest" / "results" / "compound.json"
    dest.write_text(json.dumps(payload, indent=2))
    public = Path(__file__).resolve().parents[2] / "public" / "compound.json"
    # The page only needs the monthly curves already inside the pairs.
    public.write_text(json.dumps(payload))
    print("wrote", dest)


if __name__ == "__main__":
    main()
