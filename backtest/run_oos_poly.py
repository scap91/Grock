"""OOS only. Same frozen rules as the bot, two ways of sizing.

risk1: 1% of equity if the stop is hit, notional cap at 7x. This is Grock.
polymarket: how scap91/polymarket- opens (risk_config.py, default profile, not the lab):
  notional = equity * 2% / stop distance
  then min(that, 12% of equity, leftover under the 3x gross cap, leftover margin at 7x)
  skip if the caps would leave under 25% of the risk size
  after an 8% drawdown from the peak, new size is halved
  equity is the full marked account: 100% of the result stays in and sizes the next order
The last 365 days start flat. The 4.5 years are not used.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.run_is_oos import INITIAL, OOS_DAYS, SYMBOLS, run_window
from core.market_data import load_history


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    state_dir = os.getenv("STATE_DIR", str(root / "data"))
    frames = {}
    for symbol in SYMBOLS:
        frame, source = load_history(symbol, 0, None, state_dir, allow_public=False)
        frames[symbol] = frame
        print(symbol, source, len(frame), str(frame["timestamp"].iloc[-1].date()))
    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    oos_start = last - pd.Timedelta(days=OOS_DAYS)
    print(f"OOS {oos_start.date()} → {last.date()} start {INITIAL:.0f}")

    out = {}
    for mode in ("risk1", "polymarket"):
        print("running", mode)
        report = run_window(frames, oos_start, last, size_mode=mode)
        report.pop("trade_sample", None)
        out[mode] = report
        brief = {k: v for k, v in report.items() if k != "equity"}
        print(json.dumps(brief, indent=2))

    payload = {
        "window": {"start": str(oos_start.date()), "end": str(last.date()), "start_equity": INITIAL},
        "compounding": "100% del capitale a mark. La size del trade dopo usa tutto il risultato, non un lotto fisso.",
        "leverage": 7,
        "risk1": {k: v for k, v in out["risk1"].items() if k != "equity"},
        "polymarket": {k: v for k, v in out["polymarket"].items() if k != "equity"},
        "polymarket_equity": out["polymarket"].get("equity", []),
        "risk1_equity": out["risk1"].get("equity", []),
    }
    dest = root / "backtest" / "results" / "oos_poly.json"
    dest.write_text(json.dumps(payload, indent=2))
    public = Path(__file__).resolve().parents[2] / "public" / "oos-poly.json"
    public.write_text(json.dumps(payload))
    print("wrote", dest)


if __name__ == "__main__":
    main()
