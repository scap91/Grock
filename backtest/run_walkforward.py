"""Five sequential out-of-sample windows. Parameters stay frozen.

Each window starts flat at 10,000. No refit, no X sentiment: there is no
historical post tape to apply the veto honestly.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.run_is_oos import (  # noqa: E402
    IS_DAYS,
    OOS_DAYS,
    SYMBOLS,
    WARMUP,
    _buy_hold,
    load_history,
    run_window,
)

FOLD_DAYS = 183
FOLDS = 5
PAD_DAYS = 400


def _clip(frames: dict[str, pd.DataFrame], trade_from: pd.Timestamp) -> dict[str, pd.DataFrame]:
    start = trade_from - pd.Timedelta(days=PAD_DAYS)
    clipped = {}
    for symbol, frame in frames.items():
        clipped[symbol] = frame[frame["timestamp"] >= start].reset_index(drop=True)
    return clipped


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = os.getenv("DATA_DIR", "")
    state_dir = os.getenv("STATE_DIR", str(root / "data"))
    horizon_days = IS_DAYS + OOS_DAYS + WARMUP + PAD_DAYS
    start_ms = int((pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timedelta(days=horizon_days)).timestamp() * 1000)

    frames = {}
    for symbol in SYMBOLS:
        print(f"loading {symbol}...", flush=True)
        frame, source = load_history(symbol, start_ms, data_dir or None, state_dir, allow_public=True)
        frames[symbol] = frame
        print(f"  {source} {len(frame)} {frame['timestamp'].iloc[0].date()} → {frame['timestamp'].iloc[-1].date()}", flush=True)

    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    windows = []
    for i in range(FOLDS):
        trade_until = last - pd.Timedelta(days=FOLD_DAYS * i)
        trade_from = trade_until - pd.Timedelta(days=FOLD_DAYS - 1)
        windows.append((trade_from, trade_until))
    windows.reverse()

    folds = []
    btc = frames["BTC/USDT:USDT"]
    for index, (trade_from, trade_until) in enumerate(windows, start=1):
        print(f"fold {index} {trade_from.date()} → {trade_until.date()}", flush=True)
        report = run_window(_clip(frames, trade_from), trade_from, trade_until)
        hold = _buy_hold(btc, trade_from, trade_until)
        folds.append(
            {
                "i": index,
                "label": f"{index}",
                "start": str(trade_from.date()),
                "end": str(trade_until.date()),
                "return_pct": report.get("return_pct"),
                "cagr_pct": report.get("cagr_pct"),
                "max_drawdown_pct": report.get("max_drawdown_pct"),
                "sharpe": report.get("sharpe"),
                "trades": report.get("trades"),
                "win_rate_pct": report.get("win_rate_pct"),
                "profit_factor": report.get("profit_factor"),
                "end_equity": report.get("end_equity"),
                "fees": report.get("fees"),
                "paused_days": report.get("paused_days"),
                "btc_return_pct": hold.get("return_pct"),
                "equity": report.get("equity") or [],
            }
        )
        print(
            f"  return {report.get('return_pct')}% dd {report.get('max_drawdown_pct')}% trades {report.get('trades')}",
            flush=True,
        )

    returns = [f["return_pct"] for f in folds if f["return_pct"] is not None]
    drawdowns = [f["max_drawdown_pct"] for f in folds if f["max_drawdown_pct"] is not None]
    payload = {
        "note": (
            "Cinque finestre da 183 giorni, una dopo l’altra, parametri identici a bot/main.py. "
            "Nessuna ritaratura. Ogni finestra riparte da 10.000. Il sentiment su X non entra: non c’è lo storico dei post."
        ),
        "fold_days": FOLD_DAYS,
        "folds": folds,
        "summary": {
            "count": len(folds),
            "positive": int(sum(1 for value in returns if value > 0)),
            "mean_return_pct": round(sum(returns) / len(returns), 2) if returns else None,
            "worst_drawdown_pct": min(drawdowns) if drawdowns else None,
        },
    }
    out = root / "backtest" / "results" / "walkforward.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    public = Path("/workspace/public/walkforward.json")
    public.write_text(json.dumps(payload))
    print(json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
