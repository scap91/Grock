"""Cross-test on the same Bitget 1D cache.

Public rules, rewritten here, not imported:
- sardbot: Donchian 20/10, long only. The README variant adds an SMA200 gate
  and a 2 ATR stop. Signal on the close, fill on the next open.
- cryptobot: long only while close > SMA50 > SMA200.

Costs are Grock's (taker 0.06% + slippage 0.04%), so the fee model does not
favor anyone. Their spot costs (0.10% + 0.05%) are one extra BTC row.
Sizing is theirs: 100% of that book's equity when long, cash when flat.
Grock stays the 1% risk book already published. This file does not retune it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEE = 0.0006
SLIP = 0.0004
THEIR_FEE = 0.0010
THEIR_SLIP = 0.0005
INITIAL = 10_000.0
FOLDS = [
    ("2024-05-27", "2024-11-25"),
    ("2024-11-26", "2025-05-27"),
    ("2025-05-28", "2025-11-26"),
    ("2025-11-27", "2026-05-28"),
    ("2026-05-29", "2026-11-27"),
]
OOS_START = "2025-11-27"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT"]


def load(symbol: str) -> pd.DataFrame:
    path = Path(__file__).resolve().parents[1] / "data" / "cache" / f"{symbol}_1D.json"
    df = pd.DataFrame(json.loads(path.read_text()))
    df["timestamp"] = pd.to_datetime(df["ts"], unit="ms")
    return df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def donchian_want(df: pd.DataFrame, sma: int | None) -> np.ndarray:
    close = df["close"]
    upper = df["high"].rolling(20, min_periods=20).max().shift(1)
    lower = df["low"].rolling(10, min_periods=10).min().shift(1)
    warm = upper.isna().to_numpy() | lower.isna().to_numpy()
    allowed = np.ones(len(df), dtype=bool)
    if sma:
        ma = close.rolling(sma, min_periods=sma).mean().shift(1)
        allowed = (close > ma).to_numpy()
        warm = warm | ma.isna().to_numpy()
    entry = (close.to_numpy() > upper.to_numpy()) & allowed
    exit_ = close.to_numpy() < lower.to_numpy()
    want = np.zeros(len(df), dtype=bool)
    inn = False
    for t in range(len(df)):
        if warm[t]:
            continue
        if not inn and entry[t]:
            inn = True
        elif inn and exit_[t]:
            inn = False
        want[t] = inn
    return want


def trend_stack(df: pd.DataFrame) -> np.ndarray:
    close = df["close"]
    s50 = close.rolling(50, min_periods=50).mean().shift(1)
    s200 = close.rolling(200, min_periods=200).mean().shift(1)
    return ((close > s50) & (s50 > s200)).fillna(False).to_numpy()


def atr(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean().to_numpy(float)


def simulate(df: pd.DataFrame, want: np.ndarray, fee: float, slip: float, use_stop: bool) -> pd.Series:
    opens = df["open"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    width = atr(df)
    n = len(df)
    cash = INITIAL
    qty = 0.0
    stop_px = None
    eq = np.empty(n)
    for t in range(n):
        if t > 0:
            desired = bool(want[t - 1])
            if desired and qty == 0.0:
                fill = opens[t] * (1 + slip)
                qty = cash * (1 - fee) / fill
                cash = 0.0
                w = width[t - 1]
                stop_px = fill - 2 * w if use_stop and np.isfinite(w) else None
            if qty > 0.0 and stop_px is not None and lows[t] <= stop_px:
                fill = min(opens[t], stop_px) * (1 - slip)
                cash = qty * fill * (1 - fee)
                qty = 0.0
                stop_px = None
            elif qty > 0.0 and not desired:
                fill = opens[t] * (1 - slip)
                cash = qty * fill * (1 - fee)
                qty = 0.0
                stop_px = None
        eq[t] = cash + qty * closes[t]
    return pd.Series(eq, index=pd.to_datetime(df["timestamp"]))


def _metrics(equity: pd.Series) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0, "days": 0, "end_equity": INITIAL}
    peak = equity.cummax()
    dd = float((equity / peak - 1).min())
    days = max(int((equity.index[-1] - equity.index[0]).days), 1)
    return {
        "return_pct": round(float(equity.iloc[-1] / equity.iloc[0] - 1) * 100, 2),
        "max_drawdown_pct": round(dd * 100, 2),
        "days": days,
        "end_equity": round(float(equity.iloc[-1]), 2),
    }


def slice_eq(eq: pd.Series, start: str, end: str) -> pd.Series:
    part = eq[(eq.index >= pd.Timestamp(start)) & (eq.index <= pd.Timestamp(end))]
    if len(part) < 2:
        return part
    return part / float(part.iloc[0]) * INITIAL


def pack(eq: pd.Series) -> dict:
    folds = []
    for i, (a, b) in enumerate(FOLDS, 1):
        m = _metrics(slice_eq(eq, a, b))
        m.update({"i": i, "start": a, "end": b})
        folds.append(m)
    oos = _metrics(slice_eq(eq, OOS_START, "2026-11-27"))
    oos.update({"start": OOS_START, "end": "2026-11-27"})
    return {
        "full": _metrics(eq),
        "oos": oos,
        "folds": folds,
        "positive_folds": sum(1 for f in folds if f["return_pct"] > 0),
        "mean_fold_return_pct": round(float(np.mean([f["return_pct"] for f in folds])), 2),
        "worst_fold_dd_pct": round(min(f["max_drawdown_pct"] for f in folds), 2),
    }


def combine(frames: dict[str, pd.DataFrame], builder, fee: float, slip: float, use_stop: bool) -> pd.Series:
    curves = [simulate(df, builder(df), fee, slip, use_stop) for df in frames.values()]
    return pd.concat(curves, axis=1).dropna().mean(axis=1)


def main() -> None:
    btc = {"BTCUSDT": load("BTCUSDT")}
    six = {s: load(s) for s in SYMBOLS}
    specs = [
        ("btc_hold", btc, lambda df: np.ones(len(df), dtype=bool), False, FEE, SLIP),
        ("sardbot_donchian", btc, lambda df: donchian_want(df, None), False, FEE, SLIP),
        ("sardbot_filtered", btc, lambda df: donchian_want(df, 200), True, FEE, SLIP),
        ("cryptobot_trend", btc, trend_stack, False, FEE, SLIP),
        ("sardbot_filtered_their_costs", btc, lambda df: donchian_want(df, 200), True, THEIR_FEE, THEIR_SLIP),
        ("six_hold", six, lambda df: np.ones(len(df), dtype=bool), False, FEE, SLIP),
        ("six_sardbot", six, lambda df: donchian_want(df, 200), True, FEE, SLIP),
        ("six_cryptobot", six, trend_stack, False, FEE, SLIP),
    ]
    books = {}
    for name, frames, builder, use_stop, fee, slip in specs:
        books[name] = pack(combine(frames, builder, fee, slip, use_stop))
        b = books[name]
        print(
            f"{name}: full {b['full']['return_pct']}% dd {b['full']['max_drawdown_pct']} "
            f"| oos {b['oos']['return_pct']}% dd {b['oos']['max_drawdown_pct']} "
            f"| folds {b['mean_fold_return_pct']} {b['positive_folds']}/5 worst {b['worst_fold_dd_pct']}"
        )
    report = {
        "note": (
            "Stesse candele Bitget 1D. Fee 0,06% e slippage 0,04%, tranne la riga coi costi spot "
            "originali di sardbot (0,10% + 0,05%). Libri pubblici: solo long, tutto il capitale "
            "quando sono dentro, esecuzione all'apertura successiva. Grock non è ricalcolato: "
            "resta il libro a rischio 1% già pubblicato."
        ),
        "books": books,
        "grock_reference": {
            "in_sample_return_pct": 49.43,
            "in_sample_dd_pct": -26.39,
            "oos_return_pct": 47.88,
            "oos_dd_pct": -11.93,
            "walk_mean_return_pct": 11.34,
            "walk_worst_dd_pct": -19.89,
            "walk_positive": 5,
        },
    }
    dest = Path(__file__).resolve().parent / "results" / "cross.json"
    dest.write_text(json.dumps(report, indent=2))
    Path("/workspace/public/cross.json").write_text(json.dumps(report))
    print("wrote", dest)


if __name__ == "__main__":
    main()
