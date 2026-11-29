"""Screen a closed set of classical rules by market regime.

The set and the selection rule are fixed before the run. Nothing here is a
grid search. The last 365 days are not used to pick a winner.

Selection, in sample only, for each regime:
- at least 30 trades
- average R > 0 and profit factor >= 1.10
- the edge is positive on at least 4 of the 6 symbols
- rank by profit factor, then average R
- a "with the trend" variant may drop shorts in an uptrend and longs in a downtrend
- if nothing qualifies, the choice is flat: do not trade that regime

Every rule uses the same exit, so the rank is about the entry:
stop at 1.2 ATR, break-even after 1 ATR, trail at 2.5 ATR,
taker 0.06% and slippage 0.04%. One position per symbol.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.market_data import _frame_from_records

SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "AVAX/USDT:USDT",
]
FEE = 0.0006
SLIP = 0.0004
RISK = 0.01
LEVERAGE = 7
MAX_DAILY_LOSS = 0.03
INITIAL = 10_000.0
OOS_DAYS = 365
MIN_N = 30
MIN_PF = 1.10
MIN_SYMBOLS = 4

NAMES = {
    "donchian_20": "Donchian 20",
    "donchian_55": "Donchian 55",
    "ema_12_50": "EMA 12/50",
    "sma_8_50": "SMA 8/50",
    "sma_12_50": "SMA 12/50",
    "sma_50_200": "SMA 50/200",
    "macd": "MACD",
    "tsmom_30": "Momentum 30 giorni",
    "tsmom_90": "Momentum 90 giorni",
    "rsi_rev_14": "RSI 14, ritorno",
    "rsi_rev_10": "RSI 10, ritorno",
    "rsi_50": "RSI 50, momentum",
    "bb_break": "Bollinger, rottura",
    "bb_fade": "Bollinger, ritorno",
    "zscore": "Z-score 20, ritorno",
    "keltner": "Keltner 20, rottura",
}

CURRENT = {
    "trend_up": ["donchian_20", "donchian_55", "ema_12_50", "sma_8_50"],
    "trend_down": ["donchian_20", "donchian_55", "ema_12_50", "sma_8_50"],
    "range": ["rsi_rev_14", "rsi_rev_10", "donchian_20"],
    "high_vol": ["donchian_20", "sma_12_50"],
    "unknown": [],
}

REGIME_LABEL = {
    "trend_up": "Trend su",
    "trend_down": "Trend giù",
    "range": "Range",
    "high_vol": "Alta volatilità",
}


def load_frames() -> dict[str, pd.DataFrame]:
    cache = Path(__file__).resolve().parents[1] / "data" / "cache"
    frames = {}
    for symbol in SYMBOLS:
        key = symbol.split(":")[0].replace("/", "")
        payload = json.loads((cache / f"{key}_1D.json").read_text())
        frames[symbol] = _frame_from_records(payload)
    return frames


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return pd.Series(tr).rolling(14).mean().to_numpy()


def _rsi(close: np.ndarray, period: int) -> np.ndarray:
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).to_numpy()


def _cross_up(fast: np.ndarray, slow: np.ndarray) -> np.ndarray:
    prev_f = np.roll(fast, 1)
    prev_s = np.roll(slow, 1)
    out = (fast > slow) & (prev_f <= prev_s)
    out[0] = False
    return out & np.isfinite(fast) & np.isfinite(slow) & np.isfinite(prev_f) & np.isfinite(prev_s)


def _cross_down(fast: np.ndarray, slow: np.ndarray) -> np.ndarray:
    prev_f = np.roll(fast, 1)
    prev_s = np.roll(slow, 1)
    out = (fast < slow) & (prev_f >= prev_s)
    out[0] = False
    return out & np.isfinite(fast) & np.isfinite(slow) & np.isfinite(prev_f) & np.isfinite(prev_s)


def _cross_level(series: np.ndarray, level: float, direction: str) -> np.ndarray:
    prev = np.roll(series, 1)
    if direction == "up":
        out = (series >= level) & (prev < level)
    else:
        out = (series <= level) & (prev > level)
    out[0] = False
    return out & np.isfinite(series) & np.isfinite(prev)


def regimes_of(frame: pd.DataFrame) -> np.ndarray:
    close = frame["close"].to_numpy()
    high = frame["high"].to_numpy()
    low = frame["low"].to_numpy()
    sma = pd.Series(close).rolling(50).mean().to_numpy()
    atr = _atr(high, low, close)
    atr_sma = pd.Series(atr).rolling(50).mean().to_numpy()
    slope = sma - np.roll(sma, 10)
    slope[:10] = np.nan
    dist = (close - sma) / sma
    n = len(close)
    out = np.array(["unknown"] * n, dtype=object)
    known = np.arange(n) >= 59
    hv = known & np.isfinite(atr) & np.isfinite(atr_sma) & (atr_sma > 0) & (atr > atr_sma * 1.5)
    up = known & ~hv & np.isfinite(dist) & np.isfinite(slope) & (dist > 0.02) & (slope > 0)
    down = known & ~hv & np.isfinite(dist) & np.isfinite(slope) & (dist < -0.02) & (slope < 0)
    out[hv] = "high_vol"
    out[up] = "trend_up"
    out[down] = "trend_down"
    out[known & ~hv & ~up & ~down] = "range"
    return out


def signals_of(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    close = frame["close"].to_numpy(dtype=float)
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    n = len(close)
    atr = _atr(high, low, close)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def donchian(period: int) -> tuple[np.ndarray, np.ndarray]:
        prior_high = pd.Series(high).rolling(period).max().shift(1).to_numpy()
        prior_low = pd.Series(low).rolling(period).min().shift(1).to_numpy()
        prev_close = np.roll(close, 1)
        long = (close > prior_high) & (prev_close <= prior_high)
        short = (close < prior_low) & (prev_close >= prior_low)
        long[0] = short[0] = False
        return long, short

    out["donchian_20"] = donchian(20)
    out["donchian_55"] = donchian(55)

    ema_f = pd.Series(close).ewm(span=12, adjust=False).mean().to_numpy()
    ema_s = pd.Series(close).ewm(span=50, adjust=False).mean().to_numpy()
    out["ema_12_50"] = (_cross_up(ema_f, ema_s) & (close > ema_f), _cross_down(ema_f, ema_s) & (close < ema_f))

    def sma_pair(fast: int, slow: int) -> tuple[np.ndarray, np.ndarray]:
        f = pd.Series(close).rolling(fast).mean().to_numpy()
        s = pd.Series(close).rolling(slow).mean().to_numpy()
        return _cross_up(f, s), _cross_down(f, s)

    out["sma_8_50"] = sma_pair(8, 50)
    out["sma_12_50"] = sma_pair(12, 50)
    out["sma_50_200"] = sma_pair(50, 200)

    macd = ema_f - pd.Series(close).ewm(span=26, adjust=False).mean().to_numpy()
    hist = macd - pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    out["macd"] = (_cross_level(hist, 0.0, "up"), _cross_level(hist, 0.0, "down"))

    def tsmom(lookback: int) -> tuple[np.ndarray, np.ndarray]:
        past = np.roll(close, lookback)
        past[:lookback] = np.nan
        ret = close / past - 1
        prev = np.roll(ret, 1)
        long = (ret > 0) & (prev <= 0)
        short = (ret < 0) & (prev >= 0)
        long[: lookback + 1] = False
        short[: lookback + 1] = False
        return long, short

    out["tsmom_30"] = tsmom(30)
    out["tsmom_90"] = tsmom(90)

    def rsi_rev(period: int, low_lvl: float, high_lvl: float) -> tuple[np.ndarray, np.ndarray]:
        rsi = _rsi(close, period)
        return _cross_level(rsi, low_lvl, "up"), _cross_level(rsi, high_lvl, "down")

    out["rsi_rev_14"] = rsi_rev(14, 30, 70)
    out["rsi_rev_10"] = rsi_rev(10, 25, 75)
    rsi14 = _rsi(close, 14)
    out["rsi_50"] = (_cross_level(rsi14, 50, "up"), _cross_level(rsi14, 50, "down"))

    mid = pd.Series(close).rolling(20).mean()
    std = pd.Series(close).rolling(20).std()
    upper = (mid + 2 * std).to_numpy()
    lower = (mid - 2 * std).to_numpy()
    prev_close = np.roll(close, 1)
    prev_up = np.roll(upper, 1)
    prev_lo = np.roll(lower, 1)
    bb_long = (close > upper) & (prev_close <= prev_up)
    bb_short = (close < lower) & (prev_close >= prev_lo)
    fade_long = (close < lower) & (prev_close >= prev_lo)
    fade_short = (close > upper) & (prev_close <= prev_up)
    for arr in (bb_long, bb_short, fade_long, fade_short):
        arr[0] = False
    out["bb_break"] = (bb_long, bb_short)
    out["bb_fade"] = (fade_long, fade_short)

    z = ((pd.Series(close) - mid) / std).to_numpy()
    prev_z = np.roll(z, 1)
    z_long = (z < -2) & (prev_z >= -2)
    z_short = (z > 2) & (prev_z <= 2)
    z_long[0] = z_short[0] = False
    out["zscore"] = (z_long & np.isfinite(z), z_short & np.isfinite(z))

    k_mid = pd.Series(close).ewm(span=20, adjust=False).mean().to_numpy()
    k_up = k_mid + 2 * atr
    k_lo = k_mid - 2 * atr
    out["keltner"] = (
        _cross_up(close, k_up),
        _cross_down(close, k_lo),
    )
    assert set(out) == set(NAMES)
    return out


def _exit_fill(side: str, stop: float, open_: float, high: float, low: float) -> float | None:
    if side == "long":
        if open_ <= stop:
            return open_ * (1 - SLIP)
        if low <= stop:
            return stop * (1 - SLIP)
        return None
    if open_ >= stop:
        return open_ * (1 + SLIP)
    if high >= stop:
        return stop * (1 + SLIP)
    return None


def single_trades(frame: pd.DataFrame, long_sig: np.ndarray, short_sig: np.ndarray, regime: np.ndarray, entry_from: pd.Timestamp, entry_until: pd.Timestamp) -> list[dict]:
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    open_ = frame["open"].to_numpy(dtype=float)
    ts = frame["timestamp"].to_numpy()
    atr = _atr(high, low, close)
    n = len(frame)
    end_i = n - 1
    for t in range(n):
        if pd.Timestamp(ts[t]) > entry_until:
            end_i = t - 1
            break
    if end_i < 1:
        return []
    pos = None
    trades = []

    def close_pos(fill: float) -> None:
        nonlocal pos
        pnl = (fill - pos["entry"]) if pos["side"] == "long" else (pos["entry"] - fill)
        fees = pos["entry"] * FEE + fill * FEE
        trades.append(
            {
                "symbol": pos["symbol"],
                "side": pos["side"],
                "regime": pos["regime"],
                "r": float((pnl - fees) / pos["dist"]),
                "entry": str(pd.Timestamp(pos["entry_time"]).date()),
            }
        )
        pos = None

    for t in range(end_i + 1):
        stamp = pd.Timestamp(ts[t])
        if pos is not None and t > pos["i"]:
            fill = _exit_fill(pos["side"], pos["sl"], open_[t], high[t], low[t])
            if fill is not None:
                close_pos(fill)
        if pos is not None and t > pos["i"]:
            atr_now = atr[t] if np.isfinite(atr[t]) and atr[t] > 0 else pos["dist"] / 1.2
            if pos["side"] == "long":
                pos["extreme"] = max(pos["extreme"], high[t])
                if not pos["be"] and high[t] >= pos["entry"] + atr_now:
                    pos["sl"] = max(pos["sl"], pos["entry"] * 1.0005)
                    pos["be"] = True
                trail = pos["extreme"] - 2.5 * atr_now
                if trail > pos["sl"]:
                    pos["sl"] = trail
            else:
                pos["extreme"] = min(pos["extreme"], low[t])
                if not pos["be"] and low[t] <= pos["entry"] - atr_now:
                    pos["sl"] = min(pos["sl"], pos["entry"] * 0.9995)
                    pos["be"] = True
                trail = pos["extreme"] + 2.5 * atr_now
                if trail < pos["sl"]:
                    pos["sl"] = trail
        if pos is None and entry_from <= stamp <= entry_until:
            want_long = bool(long_sig[t])
            want_short = bool(short_sig[t])
            if want_long == want_short:
                continue
            if not np.isfinite(atr[t]) or atr[t] <= 0:
                continue
            side = "long" if want_long else "short"
            raw = close[t]
            entry = raw * (1 + SLIP) if side == "long" else raw * (1 - SLIP)
            dist = 1.2 * atr[t]
            pos = {
                "symbol": frame.attrs.get("symbol", ""),
                "side": side,
                "entry": entry,
                "dist": dist,
                "sl": entry - dist if side == "long" else entry + dist,
                "extreme": high[t] if side == "long" else low[t],
                "be": False,
                "i": t,
                "regime": str(regime[t]),
                "entry_time": stamp,
            }
    if pos is not None:
        fill = close[end_i] * (1 - SLIP) if pos["side"] == "long" else close[end_i] * (1 + SLIP)
        close_pos(fill)
    return trades


def _stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "avg_r": 0.0, "pf": None, "sum_r": 0.0, "symbols_positive": 0, "symbols_traded": 0}
    r = np.array([row["r"] for row in rows], dtype=float)
    wins = float(r[r > 0].sum())
    losses = float(r[r <= 0].sum())
    pf = wins / abs(losses) if losses < 0 else None
    by_symbol: dict[str, float] = {}
    for row in rows:
        by_symbol[row["symbol"]] = by_symbol.get(row["symbol"], 0.0) + row["r"]
    return {
        "n": int(len(r)),
        "avg_r": round(float(r.mean()), 3),
        "pf": None if pf is None else round(pf, 2),
        "sum_r": round(float(r.sum()), 2),
        "symbols_positive": int(sum(v > 0 for v in by_symbol.values())),
        "symbols_traded": int(len(by_symbol)),
    }


def _passes(stat: dict) -> bool:
    return (
        stat["n"] >= MIN_N
        and stat["avg_r"] > 0
        and stat["pf"] is not None
        and stat["pf"] >= MIN_PF
        and stat["symbols_traded"] >= MIN_SYMBOLS
        and stat["symbols_positive"] >= MIN_SYMBOLS
    )


def _label(key: str) -> str:
    name, _, align = key.partition("__")
    text = NAMES[name]
    if align:
        text += ", solo col trend"
    return text


def pick(bucket: dict[str, list[dict]]) -> dict:
    ranked = []
    for key, rows in bucket.items():
        stat = _stats(rows)
        ranked.append({"key": key, "label": _label(key), **stat, "passes": _passes(stat)})
    ranked.sort(key=lambda row: ((row["pf"] or 0), row["avg_r"], row["n"]), reverse=True)
    winners = [row for row in ranked if row["passes"]]
    choice = winners[0] if winners else None
    return {"choice": choice, "qualified": winners}


def _align_rows(rows: list[dict], regime: str) -> list[dict]:
    if regime == "trend_up":
        return [row for row in rows if row["side"] == "long"]
    if regime == "trend_down":
        return [row for row in rows if row["side"] == "short"]
    return rows


def run_book(frames, prepared, choice_for, entry_from: pd.Timestamp, entry_until: pd.Timestamp) -> dict:
    """Shared-equity book. choice_for(regime) -> (name or None, align bool)."""
    calendar = sorted(set().union(*[set(df["timestamp"]) for df in frames.values()]))
    calendar = [ts for ts in calendar if entry_from <= ts <= entry_until]
    index = {}
    for symbol, frame in frames.items():
        index[symbol] = {pd.Timestamp(ts): i for i, ts in enumerate(frame["timestamp"])}

    capital = INITIAL
    positions = {}
    trades = []
    equity = []
    paused_days = 0

    def price_at(symbol: str, ts: pd.Timestamp, field: str) -> float | None:
        i = index[symbol].get(ts)
        if i is None:
            return None
        return float(frames[symbol][field].iloc[i])

    for ts in calendar:
        day_open = capital
        for pos in positions.values():
            px = price_at(pos["symbol"], ts, "open")
            if px is not None:
                day_open += (px - pos["entry"]) * pos["qty"] if pos["side"] == "long" else (pos["entry"] - px) * pos["qty"]

        for symbol in list(positions):
            pos = positions[symbol]
            i = index[symbol].get(ts)
            if i is None or i <= pos["i"]:
                continue
            row = frames[symbol].iloc[i]
            fill = _exit_fill(pos["side"], pos["sl"], float(row.open), float(row.high), float(row.low))
            if fill is None:
                continue
            gross = (fill - pos["entry"]) * pos["qty"] if pos["side"] == "long" else (pos["entry"] - fill) * pos["qty"]
            exit_fee = fill * pos["qty"] * FEE
            capital += gross - exit_fee
            trades.append({"pnl": gross - exit_fee - pos["fees"], "regime": pos["regime"], "strategy": pos["strategy"]})
            del positions[symbol]

        for symbol, pos in list(positions.items()):
            i = index[symbol].get(ts)
            if i is None or i <= pos["i"]:
                continue
            row = frames[symbol].iloc[i]
            atr_now = prepared[symbol]["atr"][i]
            if not np.isfinite(atr_now) or atr_now <= 0:
                atr_now = pos["dist"] / 1.2
            high, low = float(row.high), float(row.low)
            if pos["side"] == "long":
                pos["extreme"] = max(pos["extreme"], high)
                if not pos["be"] and high >= pos["entry"] + atr_now:
                    pos["sl"] = max(pos["sl"], pos["entry"] * 1.0005)
                    pos["be"] = True
                trail = pos["extreme"] - 2.5 * atr_now
                if trail > pos["sl"]:
                    pos["sl"] = trail
            else:
                pos["extreme"] = min(pos["extreme"], low)
                if not pos["be"] and low <= pos["entry"] - atr_now:
                    pos["sl"] = min(pos["sl"], pos["entry"] * 0.9995)
                    pos["be"] = True
                trail = pos["extreme"] + 2.5 * atr_now
                if trail < pos["sl"]:
                    pos["sl"] = trail

        marked = capital
        for pos in positions.values():
            px = price_at(pos["symbol"], ts, "close")
            if px is None:
                px = pos["entry"]
            marked += (px - pos["entry"]) * pos["qty"] if pos["side"] == "long" else (pos["entry"] - px) * pos["qty"]
        paused = day_open > 0 and (day_open - marked) / day_open >= MAX_DAILY_LOSS
        if paused:
            paused_days += 1

        if not paused and marked > 0:
            for symbol in SYMBOLS:
                if symbol in positions:
                    continue
                i = index[symbol].get(ts)
                if i is None:
                    continue
                regime = prepared[symbol]["regime"][i]
                name, align = choice_for(regime)
                if not name:
                    continue
                long_sig, short_sig = prepared[symbol]["signals"][name]
                want_long = bool(long_sig[i])
                want_short = bool(short_sig[i])
                if align and regime == "trend_up":
                    want_short = False
                if align and regime == "trend_down":
                    want_long = False
                if want_long == want_short:
                    continue
                atr_now = prepared[symbol]["atr"][i]
                if not np.isfinite(atr_now) or atr_now <= 0:
                    continue
                side = "long" if want_long else "short"
                raw = float(frames[symbol]["close"].iloc[i])
                entry = raw * (1 + SLIP) if side == "long" else raw * (1 - SLIP)
                dist = 1.2 * atr_now
                qty = marked * RISK / dist
                cap = marked * LEVERAGE / entry
                qty = min(qty, cap)
                if qty <= 0:
                    continue
                fee = entry * qty * FEE
                capital -= fee
                positions[symbol] = {
                    "symbol": symbol,
                    "side": side,
                    "entry": entry,
                    "qty": qty,
                    "dist": dist,
                    "sl": entry - dist if side == "long" else entry + dist,
                    "extreme": float(frames[symbol]["high"].iloc[i]) if side == "long" else float(frames[symbol]["low"].iloc[i]),
                    "be": False,
                    "i": i,
                    "fees": fee,
                    "regime": regime,
                    "strategy": name,
                }

        marked = capital
        for pos in positions.values():
            px = price_at(pos["symbol"], ts, "close") or pos["entry"]
            marked += (px - pos["entry"]) * pos["qty"] if pos["side"] == "long" else (pos["entry"] - px) * pos["qty"]
        equity.append((ts, marked))

    if positions and calendar:
        last = calendar[-1]
        for symbol, pos in list(positions.items()):
            px = price_at(symbol, last, "close") or pos["entry"]
            fill = px * (1 - SLIP) if pos["side"] == "long" else px * (1 + SLIP)
            gross = (fill - pos["entry"]) * pos["qty"] if pos["side"] == "long" else (pos["entry"] - fill) * pos["qty"]
            exit_fee = fill * pos["qty"] * FEE
            capital += gross - exit_fee
            trades.append({"pnl": gross - exit_fee - pos["fees"], "regime": pos["regime"], "strategy": pos["strategy"]})
        if equity:
            equity[-1] = (equity[-1][0], capital)

    series = pd.Series([v for _, v in equity], index=pd.to_datetime([t for t, _ in equity]), dtype=float)
    if series.empty:
        return {"return_pct": 0, "max_drawdown_pct": 0, "sharpe": 0, "trades": 0, "profit_factor": None}
    rets = series.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(365)) if len(rets) > 2 and rets.std() > 0 else 0.0
    dd = float((series / series.cummax() - 1).min())
    pnls = np.array([t["pnl"] for t in trades], dtype=float) if trades else np.array([])
    wins = pnls[pnls > 0] if len(pnls) else np.array([])
    losses = pnls[pnls <= 0] if len(pnls) else np.array([])
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else None
    return {
        "return_pct": round(float(series.iloc[-1] / INITIAL - 1) * 100, 2),
        "end_equity": round(float(series.iloc[-1]), 2),
        "max_drawdown_pct": round(dd * 100, 2),
        "sharpe": round(sharpe, 2),
        "trades": int(len(trades)),
        "profit_factor": None if pf is None else round(pf, 2),
    }


def main() -> None:
    frames = load_frames()
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    oos_start = last - pd.Timedelta(days=OOS_DAYS)
    is_end = oos_start - pd.Timedelta(days=1)
    is_start = oos_start - pd.Timedelta(days=int(round(4.5 * 365.25)))

    prepared = {}
    regime_days = {k: 0 for k in ("trend_up", "trend_down", "range", "high_vol", "unknown")}
    regime_total = 0
    for symbol, frame in frames.items():
        regime = regimes_of(frame)
        mask = (frame["timestamp"] >= is_start) & (frame["timestamp"] <= last)
        for value in regime[mask.to_numpy()]:
            regime_days[value] = regime_days.get(value, 0) + 1
            regime_total += 1
        prepared[symbol] = {
            "regime": regime,
            "signals": signals_of(frame),
            "atr": _atr(frame["high"].to_numpy(float), frame["low"].to_numpy(float), frame["close"].to_numpy(float)),
        }

    is_rows: dict[str, dict[str, list]] = {r: {} for r in ("trend_up", "trend_down", "range", "high_vol")}
    oos_rows: dict[str, dict[str, list]] = {r: {} for r in is_rows}
    for symbol, frame in frames.items():
        regime = prepared[symbol]["regime"]
        for name, (long_sig, short_sig) in prepared[symbol]["signals"].items():
            is_trades = single_trades(frame, long_sig, short_sig, regime, is_start, is_end)
            oos_trades = single_trades(frame, long_sig, short_sig, regime, oos_start, last)
            for trade in is_trades:
                is_rows.setdefault(trade["regime"], {}).setdefault(name, []).append(trade)
            for trade in oos_trades:
                oos_rows.setdefault(trade["regime"], {}).setdefault(name, []).append(trade)

    regimes_out = {}
    chosen = {}
    for regime in ("trend_up", "trend_down", "range", "high_vol"):
        bucket = {}
        oos_bucket = {}
        names = set(is_rows.get(regime, {})) | set(oos_rows.get(regime, {}))
        for name in names:
            raw_is = is_rows.get(regime, {}).get(name, [])
            raw_oos = oos_rows.get(regime, {}).get(name, [])
            bucket[name] = raw_is
            oos_bucket[name] = raw_oos
            if regime in ("trend_up", "trend_down"):
                bucket[name + "__align"] = _align_rows(raw_is, regime)
                oos_bucket[name + "__align"] = _align_rows(raw_oos, regime)
        picked = pick(bucket)
        choice = picked["choice"]
        if choice is None:
            chosen[regime] = (None, False)
            oos_stat = {"n": 0, "avg_r": 0.0, "pf": None, "sum_r": 0.0}
            choice_label = "Stare fermi"
            choice_key = "flat"
        else:
            align = choice["key"].endswith("__align")
            rule = choice["key"].split("__")[0]
            chosen[regime] = (rule, align)
            oos_stat = _stats(oos_bucket.get(choice["key"], []))
            choice_label = choice["label"]
            choice_key = choice["key"]
        regimes_out[regime] = {
            "label": REGIME_LABEL[regime],
            "choice_key": choice_key,
            "choice": choice_label,
            "is": {k: choice[k] for k in ("n", "avg_r", "pf", "sum_r", "symbols_positive")} if choice else None,
            "oos": {k: oos_stat[k] for k in ("n", "avg_r", "pf", "sum_r")},
            "qualified": [
                {"label": row["label"], "n": row["n"], "avg_r": row["avg_r"], "pf": row["pf"]}
                for row in picked["qualified"]
            ][:4],
        }

    def current_choice(regime: str):
        # First signal in the existing pool. Alignment is not applied: the bot takes either side.
        return ("__pool__", False)

    def selected_choice(regime: str):
        return chosen.get(regime, (None, False))

    def resolve(symbol_signals, regime, name, align):
        return name, align

    # Books need choice_for to return a concrete signal name.
    # Current book tries the pool in order inside run_book via a sentinel.
    # Implement current as its own chooser by expanding run: handle __pool__ here
    # by wrapping signals is messier. Do a small adapter: build a synthetic
    # "pool" signal that is the first firing rule, separately per regime.

    for symbol in SYMBOLS:
        sigs = prepared[symbol]["signals"]
        regime = prepared[symbol]["regime"]
        n = len(regime)
        pool_long = np.zeros(n, dtype=bool)
        pool_short = np.zeros(n, dtype=bool)
        for i in range(n):
            for name in CURRENT.get(regime[i], []):
                if sigs[name][0][i]:
                    pool_long[i] = True
                    break
                if sigs[name][1][i]:
                    pool_short[i] = True
                    break
        sigs["__pool__"] = (pool_long, pool_short)

    def book_current(_regime: str):
        return "__pool__", False

    def book_selected(regime: str):
        return chosen.get(regime, (None, False))

    books = {
        "current": {
            "in_sample": run_book(frames, prepared, book_current, is_start, is_end),
            "out_of_sample": run_book(frames, prepared, book_current, oos_start, last),
        },
        "chosen": {
            "in_sample": run_book(frames, prepared, book_selected, is_start, is_end),
            "out_of_sample": run_book(frames, prepared, book_selected, oos_start, last),
        },
    }

    # Install only if every traded regime still has a positive average R out of sample
    # and the assembled book does not lose to the current book on that locked year.
    confirmed = True
    for regime, (rule, _align) in chosen.items():
        if rule is None:
            continue
        if regimes_out[regime]["oos"]["n"] < 8 or regimes_out[regime]["oos"]["avg_r"] <= 0:
            confirmed = False
    oos_new = books["chosen"]["out_of_sample"]["return_pct"]
    oos_old = books["current"]["out_of_sample"]["return_pct"]
    dd_new = books["chosen"]["out_of_sample"]["max_drawdown_pct"]
    dd_old = books["current"]["out_of_sample"]["max_drawdown_pct"]
    if oos_new < oos_old or dd_new < dd_old - 5:
        confirmed = False

    if confirmed:
        decision = (
            "Il libro scelto in sample resta positivo nell’ultimo anno e non peggiora "
            "il libro attuale. Si può sostituire il pool."
        )
    else:
        decision = (
            "La scelta in sample non passa l’ultimo anno, oppure peggiora il libro attuale. "
            "I pool del bot non cambiano."
        )

    report = {
        "universe": len(NAMES),
        "not_tested": [
            "Market making e flusso ordini: servono i book, qui ci sono solo candele.",
            "Opzioni e volatilità implicita: niente catena opzioni.",
            "Carry e funding: lo storico del funding non è nel campione.",
            "Arbitraggio tra due mercati: c’è un solo exchange.",
        ],
        "split": {"is_start": str(is_start.date()), "is_end": str(is_end.date()), "oos_start": str(oos_start.date()), "oos_end": str(last.date())},
        "regime_share": {k: round(v / regime_total, 3) for k, v in regime_days.items() if regime_total},
        "selection": "In sample, almeno 30 trade, profit factor almeno 1,10, R medio positivo, su almeno 4 monete. Nessuna griglia di parametri.",
        "regimes": regimes_out,
        "books": books,
        "confirmed": confirmed,
        "decision": decision,
    }
    out = Path(__file__).resolve().parents[1] / "backtest" / "results" / "regime_screen.json"
    out.write_text(json.dumps(report, indent=2))
    public = Path(__file__).resolve().parents[2] / "public" / "regime-screen.json"
    public.write_text(json.dumps(report, indent=2))
    print(json.dumps({"confirmed": confirmed, "decision": decision, "books": books, "choices": {k: v["choice"] for k, v in regimes_out.items()}}, indent=2))


if __name__ == "__main__":
    main()
