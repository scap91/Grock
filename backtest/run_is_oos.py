"""Backtest of the configuration that bot/main.py actually runs.

Frozen rules (not refit on the test window):
- daily bars, six symbols
- regime pools, ATR trail 2.5, break-even at 1 ATR
- risk 1% of equity per trade, stop distance, leverage is a notional cap (7x)
- at most 6 open positions, 3% day-loss pause
- taker fee 0.06% and 0.04% slippage (market orders, as the paper loop sends)
- last 365 days are out of sample and start flat
- the 4.5 years before that are in sample and start flat
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.market_data import load_history
from core.regime import Regime, RegimeDetector
from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.sma_cross import SMACrossStrategy

SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "AVAX/USDT:USDT",
]
LEVERAGE = 7
MAX_LEVERAGE = 10
RISK = 0.01
MAX_DAILY_LOSS = 0.03
MAX_POSITIONS = 6
ATR_PERIOD = 14
ATR_TRAIL = 2.5
BE_ATR = 1.0
FEE = 0.0006
SLIPPAGE = 0.0004
INITIAL = 10_000.0
IS_DAYS = int(round(4.5 * 365.25))
OOS_DAYS = 365
WARMUP = 80


def _pools():
    trend = [
        DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.15),
        DonchianBreakoutStrategy(55, sl_pct=0.06, tp_pct=0.18),
        EMATrendStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
        SMACrossStrategy(8, 50, sl_pct=0.05, tp_pct=0.12),
    ]
    rng = [
        RSIMeanReversionStrategy(14, 30, 70, sl_pct=0.03, tp_pct=0.06),
        RSIMeanReversionStrategy(10, 25, 75, sl_pct=0.03, tp_pct=0.05),
        DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.12),
    ]
    high = [
        DonchianBreakoutStrategy(20, sl_pct=0.07, tp_pct=0.14),
        SMACrossStrategy(12, 50, sl_pct=0.06, tp_pct=0.12),
    ]
    return trend, rng, high


def _atr(df: pd.DataFrame) -> float:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    value = tr.rolling(ATR_PERIOD).mean().iloc[-1]
    return float(value) if np.isfinite(value) else 0.0


def _pool_for(regime, trend, rng, hot):
    if regime in (Regime.TREND_UP, Regime.TREND_DOWN):
        return trend
    if regime == Regime.RANGE:
        return rng
    if regime == Regime.HIGH_VOL:
        return hot
    return trend


@dataclass
class Position:
    symbol: str
    side: str
    entry: float
    qty: float
    sl: float
    tp: float
    strategy: str
    extreme: float
    be_done: bool
    entry_time: pd.Timestamp
    fees: float


def _unrealized(pos: Position, price: float) -> float:
    if pos.side == "long":
        return (price - pos.entry) * pos.qty
    return (pos.entry - price) * pos.qty


def _size(equity: float, entry: float, stop: float) -> float:
    dist = abs(entry - stop) / entry
    if dist <= 0:
        return 0.0
    value = min(equity * RISK / dist, equity * min(LEVERAGE, MAX_LEVERAGE))
    if value <= 0:
        return 0.0
    return value / entry


# How scap91/polymarket- opens a leg (config/risk_config.py, default profile, not the lab 1%).
# gross = equity * 2% / stop distance, then the caps. A cap that would leave under 25% of that
# risk size skips the order. L1 cuts the size in half after an 8% peak drawdown.
POLY_RISK = 0.02
POLY_SYMBOL_CAP = 0.12
POLY_GROSS_CAP = 3.0
POLY_MIN_FRACTION = 0.25
POLY_L1_DD = 0.08
POLY_L1_MULT = 0.5
POLY_MIN_NOTIONAL = 10.0


def _size_polymarket(
    equity: float,
    entry: float,
    stop: float,
    open_gross: float,
    peak: float,
    margin_equity: float | None = None,
) -> tuple[float, str]:
    dist = abs(entry - stop) / entry
    if dist <= 0 or equity <= 0:
        return 0.0, "no-dist"
    room = equity if margin_equity is None else margin_equity
    risk_notional = equity * POLY_RISK / dist
    lev_room = max(0.0, room * LEVERAGE - open_gross)
    symbol_cap = equity * POLY_SYMBOL_CAP
    gross_room = max(0.0, equity * POLY_GROSS_CAP - open_gross)
    notional = min(risk_notional, symbol_cap, lev_room, gross_room)
    if peak > 0 and room <= peak * (1 - POLY_L1_DD):
        notional *= POLY_L1_MULT
    if risk_notional <= 0 or notional < POLY_MIN_FRACTION * risk_notional:
        return 0.0, "crumb"
    if notional < POLY_MIN_NOTIONAL:
        return 0.0, "min"
    tag = "cap" if notional < risk_notional - 1e-6 else "risk"
    return notional / entry, tag


def run_window(
    frames: dict[str, pd.DataFrame],
    trade_from: pd.Timestamp,
    trade_until: pd.Timestamp,
    size_mode: str = "risk1",
    compound: float = 1.0,
) -> dict:
    trend, rng, hot = _pools()
    detector = RegimeDetector()
    calendar = sorted(set().union(*[set(df["timestamp"]) for df in frames.values()]))
    calendar = [ts for ts in calendar if ts <= trade_until]
    by_symbol = {sym: df.set_index("timestamp") for sym, df in frames.items()}
    capital = INITIAL
    positions: dict[str, Position] = {}
    trades = []
    equity_rows = []
    fees_paid = 0.0
    paused_days = 0
    peak_equity = INITIAL
    size_tags = {"risk": 0, "cap": 0, "crumb": 0, "min": 0, "no-dist": 0}
    notional_fracs: list[float] = []
    peak_gross = 0.0
    gross_sum = 0.0
    gross_n = 0

    for ts in calendar:
        day_start = capital
        for pos in positions.values():
            row = by_symbol[pos.symbol]
            if ts in row.index:
                day_start += _unrealized(pos, float(row.loc[ts, "open"]))
        paused = False

        # Exits use stops decided on earlier bars. Same-bar trail is not allowed.
        for symbol in list(positions):
            rowset = by_symbol[symbol]
            if ts not in rowset.index:
                continue
            bar = rowset.loc[ts]
            pos = positions[symbol]
            high, low, close = float(bar.high), float(bar.low), float(bar.close)
            exit_price = None
            reason = ""
            if pos.side == "long":
                if low <= pos.sl:
                    exit_price, reason = pos.sl * (1 - SLIPPAGE), "SL/ATR-Trail"
                elif high >= pos.tp:
                    exit_price, reason = pos.tp * (1 - SLIPPAGE), "TP"
            else:
                if high >= pos.sl:
                    exit_price, reason = pos.sl * (1 + SLIPPAGE), "SL/ATR-Trail"
                elif low <= pos.tp:
                    exit_price, reason = pos.tp * (1 + SLIPPAGE), "TP"
            if exit_price is None:
                continue
            pnl = (exit_price - pos.entry) * pos.qty if pos.side == "long" else (pos.entry - exit_price) * pos.qty
            exit_fee = exit_price * pos.qty * FEE
            pnl_net = pnl - exit_fee - pos.fees
            capital += pnl - exit_fee
            fees_paid += exit_fee
            if trade_from <= pos.entry_time <= trade_until:
                trades.append(
                    {
                        "symbol": symbol,
                        "side": pos.side,
                        "strategy": pos.strategy,
                        "entry_time": str(pos.entry_time.date()),
                        "exit_time": str(ts.date()),
                        "entry": round(pos.entry, 6),
                        "exit": round(exit_price, 6),
                        "pnl": round(pnl_net, 2),
                        "reason": reason,
                    }
                )
            del positions[symbol]

        for symbol, pos in list(positions.items()):
            rowset = by_symbol[symbol]
            if ts not in rowset.index:
                continue
            hist = rowset.loc[:ts].reset_index()
            if len(hist) < ATR_PERIOD + 2:
                continue
            bar = hist.iloc[-1]
            atr = _atr(hist)
            high, low = float(bar.high), float(bar.low)
            if pos.side == "long":
                pos.extreme = max(pos.extreme, high)
                if not pos.be_done and high >= pos.entry + BE_ATR * atr:
                    pos.sl = max(pos.sl, pos.entry * 1.0005)
                    pos.be_done = True
                trail = pos.extreme - ATR_TRAIL * atr
                if trail > pos.sl:
                    pos.sl = trail
            else:
                pos.extreme = min(pos.extreme, low)
                if not pos.be_done and low <= pos.entry - BE_ATR * atr:
                    pos.sl = min(pos.sl, pos.entry * 0.9995)
                    pos.be_done = True
                trail = pos.extreme + ATR_TRAIL * atr
                if trail < pos.sl:
                    pos.sl = trail

        marked = capital
        gross = 0.0
        for pos in positions.values():
            rowset = by_symbol[pos.symbol]
            price = float(rowset.loc[ts, "close"]) if ts in rowset.index else pos.entry
            marked += _unrealized(pos, price)
            gross += abs(pos.qty * price)
        if day_start > 0 and (day_start - marked) / day_start >= MAX_DAILY_LOSS:
            paused = True
            paused_days += 1
        # 1.0 sizes on the whole marked account. 0.0 keeps the size of the first 10,000.
        size_base = max(0.0, INITIAL + compound * (marked - INITIAL))

        if ts >= trade_from and not paused and marked > 0:
            for symbol in SYMBOLS:
                if symbol in positions or len(positions) >= MAX_POSITIONS:
                    continue
                rowset = by_symbol[symbol]
                if ts not in rowset.index:
                    continue
                hist = rowset.loc[:ts].tail(320).reset_index()
                if len(hist) < 60:
                    continue
                regime = detector.detect(hist)
                atr = _atr(hist)
                for strat in _pool_for(regime, trend, rng, hot):
                    sig = strat.generate_signal(hist)
                    if sig.side == "flat" or not sig.entry_price or not sig.stop_loss:
                        continue
                    dist = abs(sig.entry_price - sig.stop_loss)
                    if atr > 0 and dist < 1.2 * atr:
                        dist = 1.2 * atr
                        sig.stop_loss = sig.entry_price - dist if sig.side == "long" else sig.entry_price + dist
                    raw = float(hist["close"].iloc[-1])
                    entry = raw * (1 + SLIPPAGE) if sig.side == "long" else raw * (1 - SLIPPAGE)
                    # Keep the stop distance after slippage
                    if sig.side == "long":
                        sig.stop_loss = entry - abs(raw - sig.stop_loss)
                    else:
                        sig.stop_loss = entry + abs(raw - sig.stop_loss)
                    qty = 0.0
                    if size_mode == "polymarket":
                        # Stop cannot sit past isolated liquidation at 7x (1/7 - 2% buffer).
                        max_dist = entry * (1 / LEVERAGE - 0.02)
                        if abs(entry - sig.stop_loss) > max_dist:
                            sig.stop_loss = entry - max_dist if sig.side == "long" else entry + max_dist
                        open_gross = 0.0
                        for pos in positions.values():
                            px = pos.entry
                            row = by_symbol[pos.symbol]
                            if ts in row.index:
                                px = float(row.loc[ts, "close"])
                            open_gross += abs(pos.qty * px)
                        qty, tag = _size_polymarket(size_base, entry, sig.stop_loss, open_gross, peak_equity, marked)
                        size_tags[tag] = size_tags.get(tag, 0) + 1
                        if qty > 0 and size_base > 0:
                            notional_fracs.append(qty * entry / size_base)
                    else:
                        qty = _size(size_base, entry, sig.stop_loss)
                    if qty <= 0:
                        continue
                    entry_fee = entry * qty * FEE
                    capital -= entry_fee
                    fees_paid += entry_fee
                    tp = sig.take_profit or (entry + 4 * atr if sig.side == "long" else entry - 4 * atr)
                    positions[symbol] = Position(
                        symbol, sig.side, entry, qty, sig.stop_loss, tp, strat.name, entry, False, ts, entry_fee
                    )
                    break

        marked = capital + sum(
            _unrealized(pos, float(by_symbol[pos.symbol].loc[ts, "close"]) if ts in by_symbol[pos.symbol].index else pos.entry)
            for pos in positions.values()
        )
        gross = 0.0
        for pos in positions.values():
            rowset = by_symbol[pos.symbol]
            price = float(rowset.loc[ts, "close"]) if ts in rowset.index else pos.entry
            gross += abs(pos.qty * price)
        if ts >= trade_from:
            equity_rows.append((ts, marked))
            peak_equity = max(peak_equity, marked)
            peak_gross = max(peak_gross, gross / marked if marked else 0)
            gross_sum += gross / marked if marked else 0
            gross_n += 1

    # Flatten at the window end so the split is closed.
    if calendar:
        last = calendar[-1]
        for symbol, pos in list(positions.items()):
            rowset = by_symbol[symbol]
            price = float(rowset.loc[:last, "close"].iloc[-1])
            exit_price = price * (1 - SLIPPAGE) if pos.side == "long" else price * (1 + SLIPPAGE)
            pnl = (exit_price - pos.entry) * pos.qty if pos.side == "long" else (pos.entry - exit_price) * pos.qty
            exit_fee = exit_price * pos.qty * FEE
            pnl_net = pnl - exit_fee - pos.fees
            capital += pnl - exit_fee
            fees_paid += exit_fee
            if trade_from <= pos.entry_time <= trade_until:
                trades.append(
                    {
                        "symbol": symbol,
                        "side": pos.side,
                        "strategy": pos.strategy,
                        "entry_time": str(pos.entry_time.date()),
                        "exit_time": str(last.date()),
                        "entry": round(pos.entry, 6),
                        "exit": round(exit_price, 6),
                        "pnl": round(pnl_net, 2),
                        "reason": "Fine finestra",
                    }
                )
        if equity_rows:
            equity_rows[-1] = (equity_rows[-1][0], capital)

    equity = pd.Series(
        [v for _, v in equity_rows],
        index=pd.to_datetime([t for t, _ in equity_rows]),
        dtype=float,
    )
    summary = _summarize(equity, trades, fees_paid, paused_days, gross_sum / gross_n if gross_n else 0, peak_gross)
    if size_mode == "polymarket":
        summary["size"] = {
            "mode": "polymarket",
            "risk_if_stopped": POLY_RISK,
            "symbol_cap": POLY_SYMBOL_CAP,
            "gross_cap": POLY_GROSS_CAP,
            "leverage": LEVERAGE,
            "opened_at_cap": size_tags["cap"],
            "opened_at_risk": size_tags["risk"],
            "skipped_crumb": size_tags["crumb"],
            "median_notional_over_equity": None
            if not notional_fracs
            else round(float(np.median(notional_fracs)), 3),
        }
        summary["size"]["compound"] = compound
    summary["compound"] = compound
    return summary


def _summarize(equity: pd.Series, trades: list, fees: float, paused_days: int, avg_gross: float, peak_gross: float) -> dict:
    if equity.empty:
        return {"trades": 0, "net_profit": 0, "error": "empty"}
    rets = equity.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(365)) if len(rets) > 2 and rets.std() > 0 else 0.0
    peak = equity.cummax()
    dd = float((equity / peak - 1).min())
    days = max((equity.index[-1] - equity.index[0]).days, 1)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (365 / days) - 1) if equity.iloc[0] > 0 else 0.0
    pnls = np.array([t["pnl"] for t in trades], dtype=float) if trades else np.array([])
    wins = pnls[pnls > 0] if len(pnls) else np.array([])
    losses = pnls[pnls <= 0] if len(pnls) else np.array([])
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else None
    monthly = equity.resample("ME").last().dropna()
    return {
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "days": int(days),
        "start_equity": INITIAL,
        "end_equity": round(float(equity.iloc[-1]), 2),
        "net_profit": round(float(equity.iloc[-1] - INITIAL), 2),
        "return_pct": round(float(equity.iloc[-1] / INITIAL - 1) * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "max_drawdown_pct": round(dd * 100, 2),
        "sharpe": round(sharpe, 2),
        "trades": int(len(trades)),
        "win_rate_pct": round(float((pnls > 0).mean() * 100), 1) if len(pnls) else 0.0,
        "profit_factor": None if pf is None else round(pf, 2),
        "fees": round(fees, 2),
        "paused_days": int(paused_days),
        "avg_gross": round(float(avg_gross), 3),
        "peak_gross": round(float(peak_gross), 3),
        "equity": [{"d": str(i.date()), "e": round(float(v), 2)} for i, v in monthly.items()],
        "trade_sample": trades[:12],
    }


def _buy_hold(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    sl = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
    if len(sl) < 2:
        return {}
    a, b = float(sl["close"].iloc[0]), float(sl["close"].iloc[-1])
    ret = b / a - 1
    days = max((sl["timestamp"].iloc[-1] - sl["timestamp"].iloc[0]).days, 1)
    cagr = (b / a) ** (365 / days) - 1
    curve = sl["close"] / a * INITIAL
    peak = curve.cummax()
    dd = float((curve / peak - 1).min())
    return {
        "return_pct": round(ret * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "max_drawdown_pct": round(dd * 100, 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = os.getenv("DATA_DIR", "")
    state_dir = os.getenv("STATE_DIR", str(root / "data"))
    # Need warmup before the in-sample start.
    horizon_days = IS_DAYS + OOS_DAYS + WARMUP + 5
    start_ms = int((pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timedelta(days=horizon_days)).timestamp() * 1000)

    frames = {}
    sources = {}
    for symbol in SYMBOLS:
        print(f"loading {symbol}...")
        frame, source = load_history(symbol, start_ms, data_dir or None, state_dir, allow_public=True)
        frames[symbol] = frame
        sources[symbol] = {
            "source": source,
            "bars": int(len(frame)),
            "first": str(frame["timestamp"].iloc[0].date()),
            "last": str(frame["timestamp"].iloc[-1].date()),
        }
        print(f"  {sources[symbol]}")

    last = min(df["timestamp"].iloc[-1] for df in frames.values())
    oos_start = last - pd.Timedelta(days=OOS_DAYS)
    is_start = oos_start - pd.Timedelta(days=IS_DAYS)
    print(f"IS {is_start.date()} → {oos_start.date()} | OOS {oos_start.date()} → {last.date()}")

    is_report = run_window(frames, is_start, oos_start - pd.Timedelta(days=1))
    oos_report = run_window(frames, oos_start, last)
    btc = frames["BTC/USDT:USDT"]
    report = {
        "config": {
            "name": "Grock paper, regime + ATR trail",
            "timeframe": "1D",
            "symbols": SYMBOLS,
            "leverage_cap": LEVERAGE,
            "risk_per_trade": RISK,
            "max_daily_loss": MAX_DAILY_LOSS,
            "max_positions": MAX_POSITIONS,
            "atr_trail": ATR_TRAIL,
            "be_atr": BE_ATR,
            "fee": FEE,
            "slippage": SLIPPAGE,
            "note": "La leva 7x è il tetto del nozionale. La size resta 1% di equity diviso la distanza dello stop.",
        },
        "sources": sources,
        "in_sample": is_report,
        "out_of_sample": oos_report,
        "btc_hold": {
            "in_sample": _buy_hold(btc, is_start, oos_start),
            "out_of_sample": _buy_hold(btc, oos_start, last),
        },
    }
    out = root / "backtest" / "results" / "is_oos_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Drop bulky samples from the printed view but keep them in the file.
    out.write_text(json.dumps(report, indent=2))
    brief = {
        "in_sample": {k: v for k, v in is_report.items() if k not in ("equity", "trade_sample")},
        "out_of_sample": {k: v for k, v in oos_report.items() if k not in ("equity", "trade_sample")},
        "btc_hold": report["btc_hold"],
        "sources": sources,
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
