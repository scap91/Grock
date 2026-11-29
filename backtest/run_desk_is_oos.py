"""Trader Desk IS/OOS backtest scaffolding (4.5y in-sample + 1y out-of-sample).

Uses the same deterministic agents/ Chief pipeline as paper bot/main.py.
No X API / LLM calls during replay: SentimentResearcher is fail-open
(reason `sentiment_unavailable`) so IS/OOS always runs without keys.

Capital: published sims use INITIAL=10000 (same as run_is_oos.py). Paper live
defaults remain PAPER_BALANCE=1000.

How to run
----------
Full history (Bitget public fill via core.market_data.load_history)::

    # optional: mount RO candle folder from the other lab
    export DATA_DIR=/path/to/market   # perp_BTCUSDT_1D.json etc.
    export STATE_DIR=data             # public fills land here (not in DATA_DIR)

    python -m backtest.run_desk_is_oos

Smoke test on synthetic / short cache (no multi-year download)::

    python -m backtest.run_desk_is_oos --smoke

Outputs: backtest/results/desk_is_oos_report.json

Educational / research only. Past results do not guarantee future performance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import Chief, ChiefConfig, SentimentResearcher
from core.market_data import load_history
from risk.manager import RiskConfig, RiskManager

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


def _atr(df: pd.DataFrame) -> float:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    value = tr.rolling(ATR_PERIOD).mean().iloc[-1]
    return float(value) if np.isfinite(value) else 0.0


def _unrealized(pos: Position, price: float) -> float:
    if pos.side == "long":
        return (price - pos.entry) * pos.qty
    return (pos.entry - price) * pos.qty


def _make_chief(config: ChiefConfig | None = None) -> Chief:
    risk = RiskManager(
        RiskConfig(
            max_risk_per_trade=RISK,
            max_daily_loss=MAX_DAILY_LOSS,
            max_open_positions=MAX_POSITIONS,
            max_leverage=MAX_LEVERAGE,
        )
    )
    cfg = config or ChiefConfig()
    # Fail-open sentiment: no network in replay
    return Chief(
        risk,
        config=ChiefConfig(
            w_long=cfg.w_long,
            w_short=cfg.w_short,
            w_neutral=cfg.w_neutral,
            theta=cfg.theta,
            quality_min=cfg.quality_min,
            disagreement_eps=cfg.disagreement_eps,
            atr_period=cfg.atr_period,
            atr_sl_floor_mult=cfg.atr_sl_floor_mult,
            atr_tp_mult=cfg.atr_tp_mult,
            sentiment_veto=True,
            sentiment_size_cap=cfg.sentiment_size_cap,
            size_cap_when_unavailable_live=1.0,
            size_hint_floor=cfg.size_hint_floor,
        ),
        sentiment_researcher=SentimentResearcher(sentiment=None, fail_open=True),
        leverage=LEVERAGE,
    )


def run_window(
    frames: dict[str, pd.DataFrame],
    trade_from: pd.Timestamp,
    trade_until: pd.Timestamp,
    *,
    chief_config: ChiefConfig | None = None,
) -> dict:
    chief = _make_chief(chief_config)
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
    desk_opens = 0
    sentiment_unavailable = 0

    for ts in calendar:
        day_start = capital
        for pos in positions.values():
            row = by_symbol[pos.symbol]
            if ts in row.index:
                day_start += _unrealized(pos, float(row.loc[ts, "open"]))
        paused = False

        # Sync risk manager day / open count with simulator state
        chief.risk.open_positions = len(positions)
        chief.risk.paused = False
        chief.risk.pause_reason = None

        # Exits: prior-bar stops only (same-bar trail update after)
        for symbol in list(positions):
            rowset = by_symbol[symbol]
            if ts not in rowset.index:
                continue
            bar = rowset.loc[ts]
            pos = positions[symbol]
            high, low = float(bar.high), float(bar.low)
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
            chief.risk.register_close()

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
        for pos in positions.values():
            rowset = by_symbol[pos.symbol]
            price = float(rowset.loc[ts, "close"]) if ts in rowset.index else pos.entry
            marked += _unrealized(pos, price)
        if day_start > 0 and (day_start - marked) / day_start >= MAX_DAILY_LOSS:
            paused = True
            paused_days += 1
            chief.risk.paused = True
            chief.risk.pause_reason = "daily_loss"

        peak_equity = max(peak_equity, marked)
        peak_blocked = peak_equity > 0 and (marked - peak_equity) / peak_equity <= -0.25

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
                # Closed-bar desk decision; sentiment fail-open (no network)
                decision = chief.decide(
                    symbol,
                    hist,
                    marked,
                    peak_blocked=peak_blocked,
                    force_stale=False,  # historical bars are "current" at ts
                    now=pd.Timestamp(ts, tz="UTC") if getattr(ts, "tzinfo", None) is None else ts,
                    refresh_sentiment=False,
                )
                sent = decision.opinions.get("sentiment")
                if sent and "sentiment_unavailable" in (sent.reasons or []):
                    sentiment_unavailable += 1
                if decision.action != "open" or decision.side == "flat" or decision.size <= 0:
                    continue
                raw = float(hist["close"].iloc[-1])
                entry = raw * (1 + SLIPPAGE) if decision.side == "long" else raw * (1 - SLIPPAGE)
                stop = decision.stop_loss
                # Keep stop distance after slippage
                if decision.side == "long":
                    stop = entry - abs(raw - stop)
                else:
                    stop = entry + abs(raw - stop)
                qty = decision.size
                # Re-size on slipped entry with same risk rules
                qty = chief.risk.calculate_position_size(marked, entry, stop, LEVERAGE)
                floor = float(getattr(chief.config, "size_hint_floor", 0.18) or 0.18)
                qty = round(float(qty) * max(decision.size_hint, floor), 6)
                if qty <= 0:
                    continue
                atr = _atr(hist)
                tp = decision.take_profit or (
                    entry + 4 * atr if decision.side == "long" else entry - 4 * atr
                )
                entry_fee = entry * qty * FEE
                capital -= entry_fee
                fees_paid += entry_fee
                positions[symbol] = Position(
                    symbol,
                    decision.side,
                    entry,
                    qty,
                    stop,
                    tp,
                    "trader_desk",
                    entry,
                    False,
                    ts,
                    entry_fee,
                )
                chief.risk.register_open()
                desk_opens += 1

        marked = capital + sum(
            _unrealized(
                pos,
                float(by_symbol[pos.symbol].loc[ts, "close"])
                if ts in by_symbol[pos.symbol].index
                else pos.entry,
            )
            for pos in positions.values()
        )
        if ts >= trade_from:
            equity_rows.append((ts, marked))
            peak_equity = max(peak_equity, marked)

    # Flatten at window end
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
    summary = _summarize(equity, trades, fees_paid, paused_days)
    summary["desk_opens"] = desk_opens
    summary["sentiment_unavailable_ticks"] = sentiment_unavailable
    return summary


def _summarize(equity: pd.Series, trades: list, fees: float, paused_days: int) -> dict:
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
        "expectancy": round(float(pnls.mean()), 2) if len(pnls) else 0.0,
        "fees": round(fees, 2),
        "paused_days": int(paused_days),
        "equity": [{"d": str(i.date()), "e": round(float(v), 2)} for i, v in monthly.items()],
        "trade_sample": trades[:12],
    }


def _synthetic_frames(n_days: int = 220) -> dict[str, pd.DataFrame]:
    """Deterministic smoke data when no cache / download is desired."""
    rng = np.random.default_rng(42)
    frames = {}
    end = pd.Timestamp("2024-12-31")
    idx = pd.date_range(end=end, periods=n_days, freq="D")
    for i, symbol in enumerate(SYMBOLS):
        drift = 0.0004 * ((i % 3) - 1)
        rets = rng.normal(drift, 0.02, size=n_days)
        close = 100 * (1 + i) * np.cumprod(1 + rets)
        high = close * (1 + rng.uniform(0.002, 0.02, n_days))
        low = close * (1 - rng.uniform(0.002, 0.02, n_days))
        open_ = close * (1 + rng.normal(0, 0.005, n_days))
        vol = rng.uniform(1e3, 1e5, n_days)
        frames[symbol] = pd.DataFrame(
            {
                "timestamp": idx,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
            }
        )
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Trader Desk IS/OOS runner")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Synthetic short series; no network. Writes desk_is_oos_smoke.json",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "backtest" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        print("SMOKE: synthetic frames (no download)")
        frames = _synthetic_frames(240)
        sources = {
            sym: {
                "source": "synthetic",
                "bars": int(len(df)),
                "first": str(df["timestamp"].iloc[0].date()),
                "last": str(df["timestamp"].iloc[-1].date()),
            }
            for sym, df in frames.items()
        }
        last = min(df["timestamp"].iloc[-1] for df in frames.values())
        oos_start = last - pd.Timedelta(days=40)
        is_start = oos_start - pd.Timedelta(days=120)
        out_path = out_dir / "desk_is_oos_smoke.json"
    else:
        data_dir = os.getenv("DATA_DIR", "")
        state_dir = os.getenv("STATE_DIR", str(root / "data"))
        horizon_days = IS_DAYS + OOS_DAYS + WARMUP + 5
        start_ms = int(
            (pd.Timestamp.now(tz="UTC").tz_convert(None) - pd.Timedelta(days=horizon_days)).timestamp()
            * 1000
        )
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
        out_path = out_dir / "desk_is_oos_report.json"

    desk_cfg = ChiefConfig()
    print(
        f"IS {is_start.date()} → {oos_start.date()} | OOS {oos_start.date()} → {last.date()} | "
        f"theta={desk_cfg.theta} w_N={desk_cfg.w_neutral}"
    )
    is_report = run_window(frames, is_start, oos_start - pd.Timedelta(days=1), chief_config=desk_cfg)
    oos_report = run_window(frames, oos_start, last, chief_config=desk_cfg)

    report = {
        "config": {
            "name": "Grock Trader Desk",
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
            "initial_equity": INITIAL,
            "paper_live_default": 1000,
            "sentiment": "fail-open (sentiment_unavailable) — no X/LLM in replay",
            "chief": {
                "theta": desk_cfg.theta,
                "w_long": desk_cfg.w_long,
                "w_short": desk_cfg.w_short,
                "w_neutral": desk_cfg.w_neutral,
                "quality_min": desk_cfg.quality_min,
                "size_hint_floor": desk_cfg.size_hint_floor,
            },
            "note": "Educational research. Desk specialists are deterministic Python modules.",
        },
        "sources": sources,
        "in_sample": is_report,
        "out_of_sample": oos_report,
    }
    out_path.write_text(json.dumps(report, indent=2))
    brief = {
        "in_sample": {k: v for k, v in is_report.items() if k not in ("equity", "trade_sample")},
        "out_of_sample": {k: v for k, v in oos_report.items() if k not in ("equity", "trade_sample")},
        "sources": sources,
        "out": str(out_path),
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
