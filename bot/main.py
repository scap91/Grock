"""
Grock — Regime-aware multi-strategy bot + Trader Desk
- Specialist pool (Data / Long / Short / Neutral / X Sentiment) → Chief
- Strategies are vote inputs to deciders; Chief + RiskManager decide
- ATR trailing exit (adaptive to volatility) + break-even
- Full equity compounding; leverage 7x is notional ceiling (Grok walk-forward freeze)
- Multi-asset ready
- Paper default start: PAPER_BALANCE=1000 USDT (user preference; published
  walk-forward/IS-OOS used 10000 start equity)
- Educational / research software; past backtests do not guarantee future results
"""

import json
import os
import time
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from agents import Chief, ChiefConfig, SentimentResearcher
from agents.strategy_inputs import default_strategy_pool
from core.exchange import BitgetClient
from core.market_data import load_history
from core.regime import RegimeDetector, Regime
from core.x_sentiment import XSentiment
from dashboard.phone_server import serve
from risk.manager import RiskManager, RiskConfig
from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.sma_cross import SMACrossStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy

load_dotenv("config/.env")

try:
    from loguru import logger
except ImportError:
    class _L:
        def info(self, x): print("[INFO]", x)
        def warning(self, x): print("[WARN]", x)
        def success(self, x): print("[OK]", x)
        def exception(self, x): print("[ERR]", x)
    logger = _L()


def calc_atr(df, period=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


class Position:
    def __init__(self, side, entry, qty, sl, tp, strategy, regime):
        self.side = side
        self.entry = entry
        self.qty = qty
        self.sl = sl
        self.tp = tp
        self.strategy = strategy
        self.regime = regime
        self.extreme = entry
        self.breakeven_done = False


class GrockBot:
    def __init__(self):
        self.mode = os.getenv("MODE", "paper")
        self.symbols = [s.strip() for s in os.getenv(
            "SYMBOLS",
            "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,XRP/USDT:USDT,DOGE/USDT:USDT,AVAX/USDT:USDT"
        ).split(",") if s.strip()]
        self.timeframe = os.getenv("TIMEFRAME", "1d")  # daily is validated edge
        self.leverage = int(os.getenv("LEVERAGE", 7))

        # Adaptive exits (better than fixed 3% at 7x)
        self.atr_mult = float(os.getenv("ATR_TRAIL_MULT", 2.5))  # chandelier-style
        self.be_atr_mult = float(os.getenv("BE_ATR_MULT", 1.0))

        self.client = BitgetClient(mode=self.mode)
        self.data_dir = os.getenv("DATA_DIR", "")
        self.state_dir = os.getenv("STATE_DIR", "data")
        os.makedirs(self.state_dir, exist_ok=True)
        self.equity = self._load_equity()
        self.risk = RiskManager(RiskConfig(
            max_risk_per_trade=float(os.getenv("MAX_RISK_PER_TRADE", 0.01)),
            max_daily_loss=float(os.getenv("MAX_DAILY_LOSS", 0.03)),
            max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", 6)),
            max_leverage=int(os.getenv("MAX_LEVERAGE", 10)),
        ))
        self.regime_detector = RegimeDetector()
        self.sentiment = XSentiment(self.state_dir)

        # Legacy regime pools (kept for reference / dashboard); Desk votes use default_strategy_pool
        self.trend_pool = [
            DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.15),
            DonchianBreakoutStrategy(55, sl_pct=0.06, tp_pct=0.18),
            EMATrendStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
            SMACrossStrategy(8, 50, sl_pct=0.05, tp_pct=0.12),
        ]
        self.range_pool = [
            RSIMeanReversionStrategy(14, 30, 70, sl_pct=0.03, tp_pct=0.06),
            RSIMeanReversionStrategy(10, 25, 75, sl_pct=0.03, tp_pct=0.05),
            DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.12),  # breakouts still allowed
        ]
        self.highvol_pool = [
            DonchianBreakoutStrategy(20, sl_pct=0.07, tp_pct=0.14),
            SMACrossStrategy(12, 50, sl_pct=0.06, tp_pct=0.12),
        ]

        self.use_desk = os.getenv("USE_TRADER_DESK", "1") != "0"
        self.desk = Chief(
            self.risk,
            config=ChiefConfig(
                theta=float(os.getenv("DESK_THETA", "0.14")),
                w_neutral=float(os.getenv("DESK_W_NEUTRAL", "0.72")),
                sentiment_veto=os.getenv("DESK_SENTIMENT_VETO", "1") != "0",
                sentiment_size_cap=float(os.getenv("DESK_SENTIMENT_SIZE_CAP", "0.5")),
            ),
            sentiment_researcher=SentimentResearcher(self.sentiment, fail_open=True),
            leverage=self.leverage,
            strategies=default_strategy_pool(),
        )

        self.positions = {}  # symbol -> Position
        self.journal = []
        self._halt_key = None
        self.peak_equity = self.equity
        self.peak_dd_halt = float(os.getenv("PEAK_DD_HALT", "0.25"))
        logger.info(
            f"Grock Trader Desk | mode={self.mode} lev={self.leverage}x "
            f"ATR_trail={self.atr_mult} symbols={len(self.symbols)} TF={self.timeframe} "
            f"desk={'on' if self.use_desk else 'off'} paper_bal={self.equity:.0f}"
        )

    def note(self, symbol, action, detail):
        row = {
            "ts": pd.Timestamp.now(tz="UTC").isoformat(),
            "symbol": symbol,
            "action": action,
            "detail": detail,
        }
        self.journal.append(row)
        self.journal = self.journal[-40:]

    def note_once(self, symbol, action, detail):
        for row in self.journal[-20:]:
            if row["symbol"] == symbol and row["action"] == action and row["detail"] == detail:
                return
        self.note(symbol, action, detail)

    def _pause_path(self):
        return os.path.join(self.state_dir, "pause.json")

    def is_paused(self) -> bool:
        try:
            with open(self._pause_path()) as fh:
                return bool(json.load(fh).get("paused"))
        except (OSError, ValueError, KeyError):
            return False

    def set_paused(self, paused: bool) -> None:
        with open(self._pause_path(), "w") as fh:
            json.dump({"paused": bool(paused)}, fh)
        self.note("*", "PAUSA" if paused else "RIPRESA", "dal telefono")

    def snapshot(self) -> dict:
        cache = self.sentiment._cache or {}
        return {
            "mode": self.mode,
            "paused": self.is_paused(),
            "equity": self.equity,
            "positions": [
                {"symbol": s, "side": p.side, "qty": round(p.qty, 4), "strategy": p.strategy}
                for s, p in self.positions.items()
            ],
            "journal": self.journal[-12:],
            "sentiment": cache.get("items") or [],
        }

    def pool_for(self, regime):
        if regime in (Regime.TREND_UP, Regime.TREND_DOWN):
            return self.trend_pool
        if regime == Regime.RANGE:
            return self.range_pool
        if regime == Regime.HIGH_VOL:
            return self.highvol_pool
        return self.trend_pool

    def _state_path(self):
        return os.path.join(self.state_dir, "paper_state.json")

    def _load_equity(self):
        path = self._state_path()
        if self.mode == "paper" and os.path.exists(path):
            try:
                import json
                return float(json.load(open(path))["equity"])
            except (OSError, ValueError, KeyError):
                pass
        return float(os.getenv("PAPER_BALANCE", 1000))

    def _save_equity(self):
        if self.mode != "paper":
            return
        import json
        with open(self._state_path(), "w") as fh:
            json.dump({"equity": round(self.equity, 4)}, fh)

    def get_equity(self):
        if self.mode == "paper":
            return self.equity
        bal = self.client.fetch_balance()
        return float(bal.get("USDT", {}).get("total", 1000))

    def _bars(self, symbol):
        if self.timeframe in ("1d", "1D"):
            start_ms = int((pd.Timestamp.now(tz="UTC").timestamp() - 200 * 86400) * 1000)
            frame, _source = load_history(symbol, start_ms, self.data_dir or None, self.state_dir, allow_public=True)
            return frame.tail(160).reset_index(drop=True)
        ohlcv = self.client.fetch_ohlcv(symbol, self.timeframe, limit=160)
        if not ohlcv:
            return None
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df

    def manage_exit(self, symbol, df):
        pos = self.positions.get(symbol)
        if not pos:
            return False
        high, low = float(df.high.iloc[-1]), float(df.low.iloc[-1])
        atr = calc_atr(df)

        if pos.side == "long":
            pos.extreme = max(pos.extreme, high)
            if not pos.breakeven_done and high >= pos.entry + self.be_atr_mult * atr:
                pos.sl = max(pos.sl, pos.entry * 1.0005)
                pos.breakeven_done = True
                logger.info(f"{symbol} BE @ {pos.sl:.4f}")
            new_sl = pos.extreme - self.atr_mult * atr
            if new_sl > pos.sl:
                pos.sl = new_sl
            if low <= pos.sl:
                self._close(symbol, "SL/ATR-Trail", pos.sl)
                return True
            if high >= pos.tp:
                self._close(symbol, "TP", pos.tp)
                return True
        else:
            pos.extreme = min(pos.extreme, low)
            if not pos.breakeven_done and low <= pos.entry - self.be_atr_mult * atr:
                pos.sl = min(pos.sl, pos.entry * 0.9995)
                pos.breakeven_done = True
                logger.info(f"{symbol} BE @ {pos.sl:.4f}")
            new_sl = pos.extreme + self.atr_mult * atr
            if new_sl < pos.sl:
                pos.sl = new_sl
            if high >= pos.sl:
                self._close(symbol, "SL/ATR-Trail", pos.sl)
                return True
            if low <= pos.tp:
                self._close(symbol, "TP", pos.tp)
                return True
        return False

    def _close(self, symbol, reason, price):
        pos = self.positions[symbol]
        if pos.side == "long":
            pnl = (price - pos.entry) * pos.qty
        else:
            pnl = (pos.entry - price) * pos.qty
        fee = (pos.entry + price) * pos.qty * 0.0006
        self.equity += pnl - fee
        self._save_equity()
        side = "sell" if pos.side == "long" else "buy"
        try:
            self.client.create_order(symbol, side, pos.qty, "market")
        except Exception as e:
            logger.warning(f"Close order error {symbol}: {e}")
        logger.success(f"CLOSED {symbol} {pos.side} | {reason} @ {price:.4f} | {pos.strategy}")
        self.note(symbol, "CHIUSURA", f"{pos.side} {reason}")
        self.risk.register_close()
        del self.positions[symbol]

    def try_open(self, symbol, df, equity):
        if symbol in self.positions:
            return
        can, reason = self.risk.can_open_position()
        if not can:
            return

        if self.use_desk:
            self._try_open_desk(symbol, df, equity)
            return

        # Legacy first-signal path (USE_TRADER_DESK=0)
        regime = self.regime_detector.detect(df)
        atr = calc_atr(df)
        pool = self.pool_for(regime)

        for strat in pool:
            sig = strat.generate_signal(df)
            if sig.side == "flat" or not sig.entry_price or not sig.stop_loss:
                continue

            dist = abs(sig.entry_price - sig.stop_loss)
            min_dist = atr * 1.2
            if dist < min_dist:
                dist = min_dist
                sig.stop_loss = (
                    sig.entry_price - dist if sig.side == "long" else sig.entry_price + dist
                )

            qty = self.risk.calculate_position_size(equity, sig.entry_price, sig.stop_loss, self.leverage)
            if qty <= 0:
                continue

            allowed, why = self.sentiment.allows(symbol, sig.side)
            if not allowed:
                logger.info(f"{symbol} skip {sig.side}: {why}")
                self.note_once(symbol, "VETO", f"{sig.side}: {why}")
                continue

            side = "buy" if sig.side == "long" else "sell"
            try:
                self.client.create_order(symbol, side, qty, "market")
                self.client.set_leverage(symbol, self.leverage)
            except Exception as e:
                logger.warning(f"Open error {symbol}: {e}")
                continue

            tp = sig.take_profit or (
                sig.entry_price + 4 * atr if sig.side == "long" else sig.entry_price - 4 * atr
            )
            self.positions[symbol] = Position(
                sig.side, sig.entry_price, qty, sig.stop_loss, tp, strat.name, regime.value
            )
            self.risk.register_open()
            self.note(symbol, "APERTURA", f"{sig.side} {strat.name}")
            logger.success(
                f"OPENED {symbol} {sig.side.upper()} | qty={qty:.4f} | SL={sig.stop_loss:.4f} | "
                f"{strat.name} | regime={regime.value} | lev={self.leverage}x"
            )
            break

    def _try_open_desk(self, symbol, df, equity):
        """Chief aggregation: specialists → TradeDecision (paper defaults)."""
        peak_block = self._peak_blocks(equity)
        decision = self.desk.decide(
            symbol,
            df,
            equity,
            peak_blocked=peak_block,
            force_stale=self._stale(df),
            refresh_sentiment=False,  # refreshed once per loop in run_once
            allow_open=True,
        )
        if decision.action != "open" or decision.side == "flat" or decision.size <= 0:
            if "sentiment_veto" in (decision.reason or ""):
                self.note_once(symbol, "VETO", decision.reason)
                logger.info(f"{symbol} desk veto: {decision.reason}")
            return

        side = "buy" if decision.side == "long" else "sell"
        try:
            self.client.create_order(symbol, side, decision.size, "market")
            self.client.set_leverage(symbol, self.leverage)
        except Exception as e:
            logger.warning(f"Open error {symbol}: {e}")
            return

        regime = (decision.opinions.get("data").features or {}).get("regime", "unknown") if decision.opinions.get("data") else "unknown"
        self.positions[symbol] = Position(
            decision.side,
            decision.entry_price,
            decision.size,
            decision.stop_loss,
            decision.take_profit or decision.entry_price,
            "trader_desk",
            str(regime),
        )
        self.risk.register_open()
        self.note(symbol, "APERTURA", f"{decision.side} desk")
        logger.success(
            f"OPENED {symbol} {decision.side.upper()} | qty={decision.size:.4f} | "
            f"SL={decision.stop_loss:.4f} | trader_desk | regime={regime} | "
            f"lev={self.leverage}x | {decision.reason}"
        )

    def _stale(self, df) -> bool:
        last = df["timestamp"].iloc[-1]
        if getattr(last, "tzinfo", None) is None:
            last = last.tz_localize("UTC")
        return pd.Timestamp.now(tz="UTC") - last > pd.Timedelta(hours=36)

    def _peak_blocks(self, equity: float) -> bool:
        if self.peak_dd_halt <= 0:
            return False
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity <= 0:
            return False
        return (equity - self.peak_equity) / self.peak_equity <= -self.peak_dd_halt

    def run_once(self):
        equity = self.get_equity()
        self.risk.reset_daily_if_needed(equity)
        self.risk.update_daily_pnl(equity)
        self.sentiment.refresh_if_stale()
        phone_pause = self.is_paused()
        peak_block = self._peak_blocks(equity)
        if self.risk.paused:
            self.note_once("*", "HALT", self.risk.pause_reason or "perdita giornaliera")
        if peak_block:
            self.note_once("*", "HALT", "drawdown dal picco: nuove entrate ferme")

        for symbol in self.symbols:
            try:
                df = self._bars(symbol)
                if df is None or len(df) < 60:
                    continue

                if symbol in self.positions:
                    self.manage_exit(symbol, df)
                    continue
                if phone_pause or self.risk.paused or peak_block:
                    continue
                if self._stale(df):
                    self.note_once(symbol, "DATI", "candela troppo vecchia, nessuna entrata")
                    continue
                self.try_open(symbol, df, equity)
            except Exception as e:
                logger.exception(f"{symbol}: {e}")

    def run(self, interval=60):
        try:
            serve(self)
            logger.info(f"Pagina telefono sulla porta {os.getenv('DASHBOARD_PORT', '8501')}")
        except OSError as exc:
            logger.warning(f"Pagina telefono non avviata: {exc}")
        if self.is_paused():
            self.note_once("*", "PAUSA", "nuove entrate ferme, le uscite restano attive")
        logger.info("Loop started — regime-aware + ATR trail + full compound")
        while True:
            try:
                self.run_once()
            except Exception as e:
                logger.exception(str(e))
            time.sleep(interval)


if __name__ == "__main__":
    GrockBot().run()
