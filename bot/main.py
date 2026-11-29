"""
Grock — Regime-aware multi-strategy bot

Default strategy path matches families with positive edge in
backtest/results/long_term_core.csv and portfolio_summary.csv:
  Donchian 20/55, SMA 12/50, SMA 8/50, EMA 12/50.

RSI mean reversion and Bollinger breakout are NOT in the default pools
(negative long-term net PnL in the same CSVs). Past backtests do not
guarantee live results — paper mode is the default.
"""

import os, time
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from core.exchange import BitgetClient
from core.regime import RegimeDetector, Regime
from risk.manager import RiskManager, RiskConfig
from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.sma_cross import SMACrossStrategy
from strategies.ema_trend import EMATrendStrategy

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
        # Daily is the validated edge TF in long_term_core.csv
        self.timeframe = os.getenv("TIMEFRAME", "1d")
        # Paper-safe default (3x). leverage_sweep.csv shows returns scale with
        # leverage, but gap/liquidation risk does too — keep low until validated live.
        self.leverage = int(os.getenv("LEVERAGE", 3))
        max_lev = int(os.getenv("MAX_LEVERAGE", 5))
        if self.leverage > max_lev:
            logger.warning(f"LEVERAGE={self.leverage} capped to MAX_LEVERAGE={max_lev}")
            self.leverage = max_lev

        # Adaptive exits (ATR trail + break-even)
        self.atr_mult = float(os.getenv("ATR_TRAIL_MULT", 2.5))
        self.be_atr_mult = float(os.getenv("BE_ATR_MULT", 1.0))

        self.client = BitgetClient(mode=self.mode)
        self.risk = RiskManager(RiskConfig(
            max_risk_per_trade=float(os.getenv("MAX_RISK_PER_TRADE", 0.01)),
            max_daily_loss=float(os.getenv("MAX_DAILY_LOSS", 0.03)),
            max_open_positions=int(os.getenv("MAX_OPEN_POSITIONS", 3)),
            max_leverage=max_lev,
        ))
        self.regime_detector = RegimeDetector()

        # Strategy pools — proven trend-following families only.
        # Priority roughly follows long_term_core edge_score / OOS strength.
        self.trend_pool = [
            DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.15),
            DonchianBreakoutStrategy(55, sl_pct=0.06, tp_pct=0.18),
            SMACrossStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
            SMACrossStrategy(8, 50, sl_pct=0.05, tp_pct=0.12),
            EMATrendStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
        ]
        # Range: still use breakout/cross entries that showed multi-asset edge;
        # do not fall back to RSI mean reversion (negative in long_term_core).
        self.range_pool = [
            DonchianBreakoutStrategy(20, sl_pct=0.05, tp_pct=0.12),
            SMACrossStrategy(12, 50, sl_pct=0.05, tp_pct=0.12),
            SMACrossStrategy(8, 50, sl_pct=0.05, tp_pct=0.12),
        ]
        self.highvol_pool = [
            DonchianBreakoutStrategy(20, sl_pct=0.07, tp_pct=0.14),
            SMACrossStrategy(12, 50, sl_pct=0.06, tp_pct=0.12),
            DonchianBreakoutStrategy(55, sl_pct=0.08, tp_pct=0.16),
        ]

        self.positions = {}  # symbol -> Position
        logger.info(
            f"Grock Regime-Aware | mode={self.mode} lev={self.leverage}x "
            f"ATR_trail={self.atr_mult} symbols={len(self.symbols)} TF={self.timeframe}"
        )

    def pool_for(self, regime):
        if regime in (Regime.TREND_UP, Regime.TREND_DOWN):
            return self.trend_pool
        if regime == Regime.RANGE:
            return self.range_pool
        if regime == Regime.HIGH_VOL:
            return self.highvol_pool
        return self.trend_pool

    def get_equity(self):
        bal = self.client.fetch_balance()
        return float(bal.get("USDT", {}).get("total", 1000))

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
        side = "sell" if pos.side == "long" else "buy"
        try:
            self.client.create_order(symbol, side, pos.qty, "market")
        except Exception as e:
            logger.warning(f"Close order error {symbol}: {e}")
        logger.success(f"CLOSED {symbol} {pos.side} | {reason} @ {price:.4f} | {pos.strategy}")
        self.risk.register_close()
        del self.positions[symbol]

    def try_open(self, symbol, df, equity):
        if symbol in self.positions:
            return
        can, reason = self.risk.can_open_position()
        if not can:
            return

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
            logger.success(
                f"OPENED {symbol} {sig.side.upper()} | qty={qty:.4f} | SL={sig.stop_loss:.4f} | "
                f"{strat.name} | regime={regime.value} | lev={self.leverage}x"
            )
            break

    def run_once(self):
        equity = self.get_equity()
        self.risk.reset_daily_if_needed(equity)
        self.risk.update_daily_pnl(equity)

        for symbol in self.symbols:
            try:
                ohlcv = self.client.fetch_ohlcv(symbol, self.timeframe, limit=120)
                if not ohlcv or len(ohlcv) < 60:
                    continue
                df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

                if symbol in self.positions:
                    self.manage_exit(symbol, df)
                else:
                    self.try_open(symbol, df, equity)
            except Exception as e:
                logger.exception(f"{symbol}: {e}")

    def run(self, interval=60):
        logger.info("Loop started — regime-aware + ATR trail + paper-safe defaults")
        while True:
            try:
                self.run_once()
            except Exception as e:
                logger.exception(str(e))
            time.sleep(interval)


if __name__ == "__main__":
    GrockBot().run()
