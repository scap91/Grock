"""
Grock Backtest Engine
Simple but solid event-driven backtester for futures strategies.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
logger = None  # optional


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    side: str                    # long / short
    entry_price: float
    exit_price: Optional[float]
    qty: float
    stop_loss: float
    take_profit: float
    pnl: float = 0.0
    pnl_pct: float = 0.0
    reason_entry: str = ""
    reason_exit: str = ""
    strategy: str = ""


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    metrics: Dict = field(default_factory=dict)


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 10000.0,
        risk_per_trade: float = 0.01,
        fee_pct: float = 0.0006,          # Bitget taker ~0.06%
        slippage_pct: float = 0.0002,
    ):
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.fee_pct = fee_pct
        self.slippage_pct = slippage_pct

    def run(self, df: pd.DataFrame, strategy, symbol: str = "BTC") -> BacktestResult:
        """
        df must have columns: timestamp, open, high, low, close, volume
        strategy must implement generate_signal(df_slice) -> Signal
        """
        capital = self.initial_capital
        equity = [capital]
        equity_times = [df["timestamp"].iloc[0]]
        trades: List[Trade] = []
        position: Optional[Trade] = None

        # We need enough history for indicators
        min_bars = 50

        for i in range(min_bars, len(df)):
            window = df.iloc[: i + 1].copy()
            current = df.iloc[i]
            price = current["close"]
            high = current["high"]
            low = current["low"]
            ts = current["timestamp"]

            # --- Manage open position (SL / TP) ---
            if position is not None:
                exit_price = None
                reason = ""

                if position.side == "long":
                    if low <= position.stop_loss:
                        exit_price = position.stop_loss
                        reason = "Stop Loss"
                    elif high >= position.take_profit:
                        exit_price = position.take_profit
                        reason = "Take Profit"
                else:  # short
                    if high >= position.stop_loss:
                        exit_price = position.stop_loss
                        reason = "Stop Loss"
                    elif low <= position.take_profit:
                        exit_price = position.take_profit
                        reason = "Take Profit"

                if exit_price is not None:
                    # Apply slippage + fees
                    if position.side == "long":
                        exit_price *= (1 - self.slippage_pct)
                        pnl = (exit_price - position.entry_price) * position.qty
                    else:
                        exit_price *= (1 + self.slippage_pct)
                        pnl = (position.entry_price - exit_price) * position.qty

                    fees = (position.entry_price + exit_price) * position.qty * self.fee_pct
                    pnl -= fees

                    position.exit_time = ts
                    position.exit_price = exit_price
                    position.pnl = pnl
                    position.pnl_pct = pnl / (position.entry_price * position.qty)
                    position.reason_exit = reason
                    trades.append(position)

                    capital += pnl
                    position = None

            # --- Generate new signal only if flat ---
            if position is None:
                signal = strategy.generate_signal(window)

                if signal.side in ("long", "short") and signal.entry_price and signal.stop_loss:
                    # Position sizing by risk
                    risk_amount = capital * self.risk_per_trade
                    sl_distance = abs(signal.entry_price - signal.stop_loss)
                    if sl_distance <= 0:
                        continue
                    qty = risk_amount / sl_distance

                    # Slippage on entry
                    entry = signal.entry_price
                    if signal.side == "long":
                        entry *= (1 + self.slippage_pct)
                    else:
                        entry *= (1 - self.slippage_pct)

                    position = Trade(
                        entry_time=ts,
                        exit_time=None,
                        side=signal.side,
                        entry_price=entry,
                        exit_price=None,
                        qty=qty,
                        stop_loss=signal.stop_loss,
                        take_profit=signal.take_profit or (entry * (1.03 if signal.side == "long" else 0.97)),
                        reason_entry=signal.reason,
                        strategy=strategy.name,
                    )

            equity.append(capital + (self._unrealized(position, price) if position else 0))
            equity_times.append(ts)

        # Close any remaining position at last price
        if position is not None:
            last_price = df["close"].iloc[-1]
            if position.side == "long":
                pnl = (last_price - position.entry_price) * position.qty
            else:
                pnl = (position.entry_price - last_price) * position.qty
            fees = (position.entry_price + last_price) * position.qty * self.fee_pct
            pnl -= fees
            position.exit_time = df["timestamp"].iloc[-1]
            position.exit_price = last_price
            position.pnl = pnl
            position.pnl_pct = pnl / (position.entry_price * position.qty)
            position.reason_exit = "End of data"
            trades.append(position)
            capital += pnl

        equity_curve = pd.Series(equity, index=pd.to_datetime(equity_times))
        metrics = self._compute_metrics(trades, equity_curve)

        return BacktestResult(trades=trades, equity_curve=equity_curve, metrics=metrics)

    def _unrealized(self, position: Trade, price: float) -> float:
        if position.side == "long":
            return (price - position.entry_price) * position.qty
        return (position.entry_price - price) * position.qty

    def _compute_metrics(self, trades: List[Trade], equity: pd.Series) -> Dict:
        if not trades:
            return {
                "total_trades": 0,
                "net_profit": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "expectancy": 0.0,
                "max_drawdown": 0.0,
                "sharpe": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "edge_score": 0.0,
            }

        pnls = np.array([t.pnl for t in trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        total_trades = len(trades)
        net_profit = float(pnls.sum())
        win_rate = len(wins) / total_trades if total_trades > 0 else 0.0

        gross_profit = wins.sum() if len(wins) else 0.0
        gross_loss = abs(losses.sum()) if len(losses) else 1e-9
        profit_factor = gross_profit / gross_loss

        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(losses.mean()) if len(losses) else 0.0
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        # Max Drawdown
        peak = equity.cummax()
        dd = (equity - peak) / peak
        max_drawdown = float(dd.min())

        # Simple Sharpe (assuming daily-ish returns)
        returns = equity.pct_change().dropna()
        sharpe = float(returns.mean() / returns.std() * np.sqrt(365 * 24)) if returns.std() > 0 else 0.0

        # Edge Score (custom composite)
        # Higher is better. Penalizes high drawdown and low trade count.
        edge_score = 0.0
        if total_trades >= 20:
            edge_score = (
                profit_factor * 0.35
                + win_rate * 0.20
                + (expectancy / self.initial_capital * 100) * 0.25
                + max(0, sharpe) * 0.10
                - abs(max_drawdown) * 0.10
            )
            edge_score = max(0.0, edge_score)

        return {
            "total_trades": total_trades,
            "net_profit": round(net_profit, 2),
            "win_rate": round(win_rate * 100, 2),
            "profit_factor": round(profit_factor, 3),
            "expectancy": round(expectancy, 2),
            "max_drawdown": round(max_drawdown * 100, 2),
            "sharpe": round(sharpe, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "edge_score": round(edge_score, 3),
        }
