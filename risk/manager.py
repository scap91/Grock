"""
Grock Risk Manager
Professional position sizing + circuit breakers
"""

from dataclasses import dataclass
from loguru import logger
import time


@dataclass
class RiskConfig:
    max_risk_per_trade: float = 0.01      # 1%
    max_daily_loss: float = 0.03          # 3%
    max_open_positions: int = 3
    max_leverage: int = 5
    default_sl_pct: float = 0.015         # 1.5%


class RiskManager:
    def __init__(self, config: RiskConfig = None):
        self.config = config or RiskConfig()
        self.daily_start_equity = None
        self.daily_pnl = 0.0
        self.open_positions = 0
        self.paused = False
        self.pause_reason = None
        self.last_reset_day = None

    def reset_daily_if_needed(self, current_equity: float):
        today = time.strftime("%Y-%m-%d")
        if self.last_reset_day != today:
            self.daily_start_equity = current_equity
            self.daily_pnl = 0.0
            self.paused = False
            self.pause_reason = None
            self.last_reset_day = today
            logger.info(f"Daily risk reset. Starting equity: {current_equity:.2f}")

    def update_daily_pnl(self, current_equity: float):
        if self.daily_start_equity is None:
            self.daily_start_equity = current_equity
        self.daily_pnl = current_equity - self.daily_start_equity

        # Circuit breaker
        if self.daily_start_equity > 0:
            daily_loss_pct = abs(min(0, self.daily_pnl)) / self.daily_start_equity
            if daily_loss_pct >= self.config.max_daily_loss:
                self.paused = True
                self.pause_reason = f"Daily loss limit hit ({daily_loss_pct*100:.2f}%)"
                logger.warning(self.pause_reason)

    def can_open_position(self) -> tuple[bool, str]:
        if self.paused:
            return False, self.pause_reason or "Bot paused"
        if self.open_positions >= self.config.max_open_positions:
            return False, f"Max open positions reached ({self.config.max_open_positions})"
        return True, "OK"

    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_loss_price: float,
        leverage: int = 1,
    ) -> float:
        """
        Position size based on risk percentage and stop-loss distance.
        Returns quantity in base asset (or contracts).
        """
        risk_amount = equity * self.config.max_risk_per_trade

        # Distance to stop loss in %
        sl_distance_pct = abs(entry_price - stop_loss_price) / entry_price
        if sl_distance_pct <= 0:
            sl_distance_pct = self.config.default_sl_pct

        # Position value that risks only risk_amount
        position_value = risk_amount / sl_distance_pct

        # Apply leverage limit
        max_position_value = equity * min(leverage, self.config.max_leverage)
        position_value = min(position_value, max_position_value)

        quantity = position_value / entry_price
        return round(quantity, 6)

    def register_open(self):
        self.open_positions += 1

    def register_close(self):
        self.open_positions = max(0, self.open_positions - 1)

    def get_status(self) -> dict:
        return {
            "paused": self.paused,
            "pause_reason": self.pause_reason,
            "open_positions": self.open_positions,
            "daily_pnl": self.daily_pnl,
            "max_risk_per_trade": self.config.max_risk_per_trade,
            "max_daily_loss": self.config.max_daily_loss,
        }
