"""
Bitget Exchange Client (via CCXT)
Supports paper mode and live mode.
"""

import os
import ccxt
from loguru import logger
from dotenv import load_dotenv

load_dotenv("config/.env")


class BitgetClient:
    def __init__(self, mode: str = "paper"):
        self.mode = mode
        self.exchange = None
        self._init_exchange()

    def _init_exchange(self):
        config = {
            "enableRateLimit": True,
            "options": {
                "defaultType": "swap",  # USDT-M perpetual
            },
        }

        if self.mode == "live":
            api_key = os.getenv("BITGET_API_KEY")
            secret = os.getenv("BITGET_API_SECRET")
            password = os.getenv("BITGET_PASSPHRASE")

            if not all([api_key, secret, password]):
                raise ValueError("Missing Bitget API credentials for live mode")

            config.update({
                "apiKey": api_key,
                "secret": secret,
                "password": password,
            })
            logger.info("Bitget client initialized in LIVE mode")
        else:
            logger.info("Bitget client initialized in PAPER mode")

        self.exchange = ccxt.bitget(config)

    def fetch_ohlcv(self, symbol: str, timeframe: str = "15m", limit: int = 200):
        return self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    def fetch_ticker(self, symbol: str):
        return self.exchange.fetch_ticker(symbol)

    def fetch_balance(self):
        if self.mode == "paper":
            return {"USDT": {"free": float(os.getenv("PAPER_BALANCE", 1000)), "total": float(os.getenv("PAPER_BALANCE", 1000))}}
        return self.exchange.fetch_balance()

    def set_leverage(self, symbol: str, leverage: int):
        if self.mode == "live":
            try:
                self.exchange.set_leverage(leverage, symbol)
                logger.info(f"Leverage set to {leverage}x on {symbol}")
            except Exception as e:
                logger.warning(f"Could not set leverage: {e}")

    def create_order(self, symbol: str, side: str, amount: float, order_type: str = "market", price: float = None, params: dict = None):
        if self.mode == "paper":
            logger.info(f"[PAPER] {side.upper()} {amount} {symbol} @ {order_type}")
            return {
                "id": f"paper_{side}_{symbol}",
                "symbol": symbol,
                "side": side,
                "amount": amount,
                "type": order_type,
                "status": "closed",
                "price": price,
            }

        if os.getenv("LIVE_CONFIRM", "") != "YES":
            raise RuntimeError("Live bloccato: serve LIVE_CONFIRM=YES, il paper resta il default")

        return self.exchange.create_order(
            symbol=symbol,
            type=order_type,
            side=side,
            amount=amount,
            price=price,
            params=params or {},
        )

    def fetch_positions(self, symbols=None):
        if self.mode == "paper":
            return []
        return self.exchange.fetch_positions(symbols)
