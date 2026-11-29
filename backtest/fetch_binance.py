"""
Fetch OHLCV - tries Bitget first (works), fallback notes for Binance
"""

import requests
import pandas as pd


def fetch_bitget_ohlcv(symbol: str = "BTCUSDT", granularity: str = "15m", limit: int = 1000) -> pd.DataFrame:
    """
    Bitget USDT-M Futures public candles
    granularity: 1m, 5m, 15m, 30m, 1H, 4H, 1D
    """
    url = "https://api.bitget.com/api/v2/mix/market/candles"
    params = {
        "symbol": symbol,
        "productType": "USDT-FUTURES",
        "granularity": granularity,
        "limit": str(min(limit, 1000))
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if data.get("code") != "00000":
        raise RuntimeError(f"Bitget error: {data}")

    rows = data["data"]
    # Bitget returns: [ts, open, high, low, close, volume, quoteVolume]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "quote_volume"])
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Fetched {len(df)} candles | {symbol} {granularity} (Bitget) | "
          f"from {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
    return df


def fetch_binance_ohlcv(symbol: str = "BTCUSDT", interval: str = "15m", limit: int = 1000) -> pd.DataFrame:
    """Alias - uses Bitget because Binance is geo-blocked in this environment"""
    gran_map = {"15m": "15m", "5m": "5m", "1h": "1H", "4h": "4H", "1d": "1D"}
    gran = gran_map.get(interval, "15m")
    return fetch_bitget_ohlcv(symbol, gran, limit)


if __name__ == "__main__":
    df = fetch_binance_ohlcv("BTCUSDT", "15m", 500)
    print(df.tail())
    print(f"\nLast close: {df['close'].iloc[-1]}")
