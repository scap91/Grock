"""
Fetch multi-year OHLCV from OKX (public, no key)
Supports pagination for long history.
"""

import requests
import pandas as pd
import time
from datetime import datetime


def fetch_okx_history(
    inst_id: str = "BTC-USDT-SWAP",
    bar: str = "1D",
    max_candles: int = 2000,
    pause: float = 0.15,
) -> pd.DataFrame:
    """
    Paginate backwards to collect historical candles.
    bar: 1m, 5m, 15m, 1H, 4H, 1D, 1W
    """
    url = "https://www.okx.com/api/v5/market/history-candles"
    all_rows = []
    after = None  # older than this timestamp

    while len(all_rows) < max_candles:
        params = {
            "instId": inst_id,
            "bar": bar,
            "limit": "100",
        }
        if after:
            params["after"] = str(after)

        for attempt in range(3):
            try:
                r = requests.get(url, params=params, timeout=15)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(1)

        if data.get("code") != "0" or not data.get("data"):
            print(f"Stop: {data.get('msg', data)}")
            break

        batch = data["data"]
        all_rows.extend(batch)

        # OKX returns newest first. after = oldest ts in this batch to go further back
        oldest_ts = int(batch[-1][0])
        after = oldest_ts

        print(f"  Collected {len(all_rows)} candles... oldest so far: {datetime.utcfromtimestamp(oldest_ts/1000).date()}")

        if len(batch) < 100:
            break
        time.sleep(pause)

    if not all_rows:
        raise RuntimeError("No data received from OKX")

    # columns: ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm
    df = pd.DataFrame(all_rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "volCcy", "volCcyQuote", "confirm"
    ])
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    print(f"\nFinal: {len(df)} candles | {df['timestamp'].iloc[0].date()} → {df['timestamp'].iloc[-1].date()}")
    print(f"Last close: {df['close'].iloc[-1]}")
    return df


if __name__ == "__main__":
    # Daily first for speed & long history
    df = fetch_okx_history(bar="1D", max_candles=2000)
    print(df.tail())
