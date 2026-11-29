"""Read candles the other bot already saved. Never writes into that tree.

Accepted layouts (read-only), any of them, searched under DATA_DIR:

- perp_BTCUSDT_1D.json          research archive of the Bitget bot
- candles_BTCUSDT_1D.json
- BTCUSDT_1D.json
- a list of objects: ts, open, high, low, close, base_volume, quote_volume

Public Bitget history is used only to fill days the local files do not have,
and that fill is stored under STATE_DIR, not next to the other bot's files.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

DAY_MS = 86_400_000
BITGET_HISTORY = "https://api.bitget.com/api/v2/mix/market/history-candles"


def to_bitget_symbol(symbol: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(":USDT"):
        s = s.split(":")[0]
    s = s.replace("-SWAP", "").replace("-", "").replace("/", "")
    if s.endswith("USDTUSDT"):
        s = s[: -4]
    return s


def _frame_from_records(records: list) -> pd.DataFrame:
    rows = []
    for rec in records:
        if isinstance(rec, dict):
            ts = int(rec.get("ts") or rec.get("timestamp") or rec.get("open_time"))
            rows.append(
                (
                    ts,
                    float(rec["open"]),
                    float(rec["high"]),
                    float(rec["low"]),
                    float(rec["close"]),
                    float(rec.get("base_volume") or rec.get("volume") or 0.0),
                )
            )
        elif isinstance(rec, (list, tuple)) and len(rec) >= 6:
            rows.append((int(rec[0]), float(rec[1]), float(rec[2]), float(rec[3]), float(rec[4]), float(rec[5])))
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_localize(None)
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _candidate_files(data_dir: Path, bitget_symbol: str) -> list[Path]:
    names = (
        f"perp_{bitget_symbol}_1D.json",
        f"perp_{bitget_symbol}_1d.json",
        f"candles_{bitget_symbol}_1D.json",
        f"candles_{bitget_symbol}_1d.json",
        f"{bitget_symbol}_1D.json",
        f"{bitget_symbol}_1d.json",
    )
    found: list[Path] = []
    if not data_dir.is_dir():
        return found
    for name in names:
        direct = data_dir / name
        if direct.is_file():
            found.append(direct)
    # One shallow walk. The other bot keeps these names in a few known folders.
    for path in data_dir.rglob("*.json"):
        if path.name in names and path not in found:
            found.append(path)
            if len(found) >= 8:
                break
    return found


def load_local(symbol: str, data_dir: str | None) -> pd.DataFrame | None:
    if not data_dir:
        return None
    root = Path(data_dir)
    bitget_symbol = to_bitget_symbol(symbol)
    frames = []
    for path in _candidate_files(root, bitget_symbol):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            payload = payload.get("candles") or payload.get("data") or []
        if not isinstance(payload, list):
            continue
        frame = _frame_from_records(payload)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def fetch_bitget_daily(symbol: str, start_ms: int, pause: float = 0.12) -> pd.DataFrame:
    bitget_symbol = to_bitget_symbol(symbol)
    rows: list = []
    end_time: int | None = None
    for _ in range(40):
        params = {
            "symbol": bitget_symbol,
            "productType": "USDT-FUTURES",
            "granularity": "1D",
            "limit": "200",
        }
        if end_time is not None:
            params["endTime"] = str(end_time)
        last_err = None
        data = None
        for attempt in range(3):
            try:
                resp = requests.get(BITGET_HISTORY, params=params, timeout=20)
                resp.raise_for_status()
                body = resp.json()
                if body.get("code") != "00000":
                    raise RuntimeError(body.get("msg") or body)
                data = body.get("data") or []
                break
            except Exception as exc:  # network blip
                last_err = exc
                time.sleep(0.6 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"Bitget history failed for {bitget_symbol}: {last_err}")
        if not data:
            break
        rows.extend(data)
        oldest = min(int(bar[0]) for bar in data)
        if end_time is not None and oldest >= end_time:
            break
        if oldest <= start_ms or len(data) < 2:
            break
        end_time = oldest - 1
        time.sleep(pause)
    frame = _frame_from_records(rows)
    if frame.empty:
        return frame
    return frame[frame["timestamp"] >= pd.to_datetime(start_ms, unit="ms")].reset_index(drop=True)


def _cache_path(state_dir: str, symbol: str) -> Path:
    path = Path(state_dir) / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{to_bitget_symbol(symbol)}_1D.json"


def _write_cache(path: Path, frame: pd.DataFrame) -> None:
    records = []
    for row in frame.itertuples(index=False):
        records.append(
            {
                "ts": int(pd.Timestamp(row.timestamp).timestamp() * 1000),
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "base_volume": row.volume,
                "quote_volume": row.close * row.volume,
            }
        )
    path.write_text(json.dumps(records))


def load_history(
    symbol: str,
    start_ms: int,
    data_dir: str | None = None,
    state_dir: str | None = None,
    allow_public: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Return (frame, source). source is local, public, or local+public."""
    local = load_local(symbol, data_dir)
    cached = load_local(symbol, str(Path(state_dir) / "cache")) if state_dir else None
    parts = [p for p in (local, cached) if p is not None and not p.empty]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not frame.empty:
        frame = frame.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    have_start = int(frame["timestamp"].iloc[0].timestamp() * 1000) if not frame.empty else None
    source = "local" if local is not None and not local.empty else ("cache" if cached is not None else "none")
    if allow_public and (have_start is None or have_start > start_ms + DAY_MS):
        public = fetch_bitget_daily(symbol, start_ms)
        if not public.empty and state_dir:
            _write_cache(_cache_path(state_dir, symbol), public)
        if frame.empty:
            frame = public
            source = "public-bitget"
        elif not public.empty:
            frame = (
                pd.concat([public, frame], ignore_index=True)
                .drop_duplicates("timestamp")
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            source = "local+public-bitget" if source == "local" else "public-bitget"
    if frame.empty:
        raise RuntimeError(f"No 1D candles for {symbol}. Mount the other bot's data or allow public history.")
    return frame, source
