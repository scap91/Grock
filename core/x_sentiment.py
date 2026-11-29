"""Crowd sentiment on X, via the xAI responses API (x_search).

One call covers every symbol. The result is cached for hours: a daily book
does not need a search on every loop. Without XAI_API_KEY the filter stays
off and entries are not blocked.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BLOCK = 0.4
SYMBOLS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "AVAX")
PROMPT = (
    "Search X once for posts from the last 2 days about BTC, ETH, SOL, XRP, DOGE and AVAX. "
    "Reply with JSON only, no markdown: "
    '{"items":[{"symbol":"BTC","score":0.0,"bias":"flat","note":""}]}. '
    "score is crowd sentiment from -1 (fear, sell) to 1 (greed, buy). "
    "bias is long if score>0.35, short if score<-0.35, else flat. "
    "note is one Italian sentence. Include all six symbols and no others."
)


def coin_of(symbol: str) -> str:
    s = symbol.upper().split(":")[0].split("/")[0].replace("-USDT", "").replace("USDT", "")
    return s


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON in sentiment response")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("sentiment JSON has no items")
    return data


def _output_text(payload: dict) -> str:
    chunks = []
    for block in payload.get("output") or []:
        if block.get("type") != "message":
            continue
        for part in block.get("content") or []:
            if part.get("type") in ("output_text", "text") and part.get("text"):
                chunks.append(part["text"])
    if not chunks:
        raise ValueError("empty sentiment response")
    return "\n".join(chunks)


class XSentiment:
    def __init__(self, state_dir: str, ttl_s: int | None = None):
        self.path = Path(state_dir) / "x_sentiment.json"
        hours = float(os.getenv("X_SENTIMENT_TTL_H", "6"))
        self.ttl_s = ttl_s if ttl_s is not None else int(hours * 3600)
        self.enabled = os.getenv("X_SENTIMENT", "1") != "0"
        self._cache = self._read()
        self._next_try = 0.0

    def _read(self) -> dict | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def refresh_if_stale(self) -> None:
        if not self.enabled:
            return
        now = time.time()
        fresh = self._cache and now - float(self._cache.get("fetched_at_unix") or 0) < self.ttl_s
        if fresh or now < self._next_try:
            return
        key = os.getenv("XAI_API_KEY", "").strip()
        if not key:
            self._cache = {"items": [], "error": "no key", "fetched_at_unix": now}
            return
        try:
            self._cache = self._fetch(key)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._cache, ensure_ascii=False))
        except Exception as exc:
            self._next_try = now + 1800
            self._cache = {"items": [], "error": str(exc)[:180], "fetched_at_unix": now}

    def _fetch(self, key: str) -> dict:
        body = {
            "model": os.getenv("XAI_MODEL", "grok-4.5"),
            "input": [{"role": "user", "content": PROMPT}],
            "tools": [{"type": "x_search"}],
            "max_output_tokens": 700,
            "max_tool_calls": 2,
        }
        req = urllib.request.Request(
            "https://api.x.ai/v1/responses",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:200].decode("utf-8", "replace")
            raise RuntimeError(f"xAI {exc.code}: {detail}") from exc
        parsed = _extract_json(_output_text(payload))
        items = []
        for row in parsed["items"]:
            symbol = str(row.get("symbol", "")).upper()
            if symbol not in SYMBOLS:
                continue
            score = float(row["score"])
            score = max(-1.0, min(1.0, score))
            items.append(
                {
                    "symbol": symbol,
                    "score": round(score, 2),
                    "bias": row.get("bias") if row.get("bias") in ("long", "short", "flat") else _bias(score),
                    "note": str(row.get("note") or "")[:240],
                }
            )
        if len(items) < 4:
            raise RuntimeError("sentiment response missing symbols")
        return {"items": items, "fetched_at_unix": time.time(), "error": None}

    def allows(self, symbol: str, side: str) -> tuple[bool, str]:
        """False only when the crowd strongly disagrees with the entry side."""
        if not self.enabled or not self._cache:
            return True, ""
        coin = coin_of(symbol)
        row = next((item for item in self._cache.get("items") or [] if item.get("symbol") == coin), None)
        if not row:
            return True, ""
        score = float(row["score"])
        if side == "long" and score <= -BLOCK:
            return False, f"X {coin} {score:+.2f} contro un long"
        if side == "short" and score >= BLOCK:
            return False, f"X {coin} {score:+.2f} contro uno short"
        return True, f"X {coin} {score:+.2f}"


def _bias(score: float) -> str:
    if score > 0.35:
        return "long"
    if score < -0.35:
        return "short"
    return "flat"
