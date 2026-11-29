# Grock

Bot futures Bitget in **paper** by default. Configuration frozen in `bot/main.py`
after walk-forward / IS-OOS work: daily bars, six markets, regime pools, ATR trail,
1% risk per trade. Live orders need `MODE=live` **and** `LIVE_CONFIRM=YES`.

Educational / research software. Past backtests do **not** guarantee future results.

## Paper start balance

- **`PAPER_BALANCE=1000` USDT** (user preference in `.env.example` / Docker).
- Published walk-forward and IS/OOS reports used **10 000** start equity — scale
  expectations; the rule book is the same.

## Regime pools (Grok walk-forward freeze)

| Regime | Pool |
|--------|------|
| Trend up/down | Donchian 20, Donchian 55, EMA 12/50, SMA 8/50 |
| Range | RSI 14 (30/70), RSI 10 (25/75), Donchian 20 |
| High vol | Donchian 20, SMA 12/50 |

A regime-screen “best per regime” book beat in-sample but **lost OOS** vs this
book → pools were **not** changed. See `backtest/results/regime_screen.json`.

## Risk / exits (same freeze)

- Risk **1%** of equity if stop hits; daily pause at **−3%**
- Max **6** open positions
- Leverage **7×** = notional ceiling (not a size multiplier); `MAX_LEVERAGE=10`
- ATR trail 2.5, break-even at 1 ATR
- `PEAK_DD_HALT=0.25` (new entries stop; exits continue)
- Stale bars (>36h) block entries
- Optional X sentiment veto when `XAI_API_KEY` is set (not in historical backtests)

## Trader Desk

Deterministic in-process specialists (Python modules — **not** cloud LLM calls per
bar) emit `Opinion` objects; a **Chief** aggregates them with `RiskManager` into a
single `TradeDecision`. Same path for paper and multi-year backtests.

| Specialist | Module | Output |
|-----------|--------|--------|
| Data Analyst | `agents/data_analyst.py` | Regime, ATR/vol, data quality (`side_bias=n/a`) |
| Long Decider | `agents/long_decider.py` | `P(long)` from strategy votes |
| Short Decider | `agents/short_decider.py` | `P(short)` |
| Neutral Decider | `agents/neutral_decider.py` | `P(flat)` (chop, disagreement, stale) |
| X Sentiment Researcher | `agents/sentiment_researcher.py` | Opinion from X via `core.x_sentiment` |
| Chief | `agents/chief.py` | Hard gates + scores → open/hold/close |

Existing Donchian / EMA / SMA / RSI strategies are **vote inputs**, not the boss.
Paper default: `PAPER_BALANCE=1000`. Toggle: `USE_TRADER_DESK=1` (default).

**X sentiment:** without `XAI_API_KEY`, the researcher returns a neutral Opinion with
reason `sentiment_unavailable` (**fail-open** for research/IS-OOS so replays run).
When a live score is present and strongly contrary, Chief may **veto** or **size-cap**.
No secrets in repo — placeholders only in `config/.env.example`.

Chief defaults (`theta=0.14`, `w_neutral=0.72`) are **IS-calibrated**; freeze before OOS.

```bash
# Desk IS 4.5y + OOS 1y (uses DATA_DIR cache and/or Bitget public fill)
python -m backtest.run_desk_is_oos

# IS-only threshold sweep (holds OOS out)
python -m backtest.calibrate_desk_is

# Smoke (synthetic bars, no network)
python -m backtest.run_desk_is_oos --smoke
```

## Quick start

```bash
cp config/.env.example config/.env
# PAPER_BALANCE=1000 already set; leave API keys empty for paper

docker compose up -d --build
# Phone page: http://<host>:8501

# Or without Docker
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m bot.main
```

`GROCK_MARKET_DATA` / `DATA_DIR` may point at a **read-only** candle folder from another Bitget
project. Grock never writes into that tree. Do not modify the polymarket- repo.

## Validation scripts / evidence

```bash
python -m backtest.run_walkforward   # walkforward.json — 5×183d, all folds positive in published run
python -m backtest.run_is_oos        # is_oos_report.json
python -m backtest.run_desk_is_oos   # desk_is_oos_report.json (Trader Desk)
python -m backtest.run_regime_screen # regime_screen.json
python -m backtest.run_compound      # compound.json
python -m backtest.run_cross         # cross.json
python -m backtest.run_oos_poly      # oos_poly.json (sizing comparison only)
```

JSON reports are under `backtest/results/` (no large `*.pkl` in git).

## Live

Real orders only with `MODE=live` and `LIVE_CONFIRM=YES`. Without that confirmation
the exchange client refuses the order. Paper remains the default.

## Disclaimer

Ricerca. I backtest non sono una promessa di guadagno. I futures possono perdere il capitale.
