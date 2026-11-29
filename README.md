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

`GROCK_MARKET_DATA` may point at a **read-only** candle folder from another Bitget
project. Grock never writes into that tree. Do not modify the polymarket- repo.

## Validation scripts / evidence

```bash
python -m backtest.run_walkforward   # walkforward.json — 5×183d, all folds positive in published run
python -m backtest.run_is_oos        # is_oos_report.json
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
