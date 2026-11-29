# Grock

**Bitget Crypto Futures Trading Bot** — research / educational software with included historical backtests.

Multi-strategy • Regime detection • Risk Manager • Paper mode by default • Docker + phone dashboard

Past backtests do **not** guarantee future results. Cryptocurrency futures trading involves substantial risk of loss.

---

## Backtest evidence that drives defaults

Source CSVs/JSON under `backtest/results/` (`long_term_core.csv`, `portfolio_summary.csv`, plus walk-forward / IS-OOS / regime / compound / cross reports).

### Full-history top strategies (`long_term_core.csv`)

| Strategy | Trades | Net PnL | Win Rate | Profit Factor | Max DD | Edge |
|----------|--------|---------|----------|---------------|--------|------|
| SMA Cross 12/50 | 44 | +1491 | 45.5% | 1.56 | -5.9% | 1.014 |
| Donchian 55 | 54 | +1330 | 37.0% | 1.35 | -7.6% | 0.846 |
| SMA Cross 8/50 | 44 | +825 | 40.9% | 1.30 | -6.6% | 0.750 |
| EMA 12/50 | 35 | +551 | 40.0% | 1.25 | -6.4% | 0.693 |
| Donchian 20 | 100 | +1131 | 34.0% | 1.16 | -10.1% | 0.654 |

Losing / weak families **not** in the default live path: RSI mean reversion, Bollinger breakout. MACD barely flat — research-only.

**Active strategies in the bot** (priority order):
1. Donchian Breakout 20
2. Donchian Breakout 55
3. SMA Cross 12/50
4. SMA Cross 8/50
5. EMA Trend 12/50

---

## Quick Start

```bash
git clone https://github.com/scap91/Grock.git
cd Grock
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp config/.env.example config/.env

# Paper trading (default) — also serves phone page on :8501
python -m bot.main

# Or Docker Desktop
docker compose up -d --build

# Optional IS/OOS backtest profile
docker compose --profile backtest run --rm backtest
```

`GROCK_MARKET_DATA` can point at a **read-only** candle folder from another Bitget project (`perp_*_1D.json` / `candles_*_1D.json`). Grock never writes into that tree.

Phone UI: `http://<host>:8501` — pause stops new entries; exits stay active. Live orders need `MODE=live` and `LIVE_CONFIRM=YES`.

---

## Risk Manager (paper-safe defaults)

Aligned across `config/settings.yaml`, `config/.env.example`, `bot/main.py`, and `docker-compose.yml`:

- Paper balance: **1000 USDT**
- Max risk per trade: **1%**
- Max daily loss: **3%** → auto pause
- Max open positions: **3**
- Default leverage: **3x** (cap **5x**)
- Primary timeframe: **1d**
- Peak drawdown halt: **25%** from equity peak (`PEAK_DD_HALT`) — new entries stop; exits continue
- Optional X sentiment veto when `XAI_API_KEY` is set

Higher leverage scaled nominal returns in `leverage_sweep.csv` but also amplifies gap/liquidation risk — keep paper defaults conservative.

---

## Validation scripts

```bash
python -m backtest.run_walkforward   # → walkforward.json
python -m backtest.run_regime_screen # → regime_screen.json
python -m backtest.run_is_oos        # → is_oos_report.json
python -m backtest.run_compound      # → compound.json
python -m backtest.run_cross         # → cross.json (external public rules, not Grock defaults)
python -m backtest.run_oos_poly      # → oos_poly.json (sizing comparison only; does not use other repos)
```

See `docs/NEXT_STEPS.md` and `docs/EDGE_TESTING.md`.

---

## Project Structure

```
Grock/
├── bot/main.py                 # Regime pools + phone server + paper state
├── core/                       # exchange, regime, market_data, x_sentiment
├── risk/manager.py
├── strategies/                 # Implementations (RSI kept as research module)
├── backtest/                   # walk-forward, IS/OOS, regime, compound, cross
│   └── results/                # CSV + JSON reports (no large .pkl in git)
├── dashboard/                  # streamlit app + phone_server
├── Dockerfile / docker-compose.yml
├── docs/
└── config/
```

---

## Disclaimer

Educational / research software.  
Past performance (including these backtests) does not guarantee future results.  
Cryptocurrency futures trading involves substantial risk of loss.
