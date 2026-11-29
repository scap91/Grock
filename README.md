# Grock

**Bitget Crypto Futures Trading Bot** — research / educational software with included historical backtests.

Multi-strategy • Regime detection • Risk Manager • Paper mode by default

Past backtests do **not** guarantee future results. Cryptocurrency futures trading involves substantial risk of loss.

---

## Backtest evidence that drives defaults

Source CSVs under `backtest/results/` (BTC daily-style ranking in `long_term_core.csv`; multi-asset in `portfolio_summary.csv`).

### Full-history top strategies (`long_term_core.csv`)

| Strategy | Trades | Net PnL | Win Rate | Profit Factor | Max DD | Edge |
|----------|--------|---------|----------|---------------|--------|------|
| SMA Cross 12/50 | 44 | +1491 | 45.5% | 1.56 | -5.9% | 1.014 |
| Donchian 55 | 54 | +1330 | 37.0% | 1.35 | -7.6% | 0.846 |
| SMA Cross 8/50 | 44 | +825 | 40.9% | 1.30 | -6.6% | 0.750 |
| EMA 12/50 | 35 | +551 | 40.0% | 1.25 | -6.4% | 0.693 |
| Donchian 20 | 100 | +1131 | 34.0% | 1.16 | -10.1% | 0.654 |

Losing / weak families **not** in the default live path: RSI mean reversion, Bollinger breakout (negative net PnL in the same CSV). MACD was barely flat — research-only.

### Out-of-sample snapshot (`long_term_oos_core.csv`, 2025-04 → 2026-11)

| Strategy | Trades | Net PnL | WR | PF | Max DD |
|----------|--------|---------|----|----|--------|
| Donchian 20 | 24 | +919 | 41.7% | 1.63 | -6.4% |
| SMA 8/50 & 12/50 | 13 | +448 | 46% | 1.62 | -5.7% |
| Donchian 55 | 12 | +393 | 42% | 1.54 | -3.2% |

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

# Paper trading (default)
python -m bot.main

# Dashboard
streamlit run dashboard/app.py

# Re-run long-term tests
python backtest/run_long_test.py
```

---

## Risk Manager (paper-safe defaults)

Aligned across `config/settings.yaml`, `config/.env.example`, and `bot/main.py`:

- Max risk per trade: **1%**
- Max daily loss: **3%** → auto pause
- Max open positions: **3**
- Position size from stop-loss distance
- Default leverage: **3x** (cap **5x**)
- Primary timeframe: **1d** (where the included edge was measured)

Higher leverage scaled nominal returns in `leverage_sweep.csv` but also amplifies gap/liquidation risk — keep paper defaults conservative.

---

## Project Structure

```
Grock/
├── bot/main.py                 # Engine with proven-strategy pools
├── core/exchange.py            # Bitget client
├── core/regime.py              # Regime detector
├── risk/manager.py             # Risk Manager
├── strategies/                 # Strategy implementations
├── backtest/
│   ├── engine.py
│   ├── fetch_history.py
│   ├── results/                # Ranking CSVs (no large .pkl caches in git)
│   └── ...
├── dashboard/app.py
├── docs/
└── config/
```

---

## Disclaimer

Educational / research software.  
Past performance (including these backtests) does not guarantee future results.  
Cryptocurrency futures trading involves substantial risk of loss.

See `docs/NEXT_STEPS.md` for suggested validation work before any live size increase.
