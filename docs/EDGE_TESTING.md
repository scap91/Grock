# Grock – Strategy Edge Testing

## Come funziona

1. **Backtest Engine** (`backtest/engine.py`)
   - Simula trade reali con fee + slippage
   - Position sizing basato sul rischio (% equity)
   - Gestione automatica SL / TP

2. **Optimizer** (`backtest/optimizer.py`)
   - Grid search su parametri delle strategie
   - Calcola metriche chiave:
     - Win Rate
     - Profit Factor
     - Expectancy
     - Max Drawdown
     - Sharpe
     - **Edge Score** (composito)

3. **Ranking**
   - Filtra strategie con troppo pochi trade (< 25 di default)
   - Ordina per Edge Score
   - Salva ranking completo in CSV

## Come lanciare l’ottimizzazione

```bash
cd Grock
source venv/bin/activate
python -m backtest.run_optimization
```

Lo script:
- Scarica dati reali da Bitget (pubblici)
- Testa centinaia di combinazioni
- Stampa la classifica
- Salva `backtest/results/strategy_ranking.csv`

## Edge Score

Formula semplificata (pesi):

```
Edge Score =
  0.35 * Profit Factor
+ 0.20 * Win Rate
+ 0.25 * Expectancy (normalizzata)
+ 0.10 * Sharpe
- 0.10 * |Max Drawdown|
```

Solo strategie con abbastanza trade vengono considerate.

## Prossimi passi consigliati

- Walk-forward optimization
- Out-of-sample testing
- Regime filter (trend vs range)
- Monte Carlo sui trade
- Integrazione automatica delle top strategie nel bot live


## Newer validation entrypoints

- `python -m backtest.run_walkforward` → `backtest/results/walkforward.json`
- `python -m backtest.run_regime_screen` → `regime_screen.json`
- `python -m backtest.run_is_oos` → `is_oos_report.json`
- `python -m backtest.run_compound` / `run_cross` / `run_oos_poly` → matching JSON reports

Default live/paper path follows the Grok freeze (RSI only in the range pool). See `docs/NEXT_STEPS.md`.
