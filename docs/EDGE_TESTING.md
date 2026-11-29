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

## Default live path (after sync)

The bot defaults to Donchian / SMA / EMA families that ranked positive in
`backtest/results/long_term_core.csv`. RSI mean reversion and Bollinger are
kept as research modules only — not in the default pools.

See `docs/NEXT_STEPS.md` for walk-forward, regime-filter enforcement, and
fee-aware sizing before any live size increase.

## Prossimi passi consigliati

- Walk-forward optimization
- Out-of-sample testing
- Regime filter (trend vs range) enforced in backtests the same way as live
- Monte Carlo sui trade
- Fee / funding-aware sizing checks
