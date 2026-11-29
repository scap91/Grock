# Next steps toward more robust profitability checks

This note lists **validation work**, not claimed live edge. Defaults in the bot already prefer families that were positive in the included CSVs (`long_term_core.csv`, `portfolio_summary.csv`). Those results are historical simulations only.

## 1. Walk-forward (not a single in-sample ranking)

Scripts now in-repo: `python -m backtest.run_walkforward` (see `walkforward.json`). Still treat results as historical only.

- Split history into rolling train / test windows (e.g. train 2y → test 6m).
- Re-select or re-rank parameters on train only; record test metrics separately.
- Reject setups that only look good on the full-sample ranking in `long_term_core.csv`.

## 2. Enforce the regime filter in evaluation

Use `python -m backtest.run_regime_screen` and compare to live pools in `bot/main.py`.

- The live bot switches pools by `core/regime.py`, but many CSV rows are single-strategy runs without that filter.
- Re-backtest Donchian / SMA / EMA **with the same regime gating** used in `bot/main.py`.
- Measure whether range-regime gating reduces false breakouts without killing OOS winners (e.g. Donchian 20 in `long_term_oos_core.csv`).

## 3. Fee-aware and funding-aware sizing

- Confirm fee + slippage assumptions in `backtest/engine.py` match Bitget swap costs you actually pay.
- For multi-day holds on 1d TF, include funding if the engine does not already.
- Keep risk-based sizing (`MAX_RISK_PER_TRADE`) as the primary control; do not size up solely because leverage_sweep shows higher nominal returns.

## 4. Paper path before live

- Run paper with current defaults (`MODE=paper`, `PAPER_BALANCE=1000`, `TIMEFRAME=1d`, `LEVERAGE=3`, `MAX_OPEN_POSITIONS=3`).
- Compare paper fills and drawdowns to portfolio CSVs — expect divergence.
- Only then consider raising leverage toward `MAX_LEVERAGE` (still ≤5 in config).

## Out of scope for this note

- Guaranteeing live profit
- Re-enabling RSI mean reversion / Bollinger as default (negative in `long_term_core.csv`)
