# Next steps / freeze notes

Defaults in `bot/main.py` follow the **Grok walk-forward freeze** (regime pools
with RSI in range, leverage 7× notional ceiling, max 6 positions). Paper starts
at **`PAPER_BALANCE=1000`** USDT by user preference; published JSON reports used
10 000 start equity.

Historical simulations only — not a live profit claim.

## Already in-repo

- `python -m backtest.run_walkforward` → `walkforward.json`
- `python -m backtest.run_regime_screen` → `regime_screen.json`
- `python -m backtest.run_is_oos` → `is_oos_report.json`
- Fee model in those runs: taker 0.06% + slippage 0.04%

## Further validation (optional)

1. Re-run walk-forward after any pool change (do not retune on OOS).
2. Confirm fee/funding assumptions vs live Bitget account.
3. Paper path (`MODE=paper`, balance 1000) before any live size.
4. X sentiment remains veto-only and is **not** in historical reports.

## Out of scope

- Guaranteeing live profit
- Editing the polymarket- / other-bot repo (read-only data mount only)
- Shipping the outer Vite research UI as the trading entrypoint
