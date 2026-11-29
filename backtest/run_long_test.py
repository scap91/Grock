"""
Focused long-term optimization on 5.5y daily BTC (OKX)
Reduced but high-quality parameter grid for speed.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from itertools import product
from backtest.fetch_history import fetch_okx_history
from backtest.engine import BacktestEngine
from strategies.sma_cross import SMACrossStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.bollinger_breakout import BollingerBreakoutStrategy
from strategies.ema_trend import EMATrendStrategy
from strategies.macd_momentum import MACDMomentumStrategy
from strategies.donchian_breakout import DonchianBreakoutStrategy

def run(s, df, eng):
    m = eng.run(df, s, "BTC").metrics
    m["strategy"] = s.name
    return m

def main():
    print("="*90)
    print("GROCK LONG-TERM OPTIMIZATION — BTC Daily 5.5 years")
    print("="*90)
    df = fetch_okx_history(bar="1D", max_candles=2000)
    print(f"Bars: {len(df)}\n")
    eng = BacktestEngine(10000, 0.01, 0.0006, 0.0003)
    res = []

    print("SMA...")
    for f,s,sl,tp in product([8,10,12,20],[40,50,100],[0.04,0.05,0.06],[0.08,0.10,0.12]):
        if f>=s: continue
        m = run(SMACrossStrategy(f,s,sl,tp), df, eng)
        m.update(params=f"fast={f},slow={s},sl={sl},tp={tp}", family="trend")
        res.append(m)

    print("EMA...")
    for f,s,sl,tp in product([12,20],[50,100],[0.04,0.05],[0.08,0.10,0.12]):
        m = run(EMATrendStrategy(f,s,sl,tp), df, eng)
        m.update(params=f"fast={f},slow={s},sl={sl},tp={tp}", family="trend")
        res.append(m)

    print("MACD...")
    for f,s,sig,sl,tp in product([12],[26],[9],[0.04,0.05],[0.08,0.10]):
        m = run(MACDMomentumStrategy(f,s,sig,sl,tp), df, eng)
        m.update(params=f"fast={f},slow={s},signal={sig},sl={sl},tp={tp}", family="momentum")
        res.append(m)

    print("RSI...")
    for p,os_,ob,sl,tp in product([14,21],[25,30],[70,75],[0.04,0.05],[0.08,0.10]):
        m = run(RSIMeanReversionStrategy(p,os_,ob,sl,tp), df, eng)
        m.update(params=f"period={p},os={os_},ob={ob},sl={sl},tp={tp}", family="mean_reversion")
        res.append(m)

    print("Bollinger...")
    for p,std,sl,tp in product([20],[2.0,2.5],[0.04,0.05],[0.08,0.10]):
        m = run(BollingerBreakoutStrategy(p,std,sl,tp), df, eng)
        m.update(params=f"period={p},std={std},sl={sl},tp={tp}", family="breakout")
        res.append(m)

    print("Donchian...")
    for p,sl,tp in product([20,55],[0.05,0.06],[0.10,0.15]):
        m = run(DonchianBreakoutStrategy(p,sl_pct=sl,tp_pct=tp), df, eng)
        m.update(params=f"period={p},sl={sl},tp={tp}", family="breakout")
        res.append(m)

    ranked = pd.DataFrame(res)
    ranked = ranked[ranked.total_trades >= 12].sort_values("edge_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked)+1))
    os.makedirs("backtest/results", exist_ok=True)
    ranked.to_csv("backtest/results/long_term_ranking.csv", index=False)

    print("\n" + "="*100)
    print(f"TOP 20 — LONG TERM ({len(res)} tested, {len(ranked)} passed)")
    print("="*100)
    cols = ["rank","strategy","family","params","total_trades","net_profit","win_rate","profit_factor","max_drawdown","edge_score"]
    print(ranked[cols].head(20).to_string(index=False))

    print("\nBEST PER FAMILY:")
    for fam in ranked.family.unique():
        b = ranked[ranked.family==fam].iloc[0]
        print(f"  {fam:15} | {b.strategy:20} | Edge {b.edge_score:.3f} | PF {b.profit_factor:.2f} | WR {b.win_rate:.1f}% | PnL {b.net_profit:.0f} | DD {b.max_drawdown:.1f}%")

    # OOS
    print("\n" + "="*100)
    print("OOS last 30% (~1.6 years)")
    print("="*100)
    split = int(len(df)*0.70)
    test = df.iloc[split:].reset_index(drop=True)
    print(f"{test.timestamp.iloc[0].date()} → {test.timestamp.iloc[-1].date()}")

    oos = []
    for _,row in ranked.head(10).iterrows():
        name,pstr = row.strategy, row.params
        p = dict(x.split("=") for x in pstr.split(","))
        try:
            if name=="sma_cross": s=SMACrossStrategy(int(p["fast"]),int(p["slow"]),float(p["sl"]),float(p["tp"]))
            elif name=="ema_trend": s=EMATrendStrategy(int(p["fast"]),int(p["slow"]),float(p["sl"]),float(p["tp"]))
            elif name=="macd_momentum": s=MACDMomentumStrategy(int(p["fast"]),int(p["slow"]),int(p["signal"]),float(p["sl"]),float(p["tp"]))
            elif name=="rsi_mean_reversion": s=RSIMeanReversionStrategy(int(p["period"]),float(p["os"]),float(p["ob"]),float(p["sl"]),float(p["tp"]))
            elif name=="bollinger_breakout": s=BollingerBreakoutStrategy(int(p["period"]),float(p["std"]),float(p["sl"]),float(p["tp"]))
            elif name=="donchian_breakout": s=DonchianBreakoutStrategy(int(p["period"]),sl_pct=float(p["sl"]),tp_pct=float(p["tp"]))
            else: continue
            m = run(s, test, eng)
            m.update(strategy=name, params=pstr, family=row.family)
            oos.append(m)
        except Exception as e:
            print(" skip", name, e)

    if oos:
        oosdf = pd.DataFrame(oos).sort_values("edge_score", ascending=False)
        print(oosdf[["strategy","family","params","total_trades","net_profit","win_rate","profit_factor","max_drawdown","edge_score"]].to_string(index=False))
        oosdf.to_csv("backtest/results/long_term_oos.csv", index=False)
        best = oosdf.iloc[0]
        print("\n" + "="*100)
        print("BEST OOS STRATEGY")
        print(f"  {best.strategy} → {best.params}")
        print(f"  Edge {best.edge_score} | PF {best.profit_factor} | WR {best.win_rate}% | PnL {best.net_profit} | DD {best.max_drawdown}% | Trades {best.total_trades}")
        print("="*100)
    print("\nSaved to backtest/results/")
    print("Done.")

if __name__ == "__main__":
    main()
