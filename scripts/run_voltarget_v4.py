#!/usr/bin/env python3
"""Compare V4 strategies vs CrashDodger and V1 — surgical bear lockout."""

import sys, itertools, logging
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PLOTS_DIR, SUMMARIES_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark
from strategies.voltarget_v4 import VolTargetV4A, VolTargetV4B, VolTargetV4C
from strategies.voltarget_strategy import VolTargetGraduated
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRIDS = {
    "V4A_BearLockout": {
        "cls": VolTargetV4A,
        "grid": {
            "ma_long": [170, 180, 190],
            "bear_vix_threshold": [22, 25, 28],
            "bear_slope_threshold": [-0.03, -0.05, -0.07],
            "slope_window": [15, 20],
        },
    },
    "V4B_BearSQQQ": {
        "cls": VolTargetV4B,
        "grid": {
            "ma_long": [170, 180, 190],
            "bear_vix_threshold": [22, 25, 28],
            "bear_slope_threshold": [-0.03, -0.05, -0.07],
            "max_sqqq": [0.20, 0.25, 0.30],
        },
    },
    "V4C_EarlyReentry": {
        "cls": VolTargetV4C,
        "grid": {
            "ma_long": [170, 180, 190],
            "bear_vix_threshold": [22, 25, 28],
            "bear_slope_threshold": [-0.03, -0.05, -0.07],
            "early_reentry_pct": [0.40, 0.50, 0.60],
        },
    },
}

def sweep(name, cls, grid, data):
    combos = list(itertools.product(*grid.values()))
    param_names = list(grid.keys())
    logger.info(f"Sweeping {name}: {len(combos)} combos")
    best_result, best_score = None, -999
    rows = []
    for combo in combos:
        params = dict(zip(param_names, combo))
        try:
            result = run_backtest(cls(**params), data, params=params)
        except Exception as e:
            continue
        m = result.metrics
        score = m.get("cagr", 0) - 0.3 * abs(m.get("max_drawdown", 1))
        rows.append({"strategy": name, "cagr": m.get("cagr", 0),
                      "sharpe": m.get("sharpe", 0), "sortino": m.get("sortino", 0),
                      "calmar": m.get("calmar", 0), "max_dd": m.get("max_drawdown", 1),
                      "final_equity": m.get("final_equity", 0), "score": score, **params})
        if score > best_score:
            best_score = score
            best_result = result
    return best_result, pd.DataFrame(rows)

def main():
    logger.info("=== VolTarget V4 Comparison ===")
    raw = load_all_data()
    data = align_data(raw)

    bm_qqq = run_benchmark("BH_QQQ", data, "QQQ")
    bm_tqqq = run_benchmark("BH_TQQQ", data, "TQQQ")
    bm_cd = run_backtest(CrashDodger(ma_long=180), data, params={"ma_long": 180})
    bm_v1 = run_backtest(VolTargetGraduated(ma_long=180, vol_low=0.20, vol_high=0.35,
                         vix_low=15, vix_high=35, max_sqqq=0.30), data, params={"ma_long": 180})

    best = {}
    for name, cfg in GRIDS.items():
        res, df = sweep(name, cfg["cls"], cfg["grid"], data)
        if res:
            best[name] = res
            df.sort_values("score", ascending=False).to_csv(
                SUMMARIES_DIR / f"{name.lower()}_sweep.csv", index=False)

    all_strats = {"QQQ B&H": bm_qqq, "TQQQ B&H": bm_tqqq, "CrashDodger": bm_cd, "VolTargetV1": bm_v1}
    all_strats.update(best)

    # ── Main comparison ──────────────────────────────────────────────
    print(f"\n{'='*170}")
    print(f"STRATEGY COMPARISON — V4 (Surgical Bear Lockout)")
    print(f"{'='*170}")
    print(f"{'Strategy':<24} {'CAGR':>7} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} "
          f"{'MaxDD':>7} {'Final$':>14}  {'Params'}")
    print(f"{'-'*170}")
    for name, res in all_strats.items():
        m = res.metrics
        p = ", ".join(f"{k}={v}" for k, v in list(res.params.items())[:6]) if res.params else ""
        print(f"{name:<24} {m['cagr']:>6.1%} {m['sharpe']:>7.2f} {m.get('sortino',0):>8.2f} "
              f"{m.get('calmar',0):>7.2f} {m['max_drawdown']:>6.1%} "
              f"${m['final_equity']:>13,.0f}  {p}")
    print(f"{'='*170}")

    # ── Year-by-year returns ─────────────────────────────────────────
    print(f"\n{'='*140}")
    print(f"YEAR-BY-YEAR RETURNS")
    print(f"{'='*140}")
    header = f"{'Year':<6} {'QQQ':>8} {'TQQQ':>8} {'CrashD':>8} {'V1':>8}"
    for name in best:
        header += f" {name[:12]:>12}"
    print(header)
    print(f"{'-'*150}")

    v1_wins = {n: 0 for n in best}
    cd_wins = {n: 0 for n in best}
    year_count = 0

    benchmarks = ("QQQ B&H", "TQQQ B&H", "CrashDodger", "VolTargetV1")
    for year in range(2011, 2027):
        line = f"{year:<6}"
        year_rets = {}
        for name, res in all_strats.items():
            eq = res.equity_curve.copy()
            eq["date"] = pd.to_datetime(eq["date"])
            y = eq[eq["date"].dt.year == year]
            if y.empty:
                line += f" {'':>8}" if name in benchmarks else f" {'':>12}"
                continue
            ret = (y.iloc[-1]["equity"] / y.iloc[0]["equity"] - 1) * 100
            year_rets[name] = ret
            if name in benchmarks:
                line += f" {ret:>7.1f}%"
            else:
                line += f" {ret:>11.1f}%"

        if "CrashDodger" in year_rets:
            year_count += 1
            for n in best:
                if n in year_rets:
                    if year_rets[n] > year_rets.get("CrashDodger", 0):
                        cd_wins[n] += 1
                    if year_rets[n] > year_rets.get("VolTargetV1", 0):
                        v1_wins[n] += 1

        print(line)

    print(f"{'-'*150}")
    line = f"{'Wins vs CD':<6} {'':>8} {'':>8} {'':>8} {'':>8}"
    for n in best:
        line += f" {cd_wins[n]:>6}/{year_count:<5}"
    print(line)
    line = f"{'Wins vs V1':<6} {'':>8} {'':>8} {'':>8} {'':>8}"
    for n in best:
        line += f" {v1_wins[n]:>6}/{year_count:<5}"
    print(line)

    # ── 2022 deep dive ───────────────────────────────────────────────
    print(f"\n{'='*130}")
    print(f"2022 BEAR MARKET")
    print(f"{'='*130}")
    print(f"{'Strategy':<24} {'2022 Return':>12} {'2022 MaxDD':>12} {'SQQQ days':>10}")
    print(f"{'-'*130}")
    for name, res in all_strats.items():
        eq = res.equity_curve.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        y = eq[(eq["date"] >= "2022-01-01") & (eq["date"] <= "2022-12-31")]
        if y.empty: continue
        ret = (y.iloc[-1]["equity"] / y.iloc[0]["equity"] - 1) * 100
        dd = ((y["equity"] - y["equity"].cummax()) / y["equity"].cummax()).min() * 100
        sqqq_days = (y["sqqq_alloc"] > 0.01).sum() if "sqqq_alloc" in y.columns else 0
        print(f"{name:<24} {ret:>11.1f}% {dd:>11.1f}% {sqqq_days:>10}")

    # ── Allocation distributions ─────────────────────────────────────
    for name, res in best.items():
        eq = res.equity_curve.copy()
        valid = eq[eq["tqqq_alloc"].notna()]
        print(f"\n  {name}:")
        print(f"    100% TQQQ:  {(valid['tqqq_alloc']>=0.99).sum():>5} ({(valid['tqqq_alloc']>=0.99).sum()/len(valid)*100:.1f}%)")
        print(f"    70-99%:     {((valid['tqqq_alloc']>=0.70)&(valid['tqqq_alloc']<0.99)).sum():>5} ({((valid['tqqq_alloc']>=0.70)&(valid['tqqq_alloc']<0.99)).sum()/len(valid)*100:.1f}%)")
        print(f"    30-70%:     {((valid['tqqq_alloc']>=0.30)&(valid['tqqq_alloc']<0.70)).sum():>5}")
        print(f"    Cash only:  {((valid['tqqq_alloc']<0.01)&(valid['sqqq_alloc']<0.01)).sum():>5} ({((valid['tqqq_alloc']<0.01)&(valid['sqqq_alloc']<0.01)).sum()/len(valid)*100:.1f}%)")
        print(f"    SQQQ > 0:   {(valid['sqqq_alloc']>0.01).sum():>5} ({(valid['sqqq_alloc']>0.01).sum()/len(valid)*100:.1f}%)")
        print(f"    Avg TQQQ:   {valid['tqqq_alloc'].mean()*100:.1f}%  Avg SQQQ: {valid['sqqq_alloc'].mean()*100:.1f}%")

    # ── Plot ─────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 13), height_ratios=[3, 1])
    colors = {"QQQ B&H": "darkgray", "TQQQ B&H": "gray", "CrashDodger": "blue", "VolTargetV1": "cyan",
              "V4A_BearLockout": "green", "V4B_BearSQQQ": "red", "V4C_EarlyReentry": "orange"}
    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        c = colors.get(name, "black")
        lw = 2.5 if name.startswith("V4") else 1.0
        alpha = 0.35 if name in ("QQQ B&H", "TQQQ B&H", "VolTargetV1") else 0.9
        ax1.plot(dates, eq["equity"], label=f"{name} (${eq['equity'].iloc[-1]:,.0f})",
                 color=c, linewidth=lw, alpha=alpha)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title("VolTarget V4: Surgical Bear Lockout (V1 + VIX/Slope Filter)", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        dd = (eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100
        ax2.plot(dates, dd, color=colors.get(name, "black"), linewidth=1.0,
                 alpha=0.35 if name in ("QQQ B&H", "TQQQ B&H", "VolTargetV1") else 0.8, label=name)
    ax2.set_ylabel("Drawdown %")
    ax2.legend(loc="lower left", fontsize=7)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "equity_curves" / "voltarget_v4_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved V4 comparison plot")

    # Best V4 allocation timeline
    best_name = max(best, key=lambda k: best[k].metrics.get("cagr",0) - 0.3*abs(best[k].metrics.get("max_drawdown",1)))
    res = best[best_name]
    eq = res.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["tqqq_pct"] = (eq["tqqq_shares"]*eq["tqqq_price"]/eq["equity"]*100).clip(lower=0)
    eq["sqqq_pct"] = (eq["sqqq_shares"]*eq["sqqq_price"]/eq["equity"]*100).clip(lower=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1], sharex=True)
    ax1.plot(eq["date"], eq["equity"], color="navy", linewidth=1.2)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(f"Best V4: {best_name}", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    cash_pct = (100 - eq["tqqq_pct"] - eq["sqqq_pct"]).clip(lower=0)
    ax2.fill_between(eq["date"], 0, eq["tqqq_pct"], color="green", alpha=0.7, label="TQQQ")
    ax2.fill_between(eq["date"], eq["tqqq_pct"], eq["tqqq_pct"]+eq["sqqq_pct"], color="red", alpha=0.7, label="SQQQ")
    ax2.fill_between(eq["date"], eq["tqqq_pct"]+eq["sqqq_pct"], 100, color="gray", alpha=0.4, label="Cash")
    ax2.set_ylim(0, 105); ax2.set_ylabel("Allocation %"); ax2.legend(loc="upper right", ncol=3); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "equity_curves" / f"{best_name.lower()}_positions.png", dpi=150, bbox_inches="tight")
    plt.close()

    eq[["date","equity","tqqq_pct","sqqq_pct","tqqq_alloc","sqqq_alloc","cash_alloc"]].to_csv(
        SUMMARIES_DIR / f"{best_name.lower()}_daily_positions.csv", index=False)

    # ── Save trade logs for all strategies ───────────────────────────
    for name, r in all_strats.items():
        if r.trades is not None and not r.trades.empty:
            tag = name.lower().replace(" ", "_").replace("&", "and")
            r.trades.to_csv(SUMMARIES_DIR / f"{tag}_trades.csv", index=False)
            logger.info(f"Saved {len(r.trades)} trades for {name}")

    # ── Save consolidated strategy summary ─────────────────────────
    summary_rows = []
    for name, res in all_strats.items():
        m = res.metrics
        p = ", ".join(f"{k}={v}" for k, v in list(res.params.items())[:6]) if res.params else ""
        summary_rows.append({
            "strategy": name, "cagr": m.get("cagr", 0), "sharpe": m.get("sharpe", 0),
            "sortino": m.get("sortino", 0), "calmar": m.get("calmar", 0),
            "max_drawdown": m.get("max_drawdown", 0), "final_equity": m.get("final_equity", 0),
            "params": p,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARIES_DIR / "all_strategies_comparison.csv", index=False)
    logger.info("Saved all_strategies_comparison.csv")

    print(f"\nPlots: {PLOTS_DIR}/equity_curves/voltarget_v4_comparison.png")
    print(f"Summary: {SUMMARIES_DIR}/all_strategies_comparison.csv")
    print(f"Best V4: {best_name} — {res.metrics['cagr']:.1%} CAGR, {res.metrics['max_drawdown']:.1%} MaxDD")

if __name__ == "__main__":
    main()
