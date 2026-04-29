#!/usr/bin/env python3
"""Compare VolTarget V2 variants vs CrashDodger and TQQQ B&H."""

import sys
import itertools
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import INITIAL_CAPITAL, PLOTS_DIR, SUMMARIES_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, BacktestResult
from strategies.voltarget_v2 import (
    VolTargetV2A, VolTargetV2B, VolTargetV2C, VolTargetV2D, VolTargetV2E,
)
from strategies.voltarget_strategy import VolTargetGraduated
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRIDS = {
    "V2A_RegimeDominant": {
        "cls": VolTargetV2A,
        "grid": {
            "ma_long": [180, 200],
            "max_sqqq": [0.30, 0.40],
            "vix_high": [30, 35],
        },
    },
    "V2B_StickyBear": {
        "cls": VolTargetV2B,
        "grid": {
            "ma_long": [180, 200],
            "confirm_days": [5, 10, 15],
            "max_sqqq": [0.30, 0.40],
        },
    },
    "V2C_BearRamp": {
        "cls": VolTargetV2C,
        "grid": {
            "ma_long": [180, 200],
            "max_sqqq": [0.40, 0.50],
            "vix_high": [30, 35],
        },
    },
    "V2D_NeutralZone": {
        "cls": VolTargetV2D,
        "grid": {
            "ma_long": [180, 200],
            "band_pct": [0.02, 0.03, 0.04],
            "max_sqqq": [0.30, 0.40],
        },
    },
    "V2E_Full": {
        "cls": VolTargetV2E,
        "grid": {
            "ma_long": [180, 200],
            "confirm_days": [5, 10, 15],
            "max_sqqq": [0.40, 0.50],
            "dd_brake": [0.20, 0.25],
        },
    },
}


def sweep(name, cls, grid, data):
    param_names = list(grid.keys())
    combos = list(itertools.product(*grid.values()))
    logger.info(f"Sweeping {name}: {len(combos)} combos")
    best_result, best_score = None, -999
    rows = []
    for combo in combos:
        params = dict(zip(param_names, combo))
        try:
            result = run_backtest(cls(**params), data, params=params)
        except Exception as e:
            logger.debug(f"Failed {params}: {e}")
            continue
        m = result.metrics
        score = m.get("cagr", 0) - 0.5 * abs(m.get("max_drawdown", 1))
        rows.append({"strategy": name, "cagr": m.get("cagr", 0),
                      "sharpe": m.get("sharpe", 0), "sortino": m.get("sortino", 0),
                      "calmar": m.get("calmar", 0), "max_dd": m.get("max_drawdown", 1),
                      "final_equity": m.get("final_equity", 0), "score": score, **params})
        if score > best_score:
            best_score = score
            best_result = result
    return best_result, pd.DataFrame(rows)


def generate_position_log(result):
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["tqqq_pct"] = (eq["tqqq_shares"] * eq["tqqq_price"] / eq["equity"] * 100).round(1)
    eq["sqqq_pct"] = (eq["sqqq_shares"] * eq["sqqq_price"] / eq["equity"] * 100).round(1)
    eq["cash_pct"] = (eq["cash"] / eq["equity"] * 100).round(1)
    return eq


def generate_monthly_returns(result):
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")
    monthly = eq["equity"].resample("ME").last().pct_change() * 100
    df = monthly.reset_index()
    df.columns = ["date", "return"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    mn = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
          7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    pivot = df.pivot(index="year", columns="month", values="return")
    pivot.columns = [mn[m] for m in pivot.columns]
    annual = eq["equity"].resample("YE").last().pct_change() * 100
    annual.index = annual.index.year
    pivot["Annual"] = annual
    return pivot.round(2)


def main():
    logger.info("=== VolTarget V2 Comparison ===")
    raw = load_all_data()
    data = align_data(raw)

    # Benchmarks
    bm_tqqq = run_benchmark("BH_TQQQ", data, "TQQQ")
    bm_cd = run_backtest(CrashDodger(ma_long=180), data, params={"ma_long": 180})
    bm_v1 = run_backtest(VolTargetGraduated(ma_long=180, vol_low=0.20, vol_high=0.35,
                         vix_low=15, vix_high=35, max_sqqq=0.30), data,
                         params={"ma_long": 180})

    best = {}
    for name, cfg in GRIDS.items():
        res, df = sweep(name, cfg["cls"], cfg["grid"], data)
        if res:
            best[name] = res
            df.sort_values("score", ascending=False).to_csv(
                SUMMARIES_DIR / f"{name.lower()}_sweep.csv", index=False)

    # ── Comparison table ─────────────────────────────────────────────
    all_strats = {"TQQQ B&H": bm_tqqq, "CrashDodger MA180": bm_cd,
                  "VolTargetV1": bm_v1}
    all_strats.update(best)

    print(f"\n{'='*150}")
    print(f"STRATEGY COMPARISON — V2 Variants")
    print(f"{'='*150}")
    print(f"{'Strategy':<28} {'CAGR':>7} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} "
          f"{'MaxDD':>7} {'Final$':>14}  {'Best Params'}")
    print(f"{'-'*150}")

    for name, res in all_strats.items():
        m = res.metrics
        p = ", ".join(f"{k}={v}" for k, v in list(res.params.items())[:5]) if res.params else ""
        print(f"{name:<28} {m['cagr']:>6.1%} {m['sharpe']:>7.2f} {m.get('sortino',0):>8.2f} "
              f"{m.get('calmar',0):>7.2f} {m['max_drawdown']:>6.1%} "
              f"${m['final_equity']:>13,.0f}  {p}")
    print(f"{'='*150}")

    # ── 2022 deep dive ───────────────────────────────────────────────
    print(f"\n{'='*120}")
    print(f"2022 BEAR MARKET PERFORMANCE (the key test)")
    print(f"{'='*120}")
    print(f"{'Strategy':<28} {'2022 Return':>12} {'2022 MaxDD':>12} {'Avg SQQQ%':>10} {'Days in SQQQ':>14}")
    print(f"{'-'*120}")

    for name, res in all_strats.items():
        eq = res.equity_curve.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        y22 = eq[(eq["date"] >= "2022-01-01") & (eq["date"] <= "2022-12-31")]
        if y22.empty:
            continue
        ret = (y22.iloc[-1]["equity"] / y22.iloc[0]["equity"] - 1) * 100
        peak = y22["equity"].cummax()
        dd = ((y22["equity"] - peak) / peak).min() * 100
        if "sqqq_alloc" in y22.columns:
            avg_sqqq = y22["sqqq_alloc"].mean() * 100
            days_sqqq = (y22["sqqq_alloc"] > 0.01).sum()
        else:
            avg_sqqq = 0
            days_sqqq = 0
        print(f"{name:<28} {ret:>11.1f}% {dd:>11.1f}% {avg_sqqq:>9.1f}% {days_sqqq:>14}")

    # ── Allocation distributions ─────────────────────────────────────
    for name, res in best.items():
        pos = generate_position_log(res)
        valid = pos[pos["tqqq_alloc"].notna()]
        print(f"\n{'='*60}")
        print(f"ALLOCATION DISTRIBUTION — {name}")
        print(f"{'='*60}")
        print(f"  100% TQQQ:     {(valid['tqqq_alloc']>=0.99).sum():>5} ({(valid['tqqq_alloc']>=0.99).sum()/len(valid)*100:.1f}%)")
        print(f"  70-99% TQQQ:   {((valid['tqqq_alloc']>=0.70)&(valid['tqqq_alloc']<0.99)).sum():>5} ({((valid['tqqq_alloc']>=0.70)&(valid['tqqq_alloc']<0.99)).sum()/len(valid)*100:.1f}%)")
        print(f"  30-70% TQQQ:   {((valid['tqqq_alloc']>=0.30)&(valid['tqqq_alloc']<0.70)).sum():>5} ({((valid['tqqq_alloc']>=0.30)&(valid['tqqq_alloc']<0.70)).sum()/len(valid)*100:.1f}%)")
        print(f"  1-30% TQQQ:    {((valid['tqqq_alloc']>0.01)&(valid['tqqq_alloc']<0.30)).sum():>5}")
        print(f"  Cash only:     {((valid['tqqq_alloc']<0.01)&(valid['sqqq_alloc']<0.01)).sum():>5} ({((valid['tqqq_alloc']<0.01)&(valid['sqqq_alloc']<0.01)).sum()/len(valid)*100:.1f}%)")
        print(f"  SQQQ > 0:      {(valid['sqqq_alloc']>0.01).sum():>5} ({(valid['sqqq_alloc']>0.01).sum()/len(valid)*100:.1f}%)")
        print(f"  Avg TQQQ:      {valid['tqqq_alloc'].mean()*100:.1f}%")
        print(f"  Avg SQQQ:      {valid['sqqq_alloc'].mean()*100:.1f}%")

        # Save position log
        tag = name.lower()
        pos[["date","equity","tqqq_pct","sqqq_pct","cash_pct",
             "tqqq_alloc","sqqq_alloc","cash_alloc"]].to_csv(
            SUMMARIES_DIR / f"{tag}_daily_positions.csv", index=False)

        # Monthly returns
        monthly = generate_monthly_returns(res)
        monthly.to_csv(SUMMARIES_DIR / f"{tag}_monthly_returns.csv")

    # ── Comparison plot ──────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 13), height_ratios=[3, 1])
    colors = {"TQQQ B&H": "gray", "CrashDodger MA180": "blue", "VolTargetV1": "cyan",
              "V2A_RegimeDominant": "green", "V2B_StickyBear": "orange",
              "V2C_BearRamp": "red", "V2D_NeutralZone": "purple", "V2E_Full": "darkgreen"}

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        c = colors.get(name, "black")
        lw = 2.0 if name.startswith("V2") else 1.0
        alpha = 0.4 if name in ("TQQQ B&H", "VolTargetV1") else 0.9
        ax1.plot(dates, eq["equity"], label=f"{name} (${eq['equity'].iloc[-1]:,.0f})",
                 color=c, linewidth=lw, alpha=alpha)

    ax1.set_ylabel("Equity ($)")
    ax1.set_title("VolTarget V2 Variants vs Benchmarks", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        dd = (eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100
        ax2.plot(dates, dd, color=colors.get(name, "black"), linewidth=1.0,
                 alpha=0.4 if name in ("TQQQ B&H", "VolTargetV1") else 0.8)

    ax2.set_ylabel("Drawdown %")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "equity_curves" / "voltarget_v2_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved comparison plot")

    # ── Allocation timeline for best V2 ──────────────────────────────
    # Find the best V2 by score
    best_v2_name = max(best.keys(), key=lambda k: best[k].metrics.get("cagr", 0) - 0.5 * abs(best[k].metrics.get("max_drawdown", 1)))
    best_v2 = best[best_v2_name]
    pos = generate_position_log(best_v2)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1], sharex=True)
    dates = pd.to_datetime(pos["date"])
    ax1.plot(dates, pos["equity"], color="navy", linewidth=1.2)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(f"Best V2: {best_v2_name} — Equity & Allocation", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    tqqq = pos["tqqq_pct"].clip(lower=0)
    sqqq = pos["sqqq_pct"].clip(lower=0)
    cash = (100 - tqqq - sqqq).clip(lower=0)
    ax2.fill_between(dates, 0, tqqq, color="green", alpha=0.7, label="TQQQ %")
    ax2.fill_between(dates, tqqq, tqqq + sqqq, color="red", alpha=0.7, label="SQQQ %")
    ax2.fill_between(dates, tqqq + sqqq, tqqq + sqqq + cash, color="gray", alpha=0.4, label="Cash %")
    ax2.set_ylabel("Allocation %")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", ncol=3)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "equity_curves" / f"{best_v2_name.lower()}_positions.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved best V2 allocation plot")

    print(f"\nPlots saved to {PLOTS_DIR}/equity_curves/")
    print(f"Data saved to {SUMMARIES_DIR}/")


if __name__ == "__main__":
    main()
