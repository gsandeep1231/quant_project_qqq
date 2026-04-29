#!/usr/bin/env python3
"""Backtest and compare vol-targeting strategies vs CrashDodger and TQQQ B&H.

Sweeps a small grid for each, picks the best, and generates detailed reports.
"""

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
from engine.metrics import compute_benchmark_relative
from strategies.voltarget_strategy import VolTargetGraduated, VolTargetSmooth, VolTargetMACD
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── Small focused grids ──────────────────────────────────────────────────

GRIDS = {
    "VolTargetGraduated": {
        "cls": VolTargetGraduated,
        "grid": {
            "ma_long": [180, 200],
            "vol_low": [0.15, 0.20],
            "vol_high": [0.35, 0.40],
            "vix_low": [15, 18],
            "vix_high": [30, 35],
            "max_sqqq": [0.30, 0.40],
        },
    },
    "VolTargetSmooth": {
        "cls": VolTargetSmooth,
        "grid": {
            "ma_long": [180, 200],
            "target_vol": [0.25, 0.30, 0.35],
            "max_sqqq": [0.30, 0.40],
            "vix_panic": [28, 32],
            "sqqq_vix_boost": [0.10, 0.15],
        },
    },
    "VolTargetMACD": {
        "cls": VolTargetMACD,
        "grid": {
            "ma_long": [180, 200],
            "target_vol": [0.25, 0.30, 0.35],
            "base_sqqq": [0.15, 0.20],
            "max_sqqq": [0.40, 0.50],
        },
    },
}


def sweep_strategy(name, cls, grid, data):
    """Sweep a strategy grid and return (best_result, all_rows)."""
    param_names = list(grid.keys())
    param_values = list(grid.values())
    combos = list(itertools.product(*param_values))
    logger.info(f"Sweeping {name}: {len(combos)} combinations")

    best_result = None
    best_score = -999
    rows = []

    for combo in combos:
        params = dict(zip(param_names, combo))
        try:
            strategy = cls(**params)
            result = run_backtest(strategy, data, params=params)
        except Exception as e:
            logger.debug(f"Failed {params}: {e}")
            continue

        m = result.metrics
        # Score: CAGR - 0.5 * MaxDD (reward return, penalize drawdown)
        score = m.get("cagr", 0) - 0.5 * abs(m.get("max_drawdown", 1))

        rows.append({
            "strategy": name,
            "cagr": m.get("cagr", 0),
            "sharpe": m.get("sharpe", 0),
            "sortino": m.get("sortino", 0),
            "calmar": m.get("calmar", 0),
            "max_dd": m.get("max_drawdown", 1),
            "final_equity": m.get("final_equity", 0),
            "score": score,
            **params,
        })

        if score > best_score:
            best_score = score
            best_result = result

    return best_result, pd.DataFrame(rows)


def generate_position_log(result: BacktestResult) -> pd.DataFrame:
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq["tqqq_value"] = eq["tqqq_shares"] * eq["tqqq_price"]
    eq["sqqq_value"] = eq["sqqq_shares"] * eq["sqqq_price"]
    eq["tqqq_pct"] = (eq["tqqq_value"] / eq["equity"] * 100).round(1)
    eq["sqqq_pct"] = (eq["sqqq_value"] / eq["equity"] * 100).round(1)
    eq["cash_pct"] = (eq["cash"] / eq["equity"] * 100).round(1)
    eq["daily_return_pct"] = (eq["equity"].pct_change() * 100).round(2)
    peak = eq["equity"].cummax()
    eq["drawdown_pct"] = ((eq["equity"] - peak) / peak * 100).round(2)

    return eq[["date", "equity", "tqqq_pct", "sqqq_pct", "cash_pct",
               "tqqq_alloc", "sqqq_alloc", "cash_alloc",
               "daily_return_pct", "drawdown_pct"]].copy()


def generate_monthly_returns(result: BacktestResult) -> pd.DataFrame:
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")
    monthly_equity = eq["equity"].resample("ME").last()
    monthly_returns = monthly_equity.pct_change() * 100
    df = monthly_returns.reset_index()
    df.columns = ["date", "return"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                   7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    pivot = df.pivot(index="year", columns="month", values="return")
    pivot.columns = [month_names[m] for m in pivot.columns]
    annual = eq["equity"].resample("YE").last().pct_change() * 100
    annual.index = annual.index.year
    pivot["Annual"] = annual
    return pivot.round(2)


def plot_comparison(results: dict[str, BacktestResult], filepath: Path):
    """Plot equity curves for all strategies on one chart."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), height_ratios=[3, 1])

    colors = {"TQQQ B&H": "gray", "CrashDodger MA180": "blue",
              "VolTargetGraduated": "green", "VolTargetSmooth": "orange",
              "VolTargetMACD": "red"}

    for name, result in results.items():
        eq = result.equity_curve
        dates = pd.to_datetime(eq["date"])
        equity = eq["equity"]
        color = colors.get(name, "purple")
        ax1.plot(dates, equity, label=f"{name} (${equity.iloc[-1]:,.0f})",
                 linewidth=1.5 if "TQQQ" not in name else 1.0,
                 alpha=0.5 if "TQQQ" in name else 1.0, color=color)

    ax1.set_ylabel("Equity ($)", fontsize=11)
    ax1.set_title("Vol-Targeting Strategies vs CrashDodger vs TQQQ B&H", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Bottom: drawdown comparison
    for name, result in results.items():
        eq = result.equity_curve
        dates = pd.to_datetime(eq["date"])
        equity = eq["equity"]
        peak = equity.cummax()
        dd = (equity - peak) / peak * 100
        color = colors.get(name, "purple")
        ax2.plot(dates, dd, label=name, linewidth=1.0, color=color,
                 alpha=0.5 if "TQQQ" in name else 0.8)

    ax2.set_ylabel("Drawdown %", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved comparison plot: {filepath}")


def plot_allocation_timeline(position_log: pd.DataFrame, title: str, filepath: Path):
    """Stacked area chart showing graduated allocations over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1], sharex=True)

    dates = pd.to_datetime(position_log["date"])

    ax1.plot(dates, position_log["equity"], color="navy", linewidth=1.2)
    ax1.set_ylabel("Equity ($)", fontsize=11)
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    tqqq = position_log["tqqq_pct"].clip(lower=0)
    sqqq = position_log["sqqq_pct"].clip(lower=0)
    cash = (100 - tqqq - sqqq).clip(lower=0)

    ax2.fill_between(dates, 0, tqqq, color="green", alpha=0.7, label="TQQQ %")
    ax2.fill_between(dates, tqqq, tqqq + sqqq, color="red", alpha=0.7, label="SQQQ %")
    ax2.fill_between(dates, tqqq + sqqq, tqqq + sqqq + cash, color="gray", alpha=0.4, label="Cash %")
    ax2.set_ylabel("Allocation %", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", ncol=3)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved allocation timeline: {filepath}")


def plot_monthly_heatmap(monthly_df: pd.DataFrame, title: str, filepath: Path):
    fig, ax = plt.subplots(figsize=(14, max(6, len(monthly_df) * 0.45)))
    data = monthly_df.iloc[:, :-1].values
    vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)), 1)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(data, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(monthly_df.columns[:-1], fontsize=10)
    ax.set_yticks(range(len(monthly_df)))
    ax.set_yticklabels(monthly_df.index, fontsize=10)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                color = "black" if abs(val) < vmax * 0.6 else "white"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.colorbar(im, ax=ax, label="Monthly Return %", shrink=0.8)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap: {filepath}")


def print_monthly_calendar(monthly: pd.DataFrame, name: str):
    print(f"\n{'='*120}")
    print(f"MONTHLY RETURNS — {name}")
    print(f"{'='*120}")
    print(f"{'Year':<6}", end="")
    for col in monthly.columns:
        print(f"{col:>8}", end="")
    print()
    print(f"{'-'*120}")
    for year, row in monthly.iterrows():
        print(f"{year:<6}", end="")
        for col in monthly.columns:
            val = row[col]
            if pd.isna(val):
                print(f"{'':>8}", end="")
            else:
                print(f"{val:>7.1f}%", end="")
        print()


def main():
    logger.info("=== Vol-Targeting Strategy Comparison ===")

    # Load data
    raw_data = load_all_data()
    data = align_data(raw_data)

    # Benchmarks
    bm_tqqq = run_benchmark("BH_TQQQ", data, "TQQQ")
    bm_crashdodger = run_backtest(CrashDodger(ma_long=180), data, params={"ma_long": 180})

    # Sweep vol-targeting strategies
    best_results = {}
    all_sweep_dfs = {}

    for name, config in GRIDS.items():
        best, sweep_df = sweep_strategy(name, config["cls"], config["grid"], data)
        if best is not None:
            best_results[name] = best
            all_sweep_dfs[name] = sweep_df

    # ── Comparison table ─────────────────────────────────────────────────
    print(f"\n{'='*140}")
    print(f"STRATEGY COMPARISON")
    print(f"{'='*140}")
    print(f"{'Strategy':<24} {'CAGR':>8} {'Sharpe':>8} {'Sortino':>9} {'Calmar':>8} "
          f"{'MaxDD':>8} {'Final$':>14} {'Params'}")
    print(f"{'-'*140}")

    # Print TQQQ and CrashDodger first
    for label, res in [("TQQQ B&H", bm_tqqq), ("CrashDodger MA180", bm_crashdodger)]:
        m = res.metrics
        print(f"{label:<24} {m['cagr']:>7.1%} {m['sharpe']:>8.2f} {m.get('sortino',0):>9.2f} "
              f"{m.get('calmar',0):>8.2f} {m['max_drawdown']:>7.1%} "
              f"${m['final_equity']:>13,.0f}")

    print(f"{'-'*140}")

    for name, res in best_results.items():
        m = res.metrics
        params_str = ", ".join(f"{k}={v}" for k, v in res.params.items())
        print(f"{name:<24} {m['cagr']:>7.1%} {m['sharpe']:>8.2f} {m.get('sortino',0):>9.2f} "
              f"{m.get('calmar',0):>8.2f} {m['max_drawdown']:>7.1%} "
              f"${m['final_equity']:>13,.0f}  {params_str}")

    print(f"{'='*140}")

    # ── Detailed reports for each ────────────────────────────────────────
    all_for_plot = {"TQQQ B&H": bm_tqqq, "CrashDodger MA180": bm_crashdodger}
    all_for_plot.update(best_results)

    for name, res in best_results.items():
        tag = name.lower().replace(" ", "_")

        # Position log
        pos_log = generate_position_log(res)
        pos_path = SUMMARIES_DIR / f"{tag}_daily_positions.csv"
        pos_log.to_csv(pos_path, index=False)
        logger.info(f"Saved {name} position log: {pos_path}")

        # Print allocation distribution
        tqqq_pcts = pos_log["tqqq_pct"]
        sqqq_pcts = pos_log["sqqq_pct"]
        valid = pos_log[pos_log["tqqq_alloc"].notna()]

        print(f"\n{'='*70}")
        print(f"ALLOCATION DISTRIBUTION — {name}")
        print(f"{'='*70}")
        print(f"  Days at 100% TQQQ:     {(valid['tqqq_alloc'] >= 0.99).sum():>5} "
              f"({(valid['tqqq_alloc'] >= 0.99).sum()/len(valid)*100:.1f}%)")
        print(f"  Days at 70-99% TQQQ:   {((valid['tqqq_alloc'] >= 0.70) & (valid['tqqq_alloc'] < 0.99)).sum():>5} "
              f"({((valid['tqqq_alloc'] >= 0.70) & (valid['tqqq_alloc'] < 0.99)).sum()/len(valid)*100:.1f}%)")
        print(f"  Days at 30-70% TQQQ:   {((valid['tqqq_alloc'] >= 0.30) & (valid['tqqq_alloc'] < 0.70)).sum():>5} "
              f"({((valid['tqqq_alloc'] >= 0.30) & (valid['tqqq_alloc'] < 0.70)).sum()/len(valid)*100:.1f}%)")
        print(f"  Days at 1-30% TQQQ:    {((valid['tqqq_alloc'] > 0.01) & (valid['tqqq_alloc'] < 0.30)).sum():>5} "
              f"({((valid['tqqq_alloc'] > 0.01) & (valid['tqqq_alloc'] < 0.30)).sum()/len(valid)*100:.1f}%)")
        print(f"  Days at 100% Cash:     {((valid['tqqq_alloc'] < 0.01) & (valid['sqqq_alloc'] < 0.01)).sum():>5} "
              f"({((valid['tqqq_alloc'] < 0.01) & (valid['sqqq_alloc'] < 0.01)).sum()/len(valid)*100:.1f}%)")
        print(f"  Days with SQQQ > 0:    {(valid['sqqq_alloc'] > 0.01).sum():>5} "
              f"({(valid['sqqq_alloc'] > 0.01).sum()/len(valid)*100:.1f}%)")
        print(f"  Avg TQQQ alloc:        {valid['tqqq_alloc'].mean()*100:.1f}%")
        print(f"  Avg SQQQ alloc:        {valid['sqqq_alloc'].mean()*100:.1f}%")

        # Monthly returns
        monthly = generate_monthly_returns(res)
        monthly_path = SUMMARIES_DIR / f"{tag}_monthly_returns.csv"
        monthly.to_csv(monthly_path)
        print_monthly_calendar(monthly, name)

        # Plots
        plot_allocation_timeline(
            pos_log, f"{name} — Equity & Position Allocation",
            PLOTS_DIR / "equity_curves" / f"{tag}_positions.png")
        plot_monthly_heatmap(
            monthly, f"{name} — Monthly Returns (%)",
            PLOTS_DIR / "heatmaps" / f"{tag}_monthly.png")

        # Save sweep results
        if name in all_sweep_dfs:
            sweep_path = SUMMARIES_DIR / f"{tag}_sweep_results.csv"
            df = all_sweep_dfs[name].sort_values("score", ascending=False)
            df.to_csv(sweep_path, index=False)

    # Comparison equity plot
    plot_comparison(all_for_plot,
                    PLOTS_DIR / "equity_curves" / "voltarget_comparison.png")

    print(f"\n\nAll reports saved to {SUMMARIES_DIR}/")
    print(f"All plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
