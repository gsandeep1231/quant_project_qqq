#!/usr/bin/env python3
"""Re-run the 5 best strategies + TQQQ/QQQ benchmarks over real data 2010 -> today.

Re-uses the best parameters discovered in earlier sweeps (see
output/summaries/v5*_sweep.csv and beat_tqqq_results.csv) and refreshes the
data cache to the latest available trading day before running.

Outputs:
  output/summaries/rerun_2010_today.csv
  output/plots/equity_curves/rerun_2010_today.png
"""

import sys
import logging
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PLOTS_DIR, SUMMARIES_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark
from strategies.aggressive_combos import CrashDodger
from strategies.voltarget_v4 import VolTargetV4C
from strategies.voltarget_v5 import VolTargetV5A, VolTargetV5B, VolTargetV5C

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INITIAL = 100_000

BEST_PARAMS = {
    "CrashDodger":      {"ma_long": 180},
    "V4C_EarlyReentry": {"ma_long": 180, "bear_vix_threshold": 25,
                          "bear_slope_threshold": -0.05, "early_reentry_pct": 0.50},
    "V5A_VIXSpike":     {"ma_long": 180, "bear_vix_threshold": 25,
                          "bear_slope_threshold": -0.04, "vix_spike_ratio": 1.20,
                          "max_sqqq": 0.20},
    "V5B_DDBrake":      {"ma_long": 180, "bear_vix_threshold": 25,
                          "bear_slope_threshold": -0.05, "dd_threshold": 0.15,
                          "dd_reduced_max": 0.70},
    "V5C_DualMA":       {"ma_long": 180, "ma_short": 40, "bear_vix_threshold": 25,
                          "bear_slope_threshold": -0.05, "max_sqqq": 0.20},
}

CLS = {
    "CrashDodger":      CrashDodger,
    "V4C_EarlyReentry": VolTargetV4C,
    "V5A_VIXSpike":     VolTargetV5A,
    "V5B_DDBrake":      VolTargetV5B,
    "V5C_DualMA":       VolTargetV5C,
}

COLORS = {
    "QQQ B&H":          "darkgray",
    "TQQQ B&H":         "goldenrod",
    "CrashDodger":      "blue",
    "V4C_EarlyReentry": "green",
    "V5A_VIXSpike":     "red",
    "V5B_DDBrake":      "orange",
    "V5C_DualMA":       "purple",
}


def main():
    logger.info("Refreshing data cache through latest available date...")
    raw = load_all_data()
    data = align_data(raw)

    qqq = data["QQQ"]
    start = pd.to_datetime(qqq.iloc[0]["Date"]).date()
    end   = pd.to_datetime(qqq.iloc[-1]["Date"]).date()
    logger.info(f"Aligned data range: {start} -> {end} ({len(qqq)} bars)")

    results = {}
    results["QQQ B&H"]  = run_benchmark("QQQ B&H",  data, "QQQ",  initial_capital=INITIAL)
    results["TQQQ B&H"] = run_benchmark("TQQQ B&H", data, "TQQQ", initial_capital=INITIAL)
    for name, params in BEST_PARAMS.items():
        cls = CLS[name]
        logger.info(f"Running {name} with {params}")
        res = run_backtest(cls(**params), data, initial_capital=INITIAL, params=params)
        res.strategy_name = name
        results[name] = res

    # ── Console summary ────────────────────────────────────────────────
    order = ["V5A_VIXSpike", "V4C_EarlyReentry", "V5B_DDBrake", "V5C_DualMA",
             "CrashDodger", "TQQQ B&H", "QQQ B&H"]
    print(f"\n{'='*120}")
    print(f"REAL DATA  {start}  ->  {end}   |   Initial Capital: ${INITIAL:,.0f}")
    print(f"{'='*120}")
    print(f"{'Strategy':<22} {'CAGR':>8} {'Sharpe':>8} {'Sortino':>8} "
          f"{'Calmar':>8} {'MaxDD':>9} {'Final $':>16}")
    print(f"{'-'*120}")
    rows = []
    for name in order:
        m = results[name].metrics
        print(f"{name:<22} {m['cagr']:>7.2%} {m['sharpe']:>8.3f} "
              f"{m.get('sortino',0):>8.3f} {m.get('calmar',0):>8.3f} "
              f"{m['max_drawdown']:>8.2%} ${m['final_equity']:>15,.0f}")
        rows.append({
            "strategy":     name,
            "cagr":         round(m.get("cagr", 0), 4),
            "sharpe":       round(m.get("sharpe", 0), 4),
            "sortino":      round(m.get("sortino", 0), 4),
            "calmar":       round(m.get("calmar", 0), 4),
            "max_drawdown": round(m.get("max_drawdown", 0), 4),
            "final_equity": round(m.get("final_equity", 0), 2),
            "start_date":   str(start),
            "end_date":     str(end),
        })
    print(f"{'='*120}")

    summary_path = SUMMARIES_DIR / "rerun_2010_today.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    logger.info(f"Saved summary: {summary_path}")

    # ── Plot equity + drawdown (same shape as voltarget_v5_real.png) ───
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 13), height_ratios=[3, 1])

    plot_order = order  # same legend order as above
    for name in plot_order:
        res = results[name]
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        c = COLORS.get(name, "black")
        if name in ("QQQ B&H", "TQQQ B&H"):
            lw, alpha = 1.0, 0.4
        elif name == "V5A_VIXSpike":
            lw, alpha = 2.6, 1.0
        elif name == "V4C_EarlyReentry":
            lw, alpha = 2.2, 0.95
        else:
            lw, alpha = 1.8, 0.85
        final = float(eq["equity"].iloc[-1])
        ax1.plot(dates, eq["equity"],
                 label=f"{name} (${final:,.0f})",
                 color=c, linewidth=lw, alpha=alpha)

    ax1.set_ylabel("Equity ($)")
    ax1.set_title(
        f"Re-Run: 5 Strategies vs Benchmarks  |  Real Data {start} -> {end}",
        fontsize=13, fontweight="bold"
    )
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    crash_shades = [
        ("2020-02-01", "2020-03-23"),  # COVID
        ("2022-01-01", "2022-10-01"),  # 2022 bear
    ]
    for s, e in crash_shades:
        ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.08, color="red")

    for name in plot_order:
        res = results[name]
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        dd = (eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100
        c = COLORS.get(name, "black")
        alpha = 0.3 if name in ("QQQ B&H", "TQQQ B&H") else 0.85
        ax2.plot(dates, dd, color=c, linewidth=1.0, alpha=alpha, label=name)

    ax2.set_ylabel("Drawdown %")
    ax2.legend(loc="lower left", fontsize=8, ncol=2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "equity_curves" / "rerun_2010_today.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved plot: {plot_path}")

    print(f"\nOutputs:")
    print(f"  {summary_path}")
    print(f"  {plot_path}")


if __name__ == "__main__":
    main()
