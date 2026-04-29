#!/usr/bin/env python3
"""Plot V5A_VIXSpike portfolio allocations (TQQQ / SQQQ / Cash) over 2010 -> today.

Two-panel chart:
  Top:    Equity curve (log scale) with crash periods shaded
  Bottom: Stacked allocation %  (green = TQQQ, red = SQQQ, gray = Cash)

Outputs:
  output/plots/equity_curves/v5a_allocations_2010_today.png
  output/summaries/v5a_allocations_2010_today.csv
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
from engine.backtester import run_backtest
from strategies.voltarget_v5 import VolTargetV5A

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INITIAL = 100_000

V5A_PARAMS = {
    "ma_long": 180,
    "bear_vix_threshold": 25,
    "bear_slope_threshold": -0.04,
    "vix_spike_ratio": 1.20,
    "max_sqqq": 0.20,
}


def main():
    raw = load_all_data()
    data = align_data(raw)

    res = run_backtest(VolTargetV5A(**V5A_PARAMS), data,
                       initial_capital=INITIAL, params=V5A_PARAMS)

    eq = res.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    valid = eq[eq["tqqq_alloc"].notna()].copy()

    start = valid["date"].iloc[0].date()
    end   = valid["date"].iloc[-1].date()
    logger.info(f"V5A_VIXSpike allocation timeline: {start} -> {end} ({len(valid)} bars)")

    # ── Time-in-state summary ──────────────────────────────────────────
    tqqq_days = int((valid["tqqq_alloc"] > 0).sum())
    sqqq_days = int((valid["sqqq_alloc"] > 0).sum())
    cash_days = int(((valid["tqqq_alloc"] == 0) & (valid["sqqq_alloc"] == 0)).sum())
    n = len(valid)

    print(f"\n{'='*72}")
    print(f"V5A_VIXSpike Allocation Summary  |  {start} -> {end}  ({n} bars)")
    print(f"{'='*72}")
    print(f"  Days holding TQQQ (any %):  {tqqq_days:>5}  ({tqqq_days/n:>5.1%})")
    print(f"  Days holding SQQQ (any %):  {sqqq_days:>5}  ({sqqq_days/n:>5.1%})")
    print(f"  Days fully in CASH:         {cash_days:>5}  ({cash_days/n:>5.1%})")
    print(f"  Avg TQQQ exposure:          {valid['tqqq_alloc'].mean():>5.1%}")
    print(f"  Avg SQQQ exposure:          {valid['sqqq_alloc'].mean():>5.1%}")
    print(f"  Avg Cash:                   {valid['cash_alloc'].mean():>5.1%}")
    print(f"{'='*72}\n")

    # Save the timeline as CSV for reference
    out_csv = SUMMARIES_DIR / "v5a_allocations_2010_today.csv"
    valid[["date", "equity", "tqqq_alloc", "sqqq_alloc", "cash_alloc"]].to_csv(out_csv, index=False)
    logger.info(f"Saved timeline: {out_csv}")

    # ── Plot ───────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 11),
                                    height_ratios=[2, 1.4], sharex=True)

    ax1.plot(valid["date"], valid["equity"], color="red", linewidth=1.4)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(f"V5A_VIXSpike  —  Equity & Position Allocations  ({start} -> {end})",
                  fontsize=13, fontweight="bold")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    crash_shades = [
        ("2020-02-01", "2020-03-23"),  # COVID
        ("2022-01-01", "2022-10-01"),  # 2022 bear
    ]
    for s, e in crash_shades:
        ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.10, color="red")

    tqqq_pct = (valid["tqqq_alloc"] * 100).values
    sqqq_pct = (valid["sqqq_alloc"] * 100).values
    dates = valid["date"]
    ax2.fill_between(dates, 0, tqqq_pct,
                     color="green", alpha=0.75, label="TQQQ %")
    ax2.fill_between(dates, tqqq_pct, tqqq_pct + sqqq_pct,
                     color="red", alpha=0.75, label="SQQQ %")
    ax2.fill_between(dates, tqqq_pct + sqqq_pct, 100,
                     color="gray", alpha=0.40, label="Cash %")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Allocation %")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right", ncol=3, fontsize=9)
    ax2.grid(True, alpha=0.3)
    for s, e in crash_shades:
        ax2.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.10, color="red")

    plt.tight_layout()
    out_png = PLOTS_DIR / "equity_curves" / "v5a_allocations_2010_today.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved plot: {out_png}")

    print(f"Outputs:")
    print(f"  {out_csv}")
    print(f"  {out_png}")


if __name__ == "__main__":
    main()
