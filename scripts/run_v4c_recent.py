#!/usr/bin/env python3
"""Backtest V4C_EarlyReentry on recent periods:
  1) Jan 1, 2025 – today ($10,000)
  2) Jan 1, 2026 – today ($10,000)
"""

import sys, logging
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PLOTS_DIR, SUMMARIES_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark
from engine.metrics import compute_metrics
from strategies.voltarget_v4 import VolTargetV4C
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INITIAL = 10_000
V4C_PARAMS = dict(ma_long=180, bear_vix_threshold=25, bear_slope_threshold=-0.05,
                  early_reentry_pct=0.50, slope_window=20)


def filter_data(data, start_date):
    """Filter all tickers to rows on or after start_date."""
    filtered = {}
    for ticker, df in data.items():
        mask = df["Date"] >= pd.Timestamp(start_date)
        fdf = df[mask].reset_index(drop=True)
        if not fdf.empty:
            filtered[ticker] = fdf
    return filtered


def run_period(data_full, start_date, label):
    """Run V4C, CrashDodger, TQQQ B&H, and QQQ B&H on a date-filtered slice."""
    # We need indicator warmup, so precompute on FULL data, then slice equity curves
    # Strategy needs ~200 days of warmup for MA180 + slope
    # Better approach: run on full data, then extract the date range from equity curve

    strat = VolTargetV4C(**V4C_PARAMS)
    res_v4c = run_backtest(strat, data_full, initial_capital=INITIAL, params=V4C_PARAMS)

    res_cd = run_backtest(CrashDodger(ma_long=180), data_full, initial_capital=INITIAL,
                          params={"ma_long": 180})

    res_tqqq = run_benchmark("BH_TQQQ", data_full, "TQQQ", initial_capital=INITIAL)
    res_qqq = run_benchmark("BH_QQQ", data_full, "QQQ", initial_capital=INITIAL)

    results = {"V4C_EarlyReentry": res_v4c, "CrashDodger": res_cd,
               "TQQQ B&H": res_tqqq, "QQQ B&H": res_qqq}

    # Filter equity curves to the target period and rebase to $10,000
    start_ts = pd.Timestamp(start_date)
    rebased = {}
    for name, res in results.items():
        eq = res.equity_curve.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        eq = eq[eq["date"] >= start_ts].reset_index(drop=True)
        if eq.empty:
            continue
        # Rebase: scale so first day = $10,000
        scale = INITIAL / eq.iloc[0]["equity"]
        eq["equity"] = eq["equity"] * scale
        rebased[name] = eq

    # Print summary
    print(f"\n{'='*110}")
    print(f"BACKTEST: {label}  |  Starting Capital: ${INITIAL:,.0f}")
    print(f"{'='*110}")
    print(f"{'Strategy':<20} {'Start':>12} {'End':>12} {'Return':>9} {'Final$':>10} {'MaxDD':>8} {'Days':>6}")
    print(f"{'-'*110}")

    for name, eq in rebased.items():
        start_eq = eq.iloc[0]["equity"]
        end_eq = eq.iloc[-1]["equity"]
        ret = (end_eq / start_eq - 1) * 100
        peak = eq["equity"].cummax()
        dd = ((eq["equity"] - peak) / peak).min() * 100
        days = len(eq)
        s_date = eq.iloc[0]["date"].strftime("%Y-%m-%d")
        e_date = eq.iloc[-1]["date"].strftime("%Y-%m-%d")
        print(f"{name:<20} {s_date:>12} {e_date:>12} {ret:>8.2f}% ${end_eq:>9,.0f} {dd:>7.1f}% {days:>6}")

    # Monthly returns for V4C
    v4c_eq = rebased.get("V4C_EarlyReentry")
    if v4c_eq is not None and len(v4c_eq) > 20:
        print(f"\n  V4C Monthly Returns:")
        v4c_eq = v4c_eq.set_index("date")
        monthly = v4c_eq["equity"].resample("ME").last()
        for i in range(1, len(monthly)):
            ret = (monthly.iloc[i] / monthly.iloc[i-1] - 1) * 100
            print(f"    {monthly.index[i].strftime('%Y-%m'):>8}: {ret:>+7.2f}%")
        v4c_eq = v4c_eq.reset_index()

    # Daily allocation for V4C
    v4c_full_eq = res_v4c.equity_curve.copy()
    v4c_full_eq["date"] = pd.to_datetime(v4c_full_eq["date"])
    v4c_slice = v4c_full_eq[v4c_full_eq["date"] >= start_ts].reset_index(drop=True)
    if "tqqq_alloc" in v4c_slice.columns and len(v4c_slice) > 0:
        valid = v4c_slice[v4c_slice["tqqq_alloc"].notna()]
        if len(valid) > 0:
            print(f"\n  V4C Allocation Summary ({label}):")
            print(f"    100% TQQQ:  {(valid['tqqq_alloc']>=0.99).sum():>4} days ({(valid['tqqq_alloc']>=0.99).mean()*100:.1f}%)")
            print(f"    70-99%:     {((valid['tqqq_alloc']>=0.70)&(valid['tqqq_alloc']<0.99)).sum():>4} days")
            print(f"    30-70%:     {((valid['tqqq_alloc']>=0.30)&(valid['tqqq_alloc']<0.70)).sum():>4} days")
            print(f"    Cash only:  {((valid['tqqq_alloc']<0.01)&(valid['sqqq_alloc']<0.01)).sum():>4} days")
            print(f"    SQQQ > 0:   {(valid['sqqq_alloc']>0.01).sum():>4} days")
            print(f"    Avg TQQQ:   {valid['tqqq_alloc'].mean()*100:.1f}%")

    # ── Plot ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[3, 1])
    colors = {"V4C_EarlyReentry": "green", "CrashDodger": "blue",
              "TQQQ B&H": "gray", "QQQ B&H": "darkgray"}
    lws = {"V4C_EarlyReentry": 2.5, "CrashDodger": 1.8, "TQQQ B&H": 1.2, "QQQ B&H": 1.2}
    alphas = {"V4C_EarlyReentry": 1.0, "CrashDodger": 0.8, "TQQQ B&H": 0.5, "QQQ B&H": 0.5}

    ax1 = axes[0]
    for name, eq in rebased.items():
        final = eq.iloc[-1]["equity"]
        ret = (final / INITIAL - 1) * 100
        ax1.plot(eq["date"], eq["equity"],
                 label=f"{name} (${final:,.0f}, {ret:+.1f}%)",
                 color=colors[name], linewidth=lws[name], alpha=alphas[name])
    ax1.axhline(y=INITIAL, color="black", linestyle="--", alpha=0.3, linewidth=0.8)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(f"V4C_EarlyReentry — {label}", fontsize=14, fontweight="bold")
    ax1.legend(loc="best", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Allocation timeline
    ax2 = axes[1]
    if "tqqq_alloc" in v4c_slice.columns and len(v4c_slice) > 0:
        valid_alloc = v4c_slice[v4c_slice["tqqq_alloc"].notna()]
        tqqq_pct = (valid_alloc["tqqq_alloc"] * 100).values
        sqqq_pct = (valid_alloc["sqqq_alloc"] * 100).values
        dates = pd.to_datetime(valid_alloc["date"])
        ax2.fill_between(dates, 0, tqqq_pct, color="green", alpha=0.7, label="TQQQ %")
        ax2.fill_between(dates, tqqq_pct, tqqq_pct + sqqq_pct, color="red", alpha=0.7, label="SQQQ %")
        ax2.fill_between(dates, tqqq_pct + sqqq_pct, 100, color="gray", alpha=0.4, label="Cash %")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Allocation %")
        ax2.legend(loc="upper right", ncol=3, fontsize=8)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    safe_label = label.replace(" ", "_").replace(",", "").replace("$", "").lower()
    plot_path = PLOTS_DIR / "equity_curves" / f"v4c_{safe_label}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved plot: {plot_path}")
    print(f"\n  Plot: {plot_path}")


def main():
    raw = load_all_data()
    data = align_data(raw)

    run_period(data, "2025-01-01", "Jan 2025 - Today")
    run_period(data, "2026-01-01", "Jan 2026 - Today")


if __name__ == "__main__":
    main()
