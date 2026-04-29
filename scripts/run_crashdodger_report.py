#!/usr/bin/env python3
"""Generate detailed reports for CrashDodger MA180.

Outputs:
  1. Daily position log (date, equity, tqqq%, sqqq%, cash%, regime)
  2. Trade log with context
  3. Monthly return calendar (year x month heatmap)
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import INITIAL_CAPITAL, PLOTS_DIR, SUMMARIES_DIR, OUTPUT_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, BacktestResult
from strategies.aggressive_combos import CrashDodger

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_position_log(result: BacktestResult) -> pd.DataFrame:
    """Create daily position log with allocation percentages."""
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])

    # Compute actual dollar values
    eq["tqqq_value"] = eq["tqqq_shares"] * eq["tqqq_price"]
    eq["sqqq_value"] = eq["sqqq_shares"] * eq["sqqq_price"]
    eq["cash_value"] = eq["cash"]

    # Actual percentages (from holdings, not targets)
    eq["tqqq_pct"] = (eq["tqqq_value"] / eq["equity"] * 100).round(1)
    eq["sqqq_pct"] = (eq["sqqq_value"] / eq["equity"] * 100).round(1)
    eq["cash_pct"] = (eq["cash_value"] / eq["equity"] * 100).round(1)

    # Regime based on target allocation
    eq["regime"] = eq["tqqq_alloc"].apply(
        lambda x: "BULL (100% TQQQ)" if x > 0.5 else
                  ("BEAR (SQQQ)" if x == 0 and False else "CASH / BEAR")
    )

    # Daily return
    eq["daily_return_pct"] = (eq["equity"].pct_change() * 100).round(2)

    # Drawdown from peak
    peak = eq["equity"].cummax()
    eq["drawdown_pct"] = ((eq["equity"] - peak) / peak * 100).round(2)

    log = eq[["date", "equity", "tqqq_pct", "sqqq_pct", "cash_pct",
              "regime", "daily_return_pct", "drawdown_pct",
              "tqqq_alloc", "sqqq_alloc", "cash_alloc"]].copy()
    log.columns = ["Date", "Equity", "TQQQ%", "SQQQ%", "Cash%",
                   "Regime", "Daily_Return%", "Drawdown%",
                   "Target_TQQQ", "Target_SQQQ", "Target_Cash"]
    return log


def generate_monthly_returns(result: BacktestResult) -> pd.DataFrame:
    """Create year x month return table."""
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")

    # Monthly returns
    monthly_equity = eq["equity"].resample("ME").last()
    monthly_returns = monthly_equity.pct_change() * 100

    # Build pivot table
    df = monthly_returns.reset_index()
    df.columns = ["date", "return"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
                   5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
                   9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    df["month_name"] = df["month"].map(month_names)

    pivot = df.pivot(index="year", columns="month", values="return")
    pivot.columns = [month_names[m] for m in pivot.columns]

    # Add annual return column
    annual = eq["equity"].resample("YE").last().pct_change() * 100
    annual.index = annual.index.year
    pivot["Annual"] = annual

    return pivot.round(2)


def plot_monthly_heatmap(monthly_df: pd.DataFrame, title: str, filepath: Path):
    """Plot monthly returns as a colored calendar heatmap."""
    fig, ax = plt.subplots(figsize=(14, max(6, len(monthly_df) * 0.45)))

    # Data for heatmap (exclude Annual column for coloring)
    data = monthly_df.iloc[:, :-1].values  # months only
    annual = monthly_df["Annual"].values

    # Color map: red for negative, green for positive
    from matplotlib.colors import TwoSlopeNorm
    vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)), 1)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    im = ax.imshow(data, cmap="RdYlGn", norm=norm, aspect="auto")

    # Labels
    ax.set_xticks(range(12))
    ax.set_xticklabels(monthly_df.columns[:-1], fontsize=10)
    ax.set_yticks(range(len(monthly_df)))
    ax.set_yticklabels(monthly_df.index, fontsize=10)

    # Annotate cells
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                color = "black" if abs(val) < vmax * 0.6 else "white"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    # Add annual column as text on the right
    for i, val in enumerate(annual):
        if not np.isnan(val):
            color = "green" if val > 0 else "red"
            ax.text(12.5, i, f"Annual: {val:.1f}%", ha="left", va="center",
                    fontsize=9, color=color, fontweight="bold")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.colorbar(im, ax=ax, label="Monthly Return %", shrink=0.8)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap: {filepath}")


def plot_position_timeline(position_log: pd.DataFrame, filepath: Path):
    """Plot stacked area chart of portfolio allocation over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[2, 1],
                                    sharex=True)

    dates = position_log["Date"]

    # Top: equity curve
    ax1.plot(dates, position_log["Equity"], color="navy", linewidth=1.2, label="Strategy Equity")
    ax1.fill_between(dates, position_log["Equity"], alpha=0.1, color="navy")
    ax1.set_ylabel("Equity ($)", fontsize=11)
    ax1.set_title("CrashDodger MA180 — Equity & Position Allocation", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Bottom: stacked allocation
    ax2.fill_between(dates, 0, position_log["TQQQ%"],
                     color="green", alpha=0.7, label="TQQQ %")
    ax2.fill_between(dates, position_log["TQQQ%"],
                     position_log["TQQQ%"] + position_log["SQQQ%"],
                     color="red", alpha=0.7, label="SQQQ %")
    ax2.fill_between(dates, position_log["TQQQ%"] + position_log["SQQQ%"], 100,
                     color="gray", alpha=0.4, label="Cash %")
    ax2.set_ylabel("Allocation %", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", ncol=3)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved position timeline: {filepath}")


def main():
    logger.info("=== CrashDodger MA180 Detailed Report ===")

    # Load data
    raw_data = load_all_data()
    data = align_data(raw_data)

    # Run CrashDodger with MA180
    strategy = CrashDodger(ma_long=180)
    result = run_backtest(strategy, data, params={"ma_long": 180})

    # TQQQ benchmark
    bm_tqqq = run_benchmark("BH_TQQQ", data, "TQQQ")

    logger.info(f"CrashDodger MA180: CAGR={result.metrics['cagr']:.1%}, "
                f"Sharpe={result.metrics['sharpe']:.2f}, "
                f"MaxDD={result.metrics['max_drawdown']:.1%}, "
                f"Final=${result.metrics['final_equity']:,.0f}")
    logger.info(f"TQQQ B&H:          CAGR={bm_tqqq.metrics['cagr']:.1%}, "
                f"MaxDD={bm_tqqq.metrics['max_drawdown']:.1%}, "
                f"Final=${bm_tqqq.metrics['final_equity']:,.0f}")

    # 1. Daily position log
    position_log = generate_position_log(result)
    pos_path = SUMMARIES_DIR / "crashdodger_ma180_daily_positions.csv"
    position_log.to_csv(pos_path, index=False)
    logger.info(f"Saved daily position log: {pos_path} ({len(position_log)} rows)")

    # Print regime changes (transitions)
    transitions = position_log[position_log["Regime"] != position_log["Regime"].shift(1)]
    trans_path = SUMMARIES_DIR / "crashdodger_ma180_regime_changes.csv"
    transitions.to_csv(trans_path, index=False)
    logger.info(f"Saved {len(transitions)} regime changes: {trans_path}")

    print(f"\n{'='*90}")
    print(f"REGIME CHANGES (Bull <-> Cash/Bear transitions)")
    print(f"{'='*90}")
    print(f"{'Date':<12} {'Regime':<20} {'Equity':>14} {'Drawdown':>10} {'TQQQ%':>7} {'Cash%':>7}")
    print(f"{'-'*90}")
    for _, row in transitions.iterrows():
        print(f"{str(row['Date'])[:10]:<12} {row['Regime']:<20} "
              f"${row['Equity']:>12,.0f} {row['Drawdown%']:>9.1f}% "
              f"{row['TQQQ%']:>6.1f}% {row['Cash%']:>6.1f}%")

    # 2. Monthly returns calendar
    monthly = generate_monthly_returns(result)
    monthly_path = SUMMARIES_DIR / "crashdodger_ma180_monthly_returns.csv"
    monthly.to_csv(monthly_path)
    logger.info(f"Saved monthly returns: {monthly_path}")

    # Also generate TQQQ benchmark monthly for comparison
    monthly_tqqq = generate_monthly_returns(bm_tqqq)

    print(f"\n{'='*120}")
    print(f"MONTHLY RETURNS CALENDAR — CrashDodger MA180")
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

    print(f"\n{'='*120}")
    print(f"MONTHLY RETURNS CALENDAR — TQQQ Buy & Hold (for comparison)")
    print(f"{'='*120}")
    print(f"{'Year':<6}", end="")
    for col in monthly_tqqq.columns:
        print(f"{col:>8}", end="")
    print()
    print(f"{'-'*120}")
    for year, row in monthly_tqqq.iterrows():
        print(f"{year:<6}", end="")
        for col in monthly_tqqq.columns:
            val = row[col]
            if pd.isna(val):
                print(f"{'':>8}", end="")
            else:
                print(f"{val:>7.1f}%", end="")
        print()

    # 3. Trade log
    trades = result.trades
    trade_path = SUMMARIES_DIR / "crashdodger_ma180_trades.csv"
    trades.to_csv(trade_path, index=False)
    logger.info(f"Saved {len(trades)} trades: {trade_path}")

    print(f"\n{'='*80}")
    print(f"TRADE LOG — {len(trades)} total trades")
    print(f"{'='*80}")
    print(f"{'Date':<12} {'Ticker':<6} {'Action':<6} {'Shares':>12} {'Price':>10} {'Value':>14}")
    print(f"{'-'*80}")
    for _, t in trades.iterrows():
        action = "BUY" if t["shares"] > 0 else "SELL"
        value = abs(t["shares"] * t["fill_price"])
        print(f"{str(t['date'])[:10]:<12} {t['ticker']:<6} {action:<6} "
              f"{abs(t['shares']):>12,.1f} ${t['fill_price']:>9.4f} ${value:>13,.0f}")

    # 4. Plots
    plot_monthly_heatmap(monthly,
                         "CrashDodger MA180 — Monthly Returns (%)",
                         PLOTS_DIR / "heatmaps" / "crashdodger_ma180_monthly.png")

    plot_position_timeline(position_log,
                           PLOTS_DIR / "equity_curves" / "crashdodger_ma180_positions.png")

    # Summary stats
    bull_days = len(position_log[position_log["TQQQ%"] > 50])
    cash_days = len(position_log[position_log["Cash%"] > 50])
    total_days = len(position_log)

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total trading days:  {total_days}")
    print(f"Days in TQQQ (bull): {bull_days} ({bull_days/total_days*100:.1f}%)")
    print(f"Days in cash (bear): {cash_days} ({cash_days/total_days*100:.1f}%)")
    print(f"Regime changes:      {len(transitions)}")
    print(f"Total trades:        {len(trades)}")
    print(f"")
    print(f"CAGR:         {result.metrics['cagr']:.1%}")
    print(f"Sharpe:       {result.metrics['sharpe']:.2f}")
    print(f"Max Drawdown: {result.metrics['max_drawdown']:.1%}")
    print(f"Final Equity: ${result.metrics['final_equity']:,.0f}")
    print(f"")
    print(f"vs TQQQ B&H:")
    print(f"  TQQQ CAGR:  {bm_tqqq.metrics['cagr']:.1%}")
    print(f"  TQQQ MaxDD: {bm_tqqq.metrics['max_drawdown']:.1%}")
    print(f"  TQQQ Final: ${bm_tqqq.metrics['final_equity']:,.0f}")


if __name__ == "__main__":
    main()
