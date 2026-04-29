#!/usr/bin/env python3
"""Backtest V4C with synthetic TQQQ/SQQQ data going back to 2000.

Synthetic TQQQ = 3x daily QQQ returns (minus ~0.95% annual expense ratio)
Synthetic SQQQ = -3x daily QQQ returns (minus ~0.95% annual expense ratio)

Pre-2010 data is synthetic; post-2010 uses real TQQQ/SQQQ prices.
"""

import sys, logging
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PLOTS_DIR, SUMMARIES_DIR, DATA_CACHE
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark
from strategies.voltarget_v4 import VolTargetV4C
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INITIAL = 10_000
V4C_PARAMS = dict(ma_long=180, bear_vix_threshold=25, bear_slope_threshold=-0.05,
                  early_reentry_pct=0.50, slope_window=20)

# Annual expense ratio for leveraged ETFs (~0.95%)
DAILY_EXPENSE = 0.0095 / 252


def build_synthetic_leveraged(qqq_df, leverage=3.0, start_price=1.0):
    """Build synthetic leveraged ETF prices from QQQ daily returns.

    Simulates daily rebalancing: each day's return = leverage * QQQ_daily_return - daily_expense.
    """
    prices = qqq_df["Close"].values.astype(float)
    dates = qqq_df["Date"].values

    daily_returns = np.diff(prices) / prices[:-1]

    # Leveraged daily returns with expense drag
    lev_returns = leverage * daily_returns - DAILY_EXPENSE

    # Build price series
    lev_prices = np.zeros(len(prices))
    lev_prices[0] = start_price
    for i in range(len(daily_returns)):
        lev_prices[i + 1] = lev_prices[i] * (1 + lev_returns[i])
        # Floor at near-zero (can't go negative)
        if lev_prices[i + 1] < 1e-10:
            lev_prices[i + 1] = 1e-10

    df = pd.DataFrame({
        "Date": dates,
        "Open": lev_prices,  # Simplified: Open = previous Close
        "High": lev_prices,
        "Low": lev_prices,
        "Close": lev_prices,
        "Volume": 1_000_000,
    })
    return df


def build_extended_data(start_year=2000):
    """Build extended dataset: synthetic pre-2010 + real post-2010."""
    # Load real data
    raw = load_all_data()

    # Load full QQQ (goes back to 1999)
    qqq_full = raw["QQQ"].copy()
    qqq_full["Date"] = pd.to_datetime(qqq_full["Date"])

    # Filter to start_year onwards
    qqq_full = qqq_full[qqq_full["Date"] >= f"{start_year}-01-01"].reset_index(drop=True)
    logger.info(f"QQQ data: {qqq_full.iloc[0]['Date'].date()} to {qqq_full.iloc[-1]['Date'].date()} ({len(qqq_full)} rows)")

    # Real TQQQ/SQQQ data
    real_tqqq = raw["TQQQ"].copy()
    real_tqqq["Date"] = pd.to_datetime(real_tqqq["Date"])
    real_sqqq = raw["SQQQ"].copy()
    real_sqqq["Date"] = pd.to_datetime(real_sqqq["Date"])

    splice_date = real_tqqq.iloc[0]["Date"]
    logger.info(f"Real TQQQ starts: {splice_date.date()}")

    # Split QQQ into pre-splice and post-splice
    qqq_pre = qqq_full[qqq_full["Date"] < splice_date].reset_index(drop=True)
    logger.info(f"Synthetic period: {qqq_pre.iloc[0]['Date'].date()} to {qqq_pre.iloc[-1]['Date'].date()} ({len(qqq_pre)} rows)")

    # Generate synthetic TQQQ/SQQQ for pre-2010 period
    syn_tqqq = build_synthetic_leveraged(qqq_pre, leverage=3.0, start_price=1.0)
    syn_sqqq = build_synthetic_leveraged(qqq_pre, leverage=-3.0, start_price=1.0)

    # Scale synthetic prices to splice smoothly with real data
    # Match last synthetic price to first real price
    tqqq_scale = float(real_tqqq.iloc[0]["Close"]) / float(syn_tqqq.iloc[-1]["Close"])
    sqqq_scale = float(real_sqqq.iloc[0]["Close"]) / float(syn_sqqq.iloc[-1]["Close"])

    for col in ["Open", "High", "Low", "Close"]:
        syn_tqqq[col] = syn_tqqq[col] * tqqq_scale
        syn_sqqq[col] = syn_sqqq[col] * sqqq_scale

    # Concatenate synthetic + real
    ext_tqqq = pd.concat([syn_tqqq, real_tqqq], ignore_index=True)
    ext_sqqq = pd.concat([syn_sqqq, real_sqqq], ignore_index=True)

    logger.info(f"Extended TQQQ: {len(ext_tqqq)} rows, {ext_tqqq.iloc[0]['Date'].date()} to {ext_tqqq.iloc[-1]['Date'].date()}")
    logger.info(f"Extended SQQQ: {len(ext_sqqq)} rows")

    # Build extended data dict
    ext_data = {
        "QQQ": qqq_full,
        "TQQQ": ext_tqqq,
        "SQQQ": ext_sqqq,
    }

    # Add signal tickers
    for ticker in ["^VIX", "HYG", "TLT"]:
        if ticker in raw:
            df = raw[ticker].copy()
            df["Date"] = pd.to_datetime(df["Date"])
            ext_data[ticker] = df

    # Align everything
    aligned = align_data(ext_data)
    return aligned


def main():
    logger.info("=== V4C Extended Backtest (from 2000) ===")
    data = build_extended_data(start_year=2000)

    # Run strategies
    strat_v4c = VolTargetV4C(**V4C_PARAMS)
    res_v4c = run_backtest(strat_v4c, data, initial_capital=INITIAL, params=V4C_PARAMS)

    res_cd = run_backtest(CrashDodger(ma_long=180), data, initial_capital=INITIAL,
                          params={"ma_long": 180})

    res_tqqq = run_benchmark("TQQQ(Sim) B&H", data, "TQQQ", initial_capital=INITIAL)
    res_qqq = run_benchmark("QQQ B&H", data, "QQQ", initial_capital=INITIAL)

    all_strats = {
        "QQQ B&H": res_qqq,
        "TQQQ(Sim) B&H": res_tqqq,
        "CrashDodger": res_cd,
        "V4C_EarlyReentry": res_v4c,
    }

    # ── Summary table ────────────────────────────────────────────────
    print(f"\n{'='*130}")
    print(f"EXTENDED BACKTEST — Jan 2000 to Today  |  Starting Capital: ${INITIAL:,.0f}")
    print(f"NOTE: TQQQ/SQQQ data before Feb 2010 is SYNTHETIC (3x/-3x daily QQQ returns)")
    print(f"{'='*130}")
    print(f"{'Strategy':<24} {'CAGR':>7} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} "
          f"{'MaxDD':>8} {'Final$':>16}")
    print(f"{'-'*130}")
    for name, res in all_strats.items():
        m = res.metrics
        print(f"{name:<24} {m['cagr']:>6.1%} {m['sharpe']:>7.2f} {m.get('sortino',0):>8.2f} "
              f"{m.get('calmar',0):>7.2f} {m['max_drawdown']:>7.1%} "
              f"${m['final_equity']:>15,.0f}")
    print(f"{'='*130}")

    # ── Year-by-year ─────────────────────────────────────────────────
    print(f"\n{'='*100}")
    print(f"YEAR-BY-YEAR RETURNS")
    print(f"{'='*100}")
    print(f"{'Year':<6} {'QQQ':>8} {'TQQQ(S)':>9} {'CrashD':>8} {'V4C':>8}")
    print(f"{'-'*100}")

    cd_wins = 0
    tqqq_wins = 0
    year_count = 0

    for year in range(2000, 2027):
        line = f"{year:<6}"
        year_rets = {}
        for name, res in all_strats.items():
            eq = res.equity_curve.copy()
            eq["date"] = pd.to_datetime(eq["date"])
            y = eq[eq["date"].dt.year == year]
            if y.empty:
                line += f" {'':>8}" if name != "TQQQ(Sim) B&H" else f" {'':>9}"
                continue
            ret = (y.iloc[-1]["equity"] / y.iloc[0]["equity"] - 1) * 100
            year_rets[name] = ret
            if name == "TQQQ(Sim) B&H":
                line += f" {ret:>8.1f}%"
            else:
                line += f" {ret:>7.1f}%"

        if "V4C_EarlyReentry" in year_rets:
            year_count += 1
            if year_rets.get("V4C_EarlyReentry", -999) > year_rets.get("CrashDodger", 999):
                cd_wins += 1
            if year_rets.get("V4C_EarlyReentry", -999) > year_rets.get("TQQQ(Sim) B&H", 999):
                tqqq_wins += 1

        print(line)

    print(f"{'-'*100}")
    print(f"V4C wins vs CrashDodger: {cd_wins}/{year_count}")
    print(f"V4C wins vs TQQQ(Sim):   {tqqq_wins}/{year_count}")

    # ── Crash periods deep dive ──────────────────────────────────────
    crash_periods = [
        ("Dot-Com Crash", "2000-03-01", "2002-12-31"),
        ("GFC", "2007-10-01", "2009-03-31"),
        ("COVID Crash", "2020-02-01", "2020-04-30"),
        ("2022 Bear", "2022-01-01", "2022-12-31"),
    ]
    print(f"\n{'='*100}")
    print(f"CRASH PERIOD PERFORMANCE")
    print(f"{'='*100}")
    print(f"{'Period':<20} {'QQQ':>9} {'TQQQ(S)':>9} {'CrashD':>9} {'V4C':>9}")
    print(f"{'-'*100}")
    for label, start, end in crash_periods:
        line = f"{label:<20}"
        for name, res in all_strats.items():
            eq = res.equity_curve.copy()
            eq["date"] = pd.to_datetime(eq["date"])
            period = eq[(eq["date"] >= start) & (eq["date"] <= end)]
            if period.empty or len(period) < 2:
                line += f" {'N/A':>9}"
                continue
            ret = (period.iloc[-1]["equity"] / period.iloc[0]["equity"] - 1) * 100
            line += f" {ret:>8.1f}%"
        print(line)

    # ── Plot ─────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 13), height_ratios=[3, 1])
    colors = {"QQQ B&H": "darkgray", "TQQQ(Sim) B&H": "goldenrod",
              "CrashDodger": "blue", "V4C_EarlyReentry": "green"}
    lws = {"QQQ B&H": 1.2, "TQQQ(Sim) B&H": 1.5, "CrashDodger": 1.8, "V4C_EarlyReentry": 2.5}
    alphas = {"QQQ B&H": 0.5, "TQQQ(Sim) B&H": 0.7, "CrashDodger": 0.8, "V4C_EarlyReentry": 1.0}

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        final = eq["equity"].iloc[-1]
        ax1.plot(dates, eq["equity"], label=f"{name} (${final:,.0f})",
                 color=colors[name], linewidth=lws[name], alpha=alphas[name])

    ax1.set_ylabel("Equity ($)")
    ax1.set_title("V4C vs TQQQ(Simulated) — Extended Backtest from 2000\n"
                   "(Pre-2010 TQQQ/SQQQ = synthetic 3x/-3x daily QQQ returns)",
                   fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=10)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Shade crash periods
    crash_shades = [("2000-03-01", "2002-10-01"), ("2007-10-01", "2009-03-01"),
                    ("2020-02-01", "2020-03-23"), ("2022-01-01", "2022-10-01")]
    for s, e in crash_shades:
        ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.1, color="red")

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        dd = (eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100
        ax2.plot(dates, dd, color=colors[name], linewidth=1.0, alpha=alphas[name], label=name)

    ax2.set_ylabel("Drawdown %")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = PLOTS_DIR / "equity_curves" / "v4c_extended_from_2000.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {plot_path}")

    # ── Allocation timeline ──────────────────────────────────────────
    eq = res_v4c.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 10), height_ratios=[2, 1], sharex=True)
    ax1.plot(eq["date"], eq["equity"], color="green", linewidth=1.2)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title("V4C_EarlyReentry — Extended from 2000 (Equity & Allocations)", fontsize=13, fontweight="bold")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    for s, e in crash_shades:
        ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.1, color="red")

    valid = eq[eq["tqqq_alloc"].notna()]
    tqqq_pct = (valid["tqqq_alloc"] * 100).values
    sqqq_pct = (valid["sqqq_alloc"] * 100).values
    dates = pd.to_datetime(valid["date"])
    ax2.fill_between(dates, 0, tqqq_pct, color="green", alpha=0.7, label="TQQQ %")
    ax2.fill_between(dates, tqqq_pct, tqqq_pct + sqqq_pct, color="red", alpha=0.7, label="SQQQ %")
    ax2.fill_between(dates, tqqq_pct + sqqq_pct, 100, color="gray", alpha=0.4, label="Cash %")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Allocation %")
    ax2.legend(loc="upper right", ncol=3, fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path2 = PLOTS_DIR / "equity_curves" / "v4c_extended_allocations.png"
    plt.savefig(plot_path2, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {plot_path2}")

    # Save summary
    summary_rows = []
    for name, res in all_strats.items():
        m = res.metrics
        summary_rows.append({
            "strategy": name, "cagr": m.get("cagr", 0), "sharpe": m.get("sharpe", 0),
            "sortino": m.get("sortino", 0), "calmar": m.get("calmar", 0),
            "max_drawdown": m.get("max_drawdown", 0), "final_equity": m.get("final_equity", 0),
        })
    pd.DataFrame(summary_rows).to_csv(SUMMARIES_DIR / "v4c_extended_comparison.csv", index=False)

    print(f"\nPlots saved:")
    print(f"  {PLOTS_DIR}/equity_curves/v4c_extended_from_2000.png")
    print(f"  {PLOTS_DIR}/equity_curves/v4c_extended_allocations.png")


if __name__ == "__main__":
    main()
