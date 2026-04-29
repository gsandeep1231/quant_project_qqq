#!/usr/bin/env python3
"""Compare V5 strategies vs V4C, CrashDodger — both real and extended data."""

import sys, itertools, logging
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PLOTS_DIR, SUMMARIES_DIR
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark
from strategies.voltarget_v5 import VolTargetV5A, VolTargetV5B, VolTargetV5C, VolTargetV5D
from strategies.voltarget_v4 import VolTargetV4C
from strategies.aggressive_combos import CrashDodger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Focused grids — fewer combos, targeted around V4C's best params
GRIDS = {
    "V5A_VIXSpike": {
        "cls": VolTargetV5A,
        "grid": {
            "ma_long": [180],
            "bear_vix_threshold": [22, 23, 25],
            "bear_slope_threshold": [-0.03, -0.04, -0.05],
            "vix_spike_ratio": [1.15, 1.20, 1.25],
            "max_sqqq": [0.20, 0.25],
        },
    },
    "V5B_DDBrake": {
        "cls": VolTargetV5B,
        "grid": {
            "ma_long": [180],
            "bear_vix_threshold": [25],
            "bear_slope_threshold": [-0.05],
            "dd_threshold": [0.15, 0.20, 0.25],
            "dd_reduced_max": [0.30, 0.50, 0.70],
        },
    },
    "V5C_DualMA": {
        "cls": VolTargetV5C,
        "grid": {
            "ma_long": [180],
            "ma_short": [40, 50, 60],
            "bear_vix_threshold": [25],
            "bear_slope_threshold": [-0.03, -0.05, -0.07],
            "max_sqqq": [0.20, 0.25],
        },
    },
    "V5D_Combined": {
        "cls": VolTargetV5D,
        "grid": {
            "ma_long": [180],
            "ma_short": [50],
            "bear_vix_threshold": [23, 25],
            "bear_slope_threshold": [-0.04, -0.05],
            "vix_spike_ratio": [1.20],
            "dd_threshold": [0.20, 0.25],
            "dd_reduced_max": [0.50],
            "max_sqqq": [0.20, 0.25],
        },
    },
}

DAILY_EXPENSE = 0.0095 / 252

def build_synthetic_leveraged(qqq_df, leverage=3.0, start_price=1.0):
    prices = qqq_df["Close"].values.astype(float)
    dates = qqq_df["Date"].values
    daily_returns = np.diff(prices) / prices[:-1]
    lev_returns = leverage * daily_returns - DAILY_EXPENSE
    lev_prices = np.zeros(len(prices))
    lev_prices[0] = start_price
    for i in range(len(daily_returns)):
        lev_prices[i + 1] = lev_prices[i] * (1 + lev_returns[i])
        if lev_prices[i + 1] < 1e-10:
            lev_prices[i + 1] = 1e-10
    return pd.DataFrame({"Date": dates, "Open": lev_prices, "High": lev_prices,
                          "Low": lev_prices, "Close": lev_prices, "Volume": 1_000_000})

def build_extended_data(raw, start_year=2000):
    qqq_full = raw["QQQ"].copy()
    qqq_full["Date"] = pd.to_datetime(qqq_full["Date"])
    qqq_full = qqq_full[qqq_full["Date"] >= f"{start_year}-01-01"].reset_index(drop=True)

    real_tqqq = raw["TQQQ"].copy()
    real_tqqq["Date"] = pd.to_datetime(real_tqqq["Date"])
    real_sqqq = raw["SQQQ"].copy()
    real_sqqq["Date"] = pd.to_datetime(real_sqqq["Date"])

    splice_date = real_tqqq.iloc[0]["Date"]
    qqq_pre = qqq_full[qqq_full["Date"] < splice_date].reset_index(drop=True)

    syn_tqqq = build_synthetic_leveraged(qqq_pre, leverage=3.0)
    syn_sqqq = build_synthetic_leveraged(qqq_pre, leverage=-3.0)

    tqqq_scale = float(real_tqqq.iloc[0]["Close"]) / float(syn_tqqq.iloc[-1]["Close"])
    sqqq_scale = float(real_sqqq.iloc[0]["Close"]) / float(syn_sqqq.iloc[-1]["Close"])
    for col in ["Open", "High", "Low", "Close"]:
        syn_tqqq[col] *= tqqq_scale
        syn_sqqq[col] *= sqqq_scale

    ext_data = {
        "QQQ": qqq_full,
        "TQQQ": pd.concat([syn_tqqq, real_tqqq], ignore_index=True),
        "SQQQ": pd.concat([syn_sqqq, real_sqqq], ignore_index=True),
    }
    for ticker in ["^VIX", "HYG", "TLT"]:
        if ticker in raw:
            df = raw[ticker].copy()
            df["Date"] = pd.to_datetime(df["Date"])
            ext_data[ticker] = df
    return align_data(ext_data)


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


def print_comparison(all_strats, title, year_start, year_end):
    print(f"\n{'='*170}")
    print(f"{title}")
    print(f"{'='*170}")
    print(f"{'Strategy':<24} {'CAGR':>7} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7} "
          f"{'MaxDD':>8} {'Final$':>16}")
    print(f"{'-'*170}")
    for name, res in all_strats.items():
        m = res.metrics
        p = ", ".join(f"{k}={v}" for k, v in list(res.params.items())[:6]) if res.params else ""
        print(f"{name:<24} {m['cagr']:>6.1%} {m['sharpe']:>7.2f} {m.get('sortino',0):>8.2f} "
              f"{m.get('calmar',0):>7.2f} {m['max_drawdown']:>7.1%} "
              f"${m['final_equity']:>15,.0f}  {p[:50]}")
    print(f"{'='*170}")

    # Year-by-year
    print(f"\n{'Year':<6}", end="")
    for name in all_strats:
        print(f" {name[:12]:>12}", end="")
    print()
    print(f"{'-'*140}")

    best_names = [n for n in all_strats if n.startswith("V5")]
    v4c_wins = {n: 0 for n in best_names}
    year_count = 0

    for year in range(year_start, year_end + 1):
        line = f"{year:<6}"
        year_rets = {}
        for name, res in all_strats.items():
            eq = res.equity_curve.copy()
            eq["date"] = pd.to_datetime(eq["date"])
            y = eq[eq["date"].dt.year == year]
            if y.empty:
                line += f" {'':>12}"
                continue
            ret = (y.iloc[-1]["equity"] / y.iloc[0]["equity"] - 1) * 100
            year_rets[name] = ret
            line += f" {ret:>11.1f}%"

        if "V4C_EarlyReentry" in year_rets:
            year_count += 1
            for n in best_names:
                if n in year_rets and year_rets[n] > year_rets["V4C_EarlyReentry"]:
                    v4c_wins[n] += 1
        print(line)

    print(f"{'-'*140}")
    line = f"{'Beat V4C':<6}"
    for name in all_strats:
        if name in v4c_wins:
            line += f" {v4c_wins[name]:>6}/{year_count:<5}"
        else:
            line += f" {'':>12}"
    print(line)

    # Crash periods
    crash_periods = [
        ("Dot-Com", "2000-03-01", "2002-12-31"),
        ("GFC", "2007-10-01", "2009-03-31"),
        ("COVID", "2020-02-01", "2020-04-30"),
        ("2022 Bear", "2022-01-01", "2022-12-31"),
    ]
    print(f"\n{'Crash Period':<14}", end="")
    for name in all_strats:
        print(f" {name[:12]:>12}", end="")
    print()
    print(f"{'-'*140}")
    for label, start, end in crash_periods:
        line = f"{label:<14}"
        for name, res in all_strats.items():
            eq = res.equity_curve.copy()
            eq["date"] = pd.to_datetime(eq["date"])
            period = eq[(eq["date"] >= start) & (eq["date"] <= end)]
            if period.empty or len(period) < 2:
                line += f" {'N/A':>12}"
                continue
            ret = (period.iloc[-1]["equity"] / period.iloc[0]["equity"] - 1) * 100
            line += f" {ret:>11.1f}%"
        print(line)


def plot_comparison(all_strats, filename, title):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 13), height_ratios=[3, 1])
    colors = {"QQQ B&H": "darkgray", "TQQQ B&H": "goldenrod", "TQQQ(Sim) B&H": "goldenrod",
              "CrashDodger": "blue", "V4C_EarlyReentry": "green",
              "V5A_VIXSpike": "red", "V5B_DDBrake": "orange",
              "V5C_DualMA": "purple", "V5D_Combined": "darkred"}
    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        c = colors.get(name, "black")
        lw = 2.5 if name.startswith("V5") else (2.0 if name == "V4C_EarlyReentry" else 1.0)
        alpha = 0.4 if name in ("QQQ B&H", "TQQQ B&H", "TQQQ(Sim) B&H") else 0.9
        final = eq["equity"].iloc[-1]
        ax1.plot(dates, eq["equity"], label=f"{name} (${final:,.0f})",
                 color=c, linewidth=lw, alpha=alpha)
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    crash_shades = [("2000-03-01", "2002-10-01"), ("2007-10-01", "2009-03-01"),
                    ("2020-02-01", "2020-03-23"), ("2022-01-01", "2022-10-01")]
    for s, e in crash_shades:
        ax1.axvspan(pd.Timestamp(s), pd.Timestamp(e), alpha=0.08, color="red")

    for name, res in all_strats.items():
        eq = res.equity_curve
        dates = pd.to_datetime(eq["date"])
        dd = (eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100
        c = colors.get(name, "black")
        alpha = 0.3 if name in ("QQQ B&H", "TQQQ B&H", "TQQQ(Sim) B&H") else 0.8
        ax2.plot(dates, dd, color=c, linewidth=1.0, alpha=alpha, label=name)
    ax2.set_ylabel("Drawdown %")
    ax2.legend(loc="lower left", fontsize=7)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    path = PLOTS_DIR / "equity_curves" / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


def main():
    logger.info("=== VolTarget V5 Comparison ===")
    raw = load_all_data()
    data_real = align_data(raw)

    # ── PART 1: Real data (2010-2026) ────────────────────────────────
    logger.info("--- Part 1: Real data (2010-2026) ---")
    INITIAL = 100_000

    bm_qqq = run_benchmark("QQQ B&H", data_real, "QQQ")
    bm_tqqq = run_benchmark("TQQQ B&H", data_real, "TQQQ")
    bm_cd = run_backtest(CrashDodger(ma_long=180), data_real, params={"ma_long": 180})
    bm_v4c = run_backtest(VolTargetV4C(ma_long=180, bear_vix_threshold=25,
                          bear_slope_threshold=-0.05, early_reentry_pct=0.50),
                          data_real, params={"ma_long": 180, "bear_vix": 25, "slope": -0.05})

    best_real = {}
    for name, cfg in GRIDS.items():
        res, df = sweep(name, cfg["cls"], cfg["grid"], data_real)
        if res:
            best_real[name] = res
            df.sort_values("score", ascending=False).to_csv(
                SUMMARIES_DIR / f"{name.lower()}_sweep.csv", index=False)

    all_real = {"QQQ B&H": bm_qqq, "TQQQ B&H": bm_tqqq, "CrashDodger": bm_cd,
                "V4C_EarlyReentry": bm_v4c}
    all_real.update(best_real)

    print_comparison(all_real, "V5 vs V4C — REAL DATA (2010-2026)", 2010, 2026)
    plot_comparison(all_real, "voltarget_v5_real.png", "V5 Strategies vs V4C — Real Data (2010-2026)")

    # ── PART 2: Extended data (2000-2026) ────────────────────────────
    logger.info("--- Part 2: Extended data (2000-2026) ---")
    data_ext = build_extended_data(raw, start_year=2000)

    bm_qqq_ext = run_benchmark("QQQ B&H", data_ext, "QQQ", initial_capital=10_000)
    bm_tqqq_ext = run_benchmark("TQQQ(Sim) B&H", data_ext, "TQQQ", initial_capital=10_000)
    bm_cd_ext = run_backtest(CrashDodger(ma_long=180), data_ext, initial_capital=10_000,
                              params={"ma_long": 180})
    bm_v4c_ext = run_backtest(VolTargetV4C(ma_long=180, bear_vix_threshold=25,
                              bear_slope_threshold=-0.05, early_reentry_pct=0.50),
                              data_ext, initial_capital=10_000,
                              params={"ma_long": 180, "bear_vix": 25, "slope": -0.05})

    # Run best params from real sweep on extended data
    best_ext = {}
    for name, res in best_real.items():
        cls = GRIDS[name]["cls"]
        params = res.params
        try:
            ext_res = run_backtest(cls(**params), data_ext, initial_capital=10_000, params=params)
            best_ext[name] = ext_res
        except Exception as e:
            logger.warning(f"Failed extended {name}: {e}")

    all_ext = {"QQQ B&H": bm_qqq_ext, "TQQQ(Sim) B&H": bm_tqqq_ext,
               "CrashDodger": bm_cd_ext, "V4C_EarlyReentry": bm_v4c_ext}
    all_ext.update(best_ext)

    print_comparison(all_ext, "V5 vs V4C — EXTENDED DATA (2000-2026, synthetic pre-2010)", 2000, 2026)
    plot_comparison(all_ext, "voltarget_v5_extended.png",
                    "V5 Strategies vs V4C — Extended from 2000\n(Pre-2010 TQQQ/SQQQ = synthetic)")

    # Save summary
    rows = []
    for label, strats in [("Real 2010-2026", all_real), ("Extended 2000-2026", all_ext)]:
        for name, res in strats.items():
            m = res.metrics
            rows.append({"period": label, "strategy": name, "cagr": m.get("cagr", 0),
                          "sharpe": m.get("sharpe", 0), "sortino": m.get("sortino", 0),
                          "calmar": m.get("calmar", 0), "max_drawdown": m.get("max_drawdown", 0),
                          "final_equity": m.get("final_equity", 0)})
    pd.DataFrame(rows).to_csv(SUMMARIES_DIR / "v5_comparison.csv", index=False)

    print(f"\nPlots:")
    print(f"  {PLOTS_DIR}/equity_curves/voltarget_v5_real.png")
    print(f"  {PLOTS_DIR}/equity_curves/voltarget_v5_extended.png")


if __name__ == "__main__":
    main()
