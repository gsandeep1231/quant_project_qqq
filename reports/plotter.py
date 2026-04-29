"""Chart and image generation using matplotlib.

Every backtest automatically generates:
  1. {name}_equity.png              - Full equity curve
  2. {name}_vs_benchmarks.png       - Strategy vs TQQQ/QQQ comparison
  3. {name}_monthly_{year}.png      - Month-end bar chart for selected year
  4. {name}_extended_{year}.png     - Month-end line from selected year to present
  5. {name}_drawdown.png            - Drawdown chart

Sweep mode additionally generates:
  6. Heatmap PNGs per param pair
  7. sweep_top5_equity.png          - Top-5 comparison
  8. IS vs OOS scatter PNGs

Walk-forward mode generates:
  9. wf_segments_{strategy}.png     - Train/val Sharpe per segment
 10. wf_robustness_summary.png      - Robustness score bar chart
 11. wf_final_vs_tqqq.png           - Final selected strategy vs TQQQ
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

from engine.backtester import BacktestResult
from config.settings import PLOTS_DIR

logger = logging.getLogger(__name__)

# ── Color palette ─────────────────────────────────────────────────────────
STRATEGY_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
BENCHMARK_COLORS = {"BH_TQQQ": "#22c55e", "BH_SQQQ": "#ef4444", "BH_QQQ": "#f59e0b"}


def _setup_style():
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update({"figure.figsize": (14, 7), "figure.dpi": 120})


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Full equity curve
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_equity_curve(result: BacktestResult, suffix: str = "") -> Path:
    _setup_style()
    fig, ax = plt.subplots()
    eq = result.equity_curve
    dates = pd.to_datetime(eq["date"])
    ax.plot(dates, eq["equity"], linewidth=1.2, label=result.strategy_name,
            color=STRATEGY_COLORS[0])
    ax.set_title(f"Equity Curve - {result.strategy_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = PLOTS_DIR / "equity_curves" / f"{result.strategy_name}{suffix}_equity.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved equity curve plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. Strategy vs benchmarks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_strategy_vs_benchmarks(strategy_result: BacktestResult,
                                benchmarks: list[BacktestResult],
                                suffix: str = "") -> Path:
    _setup_style()
    fig, ax = plt.subplots()

    eq = strategy_result.equity_curve
    dates = pd.to_datetime(eq["date"])
    start_val = eq["equity"].iloc[0]
    ax.plot(dates, eq["equity"] / start_val, linewidth=1.5,
            label=strategy_result.strategy_name, color=STRATEGY_COLORS[0])

    for bm in benchmarks:
        bm_eq = bm.equity_curve
        bm_dates = pd.to_datetime(bm_eq["date"])
        bm_start = bm_eq["equity"].iloc[0]
        color = BENCHMARK_COLORS.get(bm.strategy_name, "#9ca3af")
        ax.plot(bm_dates, bm_eq["equity"] / bm_start, linewidth=1.0,
                alpha=0.7, color=color, label=bm.strategy_name, linestyle="--")

    ax.set_title(f"Strategy vs Benchmarks - {strategy_result.strategy_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Growth ($1)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = PLOTS_DIR / "equity_curves" / f"{strategy_result.strategy_name}{suffix}_vs_benchmarks.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved benchmark comparison plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. Monthly end-of-month bar chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_monthly_values(result: BacktestResult, year: int, suffix: str = "") -> Path:
    _setup_style()
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")

    year_data = eq[eq.index.year == year]
    if year_data.empty:
        logger.warning(f"No data for year {year}")
        return Path()

    monthly = year_data["equity"].resample("ME").last().dropna()
    if monthly.empty:
        return Path()

    fig, ax = plt.subplots()
    months = [d.strftime("%b") for d in monthly.index]
    ax.bar(months, monthly.values, color="#1f77b4", alpha=0.8)
    ax.set_title(f"Month-End Portfolio Value - {result.strategy_name} ({year})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Portfolio Value ($)")
    for i, v in enumerate(monthly.values):
        ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=8)
    path = PLOTS_DIR / "monthly" / f"{result.strategy_name}{suffix}_monthly_{year}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved monthly plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. Extended month-end line chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_extended_monthly(result: BacktestResult, start_year: int, suffix: str = "") -> Path:
    _setup_style()
    eq = result.equity_curve.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")

    filtered = eq[eq.index.year >= start_year]
    if filtered.empty:
        logger.warning(f"No data from year {start_year}")
        return Path()

    monthly = filtered["equity"].resample("ME").last().dropna()
    if monthly.empty:
        return Path()

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(monthly.index, monthly.values, marker="o", markersize=3, linewidth=1.0,
            color=STRATEGY_COLORS[0])
    ax.fill_between(monthly.index, monthly.values, alpha=0.15, color=STRATEGY_COLORS[0])
    ax.set_title(f"Month-End Values - {result.strategy_name} ({start_year} to Present)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = PLOTS_DIR / "monthly" / f"{result.strategy_name}{suffix}_extended_{start_year}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved extended monthly plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Drawdown chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_drawdown(result: BacktestResult, suffix: str = "") -> Path:
    _setup_style()
    eq = result.equity_curve.copy()
    dates = pd.to_datetime(eq["date"])
    equity = eq["equity"].values.astype(float)

    running_max = np.maximum.accumulate(equity)
    drawdown = (running_max - equity) / running_max

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[2, 1],
                                    sharex=True, gridspec_kw={"hspace": 0.08})

    ax1.plot(dates, equity, linewidth=1.0, color=STRATEGY_COLORS[0],
             label=result.strategy_name)
    ax1.fill_between(dates, equity, alpha=0.08, color=STRATEGY_COLORS[0])
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.set_title(f"Equity & Drawdown - {result.strategy_name}")
    ax1.legend(loc="upper left")

    ax2.fill_between(dates, -drawdown * 100, 0, color="#ef4444", alpha=0.5)
    ax2.plot(dates, -drawdown * 100, linewidth=0.8, color="#ef4444")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    max_dd_idx = np.argmax(drawdown)
    max_dd_val = drawdown[max_dd_idx]
    max_dd_date = dates.iloc[max_dd_idx]
    ax2.annotate(f"Max DD: {max_dd_val:.1%}",
                 xy=(max_dd_date, -max_dd_val * 100),
                 xytext=(30, -20), textcoords="offset points",
                 fontsize=9, color="#ef4444", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2))

    fig.autofmt_xdate()
    path = PLOTS_DIR / "drawdowns" / f"{result.strategy_name}{suffix}_drawdown.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved drawdown plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Aggregate comparison (all strategies on one chart)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_aggregate_comparison(strategy_results: list[BacktestResult],
                              benchmarks: list[BacktestResult]) -> Path:
    _setup_style()
    fig, ax = plt.subplots(figsize=(16, 8))

    for i, result in enumerate(strategy_results):
        eq = result.equity_curve
        dates = pd.to_datetime(eq["date"])
        start_val = eq["equity"].iloc[0]
        color = STRATEGY_COLORS[i % len(STRATEGY_COLORS)]
        ax.plot(dates, eq["equity"] / start_val, linewidth=1.3,
                label=result.strategy_name, color=color)

    for bm in benchmarks:
        bm_eq = bm.equity_curve
        bm_dates = pd.to_datetime(bm_eq["date"])
        bm_start = bm_eq["equity"].iloc[0]
        color = BENCHMARK_COLORS.get(bm.strategy_name, "#9ca3af")
        ax.plot(bm_dates, bm_eq["equity"] / bm_start, linewidth=1.5,
                alpha=0.6, color=color, label=bm.strategy_name, linestyle="--")

    ax.set_title("All Strategies vs Benchmarks (Normalized)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Growth ($1)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = PLOTS_DIR / "equity_curves" / "aggregate_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved aggregate comparison plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sweep: top-N equity comparison
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_top_n_equity(results: list[BacktestResult], top_n: int = 5,
                      title: str = "Top Sweep Results",
                      filename: str = "sweep_top5_equity.png") -> Path:
    _setup_style()
    fig, ax = plt.subplots(figsize=(16, 8))

    for i, result in enumerate(results[:top_n]):
        eq = result.equity_curve
        dates = pd.to_datetime(eq["date"])
        start_val = eq["equity"].iloc[0]
        color = STRATEGY_COLORS[i % len(STRATEGY_COLORS)]
        label = result.strategy_name
        if result.params:
            short_params = ", ".join(f"{k}={v}" for k, v in list(result.params.items())[:3])
            label = f"{label} ({short_params})"
        ax.plot(dates, eq["equity"] / start_val, linewidth=1.2,
                label=label, color=color, alpha=0.85)

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Growth ($1)")
    ax.legend(loc="upper left", fontsize=7, ncol=1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    path = PLOTS_DIR / "equity_curves" / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved top-N equity plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sweep: IS vs OOS scatter
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_is_vs_oos_scatter(sweep_df: pd.DataFrame, metric: str = "sharpe",
                           strategy_name: str = "") -> Path:
    _setup_style()
    is_col = f"is_{metric}"
    oos_col = f"oos_{metric}"
    if is_col not in sweep_df.columns or oos_col not in sweep_df.columns:
        logger.warning(f"Columns {is_col}/{oos_col} not found in sweep results")
        return Path()

    fig, ax = plt.subplots(figsize=(10, 8))

    is_vals = sweep_df[is_col].values
    oos_vals = sweep_df[oos_col].values

    if "overfit_flag" in sweep_df.columns:
        colors = ["#ef4444" if f else "#22c55e" for f in sweep_df["overfit_flag"]]
    else:
        colors = "#1f77b4"

    ax.scatter(is_vals, oos_vals, c=colors, alpha=0.6, edgecolors="white", linewidth=0.5, s=50)

    all_vals = np.concatenate([is_vals[np.isfinite(is_vals)], oos_vals[np.isfinite(oos_vals)]])
    if len(all_vals) > 0:
        lo, hi = all_vals.min(), all_vals.max()
        margin = (hi - lo) * 0.1
        ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
                "k--", alpha=0.3, linewidth=1, label="IS = OOS")

    ax.set_xlabel(f"In-Sample {metric.title()}")
    ax.set_ylabel(f"Out-of-Sample {metric.title()}")
    ax.set_title(f"IS vs OOS {metric.title()} - {strategy_name}\n"
                 f"(red = likely overfit, green = stable)")
    ax.legend()

    path = PLOTS_DIR / "heatmaps" / f"{strategy_name}_is_vs_oos_{metric}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved IS vs OOS scatter: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sweep: heatmap
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_sweep_heatmap(sweep_df: pd.DataFrame, param_x: str, param_y: str,
                       metric: str = "sharpe", strategy_name: str = "") -> Path:
    _setup_style()
    if param_x not in sweep_df.columns or param_y not in sweep_df.columns:
        logger.warning(f"Params {param_x}/{param_y} not in sweep results")
        return Path()

    pivot = sweep_df.pivot_table(index=param_y, columns=param_x, values=metric)
    if pivot.empty:
        return Path()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(v) for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(v) for v in pivot.index])
    ax.set_xlabel(param_x)
    ax.set_ylabel(param_y)
    ax.set_title(f"Sweep Heatmap: {metric} - {strategy_name}")
    fig.colorbar(im)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    path = PLOTS_DIR / "heatmaps" / f"{strategy_name}_{param_x}_vs_{param_y}_{metric}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved heatmap: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Walk-forward: segment train/val comparison
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_wf_segments(wf_result) -> Path:
    """Plot train vs validation Sharpe across walk-forward segments."""
    _setup_style()
    segments = wf_result.segments
    if not segments:
        return Path()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                    gridspec_kw={"hspace": 0.3})

    seg_labels = [f"Seg {s.segment_id + 1}\n{s.train_start[:7]}\nto\n{s.val_end[:7]}"
                  for s in segments]
    x = range(len(segments))

    # Top: Sharpe comparison
    train_sharpes = [s.train_metrics.get("sharpe", 0) for s in segments]
    val_sharpes = [s.val_metrics.get("sharpe", 0) for s in segments]
    bm_train = [s.train_bm_metrics.get("sharpe", 0) for s in segments]
    bm_val = [s.val_bm_metrics.get("sharpe", 0) for s in segments]

    width = 0.2
    ax1.bar([i - 1.5*width for i in x], train_sharpes, width,
            label="Train Sharpe", color="#1f77b4", alpha=0.8)
    ax1.bar([i - 0.5*width for i in x], val_sharpes, width,
            label="Val Sharpe", color="#ff7f0e", alpha=0.8)
    ax1.bar([i + 0.5*width for i in x], bm_train, width,
            label="TQQQ Train", color="#22c55e", alpha=0.5)
    ax1.bar([i + 1.5*width for i in x], bm_val, width,
            label="TQQQ Val", color="#22c55e", alpha=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(seg_labels, fontsize=7)
    ax1.set_ylabel("Sharpe Ratio")
    ax1.set_title(f"Walk-Forward Segments - {wf_result.strategy_name}\n"
                  f"Robustness={wf_result.robustness_score:.3f}, "
                  f"Stability={wf_result.neighbor_stability:.3f}")
    ax1.legend(fontsize=8)
    ax1.axhline(y=0, color="gray", linewidth=0.5)

    # Bottom: CAGR comparison
    train_cagrs = [s.train_metrics.get("cagr", 0) for s in segments]
    val_cagrs = [s.val_metrics.get("cagr", 0) for s in segments]

    ax2.bar([i - width/2 for i in x], train_cagrs, width,
            label="Train CAGR", color="#1f77b4", alpha=0.8)
    ax2.bar([i + width/2 for i in x], val_cagrs, width,
            label="Val CAGR", color="#ff7f0e", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(seg_labels, fontsize=7)
    ax2.set_ylabel("CAGR")
    ax2.set_title("CAGR: Training vs Validation")
    ax2.legend(fontsize=8)
    ax2.axhline(y=0, color="gray", linewidth=0.5)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    path = PLOTS_DIR / "walk_forward" / f"wf_segments_{wf_result.strategy_name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved WF segments plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Walk-forward: robustness summary bar chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_robustness_summary(wf_results: list) -> Path:
    """Horizontal bar chart of robustness scores for top strategies."""
    _setup_style()
    if not wf_results:
        return Path()

    fig, ax = plt.subplots(figsize=(12, max(6, len(wf_results) * 0.4)))

    names = []
    scores = []
    stabilities = []
    oos_scores = []
    colors = []

    for r in reversed(wf_results):  # reversed so best is on top
        short_params = ", ".join(f"{k}={v}" for k, v in list(r.params.items())[:3])
        label = f"{r.strategy_name} ({short_params})"
        names.append(label)
        scores.append(r.robustness_score)
        stabilities.append(r.neighbor_stability)
        oos_scores.append(r.oos_consistency)
        colors.append("#22c55e" if r.beats_tqqq else "#6b7280")

    y = range(len(names))

    ax.barh(y, scores, height=0.6, color=colors, alpha=0.8, label="Robustness")
    ax.barh(y, stabilities, height=0.3, color="#1f77b4", alpha=0.5,
            label="Stability", left=0)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Score")
    ax.set_title("Walk-Forward Robustness Scores\n(green = beats TQQQ, gray = does not)")
    ax.legend(fontsize=8)
    ax.axvline(x=0.40, color="#ef4444", linewidth=1, linestyle="--",
               alpha=0.5, label="Min threshold")
    ax.set_xlim(0, 1.05)

    path = PLOTS_DIR / "walk_forward" / "wf_robustness_summary.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved robustness summary: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Walk-forward: final selected strategy vs TQQQ
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def plot_final_vs_tqqq(strategy_result: BacktestResult,
                       bm_tqqq: BacktestResult,
                       bm_qqq: BacktestResult | None = None) -> Path:
    """Plot the final selected strategy vs TQQQ B&H over full history."""
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1],
                                    sharex=True, gridspec_kw={"hspace": 0.08})

    # Strategy
    eq = strategy_result.equity_curve
    dates = pd.to_datetime(eq["date"])
    start_val = eq["equity"].iloc[0]
    strat_norm = eq["equity"].values / start_val
    ax1.plot(dates, strat_norm, linewidth=2.0,
             label=strategy_result.strategy_name, color="#1f77b4")

    # TQQQ benchmark
    bm_eq = bm_tqqq.equity_curve
    bm_dates = pd.to_datetime(bm_eq["date"])
    bm_start = bm_eq["equity"].iloc[0]
    tqqq_norm = bm_eq["equity"].values / bm_start
    ax1.plot(bm_dates, tqqq_norm, linewidth=1.5,
             label="TQQQ B&H", color="#22c55e", linestyle="--", alpha=0.7)

    # QQQ benchmark
    if bm_qqq is not None:
        qqq_eq = bm_qqq.equity_curve
        qqq_dates = pd.to_datetime(qqq_eq["date"])
        qqq_start = qqq_eq["equity"].iloc[0]
        ax1.plot(qqq_dates, qqq_eq["equity"].values / qqq_start, linewidth=1.0,
                 label="QQQ B&H", color="#f59e0b", linestyle=":", alpha=0.6)

    ax1.set_ylabel("Normalized Growth ($1)")
    ax1.set_title(f"Final Strategy vs TQQQ Buy-and-Hold\n{strategy_result.strategy_name}")
    ax1.legend(fontsize=10)
    ax1.set_yscale("log")

    # Add metrics annotation
    s_m = strategy_result.metrics
    b_m = bm_tqqq.metrics
    textstr = (f"Strategy: CAGR={s_m.get('cagr',0):.1%}, "
               f"Sharpe={s_m.get('sharpe',0):.2f}, "
               f"MaxDD={s_m.get('max_drawdown',0):.1%}\n"
               f"TQQQ B&H: CAGR={b_m.get('cagr',0):.1%}, "
               f"Sharpe={b_m.get('sharpe',0):.2f}, "
               f"MaxDD={b_m.get('max_drawdown',0):.1%}")
    ax1.text(0.02, 0.05, textstr, transform=ax1.transAxes, fontsize=9,
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Bottom: relative performance (strategy / TQQQ)
    # Align to same dates
    min_len = min(len(strat_norm), len(tqqq_norm))
    relative = strat_norm[:min_len] / tqqq_norm[:min_len]
    ax2.plot(dates[:min_len], relative, linewidth=1.0, color="#9467bd")
    ax2.fill_between(dates[:min_len], relative, 1.0,
                     where=relative >= 1.0, color="#22c55e", alpha=0.2)
    ax2.fill_between(dates[:min_len], relative, 1.0,
                     where=relative < 1.0, color="#ef4444", alpha=0.2)
    ax2.axhline(y=1.0, color="gray", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Strategy / TQQQ")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.autofmt_xdate()
    path = PLOTS_DIR / "walk_forward" / "wf_final_vs_tqqq.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved final vs TQQQ plot: {path}")
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Master entry point: generate ALL plots for one strategy
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def generate_all_plots(result: BacktestResult, benchmarks: list[BacktestResult],
                       suffix: str = "") -> list[Path]:
    """Generate the full suite of plots for a single strategy backtest."""
    paths: list[Path] = []

    paths.append(plot_equity_curve(result, suffix))
    paths.append(plot_strategy_vs_benchmarks(result, benchmarks, suffix))

    eq = result.equity_curve
    dates = pd.to_datetime(eq["date"])
    years = sorted(dates.dt.year.unique())

    if len(years) >= 2:
        recent_year = years[-2]
        p = plot_monthly_values(result, recent_year, suffix)
        if p and p != Path():
            paths.append(p)

    if len(years) >= 3:
        mid_year = years[len(years) // 2]
        p = plot_extended_monthly(result, mid_year, suffix)
        if p and p != Path():
            paths.append(p)

    paths.append(plot_drawdown(result, suffix))

    return [p for p in paths if p and p.exists()]
