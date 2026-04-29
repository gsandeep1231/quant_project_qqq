"""Report generation: CSVs, summary tables, and automatic image generation.

Every call to save_strategy_report() generates CSVs.
Call generate_full_report() to generate CSVs + all plots in one step.
"""

import logging
from pathlib import Path

import pandas as pd

from engine.backtester import BacktestResult
from engine.metrics import compute_benchmark_relative
from config.settings import BACKTEST_DIR, METRICS_DIR, TRADES_DIR, SUMMARIES_DIR

logger = logging.getLogger(__name__)

RANKING_METRICS = ["sharpe", "cagr", "max_drawdown", "calmar", "sortino",
                   "ann_volatility", "total_return", "final_equity"]


def save_strategy_report(result: BacktestResult, suffix: str = "") -> dict[str, Path]:
    """Save equity curve, trades, and metrics CSVs for a single strategy."""
    tag = f"{result.strategy_name}{suffix}"
    paths: dict[str, Path] = {}

    eq_path = BACKTEST_DIR / f"{tag}_equity.csv"
    result.equity_curve.to_csv(eq_path, index=False)
    paths["equity"] = eq_path
    logger.info(f"Saved equity curve: {eq_path}")

    trades_path = TRADES_DIR / f"{tag}_trades.csv"
    result.trades.to_csv(trades_path, index=False)
    paths["trades"] = trades_path
    logger.info(f"Saved trades: {trades_path}")

    metrics_path = METRICS_DIR / f"{tag}_metrics.csv"
    metrics_df = pd.DataFrame([result.metrics])
    metrics_df.insert(0, "strategy", result.strategy_name)
    if result.params:
        metrics_df.insert(1, "params", str(result.params))
    metrics_df.to_csv(metrics_path, index=False)
    paths["metrics"] = metrics_path
    logger.info(f"Saved metrics: {metrics_path}")

    return paths


def generate_full_report(result: BacktestResult,
                         benchmarks: list[BacktestResult],
                         suffix: str = "") -> dict[str, Path | list[Path]]:
    """Generate CSVs + all plots for a strategy in one call."""
    from reports.plotter import generate_all_plots

    paths: dict[str, Path | list[Path]] = {}

    csv_paths = save_strategy_report(result, suffix)
    paths.update(csv_paths)

    plot_paths = generate_all_plots(result, benchmarks, suffix)
    paths["plots"] = plot_paths

    logger.info(f"Full report generated for {result.strategy_name}{suffix}: "
                f"{len(csv_paths)} CSVs, {len(plot_paths)} plots")
    return paths


def save_master_summary(results: list[BacktestResult],
                        filename: str = "master_summary.csv",
                        benchmark_result: BacktestResult | None = None) -> Path:
    """Save a master ranking summary of all strategies.

    If benchmark_result is provided (e.g. TQQQ B&H), adds benchmark-relative
    columns showing excess return, excess Sharpe, drawdown improvement, etc.
    """
    rows = []
    for r in results:
        row = {"strategy": r.strategy_name}
        row.update(r.metrics)
        if r.params:
            row["params"] = str(r.params)
        if benchmark_result is not None:
            bm_rel = compute_benchmark_relative(r.metrics, benchmark_result.metrics)
            for k, v in bm_rel.items():
                row[f"vs_tqqq_{k}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)

    # Primary sort: Sharpe descending
    if "sharpe" in df.columns:
        df_sorted = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
        df_sorted.insert(0, "rank", range(1, len(df_sorted) + 1))
    else:
        df_sorted = df

    primary_path = SUMMARIES_DIR / filename
    df_sorted.to_csv(primary_path, index=False)
    logger.info(f"Saved master summary (by Sharpe): {primary_path}")

    # Additional sorted views
    sort_configs = [
        ("cagr", False, "master_summary_by_cagr.csv"),
        ("max_drawdown", True, "master_summary_by_maxdd.csv"),
        ("calmar", False, "master_summary_by_calmar.csv"),
    ]
    for col, ascending, fname in sort_configs:
        if col in df.columns:
            view = df.sort_values(col, ascending=ascending).reset_index(drop=True)
            view.insert(0, "rank", range(1, len(view) + 1))
            path = SUMMARIES_DIR / fname
            view.to_csv(path, index=False)
            logger.info(f"Saved summary (by {col}): {path}")

    return primary_path
