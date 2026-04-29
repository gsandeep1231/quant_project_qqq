#!/usr/bin/env python3
"""Run parameter sweeps with in-sample / out-of-sample overfitting guard.

For each strategy in config/strategy_grid.yaml:
  1. Split data into IS (70%) and OOS (30%)
  2. Run every parameter combination on IS
  3. Run the same combinations on OOS
  4. Flag combinations where OOS Sharpe degrades > threshold vs IS
  5. Save per-strategy sweep CSV, heatmaps, and IS-vs-OOS scatter
  6. Save master sweep summary with IS/OOS columns + overfit flag
  7. Plot top-N equity curves on full data
"""

import logging
import sys
import itertools
from pathlib import Path

import yaml
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    INITIAL_CAPITAL, PROJECT_ROOT,
    SWEEP_OOS_FRACTION, SWEEP_TOP_N, SWEEP_OVERFIT_THRESHOLD,
)
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, split_data, BacktestResult
from engine.metrics import compute_benchmark_relative
from strategies import get_registry
from reports.report_generator import save_strategy_report
from reports.plotter import (
    plot_sweep_heatmap, plot_top_n_equity, plot_is_vs_oos_scatter,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

RANKING_METRICS = ["sharpe", "cagr", "max_drawdown", "calmar", "sortino",
                   "ann_volatility", "total_return"]


def load_grid() -> dict:
    grid_path = PROJECT_ROOT / "config" / "strategy_grid.yaml"
    with open(grid_path) as f:
        return yaml.safe_load(f)


def _prefix_metrics(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def _run_combo(strategy_cls, params: dict, data: dict[str, pd.DataFrame],
               label: str) -> BacktestResult | None:
    try:
        strategy = strategy_cls(**params)
        return run_backtest(strategy, data, params=params)
    except Exception as e:
        logger.error(f"  Failed {label} {params}: {e}")
        return None


def main():
    logger.info("=== Starting Parameter Sweep (IS/OOS) ===")

    # ── Load and split data ───────────────────────────────────────────────
    raw_data = load_all_data()
    full_data = align_data(raw_data)
    is_data, oos_data = split_data(full_data, oos_fraction=SWEEP_OOS_FRACTION)

    logger.info(f"Full: {len(full_data['QQQ'])} bars, "
                f"IS: {len(is_data['QQQ'])} bars, "
                f"OOS: {len(oos_data['QQQ'])} bars")

    # ── TQQQ benchmark ────────────────────────────────────────────────────
    bm_tqqq = run_benchmark("BH_TQQQ", full_data, "TQQQ")

    # ── Load grid and registry ────────────────────────────────────────────
    grid = load_grid()
    registry = get_registry()

    all_sweep_rows: list[dict] = []
    all_full_results: list[BacktestResult] = []

    for strategy_name, param_grid in grid.items():
        if strategy_name not in registry:
            logger.warning(f"Strategy '{strategy_name}' not found, skipping")
            continue

        strategy_cls = registry.get(strategy_name)
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(itertools.product(*param_values))
        n_combos = len(combinations)

        logger.info(f"Sweeping {strategy_name}: {n_combos} combinations x 3 periods (IS/OOS/full)")

        strategy_rows: list[dict] = []

        for idx, combo in enumerate(combinations, 1):
            params = dict(zip(param_names, combo))
            tag = "_".join(f"{k}{v}" for k, v in params.items())

            if idx % 25 == 0 or idx == n_combos:
                logger.info(f"  {strategy_name} [{idx}/{n_combos}]")

            is_result = _run_combo(strategy_cls, params, is_data, f"{strategy_name}_IS")
            if is_result is None:
                continue

            oos_result = _run_combo(strategy_cls, params, oos_data, f"{strategy_name}_OOS")
            if oos_result is None:
                continue

            full_result = _run_combo(strategy_cls, params, full_data, f"{strategy_name}_FULL")
            if full_result is None:
                continue

            save_strategy_report(full_result, suffix=f"_{tag}")
            all_full_results.append(full_result)

            # ── Build row with IS/OOS/full metrics ────────────────────
            row: dict = {"strategy": strategy_name}
            row.update(params)
            row.update(_prefix_metrics(is_result.metrics, "is"))
            row.update(_prefix_metrics(oos_result.metrics, "oos"))
            row.update(_prefix_metrics(full_result.metrics, "full"))

            # Benchmark-relative metrics
            bm_rel = compute_benchmark_relative(full_result.metrics, bm_tqqq.metrics)
            row.update({f"vs_tqqq_{k}": v for k, v in bm_rel.items()
                         if isinstance(v, (int, float, bool))})

            # ── Overfitting guard ─────────────────────────────────────
            is_sharpe = is_result.metrics.get("sharpe", 0.0)
            oos_sharpe = oos_result.metrics.get("sharpe", 0.0)
            if is_sharpe > 0.01:
                sharpe_degradation = 1.0 - (oos_sharpe / is_sharpe)
            elif is_sharpe < -0.01 and oos_sharpe < is_sharpe:
                sharpe_degradation = 1.0
            else:
                sharpe_degradation = 0.0
            row["sharpe_degradation"] = round(sharpe_degradation, 4)
            row["overfit_flag"] = sharpe_degradation > SWEEP_OVERFIT_THRESHOLD

            strategy_rows.append(row)

        if not strategy_rows:
            continue

        sweep_df = pd.DataFrame(strategy_rows)
        all_sweep_rows.extend(strategy_rows)

        # ── Per-strategy outputs ──────────────────────────────────────
        sweep_path = PROJECT_ROOT / "output" / "summaries" / f"{strategy_name}_sweep.csv"
        sweep_df.sort_values("full_sharpe", ascending=False).to_csv(sweep_path, index=False)
        logger.info(f"Saved sweep results: {sweep_path}")

        if len(param_names) >= 2:
            for i in range(len(param_names)):
                for j in range(i + 1, len(param_names)):
                    for metric in ["full_sharpe", "full_cagr", "full_max_drawdown"]:
                        plot_sweep_heatmap(sweep_df, param_names[i], param_names[j],
                                           metric=metric, strategy_name=strategy_name)

        plot_is_vs_oos_scatter(sweep_df, metric="sharpe", strategy_name=strategy_name)
        plot_is_vs_oos_scatter(sweep_df, metric="cagr", strategy_name=strategy_name)

        best = sweep_df.sort_values("full_sharpe", ascending=False).iloc[0]
        logger.info(f"  Best {strategy_name}: "
                    f"IS_Sharpe={best['is_sharpe']:.2f}, "
                    f"OOS_Sharpe={best['oos_sharpe']:.2f}, "
                    f"Full_Sharpe={best['full_sharpe']:.2f}, "
                    f"Overfit={'YES' if best['overfit_flag'] else 'no'}")

    # ── Master sweep summary ──────────────────────────────────────────────
    if not all_sweep_rows:
        logger.warning("No sweep results to summarize")
        return

    master_df = pd.DataFrame(all_sweep_rows)

    master_path = PROJECT_ROOT / "output" / "summaries" / "sweep_master_summary.csv"
    master_sorted = master_df.sort_values("full_sharpe", ascending=False).reset_index(drop=True)
    master_sorted.insert(0, "rank", range(1, len(master_sorted) + 1))
    master_sorted.to_csv(master_path, index=False)
    logger.info(f"Saved master sweep summary: {master_path}")

    top_n_df = master_sorted.head(SWEEP_TOP_N)
    top_path = PROJECT_ROOT / "output" / "summaries" / f"sweep_top_{SWEEP_TOP_N}.csv"
    top_n_df.to_csv(top_path, index=False)
    logger.info(f"Saved top-{SWEEP_TOP_N}: {top_path}")

    # Top-N equity curve chart
    top_names_params = set()
    top_results: list[BacktestResult] = []
    for _, row in top_n_df.iterrows():
        name = row["strategy"]
        for r in all_full_results:
            if r.strategy_name == name and r not in top_results:
                match = all(r.params.get(k) == row.get(k) for k in r.params)
                if match:
                    top_results.append(r)
                    break
    if top_results:
        plot_top_n_equity(top_results, top_n=5,
                          title="Top 5 Sweep Results (Full Period)",
                          filename="sweep_top5_equity.png")
        if len(top_results) > 5:
            plot_top_n_equity(top_results, top_n=SWEEP_TOP_N,
                              title=f"Top {SWEEP_TOP_N} Sweep Results (Full Period)",
                              filename=f"sweep_top{SWEEP_TOP_N}_equity.png")

    logger.info("=== Parameter Sweep Complete ===")

    _print_top_table(master_sorted, SWEEP_TOP_N)
    _print_overfit_warnings(master_sorted)


def _print_top_table(df: pd.DataFrame, top_n: int) -> None:
    print("\n" + "=" * 130)
    print(f"TOP {top_n} PARAMETER COMBINATIONS (by Full-Period Sharpe)")
    print("=" * 130)
    print(f"{'#':<4} {'Strategy':<22} {'IS_Sharpe':>10} {'OOS_Sharpe':>11} {'Full_Sharpe':>12} "
          f"{'Full_CAGR':>10} {'Full_MaxDD':>11} {'Degradation':>12} {'Overfit':>8}")
    print("-" * 130)
    for _, row in df.head(top_n).iterrows():
        flag = "YES" if row.get("overfit_flag", False) else ""
        print(f"{int(row['rank']):<4} {row['strategy']:<22} "
              f"{row.get('is_sharpe', 0):>10.2f} {row.get('oos_sharpe', 0):>11.2f} "
              f"{row.get('full_sharpe', 0):>12.2f} {row.get('full_cagr', 0):>9.1%} "
              f"{row.get('full_max_drawdown', 0):>10.1%} "
              f"{row.get('sharpe_degradation', 0):>11.1%} {flag:>8}")
    print("=" * 130)


def _print_overfit_warnings(df: pd.DataFrame) -> None:
    if "overfit_flag" not in df.columns:
        print("\nNo overfitting warnings.")
        return
    overfit = df[df["overfit_flag"] == True]
    if overfit.empty:
        print("\nNo overfitting warnings.")
        return
    n_total = len(df)
    n_overfit = len(overfit)
    print(f"\nOVERFIT WARNING: {n_overfit}/{n_total} combinations "
          f"({n_overfit / n_total:.0%}) show >50% Sharpe degradation OOS")
    print("These parameter sets may not generalize to live trading.\n")


if __name__ == "__main__":
    main()
