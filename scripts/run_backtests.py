#!/usr/bin/env python3
"""Discover all strategies, run backtests, generate reports and plots."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import INITIAL_CAPITAL
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, BacktestResult
from engine.metrics import compute_benchmark_relative
from strategies import get_registry
from reports.report_generator import (
    save_strategy_report, generate_full_report, save_master_summary,
)
from reports.plotter import plot_aggregate_comparison

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=== Starting Backtest Run ===")

    # 1. Load and align data
    logger.info("Downloading / loading data...")
    raw_data = load_all_data()
    data = align_data(raw_data)
    logger.info(f"Data ready: {len(data['QQQ'])} bars")

    # 2. Run benchmarks
    logger.info("Running benchmarks...")
    bm_tqqq = run_benchmark("BH_TQQQ", data, "TQQQ", INITIAL_CAPITAL)
    bm_sqqq = run_benchmark("BH_SQQQ", data, "SQQQ", INITIAL_CAPITAL)
    bm_qqq = run_benchmark("BH_QQQ", data, "QQQ", INITIAL_CAPITAL)
    benchmarks = [bm_tqqq, bm_sqqq, bm_qqq]

    for bm in benchmarks:
        save_strategy_report(bm)
    logger.info("Benchmarks complete")

    # 3. Auto-discover and run all strategies
    registry = get_registry()
    logger.info(f"Registry contains {len(registry)} strategies: {registry.list_names()}")

    for info in registry.info():
        logger.info(f"  {info['name']}: {info['description']}")
        if info["params"]:
            logger.info(f"    params: {info['params']}")

    strategy_results: list[BacktestResult] = []

    for name, strategy_cls in registry:
        logger.info(f"Running backtest: {name}")
        try:
            strategy = strategy_cls()
            result = run_backtest(strategy, data)

            generate_full_report(result, benchmarks)

            strategy_results.append(result)
            logger.info(f"  {name}: CAGR={result.metrics['cagr']:.2%}, "
                        f"Sharpe={result.metrics['sharpe']:.2f}, "
                        f"MaxDD={result.metrics['max_drawdown']:.2%}")
        except Exception as e:
            logger.error(f"  Failed: {name}: {e}", exc_info=True)

    # 4. Aggregate comparison chart (all strategies + benchmarks)
    if strategy_results:
        plot_aggregate_comparison(strategy_results, benchmarks)

    # 5. Master summary with benchmark-relative metrics
    all_results = list(benchmarks) + strategy_results
    summary_path = save_master_summary(all_results, benchmark_result=bm_tqqq)

    logger.info("=== Backtest Run Complete ===")
    logger.info(f"Master summary: {summary_path}")

    _print_ranking(all_results, bm_tqqq)


def _print_ranking(results: list[BacktestResult],
                   bm_tqqq: BacktestResult) -> None:
    """Print a formatted ranking table to stdout."""
    tqqq_cagr = bm_tqqq.metrics.get("cagr", 0)
    print("\n" + "=" * 110)
    print(f"STRATEGY RANKING (by Sharpe) | TQQQ B&H CAGR={tqqq_cagr:.1%}")
    print("=" * 110)
    print(f"{'#':<4} {'Strategy':<28} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>8} "
          f"{'Sortino':>8} {'Calmar':>8} {'ExCAGR':>8} {'Final$':>12}")
    print("-" * 110)
    sorted_results = sorted(results, key=lambda r: r.metrics.get("sharpe", 0), reverse=True)
    for rank, r in enumerate(sorted_results, 1):
        m = r.metrics
        bm_rel = compute_benchmark_relative(m, bm_tqqq.metrics)
        print(f"{rank:<4} {r.strategy_name:<28} {m['cagr']:>7.1%} {m['sharpe']:>8.2f} "
              f"{m['max_drawdown']:>7.1%} {m['sortino']:>8.2f} {m['calmar']:>8.2f} "
              f"{bm_rel['excess_cagr']:>7.1%} {m['final_equity']:>11,.0f}")
    print("=" * 110)


if __name__ == "__main__":
    main()
