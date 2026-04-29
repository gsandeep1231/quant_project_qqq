#!/usr/bin/env python3
"""Walk-forward optimization with robustness scoring and final strategy selection.

This is the primary research workflow runner. It:
  1. Loads all multi-indicator combo strategies and their parameter grids
  2. Runs walk-forward optimization (5-year train, 2-year val, rolling)
  3. Evaluates parameter stability and neighbor sensitivity
  4. Computes robustness scores penalizing overfitting
  5. Runs the best candidates on full history
  6. Compares everything against TQQQ buy-and-hold
  7. Produces final strategy selection report with recommendations
"""

import logging
import sys
import itertools
from pathlib import Path

import yaml
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    PROJECT_ROOT, INITIAL_CAPITAL,
    WF_TRAIN_YEARS, WF_VAL_YEARS, WF_STEP_YEARS, WF_MIN_TRAIN_BARS,
    WF_DIR, SUMMARIES_DIR, PLOTS_DIR,
)
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, BacktestResult
from engine.metrics import compute_benchmark_relative
from engine.walk_forward import (
    run_walk_forward, WFResult,
)
from strategies import get_registry
from reports.report_generator import save_strategy_report
from reports.plotter import (
    plot_wf_segments, plot_robustness_summary,
    plot_final_vs_tqqq, plot_top_n_equity,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_combo_grid() -> dict:
    grid_path = PROJECT_ROOT / "config" / "combo_grid.yaml"
    with open(grid_path) as f:
        return yaml.safe_load(f)


def main():
    logger.info("=== Walk-Forward Optimization ===")
    logger.info(f"Train: {WF_TRAIN_YEARS}yr, Val: {WF_VAL_YEARS}yr, "
                f"Step: {WF_STEP_YEARS}yr")

    # ── Load data ──────────────────────────────────────────────────────────
    raw_data = load_all_data()
    full_data = align_data(raw_data)
    logger.info(f"Full data: {len(full_data['QQQ'])} bars")

    # ── TQQQ benchmark on full period ──────────────────────────────────────
    bm_tqqq = run_benchmark("BH_TQQQ", full_data, "TQQQ")
    bm_qqq = run_benchmark("BH_QQQ", full_data, "QQQ")
    logger.info(f"TQQQ B&H: CAGR={bm_tqqq.metrics['cagr']:.2%}, "
                f"Sharpe={bm_tqqq.metrics['sharpe']:.2f}, "
                f"MaxDD={bm_tqqq.metrics['max_drawdown']:.2%}")
    logger.info(f"QQQ  B&H: CAGR={bm_qqq.metrics['cagr']:.2%}, "
                f"Sharpe={bm_qqq.metrics['sharpe']:.2f}, "
                f"MaxDD={bm_qqq.metrics['max_drawdown']:.2%}")

    # ── Load grid and registry ─────────────────────────────────────────────
    grid = load_combo_grid()
    registry = get_registry()

    all_wf_results: list[WFResult] = []

    for strategy_name, param_grid in grid.items():
        if strategy_name not in registry:
            logger.warning(f"Strategy '{strategy_name}' not found, skipping")
            continue

        strategy_cls = registry.get(strategy_name)
        n_combos = 1
        for vals in param_grid.values():
            n_combos *= len(vals)
        logger.info(f"\n{'='*60}")
        logger.info(f"Strategy: {strategy_name} ({n_combos} combinations)")
        logger.info(f"{'='*60}")

        wf_results = run_walk_forward(
            strategy_cls, param_grid, full_data,
            train_years=WF_TRAIN_YEARS,
            val_years=WF_VAL_YEARS,
            step_years=WF_STEP_YEARS,
            min_train_bars=WF_MIN_TRAIN_BARS,
            top_n_params=5,
        )

        if not wf_results:
            logger.warning(f"  No results for {strategy_name}")
            continue

        all_wf_results.extend(wf_results)

        # Log top results for this strategy
        for i, r in enumerate(wf_results[:3]):
            bm_rel = compute_benchmark_relative(r.full_metrics, bm_tqqq.metrics)
            logger.info(
                f"  #{i+1} Robustness={r.robustness_score:.3f} "
                f"Stability={r.neighbor_stability:.3f} "
                f"Full_Sharpe={r.full_metrics.get('sharpe', 0):.2f} "
                f"Full_CAGR={r.full_metrics.get('cagr', 0):.2%} "
                f"BeatsTQQQ={'YES' if r.beats_tqqq else 'no'} "
                f"ExcessCAGR={bm_rel['excess_cagr']:.2%}"
            )

    if not all_wf_results:
        logger.warning("No walk-forward results to report")
        return

    # ── Sort all results by robustness ─────────────────────────────────────
    all_wf_results.sort(key=lambda r: r.robustness_score, reverse=True)

    # ── Save full WF results CSV ───────────────────────────────────────────
    wf_rows = []
    for r in all_wf_results:
        bm_rel = compute_benchmark_relative(r.full_metrics, bm_tqqq.metrics)
        row = {
            "strategy": r.strategy_name,
            "robustness_score": r.robustness_score,
            "neighbor_stability": r.neighbor_stability,
            "oos_consistency": r.oos_consistency,
            "beats_tqqq": r.beats_tqqq,
            "indicators": ", ".join(r.indicators_used),
            "n_segments": len(r.segments),
        }
        row.update({f"full_{k}": v for k, v in r.full_metrics.items()
                     if isinstance(v, (int, float))})
        row.update({f"avg_train_{k}": v for k, v in r.train_metrics_avg.items()})
        row.update({f"avg_val_{k}": v for k, v in r.val_metrics_avg.items()})
        row.update({f"vs_tqqq_{k}": v for k, v in bm_rel.items()
                     if isinstance(v, (int, float, bool))})
        row.update(r.params)
        wf_rows.append(row)

    wf_df = pd.DataFrame(wf_rows)
    wf_path = WF_DIR / "walk_forward_results.csv"
    wf_df.to_csv(wf_path, index=False)
    logger.info(f"Saved walk-forward results: {wf_path}")

    # ── Final strategy selection ───────────────────────────────────────────
    selection = _select_final_strategies(all_wf_results, bm_tqqq)

    # Save selection report
    sel_path = WF_DIR / "final_strategy_selection.csv"
    sel_df = pd.DataFrame(selection)
    sel_df.to_csv(sel_path, index=False)
    logger.info(f"Saved strategy selection: {sel_path}")

    # ── Generate reports for top strategies ────────────────────────────────
    top_results = []
    for r in all_wf_results[:10]:
        if r.full_result is not None:
            save_strategy_report(r.full_result, suffix="_wf")
            top_results.append(r.full_result)

    # ── Plots ──────────────────────────────────────────────────────────────
    if top_results:
        plot_top_n_equity(top_results, top_n=5,
                          title="Top 5 Walk-Forward Strategies (Full Period)",
                          filename="wf_top5_equity.png")

    # Walk-forward segment charts for best strategy
    if all_wf_results:
        best = all_wf_results[0]
        plot_wf_segments(best)
        plot_robustness_summary(all_wf_results[:20])

        # Final vs TQQQ comparison
        if best.full_result is not None:
            plot_final_vs_tqqq(best.full_result, bm_tqqq, bm_qqq)

    # ── Print summary tables ───────────────────────────────────────────────
    _print_selection_table(selection)
    _print_top_table(all_wf_results[:15], bm_tqqq)

    logger.info("=== Walk-Forward Optimization Complete ===")


def _select_final_strategies(results: list[WFResult],
                              bm_tqqq: BacktestResult) -> list[dict]:
    """Select final strategies across multiple criteria."""
    selection = []

    # Best by robustness (recommended deployment candidate)
    best_robust = results[0]
    selection.append(_selection_entry(
        best_robust, bm_tqqq, "Recommended (most robust)"))

    # Best by full-history CAGR outperformance vs TQQQ
    tqqq_beaters = [r for r in results if r.beats_tqqq]
    if tqqq_beaters:
        best_outperform = max(tqqq_beaters,
                              key=lambda r: r.full_metrics.get("cagr", 0))
        selection.append(_selection_entry(
            best_outperform, bm_tqqq, "Best TQQQ outperformance (CAGR)"))

    # Best by full Sharpe
    best_sharpe = max(results, key=lambda r: r.full_metrics.get("sharpe", 0))
    selection.append(_selection_entry(
        best_sharpe, bm_tqqq, "Best full-history Sharpe"))

    # Best by Calmar (return/drawdown)
    best_calmar = max(results, key=lambda r: r.full_metrics.get("calmar", 0))
    selection.append(_selection_entry(
        best_calmar, bm_tqqq, "Best Calmar ratio"))

    # Most stable across walk-forward segments
    best_stable = max(results, key=lambda r: r.oos_consistency)
    selection.append(_selection_entry(
        best_stable, bm_tqqq, "Most OOS-consistent"))

    return selection


def _selection_entry(r: WFResult, bm_tqqq: BacktestResult,
                     category: str) -> dict:
    bm_rel = compute_benchmark_relative(r.full_metrics, bm_tqqq.metrics)
    return {
        "category": category,
        "strategy": r.strategy_name,
        "params": str(r.params),
        "indicators": ", ".join(r.indicators_used),
        "robustness": r.robustness_score,
        "stability": r.neighbor_stability,
        "oos_consistency": r.oos_consistency,
        "full_cagr": r.full_metrics.get("cagr", 0),
        "full_sharpe": r.full_metrics.get("sharpe", 0),
        "full_calmar": r.full_metrics.get("calmar", 0),
        "full_maxdd": r.full_metrics.get("max_drawdown", 0),
        "beats_tqqq": r.beats_tqqq,
        "excess_cagr_vs_tqqq": bm_rel["excess_cagr"],
        "excess_sharpe_vs_tqqq": bm_rel["excess_sharpe"],
        "dd_improvement_vs_tqqq": bm_rel["drawdown_improvement"],
        "appears_overfit": r.robustness_score < 0.25,
    }


def _print_top_table(results: list[WFResult], bm_tqqq: BacktestResult) -> None:
    tqqq_cagr = bm_tqqq.metrics.get("cagr", 0)
    tqqq_sharpe = bm_tqqq.metrics.get("sharpe", 0)
    tqqq_maxdd = bm_tqqq.metrics.get("max_drawdown", 0)

    print("\n" + "=" * 140)
    print("WALK-FORWARD RESULTS (sorted by Robustness Score)")
    print("=" * 140)
    print(f"TQQQ B&H benchmark: CAGR={tqqq_cagr:.1%}, "
          f"Sharpe={tqqq_sharpe:.2f}, MaxDD={tqqq_maxdd:.1%}")
    print("-" * 140)
    print(f"{'#':<4} {'Strategy':<24} {'Robust':>8} {'Stabil':>8} {'OOS_C':>7} "
          f"{'Full_CAGR':>10} {'Full_Shrp':>10} {'Full_DD':>9} "
          f"{'Ex_CAGR':>9} {'BeatTQQQ':>9} {'Indicators'}")
    print("-" * 140)

    for i, r in enumerate(results, 1):
        bm_rel = compute_benchmark_relative(r.full_metrics, bm_tqqq.metrics)
        indicators = ", ".join(r.indicators_used[:4])
        print(f"{i:<4} {r.strategy_name:<24} "
              f"{r.robustness_score:>8.3f} "
              f"{r.neighbor_stability:>8.3f} "
              f"{r.oos_consistency:>7.3f} "
              f"{r.full_metrics.get('cagr', 0):>9.1%} "
              f"{r.full_metrics.get('sharpe', 0):>10.2f} "
              f"{r.full_metrics.get('max_drawdown', 0):>8.1%} "
              f"{bm_rel['excess_cagr']:>8.1%} "
              f"{'YES' if r.beats_tqqq else 'no':>9} "
              f"{indicators}")
    print("=" * 140)


def _print_selection_table(selection: list[dict]) -> None:
    print("\n" + "=" * 130)
    print("FINAL STRATEGY SELECTION")
    print("=" * 130)
    print(f"{'Category':<36} {'Strategy':<24} {'Robust':>8} {'CAGR':>8} "
          f"{'Sharpe':>8} {'MaxDD':>8} {'Ex_CAGR':>9} {'Overfit':>8}")
    print("-" * 130)
    for s in selection:
        overfit_flag = "WARNING" if s.get("appears_overfit") else ""
        print(f"{s['category']:<36} {s['strategy']:<24} "
              f"{s['robustness']:>8.3f} {s['full_cagr']:>7.1%} "
              f"{s['full_sharpe']:>8.2f} {s['full_maxdd']:>7.1%} "
              f"{s['excess_cagr_vs_tqqq']:>8.1%} {overfit_flag:>8}")
    print("=" * 130)
    print("\nRecommended deployment candidate: strategies with robustness > 0.40,")
    print("stable neighbors, positive excess CAGR vs TQQQ, and no overfit warning.")
    print()


if __name__ == "__main__":
    main()
