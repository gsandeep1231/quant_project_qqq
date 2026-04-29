#!/usr/bin/env python3
"""Find strategies that beat TQQQ buy-and-hold.

Simple, focused runner:
  1. Load data
  2. Compute TQQQ B&H benchmark
  3. Sweep aggressive strategies across parameter grids
  4. Keep only strategies that beat TQQQ on full history
  5. Validate with IS/OOS split
  6. Rank by excess CAGR vs TQQQ, then Sharpe, then drawdown
  7. Print clear results and generate comparison charts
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
    PROJECT_ROOT, INITIAL_CAPITAL, SUMMARIES_DIR, PLOTS_DIR,
    SWEEP_OOS_FRACTION,
)
from engine.data_loader import load_all_data, align_data
from engine.backtester import run_backtest, run_benchmark, split_data, BacktestResult
from engine.metrics import compute_benchmark_relative
from strategies import get_registry
from reports.report_generator import save_strategy_report
from reports.plotter import plot_final_vs_tqqq, plot_top_n_equity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_aggressive_grid() -> dict:
    grid_path = PROJECT_ROOT / "config" / "aggressive_grid.yaml"
    with open(grid_path) as f:
        return yaml.safe_load(f)


def _run_single(strategy_cls, params, data):
    try:
        strategy = strategy_cls(**params)
        return run_backtest(strategy, data, params=params)
    except Exception as e:
        logger.debug(f"Failed {params}: {e}")
        return None


def main():
    logger.info("=== Beat TQQQ: Aggressive Strategy Search ===")

    # ── Load data ──────────────────────────────────────────────────────────
    raw_data = load_all_data()
    full_data = align_data(raw_data)
    is_data, oos_data = split_data(full_data, oos_fraction=SWEEP_OOS_FRACTION)

    logger.info(f"Full: {len(full_data['QQQ'])} bars, "
                f"IS: {len(is_data['QQQ'])} bars, "
                f"OOS: {len(oos_data['QQQ'])} bars")

    # ── Benchmarks ─────────────────────────────────────────────────────────
    bm_tqqq = run_benchmark("BH_TQQQ", full_data, "TQQQ")
    bm_qqq = run_benchmark("BH_QQQ", full_data, "QQQ")
    bm_tqqq_is = run_benchmark("BH_TQQQ", is_data, "TQQQ")
    bm_tqqq_oos = run_benchmark("BH_TQQQ", oos_data, "TQQQ")

    tqqq_cagr = bm_tqqq.metrics["cagr"]
    tqqq_sharpe = bm_tqqq.metrics["sharpe"]
    tqqq_maxdd = bm_tqqq.metrics["max_drawdown"]

    logger.info(f"TQQQ B&H: CAGR={tqqq_cagr:.1%}, Sharpe={tqqq_sharpe:.2f}, MaxDD={tqqq_maxdd:.1%}")
    logger.info(f"QQQ  B&H: CAGR={bm_qqq.metrics['cagr']:.1%}")

    # ── Load grid and registry ─────────────────────────────────────────────
    grid = load_aggressive_grid()
    registry = get_registry()

    all_rows = []
    all_results = []  # (row_dict, full_result)

    for strategy_name, param_grid in grid.items():
        if strategy_name not in registry:
            logger.warning(f"Strategy '{strategy_name}' not found, skipping")
            continue

        strategy_cls = registry.get(strategy_name)
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combos = list(itertools.product(*param_values))
        logger.info(f"\nSweeping {strategy_name}: {len(combos)} combinations")

        for idx, combo in enumerate(combos, 1):
            params = dict(zip(param_names, combo))

            if idx % 50 == 0 or idx == len(combos):
                logger.info(f"  {strategy_name} [{idx}/{len(combos)}]")

            # Full period
            full_result = _run_single(strategy_cls, params, full_data)
            if full_result is None:
                continue

            full_m = full_result.metrics
            bm_rel = compute_benchmark_relative(full_m, bm_tqqq.metrics)

            # IS / OOS
            is_result = _run_single(strategy_cls, params, is_data)
            oos_result = _run_single(strategy_cls, params, oos_data)

            row = {
                "strategy": strategy_name,
                "full_cagr": full_m.get("cagr", 0),
                "full_sharpe": full_m.get("sharpe", 0),
                "full_sortino": full_m.get("sortino", 0),
                "full_calmar": full_m.get("calmar", 0),
                "full_maxdd": full_m.get("max_drawdown", 1),
                "full_total_return": full_m.get("total_return", 0),
                "full_final_equity": full_m.get("final_equity", 0),
                "excess_cagr": bm_rel["excess_cagr"],
                "excess_sharpe": bm_rel["excess_sharpe"],
                "dd_improvement": bm_rel["drawdown_improvement"],
                "beats_tqqq_cagr": bm_rel["outperforms_cagr"],
                "beats_tqqq_sharpe": bm_rel["outperforms_sharpe"],
                "better_dd": bm_rel["better_drawdown"],
            }
            row.update(params)

            if is_result is not None:
                is_rel = compute_benchmark_relative(is_result.metrics, bm_tqqq_is.metrics)
                row["is_cagr"] = is_result.metrics.get("cagr", 0)
                row["is_sharpe"] = is_result.metrics.get("sharpe", 0)
                row["is_beats_tqqq"] = is_rel["outperforms_cagr"]

            if oos_result is not None:
                oos_rel = compute_benchmark_relative(oos_result.metrics, bm_tqqq_oos.metrics)
                row["oos_cagr"] = oos_result.metrics.get("cagr", 0)
                row["oos_sharpe"] = oos_result.metrics.get("sharpe", 0)
                row["oos_beats_tqqq"] = oos_rel["outperforms_cagr"]

            all_rows.append(row)
            all_results.append((row, full_result))

    if not all_rows:
        logger.warning("No results")
        return

    # ── Build results DataFrame ────────────────────────────────────────────
    df = pd.DataFrame(all_rows)

    # ── Filter: strategies that beat TQQQ ──────────────────────────────────
    beats_df = df[df["beats_tqqq_cagr"] == True].copy()
    doesnt_beat = df[df["beats_tqqq_cagr"] == False].copy()

    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTS: {len(beats_df)} of {len(df)} combinations beat TQQQ CAGR")
    logger.info(f"{'='*60}")

    # ── Sort and save ──────────────────────────────────────────────────────
    # Primary ranking: excess CAGR, then Sharpe, then lower drawdown
    df_sorted = df.sort_values(
        ["beats_tqqq_cagr", "excess_cagr", "full_sharpe"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    df_sorted.insert(0, "rank", range(1, len(df_sorted) + 1))

    csv_path = SUMMARIES_DIR / "beat_tqqq_results.csv"
    df_sorted.to_csv(csv_path, index=False)
    logger.info(f"Saved all results: {csv_path}")

    if not beats_df.empty:
        beats_sorted = beats_df.sort_values("excess_cagr", ascending=False).reset_index(drop=True)
        beats_sorted.insert(0, "rank", range(1, len(beats_sorted) + 1))
        beats_path = SUMMARIES_DIR / "beat_tqqq_winners.csv"
        beats_sorted.to_csv(beats_path, index=False)
        logger.info(f"Saved winners: {beats_path}")

    # ── Save reports and plots for top strategies ──────────────────────────
    top_results_for_plot = []
    seen = set()
    for row_d, result in sorted(
        all_results,
        key=lambda x: x[0].get("excess_cagr", -999),
        reverse=True
    )[:10]:
        tag = f"{result.strategy_name}_{'_'.join(f'{k}{v}' for k,v in list(result.params.items())[:3])}"
        if tag not in seen:
            save_strategy_report(result, suffix="_beat")
            top_results_for_plot.append(result)
            seen.add(tag)

    if top_results_for_plot:
        plot_top_n_equity(top_results_for_plot, top_n=min(5, len(top_results_for_plot)),
                          title="Top Strategies vs TQQQ B&H",
                          filename="beat_tqqq_top5.png")

        # Plot best strategy vs TQQQ
        plot_final_vs_tqqq(top_results_for_plot[0], bm_tqqq, bm_qqq)

    # ── Print tables ───────────────────────────────────────────────────────
    _print_results(df_sorted, bm_tqqq)


def _print_results(df: pd.DataFrame, bm_tqqq: BacktestResult) -> None:
    tqqq_m = bm_tqqq.metrics
    print(f"\n{'='*140}")
    print(f"BEAT TQQQ SEARCH RESULTS")
    print(f"{'='*140}")
    print(f"TQQQ B&H: CAGR={tqqq_m['cagr']:.1%}, Sharpe={tqqq_m['sharpe']:.2f}, "
          f"MaxDD={tqqq_m['max_drawdown']:.1%}, Final=${tqqq_m['final_equity']:,.0f}")
    print(f"{'='*140}")
    print(f"{'#':<4} {'Strategy':<26} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8} "
          f"{'ExCAGR':>8} {'ExShrp':>8} {'DD_Impr':>8} {'Beat?':>6} {'OOS_Beat?':>10} {'Final$':>14}")
    print(f"{'-'*140}")

    for _, row in df.head(30).iterrows():
        beat = "YES" if row.get("beats_tqqq_cagr", False) else ""
        oos_beat = "YES" if row.get("oos_beats_tqqq", False) else ("no" if "oos_beats_tqqq" in row else "?")
        print(f"{int(row['rank']):<4} {row['strategy']:<26} "
              f"{row['full_cagr']:>7.1%} {row['full_sharpe']:>8.2f} "
              f"{row['full_maxdd']:>7.1%} {row['full_calmar']:>8.2f} "
              f"{row['excess_cagr']:>7.1%} {row['excess_sharpe']:>8.2f} "
              f"{row['dd_improvement']:>7.1%} {beat:>6} {oos_beat:>10} "
              f"{row['full_final_equity']:>13,.0f}")

    print(f"{'='*140}")

    # Summary
    n_total = len(df)
    n_beat = len(df[df["beats_tqqq_cagr"] == True])
    n_oos_beat = len(df[df.get("oos_beats_tqqq", False) == True]) if "oos_beats_tqqq" in df.columns else 0

    print(f"\nSummary: {n_beat}/{n_total} beat TQQQ on full history")
    if "oos_beats_tqqq" in df.columns:
        print(f"         {n_oos_beat}/{n_total} also beat TQQQ out-of-sample")

    if n_beat > 0:
        best = df[df["beats_tqqq_cagr"] == True].iloc[0]
        print(f"\nBEST OVERALL: {best['strategy']}")
        print(f"  CAGR: {best['full_cagr']:.1%} (TQQQ: {tqqq_m['cagr']:.1%}, excess: {best['excess_cagr']:+.1%})")
        print(f"  Sharpe: {best['full_sharpe']:.2f} (TQQQ: {tqqq_m['sharpe']:.2f})")
        print(f"  MaxDD: {best['full_maxdd']:.1%} (TQQQ: {tqqq_m['max_drawdown']:.1%})")
        print(f"  Final equity: ${best['full_final_equity']:,.0f} (TQQQ: ${tqqq_m['final_equity']:,.0f})")
    else:
        # Show closest to beating TQQQ
        print(f"\nNo strategy beat TQQQ CAGR. Closest:")
        best = df.iloc[0]
        print(f"  {best['strategy']}: CAGR={best['full_cagr']:.1%} "
              f"(TQQQ: {tqqq_m['cagr']:.1%}, gap: {best['excess_cagr']:+.1%})")
        print(f"  But MaxDD={best['full_maxdd']:.1%} vs TQQQ {tqqq_m['max_drawdown']:.1%} "
              f"(improvement: {best['dd_improvement']:+.1%})")
        print(f"\n  Consider: a strategy with similar CAGR but 60%+ less drawdown")
        print(f"  may still be preferable for live trading.")

    print()


if __name__ == "__main__":
    main()
