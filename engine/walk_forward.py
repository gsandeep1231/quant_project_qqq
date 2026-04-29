"""Walk-forward optimization engine with robustness scoring.

Supports:
  - Fixed N-year training window with validation period
  - Rolling walk-forward with configurable step size
  - Parameter stability / neighbor sensitivity checks
  - Robustness scoring that penalizes overfitting
  - Benchmark-relative metrics (vs TQQQ buy-and-hold)
"""

import logging
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine.backtester import run_backtest, run_benchmark, BacktestResult
from engine.metrics import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class WFSegment:
    """One walk-forward segment result."""
    segment_id: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_bars: int
    val_bars: int
    best_params: dict
    train_metrics: dict
    val_metrics: dict
    train_bm_metrics: dict  # TQQQ buy-and-hold on train period
    val_bm_metrics: dict    # TQQQ buy-and-hold on val period


@dataclass
class WFResult:
    """Complete walk-forward result for one strategy x param set."""
    strategy_name: str
    params: dict
    indicators_used: list[str]
    segments: list[WFSegment]
    full_metrics: dict
    full_bm_metrics: dict    # TQQQ B&H on full period
    robustness_score: float
    neighbor_stability: float
    oos_consistency: float
    train_metrics_avg: dict
    val_metrics_avg: dict
    beats_tqqq: bool
    full_result: BacktestResult | None = None


def split_by_date_range(data: dict[str, pd.DataFrame],
                        start_date: pd.Timestamp,
                        end_date: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Slice all DataFrames to a date range."""
    sliced = {}
    for ticker, df in data.items():
        dates = pd.to_datetime(df["Date"])
        mask = (dates >= start_date) & (dates <= end_date)
        sliced[ticker] = df[mask].reset_index(drop=True)
    return sliced


def walk_forward_splits(data: dict[str, pd.DataFrame],
                        train_years: int = 5,
                        val_years: int = 2,
                        step_years: int = 1,
                        min_train_bars: int = 1000
                        ) -> list[tuple[dict, dict, dict]]:
    """Generate (train_data, val_data, info) tuples for walk-forward.

    Returns list of (train_data, val_data, info_dict) where info has
    train_start, train_end, val_start, val_end.
    """
    ref = data["QQQ"]
    dates = pd.to_datetime(ref["Date"])
    first_date = dates.iloc[0]
    last_date = dates.iloc[-1]

    train_days = int(train_years * 252)
    val_days = int(val_years * 252)
    step_days = int(step_years * 252)

    splits = []
    offset = 0

    while True:
        train_start_idx = offset
        train_end_idx = offset + train_days - 1
        val_start_idx = train_end_idx + 1
        val_end_idx = val_start_idx + val_days - 1

        if train_end_idx >= len(dates) or val_start_idx >= len(dates):
            break

        val_end_idx = min(val_end_idx, len(dates) - 1)

        if train_end_idx - train_start_idx + 1 < min_train_bars:
            offset += step_days
            continue

        if val_end_idx - val_start_idx + 1 < 60:
            break

        train_start = dates.iloc[train_start_idx]
        train_end = dates.iloc[train_end_idx]
        val_start = dates.iloc[val_start_idx]
        val_end = dates.iloc[val_end_idx]

        train_data = split_by_date_range(data, train_start, train_end)
        val_data = split_by_date_range(data, val_start, val_end)

        info = {
            "train_start": str(train_start.date()),
            "train_end": str(train_end.date()),
            "val_start": str(val_start.date()),
            "val_end": str(val_end.date()),
            "train_bars": len(train_data["QQQ"]),
            "val_bars": len(val_data["QQQ"]),
        }
        splits.append((train_data, val_data, info))
        offset += step_days

    return splits


def _run_single(strategy_cls, params: dict,
                data: dict[str, pd.DataFrame]) -> BacktestResult | None:
    """Run one backtest, return result or None on failure."""
    try:
        strategy = strategy_cls(**params)
        return run_backtest(strategy, data, params=params)
    except Exception as e:
        logger.debug(f"Backtest failed for {params}: {e}")
        return None


def _get_tqqq_benchmark(data: dict[str, pd.DataFrame]) -> dict:
    """Get TQQQ buy-and-hold metrics on a data slice."""
    try:
        bm = run_benchmark("BH_TQQQ", data, "TQQQ")
        return bm.metrics
    except Exception:
        return {}


def compute_neighbor_stability(strategy_cls, best_params: dict,
                               param_grid: dict,
                               data: dict[str, pd.DataFrame],
                               metric: str = "sharpe") -> float:
    """Check how stable the metric is around the best parameter set.

    Perturbs each parameter to its neighboring grid values and measures
    how much the metric changes. Returns a stability score in [0, 1]
    where 1 = perfectly stable across neighbors.
    """
    best_result = _run_single(strategy_cls, best_params, data)
    if best_result is None:
        return 0.0
    best_val = best_result.metrics.get(metric, 0.0)
    if best_val == 0:
        return 0.5

    neighbor_vals = []
    for param_name, grid_values in param_grid.items():
        if param_name not in best_params:
            continue
        best_v = best_params[param_name]
        sorted_vals = sorted(grid_values)
        try:
            idx = sorted_vals.index(best_v)
        except ValueError:
            continue

        for neighbor_idx in [idx - 1, idx + 1]:
            if 0 <= neighbor_idx < len(sorted_vals):
                neighbor_params = dict(best_params)
                neighbor_params[param_name] = sorted_vals[neighbor_idx]
                r = _run_single(strategy_cls, neighbor_params, data)
                if r is not None:
                    neighbor_vals.append(r.metrics.get(metric, 0.0))

    if not neighbor_vals:
        return 0.5

    # Stability = 1 - mean_relative_deviation
    deviations = [abs(v - best_val) / (abs(best_val) + 1e-8) for v in neighbor_vals]
    mean_dev = np.mean(deviations)
    stability = max(0.0, 1.0 - mean_dev)
    return round(stability, 4)


def compute_robustness_score(train_sharpe: float, val_sharpe: float,
                             full_sharpe: float, neighbor_stability: float,
                             beats_tqqq_full: bool,
                             oos_weight: float = 0.40,
                             stability_weight: float = 0.30,
                             full_weight: float = 0.30) -> float:
    """Compute a composite robustness score.

    Components:
      1. OOS consistency: how well val Sharpe holds vs train Sharpe
      2. Neighbor stability: sensitivity to parameter perturbation
      3. Full-period quality: absolute Sharpe on full history

    Bonus if strategy beats TQQQ buy-and-hold on full history.
    """
    # OOS consistency: 1.0 if val >= train, decays as val drops below train
    if train_sharpe > 0.01:
        oos_ratio = val_sharpe / train_sharpe
        oos_score = min(1.0, max(0.0, oos_ratio))
    elif train_sharpe < -0.01:
        oos_score = 0.2 if val_sharpe > train_sharpe else 0.0
    else:
        oos_score = 0.5

    # Full-period quality normalized
    full_score = min(1.0, max(0.0, full_sharpe / 3.0))

    # Composite
    raw = (oos_weight * oos_score +
           stability_weight * neighbor_stability +
           full_weight * full_score)

    # Bonus for beating TQQQ
    if beats_tqqq_full:
        raw *= 1.15

    return round(min(1.0, raw), 4)


def run_walk_forward(strategy_cls, param_grid: dict,
                     full_data: dict[str, pd.DataFrame],
                     train_years: int = 5,
                     val_years: int = 2,
                     step_years: int = 1,
                     min_train_bars: int = 1000,
                     top_n_params: int = 5,
                     ranking_metric: str = "sharpe") -> list[WFResult]:
    """Run walk-forward optimization for one strategy across its parameter grid.

    For each walk-forward segment:
      1. Sweep all param combinations on training data
      2. Pick top params by training Sharpe
      3. Validate those top params on validation data
      4. Record train/val metrics and TQQQ benchmark

    After all segments, evaluate top params on full history and compute
    robustness scores.

    Returns list of WFResult sorted by robustness_score descending.
    """
    splits = walk_forward_splits(full_data, train_years, val_years,
                                 step_years, min_train_bars)
    if not splits:
        logger.warning(f"No walk-forward splits for {strategy_cls.name}")
        return []

    logger.info(f"Walk-forward: {len(splits)} segments for {strategy_cls.name}")

    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_combos = list(itertools.product(*param_values))
    n_combos = len(all_combos)
    logger.info(f"  {n_combos} parameter combinations")

    # Track per-param-combo results across segments
    combo_segments: dict[tuple, list[WFSegment]] = {}

    for seg_idx, (train_data, val_data, info) in enumerate(splits):
        logger.info(f"  Segment {seg_idx + 1}/{len(splits)}: "
                    f"train {info['train_start']}..{info['train_end']} "
                    f"({info['train_bars']} bars), "
                    f"val {info['val_start']}..{info['val_end']} "
                    f"({info['val_bars']} bars)")

        train_bm = _get_tqqq_benchmark(train_data)
        val_bm = _get_tqqq_benchmark(val_data)

        # Sweep on training data
        train_results: list[tuple[tuple, dict, BacktestResult]] = []
        for combo in all_combos:
            params = dict(zip(param_names, combo))
            result = _run_single(strategy_cls, params, train_data)
            if result is not None:
                train_results.append((combo, params, result))

        if not train_results:
            continue

        # Sort by ranking metric and pick top N
        train_results.sort(
            key=lambda x: x[2].metrics.get(ranking_metric, -999),
            reverse=True
        )
        top_combos = train_results[:top_n_params]

        # Validate top combos
        for combo, params, train_result in top_combos:
            val_result = _run_single(strategy_cls, params, val_data)
            if val_result is None:
                continue

            segment = WFSegment(
                segment_id=seg_idx,
                train_start=info["train_start"],
                train_end=info["train_end"],
                val_start=info["val_start"],
                val_end=info["val_end"],
                train_bars=info["train_bars"],
                val_bars=info["val_bars"],
                best_params=params,
                train_metrics=train_result.metrics,
                val_metrics=val_result.metrics,
                train_bm_metrics=train_bm,
                val_bm_metrics=val_bm,
            )

            if combo not in combo_segments:
                combo_segments[combo] = []
            combo_segments[combo].append(segment)

    if not combo_segments:
        return []

    # Evaluate each combo on full history and compute robustness
    full_bm = _get_tqqq_benchmark(full_data)
    full_bm_sharpe = full_bm.get("sharpe", 0.0)
    full_bm_cagr = full_bm.get("cagr", 0.0)

    results: list[WFResult] = []

    for combo, segments in combo_segments.items():
        params = dict(zip(param_names, combo))

        # Full-period backtest
        full_result = _run_single(strategy_cls, params, full_data)
        if full_result is None:
            continue

        full_metrics = full_result.metrics
        full_sharpe = full_metrics.get("sharpe", 0.0)
        full_cagr = full_metrics.get("cagr", 0.0)

        # Average train/val metrics across segments
        train_sharpes = [s.train_metrics.get("sharpe", 0) for s in segments]
        val_sharpes = [s.val_metrics.get("sharpe", 0) for s in segments]
        avg_train_sharpe = np.mean(train_sharpes) if train_sharpes else 0
        avg_val_sharpe = np.mean(val_sharpes) if val_sharpes else 0

        avg_train = _avg_metrics([s.train_metrics for s in segments])
        avg_val = _avg_metrics([s.val_metrics for s in segments])

        # OOS consistency: how consistently val Sharpe holds up
        if len(val_sharpes) > 1:
            oos_consistency = 1.0 - (np.std(val_sharpes) / (np.mean(np.abs(val_sharpes)) + 1e-8))
            oos_consistency = max(0.0, min(1.0, oos_consistency))
        else:
            oos_consistency = 0.5

        # Neighbor stability on full data
        neighbor_stab = compute_neighbor_stability(
            strategy_cls, params, param_grid, full_data, metric=ranking_metric
        )

        beats_tqqq = full_cagr > full_bm_cagr and full_sharpe > 0

        # Identify indicators used
        indicators_used = _detect_indicators(params, strategy_cls)

        robustness = compute_robustness_score(
            avg_train_sharpe, avg_val_sharpe, full_sharpe,
            neighbor_stab, beats_tqqq,
        )

        wf_result = WFResult(
            strategy_name=strategy_cls.name,
            params=params,
            indicators_used=indicators_used,
            segments=segments,
            full_metrics=full_metrics,
            full_bm_metrics=full_bm,
            robustness_score=robustness,
            neighbor_stability=neighbor_stab,
            oos_consistency=oos_consistency,
            train_metrics_avg=avg_train,
            val_metrics_avg=avg_val,
            beats_tqqq=beats_tqqq,
            full_result=full_result,
        )
        results.append(wf_result)

    results.sort(key=lambda r: r.robustness_score, reverse=True)
    return results


def _avg_metrics(metrics_list: list[dict]) -> dict:
    """Average a list of metric dicts, keeping only numeric keys."""
    if not metrics_list:
        return {}
    keys = [k for k in metrics_list[0] if isinstance(metrics_list[0][k], (int, float))]
    avg = {}
    for k in keys:
        vals = [m.get(k, 0) for m in metrics_list if isinstance(m.get(k), (int, float))]
        avg[k] = round(np.mean(vals), 4) if vals else 0.0
    return avg


def _detect_indicators(params: dict, strategy_cls) -> list[str]:
    """Infer which indicators a strategy uses from its parameters."""
    indicators = []
    param_str = " ".join(str(k) for k in params.keys())
    cls_name = strategy_cls.name.lower()

    if "ma_long" in params or "ma200" in param_str:
        indicators.append("MA200")
    if "ma_short" in params:
        indicators.append("MA_short")
    if "ma_mid" in params:
        indicators.append("MA_mid")
    if "rsi" in param_str:
        indicators.append("RSI")
    if "hh_ll" in param_str or "breakout" in cls_name:
        indicators.append("HH/LL")
    if "vol" in param_str:
        indicators.append("Volatility")
    if "adx" in param_str:
        indicators.append("ADX")
    if "cb_" in param_str or "circuit" in cls_name:
        indicators.append("CircuitBreaker")

    return indicators if indicators else ["Unknown"]
