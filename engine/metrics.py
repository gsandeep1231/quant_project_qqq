"""Performance metrics computation."""

import numpy as np
import pandas as pd


def compute_metrics(equity: np.ndarray, dates: np.ndarray) -> dict:
    """Compute performance metrics from an equity curve."""
    if len(equity) < 2:
        return _empty_metrics()

    dates = pd.to_datetime(dates)
    total_days = (dates[-1] - dates[0]).days
    if total_days <= 0:
        return _empty_metrics()

    years = total_days / 365.25

    # Returns
    daily_returns = np.diff(equity) / equity[:-1]
    daily_returns = daily_returns[np.isfinite(daily_returns)]

    if len(daily_returns) == 0:
        return _empty_metrics()

    total_return = (equity[-1] / equity[0]) - 1.0
    cagr = (equity[-1] / equity[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    # Max drawdown
    running_max = np.maximum.accumulate(equity)
    drawdowns = (running_max - equity) / running_max
    max_drawdown = float(np.max(drawdowns))

    # Volatility
    ann_vol = float(np.std(daily_returns, ddof=1) * np.sqrt(252))

    # Sharpe (assuming 0 risk-free rate)
    mean_daily = float(np.mean(daily_returns))
    std_daily = float(np.std(daily_returns, ddof=1))
    sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0

    # Sortino
    downside = daily_returns[daily_returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = (mean_daily / downside_std * np.sqrt(252)) if downside_std > 0 else 0.0

    # Calmar
    calmar = cagr / max_drawdown if max_drawdown > 0 else 0.0

    # Turnover estimate (number of return sign changes / total bars)
    sign_changes = np.sum(np.diff(np.sign(daily_returns)) != 0)
    turnover_ratio = sign_changes / len(daily_returns) if len(daily_returns) > 0 else 0.0

    return {
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "max_drawdown": round(max_drawdown, 4),
        "ann_volatility": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "calmar": round(calmar, 4),
        "turnover_ratio": round(turnover_ratio, 4),
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "total_days": total_days,
        "final_equity": round(float(equity[-1]), 2),
    }


def compute_benchmark_relative(strategy_metrics: dict,
                                benchmark_metrics: dict) -> dict:
    """Compute metrics relative to a benchmark (e.g., TQQQ B&H).

    Returns dict with excess_return, excess_cagr, excess_sharpe,
    drawdown_improvement, outperforms (bool).
    """
    s_cagr = strategy_metrics.get("cagr", 0.0)
    b_cagr = benchmark_metrics.get("cagr", 0.0)
    s_sharpe = strategy_metrics.get("sharpe", 0.0)
    b_sharpe = benchmark_metrics.get("sharpe", 0.0)
    s_maxdd = strategy_metrics.get("max_drawdown", 1.0)
    b_maxdd = benchmark_metrics.get("max_drawdown", 1.0)
    s_total = strategy_metrics.get("total_return", 0.0)
    b_total = benchmark_metrics.get("total_return", 0.0)

    return {
        "excess_return": round(s_total - b_total, 4),
        "excess_cagr": round(s_cagr - b_cagr, 4),
        "excess_sharpe": round(s_sharpe - b_sharpe, 4),
        "drawdown_improvement": round(b_maxdd - s_maxdd, 4),
        "dd_ratio": round(s_maxdd / b_maxdd, 4) if b_maxdd > 0 else 0.0,
        "outperforms_return": s_total > b_total,
        "outperforms_cagr": s_cagr > b_cagr,
        "outperforms_sharpe": s_sharpe > b_sharpe,
        "better_drawdown": s_maxdd < b_maxdd,
    }


def _empty_metrics() -> dict:
    return {
        "total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0,
        "ann_volatility": 0.0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0,
        "turnover_ratio": 0.0,
        "start_date": "", "end_date": "", "total_days": 0, "final_equity": 0.0,
    }
