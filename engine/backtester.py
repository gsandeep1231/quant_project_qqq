"""Core backtesting engine."""

import logging
from dataclasses import dataclass

import pandas as pd
import numpy as np

from engine.portfolio import Portfolio
from engine.metrics import compute_metrics
from config.settings import INITIAL_CAPITAL, SLIPPAGE_BPS, COMMISSION_PER_SHARE

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy_name: str
    equity_curve: pd.DataFrame  # date, equity, tqqq_alloc, sqqq_alloc, cash_alloc
    trades: pd.DataFrame
    metrics: dict
    params: dict


def run_backtest(strategy,
                 data: dict[str, pd.DataFrame],
                 initial_capital: float = INITIAL_CAPITAL,
                 slippage_bps: float = SLIPPAGE_BPS,
                 commission_per_share: float = COMMISSION_PER_SHARE,
                 params: dict | None = None) -> BacktestResult:
    """Run a backtest for a given strategy over aligned data."""
    qqq = data["QQQ"]
    tqqq = data["TQQQ"]
    sqqq = data["SQQQ"]
    n = len(qqq)

    portfolio = Portfolio(initial_capital)
    all_trades = []

    # Precompute indicators for the strategy (multi-asset if strategy supports it)
    indicator_data = strategy.precompute_multi(data)

    for i in range(n):
        date = qqq.iloc[i]["Date"]
        tqqq_price = float(tqqq.iloc[i]["Close"])
        sqqq_price = float(sqqq.iloc[i]["Close"])

        current_equity = portfolio.equity(tqqq_price, sqqq_price)

        # Get allocations from strategy
        alloc = strategy.generate_allocations(indicator_data, i, current_equity, portfolio.peak_equity)

        if alloc is None:
            # Not enough data for indicators yet
            portfolio.snapshot(date, tqqq_price, sqqq_price, 0, 0, 1)
            continue

        tqqq_alloc, sqqq_alloc, cash_alloc = alloc

        # Rebalance
        trades = portfolio.rebalance(
            tqqq_alloc, sqqq_alloc, cash_alloc,
            tqqq_price, sqqq_price,
            slippage_bps, commission_per_share,
        )
        for t in trades:
            t["date"] = date
            all_trades.append(t)

        portfolio.snapshot(date, tqqq_price, sqqq_price, tqqq_alloc, sqqq_alloc, cash_alloc)

    eq_df = portfolio.to_dataframe()
    trades_df = pd.DataFrame(all_trades) if all_trades else pd.DataFrame(
        columns=["date", "ticker", "shares", "fill_price", "commission"]
    )

    # Compute metrics
    metrics = compute_metrics(eq_df["equity"].values, eq_df["date"].values)

    return BacktestResult(
        strategy_name=strategy.name,
        equity_curve=eq_df,
        trades=trades_df,
        metrics=metrics,
        params=params or {},
    )


def run_benchmark(name: str, data: dict[str, pd.DataFrame],
                  ticker: str, initial_capital: float = INITIAL_CAPITAL) -> BacktestResult:
    """Run a buy-and-hold benchmark for a given ticker."""
    df = data[ticker]
    prices = df["Close"].values.astype(float)
    dates = df["Date"].values
    shares = initial_capital / prices[0]
    equity = shares * prices
    eq_df = pd.DataFrame({"date": dates, "equity": equity})

    metrics = compute_metrics(equity, dates)

    return BacktestResult(
        strategy_name=name,
        equity_curve=eq_df,
        trades=pd.DataFrame(columns=["date", "ticker", "shares", "fill_price", "commission"]),
        metrics=metrics,
        params={},
    )


def split_data(data: dict[str, pd.DataFrame],
               oos_fraction: float = 0.30) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split aligned data into in-sample and out-of-sample periods."""
    ref = data["QQQ"]
    n = len(ref)
    split_idx = int(n * (1.0 - oos_fraction))
    split_idx = max(1, min(split_idx, n - 1))

    split_date = ref.iloc[split_idx]["Date"]
    logger.info(f"Data split: IS first {split_idx} bars (to {ref.iloc[split_idx - 1]['Date'].date()}), "
                f"OOS last {n - split_idx} bars (from {split_date.date()})")

    is_data: dict[str, pd.DataFrame] = {}
    oos_data: dict[str, pd.DataFrame] = {}
    for ticker, df in data.items():
        is_data[ticker] = df.iloc[:split_idx].reset_index(drop=True)
        oos_data[ticker] = df.iloc[split_idx:].reset_index(drop=True)

    return is_data, oos_data
