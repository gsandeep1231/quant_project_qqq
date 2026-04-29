"""Portfolio tracking and allocation management."""

from dataclasses import dataclass, field
import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    """Snapshot of portfolio at a point in time."""
    date: pd.Timestamp
    cash: float
    tqqq_shares: float
    sqqq_shares: float
    tqqq_price: float
    sqqq_price: float
    equity: float
    tqqq_alloc: float
    sqqq_alloc: float
    cash_alloc: float


class Portfolio:
    """Tracks portfolio positions and equity over time."""

    def __init__(self, initial_capital: float = 100_000.0):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.tqqq_shares: float = 0.0
        self.sqqq_shares: float = 0.0
        self.history: list[PortfolioState] = []
        self.peak_equity: float = initial_capital

    def equity(self, tqqq_price: float, sqqq_price: float) -> float:
        return self.cash + self.tqqq_shares * tqqq_price + self.sqqq_shares * sqqq_price

    def rebalance(self, target_tqqq: float, target_sqqq: float, target_cash: float,
                  tqqq_price: float, sqqq_price: float,
                  slippage_bps: float = 5.0, commission_per_share: float = 0.0) -> list[dict]:
        """Rebalance to target allocations. Returns list of trades."""
        current_equity = self.equity(tqqq_price, sqqq_price)
        trades = []

        desired_tqqq_value = current_equity * target_tqqq
        desired_sqqq_value = current_equity * target_sqqq

        current_tqqq_value = self.tqqq_shares * tqqq_price
        current_sqqq_value = self.sqqq_shares * sqqq_price

        # TQQQ trade
        tqqq_delta_value = desired_tqqq_value - current_tqqq_value
        if abs(tqqq_delta_value) > 1.0:  # min $1 threshold
            slip = tqqq_price * slippage_bps / 10000
            if tqqq_delta_value > 0:
                fill_price = tqqq_price + slip
            else:
                fill_price = tqqq_price - slip
            shares = tqqq_delta_value / fill_price
            commission = abs(shares) * commission_per_share
            self.tqqq_shares += shares
            self.cash -= shares * fill_price + commission
            trades.append({
                "ticker": "TQQQ", "shares": shares,
                "fill_price": fill_price, "commission": commission,
            })

        # SQQQ trade
        sqqq_delta_value = desired_sqqq_value - current_sqqq_value
        if abs(sqqq_delta_value) > 1.0:
            slip = sqqq_price * slippage_bps / 10000
            if sqqq_delta_value > 0:
                fill_price = sqqq_price + slip
            else:
                fill_price = sqqq_price - slip
            shares = sqqq_delta_value / fill_price
            commission = abs(shares) * commission_per_share
            self.sqqq_shares += shares
            self.cash -= shares * fill_price + commission
            trades.append({
                "ticker": "SQQQ", "shares": shares,
                "fill_price": fill_price, "commission": commission,
            })

        return trades

    def snapshot(self, date: pd.Timestamp, tqqq_price: float, sqqq_price: float,
                 tqqq_alloc: float, sqqq_alloc: float, cash_alloc: float) -> PortfolioState:
        eq = self.equity(tqqq_price, sqqq_price)
        self.peak_equity = max(self.peak_equity, eq)
        state = PortfolioState(
            date=date, cash=self.cash,
            tqqq_shares=self.tqqq_shares, sqqq_shares=self.sqqq_shares,
            tqqq_price=tqqq_price, sqqq_price=sqqq_price,
            equity=eq,
            tqqq_alloc=tqqq_alloc, sqqq_alloc=sqqq_alloc, cash_alloc=cash_alloc,
        )
        self.history.append(state)
        return state

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([vars(s) for s in self.history])
