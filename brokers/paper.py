"""Paper trading broker with simulated fills."""

import logging

import pandas as pd
import yfinance as yf

from brokers.base import BaseBroker, Fill
from config.settings import INITIAL_CAPITAL, SLIPPAGE_BPS, COMMISSION_PER_SHARE

logger = logging.getLogger(__name__)


class PaperBroker(BaseBroker):
    """Simulated broker for paper trading."""

    def __init__(self, initial_capital: float = INITIAL_CAPITAL,
                 slippage_bps: float = SLIPPAGE_BPS,
                 commission_per_share: float = COMMISSION_PER_SHARE):
        self.cash = initial_capital
        self.positions: dict[str, float] = {}
        self.slippage_bps = slippage_bps
        self.commission_per_share = commission_per_share
        self._price_cache: dict[str, float] = {}

    def get_positions(self) -> dict[str, float]:
        return dict(self.positions)

    def get_cash(self) -> float:
        return self.cash

    def get_portfolio_value(self) -> float:
        value = self.cash
        for ticker, shares in self.positions.items():
            value += shares * self.get_last_price(ticker)
        return value

    def get_last_price(self, ticker: str) -> float:
        if ticker not in self._price_cache:
            try:
                data = yf.download(ticker, period="2d", progress=False)
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                self._price_cache[ticker] = float(data["Close"].iloc[-1])
            except Exception as e:
                logger.error(f"Failed to get price for {ticker}: {e}")
                raise
        return self._price_cache[ticker]

    def submit_order(self, ticker: str, side: str, qty: float) -> Fill:
        price = self.get_last_price(ticker)
        slip = price * self.slippage_bps / 10000
        if side == "buy":
            fill_price = price + slip
            self.positions[ticker] = self.positions.get(ticker, 0) + qty
            self.cash -= qty * fill_price
        else:
            fill_price = price - slip
            self.positions[ticker] = self.positions.get(ticker, 0) - qty
            self.cash += qty * fill_price

        commission = qty * self.commission_per_share
        self.cash -= commission

        logger.info(f"Paper fill: {side} {qty:.2f} {ticker} @ ${fill_price:.2f} (commission: ${commission:.4f})")
        return Fill(ticker=ticker, side=side, qty=qty,
                    fill_price=fill_price, commission=commission)
