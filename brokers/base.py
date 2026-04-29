"""Abstract broker interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Fill:
    ticker: str
    side: str
    qty: float
    fill_price: float
    commission: float


class BaseBroker(ABC):
    """Abstract base class for all brokers."""

    @abstractmethod
    def get_positions(self) -> dict[str, float]:
        """Return current positions as {ticker: shares}."""
        ...

    @abstractmethod
    def get_cash(self) -> float:
        """Return current cash balance."""
        ...

    @abstractmethod
    def get_portfolio_value(self) -> float:
        """Return total portfolio value."""
        ...

    @abstractmethod
    def submit_order(self, ticker: str, side: str, qty: float) -> Fill:
        """Submit an order and return the fill."""
        ...

    @abstractmethod
    def get_last_price(self, ticker: str) -> float:
        """Get the latest price for a ticker."""
        ...
