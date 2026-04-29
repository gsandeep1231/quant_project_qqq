"""Base strategy interface."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    Subclasses must define:
        name: str           - Unique strategy identifier
        description: str    - Human-readable description
        generate_allocations() - Core allocation logic
        precompute()        - Indicator precomputation
    """

    name: str = "BaseStrategy"
    description: str = ""

    def __init__(self, **params):
        """Initialize with optional parameter overrides."""
        self.params = params
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)

    @classmethod
    def param_schema(cls) -> dict[str, Any]:
        """Return parameter names and their default values."""
        schema: dict[str, Any] = {}
        base_attrs = set(dir(BaseStrategy))
        for attr in vars(cls):
            if attr.startswith("_") or attr in ("name", "description"):
                continue
            if attr in base_attrs:
                continue
            val = getattr(cls, attr)
            if not callable(val):
                schema[attr] = val
        return schema

    @abstractmethod
    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        """Precompute indicators on QQQ data. Return augmented DataFrame."""
        ...

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Precompute indicators using multiple tickers (QQQ + cross-asset).

        Override this in strategies that need VIX, HYG, TLT, etc.
        Default: just calls precompute(data["QQQ"]).
        """
        return self.precompute(data["QQQ"])

    @abstractmethod
    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        """Generate target allocations for a single bar.

        Args:
            data: DataFrame with indicators (from precompute)
            idx: Current bar index
            equity: Current portfolio equity
            peak_equity: Peak portfolio equity to date

        Returns:
            (tqqq_alloc, sqqq_alloc, cash_alloc) or None if not enough data
        """
        ...

    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v}" for k, v in self.params.items()) if self.params else ""
        return f"{self.name}({params_str})"
