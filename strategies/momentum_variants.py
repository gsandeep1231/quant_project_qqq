"""Momentum-based strategy variants."""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_indicators
from engine.signals import compute_circuit_breaker_cap


class MomentumLong(BaseStrategy):
    """Long-only momentum: TQQQ when QQQ above MA_long and MA_short > MA_long, else Cash."""
    name = "MomentumLong"
    description = "Long-only momentum using dual MA crossover"

    ma_short: int = 20
    ma_long: int = 200
    rsi_period: int = 2

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long,
                                  rsi_period=self.rsi_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)) or pd.isna(row.get("MA_short", np.nan)):
            return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])

        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if close > ma_l and ma_s > ma_l:
            exp = min(0.90, cb_cap)
            return exp, 0.0, 1.0 - exp
        return 0.0, 0.0, 1.0


class MomentumDual(BaseStrategy):
    """Dual momentum: TQQQ when bullish, SQQQ when bearish, Cash when flat."""
    name = "MomentumDual"
    description = "Dual momentum with TQQQ/SQQQ switching"

    ma_short: int = 20
    ma_long: int = 200
    rsi_period: int = 2

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long,
                                  rsi_period=self.rsi_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)) or pd.isna(row.get("MA_short", np.nan)):
            return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])

        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if close > ma_l and ma_s > ma_l:
            exp = min(0.60, cb_cap)
            return exp, 0.0, 1.0 - exp
        elif close < ma_l and ma_s < ma_l:
            exp = min(0.30, cb_cap)
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0
