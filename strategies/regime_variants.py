"""Regime-based strategy variants."""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_indicators
from engine.signals import compute_circuit_breaker_cap


class RegimeMA(BaseStrategy):
    """Regime detection via MA cross: bull (TQQQ), bear (SQQQ), neutral (Cash)."""
    name = "RegimeMA"
    description = "MA crossover regime detection"

    ma_short: int = 50
    ma_long: int = 200

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_short", np.nan)) or pd.isna(row.get("MA_long", np.nan)):
            return None

        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])
        close = float(row["Close"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if ma_s > ma_l and close > ma_l:
            exp = min(0.60, cb_cap)
            return exp, 0.0, 1.0 - exp
        elif ma_s < ma_l and close < ma_l:
            exp = min(0.30, cb_cap)
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0


class RegimeADX(BaseStrategy):
    """ADX regime: strong trend -> directional bet, weak trend -> Cash."""
    name = "RegimeADX"
    description = "ADX-based regime with trend strength gating"

    adx_period: int = 14
    adx_threshold: float = 20.0
    ma_long: int = 200

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, adx_period=self.adx_period, ma_long=self.ma_long)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("ADX", np.nan)) or pd.isna(row.get("MA_long", np.nan)):
            return None

        adx_val = float(row["ADX"])
        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if adx_val < self.adx_threshold:
            return 0.0, 0.0, 1.0

        if close > ma_l:
            exp = min(0.60, cb_cap)
            return exp, 0.0, 1.0 - exp
        else:
            exp = min(0.30, cb_cap)
            return 0.0, exp, 1.0 - exp
