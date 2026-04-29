"""Mean reversion strategy variants."""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_indicators, bollinger_bands
from engine.signals import compute_circuit_breaker_cap


class MeanReversionRSI(BaseStrategy):
    """RSI mean reversion: buy TQQQ on extreme oversold, SQQQ on extreme overbought."""
    name = "MeanReversionRSI"
    description = "RSI-based mean reversion"

    rsi_period: int = 2
    rsi_oversold: float = 10.0
    rsi_overbought: float = 90.0
    ma_long: int = 200

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, rsi_period=self.rsi_period, ma_long=self.ma_long)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("RSI", np.nan)) or pd.isna(row.get("MA_long", np.nan)):
            return None

        rsi_val = float(row["RSI"])
        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if rsi_val < self.rsi_oversold and close > ma_l:
            exp = min(0.60, cb_cap)
            return exp, 0.0, 1.0 - exp
        elif rsi_val > self.rsi_overbought:
            exp = min(0.30, cb_cap)
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0


class MeanReversionBollinger(BaseStrategy):
    """Bollinger Band mean reversion."""
    name = "MeanReversionBollinger"
    description = "Bollinger Band mean reversion"

    bb_period: int = 20
    bb_std: float = 2.0
    ma_long: int = 200

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        out = compute_indicators(qqq, ma_long=self.ma_long)
        mid, upper, lower = bollinger_bands(out["Close"], self.bb_period, self.bb_std)
        out["BB_upper"] = upper
        out["BB_lower"] = lower
        out["BB_mid"] = mid
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("BB_upper", np.nan)) or pd.isna(row.get("MA_long", np.nan)):
            return None

        close = float(row["Close"])
        upper = float(row["BB_upper"])
        lower = float(row["BB_lower"])
        ma_l = float(row["MA_long"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity)

        if close < lower and close > ma_l:
            exp = min(0.60, cb_cap)
            return exp, 0.0, 1.0 - exp
        elif close > upper:
            exp = min(0.30, cb_cap)
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0
