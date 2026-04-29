"""VolTarget V3 — hybrid of V1's bull behavior + CrashDodger's bear behavior.

Analysis showed:
- V1's graduated bull sizing BEATS CrashDodger in 9/16 years
- V1's bear behavior LOSES to CrashDodger because partial re-entries bleed capital
- Fix: below MA = 100% cash (like CrashDodger), above MA = graduated (like V1)
- Enhancement: add SQQQ in confirmed bears to profit from crashes

V3A: Bull=V1 graduated, Bear=100% cash (pure hybrid)
V3B: Bull=V1 graduated, Bear=cash + SQQQ when confirmed
V3C: V3B + sticky bear (require N days above MA to re-enter)
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_extended_indicators, sma


class VolTargetV3A(BaseStrategy):
    """Clean hybrid: V1 graduated sizing above MA, 100% cash below MA.

    Above MA: score-based graduated TQQQ (same as V1 — this was winning)
    Below MA: 100% cash immediately (same as CrashDodger — this preserves capital)

    No SQQQ. The thesis: V1's bull outperformance + CrashDodger's bear
    capital preservation should compound into beating both.
    """
    name = "VolTargetV3A_Hybrid"
    description = "V1 graduated bull + CrashDodger cash bear"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def _bull_score(self, row) -> float:
        """Score 0-80 from non-MA signals (only used above MA)."""
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        s = 0.0
        # Vol (0-20)
        if vol <= self.vol_low:
            s += 20
        elif vol < self.vol_high:
            s += 20 * (1 - (vol - self.vol_low) / (self.vol_high - self.vol_low))
        # VIX (0-20)
        if vix <= self.vix_low:
            s += 20
        elif vix < self.vix_high:
            s += 20 * (1 - (vix - self.vix_low) / (self.vix_high - self.vix_low))
        # MACD (0-20)
        if hist > 0:
            s += 20
        elif hist > -1:
            s += 10
        # Slope (0-20)
        if ma_slp > 0.05:
            s += 20
        elif ma_slp > -0.02:
            s += 10
        return s

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])

        if close <= ma_l:
            # BEAR: 100% cash, no exceptions
            return 0.0, 0.0, 1.0

        # BULL: graduated scoring (same as V1)
        score = 20 + self._bull_score(row)  # 20 for being above MA + 0-80

        if score >= 80:
            tqqq = 1.0
        elif score >= 60:
            tqqq = 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            tqqq = 0.30 + 0.40 * (score - 40) / 20
        else:
            tqqq = 0.30  # floor in bull

        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV3B(BaseStrategy):
    """Hybrid + SQQQ in confirmed bears.

    Above MA: V1 graduated TQQQ
    Below MA: cash by default, SQQQ when bear is confirmed
      - Confirmed bear: MA slope negative AND MACD histogram < 0
      - SQQQ sized by how severe the bear is (depth below MA + VIX)
    """
    name = "VolTargetV3B_HybridSQQQ"
    description = "V1 graduated bull + cash/SQQQ in confirmed bear"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.30
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def _bull_score(self, row) -> float:
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])
        s = 0.0
        if vol <= self.vol_low:
            s += 20
        elif vol < self.vol_high:
            s += 20 * (1 - (vol - self.vol_low) / (self.vol_high - self.vol_low))
        if vix <= self.vix_low:
            s += 20
        elif vix < self.vix_high:
            s += 20 * (1 - (vix - self.vix_low) / (self.vix_high - self.vix_low))
        if hist > 0:
            s += 20
        elif hist > -1:
            s += 10
        if ma_slp > 0.05:
            s += 20
        elif ma_slp > -0.02:
            s += 10
        return s

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])
        vix = float(row.get("VIX", 18.0))

        if close <= ma_l:
            # Below MA: check if bear is confirmed
            confirmed = hist < 0 and ma_slp < 0

            if confirmed:
                # Scale SQQQ by severity
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 3)  # 10% below = 30% SQQQ
                # Boost for high VIX
                if vix > 30:
                    sqqq = min(self.max_sqqq, sqqq + 0.05)
                return 0.0, sqqq, 1.0 - sqqq
            else:
                return 0.0, 0.0, 1.0

        # BULL: graduated
        score = 20 + self._bull_score(row)
        if score >= 80:
            tqqq = 1.0
        elif score >= 60:
            tqqq = 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            tqqq = 0.30 + 0.40 * (score - 40) / 20
        else:
            tqqq = 0.30
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV3C(BaseStrategy):
    """Hybrid + SQQQ + sticky bear re-entry.

    Same as V3B but adds: once below MA, require confirm_days consecutive
    days above MA to re-enter bull mode. Prevents the whipsaw re-entries
    that hurt in 2011-2012 transition periods.
    """
    name = "VolTargetV3C_HybridSticky"
    description = "V1 graduated bull + SQQQ bear + sticky re-entry"

    ma_long: int = 180
    confirm_days: int = 5
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.30
    slope_window: int = 20

    def __init__(self, **params):
        super().__init__(**params)
        self._days_above = 0
        self._in_bear = False

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def _bull_score(self, row) -> float:
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])
        s = 0.0
        if vol <= self.vol_low:
            s += 20
        elif vol < self.vol_high:
            s += 20 * (1 - (vol - self.vol_low) / (self.vol_high - self.vol_low))
        if vix <= self.vix_low:
            s += 20
        elif vix < self.vix_high:
            s += 20 * (1 - (vix - self.vix_low) / (self.vix_high - self.vix_low))
        if hist > 0:
            s += 20
        elif hist > -1:
            s += 10
        if ma_slp > 0.05:
            s += 20
        elif ma_slp > -0.02:
            s += 10
        return s

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])
        vix = float(row.get("VIX", 18.0))

        above_ma = close > ma_l

        if above_ma:
            self._days_above += 1
        else:
            self._days_above = 0
            self._in_bear = True

        # Bear mode
        if self._in_bear:
            if self._days_above >= self.confirm_days:
                self._in_bear = False
            else:
                # Below MA or not confirmed re-entry yet
                confirmed_bear = hist < 0 and ma_slp < 0
                if confirmed_bear:
                    pct_below = max(0, (ma_l - close) / ma_l)
                    sqqq = min(self.max_sqqq, pct_below * 3)
                    if vix > 30:
                        sqqq = min(self.max_sqqq, sqqq + 0.05)
                    return 0.0, sqqq, 1.0 - sqqq
                return 0.0, 0.0, 1.0

        # Bull mode: graduated
        score = 20 + self._bull_score(row)
        if score >= 80:
            tqqq = 1.0
        elif score >= 60:
            tqqq = 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            tqqq = 0.30 + 0.40 * (score - 40) / 20
        else:
            tqqq = 0.30
        return tqqq, 0.0, 1.0 - tqqq
