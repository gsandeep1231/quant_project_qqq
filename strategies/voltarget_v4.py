"""VolTarget V4 — surgical fix to V1.

Analysis showed V1 beat CrashDodger in 9/16 years. The only fix needed:
block partial re-entries during GENUINE bears (2022-type), not normal
choppy periods (2012/2016/2019-type).

The distinguishing signal: VIX > 25 AND MA_slope < -0.05 = genuine bear.
During genuine bears, V1 should act like CrashDodger (100% cash).
During normal dips, V1 should keep its graduated approach (which won).

V4A: V1 + bear lockout (VIX + slope)
V4B: V1 + bear lockout + modest SQQQ in confirmed bears
V4C: V1 + bear lockout + SQQQ + faster re-entry using MACD confirmation
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_extended_indicators


class VolTargetV4A(BaseStrategy):
    """V1 with surgical bear lockout.

    ABOVE MA: exactly V1's graduated scoring (this was winning 9/16 years)
    BELOW MA, normal dip (VIX < 25 or slope > -0.05): V1's graduated scoring
      (keeps partial positions — this won in 2012, 2016, 2019)
    BELOW MA, genuine bear (VIX > 25 AND slope < -0.05): 100% cash
      (blocks the bleeding that lost 2022)
    """
    name = "VolTargetV4A"
    description = "V1 + bear lockout when VIX high AND slope negative"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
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

    def _score_to_tqqq(self, score: float) -> float:
        if score >= 80:
            return 1.0
        elif score >= 60:
            return 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            return 0.30 + 0.40 * (score - 40) / 20
        elif score >= 20:
            return 0.0
        else:
            return 0.0

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vix = float(row.get("VIX", 18.0))
        ma_slp = float(row["MA_slope"])

        below_ma = close <= ma_l

        # Bear lockout: genuine bear = high VIX + negative slope
        if below_ma and vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold:
            return 0.0, 0.0, 1.0

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20  # MA bonus
        tqqq = self._score_to_tqqq(score)
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV4B(BaseStrategy):
    """V4A + SQQQ in confirmed bears.

    Same as V4A but: when bear lockout is active AND MACD is deeply negative,
    add modest SQQQ to profit from the crash.
    """
    name = "VolTargetV4B"
    description = "V1 + bear lockout + SQQQ in genuine bears"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
    max_sqqq: float = 0.25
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

    def _score_to_tqqq(self, score: float) -> float:
        if score >= 80:
            return 1.0
        elif score >= 60:
            return 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            return 0.30 + 0.40 * (score - 40) / 20
        elif score >= 20:
            return 0.0
        else:
            return 0.0

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vix = float(row.get("VIX", 18.0))
        ma_slp = float(row["MA_slope"])
        hist = float(row["MACD_hist"])

        below_ma = close <= ma_l
        genuine_bear = below_ma and vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold

        if genuine_bear:
            # Scale SQQQ by depth + momentum
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV4C(BaseStrategy):
    """V4B + faster MACD-confirmed re-entry after bear lockout.

    Problem: after a genuine bear, CrashDodger and V3A wait for price to
    cross back above MA. But the first 5-10% of recovery happens BEFORE
    the MA crossover.

    Fix: after bear lockout ends (VIX drops below threshold OR slope turns
    positive), use MACD turning positive as an early re-entry signal,
    even if still slightly below MA.
    """
    name = "VolTargetV4C"
    description = "V1 + bear lockout + SQQQ + MACD early re-entry"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
    max_sqqq: float = 0.25
    early_reentry_pct: float = 0.50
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

    def _score_to_tqqq(self, score: float) -> float:
        if score >= 80:
            return 1.0
        elif score >= 60:
            return 0.70 + 0.30 * (score - 60) / 20
        elif score >= 40:
            return 0.30 + 0.40 * (score - 40) / 20
        elif score >= 20:
            return 0.0
        else:
            return 0.0

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vix = float(row.get("VIX", 18.0))
        ma_slp = float(row["MA_slope"])
        hist = float(row["MACD_hist"])

        below_ma = close <= ma_l
        genuine_bear = below_ma and vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold

        if genuine_bear:
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Below MA but NOT genuine bear: check for early re-entry
        if below_ma:
            # MACD positive + slope improving = early recovery signal
            if hist > 0 and ma_slp > self.bear_slope_threshold:
                return self.early_reentry_pct, 0.0, 1.0 - self.early_reentry_pct

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)
        return tqqq, 0.0, 1.0 - tqqq
