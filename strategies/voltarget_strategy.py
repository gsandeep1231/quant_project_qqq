"""Volatility-targeting strategy with graduated position sizing.

Instead of binary 100% TQQQ or 100% Cash, this strategy scales exposure
based on multiple signals, producing allocations like:
  - Strong bull, low vol:   100% TQQQ
  - Bull, rising vol:        70% TQQQ, 30% Cash
  - Weakening bull:          50% TQQQ, 50% Cash
  - Early bear:              100% Cash
  - Confirmed bear:          30% SQQQ, 70% Cash
  - Severe bear, high vol:   50% SQQQ, 50% Cash

Signals used for scaling:
  1. MA regime (price vs MA200) — primary trend filter
  2. Realized volatility — scale down when vol is high
  3. VIX level — market fear gauge
  4. MACD histogram — momentum direction
  5. MA slope — structural trend health
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import (
    compute_extended_indicators, sma, annualized_volatility,
)


class VolTargetGraduated(BaseStrategy):
    """Graduated position sizing based on volatility and trend signals.

    Computes a "bull score" from 0 to 100 using multiple signals,
    then maps it to a smooth allocation curve.

    Bull score components (each 0-20, total 0-100):
      1. Price vs MA200:     +20 if above, 0 if below
      2. Volatility:         +20 if low (<20%), 0 if extreme (>40%), linear between
      3. VIX:                +20 if <15, 0 if >35, linear between
      4. MACD histogram:     +20 if positive, +10 if slightly negative, 0 if very negative
      5. MA200 slope:        +20 if positive, +10 if flat, 0 if negative

    Allocation mapping:
      Score 80-100: 100% TQQQ (strong bull)
      Score 60-80:  70-100% TQQQ (bull with caution)
      Score 40-60:  30-70% TQQQ (uncertain)
      Score 20-40:  Cash (weak/early bear)
      Score 0-20:   SQQQ position (confirmed bear)
    """
    name = "VolTargetGraduated"
    description = "Graduated TQQQ/Cash/SQQQ sizing via vol + trend scoring"

    ma_long: int = 200
    vol_low: float = 0.20
    vol_high: float = 0.40
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.40
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(
            qqq, ma_long=self.ma_long, slope_window=self.slope_window,
        )

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def _compute_bull_score(self, row) -> float:
        """Compute bull score 0-100 from multiple signals."""
        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        score = 0.0

        # 1. Price vs MA200 (0 or 20)
        if close > ma_l:
            score += 20.0

        # 2. Volatility score (0-20, inverse)
        if vol <= self.vol_low:
            score += 20.0
        elif vol >= self.vol_high:
            score += 0.0
        else:
            score += 20.0 * (1.0 - (vol - self.vol_low) / (self.vol_high - self.vol_low))

        # 3. VIX score (0-20, inverse)
        if vix <= self.vix_low:
            score += 20.0
        elif vix >= self.vix_high:
            score += 0.0
        else:
            score += 20.0 * (1.0 - (vix - self.vix_low) / (self.vix_high - self.vix_low))

        # 4. MACD histogram (0-20)
        if hist > 0:
            score += 20.0
        elif hist > -1.0:
            score += 10.0
        else:
            score += 0.0

        # 5. MA slope (0-20)
        if ma_slp > 0.05:
            score += 20.0
        elif ma_slp > -0.02:
            score += 10.0
        else:
            score += 0.0

        return score

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        score = self._compute_bull_score(row)

        if score >= 80:
            tqqq = 1.0
            sqqq = 0.0
        elif score >= 60:
            # Linear from 70% to 100% TQQQ
            tqqq = 0.70 + 0.30 * (score - 60) / 20
            sqqq = 0.0
        elif score >= 40:
            # Linear from 30% to 70% TQQQ
            tqqq = 0.30 + 0.40 * (score - 40) / 20
            sqqq = 0.0
        elif score >= 20:
            # Cash zone — no TQQQ, no SQQQ
            tqqq = 0.0
            sqqq = 0.0
        else:
            # Bear zone — add SQQQ
            tqqq = 0.0
            # Scale SQQQ from 0% to max_sqqq as score goes from 20 to 0
            sqqq = self.max_sqqq * (1.0 - score / 20.0)

        cash = 1.0 - tqqq - sqqq
        return tqqq, sqqq, cash


class VolTargetSmooth(BaseStrategy):
    """Smooth volatility targeting: scale TQQQ inversely with realized vol.

    Core idea: target a constant portfolio volatility by adjusting TQQQ
    exposure based on recent realized vol. When vol doubles, halve exposure.

    Target vol approach:
      - target_vol / realized_vol = exposure fraction
      - Cap at 100% TQQQ (no leverage beyond 1x of TQQQ)
      - Floor at 0% (go to cash, optionally SQQQ)

    Bear market overlay:
      - Below MA200: cap TQQQ at 0%, allow SQQQ based on vol
      - VIX > panic threshold: additional SQQQ allocation
    """
    name = "VolTargetSmooth"
    description = "Target constant portfolio vol, SQQQ in confirmed bear"

    ma_long: int = 200
    target_vol: float = 0.30
    vol_window: int = 20
    max_sqqq: float = 0.40
    vix_panic: float = 30.0
    sqqq_vix_boost: float = 0.15

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           vol_window=self.vol_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))

        bull = close > ma_l

        if bull:
            # Vol-targeted exposure: target_vol / (realized_vol * 3)
            # TQQQ is 3x leveraged, so its vol ≈ 3 * QQQ vol
            tqqq_vol = vol * 3.0
            if tqqq_vol > 0:
                raw_exposure = self.target_vol / tqqq_vol
            else:
                raw_exposure = 1.0
            tqqq = min(1.0, max(0.10, raw_exposure))  # floor at 10% in bull
            return tqqq, 0.0, 1.0 - tqqq
        else:
            # Bear: base SQQQ allocation
            sqqq = self.max_sqqq * 0.5  # start with half max

            # Boost SQQQ if VIX is panicking
            if vix > self.vix_panic:
                sqqq = min(self.max_sqqq, sqqq + self.sqqq_vix_boost)

            # Scale SQQQ with how far below MA200
            pct_below = (ma_l - close) / ma_l
            if pct_below > 0.10:
                sqqq = min(self.max_sqqq, sqqq + 0.10)

            return 0.0, sqqq, 1.0 - sqqq


class VolTargetMACD(BaseStrategy):
    """Vol-targeting with MACD momentum overlay for bear scaling.

    Bull mode: vol-target TQQQ exposure (same as VolTargetSmooth).
    Bear mode: use MACD to gauge bear severity for SQQQ sizing.

    SQQQ scaling in bear:
      - MACD hist < 0 AND below MA200 → base SQQQ
      - MACD hist getting more negative → increase SQQQ
      - MACD hist turning positive below MA200 → reduce SQQQ (bear weakening)
    """
    name = "VolTargetMACD"
    description = "Vol-targeted TQQQ in bull, MACD-scaled SQQQ in bear"

    ma_long: int = 200
    target_vol: float = 0.30
    vol_window: int = 20
    base_sqqq: float = 0.20
    max_sqqq: float = 0.50

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           vol_window=self.vol_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        bull = close > ma_l

        if bull:
            # Vol-targeted exposure
            tqqq_vol = vol * 3.0
            if tqqq_vol > 0:
                raw_exposure = self.target_vol / tqqq_vol
            else:
                raw_exposure = 1.0
            tqqq = min(1.0, max(0.10, raw_exposure))

            # If momentum fading in bull, reduce slightly
            if hist < 0:
                tqqq = tqqq * 0.8

            return tqqq, 0.0, 1.0 - tqqq
        else:
            # Bear: MACD-scaled SQQQ
            sqqq = self.base_sqqq

            # MACD hist more negative = increase SQQQ
            if hist < -2.0:
                sqqq = min(self.max_sqqq, sqqq + 0.15)
            elif hist < 0:
                sqqq = min(self.max_sqqq, sqqq + 0.05)
            else:
                # MACD turning positive below MA200 = bear weakening
                sqqq = max(0.0, sqqq - 0.10)

            # Negative MA slope = structural downtrend, more SQQQ
            if ma_slp < -0.05:
                sqqq = min(self.max_sqqq, sqqq + 0.10)

            return 0.0, sqqq, 1.0 - sqqq
