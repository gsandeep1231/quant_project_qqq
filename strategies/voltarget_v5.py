"""VolTarget V5 — improvements over V4C_EarlyReentry.

V4C weaknesses:
- GFC 2008: -51.5% (bear lockout didn't trigger fast enough)
- 2022: -34% (still worse than CrashDodger's -27%)
- MaxDD 60.7% over full period

V5A: Tighter bear lockout (lower VIX threshold + VIX rate-of-change)
V5B: V4C + portfolio drawdown brake (cap TQQQ when equity drops from peak)
V5C: V4C + dual MA confirmation (50MA < 180MA = confirmed downtrend)
V5D: Combined best elements of A+B+C
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_extended_indicators, sma


class VolTargetV5A(BaseStrategy):
    """V4C with tighter bear detection using VIX rate-of-change.

    Added signal: VIX rising rapidly (VIX > VIX_20sma * 1.2) = danger,
    even if VIX hasn't crossed the absolute threshold yet.
    Also uses a lower VIX threshold.
    """
    name = "VolTargetV5A"
    description = "V4C + VIX rate-of-change bear detection"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 23.0
    bear_slope_threshold: float = -0.04
    vix_spike_ratio: float = 1.20  # VIX > 1.2x its 20-day SMA = spike
    early_reentry_pct: float = 0.50
    max_sqqq: float = 0.25
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            vix_close = data["^VIX"]["Close"].values[:len(out)]
            out["VIX"] = vix_close
            # VIX 20-day SMA for spike detection
            vix_sma = pd.Series(vix_close).rolling(20).mean().values
            out["VIX_sma20"] = vix_sma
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
        vix_sma = float(row.get("VIX_sma20", vix))
        ma_slp = float(row["MA_slope"])
        hist = float(row["MACD_hist"])

        below_ma = close <= ma_l

        # Bear lockout: standard threshold OR VIX spike
        vix_spiking = vix > vix_sma * self.vix_spike_ratio if not np.isnan(vix_sma) else False
        genuine_bear = below_ma and (
            (vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold) or
            (vix_spiking and ma_slp < self.bear_slope_threshold)
        )

        if genuine_bear:
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Below MA but not genuine bear: early re-entry check
        if below_ma:
            if hist > 0 and ma_slp > self.bear_slope_threshold:
                return self.early_reentry_pct, 0.0, 1.0 - self.early_reentry_pct

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV5B(BaseStrategy):
    """V4C + portfolio drawdown brake.

    When equity drops > dd_threshold from peak, cap TQQQ at reduced_max
    until equity recovers to within recovery_pct of peak.
    Prevents prolonged bleeding during extended bears.
    """
    name = "VolTargetV5B"
    description = "V4C + drawdown brake"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
    early_reentry_pct: float = 0.50
    max_sqqq: float = 0.25
    dd_threshold: float = 0.20  # 20% drawdown triggers brake
    dd_reduced_max: float = 0.50  # Cap at 50% TQQQ during drawdown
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

        # Drawdown brake check
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
        in_drawdown = dd > self.dd_threshold

        # Bear lockout
        genuine_bear = below_ma and vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold

        if genuine_bear:
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Below MA early re-entry
        if below_ma:
            if hist > 0 and ma_slp > self.bear_slope_threshold:
                alloc = self.early_reentry_pct
                if in_drawdown:
                    alloc = min(alloc, self.dd_reduced_max)
                return alloc, 0.0, 1.0 - alloc

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)

        # Apply drawdown cap
        if in_drawdown:
            tqqq = min(tqqq, self.dd_reduced_max)

        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV5C(BaseStrategy):
    """V4C + dual MA confirmation (50MA/180MA crossover).

    When 50MA < 180MA AND price below 180MA = confirmed downtrend.
    This catches the early stages of GFC and dot-com before VIX spikes.
    In confirmed downtrend: force cash (no graduated positions).
    """
    name = "VolTargetV5C"
    description = "V4C + 50/180 MA crossover confirmation"

    ma_long: int = 180
    ma_short: int = 50
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
    early_reentry_pct: float = 0.50
    max_sqqq: float = 0.25
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        out = compute_extended_indicators(qqq, ma_long=self.ma_long,
                                          slope_window=self.slope_window)
        # Add short MA
        out["MA_short"] = sma(pd.Series(qqq["Close"].values), self.ma_short).values
        return out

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
        for col in ["MA_long", "MA_short", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        ma_s = float(row["MA_short"])
        vix = float(row.get("VIX", 18.0))
        ma_slp = float(row["MA_slope"])
        hist = float(row["MACD_hist"])

        below_ma = close <= ma_l
        death_cross = ma_s < ma_l  # 50MA below 180MA

        # Bear lockout: V4C's VIX/slope test OR dual MA death cross with price below
        genuine_bear = below_ma and (
            (vix > self.bear_vix_threshold and ma_slp < self.bear_slope_threshold) or
            (death_cross and ma_slp < self.bear_slope_threshold)
        )

        if genuine_bear:
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Below MA early re-entry — only if golden cross (50MA > 180MA)
        if below_ma:
            if hist > 0 and ma_slp > self.bear_slope_threshold and not death_cross:
                return self.early_reentry_pct, 0.0, 1.0 - self.early_reentry_pct

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV5D(BaseStrategy):
    """Combined: dual MA + VIX spike + drawdown brake.

    Takes the best elements:
    - Dual MA death cross for early bear detection (from V5C)
    - VIX spike detection (from V5A)
    - Portfolio drawdown brake (from V5B)
    - V4C's graduated bull + bear lockout + early re-entry
    """
    name = "VolTargetV5D"
    description = "V4C + dual MA + VIX spike + DD brake"

    ma_long: int = 180
    ma_short: int = 50
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_vix_threshold: float = 25.0
    bear_slope_threshold: float = -0.05
    vix_spike_ratio: float = 1.20
    early_reentry_pct: float = 0.50
    max_sqqq: float = 0.25
    dd_threshold: float = 0.25
    dd_reduced_max: float = 0.50
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        out = compute_extended_indicators(qqq, ma_long=self.ma_long,
                                          slope_window=self.slope_window)
        out["MA_short"] = sma(pd.Series(qqq["Close"].values), self.ma_short).values
        return out

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            vix_close = data["^VIX"]["Close"].values[:len(out)]
            out["VIX"] = vix_close
            out["VIX_sma20"] = pd.Series(vix_close).rolling(20).mean().values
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
        for col in ["MA_long", "MA_short", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        ma_s = float(row["MA_short"])
        vix = float(row.get("VIX", 18.0))
        vix_sma = float(row.get("VIX_sma20", vix))
        ma_slp = float(row["MA_slope"])
        hist = float(row["MACD_hist"])

        below_ma = close <= ma_l
        death_cross = ma_s < ma_l
        vix_spiking = vix > vix_sma * self.vix_spike_ratio if not np.isnan(vix_sma) else False

        # Drawdown check
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
        in_drawdown = dd > self.dd_threshold

        # Bear lockout: VIX/slope OR death cross/slope OR VIX spike/slope
        genuine_bear = below_ma and ma_slp < self.bear_slope_threshold and (
            vix > self.bear_vix_threshold or death_cross or vix_spiking
        )

        if genuine_bear:
            sqqq = 0.0
            if hist < -1 and ma_slp < -0.10:
                pct_below = (ma_l - close) / ma_l
                sqqq = min(self.max_sqqq, pct_below * 2.5)
            return 0.0, sqqq, 1.0 - sqqq

        # Below MA early re-entry — require golden cross
        if below_ma:
            if hist > 0 and ma_slp > self.bear_slope_threshold and not death_cross:
                alloc = self.early_reentry_pct
                if in_drawdown:
                    alloc = min(alloc, self.dd_reduced_max)
                return alloc, 0.0, 1.0 - alloc

        # Normal V1 graduated scoring
        score = self._bull_score(row)
        if not below_ma:
            score += 20
        tqqq = self._score_to_tqqq(score)

        # Drawdown brake
        if in_drawdown:
            tqqq = min(tqqq, self.dd_reduced_max)

        return tqqq, 0.0, 1.0 - tqqq
