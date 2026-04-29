"""VolTarget V2 strategies — fixed bear market behavior.

Problem with V1: during the 2022 bear market, the graduated scoring kept
re-entering partial TQQQ positions on every MACD/vol bounce, bleeding capital.
CrashDodger's binary approach (100% cash below MA) preserved capital better.

Fix: make the MA regime signal dominant, add "bear memory" so we don't
keep dip-buying into a falling market, and use SQQQ more aggressively
in confirmed bears.

V2A: "Regime Dominant" — MA regime is gatekeeper, other signals only fine-tune
V2B: "Sticky Bear" — once in bear, require strong confirmation to re-enter
V2C: "Bear SQQQ Ramp" — graduated SQQQ sizing based on bear severity
V2D: "Adaptive Regime" — widen the bull/bear zones with a neutral transition zone
V2E: "Full V2" — combines all fixes: regime gating + sticky bear + SQQQ ramp
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_extended_indicators, sma


class VolTargetV2A(BaseStrategy):
    """Regime-dominant scoring: MA regime is the gatekeeper.

    Key change from V1: if price < MA, the maximum score is capped at 30
    regardless of how positive MACD/VIX/slope are. This prevents bear market
    rallies from pushing the score into the TQQQ zone.

    Bull (above MA): score 0-100 as before, maps to TQQQ exposure
    Bear (below MA): score CAPPED at 30, maps to Cash/SQQQ only
    """
    name = "VolTargetV2A_RegimeDominant"
    description = "Graduated sizing, MA regime gates max score"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.35
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.40
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def _score(self, row) -> float:
        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        bull = close > ma_l

        # Subscore from non-MA signals (0-80)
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

        if bull:
            return 20 + s  # MA gives +20, total 20-100
        else:
            return min(s, 30)  # CAPPED at 30 in bear regime

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "Vol", "MACD_hist", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        score = self._score(row)

        if score >= 80:
            tqqq, sqqq = 1.0, 0.0
        elif score >= 60:
            tqqq = 0.70 + 0.30 * (score - 60) / 20
            sqqq = 0.0
        elif score >= 40:
            tqqq = 0.30 + 0.40 * (score - 40) / 20
            sqqq = 0.0
        elif score >= 20:
            tqqq, sqqq = 0.0, 0.0
        else:
            tqqq = 0.0
            sqqq = self.max_sqqq * (1 - score / 20)

        return tqqq, sqqq, 1.0 - tqqq - sqqq


class VolTargetV2B(BaseStrategy):
    """Sticky bear: once below MA, require N consecutive days above to re-enter.

    Problem: V1 re-entered TQQQ every time price briefly bounced above MA
    or MACD turned positive. In 2022, these bounces were bull traps.

    Fix: track how many days price has been above MA. Only re-enter TQQQ
    when it's been above for confirm_days consecutive days. This filters
    out bear market rallies.

    Bull: graduated TQQQ as usual
    Bear: cash/SQQQ, only exit bear after N consecutive days above MA
    """
    name = "VolTargetV2B_StickyBear"
    description = "Graduated sizing, requires N days above MA to exit bear"

    ma_long: int = 180
    confirm_days: int = 10
    vol_low: float = 0.20
    vol_high: float = 0.40
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.40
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
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        above_ma = close > ma_l

        # Track consecutive days above MA
        if above_ma:
            self._days_above += 1
        else:
            self._days_above = 0
            self._in_bear = True

        # Sticky bear: need confirm_days above MA AND positive slope to exit
        if self._in_bear:
            if self._days_above >= self.confirm_days and ma_slp > 0:
                self._in_bear = False
            else:
                # Still in bear mode — cash or SQQQ
                if hist < 0 and ma_slp < -0.02:
                    sqqq = self.max_sqqq
                elif hist < 0 or ma_slp < 0:
                    sqqq = self.max_sqqq * 0.5
                else:
                    sqqq = 0.0
                return 0.0, sqqq, 1.0 - sqqq

        # Bull mode: graduated exposure based on vol + VIX
        tqqq = 1.0  # start at 100%

        # Reduce for high vol
        if vol > self.vol_high:
            tqqq -= 0.30
        elif vol > self.vol_low:
            tqqq -= 0.30 * (vol - self.vol_low) / (self.vol_high - self.vol_low)

        # Reduce for high VIX
        if vix > self.vix_high:
            tqqq -= 0.30
        elif vix > self.vix_low:
            tqqq -= 0.30 * (vix - self.vix_low) / (self.vix_high - self.vix_low)

        # MACD fading in bull
        if hist < -1:
            tqqq -= 0.15
        elif hist < 0:
            tqqq -= 0.05

        tqqq = max(0.30, min(1.0, tqqq))  # floor at 30% in bull
        return tqqq, 0.0, 1.0 - tqqq


class VolTargetV2C(BaseStrategy):
    """Bear SQQQ ramp: graduated SQQQ based on how deep into bear we are.

    Instead of binary SQQQ on/off, scale SQQQ based on:
    - How far below MA200 (deeper = more SQQQ)
    - How negative MACD is (stronger downtrend = more SQQQ)
    - VIX level (higher fear = more SQQQ)

    Bull: graduated TQQQ as in V1
    Bear: graduated SQQQ from 10% to max_sqqq based on severity
    """
    name = "VolTargetV2C_BearRamp"
    description = "Graduated sizing both ways: TQQQ in bull, ramping SQQQ in bear"

    ma_long: int = 180
    vol_low: float = 0.20
    vol_high: float = 0.40
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.50
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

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
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        bull = close > ma_l

        if bull:
            tqqq = 1.0
            if vol > self.vol_low:
                penalty = min(0.30, 0.30 * (vol - self.vol_low) / (self.vol_high - self.vol_low))
                tqqq -= penalty
            if vix > self.vix_low:
                penalty = min(0.20, 0.20 * (vix - self.vix_low) / (self.vix_high - self.vix_low))
                tqqq -= penalty
            if hist < 0:
                tqqq -= 0.10
            tqqq = max(0.30, min(1.0, tqqq))
            return tqqq, 0.0, 1.0 - tqqq
        else:
            # Bear severity score (0-100)
            severity = 0.0

            # How far below MA (0-30 points)
            pct_below = (ma_l - close) / ma_l
            severity += min(30, pct_below * 300)  # 10% below = 30 points

            # MACD negativity (0-25 points)
            if hist < -3:
                severity += 25
            elif hist < -1:
                severity += 15
            elif hist < 0:
                severity += 5

            # VIX (0-25 points)
            if vix > 35:
                severity += 25
            elif vix > 25:
                severity += 15
            elif vix > 20:
                severity += 5

            # MA slope (0-20 points)
            if ma_slp < -0.10:
                severity += 20
            elif ma_slp < -0.02:
                severity += 10

            severity = min(100, severity)

            # Map severity to SQQQ: 0-30 = cash, 30-100 = ramping SQQQ
            if severity < 30:
                sqqq = 0.0
            else:
                sqqq = self.max_sqqq * (severity - 30) / 70
            return 0.0, sqqq, 1.0 - sqqq


class VolTargetV2D(BaseStrategy):
    """Adaptive regime with neutral zone.

    Instead of a single MA line, create a band:
    - Above MA + 2%: BULL (graduated TQQQ)
    - Within MA ± 2%: NEUTRAL (50% cash, no TQQQ, no SQQQ)
    - Below MA - 2%: BEAR (graduated SQQQ)

    The neutral zone prevents whipsaws when price oscillates around MA.
    """
    name = "VolTargetV2D_NeutralZone"
    description = "MA band with neutral zone to prevent whipsaws"

    ma_long: int = 180
    band_pct: float = 0.02
    vol_low: float = 0.20
    vol_high: float = 0.40
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.40
    slope_window: int = 20

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long,
                                           slope_window=self.slope_window)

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
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        upper_band = ma_l * (1 + self.band_pct)
        lower_band = ma_l * (1 - self.band_pct)

        if close > upper_band:
            # BULL zone
            tqqq = 1.0
            if vol > self.vol_low:
                tqqq -= min(0.25, 0.25 * (vol - self.vol_low) / (self.vol_high - self.vol_low))
            if vix > self.vix_low:
                tqqq -= min(0.20, 0.20 * (vix - self.vix_low) / (self.vix_high - self.vix_low))
            if hist < 0:
                tqqq -= 0.10
            tqqq = max(0.40, min(1.0, tqqq))
            return tqqq, 0.0, 1.0 - tqqq

        elif close < lower_band:
            # BEAR zone — graduated SQQQ
            pct_below = (lower_band - close) / lower_band
            base_sqqq = min(self.max_sqqq, pct_below * 4)  # 10% below band = 40% SQQQ

            # Boost for negative momentum
            if hist < -1 and ma_slp < 0:
                base_sqqq = min(self.max_sqqq, base_sqqq + 0.10)

            return 0.0, base_sqqq, 1.0 - base_sqqq

        else:
            # NEUTRAL zone — all cash
            return 0.0, 0.0, 1.0


class VolTargetV2E(BaseStrategy):
    """Full V2: regime gating + sticky bear + SQQQ ramp + drawdown brake.

    Combines all fixes:
    1. MA regime is gatekeeper (no TQQQ below MA)
    2. Sticky bear: need confirm_days above MA + positive slope to exit
    3. SQQQ ramps with bear severity (depth + momentum + VIX)
    4. Drawdown brake: if portfolio DD > threshold, force cash regardless

    This should fix 2022: goes to cash immediately below MA, ramps SQQQ
    as bear deepens, doesn't re-enter on bear rallies, and has a circuit
    breaker for extreme drawdowns.
    """
    name = "VolTargetV2E_Full"
    description = "All fixes: regime gate + sticky bear + SQQQ ramp + DD brake"

    ma_long: int = 180
    confirm_days: int = 10
    vol_low: float = 0.20
    vol_high: float = 0.40
    vix_low: float = 15.0
    vix_high: float = 35.0
    max_sqqq: float = 0.50
    dd_brake: float = 0.25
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
        vix = float(row.get("VIX", 18.0))
        hist = float(row["MACD_hist"])
        ma_slp = float(row["MA_slope"])

        # Drawdown brake
        if peak_equity > 0:
            dd = (peak_equity - equity) / peak_equity
            if dd > self.dd_brake:
                return 0.0, 0.0, 1.0

        above_ma = close > ma_l

        # Sticky bear tracking
        if above_ma:
            self._days_above += 1
        else:
            self._days_above = 0
            self._in_bear = True

        if self._in_bear:
            if self._days_above >= self.confirm_days and ma_slp > 0:
                self._in_bear = False
            else:
                # BEAR: graduated SQQQ based on severity
                severity = 0.0
                pct_below = max(0, (ma_l - close) / ma_l)
                severity += min(30, pct_below * 300)
                if hist < -3:
                    severity += 25
                elif hist < -1:
                    severity += 15
                elif hist < 0:
                    severity += 5
                if vix > 35:
                    severity += 25
                elif vix > 25:
                    severity += 15
                elif vix > 20:
                    severity += 5
                if ma_slp < -0.10:
                    severity += 20
                elif ma_slp < -0.02:
                    severity += 10
                severity = min(100, severity)

                if severity < 25:
                    sqqq = 0.0
                else:
                    sqqq = self.max_sqqq * (severity - 25) / 75
                return 0.0, sqqq, 1.0 - sqqq

        # BULL: graduated TQQQ
        tqqq = 1.0
        if vol > self.vol_low:
            tqqq -= min(0.25, 0.25 * (vol - self.vol_low) / (self.vol_high - self.vol_low))
        if vix > self.vix_low:
            tqqq -= min(0.20, 0.20 * (vix - self.vix_low) / (self.vix_high - self.vix_low))
        if hist < -1:
            tqqq -= 0.10
        elif hist < 0:
            tqqq -= 0.05
        tqqq = max(0.40, min(1.0, tqqq))
        return tqqq, 0.0, 1.0 - tqqq
