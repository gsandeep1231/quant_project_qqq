"""Multi-indicator combination strategies.

Each strategy combines multiple signals (trend, breakout, mean reversion,
volatility, circuit breaker) into an interpretable ensemble for TQQQ/SQQQ/Cash
allocation. These are the primary candidates for walk-forward optimization.
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import (
    compute_indicators, bollinger_bands, sma, ema, rsi as rsi_func,
    adx as adx_func, annualized_volatility,
)
from engine.signals import compute_circuit_breaker_cap


class TrendBreakout(BaseStrategy):
    """Trend filter (MA200) + breakout/breakdown (HH/LL) + circuit breaker.

    Logic:
      - Bull regime: Close > MA200
      - Breakout: Close > prior HH (shifted)
      - Breakdown: Close < prior LL (shifted)
      - In bull regime + breakout -> TQQQ 60-90%
      - In bull regime + no breakout -> TQQQ 30%
      - In bear regime + breakdown -> SQQQ 30-60%
      - In bear regime + no breakdown -> Cash
      - Circuit breaker caps all exposure
    """
    name = "TrendBreakout"
    description = "MA200 regime + HH/LL breakout + circuit breaker"

    ma_long: int = 200
    hh_ll_window: int = 60
    bull_breakout_exp: float = 0.80
    bull_hold_exp: float = 0.30
    bear_breakdown_exp: float = 0.50
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_long=self.ma_long,
                                  hh_ll_window=self.hh_ll_window)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)) or pd.isna(row.get("HH", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hh = float(row["HH"])
        ll = float(row["LL"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)

        bull = close > ma_l

        if bull:
            if close > hh:
                exp = min(self.bull_breakout_exp, cb_cap)
            else:
                exp = min(self.bull_hold_exp, cb_cap)
            return exp, 0.0, 1.0 - exp
        else:
            if close < ll:
                exp = min(self.bear_breakdown_exp, cb_cap)
                return 0.0, exp, 1.0 - exp
            return 0.0, 0.0, 1.0


class TrendMeanReversion(BaseStrategy):
    """Trend filter (MA200) + RSI mean reversion + circuit breaker.

    Logic:
      - Bull regime: Close > MA200
      - Oversold (RSI < threshold) in bull -> TQQQ (buy the dip)
      - Overbought (RSI > threshold) -> reduce / go SQQQ
      - Neutral RSI in bull -> moderate TQQQ
      - Bear regime + overbought -> SQQQ
      - Circuit breaker caps all exposure
    """
    name = "TrendMeanReversion"
    description = "MA200 regime + RSI mean reversion + circuit breaker"

    ma_long: int = 200
    rsi_period: int = 2
    rsi_oversold: float = 10.0
    rsi_overbought: float = 90.0
    bull_oversold_exp: float = 0.80
    bull_neutral_exp: float = 0.40
    bear_overbought_exp: float = 0.40
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_long=self.ma_long,
                                  rsi_period=self.rsi_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)) or pd.isna(row.get("RSI", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        rsi_val = float(row["RSI"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)
        bull = close > ma_l

        if bull:
            if rsi_val < self.rsi_oversold:
                exp = min(self.bull_oversold_exp, cb_cap)
            elif rsi_val > self.rsi_overbought:
                # Overbought in bull: reduce to cash
                return 0.0, 0.0, 1.0
            else:
                exp = min(self.bull_neutral_exp, cb_cap)
            return exp, 0.0, 1.0 - exp
        else:
            if rsi_val > self.rsi_overbought:
                exp = min(self.bear_overbought_exp, cb_cap)
                return 0.0, exp, 1.0 - exp
            return 0.0, 0.0, 1.0


class TrendVolFilter(BaseStrategy):
    """Trend filter (MA200 + MA cross) + volatility regime filter + circuit breaker.

    Logic:
      - Bull regime: Close > MA200 AND MA_short > MA_mid
      - Vol filter: if annualized vol > threshold, reduce exposure
      - ADX filter: if ADX < threshold, reduce exposure (no trend)
      - Layered exposure sizing based on signal agreement
    """
    name = "TrendVolFilter"
    description = "MA regime + MA cross + volatility filter + ADX filter + circuit breaker"

    ma_short: int = 20
    ma_mid: int = 50
    ma_long: int = 200
    vol_window: int = 20
    adx_period: int = 14
    vol_threshold: float = 0.35
    adx_threshold: float = 15.0
    strong_bull_exp: float = 0.70
    weak_bull_exp: float = 0.30
    bear_exp: float = 0.30
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_mid=self.ma_mid,
                                  ma_long=self.ma_long, vol_window=self.vol_window,
                                  adx_period=self.adx_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_short", "MA_mid", "MA_long", "Vol", "ADX"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_m = float(row["MA_mid"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])
        adx_val = float(row["ADX"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)

        above_ma200 = close > ma_l
        ma_cross_bull = ma_s > ma_m
        high_vol = vol > self.vol_threshold
        no_trend = adx_val < self.adx_threshold

        if above_ma200 and ma_cross_bull:
            exp = self.strong_bull_exp
            if high_vol:
                exp = min(exp, self.weak_bull_exp)
            if no_trend:
                exp = min(exp, self.weak_bull_exp)
            exp = min(exp, cb_cap)
            return exp, 0.0, 1.0 - exp
        elif not above_ma200 and not ma_cross_bull:
            exp = self.bear_exp
            if high_vol:
                exp = min(exp, 0.15)
            exp = min(exp, cb_cap)
            return 0.0, exp, 1.0 - exp
        else:
            return 0.0, 0.0, 1.0


class TrendBreakoutVol(BaseStrategy):
    """Trend (MA200) + Breakout (HH/LL) + Volatility filter + circuit breaker.

    Logic:
      - Bull regime: Close > MA200
      - Breakout confirmation: Close > prior HH
      - Vol filter reduces exposure in high-vol regimes
      - Three-level exposure: breakout > hold > risk-off
      - Bear: breakdown + low vol -> SQQQ, else cash
    """
    name = "TrendBreakoutVol"
    description = "MA200 + breakout + vol filter + circuit breaker"

    ma_long: int = 200
    hh_ll_window: int = 60
    vol_window: int = 20
    vol_threshold: float = 0.35
    breakout_exp: float = 0.80
    hold_exp: float = 0.40
    bear_exp: float = 0.40
    vol_cap: float = 0.30
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_long=self.ma_long,
                                  hh_ll_window=self.hh_ll_window,
                                  vol_window=self.vol_window)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "HH", "LL", "Vol"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hh = float(row["HH"])
        ll = float(row["LL"])
        vol = float(row["Vol"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)
        high_vol = vol > self.vol_threshold
        bull = close > ma_l

        if bull:
            if close > hh:
                exp = self.breakout_exp
            else:
                exp = self.hold_exp
            if high_vol:
                exp = min(exp, self.vol_cap)
            exp = min(exp, cb_cap)
            return exp, 0.0, 1.0 - exp
        else:
            if close < ll and not high_vol:
                exp = min(self.bear_exp, cb_cap)
                return 0.0, exp, 1.0 - exp
            return 0.0, 0.0, 1.0


class TrendMRCircuitBreaker(BaseStrategy):
    """Trend (MA200 + MA cross) + RSI mean reversion + vol filter + circuit breaker.

    Combines trend direction, mean reversion timing, volatility gating,
    and drawdown protection into one interpretable ensemble.

    Logic:
      - Score from: MA200 direction (+/-1), MA20>MA50 (+/-1), RSI zone (+/-1)
      - Vol filter caps exposure when vol > threshold
      - ADX filter reduces exposure when trend is weak
      - Circuit breaker overrides all during drawdowns
    """
    name = "TrendMRCircuitBreaker"
    description = "Trend + MA cross + RSI + vol filter + ADX + circuit breaker"

    ma_short: int = 20
    ma_mid: int = 50
    ma_long: int = 200
    rsi_period: int = 2
    vol_window: int = 20
    adx_period: int = 14
    rsi_oversold: float = 10.0
    rsi_overbought: float = 90.0
    vol_threshold: float = 0.35
    adx_threshold: float = 15.0
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_mid=self.ma_mid,
                                  ma_long=self.ma_long, rsi_period=self.rsi_period,
                                  vol_window=self.vol_window,
                                  adx_period=self.adx_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_short", "MA_mid", "MA_long", "RSI", "Vol", "ADX"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_m = float(row["MA_mid"])
        ma_l = float(row["MA_long"])
        rsi_val = float(row["RSI"])
        vol = float(row["Vol"])
        adx_val = float(row["ADX"])
        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)

        # Directional score
        score = 0
        score += 1 if close > ma_l else -1      # regime
        score += 1 if ma_s > ma_m else -1        # intermediate trend
        if rsi_val < self.rsi_oversold:
            score += 1                            # oversold = bullish
        elif rsi_val > self.rsi_overbought:
            score -= 1                            # overbought = bearish

        # Exposure from score
        strength = abs(score)
        if strength == 0:
            base_exp = 0.0
        elif strength == 1:
            base_exp = 0.25
        elif strength == 2:
            base_exp = 0.55
        else:
            base_exp = 0.80

        # Apply filters
        exp = base_exp
        if vol > self.vol_threshold:
            exp = min(exp, 0.30)
        if adx_val < self.adx_threshold:
            exp = min(exp, 0.30)
        exp = min(exp, cb_cap)

        if score > 0:
            return exp, 0.0, 1.0 - exp
        elif score < 0:
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0


class FullEnsembleV2(BaseStrategy):
    """Enhanced full ensemble with configurable signal weights.

    Combines all available signals with explicit weights:
      - S1: Breakout/breakdown (HH/LL)
      - S2: Long regime filter (MA200)
      - S3: Intermediate trend (MA_short vs MA_mid)
      - S4: Mean reversion (RSI)
      - S5: Volatility risk-off
      - S6: No-trend (ADX)
      - S7: Circuit breaker

    The weighted score determines direction and exposure. Filters (S5-S7)
    cap exposure rather than contributing to direction.
    """
    name = "FullEnsembleV2"
    description = "Weighted ensemble of breakout + regime + trend + RSI + vol + ADX + CB"

    ma_short: int = 20
    ma_mid: int = 50
    ma_long: int = 200
    rsi_period: int = 2
    hh_ll_window: int = 60
    vol_window: int = 20
    adx_period: int = 14
    w_breakout: float = 2.0
    w_regime: float = 2.0
    w_trend: float = 1.0
    w_mr: float = 1.0
    vol_threshold: float = 0.35
    adx_threshold: float = 15.0
    cb_severe_dd: float = 0.15
    cb_moderate_dd: float = 0.10

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_mid=self.ma_mid,
                                  ma_long=self.ma_long, rsi_period=self.rsi_period,
                                  hh_ll_window=self.hh_ll_window,
                                  vol_window=self.vol_window,
                                  adx_period=self.adx_period)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_short", "MA_mid", "MA_long", "RSI", "Vol", "ADX", "HH", "LL"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_m = float(row["MA_mid"])
        ma_l = float(row["MA_long"])
        rsi_val = float(row["RSI"])
        vol = float(row["Vol"])
        adx_val = float(row["ADX"])
        hh = float(row["HH"])
        ll = float(row["LL"])

        cb_cap = compute_circuit_breaker_cap(equity, peak_equity,
                                             self.cb_severe_dd, self.cb_moderate_dd)

        # S1: Breakout
        if close > hh:
            s1 = 1
        elif close < ll:
            s1 = -1
        else:
            s1 = 0

        # S2: Regime
        s2 = 1 if close > ma_l else -1

        # S3: Intermediate trend
        s3 = 1 if ma_s > ma_m else -1

        # S4: Mean reversion
        if rsi_val < 10:
            s4 = 1
        elif rsi_val > 90:
            s4 = -1
        else:
            s4 = 0

        # Weighted score
        score = (self.w_breakout * s1 + self.w_regime * s2 +
                 self.w_trend * s3 + self.w_mr * s4)
        max_score = self.w_breakout + self.w_regime + self.w_trend + self.w_mr
        norm_strength = abs(score) / max_score if max_score > 0 else 0

        # Exposure from normalized strength
        if norm_strength < 0.15:
            base_exp = 0.0
        elif norm_strength < 0.35:
            base_exp = 0.30
        elif norm_strength < 0.65:
            base_exp = 0.60
        else:
            base_exp = 0.90

        # Caps
        exp = base_exp
        if vol > self.vol_threshold:
            exp = min(exp, 0.30)
        if adx_val < self.adx_threshold:
            exp = min(exp, 0.30)
        exp = min(exp, cb_cap)

        if score > 0:
            return exp, 0.0, 1.0 - exp
        elif score < 0:
            return 0.0, exp, 1.0 - exp
        return 0.0, 0.0, 1.0
