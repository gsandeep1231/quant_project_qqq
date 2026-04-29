"""Aggressive multi-indicator strategies designed to beat TQQQ buy-and-hold.

Philosophy: Stay nearly 100% in TQQQ during bull markets. The ONLY way to
beat buy-and-hold is to avoid the major crashes (2020, 2022) while staying
invested the rest of the time. Every day in cash during a bull run is a drag.

These strategies default to HIGH exposure and only reduce on strong,
confirmed bear signals -- not every minor dip.
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_indicators, bollinger_bands
from engine.signals import compute_circuit_breaker_cap


class CrashDodger(BaseStrategy):
    """Stay 100% TQQQ unless MA200 breaks down. Simple and aggressive.

    Logic:
      - Close > MA200 -> 100% TQQQ
      - Close < MA200 -> 100% Cash
      - That's it. No partial positions, no SQQQ.

    The idea: MA200 crossover historically catches major bear markets
    (2020, 2022) with acceptable whipsaw cost.
    """
    name = "CrashDodger"
    description = "100% TQQQ above MA200, 100% cash below"

    ma_long: int = 200

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_long=self.ma_long)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])

        if close > ma_l:
            return 1.0, 0.0, 0.0
        else:
            return 0.0, 0.0, 1.0


class CrashDodgerDual(BaseStrategy):
    """100% TQQQ in bull, partial SQQQ in bear, with confirmation.

    Logic:
      - Close > MA200 AND MA_short > MA200 -> 100% TQQQ
      - Close < MA200 AND MA_short < MA200 -> 50% SQQQ + 50% Cash
      - Mixed signals -> 100% Cash (transition zone)
    """
    name = "CrashDodgerDual"
    description = "100% TQQQ in bull, 50% SQQQ in confirmed bear"

    ma_short: int = 50
    ma_long: int = 200
    bear_sqqq_alloc: float = 0.50

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)) or pd.isna(row.get("MA_short", np.nan)):
            return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])

        if close > ma_l and ma_s > ma_l:
            return 1.0, 0.0, 0.0
        elif close < ma_l and ma_s < ma_l:
            sqqq = self.bear_sqqq_alloc
            return 0.0, sqqq, 1.0 - sqqq
        else:
            return 0.0, 0.0, 1.0


class AggressiveTrendRider(BaseStrategy):
    """High-exposure trend follower with vol-based crash protection.

    Logic:
      - Bull (Close > MA200): 100% TQQQ
      - Bull + high vol: reduce to 50% TQQQ (vol spike = trouble brewing)
      - Bear (Close < MA200): 100% Cash
      - Bear + confirmed (MA50 < MA200): 30% SQQQ + 70% Cash
    """
    name = "AggressiveTrendRider"
    description = "100% TQQQ in bull, vol-gated, SQQQ in confirmed bear"

    ma_short: int = 50
    ma_long: int = 200
    vol_window: int = 20
    vol_threshold: float = 0.35
    bull_vol_reduce: float = 0.50
    bear_sqqq: float = 0.30

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long,
                                  vol_window=self.vol_window)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_short", "MA_long", "Vol"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])
        vol = float(row["Vol"])

        if close > ma_l:
            if vol > self.vol_threshold:
                return self.bull_vol_reduce, 0.0, 1.0 - self.bull_vol_reduce
            return 1.0, 0.0, 0.0
        else:
            if ma_s < ma_l:
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            return 0.0, 0.0, 1.0


class MomentumCrashDodger(BaseStrategy):
    """TQQQ with breakout confirmation + crash protection.

    Logic:
      - Close > MA200 AND Close > prior HH -> 100% TQQQ (strong bull)
      - Close > MA200 but below HH -> 70% TQQQ (normal bull)
      - Close < MA200 AND Close < prior LL -> 40% SQQQ (crash mode)
      - Close < MA200 but above LL -> Cash (wait and see)
    """
    name = "MomentumCrashDodger"
    description = "High TQQQ with breakout boost, crash protection via HH/LL"

    ma_long: int = 200
    hh_ll_window: int = 60
    strong_bull_exp: float = 1.0
    normal_bull_exp: float = 0.70
    crash_sqqq: float = 0.40

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_long=self.ma_long,
                                  hh_ll_window=self.hh_ll_window)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "HH", "LL"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hh = float(row["HH"])
        ll = float(row["LL"])

        if close > ma_l:
            if close > hh:
                return self.strong_bull_exp, 0.0, 1.0 - self.strong_bull_exp
            return self.normal_bull_exp, 0.0, 1.0 - self.normal_bull_exp
        else:
            if close < ll:
                return 0.0, self.crash_sqqq, 1.0 - self.crash_sqqq
            return 0.0, 0.0, 1.0


class DipBuyer(BaseStrategy):
    """Stay in TQQQ, buy more aggressively on RSI dips in bull markets.

    Logic:
      - Bull regime (Close > MA200):
        - RSI oversold (<15): 100% TQQQ (buy the dip hard)
        - Normal: 90% TQQQ
        - RSI overbought (>85): reduce to 60% TQQQ (take some off)
      - Bear regime (Close < MA200):
        - Cash
      - Circuit breaker: if drawdown > 20% from peak, go to cash
    """
    name = "DipBuyer"
    description = "90-100% TQQQ in bull, buy dips via RSI, cash in bear + CB"

    ma_long: int = 200
    rsi_period: int = 2
    rsi_oversold: float = 15.0
    rsi_overbought: float = 85.0
    normal_exp: float = 0.90
    overbought_exp: float = 0.60
    cb_threshold: float = 0.20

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

        # Circuit breaker
        if peak_equity > 0:
            dd = (peak_equity - equity) / peak_equity
            if dd > self.cb_threshold:
                return 0.0, 0.0, 1.0

        if close > ma_l:
            if rsi_val < self.rsi_oversold:
                return 1.0, 0.0, 0.0
            elif rsi_val > self.rsi_overbought:
                return self.overbought_exp, 0.0, 1.0 - self.overbought_exp
            else:
                return self.normal_exp, 0.0, 1.0 - self.normal_exp
        else:
            return 0.0, 0.0, 1.0


class FullAggressiveEnsemble(BaseStrategy):
    """Aggressive ensemble: high TQQQ default + multiple exit signals.

    Combines trend, vol, and RSI but with aggressive bull-side positioning.

    Logic:
      - Start with 100% TQQQ exposure assumption
      - Subtract exposure for each bear signal:
        - Close < MA200: go to cash immediately
        - If also MA50 < MA200: add SQQQ position
        - High vol in bear: increase SQQQ
      - In bull, only reduce on RSI overbought + high vol combo
    """
    name = "FullAggressiveEnsemble"
    description = "100% TQQQ default, multi-signal bear exit, vol + RSI fine-tuning"

    ma_short: int = 50
    ma_long: int = 200
    rsi_period: int = 2
    vol_window: int = 20
    vol_threshold: float = 0.35
    rsi_overbought: float = 90.0
    bull_overbought_vol_exp: float = 0.50
    bear_sqqq: float = 0.30
    bear_high_vol_sqqq: float = 0.50

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(qqq, ma_short=self.ma_short, ma_long=self.ma_long,
                                  rsi_period=self.rsi_period, vol_window=self.vol_window)

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_short", "MA_long", "RSI", "Vol"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_s = float(row["MA_short"])
        ma_l = float(row["MA_long"])
        rsi_val = float(row["RSI"])
        vol = float(row["Vol"])

        bull = close > ma_l
        high_vol = vol > self.vol_threshold

        if bull:
            # Only reduce on overbought + high vol combo
            if rsi_val > self.rsi_overbought and high_vol:
                return self.bull_overbought_vol_exp, 0.0, 1.0 - self.bull_overbought_vol_exp
            return 1.0, 0.0, 0.0
        else:
            # Bear regime
            confirmed_bear = ma_s < ma_l
            if confirmed_bear and high_vol:
                sqqq = self.bear_high_vol_sqqq
                return 0.0, sqqq, 1.0 - sqqq
            elif confirmed_bear:
                sqqq = self.bear_sqqq
                return 0.0, sqqq, 1.0 - sqqq
            return 0.0, 0.0, 1.0
