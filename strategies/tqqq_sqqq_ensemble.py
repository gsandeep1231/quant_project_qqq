"""Primary TQQQ/SQQQ/Cash ensemble strategy."""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import compute_indicators
from engine.signals import compute_signal_row, compute_circuit_breaker_cap
from config.settings import (
    MA_SHORT, MA_MID, MA_LONG, RSI_PERIOD, VOL_WINDOW,
    ADX_PERIOD, HH_LL_WINDOW, VOL_RISK_OFF_THRESHOLD,
    NO_TREND_ADX_THRESHOLD, CB_SEVERE_DD, CB_MODERATE_DD,
    CB_SEVERE_CAP, CB_MODERATE_CAP,
)


class TQQQSQQQEnsemble(BaseStrategy):
    name = "TQQQSQQQEnsemble"
    description = "Primary ensemble strategy using breakout, regime, trend, mean-reversion, vol, and ADX signals"

    ma_short: int = MA_SHORT
    ma_mid: int = MA_MID
    ma_long: int = MA_LONG
    rsi_period: int = RSI_PERIOD
    vol_window: int = VOL_WINDOW
    adx_period: int = ADX_PERIOD
    hh_ll_window: int = HH_LL_WINDOW
    vol_risk_off_threshold: float = VOL_RISK_OFF_THRESHOLD
    adx_no_trend_threshold: float = NO_TREND_ADX_THRESHOLD
    cb_severe_dd: float = CB_SEVERE_DD
    cb_moderate_dd: float = CB_MODERATE_DD
    cb_severe_cap: float = CB_SEVERE_CAP
    cb_moderate_cap: float = CB_MODERATE_CAP

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_indicators(
            qqq,
            ma_short=self.ma_short,
            ma_mid=self.ma_mid,
            ma_long=self.ma_long,
            rsi_period=self.rsi_period,
            vol_window=self.vol_window,
            adx_period=self.adx_period,
            hh_ll_window=self.hh_ll_window,
        )

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]

        for col in ["MA_short", "MA_mid", "MA_long", "RSI", "Vol", "ADX", "HH", "LL"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        cb_cap = compute_circuit_breaker_cap(
            equity, peak_equity,
            self.cb_severe_dd, self.cb_moderate_dd,
            self.cb_severe_cap, self.cb_moderate_cap,
        )

        result = compute_signal_row(
            close=float(row["Close"]),
            hh=float(row["HH"]),
            ll=float(row["LL"]),
            ma200=float(row["MA_long"]),
            ma20=float(row["MA_short"]),
            ma50=float(row["MA_mid"]),
            rsi2=float(row["RSI"]),
            vol20=float(row["Vol"]),
            adx14=float(row["ADX"]),
            cb_cap=cb_cap,
            vol_threshold=self.vol_risk_off_threshold,
            adx_threshold=self.adx_no_trend_threshold,
        )

        return result.tqqq_alloc, result.sqqq_alloc, result.cash_alloc
