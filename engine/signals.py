"""Signal computation for the ensemble strategy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SignalResult:
    """Result of signal computation for one bar."""
    s1: int  # Breakout trend
    s2: int  # Long regime filter
    s3: int  # Intermediate trend
    s4: int  # Mean reversion
    risk_off: bool  # Volatility risk-off
    no_trend: bool  # ADX no-trend
    score: int  # Directional score S
    strength: int  # abs(S)
    base_exposure: float  # Before caps
    final_exposure: float  # After caps
    tqqq_alloc: float
    sqqq_alloc: float
    cash_alloc: float


def compute_signal_row(close: float, hh: float, ll: float,
                       ma200: float, ma20: float, ma50: float,
                       rsi2: float, vol20: float, adx14: float,
                       cb_cap: float = 1.0,
                       vol_threshold: float = 0.35,
                       adx_threshold: float = 15.0) -> SignalResult:
    """Compute signals and allocations for a single bar."""
    # S1 Breakout trend
    if close > hh:
        s1 = 1
    elif close < ll:
        s1 = -1
    else:
        s1 = 0

    # S2 Long regime filter
    s2 = 1 if close > ma200 else -1

    # S3 Intermediate trend
    s3 = 1 if ma20 > ma50 else -1

    # S4 Mean reversion
    if rsi2 < 10:
        s4 = 1
    elif rsi2 > 90:
        s4 = -1
    else:
        s4 = 0

    # S5 Volatility risk-off
    risk_off = vol20 > vol_threshold

    # S6 No-trend
    no_trend = adx14 < adx_threshold

    # Directional score
    score = 2 * s1 + 2 * s2 + 1 * s3 + 1 * s4
    strength = abs(score)

    # Base exposure
    if strength <= 1:
        base_exp = 0.0
    elif strength <= 3:
        base_exp = 0.30
    elif strength <= 5:
        base_exp = 0.60
    else:
        base_exp = 0.90

    # Apply caps
    exp = base_exp
    if risk_off:
        exp = min(exp, 0.30)
    if no_trend:
        exp = min(exp, 0.30)
    exp = min(exp, cb_cap)

    # Final allocations
    if score > 0:
        tqqq, sqqq, cash = exp, 0.0, 1.0 - exp
    elif score < 0:
        tqqq, sqqq, cash = 0.0, exp, 1.0 - exp
    else:
        tqqq, sqqq, cash = 0.0, 0.0, 1.0

    return SignalResult(
        s1=s1, s2=s2, s3=s3, s4=s4,
        risk_off=risk_off, no_trend=no_trend,
        score=score, strength=strength,
        base_exposure=base_exp, final_exposure=exp,
        tqqq_alloc=tqqq, sqqq_alloc=sqqq, cash_alloc=cash,
    )


def compute_circuit_breaker_cap(equity: float, peak_equity: float,
                                severe_dd: float = 0.15,
                                moderate_dd: float = 0.10,
                                severe_cap: float = 0.00,
                                moderate_cap: float = 0.30) -> float:
    """Compute circuit breaker cap based on drawdown from peak."""
    if peak_equity <= 0:
        return 1.0
    dd = (peak_equity - equity) / peak_equity
    if dd >= severe_dd:
        return severe_cap
    elif dd >= moderate_dd:
        return moderate_cap
    return 1.0
