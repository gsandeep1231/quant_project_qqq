"""Technical indicators implemented without TA-Lib."""

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 2) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    return result


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average Directional Index."""
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx_val


def annualized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling annualized realized volatility from log returns."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=window, min_periods=window).std() * np.sqrt(252)


def highest_high(close: pd.Series, window: int = 60) -> pd.Series:
    """Highest close in rolling window."""
    return close.rolling(window=window, min_periods=window).max()


def lowest_low(close: pd.Series, window: int = 60) -> pd.Series:
    """Lowest close in rolling window."""
    return close.rolling(window=window, min_periods=window).min()


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: (middle, upper, lower)."""
    middle = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


# ── New indicators for crash detection ────────────────────────────────────

def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD: (macd_line, signal_line, histogram).

    MACD line crossing below signal line = bearish momentum shift.
    Histogram turning negative = weakening trend.
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def rate_of_change(close: pd.Series, period: int = 20) -> pd.Series:
    """Rate of Change (ROC): percentage change over N bars.

    Sharp negative ROC = momentum crash. Useful for detecting
    sudden selloffs that precede sustained bear moves.
    """
    return (close / close.shift(period) - 1.0) * 100.0


def ma_slope(close: pd.Series, ma_period: int = 200,
             slope_window: int = 20) -> pd.Series:
    """Slope of a moving average over a lookback window.

    Positive slope = uptrend intact even if price dips below MA.
    Negative slope = structural downtrend, stay out.
    Returned as annualized percentage change.
    """
    ma = sma(close, ma_period)
    slope = (ma / ma.shift(slope_window) - 1.0) * (252 / slope_window)
    return slope


def relative_strength(series_a: pd.Series, series_b: pd.Series,
                      period: int = 20) -> pd.Series:
    """Relative strength ratio (A/B) smoothed with SMA.

    Used for cross-asset signals like HYG/SPY (credit stress)
    or TLT/SPY (flight to safety).
    """
    ratio = series_a / series_b.replace(0, np.nan)
    return sma(ratio, period)


def percent_from_ma(close: pd.Series, ma_period: int = 200) -> pd.Series:
    """How far price is from its MA, as a percentage.

    Large negative values = deeply oversold (potential bounce).
    Large positive values = stretched (potential pullback).
    """
    ma = sma(close, ma_period)
    return ((close - ma) / ma) * 100.0


# ── Extended compute_indicators ──────────────────────────────────────────

def compute_indicators(df: pd.DataFrame,
                       ma_short: int = 20,
                       ma_mid: int = 50,
                       ma_long: int = 200,
                       rsi_period: int = 2,
                       vol_window: int = 20,
                       adx_period: int = 14,
                       hh_ll_window: int = 60) -> pd.DataFrame:
    """Compute all indicators on a QQQ DataFrame, returning a copy with indicator columns."""
    out = df.copy()
    c = out["Close"]
    out["MA_short"] = sma(c, ma_short)
    out["MA_mid"] = sma(c, ma_mid)
    out["MA_long"] = sma(c, ma_long)
    out["RSI"] = rsi(c, rsi_period)
    out["Vol"] = annualized_volatility(c, vol_window)
    out["ADX"] = adx(out["High"], out["Low"], c, adx_period)
    # Shift by 1 to exclude current bar — prevents lookahead bias.
    out["HH"] = highest_high(c, hh_ll_window).shift(1)
    out["LL"] = lowest_low(c, hh_ll_window).shift(1)
    return out


def compute_extended_indicators(df: pd.DataFrame,
                                ma_short: int = 20,
                                ma_mid: int = 50,
                                ma_long: int = 200,
                                rsi_period: int = 2,
                                vol_window: int = 20,
                                adx_period: int = 14,
                                hh_ll_window: int = 60,
                                macd_fast: int = 12,
                                macd_slow: int = 26,
                                macd_signal: int = 9,
                                roc_period: int = 20,
                                slope_window: int = 20) -> pd.DataFrame:
    """Compute all indicators including MACD, ROC, MA slope, percent-from-MA."""
    out = compute_indicators(df, ma_short, ma_mid, ma_long, rsi_period,
                             vol_window, adx_period, hh_ll_window)
    c = out["Close"]

    # MACD
    macd_line, signal_line, histogram = macd(c, macd_fast, macd_slow, macd_signal)
    out["MACD"] = macd_line
    out["MACD_signal"] = signal_line
    out["MACD_hist"] = histogram

    # Rate of change
    out["ROC"] = rate_of_change(c, roc_period)

    # Slope of MA200
    out["MA_slope"] = ma_slope(c, ma_long, slope_window)

    # Percent from MA200
    out["Pct_from_MA"] = percent_from_ma(c, ma_long)

    return out
