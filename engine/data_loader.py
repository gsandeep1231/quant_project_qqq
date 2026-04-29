"""Data download, caching, and incremental update logic."""

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

from config.settings import (
    POLYGON_API_KEY, DATA_CACHE, ALL_TICKERS, SIGNAL_TICKERS, TIMEZONE
)

logger = logging.getLogger(__name__)


def _cache_path(ticker: str) -> Path:
    return DATA_CACHE / f"{ticker}_daily.csv"


def _load_cached(ticker: str) -> pd.DataFrame | None:
    path = _cache_path(ticker)
    if path.exists():
        df = pd.read_csv(path, parse_dates=["Date"])
        logger.info(f"Loaded {len(df)} cached rows for {ticker}")
        return df
    return None


def _save_cache(ticker: str, df: pd.DataFrame) -> None:
    path = _cache_path(ticker)
    df.to_csv(path, index=False)
    logger.info(f"Cached {len(df)} rows for {ticker}")


def _download_polygon(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Download daily OHLCV from Polygon.io."""
    if not POLYGON_API_KEY:
        return None
    import requests
    try:
        url = (
            f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/"
            f"{start}/{end}?adjusted=true&sort=asc&limit=50000"
            f"&apiKey={POLYGON_API_KEY}"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("resultsCount", 0) == 0:
            return None
        rows = data["results"]
        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(TIMEZONE).dt.normalize()
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df["Date"] = df["Date"].dt.tz_localize(None)
        logger.info(f"Polygon: downloaded {len(df)} rows for {ticker}")
        return df
    except Exception as e:
        logger.warning(f"Polygon download failed for {ticker}: {e}")
        return None


def _download_yfinance(ticker: str, start: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV from yfinance."""
    import yfinance as yf
    kwargs = {"auto_adjust": True}
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = "max"
    raw = yf.download(ticker, progress=False, **kwargs)
    if raw.empty:
        logger.warning(f"yfinance returned empty data for {ticker}")
        return pd.DataFrame()
    # Handle multi-level columns from yfinance
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index()
    df = df.rename(columns={"index": "Date"})
    if "Date" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "Date"})
    dates = pd.to_datetime(df["Date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    df["Date"] = dates
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    logger.info(f"yfinance: downloaded {len(df)} rows for {ticker}")
    return df


def download_ticker(ticker: str, force_full: bool = False) -> pd.DataFrame:
    """Download or update data for a single ticker with caching."""
    cached = None if force_full else _load_cached(ticker)

    if cached is not None and len(cached) > 0:
        last_date = pd.to_datetime(cached["Date"]).max()
        start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        today = datetime.now().strftime("%Y-%m-%d")
        if start > today:
            logger.info(f"{ticker} cache is up to date")
            return cached

        new_data = _download_polygon(ticker, start, today)
        if new_data is None or new_data.empty:
            new_data = _download_yfinance(ticker, start=start)

        if new_data is not None and not new_data.empty:
            df = pd.concat([cached, new_data], ignore_index=True)
        else:
            df = cached
    else:
        today = datetime.now().strftime("%Y-%m-%d")
        df = _download_polygon(ticker, "2010-01-01", today)
        if df is None or df.empty:
            df = _download_yfinance(ticker)

    if df.empty:
        logger.error(f"No data available for {ticker}")
        return df

    # Deduplicate and sort
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset="Date", keep="last")
    df = df.sort_values("Date").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"])

    _save_cache(ticker, df)
    return df


def load_all_data(force_full: bool = False,
                   include_signals: bool = True) -> dict[str, pd.DataFrame]:
    """Download/update all tickers and return dict of DataFrames."""
    data: dict[str, pd.DataFrame] = {}
    for ticker in ALL_TICKERS:
        data[ticker] = download_ticker(ticker, force_full=force_full)

    # Warn if QQQ is missing and TQQQ available
    if data.get("QQQ") is None or data["QQQ"].empty:
        if data.get("TQQQ") is not None and not data["TQQQ"].empty:
            logger.warning("QQQ data unavailable, deriving proxy from TQQQ")
            data["QQQ"] = data["TQQQ"].copy()

    # Download cross-asset signal tickers (VIX, HYG, TLT)
    if include_signals:
        for ticker in SIGNAL_TICKERS:
            try:
                df = download_ticker(ticker, force_full=force_full)
                if df is not None and not df.empty:
                    data[ticker] = df
                    logger.info(f"Loaded signal ticker {ticker}: {len(df)} rows")
                else:
                    logger.warning(f"No data for signal ticker {ticker}")
            except Exception as e:
                logger.warning(f"Failed to load signal ticker {ticker}: {e}")

    return data


def align_data(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Align all DataFrames to common dates.

    Core tickers (QQQ, TQQQ, SQQQ) are strictly aligned.
    Signal tickers (VIX, HYG, TLT) are aligned to available dates within the
    core range and forward-filled for missing days.
    """
    core_tickers = [t for t in ALL_TICKERS if t in data and data[t] is not None and not data[t].empty]
    signal_tickers_present = [t for t in SIGNAL_TICKERS if t in data and data[t] is not None and not data[t].empty]

    # Strict intersection for core tickers
    common_dates = None
    for ticker in core_tickers:
        dates = set(data[ticker]["Date"])
        common_dates = dates if common_dates is None else common_dates & dates

    if not common_dates:
        raise ValueError("No common trading dates across core tickers")

    common_dates_sorted = sorted(common_dates)
    aligned: dict[str, pd.DataFrame] = {}

    for ticker in core_tickers:
        df = data[ticker]
        mask = df["Date"].isin(common_dates_sorted)
        aligned[ticker] = df[mask].sort_values("Date").reset_index(drop=True)

    # Signal tickers: align to core dates, forward-fill missing
    for ticker in signal_tickers_present:
        df = data[ticker].copy()
        df = df.sort_values("Date").drop_duplicates(subset="Date", keep="last")
        df = df.set_index("Date").reindex(pd.DatetimeIndex(common_dates_sorted))
        df = df.ffill()
        df = df.reset_index().rename(columns={"index": "Date"})
        aligned[ticker] = df

    logger.info(f"Aligned data: {len(common_dates_sorted)} common trading days "
                f"from {common_dates_sorted[0].date()} to {common_dates_sorted[-1].date()}")
    if signal_tickers_present:
        logger.info(f"Signal tickers aligned: {signal_tickers_present}")
    return aligned
