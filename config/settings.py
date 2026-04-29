"""Centralized default settings for the quant framework."""

import os
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # .env loading is optional; use shell exports instead

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_CACHE = PROJECT_ROOT / "data" / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
BACKTEST_DIR = OUTPUT_DIR / "backtests"
METRICS_DIR = OUTPUT_DIR / "metrics"
TRADES_DIR = OUTPUT_DIR / "trades"
PLOTS_DIR = OUTPUT_DIR / "plots"
SUMMARIES_DIR = OUTPUT_DIR / "summaries"
WF_DIR = OUTPUT_DIR / "walk_forward"

for d in [DATA_RAW, DATA_PROCESSED, DATA_CACHE, BACKTEST_DIR, METRICS_DIR,
          TRADES_DIR, PLOTS_DIR / "equity_curves", PLOTS_DIR / "monthly",
          PLOTS_DIR / "heatmaps", PLOTS_DIR / "drawdowns",
          PLOTS_DIR / "walk_forward", SUMMARIES_DIR, WF_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────────────────
POLYGON_API_KEY: str = os.getenv("POLYGON_API_KEY", "")
ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# ── Trading ────────────────────────────────────────────────────────────────
TRADING_MODE: str = os.getenv("TRADING_MODE", "paper")  # "paper" or "live"
INITIAL_CAPITAL: float = float(os.getenv("INITIAL_CAPITAL", "100000"))

# ── Universe ───────────────────────────────────────────────────────────────
SIGNAL_TICKER: str = "QQQ"
TRADE_TICKERS: list[str] = ["TQQQ", "SQQQ"]
ALL_TICKERS: list[str] = ["QQQ", "TQQQ", "SQQQ"]
# Extra tickers for cross-asset signals (VIX, credit, treasuries)
SIGNAL_TICKERS: list[str] = ["^VIX", "HYG", "TLT"]
TIMEZONE: str = "America/New_York"

# ── Backtest defaults ─────────────────────────────────────────────────────
SLIPPAGE_BPS: float = float(os.getenv("SLIPPAGE_BPS", "5"))  # basis points
COMMISSION_PER_SHARE: float = float(os.getenv("COMMISSION_PER_SHARE", "0.0"))

# ── Scheduler ──────────────────────────────────────────────────────────────
DAILY_RUN_TIME: str = "15:30"  # ET, 30 min before close

# ── Default strategy parameters ───────────────────────────────────────────
DEFAULT_STRATEGY: str = "TQQQSQQQEnsemble"

# ── Indicator defaults ─────────────────────────────────────────────────────
MA_SHORT: int = 20
MA_MID: int = 50
MA_LONG: int = 200
RSI_PERIOD: int = 2
VOL_WINDOW: int = 20
ADX_PERIOD: int = 14
HH_LL_WINDOW: int = 60

# ── Circuit breaker ───────────────────────────────────────────────────────
CB_SEVERE_DD: float = 0.15
CB_MODERATE_DD: float = 0.10
CB_SEVERE_CAP: float = 0.00
CB_MODERATE_CAP: float = 0.30

# ── Volatility risk-off ───────────────────────────────────────────────────
VOL_RISK_OFF_THRESHOLD: float = 0.35
NO_TREND_ADX_THRESHOLD: float = 15.0

# ── Parameter sweep ──────────────────────────────────────────────────────
SWEEP_OOS_FRACTION: float = float(os.getenv("SWEEP_OOS_FRACTION", "0.30"))
SWEEP_TOP_N: int = int(os.getenv("SWEEP_TOP_N", "10"))
SWEEP_OVERFIT_THRESHOLD: float = float(os.getenv("SWEEP_OVERFIT_THRESHOLD", "0.50"))

# ── Walk-forward optimization ─────────────────────────────────────────────
WF_TRAIN_YEARS: int = int(os.getenv("WF_TRAIN_YEARS", "5"))
WF_VAL_YEARS: int = int(os.getenv("WF_VAL_YEARS", "2"))
WF_STEP_YEARS: int = int(os.getenv("WF_STEP_YEARS", "1"))
WF_MIN_TRAIN_BARS: int = int(os.getenv("WF_MIN_TRAIN_BARS", "1000"))

# ── Robustness scoring ────────────────────────────────────────────────────
ROBUSTNESS_NEIGHBOR_PENALTY: float = float(os.getenv("ROBUSTNESS_NEIGHBOR_PENALTY", "0.30"))
ROBUSTNESS_OOS_WEIGHT: float = float(os.getenv("ROBUSTNESS_OOS_WEIGHT", "0.40"))
ROBUSTNESS_STABILITY_WEIGHT: float = float(os.getenv("ROBUSTNESS_STABILITY_WEIGHT", "0.30"))
ROBUSTNESS_FULL_WEIGHT: float = float(os.getenv("ROBUSTNESS_FULL_WEIGHT", "0.30"))
