"""Cross-asset strategies using VIX, HYG, TLT + new indicators.

These strategies stay 100% TQQQ in bull markets and use cross-asset signals
(VIX fear gauge, HYG credit stress, TLT treasury flight) plus MACD/ROC
to detect crashes earlier and exit before the worst drawdowns.
"""

import pandas as pd
import numpy as np

from strategies.base import BaseStrategy
from engine.indicators import (
    compute_extended_indicators, sma, relative_strength,
)


class VIXCrashDodger(BaseStrategy):
    """100% TQQQ unless VIX spikes or MA200 breaks.

    VIX is a leading indicator -- it often spikes before price breaks MA200.
    Using VIX lets us exit 1-5 days earlier than pure price signals.

    Logic:
      - Close > MA200 AND VIX < threshold -> 100% TQQQ
      - Close > MA200 AND VIX > threshold -> reduce to 50% TQQQ (storm warning)
      - Close < MA200 -> cash or SQQQ depending on VIX level
    """
    name = "VIXCrashDodger"
    description = "100% TQQQ in bull, VIX-gated crash protection"

    ma_long: int = 200
    vix_caution: float = 25.0
    vix_panic: float = 35.0
    bull_vix_reduce: float = 0.50
    bear_sqqq: float = 0.30
    bear_panic_sqqq: float = 0.60

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            vix = data["^VIX"]
            out["VIX"] = vix["Close"].values[:len(out)]
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vix = float(row.get("VIX", 15.0))

        bull = close > ma_l

        if bull:
            if vix > self.vix_caution:
                return self.bull_vix_reduce, 0.0, 1.0 - self.bull_vix_reduce
            return 1.0, 0.0, 0.0
        else:
            if vix > self.vix_panic:
                return 0.0, self.bear_panic_sqqq, 1.0 - self.bear_panic_sqqq
            return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq


class MACDTrendFollower(BaseStrategy):
    """100% TQQQ with MACD-based early exit.

    MACD histogram turning negative while below MA200 = confirmed bear.
    MACD histogram turning positive above MA200 = confirmed re-entry.

    This avoids whipsaws better than MA crossover alone because MACD
    requires momentum confirmation, not just a price cross.
    """
    name = "MACDTrendFollower"
    description = "100% TQQQ in bull, MACD confirms bear exits"

    ma_long: int = 200
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bear_sqqq: float = 0.30

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(
            qqq, ma_long=self.ma_long,
            macd_fast=self.macd_fast, macd_slow=self.macd_slow,
            macd_signal=self.macd_signal,
        )

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "MACD_hist"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hist = float(row["MACD_hist"])

        bull = close > ma_l

        if bull:
            if hist < 0:
                # Bull but momentum fading -- stay in but cautious
                return 0.80, 0.0, 0.20
            return 1.0, 0.0, 0.0
        else:
            if hist < 0:
                # Bear + negative momentum = confirmed
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            # Bear but momentum recovering -- stay cash, don't short
            return 0.0, 0.0, 1.0


class CreditStressDodger(BaseStrategy):
    """100% TQQQ unless credit markets signal stress.

    HYG (high yield bonds) dropping relative to SPY/QQQ = credit stress.
    TLT (long treasuries) rising relative to QQQ = flight to safety.
    Both are leading indicators that precede equity crashes by days/weeks.
    """
    name = "CreditStressDodger"
    description = "100% TQQQ, exits on HYG weakness or TLT strength"

    ma_long: int = 200
    rs_period: int = 20
    hyg_threshold: float = -0.02
    tlt_threshold: float = 0.02
    bear_sqqq: float = 0.30

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        qqq_close = out["Close"]

        if "HYG" in data:
            hyg_close = pd.Series(data["HYG"]["Close"].values[:len(out)], index=out.index)
            hyg_ratio = hyg_close / qqq_close.replace(0, np.nan)
            hyg_ma = sma(hyg_ratio, self.rs_period)
            out["HYG_RS_chg"] = (hyg_ratio / hyg_ma - 1.0)

        if "TLT" in data:
            tlt_close = pd.Series(data["TLT"]["Close"].values[:len(out)], index=out.index)
            tlt_ratio = tlt_close / qqq_close.replace(0, np.nan)
            tlt_ma = sma(tlt_ratio, self.rs_period)
            out["TLT_RS_chg"] = (tlt_ratio / tlt_ma - 1.0)

        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hyg_stress = float(row.get("HYG_RS_chg", 0.0))
        tlt_flight = float(row.get("TLT_RS_chg", 0.0))

        bull = close > ma_l
        credit_stress = hyg_stress < self.hyg_threshold
        safety_flight = tlt_flight > self.tlt_threshold

        if bull:
            if credit_stress and safety_flight:
                # Both signals: reduce hard
                return 0.30, 0.0, 0.70
            if credit_stress or safety_flight:
                # One signal: mild reduction
                return 0.70, 0.0, 0.30
            return 1.0, 0.0, 0.0
        else:
            if credit_stress or safety_flight:
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            return 0.0, 0.0, 1.0


class MultiSignalCrashDodger(BaseStrategy):
    """The kitchen sink: VIX + MACD + MA200 + ROC + credit stress.

    Scoring system:
      - Each bear signal adds to a "danger score" (0-5)
      - 0 signals: 100% TQQQ
      - 1 signal: 80% TQQQ
      - 2 signals: 50% TQQQ
      - 3+ signals: cash or SQQQ

    Bear signals:
      1. Close < MA200
      2. MACD histogram < 0
      3. VIX > 25
      4. ROC < -5% (momentum crash)
      5. MA slope negative (structural downtrend)
    """
    name = "MultiSignalCrashDodger"
    description = "100% TQQQ, multi-signal scoring for bear exits"

    ma_long: int = 200
    vix_threshold: float = 25.0
    roc_threshold: float = -5.0
    bear_sqqq: float = 0.40

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "MACD_hist", "ROC", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hist = float(row["MACD_hist"])
        vix = float(row.get("VIX", 15.0))
        roc = float(row["ROC"])
        ma_slp = float(row["MA_slope"])

        # Count bear signals
        danger = 0
        if close < ma_l:
            danger += 1
        if hist < 0:
            danger += 1
        if vix > self.vix_threshold:
            danger += 1
        if roc < self.roc_threshold:
            danger += 1
        if ma_slp < 0:
            danger += 1

        if danger == 0:
            return 1.0, 0.0, 0.0
        elif danger == 1:
            return 0.80, 0.0, 0.20
        elif danger == 2:
            return 0.50, 0.0, 0.50
        elif danger == 3:
            return 0.0, 0.0, 1.0
        else:
            # 4-5 signals: confirmed crash
            return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq


class AdaptiveVIXStrategy(BaseStrategy):
    """Dynamically scale TQQQ exposure inversely to VIX.

    VIX 10-15: 100% TQQQ (complacent market)
    VIX 15-20: 90% TQQQ
    VIX 20-25: 70% TQQQ
    VIX 25-30: 40% TQQQ
    VIX 30+:   Cash or SQQQ depending on MA200

    Plus MA200 filter: below MA200 always reduces exposure further.
    """
    name = "AdaptiveVIXStrategy"
    description = "TQQQ exposure scales inversely with VIX"

    ma_long: int = 200
    vix_low: float = 15.0
    vix_high: float = 35.0
    bear_sqqq: float = 0.30

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        if pd.isna(row.get("MA_long", np.nan)):
            return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        vix = float(row.get("VIX", 15.0))
        bull = close > ma_l

        # VIX-based exposure: linear scale from 100% to 0%
        if vix <= self.vix_low:
            vix_exp = 1.0
        elif vix >= self.vix_high:
            vix_exp = 0.0
        else:
            vix_exp = 1.0 - (vix - self.vix_low) / (self.vix_high - self.vix_low)

        if bull:
            tqqq = vix_exp
            return tqqq, 0.0, 1.0 - tqqq
        else:
            if vix > self.vix_high:
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            return 0.0, 0.0, 1.0


class ROCMomentumDodger(BaseStrategy):
    """100% TQQQ with momentum crash protection via ROC.

    ROC measures how fast price is falling. A sharp negative ROC
    (e.g., -8% over 20 days) precedes sustained bear moves.

    Logic:
      - Close > MA200 AND ROC > 0 -> 100% TQQQ
      - Close > MA200 AND ROC < -5% -> reduce to 60% (fast selloff in bull)
      - Close < MA200 AND ROC < -8% -> SQQQ (crash in progress)
      - Close < MA200 AND ROC > -3% -> cash (bear but stabilizing)
    """
    name = "ROCMomentumDodger"
    description = "100% TQQQ, ROC detects momentum crashes"

    ma_long: int = 200
    roc_period: int = 20
    roc_mild: float = -5.0
    roc_crash: float = -8.0
    bear_sqqq: float = 0.40
    bull_reduce: float = 0.60

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(
            qqq, ma_long=self.ma_long, roc_period=self.roc_period,
        )

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "ROC"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        roc = float(row["ROC"])

        bull = close > ma_l

        if bull:
            if roc < self.roc_mild:
                return self.bull_reduce, 0.0, 1.0 - self.bull_reduce
            return 1.0, 0.0, 0.0
        else:
            if roc < self.roc_crash:
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            return 0.0, 0.0, 1.0


class UltimateCrashDodger(BaseStrategy):
    """Combines ALL signals: MA200, VIX, MACD, ROC, HYG, MA slope.

    Two-phase system:
    1. Regime detection: bull (above MA200) vs bear (below MA200)
    2. Within regime, use confirming signals to fine-tune exposure

    Bull regime adjustments:
      - VIX > 25 OR MACD hist < 0 -> reduce 20%
      - Both -> reduce 50%
      - ROC crash (<-5%) in bull -> reduce to 40%

    Bear regime adjustments:
      - MACD hist < 0 + VIX > 30 -> heavy SQQQ
      - MA slope negative -> confirmed structural bear
      - HYG weakness -> credit leading indicator
    """
    name = "UltimateCrashDodger"
    description = "All signals combined: MA200 + VIX + MACD + ROC + HYG + slope"

    ma_long: int = 200
    vix_caution: float = 25.0
    vix_panic: float = 30.0
    roc_crash: float = -5.0
    bear_sqqq: float = 0.30
    bear_heavy_sqqq: float = 0.50

    def precompute(self, qqq: pd.DataFrame) -> pd.DataFrame:
        return compute_extended_indicators(qqq, ma_long=self.ma_long)

    def precompute_multi(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        out = self.precompute(data["QQQ"])
        if "^VIX" in data:
            out["VIX"] = data["^VIX"]["Close"].values[:len(out)]
        if "HYG" in data:
            qqq_close = out["Close"]
            hyg_close = pd.Series(data["HYG"]["Close"].values[:len(out)], index=out.index)
            hyg_ratio = hyg_close / qqq_close.replace(0, np.nan)
            hyg_ma = sma(hyg_ratio, 20)
            out["HYG_RS_chg"] = (hyg_ratio / hyg_ma - 1.0)
        return out

    def generate_allocations(self, data: pd.DataFrame, idx: int,
                             equity: float, peak_equity: float
                             ) -> tuple[float, float, float] | None:
        row = data.iloc[idx]
        for col in ["MA_long", "MACD_hist", "ROC", "MA_slope"]:
            if pd.isna(row.get(col, np.nan)):
                return None

        close = float(row["Close"])
        ma_l = float(row["MA_long"])
        hist = float(row["MACD_hist"])
        vix = float(row.get("VIX", 15.0))
        roc = float(row["ROC"])
        ma_slp = float(row["MA_slope"])
        hyg_chg = float(row.get("HYG_RS_chg", 0.0))

        bull = close > ma_l

        if bull:
            # Start at 100%, reduce for warning signs
            tqqq = 1.0
            warnings = 0
            if vix > self.vix_caution:
                warnings += 1
            if hist < 0:
                warnings += 1
            if roc < self.roc_crash:
                warnings += 2  # Momentum crash is extra dangerous

            if warnings >= 3:
                tqqq = 0.30
            elif warnings == 2:
                tqqq = 0.50
            elif warnings == 1:
                tqqq = 0.80
            return tqqq, 0.0, 1.0 - tqqq
        else:
            # Bear regime: how bad is it?
            severity = 0
            if hist < 0:
                severity += 1
            if vix > self.vix_panic:
                severity += 1
            if ma_slp < 0:
                severity += 1
            if hyg_chg < -0.02:
                severity += 1

            if severity >= 3:
                return 0.0, self.bear_heavy_sqqq, 1.0 - self.bear_heavy_sqqq
            elif severity >= 1:
                return 0.0, self.bear_sqqq, 1.0 - self.bear_sqqq
            return 0.0, 0.0, 1.0
