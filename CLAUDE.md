# quant_project — Project Context

> Claude Code auto-loads this file when working in this directory.
> When asked to "update CLAUDE.md" or "save current state," refresh the
> sections below — keep it concise and skimmable.

**Last updated:** 2026-04-29 (scripts moved into `scripts/` folder)

## What this project is

A research/backtesting framework for **leveraged-ETF rotation strategies**
that trade between TQQQ (3× QQQ), SQQQ (-3× QQQ), and Cash, using **QQQ daily
OHLCV** as the signal source. Goal: beat TQQQ buy-and-hold on a risk-adjusted
basis — primarily by avoiding the deep drawdowns that vaporize leveraged ETFs
in bears (2000–2002, 2008, 2022).

## Headline state

- **Selected strategy:** `V5A_VIXSpike` (in `strategies/voltarget_v5.py`).
  Edges `V4C_EarlyReentry` by a hair — keep V4C as the simpler alternative.
- **Best parameters** (used in `scripts/run_rerun_2010_today.py` and
  `scripts/run_v5a_allocations.py`):
  ```python
  V5A_VIXSpike(
      ma_long=180,
      bear_vix_threshold=25,
      bear_slope_threshold=-0.04,
      vix_spike_ratio=1.20,
      max_sqqq=0.20,
  )
  ```
- **Latest re-run** (real data 2010-02-11 → 2026-04-29, $100k start):

  | Strategy | CAGR | Sharpe | MaxDD | Final $ |
  |---|---|---|---|---|
  | TQQQ B&H | 42.16% | 0.886 | 81.66% | $29.97M |
  | **V5A_VIXSpike** | **36.24%** | **0.938** | **46.68%** | $15.04M |
  | V4C_EarlyReentry | 36.22% | 0.938 | 47.17% | $14.99M |
  | CrashDodger (180) | 33.14% | 0.868 | 54.89% | $10.36M |
  | V5C_DualMA | 32.28% | 0.871 | 53.69% | $9.32M |
  | V5B_DDBrake | 31.91% | 0.916 | 44.41% | $8.91M |
  | QQQ B&H | 19.28% | 0.961 | 35.12% | $1.74M |

  V5A: ~89% in TQQQ, ~11% in cash, <1% in SQQQ over 16 years.
  TQQQ B&H still wins on raw CAGR; the V5/V4C strategies win on Sharpe,
  Calmar, drawdown, and crucially on the extended 2000-2026 period (where
  TQQQ B&H goes to ~zero in 2000–2002).

## Strategy lineage (5 generations)

1. **Gen 1 (`tqqq_sqqq_ensemble`, `momentum_variants`, `mean_reversion_variants`,
   `regime_variants`)** — early single-signal strategies. All underperform QQQ B&H.
2. **Gen 2 (`combo_strategies`, `aggressive_combos`)** — multi-indicator combos.
   `CrashDodger(ma_long=180)` is the simple winner here (~32% CAGR, single rule:
   100% TQQQ above MA180 else cash).
3. **Gen 3 (`voltarget_strategy`, `voltarget_v2`, `voltarget_v3`)** — vol/VIX-aware
   sizing. V3A_Hybrid was the best v3 (~32% CAGR, 51.8% MaxDD).
4. **Gen 4 (`voltarget_v4`)** — surgical bear lockout via VIX + MA slope.
   V4C_EarlyReentry adds early re-entry after bears. Inflection point.
5. **Gen 5 (`voltarget_v5`)** — V4C + extra protection layers. V5A_VIXSpike
   (current pick) adds VIX rate-of-change spike detection. V5B trades CAGR for
   lower drawdown. V5C uses dual MA. V5D combines all (overfit, underperforms).

## Data

- Cached in `data/cache/{TICKER}_daily.csv` for QQQ, TQQQ, SQQQ, ^VIX, HYG, TLT.
- `engine/data_loader.load_all_data()` does **incremental refresh on every call**
  via Polygon (if `POLYGON_API_KEY` set) → yfinance fallback.
- Real TQQQ/SQQQ data starts 2010-02-11. Pre-2010 backtests use **synthetic
  3×/-3× daily QQQ returns minus 0.95% annual expense drag** (see
  `scripts/run_v4c_extended.py::build_synthetic_leveraged`).

## File map

```
quant_project/
├── CLAUDE.md, README.md, .env.example, requirements.txt
├── scripts/                   # All runnable entry points (run_*.py)
│   ├── run_rerun_2010_today.py     # Headline 5-strategy comparison
│   ├── run_v5a_allocations.py      # V5A allocation timeline plot
│   ├── run_backtests.py            # Auto-discover and run every strategy
│   ├── run_parameter_sweep.py      # IS/OOS sweep with overfit guard
│   ├── run_walk_forward.py         # Walk-forward optimization
│   ├── run_voltarget_v{2,3,4,5}.py # Per-generation comparison runners
│   ├── run_v4c_extended.py         # Extended back to 2000 (synthetic)
│   ├── run_v4c_recent.py           # V4C on the last 1–2 years
│   ├── run_beat_tqqq.py            # Aggressive-combo search vs TQQQ B&H
│   ├── run_crashdodger_report.py   # Detailed CrashDodger reports
│   ├── run_voltarget_report.py     # V1 vol-targeting comparison
│   ├── run_daily.py, run_schedule.py  # Live/paper daily rebalance
│   └── run_web.py                  # Flask result viewer
├── config/
│   ├── settings.py            # Paths, capital, slippage, indicator defaults
│   ├── strategy_grid.yaml     # Sweep grids for run_parameter_sweep.py
│   ├── combo_grid.yaml        # Walk-forward grids
│   └── aggressive_grid.yaml   # Aggressive-combo sweep grids
├── engine/
│   ├── data_loader.py         # Polygon → yfinance, cache, align
│   ├── backtester.py          # run_backtest, run_benchmark
│   ├── indicators.py, signals.py, metrics.py
│   ├── portfolio.py, execution.py
│   └── walk_forward.py        # Train/val rolling windows
├── strategies/
│   ├── base.py                # BaseStrategy ABC
│   ├── aggressive_combos.py   # CrashDodger, AggressiveTrendRider, ...
│   ├── voltarget_v2/v3/v4/v5.py  # 5 generations of vol-target strategies
│   ├── combo_strategies.py, crossasset_strategies.py
│   └── mean_reversion / momentum / regime / tqqq_sqqq_ensemble
├── brokers/                   # Paper + Alpaca brokers
├── reports/                   # Plotter + report generators
├── web/                       # Flask UI (scripts/run_web.py)
└── output/
    ├── backtests/, metrics/, trades/   # Per-strategy results
    ├── plots/equity_curves/, monthly/, heatmaps/
    └── summaries/                       # Multi-strategy comparisons
```

Each `scripts/run_*.py` does `sys.path.insert(0, ".../parent.parent")` so it
imports the top-level `config/`, `engine/`, and `strategies/` packages. Run
from the project root: `python scripts/run_<name>.py`.

## Recently added / changed (current session)

- **All `run_*.py` moved into `scripts/`.** Each had its `sys.path.insert`
  bumped from `.parent` to `.parent.parent` so imports still resolve. Invoke
  via `python scripts/run_<name>.py` from the project root.
- `scripts/run_rerun_2010_today.py` — re-runs the 5 best strategies + benchmarks
  with pre-tuned best params and produces `rerun_2010_today.{csv,png}`.
- `scripts/run_v5a_allocations.py` — plots V5A's TQQQ/SQQQ/Cash allocation
  timeline alongside its equity curve. Outputs
  `v5a_allocations_2010_today.{csv,png}`.

## Caveats

- **No strategy beats TQQQ B&H on raw CAGR for the 2010–2026 period.** They win
  on risk-adjusted metrics and on extended-history (2000–2026) where leveraged
  B&H suffers ruinous drawdown.
- **Pre-2010 data is synthetic.** Anything from `run_v4c_extended.py` or
  `run_voltarget_v5.py` Part 2 should be treated as illustrative, not tradable.
- **Data refresh is automatic** — every `load_all_data()` call appends new bars.
  Cache files in `data/cache/` are the source of truth.
- **Web UI requires backtests to be run first.** `run_backtests.py` populates
  `output/` which the Flask app reads.

## How to update this file

When the user says "update CLAUDE.md" or "save current state":
1. Bump the **Last updated** date.
2. Refresh **Headline state** with the latest re-run table if a new backtest
   was completed.
3. Add new scripts/files to **Recently added scripts** (drop entries older
   than ~2 sessions to keep this short).
4. Note any new caveats or parameter changes discovered.
5. Keep it under ~150 lines — this is a snapshot, not a changelog.
