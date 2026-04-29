#!/usr/bin/env python3
"""Run one strategy once with latest data. Print allocations and execute orders."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_STRATEGY, TRADING_MODE, INITIAL_CAPITAL
from engine.data_loader import load_all_data, align_data
from strategies import get_registry
from brokers.paper import PaperBroker
from engine.execution import generate_orders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run daily strategy signal")
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY, help="Strategy name")
    args = parser.parse_args()

    logger.info(f"=== Daily Run: {args.strategy} (mode={TRADING_MODE}) ===")

    # Load data
    raw_data = load_all_data()
    data = align_data(raw_data)

    # Get strategy from registry
    registry = get_registry()
    if args.strategy not in registry:
        logger.error(f"Strategy '{args.strategy}' not found. Available: {registry.list_names()}")
        sys.exit(1)

    strategy = registry.get(args.strategy)()

    # Compute indicators on QQQ
    qqq = data["QQQ"]
    indicator_data = strategy.precompute(qqq)

    # Get latest allocation
    idx = len(indicator_data) - 1
    equity = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL

    alloc = strategy.generate_allocations(indicator_data, idx, equity, peak_equity)
    if alloc is None:
        logger.error("Not enough data to generate signal")
        sys.exit(1)

    tqqq_alloc, sqqq_alloc, cash_alloc = alloc

    latest = indicator_data.iloc[idx]
    print("\n" + "=" * 60)
    print(f"DAILY SIGNAL - {args.strategy}")
    print(f"Date: {latest['Date']}")
    print("=" * 60)
    print(f"  QQQ Close:  ${latest['Close']:.2f}")
    if "MA_short" in indicator_data.columns and pd.notna(latest.get("MA_short")):
        print(f"  MA20:       ${latest['MA_short']:.2f}")
    if "MA_mid" in indicator_data.columns and pd.notna(latest.get("MA_mid")):
        print(f"  MA50:       ${latest['MA_mid']:.2f}")
    if "MA_long" in indicator_data.columns and pd.notna(latest.get("MA_long")):
        print(f"  MA200:      ${latest['MA_long']:.2f}")
    if "RSI" in indicator_data.columns and pd.notna(latest.get("RSI")):
        print(f"  RSI2:       {latest['RSI']:.1f}")
    if "Vol" in indicator_data.columns and pd.notna(latest.get("Vol")):
        print(f"  Vol20:      {latest['Vol']:.3f}")
    if "ADX" in indicator_data.columns and pd.notna(latest.get("ADX")):
        print(f"  ADX14:      {latest['ADX']:.1f}")
    print("-" * 60)
    print(f"  TARGET ALLOCATIONS:")
    print(f"    TQQQ:  {tqqq_alloc:>6.1%}")
    print(f"    SQQQ:  {sqqq_alloc:>6.1%}")
    print(f"    Cash:  {cash_alloc:>6.1%}")
    print("=" * 60)

    # Execute via broker
    if TRADING_MODE == "live":
        logger.warning("LIVE MODE - importing Alpaca broker")
        from brokers.alpaca_live import AlpacaBroker
        broker = AlpacaBroker()
    else:
        broker = PaperBroker()

    tqqq_price = float(data["TQQQ"].iloc[-1]["Close"])
    sqqq_price = float(data["SQQQ"].iloc[-1]["Close"])
    portfolio_value = broker.get_portfolio_value()

    orders = generate_orders(
        current_positions=broker.get_positions(),
        target_allocations={"TQQQ": tqqq_alloc, "SQQQ": sqqq_alloc},
        equity=portfolio_value,
        prices={"TQQQ": tqqq_price, "SQQQ": sqqq_price},
    )

    if orders:
        print(f"\n  ORDERS:")
        for order in orders:
            print(f"    {order.side.upper()} {order.qty:.2f} {order.ticker}")
            broker.submit_order(order.ticker, order.side, order.qty)
    else:
        print("\n  No rebalance needed")

    print(f"\n  Portfolio Value: ${broker.get_portfolio_value():,.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
