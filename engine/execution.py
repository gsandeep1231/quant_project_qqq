"""Order generation and execution logic."""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Order:
    ticker: str
    side: str  # "buy" or "sell"
    qty: float
    order_type: str = "market"


def generate_orders(current_positions: dict[str, float],
                    target_allocations: dict[str, float],
                    equity: float,
                    prices: dict[str, float]) -> list[Order]:
    """Generate orders to move from current positions to target allocations."""
    orders = []
    for ticker in ["TQQQ", "SQQQ"]:
        target_value = equity * target_allocations.get(ticker, 0.0)
        current_value = current_positions.get(ticker, 0.0) * prices.get(ticker, 0.0)
        delta = target_value - current_value
        if abs(delta) < 1.0:
            continue
        price = prices[ticker]
        qty = abs(delta / price)
        side = "buy" if delta > 0 else "sell"
        orders.append(Order(ticker=ticker, side=side, qty=qty))
        logger.info(f"Order: {side} {qty:.2f} shares of {ticker} @ ~${price:.2f}")
    return orders
