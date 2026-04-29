"""Optional Alpaca live broker integration."""

import logging

from brokers.base import BaseBroker, Fill
from config.settings import ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL

logger = logging.getLogger(__name__)


class AlpacaBroker(BaseBroker):
    """Live broker using Alpaca API. Requires alpaca-trade-api package."""

    def __init__(self):
        if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
            raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")
        try:
            import alpaca_trade_api as tradeapi
        except ImportError:
            raise ImportError("Install alpaca-trade-api: pip install alpaca-trade-api")
        self.api = tradeapi.REST(ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL)
        logger.info(f"Alpaca broker initialized (base_url={ALPACA_BASE_URL})")

    def get_positions(self) -> dict[str, float]:
        positions = self.api.list_positions()
        return {p.symbol: float(p.qty) for p in positions}

    def get_cash(self) -> float:
        account = self.api.get_account()
        return float(account.cash)

    def get_portfolio_value(self) -> float:
        account = self.api.get_account()
        return float(account.portfolio_value)

    def get_last_price(self, ticker: str) -> float:
        trade = self.api.get_latest_trade(ticker)
        return float(trade.price)

    def submit_order(self, ticker: str, side: str, qty: float) -> Fill:
        qty = round(qty, 2)
        if qty <= 0:
            raise ValueError(f"Invalid order qty: {qty}")

        order = self.api.submit_order(
            symbol=ticker,
            qty=qty,
            side=side,
            type="market",
            time_in_force="day",
        )
        logger.info(f"Alpaca order submitted: {side} {qty} {ticker} (id={order.id})")

        import time
        for _ in range(30):
            order = self.api.get_order(order.id)
            if order.status == "filled":
                return Fill(
                    ticker=ticker, side=side, qty=float(order.filled_qty),
                    fill_price=float(order.filled_avg_price), commission=0.0,
                )
            time.sleep(1)

        logger.warning(f"Order {order.id} not filled after 30s, status={order.status}")
        return Fill(ticker=ticker, side=side, qty=0, fill_price=0, commission=0)
