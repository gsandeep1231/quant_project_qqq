"""Market-hours-aware scheduling for daily runs."""

import logging
import time
from datetime import datetime, date

import schedule
import pandas as pd

from config.settings import DAILY_RUN_TIME, TIMEZONE

logger = logging.getLogger(__name__)

# US market holidays (major ones, update yearly)
US_HOLIDAYS = {
    # 2024
    date(2024, 1, 1), date(2024, 1, 15), date(2024, 2, 19),
    date(2024, 3, 29), date(2024, 5, 27), date(2024, 6, 19),
    date(2024, 7, 4), date(2024, 9, 2), date(2024, 11, 28),
    date(2024, 12, 25),
    # 2025
    date(2025, 1, 1), date(2025, 1, 20), date(2025, 2, 17),
    date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19),
    date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27),
    date(2025, 12, 25),
    # 2026
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16),
    date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19),
    date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26),
    date(2026, 12, 25),
}


def is_trading_day(d: date | None = None) -> bool:
    """Check if a given date is a US market trading day."""
    if d is None:
        d = datetime.now(tz=pd.Timestamp.now(tz=TIMEZONE).tzinfo).date()
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    if d in US_HOLIDAYS:
        return False
    return True


def schedule_daily_run(run_func, run_time: str = DAILY_RUN_TIME) -> None:
    """Schedule a function to run daily at the given ET time on trading days."""

    def guarded_run():
        if is_trading_day():
            logger.info(f"Trading day - executing scheduled run at {run_time} ET")
            run_func()
        else:
            logger.info("Not a trading day, skipping")

    schedule.every().day.at(run_time).do(guarded_run)
    logger.info(f"Scheduled daily run at {run_time} ET (skips weekends/holidays)")

    while True:
        schedule.run_pending()
        time.sleep(30)
