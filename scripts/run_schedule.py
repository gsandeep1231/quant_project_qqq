#!/usr/bin/env python3
"""Schedule daily run before market close."""

import logging
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DAILY_RUN_TIME, DEFAULT_STRATEGY
from engine.scheduler import schedule_daily_run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def daily_task():
    """Execute run_daily.py as a subprocess."""
    script = str(Path(__file__).parent / "run_daily.py")
    logger.info(f"Launching daily run: {script}")
    result = subprocess.run(
        [sys.executable, script, "--strategy", DEFAULT_STRATEGY],
        capture_output=True, text=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        logger.error(f"Daily run exited with code {result.returncode}")


def main():
    logger.info(f"Starting scheduler. Daily run at {DAILY_RUN_TIME} ET")
    logger.info("Press Ctrl+C to stop")
    try:
        schedule_daily_run(daily_task, DAILY_RUN_TIME)
    except KeyboardInterrupt:
        logger.info("Scheduler stopped")


if __name__ == "__main__":
    main()
