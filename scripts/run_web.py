#!/usr/bin/env python3
"""Launch the browser-based strategy visualizer."""

import logging
import sys
import webbrowser
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from web.app import app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def open_browser():
    webbrowser.open("http://localhost:5000")


def main():
    port = 5000
    logger.info(f"Starting web UI at http://localhost:{port}")
    logger.info("Run backtests first (python run_backtests.py) to populate data")
    threading.Timer(1.5, open_browser).start()
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
