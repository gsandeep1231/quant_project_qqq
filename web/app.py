"""Flask app for the strategy visualizer UI."""

import logging
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, render_template

from config.settings import BACKTEST_DIR, METRICS_DIR

logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))


def _find_equity_csvs() -> dict[str, Path]:
    """Find all equity CSVs in the backtest output directory."""
    result = {}
    for f in BACKTEST_DIR.glob("*_equity.csv"):
        name = f.stem.replace("_equity", "")
        result[name] = f
    return result


def _find_metrics_csvs() -> dict[str, Path]:
    """Find all metrics CSVs."""
    result = {}
    for f in METRICS_DIR.glob("*_metrics.csv"):
        name = f.stem.replace("_metrics", "")
        result[name] = f
    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/strategies")
def api_strategies():
    """Return list of available strategies (those with backtest results)."""
    csvs = _find_equity_csvs()
    benchmarks = []
    strategies = []
    for name in sorted(csvs.keys()):
        if name.startswith("BH_"):
            benchmarks.append(name)
        else:
            strategies.append(name)
    return jsonify({"strategies": strategies, "benchmarks": benchmarks})


@app.route("/api/equity")
def api_equity():
    """Return equity curve data for a strategy + benchmarks."""
    strategy_name = request.args.get("strategy", "")
    csvs = _find_equity_csvs()

    result = {"strategy": None, "benchmarks": []}

    if strategy_name in csvs:
        df = pd.read_csv(csvs[strategy_name])
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        start_val = df["equity"].iloc[0]
        result["strategy"] = {
            "name": strategy_name,
            "dates": df["date"].tolist(),
            "equity": df["equity"].tolist(),
            "normalized": (df["equity"] / start_val).tolist(),
        }

    for name, path in csvs.items():
        if name.startswith("BH_"):
            df = pd.read_csv(path)
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            start_val = df["equity"].iloc[0]
            result["benchmarks"].append({
                "name": name,
                "dates": df["date"].tolist(),
                "equity": df["equity"].tolist(),
                "normalized": (df["equity"] / start_val).tolist(),
            })

    return jsonify(result)


@app.route("/api/metrics")
def api_metrics():
    """Return metrics for a strategy."""
    strategy_name = request.args.get("strategy", "")
    csvs = _find_metrics_csvs()

    if strategy_name in csvs:
        df = pd.read_csv(csvs[strategy_name])
        metrics = df.iloc[0].to_dict()
        return jsonify({"metrics": metrics})

    return jsonify({"metrics": {}})
