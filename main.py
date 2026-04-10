import argparse
import os
import sys
import logging
import pandas as pd

# Path setup for local module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.fetch_data import build_dataset
from strategy.backtest import run_backtest, parameter_sweep
from analysis.metrics import compute_metrics, print_report
from analysis.plots import generate_all_plots

# Default Strategy Configuration
DEFAULT_CONFIG = {
    "symbol":           "BTCUSDT",
    "start_date":       "2021-01-01",
    "end_date":         "2024-01-01",
    "entry_threshold":  0.0010,
    "exit_threshold":   0.0001,
    "capital":          100_000,
    "position_size":    0.50,
}

# Setup professional logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

def main(args):
    config = DEFAULT_CONFIG.copy()
    if args.symbol:
        config["symbol"] = args.symbol

    data_path = f"data/{config['symbol']}_dataset.csv"

    # --- Data Layer ---
    if args.no_fetch and os.path.exists(data_path):
        logging.info(f"Using local cache: {data_path}")
        df = pd.read_csv(data_path, parse_dates=["timestamp"])
    else:
        logging.info(f"Initializing data fetch for {config['symbol']}...")
        df = build_dataset(
            symbol=config["symbol"],
            start_date=config["start_date"],
            end_date=config["end_date"],
        )

    # Sanity check for empty datasets
    if df.empty:
        logging.error("Dataset is empty. Verify API connectivity or symbol name.")
        return

    # --- Execution Layer ---
    logging.info(f"Executing backtest | Entry: {config['entry_threshold']*100:.2f}% | Exit: {config['exit_threshold']*100:.2f}%")
    equity_df, trades_df = run_backtest(
        df,
        entry_threshold = config["entry_threshold"],
        exit_threshold  = config["exit_threshold"],
        capital         = config["capital"],
        position_size   = config["position_size"],
    )

    # --- Analysis Layer ---
    metrics = compute_metrics(equity_df, trades_df)
    print_report(metrics)

    # Persistence
    os.makedirs("results", exist_ok=True)
    pd.DataFrame([metrics]).to_csv("results/metrics.csv", index=False)
    equity_df.to_csv("results/equity_curve.csv", index=False)
    
    if not trades_df.empty:
        trades_df.to_csv("results/trades.csv", index=False)
        logging.info(f"Trade log saved | Total trades: {len(trades_df)}")

    # --- Optional Sensitivity Analysis ---
    sweep_df = None
    if args.sweep:
        logging.info("Running parameter robustness sweep...")
        sweep_df = parameter_sweep(df)
        sweep_df.to_csv("results/parameter_sweep.csv", index=False)

    # --- Visualization Layer ---
    generate_all_plots(
        equity_df,
        trades_df,
        sweep_df        = sweep_df,
        initial_capital = config["capital"],
        entry_threshold = config["entry_threshold"],
        exit_threshold  = config["exit_threshold"],
    )

    logging.info("Pipeline execution complete. Artifacts stored in /results.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Funding Rate Arb Pipeline")
    parser.add_argument("--no-fetch", action="store_true", help="Skip API calls, use local CSV")
    parser.add_argument("--symbol",   type=str, help="Ticker (e.g., ETHUSDT)")
    parser.add_argument("--sweep",    action="store_true", help="Run threshold sensitivity sweep")
    
    main(parser.parse_args())