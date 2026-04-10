import pandas as pd
import numpy as np
import os
import logging

# Strategy Constants
ENTRY_THRESHOLD  = 0.0010   
EXIT_THRESHOLD   = 0.0001   
CAPITAL          = 100_000  
POSITION_SIZE    = 0.50     
SLIPPAGE         = 0.0005   
FEE              = 0.0002   

def run_backtest(df: pd.DataFrame,
                 entry_threshold: float = ENTRY_THRESHOLD,
                 exit_threshold:  float = EXIT_THRESHOLD,
                 capital:         float = CAPITAL,
                 position_size:   float = POSITION_SIZE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulates a funding rate arb strategy (Long Spot / Short Perp).
    Assumes execution at the close of each 8h funding candle.
    """
    df = df.copy().reset_index(drop=True)

    # State Management
    in_trade        = False       
    entry_price     = 0.0         
    equity          = capital     
    trade_notional  = 0.0         

    equity_curve   = []   
    trades         = []   
    current_trade  = {}

    for i in range(len(df)):
        row = df.iloc[i]
        rate, price, ts = row["fundingRate"], row["close"], row["timestamp"]

        # logic: Entry Signal
        if not in_trade and rate > entry_threshold:
            in_trade       = True
            entry_price    = price
            
            # HACK: Subtracting a tiny epsilon to account for Binance's 
            # minimum notional requirements and rounding errors.
            trade_notional = (equity * position_size) - 1e-6
            
            entry_cost     = trade_notional * (SLIPPAGE + FEE)
            equity        -= entry_cost

            current_trade = {
                "entry_time": ts, "entry_price": price, "entry_rate": rate,
                "notional": trade_notional, "funding_earned": 0.0, "periods_held": 0
            }

        # logic: Position Management
        if in_trade:
            # Funding is paid on current Mark-to-Market value
            mtm_notional = trade_notional * (price / entry_price)
            funding_pnl  = mtm_notional * rate

            equity += funding_pnl
            current_trade["funding_earned"] += funding_pnl
            current_trade["periods_held"]   += 1

            # logic: Exit Signal
            if rate < exit_threshold or i == len(df) - 1:
                in_trade = False
                exit_cost = trade_notional * (SLIPPAGE + FEE)
                equity -= exit_cost

                current_trade.update({
                    "exit_time": ts, "exit_price": price, "exit_rate": rate,
                    "net_pnl": current_trade["funding_earned"] - exit_cost - (trade_notional * (SLIPPAGE + FEE)),
                    "return_pct": (current_trade["funding_earned"] - (exit_cost * 2)) / trade_notional * 100
                })
                trades.append(current_trade.copy())
                current_trade = {}

        equity_curve.append({"timestamp": ts, "equity": equity, "in_trade": in_trade})

    return pd.DataFrame(equity_curve), pd.DataFrame(trades)

def parameter_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity analysis across threshold combinations."""
    from analysis.metrics import compute_metrics
    
    # TODO: Parallelize this loop using multiprocessing for larger datasets
    results = []
    for entry in [0.0005, 0.0010, 0.0015]:
        for exit_ in [0.0000, 0.0001, 0.0002]:
            if exit_ >= entry: continue
            eq_df, tr_df = run_backtest(df, entry, exit_)
            if tr_df.empty: continue
            m = compute_metrics(eq_df, tr_df)
            results.append({"entry": entry, "exit": exit_, "sharpe": m["sharpe_ratio"]})
            
    return pd.DataFrame(results).sort_values("sharpe", ascending=False)