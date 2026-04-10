import pandas as pd
import numpy as np
import logging

# Annualisation constant: 3 periods/day * 365 days                        
PERIODS_PER_YEAR = 1095 

def compute_metrics(equity_df: pd.DataFrame, trades_df: pd.DataFrame) -> dict:
    """Calculates standard quant risk and performance metrics."""
    eq = equity_df["equity"].values
    initial_equity = eq[0]
    final_equity   = eq[-1]

    # Period-over-period log returns
    period_returns = np.diff(eq) / eq[:-1]
    total_return = (final_equity - initial_equity) / initial_equity
    
    years = len(eq) / PERIODS_PER_YEAR
    annualised_return = (1 + total_return) ** (1 / years) - 1

    # Risk-adjusted returns (Assumes Risk-Free Rate = 0)
    std_dev = np.std(period_returns, ddof=1)
    sharpe_ratio = (np.mean(period_returns) / std_dev) * np.sqrt(PERIODS_PER_YEAR) if std_dev > 0 else 0.0

    # Sortino penalizes only downside volatility
    downside = period_returns[period_returns < 0]
    
    # HACK: Add tiny epsilon to denominator to prevent ZeroDivisionError on perfect equity curves
    downside_std = np.std(downside, ddof=1) if len(downside) > 1 else 1e-9
    sortino_ratio = (np.mean(period_returns) / downside_std) * np.sqrt(PERIODS_PER_YEAR)

    # Drawdown (High-water mark)
    running_max = np.maximum.accumulate(eq)
    drawdowns = (eq - running_max) / running_max
    max_drawdown = drawdowns.min()
    
    # Vectorized Max Drawdown Duration (Replaces the slow for-loop)
    is_dd = drawdowns < 0
    # Create groups for consecutive True values
    groups = (is_dd != np.roll(is_dd, 1)).cumsum()
    # Count the size of each drawdown group using bincount
    dd_durations = np.bincount(groups[is_dd])
    max_dd_duration = dd_durations.max() if len(dd_durations) > 0 else 0

    calmar_ratio = annualised_return / abs(max_drawdown) if max_drawdown != 0 else 0
    annualised_vol = std_dev * np.sqrt(PERIODS_PER_YEAR)

    # Trade-level stats
    n_trades = len(trades_df)
    if n_trades > 0:
        win_rate = (trades_df["net_pnl"] > 0).mean()
        avg_pnl = trades_df["net_pnl"].mean()
        
        if "entry_time" in trades_df.columns and "exit_time" in trades_df.columns:
            hold_hours = ((pd.to_datetime(trades_df["exit_time"]) - pd.to_datetime(trades_df["entry_time"])).dt.total_seconds() / 3600).mean()
        else:
            hold_hours = trades_df["periods_held"].mean() * 8
    else:
        win_rate = avg_pnl = hold_hours = 0

    return {
        "initial_capital": initial_equity,
        "final_capital": final_equity,
        "total_return_pct": round(total_return * 100, 2),
        "annualised_return_pct": round(annualised_return * 100, 2),
        "sharpe_ratio": round(sharpe_ratio, 3),
        "sortino_ratio": round(sortino_ratio, 3),
        "calmar_ratio": round(calmar_ratio, 3),
        "max_drawdown_pct": round(abs(max_drawdown) * 100, 2),
        "max_drawdown_duration": int(max_dd_duration),
        "annualised_vol_pct": round(annualised_vol * 100, 2),
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate * 100, 1),
        "avg_hold_hours": round(hold_hours, 1)
    }

def print_report(metrics: dict) -> None:
    """Console dump of the metrics dict."""
    logging.info("--- PERFORMANCE SUMMARY ---")
    logging.info(f"Return: {metrics['total_return_pct']}% (Ann: {metrics['annualised_return_pct']}%)")
    logging.info(f"Sharpe: {metrics['sharpe_ratio']} | Sortino: {metrics['sortino_ratio']} | Calmar: {metrics['calmar_ratio']}")
    logging.info(f"Max DD: -{metrics['max_drawdown_pct']}% (Duration: {metrics['max_drawdown_duration']} periods)")
    logging.info(f"Trades: {metrics['n_trades']} (Win: {metrics['win_rate_pct']}%)")