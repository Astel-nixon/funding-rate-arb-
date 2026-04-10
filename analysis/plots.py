import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import logging

# Simple professional style settings
plt.rcParams.update({
    'axes.grid': True, 
    'grid.alpha': 0.3, 
    'figure.facecolor': 'white',
    'axes.facecolor': '#f9f9f9'
})

def plot_equity_curve(equity_df: pd.DataFrame, initial_capital: float = 100_000, save_path: str = "results/plots/equity_curve.png") -> None:
    """Plots strategy equity vs BTC benchmark and drawdown."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    # Strategy vs Benchmark Comparison
    btc_bench = initial_capital * (equity_df["price"] / equity_df["price"].iloc[0])
    
    ax1.plot(equity_df["timestamp"], equity_df["equity"], label="Strategy (Funding Arb)", color='navy', lw=1.5)
    ax1.plot(equity_df["timestamp"], btc_bench, label="BTC Buy & Hold", color='gray', ls='--', alpha=0.5)
    
    ax1.set_title("Strategy Equity vs BTC Benchmark")
    ax1.set_ylabel("Notional Value (USDT)")
    ax1.legend(loc='upper left')

    # Drawdown Panel
    eq = equity_df["equity"].values
    high_water = np.maximum.accumulate(eq)
    dd_pct = (eq - high_water) / high_water * 100

    ax2.fill_between(equity_df["timestamp"], dd_pct, 0, color='darkred', alpha=0.4)
    ax2.set_ylabel("Drawdown %")
    ax2.set_ylim(None, 0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_funding_analysis(equity_df: pd.DataFrame, entry_threshold: float, exit_threshold: float, save_path: str = "results/plots/funding_analysis.png") -> None:
    """Analyzes funding rate behavior and strategy triggers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    rates_pct = equity_df["fundingRate"] * 100

    # Time series of rates
    ax1.plot(equity_df["timestamp"], rates_pct, color='darkorange', lw=0.6)
    ax1.axhline(entry_threshold * 100, color='green', ls='--', alpha=0.8, label=f'Entry ({entry_threshold*100:.2f}%)')
    ax1.axhline(exit_threshold * 100, color='red', ls=':', alpha=0.8, label=f'Exit ({exit_threshold*100:.2f}%)')
    ax1.set_title("Funding Rate Time Series")
    ax1.set_ylabel("Rate (%)")
    ax1.legend()

    # Distribution histogram
    # HACK: Log scale on Y-axis to see the rare 'spike' events more clearly
    ax2.hist(rates_pct, bins=60, color='steelblue', edgecolor='white', alpha=0.8)
    ax2.set_yscale('log')
    ax2.set_title("Funding Distribution (Log Scale)")
    ax2.set_xlabel("Rate (%)")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_parameter_sweep(sweep_df: pd.DataFrame, save_path: str = "results/plots/parameter_sweep.png") -> None:
    """Heatmap showing Sharpe Ratio sensitivity to thresholds."""
    if sweep_df is None or sweep_df.empty:
        return

    # Pivot results for heatmap
    pivot = sweep_df.pivot_table(index="entry_threshold", columns="exit_threshold", values="sharpe")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto')
    plt.colorbar(im, label='Sharpe Ratio')

    # TODO: Add annotations for individual cell values if matrix is small
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_xticklabels([f"{v:.4f}" for v in pivot.columns])
    ax.set_yticklabels([f"{v:.4f}" for v in pivot.index])
    
    ax.set_xlabel("Exit Threshold")
    ax.set_ylabel("Entry Threshold")
    ax.set_title("Parameter Robustness Heatmap")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()