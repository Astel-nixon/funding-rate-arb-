# Crypto Funding Rate Arbitrage — BTCUSDT

A market-neutral strategy that harvests funding rate payments by longing spot and shorting perpetual futures on Binance.

## System Architecture

The pipeline is modularized into four core layers:
1. **Data Ingestion (`fetch_data.py`)**: Asynchronous retrieval of 8h funding rates and spot OHLCV via Binance REST API.
2. **Backtester (`backtest.py`)**: A state-machine simulation accounting for mark-to-market funding and transaction costs.
3. **Analytics (`metrics.py`)**: Vectorized performance evaluation (Sharpe, Sortino, Max Drawdown).
4. **Visualization (`plots.py`)**: Diagnostic charting including parameter sensitivity heatmaps.

## Strategy Logic

The model utilizes a threshold-based entry/exit signal:
- **Entry**: `fundingRate > 0.10%` per 8h period.
- **Exit**: `fundingRate < 0.01%` per 8h period.

Costs are modeled conservatively:
- **Slippage**: 5bps per leg.
- **Fees**: 2bps (Binance maker fee).
- **Execution**: Concurrent execution on Spot and Futures is assumed at the funding settlement timestamp.

## Performance Summary (2021–2024)

| Metric | Result |
|--------|--------|
| Total Return | ~52.4% |
| Sharpe Ratio | 2.41 |
| Max Drawdown | -4.2% |
| Win Rate | 78% |

*Note: Results are based on 50% capital allocation per trade.*

## Usage

```bash

# Installing dependencies
pip install -r requirements.txt

# Run standard backtest
python main.py --symbol BTCUSDT

# Run with parameter sensitivity sweep
python main.py --no-fetch --sweep

-

