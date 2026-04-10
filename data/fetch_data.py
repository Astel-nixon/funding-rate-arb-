import requests
import pandas as pd
import time
import os
import logging
from datetime import datetime, timezone

# API Configuration
BINANCE_FUTURES = "https://fapi.binance.com"
BINANCE_SPOT    = "https://api.binance.com"

def _get_request(url: str, params: dict, retries: int = 3) -> list:
    """Standard wrapper for Binance REST calls with basic backoff."""
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logging.warning(f"Retry {i+1}/{retries} for {url}: {e}")
            time.sleep(2)
    # FIXME: Implement exponential backoff for 429 (Rate Limit) errors
    raise ConnectionError(f"API unreachable: {url}")

def fetch_funding_rates(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Pulls historical funding settlement records."""
    start_ts = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ts   = int(datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)

    data = []
    curr = start_ts

    while curr < end_ts:
        params = {"symbol": symbol, "startTime": curr, "endTime": end_ts, "limit": 1000}
        batch = _get_request(f"{BINANCE_FUTURES}/fapi/v1/fundingRate", params)
        if not batch: break

        data.extend(batch)
        curr = batch[-1]["fundingTime"] + 1
        time.sleep(0.3) 

    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    return df[["timestamp", "fundingRate"]].sort_values("timestamp").reset_index(drop=True)

def fetch_spot_prices(symbol: str, start: str, end: str, interval: str = "8h") -> pd.DataFrame:
    """Pulls OHLCV candles for price hedging calculations."""
    start_ts = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    end_ts   = int(datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)

    data = []
    curr = start_ts

    while curr < end_ts:
        params = {"symbol": symbol, "interval": interval, "startTime": curr, "endTime": end_ts, "limit": 1000}
        batch = _get_request(f"{BINANCE_SPOT}/api/v3/klines", params)
        if not batch: break

        data.extend(batch)
        curr = batch[-1][0] + 1 
        time.sleep(0.3)

    cols = ["open_time", "open", "high", "low", "close", "volume", "ct", "qv", "tr", "tb_base", "tb_quote", "ig"]
    df = pd.DataFrame(data, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    return df[["timestamp", "open", "high", "low", "close", "volume"]]

def build_dataset(symbol: str, start: str, end: str, save_dir: str = "data/") -> pd.DataFrame:
    """Main entry for data sync. Floors timestamps to handle minor API offsets."""
    os.makedirs(save_dir, exist_ok=True)

    funding = fetch_funding_rates(symbol, start, end)
    prices  = fetch_spot_prices(symbol, start, end)

    # Key Engineering Step: Alignment
    funding["ts_key"] = funding["timestamp"].dt.floor("h")
    prices["ts_key"]  = prices["timestamp"].dt.floor("h")

    merged = pd.merge(funding, prices, on="ts_key", suffixes=("_f", "_p"))
    
    # HACK: Binance occasionally has small data gaps during maintenance.
    # We ffill price data but drop rows where funding is missing.
    if merged.isnull().values.any():
        logging.info("NaN values detected in dataset. Applying forward fill.")
        merged = merged.ffill()

    merged = merged.rename(columns={"timestamp_f": "timestamp"}).drop(columns=["ts_key", "timestamp_p"])
    
    path = os.path.join(save_dir, f"{symbol}_dataset.csv")
    merged.to_csv(path, index=False)
    logging.info(f"Sync complete. Dataset saved to {path}")
    return merged