"""Export 18 months of LINK prices, funding and Aave V3 USDC supply APY.

Run with Python 3.10–3.13 and fractal-defi==1.4.0 installed.
Timestamps are rounded to the nearest UTC hour, with half hours rounded up.
Missing rate observations are written as zero.
"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from fractal.loaders.binance import BinanceFundingLoader, BinanceSpotPriceLoader


SYMBOL = "LINKUSDT"
POOL_ID = "aa70268e-4b52-42bf-a116-608b370f9501"  # Aave V3 USDC, Ethereum
END = datetime(2026, 12, 12, tzinfo=timezone.utc)
START = datetime(2025, 6, 11, 23, tzinfo=timezone.utc)
HALF_HOUR = timedelta(minutes=30)
LAST_MS = END - timedelta(milliseconds=1)
OUTPUT = Path(__file__).with_name("link_hourly_2026-12-12.csv")
PRICE = "price_usdt"
FUNDING = "funding_rate"
AAVE = "aave_usdc_supply_apy"
RATE_COLUMNS = [FUNDING, AAVE]


def load_aave() -> list[dict]:
    api_key = os.getenv("DEFILLAMA_API_KEY")
    if api_key:
        url = f"https://pro-api.llama.fi/yields/v1/chart/{POOL_ID}"
        headers = {"x-api-key": api_key}
    else:
        url = f"https://yields.llama.fi/chart/{POOL_ID}"
        headers = {}

    with requests.get(url, headers=headers, timeout=45, allow_redirects=False) as response:
        if not api_key and response.status_code in {301, 302, 307, 308, 401, 403, 404, 410}:
            raise RuntimeError("DeFiLlama requires an API plan key in DEFILLAMA_API_KEY.")
        response.raise_for_status()
        payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError("DeFiLlama returned no Aave USDC APY history.")
    return data


def observed_hours(
    rows: list[dict], time_field: str, value_field: str, scale: float = 1.0
) -> pd.Series:
    observations = [(row[time_field], row.get(value_field)) for row in rows]
    frame = pd.DataFrame(observations, columns=["time", "value"])
    timestamp = pd.to_datetime(frame["time"], format="mixed", utc=True)
    values = pd.to_numeric(frame["value"], errors="raise").astype(float) * scale
    if timestamp.isna().any() or np.isinf(values).any():
        raise ValueError(f"Invalid timestamp or value in {value_field} history.")

    valid = values.notna()
    series = pd.Series(
        values[valid].to_numpy(),
        index=pd.DatetimeIndex(timestamp[valid]),
    ).sort_index(kind="stable")
    series.index = (series.index + HALF_HOUR).floor("h")
    in_window = (series.index >= START) & (series.index < END)
    return series[in_window & ~series.index.duplicated(keep="last")]


def collect(hours: pd.DatetimeIndex) -> pd.DataFrame:
    candles = BinanceSpotPriceLoader(
        SYMBOL, interval="1h", start_time=START, end_time=LAST_MS
    ).get_klines()
    funding = BinanceFundingLoader(SYMBOL, start_time=START - HALF_HOUR, end_time=LAST_MS)
    frame = pd.DataFrame(
        {
            PRICE: observed_hours(candles, "openTime", "open"),
            FUNDING: observed_hours(funding.get_funding_rates(), "fundingTime", "fundingRate"),
            AAVE: observed_hours(load_aave(), "timestamp", "apyBase", scale=0.01),
        },
        index=hours,
    )
    if not (frame[RATE_COLUMNS].count() > 0).all():
        raise ValueError("One or both rate histories have no observations in the window.")
    frame[RATE_COLUMNS] = frame[RATE_COLUMNS].fillna(0.0)
    return frame


def validate(frame: pd.DataFrame, hours: pd.DatetimeIndex) -> None:
    if list(frame.columns) != [PRICE, FUNDING, AAVE] or not frame.index.equals(hours):
        raise ValueError("Expected four CSV columns and one row for every hour in the window.")
    if not (np.isfinite(frame[PRICE]) & (frame[PRICE] > 0)).all():
        raise ValueError("Binance spot history is missing valid prices for one or more hours.")
    if not np.isfinite(frame[RATE_COLUMNS]).all().all():
        raise ValueError("Rate histories contain missing or infinite values.")


def main() -> None:
    hours = pd.date_range(START, END, freq="h", inclusive="left", name="time")
    if OUTPUT.exists():
        frame = pd.read_csv(OUTPUT, index_col="time")
        frame.index = pd.to_datetime(frame.index, utc=True)
        # Rebuild snapshots with a different window or legacy blank rates.
        if frame.index.equals(hours) and not frame[RATE_COLUMNS].isna().any().any():
            validate(frame, hours)
            print(f"Using existing snapshot: {OUTPUT} ({len(frame)} rows)")
            return

    frame = collect(hours)
    validate(frame, hours)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=OUTPUT.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            frame.to_csv(temporary, date_format="%Y-%m-%dT%H:%M:%SZ", lineterminator="\n")
        temporary_path.replace(OUTPUT)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {len(frame)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
