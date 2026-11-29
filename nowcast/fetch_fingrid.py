"""Fetch hourly electricity consumption in Finland from Fingrid Open Data.

Source: Fingrid dataset 124, "Electricity consumption in Finland" (MWh/h),
based on settlement data. Licence CC BY 4.0, (c) Fingrid.
Requires a free API key in the environment variable FINGRID_API_KEY
(read from a local .env file, which is git-ignored).

The raw data is saved to data/raw/ and aggregated to calendar months in
Finnish local time. The script works whatever the time resolution is
(1 h, or 15 min after the 2025 change), because energy is computed as
average power x interval length.
"""
import os
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from .config import DATA_DIR, LOCAL_TZ, RAW_DIR, ROOT, START_DATE

DATASET_ID = 124
BASE_URL = "https://data.fingrid.fi/api/datasets/{}/data"
PAGE_SIZE = 20000
PAUSE_S = 6.5  # stay under the public rate limit (about 10 requests per minute)


def _get(url: str, params: dict, key: str) -> dict:
    for attempt in range(6):
        r = requests.get(url, params=params, headers={"x-api-key": key}, timeout=60)
        if r.status_code == 429:
            wait = 15 * (attempt + 1)
            print(f"  rate limited, waiting {wait} s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Fingrid API: too many retries")


def fetch_raw(key: str, start: str = START_DATE, end: str | None = None,
              dataset_id: int = DATASET_ID, value_name: str = "consumption_mw") -> pd.DataFrame:
    """Download one Fingrid dataset as rows of start_time, end_time and value."""
    df = fetch_rows(key, start, end, dataset_id)
    df = df[["start_time", "end_time", "value"]].rename(columns={"value": value_name})
    # Window boundaries may return the same interval twice.
    return df.drop_duplicates("start_time").sort_values("start_time").reset_index(drop=True)


def fetch_rows(key: str, start: str, end: str | None, dataset_id: int,
               window_months: int = 12) -> pd.DataFrame:
    """Download all rows of a dataset, keeping every field the API returns.

    Use a window short enough that one window fits on a single page when the
    dataset has many rows per hour: the API's page count is not reliable
    across pages.
    """
    url = BASE_URL.format(dataset_id)
    start_ts = pd.Timestamp(start, tz=LOCAL_TZ).tz_convert("UTC")
    if end is None:
        end_ts = pd.Timestamp.now(tz="UTC").floor("h")
    else:
        end_ts = pd.Timestamp(end, tz=LOCAL_TZ).tz_convert("UTC")

    frames = []
    y0 = start_ts
    while y0 < end_ts:
        y1 = min(y0 + pd.DateOffset(months=window_months), end_ts)
        page = 1
        while True:
            params = {
                "startTime": y0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "endTime": y1.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "format": "json",
                "pageSize": PAGE_SIZE,
                "page": page,
                "sortBy": "startTime",
                "sortOrder": "asc",
            }
            js = _get(url, params, key)
            rows = js.get("data", [])
            frames.append(pd.DataFrame(rows))
            print(f"  {y0:%Y-%m-%d}: page {page}, {len(rows)} rows")
            time.sleep(PAUSE_S)
            # The API's lastPage is not reliable, so stop only at a short or empty page.
            if len(rows) < PAGE_SIZE:
                break
            page += 1
        y0 = y1

    df = pd.concat(frames, ignore_index=True)
    df["start_time"] = pd.to_datetime(df["startTime"], utc=True)
    df["end_time"] = pd.to_datetime(df["endTime"], utc=True)
    return df


MAX_FILL_HOURS = 24     # longest gap filled by linear interpolation
MIN_COVERAGE = 0.90     # share of hours in a month that must have real data


def to_hourly(raw: pd.DataFrame, value_name: str = "consumption_mw") -> pd.Series:
    """Average power (MW) on a regular hourly UTC grid.

    The raw series is irregular: hourly rows until 2023, 15-minute rows after
    that, and in early years some extra rows that start at odd minutes and
    overlap the regular ones. Summing interval energies would double count
    those overlaps, so every row is assigned to the hour it starts in and the
    hour's value is the mean of its rows. Short gaps are interpolated.
    """
    s = raw.set_index("start_time")[value_name]
    hourly = s.groupby(s.index.floor("h")).mean()
    grid = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", tz="UTC")
    hourly = hourly.reindex(grid)
    hourly.index.name = "hour_utc"
    return hourly


def to_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    hourly = to_hourly(raw)
    observed = hourly.notna()
    filled = hourly.interpolate(method="time", limit=MAX_FILL_HOURS, limit_area="inside")

    month = filled.index.tz_convert(LOCAL_TZ).tz_localize(None).to_period("M")
    df = pd.DataFrame({"mw": filled, "observed": observed}, index=filled.index)
    m = df.groupby(month).agg(energy_mwh=("mw", "sum"), filled_hours=("mw", "count"),
                              observed_hours=("observed", "sum"))

    # Hours in each calendar month in local time (DST months have 743 or 745 h).
    starts = m.index.to_timestamp().tz_localize(LOCAL_TZ)
    ends = (m.index + 1).to_timestamp().tz_localize(LOCAL_TZ)
    m["hours_in_month"] = (ends - starts).total_seconds() / 3600
    m["coverage"] = m["observed_hours"] / m["hours_in_month"]
    # A month must be fully on the grid after filling, and mostly observed.
    # This also drops a partial current month, which would look like a fall in demand.
    m = m[(m["filled_hours"] == m["hours_in_month"]) & (m["coverage"] >= MIN_COVERAGE)]
    m["consumption_gwh"] = m["energy_mwh"] / 1000
    m["avg_load_mw"] = m["energy_mwh"] / m["hours_in_month"]
    m.index = m.index.to_timestamp()
    m.index.name = "month"
    return m[["consumption_gwh", "avg_load_mw", "coverage"]]


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("FINGRID_API_KEY")
    if not key:
        sys.exit("FINGRID_API_KEY is missing. Copy .env.example to .env and add your key.")
    raw = fetch_raw(key)
    raw_out = RAW_DIR / "fingrid_consumption_hourly.csv"
    raw.to_csv(raw_out, index=False)
    monthly = to_monthly(raw)
    out = DATA_DIR / "electricity_consumption_monthly.csv"
    monthly.to_csv(out, float_format="%.3f")
    print(f"Saved {len(raw)} raw rows -> {raw_out}")
    print(f"Saved {len(monthly)} months ({monthly.index.min():%Y-%m} to {monthly.index.max():%Y-%m}) -> {out}")


if __name__ == "__main__":
    main()
