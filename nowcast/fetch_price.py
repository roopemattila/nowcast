"""Fetch an electricity price series for Finland from Fingrid Open Data.

Fingrid does not publish the day-ahead (spot) price, but it publishes the
imbalance price, which equals the day-ahead Finland price in every hour
without balancing activations. It differs from the spot price in balancing
hours, so it is a proxy; the analysis uses it only as a 12-month average.

- Until 31.10.2021: dataset 92, "The price of consumption imbalance electricity".
- From 1.11.2021: dataset 319, "Imbalance price" (single-price model).

Licence CC BY 4.0, (c) Fingrid. Requires FINGRID_API_KEY in .env.
"""
import os
import sys

import pandas as pd
from dotenv import load_dotenv

from .config import DATA_DIR, LOCAL_TZ, RAW_DIR, ROOT, START_DATE
from .fetch_fingrid import fetch_raw, to_hourly

OLD_DATASET, NEW_DATASET = 92, 319
SWITCH = "2021-11-01"        # local time; settlement model changed at 01:00
MIN_COVERAGE = 0.90


def fetch(key: str) -> pd.DataFrame:
    old = fetch_raw(key, start=START_DATE, end=SWITCH, dataset_id=OLD_DATASET, value_name="price_eur_mwh")
    new = fetch_raw(key, start=SWITCH, dataset_id=NEW_DATASET, value_name="price_eur_mwh")
    switch_utc = pd.Timestamp(SWITCH, tz=LOCAL_TZ).tz_convert("UTC")
    old = old[old["start_time"] < switch_utc]
    new = new[new["start_time"] >= switch_utc]
    return pd.concat([old, new], ignore_index=True).sort_values("start_time").reset_index(drop=True)


def to_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    """Time-weighted monthly mean price, from hourly means."""
    hourly = to_hourly(raw, value_name="price_eur_mwh")
    month = hourly.index.tz_convert(LOCAL_TZ).tz_localize(None).to_period("M")
    g = hourly.groupby(month)
    m = pd.DataFrame({"price_eur_mwh": g.mean(), "observed_hours": g.count()})
    starts = m.index.to_timestamp().tz_localize(LOCAL_TZ)
    ends = (m.index + 1).to_timestamp().tz_localize(LOCAL_TZ)
    m["coverage"] = m["observed_hours"] / ((ends - starts).total_seconds() / 3600)
    current = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).to_period("M")
    m = m[(m["coverage"] >= MIN_COVERAGE) & (m.index < current)]  # no partial current month
    m.index = m.index.to_timestamp()
    m.index.name = "month"
    return m[["price_eur_mwh", "coverage"]]


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("FINGRID_API_KEY")
    if not key:
        sys.exit("FINGRID_API_KEY is missing. Copy .env.example to .env and add your key.")
    raw = fetch(key)
    raw.to_csv(RAW_DIR / "fingrid_imbalance_price.csv", index=False)
    m = to_monthly(raw)
    out = DATA_DIR / "electricity_price_monthly.csv"
    m.to_csv(out, float_format="%.3f")
    print(f"Saved {len(m)} months ({m.index.min():%Y-%m} to {m.index.max():%Y-%m}) -> {out}")


if __name__ == "__main__":
    main()
