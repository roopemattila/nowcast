"""Fetch hourly electricity consumption by user group from Fingrid Datahub.

Source: Fingrid Open Data dataset 360, "Electricity consumption by user group
in Finnish distribution networks" (kWh per hour), available from 1 August 2023.
Licence CC BY 4.0, (c) Fingrid / Datahub.

User group BE07 is industry (NACE B and C). The data covers distribution
networks only: the largest plants, connected directly to the transmission
grid, are not included.
"""
import os
import sys

import pandas as pd
from dotenv import load_dotenv

from .config import DATA_DIR, LOCAL_TZ, RAW_DIR, ROOT
from .fetch_fingrid import fetch_rows

DATASET_ID = 360
AVAILABLE_FROM = "2023-08-01 03:00"  # local time; the API returns nothing for windows starting earlier
GROUPS = {
    "BE01": "apartment_blocks",
    "BE02": "small_houses_electric_heating",
    "BE03": "small_houses_other_heating",
    "BE04": "holiday_homes",
    "BE05": "residential_properties",
    "BE06": "agriculture",
    "BE07": "industry",
    "BE08": "infrastructure_energy_water",
    "BE09": "construction",
    "BE10": "services",
    "BE11": "outdoor_lighting",
    "BE12": "ev_charging",
    "BE13": "traffic",
    "BE14": "other",
}


def fetch(key: str) -> pd.DataFrame:
    rows = fetch_rows(key, AVAILABLE_FROM, None, DATASET_ID, window_months=1)  # ~10 000 rows per month
    extra = pd.json_normalize(rows["additionalJson"])
    df = pd.DataFrame({
        "start_time": rows["start_time"],
        "group": extra["UserGroup"],
        "kwh": rows["value"].astype(float),
        "accounting_points": pd.to_numeric(extra["Count"], errors="coerce"),
    })
    return df.drop_duplicates(["start_time", "group"]).sort_values(["start_time", "group"]).reset_index(drop=True)


def to_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    """Monthly energy (GWh) per user group, complete months only, in local time."""
    df = raw.copy()
    df["month"] = df["start_time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.to_period("M")
    energy = df.pivot_table(index="month", columns="group", values="kwh", aggfunc="sum") / 1e6
    hours = df.groupby("month")["start_time"].nunique()

    starts = energy.index.to_timestamp().tz_localize(LOCAL_TZ)
    ends = (energy.index + 1).to_timestamp().tz_localize(LOCAL_TZ)
    hours_in_month = pd.Series((ends - starts).total_seconds() / 3600, index=energy.index)
    complete = hours.reindex(energy.index) >= hours_in_month  # every hour present
    energy = energy[complete].rename(columns=GROUPS)
    energy["total_distribution"] = energy.sum(axis=1)
    energy.index = energy.index.to_timestamp()
    energy.index.name = "month"
    return energy


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("FINGRID_API_KEY")
    if not key:
        sys.exit("FINGRID_API_KEY is missing. Copy .env.example to .env and add your key.")
    raw = fetch(key)
    raw.to_csv(RAW_DIR / "fingrid_usergroup_hourly.csv", index=False)
    m = to_monthly(raw)
    out = DATA_DIR / "electricity_by_usergroup_monthly.csv"
    m.to_csv(out, float_format="%.3f")
    print(f"Saved {len(raw)} raw rows and {len(m)} months ({m.index.min():%Y-%m} to {m.index.max():%Y-%m}) -> {out}")


if __name__ == "__main__":
    main()
