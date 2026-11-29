"""Fetch daily mean temperatures from the Finnish Meteorological Institute.

Source: FMI open data, stored query
fmi::observations::weather::daily::multipointcoverage, via the fmiopendata
library. Licence CC BY 4.0, (c) Finnish Meteorological Institute.
"""
import pandas as pd
from fmiopendata.wfs import download_stored_query

from .config import DATA_DIR, START_DATE

QUERY = "fmi::observations::weather::daily::multipointcoverage"
STATIONS = {  # fmisid -> short name
    100971: "helsinki",  # Helsinki Kaisaniemi
    101124: "tampere",   # Tampere Härmälä
    100949: "turku",     # Turku Artukainen
    101786: "oulu",      # Oulu lentoasema
}
MIN_DAYS_PER_MONTH = 20  # a station-month with fewer valid days is set to missing


def fetch_daily(start: str = START_DATE, end: str | None = None) -> pd.DataFrame:
    end_ts = pd.Timestamp.now().normalize() if end is None else pd.Timestamp(end)
    rows = []
    # The service limits the time span of one request, so ask for 6 months at a time.
    for c0 in pd.date_range(start, end_ts, freq="6MS"):
        c1 = min(c0 + pd.DateOffset(months=6) - pd.Timedelta(days=1), end_ts)
        args = [f"fmisid={s}" for s in STATIONS] + [
            f"starttime={c0:%Y-%m-%d}T00:00:00Z",
            f"endtime={c1:%Y-%m-%d}T00:00:00Z",
        ]
        obs = download_stored_query(QUERY, args=args)
        # Station names come back with broken encoding on some systems, so map by fmisid.
        name_to_id = {name: meta["fmisid"] for name, meta in obs.location_metadata.items()}
        for t, by_station in obs.data.items():
            for name, params in by_station.items():
                rows.append({
                    "date": pd.Timestamp(t).normalize(),
                    "station": STATIONS[name_to_id[name]],
                    "t_mean": params["Air temperature"]["value"],
                })
        print(f"  {c0:%Y-%m-%d} .. {c1:%Y-%m-%d}: {len(obs.data)} days")
    df = pd.DataFrame(rows).drop_duplicates(["date", "station"])
    daily = df.pivot(index="date", columns="station", values="t_mean")
    return daily[list(STATIONS.values())].sort_index()


def to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    grouped = daily.groupby(daily.index.to_period("M"))
    means = grouped.mean().where(grouped.count() >= MIN_DAYS_PER_MONTH)
    # Drop the current, still incomplete month.
    means = means[means.index < pd.Timestamp.now().to_period("M")]
    means["mean_4_stations"] = means[list(STATIONS.values())].mean(axis=1, skipna=False)
    means.index = means.index.to_timestamp()
    means.index.name = "month"
    return means


def main() -> None:
    daily = fetch_daily()
    daily.to_csv(DATA_DIR / "temperature_daily.csv", float_format="%.1f")
    monthly = to_monthly(daily)
    out = DATA_DIR / "temperature_monthly.csv"
    monthly.to_csv(out, float_format="%.2f")
    print(f"Saved {len(daily)} days and {len(monthly)} months -> {out}")
    print("Missing daily values per station:")
    print(daily.isna().sum().to_string())


if __name__ == "__main__":
    main()
