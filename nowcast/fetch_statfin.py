"""Fetch the monthly volume index of industrial output from Statistics Finland.

Source: StatFin table 14mh, "Teollisuustuotannon volyymi-indeksi (2021=100)",
via the PxWeb API. Licence CC BY 4.0, (c) Statistics Finland.
Industry BCD = total industry (mining, manufacturing, energy supply).
"""
import pandas as pd
import requests

from .config import DATA_DIR, START_DATE

URL = "https://pxdata.stat.fi/PxWeb/api/v1/fi/StatFin/ttvi/14mh.px"
INDUSTRY = "BTD"  # BCD Koko teollisuus
SERIES = {
    "ttvi-Alkuperainen": "ip_original",
    "ttvi-tyopaivakorjattu": "ip_working_day_adj",
    "ttvi-Kausitasoitettu": "ip_seasonally_adj",
    "ttvi-Trendi": "ip_trend",
}


def fetch() -> pd.DataFrame:
    meta = requests.get(URL, timeout=30)
    meta.raise_for_status()
    months = next(v for v in meta.json()["variables"] if v["code"] == "timeperiod_m")["values"]
    start = START_DATE[:4] + "M" + START_DATE[5:7]
    months = [m for m in months if m >= start]

    query = {
        "query": [
            {"code": "timeperiod_m", "selection": {"filter": "item", "values": months}},
            {"code": "toimiala_78_20180201", "selection": {"filter": "item", "values": [INDUSTRY]}},
            {"code": "contentscode", "selection": {"filter": "item", "values": list(SERIES)}},
        ],
        "response": {"format": "json-stat2"},
    }
    r = requests.post(URL, json=query, timeout=60)
    r.raise_for_status()
    js = r.json()

    # json-stat2: values are in row-major order over js["id"] dimensions.
    dims = js["id"]
    cats = [list(js["dimension"][d]["category"]["index"]) for d in dims]
    idx = pd.MultiIndex.from_product(cats, names=dims)
    s = pd.Series(js["value"], index=idx, dtype="float64")
    df = s.droplevel("toimiala_78_20180201").unstack("contentscode").rename(columns=SERIES)
    df.index = pd.PeriodIndex(df.index.str.replace("M", "-"), freq="M").to_timestamp()
    df.index.name = "month"
    return df[list(SERIES.values())].sort_index()


def main() -> None:
    df = fetch()
    out = DATA_DIR / "industrial_production_monthly.csv"
    df.to_csv(out, float_format="%.2f")
    print(f"Saved {len(df)} months ({df.index.min():%Y-%m} to {df.index.max():%Y-%m}) -> {out}")


if __name__ == "__main__":
    main()
