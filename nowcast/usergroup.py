"""Does a direct industry meter beat adjusted total consumption?

Fingrid Datahub publishes hourly consumption by user group from August 2023.
User group BE07 is industry (NACE B and C) in distribution networks. This
module temperature-adjusts it with the same daily regression as the total
load and compares year-on-year changes with industrial production over the
months where all series are available.

Output:
- data/usergroup_results.csv
- data/industry_electricity_monthly.csv
- figures/industry_meter.png
"""
import holidays
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA_DIR, FIG_DIR, LOCAL_TZ, RAW_DIR
from .features import temperature_adjust

INDUSTRY = "BE07"
BLUE, AQUA, YELLOW = "#257de0", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def industry_daily(raw: pd.DataFrame, temp_daily: pd.Series) -> pd.DataFrame:
    ind = raw[raw["group"] == INDUSTRY].set_index("start_time")
    local = ind.index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    g = ind.groupby(local)
    day = pd.DataFrame({
        "industry_mw": g["kwh"].mean() / 1000,  # kWh per hour -> average MW
        "hours": g["kwh"].count(),
        "accounting_points": g["accounting_points"].mean(),
    })
    day = day[day["hours"] >= 23].drop(columns="hours")
    fi = holidays.Finland(years=range(day.index.year.min(), day.index.year.max() + 1))
    day["workday"] = (day.index.dayofweek < 5) & ~day.index.isin(pd.to_datetime(list(fi.keys())))
    day["temp_c"] = temp_daily.reindex(day.index)
    return day.dropna()


def monthly(day: pd.DataFrame) -> pd.DataFrame:
    def m(s):
        return s.groupby(s.index.to_period("M")).mean()

    out = pd.DataFrame({
        "industry_mw": m(day["industry_mw"]),
        "industry_adj_pct": m(temperature_adjust(day.rename(columns={"industry_mw": "y"}), "y")),
        "accounting_points": m(day["accounting_points"]),
        "days": day.groupby(day.index.to_period("M")).size(),
    })
    out = out[out["days"] >= 28].drop(columns="days")  # complete months only
    out.index = out.index.to_timestamp()
    out.index.name = "month"
    return out.asfreq("MS")


def compare(ind: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ip = pd.read_csv(DATA_DIR / "industrial_production_monthly.csv", index_col="month",
                     parse_dates=True).asfreq("MS")
    adj = pd.read_csv(DATA_DIR / "electricity_price_adjusted_monthly.csv", index_col="month",
                      parse_dates=True).asfreq("MS")
    yoy = pd.DataFrame({
        "ip_yoy": 100 * np.log(ip["ip_working_day_adj"]).diff(12),
        "industry_raw_yoy": 100 * np.log(ind["industry_mw"]).diff(12),
        "industry_adj_yoy": ind["industry_adj_pct"].diff(12),
        "total_temp_adj_yoy": adj["el_temp_adj_yoy"],
        "total_temp_price_adj_yoy": adj["el_temp_price_adj_yoy"],
        "industry_points_yoy": 100 * np.log(ind["accounting_points"]).diff(12),
    }).dropna()
    labels = {
        "industry_raw_yoy": "Industry user group, raw",
        "industry_adj_yoy": "Industry user group, temperature-adjusted",
        "total_temp_adj_yoy": "Total consumption, temperature-adjusted",
        "total_temp_price_adj_yoy": "Total consumption, temperature- and price-adjusted",
    }
    rows = [{"series": k, "label": v, "r_vs_ip_yoy": yoy[k].corr(yoy["ip_yoy"]), "n_months": len(yoy),
             "first": f"{yoy.index.min():%Y-%m}", "last": f"{yoy.index.max():%Y-%m}"} for k, v in labels.items()]
    return pd.DataFrame(rows), yoy


def plot(yoy: pd.DataFrame, res: pd.DataFrame) -> None:
    r = res.set_index("series")["r_vs_ip_yoy"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.plot(yoy.index, yoy["ip_yoy"], color=BLUE, lw=2.2, label="Industrial production")
    ax.plot(yoy.index, yoy["total_temp_price_adj_yoy"], color=AQUA, lw=2,
            label=f"Total consumption, temperature- and price-adjusted (r = {r['total_temp_price_adj_yoy']:.2f})")
    ax.plot(yoy.index, yoy["industry_adj_yoy"], color=YELLOW, lw=2,
            label=f"Industry user group, temperature-adjusted (r = {r['industry_adj_yoy']:.2f})")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("A direct industry meter does not beat adjusted total consumption, yet",
                 x=0.06, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    ax.set_title("Year-on-year change, % (electricity: percentage points of the average level)",
                 loc="left", fontsize=10, color=TEXT_2)
    fig.text(0.06, -0.12, "Sources: Statistics Finland (StatFin 14mh, working-day adjusted); Fingrid Open Data "
             "(datasets 124, 92, 319, 360); FMI open data. CC BY 4.0.", fontsize=8, color=TEXT_2)
    out = FIG_DIR / "industry_meter.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {out}")


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "fingrid_usergroup_hourly.csv", parse_dates=["start_time"])
    temp = pd.read_csv(DATA_DIR / "temperature_daily.csv", index_col="date", parse_dates=True)
    ind = monthly(industry_daily(raw, temp.mean(axis=1, skipna=False)))
    ind.to_csv(DATA_DIR / "industry_electricity_monthly.csv", float_format="%.4f")
    res, yoy = compare(ind)
    res.to_csv(DATA_DIR / "usergroup_results.csv", index=False, float_format="%.4f")
    yoy.to_csv(DATA_DIR / "industry_meter_yoy.csv", float_format="%.4f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    plot(yoy, res)


if __name__ == "__main__":
    main()
