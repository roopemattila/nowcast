"""Electricity load features and how well they track industrial production.

Total monthly consumption is dominated by heating. This module tests whether
parts of the daily load curve carry a cleaner industrial signal:

- night: mean load 01:00-05:00 local time (base load, little household or
  office activity, so continuous industrial processes weigh more)
- day: mean load 08:00-18:00 local time
- total: mean load over the whole day
- gap_day / gap_night: workday minus weekend/holiday load in the same month

Each daily series is also temperature-adjusted with a daily regression on
heating and cooling degrees, a workday flag and calendar-month effects. The
monthly mean of the residual, as a percentage of the average level, is the
adjusted feature.

Output:
- data/electricity_features_monthly.csv
- data/feature_correlations.csv
- figures/rolling_correlation.png
"""
import holidays
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA_DIR, FIG_DIR, LOCAL_TZ, RAW_DIR
from .fetch_fingrid import MAX_FILL_HOURS, to_hourly

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

NIGHT_HOURS = range(1, 5)   # 01:00-04:59 local time
DAY_HOURS = range(8, 18)    # 08:00-17:59 local time
HEAT_BASE_C = 17.0          # heating-degree base temperature
COOL_BASE_C = 20.0          # cooling-degree base temperature
PERIODS = {                 # sub-periods with different economic regimes
    "2016_2019": ("2016-01", "2019-12"),   # normal years
    "2020_2021": ("2020-01", "2021-12"),   # COVID-19 shock and recovery
    "2022_2024": ("2022-01", "2024-12"),   # energy crisis and price-driven demand
    "2025_on": ("2025-01", None),
}
ROLL_MONTHS = 24            # centred window


def daily_features(raw: pd.DataFrame, temp_daily: pd.Series) -> pd.DataFrame:
    hourly = to_hourly(raw).interpolate(method="time", limit=MAX_FILL_HOURS, limit_area="inside")
    local = hourly.index.tz_convert(LOCAL_TZ).tz_localize(None)
    h = pd.DataFrame({"mw": hourly.values, "date": local.normalize(), "hour": local.hour})

    day = pd.DataFrame({
        "total": h.groupby("date")["mw"].mean(),
        "night": h[h["hour"].isin(NIGHT_HOURS)].groupby("date")["mw"].mean(),
        "day": h[h["hour"].isin(DAY_HOURS)].groupby("date")["mw"].mean(),
        "hours": h.groupby("date")["mw"].count(),
    })
    # Only full days (23-25 hours because of DST), every hour filled.
    day = day[day["hours"] >= 23].drop(columns="hours")

    fi_holidays = holidays.Finland(years=range(day.index.year.min(), day.index.year.max() + 1))
    is_holiday = day.index.isin(pd.to_datetime(list(fi_holidays.keys())))
    day["workday"] = (day.index.dayofweek < 5) & ~is_holiday
    day["temp_c"] = temp_daily.reindex(day.index)
    return day.dropna()


def temperature_adjust(day: pd.DataFrame, col: str) -> pd.Series:
    """Residual of a daily regression on weather, workday and month, in % of the mean level."""
    X = pd.get_dummies(day.index.month, prefix="m", drop_first=True, dtype=float).set_index(day.index)
    hdd = np.maximum(HEAT_BASE_C - day["temp_c"], 0)
    X["hdd"] = hdd
    X["hdd2"] = hdd ** 2
    X["cdd"] = np.maximum(day["temp_c"] - COOL_BASE_C, 0)
    X["workday"] = day["workday"].astype(float)
    X["const"] = 1.0
    y = day[col]
    beta, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
    return 100 * (y - X.values @ beta) / y.mean()


def monthly_features(day: pd.DataFrame) -> pd.DataFrame:
    def monthly(s: pd.Series) -> pd.Series:
        return s.groupby(s.index.to_period("M")).mean()

    out = {}
    for col in ("total", "night", "day"):
        out[f"{col}_mw"] = monthly(day[col])
        out[f"{col}_adj_pct"] = monthly(temperature_adjust(day, col))
    wd, we = day[day["workday"]], day[~day["workday"]]
    out["gap_day_mw"] = monthly(wd["day"]) - monthly(we["day"])
    out["gap_night_mw"] = monthly(wd["night"]) - monthly(we["night"])
    m = pd.DataFrame(out)
    m.index = m.index.to_timestamp()
    m.index.name = "month"
    return m


def to_changes(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Year-on-year and month-on-month changes on a comparable % scale."""
    yoy, mom = {}, {}
    for col in m:
        s = m[col]
        if col.endswith("_adj_pct"):          # already % deviations: difference them
            yoy[col], mom[col] = s.diff(12), s.diff()
        elif col.startswith("gap_"):          # can be near zero: scale by mean level
            yoy[col], mom[col] = 100 * s.diff(12) / s.mean(), 100 * s.diff() / s.mean()
        else:                                 # levels: log changes in %
            yoy[col], mom[col] = 100 * np.log(s).diff(12), 100 * np.log(s).diff()
    return pd.DataFrame(yoy), pd.DataFrame(mom)


def _corr(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    s = pd.concat([a, b], axis=1).dropna()
    return s.iloc[:, 0].corr(s.iloc[:, 1]), len(s)


def evaluate(m: pd.DataFrame, ip: pd.DataFrame) -> pd.DataFrame:
    ip_yoy = 100 * np.log(ip["ip_working_day_adj"]).diff(12)
    ip_mom = 100 * np.log(ip["ip_seasonally_adj"]).diff()
    yoy, mom = to_changes(m)
    rows = []
    for col in m:
        r_all, n = _corr(yoy[col], ip_yoy)
        row = {"feature": col, "r_yoy_all": r_all}
        for name, (a, b) in PERIODS.items():
            row[f"r_yoy_{name}"], _ = _corr(yoy[col][a:b], ip_yoy[a:b])
        row["r_mom_vs_sa"], _ = _corr(mom[col], ip_mom)
        row["n_months_yoy"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def rolling_corr(m: pd.DataFrame, ip: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    ip_yoy = 100 * np.log(ip["ip_working_day_adj"]).diff(12)
    yoy, _ = to_changes(m)
    both = yoy[cols].join(ip_yoy.rename("ip"), how="inner")
    return pd.DataFrame({c: both[c].rolling(ROLL_MONTHS, center=True).corr(both["ip"]) for c in cols})


def plot_rolling(rc: pd.DataFrame) -> None:
    labels = {"total_adj_pct": "Total load, temperature-adjusted",
              "night_adj_pct": "Night base load (01-05), temperature-adjusted"}
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    shocks = [("2020-01", "2021-12", "COVID-19"), ("2022-01", "2024-12", "Energy crisis")]
    for a, b, name in shocks:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.offsets.MonthEnd(), color="#f2f2f2", zorder=0)
        ax.text(pd.Timestamp(a) + pd.Timedelta(days=30), 0.97, name, fontsize=9, color=TEXT_2, va="top")
    ax.axvline(pd.Timestamp("2022-01-01"), color="white", lw=4, zorder=0.5)  # gap between shaded periods
    for col, color in zip(labels, (BLUE, ORANGE)):
        s = rc[col].dropna()
        ax.plot(s.index, s, color=color, lw=2, label=labels[col])
    ax.set_ylim(-0.6, 1.0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("Electricity use tracks industrial output in some periods, not others",
                 x=0.06, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    ax.set_title(f"Centred {ROLL_MONTHS}-month rolling correlation of year-on-year changes "
                 "with industrial production", loc="left", fontsize=10, color=TEXT_2)
    fig.text(0.06, -0.02, "Sources: Statistics Finland (StatFin 14mh, working-day adjusted); "
             "Fingrid Open Data (dataset 124); FMI open data. CC BY 4.0.", fontsize=8, color=TEXT_2)
    out = FIG_DIR / "rolling_correlation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {out}")


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "fingrid_consumption_hourly.csv", parse_dates=["start_time", "end_time"])
    temp = pd.read_csv(DATA_DIR / "temperature_daily.csv", index_col="date", parse_dates=True)
    temp_mean = temp.mean(axis=1, skipna=False)
    ip = pd.read_csv(DATA_DIR / "industrial_production_monthly.csv", index_col="month",
                     parse_dates=True).asfreq("MS")

    m = monthly_features(daily_features(raw, temp_mean)).asfreq("MS")
    m.to_csv(DATA_DIR / "electricity_features_monthly.csv", float_format="%.3f")
    res = evaluate(m, ip)
    res.to_csv(DATA_DIR / "feature_correlations.csv", index=False, float_format="%.4f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    plot_rolling(rolling_corr(m, ip, ["total_adj_pct", "night_adj_pct"]))


if __name__ == "__main__":
    main()
