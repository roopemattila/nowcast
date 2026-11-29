"""Nowcasting model and pseudo-real-time out-of-sample evaluation.

Target: year-on-year change of industrial production (working-day adjusted,
log points x 100) in month t.

Two nowcast timings are evaluated. Right after month t ends, hourly
electricity, temperature and price are known up to the end of month t and
industrial production up to month t-2. About ten days later the official
figure for t-1 is published, so industrial production is known up to t-1.
The official figure for month t follows about six weeks after the month ends.

Models, re-estimated every month on data available at that time only:
- naive:         y(t) = y(t-L), L = 2 or 1
- ar:            y(t) = a + b*y(t-L)
- el_raw:        ar + year-on-year change of raw electricity consumption
- el_temp:       ar + year-on-year change of temperature-adjusted consumption
- el_temp_price: ar + year-on-year change of temperature- and price-adjusted consumption

The temperature and price adjustments are re-estimated at every vintage. In
the main model the price window W is chosen at every vintage from
{3, 6, 9, 12} by the in-sample fit on the training data, so the earlier
in-sample choice of W = 12 does not leak into the test. Fixed windows are
reported as robustness checks.

Caveat: industrial production is the latest vintage, not the first release, so
the targets include later revisions.

Output:
- data/nowcast_backtest.csv, data/nowcast_metrics.csv, data/nowcast_latest.csv
- figures/nowcast_backtest.png
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import DATA_DIR, FIG_DIR, RAW_DIR
from .features import daily_features, temperature_adjust

EVAL_START = "2019-01-01"
TIMINGS = {  # months between the target month and the latest known IP
    2: "Right after the month ends (IP known to t-2)",
    1: "About ten days later, after the release for t-1 (IP known to t-1)",
}
MAIN_LAG = 2
WINDOWS = [3, 6, 9, 12]
PERIODS = {"2019–2021": ("2019-01", "2021-12"), "2022–2024": ("2022-01", "2024-12"), "2025–": ("2025-01", None)}

MODELS = {
    "naive": "Naive: last known annual change",
    "ar": "Autoregressive benchmark",
    "el_raw": "AR + raw electricity",
    "el_temp": "AR + temperature-adjusted electricity",
    "el_temp_price": "AR + temperature- and price-adjusted electricity (window chosen in real time)",
    "el_temp_price_unres": "Same without the sign restriction on the price effect",
    "el_price_w3": "Fixed price window 3 months",
    "el_price_w6": "Fixed price window 6 months",
    "el_price_w9": "Fixed price window 9 months",
    "el_price_w12": "Fixed price window 12 months",
}

BLUE, GRAY, AQUA = "#257de0", "#9c9c9c", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- data

def load_inputs():
    raw = pd.read_csv(RAW_DIR / "fingrid_consumption_hourly.csv", parse_dates=["start_time", "end_time"])
    temp = pd.read_csv(DATA_DIR / "temperature_daily.csv", index_col="date", parse_dates=True)
    day = daily_features(raw, temp.mean(axis=1, skipna=False))[["total", "workday", "temp_c"]]

    def read(name):
        return pd.read_csv(DATA_DIR / name, index_col="month", parse_dates=True).asfreq("MS")

    price = read("electricity_price_monthly.csv")["price_eur_mwh"]
    ip = read("industrial_production_monthly.csv")
    y = 100 * np.log(ip["ip_working_day_adj"]).diff(12)
    el_raw = read("electricity_consumption_monthly.csv")["consumption_gwh"]
    return day, price, y, el_raw


def _monthly_mean(s: pd.Series) -> pd.Series:
    out = s.groupby(s.index.to_period("M")).mean()
    out.index = out.index.to_timestamp()
    return out.asfreq("MS")


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def price_adjusted(load_pct: pd.Series, price: pd.Series, window: int, sign_restrict: bool = True) -> pd.Series:
    """Residual of load on trailing mean log price and a trend (sample = what is passed in).

    With sign_restrict, a non-negative price coefficient is not allowed: demand
    does not rise with its own price. Before the 2022 crisis prices and demand
    rose and fell together with the business cycle, so an unrestricted fit
    gets a positive coefficient and removes the cyclical signal itself. In that
    case the price term is dropped and only the trend is removed.
    """
    x = np.log(price).rolling(window).mean()
    d = pd.DataFrame({"y": load_pct, "x": x}).dropna()
    trend = np.arange(len(d))
    X = np.column_stack([np.ones(len(d)), d["x"], trend])
    beta = _ols(d["y"].values, X)
    if sign_restrict and beta[1] >= 0:
        X = np.column_stack([np.ones(len(d)), trend])
        beta = _ols(d["y"].values, X)
    return pd.Series(d["y"].values - X @ beta, index=d.index).asfreq("MS")


# ---------------------------------------------------------------- one vintage

def features_at(T: pd.Timestamp, day, price, el_raw) -> dict[str, pd.Series]:
    """Indicator series (annual changes) using only data up to the end of month T."""
    day_T = day[day.index < T + pd.offsets.MonthBegin(1)]
    temp_adj = _monthly_mean(temperature_adjust(day_T, "total"))
    feats = {
        "el_raw": 100 * np.log(el_raw[:T]).diff(12),
        "el_temp": temp_adj.diff(12),
    }
    for w in WINDOWS:
        feats[f"el_price_w{w}"] = price_adjusted(temp_adj, price[:T], w).diff(12)
        feats[f"el_price_unres_w{w}"] = price_adjusted(temp_adj, price[:T], w, sign_restrict=False).diff(12)
    return feats


def bridge(y: pd.Series, x: pd.Series | None, T: pd.Timestamp, lag: int) -> tuple[float, float]:
    """Fit y(s) = a + b*y(s-lag) [+ c*x(s)] on s <= T-lag and nowcast month T.

    Returns the nowcast and the in-sample RMSE of the training fit."""
    ylag = y.shift(lag)
    cols = {"y": y, "ylag": ylag} if x is None else {"y": y, "ylag": ylag, "x": x}
    d = pd.DataFrame(cols)
    train = d[: T - pd.DateOffset(months=lag)].dropna()
    X = np.column_stack([np.ones(len(train))] + [train[c] for c in train.columns if c != "y"])
    beta = _ols(train["y"].values, X)
    resid = train["y"].values - X @ beta
    x_T = [1.0, ylag[T]] + ([] if x is None else [x[T]])
    return float(np.dot(beta, x_T)), float(np.sqrt(np.mean(resid ** 2)))


def nowcast_month(T, y_known, day, price, el_raw, lag: int) -> dict:
    feats = features_at(T, day, price, el_raw)
    out = {"month": T, "naive": y_known[T - pd.DateOffset(months=lag)]}
    out["ar"], _ = bridge(y_known, None, T, lag)
    out["el_raw"], _ = bridge(y_known, feats["el_raw"], T, lag)
    out["el_temp"], _ = bridge(y_known, feats["el_temp"], T, lag)
    for prefix, name in (("el_price_w", "el_temp_price"), ("el_price_unres_w", "el_temp_price_unres")):
        best = None
        for w in WINDOWS:
            f, fit = bridge(y_known, feats[f"{prefix}{w}"], T, lag)
            if prefix == "el_price_w":
                out[f"el_price_w{w}"] = f
            if best is None or fit < best[1]:
                best = (w, fit, f)
        out[name] = best[2]
        if name == "el_temp_price":
            out["chosen_window"] = best[0]
    return out


# ---------------------------------------------------------------- evaluation

def backtest(day, price, y, el_raw, lag: int) -> pd.DataFrame:
    rows = []
    months = y.dropna().index
    for T in months[months >= EVAL_START]:
        # IP information set: only months up to T-lag are known when month T is nowcast.
        y_known = y.copy()
        y_known[y_known.index > T - pd.DateOffset(months=lag)] = np.nan
        y_known = y_known.reindex(pd.date_range(y.index.min(), T, freq="MS"))
        rows.append(nowcast_month(T, y_known, day, price, el_raw, lag))
    bt = pd.DataFrame(rows).set_index("month")
    bt.insert(0, "actual", y.reindex(bt.index))
    print(f"  timing t-{lag}: {len(bt)} nowcasts, {bt.index.min():%Y-%m} to {bt.index.max():%Y-%m}")
    return bt


def diebold_mariano(e_model: pd.Series, e_bench: pd.Series) -> float:
    """Two-sided p-value of the Diebold-Mariano test (squared loss, horizon 1,
    Harvey-Leybourne-Newbold small-sample correction)."""
    d = (e_model ** 2 - e_bench ** 2).dropna()
    n = len(d)
    if n < 8 or d.var(ddof=1) == 0:
        return np.nan
    dm = d.mean() / np.sqrt(d.var(ddof=1) / n)
    dm *= np.sqrt((n - 1) / n)  # HLN correction for h = 1
    return float(2 * stats.t.sf(abs(dm), df=n - 1))


NW_LAGS = 4  # Newey-West lags for the autocorrelation-robust Diebold-Mariano test


def diebold_mariano_hac(e_model: pd.Series, e_bench: pd.Series, lags: int = NW_LAGS) -> float:
    """Two-sided Diebold-Mariano p-value with a Newey-West (Bartlett) variance.

    Annual changes of consecutive months overlap, so nowcast errors can be
    autocorrelated. This version does not assume independent errors."""
    d = (e_model ** 2 - e_bench ** 2).dropna().values
    n = len(d)
    if n < 8:
        return np.nan
    dev = d - d.mean()
    gamma = [np.sum(dev[k:] * dev[: n - k]) / n for k in range(lags + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    if var <= 0:
        return np.nan
    return float(2 * stats.t.sf(abs(d.mean() / np.sqrt(var / n)), df=n - 1))


def metrics(bt: pd.DataFrame, lag: int) -> pd.DataFrame:
    rows = []
    for period, (a, b) in {"All": (EVAL_START, None), **PERIODS}.items():
        sub = bt[a:b]
        err_naive = sub["naive"] - sub["actual"]
        err_ar = sub["ar"] - sub["actual"]
        rmse_naive = np.sqrt((err_naive ** 2).mean())
        rmse_ar = np.sqrt((err_ar ** 2).mean())
        for m, label in MODELS.items():
            e = sub[m] - sub["actual"]
            rmse = np.sqrt((e ** 2).mean())
            # Direction: does the nowcast get the sign of the change from the last known value right?
            hit = (np.sign(sub[m] - sub["naive"]) == np.sign(sub["actual"] - sub["naive"])).mean()
            rows.append({
                "lag": lag, "period": period, "model": m, "label": label, "n": int(e.notna().sum()),
                "rmse": rmse, "mae": e.abs().mean(),
                "mean_error": -e.mean(),  # actual minus nowcast; negative = nowcast too high
                "relative_rmse_vs_naive": rmse / rmse_naive, "relative_rmse_vs_ar": rmse / rmse_ar,
                "direction_hit_rate": np.nan if m == "naive" else float(hit),
                "dm_p_vs_naive": np.nan if m == "naive" else diebold_mariano(e, err_naive),
                "dm_p_vs_ar": np.nan if m in ("naive", "ar") else diebold_mariano(e, err_ar),
                "dm_p_vs_ar_nw": np.nan if m in ("naive", "ar") else diebold_mariano_hac(e, err_ar),
            })
    return pd.DataFrame(rows)


def latest_nowcasts(day, price, y, el_raw, backtests: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Nowcasts for months after the last published IP figure, with an 80 % interval
    from the out-of-sample errors of the matching timing."""
    last_ip = y.dropna().index.max()
    last_el = day.index.max().to_period("M").to_timestamp()
    if day.index.max() < last_el + pd.offsets.MonthEnd(0):
        last_el -= pd.DateOffset(months=1)  # the electricity month must be complete
    rows = []
    for T in pd.date_range(last_ip + pd.DateOffset(months=1), last_el, freq="MS"):
        lag = (T.year - last_ip.year) * 12 + T.month - last_ip.month
        if lag not in backtests:
            continue
        bt = backtests[lag]
        # actual = nowcast + (actual - nowcast), so the range uses that error's quantiles.
        lo, hi = np.quantile((bt["actual"] - bt["el_temp_price"]).dropna(), [0.1, 0.9])
        y_known = y[:last_ip].reindex(pd.date_range(y.index.min(), T, freq="MS"))
        r = nowcast_month(T, y_known, day, price, el_raw, lag)
        rows.append({"month": T, "lag": lag, "nowcast": r["el_temp_price"],
                     "low_80": r["el_temp_price"] + lo, "high_80": r["el_temp_price"] + hi,
                     "naive": r["naive"], "ar": r["ar"], "chosen_window": r["chosen_window"]})
    return pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame()


# ---------------------------------------------------------------- chart

def plot(bt: pd.DataFrame, met: pd.DataFrame) -> None:
    allp = met[(met["period"] == "All") & (met["lag"] == MAIN_LAG)].set_index("model")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.plot(bt.index, bt["actual"], color=BLUE, lw=2.2, label="Industrial production, actual")
    ax.plot(bt.index, bt["ar"], color=GRAY, lw=1.4,
            label=f"Autoregressive benchmark (RMSE {allp.loc['ar', 'rmse']:.1f})")
    ax.plot(bt.index, bt["el_temp_price"], color=AQUA, lw=2,
            label=f"Nowcast with adjusted electricity (RMSE {allp.loc['el_temp_price', 'rmse']:.1f})")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), frameon=False, fontsize=9, labelcolor=TEXT)
    gain = 100 * (1 - allp.loc["el_temp_price", "relative_rmse_vs_ar"])
    fig.suptitle(f"Adjusted electricity cuts the out-of-sample nowcast error by {gain:.0f} % against a simple benchmark",
                 x=0.06, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    ax.set_title("Annual change of industrial production, %, nowcast made right after the month ends",
                 loc="left", fontsize=10, color=TEXT_2)
    fig.text(0.06, -0.12, "Sources: Statistics Finland; Fingrid Open Data; FMI open data. CC BY 4.0.",
             fontsize=8, color=TEXT_2)
    out = FIG_DIR / "nowcast_backtest.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {out}")


HISTORY = DATA_DIR / "nowcast_history.csv"


def update_history(latest: pd.DataFrame) -> pd.DataFrame:
    """Append the latest nowcasts to a permanent log.

    Only the first nowcast made for each target month and timing is kept, so
    the log shows what the model said in real time, before the official
    figure existed. Later runs never overwrite it.
    """
    cols = ["month", "lag", "made_on", "nowcast", "low_80", "high_80"]
    old = pd.read_csv(HISTORY, parse_dates=["month"]) if HISTORY.exists() else pd.DataFrame(columns=cols)
    new = latest.reset_index()[["month", "lag", "nowcast", "low_80", "high_80"]].copy() if len(latest) else \
        pd.DataFrame(columns=cols)
    new["made_on"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    hist = pd.concat([old, new[cols]], ignore_index=True)
    hist["month"] = pd.to_datetime(hist["month"])
    hist["lag"] = hist["lag"].astype(int)
    hist = hist.drop_duplicates(["month", "lag"], keep="first").sort_values(["month", "lag"])
    hist.to_csv(HISTORY, index=False, float_format="%.3f", date_format="%Y-%m-%d")
    return hist


def main() -> None:
    day, price, y, el_raw = load_inputs()
    backtests, mets = {}, []
    for lag in TIMINGS:
        bt = backtest(day, price, y, el_raw, lag)
        backtests[lag] = bt
        mets.append(metrics(bt, lag))
    pd.concat({lag: bt for lag, bt in backtests.items()}, names=["lag"]).to_csv(
        DATA_DIR / "nowcast_backtest.csv", float_format="%.4f")
    met = pd.concat(mets, ignore_index=True)
    met.to_csv(DATA_DIR / "nowcast_metrics.csv", index=False, float_format="%.4f")
    show = met[met["model"].isin(["naive", "ar", "el_raw", "el_temp", "el_temp_price", "el_temp_price_unres"])]
    print(show[["lag", "period", "model", "n", "rmse", "relative_rmse_vs_ar", "direction_hit_rate",
                "dm_p_vs_naive", "dm_p_vs_ar"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(met[(met["period"] == "All") & met["model"].str.startswith("el_price")]
          [["lag", "model", "rmse", "relative_rmse_vs_ar"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("Chosen windows (main timing):", backtests[MAIN_LAG]["chosen_window"].value_counts().to_dict())
    latest = latest_nowcasts(day, price, y, el_raw, backtests)
    latest.to_csv(DATA_DIR / "nowcast_latest.csv", float_format="%.3f")
    hist = update_history(latest)
    print(f"Nowcast history: {len(hist)} entries -> {HISTORY}")
    print(latest.round(2).to_string())
    plot(backtests[MAIN_LAG], met)


if __name__ == "__main__":
    main()
