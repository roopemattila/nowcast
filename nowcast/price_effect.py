"""Adjust temperature-adjusted electricity use for the electricity price.

In the 2022 energy crisis electricity use fell while industrial output held up,
and the saving persisted long after the price peak. A year-on-year price
change does not capture this, so the adjustment uses the price *level*,
averaged over a trailing window:

    load_adj_pct(t) = a + b * mean(log price, t-W+1..t) + c * trend + e(t)

The residual e(t) is price- and temperature-adjusted electricity use. Its
year-on-year change is compared with industrial production.

The window W was chosen by comparing W = 1, 3, 6, 9 and 12 months in sample.
All of them are reported in data/price_adjustment_results.csv, because picking
the best one in sample overstates how well it will work out of sample. The
out-of-sample test belongs to the nowcasting step.

Output:
- data/price_adjustment_results.csv
- data/electricity_price_adjusted_monthly.csv
- figures/price_adjusted.png
- figures/price_adjusted.html (interactive)
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA_DIR, FIG_DIR
from .features import PERIODS

WINDOWS = [1, 3, 6, 9, 12]
CHOSEN_WINDOW = 12
FEATURES = ["total_adj_pct", "night_adj_pct"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SOURCES = ("Sources: Statistics Finland (StatFin 14mh, working-day adjusted); Fingrid Open Data "
           "(datasets 124, 92, 319); FMI open data. CC BY 4.0.")


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    def read(name):
        return pd.read_csv(DATA_DIR / name, index_col="month", parse_dates=True).asfreq("MS")
    feats = read("electricity_features_monthly.csv")
    price = read("electricity_price_monthly.csv")["price_eur_mwh"]
    ip_yoy = 100 * np.log(read("industrial_production_monthly.csv")["ip_working_day_adj"]).diff(12)
    return feats, price, ip_yoy


def price_adjust(load_pct: pd.Series, price: pd.Series, window: int) -> tuple[pd.Series, float, float]:
    """Residual of load on trailing mean log price and a linear trend. Returns residual, beta, R2."""
    x = np.log(price).rolling(window).mean()
    d = pd.DataFrame({"y": load_pct, "x": x}).dropna()
    X = np.column_stack([np.ones(len(d)), d["x"], np.arange(len(d))])
    beta, *_ = np.linalg.lstsq(X, d["y"].values, rcond=None)
    resid = pd.Series(d["y"].values - X @ beta, index=d.index).asfreq("MS")
    return resid, beta[1], 1 - resid.var() / d["y"].var()


def _corr(a: pd.Series, b: pd.Series) -> float:
    s = pd.concat([a, b], axis=1).dropna()
    return s.iloc[:, 0].corr(s.iloc[:, 1])


def correlations_by_period(x_yoy: pd.Series, ip_yoy: pd.Series) -> dict:
    out = {"r_all": _corr(x_yoy, ip_yoy)}
    for name, (a, b) in PERIODS.items():
        out[f"r_{name}"] = _corr(x_yoy[a:b], ip_yoy[a:b])
    return out


def results_table(feats, price, ip_yoy) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        rows.append({"feature": col, "window_months": 0, "price_beta": np.nan, "r2_price": np.nan,
                     **correlations_by_period(feats[col].diff(12), ip_yoy)})
        for w in WINDOWS:
            resid, beta, r2 = price_adjust(feats[col], price, w)
            rows.append({"feature": col, "window_months": w, "price_beta": beta, "r2_price": r2,
                         **correlations_by_period(resid.diff(12), ip_yoy)})
    return pd.DataFrame(rows)


def series_for_chart(feats, price, ip_yoy) -> pd.DataFrame:
    resid, _, _ = price_adjust(feats["total_adj_pct"], price, CHOSEN_WINDOW)
    return pd.DataFrame({
        "price_eur_mwh": price,
        "price_trailing_mean": np.exp(np.log(price).rolling(CHOSEN_WINDOW).mean()),
        "ip_yoy": ip_yoy,
        "el_temp_adj_yoy": feats["total_adj_pct"].diff(12),
        "el_temp_price_adj_yoy": resid.diff(12),
    })


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def plot_static(s: pd.DataFrame, r_before: float, r_after: float) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [0.8, 1.2], "hspace": 0.3})
    ax1.plot(s.index, s["price_eur_mwh"], color=TEXT_2, lw=1.2, label="Monthly mean")
    ax1.plot(s.index, s["price_trailing_mean"], color=TEXT, lw=2,
             label=f"{CHOSEN_WINDOW}-month trailing mean (used in the adjustment)")
    ax1.set_title("Electricity price in Finland, EUR/MWh", loc="left", fontsize=11, color=TEXT)
    ax1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax1)

    d = s.dropna(subset=["ip_yoy", "el_temp_price_adj_yoy"])
    ax2.axhline(0, color=TEXT_2, lw=0.8)
    ax2.plot(d.index, d["ip_yoy"], color=BLUE, lw=2, label="Industrial production")
    ax2.plot(d.index, d["el_temp_adj_yoy"], color=ORANGE, lw=1.5,
             label=f"Electricity, temperature-adjusted (r = {r_before:.2f})")
    ax2.plot(d.index, d["el_temp_price_adj_yoy"], color=AQUA, lw=2,
             label=f"Electricity, temperature- and price-adjusted (r = {r_after:.2f})")
    ax2.set_title("Year-on-year change, % (electricity: percentage points of the average level)",
                  loc="left", fontsize=11, color=TEXT)
    ax2.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT)
    _style(ax2)

    fig.suptitle("Adjusting for the electricity price restores the link to industrial output",
                 x=0.06, y=0.97, ha="left", fontsize=14, color=TEXT, fontweight="bold")
    fig.text(0.06, -0.02, SOURCES, fontsize=8, color=TEXT_2)
    out = FIG_DIR / "price_adjusted.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {out}")


def plot_interactive(s: pd.DataFrame, r_before: float, r_after: float) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.4, 0.6],
                        subplot_titles=("Electricity price in Finland, EUR/MWh",
                                        "Year-on-year change, % (electricity: percentage points)"))
    fig.add_trace(go.Scatter(x=s.index, y=s["price_eur_mwh"], name="Price, monthly mean",
                             line=dict(color=TEXT_2, width=1.2),
                             hovertemplate="Price: %{y:.1f} EUR/MWh<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=s.index, y=s["price_trailing_mean"],
                             name=f"Price, {CHOSEN_WINDOW}-month trailing mean",
                             line=dict(color=TEXT, width=2),
                             hovertemplate=f"{CHOSEN_WINDOW}-month mean: %{{y:.1f}} EUR/MWh<extra></extra>"),
                  row=1, col=1)
    d = s.dropna(subset=["ip_yoy", "el_temp_price_adj_yoy"])
    for col, name, color, width in [
        ("ip_yoy", "Industrial production", BLUE, 2),
        ("el_temp_adj_yoy", f"Electricity, temperature-adjusted (r = {r_before:.2f})", ORANGE, 1.5),
        ("el_temp_price_adj_yoy", f"Electricity, temperature- and price-adjusted (r = {r_after:.2f})", AQUA, 2),
    ]:
        short = name.split(" (")[0]
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=name, line=dict(color=color, width=width),
                                 hovertemplate=f"{short}: %{{y:+.1f}}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1), row=2, col=1)
    fig.update_layout(
        title=dict(text="<b>Adjusting for the electricity price restores the link to industrial output</b>",
                   x=0.01, xanchor="left", font=dict(size=18, color=TEXT)),
        template="plotly_white", hovermode="x unified", height=720,
        margin=dict(l=50, r=20, t=90, b=150),
        legend=dict(orientation="h", x=0.0, y=-0.08, xanchor="left", yanchor="top", font=dict(color=TEXT)),
        font=dict(family='system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif', color=TEXT_2, size=12),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT)),
    )
    fig.update_annotations(font=dict(size=13, color=TEXT), xanchor="left", x=0.0)
    fig.update_xaxes(showgrid=False, showline=True, linecolor=TEXT_2, dtick="M12", tickformat="%Y",
                     hoverformat="%b %Y")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.add_annotation(text=SOURCES, xref="paper", yref="paper", x=0, y=-0.3, xanchor="left",
                       showarrow=False, font=dict(size=10, color=TEXT_2))
    out = FIG_DIR / "price_adjusted.html"
    fig.write_html(out, include_plotlyjs="cdn", config={"displaylogo": False, "responsive": True})
    print(f"Saved interactive chart -> {out}")


def main() -> None:
    feats, price, ip_yoy = load()
    res = results_table(feats, price, ip_yoy)
    res.to_csv(DATA_DIR / "price_adjustment_results.csv", index=False, float_format="%.4f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    s = series_for_chart(feats, price, ip_yoy)
    s.to_csv(DATA_DIR / "electricity_price_adjusted_monthly.csv", float_format="%.4f")
    total = res[res["feature"] == "total_adj_pct"]
    r_before = total.loc[total["window_months"] == 0, "r_all"].iloc[0]
    r_after = total.loc[total["window_months"] == CHOSEN_WINDOW, "r_all"].iloc[0]
    plot_static(s, r_before, r_after)
    plot_interactive(s, r_before, r_after)


if __name__ == "__main__":
    main()
