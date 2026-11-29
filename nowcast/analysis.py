"""Compare industrial production with electricity consumption.

Reads the CSV files written by the fetch scripts, computes Pearson
correlations for levels and for year-on-year changes, and draws a
comparison chart to figures/.
"""
import sys

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from .config import DATA_DIR, FIG_DIR

IP_FILE = DATA_DIR / "industrial_production_monthly.csv"
EL_FILE = DATA_DIR / "electricity_consumption_monthly.csv"
TEMP_FILE = DATA_DIR / "temperature_monthly.csv"

# Validated categorical slots 1 and 2 (blue, orange) from the dataviz palette.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="month", parse_dates=True)
    return df.asfreq("MS")


def yoy(s: pd.Series) -> pd.Series:
    """Year-on-year change in percent (needs a regular monthly index)."""
    return 100 * (s / s.shift(12) - 1)


def load() -> pd.DataFrame:
    df = _read(IP_FILE)[["ip_original", "ip_working_day_adj", "ip_seasonally_adj"]]
    if EL_FILE.exists():
        df = df.join(_read(EL_FILE)[["consumption_gwh"]], how="outer")
    if TEMP_FILE.exists():
        df = df.join(_read(TEMP_FILE)[["mean_4_stations"]].rename(columns={"mean_4_stations": "temp_c"}), how="outer")
    df = df.asfreq("MS")
    for col in ("ip_original", "ip_working_day_adj", "consumption_gwh"):
        if col in df:
            df[f"{col}_yoy"] = yoy(df[col])
    if "temp_c" in df:
        df["temp_c_yoy_diff"] = df["temp_c"] - df["temp_c"].shift(12)  # degrees, not percent
    return df


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("levels", "ip_original", "consumption_gwh"),
        ("levels", "ip_working_day_adj", "consumption_gwh"),
        ("yoy", "ip_original_yoy", "consumption_gwh_yoy"),
        ("yoy", "ip_working_day_adj_yoy", "consumption_gwh_yoy"),
        ("levels", "consumption_gwh", "temp_c"),
        ("levels", "ip_original", "temp_c"),
        ("yoy", "consumption_gwh_yoy", "temp_c_yoy_diff"),
    ]
    rows = []
    for kind, a, b in pairs:
        if a not in df or b not in df:
            continue
        sub = df[[a, b]].dropna()
        rows.append({
            "kind": kind, "x": a, "y": b, "pearson_r": sub[a].corr(sub[b]),
            "n_months": len(sub),
            "first": f"{sub.index.min():%Y-%m}", "last": f"{sub.index.max():%Y-%m}",
        })
    return pd.DataFrame(rows)


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def plot(df: pd.DataFrame, corr: pd.DataFrame) -> None:
    both = df[["ip_original", "consumption_gwh"]].dropna()
    base = both.loc["2015"].mean()
    idx = 100 * both / base

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.35})
    fig.patch.set_facecolor("white")

    ax1.plot(idx.index, idx["ip_original"], color=BLUE, lw=2, label="Industrial production (volume index)")
    ax1.plot(idx.index, idx["consumption_gwh"], color=ORANGE, lw=2, label="Electricity consumption (GWh)")
    ax1.set_title("Levels, indexed to 2015 average = 100", loc="left", fontsize=11, color=TEXT)
    _style(ax1)

    y = df[["ip_original_yoy", "consumption_gwh_yoy"]].dropna()
    ax2.axhline(0, color=TEXT_2, lw=0.8)
    ax2.plot(y.index, y["ip_original_yoy"], color=BLUE, lw=2)
    ax2.plot(y.index, y["consumption_gwh_yoy"], color=ORANGE, lw=2)
    ax2.set_title("Year-on-year change, %", loc="left", fontsize=11, color=TEXT)
    _style(ax2)

    def r(kind, a):
        row = corr[(corr["kind"] == kind) & (corr["x"] == a) & (corr["y"].str.startswith("consumption"))]
        return row["pearson_r"].iloc[0]

    ax1.text(0.0, -0.13, f"Correlation of levels r = {r('levels', 'ip_original'):.2f}",
             transform=ax1.transAxes, fontsize=9, color=TEXT_2)
    ax2.text(0.0, -0.16, f"Correlation of year-on-year changes r = {r('yoy', 'ip_original_yoy'):.2f}",
             transform=ax2.transAxes, fontsize=9, color=TEXT_2)

    fig.legend(*ax1.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.06, 0.95),
               ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("Finnish industrial production vs. electricity consumption", x=0.06, y=0.995,
                 ha="left", fontsize=14, color=TEXT, fontweight="bold")
    fig.text(0.06, 0.01, "Sources: Statistics Finland (StatFin 14mh, total industry BCD, original series); "
             "Fingrid Open Data (dataset 124). CC BY 4.0.", fontsize=8, color=TEXT_2)
    out = FIG_DIR / "ip_vs_electricity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {out}")


def plot_interactive(df: pd.DataFrame, corr: pd.DataFrame) -> None:
    """Interactive Plotly version of the comparison chart, for embedding on a web page."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    both = df[["ip_original", "consumption_gwh"]].dropna()
    idx = 100 * both / both.loc["2015"].mean()
    y = df[["ip_original_yoy", "consumption_gwh_yoy"]].dropna()

    def r(kind, a):
        row = corr[(corr["kind"] == kind) & (corr["x"] == a) & (corr["y"].str.startswith("consumption"))]
        return row["pearson_r"].iloc[0]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14, row_heights=[0.55, 0.45],
        subplot_titles=(
            f"Levels, indexed to 2015 average = 100  ·  r = {r('levels', 'ip_original'):.2f}",
            f"Year-on-year change, %  ·  r = {r('yoy', 'ip_original_yoy'):.2f}",
        ),
    )
    series = [
        ("Industrial production", BLUE, "ip_original", "ip_original_yoy", "Volume index"),
        ("Electricity consumption", ORANGE, "consumption_gwh", "consumption_gwh_yoy", "GWh"),
    ]
    for name, color, lvl, chg, unit in series:
        raw = both[lvl]
        fig.add_trace(go.Scatter(
            x=idx.index, y=idx[lvl], name=name, legendgroup=name, mode="lines",
            line=dict(color=color, width=2), customdata=raw.values,
            hovertemplate=f"{name}: %{{y:.1f}} (index), %{{customdata:,.1f}} {unit}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=y.index, y=y[chg], name=name, legendgroup=name, showlegend=False, mode="lines",
            line=dict(color=color, width=2),
            hovertemplate=f"{name}: %{{y:+.1f}} %<extra></extra>",
        ), row=2, col=1)

    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1), row=2, col=1)
    fig.update_layout(
        title=dict(text="<b>Finnish industrial production vs. electricity consumption</b>",
                   x=0.01, xanchor="left", font=dict(size=18, color=TEXT)),
        template="plotly_white", hovermode="x unified", height=640,
        margin=dict(l=50, r=20, t=110, b=70),
        legend=dict(orientation="h", x=0.01, y=1.1, xanchor="left", font=dict(color=TEXT)),
        font=dict(family='system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif', color=TEXT_2, size=12),
        hoverlabel=dict(bgcolor="white", font=dict(color=TEXT)),
    )
    fig.update_annotations(font=dict(size=13, color=TEXT), xanchor="left", x=0.0)
    fig.update_xaxes(showgrid=False, showline=True, linecolor=TEXT_2, ticks="",
                     dtick="M12", tickformat="%Y", hoverformat="%b %Y")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(rangeslider=dict(visible=False), row=2, col=1)
    fig.add_annotation(
        text="Sources: Statistics Finland (StatFin 14mh, total industry BCD, original series); "
             "Fingrid Open Data (dataset 124). CC BY 4.0.",
        xref="paper", yref="paper", x=0, y=-0.12, xanchor="left", showarrow=False,
        font=dict(size=10, color=TEXT_2),
    )
    out = FIG_DIR / "ip_vs_electricity.html"
    fig.write_html(out, include_plotlyjs="cdn", full_html=True,
                   config={"displaylogo": False, "responsive": True})
    print(f"Saved interactive chart -> {out}")


def main() -> None:
    df = load()
    df.to_csv(DATA_DIR / "merged_monthly.csv", float_format="%.3f")
    corr = correlations(df)
    corr.to_csv(DATA_DIR / "correlations.csv", index=False, float_format="%.4f")
    print(corr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "consumption_gwh" not in df:
        sys.exit("Electricity data missing: run python -m nowcast.fetch_fingrid first.")
    plot(df, corr)
    plot_interactive(df, corr)


if __name__ == "__main__":
    main()
