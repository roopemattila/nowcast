"""Build a self-contained web page of the results: docs/index.html.

The page uses the template in nowcast/templates/report.html and embeds the
data as JSON, so it can be served by GitHub Pages (folder /docs) or embedded
on any web site. Run the analysis and model steps first.

Page order: question and headline results, the problem, the fix, the
out-of-sample test, where the nowcast fails, and what did not work.
"""
import json
from datetime import date

import numpy as np
import pandas as pd

from .config import DATA_DIR, ROOT
from .features import PERIODS
from .model import MAIN_LAG
from .price_effect import CHOSEN_WINDOW, load as load_price_inputs, price_adjust

TEMPLATE = ROOT / "nowcast" / "templates" / "report.html"
OUT_DIR = ROOT / "docs"
REPO_URL = ""  # set to the public GitHub URL to show a "Source code" link
PERIOD_LABELS = ["2016–2019", "2020–2021", "2022–2024", "2025–"]
SHOCKS = [
    {"start": "2020-01-01", "end": "2021-12-31", "label": "COVID-19"},
    {"start": "2022-01-01", "end": "2024-12-31", "label": "Energy crisis"},
]


def _list(s, digits: int = 3) -> list:
    return [None if pd.isna(v) else round(float(v), digits) for v in s]


def _dates(idx) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in idx]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, index_col="month", parse_dates=True).asfreq("MS")


def _metric(met: pd.DataFrame, lag: int, model: str, col: str, period: str = "All") -> float:
    row = met[(met["lag"] == lag) & (met["model"] == model) & (met["period"] == period)]
    return float(row[col].iloc[0])


def problem_chart() -> tuple[dict, pd.DatetimeIndex]:
    merged = _read("merged_monthly.csv")
    both = merged[["ip_original", "consumption_gwh"]].dropna()
    idx = 100 * both / both.loc["2015"].mean()
    data = {
        "x": _dates(both.index),
        "ip_idx": _list(idx["ip_original"], 2), "el_idx": _list(idx["consumption_gwh"], 2),
        "ip_raw": _list(both["ip_original"], 1), "el_raw": _list(both["consumption_gwh"], 0),
        "ip_yoy": _list(merged.loc[both.index, "ip_original_yoy"], 2),
        "el_yoy": _list(merged.loc[both.index, "consumption_gwh_yoy"], 2),
    }
    return data, both.index


def fix_charts() -> tuple[dict, dict, list, float]:
    adj = _read("electricity_price_adjusted_monthly.csv")
    fix = {
        "x": _dates(adj.index),
        "price_mean": _list(adj["price_trailing_mean"], 1),
        "ip_yoy": _list(adj["ip_yoy"], 2),
        "el_temp": _list(adj["el_temp_adj_yoy"].where(adj["el_temp_price_adj_yoy"].notna()), 2),
        "el_price": _list(adj["el_temp_price_adj_yoy"], 2),
    }
    windows = pd.read_csv(DATA_DIR / "price_adjustment_results.csv")
    total = windows[windows["feature"] == "total_adj_pct"]
    period_cols = [f"r_{p}" for p in PERIODS]
    row0 = total[total["window_months"] == 0].iloc[0]
    rowc = total[total["window_months"] == CHOSEN_WINDOW].iloc[0]
    bars = {"labels": PERIOD_LABELS + ["All"],
            "temp": [round(float(row0[c]), 4) for c in period_cols + ["r_all"]],
            "price": [round(float(rowc[c]), 4) for c in period_cols + ["r_all"]]}
    window_table = [{"window": int(r["window_months"]), "values": [round(float(r[c]), 4) for c in period_cols],
                     "all": round(float(r["r_all"]), 4)} for _, r in total.iterrows()]
    feats, price, _ = load_price_inputs()
    _, beta, _ = price_adjust(feats["total_adj_pct"], price, CHOSEN_WINDOW)
    elasticity = float(beta * np.log(2))  # % change in load when the mean price doubles
    return fix, bars, window_table, elasticity


def test_chart(met: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    bt = pd.read_csv(DATA_DIR / "nowcast_backtest.csv", parse_dates=["month"])
    bt = bt[bt["lag"] == MAIN_LAG].set_index("month")
    labels = {"naive": "Naive: last known value", "ar": "Autoregressive benchmark",
              "el_raw": "+ raw electricity", "el_temp": "+ temperature-adjusted electricity",
              "el_temp_price": "+ temperature- and price-adjusted electricity"}
    table = []
    for m, label in labels.items():
        row = {"label": label, "main": m == "el_temp_price"}
        for lag in (2, 1):
            row[f"rmse_{lag}"] = round(_metric(met, lag, m, "rmse"), 4)
            row[f"rel_{lag}"] = round(_metric(met, lag, m, "relative_rmse_vs_ar"), 4)
            p = _metric(met, lag, m, "dm_p_vs_ar")
            row[f"p_{lag}"] = None if np.isnan(p) else round(p, 4)
        table.append(row)
    data = {"x": _dates(bt.index), "actual": _list(bt["actual"], 2), "ar": _list(bt["ar"], 2),
            "nowcast": _list(bt["el_temp_price"], 2), "table": table,
            "n": int(bt["actual"].notna().sum()),
            "first": f"{bt.index.min():%B %Y}", "last": f"{bt.index.max():%B %Y}"}
    return data, bt


def error_heatmap(bt: pd.DataFrame) -> dict:
    """Actual minus nowcast, years x months. Positive: output came in above the nowcast."""
    err = (bt["actual"] - bt["el_temp_price"]).dropna()
    years = sorted(err.index.year.unique())

    def grid(s: pd.Series) -> list:
        t = (s.to_frame("v").assign(year=s.index.year, month=s.index.month)
             .pivot(index="year", columns="month", values="v")
             .reindex(index=years, columns=range(1, 13)))
        return [_list(row, 2) for _, row in t.iterrows()]

    big = err.abs().sort_values(ascending=False).head(5)
    err_ar = (bt["actual"] - bt["ar"]).reindex(err.index)
    return {"years": [str(y) for y in years], "err": grid(err),
            "mean_err": float(err.mean()), "mean_err_ar": float(err_ar.mean()),
            "actual": grid(bt["actual"].reindex(err.index)), "nowcast": grid(bt["el_temp_price"].reindex(err.index)),
            "share_within_3": float(100 * (err.abs() <= 3).mean()),
            "largest": [{"month": f"{d:%B %Y}", "err": round(float(err[d]), 1)} for d in big.index]}


def track_record() -> list[dict]:
    """Real-time nowcasts from the history log, with the official figure once it exists."""
    hist_file = DATA_DIR / "nowcast_history.csv"
    if not hist_file.exists():
        return []
    hist = pd.read_csv(hist_file, parse_dates=["month"])
    ip = _read("industrial_production_monthly.csv")
    actual = 100 * np.log(ip["ip_working_day_adj"]).diff(12)
    rows = []
    for _, h in hist.sort_values(["month", "lag"], ascending=[False, False]).iterrows():
        a = actual.get(h["month"], np.nan)
        rows.append({
            "month": f"{h['month']:%B %Y}", "made_on": str(h["made_on"]), "lag": int(h["lag"]),
            "nowcast": float(h["nowcast"]), "low": float(h["low_80"]), "high": float(h["high_80"]),
            "actual": None if pd.isna(a) else float(a),
            "in_range": None if pd.isna(a) else bool(h["low_80"] <= a <= h["high_80"]),
        })
    return rows


def dead_ends(met: pd.DataFrame) -> dict:
    fc = pd.read_csv(DATA_DIR / "feature_correlations.csv").set_index("feature")
    out = {
        "night_r": float(fc.loc["night_adj_pct", "r_yoy_all"]),
        "total_r": float(fc.loc["total_adj_pct", "r_yoy_all"]),
        "gap_r": float(fc.loc["gap_day_mw", "r_yoy_all"]),
        "unres_rel": _metric(met, MAIN_LAG, "el_temp_price_unres", "relative_rmse_vs_ar"),
        "res_rel": _metric(met, MAIN_LAG, "el_temp_price", "relative_rmse_vs_ar"),
        "meter": None,
    }
    meter_file = DATA_DIR / "industry_meter_yoy.csv"
    if meter_file.exists():
        meter = pd.read_csv(meter_file, index_col="month", parse_dates=True)
        ug = pd.read_csv(DATA_DIR / "usergroup_results.csv").set_index("series")["r_vs_ip_yoy"]
        out["meter"] = {"x": _dates(meter.index), "ip": _list(meter["ip_yoy"], 2),
                        "total": _list(meter["total_temp_price_adj_yoy"], 2),
                        "industry": _list(meter["industry_adj_yoy"], 2),
                        "r": {k: float(v) for k, v in ug.items()}, "n": int(len(meter)),
                        "first": f"{meter.index.min():%B %Y}", "last": f"{meter.index.max():%B %Y}"}
    return out


def build_data() -> dict:
    met = pd.read_csv(DATA_DIR / "nowcast_metrics.csv")
    corr = pd.read_csv(DATA_DIR / "correlations.csv")
    problem, months = problem_chart()
    fix, bars, window_table, elasticity = fix_charts()
    test, bt = test_chart(met)

    latest = pd.read_csv(DATA_DIR / "nowcast_latest.csv", parse_dates=["month"])
    live = None
    if len(latest):
        lr = latest.iloc[-1]
        known_to = lr["month"] - pd.DateOffset(months=int(lr["lag"]))
        live = {"month": f"{lr['month']:%B %Y}", "nowcast": float(lr["nowcast"]),
                "low": float(lr["low_80"]), "high": float(lr["high_80"]),
                "release": f"{lr['month'] + pd.DateOffset(months=2):%B %Y}",
                "lag": int(lr["lag"]), "known_to": f"{known_to:%B %Y}"}

    def r_of(x: str, y: str) -> float:
        return float(corr.loc[(corr["x"] == x) & (corr["y"] == y), "pearson_r"].iloc[0])

    headline = {
        "live": live,
        "gain_vs_ar": 100 * (1 - _metric(met, MAIN_LAG, "el_temp_price", "relative_rmse_vs_ar")),
        "p_vs_ar": _metric(met, MAIN_LAG, "el_temp_price", "dm_p_vs_ar"),
        "gain_vs_naive": 100 * (1 - _metric(met, MAIN_LAG, "el_temp_price", "relative_rmse_vs_naive")),
        "n_tests": test["n"], "test_first": test["first"], "test_last": test["last"],
    }
    stats = {
        "r_levels": r_of("ip_original", "consumption_gwh"),
        "r_yoy_raw": r_of("ip_original_yoy", "consumption_gwh_yoy"),
        "r_before": bars["temp"][-1], "r_after": bars["price"][-1],
        "elasticity_doubling": elasticity,
        "last_month": f"{months.max():%B %Y}",
        "generated": f"{date.today().day} {date.today():%B %Y}",
    }
    return {"headline": headline, "stats": stats, "problem": problem, "fix": fix, "bars": bars,
            "windows": window_table, "period_labels": PERIOD_LABELS, "test": test, "track": track_record(),
            "errors": error_heatmap(bt), "dead_ends": dead_ends(met),
            "shocks": SHOCKS, "repo_url": REPO_URL}


def main() -> None:
    data = build_data()
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", payload)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved web page -> {out} ({out.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
