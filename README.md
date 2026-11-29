# nowcast

A nowcasting model for Finnish industrial production.

**Web page with interactive charts:** `docs/index.html`. Publish it with GitHub
Pages (Settings, Pages, deploy from branch, folder `/docs`), or embed it on
another site with an iframe.

Official industrial production figures are published about six weeks after the
month ends. Electricity consumption and weather data are available almost in
real time. This project tests how well those fast indicators track industrial
output, with the aim of estimating the current month before the official
release.

## Results at a glance

- **The problem.** Raw electricity use barely tracks industrial output, because
  heating dominates it (correlation of annual changes 0.20).
- **The fix.** Adjusting for temperature and for the mean electricity price
  over the past year raises the full-sample correlation to 0.58.
- **The test.** On 93 unseen months (2019–2026), a nowcast made right after the
  month ends has a 9 % smaller error than an autoregressive benchmark
  (Diebold–Mariano p = 0.03). The gain shrinks to 4 % once the previous month's
  official figure is out.
- **Where it fails.** The nowcast is slow at turning points and misses sudden
  shocks such as the COVID-19 collapse and the 2024 political strikes.
- **What did not work.** Night base load, the workday–weekend gap, an
  unrestricted price effect, and, so far, Datahub's industry user group.

The steps below document how each result was reached, in the order the work
was done.

## Step 1: data collection and first comparison

| Data | Source | Frequency | File |
|---|---|---|---|
| Volume index of industrial output, total industry (BCD), 2021=100 | Statistics Finland, StatFin table 14mh, PxWeb API | monthly | `data/industrial_production_monthly.csv` |
| Electricity consumption in Finland | Fingrid Open Data, dataset 124 | hourly, aggregated to months | `data/electricity_consumption_monthly.csv` |
| Daily mean temperature, Helsinki Kaisaniemi, Tampere Härmälä, Turku Artukainen, Oulu airport | Finnish Meteorological Institute open data, via `fmiopendata` | daily, aggregated to months | `data/temperature_daily.csv`, `data/temperature_monthly.csv` |

All series start in January 2015.

The analysis step writes:

- `data/merged_monthly.csv`: all monthly series and their year-on-year changes.
- `data/correlations.csv`: Pearson correlations for levels and year-on-year changes.
- `figures/ip_vs_electricity.png`: comparison chart.
- `figures/ip_vs_electricity.html`: interactive Plotly version of the same chart,
  with hover values. It loads Plotly from a CDN and can be embedded on a web page
  with an iframe.

### Method notes

- **Electricity** raw data is irregular. It is hourly until 2023 and at 15-minute
  resolution after that, and early years contain extra rows that start at odd
  minutes and overlap the regular ones. Every row is therefore assigned to the
  hour it starts in, and the hour's average power is the mean of its rows. Gaps
  of up to 24 hours are filled by linear interpolation. Monthly energy is the sum
  of hourly average power over calendar months in Finnish local time. A month is
  kept only if at least 90 % of its hours have real data and every gap could be
  filled, so a partial current month is never mistaken for a fall in demand.
- **Temperature** monthly means require at least 20 valid days per station. The
  four-station average is used as a simple national proxy.
- **Year-on-year change** is the percentage change from the same month a year
  earlier. Correlating levels mostly captures shared seasonality, so the
  year-on-year correlation is the more relevant measure for nowcasting.

### First results

![Industrial production vs. electricity consumption](figures/ip_vs_electricity.png)

Pearson correlations, January 2015 to September 2026:

| Pair | Levels | Year-on-year |
|---|---|---|
| Industrial production vs. electricity consumption | 0.15 | 0.20 |
| Electricity consumption vs. mean temperature | -0.92 | -0.70 |

Total electricity consumption is a weak direct indicator of industrial output.
Temperature drives most of its variation through heating demand, and the
seasonal patterns differ: electricity use peaks in winter, while industrial
output dips in the July holiday month. In 2022 the energy crisis cut electricity
use while industrial output still grew. The next step is to remove the
temperature and calendar effects from electricity consumption and test whether
the remaining part tracks industrial output better.

Year-on-year correlation with temperature uses the change in degrees, not percent.

## Step 2: load-curve features

Total consumption mixes heating, households, services and industry. Step 2
tests whether parts of the hourly load curve carry a cleaner industrial signal.

| Feature | Definition |
|---|---|
| Night base load | Mean load 01:00 to 05:00 local time, when households and offices use little power |
| Daytime load | Mean load 08:00 to 18:00 local time |
| Total load | Mean load over the whole day |
| Workday gap | Workday minus weekend and public-holiday load in the same month |

Each daily series is temperature-adjusted with a regression on heating and
cooling degrees (four-station mean temperature), a workday flag and
calendar-month effects. The adjusted monthly feature is the mean residual as a
percentage of the average level.

Correlation of year-on-year changes with industrial production
(working-day adjusted):

| Feature | 2016–2019 | 2020–2021 | 2022–2024 | 2025– | All |
|---|---|---|---|---|---|
| Total load, adjusted | 0.24 | 0.74 | -0.23 | 0.51 | 0.24 |
| Night base load, adjusted | 0.20 | 0.70 | -0.33 | 0.46 | 0.19 |
| Daytime load, adjusted | 0.27 | 0.76 | -0.19 | 0.54 | 0.25 |

![Rolling correlation](figures/rolling_correlation.png)

Findings:

- **Night base load is not a better indicator.** It tracks industrial output
  slightly worse than total or daytime load in every period.
- **Temperature adjustment helps.** It raises the month-on-month correlation
  with seasonally adjusted output from about 0.1 to 0.35.
- **The workday gap carries no signal.** Workday and weekend load differ, but
  that difference does not move with industrial output.
- **The relationship depends on the period.** In normal years it is weak. In the
  COVID-19 shock, electricity use and output fell and recovered together. In the
  2022–2024 energy crisis the link turned negative, as high prices cut
  electricity use while output held up. Since 2025 it has recovered.

Results are in `data/feature_correlations.csv` and the monthly features in
`data/electricity_features_monthly.csv`.

## Step 3: electricity price

Fingrid does not publish the day-ahead (spot) price. The imbalance price is
used instead, because it equals the day-ahead Finland price in every hour
without balancing activations. In balancing hours it differs from the spot
price, so it is a proxy, not the spot price itself. It is used here only
through a 12-month average, where those hourly differences largely even out.
The series combines dataset 92 until
October 2021 and dataset 319 from November 2021, when the settlement model
changed.

A year-on-year price change does not explain the 2022 drop in electricity use.
The price *level* does, with a long lag: households and firms kept saving well
after the price peak. The adjustment therefore regresses temperature-adjusted
load on the trailing mean of the log price and a linear trend, and uses the
residual.

Correlation of year-on-year changes with industrial production, total load:

| Price window | 2016–2019 | 2020–2021 | 2022–2024 | 2025– | All |
|---|---|---|---|---|---|
| No price adjustment | 0.24 | 0.74 | -0.23 | 0.51 | 0.24 |
| 3 months | 0.19 | 0.78 | -0.07 | 0.66 | 0.36 |
| 6 months | 0.18 | 0.81 | 0.06 | 0.70 | 0.44 |
| 12 months | 0.14 | 0.83 | 0.39 | 0.76 | 0.58 |

![Price-adjusted electricity](figures/price_adjusted.png)

Findings:

- **The price adjustment repairs the energy-crisis period.** The correlation in
  2022–2024 rises from -0.23 to 0.39 and over the whole sample from 0.24 to 0.58.
- **The effect is long-lasting.** The longer the price window, the better the fit,
  which matches persistent saving and fixed-price retail contracts.
- **The implied price elasticity is small.** A doubling of the 12-month mean
  price lowers electricity use by about 4 %.
- **Normal years stay weak.** In 2016–2019 small changes in output are not
  visible in national electricity use.
- **Caveat.** The window was chosen in sample. All tested windows are reported in
  `data/price_adjustment_results.csv`, and the out-of-sample test belongs to the
  nowcasting step. With a 12-month window the comparison starts in December 2016.

## Step 4: a direct industry meter

Since August 2023, Fingrid Datahub publishes hourly electricity consumption by
user group (dataset 360). User group BE07 is industry (NACE B and C). It is
temperature-adjusted with the same daily regression as the total load and
compared with industrial production over the months where every series exists.

Correlation of year-on-year changes with industrial production,
August 2024 to September 2026 (26 months):

| Series | r |
|---|---|
| Industry user group, raw | 0.38 |
| Industry user group, temperature-adjusted | 0.29 |
| Total consumption, temperature-adjusted | 0.50 |
| Total consumption, temperature- and price-adjusted | 0.72 |

![Industry meter](figures/industry_meter.png)

Findings:

- **The direct meter does not beat the adjusted total yet.** It follows the
  direction of industrial output but with large errors.
- **It covers distribution networks only.** The largest energy-intensive plants
  are connected to the transmission grid and are missing from the data.
- **Factories also heat with electricity.** The industry group correlates
  strongly with temperature, and three years of data are too few for a reliable
  weather adjustment. The very cold start of 2026 shows up as false growth.
- **The number of industry accounting points changes.** It grew by 2 to 3 % a
  year until spring 2025 and then fell by about as much, which suggests
  reclassification between user groups.
- **The sample is short.** Twenty-six months of annual changes give a wide
  uncertainty band for any correlation. The meter becomes more useful as the
  history grows.

## Step 5: nowcasting model and out-of-sample test

Full-sample correlations flatter any indicator, so the model is tested in a
pseudo-real-time simulation. For every month from January 2019 to
September 2026 (93 months), the model is re-estimated using only the data that
existed at the time:

- **Right after month t ends**, electricity, temperature and price are known up
  to the end of month t and industrial production up to t-2.
- **About ten days later** the official figure for t-1 is published, so
  industrial production is known up to t-1. Both timings are evaluated.

The target is the annual change of industrial production (working-day
adjusted). The nowcasting model is a bridge regression on the last known annual
change and the electricity indicator. The daily temperature adjustment, the
price adjustment and the price window (3, 6, 9 or 12 months, chosen by the
in-sample fit) are all re-estimated at every vintage, so no future data leaks
into the test.

Out-of-sample results, January 2019 to September 2026:

| Model | RMSE, t-2 | vs. AR | p | RMSE, t-1 | vs. AR | p |
|---|---|---|---|---|---|---|
| Naive: last known value | 4.36 | 1.11 | | 3.78 | 1.07 | |
| Autoregressive benchmark (AR) | 3.91 | 1.00 | | 3.53 | 1.00 | |
| AR + raw electricity | 3.84 | 0.98 | 0.52 | 3.47 | 0.98 | 0.46 |
| AR + temperature-adjusted electricity | 3.80 | 0.97 | 0.44 | 3.49 | 0.99 | 0.68 |
| **AR + temperature- and price-adjusted electricity** | **3.58** | **0.91** | **0.03** | **3.38** | **0.96** | **0.19** |

RMSE is in percentage points. "vs. AR" is the RMSE relative to the
autoregressive benchmark. p is the Diebold–Mariano test against the benchmark,
with the Harvey–Leybourne–Newbold small-sample correction.

Annual changes are measured as log differences × 100 throughout. For values of
this size they are close to percentage changes: −10 log points equal about
−9.5 %.

**Robustness of the test.** Annual changes of consecutive months overlap, so
nowcast errors can be autocorrelated, which would make the standard
Diebold–Mariano p-value too small. With a Newey–West variance (4 lags) the
p-value against the benchmark is 0.034 for the main timing (0.026 without the
correction) and 0.19 for the later timing, so the conclusions do not change.
Both are in `data/nowcast_metrics.csv`.

![Nowcast backtest](figures/nowcast_backtest.png)

Findings:

- **Adjusted electricity improves the nowcast made right after the month ends.**
  The error falls by 9 % against the autoregressive benchmark and by 18 % against
  the naive benchmark. Both differences are statistically significant at the 5 %
  level.
- **The gain shrinks once the previous month is published.** With industrial
  production known to t-1 the benchmark is stronger, and the 4 % gain is not
  significant.
- **The gain is uneven.** By period, the error against the benchmark is 15 %
  smaller in 2019–2021 and 22 % smaller from 2025, but 3 % larger in 2022–2024.
- **Large shocks are still missed.** The model does not foresee the spring 2020
  collapse or the 2024 political strikes.
- **The nowcast is biased upwards and slow at turning points.** On average it
  was 0.8 percentage points too high, about as much as the benchmark (0.7), so
  the bias comes from the autoregressive part, not from electricity. It was too
  optimistic in the 2020 and 2023 downturns and too cautious in the 2022
  upswing.

Caveats:

- **The sign restriction was added after a first test run.** Before the 2022
  crisis, prices and electricity demand moved together with the business cycle,
  so an unrestricted real-time fit gave the price a positive effect and removed
  the cyclical signal. The final model drops the price term whenever its
  estimated effect is not negative. Without the restriction the model is no
  better than the benchmark. Both versions are reported in
  `data/nowcast_metrics.csv`, but the restricted result is somewhat optimistic
  because the choice was informed by the test.
- **The targets are revised figures.** The test uses the latest vintage of
  industrial production, not the first release that a real-time user would have
  seen.
- **Several models and periods were compared.** Individual p-values below 0.05
  should be read with that in mind.

### Latest nowcast and live track record

The model also produces nowcasts for months whose official figure is not out
yet. They are written to `data/nowcast_latest.csv` with an 80 % range from the
out-of-sample errors, and shown on the results page.

Every nowcast is also appended to `data/nowcast_history.csv`. Only the first
nowcast for each month and timing is kept, so the log records what the model
said before the official figure existed. Once the figure is published, the
results page shows it next to the nowcast and whether it fell within the 80 %
range.

## How to run

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
cp .env.example .env        # then add your own Fingrid API key to .env
python -m nowcast           # runs all fetch steps and the analysis
```

Each step can also be run alone:

```bash
python -m nowcast.fetch_statfin
python -m nowcast.fetch_fmi
python -m nowcast.fetch_fingrid
python -m nowcast.fetch_price
python -m nowcast.fetch_usergroup
python -m nowcast.analysis
python -m nowcast.features
python -m nowcast.price_effect
python -m nowcast.usergroup
python -m nowcast.model
python -m nowcast.report
```

`python -m nowcast.report` builds the results page `docs/index.html` from the
CSV files. Single interactive charts are also written to
`figures/ip_vs_electricity.html` and `figures/price_adjusted.html`.

A free Fingrid API key is available at [data.fingrid.fi](https://data.fingrid.fi).
The `.env` file is listed in `.gitignore` and is never committed.

`requirements-lock.txt` pins the exact package versions the pipeline was tested
with. The automatic update uses it.

## Automatic updates

The GitHub Actions workflow `.github/workflows/update.yml` runs every Monday and
can also be started by hand from the Actions tab. It fetches all data, re-runs
the analysis and the nowcast, rebuilds `docs/index.html` and commits the
changes. A run takes roughly 10 to 15 minutes, mostly waiting for the Fingrid
API rate limit. If any step fails, nothing is committed and the published page
stays as it was.

One-time setup on GitHub:

1. **Add the API key as a secret.** Settings, Secrets and variables, Actions,
   New repository secret. Name it `FINGRID_API_KEY`.
2. **Allow the workflow to push.** Settings, Actions, General, Workflow
   permissions: Read and write permissions.
3. **Publish the page.** Settings, Pages, Deploy from a branch, `main`,
   folder `/docs`.
4. **Test it.** Actions, Update nowcast, Run workflow.

GitHub pauses scheduled workflows in repositories with no activity for 60 days.
The weekly commits keep the repository active, but if a run fails for longer,
re-enable the workflow from the Actions tab.

## Data licences

All source data is published under the Creative Commons Attribution 4.0 licence (CC BY 4.0).

- Statistics Finland: Volume index of industrial output.
- Fingrid Oyj: Electricity consumption in Finland, Fingrid Open Data.
- Finnish Meteorological Institute: Weather observations, FMI open data.

## Roadmap

1. Data collection and correlation analysis. Done.
2. Load-curve features with temperature and calendar adjustment. Done.
3. Electricity price as an explanatory variable. Done.
4. Direct industry meter from Datahub user groups. Done.
5. Nowcasting model and out-of-sample evaluation. Done.
6. Evaluation against first-release figures, and more fast indicators.
