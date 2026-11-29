# Exploring US Travel Behavior with Econometric Analysis

Companion code for the Medium article
[Exploring US Travel Behavior with Econometric Analysis](https://medium.com/@kyle-t-jones/exploring-us-travel-behavior-with-econometric-analysis-61967b7833ea)
(published 2025-11-10). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Monthly U.S. data from the Bureau of Transportation Statistics (January 2018 to August 2025,
70 complete months) test whether gasoline prices drive vehicle miles traveled:

- **Naive regression**: miles on gas price alone gives a positive, implausible slope
  (omitted-variable bias from shared economic growth).
- **Controlled model**: a log-log model with unemployment and month fixed effects. The gas price
  elasticity is small; each percentage point of unemployment lowers miles traveled by about 2.5%.
- **Adding GDP**: GDP adds no explanatory power; the unemployment effect is unchanged.
- **COVID disruption**: a COVID dummy and price interaction, a quadratic spline around March 2020,
  a regression discontinuity at the onset and a Chow test for a structural break.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m travel_behavior        # fit every model, write figures/ and output.log
uv run pytest -q
```

Options (defaults are the article's values): `--data`, `--start-month`, `--end-month`,
`--covid-onset`, `--cov-type` (statsmodels covariance, e.g. `HC1` for heteroskedasticity-robust
errors), `--rd-order`, `--figures-dir`, `--tables-dir`, `--output-log`. Settings live in
`src/travel_behavior/config.py`.

`uv run python -m travel_behavior.fetch` downloads the current BTS file to `data/` and reports
whether it equals the bundled snapshot.

## Article section to code

| Article section | Code |
|---|---|
| The Data | `data.load_data`, `data.clean_numeric`, `data.parse_bts_dates`, `data.convert_unemployment_to_percent` |
| Methodology (features) | `data.create_features` |
| Results (Model 1) | `models.fit_naive_model` |
| The Controlled Model | `models.fit_controlled_model` |
| Adding GDP | `models.fit_gdp_model` |
| The COVID Disruption | `models.fit_covid_model`, `models.fit_spline_model`, `models.estimate_covid_discontinuity`, `models.run_chow_test` |
| Figures | `plotting.create_figures` |
| Summary tables | `reporting.export_results` (written to `outputs/`) |
| Full pipeline | `cli.run_analysis` |

## Data

[`data/Monthly_Transportation_Statistics_20261129.csv`](data/) is the BTS
[Monthly Transportation Statistics](https://data.bts.gov/Research-and-Statistics/Monthly-Transportation-Statistics/crem-w557)
dataset downloaded on 2026-11-29 (U.S. Government work, public domain; 554 KB; SHA-256
`3f3306e86b3473fb31453074c5aa1cf96a9a188deafc8e14c44b5e703b4535c8`). The analysis uses four
columns: Highway Vehicle Miles Traveled - All Systems, Highway Fuel Price - Regular Gasoline,
Unemployment Rate - Seasonally Adjusted, and Real Gross Domestic Product - Seasonally Adjusted
(quarterly, forward-filled to monthly).

The sample is limited to January 2018 through August 2025, the article's window. Vehicle miles
are missing in this file from March 2022 through December 2023, which leaves 70 complete months.
The current file stores unemployment as a fraction (0.04); `load_data` converts it to percent.
`load_data` assigns the forward-filled GDP back to the frame (`df[GDP] = df[GDP].ffill()`), so
months between quarterly GDP releases stay in the sample; the published listing's
`df['GDP'].ffill()` line leaves the column unchanged, which keeps only GDP release months.

## Results

`uv run python -m travel_behavior` writes every reported line to [`output.log`](output.log).
Standard errors are the OLS defaults (`nonrobust`), as in the article's code.

| Quantity | Article | This code (2026-11-29 data) |
|---|---|---|
| Observations | 70 | 70 |
| Naive: gas price coefficient, R² | 2.96e10, 0.291 | 3.04e10, 0.303 |
| Controlled: gas elasticity (p) | +0.092 (0.028) | +0.102 (0.015) |
| Controlled: unemployment (p) | -0.025 (< 0.001) | -0.0248 (1.3e-10) |
| Controlled: R² | 0.867 | 0.868 |
| GDP model: gas elasticity (p) | +0.073 (0.235) | +0.068 (0.265) |
| GDP model: GDP elasticity (p) | +0.052 (0.671) | +0.091 (0.441) |
| GDP model: unemployment (p) | -0.025 (< 0.001) | -0.0255 (2.2e-10) |
| COVID dummy (p) | -21.5% (0.086) | -21.5% (0.086) |
| Regression discontinuity jump in log miles | -9.7% | -0.098 |
| Chow test | F = 5.43, p < 0.01 | F = 5.06, p = 0.009 |

BTS revises past months, so the bundled download gives slightly different estimates from the
file the article used (downloaded 2025-11-10). The conclusions are the same: the gas price effect
is small and not significant once GDP enters, and unemployment is the stable, significant driver.

The regression discontinuity fits a quadratic in months from March 2020 on each side of the onset
(`--rd-order`); the Chow test regresses log miles on log gas price with the break at March 2020.
These two specifications are not in the article's code listing.

### Figures

Generated by the CLI:

- [`figures/fig1_gas_vs_miles.png`](figures/fig1_gas_vs_miles.png)
- [`figures/fig2_time_series_covid.png`](figures/fig2_time_series_covid.png)
- [`figures/fig3_unemployment_vs_miles.png`](figures/fig3_unemployment_vs_miles.png)

Archive copies of the images in the published post: `figures/*-published.png`. They show the
same data with different titles and legend labels.

## Layout

```
article.md               the post as published
src/travel_behavior/     config.py, data.py, models.py, plotting.py, reporting.py,
                         cli.py (python -m travel_behavior), fetch.py
data/                    bundled BTS download
figures/                 figures from the CLI and archive copies of the published images
tests/                   synthetic BTS-layout fixtures, model, CLI and article-parity tests
output.log               results of the last CLI run
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk.
Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).
