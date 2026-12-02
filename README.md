# Monetary Policy and Credit Risk

An econometric analysis of how monetary policy and macroeconomic conditions relate to commercial bank loan delinquency rates in the United States.

This project tests whether unemployment, the federal funds rate, and inflation improve one-quarter-ahead delinquency forecasts beyond simple benchmarks.

## Data

The research dataset combines quarterly observations from FRED.

| Variable | FRED series |
|---|---|
| Commercial bank loan delinquency rate | DRALACBS |
| Federal funds rate | FEDFUNDS |
| Unemployment rate | UNRATE |
| Consumer Price Index, used to calculate year-over-year inflation | CPIAUCSL |

The processed dataset contains 162 quarterly observations, covering 1986 Q1 through 2026 Q2. Forecast errors are reported in percentage points.

## Models

- **Naïve persistence** predicts that delinquency will equal its previous-quarter value.
- **AR(1)** estimates delinquency using its previous-quarter value and an intercept.
- **Macroeconomic regression** adds lagged unemployment, the federal funds rate, and inflation to the AR(1) specification.

The lag experiment moves unemployment and the federal funds rate back together from one to four quarters. Delinquency and inflation remain lagged by one quarter in every macro specification.

Each forecast uses the observed lagged inputs for its target quarter. The fitted coefficients remain fixed throughout each evaluation period.

## Evaluation Approach

After creating the one-quarter lags, the data are split chronologically.

| Partition | Observations | Purpose |
|---|---:|---|
| Development training | 102 | Estimate candidate models |
| Validation | 26 | Compare lag specifications |
| Test | 33 | Compare performance in the later period |

The development training period ends in 2011 Q3. Validation runs from 2011 Q4 through 2018 Q1, followed by the test period from 2018 Q2 through 2026 Q2.

Creating longer lags removes three additional early observations. All fitted models in the lag comparison therefore use the same 99 development training observations. For the later test comparison, AR(1) and the four-quarter macro model are fitted on the same 125 observations from the combined development training and validation periods.

Mean absolute error (MAE) is the main comparison metric. Lower values indicate more accurate forecasts.

## Validation Results

| Model | Validation MAE |
|---|---:|
| Naïve persistence | 0.1523 |
| AR(1) | 0.1647 |
| Macro with one-quarter unemployment and interest-rate lags | 0.2706 |
| Macro with two-quarter lags | 0.2648 |
| Macro with three-quarter lags | 0.2005 |
| Macro with four-quarter lags | **0.1424** |

The four-quarter macro model reduced MAE by approximately 6.5% relative to naïve persistence.

A quarter-by-quarter sensitivity check showed that this advantage was concentrated.

- The four-quarter model beat naïve persistence in 12 of 26 validation quarters.
- Its largest improvement occurred in 2012 Q4, when its absolute error was 0.2374 percentage points smaller.
- Excluding that quarter reduced its average advantage to approximately 0.0008 percentage points.

## Test Results

The four-quarter specification was then evaluated on the later 33 test quarters.

| Model | Test MAE |
|---|---:|
| AR(1) | **0.0381** |
| Naïve persistence | 0.0388 |
| Four-quarter macro model | 0.2009 |

![Actual delinquency rates compared with AR(1) and four-quarter macro forecasts](outputs/figures/test_forecast_comparison.png)

AR(1) closely tracks actual delinquency during the test period. The four-quarter macro model produces a pronounced downward forecast error in 2021 and overpredicts delinquency during much of the surrounding period.

[View quarterly forecasts and absolute errors](outputs/test_forecast_results.csv)

AR(1) had the lowest test MAE, with naïve persistence close behind. The four-quarter macro model's validation advantage failed to carry into the later period.

The original one-quarter macro model, fitted on 128 training observations, produced a test MAE of 0.0914 and RMSE of 0.1706. Its training sample differs from the 125-observation comparison above.

## Pandemic Sensitivity Analysis

For the original one-quarter macro model, 2020 Q3 and Q4 accounted for 82.70% of total squared test error.

Excluding those two quarters lowered its MAE to 0.0592. Naïve persistence achieved an MAE of 0.0394 over the same remaining quarters.

## Interpretation and Limitations

The tested macroeconomic specifications increased forecast error relative to simple benchmarks in the test period. The four-quarter model's validation result also depended heavily on one quarter.

These findings describe forecast performance for the selected variables, specifications, and evaluation periods. The regressions estimate predictive associations and cannot establish causal effects of monetary policy.

Additional limitations include the following.

- The original model's test results were examined before the longer-lag experiment. The later comparison is exploratory and has been informed by prior inspection of the test period.
- Observations are aligned by quarter without reconstructing historical release dates or data vintages. Reported accuracy may differ from performance using information available in real time.
- The evaluation uses one chronological split. Performance may differ across other periods.
- The original regression reports conventional OLS standard errors. Its low Durbin–Watson statistic suggests residual serial correlation, which limits interpretation of those reported significance tests.

## Project Structure

| Path | Contents |
|---|---|
| `data/raw/` | Source data |
| `data/processed/` | Combined quarterly research dataset |
| `src/explore_data.py` | Data exploration |
| `src/analyze_data.py` | Descriptive analysis and figures |
| `src/model_baseline.py` | AR(1) baseline |
| `src/model_macro.py` | Macro models, benchmarks, and sensitivity checks |
| `outputs/figures/` | Generated charts |

## Reproduce the Analysis

Run these commands from the repository root. The analysis was verified using Python 3.14.3.

Create and activate a virtual environment, then install dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The repository includes the raw quarterly CSVs used for the reported results. Create the output folders and rebuild the research dataset.

```bash
mkdir -p data/processed outputs/figures
python src/explore_data.py
```

Generate the descriptive analysis and run both model scripts.

```bash
python src/analyze_data.py
python src/model_baseline.py
python src/model_macro.py
```

The macro model script saves the forecast comparison chart and exports 33 quarters of forecasts and absolute errors to `outputs/test_forecast_results.csv`.

## Tools

Python, pandas, NumPy, statsmodels, Matplotlib, and seaborn.

## License

MIT. See `LICENSE`.