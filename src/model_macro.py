import numpy as np
import pandas as pd
import statsmodels.api as sm


#Load the quarterly research dataset.
df = pd.read_csv(
    "data/processed/monetary_credit_risk.csv",
    parse_dates=["observation_date"],
)
df = df.sort_values("observation_date")

#Create the one-quarter lags used by the original macro model.
variables = [
    "delinquency_rate",
    "unemployment_rate",
    "fed_funds_rate",
    "inflation_yoy",
]

for variable in variables:
    df[f"{variable}_lag1"] = df[variable].shift(1)

predictors = [f"{variable}_lag1" for variable in variables]

#Create longer lags for unemployment and the federal funds rate.
lag_columns = []
for variable in ("unemployment_rate", "fed_funds_rate"):
    for lag in (2, 3, 4):
        column = f"{variable}_lag{lag}"
        df[column] = df[variable].shift(lag)
        lag_columns.append(column)

#Use the one-quarter lags to preserve the original split dates.
df = df.dropna(subset=predictors).copy()
split_index = int(len(df) * 0.80)
train = df.iloc[:split_index]
test = df.iloc[split_index:]

validation_index = int(len(train) * 0.80)
development_train = train.iloc[:validation_index]
validation = train.iloc[validation_index:]

print("\n--- Development Data Split ---")
print(f"Training observations: {len(development_train)}")
print(f"Validation observations: {len(validation)}")
print(f"Final test observations: {len(test)}")
print(f"Training ends: {development_train['observation_date'].max().date()}")
print(f"Validation begins: {validation['observation_date'].min().date()}")

#Fit the original one-quarter macro model and evaluate its test forecasts.
X_train = sm.add_constant(train[predictors], has_constant="add")
y_train = train["delinquency_rate"]
model = sm.OLS(y_train, X_train).fit()

X_test = sm.add_constant(test[predictors], has_constant="add")
predictions = model.predict(X_test)
errors = test["delinquency_rate"] - predictions

mae = errors.abs().mean()
rmse = np.sqrt((errors ** 2).mean())

print("\n--- Macroeconomic Regression ---")
print(model.summary())

print("\n--- Out-of-Sample Forecast Evaluation ---")
print(f"Training observations: {len(train)}")
print(f"Testing observations: {len(test)}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

#Compare against the test MAE reported by model_baseline.py.
baseline_mae = 0.0381
improvement = (baseline_mae - mae) / baseline_mae * 100
print(f"Improvement over AR(1): {improvement:.2f}%")

#Compare the largest macro forecast errors with naïve persistence.
results = test[
    ["observation_date", "delinquency_rate", "unemployment_rate_lag1"]
].copy()

results["predicted_delinquency"] = predictions
results["absolute_error"] = errors.abs()
results["naive_prediction"] = test["delinquency_rate_lag1"]
results["naive_absolute_error"] = (
    results["delinquency_rate"] - results["naive_prediction"]
).abs()

print("\n--- Eight Largest Macroeconomic Forecast Errors ---")
print(
    results.nlargest(8, "absolute_error").to_string(
        index=False,
        float_format="%.3f",
    )
)

#Measure how much two pandemic quarters contributed to test errors.
pandemic_dates = pd.to_datetime(["2020-07-01", "2020-10-01"])
pandemic_mask = results["observation_date"].isin(pandemic_dates)
remaining_quarters = results.loc[~pandemic_mask]

squared_errors = results["absolute_error"] ** 2
pandemic_share = (
    100 * squared_errors.loc[pandemic_mask].sum() / squared_errors.sum()
)

print("\n--- Pandemic Sensitivity Analysis ---")
print(f"Excluded quarters: {pandemic_mask.sum()}")
print(f"Remaining quarters: {len(remaining_quarters)}")
print(
    f"Macro MAE excluding pandemic quarters: "
    f"{remaining_quarters['absolute_error'].mean():.4f}"
)
print(
    f"Naive MAE excluding pandemic quarters: "
    f"{remaining_quarters['naive_absolute_error'].mean():.4f}"
)
print(f"Pandemic share of total squared error: {pandemic_share:.2f}%")

#Fit all validation models on the same development training rows.
lag_comparison_train = development_train.dropna(subset=lag_columns)


def calculate_validation_mae(model_predictors):
    X_dev = sm.add_constant(
        lag_comparison_train[model_predictors],
        has_constant="add",
    )
    y_dev = lag_comparison_train["delinquency_rate"]
    validation_model = sm.OLS(y_dev, X_dev).fit()

    X_val = sm.add_constant(
        validation[model_predictors],
        has_constant="add",
    )
    predictions_val = validation_model.predict(X_val)

    return (validation["delinquency_rate"] - predictions_val).abs().mean()


naive_validation_mae = (
    validation["delinquency_rate"] - validation["delinquency_rate_lag1"]
).abs().mean()

ar1_validation_mae = calculate_validation_mae(["delinquency_rate_lag1"])

print("\n--- Macro Lag Comparison on Validation Data ---")
print(f"Training observations per fitted model: {len(lag_comparison_train)}")
print(f"Validation observations: {len(validation)}")
print(f"Naive validation MAE: {naive_validation_mae:.4f}")
print(f"AR(1) validation MAE: {ar1_validation_mae:.4f}")

for lag in (1, 2, 3, 4):
    lagged_predictors = [
        "delinquency_rate_lag1",
        f"unemployment_rate_lag{lag}",
        f"fed_funds_rate_lag{lag}",
        "inflation_yoy_lag1",
    ]
    validation_mae = calculate_validation_mae(lagged_predictors)
    print(f"Lag {lag} macro validation MAE: {validation_mae:.4f}")

#Compare the four-quarter model with the naive forecast quarter by quarter.
lag4_predictors = [
    "delinquency_rate_lag1",
    "unemployment_rate_lag4",
    "fed_funds_rate_lag4",
    "inflation_yoy_lag1",
]

X_dev_lag4 = sm.add_constant(
    lag_comparison_train[lag4_predictors], has_constant="add"
)
lag4_model = sm.OLS(
    lag_comparison_train["delinquency_rate"], X_dev_lag4
).fit()

X_val_lag4 = sm.add_constant(validation[lag4_predictors], has_constant="add")
lag4_predictions = lag4_model.predict(X_val_lag4)

actual_validation = validation["delinquency_rate"]
naive_errors = (actual_validation - validation["delinquency_rate_lag1"]).abs()
lag4_errors = (actual_validation - lag4_predictions).abs()

#Positive values mean the four-quarter forecast was closer.
error_reduction = naive_errors - lag4_errors
biggest_win = error_reduction.idxmax()
biggest_win_date = validation.loc[biggest_win, "observation_date"].date()
average_without_biggest_win = error_reduction.drop(biggest_win).mean()

print("\n--- For-Quarter Model Check ---")
print(f"Quarters it beat naive: {(error_reduction > 0).sum()} of {len(validation)}")
print(f"Biggest win: {biggest_win_date} ({error_reduction.max():.4f} pp")
print(f"Average improvement without that quarter: {average_without_biggest_win:.4f} pp")

# Evaluate the chosen four-quarter model on the later test period.
final_train = train.dropna(subset=lag4_predictors)

print("\n--- Test Period Model Comparison ---")
print(f"Training obserations per fitted model: {len(final_train)}")
print(f"Testing observations: {len(test)}")

naive_test_errors = (
    test["delinquency_rate"] - test["delinquency_rate_lag1"]
)
print(f"Naive test MAE: {naive_test_errors.abs().mean():.4f}")

test_models = {
    "AR(1)": ["delinquency_rate_lag1"],
    "four-quarter macro": lag4_predictors,
}

for model_name, model_predictors in test_models.items():
    X_final_train = sm.add_constant(
        final_train[model_predictors],
        has_constant="add",
    )
    final_model = sm.OLS(
        final_train["delinquency_rate"],
        X_final_train,
    ).fit()

    X_final_test = sm.add_constant(
        test[model_predictors],
        has_constant="add",
    )
    test_predictions = final_model.predict(X_final_test)
    test_errors = test["delinquency_rate"] - test_predictions

    print(f"{model_name} test MAE: {test_errors.abs().mean():.4f}")

# Plot ctual delinquency and the two fitted models' test forecasts.
from pathlib import Path

import matplotlib.pyplot as plt

forecast_series = {}

for model_name, model_predictors in test_models.items():
    X_chart_train = sm.add_constant(
        final_train[model_predictors],
        has_constant="add",
    )
    chart_model = sm.OLS(
        final_train["delinquency_rate"],
        X_chart_train,
    ).fit()

    X_chart_test = sm.add_constant(
        test[model_predictors],
        has_constant="add",
    )
    forecast_series[model_name] = chart_model.predict(X_chart_test)

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    test["observation_date"],
    test["delinquency_rate"],
    label="Actual delinquency",
    color="#222222",
    linewidth=2.5,
)

for model_name, forecasts in forecast_series.items():
    ax.plot(
        test["observation_date"],
        forecasts,
        label=model_name,
        linestyle="--",
        linewidth=1.8,
    )

ax.set_title("Commercial Bank Loan Delinquency - Test Period")
ax.set_xlabel("Year")
ax.set_ylabel("Delinquency rate (%)")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

figure_path = Path("outputs/figures/test_forecast_comparison.png")
figure_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_path, dpi=300)
plt.close(fig)

print(f"\nForecast comparison chart saved to {figure_path}")

# Save the quarterly test forecasts and absolute errors.
forecast_results = test[
    ["observation_date", "delinquency_rate"]
].copy()

forecast_results["naive_forecast"] = test["delinquency_rate_lag1"]
forecast_results["ar1_forecast"] = forecast_series["AR(1)"]
forecast_results["macro_lag4_forecast"] = forecast_series["four-quarter macro"]

for forecast_column in (
    "naive_forecast",
    "ar1_forecast",
    "macro_lag4_forecast",
):
    forecast_results[f"{forecast_column}_absolute_error"] = (
        forecast_results["delinquency_rate"]
        - forecast_results[forecast_column]
    ).abs()

csv_path = Path("outputs/test_forecast_results.csv")
csv_path.parent.mkdir(parents=True, exist_ok=True)

forecast_results.to_csv(
    csv_path,
    index=False,
    date_format="%Y-%m-%d",
)

print(f"\nQuarterly forecast results saved to {csv_path}")
print(f"Quarters exported: {len(forecast_results)}")