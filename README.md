# Predicting Staff Availability for Airport Screening Operations

**Forecasting how many airport screening officers will be absent 1 to 2 days ahead, comparing gradient boosted trees with a naive baseline on simulated staffing data.**

Solo project for Georgia Tech ISYE 6740 (Computational Data Analysis), 2025.

![Absences, actual vs predicted on the test window](assets/actual_vs_predicted.png)

## Problem

Airport security checkpoints need fixed minimum staffing, but officers call in sick, take emergency leave, or do not show up. Managers then scramble for coverage, pay overtime, or run lanes understaffed. The goal is to forecast the daily absentee count (officers scheduled minus officers who reported) so managers can plan floaters or overtime ahead of time.

## Data

**The data is simulated, not real airport data.** Because real data is confidential, a simulated day-level dataset was designed to mimic Toronto Pearson International Airport screening operations from April 1 to June 30, 2025 (91 days). Variables: officers scheduled, officers reported, absences, day of week, weather (clear, rain, snow, fog, wind, storm), workload level, and a holiday flag. Engineered features: previous-day absences (lag 1), 7-day rolling mean of absences, weekend flag, and day of year.

## Method

- Chronological split: the last 21 days are the test window, everything before is used for training and tuning.
- Baseline: the historical mean of absences in the training period.
- Model: XGBoost gradient boosted trees, tuned with grid search and 5-fold `TimeSeriesSplit` cross-validation to avoid look-ahead bias.
- Metrics: RMSE and MAE on the absentee count.

## Key results

Test window of the last 21 days, on simulated data:

| Model | RMSE | MAE | % change in RMSE vs baseline |
| --- | --- | --- | --- |
| Historical mean baseline | 3.273 | 2.767 | |
| Gradient boosted trees (XGBoost) | 3.245 | 2.841 | +0.9% |

**XGBoost roughly matched the naive baseline, with a small gain.** Its RMSE was 0.9% lower than the baseline's, while its MAE was slightly higher (2.841 vs 2.767). With only about 90 days of simulated data, the more complex model did not clearly beat simply predicting the historical mean.

Top features by gain in the notebook run: weather_Snow, workload_Low, is_weekend, day_of_week_Monday, officers_scheduled.

![Top feature importances](assets/feature_importance.png)

## Limitations

- Simulated data limits external validity.
- Three months is a short horizon, so seasonality such as flu season and winter storms is underrepresented.
- Day-level aggregation hides variation between shifts.

## Tech stack

Python, XGBoost, scikit-learn, pandas, NumPy, Matplotlib, Jupyter

## Repository structure

```
notebooks/staffing_forecast.ipynb   Data simulation, baseline, tuned XGBoost, plots
assets/                             Figures from the notebook
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/staffing_forecast.ipynb
```

The notebook generates the simulated data itself, so no data download is needed.
