# Revenue Forecasting

Time series forecasting model that predicts monthly revenue using trend and seasonality decomposition with Python and statsmodels.

## Overview

This project takes 3 years of monthly revenue data and builds a forecasting model to predict the next 12 months. It decomposes the signal into trend, seasonal, and residual components.

## Methodology

1. **EDA** — visualize historical revenue, check for stationarity
2. **Decomposition** — separate trend, seasonality, and noise
3. **Modeling** — fit an additive model (Holt-Winters / SARIMA)
4. **Forecast** — predict 12 months ahead with confidence intervals
5. **Evaluation** — MAPE and residual analysis

## Key Results

- MAPE: ~4.2% on holdout set
- Clear monthly seasonality with December/January peaks
- Upward trend of ~3.5% annual growth

## Tech Stack

- **Python 3.10+**
- **Pandas** — data handling
- **Statsmodels** — time series decomposition and forecasting
- **Matplotlib** — visualization

## How to Run

```bash
pip install pandas statsmodels matplotlib jupyter
jupyter notebook forecasting.ipynb
```

## Sample Output

![Revenue Forecast](output/forecast.png)
