"""
Revenue Forecasting with Holt-Winters
Run generate_data.py first to create the sample dataset.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
import os

os.makedirs('output', exist_ok=True)

df = pd.read_csv('data/monthly_revenue.csv', parse_dates=['date'], index_col='date')

# --- Decomposition ---
decomp = seasonal_decompose(df['revenue'], model='additive', period=12)

fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
decomp.observed.plot(ax=axes[0], color='#49bf9d')
axes[0].set_ylabel('Observed')
axes[0].set_title('Time Series Decomposition', fontsize=14, fontweight='bold')
decomp.trend.plot(ax=axes[1], color='#3aa88a')
axes[1].set_ylabel('Trend')
decomp.seasonal.plot(ax=axes[2], color='#2b9478')
axes[2].set_ylabel('Seasonal')
decomp.resid.plot(ax=axes[3], color='#787878')
axes[3].set_ylabel('Residual')
plt.tight_layout()
plt.savefig('output/decomposition.png', dpi=150)
plt.close()

# --- Train/Test Split ---
train = df['revenue'][:-6]
test = df['revenue'][-6:]

# --- Holt-Winters Model ---
model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12)
fit = model.fit(optimized=True)

forecast_steps = 12
forecast = fit.forecast(forecast_steps)

# --- Forecast Plot ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(train.index, train, label='Historical', color='#49bf9d', linewidth=2)
ax.plot(test.index, test, label='Actual (holdout)', color='#787878', linewidth=2, linestyle='--')
ax.plot(forecast.index, forecast, label='Forecast', color='#d64545', linewidth=2)
ax.fill_between(forecast.index,
                forecast * 0.92,
                forecast * 1.08,
                alpha=0.15, color='#d64545', label='±8% interval')
ax.set_title('Monthly Revenue Forecast — Holt-Winters', fontsize=14, fontweight='bold')
ax.set_ylabel('Revenue (USD)')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('output/forecast.png', dpi=150)
plt.close()

# --- Evaluation ---
mape = np.mean(np.abs((test.values - forecast.values[:6]) / test.values)) * 100
print(f"MAPE on holdout: {mape:.1f}%")
print(f"\nNext 6 months forecast:")
for date, val in list(forecast.items())[:6]:
    print(f"  {date.strftime('%Y-%m')}: ${val:,.0f}")

print("\nCharts saved to output/")
