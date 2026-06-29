import pandas as pd
import numpy as np
import os

np.random.seed(123)

dates = pd.date_range('2022-01-01', '2024-12-31', freq='MS')
n = len(dates)

trend = np.linspace(100000, 130000, n)
seasonal = 8000 * np.sin(np.linspace(0, 6 * np.pi, n)) + 5000 * np.cos(np.linspace(0, 12 * np.pi, n))
noise = np.random.normal(0, 3000, n)

# December/January boost
dec_jan_boost = np.array([12000 if m in [12, 1] else 0 for m in dates.month])

revenue = trend + seasonal + noise + dec_jan_boost

df = pd.DataFrame({'date': dates, 'revenue': np.round(revenue, 2)})
os.makedirs('data', exist_ok=True)
df.to_csv('data/monthly_revenue.csv', index=False)
print(f"Generated {len(df)} months -> data/monthly_revenue.csv")
