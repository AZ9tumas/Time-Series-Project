import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Test first a few datasets to find the one crashing
data_dir = 'data'
if os.path.exists(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    for file in files:
        try:
            print(f"Testing {file}...")
            # Load same way app.py loads
            data = pd.read_csv(os.path.join(data_dir, file))
            # Set Date index if available
            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])
                data.set_index('Date', inplace=True)
            
            clean_data = data['Open'].ffill().bfill()
            decomp_period = min(30, max(2, len(clean_data) // 2))
            
            result = seasonal_decompose(clean_data, model='additive', period=decomp_period)
            fig = result.plot()
            plt.close(fig)
            print(f"  OK for {file}")
        except Exception as e:
            print(f"  FAIL for {file}: {e}")
