#main.py
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
print(os.getcwd())
#Stats models
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.api as sm


#custome made functions
from data_cleaning import clean_and_reindex_data
from plot import  single_line_chat
from stationarity import test_cointegration
from backtest import MeanReversionStrategy
from ar_selection import analyze_ar_and_compute_halflife


#load dataset
path = "data\AXISBANK_01-2025_12-2024.csv"
# path = "data\RELIANCE_01-2025_12-2024.csv"
# path = "data\HDFCBANK_01-2025_12-2024.csv"
df = pd.read_csv(path)

# df
#Resample Data
# window_size = "75Min"
window_size = "D" 
df_clean = clean_and_reindex_data(df, window_size=window_size)

df_clean
# df_clean.isnull().sum()
#Visualize the required column
# single_line_chat(df_clean, 'spread_clean', 'spread', 'current_expiry', 'Daily Close Price')
# df_clean.columns

# #Histogram of spread
# sns.histplot(df_clean['spread_clean'].dropna(), bins=50, kde=True)


curr_exp_list = df_clean['current_expiry'].unique()
results = test_cointegration(df_clean['current_close'], df_clean['next_close'], 'current', 'next', ce_list=curr_exp_list)

ar = analyze_ar_and_compute_halflife(results['residuals'])

# ar.keys()
# ar['half_life']
# results.keys()

combined_index = pd.DatetimeIndex(sorted(set(df_clean.index)))


zscore = results['zscore']
zscore_reindex = zscore.reindex(combined_index)

residual = results['residuals']
residual_reindex = residual.reindex(combined_index)

df_clean['zscore'] = zscore_reindex
df_clean['residual'] = residual_reindex

df_clean['date'] = pd.to_datetime(df_clean['date'], format = '%Y-%m-%d')
df_clean['dte'] = (df_clean['current_expiry'] - df_clean['date']).dt.days

plt.figure(figsize=(15,6))
plt.plot(df_clean.index, df_clean['zscore'], color='blue')
plt.axhline(0, color='k', linestyle='--')
plt.axhline(2, color='r', linestyle='--')
plt.axhline(-2, color='r', linestyle='--')
plt.axhline(0.5, color='g', linestyle='--')
plt.axhline(-0.5, color='g', linestyle='--')
# for exp in curr_exp_list:
#     plt.axvline(pd.to_datetime(exp), color='gray', linestyle='--')
plt.title("Spread z-score (mean=0, std=1)")
plt.tight_layout()
plt.show()


# df_clean.isnull().sum()


# Run pipeline for Backtesting
strategy = MeanReversionStrategy(entry_z=2.0, exit_z=0.5)
strategy.set_dataframe(df_clean)
trades = strategy.generate_signals()
trades = strategy.backtest()

trades['equity'].plot()

plt.figure(figsize=(12,6))
plt.plot(trades['date'], trades['equity'])
plt.title('Equity curve')
plt.legend()
plt.tight_layout()
plt.show()
# trades.isnull().sum()


signals = trades.dropna(subset=['signal'])
#Drop those trade which did counter or booked profit or loss
# signals = signals[signals.groupby('trade_mark')['trade_mark'].transform('count') == 2]
def entry_exit_same_expiry(group):
    entries = group[group['signal'].isin([1, -1])]
    exits = group[group['signal'] == 0]

    # Require exactly 2 rows (1 entry + 1 exit)
    ##Drop those trade which did counter or booked profit or loss
    if len(group) != 2:
        return False

    #Required at least one entry and one exit
    if entries.empty or exits.empty:
        return False
    
    return entries['current_expiry'].iloc[0] == exits['current_expiry'].iloc[0]

filtered = signals.groupby('trade_mark').filter(entry_exit_same_expiry)

valid_trades = pd.merge(df_clean, filtered[['signal', 'trade_mark']], how='left', left_index=True, right_index=True)

combined_index = pd.DatetimeIndex(sorted(set(df_clean.index)))

valid_trades = filtered.reindex(combined_index)
valid_trades.isnull().sum()

df_clean

single_line_chat(df_clean, 'current_close', 'current', 'current_expiry', 'Daily Close Price')

plt.figure(figsize=(15,6))
plt.plot(df_clean.index, df_clean['current_close'], label='time series 1', color='blue')
plt.plot(df_clean.index, df_clean['next_close'], label='time series 2', color='red' )
plt.legend()
plt.tight_layout()

