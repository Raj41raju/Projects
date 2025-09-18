import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt 
import seaborn as sns  

def clean_and_reindex_data(data :pd.DataFrame, window_size :str = "D"):

    print(f"📲Data Cleaning reindexing and Resampling Started..")
    """
    Parameters:

    data:
        DataFrame
    window_size:
        string: for Daily: "D", Hourly: "1H", 5Min: "5Min"

        
    Return:

    DataFrame:
        with clean and reinded and resample with columns
        ['current_expiry', 'next_expiry', 'current_close', 'next_close',
       'spread_clean', 'date', 'time']
    """

    #read data
    # window_size = "D"
    # path = "data\AXISBANK_01-2025_12-2024.csv"
    # data = pd.read_csv(path)
    # data.columns
    if data.empty:
        raise ValueError("❌The provided CSV file is empty.")
    if data.columns.to_list() != ['date_timestamp', 'current_expiry', 'next_expiry', 'current_close',
                                'next_close', 'symbol', 'close_diff', 'month', 'year', 'month_year']:
        raise ValueError("❌The CSV file does not have the expected columns. \n" \
                        "Expected columns are: ['date_timestamp', 'current_expiry', 'next_expiry', " \
                        "'current_close', 'next_close', 'symbol', 'close_diff', 'month', 'year', 'month_year']")
    print("✅Data loaded successfully with expected columns.")

    # minimize repeated conversions — only convert if necessary
    if not pd.api.types.is_datetime64_any_dtype(data['date_timestamp']):
        data['date_timestamp'] = pd.to_datetime(data['date_timestamp'], errors='coerce')
    if not pd.api.types.is_datetime64_any_dtype(data['current_expiry']):
        data['current_expiry'] = pd.to_datetime(data['current_expiry'], errors='coerce')
    if not pd.api.types.is_datetime64_any_dtype(data['next_expiry']):
        data['next_expiry'] = pd.to_datetime(data['next_expiry'], errors='coerce')

    #Create a date column
    data['date'] = data['date_timestamp'].dt.date
    # 
    data.set_index('date_timestamp', inplace=True)

    #reindex the dataframe to have a continuous datetime index at 1 minute frequency
    #since there are missing values in the data. 
    #we will recrate the index with a date range and reindex the dataframe
    dates = data['date'].unique() #all valid dates in the data
    # len(dates)
    all_range  = []
    for date in dates[:]:
        # Generate a complete date range for the current date from min to max timestamp
        # Assuming data is at minute frequency; adjust 'freq' as needed
        # print(date)
        start = str(date) + " 09:15:00"
        end = str(date) + " 15:29:00"
        full_date_range = pd.date_range(start, end, freq='1min')
        # all_range.append(full_date_range)
        all_range.extend(full_date_range)
        # # break
        # all_rang
        # len(all_range)

    # create a sorted unique DatetimeIndex
    combined_index = pd.DatetimeIndex(sorted(set(all_range)))
    # len(combined_index)
    #reindex the dataframe: missing timestamps become NaN
    df_reindexed = data.reindex(combined_index)
    print("✅ Reindexing Done")
    # print(f"Null values after Reindexing: \n{df_reindexed.isnull().sum()}")

    df_reindexed['date'] = df_reindexed.index.date
    df_reindexed['time'] = df_reindexed.index.time

    # Fill missing values: forward fill within each day, then backward fill
    col_to_ffill_and_bfill = ['current_expiry', 'next_expiry', 'current_close', 
                              'next_close', 'close_diff', 'month_year', 'symbol']
    for col in col_to_ffill_and_bfill:
        print(f"ffill and bfill for column: {col}")
        df_reindexed[col] = (
            df_reindexed.groupby(df_reindexed.index.date)[col]
            .transform(lambda x: x.ffill().bfill())
        )

    df_reindexed['spread_clean'] = df_reindexed['close_diff']
    # print(f"Null Values after cleaning {df_reindexed.isnull().sum()}")

    print("✅ Data Cleaning Done")

    #Resampling the data into desired window size
    df_resampled = df_reindexed.resample(window_size).agg({
        'current_expiry': 'last',
        'next_expiry': 'last',
        'current_close': 'mean',
        'next_close': 'mean',
        'spread_clean': 'mean',
        'date': 'last',
        'time': 'last'
    })
    df_resampled.dropna(subset=['spread_clean'], inplace=True)
    
    df_reindexed.drop(columns=['month', 'year'], inplace=True)
    print(f"✅resampleing Done for window: {window_size}")
    print(f"✅Resampling and cleaning Done Corretly")
    return df_resampled

if __name__=="__main__":
    # window_size = "75Min"
    window_size = "D"
    path = "data\AXISBANK_01-2025_12-2024.csv"

    df = clean_and_reindex_data(path, window_size=window_size)

    # df.columns