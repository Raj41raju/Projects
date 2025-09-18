#clean_and_format.py
import pandas as pd
import numpy as np
import os 

def clean_data(df):
    # path = "data//ici_combine_fut.parquet"

    # df = pd.read_parquet(path)
    symbol = df['symbol'].iloc[0]
    df.info()
    # If you want it as HH:MM string instead:
    df['time'] = df['date_timestamp'].dt.strftime("%H:%M:%S")

    # df['time'] = df['date_timestamp'].apply(lambda x: x.split(" ")[-1])
    df['date_timestamp'] = pd.to_datetime(df['date_timestamp'], format="%Y%m%d %H:%M:%S")
    # df['expiry'] = pd.to_datetime(df['expiry'], format="%d%b%y")
    df['expiry'] = df['expiry'].dt.strftime("%Y-%m-%d")
    df['expiry'] = pd.to_datetime(df['expiry'], format="%Y-%m-%d")

    # df_clean = df[(df['time'] <= "15:29:00") & (df['time'] >= "09:15:00")].copy()


    df.drop_duplicates(subset=['date_timestamp', 'expiry', 'symbol'], inplace=True)


    # For each datetimestamp, find the 2 nearest expiries
    def keep_current_next(group):
        unique_exps = sorted(group["expiry"].unique())
        if len(unique_exps) >= 2:
            unique_exps = unique_exps[:2]   # keep only first two (current + next)
            return group[group["expiry"].isin(unique_exps)]

    filtered_df = df.groupby("date_timestamp", group_keys=False).apply(keep_current_next)

    # print(filtered_df)

    ##Check the data is correct or not
    # Count rows for each timestamp
    # counts = filtered_df.groupby("date_timestamp").size().reset_index(name="row_count")

    # # Sort in descending order of counts
    # counts_sorted = counts.sort_values(by="row_count", ascending=False)


    # Sort to make sure order is correct
    filtered_df = filtered_df.sort_values(["date_timestamp", "expiry"])

    # Rank expiry dates within each timestamp (1 = current, 2 = next)
    filtered_df["expiry_rank"] = filtered_df.groupby("date_timestamp")["expiry"].rank(method="dense").astype(int)

    # Pivot both expiry_date and close
    pivot_df = filtered_df.pivot(index="date_timestamp", columns="expiry_rank", values=["expiry", "close"]).reset_index()

    # Rename columns for clarity
    pivot_df.columns = ["date_timestamp",
                        "current_expiry", "next_expiry",
                        "current_close", "next_close"]

    pivot_df['symbol'] = symbol

    # Compute difference (next - current)
    pivot_df["close_diff"] = pivot_df["next_close"] - pivot_df["current_close"]

    # print(pivot_df)

    # pivot_df.info()

    pivot_df['close_diff'] = pivot_df['close_diff'].astype(float)

    pivot_df['month'] = pivot_df['current_expiry'].dt.month
    pivot_df['year'] = pivot_df['current_expiry'].dt.year
    # Combine into month_year (e.g., "09-2025")
    pivot_df['month_year'] = pivot_df['month'].astype(str).str.zfill(2) + "-" + pivot_df['year'].astype(str)
    # pivot_df.isnull().sum()
    pivot_df['symbol'] = symbol
    
    # return pivot_df
    if pivot_df.empty:
        print("Empty dataframe")
    else:
        return pivot_df #df

