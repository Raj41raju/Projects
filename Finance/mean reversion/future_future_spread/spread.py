#spread.py
import pandas as pd
import matplotlib.pyplot as plt
import os 

import os

def create_folder(path: str):
    try:
        os.makedirs(path, exist_ok=True)
        print(f"✅ Folder ready: {path}")
    except Exception as e:
        print(f"❌ Error creating folder {path}: {e}")



def calculate_future_spread(df):
    df_grouped = df.groupby(by=['month_year'])
    symbol = df['symbol'].iloc[0]

    create_folder(f"data\\{symbol}")
    # Suppose pivot_grouped is grouped by expiry (e.g., current_expiry or month_year)
    results = []

    for mth, group in df_grouped:
        curr_exp = group['current_expiry'].iloc[0]
        nxt_exp = group['next_expiry'].iloc[0]
        group = group.sort_values(by='date_timestamp')
        stats = group['close_diff'].describe().to_dict()  # convert describe() to dict
        stats['month'] = mth[0]  # keep the group key  date month
        stats['current_expiry'] = curr_exp  # keep the current expiry
        stats['next_expiry'] = nxt_exp  # keep the current expiry
        group.set_index('date_timestamp', inplace=True)

        filename = symbol + "_" + str(mth[0]) + "_" + str(curr_exp.date())
        group.to_csv(f"data\\{symbol}\\{filename}.csv", index=True)
        plt.figure(figsize=(12, 6))
        plt.plot(group.index, group["close_diff"], marker="o", linestyle="-")

        # Auto format x-axis
        plt.gcf().autofmt_xdate()   # rotates & formats datetime labels
        plt.xlabel("Datetime")
        plt.ylabel("Close Diff")
        plt.title(f"{filename}")
        plt.tight_layout()
        
        plt.savefig(f"data\\{symbol}\\{filename}.png")
        # plt.show()
        results.append(stats)
        # break

    # Convert list of dicts into a dataframe
    stats_df = pd.DataFrame(results)
    stats_df['symbol'] = symbol
    stats_df.sort_values(by='current_expiry', ascending=True)
    # stats_df.to_csv(f"data\\{symbol}.csv", index=False)
    return stats_df

    # stats_df.info()