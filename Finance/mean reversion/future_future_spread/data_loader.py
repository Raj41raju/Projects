#main.py
import pandas as pd
import numpy as np
import psycopg2
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from datetime import timedelta, date

from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from database_login import connect_to_database
from data_downloader import download_data
from clean_and_format import clean_data
from spread import calculate_future_spread

#DATA EXTRACTION
#####################################################

#Login
con, eng = connect_to_database('amt', 'amt')
print("#"*20 + "Database Connection Done" + "#"*20)


#SYMBOL LIST
query = f"""
        select distinct symbol
        from ohlcv_future_per_minute
"""
symbol_list = download_data(eng, query)
 

# ensure base data folder exists
os.makedirs("data", exist_ok=True)

# Worker function that does everything for one symbol
def process_symbol(sym: str, eng):
    try:
        print(f"[{sym}] Starting processing...", flush=True)

        # 1) download Future data
        query = f"""
            select *
            from ohlcv_future_per_minute
            where symbol='{sym}' and expiry_type in ('I', 'II')
        """
        fut_data = download_data(eng, query)
        if fut_data.empty:
            print(f"[{sym}] No data returned. Skipping.", flush=True)
            return None

        # 2) data adjustments (same as before)
        fut = fut_data.copy(deep=True)
        fut['close'] = fut['close'] / 100

        # convert date_timestamp earlier if not converted in DB
        # if it's string, convert; if already datetime this is a no-op
        fut['date_timestamp'] = pd.to_datetime(fut['date_timestamp'], errors='coerce')

        clean_fut = clean_data(fut)
        if clean_fut is None or clean_fut.empty:
            print(f"[{sym}] Cleaned data empty. Skipping.", flush=True)
            return None

        # 3) save cleaned csv (ensure symbol folder exists)
        symbol = clean_fut['symbol'].iloc[0]
        max_month_year = clean_fut['month_year'].max()
        min_month_year = clean_fut['month_year'].min()
        filename = f"{symbol}_{min_month_year}_{max_month_year}"
        os.makedirs(f"data/{symbol}", exist_ok=True)

        # prefer parquet for speed & disk — optional
        clean_fut.to_csv(f"data/{filename}.csv", index=False)
     

        # 4) compute spread stats & save per-month csv + plot (existing function)
        stats = calculate_future_spread(clean_fut)

        print(f"[{sym}] Done. Rows saved: {len(clean_fut)}", flush=True)
        return stats

    except Exception as e:
        print(f"[{sym}] Exception: {e}", flush=True)
        return None

# Run in parallel
def run_parallel(symbols, eng, max_workers=4):
    results = []
    # choose worker count: default 4 (tune up to CPU cores or DB limits)
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        futures = {exe.submit(process_symbol, sym, eng): sym for sym in symbols}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                res = fut.result()
                if res is not None:
                    results.append(res)
            except Exception as e:
                print(f"[{sym}] Future raised: {e}", flush=True)

    # concat all stats dataframes returned
    if results:
        all_stats_df = pd.concat(results, ignore_index=True)
        all_stats_df.to_csv("data/FFS_stats.csv", index=False)
        print("All stats saved to data/FFS_stats.csv", flush=True)
    else:
        print("No stats to save.", flush=True)

# loop with:
symbols = symbol_list['symbol'].unique()[4:]   # or all symbols
run_parallel(symbols, eng, max_workers=6)     # tune max_workers (3-8 common)


