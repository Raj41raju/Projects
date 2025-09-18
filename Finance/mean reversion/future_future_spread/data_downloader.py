#data_downloader.py
from database_login import connect_to_database
import pandas as pd
import numpy as np
from datetime import timedelta, date


def download_data(engin, query):
    try:
        print("Running query:", query)
        print("Using engine:", engin)

        df = pd.read_sql(query, engin)
        print("Data downloaded:", df.shape, flush=True)
        return df 
    
    except Exception as e:
        print("Error downloading data:", e, flush=True )
        return pd.DataFrame()

import pandas as pd

def download_data_chank(query, engin, chunksize=100_000):
    """
    Generator that yields pandas DataFrame chunks for the provided SQL query.

    Usage:
        for i, chunk in enumerate(download_data(query, eng, chunksize=100000)):
            # process chunk (DataFrame)

    Parameters:
        query (str or sqlalchemy.sql.expression): SQL statement to run.
        engin: SQLAlchemy Engine or DBAPI connection.
        chunksize (int or None): number of rows per chunk. If None or <=0, reads full result once.

    Notes:
        - If `engin` is a SQLAlchemy engine, this will open a connection with `engin.connect()`.
        - If `engin` is a DBAPI connection (psycopg2 connection), it will be passed directly to pandas.
        - The function attempts `engin.rollback()` if available to clear any previous failed transaction.
    """
    try:
        print("Running query:", str(query)[:200], flush=True)
        print("Using engine/object:", engin, flush=True)

        # If a DBAPI connection/session was left in an error state, try to clear it.
        if hasattr(engin, "rollback"):
            try:
                engin.rollback()
            except Exception:
                # ignore rollback errors (we only try to clear a poisoned transaction)
                pass

        # Read full Data at once if chunksize is None or non-positive
        if chunksize is None or (isinstance(chunksize, int) and chunksize <= 0):
            if hasattr(engin, "connect"):  # SQLAlchemy engine
                with engin.connect() as conn:
                    df = pd.read_sql_query(query, conn)
            else:
                df = pd.read_sql_query(query, engin)

            print("Data downloaded (full):", df.shape, flush=True)
            yield df
            return

        # Read DAtA in Streamed/chunked with engine
        if hasattr(engin, "connect"):  # SQLAlchemy engine
            with engin.connect() as conn:
                chunk_iter = pd.read_sql_query(query, conn, chunksize=chunksize)
                for i, chunk in enumerate(chunk_iter):
                    print(f"Chunk {i} downloaded: {chunk.shape}", flush=True)
                    yield chunk
        
        else: 
            # DBAPI connection (e.g., psycopg2 connection)
            chunk_iter = pd.read_sql_query(query, engin, chunksize=chunksize)
            for i, chunk in enumerate(chunk_iter):
                print(f"Chunk {i} downloaded: {chunk.shape}", flush=True)
                yield chunk

    except Exception as e:
        print("Error downloading data:", repr(e), flush=True)
        # stop the generator silently after logging the error
        return

if __name__ == "__main__":
    #main.py
    import pandas as pd
    import numpy as np
    import psycopg2
    from sqlalchemy import create_engine
    import warnings
    warnings.filterwarnings('ignore')
    from database_login import connect_to_database
    from data_downloader import download_data

    import matplotlib.pyplot as plt
    from datetime import timedelta, date
    import gzip
    from pathlib import Path
    import os
    import time
    from clean_and_format import clean_data
    from spread import calculate_future_spread
    from spread import calculate_future_spread

    import pyarrow as pa
    import pyarrow.parquet as pq
    # print(os.getcwd())

    #Login
    con, eng = connect_to_database('amt', 'amt')
    print("#"*20 + "Database Connection Done" + "#"*20)

    symbol_list = ['SBIN', 'NTPC']

    chunksize = 500_000
    sym = 'SBIN'
    tbl = 'ohlcv_cm_per_minute'
    parquet_path = "SBIN.parquet"
    
    writer = None
    query = f"SELECT * FROM {tbl} WHERE symbol='{sym}'"
    for i, chunk in enumerate(download_data_chank(query, eng, chunksize)):
        # chunk is a pandas.DataFrame
        print(i, chunk.shape)
        # process chunk...
        tbl_type = tbl.split("_")[1] if "_" in tbl else tbl
        file_name = f"{sym}_{tbl_type}.parquet"
        # optional: light dtype fixes here (convert datetimes, categoricals)
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(file_name, table.schema, compression="snappy")
        writer.write_table(table)
    if writer:
        writer.close()
    print("Saved:", file_name)
    # break

data = pd.read_parquet("SBIN_cm.parquet")



# # Step 3: Write query with parameter placeholder
# query = """
# WITH cte_od_with_expiry AS (
#     SELECT *,
#            DENSE_RANK() OVER(PARTITION BY symbol ORDER BY expiry ASC) AS exp_rank
#     FROM ohlcv_options_per_minute
#     WHERE DATE(date_timestamp) = '2025-04-15'
#       AND symbol = 'NIFTY'
# )
# SELECT *
# FROM cte_od_with_expiry
# WHERE exp_rank IN (1, 2)
# """

# # Step 4: Execute with parameter
# df = pd.read_sql(query, engine, params={"strike_list": tuple(updated_req_strike)})