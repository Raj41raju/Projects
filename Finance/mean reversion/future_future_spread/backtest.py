import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class MeanReversionStrategy:
    def __init__(self, entry_z = 2.0, exit_z=0.5, trading_days=252):
        self.entry_z = entry_z
        self.exit_z = exit_z 
        self.trading_days = trading_days
        self.signals = []
        self.df = None
        self.matrics = {}


    # -------------------------
    # Data loading/setter
    # -------------------------
    def load_csv(self, csv_path, date_col='date', index_col=None, parse_date=True):
        """
        Load the csv data and set datetime index. By default expects a column named 'date'
        If index_col is provided, use that column as index
        """
        df = pd.read_csv(csv_path, parse_dates=[date_col] if parse_dates else None)
        if index_col is None:
            df.set_index(date_col, inplace=True)
        else:
            df.set_index(index_col, inplace=True)
        df.index = pd.to_datetime(df.index)
        self.df = df.sort_index().copy()
        return self.df 
    

    def set_dataframe(self, df, inplace=False):
        """Using a existing prepared DataFrame (must have spread and zscore)"""
        if inplace:
            self.df = df
        else: 
            self.df = df.copy()
        #Make sure the index is datetimeindex
        if not isinstance(self.df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame Index must be a DatetimeIndex.")
        return self.df 
    
    # -------------------------
    # Signal generation
    # -------------------------

    def generate_signals(self, spread_col='spread_clean', z_col='zscore',
                         filter_min_dte=None, filter_max_dte=None,
                         require_same_expiry=False):
        """
        Generate Entry/Exit Signal
        Optional Filter:
         - filter_min_dte, filter_max_dte: only generate signals when dte in [min, max]
         - require_same_expiry: only allow trades when current_expiry == next_expiry condition (if needed)

        """

        if self.df is None:
            raise ValueError("Data Not set. run load_csv() or set_dataframe()")
        
        df = self.df.copy()

        #Column Check
        if spread_col not in df.columns or z_col not in df.columns:
            raise ValueError(f"Columns '{spread_col}' and '{z_col}' must exist in the Dataframe")
        
        signal = 0 
        signals = {}
        trade_mark = 0 # Mark the trade
        trade_marks = {}
        # current position (0 = flat, 1 = long spread, -1 = short spread)
        current_signal = 0

        # 1: Long spread (current expiry: long, next expiry: short) and
        # -1: Short spread (current expiry: short, next expiry: long)

        for idx, row in df.iterrows():
            z = row[z_col]

            #Optional Filter (if provided)
            if filter_min_dte is not None or filter_max_dte is not None:
                dte = row.get('dte', None)
                if pd.isna(dte):
                    allowed_by_dte = False
                
                else:
                    allowed_by_dte = True
                    if filter_min_dte is not None and dte < filter_min_dte:
                        allowed_by_dte = False
                    if filter_max_dte is not None and dte > filter_max_dte:
                        allowed_by_dte = False
            else:
                allowed_by_dte = True
            
            if require_same_expiry:
                ce = row.get('current_expiry', None) # get current expiry
                ne = row.get('next_expiry', None) # get next expiry
                allowed_by_expiry = (ce == ne)

            else:
                allowed_by_expiry = True

            
            allowed = allowed_by_dte and allowed_by_expiry

            # Determine new signal (default: keep current)
            new_signal = current_signal

            #logic for signal generation
            if current_signal == 0 and allowed:
                if pd.notna(z):
                    if z < -self.entry_z:
                        new_signal = 1 # 1: Long spread
                        trade_mark +=1 #Mark the trade
                    elif z > self.entry_z:
                        new_signal = -1 # -1: short spread
                        trade_mark +=1 # mark the trade
                    
            elif current_signal != 0:
                #Hold untill exit condition met (abs(z) < exit_z)
                if pd.notna(z) and abs(z) < self.exit_z:
                    new_signal = 0

            if new_signal != current_signal:
                signals[idx] = new_signal
                trade_marks[idx] = trade_mark
                current_signal = new_signal

        # Save signals dict to the object (useful for inspection / logs)
        self.signals = signals
        self.trade_marks = trade_marks
        #create aligned series from dict
        signal_series = pd.Series(self.signals)
        trade_mark_series = pd.Series(self.trade_marks)
        #reindex to df.index so missig timestamp becomes NaN
        df['signal'] = signal_series.reindex(df.index)
        df['trade_mark'] = trade_mark_series.reindex(df.index)

        self.df = df 
        return self.df 

        # -------------------------
    # Backtest PnL / Equity
    # -------------------------
    def backtest(self, spread_col='spread_clean', position_col='signal', return_type='absolute'):
        """
        Compute PnL and equity.
        `return_type`:
          - 'absolute' : pnl = signal(t-1) * (spread_t - spread_{t-1})
          - 'pct'      : pnl = signal(t-1) * (spread_t / spread_{t-1} - 1)  (if percent required)
        """
        if self.df is None:
            raise ValueError("Data not set. Use load_csv() or set_dataframe().")

        df = self.df.copy()

        if spread_col not in df.columns or position_col not in df.columns:
            raise ValueError(f"Columns '{spread_col}' and '{position_col}' must exist in the DataFrame.")

        # spread return (absolute)
        df['spread_ret'] = df[spread_col].diff()

        if return_type == 'absolute':
            df['pnl'] = df[position_col].shift(1).fillna(0) * df['spread_ret']
        elif return_type == 'pct':
            # avoid divide by zero - use small epsilon
            eps = 1e-8
            df['spread_pct'] = df[spread_col] / (df[spread_col].shift(1) + eps) - 1
            df['pnl'] = df[position_col].shift(1).fillna(0) * df['spread_pct']
        else:
            raise ValueError("return_type must be 'absolute' or 'pct'")

        # equity: for absolute pnl use cumulative sum; for pct use cumulative product
        if return_type == 'absolute':
            df['equity'] = df['pnl'].cumsum().fillna(method='ffill').fillna(0)
        else:
            df['equity'] = (1 + df['pnl'].fillna(0)).cumprod()

        self.df = df
        return self.df
    

    # optional: forward-fill if you want the last position to carry forward
    # df['position'] = df['position'].ffill().fillna(0)

