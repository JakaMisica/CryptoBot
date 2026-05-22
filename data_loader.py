import ccxt
import pandas as pd
import time
from datetime import datetime, timedelta
import config
import os

class DataLoader:
    def __init__(self):
        self.mexc = ccxt.mexc()
        self.binance = ccxt.binance()
        self.data_dir = "data"
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    def fetch_historical_data(self, symbol, days=365):
        filename = f"{self.data_dir}/{symbol.replace('/', '_')}_pool.csv"
        existing_df = pd.DataFrame()
        
        # 1. Load existing data
        if os.path.exists(filename):
            try:
                existing_df = pd.read_csv(filename, index_col=0)
                existing_df.index = pd.to_datetime(existing_df.index, errors='coerce')
                existing_df = existing_df.sort_index()
                existing_df = existing_df[~existing_df.index.isnull()] # Remove NaT
                print(f"Loaded {len(existing_df)} existing rows for {symbol}.")
            except Exception as e:
                print(f"Cache load error for {symbol}: {e}")

        # Target start time
        target_since = self.mexc.milliseconds() - (days * 24 * 60 * 60 * 1000)
        
        # Determine starting point
        if not existing_df.empty:
            last_ts = existing_df.index[-1]
            if pd.isna(last_ts):
                start_since = target_since
            else:
                start_since = int(last_ts.timestamp() * 1000) + 60000
            # If we already have the start date we wanted, just sync from the end
            # Else, we need to fill backwards (not implemented here for simplicity, 
            # we'll assume the user wants to fetch from target_since forward)
            if existing_df.index[0].timestamp() * 1000 > target_since:
                start_since = target_since
        else:
            start_since = target_since

        print(f"Syncing {symbol} for {days} days...")
        new_ohlcv = []
        current_since = start_since
        now = self.mexc.milliseconds()
        
        mexc_limit_ts = now - (30 * 24 * 60 * 60 * 1000)

        while current_since < now - 60000:
            # Determine which exchange to use
            # Use Binance for history > 30 days, MEXC for latest 30 days
            active_exchange = self.binance if current_since < mexc_limit_ts else self.mexc
            
            try:
                ohlcv = active_exchange.fetch_ohlcv(symbol, timeframe='1m', since=current_since, limit=1000)
                if not ohlcv:
                    # If we hit a gap in history, try to skip forward 1 day
                    current_since += 24 * 60 * 60 * 1000
                    continue
                
                new_ohlcv.extend(ohlcv)
                next_since = ohlcv[-1][0] + 60000
                if next_since <= current_since: break
                current_since = next_since
                
                if len(new_ohlcv) % 10000 == 0:
                    src = "Binance" if current_since < mexc_limit_ts else "MEXC"
                    print(f"  Fetched {len(new_ohlcv)} rows (via {src})...")
                
                time.sleep(active_exchange.rateLimit / 1000)
            except Exception as e:
                print(f"  Error at {datetime.fromtimestamp(current_since/1000)}: {e}")
                time.sleep(5)
                break
        
        if new_ohlcv:
            new_df = pd.DataFrame(new_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            new_df['timestamp'] = pd.to_datetime(new_df['timestamp'], unit='ms')
            new_df.set_index('timestamp', inplace=True)
            
            final_df = pd.concat([existing_df, new_df])
            final_df = final_df[~final_df.index.duplicated(keep='last')].sort_index()
            final_df.to_csv(filename)
            print(f"Pool updated. Total size: {len(final_df)} minutes.")
            return final_df
        
        return existing_df

    def get_pair_data(self, symbol1, symbol2, days=365):
        df1 = self.fetch_historical_data(symbol1, days)
        df2 = self.fetch_historical_data(symbol2, days)
        
        if df1.empty or df2.empty:
            return pd.DataFrame()

        # Merge close, high, and low for both pairs to calculate ratio extremes
        combined = pd.merge(
            df1[['close', 'high', 'low']], 
            df2[['close', 'high', 'low']], 
            left_index=True, 
            right_index=True, 
            suffixes=('_1', '_2')
        )
        combined.dropna(inplace=True)
        return combined
