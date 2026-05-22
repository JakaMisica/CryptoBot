import os
import requests
import zipfile
import pandas as pd
from datetime import datetime, timedelta

def download_binance_monthly_klines(symbol, year, month):
    """Downloads monthly 1m klines from Binance Public Data."""
    base_url = "https://data.binance.vision/data/spot/monthly/klines"
    file_name = f"{symbol}-1m-{year}-{month:02d}.zip"
    url = f"{base_url}/{symbol}/1m/{file_name}"
    
    save_path = f"temp_data/{file_name}"
    os.makedirs("temp_data", exist_ok=True)
    
    print(f"Downloading {file_name}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open(save_path, "wb") as f:
            f.write(response.content)
        return save_path
    else:
        print(f"Failed to download {file_name} (Status: {response.status_code})")
        return None

def process_zip(zip_path, symbol):
    """Extracts CSV from zip and returns a DataFrame with standard headers."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            csv_name = zip_ref.namelist()[0]
            zip_ref.extractall("temp_data")
            csv_path = f"temp_data/{csv_name}"
            
            # Binance data format: [ts, open, high, low, close, volume, ...]
            df = pd.read_csv(csv_path, header=None)
            df = df[[0, 1, 2, 3, 4, 5]]
            df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            
            # Convert timestamp to human readable format
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            
            os.remove(csv_path)
            return df
    except Exception as e:
        print(f"Error processing {zip_path}: {e}")
        return None

def main():
    symbols = ["ETHUSDT", "BTCUSDT"]
    # We want 2017 to 2020
    years = [2017, 2018, 2019, 2020]
    
    for symbol in symbols:
        all_frames = []
        final_csv = f"../data/{symbol[:3]}_{symbol[3:]}_2017_2020_pool.csv"
        
        print(f"\n--- Processing {symbol} ---")
        for year in years:
            for month in range(1, 13):
                # Skip months before Ethereum listing if necessary, 
                # but code handles missing files gracefully.
                zip_file = download_binance_monthly_klines(symbol, year, month)
                if zip_file:
                    df = process_zip(zip_file, symbol)
                    if df is not None:
                        all_frames.append(df)
                    os.remove(zip_file)
        
        if all_frames:
            full_df = pd.concat(all_frames).sort_values('timestamp')
            full_df.to_csv(final_csv, index=False)
            print(f"✅ Successfully created {final_csv}")
            print(f"Total Rows: {len(full_df)}")
        else:
            print(f"❌ No data collected for {symbol}")

if __name__ == "__main__":
    main()
