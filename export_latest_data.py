import pandas as pd
import sqlite3
import os

# Paths
db_path = 'trading_data.db' # Adjust if your DB name is different
data_dir = 'data'

def export_pool_to_csv(pair):
    print(f"Exporting {pair} to CSV...")
    conn = sqlite3.connect(db_path)
    # Get all data sorted by timestamp
    df = pd.read_sql_query(f"SELECT * FROM {pair.replace('/', '_')}_pool ORDER BY timestamp ASC", conn)
    csv_path = os.path.join(data_dir, f"{pair.replace('/', '_')}_pool.csv")
    df.to_csv(csv_path, index=False)
    print(f"Done! {len(df)} rows saved to {csv_path}")
    conn.close()

if __name__ == "__main__":
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    export_pool_to_csv("BTC/USDT")
    export_pool_to_csv("ETH/USDT")
