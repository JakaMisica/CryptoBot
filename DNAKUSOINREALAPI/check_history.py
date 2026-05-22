import os
import ccxt
from dotenv import load_dotenv

load_dotenv()

def check_bitget_history():
    API_KEY = os.getenv("BITGET_API_KEY", "")
    SECRET = os.getenv("BITGET_SECRET", "")
    PASSWORD = os.getenv("BITGET_PASSWORD", "")
    ex = ccxt.bitget({'apiKey': API_KEY, 'secret': SECRET, 'password': PASSWORD, 'options': {'defaultType': 'linear'}})
    try:
        trades = ex.fetch_my_trades("ETH/USDT:USDT", limit=20)
        print("--- 📜 BITGET TRADE HISTORY ---")
        for t in trades:
            print(f"{t['datetime']} | {t['side']} | {t['amount']} ETH | Price: {t['price']} | Fee: {t['fee']}")
            
        pos = ex.fetch_positions(symbols=["ETH/USDT:USDT"])
        print("--- 💼 POSITIONS ---")
        if not pos:
            print("No positions found.")
        for p in pos:
            print(f"Position: {p}")
            if float(p.get('contracts', 0)) > 0:
                print(f"Active Position: {p['side']} | {p['contracts']} Contracts | Entry: {p['entryPrice']} | PNL: {p['unrealizedPnl']}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_bitget_history()
