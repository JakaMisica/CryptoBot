import os
import ccxt
from dotenv import load_dotenv

load_dotenv()

def check_bitget_ledger():
    API_KEY = os.getenv("BITGET_API_KEY", "")
    SECRET = os.getenv("BITGET_SECRET", "")
    PASSWORD = os.getenv("BITGET_PASSWORD", "")
    ex = ccxt.bitget({'apiKey': API_KEY, 'secret': SECRET, 'password': PASSWORD, 'options': {'defaultType': 'linear'}})
    try:
        ledger = ex.fetch_ledger(code="USDT", limit=20)
        print("--- 💰 BITGET LEDGER ---")
        for entry in ledger:
            print(f"{entry['datetime']} | {entry['type']} | {entry['amount']} | {entry['status']} | {entry['info'].get('business', 'N/A')}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_bitget_ledger()
