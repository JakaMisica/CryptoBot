import os
import ccxt
from dotenv import load_dotenv

load_dotenv()

def check_bitget():
    API_KEY = os.getenv("BITGET_API_KEY", "")
    SECRET = os.getenv("BITGET_SECRET", "")
    PASSWORD = os.getenv("BITGET_PASSWORD", "")
    ex = ccxt.bitget({'apiKey': API_KEY, 'secret': SECRET, 'password': PASSWORD, 'options': {'defaultType': 'linear'}})
    try:
        bal = ex.fetch_balance({'type': 'swap'})
        print(f"Bitget Total: {bal['total'].get('USDT', 0)}")
        print(f"Bitget Free: {bal['free'].get('USDT', 0)}")
    except Exception as e:
        print(f"Bitget Error: {e}")

def check_phemex():
    API_KEY = os.getenv("PHEMEX_API_KEY", "")
    SECRET = os.getenv("PHEMEX_SECRET", "")
    ex = ccxt.phemex({'apiKey': API_KEY, 'secret': SECRET, 'options': {'defaultType': 'swap'}})
    try:
        bal = ex.fetch_balance({'type': 'swap'})
        print(f"Phemex Total: {bal['total'].get('USDT', 0)}")
        print(f"Phemex Free: {bal['free'].get('USDT', 0)}")
    except Exception as e:
        print(f"Phemex Error: {e}")

if __name__ == "__main__":
    print("--- 🔍 BALANCE CHECK ---")
    check_bitget()
    check_phemex()
