import os
import ccxt
import requests
from dotenv import load_dotenv

load_dotenv()

TESTNET_URL = "https://api-testnet.bybit.eu"
API_KEY    = os.getenv("BYBIT_TESTNET_API_KEY", "")
API_SECRET = os.getenv("BYBIT_TESTNET_API_SECRET", "")

def make_exchange():
    ex = ccxt.bybit({
        "apiKey": API_KEY,
        "secret": API_SECRET,
        "options": {"defaultType": "linear", "adjustForTimeDifference": True}
    })
    ex.urls["api"] = {
        "spot": TESTNET_URL, "futures": TESTNET_URL,
        "public": TESTNET_URL, "private": TESTNET_URL, "v2": TESTNET_URL
    }
    return ex

ex = make_exchange()
ex.load_markets()

# Try to deposit testnet funds via the faucet endpoint
print("Attempting to claim testnet USDT from faucet...")
try:
    # Bybit testnet faucet
    resp = ex.privatePostV5AccountTestNetTransferFund({
        "coin": "USDT",
        "amount": "100",
        "accountType": "UNIFIED"
    })
    print(f"Faucet response: {resp}")
except Exception as e:
    print(f"Faucet endpoint not available: {e}")

# Check available test assets via their web faucet
print("\nNote: Go to https://testnet.bybit.eu/app/user/settings/testnet-faucet")
print("and click 'Get Test Assets' to fund your account with 10,000 USDT")

# Show current balance
bal = ex.fetch_balance()
usdt = bal.get("USDT", {})
print(f"\nCurrent USDT: Free={usdt.get('free',0)} | Total={usdt.get('total',0)}")

# List available markets for ETH and BTC
print("\nChecking ETH/BTC linear markets...")
eth_markets = [m for m in ex.markets if 'ETH' in m and 'USDT' in m and ex.markets[m].get('type') == 'swap']
btc_markets = [m for m in ex.markets if 'BTC' in m and 'USDT' in m and ex.markets[m].get('type') == 'swap']
print(f"ETH swap markets: {eth_markets[:5]}")
print(f"BTC swap markets: {btc_markets[:5]}")
