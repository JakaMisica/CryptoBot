import ccxt
from datetime import datetime, timezone

binance = ccxt.binance()
symbol = 'BTC/USDT'
since = int((datetime.now(timezone.utc).timestamp() - (365 * 24 * 60 * 60)) * 1000)

print(f"Testing Binance 1m data from 1 year ago...")
try:
    ohlcv = binance.fetch_ohlcv(symbol, timeframe='1m', since=since, limit=10)
    if ohlcv:
        print(f"SUCCESS! Binance has 1m data from {datetime.fromtimestamp(ohlcv[0][0]/1000)}")
    else:
        print("Binance returned empty.")
except Exception as e:
    print(f"Binance fetch failed: {e}")
