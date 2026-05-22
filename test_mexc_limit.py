import ccxt
import time
from datetime import datetime, timezone

exchange = ccxt.mexc()
symbol = 'BTC/USDT'

def test_date(days_ago):
    since = int((datetime.now(timezone.utc).timestamp() - (days_ago * 24 * 60 * 60)) * 1000)
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe='1m', since=since, limit=1)
        if ohlcv:
            return True, ohlcv[0][0]
        return False, None
    except Exception as e:
        return False, str(e)

print(f"Testing MEXC 1m limits (Today: {datetime.now()})")

# Test various depths
for d in [7, 30, 60, 90, 180, 365]:
    success, result = test_date(d)
    if success:
        print(f"[{d} days ago]: SUCCESS. Found candle at {datetime.fromtimestamp(result/1000)}")
    else:
        print(f"[{d} days ago]: FAILED. {result}")

# Try to find the ACTUAL earliest date if 365 fails
if not test_date(365)[0]:
    print("\nAttempting to find the earliest 1m candle via binary search...")
    low = 0
    high = 1000 # days
    earliest = 0
    while low <= high:
        mid = (low + high) // 2
        success, _ = test_date(mid)
        if success:
            earliest = mid
            low = mid + 1
        else:
            high = mid - 1
    print(f"The absolute limit for 1m data via API seems to be {earliest} days.")
