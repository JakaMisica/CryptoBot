"""
Live Testnet Trader for Bybit EU
Strategy: ETH/BTC Ratio Mean Reversion
DNA: currentchampino copy 27.json
Starting Balance: $1 USDT (trades full balance each time)
"""

import ccxt
import json
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

API_KEY    = os.getenv("BYBIT_TESTNET_API_KEY", "")
API_SECRET = os.getenv("BYBIT_TESTNET_API_SECRET", "")
TESTNET_URL= "https://api-testnet.bybit.eu"

DNA_FILE   = os.path.join(os.path.dirname(__file__), "currentchampino copy 27.json")
LOG_FILE   = os.path.join(os.path.dirname(__file__), "trade_log.txt")

BASE  = "ETH/USDT"   # ETH Spot on Bybit EU Testnet
QUOTE = "BTC/USDT"   # BTC Spot on Bybit EU Testnet
SPOT_ETH = "ETH/USDT"
SPOT_BTC = "BTC/USDT"

TIMEFRAME   = "1m"
FEE         = 0.0002        # 0.02% slippage floor
LOOP_SLEEP  = 30            # Check every 30 seconds

# ==========================================
# HELPERS
# ==========================================

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

def rolling_mean(a, n):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a); res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

def rolling_std(a, n):
    m = rolling_mean(a, n); m2 = rolling_mean(a*a, n)
    var = (m2 - m*m) * (n / (n - 1))
    return np.sqrt(np.maximum(0, var))

def calc_rsi(prices, n):
    deltas = np.diff(prices)
    ups   = np.where(deltas > 0, deltas, 0.0)
    downs = np.where(deltas < 0, -deltas, 0.0)
    avg_up   = rolling_mean(ups, n)
    avg_down = rolling_mean(downs, n)
    rs = avg_up / (avg_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return np.concatenate([[50.0], rsi])

# ==========================================
# EXCHANGE SETUP
# ==========================================

def create_exchange():
    ex = ccxt.bybit({
        "apiKey": API_KEY,
        "secret": API_SECRET,
        "options": {"defaultType": "spot", "adjustForTimeDifference": True},
    })
    # Force Bybit EU Testnet URL (api-testnet.bybit.eu)
    eu_url = TESTNET_URL
    ex.urls["api"] = {
        "spot":    eu_url,
        "futures": eu_url,
        "public":  eu_url,
        "private": eu_url,
        "v2":      eu_url,
    }
    ex.load_markets()
    log("Connected to Bybit EU TESTNET OK")
    return ex

# ==========================================
# SIGNAL ENGINE
# ==========================================

def compute_signals(ex, dna):
    """Fetch candles and return current z-score, rsi, trend info."""
    win      = int(dna["lookback_window"])
    rsi_p    = int(dna["rsi_period"])
    ma_p     = int(dna["trend_ma_period"])
    needed   = max(win, rsi_p, ma_p) + 10

    ohlcv_eth = ex.fetch_ohlcv(SPOT_ETH, TIMEFRAME, limit=needed)
    time.sleep(0.5)
    ohlcv_btc = ex.fetch_ohlcv(SPOT_BTC, TIMEFRAME, limit=needed)
    time.sleep(0.5)

    df_eth = pd.DataFrame(ohlcv_eth, columns=["ts","o","h","l","c","v"])
    df_btc = pd.DataFrame(ohlcv_btc, columns=["ts","o","h","l","c","v"])
    df = pd.merge(df_eth, df_btc, on="ts", suffixes=("_e","_b")).dropna()

    c_eth, c_btc = df["c_e"].values, df["c_b"].values
    ratios = c_eth / c_btc

    ma      = rolling_mean(ratios, win)
    std     = rolling_std(ratios, win)
    z       = (ratios - ma) / (std + 1e-9)
    rsi     = calc_rsi(ratios, rsi_p)
    trend   = rolling_mean(ratios, min(ma_p, len(ratios)-1))

    cur_z    = z[-1]
    cur_rsi  = rsi[-1]
    cur_r    = ratios[-1]
    cur_trend= trend[-1]

    return cur_z, cur_rsi, cur_r, cur_trend

# ==========================================
# MAIN TRADING LOOP
# ==========================================

def main():
    log("=" * 55)
    log("  Bybit EU TESTNET — ETH/BTC Ratio Bot")
    log("=" * 55)

    # Load DNA
    with open(DNA_FILE) as f:
        dna = json.load(f)
    log(f"DNA loaded: z_entry={dna['z_score_entry']:.3f} | "
        f"SL={dna['stop_loss_pct']*100:.2f}% | "
        f"Lev={dna['leverage']:.1f}x | "
        f"TP={dna['take_profit_pct']*100:.4f}%")

    ex = create_exchange()

    # ── Current Account State ──────────────────────────────
    balance_info = ex.fetch_balance()
    usdt_free    = float(balance_info.get("USDT", {}).get("free", 1.0))
    if usdt_free < 0.01:
        log("⚠️  No USDT balance found, defaulting to $1.00 for demo")
        VIRTUAL_BALANCE = 1.0
    else:
        VIRTUAL_BALANCE = min(usdt_free, 1.0)   # start with $1
    log(f"Starting balance: ${VIRTUAL_BALANCE:.4f} USDT")

    # ── State ──────────────────────────────────────────────
    equity       = VIRTUAL_BALANCE
    pos          = 0         # 0=flat, 1=long ETH, -1=short ETH
    ent_p        = 0.0       # Entry ratio price
    ent_time     = 0         # Entry unix time (seconds)
    sl_p         = 0.0
    tp_p         = 0.0
    active_lev   = dna["leverage"]
    peak         = equity
    max_dd       = 0.0
    total_trades = 0
    wins         = 0
    order_id     = None      # For tracking open orders

    BREATH = max(0.00001, dna.get("sl_dip_buffer_pct", 0.0005))

    while True:
        try:
            cur_z, cur_rsi, cur_r, cur_trend = compute_signals(ex, dna)

            now_ts = int(time.time())
            minutes_held = (now_ts - ent_time) // 60 if pos != 0 else 0

            log(f"Z={cur_z:.3f} | RSI={cur_rsi:.1f} | Ratio={cur_r:.6f} | "
                f"Trend={cur_trend:.6f} | Pos={'LONG' if pos==1 else 'SHORT' if pos==-1 else 'FLAT'} | "
                f"Eq=${equity:.4f}")

            # ── EXIT LOGIC ────────────────────────────────────
            if pos != 0 and minutes_held > 0:
                exited    = False
                exit_r    = 0.0
                reason    = ""

                if pos == 1:
                    if cur_r <= sl_p:
                        exit_r = sl_p; exited = True; reason = "SL"
                    elif dna.get("tp_enabled", 1) >= 1 and cur_r >= tp_p:
                        exit_r = tp_p; exited = True; reason = "TP"
                else:
                    if cur_r >= sl_p:
                        exit_r = sl_p; exited = True; reason = "SL"
                    elif dna.get("tp_enabled", 1) >= 1 and cur_r <= tp_p:
                        exit_r = tp_p; exited = True; reason = "TP"

                if not exited and minutes_held >= dna["max_hold_time"]:
                    exit_r = cur_r; exited = True; reason = "TIME"

                if exited:
                    pnl = (exit_r / ent_p - 1) if pos == 1 else (1 - exit_r / ent_p)
                    trade_res = (pnl * active_lev) - FEE
                    equity   *= (1 + trade_res)
                    total_trades += 1
                    if trade_res > 0: wins += 1
                    if equity > peak: peak = equity
                    dd = (peak - equity) / (peak + 1e-9)
                    if dd > max_dd: max_dd = dd

                    log(f"{'✅ WIN' if trade_res > 0 else '❌ LOSS'} [{reason}] "
                        f"PnL={trade_res*100:.2f}% | Eq=${equity:.4f} | "
                        f"Trades={total_trades} | WR={wins/total_trades*100:.1f}% | "
                        f"MaxDD={max_dd*100:.2f}%")
                    pos = 0; ent_p = 0.0

                    if equity <= 0:
                        log("💀 ACCOUNT WIPED — Stopping.")
                        break
                else:
                    # Move trailing SL
                    dp = cur_r - (sl_p if pos == 1 else sl_p)
                    t_move = cur_r * dna.get("sl_time_move_pct", 0)
                    if pos == 1:
                        sl_p = max(sl_p, min(sl_p + dp * dna.get("sl_move_multiplier", 0) + t_move,
                                             cur_r * (1 - BREATH)))
                        if dp > 0: tp_p += dp * dna.get("tp_move_multiplier", 0)
                    else:
                        sl_p = min(sl_p, max(sl_p + dp * dna.get("sl_move_multiplier", 0) - t_move,
                                             cur_r * (1 + BREATH)))
                        if dp < 0: tp_p += dp * dna.get("tp_move_multiplier", 0)

            # ── ENTRY LOGIC ───────────────────────────────────
            if pos == 0:
                ma_ok = (dna.get("use_ma_filter", 1) <= 0) or \
                        (cur_r > cur_trend if cur_z < 0 else cur_r < cur_trend)

                long_sig  = cur_z <= -dna["z_score_entry"] and cur_rsi <= dna["rsi_threshold"] and ma_ok
                short_sig = cur_z >= dna["z_score_entry"] and cur_rsi >= (100 - dna["rsi_threshold"]) and ma_ok

                if long_sig or short_sig:
                    pos     = 1 if long_sig else -1
                    ent_p   = cur_r
                    ent_time = int(time.time())

                    # Dynamic Leverage
                    active_lev = dna["leverage"]
                    if dna.get("dynamic_leverage", 0) >= 1:
                        conf = abs(cur_z) / dna["z_score_entry"]
                        active_lev *= min(conf, dna.get("confidence_multiplier", 1.0))
                    active_lev = min(active_lev, dna.get("max_leverage_cap", 25.0))

                    sl_p = ent_p * (1 - dna["stop_loss_pct"]) if pos == 1 \
                           else ent_p * (1 + dna["stop_loss_pct"])
                    tp_p = ent_p * (1 + dna["take_profit_pct"]) if pos == 1 \
                           else ent_p * (1 - dna["take_profit_pct"])

                    direction = "LONG" if pos == 1 else "SHORT"
                    log(f"📡 SIGNAL: {direction} | Z={cur_z:.3f} | Ratio={cur_r:.6f} | "
                        f"Lev={active_lev:.1f}x | SL={sl_p:.6f} | TP={tp_p:.6f}")
                    log(f"   Position Size: ${equity:.4f} USDT (100% balance)")

        except ccxt.NetworkError as e:
            log(f"⚠️ Network error: {e} — retrying in 60s")
            time.sleep(60)
        except ccxt.ExchangeError as e:
            log(f"⚠️ Exchange error: {e} — retrying in 60s")
            time.sleep(60)
        except KeyboardInterrupt:
            log("🛑 Stopped by user.")
            log(f"Final Balance: ${equity:.4f} | Trades: {total_trades} | "
                f"WR: {(wins/total_trades*100 if total_trades > 0 else 0):.1f}% | "
                f"MaxDD: {max_dd*100:.2f}%")
            break
        except Exception as e:
            log(f"❌ Unexpected error: {e}")
            import traceback; traceback.print_exc()
            time.sleep(30)

        time.sleep(LOOP_SLEEP)

if __name__ == "__main__":
    main()
