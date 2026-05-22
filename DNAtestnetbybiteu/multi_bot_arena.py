"""
Multi-Bot Paper Trading Arena  v2
Bybit EU Testnet — ETH/BTC Ratio Strategy

Improvements:
- Loads full local candle history at startup (no API candle limit)
- Appends live candles each tick (always growing history)
- Saves all bot states to bot_states.json (survives restarts)
- Leaderboard.json + leaderboard.txt updated every tick
"""

import ccxt
import json
import os
import sys
import glob
import time
import numpy as np
import pandas as pd
import random
from datetime import datetime

# ── Path setup ────────────────────────────────────────────────────────────────
ARENA_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(ARENA_DIR)
sys.path.append(ROOT_DIR)

import config
from data_loader import DataLoader

from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
API_KEY     = os.getenv("BYBIT_TESTNET_API_KEY", "")
API_SECRET  = os.getenv("BYBIT_TESTNET_API_SECRET", "")
TESTNET_URL = "https://api-testnet.bybit.eu"

LEADERBOARD  = os.path.join(ARENA_DIR, "leaderboard.json")
BOT_STATES   = os.path.join(ARENA_DIR, "bot_states.json")
LOG_FILE     = os.path.join(ARENA_DIR, "arena_log.txt")

MAKER_FEE   = 0.0001   # 0.01%
TAKER_FEE   = 0.0006   # 0.06%
LIMIT_OFFSET= 0.00005  # 0.005% (Much tighter for easier fills)
LOOP_SLEEP  = 30       # seconds between ticks
# Set this to True to actually place orders on Bybit Testnet (USE CAUTION)
PLACE_REAL_ORDERS = False 

# ── Logging ───────────────────────────────────────────────────────────────────
def log(msg):
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# ── Numpy indicator helpers ───────────────────────────────────────────────────
def rolling_mean(a, n):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a); res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

def rolling_std(a, n):
    m = rolling_mean(a, n); m2 = rolling_mean(a*a, n)
    return np.sqrt(np.maximum(0, (m2 - m*m) * (n / (n-1))))

def calc_rsi(prices, n):
    d    = np.diff(prices)
    ups  = np.where(d > 0, d, 0.0)
    dn   = np.where(d < 0, -d, 0.0)
    # If both averages are zero (dead market), rs becomes 1.0 (RSI 50)
    up_m = rolling_mean(ups, n)
    dn_m = rolling_mean(dn, n)
    rs   = np.where(dn_m > 1e-9, up_m / (dn_m + 1e-9), np.where(up_m > 1e-9, 100.0, 1.0))
    return np.concatenate([[50.0], 100 - 100 / (1 + rs)])

# ── Exchange ──────────────────────────────────────────────────────────────────
def make_exchange(testnet=False, use_auth=False):
    params = {
        "options": {"defaultType": "spot", "adjustForTimeDifference": True}
    }
    if use_auth:
        params["apiKey"] = API_KEY
        params["secret"] = API_SECRET
        
    ex = ccxt.bybit(params)
    if testnet:
        ex.urls["api"] = {k: TESTNET_URL for k in ["spot","futures","public","private","v2"]}
    ex.load_markets()
    return ex

# ── History manager ───────────────────────────────────────────────────────────
# We only need enough candles for the longest indicator (max trend_ma_period ~5000)
# Keep 5000 should be enough for most dna. Reducing from 7000 to save RAM.
MAX_HISTORY = 5000

class HistoryManager:
    """
    Loads full local candle cache at startup then trims to MAX_HISTORY.
    Appends live candles each tick and trims to keep a rolling window.
    """
    def __init__(self, ex):
        self.ex = ex
        log("Loading local candle history via DataLoader...")
        loader = DataLoader()
        data   = loader.get_pair_data("ETH/USDT", "BTC/USDT", 365)
        ts_all = data.index.astype(np.int64) // 10**9
        rat_all = data["close_1"].values / data["close_2"].values
        hi_all  = data["high_1"].values  / data["low_2"].values
        lo_all  = data["low_1"].values   / data["high_2"].values

        # Trim to last MAX_HISTORY candles — enough for any indicator
        n = min(MAX_HISTORY, len(rat_all))
        self.ts     = ts_all[-n:].copy()
        self.ratios = rat_all[-n:].copy()
        self.highs  = hi_all[-n:].copy()
        self.lows   = lo_all[-n:].copy()
        self._sig_cache = {}   # {bot_name: last_sig} — reuse when no new candle
        self.last_eth   = data["close_1"].iloc[-1]
        self.last_btc   = data["close_2"].iloc[-1]
        log(f"History ready: {len(self.ratios):,} candles (trimmed from {len(rat_all):,}).")

    def update(self):
        """Fetch latest live candles, append new ones, trim to rolling window."""
        try:
            rows_eth = self.ex.fetch_ohlcv("ETH/USDT", "1m", limit=3)
            time.sleep(0.3)
            rows_btc = self.ex.fetch_ohlcv("BTC/USDT", "1m", limit=3)
            time.sleep(0.3)
        except Exception as e:
            log(f"Warning: could not fetch live candle: {e}")
            return

        df_e = pd.DataFrame(rows_eth, columns=["ts","o","h","l","c","v"])
        df_b = pd.DataFrame(rows_btc, columns=["ts","o","h","l","c","v"])
        df   = pd.merge(df_e, df_b, on="ts", suffixes=("_e","_b")).dropna()

        added = 0
        for _, row in df.iterrows():
            ts_s = int(row["ts"]) // 1000
            if ts_s <= self.ts[-1]:
                continue
            self.ts     = np.append(self.ts,    ts_s)
            self.ratios = np.append(self.ratios, row["c_e"] / row["c_b"])
            self.highs  = np.append(self.highs,  row["h_e"] / row["l_b"])
            self.lows   = np.append(self.lows,   row["l_e"] / row["h_b"])
            self.last_eth = row["c_e"]
            self.last_btc = row["c_b"]
            added += 1

        # Keep rolling window — trim oldest candles over MAX_HISTORY
        if len(self.ratios) > MAX_HISTORY:
            excess = len(self.ratios) - MAX_HISTORY
            self.ts     = self.ts[excess:]
            self.ratios = self.ratios[excess:]
            self.highs  = self.highs[excess:]
            self.lows   = self.lows[excess:]

        if added > 0:
            self._sig_cache = {}   # invalidate per-bot signal cache on new candle
        else:
            # If we expected data but got none, it might be out of sync
            if not df_e.empty and not df_b.empty and df.empty:
                log("Warning: ETH and BTC candles out of sync (Bybit delay?)")

    def signals_for(self, bot_name, dna):
        """Compute indicators and return current signal values.
        Caches result per bot — only recomputes when a new candle has arrived."""
        if bot_name in self._sig_cache:
            return self._sig_cache[bot_name]   # same candle, reuse

        win   = int(dna["lookback_window"])
        rsi_p = int(dna["rsi_period"])
        ma_p  = int(min(dna["trend_ma_period"], len(self.ratios)-1))
        vol_p = int(dna.get("volatility_lookback", 100))

        ma    = rolling_mean(self.ratios, win)
        std   = rolling_std(self.ratios, win)
        # Handle flatline (std=0 or small)
        z     = (self.ratios - ma) / (std + 1e-9)
        z     = np.nan_to_num(z, nan=0.0)
        
        rsi   = calc_rsi(self.ratios, rsi_p)
        rsi   = np.nan_to_num(rsi, nan=50.0)
        
        trend = rolling_mean(self.ratios, ma_p)
        trend = np.nan_to_num(trend, nan=self.ratios[-1])
        
        pct_c = np.abs(np.diff(self.ratios) / (self.ratios[:-1] + 1e-9))
        vol   = rolling_std(pct_c, vol_p)
        vol   = np.concatenate([[0.0], vol])
        vol   = np.nan_to_num(vol, nan=0.0)

        sig = {
            "z":     z[-1],            "rsi":   rsi[-1],
            "ratio": self.ratios[-1],  "trend": trend[-1],
            "vol":   vol[-1],
            "highs": self.highs,       "lows":  self.lows,
        }
        self._sig_cache[bot_name] = sig
        return sig

# ── Bot state ─────────────────────────────────────────────────────────────────
class LiveBot:
    def __init__(self, name, dna_path, saved_state=None):
        self.name     = name
        self.dna_path = dna_path

        with open(dna_path) as f:
            raw = json.load(f)
        defaults = {
            "z_score_entry": 2.0, "lookback_window": 30, "stop_loss_pct": 0.05,
            "max_hold_time": 1000, "leverage": 10.0, "rsi_period": 14,
            "rsi_threshold": 30.0, "volatility_lookback": 100,
            "volatility_threshold": 0.005, "take_profit_pct": 0.01,
            "trend_ma_period": 500, "tp_enabled": 1, "sl_move_multiplier": 0.5,
            "tp_move_multiplier": 0.0, "sl_time_move_pct": 0.0, "use_ma_filter": 1,
            "dynamic_leverage": 0, "confidence_multiplier": 1.0,
            "max_leverage_cap": 25.0, "sl_dip_buffer_pct": 0.0005,
            "z_exit_aggression": 0.0,
        }
        defaults.update(raw)
        self.dna = defaults

        if saved_state:
            # Restore full state from file
            self.equity     = saved_state.get("equity",     1.0)
            self.peak       = saved_state.get("peak",       self.equity)
            self.pos        = saved_state.get("pos",        0)
            self.ent_p      = saved_state.get("ent_p",      0.0)
            self.ent_time   = saved_state.get("ent_time",   0)
            self.sl_p       = saved_state.get("sl_p",       0.0)
            self.tp_p       = saved_state.get("tp_p",       0.0)
            self.active_lev = saved_state.get("active_lev", self.dna["leverage"])
            self.pending_sig= saved_state.get("pending_sig",0)
            self.pending_p  = saved_state.get("pending_p",  0.0)
            self.trades     = saved_state.get("trades",     0)
            self.wins       = saved_state.get("wins",       0)
            self.max_dd     = saved_state.get("max_dd",     0.0)
            self.max_loss   = saved_state.get("max_loss",   0.0)
            self.dead       = saved_state.get("dead",       False)
            self.last_trade = saved_state.get("last_trade", "-")
            self._last_scan_result = saved_state.get("last_scan_result", "-")
            log(f"  [PERSISTENCE OK] {name} restored balance: ${self.equity:.4f} ({self.trades} trades)")
        else:
            # Fresh start
            self.equity = 1.0; self.peak = 1.0
            self.pos = 0; self.ent_p = 0.0; self.ent_time = 0
            self.sl_p = 0.0; self.tp_p = 0.0
            self.active_lev = self.dna["leverage"]
            self.pending_sig = 0; self.pending_p = 0.0
            self.trades = 0; self.wins = 0
            self.max_dd = 0.0; self.max_loss = 0.0
            self.dead = False; self.last_trade = "-"
            self._last_scan_result = "-"

        self.BREATH = max(0.00001, self.dna.get("sl_dip_buffer_pct", 0.0005))

    def to_state(self):
        return {
            "equity": self.equity, "peak": self.peak,
            "pos": self.pos, "ent_p": self.ent_p, "ent_time": self.ent_time,
            "sl_p": self.sl_p, "tp_p": self.tp_p, "active_lev": self.active_lev,
            "pending_sig": self.pending_sig, "pending_p": self.pending_p,
            "trades": self.trades, "wins": self.wins,
            "max_dd": self.max_dd, "max_loss": self.max_loss,
            "dead": self.dead, "last_trade": self.last_trade,
            "last_scan_result": self._last_scan_result,
        }

    def step(self, sig, now_ts):
        if self.dead: return
        dna = self.dna
        BREATH = max(0.00001, dna.get("sl_dip_buffer_pct", 0.0005))
        
        # ── EXIT ──────────────────────────────────────────────────────────────
        if self.pos != 0:
            minutes_held = (now_ts - self.ent_time) // 60
            exited = False; exit_v = 0.0; reason = ""
            if self.pos == 1:
                # Strict cross: price must go THROUGH SL/TP (not just touch)
                if   sig["lows"][-1]  < self.sl_p:                                    exited=True; exit_v=self.sl_p; reason="SL"
                elif dna.get("tp_enabled",1)>=1 and sig["highs"][-1] > self.tp_p:    exited=True; exit_v=self.tp_p; reason="TP"
            else:
                if   sig["highs"][-1] > self.sl_p:                                   exited=True; exit_v=self.sl_p; reason="SL"
                elif dna.get("tp_enabled",1)>=1 and sig["lows"][-1]  < self.tp_p:   exited=True; exit_v=self.tp_p; reason="TP"
            if not exited and minutes_held >= dna["max_hold_time"]:
                exited=True; exit_v=sig["ratio"]; reason="TIME"

            if exited:
                pnl = (exit_v/self.ent_p-1) if self.pos==1 else (1-exit_v/self.ent_p)
                # Taker fee for exits (SL/TP) as they usually hit market
                fee = TAKER_FEE if reason in ["SL","TIME"] else MAKER_FEE
                tr  = pnl * self.active_lev - fee
                self.equity *= (1 + tr)
                self.trades += 1
                if tr > 0: self.wins += 1
                else: self.max_loss = max(self.max_loss, abs(tr)*100)
                if self.equity > self.peak: self.peak = self.equity
                dd = (self.peak - self.equity) / (self.peak + 1e-9)
                if dd > self.max_dd: self.max_dd = dd
                msg = f"  [EXIT] {self.name} {reason} | PnL: {tr*100:+.2f}% | Bal: ${self.equity:.4f}"
                log(msg); print(msg)
                self.last_trade = f"{'WIN' if tr>0 else 'LOSS'} {reason} {tr*100:+.2f}%"
                self.pos = 0
                if self.equity <= 0: self.dead = True; return
            else:
                # Update SL/TP (Moving SL logic)
                dp     = sig["ratio"] - sig["lows"][-2] if len(sig["lows"])>1 else 0
                t_move = sig["ratio"] * dna.get("sl_time_move_pct",0)
                agg    = dna.get("z_exit_aggression",0)
                s_exit = agg > 0 and abs(sig["z"]) < 1.0/(agg+1e-9)
                if self.pos == 1:
                    n_sl = self.sl_p + dp*dna.get("sl_move_multiplier",0) + t_move
                    if s_exit: n_sl = max(n_sl, sig["ratio"]*(1-BREATH))
                    self.sl_p = max(self.sl_p, min(n_sl, sig["ratio"]*(1-BREATH)))
                    if dp > 0: self.tp_p += dp*dna.get("tp_move_multiplier",0)
                else:
                    n_sl = self.sl_p + dp*dna.get("sl_move_multiplier",0) - t_move
                    if s_exit: n_sl = min(n_sl, sig["ratio"]*(1+BREATH))
                    self.sl_p = min(self.sl_p, max(n_sl, sig["ratio"]*(1+BREATH)))
                    if dp < 0: self.tp_p += dp*dna.get("tp_move_multiplier",0)

        # ── ENTRY ─────────────────────────────────────────────────────────────
        if self.pos == 0:
            is_limit = dna.get("order_type", "LIMIT") == "LIMIT"
            if self.pending_sig != 0:
                if is_limit:
                    # LIMIT fill: price must strictly cross THROUGH our limit price
                    fill = (self.pending_sig== 1 and sig["lows"][-1]  < self.pending_p) or \
                           (self.pending_sig==-1 and sig["highs"][-1] > self.pending_p)
                else:
                    # MARKET fill: immediate entry on the open of the next candle
                    fill = True
                    self.pending_p = sig["ratio"] # fill at current price

                if fill:
                    msg = f"  [ENTRY] {self.name} { 'LONG' if self.pending_sig==1 else 'SHORT'} @ {self.pending_p:.8f} ({'LIMIT' if is_limit else 'MARKET'})"
                    log(msg); print(msg)
                    self.pos=self.pending_sig; self.ent_p=self.pending_p; self.ent_time=now_ts
                    sl_d=dna["stop_loss_pct"]; tp_d=dna["take_profit_pct"]
                    self.sl_p = self.ent_p*(1-sl_d) if self.pos==1 else self.ent_p*(1+sl_d)
                    self.tp_p = self.ent_p*(1+tp_d) if self.pos==1 else self.ent_p*(1-tp_d)
                    self.active_lev = dna["leverage"]
                    if dna.get("dynamic_leverage",0) >= 1:
                        conf = abs(sig["z"]) / dna["z_score_entry"]
                        self.active_lev *= min(conf, dna.get("confidence_multiplier",1.0))
                    self.active_lev = min(self.active_lev, dna.get("max_leverage_cap",25.0))
                self.pending_sig = 0

            z=sig["z"]; r=sig["ratio"]; st=sig["trend"]; v=sig["vol"]
            target = dna["z_score_entry"]
            z_trigger = abs(z) >= target
            
            if z_trigger:
                side   = 1 if z <= -target else -1
                rsi_ok = (side==1 and sig["rsi"]<=dna["rsi_threshold"]) or (side==-1 and sig["rsi"]>=(100-dna["rsi_threshold"]))
                ma_ok  = dna.get("use_ma_filter",1)<=0 or (r>st if side==1 else r<st)
                vol_ok = v <= dna.get("volatility_threshold",0.005)
                
                if rsi_ok and ma_ok and vol_ok:
                    self.pending_sig = side
                    self.pending_p = r * (1 - LIMIT_OFFSET) if (is_limit and side==1) else (r * (1 + LIMIT_OFFSET) if (is_limit and side==-1) else r)
                    log(f"  [SIGNAL] {self.name} placed { 'LONG' if side==1 else 'SHORT'} pending order @ {self.pending_p:.8f} (Current: {r:.8f})")
                    self._last_scan_result = "PENDING"
                else:
                    reason = ""
                    if not rsi_ok: reason += f"RSI({sig['rsi']:.1f}) "
                    if not ma_ok:  reason += "MA "
                    if not vol_ok: reason += f"VOL({v:.4f}) "
                    self._last_scan_result = "BLOCKED: "+reason.strip()
                    if self.name == "crazytestbot" or (hasattr(random, 'random') and random.random() < 0.01):
                        log(f"  [SCAN] {self.name} Z-hit({z:.2f}) but blocked by: " + reason)
            else:
                prog = (abs(z) / target * 100) if target > 1e-9 else 100
                self._last_scan_result = f"Wait({prog:.0f}%)"
        
        # Override status if in trade or pending
        if self.pos != 0:
            side = "LONG" if self.pos==1 else "SHORT"
            self._last_scan_result = f"{side} @ {self.ent_p:.6f}"
        elif self.pending_sig != 0:
            is_limit = self.dna.get("order_type", "LIMIT") == "LIMIT"
            diff_p = (self.pending_p / sig["ratio"] - 1)*100
            self._last_scan_result = f"WAIT-FILL @ {self.pending_p:.6f} ({diff_p:+.4f}%)" if is_limit else "ENTERING..."

    def to_dict(self):
        wr  = self.wins/self.trades*100 if self.trades > 0 else 0
        pos = "LONG" if self.pos==1 else ("SHORT" if self.pos==-1 else "FLAT")
        return {
            "name":   self.name,
            "equity": self.equity,
            "pos":    pos,
            "trades": self.trades,
            "wr":     wr,
            "max_dd": self.max_dd * 100,
            "max_loss": self.max_loss,
            "last":   self.last_trade,
            "scan":   self._last_scan_result
        }

# ── Persistence ───────────────────────────────────────────────────────────────
def save_states(bots):
    states = {b.name: b.to_state() for b in bots}
    tmp_path = BOT_STATES + ".tmp"
    try:
        with open(tmp_path, "w") as f:
            json.dump(states, f, indent=2)
        os.replace(tmp_path, BOT_STATES) # Atomic rename prevents corruption
    except Exception as e:
        log(f"ALERT: Failed to save status: {e}")

def load_states():
    if os.path.exists(BOT_STATES):
        try:
            with open(BOT_STATES) as f:
                return json.load(f)
        except Exception as e:
            log(f"CRITICAL: Failed to load {BOT_STATES} (corrupted?). Starting fresh: {e}")
    return {}

# ── Leaderboard ───────────────────────────────────────────────────────────────
def write_leaderboard(bots, tick, history_len):
    rows = sorted([b.to_dict() for b in bots], key=lambda x: -x["equity"])
    payload = {
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tick": tick, "history_candles": history_len,
        "total_bots": len(bots), "alive_bots": sum(1 for b in bots if not b.dead),
        "leaderboard": rows,
    }
    with open(LEADERBOARD, "w") as f:
        json.dump(payload, f, indent=2)

    with open(LEADERBOARD.replace(".json",".txt"), "w") as f:
        txt = f"=== BOT ARENA LEADERBOARD ===\n"
        txt += f"Updated: {payload['last_updated']}  |  Tick: {tick}  |  Candles in memory: {history_len:,}\n"
        txt += f"Alive bots: {payload['alive_bots']}/{payload['total_bots']}\n\n"
        head = f"{'#':<4} {'Name':<24} {'Balance':<12} {'Pos':<8} {'Trades':<8} {'WR%':<6} {'MaxDD%':<8} {'BigLoss%':<8} {'LastTrade Status':<20} {'Last Scan':<20}\n"
        line = "-" * 135 + "\n"
        txt += head + line
        for i, b in enumerate(rows):
            bal  = f"${b['equity']:.4f}" if b['equity'] < 1e9 else f"${b['equity']:.3e}"
            txt += f"{i+1:<4} {b['name']:<24} {bal:<12} {b['pos']:<8} {b['trades']:<8} {b['wr']:<6.1f} {b['max_dd']:<8.2f} {b['max_loss']:<8.2f} {b['last']:<20} {b['scan']:<20}\n"
        f.write(txt)

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    log("=" * 60)
    log("  MULTI-BOT ARENA v2 — Bybit EU Testnet")
    log("=" * 60)

    # Load saved states (empty dict if first run)
    saved = load_states()
    if saved:
        log(f"Found saved states for {len(saved)} bots — resuming from last session!")
    else:
        log("No saved states found — starting fresh ($1 each bot).")

    # 1. Start with the numbered ratio bots
    dna_files = sorted(glob.glob(os.path.join(ARENA_DIR, "BTCETHratiobot*.json")))
    
    # 2. Add special test bots and the training champion
    extras = ["crazytestbot.json", "AGGRO_BOT_1.json", "AGGRO_BOT_2.json", "AGGRO_BOT_3.json", "currentchampino.json", "fastBTCETHbot.json"]
    for extra in extras:
        p = os.path.join(ARENA_DIR, extra)
        if not os.path.exists(p):
            # Try root dir for currentchampino
            proot = os.path.join(ROOT_DIR, "DNAbotTrainingForMOvingStoplos", extra)
            if os.path.exists(proot): p = proot
        
        if os.path.exists(p):
            # Special logic: don't double-add if it's already there
            fn = os.path.basename(p)
            name = "BTCETHratiobot_CHAMP" if "champino" in fn else os.path.splitext(fn)[0]
            if not any(name in f for f in dna_files) and p not in dna_files:
                dna_files.append(p)
    
    if not dna_files:
        log("No bot JSON files found!"); return

    bots = []
    for path in dna_files:
        fn = os.path.basename(path)
        if "champino" in fn: name = "BTCETHratiobot_CHAMP"
        else: name = os.path.splitext(fn)[0]
        
        try:
            # Try both names to be safe
            state = saved.get(name) or saved.get("currentchampino") or saved.get("champino")
            bots.append(LiveBot(name, path, saved_state=state))
        except Exception as e:
            log(f"Skipping {name}: {e}")

    # Set special flags for testing bots
    for bot in bots:
        # Force ALL special bots to be hyper-aggressive
        if any(x in bot.name for x in ["AGGRO", "crazy", "fast"]):
            bot.dna["rsi_threshold"] = 100.0
            bot.dna["use_ma_filter"] = 0
            bot.dna["volatility_threshold"] = 5.0  # bypass
            bot.dna["z_score_entry"] = 0.0001      # entry on any move
            bot.dna["max_hold_time"] = 1           # 1 min hold for rapid cycles
            
        # Force first 10 numbered bots to actually trade
        num_match = "".join(filter(str.isdigit, bot.name))
        if num_match and int(num_match) <= 10:
            bot.dna["use_ma_filter"] = 0
            bot.dna["volatility_threshold"] = 1.0
            bot.dna["z_score_entry"] = 0.1         # lower threshold

    # Update volatility_threshold for the first 5 BTCETHratiobot bots
    # This loop should run AFTER bots are populated
    modified_count = 0
    for bot in bots:
        if bot.name.startswith("BTCETHratiobot") and modified_count < 5:
            bot.dna["volatility_threshold"] = 1.0
            modified_count += 1
            log(f"Updated {bot.name} with volatility_threshold: 1.0")
        if modified_count >= 5:
            break

    log(f"Arena ready: {len(bots)} bots loaded.")

    # Connect exchange and load history
    # HYBRID MODE: We use Mainnet prices for indicators (real volatility)
    # but the arena logic stays simulated. No keys needed for public data.
    ex      = make_exchange(testnet=False, use_auth=False) 
    history = HistoryManager(ex)
    history.update()   # append any candles newer than local cache

    tick = 0
    while True:
        try:
            history.update()
            now_ts = int(time.time())

            # Log current market summary
            all_sigs = [history.signals_for(b.name, b.dna) for b in bots if not b.dead]
            if all_sigs:
                avg_z = np.mean([abs(s["z"]) for s in all_sigs])
                avg_r = np.mean([s["rsi"] for s in all_sigs])
                max_v = np.max([s["vol"] for s in all_sigs])
                log(f"Market Snapshot | ETH:${history.last_eth:.2f} BTC:${history.last_btc:.2f} | AvgZ:{avg_z:.2f} AvgRSI:{avg_r:.1f}")

            for bot in bots:
                if bot.dead: continue
                sig = history.signals_for(bot.name, bot.dna)  # cached per candle
                bot.step(sig, now_ts)

            tick += 1
            write_leaderboard(bots, tick, len(history.ratios))
            save_states(bots)   # persist state every tick

            alive = [b for b in bots if not b.dead]
            top   = sorted(alive, key=lambda x:-x.equity)
            best  = top[0] if top else None
            bal_str = f"${best.equity:.4f}" if best and best.equity < 1e9 else (f"${best.equity:.3e}" if best else "N/A")
            print(f"\n{'='*55}")
            print(f"  TICK {tick} | {datetime.now().strftime('%H:%M:%S')} | Alive: {len(alive)}/{len(bots)}")
            print(f"  #1 LEADER: {best.name if best else 'N/A'} => {bal_str}")
            print(f"  Trades: {best.trades if best else 0} | WR: {best.wins/best.trades*100:.1f}% | MaxDD: {best.max_dd*100:.2f}%" if best and best.trades>0 else f"  No trades yet")
            print(f"  Last: {best.last_trade if best else '-'}")
            print(f"  MARKET: ETH ${history.last_eth:.2f} | BTC ${history.last_btc:.2f} | Ratio: {history.ratios[-1]:.6f}")
            print(f"{'='*55}")
            # TOP 10 BY BALANCE
            print("  [RANKING BY BALANCE]")
            top_bal = sorted([b for b in bots if not b.dead], key=lambda x: -x.equity)[:10]
            for i, b in enumerate(top_bal):
                bal_s = f"${b.equity:.4f}" if b.equity < 1e6 else f"${b.equity:.2e}"
                # If FLAT, show scan. If in trade, show trade info.
                print(f"    #{i+1:<2} {b.name:<24} {bal_s:<12} {b._last_scan_result}")

            # TOP 20 BY ACTIVITY (So traders don't disappear!)
            print("\n  [MOST ACTIVE BOTS]")
            top_act = sorted([b for b in bots if not b.dead], key=lambda x: -x.trades)[:20]
            for i, b in enumerate(top_act):
                if b.trades == 0: continue
                bal_s = f"${b.equity:.4f}"
                print(f"    #{i+1:<2} {b.name:<24} T:{b.trades:<3} {bal_s:<10} {b.last_trade}")

            print(f"{'='*55}")

        except MemoryError:
            log("WARNING: Low RAM — skipping tick, will retry next cycle.")
            history._sig_cache = {}   # clear caches to free memory
            time.sleep(LOOP_SLEEP); continue
        except ccxt.NetworkError as e:
            log(f"Network error: {e}"); time.sleep(60); continue
        except ccxt.ExchangeError as e:
            log(f"Exchange error: {e}"); time.sleep(60); continue
        except KeyboardInterrupt:
            log("Stopped by user — saving states...")
            save_states(bots)
            write_leaderboard(bots, tick, len(history.ratios))
            log(f"Saved. Run the script again tomorrow and it will resume from here.")
            break
        except Exception as e:
            log(f"Error: {e}")
            import traceback; traceback.print_exc()
            save_states(bots)
            time.sleep(30)

        time.sleep(LOOP_SLEEP)

if __name__ == "__main__":
    main()
