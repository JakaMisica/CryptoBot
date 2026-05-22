import ccxt
import os
import json
import time
import gc
import pandas as pd
import numpy as np
from loguru import logger
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv()

# --- ⚙️ CONFIGURATION ---
API_KEY = os.getenv("BITGET_API_KEY", "")
SECRET = os.getenv("BITGET_SECRET", "")
PASSWORD = os.getenv("BITGET_PASSWORD", "")

# TRADING SETTINGS
TRADE_SYMBOL = "ETH/USDT:USDT"
DNA_FILE = "currentchampino copy 5petarda.json"
STATE_FILE = "bitget_bot_states.json"
MAX_HISTORY = 5000 
HISTORY_CACHE = "candle_history.csv"

if os.name == 'nt':
    DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "liveBitgetBot.txt")
else:
    DESKTOP_PATH = os.path.expanduser("~/liveBitgetBot.txt")

# --- 📊 INDICATOR ENGINE (RUST v5.9 HYPER-SYNC) ---
def get_indicators(ratios, highs, lows, dna):
    # 1. Z-Score (matches Rust std(period-1))
    win = int(dna.get("lookback_window"))
    r_ser = pd.Series(ratios)
    sma = r_ser.rolling(win).mean()
    std = r_ser.rolling(win).std() # Default ddof=1 matches Rust 1/(n-1)
    z = (ratios[-1] - sma.iloc[-1]) / (std.iloc[-1] + 1e-9)
    
    # 2. RSI (matches Rust calc_rsi_sma)
    rsi_p = int(dna.get("rsi_period"))
    delta = r_ser.diff()
    up = delta.where(delta > 0, 0.0).rolling(rsi_p).sum()
    dn = -delta.where(delta < 0, 0.0).rolling(rsi_p).sum()
    ag = up / rsi_p
    al = dn / rsi_p
    rsi = 100 - (100 / (1 + ag.iloc[-1] / (al.iloc[-1] + 1e-9)))
    
    # 3. Volatility (matches Rust Double-Pass vol_std)
    v_win = int(dna.get("volatility_lookback"))
    pct_c = r_ser.pct_change().abs()
    # Rust calculates SMA of absolute changes, then STD of those changes
    v_std = pct_c.rolling(v_win).std()
    vol = v_std.iloc[-1]
    
    # 4. Trend (Standard SMA)
    ma_p = int(dna.get("trend_ma_period"))
    trend = r_ser.rolling(ma_p).mean().iloc[-1]
    
    return z, rsi, vol, trend

# --- 🌐 GLOBAL DATA MANAGER ---
class GlobalDataManager:
    def __init__(self, exchange):
        self.ex = exchange
        self.ratios = np.array([]); self.highs = np.array([]); self.lows = np.array([])
        self.ts = np.array([]) 
        self.last_price_eth = 0.0
        self.last_price_btc = 0.0
        self.total_balance = 0.0
        self.first_sync = True
        self._load_cache()

    def _load_cache(self):
        if os.path.exists(HISTORY_CACHE):
            try:
                df = pd.read_csv(HISTORY_CACHE)
                self.ts = df['ts'].values; self.ratios = df['r'].values
                self.highs = df['h'].values; self.lows = df['l'].values
                if len(self.ts) >= MAX_HISTORY: self.first_sync = False
            except: pass

    def _save_cache(self):
        try:
            df = pd.DataFrame({'ts': self.ts, 'r': self.ratios, 'h': self.highs, 'l': self.lows})
            df.to_csv(HISTORY_CACHE, index=False)
        except: pass

    def sync_balance(self):
        try:
            bal = self.ex.fetch_balance({'type': 'swap'})
            self.total_balance = float(bal['total'].get('USDT', 0))
            if self.total_balance == 0: self.total_balance = float(bal['free'].get('USDT', 0))
            return self.total_balance
        except: return 0.0

    def sync(self):
        try:
            since = int(self.ts[-1]) + 1 if len(self.ts) > 0 else self.ex.milliseconds() - (MAX_HISTORY * 60 * 1000)
            chunk_e = self.ex.fetch_ohlcv("ETH/USDT:USDT", '1m', since=since, limit=1000)
            chunk_b = self.ex.fetch_ohlcv("BTC/USDT:USDT", '1m', since=since, limit=1000)
            tickers = self.ex.fetch_tickers(["ETH/USDT:USDT", "BTC/USDT:USDT"])
            self.last_price_eth = tickers["ETH/USDT:USDT"]["last"]; self.last_price_btc = tickers["BTC/USDT:USDT"]["last"]
            
            if chunk_e and chunk_b:
                df_e = pd.DataFrame(chunk_e, columns=['ts','o','h','l','c','v'])
                df_b = pd.DataFrame(chunk_b, columns=['ts','o','h','l','c','v'])
                merged = pd.merge(df_e, df_b, on='ts', suffixes=('_e','_b')).dropna()
                new_r = merged['c_e'].values / (merged['c_b'].values + 1e-9)
                new_h = merged['h_e'].values / (merged['l_b'].values + 1e-9)
                new_l = merged['l_e'].values / (merged['h_b'].values + 1e-9)
                new_ts = merged['ts'].values
                for i in range(len(new_ts)):
                    if len(self.ts) == 0 or new_ts[i] > self.ts[-1]:
                        self.ts = np.append(self.ts, new_ts[i]); self.ratios = np.append(self.ratios, new_r[i])
                        self.highs = np.append(self.highs, new_h[i]); self.lows = np.append(self.lows, new_l[i])
                if len(self.ts) > MAX_HISTORY:
                    self.ratios = self.ratios[-MAX_HISTORY:]; self.highs = self.highs[-MAX_HISTORY:]
                    self.lows = self.lows[-MAX_HISTORY:]; self.ts = self.ts[-MAX_HISTORY:]
                self._save_cache()
            if len(self.ratios) > 0: self.ratios[-1] = self.last_price_eth / (self.last_price_btc + 1e-9)
            return True
        except: return False

# --- 🤖 BITGET PETARDA BOT (v5.9.1 SYNC) ---
class BitgetPetardaBot:
    def __init__(self, bot_id, dna, exchange):
        self.bot_id = bot_id; self.dna = dna; self.exchange = exchange
        self.pos = 0; self.equity = 0.0; self.trades = 0
        self.ent_p = 0.0; self.sl_p = 0.0; self.tp_p = 0.0; self.hold_time = 0
        self.pending_sig = 0; self.pending_p = 0.0; self.active_lev = 1.0
        self.load_state()

    def update_equity(self, total_bal):
        if total_bal > 0: self.equity = total_bal

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    s = json.load(f).get(self.bot_id, {})
                    for k, v in s.items(): setattr(self, k, v)
            except: pass

    def save_state(self):
        all_s = {}
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f: all_s = json.load(f)
            except: pass
        all_s[self.bot_id] = {k: v for k, v in self.__dict__.items() if k not in ['exchange', 'dna']}
        with open(STATE_FILE, "w") as f: json.dump(all_s, f, indent=4)

    def execute_order(self, side, order_type, amount_usdt, z_val=None, eth_price=None):
        try:
            self.exchange.cancel_all_orders(TRADE_SYMBOL)
            curr_eth_p = eth_price if eth_price else self.exchange.fetch_ticker(TRADE_SYMBOL)['last']
            base_lev = self.dna.get("leverage", 10.0); self.active_lev = base_lev
            if self.dna.get("dynamic_leverage", 0) >= 1 and z_val:
                conf = (abs(z_val) / self.dna.get("z_score_entry", 1.2))
                self.active_lev *= min(conf, self.dna.get("confidence_multiplier", 1.0))
            self.active_lev = min(self.active_lev, self.dna.get("max_leverage_cap", 18.5))
            try: self.exchange.set_leverage(int(self.active_lev), TRADE_SYMBOL)
            except: pass
            p_amount = float(self.exchange.amount_to_precision(TRADE_SYMBOL, (amount_usdt * self.active_lev * 0.95) / curr_eth_p))
            if p_amount < 0.01: return False
            if order_type.lower() == "market": order = self.exchange.create_order(TRADE_SYMBOL, 'market', side.lower(), p_amount)
            else: order = self.exchange.create_order(TRADE_SYMBOL, 'limit', side.lower(), p_amount, self.exchange.price_to_precision(TRADE_SYMBOL, curr_eth_p))
            logger.warning(f"[{self.bot_id}] {side} {p_amount} ETH | {int(self.active_lev)}x")
            return True
        except Exception as e: logger.error(f"Exec Error: {e}"); return False

    def tick(self, manager):
        if len(manager.ratios) < 500: return
        z, rsi, vol, trend = get_indicators(manager.ratios, manager.highs, manager.lows, self.dna)
        if self.pos != 0:
            self.hold_time += 1; exited = False; exit_v = manager.ratios[-1]
            if self.pos == 1:
                if manager.lows[-1] < self.sl_p: exited=True; exit_v=self.sl_p
                elif self.dna.get("tp_enabled") and manager.highs[-1] > self.tp_p: exited=True; exit_v=self.tp_p
            else:
                if manager.highs[-1] > self.sl_p: exited=True; exit_v=self.sl_p
                elif self.dna.get("tp_enabled") and manager.lows[-1] < self.tp_p: exited=True; exit_v=self.tp_p
            if self.hold_time >= self.dna.get("max_hold_time", 6000): exited=True; exit_v=manager.ratios[-1]
            if exited:
                if self.execute_order("SELL" if self.pos==1 else "BUY", "MARKET", self.equity, z_val=z, eth_price=manager.last_price_eth):
                    p_raw = (exit_v / self.ent_p - 1) if self.pos == 1 else (1 - exit_v / self.ent_p)
                    fee_r = 0.0006 if self.dna.get("order_type") == "MARKET" else 0.0002
                    # NOMINAL FEE SYNC v5.9: Leverage * (pnl - fee * (2 + pnl))
                    self.equity *= (1 + self.active_lev * (p_raw - fee_r * (2.0 + p_raw)))
                    self.trades += 1; self.pos = 0; self.hold_time = 0; self.save_state()
            else:
                dp = manager.ratios[-1] - manager.ratios[-2] if len(manager.ratios)>1 else 0
                sl_mv = dp * self.dna.get("sl_move_multiplier", 0); tp_mv = dp * self.dna.get("tp_move_multiplier", 0)
                buffer = max(0.00001, self.dna.get("sl_dip_buffer_pct", 0.0005))
                if self.pos == 1:
                    self.sl_p = max(self.sl_p, min(self.sl_p + sl_mv, manager.ratios[-1] * (1 - buffer)))
                    self.tp_p += tp_mv
                else:
                    self.sl_p = min(self.sl_p, max(self.sl_p + sl_mv, manager.ratios[-1] * (1 + buffer)))
                    self.tp_p += tp_mv
        if self.pos == 0:
            if self.pending_sig != 0:
                if (self.pending_sig==1 and manager.lows[-1] < self.pending_p) or (self.pending_sig==-1 and manager.highs[-1] > self.pending_p):
                    if self.execute_order("BUY" if self.pending_sig==1 else "SELL", "MARKET", self.equity, z_val=z, eth_price=manager.last_price_eth):
                        self.pos = self.pending_sig; self.ent_p = self.pending_p; self.hold_time = 0
                        sl_d = self.dna["stop_loss_pct"]; tp_d = self.dna["take_profit_pct"]
                        self.sl_p = self.ent_p * (1 - sl_d) if self.pos==1 else self.ent_p * (1 + sl_d)
                        self.tp_p = self.ent_p * (1 + tp_d) if self.pos==1 else self.ent_p * (1 - tp_d)
                        self.save_state()
                self.pending_sig = 0
            ma_ok = (self.dna.get("use_ma_filter") == 0) or (manager.ratios[-1] > trend if z < 0 else manager.ratios[-1] < trend)
            if vol <= self.dna.get("volatility_threshold", 0.01) and ma_ok:
                if z <= -self.dna["z_score_entry"] and rsi <= self.dna["rsi_threshold"]:
                    self.pending_sig, self.pending_p = 1, manager.ratios[-1] * 0.9998
                elif z >= self.dna["z_score_entry"] and rsi >= (100 - self.dna["rsi_threshold"]):
                    self.pending_sig, self.pending_p = -1, manager.ratios[-1] * 1.0002
                if self.pending_sig != 0: self.execute_order("BUY" if self.pending_sig==1 else "SELL", "LIMIT", self.equity, z_val=z, eth_price=manager.last_price_eth)

def main():
    logger.add("bitget_petarda.log", rotation="10 MB")
    exchange = ccxt.bitget({'apiKey': API_KEY, 'secret': SECRET, 'password': PASSWORD, 'enableRateLimit': True, 'options': {'defaultType': 'linear'}})
    try: exchange.set_position_mode(False, TRADE_SYMBOL); exchange.cancel_all_orders(TRADE_SYMBOL)
    except: pass
    manager = GlobalDataManager(exchange)
    real_bal = manager.sync_balance()
    with open(DNA_FILE, "r") as f: bot = BitgetPetardaBot(DNA_FILE, json.load(f), exchange); bot.update_equity(real_bal)
    logger.success(f"--- 🚀 PETARDA v5.9.1 | HYPER-SYNCED ---")
    while True:
        try:
            if manager.sync():
                real_bal = manager.sync_balance(); bot.update_equity(real_bal); bot.tick(manager)
                z, r, v, t = get_indicators(manager.ratios, manager.highs, manager.lows, bot.dna)
                mode = "LONG" if bot.pos==1 else ("SHORT" if bot.pos==-1 else "IDLE")
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Z:{z:+.2f} | RSI:{r:.1f} | BAL:${real_bal:.2f} | {mode}")
            time.sleep(15)
        except Exception as e: logger.error(f"Error: {e}"); time.sleep(10)

if __name__ == "__main__": main()
