import ccxt
import os
import json
import time
import gc
import pandas as pd
import numpy as np
from loguru import logger
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# --- ⚙️ PHEMEX CONFIGURATION ---
API_KEY = os.getenv("PHEMEX_API_KEY", "")
SECRET = os.getenv("PHEMEX_SECRET", "")

# TRADING SETTINGS
TRADE_SYMBOL = "ETH/USDT:USDT" 
DNA_FILE = "currentchampino copy 5petarda.json"
STATE_FILE = "phemex_bot_states.json"
MAX_HISTORY = 5000 
HISTORY_CACHE = "phemex_candle_history.csv"

if os.name == 'nt':
    DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "phemex_liveBot.txt")
else:
    DESKTOP_PATH = os.path.expanduser("~/phemex_liveBot.txt")

# --- 📊 INDICATOR ENGINE (RUST v5.9 HYPER-SYNC) ---
def get_indicators(ratios, highs, lows, dna):
    r_ser = pd.Series(ratios)
    
    # 1. Z-Score Sync (Matches Rust calc_std with divisor n-1)
    win = int(dna.get("lookback_window"))
    sma = r_ser.rolling(win).mean()
    std = r_ser.rolling(win).std() 
    z = (ratios[-1] - sma.iloc[-1]) / (std.iloc[-1] + 1e-9)
    
    # 2. RSI Sync (Matches Rust calc_rsi_sma)
    rsi_p = int(dna.get("rsi_period"))
    delta = r_ser.diff()
    up = delta.where(delta > 0, 0.0).rolling(rsi_p).sum()
    dn = -delta.where(delta < 0, 0.0).rolling(rsi_p).sum()
    ag = up / rsi_p
    al = dn / rsi_p
    rsi = 100 - (100 / (1 + ag.iloc[-1] / (al.iloc[-1] + 1e-9)))
    
    # 3. Volatility Sync (Matches Rust Double-Pass Percentage Absolute Change STD)
    v_win = int(dna.get("volatility_lookback"))
    pct_c = r_ser.pct_change().abs()
    v_std = pct_c.rolling(v_win).std()
    vol = v_std.iloc[-1]
    
    # 4. Trend Sync (Standard SMA)
    ma_p = int(dna.get("trend_ma_period"))
    trend = r_ser.rolling(ma_p).mean().iloc[-1]
    
    return z, rsi, vol, trend

# --- 🌐 GLOBAL DATA MANAGER ---
class GlobalDataManager:
    def __init__(self, exchange):
        self.ex = exchange
        self.ratios = np.array([]); self.highs = np.array([]); self.lows = np.array([])
        self.ts = np.array([]); self.last_price_eth = 0.0; self.last_price_btc = 0.0
        self.total_balance = 0.0; self._load_cache()

    def _load_cache(self):
        if os.path.exists(HISTORY_CACHE):
            try:
                df = pd.read_csv(HISTORY_CACHE)
                self.ts = df['ts'].values.copy()
                self.ratios = df['r'].values.copy()
                self.highs = df['h'].values.copy()
                self.lows = df['l'].values.copy()
            except: pass

    def _save_cache(self):
        try:
            pd.DataFrame({'ts': self.ts, 'r': self.ratios, 'h': self.highs, 'l': self.lows}).to_csv(HISTORY_CACHE, index=False)
        except: pass

    def sync_balance(self):
        try:
            bal = self.ex.fetch_balance({'type': 'swap'})
            self.total_balance = float(bal['total']['USDT']) if 'total' in bal and 'USDT' in bal['total'] else float(bal.get('USDT', {}).get('total', 0))
            return self.total_balance
        except: return 0.0

    def sync(self):
        try:
            # --- LOOPING SYNC (Warmup Fix) ---
            if len(self.ts) < MAX_HISTORY:
                logger.info(f"📡 Syncing history... Current: {len(self.ts)}/{MAX_HISTORY}")
                since = int(self.ts[-1]) + 1 if len(self.ts) > 0 else self.ex.milliseconds() - (MAX_HISTORY * 60 * 1000)
                limit = 1000
                
                # Fetch up to 5 chunks to fill 5,000 candles
                for _ in range(5):
                    chunk_e = self.ex.fetch_ohlcv("ETH/USDT:USDT", '1m', since=since, limit=limit)
                    chunk_b = self.ex.fetch_ohlcv("BTC/USDT:USDT", '1m', since=since, limit=limit)
                    if not chunk_e or not chunk_b: break
                    
                    df_e = pd.DataFrame(chunk_e, columns=['ts','o','h','l','c','v'])
                    df_b = pd.DataFrame(chunk_b, columns=['ts','o','h','l','c','v'])
                    merged = pd.merge(df_e, df_b, on='ts', suffixes=('_e','_b')).dropna()
                    
                    for i in range(len(merged)):
                        t = merged['ts'].values[i]
                        if len(self.ts) == 0 or t > self.ts[-1]:
                            self.ts = np.append(self.ts, t)
                            self.ratios = np.append(self.ratios, merged['c_e'].values[i]/merged['c_b'].values[i])
                            self.highs = np.append(self.highs, merged['h_e'].values[i]/merged['l_b'].values[i])
                            self.lows = np.append(self.lows, merged['l_e'].values[i]/merged['h_b'].values[i])
                    
                    since = chunk_e[-1][0] + 1
                    if len(self.ts) >= MAX_HISTORY: break
                    time.sleep(0.1) # Avoid rate limits during startup
                
                self._save_cache()
            
            # Real-time update
            tickers = self.ex.fetch_tickers(["ETH/USDT:USDT", "BTC/USDT:USDT"])
            self.last_price_eth = tickers["ETH/USDT:USDT"]["last"]; self.last_price_btc = tickers["BTC/USDT:USDT"]["last"]
            if len(self.ratios) > 0: self.ratios[-1] = self.last_price_eth / (self.last_price_btc + 1e-9)
            return True
        except Exception as e:
            logger.error(f"Phemex Sync Error: {e}"); return False

# --- 🤖 PHEMEX PETARDA BOT (v5.9.2 HYPER-SYNC) ---
class PhemexPetardaBot:
    def __init__(self, bot_id, dna, exchange):
        self.bot_id = bot_id; self.dna = dna; self.exchange = exchange
        self.pos = 0; self.equity = 0.0; self.trades = 0; self.active_lev = 1.0
        self.ent_p = 0.0; self.sl_p = 0.0; self.tp_p = 0.0; self.hold_time = 0
        self.pending_sig = 0; self.pending_p = 0.0; self.load_state()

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
            
            # --- LIQUIDATION SHIELD & LEVERAGE SYNC ---
            base_lev = self.dna.get("leverage", 10.0)
            self.active_lev = min(base_lev, self.dna.get("max_leverage_cap", 18.5))
            
            if self.dna.get("dynamic_leverage", 0) >= 1 and z_val:
                conf = (abs(z_val) / self.dna.get("z_score_entry", 1.2))
                self.active_lev *= min(conf, self.dna.get("confidence_multiplier", 1.0))
            
            self.active_lev = max(1.0, self.active_lev)
            try: self.exchange.set_leverage(int(self.active_lev), TRADE_SYMBOL)
            except: pass
            
            p_amount = float(self.exchange.amount_to_precision(TRADE_SYMBOL, (amount_usdt * self.active_lev * 0.90) / curr_eth_p))
            if p_amount <= 0: return False
            
            if order_type.lower() == "market":
                order = self.exchange.create_order(TRADE_SYMBOL, 'market', side.lower(), p_amount)
            else:
                # --- MAKER OFFSET (0.02% away from market) ---
                offset = 0.0002
                target_p = curr_eth_p * (1 - offset) if side.lower() == "buy" else curr_eth_p * (1 + offset)
                p_price = self.exchange.price_to_precision(TRADE_SYMBOL, target_p)
                
                # Use Phemex Post-Only (timeInForce=PostOnly) to guarantee Maker fee
                params = {'timeInForce': 'PostOnly'}
                order = self.exchange.create_order(TRADE_SYMBOL, 'limit', side.lower(), p_amount, p_price, params)
            
            logger.warning(f"[{self.bot_id}] Phemex {order_type} {side} {p_amount} ETH | {int(self.active_lev)}x @ {p_price if order_type=='limit' else 'MKT'}")
            return True
        except Exception as e: logger.error(f"Exec Error: {e}"); return False

    def tick(self, manager):
        # 1. Warmup Sync (Rust Rule: indicator_max + 500)
        warmup = max(int(self.dna.get("lookback_window")), int(self.dna.get("rsi_period")), int(self.dna.get("trend_ma_period")), int(self.dna.get("volatility_lookback"))) + 500
        if len(manager.ratios) < warmup: return
        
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
                    fee_r = 0.0006; slippage = 0.0005 # Rust v5.9 sync
                    self.equity *= (1 + self.active_lev * (p_raw - fee_r * (2.0 + p_raw + slippage)))
                    self.trades += 1; self.pos = 0; self.hold_time = 0; self.save_state()
            else:
                # 2. Aggressive Exit & Trailing Sync v5.9
                dp = manager.ratios[-1] - manager.ratios[-2]
                sl_mv = dp * self.dna.get("sl_move_multiplier", 0); tp_mv = dp * self.dna.get("tp_move_multiplier", 0)
                t_mv = manager.ratios[-1] * self.dna.get("sl_time_move_pct", 0)
                buffer = max(0.00001, self.dna.get("sl_dip_buffer_pct", 0.0005))
                
                # Aggressive Slide Rule
                agg = self.dna.get("z_exit_aggression", 0)
                s_exit = (agg > 0.1 and abs(z) < (1.0 / (agg + 1e-9)))

                if self.pos == 1:
                    n_sl = self.sl_p + sl_mv + t_mv
                    if s_exit: n_sl = max(n_sl, manager.ratios[-1] * (1 - buffer))
                    self.sl_p = max(self.sl_p, min(n_sl, manager.ratios[-1] * (1 - buffer)))
                    self.tp_p += tp_mv
                else:
                    n_sl = self.sl_p + sl_mv - t_mv
                    if s_exit: n_sl = min(n_sl, manager.ratios[-1] * (1 + buffer))
                    self.sl_p = min(self.sl_p, max(n_sl, manager.ratios[-1] * (1 + buffer)))
                    self.tp_p += tp_mv

        if self.pos == 0:
            if self.pending_sig != 0:
                if (self.pending_sig==1 and manager.lows[-1] < self.pending_p) or (self.pending_sig==-1 and manager.highs[-1] > self.pending_p):
                    if self.execute_order("BUY" if self.pending_sig==1 else "SELL", "MARKET", self.equity, z_val=z, eth_price=manager.last_price_eth):
                        self.pos = self.pending_sig; self.ent_p = self.pending_p
                        self.sl_p = self.ent_p * (1 - self.dna["stop_loss_pct"]) if self.pos==1 else self.ent_p * (1 + self.dna["stop_loss_pct"])
                        self.tp_p = self.ent_p * (1 + self.dna["take_profit_pct"]) if self.pos==1 else self.ent_p * (1 - self.dna["take_profit_pct"])
                        self.hold_time = 0; self.save_state()
                self.pending_sig = 0
            
            ma_ok = (self.dna.get("use_ma_filter") == 0) or (manager.ratios[-1] > trend if z < 0 else manager.ratios[-1] < trend)
            if vol <= self.dna.get("volatility_threshold", 0.01) and ma_ok:
                if z <= -self.dna["z_score_entry"] and rsi <= self.dna["rsi_threshold"]:
                    self.pending_sig, self.pending_p = 1, manager.ratios[-1] * 0.9998
                elif z >= self.dna["z_score_entry"] and rsi >= (100 - self.dna["rsi_threshold"]):
                    self.pending_sig, self.pending_p = -1, manager.ratios[-1] * 1.0002
                if self.pending_sig != 0: self.execute_order("BUY" if self.pending_sig==1 else "SELL", "LIMIT", self.equity, z_val=z, eth_price=manager.last_price_eth)

def main():
    logger.add("phemex_petarda.log", rotation="10 MB")
    
    # Phemex V3 Unified Account Configuration
    exchange = ccxt.phemex({
        'apiKey': API_KEY, 
        'secret': SECRET, 
        'enableRateLimit': True, 
        'options': {
            'defaultType': 'swap', 
            'settlementCurrency': 'USDT'
        }
    })
    
    # Try to verify API
    try:
        logger.info("📡 Checking Phemex API permissions...")
        bal = exchange.fetch_balance({'type': 'swap'})
        logger.success("✅ Phemex API Authentication Successful!")
    except Exception as e:
        logger.error(f"❌ Phemex API Authentication Failed: {e}")
        logger.warning("👉 Check if your IP 148.116.107.229 is whitelisted and Secret Key is correct.")

    try: exchange.cancel_all_orders(TRADE_SYMBOL)
    except: pass
    manager = GlobalDataManager(exchange)
    real_bal = manager.sync_balance()
    with open(DNA_FILE, "r") as f: bot = PhemexPetardaBot(DNA_FILE, json.load(f), exchange); bot.update_equity(real_bal)
    logger.success(f"--- 🚀 PHEMEX v5.9.2 | ALL-IN HYPER-SYNCED ---")
    while True:
        try:
            if manager.sync():
                real_bal = manager.sync_balance(); bot.update_equity(real_bal); bot.tick(manager)
                z, r, v, t = get_indicators(manager.ratios, manager.highs, manager.lows, bot.dna)
                mode = "LONG" if bot.pos==1 else ("SHORT" if bot.pos==-1 else "IDLE")
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Phemex | Z:{z:+.2f} | RSI:{r:.1f} | BAL:${real_bal:.2f} | {mode}")
            time.sleep(15)
        except Exception as e: logger.error(f"Error: {e}"); time.sleep(10)

if __name__ == "__main__": main()
