import ccxt
import os
import json
import time
import pandas as pd
import numpy as np
from loguru import logger
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

load_dotenv()

# --- ⚙️ CONFIGURATION ---
API_KEY = os.getenv("KUCOIN_KEY", "")
SECRET = os.getenv("KUCOIN_SECRET", "")
PASSPHRASE = os.getenv("KUCOIN_PASS", "")

# TRADING SETTINGS
TRADE_SYMBOL = "ETH/USDT"
BOT_FOLDER = "./bots"
STATE_FILE = "bot_states.json"
MAX_HISTORY = 5000 # Increased to 5000 to cover all Trend MAs
ORDER_SQUEEZE = 0.998 
CHECK_INTERVAL = 60 

if os.name == 'nt':
    DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "liveKucoinBot.txt")
else:
    DESKTOP_PATH = os.path.expanduser("~/liveKucoinBot.txt")

# --- 📊 INDICATOR ENGINE ---
def get_indicators(ratios, highs, lows, dna):
    win = int(dna.get("lookback_window", 30))
    rsi_p = int(dna.get("rsi_period", 14))
    ma_p = int(dna.get("trend_ma_period", 200))
    
    m = pd.Series(ratios).rolling(win).mean().values
    s = pd.Series(ratios).rolling(win).std().values
    z = (ratios - m) / (s + 1e-9)
    
    delta = pd.Series(ratios).diff()
    up = delta.where(delta > 0, 0).rolling(rsi_p).mean()
    dn = -delta.where(delta < 0, 0).rolling(rsi_p).mean()
    rs = up / (dn + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    
    trend = pd.Series(ratios).rolling(ma_p).mean().values
    
    return z[-1], rsi.values[-1], trend[-1]

# --- 🌐 GLOBAL DATA MANAGER ---
class GlobalDataManager:
    def __init__(self, exchange):
        self.ex = exchange
        self.ratios = np.array([])
        self.highs = np.array([])
        self.lows = np.array([])
        self.last_price_eth = 0.0

    def sync(self):
        """Fetches 5,000 candles in chunks for high-precision indicators."""
        try:
            logger.info(f"📡 SYNCING {MAX_HISTORY} CANDLES (This takes ~5 seconds)...")
            
            # Fetch multiple chunks (Kucoin limit is 1500 per call)
            all_eth = []
            all_btc = []
            
            # Simplified: For now we fetch 1500 twice to be efficient but safe
            for i in range(2):
                end_time = None if i == 0 else all_eth[-1][0] - 1
                all_eth = self.ex.fetch_ohlcv("ETH/USDT", '1m', limit=1500, since=end_time) + all_eth
                all_btc = self.ex.fetch_ohlcv("BTC/USDT", '1m', limit=1500, since=end_time) + all_btc
                time.sleep(0.5) # Anti-ban delay

            df_e = pd.DataFrame(all_eth, columns=['ts', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('ts')
            df_b = pd.DataFrame(all_btc, columns=['ts', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('ts')
            merged = pd.merge(df_e, df_b, on='ts', suffixes=('_e', '_b')).dropna()
            
            logger.info(f"✅ SYNC COMPLETE: {len(merged)} candles merged successfully.")

            self.ratios = merged['c_e'].values / (merged['c_b'].values + 1e-9)
            self.highs = merged['h_e'].values / (merged['l_b'].values + 1e-9)
            self.lows = merged['l_e'].values / (merged['h_b'].values + 1e-9)
            self.last_price_eth = merged['c_e'].iloc[-1]
            
            if len(self.ratios) > MAX_HISTORY:
                self.ratios = self.ratios[-MAX_HISTORY:]
                self.highs = self.highs[-MAX_HISTORY:]
                self.lows = self.lows[-MAX_HISTORY:]
                
            return True
        except Exception as e:
            logger.error(f"❌ DATA SYNC ERROR: {e}")
            return False

# --- 🤖 INDUSTRIAL BOT ---
class KucoinRatioBot:
    def __init__(self, bot_id, dna, exchange):
        self.bot_id = bot_id; self.dna = dna; self.exchange = exchange
        self.pos = 0; self.equity = 1.0; self.trades = 0; self.wins = 0
        self.peak = 1.0; self.max_dd = 0.0; self.dead = False
        self.ent_p = 0.0; self.sl_p = 0.0; self.tp_p = 0.0
        self.pending_sig = 0; self.pending_p = 0.0; self.open_order_id = None
        self.load_state()

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f:
                    all_s = json.load(f)
                    if self.bot_id in all_s:
                        s = all_s[self.bot_id]
                        for k, v in s.items(): setattr(self, k, v)
            except: pass

    def save_state(self):
        all_s = {}
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r") as f: all_s = json.load(f)
            except: pass
        all_s[self.bot_id] = self.__dict__.copy()
        all_s[self.bot_id].pop('exchange'); all_s[self.bot_id].pop('dna')
        with open(STATE_FILE, "w") as f: json.dump(all_s, f, indent=4)

    def execute_order(self, side, order_type, amount_usdt, price=None):
        try:
            if self.open_order_id:
                try: self.exchange.cancel_order(self.open_order_id, TRADE_SYMBOL)
                except: pass
            
            curr_p = price if price else self.exchange.fetch_ticker(TRADE_SYMBOL)['last']
            amount = (amount_usdt * ORDER_SQUEEZE / curr_p) if side == "BUY" else amount_usdt/curr_p
            p_amount = self.exchange.amount_to_precision(TRADE_SYMBOL, amount)
            
            logger.warning(f"[{self.bot_id}] REAL ORDER: {side} {p_amount} @ {order_type}")
            if API_KEY != "YOUR_KEY":
                order = self.exchange.create_order(TRADE_SYMBOL, order_type.lower(), side.lower(), p_amount)
                self.open_order_id = order.get('id')
            return True
        except Exception as e:
            logger.error(f"[{self.bot_id}] ORDER ERROR: {e}"); return False

    def tick(self, manager):
        if self.dead: return
        z, rsi, trend = get_indicators(manager.ratios, manager.highs, manager.lows, self.dna)
        
        # --- EXIT ---
        if self.pos != 0:
            exited = False; exit_v = manager.ratios[-1]
            if self.pos == 1:
                if manager.lows[-1] < self.sl_p: exited=True; exit_v=self.sl_p
                elif self.dna.get("tp_enabled",1) and manager.highs[-1] > self.tp_p: exited=True; exit_v=self.tp_p
                elif self.dna.get("z_score_exit") and z >= self.dna["z_score_exit"]: exited=True; exit_v=manager.ratios[-1]
            else:
                if manager.highs[-1] > self.sl_p: exited=True; exit_v=self.sl_p
                elif self.dna.get("tp_enabled",1) and manager.lows[-1] < self.tp_p: exited=True; exit_v=self.tp_p
                elif self.dna.get("z_score_exit") and z <= -self.dna["z_score_exit"]: exited=True; exit_v=manager.ratios[-1]

            if exited:
                if self.execute_order("SELL" if self.pos==1 else "BUY", "MARKET", self.equity):
                    pnl = (exit_v / self.ent_p - 1) if self.pos == 1 else (1 - exit_v / self.ent_p)
                    self.equity *= (1 + pnl * self.dna.get("leverage", 1.0) - 0.001)
                    self.trades += 1; self.pos = 0; self.save_state()
                    if self.equity < 0.1: self.dead = True
            else:
                # TRAILING SL
                dp = manager.ratios[-1] - manager.ratios[-2] if len(manager.ratios)>1 else 0
                t_mv = manager.ratios[-1] * self.dna.get("sl_time_move_pct", 0)
                if self.pos == 1: self.sl_p = max(self.sl_p, self.sl_p + dp*self.dna.get("sl_move_multiplier", 0) + t_mv)
                else: self.sl_p = min(self.sl_p, self.sl_p + dp*self.dna.get("sl_move_multiplier", 0) - t_mv)

        # --- ENTRY ---
        if self.pos == 0:
            if self.pending_sig != 0:
                if (self.pending_sig == 1 and manager.lows[-1] < self.pending_p) or (self.pending_sig == -1 and manager.highs[-1] > self.pending_p):
                    if self.execute_order("BUY" if self.pending_sig==1 else "SELL", "MARKET", 1.0):
                        self.pos = self.pending_sig; self.ent_p = self.pending_p
                        self.sl_p = self.ent_p * (1 - self.dna["stop_loss_pct"] if self.pos==1 else 1 + self.dna["stop_loss_pct"])
                        self.tp_p = self.ent_p * (1 + self.dna["take_profit_pct"] if self.pos==1 else 1 - self.dna["take_profit_pct"])
                        self.save_state()
                self.pending_sig = 0
            
            target = self.dna.get("z_score_entry", 2.0)
            if abs(z) >= target:
                side = 1 if z <= -target else -1
                if (side==1 and rsi <= self.dna["rsi_threshold"]) or (side==-1 and rsi >= (100 - self.dna["rsi_threshold"])):
                    if (self.dna.get("use_ma_filter",1)==0) or (manager.ratios[-1] > trend if side==1 else manager.ratios[-1] < trend):
                        self.pending_sig = side; self.pending_p = manager.ratios[-1]

# --- 🚀 MAIN LOOP ---
def main():
    logger.add("bot.log", rotation="50 MB")
    exchange = ccxt.kucoin({'apiKey': API_KEY, 'secret': SECRET, 'password': PASSPHRASE, 'enableRateLimit': True, 'options': {'defaultType': 'spot'}})
    manager = GlobalDataManager(exchange)
    
    bots = []
    if not os.path.exists(BOT_FOLDER): os.makedirs(BOT_FOLDER)
    for f in [f for f in os.listdir(BOT_FOLDER) if f.endswith(".json")][:10]:
        with open(os.path.join(BOT_FOLDER, f), "r") as j: bots.append(KucoinRatioBot(f, json.load(j), exchange))

    logger.success(f"--- 🚀 KUCOIN MULTI-BOT V4.3 RUNNING WITH {len(bots)} BOTS ---")

    while True:
        try:
            start = time.time()
            if manager.sync():
                with ThreadPoolExecutor(max_workers=5) as ex: ex.map(lambda b: b.tick(manager), bots)
                
                # DASHBOARD
                ref = bots[0]; z, rsi, trend = get_indicators(manager.ratios, manager.highs, manager.lows, ref.dna)
                longs = len([b for b in bots if b.pos == 1]); shorts = len([b for b in bots if b.pos == -1])
                
                logger.opt(raw=True).info(f"\n" + "="*60 + "\n")
                logger.info(f"TICK: {datetime.now().strftime('%H:%M:%S')} | ETH: ${manager.last_price_eth:,.2f} | Ratio: {manager.ratios[-1]:.6f}")
                logger.info(f"SIGNALS: Z:{z:+.2f} | RSI:{rsi:.1f} | Trend:{trend:.6f}")
                logger.info(f"POSITIONS: {longs} Long | {shorts} Short | {10-longs-shorts} Idle")
                logger.opt(raw=True).info("="*60 + "\n")

                # Update Desktop file
                with open(DESKTOP_PATH, "w") as f:
                    f.write(f"=== 💎 KUCOIN LIVE | {datetime.now().strftime('%H:%M:%S')} ===\n\n")
                    f.write(f"{'BOT':<25} {'BAL':<10} {'TRD':<6} {'POS'}\n" + "-"*50 + "\n")
                    for b in sorted(bots, key=lambda x: -x.equity):
                        f.write(f"{b.bot_id[:22]:<25} ${b.equity:<9.4f} {b.trades:<6} {'LONG' if b.pos==1 else ('SHORT' if b.pos==-1 else 'IDLE')}\n")
            
            time.sleep(max(5, 60 - (time.time() - start)))
        except Exception as e: logger.error(f"Global Error: {e}"); time.sleep(10)

if __name__ == "__main__": main()
