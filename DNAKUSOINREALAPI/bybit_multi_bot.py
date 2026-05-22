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
API_KEY = os.getenv("BYBIT_API_KEY", "")
SECRET = os.getenv("BYBIT_SECRET", "")

# TRADING SETTINGS
TRADE_SYMBOL = "ETH/USDT"
BOT_FOLDER = "./bots"
STATE_FILE = "bot_states.json"
MAX_HISTORY = 5000 
ORDER_SQUEEZE = 0.998 

if os.name == 'nt':
    DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "liveBybitBot.txt")
else:
    DESKTOP_PATH = os.path.expanduser("~/liveBybitBot.txt")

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
        """Fetches 5,000 candles from Bybit in chunks for high-precision indicators."""
        try:
            logger.info(f"📡 SYNCING {MAX_HISTORY} CANDLES FROM BYBIT...")
            all_eth = []
            all_btc = []
            
            # Bybit fetch_ohlcv limit is 1000. Fetch 5 chunks for 5000 candles.
            current_since = self.ex.milliseconds() - (MAX_HISTORY * 60 * 1000)
            
            for i in range(5):
                chunk_eth = self.ex.fetch_ohlcv("ETH/USDT", '1m', since=current_since, limit=1000)
                chunk_btc = self.ex.fetch_ohlcv("BTC/USDT", '1m', since=current_since, limit=1000)
                
                if not chunk_eth or not chunk_btc:
                    break
                
                all_eth += chunk_eth
                all_btc += chunk_btc
                
                # Move 'since' to the last candle + 1ms
                current_since = chunk_eth[-1][0] + 1
                time.sleep(0.1) # Tiny delay to respect rate limits

            df_e = pd.DataFrame(all_eth, columns=['ts', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('ts')
            df_b = pd.DataFrame(all_btc, columns=['ts', 'o', 'h', 'l', 'c', 'v']).drop_duplicates('ts')
            merged = pd.merge(df_e, df_b, on='ts', suffixes=('_e', '_b')).sort_values('ts').dropna()
            
            if len(merged) < 500:
                logger.warning(f"⚠️ LOW HISTORY: Only {len(merged)} candles. Some indicators may fail!")
            else:
                logger.info(f"✅ BYBIT SYNC OK: {len(merged)} candles merged.")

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
            logger.error(f"❌ BYBIT DATA ERROR: {e}")
            return False

# --- 🤖 INDUSTRIAL BOT ---
class BybitRatioBot:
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

    def cancel_all_orders(self):
        """Safety: Kill any ghost orders on the exchange."""
        try:
            self.exchange.cancel_all_orders(TRADE_SYMBOL)
            self.open_order_id = None
        except: pass

    def execute_order(self, side, order_type, amount_usdt, price=None, z_val=None):
        """Industrial Execution: Precision, Squeeze, and Dynamic Leverage Scaling."""
        try:
            self.cancel_all_orders()
            time.sleep(0.1) # Small delay for exchange stability
            
            ticker = self.exchange.fetch_ticker(TRADE_SYMBOL)
            curr_p = price if price else ticker['last']
            
            # --- DYNAMIC LEVERAGE CALCULATION ---
            base_lev = self.dna.get("leverage", 1.0)
            final_lev = base_lev
            
            if self.dna.get("dynamic_leverage", 0) > 0 and z_val:
                target = self.dna.get("z_score_entry", 2.0)
                confidence = abs(z_val - target) # How far past the threshold are we?
                mult = self.dna.get("confidence_multiplier", 1.0)
                final_lev = base_lev * (1 + (confidence * mult))
                # Cap it
                final_lev = min(final_lev, self.dna.get("max_leverage_cap", 25.0))
            
            # Use 99.7% of equity for margin to handle fees
            leveraged_equity = amount_usdt * final_lev
            amount = (leveraged_equity * 0.997) / curr_p
            
            p_amount = self.exchange.amount_to_precision(TRADE_SYMBOL, amount)
            p_price = self.exchange.price_to_precision(TRADE_SYMBOL, curr_p)
            
            # --- BYBIT API CALL ---
            try:
                # Set leverage on the exchange BEFORE the order
                self.exchange.set_leverage(int(final_lev), TRADE_SYMBOL)
                logger.info(f"[{self.bot_id}] Leverage set to {int(final_lev)}x (Dynamic)")
            except Exception as le_err:
                logger.debug(f"[{self.bot_id}] Leverage set info: {le_err}")
            
            if order_type.lower() == "market":
                order = self.exchange.create_order(TRADE_SYMBOL, 'market', side.lower(), p_amount)
            else:
                order = self.exchange.create_order(TRADE_SYMBOL, 'limit', side.lower(), p_amount, p_price)
            
            self.open_order_id = order.get('id')
            logger.warning(f"[{self.bot_id}] {side} {p_amount} {TRADE_SYMBOL} @ {order_type} | LEV: {int(final_lev)}x")
            return True
        except Exception as e:
            logger.error(f"[{self.bot_id}] EXECUTION FAILED: {e}"); return False

    def tick(self, manager):
        if self.dead: return
        if len(manager.ratios) < 500: return
        
        z, rsi, trend = get_indicators(manager.ratios, manager.highs, manager.lows, self.dna)
        if np.isnan(z): return

        # --- EXIT LOGIC ---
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
                if self.execute_order("SELL" if self.pos==1 else "BUY", "MARKET", self.equity, z_val=z):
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

        # --- ENTRY LOGIC ---
        if self.pos == 0:
            # Ghost Order Protection: If we had a signal but it's now weak, cancel order
            if self.pending_sig != 0:
                if abs(z) < self.dna.get("z_score_entry", 2.0) * 0.8:
                    logger.info(f"[{self.bot_id}] Signal weakened. Cancelling Ghost Order.")
                    self.pending_sig = 0
                    self.cancel_all_orders()
                    return

                if (self.pending_sig == 1 and manager.lows[-1] < self.pending_p) or (self.pending_sig == -1 and manager.highs[-1] > self.pending_p):
                    if self.execute_order("BUY" if self.pending_sig==1 else "SELL", "MARKET", self.equity, z_val=z):
                        self.pos = self.pending_sig; self.ent_p = self.pending_p
                        self.sl_p = self.ent_p * (1 - self.dna["stop_loss_pct"] if self.pos==1 else 1 + self.dna["stop_loss_pct"])
                        self.tp_p = self.ent_p * (1 + self.dna["take_profit_pct"] if self.pos==1 else 1 - self.dna["take_profit_pct"])
                        self.save_state()
                self.pending_sig = 0
            
            target = self.dna.get("z_score_entry", 2.0)
            if abs(z) >= target:
                side = 1 if z <= -target else -1
                if (side==1 and rsi <= self.dna["rsi_threshold"]) or (side==-1 and rsi >= (100 - self.dna["rsi_threshold"])):
                    # MA Filter is the 'Sideways' protection (High MA = only trade with trend)
                    if (self.dna.get("use_ma_filter",1)==0) or (manager.ratios[-1] > trend if side==1 else manager.ratios[-1] < trend):
                        self.pending_sig = side; self.pending_p = manager.ratios[-1]
                        self.execute_order("BUY" if side==1 else "SELL", "LIMIT", self.equity, price=self.pending_p, z_val=z)

# --- 🚀 MAIN LOOP ---
def main():
    logger.add("bybit_bot.log", rotation="50 MB")
    
    # 1. API Initialization
    exchange = ccxt.bybit({
        'apiKey': API_KEY, 'secret': SECRET,
        'enableRateLimit': True, 
        'options': {'defaultType': 'linear', 'adjustForTimeDifference': True} 
    })
    
    # 2. Clock Sync Verification
    try:
        server_time = exchange.fetch_time()
        diff = abs(server_time - (time.time() * 1000))
        if diff > 1000:
            logger.warning(f"⚠️ SERVER CLOCK DRIFT: {diff}ms difference. Auto-adjusting...")
    except Exception as e:
        logger.error(f"Time sync check failed: {e}")

    manager = GlobalDataManager(exchange)
    
    bots = []
    if not os.path.exists(BOT_FOLDER): os.makedirs(BOT_FOLDER)
    dna_files = [f for f in os.listdir(BOT_FOLDER) if f.endswith(".json")]
    for f in dna_files[:10]:
        try:
            with open(os.path.join(BOT_FOLDER, f), "r") as j: 
                bots.append(BybitRatioBot(f, json.load(j), exchange))
        except: logger.error(f"Failed to load bot {f}")

    logger.success(f"--- 🚀 BYBIT FUTURES MULTI-BOT V5.2 PRO-GRADE ---")

    while True:
        try:
            start_t = time.time()
            if manager.sync():
                # Share data across bots
                with ThreadPoolExecutor(max_workers=5) as ex:
                    ex.map(lambda b: b.tick(manager), bots)
                
                # Terminal Dashboard
                ref = bots[0]; z_ref, rsi_ref, trend_ref = get_indicators(manager.ratios, manager.highs, manager.lows, ref.dna)
                longs = len([b for b in bots if b.pos == 1])
                shorts = len([b for b in bots if b.pos == -1])
                
                print(f"\n" + "="*50)
                print(f" TICK: {datetime.now().strftime('%H:%M:%S')} | ETH: ${manager.last_price_eth:,.2f}")
                print(f" INDICATORS: Z:{z_ref:+.2f} | RSI:{rsi_ref:.1f} | Trend:{trend_ref:.5f}")
                print(f" STATUS: {longs} Long | {shorts} Short | {10-longs-shorts} Idle")
                print("="*50)

                # Update Desktop UI
                with open(DESKTOP_PATH, "w") as f:
                    f.write(f"=== 💎 BYBIT PRODUCTION | {datetime.now().strftime('%H:%M:%S')} ===\n\n")
                    f.write(f"{'BOT':<23} {'BAL':<10} {'TRD':<6} {'POS'}\n" + "-"*50 + "\n")
                    for b in sorted(bots, key=lambda x: -x.equity):
                        pos_str = "LONG" if b.pos==1 else ("SHORT" if b.pos==-1 else "IDLE")
                        f.write(f"{b.bot_id[:20]:<23} ${b.equity:<9.4f} {b.trades:<6} {pos_str}\n")
            
            # Precise 60s loop
            sleep_time = max(5, 60 - (time.time() - start_t))
            time.sleep(sleep_time)

        except ccxt.NetworkError:
            logger.error("Connection lost. Reconnecting in 30s..."); time.sleep(30)
        except ccxt.RateLimitExceeded:
            logger.error("Rate Limit! Cooling down 60s..."); time.sleep(60)
        except Exception as e:
            logger.error(f"CRITICAL ERROR: {e}"); time.sleep(10)

if __name__ == "__main__":
    main()
