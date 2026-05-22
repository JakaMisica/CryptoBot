import ccxt
import pandas as pd
import numpy as np
import json
import time
import os
import threading
from datetime import datetime
from dotenv import load_dotenv

# Import our custom components 
import sys
sys.path.append("..") 
from data_loader import DataLoader
from bot import TradingBot

# --- CONFIG ---
load_dotenv()
ACCESS_KEY = os.getenv("MEXC_ACCESS_KEY")
SECRET_KEY = os.getenv("MEXC_SECRET_KEY")
DNA_FILE = "active_dna.json"

# SAFETY SETTINGS
LIVE_MODE = False  # Set to True for real money
LEVERAGE = 25      # Hardcoded 25x for real money trading

# SYMBOLS
CCXT_BTC = "BTC/USDT:USDT" 
CCXT_ETH = "ETH/USDT:USDT"

class RealMoneyTrader:
    def __init__(self):
        print("--- INITIALIZING REAL MONEY TRADER (COMPOUNDING EDITION) ---")
        self.exchange = ccxt.mexc({
            'apiKey': ACCESS_KEY,
            'secret': SECRET_KEY,
            'options': {
                'defaultType': 'swap',
                'adjustForSymmetry': True
            }
        })
        
        self.loader = DataLoader()
        raw_dna = self.load_dna()
        self.bot = TradingBot(dna=raw_dna)
        self.dna = self.bot.dna
        
        # State
        self.pos = 0 # 1=Long Ratio, -1=Short Ratio
        self.entry_ratio = 0.0
        self.btc_p = 0.0
        self.eth_p = 0.0
        self.current_ratio = 0.0
        self.wallet_balance = 1.0 # Track actual money
        
        # Indicators
        self.z = 0.0
        self.rsi = 50.0
        self.trend = 0.0
        self.vol = 0.0
        
        self.is_running = True
        self.lock = threading.Lock()
        
        # Immediate Balance/Price Init
        self.sync_account()

    def load_dna(self):
        if not os.path.exists(DNA_FILE):
             return {}
        with open(DNA_FILE, "r") as f:
            data = json.load(f)
            if 'trend_ma' in data: data['trend_ma_period'] = data['trend_ma']
            return data

    def sync_account(self):
        """Fetches latest prices and wallet balance."""
        try:
            # 1. Fetch Balance
            if LIVE_MODE:
                bal = self.exchange.fetch_balance()
                self.wallet_balance = float(bal.get('USDT', {}).get('free', 1.0))
            else:
                # In Dry Run, we start with 1.0 and track internally
                pass

            # 2. Fetch Prices
            tickers = self.exchange.fetch_tickers([CCXT_BTC, CCXT_ETH])
            with self.lock:
                self.btc_p = tickers[CCXT_BTC]['last']
                self.eth_p = tickers[CCXT_ETH]['last']
                if self.eth_p > 0:
                    self.current_ratio = self.btc_p / self.eth_p
            return True
        except: return False

    def account_poller(self):
        """Background thread to keep balance and prices fresh."""
        while self.is_running:
            self.sync_account()
            time.sleep(2.0)

    def calculate_indicators(self, df):
        try:
            ratios = df['close_1'] / df['close_2']
            s = pd.Series(ratios)
            win = int(self.dna.get('lookback_window', 12))
            mean = s.rolling(window=win).mean()
            std = s.rolling(window=win).std()
            z_scores = (s - mean) / (std + 1e-9)
            
            delta = s.diff()
            rsi_p = int(self.dna.get('rsi_period', 10))
            up, down = delta.copy(), delta.copy()
            up[up < 0] = 0; down[down > 0] = 0
            roll_up = up.rolling(window=rsi_p).mean()
            roll_down = down.abs().rolling(window=rsi_p).mean()
            rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9)))))
            
            trend_val = int(self.dna.get('trend_ma_period', 50))
            trend_ma = s.rolling(window=trend_val).mean()
            vol = s.pct_change().rolling(window=int(self.dna.get('volatility_lookback', 20))).std()
            
            return z_scores.iloc[-1], rsi.iloc[-1], trend_ma.iloc[-1], vol.iloc[-1], ratios.iloc[-1]
        except:
            return self.z, self.rsi, self.trend, self.vol, self.current_ratio

    def execute_trade(self, side):
        # Always use 100% of current wallet balance for compounding!
        trade_amount = self.wallet_balance 
        
        if not LIVE_MODE:
            print(f"\n[DRY-RUN] ENTER {'LONG' if side==1 else 'SHORT'} RATIO @ {self.current_ratio:.4f} (Amount: ${trade_amount:.2f})")
            self.pos, self.entry_ratio = side, self.current_ratio
            return

        try:
            notional = (trade_amount / 2) * LEVERAGE
            btc_q = round(notional / self.btc_p, 4)
            eth_q = round(notional / self.eth_p, 3)
            ot = 'market' if self.dna.get('order_type') == 'MARKET' else 'limit'
            
            if side == 1: # Long Ratio -> Long BTC, Short ETH
                self.exchange.create_order(CCXT_BTC, ot, 'buy', btc_q, self.btc_p if ot=='limit' else None)
                self.exchange.create_order(CCXT_ETH, ot, 'sell', eth_q, self.eth_p if ot=='limit' else None)
            else: # Short Ratio -> Short BTC, Long ETH
                self.exchange.create_order(CCXT_BTC, ot, 'sell', btc_q, self.btc_p if ot=='limit' else None)
                self.exchange.create_order(CCXT_ETH, ot, 'buy', eth_q, self.eth_p if ot=='limit' else None)
            
            self.pos, self.entry_ratio = side, self.current_ratio
            print(f"[LIVE SUCCESS] Opened {side} with ${trade_amount:.2f}")
        except Exception as e: print(f"[TRADE ERROR] {e}")

    def close_positions(self):
        if not LIVE_MODE:
            # Simulate PnL update for dry run balance
            pnl_pct = (self.current_ratio / self.entry_ratio - 1) * LEVERAGE if self.pos == 1 else (self.entry_ratio / self.current_ratio - 1) * LEVERAGE
            self.wallet_balance *= (1 + pnl_pct)
            print(f"\n[DRY-RUN] EXIT RATIO @ {self.current_ratio:.4f} | Final Wallet: ${self.wallet_balance:.4f}")
            self.pos = 0; return

        try:
            print("[LIVE] Closing all positions...")
            for symbol in [CCXT_BTC, CCXT_ETH]:
                pos = self.exchange.fetch_position(symbol)
                if float(pos.get('contracts', 0)) > 0:
                    side = 'sell' if pos['side'] == 'long' else 'buy'
                    self.exchange.create_order(symbol, 'market', side, pos['contracts'], params={'reduceOnly': True})
            self.pos = 0
            time.sleep(2) # Wait for balance to update
            self.sync_account()
            print("[SUCCESS] Positions Closed.")
        except Exception as e: print(f"[CLOSE ERROR] {e}")

    def main_loop(self):
        print(f"[TRADER] Starting. Targeting 25x Leverage. Compounding: ON")
        threading.Thread(target=self.account_poller, daemon=True).start()
        
        while self.is_running:
            try:
                now = datetime.utcnow()
                if now.second != 0: 
                    time.sleep(0.5); continue
                
                df = self.loader.get_pair_data("BTC/USDT", "ETH/USDT", 1)
                if df.empty: continue
                
                with self.lock:
                    self.z, self.rsi, self.trend, self.vol, last_r = self.calculate_indicators(df)
                    
                    if self.pos != 0:
                        # Real-time PNL calculation (Leveraged)
                        move = (last_r / self.entry_ratio) - 1 if self.pos == 1 else (self.entry_ratio / last_r) - 1
                        pnl_leveraged = move * LEVERAGE
                        
                        should_exit = False
                        if move >= self.dna.get('take_profit_pct', 0.1): should_exit = True
                        elif move <= -self.dna.get('stop_loss_pct', 0.05): should_exit = True
                        elif (self.pos == 1 and self.z >= self.dna.get('z_score_exit', 0.5)): should_exit = True
                        elif (self.pos == -1 and self.z <= -self.dna.get('z_score_exit', 0.5)): should_exit = True
                        if should_exit: self.close_positions()

                    if self.pos == 0:
                        l_sig = self.z <= -self.dna.get('z_score_entry') and self.rsi <= self.dna.get('rsi_threshold')
                        s_sig = self.z >= self.dna.get('z_score_entry') and self.rsi >= (100 - self.dna.get('rsi_threshold', 70))
                        if l_sig and last_r < self.trend: l_sig = False
                        if s_sig and last_r > self.trend: s_sig = False
                        if (l_sig or s_sig) and self.vol <= self.dna.get('volatility_threshold', 1.0):
                            self.execute_trade(1 if l_sig else -1)
                
                self.print_dashboard()
                time.sleep(1.5)
            except Exception: time.sleep(1)

    def print_dashboard(self):
        status = "FLAT" if self.pos == 0 else ("LONG" if self.pos == 1 else "SHORT")
        pnl_str = ""
        if self.pos != 0:
            pnl_m = (self.current_ratio / self.entry_ratio - 1) if self.pos == 1 else (self.entry_ratio / self.current_ratio - 1)
            pnl_str = f" | PNL: {pnl_m*LEVERAGE*100:+.2f}%"
            
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Z:{self.z:5.2f} | RSI:{self.rsi:3.0f} | Ratio:{self.current_ratio:.4f} | Wallet: ${self.wallet_balance:.2f} | State: {status}{pnl_str}")

if __name__ == "__main__":
    t = RealMoneyTrader()
    t.main_loop()
