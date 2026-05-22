import ccxt
import pandas as pd
import numpy as np
import json
import time
import os
import threading
import websockets
import asyncio
from datetime import datetime
from data_loader import DataLoader
from bot import TradingBot
import config

# --- CONFIG ---
DNA_FILE = "TestDiferentLeveragesbot.json"
DRY_RUN = True  # MANDATORY DRY RUN
BASE_SYMBOL = "BTC/USDT"
QUOTE_SYMBOL = "ETH/USDT"
LEVERAGE = 30.0
INITIAL_WALLET = 1.0 

class MEXCTrader:
    def __init__(self):
        self.loader = DataLoader()
        self.dna = self.load_dna()
        self.bot = TradingBot(dna=self.dna)
        
        # Virtual Account State
        self.wallet = INITIAL_WALLET
        self.pos = 0 
        self.entry_price = 0.0
        self.entry_time = None
        
        # Real-time Price State
        self.current_ratio = 0.0
        self.current_btc = 0.0
        self.current_eth = 0.0
        
        # Technical State (Indicators)
        self.cur_z = 0.0
        self.cur_rsi = 0.0
        self.cur_trend = 0.0
        self.cur_vol = 0.0
        
        # Threading & Control
        self.lock = threading.Lock()
        self.is_running = True
        
        # Initialize prices from REST immediately
        self.init_prices()

    def load_dna(self):
        if not os.path.exists(DNA_FILE):
            raise FileNotFoundError(f"DNA file {DNA_FILE} not found!")
        with open(DNA_FILE, "r") as f:
            return json.load(f)

    def init_prices(self):
        """Fetches initial prices from REST API to avoid 0.00 starts."""
        print("[REST] Initializing prices...")
        try:
            btc = self.loader.mexc.fetch_ticker(BASE_SYMBOL)
            eth = self.loader.mexc.fetch_ticker(QUOTE_SYMBOL)
            with self.lock:
                self.current_btc = btc['last']
                self.current_eth = eth['last']
                self.current_ratio = self.current_btc / self.current_eth
            print(f"[REST] Initial Prices: BTC=${self.current_btc} ETH=${self.current_eth}")
        except Exception as e:
            print(f"[REST Error] Could not init prices: {e}")

    def calculate_indicators(self, df):
        try:
            ratios = df['close_1'] / df['close_2']
            s = pd.Series(ratios)
            
            # Z-Score
            win = int(self.bot.dna['lookback_window'])
            mean = s.rolling(window=win).mean()
            std = s.rolling(window=win).std()
            z_scores = (s - mean) / (std + 1e-9)
            
            # RSI
            delta = s.diff()
            rsi_p = int(self.bot.dna['rsi_period'])
            up, down = delta.copy(), delta.copy()
            up[up < 0] = 0; down[down > 0] = 0
            roll_up = up.rolling(window=rsi_p).mean()
            roll_down = down.abs().rolling(window=rsi_p).mean()
            rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9)))))
            
            # Trend
            trend_ma = s.rolling(window=int(self.bot.dna['trend_ma_period'])).mean()
            
            # Volatility
            vol = s.pct_change().rolling(window=int(self.bot.dna['volatility_lookback'])).std()
            
            return z_scores.iloc[-1], rsi.iloc[-1], trend_ma.iloc[-1], vol.iloc[-1], ratios.iloc[-1]
        except Exception as e:
            print(f"[Math Error] {e}")
            return 0.0, 50.0, 0.0, 0.0, 0.0

    async def mexc_websocket_listener(self):
        """Listens for real-time prices with robust heartbeat/ping."""
        uri = "wss://wbs.mexc.com/ws"
        while self.is_running:
            try:
                async with websockets.connect(uri) as websocket:
                    sub_msg = {
                        "method": "SUBSCRIPTION",
                        "params": [
                            "spot@public.miniTickers.v3.api@BTCUSDT@UTC+8",
                            "spot@public.miniTickers.v3.api@ETHUSDT@UTC+8"
                        ]
                    }
                    await websocket.send(json.dumps(sub_msg))
                    print(f"[WS] {datetime.now().strftime('%H:%M:%S')} - Connected")
                    
                    # Heartbeat Task
                    async def send_ping():
                        while self.is_running:
                            try:
                                await websocket.send(json.dumps({"method": "PING"}))
                                await asyncio.sleep(20)
                            except: break

                    asyncio.create_task(send_ping())

                    while self.is_running:
                        res = await asyncio.wait_for(websocket.recv(), timeout=30)
                        data = json.loads(res)
                        
                        if 'd' in data:
                            d = data['d']
                            symbol = data['s']
                            price = float(d['p'])
                            
                            with self.lock:
                                if symbol == "BTCUSDT": self.current_btc = price
                                elif symbol == "ETHUSDT": self.current_eth = price
                                
                                if self.current_btc > 0 and self.current_eth > 0:
                                    self.current_ratio = self.current_btc / self.current_eth
                                    if self.pos != 0:
                                        pnl_move = (self.current_ratio / self.entry_price) - 1 if self.pos == 1 else (self.entry_price / self.current_ratio) - 1
                                        if (pnl_move * LEVERAGE) <= -0.99:
                                            print(f"\n[!!!] LIQUIDATED @ {self.current_ratio:.4f}")
                                            self.wallet = 0.0; self.pos = 0
            except Exception as e:
                print(f"[WS Reconnecting...] {e}")
                await asyncio.sleep(5)

    def run_strategy_tick(self):
        print("[Trader] Initializing historical warmup...")
        try:
            self.history = self.loader.get_pair_data(BASE_SYMBOL, QUOTE_SYMBOL, 1)
        except Exception as e:
            print(f"[Startup Error] Data sync failed: {e}")

        while self.is_running:
            try:
                # Wait for next minute boundary
                now = datetime.utcnow()
                wait_time = 60 - now.second + 0.1
                time.sleep(wait_time)
                
                # Fetch only latest data (fast sync)
                latest_data = self.loader.get_pair_data(BASE_SYMBOL, QUOTE_SYMBOL, 1)
                
                if not latest_data.empty:
                    with self.lock:
                        self.cur_z, self.cur_rsi, self.cur_trend, self.cur_vol, last_ratio = self.calculate_indicators(latest_data)
                    
                        # Handle Logic
                        if self.pos != 0:
                            base_m = (last_ratio / self.entry_price) - 1 if self.pos == 1 else (self.entry_price / last_ratio) - 1
                            should_exit = False
                            if base_m >= self.bot.dna['take_profit_pct']: should_exit = True
                            elif base_m <= -self.bot.dna['stop_loss_pct']: should_exit = True
                            elif (self.pos == 1 and self.cur_z >= self.bot.dna['z_score_exit']): should_exit = True
                            elif (self.pos == -1 and self.cur_z <= -self.bot.dna['z_score_exit']): should_exit = True
                            
                            if should_exit:
                                final_pnl = base_m * LEVERAGE
                                self.wallet *= (1 + final_pnl)
                                print(f"\n[Trade Ended] {final_pnl:+.4%} | Wallet: ${self.wallet:.4f}")
                                self.pos = 0
                        
                        if self.pos == 0 and self.wallet > 0.0001:
                            l_sig = self.cur_z <= -self.dna['z_score_entry'] and self.cur_rsi <= self.dna['rsi_threshold']
                            s_sig = self.cur_z >= self.dna['z_score_entry'] and self.cur_rsi >= (100 - self.dna['rsi_threshold'])
                            if l_sig and last_ratio < self.cur_trend: l_sig = False
                            if s_sig and last_ratio > self.cur_trend: s_sig = False
                            
                            if (l_sig or s_sig) and self.cur_vol <= self.dna.get('volatility_threshold', 1.0):
                                self.pos = 1 if l_sig else -1
                                self.entry_price = last_ratio
                                side = "LONG" if l_sig else "SHORT"
                                print(f"\n[ENTER {side}] @ {self.entry_price:.4f} (Z={self.cur_z:.2f})")

                self.print_status()
                
            except Exception as e:
                print(f"[Strategy Error] {e}")
                time.sleep(5)

    def print_status(self):
        print("-" * 50)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Z:{self.cur_z:6.2f} | RSI:{self.cur_rsi:4.1f} | Ratio:{self.current_ratio:.4f}")
        if self.pos != 0:
            move = (self.current_ratio / self.entry_price) - 1 if self.pos == 1 else (self.entry_price / self.current_ratio) - 1
            print(f" POSITION: {'LONG' if self.pos==1 else 'SHORT'} | PNL: {move*LEVERAGE:+.2%}")
        print(f" WALLET: ${self.wallet:.4f}")

def main():
    trader = MEXCTrader()
    threading.Thread(target=trader.run_strategy_tick, daemon=True).start()
    asyncio.run(trader.mexc_websocket_listener())

if __name__ == "__main__":
    main()
