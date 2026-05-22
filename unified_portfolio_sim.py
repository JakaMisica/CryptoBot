import pandas as pd
import numpy as np
import json
import os
import random
from data_loader import DataLoader
from bot import TradingBot
import config

# --- CONFIG ---
DNA_FILE = "TestDiferentLeveragesbot.json"
START_BALANCE = 1.0  # USDT

# The user's requested allocation (Total = 1.0)
PORTFOLIO_CONFIG = [
    {"lev": 10,  "weight": 0.20},
    {"lev": 20,  "weight": 0.20},
    {"lev": 30,  "weight": 0.10},
    {"lev": 50,  "weight": 0.10},
    {"lev": 70,  "weight": 0.10},
    {"lev": 100, "weight": 0.10},
    {"lev": 150, "weight": 0.10},
    {"lev": 200, "weight": 0.10}
]

def run_dynamic_rebalance_sim():
    print("--- DYNAMIC REBALANCING MULTI-LEVERAGE SIMULATION ---")
    print("Strategy: Split TotalWallet by % BEFORE EVERY TRADE. Sum buckets AFTER EVERY TRADE.")
    print("Note: Riskier tiers get re-funded from safer tier profits after a wipe.")
    
    # 1. Load DNA
    if not os.path.exists(DNA_FILE):
        print(f"Error: {DNA_FILE} not found!")
        return
    with open(DNA_FILE, "r") as f:
        dna_raw = json.load(f)
    bot = TradingBot(dna=dna_raw)
    dna = bot.dna
    
    # 2. Load Data
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    if data.empty: return

    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios = c1 / c2
    r_highs, r_lows = h1 / l2, l1 / h2
    
    s = pd.Series(ratios)
    win = int(dna['lookback_window'])
    mean = s.rolling(window=win).mean().values.copy()
    std = s.rolling(window=win).std().values.copy()
    std[np.isnan(std)] = 1e-6
    z_scores = (ratios - mean) / (std + 1e-9)
    
    delta = s.diff()
    rsi_p = dna['rsi_period']
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0; down[down > 0] = 0
    roll_up = up.rolling(window=rsi_p).mean()
    roll_down = down.abs().rolling(window=rsi_p).mean()
    rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9))))).values
    
    trend_ma = s.rolling(window=int(dna['trend_ma_period'])).mean().values
    vol = s.pct_change().rolling(window=int(dna['volatility_lookback'])).std().values
    
    # Costs
    EXIT_FEE = 0.0001 # 0.01%
    
    # Simulation State
    total_wallet = START_BALANCE
    buckets = [0.0] * len(PORTFOLIO_CONFIG)
    bucket_wiped_in_trade = [False] * len(PORTFOLIO_CONFIG)
    
    pos = 0; ent_p = 0; ent_idx = 0
    start_i = int(max(win, rsi_p, dna['volatility_lookback'], dna['trend_ma_period'])) + 1
    
    total_trades = 0
    total_tier_wipes = [0] * len(PORTFOLIO_CONFIG)

    print(f"Simulating {len(ratios)} minutes...")

    for i in range(start_i, len(ratios)):
        if total_wallet <= 0: break
        
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        
        if pos != 0:
            # 1. Intra-trade WIPE CHECK (Wick based)
            # If a tier wipes, THAT PORTION of the total wallet is gone for this trade.
            if pos == 1: base_m = (r_lows[i] / ent_p) - 1
            else: base_m = (ent_p / r_highs[i]) - 1
            
            for b_idx, sub in enumerate(PORTFOLIO_CONFIG):
                if not bucket_wiped_in_trade[b_idx]:
                    tier_pnl = base_m * sub["lev"]
                    if tier_pnl <= -0.99:
                        buckets[b_idx] = 0.0 # Busted for this trade
                        bucket_wiped_in_trade[b_idx] = True
                        total_tier_wipes[b_idx] += 1

            # 2. Master EXIT Logic (Close based)
            base_real_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            
            time_h = i - ent_idx
            should_exit = False
            if time_h >= dna['max_hold_time']: should_exit = True
            elif (pos == 1 and cur_z >= dna['z_score_exit']) or (pos == -1 and cur_z <= -dna['z_score_exit']): should_exit = True
            elif base_real_m >= dna['take_profit_pct']: should_exit = True
            elif base_real_m <= -dna['stop_loss_pct']: should_exit = True
            
            if should_exit:
                # Close all non-wiped buckets
                for b_idx, sub in enumerate(PORTFOLIO_CONFIG):
                    if not bucket_wiped_in_trade[b_idx]:
                        tier_pnl = base_real_m * sub["lev"]
                        buckets[b_idx] *= (1 + tier_pnl)
                        buckets[b_idx] *= (1 - EXIT_FEE)
                
                # RE-COLLECT all money into the main wallet
                total_wallet = sum(buckets)
                pos = 0
                total_trades += 1
                
        # ENTRY SIGNAL -> RE-SPLIT Main Wallet into buckets
        if pos == 0 and total_wallet > 1e-6:
            vol_ok = cur_vol <= dna['volatility_threshold']
            l_sig = cur_z <= -dna['z_score_entry'] and cur_rsi <= dna['rsi_threshold']
            s_sig = cur_z >= dna['z_score_entry'] and cur_rsi >= (100 - dna['rsi_threshold'])
            if l_sig and cur_r < cur_trend: l_sig = False
            if s_sig and cur_r > cur_trend: s_sig = False
            
            if (l_sig or s_sig) and vol_ok:
                target_p = cur_r
                fill = True
                if dna['order_type'] == "LIMIT":
                    if l_sig and r_lows[i] > target_p: fill = False
                    if s_sig and r_highs[i] < target_p: fill = False
                
                if fill:
                    # FRESH SPLIT: Allocate total_wallet into buckets for this trade
                    for b_idx, sub in enumerate(PORTFOLIO_CONFIG):
                        buckets[b_idx] = total_wallet * sub["weight"]
                        bucket_wiped_in_trade[b_idx] = False # Reset for new trade
                    
                    ent_p = target_p
                    ent_idx = i; pos = 1 if l_sig else -1
                    # Total wallet is now distributed into buckets

    print("\n--- SIMULATION COMPLETE ---")
    print(f"Total Trades Taken: {total_trades}")
    print(f"Initial Seed: ${START_BALANCE:.2f}")
    
    print("\nTier Performance (Total Wipes during year):")
    for b_idx, sub in enumerate(PORTFOLIO_CONFIG):
        print(f"  {sub['lev']:3d}x Leverage: Wiped {total_tier_wipes[b_idx]:4d} times (Re-funded from wallet)")

    res_str = f"${total_wallet:,.2f}" if total_wallet < 1e12 else (f"${total_wallet:.2e}")
    print("-" * 45)
    print(f"FINAL TOTAL WALLET: {res_str}")
    if total_wallet > 0:
        print(f"Total Growth: {((total_wallet/START_BALANCE)-1)*100:,.1f}%")

if __name__ == "__main__":
    run_dynamic_rebalance_sim()
