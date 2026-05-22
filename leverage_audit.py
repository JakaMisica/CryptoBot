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
TIERS = [1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200]

def run_leveraged_simulation(base_dna, data, leverage):
    # Stabilize DNA
    random.seed(42)
    bot = TradingBot(dna=base_dna)
    dna = bot.dna
    
    # Setup Data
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
    
    # FEES (MEXC)
    ENTRY_FEE = 0.0000 # Limit Entry (No fee)
    EXIT_FEE = 0.0001 # 0.01% conservative for Limit exit or slippage
    
    # Simulation
    comp_equity = 1.0; peak = 1.0; dd = 0.0
    wipes = 0; trades = 0; pos = 0; ent_p = 0; ent_idx = 0
    start_i = int(max(win, rsi_p, dna['volatility_lookback'], dna['trend_ma_period'])) + 1
    
    for i in range(start_i, len(ratios)):
        if comp_equity <= 0: break
            
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        
        if pos != 0:
            # Wick check for liquidation
            if pos == 1: ext_m = (r_lows[i] / ent_p) - 1
            else: ext_m = (ent_p / r_highs[i]) - 1
            
            # WIPE CHECK
            if ext_m * leverage <= -0.99:
                comp_equity = 0.0; wipes += 1; break
            
            # EXIT CHECK
            real_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            real_pnl = real_m * leverage
            
            time_h = i - ent_idx
            if real_pnl >= dna['take_profit_pct'] or \
               time_h >= dna['max_hold_time'] or \
               (pos == 1 and cur_z >= dna['z_score_exit']) or \
               (pos == -1 and cur_z <= -dna['z_score_exit']) or \
               real_pnl <= -dna['stop_loss_pct']:
                
                comp_equity *= (1 + real_pnl); comp_equity *= (1 - EXIT_FEE)
                pos = 0; trades += 1
                if comp_equity > peak: peak = comp_equity
                cur_dd = (peak - comp_equity) / peak if peak > 0 else 0
                if cur_dd > dd: dd = cur_dd

        # ENTRY SIGNAL AND FILL in minute 'i'
        if pos == 0 and comp_equity > 0.01:
            vol_ok = cur_vol <= dna['volatility_threshold']
            l_sig = cur_z <= -dna['z_score_entry'] and cur_rsi <= dna['rsi_threshold']
            s_sig = cur_z >= dna['z_score_entry'] and cur_rsi >= (100 - dna['rsi_threshold'])
            if l_sig and cur_r < cur_trend: l_sig = False
            if s_sig and cur_r > cur_trend: s_sig = False
            
            if (l_sig or s_sig) and vol_ok:
                # Limit Fill Check
                target_p = cur_r 
                fill = True
                if dna['order_type'] == "LIMIT":
                    # Must touch the close of the current minute
                    if l_sig and r_lows[i] > target_p: fill = False
                    if s_sig and r_highs[i] < target_p: fill = False
                
                if fill:
                    ent_p = target_p
                    ent_idx = i; pos = 1 if l_sig else -1
                    comp_equity *= (1 - ENTRY_FEE)

    return comp_equity, wipes, dd, trades

def main():
    print("--- MEXC ZERO-FEE LIMIT AUDIT (PRODUCTION READY) ---")
    print(f"Logic: Limit Entry (0%) | Safety Limit/Slippage Exit (0.01%)")
    
    with open(DNA_FILE, "r") as f:
        dna = json.load(f)
    
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    
    print(f"\n{'Lev':<5} | {'Final Money':<15} | {'Trades':<8} | {'Status'}")
    print("-" * 45)
    
    for lev in TIERS:
        money, wipes, dd, trades = run_leveraged_simulation(dna, data, lev)
        money_str = f"${money:,.2f}" if money < 1e9 else f"${money:.2e}"
        status = "ALIVE ✅" if money > 0 else "WIPED 💀"
        print(f"{lev:<5}x | {money_str:<15} | {trades:<8} | {status}")

if __name__ == "__main__":
    main()
