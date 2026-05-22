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
TIERS = [1, 2, 3, 5, 10, 20, 30, 50, 70, 100, 150, 200]
FIXED_USDT_PER_TRADE = 1.0 

# User's Custom Portfolio Split
PORTFOLIO_SPLIT = {
    10: 0.20,
    20: 0.20,
    30: 0.10,
    50: 0.10,
    70: 0.10,
    100: 0.10,
    150: 0.10,
    200: 0.10
}

def run_simulation(base_dna, data, leverage, compound=False, start_balance=1.0):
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
    win_len = int(dna['lookback_window'])
    mean = s.rolling(window=win_len).mean().values.copy()
    std = s.rolling(window=win_len).std().values.copy()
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
    
    # Fees
    ENTRY_FEE = 0.0000 
    EXIT_FEE = 0.0001
    
    equity = start_balance
    total_profit_fixed = 0.0
    wins = 0
    losses = 0
    wipes = 0
    
    pos = 0; ent_p = 0; ent_idx = 0
    start_i = int(max(win_len, rsi_p, dna['volatility_lookback'], dna['trend_ma_period'])) + 1
    
    for i in range(start_i, len(ratios)):
        if compound and equity <= 0: break
            
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        
        if pos != 0:
            # Wick Check (Wipe)
            if pos == 1: ext_m = (r_lows[i] / ent_p) - 1
            else: ext_m = (ent_p / r_highs[i]) - 1
            
            if ext_m * leverage <= -0.99:
                if compound:
                    equity = 0.0
                else:
                    total_profit_fixed -= FIXED_USDT_PER_TRADE
                wipes += 1
                pos = 0; continue
            
            # Regular Check
            real_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            real_pnl = real_m * leverage
            
            time_h = i - ent_idx
            if real_pnl >= dna['take_profit_pct'] or \
               time_h >= dna['max_hold_time'] or \
               (pos == 1 and cur_z >= dna['z_score_exit']) or \
               (pos == -1 and cur_z <= -dna['z_score_exit']) or \
               real_pnl <= -dna['stop_loss_pct']:
                
                trade_res_pct = (1 + real_pnl) * (1 - EXIT_FEE) - 1
                
                if compound:
                    equity *= (1 + trade_res_pct)
                else:
                    dollar_ch = FIXED_USDT_PER_TRADE * trade_res_pct
                    total_profit_fixed += dollar_ch
                
                if trade_res_pct > 0: wins += 1
                else: losses += 1
                pos = 0

        if pos == 0 and (not compound or equity > 0.01):
            if cur_vol <= dna['volatility_threshold']:
                l_sig = cur_z <= -dna['z_score_entry'] and cur_rsi <= dna['rsi_threshold']
                s_sig = cur_z >= dna['z_score_entry'] and cur_rsi >= (100 - dna['rsi_threshold'])
                if l_sig and cur_r < cur_trend: l_sig = False
                if s_sig and cur_r > cur_trend: s_sig = False
                
                if l_sig or s_sig:
                    target_p = cur_r
                    fill = True
                    if dna['order_type'] == "LIMIT":
                        if l_sig and r_lows[i] > target_p: fill = False
                        if s_sig and r_highs[i] < target_p: fill = False
                    
                    if fill:
                        ent_p = target_p
                        ent_idx = i; pos = 1 if l_sig else -1
                        if compound: equity *= (1 - ENTRY_FEE)
                        else: total_profit_fixed -= (FIXED_USDT_PER_TRADE * ENTRY_FEE)

    final_val = equity if compound else total_profit_fixed
    return final_val, wins, losses, wipes

def main():
    print("--- ADVANCED LEVERAGE & PORTFOLIO AUDIT ---")
    with open(DNA_FILE, "r") as f:
        dna = json.load(f)
    
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    
    print(f"\nPhase 1: Win Rate & Trade Frequency Analysis ($1 Fixed Bet)")
    print(f"{'Lev':<5} | {'Profit':<10} | {'Wins':<7} | {'Losses':<7} | {'Win Rate':<8} | {'Total':<7} | {'Wipes'}")
    print("-" * 75)
    
    for lev in TIERS:
        profit, wins, losses, wipes = run_simulation(dna, data, lev, compound=False)
        total = wins + losses
        win_rate = (wins / total * 100) if total > 0 else 0
        print(f"{lev:<5}x | ${profit:<9.2f} | {wins:<7} | {losses:<7} | {win_rate:5.1f}% | {total:<7} | {wipes}")

    print(f"\nWhy do high-leverage bots trade more?")
    print("Because higher leverage makes the 'Take Profit' and 'Stop Loss' lines much closer.")
    print("A 100x bot hits its 5% exit target with only 0.05% price movement.")
    print("This makes trades end faster, allowing the bot to start new ones immediately.")

    print(f"\nPhase 2: Testing Your Custom Portfolio Strategy")
    print("Starting Capital: $1.00 (Split as you requested)")
    print("-" * 50)
    
    total_portfolio_final = 0.0
    for lev, weight in PORTFOLIO_SPLIT.items():
        starting_cash = 1.0 * weight
        final_cash, _, _, wipes = run_simulation(dna, data, lev, compound=True, start_balance=starting_cash)
        
        status = "ALIVE ✅" if final_cash > 0 else "WIPED 💀"
        print(f"  - {int(weight*100):>3}% in {lev:>3}x Leverage: Started ${starting_cash:.2f} -> Final ${final_cash:,.2f} ({status})")
        total_portfolio_final += final_cash

    print("-" * 50)
    print(f"GRAND TOTAL PORTFOLIO VALUE: ${total_portfolio_final:,.2f}")
    print(f"Net Profit: +{((total_portfolio_final / 1.0) - 1)*100:,.1f}%")

if __name__ == "__main__":
    main()
