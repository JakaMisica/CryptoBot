import pandas as pd
import numpy as np
import json
import os
from data_loader import DataLoader
from bot import TradingBot
import config

def diagnose():
    DNA_FILE = "valitadionBot.json"
    with open(DNA_FILE, "r") as f:
        dna = json.load(f)
    bot = TradingBot(dna=dna)
    
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    
    if data.empty:
        print("Data empty!")
        return

    ratios = (data['close_1'] / data['close_2']).values
    timestamps = data.index
    
    # Matching indicators from validate_champion.py
    s = pd.Series(ratios)
    win = int(bot.dna['lookback_window'])
    mean = s.rolling(window=win).mean().values.copy()
    std = s.rolling(window=win).std().values.copy()
    std[np.isnan(std)] = 1e-6
    z_scores = (ratios - mean) / (std + 1e-9)
    
    delta = s.diff()
    rsi_p = bot.dna['rsi_period']
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0; down[down > 0] = 0
    roll_up = up.rolling(window=rsi_p).mean()
    roll_down = down.abs().rolling(window=rsi_p).mean()
    rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9))))).values
    
    trend_ma = s.rolling(window=int(bot.dna['trend_ma_period'])).mean().values
    vol = s.pct_change().rolling(window=int(bot.dna['volatility_lookback'])).std().values
    
    target_time_dt = pd.Timestamp("2025-03-19 10:31:00")
    start_search = target_time_dt - pd.Timedelta(minutes=5)
    end_search = target_time_dt + pd.Timedelta(minutes=5)
    
    print(f"Data resolution check around {target_time_dt}:")
    
    for i in range(len(timestamps)):
        ts = timestamps[i]
        if ts.tz is not None: ts = ts.replace(tzinfo=None)
        if start_search <= ts <= end_search:
            print(f"[{ts}] Ratio: {ratios[i]:.4f}")
    
    # Rest of simulation logic...
    equity = 1.0; pos = 0; ent_p = 0; ent_idx = 0; active_leverage = 1.0
    start_idx = int(max(win, rsi_p, bot.dna['volatility_lookback'], bot.dna['trend_ma_period'])) + 1
    
    for i in range(start_idx, len(ratios)):
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        ts = timestamps[i]
        if ts.tz is not None: ts = ts.replace(tzinfo=None)
        
        if pos != 0:
            price_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            cur_pnl = price_m * active_leverage
            
            if start_search <= ts <= end_search:
                print(f"  -> PNL: {cur_pnl:.4f} | Lev: {active_leverage:.2f}")

            if cur_pnl <= -0.03:
                print(f"!!! LIQUIDATED AT {ts} !!!")
                pos = 0; continue

            # Exits
            time_h = i - ent_idx
            if time_h >= bot.dna['max_hold_time'] or \
               (pos == 1 and cur_z >= bot.dna['z_score_exit']) or \
               (pos == -1 and cur_z <= -bot.dna['z_score_exit']) or \
               cur_pnl <= -bot.dna['stop_loss_pct']:
                pos = 0

        if pos == 0:
            vol_ok = cur_vol <= bot.dna['volatility_threshold']
            l_sig = cur_z <= -bot.dna['z_score_entry'] and cur_rsi <= bot.dna['rsi_threshold']
            s_sig = cur_z >= bot.dna['z_score_entry'] and cur_rsi >= (100 - bot.dna['rsi_threshold'])
            if l_sig and cur_r < cur_trend: l_sig = False
            if s_sig and cur_r > cur_trend: s_sig = False
            
            if (l_sig or s_sig) and vol_ok:
                active_leverage = bot.dna['leverage']
                if bot.dna['dynamic_leverage'] == 1:
                    conf = abs(cur_z) / bot.dna['z_score_entry']
                    active_leverage *= min(conf, bot.dna['confidence_multiplier'])
                active_leverage = min(active_leverage, 200.0)
                pos = 1 if l_sig else -1
                ent_p = cur_r; ent_idx = i
                
                if start_search - pd.Timedelta(hours=1) <= ts <= end_search:
                    print(f"[{ts}] ENTRY {'LONG' if pos==1 else 'SHORT'} at {ent_p:.4f} | Lev: {active_leverage:.2f} | Z: {cur_z:.2f} | RSI: {cur_rsi:.1f}")

if __name__ == "__main__":
    diagnose()
