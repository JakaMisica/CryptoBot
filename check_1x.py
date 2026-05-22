import pandas as pd
import numpy as np
import json
import os
from data_loader import DataLoader
from bot import TradingBot
import config

def check_1x():
    DNA_FILE = "TestDiferentLeveragesbot.json"
    with open(DNA_FILE, "r") as f:
        dna = json.load(f)
    bot = TradingBot(dna=dna)
    
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    
    ratios = (data['close_1'] / data['close_2']).values
    
    s = pd.Series(ratios)
    win = int(bot.dna['lookback_window'])
    mean = s.rolling(window=win).mean().values.copy()
    std = s.rolling(window=win).std().values.copy()
    std[np.isnan(std)] = 1e-6
    z_scores = (ratios - mean) / (std + 1e-9)
    
    # Sim Variables
    equity = 1.0; peak = 1.0; max_dd = 0.0
    pos = 0; ent_p = 0
    leverage = 1.0
    
    start_i = 2000 # Skip start
    for i in range(start_i, len(ratios)):
        cur_z, cur_r = z_scores[i], ratios[i]
        
        if pos != 0:
            pnl = ((cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1) * leverage
            if (pos == 1 and cur_z >= bot.dna['z_score_exit']) or (pos == -1 and cur_z <= -bot.dna['z_score_exit']):
                equity *= (1 + pnl); pos = 0
        
        if pos == 0:
            if cur_z <= -bot.dna['z_score_entry']:
                pos = 1; ent_p = cur_r
            elif cur_z >= bot.dna['z_score_entry']:
                pos = -1; ent_p = cur_r
        
        cur_equity = equity
        if pos != 0:
            pnl = ((cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1) * leverage
            cur_equity = equity * (1 + pnl)
            
        if cur_equity > peak: peak = cur_equity
        dd = (peak - cur_equity) / peak
        if dd > max_dd: 
            max_dd = dd
            
    print(f"1x Leverage Results (No Rules):")
    print(f"Final Equity: {equity:.4f}")
    print(f"Max Drawdown: {max_dd*100:.2f}%")

if __name__ == "__main__":
    check_1x()
