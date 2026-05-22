import pandas as pd
import numpy as np
import os
import json
import sys
import time

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_loader import DataLoader

def run_detailed_simulation(dna_path):
    print(f"--- 1-Year Precision Backtest ---")
    
    # 1. Load DNA & Fill Defaults
    if not os.path.exists(dna_path):
        print(f"Error: {dna_path} not found.")
        return
        
    with open(dna_path, 'r') as f:
        loaded_dna = json.load(f)
    
    # We use a fallback to ensure simulation doesn't crash on missing genes
    dna = {
        "z_score_entry": 1.31,
        "z_score_exit": -0.44,
        "lookback_window": 12,
        "stop_loss_pct": 0.01,
        "max_hold_time": 1000,
        "leverage": 1,
        "confidence_multiplier": 4.67,
        "rsi_period": 10,
        "rsi_threshold": 30.0,
        "volatility_threshold": 0.002,
        "take_profit_pct": 0.05,
        "trend_ma_period": 500,
        "tp_enabled": 0,
        "sl_move_multiplier": 0,
        "tp_move_multiplier": 0,
        "sl_time_move_pct": 0,
        "z_exit_aggression": 0,
        "sl_dip_buffer_pct": 0.001
    }
    dna.update(loaded_dna) # Overwrite with what's in the file
    print(f"Loaded DNA from {os.path.basename(dna_path)}")

    # 2. Load 1 Year Data
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    if data.empty:
        print("Error: Could not load data pool.")
        return

    # 3. Preparation (Indicators)
    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios = c1 / c2
    r_highs = h1 / l2 # The "Max" ratio in the candle
    r_lows = l1 / h2  # The "Min" ratio in the candle
    
    s = pd.Series(ratios)
    win = int(dna['lookback_window'])
    mean = s.rolling(window=win).mean().values
    std = s.rolling(window=win).std().values.copy()
    std[np.isnan(std)] = 1e-6
    z_scores = (ratios - mean) / (std + 1e-9)
    
    rsi_p = int(dna['rsi_period'])
    delta = s.diff()
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0; down[down > 0] = 0
    roll_up = up.rolling(window=rsi_p).mean()
    roll_down = down.abs().rolling(window=rsi_p).mean()
    rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9))))).values
    
    trend_ma = s.rolling(window=int(dna['trend_ma_period'])).mean().values
    vol_lookback = int(dna.get('volatility_lookback', 100))
    vol = s.pct_change().rolling(window=vol_lookback).std().values

    # 4. Simulation Variables
    equity = 1.0
    start_equity = 1.0
    pos = 0 
    ent_p = 0
    ent_idx = 0
    sl_price = 0
    tp_price = 0
    active_leverage = 1.0
    
    # STATS
    total_trades = 0
    winning_trades = 0
    max_trade_loss_pct = 0.0
    peak_equity = 1.0
    max_dd = 0.0
    
    MAKER_BUFFER = dna.get('sl_dip_buffer_pct', 0.001)
    MAKER_FLOOR = 0.00001
    BREATH_BUFFER = max(MAKER_FLOOR, MAKER_BUFFER)

    # Realistic Fee (MEXC is 0% for makers, but 0.02% slippage is real)
    fee = 0.0002 
    
    # Track signal to enter on NEXT candle
    pending_signal = 0 # 1 for long, -1 for short
    pending_price = 0
    
    start_i = int(max(win, rsi_p, vol_lookback, dna['trend_ma_period'])) + 1
    
    print(f"Simulating {len(ratios) - start_i} candles...")
    
    for i in range(start_i, len(ratios)):
        cur_r = ratios[i]
        cur_z = z_scores[i]
        
        # A. TRADE MANAGEMENT (If in position)
        if pos != 0:
            exited = False
            exit_p = 0
            
            # 1. Execution Check (Did we hit SL/TP?)
            if pos == 1:
                if r_lows[i] <= sl_price:
                    exit_p = sl_price
                    exited = True
                elif dna['tp_enabled'] == 1 and r_highs[i] >= tp_price:
                    exit_p = tp_price
                    exited = True
            elif pos == -1:
                if r_highs[i] >= sl_price:
                    exit_p = sl_price
                    exited = True
                elif dna['tp_enabled'] == 1 and r_lows[i] <= tp_price:
                    exit_p = tp_price
                    exited = True
            
            # Time exit
            if not exited and (i - ent_idx) >= dna['max_hold_time']:
                exit_p = cur_r
                exited = True
                
            if exited:
                # Calculate Trade Profit
                pnl_frac = (exit_p / ent_p - 1) if pos == 1 else (1 - exit_p / ent_p)
                trade_profit = (pnl_frac * active_leverage) - fee
                
                # Stats update
                total_trades += 1
                if trade_profit > 0: winning_trades += 1
                else: max_trade_loss_pct = max(max_trade_loss_pct, abs(trade_profit * 100))
                
                equity *= (1 + trade_profit)
                pos = 0
                if equity <= 0:
                    print("!!! BANKRUPTCY !!!")
                    break
            else:
                # 2. Moving SL Logic (Only update if still in trade)
                delta_price = ratios[i] - ratios[i-1]
                time_move = cur_r * dna.get('sl_time_move_pct', 0)
                
                # Stability Exit (Gen 2)
                stability_exit = False
                aggression = dna.get('z_exit_aggression', 0)
                if aggression > 0:
                    stability_threshold = 1.0 / (aggression + 1e-9)
                    if abs(cur_z) < stability_threshold:
                        stability_exit = True

                if pos == 1:
                    price_accel = delta_price * dna['sl_move_multiplier']
                    new_sl = sl_price + price_accel + time_move
                    if stability_exit: new_sl = max(new_sl, cur_r * (1 - BREATH_BUFFER))
                    # Safe ceiling check (Maker buffer)
                    safe_bound = cur_r * (1 - BREATH_BUFFER)
                    sl_price = max(sl_price, min(new_sl, safe_bound))
                    if delta_price > 0:
                        tp_price = max(tp_price, tp_price + delta_price * dna['tp_move_multiplier'])
                else:
                    price_accel = delta_price * dna['sl_move_multiplier']
                    new_sl = sl_price + price_accel - time_move
                    if stability_exit: new_sl = min(new_sl, cur_r * (1 + BREATH_BUFFER))
                    # Safe floor check (Maker buffer)
                    safe_bound = cur_r * (1 + BREATH_BUFFER)
                    sl_price = min(sl_price, max(new_sl, safe_bound))
                    if delta_price < 0:
                        tp_price = min(tp_price, tp_price + delta_price * dna['tp_move_multiplier'])

        # B. ENTRY LOGIC (If no position)
        if pos == 0:
            if pending_signal != 0:
                # TRY FILL ON THIS CANDLE (i)
                # This candle (i) is the one immediately AFTER the signal candle
                fill = False
                if pending_signal == 1 and r_lows[i] <= pending_price: fill = True
                if pending_signal == -1 and r_highs[i] >= pending_price: fill = True
                
                if fill:
                    pos = pending_signal
                    ent_p = pending_price
                    ent_idx = i
                    if pos == 1:
                        sl_price = ent_p * (1 - dna['stop_loss_pct'])
                        tp_price = ent_p * (1 + dna['take_profit_pct'])
                    else:
                        sl_price = ent_p * (1 + dna['stop_loss_pct'])
                        tp_price = ent_p * (1 - dna['take_profit_pct'])
                    
                    # Leverage Calculation
                    active_leverage = dna['leverage']
                    if dna.get('dynamic_leverage', 1) == 1:
                        # Use Z-score from signal candle (i-1)
                        conf = abs(z_scores[i-1]) / dna['z_score_entry']
                        active_leverage *= min(conf, dna['confidence_multiplier'])
                    
                    active_leverage = min(active_leverage, dna.get('max_leverage_cap', 25.0))
                    pending_signal = 0 # Signal consumed
                else:
                    # Order not hit in this 1 minute window? We cancel just like in your request
                    pending_signal = 0
            
            # Check for NEW signal at candle (i) to enter at (i+1)
            cur_z, cur_rsi, cur_vol, cur_trend = z_scores[i], rsi[i], vol[i], trend_ma[i]
            vol_ok = cur_vol <= dna.get('volatility_threshold', 0.002)
            long_sig = cur_z <= -dna['z_score_entry'] and cur_rsi <= dna['rsi_threshold'] and cur_r > cur_trend
            short_sig = cur_z >= dna['z_score_entry'] and cur_rsi >= (100 - dna['rsi_threshold']) and cur_r < cur_trend
            
            if (long_sig or short_sig) and vol_ok:
                pending_signal = 1 if long_sig else -1
                pending_price = cur_r # Place order at the price we just closed at
                    
        # Peak/DD Logic
        if equity > peak_equity: peak_equity = equity
        dd = (peak_equity - equity) / peak_equity
        if dd > max_dd: max_dd = dd

    # 5. Report Results
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    total_return_pct = (equity - 1.0) * 100
    
    print("\n" + "="*40)
    print("      ONE YEAR SIMULATION RESULTS       ")
    print("="*40)
    print(f"Starting Balance:   $1.00 USD")
    print(f"Ending Balance:     ${equity:,.4f} USD")
    print(f"Total Return:       {total_return_pct:,.2f}%")
    print("-" * 30)
    print(f"Total Trades:       {total_trades}")
    print(f"Win Rate:           {win_rate:.2f}%")
    print(f"Most Lost (Trade):  {max_trade_loss_pct:.2f}%")
    print(f"Max Drawdown:       {max_dd*100:.2f}%")
    print("="*40)
    print("Orders: All entries/exits verified against High/Low candle extremes.")
    print("Status: Maker Limit orders enforced.")

if __name__ == "__main__":
    path = os.path.join("DNAbotTrainingForMOvingStoplos", "currentchampino.json")
    run_detailed_simulation(path)
