import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import config
from data_loader import DataLoader
from bot import TradingBot

def run_validation():
    print("--- Champion Year-Long Validation ---")
    
    # 1. Load Custom DNA
    dna_file = "valitadionBot.json"
    if not os.path.exists(dna_file):
        print(f"Error: {dna_file} not found!")
        return
    with open(dna_file, "r") as f:
        dna = json.load(f)
    
    # Ensure DNA has all required genes (Upgrade if necessary)
    bot = TradingBot(dna=dna)
    dna = bot.dna # Get the upgraded DNA
    print(f"Validating DNA from {dna_file}: {dna}")

    # 2. Load 1-Year Pool Data
    loader = DataLoader()
    # We use 365 to try and get the full pool
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    
    if data.empty:
        print("Error: No data in pool. Run main.py first to fetch data.")
        return
    
    print(f"Simulating on {len(data)} minutes of data (~{len(data)/(24*60):.1f} days)...")

    # 3. Preparation
    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    
    ratios = c1 / c2
    r_highs = h1 / l2 # Worst case ratio high
    r_lows = l1 / h2  # Worst case ratio low
    timestamps = data.index
    
    # Indicators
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
    
    # Simulation
    equity = 1.0; peak = 1.0; pos = 0
    ent_p = 0; ent_idx = 0; active_leverage = 1.0
    trailing_sl = 0; trailing_active = False
    liquidation_count = 0
    
    history = []; trades = []; liquidation_timestamps = []
    
    fee = config.MAKER_FEE if bot.dna['order_type'] == "LIMIT" else config.TAKER_FEE
    start_idx = int(max(win, rsi_p, bot.dna['volatility_lookback'], bot.dna['trend_ma_period'])) + 1
    
    for i in range(start_idx, len(ratios)):
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        curr_ts = timestamps[i]
        
        # Track Equity for history
        curr_eq_val = equity
        if pos != 0:
            price_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            curr_eq_val = equity + (equity * price_m * active_leverage)
        
        plot_equity = min(curr_eq_val, 1e30)
        history.append({'timestamp': curr_ts, 'equity': max(plot_equity, 1e-4)})

        # Exit & Liquidation Logic (Intra-Candle Protection)
        if pos != 0:
            if pos == 1:
                extreme_move = (r_lows[i] / ent_p) - 1
            else:
                extreme_move = (ent_p / r_highs[i]) - 1
            
            extreme_pnl = extreme_move * active_leverage
            
            # 1. Wallet Wipe Check (100% Loss based on Wick)
            if extreme_pnl <= -0.99:
                print(f"  [!] CRITICAL: WALLET WIPED at {curr_ts} (PNL: {extreme_pnl*100:.1f}%)")
                equity = 0.0
                liquidation_count += 1
                liquidation_timestamps.append(curr_ts)
                pos = 0; break # Stop trading, the wallet is gone

            # 2. Stop Loss Check (Wick)
            if extreme_pnl <= -bot.dna['stop_loss_pct']:
                equity *= (1 - bot.dna['stop_loss_pct'])
                equity *= (1 - fee)
                trades.append(-bot.dna['stop_loss_pct'])
                pos = 0; continue

            # Standard Logic (Close based)
            price_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            cur_pnl = price_m * active_leverage

            # Trailing Stop
            if not trailing_active and cur_pnl >= bot.dna['trailing_stop_activation']:
                trailing_active = True
                trailing_sl = cur_pnl - bot.dna['trailing_stop_distance']
            elif trailing_active:
                trailing_sl = max(trailing_sl, cur_pnl - bot.dna['trailing_stop_distance'])
                if cur_pnl <= trailing_sl:
                    equity *= (1 + cur_pnl); equity *= (1 - fee)
                    trades.append(cur_pnl); pos = 0; continue

            # Take Profit
            if cur_pnl >= bot.dna['take_profit_pct']:
                equity *= (1 + cur_pnl); equity *= (1 - fee)
                trades.append(cur_pnl); pos = 0; continue

            # Standard Exits
            time_h = i - ent_idx
            should_exit = False
            if time_h >= bot.dna['max_hold_time']: should_exit = True
            elif (pos == 1 and cur_z >= bot.dna['z_score_exit']) or \
                 (pos == -1 and cur_z <= -bot.dna['z_score_exit']): should_exit = True
            elif cur_pnl <= -bot.dna['stop_loss_pct']:
                equity *= (1 + cur_pnl); equity *= (1 - fee)
                trades.append(cur_pnl); pos = 0; continue
            
            if should_exit:
                equity *= (1 + cur_pnl); equity *= (1 - fee)
                trades.append(cur_pnl); pos = 0

        # Entry Logic
        if pos == 0:
            vol_ok = cur_vol <= bot.dna['volatility_threshold']
            l_sig = cur_z <= -bot.dna['z_score_entry'] and cur_rsi <= bot.dna['rsi_threshold']
            s_sig = cur_z >= bot.dna['z_score_entry'] and cur_rsi >= (100 - bot.dna['rsi_threshold'])
            
            if l_sig and cur_r < cur_trend: l_sig = False
            if s_sig and cur_r > cur_trend: s_sig = False
            
            if (l_sig or s_sig) and vol_ok:
                target_p = cur_r
                fill = True
                
                # Limit Order Filter (Must hit the wick)
                if bot.dna['order_type'] == "LIMIT":
                    if l_sig and r_lows[i] > target_p: fill = False
                    if s_sig and r_highs[i] < target_p: fill = False
                
                if fill:
                    active_leverage = bot.dna['leverage']
                    if bot.dna['dynamic_leverage'] == 1:
                        conf = abs(cur_z) / bot.dna['z_score_entry']
                        active_leverage *= min(conf, bot.dna['confidence_multiplier'])
                    
                    # Apply Hard Caps
                    lev_cap = min(bot.dna.get('max_leverage_cap', 50.0), 100.0)
                    active_leverage = min(active_leverage, lev_cap)
                    
                    equity *= (1 - fee)
                    pos = 1 if l_sig else -1
                    ent_p = target_p; ent_idx = i; trailing_active = False
        
        if equity < 0.01:
            print(f"  [!] CRITICAL: ACCOUNT DUSTED (Balance < $0.01) at {curr_ts}")
            equity = 0.0
            liquidation_count += 1
            liquidation_timestamps.append(curr_ts)
            break
            
        # Hard cap for equity to avoid float infinity in python
        if equity > 1e100: equity = 1e100

    # 5. Reporting
    hist_df = pd.DataFrame(history)
    hist_df.set_index('timestamp', inplace=True)
    
    # Monthly Stats
    monthly = hist_df['equity'].resample('ME').last()
    monthly_returns = monthly.pct_change() * 100
    
    print("\n--- Monthly Performance ---")
    prev_val = 1.0
    for date, val in monthly.items():
        if prev_val == 0:
            ret = 0.0
        else:
            ret = ((val / prev_val) - 1) * 100
        
        # For display, cap the percentage string to avoid giant numbers
        ret_str = f"{ret:+.2f}%" if abs(ret) < 1e12 else "Extremely High"
        print(f"{date.strftime('%Y-%m')}: {ret_str}")
        prev_val = val

    # Trade Stats
    if trades:
        print("\n--- Trade Statistics ---")
        print(f"Total Trades: {len(trades)}")
        print(f"Liquidations: {liquidation_count}")
        print(f"Biggest Gain Trade: {max(trades)*100:+.2f}%")
        print(f"Biggest Loss Trade: {min(trades)*100:+.2f}%")
        # Format final balance with scientific notation if too large
        if equity > 1e12:
            balance_str = f"${equity:.2e}"
        else:
            balance_str = f"${equity:,.2f}"
        print(f"Final Balance: {balance_str}")
    else:
        print("\nNo trades were executed in this period.")

    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(hist_df.index, hist_df['equity'], color='#00ff88', label='Portfolio Equity')
    
    # Use Log scale if we grew significantly, otherwise Linear
    if equity > 1000:
        plt.yscale('log')
        plt.ylabel("USDT Balance (Log Scale)")
    else:
        plt.yscale('linear')
        plt.ylabel("USDT Balance (Linear Scale)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    
    # Save the plot
    plt.savefig("champion_performance.png")
    print("\nPerformance graph saved as 'champion_performance.png'")
    # plt.show() # Can't show in this environment

if __name__ == "__main__":
    run_validation()
