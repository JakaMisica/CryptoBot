import os
import json
import pandas as pd
import numpy as np
import time

# --- NEURAL VALIDATOR (100% RUST SYNC) ---
# This version is specialized for the years 2017 - 2020.

def rust_ema(data, period):
    k = 2.0 / (period + 1.0)
    out = np.zeros_like(data)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = data[i] * k + out[i-1] * (1.0 - k)
    return out

def rust_sma(data, win):
    # Fast O(N) sliding win sum
    out = np.zeros_like(data)
    if len(data) < win: return out
    curr_sum = np.sum(data[:win])
    out[win-1] = curr_sum / win
    for i in range(win, len(data)):
        curr_sum = curr_sum - data[i-win] + data[i]
        out[i] = curr_sum / win
    return out

def calc_indicators_neural(df):
    print("Calculating indicators (Rust-Parity)...")
    c = df['close'].values.astype(np.float64)
    h = df['high'].values.astype(np.float64)
    l = df['low'].values.astype(np.float64)
    n = len(df)

    # ATR(14) - Rust logic
    tr = np.zeros(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1]))
    atr = np.zeros(n)
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = atr[i-1] * 13.0/14.0 + tr[i]/14.0

    # RSI(14) - Rust logic
    avg_up = np.zeros(n); avg_dn = np.zeros(n)
    for i in range(1, 14):
        d = c[i] - c[i-1]
        if d > 0: avg_up[13] += d
        else: avg_dn[13] += -d
    avg_up[13] /= 14.0
    avg_dn[13] /= 14.0
    for i in range(14, n):
        d = c[i] - c[i-1]
        u = max(d, 0.0); dd = max(-d, 0.0)
        avg_up[i] = (avg_up[i-1] * 13.0 + u) / 14.0
        avg_dn[i] = (avg_dn[i-1] * 13.0 + dd) / 14.0
    rsi = np.zeros(n)
    for i in range(n):
        if avg_dn[i] < 1e-9: rsi[i] = 100.0
        else: rsi[i] = 100.0 - 100.0 / (1.0 + avg_up[i] / avg_dn[i])

    # Other indicators
    ema8 = rust_ema(c, 8)
    e12 = rust_ema(c, 12); e26 = rust_ema(c, 26)
    macd = e12 - e26
    macd_sig = rust_ema(macd, 9)
    ma_slow = rust_ema(c, 50)
    sma200 = rust_sma(c, 200)

    # Z-Score (500)
    sma_z = np.zeros(n); std_z = np.zeros(n)
    sum_v = 0.0; sq_sum = 0.0
    for i in range(500):
        sum_v += c[i]; sq_sum += c[i]**2
    for i in range(500, n):
        sum_v = sum_v - c[i-500] + c[i]
        sq_sum = sq_sum - c[i-500]**2 + c[i]**2
        s = sum_v / 500.0
        v = max(sq_sum / 500.0 - s**2, 0.0)
        sma_z[i] = s; std_z[i] = np.sqrt(v)

    inputs = np.zeros((n, 64))
    inputs[:, 0] = np.clip((rsi - 50.0) / 50.0, -1, 1)
    inputs[:, 1] = np.clip((c - sma_z) / (std_z * 3.0 + 1e-9), -1, 1)
    # ma_slow distance
    inputs[:, 2] = np.clip((c - ma_slow) / (ma_slow * 0.05 + 1e-9), -1, 1)
    # macd dist
    inputs[:, 4] = np.clip((macd - macd_sig) / (atr + 1e-9), -1, 1)
    # ema8 dist
    inputs[:, 16] = np.clip((c - ema8) / (atr + 1e-9), -1, 1)
    # sma200 dist
    inputs[:, 17] = np.clip((c - sma200) / (sma200 * 0.05 + 1e-9), -1, 1)

    return inputs, c, h, l

def run_backtest(dna_file, start_year="2017", end_year="2020"):
    print(f"🚀 ROBUST NEURAL BACKTEST ({start_year}-{end_year}): {dna_file}")
    if not os.path.exists(dna_file):
        print(f"❌ DNA file not found: {dna_file}")
        return
        
    with open(dna_file, 'r') as f: dna = json.load(f)

    data_path = "data/ETH_USDT_2017_2020_pool.csv"
    if not os.path.exists(data_path): data_path = "../data/ETH_USDT_2017_2020_pool.csv"
    
    if not os.path.exists(data_path):
        print(f"❌ Data file not found: {data_path}")
        return

    df = pd.read_csv(data_path)
    df['ts'] = pd.to_datetime(df['timestamp'], format='ISO8601')
    df.set_index('ts', inplace=True)
    
    # Calculate indicators on FULL data first (to avoid edge effects)
    inputs, close, high, low = calc_indicators_neural(df)
    
    # Apply time mask for 2017-2020
    mask = (df.index >= f"{start_year}-01-01") & (df.index <= f"{end_year}-12-31 23:59:59")
    mask_indices = np.where(mask)[0]
    
    if len(mask_indices) == 0:
        print(f"⚠️ No data found for the range {start_year}-{end_year} in {data_path}")
        print(f"Current data in file starts at: {df.index.min()}")
        return

    inputs = inputs[mask]
    close = close[mask]
    high = high[mask]
    low = low[mask]
    n = len(close)
    
    # 4-Vector Alignment (Shader replicates)
    b_th = np.array(dna['b_th']).flatten()
    b_wt = np.array(dna['b_wt']).flatten()
    s_th = np.array(dna['s_th']).flatten()
    s_wt = np.array(dna['s_wt']).flatten()
    
    fee_limit = 0.00025; fee_market = 0.0006
    balance = 1.0; peak = 1.0; max_dd = 0.0
    pos = 0; ent_p = 0.0; active_lev = 0.0; trades = 0
    pending_sig = 0; pending_p = 0.0; targ_lev = 0.0
    
    trade_history = []
    entry_idx = 0
    
    print(f"🎬 Simulating Shader-Parity Engine ($1.0 Base)... Period: {start_year}-{end_year}")
    for i in range(len(close)):
        price = float(close[i])
        
        # Neural Score
        b_score = 0.0; s_score = 0.0
        for g in range(64):
            val = inputs[i, g]
            diff_b = b_th[g] - val
            if diff_b > 0: b_score += diff_b * b_wt[g]
            
            diff_s = val - s_th[g]
            if diff_s > 0: s_score += diff_s * s_wt[g]
        net = b_score - s_score

        if pos != 0:
            # Correct Worst-Case: LONG uses LOW, SHORT uses HIGH
            worst = low[i] if pos == 1 else high[i]
            pnl = (worst / ent_p - 1.0) if pos == 1 else (1.0 - worst / ent_p)
            f_eq = balance * (1.0 + pnl * active_lev)
            
            if f_eq <= 0.15: # Liquidation Floor
                balance = 0.0; max_dd = 1.0; break
            peak = max(peak, f_eq)
            max_dd = max(max_dd, (peak - f_eq) / peak)

            # Exit logic
            exited = False; exit_p = 0.0
            if pending_sig == -200 and pos == 1 and low[i] < pending_p: exited = True; exit_p = pending_p
            elif pending_sig == 200 and pos == -1 and high[i] > pending_p: exited = True; exit_p = pending_p
            
            if exited:
                p_real = (exit_p / ent_p - 1.0) if pos == 1 else (1.0 - exit_p / ent_p)
                balance *= (1.0 + active_lev * (p_real - fee_limit - fee_market))
                trades += 1; pos = 0; active_lev = 0.0; pending_sig = 0
                trade_history.append((i - entry_idx, p_real * active_lev))
            else:
                # Set next pending exit
                pending_sig = 0
                if pos == 1:
                    if net <= dna['buy_entry']:
                        pending_sig = -200; pending_p = price * (1.0 - dna['lim_off'])
                elif pos == -1:
                    if net >= -dna['sell_entry']:
                        pending_sig = 200; pending_p = price * (1.0 + dna['lim_off'])
        else:
            peak = max(peak, balance)
            max_dd = max(max_dd, (peak - balance) / peak)
            
            # Entry Execution
            if pending_sig == 1 and low[i] < pending_p:
                pos = 1; ent_p = pending_p; active_lev = targ_lev
                balance *= (1.0 - active_lev * fee_limit)
                pending_sig = 0; entry_idx = i
            elif pending_sig == -1 and high[i] > pending_p:
                pos = -1; ent_p = pending_p; active_lev = targ_lev
                balance *= (1.0 - active_lev * fee_limit)
                pending_sig = 0; entry_idx = i
            
            # New Entry Signal
            if pos == 0:
                if net > dna['buy_entry']:
                    ideal = min((net - dna['buy_entry']) * dna['buy_lev_mult'], dna['cap_long'], 5.0)
                    if ideal > 0.1:
                        pending_sig = 1; pending_p = price * (1.0 - dna['lim_off']); targ_lev = ideal
                elif net < -dna['sell_entry']:
                    ideal = min((abs(net) - dna['sell_entry']) * dna['sell_lev_mult'], dna['cap_short'], 5.0)
                    if ideal > 0.1:
                        pending_sig = -1; pending_p = price * (1.0 + dna['lim_off']); targ_lev = ideal

    print(f"\n========================================")
    print(f"💰 Final Balance: ${balance:,.4f}")
    print(f"📈 ROI:           {(balance/1.0):.4f}x")
    print(f"📉 Max Drawdown:  {max_dd*100:.2f}%")
    print(f"🔄 Total Trades:  {trades}")
    if trades > 0:
        print(f"⏱️ Avg Duration: {sum(t[0] for t in trade_history)/trades:.1f} mins")
    print(f"========================================\n")

if __name__ == "__main__":
    # Point this to whichever DNA you want to test
    dna_to_test = "currentchampionOn4years_neural.json"
    run_backtest(dna_to_test, start_year="2017", end_year="2020")
