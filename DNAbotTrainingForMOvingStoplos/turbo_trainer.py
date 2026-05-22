import numpy as np
import random
import os
import json
import time
import sys
import multiprocessing
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import DataLoader

# 🧬 LOAD CHAMPION FIRST
CHAMP_PATH = os.path.join(os.path.dirname(__file__), "currentchampino.json")

def load_champ_dna():
    if os.path.exists(CHAMP_PATH):
        try:
            with open(CHAMP_PATH, "r") as f:
                dna = json.load(f)
                print(f"✅ SUCCESS: Loaded Champion from {CHAMP_PATH}")
                return dna
        except Exception as e:
            print(f"❌ Error loading champ: {e}")
    return None

# 🏎️ HIGH-SPEED MATH
def rolling_mean(a, n):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a); res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

def rolling_std(a, n):
    m = rolling_mean(a, n); m2 = rolling_mean(a*a, n)
    var = (m2 - m*m) * (n / (n - 1))
    return np.sqrt(np.maximum(0, var))

def calc_rsi(ratios, n):
    deltas = np.diff(ratios)
    ups = np.where(deltas > 0, deltas, 0.0)
    downs = np.where(deltas < 0, -deltas, 0.0)
    avg_up = rolling_mean(ups, n); avg_down = rolling_mean(downs, n)
    rs = avg_up / (avg_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return np.concatenate([[50.0], rsi])

def mutate(dna, rate=0.1):
    new_dna = dna.copy()
    for gene in new_dna:
        if random.random() < rate:
            val = new_dna[gene]
            if isinstance(val, (int, float)):
                change = random.uniform(0.7, 1.3)
                new_dna[gene] = type(val)(val * change)
    return new_dna

# ── Simulation Worker ────────────────────────────────────────────────────────
def simulate(dna, r_c, r_h, r_l, pct_chg):
    win, rsi_p, ma_p = int(dna["lookback_window"]), int(dna["rsi_period"]), int(dna["trend_ma_period"])
    vol_p = int(dna.get("volatility_lookback", 100))
    
    ma = rolling_mean(r_c, win); std = rolling_std(r_c, win)
    z_scores = (r_c - ma) / (std + 1e-9)
    rsi = calc_rsi(r_c, rsi_p)
    trend = rolling_mean(r_c, ma_p)
    vol = np.concatenate([[0.0], rolling_std(pct_chg, vol_p)])
    
    equity = 1.0; peak = 1.0; dd_max = 0.0; tc = 0; pos = 0
    ent_p = 0; ent_idx = 0; sl_p = 0; tp_p = 0
    
    is_lim = dna.get("order_type", "LIMIT") == "LIMIT"
    fee = 0.0001 if is_lim else 0.0006
    loff = 0.0002
    
    start_i = max(win, rsi_p, ma_p, vol_p) + 1
    for i in range(start_i, len(r_c) - 1):
        if pos != 0:
            exited = False
            if i > ent_idx:
                if pos == 1:
                    if r_l[i] < sl_p: exit_v = sl_p; exited = True
                    elif r_h[i] > tp_p: exit_v = tp_p; exited = True
                else:
                    if r_h[i] > sl_p: exit_v = sl_p; exited = True
                    elif r_l[i] < tp_p: exit_v = tp_p; exited = True
                if not exited and (i - ent_idx) >= dna["max_hold_time"]:
                    exit_v = r_c[i]; exited = True
            if exited:
                tc += 1
                pnl = (exit_v / ent_p - 1) if pos == 1 else (1 - exit_v / ent_p)
                equity *= (1 + (pnl * dna["leverage"]) - fee)
                pos = 0
                if equity > peak: peak = equity
                dd = (peak - equity) / peak
                if dd > dd_max: dd_max = dd
                if equity <= 0: return 0, 100, tc
        
        if pos == 0:
            cur_z, cur_rsi, cur_tr, cur_vol = z_scores[i], rsi[i], trend[i], vol[i]
            ma_ok = (r_c[i] > cur_tr if cur_z < 0 else r_c[i] < cur_tr)
            vol_ok = cur_vol <= dna.get("volatility_threshold", 0.005)
            if cur_z <= -dna["z_score_entry"] and cur_rsi <= dna["rsi_threshold"] and ma_ok and vol_ok:
                pos, ent_p, ent_idx = 1, r_c[i+1]*(1-loff if is_lim else 1), i+1
                sl_p = ent_p * (1 - dna["stop_loss_pct"])
                tp_p = ent_p * (1 + dna["take_profit_pct"])
            elif cur_z >= dna["z_score_entry"] and cur_rsi >= (100-dna["rsi_threshold"]) and ma_ok and vol_ok:
                pos, ent_p, ent_idx = -1, r_c[i+1]*(1+loff if is_lim else 1), i+1
                sl_p = ent_p * (1 + dna["stop_loss_pct"])
                tp_p = ent_p * (1 - dna["take_profit_pct"])
                
    return equity, dd_max*100, tc

def main():
    print("--- ⚡ TURBO TRAINER v1 (Vectorized CPU) ---")
    champ_dna = load_champ_dna()
    if not champ_dna: print("⚠️ Starting from scratch."); return

    loader = DataLoader()
    data = loader.get_pair_data("ETH/USDT", "BTC/USDT", 365)
    r_c = (data["close_1"]/data["close_2"]).values
    r_h, r_l = (data["high_1"]/data["low_2"]).values, (data["low_1"]/data["high_2"]).values
    pct_chg = np.abs(np.diff(r_c) / (r_c[:-1] + 1e-9))
    
    best_eq = 0
    for gen in range(1000):
        pop = [mutate(champ_dna, rate=0.05) for _ in range(50)]
        pop[0] = champ_dna # Keep exact champ
        
        results = []
        for dna in pop:
            eq, dd, tc = simulate(dna, r_c, r_h, r_l, pct_chg)
            results.append((eq, dd, tc, dna))
            
        results.sort(key=lambda x: x[0], reverse=True)
        top_eq, top_dd, top_tc, top_dna = results[0]
        
        if top_eq > best_eq:
            best_eq = top_eq
            print(f"Gen {gen}: New Champ! Bal: ${top_eq:.2e} | Trades: {top_tc} | DD: {top_dd:.1f}%")
            with open(CHAMP_PATH, "w") as f: json.dump(top_dna, f, indent=4)

if __name__ == "__main__":
    main()
