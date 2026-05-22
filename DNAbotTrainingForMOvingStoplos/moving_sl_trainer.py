import numpy as np
import pandas as pd
import random
import os
import json
import time
import multiprocessing
import sys
import glob

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_loader import DataLoader

# ==========================================
# 0. HIGH-SPEED VECTOR MATH
# ==========================================

def rolling_mean(a, n):
    if n < 1: n = 1
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a)
    res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

def rolling_std(a, n):
    if n < 2: return np.zeros_like(a)
    m = rolling_mean(a, n)
    m2 = rolling_mean(a*a, n)
    var = (m2 - m*m) * (n / (n - 1)) 
    return np.sqrt(np.maximum(0, var))

def calc_rsi(ratios, n=14):
    deltas = np.diff(ratios)
    ups = np.zeros_like(deltas); downs = np.zeros_like(deltas)
    ups[deltas > 0] = deltas[deltas > 0]
    downs[deltas < 0] = -deltas[deltas < 0]
    avg_up = rolling_mean(ups, n); avg_down = rolling_mean(downs, n)
    rs = avg_up / (avg_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return np.concatenate([[50], rsi])

# ==========================================
# 1. ENHANCED TRADING BOT CLASS
# ==========================================

class MovingSLBot:
    def __init__(self, dna=None):
        if dna:
            self.dna = self.upgrade_dna(dna)
        else:
            self.dna = self.generate_random_dna()
            
        self.fitness = 0.0
        self.max_drawdown = 0.0
        self.trade_count = 0
        self.disqualified = False
        
    def generate_random_dna(self):
        return {
            "z_score_entry": random.uniform(1.2, 4.0),
            "z_score_exit": 0.0,
            "lookback_window": random.randint(10, 200),
            "stop_loss_pct": random.uniform(0.01, 0.08),
            "max_hold_time": random.randint(30, 10000),
            "leverage": random.uniform(5.0, 50.0),
            "rsi_period": random.randint(5, 30),
            "rsi_threshold": random.uniform(5.0, 60.0),
            "take_profit_pct": random.uniform(0.0005, 0.05),
            "trend_ma_period": random.randint(100, 5000),
            "sl_move_multiplier": random.uniform(0.0, 1.0),
            "tp_move_multiplier": random.uniform(0.0, 1.0),
            "tp_enabled": 1,
            "use_ma_filter": 1,
            "dynamic_leverage": random.choice([0, 1]),
            "confidence_multiplier": random.uniform(1.0, 5.0),
            "max_leverage_cap": random.uniform(10.0, 80.0),
            "sl_time_move_pct": random.uniform(0.0, 0.00005),
            "sl_dip_buffer_pct": random.uniform(0.0001, 0.001),
            "z_exit_aggression": random.uniform(0.0, 5.0),
            "volatility_lookback": random.randint(20, 200),
            "volatility_threshold": random.uniform(0.001, 0.01),
            "order_type": random.choice(["LIMIT", "MARKET"])
        }

    def upgrade_dna(self, dna):
        f = self.generate_random_dna()
        f.update(dna)
        return f

    def mutate(self, rate=0.1):
        # Toggle order_type gene
        if random.random() < rate:
            cur = self.dna.get("order_type", "LIMIT")
            self.dna["order_type"] = "MARKET" if cur == "LIMIT" else "LIMIT"
        for gene in list(self.dna.keys()):
            if random.random() < rate:
                val = self.dna[gene]
                if not isinstance(val, (int, float)): continue
                if gene in ["use_ma_filter", "tp_enabled", "dynamic_leverage"]:
                    self.dna[gene] = 1 if val <= 0 else 0
                    continue
                
                change = random.uniform(0.8, 1.2)
                if isinstance(val, int):
                    self.dna[gene] = max(10, int(val * change))
                else:
                    self.dna[gene] = val * change
                    if "stop_loss_pct" == gene: self.dna[gene] = max(0.001, min(0.2, self.dna[gene]))
                    if "take_profit_pct" == gene: self.dna[gene] = max(0.0005, min(0.4, self.dna[gene]))

# ==========================================
# 2. UNLIMITED COMPOUNDING WORKER (V14)
# ==========================================

_G_RATIOS, _G_HIGHS, _G_LOWS = None, None, None
_IND_CACHE = {}   # Per-worker indicator cache: (win,rsi_p,ma_p,vol_p) -> arrays
_PCT_CHG   = None  # Pre-computed pct-change array (shared in each worker)

def _init_worker(ratios, highs, lows):
    global _G_RATIOS, _G_HIGHS, _G_LOWS, _IND_CACHE, _PCT_CHG
    _G_RATIOS  = ratios
    _G_HIGHS   = highs
    _G_LOWS    = lows
    _IND_CACHE = {}   # fresh cache per worker process
    # Pre-compute pct_chg once per worker (never changes)
    _PCT_CHG   = np.abs(np.diff(ratios) / (ratios[:-1] + 1e-9))

def _simulation_worker(bot_dna):
    global _G_RATIOS, _G_HIGHS, _G_LOWS
    dna = bot_dna
    
    win     = int(dna['lookback_window'])
    rsi_p   = int(dna['rsi_period'])
    ma_p    = int(dna['trend_ma_period'])
    vol_look= int(dna.get('volatility_lookback', 100))
    cache_key = (win, rsi_p, ma_p, vol_look)

    if cache_key in _IND_CACHE:
        z_scores, rsi, trend, vol = _IND_CACHE[cache_key]
    else:
        ma      = rolling_mean(_G_RATIOS, win)
        stdev   = rolling_std(_G_RATIOS, win)
        z_scores= (_G_RATIOS - ma) / (stdev + 1e-9)
        rsi     = calc_rsi(_G_RATIOS, rsi_p)
        trend   = rolling_mean(_G_RATIOS, ma_p)
        vol_raw = rolling_std(_PCT_CHG, vol_look)
        vol     = np.concatenate([[0.0], vol_raw])
        # Cap cache at 20 entries to prevent RAM exhaustion
        # (each entry is ~4 arrays × 4MB = 16MB; 20 entries = 320MB max per worker)
        if len(_IND_CACHE) >= 20:
            _IND_CACHE.pop(next(iter(_IND_CACHE)))  # evict oldest
        _IND_CACHE[cache_key] = (z_scores, rsi, trend, vol)
    
    equity = 1.0; peak = 1.0; dd_max = 0.0
    tc = 0; pos = 0; ent_p = 0; ent_idx = 0
    sl_p = 0; tp_p = 0; active_leverage = 1.0
    
    # Order type physics
    IS_LIMIT  = dna.get('order_type', 'LIMIT') == 'LIMIT'
    MAKER_FEE = 0.0001   # 0.01% limit/maker
    TAKER_FEE = 0.0006   # 0.06% market/taker
    FEE       = MAKER_FEE if IS_LIMIT else TAKER_FEE
    # Limit orders placed 0.02% beyond current price to ensure maker fill
    LIMIT_OFFSET = 0.0002
    BREATH = max(0.00001, dna.get('sl_dip_buffer_pct', 0.0005))
    pending_sig = 0; pending_p = 0
    
    start_i = int(max(win, dna['rsi_period'], dna['trend_ma_period'], vol_look)) + 1
    r_c = _G_RATIOS; r_h = _G_HIGHS; r_l = _G_LOWS
    
    for i in range(start_i, len(r_c) - 1):
        if pos != 0:
            exited = False
            if i > ent_idx:
                if pos == 1:
                    # Strict: price must cross THROUGH SL/TP (same as limit entry logic)
                    if r_l[i] < sl_p:                                         exit_v = sl_p; exited = True
                    elif (dna.get('tp_enabled', 1) >= 1 and r_h[i] > tp_p): exit_v = tp_p; exited = True
                else:
                    if r_h[i] > sl_p:                                         exit_v = sl_p; exited = True
                    elif (dna.get('tp_enabled', 1) >= 1 and r_l[i] < tp_p): exit_v = tp_p; exited = True
                if not exited and (i - ent_idx) >= dna['max_hold_time']:
                    exit_v = r_c[i]; exited = True
            
            if exited:
                tc += 1
                pnl = (exit_v / ent_p - 1) if pos == 1 else (1 - exit_v / ent_p)
                equity *= (1 + (pnl * active_leverage) - FEE)
                pos = 0; 
                if equity > peak: peak = equity
                dd = (peak - equity) / (peak + 1e-9)
                if dd > dd_max: dd_max = dd
                
                if equity <= 0: return 0.0, 100, True, tc
            else:
                dp = r_c[i] - r_c[i-1]
                t_move = r_c[i] * dna.get('sl_time_move_pct', 0)
                
                s_exit = False
                agg = dna.get('z_exit_aggression', 0)
                if agg > 0 and abs(z_scores[i]) < (1.0 / (agg + 1e-9)): s_exit = True

                if pos == 1:
                    n_sl = sl_p + dp * dna.get('sl_move_multiplier', 0) + t_move
                    if s_exit: n_sl = max(n_sl, r_c[i] * (1 - BREATH))
                    sl_p = max(sl_p, min(n_sl, r_c[i] * (1 - BREATH)))
                    if dp > 0: tp_p += dp * dna.get('tp_move_multiplier', 0)
                else:
                    n_sl = sl_p + dp * dna.get('sl_move_multiplier', 0) - t_move
                    if s_exit: n_sl = min(n_sl, r_c[i] * (1 + BREATH))
                    sl_p = min(sl_p, max(n_sl, r_c[i] * (1 + BREATH)))
                    if dp < 0: tp_p += dp * dna.get('tp_move_multiplier', 0)

        if pos == 0:
            if pending_sig != 0:
                # Fill check — LIMIT: price must cross through (strict </>)
                #              MARKET: always fills on next candle
                if IS_LIMIT:
                    filled = (pending_sig == 1 and r_l[i] < pending_p) or \
                             (pending_sig == -1 and r_h[i] > pending_p)
                else:
                    filled = True   # market order always fills
                if filled:
                    pos, ent_p, ent_idx = pending_sig, pending_p, i
                    sl_p = ent_p * (1 - dna['stop_loss_pct']) if pos == 1 else ent_p * (1 + dna['stop_loss_pct'])
                    tp_p = ent_p * (1 + dna['take_profit_pct']) if pos == 1 else ent_p * (1 - dna['take_profit_pct'])
                    active_leverage = dna['leverage']
                    if dna.get('dynamic_leverage', 0) >= 1:
                        conf = abs(z_scores[i-1]) / dna['z_score_entry']
                        active_leverage *= min(conf, dna.get('confidence_multiplier', 1.0))
                    active_leverage = min(active_leverage, dna.get('max_leverage_cap', 100.0))
                pending_sig = 0
            
            sz, sr, st, sv = z_scores[i], rsi[i], trend[i], vol[i]
            ma_ok  = (dna.get('use_ma_filter', 1) <= 0) or (r_c[i] > st if sz < 0 else r_c[i] < st)
            vol_ok = sv <= dna.get('volatility_threshold', 0.005)
            if sz <= -dna['z_score_entry'] and sr <= dna['rsi_threshold'] and ma_ok and vol_ok:
                pending_sig = 1
                # LIMIT: place 0.02% below current (wait for dip to confirm maker fill)
                # MARKET: place at current price (fills next candle regardless)
                pending_p = r_c[i] * (1 - LIMIT_OFFSET) if IS_LIMIT else r_c[i]
            elif sz >= dna['z_score_entry'] and sr >= (100 - dna['rsi_threshold']) and ma_ok and vol_ok:
                pending_sig = -1
                pending_p = r_c[i] * (1 + LIMIT_OFFSET) if IS_LIMIT else r_c[i]

    # Fitness: Use LOG to avoid memory-overflow and keep AI targeting growth
    safe_equity = max(0.1, equity)
    score = (np.log10(safe_equity) * 100) * ((1.0 - dd_max) ** 4)
    return float(equity), float(dd_max * 100), False, tc

# ==========================================
# 3. GENETIC MANAGER
# ==========================================

class GeneticManager:
    def __init__(self, pop_size=200):
        self.pop_size = pop_size
        self.population = [MovingSLBot() for _ in range(pop_size)]
        self.champ_path = os.path.join("DNAbotTrainingForMOvingStoplos", "currentchampino.json")
        if os.path.exists(self.champ_path):
            with open(self.champ_path, "r") as f:
                dna = json.load(f)
                print(f"✅ SEEDING FROM CHAMP: {self.champ_path}")
                self.population[0] = MovingSLBot(dna=dna)
                # Seed first half with 'jittered' copies of the champ
                for i in range(1, 100):
                    b = MovingSLBot(dna=dna.copy())
                    b.mutate(rate=0.05) # Add 5% variety
                    self.population[i] = b

    def evolve(self, pool):
        dnas = [b.dna for b in self.population]
        results = pool.map(_simulation_worker, dnas)
        for bot, (fit, dd, disq, tc) in zip(self.population, results):
            # Calculate actual sorting score internally (log based)
            bot.fitness, bot.max_drawdown, bot.disqualified, bot.trade_count = fit, dd, disq, tc
            bot.sort_score = (np.log10(max(1e-9, fit)) * 100) * ((1.0 - (dd/100.0)) ** 4)

        self.population.sort(key=lambda x: (not x.disqualified, x.sort_score), reverse=True)
        champion = self.population[0]; survivors = self.population[:100]
        
        new_gen = [survivors[0]] 
        num_genes = [k for k,v in survivors[0].dna.items() if isinstance(v, (int, float))]
        for i in range(1, 101):
            if i <= 40:
                b = MovingSLBot(dna=survivors[i % 15].dna.copy()); b.mutate(0.04); new_gen.append(b)
            else:
                b = MovingSLBot(dna=survivors[0].dna.copy())
                target = num_genes[(i-41) % len(num_genes)]
                dir = 1.005 if i % 2 == 0 else 0.995
                if isinstance(b.dna[target], int): b.dna[target] = max(10, int(b.dna[target]*dir))
                else: b.dna[target] *= dir
                new_gen.append(b)
        while len(new_gen) < self.pop_size: new_gen.append(MovingSLBot())
        self.population = new_gen
        return champion

def main():
    print("--- V14 INFINITY POTENTIAL Training ($1 Start) ---")
    loader = DataLoader()
    data = loader.get_pair_data("ETH/USDT", "BTC/USDT", 365)
    r_c = data['close_1'].values / data['close_2'].values
    r_h, r_l = data['high_1'].values / data['low_2'].values, data['low_1'].values / data['high_2'].values

    manager = GeneticManager(200); best_score = -1e18
    workers = max(1, multiprocessing.cpu_count() - 1)
    
    with multiprocessing.Pool(processes=workers, initializer=_init_worker, initargs=(r_c, r_h, r_l)) as pool:
        for gen in range(20000):
            start = time.time()
            champ = manager.evolve(pool)
            if champ.sort_score > best_score:
                best_score = champ.sort_score
                display_bal = f"{champ.fitness:.2e}" if champ.fitness > 1e12 else f"{champ.fitness:,.2f}"
                print(f"\n🏆 NEW CHAMP 🏆 Gen {gen} | Balance: ${display_bal} | Trades: {champ.trade_count} | DD: {champ.max_drawdown:.2f}%")
                with open(manager.champ_path, "w") as f: json.dump(champ.dna, f, indent=4)
            if gen % 10 == 0:
                display_bal = f"{champ.fitness:.2e}" if champ.fitness > 1e12 else f"{champ.fitness:,.2f}"
                print(f"Gen {gen:03d} | {'V' if not champ.disqualified else 'X'} | Balance: ${display_bal} | {time.time()-start:.1f}s")

if __name__ == "__main__":
    main()
