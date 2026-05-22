import pandas as pd
import numpy as np
import json
import os
import random
import multiprocessing
import time
from data_loader import DataLoader
from bot import TradingBot
import config

# --- CONFIG ---
DNA_FILE = "TestDiferentLeveragesbot.json"
START_BALANCE = 1.0
EXIT_FEE = 0.0001
POP_SIZE = 1000 # Massive population for fine-tuning
GENERATIONS = 50

def get_trade_data():
    with open(DNA_FILE, "r") as f:
        dna_raw = json.load(f)
    random.seed(42)
    bot = TradingBot(dna=dna_raw)
    dna = bot.dna
    
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)
    if data.empty: return []

    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios = c1 / c2
    r_highs, r_lows = h1 / l2, l1 / h2
    
    s = pd.Series(ratios)
    win = int(dna['lookback_window'])
    mean = s.rolling(window=win).mean().values.copy()
    z_scores = (ratios - mean) / (s.rolling(window=win).std().values + 1e-9)
    
    delta = s.diff()
    rsi_p = dna['rsi_period']
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0; down[down > 0] = 0
    roll_up = up.rolling(window=rsi_p).mean()
    roll_down = down.abs().rolling(window=rsi_p).mean()
    rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9))))).values
    
    trend_ma = s.rolling(window=int(dna['trend_ma_period'])).mean().values
    vol = s.pct_change().rolling(window=int(dna['volatility_lookback'])).std().values
    
    trades_log = []
    pos = 0; ent_p = 0; ent_idx = 0
    start_i = int(max(win, rsi_p, dna['volatility_lookback'], dna['trend_ma_period'])) + 1
    
    current_worst_wick = 0.0

    for i in range(start_i, len(ratios)):
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        
        if pos != 0:
            if pos == 1: wick_m = (r_lows[i] / ent_p) - 1
            else: wick_m = (ent_p / r_highs[i]) - 1
            if current_worst_wick == 0 or wick_m < current_worst_wick:
                current_worst_wick = wick_m

            base_real_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            time_h = i - ent_idx
            
            should_exit = False
            if time_h >= dna['max_hold_time']: should_exit = True
            elif (pos == 1 and cur_z >= dna['z_score_exit']) or (pos == -1 and cur_z <= -dna['z_score_exit']): should_exit = True
            elif base_real_m >= dna['take_profit_pct']: should_exit = True
            elif base_real_m <= -dna['stop_loss_pct']: should_exit = True
            
            if should_exit:
                trades_log.append({"pnl": float(base_real_m), "wick": float(current_worst_wick)})
                pos = 0

        if pos == 0:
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
                        ent_p = target_p; ent_idx = i; pos = 1 if l_sig else -1
                        current_worst_wick = 0.0
    return trades_log

# The optimizer now tests pairs of (Leverage, Weight)
# Example genome: [(lev1, weight1), (lev2, weight2), ...]
def evaluate_genome(genome, trades):
    wallet = float(START_BALANCE)
    for t in trades:
        if wallet <= 1e-25: return -100.0 # Log fitness
        
        trade_result = 0.0
        for lev, weight in genome:
            if weight <= 0.001: continue
            chunk = wallet * weight
            # Wipe check
            if t['wick'] * lev <= -0.99:
                chunk = 0.0
            else:
                chunk *= (1.0 + t['pnl'] * lev)
                chunk *= (1.0 - EXIT_FEE)
            trade_result += chunk
        wallet = trade_result
        if wallet > 1e150: wallet = 1e150
    return np.log(max(wallet, 1e-25))

def solve_portfolio():
    trades = get_trade_data()
    if not trades: return

    num_cores = os.cpu_count() or 4
    print(f"Optimizing on {num_cores} cores. Signal Count: {len(trades)}")
    
    # Each person has 5 "Slots" for leverages
    population = []
    for _ in range(POP_SIZE):
        genome = []
        for _ in range(5):
            genome.append([random.uniform(1.0, 200.0), random.random()])
        # Normalize weights
        tot = sum(g[1] for g in genome)
        for g in genome: g[1] /= tot
        population.append(genome)

    pool = multiprocessing.Pool(processes=num_cores)

    for gen in range(GENERATIONS):
        start_time = time.time()
        # Evaluate
        tasks = [(p, trades) for p in population]
        logs = pool.starmap(evaluate_genome, tasks)
        
        scored = sorted(zip(logs, population), key=lambda x: x[0], reverse=True)
        best_log, best_genome = scored[0]
        
        if gen % 1 == 0:
            wallet = np.exp(best_log)
            res_str = f"${wallet:.2e}" if wallet > 1e6 else f"${wallet:,.2f}"
            print(f"Gen {gen:02} | Best Wallet: {res_str} | Time: {time.time()-start_time:.2f}s")
            
            if gen % 5 == 0:
                alloc = {f"{g[0]:.1f}x": float(g[1]) for g in best_genome if g[1] > 0.01}
                with open("best_portfolio_ultimate.json", "w") as f:
                    json.dump({"gen": gen, "wallet": float(wallet), "allocation": alloc}, f, indent=4)

        # Evolution
        elites = [p for s, p in scored[:100]]
        new_pop = elites[:10]
        while len(new_pop) < POP_SIZE:
            p1 = random.choice(elites)
            p2 = random.choice(elites)
            # Crossover
            child = []
            for i in range(5):
                child.append([
                    random.choice([p1[i][0], p2[i][0]]),
                    random.choice([p1[i][1], p2[i][1]])
                ])
            # Mutate
            if random.random() < 0.4:
                idx = random.randint(0, 4)
                if random.random() < 0.5: child[idx][0] += random.uniform(-5, 5) # Nudge leverage
                else: child[idx][1] *= random.uniform(0.5, 2.0) # Change weight
            
            # Constraints
            for g in child: g[0] = max(1, min(200, g[0]))
            tot = sum(g[1] for g in child)
            for g in child: g[1] /= (tot if tot > 0 else 1.0)
            new_pop.append(child)
            
        population = new_pop

    pool.close(); pool.join()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    solve_portfolio()
