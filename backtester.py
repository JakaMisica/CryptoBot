import pandas as pd
import numpy as np
import random
import os
import json
from bot import TradingBot
import config
import concurrent.futures
import multiprocessing

# Global worker data (List of 3 slices)
_worker_slices = None

def _init_worker(shared_slices):
    global _worker_slices
    _worker_slices = shared_slices

def _simulation_worker(bot_dna):
    """Stress Test Worker: Evaluates 1 bot against 3 different market conditions"""
    global _worker_slices
    if _worker_slices is None: return 0, 0, True
    
    # Store results for all 3 slices
    slice_results = []
    slice_drawdowns = []
    
    for data in _worker_slices:
        # Run standard simulation logic for this slice
        res_fitness, res_dd, is_disqualified = _run_single_simulation(bot_dna, data)
        
        if is_disqualified:
            return 0, 0, True # Failed the stress test
            
        slice_results.append(res_fitness)
        slice_drawdowns.append(res_dd)
        
    # Final Fitness = Minimum performance (Worst Case Scenario)
    # This prevents 'Lucky' bots from passing
    final_fitness = min(slice_results)
    final_dd = max(slice_drawdowns)
    
    return final_fitness, final_dd, False

def _run_single_simulation(bot_dna, data):
    """The actual trading logic (Isolated from worker loop)"""
    temp_bot = TradingBot(dna=bot_dna)
    
    # 1. Basic Setup
    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios = c1 / c2
    r_highs = h1 / l2
    r_lows = l1 / h2
    
    # 2. Indicators (Vectorized)
    s = pd.Series(ratios)
    # Z-Score
    win = int(temp_bot.dna['lookback_window'])
    mean = s.rolling(window=win).mean().values.copy()
    std = s.rolling(window=win).std().values.copy()
    std[np.isnan(std)] = 1e-6
    z_scores = (ratios - mean) / (std + 1e-9)
    # RSI
    delta = s.diff()
    rsi_p = temp_bot.dna['rsi_period']
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0; down[down > 0] = 0
    roll_up = up.rolling(window=rsi_p).mean()
    roll_down = down.abs().rolling(window=rsi_p).mean()
    rsi = (100 - (100 / (1 + (roll_up / (roll_down + 1e-9))))).values
    # Trend MA
    trend_ma = s.rolling(window=int(temp_bot.dna['trend_ma_period'])).mean().values
    # Relative Volatility (Std Dev of % Moves)
    vol = s.pct_change().rolling(window=int(temp_bot.dna['volatility_lookback'])).std().values
    
    # 3. Simulation Variables
    equity = 1.0; peak = 1.0; dd_max = 0.0
    pos = 0; ent_p = 0; ent_idx = 0; active_leverage = 1.0
    trailing_sl = 0; trailing_active = False
    trade_count = 0
    
    fee = config.MAKER_FEE if temp_bot.dna['order_type'] == "LIMIT" else config.TAKER_FEE
    start_i = int(max(win, rsi_p, temp_bot.dna['volatility_lookback'], temp_bot.dna['trend_ma_period'])) + 1
    
    for i in range(start_i, len(ratios)):
        cur_z, cur_r, cur_rsi = z_scores[i], ratios[i], rsi[i]
        cur_vol, cur_trend = vol[i], trend_ma[i]
        
        # ELIMINATION & STOP-LOSS CHECK (Using Candle Extremes for Realism)
        if pos != 0:
            # 1. Check for Intra-candle Liquidation/Stop Loss
            # Ratio Low for Longs: r_lows[i] / ent_p
            # Ratio High for Shorts: ent_p / r_highs[i]
            if pos == 1:
                extreme_move = (r_lows[i] / ent_p) - 1
            else:
                extreme_move = (ent_p / r_highs[i]) - 1
            
            extreme_pnl = extreme_move * active_leverage
            
            # HARD LIQUIDATION (3%) - If the WICK hits -3%, you're out
            if extreme_pnl <= -0.03: 
                return 0, 0, True # DISQUALIFIED
            
            # STOP LOSS (DNA based) - If the WICK hits your SL, exit at SL price
            if extreme_pnl <= -temp_bot.dna['stop_loss_pct']:
                equity *= (1 - temp_bot.dna['stop_loss_pct'])
                equity *= (1 - fee)
                pos = 0; continue

            # Standard Close-based PNL for everything else
            price_m = (cur_r / ent_p) - 1 if pos == 1 else (ent_p / cur_r) - 1
            cur_pnl = price_m * active_leverage
            
            # Trailing Stop Logic
            if not trailing_active and cur_pnl >= temp_bot.dna['trailing_stop_activation']:
                trailing_active = True
                trailing_sl = cur_pnl - temp_bot.dna['trailing_stop_distance']
            elif trailing_active:
                trailing_sl = max(trailing_sl, cur_pnl - temp_bot.dna['trailing_stop_distance'])
                if cur_pnl <= trailing_sl: # Hit trailing stop
                    equity *= (1 + cur_pnl); equity *= (1 - fee); pos = 0; continue

            # Take Profit
            if cur_pnl >= temp_bot.dna['take_profit_pct']:
                equity *= (1 + cur_pnl); equity *= (1 - fee); pos = 0; continue

            # Standard Logic Exits
            time_h = i - ent_idx
            should_exit = False
            if time_h >= temp_bot.dna['max_hold_time']: should_exit = True
            elif (pos == 1 and cur_z >= temp_bot.dna['z_score_exit']) or \
                 (pos == -1 and cur_z <= -temp_bot.dna['z_score_exit']): should_exit = True
            elif cur_pnl <= -temp_bot.dna['stop_loss_pct']:
                equity *= (1 + cur_pnl); equity *= (1 - fee); pos = 0; continue
            
            if should_exit:
                equity *= (1 + cur_pnl); equity *= (1 - fee); pos = 0

        # STATS
        if equity > peak: peak = equity
        cur_dd = (peak - equity) / peak
        if cur_dd > dd_max: dd_max = cur_dd
        if dd_max > 0.03: return 0, 0, True # DISQUALIFIED

        # ENTRY LOGIC
        if pos == 0:
            # Filters
            vol_ok = cur_vol <= temp_bot.dna['volatility_threshold']
            
            long_sig = cur_z <= -temp_bot.dna['z_score_entry'] and cur_rsi <= temp_bot.dna['rsi_threshold']
            short_sig = cur_z >= temp_bot.dna['z_score_entry'] and cur_rsi >= (100 - temp_bot.dna['rsi_threshold'])
            
            # Trend Filter
            if long_sig and cur_r < cur_trend: long_sig = False
            if short_sig and cur_r > cur_trend: short_sig = False
            
            if (long_sig or short_sig) and vol_ok:
                target_p = cur_r
                fill = True
                if temp_bot.dna['order_type'] == "LIMIT":
                    if long_sig and r_lows[i] > target_p: fill = False
                    if short_sig and r_highs[i] < target_p: fill = False
                
                if fill:
                    active_leverage = temp_bot.dna['leverage']
                    if temp_bot.dna['dynamic_leverage'] == 1:
                        conf = abs(cur_z) / temp_bot.dna['z_score_entry']
                        active_leverage *= min(conf, temp_bot.dna['confidence_multiplier'])
                    
                    # Apply Hard Caps
                    leverage_cap = min(temp_bot.dna.get('max_leverage_cap', 50.0), 100.0)
                    active_leverage = min(active_leverage, leverage_cap)
                    
                    equity *= (1 - fee)
                    pos = 1 if long_sig else -1
                    ent_p = target_p; ent_idx = i; trailing_active = False
                    trade_count += 1
                    
    # Activity Incentive: If no trades were made, penalize fitness slightly 
    # so that even a tiny profit of $1.0001 beats a "coward" $1.0000.
    final_fitness = equity
    if trade_count == 0:
        final_fitness *= 0.999 # 0.1% penalty for not trading
        
    return final_fitness, dd_max * 100, False

class Backtester:
    def __init__(self, data):
        self.data = data # Aligned DataFrame with close_1 and close_2
        
    def run_simulation(self, bot):
        """Sequential implementation (kept for legacy/single validation)"""
        fitness, dd, disqualified = _simulation_worker(bot.dna, self.data)
        bot.fitness = fitness
        bot.max_drawdown = dd
        bot.disqualified = disqualified
        return fitness, dd

class GeneticManager:
    def __init__(self, population_size=config.POPULATION_SIZE):
        self.population = [TradingBot() for _ in range(population_size)]
        
        # SEEDING: Load existing champion if it exists
        if os.path.exists("champion_dna.json"):
            try:
                with open("champion_dna.json", "r") as f:
                    saved_dna = json.load(f)
                    # Put the champion at the start of the population
                    self.population[0] = TradingBot(dna=saved_dna)
                    print(f"  [System] Successfully seeded population with saved Champion DNA.")
            except Exception as e:
                print(f"  [Warning] Could not load champion_dna.json: {e}")
        
    def evolve(self, backtester, slices):
        # 1. Evaluate Fitness (Parallelized Multi-Slice Stress Test)
        workers = max(1, multiprocessing.cpu_count() - 1)
        
        dnas = [b.dna for b in self.population]
        
        # Use Pool with Initializer to share 3 slices
        with multiprocessing.Pool(processes=workers, initializer=_init_worker, initargs=(slices,)) as pool:
            results = pool.map(_simulation_worker, dnas)
            
        # Update bots with simulation results
        for bot, (f, dd, d) in zip(self.population, results):
            bot.fitness = f
            bot.max_drawdown = dd
            bot.disqualified = d
            
        # 2. ELIMINATION
        # Eliminate bots with:
        # - Max Drawdown > 3.0% (Requested by USER)
        # - Any single trade loss > 3.0% (marked as disqualified)
        # - Those who hit zero/negative equity
        survivors = [b for b in self.population if b.max_drawdown <= 3.0 and b.fitness > 0 and not getattr(b, 'disqualified', False)]
        
        # 3. RANKING & CHAMPION SELECTION (Must be from survivors)
        if survivors:
            survivors.sort(key=lambda x: x.fitness, reverse=True)
            current_gen_champion = survivors[0]
        else:
            self.population.sort(key=lambda x: x.fitness, reverse=True)
            current_gen_champion = self.population[0]

        # 4. RECOVERY (Handle "Mass Extinction")
        if len(survivors) < 2:
            print(f"  [Alert] Mass Extinction! No bots survived the 3.0% limit. Re-seeding...")
            while len(survivors) < 100:
                new_bot = TradingBot()
                if len(survivors) % 2 == 0:
                    new_bot.dna['leverage'] = random.uniform(1.0, 5.0)
                    new_bot.dna['stop_loss_pct'] = 0.001 
                survivors.append(new_bot)
        
        # 5. CROSSOVER (Rebuild population to target size)
        # Scale parameters for 2,000 pop
        elite_count = min(len(survivors), 100) 
        next_gen = survivors[:elite_count]
        
        while len(next_gen) < config.POPULATION_SIZE:
            # Scale parent pool to top 1000 or 10% of survivors
            pool_size = max(200, len(survivors) // 10)
            parent_pool = survivors[:pool_size] if len(survivors) >= pool_size else survivors
            p1, p2 = random.sample(parent_pool, 2)
            child = TradingBot.crossover(p1, p2)
            next_gen.append(child)
            
        # 5. TIERED MUTATION (Scaled for config.POPULATION_SIZE)
        for i in range(len(next_gen)):
            if i < 10:
                rate = 0.0      # Top 0.5%: Pure preservation
            elif i < 100:
                rate = 0.01     
            elif i < 200:
                rate = 0.03     
            elif i < 600:
                rate = 0.06     
            elif i < 1000:
                rate = 0.08     
            else:
                rate = 0.10     
            
            if i >= 10:
                next_gen[i].mutate(rate)
            
        self.population = next_gen
        return current_gen_champion
