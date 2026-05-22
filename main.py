import config
from data_loader import DataLoader
from backtester import Backtester, GeneticManager
import json
import os
import random
import time

def main():
    print("--- Evolutionary Trading System (Robust V3) ---")
    
    # 1. Fetch a pool of data for environmental variety
    POOL_DAYS = config.POOL_DAYS
    loader = DataLoader()
    print(f"Fetching {POOL_DAYS}-day pool of 1m data from MEXC...")
    full_pool = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, POOL_DAYS)
    
    if len(full_pool) < 1440: # Need at least 1 day of data to do anything
        print("Error: No data fetched or dataset too small. Please check your internet connection or pair availability.")
        return

    # DATA SLICING: Training on 14-day random windows
    rows_per_slice = 14 * 24 * 60 
    max_start_idx = len(full_pool) - rows_per_slice
    
    if max_start_idx <= 0:
        print("Warning: Pool too small. Using fixed 7-day window.")
        data_window = full_pool
    else:
        # Initial random window
        start_idx = random.randint(0, max_start_idx)
        data_window = full_pool.iloc[start_idx : start_idx + rows_per_slice]

    backtester = Backtester(data_window)
    manager = GeneticManager(population_size=config.POPULATION_SIZE)
    
    print(f"Starting Evolution: Pop {config.POPULATION_SIZE} | {config.GENERATIONS} Generations")
    print(f"Training Strategy: Multi-Slice Stress Test (3 targets per bot)")
    
    all_time_best = 0
    
    for gen in range(config.GENERATIONS):
        # 2. CREATE 3 RANDOM ENVIRONMENTAL SLICES
        # We pick 3 different weeks from the 365-day pool.
        # A bot must survive ALL 3 to be considered 'Robust'.
        slices = []
        for _ in range(3):
            if max_start_idx > 0:
                s_idx = random.randint(0, max_start_idx)
                slices.append(full_pool.iloc[s_idx : s_idx + rows_per_slice])
        
        start_t = time.time()
        # Pass the list of slices to the manager
        champion = manager.evolve(backtester, slices)
        gen_duration = time.time() - start_t
        
        # Calculate Stats for Top 10
        top_10 = manager.population[:10]
        avg_fitness = sum(b.fitness for b in top_10) / 10
        avg_dd = sum(b.max_drawdown for b in top_10) / 10
        
        # Check for record
        status_label = "Best"
        if champion.fitness > all_time_best:
            all_time_best = champion.fitness
            status_label = "🔥 NEW BEST 🔥"
            
        # Display Best, Average Top 10, and Duration
        print(f"Gen {gen+1:03d} | {status_label}: ${champion.fitness:,.2f} (DD: {champion.max_drawdown:.2f}%) "
              f"| Top 10 Avg: ${avg_fitness:,.2f} (DD: {avg_dd:.2f}%) | Time: {gen_duration:.2f}s")
        
        # Auto-save elite DNA every 10 generations (Only if it obeys the 3.0% rule)
        if (gen + 1) % 10 == 0:
            best_survivor = top_10[0]
            if best_survivor.max_drawdown <= 3.0 and best_survivor.fitness > 0:
                with open("champion_dna.json", "w") as f:
                    json.dump(best_survivor.dna, f)
                print(f"  [Auto-Saved] Rule-compliant DNA updated in champion_dna.json")
            else:
                print(f"  [Warning] Generation elite failed 3.0% DD rule. Skipping auto-save.")

    print("\n--- Evolution Complete ---")
    final_champion = manager.population[0]
    if final_champion.max_drawdown <= 3.0:
        with open("champion_dna.json", "w") as f:
            json.dump(final_champion.dna, f)
        print(f"Grand Champion DNA permanently saved.")
    else:
        print(f"Final Champion failed 3.0% DD rule. Not overwriting legacy DNA.")

if __name__ == "__main__":
    main()
