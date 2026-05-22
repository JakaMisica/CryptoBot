import os
from dotenv import load_dotenv

load_dotenv()

# MEXC API Configuration
MEXC_API_KEY = os.getenv("MEXC_API_KEY", "")
MEXC_SECRET_KEY = os.getenv("MEXC_SECRET_KEY", "")

# Evolutionary Parameters
POPULATION_SIZE = 2000
GENERATIONS = 1000
SURVIVAL_RATE = 0.5
MUTATION_RATE = 0.1

# Pairs Settings (Default BTC/USDT and ETH/USDT)
BASE_PAIR = "BTC/USDT"
QUOTE_PAIR = "ETH/USDT"
TIMEFRAME = "1m"
SIMULATION_DAYS = 7
POOL_DAYS = 365 # 1 Year pool (using Binance fallback for deep history)

# Fee Structure (MEXC Specific)
MAKER_FEE = 0.0000 # 0% promotion for Limit orders
TAKER_FEE = 0.0010 # 0.1% standard for Market orders

# Bot Gene Ranges
GENE_RANGES = {
    "z_score_entry": (1.0, 4.0),
    "z_score_exit": (-0.5, 1.5),
    "lookback_window": (10, 1000), 
    "stop_loss_pct": (0.0001, 0.01), # 0.01% to 1% (Critical for high leverage survival)
    "max_hold_time": (15, 2880), # 15 mins to 48 hours
    "leverage": (1.0, 200.0),
    "confidence_multiplier": (1.0, 5.0), # How much to scale leverage if Z is high
    "rsi_period": (7, 30),
    "rsi_threshold": (10, 40), 
    "volatility_lookback": (20, 500),
    "volatility_threshold": (0.0001, 0.005),
    "trailing_stop_activation": (0.005, 0.05), # 0.5% to 5% profit to activate
    "trailing_stop_distance": (0.001, 0.02), # 0.1% to 2% distance
    "take_profit_pct": (0.01, 0.20), # 1% to 20% target
    "trend_ma_period": (100, 2000),      # Filter for overall direction
    "max_leverage_cap": (1.0, 50.0)      # Hard cap regardless of confidence
}
