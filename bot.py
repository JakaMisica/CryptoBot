import numpy as np
import random
import config

class TradingBot:
    def __init__(self, dna=None):
        if dna:
            # Upgrade DNA: If any genes from modern config are missing, fill them
            full_dna = self.generate_random_dna()
            full_dna.update(dna)
            self.dna = full_dna
        else:
            self.dna = self.generate_random_dna()
            
        self.fitness = 0
        self.max_drawdown = 0.0
        self.trades = []
        self.equity = 1.0 # Starting simulation balance in USDT
        
    def generate_random_dna(self):
        return {
            "z_score_entry": random.uniform(*config.GENE_RANGES["z_score_entry"]),
            "z_score_exit": random.uniform(*config.GENE_RANGES["z_score_exit"]),
            "lookback_window": int(random.uniform(*config.GENE_RANGES["lookback_window"])),
            "stop_loss_pct": random.uniform(*config.GENE_RANGES["stop_loss_pct"]),
            "max_hold_time": int(random.uniform(*config.GENE_RANGES["max_hold_time"])),
            "order_type": random.choice(["LIMIT", "MARKET"]),
            "leverage": random.uniform(*config.GENE_RANGES["leverage"]),
            "confidence_multiplier": random.uniform(*config.GENE_RANGES["confidence_multiplier"]),
            "rsi_period": int(random.uniform(*config.GENE_RANGES["rsi_period"])),
            "rsi_threshold": random.uniform(*config.GENE_RANGES["rsi_threshold"]),
            "dynamic_leverage": random.choice([0, 1]), # boolean gene
            "volatility_lookback": int(random.uniform(*config.GENE_RANGES["volatility_lookback"])),
            "volatility_threshold": random.uniform(*config.GENE_RANGES["volatility_threshold"]),
            "trailing_stop_activation": random.uniform(*config.GENE_RANGES["trailing_stop_activation"]),
            "trailing_stop_distance": random.uniform(*config.GENE_RANGES["trailing_stop_distance"]),
            "take_profit_pct": random.uniform(*config.GENE_RANGES["take_profit_pct"]),
            "trend_ma_period": int(random.uniform(*config.GENE_RANGES["trend_ma_period"])),
            "max_leverage_cap": random.uniform(*config.GENE_RANGES["max_leverage_cap"])
        }

    def mutate(self, rate=0.1):
        for gene in self.dna:
            if random.random() < rate:
                # 1. Handle Categorical/Discrete genes
                if gene == "order_type":
                    self.dna[gene] = random.choice(["LIMIT", "MARKET"])
                elif gene == "dynamic_leverage":
                    self.dna[gene] = random.choice([0, 1])
                # 2. Handle Range-based Numeric genes
                elif gene in config.GENE_RANGES:
                    if isinstance(self.dna[gene], int):
                        self.dna[gene] = int(random.uniform(*config.GENE_RANGES[gene]))
                    else:
                        self.dna[gene] = random.uniform(*config.GENE_RANGES[gene])

    @staticmethod
    def crossover(parent1, parent2):
        child_dna = {}
        for gene in parent1.dna:
            child_dna[gene] = random.choice([parent1.dna[gene], parent2.dna[gene]])
        return TradingBot(dna=child_dna)

    def calculate_zscore(self, series):
        returns = series.pct_change().dropna()
        if len(returns) < 2: return 0
        return (series.iloc[-1] - series.mean()) / series.std()
