import ccxt
import config
import time
import json
import os

class MEXCConnector:
    def __init__(self):
        self.exchange = ccxt.mexc({
            'apiKey': config.MEXC_API_KEY,
            'secret': config.MEXC_SECRET_KEY,
            'options': {
                'defaultType': 'spot',
            }
        })
        self.champion_dna = self.load_champion_dna()

    def load_champion_dna(self):
        if os.path.exists("champion_dna.json"):
            with open("champion_dna.json", "r") as f:
                return json.load(f)
        return None

    def ping(self):
        try:
            return self.exchange.fetch_time()
        except Exception as e:
            print(f"Ping failed: {e}")
            return None

    def place_limit_order(self, symbol, side, amount, price):
        """
        Places a Limit (Maker) order on MEXC.
        """
        try:
            order = self.exchange.create_order(
                symbol=symbol,
                type='limit',
                side=side,
                amount=amount,
                price=price,
                params={'postOnly': True} # Ensure Maker 0% fee
            )
            return order
        except Exception as e:
            print(f"Error placing limit order: {e}")
            return None

    def get_ticker(self, symbol):
        try:
            return self.exchange.fetch_ticker(symbol)
        except Exception as e:
            print(f"Error fetching ticker: {e}")
            return None

    def start_live_monitor(self):
        """
        Hypothetical WebSocket listener placeholder (CCXT Pro would be used for real WS, 
        here we simulate a loop for the evolved Champion).
        """
        if not self.champion_dna:
            print("No champion DNA found. Run evolution first.")
            return

        print(f"Starting live monitor for Grand Champion DNA: {self.champion_dna}")
        # In a real scenario, this would loop and check Z-Score of the live pair ratio
        # using the champion's lookback_window and z_score_entry genes.
