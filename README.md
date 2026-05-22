# 🧬 CryptoBot: Evolutionary Pair Trading & Mean Reversion Engine

Welcome to **CryptoBot**, an advanced algorithmic trading framework optimized for high-performance cryptocurrency market making and statistical arbitrage. 

This platform uses a multi-exchange core to execute statistical ratio mean-reversion trading strategies across premier crypto derivatives and spot venues (including **Bybit, Bitget, Phemex, Kucoin, and MEXC**).

---

## 🚀 Key Architectural Features

1. **Statistical Arbitrage & Ratio Mean Reversion**
   Trading is based on the pricing relationship ratio between paired assets, primarily the **ETH/BTC ratio**. The system constructs dynamic statistical boundaries (Z-Score) using trailing lookback windows to capitalize on pricing anomalies.
   
2. **Genetic Algorithm & Evolutionary Optimization**
   Our trading bots carry "DNA" structures (in JSON) representing key algorithmic variables (such as entry thresholds, stop losses, take profits, lookback windows, and volatility constraints). These bots evolve in a simulated competitive sandbox arena to select champions for live deployment.
   
3. **Compounding Compounding & Dynamic Leverage Scaling**
   Integrates dynamic confidence scaling where leverage adjusts proportionally to the standard deviation offset, capped dynamically to safeguard equity during sudden regime shifts.

4. **Multi-Exchange Execution Engine**
   Supports seamless API connections via CCXT with maker-fee optimization features (using LIMIT order post-only settings where promotional 0% maker tiers exist, such as MEXC).

---

## 🔒 Security Best Practices (Crucial)

To protect your funds and API credentials, **never hardcode private keys or passwords in scripts**. 

This repository implements **environment-variable configurations** using `python-dotenv`.

### How to Configure Safely:

1. Locate the `.env.example` file in the root directory.
2. Copy this file and rename it to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Open `.env` and fill in your actual private exchange credentials.
4. The `.gitignore` file is pre-configured to **prevent `.env` files from ever being committed to Git**. Never disable or bypass this protection.

---

## 📂 Project Directory Structure

- `bot.py` — Core `TradingBot` implementation representing DNA genetics, crossovers, and mutations.
- `config.py` — High-level configuration parameters and gene ranges.
- `data_loader.py` — Clean historical and real-time data sync pipeline.
- `backtester.py` — Event-driven high-precision simulation engine.
- `mexc_connector.py` / `mexc_trader.py` — MEXC dedicated WebSocket monitoring and order routing systems.
- `DNAtestnetbybiteu/` — Directory hosting the Bybit EU Testnet integration, mock deployment tools, and balance checkers.
- `DNAKUSOINREALAPI/` — Production multi-bot arrays running on Bitget, Bybit, Kucoin, and Phemex.
- `Real Money API/` — Compounding real-money spot/swap implementations.

---

## ⚙️ Quick Start

### 1. Installation
Install the necessary system dependencies:
```bash
pip install -r requirements.txt
```
*(Dependencies include `ccxt`, `pandas`, `numpy`, `websockets`, `loguru`, and `python-dotenv`)*.

### 2. Configure Credentials
Create and update your `.env` file as detailed in the security section above.

### 3. Run Live Warmup
To verify your API connection safely on a test venue, run the connection validation test:
```bash
python DNAtestnetbybiteu/test_connection.py
```

---
*Disclaimer: Algorithmic trading carries significant financial risk. Always begin with a testnet or dry-run configuration before committing real capital.*
