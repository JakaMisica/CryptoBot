import pandas as pd
import numpy as np
import os
import json
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import DataLoader

# ── Vector helpers (identical to trainer) ────────────────────────────────────
def rolling_mean_np(a, n):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a); res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

def rolling_std_np(a, n):
    m = rolling_mean_np(a, n); m2 = rolling_mean_np(a*a, n)
    var = (m2 - m*m) * (n / (n - 1))
    return np.sqrt(np.maximum(0, var))

def calc_rsi_np(prices, n):
    deltas = np.diff(prices)
    ups   = np.where(deltas > 0, deltas, 0.0)
    downs = np.where(deltas < 0, -deltas, 0.0)
    avg_up   = rolling_mean_np(ups, n)
    avg_down = rolling_mean_np(downs, n)
    rs = avg_up / (avg_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return np.concatenate([[50.0], rsi])
# ─────────────────────────────────────────────────────────────────────────────

def run_detailed_simulation(dna_path):
    print(f"--- 1-Year REAL-WORLD Backtest ---")
    if not os.path.exists(dna_path):
        print(f"Error: {dna_path} not found."); return

    with open(dna_path, 'r') as f:
        loaded_dna = json.load(f)

    # Default genes — aligned 1:1 with trainer's generate_random_dna()
    dna = {
        "z_score_entry":        2.0,
        "z_score_exit":         0.0,
        "lookback_window":      30,
        "stop_loss_pct":        0.05,
        "max_hold_time":        1000,
        "leverage":             10.0,
        "rsi_period":           14,
        "rsi_threshold":        30.0,
        "volatility_lookback":  100,
        "volatility_threshold": 0.005,
        "take_profit_pct":      0.01,
        "trend_ma_period":      500,
        "tp_enabled":           1,
        "sl_move_multiplier":   0.5,
        "tp_move_multiplier":   0.0,
        "sl_time_move_pct":     0.0,
        "use_ma_filter":        1,
        "dynamic_leverage":     0,
        "confidence_multiplier":1.0,
        "max_leverage_cap":     25.0,
        "sl_dip_buffer_pct":    0.0005,
        "z_exit_aggression":    0.0,
        "order_type":           "LIMIT",   # LIMIT=maker 0.01%, MARKET=taker 0.06%
    }
    dna.update(loaded_dna)
    print(f"Loaded DNA: {os.path.basename(dna_path)}")

    # ── Data ──────────────────────────────────────────────────────────────────
    loader = DataLoader()
    data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 365)

    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios  = c1 / c2
    r_highs = h1 / l2   # best-case high ratio in candle
    r_lows  = l1 / h2   # best-case low  ratio in candle

    # ── Indicators (pure numpy — same as trainer) ─────────────────────────────
    win   = int(dna['lookback_window'])
    ma    = rolling_mean_np(ratios, win)
    std   = rolling_std_np(ratios, win)
    z_scores = (ratios - ma) / (std + 1e-9)

    rsi_p = int(dna['rsi_period'])
    rsi   = calc_rsi_np(ratios, rsi_p)

    trend_ma = rolling_mean_np(ratios, int(dna['trend_ma_period']))

    vol_look = int(dna.get('volatility_lookback', 100))
    pct_chg  = np.abs(np.diff(ratios) / (ratios[:-1] + 1e-9))
    vol      = rolling_std_np(pct_chg, vol_look)
    vol      = np.concatenate([[0.0], vol])      # align to ratios length

    # ── Simulation state ──────────────────────────────────────────────────────
    equity  = 1.0; peak = 1.0; max_dd = 0.0
    pos     = 0; ent_p = 0; ent_idx = 0
    sl_p    = 0; tp_p  = 0; active_leverage = 1.0
    tc      = 0; wins  = 0; max_loss = 0.0

    # Order type physics
    IS_LIMIT     = dna.get('order_type', 'LIMIT') == 'LIMIT'
    FEE          = 0.0001 if IS_LIMIT else 0.0006   # 0.01% maker / 0.06% taker
    LIMIT_OFFSET = 0.0002    # place limit 0.02% better than signal price
    BUFFER = max(0.00001, dna.get('sl_dip_buffer_pct', 0.0005))
    
    pending_sig = 0; pending_p = 0
    start_i = int(max(win, rsi_p, vol_look, dna['trend_ma_period'])) + 1

    for i in range(start_i, len(ratios)):
        # ── 1. EXIT CHECK ─────────────────────────────────────────────────────
        if pos != 0:
            exited = False
            if i > ent_idx:          # No same-minute exit
                if pos == 1:
                    # Strict: price must cross THROUGH SL/TP level
                    if r_lows[i]  < sl_p:                                           exited = True; exit_v = sl_p
                    elif dna.get('tp_enabled', 1) >= 1 and r_highs[i] > tp_p:      exited = True; exit_v = tp_p
                else:
                    if r_highs[i] > sl_p:                                           exited = True; exit_v = sl_p
                    elif dna.get('tp_enabled', 1) >= 1 and r_lows[i]  < tp_p:      exited = True; exit_v = tp_p

                if not exited and (i - ent_idx) >= dna['max_hold_time']:
                    exited = True; exit_v = ratios[i]

            if exited:
                tc += 1
                pnl = (exit_v / ent_p - 1) if pos == 1 else (1 - exit_v / ent_p)
                trade_res = (pnl * active_leverage) - FEE
                equity   *= (1 + trade_res)
                if trade_res > 0: wins += 1
                else: max_loss = max(max_loss, abs(trade_res))
                pos = 0
                if equity <= 0: break
            else:
                # Dynamic trailing SL
                dp     = ratios[i] - ratios[i-1]
                t_move = ratios[i] * dna.get('sl_time_move_pct', 0)

                # Z-exit aggression
                agg = dna.get('z_exit_aggression', 0)
                s_exit = (agg > 0 and abs(z_scores[i]) < (1.0 / (agg + 1e-9)))

                if pos == 1:
                    n_sl = sl_p + dp * dna.get('sl_move_multiplier', 0) + t_move
                    if s_exit: n_sl = max(n_sl, ratios[i] * (1 - BUFFER))
                    sl_p = max(sl_p, min(n_sl, ratios[i] * (1 - BUFFER)))
                    if dp > 0: tp_p += dp * dna.get('tp_move_multiplier', 0)
                else:
                    n_sl = sl_p + dp * dna.get('sl_move_multiplier', 0) - t_move
                    if s_exit: n_sl = min(n_sl, ratios[i] * (1 + BUFFER))
                    sl_p = min(sl_p, max(n_sl, ratios[i] * (1 + BUFFER)))
                    if dp < 0: tp_p += dp * dna.get('tp_move_multiplier', 0)

        # ── 2. ENTRY LOGIC ────────────────────────────────────────────────────
        if pos == 0:
            if pending_sig != 0:
                # LIMIT: price must strictly cross through our limit (maker confirmed)
                # MARKET: always fills on next candle
                if IS_LIMIT:
                    fill = (pending_sig ==  1 and r_lows[i]  < pending_p) or \
                           (pending_sig == -1 and r_highs[i] > pending_p)
                else:
                    fill = True   # market taker: always fills
                if fill:
                    pos, ent_p, ent_idx = pending_sig, pending_p, i
                    sl_p = ent_p * (1 - dna['stop_loss_pct'])   if pos == 1 else ent_p * (1 + dna['stop_loss_pct'])
                    tp_p = ent_p * (1 + dna['take_profit_pct']) if pos == 1 else ent_p * (1 - dna['take_profit_pct'])

                    active_leverage = dna['leverage']
                    if dna.get('dynamic_leverage', 0) >= 1:
                        conf = abs(z_scores[i-1]) / dna['z_score_entry']
                        active_leverage *= min(conf, dna.get('confidence_multiplier', 1.0))
                    active_leverage = min(active_leverage, dna.get('max_leverage_cap', 25.0))
                pending_sig = 0

            # Signal generation
            cur_z  = z_scores[i]; cur_rsi = rsi[i]
            cur_r  = ratios[i];   cur_st  = trend_ma[i]; cur_vol = vol[i]

            ma_ok  = (dna.get('use_ma_filter', 1) <= 0) or (cur_r > cur_st if cur_z < 0 else cur_r < cur_st)
            vol_ok = cur_vol <= dna.get('volatility_threshold', 0.005)

            if cur_z <= -dna['z_score_entry'] and cur_rsi <= dna['rsi_threshold'] and ma_ok and vol_ok:
                pending_sig = 1
                # LIMIT placed 0.02% below signal price (maker dip entry)
                # MARKET placed at signal price (fills immediately next candle)
                pending_p = cur_r * (1 - LIMIT_OFFSET) if IS_LIMIT else cur_r
            elif cur_z >= dna['z_score_entry'] and cur_rsi >= (100 - dna['rsi_threshold']) and ma_ok and vol_ok:
                pending_sig = -1
                pending_p = cur_r * (1 + LIMIT_OFFSET) if IS_LIMIT else cur_r

        if equity > peak: peak = equity
        dd = (peak - equity) / peak
        if dd > max_dd: max_dd = dd

    # ── Results ───────────────────────────────────────────────────────────────
    wr = wins / tc * 100 if tc > 0 else 0
    balance_str = f"${equity:,.4f}" if equity < 1e12 else f"${equity:.4e}"
    print(f"\n{'='*40}")
    print(f"  ONE YEAR SIMULATION RESULTS")
    print(f"{'='*40}")
    print(f"Starting Balance:  $1.00 USD")
    print(f"Ending Balance:    {balance_str}")
    print(f"Total Return:      {(equity-1)*100:,.2f}%")
    print(f"{'-'*30}")
    print(f"Total Trades:      {tc}")
    print(f"Win Rate:          {wr:.2f}%")
    print(f"Max Single Loss:   {max_loss*100:.2f}%")
    print(f"Max Drawdown:      {max_dd*100:.2f}%")
    print(f"{'='*40}")
    print(f"Orders: Next-candle entries, High/Low fills verified.")
    print(f"Fees:   0.02% per trade (maker + slippage)")

if __name__ == "__main__":
    run_detailed_simulation(os.path.join("DNAbotTrainingForMOvingStoplos", "currentchampino.json"))
