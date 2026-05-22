import os
import json
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
import ccxt
try:
    from data_loader import DataLoader
    import config
except ImportError:
    pass

def calc_sma_safe(a, n):
    return pd.Series(a).rolling(window=n).mean().values

def calc_std_safe(a, n):
    return pd.Series(a).rolling(window=n).std().values

def calc_rsi_simple(data, n=14):
    rsi = np.full_like(data, 50.0)
    for i in range(n, len(data)):
        diffs = np.diff(data[i-n:i+1])
        up = np.sum(diffs[diffs > 0])
        down = -np.sum(diffs[diffs < 0])
        ag, al = up / n, down / n
        rsi[i] = 100.0 if al == 0 else 100.0 - (100.0 / (1.0 + ag / (al + 1e-9)))
    return rsi

def calc_macd_safe(data, f, s, sig):
    ema_f = pd.Series(data).ewm(span=f, adjust=False).mean()
    ema_s = pd.Series(data).ewm(span=s, adjust=False).mean()
    macd = ema_f - ema_s
    signal = macd.ewm(span=sig, adjust=False).mean()
    return macd.values, signal.values

def calc_psar_safe(high, low, accel=0.02, mx=0.2):
    psar = np.zeros_like(high)
    if len(high) < 2: return psar
    
    sar = low[0]; ep = high[0]; af = accel; bull = True
    for i in range(1, len(high)):
        sar = sar + af * (ep - sar)
        if bull:
            if low[i] < sar:
                bull = False; sar = ep; ep = low[i]; af = accel
            else:
                if high[i] > ep: ep = high[i]; af = min(af + accel, mx)
                sar = min(sar, low[i-1], low[max(0, i-2)])
        else:
            if high[i] > sar:
                bull = True; sar = ep; ep = high[i]; af = accel
            else:
                if low[i] < ep: ep = low[i]; af = min(af + accel, mx)
                sar = max(sar, high[i-1], high[max(0, i-2)])
        psar[i] = sar
    return psar

def calc_atr_gpu(high, low, close, n=14):
    atr = np.zeros_like(close)
    if len(close) < 2: return atr
    for i in range(1, len(close)):
        tr = max(abs(high[i]-low[i]), abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
        if i < n: atr[i] = tr
        else: atr[i] = (atr[i-1] * (n-1) + tr) / n
    return atr

def calc_adx_gpu(high, low, close, n=14):
    atr = calc_atr_gpu(high, low, close, n)
    plus_dm = np.zeros_like(close)
    minus_dm = np.zeros_like(close)
    for i in range(1, len(close)):
        up = high[i] - high[i-1]
        down = low[i-1] - low[i]
        if up > down and up > 0: plus_dm[i] = up
        if down > up and down > 0: minus_dm[i] = down
    
    smooth_p = np.zeros_like(close)
    smooth_m = np.zeros_like(close)
    adx = np.zeros_like(close)
    dx = np.zeros_like(close)
    
    for i in range(n, len(close)):
        if i == n:
            smooth_p[i] = np.sum(plus_dm[i-n:i])
            smooth_m[i] = np.sum(minus_dm[i-n:i])
        else:
            smooth_p[i] = smooth_p[i-1] * ((n-1)/n) + plus_dm[i]
            smooth_m[i] = smooth_m[i-1] * ((n-1)/n) + minus_dm[i]
        
        tr_sum = atr[i] * n
        plus_di = 100 * (smooth_p[i] / (tr_sum + 1e-9))
        minus_di = 100 * (smooth_m[i] / (tr_sum + 1e-9))
        dx[i] = 100 * abs(plus_di - minus_di) / max(1.0, plus_di + minus_di)
        
        if i == n*2: adx[i] = dx[i]
        elif i > n*2: adx[i] = (adx[i-1] * (n-1) + dx[i]) / n
    return adx

def calc_stoch_safe(high, low, close, n):
    low_min = pd.Series(low).rolling(n).min()
    high_max = pd.Series(high).rolling(n).max()
    k = 100 * (close - low_min) / (high_max - low_min + 1e-9)
    return k.values

# ── Simulation ──────────────────────────────────────────────────────────────

def run_detailed_simulation(dna_path, year_label, start_date, end_date):
    print(f"--- {year_label} | MORPH-SYNC (v7.0) ---")
    if not os.path.exists(dna_path):
        print(f"Error: {dna_path} not found."); return

    with open(dna_path, 'r') as f:
        dna = json.load(f)

    # v9.3 Optimized Loader
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    f1 = os.path.join(data_dir, "ETH_USDT_pool.csv")
    f2 = os.path.join(data_dir, "BTC_USDT_pool.csv")
    
    if not os.path.exists(f1) or not os.path.exists(f2):
        print("Data files missing in 'data/' folder. Falling back to Loader..."); 
        loader = DataLoader()
        data = loader.get_pair_data(config.BASE_PAIR, config.QUOTE_PAIR, 1600)
    else:
        print("Loading local CSVs (f32 aligned)...")
        df1 = pd.read_csv(f1, index_col=0); df1.index = pd.to_datetime(df1.index)
        df2 = pd.read_csv(f2, index_col=0); df2.index = pd.to_datetime(df2.index)
        data = pd.merge(df1[['close','high','low']], df2[['close','high','low']], left_index=True, right_index=True, suffixes=('_1','_2'))
    
    data = data[(data.index >= start_date) & (data.index < end_date)]
    if data.empty:
        print(f"No data for range."); return

    c1, c2 = data['close_1'].values, data['close_2'].values
    h1, l1 = data['high_1'].values, data['low_1'].values
    h2, l2 = data['high_2'].values, data['low_2'].values
    ratios  = c1 / c2
    r_highs = h1 / l2   
    r_lows  = l1 / h2   
    
    print(f"  [Data Health] Ratios: {ratios[0]:.6f} -> {ratios[-1]:.6f} (Total: {len(ratios)})")

    # Indicators
    win = int(dna.get('lookback_window', 100))
    ma_win = calc_sma_safe(ratios, win)
    std_win = calc_std_safe(ratios, win)
    rsi_p = int(dna.get('rsi_period', 14))
    rsi = calc_rsi_simple(ratios, rsi_p)
    ma_slow = calc_sma_safe(ratios, int(dna.get('trend_ma_period', 200)))
    ma_fast = calc_sma_safe(ratios, int(dna.get('ma_fast_period', 50)))
    
    # Pro indicators
    macd, macd_sig = calc_macd_safe(ratios, int(dna.get('macd_fast',12)), int(dna.get('macd_slow',26)), int(dna.get('macd_signal',9)))
    psar = calc_psar_safe(r_highs, r_lows, dna.get('ps_accel', 0.02))
    atr = calc_atr_gpu(r_highs, r_lows, ratios, 14)
    stoch_k = calc_stoch_safe(r_highs, r_lows, ratios, int(dna.get('stoch_period', 14)))
    adx = calc_adx_gpu(r_highs, r_lows, ratios, 14)
    
    pct_chg = np.abs(np.diff(ratios, prepend=ratios[0])) / (ratios + 1e-9)
    vol_look = int(dna.get('volatility_lookback', 20))
    vol_sma = calc_sma_safe(pct_chg, vol_look)
    vol_std = calc_std_safe(pct_chg, vol_look)

    # State
    equity = 1.0; peak = 1.0; max_dd = 0.0; max_dd_time = "None"
    pos = 0; ent_idx = 0; ent_p = 0.0; active_lev = 1.0
    sl_p = 0.0; tp_p = 0.0; trades = 0; is_morphed = False; pyramided = False
    pending_sig = 0; pending_p = 0.0; trigger_z = 0.0

    # v9.3 Consts
    IS_LIMIT = dna.get('order_type', 'LIMIT') == 'LIMIT'
    FEE_RATE = 0.00025 if IS_LIMIT else 0.0006
    SLIPPAGE = 0.0005 if IS_LIMIT else 0.0015
    BUFFER = max(0.00001, dna.get('sl_dip_buffer_pct', 0.0005))
    
    start_i = max(win, rsi_p, vol_look, 2000)
    
    # Cast indicators to f32 for better alignment with GPU
    ma_win = ma_win.astype(np.float32)
    std_win = std_win.astype(np.float32)
    rsi = rsi.astype(np.float32)
    ma_slow = ma_slow.astype(np.float32)
    ma_fast = ma_fast.astype(np.float32)
    macd = macd.astype(np.float32)
    macd_sig = macd_sig.astype(np.float32)
    psar = psar.astype(np.float32)
    atr = atr.astype(np.float32)
    stoch_k = stoch_k.astype(np.float32)
    adx = adx.astype(np.float32)
    vol_std = vol_std.astype(np.float32)

    max_z_seen = 0.0
    for i in range(start_i, len(ratios)):
        price = np.float32(ratios[i])
        prev = np.float32(ratios[i-1])
        r_low = np.float32(r_lows[i])
        r_high = np.float32(r_highs[i])
        
        cur_z_raw = abs((price - ma_win[i]) / (std_win[i] + 1e-9))
        max_z_seen = max(max_z_seen, cur_z_raw)
        
        if pos != 0:
            # Morph
            if dna.get('ex_morph_en', 0) >= 1 and not is_morphed:
                trend_ok = (price > ma_fast[i] > ma_slow[i]) if pos == 1 else (price < ma_fast[i] < ma_slow[i])
                if trend_ok:
                    is_morphed = True
                    sl_p = ent_p * (1 - dna.get('morph_sl_pct', 0.02)) if pos == 1 else ent_p * (1 + dna.get('morph_sl_pct', 0.02))
                    tp_p = ent_p * (1 + dna.get('morph_tp_pct', 0.15)) if pos == 1 else ent_p * (1 - dna.get('morph_tp_pct', 0.15))

            worst = r_lows[i] if pos == 1 else r_highs[i]
            pnl = (worst / ent_p - 1.0) if pos == 1 else (1.0 - worst / ent_p)
            f_eq = equity * (1.0 + pnl * active_lev)
            if f_eq <= 0.15: # v9.3 85% Liq
                equity = 0.0; max_dd = 1.0; break

            peak = max(peak, f_eq)
            max_dd = max(max_dd, (peak - f_eq) / max(peak, 0.000001))

            exited = False; exit_v = price
            can_exit = (i > ent_idx)
            
            if can_exit:
                # Exits...
                if dna.get('ex_sl_en', 1) >= 1:
                    if pos == 1 and r_lows[i] < sl_p: exited, exit_v = True, sl_p
                    elif pos == -1 and r_highs[i] > sl_p: exited, exit_v = True, sl_p
                
                if not exited and dna.get('ex_tp_en', 1) >= 1:
                    if pos == 1 and r_highs[i] > tp_p: exited, exit_v = True, tp_p
                    elif pos == -1 and r_lows[i] < tp_p: exited, exit_v = True, tp_p

                if not exited and dna.get('ex_time_en', 1) >= 1:
                    if (i - ent_idx) >= int(dna.get('max_hold_time', 240)): exited, exit_v = True, price

                if not exited and dna.get('ex_psar', 0) >= 1:
                    if (pos == 1 and r_lows[i] < psar[i]) or (pos == -1 and r_highs[i] > psar[i]): exited, exit_v = True, psar[i]

            if exited:
                exit_v = np.float32(np.clip(exit_v, r_low, r_high))
                p_raw = (exit_v / ent_p - 1.0) if pos == 1 else (1.0 - exit_v / ent_p)
                equity *= (1.0 + active_lev * (p_raw - FEE_RATE * 2.2 - SLIPPAGE))
                trades += 1; pos = 0; is_morphed = False; pyramided = False; peak = max(peak, equity)
            else:
                # Trailing
                dp = price - prev
                sl_atr_mult = dna.get('sl_atr_multiplier', 2.0)
                sl_atr = atr[i] * sl_atr_mult
                s_exit = dna.get('z_exit_aggression', 0) > 0.1 and abs((price - ma_win[i]) / (std_win[i] + 1e-9)) < (1.0 / (dna.get('z_exit_aggression', 0) + 1e-9))
                if pos == 1:
                    slt = dp * dna.get('sl_move_multiplier', 0) + price * dna.get('sl_time_move_pct', 0)
                    if s_exit: slt = max(slt, price * (1.0 - BUFFER) - sl_p)
                    sl_p = max(sl_p, min(sl_p + slt, price * (1.0 - BUFFER)))
                    upward_m = max(price - ent_p, 0.0)
                    sl_p = max(sl_p, ent_p * (1.0 - dna.get('stop_loss_pct', 0.02)) + upward_m * dna.get('sl_move_multiplier', 0) + (upward_m / max(price, 1e-9)) * sl_atr)
                    if dp > 0: tp_p += dp * dna.get('tp_move_multiplier', 0)
                else:
                    slt = dp * dna.get('sl_move_multiplier', 0) - price * dna.get('sl_time_move_pct', 0)
                    if s_exit: slt = min(slt, price * (1.0 + BUFFER) - sl_p)
                    sl_p = min(sl_p, max(sl_p + slt, price * (1.0 + BUFFER)))
                    down_m = max(ent_p - price, 0.0)
                    sl_p = min(sl_p, ent_p * (1.0 + dna.get('stop_loss_pct', 0.02)) - down_m * dna.get('sl_move_multiplier', 0) - (down_m / max(price, 1e-9)) * sl_atr)
                    if dp < 0: tp_p += dp * dna.get('tp_move_multiplier', 0)
        else:
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / max(peak, 0.000001))
            
            if pending_sig != 0:
                fill = (r_lows[i] < pending_p if pending_sig == 1 else r_highs[i] > pending_p) if IS_LIMIT else True
                if fill:
                    pos, ent_p, ent_idx = pending_sig, (pending_p if IS_LIMIT else price), i
                    sl_p = ent_p * (1 - dna.get('stop_loss_pct', 0.02)) if pos == 1 else ent_p * (1 + dna.get('stop_loss_pct', 0.02))
                    conf = min(abs(trigger_z) / max(0.1, dna.get('z_score_entry', 2)), 5.0)
                    s_tp = dna.get('take_profit_pct', 0.05) * (1.0 + conf * dna.get('tp_confidence_multiplier', 0))
                    tp_p = ent_p * (1 + s_tp) if pos == 1 else ent_p * (1 - s_tp)
                    
                    lev = dna.get('leverage', 1.0) * (max(equity, 0.01) ** dna.get('leverage_compound_rate', 0))
                    if dna.get('dynamic_leverage', 0) >= 1:
                        lev *= min(abs(trigger_z) / max(0.1, dna.get('z_score_entry', 2)), dna.get('confidence_multiplier', 1.0))
                    active_lev = min(lev, dna.get('max_leverage_cap', 25.0))
                    equity *= (1.0 - active_lev * FEE_RATE)
                    if equity > 1e12: equity = 1e12 # v9.3 Cap
                    is_morphed = False
                pending_sig = 0

            # Entry Trigger
            z = np.float32((price - ma_win[i]) / (std_win[i] + 1e-9))
            ma_ok = (dna.get('en_ma', 1) < 1) or (dna.get('use_ma_filter', 1) < 1) or (price > ma_slow[i] if z < 0 else price < ma_slow[i])
            vol_ok = (dna.get('en_vol', 1) < 1) or (vol_std[i] <= np.float32(dna.get('volatility_threshold', 0.005)))
            
            if ma_ok and vol_ok:
                adx_v = adx[i]
                adx_p = (dna.get('en_adx', 1) < 1) or (adx_v > dna.get('adx_threshold', 25))
                # Modular Entry Signal
                rsi_buy = (dna.get('en_rsi', 1) < 1) or (rsi[i] < dna.get('rsi_threshold', 49.5))
                stoch_buy = (dna.get('en_stoch', 1) < 1) or (stoch_k[i] < dna.get('stoch_threshold', 40))
                z_pass = (dna.get('en_zscore', 1) < 1) or (z <= -dna.get('z_score_entry', 1.2))
                macd_buy = (dna.get('en_macd', 0) < 1) or (macd[i] > macd_sig[i])
                bb_buy = True # TEST DISABLE: (dna.get('en_bb', 0) < 1) or (price < (ma_win[i] - std_win[i] * np.float32(dna.get('bb_std', 2.0))))

                if i % 250000 == 0:
                    print(f"DEBUG [{i}]: ma_ok={ma_ok} vol_ok={vol_ok} adx={adx_p}(v={adx_v:.1f}) rsi={rsi_buy} stoch={stoch_buy} z_pass={z_pass}(z={z:.2f}) macd={macd_buy} bb={bb_buy} | Max Z: {max_z_seen:.2f}")

                if adx_p and z_pass and rsi_buy and stoch_buy and macd_buy and bb_buy:
                    pending_sig, pending_p, trigger_z = 1, np.float32(price * 0.9998), z
                
                rsi_sell = (dna.get('en_rsi', 1) < 1) or (rsi[i] > (100 - dna.get('rsi_threshold', 30)))
                stoch_sell = (dna.get('en_stoch', 1) < 1) or (stoch_k[i] > (100 - dna.get('stoch_threshold', 20)))
                z_sell_pass = (dna.get('en_zscore', 1) < 1) or (z >= dna.get('z_score_entry', 2))
                macd_sell = (dna.get('en_macd', 0) < 1) or (macd[i] < macd_sig[i])
                bb_sell = (dna.get('en_bb', 0) < 1) or (price > (ma_win[i] + std_win[i] * np.float32(dna.get('bb_std', 2.0))))
                
                if adx_p and z_sell_pass and rsi_sell and stoch_sell and macd_sell and bb_sell:
                    pending_sig, pending_p, trigger_z = -1, np.float32(price * 1.0002), z

    print(f"\n{'='*40}\n बैलेंस (v9.1-9.3 Sync): ${equity:,.2e}\n{'='*40}\nTrades: {trades} | Max DD: {max_dd*100:.2f}%\n{'='*40}")

if __name__ == "__main__":
    df = "currentchampino copy 3_400x_dd21%.json"
    run_detailed_simulation(df, "4-YEAR STRESS-TEST", "2021-01-01", "2025-03-01")
