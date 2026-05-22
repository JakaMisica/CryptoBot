"""
GPU-Accelerated Genetic Trainer  v1  (Numba CUDA)
====================================================
All 200 bots simulated SIMULTANEOUSLY on RTX 3080.
Architecture:
  [CPU]  Load data, compute indicators for unique parameter sets
  [GPU]  CUDA kernel: 1 thread per bot, all running in parallel
  [CPU]  Sort results, save champion, mutate DNA

REQUIREMENT: For GPU acceleration, you MUST have the NVIDIA CUDA Toolkit installed.
Download it here: https://developer.nvidia.com/cuda-downloads
If missing, the script will automatically use CPU multiprocessing.
"""

import numpy as np
import random
import os
import json
import time
import sys
import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data_loader import DataLoader

# ── GPU / CPU detection ───────────────────────────────────────────────────────
try:
    from numba import cuda
    import numba as nb
    from numba import float64, int32, boolean
    # Smarter check: sometimes is_available() is False but gpus is not empty
    _GPU_AVAILABLE = len(cuda.gpus) > 0
except ImportError:
    _GPU_AVAILABLE = False
except Exception:
    _GPU_AVAILABLE = False

if _GPU_AVAILABLE:
    try:
        DEVICE_NAME = cuda.get_current_device().name.decode()
    except:
        DEVICE_NAME = "NVIDIA GPU"
else:
    DEVICE_NAME = "CPU"
    import multiprocessing

_SWITCHED_TO_CPU = False

CHAMP_PATH = os.path.join(os.path.dirname(__file__), "currentchampino.json")
HISTORY_LEN = 7000   # rolling candle window

# ── DNA parameter layout (index → meaning) ────────────────────────────────────
# We pack all DNA scalar values into a float64 array for GPU transfer
P_Z_ENTRY    = 0;  P_RSI_THR    = 1;  P_SL_PCT     = 2;  P_TP_PCT     = 3
P_MAX_HOLD   = 4;  P_LEVERAGE   = 5;  P_VOL_THR    = 6;  P_USE_MA     = 7
P_TP_EN      = 8;  P_DYN_LEV   = 9;  P_CONF_MULT  = 10; P_MAX_LEVCAP = 11
P_SL_MOV     = 12; P_TP_MOV    = 13; P_SL_BUF     = 14; P_SL_TMOV    = 15
P_Z_AGG      = 16; P_FEE       = 17; P_IS_LIMIT   = 18
N_PARAMS     = 19

# DNA → params array row
def dna_to_params(dna):
    is_limit = 1.0 if dna.get("order_type", "LIMIT") == "LIMIT" else 0.0
    fee      = 0.0001 if is_limit else 0.0006
    return np.array([
        dna["z_score_entry"],
        dna["rsi_threshold"],
        dna["stop_loss_pct"],
        dna["take_profit_pct"],
        float(dna["max_hold_time"]),
        dna["leverage"],
        dna.get("volatility_threshold", 0.005),
        1.0 if dna.get("use_ma_filter", 1) >= 1 else 0.0,
        1.0 if dna.get("tp_enabled", 1) >= 1 else 0.0,
        1.0 if dna.get("dynamic_leverage", 0) >= 1 else 0.0,
        dna.get("confidence_multiplier", 1.0),
        dna.get("max_leverage_cap", 25.0),
        dna.get("sl_move_multiplier", 0.0),
        dna.get("tp_move_multiplier", 0.0),
        max(0.00001, dna.get("sl_dip_buffer_pct", 0.0005)),
        dna.get("sl_time_move_pct", 0.0),
        dna.get("z_exit_aggression", 0.0),
        fee,
        is_limit,
    ], dtype=np.float64)

# ── CUDA kernel (runs on GPU) ─────────────────────────────────────────────────
if _GPU_AVAILABLE:
    @cuda.jit
    def _cuda_sim_kernel(
        r_c, r_h, r_l,          # (n_candles,) shared price arrays
        z_batch,                 # (n_bots, n_candles) pre-computed z-scores
        rsi_batch,               # (n_bots, n_candles)
        trend_batch,             # (n_bots, n_candles)
        vol_batch,               # (n_bots, n_candles)
        params,                  # (n_bots, N_PARAMS) DNA scalars
        start_i_arr,             # (n_bots,) first valid candle index
        n_candles,               # scalar total candle count
        equity_out,              # (n_bots,) OUTPUT
        dd_out,                  # (n_bots,) OUTPUT
        trades_out,              # (n_bots,) OUTPUT
        disq_out,                # (n_bots,) OUTPUT
    ):
        bot = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        if bot >= params.shape[0]:
            return

        LOFF     = 0.0002   # limit order offset (0.02%)

        z_entry  = params[bot, P_Z_ENTRY]
        rsi_thr  = params[bot, P_RSI_THR]
        sl_pct   = params[bot, P_SL_PCT]
        tp_pct   = params[bot, P_TP_PCT]
        max_hold = int(params[bot, P_MAX_HOLD])
        leverage = params[bot, P_LEVERAGE]
        vol_thr  = params[bot, P_VOL_THR]
        use_ma   = params[bot, P_USE_MA] >= 1.0
        tp_en    = params[bot, P_TP_EN] >= 1.0
        dyn_lev  = params[bot, P_DYN_LEV] >= 1.0
        conf_m   = params[bot, P_CONF_MULT]
        max_cap  = params[bot, P_MAX_LEVCAP]
        sl_mov   = params[bot, P_SL_MOV]
        tp_mov   = params[bot, P_TP_MOV]
        sl_buf   = params[bot, P_SL_BUF]
        sl_tmov  = params[bot, P_SL_TMOV]
        z_agg    = params[bot, P_Z_AGG]
        FEE      = params[bot, P_FEE]
        is_lim   = params[bot, P_IS_LIMIT] >= 1.0

        start_i  = int(start_i_arr[bot])
        equity   = 1.0;  peak = 1.0;  dd_max = 0.0
        tc       = 0;    pos  = 0;    ent_idx = 0
        ent_p    = 0.0;  sl_p = 0.0;  tp_p   = 0.0
        act_lev  = leverage
        pend_sig = 0;    pend_p = 0.0

        for i in range(start_i, n_candles - 1):
            zs = z_batch[bot, i];  rs = rsi_batch[bot, i]
            st = trend_batch[bot, i];  sv = vol_batch[bot, i]
            rc = r_c[i];  rh = r_h[i];  rl = r_l[i]

            # ── EXIT ──────────────────────────────────────────────────────────
            if pos != 0 and i > ent_idx:
                exited = False;  exit_v = 0.0
                if pos == 1:
                    if rl < sl_p:
                        exited = True;  exit_v = sl_p
                    elif tp_en and rh > tp_p:
                        exited = True;  exit_v = tp_p
                else:
                    if rh > sl_p:
                        exited = True;  exit_v = sl_p
                    elif tp_en and rl < tp_p:
                        exited = True;  exit_v = tp_p
                if not exited and (i - ent_idx) >= max_hold:
                    exited = True;  exit_v = rc

                if exited:
                    tc += 1
                    pnl = (exit_v / ent_p - 1.0) if pos == 1 else (1.0 - exit_v / ent_p)
                    equity *= (1.0 + pnl * act_lev - FEE)
                    pos = 0
                    if equity > peak: peak = equity
                    dd = (peak - equity) / (peak + 1e-9)
                    if dd > dd_max: dd_max = dd
                    if equity <= 0.0:
                        equity_out[bot] = 0.0; dd_out[bot] = 100.0
                        trades_out[bot] = tc;  disq_out[bot] = True
                        return
                else:
                    dp    = r_c[i] - r_c[i - 1]
                    t_mv  = rc * sl_tmov
                    s_ex  = z_agg > 0.0 and abs(zs) < (1.0 / (z_agg + 1e-9))
                    if pos == 1:
                        n_sl = sl_p + dp * sl_mov + t_mv
                        if s_ex and n_sl < rc * (1.0 - sl_buf):
                            n_sl = rc * (1.0 - its)
                        tmp  = rc * (1.0 - sl_buf)
                        sl_p = max(sl_p, (n_sl if n_sl < tmp else tmp))
                        if dp > 0.0: tp_p += dp * tp_mov
                    else:
                        n_sl = sl_p + dp * sl_mov - t_mv
                        if s_ex and n_sl > rc * (1.0 + sl_buf):
                            n_sl = rc * (1.0 + sl_buf)
                        tmp  = rc * (1.0 + sl_buf)
                        sl_p = min(sl_p, (n_sl if n_sl > tmp else tmp))
                        if dp < 0.0: tp_p += dp * tp_mov

            # ── ENTRY ─────────────────────────────────────────────────────────
            if pos == 0:
                if pend_sig != 0:
                    if is_lim:
                        filled = (pend_sig == 1 and rl < pend_p) or \
                                 (pend_sig == -1 and rh > pend_p)
                    else:
                        filled = True   # market: always fills next candle
                    if filled:
                        pos = pend_sig;  ent_p = pend_p;  ent_idx = i
                        sl_p = ent_p * (1.0 - sl_pct) if pos == 1 else ent_p * (1.0 + sl_pct)
                        tp_p = ent_p * (1.0 + tp_pct) if pos == 1 else ent_p * (1.0 - tp_pct)
                        act_lev = leverage
                        if dyn_lev:
                            conf    = abs(z_batch[bot, i - 1]) / z_entry
                            act_lev = leverage * (conf if conf < conf_m else conf_m)
                        if act_lev > max_cap: act_lev = max_cap
                    pend_sig = 0

                if z_entry > 0.0:
                    ma_ok = (not use_ma) or (rc > st if zs < 0.0 else rc < st)
                    vol_ok = sv <= vol_thr
                    if zs <= -z_entry and rs <= rsi_thr and ma_ok and vol_ok:
                        pend_sig = 1
                        pend_p = rc * (1.0 - LOFF) if is_lim else rc
                    elif zs >= z_entry and rs >= (100.0 - rsi_thr) and ma_ok and vol_ok:
                        pend_sig = -1
                        pend_p = rc * (1.0 + LOFF) if is_lim else rc

        equity_out[bot]  = equity
        dd_out[bot]      = dd_max * 100.0
        trades_out[bot]  = tc
        disq_out[bot]    = False

# ── CPU indicator helpers (Numba JIT — lightning fast) ─────────────────────────
@nb.njit(cache=True)
def rolling_mean(a, n):
    ret = np.cumsum(a)
    ret[n:] = ret[n:] - ret[:-n]
    res = np.empty_like(a); res[:n-1] = np.nan
    res[n-1:] = ret[n-1:] / n
    return res

@nb.njit(cache=True)
def rolling_std(a, n):
    m  = rolling_mean(a, n)
    m2 = rolling_mean(a * a, n)
    return np.sqrt(np.maximum(0.0, (m2 - m * m) * (n / (n - 1))))

@nb.njit(cache=True)
def calc_rsi(prices, n):
    d    = prices[1:] - prices[:-1]
    ups  = np.zeros(len(d)); dns = np.zeros(len(d))
    for i in range(len(d)):
        if d[i] > 0: ups[i] = d[i]
        else: dns[i] = -d[i]
    
    m_up = rolling_mean(ups, n)
    m_dn = rolling_mean(dns, n)
    
    # Concatenate manually for Numba compatibility
    res = np.empty(len(prices))
    res[0] = 50.0
    for i in range(len(m_up)):
        rs = m_up[i] / (m_dn[i] + 1e-9)
        res[i+1] = 100.0 - 100.0 / (1.0 + rs)
    return res

# ── Build indicator arrays for a full population ──────────────────────────────
def compute_indicator_batch(bots, r_c, pct_chg):
    """
    Returns z_batch, rsi_batch, trend_batch, vol_batch of shape (n_bots, n_candles)
    and start_i_arr of shape (n_bots,).
    Reuses computation for bots that share identical indicator parameters.
    """
    n = len(r_c)
    n_bots = len(bots)

    z_batch     = np.empty((n_bots, n), dtype=np.float64)
    rsi_batch   = np.empty((n_bots, n), dtype=np.float64)
    trend_batch = np.empty((n_bots, n), dtype=np.float64)
    vol_batch   = np.empty((n_bots, n), dtype=np.float64)
    start_i_arr = np.empty(n_bots, dtype=np.int32)

    ind_cache = {}   # (win, rsi_p, ma_p, vol_p) → arrays

    for b_idx, dna in enumerate(bots):
        win    = int(dna["lookback_window"])
        rsi_p  = int(dna["rsi_period"])
        ma_p   = int(min(dna["trend_ma_period"], n - 1))
        vol_p  = int(dna.get("volatility_lookback", 100))
        key    = (win, rsi_p, ma_p, vol_p)

        if key not in ind_cache:
            ma      = rolling_mean(r_c, win)
            std     = rolling_std(r_c, win)
            z       = (r_c - ma) / (std + 1e-9)
            rsi     = calc_rsi(r_c, rsi_p)
            trend   = rolling_mean(r_c, ma_p)
            vol_raw = rolling_std(pct_chg, vol_p)
            vol     = np.concatenate([[0.0], vol_raw])
            ind_cache[key] = (z, rsi, trend, vol)

        z_s, rs, tr, vl = ind_cache[key]
        z_batch[b_idx, :]     = z_s
        rsi_batch[b_idx, :]   = rs
        trend_batch[b_idx, :] = tr
        vol_batch[b_idx, :]   = vl
        start_i_arr[b_idx]    = np.int32(max(win, rsi_p, ma_p, vol_p) + 1)

    return z_batch, rsi_batch, trend_batch, vol_batch, start_i_arr

# ── Run one generation on GPU ─────────────────────────────────────────────────
def evaluate_on_gpu(bots_dna, r_c, r_h, r_l, pct_chg):
    n_bots   = len(bots_dna)
    n_candles = len(r_c)

    # Build indicator batch on CPU
    z_b, rs_b, tr_b, vl_b, si_arr = compute_indicator_batch(bots_dna, r_c, pct_chg)

    # Build params array
    params = np.vstack([dna_to_params(d) for d in bots_dna]).astype(np.float64)

    # Transfer to GPU
    d_rc    = cuda.to_device(r_c.astype(np.float64))
    d_rh    = cuda.to_device(r_h.astype(np.float64))
    d_rl    = cuda.to_device(r_l.astype(np.float64))
    d_z     = cuda.to_device(z_b)
    d_rsi   = cuda.to_device(rs_b)
    d_trend = cuda.to_device(tr_b)
    d_vol   = cuda.to_device(vl_b)
    d_par   = cuda.to_device(params)
    d_si    = cuda.to_device(si_arr)

    d_eq    = cuda.device_array(n_bots, dtype=np.float64)
    d_dd    = cuda.device_array(n_bots, dtype=np.float64)
    d_tc    = cuda.device_array(n_bots, dtype=np.int32)
    d_disq  = cuda.device_array(n_bots, dtype=np.int32)

    # Launch kernel: 1 thread per bot
    threads_per_block = 32
    blocks = (n_bots + threads_per_block - 1) // threads_per_block
    _cuda_sim_kernel[blocks, threads_per_block](
        d_rc, d_rh, d_rl,
        d_z, d_rsi, d_trend, d_vol,
        d_par, d_si, n_candles,
        d_eq, d_dd, d_tc, d_disq
    )
    cuda.synchronize()

    equity = d_eq.copy_to_host()
    dd     = d_dd.copy_to_host()
    trades = d_tc.copy_to_host()
    disq   = d_disq.copy_to_host().astype(bool)
    return equity, dd, trades, disq

# ── CPU fallback (for machines without GPU) ───────────────────────────────────
_G_RC = _G_RH = _G_RL = _G_PCT = None
_CPU_CACHE = {}

def _cpu_init(rc, rh, rl, pct):
    global _G_RC, _G_RH, _G_RL, _G_PCT, _CPU_CACHE
    _G_RC, _G_RH, _G_RL, _G_PCT = rc, rh, rl, pct
    _CPU_CACHE = {}

def _cpu_worker(dna):
    global _G_RC, _G_RH, _G_RL, _G_PCT, _CPU_CACHE
    r_c, r_h, r_l = _G_RC, _G_RH, _G_RL
    n = len(r_c)
    win   = int(dna["lookback_window"]); rsi_p = int(dna["rsi_period"])
    ma_p  = int(min(dna["trend_ma_period"], n - 1))
    vol_p = int(dna.get("volatility_lookback", 100))
    key   = (win, rsi_p, ma_p, vol_p)

    if key in _CPU_CACHE:
        z, rsi, trend, vol = _CPU_CACHE[key]
    else:
        ma    = rolling_mean(r_c, win); std = rolling_std(r_c, win)
        z     = (r_c - ma) / (std + 1e-9)
        rsi   = calc_rsi(r_c, rsi_p)
        trend = rolling_mean(r_c, ma_p)
        vol   = np.empty(n)
        vol[0]= 0.0; vol[1:] = rolling_std(_G_PCT, vol_p)
        if len(_CPU_CACHE) < 20: _CPU_CACHE[key] = (z, rsi, trend, vol)

    start_i = max(win, rsi_p, ma_p, vol_p) + 1

    is_lim  = dna.get("order_type", "LIMIT") == "LIMIT"
    FEE     = 0.0001 if is_lim else 0.0006
    LOFF    = 0.0002
    BREATH  = max(0.00001, dna.get("sl_dip_buffer_pct", 0.0005))
    equity = 1.0; peak = 1.0; dd_max = 0.0; tc = 0; pos = 0
    ent_p = 0.0; ent_idx = 0; sl_p = 0.0; tp_p = 0.0
    act_lev = dna["leverage"]; pend_sig = 0; pend_p = 0.0

    for i in range(start_i, n - 1):
        zs = z[i]; rs = rsi[i]; st = trend[i]; sv = vol[i]
        rc = r_c[i]; rh = r_h[i]; rl = r_l[i]
        if pos != 0 and i > ent_idx:
            exited = False; exit_v = 0.0
            if pos == 1:
                if rl < sl_p:   exited = True; exit_v = sl_p
                elif dna.get("tp_enabled", 1) >= 1 and rh > tp_p: exited = True; exit_v = tp_p
            else:
                if rh > sl_p:   exited = True; exit_v = sl_p
                elif dna.get("tp_enabled", 1) >= 1 and rl < tp_p: exited = True; exit_v = tp_p
            if not exited and (i - ent_idx) >= dna["max_hold_time"]: exited = True; exit_v = rc
            if exited:
                tc += 1
                pnl = (exit_v / ent_p - 1) if pos == 1 else (1 - exit_v / ent_p)
                equity *= (1 + pnl * act_lev - FEE)
                pos = 0
                if equity > peak: peak = equity
                dd = (peak - equity) / (peak + 1e-9)
                if dd > dd_max: dd_max = dd
                if equity <= 0: return 0.0, 100.0, True, tc
            else:
                dp = r_c[i] - r_c[i-1]; t_mv = rc * dna.get("sl_time_move_pct", 0)
                s_ex = dna.get("z_exit_aggression", 0) > 0 and abs(zs) < (1/(dna.get("z_exit_aggression",0)+1e-9))
                if pos == 1:
                    n_sl = sl_p + dp*dna.get("sl_move_multiplier",0) + t_mv
                    if s_ex: n_sl = max(n_sl, rc*(1-BREATH))
                    sl_p = max(sl_p, min(n_sl, rc*(1-BREATH)))
                    if dp > 0: tp_p += dp*dna.get("tp_move_multiplier",0)
                else:
                    n_sl = sl_p + dp*dna.get("sl_move_multiplier",0) - t_mv
                    if s_ex: n_sl = min(n_sl, rc*(1+BREATH))
                    sl_p = min(sl_p, max(n_sl, rc*(1+BREATH)))
                    if dp < 0: tp_p += dp*dna.get("tp_move_multiplier",0)
        if pos == 0:
            if pend_sig != 0:
                if is_lim: filled = (pend_sig==1 and rl < pend_p) or (pend_sig==-1 and rh > pend_p)
                else: filled = True
                if filled:
                    pos = pend_sig; ent_p = pend_p; ent_idx = i
                    sl_p = ent_p*(1-dna["stop_loss_pct"]) if pos==1 else ent_p*(1+dna["stop_loss_pct"])
                    tp_p = ent_p*(1+dna["take_profit_pct"]) if pos==1 else ent_p*(1-dna["take_profit_pct"])
                    act_lev = dna["leverage"]
                    if dna.get("dynamic_leverage",0) >= 1:
                        conf = abs(z[i-1]) / dna["z_score_entry"]
                        act_lev *= min(conf, dna.get("confidence_multiplier",1.0))
                    act_lev = min(act_lev, dna.get("max_leverage_cap",100.0))
                pend_sig = 0
            ma_ok  = (dna.get("use_ma_filter",1)<=0) or (rc>st if zs<0 else rc<st)
            vol_ok = sv <= dna.get("volatility_threshold", 0.005)
            if zs <= -dna["z_score_entry"] and rs <= dna["rsi_threshold"] and ma_ok and vol_ok:
                pend_sig = 1; pend_p = rc*(1-LOFF) if is_lim else rc
            elif zs >= dna["z_score_entry"] and rs >= (100-dna["rsi_threshold"]) and ma_ok and vol_ok:
                pend_sig = -1; pend_p = rc*(1+LOFF) if is_lim else rc
    return float(equity), float(dd_max*100), False, tc

# ── DNA class ─────────────────────────────────────────────────────────────────
class Bot:
    def __init__(self, dna=None):
        self.dna = dna if dna is not None else self._random_dna()
        self.fitness = 0.0; self.max_dd = 0.0
        self.trade_count = 0; self.disqualified = False

    def _random_dna(self):
        return {
            "z_score_entry":        random.uniform(1.2, 4.0),
            "z_score_exit":         0.0,
            "lookback_window":      random.randint(10, 200),
            "stop_loss_pct":        random.uniform(0.01, 0.08),
            "max_hold_time":        random.randint(30, 10000),
            "leverage":             random.uniform(5.0, 50.0),
            "rsi_period":           random.randint(5, 30),
            "rsi_threshold":        random.uniform(5.0, 60.0),
            "take_profit_pct":      random.uniform(0.0005, 0.05),
            "trend_ma_period":      random.randint(100, 5000),
            "sl_move_multiplier":   random.uniform(0.0, 1.0),
            "tp_move_multiplier":   random.uniform(0.0, 1.0),
            "tp_enabled":           1,
            "use_ma_filter":        1,
            "dynamic_leverage":     random.choice([0, 1]),
            "confidence_multiplier":random.uniform(1.0, 5.0),
            "max_leverage_cap":     random.uniform(10.0, 80.0),
            "sl_time_move_pct":     random.uniform(0.0, 0.00005),
            "sl_dip_buffer_pct":    random.uniform(0.0001, 0.001),
            "z_exit_aggression":    random.uniform(0.0, 5.0),
            "volatility_lookback":  random.randint(20, 200),
            "volatility_threshold": random.uniform(0.001, 0.01),
            "order_type":           random.choice(["LIMIT", "MARKET"]),
        }

    def _fill_defaults(self, dna):
        defaults = self._random_dna()
        defaults.update(dna)
        return defaults

    def mutate(self, rate=0.10):
        if random.random() < rate:
            cur = self.dna.get("order_type", "LIMIT")
            self.dna["order_type"] = "MARKET" if cur == "LIMIT" else "LIMIT"
        for gene in list(self.dna.keys()):
            if random.random() < rate:
                val = self.dna[gene]
                if not isinstance(val, (int, float)): continue
                if gene in ["use_ma_filter", "tp_enabled", "dynamic_leverage"]:
                    self.dna[gene] = 1 if val <= 0 else 0; continue
                chg = random.uniform(0.8, 1.2)
                self.dna[gene] = max(10, int(val*chg)) if isinstance(val, int) else val*chg
                if gene == "stop_loss_pct":    self.dna[gene] = max(0.001, min(0.2, self.dna[gene]))
                if gene == "take_profit_pct":  self.dna[gene] = max(0.0005, min(0.4, self.dna[gene]))

# ── Genetic manager ───────────────────────────────────────────────────────────
class GeneticManager:
    POP = 300   # larger population benefits GPU (all run simultaneously anyway)
    SURVIVORS = 15

    def __init__(self):
        self.population = [Bot() for _ in range(self.POP)]
        # Load existing champion if available
        if os.path.exists(CHAMP_PATH):
            try:
                with open(CHAMP_PATH) as f: champ_dna = json.load(f)
                print(f"✅ SEEDING FROM CHAMP: {CHAMP_PATH}")
                # Index 0 is the pure champ
                b = Bot(); b.dna = b._fill_defaults(champ_dna)
                self.population[0] = b
                # Next 99 are jittered copies
                for i in range(1, 100):
                    child = Bot(dna=champ_dna.copy())
                    child.mutate(rate=0.06) # Add 6% variety
                    self.population[i] = child
            except Exception as e:
                print(f"Error loading champ: {e}")

    def evolve(self, r_c, r_h, r_l, pct_chg, use_gpu):
        dnas = [b.dna for b in self.population]

        if use_gpu:
            equity, dd, trades, disq = evaluate_on_gpu(dnas, r_c, r_h, r_l, pct_chg)
        else:
            with multiprocessing.Pool(
                processes=max(1, multiprocessing.cpu_count()-1),
                initializer=_cpu_init, initargs=(r_c, r_h, r_l, pct_chg)
            ) as pool:
                results = pool.map(_cpu_worker, dnas)
            equity = np.array([r[0] for r in results])
            dd     = np.array([r[1] for r in results])
            disq   = np.array([r[2] for r in results])
            trades = np.array([r[3] for r in results])

        # Score and rank
        for i, bot in enumerate(self.population):
            bot.fitness      = float(equity[i])
            bot.max_dd       = float(dd[i])
            bot.trade_count  = int(trades[i])
            bot.disqualified = bool(disq[i])
            safe_eq = max(0.1, bot.fitness)
            bot.sort_score = (np.log10(safe_eq) * 100) * ((1.0 - dd[i]/100)**4) if not bot.disqualified else -1e18

        self.population.sort(key=lambda b: -b.sort_score)
        champion = self.population[0]
        survivors = self.population[:self.SURVIVORS]

        # Breed next generation
        num_genes = [g for g, v in survivors[0].dna.items() if isinstance(v, (int, float))]
        new_gen = [Bot(dna=b.dna.copy()) for b in survivors]   # elites survive
        while len(new_gen) < self.POP:
            parent = random.choice(survivors)
            child = Bot(dna=parent.dna.copy())
            child.mutate(0.12)
            new_gen.append(child)
        self.population = new_gen
        return champion

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global _SWITCHED_TO_CPU
    mode = "GPU" if _GPU_AVAILABLE else "CPU (multiprocessing)"
    
    print(f"\n{'='*55}")
    print(f"  GPU TRAINER — {mode}")
    print(f"  Population: {GeneticManager.POP} bots | Candles: {HISTORY_LEN}")
    print(f"{'='*55}\n")

    loader = DataLoader()
    data   = loader.get_pair_data("ETH/USDT", "BTC/USDT", 365)
    r_c_full = data["close_1"].values / data["close_2"].values
    r_h_full = data["high_1"].values  / data["low_2"].values
    r_l_full = data["low_1"].values   / data["high_2"].values
    n        = min(HISTORY_LEN, len(r_c_full))
    r_c      = r_c_full[-n:].astype(np.float64)
    r_h      = r_h_full[-n:].astype(np.float64)
    r_l      = r_l_full[-n:].astype(np.float64)
    pct_chg  = np.abs(np.diff(r_c) / (r_c[:-1] + 1e-9))
    print(f"Data loaded: {n:,} candles ready.")

    if _GPU_AVAILABLE:
        print("Warming up CUDA JIT (first gen may be slow)...")

    manager    = GeneticManager()
    best_score = -1e18

    for gen in range(50000):
        t0 = time.time()
        try:
            current_mode_is_gpu = _GPU_AVAILABLE and not _SWITCHED_TO_CPU
            champ = manager.evolve(r_c, r_h, r_l, pct_chg, current_mode_is_gpu)
        except Exception as e:
            if "libNVVM" in str(e) or "nvvm.dll" in str(e):
                print(f"\n⚠️  GPU ERROR: CUDA Compiler (NVVM) not found. Falling back to CPU...")
                print("💡 To fix this, install the CUDA Toolkit: https://developer.nvidia.com/cuda-downloads")
                _SWITCHED_TO_CPU = True
                continue
            print(f"Gen {gen} error: {e}"); continue

        elapsed = time.time() - t0
        if champ.sort_score > best_score:
            best_score = champ.sort_score
            bal = f"{champ.fitness:.2e}" if champ.fitness > 1e12 else f"{champ.fitness:,.2f}"
            print(f"\n{'🏆'*2} NEW CHAMP {'🏆'*2}  Gen {gen} | "
                  f"Balance: ${bal} | Trades: {champ.trade_count} | DD: {champ.max_dd:.2f}%")
            with open(CHAMP_PATH, "w") as f: json.dump(champ.dna, f, indent=4)
        if gen % 5 == 0:
            cur_mode = "GPU" if (_GPU_AVAILABLE and not _SWITCHED_TO_CPU) else "CPU (Fallback)"
            bal = f"{champ.fitness:.2e}" if champ.fitness > 1e12 else f"{champ.fitness:,.2f}"
            print(f"Gen {gen:04d} | {'V' if not champ.disqualified else 'X'} | "
                  f"${bal} | {elapsed:.2f}s/gen | mode={cur_mode}")

if __name__ == "__main__":
    main()
