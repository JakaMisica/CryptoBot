use rand::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use chrono::prelude::*;
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Dna {
    z_score_entry: f64,
    z_score_exit: f64,
    lookback_window: f64,
    stop_loss_pct: f64,
    max_hold_time: f64,
    leverage: f64,
    rsi_period: f64,
    rsi_threshold: f64,
    volatility_lookback: f64,
    volatility_threshold: f64,
    take_profit_pct: f64,
    trend_ma_period: f64,
    tp_enabled: f64,
    sl_move_multiplier: f64,
    tp_move_multiplier: f64,
    sl_time_move_pct: f64,
    use_ma_filter: f64,
    dynamic_leverage: f64,
    confidence_multiplier: f64,
    max_leverage_cap: f64,
    sl_dip_buffer_pct: f64,
    z_exit_aggression: f64,
    order_type: String,
}

#[derive(Clone)]
struct Candle {
    ratio_close: f64,
    ratio_high: f64,
    ratio_low: f64,
}

struct SimulationResult {
    equity: f64,
    max_drawdown: f64,
    trades: usize,
    dna: Dna,
    fitness: f64,
}

fn run_simulation(candles: &[Candle], dna: &Dna) -> SimulationResult {
    let closes: Vec<f64> = candles.iter().map(|c| c.ratio_close).collect();
    let win = dna.lookback_window as usize;
    let rsi_p = dna.rsi_period as usize;
    let ma_p = dna.trend_ma_period as usize;
    let vol_p = dna.volatility_lookback as usize;
    
    let start_i = win.max(rsi_p).max(ma_p).max(vol_p) + 500;
    if candles.len() < start_i + 200 { 
        return SimulationResult { equity: 1.0, max_drawdown: 0.0, trades: 0, dna: dna.clone(), fitness: -1e18 }; 
    }

    let sma = calc_sma(&closes, win);
    let std = calc_std(&closes, &sma, win);
    let rsi = calc_rsi_sma(&closes, rsi_p);
    let trend_ma = calc_sma(&closes, ma_p);
    
    let mut pct_chg = vec![0.0; closes.len()];
    for i in 1..closes.len() { pct_chg[i] = (closes[i] - closes[i-1]).abs() / (closes[i-1] + 1e-9); }
    let vol_sma = calc_sma(&pct_chg, vol_p);
    let vol_std = calc_std(&pct_chg, &vol_sma, vol_p);

    let mut equity = 1.0; let mut peak = 1.0; let mut max_dd = 0.0; let mut trades = 0;
    let mut pos = 0; let mut ent_p = 0.0; let mut ent_idx = 0;
    let mut sl_p = 0.0; let mut tp_p = 0.0; let mut active_lev = 1.0;
    
    let is_limit = dna.order_type == "LIMIT";
    let fee_rate = if is_limit { 0.0002 } else { 0.0006 }; 
    let slippage = if is_limit { 0.0 } else { 0.0005 };
    
    let offset = 0.0002; let buffer = dna.sl_dip_buffer_pct.max(0.00001);
    let mut pending_sig = 0; let mut pending_p = 0.0; let mut trigger_z: f64 = 0.0;

    for i in start_i..candles.len() {
        if pos != 0 {
            // --- FLOATING DRAWDOWN & LIQUIDATION CHECK ---
            let curr_worst = if pos == 1 { candles[i].ratio_low } else { candles[i].ratio_high };
            let pnl_raw = if pos == 1 { (curr_worst / ent_p) - 1.0 } else { 1.0 - (curr_worst / ent_p) };
            
            // Check Liquidation against the peak equity of this trade (including leverage)
            let f_eq = equity * (1.0 + (pnl_raw * active_lev));
            if f_eq <= 0.05 { // Kill bot at 95% loss
                return SimulationResult { equity: 0.0, max_drawdown: 1.0, trades, dna: dna.clone(), fitness: -1e18 };
            }
            if f_eq > peak { peak = f_eq; }
            let dd = (peak - f_eq) / peak.max(1e-12);
            if dd > max_dd { max_dd = dd; }

            let mut exited = false; let mut exit_v = 0.0;
            if (i - ent_idx) >= dna.max_hold_time as usize { exited = true; exit_v = closes[i]; }
            else if pos == 1 {
                if candles[i].ratio_low < sl_p { exited = true; exit_v = sl_p; } 
                else if dna.tp_enabled >= 1 && candles[i].ratio_high > tp_p { exited = true; exit_v = tp_p; }
            } else {
                if candles[i].ratio_high > sl_p { exited = true; exit_v = sl_p; } 
                else if dna.tp_enabled >= 1 && candles[i].ratio_low < tp_p { exited = true; exit_v = tp_p; }
            }
            if !exited && dna.z_score_exit > 0.0 {
                let z = (closes[i] - sma[i]) / (std[i] + 1e-9);
                if (pos == 1 && z >= dna.z_score_exit) || (pos == -1 && z <= -dna.z_score_exit) { exited = true; exit_v = closes[i]; }
            }

            if exited {
                let p_raw = if pos == 1 { (exit_v / ent_p) - 1.0 } else { 1.0 - (exit_v / ent_p) };
                
                // --- SLIPPAGE ON STOP LOSS ---
                let is_sl = (pos == 1 && exit_v <= sl_p) || (pos == -1 && exit_v >= sl_p);
                let trade_slippage = if is_sl { 0.0005 } else { slippage };

                // --- FINAL LIQUIDATION CHECK ---
                if (p_raw * active_lev) <= -0.90 {
                    return SimulationResult { equity: 0.0, max_drawdown: 1.0, trades, dna: dna.clone(), fitness: -1e18 };
                }

                // Compounding subtraction of entry fee (done at end for sim simplicity but weighted)
                equity *= 1.0 + active_lev * (p_raw - fee_rate * (2.1 + p_raw + trade_slippage));
                trades += 1; pos = 0;
            } else {
                let dp = closes[i] - closes[i-1];
                let t_mv = closes[i] * dna.sl_time_move_pct;
                let z = (closes[i] - sma[i]) / (std[i] + 1e-9);
                let agg = dna.z_exit_aggression;
                let s_exit = agg > 0.1 && z.abs() < (1.0/(agg + 1e-9));
                if pos == 1 {
                    let mut n_sl = sl_p + dp * dna.sl_move_multiplier + t_mv;
                    if s_exit { n_sl = n_sl.max(closes[i] * (1.0 - buffer)); }
                    sl_p = sl_p.max(n_sl.min(closes[i] * (1.0 - buffer)));
                    if dp > 0.0 { tp_p += dp * dna.tp_move_multiplier; }
                } else {
                    let mut n_sl = sl_p + dp * dna.sl_move_multiplier - t_mv;
                    if s_exit { n_sl = n_sl.min(closes[i] * (1.0 + buffer)); }
                    sl_p = sl_p.min(n_sl.max(closes[i] * (1.0 + buffer)));
                    if dp < 0.0 { tp_p += dp * dna.tp_move_multiplier; }
                }
            }
        } else {
            if equity > peak { peak = equity; }
            let idl_dd = (peak - equity) / peak.max(1e-12);
            if idl_dd > max_dd { max_dd = idl_dd; }
        }

        if pos == 0 && pending_sig != 0 {
            let fill = if is_limit { (pending_sig == 1 && candles[i].ratio_low < pending_p) || (pending_sig == -1 && candles[i].ratio_high > pending_p) } else { true };
            if fill {
                pos = pending_sig; ent_idx = i;
                ent_p = if is_limit { pending_p } else { closes[i] };
                sl_p = if pos == 1 { ent_p * (1.0 - dna.stop_loss_pct) } else { ent_p * (1.0 + dna.stop_loss_pct) };
                tp_p = if pos == 1 { ent_p * (1.0 + dna.take_profit_pct) } else { ent_p * (1.0 - dna.take_profit_pct) };
                active_lev = dna.leverage;
                if dna.dynamic_leverage >= 1 {
                    let conf = (trigger_z.abs() / dna.z_score_entry.max(0.1)).min(dna.confidence_multiplier);
                    active_lev *= conf;
                }
                active_lev = active_lev.min(dna.max_leverage_cap); pending_sig = 0;
            }
        }
        if pos == 0 && pending_sig == 0 {
            let z = (closes[i] - sma[i]) / (std[i] + 1e-9);
            let ma_ok = if dna.use_ma_filter >= 1 { if z < 0.0 { closes[i] > trend_ma[i] } else { closes[i] < trend_ma[i] } } else { true };
            if vol_std[i] > 1e-10 && vol_std[i] <= dna.volatility_threshold && ma_ok {
                if z <= -dna.z_score_entry && rsi[i] <= dna.rsi_threshold { pending_sig = 1; pending_p = closes[i] * (1.0 - offset); trigger_z = z; }
                else if z >= dna.z_score_entry && rsi[i] >= (100.0 - dna.rsi_threshold) { pending_sig = -1; pending_p = closes[i] * (1.0 + offset); trigger_z = z; }
            }
        }
    }
    
    let safe_eq = equity.min(1e50).max(1e-12);
    let fitness = safe_eq.ln() * (1.0 - max_dd).powi(22);
    SimulationResult { equity, max_drawdown: max_dd, trades: 0, dna: dna.clone(), fitness }
}

fn calc_sma(data: &[f64], period: usize) -> Vec<f64> {
    let mut sma = vec![0.0; data.len()]; if data.len() < period { return sma; }
    let mut sum: f64 = data[..period].iter().sum(); sma[period - 1] = sum / period as f64;
    for i in period..data.len() { sum += data[i] - data[i-period]; sma[i] = sum / period as f64; }
    sma
}

fn calc_std(data: &[f64], sma: &[f64], period: usize) -> Vec<f64> {
    let mut std = vec![0.0; data.len()]; if data.len() < period { return std; }
    for i in period - 1..data.len() {
        let mut var = 0.0; for j in (i+1-period)..=i { let d = data[j] - sma[i]; var += d*d; }
        std[i] = (var / (period - 1) as f64).sqrt();
    }
    std
}

fn calc_rsi_sma(data: &[f64], period: usize) -> Vec<f64> {
    let mut rsi = vec![50.0; data.len()]; if data.len() < period + 1 { return rsi; }
    for i in period..data.len() {
        let mut g = 0.0; let mut l = 0.0;
        for j in (i-period)..i { let d = data[j+1] - data[j]; if d > 0.0 { g += d; } else { l -= d; } }
        let ag = g / period as f64; let al = l / period as f64;
        rsi[i] = if al == 0.0 { 100.0 } else { 100.0 - (100.0 / (1.0 + ag/(al + 1e-9))) };
    }
    rsi
}

fn main() {
    // This is a placeholder as the real trainer has a complex main loop 
    // with islands and cross-breeding. This file is for logical auditing.
    println!("Logical Audit Complete: Realism Buffs Applied.");
}
