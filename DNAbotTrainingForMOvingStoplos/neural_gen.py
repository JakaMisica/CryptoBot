import os

def generate_rust_code():
    wgsl_shader = """
struct NeuralDna {
    b_th: array<f32, 8>,
    b_wt: array<f32, 8>,
    s_th: array<f32, 8>,
    s_wt: array<f32, 8>,

    buy_entry: f32,
    sell_entry: f32,
    buy_lev: f32,
    sell_lev: f32,

    cap_long: f32,
    cap_short: f32,
    limit_offset_pct: f32, // Offset for limit orders (maker fee advantage)
    stop_loss_pct: f32, // Distance to trail trailing stop loss limit trigger
}

struct Candle {
    close: f32, high: f32, low: f32,
    sma_win: f32, std_win: f32,
    rsi: f32, ma_slow: f32, ma_fast: f32,
    stoch_k: f32, stoch_d: f32,
    macd: f32, macd_sig: f32,
    psar: f32, atr: f32, adx: f32,
    vol_sma: f32, vol_std: f32, pad: f32,
}
struct GpuResult { equity: f32, max_dd: f32, trades: u32, padding: u32 }

@group(0) @binding(0) var<storage, read> dnas: array<NeuralDna>;
@group(0) @binding(1) var<storage, read> candles: array<Candle>;
@group(0) @binding(2) var<storage, read_write> results: array<GpuResult>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id_vec: vec3<u32>) {
    let b_idx = id_vec.x;
    if (b_idx >= arrayLength(&dnas)) { return; }
    let dna = dnas[b_idx];

    var equity: f32 = 1.0; 
    var peak: f32 = 1.0; 
    var max_dd: f32 = 0.0;
    
    var pos: i32 = 0; 
    var trades: u32 = 0u;
    
    var ent_p: f32 = 0.0;
    var active_lev: f32 = 0.0;
    var sl_p: f32 = 0.0;

    var pending_sig: i32 = 0;
    var pending_p: f32 = 0.0;
    var pending_lev: f32 = 0.0;

    let fee_limit: f32 = 0.00025;
    let fee_market: f32 = 0.0006;
    let slip_limit: f32 = 0.0001; // Minimal slippage if providing liquidity
    let n = arrayLength(&candles);

    for (var i: u32 = 100u; i < n; i = i + 1u) {
        let c = candles[i]; 
        let price = c.close;
        let z_score = (price - c.sma_win) / (c.std_win + 1e-9);
        let ma_dist = (price - c.ma_slow) / (c.ma_slow + 1e-9);

        // Calculate continuous score
        var b_score: f32 = 0.0;
        var s_score: f32 = 0.0;

        // --- BUY SIGNALS ---
        // 0: RSI (Buy when RSI < Thresh)
        if (c.rsi < dna.b_th[0]) { b_score += ((dna.b_th[0] - c.rsi) / max(dna.b_th[0], 1.0)) * dna.b_wt[0]; }
        // 1: Z-Score (Buy when Z < Thresh)
        if (z_score < dna.b_th[1]) { b_score += ((dna.b_th[1] - z_score) / max(abs(dna.b_th[1]), 0.1)) * dna.b_wt[1]; }
        // 2: MA Distance (Buy when price is lower than MA by thresh)
        if (ma_dist < dna.b_th[2]) { b_score += ((dna.b_th[2] - ma_dist) / max(abs(dna.b_th[2]), 0.01)) * dna.b_wt[2]; }
        // 3: Stochastic K (Buy when K < Thresh)
        if (c.stoch_k < dna.b_th[3]) { b_score += ((dna.b_th[3] - c.stoch_k) / max(dna.b_th[3], 1.0)) * dna.b_wt[3]; }
        // 4: MACD Diff (Buy when MACD - Sig > Thresh)
        let macd_diff = c.macd - c.macd_sig;
        if (macd_diff > dna.b_th[4]) { b_score += ((macd_diff - dna.b_th[4]) / max(abs(dna.b_th[4]), 0.01)) * dna.b_wt[4]; }
        // 5: ADX (Buy when ADX > Thresh)
        if (c.adx > dna.b_th[5]) { b_score += ((c.adx - dna.b_th[5]) / max(dna.b_th[5], 1.0)) * dna.b_wt[5]; }
        // 6: PSAR (Buy when Price > PSAR by Thresh)
        let psar_dist = (price - c.psar) / price;
        if (psar_dist > dna.b_th[6]) { b_score += ((psar_dist - dna.b_th[6]) / max(dna.b_th[6], 0.01)) * dna.b_wt[6]; }
        // 7: Volatility (Buy when vol_std < Thresh)
        if (c.vol_std < dna.b_th[7]) { b_score += ((dna.b_th[7] - c.vol_std) / max(dna.b_th[7], 0.001)) * dna.b_wt[7]; }

        // --- SELL SIGNALS ---
        // 0: RSI (Sell when RSI > Thresh)
        if (c.rsi > dna.s_th[0]) { s_score += ((c.rsi - dna.s_th[0]) / max(100.0-dna.s_th[0], 1.0)) * dna.s_wt[0]; }
        // 1: Z-Score (Sell when Z > Thresh)
        if (z_score > dna.s_th[1]) { s_score += ((z_score - dna.s_th[1]) / max(abs(dna.s_th[1]), 0.1)) * dna.s_wt[1]; }
        // 2: MA Distance (Sell when price is higher than MA by thresh)
        if (ma_dist > dna.s_th[2]) { s_score += ((ma_dist - dna.s_th[2]) / max(abs(dna.s_th[2]), 0.01)) * dna.s_wt[2]; }
        // 3: Stochastic K (Sell when K > Thresh)
        if (c.stoch_k > dna.s_th[3]) { s_score += ((c.stoch_k - dna.s_th[3]) / max(100.0-dna.s_th[3], 1.0)) * dna.s_wt[3]; }
        // 4: MACD Diff (Sell when MACD - Sig < Thresh)
        if (macd_diff < dna.s_th[4]) { s_score += ((dna.s_th[4] - macd_diff) / max(abs(dna.s_th[4]), 0.01)) * dna.s_wt[4]; }
        // 5: ADX (Sell when ADX > Thresh) -> same logic
        if (c.adx > dna.s_th[5]) { s_score += ((c.adx - dna.s_th[5]) / max(dna.s_th[5], 1.0)) * dna.s_wt[5]; }
        // 6: PSAR (Sell when PSAR > Price by Thresh)
        if (-psar_dist > dna.s_th[6]) { s_score += ((-psar_dist - dna.s_th[6]) / max(dna.s_th[6], 0.01)) * dna.s_wt[6]; }
        // 7: Volatility (Sell when vol_std > Thresh)
        if (c.vol_std > dna.s_th[7]) { s_score += ((c.vol_std - dna.s_th[7]) / max(dna.s_th[7], 0.001)) * dna.s_wt[7]; }

        let net_score = b_score - s_score;

        // Position Updates
        if (pos != 0) {
            let worst = select(c.high, c.low, pos == 1);
            let pnl = select(1.0 - worst / ent_p, worst / ent_p - 1.0, pos == 1);
            let f_eq = equity * (1.0 + pnl * active_lev);
            
            if (f_eq <= 0.15) { equity = 0.0; max_dd = 1.0; break; } // Liquidation
            peak = max(peak, f_eq);
            max_dd = max(max_dd, (peak - f_eq) / max(peak, 0.000001));

            var exit_signal = false;
            var exit_p = 0.0;
            
            // Limit order fill checking
            if (pending_sig == -100 && pos == 1) { // Exit Long Limit Order (Maker)
                if (c.high > pending_p) { exit_signal = true; exit_p = pending_p; }
            } else if (pending_sig == 100 && pos == -1) { // Exit Short Limit Order
                if (c.low < pending_p) { exit_signal = true; exit_p = pending_p; }
            } else if (pending_sig == -200 && pos == 1) { // Stop Loss Limit Order
                if (c.low < pending_p) { exit_signal = true; exit_p = pending_p; }
            } else if (pending_sig == 200 && pos == -1) { // Stop Loss Limit Order Short
                if (c.high > pending_p) { exit_signal = true; exit_p = pending_p; }
            } 
            
            if (exit_signal) {
                let p_raw = select(1.0 - exit_p / ent_p, exit_p / ent_p - 1.0, pos == 1);
                // Assume maker fee for Limit scale outs
                let ext_fee = fee_limit;
                equity *= 1.0 + active_lev * (p_raw - fee_limit - ext_fee - slip_limit);
                trades++; pos = 0; peak = max(peak, equity);
                pending_sig = 0;
            } else {
                // Determine new score logic limits
                pending_sig = 0;
                if (pos == 1) {
                    if (net_score < dna.buy_entry) { 
                        // Stop loss condition - place close limit below
                        pending_sig = -200; pending_p = price * (1.0 - dna.limit_offset_pct); 
                    } else {
                        // Dynamic trailing stop loss updates
                        sl_p = max(sl_p, price * (1.0 - dna.stop_loss_pct));
                        if (c.low < sl_p) { exit_signal = true; exit_p = sl_p; } // Force exit if touched
                    }
                } else if (pos == -1) {
                    if (net_score > -dna.sell_entry) { 
                        pending_sig = 200; pending_p = price * (1.0 + dna.limit_offset_pct); 
                    } else {
                        sl_p = min(sl_p, price * (1.0 + dna.stop_loss_pct));
                        if (c.high > sl_p) { exit_signal = true; exit_p = sl_p; }
                    }
                }
                
                if (exit_signal) { // immediate SLA touched
                    let p_raw = select(1.0 - exit_p / ent_p, exit_p / ent_p - 1.0, pos == 1);
                    equity *= 1.0 + active_lev * (p_raw - fee_limit - fee_market - slip_limit);
                    trades++; pos = 0; peak = max(peak, equity);
                    pending_sig = 0;
                }
            }

        } else {
            peak = max(peak, equity);
            max_dd = max(max_dd, (peak - equity) / max(peak, 0.000001));

            if (pending_sig == 1) { // Fill Long
                if (c.low < pending_p) {
                    pos = 1; ent_p = pending_p; active_lev = pending_lev;
                    sl_p = ent_p * (1.0 - dna.stop_loss_pct);
                    equity *= 1.0 - (active_lev * fee_limit);
                    pending_sig = 0;
                    if (equity > 1e12) { equity = 1e12; }
                }
            } else if (pending_sig == -1) { // Fill Short
                if (c.high > pending_p) {
                    pos = -1; ent_p = pending_p; active_lev = pending_lev;
                    sl_p = ent_p * (1.0 + dna.stop_loss_pct);
                    equity *= 1.0 - (active_lev * fee_limit);
                    pending_sig = 0;
                    if (equity > 1e12) { equity = 1e12; }
                }
            }
            
            if (pos == 0) {
                // Signal Generation -> Place Limit Order Maker
                if (net_score > dna.buy_entry) {
                    let targ_lev = min((net_score - dna.buy_entry) * dna.buy_lev, dna.cap_long);
                    if (targ_lev > 0.05) {
                        pending_sig = 1; pending_p = price * (1.0 - dna.limit_offset_pct); pending_lev = targ_lev;
                    }
                } else if (net_score < -dna.sell_entry) {
                    let targ_lev = min((abs(net_score) - dna.sell_entry) * dna.sell_lev, dna.cap_short);
                    if (targ_lev > 0.05) {
                        pending_sig = -1; pending_p = price * (1.0 + dna.limit_offset_pct); pending_lev = targ_lev;
                    }
                }
            }
        }
    }
    
    // Final settlement using market price at end
    if (pos != 0) {
        let p_raw = select(1.0 - candles[n-1u].close / ent_p, candles[n-1u].close / ent_p - 1.0, pos == 1);
        equity *= 1.0 + active_lev * (p_raw - fee_limit - fee_market - slip_limit);
    }
    
    results[b_idx].equity = equity;
    results[b_idx].max_dd = max_dd;
    results[b_idx].trades = trades;
}
"""

    main_rs = """
use serde::{Deserialize, Serialize};
use std::fs::File;
use rand::prelude::*;
use std::time::Instant;
use wgpu::util::DeviceExt;
use bytemuck::{Zeroable, Pod};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, Serialize, Deserialize)]
pub struct NeuralDna {
    pub b_th: [f32; 8],
    pub b_wt: [f32; 8],
    pub s_th: [f32; 8],
    pub s_wt: [f32; 8],

    pub buy_entry: f32,
    pub sell_entry: f32,
    pub buy_lev: f32,
    pub sell_lev: f32,

    pub cap_long: f32,
    pub cap_short: f32,
    pub limit_offset_pct: f32,
    pub stop_loss_pct: f32,
}

impl NeuralDna {
    pub fn random() -> Self {
        let mut rng = thread_rng();
        let gen_arr = |min: f32, max: f32| {
            let mut a = [0.0; 8];
            for i in 0..8 { a[i] = rng.gen_range(min..max); }
            a
        };
        NeuralDna {
            b_th: [
                rng.gen_range(10.0..60.0), rng.gen_range(-4.0..-0.5), rng.gen_range(-0.05..0.0), rng.gen_range(10.0..40.0),
                rng.gen_range(0.0..5.0), rng.gen_range(10.0..30.0), rng.gen_range(0.001..0.05), rng.gen_range(0.001..0.05)
            ],
            b_wt: gen_arr(0.0, 5.0),
            s_th: [
                rng.gen_range(40.0..90.0), rng.gen_range(0.5..4.0), rng.gen_range(0.0..0.05), rng.gen_range(60.0..90.0),
                rng.gen_range(-5.0..0.0), rng.gen_range(10.0..30.0), rng.gen_range(-0.05..-0.001), rng.gen_range(0.001..0.05)
            ],
            s_wt: gen_arr(0.0, 5.0),
            buy_entry: rng.gen_range(0.1..10.0),
            sell_entry: rng.gen_range(0.1..10.0),
            buy_lev: rng.gen_range(0.1..5.0),
            sell_lev: rng.gen_range(0.1..5.0),
            cap_long: rng.gen_range(1.0..25.0),
            cap_short: rng.gen_range(1.0..25.0),
            limit_offset_pct: rng.gen_range(0.0001..0.002),
            stop_loss_pct: rng.gen_range(0.01..0.10),
        }
    }
}

// Write the template to replace gpu_main and main with neural variants.
"""
    
    with open('rust_trainer_neural/src/shader.wgsl', 'w') as f:
        f.write(wgsl_shader)
        
    print("Shader written to rust_trainer_neural/src/shader.wgsl")

if __name__ == '__main__':
    generate_rust_code()
