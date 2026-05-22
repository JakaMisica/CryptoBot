use serde::{Deserialize, Serialize};
use serde_json;
use std::fs::File;
use std::io::BufReader;
use rand::prelude::*;
use std::time::{Instant, Duration};
use std::thread;
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;
use pollster;
use bytemuck::{Zeroable, Pod};

// --- HOST-SIDE TYPES ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dna {
    pub z_score_entry: f32,
    pub lookback_window: f32,
    pub stop_loss_pct: f32,
    pub take_profit_pct: f32,
    pub max_hold_time: f32,
    pub leverage: f32,
    pub rsi_period: f32,
    pub rsi_threshold: f32,
    pub trend_ma_period: f32,
    pub order_type: String,
    pub volatility_threshold: f32,
    pub volatility_lookback: f32,
    pub sl_move_multiplier: f32,
    pub tp_move_multiplier: f32,
    pub sl_dip_buffer_pct: f32,
    pub sl_time_move_pct: f32,
    pub z_score_exit: f32,
    pub tp_enabled: i32,
    pub use_ma_filter: i32,
    pub dynamic_leverage: i32,
    pub confidence_multiplier: f32,
    pub max_leverage_cap: f32,
    pub z_exit_aggression: f32,
    pub ma_fast_period: f32,
    pub morph_sl_pct: f32,
    pub morph_tp_pct: f32,
    pub tp_confidence_multiplier: f32,
    pub leverage_compound_rate: f32,
    pub pyramid_trigger_pct: f32,
    pub pyramid_add_pct: f32,
    pub z_score_entry_small: f32,
    pub leverage_small: f32,
    // --- v8.2 STOCHASTIC ---
    pub stoch_period: f32,
    pub stoch_threshold: f32,
    // --- v8.6 ELITE SCALPER ---
    pub adx_period: f32,
    pub adx_threshold: f32,
    pub sl_atr_multiplier: f32,
    // --- v8.7 MODULAR TOGGLES (1 = ON, 0 = OFF) ---
    pub en_zscore: i32,
    pub en_rsi: i32,
    pub en_stoch: i32,
    pub en_adx: i32,
    // --- v8.8 MODULAR EXITS & PRO EXITS ---
    pub ex_sl_en: i32,
    pub ex_tp_en: i32,
    pub ex_zscore_en: i32,
    pub ex_time_en: i32,
    pub ex_morph_en: i32,
    pub ex_chand_en: i32,
    pub ex_rsi_en: i32,
    pub chand_mult: f32,
    pub rsi_exhaust_threshold: f32,
    pub en_vol: i32,
    pub en_ma: i32,
    // --- v9.1 PRO ARSENAL ---
    pub en_macd: i32,
    pub macd_fast: f32,
    pub macd_slow: f32,
    pub macd_signal: f32,
    pub en_bb: i32,
    pub bb_std: f32,
    pub ex_psar: i32,
    pub ps_accel: f32,
    pub ex_atr_tp: i32,
    pub atr_tp_m: f32,
}

// --- GPU TYPES (must be #[repr(C)] for bytemuck) ---

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuDna {
    z_score_entry: f32, stop_loss_pct: f32, take_profit_pct: f32, max_hold_time: f32,
    leverage: f32, rsi_threshold: f32, volatility_threshold: f32,
    sl_move_multiplier: f32, tp_move_multiplier: f32, sl_dip_buffer_pct: f32,
    sl_time_move_pct: f32, z_score_exit: f32, confidence_multiplier: f32,
    max_leverage_cap: f32, z_exit_aggression: f32, morph_sl_pct: f32,
    morph_tp_pct: f32, tp_confidence_multiplier: f32,
    leverage_compound_rate: f32, pyramid_trigger_pct: f32, pyramid_add_pct: f32,
    z_score_entry_small: f32, leverage_small: f32,
    p1: f32, p2: f32, p3: f32, p4: f32, 
    stoch_threshold: f32, adx_threshold: f32, sl_atr_multiplier: f32,
    tp_en: f32, dyn_lev: f32, use_ma: f32, is_lim: f32,
    en_z: f32, en_r: f32, en_s: f32, en_a: f32,
    ex_sl: f32, ex_tp: f32, ex_zs: f32, ex_t: f32,
    ex_m: f32, ex_c: f32, ex_re: f32,
    c_m: f32, r_e: f32, en_v: f32, en_ma: f32,
    en_md: f32, md_f: f32, md_s: f32, md_si: f32,
    en_bb: f32, bb_s: f32, ex_ps: f32, ps_a: f32,
    ex_at: f32, at_m: f32, pad1: f32, pad2: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuCandle {
    close: f32, high: f32, low: f32,
    sma_win: f32, std_win: f32, rsi: f32,
    ma_slow: f32, ma_fast: f32, vol_std: f32,
    stoch_k: f32, stoch_d: f32,
    atr: f32, adx: f32,
    macd: f32, macd_sig: f32, psar: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuResult { equity: f32, max_dd: f32, trades: u32, padding: u32 }

// --- SHADER: GPU runs ONLY the trading simulation ---
const SHADER: &str = r#"
struct Dna {
    z_score_entry: f32, stop_loss_pct: f32, take_profit_pct: f32, max_hold_time: f32,
    leverage: f32, rsi_threshold: f32, volatility_threshold: f32,
    sl_move_multiplier: f32, tp_move_multiplier: f32, sl_dip_buffer_pct: f32,
    sl_time_move_pct: f32, z_score_exit: f32, confidence_multiplier: f32,
    max_leverage_cap: f32, z_exit_aggression: f32, morph_sl_pct: f32,
    morph_tp_pct: f32, tp_confidence_multiplier: f32,
    leverage_compound_rate: f32, pyramid_trigger_pct: f32, pyramid_add_pct: f32,
    z_score_entry_small: f32, leverage_small: f32,
    p1: f32, p2: f32, p3: f32, p4: f32, 
    st_t: f32, ad_t: f32, sl_a: f32,
    tp_e: f32, dy_l: f32, us_m: f32, is_l: f32,
    en_z: f32, en_r: f32, en_s: f32, en_a: f32,
    ex_sl: f32, ex_tp: f32, ex_zs: f32, ex_t: f32,
    ex_m: f32, ex_c: f32, ex_re: f32,
    c_m: f32, r_e: f32, en_v: f32, en_ma: f32,
    en_md: f32, md_f: f32, md_s: f32, md_si: f32,
    en_bb: f32, bb_s: f32, ex_ps: f32, ps_a: f32,
    ex_at: f32, at_m: f32, pad1: f32, pad2: f32,
}
struct Candle {
    close: f32, high: f32, low: f32,
    sma_win: f32, std_win: f32, rsi: f32,
    ma_slow: f32, ma_fast: f32, vol_std: f32,
    stoch_k: f32, stoch_d: f32,
    atr: f32, adx: f32,
    macd: f32, macd_sig: f32, psar: f32,
}
struct GpuResult { equity: f32, max_dd: f32, trades: u32, padding: u32 }

@group(0) @binding(0) var<storage, read> dnas: array<Dna>;
@group(0) @binding(1) var<storage, read> candles: array<Candle>;
@group(0) @binding(2) var<storage, read_write> results: array<GpuResult>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id_vec: vec3<u32>) {
    let b_idx = id_vec.x;
    if (b_idx >= arrayLength(&dnas)) { return; }
    let dna = dnas[b_idx];

    var equity: f32 = 1.0; var peak: f32 = 1.0; var max_dd: f32 = 0.0;
    var pos: i32 = 0; var ent_p: f32 = 0.0; var ent_idx: u32 = 0;
    var sl_p: f32 = 0.0; var tp_p: f32 = 0.0; var trades: u32 = 0;
    var pending_sig: i32 = 0; var pending_p: f32 = 0.0; var trigger_z: f32 = 0.0;
    var pending_is_small: bool = false; var active_lev: f32 = 1.0;
    var is_morphed: bool = false; var pyramided: bool = false;

    let fee_rate: f32 = select(0.0006, 0.00025, dna.is_l >= 0.5);
    let slippage: f32 = select(0.0015, 0.0005, dna.is_l >= 0.5); // Higher slip for synthetic pairs
    let buf: f32 = max(0.00001, dna.sl_dip_buffer_pct);
    let n = arrayLength(&candles);
    for (var i: u32 = 2000u; i < n; i = i + 1u) {
        let c = candles[i]; let price = c.close;
        let prev = candles[i - 1u].close;

        if (pos != 0) {
            if (dna.ex_m >= 0.5 && !is_morphed) {
                let t_ok = select(price < c.ma_fast && c.ma_fast < c.ma_slow, price > c.ma_fast && c.ma_fast > c.ma_slow, pos == 1);
                if (t_ok) {
                    is_morphed = true;
                    sl_p = select(ent_p * (1.0 + dna.morph_sl_pct), ent_p * (1.0 - dna.morph_sl_pct), pos == 1);
                    tp_p = select(ent_p * (1.0 - dna.morph_tp_pct), ent_p * (1.0 + dna.morph_tp_pct), pos == 1);
                }
            }
            let worst = select(c.high, c.low, pos == 1);
            let pnl = select(1.0 - worst / ent_p, worst / ent_p - 1.0, pos == 1);
            let r_pnl = pnl * active_lev;
            let f_eq = equity * (1.0 + r_pnl);
            
            // LIQUIDATION: If we hit 85% loss relative to entry, we are toast.
            if (f_eq <= 0.15) { equity = 0.0; max_dd = 1.0; break; }
            peak = max(peak, f_eq);
            max_dd = max(max_dd, (peak - f_eq) / max(peak, 0.000001));

            var exited: bool = false; var exit_v: f32 = price;
            let can_exit = (i > ent_idx); // Mandatory 1-candle hold to prevent same-minute cheating
            
            // 1. Fixed Stop Loss / Take Profit (Toggled)
            if (can_exit && dna.ex_sl >= 0.5) {
                if (pos == 1 && c.low < sl_p) { exited = true; exit_v = sl_p; }
                else if (pos == -1 && c.high > sl_p) { exited = true; exit_v = sl_p; }
            }
            if (!exited && can_exit && dna.ex_tp >= 0.5 && dna.tp_e >= 0.5) {
                if (pos == 1 && c.high > tp_p) { exited = true; exit_v = tp_p; }
                else if (pos == -1 && c.low < tp_p) { exited = true; exit_v = tp_p; }
            }
            
            // 2. Max Hold Time (Toggled)
            if (!exited && can_exit && dna.ex_t >= 0.5) {
                if (i - ent_idx >= u32(dna.max_hold_time)) { exited = true; exit_v = price; }
            }
            
            // 3. Z-Exit (Toggled)
            if (!is_morphed && !exited && can_exit && dna.ex_zs >= 0.5 && dna.z_score_exit > 0.0) {
                let z = (price - c.sma_win) / (c.std_win + 1e-9);
                if ((pos == 1 && z >= dna.z_score_exit) || (pos == -1 && z <= -dna.z_score_exit)) { exited = true; exit_v = price; }
            }
            
            // 4. RSI Exhaustion (New Pro Exit)
            if (!exited && can_exit && dna.ex_re >= 0.5) {
                if (pos == 1 && c.close > ent_p && c.rsi > dna.r_e) { exited = true; exit_v = price; }
                else if (pos == -1 && c.close < ent_p && c.rsi < (100.0 - dna.r_e)) { exited = true; exit_v = price; }
            }
            
            // 5. Chandelier ATR (New Pro Exit / Trailing)
            if (!exited && can_exit && dna.ex_c >= 0.5) {
                let c_sl = select(c.high - c.atr * dna.c_m, c.low + c.atr * dna.c_m, pos == 1);
                if ((pos == 1 && c.low < c_sl) || (pos == -1 && c.high > c_sl)) { exited = true; exit_v = price; }
            }
            
            // 6. PSAR Trailing Stop (New Pro Exit)
            if (!exited && can_exit && dna.ex_ps >= 0.5) {
                if ((pos == 1 && c.low < c.psar) || (pos == -1 && c.high > c.psar)) { exited = true; exit_v = c.psar; }
            }
            
            // 7. ATR Profit Multiplier (New Pro Exit)
            if (!exited && can_exit && dna.ex_at >= 0.5) {
                let p_atr = select(ent_p + c.atr * dna.at_m, ent_p - c.atr * dna.at_m, pos == 1);
                if ((pos == 1 && c.high > p_atr) || (pos == -1 && c.low < p_atr)) { exited = true; exit_v = p_atr; }
            }

            if (exited) {
                exit_v = clamp(exit_v, c.low, c.high); // SAFETY CLAMP: No cheating with imaginary prices
                let p_raw = select(1.0 - exit_v / ent_p, exit_v / ent_p - 1.0, pos == 1);
                equity *= 1.0 + active_lev * (p_raw - fee_rate * 2.2 - slippage);
                trades++; pos = 0; is_morphed = false; pyramided = false; peak = max(peak, equity);
            } else {
                if (!pyramided && dna.pyramid_add_pct > 0.001) {
                    let unr_p = select(1.0 - c.close / ent_p, c.close / ent_p - 1.0, pos == 1);
                    if (unr_p >= dna.pyramid_trigger_pct) {
                        pyramided = true;
                        ent_p = (ent_p + c.close * dna.pyramid_add_pct) / (1.0 + dna.pyramid_add_pct);
                        active_lev = min(active_lev * (1.0 + dna.pyramid_add_pct), dna.max_leverage_cap);
                        equity *= 1.0 - (active_lev * dna.pyramid_add_pct / (1.0 + dna.pyramid_add_pct) * fee_rate);
                    }
                }
                let dp = price - prev;
                let z = (price - c.sma_win) / (c.std_win + 1e-9);
                let s_exit = dna.z_exit_aggression > 0.1 && abs(z) < (1.0 / (dna.z_exit_aggression + 1e-9));
                if (pos == 1) {
                    var slt = dp * dna.sl_move_multiplier + price * dna.sl_time_move_pct;
                    if (s_exit) { slt = max(slt, price * (1.0 - buf) - sl_p); }
                    sl_p = max(sl_p, min(sl_p + slt, price * (1.0 - buf)));
                    let upward_m = max(price - ent_p, 0.0);
                    sl_p = max(sl_p, ent_p * (1.0 - dna.stop_loss_pct) + upward_m * dna.sl_move_multiplier + (upward_m / price) * dna.sl_a * c.atr);
                    if (dp > 0.0) { tp_p += dp * dna.tp_move_multiplier; }
                } else {
                    var slt = dp * dna.sl_move_multiplier - price * dna.sl_time_move_pct;
                    if (s_exit) { slt = min(slt, price * (1.0 + buf) - sl_p); }
                    sl_p = min(sl_p, max(sl_p + slt, price * (1.0 + buf)));
                    let downward_m = max(ent_p - price, 0.0);
                    sl_p = min(sl_p, ent_p * (1.0 + dna.stop_loss_pct) - downward_m * dna.sl_move_multiplier - (downward_m / price) * dna.sl_a * c.atr);
                    if (dp < 0.0) { tp_p += dp * dna.tp_move_multiplier; }
                }
            }
        } else {
            peak = max(peak, equity);
            max_dd = max(max_dd, (peak - equity) / max(peak, 0.000001));
            
            if (pending_sig != 0) {
                let fill = select(select(c.high > pending_p, c.low < pending_p, pending_sig == 1), true, dna.is_l < 0.5);
                if (fill) {
                pos = pending_sig; ent_p = select(price, pending_p, dna.is_l >= 0.5); ent_idx = i;
                sl_p = select(ent_p * (1.0 + dna.stop_loss_pct), ent_p * (1.0 - dna.stop_loss_pct), pos == 1);
                let conf = min(abs(trigger_z) / max(0.1, dna.z_score_entry), 5.0);
                let s_tp = dna.take_profit_pct * (1.0 + conf * dna.tp_confidence_multiplier);
                tp_p = select(ent_p * (1.0 - s_tp), ent_p * (1.0 + s_tp), pos == 1);
                var lev = dna.leverage * pow(clamp(equity, 0.01, 1e12), clamp(dna.leverage_compound_rate, 0.0, 2.0));
                if (pending_is_small) { lev = dna.leverage_small; }
                else if (dna.dy_l >= 0.5) { lev *= min(abs(trigger_z) / max(0.1, dna.z_score_entry), dna.confidence_multiplier); }
                active_lev = min(lev, dna.max_leverage_cap);
                equity *= 1.0 - (active_lev * fee_rate);
                if (equity > 1e12) { equity = 1e12; } // CAP
                is_morphed = false; pyramided = false; pending_is_small = false;
            }
            pending_sig = 0;
        }
            let z = (price - c.sma_win) / (c.std_win + 1e-9);
            let ma_ok = (dna.en_ma < 0.5) || (dna.us_m < 0.5) || select(price < c.ma_slow, price > c.ma_slow, z < 0.0);
            let vol_ok = (dna.en_v < 0.5) || (c.vol_std > 1e-10 && c.vol_std <= dna.volatility_threshold);
            
            if (ma_ok && vol_ok) {
                let z_abs = abs(z);
                let adx_pass = (dna.en_a < 0.5) || (c.adx > dna.ad_t);
                if (pending_sig == 0 && adx_pass) {
                    let rsi_buy = (dna.en_r < 0.5) || (c.rsi < dna.rsi_threshold);
                    let stoch_buy = (dna.en_s < 0.5) || (c.stoch_k < dna.st_t);
                    let z_big_pass = (dna.en_z < 0.5) || (z <= -dna.z_score_entry);
                    let z_small_pass = (dna.en_z < 0.5) || (z <= -dna.z_score_entry_small);
                    
                    // New Pro Entries
                    let macd_buy = (dna.en_md < 0.5) || (c.macd > c.macd_sig);
                    let bb_buy = (dna.en_bb < 0.5) || (price < (c.sma_win - c.std_win * dna.bb_s));

                    if (z_big_pass && rsi_buy && stoch_buy && macd_buy && bb_buy) {
                        pending_sig = 1; pending_p = price * 0.9998; trigger_z = z; pending_is_small = false;
                    } else if (z_small_pass && z_abs < dna.z_score_entry && dna.leverage_small > 0.1 && rsi_buy && stoch_buy && macd_buy && bb_buy) {
                        pending_sig = 1; pending_p = price * 0.9998; trigger_z = z; pending_is_small = true;
                    }
                    
                    let rsi_sell = (dna.en_r < 0.5) || (c.rsi > (100.0 - dna.rsi_threshold));
                    let stoch_sell = (dna.en_s < 0.5) || (c.stoch_k > (100.0 - dna.st_t));
                    let z_big_sell_pass = (dna.en_z < 0.5) || (z >= dna.z_score_entry);
                    
                    let macd_sell = (dna.en_md < 0.5) || (c.macd < c.macd_sig);
                    let bb_sell = (dna.en_bb < 0.5) || (price > (c.sma_win + c.std_win * dna.bb_s));

                    if (z_big_sell_pass && rsi_sell && stoch_sell && macd_sell && bb_sell) {
                        pending_sig = -1; pending_p = price * 1.0002; trigger_z = z; pending_is_small = false;
                    }
                }
            }
        }
    }
    results[b_idx].equity = equity;
    results[b_idx].max_dd = max_dd;
    results[b_idx].trades = trades;
}
"#;

// --- CPU HELPERS ---

fn calc_sma(data: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    if data.len() < n { return out; }
    let mut s: f32 = data[..n].iter().sum(); out[n-1] = s / n as f32;
    for i in n..data.len() { s += data[i] - data[i-n]; out[i] = s / n as f32; }
    out
}

fn calc_std(data: &[f32], sma: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    if data.len() < n { return out; }
    for i in (n-1)..data.len() {
        let mut v = 0.0f32;
        for j in (i+1-n)..=i { let d = data[j] - sma[i]; v += d*d; }
        out[i] = (v / (n-1) as f32).sqrt();
    }
    out
}

fn calc_rsi(data: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![50.0f32; data.len()];
    for i in n..data.len() {
        let mut up = 0.0f32; let mut dn = 0.0f32;
        for j in (i-n)..i { let d = data[j+1]-data[j]; if d>0.0 {up+=d} else {dn-=d} }
        out[i] = if dn<1e-9 {100.0} else {100.0 - 100.0/(1.0 + (up/n as f32)/((dn/n as f32)+1e-9))};
    }
    out
}

fn calc_stoch(high: &[f32], low: &[f32], close: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut k = vec![50.0f32; close.len()];
    let mut d = vec![50.0f32; close.len()];
    if close.len() < n + 5 { return (k, d); }
    for i in n..close.len() {
        let hi = high[i-n+1..=i].iter().fold(f32::MIN, |a, &b| a.max(b));
        let lo = low[i-n+1..=i].iter().fold(f32::MAX, |a, &b| a.min(b));
        k[i] = ((close[i] - lo) / (hi - lo + 1e-9)) * 100.0;
    }
    d = calc_sma(&k, 3);
    (k, d)
}

// --- GPU STATE ---

struct GpuState {
    device: wgpu::Device, queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline, bgl: wgpu::BindGroupLayout,
    candle_buf: wgpu::Buffer,
}

impl GpuState {
    async fn new(candles: &[GpuCandle]) -> Self {
        let inst = wgpu::Instance::default();
        let adapter = inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }).await.expect("No GPU!");
        println!("🎮 GPU: {}", adapter.get_info().name);
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor { 
            label: None, 
            required_features: wgpu::Features::empty(), 
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: 512 * 1024 * 1024, // 512MB
                max_buffer_size: 512 * 1024 * 1024,
                ..wgpu::Limits::default()
            } 
        }, None).await.expect("Device failed!");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgroup_entry(2, false),
        ]});
        let pll = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pll), module: &shader, entry_point: "main" });
        let candle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(candles), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST });
        Self { device, queue, pipeline, bgl, candle_buf }
    }

    async fn evaluate(&self, dnas: &[GpuDna]) -> Vec<GpuResult> {
        let dna_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(dnas), usage: wgpu::BufferUsages::STORAGE });
        let res_sz = (dnas.len() * std::mem::size_of::<GpuResult>()) as u64;
        let res_buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: res_sz, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: res_sz, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dna_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: self.candle_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: res_buf.as_entire_binding() },
        ]});
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        { let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None }); cp.set_pipeline(&self.pipeline); cp.set_bind_group(0, &bg, &[]); cp.dispatch_workgroups(((dnas.len()+63)/64) as u32, 1, 1); }
        enc.copy_buffer_to_buffer(&res_buf, 0, &read_buf, 0, res_sz);
        self.queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let r = bytemuck::cast_slice(&data).to_vec();
        drop(data); read_buf.unmap(); r
    }

    fn update_candles(&self, candles: &[GpuCandle]) {
        self.queue.write_buffer(&self.candle_buf, 0, bytemuck::cast_slice(candles));
    }
}

fn wgroup_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

// --- EVOLVE ---

fn mutate(d: &Dna, mode: &str) -> Dna {
    let mut rng = thread_rng(); let mut d = d.clone();
    let (mr, mrange) = match mode { 
        "surgical"=>(1.00, 0.005), 
        "one_gene"=>(1.00, 0.01), 
        "wild"=>(0.55, 5.0), 
        _=>(0.28, 0.12) 
    };
    
    if mode == "surgical" || mode == "one_gene" {
        let genes = vec![
            "z", "w", "sl", "tp", "ht", "lev", "rsi", "trend", "maf", "lc", "zs", "ls", "sp", "st", "adx_t", "sl_atr",
            "en_z", "en_r", "en_s", "en_a", "ex_sl", "ex_tp", "ex_z", "ex_t", "ex_m", "ex_c", "ex_r", "c_m", "r_e",
            "en_v", "en_m", "en_md", "en_bb", "ex_ps", "ex_at"
        ];
        let target = genes[rng.gen_range(0..genes.len())];
        let mut mt_one = |v: f32, lo: f32, hi: f32| -> f32 {
            let j = (hi - lo) * 0.01 * (rng.gen::<f32>() - 0.5); 
            ((v + j) * rng.gen_range((1.0 - mrange)..(1.0 + mrange))).clamp(lo, hi)
        };
        match target {
            "z" => d.z_score_entry = mt_one(d.z_score_entry, 1.2, 8.0),
            "w" => d.lookback_window = mt_one(d.lookback_window, 10.0, 2000.0),
            "sl" => d.stop_loss_pct = mt_one(d.stop_loss_pct, 0.005, 0.25),
            "tp" => d.take_profit_pct = mt_one(d.take_profit_pct, 0.001, 1.0),
            "ht" => d.max_hold_time = mt_one(d.max_hold_time, 20.0, 30000.0),
            "lev" => d.leverage = mt_one(d.leverage, 1.0, 100.0),
            "rsi" => d.rsi_threshold = mt_one(d.rsi_threshold, 5.0, 49.5),
            "trend" => d.trend_ma_period = mt_one(d.trend_ma_period, 100.0, 10000.0),
            "maf" => d.ma_fast_period = mt_one(d.ma_fast_period, 10.0, 1000.0),
            "lc" => d.leverage_compound_rate = mt_one(d.leverage_compound_rate, 0.0, 2.0),
            "zs" => d.z_score_entry_small = mt_one(d.z_score_entry_small, 1.0, 7.0),
            "ls" => d.leverage_small = mt_one(d.leverage_small, 0.0, 20.0),
            "sp" => d.stoch_period = mt_one(d.stoch_period, 5.0, 50.0),
            "st" => d.stoch_threshold = mt_one(d.stoch_threshold, 5.0, 40.0),
            "adx_t" => d.adx_threshold = mt_one(d.adx_threshold, 10.0, 50.0),
            "sl_atr" => d.sl_atr_multiplier = mt_one(d.sl_atr_multiplier, 0.1, 5.0),
            "en_z" => d.en_zscore = 1 - d.en_zscore,
            "en_r" => d.en_rsi = 1 - d.en_rsi,
            "en_s" => d.en_stoch = 1 - d.en_stoch,
            "en_a" => d.en_adx = 1 - d.en_adx,
            "ex_sl" => d.ex_sl_en = 1 - d.ex_sl_en,
            "ex_tp" => d.ex_tp_en = 1 - d.ex_tp_en,
            "ex_z" => d.ex_zscore_en = 1 - d.ex_zscore_en,
            "ex_t" => d.ex_time_en = 1 - d.ex_time_en,
            "ex_m" => d.ex_morph_en = 1 - d.ex_morph_en,
            "ex_c" => d.ex_chand_en = 1 - d.ex_chand_en,
            "ex_r" => d.ex_rsi_en = 1 - d.ex_rsi_en,
            "c_m" => d.chand_mult = mt_one(d.chand_mult, 1.0, 10.0),
            "r_e" => d.rsi_exhaust_threshold = mt_one(d.rsi_exhaust_threshold, 60.0, 95.0),
            "en_v" => d.en_vol = 1 - d.en_vol,
            "en_m" => d.en_ma = 1 - d.en_ma,
            "en_md" => d.en_macd = 1 - d.en_macd,
            "en_bb" => d.en_bb = 1 - d.en_bb,
            "ex_ps" => d.ex_psar = 1 - d.ex_psar,
            "ex_at" => d.ex_atr_tp = 1 - d.ex_atr_tp,
            _ => {}
        }
    } else {
        let mut mt = |v: f32, lo: f32, hi: f32| -> f32 {
            if rng.gen::<f32>() < mr {
                let j = (hi - lo) * 0.01 * (rng.gen::<f32>() - 0.5);
                ((v + j) * rng.gen_range((1.0 - mrange)..(1.0 + mrange))).clamp(lo, hi)
            } else { v }
        };
        d.z_score_entry = mt(d.z_score_entry, 1.2, 8.0);
        d.lookback_window = mt(d.lookback_window, 10.0, 2000.0);
        d.stop_loss_pct = mt(d.stop_loss_pct, 0.001, 0.25);
        d.take_profit_pct = mt(d.take_profit_pct, 0.001, 1.0);
        d.max_hold_time = mt(d.max_hold_time, 20.0, 30000.0);
        d.leverage = mt(d.leverage, 1.0, 100.0);
        d.rsi_period = mt(d.rsi_period, 5.0, 100.0);
        d.rsi_threshold = mt(d.rsi_threshold, 5.0, 49.5);
        d.volatility_threshold = mt(d.volatility_threshold, 0.0001, 0.5);
        d.trend_ma_period = mt(d.trend_ma_period, 100.0, 10000.0);
        d.sl_move_multiplier = mt(d.sl_move_multiplier, 0.0, 3.0);
        d.tp_move_multiplier = mt(d.tp_move_multiplier, 0.0, 3.0);
        d.sl_time_move_pct = mt(d.sl_time_move_pct,-0.01, 0.01);
        d.z_score_exit = mt(d.z_score_exit, 0.0, 5.0);
        d.sl_dip_buffer_pct = mt(d.sl_dip_buffer_pct, 0.0, 0.01);
        d.max_leverage_cap = mt(d.max_leverage_cap, 1.0, 25.0);
        d.confidence_multiplier = mt(d.confidence_multiplier, 0.1, 5.0);
        d.z_exit_aggression = mt(d.z_exit_aggression, 0.0, 5.0);
        d.ma_fast_period = mt(d.ma_fast_period, 10.0, 1000.0);
        d.morph_sl_pct = mt(d.morph_sl_pct, 0.001, 0.25);
        d.morph_tp_pct = mt(d.morph_tp_pct, 0.01, 1.0);
        d.tp_confidence_multiplier = mt(d.tp_confidence_multiplier, 0.0, 10.0);
        d.leverage_compound_rate = mt(d.leverage_compound_rate, 0.0, 2.0);
        d.pyramid_trigger_pct = mt(d.pyramid_trigger_pct, 0.001, 0.5);
        d.pyramid_add_pct = mt(d.pyramid_add_pct, 0.0, 2.0);
        d.z_score_entry_small = mt(d.z_score_entry_small, 1.0, 7.0);
        d.leverage_small = mt(d.leverage_small, 0.0, 20.0);
        d.stoch_period = mt(d.stoch_period, 5.0, 50.0);
        d.stoch_threshold = mt(d.stoch_threshold, 5.0, 40.0);
        d.adx_period = mt(d.adx_period, 5.0, 50.0);
        d.adx_threshold = mt(d.adx_threshold, 10.0, 50.0);
        d.sl_atr_multiplier = mt(d.sl_atr_multiplier, 0.1, 5.0);
        d.macd_fast = mt(d.macd_fast, 5.0, 50.0);
        d.macd_slow = mt(d.macd_slow, 20.0, 200.0);
        d.macd_signal = mt(d.macd_signal, 5.0, 50.0);
        d.bb_std = mt(d.bb_std, 1.0, 5.0);
        d.ps_accel = mt(d.ps_accel, 0.005, 0.2);
        d.atr_tp_m = mt(d.atr_tp_m, 1.0, 20.0);
        
        let mut rng_b = thread_rng();
        if rng_b.gen_bool(0.15) { d.dynamic_leverage = 1 - d.dynamic_leverage; }
        if rng_b.gen_bool(0.15) { d.tp_enabled = 1 - d.tp_enabled; }
        if rng_b.gen_bool(0.15) { d.use_ma_filter = 1 - d.use_ma_filter; }
    }
    d
}

fn crossover(a: &Dna, b: &Dna) -> Dna {
    let mut rng = thread_rng(); let mut d = a.clone();
    let genes = vec!["z", "w", "sl", "tp", "ht", "lev", "rsi", "trend", "maf", "lc", "zs", "ls", "sp", "st", "adx_t", "sl_atr"];
    for g in genes {
        if rng.gen_bool(0.5) {
            match g {
                "z" => d.z_score_entry = b.z_score_entry, "w" => d.lookback_window = b.lookback_window,
                "sl" => d.stop_loss_pct = b.stop_loss_pct, "tp" => d.take_profit_pct = b.take_profit_pct,
                "ht" => d.max_hold_time = b.max_hold_time, "lev" => d.leverage = b.leverage,
                "rsi" => d.rsi_threshold = b.rsi_threshold, "trend" => d.trend_ma_period = b.trend_ma_period,
                "maf" => d.ma_fast_period = b.ma_fast_period, "lc" => d.leverage_compound_rate = b.leverage_compound_rate,
                "zs" => d.z_score_entry_small = b.z_score_entry_small, "ls" => d.leverage_small = b.leverage_small,
                "sp" => d.stoch_period = b.stoch_period, "st" => d.stoch_threshold = b.stoch_threshold,
                "adx_t" => d.adx_threshold = b.adx_threshold, "sl_atr" => d.sl_atr_multiplier = b.sl_atr_multiplier,
                _ => {}
            }
        }
    }
    d
}

fn bake_candles(closes: &[f32], highs: &[f32], lows: &[f32], dna: &Dna) -> Vec<GpuCandle> {
    let win = dna.lookback_window as usize;
    let ma_p = dna.trend_ma_period as usize;
    let ma_f = dna.ma_fast_period as usize;
    let rsi_p = dna.rsi_period as usize;
    let vol_p = dna.volatility_lookback as usize;

    let sma_win = calc_sma(closes, win);
    let std_win = calc_std(closes, &sma_win, win);
    let rsi = calc_rsi(closes, rsi_p);
    let ma_slow = calc_sma(closes, ma_p);
    let ma_fast = calc_sma(closes, ma_f);
    let (stoch_k, stoch_d) = calc_stoch(highs, lows, closes, dna.stoch_period as usize);

    // MACD
    let ema_f = calc_ema(closes, dna.macd_fast as usize);
    let ema_s = calc_ema(closes, dna.macd_slow as usize);
    let mut macd_v = vec![0.0; closes.len()];
    for i in 0..closes.len() { macd_v[i] = ema_f[i] - ema_s[i]; }
    let macd_sig = calc_ema(&macd_v, dna.macd_signal as usize);

    // PSAR (Simple Trailing Version)
    let mut psar = vec![0.0; closes.len()];
    if closes.len() > 1 {
        let mut af = dna.ps_accel;
        let mut ep = highs[0];
        let mut sar = lows[0];
        let mut is_long = true;
        for i in 1..closes.len() {
            sar = sar + af * (ep - sar);
            if is_long {
                if lows[i] < sar {
                    is_long = false; sar = highs[i-1..=i].iter().cloned().fold(f32::MIN, f32::max); 
                    ep = lows[i]; af = dna.ps_accel;
                } else {
                    if highs[i] > ep { ep = highs[i]; af = (af + dna.ps_accel).min(0.2); }
                }
            } else {
                if highs[i] > sar {
                    is_long = true; sar = lows[i-1..=i].iter().cloned().fold(f32::MAX, f32::min);
                    ep = highs[i]; af = dna.ps_accel;
                } else {
                    if lows[i] < ep { ep = lows[i]; af = (af + dna.ps_accel).min(0.2); }
                }
            }
            psar[i] = sar;
        }
    }

    let mut pct: Vec<f32> = vec![0.0; closes.len()];
    for i in 1..closes.len() { pct[i] = (closes[i] - closes[i-1]).abs() / (closes[i-1] + 1e-9); }
    let vol_sma = calc_sma(&pct, vol_p);
    let vol_std = calc_std(&pct, &vol_sma, vol_p);

    let mut adx = vec![0.0; closes.len()];
    let period = dna.rsi_period as usize; // reuse period proxy
    let adx_p = dna.adx_period as usize;
    
    // Simple ATR
    let mut atr = vec![0.0; closes.len()];
    for i in 1..closes.len() {
        let tr = (highs[i]-lows[i]).abs().max((highs[i]-closes[i-1]).abs()).max((lows[i]-closes[i-1]).abs());
        atr[i] = if i < 14 { tr } else { (atr[i-1] * 13.0 + tr) / 14.0 };
    }

    // Simple ADX
    let mut plus_dm = vec![0.0; closes.len()];
    let mut minus_dm = vec![0.0; closes.len()];
    for i in 1..closes.len() {
        let up = highs[i] - highs[i-1];
        let down = lows[i-1] - lows[i];
        if up > down && up > 0.0 { plus_dm[i] = up; }
        if down > up && down > 0.0 { minus_dm[i] = down; }
    }
    let mut smooth_p = vec![0.0; closes.len()];
    let mut smooth_m = vec![0.0; closes.len()];
    for i in 14..closes.len() {
        if i == 14 {
            smooth_p[i] = plus_dm[i-14..i].iter().sum::<f32>();
            smooth_m[i] = minus_dm[i-14..i].iter().sum::<f32>();
        } else {
            smooth_p[i] = smooth_p[i-1] * (13.0/14.0) + plus_dm[i]; // simplified
            smooth_m[i] = smooth_m[i-1] * (13.0/14.0) + minus_dm[i];
        }
        let tr_sum: f32 = atr[i] * 14.0;
        let plus_di = 100.0 * (smooth_p[i] / (tr_sum + 1e-9));
        let minus_di = 100.0 * (smooth_m[i] / (tr_sum + 1e-9));
        let dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9).max(1.0);
        let val = if i == 28 { dx } else { (adx[i-1]*13.0 + dx)/14.0 };
        adx[i] = if val.is_nan() { 0.0 } else { val };
    }

    (0..closes.len()).map(|i| {
        GpuCandle {
            close: closes[i], high: highs[i], low: lows[i],
            sma_win: sma_win[i], std_win: std_win[i], rsi: rsi[i],
            ma_slow: ma_slow[i], ma_fast: ma_fast[i], vol_std: vol_std[i],
            stoch_k: stoch_k[i], stoch_d: stoch_d[i],
            atr: atr[i], adx: adx[i],
            macd: macd_v[i], macd_sig: macd_sig[i], psar: psar[i],
        }
    }).collect()
}

fn dna_to_gpu(d: &Dna) -> GpuDna {
    GpuDna {
        z_score_entry: d.z_score_entry, stop_loss_pct: d.stop_loss_pct, take_profit_pct: d.take_profit_pct,
        max_hold_time: d.max_hold_time, leverage: d.leverage, rsi_threshold: d.rsi_threshold,
        volatility_threshold: d.volatility_threshold, sl_move_multiplier: d.sl_move_multiplier,
        tp_move_multiplier: d.tp_move_multiplier, sl_dip_buffer_pct: d.sl_dip_buffer_pct,
        sl_time_move_pct: d.sl_time_move_pct, z_score_exit: d.z_score_exit, 
        confidence_multiplier: d.confidence_multiplier, max_leverage_cap: d.max_leverage_cap,
        z_exit_aggression: d.z_exit_aggression, morph_sl_pct: d.morph_sl_pct, morph_tp_pct: d.morph_tp_pct,
        tp_confidence_multiplier: d.tp_confidence_multiplier, leverage_compound_rate: d.leverage_compound_rate,
        pyramid_trigger_pct: d.pyramid_trigger_pct, pyramid_add_pct: d.pyramid_add_pct,
        z_score_entry_small: d.z_score_entry_small, leverage_small: d.leverage_small,
        p1: 0.0, p2: 0.0, p3: 0.0, p4: 0.0,
        stoch_threshold: d.stoch_threshold, adx_threshold: d.adx_threshold, sl_atr_multiplier: d.sl_atr_multiplier,
        tp_en: d.tp_enabled as f32, dyn_lev: d.dynamic_leverage as f32, use_ma: d.use_ma_filter as f32, is_lim: if d.order_type == "LIMIT" { 1.0 } else { 0.0 },
        en_z: d.en_zscore as f32, en_r: d.en_rsi as f32, en_s: d.en_stoch as f32, en_a: d.en_adx as f32,
        ex_sl: d.ex_sl_en as f32, ex_tp: d.ex_tp_en as f32, ex_zs: d.ex_zscore_en as f32, ex_t: d.ex_time_en as f32,
        ex_m: d.ex_morph_en as f32, ex_c: d.ex_chand_en as f32, ex_re: d.ex_rsi_en as f32,
        c_m: d.chand_mult, r_e: d.rsi_exhaust_threshold, en_v: d.en_vol as f32, en_ma: d.en_ma as f32,
        en_md: d.en_macd as f32, md_f: d.macd_fast, md_s: d.macd_slow, md_si: d.macd_signal,
        en_bb: d.en_bb as f32, bb_s: d.bb_std, ex_ps: d.ex_psar as f32, ps_a: d.ps_accel,
        ex_at: d.ex_atr_tp as f32, at_m: d.atr_tp_m, pad1: 0.0, pad2: 0.0,
    }
}

fn calc_ema(data: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    if data.len() == 0 { return out; }
    let alpha = 2.0 / (n as f32 + 1.0);
    out[0] = data[0];
    for i in 1..data.len() { out[i] = alpha * data[i] + (1.0 - alpha) * out[i-1]; }
    out
}

// --- MAIN ---

fn main() {
    println!("--- 🏔️ RUST TRAINER v9.3 (GPU | HIGH-QUALITY) ---");
    let eth_file = "../../data/ETH_USDT_pool.csv";
    let btc_file = "../../data/BTC_USDT_pool.csv";
    let er = csv::Reader::from_path(eth_file);
    let br = csv::Reader::from_path(btc_file);
    if er.is_err() || br.is_err() { println!("Data files missing!"); return; }

    let mut map_ec = BTreeMap::new(); let mut map_eh = BTreeMap::new(); let mut map_el = BTreeMap::new();
    for r in er.unwrap().records() { let rec = r.unwrap(); let t = rec[0].to_string(); map_ec.insert(t.clone(), rec[4].parse::<f32>().unwrap()); map_eh.insert(t.clone(), rec[2].parse::<f32>().unwrap()); map_el.insert(t.clone(), rec[3].parse::<f32>().unwrap()); }

    let mut closes = Vec::new(); let mut highs = Vec::new(); let mut lows = Vec::new();
    let mut br_p = br.unwrap();
    for r in br_p.records() {
        let rec = r.unwrap(); let t = rec[0].to_string();
        if map_ec.contains_key(&t) {
            let bc = rec[4].parse::<f32>().unwrap(); let bh = rec[2].parse::<f32>().unwrap(); let bl = rec[3].parse::<f32>().unwrap();
            closes.push(map_ec[&t] / bc);
            highs.push(map_eh[&t] / bl);
            lows.push(map_el[&t] / bh);
        }
    }
    println!("Loaded & Aligned {} Rows (f32). Launching GPU...", closes.len());

    let cp = "../../DNAbotTrainingForMOvingStoplos/currentchampino.json";
    let mut bd: Dna = serde_json::from_reader(BufReader::new(File::open(cp).unwrap())).unwrap();
    let mut bf = -1e18f64;

    let init_candles = bake_candles(&closes, &highs, &lows, &bd);
    let gpu = pollster::block_on(GpuState::new(&init_candles));
    println!("🚀 GPU Mode: 500 bots | LIVE-BAKE (Updates context every gen)");

    const POP: usize = 500;
    let mut history: Vec<Dna> = vec![bd.clone()];
    let mut last_bake_dna = bd.clone();

    for gen in 0.. {
        let t0 = Instant::now();
        
        // 1. Sync with disk
        let disk_bd: Option<Dna> = File::open(cp).ok()
            .and_then(|f| serde_json::from_reader(BufReader::new(f)).ok());
        
        if let Some(db) = disk_bd {
            let fresh_context = bake_candles(&closes, &highs, &lows, &db);
            gpu.update_candles(&fresh_context);
            let d_gpu = vec![dna_to_gpu(&db)];
            let res = pollster::block_on(gpu.evaluate(&d_gpu));
            let eq = (res[0].equity as f64).min(1e30);
            let mut fit = if eq > 0.01 { eq.ln() * (1.0 - res[0].max_dd as f64).powi(2) } else { -100.0 };
            if fit.is_nan() { fit = -100.0; }
            if fit > 50.0 { fit = 50.0; }
            
            if fit >= bf || gen == 0 {
                bf = fit; bd = db.clone();
                last_bake_dna = bd.clone();
                println!("🧬 SYNC (v9.2 Fair) | Fit: {:.4} | Bal: ${:.2e} | DD: {:.2}% | Trades: {}", bf, res[0].equity, res[0].max_dd*100.0, res[0].trades);
            }
        }

        if gen == 0 { println!("🚀 Initializing Population (Parent: {:.4} fit)...", bf); }

        // 2. Final data safety check for bd
        if bd.lookback_window != last_bake_dna.lookback_window 
           || bd.rsi_period != last_bake_dna.rsi_period 
           || bd.stoch_period != last_bake_dna.stoch_period
           || bd.trend_ma_period != last_bake_dna.trend_ma_period
           || bd.ma_fast_period != last_bake_dna.ma_fast_period
        {
            let fresh_candles = bake_candles(&closes, &highs, &lows, &bd);
            gpu.update_candles(&fresh_candles);
            last_bake_dna = bd.clone();
        }

        let mut pop = vec![bd.clone()];
        // If we have a disk champ, make sure it's in the pop even if it didn't update 'bf'
        let current_disk: Option<Dna> = File::open(cp).ok().and_then(|f| serde_json::from_reader(BufReader::new(f)).ok());
        if let Some(cd) = current_disk { pop.push(cd); }

        while pop.len() < POP {
            let r = rand::random::<f32>();
            if r < 0.10 { pop.push(bd.clone()); } // 10% Elite Clones
            else if r < 0.35 { pop.push(mutate(&bd, "surgical")); } // 25% Surgical (exactly one gene, 0.5% nudge)
            else if r < 0.65 { pop.push(mutate(&bd, "standard")); } // 30% Standard
            else if r < 0.85 && history.len() > 1 {
                let p2 = &history[rand::thread_rng().gen_range(0..history.len())];
                pop.push(crossover(&bd, p2));
            }
            else { pop.push(mutate(&bd, "wild")); }
        }

        let gpu_dnas: Vec<GpuDna> = pop.iter().map(dna_to_gpu).collect();
        let results = pollster::block_on(gpu.evaluate(&gpu_dnas));

        let mut best_fit = -1e18f64;
        let mut best_idx = 0;
        for (i, r) in results.iter().enumerate() { // Changed 'res' to 'results' for syntactic correctness
            let eq = r.equity as f64;
            let dd = r.max_dd as f64;
            if eq <= 0.01 || eq.is_nan() { continue; }
            let mut fit = eq.ln() * (1.0f64 - dd).powi(2);
            if fit.is_nan() { fit = 0.0; }
            if fit > 50.0 { fit = 50.0; } // Fitness cap to prevent INF cheat
            if fit > best_fit { best_fit = fit; best_idx = i; }
        }

        if best_fit > bf {
            bf = best_fit; bd = pop[best_idx].clone();
            history.push(bd.clone()); if history.len() > 10 { history.remove(0); }
            let f = File::create(cp).expect("Fail write DNA"); serde_json::to_writer_pretty(f, &bd).ok();
            let gr = results[best_idx];
            println!("Gen {:5} | Fit: {:.4} | Bal: ${:.2e} | DD: {:.2}% | NEW BEST 🏔️", gen, bf, gr.equity, gr.max_dd*100.0);
        } else {
            let ds = t0.elapsed().as_secs_f32();
            print!("\rGen {:5} | Fit: {:.4} | :{:.1}s", gen, bf, ds); std::io::Write::flush(&mut std::io::stdout()).ok();
        }
        thread::sleep(Duration::from_millis(150));
    }
}
