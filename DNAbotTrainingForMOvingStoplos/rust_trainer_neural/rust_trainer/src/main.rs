use serde::{Deserialize, Serialize};
use serde_json;
use std::fs::File;
use std::io::{BufReader};
use rayon::prelude::*;
use rand::prelude::*;
use std::time::{Instant, Duration};
use std::thread;
use std::collections::BTreeMap;

// --- DATA STRUCTURES ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dna {
    pub z_score_entry: f64,
    pub lookback_window: f64,
    pub stop_loss_pct: f64,
    pub take_profit_pct: f64,
    pub max_hold_time: f64,
    pub leverage: f64,
    pub rsi_period: f64,
    pub rsi_threshold: f64,
    pub trend_ma_period: f64,
    pub order_type: String, 
    pub volatility_threshold: f64,
    pub volatility_lookback: f64,
    pub sl_move_multiplier: f64,
    pub tp_move_multiplier: f64,
    pub sl_dip_buffer_pct: f64,
    pub sl_time_move_pct: f64,
    pub z_score_exit: f64,
    pub tp_enabled: i32,
    pub use_ma_filter: i32,
    pub dynamic_leverage: i32,
    pub confidence_multiplier: f64,
    pub max_leverage_cap: f64,
    pub z_exit_aggression: f64,
    pub ma_fast_period: f64,
    pub morph_sl_pct: f64,
    pub morph_tp_pct: f64,
    // --- v7.2 PROFIT SCALER ---
    pub tp_confidence_multiplier: f64,
    // --- v8.0 COMPOUND + PYRAMID ---
    pub leverage_compound_rate: f64,
    pub pyramid_trigger_pct: f64,
    pub pyramid_add_pct: f64,
    // --- v8.1 DUAL Z-SCORE ---
    pub z_score_entry_small: f64,
    pub leverage_small: f64,
}

#[derive(Clone)]
pub struct Candle { pub ratio_close: f64, pub ratio_high: f64, pub ratio_low: f64 }

pub struct SimulationResult {
    pub equity: f64,
    pub max_drawdown: f64,
    pub trades: usize,
    pub dna: Dna,
    pub fitness: f64,
}

// --- 🏔️ SURVIVOR ENGINE v7.2 (PROFIT SCALER) ---

pub fn run_simulation(dna: &Dna, candles: &[Candle]) -> SimulationResult {
    let closes: Vec<f64> = candles.iter().map(|c| c.ratio_close).collect();
    let win = dna.lookback_window as usize;
    let rsi_p = dna.rsi_period as usize;
    let ma_p = dna.trend_ma_period as usize;
    let ma_f = dna.ma_fast_period as usize;
    let vol_p = dna.volatility_lookback as usize;

    let start_i = win.max(rsi_p).max(ma_p).max(vol_p).max(ma_f) + 500;
    if closes.len() < start_i + 100 { return SimulationResult { equity: 0.0001, max_drawdown: 0.0, trades: 0, dna: dna.clone(), fitness: -1e18 }; }

    let sma_slow = calc_sma(&closes, ma_p);
    let sma_fast = calc_sma(&closes, ma_f);
    let sma_win  = calc_sma(&closes, win);
    let std_win  = calc_std(&closes, &sma_win, win);
    let rsi      = calc_rsi_simple(&closes, rsi_p);

    let mut pct_chg = vec![0.0; closes.len()];
    for i in 1..closes.len() { pct_chg[i] = (closes[i] - closes[i-1]).abs() / (closes[i-1] + 1e-9); }
    let vol_sma = calc_sma(&pct_chg, vol_p);
    let vol_std = calc_std(&pct_chg, &vol_sma, vol_p);

    let mut equity = 1.0; let mut peak = 1.0; let mut max_dd = 0.0; let mut trades = 0;
    let mut pos = 0; let mut ent_p = 0.0; let mut ent_idx = 0;
    let mut sl_p = 0.0; let mut tp_p = 0.0; let mut active_lev = 1.0;
    let mut is_morphed = false; let mut pyramided = false;
    let mut pending_is_small = false;

    let is_limit = dna.order_type == "LIMIT";
    let fee_rate = if is_limit { 0.0003 } else { 0.0008 };
    let slippage = if is_limit { 0.0002 } else { 0.0015 };
    let buffer = dna.sl_dip_buffer_pct.max(0.00001);

    let mut pending_sig: i32 = 0; let mut pending_p: f64 = 0.0; let mut trigger_z: f64 = 0.0;

    for i in start_i..closes.len() {
        if pos != 0 {
            // --- 1. MORPH CHECK ---
            if !is_morphed {
                let trend_confirmed = if pos == 1 { closes[i] > sma_fast[i] && sma_fast[i] > sma_slow[i] } 
                                     else { closes[i] < sma_fast[i] && sma_fast[i] < sma_slow[i] };
                if trend_confirmed {
                    is_morphed = true;
                    sl_p = if pos == 1 { ent_p * (1.0 - dna.morph_sl_pct) } else { ent_p * (1.0 + dna.morph_sl_pct) };
                    tp_p = if pos == 1 { ent_p * (1.0 + dna.morph_tp_pct) } else { ent_p * (1.0 - dna.morph_tp_pct) };
                }
            }

            let curr_worst = if pos == 1 { candles[i].ratio_low } else { candles[i].ratio_high };
            let pnl_mid = if pos == 1 { (curr_worst / ent_p) - 1.0 } else { 1.0 - (curr_worst / ent_p) };
            let f_eq = equity * (1.0 + (pnl_mid * active_lev));
            if f_eq <= 0.40 { return SimulationResult { equity: 0.0, max_drawdown: 1.0, trades, dna: dna.clone(), fitness: -1e18 }; }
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
            if !is_morphed && !exited && dna.z_score_exit > 0.0 {
                let z = (closes[i] - sma_win[i]) / (std_win[i] + 1e-9);
                if (pos == 1 && z >= dna.z_score_exit) || (pos == -1 && z <= -dna.z_score_exit) { exited = true; exit_v = closes[i]; }
            }

            if exited {
                let p_raw = if pos == 1 { (exit_v / ent_p) - 1.0 } else { 1.0 - (exit_v / ent_p) };
                let is_sl = (pos == 1 && exit_v <= sl_p) || (pos == -1 && exit_v >= sl_p);
                let t_slip = if is_sl { 0.0025 } else { slippage };
                equity *= 1.0 + active_lev * (p_raw - fee_rate * (2.2 + p_raw + t_slip));
                trades += 1; pos = 0; is_morphed = false; pyramided = false; peak = peak.max(equity);
            } else {
                // --- 3. PYRAMID: Add to winning position ---
                if !pyramided && dna.pyramid_add_pct > 0.001 {
                    let unr = if pos == 1 { (closes[i] / ent_p) - 1.0 } else { 1.0 - (closes[i] / ent_p) };
                    if unr >= dna.pyramid_trigger_pct.max(0.001) {
                        pyramided = true;
                        let add = dna.pyramid_add_pct;
                        ent_p = (ent_p + closes[i] * add) / (1.0 + add); // weighted avg entry
                        active_lev = (active_lev * (1.0 + add)).min(dna.max_leverage_cap);
                        equity *= 1.0 - (active_lev * add / (1.0 + add) * fee_rate);
                    }
                }
                let dp = closes[i] - closes[i-1];
                let t_mu = closes[i] * dna.sl_time_move_pct;
                let z = (closes[i] - sma_win[i]) / (std_win[i] + 1e-9);
                let s_exit = dna.z_exit_aggression > 0.1 && z.abs() < (1.0/(dna.z_exit_aggression + 1e-9));
                if pos == 1 {
                    let mut move_sl = dp * dna.sl_move_multiplier + t_mu;
                    if s_exit { move_sl = move_sl.max(closes[i] * (1.0 - buffer) - sl_p); }
                    sl_p = sl_p.max((sl_p + move_sl).min(closes[i] * (1.0 - buffer)));
                    if dp > 0.0 { tp_p += dp * dna.tp_move_multiplier; }
                } else {
                    let mut move_sl = dp * dna.sl_move_multiplier - t_mu;
                    if s_exit { move_sl = move_sl.min(closes[i] * (1.0 + buffer) - sl_p); }
                    sl_p = sl_p.min((sl_p + move_sl).max(closes[i] * (1.0 + buffer)));
                    if dp < 0.0 { tp_p += dp * dna.tp_move_multiplier; }
                }
            }
        } else {
            if equity > peak { peak = equity; }
            let idd = (peak - equity) / peak.max(1e-12);
            if idd > max_dd { max_dd = idd; }
        }

        if pos == 0 {
            if pending_sig != 0 {
                let fill = if is_limit { (pending_sig == 1 && candles[i].ratio_low < pending_p) || (pending_sig == -1 && candles[i].ratio_high > pending_p) } else { true };
                if fill {
                    pos = pending_sig; ent_idx = i; ent_p = if is_limit { pending_p } else { closes[i] };
                    sl_p = if pos == 1 { ent_p * (1.0 - dna.stop_loss_pct) } else { ent_p * (1.0 + dna.stop_loss_pct) };
                    
                    // --- 2. PROFIT SCALER MATH (Scale TP based on Depth) ---
                    let confidence = (trigger_z.abs() / dna.z_score_entry.max(0.1)).min(5.0);
                    let scaled_tp = dna.take_profit_pct * (1.0 + confidence * dna.tp_confidence_multiplier);
                    tp_p = if pos == 1 { ent_p * (1.0 + scaled_tp) } else { ent_p * (1.0 - scaled_tp) };
                    
                    let mut lev = if pending_is_small {
                        // Small-Z entry: use leverage_small directly (no compounding)
                        dna.leverage_small.min(dna.max_leverage_cap)
                    } else {
                        // Big-Z entry: compound leverage with equity growth
                        let compound = equity.powf(dna.leverage_compound_rate.max(0.0).min(2.0));
                        let mut l = dna.leverage * compound;
                        if dna.dynamic_leverage >= 1 { l *= (trigger_z.abs() / dna.z_score_entry.max(0.1)).min(dna.confidence_multiplier); }
                        l
                    };
                    active_lev = lev.min(dna.max_leverage_cap);
                    equity *= 1.0 - (active_lev * fee_rate);
                    is_morphed = false; pyramided = false; pending_is_small = false;
                }
                pending_sig = 0;
            }
            let z = (closes[i] - sma_win[i]) / (std_win[i] + 1e-9);
            let ma_ok = if dna.use_ma_filter >= 1 { if z < 0.0 { closes[i] > sma_slow[i] } else { closes[i] < sma_slow[i] } } else { true };
            let z_abs = z.abs();
            if vol_std[i] > 1e-10 && vol_std[i] <= dna.volatility_threshold && ma_ok {
                let z_big = dna.z_score_entry;
                let z_small = dna.z_score_entry_small.min(z_big - 0.1).max(1.0);
                if z <= -z_big && rsi[i] <= dna.rsi_threshold {
                    // BIG-Z short: always takes priority
                    pending_sig = 1; pending_p = closes[i] * 0.9998; trigger_z = z; pending_is_small = false;
                } else if z >= z_big && rsi[i] >= (100.0 - dna.rsi_threshold) {
                    // BIG-Z long: always takes priority
                    pending_sig = -1; pending_p = closes[i] * 1.0002; trigger_z = z; pending_is_small = false;
                } else if z_abs >= z_small && z_abs < z_big && dna.leverage_small > 0.1 && !pending_is_small {
                    // SMALL-Z: only fires if no pending big-Z is waiting
                    if z < 0.0 && rsi[i] <= dna.rsi_threshold && pending_sig == 0 {
                        pending_sig = 1; pending_p = closes[i] * 0.9998; trigger_z = z; pending_is_small = true;
                    } else if z > 0.0 && rsi[i] >= (100.0 - dna.rsi_threshold) && pending_sig == 0 {
                        pending_sig = -1; pending_p = closes[i] * 1.0002; trigger_z = z; pending_is_small = true;
                    }
                }
            }
        }
    }
    if equity <= 0.005 { return SimulationResult { equity: 0.0, max_drawdown: 1.0, trades, dna: dna.clone(), fitness: -1e18 }; }
    let safe_eq = equity.min(1e50).max(1e-12);
    let fitness = safe_eq.ln() * (1.0 - max_dd).powi(3); 
    SimulationResult { equity, max_drawdown: max_dd, trades, dna: dna.clone(), fitness }
}

// --- HELPERS ---

pub fn calc_rsi_simple(data: &[f64], n: usize) -> Vec<f64> {
    let mut rsi = vec![50.0; data.len()]; if data.len() < n + 1 { return rsi; }
    for i in n..data.len() {
        let mut up = 0.0; let mut down = 0.0;
        for j in (i-n)..i { let d = data[j+1] - data[j]; if d > 0.0 { up += d; } else { down -= d; } }
        let ag = up / n as f64; let al = down / n as f64;
        rsi[i] = if al == 0.0 { 100.0 } else { 100.0 - (100.0 / (1.0 + ag/(al + 1e-9))) };
    }
    rsi
}

pub fn calc_sma(data: &[f64], period: usize) -> Vec<f64> {
    let mut sma = vec![0.0; data.len()]; if data.len() < period { return sma; }
    let mut sum: f64 = data[..period].iter().sum(); sma[period - 1] = sum / period as f64;
    for i in period..data.len() { sum += data[i] - data[i-period]; sma[i] = sum / period as f64; }
    sma
}

pub fn calc_std(data: &[f64], sma: &[f64], period: usize) -> Vec<f64> {
    let mut std = vec![0.0; data.len()]; if data.len() < period { return std; }
    for i in period - 1..data.len() {
        let mut var = 0.0; for j in (i+1-period)..=i { let d = data[j] - sma[i]; var += d*d; }
        std[i] = (var / (period - 1) as f64).sqrt();
    }
    std
}

// --- EVOLUTION ---

fn mutate_dna(dna: &Dna, mode: &str) -> Dna {
    let mut rng = thread_rng(); let mut d = dna.clone();
    let (m_rate, m_range) = match mode { "one_gene" => (0.12, 0.01), "standard" => (0.28, 0.12), "wild" => (0.55, 5.0), _ => (0.28, 0.12) };
    let mut mt = |v: f64, m: f64, x: f64| -> f64 { if rng.gen::<f64>() < m_rate { (v * rng.gen_range((1.0-m_range)..(1.0+m_range))).clamp(m, x) } else { v } };
    d.z_score_entry = mt(d.z_score_entry, 1.2, 8.0);
    d.lookback_window = mt(d.lookback_window, 10.0, 2000.0);
    d.stop_loss_pct = mt(d.stop_loss_pct, 0.005, 0.25);
    d.take_profit_pct = mt(d.take_profit_pct, 0.001, 1.0);
    d.max_hold_time = mt(d.max_hold_time, 20.0, 30000.0);
    d.leverage = mt(d.leverage, 1.0, 100.0);
    d.rsi_period = mt(d.rsi_period, 5.0, 100.0);
    d.rsi_threshold = mt(d.rsi_threshold, 5.0, 49.5);
    d.volatility_threshold = mt(d.volatility_threshold, 0.0001, 0.5);
    d.trend_ma_period = mt(d.trend_ma_period, 100.0, 10000.0);
    d.sl_move_multiplier = mt(d.sl_move_multiplier, 0.0, 3.0);
    d.tp_move_multiplier = mt(d.tp_move_multiplier, 0.0, 3.0);
    d.sl_time_move_pct = mt(d.sl_time_move_pct, 0.0, 0.01);
    d.z_score_exit = mt(d.z_score_exit, 0.0, 5.0);
    d.sl_dip_buffer_pct = mt(d.sl_dip_buffer_pct, 0.00001, 0.01);
    d.max_leverage_cap = mt(d.max_leverage_cap, 1.0, 25.0);
    d.confidence_multiplier = mt(d.confidence_multiplier, 0.1, 5.0);
    d.z_exit_aggression = mt(d.z_exit_aggression, 0.0, 5.0);
    d.ma_fast_period = mt(d.ma_fast_period, 10.0, 1000.0);
    d.morph_sl_pct = mt(d.morph_sl_pct, 0.005, 0.25);
    d.morph_tp_pct = mt(d.morph_tp_pct, 0.01, 1.0);
    d.tp_confidence_multiplier = mt(d.tp_confidence_multiplier, 0.0, 10.0);
    d.leverage_compound_rate = mt(d.leverage_compound_rate, 0.0, 2.0);
    d.pyramid_trigger_pct = mt(d.pyramid_trigger_pct, 0.001, 0.5);
    d.pyramid_add_pct = mt(d.pyramid_add_pct, 0.0, 2.0);
    d.z_score_entry_small = mt(d.z_score_entry_small, 1.0, 7.0);
    d.leverage_small = mt(d.leverage_small, 0.0, 20.0);
    if rng.gen_bool(0.15) { d.dynamic_leverage = 1 - d.dynamic_leverage; }
    if rng.gen_bool(0.15) { d.tp_enabled = 1 - d.tp_enabled; }
    if rng.gen_bool(0.15) { d.use_ma_filter = 1 - d.use_ma_filter; }
    d
}

fn crossover(a: &Dna, b: &Dna) -> Dna {
    let mut rng = thread_rng(); let mut c = a.clone();
    let fs = vec!["z", "win", "sl", "tp", "lev", "ma_f", "m_sl", "m_tp", "tp_c", "lc", "pt", "pa", "zs", "ls"];
    match fs[rng.gen_range(0..fs.len())] {
        "z" => c.z_score_entry = b.z_score_entry, "win" => c.lookback_window = b.lookback_window,
        "sl" => c.stop_loss_pct = b.stop_loss_pct, "tp" => c.take_profit_pct = b.take_profit_pct,
        "lev" => c.leverage = b.leverage, "ma_f" => c.ma_fast_period = b.ma_fast_period,
        "m_sl" => c.morph_sl_pct = b.morph_sl_pct, "m_tp" => c.morph_tp_pct = b.morph_tp_pct,
        "tp_c" => c.tp_confidence_multiplier = b.tp_confidence_multiplier,
        "lc" => c.leverage_compound_rate = b.leverage_compound_rate,
        "pt" => c.pyramid_trigger_pct = b.pyramid_trigger_pct,
        "pa" => c.pyramid_add_pct = b.pyramid_add_pct,
        "zs" => c.z_score_entry_small = b.z_score_entry_small,
        "ls" => c.leverage_small = b.leverage_small,
        _ => {}
    }
    c
}

fn main() {
    println!("--- 🏔️ RUST TRAINER v8.1 (DUAL Z-SCORE + COMPOUND + PYRAMID) ---");
    let cpus = (num_cpus::get() as f64 * 0.70).floor() as usize;
    rayon::ThreadPoolBuilder::new().num_threads(cpus).build_global().unwrap();
    let eth_file = "../../data/ETH_USDT_pool.csv"; let btc_file = "../../data/BTC_USDT_pool.csv";
    let er = csv::Reader::from_path(eth_file); let br = csv::Reader::from_path(btc_file);
    if er.is_err() || br.is_err() { println!("Data files missing!"); return; }
    let mut map_e = BTreeMap::new(); let mut map_h = BTreeMap::new(); let mut map_l = BTreeMap::new();
    for r in er.unwrap().records() { let rec = r.unwrap(); let t = rec[0].to_string(); map_e.insert(t.clone(), rec[4].parse::<f64>().unwrap()); map_h.insert(t.clone(), rec[2].parse::<f64>().unwrap()); map_l.insert(t.clone(), rec[3].parse::<f64>().unwrap()); }
    let mut cv = Vec::new(); let mut br_parsed = br.unwrap();
    for r in br_parsed.records() { let rec = r.unwrap(); let t = rec[0].to_string();
        if map_e.contains_key(&t) {
            let ec = map_e[&t]; let eh = map_h[&t]; let el = map_l[&t];
            let bc = rec[4].parse::<f64>().unwrap(); let bh = rec[2].parse::<f64>().unwrap(); let bl = rec[3].parse::<f64>().unwrap();
            cv.push(Candle { ratio_close: ec/bc, ratio_high: eh/bl, ratio_low: el/bh });
        }
    }
    println!("🚀 CPU LIMIT: Using {} cores (80%)", cpus);
    println!("Loaded & Aligned {} Rows. Evolving Profit Scaler...", cv.len());
    let cp = "../../DNAbotTrainingForMOvingStoplos/currentchampino.json";
    let bd_res = BufReader::new(File::open(cp).unwrap());
    let mut bd: Dna = serde_json::from_reader(bd_res).unwrap();
    let mut bf = -1e18;
    for gen in 0..1000000 {
        let start = Instant::now(); let mut rng = thread_rng();
        let mut pop = vec![bd.clone()];
        for _ in 0..100 { pop.push(mutate_dna(&bd, "one_gene")); }
        for _ in 0..150 { pop.push(mutate_dna(&bd, "standard")); }
        for _ in 0..50 { pop.push(mutate_dna(&bd, "wild")); }
        while pop.len() < 400 { let p1 = &pop[rng.gen_range(0..pop.len())]; pop.push(crossover(p1, &bd)); }
        let res: Vec<SimulationResult> = pop.par_iter().map(|d| run_simulation(d, &cv)).collect();
        let mut gb = &res[0]; for r in &res { if r.fitness > gb.fitness { gb = r; } }
        if gb.fitness > bf {
            bf = gb.fitness; bd = gb.dna.clone();
            let f = File::create(cp).unwrap(); serde_json::to_writer_pretty(f, &bd).unwrap();
            println!("\n🏔️ NEW SURVIVOR Gen {} | Fit: {:.4} | Balance: ${:.4e} | Trades: {} | DD: {:.2}%", gen, gb.fitness, gb.equity, gb.trades, gb.max_drawdown * 100.0);
        }
        if gen % 20 == 0 { println!("Gen {:5} | Fit: {:.4} | Time: {:?}", gen, bf, start.elapsed()); }
        thread::sleep(Duration::from_millis(1));
    }
}
