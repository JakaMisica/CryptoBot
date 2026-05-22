use serde::{Deserialize, Serialize};
use serde_json;
use std::fs::File;
use std::fs;
use rand::prelude::*;
use std::time::{Instant, Duration};
use std::thread;

use rust_trainer::gpu_main;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dna {
    pub b_th: Vec<f32>,
    pub b_wt: Vec<f32>,
    pub s_th: Vec<f32>,
    pub s_wt: Vec<f32>,
    pub buy_entry: f32,
    pub sell_entry: f32,
    pub buy_lev_mult: f32,
    pub sell_lev_mult: f32,
    pub cap_long: f32,
    pub cap_short: f32,
    pub lim_off: f32,
    pub pad: f32,
}

impl Dna {
    pub fn random() -> Self {
        let mut rng = thread_rng();
        let mut b_wt = vec![0.0f32; 64];
        let mut s_wt = vec![0.0f32; 64];
        let mut b_th = vec![0.0f32; 64];
        let mut s_th = vec![0.0f32; 64];
        for i in 0..64 {
            b_wt[i] = rng.gen_range(0.0f32..1.5f32);
            s_wt[i] = rng.gen_range(0.0f32..1.5f32);
            b_th[i] = rng.gen_range(-0.8f32..0.3f32);
            s_th[i] = rng.gen_range(-0.3f32..0.8f32);
        }
        Self {
            b_th, b_wt, s_th, s_wt,
            buy_entry: rng.gen_range(5.0f32..35.0f32),
            sell_entry: rng.gen_range(5.0f32..35.0f32),
            buy_lev_mult: rng.gen_range(0.1f32..2.0f32),
            sell_lev_mult: rng.gen_range(0.1f32..2.0f32),
            cap_long: rng.gen_range(1.0f32..5.0f32),
            cap_short: rng.gen_range(1.0f32..5.0f32),
            lim_off: rng.gen_range(0.0001f32..0.001f32),
            pad: 0.0f32,
        }
    }

    pub fn crossover(p1: &Dna, p2: &Dna) -> Self {
        let mut rng = thread_rng();
        let mut child = p1.clone();
        for i in 0..64 {
            if rng.gen_bool(0.5) { child.b_th[i] = p2.b_th[i]; }
            if rng.gen_bool(0.5) { child.b_wt[i] = p2.b_wt[i]; }
            if rng.gen_bool(0.5) { child.s_th[i] = p2.s_th[i]; }
            if rng.gen_bool(0.5) { child.s_wt[i] = p2.s_wt[i]; }
        }
        if rng.gen_bool(0.5) { child.buy_entry = p2.buy_entry; }
        if rng.gen_bool(0.5) { child.sell_entry = p2.sell_entry; }
        if rng.gen_bool(0.5) { child.buy_lev_mult = p2.buy_lev_mult; }
        if rng.gen_bool(0.5) { child.sell_lev_mult = p2.sell_lev_mult; }
        if rng.gen_bool(0.5) { child.cap_long = p2.cap_long; }
        if rng.gen_bool(0.5) { child.cap_short = p2.cap_short; }
        if rng.gen_bool(0.5) { child.lim_off = p2.lim_off; }
        child
    }
}

impl From<&Dna> for gpu_main::NeuralGpuDna {
    fn from(d: &Dna) -> Self {
        let mut b_th = [[0.0f32; 4]; 16];
        let mut b_wt = [[0.0f32; 4]; 16];
        let mut s_th = [[0.0f32; 4]; 16];
        let mut s_wt = [[0.0f32; 4]; 16];
        for i in 0..64 {
            b_th[i/4][i%4] = d.b_th[i];
            b_wt[i/4][i%4] = d.b_wt[i];
            s_th[i/4][i%4] = d.s_th[i];
            s_wt[i/4][i%4] = d.s_wt[i];
        }
        Self { b_th, b_wt, s_th, s_wt, buy_entry: d.buy_entry, sell_entry: d.sell_entry, buy_lev_mult: d.buy_lev_mult, sell_lev_mult: d.sell_lev_mult, cap_long: d.cap_long, cap_short: d.cap_short, lim_off: d.lim_off, pad: 0.0f32 }
    }
}

fn mutate_dna(dna: &Dna, intensity: f32) -> Dna {
    let mut rng = thread_rng();
    let mut nd = dna.clone();
    let mut_factor = (rng.gen::<f32>() - 0.5f32) * intensity;
    if rng.gen_bool((0.10f64 * (intensity as f64 / 3.0f64)).min(0.5f64)) {
        let i = rng.gen_range(0..64); 
        nd.b_th[i] = rng.gen_range(-0.8f32..0.3f32); 
        nd.b_wt[i] = rng.gen_range(0.0f32..1.5f32);
    } else {
        let i = rng.gen_range(0..64); if rng.gen_bool(0.5) { nd.b_th[i] += mut_factor; } else { nd.b_wt[i] += mut_factor; }
        let j = rng.gen_range(0..64); if rng.gen_bool(0.5) { nd.s_th[j] += mut_factor; } else { nd.s_wt[j] += mut_factor; }
    }
    match rng.gen_range(0..7) {
        0 => nd.buy_entry = (nd.buy_entry + mut_factor).max(1.0f32),
        1 => nd.sell_entry = (nd.sell_entry + mut_factor).max(1.0f32),
        2 => nd.buy_lev_mult = (nd.buy_lev_mult + mut_factor).max(0.1f32),
        3 => nd.sell_lev_mult = (nd.sell_lev_mult + mut_factor).max(0.1f32),
        4 => nd.cap_long = (nd.cap_long + mut_factor * 2.0f32).clamp(1.0f32, 5.0f32),
        5 => nd.cap_short = (nd.cap_short + mut_factor * 2.0f32).clamp(1.0f32, 5.0f32),
        6 => nd.lim_off = (nd.lim_off + (mut_factor / 1000.0f32)).max(0.00001f32),
        _ => {}
    }
    nd
}

fn ema_vec(data: &[f64], period: usize) -> Vec<f64> {
    let k = 2.0f64 / (period as f64 + 1.0f64);
    let mut out = vec![data[0]; data.len()];
    for i in 1..data.len() { out[i] = data[i] * k + out[i-1] * (1.0f64 - k); }
    out
}

fn sma_vec(data: &[f64], win: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; data.len()];
    for i in win-1..data.len() { out[i] = data[i-win+1..=i].iter().sum::<f64>() / win as f64; }
    out
}

fn create_real_candles() -> Vec<gpu_main::GpuCandle> {
    let eth_file = "../../data/ETH_USDT_pool.csv";
    let er = csv::Reader::from_path(eth_file);
    let mut gc = vec![];
    if let Ok(mut reader) = er {
        let mut closes: Vec<f64> = vec![]; let mut highs: Vec<f64> = vec![]; let mut lows: Vec<f64> = vec![];
        for r in reader.records() { if let Ok(rec) = r {
            closes.push(rec[4].parse::<f64>().unwrap_or(0.0));
            highs.push(rec[2].parse::<f64>().unwrap_or(0.0));
            lows.push(rec[3].parse::<f64>().unwrap_or(0.0));
        }}
        let n = closes.len();
        if n < 1000 { return gc; }

        let mut tr = vec![0.0f64; n]; tr[0] = highs[0]-lows[0];
        for i in 1..n { tr[i] = (highs[i]-lows[i]).max((highs[i]-closes[i-1]).abs()).max((lows[i]-closes[i-1]).abs()); }
        let mut atr_v = vec![tr[0]; n];
        for i in 1..n { atr_v[i] = atr_v[i-1] * 13.0/14.0 + tr[i]/14.0; }
        
        let mut avg_up = vec![0.0f64; n]; let mut avg_dn = vec![0.0f64; n];
        for i in 1..14 { let d = closes[i]-closes[i-1]; if d > 0.0 {avg_up[13] += d} else {avg_dn[13] += -d;}}
        avg_up[13]/=14.0; avg_dn[13]/=14.0;
        for i in 14..n { let d = closes[i]-closes[i-1]; let u = if d>0.0 {d} else {0.0}; let dd = if d<0.0 {-d} else {0.0}; avg_up[i] = (avg_up[i-1]*13.0+u)/14.0; avg_dn[i] = (avg_dn[i-1]*13.0+dd)/14.0; }
        let rsi_v: Vec<f64> = (0..n).map(|i| if avg_dn[i]<1e-9 {100.0} else {100.0-100.0/(1.0+avg_up[i]/avg_dn[i])}).collect();

        let ema8_v = ema_vec(&closes, 8);
        let e12 = ema_vec(&closes, 12); let e26 = ema_vec(&closes, 26);
        let macd_line: Vec<f64> = (0..n).map(|i| e12[i] - e26[i]).collect();
        let macd_sig_v = ema_vec(&macd_line, 9);
        let ma_slow_v = ema_vec(&closes, 50);
        let sma200_v = sma_vec(&closes, 200);
        
        let mut sma_z = vec![0.0f32; n]; let mut std_z = vec![1e-9f32; n];
        let mut sum = 0.0f64; let mut sq_sum = 0.0f64;
        for i in 0..500 { sum += closes[i]; sq_sum += closes[i].powi(2); }
        for i in 500..n {
            sum = sum - closes[i-500] + closes[i]; sq_sum = sq_sum - closes[i-500].powi(2) + closes[i].powi(2);
            let s = sum / 500.0; let v = (sq_sum / 500.0 - s.powi(2)).max(0.0);
            sma_z[i]=s as f32; std_z[i]=v.sqrt().max(1e-9) as f32;
        }
        
        for i in 0..n {
            let mut features = [[0.0f32; 4]; 16];
            let mut f_flat = [0.0f32; 64];
            let price = closes[i] as f32; let atr = (atr_v[i] as f32) + 1e-9;
            f_flat[0] = ((rsi_v[i] as f32 - 50.0)/50.0).clamp(-1.0, 1.0);
            f_flat[1] = (price - sma_z[i]) / (std_z[i]*3.0 + 1e-9);
            f_flat[2] = (price - ma_slow_v[i] as f32) / (ma_slow_v[i] as f32 * 0.05 + 1e-9);
            f_flat[4] = (macd_line[i] as f32 - macd_sig_v[i] as f32) / atr;
            f_flat[16] = (price - ema8_v[i] as f32) / atr;
            f_flat[17] = (price - sma200_v[i] as f32) / (sma200_v[i] as f32 * 0.05 + 1e-9);
            for j in 0..64 { features[j/4][j%4] = f_flat[j].clamp(-1.0, 1.0); }
            gc.push(gpu_main::GpuCandle { features, close: price, high: highs[i] as f32, low: lows[i] as f32, pad: 0.0 });
        }
    }
    gc
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cp = "../currentchampino_neural.json";
    let cp4y = "../currentchampionOn4years_neural.json";
    
    println!("🧱 Initializing 2.1M candle dataset (CPU)...");
    let full_candles = create_real_candles();
    println!("🔌 Booting GPU Engine...");
    const POP: usize = 150;
    const TRAIN_WIN: usize = 130_000;
    
    // Load files
    let bd = match fs::read_to_string(cp) { Ok(s) => serde_json::from_str(&s).unwrap_or(Dna::random()), Err(_) => Dna::random() };
    let mut champ_4y = match fs::read_to_string(cp4y) { Ok(s) => serde_json::from_str(&s).unwrap_or(bd.clone()), Err(_) => bd.clone() };
    
    let gpu = pollster::block_on(gpu_main::GpuState::new(&full_candles, POP));
    
    println!("🔍 Initial 4-Year Validation of loaded champion...");
    let mut state: Option<Vec<gpu_main::GpuResult>> = None;
    let chunk_size = 500_000u32;
    let val_start = 2000u32;
    let val_end = full_candles.len() as u32;
    for start in (val_start..val_end).step_by(chunk_size as usize) {
        let end = (start + chunk_size).min(val_end);
        let res = pollster::block_on(gpu.evaluate(&[gpu_main::NeuralGpuDna::from(&champ_4y)], start, end, state.as_deref()));
        state = Some(res);
        thread::sleep(Duration::from_millis(15));
    }
    let r_init = state.unwrap()[0];
    let mut history_best = if r_init.equity <= 0.1 || r_init.trades < 20 { -1e18 } else { (r_init.equity as f64).ln() * (1.0 - r_init.max_dd as f64).powf(1.5) };
    println!("🏠 Current 4-Year Best Score: {:.4} (Init)", history_best);

    let mut history_champs: Vec<Dna> = vec![champ_4y.clone()];
    let mut current_pop = vec![bd.clone(), champ_4y.clone()];
    while current_pop.len() < POP { current_pop.push(Dna::random()); }
    
    let mut rng = thread_rng();
    let (mut train_start, mut train_end) = (0u32, 0u32);

    for gen in 0.. {
        let t0 = Instant::now();
        if gen % 50 == 0 {
            let max_s = (full_candles.len() - TRAIN_WIN - 500) as u32;
            train_start = rng.gen_range(500..max_s);
            train_end = train_start + TRAIN_WIN as u32;
            println!("🔄 New Window: {} - {}", train_start, train_end);
        }

        let gpu_dnas: Vec<gpu_main::NeuralGpuDna> = current_pop.iter().map(|d| gpu_main::NeuralGpuDna::from(d)).collect();
        let results = pollster::block_on(gpu.evaluate(&gpu_dnas, train_start, train_end, None));
        
        let mut scored: Vec<(f64, Dna, gpu_main::GpuResult)> = current_pop.iter().zip(results.iter()).map(|(d, r)| {
            let eq = r.equity as f64; let dd = r.max_dd as f64;
            let fit = if eq <= 0.2 || r.trades < 5 { -1e18 } else { eq.ln() * (1.0 - dd).powf(1.5) };
            (fit, d.clone(), *r)
        }).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        // Validate every 50 generations as requested
        if gen > 0 && gen % 50 == 0 {
            println!("\n🔍 50-Gen 4-Year Validation...");
            let mut val_state: Option<Vec<gpu_main::GpuResult>> = None;
            for start in (val_start..val_end).step_by(chunk_size as usize) {
                let end = (start + chunk_size).min(val_end);
                let res = pollster::block_on(gpu.evaluate(&[gpu_main::NeuralGpuDna::from(&scored[0].1)], start, end, val_state.as_deref()));
                val_state = Some(res);
                thread::sleep(Duration::from_millis(15));
            }
            
            let r = val_state.unwrap()[0];
            let fit = if r.equity <= 0.1 || r.trades < 20 { -1e18 } else { (r.equity as f64).ln() * (1.0 - r.max_dd as f64).powf(1.5) };
            if fit > history_best {
                history_best = fit;
                champ_4y = scored[0].1.clone();
                history_champs.push(champ_4y.clone());
                if history_champs.len() > 10 { history_champs.remove(0); }
                let _ = fs::write(cp4y, serde_json::to_string_pretty(&scored[0].1).expect("JSON err"));
                println!("🌟 NEW CHAMP! Fit: {:.4} | Bal: ${:.2e} | DD: {:.1}%", fit, r.equity, r.max_dd * 100.0);
            } else { 
                println!("➖ Val Fit: {:.4} (Best: {:.4})", fit, history_best); 
            }
        }

        let elapsed = t0.elapsed().as_secs_f32();
        if gen % 5 == 0 { println!("Gen {:>5} | Fit: {:>7.4} | Bal: ${:>8.1e} | Tr: {:>3} | {:.2}s/g", gen, scored[0].0, scored[0].2.equity, scored[0].2.trades, elapsed); }

        let mut next = vec![];
        
        // 1. Current Champion & Elite Tribe: Top 15 bots. Each gets 5 mutated children. (15 + 75 = 90)
        for i in 0..15 {
            let parent = &scored[i].1;
            next.push(parent.clone());
            for _ in 0..5 {
                next.push(mutate_dna(parent, (i as f32 + 1.0) * 0.1));
            }
        }

        // 2. Legacy Guardian: Always include the best 4Y bot known from disc.
        next.push(champ_4y.clone());
        for _ in 0..4 {
            next.push(mutate_dna(&champ_4y, 0.3));
        }

        // 3. History Lane: Past 4Y champs. 
        for i in 0..history_champs.len() {
            let champ = &history_champs[i];
            next.push(champ.clone());
            for _ in 0..3 {
                next.push(mutate_dna(champ, 0.5));
            }
        }

        // 4. Synergetic Crossover & Innovation
        while next.len() < POP - 5 {
             let p1 = &scored[rng.gen_range(0..15)].1;
             let p2 = &scored[rng.gen_range(0..15)].1;
             next.push(Dna::crossover(p1, p2));
        }
        while next.len() < POP {
            next.push(Dna::random());
        }

        current_pop = next;
        current_pop.truncate(POP);
        
        // Final safety check: Always keep the 4Y best at Slot 0 if not present
        if !current_pop.iter().any(|d| d.buy_entry == champ_4y.buy_entry && d.sell_entry == champ_4y.sell_entry) {
            current_pop[0] = champ_4y.clone();
        }
        
        let _ = File::create(cp).and_then(|f| { serde_json::to_writer_pretty(f, &scored[0].1).ok(); Ok(()) });
    }
}
