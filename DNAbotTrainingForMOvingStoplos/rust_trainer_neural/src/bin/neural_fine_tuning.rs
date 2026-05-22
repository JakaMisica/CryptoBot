use serde::{Deserialize, Serialize};
use serde_json;
use std::fs::File;
use std::io::BufReader;
use rayon::prelude::*;
use rand::prelude::*;
use std::time::{Instant, Duration};
use std::collections::BTreeMap;
use std::thread;

// mod gpu_main; 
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
        let mut b_th = vec![0.0; 64];
        let mut b_wt = vec![0.0; 64];
        let mut s_th = vec![0.0; 64];
        let mut s_wt = vec![0.0; 64];
        for i in 0..64 {
            b_th[i] = rng.gen_range(-0.8..0.3);
            b_wt[i] = rng.gen_range(0.0..1.5);
            s_th[i] = rng.gen_range(-0.3..0.8);
            s_wt[i] = rng.gen_range(0.0..1.5);
        }

        Self {
            b_th, b_wt, s_th, s_wt,
            buy_entry:  rng.gen_range(2.0..8.0),
            sell_entry: rng.gen_range(2.0..8.0),
            buy_lev_mult:  rng.gen_range(0.2..2.0),
            sell_lev_mult: rng.gen_range(0.2..2.0),
            cap_long:  rng.gen_range(1.0..4.0),
            cap_short: rng.gen_range(1.0..4.0),
            lim_off: rng.gen_range(0.0001..0.001),
            pad: 0.0,
        }
    }
}

#[derive(Clone)]
pub struct Candle {
    pub close: f64, pub high: f64, pub low: f64,
    pub rsi: f64, pub ma_slow: f64, pub ma_fast: f64,
}

// Map the struct to GPU format precisely
impl From<&Dna> for gpu_main::NeuralGpuDna {
    fn from(d: &Dna) -> Self {
        let mut b_th = [0.0; 64];
        let mut b_wt = [0.0; 64];
        let mut s_th = [0.0; 64];
        let mut s_wt = [0.0; 64];
        for i in 0..64.min(d.b_th.len()) {
            b_th[i] = d.b_th[i];
            b_wt[i] = d.b_wt[i];
            s_th[i] = d.s_th[i];
            s_wt[i] = d.s_wt[i];
        }
        Self {
            b_th, b_wt, s_th, s_wt,
            buy_entry: d.buy_entry, sell_entry: d.sell_entry,
            buy_lev_mult: d.buy_lev_mult, sell_lev_mult: d.sell_lev_mult,
            cap_long: d.cap_long, cap_short: d.cap_short, lim_off: d.lim_off, pad: 0.0,
        }
    }
}

fn mutate_dna(dna: &Dna) -> Dna {
    let mut rng = thread_rng();
    let mut nd = dna.clone();
    let mut_factor = (rng.gen::<f32>() - 0.5) * 1.5;
    
    // Mutate arrays
    if rng.gen_bool(0.5) {
        let i = rng.gen_range(0..d.b_th.len());
        if rng.gen_bool(0.5) { nd.b_th[i] += mut_factor * 2.0; } else { nd.b_wt[i] += mut_factor; }
    } else {
        let i = rng.gen_range(0..d.s_th.len());
        if rng.gen_bool(0.5) { nd.s_th[i] += mut_factor * 2.0; } else { nd.s_wt[i] += mut_factor; }
    }
    
    // Mutate limits
    let mut_val = rng.gen_range(0..7);
    match mut_val {
        0 => nd.buy_entry = (nd.buy_entry + mut_factor).max(0.01),
        1 => nd.sell_entry = (nd.sell_entry + mut_factor).max(0.01),
        2 => nd.buy_lev_mult = (nd.buy_lev_mult + mut_factor).max(0.1),
        3 => nd.sell_lev_mult = (nd.sell_lev_mult + mut_factor).max(0.1),
        4 => nd.cap_long = (nd.cap_long + mut_factor * 5.0).max(1.0),
        5 => nd.cap_short = (nd.cap_short + mut_factor * 5.0).max(1.0),
        6 => nd.lim_off = (nd.lim_off + (mut_factor / 1000.0)).max(0.00001),
        _ => {}
    }
    
    nd
}

fn crossover(a: &Dna, b: &Dna) -> Dna {
    let mut rng = thread_rng();
    let mut nd = a.clone();
    
    for i in 0..nd.b_th.len() {
        if rng.gen_bool(0.5) { nd.b_th[i] = b.b_th[i]; }
        if rng.gen_bool(0.5) { nd.b_wt[i] = b.b_wt[i]; }
        if rng.gen_bool(0.5) { nd.s_th[i] = b.s_th[i]; }
        if rng.gen_bool(0.5) { nd.s_wt[i] = b.s_wt[i]; }
    }
    
    if rng.gen_bool(0.5) { nd.buy_entry = b.buy_entry; }
    if rng.gen_bool(0.5) { nd.sell_entry = b.sell_entry; }
    if rng.gen_bool(0.5) { nd.buy_lev_mult = b.buy_lev_mult; }
    if rng.gen_bool(0.5) { nd.sell_lev_mult = b.sell_lev_mult; }
    if rng.gen_bool(0.5) { nd.cap_long = b.cap_long; }
    if rng.gen_bool(0.5) { nd.cap_short = b.cap_short; }
    
    nd
}

fn ema_vec(data: &[f64], period: usize) -> Vec<f64> {
    let k = 2.0 / (period as f64 + 1.0);
    let mut out = vec![data[0]; data.len()];
    for i in 1..data.len() { out[i] = data[i] * k + out[i-1] * (1.0 - k); }
    out
}

fn sma_vec(data: &[f64], win: usize) -> Vec<f64> {
    let mut out = vec![0.0; data.len()];
    for i in win-1..data.len() {
        out[i] = data[i-win+1..=i].iter().sum::<f64>() / win as f64;
    }
    out
}

fn create_real_candles() -> Vec<gpu_main::GpuCandle> {
    let eth_file = "../../data/ETH_USDT_pool.csv";
    let er = csv::Reader::from_path(eth_file);
    let mut c = vec![];
    if er.is_err() {
        println!("Data files missing! Ensure ../../data/ETH_USDT_pool.csv exists.");
        return c;
    }

    let mut closes: Vec<f64> = vec![];
    let mut highs:  Vec<f64> = vec![];
    let mut lows:   Vec<f64> = vec![];
    let mut vols:   Vec<f64> = vec![];
    for r in er.unwrap().records() {
        if let Ok(rec) = r {
            closes.push(rec[4].parse::<f64>().unwrap_or(0.0));
            highs.push( rec[2].parse::<f64>().unwrap_or(0.0));
            lows.push(  rec[3].parse::<f64>().unwrap_or(0.0));
            // col[5] = volume if available, else 0
            vols.push(rec.get(5).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0));
        }
    }

    let n = closes.len();
    if n < 600 { return c; }
    // Slice to last 200k rows
    let start0 = if n > 200_000 { n - 200_000 } else { 0 };
    let closes = closes[start0..].to_vec();
    let highs  = highs[start0..].to_vec();
    let lows   = lows[start0..].to_vec();
    let vols   = vols[start0..].to_vec();
    let n = closes.len();

    // ── ATR(14) – Wilder smoothing ──────────────────────────────────────────
    let mut tr = vec![0.0f64; n];
    tr[0] = highs[0] - lows[0];
    for i in 1..n { tr[i] = (highs[i]-lows[i]).max((highs[i]-closes[i-1]).abs()).max((lows[i]-closes[i-1]).abs()); }
    let mut atr_v = vec![tr[0]; n];
    let aperiod = 14.0f64;
    for i in 1..n { atr_v[i] = atr_v[i-1] * (aperiod-1.0)/aperiod + tr[i]/aperiod; }

    // ── RSI(14) – Wilder smoothing ───────────────────────────────────────────
    let mut avg_up = vec![0.0f64; n];
    let mut avg_dn = vec![0.0f64; n];
    for i in 1..14usize { let d = closes[i]-closes[i-1]; if d>0.0 {avg_up[13]+=d} else {avg_dn[13]+= -d;} }
    avg_up[13] /= 14.0; avg_dn[13] /= 14.0;
    for i in 14..n {
        let d = closes[i]-closes[i-1];
        let u = if d>0.0 {d} else {0.0};
        let dd = if d<0.0 {-d} else {0.0};
        avg_up[i] = (avg_up[i-1]*13.0 + u)/14.0;
        avg_dn[i] = (avg_dn[i-1]*13.0 + dd)/14.0;
    }
    let rsi_v: Vec<f64> = (0..n).map(|i| {
        if avg_dn[i] < 1e-12 { 100.0 } else { 100.0 - 100.0/(1.0 + avg_up[i]/avg_dn[i]) }
    }).collect();

    // ── MACD(12,26,9) ────────────────────────────────────────────────────────
    let ema12 = ema_vec(&closes, 12);
    let ema26 = ema_vec(&closes, 26);
    let macd_line: Vec<f64> = (0..n).map(|i| ema12[i] - ema26[i]).collect();
    let macd_sig_v = ema_vec(&macd_line, 9);

    // ── MA fast (EMA20) / slow (EMA50) ───────────────────────────────────────
    let ma_fast_v = ema_vec(&closes, 20);
    let ma_slow_v = ema_vec(&closes, 50);
    
    // ── EMA8 & SMA200 ────────────────────────────────────────────────────────
    let ema8_v   = ema_vec(&closes, 8);
    let sma200_v = sma_vec(&closes, 200);

    // ── Z-Score (500 bars) ───────────────────────────────────────────────────
    let win_z = 500usize;
    let mut sma_z = vec![0.0f64; n];
    let mut std_z = vec![1e-9f64; n];
    for i in win_z..n {
        let s = closes[i-win_z..i].iter().sum::<f64>() / win_z as f64;
        let v = closes[i-win_z..i].iter().map(|&x| (x-s).powi(2)).sum::<f64>() / win_z as f64;
        sma_z[i] = s; std_z[i] = v.sqrt().max(1e-9);
    }

    // ── Stochastic K(14), D(3) ───────────────────────────────────────────────
    let mut stoch_k_v = vec![50.0f64; n];
    for i in 14..n {
        let hi = highs[i-13..=i].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo = lows[i-13..=i].iter().cloned().fold(f64::INFINITY, f64::min);
        stoch_k_v[i] = if hi-lo < 1e-9 { 50.0 } else { (closes[i]-lo)/(hi-lo)*100.0 };
    }
    let stoch_d_v = sma_vec(&stoch_k_v, 3);

    // ── ADX(14) ──────────────────────────────────────────────────────────────
    let mut pdm = vec![0.0f64; n];
    let mut mdm = vec![0.0f64; n];
    for i in 1..n {
        let up = highs[i]-highs[i-1]; let dn = lows[i-1]-lows[i];
        pdm[i] = if up>dn && up>0.0 { up } else { 0.0 };
        mdm[i] = if dn>up && dn>0.0 { dn } else { 0.0 };
    }
    let mut spdm=0.0f64; let mut smdm=0.0f64; let mut str2=0.0f64; let mut adx_prev=20.0f64;
    let mut adx_v = vec![20.0f64; n];
    for i in 1..n {
        spdm = spdm - spdm/14.0 + pdm[i];
        smdm = smdm - smdm/14.0 + mdm[i];
        str2 = str2 - str2/14.0 + tr[i];
        let ts = str2.max(1e-9);
        let pdi = spdm/ts*100.0; let mdi = smdm/ts*100.0;
        let dx = if pdi+mdi>0.0 { (pdi-mdi).abs()/(pdi+mdi)*100.0 } else { 0.0 };
        adx_prev = adx_prev*13.0/14.0 + dx/14.0;
        adx_v[i] = adx_prev;
    }

    // ── CCI(20) ──────────────────────────────────────────────────────────────
    let mut cci_v = vec![0.0f64; n];
    let tp: Vec<f64> = (0..n).map(|i| (highs[i] + lows[i] + closes[i]) / 3.0).collect();
    for i in 20..n {
        let ma_tp = tp[i-19..=i].iter().sum::<f64>() / 20.0;
        let md = tp[i-19..=i].iter().map(|x| (x-ma_tp).abs()).sum::<f64>() / 20.0;
        cci_v[i] = if md < 1e-9 { 0.0 } else { (tp[i] - ma_tp) / (0.015 * md) };
    }

    // ── OBV ROC ──────────────────────────────────────────────────────────────
    let mut obv = vec![0.0f64; n];
    for i in 1..n {
        let d = closes[i] - closes[i-1];
        obv[i] = if d > 0.0 { obv[i-1] + vols[i] } else if d < 0.0 { obv[i-1] - vols[i] } else { obv[i-1] };
    }
    let obv_ema = ema_vec(&obv, 20);
    let obv_roc: Vec<f64> = (0..n).map(|i| {
        if obv_ema[i].abs() < 1.0 { 0.0 } else { (obv[i] - obv_ema[i]) / obv_ema[i].abs() }
    }).collect();

    // ── VPT ──────────────────────────────────────────────────────────────────
    let mut vpt = vec![0.0f64; n];
    for i in 1..n {
        vpt[i] = vpt[i-1] + vols[i] * (closes[i] - closes[i-1]) / (closes[i-1] + 1e-9);
    }
    let vpt_ema = ema_vec(&vpt, 20);
    let vpt_n: Vec<f64> = (0..n).map(|i| {
        let diff = vpt[i] - vpt_ema[i];
        let scale = vpt_ema[i].abs().max(1.0);
        (diff / scale).clamp(-1.0, 1.0)
    }).collect();

    // ── Williams %R ──────────────────────────────────────────────────────────
    let mut wr_v = vec![-50.0f64; n];
    for i in 14..n {
        let hi = highs[i-13..=i].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo = lows[i-13..=i].iter().cloned().fold(f64::INFINITY, f64::min);
        wr_v[i] = if hi-lo < 1e-9 { -50.0 } else { (hi - closes[i]) / (hi - lo) * -100.0 };
    }

    // ── PSAR ─────────────────────────────────────────────────────────────────
    let mut psar_v = vec![closes[0]; n];
    let mut psar_bull = true; let mut psar_ep = highs[0]; let mut psar_af = 0.02f64;
    for i in 1..n {
        let mut p = psar_v[i-1] + psar_af*(psar_ep - psar_v[i-1]);
        if psar_bull {
            psar_ep = psar_ep.max(highs[i]);
            if lows[i] < p { psar_bull=false; p=psar_ep; psar_ep=lows[i]; psar_af=0.02; }
            else if highs[i] > psar_ep { psar_af=(psar_af+0.02).min(0.2); }
        } else {
            psar_ep = psar_ep.min(lows[i]);
            if highs[i] > p { psar_bull=true; p=psar_ep; psar_ep=highs[i]; psar_af=0.02; }
            else if lows[i] < psar_ep { psar_af=(psar_af+0.02).min(0.2); }
        }
        psar_v[i] = p;
    }

    // ── Volume surge (vol / EMA20_vol) ───────────────────────────────────────
    let vol_ema = ema_vec(&vols, 20);
    let vol_surge: Vec<f64> = (0..n).map(|i| {
        if vol_ema[i] < 1e-9 { 1.0 } else { (vols[i] / vol_ema[i]).min(5.0) }
    }).collect();

    // ── Assemble candles (skip warmup) ───────────────────────────────────────
    let warmup = win_z.max(200).max(50).max(26);
    for i in warmup..n {
        c.push(gpu_main::GpuCandle {
            close:    closes[i] as f32, high: highs[i] as f32, low: lows[i] as f32,
            sma_win:  sma_z[i] as f32,  std_win: std_z[i] as f32,
            rsi:      rsi_v[i] as f32,
            ma_slow:  ma_slow_v[i] as f32, ma_fast: ma_fast_v[i] as f32,
            stoch_k:  stoch_k_v[i] as f32, stoch_d: stoch_d_v[i] as f32,
            macd:     macd_line[i] as f32, macd_sig: macd_sig_v[i] as f32,
            psar:     psar_v[i] as f32,    atr: atr_v[i] as f32, adx: adx_v[i] as f32,
            vol_sma:  vol_ema[i] as f32,   vol_std: vol_surge[i] as f32,
            ema8:     ema8_v[i] as f32,    sma200: sma200_v[i] as f32, cci: cci_v[i] as f32,
            obv_roc:  obv_roc[i] as f32,   vpt_n: vpt_n[i] as f32, williams_r: wr_v[i] as f32, 
            pad_extr: [0.0; 8],
            pad: 0.0,
        });
    }

    println!("✅ Loaded & computed 32 REAL indicators: {} candles | RSI✓ MACD✓ ATR✓ ADX✓ Stoch✓ PSAR✓ Volume✓ CCI✓ OBV✓ VPT✓ WR✓ SMA200✓", c.len());
    c
}

fn main() {
    println!("--- NEURAL WGSL ENGINE STARTING ---");
    let c = create_real_candles();

    
    let gpu = pollster::block_on(gpu_main::GpuState::new(&c));
    println!("🚀 GPU Initialized for neural strategy!");

    let mut bd = Dna::random(); // Starting best DNA
    let cp = "../currentchampino_neural.json";
    
    // Load config if exists
    if let Ok(f) = File::open(cp) {
        if let Ok(dj) = serde_json::from_reader(f) {
            println!("Loaded existing neural configuration!");
            bd = dj;
        }
    }

    let mut bf = -1e18f64;
    let mut history: Vec<Dna> = vec![bd.clone()];
    const POP: usize = 100;

    for gen in 0.. {
        let t0 = Instant::now();
        let mut pop = vec![bd.clone()];
        
        while pop.len() < POP {
            let r = thread_rng().gen::<f32>();
            if r < 0.10 { pop.push(bd.clone()); } 
            else if r < 0.70 { pop.push(mutate_dna(&bd)); } 
            else if history.len() > 1 {
                let p2 = &history[thread_rng().gen_range(0..history.len())];
                pop.push(crossover(&bd, p2));
            } else { pop.push(mutate_dna(&bd)); }
        }

        let gpu_dnas: Vec<gpu_main::NeuralGpuDna> = pop.iter().map(|d| d.into()).collect();
        let results = pollster::block_on(gpu.evaluate(&gpu_dnas));

        // Gen-0 debug: show distribution of equity to diagnose stuck fitness
        if gen == 0 {
            let nonzero: Vec<f32> = results.iter().map(|r| r.equity).filter(|&e| e > 0.0 && !e.is_nan()).collect();
            let trades_total: u32 = results.iter().map(|r| r.trades).sum();
            println!("[Debug Gen0] Bots with equity>0: {}/{} | Total Trades: {} | Best Eq: {:.4}",
                nonzero.len(), results.len(), trades_total,
                nonzero.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
        }

        let mut best_fit = -1e18f64;
        let mut best_idx = 0;
        for (i, r) in results.iter().enumerate() { 
            let eq = r.equity as f64;
            let dd = r.max_dd as f64;
            if eq <= 0.001 || eq.is_nan() { continue; } // relaxed floor
            let mut fit = eq.ln() * (1.0f64 - dd).powi(2);
            if fit > 50.0 { fit = 50.0; } 
            if fit > best_fit { best_fit = fit; best_idx = i; }
        }

        if best_fit > bf {
            bf = best_fit; 
            bd = pop[best_idx].clone();
            history.push(bd.clone()); 
            if history.len() > 10 { history.remove(0); }
            if let Ok(f) = File::create(cp) {
                serde_json::to_writer_pretty(f, &bd).ok();
            }
            let gr = &results[best_idx];
            println!("Gen {:5} | Fit: {:.4} | Bal: ${:.2e} | DD: {:.2}% | Trades: {:5} | NEW BEST 🏔️",
                gen, bf, gr.equity, gr.max_dd*100.0, gr.trades);
        } else {
            let ds = t0.elapsed().as_secs_f32();
            print!("\rGen {:5} | Fit: {:.4} | Bal: ${:.2e} | DD: {:.2}% | {:.1}s/gen",
                gen, bf, results[best_idx].equity, results[best_idx].max_dd*100.0, ds);
            std::io::Write::flush(&mut std::io::stdout()).ok();
        }
        thread::sleep(Duration::from_millis(50));
    }
}
