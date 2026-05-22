use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dna16 {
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dna64 {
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

fn main() {
    let source = "../currentchampino_neural_240x_dd22 copy.json";
    let target = "../currentchampino_neural.json";

    println!("Migrating {} to 64-GENE {}...", source, target);

    let f = File::open(source).expect("Failed to open source");
    let old: Dna16 = serde_json::from_reader(BufReader::new(f)).expect("Failed to parse 16-gene DNA");

    let mut b_th = vec![0.0; 64];
    let mut b_wt = vec![0.0; 64];
    let mut s_th = vec![0.0; 64];
    let mut s_wt = vec![0.0; 64];

    for i in 0..16.min(old.b_th.len()) {
        b_th[i] = old.b_th[i];
        b_wt[i] = old.b_wt[i];
        s_th[i] = old.s_th[i];
        s_wt[i] = old.s_wt[i];
    }

    let new_dna = Dna64 {
        b_th, b_wt, s_th, s_wt,
        buy_entry: old.buy_entry,
        sell_entry: old.sell_entry,
        buy_lev_mult: old.buy_lev_mult,
        sell_lev_mult: old.sell_lev_mult,
        cap_long: old.cap_long,
        cap_short: old.cap_short,
        lim_off: old.lim_off,
        pad: 0.0,
    };

    let out = File::create(target).expect("Failed to create target");
    serde_json::to_writer_pretty(out, &new_dna).expect("Failed to write migrated DNA");

    println!("✅ 64-Gene Migration complete (using Vec)!");
}
