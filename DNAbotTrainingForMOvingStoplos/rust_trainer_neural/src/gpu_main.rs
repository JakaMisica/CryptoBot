use wgpu::util::DeviceExt;
use bytemuck::{Zeroable, Pod};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuCandle {
    pub features: [[f32; 4]; 16],
    pub close: f32,
    pub high: f32,
    pub low: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuResult {
    pub equity: f32,
    pub peak: f32,
    pub max_dd: f32,
    pub pos: i32,
    pub ent_p: f32,
    pub active_lev: f32,
    pub pending_sig: i32,
    pub pending_p: f32,
    pub targ_lev: f32,
    pub trades: u32,
    pub pad1: u32,
    pub pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NeuralGpuDna {
    pub b_th: [[f32; 4]; 16],
    pub b_wt: [[f32; 4]; 16],
    pub s_th: [[f32; 4]; 16],
    pub s_wt: [[f32; 4]; 16],
    pub buy_entry: f32,
    pub sell_entry: f32,
    pub buy_lev_mult: f32,
    pub sell_lev_mult: f32,
    pub cap_long: f32,
    pub cap_short: f32,
    pub lim_off: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuParams {
    pub start: u32,
    pub end: u32,
    pub bot_count: u32,
    pub pad: u32,
}

const SHADER: &str = r#"
struct GpuParams {
    start: u32,
    end: u32,
    bot_count: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> dns_mem: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cnd_mem: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> res_mem: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: GpuParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id_vec: vec3<u32>) {
    let b_idx = id_vec.x;
    if (b_idx >= params.bot_count) { return; }

    // Memory layout index calculation (DNA=66 vec4s, Candle=17 vec4s, Result=3 vec4s)
    let d_ptr = b_idx * 66u;
    let r_ptr = b_idx * 3u;
    
    // Load state from flat memory
    let r0 = res_mem[r_ptr];
    let r1 = res_mem[r_ptr + 1u];
    let r2 = res_mem[r_ptr + 2u];
    
    var equity: f32 = r0.x;
    var peak: f32 = r0.y;
    var max_dd: f32 = r0.z;
    var pos: i32 = bitcast<i32>(r0.w);
    
    var ent_p: f32 = r1.x;
    var active_lev: f32 = r1.y;
    var pending_sig: i32 = bitcast<i32>(r1.z);
    var pending_p: f32 = r1.w;
    
    var targ_lev: f32 = r2.x;
    var trades: u32 = bitcast<u32>(r2.y);

    if (equity <= 0.0001) {
        equity = 1.0; peak = 1.0; max_dd = 0.0;
        pos = 0; ent_p = 0.0; active_lev = 0.0;
        pending_sig = 0; pending_p = 0.0; targ_lev = 0.0;
        trades = 0u;
    }

    // Load DNA logic constants
    let d64 = dns_mem[d_ptr + 64u];
    let d65 = dns_mem[d_ptr + 65u];
    let dna_buy_e = d64.x;
    let dna_sell_e = d64.y;
    let dna_buy_lm = d64.z;
    let dna_sell_lm = d64.w;
    let dna_cap_l = d65.x;
    let dna_cap_s = d65.y;
    let dna_off = d65.z;

    let fee_limit: f32 = 0.00025;
    let fee_market: f32 = 0.0006;

    for (var i: u32 = params.start; i < params.end; i = i + 1u) {
        let c_ptr = i * 17u;
        let ohlc = cnd_mem[c_ptr + 16u];
        let price = ohlc.x;
        
        var b_score: f32 = 0.0; var s_score: f32 = 0.0;
        
        // Fully unrolled SIMD scoring - guaranteed compatible with all drivers
        for (var k = 0u; k < 16u; k = k + 1u) {
            let feat = cnd_mem[c_ptr + k];
            let bt = dns_mem[d_ptr + k];
            let bw = dns_mem[d_ptr + 16u + k];
            let st = dns_mem[d_ptr + 32u + k];
            let sw = dns_mem[d_ptr + 48u + k];
            
            b_score += dot(max(bt - feat, vec4<f32>(0.0)), bw);
            s_score += dot(max(feat - st, vec4<f32>(0.0)), sw);
        }

        let net = b_score - s_score;

        if (pos != 0) {
            let worst = select(ohlc.y, ohlc.z, pos == 1); // Correct: LONG uses LOW (z), SHORT uses HIGH (y)
            let pnl = select(1.0 - worst / ent_p, worst / ent_p - 1.0, pos == 1);
            let f_eq = equity * (1.0 + pnl * active_lev);
            
            if (f_eq <= 0.15) { equity = 0.0; max_dd = 1.0; break; }
            peak = max(peak, f_eq); max_dd = max(max_dd, (peak - f_eq) / max(peak, 1e-9));

            var exited = false; var exit_p = 0.0;
            if (pending_sig == -200 && pos == 1 && ohlc.z < pending_p) { exited = true; exit_p = pending_p; }
            else if (pending_sig == 200 && pos == -1 && ohlc.y > pending_p) { exited = true; exit_p = pending_p; }

            if (exited) {
                let p_raw = select(1.0 - exit_p / ent_p, exit_p / ent_p - 1.0, pos == 1);
                equity *= 1.0 + active_lev * (p_raw - fee_limit - fee_market);
                trades++; pos = 0; pending_sig = 0;
            } else {
                pending_sig = 0;
                if (pos == 1) {
                    if (net <= dna_buy_e) { pending_sig = -200; pending_p = price * (1.0 - dna_off); }
                    else {
                        let ideal = min((net - dna_buy_e) * dna_buy_lm, min(dna_cap_l, 5.0));
                        if (ideal > active_lev + 0.5) { pending_sig = 1; pending_p = price * (1.0 - dna_off); targ_lev = ideal; }
                        else if (ideal < active_lev - 0.5 && ideal > 0.0) { pending_sig = -100; pending_p = price * (1.0 + dna_off); targ_lev = ideal; }
                    }
                } else {
                    if (net >= -dna_sell_e) { pending_sig = 200; pending_p = price * (1.0 + dna_off); }
                    else {
                        let ideal = min((abs(net) - dna_sell_e) * dna_sell_lm, min(dna_cap_s, 5.0));
                        if (ideal > active_lev + 0.5) { pending_sig = -1; pending_p = price * (1.0 + dna_off); targ_lev = ideal; }
                        else if (ideal < active_lev - 0.5 && ideal > 0.0) { pending_sig = 100; pending_p = price * (1.0 - dna_off); targ_lev = ideal; }
                    }
                }
            }
        } else {
            peak = max(peak, equity); max_dd = max(max_dd, (peak - equity) / max(peak, 1e-9));
            if (pending_sig == 1 && ohlc.z < pending_p) { pos = 1; ent_p = pending_p; active_lev = targ_lev; equity *= 1.0 - (active_lev * fee_limit); pending_sig = 0; }
            else if (pending_sig == -1 && ohlc.y > pending_p) { pos = -1; ent_p = pending_p; active_lev = targ_lev; equity *= 1.0 - (active_lev * fee_limit); pending_sig = 0; }
            
            if (pos == 0) {
                if (net > dna_buy_e) {
                    let ideal = min((net - dna_buy_e) * dna_buy_lm, min(dna_cap_l, 5.0));
                    if (ideal > 0.1) { pending_sig = 1; pending_p = price * (1.0 - dna_off); targ_lev = ideal; }
                } else if (net < -dna_sell_e) {
                    let ideal = min((abs(net) - dna_sell_e) * dna_sell_lm, min(dna_cap_s, 5.0));
                    if (ideal > 0.1) { pending_sig = -1; pending_p = price * (1.0 + dna_off); targ_lev = ideal; }
                }
            }
        }
    }
    
    // Final equity write-back
    res_mem[r_ptr] = vec4<f32>(equity, peak, max_dd, bitcast<f32>(pos));
    res_mem[r_ptr + 1u] = vec4<f32>(ent_p, active_lev, bitcast<f32>(pending_sig), pending_p);
    res_mem[r_ptr + 2u] = vec4<f32>(targ_lev, bitcast<f32>(trades), 0.0, 0.0);
}
"#;

pub struct GpuState {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: wgpu::ComputePipeline,
    pub dna_buf: wgpu::Buffer,
    pub res_buf: wgpu::Buffer,
    pub candle_buf: wgpu::Buffer,
    pub param_buf: wgpu::Buffer,
    pub staging_buf: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

impl GpuState {
    pub async fn new(candles: &[GpuCandle], max_bots: usize) -> Self {
        let i = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let a = i.request_adapter(&wgpu::RequestAdapterOptions::default()).await.unwrap();
        
        let limits = a.limits();
        
        let (device, queue) = a.request_device(&wgpu::DeviceDescriptor { 
            label: None, 
            required_features: wgpu::Features::empty(), 
            required_limits: limits 
        }, None).await.unwrap();
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ]});
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &sm, entry_point: "main" });
        
        // Use bot count in allocation sizing
        let dna_sz = (max_bots * std::mem::size_of::<NeuralGpuDna>()) as u64;
        let res_sz = (max_bots * std::mem::size_of::<GpuResult>()) as u64;
        let dna_buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: dna_sz, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let res_buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: res_sz, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let candle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(candles), usage: wgpu::BufferUsages::STORAGE });
        let param_buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: res_sz, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dna_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: candle_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: res_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: param_buf.as_entire_binding() }
        ]});

        Self { device, queue, pipeline, dna_buf, res_buf, candle_buf, param_buf, staging_buf, bind_group }
    }

    pub async fn evaluate(&self, dnas: &[NeuralGpuDna], start: u32, end: u32, initial_states: Option<&[GpuResult]>) -> Vec<GpuResult> {
        let n_bots = dnas.len();
        self.queue.write_buffer(&self.dna_buf, 0, bytemuck::cast_slice(dnas));
        if let Some(states) = initial_states {
            self.queue.write_buffer(&self.res_buf, 0, bytemuck::cast_slice(states));
        } else {
            let zeros = vec![0u8; n_bots * std::mem::size_of::<GpuResult>()];
            self.queue.write_buffer(&self.res_buf, 0, &zeros);
        }
        
        let params = GpuParams { start, end, bot_count: n_bots as u32, pad: 0 };
        self.queue.write_buffer(&self.param_buf, 0, bytemuck::cast_slice(&[params]));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &self.bind_group, &[]);
            cpass.dispatch_workgroups((n_bots as f32 / 64.0).ceil() as u32, 1, 1);
        }
        
        let buf_sz = (n_bots * std::mem::size_of::<GpuResult>()) as u64;
        encoder.copy_buffer_to_buffer(&self.res_buf, 0, &self.staging_buf, 0, buf_sz);
        self.queue.submit(Some(encoder.finish()));
        
        let (tx, rx) = std::sync::mpsc::channel();
        self.staging_buf.slice(0..buf_sz).map_async(wgpu::MapMode::Read, move |v| tx.send(v).unwrap());
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        
        let mut results = vec![GpuResult { equity: 0.0, peak: 0.0, max_dd: 0.0, pos: 0, ent_p: 0.0, active_lev: 0.0, pending_sig: 0, pending_p: 0.0, targ_lev: 0.0, trades: 0, pad1: 0, pad2: 0 }; n_bots];
        results.copy_from_slice(bytemuck::cast_slice(&self.staging_buf.slice(0..buf_sz).get_mapped_range()));
        self.staging_buf.unmap();
        results
    }
}
