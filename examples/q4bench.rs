//! q4bench — microbenchmark of the qwen4exp matvec paths on real model
//! tensors: fp32 dequant+dot vs int q8-activation kernels, single-threaded
//! and parallel, big rows and small rows. Run:
//!   cargo run --release --example q4bench -- <model.gguf>

use std::time::Instant;
use tensorhive::gguf::Gguf;
use tensorhive::quant;

fn main() {
    let path = std::env::args().nth(1).expect("usage: q4bench <model.gguf>");
    let g = Gguf::open(std::path::Path::new(&path)).expect("open gguf");

    for name in [
        "output.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.hc_attn_up.weight",
    ] {
        let t = g.tensor(name).expect("tensor");
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let rb = quant::nbytes(t.dtype, cols).unwrap();
        let data = g.tensor_bytes(t).unwrap();
        let total_mb = (rows * rb) as f64 / 1e6;
        println!(
            "{name}: dtype {} rows {rows} cols {cols} row {rb}B total {total_mb:.1}MB (x{} tensors)",
            quant::type_name(t.dtype),
            if name.contains("exps") { "superblock e0 only" } else { "1" }
        );

        // deterministic input
        let x: Vec<f32> = (0..cols).map(|i| ((i * 31 + 7) % 100) as f32 * 0.01 - 0.5).collect();
        let act = quant::quantize_act(&x);
        let bs = quant::block_size(t.dtype).unwrap_or(1).max(1);

        // single-thread fp32
        let rows_test = rows.min(2048);
        let mb = (rows_test * rb) as f64 / 1e6;
        let mut buf = vec![0f32; bs];
        let start = Instant::now();
        let mut acc = 0f32;
        for r in 0..rows_test {
            let row = &data[r * rb..(r + 1) * rb];
            acc += quant::dot_buf(t.dtype, row, &x, &mut buf).unwrap();
        }
        let el = start.elapsed().as_secs_f64();
        println!("  st fp32: {:.1} ms  {:.2} GB/s  (acc {acc:.1})", el * 1e3, mb / 1e3 / el);

        // single-thread int
        let start = Instant::now();
        let mut acc = 0f32;
        for r in 0..rows_test {
            let row = &data[r * rb..(r + 1) * rb];
            acc += quant::dot_q8(t.dtype, row, &act).unwrap_or(0.0);
        }
        let el = start.elapsed().as_secs_f64();
        println!("  st int : {:.1} ms  {:.2} GB/s  (acc {acc:.1})", el * 1e3, mb / 1e3 / el);

        // parallel fp32 (all rows like production)
        use rayon::prelude::*;
        let start = Instant::now();
        let out: Vec<f32> = (0..rows_test)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |b, r| quant::dot_buf(t.dtype, &data[r * rb..(r + 1) * rb], &x, b).unwrap_or(0.0),
            )
            .collect();
        let el = start.elapsed().as_secs_f64();
        println!("  par fp32: {:.1} ms  {:.2} GB/s  (r0 {:.2})", el * 1e3, mb / 1e3 / el, out[0]);

        let start = Instant::now();
        let out: Vec<f32> = (0..rows_test)
            .into_par_iter()
            .map(|r| quant::dot_q8(t.dtype, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0))
            .collect();
        let el = start.elapsed().as_secs_f64();
        println!("  par int : {:.1} ms  {:.2} GB/s  (r0 {:.2})", el * 1e3, mb / 1e3 / el, out[0]);

        // parallel int with tiny row count — the small-matvec regime
        let small = rows.min(260);
        let smb = (small * rb) as f64 / 1e6;
        let start = Instant::now();
        let mut acc = 0f32;
        let iters = 50;
        for _ in 0..iters {
            let out: Vec<f32> = (0..small)
                .into_par_iter()
                .map(|r| quant::dot_q8(t.dtype, &data[r * rb..(r + 1) * rb], &act).unwrap_or(0.0))
                .collect();
            acc += out[0];
        }
        let el = start.elapsed().as_secs_f64();
        println!(
            "  par int small({small} rows) x{iters}: {:.2} ms/iter  {:.2} GB/s/iter (acc {acc:.1})",
            el * 1e3 / iters as f64,
            smb / 1e3 / (el / iters as f64)
        );
    }
}
