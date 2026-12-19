//! Research knobs for structural slicing (docs/CORE-SLICING-CONCEPT-RU.txt).
//! Everything here is opt-in via environment variables and changes model
//! outputs on purpose; it is a measurement harness, not a feature.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// Layers to skip entirely: TENSORHIVE_SLICE_LAYERS="drop:48-55" or "48,49,50".
pub fn skip_layers() -> &'static HashSet<usize> {
    static SET: OnceLock<HashSet<usize>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut s = HashSet::new();
        if let Ok(v) = std::env::var("TENSORHIVE_SLICE_LAYERS") {
            for part in v.split(&[',', ':'][..]).skip_while(|p| *p == "drop") {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(a), Ok(b)) = (
                        a.trim().parse::<usize>(),
                        b.trim().parse::<usize>(),
                    ) {
                        s.extend(a..=b);
                    }
                } else if let Ok(a) = part.trim().parse() {
                    s.insert(a);
                }
            }
        }
        s
    })
}

/// Experts removed from the pool: TENSORHIVE_SLICE_DROP=<path>, one line per
/// layer `l:e1,e2,...`; `all:e1,...` applies to every layer. Keys keep the
/// file numbering, nothing is re-indexed.
pub fn drop_experts() -> &'static HashSet<(usize, usize)> {
    static SET: OnceLock<HashSet<(usize, usize)>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut s = HashSet::new();
        if let Ok(path) = std::env::var("TENSORHIVE_SLICE_DROP") {
            let layers = std::env::var("TENSORHIVE_SLICE_LAYERS_N")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
            if let Ok(text) = std::fs::read_to_string(&path) {
                for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    let Some((ls, es)) = line.split_once(':') else { continue };
                    for e in es.split(',').filter_map(|t| t.trim().parse::<usize>().ok()) {
                        if ls == "all" {
                            if let Some(n) = layers {
                                for l in 0..n {
                                    s.insert((l, e));
                                }
                            }
                        } else if let Ok(l) = ls.parse::<usize>() {
                            s.insert((l, e));
                        }
                    }
                }
            }
        }
        s
    })
}

/// Per-layer residual scale applied where the layer would have run:
/// TENSORHIVE_SLICE_SCALE=<path>, lines `l:scale`.
pub fn layer_scales() -> &'static HashMap<usize, f32> {
    static MAP: OnceLock<HashMap<usize, f32>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = HashMap::new();
        if let Ok(path) = std::env::var("TENSORHIVE_SLICE_SCALE") {
            if let Ok(text) = std::fs::read_to_string(&path) {
                for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    if let Some((l, s)) = line.split_once(':') {
                        if let (Ok(l), Ok(s)) = (l.trim().parse(), s.trim().parse()) {
                            m.insert(l, s);
                        }
                    }
                }
            }
        }
        m
    })
}

/// Per-layer residual-stream statistics on stderr: cos(x_l, x_{l+1}), norms.
pub fn dump_on() -> bool {
    std::env::var("TENSORHIVE_SLICE_DUMP").is_ok()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Routed count and router mass per (layer, expert) from the batch router.
pub fn route_stats(
    l: usize,
    probs: &[f32],
    order: &[usize],
    path: &str,
) -> anyhow::Result<()> {
    const STRIDE: usize = 1024;
    let e = probs.len();
    anyhow::ensure!(e <= STRIDE, "expert table too large");
    static ACC: OnceLock<Mutex<Vec<[f64; 2]>>> = OnceLock::new();
    static LAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let acc = ACC.get_or_init(|| Mutex::new(vec![[0.0; 2]; 4096 * STRIDE]));
    LAST.fetch_max(l, std::sync::atomic::Ordering::Relaxed);
    let last = LAST.load(std::sync::atomic::Ordering::Relaxed);
    {
        let mut a = acc.lock().unwrap();
        for &i in order {
            a[l * STRIDE + i][0] += 1.0;
            a[l * STRIDE + i][1] += probs[i] as f64;
        }
    }
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let a = acc.lock().unwrap();
    for l in 0..=last {
        for i in 0..e {
            let r = &a[l * STRIDE + i];
            writeln!(f, "{l} {i} {} {:.6}", r[0] as u64, r[1])?;
        }
    }
    Ok(())
}

/// ||E_e(x)||^2 for every expert e of layer l (unweighted by the router).
pub fn expert_energy(
    model: &crate::model::Model,
    l: usize,
    x: &[f32],
) -> anyhow::Result<Vec<f32>> {
    let e = cfg_n_expert(model, l);
    let mut out = Vec::with_capacity(e);
    for i in 0..e {
        let gate = model.expert_matrix(&format!("blk.{l}.ffn_gate_exps.weight"), i)?;
        let up = model.expert_matrix(&format!("blk.{l}.ffn_up_exps.weight"), i)?;
        let down = model.expert_matrix(&format!("blk.{l}.ffn_down_exps.weight"), i)?;
        let cols = x.len();
        let g = matvec(&gate, cols, x);
        let u = matvec(&up, cols, x);
        let act: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * *b).collect();
        let d = matvec(&down, act.len(), &act);
        out.push(d.iter().map(|v| v * v).sum());
    }
    Ok(out)
}

fn cfg_n_expert(model: &crate::model::Model, _l: usize) -> usize {
    model.cfg.n_expert.max(1)
}

fn matvec(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    w.chunks_exact(cols).map(|r| crate::simd::dot(r, x)).collect()
}

/// Accumulate routed count, router mass and mass-weighted output energy per
/// (layer, expert) and rewrite the whole table on every call.
pub fn expert_stats(
    model: &crate::model::Model,
    l: usize,
    x: &[f32],
    probs: &[f32],
    order: &[usize],
    path: &str,
) -> anyhow::Result<()> {
    const STRIDE: usize = 1024;
    let e = probs.len();
    let n = model.cfg.n_layer;
    anyhow::ensure!(e <= STRIDE && n * STRIDE <= 4096 * STRIDE, "expert table too large");
    static ACC: OnceLock<Mutex<Vec<[f64; 3]>>> = OnceLock::new();
    let acc = ACC.get_or_init(|| Mutex::new(vec![[0.0; 3]; 4096 * STRIDE]));
    let energy = expert_energy(model, l, x)?;
    {
        let mut a = acc.lock().unwrap();
        for i in 0..e {
            let row = &mut a[l * STRIDE + i];
            row[1] += probs[i] as f64;
            row[2] += (probs[i] * energy[i]) as f64;
            if order.contains(&i) {
                row[0] += 1.0;
            }
        }
    }
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let a = acc.lock().unwrap();
    for l in 0..n {
        for i in 0..e {
            let r = &a[l * STRIDE + i];
            writeln!(f, "{l} {i} {} {:.6} {:.6}", r[0] as u64, r[1], r[2])?;
        }
    }
    Ok(())
}
