// engine.rs — transformer forward pass (Llama/Qwen-style, dense or MoE).
//
// Weights are read from the mmap on demand; expert FFNs are optionally cached
// in RAM by tier.rs (SSD is the cold tier).

use crate::cuda::{Cuda, DevBuf};
use crate::gpu::Gpu;
use crate::model::Model;
use crate::sample::{GenParams, Sampler};
use crate::tier::ExpertTier;
use anyhow::{bail, Result};
use std::time::Instant;

/// Stack buffer bound for int8 KV dequantization in the attention hot loop.
const MAX_HEAD_DIM: usize = 512;

/// Paged KV block size: positions are grouped into blocks of `KV_BLOCK`
/// tokens, and a sequence maps logical blocks to physical blocks of the
/// engine-wide pool through its block table. 16 keeps the table tiny (one
/// int per 16 positions) while blocks are still several times larger than a
/// cache line of KV rows.
pub const KV_SHIFT: usize = 4;
pub const KV_BLOCK: usize = 1 << KV_SHIFT;

/// Device-resident buffers for the CUDA forward path.
///
/// Everything an activation touches lives here, so a token is one stream of
/// kernel launches with a single sync at the end. `DevBuf` frees itself, so
/// the state can outlive the model handle safely.
struct FwdState {
    x: DevBuf,
    norm: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn: DevBuf,
    o: DevBuf,
    gate: DevBuf,
    up: DevBuf,
    act: DevBuf,
    ff: DevBuf,
    logits: DevBuf,
    scores: DevBuf,
    /// Split-K flash-decode partials: slots*n_head*32 tiles of (hd+2) floats.
    attnpart: DevBuf,
    kv: Vec<(DevBuf, DevBuf)>,
    kv8: Vec<(DevBuf, DevBuf)>,
    kv_scale: Vec<(DevBuf, DevBuf)>,
    int8_kv: bool,
    attn_norm: Vec<DevBuf>,
    ffn_norm: Vec<DevBuf>,
    q_norm: Vec<Option<DevBuf>>,
    k_norm: Vec<Option<DevBuf>>,
    /// Gemma sandwich norms: applied to the attention/FFN OUTPUT before the
    /// residual add. None for archs without them.
    post_attn_norm: Vec<Option<DevBuf>>,
    post_ffw_norm: Vec<Option<DevBuf>>,
    /// n_embd scratch for normed sublayer outputs (post-norm archs).
    scr: DevBuf,
    q_bias: Vec<Option<DevBuf>>,
    k_bias: Vec<Option<DevBuf>>,
    v_bias: Vec<Option<DevBuf>>,
    out_norm: DevBuf,
    kv_bytes: usize,
    /// Contiguous scratch copy of one sequence's live KV for the tiled
    /// prefill attention kernels.
    kscr: DevBuf,
    vscr: DevBuf,
    /// Positions of the current mixed batch (device int array).
    pos_multi: DevBuf,
    /// Block tables of the current mixed batch.
    tbl_multi: DevBuf,
    /// Identity block table of the single-sequence path.
    table_dev: DevBuf,
    /// Compact logits staging for up to `cap_l` selected rows.
    logit_x: DevBuf,
    logit_y: DevBuf,
    /// Device greedy-argmax output: one u32 token id per staged logits row.
    ids: DevBuf,
    cap_l: usize,
    /// One int in device memory: the current position. Kernels read it so a
    /// captured CUDA graph stays valid for every token.
    pos: DevBuf,
    /// Executable CUDA graph of one decode step, once captured.
    graph: Option<usize>,
    /// Weight-cache generation the graph was captured against.
    graph_gen: u64,
    /// Capture failure count: retried a few times (invalidation is often
    /// a transient race with warmup copies), then latched off.
    graph_failed: u32,
    /// Decode steps run so far; capture waits until the caches settle.
    decode_steps: usize,
    /// Fused multi-projection tables: per-unit weight/output base pointers in
    /// device memory, plus the weight generation they were built against.
    /// Layout: attention units for all layers first (stride = attn_units),
    /// then ffn units (stride = ffn_units).
    fuse_wtab: Option<DevBuf>,
    fuse_ytab: Option<DevBuf>,
    fuse_gen: u64,
}

impl FwdState {
    fn new(cu: &Cuda, model: &Model, ctx: usize, slots: usize, int8_kv: bool) -> Option<Self> {
        let cfg = &model.cfg;
        let hd = cfg.head_dim();
        // The block pool covers `slots` sequences of up to `ctx` tokens each.
        let max_blocks = (ctx + KV_BLOCK - 1) / KV_BLOCK;
        let n_blocks = max_blocks * slots;
        let cap_tokens = n_blocks * KV_BLOCK;
        // Only enable the device forward if every large matrix has a device
        // kernel; otherwise a GEMV would fail mid-generation and the engine
        // would abort with a partially updated KV state.
        for t in &model.gguf.tensors {
            let n: u64 = t.dims.iter().product();
            if t.dims.len() >= 2 && n >= (1 << 20) && !cu.supports_dtype(t.dtype) {
                eprintln!("[fwd-gate] no device kernel for dtype {} ({})", t.dtype, t.name);
                return None;
            }
        }
        // Head sizes beyond the int8 scratch bound are handled by the CPU path.
        if cfg.value_len.unwrap_or(hd) != hd {
            eprintln!("[fwd-gate] value_len {:?} != head_dim {}", cfg.value_len, hd);
            return None;
        }
        let alloc = |n: usize| cu.alloc_buf(n * 4);
        let mut kv = Vec::new();
        let mut kv8 = Vec::new();
        let mut kv_scale = Vec::new();
        for _ in 0..cfg.n_layer {
            if int8_kv {
                kv8.push((
                    cu.alloc_buf(cap_tokens * cfg.n_head_kv * hd)?,
                    cu.alloc_buf(cap_tokens * cfg.n_head_kv * hd)?,
                ));
                kv_scale.push((alloc(cap_tokens * cfg.n_head_kv)?, alloc(cap_tokens * cfg.n_head_kv)?));
            } else {
                kv.push((alloc(cap_tokens * cfg.n_head_kv * hd)?, alloc(cap_tokens * cfg.n_head_kv * hd)?));
            }
        }
        let mut attn_norm = Vec::with_capacity(cfg.n_layer);
        let mut ffn_norm = Vec::with_capacity(cfg.n_layer);
        let mut q_norm = Vec::with_capacity(cfg.n_layer);
        let mut k_norm = Vec::with_capacity(cfg.n_layer);
        let mut q_bias = Vec::with_capacity(cfg.n_layer);
        let mut k_bias = Vec::with_capacity(cfg.n_layer);
        let mut v_bias = Vec::with_capacity(cfg.n_layer);
        let mut post_attn_norm = Vec::with_capacity(cfg.n_layer);
        let mut post_ffw_norm = Vec::with_capacity(cfg.n_layer);
        // The device path handles Q/K/V biases; anything else falls back.
        for l in 0..cfg.n_layer {
            for suffix in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias", "attn_output.bias"] {
                if model.has(&format!("blk.{l}.{suffix}")) {
                    eprintln!("[fwd-gate] unsupported bias blk.{l}.{suffix}");
                    return None;
                }
            }
        }
        let upload_opt = |name: String, v: &mut Vec<Option<DevBuf>>| -> Option<()> {
            match model.small(&name) {
                Some(w) => {
                    let b = cu.alloc_buf(w.len() * 4)?;
                    cu.upload(&b, w).then_some(())?;
                    v.push(Some(b));
                }
                None => v.push(None),
            }
            Some(())
        };
        for l in 0..cfg.n_layer {
            let an = match model.small(&format!("blk.{l}.attn_norm.weight")) {
                Some(v) => v,
                None => {
                    eprintln!("[fwd-gate] missing/unreadable blk.{l}.attn_norm.weight");
                    return None;
                }
            };
            attn_norm.push(cu.alloc_buf(an.len() * 4)?);
            cu.upload(attn_norm.last()?, an).then_some(())?;
            let fn_ = match model.small(&format!("blk.{l}.ffn_norm.weight")) {
                Some(v) => v,
                None => {
                    eprintln!("[fwd-gate] missing/unreadable blk.{l}.ffn_norm.weight");
                    return None;
                }
            };
            ffn_norm.push(cu.alloc_buf(fn_.len() * 4)?);
            cu.upload(ffn_norm.last()?, fn_).then_some(())?;
            let qn = model.small(&format!("blk.{l}.attn_q_norm.weight"));
            q_norm.push(match qn {
                Some(w) => {
                    let b = cu.alloc_buf(w.len() * 4)?;
                    cu.upload(&b, w).then_some(())?;
                    Some(b)
                }
                None => None,
            });
            let kn = model.small(&format!("blk.{l}.attn_k_norm.weight"));
            k_norm.push(match kn {
                Some(w) => {
                    let b = cu.alloc_buf(w.len() * 4)?;
                    cu.upload(&b, w).then_some(())?;
                    Some(b)
                }
                None => None,
            });
            upload_opt(format!("blk.{l}.attn_q.bias"), &mut q_bias)?;
            upload_opt(format!("blk.{l}.attn_k.bias"), &mut k_bias)?;
            upload_opt(format!("blk.{l}.attn_v.bias"), &mut v_bias)?;
            upload_opt(format!("blk.{l}.post_attention_norm.weight"), &mut post_attn_norm)?;
            upload_opt(format!("blk.{l}.post_ffw_norm.weight"), &mut post_ffw_norm)?;
        }
        let on = match model.small("output_norm.weight") {
            Some(v) => v,
            None => {
                eprintln!("[fwd-gate] missing/unreadable output_norm.weight");
                return None;
            }
        };
        let out_norm = cu.alloc_buf(on.len() * 4)?;
        cu.upload(&out_norm, on).then_some(())?;
        let kv_bytes = if int8_kv {
            cfg.n_layer * (cap_tokens * cfg.n_head_kv * hd * 2 + cap_tokens * cfg.n_head_kv * 4 * 2)
        } else {
            cfg.n_layer * cap_tokens * cfg.n_head_kv * hd * 4 * 2
        };
        let cap_l = slots.max(16);
        let table_dev = alloc(max_blocks)?;
        let ident: Vec<u8> = (0..max_blocks as i32).flat_map(|v| v.to_le_bytes()).collect();
        cu.upload_bytes(&table_dev, &ident).then_some(())?;
        Some(Self {
            x: alloc(cfg.n_embd)?,
            norm: alloc(cfg.n_embd)?,
            q: alloc(cfg.n_head * hd)?,
            k: alloc(cfg.n_head_kv * hd)?,
            v: alloc(cfg.n_head_kv * hd)?,
            attn: alloc(cfg.n_head * hd)?,
            o: alloc(cfg.n_embd)?,
            gate: alloc(cfg.n_ff)?,
            up: alloc(cfg.n_ff)?,
            act: alloc(cfg.n_ff)?,
            ff: alloc(cfg.n_embd)?,
            logits: alloc(cfg.vocab)?,
            scores: alloc(cfg.n_head * ctx)?,
            attnpart: alloc(slots.max(1) * cfg.n_head * 32 * (hd + 2))?,
            kv,
            kv8,
            kv_scale,
            int8_kv,
            attn_norm,
            ffn_norm,
            q_norm,
            k_norm,
            post_attn_norm,
            post_ffw_norm,
            scr: alloc(cfg.n_embd)?,
            q_bias,
            k_bias,
            v_bias,
            out_norm,
            kv_bytes,
            kscr: alloc(ctx * cfg.n_head_kv * hd)?,
            vscr: alloc(ctx * cfg.n_head_kv * hd)?,
            pos_multi: alloc(ctx + slots + 64)?,
            tbl_multi: alloc((slots + 1) * max_blocks)?,
            table_dev,
            logit_x: alloc(cap_l * cfg.n_embd)?,
            logit_y: alloc(cap_l * ((cfg.vocab + 127) & !127))?,
            ids: alloc(cap_l.max(64))?,
            cap_l,
            pos: alloc(1)?,
            graph: None,
            graph_gen: 0,
            graph_failed: 0,
            decode_steps: 0,
            fuse_wtab: None,
            fuse_ytab: None,
            fuse_gen: 0,
        })
    }
}

/// One contiguous [batch, dim] device buffer per activation. The batched GEMV
/// reads a whole column of activations at once and reuses each weight row
/// across every token in the batch.
struct FwdBatch {
    x: DevBuf,
    norm: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn: DevBuf,
    o: DevBuf,
    gate: DevBuf,
    up: DevBuf,
    act: DevBuf,
    ff: DevBuf,
    scores: DevBuf,
    /// f16 attention probabilities for the cuBLAS (tensor-core) path.
    probs: DevBuf,
    /// Host-computed expert partial sums staged here before the device-side
    /// merge into ff (VRAM-resident experts accumulate in ff directly).
    cpuacc: DevBuf,
    /// Single backing allocation for every buffer above, so dropping the
    /// workspace is one free and shrinking it is one malloc.
    _arena: DevBuf,
    /// Row capacity; a call may use any prefix of it.
    cap: usize,
    /// Rows actually allocated in scores/probs — attention groups wider than
    /// this must take the flash path.
    scores_cap: usize,
    /// CUDA graphs of decode-only mixed steps, keyed by batch size. The
    /// captured kernels point at this workspace's arena, so the cache must
    /// die with it; the tuple is (weight generation, executable handle).
    mixed_graphs: std::collections::HashMap<usize, (u64, usize)>,
    /// Consecutive capture-eligible steps per (batch, weight generation):
    /// capture only once the weight cache has settled.
    mixed_warm: std::collections::HashMap<(usize, u64), u32>,
    /// Capture failure latch: a failed capture is not retried.
    mixed_graph_failed: bool,
    /// Profiling events (TENSORHIVE_PHASE): lazily allocated ring.
    phase_evts: Vec<usize>,
    /// (event index, tag of the section ending at that boundary), per step.
    phase_log: Vec<(usize, &'static str)>,
}

/// Device planes the batched MoE path needs for the VRAM-resident expert
/// offload: resident experts run their chains on the GPU straight out of the
/// batch norm buffer, accumulating into ff, while the CPU computes the rest.
pub struct BatchDevPlanes {
    norm: crate::cuda::DevBuf,
    ff: crate::cuda::DevBuf,
    cpuacc: crate::cuda::DevBuf,
    gate: crate::cuda::DevBuf,
    up: crate::cuda::DevBuf,
    act: crate::cuda::DevBuf,
    embd: usize,
    batch: usize,
}

/// TENSORHIVE_PHASE readout: pair consecutive events, aggregate per section.
fn phase_readout(cu: &Cuda, b: &mut FwdBatch, n_layer: usize) {
    if b.phase_log.len() < 2 {
        return;
    }
    let log = b.phase_log.clone();
    let mut acc: [(&str, f32, u32); 7] = [
        ("qkv", 0.0, 0), ("attn", 0.0, 0), ("oproj", 0.0, 0),
        ("ffnnorm", 0.0, 0), ("gateup", 0.0, 0), ("down", 0.0, 0), ("head", 0.0, 0),
    ];
    let mut total = 0f32;
    for w in 1..log.len() {
        let ms = cu.evt_ms(
            b.phase_evts[log[w - 1].0] as *mut std::ffi::c_void,
            b.phase_evts[log[w].0] as *mut std::ffi::c_void,
        );
        total += ms;
        for a in acc.iter_mut() {
            if a.0 == log[w].1 { a.1 += ms; a.2 += 1; break; }
        }
    }
    let nl = n_layer as f32;
    eprintln!("[prof] step_gpu {total:.2}ms | per-layer avg us: qkv {:.0} attn {:.0} oproj {:.0} ffnnorm {:.0} gateup {:.0} down {:.0} | head {:.2}ms",
        acc[0].1 * 1000.0 / nl, acc[1].1 * 1000.0 / nl, acc[2].1 * 1000.0 / nl,
        acc[3].1 * 1000.0 / nl, acc[4].1 * 1000.0 / nl, acc[5].1 * 1000.0 / nl, acc[6].1);
    // layer-0 fine-grained: consecutive pairs among the l0* tags
    let mut fine: Vec<(&str, f32)> = Vec::new();
    for w in 1..log.len() {
        let tag = log[w].1;
        if tag.starts_with("l0") {
            let ms = cu.evt_ms(
                b.phase_evts[log[w - 1].0] as *mut std::ffi::c_void,
                b.phase_evts[log[w].0] as *mut std::ffi::c_void,
            );
            fine.push((tag, ms * 1000.0));
        }
    }
    if !fine.is_empty() {
        let s: Vec<String> = fine.iter().map(|(t, us)| format!("{t} {us:.0}us")).collect();
        eprintln!("[prof-l0] {}", s.join(" "));
    }
}

impl FwdBatch {
    fn new(cu: &Cuda, model: &Model, cap: usize, ctx: usize) -> Option<Self> {
        let cfg = &model.cfg;
        let hd = cfg.head_dim();
        // All buffers are 4-byte elements except probs (f16). Align every
        // slice to 256 bytes for coalescing and to keep all bindings happy.
        let es = cfg.n_embd;
        let nhd = cfg.n_head * hd;
        let nkd = cfg.n_head_kv * hd;
        let nff = cfg.n_ff;
        // scores/probs are group-local scratch: attention groups execute
        // strictly in stream order, so every group reuses the same rows.
        // Groups wider than the cap always take the flash path (which needs
        // no scores memory at all) — the wide-prefill cublas/batch paths only
        // ever run narrow. This takes the two largest batch planes out of the
        // width x ctx memory blowup: at cap 2048/ctx 4200 scores+probs alone
        // were 1.65 GB, now fixed at ~100 MB.
        let scap_cfg: usize = std::env::var("TENSORHIVE_ATTN_SCAP")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let scap = cap.min(scap_cfg);
        let sizes = [
            cap * es * 4,
            cap * es * 4,
            cap * nhd * 4,
            cap * nkd * 4,
            cap * nkd * 4,
            cap * nhd * 4,
            cap * es * 4,
            cap * nff * 4,
            cap * nff * 4,
            cap * nff * 4,
            cap * es * 4,
            scap * cfg.n_head * ctx * 4,
            scap * cfg.n_head * (ctx + 8) * 2,
            cap * es * 4,
        ];
        let mut total = 0usize;
        for s in sizes {
            total = total.checked_add((s + 255) & !255)?;
        }
        let arena = cu.alloc_buf(total)?;
        let base = arena.ptr() as usize;
        let mut off = 0usize;
        let mut next = |bytes: usize| -> DevBuf {
            let p = (base + off) as *mut std::ffi::c_void;
            off += (bytes + 255) & !255;
            DevBuf::view(p, bytes)
        };
        let x = next(sizes[0]);
        let norm = next(sizes[1]);
        let q = next(sizes[2]);
        let k = next(sizes[3]);
        let v = next(sizes[4]);
        let attn = next(sizes[5]);
        let o = next(sizes[6]);
        let gate = next(sizes[7]);
        let up = next(sizes[8]);
        let act = next(sizes[9]);
        let ff = next(sizes[10]);
        let scores = next(sizes[11]);
        let probs = next(sizes[12]);
        let cpuacc = next(sizes[13]);
        Some(Self {
            x, norm, q, k, v, attn, o, gate, up, act, ff, scores, probs, cpuacc,
            _arena: arena,
            cap,
            scores_cap: scap,
            mixed_graphs: std::collections::HashMap::new(),
            mixed_warm: std::collections::HashMap::new(),
            mixed_graph_failed: false,
            phase_evts: Vec::new(),
            phase_log: Vec::new(),
        })
    }

    /// Borrow token `t` of a [cap, elems] buffer as a regular device buffer.
    fn at(buf: &DevBuf, t: usize, elems: usize) -> DevBuf {
        DevBuf::view((buf.ptr() as usize + t * elems * 4) as *mut std::ffi::c_void, elems * 4)
    }

    /// Borrow `rows` consecutive rows starting at `start`.
    fn at_rows(buf: &DevBuf, start: usize, rows: usize, elems: usize) -> DevBuf {
        DevBuf::view(
            (buf.ptr() as usize + start * elems * 4) as *mut std::ffi::c_void,
            rows * elems * 4,
        )
    }
}

struct KvLayer {
    int8: bool,
    n_kv: usize,
    hd: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    k8: Vec<i8>,
    v8: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

impl KvLayer {
    fn new(n_kv: usize, hd: usize, cap: usize, int8: bool) -> Self {
        let n = n_kv * hd;
        Self {
            int8,
            n_kv,
            hd,
            k: if int8 { Vec::new() } else { vec![0.0; cap * n] },
            v: if int8 { Vec::new() } else { vec![0.0; cap * n] },
            k8: if int8 { vec![0; cap * n] } else { Vec::new() },
            v8: if int8 { vec![0; cap * n] } else { Vec::new() },
            ks: if int8 { vec![1.0; cap * n_kv] } else { Vec::new() },
            vs: if int8 { vec![1.0; cap * n_kv] } else { Vec::new() },
        }
    }

    fn quantize(src: &[f32]) -> (Vec<i8>, f32) {
        let max = src.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
        let q = src
            .iter()
            .map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        (q, scale)
    }

    fn put(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let n = self.n_kv * self.hd;
        let base = pos * n;
        if self.int8 {
            for h in 0..self.n_kv {
                let (q, s) = Self::quantize(&k[h * self.hd..(h + 1) * self.hd]);
                let off = base + h * self.hd;
                self.k8[off..off + self.hd].copy_from_slice(&q);
                self.ks[pos * self.n_kv + h] = s;
                let (q, s) = Self::quantize(&v[h * self.hd..(h + 1) * self.hd]);
                self.v8[off..off + self.hd].copy_from_slice(&q);
                self.vs[pos * self.n_kv + h] = s;
            }
        } else {
            self.k[base..base + n].copy_from_slice(k);
            self.v[base..base + n].copy_from_slice(v);
        }
    }

    /// Convenience accessor kept for tests and future backends; the hot loop
    /// uses `dot_k`/`add_v` instead.
    #[allow(dead_code)]
    fn read(&self, pos: usize, head: usize) -> (Vec<f32>, Vec<f32>) {
        let off = pos * self.n_kv * self.hd + head * self.hd;
        if self.int8 {
            let sk = self.ks[pos * self.n_kv + head];
            let sv = self.vs[pos * self.n_kv + head];
            let k = self.k8[off..off + self.hd].iter().map(|q| *q as f32 * sk).collect();
            let v = self.v8[off..off + self.hd].iter().map(|q| *q as f32 * sv).collect();
            (k, v)
        } else {
            (
                self.k[off..off + self.hd].to_vec(),
                self.v[off..off + self.hd].to_vec(),
            )
        }
    }

    /// q . k(pos, head) without allocating: the attention loop calls this for
    /// every past position of every head, so a Vec per call dominated CPU time.
    fn dot_k(&self, pos: usize, head: usize, q: &[f32]) -> f32 {
        if self.hd > MAX_HEAD_DIM {
            // No silent truncation for oversized heads: fall back to the
            // allocating read, which is exact for any dimension.
            let (k, _) = self.read(pos, head);
            return crate::simd::dot(&k, q);
        }
        let off = pos * self.n_kv * self.hd + head * self.hd;
        if self.int8 {
            let s = self.ks[pos * self.n_kv + head];
            let mut buf = [0f32; MAX_HEAD_DIM];
            let hd = self.hd;
            for i in 0..hd {
                buf[i] = self.k8[off + i] as f32 * s;
            }
            crate::simd::dot(&buf[..hd], &q[..hd])
        } else {
            crate::simd::dot(&self.k[off..off + self.hd], q)
        }
    }

    /// out += w * v(pos, head), allocation-free.
    fn add_v(&self, pos: usize, head: usize, w: f32, out: &mut [f32]) {
        if self.hd > MAX_HEAD_DIM {
            let (_, v) = self.read(pos, head);
            for i in 0..self.hd {
                out[i] += w * v[i];
            }
            return;
        }
        let off = pos * self.n_kv * self.hd + head * self.hd;
        if self.int8 {
            let s = self.vs[pos * self.n_kv + head];
            let hd = self.hd;
            let mut buf = [0f32; MAX_HEAD_DIM];
            for i in 0..hd {
                buf[i] = self.v8[off + i] as f32 * s;
            }
            for i in 0..hd {
                out[i] += w * buf[i];
            }
        } else {
            for i in 0..self.hd {
                out[i] += w * self.v[off + i];
            }
        }
    }

    fn bytes(&self) -> usize {
        if self.int8 {
            self.k8.len() + self.v8.len() + (self.ks.len() + self.vs.len()) * 4
        } else {
            (self.k.len() + self.v.len()) * 4
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated: usize,
    pub elapsed_ms: u128,
    pub tier_hits: u64,
    pub tier_misses: u64,
    pub tier_evictions: u64,
    pub advised_bytes: u64,
    pub weight_prefetch_bytes: u64,
    pub draft_proposed: u64,
    pub draft_accepted: u64,
    pub kv_bytes: usize,
    /// Wall time per generated token, for p50/p95 latency reporting.
    pub token_ms: Vec<f32>,
    /// Prompt processing time (excluded from the per-token numbers).
    pub prefill_ms: f32,
    /// Predicted experts that were routed / were not.
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
    /// VRAM expert cache outcomes: compute-on-GPU hits, CPU fallbacks,
    /// admissions and bytes currently resident.
    pub gpu_hits: u64,
    pub gpu_misses: u64,
    pub gpu_resident_bytes: usize,
    /// Compute iterations (forward passes), distinct from generated tokens:
    /// speculative verification emits several tokens per iteration, so the
    /// iteration rate is never the token rate (B11).
    pub iterations: u64,
    /// Wall time of the decode phase excluding prefill — the denominator
    /// any honest tokens-per-second figure must use.
    pub decode_wall_ms: f32,
}

/// One cached complete KV block (16 tokens) addressed by the hash of the
/// token chain up to and including it.
#[derive(Clone, Copy)]
struct CachedPrefix {
    phys: u32,
    tokens: [u32; KV_BLOCK],
}

/// Environment-driven kernel choices snapshotted once per engine. Reading
/// the process environment inside every GEMM was a measurable host cost on
/// the mixed-batch path (hundreds of lookups per decode step).
#[derive(Clone, Debug)]
struct KernelTuning {
    min_batch_f16: usize,
    q8_min_batch: usize,
    no_q8: bool,
    no_prefill_f16: bool,
    no_dp4a: bool,
    no_batch_prefill: bool,
    no_cuda_graph: bool,
    attn_force: String,
    flash_min_batch: usize,
    phase: bool,
    time_fwd: bool,
    keep_batch_workspace: bool,
}

impl KernelTuning {
    fn from_env() -> Self {
        let num = |k: &str, d: usize| {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        Self {
            min_batch_f16: num("TENSORHIVE_F16_MIN_BATCH", 64),
            q8_min_batch: num("TENSORHIVE_Q8_MIN_BATCH", 16),
            no_q8: std::env::var("TENSORHIVE_NO_Q8_GEMM").is_ok(),
            no_prefill_f16: std::env::var("TENSORHIVE_NO_PREFILL_F16").is_ok(),
            no_dp4a: std::env::var("TENSORHIVE_NO_DP4A").is_ok(),
            no_batch_prefill: std::env::var("TENSORHIVE_NO_BATCH_PREFILL").is_ok(),
            no_cuda_graph: std::env::var("TENSORHIVE_NO_CUDA_GRAPH").is_ok(),
            attn_force: std::env::var("TENSORHIVE_ATTN").unwrap_or_default(),
            flash_min_batch: num("TENSORHIVE_FLASH_MIN_BATCH", 64),
            phase: std::env::var("TENSORHIVE_PHASE").is_ok(),
            time_fwd: std::env::var("TENSORHIVE_TIME_FWD").is_ok(),
            keep_batch_workspace: std::env::var("TENSORHIVE_KEEP_BATCH_WORKSPACE").is_ok(),
        }
    }
}

/// Whether the token-grouped (batchv3) GPU expert chain has kernels for all
/// three projections of an expert. The gather-capable batchv3 kernels (the
/// ones with a token-index operand) exist only for Q2_K/Q3_K — the q4k/q5k/q6k
/// batchv3 kernels are dense-batch without a token-index operand — and the
/// dp4a down-projection batch kernel covers the same two dtypes. The path
/// must be chosen before any KV or scratch write: a layer outside this set
/// takes the per-token branch instead of failing mid-chain (A15).
fn batchv3_chain_supported(gdt: u32, udt: u32, ddt: u32) -> bool {
    use crate::quant::{GGML_TYPE_Q2_K, GGML_TYPE_Q3_K};
    let ok = |t: u32| t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K;
    ok(gdt) && ok(udt) && ok(ddt)
}

/// True when every matrix of a dense forward has a batch kernel. Computed
/// once per model instead of rebuilding tensor names on every decode step.
fn batch_supported_model(model: &Model) -> bool {
    let cfg = &model.cfg;
    // gemma-family semantics (sandwich post-norms, gelu FFN, embedding scale,
    // per-layer rope theta) are implemented in the batch path; sliding-window
    // attention is exact for positions inside the window and guarded per-call.
    let supported = |t: &crate::gguf::TensorInfo| {
        t.dims.len() >= 2
            && (matches!(
                t.dtype,
                crate::quant::GGML_TYPE_Q4_K
                    | crate::quant::GGML_TYPE_Q6_K
                    | crate::quant::GGML_TYPE_Q8_0
                    | crate::quant::GGML_TYPE_Q2_K
                    | crate::quant::GGML_TYPE_Q3_K
                    | crate::quant::GGML_TYPE_Q5_K
                    | crate::quant::GGML_TYPE_Q4_0
                    | crate::quant::GGML_TYPE_Q5_0
                    | crate::quant::GGML_TYPE_Q5_1
                    | crate::quant::GGML_TYPE_F16
            ) || std::env::var("TENSORHIVE_BATCH_FORCE").is_ok())
    };
    let moe_ffn = cfg.is_moe() && model.has("blk.0.ffn_gate_exps.weight");
    for l in 0..cfg.n_layer {
        let mut names = vec![
            format!("blk.{l}.attn_q.weight"),
            format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_v.weight"),
            format!("blk.{l}.attn_output.weight"),
        ];
        if !moe_ffn {
            names.push(format!("blk.{l}.ffn_gate.weight"));
            names.push(format!("blk.{l}.ffn_up.weight"));
            names.push(format!("blk.{l}.ffn_down.weight"));
        }
        for name in names {
            match model.tensor(&name) {
                Ok(t) if supported(t) => {}
                _ => return false,
            }
        }
    }
    match model.tensor("output.weight").or_else(|_| model.tensor("token_embd.weight")) {
        Ok(t) => supported(t),
        Err(_) => false,
    }
}


/// All-or-nothing fit check for device weight replicas (q8 int8 or f16).
/// Mirrors prefer_f16_fits but is evaluated for both replica kinds and
/// consulted by the automatic wide-batch dispatch; the explicit prefer_f16
/// user override keeps its own stricter f16-only check.
fn replica_fit_gate(model: &Model, ctx: usize, slots: usize, int8_kv: bool, cache_mb: usize) -> (bool, bool) {
    if model.cfg.is_moe() {
        return (false, false);
    }
    let cu = match model.gpu.as_ref() {
        Some(Gpu::Cuda(c)) if c.device_ready() => c,
        _ => return (false, false),
    };
    let inv = match crate::memplan::inventory_from_model(model) {
        Ok(i) => i,
        Err(_) => return (false, false),
    };
    let _ = (ctx, slots, int8_kv);
    let f16_weight_bytes = inv.f16_weight_bytes;
    // Honest measurement instead of estimation: at first use the KV pool,
    // workspace and warmup offload are already allocated, so the driver's
    // free-memory counter reflects every consumer including the ones the
    // planner does not model. The remaining headroom must cover the expert
    // cache (which fills lazily after this check), the offload slab and a
    // margin for decode-time quantized uploads.
    // The binding constraint is the accounting budget, not physical memory:
    // reserve() refuses allocations once `used` reaches budget (vram_share of
    // the initial free bytes), so physical free space overstates what replica
    // growth may consume. On top of the current footprint the decode path
    // lazily uploads the full quantized weight set into the device cache —
    // that memory is non-negotiable, because decode dies without it — so the
    // replica headroom is what remains after reserving it in full.
    let used_now = cu.used_bytes() as u64;
    let budget = cu.budget_mb() as u64 * 1048576;
    let quant_cache = inv.raw_total_bytes;
    let fixed = quant_cache
        .saturating_add((cache_mb as u64).saturating_mul(1048576))
        .saturating_add(512 * 1024 * 1024);
    let avail = budget
        .saturating_sub(used_now)
        .saturating_sub(fixed);
    let fits = |replica_bytes: u64| replica_bytes <= avail;
    // The int8 replica is one byte per element plus scales, bounded by half
    // the f16 footprint; using the strict half keeps the gate conservative.
    if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
        eprintln!("[replica-gate] budget {:.1} used {:.1} avail {:.1} GB q8need {:.1} f16need {:.1} -> q8 {} f16 {}",
            budget as f64 / 1e9, used_now as f64 / 1e9, avail as f64 / 1e9, f16_weight_bytes as f64 / 2e9, f16_weight_bytes as f64 / 1e9,
            fits(f16_weight_bytes / 2), fits(f16_weight_bytes));
    }
    (fits(f16_weight_bytes / 2), fits(f16_weight_bytes))
}

/// MoE phase profiling counters (ns), env-gated by TENSORHIVE_MOE_PROF.
pub static MOE_T_ROUTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Per-layer regression data for the fixed-cost model: buckets by cpu-expert
/// count (0..=2), each [total_ns, layers, cpu_experts].
pub static MOE_LAYER_REG: [std::sync::atomic::AtomicU64; 9] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
];
pub static MOE_T_LOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_COMPUTE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Flat-path phase timers (ns): gateup parallel section, activation quantize,
/// down parallel section, merge+alloc overhead.
/// Split-compute offload state: a small VRAM ring that the copy engine
/// streams CPU-miss expert down-projections into, plus the events guarding
/// slot reuse. Registered large-page tier memory is the DMA source — the
/// copy engine reads it at full PCIe speed with no staging copy.
struct SplitState {
    ring: usize,
    ring_slot_bytes: usize,
    copy_stream: usize,
    evts: [usize; 2],
    registered: bool,
}

static SPLIT_STATE: std::sync::OnceLock<std::sync::Mutex<Option<SplitState>>> =
    std::sync::OnceLock::new();

/// Lazy one-time setup: register the tier arena for DMA, allocate the ring
/// and a copy stream. Returns (ring base, slot bytes, copy stream, slot events)
/// or None when any piece is unavailable. Never fails the decode path — the
/// caller just falls back to pure CPU compute.
fn split_ensure(cu: &crate::cuda::Cuda) -> Option<(usize, usize, usize, [usize; 2])> {
    let m = SPLIT_STATE.get_or_init(|| std::sync::Mutex::new(None));
    let mut g = m.lock().ok()?;
    if let Some(s) = g.as_ref() {
        if s.registered {
            return Some((s.ring, s.ring_slot_bytes, s.copy_stream, s.evts));
        }
        return None;
    }
    // first call: build it
    let built = (|| {
        let spans = crate::tier::arena_spans();
        if spans.is_empty() {
            return None;
        }
        let total_gb: f64 = spans.iter().map(|&(_, t)| t as f64 / 1e9).sum();
        for (abase, atotal) in &spans {
            let rc = cu.host_register(*abase as *mut std::ffi::c_void, *atotal);
            if rc != 0 {
                eprintln!("[split] cudaHostRegister(arena span {:.1}GB) failed rc={rc} — split off", *atotal as f64 / 1e9);
                return None;
            }
        }
        // one slot covers the largest down matrix with slack; two slots let
        // a top-2 layer offload both experts.
        let slot_bytes = 48usize << 20;
        let ring = cu.alloc_raw(2 * slot_bytes)?;
        let copy_stream = cu.create_stream()?;
        let evts = [cu.evt_new() as usize, cu.evt_new() as usize];
        eprintln!("[split] {} arena span(s) ({:.1}GB) registered, ring {}MB — down-proj offload active", spans.len(), total_gb, (2 * slot_bytes) >> 20);
        Some(SplitState {
            ring: ring as usize,
            ring_slot_bytes: slot_bytes,
            copy_stream: copy_stream as usize,
            evts,
            registered: true,
        })
    })();
    *g = built.or(Some(SplitState {
        ring: 0,
        ring_slot_bytes: 0,
        copy_stream: 0,
        evts: [0, 0],
        registered: false,
    }));
    let s = g.as_ref().unwrap();
    if s.registered {
        Some((s.ring, s.ring_slot_bytes, s.copy_stream, s.evts))
    } else {
        None
    }
}

pub static MOE_T_SPLIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_SPLIT_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_SPLIT_TOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_SPLIT_SYNC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_SPLIT_WIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_GU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_QACT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_DN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_MERGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_FLAT_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Resolution/bookkeeping time inside the cpu-expert layer path (ns) and
/// the upload+accumulate tail, so the cpu1-vs-flat-compute gap decomposes.
pub static MOE_T_RESOLVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_UPLOADTAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_ATTN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_T_ATTNCHAIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_T_DOWNLOAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_T_MOE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_T_RESIDUAL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FWD_T_HEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_T_UPLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_GPU_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_GPU_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_FREQ: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize), u64>>> =
    std::sync::Mutex::new(None);
pub static MOE_RAM_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_GPU_ADMIT_REQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_RAM_ADMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_RAM_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn moe_ram_dump() {
    use std::sync::atomic::Ordering;
    let h = MOE_RAM_HIT.swap(0, Ordering::Relaxed);
    let a = MOE_RAM_ADMIT.swap(0, Ordering::Relaxed);
    let bytes = MOE_RAM_BYTES.load(Ordering::Relaxed);
    if h + a > 0 {
        eprintln!("[moe-ram] hits {h} admissions {a} resident {:.1} GB", bytes as f64 / 1e9);
    }
}
/// CPU expert compute time histogram in ms buckets: [0-10), [10-30), [30-60), [60+).
pub static MOE_CPU_BUCKETS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub fn moe_cpu_dump() {
    use std::sync::atomic::Ordering;
    let b: Vec<u64> = MOE_CPU_BUCKETS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let n: u64 = b.iter().sum();
    if n > 0 {
        eprintln!("[moe-cpu] experts {n}: <10ms {} 10-30ms {} 30-60ms {} 60ms+ {}", b[0], b[1], b[2], b[3]);
        {
            let g = MOE_T_GU.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let q = MOE_T_QACT.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let d = MOE_T_DN.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let m = MOE_T_MERGE.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let nl = MOE_FLAT_LAYERS.swap(0, Ordering::Relaxed).max(1) as f64;
            eprintln!("[moe-flat] per-layer ms: gateup {:.2} qact {:.2} down {:.2} merge+alloc {:.2}", g / nl, q / nl, d / nl, m / nl);
            let rs = MOE_T_RESOLVE.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let ut = MOE_T_UPLOADTAIL.swap(0, Ordering::Relaxed) as f64 / 1e6;
            eprintln!("[moe-gap] per-cpu1-layer ms: resolve {:.2} upload-tail {:.2}", rs / nl, ut / nl);
            let sp = MOE_T_SPLIT.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let sps = MOE_SPLIT_SYNC.swap(0, Ordering::Relaxed) as f64 / 1e6;
            let spn = MOE_SPLIT_N.swap(0, Ordering::Relaxed);
            let spt = MOE_SPLIT_TOT.swap(0, Ordering::Relaxed).max(1);
            let spw = MOE_SPLIT_WIN.swap(0, Ordering::Relaxed) as f64 / 1e6;
            eprintln!("[split] offload ms/layer {:.2} (sync {:.2}) dma-window {:.2} coverage {}/{}", sp / nl, sps / nl, spw / nl, spn, spt);
        }
    }
}

pub fn moe_freq_dump() {
    let Ok(mut g) = MOE_FREQ.lock() else { return; };
    let Some(freq) = g.take() else { return; };
    if freq.is_empty() { return; }
    let mut counts: Vec<u64> = freq.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = counts.iter().sum();
    let mut cum = 0u64;
    let mut cov = Vec::new();
    for frac in [0.5f64, 0.8, 0.9, 0.95, 0.99] {
        let target = (total as f64 * frac) as u64;
        let mut n = 0usize;
        let mut c = 0u64;
        for &v in &counts {
            if c >= target { break; }
            c += v;
            n += 1;
        }
        cov.push(format!("{:.0}%:{}", frac * 100.0, n));
        let _ = &mut cum;
    }
    eprintln!(
        "[moe-freq] distinct {} uses {} | coverage experts-needed {}",
        counts.len(),
        total,
        cov.join(" ")
    );
}

pub fn moe_prof_dump() {
    use std::sync::atomic::Ordering;
    let r = MOE_T_ROUTER.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let l = MOE_T_LOAD.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let c = MOE_T_COMPUTE.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let a = MOE_T_ATTN.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let u = MOE_T_UPLOAD.swap(0, Ordering::Relaxed) as f64 / 1e9;
    let gh = MOE_GPU_HIT.swap(0, Ordering::Relaxed);
    let gm = MOE_GPU_MISS.swap(0, Ordering::Relaxed);
    let n = MOE_CALLS.swap(0, Ordering::Relaxed);
    if n > 0 {
        eprintln!("[moe-prof] layers {n}: router {r:.2}s load {l:.2}s compute {c:.2}s upload {u:.2}s | gpu-hit {gh} cpu {gm} | attn-side {a:.2}s");
        let dl = FWD_T_DOWNLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
        let mo = FWD_T_MOE_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
        let rs = FWD_T_RESIDUAL_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
        let fl = FWD_LAYERS.swap(0, Ordering::Relaxed);
        if fl > 0 {
            let ch = FWD_T_ATTNCHAIN_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
            eprintln!("[fwd-phase] per-layer ms: chain-enqueue {:.2} download+drain {:.2} moe-mixed {:.2} residual {:.3} ({fl} layers)",
                ch * 1e3 / fl as f64, dl * 1e3 / fl as f64, mo * 1e3 / fl as f64, rs * 1e3 / fl as f64);
        }
        let mut line = String::from("[moe-layer] ms-per-layer by cpu-count:");
        for b in 0..3usize {
            let t = MOE_LAYER_REG[b * 3].swap(0, Ordering::Relaxed) as f64 / 1e6;
            let nl = MOE_LAYER_REG[b * 3 + 1].swap(0, Ordering::Relaxed);
            let ne = MOE_LAYER_REG[b * 3 + 2].swap(0, Ordering::Relaxed);
            if nl > 0 {
                line.push_str(&format!(" cpu{} {:.2}ms ({} layers, {} experts)", b, t / nl as f64, nl, ne));
            }
        }
        eprintln!("{line}");
    }
}

/// One GPU-resident expert: three packed weight matrices in VRAM.
/// Drop a queued admission for `key` (used when the miss path already
/// materialized the copy synchronously). The inflight marker must also be
/// cleared so the budget accounting stays honest; the background worker may
/// still complete a copy it already started, which the done-handler then
/// discards as a duplicate.
fn rc_cancel_pending(pending: &mut Vec<(usize, usize)>, key: (usize, usize)) {
    pending.retain(|k| *k != key);
}

struct GpuExpertEntry {
    gate: (*mut std::ffi::c_void, usize, usize, usize, usize, u32), // ptr, row_bytes, nblocks, rows, cols, dtype
    up: (*mut std::ffi::c_void, usize, usize, usize, usize, u32),
    down: (*mut std::ffi::c_void, usize, usize, usize, usize, u32),
    bytes: usize,
    last_use: u64,
    uses: u64,
    /// Statically placed at startup: never evicted, never re-admitted. The
    /// dynamic admission machinery measured as a net loss — churning 100 MB
    /// uploads against a flat-popularity cyclic workload costs more memory
    /// bandwidth than the hits save — so the endgame VRAM tier is a fixed
    /// frequency placement loaded once (the design four independent
    /// production engines converged on).
    permanent: bool,
}

/// Frequency-aware hot-expert cache in VRAM. Hits cost ~0.35 ms of GPU time
/// instead of ~3-50 ms of CPU/IO work, and the whole expert FFN then runs
/// without a host roundtrip. Admission is asynchronous: the 100 MB disk+PCIe
/// upload happens on a background thread so it never stalls the decode loop;
/// the expert simply computes on the CPU until its upload lands.
/// Shared read-only view of the RAM tier's resident copies: the VRAM
/// admission worker uploads from these instead of re-faulting discarded
/// mmap pages off the disk.
pub type SharedRamExperts = std::sync::Arc<
    std::sync::Mutex<std::collections::HashMap<(usize, usize), std::sync::Arc<crate::tier::ExpertWeights>>>,
>;

pub struct GpuExpertCache {
    entries: std::collections::HashMap<(usize, usize), GpuExpertEntry>,
    used: usize,
    budget: usize,
    seen: std::collections::HashMap<(usize, usize), u64>,
    clock: u64,
    /// Scratch: per-expert down-projection output before the scaled axpy.
    pub scratch_down: Option<DevBuf>,
    /// Scratch: upload slot for the combined CPU-expert output.
    pub scratch_cpu: Option<DevBuf>,
    /// Batched-offload scratch: token indices / routing weights for the
    /// whole layer's resident experts, uploaded once per layer.
    pub batch_idx: Option<DevBuf>,
    pub batch_wgt: Option<DevBuf>,
    /// Batched-offload scratch: compact down-projection output slab
    /// (cap x embd f32) and the layer-quantized norm activations.
    pub batch_downout: Option<DevBuf>,
    pub batch_q8n: Option<DevBuf>,
    pub batch_q8nd: Option<DevBuf>,
    /// MMQ scratch: per-expert quantized activations in q8_1_mmq D2S6 layout
    /// (144 bytes per 128-value block per row, rows padded to tile width).
    pub batch_mmq_yq: Option<DevBuf>,
    pub hits: u64,
    pub misses: u64,
    /// Bytes of one routed expert (gate+up+down); derived from the model, not
    /// hardcoded - Q2_K experts are ~100 MB where Q4_K_M's are ~174 MB.
    expert_bytes: usize,
    /// Keys with an upload currently in flight on the worker thread.
    inflight: std::collections::HashMap<(usize, usize), usize>,
    /// LCNU victim-selection evidence (MoE-Infinity policy, validated best-
    /// online in the trace replay: cyclic-aware eviction survives below the
    /// cyclic working set where recency-only policies score ~0).
    /// Per-key routing EMA, alpha = 0.3 per visit of the key's layer.
    lcnu_ema: std::collections::HashMap<(usize, usize), f32>,
    /// Per-key long-run routed counts.
    lcnu_cnt: std::collections::HashMap<(usize, usize), u32>,
    /// Per-layer visit counts (decode visits every layer once per token).
    lcnu_visits: std::collections::HashMap<usize, u64>,
    /// Layer whose experts are being routed right now (cyclic reference).
    lcnu_cur_layer: usize,
    /// Latches once the cache first fills: the initial land-grab is over and
    /// every further admission must clear the strict hysteresis bar. Without
    /// this the evict-below-90%/admit-up-to-100% band flaps open after every
    /// eviction and first-seen one-off experts endlessly churn the cache.
    filled: bool,
    admit_tx: Option<std::sync::mpsc::Sender<(usize, usize)>>,
    done_rx: Option<std::sync::mpsc::Receiver<AdmitDone>>,
    /// Static-placement mode: entries are loaded once at startup and the
    /// admission/eviction machinery is inert. Decode mixes permanent GPU
    /// compute for resident experts with mmap zero-copy CPU compute for the
    /// rest — no copies, no churn, no upload thread.
    static_mode: bool,
}

/// Result of a completed background expert upload: device pointers plus the
/// shape metadata the GEMV dispatch needs. Mirrors GpuExpertEntry minus the
/// cache-bookkeeping fields.
pub struct AdmitDone {
    key: (usize, usize),
    gate: (*mut std::ffi::c_void, usize, usize, usize, usize, u32),
    up: (*mut std::ffi::c_void, usize, usize, usize, usize, u32),
    down: (*mut std::ffi::c_void, usize, usize, usize, usize, u32),
    bytes: usize,
    /// Upload failed (VRAM exhaustion): the engine must still clear the
    /// inflight marker or admission deadlocks as phantom bytes pile up.
    failed: bool,
}

// SAFETY: the raw device pointers inside are produced and consumed through
// thread-safe CUDA runtime calls; ownership passes with the channel message.
unsafe impl Send for AdmitDone {}

// SAFETY: the raw device pointers in entries are only ever used from the
// thread that owns the engine; CUDA allocations are process-wide resources.
unsafe impl Send for GpuExpertCache {}

impl GpuExpertCache {
    fn new(budget_mb: usize) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            used: 0,
            budget: budget_mb * 1024 * 1024,
            seen: std::collections::HashMap::new(),
            clock: 0,
            scratch_down: None,
            scratch_cpu: None,
            batch_idx: None,
            batch_wgt: None,
            batch_downout: None,
            batch_q8n: None,
            batch_q8nd: None,
            batch_mmq_yq: None,
            hits: 0,
            misses: 0,
            expert_bytes: 0,
            inflight: std::collections::HashMap::new(),
            lcnu_ema: std::collections::HashMap::new(),
            lcnu_cnt: std::collections::HashMap::new(),
            lcnu_visits: std::collections::HashMap::new(),
            lcnu_cur_layer: 0,
            filled: false,
            admit_tx: None,
            done_rx: None,
            static_mode: false,
        }
    }

    /// LCNU evidence update: called once per layer visit with the routed
    /// experts. ema decays for every expert of the layer and bumps for the
    /// routed ones; counts accumulate for the frequency term.
    fn lcnu_observe(&mut self, layer: usize, routed: &[usize], n_expert: usize) {
        const ALPHA: f32 = 0.3;
        self.lcnu_cur_layer = layer;
        *self.lcnu_visits.entry(layer).or_insert(0) += 1;
        for e in 0..n_expert {
            let key = (layer, e);
            let ema = self.lcnu_ema.entry(key).or_insert(0.0);
            *ema *= 1.0 - ALPHA;
            if routed.contains(&e) {
                *ema += ALPHA;
                *self.lcnu_cnt.entry(key).or_insert(0) += 1;
            }
        }
    }

    /// LCNU victim score: d(L) + n_layer * (1/p - 1), evict the maximum.
    /// d(L) = cyclic layer-steps until the key's layer runs again;
    /// p = beta*ema + (1-beta) * (count + 4*prior)/(visits + 4) with
    /// prior = topk/n_experts (MoE-Infinity reference formula, their alpha
    /// and beta validated on two model families, our replay confirmed the
    /// ordering on Mixtral traces).
    fn lcnu_victim(
        &self,
        n_layer: usize,
        n_expert: usize,
        topk: usize,
        protect: (usize, usize),
    ) -> Option<(usize, usize)> {
        const BETA: f32 = 0.5;
        let prior = topk as f32 / n_expert.max(1) as f32;
        let cur = self.lcnu_cur_layer;
        let mut best: Option<(usize, usize)> = None;
        let mut best_score = f32::MIN;
        for k in self.entries.keys() {
            if *k == protect {
                continue;
            }
            if self.entries.get(k).map(|e| e.permanent).unwrap_or(false) {
                continue;
            }
            let kl = k.0;
            let d = ((kl + n_layer - cur) % n_layer) as f32;
            let ema = self.lcnu_ema.get(k).copied().unwrap_or(0.0);
            let cnt = self.lcnu_cnt.get(k).copied().unwrap_or(0) as f32;
            let visits = self.lcnu_visits.get(&kl).copied().unwrap_or(0) as f32;
            let p = BETA * ema + (1.0 - BETA) * (cnt + 4.0 * prior) / (visits + 4.0);
            let score = d + n_layer as f32 * (1.0 / p.max(1e-6) - 1.0);
            if score > best_score {
                best_score = score;
                best = Some(*k);
            }
        }
        best
    }

    /// One-shot static placement: load `per_layer` experts of every layer
    /// into VRAM permanently at startup. Measured motivation (2024-12-16 warm
    /// matrix): the dynamic admission cache halved throughput — misses paid
    /// full unbuffered disk reads even with the model warm in the page cache,
    /// and churned uploads stole the memory bandwidth CPU compute saturates.
    /// A fixed placement has zero steady-state overhead: hits run the whole
    /// expert FFN on-device (~0.35 ms) and misses compute straight off the
    /// mmap. Expert choice is rotation-spread because Mixtral popularity is
    /// measured flat (fiddler: std 0.08) — any balanced subset captures
    /// per_layer/8 of visits.
    fn static_fill(&mut self, model: &Model, cu: &Cuda, per_layer: usize) {
        let cfg = &model.cfg;
        let nl = cfg.n_layer;
        let ne = cfg.n_expert;
        if per_layer == 0 || ne == 0 {
            return;
        }
        let k = per_layer.min(ne);
        let t0 = std::time::Instant::now();
        // Load all experts in parallel first: the overlapped reader saturates
        // the disk cold and the page cache serves repeats. Rank-interleaved
        // order across layers: every layer's rank-0 expert first, then all
        // rank-1, so budget exhaustion truncates the least popular ranks
        // uniformly instead of leaving late layers empty.
        let ranked: Vec<Vec<usize>> = (0..nl).map(|l| pop_ranked(l, k, nl, ne)).collect();
        let keys: Vec<(usize, usize)> = (0..k)
            .flat_map(|r| (0..nl).map(|l| (l, ranked[l][r])).collect::<Vec<_>>())
            .collect();
        // B10: byte-bounded producer -> upload pipeline. The previous shape
        // par_iter-loaded every selected expert into a Vec before the upload
        // loop started, so the host transiently held almost the entire future
        // device cache (~12 GB for per_layer=2 on Mixtral) on top of the
        // mmap/page cache and working buffers. Now at most `n_inflight`
        // experts are alive in host memory at any moment: a producer must
        // acquire a permit before reading, the consumer returns the permit
        // only after the upload has completed and the host copy is dropped.
        // Uploads still happen in the canonical rank-interleaved order (a
        // small reorder buffer absorbs producer skew), so budget truncation
        // keeps discarding the least popular ranks uniformly.
        let per_exp_bytes: u64 = {
            let (l0, e0) = keys.first().copied().unwrap_or((0, 0));
            [
                format!("blk.{l0}.ffn_gate_exps.weight"),
                format!("blk.{l0}.ffn_up_exps.weight"),
                format!("blk.{l0}.ffn_down_exps.weight"),
            ]
            .iter()
            .filter_map(|n| model.expert_byte_range(n, e0).ok().map(|(_, len)| len as u64))
            .sum()
        };
        let cap_bytes: u64 = std::env::var("TENSORHIVE_FILL_CAP_MB")
            .ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(768)
            .saturating_mul(1024 * 1024);
        let n_inflight = (cap_bytes / per_exp_bytes.max(1)).max(2) as usize;
        let nprod = n_inflight.min(12);
        // Counting semaphore over (Mutex, Condvar): one permit per expert
        // host copy, covering producers' hands, the channel and the reorder
        // buffer combined.
        struct FillSem {
            m: std::sync::Mutex<usize>,
            cv: std::sync::Condvar,
        }
        impl FillSem {
            fn acquire(&self) {
                let mut g = self.m.lock().unwrap();
                while *g == 0 {
                    g = self.cv.wait(g).unwrap();
                }
                *g -= 1;
            }
            fn release(&self) {
                let mut g = self.m.lock().unwrap();
                *g += 1;
                self.cv.notify_one();
            }
        }
        let sem = std::sync::Arc::new(FillSem {
            m: std::sync::Mutex::new(n_inflight),
            cv: std::sync::Condvar::new(),
        });
        let total = keys.len();
        let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (res_tx, res_rx) = std::sync::mpsc::channel::<(
            usize,
            (usize, usize),
            Option<crate::tier::ExpertWeights>,
        )>();
        std::thread::scope(|scope| {
            for _ in 0..nprod {
                let sem = sem.clone();
                let next = next.clone();
                let res_tx = res_tx.clone();
                let keys = &keys;
                scope.spawn(move || loop {
                    sem.acquire();
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= total {
                        sem.release();
                        break;
                    }
                    let key = keys[i];
                    let w = crate::tier::load_expert_copy_direct(model, key.0, key.1).ok();
                    let _ = res_tx.send((i, key, w));
                });
            }
            drop(res_tx);
            let mut want = 0usize;
            let mut reorder: std::collections::BTreeMap<
                usize,
                ((usize, usize), Option<crate::tier::ExpertWeights>),
            > = std::collections::BTreeMap::new();
            let mut placed = 0usize;
            let mut skipped = 0usize;
            while want < total {
                while !reorder.contains_key(&want) {
                    match res_rx.recv() {
                        Ok((i, key, w)) => {
                            reorder.insert(i, (key, w));
                        }
                        Err(_) => break,
                    }
                }
                let Some((key, w)) = reorder.remove(&want) else {
                    break;
                };
                want += 1;
                self.process_static_expert(model, cu, key, w, &mut placed, &mut skipped);
                // The host copy is dead after the upload attempt regardless
                // of the outcome; returning the permit here is what bounds
                // the pipeline's host footprint.
                sem.release();
            }
            self.static_mode = placed > 0;
            eprintln!(
                "[static-moe] placed {placed} experts ({:.1} GB VRAM) in {:.1}s, {skipped} skipped",
                self.used as f64 / 1e9,
                t0.elapsed().as_secs_f32()
            );
        });
    }

    fn process_static_expert(
        &mut self,
        model: &Model,
    cu: &Cuda,
    key: (usize, usize),
    w: Option<crate::tier::ExpertWeights>,
    placed: &mut usize,
    skipped: &mut usize,
) {
    {
        let Some(w) = w else {
            *skipped += 1;
            return;
        };
        let bytes = w.bytes;
        if self.used + bytes > self.budget * 9 / 10 {
            *skipped += 1;
            return;
        }
            let mut mats = Vec::with_capacity(3);
            let mut ok = true;
            for (dt, cols, rows, bytes) in [
                (w.gate.dtype, w.gate.cols, w.gate.rows, w.gate.data.as_slice()),
                (w.up.dtype, w.up.cols, w.up.rows, w.up.data.as_slice()),
                (w.down.dtype, w.down.cols, w.down.rows, w.down.data.as_slice()),
            ] {
                let rb = match crate::quant::nbytes(dt, cols) {
                    Ok(v) => v,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                };
                let nb = rb / crate::quant::type_size(dt).unwrap_or(1).max(1);
                match cu.upload_raw_unmanaged(bytes) {
                    Some(ptr) => mats.push((ptr, rb, nb, rows, cols, dt)),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || mats.len() != 3 {
                for m in &mats {
                    cu.free_raw(m.0);
                }
                *skipped += 1;
                return;
            }
            self.used += bytes;
            self.entries.insert(
                key,
                GpuExpertEntry {
                    gate: mats[0],
                    up: mats[1],
                    down: mats[2],
                    bytes,
                    last_use: 0,
                    uses: 0,
                    permanent: true,
                },
            );
            *placed += 1;
            // The uploaded bytes are dead weight in the page cache: their
            // expert computes on-device now and is never read from RAM
            // again, while every page they occupy evicts a miss-expert page
            // that IS read every other token. On a host where the model
            // barely fits this discard is the difference between the whole
            // miss working set staying memory-resident and cyclic hard
            // faults. (The dynamic admission worker already does the same.)
            let (l, e) = key;
            for name in [
                format!("blk.{l}.ffn_gate_exps.weight"),
                format!("blk.{l}.ffn_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            ] {
                if let (Ok((off, len)), Ok(t)) =
                    (model.expert_byte_range(&name, e), model.tensor(&name))
                {
                    let (shard, start, rlen) = model.gguf.abs_range(t, off, len);
                    model.gguf.discard_range(shard, start, rlen);
                }
            }
        }
    }

    /// Spawn the background upload worker. It owns a clone of the model Arc
    /// (keeping the mmap and CUDA library alive) and performs the slow part of
    /// admission — the mmap read (possibly from disk) and the 100 MB PCIe
    /// upload — off the decode critical path.
    fn spawn_worker(
        &mut self,
        model: std::sync::Arc<Model>,
        ram_source: SharedRamExperts,
    ) {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<AdmitDone>();
        self.admit_tx = Some(tx);
        self.done_rx = Some(done_rx);
        std::thread::spawn(move || {
            let mut dma_state: Option<(*mut std::ffi::c_void, *mut std::ffi::c_void, usize)> = None;
            while let Ok((layer, expert)) = rx.recv() {
                let t_admit = std::time::Instant::now();
                let Some(gpu) = model.gpu.as_ref() else { continue };
                let cu = match gpu {
                    crate::gpu::Gpu::Cuda(c) => c,
                    _ => continue,
                };
                let mut mats = Vec::with_capacity(3);
                let mut total = 0usize;
                let mut ok = true;
                let mut ranges = Vec::with_capacity(3);
                // A RAM-tier copy is the preferred upload source: reading it
                // is memory-speed, while the mmap pages may already be
                // discarded and would cost a full disk re-read.
                let ram_copy = ram_source
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&(layer, expert)).cloned());
                // DMA pipeline: bytes go through the pinned staging buffer
                // and the copy engine carries them over PCIe concurrently
                // with compute on the decode stream. The old synchronous
                // cudaMemcpy serialized against the whole device, so one
                // admission cost as much as a full drain of every layer's
                // kernel queue and the cache filled 100x too slowly.
                if dma_state.is_none() {
                    let cap = 192 * 1024 * 1024usize;
                    match (cu.alloc_pinned(cap), cu.create_stream()) {
                        (Some(p), Some(s)) => dma_state = Some((p, s, cap)),
                        _ => dma_state = Some((std::ptr::null_mut(), std::ptr::null_mut(), 0)),
                    }
                }
                let (pinned, copy_stream, pinned_cap) = dma_state.unwrap();
                let mut pinned_off = 0usize;
                let mut ph_alloc = 0u64;
                let mut ph_copy = 0u64;
                let mut ph_enq = 0u64;
                let mut upload_one = |cu: &crate::cuda::Cuda,
                                      dt: u32,
                                      cols: usize,
                                      rows: usize,
                                      bytes: &[u8]|
                 -> Option<(*mut std::ffi::c_void, usize, usize, usize, usize, u32)> {
                    let rb = crate::quant::nbytes(dt, cols).ok()?;
                    let nb = rb / crate::quant::type_size(dt).unwrap_or(1).max(1);
                    let use_dma = !pinned.is_null() && pinned_off + bytes.len() <= pinned_cap;
                    let ptr = if use_dma {
                        let t_a = std::time::Instant::now();
                        let dev = cu.alloc_raw(bytes.len())?;
                        ph_alloc += t_a.elapsed().as_nanos() as u64;
                        let t_c = std::time::Instant::now();
                        let dst = unsafe { (pinned as *mut u8).add(pinned_off) };
                        if bytes.len() >= 8 * 1024 * 1024 {
                            let nchunk = 4usize;
                            let step = (bytes.len() / nchunk) & !15;
                            std::thread::scope(|s| {
                                for c in 0..nchunk {
                                    let (start, end) = (c * step, if c + 1 == nchunk { bytes.len() } else { (c + 1) * step });
                                    if start >= end {
                                        continue;
                                    }
                                    let srcp = unsafe { bytes.as_ptr().add(start) } as usize;
                                    let dstp = unsafe { dst.add(start) } as usize;
                                    let n = end - start;
                                    s.spawn(move || unsafe {
                                        std::ptr::copy_nonoverlapping(srcp as *const u8, dstp as *mut u8, n);
                                    });
                                }
                            });
                        } else {
                            unsafe {
                                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                            }
                        }
                        ph_copy += t_c.elapsed().as_nanos() as u64;
                        let t_e = std::time::Instant::now();
                        if !cu.memcpy_async_htod(
                            dev,
                            unsafe { (pinned as *mut u8).add(pinned_off) } as *const std::ffi::c_void,
                            bytes.len(),
                            copy_stream,
                        ) {
                            cu.free_raw(dev);
                            return None;
                        }
                        ph_enq += t_e.elapsed().as_nanos() as u64;
                        pinned_off += bytes.len();
                        dev
                    } else {
                        cu.upload_raw_unmanaged(bytes)?
                    };
                    total += bytes.len();
                    Some((ptr, rb, nb, rows, cols, dt))
                };
                if let Some(ew) = ram_copy.as_ref() {
                    for (dt, cols, rows, bytes) in [
                        (ew.gate.dtype, ew.gate.cols, ew.gate.rows, ew.gate.data.as_slice()),
                        (ew.up.dtype, ew.up.cols, ew.up.rows, ew.up.data.as_slice()),
                        (ew.down.dtype, ew.down.cols, ew.down.rows, ew.down.data.as_slice()),
                    ] {
                        match upload_one(cu, dt, cols, rows, bytes) {
                            Some(m) => mats.push(m),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else {
                    for name in [
                        format!("blk.{layer}.ffn_gate_exps.weight"),
                        format!("blk.{layer}.ffn_up_exps.weight"),
                        format!("blk.{layer}.ffn_down_exps.weight"),
                    ] {
                        let r = model.expert_matrix_raw(&name, expert);
                        let Ok((dt, cols, rows, bytes)) = r else {
                            ok = false;
                            break;
                        };
                        match upload_one(cu, dt, cols, rows, bytes) {
                            Some(m) => {
                                mats.push(m);
                                if let (Ok((off, len)), Ok(t)) =
                                    (model.expert_byte_range(&name, expert), model.tensor(&name))
                                {
                                    ranges.push(model.gguf.abs_range(t, off, len));
                                }
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                // The device buffers must be complete before the engine can
                // use them; syncing the copy stream also makes the pinned
                // staging reusable for the next admission. This waits only
                // on copy-engine work, never on the decode stream.
                let t_s = std::time::Instant::now();
                if ok && !copy_stream.is_null() && pinned_off > 0 {
                    let _ = cu.sync_stream(copy_stream);
                }
                let sync_ns = t_s.elapsed().as_nanos() as u64;
                if std::env::var("TENSORHIVE_ADMIT_TRACE").is_ok() {
                    eprintln!(
                        "[admit] l{layer}e{expert} {:.0}ms ok {} alloc {:.1} copy {:.1} enq {:.1} sync {:.1} ram {}",
                        t_admit.elapsed().as_secs_f64() * 1000.0,
                        ok,
                        ph_alloc as f64 / 1e6,
                        ph_copy as f64 / 1e6,
                        ph_enq as f64 / 1e6,
                        sync_ns as f64 / 1e6,
                        ram_copy.is_some()
                    );
                }
                if ok {
                    // The device copy is the only copy now: drop the source
                    // pages so a VRAM-resident expert costs zero RAM. Without
                    // this the whole 15 GB VRAM tier also sat in the page
                    // cache and pushed the host into constant trimming.
                    for (shard, start, len) in ranges.drain(..) {
                        model.gguf.discard_range(shard, start, len);
                    }
                }
                if !ok {
                    for (p, _, _, _, _, _) in mats.drain(..) {
                        cu.free_raw(p);
                    }
                    let nul = (std::ptr::null_mut(), 0, 0, 0, 0, 0u32);
                    if done_tx.send(AdmitDone {
                        key: (layer, expert),
                        gate: nul,
                        up: nul,
                        down: nul,
                        bytes: 0,
                        failed: true,
                    }).is_err() {
                        return;
                    }
                    continue;
                }
                let done = AdmitDone {
                    key: (layer, expert),
                    gate: mats[0],
                    up: mats[1],
                    down: mats[2],
                    bytes: total,
                    failed: false,
                };
                // If the engine is gone the receiver hangs up; nothing else
                // to do — the worker exits with the next recv() error.
                if done_tx.send(done).is_err() {
                    return;
                }
            }
        });
    }
}

/// RAM-pinned expert copy: bytes owned, immune to page-cache eviction.
/// Admission is asynchronous for the same reason as the VRAM cache: a 100 MB
/// memcpy out of a cold mmap costs tens of milliseconds of disk time, and on
/// the decode critical path that stall multiplies by every expert of every
/// layer. Two workers overlap page-faulting so the NVMe stays saturated
/// during warmup.
pub struct RamExpertCache {
    entries: std::collections::HashMap<(usize, usize), std::sync::Arc<crate::tier::ExpertWeights>>,
    used: usize,
    budget: usize,
    /// Bulk-filled at startup: entries are permanent and pressure eviction
    /// is disabled. Measured bug (2024-12-17): with 30 GB of anonymous tier
    /// memory committed, free RAM naturally sits under the 5 GB pressure
    /// floor, so the per-layer pressure_evict scan cannibalized the very
    /// experts the bulk fill had just loaded — resolve time was 1.33 ms per
    /// layer because misses then re-faulted from disk through the zc path.
    /// The startup fit-check is the correct admission control for the bulk
    /// tier; if the host is genuinely pressured later, losing the whole
    /// managed tier to piecemeal eviction is worse than skipping it.
    permanent: bool,
    pub hits: u64,
    pub loads: u64,
    /// Keys with a copy currently in flight on a worker thread.
    inflight: std::collections::HashMap<(usize, usize), usize>,
    admit_txs: Vec<std::sync::mpsc::Sender<(usize, usize)>>,
    done_rx: Option<std::sync::mpsc::Receiver<RamAdmitDone>>,
    rr: usize,
}

/// Result of a completed background RAM copy.
pub struct RamAdmitDone {
    key: (usize, usize),
    /// None when the worker dropped the admission under memory pressure.
    weights: Option<std::sync::Arc<crate::tier::ExpertWeights>>,
}

impl RamExpertCache {
    fn new(budget_mb: usize) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            used: 0,
            budget: budget_mb * 1024 * 1024,
            permanent: false,
            hits: 0,
            loads: 0,
            inflight: std::collections::HashMap::new(),
            admit_txs: Vec::new(),
            done_rx: None,
            rr: 0,
        }
    }

    /// One-shot bulk fill: load every expert key in `keys` into anonymous
    /// owned memory at startup. Measured motivation (2024-12-17): in static
    /// mode the mmap zero-copy miss path is fast exactly as long as the page
    /// cache keeps the 30 GB miss working set resident — and on a host where
    /// the model nearly fits RAM, that residency is a lottery. cpu1-layer
    /// cost swung between 3.3 ms (memory speed) and 9.6 ms (disk re-faults)
    /// across identical runs because Windows trims clean file pages whenever
    /// anything else pressures memory. Anonymous committed copies are the
    /// managed tier this cache was always meant to be: eviction would require
    /// pagefile write-back, which the memory manager avoids until pressure
    /// is genuinely severe, so the residency stops depending on cache luck.
    /// The overlapped unbuffered loader bypasses the file cache entirely —
    /// bytes land once in their final resting place with zero duplication.
    /// Returns the number of experts loaded; caller decides the budget gate.
    fn bulk_fill(
        &mut self,
        model: &std::sync::Arc<Model>,
        keys: &[(usize, usize)],
        shared: &SharedRamExperts,
    ) -> usize {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        // One contiguous arena for the whole tier, experts back to back.
        // Measured motivation (bigfootprobe, 2024-12-17): at the 30 GB
        // footprint this tier occupies, fragmented allocations stream at
        // 24 GB/s while one contiguous span manages 30 — and the arena is
        // the only allocation shape that can use large pages, the measured
        // cure for the small-page bandwidth decay, when the user grants
        // SeLockMemoryPrivilege. Matrix lens are uniform across experts in
        // practice; the max over keys is cheap insurance against a model
        // whose tensors break that symmetry.
        let mut lens = [0usize; 3];
        for &(l, e) in keys {
            if let Some(ml) = crate::tier::expert_mat_byte_lens(model, l, e) {
                for i in 0..3 {
                    lens[i] = lens[i].max(ml[i]);
                }
            }
        }
        if lens.iter().any(|&l| l == 0) {
            return 0;
        }
        let regions: Vec<usize> = lens.iter().map(|&l| crate::tier::AlignedBytes::alloc_total(l)).collect();
        let stride: usize = regions.iter().sum();
        // Multi-arena backing: greedy large-page chunks plus a regular
        // remainder (aged hosts cannot supply one contiguous 30+ GB large
        // allocation but still have most of the pool in smaller chunks —
        // the TLB cure applies to every byte that lands in them). Experts
        // are bin-packed in order and never straddle arenas.
        let arenas = crate::tier::AlignedBytes::arena_multi(keys.len(), stride);
        let mut placements: Vec<(usize, usize)> = Vec::with_capacity(keys.len());
        {
            let mut ai = 0usize;
            let mut off = 0usize;
            for _ in keys {
                while ai < arenas.len() && off + stride > arenas[ai].total {
                    ai += 1;
                    off = 0;
                }
                if ai >= arenas.len() {
                    break;
                }
                placements.push((ai, off));
                off += stride;
            }
        }
        if placements.len() < keys.len() {
            eprintln!(
                "[ramtier] WARNING: arena packing fit only {}/{} experts — arena tail waste exceeded slack",
                placements.len(),
                keys.len(),
            );
        }
        // Four concurrent expert loads keep the overlapped queues deep
        // without inflight memory ballooning: 4 x 109 MB live at once.
        let loaded: Vec<((usize, usize), Option<std::sync::Arc<crate::tier::ExpertWeights>>)> = keys
            .par_iter()
            .with_max_len(4)
            .enumerate()
            .map(|(ei, &key)| {
                if ei >= placements.len() {
                    return (key, None);
                }
                let (ai, base) = placements[ei];
                let offs = [base, base + regions[0], base + regions[0] + regions[1]];
                let w = crate::tier::load_expert_copy_direct_arena(model, key.0, key.1, &arenas[ai], offs)
                    .ok()
                    .map(std::sync::Arc::new);
                (key, w)
            })
            .collect();
        let mut n = 0usize;
        let mut total = 0usize;
        for (key, w) in loaded {
            let Some(w) = w else { continue };
            total += Self::entry_bytes(&w);
            if let Ok(mut sm) = shared.lock() {
                sm.insert(key, w.clone());
            }
            self.entries.insert(key, w);
            n += 1;
        }
        self.used += total;
        self.permanent = n > 0;
        eprintln!(
            "[ramtier] {n} experts resident in anonymous memory ({:.1} GB) in {:.1}s",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
        );
        n
    }

    /// Spawn the background copy workers. Each owns a clone of the model Arc
    /// and performs the mmap read + owned-copy memcpy off the decode path.
    fn spawn_worker(&mut self, model: std::sync::Arc<Model>, n_workers: usize) {
        let (done_tx, done_rx) = std::sync::mpsc::channel::<RamAdmitDone>();
        self.done_rx = Some(done_rx);
        for _ in 0..n_workers.max(1) {
            let (tx, rx) = std::sync::mpsc::channel::<(usize, usize)>();
            self.admit_txs.push(tx);
            let m2 = model.clone();
            let dtx = done_tx.clone();
            std::thread::Builder::new()
                .name("tensorhive-ram-admit".into())
                .spawn(move || {
                    while let Ok((layer, expert)) = rx.recv() {
                        // Memory-pressure throttle: the copy duplicates bytes
                        // the page cache already holds until Windows trims the
                        // mmap side, so admitting into a low-memory host turns
                        // the warmup transient into swap thrashing. Drop the
                        // admission when squeezed; the next routing of this
                        // expert simply re-requests it.
                        let throttled = matches!(free_ram_bytes(), Some(avail) if avail < 6u64 << 30);
                        let weights = if throttled {
                            None
                        } else {
                            crate::tier::load_expert_copy_direct(&m2, layer, expert)
                                .ok()
                                .map(std::sync::Arc::new)
                        };
                        if weights.is_some() {
                            // The owned copy replaces the mmap pages: drop
                            // them so the RAM tier does not double-pay memory
                            // for every expert it pins.
                            for name in [
                                format!("blk.{layer}.ffn_gate_exps.weight"),
                                format!("blk.{layer}.ffn_up_exps.weight"),
                                format!("blk.{layer}.ffn_down_exps.weight"),
                            ] {
                                if let (Ok((off, len)), Ok(t)) = (
                                    m2.expert_byte_range(&name, expert),
                                    m2.tensor(&name),
                                ) {
                                    let (shard, start, len) = m2.gguf.abs_range(t, off, len);
                                    m2.gguf.discard_range(shard, start, len);
                                }
                            }
                        }
                        let done = RamAdmitDone {
                            key: (layer, expert),
                            weights,
                        };
                        if dtx.send(done).is_err() {
                            return;
                        }
                    }
                })
                .ok();
        }
    }

    /// Total bytes of one expert copy, measured on the fly.
    fn entry_bytes(w: &crate::tier::ExpertWeights) -> usize {
        w.gate.data.len() + w.up.data.len() + w.down.data.len()
    }

    /// Drop copies while physical memory is scarce. Frequency ordering comes
    /// from the shared seen-count map; entries in flight are untouched.
    fn pressure_evict(
        &mut self,
        seen: &std::collections::HashMap<(usize, usize), u64>,
        shared: &SharedRamExperts,
        floor: u64,
        target: u64,
    ) {
        if self.permanent {
            return;
        }
        let Some(avail) = free_ram_bytes() else { return };
        if avail >= floor {
            return;
        }
        let mut victims: Vec<(usize, usize)> = self.entries.keys().copied().collect();
        victims.sort_by_key(|k| seen.get(k).copied().unwrap_or(0));
        for vk in victims {
            let cur = free_ram_bytes().unwrap_or(0);
            if cur >= target || self.entries.is_empty() {
                break;
            }
            if let Some(olde) = self.entries.remove(&vk) {
                self.used = self.used.saturating_sub(Self::entry_bytes(&olde));
                if let Ok(mut sm) = shared.lock() {
                    sm.remove(&vk);
                }
                MOE_RAM_BYTES.store(self.used as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

/// Free physical memory in bytes, or None when the OS does not say. Used to
/// size the RAM tier so the cache cannot push the host into swap.
/// Warm the page cache with exactly the expert bytes decode reads on a
/// miss: every expert range that did not receive a permanent VRAM copy.
/// Measured motivation (2024-12-17): the first generation in a process runs
/// at ~half speed because every miss faults 109 MB per expert from disk
/// mid-compute, and run-to-run variance was ~2x depending on what the page
/// cache happened to retain. The miss working set (total expert bytes minus
/// the VRAM placement) is ~30 GB on the calibration host — it fits in RAM
/// with room to spare, so one sequential pass at startup makes every token
/// warm from the start instead of depending on cache luck. Reads are
/// buffered on purpose: FILE_FLAG_NO_BUFFERING would bypass the cache this
/// pass exists to populate. Ranges are sorted and merged so the disk sees
/// long sequential spans. TENSORHIVE_WARM=0 disables; the pass is skipped
/// with a notice when the bytes do not fit in free RAM with a 6 GB reserve
/// (warming what the cache cannot keep would only cost startup time).
fn warm_miss_pages(
    model: &Model,
    placed: &std::collections::HashSet<(usize, usize)>,
) {
    let cfg = &model.cfg;
    let (nl, ne) = (cfg.n_layer, cfg.n_expert);
    if ne == 0 {
        return;
    }
    let mut ranges: Vec<(usize, u64, u64)> = Vec::new();
    for l in 0..nl {
        for e in 0..ne {
            if placed.contains(&(l, e)) {
                continue;
            }
            for suff in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                let name = format!("blk.{l}.{suff}");
                if let (Ok((off, len)), Ok(t)) =
                    (model.expert_byte_range(&name, e), model.tensor(&name))
                {
                    let (shard, start, rlen) = model.gguf.abs_range(t, off, len);
                    ranges.push((shard, start, rlen));
                }
            }
        }
    }
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    // Merge ranges that touch: consecutive experts in one tensor are
    // contiguous, so most of a layer coalesces into long sequential spans.
    let mut merged: Vec<(usize, u64, u64)> = Vec::with_capacity(ranges.len());
    for (sh, start, len) in ranges {
        if let Some(last) = merged.last_mut() {
            if last.0 == sh && start <= last.1 + last.2 + (1 << 20) {
                let end = (last.1 + last.2).max(start + len);
                last.2 = end - last.1;
                continue;
            }
        }
        merged.push((sh, start, len));
    }
    let total: u64 = merged.iter().map(|r| r.2).sum();
    let fits = match free_ram_bytes() {
        Some(avail) => total + (6u64 << 30) < avail,
        None => true,
    };
    if !fits {
        eprintln!(
            "[warm] miss working set {:.1} GB does not fit free RAM with reserve, skipping warm-up",
            total as f64 / 1e9,
        );
        return;
    }
    let t0 = std::time::Instant::now();
    let nthreads = 3usize;
    let shards: Vec<Vec<(u64, u64)>> = (0..merged.iter().map(|r| r.0).max().unwrap_or(0) + 1)
        .map(|sh| {
            merged
                .iter()
                .filter(|r| r.0 == sh)
                .map(|r| (r.1, r.2))
                .collect()
        })
        .collect();
    let handles: Vec<_> = (0..nthreads)
        .map(|tid| {
            let shards = shards.clone();
            let paths: Vec<std::path::PathBuf> = (0..shards.len())
                .filter_map(|sh| model.gguf.shard_path(sh).map(|p| p.to_path_buf()))
                .collect();
            std::thread::spawn(move || {
                let mut buf = vec![0u8; 4 << 20];
                let mut done = 0u64;
                for (sh, spans) in shards.iter().enumerate() {
                    let Some(path) = paths.get(sh) else { continue };
                    let Ok(file) = std::fs::File::open(path) else { continue };
                    // Thread-strided spans: each reader walks its own third
                    // of the file, so the three streams stay sequential.
                    for &(start, len) in spans.iter().skip(tid).step_by(nthreads) {
                        let mut off = start;
                        let end = start + len;
                        while off < end {
                            let n = buf.len().min((end - off) as usize);
                            #[cfg(windows)]
                            {
                                use crate::posread::SeekRead;
                                if file.seek_read(&mut buf[..n], off).is_err() {
                                    break;
                                }
                            }
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::FileExt;
                                if file.read_at(&mut buf[..n], off).is_err() {
                                    break;
                                }
                            }
                            off += n as u64;
                            done += n as u64;
                        }
                    }
                }
                done
            })
        })
        .collect();
    let mut read = 0u64;
    for h in handles {
        read += h.join().unwrap_or(0);
    }
    eprintln!(
        "[warm] {:.1} GB miss pages cached in {:.1}s ({:.1} GB/s)",
        read as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        read as f64 / 1e9 / t0.elapsed().as_secs_f64().max(0.01),
    );
}

/// Private commit of this process in bytes (Windows: PrivateBytes), for
/// startup-phase memory accounting.
fn self_commit_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut mc: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        mc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut mc, mc.cb) } != 0 {
            return Some(mc.PagefileUsage as u64);
        }
        None
    }
    #[cfg(unix)]
    {
        None
    }
}

fn free_ram_bytes() -> Option<u64> {
    // Single implementation lives in hwprobe (A05): platform-split there
    // covers Linux cgroup budgets and Darwin; duplicating it here would
    // reintroduce the sysinfo compile break on Apple targets.
    crate::hwprobe::free_ram_bytes()
}

enum PrefKA {
    Zc(std::sync::Arc<crate::tier::ExpertWeightsZc>),
    Copy(std::sync::Arc<crate::tier::ExpertWeights>),
}

pub struct Engine {
    /// Device buffers must drop before the model that owns the CUDA library,
    /// so this field is declared first (Rust drops fields in order).
    fwd: Option<FwdState>,
    fwd_batch: Option<FwdBatch>,
    pub model: std::sync::Arc<Model>,
    pub ctx: usize,
    pub pos: usize,
    /// Number of sequences the KV pool is sized for (continuous batching).
    pub slots: usize,
    max_blocks: usize,
    n_blocks: usize,
    /// Block table of the single-sequence path (identity: blocks 0..max_blocks).
    table: Vec<u32>,
    /// Free physical blocks of the KV pool shared by all sequences.
    free_blocks: Vec<u32>,
    /// Number of sequence tables referencing each physical block.
    block_refs: Vec<u32>,
    /// Prefix cache: chain hash -> complete block kept alive between requests.
    prefix_map: std::collections::HashMap<u64, CachedPrefix>,
    prefix_lru: std::collections::VecDeque<u64>,
    /// Physical blocks currently present in `prefix_map` (kept out of the
    /// free list until evicted and unreferenced).
    cached_phys: std::collections::HashSet<u32>,
    prefix_enabled: bool,
    /// Count of prefix block hits (blocks reused instead of recomputed).
    pub prefix_hits: u64,
    kv: Vec<KvLayer>,
    tier: ExpertTier,
    int8_kv: bool,
    /// Zero-copy MoE mode: expert matvecs read the mmap directly and the OS
    /// page cache is the only expert cache (TENSORHIVE_MOE_ZC).
    moe_zc: bool,
    /// VRAM hot-expert cache (TENSORHIVE_EXPERT_GPU_MB, default 8 GiB).
    gpu_experts: Option<GpuExpertCache>,
    /// Device slab for batch-offloaded miss experts: bump-allocated per
    /// layer, reset at the next batch pass when the interleaving
    /// norm-download sync guarantees the chains have completed.
    gpuw_slab: usize,
    gpuw_slab_bytes: usize,
    gpuw_slab_off: usize,
    /// Event ring synchronizing copy-stream weight uploads with the compute
    /// stream in the wide-miss offload pipeline.
    gpuw_events: Vec<usize>,
    gpuw_pass_idx: usize,
    gpuw_chain_evts: Vec<usize>,
    gpuw_slot_base: usize,
    gpuw_slot_bytes: usize,
    gpuw_slot_off: Vec<usize>,
    gpuw_slot_pass: Vec<i64>,
    gpuw_pref_evts: Vec<usize>,
    gpuw_pref_pass: i64,
    gpuw_prefetch: std::collections::HashMap<usize, (Vec<(usize, usize, usize, usize, usize, u32)>, usize)>,
    gpuw_ka_ring: std::collections::VecDeque<(i64, Vec<PrefKA>)>,
    batch_hs_reuse: Vec<Vec<f32>>,
    batch_flat_reuse: Vec<f32>,
    batch_out_reuse: Vec<Vec<f32>>,
    batch_merge_keepalive: Vec<Vec<f32>>,
    gpuw_idx_keepalive: Vec<(Vec<i32>, Vec<f32>)>,
    /// RAM-pinned warm-expert cache with frequency admission
    /// (TENSORHIVE_EXPERT_RAM_MB, default 28 GiB).
    ram_experts: Option<RamExpertCache>,
    /// Shared view of the RAM tier handed to the VRAM admission worker so
    /// uploads can source bytes from memory instead of the discarded mmap.
    ram_shared: SharedRamExperts,
    warmpool: Option<crate::tier::WarmPool>,
    /// Capture the decode step into a CUDA graph (dense models only).
    cuda_graph: bool,
    /// Snapshot of kernel-selection env flags (read once at construction).
    tuning: KernelTuning,
    /// Whether every matrix has a batch kernel (computed once per model).
    batch_ok: bool,
    /// All-or-nothing fit gates for device weight replicas: a partial
    /// replica set is worthless (prefill reuses weights cyclically, so a
    /// cache smaller than the full set never hits) and fatal in practice —
    /// unbounded replica growth on large dense models exhausts VRAM until
    /// the decode-time quantized upload itself cannot allocate. Computed
    /// once per model; a path that cannot hold the full set is skipped in
    /// favor of the replica-free integer GEMV.
    /// Lazily evaluated at first wide-batch use: by then the KV pool,
    /// workspace and warmup offload are allocated and the driver's free
    /// memory counter reflects reality (construction-time measurement would
    /// miss every one of those consumers).
    replica_gates: std::sync::OnceLock<(bool, bool)>,
    gate_int8_kv: bool,
    gate_cache_mb: usize,
    /// Prefer cuBLAS f16 GEMM over the dp4a batch GEMV for small batches too
    /// (continuous batching: one weight read serves every active sequence).
    prefer_f16: bool,
    prefetch_layers: usize,
    weight_prefetch_bytes: u64,
    /// Trace recorder v2 (TENSORHIVE_ROUTE_LOG2=<path>): per-layer routing
    /// events tagged with the forward-mode class (wide prefill passes vs
    /// narrow decode/verify passes), so offline cache-policy replay can
    /// filter prefill pollution instead of inheriting it.
    trace: Option<std::io::BufWriter<std::fs::File>>,
    /// Base position of the batch currently in flight (positions of its
    /// rows are base + row index; exact for single-sequence operation).
    trace_pos_base: usize,
    /// DFlash tap capture: per-layer slot index (-1 = not tapped). Empty
    /// means capture disabled. Tapped layers copy their input residual
    /// stream into the scratch below during batched forwards.
    dflash_tap_slot: Vec<i8>,
    /// Tap scratch [caprows][5*n_embd] fp32, row-major per batch row.
    dflash_tapbuf: Option<DevBuf>,
    dflash_caprows: usize,
    /// Verify-side greedy argmax mode: the batched forward runs argmax on
    /// device and downloads one u32 per row instead of the full logits
    /// matrix. Used by the dflash driver where acceptance only compares
    /// greedy ids; any consumer of actual logits must keep this off.
    batch_ids_mode: bool,
    /// Result of the last ids-mode batched forward, one id per logit row.
    pub batch_ids: Vec<u32>,
    /// Row-padded copy of the LM head weights (rows % 128) for tensor-core
    /// batched gemm, plus the padded row count. Built lazily on first use.
    head_pad: Option<(DevBuf, usize)>,
}

/// True when an existing prefill-sized workspace should be replaced by a
/// decode-sized one: the call is decode-sized and the old capacity is more
/// than 2x the needed one (and at least 64 rows).
fn should_trim_workspace(existing_cap: Option<usize>, batch: usize, slots: usize, cap: usize) -> bool {
    batch <= slots.max(4)
        && matches!(existing_cap, Some(old) if old > cap.saturating_mul(2).max(64))
}

/// One row of a mixed batch: the token to embed, its logical position in its
/// sequence, and the sequence's KV block table (must cover `pos`).
#[derive(Clone, Copy)]
pub struct BatchRow<'a> {
    pub token: u32,
    pub pos: usize,
    pub table: &'a [u32],
}

/// Paged KV state of one sequence in continuous batching.
pub struct SeqKv {
    pub table: Vec<u32>,
    pub len: usize,
}

pub static PROF_GATEUP_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_DOWN_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_ROUTER_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_TILED_TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tiled-GEMM width threshold for batch expert compute, runtime-tunable for
/// the crossover measurement: TENSORHIVE_TILED_MINW (default 8).
fn tiled_min_width() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let v = CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    let d = std::env::var("TENSORHIVE_TILED_MINW")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8)
        .max(1);
    CACHE.store(d, Ordering::Relaxed);
    d
}

/// mmap page-warming pool: the prefill copy stream faults expert file pages
/// one at a time on a single thread — measured 1.6 GB/s vs 10.5 GB/s when the
/// same pages are faulted by 8 threads in parallel (faultprobe). Workers race
/// ahead of the copy stream touching one word per page, so the HtoD copies
/// find every page already resident. Purely opportunistic: pages the warmers
/// do not reach in time are faulted by the copy exactly as before.
struct WarmPool {
    q: std::sync::Mutex<std::collections::VecDeque<(usize, usize)>>,
    cv: std::sync::Condvar,
}

static WARM_POOL: std::sync::OnceLock<&'static WarmPool> = std::sync::OnceLock::new();

fn warm_pool() -> &'static WarmPool {
    WARM_POOL.get_or_init(|| {
        let wp: &'static WarmPool = Box::leak(Box::new(WarmPool {
            q: std::sync::Mutex::new(std::collections::VecDeque::new()),
            cv: std::sync::Condvar::new(),
        }));
        let nt: usize = std::env::var("TENSORHIVE_WARM_THREADS")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        for _ in 0..nt.max(1) {
            std::thread::spawn(move || loop {
                let job = {
                    let mut g = wp.q.lock().unwrap();
                    loop {
                        if let Some(j) = g.pop_front() { break Some(j) }
                        g = wp.cv.wait(g).unwrap();
                    }
                };
                if let Some((base, len)) = job {
                    // One volatile read per 4K page; the fault is the work,
                    // the data read itself is incidental.
                    let mut p = base;
                    let end = base + len;
                    let mut acc = 0u64;
                    while p < end {
                        unsafe { acc = acc.wrapping_add((p as *const u64).read_volatile()) };
                        p += 4096;
                    }
                    std::hint::black_box(acc);
                    WARM_BYTES_DONE.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        wp
    })
}

/// Queue an mmap-backed byte range for warming ahead of its HtoD copy.
static WARM_ZC_PROD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WARM_COPY_PROD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WARM_BYTES_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WARM_BYTES_QUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn warm_range(base: *const u8, len: usize) {
    if len == 0 || std::env::var("TENSORHIVE_NO_WARM").is_ok() { return }
    let wp = warm_pool();
    if let Ok(mut g) = wp.q.lock() {
        g.push_back((base as usize, len));
        WARM_BYTES_QUEUED.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
        drop(g);
        wp.cv.notify_one();
    }
}

pub static PF_ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_LOADS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_NORMDL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_GPUW_MEMCPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_GPUW_WALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_GPUW_CHAIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_PROD_MEMCPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_HOSTPREP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_POSTMOE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_HSSPLIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_GPUW_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_GPUW_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_PREF_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_PREF_PROD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_GPU_OFFLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_WIDTH_HIST: [std::sync::atomic::AtomicU64; 9] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
];
pub static PF_MOE_RESOLVE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_RESOLVE_LOOP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_RESOLVE_TIER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_RESOLVE_TIER_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_HITCHAIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_WIDEOFF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_ROUTE_TOPK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_ALLOC_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_MOE_COMPUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_MOE_TOTAL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PF_MOE_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_ROWDOT_TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_TILED2_TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_ROWDOT2_TASKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_QACT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_SETUP_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_MERGE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// Union-inflation instrumentation: distinct experts per token per layer,
// split by pass width. Narrow passes (width <= 16) in moe_ffn_batch are
// exclusively speculative-verify passes — width-1 decode never enters the
// batch path — so the split is a clean verify/prefill discriminator.
// Ratio experts/tokens compared against top-k gives the memory-traffic
// inflation (or amortization) factor directly.
pub static PASS_NARROW_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_NARROW_TOKENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_NARROW_GPURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_NARROW_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_WIDE_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_WIDE_TOKENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASS_WIDE_GPURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Persistent expert-popularity placement.
//
// Measured on real decode traces of this model family (2024-12-17): per-layer
// routing is NOT flat — the top-3 experts of a layer cover 53-58% of its
// decode visits, while any fixed rotation captures exactly the uniform 37.5%.
// Popularity is noisy prompt-to-prompt (cross-trace hit 40-45%) but a table
// merged over diverse use transfers at 47-52% — every point of hit rate is a
// cpu1 memory-bandwidth layer (5 ms) turning into a cpu0 device layer
// (0.27 ms). The table persists next to the model file so placement improves
// with the owner's actual usage instead of a baked-in prior.
fn pop_table() -> &'static std::sync::Mutex<Vec<u32>> {
    static T: std::sync::OnceLock<std::sync::Mutex<Vec<u32>>> = std::sync::OnceLock::new();
    T.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Count one routing decision. Called from trace_route, which sits at the
/// single funnel every forward mode reports its chosen experts through.
fn pop_record(layer: usize, experts: &[usize], n_layer: usize, n_expert: usize) {
    if layer >= n_layer {
        return;
    }
    if let Ok(mut t) = pop_table().lock() {
        if t.len() != n_layer * n_expert {
            t.clear();
            t.resize(n_layer * n_expert, 0);
        }
        for &e in experts {
            if e < n_expert {
                t[layer * n_expert + e] = t[layer * n_expert + e].saturating_add(1);
            }
        }
    }
}

/// C08 calibration persistence: the measured device high-water of each
/// configuration is a fact the next plan may calibrate against. Stored as a
/// small text sidecar `<model>.gguf.peak`, one line per configuration:
/// `ctx slots kv_int8 prefill_chunk highwater_bytes planned_bytes`.
/// Append-and-dedup by rewriting the whole (tiny) file.
fn peak_persist(model: &Model, ctx: usize, slots: usize, kv_int8: bool, chunk: usize, hw: u64, planned: u64) {
    use std::io::Write;
    let Some(shard) = model.gguf.shard_path(0) else { return };
    let mut p = shard.to_path_buf();
    let ext = p
        .extension()
        .map(|e| format!("{}.peak", e.to_string_lossy()))
        .unwrap_or_else(|| "peak".to_string());
    p.set_extension(ext);
    let key = format!("{} {} {} {}", ctx, slots, kv_int8 as u8, chunk);
    let mut lines: Vec<String> = Vec::new();
    if let Ok(existing) = std::fs::read_to_string(&p) {
        for line in existing.lines() {
            if !line.starts_with(&key) && !line.is_empty() {
                lines.push(line.to_string());
            }
        }
    }
    lines.push(format!("{} {} {}", key, hw, planned));
    lines.truncate(64);
    if let Ok(mut f) = std::fs::File::create(&p) {
        let _ = writeln!(f, "{}", lines.join("
"));
    }
}

fn pop_sidecar_path(model: &Model) -> Option<std::path::PathBuf> {
    let shard = model.gguf.shard_path(0)?;
    let mut p = shard.to_path_buf();
    let ext = p
        .extension()
        .map(|e| format!("{}.pop", e.to_string_lossy()))
        .unwrap_or_else(|| "pop".to_string());
    p.set_extension(ext);
    Some(p)
}

/// Merge the persisted counts into the in-memory table at startup.
fn pop_load(model: &Model) {
    use std::io::Read;
    let Some(path) = pop_sidecar_path(model) else { return };
    let (nl, ne) = (model.cfg.n_layer, model.cfg.n_expert);
    let Ok(mut f) = std::fs::File::open(&path) else { return };
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return;
    }
    let need = 16 + nl * ne * 4;
    if buf.len() != need || &buf[0..6] != b"THPOP1" {
        return;
    }
    let fnl = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let fne = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    if fnl != nl || fne != ne {
        return;
    }
    if let Ok(mut t) = pop_table().lock() {
        t.clear();
        t.resize(nl * ne, 0);
        for i in 0..nl * ne {
            let o = 16 + i * 4;
            t[i] = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        }
    }
}

/// Persist the accumulated table next to the model. Aging: when the hottest
// entry nears u32 saturation every count halves, so recent usage slowly
/// outweighs history instead of freezing the table.
fn pop_save(model: &Model) {
    use std::io::Write;
    let Some(path) = pop_sidecar_path(model) else { return };
    let (nl, ne) = (model.cfg.n_layer, model.cfg.n_expert);
    let Ok(mut t) = pop_table().lock() else { return };
    if t.len() != nl * ne || t.iter().all(|&c| c == 0) {
        return;
    }
    if t.iter().any(|&c| c > (1 << 30)) {
        for c in t.iter_mut() {
            *c /= 2;
        }
    }
    let mut buf = Vec::with_capacity(16 + nl * ne * 4);
    buf.extend_from_slice(b"THPOP1\0\0");
    buf.extend_from_slice(&(nl as u32).to_le_bytes());
    buf.extend_from_slice(&(ne as u32).to_le_bytes());
    for c in t.iter() {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    let _ = std::fs::File::create(&path).map(|mut f| f.write_all(&buf));
}

/// Rank the experts of one layer for static placement: accumulated count
/// descending, rotation order as the tiebreak so unseen layers still spread.
pub fn pop_ranked(layer: usize, k: usize, n_layer: usize, n_expert: usize) -> Vec<usize> {
    let rotation: Vec<usize> = (0..k).map(|i| (layer + i) % n_expert).collect();
    let Ok(t) = pop_table().lock() else { return rotation };
    if t.len() != n_layer * n_expert || t.iter().all(|&c| c == 0) {
        return rotation;
    }
    // Higher count first; ties break toward the rotation position so an
    // unseen layer still spreads its picks instead of stacking expert 0.
    let mut scored: Vec<(u32, usize, usize)> = (0..n_expert)
        .map(|e| {
            let rot = (e + n_expert - layer % n_expert) % n_expert;
            (t[layer * n_expert + e], rot, e)
        })
        .collect();
    scored.sort_by_key(|&(c, rot, _)| (std::cmp::Reverse(c), rot));
    scored.into_iter().take(k).map(|(_, _, e)| e).collect()
}

impl Engine {
    pub fn new(model: Model, ctx: usize, int8_kv: bool, cache_mb: usize) -> Result<Self> {
        Self::new_shared(std::sync::Arc::new(model), ctx, int8_kv, cache_mb)
    }

    /// Build an engine on a model shared with other engines (server pool).
    /// Sharing matters on GPU: the f16 weight cache lives in `Model`, so N
    /// parallel engines do not allocate N copies of the VRAM footprint.
    pub fn new_shared(
        model: std::sync::Arc<Model>,
        ctx: usize,
        int8_kv: bool,
        cache_mb: usize,
    ) -> Result<Self> {
        Self::new_batched(model, ctx, 1, int8_kv, cache_mb)
    }

    /// Build an engine whose KV pool holds `slots` concurrent sequences of up
    /// to `ctx` tokens each, for continuous batching.
    pub fn new_batched(
        model: std::sync::Arc<Model>,
        ctx: usize,
        slots: usize,
        int8_kv: bool,
        cache_mb: usize,
    ) -> Result<Self> {
        if ctx == 0 {
            bail!("context size must be > 0");
        }
        let slots = slots.max(1);
        model.check_runnable()?;
        let max_blocks = (ctx + KV_BLOCK - 1) / KV_BLOCK;
        let n_blocks = max_blocks * slots;
        // The block pool starts completely free. The single-sequence path
        // uses the identity table over blocks 0..max_blocks directly; paged
        // sequences allocate from the pool.
        let free_blocks: Vec<u32> = (0..n_blocks as u32).rev().collect();
        let table: Vec<u32> = (0..max_blocks as u32).collect();
        let mut tier = ExpertTier::new(cache_mb);
        // Start the background expert loader so prefetch overlaps with compute.
        tier.attach_model(model.clone());
        // VRAM-expert-cache auto-sizing: the static placement budget must
        // account for everything else the card has to hold — dense tensors
        // already resident, the KV pool (scales with ctx x slots), the
        // offload slab, the batch activation planes and driver/scratch
        // headroom. The fixed 16 GiB default overcommitted VRAM at long ctx
        // (measured: ctx-4200 prefill 19.7s vs 7.5s at ctx-2100 on the same
        // prompt — WDDM paging, not compute). Query free memory now (dense
        // weights are already placed, so the query sees them) and reserve
        // the rest analytically.
        let vram_cache_auto_mb: usize = (|| {
            let cfg = &model.cfg;
            let Some(Gpu::Cuda(cu)) = model.gpu.as_ref() else { return 16384usize };
            let Some((freeb, _tot)) = cu.mem_free_total() else { return 16384usize };
            let hd: usize = if cfg.n_head > 0 { cfg.n_embd / cfg.n_head } else { 128 };
            let kv_bytes = if int8_kv {
                cfg.n_layer * (ctx * slots * cfg.n_head_kv * hd * 2 + ctx * slots * cfg.n_head_kv * 4 * 2)
            } else {
                cfg.n_layer * ctx * slots * cfg.n_head_kv * hd * 4 * 2
            };
            // Dense device-resident weights are not yet uploaded at this
            // point, so the free-memory query cannot see them — reserve
            // analytically: every non-expert tensor the device path loads.
            let mut dense_bytes: usize = 0;
            for t in &model.gguf.tensors {
                if !t.name.contains("_exps") {
                    dense_bytes += model.gguf.tensor_nbytes(t).unwrap_or(0);
                }
            }
            let slab_mb: usize = std::env::var("TENSORHIVE_GPU_OFFLOAD_SLAB_MB")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
            let chunk: usize = std::env::var("TENSORHIVE_PREFILL_CHUNK")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
            // A03: the workspace reserve comes from the same inventory the
            // planner uses — mixed-step worst-case rows, five embd planes,
            // scap-capped scores — instead of a diverging ad-hoc formula.
            let planes = {
                let inv = match crate::memplan::inventory_from_model(&model) {
                    Ok(i) => i,
                    Err(_) => return 16384usize,
                };
                let wopts = crate::memplan::MemoryOptions {
                    ctx,
                    slots,
                    prefill_chunk: chunk,
                    attn_scap: None,
                    kv_int8: int8_kv,
                    expert_cache_mb: 0,
                    vram_budget_bytes: None,
                    host_budget_bytes: None,
                };
                crate::memplan::estimate_workspace(&inv, &wopts).total_bytes as usize
            };
            let headroom = 1400usize << 20; // driver ctx, scratch, fragmentation
            let reserved = dense_bytes + kv_bytes + (slab_mb << 20) + planes + headroom;
            let avail = freeb.saturating_sub(reserved);
            let mb = avail >> 20;
            eprintln!("[vram-auto] free {:.1} GB reserved {:.1} GB (dense {:.1} kv {:.1} slab {} planes {:.1}) -> expert cache {} MB",
                freeb as f64 / 1e9, reserved as f64 / 1e9, dense_bytes as f64 / 1e9, kv_bytes as f64 / 1e9, slab_mb, planes as f64 / 1e9, mb);
            mb
        })();
        // RAM-expert-tier auto-sizing: the useful ceiling is the expert bytes
        // the VRAM cache cannot hold — anything beyond that is pure memory
        // pressure. The floor is what the host can spare after the
        // proportional OS reserve (hwprobe). On the 64 GB development machine
        // this reproduces the historical ~28 GiB behavior automatically;
        // small laptops get a few GiB, big servers scale up.
        // TENSORHIVE_EXPERT_RAM_MB overrides.
        let ram_tier_auto_mb: usize = (|| {
            let mut expert_bytes: u64 = 0;
            for t in &model.gguf.tensors {
                if t.name.contains("_exps") {
                    expert_bytes += model.gguf.tensor_nbytes(t).unwrap_or(0) as u64;
                }
            }
            if expert_bytes == 0 {
                return 0usize; // dense model: the tier has nothing to hold
            }
            let vram_bytes = (vram_cache_auto_mb as u64) << 20;
            let need = expert_bytes.saturating_sub(vram_bytes);
            let free = crate::hwprobe::free_ram_bytes().unwrap_or(0);
            let spare = free.saturating_sub(crate::hwprobe::os_reserve_bytes());
            let mb = need.min(spare) >> 20;
            eprintln!("[ram-auto] experts {:.1} GB vram-cover {:.1} GB -> need {:.1} GB, host spare {:.1} GB -> tier {} MB",
                expert_bytes as f64 / 1e9, vram_bytes as f64 / 1e9, need as f64 / 1e9, spare as f64 / 1e9, mb);
            mb as usize
        })();
        let model_for_warm = model.clone();
        let tuning = KernelTuning::from_env();
        let batch_ok = batch_supported_model(&model);
        Ok({
            let mut eng = Self {
                fwd: None,
                fwd_batch: None,
                model,
                ctx,
                pos: 0,
                slots,
                max_blocks,
                n_blocks,
                table,
                free_blocks,
                block_refs: vec![0; n_blocks],
                prefix_map: std::collections::HashMap::new(),
                prefix_lru: std::collections::VecDeque::new(),
                cached_phys: std::collections::HashSet::new(),
                prefix_enabled: true,
                prefix_hits: 0,
                kv: Vec::new(),
                tier,
                int8_kv,
                moe_zc: std::env::var("TENSORHIVE_MOE_ZC").is_ok() || std::env::var("TENSORHIVE_MOE_COPY").is_err(),
                gpu_experts: {
                    // Default 16 GiB of expert cache: the 24 GB card holds
                    // ~3.5 GB of dense weights + KV/activations, leaving most
                    // of VRAM for hot experts — every resident expert saves a
                    // 100 MB RAM/disk read per use.
                    let mb = std::env::var("TENSORHIVE_EXPERT_GPU_MB")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(vram_cache_auto_mb);
                    if mb > 0 { Some(GpuExpertCache::new(mb)) } else { None }
                },
                gpuw_slab: 0,
                gpuw_slab_bytes: 0,
                gpuw_slab_off: 0,
            gpuw_events: Vec::new(),
            gpuw_pass_idx: 0,
            gpuw_chain_evts: Vec::new(),
            gpuw_slot_base: 0,
            gpuw_slot_bytes: 0,
            gpuw_slot_off: Vec::new(),
            gpuw_slot_pass: Vec::new(),
            gpuw_pref_evts: Vec::new(),
            gpuw_pref_pass: -1,
            gpuw_prefetch: std::collections::HashMap::new(),
            gpuw_ka_ring: std::collections::VecDeque::new(),
            batch_hs_reuse: Vec::new(),
            batch_flat_reuse: Vec::new(),
            batch_out_reuse: Vec::new(),
            batch_merge_keepalive: Vec::new(),
                gpuw_idx_keepalive: Vec::new(),
                ram_experts: {
                    // The RAM tier turns the expert working set into owned
                    // copies immune to page-cache eviction; combined with the
                    // VRAM tier the whole MoE fits memory-resident, so no
                    // expert read ever touches the SSD twice.
                    let mb = std::env::var("TENSORHIVE_EXPERT_RAM_MB")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(ram_tier_auto_mb);
                    if mb > 256 { Some(RamExpertCache::new(mb)) } else { None }
                },
                warmpool: if std::env::var("TENSORHIVE_MOE_ZC").is_ok() || std::env::var("TENSORHIVE_MOE_COPY").is_err() {
                    Some(crate::tier::WarmPool::spawn(model_for_warm, 4))
                } else {
                    None
                },
                cuda_graph: true,
                tuning,
                batch_ok,
                replica_gates: std::sync::OnceLock::new(),
                gate_int8_kv: int8_kv,
                gate_cache_mb: cache_mb,
                prefer_f16: false,
                prefetch_layers: 0,
                weight_prefetch_bytes: 0,
                trace: None,
                trace_pos_base: 0,
                dflash_tap_slot: Vec::new(),
                dflash_tapbuf: None,
                dflash_caprows: 0,
                batch_ids_mode: false,
                batch_ids: Vec::new(),
                head_pad: None,
                ram_shared: std::sync::Arc::new(std::sync::Mutex::new(
                    std::collections::HashMap::new(),
                )),
            };
            // Use the device-resident forward when the CUDA kernels are
            // available (int8 KV included).
            if let Some(Gpu::Cuda(cu)) = eng.model.gpu.as_ref() {
                if cu.device_ready() {
                    eng.fwd = FwdState::new(cu, &eng.model, ctx, slots, int8_kv);
                }
            }
            // Auto-derive the static placement depth from the VRAM expert-cache
            // budget when the env override is unset. Without this the default
            // was ZERO placed experts: the ramtier working-set estimate then
            // covered all 48.9 GB of experts, never fit free RAM with reserve,
            // and the engine silently fell back to disk-reread zero-copy decode
            // (~0.8 tok/s vs 5.3 with placement). The fill is rank-interleaved
            // and budget-capped internally, so over-requesting is safe; the
            // 0.9 headroom divisor matches static_fill's own budget gate.
            let static_per_layer: usize = std::env::var("TENSORHIVE_STATIC_PER_LAYER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    let cfg = &eng.model.cfg;
                    if cfg.n_expert == 0 || cfg.n_layer == 0 {
                        return 0;
                    }
                    let per_expert: u64 = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                        .iter()
                        .map(|s| {
                            eng.model
                                .tensor(&format!("blk.0.{s}"))
                                .and_then(|t| eng.model.gguf.tensor_nbytes(t))
                                .map(|n| n as u64 / cfg.n_expert as u64)
                                .unwrap_or(0)
                        })
                        .sum();
                    let budget = eng.gpu_experts.as_ref().map(|c| c.budget).unwrap_or(0) as u64;
                    if per_expert == 0 || budget == 0 {
                        return 0;
                    }
                    let slots = budget * 9 / 10 / per_expert;
                    // Round up: rank-interleaved truncation makes over-requesting
                    // safe, and rounding down would strand budget on the floor.
                    let nl = cfg.n_layer as u64;
                    ((slots + nl - 1) / nl).min(cfg.n_expert as u64) as usize
                });
            if static_per_layer > 0 && eng.fwd.is_some() {
                pop_load(&eng.model);
                if let (Some(cache), Some(Gpu::Cuda(cu))) =
                    (eng.gpu_experts.as_mut(), eng.model.gpu.as_ref())
                {
                    cache.static_fill(&eng.model, cu, static_per_layer);
                    if std::env::var("TENSORHIVE_MEMDEBUG").is_ok() {
                        eprintln!("[mem] after static fill: commit {:.1} GB free-ram {:.1} GB",
                            self_commit_bytes().unwrap_or(0) as f64 / 1e9,
                            free_ram_bytes().unwrap_or(0) as f64 / 1e9);
                    }
                }
            }
            // Attention-weight preload: the lazy device-cache path pays a
            // synchronous pageable cuMemcpy per projection inside the FIRST
            // prefill's attention segment — a fixed ~1.2 s warmup cost that
            // does not shrink with batch width. Spawn parallel upload threads
            // here so the copies overlap the disk-bound ramtier fill below
            // (PCIe is otherwise idle during it); whatever the race leaves
            // unfinished falls back to the lazy path at exactly today's cost.
            if eng.fwd.is_some()
                && eng.model.gpu.is_some()
                && std::env::var("TENSORHIVE_NO_ATTN_PRELOAD").is_err()
            {
                let model = eng.model.clone();
                std::thread::spawn(move || {
                    let t0 = std::time::Instant::now();
                    let nl = model.cfg.n_layer as usize;
                    let mut names: Vec<String> = Vec::with_capacity(nl * 4 + 1);
                    for l in 0..nl {
                        names.push(format!("blk.{l}.attn_q.weight"));
                        names.push(format!("blk.{l}.attn_k.weight"));
                        names.push(format!("blk.{l}.attn_v.weight"));
                        names.push(format!("blk.{l}.attn_output.weight"));
                        // Dense FFN projections are the bulk of the bytes of a
                        // dense model; leaving them to the lazy path serializes
                        // their pageable copies inside the first prefill.
                        for ffn in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                            let n = format!("blk.{l}.{ffn}");
                            if model.has(&n) {
                                names.push(n);
                            }
                        }
                    }
                    if model.has("output.weight") {
                        names.push("output.weight".to_string());
                    } else if model.has("token_embd.weight") {
                        // Tied LM head: the vocab projection reads the
                        // embedding table every decode step.
                        names.push("token_embd.weight".to_string());
                    }
                    if !matches!(model.gpu.as_ref(), Some(Gpu::Cuda(_))) {
                        return;
                    }
                    let nthr = 8usize;
                    let mut handles = Vec::with_capacity(nthr);
                    let shared_names = std::sync::Arc::new(names);
                    for part in 0..nthr {
                        let model = model.clone();
                        let names = shared_names.clone();
                        handles.push(std::thread::spawn(move || {
                            let Some(Gpu::Cuda(cu)) = model.gpu.as_ref() else {
                                return 0;
                            };
                            // One pinned-staging pipeline per thread: uploads
                            // overlap the mmap page-in with copy-engine DMA
                            // instead of serializing in the pageable driver
                            // bounce path (~2 GB/s aggregate measured).
                            let mut done = 0usize;
                            let mut idx = part;
                            while idx < names.len() {
                                let name = &names[idx];
                                if let Ok(t) = model.tensor(name) {
                                    let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                                    let cols = t.dims[0] as usize;
                                    if let Ok(bytes) = model.gguf.tensor_bytes(t) {
                                        if cu.preload_quant_weight(name, rows, cols, t.dtype, bytes) {
                                            done += 1;
                                        }
                                    }
                                }
                                idx += nthr;
                            }
                            done
                        }));
                    }
                    let done: usize = handles.into_iter().filter_map(|h| h.join().ok()).sum();
                    if std::env::var("TENSORHIVE_MEMDEBUG").is_ok() || std::env::var("TENSORHIVE_PHASE").is_ok() {
                        eprintln!("[preload] attn weights {done}/{} in {:.1} ms",
                            shared_names.len(), t0.elapsed().as_secs_f64() * 1000.0);
                    }
                });
            }
            // Resident miss bytes, in order of preference: anonymous managed
            // copies (TENSORHIVE_RAMTIER, default on in static mode when the
            // working set fits with reserve) or a page-cache warming pass.
            let static_mode = eng
                .gpu_experts
                .as_ref()
                .map(|c| c.static_mode)
                .unwrap_or(false);
            let placed: std::collections::HashSet<(usize, usize)> = eng
                .gpu_experts
                .as_ref()
                .map(|c| {
                    c.entries
                        .iter()
                        .filter(|(_, e)| e.permanent)
                        .map(|(&k, _)| k)
                        .collect()
                })
                .unwrap_or_default();
            let cfg = &eng.model.cfg;
            let miss_keys: Vec<(usize, usize)> = if cfg.n_expert > 0 {
                (0..cfg.n_layer)
                    .flat_map(|l| (0..cfg.n_expert).map(move |e| (l, e)))
                    .filter(|k| !placed.contains(k))
                    .collect()
            } else {
                Vec::new()
            };
            // Per-expert bytes from the tensor table (model-specific), not
            // a hardcoded Mixtral constant: one expert is 1/n_expert of each
            // 3-D expert tensor per layer.
            let per_expert: u64 = if cfg.n_expert > 0 && !miss_keys.is_empty() {
                let l0 = miss_keys[0].0;
                ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
                    .iter()
                    .map(|s| {
                        eng.model
                            .tensor(&format!("blk.{l0}.{s}"))
                            .and_then(|t| eng.model.gguf.tensor_nbytes(t))
                            .map(|n| n as u64 / cfg.n_expert as u64)
                            .unwrap_or(0)
                    })
                    .sum()
            } else {
                0
            };
            let est_bytes = miss_keys.len() as u64 * per_expert;
            // Default off, measured 2024-12-17: 30 GB of anonymous tier
            // memory plus the WDDM backing charge of a nearly-full 24 GB
            // card overcommits this host (process commit 49.5 GB, system
            // free ~0), and the tier's pages end up in the pagefile it was
            // built to avoid — decode ran SLOWER with it (3.1-3.4 tok/s)
            // than the mmap zero-copy path it replaced (4.4). It remains the
            // right design on hosts with headroom (or smaller VRAM use),
            // hence opt-in rather than deleted.
            // Default flip, measured 2024-12-17 post-privilege: with large
            // pages the arena tier streams expert bytes at ~58 GB/s (vs
            // ~28-30 through 4 KiB pages at this footprint — TLB/page-walk
            // scaling was the wall all along) AND wins both interleaved
            // decode pairs (5.6 vs 4.6, 4.3 vs 4.0 tok/s), plus it is
            // non-pageable so the residency lottery is gone by construction.
            // Without the privilege the probe fails and the zero-copy mmap
            // path remains the default, as before.
            let ramtier_on = std::env::var("TENSORHIVE_RAMTIER")
                .map(|v| v != "0")
                .unwrap_or_else(|_| crate::tier::large_pages_available());
            let fits = match free_ram_bytes() {
                Some(avail) => est_bytes + (10u64 << 30) < avail,
                None => false,
            };
            let mut tiered = false;
            if ramtier_on && !miss_keys.is_empty() && eng.fwd.is_some() {
                if fits {
                    if let Some(rc) = eng.ram_experts.as_mut() {
                        // The bulk fill is the whole cache: raise the budget
                        // past it so the adaptive eviction never fires, and
                        // skip the background workers — there is nothing
                        // left to admit.
                        rc.budget = est_bytes as usize + (1 << 30);
                        let shared = eng.ram_shared.clone();
                        let model = eng.model.clone();
                        rc.bulk_fill(&model, &miss_keys, &shared);
                        tiered = rc.entries.len() == miss_keys.len();
                        if std::env::var("TENSORHIVE_MEMDEBUG").is_ok() {
                            eprintln!("[mem] after bulk fill: commit {:.1} GB free-ram {:.1} GB",
                                self_commit_bytes().unwrap_or(0) as f64 / 1e9,
                                free_ram_bytes().unwrap_or(0) as f64 / 1e9);
                        }
                    }
                } else {
                    eprintln!(
                        "[ramtier] miss working set ~{:.1} GB + reserve does not fit free RAM, using mmap zero-copy",
                        est_bytes as f64 / 1e9,
                    );
                }
            }
            let warm_on = std::env::var("TENSORHIVE_WARM")
                .map(|v| v != "0")
                .unwrap_or(true);
            if warm_on && !tiered && eng.fwd.is_some() {
                warm_miss_pages(&eng.model, &placed);
            }
            // Startup transients (static-fill staging, warming buffers) have
            // no reuse in static mode: return every pooled byte to the OS so
            // the commit charge reflects only the live working set.
            crate::tier::drain_pool();
            if std::env::var("TENSORHIVE_MEMDEBUG").is_ok() {
                eprintln!("[mem] after drain: commit {:.1} GB free-ram {:.1} GB",
                    self_commit_bytes().unwrap_or(0) as f64 / 1e9,
                    free_ram_bytes().unwrap_or(0) as f64 / 1e9);
            }
            // Background expert-upload worker: admissions are decided in the
            // decode loop but the 100 MB disk+PCIe transfer happens here, so
            // a cache fill never stalls token generation. Static mode has no
            // admissions, so it spawns no worker.
            if eng.fwd.is_some() {
                if let Some(cache) = eng.gpu_experts.as_mut() {
                    if !cache.static_mode {
                        cache.spawn_worker(eng.model.clone(), eng.ram_shared.clone());
                    }
                }
            }
            if let Some(rc) = eng.ram_experts.as_mut() {
                rc.spawn_worker(eng.model.clone(), 2);
            }
            // Eager offload setup: pinning the 36 GB arena (cudaHostRegister)
            // plus the slab allocation costs 1.4-1.6 s of device-wide paging.
            // Done lazily at the first wide layer it lands inside the first
            // pass's critical path; here it overlaps with the startup the
            // user already pays once per process.
            if eng.fwd.is_some() && eng.gpuw_slab == 0 {
                if let Some(Gpu::Cuda(cu)) = eng.model.gpu.as_ref() {
                    {
                        let spans = crate::tier::arena_spans();
                        let mut nreg = 0usize;
                        for (abase, atotal) in &spans {
                            let rc = cu.host_register(*abase as *mut std::ffi::c_void, *atotal);
                            if rc == 0 {
                                nreg += 1;
                            } else {
                                eprintln!("[gpuw] arena span {:x}+{:#x} register failed rc={rc}", abase, atotal);
                            }
                        }
                        if nreg > 0 {
                            eprintln!("[gpuw] {nreg}/{} arena span(s) registered for async offload DMA", spans.len());
                        }
                    }
                    let slab_mb: usize = std::env::var("TENSORHIVE_GPU_OFFLOAD_SLAB_MB")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
                    if let Some(p) = cu.alloc_raw(slab_mb << 20) {
                        eng.gpuw_slab = p as usize;
                        eng.gpuw_slab_bytes = slab_mb << 20;
                        eprintln!("[gpuw] offload slab {slab_mb} MB");
                    }
                }
            }
            eng
        })
    }

    /// Total number of token slots in the KV pool.
    fn cap_tokens(&self) -> usize {
        self.n_blocks * KV_BLOCK
    }

    fn kv_bytes_formula(&self) -> usize {
        let cfg = &self.model.cfg;
        let hd = cfg.head_dim();
        let cap = self.cap_tokens();
        if self.int8_kv {
            cfg.n_layer * (cap * cfg.n_head_kv * hd * 2 + cap * cfg.n_head_kv * 4 * 2)
        } else {
            cfg.n_layer * cap * cfg.n_head_kv * hd * 4 * 2
        }
    }

    /// Host KV arrays are only allocated when a CPU forward actually runs, so
    /// a CUDA engine does not pay for a second copy of the context.
    fn ensure_cpu_kv(&mut self) {
        if self.kv.is_empty() {
            let hd = self.model.cfg.head_dim();
            let n_kv = self.model.cfg.n_head_kv;
            let cap = self.cap_tokens();
            self.kv = (0..self.model.cfg.n_layer)
                .map(|_| KvLayer::new(n_kv, hd, cap, self.int8_kv))
                .collect();
        }
    }

    /// Enable read-ahead of dense weights N layers before use (SSD tier).
    pub fn set_prefetch(&mut self, layers: usize) {
        self.prefetch_layers = layers;
    }

    pub fn kv_bytes(&self) -> usize {
        if let Some(f) = &self.fwd {
            return f.kv_bytes;
        }
        if self.kv.is_empty() {
            return self.kv_bytes_formula();
        }
        self.kv.iter().map(|l| l.bytes()).sum()
    }

    /// Reset position and KV cache for a new request (server mode).
    /// True when another thread asked to stop (e.g. the HTTP client left).
    fn cancelled(params: &GenParams) -> bool {
        params
            .cancel
            .as_ref()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false)
    }

    /// Let small batches use the cuBLAS f16 GEMM path as well. Continuous
    /// batching wants this: a decode step is one GEMM over the whole batch,
    /// and cuBLAS streams the f16 weights far closer to HBM speed than the
    /// dp4a batch GEMV does.
    pub fn set_prefer_f16(&mut self, on: bool) {
        self.prefer_f16 = on;
    }

    /// Whether the f16 weight replica can fit inside the device budget
    /// together with the KV pool and the prefill workspace. Used to choose
    /// the continuous-batching GEMM path instead of falling into a partially
    /// built f16 cache for models like Devstral 24B.
    pub fn prefer_f16_fits(&self) -> bool {
        if self.model.cfg.is_moe() {
            return false;
        }
        let cu = match self.model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) if c.device_ready() => c,
            _ => return false,
        };
        let Ok(inv) = crate::memplan::inventory_from_model(&self.model) else {
            return false;
        };
        let budget = cu.budget_mb() as u64 * 1048576;
        let prefill_chunk = std::env::var("TENSORHIVE_PREFILL_CHUNK")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
        let opts = crate::memplan::MemoryOptions {
            ctx: self.ctx,
            slots: self.slots,
            prefill_chunk,
            attn_scap: None,
            kv_int8: self.int8_kv,
            expert_cache_mb: 0,
            vram_budget_bytes: Some(budget),
            host_budget_bytes: None,
        };
        let p = crate::memplan::plan(inv, opts);
        let reserve = 256u64 * 1024 * 1024;
        p.inventory.f16_weight_bytes
            .saturating_add(p.kv_pool_bytes)
            .saturating_add(p.workspace.total_bytes)
            .saturating_add(reserve)
            <= budget
    }

    /// Enable or disable CUDA-graph capture of the decode step.
    pub fn set_cuda_graph(&mut self, on: bool) {
        self.cuda_graph = on;
        if let Some(f) = self.fwd.as_mut() {
            f.graph = None;
        }
    }

    pub fn reset(&mut self) {
        // A captured graph points at the old KV buffers.
        if let Some(f) = self.fwd.as_mut() {
            f.graph = None;
        }
        // Return every block to the pool and hand the default sequence the
        // identity table again. Host KV arrays keep their allocation: future
        // positions are overwritten before any attention reads them.
        self.free_blocks = (0..self.n_blocks as u32).rev().collect();
        for r in self.block_refs.iter_mut() {
            *r = 0;
        }
        self.prefix_map.clear();
        self.prefix_lru.clear();
        self.cached_phys.clear();
        self.table = (0..self.max_blocks as u32).collect();
        self.pos = 0;
    }

    pub fn tier_hits(&self) -> u64 {
        self.tier.stats.hits
    }
    pub fn tier_misses(&self) -> u64 {
        self.tier.stats.misses
    }
    pub fn advised_bytes(&self) -> u64 {
        self.tier.stats.advised_bytes
    }

    fn linear(&self, name: &str, x: &[f32], bias: Option<&str>) -> Result<Vec<f32>> {
        let mut out = self.model.matvec(name, x)?;
        if let Some(b) = bias {
            if let Some(bias) = self.model.small(b) {
                for (o, b) in out.iter_mut().zip(bias.iter()) {
                    *o += *b;
                }
            }
        }
        Ok(out)
    }

    fn dense_ffn(&self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let gate = self.model.matvec(&format!("blk.{l}.ffn_gate.weight"), x)?;
        let up = self.model.matvec(&format!("blk.{l}.ffn_up.weight"), x)?;
        let mut act = vec![0f32; gate.len()];
        let use_gelu = self.model.cfg.activation == "gelu";
        for i in 0..gate.len() {
            act[i] = if use_gelu { gelu(gate[i]) } else { silu(gate[i]) } * up[i];
        }
        self.model.matvec(&format!("blk.{l}.ffn_down.weight"), &act)
    }


    /// Trace recorder v2: one line per (pass, layer) routing event,
    /// mode-tagged. 'P' = wide pass (prefill-class: touches most experts
    /// once, pollutes cache evidence); 'D' = narrow pass (decode/verify).
    /// The P/D split exists because replay without it inherits ~50%
    /// prefill pollution and invents hit rates ~20 points too high
    /// (MoE-Infinity capture-report lesson).
    fn trace_route(&mut self, mode: u8, pos: usize, layer: usize, experts: &[usize]) {
        use std::io::Write;
        pop_record(layer, experts, self.model.cfg.n_layer, self.model.cfg.n_expert);
        if self.trace.is_none() {
            static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            let Some(path) = PATH.get_or_init(|| std::env::var("TENSORHIVE_ROUTE_LOG2").ok()) else {
                return;
            };
            match std::fs::File::create(path) {
                Ok(f) => {
                    let mut w = std::io::BufWriter::new(f);
                    let cfg = &self.model.cfg;
                    let _ = writeln!(
                        w,
                        "#thtr2 layers={} experts={} topk={}",
                        cfg.n_layer, cfg.n_expert, cfg.n_expert_used
                    );
                    self.trace = Some(w);
                }
                Err(_) => return,
            }
        }
        if let Some(w) = self.trace.as_mut() {
            let ids: Vec<String> = experts.iter().map(|e| e.to_string()).collect();
            let _ = writeln!(w, "{} {} {} {}", mode as char, pos, layer, ids.join(","));
        }
    }

    /// Mixed MoE FFN: VRAM-cached experts run their whole chain on the GPU,
    /// the rest compute on the CPU tier concurrently. The scaled results
    /// accumulate in f.ff on device; the caller adds f.x += f.ff.
    fn moe_ffn_mixed(
        &mut self,
        cu: &crate::cuda::Cuda,
        f: &mut FwdState,
        l: usize,
        h: &[f32],
    ) -> Result<()> {
        let cfg = self.model.cfg.clone();
        let prof = std::env::var("TENSORHIVE_MOE_PROF").is_ok();
        let t_mixed = std::time::Instant::now();
        let t_r = std::time::Instant::now();
        let router = self.model.matvec_small(&format!("blk.{l}.ffn_gate_inp.weight"), h)?;
        if l == 0 && std::env::var("TENSORHIVE_DEBUG_ROUTER").is_ok() {
            static ONCE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = ONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n == 0 || n == 5 {
                eprintln!("[dbg] call{n}");
                eprintln!("[dbg] l0 router logits: {:?}", router);
                eprintln!("[dbg] l0 h norm: {:.6} first8: {:?}", h.iter().map(|v| v*v).sum::<f32>().sqrt(), &h[..8]);
            }
            if n < 6 {
                let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
                if std::fs::write(format!("h_l0_call{n}.bin"), bytes).is_ok() {
                    eprintln!("[dump] h l0 call{n} written");
                }
            }
        }
        if prof {
            MOE_T_ROUTER.fetch_add(t_r.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            MOE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut probs = router;
        softmax(&mut probs);
        let k = cfg.n_expert_used.min(cfg.n_expert);
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        // Research knob: experts removed from the pool keep their file
        // numbering and can never be routed to (docs/CORE-SLICING-CONCEPT).
        if !crate::slice::drop_experts().is_empty() {
            order.retain(|&e| !crate::slice::drop_experts().contains(&(l, e)));
        }
        order.truncate(k);
        // Decode-only top-k reduction knob: see moe_ffn.
        if let Ok(v) = std::env::var("TENSORHIVE_TOPK_DECODE") {
            if let Ok(kd) = v.parse::<usize>() {
                if kd >= 1 && kd < order.len() {
                    order.truncate(kd);
                }
            }
        }
        // Mixtral renormalizes the selected expert weights so they sum to 1
        // (mistral-inference and HF modeling_mixtral both divide by the top-k
        // probability mass). Skipping this scales every expert contribution
        // down by the unselected mass and destroys the hidden state.
        let wsum: f32 = order.iter().map(|&e| probs[e]).sum();
        let wnorm = if cfg.expert_weights_norm {
            if wsum > 0.0 { wsum } else { 1.0 }
        } else {
            1.0
        };
        self.tier.observe(l, &order);
        self.trace_route(b'D', self.pos, l, &order);
        if let Some(cache) = self.gpu_experts.as_mut() {
            cache.lcnu_observe(l, &order, cfg.n_expert);
        }
        if std::env::var("TENSORHIVE_ROUTE_LOG").is_ok() {
            use std::sync::OnceLock;
            static LOG: OnceLock<std::sync::Mutex<std::fs::File>> = OnceLock::new();
            let m = LOG.get_or_init(|| {
                std::sync::Mutex::new(std::fs::File::create("route_log.txt").unwrap())
            });
            if let Ok(mut f) = m.lock() {
                use std::io::Write;
                let _ = writeln!(f, "{} {} {}", self.pos, l, order.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(","));
            }
        }
        // Warming is counterproductive when the disk is saturated (measured: 0.09 tok/s
        // with warming vs 0.125 without): prefetching cannot create bandwidth, it only
        // spends it on mispredicted experts. Opt-in via TENSORHIVE_MOE_WARM.
        if self.moe_zc && std::env::var("TENSORHIVE_MOE_WARM").is_ok() {
            // Warm the whole pipeline: current layer's picks (the race between
            // the warmer and the compute fault still saves seek time), the
            // predictor's guess for the next few layers, and — near the end of
            // the token — the first layers of the NEXT token, whose experts
            // correlate with this token's.
            let mut warmset: Vec<usize> = order.clone();
            for e in self.tier.predict(l, 8, 0.3) {
                if !warmset.contains(&e) { warmset.push(e); }
            }
            self.warm_experts(l, &warmset);
            for ahead in 1..=4usize {
                let nl = (l + ahead) % cfg.n_layer;
                let nw = self.tier.predict(nl, 4, 0.22);
                if !nw.is_empty() {
                    self.warm_experts(nl, &nw);
                }
            }
        }
        let embd = cfg.n_embd;
        if self.gpu_experts.is_none() {
            let ff = self.moe_ffn(l, h)?;
            if !cu.upload(&f.ff, &ff) {
                bail!("expert result upload failed at layer {l}");
            }
            return Ok(());
        }
        let mut cpu_jobs: Vec<(usize, f32)> = Vec::new();
        let mut gpu_keys: Vec<(usize, f32)> = Vec::new();
        let mut gpu_pending: Vec<(usize, usize)> = Vec::new();
        {
            let cache = self.gpu_experts.as_mut().unwrap();
            if cache.scratch_down.is_none() {
                let alloc = |n: usize| -> Result<DevBuf> {
                    cu.alloc_buf(n * 4).ok_or_else(|| anyhow::anyhow!("expert scratch alloc failed"))
                };
                cache.scratch_down = Some(alloc(embd)?);
                cache.scratch_cpu = Some(alloc(embd)?);
            }
            cache.clock += 1;
            // Decayed-LFU: halve the frequency counts every 32 tokens (one
            // clock tick per layer). Without decay the counts are cumulative
            // forever, the hysteresis bar rises with them, and the cache
            // fossilizes on whichever experts happened to be hot in the
            // first tokens — the measured hit rate then decays with every
            // topic drift. Halving keeps frequency recency-weighted while
            // stable hot experts stay hot (their counts regrow every token).
            if cache.clock % 1792 == 0 {
                cache.seen.retain(|_, c| {
                    *c /= 2;
                    *c > 0
                });
            }
            // Land completed background uploads first: an expert uploaded in
            // the shadow of earlier compute becomes GPU-resident here, at a
            // point where the pipeline is already drained by the h download.
            if cache.done_rx.is_some() {
                let mut done: Vec<AdmitDone> = Vec::new();
                if let Some(rx) = cache.done_rx.as_ref() {
                    while let Ok(d) = rx.try_recv() {
                        done.push(d);
                    }
                }
                for d in done {
                    cache.inflight.remove(&d.key);
                    if d.failed {
                        continue;
                    }
                    if cache.used + d.bytes > cache.budget * 9 / 10 {
                        cache.filled = true;
                    }
                    while cache.used + d.bytes > cache.budget * 9 / 10 && !cache.entries.is_empty() {
                        let victim = cache.lcnu_victim(cfg.n_layer, cfg.n_expert, cfg.n_expert_used.min(cfg.n_expert), d.key);
                        let Some(vk) = victim else { break };
                        if vk == d.key { break; }
                        if let Some(old) = cache.entries.remove(&vk) {
                            cu.free_raw(old.gate.0);
                            cu.free_raw(old.up.0);
                            cu.free_raw(old.down.0);
                            cache.used = cache.used.saturating_sub(old.bytes);
                            // An evicted expert keeps nothing of its frequency:
                            // otherwise its stale seen count instantly clears
                            // the hysteresis bar and it ping-pongs straight
                            // back in, evicting another victim whose own stale
                            // count does the same — the measured 25-admissions-
                            // per-token churn that cost as much bandwidth as
                            // the compute itself.
                            cache.seen.remove(&vk);
                        }
                    }
                    if cache.used + d.bytes <= cache.budget {
                        cache.used += d.bytes;
                        cache.entries.insert(
                            d.key,
                            GpuExpertEntry {
                                gate: d.gate,
                                up: d.up,
                                down: d.down,
                                bytes: d.bytes,
                                last_use: cache.clock,
                                uses: 0,
                                permanent: false,
                            },
                        );
                    } else {
                        cu.free_raw(d.gate.0);
                        cu.free_raw(d.up.0);
                        cu.free_raw(d.down.0);
                    }
                }
            }
            gpu_pending.clear();
            for &e in &order {
                let key = (l, e);
                let seen_count = cache.seen.get(&key).copied().unwrap_or(0) + 1;
                cache.seen.insert(key, seen_count);
                if prof {
                    if let Ok(mut g) = MOE_FREQ.lock() {
                        *g.get_or_insert_with(std::collections::HashMap::new).entry(key).or_insert(0) += 1;
                    }
                }
                let resident = cache.entries.contains_key(&key);
                let use_gpu = resident;
                if !resident && !cache.inflight.contains_key(&key) {
                    if cache.expert_bytes == 0 {
                        if let Ok((_dt, _c, _r, gb)) = self
                            .model
                            .expert_matrix_raw(&format!("blk.{l}.ffn_gate_exps.weight"), e)
                        {
                            // gate/up/down share the element count.
                            cache.expert_bytes = gb.len() * 3;
                        }
                    }
                    // Empty slots cost nothing to fill: admit on first sight
                    // while the cache has room. Once full, hysteresis — only
                    // displace a resident when the candidate is clearly
                    // hotter, or medium-temperature experts churn the cache
                    // paying upload cost they never earn back. The upload
                    // itself runs on the worker thread; until it lands the
                    // expert computes on the CPU as before.
                    let inflight_bytes: usize = cache.inflight.values().sum();
                    let cap = (cache.budget / cache.expert_bytes.max(1)).max(1);
                    let has_room = !cache.filled
                        && cache.entries.len() + cache.inflight.len() < cap
                        && cache.used + inflight_bytes < cache.budget * 9 / 10;
                    let coldest_seen = cache
                        .entries
                        .iter()
                        .map(|(k, _)| cache.seen.get(k).copied().unwrap_or(0))
                        .min()
                        .unwrap_or(0);
                    // Steady state: displacement must be clearly profitable —
                    // the candidate pays a 100 MB upload, so it has to be both
                    // absolutely proven (6+ sightings) and decisively hotter
                    // than the coldest resident it would evict.
                    if !cache.static_mode
                        && cache.inflight.len() < 24
                        && (has_room || (seen_count >= 6 && seen_count >= coldest_seen + 3))
                    {
                        cache.inflight.insert(key, cache.expert_bytes);
                        gpu_pending.push(key);
                        MOE_GPU_ADMIT_REQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if use_gpu {
                    if let Some(ent) = cache.entries.get_mut(&key) {
                        ent.last_use = cache.clock;
                        ent.uses += 1;
                    }
                    cache.hits += 1;
                    gpu_keys.push((e, probs[e] * cfg.expert_weights_scale / wnorm));
                    if prof {
                        MOE_GPU_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                } else {
                    cpu_jobs.push((e, probs[e] * cfg.expert_weights_scale / wnorm));
                    cache.misses += 1;
                    if prof {
                        MOE_GPU_MISS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        if !cu.fill_zero_dev(&f.ff, embd) {
            bail!("expert accumulator zeroing failed at layer {l}");
        }
        // GPU chains enqueue first; they drain while the CPU computes below.
        for &(e, w) in &gpu_keys {
            let cache = self.gpu_experts.as_ref().unwrap();
            let ent = cache.entries.get(&(l, e)).unwrap();
            let (gp, grb, gnb, gr, gc, gdt) = ent.gate;
            let (up, urb, unb, ur, uc, udt) = ent.up;
            let (dp, drb, dnb, dr, dc, ddt) = ent.down;
            let sd = cache.scratch_down.as_ref().unwrap();
            let s1 = cu.gemv_dev_dp4a_raw(gp, grb, gnb, gr, gc, gdt, &f.norm, &f.gate);
            let s2 = s1 && cu.gemv_dev_dp4a_raw(up, urb, unb, ur, uc, udt, &f.norm, &f.up);
            let s3 = s2 && cu.silu_mul_dev(&f.gate, &f.up, &f.act, gr);
            let s4 = s3 && cu.gemv_dev_dp4a_raw(dp, drb, dnb, dr, dc, ddt, &f.act, sd);
            let s5 = s4 && cu.axpy_dev(&f.ff, sd, w, embd);
            if !s5 {
                bail!("gpu expert chain failed at layer {l}: gate{s1} up{s2} silu{s3} down{s4} axpy{s5} | grb{grb} gnb{gnb} gr{gr} gc{gc} gdt{gdt}");
            }
        }
        // CPU experts compute on host threads while the GPU stream drains.
        let mut cpu_out = vec![0f32; embd];
        if !cpu_jobs.is_empty() {
            use rayon::prelude::*;
            // Weights load sequentially on this thread (the tier needs &mut);
            // the matvecs then fan out across the pool without locking.
            enum CpuW {
                Zc(std::sync::Arc<crate::tier::ExpertWeightsZc>),
                Copy(std::sync::Arc<crate::tier::ExpertWeights>),
            }
            let mut loaded_cpu = Vec::with_capacity(cpu_jobs.len());
            let mut pending_admit: Vec<(usize, usize)> = Vec::new();
            // Land completed background RAM copies first. Eviction is
            // frequency-first (the coldest expert rarely reheats before the
            // cache would rather hold a warmer one); with a budget covering
            // the non-GPU working set it should essentially never fire.
            if let Some(rc) = self.ram_experts.as_mut() {
                if let Some(rx) = rc.done_rx.as_ref() {
                    let mut done: Vec<RamAdmitDone> = Vec::new();
                    while let Ok(d) = rx.try_recv() {
                        done.push(d);
                    }
                    for d in done {
                        rc.inflight.remove(&d.key);
                        let Some(weights) = d.weights else { continue; };
                        let bytes = RamExpertCache::entry_bytes(&weights);
                        while rc.used + bytes > rc.budget && !rc.entries.is_empty() {
                        // LCNU victim over RAM-resident keys: cyclic-aware scoring matters
                        // more here than in VRAM — frequency-only strands experts whose layer
                        // just ran (a full token of dead time before it can be re-routed).
                        let victim = self.gpu_experts.as_ref().and_then(|c| {
                            let cfg = &self.model.cfg;
                            let mut best: Option<(usize, usize)> = None;
                            let mut best_score = f32::MIN;
                            for k in rc.entries.keys() {
                                if *k == d.key {
                                    continue;
                                }
                                let d_l = ((k.0 + cfg.n_layer - c.lcnu_cur_layer) % cfg.n_layer) as f32;
                                let ema = c.lcnu_ema.get(k).copied().unwrap_or(0.0);
                                let cnt = c.lcnu_cnt.get(k).copied().unwrap_or(0) as f32;
                                let visits = c.lcnu_visits.get(&k.0).copied().unwrap_or(0) as f32;
                                let prior = 0.25f32;
                                let p = 0.5 * ema + 0.5 * (cnt + 4.0 * prior) / (visits + 4.0);
                                let score = d_l + cfg.n_layer as f32 * (1.0 / p.max(1e-6) - 1.0);
                                if score > best_score {
                                    best_score = score;
                                    best = Some(*k);
                                }
                            }
                            best
                        });
                            let Some(vk) = victim else { break; };
                            if vk == d.key {
                                break;
                            }
                            if let Some(olde) = rc.entries.remove(&vk) {
                                rc.used = rc
                                    .used
                                    .saturating_sub(RamExpertCache::entry_bytes(&olde));
                                if let Ok(mut sm) = self.ram_shared.lock() {
                                    sm.remove(&vk);
                                }
                            }
                        }
                        if rc.used + bytes <= rc.budget {
                            rc.used += bytes;
                            rc.loads += 1;
                            MOE_RAM_ADMIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            MOE_RAM_BYTES.store(rc.used as u64, std::sync::atomic::Ordering::Relaxed);
                            if let Ok(mut sm) = self.ram_shared.lock() {
                                sm.insert(d.key, weights.clone());
                            }
                            rc.entries.insert(d.key, weights);
                        }
                    }
                }
            }
            let mut t_res0: Option<std::time::Instant> = Some(std::time::Instant::now());
            let mut miss_keys: Vec<(usize, f32, (usize, usize))> = Vec::new();
            for &(e, w) in &cpu_jobs {
                let key = (l, e);
                let mut served = false;
                if let Some(rc) = self.ram_experts.as_mut() {
                    if let Some(ew) = rc.entries.get(&key) {
                        rc.hits += 1;
                        MOE_RAM_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        loaded_cpu.push((w, CpuW::Copy(ew.clone())));
                        served = true;
                    }
                }
                if served {
                    continue;
                }
                // Not resident: compute zero-copy off the mmap this once and
                // remember the key for a background copy. The admission is
                // queued AFTER the compute pass below: the matvec just faulted
                // every page of this expert into the page cache, so the copy
                // is a RAM-speed memcpy instead of a second disk read racing
                // the compute it is supposed to help.
                if let Some(rc) = self.ram_experts.as_mut() {
                    let gpu_has = self
                        .gpu_experts
                        .as_ref()
                        .map(|c| c.entries.contains_key(&key) || c.inflight.contains_key(&key))
                        .unwrap_or(false);
                    let inflight_bytes: usize = rc.inflight.values().sum();
                    let est = 100 * 1024 * 1024usize;
                    let has_room = rc.used + inflight_bytes + est <= rc.budget;
                    if !gpu_has && has_room && !rc.inflight.contains_key(&key) && !rc.admit_txs.is_empty() {
                        pending_admit.push(key);
                        rc.inflight.insert(key, est);
                    }
                }
                // Static mode changes the miss path fundamentally: compute
                // zero-copy straight off the mmap. The measured warm-state
                // winner — no copies at all, and the page cache (which holds
                // the whole model on this host after warmup) serves the bytes
                // at memory bandwidth. The copy-oriented paths only pay when
                // the model does NOT fit in RAM; there the managed tier is
                // the right design, per every reference implementation.
                let static_mode = self
                    .gpu_experts
                    .as_ref()
                    .map(|c| c.static_mode)
                    .unwrap_or(false);
                if static_mode {
                    loaded_cpu.push((w, CpuW::Zc(std::sync::Arc::new(
                        crate::tier::ExpertWeightsZc::load(&self.model, key.0, key.1)?))));
                } else if self.moe_zc {
                    miss_keys.push((e, w, key));
                } else {
                    let w2 = self.tier.get_or_load(&self.model, l, e)?;
                    loaded_cpu.push((w, CpuW::Copy(w2)));
                }
            }
            // Parallel direct-read phase: all misses stream concurrently, so
            // the NVMe queue stays deep (measured 13.1 GB/s aggregate vs 6.9
            // for demand paging; serial blocking reads added 8 ms per miss to
            // every layer's critical path). Each materialized copy becomes
            // the RAM-tier admission immediately.
            if !miss_keys.is_empty() {
                use rayon::prelude::*;
                let model_ref = &self.model;
                let reads: Vec<(usize, f32, (usize, usize), Option<std::sync::Arc<crate::tier::ExpertWeights>>)> = miss_keys
                    .par_iter()
                    .map(|&(e, w, key)| {
                        let w8 = crate::tier::load_expert_copy_direct(model_ref, key.0, key.1)
                            .ok()
                            .map(std::sync::Arc::new);
                        (e, w, key, w8)
                    })
                    .collect();
                for (e, w, key, weights) in reads {
                    match weights {
                        Some(weights) => {
                            let mut admitted = false;
                            if let Some(rc) = self.ram_experts.as_mut() {
                                let gpu_has = self
                                    .gpu_experts
                                    .as_ref()
                                    .map(|c| c.entries.contains_key(&key) || c.inflight.contains_key(&key))
                                    .unwrap_or(false);
                                let bytes = RamExpertCache::entry_bytes(&weights);
                                if !gpu_has && rc.used + bytes <= rc.budget && !rc.entries.contains_key(&key) {
                                    rc.used += bytes;
                                    rc.loads += 1;
                                    if let Ok(mut sm) = self.ram_shared.lock() {
                                        sm.insert(key, weights.clone());
                                    }
                                    rc.entries.insert(key, weights.clone());
                                    rc.inflight.remove(&key);
                                    admitted = true;
                                }
                            }
                            if admitted {
                                rc_cancel_pending(&mut pending_admit, key);
                            }
                            loaded_cpu.push((w, CpuW::Copy(weights)));
                        }
                        None => {
                            loaded_cpu.push((w, CpuW::Zc(std::sync::Arc::new(
                                crate::tier::ExpertWeightsZc::load(&self.model, key.0, key.1)?))));
                        }
                    }
                }
            }
            // Memory-pressure feedback: anonymous copies that push the host
            // toward the pagefile cost more than the SSD reads they avoid.
            if let Some(rc) = self.ram_experts.as_mut() {
                let seen = self
                    .gpu_experts
                    .as_ref()
                    .map(|c| c.seen.clone())
                    .unwrap_or_default();
                rc.pressure_evict(&seen, &self.ram_shared, 5u64 << 30, 8u64 << 30);
            }
            let t_cpuph = std::time::Instant::now();
            if let Some(t0) = t_res0.take() {
                MOE_T_RESOLVE.fetch_add((t_cpuph - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            // Flat expert parallelism. The previous shape nested one rayon
            // pool inside another (experts outside, matrix rows inside) with
            // three phase barriers per expert, and half the cores idled —
            // measured 45% utilization, i.e. 28 of the 52 GB/s the kernels
            // sustain. Here every row of every expert is one flat task in a
            // single pool: gate and up dots for a row plus its silu-mul are
            // fused, so the only barrier in the layer is the one between the
            // two matrix phases.
            struct EMat<'a> {
                w: f32,
                gate: (u32, usize, usize, &'a [u8]),
                up: (u32, usize, usize, &'a [u8]),
                down: (u32, usize, usize, &'a [u8]),
            }
            let mut emats: Vec<EMat> = Vec::with_capacity(loaded_cpu.len());
            let mut flat_ok = true;
            for (w, cw) in &loaded_cpu {
                let (g, u, d) = match cw {
                    CpuW::Zc(zw) => (
                        (zw.gate.dtype, zw.gate.rows, zw.gate.cols, zw.gate.data_slice()),
                        (zw.up.dtype, zw.up.rows, zw.up.cols, zw.up.data_slice()),
                        (zw.down.dtype, zw.down.rows, zw.down.cols, zw.down.data_slice()),
                    ),
                    CpuW::Copy(w2) => (
                        (w2.gate.dtype, w2.gate.rows, w2.gate.cols, w2.gate.data.as_slice()),
                        (w2.up.dtype, w2.up.rows, w2.up.cols, w2.up.data.as_slice()),
                        (w2.down.dtype, w2.down.rows, w2.down.cols, w2.down.data.as_slice()),
                    ),
                };
                let sup = |t: u32| t == crate::quant::GGML_TYPE_Q2_K || t == crate::quant::GGML_TYPE_Q3_K;
                if !sup(g.0) || !sup(u.0) || !sup(d.0) || g.2 % 256 != 0 || d.2 % 256 != 0 {
                    flat_ok = false;
                    break;
                }
                emats.push(EMat { w: *w, gate: g, up: u, down: d });
            }
            if flat_ok && !emats.is_empty() {
                let nexp = emats.len();
                let ffn = emats[0].gate.1;

                // ---- split-compute: offload the down-projection to the copy
                // engine + GPU. The down matrix (43MB, q3k) streams out of the
                // large-page tier over PCIe (~50 GB/s additive with the CPU
                // lane, measured) while the CPU computes gate+up concurrently.
                // Requirement: the tier arena is registered for DMA and the
                // expert bytes lie inside it. TENSORHIVE_NO_SPLIT=1 disables.
                let mut split_slots: Vec<Option<usize>> = vec![None; nexp];
                let mut t_dma_enq = std::time::Instant::now();
                // OFF by default: measured net-negative on the calibration
                // host. The copy engine only sustains ~15 GB/s out of the
                // registered large-page tier while the CPU lane streams at
                // full intensity (54 GB/s solo) — the DMA does not finish
                // inside the gate/up compute window, and the residual sync
                // eats the savings. Kept opt-in for future hardware/driver
                // revisits: TENSORHIVE_SPLIT=1.
                let split_enabled = std::env::var("TENSORHIVE_SPLIT").map(|v| v == "1").unwrap_or(false)
                    && std::env::var("TENSORHIVE_NO_SPLIT").is_err();
                if split_enabled {
                    if let Some((ring, ring_slot_bytes, copy_stream, evts)) = split_ensure(cu) {
                        {
                            t_dma_enq = std::time::Instant::now();
                            for (e, em) in emats.iter().enumerate() {
                                let (dt, rows, cols, bytes) = em.down;
                                let len = bytes.len();
                                if len == 0 || len > ring_slot_bytes || e >= 2 {
                                    continue;
                                }
                                let src = bytes.as_ptr() as usize;
                                if !crate::tier::arena_contains_range(src, len) {
                                    continue;
                                }
                                let slot = e;
                                let dst = (ring + slot * ring_slot_bytes) as *mut std::ffi::c_void;
                                // slot reuse hazard: the previous layer's gemv
                                // reading this slot must finish before the copy
                                // engine overwrites it.
                                if evts[slot] != 0 {
                                    cu.stream_wait_event(copy_stream as *mut std::ffi::c_void, evts[slot] as *mut std::ffi::c_void);
                                }
                                if cu.memcpy_async_htod(dst, bytes.as_ptr() as *const std::ffi::c_void, len, copy_stream as *mut std::ffi::c_void) {
                                    split_slots[e] = Some(slot);
                                    let _ = (dt, rows, cols);
                                }
                            }
                            // kick WDDM into actually submitting the copy batch;
                            // without a flush the hardware may not start until
                            // someone asks about the stream.
                            for _ in 0..3 {
                                cu.flush_stream_raw(copy_stream as *mut std::ffi::c_void);
                            }
                        }
                    }
                }
                let nsplit = split_slots.iter().flatten().count();
                let t_gu0 = std::time::Instant::now();
                let q8h = crate::quant::quantize_act_k256(h);
                let rowdot = |m: (u32, usize, usize, &[u8]), r: usize, act: &crate::quant::Q8ActK| -> f32 {
                    let rb = crate::quant::nbytes(m.0, m.2).unwrap_or(0);
                    let row = &m.3[r * rb..(r + 1) * rb];
                    if m.0 == crate::quant::GGML_TYPE_Q2_K {
                        crate::quant::dot_q2k_q8k(row, act)
                    } else {
                        crate::quant::dot_q3k_q8k(row, act)
                    }
                };
                let mut acts_flat = vec![0f32; nexp * ffn];
                let acts_ptr = acts_flat.as_mut_ptr() as usize;
                // One row of dot work is only ~1-2 us — fine enough that
                // work-stealing overhead, not memory, becomes the bottleneck.
                // Chunk rows so each task carries tens of microseconds.
                const ROWCHUNK: usize = 128;
                let nchunk1 = (ffn + ROWCHUNK - 1) / ROWCHUNK;
                (0..nexp * nchunk1).into_par_iter().for_each(|ci| {
                    let (e, c) = (ci / nchunk1, ci % nchunk1);
                    let em = &emats[e];
                    let r0 = c * ROWCHUNK;
                    let r1 = (r0 + ROWCHUNK).min(ffn);
                    // rows4 interleaving: four independent accumulation chains
                    // per pass lift memory-level parallelism per core — the
                    // single-row kernel is dependency-bound at ~5.6 GB/s/core,
                    // rows4 measures +21% at the same memory system.
                    let q2 = crate::quant::GGML_TYPE_Q2_K;
                    if em.gate.0 == q2 && em.up.0 == q2 {
                        let rb = crate::quant::nbytes(q2, em.gate.2).unwrap_or(0);
                        let mut r = r0;
                        while r + 3 < r1 {
                            let gw = em.gate.3;
                            let uw = em.up.3;
                            let g4 = crate::quant::dot_q2k_q8k_rows4([
                                &gw[r * rb..(r + 1) * rb],
                                &gw[(r + 1) * rb..(r + 2) * rb],
                                &gw[(r + 2) * rb..(r + 3) * rb],
                                &gw[(r + 3) * rb..(r + 4) * rb],
                            ], &q8h);
                            let u4 = crate::quant::dot_q2k_q8k_rows4([
                                &uw[r * rb..(r + 1) * rb],
                                &uw[(r + 1) * rb..(r + 2) * rb],
                                &uw[(r + 2) * rb..(r + 3) * rb],
                                &uw[(r + 3) * rb..(r + 4) * rb],
                            ], &q8h);
                            for k in 0..4 {
                                unsafe {
                                    (acts_ptr as *mut f32).add(e * ffn + r + k).write(silu(g4[k]) * u4[k]);
                                }
                            }
                            r += 4;
                        }
                        while r < r1 {
                            let g = rowdot(em.gate, r, &q8h);
                            let u = rowdot(em.up, r, &q8h);
                            unsafe {
                                (acts_ptr as *mut f32).add(e * ffn + r).write(silu(g) * u);
                            }
                            r += 1;
                        }
                    } else {
                        for r in r0..r1 {
                            let g = rowdot(em.gate, r, &q8h);
                            let u = rowdot(em.up, r, &q8h);
                            unsafe {
                                (acts_ptr as *mut f32).add(e * ffn + r).write(silu(g) * u);
                            }
                        }
                    }
                });
                let t_gu1 = std::time::Instant::now();
                MOE_T_GU.fetch_add((t_gu1 - t_gu0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // down-proj: one quantized activation per expert, then a flat
                // parallel pass over (expert, embd-row) writing per-expert
                // output slabs; the weighted merge is a trivial serial sweep.
                // ---- split offload: down-projections on GPU from the
                // DMA-streamed ring. The copy overlapped the gate/up compute
                // window, so the sync below is normally already satisfied.
                if nsplit > 0 {
                    if let Some((ring, ring_slot_bytes, copy_stream, evts)) = split_ensure(cu) {
                        let t_sp0 = std::time::Instant::now();
                        // timing probe: how long did the DMA actually run vs how
                        // long do we still wait for it here?
                        let t_sync0 = std::time::Instant::now();
                        cu.sync_stream(copy_stream as *mut std::ffi::c_void);
                        let sync_ns = t_sync0.elapsed().as_nanos() as u64;
                        MOE_SPLIT_SYNC.fetch_add(sync_ns, std::sync::atomic::Ordering::Relaxed);
                        // enqueue-to-completion window: sync_done - dma_enqueue_start
                        // (t_dma_enq is in the enclosing scope; if no dma was
                        // enqueued this layer it still carries a sane value)
                        let win_ns = (t_sync0 - t_dma_enq).as_nanos() as u64 + sync_ns;
                        MOE_SPLIT_WIN.fetch_add(win_ns, std::sync::atomic::Ordering::Relaxed);
                        let cache = self.gpu_experts.as_ref().unwrap();
                        let sd = cache.scratch_down.as_ref().unwrap();
                        for (e, em) in emats.iter().enumerate() {
                            let Some(slot) = split_slots[e] else { continue };
                            let (dt, rows, cols, _) = em.down;
                            let Some(rb) = crate::quant::nbytes(dt, cols).ok() else { continue };
                            let nb = rb / crate::quant::type_size(dt).unwrap_or(1).max(1);
                            if !cu.upload(&f.act, &acts_flat[e * ffn..(e + 1) * ffn]) {
                                bail!("split act upload failed at layer {l}");
                            }
                            let wptr = (ring + slot * ring_slot_bytes) as *mut std::ffi::c_void;
                            let s1 = cu.gemv_dev_dp4a_raw(wptr, rb, nb, rows, cols, dt, &f.act, sd);
                            let s2 = s1 && cu.axpy_dev(&f.ff, sd, em.w, embd);
                            if !s2 {
                                bail!("split down gemv failed at layer {l}: gemv{s1} axpy{s2}");
                            }
                            // guard the slot: the next DMA into it must wait for
                            // this gemv on the main stream.
                            cu.evt_mark(evts[slot] as *mut std::ffi::c_void);
                        }
                        MOE_T_SPLIT.fetch_add(t_sp0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        MOE_SPLIT_N.fetch_add(nsplit as u64, std::sync::atomic::Ordering::Relaxed);
                        MOE_SPLIT_TOT.fetch_add(nexp as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let q8acts: Vec<crate::quant::Q8ActK> = (0..nexp)
                    .map(|e| crate::quant::quantize_act_k256(&acts_flat[e * ffn..(e + 1) * ffn]))
                    .collect();
                let t_qa1 = std::time::Instant::now();
                MOE_T_QACT.fetch_add((t_qa1 - t_gu1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let mut outs_flat = vec![0f32; nexp * embd];
                let outs_ptr = outs_flat.as_mut_ptr() as usize;
                let nchunk2 = (embd + ROWCHUNK - 1) / ROWCHUNK;
                (0..nexp * nchunk2).into_par_iter().for_each(|ci| {
                    let (e, c) = (ci / nchunk2, ci % nchunk2);
                    if split_slots[e].is_some() {
                        return; // this expert's down-projection runs on the GPU
                    }
                    let em = &emats[e];
                    let r0 = c * ROWCHUNK;
                    let r1 = (r0 + ROWCHUNK).min(embd);
                    let q3 = crate::quant::GGML_TYPE_Q3_K;
                    if em.down.0 == q3 {
                        let rb = crate::quant::nbytes(q3, em.down.2).unwrap_or(0);
                        let dw = em.down.3;
                        let mut r = r0;
                        while r + 3 < r1 {
                            let d4 = crate::quant::dot_q3k_q8k_rows4([
                                &dw[r * rb..(r + 1) * rb],
                                &dw[(r + 1) * rb..(r + 2) * rb],
                                &dw[(r + 2) * rb..(r + 3) * rb],
                                &dw[(r + 3) * rb..(r + 4) * rb],
                            ], &q8acts[e]);
                            for t in 0..4 {
                                unsafe {
                                    (outs_ptr as *mut f32).add(e * embd + r + t).write(d4[t]);
                                }
                            }
                            r += 4;
                        }
                        while r < r1 {
                            let v = rowdot(em.down, r, &q8acts[e]);
                            unsafe {
                                (outs_ptr as *mut f32).add(e * embd + r).write(v);
                            }
                            r += 1;
                        }
                    } else {
                        for r in r0..r1 {
                            let v = rowdot(em.down, r, &q8acts[e]);
                            unsafe {
                                (outs_ptr as *mut f32).add(e * embd + r).write(v);
                            }
                        }
                    }
                });
                let t_dn1 = std::time::Instant::now();
                MOE_T_DN.fetch_add((t_dn1 - t_qa1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                MOE_FLAT_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for e in 0..nexp {
                    if split_slots[e].is_some() {
                        continue; // already accumulated into ff on the GPU
                    }
                    let w = emats[e].w;
                    for i in 0..embd {
                        cpu_out[i] += w * outs_flat[e * embd + i];
                    }
                }
                MOE_T_MERGE.fetch_add(t_dn1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let ms = t_cpuph.elapsed().as_secs_f64() * 1000.0 / nexp as f64;
                let bi = if ms < 10.0 { 0 } else if ms < 30.0 { 1 } else if ms < 60.0 { 2 } else { 3 };
                for _ in 0..nexp {
                    MOE_CPU_BUCKETS[bi].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
            let parts: Result<Vec<(f32, Vec<f32>)>> = loaded_cpu
                .par_iter()
                .map(|(w, cw)| {
                    let t_e = std::time::Instant::now();
                    let r: Result<(f32, Vec<f32>)> = (|| {
                    let (gate, up) = match cw {
                        CpuW::Zc(zw) => (zw.gate.matvec(h)?, zw.up.matvec(h)?),
                        CpuW::Copy(w2) => (w2.gate.matvec(h)?, w2.up.matvec(h)?),
                    };
                    let mut act = vec![0f32; gate.len()];
                    for i in 0..gate.len() {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let down = match cw {
                        CpuW::Zc(zw) => zw.down.matvec(&act)?,
                        CpuW::Copy(w2) => w2.down.matvec(&act)?,
                    };
                    Ok((*w, down))
                    })();
                    let ms = t_e.elapsed().as_secs_f64() * 1000.0;
                    let bi = if ms < 10.0 { 0 } else if ms < 30.0 { 1 } else if ms < 60.0 { 2 } else { 3 };
                    MOE_CPU_BUCKETS[bi].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    r
                })
                .collect();
            for (w, down) in parts? {
                for i in 0..embd {
                    cpu_out[i] += w * down[i];
                }
            }
            }
            if prof {
                MOE_T_COMPUTE.fetch_add(t_cpuph.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            // Compute is done: the candidate experts' pages are warm in the
            // page cache, so the upload worker copies at RAM speed instead
            // of re-reading them from disk. Queuing any earlier races the
            // compute pass for the same cold pages and loses.
            if !gpu_pending.is_empty() {
                if let Some(cache) = self.gpu_experts.as_mut() {
                    if let Some(tx) = cache.admit_tx.as_ref() {
                        for key in gpu_pending.drain(..) {
                            if tx.send(key).is_err() {
                                cache.inflight.remove(&key);
                            }
                        }
                    }
                }
            }
            if !pending_admit.is_empty() {
                if let Some(rc) = self.ram_experts.as_mut() {
                    for key in pending_admit {
                        if rc.admit_txs.is_empty() {
                            rc.inflight.remove(&key);
                            continue;
                        }
                        let tx = &rc.admit_txs[rc.rr % rc.admit_txs.len()];
                        rc.rr = rc.rr.wrapping_add(1);
                        if tx.send(key).is_err() {
                            rc.inflight.remove(&key);
                        }
                    }
                }
            }
        }
        // Shared expert (Qwen2-MoE): always active, sigmoid-gated. Computed
        // on the host and folded into the CPU contribution — it is small
        // (a few thousand wide) and off the GPU expert cache's critical path.
        let has_shared = self.model.small(&format!("blk.{l}.ffn_gate_inp_shexp.weight")).is_some();
        if has_shared {
            if let Some(gin) = self.model.small(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
                let g = crate::simd::dot(gin, h);
                let sig = 1.0 / (1.0 + (-g).exp());
                let gate = self
                    .model
                    .matvec(&format!("blk.{l}.ffn_gate_shexp.weight"), h)?;
                let up = self.model.matvec(&format!("blk.{l}.ffn_up_shexp.weight"), h)?;
                let mut act = vec![0f32; gate.len()];
                for i in 0..gate.len() {
                    act[i] = silu(gate[i]) * up[i];
                }
                let down = self
                    .model
                    .matvec(&format!("blk.{l}.ffn_down_shexp.weight"), &act)?;
                for i in 0..embd {
                    cpu_out[i] += sig * down[i];
                }
            }
        }
        if cpu_jobs.is_empty() && !has_shared {
            MOE_LAYER_REG[0].fetch_add(t_mixed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            MOE_LAYER_REG[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        let t_up0 = std::time::Instant::now();
        let cache = self.gpu_experts.as_ref().unwrap();
        let scpu = cache.scratch_cpu.as_ref().unwrap();
        if !cu.upload(scpu, &cpu_out) {
            bail!("cpu expert upload failed at layer {l}");
        }
        if !cu.add_dev(&f.ff, scpu, embd) {
            bail!("cpu expert accumulate failed at layer {l}");
        }
        MOE_T_UPLOADTAIL.fetch_add(t_up0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if prof {
            MOE_T_LOAD.fetch_add(t_mixed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let ncpu = cpu_jobs.len().min(2);
        MOE_LAYER_REG[ncpu * 3].fetch_add(t_mixed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MOE_LAYER_REG[ncpu * 3 + 1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MOE_LAYER_REG[ncpu * 3 + 2].fetch_add(cpu_jobs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Queue page warming for the given experts of a layer (zero-copy mode).
    fn warm_experts(&self, l: usize, experts: &[usize]) {
        let Some(pool) = &self.warmpool else { return; };
        for &e in experts {
            for name in [
                format!("blk.{l}.ffn_gate_exps.weight"),
                format!("blk.{l}.ffn_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            ] {
                if let (Ok((off, len)), Ok(t)) =
                    (self.model.expert_byte_range(&name, e), self.model.tensor(&name))
                {
                    let (shard, start, len) = self.model.gguf.abs_range(t, off, len);
                    pool.warm(shard, start, len);
                }
            }
        }
    }

    fn moe_ffn(&mut self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        if l == 0 && std::env::var("TENSORHIVE_MOE_DUMP").is_ok() {
            static DUMPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                use std::io::Write;
                let mut f = std::fs::File::create("moe_in_l0.bin").unwrap();
                for v in x { f.write_all(&v.to_le_bytes()).unwrap(); }
                eprintln!("[dump] moe input l0 written");
            }
        }
        let prof = std::env::var("TENSORHIVE_MOE_PROF").is_ok();
        let t0 = std::time::Instant::now();
        let cfg = self.model.cfg.clone();
        let router = self.model.matvec_small(&format!("blk.{l}.ffn_gate_inp.weight"), x)?;
        if l < 5 && std::env::var("TENSORHIVE_DEBUG_ROUTER").is_ok() {
            static CALL2: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let cn = CALL2.load(std::sync::atomic::Ordering::Relaxed) as usize;
            if cn == 5 {
                eprintln!("[dbg] tok5 l{l} router: {:.3?}", router);
            }
            if l + 1 == cfg.n_layer { CALL2.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
        }
        let mut probs = router.clone();
        softmax(&mut probs);
        let k = cfg.n_expert_used.min(cfg.n_expert);
        // Predictive read-ahead: experts this layer is likely to pick, learned
        // from transitions out of the previous MoE layer's routing.
        let predicted = self.tier.predict(l, 8, 0.3);
        if !predicted.is_empty() && !self.moe_zc {
            self.tier.prefetch_experts(&self.model, l, &predicted);
        }
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        // Research knob: experts removed from the pool keep their file
        // numbering and can never be routed to (docs/CORE-SLICING-CONCEPT).
        if !crate::slice::drop_experts().is_empty() {
            order.retain(|&e| !crate::slice::drop_experts().contains(&(l, e)));
        }
        order.truncate(k);
        // Decode-only top-k reduction (ktransformers vproxy: measured +10%
        // decode at top-6→4 on DeepSeek; for top-2 models like Mixtral going
        // to 1 halves all expert traffic). Opt-in: it changes model outputs.
        if let Ok(v) = std::env::var("TENSORHIVE_TOPK_DECODE") {
            if let Ok(kd) = v.parse::<usize>() {
                if kd >= 1 && kd < order.len() {
                    order.truncate(kd);
                }
            }
        }
        if let Ok(path) = std::env::var("TENSORHIVE_SLICE_EDUMP") {
            crate::slice::expert_stats(&self.model, l, x, &probs, &order, &path)?;
        }
        // Start the SSD reads for every routed expert now, so they overlap
        // with the compute of the first one.
        if !self.moe_zc {
            self.tier.prefetch_experts(&self.model, l, &order);
        }
        self.tier.note_prefetch_result(&predicted, &order);
        self.tier.observe(l, &order);
        // Mixtral renormalizes the selected expert weights so they sum to 1
        // (the qwen2moe norm_w = false note does not apply to this arch).
        let norm: f32 = {
            if cfg.expert_weights_norm {
                let s: f32 = order.iter().map(|&e| probs[e]).sum();
                if s > 0.0 { s } else { 1.0 }
            } else {
                1.0
            }
        };
        // Load every routed expert first (the prefetch above already started
        // the reads), then compute them in parallel: each expert is an
        // independent FFN, so one rayon task per expert beats parallelizing
        // inside each of the many small matvecs. The batch is announced to the
        // tier so eviction does not count memory that the live Arcs still hold.
        let est = {
            let t = self.model.tensor(&format!("blk.{l}.ffn_gate_exps.weight"))?;
            let per = t.dims[0] as usize * t.dims[1] as usize;
            3 * crate::quant::nbytes(t.dtype, per).unwrap_or(per * 4)
        };
        if prof {
            MOE_T_ROUTER.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t1 = std::time::Instant::now();
        // Zero-copy mode: compute straight from the mmap; the OS page cache is
        // the only expert cache, doubling effective capacity vs the copy tier.
        if self.moe_zc {
            let mut warmset: Vec<usize> = order.clone();
            for e in self.tier.predict(l, 8, 0.3) {
                if !warmset.contains(&e) { warmset.push(e); }
            }
            self.warm_experts(l, &warmset);
            // Look ahead: warm the next layers' likely experts while this
            // layer computes. Layer transitions are the stable part of MoE
            // routing; even a 50% hit rate halves the demand-page stalls.
            for ahead in 1..=2usize {
                let nl = l + ahead;
                if nl < cfg.n_layer {
                    let next_warm = self.tier.predict(nl, 4, 0.25);
                    if !next_warm.is_empty() {
                        self.warm_experts(nl, &next_warm);
                    }
                }
            }
            let loaded: Result<Vec<(f32, std::sync::Arc<crate::tier::ExpertWeightsZc>)>> = order
                .iter()
                .map(|&e| {
                    let w = crate::tier::ExpertWeightsZc::load(&self.model, l, e)?;
                    Ok((probs[e] * cfg.expert_weights_scale / norm, std::sync::Arc::new(w)))
                })
                .collect();
            let loaded = loaded?;
            if prof {
                MOE_T_LOAD.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let t2 = std::time::Instant::now();
            use rayon::prelude::*;
            let parts: Result<Vec<(f32, Vec<f32>)>> = loaded
                .par_iter()
                .map(|(weight, w)| {
                    let gate = w.gate.matvec(x)?;
                    let up = w.up.matvec(x)?;
                    let mut act = vec![0f32; gate.len()];
                    for i in 0..gate.len() {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let down = w.down.matvec(&act)?;
                    Ok((*weight, down))
                })
                .collect();
            let parts = parts?;
            if prof {
                MOE_T_COMPUTE.fetch_add(t2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                MOE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let mut out = vec![0f32; cfg.n_embd];
            for (weight, down) in parts {
                for i in 0..cfg.n_embd {
                    out[i] += weight * down[i];
                }
            }
            // Shared expert (Qwen2-MoE): always active, sigmoid-gated. The
            // zero-copy path returned early without this term for its whole
            // existence — qwen2moe lost ~40% of every FFN output magnitude
            // and degenerated into repetitive garbage.
            if let Some(gin) = self.model.small(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
                let g = crate::simd::dot(gin, x);
                let sig = 1.0 / (1.0 + (-g).exp());
                let gate = self
                    .model
                    .matvec(&format!("blk.{l}.ffn_gate_shexp.weight"), x)?;
                let up = self.model.matvec(&format!("blk.{l}.ffn_up_shexp.weight"), x)?;
                let mut act = vec![0f32; gate.len()];
                for i in 0..gate.len() {
                    act[i] = silu(gate[i]) * up[i];
                }
                let down = self
                    .model
                    .matvec(&format!("blk.{l}.ffn_down_shexp.weight"), &act)?;
                for i in 0..cfg.n_embd {
                    out[i] += sig * down[i];
                }
            }
            if l == 0 && std::env::var("TENSORHIVE_MOE_DUMP").is_ok() {
                static DUMPED2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !DUMPED2.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    use std::io::Write;
                    let mut f = std::fs::File::create("moe_out_l0.bin").unwrap();
                    for v in &out { f.write_all(&v.to_le_bytes()).unwrap(); }
                    eprintln!("[dump] moe output l0 written, order={order:?} norm={norm}");
                }
            }
            return Ok(out);
        }
        self.tier.begin_batch(order.len(), est);
        let loaded: Result<Vec<(f32, std::sync::Arc<crate::tier::ExpertWeights>)>> = order
            .iter()
            .map(|&e| Ok((probs[e] * cfg.expert_weights_scale / norm, self.tier.get_or_load(&self.model, l, e)?)))
            .collect();
        self.tier.end_batch();
        let loaded = loaded?;
        if prof {
            MOE_T_LOAD.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t2 = std::time::Instant::now();
        use rayon::prelude::*;
        let parts: Result<Vec<(f32, Vec<f32>)>> = loaded
            .par_iter()
            .map(|(weight, w)| {
                let gate = w.gate.matvec(x)?;
                let up = w.up.matvec(x)?;
                // The routed expert width comes from the tensor, not from the
                // metadata: qwen2moe reports the shared-expert width there.
                let mut act = vec![0f32; gate.len()];
                for i in 0..gate.len() {
                    act[i] = silu(gate[i]) * up[i];
                }
                let down = w.down.matvec(&act)?;
                Ok((*weight, down))
            })
            .collect();
        let parts = parts?;
        if prof {
            MOE_T_COMPUTE.fetch_add(t2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            MOE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut out = vec![0f32; cfg.n_embd];
        for (weight, down) in parts {
            for i in 0..cfg.n_embd {
                out[i] += weight * down[i];
            }
        }
        // Shared expert (Qwen2-MoE): always active, gated by
        // sigmoid(ffn_gate_inp_shexp . x).
        if let Some(gin) = self.model.small(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
            let g = crate::simd::dot(gin, x);
            let sig = 1.0 / (1.0 + (-g).exp());
            let gate = self
                .model
                .matvec(&format!("blk.{l}.ffn_gate_shexp.weight"), x)?;
            let up = self.model.matvec(&format!("blk.{l}.ffn_up_shexp.weight"), x)?;
            let mut act = vec![0f32; gate.len()];
            for i in 0..gate.len() {
                act[i] = silu(gate[i]) * up[i];
            }
            let down = self
                .model
                .matvec(&format!("blk.{l}.ffn_down_shexp.weight"), &act)?;
            for i in 0..cfg.n_embd {
                out[i] += sig * down[i];
            }
        }
        Ok(out)
    }

    /// Run one token through the model, returning next-token logits.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        if self.fwd.is_some() {
            return self.forward_device(token);
        }
        let table = self.table.clone();
        let logits = self.forward_cpu_at(token, self.pos, &table)?;
        self.pos += 1;
        Ok(logits)
    }

    /// Run one token of a sequence through the CPU path. `pos` is the logical
    /// position and `table` maps logical KV blocks to physical pool blocks.
    fn forward_cpu_at(&mut self, token: u32, pos: usize, table: &[u32]) -> Result<Vec<f32>> {
        let h = self.forward_cpu_hidden(token, pos, table)?;
        self.cpu_logits(&h)
    }

    /// Final RMSNorm + output projection on the CPU.
    fn cpu_logits(&self, x: &[f32]) -> Result<Vec<f32>> {
        let cfg = &self.model.cfg;
        let out_norm = self
            .model
            .small("output_norm.weight")
            .ok_or_else(|| anyhow::anyhow!("missing output_norm.weight"))?;
        let h = rmsnorm(x, out_norm, cfg.eps);
        let logits = if self.model.has("output.weight") {
            self.model.matvec("output.weight", &h)?
        } else {
            self.model.matvec("token_embd.weight", &h)?
        };
        Ok(apply_logit_transform(cfg, logits))
    }

    /// Transformer layers on the CPU without the output head; used when a
    /// prefill chunk only needs logits for its last row.
    fn forward_cpu_hidden(&mut self, token: u32, pos: usize, table: &[u32]) -> Result<Vec<f32>> {
        if pos >= self.ctx {
            bail!("context exhausted ({} tokens)", self.ctx);
        }
        if table.len() <= (pos >> KV_SHIFT) {
            bail!("KV block table too short for position {pos}");
        }
        self.ensure_cpu_kv();
        let phys = |p: usize| -> usize {
            ((table[p >> KV_SHIFT] as usize) << KV_SHIFT) | (p & (KV_BLOCK - 1))
        };
        let cfg = self.model.cfg.clone();
        let hd = cfg.head_dim();
        let mut x = prepare_embedding(&cfg, self.model.embedding(token)?);
        let scale = 1.0 / (hd as f32).sqrt();
        let skip = crate::slice::skip_layers();
        let slice_dump = crate::slice::dump_on();

        for l in 0..cfg.n_layer {
            // Research knob: skip the whole layer (docs/CORE-SLICING-CONCEPT).
            if skip.contains(&l) {
                if slice_dump {
                    let n0 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                    eprintln!("[slicedump] pos={pos} l={l} skip 1 n1={n0:.3}");
                }
                if let Some(s) = crate::slice::layer_scales().get(&l) {
                    for v in x.iter_mut() {
                        *v *= *s;
                    }
                }
                continue;
            }
            let x_prev = if slice_dump { x.clone() } else { Vec::new() };
            if self.prefetch_layers > 0 {
                let ahead = l + self.prefetch_layers;
                if ahead < cfg.n_layer {
                    self.weight_prefetch_bytes += self.model.prefetch_layer(ahead);
                }
            }
            let attn_norm = self
                .model
                .small(&format!("blk.{l}.attn_norm.weight"))
                .ok_or_else(|| anyhow::anyhow!("missing attn_norm for layer {l}"))?;
            let norm = rmsnorm(&x, attn_norm, cfg.eps);
            let q = self.linear(
                &format!("blk.{l}.attn_q.weight"),
                &norm,
                Some(&format!("blk.{l}.attn_q.bias")),
            )?;
            let k = self.linear(
                &format!("blk.{l}.attn_k.weight"),
                &norm,
                Some(&format!("blk.{l}.attn_k.bias")),
            )?;
            let v = self.linear(
                &format!("blk.{l}.attn_v.weight"),
                &norm,
                Some(&format!("blk.{l}.attn_v.bias")),
            )?;
            let mut q = q;
            let mut k = k;
            // Qwen3/Qwen3-MoE apply RMSNorm per head before RoPE.
            if let Some(qn) = self.model.small(&format!("blk.{l}.attn_q_norm.weight")) {
                for h in 0..cfg.n_head {
                    let s = &mut q[h * hd..(h + 1) * hd];
                    let n = rmsnorm(s, qn, cfg.eps);
                    s.copy_from_slice(&n);
                }
            }
            if let Some(kn) = self.model.small(&format!("blk.{l}.attn_k_norm.weight")) {
                for h in 0..cfg.n_head_kv {
                    let s = &mut k[h * hd..(h + 1) * hd];
                    let n = rmsnorm(s, kn, cfg.eps);
                    s.copy_from_slice(&n);
                }
            }
            let theta = cfg.rope_theta_layer(l);
            // llama.cpp applies rope frequency scaling per layer TYPE: global
            // layers scale (gemma3: linear 1/8), local/SWA layers do not
            // (freq_scale_swa = 1.0 — verified in llama.cpp print_info).
            // Scaling local rotations 8x corrupts attention in 5 of 6 layers.
            let swa = cfg.is_swa(l);
            let (stype, sfactor) = if swa {
                ("none", 1.0)
            } else {
                (cfg.rope_scale_type.as_str(), cfg.rope_factor)
            };
            if cfg.has_rope(l) {
                rope_full(&mut q, cfg.n_head, hd, pos, theta, cfg.rope_neox,
                          stype, sfactor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len);
                rope_full(&mut k, cfg.n_head_kv, hd, pos, theta, cfg.rope_neox,
                          stype, sfactor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len);
            }
            self.kv[l].put(phys(pos), &k, &v);

            let mut attn = vec![0f32; cfg.n_head * hd];
            let kv_group = cfg.n_head / cfg.n_head_kv;
            let kv = &self.kv[l];
            // Heads are independent; parallelize over them and keep each
            // head's output slice private (no allocation inside the loops).
            use rayon::prelude::*;
            // Sliding-window layers attend only to the last sliding_window
            // positions: [pos+1-window, pos]. llama.cpp drops older entries
            // from the KV entirely; masking the same positions is equivalent.
            let pstart = if cfg.is_swa(l) && pos + 1 > cfg.sliding_window {
                pos + 1 - cfg.sliding_window
            } else {
                0
            };
            attn.par_chunks_mut(hd).enumerate().for_each(|(h, out)| {
                let kvh = h / kv_group;
                let qh = &q[h * hd..(h + 1) * hd];
                let nscore = pos + 1 - pstart;
                let mut scores = vec![0f32; nscore];
                for (s, p) in scores.iter_mut().zip(pstart..=pos) {
                    *s = kv.dot_k(phys(p), kvh, qh) * scale;
                }
                softmax(&mut scores);
                for (i, w) in scores.iter().enumerate() {
                    kv.add_v(phys(pstart + i), kvh, *w, out);
                }
            });
            if cfg.attn_output_gate {
                let gate = self.model.matvec(&format!("blk.{l}.attn_gate.weight"), &norm)?;
                for (a, g) in attn.iter_mut().zip(gate.iter()) {
                    *a *= 1.0 / (1.0 + (-*g).exp());
                }
            }
            let mut o = self.model.matvec(&format!("blk.{l}.attn_output.weight"), &attn)?;
            // Gemma/Muse sandwich norm: the attention output is normed BEFORE the
            // residual add (post_attention_norm), unlike llama-family archs
            // where the residual is added raw.
            if let Some(pn) = self.model.small(&format!("blk.{l}.post_attention_norm.weight")) {
                o = rmsnorm(&o, pn, cfg.post_norm_eps);
            }
            for i in 0..cfg.n_embd {
                x[i] += o[i];
            }

            let ffn_norm = self
                .model
                .small(&format!("blk.{l}.ffn_norm.weight"))
                .ok_or_else(|| anyhow::anyhow!("missing ffn_norm for layer {l}"))?;
            let h = rmsnorm(&x, ffn_norm, cfg.eps);
            let mut ff = if cfg.is_moe() && self.model.has(&format!("blk.{l}.ffn_gate_exps.weight")) {
                self.moe_ffn(l, &h)?
            } else {
                self.dense_ffn(l, &h)?
            };
            if let Some(pn) = self.model.small(&format!("blk.{l}.post_ffw_norm.weight")) {
                ff = rmsnorm(&ff, pn, cfg.post_norm_eps);
            }
            for i in 0..cfg.n_embd {
                x[i] += ff[i];
            }
            if slice_dump {
                let dot: f32 = x_prev.iter().zip(&x).map(|(a, b)| a * b).sum();
                let n0 = x_prev.iter().map(|v| v * v).sum::<f32>().sqrt();
                let n1 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let dn = x_prev.iter().zip(&x).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                let cos = if n0 > 0.0 && n1 > 0.0 { dot / (n0 * n1) } else { 1.0 };
                eprintln!("[slicedump] pos={pos} l={l} skip 0 cos={cos:.5} n0={n0:.3} n1={n1:.3} dn={dn:.3}");
            }
            if std::env::var("TENSORHIVE_DEBUG_LAYERS").is_ok() {
                static CALL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let cn = CALL.load(std::sync::atomic::Ordering::Relaxed);
                if cn == 5 {
                    eprintln!("[dbg] l{l} xnorm {:.4}", x.iter().map(|v| v*v).sum::<f32>().sqrt());
                }
                if l + 1 == cfg.n_layer {
                    CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if std::env::var("TENSORHIVE_DUMP_HIDDEN").is_ok() {
                use std::io::Write;
                let mut f = std::fs::File::create(format!("hidden_l{l}_p{pos}.bin")).unwrap();
                for v in &x { f.write_all(&v.to_le_bytes()).unwrap(); }
            }
        }
        Ok(x)
    }

    /// One token through the CUDA-resident forward: every kernel is enqueued
    /// on the same stream, and the only host round trip is the logits copy.
    fn forward_device(&mut self, token: u32) -> Result<Vec<f32>> {
        let cfg = self.model.cfg.clone();
        let model = self.model.clone();
        let cu = match model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => bail!("device forward requested without CUDA"),
        };
        if self.pos >= self.ctx {
            bail!("context exhausted ({} tokens)", self.ctx);
        }
        let hd = cfg.head_dim();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut f = match self.fwd.take() {
            Some(f) => f,
            None => bail!("device forward without state"),
        };
        // Graph mode needs a dense model (the MoE path does host-side expert
        // work between kernels) and an explicit opt-in.
        // Dense models can capture the whole decode step; the MoE path does
        // host-side expert work between kernels and stays out for now.
        let graph_mode = self.cuda_graph
            && !cfg.is_moe()
            && !self.tuning.no_cuda_graph
            && cu.graphs_available();
        let res = (|| -> Result<Vec<f32>> {
            let t_fwd = std::time::Instant::now();
            if !cu.upload_bytes(&f.pos, &(self.pos as i32).to_le_bytes()) {
                bail!("pos upload failed");
            }
            let emb = prepare_embedding(&cfg, model.embedding(token)?);
            if !cu.upload(&f.x, &emb) {
                bail!("GPU upload of the token embedding failed");
            }
            f.decode_steps += 1;
            // FWDPROF in-stream event attribution: markers become graph nodes
            // under capture, so the measurement is valid in both modes.
            let fwdprof = std::env::var("TENSORHIVE_FWDPROF").is_ok();
            let pev: Vec<*mut std::ffi::c_void> = if fwdprof {
                static PEV: std::sync::OnceLock<std::sync::Mutex<Vec<usize>>> = std::sync::OnceLock::new();
                let pool = PEV.get_or_init(|| std::sync::Mutex::new(Vec::new()));
                let mut g = pool.lock().unwrap();
                let need = 4 * cfg.n_layer + 4 + 24;
                while g.len() < need {
                    g.push(cu.evt_new() as usize);
                }
                g.iter().take(need).map(|&e| e as *mut std::ffi::c_void).collect()
            } else {
                Vec::new()
            };
            let pm = |i: usize| {
                if fwdprof && i < pev.len() { cu.evt_mark(pev[i]); }
            };
            let fbase = 4 * cfg.n_layer + 4;
            let pf = |i: usize, l: usize| {
                if l == 0 { pm(fbase + i); }
            };
            if f.graph.is_some() && cu.weight_generation() != f.graph_gen {
                // A weight buffer moved: the captured pointers are stale.
                f.graph = None;
            }
            if let Some(exec) = f.graph {
                if !cu.launch_graph(exec) {
                    f.graph = None;
                    f.graph_failed += 1;
                } else {
                    if !cu.sync_dev() {
                        bail!("GPU sync failed");
                    }
                    if fwdprof && pev.len() >= fbase + 8 {
                        let mut attnproj = 0f32;
                        let mut outproj = 0f32;
                        let mut ffn = 0f32;
                        for l in 0..cfg.n_layer {
                            attnproj += cu.evt_ms(pev[1 + 4 * l], pev[2 + 4 * l]);
                            outproj += cu.evt_ms(pev[2 + 4 * l], pev[3 + 4 * l]);
                            ffn += cu.evt_ms(pev[3 + 4 * l], pev[4 + 4 * l]);
                        }
                        let headms = cu.evt_ms(pev[4 * cfg.n_layer + 2], pev[4 * cfg.n_layer + 3]);
                        let total = cu.evt_ms(pev[0], pev[4 * cfg.n_layer + 3]);
                        let e = |i: usize| pev[fbase + i];
                        let ms = |a: *mut std::ffi::c_void, b: *mut std::ffi::c_void| cu.evt_ms(a, b);
                        eprintln!("[replay] tot {:.1} = attnproj {:.1} + outproj+res {:.1} + ffn {:.1} + head {:.2} || l0: rmsnorm {:.0} qkvg {:.0} qkrope {:.0} attn {:.0} sigmoid {:.0} outgemv {:.0} prms {:.0} ffngu {:.0} silu {:.0} down {:.0} pffw {:.0} us",
                            total, attnproj, outproj, ffn, headms,
                            ms(pev[1], e(0)) * 1000.0,
                            ms(e(0), e(1)) * 1000.0,
                            ms(e(1), e(2)) * 1000.0,
                            ms(e(2), pev[2]) * 1000.0,
                            ms(pev[2], e(3)) * 1000.0,
                            ms(e(3), e(4)) * 1000.0,
                            ms(e(4), pev[3]) * 1000.0,
                            ms(pev[3], e(5)) * 1000.0,
                            ms(e(5), e(6)) * 1000.0,
                            ms(e(6), e(7)) * 1000.0,
                            ms(e(7), pev[4]) * 1000.0);
                    }
                    let mut logits = vec![0f32; cfg.vocab];
                    if !cu.download(&f.logits, &mut logits) {
                        bail!("GPU logits download failed");
                    }
                    return Ok(logits);
                }
            }
            // First run with graph mode on: capture the step, instantiate it
            // and replay it. Any failure falls back to plain execution.
            loop {
            // The first decode step after prefill is the one that converts
            // weights back from f16, so wait until step two.
            let mut guard = None;
            let capturing = graph_mode && f.graph.is_none() && f.graph_failed < 4 && f.decode_steps > 1;
            if capturing {
                guard = Some(cu.capture_lock());
                if !cu.begin_capture() {
                    f.graph_failed += 1;
                }
            }
            let capturing = graph_mode && f.graph.is_none() && f.graph_failed < 4 && f.decode_steps > 1;
            // The whole fallible step body is wrapped so a kernel failure
            // mid-capture falls back to uncaptured execution instead of
            // killing the generation: stream capture can be invalidated by
            // operations legal outside it, and the failure surfaces as a
            // launch error (rc 901) at an arbitrary later kernel.
            let step_res: Result<()> = (|| {
            let mut acc_chain = 0u128;
            let mut acc_dl = 0u128;
            let mut acc_moe = 0u128;
            let mut acc_res = 0u128;
            let mut acc_gpuchain = 0f32;
            let evs = if self.tuning.time_fwd {
                static EV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                static EV2: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if EV.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    EV.store(cu.evt_new() as usize, std::sync::atomic::Ordering::Relaxed);
                    EV2.store(cu.evt_new() as usize, std::sync::atomic::Ordering::Relaxed);
                }
                Some((EV.load(std::sync::atomic::Ordering::Relaxed) as *mut std::ffi::c_void,
                      EV2.load(std::sync::atomic::Ordering::Relaxed) as *mut std::ffi::c_void))
            } else { None };
            let t_loopall = std::time::Instant::now();
            pm(0);
            for l in 0..cfg.n_layer {
                let t_chain = std::time::Instant::now();
                if let Some((e0, _)) = evs { cu.evt_mark(e0); }
                pm(1 + 4 * l);
                if !cu.rmsnorm_dev(&f.x, &f.attn_norm[l], &f.norm, cfg.n_embd, cfg.eps) {
                    bail!("rmsnorm kernel failed at layer {l}");
                }
                pf(0, l);
                let abl = std::env::var("TENSORHIVE_ABLATE").unwrap_or_default();
                if crate::cuda::debug_enabled() { eprintln!("[fwd] l{l} q gemv"); }
                let mut fused_attn = false;
                if !abl.contains("nogemv") {
                    fused_attn = self.try_fused_attn(cu, &mut f, l);
                    if !fused_attn {
                        self.dev_gemv(cu, &format!("blk.{l}.attn_q.weight"), &f.norm, &f.q)?;
                        self.dev_gemv(cu, &format!("blk.{l}.attn_k.weight"), &f.norm, &f.k)?;
                        self.dev_gemv(cu, &format!("blk.{l}.attn_v.weight"), &f.norm, &f.v)?;
                    }
                }
                pf(1, l);
                if let Some(b) = &f.q_bias[l] {
                    if !cu.add_dev(&f.q, b, cfg.n_head * hd) {
                        bail!("q bias add failed at layer {l}");
                    }
                }
                if let Some(b) = &f.k_bias[l] {
                    if !cu.add_dev(&f.k, b, cfg.n_head_kv * hd) {
                        bail!("k bias add failed at layer {l}");
                    }
                }
                if let Some(b) = &f.v_bias[l] {
                    if !cu.add_dev(&f.v, b, cfg.n_head_kv * hd) {
                        bail!("v bias add failed at layer {l}");
                    }
                }
                if let Some(qn) = &f.q_norm[l] {
                    if !cu.rmsnorm_heads_dev(&f.q, qn, cfg.n_head, hd, cfg.eps) {
                        bail!("qk-norm kernel failed at layer {l}");
                    }
                }
                if let Some(kn) = &f.k_norm[l] {
                    if !cu.rmsnorm_heads_dev(&f.k, kn, cfg.n_head_kv, hd, cfg.eps) {
                        bail!("qk-norm kernel failed at layer {l}");
                    }
                }
                if cfg.has_rope(l)
                    && !cu.rope_dev(&f.q, &f.k, &f.pos, cfg.n_head, cfg.n_head_kv, hd, cfg.rope_theta_layer(l), cfg.rope_neox, rope_scaling_args_layer(&cfg, l))
                {
                    bail!("rope kernel failed at layer {l}");
                }
                if l == 0 && std::env::var("TENSORHIVE_BS_TRACE").is_ok() {
                    let _ = cu.sync_dev();
                    for (nm, buf, len) in [("q", &f.q, cfg.n_head * hd), ("k", &f.k, cfg.n_head_kv * hd), ("v", &f.v, cfg.n_head_kv * hd)] {
                        let mut v = vec![0f32; len];
                        if cu.download(buf, &mut v) {
                            let h: u64 = v.iter().map(|x| x.to_bits() as u64).fold(0u64, |a, b| a.wrapping_mul(0x100000001b3).wrapping_add(b));
                            eprintln!("[bs] DEC pos? {nm} f4={:?} fnv={h:#x}", &v[..4]);
                        }
                    }
                }
                pf(2, l);
                let skip_attn = abl.contains("noattn");
                if f.int8_kv {
                    if !skip_attn {
                    if !cu.kv_store_paged_int8_batch(
                        &f.k, &f.v, &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0,
                        &f.kv_scale[l].1, &f.pos, &f.table_dev, 0, cfg.n_head_kv, hd, 1,
                        KV_SHIFT,
                    ) {
                        bail!("kv_store_int8 kernel failed at layer {l}");
                    }
                    if !cu.attn_paged_int8_batch(
                        &f.q, &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0, &f.kv_scale[l].1,
                        &f.attn, &f.scores, &f.pos, &f.table_dev, 0, cfg.n_head,
                        cfg.n_head_kv, hd, scale, 1, self.ctx, KV_SHIFT, if cfg.is_swa(l) { cfg.sliding_window } else { 0 },
                    ) {
                        bail!("attention(int8) kernel failed at layer {l}");
                    }
                    }
                } else {
                    if !skip_attn {
                    if !cu.kv_store_paged_batch(
                        &f.k, &f.v, &f.kv[l].0, &f.kv[l].1, &f.pos, &f.table_dev, 0,
                        cfg.n_head_kv, hd, 1, KV_SHIFT,
                    ) {
                        bail!("kv_store kernel failed at layer {l}");
                    }
                    let win = if cfg.is_swa(l) { cfg.sliding_window } else { 0 };
                    let sk = cu.attn_paged_sk(
                        &f.q, &f.kv[l].0, &f.kv[l].1, &f.attnpart, &f.attn, &f.pos,
                        &f.table_dev, 0, cfg.n_head, cfg.n_head_kv, hd, scale, 1,
                        KV_SHIFT, win, self.ctx,
                    );
                    if !sk && !cu.attn_paged_batch(
                        &f.q, &f.kv[l].0, &f.kv[l].1, &f.attn, &f.scores, &f.pos,
                        &f.table_dev, 0, cfg.n_head, cfg.n_head_kv, hd, scale, 1, self.ctx,
                        KV_SHIFT, win,
                    ) {
                        bail!("attention kernel failed at layer {l}");
                    }
                    }
                }
                if l == 0 && std::env::var("TENSORHIVE_BS_TRACE").is_ok() {
                    let _ = cu.sync_dev();
                    let len = cfg.n_head * hd;
                    let mut v = vec![0f32; len];
                    if cu.download(&f.attn, &mut v) {
                        let h: u64 = v.iter().map(|x| x.to_bits() as u64).fold(0u64, |a, b| a.wrapping_mul(0x100000001b3).wrapping_add(b));
                        eprintln!("[bs] DEC attn-out f4={:?} fnv={h:#x}", &v[..4]);
                    }
                }
                pm(2 + 4 * l);
                if !abl.contains("nogemv") {
                    if cfg.attn_output_gate {
                        if !fused_attn {
                            // q is dead after attention; reuse it for the gate projection.
                            self.dev_gemv(cu, &format!("blk.{l}.attn_gate.weight"), &f.norm, &f.q)?;
                        }
                        let gsrc = if fused_attn { &f.gate } else { &f.q };
                        if !cu.sigmoid_mul_dev(gsrc, &f.attn, &f.attn, cfg.n_head * hd) {
                            bail!("attention gate kernel failed at layer {l}");
                        }
                    }
                    pf(3, l);
                    self.dev_gemv(cu, &format!("blk.{l}.attn_output.weight"), &f.attn, &f.o)?;
                    pf(4, l);
                }
                // Gemma/Muse sandwich norm: the attention output is normed BEFORE
                // the residual add. scr holds the normed output; the fused
                // residual+norm kernel then consumes scr instead of o.
                let residual_src = if let Some(pn) = &f.post_attn_norm[l] {
                    if !cu.rmsnorm_dev(&f.o, pn, &f.scr, cfg.n_embd, cfg.post_norm_eps) {
                        bail!("post-attention norm failed at layer {l}");
                    }
                    &f.scr
                } else {
                    &f.o
                };
                // Residual add and the following RMSNorm share the same data,
                // so they run as one kernel with one pass over x.
                if !cu.rmsnorm_add_dev(&f.x, residual_src, &f.ffn_norm[l], &f.norm, cfg.n_embd, cfg.eps) {
                    bail!("rmsnorm_add kernel failed at layer {l}");
                }
                pm(3 + 4 * l);
                cu.flush_stream();
                if cfg.is_moe() && model.has(&format!("blk.{l}.ffn_gate_exps.weight")) {
                    // Hot experts run their whole FFN on the GPU from the VRAM
                    // cache; the rest falls back to the CPU tier. GPU chains
                    // enqueue first so CPU compute overlaps them.
                    let prof = std::env::var("TENSORHIVE_MOE_PROF").is_ok();
                    acc_chain += t_chain.elapsed().as_nanos();
                    if let Some((_, e1)) = evs { cu.evt_mark(e1); }
                    let t_dl = std::time::Instant::now();
                    let pin = if std::env::var("TENSORHIVE_NO_PIN").is_err() {
                        static PIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        let mut p = PIN.load(std::sync::atomic::Ordering::Relaxed);
                        if p == 0 {
                            p = cu.pinned_alloc(cfg.n_embd * 4) as usize;
                            if p != 0 { PIN.store(p, std::sync::atomic::Ordering::Relaxed); }
                        }
                        p as *mut f32
                    } else { std::ptr::null_mut() };
                    let mut hv;
                    let h: &[f32] = if !pin.is_null() {
                        if !cu.download_ptr(f.norm.ptr(), unsafe { std::slice::from_raw_parts_mut(pin as *mut u8, cfg.n_embd * 4) }) {
                            bail!("activation download failed at layer {l}");
                        }
                        unsafe { std::slice::from_raw_parts(pin, cfg.n_embd) }
                    } else {
                        hv = vec![0f32; cfg.n_embd];
                        if !cu.download(&f.norm, &mut hv) {
                            bail!("activation download failed at layer {l}");
                        }
                        &hv
                    };
                    if prof {
                        FWD_T_DOWNLOAD_NS.fetch_add(t_dl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        FWD_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    acc_dl += t_dl.elapsed().as_nanos();
                    if let Some((e0, e1)) = evs { acc_gpuchain += cu.evt_ms(e0, e1); }
                    if self.tuning.time_fwd && l == 20 {
                        let t2 = std::time::Instant::now();
                        let mut h2 = vec![0f32; cfg.n_embd];
                        let ok2 = cu.download(&f.norm, &mut h2);
                        eprintln!("[dl2] empty-queue re-download {:.2}ms ok{}", t2.elapsed().as_secs_f64()*1e3, ok2);
                        let t3 = std::time::Instant::now();
                        let ok3 = cu.download(&f.norm, &mut h2);
                        eprintln!("[dl3] immediate re-download {:.2}ms ok{}", t3.elapsed().as_secs_f64()*1e3, ok3);
                    }
                    let t_moe = std::time::Instant::now();
                    self.moe_ffn_mixed(cu, &mut f, l, h)?;
                    if prof {
                        FWD_T_MOE_NS.fetch_add(t_moe.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    acc_moe += t_moe.elapsed().as_nanos();
                    let t_res = std::time::Instant::now();
                    let t_ra = std::time::Instant::now();
                    if !cu.add_dev(&f.x, &f.ff, cfg.n_embd) {
                        bail!("expert residual add failed at layer {l}");
                    }
                    cu.flush_stream();
                    acc_res += t_ra.elapsed().as_nanos();
                    if prof {
                        FWD_T_RESIDUAL_NS.fetch_add(t_ra.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    if prof {
                        FWD_T_RESIDUAL_NS.fetch_add(t_res.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        FWD_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if self.pos == 5 && std::env::var("TENSORHIVE_DEBUG_LAYERS").is_ok() {
                        let mut xv = vec![0f32; cfg.n_embd];
                        if cu.download(&f.x, &mut xv) {
                            let n: f32 = xv.iter().map(|v| v * v).sum::<f32>().sqrt();
                            eprintln!("[dbg] pos5 l{l} xnorm {n:.4}");
                        }
                    }
                } else {
                    pf(5, l);
                    if !self.try_fused_ffn(cu, &mut f, l) {
                        self.dev_gemv(cu, &format!("blk.{l}.ffn_gate.weight"), &f.norm, &f.gate)?;
                        self.dev_gemv(cu, &format!("blk.{l}.ffn_up.weight"), &f.norm, &f.up)?;
                    }
                    pf(5, l);
                    let act_ok = if cfg.activation == "gelu" {
                        cu.gelu_mul_dev(&f.gate, &f.up, &f.act, cfg.n_ff)
                    } else {
                        cu.silu_mul_dev(&f.gate, &f.up, &f.act, cfg.n_ff)
                    };
                    if !act_ok {
                        bail!("activation kernel failed at layer {l}");
                    }
                    pf(6, l);
                    self.dev_gemv(cu, &format!("blk.{l}.ffn_down.weight"), &f.act, &f.ff)?;
                    pf(7, l);
                    if let Some(pn) = &f.post_ffw_norm[l] {
                        if !cu.rmsnorm_dev(&f.ff, pn, &f.scr, cfg.n_embd, cfg.post_norm_eps) {
                            bail!("post-ffw norm failed at layer {l}");
                        }
                        if !cu.add_dev(&f.x, &f.scr, cfg.n_embd) {
                            bail!("ffn residual add failed at layer {l}");
                        }
                    } else if !cu.add_dev(&f.x, &f.ff, cfg.n_embd) {
                        bail!("ffn residual add failed at layer {l}");
                    }
                }
                pm(4 + 4 * l);
            }
            if std::env::var("TENSORHIVE_DEBUG_HEAD").is_ok() && self.pos == 5 {
                let mut xv = vec![0f32; cfg.n_embd];
                if cu.download(&f.x, &mut xv) {
                    let bytes: Vec<u8> = xv.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write("final_x_pos5.bin", bytes);
                    eprintln!("[dump] final x pos5 written");
                }
            }
            if self.tuning.time_fwd {
                let tot = t_loopall.elapsed().as_nanos() as f64 / 1e6;
                let sum = (acc_chain + acc_dl + acc_moe + acc_res) as f64 / 1e6;
                eprintln!("[tok] loop {:.1}ms = chain {:.1} + dl {:.1} + moe {:.1} + res {:.1} | unacct {:.1} | gpu-chain {:.1}ms",
                    tot, acc_chain as f64/1e6, acc_dl as f64/1e6, acc_moe as f64/1e6, acc_res as f64/1e6, tot - sum, acc_gpuchain);
            }
            pm(4 * cfg.n_layer + 1);
            if !cu.rmsnorm_dev(&f.x, &f.out_norm, &f.norm, cfg.n_embd, cfg.eps) {
                bail!("final rmsnorm failed");
            }
            if std::env::var("TENSORHIVE_DEBUG_HEAD").is_ok() && self.pos == 5 {
                let mut xv = vec![0f32; cfg.n_embd];
                if cu.download(&f.norm, &mut xv) {
                    let bytes: Vec<u8> = xv.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let _ = std::fs::write("final_normed_pos5.bin", bytes);
                    eprintln!("[dump] final normed pos5 written");
                }
            }
            let head = if model.has("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            pm(4 * cfg.n_layer + 2);
            self.dev_gemv(cu, head, &f.norm, &f.logits)?;
            if (cfg.logit_scale != 1.0 || cfg.final_logit_softcapping != 0.0)
                && !cu.logit_transform_dev(&f.logits, cfg.vocab, cfg.logit_scale, cfg.final_logit_softcapping)
            {
                bail!("logit transform kernel failed");
            }
            pm(4 * cfg.n_layer + 3);
            Ok(())
            })();
            if let Err(e) = step_res {
                if capturing {
                    // Discard the partial capture, latch the failure and
                    // re-run the step uncaptured below.
                    let _ = cu.end_capture_instantiate();
                    f.graph_failed += 1;
                    continue;
                }
                return Err(e);
            }
            if capturing {
                let cap_result = cu.end_capture_instantiate();
                match cap_result {
                    Some(exec) => {
                        f.graph = Some(exec);
                        f.graph_gen = cu.weight_generation();
                        // Captured launches are not executed: replay them.
                        if !cu.launch_graph(exec) {
                            f.graph = None;
                            f.graph_failed += 1;
                        }
                    }
                    None => f.graph_failed += 1,
                }
                if f.graph.is_none() {
                    // Re-run the step without capture.
                    continue;
                }
            }
            drop(guard);
            break;
            }
            let enq = t_fwd.elapsed();
            if !cu.sync_dev() {
                bail!("GPU sync failed");
            }
            if self.tuning.time_fwd {
                eprintln!("[fwd] enqueue {:.2} ms total {:.2} ms", enq.as_secs_f64()*1000.0, t_fwd.elapsed().as_secs_f64()*1000.0);
            }
            if fwdprof && pev.len() >= 4 * cfg.n_layer + 4 {
                let mut attnproj = 0f32;
                let mut outproj = 0f32;
                let mut ffn = 0f32;
                for l in 0..cfg.n_layer {
                    attnproj += cu.evt_ms(pev[1 + 4 * l], pev[2 + 4 * l]);
                    outproj += cu.evt_ms(pev[2 + 4 * l], pev[3 + 4 * l]);
                    ffn += cu.evt_ms(pev[3 + 4 * l], pev[4 + 4 * l]);
                }
                let headms = cu.evt_ms(pev[4 * cfg.n_layer + 2], pev[4 * cfg.n_layer + 3]);
                let prehead = cu.evt_ms(pev[4 * cfg.n_layer + 1], pev[4 * cfg.n_layer + 2]);
                let total = cu.evt_ms(pev[0], pev[4 * cfg.n_layer + 3]);
                let first = cu.evt_ms(pev[0], pev[1]);
                eprintln!("[fwdprof] tot {:.1} = attnproj {:.1} + outproj+res {:.1} + ffn {:.1} + prehead {:.2} + head {:.2} | first {:.2}",
                    total, attnproj, outproj, ffn, prehead, headms, first);
                if pev.len() >= fbase + 8 {
                    let fb = fbase;
                    let e = |i: usize| pev[fb + i];
                    let ms = |a: *mut std::ffi::c_void, b: *mut std::ffi::c_void| cu.evt_ms(a, b);
                    eprintln!("[fine0] rmsnorm {:.1} qkvg {:.1} qknorm+rope {:.1} attn {:.1} sigmoid {:.1} outgemv {:.1} postnorm+rmsadd {:.1} | ffngu {:.1} silu {:.1} down {:.1} postffw+add {:.1} (us/layer0)",
                        ms(pev[1], e(0)) * 1000.0,
                        ms(e(0), e(1)) * 1000.0,
                        ms(e(1), e(2)) * 1000.0,
                        ms(e(2), pev[2]) * 1000.0,
                        ms(pev[2], e(3)) * 1000.0,
                        ms(e(3), e(4)) * 1000.0,
                        ms(e(4), pev[3]) * 1000.0,
                        ms(pev[3], e(5)) * 1000.0,
                        ms(e(5), e(6)) * 1000.0,
                        ms(e(6), e(7)) * 1000.0,
                        ms(e(7), pev[4]) * 1000.0);
                }
            }
            let mut logits = vec![0f32; cfg.vocab];
            if !cu.download(&f.logits, &mut logits) {
                bail!("GPU logits download failed");
            }
            Ok(logits)
        })();
        self.fwd = Some(f);
        let logits = res?;
        self.pos += 1;
        Ok(logits)
    }

    /// Launch one GEMV on the device into a device-resident output buffer.
    /// Build or refresh the device-side unit tables for the fused
    /// multi-projection gemv. Every projection is split into 256-row units;
    /// unit u of tensor T gets weight pointer T+u*256*row_bytes and output
    /// pointer out+u*256*4. Returns (attn_units_per_layer, ffn_units_per_layer,
    /// attn_rows_per_layer, ffn_rows_per_layer) or None when the arch or
    /// dtypes are ineligible (caller falls back to per-matrix gemvs).
    /// Bitwise safety: the fused kernel reproduces the v2 gemv lane math
    /// row-for-row and shares one deterministic quantization of the input,
    /// so outputs are bit-identical to the unfused sequence.
    fn ensure_fuse_tables(&self, cu: &Cuda, f: &mut FwdState) -> Option<(usize, usize, usize, usize)> {
        if std::env::var("TENSORHIVE_NOQKVFUSE").is_ok() {
            return None;
        }
        let cfg = &self.model.cfg;
        let nl = cfg.n_layer;
        let cols = cfg.n_embd;
        if cols % 256 != 0 {
            return None;
        }
        // Shape/dtype probe on layer 0; the arch family is uniform across layers.
        let probe = |name: &str| -> Option<usize> {
            let t = self.model.tensor(name).ok()?;
            if t.dtype != crate::quant::GGML_TYPE_Q4_K {
                return None;
            }
            let c = t.dims[0] as usize;
            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
            if c != cols || rows % 256 != 0 {
                return None;
            }
            Some(rows)
        };
        let qr = probe("blk.0.attn_q.weight")?;
        let kr = probe("blk.0.attn_k.weight")?;
        let vr = probe("blk.0.attn_v.weight")?;
        let gate_rows = if cfg.attn_output_gate {
            probe("blk.0.attn_gate.weight")?
        } else {
            0
        };
        let fgr = probe("blk.0.ffn_gate.weight")?;
        let fur = probe("blk.0.ffn_up.weight")?;
        let attn_units = (qr + kr + vr + gate_rows) / 256;
        let ffn_units = (fgr + fur) / 256;
        let attn_rows = qr + kr + vr + gate_rows;
        let ffn_rows = fgr + fur;
        let gen = cu.weight_generation();
        if f.fuse_wtab.is_some() && f.fuse_gen == gen {
            return Some((attn_units, ffn_units, attn_rows, ffn_rows));
        }
        // (Re)build: weight pointers are stable between generation bumps.
        let row_bytes = cols / 256 * 144;
        let total_units = nl * (attn_units + ffn_units);
        let mut wv: Vec<u64> = Vec::with_capacity(total_units);
        let mut yv: Vec<u64> = Vec::with_capacity(total_units);
        for l in 0..nl {
            let mut push = |name: String, rows: usize, out: *mut std::ffi::c_void| -> Option<()> {
                let t = self.model.tensor(&name).ok()?;
                let data = self.model.gguf.tensor_bytes(t).ok()?;
                let base = cu.quant_weight_ptr(&name, rows, cols, t.dtype, data)?;
                for u in 0..rows / 256 {
                    wv.push(base as u64 + (u * 256 * row_bytes) as u64);
                    yv.push(out as u64 + (u * 256 * 4) as u64);
                }
                Some(())
            };
            push(format!("blk.{l}.attn_q.weight"), qr, f.q.ptr())?;
            push(format!("blk.{l}.attn_k.weight"), kr, f.k.ptr())?;
            push(format!("blk.{l}.attn_v.weight"), vr, f.v.ptr())?;
            if gate_rows > 0 {
                // The attention-gate projection shares the ffn-gate output
                // buffer: the two writes are separated by the whole
                // attention/ffn sequence, so the static table can point at
                // the same memory.
                push(format!("blk.{l}.attn_gate.weight"), gate_rows, f.gate.ptr())?;
            }
        }
        for l in 0..nl {
            let mut push = |name: String, rows: usize, out: *mut std::ffi::c_void| -> Option<()> {
                let t = self.model.tensor(&name).ok()?;
                let data = self.model.gguf.tensor_bytes(t).ok()?;
                let base = cu.quant_weight_ptr(&name, rows, cols, t.dtype, data)?;
                for u in 0..rows / 256 {
                    wv.push(base as u64 + (u * 256 * row_bytes) as u64);
                    yv.push(out as u64 + (u * 256 * 4) as u64);
                }
                Some(())
            };
            push(format!("blk.{l}.ffn_gate.weight"), fgr, f.gate.ptr())?;
            push(format!("blk.{l}.ffn_up.weight"), fur, f.up.ptr())?;
        }
        let wb = unsafe { std::slice::from_raw_parts(wv.as_ptr() as *const u8, wv.len() * 8) };
        let yb = unsafe { std::slice::from_raw_parts(yv.as_ptr() as *const u8, yv.len() * 8) };
        let need = total_units * 8;
        let realloc = match &f.fuse_wtab {
            Some(b) => b.bytes() < need,
            None => true,
        };
        if realloc {
            f.fuse_wtab = cu.alloc_buf(need);
            f.fuse_ytab = cu.alloc_buf(need);
        }
        let (wt, yt) = match (&f.fuse_wtab, &f.fuse_ytab) {
            (Some(a), Some(b)) => (a, b),
            _ => return None,
        };
        if !cu.upload_bytes_raw(wt.ptr(), wb) || !cu.upload_bytes_raw(yt.ptr(), yb) {
            return None;
        }
        f.fuse_gen = gen;
        if std::env::var("TENSORHIVE_FUSE_DEBUG").is_ok() {
            eprintln!("[fuse] tables built: attn_units {attn_units} ffn_units {ffn_units} gen {gen}");
        }
        Some((attn_units, ffn_units, attn_rows, ffn_rows))
    }

    /// Fused attention projections: one quantize + one grid for q/k/v(/gate).
    /// Returns false on any ineligibility; the caller runs per-matrix gemvs.
    fn try_fused_attn(&self, cu: &Cuda, f: &mut FwdState, l: usize) -> bool {
        let cfg = &self.model.cfg;
        let cols = cfg.n_embd;
        let (au, _fu, ar, _fr) = match self.ensure_fuse_tables(cu, f) {
            Some(v) => v,
            None => return false,
        };
        let (wt, yt) = match (&f.fuse_wtab, &f.fuse_ytab) {
            (Some(a), Some(b)) => (a, b),
            _ => return false,
        };
        let off = l * au * 8;
        cu.gemv_multi_tab_q4k(
            &f.norm,
            cols,
            unsafe { wt.ptr().byte_add(off) },
            unsafe { yt.ptr().byte_add(off) },
            256,
            ar,
        )
    }

    /// Fused ffn gate+up projections, same contract as try_fused_attn.
    fn try_fused_ffn(&self, cu: &Cuda, f: &mut FwdState, l: usize) -> bool {
        let cfg = &self.model.cfg;
        let cols = cfg.n_embd;
        let nl = cfg.n_layer;
        let (au, fu, _ar, fr) = match self.ensure_fuse_tables(cu, f) {
            Some(v) => v,
            None => return false,
        };
        let (wt, yt) = match (&f.fuse_wtab, &f.fuse_ytab) {
            (Some(a), Some(b)) => (a, b),
            _ => return false,
        };
        let off = (nl * au + l * fu) * 8;
        cu.gemv_multi_tab_q4k(
            &f.norm,
            cols,
            unsafe { wt.ptr().byte_add(off) },
            unsafe { yt.ptr().byte_add(off) },
            256,
            fr,
        )
    }

    fn dev_gemv(&self, cu: &Cuda, name: &str, x: &DevBuf, y: &DevBuf) -> Result<()> {
        let t = self.model.tensor(name)?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let data = self.model.gguf.tensor_bytes(t)?;
        // dp4a path (Q8 activations) first, then the float GEMV.
        let use_dp4a = !self.tuning.no_dp4a;
        if use_dp4a && cu.gemv_dev_dp4a(name, rows, cols, t.dtype, data, x, y) {
            return Ok(());
        }
        let ok = cu.gemv_dev(name, rows, cols, t.dtype, data, x, y);
        if !ok {
            bail!("GPU GEMV failed for {name}");
        }
        Ok(())
    }

    /// Like `moe_ffn`, but for a whole prompt batch: every routed expert is
    /// loaded once per layer and reused by all tokens that selected it. This
    /// cuts expert I/O from batch*top_k reads per layer to at most n_expert.

    fn moe_ffn_batch(&mut self, l: usize, xs: &[Vec<f32>], bdev: Option<&BatchDevPlanes>) -> Result<Vec<Vec<f32>>> {
        // Safe retirement point for the previous layer's upload-source arrays:
        // entering this call means the norm download of this layer already
        // drained the compute stream, so every async idx/wgt upload of the
        // last layer has retired and the backing Vec memory may be freed.
        self.gpuw_idx_keepalive.clear();
        // Safe to retire the merge staging of the previous layer here too:
        // the norm download drained the compute stream, so the async upload
        // has long completed.
        self.batch_merge_keepalive.clear();
        let t_batch_start = std::time::Instant::now();
        let cfg = self.model.cfg.clone();
        // MEASUREMENT-ONLY knob: topk reduction in prefill destroys output
        // quality but halves expert MACs — used to discriminate kernel-bound
        // vs serialization-bound wall structure.
        let k = std::env::var("TENSORHIVE_TOPK_PREFILL")
            .ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(cfg.n_expert_used)
            .min(cfg.n_expert);
        let t_route0 = std::time::Instant::now();
        let mut routes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(xs.len());
        let mut all_experts = Vec::new();
        // One parallel pass over tokens for the whole layer: a rayon fork-join
        // per token cost ~0.2 ms each (measured 3.5-4.6 s per long prefill),
        // while the actual router arithmetic is microseconds.
        let router_name = format!("blk.{l}.ffn_gate_inp.weight");
        let all_logits: Vec<Vec<f32>> = {
            use rayon::prelude::*;
            xs.par_iter()
                .map(|x| {
                    // f32 router rows are contiguous — dot them directly.
                    match self.model.tensor(&router_name).ok().and_then(|t| {
                        let cols = t.dims[0] as usize;
                        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                        let rb = crate::quant::nbytes(t.dtype, cols).ok()?;
                        let data = self.model.gguf.tensor_bytes(t).ok()?;
                        if t.dtype != 0 {
                            return None;
                        }
                        let mut outv = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let row = &data[r * rb..(r + 1) * rb];
                            let wf = unsafe {
                                std::slice::from_raw_parts(row.as_ptr() as *const f32, cols)
                            };
                            outv.push(crate::simd::dot(wf, x));
                        }
                        Some(outv)
                    }) {
                        Some(v) => v,
                        None => self.model.matvec_cpu(&router_name, x).unwrap_or_default(),
                    }
                })
                .collect()
        };
        for router in all_logits {
            let x = &xs[routes.len()];
            if l == 0 && std::env::var("TENSORHIVE_DEBUG_ROUTER").is_ok() {
                eprintln!("[dbg] l0 router logits: {:?}", router);
                eprintln!("[dbg] l0 x norm: {:.4} first8: {:?}", x.iter().map(|v| v*v).sum::<f32>().sqrt(), &x[..8]);
            }
            let mut probs = router;
            softmax(&mut probs);
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
            if !crate::slice::drop_experts().is_empty() {
                order.retain(|&e| !crate::slice::drop_experts().contains(&(l, e)));
            }
            order.truncate(k);
            let wsum: f32 = order.iter().map(|&e| probs[e]).sum();
            let wnorm = if cfg.expert_weights_norm {
                if wsum > 0.0 { wsum } else { 1.0 }
            } else {
                1.0
            };
            let picked: Vec<(usize, f32)> = order.iter().map(|&e| (e, probs[e] * cfg.expert_weights_scale / wnorm)).collect();
            for (e, _) in &picked {
                if !all_experts.contains(e) {
                    all_experts.push(*e);
                }
            }
            routes.push(picked);
            if let Ok(path) = std::env::var("TENSORHIVE_SLICE_RDUMP") {
                let _ = crate::slice::route_stats(l, &probs, &order, &path);
            }
        }
        PF_ROUTE_NS.fetch_add(t_route0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        {
            // Width is the physically honest mode discriminator: wide passes
            // touch most experts once (prefill-class pollution) regardless of
            // which API entry produced them.
            let mode = if xs.len() > 8 { b'P' } else { b'D' };
            let base = self.trace_pos_base;
            for (i, picked) in routes.iter().enumerate() {
                let ids: Vec<usize> = picked.iter().map(|(e, _)| *e).collect();
                self.trace_route(mode, base + i, l, &ids);
            }
        }
        if !self.moe_zc {
            let predicted = self.tier.predict(l, 8, 0.3);
            if !predicted.is_empty() {
                self.tier.prefetch_experts(&self.model, l, &predicted);
            }
            self.tier.prefetch_experts(&self.model, l, &all_experts);
            self.tier.note_prefetch_result(&predicted, &all_experts);
        }
        self.tier.observe(l, &all_experts);
        // Zero-copy mode reads experts straight from the mmap: in the
        // RAM-resident regime (Q2_K) copy-tier duplicates the entire 45GB
        // expert set in anonymous memory on first touch, which does not fit
        // and thrashes. The mapping already IS the cache.
        // Experts resident in VRAM must not be host-loaded at all: their file
        // pages were dropped at placement time, so loading them re-reads
        // ~109 MB per expert from disk for work the GPU could do instead.
        let mut gpu_resident: std::collections::HashSet<usize> = std::collections::HashSet::new();
        if bdev.is_some() {
            if let Some(cache) = self.gpu_experts.as_ref() {
                for &e in &all_experts {
                    if cache.entries.contains_key(&(l, e)) {
                        gpu_resident.insert(e);
                    }
                }
            }
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            if xs.len() <= 16 {
                PASS_NARROW_EXPERTS.fetch_add(all_experts.len() as u64, Relaxed);
                PASS_NARROW_TOKENS.fetch_add(xs.len() as u64, Relaxed);
                PASS_NARROW_GPURES.fetch_add(gpu_resident.len() as u64, Relaxed);
                PASS_NARROW_LAYERS.fetch_add(1, Relaxed);
            } else {
                PASS_WIDE_EXPERTS.fetch_add(all_experts.len() as u64, Relaxed);
                PASS_WIDE_TOKENS.fetch_add(xs.len() as u64, Relaxed);
                PASS_WIDE_GPURES.fetch_add(gpu_resident.len() as u64, Relaxed);
            }
        }
        enum BW {
            Zc(std::sync::Arc<crate::tier::ExpertWeightsZc>),
            Copy(std::sync::Arc<crate::tier::ExpertWeights>),
        }
        let mut loaded: Vec<(usize, BW)> = Vec::new();
        // The large-page RAM tier is consulted first regardless of mode:
        // experts already resident there must be used in place. Loading them
        // again through the copy tier duplicates gigabytes into fresh
        // anonymous memory under exactly the memory pressure the arena
        // creates — measured prefill cost of the mistake: 21.8s vs 8.2s for
        // a 9-token prompt, all of it thrash, none of it compute.
        let mut resident: std::collections::HashSet<usize> = std::collections::HashSet::new();
        if let Some(rc) = self.ram_experts.as_mut() {
            for &e in &all_experts {
                if let Some(ew) = rc.entries.get(&(l, e)) {
                    rc.hits += 1;
                    MOE_RAM_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    loaded.push((e, BW::Copy(ew.clone())));
                    resident.insert(e);
                }
            }
        }
        let t_loads0 = std::time::Instant::now();
        let remaining: Vec<usize> = all_experts.iter().copied().filter(|e| !resident.contains(e) && !gpu_resident.contains(e)).collect();
        if self.moe_zc {
            for e in remaining {
                let w = crate::tier::ExpertWeightsZc::load(&self.model, l, e)?;
                loaded.push((e, BW::Zc(std::sync::Arc::new(w))));
            }
        } else {
            let est = {
                let t = self.model.tensor(&format!("blk.{l}.ffn_gate_exps.weight"))?;
                let per = t.dims[0] as usize * t.dims[1] as usize;
                3 * crate::quant::nbytes(t.dtype, per).unwrap_or(per * 4)
            };
            self.tier.begin_batch(remaining.len(), est);
            for e in remaining {
                let w = self.tier.get_or_load(&self.model, l, e)?;
                loaded.push((e, BW::Copy(w)));
            }
            self.tier.end_batch();
        }
        PF_LOADS_NS.fetch_add(t_loads0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // Group routes by expert: an expert picked by k tokens decodes each
        // weight row once and applies it to all k activations.
        let mut by_expert: std::collections::HashMap<usize, Vec<(usize, f32)>> =
            std::collections::HashMap::new();
        for (t, picked) in routes.iter().enumerate() {
            for (e, weight) in picked {
                by_expert.entry(*e).or_default().push((t, *weight));
            }
        }
        // VRAM-resident expert offload: without this, prefill re-read every
        // resident expert from disk (its pages were dropped from the cache at
        // placement time) and computed it on the CPU while the GPU sat idle —
        // measured ~40-47% of all prefill expert work. Here the resident
        // chains are enqueued on the device straight out of the batch norm
        // buffer BEFORE the CPU even starts loading the misses, so the two
        // lanes overlap; results accumulate into the device ff slab and merge
        // with the CPU part at the end of the pass.
        let mut gpu_done = false;
        if let Some(pl) = bdev {
            if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                let ff_all = crate::cuda::DevBuf::view(pl.ff.ptr(), pl.batch * pl.embd * 4);
                if !cu.fill_zero_dev(&ff_all, pl.batch * pl.embd) {
                    bail!("batch expert accumulator zeroing failed at layer {l}");
                }
            }
        }
        if let Some(pl) = bdev {
            // The scratch pair is lazily allocated on first decode use, but
            // prefill runs before any decode — materialize it here.
            if let Some(cache) = self.gpu_experts.as_mut() {
                if cache.scratch_down.is_none() {
                    if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                        if let Some(s) = cu.alloc_buf(pl.embd * 4) {
                            cache.scratch_down = Some(s);
                        }
                        if cache.scratch_cpu.is_none() {
                            cache.scratch_cpu = cu.alloc_buf(pl.embd * 4);
                        }
                    }
                }
            }
            if let (Some(cache), Some(Gpu::Cuda(cu))) = (self.gpu_experts.as_mut(), self.model.gpu.as_ref()) {
                let hit_ids: Vec<usize> = by_expert.keys().filter(|e| gpu_resident.contains(*e)).copied().collect();
                let t_hit0 = std::time::Instant::now();
                if !hit_ids.is_empty() {
                    let embd = pl.embd;
                    // Token-grouped batch chains: the expert's weight rows stream
                    // exactly once for the whole width instead of once per token,
                    // and the launch count is width-independent (~5 vs 4w+).
                    // Falls back to per-token chains with TENSORHIVE_NO_BATCHV3.
                    // The path is chosen up front, before any scratch or KV
                    // write: a layer whose expert dtypes lack idx-capable
                    // batchv3 kernels takes the per-token branch instead of
                    // failing mid-chain with the step half-written (A15).
                    let chain_ok = hit_ids.iter().all(|e| {
                        match cache.entries.get(&(l, *e)) {
                            Some(ent) => batchv3_chain_supported(ent.gate.5, ent.up.5, ent.down.5),
                            None => false,
                        }
                    });
                    if std::env::var("TENSORHIVE_NO_BATCHV3").is_err() && chain_ok {
                        let nff = cache.entries.get(&(l, hit_ids[0])).map(|e| e.gate.3).unwrap_or(0);
                        let total_uses: usize = hit_ids.iter().map(|e| by_expert.get(e).map(|v| v.len()).unwrap_or(0)).sum();
                        // materialize scratch lazily
                        if cache.batch_idx.as_ref().map(|b| b.bytes() < total_uses.max(1) * 4).unwrap_or(true) {
                            if let Some(b) = cu.alloc_buf(total_uses.max(16) * 4) { cache.batch_idx = Some(b); }
                            if let Some(b) = cu.alloc_buf(total_uses.max(16) * 4) { cache.batch_wgt = Some(b); }
                        }
                        if cache.batch_downout.is_none() {
                            cache.batch_downout = cu.alloc_buf(pl.batch * embd * 4);
                        }
                        if cache.batch_q8n.is_none() {
                            cache.batch_q8n = cu.alloc_buf(pl.batch * embd);
                            cache.batch_q8nd = cu.alloc_buf(pl.batch * (embd / 32) * 4);
                        }
                        // MMQ activation scratch: (cols_padded/128) blocks x rows
                        // padded to the widest tile, 144 bytes per block-row.
                        let mmq_on = std::env::var("TENSORHIVE_NO_MMQ").is_err() && cu.mmq_available();
                        let mmq3_on = std::env::var("TENSORHIVE_NO_MMQ").is_err() && cu.mmq3_available();
                        let (bi, bw, bd, q8n, q8nd) = match (
                            cache.batch_idx.as_ref(), cache.batch_wgt.as_ref(),
                            cache.batch_downout.as_ref(), cache.batch_q8n.as_ref(), cache.batch_q8nd.as_ref(),
                        ) {
                            (Some(a), Some(b), Some(c), Some(d), Some(e)) => (a, b, c, d, e),
                            _ => bail!("batch expert scratch allocation failed at layer {l}"),
                        };
                        // quantize the whole norm slab once per layer
                        let norm_all = crate::cuda::DevBuf::view(pl.norm.ptr(), pl.batch * embd * 4);
                        if !cu.quantize_q8_batch_to(&norm_all, pl.batch, embd, q8n.ptr(), q8nd.ptr()) {
                            bail!("batch norm quantization failed at layer {l}");
                        }
                        // one combined index/weight upload for all hit experts
                        let mut idx_h: Vec<i32> = Vec::with_capacity(total_uses);
                        let mut wgt_h: Vec<f32> = Vec::with_capacity(total_uses);
                        let mut offs: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
                        for &e in &hit_ids {
                            offs.insert(e, idx_h.len());
                            if let Some(uses) = by_expert.get(&e) {
                                for &(t, w) in uses {
                                    idx_h.push(t as i32);
                                    wgt_h.push(w);
                                }
                            }
                        }
                        let idx_bytes = unsafe {
                            std::slice::from_raw_parts(idx_h.as_ptr() as *const u8, idx_h.len() * 4)
                        };
                        let wgt_bytes = unsafe {
                            std::slice::from_raw_parts(wgt_h.as_ptr() as *const u8, wgt_h.len() * 4)
                        };
                        let up1 = cu.upload_async_dev(bi.ptr(), idx_bytes);
                        let up2 = cu.upload_async_dev(bw.ptr(), wgt_bytes);
                        if !(up1 && up2) {
                            bail!("batch expert idx upload failed at layer {l}");
                        }
                        let evt_chain_start = cu.evt_new();
                        let evt_chain_end = cu.evt_new();
                        cu.event_record_on(evt_chain_start, cu.raw_stream());
                        for &e in &hit_ids {
                            let uses = by_expert.remove(&e).unwrap();
                            let w = uses.len();
                            let ent = cache.entries.get(&(l, e)).unwrap();
                            let (gp, grb, gnb, gr, gc, gdt) = ent.gate;
                            let (upp, urb, unb, ur, uc, udt) = ent.up;
                            let (dp, drb, dnb, dr, dc, ddt) = ent.down;
                            let base = offs[&e];
                            let idxp = (bi.ptr() as usize + base * 4) as *mut std::ffi::c_void;
                            let wgtp = (bw.ptr() as usize + base * 4) as *mut std::ffi::c_void;
                            let gv = crate::cuda::DevBuf::view(pl.gate.ptr(), w * gr * 4);
                            let uv = crate::cuda::DevBuf::view(pl.up.ptr(), w * gr * 4);
                            let av = crate::cuda::DevBuf::view(pl.act.ptr(), w * gr * 4);
                            let dv = crate::cuda::DevBuf::view(bd.ptr(), w * embd * 4);
                            let ff_all = crate::cuda::DevBuf::view(pl.ff.ptr(), pl.batch * embd * 4);
                            // MMQ tensor-core path for wide q2_K experts: the
                            // activation quantization differs from batchv3's
                            // (D2S6 per-64 scales vs per-32) so numerics drift
                            // within fp16-noise, validated in examples/mmqvalid.
                            // Grow-to-fit MMQ scratch: gate/up quantize embd
                            // cols, the down projection quantizes expert_ff
                            // cols — the buffer must cover the largest.
                            let mmq_cols = gc.max(uc).max(dc);
                            let mmq_need = ((mmq_cols + 511) & !511) / 128 * (pl.batch + 32) * 144;
                            if (mmq_on || mmq3_on) && cache.batch_mmq_yq.as_ref().map(|b| b.bytes() < mmq_need).unwrap_or(true) {
                                cache.batch_mmq_yq = cu.alloc_buf(mmq_need);
                            }
                            let use_mmq = mmq_on
                                && w >= 8
                                && gdt == crate::quant::GGML_TYPE_Q2_K
                                && udt == crate::quant::GGML_TYPE_Q2_K
                                && gr % 128 == 0 && gc % 256 == 0
                                && ur % 128 == 0 && uc % 256 == 0
                                && cache.batch_mmq_yq.is_some();
                            let (s1, s2) = if use_mmq {
                                let yq = cache.batch_mmq_yq.as_ref().unwrap();
                                let okq = cu.mmq_quantize_d2s6(pl.norm.ptr(), idxp, yq.ptr(), gc, w, embd);
                                let g1 = okq && cu.mmq_q2k(gp, yq.ptr(), gv.ptr(), gr, gc, w);
                                let g2 = g1 && cu.mmq_q2k(upp, yq.ptr(), uv.ptr(), ur, uc, w);
                                (g1, g2)
                            } else {
                                let q1 = cu.gemv_batch_q8_idx_raw(gp, grb, gnb, gr, gc, gdt, q8n.ptr(), q8nd.ptr(), &gv, w, idxp);
                                let q2 = q1 && cu.gemv_batch_q8_idx_raw(upp, urb, unb, ur, uc, udt, q8n.ptr(), q8nd.ptr(), &uv, w, idxp);
                                (q1, q2)
                            };
                            let s3 = s2 && cu.silu_mul_batch(&gv, &uv, &av, gr, w);
                            // q3_K MMQ for the down projection: the silu output
                            // is already compact per-expert, so no ids gather —
                            // dense rows of stride gr. Stream ordering makes the
                            // scratch reuse safe (gate/up reads retire first).
                            let use_mmq3 = mmq3_on
                                && w >= 8
                                && ddt == crate::quant::GGML_TYPE_Q3_K
                                && dr % 128 == 0 && dc % 256 == 0
                                && cache.batch_mmq_yq.is_some();
                            let s4 = if use_mmq3 {
                                let yq = cache.batch_mmq_yq.as_ref().unwrap();
                                let okq = cu.mmq_quantize_d4(av.ptr(), std::ptr::null_mut(), yq.ptr(), dc, w, gr);
                                s3 && okq && cu.mmq_q3k(dp, yq.ptr(), dv.ptr(), dr, dc, w)
                            } else {
                                s3 && cu.gemv_batch_dp4a_raw(dp, drb, dnb, dr, dc, ddt, &av, &dv, w, std::ptr::null_mut())
                            };
                            let s5 = s4 && cu.scatter_axpy_dev(&ff_all, &dv, idxp, wgtp, embd, w);
                            if !s5 {
                                bail!("batchv3 expert chain failed at layer {l}: gate{s1} up{s2} silu{s3} down{s4} axpy{s5}");
                            }
                            PF_GPU_OFFLOAD.fetch_add(w as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        cu.event_record_on(evt_chain_end, cu.raw_stream());
                        // The hit-chain sync is gone: the only thing it
                        // protected was the host index arrays backing the
                        // async idx/wgt uploads, and those now retire through
                        // the engine-level keepalive (cleared at next layer's
                        // post-drain entry). Removing the drain lets the copy
                        // engine and the compute stream pipeline across layers
                        // — the experiment that proved this safe in numerics
                        // was TENSORHIVE_HITCHAIN_NOSYNC; the leak it needed is
                        // what the keepalive replaces. TENSORHIVE_HITCHAIN_SYNC
                        // restores the old drain for regression bisection.
                        if std::env::var("TENSORHIVE_HITCHAIN_SYNC").is_ok() {
                            cu.sync_stream(cu.raw_stream());
                        }
                        let elms = cu.evt_ms(evt_chain_start, evt_chain_end);
                        PF_GPUW_WALL.fetch_add((elms as u64) * 1_000_000, std::sync::atomic::Ordering::Relaxed);
                        // keep the host index arrays alive until the stream
                        // copies have certainly retired (the layer ends with a
                        // download sync downstream). In the nosync experiment
                        // they are intentionally leaked instead: bounded by
                        // the measurement process length, few KB per layer.
                        self.gpuw_idx_keepalive.push((idx_h, wgt_h));
                        gpu_done = true;
                        PF_HITCHAIN_NS.fetch_add(t_hit0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        let gscr = crate::cuda::DevBuf::view(pl.gate.ptr(), pl.gate.bytes().min(1 << 30));
                        let uscr = crate::cuda::DevBuf::view(pl.up.ptr(), pl.up.bytes().min(1 << 30));
                        let ascr = crate::cuda::DevBuf::view(pl.act.ptr(), pl.act.bytes().min(1 << 30));
                        for &e in &hit_ids {
                            let uses = by_expert.remove(&e).unwrap();
                            let ent = cache.entries.get(&(l, e)).unwrap();
                            let (gp, grb, gnb, gr, gc, gdt) = ent.gate;
                            let (up, urb, unb, ur, uc, udt) = ent.up;
                            let (dp, drb, dnb, dr, dc, ddt) = ent.down;
                            let sd = match cache.scratch_down.as_ref() {
                                Some(s) => s,
                                None => bail!("expert scratch missing at layer {l}"),
                            };
                            for &(t, w) in &uses {
                                let xv = crate::cuda::DevBuf::view(
                                    (pl.norm.ptr() as usize + t * embd * 4) as *mut std::ffi::c_void,
                                    embd * 4,
                                );
                                let ffv = crate::cuda::DevBuf::view(
                                    (pl.ff.ptr() as usize + t * embd * 4) as *mut std::ffi::c_void,
                                    embd * 4,
                                );
                                let s1 = cu.gemv_dev_dp4a_raw(gp, grb, gnb, gr, gc, gdt, &xv, &gscr);
                                let s2 = s1 && cu.gemv_dev_dp4a_raw(up, urb, unb, ur, uc, udt, &xv, &uscr);
                                let s3 = s2 && cu.silu_mul_dev(&gscr, &uscr, &ascr, gr);
                                let s4 = s3 && cu.gemv_dev_dp4a_raw(dp, drb, dnb, dr, dc, ddt, &ascr, sd);
                                let s5 = s4 && cu.axpy_dev(&ffv, sd, w, embd);
                                if !s5 {
                                    bail!("batch gpu expert chain failed at layer {l}: gate{s1} up{s2} silu{s3} down{s4} axpy{s5}");
                                }
                            }
                            PF_GPU_OFFLOAD.fetch_add(uses.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        gpu_done = true;
                    }
                }
            }
        }
        let _ = gpu_done;
        // Wide-miss offload: at prefill widths the per-expert CPU cost is
        // dominated by arithmetic (width-multiplied), while a device chain
        // costs only re-read weight traffic — measured crossover favors the
        // GPU from width ~6 even after paying the upload. Uploads go on the
        // compute stream itself: stream ordering places them before their
        // chains, and the host-side CPU compute of the remaining experts
        // overlaps both. Device allocations are freed at the next pass, by
        // which point the interleaving download sync guarantees completion.
        // Ring-slab pipeline: the slab is split into NSLOTS layer-sized slots.
        // Pass i writes slot i%NSLOTS; before the copy stream overwrites it,
        // it waits (device-side, no host involvement) on the chain-end event
        // recorded on the compute stream at the end of the pass that last used
        // the slot — streaming of the next layer therefore overlaps the compute
        // of the current one, instead of the old full-drain-per-layer reset.
        let nslots: usize = std::env::var("TENSORHIVE_GPU_OFFLOAD_NSLOTS")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(2usize);
        let ring_on = nslots >= 2 && self.gpuw_slab_bytes >= 2 * (1024usize << 20);
        let cur_pass: i64 = self.gpuw_pass_idx as i64;
        if ring_on {
            if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                while self.gpuw_chain_evts.len() < nslots {
                    let ev = cu.evt_new();
                    if ev.is_null() { break; }
                    self.gpuw_chain_evts.push(ev as usize);
                }
                while self.gpuw_slot_off.len() < nslots {
                    self.gpuw_slot_off.push(0);
                    self.gpuw_slot_pass.push(-1);
                }
                // keepalive retirement: the DMA reads of a pass's prefetched
                // experts complete before that pass's chains, which complete
                // before its chain-end event; four passes of slack covers every
                // ordering the streams can produce.
                while let Some((p, _)) = self.gpuw_ka_ring.front() {
                    if cur_pass - *p >= 4 {
                        self.gpuw_ka_ring.pop_front();
                    } else {
                        break;
                    }
                }
                let slot = (cur_pass as usize) % nslots;
                let slot_bytes = self.gpuw_slab_bytes / nslots;
                if self.gpuw_slot_pass[slot] != cur_pass {
                    // the slot was not pre-filled by the previous pass's
                    // prefetch: start filling it now — ring-wait first so the
                    // copy stream cannot overwrite weights whose chains have
                    // not retired.
                    if cur_pass >= nslots as i64 && self.gpuw_chain_evts.len() == nslots {
                        let ev = self.gpuw_chain_evts[slot] as *mut std::ffi::c_void;
                        cu.stream_wait_event(cu.copy_stream_raw(), ev);
                    }
                    self.gpuw_slot_off[slot] = 0;
                    self.gpuw_slot_pass[slot] = cur_pass;
                }
                self.gpuw_slot_base = self.gpuw_slab + slot * slot_bytes;
                self.gpuw_slot_bytes = slot_bytes;
                self.gpuw_pass_idx += 1;
            }
        } else {
            self.gpuw_slot_base = self.gpuw_slab;
            self.gpuw_slot_bytes = self.gpuw_slab_bytes;
        }
        self.gpuw_slab_off = 0;
        // Opt-in pending the batched kernel: per-token chains re-read the
        // weights width times, which saturates the GPU at prefill widths —
        // measured chain-enqueue backpressure 13.8 s on a 322-token prompt.
        let gpuw_minw: usize = std::env::var("TENSORHIVE_GPU_OFFLOAD_MINW")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
        let t_wide0 = std::time::Instant::now();
        if gpuw_minw > 0 && bdev.is_some() && !by_expert.is_empty() {
            // Compute the wide set FIRST: the one-time setup below pins the
            // whole 33 GB arena (cudaHostRegister) and allocates a 1 GB
            // device slab — measured cost 1.4-1.6 s of device-wide paging
            // that the first downstream sync absorbs. At decode-sized widths
            // no expert ever qualifies, so the setup must not run at all
            // until the first genuinely wide layer appears.
            let wide_count = by_expert.values().filter(|u| u.len() >= gpuw_minw).count();
            // One-time setup: register the large-page arena so the uploads
            // run as true async DMA (~54 GB/s measured) instead of staged
            // pageable copies, and carve the device slab the experts stream
            // through. Both are cheap no-ops after the first layer.
            if wide_count > 0 && self.gpuw_slab == 0 {
                if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                    {
                        let spans = crate::tier::arena_spans();
                        let mut nreg = 0usize;
                        for (abase, atotal) in &spans {
                            let rc = cu.host_register(*abase as *mut std::ffi::c_void, *atotal);
                            if rc == 0 {
                                nreg += 1;
                            } else {
                                eprintln!("[gpuw] arena span {:x}+{:#x} register failed rc={rc}", abase, atotal);
                            }
                        }
                        if nreg > 0 {
                            eprintln!("[gpuw] {nreg}/{} arena span(s) registered for async offload DMA", spans.len());
                        }
                    }
                    let slab_mb: usize = std::env::var("TENSORHIVE_GPU_OFFLOAD_SLAB_MB")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
                    if let Some(p) = cu.alloc_raw(slab_mb << 20) {
                        self.gpuw_slab = p as usize;
                        self.gpuw_slab_bytes = slab_mb << 20;
                        eprintln!("[gpuw] offload slab {slab_mb} MB");
                    }
                }
            }
            if self.gpuw_slab != 0 {
                if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                let mut wide: Vec<usize> = by_expert
                    .iter()
                    .filter(|(_, u)| u.len() >= gpuw_minw)
                    .map(|(e, _)| *e)
                    .collect();
                wide.sort_unstable();
                let mut offloaded: Vec<usize> = Vec::new();
                'outer: for e in wide {
                    let w = loaded.iter().find(|(id, _)| *id == e).map(|(_, w)| w);
                    let Some(w) = w else { continue };
                    let mats: Vec<(u32, usize, usize, &[u8])> = match w {
                        BW::Zc(zw) => vec![
                            (zw.gate.dtype, zw.gate.cols, zw.gate.rows, zw.gate.data_slice()),
                            (zw.up.dtype, zw.up.cols, zw.up.rows, zw.up.data_slice()),
                            (zw.down.dtype, zw.down.cols, zw.down.rows, zw.down.data_slice()),
                        ],
                        BW::Copy(cw) => vec![
                            (cw.gate.dtype, cw.gate.cols, cw.gate.rows, cw.gate.data.as_slice()),
                            (cw.up.dtype, cw.up.cols, cw.up.rows, cw.up.data.as_slice()),
                            (cw.down.dtype, cw.down.cols, cw.down.rows, cw.down.data.as_slice()),
                        ],
                    };
                    let mut devs: Vec<(*mut std::ffi::c_void, usize, usize, usize, usize, u32)> = Vec::new();
                    // Prefetch consumption: the previous pass already streamed
                    // this expert into the ring slot while its own compute ran
                    // — skip the upload entirely, just order the compute stream
                    // behind the persistent per-expert copy event.
                    let mut pref_hit = false;
                    if self.gpuw_pref_pass == cur_pass {
                        if let Some((pdevs, evtidx)) = self.gpuw_prefetch.remove(&e) {
                            let ev = self.gpuw_pref_evts[evtidx] as *mut std::ffi::c_void;
                            cu.stream_wait_event(cu.raw_stream(), ev);
                            devs = pdevs.into_iter().map(|(p2, rb, nb, r, c2, dt)| (p2 as *mut std::ffi::c_void, rb, nb, r, c2, dt)).collect();
                            pref_hit = true;
                            PF_PREF_HIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if !pref_hit {
                    let mut allocfail = false;
                    for (dt, cols, rows, bytes) in &mats {
                        // Only dtypes with a validated dp4a kernel can run
                        // the device chain at all.
                        if !matches!(*dt, crate::quant::GGML_TYPE_Q2_K | crate::quant::GGML_TYPE_Q3_K | crate::quant::GGML_TYPE_Q4_K | crate::quant::GGML_TYPE_Q5_K | crate::quant::GGML_TYPE_Q6_K) {
                            allocfail = true;
                            break;
                        }
                        let need = (bytes.len() + 255) & !255;
                        let use_ring = ring_on && !self.gpuw_slot_off.is_empty();
                        let sl = (cur_pass as usize) % nslots.max(1);
                        let cur_off = if use_ring { self.gpuw_slot_off[sl] } else { self.gpuw_slab_off };
                        if self.gpuw_slot_base == 0 || cur_off + need > self.gpuw_slot_bytes {
                            allocfail = true;
                            break;
                        }
                        let ptr = (self.gpuw_slot_base + cur_off) as *mut std::ffi::c_void;
                        if use_ring {
                            self.gpuw_slot_off[sl] = cur_off + need;
                        } else {
                            self.gpuw_slab_off = cur_off + need;
                        }
                        let t_mc = std::time::Instant::now();
                        if !cu.memcpy_async_htod(ptr, bytes.as_ptr() as *const std::ffi::c_void, bytes.len(), cu.copy_stream_raw()) {
                            allocfail = true;
                            break;
                        }
                        PF_GPUW_MEMCPY_NS.fetch_add(t_mc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        PF_GPUW_BYTES.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        let rb = crate::quant::nbytes(*dt, *cols).unwrap_or(0);
                        let nb = rb / crate::quant::type_size(*dt).unwrap_or(1).max(1);
                        devs.push((ptr, rb, nb, *rows, *cols, *dt));
                    }
                    if allocfail || devs.len() != 3 {
                        break 'outer;
                    }
                    // Copy-compute handshake: the compute stream waits only for
                    // THIS expert's uploads; the copy stream is already free to
                    // DMA the next expert while the chain runs.
                    if self.gpuw_events.len() < 16 {
                        for _ in 0..16 {
                            let ev = cu.evt_new();
                            if ev.is_null() {
                                break;
                            }
                            self.gpuw_events.push(ev as usize);
                        }
                    }
                    if self.gpuw_events.len() == 16 {
                        let ev = self.gpuw_events[offloaded.len() % 16] as *mut std::ffi::c_void;
                        cu.event_record_on(ev, cu.copy_stream_raw());
                        cu.stream_wait_event(cu.raw_stream(), ev);
                    } else {
                        // no events available: fall back to stream serialization
                        // correctness first — the chain must not read weights
                        // mid-copy, and same-stream ordering provides it only
                        // if the copies were issued there too. They were not,
                        // so sync the copy stream conservatively.
                        cu.sync_stream(cu.copy_stream_raw());
                    }
                    }
                    offloaded.push(e);
                    let uses = by_expert.remove(&e).unwrap();
                    let Some(pl) = bdev else { continue };
                    let embd = pl.embd;
                    let gscr = crate::cuda::DevBuf::view(pl.gate.ptr(), pl.gate.bytes().min(1 << 30));
                    let uscr = crate::cuda::DevBuf::view(pl.up.ptr(), pl.up.bytes().min(1 << 30));
                    let ascr = crate::cuda::DevBuf::view(pl.act.ptr(), pl.act.bytes().min(1 << 30));
                    let sd = match self.gpu_experts.as_ref().and_then(|c| c.scratch_down.as_ref()) {
                        Some(s) => s,
                        None => break 'outer,
                    };
                    let (gp, grb, gnb, gr, gc, gdt) = devs[0];
                    let (up, urb, unb, ur, uc, udt) = devs[1];
                    let (dp, drb, dnb, dr, dc, ddt) = devs[2];
                    let t_ce = std::time::Instant::now();
                    // Token-grouped batchv3 chain: the uploaded weights stream
                    // exactly once for the whole width — the property whose
                    // absence made the first offload experiment drown in
                    // chain backpressure. Shares the hit path's layer-quantized
                    // norm activations, materializing them when no VRAM-resident
                    // expert ran first. Same up-front dtype gate as the hit
                    // path (A15): unsupported projections take the per-token
                    // branch instead of failing mid-chain.
                    let chain_ok = batchv3_chain_supported(gdt, udt, ddt);
                    if std::env::var("TENSORHIVE_NO_BATCHV3").is_err() && chain_ok {
                        let w = uses.len();
                        let Some(cache) = self.gpu_experts.as_mut() else { break 'outer };
                        if cache.batch_idx.is_none() {
                            cache.batch_idx = cu.alloc_buf(w.max(16) * 4);
                            cache.batch_wgt = cu.alloc_buf(w.max(16) * 4);
                        }
                        if cache.batch_downout.is_none() {
                            cache.batch_downout = cu.alloc_buf(pl.batch * embd * 4);
                        }
                        if cache.batch_q8n.is_none() {
                            cache.batch_q8n = cu.alloc_buf(pl.batch * embd);
                            cache.batch_q8nd = cu.alloc_buf(pl.batch * (embd / 32) * 4);
                        }
                        let (bi, bw2, bd, q8n, q8nd) = match (
                            cache.batch_idx.as_ref(), cache.batch_wgt.as_ref(),
                            cache.batch_downout.as_ref(), cache.batch_q8n.as_ref(), cache.batch_q8nd.as_ref(),
                        ) {
                            (Some(a), Some(b), Some(c), Some(d), Some(e2)) => (a, b, c, d, e2),
                            _ => break 'outer,
                        };
                        // ensure the layer's quantized norm exists (the hit path
                        // creates it when it runs first; quantize is idempotent)
                        let norm_all = crate::cuda::DevBuf::view(pl.norm.ptr(), pl.batch * embd * 4);
                        if !cu.quantize_q8_batch_to(&norm_all, pl.batch, embd, q8n.ptr(), q8nd.ptr()) {
                            break 'outer;
                        }
                        // hmm — re-quantizing per expert is wasteful but correct;
                        // the hit path already quantized with identical input so
                        // this only costs when hits are absent. Optimize later.
                        let mut idx_h: Vec<i32> = Vec::with_capacity(w);
                        let mut wgt_h: Vec<f32> = Vec::with_capacity(w);
                        for &(t, wt) in &uses {
                            idx_h.push(t as i32);
                            wgt_h.push(wt);
                        }
                        let idx_bytes = unsafe {
                            std::slice::from_raw_parts(idx_h.as_ptr() as *const u8, idx_h.len() * 4)
                        };
                        let wgt_bytes = unsafe {
                            std::slice::from_raw_parts(wgt_h.as_ptr() as *const u8, wgt_h.len() * 4)
                        };
                        if !(cu.upload_async_dev(bi.ptr(), idx_bytes) && cu.upload_async_dev(bw2.ptr(), wgt_bytes)) {
                            break 'outer;
                        }

                        // MMQ scratch for the wide-miss chain too: the upload
                        // path is where most prefill expert compute lands —
                        // restricting tensor cores to VRAM-resident hits would
                        // cap the win at the resident minority.
                        let mmq_on = std::env::var("TENSORHIVE_NO_MMQ").is_err() && cu.mmq_available();
                        let mmq3_on = std::env::var("TENSORHIVE_NO_MMQ").is_err() && cu.mmq3_available();
                        let idxp = bi.ptr();
                        let wgtp = bw2.ptr();
                        let gv = crate::cuda::DevBuf::view(pl.gate.ptr(), w * gr * 4);
                        let uv = crate::cuda::DevBuf::view(pl.up.ptr(), w * gr * 4);
                        let av = crate::cuda::DevBuf::view(pl.act.ptr(), w * gr * 4);
                        let dv = crate::cuda::DevBuf::view(bd.ptr(), w * embd * 4);
                        let ff_all = crate::cuda::DevBuf::view(pl.ff.ptr(), pl.batch * embd * 4);
                        let mmq_cols = gc.max(uc).max(dc);
                        let mmq_need = ((mmq_cols + 511) & !511) / 128 * (pl.batch + 32) * 144;
                        if (mmq_on || mmq3_on) && cache.batch_mmq_yq.as_ref().map(|b| b.bytes() < mmq_need).unwrap_or(true) {
                            cache.batch_mmq_yq = cu.alloc_buf(mmq_need);
                        }
                        let use_mmq = mmq_on
                            && w >= 8
                            && gdt == crate::quant::GGML_TYPE_Q2_K
                            && udt == crate::quant::GGML_TYPE_Q2_K
                            && gr % 128 == 0 && gc % 256 == 0
                            && ur % 128 == 0 && uc % 256 == 0
                            && cache.batch_mmq_yq.is_some();
                        let (s1, s2) = if use_mmq {
                            let yq = cache.batch_mmq_yq.as_ref().unwrap();
                            let okq = cu.mmq_quantize_d2s6(pl.norm.ptr(), idxp, yq.ptr(), gc, w, embd);
                            let g1 = okq && cu.mmq_q2k(gp, yq.ptr(), gv.ptr(), gr, gc, w);
                            let g2 = g1 && cu.mmq_q2k(up, yq.ptr(), uv.ptr(), ur, uc, w);
                            (g1, g2)
                        } else {
                            let q1 = cu.gemv_batch_q8_idx_raw(gp, grb, gnb, gr, gc, gdt, q8n.ptr(), q8nd.ptr(), &gv, w, idxp);
                            let q2 = q1 && cu.gemv_batch_q8_idx_raw(up, urb, unb, ur, uc, udt, q8n.ptr(), q8nd.ptr(), &uv, w, idxp);
                            (q1, q2)
                        };
                        let s3 = s2 && cu.silu_mul_batch(&gv, &uv, &av, gr, w);
                        let use_mmq3 = mmq3_on
                            && w >= 8
                            && ddt == crate::quant::GGML_TYPE_Q3_K
                            && dr % 128 == 0 && dc % 256 == 0
                            && cache.batch_mmq_yq.is_some();
                        let s4 = if use_mmq3 {
                            let yq = cache.batch_mmq_yq.as_ref().unwrap();
                            let okq = cu.mmq_quantize_d4(av.ptr(), std::ptr::null_mut(), yq.ptr(), dc, w, gr);
                            s3 && okq && cu.mmq_q3k(dp, yq.ptr(), dv.ptr(), dr, dc, w)
                        } else {
                            s3 && cu.gemv_batch_dp4a_raw(dp, drb, dnb, dr, dc, ddt, &av, &dv, w, std::ptr::null_mut())
                        };
                        let s5 = s4 && cu.scatter_axpy_dev(&ff_all, &dv, idxp, wgtp, embd, w);
                        if !s5 {
                            bail!("wide-miss batchv3 chain failed at layer {l}: gate{s1} up{s2} silu{s3} down{s4} axpy{s5}");
                        }
                        // The uploads are async on the compute stream and read
                        // the host arrays when the stream reaches them, long
                        // after this iteration ends — the Vecs must outlive the
                        // DMA. Kept engine-side; cleared at the start of the
                        // next layer, ordered behind the norm-download drain.
                        self.gpuw_idx_keepalive.push((idx_h, wgt_h));
                    } else {
                        for &(t, wt) in &uses {
                            let xv = crate::cuda::DevBuf::view(
                                (pl.norm.ptr() as usize + t * embd * 4) as *mut std::ffi::c_void,
                                embd * 4,
                            );
                            let ffv = crate::cuda::DevBuf::view(
                                (pl.ff.ptr() as usize + t * embd * 4) as *mut std::ffi::c_void,
                                embd * 4,
                            );
                            let s1 = cu.gemv_dev_dp4a_raw(gp, grb, gnb, gr, gc, gdt, &xv, &gscr);
                            let s2 = s1 && cu.gemv_dev_dp4a_raw(up, urb, unb, ur, uc, udt, &xv, &uscr);
                            let s3 = s2 && cu.silu_mul_dev(&gscr, &uscr, &ascr, gr);
                            let s4 = s3 && cu.gemv_dev_dp4a_raw(dp, drb, dnb, dr, dc, ddt, &ascr, sd);
                            let s5 = s4 && cu.axpy_dev(&ffv, sd, wt, embd);
                            if !s5 {
                                bail!("wide-miss gpu chain failed at layer {l}");
                            }
                        }
                    }
                    PF_GPUW_CHAIN_NS.fetch_add(t_ce.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    PF_GPU_OFFLOAD.fetch_add(uses.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    PF_GPUW_EXPERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if ring_on && self.gpuw_chain_evts.len() == nslots {
                    if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                        let slot = (self.gpuw_pass_idx - 1) % nslots;
                        let ev = self.gpuw_chain_evts[slot] as *mut std::ffi::c_void;
                        cu.event_record_on(ev, cu.raw_stream());
                    }
                }
                // Prefetch-ahead: stream the NEXT pass's experts into its ring
                // slot while this pass's compute occupies the GPU. The copies
                // depend on nothing but slot availability (device-side ring
                // wait), so the copy engine runs a full layer ahead and the
                // compute stream never stalls on weight streaming. At decode
                // widths nothing qualifies and the machinery stays inert.
                let prefetch_on = ring_on
                    && std::env::var("TENSORHIVE_NO_PREFETCH").is_err()
                    && xs.len() >= 64;
                if prefetch_on {
                    let next_pass = cur_pass + 1;
                    let next_l = if l + 1 < cfg.n_layer { l + 1 } else { 0 };
                    let nslot = (next_pass as usize) % nslots;
                    let slot_bytes = self.gpuw_slot_bytes;
                    let sbase = self.gpuw_slab + nslot * slot_bytes;
                    if self.gpuw_slot_pass.len() == nslots && self.gpuw_slot_pass[nslot] != next_pass {
                        if next_pass >= nslots as i64 && self.gpuw_chain_evts.len() == nslots {
                            let ev = self.gpuw_chain_evts[nslot] as *mut std::ffi::c_void;
                            cu.stream_wait_event(cu.copy_stream_raw(), ev);
                        }
                        self.gpuw_slot_off[nslot] = 0;
                        self.gpuw_slot_pass[nslot] = next_pass;
                    }
                    while self.gpuw_pref_evts.len() < 8 {
                        let ev = cu.evt_new();
                        if ev.is_null() { break; }
                        self.gpuw_pref_evts.push(ev as usize);
                    }
                    if self.gpuw_pref_evts.len() == 8 && self.gpuw_slot_pass.len() == nslots {
                        self.gpuw_prefetch.clear();
                        let mut kas: Vec<PrefKA> = Vec::new();
                        let mut produced = 0usize;
                        'pref: for e in 0..8usize {
                            if let Some(cache) = self.gpu_experts.as_ref() {
                                if cache.entries.contains_key(&(next_l, e)) {
                                    continue;
                                }
                            }
                            let bwr: Option<BW> = if let Some(rc) = self.ram_experts.as_ref() {
                                rc.entries.get(&(next_l, e)).map(|ew| BW::Copy(ew.clone()))
                            } else {
                                None
                            };
                            let bwr = match bwr {
                                Some(x) => Some(x),
                                None => {
                                    if self.moe_zc {
                                        match crate::tier::ExpertWeightsZc::load(&self.model, next_l, e) {
                                            Ok(w) => Some(BW::Zc(std::sync::Arc::new(w))),
                                            Err(_) => None,
                                        }
                                    } else {
                                        None
                                    }
                                }
                            };
                            let Some(bw) = bwr else { continue };
                            let mats: Vec<(u32, usize, usize, *const u8, usize)> = match &bw {
                                BW::Zc(zw) => vec![
                                    (zw.gate.dtype, zw.gate.cols, zw.gate.rows, zw.gate.data_slice().as_ptr(), zw.gate.data_slice().len()),
                                    (zw.up.dtype, zw.up.cols, zw.up.rows, zw.up.data_slice().as_ptr(), zw.up.data_slice().len()),
                                    (zw.down.dtype, zw.down.cols, zw.down.rows, zw.down.data_slice().as_ptr(), zw.down.data_slice().len()),
                                ],
                                BW::Copy(cw) => vec![
                                    (cw.gate.dtype, cw.gate.cols, cw.gate.rows, cw.gate.data.as_ptr(), cw.gate.data.len()),
                                    (cw.up.dtype, cw.up.cols, cw.up.rows, cw.up.data.as_ptr(), cw.up.data.len()),
                                    (cw.down.dtype, cw.down.cols, cw.down.rows, cw.down.data.as_ptr(), cw.down.data.len()),
                                ],
                            };
                            if matches!(&bw, BW::Zc(_)) {
                                WARM_ZC_PROD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                for (_, _, _, bp, blen) in &mats {
                                    warm_range(*bp, *blen);
                                }
                            } else {
                                WARM_COPY_PROD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            let mut devs: Vec<(usize, usize, usize, usize, usize, u32)> = Vec::new();
                            let mut ok = true;
                            let t_pmc = std::time::Instant::now();
                            for (dt, cols, rows, bp, blen) in &mats {
                                if !matches!(*dt, crate::quant::GGML_TYPE_Q2_K | crate::quant::GGML_TYPE_Q3_K | crate::quant::GGML_TYPE_Q4_K | crate::quant::GGML_TYPE_Q5_K | crate::quant::GGML_TYPE_Q6_K) {
                                    ok = false;
                                    break;
                                }
                                let need = (blen + 255) & !255;
                                let off = self.gpuw_slot_off[nslot];
                                if off + need > slot_bytes {
                                    ok = false;
                                    break;
                                }
                                let ptr = (sbase + off) as *mut std::ffi::c_void;
                                if !cu.memcpy_async_htod(ptr, *bp as *const std::ffi::c_void, *blen, cu.copy_stream_raw()) {
                                    ok = false;
                                    break;
                                }
                                PF_GPUW_BYTES.fetch_add(*blen as u64, std::sync::atomic::Ordering::Relaxed);
                                self.gpuw_slot_off[nslot] = off + need;
                                let rb = crate::quant::nbytes(*dt, *cols).unwrap_or(0);
                                let nb = rb / crate::quant::type_size(*dt).unwrap_or(1).max(1);
                                devs.push((ptr as usize, rb, nb, *rows, *cols, *dt));
                            }
                            if !ok || devs.len() != 3 {
                                break 'pref;
                            }
                            PF_PROD_MEMCPY_NS.fetch_add(t_pmc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                            let ev = self.gpuw_pref_evts[e] as *mut std::ffi::c_void;
                            cu.event_record_on(ev, cu.copy_stream_raw());
                            self.gpuw_prefetch.insert(e, (devs, e));
                            kas.push(match &bw {
                                BW::Zc(z) => PrefKA::Zc(z.clone()),
                                BW::Copy(cw) => PrefKA::Copy(cw.clone()),
                            });
                            produced += 1;
                            PF_PREF_PROD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if produced > 0 {
                            self.gpuw_pref_pass = next_pass;
                            self.gpuw_ka_ring.push_back((next_pass, kas));
                        }
                    }
                }
                let _ = &offloaded;
                }
            }
        }
        PF_WIDEOFF_NS.fetch_add(t_wide0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // Reused across layers: the 50 MB vec-of-vecs costs ~10 ms/layer in
        // malloc+zeroing. Rows are rewritten by the merge every layer anyway.
        let mut out = std::mem::take(&mut self.batch_out_reuse);
        if out.len() != xs.len() || out.first().map(|h| h.len()) != Some(cfg.n_embd) {
            out = xs.iter().map(|_| vec![0f32; cfg.n_embd]).collect();
        } else {
            for h in out.iter_mut() { h.iter_mut().for_each(|v| *v = 0.0); }
        }
        let t_resolve_done = std::time::Instant::now();
        PF_MOE_RESOLVE_NS.fetch_add((t_resolve_done - t_batch_start).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        PF_MOE_EXPERTS.fetch_add(loaded.len() as u64, std::sync::atomic::Ordering::Relaxed);
        // Flat batch expert compute. The previous shape looped experts
        // serially with a rayon pool inside each matvec: cold page-in of the
        // union ran one expert at a time (shallow disk queue) and cores idled
        // at the per-expert barriers. Here every (expert, row-chunk) is one
        // flat task; each weight row is read once and applied to every token
        // routed to that expert, which is the whole point of batching — the
        // weight traffic is paid once per chunk, not once per token.
        struct BExp {
            uses: Vec<(usize, f32)>,
            gate: (u32, usize, usize),
            up: (u32, usize, usize),
            down: (u32, usize, usize),
        }
        let mut flat_ok = !by_expert.is_empty();
        {
            let mut hist = [0u64; 9];
            for uses in by_expert.values() {
                hist[uses.len().min(8)] += 1;
            }
            for (w, c) in hist.iter().enumerate().skip(1) {
                if *c > 0 {
                    PF_WIDTH_HIST[w].fetch_add(*c, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let mut ordered: Vec<(usize, Vec<(usize, f32)>)> = by_expert.into_iter().collect();
        ordered.sort_by_key(|(e, _)| *e);
        // The tiled activation workspace caps at MAXT columns; wider experts
        // (routing collapse on repetitive prompts pushes widths past 256)
        // are processed in MAXT-sized chunks. The weight rows stream once per
        // chunk — a rare outlier case, while panicking is not an option.
        let mut chunked: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(ordered.len());
        for (e, uses) in ordered {
            if uses.len() > crate::tiled::MAXT {
                let mut rest = uses.as_slice();
                while !rest.is_empty() {
                    let n = rest.len().min(crate::tiled::MAXT);
                    chunked.push((e, rest[..n].to_vec()));
                    rest = &rest[n..];
                }
            } else {
                chunked.push((e, uses));
            }
        }
        let ordered = chunked;
        let mut bexps: Vec<BExp> = Vec::new();
        for (e, uses) in &ordered {
            let w = loaded
                .iter()
                .find(|(id, _)| *id == *e)
                .map(|(_, w)| w)
                .ok_or_else(|| anyhow::anyhow!("expert {e} missing after load"))?;
            let (g, u, d) = match &w {
                BW::Zc(zw) => (
                    (zw.gate.dtype, zw.gate.rows, zw.gate.cols),
                    (zw.up.dtype, zw.up.rows, zw.up.cols),
                    (zw.down.dtype, zw.down.rows, zw.down.cols),
                ),
                BW::Copy(cw) => (
                    (cw.gate.dtype, cw.gate.rows, cw.gate.cols),
                    (cw.up.dtype, cw.up.rows, cw.up.cols),
                    (cw.down.dtype, cw.down.rows, cw.down.cols),
                ),
            };
            let sup = |t: u32| t == crate::quant::GGML_TYPE_Q2_K || t == crate::quant::GGML_TYPE_Q3_K;
            if !sup(g.0) || !sup(u.0) || !sup(d.0) || g.2 % 256 != 0 || d.2 % 256 != 0 {
                flat_ok = false;
                break;
            }
            bexps.push(BExp { uses: uses.clone(), gate: g, up: u, down: d });
        }
        if flat_ok {
            use rayon::prelude::*;
            let mut bases: Vec<(usize, usize, usize)> = Vec::with_capacity(bexps.len());
            for (ei, _) in bexps.iter().enumerate() {
                let e = ordered[ei].0;
                let w = loaded
                    .iter()
                    .find(|(id, _)| *id == e)
                    .map(|(_, w)| w)
                    .unwrap();
                let (gp, up, dp) = match &w {
                    BW::Zc(zw) => (
                        zw.gate.data_slice().as_ptr() as usize,
                        zw.up.data_slice().as_ptr() as usize,
                        zw.down.data_slice().as_ptr() as usize,
                    ),
                    BW::Copy(cw) => (
                        cw.gate.data.as_slice().as_ptr() as usize,
                        cw.up.data.as_slice().as_ptr() as usize,
                        cw.down.data.as_slice().as_ptr() as usize,
                    ),
                };
                bases.push((gp, up, dp));
            }
            if std::env::var("TENSORHIVE_DDL_PROBE").is_ok() && l == 0 {
                if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                    let ts = std::time::Instant::now();
                    let _ = cu.sync_dev();
                    eprintln!("[syncprobe] l0 pre-compute drain {:.2} ms", ts.elapsed().as_secs_f64() * 1000.0);
                }
            }
            let t_setup0 = std::time::Instant::now();
            // Quantize each token's input once per layer; all experts share it.
            let q8xs: Vec<crate::quant::Q8ActK> = xs.iter().map(|x| crate::quant::quantize_act_k256(x)).collect();
            let mut pair_off: Vec<usize> = Vec::with_capacity(bexps.len());
            let mut npairs = 0usize;
            for bx in &bexps {
                pair_off.push(npairs);
                npairs += bx.uses.len();
            }
            let ffn = bexps[0].gate.1;
            let embd = cfg.n_embd;
            let mut acts_flat = vec![0f32; npairs * ffn];
            let acts_ptr = acts_flat.as_mut_ptr() as usize;
            const ROWCHUNK: usize = 64;
            let nchunk1 = (ffn + ROWCHUNK - 1) / ROWCHUNK;
            let nexp = bexps.len();
            let rowdot = |base: usize, m: (u32, usize, usize), r: usize, act: &crate::quant::Q8ActK| -> f32 {
                let rb = crate::quant::nbytes(m.0, m.2).unwrap_or(0);
                let row = unsafe { std::slice::from_raw_parts((base as *const u8).add(r * rb), rb) };
                if m.0 == crate::quant::GGML_TYPE_Q2_K {
                    crate::quant::dot_q2k_q8k(row, act)
                } else {
                    crate::quant::dot_q3k_q8k(row, act)
                }
            };
            // Per-expert activation ref sets + shared pre-unpacked tiles:
            // unpacked once per expert per layer, read-only across row-chunk
            // tasks (per-task re-unpacking dominated the first tiled draft).
            let exp_acts: Vec<Vec<&crate::quant::Q8ActK>> = bexps
                .iter()
                .map(|bx| bx.uses.iter().map(|(t, _)| &q8xs[*t]).collect())
                .collect();
            let exp_at1: Vec<Option<Box<crate::tiled::ActTiles>>> = bexps
                .iter()
                .zip(exp_acts.iter())
                .map(|(bx, acts)| {
                    if bx.gate.0 == crate::quant::GGML_TYPE_Q2_K && acts.len() >= tiled_min_width() {
                        Some(crate::tiled::ActTiles::build(acts, bx.gate.2))
                    } else {
                        None
                    }
                })
                .collect();
            PROF_SETUP_US.fetch_add(t_setup0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            let t_gu = std::time::Instant::now();
            (0..nexp * nchunk1).into_par_iter().for_each(|ci| {
                let (ei, c) = (ci / nchunk1, ci % nchunk1);
                let bx = &bexps[ei];
                let (gb, ub) = (bases[ei].0, bases[ei].1);
                let r0 = c * ROWCHUNK;
                let r1 = (r0 + ROWCHUNK).min(ffn);
                let poff = pair_off[ei];
                let acts = &exp_acts[ei];
                let use_tiled = bx.gate.0 == crate::quant::GGML_TYPE_Q2_K
                    && bx.up.0 == crate::quant::GGML_TYPE_Q2_K
                    && acts.len() >= tiled_min_width()
                    && (r1 - r0) == ROWCHUNK
                    && exp_at1[ei].is_some();
                if use_tiled {
                    PROF_TILED_TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let kg = bx.gate.2;
                    let rbg = crate::quant::nbytes(bx.gate.0, kg).unwrap_or(0);
                    let at = exp_at1[ei].as_deref().unwrap();
                    // gate GEMM -> acts_flat rows (unsilu'd), up GEMM -> tls temp
                    unsafe {
                        crate::tiled::gemm_q2k_tiled_sh(
                            gb as *const u8, rbg, r0, r1, at,
                            (acts_ptr as *mut f32).add(poff * ffn + r0), ffn,
                        );
                    }
                    let ntok = acts.len();
                    let nrr = r1 - r0;
                    let mut utmp = vec![0f32; ntok * nrr];
                    unsafe {
                        crate::tiled::gemm_q2k_tiled_sh(
                            ub as *const u8, rbg, r0, r1, at,
                            utmp.as_mut_ptr(), nrr,
                        );
                    }
                    for j in 0..ntok {
                        for r in 0..nrr {
                            let g = unsafe { *(acts_ptr as *const f32).add((poff + j) * ffn + r0 + r) };
                            let u = utmp[j * nrr + r];
                            unsafe {
                                (acts_ptr as *mut f32).add((poff + j) * ffn + r0 + r).write(silu(g) * u);
                            }
                        }
                    }
                    return;
                }
                PROF_ROWDOT_TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Multi-width row kernels: the weight row decode (extraction,
                // scale shuffles) is shared across the expert's token lanes —
                // at the widths prefill actually routes (2-3) this is 30-40%
                // of the kernel work, previously duplicated per token.
                let q2 = crate::quant::GGML_TYPE_Q2_K;
                let lane_acts: Vec<&crate::quant::Q8ActK> = bx.uses.iter().map(|(t, _)| &q8xs[*t]).collect();
                if bx.gate.0 == q2 && bx.up.0 == q2 && lane_acts.len() <= 4 {
                    let rbg = crate::quant::nbytes(q2, bx.gate.2).unwrap_or(0);
                    let gbase = gb as *const u8;
                    let ubase = ub as *const u8;
                    let nl = lane_acts.len();
                    let mut gout = [0f32; 4];
                    let mut uout = [0f32; 4];
                    for r in r0..r1 {
                        let grow = unsafe { std::slice::from_raw_parts(gbase.add(r * rbg), rbg) };
                        let urow = unsafe { std::slice::from_raw_parts(ubase.add(r * rbg), rbg) };
                        crate::quant::dot_q2k_q8k_multi(grow, &lane_acts, &mut gout[..nl]);
                        crate::quant::dot_q2k_q8k_multi(urow, &lane_acts, &mut uout[..nl]);
                        for j in 0..nl {
                            unsafe {
                                (acts_ptr as *mut f32).add((poff + j) * ffn + r).write(silu(gout[j]) * uout[j]);
                            }
                        }
                    }
                } else if bx.gate.0 == q2 && bx.up.0 == q2 {
                    // Width 5+: chunk lanes into groups of <=4 through the shared
                    // decode kernel. The row bytes stay cache-hot across chunks,
                    // so the second chunk is compute-only — far cheaper than the
                    // per-token fallback (matters for speculation verify widths).
                    let rbg = crate::quant::nbytes(q2, bx.gate.2).unwrap_or(0);
                    let gbase = gb as *const u8;
                    let ubase = ub as *const u8;
                    let nl = lane_acts.len();
                    let mut gout = [0f32; 4];
                    let mut uout = [0f32; 4];
                    for r in r0..r1 {
                        let grow = unsafe { std::slice::from_raw_parts(gbase.add(r * rbg), rbg) };
                        let urow = unsafe { std::slice::from_raw_parts(ubase.add(r * rbg), rbg) };
                        let mut c0 = 0usize;
                        while c0 < nl {
                            let cn = (nl - c0).min(4);
                            let cacts = &lane_acts[c0..c0 + cn];
                            crate::quant::dot_q2k_q8k_multi(grow, cacts, &mut gout[..cn]);
                            crate::quant::dot_q2k_q8k_multi(urow, cacts, &mut uout[..cn]);
                            for j in 0..cn {
                                unsafe {
                                    (acts_ptr as *mut f32).add((poff + c0 + j) * ffn + r).write(silu(gout[j]) * uout[j]);
                                }
                            }
                            c0 += cn;
                        }
                    }
                } else {
                    for r in r0..r1 {
                        for (j, (t, _)) in bx.uses.iter().enumerate() {
                            let g = rowdot(gb, bx.gate, r, &q8xs[*t]);
                            let u = rowdot(ub, bx.up, r, &q8xs[*t]);
                            unsafe {
                                (acts_ptr as *mut f32).add((poff + j) * ffn + r).write(silu(g) * u);
                            }
                        }
                    }
                }
            });
            PROF_GATEUP_US.fetch_add(t_gu.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            let t_qa = std::time::Instant::now();
            let q8acts: Vec<crate::quant::Q8ActK> = (0..npairs)
                .into_par_iter()
                .map(|p| crate::quant::quantize_act_k256(&acts_flat[p * ffn..(p + 1) * ffn]))
                .collect();
            let exp_at2: Vec<Option<Box<crate::tiled::ActTiles>>> = bexps
                .iter()
                .enumerate()
                .map(|(ei, bx)| {
                    if (bx.down.0 == crate::quant::GGML_TYPE_Q2_K || bx.down.0 == crate::quant::GGML_TYPE_Q3_K) && bx.uses.len() >= tiled_min_width() {
                        let refs: Vec<&crate::quant::Q8ActK> = (0..bx.uses.len())
                            .map(|j| &q8acts[pair_off[ei] + j])
                            .collect();
                        Some(crate::tiled::ActTiles::build(&refs, bx.down.2))
                    } else {
                        None
                    }
                })
                .collect();
            PROF_QACT_US.fetch_add(t_qa.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut outs_flat = vec![0f32; npairs * embd];
            let outs_ptr = outs_flat.as_mut_ptr() as usize;
            let nchunk2 = (embd + ROWCHUNK - 1) / ROWCHUNK;
            let t_dn = std::time::Instant::now();
            (0..nexp * nchunk2).into_par_iter().for_each(|ci| {
                let ei = ci / nchunk2;
                let bx = &bexps[ei];
                let db = bases[ei].2;
                let r0 = (ci % nchunk2) * ROWCHUNK;
                let r1 = (r0 + ROWCHUNK).min(embd);
                let poff = pair_off[ei];
                let use_tiled = (bx.down.0 == crate::quant::GGML_TYPE_Q2_K || bx.down.0 == crate::quant::GGML_TYPE_Q3_K)
                    && bx.uses.len() >= tiled_min_width()
                    && (r1 - r0) == ROWCHUNK
                    && exp_at2[ei].is_some();
                if use_tiled {
                    PROF_TILED2_TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let kd = bx.down.2;
                    let rbd = crate::quant::nbytes(bx.down.0, kd).unwrap_or(0);
                    let at = exp_at2[ei].as_deref().unwrap();
                    unsafe {
                        crate::tiled::gemm_tiled_sh(
                            db as *const u8, rbd, r0, r1, at,
                            (outs_ptr as *mut f32).add(poff * embd + r0), embd,
                            bx.down.0 == crate::quant::GGML_TYPE_Q3_K,
                        );
                    }
                    return;
                }
                PROF_ROWDOT2_TASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let q3 = crate::quant::GGML_TYPE_Q3_K;
                let nl = bx.uses.len();
                if bx.down.0 == q3 && nl <= 4 {
                    let rbd = crate::quant::nbytes(q3, bx.down.2).unwrap_or(0);
                    let dbase = db as *const u8;
                    let lane_acts: Vec<&crate::quant::Q8ActK> = (0..nl).map(|j| &q8acts[poff + j]).collect();
                    let mut dout = [0f32; 4];
                    for r in r0..r1 {
                        let drow = unsafe { std::slice::from_raw_parts(dbase.add(r * rbd), rbd) };
                        crate::quant::dot_q3k_q8k_multi(drow, &lane_acts, &mut dout[..nl]);
                        for j in 0..nl {
                            unsafe {
                                (outs_ptr as *mut f32).add((poff + j) * embd + r).write(dout[j]);
                            }
                        }
                    }
                } else if bx.down.0 == q3 {
                    // Width 5+: chunked shared-decode lanes, cache-hot across chunks.
                    let rbd = crate::quant::nbytes(q3, bx.down.2).unwrap_or(0);
                    let dbase = db as *const u8;
                    let lane_acts: Vec<&crate::quant::Q8ActK> = (0..nl).map(|j| &q8acts[poff + j]).collect();
                    let mut dout = [0f32; 4];
                    for r in r0..r1 {
                        let drow = unsafe { std::slice::from_raw_parts(dbase.add(r * rbd), rbd) };
                        let mut c0 = 0usize;
                        while c0 < nl {
                            let cn = (nl - c0).min(4);
                            let cacts = &lane_acts[c0..c0 + cn];
                            crate::quant::dot_q3k_q8k_multi(drow, cacts, &mut dout[..cn]);
                            for j in 0..cn {
                                unsafe {
                                    (outs_ptr as *mut f32).add((poff + c0 + j) * embd + r).write(dout[j]);
                                }
                            }
                            c0 += cn;
                        }
                    }
                } else {
                    for r in r0..r1 {
                        for (j, _) in bx.uses.iter().enumerate() {
                            let v = rowdot(db, bx.down, r, &q8acts[poff + j]);
                            unsafe {
                                (outs_ptr as *mut f32).add((poff + j) * embd + r).write(v);
                            }
                        }
                    }
                }
            });
            PROF_DOWN_US.fetch_add(t_dn.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            let t_mg0 = std::time::Instant::now();
            // Fused weighted reduce (PrismML pattern): flat parallel over
            // tokens x row-chunks, weight folded in here rather than in a
            // separate multiply pass. Serial cost was npairs*embd traffic on
            // one core - seconds per prefill pass at long prompts.
            {
                use rayon::prelude::*;
                struct MergeJob {
                    t: usize,
                    weight: f32,
                    slab_off: usize,
                }
                let mut per_tok: Vec<Vec<MergeJob>> = (0..xs.len()).map(|_| Vec::new()).collect();
                for (ei, bx) in bexps.iter().enumerate() {
                    let poff = pair_off[ei];
                    for (j, (t, weight)) in bx.uses.iter().enumerate() {
                        per_tok[*t].push(MergeJob { t: *t, weight: *weight, slab_off: (poff + j) * embd });
                    }
                }
                const MCHUNK: usize = 2048;
                let nc = (embd + MCHUNK - 1) / MCHUNK;
                // out is Vec<Vec<f32>> - each token has its OWN allocation, so
                // base pointers must be collected per token; treating the outer
                // vector as contiguous writes across unrelated heap (segfault).
                let tok_ptrs: Vec<usize> = out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                let of_ptr = outs_flat.as_ptr() as usize;
                (0..xs.len() * nc).into_par_iter().for_each(|ti| {
                    let (t, c) = (ti / nc, ti % nc);
                    let i0 = c * MCHUNK;
                    let i1 = (i0 + MCHUNK).min(embd);
                    let jobs = &per_tok[t];
                    if jobs.is_empty() { return; }
                    unsafe {
                        let obase = (tok_ptrs[t] as *mut f32);
                        if jobs.len() == 1 {
                            let jb = &jobs[0];
                            let slab = (of_ptr as *const f32).add(jb.slab_off);
                            let w = jb.weight;
                            for i in i0..i1 {
                                *obase.add(i) += w * *slab.add(i);
                            }
                        } else {
                            for i in i0..i1 {
                                let mut acc = 0f32;
                                for jb in jobs {
                                    acc += jb.weight * *(of_ptr as *const f32).add(jb.slab_off + i);
                                }
                                *obase.add(i) += acc;
                            }
                        }
                    }
                });
                PROF_MERGE_US.fetch_add(t_mg0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            for (e, uses) in &ordered {
                let w = loaded
                    .iter()
                    .find(|(id, _)| *id == *e)
                    .map(|(_, w)| w)
                    .ok_or_else(|| anyhow::anyhow!("expert {e} missing after load"))?;
                let acts: Vec<&[f32]> = uses.iter().map(|(t, _)| xs[*t].as_slice()).collect();
                let (gates, ups) = match &w {
                    BW::Zc(zw) => (zw.gate.matvec_multi(&acts)?, zw.up.matvec_multi(&acts)?),
                    BW::Copy(cw) => (cw.gate.matvec_multi(&acts)?, cw.up.matvec_multi(&acts)?),
                };
                let actives: Vec<Vec<f32>> = gates
                    .iter()
                    .zip(ups.iter())
                    .map(|(g, u)| {
                        let mut a = vec![0f32; g.len()];
                        for i in 0..g.len() {
                            a[i] = silu(g[i]) * u[i];
                        }
                        a
                    })
                    .collect();
                let act_refs: Vec<&[f32]> = actives.iter().map(|a| a.as_slice()).collect();
                let downs = match &w {
                    BW::Zc(zw) => zw.down.matvec_multi(&act_refs)?,
                    BW::Copy(cw) => cw.down.matvec_multi(&act_refs)?,
                };
                for (i, (t, weight)) in uses.iter().enumerate() {
                    let o = &mut out[*t];
                    for d in 0..cfg.n_embd {
                        o[d] += weight * downs[i][d];
                    }
                }
            }
        }
        // Shared expert: always active, sigmoid-gated.
        if let Some(gin) = self.model.small(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
            for (t, x) in xs.iter().enumerate() {
                let g = crate::simd::dot(gin, x);
                let sig = 1.0 / (1.0 + (-g).exp());
                let gate = self.model.matvec(&format!("blk.{l}.ffn_gate_shexp.weight"), x)?;
                let up = self.model.matvec(&format!("blk.{l}.ffn_up_shexp.weight"), x)?;
                let mut act = vec![0f32; gate.len()];
                for i in 0..gate.len() {
                    act[i] = silu(gate[i]) * up[i];
                }
                let shared = self.model.matvec(&format!("blk.{l}.ffn_down_shexp.weight"), &act)?;
                let o = &mut out[t];
                for i in 0..cfg.n_embd {
                    o[i] += sig * shared[i];
                }
            }
        }
        // Device-side merge: the CPU contributions (everything accumulated in
        // `out`, shared expert included) are staged into the cpuacc slab and
        // added into ff with weight 1. Stream ordering places this after every
        // resident-expert chain enqueued above, so no host sync is needed at
        // all — the residual add downstream simply consumes ff when ready.
        if let Some(pl) = bdev {
            if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                let embd = pl.embd;
                // One contiguous upload + one axpy for the whole batch. The
                // per-token loop this replaces issued batch synchronous
                // cuMemcpy calls per layer — each one a full stream drain
                // (504 syncs per width-9 prefill, ~1.8 s of host time that
                // belonged to no compute phase). Both slabs are contiguous
                // across tokens, so a single wide operation covers them.
                let n = out.len() * embd;
                let mut staged: Vec<f32> = Vec::with_capacity(n);
                for o in out.iter() {
                    staged.extend_from_slice(o);
                }
                let cav = crate::cuda::DevBuf::view(pl.cpuacc.ptr(), n * 4);
                let probe = std::env::var("TENSORHIVE_DDL_PROBE").is_ok() && l == 0;
                let t_up = std::time::Instant::now();
                // Stream-ordered async upload always: the synchronous upload
                // was a hidden second drain per layer — the host blocked right
                // after enqueueing the expert chains, so no overlap with the
                // next layer's attention/resolution ever materialized. The
                // staging vector is kept alive until the next layer's norm
                // download drain guarantees retirement (same argument as the
                // idx/wgt upload keepalive).
                let bytes = unsafe {
                    std::slice::from_raw_parts(staged.as_ptr() as *const u8, n * 4)
                };
                if !cu.upload_async_dev(cav.ptr(), bytes) {
                    bail!("cpu expert staging async upload failed at layer {l}");
                }
                self.batch_merge_keepalive.push(staged);
                if probe {
                    eprintln!("[syncprobe] l0 merge-upload host {:.2} ms", t_up.elapsed().as_secs_f64() * 1000.0);
                }
                let ffv = crate::cuda::DevBuf::view(pl.ff.ptr(), n * 4);
                let t_ax = std::time::Instant::now();
                if probe {
                    let t1 = std::time::Instant::now();
                    let ev0 = cu.evt_new();
                    let ev1 = cu.evt_new();
                    let t2 = std::time::Instant::now();
                    cu.event_record_on(ev0, cu.raw_stream());
                    let t3 = std::time::Instant::now();
                    let okx = cu.axpy_dev(&ffv, &cav, 1.0, n);
                    let t4 = std::time::Instant::now();
                    cu.event_record_on(ev1, cu.raw_stream());
                    let t5 = std::time::Instant::now();
                    let _ = cu.sync_dev();
                    let t6 = std::time::Instant::now();
                    let gpu_ms = cu.evt_ms(ev0 as *mut std::ffi::c_void, ev1 as *mut std::ffi::c_void);
                    eprintln!("[syncprobe] l0 evtnew {:.2} rec0 {:.2} axpylaunch {:.2} rec1 {:.2} sync {:.2} | gpu-exec {:.2} ok {}",
                        (t2-t1).as_secs_f64()*1000.0, (t3-t2).as_secs_f64()*1000.0, (t4-t3).as_secs_f64()*1000.0,
                        (t5-t4).as_secs_f64()*1000.0, (t6-t5).as_secs_f64()*1000.0, gpu_ms, okx);
                } else if !cu.axpy_dev(&ffv, &cav, 1.0, n) {
                    bail!("cpu expert merge axpy failed at layer {l}");
                }
            }
        }
        if std::env::var("TENSORHIVE_DDL_PROBE").is_ok() && l == 0 {
            if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                // Isolate stream state: is the main stream already busy BEFORE
                // the merge ops of this layer? query is non-blocking.
                let ts = std::time::Instant::now();
                let _ = cu.sync_dev();
                eprintln!("[syncprobe] l0 post-moe drain {:.2} ms", ts.elapsed().as_secs_f64() * 1000.0);
                // second probe: how expensive is a bare sync on an empty stream
                // in the same process state (memory pressure, idle gpu)?
                let ts2 = std::time::Instant::now();
                let _ = cu.sync_dev();
                eprintln!("[syncprobe] l0 post-moe drain2 {:.2} ms", ts2.elapsed().as_secs_f64() * 1000.0);
            }
        }
        self.batch_out_reuse = std::mem::take(&mut out);
        Ok(out)
    }

    /// Batched GEMV for one weight matrix; fails up front on unsupported dtypes.
    fn dev_gemv_batch(
        &self,
        cu: &Cuda,
        name: &str,
        x: &DevBuf,
        y: &DevBuf,
        batch: usize,
    ) -> Result<()> {
        let t = self.model.tensor(name)?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let data = self.model.gguf.tensor_bytes(t)?;
        // MoE routing is a discrete top-k: f16 rounding can flip which
        // experts are selected, so keep the exact integer path there.
        // Dequantizing the weights to f16 costs a few seconds once per
        // process, so only pay it when the batch is long enough to earn it back.
        // f16/cuBLAS wins only when the batch is large enough to be
        // compute-bound (prefill chunks); at decode-sized batches the weight
        // traffic dominates and the f16 replica is 4x the bytes of the
        // quantized original, so the integer batch GEMV is always faster
        // there regardless of whether the replica already exists.
        let dense = !self.model.cfg.is_moe()
            && batch >= self.tuning.min_batch_f16
            && !self.tuning.no_prefill_f16;
        let q8_batch = self.tuning.q8_min_batch;
        // Int8 tensor cores win only on large batches (their tile is 128x256);
        // below that cuBLAS f16 is faster. Try the selected path, then the
        // other one in case it does not fit in VRAM.
        if dense
            && batch >= q8_batch
            && !self.prefer_f16
            && !self.tuning.no_q8
            && self.replica_fit().0
        {
            let ok = cu.gemm_dev_q8_batch(name, rows, cols, t.dtype, data, x, y, batch);
            if crate::cuda::debug_enabled() {
                eprintln!("[gemm-q8] {name} {rows}x{cols} b{batch} ok={ok}");
            }
            if ok {
                return Ok(());
            }
        }
        if dense && self.replica_fit().1 {
            // cuBLAS falls off a performance cliff for N above ~128 on these
            // tall-skinny shapes, so feed it chunks that stay in the fast
            // regime. Chunks are independent rows of the same GEMM.
            let chunk = 128usize;
            let mut all = true;
            let mut c = 0usize;
            while c < batch {
                let n = (batch - c).min(chunk);
                let xv = DevBuf::view(
                    (x.ptr() as usize + c * cols * 4) as *mut std::ffi::c_void, n * cols * 4);
                let yv = DevBuf::view(
                    (y.ptr() as usize + c * rows * 4) as *mut std::ffi::c_void, n * rows * 4);
                if !cu.gemm_dev_batch(name, rows, cols, t.dtype, data, &xv, &yv, n) {
                    all = false;
                    break;
                }
                c += n;
            }
            if crate::cuda::debug_enabled() {
                eprintln!("[gemm-f16] {name} b{batch} ok={all}");
            }
            if all {
                return Ok(());
            }
        }
        // The f16 cache did not fit (or failed): the int8 replica is half the
        // size and can still serve the batch. Its 128x256 tile is wasted on
        // tiny decode batches, so only use it for prefill-sized work.
        if dense
            && batch >= 16
            && !self.tuning.no_q8
            && self.replica_fit().0
            && cu.gemm_dev_q8_batch(name, rows, cols, t.dtype, data, x, y, batch)
        {
            return Ok(());
        }
        // Dense tensor-core MMQ for the quantized attention projections:
        // in this MoE family attn_q is q2_K and attn_output q5_K, shapes
        // 6144x6144 — deep MMQ territory at prefill chunk widths, while the
        // dp4a batchv3 kernels cap at the measured ~3.3 TMAC/s wall.
        if batch >= 8
            && std::env::var("TENSORHIVE_NO_MMQ").is_err()
            && cu.gemv_mmq_batch(name, rows, cols, t.dtype, data, x, y, batch)
        {
            return Ok(());
        }
        if cu.gemv_dev_batch(name, rows, cols, t.dtype, data, x, y, batch) {
            return Ok(());
        }
        bail!("batched GEMV unsupported for {name} (dtype {})", t.dtype);
    }

    /// True when every GEMV of a dense layer has a batch kernel. Cached at
    /// construction: rebuilding tensor names per forward was pure host cost.
    fn batch_supported(&self) -> bool {
        self.batch_ok
    }

    /// All-or-nothing replica fit gates, evaluated once at first use when
    /// every startup allocation already shows in the driver free-memory
    /// counter.
    fn replica_fit(&self) -> (bool, bool) {
        *self.replica_gates.get_or_init(|| {
            replica_fit_gate(&self.model, self.ctx, self.slots, self.gate_int8_kv, self.gate_cache_mb)
        })
    }

    /// Prefill the prompt in chunks that stay in the fast cuBLAS regime.
    /// The KV cache carries across chunks, so attention is still causal over
    /// the whole prompt; only the per-launch batch size is bounded.
    pub fn prefill_batched(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        let chunk = std::env::var("TENSORHIVE_PREFILL_CHUNK")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize).max(1);
        let mut logits = Vec::new();
        let dbg = std::env::var("TENSORHIVE_PHASE").is_ok();
        for part in prompt.chunks(chunk) {
            let t0 = std::time::Instant::now();
            logits = self.forward_batch(part)?;
            if dbg {
                eprintln!("[chunk] {} tok at pos {} took {:.1} ms", part.len(), self.pos - part.len(), t0.elapsed().as_secs_f64()*1000.0);
            }
        }
        Ok(logits)
    }

    /// Prefill a whole prompt in one layer-major sweep. Q/K/V and FFN GEMVs
    /// reuse each weight row across all tokens; attention still runs one token
    /// at a time because it is causal over the KV cache. Only the last token's
    /// logits are needed to sample the next token.
    pub fn forward_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let all = self.forward_batch_inner(tokens, false)?;
        Ok(all.into_iter().last().unwrap_or_default())
    }

    /// Like `forward_batch`, but returns the logits after every token of the
    /// batch (used to verify a whole draft chain in one pass).
    pub fn forward_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward_batch_inner(tokens, true)
    }

    /// Create an empty sequence state; blocks are allocated on demand.
    pub fn alloc_seq(&self) -> SeqKv {
        SeqKv { table: Vec::new(), len: 0 }
    }

    /// Make sure `seq` has enough blocks to store positions `0..upto`.
    pub fn grow_seq(&mut self, seq: &mut SeqKv, upto: usize) -> Result<()> {
        let need = (upto + KV_BLOCK - 1) / KV_BLOCK;
        while seq.table.len() < need {
            let b = match self.free_blocks.pop() {
                Some(b) => b,
                None => {
                    // Reclaim an unreferenced cached prefix block before
                    // giving up on the pool.
                    if self.evict_prefix_block() {
                        match self.free_blocks.pop() {
                            Some(b) => b,
                            None => continue,
                        }
                    } else {
                        bail!(
                            "KV cache pool exhausted: {} blocks of {} tokens are in use",
                            self.n_blocks, KV_BLOCK
                        );
                    }
                }
            };
            self.block_refs[b as usize] = 1;
            seq.table.push(b);
        }
        Ok(())
    }

    /// Return a finished sequence's blocks to the pool (or keep them alive as
    /// cached prefixes if they are registered in the prefix cache).
    pub fn free_seq(&mut self, seq: &mut SeqKv) {
        for b in seq.table.drain(..) {
            let r = &mut self.block_refs[b as usize];
            *r = r.saturating_sub(1);
            if *r == 0 && !self.cached_phys.contains(&b) {
                self.free_blocks.push(b);
            }
        }
        seq.len = 0;
    }

    pub fn cached_prefix_blocks(&self) -> usize {
        self.prefix_map.len()
    }

    pub fn set_prefix_cache(&mut self, on: bool) {
        self.prefix_enabled = on;
    }

    /// Evict the least-recently-used cached prefix entry. Returns true when a
    /// physical block was returned to the free list.
    fn evict_prefix_block(&mut self) -> bool {
        while let Some(h) = self.prefix_lru.pop_front() {
            if let Some(e) = self.prefix_map.remove(&h) {
                self.cached_phys.remove(&e.phys);
                if self.block_refs[e.phys as usize] == 0 {
                    self.free_blocks.push(e.phys);
                    return true;
                }
            }
        }
        false
    }

    /// Try to reuse a complete cached prompt block. Verifies the stored token
    /// tuple, bumps the physical block refcount and marks it recently used.
    pub fn lookup_prefix_block(&mut self, hash: u64, tokens: &[u32]) -> Option<u32> {
        if !self.prefix_enabled || tokens.len() != KV_BLOCK {
            return None;
        }
        let phys = {
            let e = self.prefix_map.get(&hash)?;
            if e.tokens[..] != *tokens {
                return None;
            }
            e.phys
        };
        self.block_refs[phys as usize] = self.block_refs[phys as usize].saturating_add(1);
        if let Some(pos) = self.prefix_lru.iter().position(|h| *h == hash) {
            self.prefix_lru.remove(pos);
        }
        self.prefix_lru.push_back(hash);
        self.prefix_hits += 1;
        Some(phys)
    }

    /// Register a complete prompt block in the prefix cache. The block stays
    /// owned by the active sequence and is only reclaimed after every
    /// reference drops and it is evicted.
    pub fn register_prefix_block(&mut self, hash: u64, tokens: &[u32], phys: u32) {
        if !self.prefix_enabled || tokens.len() != KV_BLOCK {
            return;
        }
        if self.prefix_map.contains_key(&hash) {
            return;
        }
        // Bound cached blocks by one context worth (or the whole pool if it
        // is smaller); eviction can also happen lazily in grow_seq.
        let max_cached = self.max_blocks.max(1);
        while self.prefix_map.len() >= max_cached {
            if !self.evict_prefix_block() {
                break;
            }
        }
        let mut arr = [0u32; KV_BLOCK];
        arr.copy_from_slice(tokens);
        self.prefix_map.insert(hash, CachedPrefix { phys, tokens: arr });
        self.prefix_lru.push_back(hash);
        self.cached_phys.insert(phys);
    }

    pub fn free_kv_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn total_kv_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Prefill a prompt into a paged sequence (chunked to the prefill batch
    /// size). Returns the logits of the last prompt token.
    pub fn prefill_seq(&mut self, seq: &mut SeqKv, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty prompt");
        }
        self.grow_seq(seq, seq.len + tokens.len())?;
        let chunk = std::env::var("TENSORHIVE_PREFILL_CHUNK")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize).max(1);
        let mut logits = Vec::new();
        for part in tokens.chunks(chunk) {
            let pos0 = seq.len;
            let rows: Vec<BatchRow> = part
                .iter()
                .enumerate()
                .map(|(t, &token)| BatchRow { token, pos: pos0 + t, table: &seq.table })
                .collect();
            let last = rows.len() - 1;
            let mut out = self.forward_mixed(&rows, &[last])?;
            seq.len += part.len();
            logits = out.pop().unwrap_or_default();
        }
        Ok(logits)
    }

    /// One batched forward over arbitrary rows. Each row is a token at its own
    /// logical position with its own block table, so this serves both paged
    /// prefill of one sequence (consecutive positions sharing a table) and a
    /// continuous-batching decode step (one row per active sequence).
    /// Returns logits for the requested rows, in `logit_rows` order.
    pub fn forward_mixed(&mut self, rows: &[BatchRow], logit_rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let batch = rows.len();
        if batch == 0 {
            bail!("empty batch");
        }
        for (i, r) in rows.iter().enumerate() {
            if r.pos >= self.ctx {
                bail!("context exhausted at row {i} (pos {} >= {})", r.pos, self.ctx);
            }
            if r.table.len() <= (r.pos >> KV_SHIFT) {
                bail!("KV block table too short at row {i} (pos {})", r.pos);
            }
        }
        for &i in logit_rows {
            if i >= batch {
                bail!("logit row {i} out of range");
            }
        }
        let gpu_ok = self.fwd.is_some()
            && matches!(self.model.gpu.as_ref(), Some(Gpu::Cuda(c)) if c.ptx_ready)
            && self.batch_supported();
        if !gpu_ok {
            // CPU path, and the fallback for weight types without batch
            // kernels: rows are independent, so process them in order.
            let mut want = vec![false; batch];
            for &i in logit_rows {
                want[i] = true;
            }
            // Rows are independent. Only requested rows pay for the final
            // RMSNorm + vocabulary projection: a prompt chunk on the CPU
            // needs logits solely for its last token.
            let mut hidden: Vec<Option<Vec<f32>>> = vec![None; batch];
            for (i, r) in rows.iter().enumerate() {
                let h = self.forward_cpu_hidden(r.token, r.pos, r.table)?;
                if want[i] {
                    hidden[i] = Some(h);
                }
            }
            let mut out: Vec<Option<Vec<f32>>> = vec![None; batch];
            for i in 0..batch {
                if let Some(h) = hidden[i].take() {
                    out[i] = Some(self.cpu_logits(&h)?);
                }
            }
            return Ok(logit_rows.iter().map(|&i| out[i].take().unwrap_or_default()).collect());
        }
        let cfg = self.model.cfg.clone();
        let model = self.model.clone();
        let cu = match model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => bail!("batched prefill requires CUDA"),
        };
        let hd = cfg.head_dim();
        let es = cfg.n_embd;
        let nhd = cfg.n_head * hd;
        let nkd = cfg.n_head_kv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let int8_kv = self.int8_kv;
        let ctx = self.ctx;
        let max_blocks = self.max_blocks;
        let moe_ffn = cfg.is_moe() && model.has(&format!("blk.0.ffn_gate_exps.weight"));
        let f = match self.fwd.take() {
            Some(f) => f,
            None => bail!("device state missing"),
        };
        let cap = batch.max(self.slots);
        // A large prefill capacity (hundreds of rows, hundreds of MiB of
        // scores/probs) must not stay resident for a small decode batch.
        // Shrink it once a mixed forward is clearly decode-sized; prefill
        // chunks of the same request keep the larger arena.
        let keep = !self.tuning.keep_batch_workspace
            && should_trim_workspace(
                self.fwd_batch.as_ref().map(|b| b.cap),
                batch,
                self.slots,
                cap,
            );
        let mut b = match self.fwd_batch.take() {
            Some(b) if b.cap >= batch && !keep => b,
            old => {
                drop(old);
                match FwdBatch::new(cu, &model, cap, ctx) {
                    Some(b) => b,
                    None => {
                        self.fwd = Some(f);
                        bail!("batch buffers allocation failed");
                    }
                }
            }
        };
        let result = (|| -> Result<Vec<Vec<f32>>> {
            // Embeddings -> x[batch, n_embd].
            for (t, r) in rows.iter().enumerate() {
                let emb = prepare_embedding(&cfg, model.embedding(r.token)?);
                if !cu.upload(&FwdBatch::at(&b.x, t, es), &emb) {
                    bail!("GPU upload of the token embedding failed");
                }
            }
            let pos_bytes: Vec<u8> = rows.iter().flat_map(|r| (r.pos as i32).to_le_bytes()).collect();
            if !cu.upload_bytes(&f.pos_multi, &pos_bytes) {
                bail!("positions upload failed");
            }
            // Contiguous runs of rows sharing a table with consecutive
            // positions are prefill chunks of one sequence; a step where
            // every group is a single row is a pure decode batch.
            let mut groups: Vec<(usize, usize)> = Vec::new();
            let mut gi = 0usize;
            while gi < batch {
                let mut gj = gi + 1;
                while gj < batch
                    && rows[gj].pos == rows[gj - 1].pos + 1
                    && rows[gj].table == rows[gi].table
                {
                    gj += 1;
                }
                groups.push((gi, gj - gi));
                gi = gj;
            }
            let dec_only = groups.iter().all(|&(_, gl)| gl == 1)
                && logit_rows.len() == batch
                && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
            let graph_mode = self.cuda_graph
                && !self.tuning.no_cuda_graph
                && !moe_ffn
                && dec_only
                && batch <= self.slots
                && batch <= f.cap_l
                && std::env::var("TENSORHIVE_NO_MIXED_GRAPH").is_err()
                && cu.graphs_available();
            // Block tables: a single shared table (one sequence) needs one
            // row with stride 0; a mixed batch uploads one padded row per
            // token. Both live in the same device buffer. Graph-captured
            // decode steps need a shape that never changes, so they always
            // use the fully padded layout.
            let same_table = rows.iter().all(|r| r.table == rows[0].table) && !graph_mode;
            let table_stride: usize;
            if same_table {
                table_stride = 0;
                let mut flat = vec![0i32; max_blocks];
                for (k, &blk) in rows[0].table.iter().enumerate().take(max_blocks) {
                    flat[k] = blk as i32;
                }
                let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                if !cu.upload_bytes(&f.tbl_multi, &bytes) {
                    bail!("block table upload failed");
                }
            } else {
                let stride = if graph_mode {
                    max_blocks
                } else {
                    rows.iter().map(|r| r.table.len()).max().unwrap_or(1).max(1)
                };
                table_stride = stride;
                let mut flat = vec![0i32; batch * stride];
                for (row, r) in rows.iter().enumerate() {
                    for (k, &blk) in r.table.iter().enumerate().take(stride) {
                        flat[row * stride + k] = blk as i32;
                    }
                }
                let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
                if !cu.upload_bytes(&f.tbl_multi, &bytes) {
                    bail!("block table upload failed");
                }
            }
            // Decode-only steps with a captured graph skip every per-layer
            // launch: positions and block tables were uploaded above into
            // the same device buffers the graph reads, so one replay runs
            // the whole transformer plus the LM head.
            if graph_mode {
                let gen = cu.weight_generation();
                let valid = b.mixed_graphs.get(&batch).copied();
                match valid {
                    Some((ggen, exec)) if ggen == gen => {
                        if cu.launch_graph(exec) {
                            if !cu.sync_dev() {
                                bail!("GPU sync failed");
                            }
                            if self.tuning.phase {
                                phase_readout(cu, &mut b, cfg.n_layer);
                            }
                            let vocab = cfg.vocab;
                            let yl = FwdBatch::at_rows(&f.logit_y, 0, batch, vocab);
                            let mut flat = vec![0f32; batch * vocab];
                            if !cu.download(&yl, &mut flat) {
                                bail!("GPU logits download failed");
                            }
                            let out: Vec<Vec<f32>> = (0..batch)
                                .map(|k| flat[k * vocab..(k + 1) * vocab].to_vec())
                                .collect();
                            return Ok(out);
                        }
                        b.mixed_graphs.remove(&batch);
                        b.mixed_graph_failed = true;
                    }
                    Some((_, _)) => {
                        // Weights moved since the capture: the baked pointers
                        // are stale, rebuild on the next step.
                        b.mixed_graphs.remove(&batch);
                    }
                    None => {}
                }
            }
            // Device view of the block table belonging to `row`.
            let table_of = |row: usize| -> DevBuf {
                if table_stride == 0 {
                    DevBuf::view(f.tbl_multi.ptr(), max_blocks * 4)
                } else {
                    DevBuf::view(
                        (f.tbl_multi.ptr() as usize + row * table_stride * 4) as *mut std::ffi::c_void,
                        table_stride * 4,
                    )
                }
            };
            let phase = self.tuning.phase;
            if phase {
                if b.phase_evts.is_empty() {
                    for _ in 0..512 { b.phase_evts.push(cu.evt_new() as usize); }
                }
                b.phase_log.clear();
                cu.evt_mark(b.phase_evts[0] as *mut std::ffi::c_void);
                b.phase_log.push((0, "stepstart"));
            }
            // Decode-only graph capture: the first eligible step of a batch
            // size runs eagerly (warming the weight cache); once the weight
            // generation is stable across two steps the whole transformer is
            // captured. Any capture failure re-runs the step eagerly, so a
            // broken graph never corrupts output.
            let wgen0 = cu.weight_generation();
            let want_capture = graph_mode
                && !b.mixed_graph_failed
                && !b.mixed_graphs.contains_key(&batch)
                && {
                    let cnt = b.mixed_warm.entry((batch, wgen0)).or_insert(0);
                    *cnt += 1;
                    *cnt >= 2
                };
            let mut capture_retry = false;
            let mut first = true;
            loop {
            let mut capturing = false;
            let mut guard = None;
            if want_capture && first {
                guard = Some(cu.capture_lock());
                if cu.begin_capture() {
                    capturing = true;
                } else {
                    b.mixed_graph_failed = true;
                }
            }
            first = false;
            let captrace = capturing && std::env::var("TENSORHIVE_CAPTRACE").is_ok();
            let mut capbad = false;
            let t_layerloop = std::time::Instant::now();
            let mut layer_ms: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(cfg.n_layer as usize);
            let mut t_layer = std::time::Instant::now();
            for l in 0..cfg.n_layer {
                // Research knob: skip the whole layer (docs/CORE-SLICING-CONCEPT).
                if crate::slice::skip_layers().contains(&l) {
                    continue;
                }
                { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", format!("layer {l} entry"), st); capbad = true; } } }
                let t_attn_seg = std::time::Instant::now();
                // DFlash tap: the layer input residual stream feeds the draft
                // model's feature encoder. Rows are batch-order; the caller
                // maps them back to positions after download.
                if l < self.dflash_tap_slot.len() {
                    let slot = self.dflash_tap_slot[l];
                    if slot >= 0 && batch <= self.dflash_caprows {
                        if let Some(tb) = self.dflash_tapbuf.as_ref() {
                            let mut a_s = b.x.ptr();
                            let mut a_d = tb.ptr();
                            let mut a_e = es as i32;
                            let mut a_hc = 0i32;
                            let mut a_np = batch as i32;
                            let mut a_ts = slot as i32;
                            let mut a_nt = 5i32;
                            let mut args = [
                                crate::cuda::Cuda::arg_ptr(&mut a_s),
                                crate::cuda::Cuda::arg_ptr(&mut a_d),
                                crate::cuda::Cuda::arg_i32(&mut a_e),
                                crate::cuda::Cuda::arg_i32(&mut a_hc),
                                crate::cuda::Cuda::arg_i32(&mut a_np),
                                crate::cuda::Cuda::arg_i32(&mut a_ts),
                                crate::cuda::Cuda::arg_i32(&mut a_nt),
                            ];
                            let total = batch * es;
                            if !cu.launch("tapcopy", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                                bail!("dflash tapcopy failed at layer {l}");
                            }
                        }
                    }
                }
                if !cu.rmsnorm_batch(&b.x, &f.attn_norm[l], &b.norm, es, batch, cfg.eps) {
                    bail!("rmsnorm_batch failed at layer {l}");
                }
                if phase && l == 0 {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "l0pre"));
                }
                self.dev_gemv_batch(cu, &format!("blk.{l}.attn_q.weight"), &b.norm, &b.q, batch)?;
                if std::env::var("TENSORHIVE_DDL_PROBE").is_ok() && l == 1 {
                    let ts = std::time::Instant::now();
                    let _ = cu.sync_dev();
                    eprintln!("[syncprobe] l1 post-q drain {:.2} ms", ts.elapsed().as_secs_f64() * 1000.0);
                }
                if phase && l == 0 {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "l0q"));
                }
                self.dev_gemv_batch(cu, &format!("blk.{l}.attn_k.weight"), &b.norm, &b.k, batch)?;
                if phase && l == 0 {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "l0k"));
                }
                self.dev_gemv_batch(cu, &format!("blk.{l}.attn_v.weight"), &b.norm, &b.v, batch)?;
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "qkv"));
                }
                if let Some(bias) = &f.q_bias[l] { cu.add_bias_batch(&b.q, bias, nhd, batch); }
                if let Some(bias) = &f.k_bias[l] { cu.add_bias_batch(&b.k, bias, nkd, batch); }
                if let Some(bias) = &f.v_bias[l] { cu.add_bias_batch(&b.v, bias, nkd, batch); }
                if let Some(qn) = &f.q_norm[l] {
                    if !cu.rmsnorm_heads_batch(&b.q, qn, cfg.n_head, hd, batch, cfg.eps) {
                        bail!("q rmsnorm batch failed at layer {l}");
                    }
                }
                if let Some(kn) = &f.k_norm[l] {
                    if !cu.rmsnorm_heads_batch(&b.k, kn, cfg.n_head_kv, hd, batch, cfg.eps) {
                        bail!("k rmsnorm batch failed at layer {l}");
                    }
                }
                                { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", format!("layer {l} rope"), st); capbad = true; } } }
                if cfg.has_rope(l)
                    && !cu.rope_batch_pos(&b.q, &b.k, &f.pos_multi, cfg.n_head, cfg.n_head_kv,
                                          hd, cfg.rope_theta_layer(l), batch, cfg.rope_neox, rope_scaling_args_layer(&cfg, l)) {
                    bail!("rope_batch_pos failed at layer {l}");
                }
                if l == 0 && std::env::var("TENSORHIVE_BS_TRACE").is_ok() {
                    let _ = cu.sync_dev();
                    let (qlen, klen) = (cfg.n_head * hd, cfg.n_head_kv * hd);
                    for row in 0..batch.min(2) {
                        for (nm, buf, len) in [("q", &b.q, qlen), ("k", &b.k, klen), ("v", &b.v, klen)] {
                            let view = crate::cuda::DevBuf::view(
                                unsafe { buf.ptr().byte_add(row * len * 4) }, len * 4);
                            let mut v = vec![0f32; len];
                            if cu.download(&view, &mut v) {
                                let h: u64 = v.iter().map(|x| x.to_bits() as u64).fold(0u64, |a, b| a.wrapping_mul(0x100000001b3).wrapping_add(b));
                                eprintln!("[bs] BAT row{row} {nm} f4={:?} fnv={h:#x}", &v[..4]);
                            }
                        }
                    }
                }
                if int8_kv {
                    if !cu.kv_store_paged_int8_batch(
                        &b.k, &b.v, &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0,
                        &f.kv_scale[l].1, &f.pos_multi, &f.tbl_multi, table_stride,
                        cfg.n_head_kv, hd, batch, KV_SHIFT,
                    ) {
                        bail!("kv_store_paged_int8 failed at layer {l}");
                    }
                } else if !cu.kv_store_paged_batch(
                    &b.k, &b.v, &f.kv[l].0, &f.kv[l].1, &f.pos_multi, &f.tbl_multi,
                    table_stride, cfg.n_head_kv, hd, batch, KV_SHIFT,
                ) {
                    bail!("kv_store_paged failed at layer {l}");
                }
                                { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", format!("layer {l} pre-attn"), st); capbad = true; } } }
                let force = self.tuning.attn_force.as_str();
                let all_single = groups.iter().all(|&(_, gl)| gl == 1);
                if all_single {
                    // Decode batch: every row has its own position and
                    // table. scores/probs only have scores_cap rows, so the
                    // batch is sliced into cap-sized chunks — the paged
                    // kernels index scores by row, and rows beyond the cap
                    // would overwrite the neighboring planes (A03).
                    let scap_rows = b.scores_cap.max(1);
                    let mut c0 = 0usize;
                    let mut ok = true;
                    while c0 < batch && ok {
                        let n = (batch - c0).min(scap_rows);
                        let qv = FwdBatch::at_rows(&b.q, c0, n, nhd);
                        let ov = FwdBatch::at_rows(&b.attn, c0, n, nhd);
                        let posv = DevBuf::view(
                            (f.pos_multi.ptr() as usize + c0 * 4) as *mut std::ffi::c_void,
                            n * 4,
                        );
                        let tdv = table_of(c0);
                        ok = if int8_kv {
                        cu.attn_paged_int8_batch(
                            &qv, &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0, &f.kv_scale[l].1,
                            &ov, &b.scores, &posv, &tdv, table_stride,
                            cfg.n_head, cfg.n_head_kv, hd, scale, n, ctx, KV_SHIFT, if cfg.is_swa(l) { cfg.sliding_window } else { 0 },
                        )
                    } else {
                        {
                            let win = if cfg.is_swa(l) { cfg.sliding_window } else { 0 };
                            cu.attn_paged_sk(
                                &qv, &f.kv[l].0, &f.kv[l].1, &f.attnpart, &ov,
                                &posv, &tdv, table_stride, cfg.n_head,
                                cfg.n_head_kv, hd, scale, n, KV_SHIFT, win, ctx,
                            ) || cu.attn_paged_batch(
                                &qv, &f.kv[l].0, &f.kv[l].1, &ov, &b.scores,
                                &posv, &tdv, table_stride, cfg.n_head,
                                cfg.n_head_kv, hd, scale, n, ctx, KV_SHIFT, win,
                            )
                        }
                    };
                        c0 += n;
                    }
                    if !ok {
                        bail!("paged attention failed at layer {l}");
                    }
                }
                for &(gs, gl) in &groups {
                    if all_single {
                        break;
                    }
                    let tdv = table_of(gs);
                    if gl == 1 {
                        let qv = FwdBatch::at_rows(&b.q, gs, 1, nhd);
                        let ov = FwdBatch::at_rows(&b.attn, gs, 1, nhd);
                        // Scratch row zero, not row gs: scores only has
                        // scores_cap rows and groups execute in stream order,
                        // so sharing row zero is safe (A03).
                        let sv = FwdBatch::at_rows(&b.scores, 0, 1, cfg.n_head * ctx);
                        let posv = DevBuf::view(
                            (f.pos_multi.ptr() as usize + gs * 4) as *mut std::ffi::c_void, 4);
                        let ok = if int8_kv {
                            cu.attn_paged_int8_batch(
                                &qv, &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0, &f.kv_scale[l].1,
                                &ov, &sv, &posv, &tdv, 0,
                                cfg.n_head, cfg.n_head_kv, hd, scale, 1, ctx, KV_SHIFT, if cfg.is_swa(l) { cfg.sliding_window } else { 0 },
                            )
                        } else {
                            {
                                let win = if cfg.is_swa(l) { cfg.sliding_window } else { 0 };
                                cu.attn_paged_sk(
                                    &qv, &f.kv[l].0, &f.kv[l].1, &f.attnpart, &ov,
                                    &posv, &tdv, 0, cfg.n_head,
                                    cfg.n_head_kv, hd, scale, 1, KV_SHIFT, win, ctx,
                                ) || cu.attn_paged_batch(
                                    &qv, &f.kv[l].0, &f.kv[l].1, &ov, &sv, &posv, &tdv, 0,
                                    cfg.n_head, cfg.n_head_kv, hd, scale, 1, ctx, KV_SHIFT, win,
                                )
                            }
                        };
                        if !ok {
                            bail!("paged attention failed at layer {l}");
                        }
                    } else {
                        let pos0 = rows[gs].pos;
                        let total = pos0 + gl;
                        // Prefill-sized groups run through the tensor-core
                        // attention paths; the int8 cache is dequantized into
                        // the same fp32 scratch layout during the gather, so
                        // everything downstream is shared with the fp32 path.
                        // B07: sliding-window layers gather only the visible
                        // range [base, total) instead of everything — the copy
                        // was quadratic in depth for a constant-size window.
                        // Scratch row p holds absolute position p + base, and
                        // every attention consumer rebases its indexing.
                        let win = if cfg.is_swa(l) { cfg.sliding_window } else { 0 };
                        let base = if win > 0 && pos0 + 1 > win { pos0 + 1 - win } else { 0 };
                        let glen = total - base;
                        let gathered = if int8_kv {
                            cu.kv_gather_int8(
                                &f.kv8[l].0, &f.kv8[l].1, &f.kv_scale[l].0, &f.kv_scale[l].1,
                                &f.kscr, &f.vscr, &tdv, glen, cfg.n_head_kv, hd, KV_SHIFT, base,
                            )
                        } else {
                            cu.kv_gather_paged(
                                &f.kv[l].0, &f.kv[l].1, &f.kscr, &f.vscr, &tdv, glen,
                                cfg.n_head_kv, hd, KV_SHIFT, base,
                            )
                        };
                        if !gathered {
                            bail!("kv gather failed at layer {l}");
                        }
                        // Wide groups are sub-batched through the tensor-core
                        // cublas path in scores_cap-sized slices: every slice
                        // reuses the group-local scratch in stream order, so
                        // scores/probs memory stays bounded while attention
                        // keeps tensor-core throughput at prefill widths.
                        let scap = b.scores_cap.max(1);
                        let nsub = (gl + scap - 1) / scap;
                        for sub in 0..nsub {
                            let off = sub * scap;
                            let wl = gl.min(scap).min(gl - off);
                            let qv = FwdBatch::at_rows(&b.q, gs + off, wl, nhd);
                            let ov = FwdBatch::at_rows(&b.attn, gs + off, wl, nhd);
                            let pos0s = pos0 + off;
                            let fits_scratch = wl <= b.scores_cap;
                            let sv = FwdBatch::at_rows(&b.scores, 0, wl, cfg.n_head * ctx);
                            let pv = DevBuf::view(
                                b.probs.ptr(),
                                wl * cfg.n_head * (ctx + 8) * 2,
                            );
                            let est_work = wl * (pos0s + wl / 2);
                            let want_cublas = match force {
                                "cublas" => true,
                                "flash" | "batch" => false,
                                _ => est_work >= 55_000,
                            };
                            let cublas = want_cublas
                                && cu.attn_cublas(
                                    &qv, &f.kscr, &f.vscr, &ov, &sv, &pv,
                                    pos0s, cfg.n_head, cfg.n_head_kv, hd, scale, wl, win, base,
                                );
                            if !cublas {
                                let flash = (force == "flash"
                                    || (force != "batch" && gl >= self.tuning.flash_min_batch))
                                    && cu.attn_flash(
                                        &qv, &f.kscr, &f.vscr, &ov,
                                        pos0s, cfg.n_head, cfg.n_head_kv, hd, scale, wl, win, base,
                                    );
                                if !flash {
                                    if !fits_scratch {
                                        bail!("attention group width {wl} exceeds scores scratch and flash unavailable at layer {l}");
                                    }
                                    if !cu.attn_batch(
                                        &qv, &f.kscr, &f.vscr, &ov, &sv,
                                        pos0s, cfg.n_head, cfg.n_head_kv, hd, scale, wl, ctx, win, base,
                                    ) {
                                        bail!("batched attention failed at layer {l}");
                                    }
                                }
                            }
                        }
                    }
                }
                if l == 0 && std::env::var("TENSORHIVE_BS_TRACE").is_ok() {
                    let _ = cu.sync_dev();
                    let len = cfg.n_head * hd;
                    for row in 0..batch.min(2) {
                        let view = crate::cuda::DevBuf::view(
                            unsafe { b.attn.ptr().byte_add(row * len * 4) }, len * 4);
                        let mut v = vec![0f32; len];
                        if cu.download(&view, &mut v) {
                            let h: u64 = v.iter().map(|x| x.to_bits() as u64).fold(0u64, |a, b| a.wrapping_mul(0x100000001b3).wrapping_add(b));
                            eprintln!("[bs] BAT row{row} attn-out f4={:?} fnv={h:#x}", &v[..4]);
                        }
                    }
                }
                if phase && l == 0 {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "l0attn"));
                }
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "attn"));
                }
                if cfg.attn_output_gate {
                    // q is dead once attention has completed; reuse it for the gate projection.
                    self.dev_gemv_batch(cu, &format!("blk.{l}.attn_gate.weight"), &b.norm, &b.q, batch)?;
                    if !cu.sigmoid_mul_batch(&b.q, &b.attn, &b.attn, nhd, batch) {
                        bail!("attention gate batch kernel failed at layer {l}");
                    }
                }
                self.dev_gemv_batch(cu, &format!("blk.{l}.attn_output.weight"), &b.attn, &b.o, batch)?;
                if let Some(pn) = &f.post_attn_norm[l] {
                    // gemma/Muse sandwich: the sublayer output is normed before the residual.
                    if !cu.rmsnorm_batch(&b.o, pn, &b.o, es, batch, cfg.post_norm_eps) {
                        bail!("post-attn norm failed at layer {l}");
                    }
                }
                if !cu.add_batch(&b.x, &b.o, es, batch) { bail!("add_batch failed at layer {l}"); }
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "oproj"));
                }
                let attn_ms = t_layer.elapsed().as_secs_f64() * 1000.0;
                                { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", format!("layer {l} post-attn"), st); capbad = true; } } }
                if !cu.rmsnorm_batch(&b.x, &f.ffn_norm[l], &b.norm, es, batch, cfg.eps) {
                    bail!("rmsnorm_batch failed at layer {l}");
                }
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "ffnnorm"));
                }
                if moe_ffn {
                    PF_ATTN_NS.fetch_add(t_attn_seg.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    if std::env::var("TENSORHIVE_DDL_PROBE").is_ok() && l < 3 {
                        // Bisect the first-layer drain: how much of the stream
                        // backlog is attention alone, before the MoE chains of
                        // the previous layer even enter the picture.
                        let ts = std::time::Instant::now();
                        let _ = cu.sync_dev();
                        eprintln!("[syncprobe] l{l} post-attn drain {:.2} ms", ts.elapsed().as_secs_f64() * 1000.0);
                    }
                    let t_prep = std::time::Instant::now();
                    // Reused across layers: the 2048-row vec-of-vecs plus the
                    // 50 MB flat staging cost ~25 ms/layer in malloc+zeroing.
                    let mut hs = std::mem::take(&mut self.batch_hs_reuse);
                    if hs.len() != batch || hs.first().map(|h| h.len()) != Some(es) {
                        hs = vec![vec![0f32; es]; batch];
                    }
                    let mut flat = std::mem::take(&mut self.batch_flat_reuse);
                    if flat.len() != batch * es {
                        flat = vec![0f32; batch * es];
                    }
                    let skip_ddl = std::env::var("TENSORHIVE_SKIP_NORMDL").is_ok();
                    let t_ndl = std::time::Instant::now();
                    if !skip_ddl && !cu.download(&b.norm, &mut flat) { bail!("activation download failed"); }
                    PF_NORMDL_NS.fetch_add(t_ndl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    if std::env::var("TENSORHIVE_DDL_PROBE").is_ok() {
                        // Second consecutive download: the stream is now empty,
                        // so this isolates fixed sync cost from work-waiting.
                        let t2 = std::time::Instant::now();
                        let _ = cu.download(&b.norm, &mut flat);
                        eprintln!("[ddl] first {:.2} ms second {:.2} ms",
                            t_ndl.elapsed().as_secs_f64() * 1000.0, t2.elapsed().as_secs_f64() * 1000.0);
                    }
                    let t_split = std::time::Instant::now();
                    for (t, h) in hs.iter_mut().enumerate() {
                        h.copy_from_slice(&flat[t * es..(t + 1) * es]);
                    }
                    PF_HSSPLIT_NS.fetch_add(t_split.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    PF_HOSTPREP_NS.fetch_add(t_prep.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    let t_mb = std::time::Instant::now();
                    let planes = BatchDevPlanes {
                        norm: crate::cuda::DevBuf::view(b.norm.ptr(), batch * es * 4),
                        ff: crate::cuda::DevBuf::view(b.ff.ptr(), batch * es * 4),
                        cpuacc: crate::cuda::DevBuf::view(b.cpuacc.ptr(), batch * es * 4),
                        gate: crate::cuda::DevBuf::view(b.gate.ptr(), b.gate.bytes()),
                        up: crate::cuda::DevBuf::view(b.up.ptr(), b.up.bytes()),
                        act: crate::cuda::DevBuf::view(b.act.ptr(), b.act.bytes()),
                        embd: es,
                        batch,
                    };
                    let _ffs = self.moe_ffn_batch(l, &hs, Some(&planes))?;
                    self.batch_hs_reuse = hs;
                    self.batch_flat_reuse = flat;
                    PF_MOE_TOTAL_NS.fetch_add(t_mb.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    // ff is final on device: resident experts accumulated there
                    // directly, cpu contributions were merged inside the batch
                    // call — no host round-trip for the results at all.
                } else {
                    self.dev_gemv_batch(cu, &format!("blk.{l}.ffn_gate.weight"), &b.norm, &b.gate, batch)?;
                    self.dev_gemv_batch(cu, &format!("blk.{l}.ffn_up.weight"), &b.norm, &b.up, batch)?;
                    if phase {
                        let idx = b.phase_log.len();
                        cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                        b.phase_log.push((idx, "gateup"));
                    }
                    let act_ok = if cfg.activation == "gelu" {
                        cu.gelu_mul_batch(&b.gate, &b.up, &b.act, cfg.n_ff, batch)
                    } else {
                        cu.silu_mul_batch(&b.gate, &b.up, &b.act, cfg.n_ff, batch)
                    };
                    if !act_ok {
                        bail!("activation_mul_batch failed at layer {l}");
                    }
                    if phase && l == 0 {
                        let idx = b.phase_log.len();
                        cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                        b.phase_log.push((idx, "l0predown"));
                    }
                    self.dev_gemv_batch(cu, &format!("blk.{l}.ffn_down.weight"), &b.act, &b.ff, batch)?;
                    if phase && l == 0 {
                        let idx = b.phase_log.len();
                        cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                        b.phase_log.push((idx, "l0down"));
                    }
                }
                if let Some(pn) = &f.post_ffw_norm[l] {
                    if !cu.rmsnorm_batch(&b.ff, pn, &b.ff, es, batch, cfg.post_norm_eps) {
                        bail!("post-ffw norm failed at layer {l}");
                    }
                }
                if !cu.add_batch(&b.x, &b.ff, es, batch) { bail!("add_batch failed at layer {l}"); }
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "down"));
                }
                let lms = t_layer.elapsed().as_secs_f64() * 1000.0;
                layer_ms.push((l, attn_ms, lms - attn_ms, lms));
                t_layer = std::time::Instant::now();
            }
            if self.tuning.time_fwd {
                let an = crate::cuda::ATTN_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let en = crate::cuda::ELEM_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let cn = crate::cuda::CONV_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let cc = crate::cuda::CONV_CALLS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let gn = crate::cuda::GEMM_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let gc = crate::cuda::GEMM_CALLS.swap(0, std::sync::atomic::Ordering::Relaxed);
                {
                let rs = PF_MOE_RESOLVE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let tt = PF_MOE_TOTAL_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let ne = PF_MOE_EXPERTS.swap(0, std::sync::atomic::Ordering::Relaxed);
                PF_MOE_COMPUTE_NS.store(0, std::sync::atomic::Ordering::Relaxed);
                {
                    use std::sync::atomic::Ordering::Relaxed as R;
                    let cv = crate::cuda::AC_CONV_NS.swap(0, R) as f64 / 1e6;
                    let qk = crate::cuda::AC_QK_NS.swap(0, R) as f64 / 1e6;
                    let sm = crate::cuda::AC_SOFTMAX_NS.swap(0, R) as f64 / 1e6;
                    let pv = crate::cuda::AC_PV_NS.swap(0, R) as f64 / 1e6;
                    if cv + qk + sm + pv > 0.0 {
                        eprintln!("[ac-prof] convert {cv:.0} ms qk {qk:.0} ms softmax {sm:.0} ms pv {pv:.0} ms");
                    }
                }
                eprintln!("[prefill-moe] total {:.0} ms resolve {:.0} ms compute-ish {:.0} ms, {} expert-loads", tt, rs, tt - rs, ne);
                {
                    use std::sync::atomic::Ordering::Relaxed as R;
                    let hit = PF_HITCHAIN_NS.swap(0, R) as f64 / 1e6;
                    let wide = PF_WIDEOFF_NS.swap(0, R) as f64 / 1e6;
                    eprintln!("[prefill-moe] front-section: hit-chain {:.0} ms wide-offload {:.0} ms", hit, wide);
                }
                let hist: Vec<u64> = PF_WIDTH_HIST.iter().map(|x| x.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
                eprintln!("[prefill-moe] width hist 1..8+: {:?}", hist);
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    let gu = PROF_GATEUP_US.swap(0, Relaxed) as f64 / 1000.0;
                    let qa = PROF_QACT_US.swap(0, Relaxed) as f64 / 1000.0;
                    let dn = PROF_DOWN_US.swap(0, Relaxed) as f64 / 1000.0;
                    let tt2 = PROF_TILED_TASKS.swap(0, Relaxed);
                    let tr = PROF_ROWDOT_TASKS.swap(0, Relaxed);
                    let tr2 = PROF_ROWDOT2_TASKS.swap(0, Relaxed);
                    eprintln!("[prefill-moe] gateup {:.0} ms qact {:.0} ms down {:.0} ms setup {:.0} ms merge {:.0} ms | tasks tiled {} rowdot {} rowdot2 {}", gu, qa, dn, PROF_SETUP_US.swap(0, Relaxed) as f64 / 1000.0, PROF_MERGE_US.swap(0, Relaxed) as f64 / 1000.0, tt2, tr, tr2);
                }
                let ndl = PF_NORMDL_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let att = PF_ATTN_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let off = PF_GPU_OFFLOAD.swap(0, std::sync::atomic::Ordering::Relaxed);
                let rt = PF_ROUTE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let ld = PF_LOADS_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let mce = PF_GPUW_MEMCPY_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let ce = PF_GPUW_CHAIN_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let mb = PF_GPUW_BYTES.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
                let gw = PF_GPUW_WALL.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                let we = PF_GPUW_EXPERTS.swap(0, std::sync::atomic::Ordering::Relaxed);
                let pfh = PF_PREF_HIT.swap(0, std::sync::atomic::Ordering::Relaxed);
                let pfp = PF_PREF_PROD.swap(0, std::sync::atomic::Ordering::Relaxed);
                if !layer_ms.is_empty() {
                    let tot: f64 = layer_ms.iter().map(|x| x.3).sum();
                    let mut top: Vec<(usize, f64, f64, f64)> = layer_ms.clone();
                    top.sort_by(|x, y| y.3.partial_cmp(&x.3).unwrap_or(std::cmp::Ordering::Equal));
                    let t5: Vec<String> = top.iter().take(5).map(|x| format!("l{} {:.0}(a{:.0}/m{:.0})", x.0, x.3, x.1, x.2)).collect();
                    eprintln!("[prefill] layerloop {:.0} ms measured-sum {:.0} ms | slowest: {}", t_layerloop.elapsed().as_secs_f64() * 1000.0, tot, t5.join(" "));
                }
                let wq = WARM_BYTES_QUEUED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
                let wd = WARM_BYTES_DONE.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
                eprintln!("[prefill] attn-enqueue {att:.0} ms norm-download {ndl:.0} ms gpu-offload-chains {off} route {rt:.0} ms loads {ld:.0} ms | gpuw-wall {gw:.0} ms memcpy-enq {mce:.0} ms chain-enq {ce:.0} ms upbytes {mb:.1} GB experts {we} pref {pfh}/{pfp} warm {wd:.1}/{wq:.1} GB zc{} cp{} prep{:.0} split{:.0} prodmc{:.0}", WARM_ZC_PROD.swap(0, std::sync::atomic::Ordering::Relaxed), WARM_COPY_PROD.swap(0, std::sync::atomic::Ordering::Relaxed), PF_HOSTPREP_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6, PF_HSSPLIT_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6, PF_PROD_MEMCPY_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6);
            }
            eprintln!("[prefill] gemm {:.1} ms in {gc} calls, convert {:.1} ms in {cc} calls, attn {:.1} ms, rmsnorm {:.1} ms",
                    gn as f64 / 1e6, cn as f64 / 1e6, an as f64 / 1e6, en as f64 / 1e6);
            }
            // Logits for the selected rows only: normalize each requested
            // row into the compact staging buffer and run one batched head
            // GEMV per chunk, so the LM head is read once across the batch.
            let head = if model.has("output.weight") { "output.weight" } else { "token_embd.weight" };
            let tt = self.model.tensor(head)?;
            let cols = tt.dims[0] as usize;
            let rows_h: usize = tt.dims[1..].iter().product::<u64>() as usize;
            let data = self.model.gguf.tensor_bytes(tt)?;
            let vocab = cfg.vocab;
            let mut out: Vec<Vec<f32>> = Vec::with_capacity(logit_rows.len());
            let mut done = 0usize;
            while done < logit_rows.len() {
                let n = (logit_rows.len() - done).min(f.cap_l);
                for k in 0..n {
                    let r = logit_rows[done + k];
                    let xv = FwdBatch::at(&b.x, r, es);
                    let nv = FwdBatch::at(&f.logit_x, k, es);
                                        { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", "head norm".to_string(), st); capbad = true; } } }
                    if !cu.rmsnorm_dev(&xv, &f.out_norm, &nv, es, cfg.eps) {
                        bail!("final rmsnorm failed");
                    }
                }
                // Row-padded tensor-core path for vocab sizes that are not a
                // multiple of the MMQ tile: dp4a batch kernels are compute-bound
                // at batch >= 8 (measured ~200 GB/s-effective regardless of
                // weight traffic), MMQ moves the multiply work to tensor cores.
                let use_padmmq = n >= 8
                    && rows_h % 128 != 0
                    && tt.dtype == crate::quant::GGML_TYPE_Q4_K
                    && std::env::var("TENSORHIVE_NO_MMQ").is_err()
                    && cu.mmq4_available();
                let vstride = if use_padmmq { (rows_h + 127) & !127 } else { vocab };
                let xl = FwdBatch::at_rows(&f.logit_x, 0, n, es);
                let yl = FwdBatch::at_rows(&f.logit_y, 0, n, vstride);
                                { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", "head gemv".to_string(), st); capbad = true; } } }
                let mut head_ok = false;
                if use_padmmq {
                    if self.head_pad.is_none() {
                        let rp = (rows_h + 127) & !127;
                        let rb = (cols / 256) * 144;
                        if let Some(buf) = cu.alloc_buf(rp * rb) {
                            let mut good = cu.upload_bytes(&buf, data);
                            if good && rp > rows_h {
                                let tail = (rp - rows_h) * rb;
                                let zeros = vec![0u8; tail];
                                let dst = unsafe { (buf.ptr() as *mut u8).add(rows_h * rb) as *mut std::ffi::c_void };
                                good = cu.upload_bytes_raw(dst, &zeros);
                            }
                            if good {
                                self.head_pad = Some((buf, rp));
                            }
                        }
                    }
                    if let Some((pb, rp)) = self.head_pad.as_ref() {
                        head_ok = cu.mmq_gemv_q4k_ptr(pb.ptr(), xl.ptr(), yl.ptr(), *rp, cols, n);
                    }
                }
                if !head_ok && !cu.gemv_dev_batch(head, rows_h, cols, tt.dtype, data, &xl, &yl, n) {
                    bail!("head GEMV failed");
                }
                if (cfg.logit_scale != 1.0 || cfg.final_logit_softcapping != 0.0)
                    && !cu.logit_transform_dev(&yl, n * vstride, cfg.logit_scale, cfg.final_logit_softcapping)
                {
                    bail!("batch logit transform kernel failed");
                }
                if phase {
                    let idx = b.phase_log.len();
                    cu.evt_mark(b.phase_evts[idx] as *mut std::ffi::c_void);
                    b.phase_log.push((idx, "head"));
                }
                                    { if captrace && !capbad { let st = cu.capture_status(); if st != 1 { eprintln!("[captrace] capture broken before {} st={}", "capture end".to_string(), st); capbad = true; } } }
    if capturing {
                    // The captured launches have not executed: instantiate
                    // and replay. On any failure the step is re-run eagerly
                    // from the top; re-execution is idempotent because every
                    // kernel writes deterministic device buffers.
                    match cu.end_capture_instantiate() {
                        Some(exec) => {
                            b.mixed_graphs.insert(batch, (cu.weight_generation(), exec));
                            if !cu.launch_graph(exec) {
                                b.mixed_graphs.remove(&batch);
                                b.mixed_graph_failed = true;
                                capture_retry = true;
                            }
                        }
                        None => {
                            b.mixed_graph_failed = true;
                            capture_retry = true;
                        }
                    }
                    capturing = false;
                }
                if capture_retry {
                    break;
                }
                if self.batch_ids_mode {
                    // Greedy argmax on device, enqueued before the sync so it
                    // overlaps the gemm tail; the download is 4 bytes per row
                    // instead of the whole vocab matrix (12.9MB at width 16).
                    if !cu.argmax_rows_dev(&yl, &f.ids, vocab, n, vstride) {
                        bail!("argmax_rows kernel failed");
                    }
                }
                if !cu.sync_dev() {
                    bail!("GPU sync failed");
                }
                if phase {
                    phase_readout(cu, &mut b, cfg.n_layer);
                }
                if self.batch_ids_mode {
                    let mut idb = vec![0u8; n * 4];
                    if !cu.download_ptr(f.ids.ptr(), &mut idb) {
                        bail!("ids download failed");
                    }
                    self.batch_ids = idb
                        .chunks_exact(4)
                        .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
                        .collect();
                    for _ in 0..n {
                        out.push(Vec::new());
                    }
                    done += n;
                    continue;
                }
                let mut flat = vec![0f32; n * vstride];
                if !cu.download(&yl, &mut flat) {
                    bail!("GPU logits download failed");
                }
                for k in 0..n {
                    out.push(flat[k * vstride..k * vstride + vocab].to_vec());
                }
                done += n;
            }
            drop(guard);
            if capture_retry {
                capture_retry = false;
                continue;
            }
            break Ok(out);
            }
        })();
        self.fwd = Some(f);
        self.fwd_batch = Some(b);
        result
    }

    fn forward_batch_inner(&mut self, tokens: &[u32], all_logits: bool) -> Result<Vec<Vec<f32>>> {
        self.trace_pos_base = self.pos;
        let batch = tokens.len();
        if batch == 0 {
            bail!("empty batch");
        }
        if self.pos + batch > self.ctx {
            bail!("context exhausted ({} + {} tokens)", self.pos, batch);
        }
        if self.tuning.no_batch_prefill {
            bail!("batched prefill disabled");
        }
        if !self.batch_supported() {
            bail!("batched prefill unsupported for this model");
        }
        let cuda_ok = matches!(self.model.gpu.as_ref(), Some(Gpu::Cuda(c)) if c.ptx_ready)
            && self.fwd.is_some();
        if !cuda_ok {
            bail!("batched prefill requires CUDA");
        }
        let table = self.table.clone();
        let rows: Vec<BatchRow> = tokens
            .iter()
            .enumerate()
            .map(|(t, &token)| BatchRow { token, pos: self.pos + t, table: &table })
            .collect();
        let logit_rows: Vec<usize> = if all_logits {
            (0..batch).collect()
        } else {
            vec![batch - 1]
        };
        let out = self.forward_mixed(&rows, &logit_rows)?;
        self.pos += batch;
        Ok(out)
    }

    /// Prefill + sample. `on_token` receives (id, decoded_piece).
    pub fn generate<F: FnMut(u32, &[u8])>(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats> {
        let start = Instant::now();
        let mut stats = GenStats::default();
        stats.prompt_tokens = prompt.len();
        let mut logits = match self.prefill_batched(prompt) {
            Ok(l) => l,
            Err(e) => {
                // Dtype/model without a batch kernel: the failure happens
                // before any state changes, so plain GEMV is still exact.
                eprintln!("[prefill] batched path failed ({e}), falling back to sequential");
                let mut l = Vec::new();
                for &t in prompt {
                    l = self.forward(t)?;
                }
                l
            }
        };
        stats.prefill_ms = start.elapsed().as_secs_f32() * 1000.0;
        let decode_start = Instant::now();
        if logits.is_empty() {
            bail!("empty prompt");
        }
        let mut sampler = Sampler::new(params.seed);
        let mut history: Vec<u32> = prompt.to_vec();
        let eos = self.model.tok.eos;
        let mut stopf = crate::sample::StopFilter::new(&params.stop);
        let mut last_id = *prompt.last().unwrap_or(&0);
        for _ in 0..params.max_tokens {
            if Self::cancelled(&params) {
                break;
            }
            stats.iterations += 1;
            let token_start = Instant::now();
            let t_smp = Instant::now();
            let next = sampler.sample(&logits, params, &history);
            let el_smp = t_smp.elapsed().as_nanos() as u64;
            history.push(next);
            last_id = next;
            if std::env::var("TENSORHIVE_DEBUG_TOKENS").is_ok() {
                let mut order: Vec<usize> = (0..logits.len()).collect();
                order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
                let top: Vec<String> = order.iter().take(5).map(|&i| format!("{i}:{:.2}", logits[i])).collect();
                eprintln!("[dbg] gen token {next} top5: {}", top.join(" "));
            }
            let t_tok = Instant::now();
            let piece = self.model.tok.decode_bytes(&[next]);
            let out = stopf.push(&piece);
            if !out.is_empty() || self.model.tok.is_control(next) {
                on_token(next, &out);
            }
            let el_tok = t_tok.elapsed().as_nanos() as u64;
            stats.generated += 1;
            // Benchmarks need fixed-length runs regardless of what greedy
            // decode emits; TENSORHIVE_NO_EOS_STOP disables the early break.
            let no_stop = std::env::var("TENSORHIVE_NO_EOS_STOP").is_ok();
            if !no_stop && (Some(next) == eos || stopf.hit() || self.model.tok.is_stop(next)) {
                break;
            }
            let t_fw = Instant::now();
            logits = self.forward(next)?;
            let el_fw = t_fw.elapsed().as_nanos() as u64;
            if std::env::var("TENSORHIVE_LOOPPROF").is_ok() {
                static S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static T: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static F: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static CNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                use std::sync::atomic::Ordering::Relaxed;
                S.fetch_add(el_smp, Relaxed);
                T.fetch_add(el_tok, Relaxed);
                F.fetch_add(el_fw, Relaxed);
                let c = CNT.fetch_add(1, Relaxed) + 1;
                if c % 32 == 0 {
                    eprintln!("[loopprof] n{c} sample {:.2}ms tokio {:.2}ms forward {:.2}ms (avg)",
                        S.load(Relaxed) as f64 / c as f64 / 1e6,
                        T.load(Relaxed) as f64 / c as f64 / 1e6,
                        F.load(Relaxed) as f64 / c as f64 / 1e6);
                }
            }
            let busy = token_start.elapsed();
            stats.token_ms.push(busy.as_secs_f32() * 1000.0);
            if std::env::var("TENSORHIVE_TOKEN_TRACE").is_ok() {
                if let Some(c) = self.gpu_experts.as_ref() {
                    let (ram_res, ram_infl) = self
                        .ram_experts
                        .as_ref()
                        .map(|rc| (rc.entries.len(), rc.inflight.len()))
                        .unwrap_or((0, 0));
                    let avail = free_ram_bytes().map(|b| b as f64 / (1u64 << 30) as f64).unwrap_or(0.0);
                    eprintln!(
                        "[tok] pos {} {:.0}ms gpu-hit {} cpu {} resident {:.1}GB ginfl {} greq {} ram-e {} infl {} avail {:.1}GB",
                        self.pos,
                        busy.as_secs_f32() * 1000.0,
                        c.hits,
                        c.misses,
                        c.used as f64 / 1e9,
                        c.inflight.len(),
                        MOE_GPU_ADMIT_REQ.load(std::sync::atomic::Ordering::Relaxed),
                        ram_res,
                        ram_infl,
                        avail
                    );
                }
            }
            crate::sample::apply_util_cap(params.util_cap, busy);
        }
        let tail = stopf.flush();
        if !tail.is_empty() {
            on_token(last_id, &tail);
        }
        self.finalize_stats(&mut stats, start, decode_start);
        Ok(stats)
    }

    /// Shared end-of-generation bookkeeping (B11): both generate paths must
    /// report the same tier/GPU/KV fields — speculative generation silently
    /// zeroed them before. Also persists the popularity table.
    fn finalize_stats(&mut self, stats: &mut GenStats, start: Instant, decode_start: Instant) {
        stats.elapsed_ms = start.elapsed().as_millis();
        stats.decode_wall_ms = decode_start.elapsed().as_secs_f32() * 1000.0;
        stats.tier_hits = self.tier.stats.hits;
        stats.tier_misses = self.tier.stats.misses;
        stats.tier_evictions = self.tier.stats.evictions;
        stats.advised_bytes = self.tier.stats.advised_bytes;
        stats.weight_prefetch_bytes = self.weight_prefetch_bytes;
        stats.kv_bytes = self.kv_bytes();
        stats.prefetch_useful = self.tier.stats.prefetch_useful;
        stats.prefetch_wasted = self.tier.stats.prefetch_wasted;
        // C08 measured-peak reconciliation (first slice): after the warm
        // generation the device high-water mark is a fact, not an estimate.
        // Compare it against the memplan prediction for this configuration —
        // persistent divergence either invalidates the planner's constants
        // (the next calibration input, per the C08 spec) or exposes an
        // unaccounted consumer like the replica caches found in the B-hotfix.
        {
            if let Some(Gpu::Cuda(cu)) = self.model.gpu.as_ref() {
                if let Ok(inv) = crate::memplan::inventory_from_model(&self.model) {
                    let prefill_chunk = std::env::var("TENSORHIVE_PREFILL_CHUNK")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
                    let opts = crate::memplan::MemoryOptions {
                        ctx: self.ctx,
                        slots: self.slots,
                        prefill_chunk,
                        attn_scap: None,
                        kv_int8: self.int8_kv,
                        expert_cache_mb: 0,
                        vram_budget_bytes: Some(cu.budget_mb() as u64 * 1048576),
                        host_budget_bytes: None,
                    };
                    let p = crate::memplan::plan(inv, opts);
                    let planned = p.device_resident_estimate;
                    let hw = cu.highwater_bytes() as u64;
                    let ratio = hw as f64 / planned.max(1) as f64;
                    if std::env::var("TENSORHIVE_PEAKCHECK").is_ok() {
                        eprintln!(
                            "[peakcheck] planned-resident {:.2} GB (kv {:.2} ws {:.2} replica {:.2}) vs highwater {:.2} GB ratio {:.2}",
                            planned as f64 / 1e9, p.kv_pool_bytes as f64 / 1e9,
                            p.workspace.total_bytes as f64 / 1e9,
                            p.replica_bytes as f64 / 1e9,
                            hw as f64 / 1e9, ratio
                        );
                    }
                    peak_persist(&self.model, self.ctx, self.slots, self.int8_kv, prefill_chunk, hw, planned);
                }
            }
        }
        if let Some(c) = self.gpu_experts.as_ref() {
            stats.gpu_hits = c.hits;
            stats.gpu_misses = c.misses;
            stats.gpu_resident_bytes = c.used;
        }
        pop_save(&self.model);
    }

    /// Enable DFlash tap capture for the five target layers (their inputs,
    /// in ascending layer order). `caprows` bounds the batch width the
    /// scratch can hold; wider batches skip capture silently.
    pub fn enable_dflash_taps(&mut self, layers: &[usize; 5], caprows: usize) -> Result<()> {
        let cfg = self.model.cfg.clone();
        let cu = match self.model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => bail!("dflash taps require CUDA"),
        };
        for &l in layers {
            if l >= cfg.n_layer {
                bail!("dflash tap layer {l} out of range {}", cfg.n_layer);
            }
        }
        let mut slots = vec![-1i8; cfg.n_layer];
        for (s, &l) in layers.iter().enumerate() {
            slots[l] = s as i8;
        }
        let bytes = caprows * 5 * cfg.n_embd * 4;
        let buf = cu
            .alloc_buf(bytes)
            .ok_or_else(|| anyhow::anyhow!("dflash tap scratch allocation failed ({bytes} bytes)"))?;
        self.dflash_tapbuf = Some(buf);
        self.dflash_caprows = caprows;
        self.dflash_tap_slot = slots;
        Ok(())
    }

    /// Device pointer of the tap capture scratch, for device-side commit.
    pub fn dflash_tapbuf_ptr(&self) -> Option<*const std::ffi::c_void> {
        self.dflash_tapbuf.as_ref().map(|b| b.ptr() as *const std::ffi::c_void)
    }

    /// Download the last batched forward's captured taps as row-major
    /// [nrows][5*n_embd] f32. Valid after the forward's sync point; the next
    /// batched forward overwrites it.
    pub fn dflash_taps(&self, nrows: usize) -> Option<Vec<f32>> {
        let buf = self.dflash_tapbuf.as_ref()?;
        if nrows == 0 || nrows > self.dflash_caprows {
            return None;
        }
        let cu = match self.model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => return None,
        };
        let width = 5 * self.model.cfg.n_embd;
        let mut out = vec![0f32; nrows * width];
        if cu.download(buf, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Device pointer of the target's quantized output head, uploading it on
    /// first use. The DFlash drafter shares the head for candidate logits.
    /// Returns (device_ptr, rows, cols).
    pub fn dflash_head_device(&self) -> Option<(*mut std::ffi::c_void, usize, usize)> {
        let cu = match self.model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => return None,
        };
        let name = if self.model.has("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let t = self.model.tensor(name).ok()?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let data = self.model.gguf.tensor_bytes(t).ok()?;
        let ptr = cu.quant_weight_ptr(name, rows, cols, t.dtype, data)?;
        Some((ptr, rows, cols))
    }

    /// Greedy decoding with a native DFlash2 block-diffusion drafter.
    ///
    /// Each round drafts a 15-token continuation of the anchor token with the
    /// small block-diffusion model, verifies the whole 16-position window in
    /// one batched target forward (weight traffic amortized across positions),
    /// commits the accepted prefix plus the correction token, and rolls the
    /// KV cache back to the committed length. Output is token-identical to
    /// plain greedy decoding for the same reason as prompt-lookup: accepted
    /// drafts must equal the greedy target and corrections are the greedy
    /// target.
    pub fn generate_dflash<F: FnMut(u32, &[u8])>(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        df: &crate::musedflash::MuseDflash,
        mut on_token: F,
    ) -> Result<GenStats> {
        use crate::sample::greedy;
        let start = Instant::now();
        let mut stats = GenStats::default();
        stats.prompt_tokens = prompt.len();
        let block = df.cfg.block;
        let ndraft = block - 1;
        // Tap capture covers the prompt prefill chunks and the verify windows.
        let pfchunk = std::env::var("TENSORHIVE_DFLASH_PFCHUNK")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(128usize).max(16);
        let caprows = pfchunk.max(block) + 16;
        let layers: [usize; 5] = df.cfg.target_layers.as_slice().try_into()
            .map_err(|_| anyhow::anyhow!("dflash target_layers len != 5"))?;
        self.enable_dflash_taps(&layers, caprows)?;
        let penalties_off = params.repeat_penalty == 1.0 || params.repeat_last_n == 0;
        let model = self.model.clone();
        let cu = match model.gpu.as_ref() {
            Some(Gpu::Cuda(c)) => c,
            _ => bail!("dflash generation requires CUDA"),
        };
        // Prefill in chunks small enough for the tap scratch; every chunk is
        // committed into the draft K/V rings before generation starts.
        let t_pf = Instant::now();
        let mut logits = Vec::new();
        let tap_ptr = self.dflash_tapbuf_ptr()
            .ok_or_else(|| anyhow::anyhow!("dflash tap buffer unavailable"))?;
        for part in prompt.chunks(pfchunk) {
            let pos0 = self.pos;
            logits = self.forward_batch(part)?;
            df.commit_dev(cu, tap_ptr, pos0, part.len())?;
        }
        // Ids mode starts after prefill: the prefill itself needs real logits
        // rows for the first anchor pick.
        self.batch_ids_mode = penalties_off;
        stats.prefill_ms = t_pf.elapsed().as_secs_f32() * 1000.0;
        let decode_start = Instant::now();
        if logits.is_empty() {
            bail!("empty prompt");
        }
        let eos = self.model.tok.eos;
        let mut history: Vec<u32> = prompt.to_vec();
        let mut stopf = crate::sample::StopFilter::new(&params.stop);
        let mut stop_iter = false;
        let mut x0 = greedy(&logits, params, &history);
        let width = 5 * self.model.cfg.n_embd;
        while stats.generated < params.max_tokens {
            if Self::cancelled(&params) || stop_iter {
                break;
            }
            stats.iterations += 1;
            let token_start = Instant::now();
            let gen_before = stats.generated;
            // Emit the anchor token: it was chosen at the end of the previous
            // round (or right after prefill) and is final.
            {
                let t = x0;
                history.push(t);
                stats.generated += 1;
                let piece = self.model.tok.decode_bytes(&[t]);
                let out = stopf.push(&piece);
                if !out.is_empty() || self.model.tok.is_control(t) {
                    on_token(t, &out);
                }
                if Some(t) == eos || stopf.hit() || self.model.tok.is_stop(t) {
                    stop_iter = true;
                }
            }
            if stop_iter || stats.generated >= params.max_tokens {
                break;
            }
            // Draft 15 tokens anchored at the last emitted token. The anchor
            // sits at self.pos: its target K/V is committed but it has not
            // been forwarded as input yet — exactly the noise block layout.
            let emb = self.model.embedding(x0)?;
            let pos_anchor = self.pos;
            let t_draft = std::time::Instant::now();
            let mut drafts = df.draft(cu, x0, &emb, pos_anchor)?;
            let draft_ms = t_draft.elapsed().as_secs_f32() * 1000.0;
            stats.draft_proposed += 0; // accounted per-token below
            // Trim the window at the context boundary: positions
            // pos_anchor .. pos_anchor+window-1 must fit.
            let avail = self.ctx.saturating_sub(pos_anchor);
            if avail < 2 {
                break;
            }
            let wcap = std::env::var("TENSORHIVE_DFLASH_WIDTH")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(block).max(2);
            let wlen = (avail).min(block).min(wcap);
            drafts.truncate(wlen - 1);
            while drafts.len() < wlen - 1 {
                drafts.push(x0);
            }
            let mut window = Vec::with_capacity(wlen);
            window.push(x0);
            window.extend_from_slice(&drafts);
            let pos0 = self.pos;
            let npos = window.len();
            let t_ver = std::time::Instant::now();
            let blogits = self.forward_batch_logits(&window)?;
            let verify_ms = t_ver.elapsed().as_secs_f32() * 1000.0;
            if blogits.len() != npos {
                bail!("dflash verify batch returned {}/{} rows", blogits.len(), npos);
            }
            // Acceptance walk with exact greedy semantics; committed_new
            // closes with the correction or bonus token. In ids mode the
            // device already computed greedy argmax per row.
            let mut committed_new: Vec<u32> = Vec::with_capacity(npos);
            if self.batch_ids_mode {
                if self.batch_ids.len() < npos {
                    bail!("dflash ids row count {}/{}", self.batch_ids.len(), npos);
                }
                for i in 0..npos {
                    let v = self.batch_ids[i];
                    committed_new.push(v);
                    if i + 1 < npos && v != window[i + 1] {
                        break;
                    }
                }
            } else {
                for i in 0..npos {
                    let mut ctx: Vec<u32> = history.clone();
                    ctx.extend_from_slice(&committed_new);
                    let v = greedy(&blogits[i], params, &ctx);
                    committed_new.push(v);
                    if i + 1 < npos && v != window[i + 1] {
                        break;
                    }
                }
            }
            stats.draft_proposed += (npos - 1) as u64;
            stats.draft_accepted += (committed_new.len() - 1) as u64;
            let keep = committed_new.len();
            if std::env::var("TENSORHIVE_DFLASH_PHASE").is_ok() {
                eprintln!("[dfphase] round {} pos {} draft {:.1}ms verify {:.1}ms keep {}",
                    stats.iterations, pos0, draft_ms, verify_ms, keep);
            }
            if std::env::var("TENSORHIVE_DFLASH_DEBUG").is_ok() {
                let dtxt: Vec<String> = window[1..].iter().map(|&t| {
                    String::from_utf8_lossy(&self.model.tok.decode_bytes(&[t])).replace(char::from(10), "~")
                }).collect();
                eprintln!(
                    "[dfdbg] round {} pos {} keep {}/{} drafts: {}",
                    stats.iterations, pos0, keep - 1, npos - 1,
                    dtxt.join("|")
                );
            }
            // Commit the hidden taps of the finalized positions into the
            // draft K/V rings, then roll the target K/V back to them.
            let _ = width;
            df.commit_dev(cu, tap_ptr, pos0, keep)?;
            self.pos -= npos - keep;
            // Emit all but the last committed token now; the last one is
            // the next round's anchor and is emitted at its top.
            let lasti = committed_new.len() - 1;
            for (ci, &t) in committed_new.iter().enumerate() {
                x0 = t;
                if ci == lasti {
                    break;
                }
                history.push(t);
                stats.generated += 1;
                let piece = self.model.tok.decode_bytes(&[t]);
                let out = stopf.push(&piece);
                if !out.is_empty() || self.model.tok.is_control(t) {
                    on_token(t, &out);
                }
                if Some(t) == eos || stopf.hit() || self.model.tok.is_stop(t) {
                    stop_iter = true;
                }
                if stop_iter || stats.generated >= params.max_tokens {
                    break;
                }
            }
            // eos/stop can also fire on the anchor-to-be: checked at loop top.
            let busy_ms = token_start.elapsed().as_secs_f32() * 1000.0;
            let k = stats.generated - gen_before;
            if k > 0 {
                let per = busy_ms / k as f32;
                for _ in 0..k {
                    stats.token_ms.push(per);
                }
            } else {
                stats.token_ms.push(busy_ms);
            }
        }
        self.finalize_stats(&mut stats, start, decode_start);
        Ok(stats)
    }

    /// Greedy decoding with prompt-lookup speculative drafts.
    ///
    /// Drafts are copied from earlier occurrences of the last `draft_n` tokens.
    /// Each draft is verified against the target's greedy token; accepted
    /// tokens keep the KV state, a mismatch is corrected with the target token.
    /// Output is token-identical to plain greedy decoding.
    pub fn generate_speculative<F: FnMut(u32, &[u8])>(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        draft_n: usize,
        draft_k: usize,
        mut on_token: F,
    ) -> Result<GenStats> {
        use crate::sample::greedy;
        let start = Instant::now();
        let mut stats = GenStats::default();
        stats.prompt_tokens = prompt.len();
        let mut logits = match self.prefill_batched(prompt) {
            Ok(l) => l,
            Err(e) => {
                // Dtype/model without a batch kernel: the failure happens
                // before any state changes, so plain GEMV is still exact.
                eprintln!("[prefill] batched path failed ({e}), falling back to sequential");
                let mut l = Vec::new();
                for &t in prompt {
                    l = self.forward(t)?;
                }
                l
            }
        };
        stats.prefill_ms = start.elapsed().as_secs_f32() * 1000.0;
        let decode_start = Instant::now();
        if logits.is_empty() {
            bail!("empty prompt");
        }
        let eos = self.model.tok.eos;
        let mut history: Vec<u32> = prompt.to_vec();
        let mut stopf = crate::sample::StopFilter::new(&params.stop);
        // Seed invariant: `seed` is the last emitted token whose K/V has NOT
        // been forwarded yet. Every loop iteration forwards exactly one batch
        // [seed, drafts...] so there are no extra single-token passes: the
        // correction/bonus token becomes the next seed. Output is
        // token-identical to plain greedy decoding because accepted drafts
        // must equal the greedy target and corrections are the greedy target.
        let first = greedy(&logits, params, &history);
        let mut seed = first;
        let batched = self.batch_supported();
        // Adaptive engagement: speculation is only worth its verify cost when
        // acceptance amortizes it, and that depends on workload repetitiveness
        // (measured: copy ~100% accepted, JSON marginal, code/conversation
        // negative). Rather than guessing with acceptance thresholds, measure
        // directly — compare ms-per-token of verify iterations against plain
        // single-token iterations in a rolling window and suppress drafting
        // for a cooldown whenever verifies are the slower mode. Self-tuning
        // across hardware states; never slower than plain greedy by more than
        // one measurement window.
        let mut adapt_verify_ms = 0.0f32;
        let mut adapt_verify_toks = 0usize;
        let mut adapt_plain_ms = 0.0f32;
        let mut adapt_plain_iters = 0usize;
        let mut adapt_win = 0usize;
        let mut suppress_until = 0usize;
        // Exponential backoff on repeated failures: without it each cooldown
        // expiry re-tests the water at the cost of several wasted verify
        // passes, which measurable nets negative on low-repetition workloads.
        let mut suppress_streak = 0u32;
        while stats.generated < params.max_tokens {
            if Self::cancelled(&params) {
                break;
            }
            stats.iterations += 1;
            let token_start = Instant::now();
            let gen_before = stats.generated;
            let mut iter_verify = false;
            let mut stop_iter = false;
            // Emit helper inlined: record one emitted token.
            macro_rules! emit {
                ($t:expr) => {{
                    let t = $t;
                    history.push(t);
                    stats.generated += 1;
                    let piece = self.model.tok.decode_bytes(&[t]);
                    let out = stopf.push(&piece);
                    if !out.is_empty() || self.model.tok.is_control(t) {
                        on_token(t, &out);
                    }
                    if Some(t) == eos || stopf.hit() || self.model.tok.is_stop(t) {
                        stop_iter = true;
                    }
                    t
                }};
            }
            // Per-token latency entries, one per emitted token. A verify
            // iteration's cost is amortized across the tokens it emitted —
            // charging the whole verify pass to a single token (or to each
            // one) would corrupt the p50/p95 latency numbers (B11).
            macro_rules! record_iter {
                () => {{
                    let busy_ms = token_start.elapsed().as_secs_f32() * 1000.0;
                    let k = stats.generated - gen_before;
                    if k > 0 {
                        let per = busy_ms / k as f32;
                        for _ in 0..k {
                            stats.token_ms.push(per);
                        }
                    } else {
                        stats.token_ms.push(busy_ms);
                    }
                }};
            }
            if batched {
                // First iteration emits the seed sampled right after prefill;
                // later iterations re-emit the seed chosen at the end of the
                // previous one. The seed is emitted exactly once overall.
                emit!(seed);
                if stop_iter || stats.generated >= params.max_tokens {
                    // Even the seed alone may terminate generation.
                    record_iter!();
                    break;
                }
                let drafts = if stats.generated < suppress_until {
                    Vec::new()
                } else {
                    find_drafts(&history, draft_n.max(1), draft_k.max(1))
                };
                if std::env::var("TENSORHIVE_SPEC_DEBUG").is_ok() {
                    eprintln!("[spec] history {} drafts {}", history.len(), drafts.len());
                }
                if drafts.is_empty() {
                    // No repetition to exploit: the batch verify path costs
                    // more than the graph-captured single-token forward, so
                    // plain greedy is strictly better here.
                    logits = self.forward(seed)?;
                    seed = greedy(&logits, params, &history);
                    let busy = token_start.elapsed();
                    record_iter!();
                    crate::sample::apply_util_cap(params.util_cap, busy);
                    // Plain iterations must feed the adaptive comparison too:
                    // this path `continue`s past the bookkeeping at the loop
                    // bottom, so account here. `iter_verify` is false by
                    // construction on this path.
                    {
                        adapt_plain_ms += busy.as_secs_f32() * 1000.0;
                        adapt_plain_iters += 1;
                        adapt_win += 1;
                        if adapt_win >= 24 {
                            if adapt_verify_toks > 0 && adapt_plain_iters >= 3 {
                                let vt = adapt_verify_ms / adapt_verify_toks as f32;
                                let pt = adapt_plain_ms / adapt_plain_iters as f32;
                                if vt > pt * 1.05 {
                                    suppress_streak += 1;
                                    let cool = 64usize << suppress_streak.min(3);
                                    suppress_until = stats.generated + cool;
                                    if std::env::var("TENSORHIVE_SPEC_DEBUG").is_ok() {
                                        eprintln!("[spec] adaptive suppress {cool}tok: verify {vt:.1} ms/tok vs plain {pt:.1}");
                                    }
                                } else {
                                    suppress_streak = 0;
                                }
                            }
                            adapt_verify_ms = 0.0;
                            adapt_verify_toks = 0;
                            adapt_plain_ms = 0.0;
                            adapt_plain_iters = 0;
                            adapt_win = 0;
                        }
                    }
                    continue;
                }
                let mut input = Vec::with_capacity(drafts.len() + 1);
                input.push(seed);
                input.extend_from_slice(&drafts);
                let l = input.len();
                iter_verify = true;
                let blogits = match self.forward_batch_logits(&input) {
                    Ok(v) => v,
                    Err(e) => {
                        if std::env::var("TENSORHIVE_SPEC_DEBUG").is_ok() {
                            eprintln!("[spec] batch verify failed: {e}");
                        }
                        Vec::new()
                    }
                };
                if blogits.len() == l {
                    // Verify: draft i sits at input position i+1, so it is
                    // correct when it equals the greedy target of blogits[i].
                    let mut accepted = 0usize;
                    let mut correction: Option<u32> = None;
                    for i in 0..drafts.len() {
                        if stats.generated >= params.max_tokens || stop_iter {
                            break;
                        }
                        stats.draft_proposed += 1;
                        let target = greedy(&blogits[i], params, &history);
                        if target == drafts[i] {
                            stats.draft_accepted += 1;
                            accepted += 1;
                            emit!(drafts[i]);
                        } else {
                            correction = Some(target);
                            break;
                        }
                    }
                    if correction.is_none() && !stop_iter && stats.generated < params.max_tokens {
                        // Whole chain accepted: bonus token from the logits
                        // after the last draft.
                        correction = Some(greedy(&blogits[drafts.len()], params, &history));
                    }
                    // Roll back the K/V of rejected draft positions: the batch
                    // forwarded l positions but only 1 + accepted are valid.
                    self.pos -= l - 1 - accepted;
                    match correction {
                        Some(c) => {
                            seed = c;
                        }
                        None => {
                            // Stopped mid-chain: nothing further to forward.
                            record_iter!();
                            break;
                        }
                    }
                } else {
                    // Batch verification unavailable: forward the seed alone,
                    // plain greedy continuation.
                    logits = self.forward(seed)?;
                    seed = greedy(&logits, params, &history);
                }
            } else {
                // Non-batched fallback: plain greedy, one token at a time.
                emit!(seed);
                if stop_iter || stats.generated >= params.max_tokens {
                    record_iter!();
                    break;
                }
                logits = self.forward(seed)?;
                seed = greedy(&logits, params, &history);
            }
            let busy = token_start.elapsed();
            record_iter!();
            crate::sample::apply_util_cap(params.util_cap, busy);
            {
                let gen_delta = stats.generated - gen_before;
                if iter_verify {
                    adapt_verify_ms += busy.as_secs_f32() * 1000.0;
                    adapt_verify_toks += gen_delta;
                } else {
                    adapt_plain_ms += busy.as_secs_f32() * 1000.0;
                    adapt_plain_iters += 1;
                }
                adapt_win += 1;
                if adapt_win >= 24 {
                    if adapt_verify_toks > 0 && adapt_plain_iters >= 3 {
                        let vt = adapt_verify_ms / adapt_verify_toks as f32;
                        let pt = adapt_plain_ms / adapt_plain_iters as f32;
                        if vt > pt * 1.05 {
                            suppress_streak += 1;
                            let cool = 64usize << suppress_streak.min(3);
                            suppress_until = stats.generated + cool;
                            if std::env::var("TENSORHIVE_SPEC_DEBUG").is_ok() {
                                eprintln!("[spec] adaptive suppress {cool}tok: verify {vt:.1} ms/tok vs plain {pt:.1}");
                            }
                        } else {
                            suppress_streak = 0;
                        }
                    }
                    adapt_verify_ms = 0.0;
                    adapt_verify_toks = 0;
                    adapt_plain_ms = 0.0;
                    adapt_plain_iters = 0;
                    adapt_win = 0;
                }
            }
            if stop_iter {
                break;
            }
        }
        self.finalize_stats(&mut stats, start, decode_start);
        Ok(stats)
    }

    pub fn predict_next(&mut self, token: u32) -> Result<u32> {
        let logits = self.forward(token)?;
        Ok(logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0))
    }
}

#[allow(dead_code)]
fn matvec_dense(m: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    use rayon::prelude::*;
    (0..rows)
        .into_par_iter()
        .map(|r| crate::simd::dot(&m[r * cols..(r + 1) * cols], x))
        .collect()
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = crate::simd::sum_sq(x);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * scale * w[i]).collect()
}

fn rmsnorm_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum = crate::simd::sum_sq(x);
    let scale = 1.0 / ((sum / n as f32) + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}

fn prepare_embedding(cfg: &crate::model::Config, mut emb: Vec<f32>) -> Vec<f32> {
    if cfg.embedding_scale != 1.0 {
        for v in emb.iter_mut() {
            *v *= cfg.embedding_scale;
        }
    }
    if cfg.embedding_norm {
        emb = rmsnorm_unweighted(&emb, cfg.eps);
    }
    emb
}

/// LM-head output transform shared by every CPU fallback. Order is exact:
/// raw output projection, logit_scale, then tanh softcap around zero.
fn apply_logit_transform(cfg: &crate::model::Config, mut logits: Vec<f32>) -> Vec<f32> {
    if cfg.logit_scale != 1.0 {
        for v in logits.iter_mut() {
            *v *= cfg.logit_scale;
        }
    }
    let cap = cfg.final_logit_softcapping;
    if cap != 0.0 {
        for v in logits.iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }
    logits
}

fn rope(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32) {
    rope_mode(v, heads, hd, pos, theta, false)
}

/// rope frequency with optional length scaling applied. linear: uniform
/// division. llama3: wavelength-dependent — untouched below orig_len/high,
/// divided by factor above orig_len/low, smooth interpolation between.
pub fn rope_freq_scaled(theta: f32, j: usize, hd: usize, stype: &str, factor: f32,
                        low: f32, high: f32, orig_len: f32) -> f32 {
    let base = 1.0 / theta.powf(2.0 * j as f32 / hd as f32);
    if factor > 1.0 && stype == "linear" {
        return base / factor;
    }
    if factor > 1.0 && stype == "llama3" {
        let wavelen = 2.0 * std::f32::consts::PI / base;
        let low_wlen = orig_len / low;
        let high_wlen = orig_len / high;
        if wavelen < high_wlen {
            return base;
        }
        if wavelen > low_wlen {
            return base / factor;
        }
        let smooth = (orig_len / wavelen - low) / (high - low);
        return base * ((1.0 - smooth) / factor + smooth);
    }
    base
}

fn rope_mode(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32, neox: bool) {
    rope_full(v, heads, hd, pos, theta, neox, "none", 1.0, 1.0, 4.0, 8192.0)
}

/// Kernel-side encoding of the rope scaling config: (type, factor, low, high, orig_len).
pub fn rope_scaling_args(cfg: &crate::model::Config) -> (i32, f32, f32, f32, f32) {
    let st = match cfg.rope_scale_type.as_str() {
        "linear" => 1,
        "llama3" => 2,
        _ => 0,
    };
    (st, cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len)
}

/// Per-layer variant: llama.cpp scales frequencies only on global layers —
/// SWA/local layers always use freq_scale 1.0 (gemma3 print_info evidence).
pub fn rope_scaling_args_layer(cfg: &crate::model::Config, l: usize) -> (i32, f32, f32, f32, f32) {
    if cfg.is_swa(l) {
        return (0, 1.0, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_len);
    }
    rope_scaling_args(cfg)
}

#[allow(clippy::too_many_arguments)]
fn rope_full(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32, neox: bool,
             stype: &str, factor: f32, low: f32, high: f32, orig_len: f32) {
    // GGML_ROPE_TYPE_NORMAL (llama arch in llama.cpp): consecutive pairs
    // (2j, 2j+1) rotated with freq theta^(-2j/hd). GGUF q/k weights are
    // permuted at conversion time so this reproduces HF's rotate_half.
    // GGML_ROPE_TYPE_NEOX (qwen/gptneox/falcon/phi): weights ship unpermuted
    // and the rotation pairs (j, j+hd/2) directly — the frequency index is
    // the same, only the pairing differs.
    for h in 0..heads {
        let base = h * hd;
        for j in 0..hd / 2 {
            let freq = rope_freq_scaled(theta, j, hd, stype, factor, low, high, orig_len);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let (i0, i1) = if neox { (j, j + hd / 2) } else { (2 * j, 2 * j + 1) };
            let x0 = v[base + i0];
            let x1 = v[base + i1];
            v[base + i0] = x0 * c - x1 * s;
            v[base + i1] = x0 * s + x1 * c;
        }
    }
}

/// Exact-erf gelu (ggml_gelu semantics — llama.cpp uses this for gemma even
/// though HF uses the tanh approximation; the difference is small but we
/// validate against llama.cpp).
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

fn erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 — max error ~1.5e-7, plenty for f32 inference.
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Process-wide GPU test serialization: gpu tests mutate process-global
    /// env (TENSORHIVE_NO_PSK / NO_MMQ / NO_PREFILL_F16 ...) and tests run on
    /// parallel threads, so an unsynchronized pair can restore env right in
    /// the middle of the other test's forward pass. Every gpu-using test that
    /// sets env must hold this lock for its whole body.
    pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn batchv3_chain_dtype_selection() {
        use crate::quant::*;
        // q2k/q3k in any combination: idx-capable kernels exist.
        assert!(batchv3_chain_supported(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K));
        assert!(batchv3_chain_supported(GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K));
        assert!(batchv3_chain_supported(GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K));
        // Qwen2MoE Q4_K_M shape: q4k gate/up, q8_0 down — the audit failure.
        assert!(!batchv3_chain_supported(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0));
        // Any single unsupported projection vetoes the whole chain.
        assert!(!batchv3_chain_supported(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K, GGML_TYPE_Q8_0));
        assert!(!batchv3_chain_supported(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K));
        assert!(!batchv3_chain_supported(GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K));
        assert!(!batchv3_chain_supported(GGML_TYPE_Q5_K, GGML_TYPE_Q2_K, GGML_TYPE_Q2_K));
    }

    /// Compare batched prefill against the per-token path, token by token in
    /// logit space. Skipped when the local 7B model is not present.
    #[test]
    fn batch_prefill_matches_sequential_logits() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // f16 tensor-core prefill has ~1e-4 rounding per layer; compare the
        // exact integer batch path here (greedy text parity is checked by hand).
        // The batch machinery is bitwise-identical to the sequential path
        // (verified layer-by-layer: Q/K/V inputs, attention outputs, logits),
        // but only when the SAME algorithms run on both sides. Two production
        // fast paths deliberately use different fp32 reduction orders:
        //   - attn_paged_sk: split-K flash-decode attention in decode (tiles
        //     merged with flash rescaling) vs single-pass softmax in prefill
        //   - mmq tensor-core GEMM vs dp4a integer GEMV
        // Both are mathematically exact yet not bit-identical; their ~1e-7
        // per-layer noise compounds to ~0.2 on logits through 28 layers and
        // q8 requantization. Pin both off so this test asserts the gold
        // standard — bitwise parity of the batch composition itself. The
        // production-config divergence is bounded noise, covered by
        // batch_prefill_noise_signature below.
        let saved_pf = std::env::var("TENSORHIVE_NO_PREFILL_F16").ok();
        let saved_at = std::env::var("TENSORHIVE_ATTN").ok();
        let saved_psk = std::env::var("TENSORHIVE_NO_PSK").ok();
        let saved_mmq = std::env::var("TENSORHIVE_NO_MMQ").ok();
        std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1");
        std::env::set_var("TENSORHIVE_ATTN", "batch");
        std::env::set_var("TENSORHIVE_NO_PSK", "1");
        std::env::set_var("TENSORHIVE_NO_MMQ", "1");
        struct EnvRestore(&'static str, Option<String>);
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                unsafe {
                    match &self.1 {
                        Some(v) => std::env::set_var(self.0, v),
                        None => std::env::remove_var(self.0),
                    }
                }
            }
        }
        let _r1 = EnvRestore("TENSORHIVE_NO_PREFILL_F16", saved_pf);
        let _r2 = EnvRestore("TENSORHIVE_ATTN", saved_at);
        let _r3 = EnvRestore("TENSORHIVE_NO_PSK", saved_psk);
        let _r4 = EnvRestore("TENSORHIVE_NO_MMQ", saved_mmq);
        let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
        if !path.exists() {
            return;
        }
        let dev = match crate::gpu::Device::parse("cuda") {
            Ok(d) => d,
            Err(_) => return,
        };
        let m1 = match crate::model::Model::open_device_shares(path, dev.clone(), 1.0, 0.82) {
            Ok(m) => m,
            Err(_) => return,
        };
        let m2 = match crate::model::Model::open_device_shares(path, dev, 1.0, 0.82) {
            Ok(m) => m,
            Err(_) => return,
        };
        // A long prompt exercises multi-warp softmax and multi-tile KV loops.
        let toks: Vec<u32> = m1.tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(12));
        let mut seq = Engine::new(m1, 256, false, 0).unwrap();
        let mut bat = Engine::new(m2, 256, false, 0).unwrap();
        // Two 7B models in one process: graph capture adds nothing here and
        // the VRAM budget is shared.
        seq.set_cuda_graph(false);
        bat.set_cuda_graph(false);
        let a = {
            let mut l = Vec::new();
            for &t in &toks {
                l = seq.forward(t).unwrap();
            }
            l
        };
        let b = bat.forward_batch(&toks).unwrap();
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        for i in 0..a.len() {
            let d = (a[i] - b[i]).abs();
            if d > worst {
                worst = d;
            }
        }
        let top = |v: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&i, &j| v[j].partial_cmp(&v[i]).unwrap());
            idx[..3].to_vec()
        };
        let maxabs = a.iter().chain(b.iter()).fold(0f32, |m, v| m.max(v.abs()));
        let mut rel = 0f32;
        for i in 0..a.len() {
            rel = rel.max((a[i] - b[i]).abs() / a[i].abs().max(1.0));
        }
        eprintln!("DBG worst logit diff={worst} rel={rel} maxabs={maxabs} top seq={:?} top batch={:?}", top(&a), top(&b));
        assert!(worst == 0.0, "batched logits must be bitwise-identical to sequential with aligned attention/gemm algorithms: {worst}");
    }

    /// Production-config noise signature: with split-K decode attention and
    /// mmq tensor-core GEMM active (the shipping fast paths), batch prefill
    /// diverges from sequential by fp32 reduction-order noise. This test pins
    /// the signature bounds so a correctness regression in those kernels —
    /// as opposed to their by-design rounding difference — trips the suite:
    /// divergence stays small relative to logit scale, does not blow up with
    /// position, and never flips the greedy token.
    #[test]
    fn batch_prefill_noise_signature() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_pf = std::env::var("TENSORHIVE_NO_PREFILL_F16").ok();
        let saved_at = std::env::var("TENSORHIVE_ATTN").ok();
        std::env::set_var("TENSORHIVE_NO_PREFILL_F16", "1");
        std::env::set_var("TENSORHIVE_ATTN", "batch");
        struct EnvRestore(&'static str, Option<String>);
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                unsafe {
                    match &self.1 {
                        Some(v) => std::env::set_var(self.0, v),
                        None => std::env::remove_var(self.0),
                    }
                }
            }
        }
        let _r1 = EnvRestore("TENSORHIVE_NO_PREFILL_F16", saved_pf);
        let _r2 = EnvRestore("TENSORHIVE_ATTN", saved_at);
        let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
        if !path.exists() {
            return;
        }
        let dev = match crate::gpu::Device::parse("cuda") {
            Ok(d) => d,
            Err(_) => return,
        };
        let m1 = match crate::model::Model::open_device_shares(path, dev.clone(), 1.0, 0.82) {
            Ok(m) => m,
            Err(_) => return,
        };
        let m2 = match crate::model::Model::open_device_shares(path, dev, 1.0, 0.82) {
            Ok(m) => m,
            Err(_) => return,
        };
        let toks: Vec<u32> = m1.tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(12));
        let mut seq = Engine::new(m1, 256, false, 0).unwrap();
        let mut bat = Engine::new(m2, 256, false, 0).unwrap();
        seq.set_cuda_graph(false);
        bat.set_cuda_graph(false);
        let a = {
            let mut l = Vec::new();
            for &t in &toks {
                l = seq.forward(t).unwrap();
            }
            l
        };
        let b = bat.forward_batch(&toks).unwrap();
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        for i in 0..a.len() {
            worst = worst.max((a[i] - b[i]).abs());
        }
        let argmax = |v: &[f32]| -> usize {
            v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|x| x.0).unwrap()
        };
        let maxabs = a.iter().chain(b.iter()).fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("DBG noise-signature worst={worst} maxabs={maxabs} greedy seq={} batch={}", argmax(&a), argmax(&b));
        // Measured signature on RTX 5090/qwen2.5-coder-7b: worst ~0.19 at
        // maxabs ~14. Bounds below carry 2x headroom over measurement but
        // are an order of magnitude inside any real correctness break.
        assert!(worst < 0.5, "production noise signature exceeded: {worst}");
        assert!(worst / maxabs < 0.05, "relative noise signature exceeded: {worst}/{maxabs}");
        assert_eq!(argmax(&a), argmax(&b), "greedy token flipped by prefill noise");
    }

    /// Setting the cancel flag from the token callback must stop generation.
    #[test]
    fn cancel_flag_stops_generation() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
        if !path.exists() {
            return;
        }
        let dev = match crate::gpu::Device::parse("cuda") {
            Ok(d) => d,
            Err(_) => return,
        };
        let m = match crate::model::Model::open_device_shares(path, dev, 1.0, 0.82) {
            Ok(m) => m,
            Err(_) => return,
        };
        let mut eng = Engine::new(m, 128, false, 0).unwrap();
        eng.set_cuda_graph(false);
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut params = GenParams {
            max_tokens: 50,
            temperature: 0.0,
            cancel: Some(flag.clone()),
            ..Default::default()
        };
        params.stop.clear();
        let ids = eng.model.tok.encode("Hello");
        let f2 = flag.clone();
        let mut seen = 0usize;
        let stats = eng
            .generate(&ids, &params, |_, _| {
                seen += 1;
                if seen == 3 {
                    f2.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .unwrap();
        eprintln!("DBG cancelled after {} tokens (max 50)", stats.generated);
        assert!(stats.generated < 50, "generation ignored the cancel flag");
    }

    #[test]
    fn rmsnorm_scales_and_weights() {
        let x = [3.0, 4.0];
        let w = [1.0, 1.0];
        let y = rmsnorm(&x, &w, 0.0);
        // rms = sqrt((9+16)/2) = sqrt(12.5); y = x/rms
        let rms = (12.5f32).sqrt();
        assert!((y[0] - 3.0 / rms).abs() < 1e-5);
        assert!((y[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn rope_preserves_norm() {
        let hd = 8;
        let mut v: Vec<f32> = (0..hd).map(|i| i as f32 + 1.0).collect();
        rope(&mut v, 1, hd, 7, 10000.0);
        let n0: f32 = (1..=8).map(|i| (i as f32) * (i as f32)).sum();
        let n1: f32 = v.iter().map(|x| x * x).sum();
        assert!((n0 - n1).abs() < 1e-3);
    }

    #[test]
    fn workspace_trims_after_prefill_shape() {
        // prefill chunk of 512 rows followed by a 4-row decode batch
        assert!(should_trim_workspace(Some(512), 4, 4, 4));
        assert!(should_trim_workspace(Some(512), 1, 1, 1));
        // chunks of the same prefill keep the larger arena
        assert!(!should_trim_workspace(Some(512), 449, 4, 449));
        assert!(!should_trim_workspace(Some(512), 300, 4, 300));
        // a decode-sized call reuses small capacity
        assert!(!should_trim_workspace(Some(4), 4, 4, 4));
        assert!(!should_trim_workspace(None, 4, 4, 4));
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0, 2.0, 3.0];
        softmax(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    /// Timing probe: batched decode step cost for batch 1/2/4 on the 7B.
    #[test]
    #[ignore]
    fn mixed_decode_timing_probe() {
        let _gpu = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = std::path::Path::new(r"D:\rust_projects\llm\data\models\qwen2.5-coder-7b-q4_k_m.gguf");
        if !path.exists() { return; }
        let dev = crate::gpu::Device::parse("cuda").unwrap();
        let model = std::sync::Arc::new(crate::model::Model::open_device_shares(path, dev, 1.0, 0.82).unwrap());
        let mut eng = Engine::new_batched(model.clone(), 256, 4, false, 0).unwrap();
        if std::env::var("TENSORHIVE_PROBE_F16").is_ok() { eng.set_prefer_f16(true); }
        let ids = model.tok.encode("The capital of France is");
        for batch in [1usize, 2, 4] {
            let mut seqs: Vec<SeqKv> = Vec::new();
            for _ in 0..batch {
                let mut k = eng.alloc_seq();
                eng.grow_seq(&mut k, ids.len() + 32).unwrap();
                let _ = eng.prefill_seq(&mut k, &ids).unwrap();
                seqs.push(k);
            }
            let step = |eng: &mut Engine, seqs: &mut Vec<SeqKv>| {
                let rows: Vec<BatchRow> = seqs.iter()
                    .map(|k| BatchRow { token: 100, pos: k.len, table: &k.table })
                    .collect();
                let lr: Vec<usize> = (0..batch).collect();
                let _ = eng.forward_mixed(&rows, &lr).unwrap();
                for k in seqs.iter_mut() { k.len += 1; }
            };
            for _ in 0..6 { step(&mut eng, &mut seqs); }
            let t0 = std::time::Instant::now();
            for _ in 0..30 { step(&mut eng, &mut seqs); }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 30.0;
            eprintln!("DBG mixed batch={batch}: {ms:.2} ms/step ({:.1} tok/s)", batch as f64 * 1000.0 / ms);
            for mut k in seqs { eng.free_seq(&mut k); }
        }
        drop(eng);
        // Interleaved batch scaling: one engine per batch size, stepped in
        // round-robin so thermal state hits every batch size equally.
        {
            let mut engines: Vec<(usize, Engine, Vec<SeqKv>)> = Vec::new();
            for &batch in &[1usize, 2, 4] {
                let mut e = Engine::new_batched(model.clone(), 256, 4, false, 0).unwrap();
                let mut seqs: Vec<SeqKv> = Vec::new();
                for _ in 0..batch {
                    let mut k = e.alloc_seq();
                    e.grow_seq(&mut k, ids.len() + 64).unwrap();
                    let _ = e.prefill_seq(&mut k, &ids).unwrap();
                    seqs.push(k);
                }
                // warm: trigger capture
                for _ in 0..5 {
                    let rows: Vec<BatchRow> = seqs.iter().map(|k| BatchRow { token: 100, pos: k.len, table: &k.table }).collect();
                    let lr: Vec<usize> = (0..batch).collect();
                    let _ = e.forward_mixed(&rows, &lr).unwrap();
                    for k in seqs.iter_mut() { k.len += 1; }
                }
                engines.push((batch, e, seqs));
            }
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); engines.len()];
            for _round in 0..12 {
                for (ei, (batch, e, seqs)) in engines.iter_mut().enumerate() {
                    let t0 = std::time::Instant::now();
                    let rows: Vec<BatchRow> = seqs.iter().map(|k| BatchRow { token: 100, pos: k.len, table: &k.table }).collect();
                    let lr: Vec<usize> = (0..*batch).collect();
                    let _ = e.forward_mixed(&rows, &lr).unwrap();
                    for k in seqs.iter_mut() { k.len += 1; }
                    times[ei].push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for (ei, (batch, _, _)) in engines.iter().enumerate() {
                let mut v = times[ei].clone();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = v[v.len() / 2];
                eprintln!("DBG interleaved batch={batch}: p50 {med:.2} ms/step min {:.2} ({:.1} tok/s)", v[0], *batch as f64 * 1000.0 / med);
            }
            // fused-vs-unfused: separate engines, because the kernels are
            // baked into each engine's captured graph at warmup time.
            let mut pair: Vec<Engine> = Vec::new();
            let mut pair_seqs: Vec<Vec<SeqKv>> = Vec::new();
            for fused in [true, false] {
                if fused { unsafe { std::env::remove_var("TENSORHIVE_NO_FUSED_FFN") }; }
                else { unsafe { std::env::set_var("TENSORHIVE_NO_FUSED_FFN", "1") }; }
                let mut e = Engine::new_batched(model.clone(), 256, 4, false, 0).unwrap();
                let mut seqs: Vec<SeqKv> = Vec::new();
                for _ in 0..2usize {
                    let mut k = e.alloc_seq();
                    e.grow_seq(&mut k, ids.len() + 64).unwrap();
                    let _ = e.prefill_seq(&mut k, &ids).unwrap();
                    seqs.push(k);
                }
                for _ in 0..5 {
                    let rows: Vec<BatchRow> = seqs.iter().map(|k| BatchRow { token: 100, pos: k.len, table: &k.table }).collect();
                    let lr: Vec<usize> = (0..2).collect();
                    let _ = e.forward_mixed(&rows, &lr).unwrap();
                    for k in seqs.iter_mut() { k.len += 1; }
                }
                pair.push(e);
                pair_seqs.push(seqs);
            }
            unsafe { std::env::remove_var("TENSORHIVE_NO_FUSED_FFN") };
            let mut res: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
            for _round in 0..16 {
                for (pi, e) in pair.iter_mut().enumerate() {
                    let seqs = &mut pair_seqs[pi];
                    let t0 = std::time::Instant::now();
                    let rows: Vec<BatchRow> = seqs.iter().map(|k| BatchRow { token: 100, pos: k.len, table: &k.table }).collect();
                    let lr: Vec<usize> = (0..2).collect();
                    let _ = e.forward_mixed(&rows, &lr).unwrap();
                    for k in seqs.iter_mut() { k.len += 1; }
                    res[pi].push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for v in res.iter_mut() { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); }
            eprintln!("DBG fused-ab b2: fused p50 {:.2} min {:.2} | unfused p50 {:.2} min {:.2}",
                res[0][res[0].len()/2], res[0][0], res[1][res[1].len()/2], res[1][0]);
        }
        for graph in [false, true] {
            let mut eng = Engine::new_shared(model.clone(), 256, false, 0).unwrap();
            eng.set_cuda_graph(graph);
            let _ = eng.prefill_batched(&ids).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 { let _ = eng.forward(100).unwrap(); }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
            eprintln!("DBG single-seq graph={graph}: {ms:.2} ms/step");
        }
    }
}

#[cfg(test)]
pub fn rope_for_test(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32) {
    rope(v, heads, hd, pos, theta);
}

fn find_drafts(history: &[u32], n: usize, k: usize) -> Vec<u32> {
    if history.len() < n + 1 {
        return Vec::new();
    }
    let tail = &history[history.len() - n..];
    for start in (0..history.len() - n).rev() {
        if &history[start..start + n] == tail {
            let from = start + n;
            let to = (from + k).min(history.len());
            if to > from {
                return history[from..to].to_vec();
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod speculative_tests {
    use super::find_drafts;

    #[test]
    fn drafts_follow_last_ngram() {
        let h = [1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(find_drafts(&h, 3, 2), vec![4, 5]);
        assert_eq!(find_drafts(&h, 2, 2), vec![4, 5]);
        assert!(find_drafts(&[1, 2], 3, 2).is_empty());
    }
}
