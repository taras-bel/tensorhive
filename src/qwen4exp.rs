//! qwen4exp.rs — CPU reference forward for the qwen4exp hybrid architecture:
//! Gated DeltaNet linear attention on 3 of 4 layers, QSA sparse attention
//! with a lightning indexer every 4th, hyper-connection residual streams,
//! PLE n-gram hash embeddings and a shared-expert MoE.
//!
//! Semantics transcribed from llama.cpp src/models/qwen4exp.cpp (b13032+)
//! and cross-checked against Strata's FP64-oracle-verified kernel contracts
//! (docs/GDN_CONTRACT.md, kernels/{ple,qsa,mrope}.hpp). This module is the
//! correctness reference: fp32 activations, decode-step recursion, prefill
//! as a loop of decode steps. Speed work happens only after parity.

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

use crate::gguf::{Gguf, TensorInfo};
use crate::quant;

// ---------------------------------------------------------------------------
// config

#[derive(Clone, Debug)]
pub struct Q4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub eps: f32,
    pub vocab: usize,
    // GDN
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,   // head_v_dim * n_v_heads
    pub ssm_d_state: usize,   // head dim (128)
    pub ssm_dt_rank: usize,   // n_v_heads
    pub ssm_n_group: usize,   // n_k_heads
    // full attention (QSA)
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,      // attention key_length (256)
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub compress_ratio: usize,
    pub recurrent: Vec<bool>,
    // MoE
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ff_exp: usize,
    pub ff_shexp: usize,
    // rope: partial neox rotary, rope_dim of head_dim, unscaled
    pub rope_dim: usize,
    pub rope_base: f32,
    // PLE
    pub ple_layer: Option<usize>,
    pub ple_heads: usize,
    pub ple_head_dim: usize,
    pub ple_ngram: usize,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_eos: u32,
    pub ple_img: u32,
    pub ple_conv_kern: usize,
}

impl Q4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let need = |k: &str| -> Result<u64> {
            g.get_u64(k).ok_or_else(|| anyhow::anyhow!("missing metadata key {k}"))
        };
        let arr_u64 = |k: &str| -> Vec<u64> {
            g.get_array(k)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| {
                            v.as_u64().or(match v {
                                crate::gguf::MetaValue::Bool(b) => Some(*b as u64),
                                _ => None,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let n_layer = need("qwen4exp.block_count")? as usize;
        let recurrent_raw = arr_u64("qwen4exp.attention.recurrent_layers");
        let recurrent: Vec<bool> = if recurrent_raw.len() == n_layer {
            recurrent_raw.iter().map(|&v| v != 0).collect()
        } else {
            let interval = need("qwen4exp.full_attention_interval")? as usize;
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        };
        let compress_arr = arr_u64("qwen4exp.attention.compress_ratios");
        let compress_ratio = compress_arr.iter().copied().max().unwrap_or(0) as usize;
        let ple_layers = arr_u64("qwen4exp.ple.layers");
        let ngram = g.get_u64("qwen4exp.ple.ngram_size").unwrap_or(0) as usize;
        let heads_per = g.get_u64("qwen4exp.ple.heads_per_ngram").unwrap_or(0) as usize;
        let ple_heads = if ngram >= 2 { (ngram - 1) * heads_per } else { 0 };
        Ok(Self {
            n_layer,
            n_embd: need("qwen4exp.embedding_length")? as usize,
            hc: need("qwen4exp.hyper_connection.count")? as usize,
            hc_lr: need("qwen4exp.hyper_connection.low_rank")? as usize,
            eps: g.get_f32("qwen4exp.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            vocab: 0, // filled from the tensor shape
            ssm_d_conv: need("qwen4exp.ssm.conv_kernel")? as usize,
            ssm_d_inner: need("qwen4exp.ssm.inner_size")? as usize,
            ssm_d_state: need("qwen4exp.ssm.state_size")? as usize,
            ssm_dt_rank: need("qwen4exp.ssm.time_step_rank")? as usize,
            ssm_n_group: need("qwen4exp.ssm.group_count")? as usize,
            n_head: need("qwen4exp.attention.head_count")? as usize,
            n_head_kv: need("qwen4exp.attention.head_count_kv")? as usize,
            head_dim: need("qwen4exp.attention.key_length")? as usize,
            idx_heads: need("qwen4exp.attention.indexer.head_count")? as usize,
            idx_dim: need("qwen4exp.attention.indexer.key_length")? as usize,
            idx_top_k: need("qwen4exp.attention.indexer.top_k")? as usize,
            compress_ratio,
            recurrent,
            n_expert: need("qwen4exp.expert_count")? as usize,
            n_expert_used: need("qwen4exp.expert_used_count")? as usize,
            ff_exp: need("qwen4exp.expert_feed_forward_length")? as usize,
            ff_shexp: need("qwen4exp.expert_shared_feed_forward_length")? as usize,
            rope_dim: g.get_u64("qwen4exp.rope.dimension_count").unwrap_or(0) as usize,
            rope_base: g.get_f32("qwen4exp.rope.freq_base").unwrap_or(10000.0),
            ple_layer: ple_layers.first().map(|&v| v as usize),
            ple_heads,
            ple_head_dim: g.get_u64("qwen4exp.embedding_length_per_layer_input").unwrap_or(0) as usize,
            ple_ngram: ngram,
            ple_mult: arr_u64("qwen4exp.ple.layer_multipliers"),
            ple_off: arr_u64("qwen4exp.ple.head_offsets"),
            ple_vocab: arr_u64("qwen4exp.ple.head_vocab_sizes"),
            ple_eos: g.get_u64("qwen4exp.ple.eos_token_id").unwrap_or(0) as u32,
            ple_img: g.get_u64("qwen4exp.ple.image_token_id").unwrap_or(0) as u32,
            ple_conv_kern: g.get_u64("qwen4exp.ple.conv_kernel").unwrap_or(0) as usize,
        })
    }
}

// ---------------------------------------------------------------------------
// weight access

pub struct Weights {
    g: Gguf,
    cuda: Option<Arc<crate::cuda::Cuda>>,
}

impl Weights {
    fn t(&self, name: &str) -> Result<&TensorInfo> {
        self.g.tensor(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))
    }

    /// y = W x for a 2D weight stored [in, out] ggml-style (in fastest).
    /// Uses the integer-activation kernels for the types that have them
    /// (same production paths as the classic engine); TENSORHIVE_Q4_FLOAT=1
    /// forces the fp32 dequant reference path for cross-checking.
    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        if x.len() != cols {
            bail!("{name}: input {} expected {cols}", x.len());
        }
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        // GPU dense path: weights become VRAM-resident on first use (keyed by
        // tensor name); per-call cost is activation upload + gemv + download.
        // Small matrices stay on the CPU — the launch/sync overhead dominates
        // below a megabyte or two of weight traffic.
        let gpu_min: usize = std::env::var("TENSORHIVE_Q4_GPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20);
        if std::env::var_os("TENSORHIVE_Q4_NOGPU").is_none() && rows * rb >= gpu_min {
            if let Some(cu) = &self.cuda {
                if let Some(y) = cu.matvec(name, rows, cols, t.dtype, data, x) {
                    return Ok(y);
                }
            }
        }
        let bs = quant::block_size(t.dtype).unwrap_or(1).max(1);
        let dtype = t.dtype;
        let int_act = if quant::has_int_path(dtype)
            && x.len() % 32 == 0
            && std::env::var_os("TENSORHIVE_Q4_FLOAT").is_none()
        {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        (0..rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(dtype, row, act),
                        None => quant::dot_buf(dtype, row, x, buf),
                    }
                },
            )
            .collect::<Result<Vec<f32>>>()
            .map_err(|e| anyhow::anyhow!("{name}: {e}"))
    }

    /// One vector row (1D tensor) as f32 — norms, biases, ssm_a.
    pub fn vec_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.t(name)?;
        self.g.tensor_f32(t)
    }

    /// Dequantize row `row` of a 2D tensor into out (cols values).
    pub fn row_f32(&self, t: &TensorInfo, row: usize, out: &mut [f32]) -> Result<()> {
        let cols = t.dims[0] as usize;
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.g.tensor_bytes(t)?;
        quant::dequant(t.dtype, &data[row * rb..(row + 1) * rb], out)
    }

}

// ---------------------------------------------------------------------------
// small math helpers

fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

fn dc_const(cfg: &Q4Config) -> usize {
    cfg.ssm_d_conv
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        (1.0 + v.exp()).ln()
    }
}

fn softmax(v: &mut [f32]) {
    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - mx).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

/// ggml NEOX partial rotary: rotate pairs (i, i + n_rot/2) of the first
/// n_rot dims by pos * base^(-2i/n_rot); the rest passes through.
/// Text positions are equal across mrope sections, so IMROPE degenerates
/// to exactly this (confirmed by Strata's mrope.hpp).
fn rope_neox_partial(head: &mut [f32], pos: usize, n_rot: usize, base: f32) {
    if n_rot == 0 {
        return;
    }
    let half = n_rot / 2;
    for i in 0..half {
        let freq = base.powf(-2.0 * i as f32 / n_rot as f32);
        let ang = pos as f32 * freq;
        let (c, s) = (ang.cos(), ang.sin());
        let a = head[i];
        let b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// per-sequence state

// diagnostic event pool for the per-layer GPU span decomposition
struct EvtSync(*mut std::ffi::c_void);
unsafe impl Send for EvtSync {}
unsafe impl Sync for EvtSync {}
static LAYER_EVTS: std::sync::OnceLock<std::sync::Mutex<Vec<EvtSync>>> = std::sync::OnceLock::new();


/// Prompt-end rewind checkpoint: host copies of the device recurrent state
/// plus attention bookkeeping lengths, captured when prefill finishes.
/// `prompt_bytes`/`prompt_tokens` are filled in by the serve driver — the
/// engine only owns the state snapshot itself.
pub struct PromptCkpt {
    pub gdn_state: Vec<(usize, Vec<f32>)>,
    pub gdn_hist: Vec<(usize, Vec<f32>)>,
    // Host-side GDN mirrors (T1-06): the host fallback paths step these
    // rather than the device copies, so a rewind must restore them too —
    // otherwise the first host excursion after a restore continues from
    // post-generation state.
    pub host_gdn_state: Vec<Vec<f32>>,
    pub host_gdn_conv: Vec<Vec<f32>>,
    pub ple_convst: Option<Vec<f32>>,
    pub ple_dev_steps: u64,
    pub ple_host_steps: u64,
    pub ple_dev_seeded: bool,
    pub ple_conv: Vec<f32>,
    pub kv_len: Vec<usize>,
    pub pos: usize,
    pub prompt_bytes: usize,
    pub prompt_tokens: usize,
}

pub struct Q4State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    // QSA layers (allocated per layer, used only on attention layers):
    kv_k: Vec<Vec<f32>>,   // flat per layer: position-major [pos][n_kv*head_dim]
    kv_v: Vec<Vec<f32>>,
    kv_len: Vec<usize>,
    idx_raw: Vec<Vec<f32>>,  // [pos][idx_dim] raw unroped indexer keys
    idx_pooled: Vec<Vec<Option<Vec<f32>>>>, // per layer per completed block
    // GDN layers: recurrent state and conv history
    gdn_state: Vec<Vec<f32>>, // per layer [n_v_heads][hd*hd], s[j*hd+i] = S[i][j]
    gdn_conv: Vec<Vec<f32>>,  // per layer [channels][d_conv-1] raw qkv history
    // PLE conv history (normalized rows): [hc_dim][hist]
    ple_conv: Vec<f32>,
    // PLE phase-keeping across host/device implementations: the host count
    // advances in ple_step, the device count in the device chain. The device
    // conv state must be reseeded from the host history whenever it falls
    // behind — prefill always runs the host path, so the first decode token
    // is the canonical reseed point, but mid-session host excursions are
    // covered by the same rule. Per-session: a new session restarts both at
    // zero and the >= comparison seeds the (engine-global) device buffers.
    ple_host_steps: u64,
    ple_dev_steps: u64,
    ple_dev_seeded: bool,
    /// speculative-verify per-position PLE conv snapshots (host state),
    /// populated inside forward_dev_win when a PLE layer runs — slot p is
    /// the state BEFORE position p was stepped, i.e. of prefix length p
    pub ple_snap: Vec<Vec<f32>>,
    pub ple_snap_steps: Vec<u64>,
}

impl Q4State {
    pub fn new(cfg: &Q4Config) -> Self {
        let n = cfg.n_layer;
        let hd = cfg.ssm_d_state;
        let nvh = cfg.ssm_dt_rank;
        let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_inner;
        let hist = (cfg.ple_conv_kern.max(1) - 1) * cfg.ple_ngram.max(1);
        Self {
            pos: 0,
            tokens: Vec::new(),
            kv_k: vec![Vec::new(); n],
            kv_v: vec![Vec::new(); n],
            kv_len: vec![0; n],
            idx_raw: vec![Vec::new(); n],
            idx_pooled: vec![Vec::new(); n],
            gdn_state: vec![vec![0.0; nvh * hd * hd]; n],
            gdn_conv: vec![vec![0.0; conv_ch * (cfg.ssm_d_conv - 1)]; n],
            ple_conv: vec![0.0; cfg.n_embd * cfg.hc * hist],
            ple_host_steps: 0,
            ple_dev_steps: 0,
            ple_dev_seeded: false,
            ple_snap: Vec::new(),
            ple_snap_steps: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// engine

// ---------------------------------------------------------------------------
// VRAM expert cache: per-(layer, expert) weight triples with LRU eviction.
// Experts dominate the model size (~20 GB) but their decode traffic is what
// the CPU memory system cannot feed; a VRAM-resident expert is processed at
// device bandwidth. Managed independently of the dense tensor cache so that
// eviction policy is under our control.

struct ExpEnt {
    gate: *mut std::ffi::c_void,
    up: *mut std::ffi::c_void,
    down: *mut std::ffi::c_void,
    glen: usize,
    ulen: usize,
    dlen: usize,
    bytes: usize,
    hot: bool,
}

/// Upload completion classification for the expert-cache flags. The wire
/// format stays a raw AtomicU8 (workers write it, the copy engine never
/// writes anything but the pinned sequence), but every consumer must
/// classify through this one function: before the T1-01 fix the harvest in
/// `ensure` treated `!= 0` as ready and the mirror treated `!= 0` as
/// publishable, so a FAILED upload (2) was served as valid VRAM forever.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UploadState {
    /// Copy still in flight (or the pinned sequence has not folded yet).
    Pending,
    /// Copy landed; the VRAM triple is valid and publishable.
    Ready,
    /// Upload failed partway: the VRAM content is corrupt and must never be
    /// served or mirrored. The entry is owed cleanup and the expert a retry
    /// budget before permanent host-zcopy demotion.
    Failed,
}

/// Host-state truncation core (T1-06), free of the engine so tests can run
/// it on synthetic state. See the method wrapper for the full contract.
fn truncate_host_state_impl(cfg: &Q4Config, st: &mut Q4State, pos: usize) {
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let idx_dim = cfg.idx_dim;
    let ratio = cfg.compress_ratio;
    for l in 0..cfg.n_layer {
        if cfg.recurrent.get(l).copied().unwrap_or(false) {
            continue;
        }
        if l >= st.kv_k.len() {
            break;
        }
        st.kv_k[l].truncate(pos * nkv * hd);
        st.kv_v[l].truncate(pos * nkv * hd);
        st.idx_raw[l].truncate(pos * idx_dim);
        if ratio > 0 {
            // Blocks fully below pos keep their pooled entry; the block
            // straddling pos is recomputed when re-appended positions
            // complete it again.
            st.idx_pooled[l].truncate(pos / ratio);
        } else {
            st.idx_pooled[l].clear();
        }
        st.kv_len[l] = pos;
    }
}

/// Route-table invariant (T1-02): a zero-miss resolution is only sound when
/// every consumed pointer is non-null — the GEMV phase dereferences the table
/// unconditionally, so a null entry means device-address-0 access and a dead
/// CUDA context. The shared-expert triple is part of the contract: it is
/// copied into the table without a miss check by design (the doorbell
/// protocol covers ranked experts only), which is why shared experts are
/// permanently pinned in the cache.
fn route_table_shared_invariant(triple: &[u64]) -> bool {
    triple.len() == 3 && triple[0] != 0 && triple[1] != 0 && triple[2] != 0
}

/// Full-table variant: nmiss == 0 implies every ranked triple and the shared
/// triple are non-null. `triples` is the flat per-expert mirror content
/// (3 u64 per expert, shared expert triple included as the last entry).
fn route_table_zero_miss_invariant(triples: &[u64], nmiss: usize) -> bool {
    if nmiss != 0 {
        return true;
    }
    triples.chunks_exact(3).all(|t| route_table_shared_invariant(t))
}

fn classify_upload(flag: u8) -> UploadState {
    match flag {
        0 => UploadState::Pending,
        1 => UploadState::Ready,
        _ => UploadState::Failed,
    }
}

/// After this many failed upload attempts the expert is demoted to the
/// host-zcopy path for the rest of the process: a persistently failing
/// upload (corrupt shard region, chronic allocation failure) must not burn
/// a DMA round trip per token forever, and the zcopy fallback keeps the
/// output correct, merely slower.
const MAX_UPLOAD_FAILURES: u8 = 3;

/// A cache miss is serviced by a background worker: the main thread reserves
/// device memory and keeps launching hit chains while the worker performs
/// the blocking host-to-device copies. The flag flips to 1 when the copy is
/// complete; the chain spins on it before first use. Because the copies are
/// synchronous cudaMemcpy calls, a flipped flag means the bytes are fully
/// landed — stream ordering against later launches is then trivially safe.
/// Real-routing popularity counters: (layer, expert) visit counts, indexed
/// layer-major. Written only where the router output is authoritative (never
/// by speculative prefetches), dumpable for offline skew analysis.
// per-layer pinned staging slots for the expert indirection table: the
// resolution writes the table here with a plain memcpy and the captured
// expert graph copies it to the device buffer with its first node
// (tab_copy), so no memcpy submission ever happens in the resolution
// window. Reuse safety: the host syncs every layer, the GPU cannot lag a
// full token behind, so a slot is never rewritten while still being read.
pub static PIN_TAB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
// Table slots are 512 bytes even though the device table itself is 252:
// [252] is the release sequence and [256] the target/control sequence used
// by the prelaunched gated chain. Ordinary ungated chains never touch them.
const PIN_TAB_STRIDE: usize = 512;
const PIN_TAB_RELEASE_OFF: usize = 252;
const PIN_TAB_CONTROL_OFF: usize = 256;
static PIN_TAB_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

// If resolution fails after a gated chain was already submitted, the gate must
// still be released during unwind/early return: otherwise teardown can wait
// forever behind it. The abort table is all-zero; the expert kernels treat
// null weight pointers as zero-output rows, so the already-launched chain
// retires harmlessly and the caller's ordinary error path decides what to do.
struct PrelaunchAbort {
    slot: *mut u8,
    seq: u32,
    armed: bool,
}
impl Drop for PrelaunchAbort {
    fn drop(&mut self) {
        if self.armed {
            unsafe {
                std::ptr::write_bytes(self.slot, 0, 252);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                std::ptr::write_volatile(self.slot.add(PIN_TAB_RELEASE_OFF) as *mut u32, self.seq);
            }
        }
    }
}

/// MoRE lookahead prediction slab: 4 parity slots x 260 f32 of router logits
/// for the next layer, written by a gemv against the current input state
/// while the layer chain executes. Cosine similarity of adjacent-layer
/// residual streams (~0.91 CKA in the strata measurements) makes the routing
/// predictable one layer ahead without any trained predictor.
pub static PIN_MORE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static MORE_TOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MORE_PRED: std::sync::OnceLock<std::sync::Mutex<Vec<Vec<usize>>>> = std::sync::OnceLock::new();
pub static INLINE_ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static INLINE_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// outstanding speculative-upload bytes (queued in tx_spec plus in-service at
/// workers). The copy engine is serial hardware: an unbounded speculative
/// backlog makes every demand copy wait behind it (the burst wedge). Pacing
/// speculative submissions by this depth bounds the demand-miss FIFO delay
/// while still warming at full engine speed whenever demand is idle.
pub static SPEC_INFLIGHT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// (pos << 8) | layer of the last launched lookahead gemv — the consumption
/// site lives in a different function scope than the launch
pub static MORE_LAUNCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MORE_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub static SPEC_TOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SPEC_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SPEC_EXACT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SPEC_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static POP_COUNT: [std::sync::atomic::AtomicU32; 64 * 512] = {
    #[allow(clippy::declare_interior_mutable_const)]
    const Z: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    [Z; 64 * 512]
};

fn multi_dbg(reason: &str) {
    if std::env::var_os("TENSORHIVE_Q4_MULTIDBG").is_some() {
        eprintln!("[multi-none] {reason}");
    }
}

fn gate_t_dbg(l: usize) -> String {
    format!("l{l}")
}

pub struct ExpVram {
    cu: Arc<crate::cuda::Cuda>,
    shard_files: Vec<std::sync::Arc<std::fs::File>>,
    map: std::collections::HashMap<(usize, usize), ExpEnt>,
    pending: std::collections::HashMap<(usize, usize), std::sync::Arc<std::sync::atomic::AtomicU8>>,
    /// Per-key count of failed upload attempts. Reaching MAX_UPLOAD_FAILURES
    /// demotes the expert to permanent host-zcopy service for the process;
    /// a successful upload resets the count. Entries are only written for
    /// keys that failed at least once, so the common path costs nothing.
    fails: std::collections::HashMap<(usize, usize), u8>,
    lru: std::collections::VecDeque<(usize, usize)>,
    used: usize,
    budget: usize,
    /// popularity-pinned entries never evict: the routing head is so skewed
    /// (top-120/256 per layer covers ~98% of decode mass) that a quasi-static
    /// resident set beats any dynamic policy, and a stable resident set keeps
    /// the devres indirection mirror valid indefinitely.
    pin_set: std::collections::HashSet<(usize, usize)>,
    pub hits: usize,
    pub misses: usize,
    tx: std::sync::mpsc::Sender<UploadJob>,
    /// speculative/prewarm uploads: workers service the demand channel first,
    /// so prefetch traffic can never delay a miss on the critical path
    tx_spec: std::sync::mpsc::Sender<UploadJob>,
    /// device-side upload completion semaphores: one u32 per (layer, expert)
    /// slot, monotonic sequence numbers written by the copy stream after the
    /// DMA lands; the compute stream waits on them in-stream (GEQ) so the
    /// host never spins. Initialized to 1; sequence numbers start at 2.
    flagbuf: u64,
    seq_ctr: u32,
    pending_seq: std::collections::HashMap<(usize, usize), u32>,
    /// Inline zero-copy fast path: the resolution thread enqueues the DMA
    /// copies itself instead of handing the job to a worker — measured
    /// discovery-to-completion drops from ~750us (400us thread wakeup +
    /// 350us service) to ~100-150us, which is the whole miss bubble in the
    /// expert chain. Completion lands in PINNED HOST memory written by the
    /// copy engine in-stream after the copies (cuStreamWriteValue32 accepts
    /// pinned host addresses on this WDDM stack — pinflagprobe), so the host
    /// spin is a local-memory poll with no worker roundtrip at all.
    inline_stream: *mut std::ffi::c_void,
    pin_flags: usize, // host pinned slab, 64*257 u32 slots, init to 1
    pending_pin: std::collections::HashMap<(usize, usize), (usize, u32)>,
    /// Evicted blocks whose freeing is deferred until the GPU provably stops
    /// reading them: the event recorded on the compute stream at eviction
    /// time completes only after every kernel enqueued so far — including all
    /// potential readers — has finished. Avoids the full-device sync stall
    /// the exact-free design paid per eviction in the resolution hot path.
    deferred: std::collections::VecDeque<(*mut std::ffi::c_void, [*mut std::ffi::c_void; 3], [usize; 3])>,
    evts_idle: Vec<*mut std::ffi::c_void>,
    pub evictions: usize,
    pool: std::collections::HashMap<usize, Vec<*mut std::ffi::c_void>>,
    /// Devres mode forbids eviction outright: the device residency mirror
    /// cannot safely describe memory that may be reused while a deep token
    /// pipeline is in flight, and the boundary-eviction alternative measured
    /// negative (2026-07-28 ABBA: churn re-misses exceeded placement gains —
    /// the residual miss count is structural, not placement). The cache is
    /// backed by one process-lifetime bump slab allocated at startup, so
    /// cache admission never calls cudaMalloc with a spinning doorbell on
    /// the compute stream.
    no_evict: bool,
    slab: Option<crate::cuda::DevBuf>,
    slab_off: usize,
}

/// Parallel staged-read pool: the per-miss latency budget is dominated by
/// the serial file reads (~60-80us of the ~120us), and the piece-parallel
/// experiment proved that spreading the DMA submits across workers costs
/// more in serialization rounds than parallel reads gain. This pool keeps
/// the expert-granular DMA batching exactly as it is — one worker, three
/// back-to-back submits, one drain — but the three piece reads fan out to
/// helper threads so the read stage costs the largest piece instead of the
/// sum. Reads are page-cache memcpys: they parallelize across cores trivially.
struct ReadTask {
    fpos: (i32, u64),
    src: *const u8,
    dst: *mut u8,
    len: usize,
    bit: u8,
    done: std::sync::Arc<std::sync::atomic::AtomicU8>,
}
unsafe impl Send for ReadTask {}

struct ReadPool {
    tx: std::sync::mpsc::Sender<ReadTask>,
}

impl ReadPool {
    fn spawn(shard_files: Vec<std::sync::Arc<std::fs::File>>) -> std::sync::Arc<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<ReadTask>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let nreaders: usize = crate::autotune::pick(
            "TENSORHIVE_Q4_READERS",
            crate::autotune::tuned().read_workers,
            6,
        );
        for _ in 0..nreaders {
            let rx = rx.clone();
            let files = shard_files.clone();
            std::thread::spawn(move || {
                while let Ok(t) = rx.lock().unwrap().recv() {
                    unsafe {
                        let mut ok = false;
                        if t.fpos.0 >= 0 {
                            if let Some(f) = files.get(t.fpos.0 as usize) {
                                let dstd = std::slice::from_raw_parts_mut(t.dst, t.len);
                                ok = crate::posread::read_full_at(f, dstd, t.fpos.1).is_ok();
                            }
                        }
                        if !ok {
                            std::ptr::copy_nonoverlapping(t.src, t.dst, t.len);
                        }
                        t.done.fetch_or(1 << t.bit, std::sync::atomic::Ordering::Release);
                    }
                }
            });
        }
        std::sync::Arc::new(Self { tx })
    }

    fn post(&self, t: ReadTask) -> bool {
        self.tx.send(t).is_ok()
    }
}

struct UploadJob {
    flag_addr: u64,
    seq: u32,
    gate: *const u8,
    gate_len: usize,
    up: *const u8,
    up_len: usize,
    down: *const u8,
    down_len: usize,
    // per-piece (shard, absolute file offset); shard < 0 means "no direct
    // read -- fall back to the mmap memcpy path"
    fpos: [(i32, u64); 3],
    // per-piece (dtype, cols): pieces whose dtype lacks a device kernel are
    // requantized to Q8_0 inside the worker before the upload
    spec: [(u32, usize); 3],
    dst_g: *mut std::ffi::c_void,
    dst_u: *mut std::ffi::c_void,
    dst_d: *mut std::ffi::c_void,
    cu: Arc<crate::cuda::Cuda>,
    flag: std::sync::Arc<std::sync::atomic::AtomicU8>,
    enq: std::time::Instant,
    // speculative-depth accounting: nonzero only for tx_spec jobs — the worker
    // subtracts this from SPEC_INFLIGHT_BYTES on completion
    spec_bytes: u64,
}

/// Length a piece occupies in VRAM after the upload-time conversion.
fn conv_len(dtype: u32, src_len: usize, cols: usize) -> usize {
    if quant::needs_q8_requant(dtype) {
        let Ok(row_src) = quant::nbytes(dtype, cols) else {
            return src_len;
        };
        let rows = src_len / row_src;
        rows * (cols / 32 * 34)
    } else {
        src_len
    }
}

pub static WRK_CONV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WRK_STAGE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WRK_HTOD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WRK_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WRK_QUEUE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WRK_SVC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Upload one piece, converting to Q8_0 first when the dtype needs it.
/// Staged through the worker's pinned slot when the piece fits.
unsafe fn upload_piece(
    cu: &crate::cuda::Cuda,
    src: *const u8,
    src_len: usize,
    dtype: u32,
    cols: usize,
    dst: *mut std::ffi::c_void,
    slot: *mut u8,
    slot_len: usize,
    fpos: (i32, u64),
    shard_files: &[std::sync::Arc<std::fs::File>],
    copystream: *mut std::ffi::c_void,
) -> bool {
    let bytes = std::slice::from_raw_parts(src, src_len);
    let owned;
    let (eff, eff_len) = if quant::needs_q8_requant(dtype) {
        let tc = std::time::Instant::now();
        match quant::requant_to_q8_0(dtype, bytes, cols) {
            Ok(v) => {
                owned = v;
                WRK_CONV_NS.fetch_add(tc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                (owned.as_ptr(), owned.len())
            }
            Err(_) => return false,
        }
    } else {
        (src, src_len)
    };
    let hptr = if !slot.is_null() && eff_len <= slot_len {
        let ts = std::time::Instant::now();
        // Direct positioned read: sequential big-chunk file reads run at
        // several times the demand-paged mmap fault rate on cold pages, and
        // land warm bytes at memcpy speed — strictly better than the copy.
        let mut direct = false;
        if fpos.0 >= 0 && !quant::needs_q8_requant(dtype) {
            if let Some(f) = shard_files.get(fpos.0 as usize) {
                let dst = std::slice::from_raw_parts_mut(slot, eff_len);
                if crate::posread::read_full_at(f, dst, fpos.1).is_ok() {
                    direct = true;
                }
            }
        }
        if !direct {
            std::ptr::copy_nonoverlapping(eff, slot, eff_len);
        }
        WRK_STAGE_NS.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        slot as *const u8
    } else {
        eff
    };
    let th = std::time::Instant::now();
    // Never use synchronous cudaMemcpy in the miss path: it can queue behind
    // the compute stream's spinning doorbell while the watcher waits for this
    // very upload — a circular wait. The worker's private copy stream is
    // independent; draining only that stream preserves the same completion
    // guarantee without coupling to compute-stream state.
    let ok = if !copystream.is_null() {
        if let Some(memcpy_async) = cu.memcpy_async_fn() {
            let rc = memcpy_async(dst, hptr as *const std::ffi::c_void, eff_len, 1, copystream);
            rc == 0 && cu.sync_stream(copystream)
        } else {
            false
        }
    } else {
        cu.upload_bytes_raw(dst, unsafe { std::slice::from_raw_parts(hptr, eff_len) })
    };
    WRK_HTOD_NS.fetch_add(th.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    ok
}
/// Upload one expert as a pipeline: stage each piece into its own region of
/// the pinned slot (positioned file read or memcpy), hand it to the copy
/// engine with an async memcpy on the worker's private stream, and only then
/// start reading the next piece — the disk read of piece N+1 overlaps the DMA
/// of piece N. The completion flag is set only after the worker stream is
/// fully drained, which keeps the exact same memory-visibility guarantee the
/// old synchronous copies provided. Falls back to synchronous copies per
/// piece whenever pipelining is impossible (conversion, oversized, no stream).
unsafe fn upload_expert_pipelined(
    j: &UploadJob,
    slot: *mut u8,
    slot_len: usize,
    copystream: *mut std::ffi::c_void,
    shard_files: &[std::sync::Arc<std::fs::File>],
    pool: &ReadPool,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let cu = &j.cu;
    let pieces: [(*const u8, usize, (u32, usize), *mut std::ffi::c_void, (i32, u64)); 3] = [
        (j.gate, j.gate_len, j.spec[0], j.dst_g, j.fpos[0]),
        (j.up, j.up_len, j.spec[1], j.dst_u, j.fpos[1]),
        (j.down, j.down_len, j.spec[2], j.dst_d, j.fpos[2]),
    ];
    // Fast path preconditions: no conversions anywhere (their host-side
    // scratch is pageable and shared), everything fits in the slot, the copy
    // stream exists and async memcpys are available. The three pieces stage
    // into DISJOINT slot regions so the DMA of piece N overlaps the file
    // read of piece N+1, and a single drain at the end batches the DMA
    // submissions -- piece-granular jobs with per-piece syncs measured
    // 2.5x WORSE (spin 15.6 vs 6ms): 24 unbatched submits per layer lose
    // more to WDDM submission overhead than parallel reads gain.
    let conv_free = pieces.iter().all(|p| !quant::needs_q8_requant(p.2 .0));
    let total: usize = pieces.iter().map(|p| p.1).sum();
    if conv_free && !slot.is_null() && total <= slot_len && !copystream.is_null() {
        if let Some(memcpy_async) = cu.memcpy_async_fn() {
            // Zero-copy fast path (strata host-slab architecture): every
            // piece lives in dma-registered RAM, so the copy engine streams
            // straight out of memory -- no file read, no staging memcpy.
            // ~90us of DMA per expert replaces 500-700us of staged reads.
            if conv_free && !copystream.is_null() && std::env::var_os("TENSORHIVE_Q4_NOZCOPY").is_none() {
                let mut zc: [usize; 3] = [0; 3];
                let mut zc_ok = conv_free;
                for (i, p) in pieces.iter().enumerate() {
                    let (shard, off) = p.4;
                    zc_ok = zc_ok && shard == 0 && match arena_translate(off, p.1) {
                        Some((ptr, true)) => { zc[i] = ptr; true }
                        _ => false,
                    };
                }
                if zc_ok {
                    let mut ok = true;
                    for (i, p) in pieces.iter().enumerate() {
                        let rc = memcpy_async(p.3, zc[i] as *const std::ffi::c_void, p.1, 1, copystream);
                        if rc != 0 { ok = false; break; }
                    }
                    if ok {
                        return cu.sync_stream(copystream);
                    }
                    cu.sync_stream(copystream);
                }
            }
            // Parallel-read fanout: post all three piece reads to the helper
            // pool, then issue each piece's DMA as soon as its read lands.
            // The submits stay back-to-back on this worker's own copy stream,
            // preserving the driver batching that piece-granular jobs lost.
            let done = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
            let mut off = 0usize;
            // measured NEUTRAL end-to-end (spin 11.52 vs 11.76 interleaved):
            // the ~9GB/s aggregate read ceiling is already saturated by the
            // upload workers, so intra-worker read parallelism adds nothing.
            // Kept opt-in for low-contention regimes.
            static NOPAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let nopar = *NOPAR.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_PARREAD").is_none());
            let mut posted = [false; 3];
            for (bit, (src, src_len, _spec, _dst, fpos)) in pieces.iter().enumerate() {
                let region = slot.add(off);
                posted[bit] = !nopar && pool.post(ReadTask {
                    fpos: *fpos,
                    src: *src,
                    dst: region,
                    len: *src_len,
                    bit: bit as u8,
                    done: done.clone(),
                });
                off += src_len;
            }
            let ts = std::time::Instant::now();
            let mut ok = true;
            let mut off = 0usize;
            for (bit, (src, src_len, _spec, dst, fpos)) in pieces.into_iter().enumerate() {
                let region = slot.add(off);
                if !posted[bit] {
                    // pool congested or absent: inline serial read, same behavior.
                    // Host slabs first: memory-bandwidth copies beat NVMe even
                    // when the slab is not dma-registered.
                    let mut direct = false;
                    if fpos.0 == 0 {
                        if let Some((aptr, _)) = arena_translate(fpos.1, src_len) {
                            std::ptr::copy_nonoverlapping(aptr as *const u8, region, src_len);
                            direct = true;
                        }
                    }
                    if !direct && fpos.0 >= 0 {
                        if let Some(f) = shard_files.get(fpos.0 as usize) {
                            let dstd = std::slice::from_raw_parts_mut(region, src_len);
                            if crate::posread::read_full_at(f, dstd, fpos.1).is_ok() {
                                direct = true;
                            }
                        }
                    }
                    if !direct {
                        std::ptr::copy_nonoverlapping(src, region, src_len);
                    }
                } else {
                    // wait for this piece's read to land; pieces complete
                    // roughly together, so the per-piece wait is usually
                    // already satisfied past the first
                    let mask = 1u8 << bit;
                    while done.load(std::sync::atomic::Ordering::Acquire) & mask == 0 {
                        std::hint::spin_loop();
                    }
                }
                let th = std::time::Instant::now();
                let rc = memcpy_async(
                    dst,
                    region as *const std::ffi::c_void,
                    src_len,
                    1, // cudaMemcpyHostToDevice
                    copystream,
                );
                WRK_HTOD_NS.fetch_add(th.elapsed().as_nanos() as u64, Relaxed);
                if rc != 0 {
                    if std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some() {
                        eprintln!("[worker] memcpy_async rc={rc} len={src_len}");
                    }
                    ok = false;
                    break;
                }
                off += src_len;
            }
            WRK_STAGE_NS.fetch_add(ts.elapsed().as_nanos() as u64, Relaxed);
            if ok {
                let th = std::time::Instant::now();
                let drained = cu.sync_stream(copystream);
                WRK_HTOD_NS.fetch_add(th.elapsed().as_nanos() as u64, Relaxed);
                if !drained && std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some() {
                    eprintln!("[worker] copystream drain failed");
                }
                return drained;
            }
            // A partial pipelined failure cannot be trusted: fall through to
            // the synchronous path which re-uploads every piece cleanly.
            cu.sync_stream(copystream);
        }
    }
    let base = slot;
    upload_piece(cu, j.gate, j.gate_len, j.spec[0].0, j.spec[0].1, j.dst_g, base, slot_len, j.fpos[0], shard_files, copystream)
        && upload_piece(cu, j.up, j.up_len, j.spec[1].0, j.spec[1].1, j.dst_u, base, slot_len, j.fpos[1], shard_files, copystream)
        && upload_piece(cu, j.down, j.down_len, j.spec[2].0, j.spec[2].1, j.dst_d, base, slot_len, j.fpos[2], shard_files, copystream)
}

unsafe impl Send for UploadJob {}

unsafe impl Send for ExpVram {}

impl ExpVram {
    fn new(cu: Arc<crate::cuda::Cuda>, shard_paths: Vec<std::path::PathBuf>) -> Self {
        let shard_files: Vec<std::sync::Arc<std::fs::File>> = shard_paths
            .iter()
            .filter_map(|p| std::fs::File::open(p).ok().map(std::sync::Arc::new))
            .collect();
        // Default: share the physical VRAM with the dense tensor cache, whose
        // footprint is exactly known for this architecture (~2.8 GB). The
        // unmanaged expert allocations must leave room for it plus the CUDA
        // context and display pressure; coordinate by construction here.
        let dynamic = cu
            .mem_free_total()
            .map(|(free, _)| {
                let reserve = 3600usize << 20; // dense weights + workspace + slack
                (free as usize).saturating_sub(reserve) / (1 << 20)
            })
            .unwrap_or(8000);
        let mut budget = std::env::var("TENSORHIVE_Q4_EXPCACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(dynamic)
            << 20;
        // Devres correctness/deadlock hardening: precommit the expert-cache
        // VRAM as one bump-allocated slab before any token starts. Runtime
        // cudaMalloc on WDDM can block behind a spinning doorbell kernel;
        // eviction is equally unsafe because the device mirror cannot retract
        // pointers already consumed by an in-flight graph. Opt out only for
        // controlled A/B experiments.
        let no_evict = std::env::var_os("TENSORHIVE_Q4_DEVRES").is_some();
        let mut slab = None;
        if no_evict && std::env::var_os("TENSORHIVE_Q4_NODEVRESSLAB").is_none() {
            // The logical budget intentionally leaves large headroom for
            // runtime growth, but prewarm stops at 85% occupancy by design.
            // Precommitting the whole budget therefore wastes gigabytes of
            // VRAM and pushes WDDM into paging on this 24GB part. Size the
            // slab to the prewarm working set by default; tail misses that
            // do not fit are serviced through devres scratch instead.
            let target = std::env::var("TENSORHIVE_Q4_DEVRESSLAB_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v << 20)
                .unwrap_or(budget * 85 / 100);
            let mut sz = target;
            for _ in 0..4 {
                if let Some(buf) = cu.alloc_raw_owned(sz) {
                    eprintln!("[qwen4exp] devres expert cache slab: {} MB precommitted (logical budget {} MB)", sz >> 20, budget >> 20);
                    slab = Some(buf);
                    break;
                }
                sz = sz.saturating_sub(512usize << 20);
                if sz == 0 {
                    break;
                }
            }
            if slab.is_none() {
                eprintln!("[qwen4exp] WARNING: devres expert slab allocation failed; falling back to runtime allocs");
            }
        }
        eprintln!(
            "[qwen4exp] VRAM expert cache budget {} MB (dynamic{})",
            budget >> 20,
            if std::env::var_os("TENSORHIVE_Q4_EXPCACHE_MB").is_some() { ", env override" } else { "" }
        );
        let (tx, rx) = std::sync::mpsc::channel::<UploadJob>();
        let (tx_spec, rx_spec) = std::sync::mpsc::channel::<UploadJob>();
        // several workers: pageable staged copies serialize poorly per thread,
        // and concurrent copies overlap through independent driver staging
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let rx_spec = std::sync::Arc::new(std::sync::Mutex::new(rx_spec));
        let nworkers: usize = crate::autotune::pick(
            "TENSORHIVE_Q4_WORKERS",
            crate::autotune::tuned().upload_workers,
            10,
        );
        let read_pool = ReadPool::spawn(shard_files.clone());
        for _ in 0..nworkers {
            let rx = rx.clone();
            let rx_spec = rx_spec.clone();
            let shard_files_w = shard_files.clone();
            let pool_w = read_pool.clone();
            std::thread::spawn(move || {
                // Per-worker pinned staging slot: pageable uploads run through
                // the driver bounce buffer at ~1.8 GB/s, while a host memcpy
                // into pinned memory plus a DMA copy lands the same bytes in
                // a fraction of the time. The slot holds all three pieces of
                // one expert in DISJOINT regions, so the DMA copy of piece N
                // overlaps the staged file read of piece N+1 — disk and PCIe
                // pipeline instead of serializing inside every expert.
                let mut slot: *mut std::ffi::c_void = std::ptr::null_mut();
                let mut slot_len = 0usize;
                let mut copystream: *mut std::ffi::c_void = std::ptr::null_mut();
                loop {
                    // demand first: a queued speculative prefetch must never
                    // delay a miss sitting on the decode critical path
                    // NOTE: the lock guards must drop before any re-lock --
                    // temporaries in an if-let chain live for the whole
                    // expression, and Mutex is not reentrant (deadlocked the
                    // pool once)
                    let j = {
                        let d = { rx.lock().unwrap().try_recv().ok() };
                        if d.is_some() {
                            d
                        } else {
                            let s = { rx_spec.lock().unwrap().try_recv().ok() };
                            if s.is_some() {
                                s
                            } else {
                                let w = rx.lock().unwrap()
                                    .recv_timeout(std::time::Duration::from_millis(2))
                                    .ok();
                                if w.is_some() {
                                    w
                                } else {
                                    rx_spec.lock().unwrap().try_recv().ok()
                                }
                            }
                        }
                    };
                    let Some(j) = j else { continue };
                unsafe {
                    WRK_QUEUE_NS.fetch_add(j.enq.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    let svc0 = std::time::Instant::now();
                    if slot.is_null() {
                        slot = j.cu.pinned_alloc(4 << 20);
                        slot_len = if slot.is_null() { 0 } else { 4 << 20 };
                        copystream = j.cu.create_stream().unwrap_or(std::ptr::null_mut());
                    }
                    let base = slot as *mut u8;
                    WRK_JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let ok = upload_expert_pipelined(&j, base, slot_len, copystream, &shard_files_w, &pool_w);
                    if ok && j.flag_addr != 0 && !copystream.is_null() {
                        // device-side completion semaphore: the compute stream
                        // waits on this in-stream, so the resolution never
                        // spins on the host. In-order after the DMA copies on
                        // the same stream — ordering is exact.
                        let _ = j.cu.stream_write_value32(copystream, j.flag_addr, j.seq);
                    }
                    WRK_SVC_NS.fetch_add(svc0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    if std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some() {
                        eprintln!("[worker] job svc={:.2}ms queue={:.2}ms ok={ok}",
                            svc0.elapsed().as_secs_f32() * 1000.0,
                            j.enq.elapsed().as_secs_f32() * 1000.0);
                    }
                    j.flag.store(if ok { 1 } else { 2 }, std::sync::atomic::Ordering::Release);
                    if j.spec_bytes != 0 {
                        // saturating subtract: accounting must never underflow
                        // even if a future path drops a job mid-channel
                        let mut cur = SPEC_INFLIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
                        loop {
                            let next = cur.saturating_sub(j.spec_bytes);
                            match SPEC_INFLIGHT_BYTES.compare_exchange_weak(cur, next, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed) {
                                Ok(_) => break,
                                Err(c) => cur = c,
                            }
                        }
                    }
                }
            }
            });
        }
        // device-side completion semaphores for the no-spin resolution path
        let flagbuf = {
            let nslot = 64 * 257usize;
            match cu.alloc_raw(nslot * 4) {
                Some(p) => {
                    let ones = vec![1u32; nslot];
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(ones.as_ptr() as *const u8, nslot * 4)
                    };
                    if cu.upload_bytes_raw(p, bytes) {
                        p as u64
                    } else {
                        0
                    }
                    // deliberately never freed — process-lifetime cache infra
                }
                None => 0,
            }
        };
        let (inline_stream, pin_flags) = {
            let st = cu.create_stream().unwrap_or(std::ptr::null_mut());
            let slab = cu.pinned_alloc(64 * 257 * 4);
            let pf = if slab.is_null() {
                0usize
            } else {
                unsafe {
                    std::ptr::write_bytes(slab as *mut u8, 0, 64 * 257 * 4);
                    // slots initialize to 1, matching the device flagbuf —
                    // monotonic sequence numbers start at 2
                    let w = slab as *mut u32;
                    for i in 0..64 * 257 {
                        std::ptr::write_volatile(w.add(i), 1u32);
                    }
                }
                slab as usize
            };
            if st.is_null() || pf == 0 {
                (std::ptr::null_mut(), 0usize)
            } else {
                (st, pf)
            }
        };
        ExpVram {
            cu,
            shard_files,
            flagbuf,
            seq_ctr: 2,
            pending_seq: std::collections::HashMap::new(),
            inline_stream,
            pin_flags,
            pending_pin: std::collections::HashMap::new(),
            map: std::collections::HashMap::new(),
            pending: std::collections::HashMap::new(),
            fails: std::collections::HashMap::new(),
            lru: std::collections::VecDeque::new(),
            used: 0,
            pin_set: std::collections::HashSet::new(),
            budget,
            hits: 0,
            misses: 0,
            tx,
            tx_spec,
            deferred: std::collections::VecDeque::new(),
            evts_idle: Vec::new(),
            evictions: 0,
            pool: std::collections::HashMap::new(),
            no_evict,
            slab,
            slab_off: 0,
        }
    }

    /// Expert allocations recycle through a size-keyed pool instead of the
    /// driver: cudaMalloc/cudaFree pairs cost 300-800us on WDDM (allocbench),
    /// and every cache miss used to pay three allocs while every eviction
    /// paid three frees on the resolution thread. Expert pieces are uniform
    /// sizes per model, so the pool converges to the working set and steady
    /// state costs zero driver calls. Blocks enter the pool only after their
    /// completion event fires, so reuse is exactly as safe as freeing was.
    fn pool_alloc(&mut self, bytes: usize) -> Option<*mut std::ffi::c_void> {
        // Recycled blocks first: once boundary eviction starts feeding the
        // pool, steady-state admissions must draw from it instead of growing
        // the bump slab — otherwise the slab exhausts once and recycling
        // never engages. Sizes are uniform per model so exact-key reuse
        // converges.
        if let Some(v) = self.pool.get_mut(&bytes) {
            if let Some(p) = v.pop() {
                return Some(p);
            }
        }
        if let Some(s) = &self.slab {
            let off = (self.slab_off + 255) & !255;
            if off.checked_add(bytes)? <= s.bytes() {
                self.slab_off = off + bytes;
                return Some(unsafe { s.ptr().add(off) });
            }
            // Slab full: fail rather than falling to the driver — a cudaMalloc
            // here costs 300-800us on WDDM with the doorbell spinning, while
            // the scratch fallback serves the miss at DMA speed.
            return None;
        }
        self.cu.alloc_raw(bytes)
    }

    fn pool_free(&mut self, ptr: *mut std::ffi::c_void, bytes: usize) {
        // Slab memory is pooled piecewise like everything else: boundary
        // eviction in devres mode depends on slab blocks coming back. The
        // bump allocator never rewinds, but exact-size reuse does not need
        // it to — every block was 256-aligned at carving time and stays so.
        self.pool.entry(bytes).or_default().push(ptr);
    }



    /// Free every deferred block whose completion event has fired. Cheap:
    /// a host-side query per pending eviction, and the list is empty unless
    /// the cache is churning at the budget wall.
    fn reap_deferred(&mut self) {
        while let Some((evt, _, _)) = self.deferred.front() {
            if !self.cu.evt_query(*evt) {
                break; // in-order: an unfinished event gates all later ones
            }
            let (evt, ptrs, sizes) = self.deferred.pop_front().unwrap();
            for (p, sz) in ptrs.into_iter().zip(sizes) {
                self.pool_free(p, sz);
            }
            self.evts_idle.push(evt);
        }
    }

    fn evict_one(&mut self) {
        // Clock (second-chance) eviction: entries rotate while their use bit
        // is set, the first cold one dies. Hits then cost O(1) instead of an
        // O(n) deque scan per lookup. In-flight uploads rotate untouched.
        // The victim's memory is freed lazily: an event recorded NOW on the
        // single compute stream completes only after every kernel enqueued
        // so far — including any reader of this memory — has finished, so
        // reaping it after the event is exact. The budget is debited at once
        // (the transient physical overlap is a few MB at most).
        let n = self.lru.len();
        for _ in 0..n * 2 {
            let Some(k) = self.lru.pop_front() else { return };
            if self.pending.contains_key(&k) || self.pin_set.contains(&k) {
                self.lru.push_back(k);
                continue;
            }
            let hot = self.map.get(&k).map(|e| e.hot).unwrap_or(false);
            if hot {
                if let Some(e) = self.map.get_mut(&k) {
                    e.hot = false;
                }
                self.lru.push_back(k);
                continue;
            }
            if let Some(ent) = self.map.remove(&k) {
                let evt = self.evts_idle.pop().unwrap_or_else(|| self.cu.evt_new());
                if !evt.is_null() && self.cu.evt_record_main(evt) {
                    self.evictions += 1;
                    self.used -= ent.bytes;
                    self.deferred.push_back((evt, [ent.gate, ent.up, ent.down], [ent.glen, ent.ulen, ent.dlen]));
                } else {
                    // The synchronizing-free fallback is a hard deadlock in
                    // this pipeline: eviction runs inside the forward pass,
                    // and sync_dev circularly waits on kernels that themselves
                    // wait on this resolution (reproduced: wedge at alloc-begin,
                    // watcher convoying on the cache lock). Eviction is only
                    // opportunistic cache tuning — the host-zero-copy fallback
                    // carries correctness — so keep the entry instead.
                    if !evt.is_null() {
                        self.evts_idle.push(evt);
                    }
                    self.map.insert(k, ent);
                }
                return;
            }
        }
    }

    /// Ensure the expert's three matrices are device-resident; return the
    /// pointers plus an optional pending flag the caller must spin on before
    /// first use. Misses are serviced by the background upload worker: device
    /// memory is reserved here (the budget authority) and the blocking copies
    /// overlap the remaining hit launches.
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        key: (usize, usize),
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        spec: [(u32, usize); 3],
        fpos: [(i32, u64); 3],
        speculative: bool,
    ) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, Option<std::sync::Arc<std::sync::atomic::AtomicU8>>)> {
        self.ensure_mode(key, gate, up, down, spec, fpos, speculative, false)
    }

    /// `speculative` disables demand-inline CUDA submission and accounts the
    /// job against the speculative-byte cap. `priority` independently selects
    /// the demand queue: devres zero-copy rehydration is not on the correctness
    /// critical path, but it is still a real demand miss and must overtake
    /// popularity prewarm if future tokens are to become VRAM hits.
    #[allow(clippy::too_many_arguments)]
    fn ensure_mode(
        &mut self,
        key: (usize, usize),
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        spec: [(u32, usize); 3],
        fpos: [(i32, u64); 3],
        speculative: bool,
        priority: bool,
    ) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, Option<std::sync::Arc<std::sync::atomic::AtomicU8>>)> {
        static ENS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *ENS_TRACE.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some());
        if trace {
            eprintln!("[ensure] enter l{} e{}", key.0, key.1);
        }
        if !self.deferred.is_empty() {
            self.reap_deferred();
        }
        if let Some(ent) = self.map.get_mut(&key) {
            if trace {
                eprintln!("[ensure] hit l{} e{}", key.0, key.1);
            }
            self.hits += 1;
            ent.hot = true;
            let ptrs = (ent.gate, ent.up, ent.down);
            let flag = self.pending.get(&key).cloned();
            if let Some(f) = &flag {
                // inline-admission harvest: the copy engine signals through
                // pinned host memory, nobody ever writes the Arc flag — fold
                // a completed pinned sequence into it here
                if f.load(std::sync::atomic::Ordering::Acquire) == 0 {
                    if let Some((addr, seq)) = self.pending_pin.get(&key) {
                        let v = unsafe { std::ptr::read_volatile(*addr as *const u32) };
                        if v >= *seq {
                            f.store(1, std::sync::atomic::Ordering::Release);
                        }
                    }
                }
                match classify_upload(f.load(std::sync::atomic::Ordering::Acquire)) {
                    UploadState::Ready => {
                        self.pending.remove(&key);
                        self.pending_seq.remove(&key);
                        self.pending_pin.remove(&key);
                        self.fails.remove(&key);
                        return Some((ptrs.0, ptrs.1, ptrs.2, None));
                    }
                    UploadState::Failed => {
                        // T1-01: a failed upload is NOT ready memory — before
                        // this fix the entry was served as valid VRAM forever.
                        // Remove it, free the blocks through the same
                        // event-gated deferral eviction uses, and answer with
                        // admission failure so the caller takes the correct
                        // host-zcopy path. The next ensure() for this key
                        // re-admits it as a fresh miss (bounded by fails[]).
                        // Ordering: the worker syncs its copy stream inside
                        // upload_expert_pipelined before writing the flag, so
                        // no DMA can still target these blocks at harvest
                        // time (the inline-then-worker compound failure leaves
                        // a theoretical inline-stream residue — accepted and
                        // documented here; the alternative is never freeing).
                        self.pending.remove(&key);
                        self.pending_seq.remove(&key);
                        self.pending_pin.remove(&key);
                        let nf = self.fails.entry(key).or_insert(0);
                        *nf = nf.saturating_add(1);
                        let n = *nf;
                        eprintln!(
                            "[ensure] upload FAILED l{} e{} (attempt {n}/{MAX_UPLOAD_FAILURES}) — corrupt entry dropped, host-zcopy serves this token",
                            key.0, key.1
                        );
                        if let Some(ent2) = self.map.remove(&key) {
                            let evt = self.evts_idle.pop().unwrap_or_else(|| self.cu.evt_new());
                            if !evt.is_null() && self.cu.evt_record_main(evt) {
                                self.used -= ent2.bytes;
                                self.deferred.push_back((
                                    evt,
                                    [ent2.gate, ent2.up, ent2.down],
                                    [ent2.glen, ent2.ulen, ent2.dlen],
                                ));
                            } else {
                                // No safe ordering point for the free: leak
                                // the blocks deliberately. A few MB lost on a
                                // rare failure path beats use-after-free, and
                                // the corrupt entry must never be reinserted.
                                if !evt.is_null() {
                                    self.evts_idle.push(evt);
                                }
                                self.used = self.used.saturating_sub(ent2.bytes);
                            }
                        }
                        return None;
                    }
                    UploadState::Pending => {}
                }
            }
            return Some((ptrs.0, ptrs.1, ptrs.2, flag));
        }
        if trace {
            eprintln!("[ensure] new-miss l{} e{}", key.0, key.1);
        }
        self.misses += 1;
        // Demotion: an expert whose uploads keep failing (corrupt shard
        // region, chronic allocation failure) is served by host-zcopy for
        // the rest of the process instead of burning a DMA round trip per
        // token. The output stays correct — merely slower.
        if self.fails.get(&key).copied().unwrap_or(0) >= MAX_UPLOAD_FAILURES {
            return None;
        }
        let glen = conv_len(spec[0].0, gate.len(), spec[0].1);
        let ulen = conv_len(spec[1].0, up.len(), spec[1].1);
        let dlen = conv_len(spec[2].0, down.len(), spec[2].1);
        let bytes = glen + ulen + dlen;
        if bytes > self.budget {
            return None;
        }
        if self.no_evict {
            // In devres mode a full cache must fail admission rather than
            // evict: eviction invalidates pointers that the device mirror and
            // already-launched graphs may still consume mid-token.
            //
            // LAST-RESORT OVERRIDE (2026-12-25, measured necessity): a
            // saturated slab otherwise converts admission into a fatal
            // 'moe incomplete' that bricks the server for every subsequent
            // request — production validation: one long diverse prefill
            // saturates the slab, all later jobs fail instantly. evict_one
            // is memory-safe against in-flight compute via deferred
            // event-gated freeing; the mirror rebuild at the next boundary
            // reflects the eviction; pinned/hot entries are skipped by
            // construction. Degraded churn beats a bricked server.
            // OPEN QUESTION for the graph capture path: whether replayed
            // graphs consume expert pointers as baked kernel arguments
            // (unsafe here) or indirectly through refreshed tables (safe)
            // — recorded in WORKLOG for the devres owners.
            if self.used + bytes > self.budget {
                while self.used + bytes > self.budget && !self.lru.is_empty() {
                    let before = self.used;
                    self.evict_one();
                    if self.used == before {
                        break;
                    }
                }
                if self.used + bytes > self.budget {
                    // Backpressure instead of fatal admission failure: during
                    // long prefills the slab population is dominated by
                    // pending in-flight uploads (unevictable by design) and
                    // deferred frees awaiting their events — both drain
                    // continuously because workers and the copy engine make
                    // progress independently of this lock. Failing here
                    // bricks the server (measured: 11k-token agentic prompts
                    // die mid-prefill even with last-resort eviction).
                    // Bounded wait-reap-retry paces admission to the DMA
                    // completion rate; the cap keeps a genuinely stuck
                    // pipeline fatal rather than hanging the token.
                    // Fail-fast: the host-zero-copy fallback in
                    // moe_gpu_multi_impl absorbs budget-overflow misses;
                    // spinning here measured pure latency (events do not
                    // drain inside pipelined prefill).
                    self.reap_deferred();
                    if self.used + bytes > self.budget {
                        return None;
                    }
                }
            }
        } else {
            while self.used + bytes > self.budget && !self.lru.is_empty() {
                let before = self.used;
                self.evict_one();
                if self.used == before {
                    break; // everything in flight is still uploading — wait it out
                }
            }
        }
        if trace {
            eprintln!("[ensure] alloc-begin l{} e{}", key.0, key.1);
        }
        let g = match self.pool_alloc(glen) {
            Some(p) => p,
            None => {
                // Physical-pressure eviction: the logical-budget check cannot
                // trigger eviction in slab mode — the precommitted slab
                // (~16.5GB) is SMALLER than the logical budget (~19.4GB), so
                // the bump allocator physically exhausts while 'used' is still
                // under budget and the eviction machinery never engages at all
                // (measured: 11k-token agentic prefill dies mid-way even with
                // the budget-path fallback). Drive eviction from physical
                // allocation failure instead: evict into the deferred queue,
                // reap completed events, retry — bounded so a genuinely stuck
                // pipeline still fails rather than hanging the token.
                // Non-blocking single-shot eviction, then immediate reap-retry.
                // NO waiting here by design: deferred-free events do not drain
                // in time inside pipelined prefill (measured: 90s timeouts), so
                // every spin millisecond is pure latency in front of the
                // host-zero-copy fallback that now handles admission failure
                // correctly in moe_gpu_multi_impl. Eviction still pays off when
                // events happen to be already complete (cheap cache retention);
                // when not, the fallback absorbs the miss at PCIe speed.
                self.evict_one();
                self.reap_deferred();
                self.pool_alloc(glen)?
            }
        };
        let u = match self.pool_alloc(ulen) {
            Some(p) => p,
            None => {
                self.pool_free(g, glen);
                return None;
            }
        };
        let d = match self.pool_alloc(dlen) {
            Some(p) => p,
            None => {
                self.pool_free(g, glen);
                self.pool_free(u, ulen);
                return None;
            }
        };
        if trace {
            eprintln!("[ensure] alloc-done l{} e{}", key.0, key.1);
        }
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let seq = self.seq_ctr;
        self.seq_ctr = self.seq_ctr.wrapping_add(1).max(2);
        let eslot = if key.1 == usize::MAX { 256 } else { key.1.min(255) };
        let flag_addr = if self.flagbuf == 0 {
            0
        } else {
            self.flagbuf + ((key.0.min(63) * 257 + eslot) * 4) as u64
        };
        // Inline zero-copy admission: when every piece is raw-copyable out
        // of the dma-registered host slabs, the resolution thread submits
        // the three copies itself — the worker roundtrip costs ~400us of
        // thread wakeup plus ~300us of batched service, which is most of the
        // per-miss bubble in the expert chain. The copies complete in stream
        // order before the pinned-flag write; resolution harvests the flag
        // with a local-memory poll. Fall through to the worker path for
        // conversions, unregistered memory or submission failure.
        if !speculative
            && !self.inline_stream.is_null()
            && self.pin_flags != 0
            && std::env::var_os("TENSORHIVE_Q4_NOZCOPY").is_none()
            && std::env::var_os("TENSORHIVE_Q4_NOINLINE").is_none()
        {
            let conv_free = spec.iter().all(|sp| !quant::needs_q8_requant(sp.0));
            if conv_free {
                if let Some(memcpy_async) = self.cu.memcpy_async_fn() {
                    let pieces = [
                        (fpos[0], gate.len(), g),
                        (fpos[1], up.len(), u),
                        (fpos[2], down.len(), d),
                    ];
                    let mut zc = [0usize; 3];
                    let mut ok = conv_free;
                    for (i, (fp, len, _)) in pieces.iter().enumerate() {
                        ok = ok && fp.0 == 0 && match arena_translate(fp.1, *len) {
                            Some((ptr, true)) => { zc[i] = ptr; true }
                            _ => false,
                        };
                    }
                    if ok {
                        let mut submitted = true;
                        for (i, (_, len, dst)) in pieces.iter().enumerate() {
                            if trace {
                                eprintln!("[ensure] memcpy-begin l{} e{} piece{i} len{len}", key.0, key.1);
                            }
                            let rc = unsafe {
                                memcpy_async(
                                    *dst,
                                    zc[i] as *const std::ffi::c_void,
                                    *len,
                                    1,
                                    self.inline_stream,
                                )
                            };
                            if trace {
                                eprintln!("[ensure] memcpy-end l{} e{} piece{i} rc{rc}", key.0, key.1);
                            }
                            if rc != 0 { submitted = false; break; }
                        }
                        let eslot = if key.1 == usize::MAX { 256 } else { key.1.min(255) };
                        let slot_addr = self.pin_flags + (key.0.min(63) * 257 + eslot) * 4;
                        if submitted {
                            if trace {
                                eprintln!("[ensure] write-host-begin l{} e{}", key.0, key.1);
                            }
                            submitted = self.cu.stream_write_value32(self.inline_stream, slot_addr as u64, seq);
                            if trace {
                                eprintln!("[ensure] write-host-end l{} e{} ok{submitted}", key.0, key.1);
                            }
                        }
                        // the device mirror must carry the completion too: the
                        // WV device-side wait polls the device flagbuf slot, and
                        // without this write it observed only the initial/stale
                        // value — passing before the expert copies landed (the
                        // routing corruption that kept WV opt-in)
                        if submitted && self.flagbuf != 0 {
                            let dev_addr = self.flagbuf + ((key.0.min(63) * 257 + eslot) * 4) as u64;
                            if trace {
                                eprintln!("[ensure] write-dev-begin l{} e{}", key.0, key.1);
                            }
                            submitted = self.cu.stream_write_value32(self.inline_stream, dev_addr, seq);
                            if trace {
                                eprintln!("[ensure] write-dev-end l{} e{} ok{submitted}", key.0, key.1);
                            }
                        }
                        if submitted {
                            // WDDM batches user-mode stream work until a query/sync.
                            // Devres graph windows can run for milliseconds without a
                            // host sync, so an unflushed inline admission would sit in
                            // the command buffer while the doorbell spins waiting for it.
                            if trace {
                                eprintln!("[ensure] flush-begin l{} e{}", key.0, key.1);
                            }
                            self.cu.flush_stream_raw(self.inline_stream);
                            if trace {
                                eprintln!("[ensure] flush-end l{} e{}", key.0, key.1);
                            }
                            INLINE_ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            self.map.insert(key, ExpEnt { gate: g, up: u, down: d, glen, ulen, dlen, bytes, hot: true });
                            self.pending.insert(key, flag.clone());
                            self.pending_seq.insert(key, seq);
                            self.pending_pin.insert(key, (slot_addr, seq));
                            self.lru.push_back(key);
                            self.used += bytes;
                            return Some((g, u, d, Some(flag)));
                        }
                        INLINE_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        // submission failure mid-way: drain the partial copies
                        // before the worker re-uploads the same slots cleanly
                        self.cu.sync_stream(self.inline_stream);
                    }
                }
            }
        }
        let job = UploadJob {
            flag_addr,
            seq,
            gate: gate.as_ptr(),
            gate_len: gate.len(),
            up: up.as_ptr(),
            up_len: up.len(),
            down: down.as_ptr(),
            down_len: down.len(),
            fpos,
            spec,
            dst_g: g,
            dst_u: u,
            dst_d: d,
            cu: self.cu.clone(),
            flag: flag.clone(),
            enq: std::time::Instant::now(),
            spec_bytes: if speculative { bytes as u64 } else { 0 },
        };
        if trace {
            eprintln!("[ensure] worker-send l{} e{}", key.0, key.1);
        }
        let txc = if speculative && !priority { &self.tx_spec } else { &self.tx };
        if txc.send(job).is_err() {
            self.pool_free(g, glen);
            self.pool_free(u, ulen);
            self.pool_free(d, dlen);
            return None;
        }
        if speculative {
            SPEC_INFLIGHT_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.map.insert(key, ExpEnt { gate: g, up: u, down: d, glen, ulen, dlen, bytes, hot: true });
        self.pending.insert(key, flag.clone());
        self.pending_seq.insert(key, seq);
        self.lru.push_back(key);
        self.used += bytes;
        Some((g, u, d, Some(flag)))
    }
}

impl ExpVram {
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.hits, self.misses, self.used / (1 << 20))
    }

    fn occupancy(&self) -> f32 {
        self.used as f32 / self.budget.max(1) as f32
    }

    fn eviction_count(&self) -> usize {
        self.evictions
    }
}

impl Drop for ExpVram {
    fn drop(&mut self) {
        self.cu.sync_dev();
        for (_, ent) in self.map.drain() {
            self.cu.free_raw(ent.gate);
            self.cu.free_raw(ent.up);
            self.cu.free_raw(ent.down);
        }
        // The device sync above completes every recorded event: the deferred
        // blocks are safe to free regardless of query state.
        for (evt, ptrs, _) in self.deferred.drain(..) {
            for p in ptrs {
                self.cu.free_raw(p);
            }
            self.cu.evt_free(evt);
        }
        for (_, v) in self.pool.drain() {
            for p in v {
                self.cu.free_raw(p);
            }
        }
        for evt in self.evts_idle.drain(..) {
            self.cu.evt_free(evt);
        }
    }
}

/// Device workspace for the chained expert pipeline. One buffer set shared
/// across experts is safe: every launch is serialized on the single compute
/// stream, so a later expert's chain cannot observe a half-written scratch.
/// Device-resident recurrent state and small weights of one GDN layer:
/// the recurrence kernel mutates these across decode steps, so they live
/// on the device for the whole session (zeroed at every session start).
struct GdnDev {
    hist: crate::cuda::DevBuf,   // conv_ch*(dc-1) f32 — causal conv history
    state: crate::cuda::DevBuf,  // 32*128*128 f32 — delta-rule state
    convw: crate::cuda::DevBuf,  // conv_ch*dc f32 — conv weights
    dt: crate::cuda::DevBuf,     // 32 f32
    aa: crate::cuda::DevBuf,     // 32 f32
    gamma: crate::cuda::DevBuf,  // 128 f32 — output norm weight
}

/// Device state for one QSA attention layer in the dense regime: kv caches,
/// raw indexer keys and the per-head norm gammas. The dense fast path is
/// exact while pos+1 <= idx_top_k (every complete block is selected, so the
/// indexer cannot exclude anything); beyond that horizon the host path owns
/// attention and these caches freeze — the first fallback token downloads
/// them once to reconstruct the host-side history.
struct QsaDev {
    kvk: crate::cuda::DevBuf,   // devcap * nkv*hd f32, position-major
    kvv: crate::cuda::DevBuf,
    idxk: crate::cuda::DevBuf,  // devcap * idx_dim f32 — raw (pre-norm) indexer keys
    qn: crate::cuda::DevBuf,    // hd f32 — q norm gamma
    kn: crate::cuda::DevBuf,    // hd f32 — k norm gamma
    part: crate::cuda::DevBuf,  // nh*17*(hd+2) f32 — split-K attention partials
    posidx: crate::cuda::DevBuf, // (1+2176) u32 — sparse selection upload: [0]=count, then positions
}

/// Device-resident workspace for the per-layer-embedding (PLE) stage: the
/// projections, norms, gate, conv state and weights live on the device so the
/// whole stage is a dependent launch chain (or graph nodes) with zero host
/// round trips. The host only gathers the token-id-dependent embedding rows
/// into pinned staging, which the chain copies in.
struct PleDev {
    emb: crate::cuda::DevBuf,    // hd*ple_heads f32 — projection input
    key: crate::cuda::DevBuf,    // hc_dim f32
    val: crate::cuda::DevBuf,    // n_embd f32
    keyn: crate::cuda::DevBuf,   // hc_dim f32
    qryn: crate::cuda::DevBuf,   // hc_dim f32
    gated: crate::cuda::DevBuf,  // hc_dim f32
    normc: crate::cuda::DevBuf,  // hc_dim f32
    gate: crate::cuda::DevBuf,   // hc f32
    convst: crate::cuda::DevBuf, // hc_dim*hist f32 — depthwise conv history
    keyw: crate::cuda::DevBuf,   // ple_key.weight raw bf16
    valw: crate::cuda::DevBuf,   // ple_value.weight raw bf16
    convw: crate::cuda::DevBuf,  // conv1d weights f32
    gkey: crate::cuda::DevBuf,   // ple_norm_key gamma f32
    gqry: crate::cuda::DevBuf,   // ple_norm_query gamma f32
    gconv: crate::cuda::DevBuf,  // ple_norm_conv gamma f32
    key_rows: usize,
    key_cols: usize,
    val_rows: usize,
    val_cols: usize,
    hist: usize,
}

/// Device-resident workspace for the hyper-connection chain: norm, both
/// matvecs and the gate-mix execute back-to-back on the compute stream with
/// a single sync per mix instead of one per matvec.
struct HcWorkspace {
    res: crate::cuda::DevBuf,     // hc*embd f32 — uploaded residual streams
    xn: crate::cuda::DevBuf,      // hc*embd f32 — normed streams
    lo_inj: crate::cuda::DevBuf,  // (hc_lr+hc) f32 — down+inject projection
    lo: crate::cuda::DevBuf,      // hc_lr f32 — low-rank activation
    gate: crate::cuda::DevBuf,    // hc*embd f32 — up projection
    mixed: crate::cuda::DevBuf,   // embd f32 — chain output
    proj: crate::cuda::DevBuf,    // attention projection output slab (qkvz/q/k/v)
    proj2: crate::cuda::DevBuf,   // beta-alpha small projection
    rlogits: crate::cuda::DevBuf, // 4x260 f32 — device router-logit parity slots
    convout: crate::cuda::DevBuf, // 8192 f32 — conv+silu output (q|k|v)
    recout: crate::cuda::DevBuf,  // 4096 f32 — recurrence output
    attnout: crate::cuda::DevBuf, // 2048 f32 — ssm_out projection result
    gammas: Vec<crate::cuda::DevBuf>, // per layer: [attn gamma | ffn gamma]
    pin: *mut std::ffi::c_void,   // pinned download staging (mixed+lo_inj slab)
    pin_floats: usize,
    qout: crate::cuda::DevBuf,    // nh*hd f32 — normed+roped q heads (qsa fast path)
    gout: crate::cuda::DevBuf,    // nh*hd f32 — raw output gates
    posd: crate::cuda::DevBuf,    // 1 u32 — decode position, device-side
    q8v: crate::cuda::DevBuf,     // 8k+pad bytes — shared quantized chain input
    q8s: crate::cuda::DevBuf,     // 8k/32 f32 scales + pad
}

/// Windowed multi-position workspace for Phase-A prefill batching
/// (docs/WINDOWED-FORWARD-DESIGN.md). Position-major contiguous slabs, exact
/// strides — per-position slices are plain pointer offsets, so the existing
/// single-position kernels run unmodified on slices while the validated
/// windowed kernels batch the dense GDN chain. Allocated once (cudaMalloc is
/// expensive on WDDM); sized for npos_max = 8.
struct WinWorkspace {
    res_w: crate::cuda::DevBuf,     // [8][hc*embd] f32 — residual streams
    xn_w: crate::cuda::DevBuf,      // [8][hc*embd] — normed streams
    lo_inj_w: crate::cuda::DevBuf,  // [8][hc_lr+hc+8] — down+inject out (absolute-row indexing)
    lo_w: crate::cuda::DevBuf,      // [8][hc_lr+8] — latent (same stride as lo_inj for the win kernels)
    mixed_w: crate::cuda::DevBuf,   // [8][embd] — hc chain output
    q8v_w: crate::cuda::DevBuf,     // [8][8192+64] — q8 activation values
    q8s_w: crate::cuda::DevBuf,     // [8][8192/32+8] f32 — q8 scales
    proj_w: crate::cuda::DevBuf,    // [8][16384] — qkvz projection slab
    proj2_w: crate::cuda::DevBuf,   // [8][1024] — beta_alpha
    convout_w: crate::cuda::DevBuf, // [8][8192]
    recout_w: crate::cuda::DevBuf,  // [8][4096]
    attnout_w: crate::cuda::DevBuf, // [8][2048]
    router_w: crate::cuda::DevBuf,  // [8][1024] — router logits per position
    router_pin: usize,              // pinned host slab [8][1024] f32 for async router download (0 = unavailable)
}

/// Positions-batched MoE workspace for the windowed prefill path: one set of
/// expert gemv launches covers all positions of the window against the union
/// of their routed experts, so every resident expert's weights stream from
/// DRAM once per window instead of once per position. Sized for npos <= 4
/// and at most 33 slots (32 distinct routed + shared); strides are runtime
/// parameters, so smaller unions use the same slabs with tighter strides.
struct WinMoeWs {
    q8x: crate::cuda::DevBuf,    // [8][embd] q8 activation values, position-contiguous
    q8xd: crate::cuda::DevBuf,   // [8][embd/32] f32 activation scales, position-contiguous
    gu: crate::cuda::DevBuf,     // [8][66][ff] f32 — interleaved gate/up rows per slot
    q8a: crate::cuda::DevBuf,    // [8][33][ff] q8 silu outputs
    q8ad: crate::cuda::DevBuf,   // [8][33][ff/32] f32 silu scales
    down: crate::cuda::DevBuf,   // [8][33][embd] f32 — per-slot down outputs
    moeout: crate::cuda::DevBuf, // [8][embd] f32 — weighted combination per position
    table: crate::cuda::DevBuf,  // 2KB — phaseA ptrs [0,528) | down ptrs [528,792) | weights [792,1320)
}

/// Result of the multi-expert device pipeline: either downloaded to host
/// (legacy path) or left resident in the workspace accumulation buffer.
enum MoeOut {
    Host(Vec<f32>),
    Dev,
}

pub struct ExpWorkspace {
    norm: crate::cuda::DevBuf,  // embd f32 — layer input x
    gate: crate::cuda::DevBuf,  // ff f32
    up: crate::cuda::DevBuf,    // ff f32
    act: crate::cuda::DevBuf,   // ff f32 — silu(gate)*up
    sd: crate::cuda::DevBuf,    // embd f32 — down projection output
    ff: crate::cuda::DevBuf,    // embd f32 — weighted accumulation
    // multi-expert kernel path buffers (one launch per phase per layer):
    gu: crate::cuda::DevBuf,    // max(2*nexp*ff, nexp*embd) f32 — phase outputs
    act9: crate::cuda::DevBuf,  // nexp*ff f32 — per-expert silu output slab
    q8x: crate::cuda::DevBuf,   // embd q8 values + embd/32 f32 scales + pad
    q8act: crate::cuda::DevBuf, // nexp*ff q8 values + nexp*ff/32 f32 scales
    table: crate::cuda::DevBuf, // [2nexp ptrs][nexp ptrs][nexp f32] device table
}

// coarse decomposition of the GPU moe path under TENSORHIVE_Q4_TIME:
// host-side chain issue vs the final sync+download vs cache-miss uploads
pub static MOE_ISSUE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_UPLOAD_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_RESOLV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_ENSURE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_SPIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_ROUTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_CPUFB_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ATTN_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CH_UPL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CH_ISSUE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CH_SYNC2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GRAPH_OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GRAPH_REPLAY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CH_DL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ATTN_REC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ATTN_OUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ATTN_MISC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// windowed-prefill per-section host-time attribution (TENSORHIVE_Q4_WTIME):
// issue-loop decomposition — dense hc chains, projections, router launches,
// sync+download, host routing, union prewarm, per-position moe loop
pub static WIN_HC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_ROUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_HOST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_PRE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_MOE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WIN_QSA_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Popularity-ordered prewarm driver state: the flat order interleaves
/// per-layer top experts rank-by-rank, so every layer's hottest experts
/// land first even when the tick budget truncates the walk.
struct PrewarmState {
    order: Vec<(usize, usize)>,
    pos: usize,
    built: bool,
}


impl Drop for Q4Exp {
    fn drop(&mut self) {
        // persist the merged popularity counters — the prewarm order of the
        // next process comes from real usage, not a cold start
        if self.pop_path.as_os_str().is_empty() {
            return;
        }
        // benchmark isolation: read-only popularity profile — measurement
        // runs must leave the input file byte-identical so consecutive runs
        // start from the same pinning/prewarm conditions
        static NOPOPSAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NOPOPSAVE.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOPOPSAVE").is_some()) {
            return;
        }
        let nl = self.cfg.n_layer;
        let ne = self.cfg.n_expert;
        let mut out = Vec::with_capacity(13 + nl * ne * 4);
        out.extend_from_slice(b"Q4POP");
        out.extend_from_slice(&(nl as u32).to_le_bytes());
        out.extend_from_slice(&(ne as u32).to_le_bytes());
        for l in 0..nl {
            for x in 0..ne {
                let idx = l * 512 + x.min(511);
                let c = if idx < POP_COUNT.len() {
                    POP_COUNT[idx].load(std::sync::atomic::Ordering::Relaxed)
                } else {
                    0
                };
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        let _ = std::fs::write(&self.pop_path, out);
    }
}

#[inline]
fn devres_pack_req_host(seq: u32, count: u32) -> u64 {
    let chk = seq ^ (seq >> 7) ^ count.wrapping_mul(0x45d9f3b);
    let low = ((chk & 0xff_ffff) << 8) | (count & 0xff);
    ((seq as u64) << 32) | low as u64
}

#[inline]
fn devres_req_valid_host(req: u64) -> Option<(u32, usize)> {
    let seq = (req >> 32) as u32;
    let count = (req & 0xff) as u32;
    if seq == 0 || count > 8 {
        return None;
    }
    let expected = devres_pack_req_host(seq, count);
    if (req as u32) == (expected as u32) {
        Some((seq, count as usize))
    } else {
        None
    }
}

#[inline]
fn devres_unpack_entry_host(raw: u64, seq: u32) -> Option<(usize, usize)> {
    if (raw >> 32) as u32 != seq {
        return None;
    }
    let low = raw as u32;
    if ((low >> 11) & 0x1f_ffff) != (seq & 0x1f_ffff) {
        return None;
    }
    let pos = ((low >> 8) & 7) as usize;
    let expert = (low & 0xff) as usize;
    Some((pos, expert))
}

/// Device-side routing resolution state (strata-style): expert selection,
/// cache lookup and the indirection-table construction run inside the layer
/// graphs, so the host never syncs inside a token. Missed experts are
/// serviced by a watcher thread through the ordinary cache-admission path;
/// a doorbell kernel in the stream holds the gemv phase until the watcher
/// publishes the final pointers into the pinned staging row. Pinned ring
/// layout per slot (512 bytes, one per layer):
///   [0] legacy u32 count, [4] u32 watcher-done, [8] legacy u32 use-sequence,
///   [16] sequence-tagged u64 entries[8], [80] u64 patch pointers[24],
///   [480] checksummed u64 request publication (seq,count).
struct DevRes {
    mirror: crate::cuda::DevBuf,   // n_layer*257*3 u64 — residency mirror
    tabs: crate::cuda::DevBuf,     // 64*256 bytes — per-layer indirection tables
    ctrl: crate::cuda::DevBuf,     // 64*256 bytes — device control-plane mirror (count/seq/entries)
    winseq: crate::cuda::DevBuf,   // u32 monotone speculative-resolution epoch
    miss_scratch: crate::cuda::DevBuf, // 8 fallback expert slots, upload-only when cache admission fails
    miss_gstride: usize,
    miss_ustride: usize,
    miss_slot_stride: usize,
    pinring: *mut std::ffi::c_void, // 64 x 512 bytes pinned handshake ring
    pindata: *mut std::ffi::c_void, // 64 slots x (xin + 8 outs) pinned cpu-miss arena
    pindata_stride: usize,
    mirror_host: std::sync::Mutex<Vec<u64>>,
    mirror_dirty: std::sync::atomic::AtomicBool,
    watcher_started: std::sync::atomic::AtomicBool,
    disabled: std::sync::atomic::AtomicBool,
}

impl DevRes {
    #[inline]
    fn miss_ptrs(&self, pos: usize) -> (*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void) {
        unsafe {
            let g = self.miss_scratch.ptr().add(pos.min(7) * self.miss_slot_stride);
            let u = g.add(self.miss_gstride);
            let d = u.add(self.miss_ustride);
            (g, u, d)
        }
    }
}

unsafe impl Send for DevRes {}
unsafe impl Sync for DevRes {}


// ---- Expert host slabs (strata rdna23_host_slabs equivalent) ----
// Every expert tensor is copied once into large-page RAM at load and
// registered with CUDA for copy-engine access. Steady-state misses then
// DMA straight out of memory at copy-engine speed (~50 GB/s machine fact
// for registered anonymous memory) instead of staged NVMe reads
// (~3 GB/s/thread, 9 GB/s aggregate plateau). The registry is process-global
// because the upload workers live inside ExpVram, outside the model's
// lifetime topology; the memory itself never moves nor is released.
static EXPERT_ARENAS: std::sync::OnceLock<Vec<(u64, std::sync::Arc<crate::tier::ArenaInner>, usize)>> =
    std::sync::OnceLock::new();
// sorted-by-fpos translation index: (tensor_fpos, arena_base, len, registered, mapped_device_base)
static ARENA_INDEX: std::sync::OnceLock<Vec<(u64, u64, u64, bool, u64)>> = std::sync::OnceLock::new();

/// Host-resident Q8_0 conversion surface for expert tensors whose source
/// dtype has no device kernel (currently the three IQ4_XS gate/up layers).
/// The conversion output is large but bounded (~1.8GB for qwen4-35b), so it
/// is materialized lazily per expert into a single kernel-mapped arena. The
/// layout is the exact row-major result of concatenating per-piece
/// requant_to_q8_0 outputs, which lets a raw file range translate to its
/// future converted device range without an allocator or eviction policy.
struct ConvHostTensor {
    raw_fpos: u64,
    raw_len: u64,
    row_in: u64,
    row_out: u64,
    out_off: u64,
}

struct ConvHostSlab {
    _arena: std::sync::Arc<crate::tier::ArenaInner>,
    base: u64,
    devbase: u64,
    tensors: Vec<ConvHostTensor>,
}

static CONV_HOST: std::sync::OnceLock<ConvHostSlab> = std::sync::OnceLock::new();

fn conv_host_location(fpos: u64, len: usize) -> Option<(usize, usize, usize)> {
    let ch = CONV_HOST.get()?;
    if ch.devbase == 0 {
        return None;
    }
    let len64 = len as u64;
    for t in &ch.tensors {
        if fpos < t.raw_fpos || fpos + len64 > t.raw_fpos + t.raw_len {
            continue;
        }
        let rel = fpos - t.raw_fpos;
        if rel % t.row_in != 0 || len64 % t.row_in != 0 {
            return None;
        }
        let row0 = rel / t.row_in;
        let rows = len64 / t.row_in;
        let out_off = t.out_off + row0 * t.row_out;
        let out_len = rows * t.row_out;
        return Some((
            (ch.base + out_off) as usize,
            (ch.devbase + out_off) as usize,
            out_len as usize,
        ));
    }
    None
}

fn conv_host_materialize(
    fpos: u64,
    len: usize,
    dtype: u32,
    cols: usize,
    src: &[u8],
    done: &mut std::collections::HashSet<(u64, usize)>,
) -> Option<usize> {
    let (host, dev, out_len) = conv_host_location(fpos, len)?;
    let key = (fpos, len);
    if !done.contains(&key) {
        let conv = quant::requant_to_q8_0(dtype, src, cols).ok()?;
        if conv.len() != out_len {
            return None;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(conv.as_ptr(), host as *mut u8, out_len);
        }
        done.insert(key);
    }
    Some(dev)
}

/// Host-zero-copy fallback pointers for one expert, used when cache
/// admission fails under slab pressure (saturating long prefills). Expert
/// host slabs are kernel-mapped, so the device can read them directly over
/// PCIe — a graceful degradation to host speed instead of a fatal
/// 'moe incomplete' that bricks the server (the same trick the resolution
/// watcher uses for decode). q8-requant pieces point at the kernel-mapped
/// conversion surface, materializing the conversion on demand.
fn host_zcopy_expert_ptrs(
    spec: [(u32, usize); 3],
    fpos: [(i32, u64); 3],
    srcs: [&[u8]; 3],
) -> Option<(usize, usize, usize)> {
    use std::sync::{Mutex, OnceLock};
    static CONV_DONE: OnceLock<Mutex<std::collections::HashSet<(u64, usize)>>> = OnceLock::new();
    let mut out = [0usize; 3];
    for i in 0..3 {
        let (shard, fp) = fpos[i];
        if shard != 0 {
            return None;
        }
        let len = srcs[i].len();
        if quant::needs_q8_requant(spec[i].0) {
            let done = CONV_DONE.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
            let mut done = done.lock().ok()?;
            let dev = conv_host_materialize(fp, len, spec[i].0, spec[i].1, srcs[i], &mut done)?;
            out[i] = dev;
        } else {
            out[i] = arena_translate_dev(fp, len)?;
        }
    }
    Some((out[0], out[1], out[2]))
}

fn arena_entry(fpos: u64, len: usize) -> Option<(usize, bool, usize)> {
    let idx = ARENA_INDEX.get()?;
    let mut lo = 0usize;
    let mut hi = idx.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if idx[mid].0 <= fpos { lo = mid + 1; } else { hi = mid; }
    }
    if lo == 0 { return None; }
    let (base_fpos, abase, alen, reg, devbase) = idx[lo - 1];
    let off = fpos - base_fpos;
    if off + len as u64 > alen {
        return None;
    }
    let host = (abase + off) as usize;
    let dev = if reg && devbase != 0 { (devbase + off) as usize } else { 0 };
    Some((host, reg, dev))
}

/// absolute file offset -> (RAM address, dma-registered) when the containing
/// expert tensor is host-slabbed and the range fits inside it
fn arena_translate(fpos: u64, len: usize) -> Option<(usize, bool)> {
    let (host, reg, _) = arena_entry(fpos, len)?;
    Some((host, reg))
}

/// absolute file offset -> device-mapped zero-copy address when the slab was
/// registered with cudaHostRegisterMapped. This address is for GPU kernels,
/// not for copy engines or host access.
fn arena_translate_dev(fpos: u64, len: usize) -> Option<usize> {
    let (_, _, dev) = arena_entry(fpos, len)?;
    if dev == 0 { None } else { Some(dev) }
}

pub struct Q4Exp {
    pub cfg: Q4Config,
    // NOTE: field order is drop order — the expert cache and device workspace
    // must be released while the Cuda instance inside `w` is still alive,
    // hence they are declared before it.
    expv: Option<std::sync::Arc<std::sync::Mutex<ExpVram>>>,
    devres: Option<std::sync::Arc<DevRes>>,
    expws: Option<ExpWorkspace>,
    hcws: Option<HcWorkspace>,
    pledev: Option<PleDev>,
    winws: Option<WinWorkspace>,
    winmoe: Option<WinMoeWs>,
    /// DFlash2 target hidden taps captured during windowed forward:
    /// [position][5][n_embd] f32. Each row is the mean of the target layer's
    /// hyper-connection streams after that layer completes.
    dflash_taps: Option<crate::cuda::DevBuf>,
    gdndev: Vec<Option<GdnDev>>,
    qsadev: Vec<Option<QsaDev>>,
    /// Speculative-verify rollback snapshots: per GDN layer, per-position
    /// recurrence state and conv-history images written by the windowed
    /// kernels. Position slot p holds the state right after window position
    /// p was processed; a rollback to a keep-prefix copies slot keep-1 back.
    /// Allocated only under TENSORHIVE_Q4_SPEC — standing VRAM cost is
    /// layers * (nposcap-1) * ~2.1MB.
    specsnap_state: Vec<Option<crate::cuda::DevBuf>>,
    specsnap_hist: Vec<Option<crate::cuda::DevBuf>>,
    specsnap_ple: Option<crate::cuda::DevBuf>,
    specsnap_cap: usize,
    /// Captured per-layer chain graphs: gdn attention side and ffn prologue.
    /// Kernel launches cost ~10us each of WDDM submission latency; a graph
    /// replay submits the whole chain as one unit. Weights are cache-resident
    /// with stable pointers, so captured launches stay valid.
    gdn_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    ffn_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    layer_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    expert_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    /// Prelaunched/gated expert chains use a separate graph namespace: their
    /// first node is tab_copy_wait and must never be confused with the ordinary
    /// ungated expert graph captured under the same (layer,pos_slot) key.
    expert_gate_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    /// devres expert-chain graphs: MUST be a store disjoint from expert_graphs —
    /// host-mode prefill tails capture under (l%64)*4+pos_slot keys, so devres
    /// keys ekey/+1/+2 collide with them in a shared store and decode replays
    /// stale host-mode prefill graphs (tab_copy + ws.table) instead of the
    /// devres chain — the root cause of the graphed-devres corruption.
    devres_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    /// Windowed devres MoE segment graphs keyed by (layer,npos): one replay
    /// covers every position's input copy, route resolution, expert chain and
    /// combine. This namespace is disjoint from sequential devres graphs.
    windev_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    bf16sh: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    prev_experts: std::sync::Mutex<Vec<Vec<usize>>>,
    qsa1_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    qsa2_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    win_graphs: std::sync::Mutex<Vec<Option<usize>>>,
    prewarm: std::sync::Mutex<PrewarmState>,
    pop_path: std::path::PathBuf,
    pub w: Weights,
    // decoded f32 side weights cached at load (compact per-type indexing)
    hc_attn_norm: Vec<Vec<f32>>,  // per layer
    hc_ffn_norm: Vec<Vec<f32>>,   // per layer
    ssm_a: Vec<Vec<f32>>,         // per GDN layer (compact)
    ssm_dt: Vec<Vec<f32>>,
    ssm_norm: Vec<Vec<f32>>,
    ssm_conv: Vec<Vec<f32>>,
    attn_q_norm: Vec<Vec<f32>>,   // per attention layer (compact)
    attn_k_norm: Vec<Vec<f32>>,
    idx_q_norm: Vec<Vec<f32>>,
    idx_k_norm: Vec<Vec<f32>>,
    shexp_gate: Vec<Vec<f32>>,    // per layer
    router_w: Vec<Vec<f32>>,      // per layer, decoded rows-major [n_expert x embd]
    ple_norm_key: Vec<f32>,
    ple_norm_query: Vec<f32>,
    ple_norm_conv: Vec<f32>,
    ple_conv_w: Vec<f32>,
    hc_head_norm: Vec<f32>,
}

impl Q4Exp {
    fn spec_nposcap() -> usize {
        std::env::var("TENSORHIVE_Q4_SPECCAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(2, 8)
    }

    pub fn load(path: &Path) -> Result<Self> {
        // C04 first-run machine profiling: measures the model drive once,
        // caches per machine, zero cost on subsequent loads. Must run before
        // any worker pool reads its sizing.
        crate::autotune::init(&path.to_string_lossy());
        let g = Gguf::open(path)?;
        let mut cfg = Q4Config::from_gguf(&g)?;
        let embd_t = g.tensor("token_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("missing token_embd.weight"))?;
        cfg.vocab = embd_t.dims[1] as usize;
        let cuda = if std::env::var_os("TENSORHIVE_Q4_NOGPU").is_some() {
            None
        } else {
            // Enter the device through the readiness gate: a present GPU with
            // a half-populated kernel table is worse than no GPU, because it
            // fails silently mid-forward (v0.2.0 shipped exactly that).
            crate::cuda::Cuda::load_gated("qwen4exp")
                .map_err(|e| anyhow::anyhow!(e))?
                .map(Arc::new)
        };
        let w = Weights { g, cuda };

        let n = cfg.n_layer;
        let mut e = Self {
            cfg,
            w,
            hc_attn_norm: Vec::new(),
            hc_ffn_norm: Vec::new(),
            ssm_a: Vec::new(),
            ssm_dt: Vec::new(),
            ssm_norm: Vec::new(),
            ssm_conv: Vec::new(),
            attn_q_norm: Vec::new(),
            attn_k_norm: Vec::new(),
            idx_q_norm: Vec::new(),
            idx_k_norm: Vec::new(),
            shexp_gate: Vec::new(),
            router_w: Vec::new(),
            ple_norm_key: Vec::new(),
            ple_norm_query: Vec::new(),
            ple_norm_conv: Vec::new(),
            ple_conv_w: Vec::new(),
            hc_head_norm: Vec::new(),
            expv: None,
            devres: None,
            expws: None,
            winws: None,
            winmoe: None,
            dflash_taps: None,
            hcws: None,
            pledev: None,
            gdndev: Vec::new(),
            qsadev: Vec::new(),
            specsnap_state: Vec::new(),
            specsnap_hist: Vec::new(),
            specsnap_ple: None,
            specsnap_cap: 0,
            gdn_graphs: std::sync::Mutex::new(Vec::new()),
            ffn_graphs: std::sync::Mutex::new(Vec::new()),
            layer_graphs: std::sync::Mutex::new(Vec::new()),
            expert_graphs: std::sync::Mutex::new(Vec::new()),
            expert_gate_graphs: std::sync::Mutex::new(Vec::new()),
            devres_graphs: std::sync::Mutex::new(Vec::new()),
            windev_graphs: std::sync::Mutex::new(Vec::new()),
            bf16sh: std::sync::Mutex::new(std::collections::HashMap::new()),
            prev_experts: std::sync::Mutex::new(Vec::new()),
            qsa1_graphs: std::sync::Mutex::new(Vec::new()),
            qsa2_graphs: std::sync::Mutex::new(Vec::new()),
            win_graphs: std::sync::Mutex::new(Vec::new()),
            prewarm: std::sync::Mutex::new(PrewarmState { order: Vec::new(), pos: 0, built: false }),
            pop_path: {
                // benchmark isolation: TENSORHIVE_Q4_POPFILE redirects the
                // popularity profile so measurement runs never read or mutate
                // the live self-improving user profile next to the model
                if let Some(ov) = std::env::var_os("TENSORHIVE_Q4_POPFILE") {
                    std::path::PathBuf::from(ov)
                } else {
                    let mut p = path.as_os_str().to_os_string();
                    p.push(".pop");
                    std::path::PathBuf::from(p)
                }
            },
        };
        for l in 0..n {
            e.hc_attn_norm.push(e.w.vec_f32(&format!("blk.{l}.hc_attn_norm.weight"))?);
            e.hc_ffn_norm.push(e.w.vec_f32(&format!("blk.{l}.hc_ffn_norm.weight"))?);
            if e.cfg.recurrent[l] {
                e.ssm_a.push(e.w.vec_f32(&format!("blk.{l}.ssm_a"))?);
                e.ssm_dt.push(e.w.vec_f32(&format!("blk.{l}.ssm_dt.bias"))?);
                e.ssm_norm.push(e.w.vec_f32(&format!("blk.{l}.ssm_norm.weight"))?);
                e.ssm_conv.push(e.w.vec_f32(&format!("blk.{l}.ssm_conv1d.weight"))?);
            } else {
                e.attn_q_norm.push(e.w.vec_f32(&format!("blk.{l}.attn_q_norm.weight"))?);
                e.attn_k_norm.push(e.w.vec_f32(&format!("blk.{l}.attn_k_norm.weight"))?);
                e.idx_q_norm.push(e.w.vec_f32(&format!("blk.{l}.indexer.q_norm.weight"))?);
                e.idx_k_norm.push(e.w.vec_f32(&format!("blk.{l}.indexer.k_norm.weight"))?);
            }
            e.shexp_gate.push(e.w.vec_f32(&format!("blk.{l}.ffn_gate_inp_shexp.weight"))?);
            e.prev_experts.lock().unwrap().push(Vec::new());
            // Router weights decoded once into anonymous memory: the mmap
            // pages of small dense tensors are evicted under expert streaming
            // pressure, and re-faulting 2MB per layer per token cost ~15ms.
            {
                let t = e.w.t(&format!("blk.{l}.ffn_gate_inp.weight"))?;
                let cols = t.dims[0] as usize;
                let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                let data = e.w.g.tensor_bytes(t)?;
                let mut m = vec![0f32; rows * cols];
                quant::dequant(t.dtype, data, &mut m)
                    .map_err(|err| anyhow::anyhow!("router decode l{l}: {err}"))?;
                e.router_w.push(m);
            }
        }
        if let Some(pl) = e.cfg.ple_layer {
            e.ple_norm_key = e.w.vec_f32(&format!("blk.{pl}.ple_norm_key.weight"))?;
            e.ple_norm_query = e.w.vec_f32(&format!("blk.{pl}.ple_norm_query.weight"))?;
            e.ple_norm_conv = e.w.vec_f32(&format!("blk.{pl}.ple_norm_conv.weight"))?;
            e.ple_conv_w = e.w.vec_f32(&format!("blk.{pl}.ple_conv1d.weight"))?;
        }
        e.hc_head_norm = e.w.vec_f32("output_hc_norm.weight")?;

        // Background file-cache warming of the expert weight regions: cache
        // misses in the decode critical path otherwise pay demand-paging disk
        // latency on first touch. Sequential readahead is an order of
        // magnitude faster than scattered 2MB demand faults.
        if std::env::var_os("TENSORHIVE_Q4_NOWARM").is_none() {
            let mut ranges: Vec<(usize, usize)> = Vec::new(); // (ptr, len)
            for l in 0..e.cfg.n_layer {
                for k in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if let Some(t) = e.w.g.tensor(&format!("blk.{l}.{k}")) {
                        if let Ok(b) = e.w.g.tensor_bytes(t) {
                            ranges.push((b.as_ptr() as usize, b.len()));
                        }
                    }
                }
            }
            if !ranges.is_empty() {
                let ranges = std::sync::Arc::new(ranges);
                let nthreads = 4usize;
                for tid in 0..nthreads {
                    let ranges = ranges.clone();
                    std::thread::spawn(move || {
                        for (base, len) in ranges.iter().copied() {
                            // stripe pages across the warming threads
                            let mut off = tid * 4096;
                            let mut acc = 0u8;
                            while off < len {
                                unsafe { acc = acc.wrapping_add(((base + off) as *const u8).read_volatile()); }
                                off += nthreads * 4096;
                            }
                            std::hint::black_box(acc);
                        }
                    });
                }
            }
        }

        // GPU expert pipeline: weight cache + workspace, when CUDA is live
        // and the user did not opt out.
        if std::env::var_os("TENSORHIVE_Q4_NOEXPGPU").is_none() {
            if let Some(cu) = e.w.cuda.clone() {
                let embd = e.cfg.n_embd * 4;
                let ff = e.cfg.ff_exp * 4;
                let ws = (|| {
                    // q8 slabs: values first, then f32 scales; keep the value
                    // bases 16-byte aligned for the vectorized kernel loads.
                    // embd/ff are byte counts here (elements*4) — q8 sizing
                    // is per-element, hence the /4 back-conversion.
                    let nexp = 9usize;
                    let e_elems = embd / 4;
                    let f_elems = ff / 4;
                    let q8x_vals = (e_elems + 15) & !15;
                    let q8x_sc = (e_elems / 32 + 1) * 4;
                    let q8a_vals = (nexp * f_elems + 15) & !15;
                    let q8a_sc = (nexp * f_elems / 32 + 1) * 4;
                    let gu_bytes = (2 * nexp * f_elems).max(nexp * e_elems) * 4;
                    Some(ExpWorkspace {
                        norm: cu.alloc_buf(embd)?,
                        gate: cu.alloc_buf(ff)?,
                        up: cu.alloc_buf(ff)?,
                        act: cu.alloc_buf(ff)?,
                        sd: cu.alloc_buf(embd)?,
                        ff: cu.alloc_buf(embd)?,
                        gu: cu.alloc_buf(gu_bytes)?,
                        act9: cu.alloc_buf(nexp * ff)?,
                        q8x: cu.alloc_buf(q8x_vals + q8x_sc)?,
                        q8act: cu.alloc_buf(q8a_vals + q8a_sc)?,
                        table: cu.alloc_buf(512)?,
                    })
                })();
                if let Some(ws) = ws {
                    let paths: Vec<std::path::PathBuf> = (0..64)
                        .map(|i| e.w.g.shard_path(i))
                        .take_while(|p| p.is_some())
                        .map(|p| p.unwrap().to_path_buf())
                        .collect();
                    e.expv = Some(std::sync::Arc::new(std::sync::Mutex::new(ExpVram::new(cu.clone(), paths))));
                    e.expws = Some(ws);
                    // device-side routing resolution infrastructure: the mirror
                    // starts empty (all-miss is correct, just slow) and is rebuilt
                    // from the cache state at every token boundary.
                    if std::env::var_os("TENSORHIVE_Q4_DEVRES").is_some() {
                        let nl = e.cfg.n_layer;
                        let mir = cu.alloc_buf(nl * 257 * 3 * 8);
                        let tabs = cu.alloc_buf(64 * 256);
                        let ctrl = cu.alloc_buf(64 * 256);
                        let winseq = cu.alloc_buf(4);
                        if let Some(ws) = &winseq {
                            let seed = 1u32 << 20;
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts((&seed as *const u32) as *const u8, 4)
                            };
                            let _ = cu.upload_bytes(ws, bytes);
                        }
                        // Fallback miss scratch: eight worst-case expert slots,
                        // preallocated outside the cache. Cache admission can
                        // fail once the no-eviction devres cache fills; those
                        // experts are still uploaded and gpu-computed here
                        // instead of silently contributing zero. One set is
                        // sufficient because layer chains execute in one
                        // stream order — a later layer cannot consume scratch
                        // before the earlier layer's gemvs have retired.
                        let mut max_g = 0usize;
                        let mut max_u = 0usize;
                        let mut max_d = 0usize;
                        for l in 0..nl {
                            for (suffix, cols, which) in [
                                ("ffn_gate_exps.weight", e.cfg.n_embd, 0usize),
                                ("ffn_up_exps.weight", e.cfg.n_embd, 1usize),
                                ("ffn_down_exps.weight", e.cfg.ff_exp, 2usize),
                            ] {
                                if let Ok(t) = e.w.t(&format!("blk.{l}.{suffix}")) {
                                    // Expert tensors are 3D [cols, rows, n_expert];
                                    // one scratch expert needs rows only, not the
                                    // whole expert span.
                                    let rows = t.dims[1] as usize;
                                    if let Ok(rb) = quant::nbytes(t.dtype, cols) {
                                        let len = conv_len(t.dtype, rows * rb, cols);
                                        match which {
                                            0 => max_g = max_g.max(len),
                                            1 => max_u = max_u.max(len),
                                            _ => max_d = max_d.max(len),
                                        }
                                    }
                                }
                            }
                        }
                        let miss_gstride = (max_g + 255) & !255;
                        let miss_ustride = (max_u + 255) & !255;
                        let miss_dstride = (max_d + 255) & !255;
                        let miss_slot_stride = miss_gstride + miss_ustride + miss_dstride;
                        let miss_scratch = cu.alloc_buf(miss_slot_stride * 8);
                        let pinring = cu.pinned_alloc(64 * 512);
                        // per-layer-slot cpu-miss arena: the layer's expert
                        // input followed by eight embd-sized out slots, one
                        // per possible miss position
                        let pd_stride = 9 * e.cfg.n_embd * 4;
                        let pindata = cu.pinned_alloc(64 * pd_stride);
                        if let (Some(mir), Some(tabs), Some(ctrl), Some(winseq), Some(miss_scratch)) = (mir, tabs, ctrl, winseq, miss_scratch) {
                            if !pinring.is_null() && !pindata.is_null() {
                                unsafe { std::ptr::write_bytes(pinring, 0, 64 * 512) };
                                unsafe { std::ptr::write_bytes(pindata, 0, 64 * pd_stride) };
                                e.devres = Some(std::sync::Arc::new(DevRes {
                                    mirror: mir,
                                    tabs,
                                    ctrl,
                                    winseq,
                                    miss_scratch,
                                    miss_gstride,
                                    miss_ustride,
                                    miss_slot_stride,
                                    pinring,
                                    pindata,
                                    pindata_stride: pd_stride,
                                    mirror_host: std::sync::Mutex::new(vec![0u64; nl * 257 * 3]),
                                    mirror_dirty: std::sync::atomic::AtomicBool::new(true),
                                    watcher_started: std::sync::atomic::AtomicBool::new(false),
                                    disabled: std::sync::atomic::AtomicBool::new(false),
                                }));
                                eprintln!("[qwen4exp] device-side routing resolution enabled");
                            }
                        }
                    }

                    // hc-chain workspace + per-layer norm gamma uploads
                let hce = e.cfg.n_embd * e.cfg.hc;
                let hclr = e.cfg.hc_lr;
                let hcw = (|| {
                    Some(HcWorkspace {
                        res: cu.alloc_buf(hce * 4)?,
                        xn: cu.alloc_buf(hce * 4)?,
                        lo_inj: cu.alloc_buf((hclr + e.cfg.hc + 8) * 4)?,
                        lo: cu.alloc_buf((hclr + 8) * 4)?,
                        gate: cu.alloc_buf(hce * 4)?,
                        mixed: cu.alloc_buf(e.cfg.n_embd * 4)?,
                        proj: cu.alloc_buf(16384 * 4)?,
                        proj2: cu.alloc_buf(1024 * 4)?,
                        rlogits: cu.alloc_buf(4 * 260 * 4)?,
                        convout: cu.alloc_buf(8192 * 4)?,
                        recout: cu.alloc_buf(4096 * 4)?,
                        attnout: cu.alloc_buf(2048 * 4)?,
                        gammas: Vec::new(),
                        pin: std::ptr::null_mut(),
                        pin_floats: 0,
                        qout: cu.alloc_buf(e.cfg.n_head * e.cfg.head_dim * 4)?,
                        gout: cu.alloc_buf(e.cfg.n_head * e.cfg.head_dim * 4)?,
                        posd: cu.alloc_buf(4)?,
                        q8v: cu.alloc_buf(8192 + 64)?,
                        q8s: cu.alloc_buf((8192 / 32 + 8) * 4)?,
                    })
                })();
                if let Some(mut hcw) = hcw {
                    let pin_floats = 16384 + 1024 + e.cfg.n_embd + e.cfg.hc_lr + e.cfg.hc + 64;
                    hcw.pin = cu.alloc_pinned(pin_floats * 4).unwrap_or(std::ptr::null_mut());
                    hcw.pin_floats = if hcw.pin.is_null() { 0 } else { pin_floats };
                    let mut ok = true;
                    for l in 0..e.cfg.n_layer {
                        for src in [&e.hc_attn_norm[l], &e.hc_ffn_norm[l]] {
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
                            };
                            match cu.alloc_buf(src.len() * 4) {
                                Some(buf) => {
                                    if cu.upload_bytes(&buf, bytes) {
                                        hcw.gammas.push(buf);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok && hcw.gammas.len() == 2 * e.cfg.n_layer {
                        e.hcws = Some(hcw);
                        let ww = (|| {
                            Some(WinWorkspace {
                                res_w: cu.alloc_buf(8 * hce * 4)?,
                                xn_w: cu.alloc_buf(8 * hce * 4)?,
                                lo_inj_w: cu.alloc_buf(8 * 264 * 4)?,
                                lo_w: cu.alloc_buf(8 * 264 * 4)?,
                                mixed_w: cu.alloc_buf(8 * e.cfg.n_embd * 4)?,
                                q8v_w: cu.alloc_buf(8 * (8192 + 64))?,
                                q8s_w: cu.alloc_buf(8 * (8192 / 32 + 8) * 4)?,
                                proj_w: cu.alloc_buf(8 * 16384 * 4)?,
                                proj2_w: cu.alloc_buf(8 * 1024 * 4)?,
                                convout_w: cu.alloc_buf(8 * 8192 * 4)?,
                                recout_w: cu.alloc_buf(8 * 4096 * 4)?,
                                attnout_w: cu.alloc_buf(8 * 2048 * 4)?,
                                router_w: cu.alloc_buf(8 * 1024 * 4)?,
                                router_pin: cu.alloc_pinned(8 * 1024 * 4).map(|p| p as usize).unwrap_or(0),
                            })
                        })();
                        e.winws = ww;
                        if std::env::var_os("TENSORHIVE_Q4_TAPDUMP").is_some()
                            || std::env::var_os("TENSORHIVE_Q4_DFLASH").is_some()
                            || std::env::var("TENSORHIVE_Q4_SPECDRAFT").ok().as_deref() == Some("dflash")
                        {
                            e.dflash_taps = cu.alloc_buf(8 * 5 * e.cfg.n_embd * 4);
                            if e.dflash_taps.is_some() {
                                eprintln!("[qwen4exp] DFlash2 tap capture enabled");
                            } else {
                                eprintln!("[qwen4exp] WARNING: DFlash2 tap capture alloc failed");
                            }
                        }
                        let ffw = e.cfg.ff_exp;
                        let embdw = e.cfg.n_embd;
                        e.winmoe = (|| {
                            Some(WinMoeWs {
                                q8x: cu.alloc_buf(8 * embdw)?,
                                q8xd: cu.alloc_buf(8 * (embdw / 32 + 8) * 4)?,
                                gu: cu.alloc_buf(8 * 66 * ffw * 4)?,
                                q8a: cu.alloc_buf(8 * 33 * ffw)?,
                                q8ad: cu.alloc_buf(8 * 33 * (ffw / 32) * 4)?,
                                down: cu.alloc_buf(8 * 33 * embdw * 4)?,
                                moeout: cu.alloc_buf(8 * embdw * 4)?,
                                table: cu.alloc_buf(2048)?,
                            })
                        })();
                        if e.winmoe.is_none() {
                            eprintln!("[qwen4exp] winmoe workspace alloc failed — positions-batch moe disabled");
                        }
                        eprintln!("[qwen4exp] hc device-chain enabled");
                    }
                }
                // per-GDN-layer recurrent state and small weights on device
                if e.hcws.is_some() {
                    let cfg = &e.cfg;
                    let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
                    let dc = cfg.ssm_d_conv;
                    let hd = cfg.ssm_d_state;
                    let nvh = cfg.ssm_dt_rank;
                    let mut allocs: Vec<Option<GdnDev>> = Vec::new();
                    let mut good = true;
                    for l in 0..cfg.n_layer {
                        if !cfg.recurrent[l] {
                            allocs.push(None);
                            continue;
                        }
                        let gi = e.gdn_idx(l);
                        let mk = |src: &[f32]| -> Option<crate::cuda::DevBuf> {
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
                            };
                            let buf = cu.alloc_buf(src.len() * 4)?;
                            if cu.upload_bytes(&buf, bytes) {
                                Some(buf)
                            } else {
                                None
                            }
                        };
                        let zeros = vec![0f32; conv_ch * (dc - 1)];
                        let zstate = vec![0f32; nvh * hd * hd];
                        let st = (|| {
                            Some(GdnDev {
                                hist: mk(&zeros)?,
                                state: mk(&zstate)?,
                                convw: mk(&e.ssm_conv[gi])?,
                                dt: mk(&e.ssm_dt[gi])?,
                                aa: mk(&e.ssm_a[gi])?,
                                gamma: mk(&e.ssm_norm[gi])?,
                            })
                        })();
                        if st.is_none() {
                            good = false;
                        }
                        allocs.push(st);
                    }
                    if good {
                        let n = allocs.iter().filter(|a| a.is_some()).count();
                        eprintln!("[qwen4exp] device recurrence state for {n} GDN layers");
                        e.gdndev = allocs;
                    }
                    // speculative rollback snapshot buffers — position slots
                    // 0..nposcap-2 per GDN layer (the final window position
                    // never needs one: full acceptance means no rollback)
                    if std::env::var_os("TENSORHIVE_Q4_SPEC").is_some() {
                        let nposcap = Self::spec_nposcap();
                        let mut sst: Vec<Option<crate::cuda::DevBuf>> = Vec::new();
                        let mut shst: Vec<Option<crate::cuda::DevBuf>> = Vec::new();
                        let mut ok = true;
                        for l in 0..cfg.n_layer {
                            if !cfg.recurrent[l] {
                                sst.push(None);
                                shst.push(None);
                                continue;
                            }
                            let stslots = (nposcap - 1) * nvh * hd * hd * 4;
                            let hslots = (nposcap - 1) * conv_ch * (dc - 1) * 4;
                            match (cu.alloc_buf(stslots), cu.alloc_buf(hslots)) {
                                (Some(a), Some(b)) => {
                                    sst.push(Some(a));
                                    shst.push(Some(b));
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            let mb = (nposcap - 1) * (nvh * hd * hd + conv_ch * (dc - 1)) * 4
                                * cfg.recurrent.iter().filter(|&&r| r).count() / 1048576;
                            eprintln!("[qwen4exp] spec rollback snapshots: {} MB cap npos{nposcap}", mb);
                            e.specsnap_state = sst;
                            e.specsnap_hist = shst;
                            e.specsnap_cap = nposcap;
                        } else {
                            eprintln!("[qwen4exp] WARNING: spec snapshot alloc failed — speculative verify disabled");
                        }
                    }
                }
                // per-QSA-layer attention caches and norm gammas on device
                if e.hcws.is_some() {
                    let cfg = &e.cfg;
                    let cap = cfg.idx_top_k.min(2048);
                    // extended device capacity: the sparse regime keeps writing
                    // kv rows on device up to this horizon so attention can run
                    // as an indexed kernel over host-selected positions instead
                    // of the host-side scan. Memory cost ~4KB/position/layer.
                    let devcap = std::env::var("TENSORHIVE_Q4_QSADEVCAP")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(8192)
                        .max(cap);
                    let kvrow = cfg.n_head_kv * cfg.head_dim;
                    let mut allocs: Vec<Option<QsaDev>> = Vec::new();
                    let mut good = true;
                    for l in 0..cfg.n_layer {
                        if cfg.recurrent[l] {
                            allocs.push(None);
                            continue;
                        }
                        let ai = e.attn_idx(l);
                        let mk = |src: &[f32]| -> Option<crate::cuda::DevBuf> {
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
                            };
                            let buf = cu.alloc_buf(src.len() * 4)?;
                            if cu.upload_bytes(&buf, bytes) {
                                Some(buf)
                            } else {
                                None
                            }
                        };
                        let st = (|| {
                            Some(QsaDev {
                                kvk: cu.alloc_buf(devcap * kvrow * 4)?,
                                kvv: cu.alloc_buf(devcap * kvrow * 4)?,
                                idxk: cu.alloc_buf(devcap * cfg.idx_dim * 4)?,
                                qn: mk(&e.attn_q_norm[ai])?,
                                kn: mk(&e.attn_k_norm[ai])?,
                                part: cu.alloc_buf(cfg.n_head * 17 * (cfg.head_dim + 2) * 4 * 8)?,
                                posidx: cu.alloc_buf((1 + 2176) * 4)?,
                            })
                        })();
                        if st.is_none() {
                            good = false;
                        }
                        allocs.push(st);
                    }
                    if good {
                        let n = allocs.iter().filter(|a| a.is_some()).count();
                        eprintln!("[qwen4exp] device attention state for {n} QSA layers (cap {cap}, devcap {devcap})");
                        e.qsadev = allocs;
                    }
                }
                // PLE device state: projections, norms and weights resident so
                // the whole per-layer-embedding stage runs as a device chain
                // with zero host round trips. Requires bf16 projections (the
                // gemv kernel decodes bf16) — anything else stays host-side.
                if e.hcws.is_some() {
                    if let Some(pl) = e.cfg.ple_layer {
                        let cfg = &e.cfg;
                        let hcd = cfg.n_embd * cfg.hc;
                        let hist = (cfg.ple_conv_kern.max(1) - 1) * cfg.ple_ngram.max(1);
                        let embd_in = cfg.ple_head_dim * cfg.ple_heads;
                        let mk = |src: &[f32]| -> Option<crate::cuda::DevBuf> {
                            let bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4)
                            };
                            let buf = cu.alloc_buf(src.len() * 4)?;
                            if cu.upload_bytes(&buf, bytes) {
                                Some(buf)
                            } else {
                                None
                            }
                        };
                        let wup = |name: &str| -> Option<(crate::cuda::DevBuf, usize, usize)> {
                            let t = e.w.t(name).ok()?;
                            if t.dtype != quant::GGML_TYPE_BF16 {
                                return None;
                            }
                            let cols = t.dims[0] as usize;
                            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                            let data = e.w.g.tensor_bytes(t).ok()?;
                            let buf = cu.alloc_buf(data.len())?;
                            if cu.upload_bytes(&buf, data) {
                                Some((buf, rows, cols))
                            } else {
                                None
                            }
                        };
                        let pd = (|| {
                            let (keyw, key_rows, key_cols) = wup(&format!("blk.{pl}.ple_key.weight"))?;
                            let (valw, val_rows, val_cols) = wup(&format!("blk.{pl}.ple_value.weight"))?;
                            Some(PleDev {
                                emb: cu.alloc_buf(embd_in * 4)?,
                                key: cu.alloc_buf(hcd * 4)?,
                                val: cu.alloc_buf(cfg.n_embd * 4)?,
                                keyn: cu.alloc_buf(hcd * 4)?,
                                qryn: cu.alloc_buf(hcd * 4)?,
                                gated: cu.alloc_buf(hcd * 4)?,
                                normc: cu.alloc_buf(hcd * 4)?,
                                gate: cu.alloc_buf(cfg.hc * 4)?,
                                convst: cu.alloc_buf(hcd * hist * 4)?,
                                keyw,
                                valw,
                                convw: mk(&e.ple_conv_w)?,
                                gkey: mk(&e.ple_norm_key)?,
                                gqry: mk(&e.ple_norm_query)?,
                                gconv: mk(&e.ple_norm_conv)?,
                                key_rows,
                                key_cols,
                                val_rows,
                                val_cols,
                                hist,
                            })
                        })();
                        if pd.is_some() && std::env::var_os("TENSORHIVE_Q4_NOPLEDEV").is_none() {
                            eprintln!("[qwen4exp] device PLE chain enabled");
                            e.pledev = pd;
                        } else {
                            if pd.is_some() {
                                eprintln!("[qwen4exp] device PLE disabled by env — host PLE");
                            } else {
                                eprintln!("[qwen4exp] device PLE alloc failed — host PLE fallback");
                            }
                        }
                        if std::env::var_os("TENSORHIVE_Q4_SPEC").is_some() {
                            if let Some(pd) = e.pledev.as_ref() {
                                let nposcap = Self::spec_nposcap();
                                let bytes = (nposcap - 1) * hcd * pd.hist * 4;
                                e.specsnap_ple = cu.alloc_buf(bytes);
                                if e.specsnap_ple.is_none() {
                                    eprintln!("[qwen4exp] WARNING: spec PLE snapshot alloc failed — speculative verify disabled");
                                }
                            }
                        }
                    }
                }
                } else {
                    eprintln!("[qwen4exp] expert workspace alloc failed — CPU experts");
                }
            }
        }
        // Eager dense-weight warmup: the big per-layer projections would
        // otherwise upload lazily inside the first token's chain syncs,
        // serializing megabytes of memcpy against the critical path. Doing it
        // here overlaps the copies across worker threads and moves the cost
        // into load time, which users tolerate far better than token latency.
        if let Some(cu) = &e.w.cuda {
            if std::env::var_os("TENSORHIVE_Q4_NOWARMUP").is_none() {
                let tw = std::time::Instant::now();
                // resolve byte slices up front: the mmap outlives the joined
                // workers, so the raw pointers stay valid for the warmup
                // Every per-layer gemv weight plus the output head: the lazy
                // first-use upload would otherwise serialize megabytes of
                // memcpy inside the first token's chains (~7 ms per layer).
                // Expert superblocks stay lazy (they are the 20 GB tier the
                // expert cache manages); dtypes without a gemv kernel (the
                // BF16 indexer projections use f32 shadows) are skipped.
                let mut jobs: Vec<(String, usize, usize, u32, usize, usize)> = Vec::new();
                for t in &e.w.g.tensors {
                    let per_layer = t.name.starts_with("blk.");
                    let head = t.name == "output.weight";
                    if !(per_layer || head) {
                        continue;
                    }
                    if !t.name.ends_with(".weight") || t.name.contains("_exps") {
                        continue;
                    }
                    if !crate::cuda::gemv_kernel_supported(t.dtype) {
                        continue;
                    }
                    let cols = t.dims[0] as usize;
                    let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                    if let Ok(b) = e.w.g.tensor_bytes(t) {
                        jobs.push((t.name.clone(), rows, cols, t.dtype, b.as_ptr() as usize, b.len()));
                    }
                }
                let jobs = std::sync::Arc::new(std::sync::Mutex::new(jobs.into_iter()));
                let mut handles = Vec::new();
                for _ in 0..3 {
                    let cu = cu.clone();
                    let jobs = jobs.clone();
                    handles.push(std::thread::spawn(move || loop {
                        let job = {
                            let mut j = jobs.lock().unwrap();
                            j.next()
                        };
                        let Some((name, rows, cols, dtype, ptr, len)) = job else { break };
                        let b = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                        cu.preload_quant_weight(&name, rows, cols, dtype, b);
                    }));
                }
                for h in handles {
                    h.join().ok();
                }
                eprintln!("[qwen4exp] dense weights warmed in {:.1}s", tw.elapsed().as_secs_f32());
            }
        }
                // persisted popularity: counts survive process restarts, so the
        // prewarm order is available from the first token of later runs.
        // Merged additively — the static counters accumulate across both.
        if let Ok(bytes) = std::fs::read(&e.pop_path) {
            if bytes.len() >= 12 && &bytes[0..5] == b"Q4POP" {
                let nl = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
                let ne = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                if nl == e.cfg.n_layer && ne == e.cfg.n_expert && bytes.len() >= 13 + nl * ne * 4 {
                    let mut loaded = 0usize;
                    for l in 0..nl {
                        for x in 0..ne {
                            let off = 13 + (l * ne + x) * 4;
                            let c = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                            if c > 0 {
                                let idx = l * 512 + x.min(511);
                                if idx < POP_COUNT.len() {
                                    POP_COUNT[idx].fetch_add(c, std::sync::atomic::Ordering::Relaxed);
                                    loaded += 1;
                                }
                            }
                        }
                    }
                    if loaded > 0 {
                        eprintln!("[qwen4exp] popularity loaded: {loaded} nonzero experts");
                    }
                    // popularity pinning: freeze the routing head into the
                    // resident set. top-K per layer sized to ~85% of the cache
                    // budget; the clock eviction skips pinned entries, so the
                    // head can never be thrashed out by tail misses.
                    if std::env::var_os("TENSORHIVE_Q4_NOPIN").is_none() {
                        let k_per_layer: usize = std::env::var("TENSORHIVE_Q4_PIN_K")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(120);
                        let mut pinned = 0usize;
                        let pin_sink: std::collections::HashSet<(usize, usize)> = {
                            let mut s = std::collections::HashSet::new();
                            for l in 0..e.cfg.n_layer {
                                let mut v: Vec<(u32, usize)> = (0..e.cfg.n_expert)
                                    .filter_map(|x| {
                                        let idx = l * 512 + x.min(511);
                                        if idx < POP_COUNT.len() {
                                            let c = POP_COUNT[idx].load(std::sync::atomic::Ordering::Relaxed);
                                            if c > 0 { Some((c, x)) } else { None }
                                        } else {
                                            None
                                        }
                                    })
                                    .collect();
                                v.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                                for (_, x) in v.into_iter().take(k_per_layer) {
                                    s.insert((l, x));
                                    pinned += 1;
                                }
                            }
                            s
                        };
                        if let Some(ev) = &e.expv {
                            if let Ok(mut cache) = ev.lock() {
                                cache.pin_set = pin_sink;
                            }
                        }
                        if pinned > 0 {
                            eprintln!("[qwen4exp] popularity pinning: {pinned} experts frozen ({k_per_layer}/layer)");
                        }
                    }
                }
            }
        }
        // Shared experts are a correctness invariant, not an optimization:
        // route_resolve copies their device pointers unconditionally, so an
        // evicted shared expert means a null-pointer GEMV and a dead CUDA
        // context. Pin every layer's shared expert permanently — independent
        // of TENSORHIVE_Q4_NOPIN, which only governs the popularity heuristic.
        if let Some(ev) = &e.expv {
            if let Ok(mut cache) = ev.lock() {
                for l in 0..e.cfg.n_layer {
                    cache.pin_set.insert((l, usize::MAX));
                }
            }
        }
        if std::env::var_os("TENSORHIVE_Q4_CENSUS").is_some() {
            let cfgc = &e.cfg;
            eprintln!("[census] layers{} embd{} heads{}/{} hd{} idxh{} idxd{} idxtop{} rec{} nexp{} used{} ffexp{} shexp{} vocab{} hc{} hclr{}",
                cfgc.n_layer, cfgc.n_embd, cfgc.n_head, cfgc.n_head_kv, cfgc.head_dim,
                cfgc.idx_heads, cfgc.idx_dim, cfgc.idx_top_k,
                cfgc.recurrent[..8].iter().map(|r| if *r { 'R' } else { 'A' }).collect::<String>(),
                cfgc.n_expert, cfgc.n_expert_used, cfgc.ff_exp, cfgc.ff_shexp, cfgc.vocab, cfgc.hc, cfgc.hc_lr);
            // census: walk candidate tensor names per layer 0 plus global
            let mut names: Vec<String> = vec!["token_embd.weight".into(), "output.weight".into(), "output_norm.weight".into()];
            // scan full tensor list for layer-0 (recurrent) and layer-3 (attention) shapes
            {
                let mut blk0: Vec<String> = Vec::new();
                let mut blk3: Vec<String> = Vec::new();
                // tensor list is not directly iterable; probe by known suffixes plus generic scan via tensor()
                // fallback: enumerate by probing index suffixed names we know from gguf dumps of qwen3-next arch
                for suf in ["ssm_in.weight","ssm_out.weight","ssm_conv1d.weight","ssm_dt.weight","ssm_a","ssm_norm.weight","ssm_beta.weight","attn_norm.weight","ffn_norm.weight","post_attention_norm.weight"] {
                    blk0.push(format!("blk.0.{suf}"));
                }
                for suf in ["attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","attn_qkv.weight","attn_norm.weight","ffn_norm.weight","attn_gate.weight","attn_q_norm.weight","attn_k_norm.weight","attn_indexer_q.weight","attn_indexer_k.weight","attn_indexer_wk.weight","attn_indexer_weights_norm.weight","attn_indexer_rotary.weight","attn_indexer_b.weight"] {
                    blk3.push(format!("blk.3.{suf}"));
                }
                names.extend(blk0); names.extend(blk3);
            }
            for suf in ["attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","attn_norm.weight",
                        "ffn_norm.weight","ffn_gate_inp.weight","ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight",
                        "ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",
                        "attn_qkv.weight","attn_gate.weight","ssm_in.weight","ssm_out.weight","ssm_conv1d.weight",
                        "attn_indexer_q.weight","attn_indexer_k.weight","attn_indexer_wk.weight"] {
                names.push(format!("blk.0.{suf}"));
            }
            let mut dense_l0: usize = 0;
            let mut exp_l0: usize = 0;
            for nm in &names {
                if let Some(ti) = e.w.g.tensor(nm) {
                    let nb = e.w.g.tensor_nbytes(ti).unwrap_or(0);
                    let isexp = nm.contains("exps");
                    if isexp { exp_l0 += nb; } else { dense_l0 += nb; }
                    eprintln!("[census] {nm} dt{} dims{:?} {:.1} MB", ti.dtype, ti.dims, nb as f64/1e6);
                }
            }
            eprintln!("[census] layer0 dense {:.1} MB | layer0 experts {:.1} MB", dense_l0 as f64/1e6, exp_l0 as f64/1e6);
        }
        e.expert_slab_init();
        Ok(e)
    }

    /// compact index into the per-type weight vectors
    fn gdn_idx(&self, l: usize) -> usize {
        self.cfg.recurrent[..l].iter().filter(|&&r| r).count()
    }
    fn attn_idx(&self, l: usize) -> usize {
        self.cfg.recurrent[..l].iter().filter(|&&r| !r).count()
    }

    // ---- hyper-connection machinery -------------------------------------

    /// Grouped per-stream RMS norm with [n_embd, hc] gamma (element (d, s)
    /// at s*n_embd + d). Input/output flat [hc_dim], stream-major.
    fn hc_grouped_norm(&self, x_flat: &[f32], gamma: &[f32]) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc;
        let mut out = vec![0f32; x_flat.len()];
        for s in 0..hc {
            let row = &x_flat[s * n_embd..(s + 1) * n_embd];
            let g = &gamma[s * n_embd..(s + 1) * n_embd];
            rms_norm_into(row, g, self.cfg.eps, &mut out[s * n_embd..(s + 1) * n_embd]);
        }
        out
    }

    /// Device-chain variant of hc_mix: norm, the down/up projections and the
    /// gate mix run back-to-back on the compute stream behind a single sync.
    /// Falls back to None when any piece is unavailable; exact same math as
    /// the host path up to float rounding in the transcendentals.
    fn hc_upload_res(ws: &HcWorkspace, cu: &crate::cuda::Cuda, res_flat: &[f32]) -> Option<()> {
        let res_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(res_flat.as_ptr() as *const u8, res_flat.len() * 4)
        };
        if !cu.upload_bytes(&ws.res, res_bytes) {
            return None;
        }
        Some(())
    }

    /// Launch the hyper-connection mixing chain on the compute stream without
    /// syncing: norm, down+inject gemv, silu, up gemv, gate-mix. Callers append
    /// further dependent launches (e.g. attention projections) before the sync
    /// so the whole per-layer prologue costs one host round trip.
    fn hc_chain_launch(
        &self,
        res_flat: &[f32],
        l: usize,
        ffn: bool,
        down_inject_name: &str,
        up_name: &str,
    ) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        Self::hc_upload_res(ws, cu, res_flat)?;
        self.hc_chain_kernels(l, ffn, down_inject_name, up_name)
    }

    /// The launch-only part of the mixing chain: assumes the residual streams
    /// are already uploaded into the workspace. Graph-capturable.
    fn hc_chain_kernels(
        &self,
        l: usize,
        ffn: bool,
        down_inject_name: &str,
        up_name: &str,
    ) -> Option<()> {
        static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SKIP.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPHC").is_some()) {
            return Some(());
        }
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;

        // weight device pointers (resident via cache)
        let dt = self.w.t(down_inject_name).ok()?;
        let ut = self.w.t(up_name).ok()?;
        let db = self.w.g.tensor_bytes(dt).ok()?;
        let ub = self.w.g.tensor_bytes(ut).ok()?;
        let d_cols = dt.dims[0] as usize;
        let d_rows: usize = dt.dims[1..].iter().product::<u64>() as usize;
        let u_cols = ut.dims[0] as usize;
        let u_rows: usize = ut.dims[1..].iter().product::<u64>() as usize;
        let dwptr = cu.quant_weight_ptr(down_inject_name, d_rows, d_cols, dt.dtype, db)?;
        let uwptr = cu.quant_weight_ptr(up_name, u_rows, u_cols, ut.dtype, ub)?;

        // 1. grouped rmsnorm, one block per stream
        let gamma = &ws.gammas[l * 2 + usize::from(ffn)];
        {
            let mut a_res = ws.res.ptr();
            let mut a_g = gamma.ptr();
            let mut a_xn = ws.xn.ptr();
            let mut a_e = n_embd as i32;
            let mut a_eps = cfg.eps;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_res),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if !cu.launch("hc_norm", hc as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // Q09 fused path: down+silu and up+mix each collapse into a single
        // kernel — five chain nodes become three. The fusion is bitwise-exact
        // ONLY for the configuration it replicates: q8_0 weights, default
        // gemv env knobs (the up projection must dispatch to v2_rb2 numerics,
        // the down one to splitk-v1). Any non-default knob falls back to the
        // unfused sequence, which honors them.
        static HCFUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fused_ok = *HCFUSE.get_or_init(|| {
            std::env::var_os("TENSORHIVE_Q4_NOHCFUSE").is_none()
                && std::env::var_os("TENSORHIVE_GEMV_WARPS").is_none()
                && std::env::var_os("TENSORHIVE_NO_Q8V2").is_none()
                && std::env::var_os("TENSORHIVE_Q4_NORB2").is_none()
        }) && dt.dtype == crate::quant::GGML_TYPE_Q8_0
            && ut.dtype == crate::quant::GGML_TYPE_Q8_0
            && d_cols % 32 == 0
            && u_cols % 32 == 0
            && hc == 4;
        if fused_ok {
            // 2+3. down+inject projection with the silu epilogue fused: rows
            // below hc_lr land in lo[] silu'd, inject rows raw in the tail
            let rb_d = crate::quant::nbytes(dt.dtype, d_cols).ok()?;
            let mut a_w = dwptr;
            let mut a_x = ws.xn.ptr();
            let mut a_lo = ws.lo.ptr();
            let mut a_li = ws.lo_inj.ptr();
            let mut a_rows = d_rows as i32;
            let mut a_cols = d_cols as i32;
            let mut a_rb = rb_d as i32;
            let mut a_nb = (rb_d / 34) as i32;
            let mut a_hclr = hclr as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_lo),
                crate::cuda::Cuda::arg_ptr(&mut a_li),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_hclr),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            if !cu.launch("hc_downlo", d_rows as u32, 128, 0, &mut args) {
                return None;
            }
            // 4+5. up projection with the stream mix fused: warp per output
            // position, gate never materialized
            let rb_u = crate::quant::nbytes(ut.dtype, u_cols).ok()?;
            let mut a_w = uwptr;
            let mut a_x = ws.lo.ptr();
            let mut a_xn = ws.xn.ptr();
            let mut a_m = ws.mixed.ptr();
            let mut a_rows = u_rows as i32;
            let mut a_cols = u_cols as i32;
            let mut a_rb = rb_u as i32;
            let mut a_nb = (rb_u / 34) as i32;
            let mut a_e = n_embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_ptr(&mut a_m),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            let grid = ((n_embd + 3) / 4) as u32;
            if !cu.launch("hc_upmix", grid, 128, 0, &mut args) {
                return None;
            }
            return Some(());
        }
        // 2. down+inject projection: rows (hc_lr+hc), cols hc*embd
        if !cu.gemv_dev_raw_float(dwptr, d_rows, d_cols, dt.dtype, &ws.xn, &ws.lo_inj) {
            return None;
        }
        // 3. lo = silu(lo_inj * inv) elementwise
        {
            let mut a_li = ws.lo_inj.ptr();
            let mut a_lo = ws.lo.ptr();
            let mut a_n = hclr as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_li),
                crate::cuda::Cuda::arg_ptr(&mut a_lo),
                crate::cuda::Cuda::arg_i32(&mut a_n),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            if !cu.launch("hc_lo", ((hclr + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 4. up projection: rows hc*embd, cols hc_lr
        if !cu.gemv_dev_raw_float(uwptr, u_rows, u_cols, ut.dtype, &ws.lo, &ws.gate) {
            return None;
        }
        // 5. gate mix into mixed[embd]
        {
            let mut a_xn = ws.xn.ptr();
            let mut a_g = ws.gate.ptr();
            let mut a_m = ws.mixed.ptr();
            let mut a_e = n_embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_m),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            if !cu.launch("hc_gatemix", ((n_embd + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        Some(())
    }

    /// Capturable ffn-side kernel sequence: hc mixing chain plus the router
    /// projection, both reading device-resident state.
    fn ffn_chain_tail(&self, l: usize) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        self.hc_chain_kernels(
            l,
            true,
            &format!("blk.{l}.hc_ffn_down_inject.weight"),
            &format!("blk.{l}.hc_ffn_up.weight"),
        )?;
        let rn = format!("blk.{l}.ffn_gate_inp.weight");
        let rt = self.w.t(&rn).ok()?;
        let rb = self.w.g.tensor_bytes(rt).ok()?;
        let r_cols = rt.dims[0] as usize;
        let r_rows: usize = rt.dims[1..].iter().product::<u64>() as usize;
        if r_rows > 1024 {
            return None;
        }
        let rwptr = cu.quant_weight_ptr(&rn, r_rows, r_cols, rt.dtype, rb)?;
        if !cu.gemv_dev_raw_float(rwptr, r_rows, r_cols, rt.dtype, &ws.mixed, &ws.proj2) {
            return None;
        }
        Some(())
    }

    /// FFN-side prologue behind one sync: the hc mixing chain plus the router
    /// projection reading the device-resident mixed vector. The router matvec
    /// is memory-bound on the host (~80MB/token streamed across layers) while
    /// the GPU executes it in microseconds inside the chain.
    /// Returns (router_logits, mixed, inject).
    fn ffn_router_chain(&self, res_flat: &[f32], l: usize) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;

        Self::hc_upload_res(ws, cu, res_flat)?;

        let r_rows = cfg.n_expert;
        let ran = self.run_maybe_graphed(&self.ffn_graphs, l, cu, |eng| {
            eng.ffn_chain_tail(l)
        });
        if !ran {
            return None;
        }

        if !cu.sync_dev() {
            return None;
        }
        let mut logits = vec![0f32; r_rows];
        let mut mixed = vec![0f32; n_embd];
        let mut lo_inj = vec![0f32; hclr + hc];
        let total = r_rows + n_embd + hclr + hc;
        if !ws.pin.is_null() && total <= ws.pin_floats {
            let p = ws.pin as *mut f32;
            let mut off = 0usize;
            let mut ok = true;
            for (src, n) in [
                (ws.proj2.ptr(), r_rows),
                (ws.mixed.ptr(), n_embd),
                (ws.lo_inj.ptr(), hclr + hc),
            ] {
                if ok && cu.download_pin(src, unsafe { p.add(off) }, n) {
                    off += n;
                } else {
                    ok = false;
                }
            }
            if !ok {
                return None;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(p, logits.as_mut_ptr(), r_rows);
                std::ptr::copy_nonoverlapping(p.add(r_rows), mixed.as_mut_ptr(), n_embd);
                std::ptr::copy_nonoverlapping(p.add(r_rows + n_embd), lo_inj.as_mut_ptr(), hclr + hc);
            }
        } else {
            if !cu.download(&ws.proj2, &mut logits) {
                return None;
            }
            if !cu.download(&ws.mixed, &mut mixed) {
                return None;
            }
            if !cu.download(&ws.lo_inj, &mut lo_inj) {
                return None;
            }
        }
        let inject: Vec<f32> = lo_inj[hclr..hclr + hc].iter().map(|v| v * inv).collect();
        Some((logits, mixed, inject))
    }

    /// Entire GDN layer behind one host sync: hc chain, fused projections,
    /// conv, the gated delta-rule recurrence with device-resident state, and
    /// the output projection. Returns (attn_out, inject). Falls back to None
    /// on any missing piece — callers chain the host paths. State correctness
    /// note: once a layer ran on device, its host-side state is stale, so the
    /// fallback is only sound for deterministic structural failures (missing
    /// kernels/allocations), which is the only realistic failure mode here.
    fn gdn_full_chain(&self, res_flat: &[f32], l: usize, reset: bool) -> Option<(Vec<f32>, Vec<f32>)> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let gd = self.gdndev.get(l)?.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;
        let hd = cfg.ssm_d_state;
        let nkh = cfg.ssm_n_group;
        let nvh = cfg.ssm_dt_rank;
        let key_dim = hd * nkh;
        let val_dim = hd * nvh;
        let conv_ch = key_dim * 2 + val_dim;
        let qkvz_rows = conv_ch + val_dim;
        let n_embd = cfg.n_embd;

        // upload outside any capture: the host source vector is reallocated
        // per token, while a captured copy node would bake its address.
        let t_up = std::time::Instant::now();
        Self::hc_upload_res(ws, cu, res_flat)?;
        CH_UPL_NS.fetch_add(t_up.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        // session-start state reset, ordered before use on the same stream —
        // also outside the capture so the graph stays session-independent
        if reset {
            Self::gdn_dev_zero(cu, gd, conv_ch, dc_const(cfg), nvh, hd)?;
        }

        let t_issue = std::time::Instant::now();
        let ran = self.run_maybe_graphed(&self.gdn_graphs, l, cu, |eng| {
            eng.gdn_chain_tail(l, conv_ch, qkvz_rows, nvh, hd, nkh, n_embd)
        });
        CH_ISSUE_NS.fetch_add(t_issue.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if !ran {
            return None;
        }

        let t_sy = std::time::Instant::now();
        if !cu.sync_dev() {
            return None;
        }
        CH_SYNC2_NS.fetch_add(t_sy.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_dl = std::time::Instant::now();
        let mut attnout = vec![0f32; n_embd];
        let mut lo_inj = vec![0f32; hclr + hc];
        let total = n_embd + hclr + hc;
        if !ws.pin.is_null() && total <= ws.pin_floats {
            let p = ws.pin as *mut f32;
            let mut ok = cu.download_pin(ws.attnout.ptr(), p, n_embd);
            if ok {
                unsafe { std::ptr::copy_nonoverlapping(p, attnout.as_mut_ptr(), n_embd) };
                ok = cu.download_pin(ws.lo_inj.ptr(), unsafe { p.add(n_embd) }, hclr + hc);
                if ok {
                    unsafe { std::ptr::copy_nonoverlapping(p.add(n_embd), lo_inj.as_mut_ptr(), hclr + hc) };
                }
            }
            if !ok {
                return None;
            }
        } else {
            if !cu.download(&ws.attnout, &mut attnout) {
                return None;
            }
            if !cu.download(&ws.lo_inj, &mut lo_inj) {
                return None;
            }
        }
        let inject: Vec<f32> = lo_inj[hclr..hclr + hc].iter().map(|v| v * inv).collect();
        CH_DL_NS.fetch_add(t_dl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Some((attnout, inject))
    }

    fn gdn_dev_zero(
        cu: &crate::cuda::Cuda,
        gd: &GdnDev,
        conv_ch: usize,
        dc: usize,
        nvh: usize,
        hd: usize,
    ) -> Option<()> {
        {
            let mut a_p = gd.hist.ptr();
            let n = conv_ch * (dc - 1);
            let mut a_n = n as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_p),
                crate::cuda::Cuda::arg_i32(&mut a_n),
            ];
            if !cu.launch("dev_zero", ((n + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        {
            let mut a_p = gd.state.ptr();
            let n = nvh * hd * hd;
            let mut a_n = n as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_p),
                crate::cuda::Cuda::arg_i32(&mut a_n),
            ];
            if !cu.launch("dev_zero", ((n + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        Some(())
    }

    /// The capturable kernel sequence of a GDN layer: hc mixing chain, fused
    /// projections, conv, recurrence, output projection. No uploads, syncs or
    /// downloads — pure dependent launches on the compute stream.
    fn gdn_chain_tail(
        &self,
        l: usize,
        conv_ch: usize,
        _qkvz_rows: usize,
        nvh: usize,
        hd: usize,
        nkh: usize,
        _n_embd: usize,
    ) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        self.hc_chain_kernels(
            l,
            false,
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            &format!("blk.{l}.hc_attn_up.weight"),
        )?;
        let gd = self.gdndev.get(l)?.as_ref()?;

        // fused qkvz + beta/alpha projections into the workspace slabs
        let qn = format!("blk.{l}.attn_qkv_gate.weight");
        let bn = format!("blk.{l}.ssm_beta_alpha.weight");
        let qt = self.w.t(&qn).ok()?;
        let bt = self.w.t(&bn).ok()?;
        let qb = self.w.g.tensor_bytes(qt).ok()?;
        let bb = self.w.g.tensor_bytes(bt).ok()?;
        let q_cols = qt.dims[0] as usize;
        let q_rows: usize = qt.dims[1..].iter().product::<u64>() as usize;
        let b_cols = bt.dims[0] as usize;
        let b_rows: usize = bt.dims[1..].iter().product::<u64>() as usize;
        if q_rows > 16384 || b_rows > 1024 {
            return None;
        }
        let qwptr = cu.quant_weight_ptr(&qn, q_rows, q_cols, qt.dtype, qb)?;
        let bwptr = cu.quant_weight_ptr(&bn, b_rows, b_cols, bt.dtype, bb)?;
        if std::env::var_os("TENSORHIVE_Q4_DTDBG").is_some() && l < 3 {
            eprintln!("[dtdbg] qkvz dtype {} rows {q_rows} cols {q_cols} bytes {} | ba dtype {} | ssm_out later", qt.dtype, qb.len(), bt.dtype);
        }
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.mixed.ptr(), q_cols, ws.q8v.ptr(), ws.q8s.ptr());
        static SKIPQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skipq = *SKIPQ.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPQKVZ").is_some());
        static SKIPQKVZ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skipqkvz = *SKIPQKVZ.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPQKVZ").is_some());
        let mut qconv_done = false;
        let merged_qb = !skipq && !skipqkvz && q8ok
            && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && qt.dtype == quant::GGML_TYPE_Q8_0
            && bt.dtype == quant::GGML_TYPE_Q8_0
            && q_cols == b_cols
            && q_cols % 32 == 0
            && q_cols <= 8192
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, q_cols) {
                Ok(rb) => {
                    if std::env::var_os("TENSORHIVE_Q4_NOCONVFUSE").is_none()
                        && cu.has_kernel("gemv2_q8_0_q8_conv")
                        && conv_ch <= q_rows
                    {
                        qconv_done = Self::gemv2_q8_conv_launch(
                            cu, qwptr, bwptr, ws.q8v.ptr(), ws.q8s.ptr(),
                            ws.proj.ptr(), ws.proj2.ptr(), q_rows, b_rows, q_cols, rb,
                            gd.convw.ptr(), gd.hist.ptr(), ws.convout.ptr(), conv_ch,
                        );
                        qconv_done
                    } else {
                        cu.gemv2_q8_0_q8_ptr(
                            qwptr, bwptr, ws.q8v.ptr(), ws.q8s.ptr(),
                            ws.proj.ptr(), ws.proj2.ptr(),
                            q_rows, b_rows, q_cols, rb, rb / 34,
                        )
                    }
                }
                Err(_) => false,
            };
        if !merged_qb {
        let done_q = if skipq {
            true
        } else if q8ok {
            Self::gemv_chain_q8(cu, ws, qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
        };
        if !done_q {
            return None;
        }
        let done_b = if skipqkvz { true } else if q8ok {
            Self::gemv_chain_q8(cu, ws, bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
        };
        if !done_b {
            return None;
        }
        }

        // conv + silu + history shift (absent when the projection epilogue did it)
        if !qconv_done {
            let mut a_x = ws.proj.ptr();
            let mut a_w = gd.convw.ptr();
            let mut a_h = gd.hist.ptr();
            let mut a_o = ws.convout.ptr();
            let mut a_c = conv_ch as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_h),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_c),
            ];
            if !cu.launch("gdn_conv", ((conv_ch + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // ssm_out geometry is needed before the recurrence: when the shape is
        // the exact decode layout, gdn_rec3_q8 folds the activation quantization
        // into the recurrence epilogue and removes one serialization boundary.
        let sn = format!("blk.{l}.ssm_out.weight");
        let st = self.w.t(&sn).ok()?;
        let sb = self.w.g.tensor_bytes(st).ok()?;
        let s_cols = st.dims[0] as usize;
        let s_rows: usize = st.dims[1..].iter().product::<u64>() as usize;
        let swptr = cu.quant_weight_ptr(&sn, s_rows, s_cols, st.dtype, sb)?;
        if std::env::var_os("TENSORHIVE_Q4_DTDBG").is_some() && l < 3 {
            eprintln!("[dtdbg] ssm_out dtype {} rows {s_rows} cols {s_cols} bytes {}", st.dtype, sb.len());
        }
        let recq8 = Self::dp4a_enabled()
            && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && std::env::var_os("TENSORHIVE_Q4_NORECQ8FUSE").is_none()
            && cu.has_kernel("gdn_rec3_q8")
            && s_cols == nvh * hd
            && s_cols % 32 == 0;
        // recurrence: one block per value head
        static SKIPREC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skiprec = *SKIPREC.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPREC").is_some());
        if !skiprec {
        {
            let zptr = unsafe { (ws.proj.ptr() as *mut u8).add(conv_ch * 4) as *mut std::ffi::c_void };
            let mut a_c = ws.convout.ptr();
            let mut a_z = zptr;
            let mut a_ba = ws.proj2.ptr();
            let mut a_dt = gd.dt.ptr();
            let mut a_a = gd.aa.ptr();
            let mut a_g = gd.gamma.ptr();
            let mut a_s = gd.state.ptr();
            let mut a_o = ws.recout.ptr();
            let mut a_nkh = nkh as i32;
            let mut a_eps = cfg.eps;
            let mut a_q8v = ws.q8v.ptr();
            let mut a_q8s = ws.q8s.ptr();
            let mut args = vec![
                crate::cuda::Cuda::arg_ptr(&mut a_c),
                crate::cuda::Cuda::arg_ptr(&mut a_z),
                crate::cuda::Cuda::arg_ptr(&mut a_ba),
                crate::cuda::Cuda::arg_ptr(&mut a_dt),
                crate::cuda::Cuda::arg_ptr(&mut a_a),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_s),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_nkh),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if recq8 {
                args.push(crate::cuda::Cuda::arg_ptr(&mut a_q8v));
                args.push(crate::cuda::Cuda::arg_ptr(&mut a_q8s));
            }
            let kern = if recq8 { "gdn_rec3_q8" } else { "gdn_rec3" };
            if !cu.launch(kern, nvh as u32, 1024, 0, &mut args) {
                return None;
            }
        }
        }
        // output projection on device
        let q8ok = Self::dp4a_enabled()
            && (recq8 || cu.quantize_q8_ptr(ws.recout.ptr(), s_cols, ws.q8v.ptr(), ws.q8s.ptr()));
        let done_s = if q8ok {
            Self::gemv_chain_q8(cu, ws, swptr, s_rows, s_cols, st.dtype, ws.recout.ptr(), ws.attnout.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(swptr, s_rows, s_cols, st.dtype, ws.recout.ptr(), ws.attnout.ptr())
        };
        if !done_s {
            return None;
        }
        let _ = cfg;
        Some(())
    }

    /// Run a capturable launch sequence either as a graph replay (after the
    /// first token captured it) or directly. Capture is per-layer lazy: the
    /// first invocation records the launches, instantiates and immediately
    /// replays — captured kernels do not execute during recording, so the
    /// replay is what produces real output even on the capture pass.
    /// Launch the device residual combine for one block output:
    /// res[s*E+d] += out[d] * 2*sigmoid(lo_inj[hclr+s] * inv). All pointers
    /// are workspace-static, so the launch is graph-capturable.
    fn combine_launch(
        ws: &HcWorkspace,
        cu: &crate::cuda::Cuda,
        out: &crate::cuda::DevBuf,
        n_embd: usize,
        hc: usize,
        hclr: usize,
        inv: f32,
    ) -> bool {
        let inj = unsafe { (ws.lo_inj.ptr() as *mut u8).add(hclr * 4) as *mut std::ffi::c_void };
        let mut a_r = ws.res.ptr();
        let mut a_o = out.ptr();
        let mut a_i = inj;
        let mut a_e = n_embd as i32;
        let mut a_hc = hc as i32;
        let mut a_inv = inv;
        let mut args = [
            crate::cuda::Cuda::arg_ptr(&mut a_r),
            crate::cuda::Cuda::arg_ptr(&mut a_o),
            crate::cuda::Cuda::arg_ptr(&mut a_i),
            crate::cuda::Cuda::arg_i32(&mut a_e),
            crate::cuda::Cuda::arg_i32(&mut a_hc),
            crate::cuda::Cuda::arg_f32(&mut a_inv),
        ];
        cu.launch("hc_combine_dev", ((n_embd * hc + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// Byte offset of layer `l`'s parity logits slot inside the pinned host
    /// slab. SINGLE SOURCE OF TRUTH for every consumer: the router gemv writer
    /// here, the host poison/poll/readback in forward_dev and the device-side
    /// route_resolve must compute the same address — an earlier inconsistency
    /// had the nopoll readback and the device resolver consume the BASE of the
    /// pin buffer while the gemv wrote the parity tail, so those paths read
    /// never-written memory. Slots: 260 floats per parity (256 experts +
    /// shared gate + slack) x 4 parities in the tail.
    #[inline]
    fn logit_slot_byte_off(pin_floats: usize, l: usize) -> usize {
        (pin_floats - 1040 + (l % 4) * 260) * 4
    }

    /// Device-memory parity slot for the same router-logit layout. Device
    /// resolution must consume this memory rather than the pinned PCIe target:
    /// kernel-boundary visibility is guaranteed for device memory, while a
    /// back-to-back device read of pinned memory can bypass the producer's
    /// still-in-flight posted write.
    #[inline]
    fn rlogit_slot_ptr(ws: &HcWorkspace, l: usize) -> *mut std::ffi::c_void {
        unsafe { ws.rlogits.ptr().add((l % 4) * 260 * 4) }
    }

    /// The ffn-side capturable sequence of the merged layer chain: residual
    /// combine of the attention output (already in attnout), then the ffn hc
    /// mixing chain, the router projection and the shared-expert gate logit —
    /// logits land in proj2[0..n_expert], the gate logit in proj2[n_expert].
    fn ffn_combine_tail(&self, l: usize, devres_consumer: bool, combine_done: bool) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let inv = 1.0 / cfg.hc as f32;
        // The attention-output projection tells us whether its epilogue already
        // folded the residual combine. Threading the actual launch result (not
        // a re-evaluated static predicate) prevents a fallback launch from
        // silently losing the combine node.
        if !combine_done && !Self::combine_launch(ws, cu, &ws.attnout, cfg.n_embd, cfg.hc, cfg.hc_lr, inv) {
            return None;
        }
        self.hc_chain_kernels(
            l,
            true,
            &format!("blk.{l}.hc_ffn_down_inject.weight"),
            &format!("blk.{l}.hc_ffn_up.weight"),
        )?;
        let rn = format!("blk.{l}.ffn_gate_inp.weight");
        let rt = self.w.t(&rn).ok()?;
        let rb = self.w.g.tensor_bytes(rt).ok()?;
        let r_cols = rt.dims[0] as usize;
        let r_rows: usize = rt.dims[1..].iter().product::<u64>() as usize;
        if r_rows > 512 {
            return None;
        }
        // zero-copy logits: the gemvs write straight into pinned host memory
        // (UVA — device-accessible through the same pointer), so the post-sync
        // read needs no download memcpy at all. Fallback to the device slab
        // when no pinned slab exists. Per-layer-parity slots: the software-
        // pipelined layer loop runs chain launches ahead of resolutions, so
        // concurrent in-flight chains must never share a slab.
        // In devres mode the gemv writes device memory first and the pinned
        // host copy is a separate in-stream memcpy. Direct device writes to
        // pinned memory are PCIe posted writes: a tightly replayed consumer
        // kernel can read stale logits before those writes become globally
        // visible. Device memory has kernel-boundary visibility; the DtoH
        // memcpy preserves the zero-copy host-resolution path for layers that
        // still use it.
        // Only layers whose resolution is device-side need the mirror. Host-
        // resolved layers keep the original direct pinned write: their consumer
        // is the host poller, not a back-to-back device kernel, and avoiding a
        // DtoH copy removes both a graph node and the parity-slot lifecycle race.
        let layer_devres = devres_consumer && self.devres_ready(l) && self.expert_mats(l).is_some();
        let use_rmirror = layer_devres;
        let lout = if use_rmirror {
            Self::rlogit_slot_ptr(ws, l)
        } else if ws.pin.is_null() {
            ws.proj2.ptr()
        } else {
            unsafe { (ws.pin as *mut u8).add(Self::logit_slot_byte_off(ws.pin_floats, l)) as *mut std::ffi::c_void }
        };
        let rwptr = cu.quant_weight_ptr(&rn, r_rows, r_cols, rt.dtype, rb)?;
        // shared-expert gate logit: 1-row gemv, scalar output read with
        // the router logits (layout: [logits][gate]). Shapes probed up-front:
        // the merged launch needs both weight pointers before either path.
        let gn = format!("blk.{l}.ffn_gate_inp_shexp.weight");
        let gt = self.w.t(&gn).ok()?;
        let gb = self.w.g.tensor_bytes(gt).ok()?;
        let g_cols = gt.dims[0] as usize;
        let g_rows: usize = 1;
        if r_rows + 2 > 1024 {
            return None;
        }
        let gwptr = cu.quant_weight_ptr(&gn, g_rows, g_cols, gt.dtype, gb)?;
        let yout = unsafe { (lout as *mut u8).add(r_rows * 4) as *mut std::ffi::c_void };
        // dense fusion: router logits + shared gate are independent gemvs of
        // the same float input writing adjacent slots — one launch when both f32.
        let merged_r = std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && rt.dtype == quant::GGML_TYPE_F32
            && gt.dtype == quant::GGML_TYPE_F32
            && r_cols == g_cols
            && cu.gemv2_f32_ptr(
                rwptr, gwptr, ws.mixed.ptr(), lout, yout,
                r_rows, g_rows, r_cols, r_cols * 4,
            );
        if !merged_r {
            if !cu.gemv_dev_raw_float_ptr(rwptr, r_rows, r_cols, rt.dtype, ws.mixed.ptr(), lout) {
                return None;
            }
            if !cu.gemv_dev_raw_float_ptr(gwptr, g_rows, g_cols, gt.dtype, ws.mixed.ptr(), yout) {
                return None;
            }
        }
        Some(())
    }

    /// The attention half of a GDN layer (everything up to and including the
    /// ssm_out projection), device-resident throughout.
    fn gdn_attn_part(&self, l: usize, conv_ch: usize, nvh: usize, hd: usize, nkh: usize) -> Option<bool> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        self.hc_chain_kernels(
            l,
            false,
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            &format!("blk.{l}.hc_attn_up.weight"),
        )?;
        if l == 0 {
            let wsx = self.hcws.as_ref()?;
            Self::windbg1(cu, wsx.mixed.ptr(), 2048, "mixed_attn", 0);
        }
        let gd = self.gdndev.get(l)?.as_ref()?;
        let qn = format!("blk.{l}.attn_qkv_gate.weight");
        let bn = format!("blk.{l}.ssm_beta_alpha.weight");
        let qt = self.w.t(&qn).ok()?;
        let bt = self.w.t(&bn).ok()?;
        let qb = self.w.g.tensor_bytes(qt).ok()?;
        let bb = self.w.g.tensor_bytes(bt).ok()?;
        let q_cols = qt.dims[0] as usize;
        let q_rows: usize = qt.dims[1..].iter().product::<u64>() as usize;
        let b_cols = bt.dims[0] as usize;
        let b_rows: usize = bt.dims[1..].iter().product::<u64>() as usize;
        if q_rows > 16384 || b_rows > 1024 {
            return None;
        }
        let qwptr = cu.quant_weight_ptr(&qn, q_rows, q_cols, qt.dtype, qb)?;
        let bwptr = cu.quant_weight_ptr(&bn, b_rows, b_cols, bt.dtype, bb)?;
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.mixed.ptr(), q_cols, ws.q8v.ptr(), ws.q8s.ptr());
        if l == 0 {
            Self::windbg_q8(cu, ws.q8v.ptr(), ws.q8s.ptr(), 2048, "Pq8");
        }
        // dense fusion: qkv_gate and beta_alpha are independent projections of
        // the same q8 input — one launch when both are q8_0 with equal cols.
        let mut qconv_done = false;
        let merged_qb = q8ok
            && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && qt.dtype == quant::GGML_TYPE_Q8_0
            && bt.dtype == quant::GGML_TYPE_Q8_0
            && q_cols == b_cols
            && q_cols % 32 == 0
            && q_cols <= 8192
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, q_cols) {
                Ok(rb) => {
                    if std::env::var_os("TENSORHIVE_Q4_NOCONVFUSE").is_none()
                        && cu.has_kernel("gemv2_q8_0_q8_conv")
                        && conv_ch <= q_rows
                    {
                        qconv_done = Self::gemv2_q8_conv_launch(
                            cu, qwptr, bwptr, ws.q8v.ptr(), ws.q8s.ptr(),
                            ws.proj.ptr(), ws.proj2.ptr(), q_rows, b_rows, q_cols, rb,
                            gd.convw.ptr(), gd.hist.ptr(), ws.convout.ptr(), conv_ch,
                        );
                        qconv_done
                    } else {
                        cu.gemv2_q8_0_q8_ptr(
                            qwptr, bwptr, ws.q8v.ptr(), ws.q8s.ptr(),
                            ws.proj.ptr(), ws.proj2.ptr(),
                            q_rows, b_rows, q_cols, rb, rb / 34,
                        )
                    }
                }
                Err(_) => false,
            };
        if !merged_qb {
            let done_q = if q8ok {
                Self::gemv_chain_q8(cu, ws, qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
            } else {
                cu.gemv_dev_raw_float_ptr(qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
            };
            if !done_q {
                return None;
            }
            let done_b = if q8ok {
                Self::gemv_chain_q8(cu, ws, bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
            } else {
                cu.gemv_dev_raw_float_ptr(bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
            };
            if !done_b {
                return None;
            }
        }
        // conv + silu + history shift (absent when the projection epilogue did it)
        if !qconv_done {
            let mut a_x = ws.proj.ptr();
            let mut a_w = gd.convw.ptr();
            let mut a_h = gd.hist.ptr();
            let mut a_o = ws.convout.ptr();
            let mut a_c = conv_ch as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_h),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_c),
            ];
            if !cu.launch("gdn_conv", ((conv_ch + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        if l == 0 {
            Self::windbg1(cu, ws.proj.ptr(), 12288, "projqkv", 0);
            Self::windbg1(cu, ws.proj2.ptr(), 64, "betaalpha", 0);
            Self::windbg1(cu, ws.convout.ptr(), conv_ch, "convout", 0);
        }
        let sn = format!("blk.{l}.ssm_out.weight");
        let st = self.w.t(&sn).ok()?;
        let sb = self.w.g.tensor_bytes(st).ok()?;
        let s_cols = st.dims[0] as usize;
        let s_rows: usize = st.dims[1..].iter().product::<u64>() as usize;
        let swptr = cu.quant_weight_ptr(&sn, s_rows, s_cols, st.dtype, sb)?;
        let recq8 = Self::dp4a_enabled()
            && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && std::env::var_os("TENSORHIVE_Q4_NORECQ8FUSE").is_none()
            && cu.has_kernel("gdn_rec3_q8")
            && s_cols == nvh * hd
            && s_cols % 32 == 0;
        // recurrence: one block per value head
        {
            let zptr = unsafe { (ws.proj.ptr() as *mut u8).add(conv_ch * 4) as *mut std::ffi::c_void };
            let mut a_c = ws.convout.ptr();
            let mut a_z = zptr;
            let mut a_ba = ws.proj2.ptr();
            let mut a_dt = gd.dt.ptr();
            let mut a_a = gd.aa.ptr();
            let mut a_g = gd.gamma.ptr();
            let mut a_s = gd.state.ptr();
            let mut a_o = ws.recout.ptr();
            let mut a_nkh = nkh as i32;
            let mut a_eps = cfg.eps;
            let mut a_q8v = ws.q8v.ptr();
            let mut a_q8s = ws.q8s.ptr();
            let mut args = vec![
                crate::cuda::Cuda::arg_ptr(&mut a_c),
                crate::cuda::Cuda::arg_ptr(&mut a_z),
                crate::cuda::Cuda::arg_ptr(&mut a_ba),
                crate::cuda::Cuda::arg_ptr(&mut a_dt),
                crate::cuda::Cuda::arg_ptr(&mut a_a),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_s),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_nkh),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if recq8 {
                args.push(crate::cuda::Cuda::arg_ptr(&mut a_q8v));
                args.push(crate::cuda::Cuda::arg_ptr(&mut a_q8s));
            }
            let kern = if recq8 { "gdn_rec3_q8" } else { "gdn_rec3" };
            if !cu.launch(kern, nvh as u32, 1024, 0, &mut args) {
                return None;
            }
        }
        if l == 0 {
            Self::windbg1(cu, ws.recout.ptr(), 4096, "recout", 0);
        }
        let q8ok = Self::dp4a_enabled()
            && (recq8 || cu.quantize_q8_ptr(ws.recout.ptr(), s_cols, ws.q8v.ptr(), ws.q8s.ptr()));
        // dense fusion: fold the hc residual-combine into the gemv epilogue.
        // The actual epilog result is returned to gdn_merged_tail, which skips
        // the standalone combine only when this launch really happened.
        let epilog = q8ok
            && Self::ssm_epilogue_enabled()
            && st.dtype == quant::GGML_TYPE_Q8_0
            && s_rows == cfg.n_embd
            && s_cols % 32 == 0
            && s_cols <= 8192
            && cu.has_kernel("gemv_q8_0_q8_combine")
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, s_cols) {
                Ok(rb) => {
                    let inv = 1.0 / cfg.hc as f32;
                    let inj = unsafe { (ws.lo_inj.ptr() as *mut u8).add(cfg.hc_lr * 4) as *mut std::ffi::c_void };
                    cu.gemv_q8_0_q8_combine_ptr(
                        swptr, ws.q8v.ptr(), ws.q8s.ptr(), ws.attnout.ptr(),
                        ws.res.ptr(), inj, s_rows, s_cols, rb, rb / 34,
                        cfg.n_embd, cfg.hc, inv,
                    )
                }
                Err(_) => false,
            };
        let done_s = if epilog {
            true
        } else if q8ok {
            Self::gemv_chain_q8(cu, ws, swptr, s_rows, s_cols, st.dtype, ws.recout.ptr(), ws.attnout.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(swptr, s_rows, s_cols, st.dtype, ws.recout.ptr(), ws.attnout.ptr())
        };
        if !done_s {
            return None;
        }
        Some(epilog)
    }

    /// Static env half of the attention-output combine epilogue fusion
    /// predicate. The caller threads the actual launch result through to the
    /// combine skip, so a capture-time launch fallback cannot lose the combine.
    fn ssm_epilogue_enabled() -> bool {
        static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ONCE.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none())
    }

    /// Device pointer to an F32 shadow of a BF16 weight tensor, converted
    /// once and cached (bf16 bits << 16 == f32 bits — exact). Used for the
    /// indexer projections which have no bf16 gemv kernel.
    fn shadow_f32_ptr(&self, cu: &crate::cuda::Cuda, name: &str) -> Option<*mut std::ffi::c_void> {
        if let Ok(m) = self.bf16sh.lock() {
            if let Some(&p) = m.get(name) {
                return Some(p as *mut std::ffi::c_void);
            }
        }
        let t = self.w.t(name).ok()?;
        if t.dtype != quant::GGML_TYPE_BF16 {
            return None;
        }
        let b = self.w.g.tensor_bytes(t).ok()?;
        let n = b.len() / 2;
        let mut out = vec![0f32; n];
        for i in 0..n {
            let bits = u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32;
            out[i] = f32::from_bits(bits << 16);
        }
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 4)
        };
        let ptr = cu.upload_raw(bytes)?;
        if let Ok(mut m) = self.bf16sh.lock() {
            m.insert(name.to_string(), ptr as usize);
        }
        Some(ptr)
    }

    /// QSA combine sequence with the output projection chained in: the
    /// gated attention vector sits at the start of the proj slab, project it
    /// into ws.attnout, then run the shared combine+ffn tail.
    fn qsa_outproj_combine_tail(&self, l: usize, devres_consumer: bool) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let n = format!("blk.{l}.attn_output.weight");
        let t = self.w.t(&n).ok()?;
        let b = self.w.g.tensor_bytes(t).ok()?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let wptr = cu.quant_weight_ptr(&n, rows, cols, t.dtype, b)?;
        let cfg = &self.cfg;
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.proj.ptr(), cols, ws.q8v.ptr(), ws.q8s.ptr());
        // Same combine epilogue as the GDN ssm_out projection: attn_output is
        // the QSA attention-output projection with identical rows=embd shape.
        let epilog = q8ok
            && Self::ssm_epilogue_enabled()
            && t.dtype == quant::GGML_TYPE_Q8_0
            && rows == cfg.n_embd
            && cols % 32 == 0
            && cols <= 8192
            && cu.has_kernel("gemv_q8_0_q8_combine")
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, cols) {
                Ok(rb) => {
                    let inv = 1.0 / cfg.hc as f32;
                    let inj = unsafe { (ws.lo_inj.ptr() as *mut u8).add(cfg.hc_lr * 4) as *mut std::ffi::c_void };
                    cu.gemv_q8_0_q8_combine_ptr(
                        wptr, ws.q8v.ptr(), ws.q8s.ptr(), ws.attnout.ptr(),
                        ws.res.ptr(), inj, rows, cols, rb, rb / 34,
                        cfg.n_embd, cfg.hc, inv,
                    )
                }
                Err(_) => false,
            };
        let done = if epilog {
            true
        } else if q8ok {
            Self::gemv_chain_q8(cu, ws, wptr, rows, cols, t.dtype, ws.proj.ptr(), ws.attnout.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(wptr, rows, cols, t.dtype, ws.proj.ptr(), ws.attnout.ptr())
        };
        if !done {
            return None;
        }
        self.ffn_combine_tail(l, devres_consumer, epilog)
    }

    /// Windowed-prefill split variant of qsa_outproj_combine_tail: the
    /// attention-output projection plus its combine into the residual ONLY —
    /// no ffn hc chain, no router gemv. The windowed QSA restructure runs the
    /// batched ffn hc chain + router for all positions at once afterwards
    /// (shared with the GDN layer tail), so the per-position chain must stop
    /// right after the attention output has been folded into ws.res.
    fn qsa_attnout_combine_win(&self, l: usize) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let n = format!("blk.{l}.attn_output.weight");
        let t = self.w.t(&n).ok()?;
        let b = self.w.g.tensor_bytes(t).ok()?;
        let cols = t.dims[0] as usize;
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let wptr = cu.quant_weight_ptr(&n, rows, cols, t.dtype, b)?;
        let cfg = &self.cfg;
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.proj.ptr(), cols, ws.q8v.ptr(), ws.q8s.ptr());
        let epilog = q8ok
            && Self::ssm_epilogue_enabled()
            && t.dtype == quant::GGML_TYPE_Q8_0
            && rows == cfg.n_embd
            && cols % 32 == 0
            && cols <= 8192
            && cu.has_kernel("gemv_q8_0_q8_combine")
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, cols) {
                Ok(rb) => {
                    let inv = 1.0 / cfg.hc as f32;
                    let inj = unsafe { (ws.lo_inj.ptr() as *mut u8).add(cfg.hc_lr * 4) as *mut std::ffi::c_void };
                    cu.gemv_q8_0_q8_combine_ptr(
                        wptr, ws.q8v.ptr(), ws.q8s.ptr(), ws.attnout.ptr(),
                        ws.res.ptr(), inj, rows, cols, rb, rb / 34,
                        cfg.n_embd, cfg.hc, inv,
                    )
                }
                Err(_) => false,
            };
        let done = if epilog {
            true
        } else if q8ok {
            Self::gemv_chain_q8(cu, ws, wptr, rows, cols, t.dtype, ws.proj.ptr(), ws.attnout.ptr())
        } else {
            cu.gemv_dev_raw_float_ptr(wptr, rows, cols, t.dtype, ws.proj.ptr(), ws.attnout.ptr())
        };
        if !done {
            return None;
        }
        if !epilog {
            let inv = 1.0 / cfg.hc as f32;
            if !Self::combine_launch(ws, cu, &ws.attnout, cfg.n_embd, cfg.hc, cfg.hc_lr, inv) {
                return None;
            }
        }
        Some(())
    }

    /// Windowed batched QSA attention-side: amortizes the dense projection
    /// weights across all window positions instead of per-position replay.
    /// Structure: (A) batched hc attention chain + quantize + fused qkv
    /// projection + indexer projections into per-position proj_w slabs,
    /// (B) per-position serial attention cores (prep/part/comb — the only
    /// causally ordered part), (C) batched outproj+combine into res_w.
    /// Numerics contract: every kernel either is the exact single-position
    /// kernel (prep/part/comb) or a win-variant whose per-position lane math
    /// is bitwise identical (gemv3/gemv2_f32/combine win variants), so each
    /// position's result matches the per-position path bit for bit.
    /// Returns None on ineligibility (dtype/shape/kernel missing) — callers
    /// fall back to the per-position loop; res_w is untouched until the
    /// final combine, so fallback after a mid-way None is safe.
    fn qsa_win_batched_attn(
        &self,
        ww: &WinWorkspace,
        l: usize,
        pos0: usize,
        npos: usize,
    ) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let hclr = cfg.hc_lr;
        let hce = n_embd * hc;
        let inv = 1.0 / hc as f32;
        if npos > 8 || !Self::dp4a_enabled() {
            return None;
        }
        if !cu.has_kernel("gemv3_q8_0_q8_win") || !cu.has_kernel("gemv2_f32_win") {
            return None;
        }
        let layout = self.qsa_proj_layout(l)?;
        let (rq, rk, rv, riq, rik) = (layout[0], layout[1], layout[2], layout[3], layout[4]);
        if rq + rk + rv + riq + rik > 16384 {
            return None;
        }

        // ---- Phase A1: batched hc attention chain res_w -> mixed_w ----
        self.hc_chain_win(
            ww, l, false,
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            &format!("blk.{l}.hc_attn_up.weight"),
            npos,
        )?;
        if !cu.quantize_q8_batch_to(&ww.mixed_w, npos, n_embd, ww.q8v_w.ptr(), ww.q8s_w.ptr()) {
            return None;
        }

        // ---- Phase A2: batched q/k/v projection into per-position slabs ----
        let qn = format!("blk.{l}.attn_q.weight");
        let kn = format!("blk.{l}.attn_k.weight");
        let vn = format!("blk.{l}.attn_v.weight");
        let qt = self.w.t(&qn).ok()?;
        let kt = self.w.t(&kn).ok()?;
        let vt = self.w.t(&vn).ok()?;
        let qb = self.w.g.tensor_bytes(qt).ok()?;
        let kb = self.w.g.tensor_bytes(kt).ok()?;
        let vb = self.w.g.tensor_bytes(vt).ok()?;
        if qt.dtype != quant::GGML_TYPE_Q8_0 || kt.dtype != quant::GGML_TYPE_Q8_0
            || vt.dtype != quant::GGML_TYPE_Q8_0
        {
            return None;
        }
        let q_cols = qt.dims[0] as usize;
        if q_cols != n_embd || q_cols % 32 != 0 {
            return None;
        }
        let qr: usize = qt.dims[1..].iter().product::<u64>() as usize;
        let kr: usize = kt.dims[1..].iter().product::<u64>() as usize;
        let vr: usize = vt.dims[1..].iter().product::<u64>() as usize;
        if qr != rq || kr != rk || vr != rv {
            return None;
        }
        let qwptr = cu.quant_weight_ptr(&qn, qr, q_cols, qt.dtype, qb)?;
        let kwptr = cu.quant_weight_ptr(&kn, kr, q_cols, kt.dtype, kb)?;
        let vwptr = cu.quant_weight_ptr(&vn, vr, q_cols, vt.dtype, vb)?;
        let rb_q = quant::nbytes(quant::GGML_TYPE_Q8_0, q_cols).ok()?;
        {
            let y1 = ww.proj_w.ptr();
            let y2 = unsafe { (ww.proj_w.ptr() as *mut u8).add(rq * 4) as *mut std::ffi::c_void };
            let y3 = unsafe { (ww.proj_w.ptr() as *mut u8).add((rq + rk) * 4) as *mut std::ffi::c_void };
            let mut a_w1 = qwptr;
            let mut a_w2 = kwptr;
            let mut a_w3 = vwptr;
            let mut a_q = ww.q8v_w.ptr();
            let mut a_qd = ww.q8s_w.ptr();
            let mut a_y1 = y1;
            let mut a_y2 = y2;
            let mut a_y3 = y3;
            let mut a_r1 = rq as i32;
            let mut a_r2 = rk as i32;
            let mut a_r3 = rv as i32;
            let mut a_c = q_cols as i32;
            let mut a_rb = rb_q as i32;
            let mut a_nb = (rb_q / 34) as i32;
            let mut a_npos = npos as i32;
            let mut a_aps = q_cols as i64;
            let mut a_dps = (q_cols / 32) as i64;
            let mut a_y1s = 16384i64;
            let mut a_y2s = 16384i64;
            let mut a_y3s = 16384i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w1),
                crate::cuda::Cuda::arg_ptr(&mut a_w2),
                crate::cuda::Cuda::arg_ptr(&mut a_w3),
                crate::cuda::Cuda::arg_ptr(&mut a_q),
                crate::cuda::Cuda::arg_ptr(&mut a_qd),
                crate::cuda::Cuda::arg_ptr(&mut a_y1),
                crate::cuda::Cuda::arg_ptr(&mut a_y2),
                crate::cuda::Cuda::arg_ptr(&mut a_y3),
                crate::cuda::Cuda::arg_i32(&mut a_r1),
                crate::cuda::Cuda::arg_i32(&mut a_r2),
                crate::cuda::Cuda::arg_i32(&mut a_r3),
                crate::cuda::Cuda::arg_i32(&mut a_c),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i64(&mut a_aps),
                crate::cuda::Cuda::arg_i64(&mut a_dps),
                crate::cuda::Cuda::arg_i64(&mut a_y1s),
                crate::cuda::Cuda::arg_i64(&mut a_y2s),
                crate::cuda::Cuda::arg_i64(&mut a_y3s),
            ];
            if !cu.launch("gemv3_q8_0_q8_win", (rq + rk + rv) as u32, 128, 0, &mut args) {
                return None;
            }
        }

        // ---- Phase A3: batched indexer projections (f32 shadows) ----
        {
            let iqn = format!("blk.{l}.indexer.q_proj.weight");
            let ikn = format!("blk.{l}.indexer.k_proj.weight");
            let iqt = self.w.t(&iqn).ok()?;
            let ikt = self.w.t(&ikn).ok()?;
            let iqb = self.w.g.tensor_bytes(iqt).ok()?;
            let ikb = self.w.g.tensor_bytes(ikt).ok()?;
            let iq_cols = iqt.dims[0] as usize;
            let ik_cols = ikt.dims[0] as usize;
            let iq_rows: usize = iqt.dims[1..].iter().product::<u64>() as usize;
            let ik_rows: usize = ikt.dims[1..].iter().product::<u64>() as usize;
            if iq_rows != riq || ik_rows != rik || iq_cols != n_embd || ik_cols != n_embd {
                return None;
            }
            let (iqw, iq_dt) = if iqt.dtype == quant::GGML_TYPE_BF16 {
                (self.shadow_f32_ptr(cu, &iqn)?, quant::GGML_TYPE_F32)
            } else {
                (cu.quant_weight_ptr(&iqn, iq_rows, iq_cols, iqt.dtype, iqb)?, iqt.dtype)
            };
            let (ikw, ik_dt) = if ikt.dtype == quant::GGML_TYPE_BF16 {
                (self.shadow_f32_ptr(cu, &ikn)?, quant::GGML_TYPE_F32)
            } else {
                (cu.quant_weight_ptr(&ikn, ik_rows, ik_cols, ikt.dtype, ikb)?, ikt.dtype)
            };
            if iq_dt != quant::GGML_TYPE_F32 || ik_dt != quant::GGML_TYPE_F32 {
                return None;
            }
            let y1 = unsafe { (ww.proj_w.ptr() as *mut u8).add((rq + rk + rv) * 4) as *mut std::ffi::c_void };
            let y2 = unsafe { (ww.proj_w.ptr() as *mut u8).add((rq + rk + rv + riq) * 4) as *mut std::ffi::c_void };
            let mut a_w1 = iqw;
            let mut a_w2 = ikw;
            let mut a_x = ww.mixed_w.ptr();
            let mut a_y1 = y1;
            let mut a_y2 = y2;
            let mut a_r1 = riq as i32;
            let mut a_r2 = rik as i32;
            let mut a_c = iq_cols as i32;
            let mut a_rb = (iq_cols * 4) as i32;
            let mut a_npos = npos as i32;
            let mut a_xs = n_embd as i64;
            let mut a_y1s = 16384i64;
            let mut a_y2s = 16384i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w1),
                crate::cuda::Cuda::arg_ptr(&mut a_w2),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_y1),
                crate::cuda::Cuda::arg_ptr(&mut a_y2),
                crate::cuda::Cuda::arg_i32(&mut a_r1),
                crate::cuda::Cuda::arg_i32(&mut a_r2),
                crate::cuda::Cuda::arg_i32(&mut a_c),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i64(&mut a_xs),
                crate::cuda::Cuda::arg_i64(&mut a_y1s),
                crate::cuda::Cuda::arg_i64(&mut a_y2s),
            ];
            let grid = ((riq + rik + 3) / 4).max(1) as u32;
            if !cu.launch("gemv2_f32_win", grid, 128, 0, &mut args) {
                return None;
            }
        }

        // ---- Phase B: attention cores ----
        // Positions are mutually independent once every cache row of the
        // window is written: batched win kernels run all positions in one
        // launch each, bitwise-identical per-position math. Serial fallback
        // uses the exact single-position kernels if the win trio is missing.
        let qd = self.qsadev.get(l).and_then(|q| q.as_ref())?;
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let cap = self.qsa_cap() as i32;
        let part_stride = (nh * 17 * (hd + 2)) as i64;
        let cores_batched = npos <= 8
            && cu.has_kernel("qsa_prep_win")
            && cu.has_kernel("qsa_attn_part_win")
            && cu.has_kernel("qsa_attn_comb_win");
        if cores_batched {
            // qout/gout live in convout_w (unused in QSA layers): stride 8192
            // per position, qout at +0, gout at +4096 floats.
            let qout_b = ww.convout_w.ptr();
            let gout_b = unsafe { (ww.convout_w.ptr() as *mut u8).add(4096 * 4) as *mut std::ffi::c_void };
            {
                let mut a_proj = ww.proj_w.ptr();
                let mut a_ps = 16384i64;
                let mut a_qoff = 0i32;
                let mut a_koff = rq as i32;
                let mut a_voff = (rq + rk) as i32;
                let mut a_qout = qout_b;
                let mut a_gout = gout_b;
                let mut a_qgs = 8192i64;
                let mut a_kvk = qd.kvk.ptr();
                let mut a_kvv = qd.kvv.ptr();
                let mut a_qn = qd.qn.ptr();
                let mut a_kn = qd.kn.ptr();
                let mut a_pos0 = pos0 as i32;
                let mut a_nh = nh as i32;
                let mut a_nkv = nkv as i32;
                let mut a_hd = hd as i32;
                let mut a_rd = cfg.rope_dim as i32;
                let mut a_rb = cfg.rope_base;
                let mut a_eps = cfg.eps;
                let mut a_ikoff = (rq + rk + rv + riq) as i32;
                let mut a_idxk = qd.idxk.ptr();
                let mut a_idim = cfg.idx_dim as i32;
                let mut a_cap = self.qsa_devcap() as i32;
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_proj),
                    crate::cuda::Cuda::arg_i64(&mut a_ps),
                    crate::cuda::Cuda::arg_i32(&mut a_qoff),
                    crate::cuda::Cuda::arg_i32(&mut a_koff),
                    crate::cuda::Cuda::arg_i32(&mut a_voff),
                    crate::cuda::Cuda::arg_ptr(&mut a_qout),
                    crate::cuda::Cuda::arg_ptr(&mut a_gout),
                    crate::cuda::Cuda::arg_i64(&mut a_qgs),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvv),
                    crate::cuda::Cuda::arg_ptr(&mut a_qn),
                    crate::cuda::Cuda::arg_ptr(&mut a_kn),
                    crate::cuda::Cuda::arg_i32(&mut a_pos0),
                    crate::cuda::Cuda::arg_i32(&mut a_nh),
                    crate::cuda::Cuda::arg_i32(&mut a_nkv),
                    crate::cuda::Cuda::arg_i32(&mut a_hd),
                    crate::cuda::Cuda::arg_i32(&mut a_rd),
                    crate::cuda::Cuda::arg_f32(&mut a_rb),
                    crate::cuda::Cuda::arg_f32(&mut a_eps),
                    crate::cuda::Cuda::arg_i32(&mut a_ikoff),
                    crate::cuda::Cuda::arg_ptr(&mut a_idxk),
                    crate::cuda::Cuda::arg_i32(&mut a_idim),
                    crate::cuda::Cuda::arg_i32(&mut a_cap),
                ];
                let grid = (nh + 2 * nkv + 1) as u32;
                let smem = (hd + 32) * 4;
                if !cu.launch_xy("qsa_prep_win", grid, npos as u32, 256, smem as u32, &mut args) {
                    return None;
                }
            }
            {
                let scale = 1.0f32 / (hd as f32).sqrt();
                let mut p_qin = qout_b;
                let mut p_qs = 8192i64;
                let mut p_kvk = qd.kvk.ptr();
                let mut p_kvv = qd.kvv.ptr();
                let mut p_pos0 = pos0 as i32;
                let mut p_part = qd.part.ptr();
                let mut p_ps = part_stride;
                let mut p_nh = nh as i32;
                let mut p_nkv = nkv as i32;
                let mut p_hd = hd as i32;
                let mut p_scale = scale;
                let mut p_cap = cap;
                let mut pargs = [
                    crate::cuda::Cuda::arg_ptr(&mut p_qin),
                    crate::cuda::Cuda::arg_i64(&mut p_qs),
                    crate::cuda::Cuda::arg_ptr(&mut p_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut p_kvv),
                    crate::cuda::Cuda::arg_i32(&mut p_pos0),
                    crate::cuda::Cuda::arg_ptr(&mut p_part),
                    crate::cuda::Cuda::arg_i64(&mut p_ps),
                    crate::cuda::Cuda::arg_i32(&mut p_nh),
                    crate::cuda::Cuda::arg_i32(&mut p_nkv),
                    crate::cuda::Cuda::arg_i32(&mut p_hd),
                    crate::cuda::Cuda::arg_f32(&mut p_scale),
                    crate::cuda::Cuda::arg_i32(&mut p_cap),
                ];
                let psmem = (128 + hd + 32 + 8 * hd) * 4;
                if !cu.launch_xy("qsa_attn_part_win", nh as u32, (16 * npos) as u32, 256, psmem as u32, &mut pargs) {
                    return None;
                }
            }
            {
                let mut c_part = qd.part.ptr();
                let mut c_ps = part_stride;
                let mut c_gates = gout_b;
                let mut c_gs = 8192i64;
                let mut c_pos0 = pos0 as i32;
                let mut c_out = ww.recout_w.ptr();
                let mut c_os = 4096i64;
                let mut c_nh = nh as i32;
                let mut c_hd = hd as i32;
                let mut c_cap = cap;
                let mut cargs = [
                    crate::cuda::Cuda::arg_ptr(&mut c_part),
                    crate::cuda::Cuda::arg_i64(&mut c_ps),
                    crate::cuda::Cuda::arg_ptr(&mut c_gates),
                    crate::cuda::Cuda::arg_i64(&mut c_gs),
                    crate::cuda::Cuda::arg_i32(&mut c_pos0),
                    crate::cuda::Cuda::arg_ptr(&mut c_out),
                    crate::cuda::Cuda::arg_i64(&mut c_os),
                    crate::cuda::Cuda::arg_i32(&mut c_nh),
                    crate::cuda::Cuda::arg_i32(&mut c_hd),
                    crate::cuda::Cuda::arg_i32(&mut c_cap),
                ];
                if !cu.launch_xy("qsa_attn_comb_win", nh as u32, npos as u32, 256, 0, &mut cargs) {
                    return None;
                }
            }
        } else {
        for p in 0..npos {

            let pos = pos0 + p;
            {
                let mut a_p = ws.posd.ptr();
                let mut a_v = pos as i32;
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_p),
                    crate::cuda::Cuda::arg_i32(&mut a_v),
                ];
                if !cu.launch("pos_set", 1, 1, 0, &mut args) {
                    return None;
                }
            }
            let proj_base = unsafe { (ww.proj_w.ptr() as *mut u8).add(p * 16384 * 4) as *mut std::ffi::c_void };
            {
                let mut a_proj = proj_base;
                let mut a_qoff = 0i32;
                let mut a_koff = rq as i32;
                let mut a_voff = (rq + rk) as i32;
                let mut a_qout = ws.qout.ptr();
                let mut a_gout = ws.gout.ptr();
                let mut a_kvk = qd.kvk.ptr();
                let mut a_kvv = qd.kvv.ptr();
                let mut a_qn = qd.qn.ptr();
                let mut a_kn = qd.kn.ptr();
                let mut a_pos = ws.posd.ptr();
                let mut a_nh = nh as i32;
                let mut a_nkv = nkv as i32;
                let mut a_hd = hd as i32;
                let mut a_rd = cfg.rope_dim as i32;
                let mut a_rb = cfg.rope_base;
                let mut a_eps = cfg.eps;
                let mut a_ikoff = (rq + rk + rv + riq) as i32;
                let mut a_idxk = qd.idxk.ptr();
                let mut a_idim = cfg.idx_dim as i32;
                let mut a_cap = self.qsa_devcap() as i32;
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_proj),
                    crate::cuda::Cuda::arg_i32(&mut a_qoff),
                    crate::cuda::Cuda::arg_i32(&mut a_koff),
                    crate::cuda::Cuda::arg_i32(&mut a_voff),
                    crate::cuda::Cuda::arg_ptr(&mut a_qout),
                    crate::cuda::Cuda::arg_ptr(&mut a_gout),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvv),
                    crate::cuda::Cuda::arg_ptr(&mut a_qn),
                    crate::cuda::Cuda::arg_ptr(&mut a_kn),
                    crate::cuda::Cuda::arg_ptr(&mut a_pos),
                    crate::cuda::Cuda::arg_i32(&mut a_nh),
                    crate::cuda::Cuda::arg_i32(&mut a_nkv),
                    crate::cuda::Cuda::arg_i32(&mut a_hd),
                    crate::cuda::Cuda::arg_i32(&mut a_rd),
                    crate::cuda::Cuda::arg_f32(&mut a_rb),
                    crate::cuda::Cuda::arg_f32(&mut a_eps),
                    crate::cuda::Cuda::arg_i32(&mut a_ikoff),
                    crate::cuda::Cuda::arg_ptr(&mut a_idxk),
                    crate::cuda::Cuda::arg_i32(&mut a_idim),
                    crate::cuda::Cuda::arg_i32(&mut a_cap),
                ];
                let grid = (nh + 2 * nkv + 1) as u32;
                let smem = (hd + 32) * 4;
                if !cu.launch("qsa_prep", grid, 256, smem as u32, &mut args) {
                    return None;
                }
            }
            {
                let scale = 1.0f32 / (hd as f32).sqrt();
                let mut p_qin = ws.qout.ptr();
                let mut p_kvk = qd.kvk.ptr();
                let mut p_kvv = qd.kvv.ptr();
                let mut p_pos = ws.posd.ptr();
                let mut p_part = qd.part.ptr();
                let mut p_nh = nh as i32;
                let mut p_nkv = nkv as i32;
                let mut p_hd = hd as i32;
                let mut p_scale = scale;
                let mut p_cap = cap;
                let mut pargs = [
                    crate::cuda::Cuda::arg_ptr(&mut p_qin),
                    crate::cuda::Cuda::arg_ptr(&mut p_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut p_kvv),
                    crate::cuda::Cuda::arg_ptr(&mut p_pos),
                    crate::cuda::Cuda::arg_ptr(&mut p_part),
                    crate::cuda::Cuda::arg_i32(&mut p_nh),
                    crate::cuda::Cuda::arg_i32(&mut p_nkv),
                    crate::cuda::Cuda::arg_i32(&mut p_hd),
                    crate::cuda::Cuda::arg_f32(&mut p_scale),
                    crate::cuda::Cuda::arg_i32(&mut p_cap),
                ];
                let psmem = (128 + hd + 32 + 8 * hd) * 4;
                if !cu.launch_xy("qsa_attn_part", nh as u32, 16, 256, psmem as u32, &mut pargs) {
                    return None;
                }
                let out_base = unsafe { (ww.recout_w.ptr() as *mut u8).add(p * 4096 * 4) as *mut std::ffi::c_void };
                let mut c_part = qd.part.ptr();
                let mut c_gates = ws.gout.ptr();
                let mut c_pos = ws.posd.ptr();
                let mut c_out = out_base;
                let mut c_nh = nh as i32;
                let mut c_hd = hd as i32;
                let mut c_cap = cap;
                let mut cargs = [
                    crate::cuda::Cuda::arg_ptr(&mut c_part),
                    crate::cuda::Cuda::arg_ptr(&mut c_gates),
                    crate::cuda::Cuda::arg_ptr(&mut c_pos),
                    crate::cuda::Cuda::arg_ptr(&mut c_out),
                    crate::cuda::Cuda::arg_i32(&mut c_nh),
                    crate::cuda::Cuda::arg_i32(&mut c_hd),
                    crate::cuda::Cuda::arg_i32(&mut c_cap),
                ];
                if !cu.launch("qsa_attn_comb", nh as u32, 256, 0, &mut cargs) {
                    return None;
                }
            }
        }

        }
        // ---- Phase C: batched outproj + combine into res_w ----
        if !cu.quantize_q8_batch_to(&ww.recout_w, npos, 4096, ww.q8v_w.ptr(), ww.q8s_w.ptr()) {
            return None;
        }
        let on = format!("blk.{l}.attn_output.weight");
        let ot = self.w.t(&on).ok()?;
        let ob = self.w.g.tensor_bytes(ot).ok()?;
        let o_cols = ot.dims[0] as usize;
        let o_rows: usize = ot.dims[1..].iter().product::<u64>() as usize;
        if ot.dtype != quant::GGML_TYPE_Q8_0 || o_rows != n_embd || o_cols != 4096 {
            return None;
        }
        let owptr = cu.quant_weight_ptr(&on, o_rows, o_cols, ot.dtype, ob)?;
        let rb_o = quant::nbytes(quant::GGML_TYPE_Q8_0, o_cols).ok()?;
        {
            let inj = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add(hclr * 4) as *mut std::ffi::c_void };
            let mut a_w = owptr;
            let mut a_q = ww.q8v_w.ptr();
            let mut a_qd = ww.q8s_w.ptr();
            let mut a_y = ww.attnout_w.ptr();
            let mut a_r = ww.res_w.ptr();
            let mut a_i = inj;
            let mut a_rows = o_rows as i32;
            let mut a_cols = o_cols as i32;
            let mut a_rb = rb_o as i32;
            let mut a_nb = (rb_o / 34) as i32;
            let mut a_e = n_embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut a_npos = npos as i32;
            let mut a_aps = o_cols as i64;
            let mut a_dps = (o_cols / 32) as i64;
            let mut a_ys = n_embd as i64;
            let mut a_rs = hce as i64;
            let mut a_is = 264i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_q),
                crate::cuda::Cuda::arg_ptr(&mut a_qd),
                crate::cuda::Cuda::arg_ptr(&mut a_y),
                crate::cuda::Cuda::arg_ptr(&mut a_r),
                crate::cuda::Cuda::arg_ptr(&mut a_i),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i64(&mut a_aps),
                crate::cuda::Cuda::arg_i64(&mut a_dps),
                crate::cuda::Cuda::arg_i64(&mut a_ys),
                crate::cuda::Cuda::arg_i64(&mut a_rs),
                crate::cuda::Cuda::arg_i64(&mut a_is),
            ];
            if !cu.launch("gemv_q8_0_q8_combine_win", o_rows as u32, 128, 0, &mut args) {
                return None;
            }
        }
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[qsawinb] engaged l{l} npos{npos}");
        }
        Some(())
    }

    /// QSA attention-side capturable sequence: hc mixing chain plus the five
    /// projections (q, k, v, indexer q, indexer k) written contiguously into
    /// the proj slab. Returns nothing — the caller downloads the slab after
    /// the sync using the row counts from qsa_proj_layout.
    fn qsa_attn_tail(&self, l: usize) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        self.hc_chain_kernels(
            l,
            false,
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            &format!("blk.{l}.hc_attn_up.weight"),
        )?;
        let names = [
            format!("blk.{l}.attn_q.weight"),
            format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_v.weight"),
            format!("blk.{l}.indexer.q_proj.weight"),
            format!("blk.{l}.indexer.k_proj.weight"),
        ];
        let mut off = 0usize;
        let devdbg = std::env::var_os("TENSORHIVE_Q4_DEVDBG").is_some();
        // quantize the shared input once for every dp4a-eligible projection
        let embd = self.cfg.n_embd;
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.mixed.ptr(), embd, ws.q8v.ptr(), ws.q8s.ptr());
        let mut meta: Vec<(usize, usize, u32, *mut std::ffi::c_void)> = Vec::with_capacity(5);
        for n in &names {
            let t = self.w.t(n).ok()?;
            let b = self.w.g.tensor_bytes(t).ok()?;
            let cols = t.dims[0] as usize;
            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
            if devdbg { eprintln!("[devdbg] qsa proj {} rows {} cols {} dt {} off {}", n, rows, cols, t.dtype, off); }
            if off + rows > 16384 {
                return None;
            }
            let (wptr, eff_dt) = if t.dtype == quant::GGML_TYPE_BF16 {
                (self.shadow_f32_ptr(cu, n)?, quant::GGML_TYPE_F32)
            } else {
                (cu.quant_weight_ptr(n, rows, cols, t.dtype, b)?, t.dtype)
            };
            meta.push((rows, cols, eff_dt, wptr));
            off += rows;
        }

        // q/k/v are three independent q8_0 projections of the same quantized
        // input; the two indexer projections are independent f32 projections.
        // Merging them removes three serialization nodes while preserving the
        // exact per-row reduction order of the separate launches.
        static NOQSAFUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let nofuse = *NOQSAFUSE.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOQSAFUSE").is_some());
        let yout_at = |off_rows: usize| unsafe {
            (ws.proj.ptr() as *mut u8).add(off_rows * 4) as *mut std::ffi::c_void
        };
        let mut qkv_done = false;
        let mut idx_done = false;
        if !nofuse && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none() && meta.len() == 5 {
            let (rq, cq, dtq, wq) = meta[0];
            let (rk, ck, dtk, wk) = meta[1];
            let (rv, cv, dtv, wv) = meta[2];
            let (riq, ciq, dtiq, wiq) = meta[3];
            let (rik, cik, dtik, wik) = meta[4];
            if q8ok
                && cu.has_kernel("gemv3_q8_0_q8")
                && dtq == quant::GGML_TYPE_Q8_0
                && dtk == quant::GGML_TYPE_Q8_0
                && dtv == quant::GGML_TYPE_Q8_0
                && cq == embd && ck == embd && cv == embd
                && cq % 32 == 0
                && cq <= 8192
            {
                if let Ok(rb) = quant::nbytes(quant::GGML_TYPE_Q8_0, cq) {
                    qkv_done = cu.gemv3_q8_0_q8_ptr(
                        wq, wk, wv, ws.q8v.ptr(), ws.q8s.ptr(),
                        yout_at(0), yout_at(rq), yout_at(rq + rk),
                        rq, rk, rv, cq, rb, rb / 34,
                    );
                }
            }
            if cu.has_kernel("gemv2_f32")
                && dtiq == quant::GGML_TYPE_F32
                && dtik == quant::GGML_TYPE_F32
                && ciq == embd && cik == embd
            {
                idx_done = cu.gemv2_f32_ptr(
                    wiq, wik, ws.mixed.ptr(),
                    yout_at(rq + rk + rv), yout_at(rq + rk + rv + riq),
                    riq, rik, ciq, ciq * 4,
                );
            }
        }
        if devdbg && (qkv_done || idx_done) {
            eprintln!("[devdbg] qsa fused projections qkv={qkv_done} idx={idx_done}");
        }

        let mut off = 0usize;
        for (i, (rows, cols, eff_dt, wptr)) in meta.iter().copied().enumerate() {
            let skip = (i < 3 && qkv_done) || (i >= 3 && idx_done);
            if !skip {
                let yout = yout_at(off);
                let done = if q8ok {
                    Self::gemv_chain_q8(cu, ws, wptr, rows, cols, eff_dt, ws.mixed.ptr(), yout)
                } else {
                    cu.gemv_dev_raw_float_ptr(wptr, rows, cols, eff_dt, ws.mixed.ptr(), yout)
                };
                if !done {
                    return None;
                }
            }
            if devdbg { eprintln!("[devdbg] qsa proj {} launched (skip={skip})", names[i]); }
            off += rows;
        }

        // dense-regime attention on device: norm+rope+cache append, then the
        // causal attention itself writing the gated output into the proj
        // slab base, where the outproj chain picks it up. Both kernels
        // self-gate on pos+1 > cap, so in the sparse regime this chain is a
        // no-op past the projections and the host path owns attention.
        if let (Some(qd), Some(layout)) = (self.qsadev.get(l).and_then(|q| q.as_ref()), self.qsa_proj_layout(l)) {
            let cfg = &self.cfg;
            let hd = cfg.head_dim;
            let nh = cfg.n_head;
            let nkv = cfg.n_head_kv;
            let cap = self.qsa_cap() as i32;
            let (rq, rk, rv, riq) = (layout[0] as i32, layout[1] as i32, layout[2] as i32, layout[3] as i32);
            let ik_off = rq + rk + rv + riq;
            {
                let mut a_proj = ws.proj.ptr();
                let mut a_qoff = 0i32;
                let mut a_koff = rq;
                let mut a_voff = rq + rk;
                let mut a_qout = ws.qout.ptr();
                let mut a_gout = ws.gout.ptr();
                let mut a_kvk = qd.kvk.ptr();
                let mut a_kvv = qd.kvv.ptr();
                let mut a_qn = qd.qn.ptr();
                let mut a_kn = qd.kn.ptr();
                let mut a_pos = ws.posd.ptr();
                let mut a_nh = nh as i32;
                let mut a_nkv = nkv as i32;
                let mut a_hd = hd as i32;
                let mut a_rd = cfg.rope_dim as i32;
                let mut a_rb = cfg.rope_base;
                let mut a_eps = cfg.eps;
                let mut a_ikoff = ik_off;
                let mut a_idxk = qd.idxk.ptr();
                let mut a_idim = cfg.idx_dim as i32;
                // prep writes cache rows up to the extended device horizon —
                // the sparse indexed attention reads them there; the dense
                // attention kernels below keep self-gating at cap as before
                let mut a_cap = self.qsa_devcap() as i32;
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_proj),
                    crate::cuda::Cuda::arg_i32(&mut a_qoff),
                    crate::cuda::Cuda::arg_i32(&mut a_koff),
                    crate::cuda::Cuda::arg_i32(&mut a_voff),
                    crate::cuda::Cuda::arg_ptr(&mut a_qout),
                    crate::cuda::Cuda::arg_ptr(&mut a_gout),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvv),
                    crate::cuda::Cuda::arg_ptr(&mut a_qn),
                    crate::cuda::Cuda::arg_ptr(&mut a_kn),
                    crate::cuda::Cuda::arg_ptr(&mut a_pos),
                    crate::cuda::Cuda::arg_i32(&mut a_nh),
                    crate::cuda::Cuda::arg_i32(&mut a_nkv),
                    crate::cuda::Cuda::arg_i32(&mut a_hd),
                    crate::cuda::Cuda::arg_i32(&mut a_rd),
                    crate::cuda::Cuda::arg_f32(&mut a_rb),
                    crate::cuda::Cuda::arg_f32(&mut a_eps),
                    crate::cuda::Cuda::arg_i32(&mut a_ikoff),
                    crate::cuda::Cuda::arg_ptr(&mut a_idxk),
                    crate::cuda::Cuda::arg_i32(&mut a_idim),
                    crate::cuda::Cuda::arg_i32(&mut a_cap),
                ];
                let grid = (nh + 2 * nkv + 1) as u32;
                let smem = (hd + 32) * 4;
                if !cu.launch("qsa_prep", grid, 256, smem as u32, &mut args) {
                    return None;
                }
            }
            {
                let scale = 1.0f32 / (hd as f32).sqrt();
                let mut a_qin = ws.qout.ptr();
                let mut a_gates = ws.gout.ptr();
                let mut a_kvk = qd.kvk.ptr();
                let mut a_kvv = qd.kvv.ptr();
                let mut a_pos = ws.posd.ptr();
                let mut a_out = ws.proj.ptr();
                let mut a_nh = nh as i32;
                let mut a_nkv = nkv as i32;
                let mut a_hd = hd as i32;
                let mut a_scale = scale;
                let mut a_cap = cap;
                static PHASES: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
                let mut a_phases = *PHASES.get_or_init(|| {
                    std::env::var("TENSORHIVE_Q4_ATTNPHASES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(3)
                });
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_qin),
                    crate::cuda::Cuda::arg_ptr(&mut a_gates),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvk),
                    crate::cuda::Cuda::arg_ptr(&mut a_kvv),
                    crate::cuda::Cuda::arg_ptr(&mut a_pos),
                    crate::cuda::Cuda::arg_ptr(&mut a_out),
                    crate::cuda::Cuda::arg_i32(&mut a_nh),
                    crate::cuda::Cuda::arg_i32(&mut a_nkv),
                    crate::cuda::Cuda::arg_i32(&mut a_hd),
                    crate::cuda::Cuda::arg_f32(&mut a_scale),
                    crate::cuda::Cuda::arg_i32(&mut a_cap),
                    crate::cuda::Cuda::arg_i32(&mut a_phases),
                ];
                let smem = (2048 + hd + 32 + 8 * hd) * 4;
                static ATTNOLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let attn_old = *ATTNOLD.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_ATTNOLD").is_some());
                if attn_old {
                    if !cu.launch("qsa_attn_dense", nh as u32, 256, smem as u32, &mut args) {
                        return None;
                    }
                } else {
                    // split-K flash-decode: positions-parallel partials over a
                    // fixed (nh, 16) tile grid — graph-safe shape, blocks past
                    // the live tile count exit inside — then per-head combine.
                    let mut p_qin = ws.qout.ptr();
                    let mut p_kvk = qd.kvk.ptr();
                    let mut p_kvv = qd.kvv.ptr();
                    let mut p_pos = ws.posd.ptr();
                    let mut p_part = qd.part.ptr();
                    let mut p_nh = nh as i32;
                    let mut p_nkv = nkv as i32;
                    let mut p_hd = hd as i32;
                    let mut p_scale = scale;
                    let mut p_cap = cap;
                    let mut pargs = [
                        crate::cuda::Cuda::arg_ptr(&mut p_qin),
                        crate::cuda::Cuda::arg_ptr(&mut p_kvk),
                        crate::cuda::Cuda::arg_ptr(&mut p_kvv),
                        crate::cuda::Cuda::arg_ptr(&mut p_pos),
                        crate::cuda::Cuda::arg_ptr(&mut p_part),
                        crate::cuda::Cuda::arg_i32(&mut p_nh),
                        crate::cuda::Cuda::arg_i32(&mut p_nkv),
                        crate::cuda::Cuda::arg_i32(&mut p_hd),
                        crate::cuda::Cuda::arg_f32(&mut p_scale),
                        crate::cuda::Cuda::arg_i32(&mut p_cap),
                    ];
                    let psmem = (128 + hd + 32 + 8 * hd) * 4;
                    if !cu.launch_xy("qsa_attn_part", nh as u32, 16, 256, psmem as u32, &mut pargs) {
                        return None;
                    }
                    let mut c_part = qd.part.ptr();
                    let mut c_gates = ws.gout.ptr();
                    let mut c_pos = ws.posd.ptr();
                    let mut c_out = ws.proj.ptr();
                    let mut c_nh = nh as i32;
                    let mut c_hd = hd as i32;
                    let mut c_cap = cap;
                    let mut cargs = [
                        crate::cuda::Cuda::arg_ptr(&mut c_part),
                        crate::cuda::Cuda::arg_ptr(&mut c_gates),
                        crate::cuda::Cuda::arg_ptr(&mut c_pos),
                        crate::cuda::Cuda::arg_ptr(&mut c_out),
                        crate::cuda::Cuda::arg_i32(&mut c_nh),
                        crate::cuda::Cuda::arg_i32(&mut c_hd),
                        crate::cuda::Cuda::arg_i32(&mut c_cap),
                    ];
                    if !cu.launch("qsa_attn_comb", nh as u32, 256, 0, &mut cargs) {
                        return None;
                    }
                }
            }
        }
        Some(())
    }

    /// Sparse-regime device attention: indexed split-K over the host-selected
    /// positions uploaded into qd.posidx. Writes the gated attention output
    /// into ws.proj base — exactly where the dense path leaves it — so the
    /// shared outproj-combine tail consumes it unchanged. Imperative launches:
    /// the selection upload is host-driven per token, so this never joins a
    /// captured graph.
    fn qsa_attn_indexed(&self, l: usize) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let qd = self.qsadev.get(l).and_then(|q| q.as_ref())?;
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        {
            let mut p_qin = ws.qout.ptr();
            let mut p_kvk = qd.kvk.ptr();
            let mut p_kvv = qd.kvv.ptr();
            let mut p_idx = qd.posidx.ptr();
            let mut p_part = qd.part.ptr();
            let mut p_nh = nh as i32;
            let mut p_nkv = nkv as i32;
            let mut p_hd = hd as i32;
            let mut p_scale = scale;
            let mut pargs = [
                crate::cuda::Cuda::arg_ptr(&mut p_qin),
                crate::cuda::Cuda::arg_ptr(&mut p_kvk),
                crate::cuda::Cuda::arg_ptr(&mut p_kvv),
                crate::cuda::Cuda::arg_ptr(&mut p_idx),
                crate::cuda::Cuda::arg_ptr(&mut p_part),
                crate::cuda::Cuda::arg_i32(&mut p_nh),
                crate::cuda::Cuda::arg_i32(&mut p_nkv),
                crate::cuda::Cuda::arg_i32(&mut p_hd),
                crate::cuda::Cuda::arg_f32(&mut p_scale),
            ];
            let psmem = (128 + hd + 32 + 8 * hd) * 4;
            if !cu.launch_xy("qsa_attn_part_idx", nh as u32, 17, 256, psmem as u32, &mut pargs) {
                return None;
            }
        }
        {
            let mut c_part = qd.part.ptr();
            let mut c_gates = ws.gout.ptr();
            let mut c_idx = qd.posidx.ptr();
            let mut c_out = ws.proj.ptr();
            let mut c_nh = nh as i32;
            let mut c_hd = hd as i32;
            let mut cargs = [
                crate::cuda::Cuda::arg_ptr(&mut c_part),
                crate::cuda::Cuda::arg_ptr(&mut c_gates),
                crate::cuda::Cuda::arg_ptr(&mut c_idx),
                crate::cuda::Cuda::arg_ptr(&mut c_out),
                crate::cuda::Cuda::arg_i32(&mut c_nh),
                crate::cuda::Cuda::arg_i32(&mut c_hd),
            ];
            if !cu.launch("qsa_attn_comb_idx", nh as u32, 256, 0, &mut cargs) {
                return None;
            }
        }
        Some(())
    }

    /// Dense-regime horizon: idx_top_k positions are always fully covered by
    /// the block selection, so attention is exactly dense below this. The
    /// env override exists for crossing-path validation with small values.
    fn qsa_cap(&self) -> usize {
        let base = self.cfg.idx_top_k.min(2048);
        match std::env::var("TENSORHIVE_Q4_QSACAP") {
            Ok(v) => v.parse().unwrap_or(base).min(base),
            Err(_) => base,
        }
    }

    /// Extended device-cache horizon: kv rows keep being appended on device
    /// up to here so the sparse regime can attend with an indexed kernel.
    /// Must match the allocation sizing in load().
    fn qsa_devcap(&self) -> usize {
        let cap = self.cfg.idx_top_k.min(2048);
        std::env::var("TENSORHIVE_Q4_QSADEVCAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8192)
            .max(cap)
    }

    /// dp4a against the workspace-shared quantized input — the caller must
    /// have quantized the x vector into ws.q8v/ws.q8s already. Falls back to
    /// the float-input kernel reading x directly when the combination is not
    /// dp4a-eligible, so call sites read as a single dispatch.
    #[allow(clippy::too_many_arguments)]
    fn gemv_chain_q8(
        cu: &crate::cuda::Cuda,
        ws: &HcWorkspace,
        wptr: *mut std::ffi::c_void,
        rows: usize,
        cols: usize,
        dtype: u32,
        x: *mut std::ffi::c_void,
        y: *mut std::ffi::c_void,
    ) -> bool {
        let bb = match dtype {
            quant::GGML_TYPE_Q8_0 => 34,
            quant::GGML_TYPE_Q2_K => 84,
            quant::GGML_TYPE_Q3_K => 110,
            quant::GGML_TYPE_Q4_K => 144,
            quant::GGML_TYPE_Q5_K => 176,
            quant::GGML_TYPE_Q6_K => 210,
            _ => {
                return cu.gemv_dev_raw_float_ptr(wptr, rows, cols, dtype, x, y);
            }
        };
        if cols % 32 != 0 || cols > 8192 {
            return cu.gemv_dev_raw_float_ptr(wptr, rows, cols, dtype, x, y);
        }
        let rb = match quant::nbytes(dtype, cols) {
            Ok(v) => v,
            Err(_) => return false,
        };
        cu.gemv_dev_q8x_ptr(wptr, rb, rb / bb, rows, cols, dtype, ws.q8v.ptr(), ws.q8s.ptr(), y)
    }

    /// qkv/beta merged projection with the causal depthwise-conv epilogue.
    /// The kernel keeps the raw qkvz projection in proj[] exactly like the
    /// unfused path, while rows below conv_ch additionally write convout[] and
    /// advance their own conv-history channel. One row block owns one channel,
    /// so the in-place history shift is race-free inside a single launch.
    #[allow(clippy::too_many_arguments)]
    fn gemv2_q8_conv_launch(
        cu: &crate::cuda::Cuda,
        qwptr: *mut std::ffi::c_void,
        bwptr: *mut std::ffi::c_void,
        q8: *mut std::ffi::c_void,
        q8s: *mut std::ffi::c_void,
        proj: *mut std::ffi::c_void,
        proj2: *mut std::ffi::c_void,
        q_rows: usize,
        b_rows: usize,
        q_cols: usize,
        row_bytes: usize,
        convw: *mut std::ffi::c_void,
        hist: *mut std::ffi::c_void,
        convout: *mut std::ffi::c_void,
        conv_ch: usize,
    ) -> bool {
        let mut a_w1 = qwptr;
        let mut a_w2 = bwptr;
        let mut a_q8 = q8;
        let mut a_q8d = q8s;
        let mut a_y1 = proj;
        let mut a_y2 = proj2;
        let mut a_rows1 = q_rows as i32;
        let mut a_rows2 = b_rows as i32;
        let mut a_cols = q_cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = (row_bytes / 34) as i32;
        let mut a_cw = convw;
        let mut a_h = hist;
        let mut a_o = convout;
        let mut a_cc = conv_ch as i32;
        let mut args = [
            crate::cuda::Cuda::arg_ptr(&mut a_w1),
            crate::cuda::Cuda::arg_ptr(&mut a_w2),
            crate::cuda::Cuda::arg_ptr(&mut a_q8),
            crate::cuda::Cuda::arg_ptr(&mut a_q8d),
            crate::cuda::Cuda::arg_ptr(&mut a_y1),
            crate::cuda::Cuda::arg_ptr(&mut a_y2),
            crate::cuda::Cuda::arg_i32(&mut a_rows1),
            crate::cuda::Cuda::arg_i32(&mut a_rows2),
            crate::cuda::Cuda::arg_i32(&mut a_cols),
            crate::cuda::Cuda::arg_i32(&mut a_rb),
            crate::cuda::Cuda::arg_i32(&mut a_nb),
            crate::cuda::Cuda::arg_ptr(&mut a_cw),
            crate::cuda::Cuda::arg_ptr(&mut a_h),
            crate::cuda::Cuda::arg_ptr(&mut a_o),
            crate::cuda::Cuda::arg_i32(&mut a_cc),
        ];
        cu.launch(
            "gemv2_q8_0_q8_conv",
            (q_rows + b_rows).max(1) as u32,
            128,
            0,
            &mut args,
        )
    }

    /// Row layout of the qsa projection slab: (rows of q, k, v, idxq, idxk).
    fn qsa_proj_layout(&self, l: usize) -> Option<[usize; 5]> {
        let mut out = [0usize; 5];
        let names = [
            format!("blk.{l}.attn_q.weight"),
            format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_v.weight"),
            format!("blk.{l}.indexer.q_proj.weight"),
            format!("blk.{l}.indexer.k_proj.weight"),
        ];
        for (i, n) in names.iter().enumerate() {
            let t = self.w.t(n).ok()?;
            out[i] = t.dims[1..].iter().product::<u64>() as usize;
        }
        Some(out)
    }

    /// Entire GDN layer prologue as one capturable sequence: attention hc
    /// chain, fused projections, conv, recurrence, output projection, the
    /// residual combine, then the ffn chain with router and gate logits.
    /// One graph replay per layer per token.
    fn gdn_merged_tail(&self, l: usize, devres_consumer: bool) -> Option<()> {
        let cfg = &self.cfg;
        let hd = cfg.ssm_d_state;
        let nkh = cfg.ssm_n_group;
        let nvh = cfg.ssm_dt_rank;
        let key_dim = hd * nkh;
        let val_dim = hd * nvh;
        let conv_ch = key_dim * 2 + val_dim;
        let combine_done = self.gdn_attn_part(l, conv_ch, nvh, hd, nkh)?;
        self.ffn_combine_tail(l, devres_consumer, combine_done)
    }

    /// Tri-state per layer: None = virgin (run imperatively, warming the
    /// weight cache), Some(usize::MAX) = warmed (capture on this pass),
    /// Some(g) = replay graph g. Capture must not happen on the virgin pass:
    /// first-use weight uploads are memcpys that would be recorded as copy
    /// nodes — they do not execute during recording, so the weights would
    /// never actually land in VRAM.
    /// The captureable expert-chain kernel sequence: quantize input ->
    /// gate/up multi (routed + shared) -> silu -> quantize acts -> down multi
    /// -> waxpy reduce. Reads everything through static workspace buffers and
    /// the indirection table, so a CUDA graph captured once replays correctly
    /// for any routing decision — the table content is rewritten per token
    /// outside the graph. x_mixed selects the device-resident chain input
    /// (forward_dev) vs the host-uploaded normed vector; it is part of the
    /// recorded topology, hence the caller only graphs the devin case.
    #[allow(clippy::too_many_arguments)]
    fn expert_chain_kernels(
        &self,
        tab_src: *const std::ffi::c_void,
        tp_override: *mut std::ffi::c_void,
        gm: (u32, usize, usize),
        um: (u32, usize, usize),
        dm: (u32, usize, usize),
        sgm: (u32, usize, usize),
        sum: (u32, usize, usize),
        sdm: (u32, usize, usize),
        nexp: usize,
        ff: usize,
        embd: usize,
        x_mixed: bool,
        wait_gated: bool,
    ) -> Option<()> {
        let ws = self.expws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        // q8 slab layout: values at base (16-aligned), scales after
        let q8x_vals = ws.q8x.ptr();
        let q8x_sc = unsafe { ws.q8x.ptr().add((embd + 15) & !15) };
        let q8a_vals = ws.q8act.ptr();
        let q8a_sc = unsafe { ws.q8act.ptr().add((nexp * ff + 15) & !15) };
        let tp = if tp_override.is_null() { ws.table.ptr() } else { tp_override };
        let gu = ws.gu.ptr();
        let routed = nexp - 1;

        // retire the indirection table copy inside the graph: the first
        // node pulls the pinned host slot into the device table, so the
        // resolution never pays a separate memcpy submission
        if !tab_src.is_null() {
            let mut a_src = tab_src as *mut std::ffi::c_void;
            let mut a_dst = ws.table.ptr();
            let mut a_n: i32 = 252;
            let mut targs = [
                crate::cuda::Cuda::arg_ptr(&mut a_src),
                crate::cuda::Cuda::arg_ptr(&mut a_dst),
                crate::cuda::Cuda::arg_i32(&mut a_n),
            ];
            let tab_kernel = if wait_gated { "tab_copy_wait" } else { "tab_copy" };
            if !cu.launch(tab_kernel, 1, 256, 0, &mut targs) {
                eprintln!("[chain] devres-chain fail #0");
                return None;
            }
        }
        // quantize the shared input once; phase A reads it with stride 0
        let xsrc: &crate::cuda::DevBuf = if x_mixed {
            let hcws = self.hcws.as_ref()?;
            &hcws.mixed
        } else {
            &ws.norm
        };
        static NOQCHAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let noqchain = *NOQCHAIN.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOG_QUANT").is_some());
        if !noqchain && !cu.quantize_q8_batch_to(xsrc, 1, embd, q8x_vals, q8x_sc) {
            eprintln!("[chain] devres-chain fail #1");
            return None;
        }
        let _ = xsrc;
        // phase A fused: one launch covers every gate+up of every expert.
        // The table carries entries interleaved [g0,u0,g1,u1,...] so mat 2e
        // (gate) lands its rows at y[2e*ff] and mat 2e+1 (up) at y[(2e+1)*ff]
        // -- byte-identical to the layout the four split launches produced,
        // but a single graph node instead of four dependent ones. gate/up
        // share shape and dtype in qwen4exp; mixed dtypes fall back to the
        // split sequence using the same interleaved entries.
        // phase A routed: the shared experts are q8_0 while routed are
        // q4k/q5k/q6k — dtype uniformity is a hard per-launch boundary, so
        // fusion happens WITHIN each group. Table carries routed entries
        // interleaved [g0,u0,...,g7,u7] at [0..128) — one launch covers all
        // 16 mats, output rows land byte-identical to the split sequence.
        // Mixed gate/up dtype layers (exactly one) fall back to contiguous
        // spans inside the same region: gates [0..64), ups [64..128).
        // phase A fused: one launch covers routed gate/up + shared pair —
        // removes one dependent boundary (measured 7-11us each in the serial
        // chain). Fallback: mixed dtypes, non-q4k routed, or opt-out env.
        static NOPA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let nopa = *NOPA.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOPHASEA").is_some());
        static EXPNULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let expnull = *EXPNULL.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_EXPNULL").is_some());
        static SKIPA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skipa = expnull || *SKIPA.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPA").is_some());
        static SKIPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skips = expnull || *SKIPS.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPSILU").is_some());
        static SKIPD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skipd = expnull || *SKIPD.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_SKIPDOWN").is_some());
        let phasea_fused = skipa
            || (!nopa
            && gm.0 == um.0
            && gm.0 == quant::GGML_TYPE_Q4_K
            && cu.exp_phasea_dev(gm.0, tp, ff, embd, gm.1, gm.2, 2 * nexp, q8x_vals, q8x_sc, gu, 0, 0, ff));
        if !phasea_fused {
            if gm.0 == um.0 {
                if !cu.gemv_multi_raw(gm.0, tp, ff, embd, gm.1, gm.2, 2 * routed, q8x_vals, q8x_sc, gu, 0, 0, ff) {
                    eprintln!("[chain] devres-chain fail #2");
                    return None;
                }
            } else {
                if !cu.gemv_multi_raw(gm.0, tp, ff, embd, gm.1, gm.2, routed, q8x_vals, q8x_sc, gu, 0, 0, 2 * ff) {
                    eprintln!("[chain] devres-chain fail #2g");
                    return None;
                }
                let up_tab = unsafe { tp.add(64) };
                let up_y = unsafe { (gu as *mut f32).add(ff) } as *mut std::ffi::c_void;
                if !cu.gemv_multi_raw(um.0, up_tab, ff, embd, um.1, um.2, routed, q8x_vals, q8x_sc, up_y, 0, 0, 2 * ff) {
                    eprintln!("[chain] devres-chain fail #2u");
                    return None;
                }
            }
            // phase A shared: both halves q8_0 — one launch over the interleaved
            // pair at [128..144); base offset places rows at positions 16ff/17ff
            let sh_tab = unsafe { tp.add(128) };
            let sh_y = unsafe { (gu as *mut f32).add(2 * routed * ff) } as *mut std::ffi::c_void;
            if !cu.gemv_multi_raw(sgm.0, sh_tab, ff, embd, sgm.1, sgm.2, 2, q8x_vals, q8x_sc, sh_y, 0, 0, ff) {
                eprintln!("[chain] devres-chain fail #3");
                return None;
            }
        }
        // fused silu(g)*u + q8 quantization: one node, and the float
        // intermediate never leaves registers — bitwise the same values as
        // the silu-then-quantize pair it replaces
        if !skips && !cu.silu_quant_multi_dev(&ws.gu, q8a_vals, q8a_sc, ff, nexp) {
            eprintln!("[chain] devres-chain fail #6");
            return None;
        }
        // phase B fused: one launch replaces routed down + shared down +
        // waxpy reduce — the per-expert down rows never materialize. The
        // lane math is verbatim and lane 0 accumulates w[e]*rowval in
        // ascending expert order, byte-identical to the split sequence.
        // Fallback: unsupported dtype or opt-out env.
        static NODC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let nodc = *NODC.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NODOWNCOMB").is_some());
        let tb_down = unsafe { tp.add(144) };
        let tw = unsafe { tp.add(216) };
        let fused = skipd
            || (!nodc
            && cu.exp_downcomb_dev(dm.0, tb_down, tw, q8a_vals, q8a_sc, ws.ff.ptr(), embd, ff, dm.1, dm.2, nexp, ff, ff / 32));
        if !fused {
            // phase B split: dtype boundary — routed down one launch over the
            // contiguous span, shared down a second launch with its own q8_0
            // dtype. Entries contiguous at [144..216) exactly as the split
            // design always had them.
            if !cu.gemv_multi_raw(dm.0, tb_down, embd, ff, dm.1, dm.2, routed, q8a_vals, q8a_sc, gu, ff, ff / 32, embd) {
                eprintln!("[chain] devres-chain fail #8");
                return None;
            }
            let sh_b_tab = unsafe { tp.add(144 + routed * 8) };
            let sh_q8 = unsafe { q8a_vals.add(routed * ff) };
            let sh_q8d = unsafe { q8a_sc.add(routed * (ff / 32) * 4) };
            let sh_b_y = unsafe { (gu as *mut f32).add(routed * embd) } as *mut std::ffi::c_void;
            if !cu.gemv_multi_raw(sdm.0, sh_b_tab, embd, ff, sdm.1, sdm.2, 1, sh_q8, sh_q8d, sh_b_y, 0, 0, embd) {
                eprintln!("[chain] devres-chain fail #9");
                return None;
            }
            // weighted reduction straight into the output buffer
            if !cu.waxpy_reduce_dev(&ws.gu, tw, &ws.ff, embd, nexp) {
                eprintln!("[chain] devres-chain fail #10");
                return None;
            }
        }
        if std::env::var_os("TENSORHIVE_Q4_FFDBG").is_some() {
            cu.flush_stream();
            cu.sync_dev();
            let mut out = vec![0f32; 8];
            if cu.download_ptr(ws.ff.ptr(), unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, 32) }) {
                let mut xin = vec![0f32; 8];
                let _ = cu.download_ptr(xsrc.ptr(), unsafe { std::slice::from_raw_parts_mut(xin.as_mut_ptr() as *mut u8, 32) });
                eprintln!("[ffdbg] ff={:.8?} xin={:.8?}", out, xin);
            }
        }
        Some(())
    }

    /// Device resolution is usable once the infrastructure exists. Eviction
    /// is safe under device resolution because it only ever runs inside the
    /// token-boundary critical section below: the stream is drained there, so
    /// no kernel can still reference victim memory, and the mirror rebuild
    /// unpublishes victims before the next token's resolution kernels launch.
    fn devres_ready(&self, _l: usize) -> bool {
        match &self.devres {
            Some(dr) => !dr.disabled.load(std::sync::atomic::Ordering::Relaxed),
            None => false,
        }
    }

    /// Rebuild the residency mirror from the cache state and upload it when
    /// changed. Runs at the token boundary where the stream is drained, so
    /// the update is ordered before the next token's resolution kernels.
    /// Boundary eviction runs here first: mid-token admissions draw on the
    /// reuse pool this refills, which is what keeps the hot working set
    /// resident instead of freezing the first-come occupants forever.
    fn devres_mirror_update(&self) {
        let Some(dr) = &self.devres else { return };
        let Some(ev) = &self.expv else { return };
        let nl = self.cfg.n_layer;
        let mut evg = ev.lock().unwrap();
        let mut host = dr.mirror_host.lock().unwrap();
        let mut changed = false;
        for l in 0..nl {
            for e in 0..257usize {
                let key = (l, if e < 256 { e } else { usize::MAX });
                let base = (l * 257 + e) * 3;
                let (mut g, mut u, mut d) = (0u64, 0u64, 0u64);
                if let Some(ent) = evg.map.get(&key) {
                    // T1-01: publish only PROVEN-ready entries. Before this
                    // fix anything except literal 0 counted as non-pending,
                    // so a failed upload (flag 2, corrupt VRAM content) was
                    // mirrored as valid device memory. An entry with no
                    // pending flag at all completed its harvest already —
                    // that is the ready state; a present flag must classify.
                    let ready = match evg.pending.get(&key) {
                        None => true,
                        Some(f) => {
                            classify_upload(f.load(std::sync::atomic::Ordering::Acquire))
                                == UploadState::Ready
                        }
                    };
                    if ready {
                        g = ent.gate as u64;
                        u = ent.up as u64;
                        d = ent.down as u64;
                    }
                }
                for (off, v) in [(0usize, g), (1usize, u), (2usize, d)] {
                    if host[base + off] != v {
                        host[base + off] = v;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            if std::env::var_os("TENSORHIVE_DEBUG_INVARIANTS").is_some() {
                for l in 0..nl {
                    let base = (l * 257 + 256) * 3;
                    if !route_table_shared_invariant(&host[base..base + 3]) {
                        eprintln!("[invariant] shared expert l{l} has null device pointers in the route mirror — the GEMV phase would dereference device address 0 (shared experts are pinned; this indicates a cache-invariant bug)");
                    }
                }
            }
            if let Some(cu) = self.w.cuda.as_ref() {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 8)
                };
                let _ = cu.upload_bytes(&dr.mirror, bytes);
            }
        }
    }

    /// Spawn the miss-watcher thread once per process. It scans the pinned
    /// ring, services misses through the ordinary cache-admission pipeline
    /// (overlapped DMA workers), publishes the final device pointers into the
    /// slot's staging row and releases the doorbell.
    /// Build the process-global expert host slabs: read every expert tensor
    /// once into large-page RAM (parallel positioned reads, one shot at load)
    /// and register each slab with CUDA so copy-engine DMAs can stream
    /// directly out of memory. This is the strata `rdna23_host_slabs`
    /// architecture: the disk leaves the steady-state decode path entirely.
    /// Cost is seconds at load; the file pages are never touched again and
    /// the OS reclaims them under pressure naturally.
    fn expert_slab_init(&self) {
        if std::env::var_os("TENSORHIVE_Q4_NOARENA").is_some() {
            return;
        }
        if EXPERT_ARENAS.get().is_some() {
            return;
        }
        // C04 machine adaptation: the slabs mirror every expert tensor in RAM,
        // which is the whole speed design on a 64GB box and a thrashing death
        // sentence on a 16/32GB machine. Cap total coverage by what the machine
        // can actually spare RIGHT NOW (dense weights and workspace are already
        // resident, hence already absent from the free figure); uncovered
        // tensors transparently fall back to the disk path per arena_translate.
        // Decode touches every layer once per token, so partial coverage by
        // layer order spreads the RAM hit rate evenly over the traffic.
        let reserve_mb: u64 = std::env::var("TENSORHIVE_Q4_SLABRESERVE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let budget: u64 = match crate::hwprobe::free_ram_bytes() {
            Some(free) => free.saturating_sub(reserve_mb << 20),
            None => u64::MAX, // unknown machine — historical behavior
        };
        let t0 = std::time::Instant::now();
        let mut spent: u64 = 0;
        let mut skipped: u64 = 0;
        let mut arenas: Vec<(u64, std::sync::Arc<crate::tier::ArenaInner>, usize)> = Vec::new();
        let mut fill: Vec<(usize, u64, usize)> = Vec::new();
        // Shared experts slab first: they serve every token of every layer,
        // cost only a few hundred MB total, and are the worst possible piece
        // to leave DMA-dependent — a shared-expert miss in a copy-starved
        // machine state wedges the whole resolution pipeline, while a routed
        // miss only stalls the tokens that route to it. Two passes so budget
        // pressure can never starve a late layer's shared expert behind early
        // routed coverage.
        for pass in 0..2 {
        for l in 0..self.cfg.n_layer {
            for kind in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                         "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                if (pass == 0) != kind.contains("shexp") { continue; }
                let name = format!("blk.{l}.{kind}");
                let Some(t) = self.w.g.tensor(&name) else { continue };
                let Ok(len) = self.w.g.tensor_nbytes(t) else { continue };
                let len = len as usize;
                let (shard, fpos) = self.w.g.tensor_file_pos(t);
                if shard != 0 { continue; }
                if spent + len as u64 > budget {
                    skipped += len as u64;
                    continue;
                }
                spent += len as u64;
                let ar = crate::tier::AlignedBytes::arena(len + (1 << 20));
                let base = crate::tier::arena_base(&ar);
                if base == 0 { continue; }
                fill.push((arenas.len(), fpos, len));
                arenas.push((fpos, ar, len));
            }
        }
        }
        let path = self.w.g.primary_path().to_path_buf();
        if !fill.is_empty() {
            let jobs = std::sync::Arc::new(std::sync::Mutex::new(fill));
            let mut handles = Vec::new();
            for _ in 0..4 {
                let jobs = jobs.clone();
                let path = path.clone();
                let bases: Vec<usize> = arenas.iter().map(|(_, ar, _)| crate::tier::arena_base(ar)).collect();
                handles.push(std::thread::spawn(move || {
                    use crate::posread::SeekRead;
                    let f = match std::fs::File::open(&path) { Ok(f) => f, Err(_) => return };
                    loop {
                        let job = jobs.lock().unwrap().pop();
                        let Some((ai, fpos, len)) = job else { break };
                        let base = bases[ai];
                        let chunk = 16usize << 20;
                        let mut done = 0usize;
                        while done < len {
                            let n = (len - done).min(chunk);
                            let dst = unsafe { std::slice::from_raw_parts_mut((base + done) as *mut u8, n) };
                            let mut got = 0usize;
                            while got < n {
                                match f.seek_read(&mut dst[got..], fpos + done as u64 + got as u64) {
                                    Ok(0) => break,
                                    Ok(k) => got += k,
                                    Err(_) => break,
                                }
                            }
                            if got < n { break; }
                            done += n;
                        }
                    }
                }));
            }
            for h in handles { let _ = h.join(); }
        }
        // register each slab with CUDA: registered anonymous memory streams
        // at copy-engine speed (49.9 vs 49.5 GB/s pinned, machine fact).
        // Registration failure (e.g. large-page incompatibility on some
        // driver stacks) only costs the zero-copy path, not correctness.
        let cu = self.w.cuda.as_ref();
        let mut index: Vec<(u64, u64, u64, bool, u64)> = Vec::with_capacity(arenas.len());
        let mut nreg = 0usize;
        let mut nmap = 0usize;
        for (fpos, ar, len) in &arenas {
            let base = crate::tier::arena_base(ar);
            let reg = match cu {
                Some(cu) => cu.host_register(base as *mut std::ffi::c_void, *len) == 0,
                None => false,
            };
            let devbase = if reg {
                match cu {
                    Some(cu) => cu.host_device_pointer(base as *mut std::ffi::c_void) as u64,
                    None => 0,
                }
            } else {
                0
            };
            if reg { nreg += 1; }
            if devbase != 0 { nmap += 1; }
            index.push((*fpos, base as u64, *len as u64, reg, devbase));
        }
        index.sort_by_key(|e| e.0);

        // Reserve one kernel-mapped conversion surface for dtypes that are
        // lifted to Q8_0 at admission time. The bytes are filled lazily per
        // expert by the devres watcher; keeping the whole surface resident
        // avoids both per-expert cudaHostRegister calls and any lifetime/
        // recycling question while a captured graph may still be executing.
        let mut conv_tensors: Vec<ConvHostTensor> = Vec::new();
        let mut conv_total = 0u64;
        for l in 0..self.cfg.n_layer {
            for (kind, cols) in [
                ("ffn_gate_exps.weight", self.cfg.n_embd),
                ("ffn_up_exps.weight", self.cfg.n_embd),
                ("ffn_down_exps.weight", self.cfg.ff_exp),
            ] {
                let name = format!("blk.{l}.{kind}");
                let Some(t) = self.w.g.tensor(&name) else { continue };
                if !quant::needs_q8_requant(t.dtype) { continue; }
                let Ok(len) = self.w.g.tensor_nbytes(t) else { continue };
                let (shard, fpos) = self.w.g.tensor_file_pos(t);
                if shard != 0 { continue; }
                let Ok(row_in) = quant::nbytes(t.dtype, cols) else { continue };
                if row_in == 0 || len % row_in != 0 { continue; }
                let row_out = (cols / 32 * 34) as u64;
                let rows = (len / row_in) as u64;
                conv_total = (conv_total + 4095) & !4095;
                conv_tensors.push(ConvHostTensor {
                    raw_fpos: fpos,
                    raw_len: len as u64,
                    row_in: row_in as u64,
                    row_out,
                    out_off: conv_total,
                });
                conv_total += rows * row_out;
            }
        }
        let mut conv_gb = 0f64;
        let mut conv_mapped = false;
        if !conv_tensors.is_empty()
            && CONV_HOST.get().is_none()
            && std::env::var_os("TENSORHIVE_Q4_DEVRES").is_some()
        {
            let ar = crate::tier::AlignedBytes::arena(conv_total as usize + (1 << 20));
            let base = crate::tier::arena_base(&ar);
            let mut devbase = 0u64;
            if base != 0 {
                if let Some(cu) = cu {
                    if cu.host_register(base as *mut std::ffi::c_void, conv_total as usize) == 0 {
                        devbase = cu.host_device_pointer(base as *mut std::ffi::c_void) as u64;
                    }
                }
            }
            if devbase != 0 {
                conv_gb = conv_total as f64 / 1e9;
                conv_mapped = true;
                let _ = CONV_HOST.set(ConvHostSlab {
                    _arena: ar,
                    base: base as u64,
                    devbase,
                    tensors: conv_tensors,
                });
            }
        }
        let gb: f64 = arenas.iter().map(|(_, _, l)| *l as f64).sum::<f64>() / 1e9;
        eprintln!(
            "[qwen4exp] expert host slabs: {gb:.1} GB in {:.1}s, {} arenas, {nreg} dma-registered, {nmap} kernel-mapped{}{}",
            t0.elapsed().as_secs_f32(),
            arenas.len(),
            if skipped > 0 {
                format!(", RAM-capped: {:.1} GB left on disk path", skipped as f64 / 1e9)
            } else {
                String::new()
            },
            if conv_mapped {
                format!(", q8-conv surface {conv_gb:.2} GB kernel-mapped")
            } else {
                String::new()
            }
        );
        let _ = ARENA_INDEX.set(index);
        let _ = EXPERT_ARENAS.set(arenas);
    }

    fn devres_watcher_spawn(&self) {
        let Some(dr) = &self.devres else { return };
        if dr.watcher_started.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let Some(ev) = &self.expv else { return };
        // per-layer tensor geometry for the service path; raw byte pointers
        // into the gguf mmap — stable for the process lifetime
        struct MG {
            rows: usize,
            rb: usize,
            dtype: u32,
            cols: usize,
            ptr: usize,
            shard: i32,
            base: u64,
        }
        // RAM-resident expert arena: the demand-paged mmap wall (6.9 GB/s
        // machine fact, soft-fault serialization in the memory manager) caps
        // cpu-miss compute at ~4ms/expert. Reading every expert tensor once
        // into large-page backed memory costs seconds at load and turns the
        // steady-state path into hot streaming. Non-expert tensors stay on
        // the mmap — they are never on the cpu-miss path.
        let mut arenas: Vec<(u64, std::sync::Arc<crate::tier::ArenaInner>, usize)> = Vec::new();
        if EXPERT_ARENAS.get().is_none() && std::env::var_os("TENSORHIVE_Q4_NOARENA").is_none() {
            let t0 = std::time::Instant::now();
            let mut fill: Vec<(usize, u64, usize, usize)> = Vec::new(); // (arena_idx, fpos, len, arena_off)
            for l in 0..self.cfg.n_layer {
                for kind in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    let name = format!("blk.{l}.{kind}");
                    let Some(t) = self.w.g.tensor(&name) else { continue };
                    let Ok(len) = self.w.g.tensor_nbytes(t) else { continue };
                    let len = len as usize;
                    let (_shard, fpos) = self.w.g.tensor_file_pos(t);
                    let ar = crate::tier::AlignedBytes::arena(len + (1 << 20));
                    let base = crate::tier::arena_base(&ar);
                    if base == 0 { continue; }
                    fill.push((arenas.len(), fpos, len, 0));
                    arenas.push((fpos, ar, len));
                }
            }
            // parallel fill: positioned reads, 16MB chunks — NVMe sequential
            // streams saturate well below the expert count so threads never
            // contend on the same file region
            let path = self.w.g.primary_path().to_path_buf();
            let nf = fill.len();
            if nf > 0 {
                let mut jobs: Vec<(usize, u64, usize)> = Vec::new();
                for (ai, fpos, len, _off) in &fill {
                    jobs.push((*ai, *fpos, *len));
                }
                let jobs = std::sync::Arc::new(std::sync::Mutex::new(jobs));
                let mut handles = Vec::new();
                for _ in 0..4 {
                    let jobs = jobs.clone();
                    let path = path.clone();
                    let bases: Vec<usize> = arenas.iter().map(|(_, ar, _)| crate::tier::arena_base(ar)).collect();
                    handles.push(std::thread::spawn(move || {
                        use crate::posread::SeekRead;
                        let f = match std::fs::File::open(&path) { Ok(f) => f, Err(_) => return };
                        loop {
                            let job = jobs.lock().unwrap().pop();
                            let Some((ai, fpos, len)) = job else { break };
                            let base = bases[ai];
                            let chunk = 16usize << 20;
                            let mut done = 0usize;
                            while done < len {
                                let n = (len - done).min(chunk);
                                let dst = unsafe { std::slice::from_raw_parts_mut((base + done) as *mut u8, n) };
                                let mut got = 0usize;
                                while got < n {
                                    match f.seek_read(&mut dst[got..], fpos + done as u64 + got as u64) {
                                        Ok(0) => break,
                                        Ok(k) => got += k,
                                        Err(_) => break,
                                    }
                                }
                                if got < n { break; }
                                done += n;
                            }
                        }
                    }));
                }
                for h in handles { let _ = h.join(); }
            }
            let gb: f64 = arenas.iter().map(|(_, _, l)| *l as f64).sum::<f64>() / 1e9;
            eprintln!("[qwen4exp] expert arena: {gb:.1} GB in {:.1}s", t0.elapsed().as_secs_f32());
        }
        let arena_of = |fpos: u64, len: usize| -> Option<usize> {
            if let Some((p, _)) = arena_translate(fpos, len) {
                return Some(p);
            }
            for (fp, ar, alen) in &arenas {
                if *fp == fpos && *alen >= len {
                    return Some(crate::tier::arena_base(ar));
                }
            }
            None
        };
        let mut geom: Vec<(MG, MG, MG)> = Vec::new();
        let embd = self.cfg.n_embd;
        let ff = self.cfg.ff_exp;
        for l in 0..self.cfg.n_layer {
            let build = |name: &str, cols: usize| -> Option<MG> {
                let t = self.w.t(name).ok()?;
                let full = self.w.g.tensor_bytes(t).ok()?;
                let rb = quant::nbytes(t.dtype, cols).ok()?;
                let (shard, base) = self.w.g.tensor_file_pos(t);
                let len = full.len();
                let ptr = arena_of(base, len).unwrap_or(full.as_ptr() as usize);
                Some(MG {
                    rows: t.dims[1] as usize,
                    rb,
                    dtype: t.dtype,
                    cols,
                    ptr,
                    shard: shard as i32,
                    base,
                })
            };
            let g = build(&format!("blk.{l}.ffn_gate_exps.weight"), embd);
            let u = build(&format!("blk.{l}.ffn_up_exps.weight"), embd);
            let d = build(&format!("blk.{l}.ffn_down_exps.weight"), ff);
            match (g, u, d) {
                (Some(g), Some(u), Some(d)) => geom.push((g, u, d)),
                _ => return,
            }
        }
        // shared experts are never emitted as misses — the resolve kernel
        // trusts sptr unconditionally — so every layer's shared expert must
        // be resident and mirrored before the first devres token launches.
        // Admission is synchronous here (one-time session cost); LRU keeps
        // them hot forever afterwards since every token touches them all.
        {
            let embd2 = self.cfg.n_embd;
            let ff2 = self.cfg.ff_exp;
            let mut flags = Vec::new();
            let mut admit_ok = true;
            for l in 0..self.cfg.n_layer {
                let gt = match self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")) { Ok(t) => t, Err(_) => { admit_ok = false; break; } };
                let ut = match self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")) { Ok(t) => t, Err(_) => { admit_ok = false; break; } };
                let dt = match self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")) { Ok(t) => t, Err(_) => { admit_ok = false; break; } };
                let sg = match self.w.g.tensor_bytes(gt) { Ok(b) => b, Err(_) => { admit_ok = false; break; } };
                let su = match self.w.g.tensor_bytes(ut) { Ok(b) => b, Err(_) => { admit_ok = false; break; } };
                let sd = match self.w.g.tensor_bytes(dt) { Ok(b) => b, Err(_) => { admit_ok = false; break; } };
                let sspec = [(gt.dtype, embd2), (ut.dtype, embd2), (dt.dtype, ff2)];
                let sfpos = [
                    self.piece_fpos(gt, 0),
                    self.piece_fpos(ut, 0),
                    self.piece_fpos(dt, 0),
                ];
                let r = ev.lock().unwrap().ensure((l, usize::MAX), sg, su, sd, sspec, sfpos, false);
                match r {
                    Some((_, _, _, fl)) => {
                        if let Some(f) = fl {
                            flags.push(f);
                        }
                    }
                    None => { admit_ok = false; break; }
                }
            }
            // Completion harvest: inline admissions signal through pinned
            // memory, never through the Arc flag — only re-entering ensure()
            // folds the pinned sequence into it (the watcher harvests the
            // same way). Spinning on the bare flag therefore never observes
            // completion and pre-admission always "failed", silently disabling
            // the entire devres hardened path at startup. Re-ensure each key
            // as the completion probe; worker-path completions also surface
            // through the flag fold since the worker writes pinned too.
            let _ = flags;
            {
                let mut incomplete: Vec<usize> = (0..self.cfg.n_layer).collect();
                let t_wait = std::time::Instant::now();
                while !incomplete.is_empty() && admit_ok {
                    let mut still = Vec::new();
                    for &l in &incomplete {
                        let gt = self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")).ok();
                        let ut = self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")).ok();
                        let dt = self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")).ok();
                        let done = match (gt, ut, dt) {
                            (Some(gt), Some(ut), Some(dt)) => {
                                match (self.w.g.tensor_bytes(gt), self.w.g.tensor_bytes(ut), self.w.g.tensor_bytes(dt)) {
                                    (Ok(sg), Ok(su), Ok(sd)) => {
                                        let sspec = [(gt.dtype, embd2), (ut.dtype, embd2), (dt.dtype, ff2)];
                                        let sfpos = [
                                            self.piece_fpos(gt, 0),
                                            self.piece_fpos(ut, 0),
                                            self.piece_fpos(dt, 0),
                                        ];
                                        let r = ev.lock().unwrap().ensure((l, usize::MAX), sg, su, sd, sspec, sfpos, false);
                                        matches!(r, Some((_, _, _, None)))
                                    }
                                    _ => false,
                                }
                            }
                            // missing shared-expert tensors stay fatal: the
                            // resolve kernel trusts sptr unconditionally, so a
                            // layer without a resident shared expert must never
                            // be mirrored as covered
                            _ => { admit_ok = false; break; }
                        };
                        if !done {
                            still.push(l);
                        }
                    }
                    incomplete = still;
                    if incomplete.is_empty() {
                        break;
                    }
                    if t_wait.elapsed() > std::time::Duration::from_secs(120) {
                        admit_ok = false;
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            if !admit_ok {
                eprintln!("[qwen4exp] devres disabled: shared-expert pre-admission failed");
                dr.disabled.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            // seed the mirror with everything resident (at minimum the shared
            // experts just admitted) so token zero resolves sptr correctly
            self.devres_mirror_update();
        }
        struct SendCtx {
            ring: usize,
            pindata: usize,
            pd_stride: usize,
            geom: Vec<(MG, MG, MG)>,
            ev: std::sync::Arc<std::sync::Mutex<ExpVram>>,
            dr: std::sync::Arc<DevRes>,
            // the expert arena allocations are owned here: the watcher thread
            // lives for the process, so the cpu-miss byte pointers handed to
            // workers never dangle
            _arenas: Vec<(u64, std::sync::Arc<crate::tier::ArenaInner>, usize)>,
        }
        unsafe impl Send for SendCtx {}
        let ctx = SendCtx {
            ring: dr.pinring as usize,
            pindata: dr.pindata as usize,
            pd_stride: dr.pindata_stride,
            geom,
            ev: ev.clone(),
            dr: dr.clone(),
            _arenas: Vec::new(),
        };
        std::mem::forget(arenas);
        if std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some() {
            eprintln!("[watcher] spawning, ring={:#x}", dr.pinring as usize);
        }
        std::thread::Builder::new()
            .name("devres-watcher".into())
            .spawn(move || {
                let mut last_done = [0u32; 64];
                let vr = |p: usize| -> u32 {
                    unsafe { std::ptr::read_volatile(p as *const u32) }
                };
                let vr64 = |p: usize| -> u64 {
                    unsafe { std::ptr::read_volatile(p as *const u64) }
                };
                let dbg = std::env::var_os("TENSORHIVE_Q4_DEVRES_DBG").is_some();
                let t0 = std::time::Instant::now();
                let mut scan_count = 0u64;
                let mut conv_done: std::collections::HashSet<(u64, usize)> = std::collections::HashSet::new();
                loop {
                    let mut any = false;
                    scan_count += 1;
                    if dbg && scan_count >= 2000 {
                        let mut states: Vec<String> = Vec::new();
                        for ll in 0..ctx.geom.len().min(64) {
                            let sl = ctx.ring + ll * 512;
                            let (rseq, target) = devres_req_valid_host(vr64(sl + 480)).unwrap_or((0, 0));
                            let dn = vr(sl + 4);
                            let dw = vr(sl + 488);
                            let ds = vr(sl + 492);
                            if (rseq != 0 && rseq != dn) || (dw != 0 && ds != dn) {
                                states.push(format!("l{ll}:rq{rseq}/t{target}/dn{dn}/dw{dw}/ds{ds}"));
                                if states.len() >= 4 { break; }
                            }
                        }
                        if states.is_empty() {
                            let s0 = ctx.ring;
                            states.push(format!("idle-slot0 req={:x} done={} seq={} dwant={} dseq={}",
                                vr64(s0 + 480), vr(s0 + 4), vr(s0 + 8), vr(s0 + 488), vr(s0 + 492)));
                        }
                        eprintln!("[watcher] +{:.1}ms active {}", t0.elapsed().as_secs_f32()*1000.0, states.join(" | "));
                        scan_count = 0;
                    }
                    for l in 0..ctx.geom.len().min(64) {
                        let slot = ctx.ring + l * 512;
                        let Some((seq, target)) = devres_req_valid_host(vr64(slot + 480)) else {
                            continue;
                        };
                        if seq == last_done[l] {
                            continue;
                        }
                        // Entries are self-validating sequence-tagged records.
                        // If the request word wins the PCIe propagation race
                        // against an entry payload, wait for the complete set
                        // instead of releasing the doorbell on stale contents.
                        let mut entries: Vec<(usize, usize)> = Vec::with_capacity(target);
                        let mut entries_complete = true;
                        for i in 0..target {
                            match devres_unpack_entry_host(vr64(slot + 16 + i * 8), seq) {
                                Some(pe) => entries.push(pe),
                                None => {
                                    entries_complete = false;
                                    break;
                                }
                            }
                        }
                        if !entries_complete {
                            continue;
                        }
                        if dbg {
                            eprintln!("[watcher] +{:.1}ms l{l} seq{seq} target{target}", t0.elapsed().as_secs_f32()*1000.0);
                        }
                        // upload-stall service: every missed expert is admitted
                        // through the ordinary cache path and the chain waits on
                        // the doorbell — the gemvs then run on device in fixed
                        // table order, bitwise-identical to host resolution. The
                        // cpu-compute merge path is gone: its summation order and
                        // kernel numerics diverged from the gpu pipeline.
                        // pass 1: kick off every admission up front — the copy
                        // engine overlaps the DMAs instead of serializing them
                        // behind per-miss completion waits. When the bounded
                        // no-eviction cache is full, fall back to the preallocated
                        // scratch expert slots instead of publishing a zero expert.
                        let mut cache_entries: Vec<(usize, usize)> = Vec::new();
                        #[allow(clippy::type_complexity)]
                        let mut scratch_pending: Vec<(
                            usize,
                            u32,
                            Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
                            (*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void),
                        )> = Vec::new();
                        for &(pos, e) in &entries {
                            let (g, u, d) = &ctx.geom[l];
                            let esz = g.rows * g.rb;
                            let usz = u.rows * u.rb;
                            let dsz = d.rows * d.rb;
                            let gb = unsafe { std::slice::from_raw_parts((g.ptr + e * esz) as *const u8, esz) };
                            let ub = unsafe { std::slice::from_raw_parts((u.ptr + e * usz) as *const u8, usz) };
                            let db = unsafe { std::slice::from_raw_parts((d.ptr + e * dsz) as *const u8, dsz) };
                            let spec = [(g.dtype, g.cols), (u.dtype, u.cols), (d.dtype, d.cols)];
                            let fpos = [
                                (g.shard, g.base + (e * esz) as u64),
                                (u.shard, u.base + (e * usz) as u64),
                                (d.shard, d.base + (e * dsz) as u64),
                            ];
                            // Zero-copy eligibility must be decided BEFORE ensure():
                            // a demand inline admission itself submits DMA and can
                            // block behind the doorbell/compute backlog. When the
                            // host slab is kernel-mapped, correctness uses those
                            // bytes directly and cache rehydration is only a
                            // background speculative worker job.
                            let mut hz = [0usize; 3];
                            let mut hz_ok = std::env::var_os("TENSORHIVE_Q4_NOHOSTZCOPY").is_none();
                            for (i, (fp, len)) in [
                                (fpos[0], gb.len()),
                                (fpos[1], ub.len()),
                                (fpos[2], db.len()),
                            ].iter().enumerate()
                            {
                                let piece_ok = fp.0 == 0 && if quant::needs_q8_requant(spec[i].0) {
                                    conv_host_location(fp.1, *len).is_some()
                                } else {
                                    match arena_translate_dev(fp.1, *len) {
                                        Some(ptr) => { hz[i] = ptr; true }
                                        None => false,
                                    }
                                };
                                hz_ok = hz_ok && piece_ok;
                            }
                            let es0 = std::time::Instant::now();
                            if dbg {
                                eprintln!("[watcher] +{:.1}ms l{l} seq{seq} lock-begin pos{pos} e{e}", t0.elapsed().as_secs_f32()*1000.0);
                            }
                            let mut evg = ctx.ev.lock().unwrap();
                            if dbg {
                                eprintln!("[watcher] +{:.1}ms l{l} seq{seq} lock-got pos{pos} e{e} lock{:.2}ms",
                                    t0.elapsed().as_secs_f32()*1000.0,
                                    es0.elapsed().as_secs_f32()*1000.0);
                            }
                            let admitted = evg.ensure_mode((l, e), gb, ub, db, spec, fpos, hz_ok, true);
                            drop(evg);
                            if dbg {
                                let cls = match &admitted {
                                    Some((_, _, _, None)) => "cache-ready",
                                    Some((_, _, _, Some(_))) => "cache-pending",
                                    None => "cache-none",
                                };
                                eprintln!("[watcher] +{:.1}ms l{l} seq{seq} miss pos{pos} e{e} {cls} ensure{:.2}ms",
                                    t0.elapsed().as_secs_f32()*1000.0,
                                    es0.elapsed().as_secs_f32()*1000.0);
                            }
                            // Correctness must not depend on copy-engine completion:
                            // on this WDDM stack compute work queued behind a spinning
                            // doorbell starves independent DMA streams (memcmatrix
                            // platform probe), and graph replay makes the backlog
                            // maximal. Registered expert slabs are kernel-mapped, so
                            // the current resolution can read the source weights
                            // zero-copy while the cache upload continues in the
                            // background for future hits. Numerics are unchanged:
                            // the gemv reads exactly the same quantized bytes.
                            let mut conv_ms = 0f32;
                            if hz_ok && !matches!(admitted, Some((_, _, _, None))) {
                                let srcs = [gb, ub, db];
                                let lens = [gb.len(), ub.len(), db.len()];
                                for i in 0..3 {
                                    if !quant::needs_q8_requant(spec[i].0) {
                                        continue;
                                    }
                                    let tc = std::time::Instant::now();
                                    match conv_host_materialize(
                                        fpos[i].1,
                                        lens[i],
                                        spec[i].0,
                                        spec[i].1,
                                        srcs[i],
                                        &mut conv_done,
                                    ) {
                                        Some(ptr) => hz[i] = ptr,
                                        None => {
                                            hz_ok = false;
                                            break;
                                        }
                                    }
                                    conv_ms += tc.elapsed().as_secs_f32() * 1000.0;
                                }
                            }
                            if hz_ok {
                                let st = slot + 80 + pos * 24;
                                let (vg, vu, vd, kind) = match &admitted {
                                    Some((gp, up, dp, None)) => (*gp as u64, *up as u64, *dp as u64, "device-ready"),
                                    _ => (hz[0] as u64, hz[1] as u64, hz[2] as u64, "host-zero-copy"),
                                };
                                unsafe {
                                    std::ptr::write_volatile(st as *mut u64, vg);
                                    std::ptr::write_volatile((st + 8) as *mut u64, vu);
                                    std::ptr::write_volatile((st + 16) as *mut u64, vd);
                                }
                                if dbg {
                                    if conv_ms > 0.0 {
                                        eprintln!("[watcher] +{:.1}ms l{l} seq{seq} {kind} pos{pos} e{e} conv{conv_ms:.1}ms", t0.elapsed().as_secs_f32()*1000.0);
                                    } else {
                                        eprintln!("[watcher] +{:.1}ms l{l} seq{seq} {kind} pos{pos} e{e}", t0.elapsed().as_secs_f32()*1000.0);
                                    }
                                }
                                continue;
                            }
                            if admitted.is_some() {
                                cache_entries.push((pos, e));
                                continue;
                            }

                            let ptrs = ctx.dr.miss_ptrs(pos);
                            let flagp = slot + 416 + pos * 4;
                            let (inline_stream, cu_w, memcpy_async) = {
                                let evg = ctx.ev.lock().unwrap();
                                (evg.inline_stream, evg.cu.clone(), evg.cu.memcpy_async_fn())
                            };
                            let mut inline_ok = false;
                            let conv_free = spec.iter().all(|sp| !quant::needs_q8_requant(sp.0));
                            if !inline_stream.is_null()
                                && memcpy_async.is_some()
                                && conv_free
                                && std::env::var_os("TENSORHIVE_Q4_NOZCOPY").is_none()
                            {
                                let pieces = [
                                    (fpos[0], gb.len(), ptrs.0),
                                    (fpos[1], ub.len(), ptrs.1),
                                    (fpos[2], db.len(), ptrs.2),
                                ];
                                let mut zc = [0usize; 3];
                                let mut zc_ok = true;
                                for (i, (fp, len, _)) in pieces.iter().enumerate() {
                                    zc_ok = zc_ok && fp.0 == 0 && match arena_translate(fp.1, *len) {
                                        Some((ptr, true)) => { zc[i] = ptr; true }
                                        _ => false,
                                    };
                                }
                                if zc_ok {
                                    inline_ok = true;
                                    let memcpy_async = memcpy_async.unwrap();
                                    for (i, (_, len, dst)) in pieces.iter().enumerate() {
                                        let rc = unsafe {
                                            memcpy_async(*dst, zc[i] as *const std::ffi::c_void, *len, 1, inline_stream)
                                        };
                                        if rc != 0 {
                                            inline_ok = false;
                                            break;
                                        }
                                    }
                                    if inline_ok {
                                        inline_ok = cu_w.stream_write_value32(inline_stream, flagp as u64, seq);
                                    }
                                    if inline_ok {
                                        cu_w.flush_stream_raw(inline_stream);
                                    }
                                    if !inline_ok {
                                        // A partial submission cannot be trusted; drain it
                                        // before the worker fallback rewrites the slot.
                                        let _ = cu_w.sync_stream(inline_stream);
                                    }
                                }
                            }
                            if inline_ok {
                                if dbg {
                                    eprintln!("[watcher] +{:.1}ms l{l} seq{seq} scratch-inline pos{pos} e{e}", t0.elapsed().as_secs_f32()*1000.0);
                                }
                                scratch_pending.push((pos, seq, None, ptrs));
                                continue;
                            }

                            // Non-registered/unusual source fallback: reuse the
                            // ordinary pipelined upload workers, but target the
                            // scratch slot and never touch cache metadata.
                            let flag = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
                            let job = UploadJob {
                                flag_addr: 0,
                                seq,
                                gate: gb.as_ptr(),
                                gate_len: gb.len(),
                                up: ub.as_ptr(),
                                up_len: ub.len(),
                                down: db.as_ptr(),
                                down_len: db.len(),
                                fpos,
                                spec,
                                dst_g: ptrs.0,
                                dst_u: ptrs.1,
                                dst_d: ptrs.2,
                                cu: cu_w.clone(),
                                flag: flag.clone(),
                                enq: std::time::Instant::now(),
                                spec_bytes: 0,
                            };
                            if ctx.ev.lock().unwrap().tx.send(job).is_ok() {
                                if dbg {
                                    eprintln!("[watcher] +{:.1}ms l{l} seq{seq} scratch-worker pos{pos} e{e}", t0.elapsed().as_secs_f32()*1000.0);
                                }
                                scratch_pending.push((pos, seq, Some(flag), ptrs));
                            } else {
                                eprintln!("[watcher] scratch upload enqueue failed l{l} e{e}");
                            }
                        }
                        // pass 2: harvest completion — the copy engine signals
                        // through pinned memory and ensure() folds it into the
                        // per-key flag, so re-ensuring is the completion probe.
                        // Scratch uploads complete either through their per-position
                        // pinned inline flag or the worker Arc flag. On completion
                        // the final device pointers land in the slot's staging rows
                        // for tab_patch.
                        let mut pending = cache_entries.clone();
                        let wait_start = std::time::Instant::now();
                        let mut slow_warned = false;
                        while !pending.is_empty() || !scratch_pending.is_empty() {
                            let mut still = Vec::new();
                            for &(pos, e) in &pending {
                                let (g, u, d) = &ctx.geom[l];
                                let esz = g.rows * g.rb;
                                let usz = u.rows * u.rb;
                                let dsz = d.rows * d.rb;
                                let gb = unsafe { std::slice::from_raw_parts((g.ptr + e * esz) as *const u8, esz) };
                                let ub = unsafe { std::slice::from_raw_parts((u.ptr + e * usz) as *const u8, usz) };
                                let db = unsafe { std::slice::from_raw_parts((d.ptr + e * dsz) as *const u8, dsz) };
                                let spec = [(g.dtype, g.cols), (u.dtype, u.cols), (d.dtype, d.cols)];
                                let fpos = [
                                    (g.shard, g.base + (e * esz) as u64),
                                    (u.shard, u.base + (e * usz) as u64),
                                    (d.shard, d.base + (e * dsz) as u64),
                                ];
                                let r = ctx.ev.lock().unwrap().ensure((l, e), gb, ub, db, spec, fpos, false);
                                match r {
                                    Some((gp, up, dp, None)) => {
                                        let st = slot + 80 + pos * 24;
                                        unsafe {
                                            std::ptr::write_volatile(st as *mut u64, gp as u64);
                                            std::ptr::write_volatile((st + 8) as *mut u64, up as u64);
                                            std::ptr::write_volatile((st + 16) as *mut u64, dp as u64);
                                        }
                                    }
                                    Some((_, _, _, Some(_))) => still.push((pos, e)),
                                    None => {
                                        eprintln!("[watcher] cache admission disappeared l{l} e{e}");
                                        let st = slot + 80 + pos * 24;
                                        unsafe {
                                            std::ptr::write_volatile(st as *mut u64, 0);
                                            std::ptr::write_volatile((st + 8) as *mut u64, 0);
                                            std::ptr::write_volatile((st + 16) as *mut u64, 0);
                                        }
                                    }
                                }
                            }
                            pending = still;

                            let mut sstill = Vec::new();
                            for (pos, sseq, wflag, ptrs) in scratch_pending.drain(..) {
                                let state = match &wflag {
                                    None => {
                                        if vr(slot + 416 + pos * 4) == sseq {
                                            UploadState::Ready
                                        } else {
                                            UploadState::Pending
                                        }
                                    }
                                    Some(f) => classify_upload(f.load(std::sync::atomic::Ordering::Acquire)),
                                };
                                if state == UploadState::Pending {
                                    sstill.push((pos, sseq, wflag, ptrs));
                                    continue;
                                }
                                let ok = state == UploadState::Ready;
                                let st = slot + 80 + pos * 24;
                                if ok {
                                    unsafe {
                                        std::ptr::write_volatile(st as *mut u64, ptrs.0 as u64);
                                        std::ptr::write_volatile((st + 8) as *mut u64, ptrs.1 as u64);
                                        std::ptr::write_volatile((st + 16) as *mut u64, ptrs.2 as u64);
                                    }
                                } else {
                                    eprintln!("[watcher] scratch upload failed l{l}");
                                    unsafe {
                                        std::ptr::write_volatile(st as *mut u64, 0);
                                        std::ptr::write_volatile((st + 8) as *mut u64, 0);
                                        std::ptr::write_volatile((st + 16) as *mut u64, 0);
                                    }
                                }
                            }
                            scratch_pending = sstill;

                            if !pending.is_empty() || !scratch_pending.is_empty() {
                                if !slow_warned && wait_start.elapsed() > std::time::Duration::from_secs(2) {
                                    let pinline = scratch_pending.iter().filter(|x| x.2.is_none()).map(|x| x.0).collect::<Vec<_>>();
                                    let pworker = scratch_pending.iter().filter(|x| x.2.is_some()).map(|x| x.0).collect::<Vec<_>>();
                                    let pcache = pending.iter().map(|x| format!("p{}e{}", x.0, x.1)).collect::<Vec<_>>();
                                    eprintln!("[watcher] +{:.1}ms upload completion slow l{l} wait{:.1}ms cache={pcache:?} scratch-inline={pinline:?} scratch-worker={pworker:?}",
                                        t0.elapsed().as_secs_f32()*1000.0,
                                        wait_start.elapsed().as_secs_f32()*1000.0);
                                    slow_warned = true;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        if dbg {
                            eprintln!("[watcher] +{:.1}ms l{l} seq{seq} uploaded {target} misses wait{:.1}ms",
                                t0.elapsed().as_secs_f32()*1000.0,
                                wait_start.elapsed().as_secs_f32()*1000.0);
                        }
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                        unsafe { std::ptr::write_volatile((slot + 4) as *mut u32, seq) };
                        last_done[l] = seq;
                        any = true;
                    }
                    if !any {
                        std::hint::spin_loop();
                    }
                }
            })
            .ok();
    }

    /// Per-layer effective expert matrix geometry for the multi kernels.
    /// Kernel-less source dtypes follow the same contract as the host multi
    /// path: upload workers requantize them to Q8_0, so device execution sees
    /// the converted row geometry rather than the file dtype.
    fn expert_mats(&self, l: usize) -> Option<((u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize))> {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let load = |t: &TensorInfo, cols: usize| -> Option<(u32, usize, usize)> {
            let mut dtype = t.dtype;
            let mut rb = quant::nbytes(t.dtype, cols).ok()?;
            if quant::needs_q8_requant(dtype) {
                dtype = quant::GGML_TYPE_Q8_0;
                rb = cols / 32 * 34;
            }
            let bb = match dtype {
                quant::GGML_TYPE_Q8_0 => 34,
                quant::GGML_TYPE_Q4_K => 144,
                quant::GGML_TYPE_Q5_K => 176,
                quant::GGML_TYPE_Q6_K => 210,
                _ => return None,
            };
            let ok = match dtype {
                quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q5_K => rb % 16 == 0 && cols % 256 == 0,
                quant::GGML_TYPE_Q6_K => cols % 256 == 0,
                quant::GGML_TYPE_Q8_0 => cols % 32 == 0,
                _ => false,
            };
            if !ok { return None; }
            Some((dtype, rb, rb / bb))
        };
        let gate_t = self.w.t(&format!("blk.{l}.ffn_gate_exps.weight")).ok()?;
        let up_t = self.w.t(&format!("blk.{l}.ffn_up_exps.weight")).ok()?;
        let down_t = self.w.t(&format!("blk.{l}.ffn_down_exps.weight")).ok()?;
        let sg_t = self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")).ok()?;
        let su_t = self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")).ok()?;
        let sd_t = self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")).ok()?;
        if std::env::var_os("TENSORHIVE_Q4_MATDBG").is_some() {
            static ONCE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> = std::sync::OnceLock::new();
            let seen = ONCE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
            if seen.lock().unwrap().insert(l) {
                eprintln!("[matdbg] l{l} gate={} up={} down={} sg={} su={} sd={}",
                    gate_t.dtype, up_t.dtype, down_t.dtype, sg_t.dtype, su_t.dtype, sd_t.dtype);
            }
        }
        Some((
            load(gate_t, embd)?, load(up_t, embd)?, load(down_t, ff)?,
            load(sg_t, embd)?, load(su_t, embd)?, load(sd_t, ff)?,
        ))
    }

    /// Device-resolved expert chain: the graph opens with route_resolve
    /// (softmax + stable top-k + cache lookup + table construction on device),
    /// a doorbell that holds only while a watcher DMAs the rare missed
    /// experts, and a patch kernel copying their final pointers — then runs
    /// the identical gemv sequence. The host never enters the routing path.
    #[allow(clippy::too_many_arguments)]
    fn expert_chain_devres_direct(
        &self,
        l: usize,
        pos: usize,
        m: ((u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize), (u32, usize, usize)),
        nexp: usize,
        ff_d: usize,
        embd_d: usize,
    ) -> bool {
        self.expert_chain_devres(l, pos, m.0, m.1, m.2, m.3, m.4, m.5, nexp, ff_d, embd_d).is_some()
    }

    fn expert_chain_devres(
        &self,
        l: usize,
        pos: usize,
        gm: (u32, usize, usize),
        um: (u32, usize, usize),
        dm: (u32, usize, usize),
        sgm: (u32, usize, usize),
        sum: (u32, usize, usize),
        sdm: (u32, usize, usize),
        nexp: usize,
        ff: usize,
        embd: usize,
    ) -> Option<()> {
        self.expert_chain_devres_res(l, pos, gm.0 != um.0, nexp)?;
        let ws = self.expws.as_ref()?;
        let dr = self.devres.as_ref()?;
        let slot = l % 64;
        let tab_ptr = unsafe { dr.tabs.ptr().add(slot * 256) };
        self.expert_chain_kernels(
            std::ptr::null(),
            tab_ptr,
            gm, um, dm, sgm, sum, sdm,
            nexp, ff, embd, true, false,
        )?;
        Some(())
    }

    /// Windowed device-resolution half: identical route_resolve/doorbell/
    /// tab_patch sequence, but reads router logits from the window row stride
    /// and publishes a fresh synthetic sequence first. Ring/table slot reuse across
    /// positions is safe because the compute stream itself orders position p's
    /// expert gemvs before position p+1's resolver kernel.
    fn expert_chain_devres_win_res(
        &self,
        l: usize,
        pos: usize,
        mix: bool,
        nexp: usize,
        logits_ptr: *mut std::ffi::c_void,
    ) -> Option<()> {
        let dr = self.devres.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let slot = l % 64;
        let tab_ptr = unsafe { dr.tabs.ptr().add(slot * 256) };
        let ring = unsafe { (dr.pinring as *mut u8).add(slot * 512) };
        let misscnt = ring as *mut std::ffi::c_void;
        let done_pin = unsafe { ring.add(4) } as *mut std::ffi::c_void;
        let misss = unsafe { ring.add(16) } as *mut std::ffi::c_void;
        let staging = unsafe { ring.add(80) } as *mut std::ffi::c_void;
        let mirror_l = unsafe { dr.mirror.ptr().add(l * 257 * 3 * 8) };
        let sptr_l = unsafe { mirror_l.add(256 * 3 * 8) };
        let ctrl_l = unsafe { dr.ctrl.ptr().add(slot * 256) };

        {
            // Speculative windows recompute rejected positions, so the absolute
            // model position is NOT a unique resolution sequence. Increment a
            // dedicated device epoch instead: this is graph-replay safe and
            // immune to attention paths overwriting the ordinary posd cell.
            let mut a_p = dr.winseq.ptr();
            let mut args = [crate::cuda::Cuda::arg_ptr(&mut a_p)];
            if !cu.launch("pos_inc", 1, 32, 0, &mut args) {
                eprintln!("[devres] win seq increment failed l{l} p{pos}");
                return None;
            }
        }
        {
            let mut a_logits = logits_ptr;
            let mut a_mirror = mirror_l;
            let mut a_sptr = sptr_l;
            let mut a_tab = tab_ptr;
            let mut a_misss = misss;
            let mut a_misscnt = misscnt;
            let mut a_pos = dr.winseq.ptr();
            let mut a_layer: i32 = l as i32;
            let mut a_nexp: i32 = 256;
            let mut a_k: i32 = (nexp - 1) as i32;
            let mut a_mix: i32 = mix as i32;
            let mut a_ctrl = ctrl_l;
            static TRACE_EN: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let mut a_trace: i32 = *TRACE_EN.get_or_init(|| {
                if std::env::var_os("TENSORHIVE_Q4_ROUTETRACE").is_some() { 1 } else { 0 }
            });
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_logits),
                crate::cuda::Cuda::arg_ptr(&mut a_mirror),
                crate::cuda::Cuda::arg_ptr(&mut a_sptr),
                crate::cuda::Cuda::arg_ptr(&mut a_tab),
                crate::cuda::Cuda::arg_ptr(&mut a_misss),
                crate::cuda::Cuda::arg_ptr(&mut a_misscnt),
                crate::cuda::Cuda::arg_ptr(&mut a_pos),
                crate::cuda::Cuda::arg_i32(&mut a_layer),
                crate::cuda::Cuda::arg_i32(&mut a_nexp),
                crate::cuda::Cuda::arg_i32(&mut a_k),
                crate::cuda::Cuda::arg_i32(&mut a_mix),
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl),
                crate::cuda::Cuda::arg_i32(&mut a_trace),
            ];
            if !cu.launch("route_resolve", 1, 256, 0, &mut args) {
                eprintln!("[devres] win route_resolve launch failed l{l}");
                return None;
            }
        }
        {
            let mut a_ctrl2 = ctrl_l;
            let mut a_done = done_pin;
            static SETTLE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let mut a_settle: i32 = *SETTLE.get_or_init(|| {
                std::env::var("TENSORHIVE_Q4_DEVRES_SETTLE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            });
            let mut dargs = [
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl2),
                crate::cuda::Cuda::arg_ptr(&mut a_done),
                crate::cuda::Cuda::arg_i32(&mut a_settle),
            ];
            if !cu.launch("miss_doorbell", 1, 32, 0, &mut dargs) {
                eprintln!("[devres] win miss_doorbell launch failed l{l}");
                return None;
            }
            let mut a_tab2 = tab_ptr;
            let mut a_ctrl3 = ctrl_l;
            let mut a_staging = staging;
            let mut a_mix2: i32 = mix as i32;
            let mut pargs = [
                crate::cuda::Cuda::arg_ptr(&mut a_tab2),
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl3),
                crate::cuda::Cuda::arg_ptr(&mut a_staging),
                crate::cuda::Cuda::arg_i32(&mut a_mix2),
            ];
            if !cu.launch("tab_patch", 1, 32, 0, &mut pargs) {
                eprintln!("[devres] win tab_patch launch failed l{l}");
                return None;
            }
        }
        Some(())
    }

    // resolution half of the devres chain: route_resolve + doorbell +
    // tab_patch. Split out so graph-capture bisection can record/replay the
    // halves independently (TENSORHIVE_Q4_NOG_RES / TENSORHIVE_Q4_NOG_KERN).
    fn expert_chain_devres_res(
        &self,
        l: usize,
        pos: usize,
        mix: bool,
        nexp: usize,
    ) -> Option<()> {
        let ws = self.expws.as_ref()?;
        let dr = self.devres.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let hcws = self.hcws.as_ref()?;
        let slot = l % 64;
        let tab_ptr = unsafe { dr.tabs.ptr().add(slot * 256) };
        let ring = unsafe { (dr.pinring as *mut u8).add(slot * 512) };
        let misscnt = ring as *mut std::ffi::c_void;
        let done_pin = unsafe { ring.add(4) } as *mut std::ffi::c_void;
        let misss = unsafe { ring.add(16) } as *mut std::ffi::c_void;
        let staging = unsafe { ring.add(80) } as *mut std::ffi::c_void;
        let mirror_l = unsafe { dr.mirror.ptr().add(l * 257 * 3 * 8) };
        let sptr_l = unsafe { mirror_l.add(256 * 3 * 8) };
        let ctrl_l = unsafe { dr.ctrl.ptr().add(slot * 256) };

        // 1. routing resolution on device
        {
            // read the same place the ffn prologue wrote the router logits:
            // the zero-copy pinned slab when present (device-accessible via
            // UVA), the proj2 device fallback otherwise — matching the host
            // resolution path bit for bit. The pin writer targets the PARITY
            // TAIL slot, not the buffer base — the resolver previously read
            // the base and resolved never-written memory.
            // Device-resolution consumes the device-memory mirror. Reading
            // the pinned gemv target here reintroduces the PCIe posted-write
            // race this mirror exists to eliminate.
            let mut a_logits = Self::rlogit_slot_ptr(hcws, l);
            let mut a_mirror = mirror_l;
            let mut a_sptr = sptr_l;
            let mut a_tab = tab_ptr;
            let mut a_misss = misss;
            let mut a_misscnt = misscnt;
            let mut a_pos = hcws.posd.ptr();
            let mut a_layer: i32 = l as i32;
            let mut a_nexp: i32 = 256;
            let mut a_k: i32 = (nexp - 1) as i32;
            let mut a_mix: i32 = mix as i32;
            let mut a_ctrl = ctrl_l;
            static TRACE_EN: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let mut a_trace: i32 = *TRACE_EN.get_or_init(|| {
                if std::env::var_os("TENSORHIVE_Q4_ROUTETRACE").is_some() { 1 } else { 0 }
            });
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_logits),
                crate::cuda::Cuda::arg_ptr(&mut a_mirror),
                crate::cuda::Cuda::arg_ptr(&mut a_sptr),
                crate::cuda::Cuda::arg_ptr(&mut a_tab),
                crate::cuda::Cuda::arg_ptr(&mut a_misss),
                crate::cuda::Cuda::arg_ptr(&mut a_misscnt),
                crate::cuda::Cuda::arg_ptr(&mut a_pos),
                crate::cuda::Cuda::arg_i32(&mut a_layer),
                crate::cuda::Cuda::arg_i32(&mut a_nexp),
                crate::cuda::Cuda::arg_i32(&mut a_k),
                crate::cuda::Cuda::arg_i32(&mut a_mix),
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl),
                crate::cuda::Cuda::arg_i32(&mut a_trace),
            ];
            if !cu.launch("route_resolve", 1, 256, 0, &mut args) {
                eprintln!("[devres] route_resolve launch failed l{l}");
                return None;
            }
        }
        // diagnostics: dump the device-built table for layer 0 — weights are
        // cache-independent and must match the host path bit for bit
        if l == 0 && std::env::var_os("TENSORHIVE_Q4_DEVTAB").is_some() {
            cu.flush_stream();
            cu.sync_dev();
            let mut img = [0u8; 252];
            let okd = cu.download_ptr(tab_ptr, &mut img);
            if okd {
                let w = unsafe { std::slice::from_raw_parts(img.as_ptr().add(216) as *const f32, 9) };
                let g = unsafe { std::slice::from_raw_parts(img.as_ptr() as *const u64, 9) };
                eprintln!("[devtab] l0 pos{pos} weights={:.6?} gates={:x?}", w, g);
            }
        }
        // 2. doorbell + patch: hit-only layers pass through instantly; on a
        // miss the stream holds until the watcher has DMAed the experts into
        // the cache and published the final pointers in the pinned staging
        // rows, then tab_patch folds them into the indirection table. Every
        // expert is therefore gpu-computed in fixed table order — bitwise
        // identical to host-mode resolution regardless of hit timing.
        {
            let mut a_ctrl2 = ctrl_l;
            let mut a_done = done_pin;
            static SETTLE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            let mut a_settle: i32 = *SETTLE.get_or_init(|| {
                std::env::var("TENSORHIVE_Q4_DEVRES_SETTLE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            });
            let mut dargs = [
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl2),
                crate::cuda::Cuda::arg_ptr(&mut a_done),
                crate::cuda::Cuda::arg_i32(&mut a_settle),
            ];
            if !cu.launch("miss_doorbell", 1, 32, 0, &mut dargs) {
                eprintln!("[devres] miss_doorbell launch failed l{l}");
                return None;
            }
            let mut a_tab2 = tab_ptr;
            let mut a_ctrl3 = ctrl_l;
            let mut a_staging = staging;
            let mut a_mix2: i32 = mix as i32;
            let mut pargs = [
                crate::cuda::Cuda::arg_ptr(&mut a_tab2),
                crate::cuda::Cuda::arg_ptr(&mut a_ctrl3),
                crate::cuda::Cuda::arg_ptr(&mut a_staging),
                crate::cuda::Cuda::arg_i32(&mut a_mix2),
            ];
            if !cu.launch("tab_patch", 1, 32, 0, &mut pargs) {
                eprintln!("[devres] tab_patch launch failed l{l}");
                return None;
            }
        }
        Some(())
    }

    // kernels half of the devres chain: quantize + fused gemv sequence over
    // the (already patched) indirection table — capture-bisect counterpart.
    fn expert_chain_devres_kern(
        &self,
        l: usize,
        gm: (u32, usize, usize),
        um: (u32, usize, usize),
        dm: (u32, usize, usize),
        sgm: (u32, usize, usize),
        sum: (u32, usize, usize),
        sdm: (u32, usize, usize),
        nexp: usize,
        ff: usize,
        embd: usize,
    ) -> Option<()> {
        let dr = self.devres.as_ref()?;
        let slot = l % 64;
        let tab_ptr = unsafe { dr.tabs.ptr().add(slot * 256) };
        self.expert_chain_kernels(
            std::ptr::null(),
            tab_ptr,
            gm, um, dm, sgm, sum, sdm,
            nexp, ff, embd, true, false,
        )?;
        Some(())
    }

    #[inline]
    fn dp4a_enabled() -> bool {
        static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ONCE.get_or_init(|| std::env::var_os("TENSORHIVE_GEMV_DP4A").is_some())
    }

    fn run_maybe_graphed(
        &self,
        store: &std::sync::Mutex<Vec<Option<usize>>>,
        l: usize,
        cu: &crate::cuda::Cuda,
        kernels: impl Fn(&Self) -> Option<()>,
    ) -> bool {
        const WARMED: usize = usize::MAX;
        const DISABLED: usize = usize::MAX - 1;
        if std::env::var_os("TENSORHIVE_Q4_NOGRAPH").is_some() || !cu.graphs_available() {
            return kernels(self).is_some();
        }
        {
            if let Ok(v) = store.lock() {
                match v.get(l) {
                    Some(Some(g)) if *g != WARMED && *g != DISABLED => {
                        GRAPH_REPLAY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if std::env::var_os("TENSORHIVE_Q4_GRAPHDBG").is_some() {
                            eprintln!("[graphdbg] key{l} REPLAY");
                        }
                        return cu.launch_graph(*g);
                    }
                    Some(Some(g)) if *g == DISABLED => {
                        return kernels(self).is_some();
                    }
                    _ => {}
                }
            }
        }
        let mut warmed = false;
        {
            if let Ok(mut v) = store.lock() {
                if v.len() < 512 {
                    v.resize(512, None);
                }
                match v[l] {
                    None => {
                        v[l] = Some(WARMED);
                        if std::env::var_os("TENSORHIVE_Q4_GRAPHDBG").is_some() {
                            eprintln!("[graphdbg] key{l} first-use warmup imperative");
                        }
                        return kernels(self).is_some();
                    }
                    Some(WARMED) => {
                        warmed = true;
                    }
                    _ => {}
                }
            }
        }
        if !warmed {
            return kernels(self).is_some();
        }
        // second use: weights are resident — capture records only kernel
        // launches, then replay produces this pass's real output.
        if std::env::var_os("TENSORHIVE_Q4_GRAPHDBG").is_some() {
            eprintln!("[graphdbg] key{l} CAPTURE");
        }
        let _guard = cu.capture_lock();
        if !cu.begin_capture() {
            if let Ok(mut v) = store.lock() {
                v[l] = Some(DISABLED);
            }
            return kernels(self).is_some();
        }
        let rec_ok = kernels(self).is_some();
        let exec = cu.end_capture_instantiate();
        match exec {
            Some(g) if rec_ok => {
                if let Ok(mut v) = store.lock() {
                    v[l] = Some(g);
                }
                GRAPH_OK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cu.launch_graph(g)
            }
            _ => {
                if let Ok(mut v) = store.lock() {
                    v[l] = Some(DISABLED);
                }
                kernels(self).is_some()
            }
        }
    }

    /// Full attention-side prologue for a GDN layer behind one sync: the hc
    /// mixing chain plus the qkvz and beta/alpha projections reading the
    /// device-resident mixed vector. Returns (qkvz, ba, inject).
    fn gdn_proj_chain(&self, res_flat: &[f32], l: usize) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;
        let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
        let val_dim = cfg.ssm_d_state * cfg.ssm_dt_rank;
        let qkvz_rows = conv_ch + val_dim;
        let nvh = cfg.ssm_dt_rank;

        self.hc_chain_launch(
            res_flat,
            l,
            false,
            &format!("blk.{l}.hc_attn_down_inject.weight"),
            &format!("blk.{l}.hc_attn_up.weight"),
        )?;

        // projection weights
        let qn = format!("blk.{l}.attn_qkv_gate.weight");
        let bn = format!("blk.{l}.ssm_beta_alpha.weight");
        let qt = self.w.t(&qn).ok()?;
        let bt = self.w.t(&bn).ok()?;
        let qb = self.w.g.tensor_bytes(qt).ok()?;
        let bb = self.w.g.tensor_bytes(bt).ok()?;
        let q_cols = qt.dims[0] as usize;
        let q_rows: usize = qt.dims[1..].iter().product::<u64>() as usize;
        let b_cols = bt.dims[0] as usize;
        let b_rows: usize = bt.dims[1..].iter().product::<u64>() as usize;
        if q_rows > 16384 || b_rows > 1024 {
            return None;
        }
        let qwptr = cu.quant_weight_ptr(&qn, q_rows, q_cols, qt.dtype, qb)?;
        let bwptr = cu.quant_weight_ptr(&bn, b_rows, b_cols, bt.dtype, bb)?;

        // both projections read the chain's device-resident mixed output
        let q8ok = Self::dp4a_enabled() && cu.quantize_q8_ptr(ws.mixed.ptr(), q_cols, ws.q8v.ptr(), ws.q8s.ptr());
        // dense fusion: qkv_gate and beta_alpha are independent projections of
        // the same q8 input — one launch when both are q8_0 with equal cols.
        let merged_qb = q8ok
            && std::env::var_os("TENSORHIVE_Q4_NODENSEFUSE").is_none()
            && qt.dtype == quant::GGML_TYPE_Q8_0
            && bt.dtype == quant::GGML_TYPE_Q8_0
            && q_cols == b_cols
            && q_cols % 32 == 0
            && q_cols <= 8192
            && match quant::nbytes(quant::GGML_TYPE_Q8_0, q_cols) {
                Ok(rb) => cu.gemv2_q8_0_q8_ptr(
                    qwptr, bwptr, ws.q8v.ptr(), ws.q8s.ptr(),
                    ws.proj.ptr(), ws.proj2.ptr(),
                    q_rows, b_rows, q_cols, rb, rb / 34,
                ),
                Err(_) => false,
            };
        if !merged_qb {
            let done_q = if q8ok {
                Self::gemv_chain_q8(cu, ws, qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
            } else {
                cu.gemv_dev_raw_float_ptr(qwptr, q_rows, q_cols, qt.dtype, ws.mixed.ptr(), ws.proj.ptr())
            };
            if !done_q {
                return None;
            }
            let done_b = if q8ok {
                Self::gemv_chain_q8(cu, ws, bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
            } else {
                cu.gemv_dev_raw_float_ptr(bwptr, b_rows, b_cols, bt.dtype, ws.mixed.ptr(), ws.proj2.ptr())
            };
            if !done_b {
                return None;
            }
        }

        if !cu.sync_dev() {
            return None;
        }
        let mut qkvz = vec![0f32; qkvz_rows];
        let mut ba = vec![0f32; 2 * nvh];
        let mut lo_inj = vec![0f32; hclr + hc];
        let total = qkvz_rows + 2 * nvh + hclr + hc;
        if !ws.pin.is_null() && total <= ws.pin_floats {
            let p = ws.pin as *mut f32;
            let mut off = 0usize;
            let mut ok = true;
            for (src, n) in [
                (ws.proj.ptr(), qkvz_rows),
                (ws.proj2.ptr(), 2 * nvh),
                (ws.lo_inj.ptr(), hclr + hc),
            ] {
                if ok && cu.download_pin(src, unsafe { p.add(off) }, n) {
                    off += n;
                } else {
                    ok = false;
                }
            }
            if !ok {
                return None;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(p, qkvz.as_mut_ptr(), qkvz_rows);
                std::ptr::copy_nonoverlapping(p.add(qkvz_rows), ba.as_mut_ptr(), 2 * nvh);
                std::ptr::copy_nonoverlapping(p.add(qkvz_rows + 2 * nvh), lo_inj.as_mut_ptr(), hclr + hc);
            }
        } else {
            if !cu.download(&ws.proj, &mut qkvz) {
                return None;
            }
            if !cu.download(&ws.proj2, &mut ba) {
                return None;
            }
            if !cu.download(&ws.lo_inj, &mut lo_inj) {
                return None;
            }
        }
        let inject: Vec<f32> = lo_inj[hclr..hclr + hc].iter().map(|v| v * inv).collect();
        let _ = n_embd;
        Some((qkvz, ba, inject))
    }

    fn hc_mix_dev(
        &self,
        res_flat: &[f32],
        l: usize,
        ffn: bool,
        down_inject_name: &str,
        up_name: &str,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;
        self.hc_chain_launch(res_flat, l, ffn, down_inject_name, up_name)?;

        // single sync for the whole chain, then downloads through pinned
        // staging: pageable DtoH copies pay driver bounce-buffer latency
        // (~70us each on WDDM) that dominates the chain's small results.
        if !cu.sync_dev() {
            return None;
        }
        let mut mixed = vec![0f32; n_embd];
        let mut lo_inj = vec![0f32; hclr + hc];
        if !ws.pin.is_null() && n_embd + hclr + hc <= ws.pin_floats {
            let p = ws.pin as *mut f32;
            let mut ok = cu.download_pin(ws.mixed.ptr(), p, n_embd);
            if ok {
                unsafe { std::ptr::copy_nonoverlapping(p, mixed.as_mut_ptr(), n_embd) };
                ok = cu.download_pin(ws.lo_inj.ptr(), unsafe { p.add(n_embd) }, hclr + hc);
                if ok {
                    unsafe { std::ptr::copy_nonoverlapping(p.add(n_embd), lo_inj.as_mut_ptr(), hclr + hc) };
                }
            }
            if !ok {
                return None;
            }
        } else {
            if !cu.download(&ws.mixed, &mut mixed) {
                return None;
            }
            if !cu.download(&ws.lo_inj, &mut lo_inj) {
                return None;
            }
        }
        let inject: Vec<f32> = lo_inj[hclr..hclr + hc].iter().map(|v| v * inv).collect();
        Some((mixed, inject))
    }

    /// hc_mix: mixed [n_embd] stream input for a block, plus inject [hc].
    fn hc_mix(
        &self,
        res_flat: &[f32],
        norm_w: &[f32],
        down_inject_name: &str,
        up_name: &str,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let hc = self.cfg.hc;
        let n_embd = self.cfg.n_embd;
        let hc_lr = self.cfg.hc_lr;
        let xn = self.hc_grouped_norm(res_flat, norm_w);
        // fused down+inject matmul: rows [hc_lr down | hc inject]
        let lo_inject = self.w.matvec(down_inject_name, &xn)?;
        let inv = 1.0 / hc as f32;
        let mut lo = vec![0f32; hc_lr];
        let mut inject = vec![0f32; hc];
        for i in 0..hc_lr {
            lo[i] = silu(lo_inject[i] * inv);
        }
        for i in 0..hc {
            inject[i] = lo_inject[hc_lr + i] * inv;
        }
        let gate = self.w.matvec(up_name, &lo)?;
        let mut mixed = vec![0f32; n_embd];
        for d in 0..n_embd {
            let mut acc = 0f32;
            for s in 0..hc {
                let idx = s * n_embd + d;
                acc += xn[idx] * sigmoid(gate[idx]);
            }
            mixed[d] = acc * inv;
        }
        Ok((mixed, inject))
    }

    /// The output mixer: separate down/up, no inject.
    /// Device-resident head chain: the grouped norm, both hc projections,
    /// the gate mix and the vocab projection run back-to-back on the compute
    /// stream behind the last layer with no intermediate syncs. The host only
    /// syncs once for the logits download. Exact same math as the host path
    /// up to float rounding in the transcendentals; None falls back.
    /// Persistent device logits buffer behind the head chain, allocated once.
    fn head_logit_devptr(cu: &crate::cuda::Cuda, vocab: usize) -> Option<*mut std::ffi::c_void> {
        static LOGITDEV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut lp = LOGITDEV.load(std::sync::atomic::Ordering::Relaxed);
        if lp == 0 {
            let p = cu.alloc_raw(vocab * 4)?;
            match LOGITDEV.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                Ok(_) => lp = p as usize,
                Err(v) => lp = v,
            }
        }
        Some(lp as *mut std::ffi::c_void)
    }

    /// Capturable head kernel sequence: grouped norm, hc down/up mixing,
    /// gate mix, vocab projection into the persistent device logits buffer.
    /// Returns the device pointer the logits land in; the caller syncs and
    /// downloads (outside any graph capture).
    // steps 1-5 of the head chain: res -> grouped rmsnorm -> down proj -> silu ->
    // up proj -> gatemix, leaving the position's mixed embedding in ws.mixed.
    // split out so windowed decode can run the cheap per-row part per position
    // and amortize the vocab projection (step 6) in one multi-row gemv.
    fn head_pre_chain_kernels(&self, ws: &HcWorkspace, cu: &crate::cuda::Cuda) -> bool {
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;

        // head gamma, uploaded once (leak-once cache; process-lifetime)
        static HEADGAMMA: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut gp = HEADGAMMA.load(std::sync::atomic::Ordering::Relaxed);
        if gp == 0 {
            let gbytes: &[u8] = unsafe {
                std::slice::from_raw_parts(self.hc_head_norm.as_ptr() as *const u8, self.hc_head_norm.len() * 4)
            };
            let Some(p) = cu.alloc_raw(gbytes.len()) else { return false; };
            if !cu.upload_bytes_raw(p, gbytes) {
                return false;
            }
            match HEADGAMMA.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                Ok(_) => gp = p as usize,
                Err(v) => gp = v,
            }
        }

        // 1. grouped rmsnorm with the head gamma
        {
            let mut a_res = ws.res.ptr();
            let mut a_g = gp as *mut std::ffi::c_void;
            let mut a_xn = ws.xn.ptr();
            let mut a_e = n_embd as i32;
            let mut a_eps = cfg.eps;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_res),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if !cu.launch("hc_norm", hc as u32, 256, 0, &mut args) {
                return false;
            }
        }
        // 2. down projection rows hc_lr cols hc*embd
        let Some(dt) = self.w.t("output_hc_down.weight").ok() else { return false; };
        let Some(db) = self.w.g.tensor_bytes(dt).ok() else { return false; };
        let d_cols = dt.dims[0] as usize;
        let d_rows: usize = dt.dims[1..].iter().product::<u64>() as usize;
        let Some(dwptr) = cu.quant_weight_ptr("output_hc_down.weight", d_rows, d_cols, dt.dtype, db) else { return false; };
        if !cu.gemv_dev_raw_float(dwptr, d_rows, d_cols, dt.dtype, &ws.xn, &ws.lo_inj) {
            return false;
        }
        // 3. lo = silu(lo_inj * inv)
        {
            let mut a_li = ws.lo_inj.ptr();
            let mut a_lo = ws.lo.ptr();
            let mut a_n = hclr as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_li),
                crate::cuda::Cuda::arg_ptr(&mut a_lo),
                crate::cuda::Cuda::arg_i32(&mut a_n),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            if !cu.launch("hc_lo", ((hclr + 255) / 256) as u32, 256, 0, &mut args) {
                return false;
            }
        }
        // 4. up projection rows hc*embd cols hc_lr
        let Some(ut) = self.w.t("output_hc_up.weight").ok() else { return false; };
        let Some(ub) = self.w.g.tensor_bytes(ut).ok() else { return false; };
        let u_cols = ut.dims[0] as usize;
        let u_rows: usize = ut.dims[1..].iter().product::<u64>() as usize;
        let Some(uwptr) = cu.quant_weight_ptr("output_hc_up.weight", u_rows, u_cols, ut.dtype, ub) else { return false; };
        if !cu.gemv_dev_raw_float(uwptr, u_rows, u_cols, ut.dtype, &ws.lo, &ws.gate) {
            return false;
        }
        // 5. gate mix into mixed
        {
            let mut a_xn = ws.xn.ptr();
            let mut a_g = ws.gate.ptr();
            let mut a_m = ws.mixed.ptr();
            let mut a_e = n_embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_m),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
            ];
            if !cu.launch("hc_gatemix", ((n_embd + 255) / 256) as u32, 256, 0, &mut args) {
                return false;
            }
        }
        true
    }

    fn head_chain_kernels(&self, ws: &HcWorkspace, cu: &crate::cuda::Cuda) -> Option<*mut std::ffi::c_void> {
        if std::env::var_os("TENSORHIVE_Q4_NOGPUHEAD").is_some() {
            return None;
        }
        let lp = Self::head_logit_devptr(cu, self.cfg.vocab)? as usize;
        if !self.head_pre_chain_kernels(ws, cu) {
            return None;
        }
        // 6. vocab projection device-to-device
        let ht = self.w.t("output.weight").ok()?;
        let hb = self.w.g.tensor_bytes(ht).ok()?;
        let h_cols = ht.dims[0] as usize;
        let h_rows: usize = ht.dims[1..].iter().product::<u64>() as usize;
        let hwptr = cu.quant_weight_ptr("output.weight", h_rows, h_cols, ht.dtype, hb)?;
        if h_cols != self.cfg.n_embd {
            return None;
        }
        if !cu.gemv_dev_raw_float_ptr(hwptr, h_rows, h_cols, ht.dtype, ws.mixed.ptr(), lp as *mut std::ffi::c_void) {
            return None;
        }
        Some(lp as *mut std::ffi::c_void)
    }

    fn head_chain_gpu(&self, ws: &HcWorkspace, cu: &crate::cuda::Cuda) -> Option<Vec<f32>> {
        let lp = self.head_chain_kernels(ws, cu)?;
        if !cu.sync_dev() {
            return None;
        }
        let vocab = self.cfg.vocab;
        let mut logits = vec![0f32; vocab];
        let lbytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, vocab * 4)
        };
        if !cu.download_ptr(lp, lbytes) {
            return None;
        }
        Some(logits)
    }

    fn hc_mix_head(&self, res_flat: &[f32]) -> Result<Vec<f32>> {
        let hc = self.cfg.hc;
        let n_embd = self.cfg.n_embd;
        let hc_lr = self.cfg.hc_lr;
        let xn = self.hc_grouped_norm(res_flat, &self.hc_head_norm);
        let lo = self.w.matvec("output_hc_down.weight", &xn)?;
        let inv = 1.0 / hc as f32;
        let mut lo_act = vec![0f32; hc_lr];
        for i in 0..hc_lr {
            lo_act[i] = silu(lo[i] * inv);
        }
        let gate = self.w.matvec("output_hc_up.weight", &lo_act)?;
        let mut mixed = vec![0f32; n_embd];
        for d in 0..n_embd {
            let mut acc = 0f32;
            for s in 0..hc {
                let idx = s * n_embd + d;
                acc += xn[idx] * sigmoid(gate[idx]);
            }
            mixed[d] = acc * inv;
        }
        Ok(mixed)
    }

    /// res[s][d] += block_out[d] * 2*sigmoid(inject[s])
    fn hc_combine(&self, res_flat: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let n_embd = self.cfg.n_embd;
        for s in 0..self.cfg.hc {
            let w = 2.0 * sigmoid(inject[s]);
            for d in 0..n_embd {
                res_flat[s * n_embd + d] += block_out[d] * w;
            }
        }
    }

    // ---- GDN ---------------------------------------------------------------

    /// One decode step of a Gated DeltaNet layer. Mutates state.
    fn gdn_step(&self, st: &mut Q4State, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let tp = std::time::Instant::now();
        let qkvz = self.w.matvec(&format!("blk.{l}.attn_qkv_gate.weight"), x)?;
        let ba = self.w.matvec(&format!("blk.{l}.ssm_beta_alpha.weight"), x)?;
        ATTN_PROJ_NS.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.gdn_core(st, l, qkvz, ba)
    }

    /// GDN recurrence and output projection with precomputed fused
    /// projections — shared by the host-matvec path and the device chain.
    fn gdn_core(&self, st: &mut Q4State, l: usize, qkvz: Vec<f32>, ba: Vec<f32>) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.ssm_d_state;       // 128
        let nkh = cfg.ssm_n_group;      // 16
        let nvh = cfg.ssm_dt_rank;      // 32
        let key_dim = hd * nkh;         // 2048
        let val_dim = hd * nvh;         // 4096
        let conv_ch = key_dim * 2 + val_dim; // 8192
        let dc = cfg.ssm_d_conv;        // 4
        let gi = self.gdn_idx(l);

        let qkv = qkvz[..conv_ch].to_vec();
        let z = &qkvz[conv_ch..];
        let tm = std::time::Instant::now();
        let beta_in = &ba[..nvh];
        let alpha_in = &ba[nvh..];

        // causal depthwise conv over qkv channels; weight layout w[k + dc*c]
        // (k fast); tap dc-1 multiplies the current raw input.
        let conv_w = &self.ssm_conv[gi];
        let hist = &mut st.gdn_conv[l];
        let mut conv_out = vec![0f32; conv_ch];
        for c in 0..conv_ch {
            let mut acc = 0f32;
            for k in 0..dc - 1 {
                acc += conv_w[k + dc * c] * hist[c * (dc - 1) + k];
            }
            acc += conv_w[dc - 1 + dc * c] * qkv[c];
            conv_out[c] = silu(acc);
        }
        // shift history (oldest first), append the current raw input
        for c in 0..conv_ch {
            for k in 0..dc - 2 {
                hist[c * (dc - 1) + k] = hist[c * (dc - 1) + k + 1];
            }
            hist[c * (dc - 1) + dc - 2] = qkv[c];
        }

        // split q/k/v, L2-normalize q,k per head: x / sqrt(sum^2 + eps)
        let epsn = self.cfg.eps;
        let l2 = |v: &mut [f32]| {
            for h in 0..v.len() / hd {
                let row = &mut v[h * hd..(h + 1) * hd];
                let mut ss = 0f32;
                for &x in row.iter() {
                    ss += x * x;
                }
                let scale = 1.0 / (ss + epsn).sqrt();
                for x in row.iter_mut() {
                    *x *= scale;
                }
            }
        };
        let mut q = conv_out[..key_dim].to_vec();
        let mut k = conv_out[key_dim..key_dim * 2].to_vec();
        let v = &conv_out[key_dim * 2..];
        l2(&mut q);
        l2(&mut k);

        // recurrence per value head; k/q shared by groups of v-heads (vh % nkh).
        // Heads are independent: parallel over heads, vectorized inner dots —
        // this loop is pure fp32 compute and measured as a major decode cost.
        let state = &mut st.gdn_state[l];
        let scale = 1.0 / (hd as f32).sqrt();
        let ssm_dt = &self.ssm_dt[gi];
        let ssm_a = &self.ssm_a[gi];
        ATTN_MISC_NS.fetch_add(tm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let tr = std::time::Instant::now();
        let head_out: Vec<f32> = state
            .par_chunks_mut(hd * hd)
            .enumerate()
            .flat_map(|(vh, s)| {
                let beta = sigmoid(beta_in[vh]);
                let alpha = softplus(alpha_in[vh] + ssm_dt[vh]);
                let g = alpha * ssm_a[vh];
                let decay = g.exp();
                let kh = vh % nkh;
                let q_h = &q[kh * hd..(kh + 1) * hd];
                let k_h = &k[kh * hd..(kh + 1) * hd];
                let v_h = &v[vh * hd..(vh + 1) * hd];
                // decay: S *= exp(g) — scalar per head (non-KDA form)
                for x in s.iter_mut() {
                    *x *= decay;
                }
                // delta[j] = (v[j] - sum_i S[i][j] k[i]) * beta; s[j*hd+i] = S[i][j]
                let mut delta = [0f32; 128];
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    delta[j] = (v_h[j] - crate::simd::dot(row, k_h)) * beta;
                }
                // S[i][j] += k[i] * delta[j]
                for j in 0..hd {
                    let row = &mut s[j * hd..(j + 1) * hd];
                    let dj = delta[j];
                    for i in 0..hd {
                        row[i] += k_h[i] * dj;
                    }
                }
                // out[j] = sum_i S[i][j] q[i] / sqrt(hd) — uses the UPDATED state
                let mut o = [0f32; 128];
                for j in 0..hd {
                    let row = &s[j * hd..(j + 1) * hd];
                    o[j] = crate::simd::dot(row, q_h) * scale;
                }
                o.to_vec()
            })
            .collect();
        let mut out = head_out;

        // gated output norm per head: o * rsqrt(mean(o^2)+eps) * gamma * sigmoid(z)
        let norm_w = &self.ssm_norm[gi];
        for vh in 0..nvh {
            let row = &mut out[vh * hd..(vh + 1) * hd];
            let mut ss = 0f32;
            for &x in row.iter() {
                ss += x * x;
            }
            let rscale = 1.0 / (ss / hd as f32 + epsn).sqrt();
            for j in 0..hd {
                row[j] = row[j] * rscale * norm_w[j] * sigmoid(z[vh * hd + j]);
            }
        }

        ATTN_REC_NS.fetch_add(tr.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let to = std::time::Instant::now();
        let r = self.w.matvec(&format!("blk.{l}.ssm_out.weight"), &out);
        ATTN_OUT_NS.fetch_add(to.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    // ---- QSA attention ------------------------------------------------------

    fn qsa_step(&self, st: &mut Q4State, l: usize, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;          // 256
        let nh = cfg.n_head;            // 16
        let nkv = cfg.n_head_kv;        // 2
        let ai = self.attn_idx(l);

        // q is packed [q|gate] per head: head h occupies 2*hd rows.
        // q/k/v share the input and are independent: batched behind one sync.
        let mut q_full: Vec<f32> = Vec::new();
        let mut k_cur: Vec<f32> = Vec::new();
        let mut v_cur: Vec<f32> = Vec::new();
        let mut batched = false;
        if std::env::var_os("TENSORHIVE_Q4_NOBATCH").is_none() {
            if let Some(cu) = &self.w.cuda {
                let names = [
                    format!("blk.{l}.attn_q.weight"),
                    format!("blk.{l}.attn_k.weight"),
                    format!("blk.{l}.attn_v.weight"),
                ];
                let mut reqs: Vec<(&str, usize, usize, u32, &[u8])> = Vec::with_capacity(3);
                let mut ok = true;
                let mut metas = Vec::new();
                for n in &names {
                    match self.w.t(n) {
                        Ok(t) => {
                            let cols = t.dims[0] as usize;
                            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
                            match self.w.g.tensor_bytes(t) {
                                Ok(b) => metas.push((n.as_str(), rows, cols, t.dtype, b)),
                                Err(_) => { ok = false; break; }
                            }
                        }
                        Err(_) => { ok = false; break; }
                    }
                }
                if ok {
                    reqs.append(&mut metas);
                    if let Some(outs) = cu.matvec_batch(&reqs, x) {
                        q_full = outs[0].clone();
                        k_cur = outs[1].clone();
                        v_cur = outs[2].clone();
                        batched = true;
                    }
                }
            }
        }
        if !batched {
            q_full = self.w.matvec(&format!("blk.{l}.attn_q.weight"), x)?;
            k_cur = self.w.matvec(&format!("blk.{l}.attn_k.weight"), x)?;
            v_cur = self.w.matvec(&format!("blk.{l}.attn_v.weight"), x)?;
        }
        let q_idx_flat = self.w.matvec(&format!("blk.{l}.indexer.q_proj.weight"), x)?;
        let k_idx_raw = self.w.matvec(&format!("blk.{l}.indexer.k_proj.weight"), x)?;
        let gated = self.qsa_core(st, l, q_full, k_cur, v_cur, q_idx_flat, k_idx_raw, pos)?;
        self.w.matvec(&format!("blk.{l}.attn_output.weight"), &gated)
    }

    /// QSA attention with precomputed projections — shared by the host-matvec
    /// path and the device-chain path.
    fn qsa_core(
        &self,
        st: &mut Q4State,
        l: usize,
        q_full: Vec<f32>,
        k_cur: Vec<f32>,
        v_cur: Vec<f32>,
        q_idx_flat: Vec<f32>,
        k_idx_raw: Vec<f32>,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let positions = self.qsa_maintain_select(st, l, k_cur, &v_cur, &q_idx_flat, &k_idx_raw, pos);
        Ok(self.qsa_host_attention(st, l, &q_full, &positions, pos))
    }

    /// Host-side sparse attention over a selected position set — the fallback
    /// for positions beyond the device-cache horizon or when the indexed
    /// kernels are unavailable. Heads are fully independent — parallelized
    /// across them (rayon); scoring the selection itself already happened in
    /// qsa_maintain_select.
    fn qsa_host_attention(
        &self,
        st: &Q4State,
        l: usize,
        q_full: &[f32],
        positions: &[usize],
        pos: usize,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;          // 256
        let nh = cfg.n_head;            // 16
        let nkv = cfg.n_head_kv;        // 2
        let ai = self.attn_idx(l);

        // per-head rms norm on q; split q and gate
        let mut q_heads = vec![0f32; nh * hd];
        let mut gates = vec![0f32; nh * hd];
        for h in 0..nh {
            let mut normed = vec![0f32; hd];
            rms_norm_into(&q_full[h * 2 * hd..h * 2 * hd + hd], &self.attn_q_norm[ai], cfg.eps, &mut normed);
            q_heads[h * hd..(h + 1) * hd].copy_from_slice(&normed);
            gates[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        for h in 0..nh {
            rope_neox_partial(&mut q_heads[h * hd..(h + 1) * hd], pos, cfg.rope_dim, cfg.rope_base);
        }

        let mut out = vec![0f32; nh * hd];
        let scale = 1.0 / (hd as f32).sqrt();
        let grp = nh / nkv;
        let kvk_l = &st.kv_k[l];
        let kvv_l = &st.kv_v[l];
        let positions_ref = positions;
        let q_heads_ref = &q_heads;
        let head_outs: Vec<Vec<f32>> = (0..nh)
            .into_par_iter()
            .map(|h| {
                let kh = h / grp;
                let q = &q_heads_ref[h * hd..(h + 1) * hd];
                let mut att = Vec::with_capacity(positions_ref.len());
                for &p in positions_ref {
                    let kb = &kvk_l[(p * nkv + kh) * hd..(p * nkv + kh) * hd + hd];
                    att.push(crate::simd::dot(q, kb) * scale);
                }
                softmax(&mut att);
                let mut oh = vec![0f32; hd];
                for (pi, &p) in positions_ref.iter().enumerate() {
                    let vb = &kvv_l[(p * nkv + kh) * hd..(p * nkv + kh) * hd + hd];
                    crate::simd::waxpy(&mut oh, att[pi], vb);
                }
                oh
            })
            .collect();
        for h in 0..nh {
            out[h * hd..(h + 1) * hd].copy_from_slice(&head_outs[h]);
        }

        // output gate; the projection itself is applied by the caller — the
        // device path chains it, the host path matvecs it
        for d in 0..nh * hd {
            out[d] *= sigmoid(gates[d]);
        }
        out
    }

    /// Sparse-regime host maintenance shared by the host-attention fallback
    /// (qsa_core) and the device indexed-attention path: norms/ropes the
    /// current key, appends the host-side caches, updates the indexer block
    /// pool, scores blocks and returns the selected positions for this token.
    /// The selection itself is cheap and already parallel — the heavy
    /// attention math is what the device path lifts off the host.
    fn qsa_maintain_select(
        &self,
        st: &mut Q4State,
        l: usize,
        mut k_cur: Vec<f32>,
        v_cur: &[f32],
        q_idx_flat: &[f32],
        k_idx_raw: &[f32],
        pos: usize,
    ) -> Vec<usize> {
        let cfg = &self.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let ai = self.attn_idx(l);

        for h in 0..nkv {
            let mut normed = vec![0f32; hd];
            rms_norm_into(&k_cur[h * hd..(h + 1) * hd], &self.attn_k_norm[ai], cfg.eps, &mut normed);
            k_cur[h * hd..(h + 1) * hd].copy_from_slice(&normed);
        }
        for h in 0..nkv {
            rope_neox_partial(&mut k_cur[h * hd..(h + 1) * hd], pos, cfg.rope_dim, cfg.rope_base);
        }

        // append to the host KV cache — kept current even when attention runs
        // on device so the fallback path and reconstruction stay consistent
        st.kv_k[l].extend_from_slice(&k_cur);
        st.kv_v[l].extend_from_slice(v_cur);
        st.kv_len[l] += 1;

        // ---- indexer ----
        let idx_dim = cfg.idx_dim;
        let ratio = cfg.compress_ratio;
        st.idx_raw[l].extend_from_slice(k_idx_raw);

        // complete a block when (pos+1) % ratio == 0: mean of raw keys,
        // rms-norm, rope at the FIRST member's position
        if ratio > 0 && (pos + 1) % ratio == 0 {
            let block = pos / ratio;
            let first = block * ratio;
            let mut mean = vec![0f32; idx_dim];
            for p in first..=pos {
                let row = &st.idx_raw[l][p * idx_dim..(p + 1) * idx_dim];
                for d in 0..idx_dim {
                    mean[d] += row[d];
                }
            }
            for d in 0..idx_dim {
                mean[d] /= ratio as f32;
            }
            let mut pooled = vec![0f32; idx_dim];
            rms_norm_into(&mean, &self.idx_k_norm[ai], cfg.eps, &mut pooled);
            rope_neox_partial(&mut pooled, first, cfg.rope_dim, cfg.rope_base);
            while st.idx_pooled[l].len() <= block {
                st.idx_pooled[l].push(None);
            }
            st.idx_pooled[l][block] = Some(pooled);
        }

        // normed, roped indexer query per head
        let mut q_idx = vec![0f32; cfg.idx_heads * idx_dim];
        for h in 0..cfg.idx_heads {
            let mut normed = vec![0f32; idx_dim];
            rms_norm_into(
                &q_idx_flat[h * idx_dim..(h + 1) * idx_dim],
                &self.idx_q_norm[ai],
                cfg.eps,
                &mut normed,
            );
            rope_neox_partial(&mut normed, pos, cfg.rope_dim, cfg.rope_base);
            q_idx[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&normed);
        }

        // score complete blocks: sum over heads relu(dot) / sqrt(idx_dim)
        let n_blocks = (pos + 1) / ratio.max(1);
        let max_blocks = cfg.idx_top_k / ratio.max(1);
        let iscale = 1.0 / (idx_dim as f32).sqrt();
        let idxp_l = &st.idx_pooled[l];
        let q_idx_ref = &q_idx;
        let mut scores: Vec<(usize, f32)> = (0..n_blocks)
            .into_par_iter()
            .filter_map(|b| {
                if let Some(Some(pk)) = idxp_l.get(b) {
                    let mut s = 0f32;
                    for h in 0..cfg.idx_heads {
                        let q = &q_idx_ref[h * idx_dim..(h + 1) * idx_dim];
                        s += crate::simd::dot(q, pk).max(0.0);
                    }
                    Some((b, s * iscale))
                } else {
                    None
                }
            })
            .collect();
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0))
        });
        let keep = scores.len().min(max_blocks);
        let mut blocks_sel: Vec<usize> = scores[..keep].iter().map(|&(b, _)| b).collect();
        blocks_sel.sort_unstable();

        // selected positions: cells of the kept blocks plus the incomplete
        // tail; at decode every one precedes or is the query
        let mut positions: Vec<usize> = Vec::new();
        for &b in &blocks_sel {
            for c in 0..ratio {
                let p = b * ratio + c;
                if p <= pos {
                    positions.push(p);
                }
            }
        }
        for p in n_blocks * ratio..=pos {
            positions.push(p);
        }
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// One-time reconstruction of host-side attention caches when a session
    /// crosses the dense-regime horizon: the device caches hold positions
    /// 0..cap-1 frozen. Download them and rebuild the pooled indexer blocks
    /// exactly as the incremental host path would have produced them.
    fn qsa_reconstruct_host(
        &self,
        st: &mut Q4State,
        l: usize,
        qd: &QsaDev,
        cu: &crate::cuda::Cuda,
        pos: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let cap = self.qsa_cap();
        let filled = pos.min(cap);
        let kvrow = cfg.n_head_kv * cfg.head_dim;
        let idx_dim = cfg.idx_dim;
        let ratio = cfg.compress_ratio.max(1);
        let ai = self.attn_idx(l);
        let mut kk = vec![0f32; cap * kvrow];
        let mut vv = vec![0f32; cap * kvrow];
        let mut ik = vec![0f32; cap * idx_dim];
        if !cu.download(&qd.kvk, &mut kk) || !cu.download(&qd.kvv, &mut vv) || !cu.download(&qd.idxk, &mut ik) {
            anyhow::bail!("qsa cache reconstruction download failed l{l}");
        }
        kk.truncate(filled * kvrow);
        vv.truncate(filled * kvrow);
        ik.truncate(filled * idx_dim);
        st.kv_k[l] = kk;
        st.kv_v[l] = vv;
        st.idx_raw[l] = ik;
        st.kv_len[l] = filled;
        // rebuild pooled indexer blocks for every complete block
        let n_complete = filled / ratio;
        st.idx_pooled[l] = vec![None; n_complete];
        for b in 0..n_complete {
            let first = b * ratio;
            let mut mean = vec![0f32; idx_dim];
            for p in first..first + ratio {
                let row = &st.idx_raw[l][p * idx_dim..(p + 1) * idx_dim];
                for d in 0..idx_dim {
                    mean[d] += row[d];
                }
            }
            for d in 0..idx_dim {
                mean[d] /= ratio as f32;
            }
            let mut pooled = vec![0f32; idx_dim];
            rms_norm_into(&mean, &self.idx_k_norm[ai], cfg.eps, &mut pooled);
            rope_neox_partial(&mut pooled, first, cfg.rope_dim, cfg.rope_base);
            st.idx_pooled[l][b] = Some(pooled);
        }
        eprintln!("[qwen4exp] qsa layer {l}: dense horizon crossed at pos {pos}, host attention reconstructed ({filled} positions)");
        Ok(())
    }

    // ---- PLE ----------------------------------------------------------------

    /// n-gram hash row indices for the token at the end of st.tokens.
    /// EOS in the window resets everything at or before it; a missing
    /// predecessor reads as EOS.
    fn ple_rows(&self, st: &Q4State) -> Vec<u32> {
        let cfg = &self.cfg;
        let ngram = cfg.ple_ngram;
        let cur = *st.tokens.last().unwrap();
        let mut ctx = vec![cur as u64];
        let mut cut = false;
        for s in 1..ngram {
            let back = st.tokens.len() as isize - 1 - s as isize;
            let t = if back >= 0 { st.tokens[back as usize] } else { cfg.ple_eos };
            let t = if cut { cfg.ple_eos } else { t };
            if t == cfg.ple_eos {
                cut = true;
            }
            ctx.push(t as u64);
        }
        let per_gram = cfg.ple_heads / (ngram - 1).max(1);
        let mut idx = vec![0u32; cfg.ple_heads];
        for n in 2..=ngram {
            let mut mixed = ctx[0] * cfg.ple_mult[0];
            for j in 1..n {
                mixed ^= ctx[j] * cfg.ple_mult[j];
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base + g;
                idx[h] = (mixed % cfg.ple_vocab[h] + cfg.ple_off[h]) as u32;
            }
        }
        idx
    }

    fn ple_step(&self, st: &mut Q4State, l: usize, res_flat: &mut [f32]) -> Result<()> {
        let cfg = &self.cfg;
        let hc_dim = cfg.n_embd * cfg.hc;
        let hd = cfg.ple_head_dim;
        let rows = self.ple_rows(st);
        // gather rows of the hash table: head h occupies emb[h*hd ..]
        let t = self.w.t("per_layer_token_embd.weight")?;
        let mut emb = vec![0f32; hd * cfg.ple_heads];
        let mut rowbuf = vec![0f32; hd];
        for (h, &r) in rows.iter().enumerate() {
            self.w.row_f32(t, r as usize, &mut rowbuf)?;
            emb[h * hd..(h + 1) * hd].copy_from_slice(&rowbuf);
        }

        let key = self.w.matvec(&format!("blk.{l}.ple_key.weight"), &emb)?;
        let value = self.w.matvec(&format!("blk.{l}.ple_value.weight"), &emb)?;

        let key_n = self.hc_grouped_norm(&key, &self.ple_norm_key);
        let query_n = self.hc_grouped_norm(res_flat, &self.ple_norm_query);

        // per-stream signed-sqrt gate
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let mut gate = vec![0f32; hc];
        let sq = 1.0 / (n_embd as f32).sqrt();
        for s in 0..hc {
            let mut dot = 0f32;
            for d in 0..n_embd {
                dot += key_n[s * n_embd + d] * query_n[s * n_embd + d];
            }
            let sc = dot * sq;
            gate[s] = sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
        }

        // gated values: value broadcast over streams scaled per-stream
        let mut gated = vec![0f32; hc_dim];
        for s in 0..hc {
            for d in 0..n_embd {
                gated[s * n_embd + d] = value[d] * gate[s];
            }
        }

        // the conv input is the grouped norm OF THE GATED VALUES (Strata's
        // documented correction of the reference docstring)
        let normalized = self.hc_grouped_norm(&gated, &self.ple_norm_conv);

        // depthwise causal conv, kernel kern, dilation ngram; tap k reads
        // x(t - (kern-1-k)*dil). History slots oldest..newest, newest last.
        let kern = cfg.ple_conv_kern;
        let dil = cfg.ple_ngram;
        let hist = (kern - 1) * dil;
        let conv = &mut st.ple_conv;
        let mut conv_out = vec![0f32; hc_dim];
        for c in 0..hc_dim {
            let mut acc = 0f32;
            for tap in 0..kern - 1 {
                let back = (kern - 1 - tap) * dil;
                let slot = hist as isize - back as isize;
                if slot >= 0 {
                    acc += self.ple_conv_w[tap + kern * c] * conv[c * hist + slot as usize];
                }
            }
            acc += self.ple_conv_w[kern - 1 + kern * c] * normalized[c];
            conv_out[c] = acc;
        }
        // shift history by one and append the normalized row
        for c in 0..hc_dim {
            for k in 0..hist.saturating_sub(1) {
                conv[c * hist + k] = conv[c * hist + k + 1];
            }
            if hist > 0 {
                conv[c * hist + hist - 1] = normalized[c];
            }
        }

        for i in 0..hc_dim {
            res_flat[i] += gated[i] + silu(conv_out[i]);
        }
        st.ple_host_steps += 1;
        Ok(())
    }

    /// Host gather of the token-id-dependent PLE embedding rows, dequantized
    /// to f32 — identical math to the gather inside ple_step. Depends only on
    /// the token window, never on activations, so it can be staged as soon as
    /// the token is known.
    fn ple_emb_host(&self, st: &Q4State) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hd = cfg.ple_head_dim;
        let rows = self.ple_rows(st);
        let t = self.w.t("per_layer_token_embd.weight")?;
        let mut emb = vec![0f32; hd * cfg.ple_heads];
        let mut rowbuf = vec![0f32; hd];
        for (h, &r) in rows.iter().enumerate() {
            self.w.row_f32(t, r as usize, &mut rowbuf)?;
            emb[h * hd..(h + 1) * hd].copy_from_slice(&rowbuf);
        }
        Ok(emb)
    }

    /// Byte offset of the PLE embedding staging inside the pinned window
    /// staging slab: pos word at 0, embedding row at 256, PLE rows after it.
    const PLE_STAGE_OFF: usize = 256 + 8192;
    const WG_STAGE_BYTES: usize = 131072;

    /// Write the PLE embedding rows for the current token window into pinned
    /// staging. Must run on the host thread before the chain's first kernel
    /// is launched; the pinned stores are ordered before the launch driver
    /// call that publishes them.
    fn ple_stage_emb_at(&self, st: &Q4State, slot: usize) -> Result<()> {
        let cu = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?;
        let stage = Self::wg_staging_ptr(cu);
        if stage == 0 {
            anyhow::bail!("no wg staging");
        }
        let emb = self.ple_emb_host(st)?;
        let byte_off = Self::PLE_STAGE_OFF + slot * emb.len() * 4;
        if byte_off + emb.len() * 4 > Self::WG_STAGE_BYTES {
            anyhow::bail!("ple staging slot {slot} overruns pinned slab");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                emb.as_ptr(),
                (stage + byte_off) as *mut f32,
                emb.len(),
            );
        }
        Ok(())
    }

    fn ple_stage_emb(&self, st: &Q4State) -> Result<()> {
        self.ple_stage_emb_at(st, 0)
    }

    /// Device PLE chain: embedding copy, both projections, norms, gate,
    /// conv and the residual axpy as dependent launches on the compute
    /// stream — no syncs, uploads or downloads. Capture-safe: every input is
    /// device or pinned memory; the conv history mutates on device as part of
    /// the chain semantics. res is read and updated in place.
    fn ple_dev_chain(&self) -> Option<()> {
        self.ple_dev_chain_at(Self::PLE_STAGE_OFF)
    }

    fn ple_dev_chain_at(&self, stage_byte_off: usize) -> Option<()> {
        let cfg = &self.cfg;
        let pd = self.pledev.as_ref()?;
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let stage = Self::wg_staging_ptr(cu);
        if stage == 0 {
            return None;
        }
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let hcd = n_embd * hc;
        let embd_in = cfg.ple_head_dim * cfg.ple_heads;
        let eps = cfg.eps;

        // 1. embedding rows: pinned staging into the device input buffer
        {
            let mut a_s = (stage + stage_byte_off) as *mut std::ffi::c_void;
            let mut a_e = pd.emb.ptr();
            let mut a_n = embd_in as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_s),
                crate::cuda::Cuda::arg_ptr(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_n),
            ];
            if !cu.launch("ple_copy_emb", ((embd_in + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 2+3. key/value projections: warp-per-row bf16 gemvs
        for (w, out, rows, cols) in [
            (pd.keyw.ptr(), pd.key.ptr(), pd.key_rows, pd.key_cols),
            (pd.valw.ptr(), pd.val.ptr(), pd.val_rows, pd.val_cols),
        ] {
            let mut a_w = w;
            let mut a_x = pd.emb.ptr();
            let mut a_y = out;
            let mut a_rows = rows as i32;
            let mut a_cols = cols as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_y),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
            ];
            let grid = ((rows as u32) * 32 + 127) / 128;
            if !cu.launch("gemv_bf16", grid, 128, 0, &mut args) {
                return None;
            }
        }
        // 4+5. grouped norms of the key and of the residual streams (query)
        for (inp, gam, out) in [
            (pd.key.ptr(), pd.gkey.ptr(), pd.keyn.ptr()),
            (ws.res.ptr(), pd.gqry.ptr(), pd.qryn.ptr()),
        ] {
            let mut a_r = inp;
            let mut a_g = gam;
            let mut a_xn = out;
            let mut a_e = n_embd as i32;
            let mut a_eps = eps;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_r),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if !cu.launch("hc_norm", hc as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 6. per-stream signed-sqrt gate
        {
            let mut a_k = pd.keyn.ptr();
            let mut a_q = pd.qryn.ptr();
            let mut a_g = pd.gate.ptr();
            let mut a_e = n_embd as i32;
            let mut a_sq = 1.0f32 / (n_embd as f32).sqrt();
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_k),
                crate::cuda::Cuda::arg_ptr(&mut a_q),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_sq),
            ];
            if !cu.launch("ple_gate", hc as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 7. gated values and their grouped norm (writes both)
        {
            let mut a_v = pd.val.ptr();
            let mut a_g = pd.gate.ptr();
            let mut a_gm = pd.gconv.ptr();
            let mut a_gt = pd.gated.ptr();
            let mut a_o = pd.normc.ptr();
            let mut a_e = n_embd as i32;
            let mut a_eps = eps;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_v),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_gm),
                crate::cuda::Cuda::arg_ptr(&mut a_gt),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
            ];
            if !cu.launch("ple_gated_norm", hc as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 8. depthwise causal conv + history shift + silu + residual axpy
        {
            let kern = cfg.ple_conv_kern.max(1);
            let dil = cfg.ple_ngram.max(1);
            let mut a_w = pd.convw.ptr();
            let mut a_st = pd.convst.ptr();
            let mut a_n = pd.normc.ptr();
            let mut a_g = pd.gated.ptr();
            let mut a_r = ws.res.ptr();
            let mut a_nch = hcd as i32;
            let mut a_hist = pd.hist as i32;
            let mut a_kern = kern as i32;
            let mut a_dil = dil as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_st),
                crate::cuda::Cuda::arg_ptr(&mut a_n),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_r),
                crate::cuda::Cuda::arg_i32(&mut a_nch),
                crate::cuda::Cuda::arg_i32(&mut a_hist),
                crate::cuda::Cuda::arg_i32(&mut a_kern),
                crate::cuda::Cuda::arg_i32(&mut a_dil),
            ];
            if !cu.launch("ple_conv_axpy", ((hcd + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        Some(())
    }

    /// Phase-keeping reseed of the device conv history, required before the
    /// device chain whenever the host implementation is ahead: windowed
    /// prefill runs the host ple_step for every prompt position while the
    /// device chain only joins at decode time, and the engine-global device
    /// buffers carry no valid state for a fresh session either. The per-
    /// session counters make the decision exact: reseed when the device
    /// state was never initialized or the host count is strictly ahead,
    /// then adopt the host count so a lockstep sequence (validation mode
    /// runs both per token) never reseeds again — keeping drift detectable.
    /// Must run on the host before the chain launch, outside any capture.
    fn ple_dev_prepare(&self, st: &mut Q4State) -> Option<()> {
        if !st.ple_dev_seeded || st.ple_host_steps > st.ple_dev_steps {
            self.ple_dev_seed(st)?;
            st.ple_dev_steps = st.ple_host_steps;
            st.ple_dev_seeded = true;
        }
        Some(())
    }

    /// Copy the host conv history into the device state. Correct whenever
    /// the host history is in phase — see ple_dev_prepare for the decision
    /// logic. Imperative by design: not part of any captured sequence.
    fn ple_dev_seed(&self, st: &Q4State) -> Option<()> {
        let pd = self.pledev.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let n = cfg.n_embd * cfg.hc * pd.hist;
        if st.ple_conv.len() < n {
            return None;
        }
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(st.ple_conv.as_ptr() as *const u8, n * 4) };
        if !cu.upload_bytes(&pd.convst, bytes) {
            return None;
        }
        Some(())
    }

    // ---- MoE ------------------------------------------------------------------

    fn moe_gpu_dtypes_ok(&self, l: usize) -> bool {
        let supported = |dt: u32| {
            quant::needs_q8_requant(dt)
                || matches!(
                    dt,
                    quant::GGML_TYPE_Q4_0
                        | quant::GGML_TYPE_Q8_0
                        | quant::GGML_TYPE_Q2_K
                        | quant::GGML_TYPE_Q3_K
                        | quant::GGML_TYPE_Q4_K
                        | quant::GGML_TYPE_Q5_K
                        | quant::GGML_TYPE_Q6_K
                )
        };
        for name in [
            format!("blk.{l}.ffn_gate_exps.weight"),
            format!("blk.{l}.ffn_up_exps.weight"),
            format!("blk.{l}.ffn_down_exps.weight"),
            format!("blk.{l}.ffn_gate_shexp.weight"),
            format!("blk.{l}.ffn_up_shexp.weight"),
            format!("blk.{l}.ffn_down_shexp.weight"),
        ] {
            match self.w.t(&name) {
                Ok(t) if supported(t.dtype) => {}
                _ => return false,
            }
        }
        true
    }

    /// Device-chained MoE: every expert runs gate gemv → up gemv → silu-mul →
    /// down gemv → weighted axpy as a serialized launch chain on one stream,
    /// with a single sync+download per layer. Weights are VRAM-resident via
    /// the LRU expert cache; the shared expert participates as a pseudo
    /// expert keyed (layer, usize::MAX). Returns None when residency could
    /// not be established and the caller should use the CPU path.
    fn moe_gpu(
        &self,
        x: &[f32],
        l: usize,
        order: &[usize],
        router: &[f32],
        renorm: f32,
    ) -> Result<Option<Vec<f32>>> {
        if std::env::var_os("TENSORHIVE_Q4_VERIFY").is_some() {
            let rm = self.moe_gpu_multi(x, l, order, router, renorm)?;
            let rc = self.moe_cpu_fused(x, l, order, router, renorm).ok();
            if let (Some(a), Some(b)) = (&rm, &rc) {
                let (mut mx, mut mi) = (0f32, 0usize);
                for (i, (p, q)) in a.iter().zip(b.iter()).enumerate() {
                    let d = (p - q).abs();
                    if d > mx { mx = d; mi = i; }
                }
                let gt = gate_t_dbg(l);
                eprintln!("[verify] layer {l} dtypes {gt} maxdiff {mx:.6} @ {mi} multi[mi]={} chain[mi]={}", a[mi], b[mi]);
            } else {
                eprintln!("[verify] layer {l}: multi={} chain={}", rm.is_some(), rc.is_some());
            }
            return Ok(rc.or(rm));
        }
        if let r @ Some(_) = self.moe_gpu_multi(x, l, order, router, renorm)? {
            return Ok(r);
        }
        self.moe_gpu_chain(x, l, order, router, renorm)
    }

    /// Multi-expert kernel path: one gemv launch per phase per layer instead
    /// of a per-expert launch chain. The weight-pointer table for the layer's
    /// selected experts is uploaded as one small memcpy; the shared expert
    /// (Q8_0) runs as a second launch span since its dtype differs from the
    /// routed experts. Returns None on any shape/dtype mismatch so the caller
    /// falls back to the chain path.
    fn moe_gpu_multi(
        &self,
        x: &[f32],
        l: usize,
        order: &[usize],
        router: &[f32],
        renorm: f32,
    ) -> Result<Option<Vec<f32>>> {
        match self.moe_gpu_multi_impl(None, Some(x), l, order, router, renorm, true, 0, None)? {
            Some(MoeOut::Host(v)) => Ok(Some(v)),
            _ => Ok(None),
        }
    }

    /// Device-resident-output variant for the chained decode path: the expert
    /// input is quantized straight from the hc chain's mixed buffer (no host
    /// round trip), and the weighted reduction stays in ws.ff on the device —
    /// the caller chains the residual combine kernel right behind it. The
    /// shared-expert gate logit arrives precomputed from the chain.
    /// File position of a piece `off` bytes into tensor `t`: (shard, absolute
    /// offset), or (-1, 0) when unknown — the upload worker then falls back
    /// to the mmap memcpy path.
    fn piece_fpos(&self, t: &TensorInfo, off: usize) -> (i32, u64) {
        let (shard, base) = self.w.g.tensor_file_pos(t);
        (shard as i32, base + off as u64)
    }

    /// Windowed union prewarm: resolve every distinct expert the window's
    /// positions routed to in ONE resolution pass. Per-position resolution
    /// serializes discovery behind each position's spin — the copy engine
    /// drains between positions and per-miss latencies sum instead of
    /// pipelining. Here all misses enqueue back to back (deep queue,
    /// demand-class inline admission), the lock drops, and a single spin
    /// waits for the batch. The per-position compute path then finds every
    /// expert resident: its ensures are cache hits and its spins no-ops.
    /// Numerically identical by construction — ensure is idempotent and the
    /// compute path is untouched.
    fn prewarm_union(&self, l: usize, experts: &[usize]) {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let (Ok(gate_t), Ok(up_t), Ok(down_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_exps.weight")),
        ) else {
            return;
        };
        let (Ok(grb_src), Ok(urb_src), Ok(drb_src)) = (
            quant::nbytes(gate_t.dtype, embd),
            quant::nbytes(up_t.dtype, embd),
            quant::nbytes(down_t.dtype, ff),
        ) else {
            return;
        };
        let (Ok(gfull), Ok(ufull), Ok(dfull)) = (
            self.w.g.tensor_bytes(gate_t),
            self.w.g.tensor_bytes(up_t),
            self.w.g.tensor_bytes(down_t),
        ) else {
            return;
        };
        let g_rows = gate_t.dims[1] as usize;
        let d_rows = down_t.dims[1] as usize;
        let spec = [
            (gate_t.dtype, embd),
            (up_t.dtype, embd),
            (down_t.dtype, ff),
        ];
        let Some(evarc) = &self.expv else {
            return;
        };
        let mut ev = evarc.lock().unwrap();
        let mut flags: Vec<(std::sync::Arc<std::sync::atomic::AtomicU8>, (usize, usize))> = Vec::new();
        for &e in experts {
            if (e + 1) * g_rows * grb_src > gfull.len() || (e + 1) * d_rows * drb_src > dfull.len() {
                continue;
            }
            let gb = &gfull[e * g_rows * grb_src..(e + 1) * g_rows * grb_src];
            let ub = &ufull[e * g_rows * urb_src..(e + 1) * g_rows * urb_src];
            let db = &dfull[e * d_rows * drb_src..(e + 1) * d_rows * drb_src];
            let fpos = [
                self.piece_fpos(gate_t, e * g_rows * grb_src),
                self.piece_fpos(up_t, e * g_rows * urb_src),
                self.piece_fpos(down_t, e * d_rows * drb_src),
            ];
            if let Some((_, _, _, flag)) = ev.ensure((l, e), gb, ub, db, spec, fpos, false) {
                if let Some(f) = flag {
                    flags.push((f, (l, e)));
                }
            }
        }
        // shared expert rides the same batch — it is part of every position's chain
        if let (Ok(sg_t), Ok(su_t), Ok(sd_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")),
        ) {
            if let (Ok(sgfull), Ok(sufull), Ok(sdfull)) = (
                self.w.g.tensor_bytes(sg_t),
                self.w.g.tensor_bytes(su_t),
                self.w.g.tensor_bytes(sd_t),
            ) {
                let sspec = [
                    (sg_t.dtype, embd),
                    (su_t.dtype, embd),
                    (sd_t.dtype, ff),
                ];
                let sfpos = [
                    self.piece_fpos(sg_t, 0),
                    self.piece_fpos(su_t, 0),
                    self.piece_fpos(sd_t, 0),
                ];
                if let Some((_, _, _, flag)) = ev.ensure((l, usize::MAX), sgfull, sufull, sdfull, sspec, sfpos, false) {
                    if let Some(f) = flag {
                        flags.push((f, (l, usize::MAX)));
                    }
                }
            }
        }
        drop(ev);
        // No spin here by design: the per-position compute path spins on its
        // own experts as before — but those uploads have now been in flight
        // since layer entry instead of starting at the position's own
        // resolution window. A batch-wide spin would be fully exposed (the
        // GPU stands idle — nothing has been launched yet), whereas the
        // per-position spins overlap the previous positions' expert chains.
        let _ = flags;
    }

    fn enqueue_expert(&self, ev: &mut ExpVram, l: usize, e: usize) {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let (Ok(gate_t), Ok(up_t), Ok(down_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_exps.weight")),
        ) else {
            return;
        };
        let (Ok(grb_src), Ok(urb_src), Ok(drb_src)) = (
            quant::nbytes(gate_t.dtype, embd),
            quant::nbytes(up_t.dtype, embd),
            quant::nbytes(down_t.dtype, ff),
        ) else {
            return;
        };
        let (Ok(gfull), Ok(ufull), Ok(dfull)) = (
            self.w.g.tensor_bytes(gate_t),
            self.w.g.tensor_bytes(up_t),
            self.w.g.tensor_bytes(down_t),
        ) else {
            return;
        };
        let g_rows = gate_t.dims[1] as usize;
        let d_rows = down_t.dims[1] as usize;
        if (e + 1) * g_rows * grb_src > gfull.len() || (e + 1) * d_rows * drb_src > dfull.len() {
            return;
        }
        let spec = [
            (gate_t.dtype, embd),
            (up_t.dtype, embd),
            (down_t.dtype, ff),
        ];
        let gb = &gfull[e * g_rows * grb_src..(e + 1) * g_rows * grb_src];
        let ub = &ufull[e * g_rows * urb_src..(e + 1) * g_rows * urb_src];
        let db = &dfull[e * d_rows * drb_src..(e + 1) * d_rows * drb_src];
        let fpos = [
            self.piece_fpos(gate_t, e * g_rows * grb_src),
            self.piece_fpos(up_t, e * g_rows * urb_src),
            self.piece_fpos(down_t, e * d_rows * drb_src),
        ];
        let _ = ev.ensure((l, e), gb, ub, db, spec, fpos, true);
    }

    /// Popularity prewarm tick: enqueue a few of the hottest not-yet-resident
    /// experts per token. First-touch misses are the dominant residual spin
    /// cost (the cache sits below budget, so nothing is eviction-driven);
    /// the routing tail is too broad for prev-token speculation to cover, but
    /// the popularity head is stable across prompts — prefetching it converts
    /// first-touch misses into hits before they happen. Trickle-paced through
    /// the same upload queue: demand misses are rare enough that FIFO order
    /// never meaningfully delays them.
    fn prewarm_tick(&self) {
        if std::env::var_os("TENSORHIVE_Q4_NOPREWARM").is_some() {
            return;
        }
        // history: trickle prewarm measured neutral because it could never
        // reach the tail within one generation; the upfront burst is what works.
        // drain cap: default unbounded (the loop stops at the end of the
        // popularity order, whose length is budget-derived by construction);
        // env override for A/B archaeology
        // 2026-12-22 wedge fix: the upfront burst enqueues ~17GB of expert
        // uploads into the same FIFO copy stream that demand resolution uses.
        // Drain is disk-bound (minutes cold), so every demand copy of the
        // first generations waits behind the entire burst: prefill of a
        // 12-token prompt produced zero output for 4+ minutes while the copy
        // engine saturated the GPU. Trickling a few per token bounds the
        // demand-miss FIFO delay to ~10MB of copies while still warming the
        // full order over the first ~2000 decode tokens.
        let per_token: usize = std::env::var("TENSORHIVE_Q4_PREWARM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        // default ON as an upfront burst: the first tick drains the entire
        // popularity order, so first-touch misses inside the head never
        // serialize into spin at all. Measured interleaved A/B: decode 57.5
        // vs 31.5 tok/s, spin-late 2.8 vs 8.6ms, spin-early 1.9 vs 28.9ms.
        // Coverage of the persisted head: top-96 94.9% / top-128 98.5% of
        // decode routing mass, and it self-improves across processes.
        if per_token == 0 {
            return;
        }
        let cfg = &self.cfg;
        // build the order lazily once popularity data exists
        {
            let mut pw = match self.prewarm.lock() {
                Ok(p) => p,
                Err(_) => return,
            };
            if !pw.built || pw.order.is_empty() {
                // empty orders rebuild every tick: the first process generation
                // accumulates counts online, and a usable order materializes
                // mid-run instead of only in the next process
                let total: u64 = POP_COUNT[..512]
                    .iter()
                    .map(|c| c.load(std::sync::atomic::Ordering::Relaxed) as u64)
                    .sum();
                if pw.built && total < 256 {
                    // no real routing seen yet anywhere — nothing to build from
                    return;
                }
                pw.built = true;
                // budget-derived default: an empty VRAM slot is strictly
                // wasted — a prewarmed expert there costs nothing and saves
                // a demand-miss spin if ever routed. Fill target ~80% of the
                // cache budget so demand admissions of the tail keep room
                // without evicting the hot head. Measured: top-128 (~half
                // the budget) left decode at 47-57 tok/s while top-200-fill
                // sustained 61-69 (ids byte-identical).
                let dyn_cap: usize = (|| {
                    let budget = self
                        .expv
                        .as_ref()
                        .and_then(|ev| ev.lock().ok().map(|e| e.budget))
                        .unwrap_or(0);
                    if budget == 0 {
                        return 128;
                    }
                    let mut total = 0usize;
                    let mut nl = 0usize;
                    for l in 0..cfg.n_layer {
                        let mut b = 0usize;
                        for kind in [
                            "ffn_gate_exps.weight",
                            "ffn_up_exps.weight",
                            "ffn_down_exps.weight",
                        ] {
                            let name = format!("blk.{l}.{kind}");
                            if let Some(t) = self.w.g.tensor(&name) {
                                if let Ok(nb) = self.w.g.tensor_nbytes(t) {
                                    b += nb as usize;
                                }
                            }
                        }
                        if b > 0 {
                            total += b / cfg.n_expert.max(1);
                            nl += 1;
                        }
                    }
                    if nl == 0 {
                        return 128;
                    }
                    let per_expert = total / nl;
                    if per_expert == 0 {
                        return 128;
                    }
                    let fit = (budget as f64 * 0.80) as usize / per_expert;
                    (fit / cfg.n_layer.max(1)).clamp(32, 256)
                })();
                let cap: usize = std::env::var("TENSORHIVE_Q4_PREWARM_TOP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(dyn_cap);
                let mut per_layer: Vec<Vec<usize>> = Vec::with_capacity(cfg.n_layer);
                for l in 0..cfg.n_layer {
                    let mut v: Vec<(u32, usize)> = (0..cfg.n_expert)
                        .filter_map(|e| {
                            let idx = l * 512 + e.min(511);
                            if idx < POP_COUNT.len() {
                                let c = POP_COUNT[idx].load(std::sync::atomic::Ordering::Relaxed);
                                if c > 0 { Some((c, e)) } else { None }
                            } else {
                                None
                            }
                        })
                        .collect();
                    v.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    per_layer.push(v.into_iter().take(cap).map(|(_, e)| e).collect());
                }
                // interleave rank-by-rank so every layer's hottest land first
                let mut order = Vec::new();
                for r in 0.. {
                    let mut any = false;
                    for (l, list) in per_layer.iter().enumerate() {
                        if let Some(&e) = list.get(r) {
                            order.push((l, e));
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                    if r > cfg.n_expert {
                        break;
                    }
                }
                pw.order = order;
                if !pw.order.is_empty() {
                    eprintln!("[qwen4exp] prewarm order: {} experts", pw.order.len());
                }
            }
        }
        let mut ev = match &self.expv {
            Some(e) => e.lock().unwrap(),
            None => return,
        };
        // stop prewarming under cache pressure: evicting hot experts to make
        // room for lukewarm ones is a losing trade
        if ev.occupancy() > 0.85 {
            return;
        }
        let mut issued = 0usize;
        let mut pw = match self.prewarm.lock() {
            Ok(p) => p,
            Err(_) => return,
        };
        // depth-capped pacing: submit speculative uploads whenever the
        // outstanding speculative byte depth is below the cap. The copy
        // engine is serial hardware, so an unbounded backlog makes every
        // demand copy wait behind it (the burst wedge); a bounded depth
        // caps the worst-case demand delay at roughly cap/engine-speed
        // (~1ms at 48MB/50GBs) while draining the popularity order at full
        // engine speed whenever demand leaves idle capacity — orders of
        // magnitude faster warmup than the per-token trickle, without the
        // wedge. Explicit TENSORHIVE_Q4_PREWARM restores the legacy count
        // pacing for A/B archaeology.
        let legacy_count = std::env::var("TENSORHIVE_Q4_PREWARM").is_ok();
        let cap_bytes: u64 = std::env::var("TENSORHIVE_Q4_SPEC_CAP_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(48)
            .saturating_mul(1 << 20);
        loop {
            if pw.pos >= pw.order.len() {
                break;
            }
            if legacy_count {
                if issued >= per_token {
                    break;
                }
            } else if SPEC_INFLIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed) >= cap_bytes {
                break;
            }
            // The pressure guard must apply inside the burst as well as before
            // it: the first tick drains the whole popularity order, and a
            // single outer check otherwise lets speculative admissions consume
            // the demand headroom they were supposed to preserve.
            if ev.occupancy() > 0.85 {
                break;
            }
            let (l, e) = pw.order[pw.pos];
            pw.pos += 1;
            self.enqueue_expert(&mut ev, l, e);
            issued += 1;
        }
    }

    fn speculate_layer(&self, l: usize) {
        if l >= self.cfg.n_layer {
            return;
        }
        let prev: Vec<usize> = match self.prev_experts.lock() {
            Ok(p) => match p.get(l) {
                Some(v) if !v.is_empty() => v.clone(),
                _ => return,
            },
            Err(_) => return,
        };
        let mut ev = match &self.expv {
            Some(e) => e.lock().unwrap(),
            None => return,
        };
        let cap_bytes: u64 = std::env::var("TENSORHIVE_Q4_SPEC_CAP_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(48)
            .saturating_mul(1 << 20);
        for &e in &prev {
            // temporal speculation is opportunistic: never let it inflate the
            // speculative backlog past the same cap the prewarm observes
            if SPEC_INFLIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed) >= cap_bytes {
                break;
            }
            self.enqueue_expert(&mut ev, l, e);
        }
    }


    fn pin_tab_slot(cu: &crate::cuda::Cuda, l: usize, pos_slot: usize) -> Option<*mut u8> {
        let mut pt = PIN_TAB.load(std::sync::atomic::Ordering::Relaxed);
        if pt == 0 {
            let p = cu.pinned_alloc(64 * 8 * PIN_TAB_STRIDE);
            if p.is_null() {
                return None;
            }
            unsafe { std::ptr::write_bytes(p as *mut u8, 0, 64 * 8 * PIN_TAB_STRIDE) };
            match PIN_TAB.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                Ok(_) => pt = p as usize,
                Err(cur) => { cu.pinned_free(p); pt = cur; }
            }
        }
        Some((pt + ((l % 64) * 8 + pos_slot.min(7)) * PIN_TAB_STRIDE) as *mut u8)
    }

    /// Submit the expert chain before routing resolution. The chain's first
    /// node is a sequence-gated table copy, so the GPU can sit in that gate
    /// the moment the dense/router tail retires while the host is still
    /// polling, selecting and resolving experts. When resolution finishes it
    /// publishes the table and releases the sequence; no cuGraphLaunch or
    /// WDDM submission remains inside the post-router critical path.
    ///
    /// Conservative cache-pressure guard: a prelaunched gate precedes any
    /// later eviction event in stream order, so an eviction-driven allocation
    /// wait could circularly depend on the gate. Keep this experiment off
    /// unless there is deterministic headroom for a whole layer's worst-case
    /// expert set; the long-term fix is a pre-gate eviction fence.
    fn expert_prelaunch_devin(&self, l: usize, pos_slot: usize) -> Option<u32> {
        static NOPREEXP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NOPREEXP.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOPREEXP").is_some()) {
            return None;
        }
        if std::env::var_os("TENSORHIVE_Q4_FFDUMP").is_some() || self.devres_ready(l) {
            return None;
        }
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let nexp = 9usize;
        let cu = self.w.cuda.as_ref()?;
        self.expws.as_ref()?;
        {
            let ev = self.expv.as_ref()?.lock().ok()?;
            // 256MB is a conservative multiple of one layer's complete
            // routed+shared expert footprint on this model (~20MB). If even
            // every selected expert missed, admission still cannot evict.
            if ev.used.saturating_add(256usize << 20) > ev.budget {
                return None;
            }
        }
        let mats = self.expert_mats(l)?;
        let slot = Self::pin_tab_slot(cu, l, pos_slot)?;
        let seq = PIN_TAB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed).max(1);
        unsafe {
            // Disarm the previous use before publishing the new target: both
            // words otherwise still contain the old sequence, so a control-read
            // race could let the gate pass before this token's table exists.
            std::ptr::write_volatile(slot.add(PIN_TAB_RELEASE_OFF) as *mut u32, 0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile(slot.add(PIN_TAB_CONTROL_OFF) as *mut u32, seq);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let tab_src = slot as *const std::ffi::c_void;
        let ekey = (l % 64) * 8 + pos_slot.min(7);
        let ran = self.run_maybe_graphed(&self.expert_gate_graphs, ekey, cu, |eng| {
            eng.expert_chain_kernels(
                tab_src,
                std::ptr::null_mut(),
                mats.0, mats.1, mats.2, mats.3, mats.4, mats.5,
                nexp, ff, embd, true, true,
            )
        });
        if ran {
            Some(seq)
        } else {
            // A partial prelaunch may already have queued the gate. Unblock it
            // before reporting failure so teardown cannot hang behind it.
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            unsafe { std::ptr::write_volatile(slot.add(PIN_TAB_RELEASE_OFF) as *mut u32, seq) };
            None
        }
    }


    /// pos_slot: window position salt for the pinned table slot — the
    /// tab_copy node inside the expert graph reads the pinned host slot at
    /// EXECUTION time, not at launch, so positions pipelining through one
    /// layer must not share a slot: the host would overwrite position p's
    /// table before the GPU copied it (confirmed nondeterminism race).
    /// Decode passes 0 — its per-layer host sync already serializes reuse.
    fn moe_gpu_multi_devin(
        &self,
        mixed: &crate::cuda::DevBuf,
        shared_logit: f32,
        l: usize,
        order: &[usize],
        router: &[f32],
        renorm: f32,
        pos_slot: usize,
        prelaunch_seq: Option<u32>,
    ) -> Result<Option<()>> {
        match self.moe_gpu_multi_impl(Some((mixed, shared_logit)), None, l, order, router, renorm, false, pos_slot, prelaunch_seq)? {
            Some(MoeOut::Dev) => Ok(Some(())),
            _ => Ok(None),
        }
    }

    fn moe_gpu_multi_impl(
        &self,
        devin: Option<(&crate::cuda::DevBuf, f32)>,
        x: Option<&[f32]>,
        l: usize,
        order: &[usize],
        router: &[f32],
        renorm: f32,
        want_host: bool,
        pos_slot: usize,
        prelaunch_seq: Option<u32>,
    ) -> Result<Option<MoeOut>> {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let nexp = order.len() + 1; // routed + shared pseudo-expert
        let cu = match &self.w.cuda {
            Some(c) => c.clone(),
            None => return Ok(None),
        };
        let ws = match &self.expws {
            Some(w) => w,
            None => return Ok(None),
        };
        let mut preguard = prelaunch_seq.and_then(|seq| {
            Self::pin_tab_slot(&cu, l, pos_slot).map(|slot| PrelaunchAbort { slot, seq, armed: true })
        });
        if order.len() != 8 || ff % 256 != 0 || embd % 256 != 0 {
            return Ok(None);
        }

        struct Mat {
            dtype: u32,
            rb: usize,
            nb: usize,
        }
        let load_mat = |t: &TensorInfo| -> Result<Mat> {
            let cols = t.dims[0] as usize;
            let mut dtype = t.dtype;
            let mut rb = quant::nbytes(t.dtype, cols)?;
            if quant::needs_q8_requant(dtype) {
                dtype = quant::GGML_TYPE_Q8_0;
                rb = cols / 32 * 34;
            }
            let bb = match dtype {
                quant::GGML_TYPE_Q8_0 => 34,
                quant::GGML_TYPE_Q2_K => 84,
                quant::GGML_TYPE_Q3_K => 110,
                quant::GGML_TYPE_Q4_K => 144,
                quant::GGML_TYPE_Q5_K => 176,
                quant::GGML_TYPE_Q6_K => 210,
                _ => anyhow::bail!("no multi kernel for dtype {}", t.dtype),
            };
            Ok(Mat { dtype, rb, nb: rb / bb })
        };
        // multi kernels need uniform dtype across the span of one launch
        let dtype_ok = |dt: u32, rb: usize, cols: usize| {
            match dt {
                quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q5_K => rb % 16 == 0 && cols % 256 == 0,
                quant::GGML_TYPE_Q6_K => cols % 256 == 0,
                quant::GGML_TYPE_Q8_0 => cols % 32 == 0,
                _ => false,
            }
        };

        // dtypes lacking a device kernel are requantized to Q8_0 inside the
        // upload workers; the launch geometry then follows the converted rows
        let eff = |dt: u32, cols: usize| -> (u32, usize) {
            if quant::needs_q8_requant(dt) {
                (quant::GGML_TYPE_Q8_0, cols / 32 * 34)
            } else {
                (dt, 0)
            }
        };
        let gate_t = self.w.t(&format!("blk.{l}.ffn_gate_exps.weight"))?;
        let up_t = self.w.t(&format!("blk.{l}.ffn_up_exps.weight"))?;
        let down_t = self.w.t(&format!("blk.{l}.ffn_down_exps.weight"))?;
        let mut gm = load_mat(gate_t)?;
        let mut um = load_mat(up_t)?;
        let mut dm = load_mat(down_t)?;
        gm.dtype = { let (d, r) = eff(gm.dtype, embd); if r != 0 { gm.rb = r; gm.nb = r / 34; } d };
        um.dtype = { let (d, r) = eff(um.dtype, embd); if r != 0 { um.rb = r; um.nb = r / 34; } d };
        dm.dtype = { let (d, r) = eff(dm.dtype, ff); if r != 0 { dm.rb = r; dm.nb = r / 34; } d };
        if !dtype_ok(gm.dtype, gm.rb, embd) || !dtype_ok(um.dtype, um.rb, embd) || !dtype_ok(dm.dtype, dm.rb, ff) {
            multi_dbg("dtype_ok exps");
            if std::env::var_os("TENSORHIVE_Q4_MULTIDBG").is_some() {
                eprintln!("[multi-none-detail] l{l} gm dt{} rb{} um dt{} rb{} dm dt{} rb{} embd{embd} ff{ff}", gm.dtype, gm.rb, um.dtype, um.rb, dm.dtype, dm.rb);
            }
            return Ok(None);
        }
        let gfull = self.w.g.tensor_bytes(gate_t)?;
        let ufull = self.w.g.tensor_bytes(up_t)?;
        let dfull = self.w.g.tensor_bytes(down_t)?;

        let sg_t = self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight"))?;
        let su_t = self.w.t(&format!("blk.{l}.ffn_up_shexp.weight"))?;
        let sd_t = self.w.t(&format!("blk.{l}.ffn_down_shexp.weight"))?;
        let sgm = load_mat(sg_t)?;
        let sum = load_mat(su_t)?;
        let sdm = load_mat(sd_t)?;
        if !dtype_ok(sgm.dtype, sgm.rb, embd) || !dtype_ok(sum.dtype, sum.rb, embd) || !dtype_ok(sdm.dtype, sdm.rb, ff) {
            multi_dbg("dtype_ok shexp");
            return Ok(None);
        }
        let sgfull = self.w.g.tensor_bytes(sg_t)?;
        let sufull = self.w.g.tensor_bytes(su_t)?;
        let sdfull = self.w.g.tensor_bytes(sd_t)?;

        let gate_logit: f32 = match (&devin, &x) {
            (Some((_, pre)), _) => *pre,
            (None, Some(xh)) => self.shexp_gate[l].iter().zip(xh.iter()).map(|(a, b)| a * b).sum(),
            _ => return Ok(None),
        };
        let shared_w = sigmoid(gate_logit);

        let t_resolv = std::time::Instant::now();
        let mut ev = self.expv.as_ref().unwrap().lock().unwrap();

        // resolve every expert in the cache first: the table can only be
        // built once all upload flags have flipped
        let g_rows = gate_t.dims[1] as usize;
        let d_rows = down_t.dims[1] as usize;
        let mut ptrs: Vec<(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void)> =
            Vec::with_capacity(nexp);
        let mut wgts: Vec<f32> = Vec::with_capacity(nexp);
        let grb_src = quant::nbytes(gate_t.dtype, embd)?;
        let urb_src = quant::nbytes(up_t.dtype, embd)?;
        let drb_src = quant::nbytes(down_t.dtype, ff)?;
        // Pass 1 enqueues every missing upload back to back so the workers
        // overlap them; pass 2 then spins once. Serial discovery cost the
        // sum of per-miss latencies instead of the slowest single upload.
        let mut pending_flags: Vec<std::sync::Arc<std::sync::atomic::AtomicU8>> = Vec::new();
        let mut pending_keys: Vec<(usize, usize)> = Vec::new();
        let mut t_ens = std::time::Duration::ZERO;
        for &e in order.iter() {
            let gb = &gfull[e * g_rows * grb_src..(e + 1) * g_rows * grb_src];
            let ub = &ufull[e * g_rows * urb_src..(e + 1) * g_rows * urb_src];
            let db = &dfull[e * d_rows * drb_src..(e + 1) * d_rows * drb_src];
            let spec = [
                (gate_t.dtype, embd),
                (up_t.dtype, embd),
                (down_t.dtype, ff),
            ];
            let fpos = [
                self.piece_fpos(gate_t, e * g_rows * grb_src),
                self.piece_fpos(up_t, e * g_rows * urb_src),
                self.piece_fpos(down_t, e * d_rows * drb_src),
            ];
            let te = std::time::Instant::now();
            let r = ev.ensure((l, e), gb, ub, db, spec, fpos, false);
            t_ens += te.elapsed();
            match r {
                Some((g, u, d, flag)) => {
                    if let Some(f) = flag {
                        pending_flags.push(f);
                        pending_keys.push((l, e));
                    }
                    ptrs.push((g, u, d));
                    wgts.push(router[e] / renorm);
                }
                None => {
                    let hz = host_zcopy_expert_ptrs(spec, fpos, [gb, ub, db]);
                    match hz {
                        Some((g, u, d)) => {
                            ptrs.push((g as *mut std::ffi::c_void, u as *mut std::ffi::c_void, d as *mut std::ffi::c_void));
                            wgts.push(router[e] / renorm);
                        }
                        None => return Ok(None),
                    }
                }
            }
        }

        let sspec = [
            (sg_t.dtype, embd),
            (su_t.dtype, embd),
            (sd_t.dtype, ff),
        ];
        {
            let te = std::time::Instant::now();
            let sfpos = [
                self.piece_fpos(sg_t, 0),
                self.piece_fpos(su_t, 0),
                self.piece_fpos(sd_t, 0),
            ];
            let r = ev.ensure((l, usize::MAX), sgfull, sufull, sdfull, sspec, sfpos, false);
            t_ens += te.elapsed();
            match r {
                Some((g, u, d, flag)) => {
                    if let Some(f) = flag {
                        pending_flags.push(f);
                        pending_keys.push((l, usize::MAX));
                    }
                    ptrs.push((g, u, d));
                    wgts.push(shared_w);
                }
                None => return Ok(None),
            }
        }
        let pinwaits: Vec<Option<(usize, u32)>> = pending_keys
            .iter()
            .map(|k| ev.pending_pin.get(k).copied())
            .collect();
        let flagbuf = ev.flagbuf;
        // per-key wait plan: (device-wait addr+seq) for inline-admitted keys only.
        // inline copies+completion are submitted by THIS resolution thread before
        // the wait is enqueued — the ordering memops need on WDDM (memopstest1).
        // worker-path keys are submitted asynchronously; a device wait enqueued
        // now can reach hardware BEFORE the copies are even submitted, which
        // deadlocks the WDDM scheduler (memopstest2, WORKLOG 2026-12-23ae) —
        // those keys keep the host spin.
        let waitplan: Vec<Option<(u64, u32)>> = pending_keys
            .iter()
            .zip(pinwaits.iter())
            .map(|(k, pin)| {
                if pin.is_none() {
                    return None;
                }
                let eslot = if k.1 == usize::MAX { 256 } else { k.1.min(255) };
                ev.pending_seq.get(k).map(|s| {
                    (flagbuf + ((k.0.min(63) * 257 + eslot) * 4) as u64, *s)
                })
            })
            .collect();
        drop(ev);
        MOE_ENSURE_NS.fetch_add(t_ens.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_spin = std::time::Instant::now();
        // OPT-IN: measured correct-output regression — the device-side wait
        // eliminates the host spin (0.1ms vs 1-7ms) but corrupts routing
        // output somewhere downstream; root cause open (see WORKLOG). The
        // host-spin path stays the default until fixed.
        let use_wv = flagbuf != 0
            && cu.memops_supported()
            && std::env::var_os("TENSORHIVE_Q4_WV").is_some();
        let mut spun_host = false;
        for (fi, f) in pending_flags.iter().enumerate() {
            let devwait = use_wv
                && fi < waitplan.len()
                && waitplan[fi].is_some();
            if devwait {
                // inline-admitted: the compute stream itself idles until the
                // completion sequence lands — the host races ahead to the
                // table build and the next layer instead of burning here
                let (addr, seq) = waitplan[fi].unwrap();
                if !cu.stream_wait_value32_geq(addr, seq) {
                    static WVFAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = WVFAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 4 {
                        eprintln!("[wvdiag] stream_wait_value32_geq FAILED addr{addr:#x} seq{seq}");
                    }
                }
                continue;
            }
            spun_host = true;
            loop {
                match classify_upload(f.load(std::sync::atomic::Ordering::Acquire)) {
                    UploadState::Pending => {
                        // inline-admission completions land in pinned
                        // host memory — harvest them into the Arc flags
                        // rather than waiting on a worker roundtrip
                        if let Some(Some((addr, seq))) = pinwaits.get(fi) {
                            let v = unsafe { std::ptr::read_volatile(*addr as *const u32) };
                            if v >= *seq {
                                f.store(1, std::sync::atomic::Ordering::Release);
                            }
                        }
                        std::hint::spin_loop()
                    }
                    UploadState::Ready => break,
                    UploadState::Failed => return Ok(None),
                }
            }
        }
        let _ = spun_host;
        MOE_SPIN_NS.fetch_add(t_spin.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MOE_RESOLV_NS.fetch_add(t_resolv.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        // MoRE consumption: the prediction gemv for layer l+1 was launched
        // before this layer's chain, so the passed logits poll implies it has
        // completed. Read the predicted router logits, pick the top-k and
        // pre-stage the cold ones over the speculative channel — when layer
        // l+1 resolves, its misses are already resident or in flight.
        // freshness by construction: the stored target layer equals l+1 only
        // when this iteration's lookahead gemv launched — the previous layer
        // iteration overwrote it with its own target
        let more_here = {
            let v = MORE_LAUNCHED.load(std::sync::atomic::Ordering::Relaxed);
            (v & 0xff) as usize == l + 1 && v != 0
        };
        if more_here {
            let pm = PIN_MORE.load(std::sync::atomic::Ordering::Relaxed);
            if pm != 0 {
                let src = unsafe { ((pm + (l % 4) * 260 * 4) as *const u8) as *const f32 };
                let mut plog = vec![0f32; cfg.n_expert];
                unsafe {
                    std::ptr::copy_nonoverlapping(src, plog.as_mut_ptr(), cfg.n_expert);
                }
                softmax(&mut plog);
                let kk = cfg.n_expert_used.min(cfg.n_expert);
                let mut porder: Vec<usize> = (0..plog.len()).collect();
                porder.sort_by(|&a, &b| plog[b].partial_cmp(&plog[a]).unwrap_or(std::cmp::Ordering::Equal));
                porder.truncate(kk);
                // accuracy bookkeeping: scored when layer l+1 resolves for real
                {
                    let mp = MORE_PRED.get_or_init(|| std::sync::Mutex::new(Vec::new()));
                    if let Ok(mut g) = mp.lock() {
                        if g.len() < 64 {
                            g.resize(64, Vec::new());
                        }
                        g[l + 1] = porder.clone();
                    }
                }
                if let Some(ev) = &self.expv {
                    if let Ok(mut evg) = ev.lock() {
                        if evg.occupancy() < 0.85 {
                            // throttle: every speculative read steals disk
                            // bandwidth from demand misses — only the top
                            // few confidence-ranked candidates are worth it
                            let morek: usize = std::env::var("TENSORHIVE_Q4_MOREK")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .unwrap_or(3);
                            for &e in porder.iter().take(morek) {
                                self.enqueue_expert(&mut evg, l + 1, e);
                            }
                        }
                    }
                }
            }
        }

        if std::env::var_os("TENSORHIVE_Q4_VRAMDBG").is_some() && gate_t.dtype == quant::GGML_TYPE_IQ4_XS && l == 5 {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let mut buf = [0u8; 96];
                if cu.download_ptr(ptrs[0].0, &mut buf) {
                    eprintln!("[vramdbg] first 96 bytes of cached converted gate: {:02x?}", &buf[..48]);
                    // expected: requant of the source expert
                    let e0 = &gfull[..g_rows * grb_src];
                    if let Ok(exp) = quant::requant_to_q8_0(gate_t.dtype, e0, embd) {
                        eprintln!("[vramdbg] expected first 48: {:02x?}", &exp[..48]);
                        let matchn = exp[..96].iter().zip(buf.iter()).filter(|(a, b)| a == b).count();
                        eprintln!("[vramdbg] byte matches: {matchn}/96");
                        let rawmatch = e0[..96].iter().zip(buf.iter()).filter(|(a, b)| a == b).count();
                        eprintln!("[vramdbg] raw-iq4 byte matches: {rawmatch}/96; raw first 48: {:02x?}", &e0[..48]);
                    }
                }
            }
        }

        // build + upload the device table:
        //   [0..144)   18 phase-A ptrs, interleaved gate/up per expert
        //   [144..216)  9 phase-B down ptrs
        //   [216..252)  9 f32 expert weights
        let t_chain = std::time::Instant::now();
        // fused layout: phase A pairs interleaved [0..144), downs [144..216),
        // weights f32 [216..252)
        // phase-A layout keyed on dtype equality (must match the chain's
        // interpretation): same dtype — interleaved pairs [g0,u0,g1,u1,...]
        // for the single fused launch; mixed — contiguous spans, gates
        // [0..72) ups [72..144), one launch per dtype. Either way the gemv
        // output positions land byte-identical in the interleaved gu slab.
        let mut tb = [0u8; 256];
        // routed entries occupy positions 0..nexp-2 in ptrs, the shared
        // expert is the last one. Phase-A layout: same-dtype layers write
        // routed pairs interleaved at [0..128); mixed layers write routed
        // gates contiguous [0..64) and ups at [64..128). The shared pair is
        // always interleaved at [128..144) — both halves are q8_0.
        let same_dt = gm.dtype == um.dtype;
        let routed = nexp - 1;
        for e in 0..nexp {
            let (g, u, d) = ptrs[e];
            if e < routed {
                if same_dt {
                    tb[e * 16..e * 16 + 8].copy_from_slice(&(g as u64).to_le_bytes());
                    tb[e * 16 + 8..e * 16 + 16].copy_from_slice(&(u as u64).to_le_bytes());
                } else {
                    tb[e * 8..e * 8 + 8].copy_from_slice(&(g as u64).to_le_bytes());
                    tb[64 + e * 8..64 + e * 8 + 8].copy_from_slice(&(u as u64).to_le_bytes());
                }
            } else {
                tb[128..136].copy_from_slice(&(g as u64).to_le_bytes());
                tb[136..144].copy_from_slice(&(u as u64).to_le_bytes());
            }
            tb[144 + e * 8..144 + e * 8 + 8].copy_from_slice(&(d as u64).to_le_bytes());
            tb[216 + e * 4..216 + e * 4 + 4].copy_from_slice(&wgts[e].to_le_bytes());
        }
        // async table upload from a per-layer pinned slot: the synchronous
        // memcpy cost a full WDDM round-trip stall (~15-30us) inside the
        // resolution window where the GPU stands idle. The slot is rewritten
        // only next token for the same layer; the host syncs every layer, so
        // the GPU can never lag a full token behind -- the copy always
        // retires before the slot is rewritten.
        let Some(slot) = Self::pin_tab_slot(&cu, l, pos_slot) else {
            return Ok(None);
        };
        unsafe {
            std::ptr::copy_nonoverlapping(tb.as_ptr(), slot, 252);
        }
        if let Some(seq) = prelaunch_seq {
            // Publish only after every table byte is in the pinned slot. The
            // gated tab_copy observes this release value and then reads the
            // table at device execution time.
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            unsafe { std::ptr::write_volatile(slot.add(PIN_TAB_RELEASE_OFF) as *mut u32, seq) };
            if let Some(g) = preguard.as_mut() {
                g.armed = false;
            }
        }
        let tab_src = slot as *const std::ffi::c_void;
        if let Some(xh) = x {
            if !cu.upload(&ws.norm, xh) {
                return Ok(None);
            }
        }

        let routed = nexp - 1;
        let mats = (
            (gm.dtype, gm.rb, gm.nb), (um.dtype, um.rb, um.nb), (dm.dtype, dm.rb, dm.nb),
            (sgm.dtype, sgm.rb, sgm.nb), (sum.dtype, sum.rb, sum.nb), (sdm.dtype, sdm.rb, sdm.nb),
        );
        let x_mixed = devin.is_some();
        // graphs are keyed by (layer, pos_slot): the captured tab_copy reads
        // the pinned slot baked in at capture time, which is only correct if
        // every replay follows a table write for the SAME position slot.
        // Decode always uses slot 0 (key l*8); windowed position p uses key
        // l*8+p — each gets its own graph bound to its own slot.
        let ekey = (l % 64) * 8 + pos_slot.min(7);
        let prelaunched = prelaunch_seq.is_some() && x_mixed;
        let chain_ok = if prelaunched {
            true
        } else if x_mixed {
            // the devin input lives in the static workspace, so the recorded
            // topology is token-independent: capture once per layer, replay
            // with whatever table content this token's resolution produced
            self.run_maybe_graphed(&self.expert_graphs, ekey, &cu, |eng| {
                eng.expert_chain_kernels(
                    tab_src,
                    std::ptr::null_mut(),
                    mats.0, mats.1, mats.2, mats.3, mats.4, mats.5,
                    nexp, ff, embd, x_mixed, false,
                )
            })
        } else {
            self.expert_chain_kernels(
                tab_src,
                std::ptr::null_mut(),
                mats.0, mats.1, mats.2, mats.3, mats.4, mats.5,
                nexp, ff, embd, x_mixed, false,
            )
            .is_some()
        };
        if !chain_ok {
            return Ok(None);
        }
        MOE_ISSUE_NS.fetch_add(t_chain.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        if !want_host {
            // device-resident output: the residual combine chains behind the
            // reduction on the same stream — no sync, no download.
            return Ok(Some(MoeOut::Dev));
        }
        let t_tail = std::time::Instant::now();
        if !cu.sync_dev() {
            return Ok(None);
        }
        let mut out = vec![0f32; embd];
        if !cu.download(&ws.ff, &mut out) {
            return Ok(None);
        }
        MOE_TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(MoeOut::Host(out)))
    }

    fn moe_gpu_chain(
        &self,
        x: &[f32],
        l: usize,
        order: &[usize],
        router: &[f32],
        renorm: f32,
    ) -> Result<Option<Vec<f32>>> {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let cu = match &self.w.cuda {
            Some(c) => c.clone(),
            None => return Ok(None),
        };
        let ws = match &self.expws {
            Some(w) => w,
            None => return Ok(None),
        };

        struct Mat {
            dtype: u32,
            dtype_raw: u32,
            rb: usize,
            rb_src: usize,
            nb: usize,
            rows: usize,
            cols: usize,
        }
        let load_mat = |t: &TensorInfo| -> Result<Mat> {
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let mut rb = quant::nbytes(t.dtype, cols)?;
            let mut dtype = t.dtype;
            // upload workers requantize kernel-less dtypes to Q8_0, so the
            // resident bytes follow the converted row geometry
            if quant::needs_q8_requant(dtype) {
                dtype = quant::GGML_TYPE_Q8_0;
                rb = cols / 32 * 34;
            }
            let bb = match dtype {
                quant::GGML_TYPE_Q8_0 => 34,
                quant::GGML_TYPE_Q4_0 => 18,
                quant::GGML_TYPE_Q2_K => 84,
                quant::GGML_TYPE_Q3_K => 110,
                quant::GGML_TYPE_Q4_K => 144,
                quant::GGML_TYPE_Q5_K => 176,
                quant::GGML_TYPE_Q6_K => 210,
                _ => anyhow::bail!("no gpu kernel for dtype {}", t.dtype),
            };
            Ok(Mat { dtype, dtype_raw: t.dtype, rb, rb_src: quant::nbytes(t.dtype, cols)?, nb: rb / bb, rows, cols })
        };

        let gate_t = self.w.t(&format!("blk.{l}.ffn_gate_exps.weight"))?;
        let up_t = self.w.t(&format!("blk.{l}.ffn_up_exps.weight"))?;
        let down_t = self.w.t(&format!("blk.{l}.ffn_down_exps.weight"))?;
        let gm = load_mat(gate_t)?;
        let um = load_mat(up_t)?;
        let dm = load_mat(down_t)?;
        let gfull = self.w.g.tensor_bytes(gate_t)?;
        let ufull = self.w.g.tensor_bytes(up_t)?;
        let dfull = self.w.g.tensor_bytes(down_t)?;

        let sg_t = self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight"))?;
        let su_t = self.w.t(&format!("blk.{l}.ffn_up_shexp.weight"))?;
        let sd_t = self.w.t(&format!("blk.{l}.ffn_down_shexp.weight"))?;
        let sgm = load_mat(sg_t)?;
        let sum = load_mat(su_t)?;
        let sdm = load_mat(sd_t)?;
        let sgfull = self.w.g.tensor_bytes(sg_t)?;
        let sufull = self.w.g.tensor_bytes(su_t)?;
        let sdfull = self.w.g.tensor_bytes(sd_t)?;

        // scalar gate of the shared expert, on the CPU — one small dot
        let gate_logit: f32 = self.shexp_gate[l].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let shared_w = sigmoid(gate_logit);

        let mut ev = self.expv.as_ref().unwrap().lock().unwrap();

        // upload x once; zero the accumulator; then chain everything
        let t_chain = std::time::Instant::now();
        if !cu.upload(&ws.norm, x) || !cu.fill_zero_dev(&ws.ff, embd) {
            return Ok(None);
        }

        let chain = |gp: *mut std::ffi::c_void,
                     up: *mut std::ffi::c_void,
                     dp: *mut std::ffi::c_void,
                     gm: &Mat,
                     um: &Mat,
                     dm: &Mat,
                     wgt: f32|
         -> bool {
            cu.gemv_dev_dp4a_raw(gp, gm.rb, gm.nb, gm.rows, gm.cols, gm.dtype, &ws.norm, &ws.gate)
                && cu.gemv_dev_dp4a_raw(up, um.rb, um.nb, um.rows, um.cols, um.dtype, &ws.norm, &ws.up)
                && cu.silu_mul_dev(&ws.gate, &ws.up, &ws.act, ff)
                && cu.gemv_dev_dp4a_raw(dp, dm.rb, dm.nb, dm.rows, dm.cols, dm.dtype, &ws.act, &ws.sd)
                && cu.axpy_dev(&ws.ff, &ws.sd, wgt, embd)
        };

        // pre-pass: submit every miss to the upload worker before launching
        // anything, so the copies overlap the hit chains below
        struct Job<'a> {
            key: (usize, usize),
            wgt: f32,
            gm: &'a Mat,
            um: &'a Mat,
            dm: &'a Mat,
        }
        let mut jobs = Vec::with_capacity(order.len() + 1);
        let mut resolved = Vec::with_capacity(order.len() + 1);
        for &e in order {
            jobs.push(Job {
                key: (l, e),
                wgt: router[e] / renorm,
                gm: &gm,
                um: &um,
                dm: &dm,
            });
        }
        jobs.push(Job { key: (l, usize::MAX), wgt: shared_w, gm: &sgm, um: &sum, dm: &sdm });
        for j in &jobs {
            let (gb, ub, db) = if j.key.1 == usize::MAX {
                (sgfull, sufull, sdfull)
            } else {
                let e = j.key.1;
                (
                    &gfull[e * gm.rows * gm.rb_src..(e + 1) * gm.rows * gm.rb_src],
                    &ufull[e * um.rows * um.rb_src..(e + 1) * um.rows * um.rb_src],
                    &dfull[e * dm.rows * dm.rb_src..(e + 1) * dm.rows * dm.rb_src],
                )
            };
            let cspec = [
                (j.gm.dtype_raw, j.gm.cols),
                (j.um.dtype_raw, j.um.cols),
                (j.dm.dtype_raw, j.dm.cols),
            ];
            let fpos = if j.key.1 == usize::MAX {
                [
                    self.piece_fpos(sg_t, 0),
                    self.piece_fpos(su_t, 0),
                    self.piece_fpos(sd_t, 0),
                ]
            } else {
                let e = j.key.1;
                [
                    self.piece_fpos(gate_t, e * gm.rows * gm.rb_src),
                    self.piece_fpos(up_t, e * um.rows * um.rb_src),
                    self.piece_fpos(down_t, e * dm.rows * dm.rb_src),
                ]
            };
            match ev.ensure(j.key, gb, ub, db, cspec, fpos, true) {
                Some(r) => resolved.push((j, r)),
                None => return Ok(None),
            }
        }
        for (j, (gp, up, dp, flag)) in resolved {
            if let Some(f) = flag {
                // spin on the upload completion; failures poison the layer
                loop {
                    match classify_upload(f.load(std::sync::atomic::Ordering::Acquire)) {
                        UploadState::Pending => std::hint::spin_loop(),
                        UploadState::Ready => break,
                        UploadState::Failed => return Ok(None),
                    }
                }
            }
            if !chain(gp, up, dp, j.gm, j.um, j.dm, j.wgt) {
                return Ok(None);
            }
        }
        drop(ev);
        MOE_ISSUE_NS.fetch_add(t_chain.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        let t_tail = std::time::Instant::now();
        if !cu.sync_dev() {
            return Ok(None);
        }
        let mut out = vec![0f32; embd];
        if !cu.download(&ws.ff, &mut out) {
            return Ok(None);
        }
        MOE_TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(out))
    }

    fn moe_step(&self, x: &[f32], l: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let t_router = std::time::Instant::now();
        let rw = &self.router_w[l];
        let cols = x.len();
        let rows = rw.len() / cols;
        let router: Vec<f32> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let row = &rw[r * cols..(r + 1) * cols];
                crate::simd::dot(row, x)
            })
            .collect();

        MOE_ROUTER_NS.fetch_add(t_router.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.moe_dispatch(x, l, router)
    }

    /// Expert selection and execution with precomputed router logits —
    /// shared by the host-matvec path and the device-chain path.
    fn moe_dispatch(&self, x: &[f32], l: usize, mut router: Vec<f32>) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        softmax(&mut router);
        let k = cfg.n_expert_used.min(cfg.n_expert);
        let mut order: Vec<usize> = (0..router.len()).collect();
        order.sort_by(|&a, &b| router[b].partial_cmp(&router[a]).unwrap_or(std::cmp::Ordering::Equal));
        order.truncate(k);
        let wsum: f32 = order.iter().map(|&e| router[e]).sum();
        let renorm = if wsum > 0.0 { wsum } else { 1.0 };
        if self.expv.is_some() && self.expws.is_some() && self.moe_gpu_dtypes_ok(l) {
            if let Some(out) = self.moe_gpu(x, l, &order, &router, renorm)? {
                return Ok(out);
            }
            eprintln!("[qwen4exp] gpu moe layer {l} incomplete — cpu fallback");
        }
        let t_cpu = std::time::Instant::now();
        let r = self.moe_cpu_fused(x, l, &order, &router, renorm);
        MOE_CPUFB_NS.fetch_add(t_cpu.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        return r;
    }

    fn moe_cpu_fused(&self, x: &[f32], l: usize, order: &[usize], router: &[f32], renorm: f32) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let _ = (x, l, order, router, renorm);

        // Fused-parallel MoE: one fork-join per phase per layer instead of one
        // per expert matrix (24 small matvecs per layer measured as pure
        // dispatch overhead dominating the memory streaming).
        let ff = cfg.ff_exp;
        let embd = cfg.n_embd;
        let ne = order.len();

        let gate_t = self.w.t(&format!("blk.{l}.ffn_gate_exps.weight"))?;
        let up_t = self.w.t(&format!("blk.{l}.ffn_up_exps.weight"))?;
        let down_t = self.w.t(&format!("blk.{l}.ffn_down_exps.weight"))?;
        let sg_t = self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight"))?;
        let su_t = self.w.t(&format!("blk.{l}.ffn_up_shexp.weight"))?;
        let sd_t = self.w.t(&format!("blk.{l}.ffn_down_shexp.weight"))?;

        let gq = quant::quantize_act(x);

        // phase A: gate+up rows for every selected expert plus the shared
        // expert in a single parallel region.
        // layout of work index: e_idx * (2*ff + 2*ff_shexp padding) — simpler:
        // expert rows first then shared rows, row id within gate/up pair.
        struct MatSpec<'a> {
            dtype: u32,
            rb: usize,
            data: &'a [u8],
            rows: usize,
        }
        let spec = |t: &TensorInfo, expert: Option<usize>| -> Result<MatSpec<'_>> {
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let rb = quant::nbytes(t.dtype, cols)?;
            let full = self.w.g.tensor_bytes(t)?;
            let data = match expert {
                Some(e) => &full[e * rows * rb..(e + 1) * rows * rb],
                None => full,
            };
            Ok(MatSpec { dtype: t.dtype, rb, data, rows })
        };
        let gate_specs: Vec<MatSpec> = order
            .iter()
            .map(|&e| spec(gate_t, Some(e)))
            .collect::<Result<_>>()?;
        let up_specs: Vec<MatSpec> = order
            .iter()
            .map(|&e| spec(up_t, Some(e)))
            .collect::<Result<_>>()?;
        let sg_spec = spec(sg_t, None)?;
        let su_spec = spec(su_t, None)?;

        // work item: (expert slot or shared, matrix 0=gate/1=up, row)
        let per_expert_items = 2 * ff;
        let shared_items = 2 * cfg.ff_shexp;
        let total_items = ne * per_expert_items + shared_items;
        let phase_a: Vec<f32> = (0..total_items)
            .into_par_iter()
            .map(|idx| {
                let (m, item) = if idx < ne * per_expert_items {
                    let ei = idx / per_expert_items;
                    let rest = idx % per_expert_items;
                    let mi = rest / ff;
                    let row = rest % ff;
                    let s = if mi == 0 { &gate_specs[ei] } else { &up_specs[ei] };
                    (s, row)
                } else {
                    let rest = idx - ne * per_expert_items;
                    let mi = rest / cfg.ff_shexp;
                    let row = rest % cfg.ff_shexp;
                    let s = if mi == 0 { &sg_spec } else { &su_spec };
                    (s, row)
                };
                let row_bytes = &m.data[item * m.rb..(item + 1) * m.rb];
                quant::dot_q8(m.dtype, row_bytes, &gq).unwrap_or(0.0)
            })
            .collect();

        // phase B: activations + per-expert down-input quantization
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(ne + 1);
        let mut acts_q: Vec<quant::Q8Act> = Vec::with_capacity(ne + 1);
        for ei in 0..ne {
            let base = ei * per_expert_items;
            let mut act = vec![0f32; ff];
            for i in 0..ff {
                act[i] = silu(phase_a[base + i]) * phase_a[base + ff + i];
            }
            acts_q.push(quant::quantize_act(&act));
            acts.push(act);
        }
        {
            let base = ne * per_expert_items;
            let mut act = vec![0f32; cfg.ff_shexp];
            for i in 0..cfg.ff_shexp {
                act[i] = silu(phase_a[base + i]) * phase_a[base + cfg.ff_shexp + i];
            }
            acts_q.push(quant::quantize_act(&act));
            acts.push(act);
        }
        let _ = &acts;

        // phase C: down projections in one parallel region
        let down_specs: Vec<MatSpec> = order
            .iter()
            .map(|&e| spec(down_t, Some(e)))
            .collect::<Result<_>>()?;
        let sd_spec = spec(sd_t, None)?;
        let total_down = ne * embd + embd;
        let down_out: Vec<f32> = (0..total_down)
            .into_par_iter()
            .map(|idx| {
                let ei = idx / embd;
                let row = idx % embd;
                let (m, act) = if ei < ne {
                    (&down_specs[ei], &acts_q[ei])
                } else {
                    (&sd_spec, &acts_q[ne])
                };
                let row_bytes = &m.data[row * m.rb..(row + 1) * m.rb];
                quant::dot_q8(m.dtype, row_bytes, act).unwrap_or(0.0)
            })
            .collect();

        // weighted reduction
        let mut out = vec![0f32; embd];
        for (ei, &e) in order.iter().enumerate() {
            let wgt = router[e] / renorm;
            for d in 0..embd {
                out[d] += wgt * down_out[ei * embd + d];
            }
        }
        let gate_logit: f32 = self.shexp_gate[l].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let gs = sigmoid(gate_logit);
        for d in 0..embd {
            out[d] += gs * down_out[ne * embd + d];
        }
        Ok(out)
    }

    // ---- forward --------------------------------------------------------------

    /// One decode step: append `token` at the current position, return logits.
    /// VRAM expert cache telemetry: (hits, misses, resident MB).
    pub fn expv_stats(&self) -> Option<(usize, usize, usize)> {
        self.expv.as_ref().and_then(|m| m.lock().ok().map(|e| e.stats()))
    }

    /// Telemetry complement: cumulative eviction count (cache-wall churn).
    pub fn expv_evictions(&self) -> Option<usize> {
        self.expv.as_ref().and_then(|m| m.lock().ok().map(|e| e.eviction_count()))
    }

    /// Device-resident decode path: the hyper-connection residual streams
    /// live in VRAM for the whole token. A GDN layer costs exactly one host
    /// sync (the router-logit download), a QSA layer two (the attention core
    /// still runs on the host). Expert execution chains behind the combine
    /// with no tail sync at all, so consecutive layers overlap on the GPU.
    // ================= window-graph decode (TENSORHIVE_Q4_WG) =================
    // The whole per-token device sequence — embed, all layers, head — replays
    // as one or two CUDA graphs. The host only rewrites pinned staging
    // (position word + embedding row) and re-launches; echo kernels inside the
    // graph pull the staged values into device memory, so a replay needs no
    // host-api memory op at all. PLE is the single host interlude: it splits
    // the window at its layer into part A (embed + layers before it) and part
    // B (remaining layers + head). Every piece of the recorded sequence is
    // already capture-proven at per-layer granularity in production; the
    // window graph only widens the capture scope. Any ineligibility — miss
    // path required, qsa slow regime, session start, no graphs — falls back
    // to forward_dev for that token.

    /// Pinned staging for the window graphs, allocated once (process
    /// lifetime). Layout: [0..4) position u32, [256..256+n_embd*4) embedding
    /// row f32. The host rewrites these bytes before each replay; the echo
    /// kernels read them zero-copy over PCIe.
    fn wg_staging_ptr(cu: &crate::cuda::Cuda) -> usize {
        static WGSTAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut p = WGSTAGE.load(std::sync::atomic::Ordering::Relaxed);
        if p == 0 {
            let q = cu.pinned_alloc(Self::WG_STAGE_BYTES);
            if q.is_null() {
                return 0;
            }
            match WGSTAGE.compare_exchange(0, q as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                Ok(_) => p = q as usize,
                Err(cur) => {
                    cu.pinned_free(q);
                    p = cur;
                }
            }
        }
        p
    }

    /// One layer's capturable sequence in devres mode: merged attention/gdn
    /// tail (with the ffn router projection folded in), device-resolved expert
    /// chain, residual combine. Identical call order to forward_dev's devres
    /// path — the bitwise contract is inherited from it.
    fn wg_layer_body(&self, l: usize) -> Option<()> {
        let cfg = &self.cfg;
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;
        if cfg.recurrent[l] {
            self.gdn_merged_tail(l, true)?;
        } else {
            self.qsa_attn_tail(l)?;
            self.qsa_outproj_combine_tail(l, true)?;
        }
        let m = self.expert_mats(l)?;
        // pos argument is diagnostics-only inside the devres chain — the
        // resolution kernels read the position from device memory (posd)
        self.expert_chain_devres(l, 0, m.0, m.1, m.2, m.3, m.4, m.5, 9, cfg.ff_exp, cfg.n_embd)?;
        let ews = self.expws.as_ref()?;
        if !Self::combine_launch(ws, cu, &ews.ff, n_embd, hc, hclr, inv) {
            return None;
        }
        Some(())
    }

    /// Window part A: position echo + embedding expand from pinned staging,
    /// then every layer before the PLE split point.
    fn wg_part_a(&self) -> Option<()> {
        let cfg = &self.cfg;
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let stage = Self::wg_staging_ptr(cu);
        if stage == 0 {
            return None;
        }
        {
            let mut a_pin = stage as *mut std::ffi::c_void;
            let mut a_posd = ws.posd.ptr();
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_pin),
                crate::cuda::Cuda::arg_ptr(&mut a_posd),
            ];
            if !cu.launch("wg_pos_echo", 1, 1, 0, &mut args) {
                return None;
            }
        }
        {
            let total = cfg.n_embd * cfg.hc;
            let mut a_row = (stage + 256) as *mut std::ffi::c_void;
            let mut a_res = ws.res.ptr();
            let mut a_e = cfg.n_embd as i32;
            let mut a_hc = cfg.hc as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_row),
                crate::cuda::Cuda::arg_ptr(&mut a_res),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
            ];
            if !cu.launch("wg_embed_expand", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                return None;
            }
        }
        let split = cfg.ple_layer.unwrap_or(0);
        for l in 0..split {
            self.wg_layer_body(l)?;
        }
        Some(())
    }

    /// Window part B: layers from the PLE split point to the end, then the
    /// head kernel sequence writing the persistent device logits buffer.
    /// The device PLE chain leads the part when available: it belongs after
    /// the last pre-split layer and before the first post-split one, which is
    /// exactly this boundary.
    fn wg_part_b(&self) -> Option<()> {
        let cfg = &self.cfg;
        let split = cfg.ple_layer.unwrap_or(0);
        if cfg.ple_layer.is_some() && self.pledev.is_some() {
            self.ple_dev_chain()?;
        }
        for l in split..cfg.n_layer {
            self.wg_layer_body(l)?;
        }
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        self.head_chain_kernels(ws, cu)?;
        Some(())
    }

    /// Window-graph decode step. Opt-in via TENSORHIVE_Q4_WG; requires the
    /// device-resolution machinery (devres) active and every layer in its
    /// fully-device fast regime. Falls back to forward_dev per token whenever
    /// a precondition does not hold.
    fn forward_dev_wg(&self, st: &mut Q4State, token: u32) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let pos = st.pos;
        let n_embd = cfg.n_embd;
        let ws = self.hcws.as_ref().ok_or_else(|| anyhow::anyhow!("no hcws"))?;
        let cu_arc = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?.clone();
        let cu = &*cu_arc;

        // eligibility: the window graph hard-requires the device fast regime
        // on every layer — a host-resolution fallback mid-window is
        // impossible inside a replay. session_start zeroing is not part of
        // the captured sequence, so the first token always runs forward_dev.
        let qsa_ok = (0..cfg.n_layer).all(|l| {
            cfg.recurrent[l]
                || (pos + 1 <= self.qsa_cap() && self.qsadev.get(l).and_then(|q| q.as_ref()).is_some())
        });
        let devres_all = self.devres.is_some()
            && (0..cfg.n_layer).all(|l| self.devres_ready(l) && self.expert_mats(l).is_some());
        let stage = Self::wg_staging_ptr(cu);
        if !qsa_ok || !devres_all || st.tokens.is_empty() || stage == 0 || self.expws.is_none() {
            return self.forward_dev(st, token);
        }

        // host staging: embedding row + position into the pinned slab. The
        // position word goes last; both writes are host-memory stores ordered
        // before the graph launch driver call that follows.
        let embd_t = self.w.t("token_embd.weight")?;
        let mut emb = vec![0f32; n_embd];
        self.w.row_f32(embd_t, token as usize, &mut emb)?;
        unsafe {
            std::ptr::copy_nonoverlapping(emb.as_ptr(), (stage + 256) as *mut f32, n_embd);
            std::ptr::write_volatile(stage as *mut u32, pos as u32);
        }

        let wg_timing = std::env::var_os("TENSORHIVE_Q4_TIME").is_some();
        let wg_t0 = std::time::Instant::now();
        self.prewarm_tick();
        self.devres_watcher_spawn();
        st.tokens.push(token);
        // PLE staging for the device chain: the rows depend on the token
        // window, so the write follows the push. The pinned stores are ordered
        // before the part B graph launch whose first nodes read them. The
        // conv-state reseed is imperative host work and must stay outside
        // the captured sequences — it is decided by the step counters.
        if cfg.ple_layer.is_some() && self.pledev.is_some() {
            if self.ple_dev_prepare(st).is_none() {
                anyhow::bail!("ple conv seed failed");
            }
            self.ple_stage_emb(st)?;
        }

        if !self.run_maybe_graphed(&self.win_graphs, 250, cu, |eng| eng.wg_part_a()) {
            anyhow::bail!("wg part a failed pos{pos}");
        }
        let wg_ta = wg_t0.elapsed().as_secs_f32() * 1000.0;

        // With the device PLE chain there is no interlude at all: the whole
        // stage is captured into part B. The host roundtrip remains only as
        // the fallback when device PLE is unavailable.
        if let Some(pl) = cfg.ple_layer {
            if self.pledev.is_none() {
                if !cu.sync_dev() {
                    anyhow::bail!("wg sync before ple");
                }
                let mut rh = vec![0f32; n_embd * cfg.hc];
                if !cu.download(&ws.res, &mut rh) {
                    anyhow::bail!("wg res download for ple");
                }
                self.ple_step(st, pl, &mut rh)?;
                if Self::hc_upload_res(ws, cu, &rh).is_none() {
                    anyhow::bail!("wg res upload after ple");
                }
            }
        }

        let wg_tp = wg_t0.elapsed().as_secs_f32() * 1000.0;
        if !self.run_maybe_graphed(&self.win_graphs, 251, cu, |eng| eng.wg_part_b()) {
            anyhow::bail!("wg part b failed pos{pos}");
        }
        if cfg.ple_layer.is_some() && self.pledev.is_some() {
            st.ple_dev_steps += 1;
        }
        let wg_tb = wg_t0.elapsed().as_secs_f32() * 1000.0;

        // logits: one drain + one download, same contract as forward_dev
        let lp = Self::head_logit_devptr(cu, cfg.vocab).ok_or_else(|| anyhow::anyhow!("no logit buf"))?;
        if !cu.sync_dev() {
            anyhow::bail!("wg final sync");
        }
        let vocab = cfg.vocab;
        let mut logits = vec![0f32; vocab];
        let lbytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, vocab * 4)
        };
        if !cu.download_ptr(lp, lbytes) {
            anyhow::bail!("wg logits download");
        }

        if self.devres.is_some() {
            self.devres_mirror_update();
        }
        st.pos += 1;
        if wg_timing && pos % 16 == 0 {
            let tt = wg_t0.elapsed().as_secs_f32() * 1000.0;
            // per-window miss delta: the aggregate counter mixes the warmup
            // transient into steady state — the delta isolates the structural
            // tail-repeat rate that the doorbell cost scales with
            static LAST_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let (mdelta, mtot) = if let Some((_, m, _)) = self.expv_stats() {
                let prev = LAST_MISSES.swap(m, std::sync::atomic::Ordering::Relaxed);
                (m.saturating_sub(prev), m)
            } else {
                (0, 0)
            };
            eprintln!(
                "[wgdev] pos{pos} wall {tt:.2} stageA {wg_ta:.2} ple+la {:.2} lb {:.2} drain+dl {:.2} misses+{mdelta} ({mtot})",
                wg_tp - wg_ta,
                wg_tb - wg_tp,
                tt - wg_tb,
            );
        }
        Ok(logits)
    }

    fn forward_dev(&self, st: &mut Q4State, token: u32) -> Result<Vec<f32>> {
        let t_total = std::time::Instant::now();
        let cfg = &self.cfg;
        let pos = st.pos;
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let hclr = cfg.hc_lr;
        let inv = 1.0 / hc as f32;
        let ws = self.hcws.as_ref().ok_or_else(|| anyhow::anyhow!("no hcws"))?;
        let cu_arc = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?.clone();
        let cu = &*cu_arc;
        let session_start = st.tokens.is_empty();
        let timing = std::env::var_os("TENSORHIVE_Q4_TIME").is_some();

        // embedding row broadcast into the persistent device residual streams
        let embd_t = self.w.t("token_embd.weight")?;
        let mut emb = vec![0f32; n_embd];
        self.w.row_f32(embd_t, token as usize, &mut emb)?;
        let mut res_host = vec![0f32; n_embd * hc];
        for s in 0..hc {
            res_host[s * n_embd..(s + 1) * n_embd].copy_from_slice(&emb);
        }
        if Self::hc_upload_res(ws, cu, &res_host).is_none() {
            anyhow::bail!("res upload failed");
        }

        let t_prolog = t_total.elapsed().as_secs_f32() * 1000.0;
        let devdbg = std::env::var_os("TENSORHIVE_Q4_DEVDBG").is_some();
        st.tokens.push(token);
        if devdbg { eprintln!("[devdbg] embed done"); }
        let t_fwd = std::time::Instant::now();
        let mut t_sync = 0f32;
        let mut t_rslv = 0f32;
        let mut t_qsa = 0f32;
        let mut t_launch = 0f32;
        let mut t_dload = 0f32;


        let nexp_logits = cfg.n_expert + 1; // router logits + shared gate logit
        let mut logits_buf = vec![0f32; nexp_logits];

        let spec_k: usize = std::env::var("TENSORHIVE_Q4_SPECK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let speculate = std::env::var_os("TENSORHIVE_Q4_SPEC").is_some();
        // publish the decode position for the device attention kernels —
        // stream-ordered, no host sync
        {
            let mut a_p = ws.posd.ptr();
            let mut a_v = pos as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_p),
                crate::cuda::Cuda::arg_i32(&mut a_v),
            ];
            if !cu.launch("pos_set", 1, 1, 0, &mut args) {
                anyhow::bail!("pos publish failed");
            }
        }
        let qsa_fast_cap = self.qsa_cap();
        // per-layer span decomposition: chain phase vs expert phase
        let layer_evts: Vec<*mut std::ffi::c_void> = if timing {
            let pool = LAYER_EVTS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
            let mut g = pool.lock().unwrap();
            let need = 3 * cfg.n_layer;
            while g.len() < need {
                g.push(EvtSync(cu.evt_new()));
            }
            g.iter().take(need).map(|e| e.0).collect()
        } else {
            Vec::new()
        };
        let mut acc_chain = 0f32;
        let mut acc_exp = 0f32;
        // GPU span instrumentation: events bracket the layer loop; the end
        // event executes after the final expert combine, so the elapsed time
        // is the GPU-visible span of all layer work including in-stream
        // bubbles from late-issued expert kernels
        let (ev_a, ev_b) = if timing {
            let a = cu.evt_new();
            let b = cu.evt_new();
            cu.evt_mark(a);
            (a, b)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        for l in 0..cfg.n_layer {
            if l == 0 {
                self.prewarm_tick();
            }
            // zero-copy resolution prologue: poison the pinned logits slab so
            // the poll below can tell "gemv has not written yet" apart from
            // any real value. logits are bounded (~±40); -1e30 never collides.
            // Ordering: the host reads the valid logits of this layer before
            // the next iteration rewrites the magic, so no cross-layer race.
            // device-side resolution readiness is needed up here: when the
            // device resolver handles this layer there is NO host poll, the
            // poison serves no purpose, and writing it would race the still
            // in-flight chain four layers back that shares this parity slot
            // (devres mode has no per-layer host sync to order against).
            let devres_ok = self.devres_ready(l) && self.expert_mats(l).is_some();
            let poll_logits = !ws.pin.is_null() && nexp_logits <= ws.pin_floats
                && std::env::var_os("TENSORHIVE_Q4_NOPOLL").is_none();
            if poll_logits && !devres_ok {
                unsafe {
                    // the router gemv writes the per-parity slab in the pin
                    // tail (see ffn_combine_tail) — poison the same slab
                    let p = (ws.pin as *mut u8)
                        .add(Self::logit_slot_byte_off(ws.pin_floats, l)) as *mut f32;
                    for i in 0..nexp_logits {
                        std::ptr::write_volatile(p.add(i), -1e30f32);
                    }
                }
            }
            // MoRE lookahead: while this layer's chain executes, evaluate the
            // NEXT layer's router against the current input state and prefetch
            // its predicted cold experts over the speculative channel. The gemv
            // lands long before this layer's logits poll passes, so consumption
            // below needs no synchronization of its own.
            // OPT-IN: measured net-negative in the pinned configuration
            // (accuracy 45% but predicted experts are mostly pinned-resident
            // already — miss prevention ~0 while prefetch bandwidth theft is
            // real: 48→41 tok/s at MOREK=3, 31 at full depth). Valuable only
            // in unpinned or windowed regimes — kept for those.
            let more_ok = std::env::var_os("TENSORHIVE_Q4_MORE").is_some()
                && l + 1 < cfg.n_layer
                && !ws.pin.is_null();
            #[allow(unused_mut, unused_assignments)]
            let mut more_launched = false;
            if more_ok {
                let rn = format!("blk.{}.ffn_gate_inp.weight", l + 1);
                if let Ok(rt) = self.w.t(&rn) {
                    if let Ok(rb) = self.w.g.tensor_bytes(rt) {
                        let r_cols = rt.dims[0] as usize;
                        let r_rows: usize = rt.dims[1..].iter().product::<u64>() as usize;
                        if r_rows <= 512 {
                            if let Some(rwptr) = cu.quant_weight_ptr(&rn, r_rows, r_cols, rt.dtype, rb) {
                                let mut pm = PIN_MORE.load(std::sync::atomic::Ordering::Relaxed);
                                if pm == 0 {
                                    let p = cu.pinned_alloc(4 * 260 * 4);
                                    if !p.is_null() {
                                        match PIN_MORE.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                                            Ok(_) => pm = p as usize,
                                            Err(cur) => { cu.pinned_free(p); pm = cur; }
                                        }
                                    }
                                }
                                if pm != 0 {
                                    let out = unsafe { ((pm + (l % 4) * 260 * 4) as *mut u8) as *mut std::ffi::c_void };
                                    if cu.gemv_dev_raw_float_ptr(rwptr, r_rows, r_cols, rt.dtype, ws.mixed.ptr(), out) {
                                        MORE_LAUNCHED.store(((pos as u64) << 8) | (l as u64 + 1), std::sync::atomic::Ordering::Relaxed);
                                        more_launched = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if speculate {
                self.speculate_layer(l + spec_k);
            }
            if cfg.ple_layer == Some(l) {
                if self.pledev.is_some() {
                    // device PLE: the host only stages the token-id-dependent
                    // embedding rows; everything else is stream-ordered device
                    // work — no sync, no round trip. The conv-state reseed
                    // decision rides on the per-session step counters.
                    if self.ple_dev_prepare(st).is_none() {
                        anyhow::bail!("ple conv seed failed");
                    }
                    self.ple_stage_emb(st)?;
                    let plecmp = std::env::var_os("TENSORHIVE_Q4_PLECMP").is_some();
                    let mut pre = vec![0f32; n_embd * hc];
                    if plecmp {
                        if !cu.sync_dev() || !cu.download(&ws.res, &mut pre) {
                            anyhow::bail!("plecmp pre download");
                        }
                    }
                    if self.ple_dev_chain().is_none() {
                        anyhow::bail!("ple dev chain failed");
                    }
                    st.ple_dev_steps += 1;
                    if plecmp {
                        // validation mode: recompute the stage on the host over
                        // the same pre-state and compare against the device
                        // result — the magnitude decides rounding vs bug.
                        if !cu.sync_dev() {
                            anyhow::bail!("plecmp sync");
                        }
                        let mut post_dev = vec![0f32; n_embd * hc];
                        if !cu.download(&ws.res, &mut post_dev) {
                            anyhow::bail!("plecmp post download");
                        }
                        self.ple_step(st, l, &mut pre)?;
                        let mut mx = 0f32;
                        let mut mxi = 0usize;
                        let mut scale = 0f32;
                        for (i, (a, b)) in pre.iter().zip(post_dev.iter()).enumerate() {
                            let d = (a - b).abs();
                            if d > mx { mx = d; mxi = i; }
                            scale = scale.max(a.abs());
                        }
                        static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                        let n = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 8 || n % 32 == 0 {
                            eprintln!("[plecmp] pos{pos} maxdiff {mx:.3e} @ {mxi} scale {scale:.3e} dev {} host {}", post_dev[mxi], pre[mxi]);
                        }
                    }
                } else {
                    // host PLE: roundtrip the residual streams once per token
                    if !cu.sync_dev() {
                        anyhow::bail!("sync before ple");
                    }
                    let mut rh = vec![0f32; n_embd * hc];
                    if !cu.download(&ws.res, &mut rh) {
                        anyhow::bail!("res download for ple");
                    }
                    self.ple_step(st, l, &mut rh)?;
                    if Self::hc_upload_res(ws, cu, &rh).is_none() {
                        anyhow::bail!("res upload after ple");
                    }
                }
            }

            if devdbg { eprintln!("[devdbg] layer {} start rec={}", l, cfg.recurrent[l]); }
            if timing && !layer_evts.is_empty() {
                cu.evt_mark(layer_evts[l * 3]);
            }
            if cfg.recurrent[l] {
                if session_start {
                    let hd = cfg.ssm_d_state;
                    let nvh = cfg.ssm_dt_rank;
                    let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
                    if let Some(gd) = self.gdndev.get(l).and_then(|g| g.as_ref()) {
                        if Self::gdn_dev_zero(cu, gd, conv_ch, dc_const(cfg), nvh, hd).is_none() {
                            anyhow::bail!("dev zero failed");
                        }
                    }
                }
                let tcl = std::time::Instant::now();
                let ran = self.run_maybe_graphed(&self.layer_graphs, l, cu, |eng| {
                    eng.gdn_merged_tail(l, devres_ok)
                });
                if timing {
                    t_launch += tcl.elapsed().as_secs_f32() * 1000.0;
                }
                if std::env::var_os("TENSORHIVE_Q4_LNDBG").is_some() && pos < 3 {
                    eprintln!("[lndbg] pos{pos} l{l} gdn-chain {:.2}ms", tcl.elapsed().as_secs_f32() * 1000.0);
                }
                if !ran {
                    anyhow::bail!("gdn merged chain failed l{l}");
                }
                if devdbg && l == 0 { eprintln!("[devdbg] l0 merged chain launched"); }
            } else {
                // QSA: attention prologue chain, host core, then combine chain
                let tcl = std::time::Instant::now();
                let ran = self.run_maybe_graphed(&self.qsa1_graphs, l, cu, |eng| {
                    eng.qsa_attn_tail(l)
                });
                if timing {
                    t_launch += tcl.elapsed().as_secs_f32() * 1000.0;
                }
                if !ran {
                    anyhow::bail!("qsa attn chain failed l{l}");
                }
                if devdbg { eprintln!("[devdbg] l{} qsa chain launched", l); }
                // dense fast path: the chain already normed, roped, cached
                // and attended on device — skip the host core entirely
                let qsa_fast = pos + 1 <= qsa_fast_cap
                    && self.qsadev.get(l).and_then(|q| q.as_ref()).is_some();
                if qsa_fast {
                    let ran = self.run_maybe_graphed(&self.qsa2_graphs, l, cu, |eng| {
                        eng.qsa_outproj_combine_tail(l, devres_ok)
                    });
                    if !ran {
                        anyhow::bail!("qsa combine chain failed l{l}");
                    }
                } else {
                // sparse regime: the first host-mode token reconstructs the
                // host-side caches from the device copies frozen at cap
                if st.kv_len[l] == 0 && pos > 0 {
                    if let Some(qd) = self.qsadev.get(l).and_then(|q| q.as_ref()) {
                        self.qsa_reconstruct_host(st, l, qd, cu, pos)?;
                    }
                }
                let tq = std::time::Instant::now();
                if !cu.sync_dev() {
                    anyhow::bail!("qsa sync l{l}");
                }
                if timing {
                    t_sync += tq.elapsed().as_secs_f32() * 1000.0;
                }
                let layout = self.qsa_proj_layout(l).ok_or_else(|| anyhow::anyhow!("qsa layout"))?;
                let total: usize = layout.iter().sum();
                let mut slab = vec![0f32; total];
                if !cu.download_pin(ws.proj.ptr(), slab.as_mut_ptr(), total) {
                    if !cu.download(&ws.proj, &mut slab) {
                        anyhow::bail!("qsa slab download");
                    }
                }
                let (rq, rk, rv, riq, rik) = (layout[0], layout[1], layout[2], layout[3], layout[4]);
                let q_full = slab[..rq].to_vec();
                let k_cur = slab[rq..rq + rk].to_vec();
                let v_cur = slab[rq + rk..rq + rk + rv].to_vec();
                let q_idx = slab[rq + rk + rv..rq + rk + rv + riq].to_vec();
                let k_idx = slab[rq + rk + rv + riq..].to_vec();
                if devdbg { eprintln!("[devdbg] l{} slab downloaded, entering core", l); }
                let tqc = std::time::Instant::now();
                // host maintenance runs in either path: the caches stay current
                // for the fallback and the selection feeds the indexed kernel
                let positions = self.qsa_maintain_select(st, l, k_cur, &v_cur, &q_idx, &k_idx, pos);
                static NOIDX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let noidx = *NOIDX.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOIDXATTN").is_some());
                let devidx = !noidx
                    && pos + 1 <= self.qsa_devcap()
                    && positions.len() <= 2176
                    && self.qsadev.get(l).and_then(|q| q.as_ref()).is_some()
                    && cu.has_kernel("qsa_attn_part_idx");
                if devidx {
                    // indexed device attention: upload the selection, then the
                    // split-K pair writes the gated output straight into the
                    // proj slab base — no host attention, no result upload
                    let qd = self.qsadev.get(l).and_then(|q| q.as_ref()).unwrap();
                    let mut ibuf: Vec<u32> = Vec::with_capacity(1 + positions.len());
                    ibuf.push(positions.len() as u32);
                    ibuf.extend(positions.iter().map(|&p| p as u32));
                    let ibytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(ibuf.as_ptr() as *const u8, ibuf.len() * 4)
                    };
                    if !cu.upload_bytes(&qd.posidx, ibytes) {
                        anyhow::bail!("posidx upload l{l}");
                    }
                    if self.qsa_attn_indexed(l).is_none() {
                        anyhow::bail!("qsa indexed attn l{l}");
                    }
                } else {
                    let attn_out = self.qsa_host_attention(st, l, &q_full, &positions, pos);
                    // stage the gated vector in the proj slab, then the chain
                    // projects it into ws.attnout and runs combine+ffn
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(attn_out.as_ptr() as *const u8, attn_out.len() * 4)
                    };
                    if !cu.upload_bytes(&ws.proj, bytes) {
                        anyhow::bail!("attnout upload l{l}");
                    }
                }
                if timing {
                    t_qsa += tqc.elapsed().as_secs_f32() * 1000.0;
                }
                if devdbg { eprintln!("[devdbg] l{} core done (devidx={devidx})", l); }
                let ran = self.run_maybe_graphed(&self.qsa2_graphs, l, cu, |eng| {
                    eng.qsa_outproj_combine_tail(l, devres_ok)
                });
                if !ran {
                    anyhow::bail!("qsa combine chain failed l{l}");
                }
                if devdbg { eprintln!("[devdbg] l{} combine chain launched", l); }
                }
            }

            let preexp_seq = if !devres_ok && poll_logits {
                self.expert_prelaunch_devin(l, 0)
            } else {
                None
            };
            if timing && !layer_evts.is_empty() {
                cu.evt_mark(layer_evts[l * 3 + 1]);
            }
            // device-side resolution: the expert graph self-resolves routing,
            // cache state and table construction — no sync, no host work
            // (devres_ok computed at the iteration head: the poison decision
            // needed it before the chain launches)
            if devres_ok {
                self.devres_watcher_spawn();
                let mats = self.expert_mats(l);
                let nexp = 9usize;
                let ff_d = cfg.ff_exp;
                let embd_d = cfg.n_embd;
                // graph the devres chain per layer: without this the whole
                // resolution+gemv sequence launched imperatively every layer
                // every token — the dispatch overhead (~8-10 kernels x 7-12us)
                // was the measured devres slowness, not the device machinery.
                // Baked pointers are all layer-static (tabs/pinring/mirror
                // slots, parity logit slot); pos is diagnostics-only.
                let ekey = (l % 64) * 4;
                let noexg = std::env::var_os("TENSORHIVE_Q4_NOEXGRAPH").is_some();
                // capture-bisect gates: NOG_RES records only the gemv kernels
                // (resolution runs imperatively before), NOG_KERN records only
                // the resolution trio (kernels run imperatively after)
                let nog_res = std::env::var_os("TENSORHIVE_Q4_NOG_RES").is_some();
                let nog_kern = std::env::var_os("TENSORHIVE_Q4_NOG_KERN").is_some();
                let ran = match mats {
                    Some(m) if noexg => self.expert_chain_devres_direct(l, pos, m, nexp, ff_d, embd_d),
                    Some(m) if nog_res => {
                        let res = self.expert_chain_devres_res(l, pos, m.0.0 != m.1.0, nexp);
                        // in-flight race discriminator: a full device sync
                        // (covers the copy-engine inline_stream, not just the
                        // compute stream) plus a host sleep lets any DMA the
                        // doorbell released early actually land — if gu
                        // converges to the imperative-mode values under this,
                        // the corruption is a completion-ordering race, not
                        // byte-level content corruption
                        if std::env::var_os("TENSORHIVE_Q4_PRESYNC").is_some() {
                            cu.sync_dev();
                            std::thread::sleep(std::time::Duration::from_millis(3));
                        }
                        // NOG_QUANT bisect: quantize runs imperatively, the
                        // graph holds only the gemv sequence
                        let qok = if std::env::var_os("TENSORHIVE_Q4_NOG_QUANT").is_some() {
                            if let Some(ws) = self.expws.as_ref() {
                                if let Some(hcws) = self.hcws.as_ref() {
                                    let embd_r = (embd_d + 15) & !15;
                                    let qv = ws.q8x.ptr();
                                    let qs = unsafe { ws.q8x.ptr().add(embd_r) };
                                    cu.quantize_q8_batch_to(&hcws.mixed, 1, embd_d, qv, qs)
                                } else { false }
                            } else { false }
                        } else { true };
                        res.is_some() && qok && self.run_maybe_graphed(&self.devres_graphs, ekey + 1, cu, |eng| {
                            eng.expert_chain_devres_kern(l, m.0, m.1, m.2, m.3, m.4, m.5, nexp, ff_d, embd_d)
                        })
                    }
                    Some(m) if nog_kern => {
                        let g = self.run_maybe_graphed(&self.devres_graphs, ekey + 2, cu, |eng| {
                            eng.expert_chain_devres_res(l, pos, m.0.0 != m.1.0, nexp)
                        });
                        g && self.expert_chain_devres_kern(l, m.0, m.1, m.2, m.3, m.4, m.5, nexp, ff_d, embd_d).is_some()
                    }
                    Some(m) => self.run_maybe_graphed(&self.devres_graphs, ekey, cu, |eng| {
                        eng.expert_chain_devres(l, pos, m.0, m.1, m.2, m.3, m.4, m.5, nexp, ff_d, embd_d)
                    }),
                    None => false,
                };
                if !ran {
                    anyhow::bail!("devres expert chain failed l{l}");
                }
                // pipeline-depth diagnostic: a full device sync after every
                // expert chain collapses the in-flight window — if graphed
                // devres corruption vanishes under this, the root cause is a
                // cross-layer execution-overlap race, not capture semantics
                if std::env::var_os("TENSORHIVE_Q4_SYNCEXPERT").is_some() {
                    cu.sync_dev();
                }
                // numeric probe: layer-0 chain-state fingerprint — dumps every
                // intermediate scratch of the expert chain OUTSIDE the graph
                // closure (a probe inside the closure would break capture with
                // its sync). First divergent buffer between graphed and
                // imperative modes localises the corrupting node.
                let ffdump_on = std::env::var_os("TENSORHIVE_Q4_FFDUMP").is_some();
                let ffdump_all = std::env::var("TENSORHIVE_Q4_FFDUMP").map(|v| v == "all").unwrap_or(false);
                if ffdump_on && (l == 0 || ffdump_all) {
                    if let (Some(ws), Some(hcws)) = (self.expws.as_ref(), self.hcws.as_ref()) {
                        cu.flush_stream();
                        cu.sync_dev();
                        let dl32 = |p: *mut std::ffi::c_void, n: usize| -> Vec<u8> {
                            let mut b = vec![0u8; n];
                            if !cu.download_ptr(p, &mut b) { b.fill(0xee); }
                            b
                        };
                        let f32s = |b: &[u8]| -> Vec<f32> {
                            b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                        };
                        let fnv = |b: &[u8]| -> u64 {
                            let mut h = 0xcbf29ce484222325u64;
                            for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
                            h
                        };
                        let mx = f32s(&dl32(hcws.mixed.ptr(), 16));
                        let rl = f32s(&dl32(Self::rlogit_slot_ptr(hcws, l), 16));
                        let rlh = fnv(&dl32(Self::rlogit_slot_ptr(hcws, l), 257 * 4));
                        let mxh = fnv(&dl32(hcws.mixed.ptr(), embd_d * 4));
                        let resh = fnv(&dl32(hcws.res.ptr(), embd_d * cfg.hc * 4));
                        let qx = dl32(ws.q8x.ptr(), 8);
                        let qsc_off = (embd_d + 15) & !15;
                        let qxh = fnv(&dl32(ws.q8x.ptr(), qsc_off + (embd_d / 32) * 4));
                        let qxs = f32s(&dl32(unsafe { ws.q8x.ptr().add(qsc_off) }, 8));
                        let gu = f32s(&dl32(ws.gu.ptr(), 16));
                        let guh = fnv(&dl32(ws.gu.ptr(), 9 * ff_d * 4));
                        let qa = dl32(ws.q8act.ptr(), 8);
                        let ffv = f32s(&dl32(ws.ff.ptr(), 16));
                        let ffh = fnv(&dl32(ws.ff.ptr(), embd_d * 4));
                        // dereference the indirection table and the weight
                        // content behind its first gate entry — the decisive
                        // split: same pointers but different bytes = upload
                        // corruption; same bytes but different gu = gemv/input
                        let (tabh, wg) = if let Some(dr) = self.devres.as_ref() {
                            let tp = unsafe { dr.tabs.ptr().add((l % 64) * 256) };
                            let tab = dl32(tp, 252);
                            // hash 64 bytes of weight content behind EVERY
                            // routed gate entry (interleaved positions 0,2,4..14)
                            // — catches corruption in any expert, not just rank0
                            let mut allw = Vec::new();
                            for ei in 0..8 {
                                let off = ei * 16;
                                let gp = u64::from_le_bytes(tab[off..off + 8].try_into().unwrap()) as usize;
                                if gp != 0 {
                                    allw.extend_from_slice(&dl32(gp as *mut std::ffi::c_void, 64));
                                } else {
                                    allw.extend_from_slice(&[0u8; 64]);
                                }
                            }
                            (fnv(&tab), fnv(&allw))
                        } else { (0, 0) };
                        let (twv, twh, twbits) = if let Some(dr) = self.devres.as_ref() {
                            let tp = unsafe { dr.tabs.ptr().add((l % 64) * 256 + 216) };
                            let tb = dl32(tp, 36);
                            let vals = f32s(&tb);
                            let bits = vals.iter().map(|x| format!("{:08x}", x.to_bits())).collect::<Vec<_>>().join(",");
                            (f32s(&tb[..16]), fnv(&tb), bits)
                        } else { (Vec::new(), 0, String::new()) };
                        eprintln!("[cprobe] l{l} pos{pos} mx={mx:.6?} mxh={mxh:016x} resh={resh:016x} rl={rl:.6?} rlh={rlh:016x} qx={qx:02x?} qxh={qxh:016x} qxs={qxs:.6?} gu={gu:.6?} guh={guh:016x} qa={qa:02x?} ff={ffv:.6?} ffh={ffh:016x} tabh={tabh:016x} wgh={wg:016x} tw={twv:.6?} twh={twh:016x} twbits={twbits}");
                    }
                }
            }
            if !devres_ok {
            // one sync per layer: router logits + shared gate logit — replaced
            // by zero-copy polling: the router gemv writes the pinned slab
            // early in the layer chain, so polling lets the resolution overlap
            // the chain's remaining dense work instead of draining the stream.
            // Measured gap analysis: per-layer sync resolution was the dominant
            // decode bubble (~6ms/token GPU idle).
            if devdbg && l == 0 { eprintln!("[devdbg] l0 pre-sync"); }
            let ts2 = std::time::Instant::now();
            if poll_logits {
                let p = unsafe { (ws.pin as *const u8)
                    .add(Self::logit_slot_byte_off(ws.pin_floats, l)) as *const f32 };
                let mut spins = 0u32;
                let polldbg = std::env::var_os("TENSORHIVE_Q4_POLLDBG").is_some();
                let ok = loop {
                    let mut ready = true;
                    let mut badidx = 0usize;
                    let mut nbad = 0usize;
                    for i in 0..nexp_logits {
                        if unsafe { std::ptr::read_volatile(p.add(i)) } == -1e30f32 {
                            ready = false;
                            badidx = i;
                            nbad += 1;
                        }
                    }
                    if ready {
                        break true;
                    }
                    if polldbg && spins % 5_000_000 == 0 && spins > 0 && pos < 3 {
                        eprintln!("[polldbg] pos{pos} l{l} spins={spins} nbad={nbad} lastbad={badidx} v0={:e} v256={:e}",
                            unsafe { std::ptr::read_volatile(p) }, unsafe { std::ptr::read_volatile(p.add(256)) });
                    }
                    spins += 1;
                    if spins > 200_000_000 {
                        break false;
                    }
                    if spins % 4096 == 0 {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                };
                if !ok {
                    // fall back to the hard sync — correctness first
                    if !cu.sync_dev() {
                        anyhow::bail!("router sync l{l}");
                    }
                }
            } else if !cu.sync_dev() {
                anyhow::bail!("router sync l{l}");
            }
            if timing {
                t_sync += ts2.elapsed().as_secs_f32() * 1000.0;
            }
            let turndbg = std::env::var_os("TENSORHIVE_Q4_TURNDBG").is_some();
            let t_syncend = std::time::Instant::now();
            let tdl = std::time::Instant::now();
            if !ws.pin.is_null() && nexp_logits <= ws.pin_floats {
                // the chain wrote the logits into pinned host memory directly.
                // The writer ALWAYS targets the parity tail slot when the pin
                // slab exists — poll or no poll, the readback address is the
                // same (the nopoll path previously read the buffer base:
                // never-written memory, garbage routing)
                let p = unsafe { (ws.pin as *const u8)
                    .add(Self::logit_slot_byte_off(ws.pin_floats, l)) as *const f32 };
                unsafe {
                    std::ptr::copy_nonoverlapping(p, logits_buf.as_mut_ptr(), nexp_logits);
                }
            } else {
                let src = if self.devres.is_some() {
                    Self::rlogit_slot_ptr(ws, l)
                } else {
                    ws.proj2.ptr()
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(logits_buf.as_mut_ptr() as *mut u8, nexp_logits * 4)
                };
                if !cu.download_ptr(src, bytes) {
                    anyhow::bail!("logits download l{l}");
                }
            }
            if devdbg && l == 0 { eprintln!("[devdbg] l0 logits downloaded"); }
            if timing {
                t_dload += tdl.elapsed().as_secs_f32() * 1000.0;
            }
            let gate_logit = logits_buf[cfg.n_expert];
            let rldump_all = std::env::var("TENSORHIVE_Q4_FFDUMP").map(|v| v == "all").unwrap_or(false);
            if std::env::var_os("TENSORHIVE_Q4_FFDUMP").is_some() && (l == 0 || rldump_all) {
                let mut h = 0xcbf29ce484222325u64;
                for x in &logits_buf {
                    for b in x.to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                eprintln!("[rlhost] l{l} pos{pos} rl={:.6?} rlh={h:016x}", &logits_buf[..4]);
            }

            // expert selection on host: softmax in place and exact stable
            // top-k insertion. This is the same ordering contract as the old
            // stable full sort (weight descending, lower index first on ties),
            // but avoids two per-layer heap allocations and the 256-way sort.
            softmax(&mut logits_buf[..cfg.n_expert]);
            let router = &logits_buf[..cfg.n_expert];
            let k = cfg.n_expert_used.min(cfg.n_expert);
            let mut order_arr = [usize::MAX; 8];
            let mut order_vec = Vec::new();
            let order: &[usize] = if k == 8 && router.len() >= 8 {
                let mut n = 0usize;
                for i in 0..router.len() {
                    let mut ins = n;
                    for j in 0..n {
                        if router[i] > router[order_arr[j]] {
                            ins = j;
                            break;
                        }
                    }
                    if ins < 8 {
                        let mut z = if n < 8 { n } else { 7 };
                        while z > ins {
                            order_arr[z] = order_arr[z - 1];
                            z -= 1;
                        }
                        order_arr[ins] = i;
                        if n < 8 { n += 1; }
                    }
                }
                &order_arr
            } else {
                order_vec.extend(0..router.len());
                order_vec.sort_by(|&a, &b| router[b].partial_cmp(&router[a]).unwrap_or(std::cmp::Ordering::Equal));
                order_vec.truncate(k);
                &order_vec
            };
            let wsum: f32 = order.iter().map(|&e| router[e]).sum();
            let renorm = if wsum > 0.0 { wsum } else { 1.0 };
            for &e in order {
                let idx = l * 512 + e.min(511);
                if idx < POP_COUNT.len() {
                    POP_COUNT[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if let Some(mp) = MORE_PRED.get() {
                if let Ok(g) = mp.lock() {
                    if let Some(pred) = g.get(l) {
                        if !pred.is_empty() {
                            let same = pred.iter().filter(|e| order.contains(e)).count();
                            MORE_TOT.fetch_add(pred.len() as u64, std::sync::atomic::Ordering::Relaxed);
                            MORE_HIT.fetch_add(same as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
            if let Some(path) = std::env::var_os("TENSORHIVE_Q4_ROUTEDUMP") {
                use std::io::Write as _;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    let ids: Vec<String> = order.iter().map(|e| e.to_string()).collect();
                    let mut bits: Vec<String> = order.iter()
                        .map(|&e| format!("{:08x}", (router[e] / renorm).to_bits()))
                        .collect();
                    bits.push(format!("{:08x}", sigmoid(gate_logit).to_bits()));
                    let _ = writeln!(f, "{} {} {} {}", pos, l, ids.join(","), bits.join(","));
                }
            }
            if let Ok(mut p) = self.prev_experts.lock() {
                if let Some(slot) = p.get_mut(l) {
                    // speculative-routing accuracy probe: overlap of this
                    // token's top-8 with the previous token's
                    if !slot.is_empty() {
                        let same = slot.iter().filter(|e| order.contains(e)).count();
                        SPEC_TOT.fetch_add(8, std::sync::atomic::Ordering::Relaxed);
                        SPEC_HIT.fetch_add(same as u64, std::sync::atomic::Ordering::Relaxed);
                        if slot.as_slice() == order {
                            SPEC_EXACT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        SPEC_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    slot.clear();
                    slot.extend_from_slice(order);
                }
            }

            let t_presele = std::time::Instant::now();
            let tr = std::time::Instant::now();
            if l == 0 && std::env::var_os("TENSORHIVE_Q4_DEVTAB").is_some() {
                let mut w: Vec<f32> = order.iter().map(|&e| router[e] / renorm).collect();
                let sharedw = sigmoid(gate_logit);
                w.push(sharedw);
                let mut h = 0xcbf29ce484222325u64;
                for x in &w {
                    for b in x.to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                let bits: Vec<String> = w.iter().map(|x| format!("{:08x}", x.to_bits())).collect();
                eprintln!("[hosttab] l0 pos{pos} order={order:?} weights={:.6?} sharedw={:.6} twh={h:016x} bits={}", w, sharedw, bits.join(","));
            }
            let dev = self.moe_gpu_multi_devin(&ws.mixed, gate_logit, l, order, router, renorm, 0, preexp_seq)?;
            if turndbg && pos == 40 && l % 10 == 0 {
                eprintln!("[turn] l{l}: syncend->sele {:.0}us moe {:.0}us",
                    t_presele.duration_since(t_syncend).as_secs_f32() * 1e6,
                    tr.elapsed().as_secs_f32() * 1e6);
            }
            if timing {
                t_rslv += tr.elapsed().as_secs_f32() * 1000.0;
            }
            if dev.is_none() {
                anyhow::bail!("device moe incomplete l{l}");
            }
            if devdbg && l == 0 { eprintln!("[devdbg] l0 moe done"); }
            let hpdump_all = std::env::var("TENSORHIVE_Q4_FFDUMP").map(|v| v == "all").unwrap_or(false);
            if std::env::var_os("TENSORHIVE_Q4_FFDUMP").is_some() && (l == 0 || hpdump_all) {
                if let Some(ews) = self.expws.as_ref() {
                    cu.flush_stream();
                    cu.sync_dev();
                    let dl32 = |p: *mut std::ffi::c_void, n: usize| -> Vec<u8> {
                        let mut b = vec![0u8; n];
                        if !cu.download_ptr(p, &mut b) { b.fill(0xee); }
                        b
                    };
                    let f32s = |b: &[u8]| -> Vec<f32> {
                        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                    };
                    let fnv = |b: &[u8]| -> u64 {
                        let mut h = 0xcbf29ce484222325u64;
                        for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
                        h
                    };
                    let mxh = fnv(&dl32(ws.mixed.ptr(), n_embd * 4));
                    let resh = fnv(&dl32(ws.res.ptr(), n_embd * cfg.hc * 4));
                    let qsc_off = (n_embd + 15) & !15;
                    let qxh = fnv(&dl32(ews.q8x.ptr(), qsc_off + (n_embd / 32) * 4));
                    let gu = f32s(&dl32(ews.gu.ptr(), 16));
                    let ffv = f32s(&dl32(ews.ff.ptr(), 16));
                    let guh = fnv(&dl32(ews.gu.ptr(), 9 * cfg.ff_exp * 4));
                    let ffh = fnv(&dl32(ews.ff.ptr(), n_embd * 4));
                    eprintln!("[hprobe] l{l} pos{pos} mxh={mxh:016x} resh={resh:016x} qxh={qxh:016x} gu={gu:.6?} guh={guh:016x} ff={ffv:.6?} ffh={ffh:016x}");
                }
            }
            }
            // residual combine of the expert output chains behind the moe
            // reduction with no sync — the next layer's graph queues behind it
            let ews = self.expws.as_ref().ok_or_else(|| anyhow::anyhow!("no expws"))?;
            if !Self::combine_launch(ws, cu, &ews.ff, n_embd, hc, hclr, inv) {
                anyhow::bail!("ffn combine launch l{l}");
            }
            let postdump_all = std::env::var("TENSORHIVE_Q4_FFDUMP").map(|v| v == "all").unwrap_or(false);
            if std::env::var_os("TENSORHIVE_Q4_FFDUMP").is_some() && (l == 0 || postdump_all) {
                cu.flush_stream();
                cu.sync_dev();
                let mut b = vec![0u8; n_embd * hc * 4];
                if cu.download_ptr(ws.res.ptr(), &mut b) {
                    let mut h = 0xcbf29ce484222325u64;
                    for &x in &b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); }
                    eprintln!("[cpost] l{l} pos{pos} resh={h:016x}");
                }
            }
            // WDDM submission batching: without a flush kick the driver may
            // hold the expert work in the user-mode buffer until the next
            // sync point, extending the GPU-idle resolution window. Measured
            // ABBA win ~0.45ms/token with bitwise-identical output; keep an
            // opt-out for isolation tests.
            static FLUSHK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *FLUSHK.get_or_init(|| std::env::var_os("TENSORHIVE_Q4_NOFLUSHK").is_none()) {
                cu.flush_stream();
            }
            if timing && !layer_evts.is_empty() {
                cu.evt_mark(layer_evts[l * 3 + 2]);
            }
        }

        if devdbg { eprintln!("[devdbg] layers done"); }
        if timing && !ev_b.is_null() {
            cu.evt_mark(ev_b);
        }
        // head: the device chain pipelines behind the last layer in-stream
        // with no intermediate sync; the host path keeps the old structure.
        let te0 = std::time::Instant::now();
        let mut gpu_logits = None;
        if let Some(ws) = self.hcws.as_ref() {
            gpu_logits = self.head_chain_gpu(ws, cu);
        }
        let (logits, te1, te2, te3, te4) = if let Some(lg) = gpu_logits {
            let t = std::time::Instant::now();
            (lg, t, t, t, t)
        } else {
            if !cu.sync_dev() {
                anyhow::bail!("final sync");
            }
            let te1 = std::time::Instant::now();
            let mut res_final = vec![0f32; n_embd * hc];
            if !cu.download(&ws.res, &mut res_final) {
                anyhow::bail!("final res download");
            }
            let te2 = std::time::Instant::now();
            let mixed = self.hc_mix_head(&res_final)?;
            let te3 = std::time::Instant::now();
            let logits = self.w.matvec("output.weight", &mixed)?;
            let te4 = std::time::Instant::now();
            (logits, te1, te2, te3, te4)
        };
        if timing && pos % 16 == 0 {
            eprintln!(
                "[tend] sync {}us dl {}us mix {}us headmv {}us",
                (te1 - te0).as_micros(),
                (te2 - te1).as_micros(),
                (te3 - te2).as_micros(),
                (te4 - te3).as_micros()
            );
        }
        if std::env::var_os("TENSORHIVE_Q4_LOGITDBG").is_some() {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<String> = idx.iter().take(5).map(|&i| format!("{}:{:.4}", i, logits[i])).collect();
            let gap = logits[idx[0]] - logits[idx[1]];
            eprintln!("[logitdbg] pos{pos} top5={} gap1_2={:.4}", top.join(" "), gap);
        }
        // Device-route trace dump: route_resolve publishes ids/weight bits
        // into unused pinned-ring bytes. The stream is drained at this token
        // boundary, so the host view is stable. Diagnostic only.
        if let Some(path) = std::env::var_os("TENSORHIVE_Q4_DEVROUTEDUMP") {
            if let Some(dr) = self.devres.as_ref() {
                use std::io::Write as _;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    for l in 0..cfg.n_layer {
                        if !(self.devres_ready(l) && self.expert_mats(l).is_some()) {
                            continue;
                        }
                        let slot = unsafe { (dr.pinring as *mut u8).add((l % 64) * 512) };
                        let seq = ((pos + 1) as u32).wrapping_mul(64).wrapping_add(l as u32);
                        let req = unsafe { std::ptr::read_volatile(slot.add(480) as *const u64) };
                        match devres_req_valid_host(req) {
                            Some((s, _)) if s == seq => {}
                            _ => continue,
                        }
                        let mut ids = Vec::with_capacity(8);
                        let mut bits = Vec::with_capacity(9);
                        for i in 0..8 {
                            ids.push(unsafe { std::ptr::read_volatile(slot.add(320 + i * 4) as *const u32) }.to_string());
                        }
                        for i in 0..9 {
                            bits.push(format!("{:08x}", unsafe { std::ptr::read_volatile(slot.add(352 + i * 4) as *const u32) }));
                        }
                        let _ = writeln!(f, "{} {} {} {}", pos, l, ids.join(","), bits.join(","));
                    }
                }
            }
        }
        // token boundary: the stream is drained by the logits read above —
        // rebuild the residency mirror so the next token resolves the
        // admissions this token's watcher completed
        if self.devres.is_some() {
            self.devres_mirror_update();
        }
        st.pos += 1;
        if timing {
            let ens = MOE_ENSURE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let spin = MOE_SPIN_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            if let Some((h, m, usedmb)) = self.expv_stats() {
                static LAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let tot = h + m;
                let prev = LAST.swap(tot, std::sync::atomic::Ordering::Relaxed);
                if tot >= prev && pos % 16 == 0 {
                    eprintln!("[q4dev] expv hits {} misses {} used {}mb ev {}", h, m, usedmb, self.expv_evictions().unwrap_or(0));
                    if let Some(path) = std::env::var_os("TENSORHIVE_Q4_POPDUMP") {
                        let mut v = Vec::with_capacity(POP_COUNT.len() * 4);
                        for c in POP_COUNT.iter() {
                            v.extend_from_slice(&c.load(std::sync::atomic::Ordering::Relaxed).to_le_bytes());
                        }
                        let _ = std::fs::write(&path, v);
                    }
                }
            }
            let stage = WRK_STAGE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let htod = WRK_HTOD_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let conv = WRK_CONV_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let wq = WRK_QUEUE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let wsv = WRK_SVC_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let wjobs = WRK_JOBS.swap(0, std::sync::atomic::Ordering::Relaxed).max(1) as f32;
            let gpu_ms = if !ev_a.is_null() && !ev_b.is_null() {
                cu.evt_ms(ev_a, ev_b)
            } else {
                0.0
            };
            if !layer_evts.is_empty() {
                for l in 0..cfg.n_layer {
                    acc_chain += cu.evt_ms(layer_evts[l * 3], layer_evts[l * 3 + 1]);
                    acc_exp += cu.evt_ms(layer_evts[l * 3 + 1], layer_evts[l * 3 + 2]);
                }
            }
            if timing && pos % 16 == 0 && !layer_evts.is_empty() {
                let mut gdn_c = 0f32; let mut gdn_n = 0usize; let mut qsa_c = 0f32; let mut qsa_n = 0usize;
                let mut line = String::new();
                for l in 0..cfg.n_layer {
                    let c = cu.evt_ms(layer_evts[l * 3], layer_evts[l * 3 + 1]);
                    let e = cu.evt_ms(layer_evts[l * 3 + 1], layer_evts[l * 3 + 2]);
                    line.push_str(&format!("l{}{} {:.0}+{:.0} ", l, if cfg.recurrent[l] { "g" } else { "q" }, c * 1000.0, e * 1000.0));
                    if cfg.recurrent[l] { gdn_c += c; gdn_n += 1; } else { qsa_c += c; qsa_n += 1; }
                }
                eprintln!("[lspan] gdn chain avg {:.0}us (n{}) qsa chain avg {:.0}us (n{})", gdn_c * 1000.0 / gdn_n.max(1) as f32, gdn_n, qsa_c * 1000.0 / qsa_n.max(1) as f32, qsa_n);
                eprintln!("[lspan] {}", line);
            }
            eprintln!(
                "[q4dev] tot {:.1} prol {:.1} fwd {:.1} sync {:.1} gpu {:.1} chain {:.1} exp {:.1} rslv+moe {:.1} (ens {:.1} spin {:.1}) qsa {:.1} ln {:.1} dl {:.1} wrk(st {:.1} ht {:.1} cv {:.1} q{:.0} s{:.0}) spec {:.0}%x{:.2} more {:.0}% inl {}/fb{} g{}/{} ms",
                t_total.elapsed().as_secs_f32() * 1000.0,
                t_prolog,
                t_fwd.elapsed().as_secs_f32() * 1000.0,
                t_sync,
                gpu_ms,
                acc_chain,
                acc_exp,
                t_rslv,
                ens,
                spin,
                t_qsa,
                t_launch,
                t_dload,
                stage,
                htod,
                conv,
                wq * 1000.0 / wjobs,
                wsv * 1000.0 / wjobs,
                100.0 * SPEC_HIT.swap(0, std::sync::atomic::Ordering::Relaxed) as f32
                    / SPEC_TOT.swap(0, std::sync::atomic::Ordering::Relaxed).max(1) as f32,
                SPEC_EXACT.swap(0, std::sync::atomic::Ordering::Relaxed) as f32
                    / SPEC_LAYERS.swap(0, std::sync::atomic::Ordering::Relaxed).max(1) as f32,
                100.0 * MORE_HIT.swap(0, std::sync::atomic::Ordering::Relaxed) as f32
                    / MORE_TOT.swap(0, std::sync::atomic::Ordering::Relaxed).max(1) as f32,
                INLINE_ADMITS.swap(0, std::sync::atomic::Ordering::Relaxed),
                INLINE_FALLBACK.swap(0, std::sync::atomic::Ordering::Relaxed),
                GRAPH_OK.load(std::sync::atomic::Ordering::Relaxed),
                GRAPH_REPLAY.swap(0, std::sync::atomic::Ordering::Relaxed)
            );
        }
        Ok(logits)
    }

    /// Windowed forward (Phase A): processes up to 8 consecutive positions.
    /// I1 skeleton — per-position sequential fallback, establishes the driver
    /// interface; the batched implementation replaces the internals
    /// incrementally (I2/I3 per docs/WINDOWED-FORWARD-DESIGN.md). Returns one
    /// logits vector per input token, in order.
    /// Windowed variant of hc_chain_kernels (fused path only — same env-gate
    /// preconditions, validated bitwise per kernel). Operates on the
    /// position-major slabs of WinWorkspace; per-position fp math is
    /// byte-identical to the single-position chain.
    fn hc_chain_win(
        &self,
        ww: &WinWorkspace,
        l: usize,
        ffn: bool,
        down_inject_name: &str,
        up_name: &str,
        npos: usize,
    ) -> Option<()> {
        let ws = self.hcws.as_ref()?;
        let cu = self.w.cuda.as_ref()?;
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let hce = n_embd * hc;
        let inv = 1.0 / hc as f32;
        let dt = self.w.t(down_inject_name).ok()?;
        let ut = self.w.t(up_name).ok()?;
        let db = self.w.g.tensor_bytes(dt).ok()?;
        let ub = self.w.g.tensor_bytes(ut).ok()?;
        let d_cols = dt.dims[0] as usize;
        let d_rows: usize = dt.dims[1..].iter().product::<u64>() as usize;
        let u_cols = ut.dims[0] as usize;
        let u_rows: usize = ut.dims[1..].iter().product::<u64>() as usize;
        if dt.dtype != crate::quant::GGML_TYPE_Q8_0 || ut.dtype != crate::quant::GGML_TYPE_Q8_0 {
            return None;
        }
        if d_rows > 264 || d_cols % 32 != 0 || u_cols % 32 != 0 || hc != 4 {
            return None;
        }
        let dwptr = cu.quant_weight_ptr(down_inject_name, d_rows, d_cols, dt.dtype, db)?;
        let uwptr = cu.quant_weight_ptr(up_name, u_rows, u_cols, ut.dtype, ub)?;
        let gamma = &ws.gammas[l * 2 + usize::from(ffn)];
        // 1. grouped rmsnorm, grid (hc, npos)
        {
            let mut a_res = ww.res_w.ptr();
            let mut a_g = gamma.ptr();
            let mut a_xn = ww.xn_w.ptr();
            let mut a_e = n_embd as i32;
            let mut a_eps = cfg.eps;
            let mut a_rs = hce as i64;
            let mut a_xs = hce as i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_res),
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_f32(&mut a_eps),
                crate::cuda::Cuda::arg_i64(&mut a_rs),
                crate::cuda::Cuda::arg_i64(&mut a_xs),
            ];
            if !cu.launch_xy("hc_norm_win", hc as u32, npos as u32, 256, 0, &mut args) {
                return None;
            }
        }
        // 2. down+inject projection, rows blocks of 128, all positions
        {
            let rb_d = crate::quant::nbytes(dt.dtype, d_cols).ok()?;
            let mut a_w = dwptr;
            let mut a_x = ww.xn_w.ptr();
            let mut a_lo = ww.lo_w.ptr();
            let mut a_li = ww.lo_inj_w.ptr();
            let mut a_rows = d_rows as i32;
            let mut a_cols = d_cols as i32;
            let mut a_rb = rb_d as i32;
            let mut a_nb = (rb_d / 34) as i32;
            let mut a_hclr = hclr as i32;
            let mut a_inv = inv;
            let mut a_npos = npos as i32;
            let mut a_xs = hce as i64;
            let mut a_ls = 264i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_lo),
                crate::cuda::Cuda::arg_ptr(&mut a_li),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_hclr),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i64(&mut a_xs),
                crate::cuda::Cuda::arg_i64(&mut a_ls),
            ];
            // position-parallel grid (rows x npos): bitwise-identical per position,
            // removes the windowed regression (40us -> single-row floor). Escape
            // hatch TENSORHIVE_Q4_HCDLOLD keeps the old kernel for A/B.
            let newk = std::env::var_os("TENSORHIVE_Q4_HCDLOLD").is_none();
            let ok = if newk {
                cu.launch_xy("hc_downlo_wpos", d_rows as u32, npos as u32, 128, 0, &mut args)
            } else {
                cu.launch("hc_downlo_win", d_rows as u32, 128, 0, &mut args)
            };
            if !ok {
                return None;
            }
        }
        // 3. up projection + stream mix, ceil(E/4) blocks of 128
        {
            let rb_u = crate::quant::nbytes(ut.dtype, u_cols).ok()?;
            let mut a_w = uwptr;
            let mut a_x = ww.lo_w.ptr();
            let mut a_xn = ww.xn_w.ptr();
            let mut a_m = ww.mixed_w.ptr();
            let mut a_rows = u_rows as i32;
            let mut a_cols = u_cols as i32;
            let mut a_rb = rb_u as i32;
            let mut a_nb = (rb_u / 34) as i32;
            let mut a_e = n_embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut a_npos = npos as i32;
            let mut a_xs = 264i64;
            let mut a_xns = hce as i64;
            let mut a_ms = n_embd as i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_x),
                crate::cuda::Cuda::arg_ptr(&mut a_xn),
                crate::cuda::Cuda::arg_ptr(&mut a_m),
                crate::cuda::Cuda::arg_i32(&mut a_rows),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i64(&mut a_xs),
                crate::cuda::Cuda::arg_i64(&mut a_xns),
                crate::cuda::Cuda::arg_i64(&mut a_ms),
            ];
            let grid = ((n_embd + 3) / 4) as u32;
            if !cu.launch_xy("hc_upmix_wpos", grid, npos as u32, 128, 0, &mut args) {
                return None;
            }
        }
        Some(())
    }


    #[allow(clippy::too_many_arguments)]
    fn windbg_slab(cu: &crate::cuda::Cuda, ptr: *mut std::ffi::c_void, npos: usize,
                   stride: usize, cnt: usize, tag: &str, l: usize) {
        if std::env::var_os("TENSORHIVE_Q4_WINDBG").is_none() { return; }
        if !cu.sync_dev() { return; }
        for p in 0..npos.min(2) {
            let mut buf = vec![0f32; cnt];
            let src = unsafe { (ptr as *mut u8).add(p * stride * 4) as *mut std::ffi::c_void };
            if !cu.download_pin(src, buf.as_mut_ptr(), cnt) { return; }
            let sum: f32 = buf.iter().map(|v| v.abs()).sum();
            let sumsq: f32 = buf.iter().map(|v| v * v).sum();
            eprintln!("[windbg] l{l} {tag} p{p} first4={:.6},{:.6},{:.6},{:.6} asum={:.4} sq={:.4}",
                      buf[0], buf[1], buf[2], buf[3], sum, sumsq);
        }
    }

    fn windbg1(cu: &crate::cuda::Cuda, ptr: *mut std::ffi::c_void, cnt: usize, tag: &str, pos: usize) {
        if std::env::var_os("TENSORHIVE_Q4_WINDBG").is_none() { return; }
        if !cu.sync_dev() { return; }
        let mut buf = vec![0f32; cnt];
        if !cu.download_pin(ptr, buf.as_mut_ptr(), cnt) { return; }
        let sum: f32 = buf.iter().map(|v| v.abs()).sum();
        let sumsq: f32 = buf.iter().map(|v| v * v).sum();
        eprintln!("[windbg] P{pos} {tag} first4={:.6},{:.6},{:.6},{:.6} asum={:.4} sq={:.4}",
                  buf[0], buf[1], buf[2], buf[3], sum, sumsq);
    }

    fn windbg_q8(cu: &crate::cuda::Cuda, q8v: *mut std::ffi::c_void, q8s: *mut std::ffi::c_void,
                 cnt: usize, tag: &str) {
        if std::env::var_os("TENSORHIVE_Q4_WINDBG").is_none() { return; }
        if !cu.sync_dev() { return; }
        let mut vb = vec![0u8; cnt];
        if !cu.download_pin(q8v, vb.as_mut_ptr() as *mut f32, cnt / 4) { return; }
        let mut sc = vec![0f32; 8];
        if !cu.download_pin(q8s, sc.as_mut_ptr(), 8) { return; }
        let hexs: String = vb[..32].iter().map(|b| format!("{:02x}", b)).collect();
        let sum: u32 = vb.iter().map(|&b| b as u32).sum();
        eprintln!("[windbg] {tag} q8hex32={hexs} bytesum={sum} sc={:.7},{:.7},{:.7},{:.7}",
                  sc[0], sc[1], sc[2], sc[3]);
    }

    /// Windowed multi-position forward — Phase A of
    /// docs/WINDOWED-FORWARD-DESIGN.md. GDN layers run the validated bitwise
    /// windowed dense chain; QSA layers and all MoE tails run per-position
    /// fallback replicating forward_dev's host-resolution flow (decode-only
    /// machinery — prewarm/speculation/devres/polling — is skipped: it does
    /// not affect numerics, only decode overlap). Positions are independent
    /// except GDN conv/recurrence state chaining, handled inside the win
    /// kernels. End-to-end ids A/B vs sequential is the acceptance test.

    /// Positions-batched windowed MoE: one set of expert gemv launches covers
    /// every position of the window against the UNION of their routed experts.
    /// GPU weight traffic drops from npos x 9 expert reads to union-size reads
    /// per layer per window (measured union ~10-16 of 32 possible), and the
    /// node count drops 4x. Lane math per position replicates the single-pos
    /// kernels — per-position outputs are numerically equivalent to the
    /// sequential chain modulo the combine accumulation order. Returns false
    /// on any capability mismatch so the caller falls back to the per-position
    /// loop. Requires: dp4a-compatible dtypes (gate/up q4k, down q6k, shared
    /// q8_0), npos in 2..=4, ff%256==0, embd%256==0.
    /// Position-parallel windowed MoE chain (MOEWINB). Resolves every
    /// position's experts host-side exactly like the serial chain (verbatim
    /// ensure/spin/table-build), writes per-position packed tables into the
    /// pinned slots, then runs the whole window's expert compute as five
    /// position-folded launches instead of ~5*npos serialized ones. Every
    /// kernel clones the single-position lane math, so each position's
    /// output is bit-identical to the serial chain.
    fn moe_win_pospar(
        &self,
        ww: &WinWorkspace,
        cu: &crate::cuda::Cuda,
        l: usize,
        routes: &[(f32, Vec<f32>, Vec<usize>, f32)],
        npos: usize,
    ) -> bool {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        if npos < 2 || npos > 8 || ff % 256 != 0 || embd % 256 != 0 {
            return false;
        }
        if !(cu.has_kernel("tab_copy_win")
            && cu.has_kernel("exp_phasea_q4k_win")
            && cu.has_kernel("silu_quant_multi_win")
            && cu.has_kernel("exp_downcomb_q6k_win")
            && cu.has_kernel("hc_combine_win"))
        {
            return false;
        }
        let (Some(wmw), Some(_ews)) = (&self.winmoe, &self.expws) else {
            return false;
        };

        struct Mat {
            dtype: u32,
            rb: usize,
            nb: usize,
        }
        let load_mat = |t: &TensorInfo, cols: usize| -> Option<Mat> {
            let mut rb = quant::nbytes(t.dtype, cols).ok()?;
            let mut dtype = t.dtype;
            if quant::needs_q8_requant(dtype) {
                dtype = quant::GGML_TYPE_Q8_0;
                rb = cols / 32 * 34;
            }
            let bb = match dtype {
                quant::GGML_TYPE_Q8_0 => 34,
                quant::GGML_TYPE_Q4_K => 144,
                quant::GGML_TYPE_Q6_K => 210,
                _ => return None,
            };
            if rb % bb != 0 {
                return None;
            }
            Some(Mat { dtype, rb, nb: rb / bb })
        };
        let (Ok(gate_t), Ok(up_t), Ok(down_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_exps.weight")),
        ) else {
            return false;
        };
        let (Ok(sg_t), Ok(su_t), Ok(sd_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")),
        ) else {
            return false;
        };
        let (Some(gm), Some(um), Some(dm), Some(sgm), Some(sum_), Some(sdm)) = (
            load_mat(gate_t, embd),
            load_mat(up_t, embd),
            load_mat(down_t, ff),
            load_mat(sg_t, embd),
            load_mat(su_t, embd),
            load_mat(sd_t, ff),
        ) else {
            return false;
        };
        // the win kernels cover exactly the production dtype combination:
        // uniform q4k routed pairs, q8_0 shared pair, q6k downs
        if gm.dtype != quant::GGML_TYPE_Q4_K || um.dtype != quant::GGML_TYPE_Q4_K
            || dm.dtype != quant::GGML_TYPE_Q6_K
            || sgm.dtype != quant::GGML_TYPE_Q8_0 || sum_.dtype != quant::GGML_TYPE_Q8_0
            || gm.rb % 16 != 0 || um.rb % 16 != 0
        {
            return false;
        }
        let (Ok(gfull), Ok(ufull), Ok(dfull)) = (
            self.w.g.tensor_bytes(gate_t),
            self.w.g.tensor_bytes(up_t),
            self.w.g.tensor_bytes(down_t),
        ) else {
            return false;
        };
        let (Ok(sgfull), Ok(sufull), Ok(sdfull)) = (
            self.w.g.tensor_bytes(sg_t),
            self.w.g.tensor_bytes(su_t),
            self.w.g.tensor_bytes(sd_t),
        ) else {
            return false;
        };
        let (Ok(grb_src), Ok(drb_src)) = (
            quant::nbytes(gate_t.dtype, embd),
            quant::nbytes(down_t.dtype, ff),
        ) else {
            return false;
        };
        let urb_src = match quant::nbytes(up_t.dtype, embd) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let g_rows = gate_t.dims[1] as usize;
        let d_rows = down_t.dims[1] as usize;
        let nexp = 9usize; // 8 routed + shared pseudo-expert, as the serial chain
        let routed = nexp - 1;

        // ---- per-position resolution + packed table writes ----------------
        // verbatim copy of the serial chain's ensure/spin/table-build per
        // position; only the kernel launches are deferred and batched.
        for p in 0..npos {
            let (gate_logit, router, order, renorm) = &routes[p];
            let shared_w = sigmoid(*gate_logit);
            let mut ev = match &self.expv {
                Some(e) => e.lock().unwrap(),
                None => return false,
            };
            let mut ptrs: Vec<(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void)> =
                Vec::with_capacity(nexp);
            let mut wgts: Vec<f32> = Vec::with_capacity(nexp);
            let mut pending_flags: Vec<std::sync::Arc<std::sync::atomic::AtomicU8>> = Vec::new();
            let mut pending_keys: Vec<(usize, usize)> = Vec::new();
            for &e in order.iter() {
                if order.len() != 8 {
                    return false;
                }
                let gb = &gfull[e * g_rows * grb_src..(e + 1) * g_rows * grb_src];
                let ub = &ufull[e * g_rows * urb_src..(e + 1) * g_rows * urb_src];
                let db = &dfull[e * d_rows * drb_src..(e + 1) * d_rows * drb_src];
                let spec = [
                    (gate_t.dtype, embd),
                    (up_t.dtype, embd),
                    (down_t.dtype, ff),
                ];
                let fpos = [
                    self.piece_fpos(gate_t, e * g_rows * grb_src),
                    self.piece_fpos(up_t, e * g_rows * urb_src),
                    self.piece_fpos(down_t, e * d_rows * drb_src),
                ];
                match ev.ensure((l, e), gb, ub, db, spec, fpos, false) {
                    Some((g, u, d, flag)) => {
                        if let Some(f) = flag {
                            pending_flags.push(f);
                            pending_keys.push((l, e));
                        }
                        ptrs.push((g, u, d));
                        wgts.push(router[e] / renorm);
                    }
                    None => return false,
                }
            }
            let sspec = [
                (sg_t.dtype, embd),
                (su_t.dtype, embd),
                (sd_t.dtype, ff),
            ];
            {
                let sfpos = [
                    self.piece_fpos(sg_t, 0),
                    self.piece_fpos(su_t, 0),
                    self.piece_fpos(sd_t, 0),
                ];
                match ev.ensure((l, usize::MAX), sgfull, sufull, sdfull, sspec, sfpos, false) {
                    Some((g, u, d, flag)) => {
                        if let Some(f) = flag {
                            pending_flags.push(f);
                            pending_keys.push((l, usize::MAX));
                        }
                        ptrs.push((g, u, d));
                        wgts.push(shared_w);
                    }
                    None => return false,
                }
            }
            let pinwaits: Vec<Option<(usize, u32)>> = pending_keys
                .iter()
                .map(|k| ev.pending_pin.get(k).copied())
                .collect();
            drop(ev);
            // host spin, verbatim from the serial chain
            for (fi, f) in pending_flags.iter().enumerate() {
                let _ = fi;
                loop {
                    match classify_upload(f.load(std::sync::atomic::Ordering::Acquire)) {
                        UploadState::Pending => {
                            if let Some(Some((addr, seq))) = pinwaits.get(fi) {
                                let v = unsafe { std::ptr::read_volatile(*addr as *const u32) };
                                if v >= *seq {
                                    f.store(1, std::sync::atomic::Ordering::Release);
                                }
                            }
                            std::hint::spin_loop()
                        }
                        UploadState::Ready => break,
                        UploadState::Failed => return false,
                    }
                }
            }
            // packed table: phaseA interleaved [0..144), downs [144..216),
            // weights f32 [216..252) — byte-identical to the serial build
            let mut tb = [0u8; 256];
            for e in 0..nexp {
                let (g, u, d) = ptrs[e];
                if e < routed {
                    tb[e * 16..e * 16 + 8].copy_from_slice(&(g as u64).to_le_bytes());
                    tb[e * 16 + 8..e * 16 + 16].copy_from_slice(&(u as u64).to_le_bytes());
                } else {
                    tb[128..136].copy_from_slice(&(g as u64).to_le_bytes());
                    tb[136..144].copy_from_slice(&(u as u64).to_le_bytes());
                }
                tb[144 + e * 8..144 + e * 8 + 8].copy_from_slice(&(d as u64).to_le_bytes());
                tb[216 + e * 4..216 + e * 4 + 4].copy_from_slice(&wgts[e].to_le_bytes());
            }
            let Some(slot) = Self::pin_tab_slot(cu, l, p) else {
                return false;
            };
            unsafe {
                std::ptr::copy_nonoverlapping(tb.as_ptr(), slot, 252);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }

        // ---- batched device chain: five launches for the whole window ------
        // 1. table copies: pinned slots are consecutive per position at
        //    PIN_TAB_STRIDE bytes; device slices at 256 bytes in wmw.table
        {
            let src = match Self::pin_tab_slot(cu, l, 0) {
                Some(s) => s as *const std::ffi::c_void,
                None => return false,
            };
            let mut a_s = src as *mut std::ffi::c_void;
            let mut a_ss = PIN_TAB_STRIDE as i64;
            let mut a_d = wmw.table.ptr();
            let mut a_ds = 256i64;
            let mut a_n = 252i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_s),
                crate::cuda::Cuda::arg_i64(&mut a_ss),
                crate::cuda::Cuda::arg_ptr(&mut a_d),
                crate::cuda::Cuda::arg_i64(&mut a_ds),
                crate::cuda::Cuda::arg_i32(&mut a_n),
            ];
            if !cu.launch_xy("tab_copy_win", 1, npos as u32, 256, 0, &mut args) {
                return false;
            }
        }
        // 2. input quantization: mixed_w is [npos][embd] contiguous —
        //    one batch quantize covers every position, no dcopies
        if !cu.quantize_q8_batch_to(&ww.mixed_w, npos, embd, wmw.q8x.ptr(), wmw.q8xd.ptr()) {
            return false;
        }
        // 3. phase A fused, positions in grid.y
        {
            let q8pos = embd as i64;
            let q8dpos = (embd / 32) as i64;
            let gupos = (66 * ff) as i64;
            let mut a_t = wmw.table.ptr();
            let mut a_tb = 256i64;
            let mut a_q8 = wmw.q8x.ptr();
            let mut a_q8p = q8pos;
            let mut a_q8d = wmw.q8xd.ptr();
            let mut a_q8dp = q8dpos;
            let mut a_y = wmw.gu.ptr();
            let mut a_yp = gupos;
            let mut a_rp = ff as i32;
            let mut a_cols = embd as i32;
            let mut a_rb = gm.rb as i32;
            let mut a_nb = gm.nb as i32;
            let mut a_sq8 = 0i32;
            let mut a_sd = 0i32;
            let mut a_oms = ff as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_t),
                crate::cuda::Cuda::arg_i64(&mut a_tb),
                crate::cuda::Cuda::arg_ptr(&mut a_q8),
                crate::cuda::Cuda::arg_i64(&mut a_q8p),
                crate::cuda::Cuda::arg_ptr(&mut a_q8d),
                crate::cuda::Cuda::arg_i64(&mut a_q8dp),
                crate::cuda::Cuda::arg_ptr(&mut a_y),
                crate::cuda::Cuda::arg_i64(&mut a_yp),
                crate::cuda::Cuda::arg_i32(&mut a_rp),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_sq8),
                crate::cuda::Cuda::arg_i32(&mut a_sd),
                crate::cuda::Cuda::arg_i32(&mut a_oms),
            ];
            let rows_total = 2 * nexp * ff;
            let blk = 128u32;
            let wpb = (blk / 32) as usize;
            let gx = ((rows_total + wpb - 1) / wpb).max(1) as u32;
            if !cu.launch_xy("exp_phasea_q4k_win", gx, npos as u32, blk, 0, &mut args) {
                return false;
            }
        }
        // 4. silu+quantize fused, positions folded into the flat warp space
        {
            let mut a_g = wmw.gu.ptr();
            let mut a_gp = (66 * ff) as i64;
            let mut a_q = wmw.q8a.ptr();
            let mut a_qp = (33 * ff) as i64;
            let mut a_d = wmw.q8ad.ptr();
            let mut a_dp = (33 * (ff / 32)) as i64;
            let mut a_ff = ff as i32;
            let mut a_ne = nexp as i32;
            let mut a_np = npos as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_g),
                crate::cuda::Cuda::arg_i64(&mut a_gp),
                crate::cuda::Cuda::arg_ptr(&mut a_q),
                crate::cuda::Cuda::arg_i64(&mut a_qp),
                crate::cuda::Cuda::arg_ptr(&mut a_d),
                crate::cuda::Cuda::arg_i64(&mut a_dp),
                crate::cuda::Cuda::arg_i32(&mut a_ff),
                crate::cuda::Cuda::arg_i32(&mut a_ne),
                crate::cuda::Cuda::arg_i32(&mut a_np),
            ];
            let groups = npos * nexp * (ff / 32);
            if !cu.launch("silu_quant_multi_win", ((groups + 3) / 4) as u32, 128, 0, &mut args) {
                return false;
            }
        }
        // 5. fused down+combine, positions in grid.y — table slices carry
        //    down entries at byte 144 and weights at byte 216
        {
            let tb_down = unsafe { wmw.table.ptr().add(144) };
            let tw = unsafe { wmw.table.ptr().add(216) };
            let mut a_t = tb_down;
            let mut a_tb = 256i64;
            let mut a_q8 = wmw.q8a.ptr();
            let mut a_q8p = (33 * ff) as i64;
            let mut a_q8d = wmw.q8ad.ptr();
            let mut a_q8dp = (33 * (ff / 32)) as i64;
            let mut a_we = tw;
            let mut a_wp = 64i64; // 256 bytes = 64 f32
            let mut a_out = wmw.moeout.ptr();
            let mut a_op = embd as i64;
            let mut a_embd = embd as i32;
            let mut a_cols = ff as i32;
            let mut a_rb = dm.rb as i32;
            let mut a_nb = dm.nb as i32;
            let mut a_sq8 = ff as i32;
            let mut a_sd = (ff / 32) as i32;
            let mut a_ne = nexp as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_t),
                crate::cuda::Cuda::arg_i64(&mut a_tb),
                crate::cuda::Cuda::arg_ptr(&mut a_q8),
                crate::cuda::Cuda::arg_i64(&mut a_q8p),
                crate::cuda::Cuda::arg_ptr(&mut a_q8d),
                crate::cuda::Cuda::arg_i64(&mut a_q8dp),
                crate::cuda::Cuda::arg_ptr(&mut a_we),
                crate::cuda::Cuda::arg_i64(&mut a_wp),
                crate::cuda::Cuda::arg_ptr(&mut a_out),
                crate::cuda::Cuda::arg_i64(&mut a_op),
                crate::cuda::Cuda::arg_i32(&mut a_embd),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_sq8),
                crate::cuda::Cuda::arg_i32(&mut a_sd),
                crate::cuda::Cuda::arg_i32(&mut a_ne),
            ];
            let blk = 128u32;
            let wpb = (blk / 32) as usize;
            let gx = ((embd + wpb - 1) / wpb).max(1) as u32;
            if !cu.launch_xy("exp_downcomb_q6k_win", gx, npos as u32, blk, 0, &mut args) {
                return false;
            }
        }
        // 6. hyper-connection residual combine into res_w, positions folded
        {
            let hc = cfg.hc;
            let hclr = cfg.hc_lr;
            let hce = embd * hc;
            let inv = 1.0 / hc as f32;
            let inj_base = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add(hclr * 4) as *mut std::ffi::c_void };
            let mut a_r = ww.res_w.ptr();
            let mut a_o = wmw.moeout.ptr();
            let mut a_i = inj_base;
            let mut a_e = embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut a_np = npos as i32;
            let mut a_rs = hce as i64;
            let mut a_os = embd as i64;
            let mut a_is = 264i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_r),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_ptr(&mut a_i),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
                crate::cuda::Cuda::arg_i32(&mut a_np),
                crate::cuda::Cuda::arg_i64(&mut a_rs),
                crate::cuda::Cuda::arg_i64(&mut a_os),
                crate::cuda::Cuda::arg_i64(&mut a_is),
            ];
            let total = npos * hce;
            if !cu.launch("hc_combine_win", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                return false;
            }
        }
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[moewinb] engaged");
        }
        true
    }

    fn moe_gpu_multi_win(
        &self,
        ww: &WinWorkspace,
        cu: &crate::cuda::Cuda,
        l: usize,
        routes: &[(f32, Vec<f32>, Vec<usize>, f32)],
        union: &[usize],
        npos: usize,
    ) -> bool {
        let cfg = &self.cfg;
        let embd = cfg.n_embd;
        let ff = cfg.ff_exp;
        let hc = cfg.hc;
        let hclr = cfg.hc_lr;
        let hce = embd * hc;
        let inv = 1.0 / hc as f32;
        if npos < 2 || npos > 8 || ff % 256 != 0 || embd % 256 != 0 {
            return false;
        }
        let wmw = match &self.winmoe {
            Some(w) => w,
            None => return false,
        };
        let nrouted = union.len();
        if nrouted == 0 || nrouted > 32 {
            return false;
        }
        let nexp_tot = nrouted + 1;

        struct WM {
            dtype: u32,
            rb: usize,
            nb: usize,
        }
        let load_mat = |t: &TensorInfo, cols: usize| -> Option<WM> {
            let mut rb = quant::nbytes(t.dtype, cols).ok()?;
            let mut dtype = t.dtype;
            if quant::needs_q8_requant(dtype) {
                dtype = quant::GGML_TYPE_Q8_0;
                rb = cols / 32 * 34;
            }
            let bb = match dtype {
                quant::GGML_TYPE_Q8_0 => 34,
                quant::GGML_TYPE_Q4_K => 144,
                quant::GGML_TYPE_Q6_K => 210,
                _ => return None,
            };
            if rb % bb != 0 {
                return None;
            }
            Some(WM { dtype, rb, nb: rb / bb })
        };

        let (Ok(gate_t), Ok(up_t), Ok(down_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_exps.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_exps.weight")),
        ) else {
            return false;
        };
        let (Ok(sg_t), Ok(su_t), Ok(sd_t)) = (
            self.w.t(&format!("blk.{l}.ffn_gate_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_up_shexp.weight")),
            self.w.t(&format!("blk.{l}.ffn_down_shexp.weight")),
        ) else {
            return false;
        };
        let (Some(gm), Some(um), Some(dm), Some(sgm), Some(sum_), Some(sdm)) = (
            load_mat(gate_t, embd),
            load_mat(up_t, embd),
            load_mat(down_t, ff),
            load_mat(sg_t, embd),
            load_mat(su_t, embd),
            load_mat(sd_t, ff),
        ) else {
            return false;
        };
        // dtype capability gate: the positions-batch kernels cover exactly one
        // combination — routed q4k pairs, shared q8_0 pair, q6k downs
        if gm.dtype != quant::GGML_TYPE_Q4_K || um.dtype != quant::GGML_TYPE_Q4_K
            || dm.dtype != quant::GGML_TYPE_Q6_K
            || sgm.dtype != quant::GGML_TYPE_Q8_0 || sum_.dtype != quant::GGML_TYPE_Q8_0
            || (sdm.dtype != quant::GGML_TYPE_Q6_K && sdm.dtype != quant::GGML_TYPE_Q8_0)
            || gm.rb % 16 != 0 || um.rb % 16 != 0
        {
            return false;
        }
        let (Ok(gfull), Ok(ufull), Ok(dfull), Ok(sgfull), Ok(sufull), Ok(sdfull)) = (
            self.w.g.tensor_bytes(gate_t),
            self.w.g.tensor_bytes(up_t),
            self.w.g.tensor_bytes(down_t),
            self.w.g.tensor_bytes(sg_t),
            self.w.g.tensor_bytes(su_t),
            self.w.g.tensor_bytes(sd_t),
        ) else {
            return false;
        };
        let (Ok(grb_src), Ok(urb_src), Ok(drb_src)) = (
            quant::nbytes(gate_t.dtype, embd),
            quant::nbytes(up_t.dtype, embd),
            quant::nbytes(down_t.dtype, ff),
        ) else {
            return false;
        };
        let g_rows = gate_t.dims[1] as usize;
        let d_rows = down_t.dims[1] as usize;
        let spec = [
            (gate_t.dtype, embd),
            (up_t.dtype, embd),
            (down_t.dtype, ff),
        ];

        // ---- resolution: one pass over the union, one spin -----------------
        let mut gptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(nexp_tot);
        let mut uptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(nexp_tot);
        let mut dptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(nexp_tot);
        {
            let Some(evarc) = &self.expv else {
                return false;
            };
            let mut ev = evarc.lock().unwrap();
            let mut flags: Vec<std::sync::Arc<std::sync::atomic::AtomicU8>> = Vec::new();
            let mut flag_keys: Vec<(usize, usize)> = Vec::new();
            for &e in union {
                if (e + 1) * g_rows * grb_src > gfull.len() || (e + 1) * d_rows * drb_src > dfull.len() {
                    return false;
                }
                let gb = &gfull[e * g_rows * grb_src..(e + 1) * g_rows * grb_src];
                let ub = &ufull[e * g_rows * urb_src..(e + 1) * g_rows * urb_src];
                let db = &dfull[e * d_rows * drb_src..(e + 1) * d_rows * drb_src];
                let fpos = [
                    self.piece_fpos(gate_t, e * g_rows * grb_src),
                    self.piece_fpos(up_t, e * g_rows * urb_src),
                    self.piece_fpos(down_t, e * d_rows * drb_src),
                ];
                match ev.ensure((l, e), gb, ub, db, spec, fpos, false) {
                    Some((g, u, d, flag)) => {
                        gptrs.push(g);
                        uptrs.push(u);
                        dptrs.push(d);
                        if let Some(f) = flag {
                            flag_keys.push((l, e));
                            flags.push(f);
                        }
                    }
                    None => return false,
                }
            }
            // shared expert — always slot nrouted
            let sspec = [
                (sg_t.dtype, embd),
                (su_t.dtype, embd),
                (sd_t.dtype, ff),
            ];
            let sfpos = [
                self.piece_fpos(sg_t, 0),
                self.piece_fpos(su_t, 0),
                self.piece_fpos(sd_t, 0),
            ];
            match ev.ensure((l, usize::MAX), sgfull, sufull, sdfull, sspec, sfpos, false) {
                Some((g, u, d, flag)) => {
                    gptrs.push(g);
                    uptrs.push(u);
                    dptrs.push(d);
                    if let Some(f) = flag {
                        flag_keys.push((l, usize::MAX));
                        flags.push(f);
                    }
                }
                None => return false,
            }
            let pinwaits: Vec<Option<(usize, u32)>> = flag_keys
                .iter()
                .map(|k| ev.pending_pin.get(k).copied())
                .collect();
            drop(ev);
            for (fi, f) in flags.iter().enumerate() {
                loop {
                    match classify_upload(f.load(std::sync::atomic::Ordering::Acquire)) {
                        UploadState::Pending => {
                            // inline-admission completions land in pinned host
                            // memory — harvest them into the Arc flag rather
                            // than spinning forever on a value nobody writes
                            if let Some(Some((addr, seq))) = pinwaits.get(fi) {
                                let v = unsafe { std::ptr::read_volatile(*addr as *const u32) };
                                if v >= *seq {
                                    f.store(1, std::sync::atomic::Ordering::Release);
                                }
                            }
                            std::hint::spin_loop()
                        }
                        UploadState::Ready => break,
                        UploadState::Failed => return false,
                    }
                }
            }
        }

        // ---- table build: phaseA interleaved [0,528) | downs [528,792) | weights [792,1320)
        let mut tb = [0u8; 2048];
        for j in 0..nrouted {
            tb[j * 16..j * 16 + 8].copy_from_slice(&(gptrs[j] as u64).to_le_bytes());
            tb[j * 16 + 8..j * 16 + 16].copy_from_slice(&(uptrs[j] as u64).to_le_bytes());
        }
        tb[nrouted * 16..nrouted * 16 + 8].copy_from_slice(&(gptrs[nrouted] as u64).to_le_bytes());
        tb[nrouted * 16 + 8..nrouted * 16 + 16].copy_from_slice(&(uptrs[nrouted] as u64).to_le_bytes());
        for j in 0..nexp_tot {
            tb[528 + j * 8..528 + j * 8 + 8].copy_from_slice(&(dptrs[j] as u64).to_le_bytes());
        }
        // per-position weights: routed experts at their union slot (0 when the
        // position did not route there), shared at slot nrouted
        let nrow = routes.first().map(|(_, _, order, _)| order.len() + 1).unwrap_or(0);
        if nrow == 0 || nrow > 16 || 1900 + npos * nrow > tb.len() {
            return false;
        }
        let mut uslot = vec![u8::MAX; cfg.n_expert];
        for (j, &e) in union.iter().enumerate() {
            if e < cfg.n_expert {
                uslot[e] = j as u8;
            }
        }
        for p in 0..npos {
            let (gate_logit, router, order, renorm) = &routes[p];
            let shared_w = sigmoid(*gate_logit);
            for j in 0..nexp_tot {
                let w = if j < nrouted {
                    if order.iter().any(|&e| e == union[j]) {
                        router[union[j]] / renorm
                    } else {
                        0.0
                    }
                } else {
                    shared_w
                };
                tb[792 + (p * nexp_tot + j) * 4..792 + (p * nexp_tot + j) * 4 + 4]
                    .copy_from_slice(&w.to_le_bytes());
            }
            if order.len() + 1 != nrow {
                return false;
            }
            for (r, &e) in order.iter().enumerate() {
                let slot = uslot.get(e).copied().unwrap_or(u8::MAX);
                if slot == u8::MAX {
                    return false;
                }
                tb[1900 + p * nrow + r] = slot;
            }
            tb[1900 + p * nrow + nrow - 1] = nrouted as u8;
        }
        if !cu.upload_bytes(&wmw.table, &tb) {
            return false;
        }

        // ---- 1. quantize mixed [npos][embd] -> q8x/q8xd (one launch)
        if !cu.quantize_q8_batch_to(&ww.mixed_w, npos, embd, wmw.q8x.ptr(), wmw.q8xd.ptr()) {
            return false;
        }

        // ---- 2. phase A routed: interleaved q4k gate/up over the union
        let pos_stride = 2 * nexp_tot * ff;
        if !cu.gemv_multi_w(
            quant::GGML_TYPE_Q4_K, wmw.table.ptr(), ff, embd, gm.rb, gm.nb, 2 * nrouted,
            wmw.q8x.ptr(), wmw.q8xd.ptr(), wmw.gu.ptr(),
            0, 0, ff, npos, embd, embd / 32, pos_stride,
        ) {
            return false;
        }
        // ---- 3. phase A shared: q8_0 pair, table slice at nrouted*16, output
        // rows land at mat indices 2*nrouted / 2*nrouted+1 in the same layout
        let tab_shared = unsafe { (wmw.table.ptr() as *mut u8).add(nrouted * 16) as *mut std::ffi::c_void };
        let gu_shared = unsafe { (wmw.gu.ptr() as *mut u8).add(2 * nrouted * ff * 4) as *mut std::ffi::c_void };
        if !cu.gemv_multi_w(
            quant::GGML_TYPE_Q8_0, tab_shared, ff, embd, sgm.rb, sgm.nb, 2,
            wmw.q8x.ptr(), wmw.q8xd.ptr(), gu_shared,
            0, 0, ff, npos, embd, embd / 32, pos_stride,
        ) {
            return false;
        }

        // ---- 4. fused silu(g)*u + q8 quantize over [pos][slot]
        {
            let groups = ff / 32;
            let warps = npos * nexp_tot * groups;
            let mut a_gu = wmw.gu.ptr();
            let mut a_qs = wmw.q8a.ptr();
            let mut a_d = wmw.q8ad.ptr();
            let mut a_ff = ff as i32;
            let mut a_ne = nexp_tot as i32;
            let mut a_np = npos as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_gu),
                crate::cuda::Cuda::arg_ptr(&mut a_qs),
                crate::cuda::Cuda::arg_ptr(&mut a_d),
                crate::cuda::Cuda::arg_i32(&mut a_ff),
                crate::cuda::Cuda::arg_i32(&mut a_ne),
                crate::cuda::Cuda::arg_i32(&mut a_np),
            ];
            if !cu.launch("silu_quant_multi_w", ((warps + 3) / 4) as u32, 128, 0, &mut args) {
                return false;
            }
        }

        // ---- 5. down projection: positions-batched q6k over the routed union
        // slots, then the shared slot in its native dtype (q8_0 on q4_k_m) —
        // the output slot layout is identical either way
        {
            let tab_down = unsafe { (wmw.table.ptr() as *mut u8).add(528) as *mut std::ffi::c_void };
            let rows_total = nrouted * embd;
            let mut a_t = tab_down;
            let mut a_q8 = wmw.q8a.ptr();
            let mut a_q8d = wmw.q8ad.ptr();
            let mut a_y = wmw.down.ptr();
            let mut a_rp = embd as i32;
            let mut a_cols = ff as i32;
            let mut a_rb = dm.rb as i32;
            let mut a_nb = dm.nb as i32;
            let mut a_sq8 = ff as i32;
            let mut a_sd = (ff / 32) as i32;
            let mut a_oms = embd as i32;
            let mut a_npos = npos as i32;
            let mut a_aps = (nexp_tot * ff) as i32;
            let mut a_dps = (nexp_tot * ff / 32) as i32;
            let mut a_ps = (nexp_tot * embd) as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_t),
                crate::cuda::Cuda::arg_ptr(&mut a_q8),
                crate::cuda::Cuda::arg_ptr(&mut a_q8d),
                crate::cuda::Cuda::arg_ptr(&mut a_y),
                crate::cuda::Cuda::arg_i32(&mut a_rp),
                crate::cuda::Cuda::arg_i32(&mut a_cols),
                crate::cuda::Cuda::arg_i32(&mut a_rb),
                crate::cuda::Cuda::arg_i32(&mut a_nb),
                crate::cuda::Cuda::arg_i32(&mut a_sq8),
                crate::cuda::Cuda::arg_i32(&mut a_sd),
                crate::cuda::Cuda::arg_i32(&mut a_oms),
                crate::cuda::Cuda::arg_i32(&mut a_npos),
                crate::cuda::Cuda::arg_i32(&mut a_aps),
                crate::cuda::Cuda::arg_i32(&mut a_dps),
                crate::cuda::Cuda::arg_i32(&mut a_ps),
            ];
            if !cu.launch("gemv_multi_q6k_w", ((rows_total + 3) / 4) as u32, 128, 0, &mut args) {
                return false;
            }
        }

        // ---- 5b. shared down: slot nrouted, activation at slot stride
        {
            let tab_sd = unsafe { (wmw.table.ptr() as *mut u8).add(528 + nrouted * 8) as *mut std::ffi::c_void };
            let q8_sd = unsafe { (wmw.q8a.ptr() as *mut u8).add(nrouted * ff) as *mut std::ffi::c_void };
            let q8d_sd = unsafe { (wmw.q8ad.ptr() as *mut u8).add(nrouted * (ff / 32) * 4) as *mut std::ffi::c_void };
            let y_sd = unsafe { (wmw.down.ptr() as *mut u8).add(nrouted * embd * 4) as *mut std::ffi::c_void };
            // positions are strided by the full slot count, so pass the base
            // pointers unshifted and let the kernel add mat 0 — instead shift
            // only the per-position bases by adjusting pos strides: the slot
            // offset within a position is constant, so folding it into the
            // base pointers works because mat stride and pos stride stay in
            // the same units. Activation slot base: q8a + nrouted*ff bytes;
            // per-position stride unchanged (nexp_tot*ff).
            let rows_total = embd;
            let mut a_t = tab_sd;
            let mut a_q8 = q8_sd;
            let mut a_q8d = q8d_sd;
            let mut a_y = y_sd;
            let mut a_rp = embd as i32;
            let mut a_cols = ff as i32;
            let mut a_rb = sdm.rb as i32;
            let mut a_nb = sdm.nb as i32;
            let mut a_sq8 = ff as i32;
            let mut a_sd = (ff / 32) as i32;
            let mut a_oms = embd as i32;
            let mut a_npos = npos as i32;
            let mut a_aps = (nexp_tot * ff) as i32;
            let mut a_dps = (nexp_tot * ff / 32) as i32;
            let mut a_ps = (nexp_tot * embd) as i32;
            if sdm.dtype == quant::GGML_TYPE_Q8_0 {
                // q8_0_w path via the dtype-select launcher: single mat, slot
                // strides as above
                if !cu.gemv_multi_w(
                    quant::GGML_TYPE_Q8_0, tab_sd, embd, ff, sdm.rb, sdm.nb, 1,
                    q8_sd, q8d_sd, y_sd,
                    ff, ff / 32, embd, npos, nexp_tot * ff, nexp_tot * ff / 32, nexp_tot * embd,
                ) {
                    return false;
                }
            } else {
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_t),
                    crate::cuda::Cuda::arg_ptr(&mut a_q8),
                    crate::cuda::Cuda::arg_ptr(&mut a_q8d),
                    crate::cuda::Cuda::arg_ptr(&mut a_y),
                    crate::cuda::Cuda::arg_i32(&mut a_rp),
                    crate::cuda::Cuda::arg_i32(&mut a_cols),
                    crate::cuda::Cuda::arg_i32(&mut a_rb),
                    crate::cuda::Cuda::arg_i32(&mut a_nb),
                    crate::cuda::Cuda::arg_i32(&mut a_sq8),
                    crate::cuda::Cuda::arg_i32(&mut a_sd),
                    crate::cuda::Cuda::arg_i32(&mut a_oms),
                    crate::cuda::Cuda::arg_i32(&mut a_npos),
                    crate::cuda::Cuda::arg_i32(&mut a_aps),
                    crate::cuda::Cuda::arg_i32(&mut a_dps),
                    crate::cuda::Cuda::arg_i32(&mut a_ps),
                ];
                if !cu.launch("gemv_multi_q6k_w", ((rows_total + 3) / 4) as u32, 128, 0, &mut args) {
                    return false;
                }
            }
        }

        // ---- 6. per-position weighted combine over slots in the exact
        // single-position routing order (descending routed weights, shared last)
        {
            let wdev = unsafe { (wmw.table.ptr() as *mut u8).add(792) as *mut std::ffi::c_void };
            let orddev = unsafe { (wmw.table.ptr() as *mut u8).add(1900) as *mut std::ffi::c_void };
            let total = npos * embd;
            let mut a_y = wmw.down.ptr();
            let mut a_w = wdev;
            let mut a_ord = orddev;
            let mut a_o = wmw.moeout.ptr();
            let mut a_e = embd as i32;
            let mut a_nm = nexp_tot as i32;
            let mut a_np = npos as i32;
            let mut a_nr = nrow as i32;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_y),
                crate::cuda::Cuda::arg_ptr(&mut a_w),
                crate::cuda::Cuda::arg_ptr(&mut a_ord),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_nm),
                crate::cuda::Cuda::arg_i32(&mut a_np),
                crate::cuda::Cuda::arg_i32(&mut a_nr),
            ];
            if !cu.launch("waxpy_win_idx", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                return false;
            }
        }

        // ---- 7. hc combine into res_w for all positions in one launch
        {
            let inj = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add(hclr * 4) as *mut std::ffi::c_void };
            let total = npos * hce;
            let mut a_r = ww.res_w.ptr();
            let mut a_o = wmw.moeout.ptr();
            let mut a_i = inj;
            let mut a_e = embd as i32;
            let mut a_hc = hc as i32;
            let mut a_inv = inv;
            let mut a_np = npos as i32;
            let mut a_rs = hce as i64;
            let mut a_os = embd as i64;
            let mut a_is = 264i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_r),
                crate::cuda::Cuda::arg_ptr(&mut a_o),
                crate::cuda::Cuda::arg_ptr(&mut a_i),
                crate::cuda::Cuda::arg_i32(&mut a_e),
                crate::cuda::Cuda::arg_i32(&mut a_hc),
                crate::cuda::Cuda::arg_f32(&mut a_inv),
                crate::cuda::Cuda::arg_i32(&mut a_np),
                crate::cuda::Cuda::arg_i64(&mut a_rs),
                crate::cuda::Cuda::arg_i64(&mut a_os),
                crate::cuda::Cuda::arg_i64(&mut a_is),
            ];
            if !cu.launch("hc_combine_win", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                return false;
            }
        }
        if std::env::var_os("TENSORHIVE_Q4_WINBATCHDBG").is_some() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[winbatch] ENGAGED l{l} npos{npos} union{nrouted}");
            }
        }
        true
    }

    /// In-stream GPU attribution pool for windowed decode (WTIME only).
    /// Layout: [0..64) layer-start, [64..128) pre-router, [128..192) pre-moe,
    /// [192..256) post-routing host-path, slot 256 = head end. Events are re-recorded every window and queried
    /// only after the end-of-window sync, so reuse across windows is safe.
    fn wev_pool(cu: &crate::cuda::Cuda) -> Vec<*mut std::ffi::c_void> {
        std::thread_local! {
            static WEVS: std::cell::RefCell<Vec<*mut std::ffi::c_void>> = std::cell::RefCell::new(Vec::new());
        }
        WEVS.with(|c| {
            let mut v = c.borrow_mut();
            if v.is_empty() {
                for _ in 0..257 {
                    v.push(cu.evt_new());
                }
            }
            v.clone()
        })
    }

    fn forward_dev_win(&self, st: &mut Q4State, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let wtime = std::env::var_os("TENSORHIVE_Q4_WTIME").is_some();
        let w_t0 = std::time::Instant::now();
        use std::sync::atomic::Ordering::Relaxed as WRel;
        let spin0 = MOE_SPIN_NS.load(WRel);
        let resolv0 = MOE_RESOLV_NS.load(WRel);
        let ens0 = MOE_ENSURE_NS.load(WRel);
        let hc0 = WIN_HC_NS.load(WRel);
        let proj0 = WIN_PROJ_NS.load(WRel);
        let rout0 = WIN_ROUT_NS.load(WRel);
        let syncn0 = WIN_SYNC_NS.load(WRel);
        let host0 = WIN_HOST_NS.load(WRel);
        let pre0 = WIN_PRE_NS.load(WRel);
        let moe0 = WIN_MOE_NS.load(WRel);
        let qsa0 = WIN_QSA_NS.load(WRel);
        let npos = tokens.len();
        let cfg = &self.cfg;
        let hc = cfg.hc;
        let n_embd = cfg.n_embd;
        let hclr = cfg.hc_lr;
        let hce = n_embd * hc;
        let inv = 1.0 / hc as f32;
        let ws = self.hcws.as_ref().ok_or_else(|| anyhow::anyhow!("no hcws"))?;
        let ww = self.winws.as_ref().ok_or_else(|| anyhow::anyhow!("no winws"))?;
        let cu_arc = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?.clone();
        let cu = &*cu_arc;
        let wevs = if wtime { Self::wev_pool(cu) } else { Vec::new() };
        let wev_m1 = std::cell::Cell::new(0u64);
        let wev_m2 = std::cell::Cell::new(0u64);
        let wev_m3 = std::cell::Cell::new(0u64);
        let wmark = |idx: usize| {
            if wtime && idx < wevs.len() && !wevs[idx].is_null() {
                cu.evt_mark(wevs[idx]);
            }
        };
        let pos0 = st.pos;
        let winddevres_session = std::env::var_os("TENSORHIVE_Q4_WINDEVRES").is_some()
            && self.devres.is_some()
            && self.expws.is_some();
        let winddevres_minpos: usize = std::env::var("TENSORHIVE_Q4_WINDEVRES_MINPOS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if winddevres_session {
            // Window boundaries are stream-drained by the logits download, so
            // this is the safe point to fold watcher admissions into the
            // device residency mirror before the next window resolves routes.
            self.devres_mirror_update();
            self.devres_watcher_spawn();
        }
        // embedding prolog: all streams re-anchored per position, one upload
        let embd_t = self.w.t("token_embd.weight")?;
        let mut res_host = vec![0f32; npos * hce];
        for (p, &tok) in tokens.iter().enumerate() {
            let mut emb = vec![0f32; n_embd];
            self.w.row_f32(embd_t, tok as usize, &mut emb)?;
            for s in 0..hc {
                res_host[p * hce + s * n_embd..p * hce + (s + 1) * n_embd].copy_from_slice(&emb);
            }
        }
        let res_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(res_host.as_ptr() as *const u8, res_host.len() * 4)
        };
        if !cu.upload_bytes_raw(ww.res_w.ptr(), res_bytes) {
            anyhow::bail!("win res upload failed");
        }
        let (ev0, ev1) = if wtime { (cu.evt_new(), cu.evt_new()) } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
        if !ev0.is_null() { cu.evt_mark(ev0); }
        let session_start = st.tokens.is_empty();
        st.tokens.extend_from_slice(tokens);
        let nexp_logits = cfg.n_expert + 1;
        let mut all_logits: Vec<Vec<f32>> = Vec::new();
        let mut dbg_first = true;

        for l in 0..cfg.n_layer {
            wmark(l);
            if l == 0 {
                self.prewarm_tick();
            }
            if cfg.ple_layer == Some(l) {
                // Device mode is enabled only after an explicit post-prefill
                // reseed (spec decode). That keeps prefill on the historical
                // host path while decode windows use exactly the same chain
                // numerics as sequential production decode. Host mode remains
                // the fallback when device PLE is unavailable.
                let use_devple = self.pledev.is_some()
                    && st.ple_dev_seeded
                    && st.ple_dev_steps >= st.ple_host_steps;
                for p in 0..npos {
                    // rebuild (not plain truncate): truncate() cannot restore
                    // already-dropped tokens, so rebuild the exact prefix
                    // sequential processing would see from the window slice
                    st.tokens.truncate(pos0);
                    st.tokens.extend_from_slice(&tokens[..p + 1]);
                    if use_devple {
                        let pd = self.pledev.as_ref().unwrap();
                        self.ple_stage_emb_at(st, p)?;
                        let rowoff = p * hce * 4;
                        let rowp = unsafe { (ww.res_w.ptr() as *mut u8).add(rowoff) };
                        if !cu.copy_d2d(ws.res.ptr(), rowp as *const std::ffi::c_void, hce * 4) {
                            anyhow::bail!("win ple res copy-in failed");
                        }
                        let embd_in = cfg.ple_head_dim * cfg.ple_heads;
                        if self.ple_dev_chain_at(Self::PLE_STAGE_OFF + p * embd_in * 4).is_none() {
                            anyhow::bail!("win ple dev chain failed");
                        }
                        if !cu.copy_d2d(rowp as *mut std::ffi::c_void, ws.res.ptr() as *const std::ffi::c_void, hce * 4) {
                            anyhow::bail!("win ple res copy-out failed");
                        }
                        if p + 1 < npos {
                            if let Some(psnap) = self.specsnap_ple.as_ref() {
                                let floats = hce * pd.hist;
                                let dst = unsafe { (psnap.ptr() as *mut u8).add(p * floats * 4) as *mut std::ffi::c_void };
                                if !cu.copy_d2d(dst, pd.convst.ptr() as *const std::ffi::c_void, floats * 4) {
                                    anyhow::bail!("win ple conv snapshot failed");
                                }
                            }
                        }
                        st.ple_dev_steps += 1;
                    } else {
                        // speculative rollback: the PLE conv state right BEFORE
                        // position p is stepped is the state of prefix p — keep
                        // one slot per position, consumed by spec_rollback
                        if p > 0 && p < npos {
                            if st.ple_snap.len() < npos {
                                st.ple_snap.resize(npos, Vec::new());
                                st.ple_snap_steps.resize(npos, 0);
                            }
                            st.ple_snap[p] = st.ple_conv.clone();
                            st.ple_snap_steps[p] = st.ple_host_steps;
                        }
                        if !cu.sync_dev() {
                            anyhow::bail!("win sync before ple");
                        }
                        let mut rh = vec![0f32; n_embd * hc];
                        {
                            let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                            if !cu.download_pin(srcp, rh.as_mut_ptr(), hce) {
                                anyhow::bail!("win res download for ple");
                            }
                        }
                        self.ple_step(st, l, &mut rh)?;
                        let upb: &[u8] = unsafe {
                            std::slice::from_raw_parts(rh.as_ptr() as *const u8, rh.len() * 4)
                        };
                        {
                            let dstp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                            if !cu.upload_bytes_raw(dstp, upb) {
                                anyhow::bail!("win res upload after ple");
                            }
                        }
                    }
                }
            }
            let nogdn = std::env::var_os("TENSORHIVE_Q4_WINNOGDN").is_some();
            let qsa_win_fast = !cfg.recurrent[l]
                && self.qsadev.get(l).and_then(|q| q.as_ref()).is_some()
                && pos0 + npos <= self.qsa_cap();
            let win_legacy = (cfg.recurrent[l] && nogdn) || (!cfg.recurrent[l] && !qsa_win_fast);
            let dbg = dbg_first;
            if dbg { dbg_first = false; }
            let __tproj = std::time::Instant::now();
            if win_legacy {
                // ---------- QSA layer: per-position fallback ----------
                let __tqsa = std::time::Instant::now();
                for p in 0..npos {
                    let pos = pos0 + p;
                    // copy res slice into the single-pos workspace
                    {
                        let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                        let mut a_s = srcp;
                        let mut a_d = ws.res.ptr();
                        let mut a_n = hce as i64;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_s),
                            crate::cuda::Cuda::arg_ptr(&mut a_d),
                            crate::cuda::Cuda::arg_i64(&mut a_n),
                        ];
                        if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win qsa res copy-in failed l{l}");
                        }
                    }
                    // publish pos
                    {
                        let mut a_p = ws.posd.ptr();
                        let mut a_v = pos as i32;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_p),
                            crate::cuda::Cuda::arg_i32(&mut a_v),
                        ];
                        if !cu.launch("pos_set", 1, 1, 0, &mut args) {
                            anyhow::bail!("win pos publish failed");
                        }
                    }
                    if cfg.recurrent[l] {
                        if self.gdn_merged_tail(l, false).is_none() {
                            anyhow::bail!("win gdn fallback chain failed l{l}");
                        }
                    } else if self.qsa_attn_tail(l).is_none() {
                        anyhow::bail!("win qsa attn chain failed l{l}");
                    }
                    let qsa_fast_cap = self.qsa_cap();
                    let qsa_fast = cfg.recurrent[l] || (pos + 1 <= qsa_fast_cap
                        && self.qsadev.get(l).and_then(|q| q.as_ref()).is_some());
                    if !qsa_fast {
                        if st.kv_len[l] == 0 && pos > 0 {
                            if let Some(qd) = self.qsadev.get(l).and_then(|q| q.as_ref()) {
                                self.qsa_reconstruct_host(st, l, qd, cu, pos)?;
                            }
                        }
                        if !cu.sync_dev() {
                            anyhow::bail!("win qsa sync l{l}");
                        }
                        let layout = self.qsa_proj_layout(l).ok_or_else(|| anyhow::anyhow!("qsa layout"))?;
                        let total: usize = layout.iter().sum();
                        let mut slab = vec![0f32; total];
                        if !cu.download_pin(ws.proj.ptr(), slab.as_mut_ptr(), total) {
                            if !cu.download(&ws.proj, &mut slab) {
                                anyhow::bail!("win qsa slab download");
                            }
                        }
                        let (rq, rk, rv, riq, rik) = (layout[0], layout[1], layout[2], layout[3], layout[4]);
                        let q_full = slab[..rq].to_vec();
                        let k_cur = slab[rq..rq + rk].to_vec();
                        let v_cur = slab[rq + rk..rq + rk + rv].to_vec();
                        let q_idx = slab[rq + rk + rv..rq + rk + rv + riq].to_vec();
                        let k_idx = slab[rq + rk + rv + riq..].to_vec();
                        let attn_out = self.qsa_core(st, l, q_full, k_cur, v_cur, q_idx, k_idx, pos)?;
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(attn_out.as_ptr() as *const u8, attn_out.len() * 4)
                        };
                        if !cu.upload_bytes(&ws.proj, bytes) {
                            anyhow::bail!("win attnout upload l{l}");
                        }
                    }
                    if !cfg.recurrent[l] && self.qsa_outproj_combine_tail(l, false).is_none() {
                        anyhow::bail!("win qsa combine chain failed l{l}");
                    }
                    // MoE tail: router was launched inside the combine tail
                    // writing ws.proj2 — resolve per position through the
                    // single-pos workspace, combine into ws.res, copy back.
                    if !cu.sync_dev() {
                        anyhow::bail!("win qsa router sync l{l}");
                    }
                    let mut logits_buf = vec![0f32; nexp_logits];
                    if !ws.pin.is_null() && nexp_logits <= ws.pin_floats {
                        let pp = unsafe { (ws.pin as *const u8)
                            .add(Self::logit_slot_byte_off(ws.pin_floats, l)) as *const f32 };
                        unsafe {
                            std::ptr::copy_nonoverlapping(pp, logits_buf.as_mut_ptr(), nexp_logits);
                        }
                    } else if !cu.download(&ws.proj2, &mut logits_buf) {
                        anyhow::bail!("win qsa logits download l{l}");
                    }
                    let gate_logit = logits_buf[cfg.n_expert];
                    let mut router: Vec<f32> = logits_buf[..cfg.n_expert].to_vec();
                    softmax(&mut router);
                    let k = cfg.n_expert_used.min(cfg.n_expert);
                    let mut order: Vec<usize> = (0..router.len()).collect();
                    order.sort_by(|&a, &b| router[b].partial_cmp(&router[a]).unwrap_or(std::cmp::Ordering::Equal));
                    order.truncate(k);
                    if std::env::var_os("TENSORHIVE_Q4_WROUTE").is_some() {
                        eprintln!("[wroute] l{} w{} p{} pos{} ord {:?}", l, pos0, p, pos, order);
                    }
                    let wsum: f32 = order.iter().map(|&e| router[e]).sum();
                    let renorm = if wsum > 0.0 { wsum } else { 1.0 };
                    let dev = self.moe_gpu_multi_devin(&ws.mixed, gate_logit, l, &order, &router, renorm, p, None)?;
                    if dev.is_none() {
                        anyhow::bail!("win qsa moe incomplete l{l} p{p}");
                    }
                    let ews = self.expws.as_ref().ok_or_else(|| anyhow::anyhow!("no expws"))?;
                    if !Self::combine_launch(ws, cu, &ews.ff, n_embd, hc, hclr, inv) {
                        anyhow::bail!("win qsa ffn combine l{l}");
                    }
                    if !cu.sync_dev() {
                        anyhow::bail!("win qsa combine sync l{l}");
                    }
                    {
                        let dstp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                        let mut a_s = ws.res.ptr();
                        let mut a_d = dstp;
                        let mut a_n = hce as i64;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_s),
                            crate::cuda::Cuda::arg_ptr(&mut a_d),
                            crate::cuda::Cuda::arg_i64(&mut a_n),
                        ];
                        if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win qsa res copy-out failed l{l}");
                        }
                    }
                }
                WIN_QSA_NS.fetch_add(__tqsa.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            } else {
                if cfg.recurrent[l] {
                if session_start {
                    if let Some(gd) = self.gdndev.get(l).and_then(|g| g.as_ref()) {
                        let conv_chz = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
                        if Self::gdn_dev_zero(cu, gd, conv_chz, dc_const(cfg), cfg.ssm_dt_rank, cfg.ssm_d_state).is_none() {
                            anyhow::bail!("win dev zero failed");
                        }
                    }
                }
                let __thc = std::time::Instant::now();
                if self.hc_chain_win(ww, l, false,
                        &format!("blk.{l}.hc_attn_down_inject.weight"),
                        &format!("blk.{l}.hc_attn_up.weight"), npos).is_none() {
                    anyhow::bail!("win hc attn chain failed l{l}");
                }
                if let (Some(tapbuf), Some(tap_slot)) = (self.dflash_taps.as_ref(), match l {
                    20 => Some(0usize),
                    24 => Some(1usize),
                    28 => Some(2usize),
                    32 => Some(3usize),
                    36 => Some(4usize),
                    _ => None,
                }) {
                    let mut a_s = ww.mixed_w.ptr();
                    let mut a_d = tapbuf.ptr();
                    let mut a_e = n_embd as i32;
                    let mut a_hc = hc as i32;
                    let mut a_np = npos as i32;
                    let mut a_ts = tap_slot as i32;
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
                    let total = npos * n_embd;
                    if !cu.launch("tapcopy", ((total + 255) / 256) as u32, 256, 0, &mut args) {
                        anyhow::bail!("win dflash tapcopy failed l{l}");
                    }
                }
                WIN_HC_NS.fetch_add(__thc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if dbg { Self::windbg_slab(cu, ww.mixed_w.ptr(), npos, 2048, 2048, "mixed_attn", l); }
                let gd = self.gdndev.get(l).and_then(|g| g.as_ref())
                    .ok_or_else(|| anyhow::anyhow!("no gdndev l{l}"))?;
                let hd = cfg.ssm_d_state;
                let nkh = cfg.ssm_n_group;
                let nvh = cfg.ssm_dt_rank;
                let key_dim = hd * nkh;
                let val_dim = hd * nvh;
                let conv_ch = key_dim * 2 + val_dim;
                // quantize mixed_w [npos][embd] contiguous -> q8 flat scratch
                if !cu.quantize_q8_batch_to(&ww.mixed_w, npos, n_embd, ww.q8v_w.ptr(), ww.q8s_w.ptr()) {
                    anyhow::bail!("win quantize qkv failed l{l}");
                }
                if dbg { Self::windbg_q8(cu, ww.q8v_w.ptr(), ww.q8s_w.ptr(), 2048, "Wq8p0"); }
                let qn = format!("blk.{l}.attn_qkv_gate.weight");
                let bn = format!("blk.{l}.ssm_beta_alpha.weight");
                let qt = self.w.t(&qn)?;
                let bt = self.w.t(&bn)?;
                let qb = self.w.g.tensor_bytes(qt)?;
                let bb = self.w.g.tensor_bytes(bt)?;
                let q_cols = qt.dims[0] as usize;
                let q_rows: usize = qt.dims[1..].iter().product::<u64>() as usize;
                let b_rows: usize = bt.dims[1..].iter().product::<u64>() as usize;
                if qt.dtype != crate::quant::GGML_TYPE_Q8_0 || bt.dtype != crate::quant::GGML_TYPE_Q8_0 {
                    anyhow::bail!("win qkv dtype unsupported l{l}");
                }
                let qwptr = cu.quant_weight_ptr(&qn, q_rows, q_cols, qt.dtype, qb)
                    .ok_or_else(|| anyhow::anyhow!("qkv wptr"))?;
                let bwptr = cu.quant_weight_ptr(&bn, b_rows, q_cols, bt.dtype, bb)
                    .ok_or_else(|| anyhow::anyhow!("ba wptr"))?;
                let rb_q = crate::quant::nbytes(qt.dtype, q_cols)?;
                {
                    let mut a_w1 = qwptr;
                    let mut a_w2 = bwptr;
                    let mut a_q = ww.q8v_w.ptr();
                    let mut a_qd = ww.q8s_w.ptr();
                    let mut a_y1 = ww.proj_w.ptr();
                    let mut a_y2 = ww.proj2_w.ptr();
                    let mut a_r1 = q_rows as i32;
                    let mut a_r2 = b_rows as i32;
                    let mut a_c = q_cols as i32;
                    let mut a_rb = rb_q as i32;
                    let mut a_nb = (rb_q / 34) as i32;
                    let mut a_npos = npos as i32;
                    let mut a_aps = q_cols as i64;
                    let mut a_dps = (q_cols / 32) as i64;
                    let mut a_y1s = 16384i64;
                    let mut a_y2s = 1024i64;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_w1),
                        crate::cuda::Cuda::arg_ptr(&mut a_w2),
                        crate::cuda::Cuda::arg_ptr(&mut a_q),
                        crate::cuda::Cuda::arg_ptr(&mut a_qd),
                        crate::cuda::Cuda::arg_ptr(&mut a_y1),
                        crate::cuda::Cuda::arg_ptr(&mut a_y2),
                        crate::cuda::Cuda::arg_i32(&mut a_r1),
                        crate::cuda::Cuda::arg_i32(&mut a_r2),
                        crate::cuda::Cuda::arg_i32(&mut a_c),
                        crate::cuda::Cuda::arg_i32(&mut a_rb),
                        crate::cuda::Cuda::arg_i32(&mut a_nb),
                        crate::cuda::Cuda::arg_i32(&mut a_npos),
                        crate::cuda::Cuda::arg_i64(&mut a_aps),
                        crate::cuda::Cuda::arg_i64(&mut a_dps),
                        crate::cuda::Cuda::arg_i64(&mut a_y1s),
                        crate::cuda::Cuda::arg_i64(&mut a_y2s),
                    ];
                    if !cu.launch("gemv2_q8_0_q8_win", (q_rows + b_rows) as u32, 128, 0, &mut args) {
                        anyhow::bail!("win qkv gemv failed l{l}");
                    }
                }
                if dbg {
                    Self::windbg_slab(cu, ww.proj_w.ptr(), npos, 16384, 12288, "projqkv", l);
                    Self::windbg_slab(cu, ww.proj2_w.ptr(), npos, 1024, 64, "betaalpha", l);
                }
                // conv batched + separate hist update (same-stream ordering)
                {
                    let mut a_x = ww.proj_w.ptr();
                    let mut a_w = gd.convw.ptr();
                    let mut a_h = gd.hist.ptr();
                    let mut a_o = ww.convout_w.ptr();
                    let mut a_c = conv_ch as i32;
                    let mut a_npos = npos as i32;
                    let mut a_xs = 16384i32;
                    let mut a_os = 8192i32;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_x),
                        crate::cuda::Cuda::arg_ptr(&mut a_w),
                        crate::cuda::Cuda::arg_ptr(&mut a_h),
                        crate::cuda::Cuda::arg_ptr(&mut a_o),
                        crate::cuda::Cuda::arg_i32(&mut a_c),
                        crate::cuda::Cuda::arg_i32(&mut a_npos),
                        crate::cuda::Cuda::arg_i32(&mut a_xs),
                        crate::cuda::Cuda::arg_i32(&mut a_os),
                    ];
                    let grid = ((conv_ch * npos + 255) / 256) as u32;
                    if !cu.launch("gdn_conv_win", grid, 256, 0, &mut args) {
                        anyhow::bail!("win conv failed l{l}");
                    }
                    let mut a2_x = ww.proj_w.ptr();
                    let mut a2_h = gd.hist.ptr();
                    let mut a2_c = conv_ch as i32;
                    let mut a2_npos = npos as i32;
                    let mut a2_xs = 16384i32;
                    let snap_on = npos <= self.specsnap_cap
                        && self.specsnap_hist.get(l).and_then(|b| b.as_ref()).is_some();
                    let mut a2_hs = if snap_on {
                        self.specsnap_hist[l].as_ref().unwrap().ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    let mut a2_hss = (conv_ch * (dc_const(cfg) - 1)) as i32;
                    let mut args2 = [
                        crate::cuda::Cuda::arg_ptr(&mut a2_x),
                        crate::cuda::Cuda::arg_ptr(&mut a2_h),
                        crate::cuda::Cuda::arg_i32(&mut a2_c),
                        crate::cuda::Cuda::arg_i32(&mut a2_npos),
                        crate::cuda::Cuda::arg_i32(&mut a2_xs),
                        crate::cuda::Cuda::arg_ptr(&mut a2_hs),
                        crate::cuda::Cuda::arg_i32(&mut a2_hss),
                    ];
                    if !cu.launch("gdn_conv_histupd", ((conv_ch + 255) / 256) as u32, 256, 0, &mut args2) {
                        anyhow::bail!("win histupd failed l{l}");
                    }
                }
                if dbg { Self::windbg_slab(cu, ww.convout_w.ptr(), npos, 8192, 8192, "convout", l); }
                // fused multi-step recurrence
                {
                    let zptr = unsafe { (ww.proj_w.ptr() as *mut u8).add(conv_ch * 4) as *mut std::ffi::c_void };
                    let mut a_c = ww.convout_w.ptr();
                    let mut a_z = zptr;
                    let mut a_ba = ww.proj2_w.ptr();
                    let mut a_dt = gd.dt.ptr();
                    let mut a_a = gd.aa.ptr();
                    let mut a_g = gd.gamma.ptr();
                    let mut a_s = gd.state.ptr();
                    let mut a_o = ww.recout_w.ptr();
                    let mut a_nkh = nkh as i32;
                    let mut a_eps = cfg.eps;
                    let mut a_npos = npos as i32;
                    let mut a_cs = 8192i32;
                    let mut a_zs = 16384i32;
                    let mut a_bas = 1024i32;
                    let mut a_os = 4096i32;
                    let snap_rec = npos <= self.specsnap_cap
                        && self.specsnap_state.get(l).and_then(|b| b.as_ref()).is_some();
                    let mut a_sn = if snap_rec {
                        self.specsnap_state[l].as_ref().unwrap().ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    let mut a_sns = (nvh * hd * hd) as i32;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_c),
                        crate::cuda::Cuda::arg_ptr(&mut a_z),
                        crate::cuda::Cuda::arg_ptr(&mut a_ba),
                        crate::cuda::Cuda::arg_ptr(&mut a_dt),
                        crate::cuda::Cuda::arg_ptr(&mut a_a),
                        crate::cuda::Cuda::arg_ptr(&mut a_g),
                        crate::cuda::Cuda::arg_ptr(&mut a_s),
                        crate::cuda::Cuda::arg_ptr(&mut a_o),
                        crate::cuda::Cuda::arg_i32(&mut a_nkh),
                        crate::cuda::Cuda::arg_f32(&mut a_eps),
                        crate::cuda::Cuda::arg_i32(&mut a_npos),
                        crate::cuda::Cuda::arg_i32(&mut a_cs),
                        crate::cuda::Cuda::arg_i32(&mut a_zs),
                        crate::cuda::Cuda::arg_i32(&mut a_bas),
                        crate::cuda::Cuda::arg_i32(&mut a_os),
                        crate::cuda::Cuda::arg_ptr(&mut a_sn),
                        crate::cuda::Cuda::arg_i32(&mut a_sns),
                    ];
                    if !cu.launch("gdn_rec_multi", nvh as u32, 1024, 0, &mut args) {
                        anyhow::bail!("win rec failed l{l}");
                    }
                }
                if dbg { Self::windbg_slab(cu, ww.recout_w.ptr(), npos, 4096, 4096, "recout", l); }
                // ssm_out + fused combine into res_w
                if !cu.quantize_q8_batch_to(&ww.recout_w, npos, 4096, ww.q8v_w.ptr(), ww.q8s_w.ptr()) {
                    anyhow::bail!("win quantize ssm failed l{l}");
                }
                let sn = format!("blk.{l}.ssm_out.weight");
                let st2 = self.w.t(&sn)?;
                let sb = self.w.g.tensor_bytes(st2)?;
                let s_cols = st2.dims[0] as usize;
                let s_rows: usize = st2.dims[1..].iter().product::<u64>() as usize;
                if st2.dtype != crate::quant::GGML_TYPE_Q8_0 || s_rows != n_embd {
                    anyhow::bail!("win ssm dtype unsupported l{l}");
                }
                let swptr = cu.quant_weight_ptr(&sn, s_rows, s_cols, st2.dtype, sb)
                    .ok_or_else(|| anyhow::anyhow!("ssm wptr"))?;
                let rb_s = crate::quant::nbytes(st2.dtype, s_cols)?;
                {
                    let inj = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add(hclr * 4) as *mut std::ffi::c_void };
                    let mut a_w = swptr;
                    let mut a_q = ww.q8v_w.ptr();
                    let mut a_qd = ww.q8s_w.ptr();
                    let mut a_y = ww.attnout_w.ptr();
                    let mut a_r = ww.res_w.ptr();
                    let mut a_i = inj;
                    let mut a_rows = s_rows as i32;
                    let mut a_cols = s_cols as i32;
                    let mut a_rb = rb_s as i32;
                    let mut a_nb = (rb_s / 34) as i32;
                    let mut a_e = n_embd as i32;
                    let mut a_hc = hc as i32;
                    let mut a_inv = inv;
                    let mut a_npos = npos as i32;
                    let mut a_aps = s_cols as i64;
                    let mut a_dps = (s_cols / 32) as i64;
                    let mut a_ys = n_embd as i64;
                    let mut a_rs = hce as i64;
                    let mut a_is = 264i64;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_w),
                        crate::cuda::Cuda::arg_ptr(&mut a_q),
                        crate::cuda::Cuda::arg_ptr(&mut a_qd),
                        crate::cuda::Cuda::arg_ptr(&mut a_y),
                        crate::cuda::Cuda::arg_ptr(&mut a_r),
                        crate::cuda::Cuda::arg_ptr(&mut a_i),
                        crate::cuda::Cuda::arg_i32(&mut a_rows),
                        crate::cuda::Cuda::arg_i32(&mut a_cols),
                        crate::cuda::Cuda::arg_i32(&mut a_rb),
                        crate::cuda::Cuda::arg_i32(&mut a_nb),
                        crate::cuda::Cuda::arg_i32(&mut a_e),
                        crate::cuda::Cuda::arg_i32(&mut a_hc),
                        crate::cuda::Cuda::arg_f32(&mut a_inv),
                        crate::cuda::Cuda::arg_i32(&mut a_npos),
                        crate::cuda::Cuda::arg_i64(&mut a_aps),
                        crate::cuda::Cuda::arg_i64(&mut a_dps),
                        crate::cuda::Cuda::arg_i64(&mut a_ys),
                        crate::cuda::Cuda::arg_i64(&mut a_rs),
                        crate::cuda::Cuda::arg_i64(&mut a_is),
                    ];
                    if !cu.launch("gemv_q8_0_q8_combine_win", s_rows as u32, 128, 0, &mut args) {
                        anyhow::bail!("win ssm combine failed l{l}");
                    }
                }
                if dbg { Self::windbg_slab(cu, ww.res_w.ptr(), npos, hce, hce, "res_postattn", l); }
                } else {
                // ---------- QSA layer: windowed attention-side ----------
                // Per-position attention chains launched back-to-back with no
                // host roundtrips: stream ordering makes position p's kv writes
                // visible to position p+1 naturally. Each chain ends after the
                // attention output is combined into ws.res; the post-attention
                // residual goes back into its res_w slot and the shared batched
                // tail (ffn hc chain, router, union MoE) takes over — identical
                // layer-end state to what the per-position fallback produced.
                let __tqsa = std::time::Instant::now();
                // Batched amortized attention-side: projections read once per
                // window instead of per position. Default-on: bitwise-validated
                // (0/48 random-draft rollback) and ABBA-proven win; kill-switch
                // TENSORHIVE_Q4_NOQSAWINB=1 restores per-position chains.
                let qsawinb = std::env::var_os("TENSORHIVE_Q4_NOQSAWINB").is_none()
                    && self.qsa_win_batched_attn(ww, l, pos0, npos).is_some();
                if !qsawinb {
                for p in 0..npos {
                    let pos = pos0 + p;
                    {
                        let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                        let mut a_s = srcp;
                        let mut a_d = ws.res.ptr();
                        let mut a_n = hce as i64;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_s),
                            crate::cuda::Cuda::arg_ptr(&mut a_d),
                            crate::cuda::Cuda::arg_i64(&mut a_n),
                        ];
                        if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win qsa res copy-in failed l{l}");
                        }
                    }
                    {
                        let mut a_p = ws.posd.ptr();
                        let mut a_v = pos as i32;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_p),
                            crate::cuda::Cuda::arg_i32(&mut a_v),
                        ];
                        if !cu.launch("pos_set", 1, 1, 0, &mut args) {
                            anyhow::bail!("win pos publish failed");
                        }
                    }
                    if self.qsa_attn_tail(l).is_none() {
                        anyhow::bail!("win qsa attn chain failed l{l}");
                    }
                    if self.qsa_attnout_combine_win(l).is_none() {
                        anyhow::bail!("win qsa outproj combine failed l{l}");
                    }
                    {
                        let dstp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                        let mut a_s = ws.res.ptr();
                        let mut a_d = dstp;
                        let mut a_n = hce as i64;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_s),
                            crate::cuda::Cuda::arg_ptr(&mut a_d),
                            crate::cuda::Cuda::arg_i64(&mut a_n),
                        ];
                        if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win qsa res copy-out failed l{l}");
                        }
                    }
                }
                }
                WIN_QSA_NS.fetch_add(__tqsa.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                // ffn hc chain windowed
                if self.hc_chain_win(ww, l, true,
                        &format!("blk.{l}.hc_ffn_down_inject.weight"),
                        &format!("blk.{l}.hc_ffn_up.weight"), npos).is_none() {
                    anyhow::bail!("win hc ffn chain failed l{l}");
                }
                if dbg { Self::windbg_slab(cu, ww.mixed_w.ptr(), npos, 2048, 2048, "mixed_ffn", l); }
                WIN_PROJ_NS.fetch_add(__tproj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                wmark(64 + l);
                wev_m1.set(wev_m1.get() | (1u64 << l));
                let __trout = std::time::Instant::now();
                // router gemvs per position (F32, tiny) into router_w slices
                let rn = format!("blk.{l}.ffn_gate_inp.weight");
                let rt = self.w.t(&rn)?;
                let rb2 = self.w.g.tensor_bytes(rt)?;
                let r_cols = rt.dims[0] as usize;
                let r_rows: usize = rt.dims[1..].iter().product::<u64>() as usize;
                let gn = format!("blk.{l}.ffn_gate_inp_shexp.weight");
                let gt = self.w.t(&gn)?;
                let gb = self.w.g.tensor_bytes(gt)?;
                let rwptr = cu.quant_weight_ptr(&rn, r_rows, r_cols, rt.dtype, rb2)
                    .ok_or_else(|| anyhow::anyhow!("router wptr"))?;
                let gwptr = cu.quant_weight_ptr(&gn, 1, r_cols, gt.dtype, gb)
                    .ok_or_else(|| anyhow::anyhow!("shexp wptr"))?;
                let rslot = 1024usize;
                for p in 0..npos {
                    let xp = unsafe { (ww.mixed_w.ptr() as *mut u8).add(p * n_embd * 4) as *mut std::ffi::c_void };
                    let lout = unsafe { (ww.router_w.ptr() as *mut u8).add(p * rslot * 4) as *mut std::ffi::c_void };
                    let yout = unsafe { (lout as *mut u8).add(r_rows * 4) as *mut std::ffi::c_void };
                    let merged = cu.gemv2_f32_ptr(rwptr, gwptr, xp, lout, yout, r_rows, 1, r_cols, r_cols * 4);
                    if !merged {
                        if !cu.gemv_dev_raw_float_ptr(rwptr, r_rows, r_cols, rt.dtype, xp, lout)
                            || !cu.gemv_dev_raw_float_ptr(gwptr, 1, r_cols, gt.dtype, xp, yout) {
                            anyhow::bail!("win router gemv failed l{l} p{p}");
                        }
                    }
                }
                WIN_ROUT_NS.fetch_add(__trout.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                wmark(128 + l);
                wev_m2.set(wev_m2.get() | (1u64 << l));
                let winddevres = winddevres_session
                    && pos0 >= winddevres_minpos
                    && self.devres_ready(l)
                    && self.expert_mats(l).is_some();
                if winddevres {
                    if std::env::var_os("TENSORHIVE_Q4_WINDEVRES_DBG").is_some() {
                        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("[winddevres] engaged l{l} npos{npos} pos{pos0}");
                        }
                    }
                    let __tmoe = std::time::Instant::now();
                    let ews = self.expws.as_ref().ok_or_else(|| anyhow::anyhow!("no expws"))?;
                    let dr = self.devres.as_ref().ok_or_else(|| anyhow::anyhow!("no devres"))?;
                    let m = self.expert_mats(l).ok_or_else(|| anyhow::anyhow!("no expert mats"))?;
                    let mix = m.0.0 != m.1.0;
                    let tab_ptr = unsafe { dr.tabs.ptr().add((l % 64) * 256) };
                    let windcheck = std::env::var_os("TENSORHIVE_Q4_WINDEVRES_CHECK").is_some();
                    let wkey = (l % 64) * 8 + (npos - 1).min(7);
                    let runseg = |eng: &Self| -> Option<()> {
                    for p in 0..npos {
                        // moe input: copy mixed slice into the single-pos workspace
                        {
                            let srcp = unsafe { (ww.mixed_w.ptr() as *mut u8).add(p * n_embd * 4) as *mut std::ffi::c_void };
                            let mut a_s = srcp;
                            let mut a_d = ws.mixed.ptr();
                            let mut a_n = n_embd as i64;
                            let mut args = [
                                crate::cuda::Cuda::arg_ptr(&mut a_s),
                                crate::cuda::Cuda::arg_ptr(&mut a_d),
                                crate::cuda::Cuda::arg_i64(&mut a_n),
                            ];
                            if !cu.launch("dcopy", ((n_embd + 255) / 256) as u32, 256, 0, &mut args) {
                                eprintln!("win mixed copy failed l{l}");
                                return None;
                            }
                        }
                        let logits_ptr = unsafe { (ww.router_w.ptr() as *mut u8).add(p * rslot * 4) as *mut std::ffi::c_void };
                        if eng.expert_chain_devres_win_res(l, pos0 + p, mix, 9, logits_ptr).is_none() {
                            eprintln!("win devres resolution failed l{l} p{p}");
                            return None;
                        }
                        if std::env::var_os("TENSORHIVE_Q4_WINDEVRES_CHECK").is_some() {
                            // Diagnostic only: drain the stream and compare the
                            // device-published stable top-k/weights against the
                            // exact host routing computation for this row.
                            let _ = cu.sync_dev();
                            let mut row = vec![0f32; nexp_logits];
                            let rb: &mut [u8] = unsafe {
                                std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, nexp_logits * 4)
                            };
                            if cu.download_ptr(logits_ptr, rb) {
                                let gate_logit = row[cfg.n_expert];
                                let mut router: Vec<f32> = row[..cfg.n_expert].to_vec();
                                softmax(&mut router);
                                let mut order: Vec<usize> = (0..router.len()).collect();
                                order.sort_by(|&a, &b| router[b].partial_cmp(&router[a]).unwrap_or(std::cmp::Ordering::Equal));
                                order.truncate(cfg.n_expert_used.min(cfg.n_expert));
                                let wsum: f32 = order.iter().map(|&e| router[e]).sum();
                                let renorm = if wsum > 0.0 { wsum } else { 1.0 };
                                let slot = unsafe { (dr.pinring as *mut u8).add((l % 64) * 512) };
                                let mut bad = Vec::new();
                                for r in 0..order.len() {
                                    let did = unsafe { std::ptr::read_volatile(slot.add(320 + r * 4) as *const u32) } as usize;
                                    if did != order[r] { bad.push(format!("id{r}:h{}d{}", order[r], did)); }
                                    let hw = router[order[r]] / renorm;
                                    let dwb = unsafe { std::ptr::read_volatile(slot.add(352 + r * 4) as *const u32) };
                                    if hw.to_bits() != dwb {
                                        bad.push(format!("w{r}:h{:08x}d{:08x}", hw.to_bits(), dwb));
                                    }
                                }
                                let hsw = 1.0f32 / (1.0f32 + (-gate_logit).exp());
                                let dsw = unsafe { std::ptr::read_volatile(slot.add(352 + 8 * 4) as *const u32) };
                                if hsw.to_bits() != dsw {
                                    bad.push(format!("ws:h{:08x}d{:08x}", hsw.to_bits(), dsw));
                                }
                                static NBAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                                if !bad.is_empty() && NBAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                                    eprintln!("[windrescheck] l{l} p{p} pos{} BAD {}", pos0 + p, bad.join(" "));
                                } else if bad.is_empty() && l == 0 && p == 0 {
                                    eprintln!("[windrescheck] l0p0 PASS ord{:?}", order);
                                }
                            }
                        }
                        if eng.expert_chain_kernels(
                            std::ptr::null(), tab_ptr,
                            m.0, m.1, m.2, m.3, m.4, m.5,
                            9, cfg.ff_exp, n_embd, true, false,
                        ).is_none() {
                            eprintln!("win devres moe chain failed l{l} p{p}");
                            return None;
                        }
                        // combine: position-strided res/inj, out = ews.ff
                        {
                            let resp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                            let injp = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add((p * 264 + hclr) * 4) as *mut std::ffi::c_void };
                            let mut a_r = resp;
                            let mut a_o = ews.ff.ptr();
                            let mut a_i = injp;
                            let mut a_e = n_embd as i32;
                            let mut a_hc = hc as i32;
                            let mut a_inv = inv;
                            let mut args = [
                                crate::cuda::Cuda::arg_ptr(&mut a_r),
                                crate::cuda::Cuda::arg_ptr(&mut a_o),
                                crate::cuda::Cuda::arg_ptr(&mut a_i),
                                crate::cuda::Cuda::arg_i32(&mut a_e),
                                crate::cuda::Cuda::arg_i32(&mut a_hc),
                                crate::cuda::Cuda::arg_f32(&mut a_inv),
                            ];
                            if !cu.launch("hc_combine_dev", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                                eprintln!("win ffn combine failed l{l}");
                                return None;
                            }
                        }
                    }
                        Some(())
                    };
                    let ran = if windcheck {
                        runseg(self).is_some()
                    } else {
                        self.run_maybe_graphed(&self.windev_graphs, wkey, cu, runseg)
                    };
                    if !ran {
                        anyhow::bail!("win devres moe segment failed l{l}");
                    }
                    WIN_MOE_NS.fetch_add(__tmoe.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                } else {
                let __tsync = std::time::Instant::now();
                // one slab download for the whole window: async copy into the
                // pinned slab + user-mode stream-query spin replaces the
                // blocking device sync + blocking memcpy pair — identical wait
                // semantics, no kernel-mode roundtrips (WDDM)
                let mut rslab = vec![0f32; npos * rslot];
                let async_dl = ww.router_pin != 0 && cu.memcpy_async_dtoh(
                    ww.router_pin as *mut std::ffi::c_void,
                    ww.router_w.ptr() as *const std::ffi::c_void,
                    npos * rslot * 4,
                    cu.compute_stream(),
                );
                if async_dl {
                    loop {
                        match cu.query_stream_done() {
                            Some(true) => break,
                            Some(false) => std::hint::spin_loop(),
                            None => break,
                        }
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(ww.router_pin as *const f32, rslab.as_mut_ptr(), npos * rslot);
                    }
                } else {
                    if !cu.sync_dev() {
                        anyhow::bail!("win router sync l{l}");
                    }
                    if !cu.download_pin(ww.router_w.ptr(), rslab.as_mut_ptr(), npos * rslot) {
                        anyhow::bail!("win router download l{l}");
                    }
                }
                WIN_SYNC_NS.fetch_add(__tsync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let __thost = std::time::Instant::now();
                // routing decisions for ALL positions upfront — pure host
                // compute over the already-downloaded slab, byte-identical
                // to what the per-position loop computed before
                let ews = self.expws.as_ref().ok_or_else(|| anyhow::anyhow!("no expws"))?;
                let k = cfg.n_expert_used.min(cfg.n_expert);
                let mut routes: Vec<(f32, Vec<f32>, Vec<usize>, f32)> = Vec::with_capacity(npos);
                let mut union: Vec<usize> = Vec::new();
                let mut seen = vec![false; cfg.n_expert];
                for p in 0..npos {
                    let base = &rslab[p * rslot..p * rslot + nexp_logits];
                    let gate_logit = base[cfg.n_expert];
                    let mut router: Vec<f32> = base[..cfg.n_expert].to_vec();
                    softmax(&mut router);
                    let mut order: Vec<usize> = (0..router.len()).collect();
                    order.sort_by(|&a, &b| router[b].partial_cmp(&router[a]).unwrap_or(std::cmp::Ordering::Equal));
                    order.truncate(k);
                    if std::env::var_os("TENSORHIVE_Q4_WROUTE").is_some() {
                        eprintln!("[wroute] l{} w{} p{} pos{} ord {:?}", l, pos0, p, pos0 + p, order);
                    }
                    let wsum: f32 = order.iter().map(|&e| router[e]).sum();
                    let renorm = if wsum > 0.0 { wsum } else { 1.0 };
                    for &e in &order {
                        if !seen[e] {
                            seen[e] = true;
                            union.push(e);
                        }
                    }
                    routes.push((gate_logit, router, order, renorm));
                }
                WIN_HOST_NS.fetch_add(__thost.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let __tpre = std::time::Instant::now();
                // union resolution: one pass, one spin — replaces the
                // serialized per-position resolution windows
                if std::env::var_os("TENSORHIVE_Q4_NOUNION").is_none() {
                    self.prewarm_union(l, &union);
                }
                WIN_PRE_NS.fetch_add(__tpre.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let __tmoe = std::time::Instant::now();
                wmark(192 + l);
                wev_m3.set(wev_m3.get() | (1u64 << l));
                // position-parallel MoE: per-position tables, five folded
                // launches cover the whole window (TENSORHIVE_Q4_MOEWINB=1)
                let batched = (std::env::var_os("TENSORHIVE_Q4_NOMOEWINB").is_none()
                    && self.moe_win_pospar(ww, cu, l, &routes, npos))
                    // positions-batched MoE: one union-table chain covers the whole
                    // window — opt-in while validated (TENSORHIVE_Q4_WINBATCH=1)
                    || (std::env::var_os("TENSORHIVE_Q4_WINBATCH").is_some()
                    && std::env::var_os("TENSORHIVE_Q4_NOWINBATCH").is_none()
                    && self.moe_gpu_multi_win(ww, cu, l, &routes, &union, npos));
                for p in 0..npos {
                    if batched { break; }
                    let (gate_logit, router, order, renorm) = &routes[p];
                    // moe input: copy mixed slice into the single-pos workspace
                    {
                        let srcp = unsafe { (ww.mixed_w.ptr() as *mut u8).add(p * n_embd * 4) as *mut std::ffi::c_void };
                        let mut a_s = srcp;
                        let mut a_d = ws.mixed.ptr();
                        let mut a_n = n_embd as i64;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_s),
                            crate::cuda::Cuda::arg_ptr(&mut a_d),
                            crate::cuda::Cuda::arg_i64(&mut a_n),
                        ];
                        if !cu.launch("dcopy", ((n_embd + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win mixed copy failed l{l}");
                        }
                    }
                    let dev = self.moe_gpu_multi_devin(&ws.mixed, *gate_logit, l, order, router, *renorm, p, None)?;
                    if dev.is_none() {
                        anyhow::bail!("win moe incomplete l{l} p{p}");
                    }
                    // combine: position-strided res/inj, out = ews.ff
                    {
                        let resp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                        let injp = unsafe { (ww.lo_inj_w.ptr() as *mut u8).add((p * 264 + hclr) * 4) as *mut std::ffi::c_void };
                        let mut a_r = resp;
                        let mut a_o = ews.ff.ptr();
                        let mut a_i = injp;
                        let mut a_e = n_embd as i32;
                        let mut a_hc = hc as i32;
                        let mut a_inv = inv;
                        let mut args = [
                            crate::cuda::Cuda::arg_ptr(&mut a_r),
                            crate::cuda::Cuda::arg_ptr(&mut a_o),
                            crate::cuda::Cuda::arg_ptr(&mut a_i),
                            crate::cuda::Cuda::arg_i32(&mut a_e),
                            crate::cuda::Cuda::arg_i32(&mut a_hc),
                            crate::cuda::Cuda::arg_f32(&mut a_inv),
                        ];
                        if !cu.launch("hc_combine_dev", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                            anyhow::bail!("win ffn combine failed l{l}");
                        }
                    }
                    if std::env::var_os("TENSORHIVE_Q4_WINSYNC").is_some() && !cu.sync_dev() {
                        anyhow::bail!("win winsync failed l{l}");
                    }
                }
                WIN_MOE_NS.fetch_add(__tmoe.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        if !ev1.is_null() { cu.evt_mark(ev1); }
        // final logits: only the last position is consumed by the driver —
        // copy its res slice into the single-pos workspace and reuse the
        // production head chain verbatim.
        {
            let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add((npos - 1) * hce * 4) as *mut std::ffi::c_void };
            let mut a_s = srcp;
            let mut a_d = ws.res.ptr();
            let mut a_n = hce as i64;
            let mut args = [
                crate::cuda::Cuda::arg_ptr(&mut a_s),
                crate::cuda::Cuda::arg_ptr(&mut a_d),
                crate::cuda::Cuda::arg_i64(&mut a_n),
            ];
            if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                anyhow::bail!("win final res copy failed");
            }
        }
        // TENSORHIVE_Q4_WINHEADS: verification/drafting mode — every position's
        // hidden state gets its logits (speculative verification needs all rows).
        // v1: per-row replay through the single-row head chain (copy the row's
        // slab into ws.res), correct but unamortized — the windowed output-head
        // gemv (one 540MB read per window) is the production replacement.
        let winheads = std::env::var_os("TENSORHIVE_Q4_WINHEADS").is_some()
            || std::env::var_os("TENSORHIVE_Q4_SPEC").is_some()
            || std::env::var_os("TENSORHIVE_Q4_ORACLE").is_some();
        if winheads {
            // amortized windowed head: per-row pre-chain (norm/down/silu/up/gatemix,
            // ~2MB of weights) into a contiguous mixed slab, then ONE
            // gemv_q8_0_xf32_multi_w launch reading the 540MB output.weight once
            // for the whole window. kernel is bitwise-identical to v2_rb2 per row
            // (validated in xf32wvalid.cu at the full 248320x2048 shape), so the
            // logits bit-match the sequential per-row path it replaces.
            let mut amortized = false;
            'amort: {
                if std::env::var_os("TENSORHIVE_Q4_NOWINHEADMUL").is_some()
                    || std::env::var_os("TENSORHIVE_Q4_NORB2").is_some()
                {
                    break 'amort;
                }
                let ht = match self.w.t("output.weight") {
                    Ok(t) => t,
                    Err(_) => break 'amort,
                };
                if ht.dtype != quant::GGML_TYPE_Q8_0 {
                    break 'amort;
                }
                let h_cols = ht.dims[0] as usize;
                let h_rows: usize = ht.dims[1..].iter().product::<u64>() as usize;
                if h_cols != n_embd || h_rows % 2 != 0 || h_cols % 32 != 0 {
                    break 'amort;
                }
                let hb = match self.w.g.tensor_bytes(ht) {
                    Ok(b) => b,
                    Err(_) => break 'amort,
                };
                let hwptr = match cu.quant_weight_ptr("output.weight", h_rows, h_cols, ht.dtype, hb) {
                    Some(p) => p,
                    None => break 'amort,
                };
                let vocab = h_rows;
                // leak-once slabs: mixed [8][n_embd] f32, logits [8][vocab] f32
                static MIXSLAB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                static LOGSLAB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let mut mixp = MIXSLAB.load(std::sync::atomic::Ordering::Relaxed);
                if mixp == 0 {
                    let Some(p) = cu.alloc_raw(8 * n_embd * 4) else { break 'amort };
                    match MIXSLAB.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                        Ok(_) => mixp = p as usize,
                        Err(v) => mixp = v,
                    }
                }
                let mut logp = LOGSLAB.load(std::sync::atomic::Ordering::Relaxed);
                if logp == 0 {
                    let Some(p) = cu.alloc_raw(8 * vocab * 4) else { break 'amort };
                    match LOGSLAB.compare_exchange(0, p as usize, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                        Ok(_) => logp = p as usize,
                        Err(v) => logp = v,
                    }
                }
                if npos > 8 {
                    break 'amort;
                }
                // per-position: residual row -> ws.res, pre-chain -> ws.mixed,
                // then copy into the slab row. all stream-ordered, no syncs.
                for p in 0..npos {
                    let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                    let mut a_s = srcp;
                    let mut a_d = ws.res.ptr();
                    let mut a_n = hce as i64;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_s),
                        crate::cuda::Cuda::arg_ptr(&mut a_d),
                        crate::cuda::Cuda::arg_i64(&mut a_n),
                    ];
                    if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                        break 'amort;
                    }
                    if !self.head_pre_chain_kernels(ws, cu) {
                        break 'amort;
                    }
                    let dstp = (mixp + p * n_embd * 4) as *mut std::ffi::c_void;
                    let mut a_s2 = ws.mixed.ptr();
                    let mut a_d2 = dstp;
                    let mut a_n2 = n_embd as i64;
                    let mut args2 = [
                        crate::cuda::Cuda::arg_ptr(&mut a_s2),
                        crate::cuda::Cuda::arg_ptr(&mut a_d2),
                        crate::cuda::Cuda::arg_i64(&mut a_n2),
                    ];
                    if !cu.launch("dcopy", ((n_embd + 255) / 256) as u32, 256, 0, &mut args2) {
                        break 'amort;
                    }
                }
                // vocab projection in chunks of four positions: the fused
                // multi-position head kernel physically carries four accumulators
                // per output row pair. Two launches at width eight still amortize
                // the 540MB weight read 4x versus sequential decode.
                let row_bytes = (h_cols / 32) * 34;
                let nblocks = row_bytes / 34;
                let warps: u32 = 4;
                let grid = (((h_rows / 2) as u32) + warps - 1) / warps;
                let mut poff = 0usize;
                while poff < npos {
                    let pcnt = (npos - poff).min(4);
                    let mut a_w = hwptr;
                    let mut a_x = (mixp + poff * n_embd * 4) as *mut std::ffi::c_void;
                    let mut a_y = (logp + poff * vocab * 4) as *mut std::ffi::c_void;
                    let mut a_rows = h_rows as i32;
                    let mut a_cols = h_cols as i32;
                    let mut a_rb = row_bytes as i32;
                    let mut a_nb = nblocks as i32;
                    let mut a_np = pcnt as i32;
                    let mut a_xs = n_embd as i32;
                    let mut a_ys = vocab as i32;
                    let mut args = [
                        crate::cuda::Cuda::arg_ptr(&mut a_w),
                        crate::cuda::Cuda::arg_ptr(&mut a_x),
                        crate::cuda::Cuda::arg_ptr(&mut a_y),
                        crate::cuda::Cuda::arg_i32(&mut a_rows),
                        crate::cuda::Cuda::arg_i32(&mut a_cols),
                        crate::cuda::Cuda::arg_i32(&mut a_rb),
                        crate::cuda::Cuda::arg_i32(&mut a_nb),
                        crate::cuda::Cuda::arg_i32(&mut a_np),
                        crate::cuda::Cuda::arg_i32(&mut a_xs),
                        crate::cuda::Cuda::arg_i32(&mut a_ys),
                    ];
                    if !cu.launch("gemv_q8_0_xf32_multi_w", grid, warps * 32, 0, &mut args) {
                        break 'amort;
                    }
                    poff += pcnt;
                }
                if !cu.sync_dev() {
                    break 'amort;
                }
                // one slab download for the whole window, then split per position
                let mut slab = vec![0f32; npos * vocab];
                let sb: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(slab.as_mut_ptr() as *mut u8, npos * vocab * 4)
                };
                if !cu.download_ptr(logp as *mut std::ffi::c_void, sb) {
                    break 'amort;
                }
                for p in 0..npos {
                    all_logits.push(slab[p * vocab..(p + 1) * vocab].to_vec());
                }
                amortized = true;
            }
            if amortized {
                // logits for every position already pushed
            } else {
            for p in 0..npos {
                let srcp = unsafe { (ww.res_w.ptr() as *mut u8).add(p * hce * 4) as *mut std::ffi::c_void };
                let mut a_s = srcp;
                let mut a_d = ws.res.ptr();
                let mut a_n = hce as i64;
                let mut args = [
                    crate::cuda::Cuda::arg_ptr(&mut a_s),
                    crate::cuda::Cuda::arg_ptr(&mut a_d),
                    crate::cuda::Cuda::arg_i64(&mut a_n),
                ];
                if !cu.launch("dcopy", ((hce + 255) / 256) as u32, 256, 0, &mut args) {
                    anyhow::bail!("winheads res copy failed");
                }
                let lg = if let Some(l) = self.head_chain_gpu(ws, cu) {
                    l
                } else {
                    if !cu.sync_dev() {
                        anyhow::bail!("winheads sync");
                    }
                    let mut res_final = vec![0f32; n_embd * hc];
                    if !cu.download(&ws.res, &mut res_final) {
                        anyhow::bail!("winheads res download");
                    }
                    let mixed = self.hc_mix_head(&res_final)?;
                    self.w.matvec("output.weight", &mixed)?
                };
                all_logits.push(lg);
            }
            }
        } else {
            let logits = if let Some(lg) = self.head_chain_gpu(ws, cu) {
                lg
            } else {
                if !cu.sync_dev() {
                    anyhow::bail!("win final sync");
                }
                let mut res_final = vec![0f32; n_embd * hc];
                if !cu.download(&ws.res, &mut res_final) {
                    anyhow::bail!("win final res download");
                }
                let mixed = self.hc_mix_head(&res_final)?;
                self.w.matvec("output.weight", &mixed)?
            };
            for _ in 0..npos - 1 {
                all_logits.push(Vec::new());
            }
            all_logits.push(logits);
        }
        wmark(256);
        st.pos += npos;
        if wtime {
            let _ = cu.sync_dev();
            let gpu_ms = cu.evt_ms(ev0, ev1) as f64;
            let wall = w_t0.elapsed().as_secs_f64() * 1000.0;
            let spin = (MOE_SPIN_NS.load(WRel) - spin0) as f64 / 1e6;
            let resolv = (MOE_RESOLV_NS.load(WRel) - resolv0) as f64 / 1e6;
            let ens = (MOE_ENSURE_NS.load(WRel) - ens0) as f64 / 1e6;
            let hcms = (WIN_HC_NS.load(WRel) - hc0) as f64 / 1e6;
            let projms = (WIN_PROJ_NS.load(WRel) - proj0) as f64 / 1e6;
            let routms = (WIN_ROUT_NS.load(WRel) - rout0) as f64 / 1e6;
            let syncms = (WIN_SYNC_NS.load(WRel) - syncn0) as f64 / 1e6;
            let hostms = (WIN_HOST_NS.load(WRel) - host0) as f64 / 1e6;
            let prems = (WIN_PRE_NS.load(WRel) - pre0) as f64 / 1e6;
            let moems = (WIN_MOE_NS.load(WRel) - moe0) as f64 / 1e6;
            let qsams = (WIN_QSA_NS.load(WRel) - qsa0) as f64 / 1e6;
            eprintln!("[wtime] npos{npos} wall {wall:.1} gpu {gpu_ms:.1} hc {hcms:.1} proj {projms:.1} rout {routms:.1} sync {syncms:.1} host {hostms:.1} pre {prems:.1} moe {moems:.1} qsa {qsams:.1} | spin {spin:.1} resolv {resolv:.1} ens {ens:.1} ms");
            if wevs.len() > 256 {
                let m1m = wev_m1.get();
                let m2m = wev_m2.get();
                let m3m = wev_m3.get();
                let mut ev_attn = 0f64;
                let mut ev_rout = 0f64;
                let mut ev_moe = 0f64;
                let mut ev_moex = 0f64;
                let mut cov = 0usize;
                for l in 0..cfg.n_layer.min(64) {
                    if (m1m >> l) & 1 == 0 || (m2m >> l) & 1 == 0 {
                        continue;
                    }
                    cov += 1;
                    let e0l = wevs[l];
                    let e1l = wevs[64 + l];
                    let e2l = wevs[128 + l];
                    let e3l = if l + 1 < cfg.n_layer.min(64) { wevs[l + 1] } else { ev1 };
                    ev_attn += cu.evt_ms(e0l, e1l) as f64;
                    if (m3m >> l) & 1 == 1 {
                        let e25l = wevs[192 + l];
                        ev_rout += cu.evt_ms(e1l, e25l) as f64;
                        ev_moe += cu.evt_ms(e25l, e3l) as f64;
                    } else {
                        ev_rout += cu.evt_ms(e1l, e2l) as f64;
                        ev_moex += cu.evt_ms(e2l, e3l) as f64;
                    }
                }
                let ev_head = cu.evt_ms(ev1, wevs[256]) as f64;
                eprintln!("[wev] attn {ev_attn:.1} rout {ev_rout:.1} moe {ev_moe:.1} moe+res {ev_moex:.1} head {ev_head:.1} | cov{cov} sum {:.1} vs gpu+head {:.1} ms",
                    ev_attn + ev_rout + ev_moe + ev_moex + ev_head, gpu_ms + ev_head);
                // per-layer-type decomposition: GDN layers run windowed multi-position
                // kernels end-to-end while QSA layers replay per-position chains —
                // the split exposes dense weight re-read amplification
                {
                    let mut g_attn = 0f64; let mut q_attn = 0f64;
                    let mut g_moe = 0f64; let mut q_moe = 0f64;
                    let mut g_rout = 0f64; let mut q_rout = 0f64;
                    let mut gn = 0usize; let mut qn = 0usize;
                    let mut worst: Vec<(f64, usize, bool)> = Vec::new();
                    for l in 0..cfg.n_layer.min(64) {
                        if (m1m >> l) & 1 == 0 || (m2m >> l) & 1 == 0 { continue; }
                        let e0l = wevs[l];
                        let e1l = wevs[64 + l];
                        let e3l = if l + 1 < cfg.n_layer.min(64) { wevs[l + 1] } else { ev1 };
                        let a = cu.evt_ms(e0l, e1l) as f64;
                        let m_end_start = if (m3m >> l) & 1 == 1 { wevs[192 + l] } else { wevs[128 + l] };
                        let mo = cu.evt_ms(m_end_start, e3l) as f64;
                        let ro = if (m3m >> l) & 1 == 1 {
                            cu.evt_ms(e1l, wevs[192 + l]) as f64
                        } else {
                            cu.evt_ms(e1l, wevs[128 + l]) as f64
                        };
                        worst.push((a, l, cfg.recurrent[l]));
                        if cfg.recurrent[l] { g_attn += a; g_moe += mo; g_rout += ro; gn += 1; }
                        else { q_attn += a; q_moe += mo; q_rout += ro; qn += 1; }
                    }
                    worst.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
                    let top: Vec<String> = worst.iter().take(5).map(|(a, l, r)| format!("l{}{} {:.1}", l, if *r { "g" } else { "q" }, a)).collect();
                    eprintln!("[wevt] gdn n{gn} attn {:.1} rout {:.1} moe {:.1} | qsa n{qn} attn {:.1} rout {:.1} moe {:.1} | top {}",
                        g_attn, g_rout, g_moe, q_attn, q_rout, q_moe, top.join(" "));
                }
            }
        }
        Ok(all_logits)
    }

    /// Bring the device PLE conv state into phase after host-side windowed
    /// prefill. Speculative decode calls this once before its first verify
    /// window; from that point windowed decode can use the same device-chain
    /// numerics as sequential production decode.
    pub fn prepare_ple_dev_decode(&self, st: &mut Q4State) -> Result<bool> {
        if self.cfg.ple_layer.is_some() && self.pledev.is_some() {
            if self.ple_dev_prepare(st).is_none() {
                anyhow::bail!("ple conv seed failed");
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Capture the full rewindable state at the current position: recurrent
    /// device state, PLE conv state and the attention bookkeeping lengths.
    /// Agentic clients re-render the conversation with the assistant turn
    /// embedded, and byte-exact echo of the generation is not guaranteed
    /// (think re-channeling, markup normalization) — but the static prefix
    /// is stable. Rewinding to prompt end lets the generation echo + new
    /// content re-encode and prefill in a few hundred tokens instead of
    /// re-prefilling the whole conversation.
    /// Truncate every host-side piece of cross-position state to exactly
    /// `pos` committed positions (T1-06). The QSA host buffers are
    /// append-only in `qsa_maintain_select`, so a rewind that leaves stale
    /// entries behind corrupts everything appended afterwards: new positions
    /// land after the stale rows while attention indexes them by absolute
    /// position. Pooled indexer blocks straddling the rewind point must be
    /// recomputed on re-append — dropping them here is what makes that
    /// happen. `kv_len` is set unconditionally (including zero): attention
    /// layers have exactly `pos` committed entries after a rewind, by
    /// construction.
    pub fn truncate_host_state(&self, st: &mut Q4State, pos: usize) {
        truncate_host_state_impl(&self.cfg, st, pos);
    }

    pub fn capture_prompt_ckpt(&self, st: &Q4State) -> Option<PromptCkpt> {
        let cu = self.w.cuda.as_ref()?;
        if self.gdndev.is_empty() {
            return None;
        }
        let cfg = &self.cfg;
        let hd = cfg.ssm_d_state;
        let nvh = cfg.ssm_dt_rank;
        let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
        let dc = cfg.ssm_d_conv;
        let hfloats = conv_ch * (dc - 1);
        let mut gdn_state = Vec::new();
        let mut gdn_hist = Vec::new();
        for l in 0..cfg.n_layer {
            if !cfg.recurrent[l] {
                continue;
            }
            let gd = self.gdndev.get(l).and_then(|g| g.as_ref())?;
            let mut sbuf = vec![0f32; nvh * hd * hd];
            if !cu.download(&gd.state, &mut sbuf) {
                return None;
            }
            let mut hbuf = vec![0f32; hfloats];
            if !cu.download(&gd.hist, &mut hbuf) {
                return None;
            }
            gdn_state.push((l, sbuf));
            gdn_hist.push((l, hbuf));
        }
        let ple_convst = if st.ple_dev_seeded {
            let pd = self.pledev.as_ref()?;
            let floats = cfg.n_embd * cfg.hc * pd.hist;
            let mut buf = vec![0f32; floats];
            if !cu.download(&pd.convst, &mut buf) {
                return None;
            }
            Some(buf)
        } else {
            None
        };
        Some(PromptCkpt {
            gdn_state,
            gdn_hist,
            host_gdn_state: st.gdn_state.clone(),
            host_gdn_conv: st.gdn_conv.clone(),
            ple_convst,
            ple_dev_steps: st.ple_dev_steps,
            ple_host_steps: st.ple_host_steps,
            ple_dev_seeded: st.ple_dev_seeded,
            ple_conv: st.ple_conv.clone(),
            kv_len: st.kv_len.clone(),
            pos: st.pos,
            prompt_bytes: 0,
            prompt_tokens: 0,
        })
    }

    /// Rewind the session to a captured prompt-end checkpoint: device
    /// recurrent state copied back, attention lengths truncated (positional
    /// caches need no content restore — positions inside the kept prefix
    /// were never touched by generation, and positions beyond the rewind
    /// point are dead until re-prefill overwrites them).
    pub fn restore_prompt_ckpt(&self, st: &mut Q4State, ckpt: &PromptCkpt) -> Result<()> {
        let cu_arc = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?.clone();
        let cu = &*cu_arc;
        for (l, buf) in &ckpt.gdn_state {
            let gd = self.gdndev.get(*l).and_then(|g| g.as_ref())
                .ok_or_else(|| anyhow::anyhow!("ckpt restore missing gdndev l{l}"))?;
            if !cu.upload(&gd.state, buf) {
                anyhow::bail!("ckpt restore state upload l{l}");
            }
        }
        for (l, buf) in &ckpt.gdn_hist {
            let gd = self.gdndev.get(*l).and_then(|g| g.as_ref())
                .ok_or_else(|| anyhow::anyhow!("ckpt restore missing gdndev l{l}"))?;
            if !cu.upload(&gd.hist, buf) {
                anyhow::bail!("ckpt restore hist upload l{l}");
            }
        }
        if st.gdn_state.len() == ckpt.host_gdn_state.len() {
            for (dst, src) in st.gdn_state.iter_mut().zip(ckpt.host_gdn_state.iter()) {
                if dst.len() == src.len() {
                    dst.copy_from_slice(src);
                }
            }
        }
        if st.gdn_conv.len() == ckpt.host_gdn_conv.len() {
            for (dst, src) in st.gdn_conv.iter_mut().zip(ckpt.host_gdn_conv.iter()) {
                if dst.len() == src.len() {
                    dst.copy_from_slice(src);
                }
            }
        }
        if let Some(buf) = &ckpt.ple_convst {
            let pd = self.pledev.as_ref().ok_or_else(|| anyhow::anyhow!("ckpt restore missing pledev"))?;
            if !cu.upload(&pd.convst, buf) {
                anyhow::bail!("ckpt restore ple convst upload");
            }
        }
        st.ple_dev_steps = ckpt.ple_dev_steps;
        st.ple_host_steps = ckpt.ple_host_steps;
        st.ple_dev_seeded = ckpt.ple_dev_seeded;
        if st.ple_conv.len() == ckpt.ple_conv.len() {
            st.ple_conv.copy_from_slice(&ckpt.ple_conv);
        }
        self.truncate_host_state(st, ckpt.pos);
        st.pos = ckpt.pos;
        st.tokens.truncate(ckpt.pos);
        // per-position PLE snapshots and pooled indexer entries beyond the
        // rewind point are stale; both are keyed by position/block index and
        // get overwritten as re-prefill re-completes them, so no explicit
        // truncation is required — same invariant spec_rollback relies on.
        Ok(())
    }

    pub fn spec_rollback_cap(&self) -> usize {
        if self.specsnap_cap == 0 {
            return 0;
        }
        if self.cfg.ple_layer.is_some() && self.pledev.is_some() && self.specsnap_ple.is_none() {
            return 0;
        }
        self.specsnap_cap
    }

    /// Speculative-verify rollback: after a windowed forward of `npos`
    /// positions starting at absolute position pos0, restore every piece of
    /// cross-position state to exactly what it would be had only the first
    /// `keep` positions been forwarded. Callers guarantee 1 <= keep < npos
    /// (keep == npos means full acceptance — no rollback at all).
    ///
    /// Coverage: GDN recurrence state + conv history (kernel-written
    /// per-position snapshots, copied back — 30 layers x ~2.1MB, ~0.1ms),
    /// PLE host conv state (per-position host snapshots), kv_len bookkeeping
    /// (device kv slots are position-indexed and simply overwritten by later
    /// windows, so no data movement is needed there), st.pos/st.tokens.
    pub fn spec_rollback(&self, st: &mut Q4State, pos0: usize, npos: usize, keep: usize) -> Result<()> {
        if keep == 0 || keep >= npos {
            anyhow::bail!("spec_rollback bad keep {keep}/{npos}");
        }
        let cu_arc = self.w.cuda.as_ref().ok_or_else(|| anyhow::anyhow!("no cuda"))?.clone();
        let cu = &*cu_arc;
        let cfg = &self.cfg;
        let hd = cfg.ssm_d_state;
        let nvh = cfg.ssm_dt_rank;
        let conv_ch = cfg.ssm_d_state * cfg.ssm_n_group * 2 + cfg.ssm_d_state * cfg.ssm_dt_rank;
        let dc = cfg.ssm_d_conv;
        let slot = keep - 1;
        if npos > self.specsnap_cap && !self.specsnap_state.is_empty() {
            anyhow::bail!("spec_rollback npos {npos} over snapshot cap {}", self.specsnap_cap);
        }
        for l in 0..cfg.n_layer {
            if !cfg.recurrent[l] {
                continue;
            }
            let (gd, ss, sh) = match (
                self.gdndev.get(l).and_then(|g| g.as_ref()),
                self.specsnap_state.get(l).and_then(|g| g.as_ref()),
                self.specsnap_hist.get(l).and_then(|g| g.as_ref()),
            ) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => anyhow::bail!("spec_rollback missing buffers l{l}"),
            };
            let stoff = slot * nvh * hd * hd * 4;
            let ssrc = unsafe { (ss.ptr() as *mut u8).add(stoff) as *const std::ffi::c_void };
            if !cu.copy_d2d(gd.state.ptr(), ssrc, nvh * hd * hd * 4) {
                anyhow::bail!("spec_rollback state copyback l{l}");
            }
            let hfloats = conv_ch * (dc - 1);
            let hoff = slot * hfloats * 4;
            let hsrc = unsafe { (sh.ptr() as *mut u8).add(hoff) as *const std::ffi::c_void };
            if !cu.copy_d2d(gd.hist.ptr(), hsrc, hfloats * 4) {
                anyhow::bail!("spec_rollback hist copyback l{l}");
            }
        }
        if cfg.ple_layer.is_some() {
            if st.ple_dev_seeded {
                // Device-PLE decode: slot p is the device conv state AFTER
                // window position p, so prefix keep restores slot keep-1.
                let pd = self.pledev.as_ref().ok_or_else(|| anyhow::anyhow!("spec_rollback missing pledev"))?;
                let psnap = self.specsnap_ple.as_ref().ok_or_else(|| anyhow::anyhow!("spec_rollback missing ple snapshot"))?;
                let floats = cfg.n_embd * cfg.hc * pd.hist;
                let off = slot * floats * 4;
                let src = unsafe { (psnap.ptr() as *mut u8).add(off) as *const std::ffi::c_void };
                if !cu.copy_d2d(pd.convst.ptr(), src, floats * 4) {
                    anyhow::bail!("spec_rollback ple conv copyback");
                }
                st.ple_dev_steps = st.ple_dev_steps.saturating_sub((npos - keep) as u64);
            } else if st.ple_snap.len() > keep && !st.ple_snap[keep].is_empty() {
                // Host-PLE fallback: slot `keep` is the state BEFORE position
                // keep was stepped — exactly the prefix-keep state.
                st.ple_conv.copy_from_slice(&st.ple_snap[keep]);
                st.ple_host_steps = st.ple_snap_steps[keep];
            }
        }
        // kv bookkeeping: positions are contiguous, so every attention layer
        // has exactly pos0+keep committed entries. Device kv slots need no
        // data movement — they are indexed by absolute position and stale
        // rows simply get overwritten by the next window. Host-side buffers
        // are append-only, so they must be truncated explicitly — including
        // the pooled indexer blocks straddling the rewind point and the
        // kv_len bookkeeping itself (unconditionally, zero included).
        self.truncate_host_state(st, pos0 + keep);
        st.pos = pos0 + keep;
        st.tokens.truncate(pos0 + keep);
        Ok(())
    }

    /// CUDA handle plus the resident quantized output-head pointer used by
    /// the native DFlash2 drafter. The pointer is cache-stable because the
    /// target engine itself uses the same tensor cache entry for decode.
    pub fn dflash_head_device(&self) -> Option<(std::sync::Arc<crate::cuda::Cuda>, *mut std::ffi::c_void, usize, usize)> {
        let cu = self.w.cuda.clone()?;
        let ht = self.w.t("output.weight").ok()?;
        let cols = ht.dims[0] as usize;
        let rows: usize = ht.dims[1..].iter().product::<u64>() as usize;
        let data = self.w.g.tensor_bytes(ht).ok()?;
        let ptr = cu.quant_weight_ptr("output.weight", rows, cols, ht.dtype, data)?;
        Some((cu, ptr, rows, cols))
    }

    /// One target embedding row dequantized on the host. DFlash uses this for
    /// the anchor row and the constant MASK row; it deliberately does not keep
    /// the target embedding table in VRAM.
    pub fn token_embedding_row(&self, token: u32) -> Result<Vec<f32>> {
        let t = self.w.t("token_embd.weight")?;
        let mut out = vec![0f32; self.cfg.n_embd];
        self.w.row_f32(t, token as usize, &mut out)?;
        Ok(out)
    }

    /// Download the last window's captured DFlash2 hidden taps as
    /// row-major [row][5][n_embd] f32. The capture is valid after the normal
    /// windowed-forward synchronization point and is overwritten by the next
    /// forward_win call.
    pub fn dflash_taps(&self, nrows: usize) -> Option<Vec<f32>> {
        let buf = self.dflash_taps.as_ref()?;
        if nrows == 0 || nrows > 8 {
            return None;
        }
        let cu = self.w.cuda.as_ref()?;
        let mut out = vec![0f32; nrows * 5 * self.cfg.n_embd];
        if cu.download(buf, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    pub fn forward_win(&self, st: &mut Q4State, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        // windowed device path: same device-readiness preconditions as
        // forward_dev plus the win workspace. npos 1 falls through to the
        // sequential loop (no batching benefit anyway).
        let dev_ok = std::env::var_os("TENSORHIVE_Q4_NODEVRES").is_none()
            && self.hcws.is_some()
            && self.expws.is_some()
            && self.winws.is_some()
            && !self.gdndev.is_empty()
            && self.gdndev.iter().zip(self.cfg.recurrent.iter()).all(|(g, r)| !r || g.is_some());
        if dev_ok && (tokens.len() > 1 || std::env::var_os("TENSORHIVE_Q4_WIN1").is_some()) && tokens.len() <= 8 {
            return self.forward_dev_win(st, tokens);
        }
        let mut out = Vec::with_capacity(tokens.len());
        for &t in tokens {
            out.push(self.forward(st, t)?);
        }
        Ok(out)
    }

    pub fn forward(&self, st: &mut Q4State, token: u32) -> Result<Vec<f32>> {
        if std::env::var_os("TENSORHIVE_Q4_WG").is_some()
            && std::env::var_os("TENSORHIVE_Q4_NODEVRES").is_none()
            && self.hcws.is_some()
            && self.expws.is_some()
            && self.devres.is_some()
            && !self.gdndev.is_empty()
            && self.gdndev.iter().zip(self.cfg.recurrent.iter()).all(|(g, r)| !r || g.is_some())
        {
            return self.forward_dev_wg(st, token);
        }
        if std::env::var_os("TENSORHIVE_Q4_NODEVRES").is_none()
            && self.hcws.is_some()
            && self.expws.is_some()
            && !self.gdndev.is_empty()
            && self.gdndev.iter().zip(self.cfg.recurrent.iter()).all(|(g, r)| !r || g.is_some())
        {
            return self.forward_dev(st, token);
        }
        let cfg = &self.cfg;
        let pos = st.pos;
        let n_embd = cfg.n_embd;
        let hc = cfg.hc;
        let timing = std::env::var_os("TENSORHIVE_Q4_TIME").is_some();
        let mut t_hc = 0f32;
        let mut t_attn = 0f32;
        let mut t_moe = 0f32;
        let mut t_ple = 0f32;
        let lap = |since: std::time::Instant, acc: &mut f32| {
            if timing {
                *acc += since.elapsed().as_secs_f32() * 1000.0;
            }
        };

        // embedding row, broadcast to hc identical streams
        let embd_t = self.w.t("token_embd.weight")?;
        let mut emb = vec![0f32; n_embd];
        self.w.row_f32(embd_t, token as usize, &mut emb)?;
        let mut res = vec![0f32; n_embd * hc];
        for s in 0..hc {
            res[s * n_embd..(s + 1) * n_embd].copy_from_slice(&emb);
        }

        let session_start = st.tokens.is_empty();
        st.tokens.push(token);

        for l in 0..cfg.n_layer {
            let ts = std::time::Instant::now();
            if cfg.ple_layer == Some(l) {
                self.ple_step(st, l, &mut res)?;
            }
            lap(ts, &mut t_ple);

            let ts = std::time::Instant::now();
            // GDN layers fold the fused qkvz/beta-alpha projections into the
            // hc chain behind a single sync; QSA keeps the separate mix.
            let mut gdn_pre: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut gdn_done: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut inject = Vec::new();
            let mut mixed = Vec::new();
            let mut chained = false;
            if cfg.recurrent[l] {
                if let Some((aout, inj)) = self.gdn_full_chain(&res, l, session_start) {
                    gdn_done = Some((aout, inj));
                    chained = true;
                } else if let Some((qkvz, ba, inj)) = self.gdn_proj_chain(&res, l) {
                    gdn_pre = Some((qkvz, ba));
                    inject = inj;
                    chained = true;
                }
            }
            if !chained {
                let (m, inj) = match self.hc_mix_dev(
                    &res,
                    l,
                    false,
                    &format!("blk.{l}.hc_attn_down_inject.weight"),
                    &format!("blk.{l}.hc_attn_up.weight"),
                ) {
                    Some(v) => v,
                    None => self.hc_mix(
                        &res,
                        &self.hc_attn_norm[l],
                        &format!("blk.{l}.hc_attn_down_inject.weight"),
                        &format!("blk.{l}.hc_attn_up.weight"),
                    )?,
                };
                mixed = m;
                inject = inj;
            }
            lap(ts, &mut t_hc);

            let ts = std::time::Instant::now();
            let attn_out = if let Some((aout, inj)) = gdn_done {
                inject = inj;
                aout
            } else if let Some((qkvz, ba)) = gdn_pre {
                self.gdn_core(st, l, qkvz, ba)?
            } else if cfg.recurrent[l] {
                self.gdn_step(st, l, &mixed)?
            } else {
                self.qsa_step(st, l, &mixed, pos)?
            };
            lap(ts, &mut t_attn);
            self.hc_combine(&mut res, &attn_out, &inject);

            let ts = std::time::Instant::now();
            // FFN side: fold the router projection into the hc chain — the
            // router matvec is memory-bound on the host but free on-device.
            let mut pre: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = self.ffn_router_chain(&res, l);
            if pre.is_none() {
                let (m, inj) = match self.hc_mix_dev(
                    &res,
                    l,
                    true,
                    &format!("blk.{l}.hc_ffn_down_inject.weight"),
                    &format!("blk.{l}.hc_ffn_up.weight"),
                ) {
                    Some(v) => v,
                    None => self.hc_mix(
                        &res,
                        &self.hc_ffn_norm[l],
                        &format!("blk.{l}.hc_ffn_down_inject.weight"),
                        &format!("blk.{l}.hc_ffn_up.weight"),
                    )?,
                };
                pre = Some((Vec::new(), m, inj));
            }
            let (logits, mixed_f, inject_f) = pre.unwrap();
            lap(ts, &mut t_hc);

            let ts = std::time::Instant::now();
            let ffn_out = if logits.is_empty() {
                self.moe_step(&mixed_f, l)?
            } else {
                self.moe_dispatch(&mixed_f, l, logits)?
            };
            lap(ts, &mut t_moe);
            self.hc_combine(&mut res, &ffn_out, &inject_f);
        }

        let ts = std::time::Instant::now();
        let mixed = self.hc_mix_head(&res)?;
        let logits = self.w.matvec("output.weight", &mixed)?;
        let t_out = ts.elapsed().as_secs_f32() * 1000.0;
        st.pos += 1;
        if timing {
            use std::sync::atomic::Ordering::Relaxed;
            let issue = MOE_ISSUE_NS.swap(0, Relaxed) as f64 / 1e6;
            let tail = MOE_TAIL_NS.swap(0, Relaxed) as f64 / 1e6;
            let upln = MOE_UPLOAD_N.swap(0, Relaxed);
            let resolv = MOE_RESOLV_NS.swap(0, Relaxed) as f64 / 1e6;
            let routert = MOE_ROUTER_NS.swap(0, Relaxed) as f64 / 1e6;
            let cpufb = MOE_CPUFB_NS.swap(0, Relaxed) as f64 / 1e6;
            let ens = MOE_ENSURE_NS.swap(0, Relaxed) as f64 / 1e6;
            let spin = MOE_SPIN_NS.swap(0, Relaxed) as f64 / 1e6;
            let wcv = WRK_CONV_NS.swap(0, Relaxed) as f64 / 1e6;
            let wst = WRK_STAGE_NS.swap(0, Relaxed) as f64 / 1e6;
            let wht = WRK_HTOD_NS.swap(0, Relaxed) as f64 / 1e6;
            let wj = WRK_JOBS.swap(0, Relaxed);
            let apr = ATTN_PROJ_NS.swap(0, Relaxed) as f64 / 1e6;
            let are = ATTN_REC_NS.swap(0, Relaxed) as f64 / 1e6;
            let aou = ATTN_OUT_NS.swap(0, Relaxed) as f64 / 1e6;
            let amsc = ATTN_MISC_NS.swap(0, Relaxed) as f64 / 1e6;
            let chd = CH_DL_NS.swap(0, Relaxed) as f64 / 1e6;
            let chu = CH_UPL_NS.swap(0, Relaxed) as f64 / 1e6;
            let chi = CH_ISSUE_NS.swap(0, Relaxed) as f64 / 1e6;
            let chs2 = CH_SYNC2_NS.swap(0, Relaxed) as f64 / 1e6;
            let gok = GRAPH_OK.load(Relaxed);
            let grep = GRAPH_REPLAY.swap(0, Relaxed);
            let mvu = crate::cuda::MV_UPL_NS.swap(0, Relaxed) as f64 / 1e6;
            let mvs = crate::cuda::MV_SYNC_NS.swap(0, Relaxed) as f64 / 1e6;
            let mvd = crate::cuda::MV_DNL_NS.swap(0, Relaxed) as f64 / 1e6;
            let mvn = crate::cuda::MV_N.swap(0, Relaxed);
            eprintln!(
                "[q4time] hc {t_hc:.1} attn {t_attn:.1} (proj {apr:.1} rec {are:.1} aout {aou:.1} amsc {amsc:.1}) moe {t_moe:.1} (issue {issue:.1} rslv {resolv:.1} ens {ens:.1} spin {spin:.1} rtr {routert:.1} cpufb {cpufb:.1} uplx{upln} tail {tail:.1} wrk cv{wcv:.1} st{wst:.1} ht{wht:.1} j{wj}) ple {t_ple:.1} outproj {t_out:.1} | chup {chu:.1} chis {chi:.1} chsy {chs2:.1} chdl {chd:.1} g{gok}/{grep} | mv u{mvu:.1} s{mvs:.1} d{mvd:.1} n{mvn} ms"
            );
        }
        Ok(logits)
    }
}

/// Convenience owner for generation loops.
pub struct Q4Session {
    pub engine: Arc<Q4Exp>,
    pub state: Q4State,
}

impl Q4Session {
    pub fn new(engine: Arc<Q4Exp>) -> Self {
        let state = Q4State::new(&engine.cfg);
        Self { engine, state }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cfg(n_layer: usize) -> Q4Config {
        Q4Config {
            n_layer,
            n_embd: 16,
            hc: 1,
            hc_lr: 1,
            eps: 1e-5,
            vocab: 32,
            ssm_d_conv: 2,
            ssm_d_inner: 4,
            ssm_d_state: 2,
            ssm_dt_rank: 2,
            ssm_n_group: 1,
            n_head: 2,
            n_head_kv: 2,
            head_dim: 4,
            idx_heads: 1,
            idx_dim: 4,
            idx_top_k: 8,
            compress_ratio: 4,
            recurrent: vec![false; n_layer],
            n_expert: 2,
            n_expert_used: 1,
            ff_exp: 8,
            ff_shexp: 8,
            rope_dim: 4,
            rope_base: 10000.0,
            ple_layer: None,
            ple_heads: 1,
            ple_head_dim: 4,
            ple_ngram: 1,
            ple_mult: Vec::new(),
            ple_off: Vec::new(),
            ple_vocab: Vec::new(),
            ple_eos: 0,
            ple_img: 0,
            ple_conv_kern: 1,
        }
    }

    /// Simulate the append-only host path: position p contributes a
    /// deterministic row keyed by (layer, position) so any staleness or
    /// misplacement is visible in the final buffers. Mirrors the append
    /// semantics of qsa_maintain_select including pooled-block completion.
    fn synth_append(cfg: &Q4Config, st: &mut Q4State, l: usize, pos: usize, tag: f32) {
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let rowlen = nkv * hd;
        let val = tag * 1000.0 + pos as f32;
        st.kv_k[l].extend_from_slice(&vec![val; rowlen]);
        st.kv_v[l].extend_from_slice(&vec![val + 0.5; rowlen]);
        st.kv_len[l] += 1;
        st.idx_raw[l].extend_from_slice(&vec![val + 0.25; cfg.idx_dim]);
        let ratio = cfg.compress_ratio;
        if ratio > 0 && (pos + 1) % ratio == 0 {
            let block = pos / ratio;
            while st.idx_pooled[l].len() <= block {
                st.idx_pooled[l].push(None);
            }
            st.idx_pooled[l][block] = Some(vec![val + 0.75; cfg.idx_dim]);
        }
    }

    #[test]
    fn truncate_host_state_rollback_matches_fresh_prefill() {
        // spec'd shape: prefix 20 -> continuation A to 30 -> rollback to 20
        // -> continuation B to 28; final host state must equal a fresh
        // prefill of prefix+B token for token.
        let cfg = synthetic_cfg(2);
        let mut st = Q4State::new(&cfg);
        let mut st_ref = Q4State::new(&cfg);
        for l in 0..2 {
            for p in 0..20 {
                synth_append(&cfg, &mut st, l, p, 1.0);
                synth_append(&cfg, &mut st_ref, l, p, 1.0);
            }
            // continuation A — rewound away entirely
            for p in 20..30 {
                synth_append(&cfg, &mut st, l, p, 2.0);
            }
        }
        // One rewind across all layers, then the kept branch on each layer;
        // the reference appends prefix+B directly.
        truncate_host_state_impl(&cfg, &mut st, 20);
        for l in 0..2 {
            for p in 20..28 {
                synth_append(&cfg, &mut st, l, p, 3.0);
                synth_append(&cfg, &mut st_ref, l, p, 3.0);
            }
        }
        for l in 0..2 {
            assert_eq!(st.kv_k[l], st_ref.kv_k[l], "kv_k l{l} diverged after rollback");
            assert_eq!(st.kv_v[l], st_ref.kv_v[l], "kv_v l{l} diverged after rollback");
            assert_eq!(st.idx_raw[l], st_ref.idx_raw[l], "idx_raw l{l} diverged");
            assert_eq!(st.kv_len[l], st_ref.kv_len[l], "kv_len l{l} diverged");
            let pooled_st: Vec<&Option<Vec<f32>>> = st.idx_pooled[l].iter().collect();
            let pooled_ref: Vec<&Option<Vec<f32>>> = st_ref.idx_pooled[l].iter().collect();
            assert_eq!(pooled_st.len(), pooled_ref.len(), "pooled block count l{l}");
            for (b, (a, r)) in pooled_st.iter().zip(pooled_ref.iter()).enumerate() {
                assert_eq!(a.is_some(), r.is_some(), "pooled block {b} presence l{l}");
                if let (Some(x), Some(y)) = (a, r) {
                    assert_eq!(x, y, "pooled block {b} content l{l}");
                }
            }
        }
    }

    #[test]
    fn truncate_host_state_zero_and_midblock() {
        let cfg = synthetic_cfg(1);
        let mut st = Q4State::new(&cfg);
        for p in 0..11 {
            synth_append(&cfg, &mut st, 0, p, 1.0);
        }
        // rollback to exactly zero: everything cleared, kv_len resets
        let mut stz = Q4State::new(&cfg);
        for p in 0..11 {
            synth_append(&cfg, &mut stz, 0, p, 1.0);
        }
        truncate_host_state_impl(&cfg, &mut stz, 0);
        assert!(stz.kv_k[0].is_empty() && stz.kv_v[0].is_empty() && stz.idx_raw[0].is_empty());
        assert_eq!(stz.kv_len[0], 0, "rollback to zero must reset kv_len");
        assert!(stz.idx_pooled[0].is_empty());
        // rollback into the middle of block 1 (positions 4..7): block 0
        // survives complete, block 1's pooled entry is dropped for recompute
        truncate_host_state_impl(&cfg, &mut st, 6);
        assert_eq!(st.kv_len[0], 6);
        assert_eq!(st.kv_k[0].len(), 6 * cfg.n_head_kv * cfg.head_dim);
        assert_eq!(st.idx_pooled[0].len(), 1, "only the fully-committed block survives");
        assert!(st.idx_pooled[0][0].is_some());
    }

    #[test]
    fn route_table_invariant_zero_miss_requires_nonnull() {
        // full table, zero miss: all pointers set — holds
        let full: Vec<u64> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert!(route_table_zero_miss_invariant(&full, 0));
        // zero in any triple with zero miss — violated
        let mut bad = full.clone();
        bad[4] = 0;
        assert!(!route_table_zero_miss_invariant(&bad, 0));
        // shared-expert triple (last) null with zero miss — violated
        let mut bad_shared = full.clone();
        bad_shared[8] = 0;
        assert!(!route_table_zero_miss_invariant(&bad_shared, 0));
        // nonzero miss tolerates nulls — the doorbell protocol covers them
        assert!(route_table_zero_miss_invariant(&bad, 2));
        assert!(route_table_zero_miss_invariant(&bad_shared, 1));
    }

    #[test]
    fn route_table_shared_triple_invariant() {
        assert!(route_table_shared_invariant(&[1, 1, 1]));
        assert!(!route_table_shared_invariant(&[0, 1, 1]));
        assert!(!route_table_shared_invariant(&[1, 0, 1]));
        assert!(!route_table_shared_invariant(&[1, 1, 0]));
        assert!(!route_table_shared_invariant(&[0, 0, 0]));
        assert!(!route_table_shared_invariant(&[1, 2]));
    }
    use super::*;

    /// T1-01: the upload flag wire format is 0/1/2 magic numbers written by
    /// workers; every consumer must classify through the one function so a
    /// failed upload can never again be served as ready VRAM. Pin the full
    /// truth table, including out-of-range values failing safe.
    #[test]
    fn upload_state_classification_truth_table() {
        assert_eq!(classify_upload(0), UploadState::Pending);
        assert_eq!(classify_upload(1), UploadState::Ready);
        assert_eq!(classify_upload(2), UploadState::Failed);
        // any undefined value must classify as failure, never as ready —
        // serving corrupt VRAM is the bug this classification exists to kill
        for v in [3u8, 7, 128, 255] {
            assert_eq!(classify_upload(v), UploadState::Failed, "value {v} must fail safe");
        }
    }

    /// The demotion contract: MAX_UPLOAD_FAILURES is the retry budget after
    /// which host-zcopy serves the expert for the rest of the process.
    /// Pin the constant so a casual edit cannot silently make retries
    /// unbounded (DMA round trip burned per token forever) or zero
    /// (a single transient failure permanently demoting experts).
    #[test]
    fn upload_failure_budget_is_bounded_and_nonzero() {
        assert!(MAX_UPLOAD_FAILURES >= 2, "one transient failure must not demote");
        assert!(MAX_UPLOAD_FAILURES <= 8, "retries must be bounded");
    }
}
