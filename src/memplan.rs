// memplan.rs — read-only memory inventory and preflight plan for a GGUF model.
//
// The plan is computed from checkpoint metadata only: no tensor payload is
// read and nothing is allocated on the device. It answers the question the
// runtime otherwise discovers mid-forward: what fits in VRAM as native packed
// weights, what goes to the tiered path, and how large the KV pool and batch
// workspace are for the requested context and concurrency.

use crate::gguf::Gguf;
use crate::model::Model;
use crate::quant;
use anyhow::Result;

pub const KV_BLOCK: usize = 16;

#[derive(Debug, Default, Clone)]
pub struct ModelInventory {
    pub arch: String,
    pub file_bytes: u64,
    pub layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub vocab: usize,
    /// Raw packed bytes of every tensor (weights exactly as stored).
    pub raw_total_bytes: u64,
    /// Sum of element counts with 2 bytes each: the f16 replica footprint
    /// (small f32 norms included as an upper bound).
    pub f16_weight_bytes: u64,
    pub embedding_bytes: u64,
    pub output_head_bytes: u64,
    pub attention_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub router_bytes: u64,
    pub shared_expert_bytes: u64,
    pub routed_expert_bytes: u64,
    pub norm_bytes: u64,
    pub other_bytes: u64,
    pub per_expert_bytes: u64,
    pub max_tensor_bytes: u64,
    pub tensor_count: usize,
}

#[derive(Debug, Clone)]
pub struct MemoryOptions {
    pub ctx: usize,
    pub slots: usize,
    pub prefill_chunk: usize,
    /// Attention score-plane row cap. `None` reads TENSORHIVE_ATTN_SCAP at
    /// call time (production behavior); tests pass an explicit value because
    /// the env var is process-global and races across parallel test threads.
    pub attn_scap: Option<u64>,
    pub kv_int8: bool,
    pub expert_cache_mb: usize,
    /// Device budget available to TensorHive; None when running without CUDA.
    pub vram_budget_bytes: Option<u64>,
    /// Usable host RAM ceiling, when the caller knows it.
    pub host_budget_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    FitsResident,
    FitsTiered,
    ReduceBatchOrContext,
    DenseExceedsVram,
    CpuOnly,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::FitsResident => "fits-resident",
            Verdict::FitsTiered => "fits-tiered (experts from RAM/SSD)",
            Verdict::ReduceBatchOrContext => "needs reduced slots/context/chunk",
            Verdict::DenseExceedsVram => "dense weights exceed device budget (I/O-dependent)",
            Verdict::CpuOnly => "no device budget (CPU path)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceEstimate {
    pub batch_rows: usize,
    pub activation_bytes: u64,
    pub scores_bytes: u64,
    pub probs_bytes: u64,
    pub logits_stage_bytes: u64,
    pub attention_f16_scratch_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub inventory: ModelInventory,
    pub options: MemoryOptions,
    pub kv_per_slot_bytes: u64,
    pub kv_pool_bytes: u64,
    pub workspace: WorkspaceEstimate,
    pub expert_hot_bytes: u64,
    /// Predicted weight-replica plane actually consumed (q8/f16 batch
    /// replicas), zero when the runtime all-or-nothing gate is predicted
    /// closed. Included in device_resident_estimate but never in the verdict:
    /// replicas are an opportunistic speed cache, not mandatory memory.
    pub replica_bytes: u64,
    pub replica_q8_bytes: u64,
    pub replica_f16_bytes: u64,
    pub device_resident_estimate: u64,
    pub host_estimate: u64,
    pub verdict: Verdict,
    pub notes: Vec<String>,
}

fn classify(name: &str) -> &'static str {
    if name == "token_embd.weight" {
        "embedding"
    } else if name == "output.weight" {
        "output_head"
    } else if name.ends_with(".bias")
        || name.ends_with("_norm.weight")
        || name.contains(".norm")
    {
        "norm"
    } else if name.contains("_exps.weight") && !name.contains("shexp") {
        "routed_expert"
    } else if name.contains("_shexp.") {
        "shared_expert"
    } else if name.contains("ffn_gate_inp") {
        "router"
    } else if name.starts_with("blk.") && name.contains(".ffn_") {
        "dense_ffn"
    } else if name.starts_with("blk.") && name.contains(".attn_") {
        "attention"
    } else {
        "other"
    }
}

/// Build the inventory from headers alone.
pub fn inventory_from_model(model: &Model) -> Result<ModelInventory> {
    inventory_from_gguf(&model.gguf, &model.cfg)
}

pub fn inventory_from_gguf(gguf: &Gguf, cfg: &crate::model::Config) -> Result<ModelInventory> {
    let mut inv = ModelInventory {
        arch: cfg.arch.clone(),
        file_bytes: gguf.file_size() as u64,
        layers: cfg.n_layer,
        n_embd: cfg.n_embd,
        n_head: cfg.n_head,
        n_head_kv: cfg.n_head_kv,
        head_dim: cfg.head_dim(),
        n_ff: cfg.n_ff,
        n_expert: cfg.n_expert,
        n_expert_used: cfg.n_expert_used,
        expert_ff: cfg.expert_ff,
        vocab: cfg.vocab,
        tensor_count: gguf.tensors.len(),
        ..Default::default()
    };
    for t in &gguf.tensors {
        let n: u64 = t.dims.iter().product();
        if n == 0 {
            continue;
        }
        let bytes = quant::nbytes(t.dtype, n as usize)? as u64;
        inv.raw_total_bytes += bytes;
        inv.f16_weight_bytes = inv
            .f16_weight_bytes
            .saturating_add(n.saturating_mul(2));
        inv.max_tensor_bytes = inv.max_tensor_bytes.max(bytes);
        match classify(&t.name) {
            "embedding" => inv.embedding_bytes += bytes,
            "output_head" => inv.output_head_bytes += bytes,
            "attention" => inv.attention_bytes += bytes,
            "dense_ffn" => inv.dense_ffn_bytes += bytes,
            "router" => inv.router_bytes += bytes,
            "shared_expert" => inv.shared_expert_bytes += bytes,
            "routed_expert" => inv.routed_expert_bytes += bytes,
            "norm" => inv.norm_bytes += bytes,
            _ => inv.other_bytes += bytes,
        }
    }
    if inv.n_expert > 0 {
        // Expert tensors exist in every layer; the total covers layers*experts.
        inv.per_expert_bytes =
            inv.routed_expert_bytes / (inv.layers.max(1) as u64 * inv.n_expert as u64);
    }
    Ok(inv)
}

/// Per-slot KV bytes for the current f32 or int8 layout.
pub fn kv_bytes_per_slot(inv: &ModelInventory, ctx: usize, int8: bool) -> u64 {
    let kv_dim = (inv.n_head_kv * inv.head_dim) as u64;
    let layers = inv.layers as u64;
    if int8 {
        layers * (2 * kv_dim + 2 * inv.n_head_kv as u64 * 4) * ctx as u64
    } else {
        layers * 2 * kv_dim * 4 * ctx as u64
    }
}

/// Estimate the persistent FwdBatch workspace for the current implementation.
/// A03: the formulas mirror FwdBatch::new exactly — a mixed step holds one
/// prefill chunk plus every other decoding slot (chunk + slots - 1 rows
/// worst case), the activation family is FIVE embd planes (x, norm, o, ff
/// and the cpuacc plane the old estimate missed), and scores/probs are
/// capped at scap rows instead of scaling with the full batch width.
pub fn estimate_workspace(inv: &ModelInventory, opts: &MemoryOptions) -> WorkspaceEstimate {
    let chunk = opts.prefill_chunk.max(1) as u64;
    let rows = (chunk + opts.slots.max(1) as u64 - 1).max(1);
    let es = inv.n_embd as u64;
    let nhd = (inv.n_head * inv.head_dim) as u64;
    let nkd = (inv.n_head_kv * inv.head_dim) as u64;
    let nff = inv.n_ff as u64;
    // x, norm, o, ff, cpuacc (5*es) + q, attn (2*nhd) + k, v (2*nkd) + gate, up, act (3*nff)
    let act_elems = 5 * es + 2 * nhd + 2 * nkd + 3 * nff;
    let activation_bytes = rows * act_elems * 4;
    let scap_cfg: u64 = opts.attn_scap.or_else(|| {
        std::env::var("TENSORHIVE_ATTN_SCAP").ok().and_then(|v| v.parse().ok())
    }).unwrap_or(64);
    let scap = rows.min(scap_cfg.max(1));
    let scores_bytes = scap * inv.n_head as u64 * opts.ctx as u64 * 4;
    let probs_bytes = scap * inv.n_head as u64 * (opts.ctx as u64 + 8) * 2;
    let cap_l = opts.slots.max(16) as u64;
    let logits_stage_bytes = cap_l * (es + inv.vocab as u64) * 4;
    // attn_cublas staging: three f16 buffers of max(batch*nhd, p_len*nkd) elems.
    let attn_f16_scratch_bytes = 3 * 2 * (rows * nhd).max(opts.ctx as u64 * nkd);
    // FwdBatch rounds each of its 14 planes up to 256 bytes inside one arena.
    let arena_align_bytes = 14 * 256;
    let total_bytes = activation_bytes
        + scores_bytes
        + probs_bytes
        + logits_stage_bytes
        + attn_f16_scratch_bytes
        + arena_align_bytes;
    WorkspaceEstimate {
        batch_rows: rows as usize,
        activation_bytes,
        scores_bytes,
        probs_bytes,
        logits_stage_bytes,
        attention_f16_scratch_bytes: attn_f16_scratch_bytes,
        total_bytes,
    }
}

pub fn plan(inv: ModelInventory, opts: MemoryOptions) -> MemoryPlan {
    let kv_per_slot_bytes = kv_bytes_per_slot(&inv, opts.ctx, opts.kv_int8);
    let kv_pool_bytes = kv_per_slot_bytes.saturating_mul(opts.slots.max(1) as u64);
    let workspace = estimate_workspace(&inv, &opts);
    let routed = inv.routed_expert_bytes;
    let expert_hot_bytes = routed.min((opts.expert_cache_mb as u64).saturating_mul(1024 * 1024));
    let dense_bytes = inv.raw_total_bytes.saturating_sub(routed);
    let mut notes = Vec::new();

    let (verdict, mut device_resident_estimate, host_estimate) = match opts.vram_budget_bytes {
        None => (
            Verdict::CpuOnly,
            inv.raw_total_bytes + kv_pool_bytes + workspace.total_bytes,
            inv.raw_total_bytes + expert_hot_bytes + kv_pool_bytes,
        ),
        Some(budget) => {
            let full = dense_bytes + routed + kv_pool_bytes + workspace.total_bytes;
            let spine = dense_bytes + kv_pool_bytes + workspace.total_bytes;
            if full <= budget {
                (Verdict::FitsResident, full, expert_hot_bytes)
            } else if spine <= budget && routed > 0 {
                notes.push(
                    "Routed experts are assumed to live in host RAM/SSD and stage through the tier."
                        .to_string(),
                );
                notes.push(format!(
                    "Current expert prefetch worker bounds its ready queue by count (128), not bytes; per-expert size here is {} MiB.",
                    inv.per_expert_bytes / (1024 * 1024)
                ));
                (
                    Verdict::FitsTiered,
                    spine + expert_hot_bytes.min(budget - spine),
                    routed + expert_hot_bytes,
                )
            } else if dense_bytes <= budget.saturating_sub(kv_pool_bytes) {
                (Verdict::ReduceBatchOrContext, spine, expert_hot_bytes)
            } else {
                notes.push(
                    "Native packed weights alone exceed the device budget; layer-wise streaming or CPU rows are required."
                        .to_string(),
                );
                (Verdict::DenseExceedsVram, spine, inv.raw_total_bytes + expert_hot_bytes)
            }
        }
    };

    // Weight-replica plane: batch GEMMs build per-tensor q8/f16 replicas
    // only when the runtime all-or-nothing gate admits the full set. Mirror
    // the gate arithmetic so the estimate includes the plane the fast path
    // actually consumes. MoE models never build replicas. Observed
    // wide-chunk prefill is q8-dominated (tails rarely fall below the q8
    // batch threshold), so the predicted plane is the q8 footprint when that
    // gate opens; the f16 footprint only when q8 does not fit but f16 does.
    let replica_q8_bytes = inv.f16_weight_bytes / 2;
    let replica_f16_bytes = inv.f16_weight_bytes;
    let mut replica_bytes = 0u64;
    if routed == 0 {
        if let Some(budget) = opts.vram_budget_bytes {
            let fixed = dense_bytes
                .saturating_add(kv_pool_bytes)
                .saturating_add(workspace.total_bytes)
                .saturating_add((opts.expert_cache_mb as u64).saturating_mul(1024 * 1024))
                .saturating_add(512 * 1024 * 1024);
            let avail = budget.saturating_sub(fixed);
            if replica_q8_bytes <= avail {
                replica_bytes = replica_q8_bytes;
            } else if replica_f16_bytes <= avail {
                replica_bytes = replica_f16_bytes;
            }
            if replica_bytes > 0 {
                notes.push(format!(
                    "Weight-replica plane predicted OPEN: +{:.2} GiB batch replicas on top of packed weights (worst-case mixed q8+f16 usage adds up to {:.2} GiB).",
                    replica_bytes as f64 / 1073741824.0,
                    (replica_q8_bytes + replica_f16_bytes) as f64 / 1073741824.0,
                ));
            } else {
                notes.push(format!(
                    "Weight-replica plane predicted CLOSED: q8 needs {:.2} GiB, f16 {:.2} GiB, headroom after mandatory consumers {:.2} GiB -- batch prefill falls back to quantized dp4a kernels.",
                    replica_q8_bytes as f64 / 1073741824.0,
                    replica_f16_bytes as f64 / 1073741824.0,
                    avail as f64 / 1073741824.0,
                ));
            }
        }
    }
    device_resident_estimate = device_resident_estimate.saturating_add(replica_bytes);

    if !opts.kv_int8 {
        notes.push(format!(
            "KV mode f32: {:.1} MiB per slot at ctx={}; int8 would be ~4x smaller (lossy).",
            kv_per_slot_bytes as f64 / 1048576.0,
            opts.ctx
        ));
    } else {
        notes.push(format!(
            "KV mode int8: {:.1} MiB per slot at ctx={} (lossy, verify text parity).",
            kv_per_slot_bytes as f64 / 1048576.0,
            opts.ctx
        ));
    }
    notes.push(format!(
        "Workspace assumes batch cap max(prefill_chunk={}, slots={}) = {} rows; scores/probs are sized for the whole ctx.",
        opts.prefill_chunk, opts.slots, workspace.batch_rows
    ));
    notes.push(
        "This is a preflight estimate from metadata: actual CUDA high-water can be larger (transient dequant source+destination); the weight-replica plane is modeled separately."
            .to_string(),
    );
    if inv.routed_expert_bytes > 0 {
        notes.push(format!(
            "Routed experts: {:.2} GiB total, {:.2} MiB per expert, top-{} per layer (per-slot batching reuses only the active rows).",
            routed as f64 / 1073741824.0,
            inv.per_expert_bytes as f64 / 1048576.0,
            inv.n_expert_used
        ));
    }
    if let Some(host) = opts.host_budget_bytes {
        if host > 0 && host_estimate > host {
            notes.push(format!(
                "Host estimate {:.2} GiB exceeds host budget {:.2} GiB; page cache and worker copies are not counted as free.",
                host_estimate as f64 / 1073741824.0,
                host as f64 / 1073741824.0
            ));
        }
    }

    MemoryPlan {
        inventory: inv,
        options: opts,
        kv_per_slot_bytes,
        kv_pool_bytes,
        workspace,
        expert_hot_bytes,
        replica_bytes,
        replica_q8_bytes,
        replica_f16_bytes,
        device_resident_estimate,
        host_estimate,
        verdict,
        notes,
    }
}

pub fn mib(v: u64) -> String {
    format!("{:.1} MiB", v as f64 / 1048576.0)
}

pub fn render_text(p: &MemoryPlan) -> String {
    use std::fmt::Write;
    let inv = &p.inventory;
    let mut s = String::new();
    let _ = writeln!(s, "model      : arch {} | {} layers | embd {} | heads {}/{} | hd {} | ff {} | vocab {}",
        inv.arch, inv.layers, inv.n_embd, inv.n_head, inv.n_head_kv, inv.head_dim, inv.n_ff, inv.vocab);
    if inv.n_expert > 0 {
        let _ = writeln!(s, "moe        : {} experts, top-{}, expert_ff {}",
            inv.n_expert, inv.n_expert_used, inv.expert_ff);
    }
    let _ = writeln!(s, "file       : {} ({} bytes), tensors {}",
        mib(inv.file_bytes), inv.file_bytes, inv.tensor_count);
    let _ = writeln!(s, "packed raw : {}", mib(inv.raw_total_bytes));
    let _ = writeln!(s, "  embedding {} | head {} | attention {} | dense ffn {}",
        mib(inv.embedding_bytes), mib(inv.output_head_bytes),
        mib(inv.attention_bytes), mib(inv.dense_ffn_bytes));
    let _ = writeln!(s, "  router {} | shared expert {} | norms {} | other {}",
        mib(inv.router_bytes), mib(inv.shared_expert_bytes), mib(inv.norm_bytes), mib(inv.other_bytes));
    if inv.n_expert > 0 {
        let _ = writeln!(s, "  routed experts {} total | {} per expert",
            mib(inv.routed_expert_bytes), mib(inv.per_expert_bytes));
    }
    let _ = writeln!(s, "largest tensor: {}", mib(inv.max_tensor_bytes));
    let _ = writeln!(s, "kv         : {} per slot × {} = {} ({})",
        mib(p.kv_per_slot_bytes), p.options.slots.max(1), mib(p.kv_pool_bytes),
        if p.options.kv_int8 { "int8" } else { "f32" });
    let w = &p.workspace;
    let _ = writeln!(s, "workspace  : {} rows, ctx {} -> {} (activations {} | scores {} | probs {} | logits stage {} | attn f16 scratch est {})",
        w.batch_rows, p.options.ctx, mib(w.total_bytes), mib(w.activation_bytes),
        mib(w.scores_bytes), mib(w.probs_bytes), mib(w.logits_stage_bytes),
        mib(w.attention_f16_scratch_bytes));
    let _ = writeln!(s, "expert hot : {} (expert-cache-mb {})", mib(p.expert_hot_bytes), p.options.expert_cache_mb);
    let _ = writeln!(s, "device est : {} | host est : {}",
        mib(p.device_resident_estimate), mib(p.host_estimate));
    let _ = writeln!(s, "verdict    : {}", p.verdict.name());
    for n in &p.notes {
        let _ = writeln!(s, "note       : {n}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_inv() -> ModelInventory {
        ModelInventory {
            arch: "qwen2".into(),
            layers: 28,
            n_embd: 3584,
            n_head: 28,
            n_head_kv: 4,
            head_dim: 128,
            n_ff: 18944,
            n_expert: 0,
            n_expert_used: 0,
            expert_ff: 18944,
            vocab: 151936,
            raw_total_bytes: 4_000_000_000,
            dense_ffn_bytes: 3_000_000_000,
            attention_bytes: 800_000_000,
            embedding_bytes: 200_000_000,
            ..Default::default()
        }
    }

    #[test]
    fn kv_formulas_match_layout() {
        let inv = fake_inv();
        // 28 layers * 2 * (4*128) * 4B * 4096 = 448 MiB
        assert_eq!(kv_bytes_per_slot(&inv, 4096, false), 448 * 1024 * 1024);
        let small = kv_bytes_per_slot(&inv, 4096, true);
        assert!(small < 120 * 1024 * 1024 && small > 100 * 1024 * 1024);
    }

    #[test]
    fn classify_covers_layer_tensors() {
        assert_eq!(classify("token_embd.weight"), "embedding");
        assert_eq!(classify("output.weight"), "output_head");
        assert_eq!(classify("blk.3.attn_q.weight"), "attention");
        assert_eq!(classify("blk.3.ffn_up.weight"), "dense_ffn");
        assert_eq!(classify("blk.3.ffn_gate_inp.weight"), "router");
        assert_eq!(classify("blk.3.ffn_gate_exps.weight"), "routed_expert");
        assert_eq!(classify("blk.3.ffn_gate_shexp.weight"), "shared_expert");
        assert_eq!(classify("blk.3.attn_norm.weight"), "norm");
    }

    #[test]
    fn verdict_separates_resident_from_tiered() {
        let mut inv = fake_inv();
        let opts = MemoryOptions {
            ctx: 4096,
            slots: 1,
            prefill_chunk: 512,
            attn_scap: Some(64),
            kv_int8: false,
            expert_cache_mb: 512,
            vram_budget_bytes: Some(24 * 1024 * 1024 * 1024),
            host_budget_bytes: None,
        };
        let p = plan(inv.clone(), opts.clone());
        assert_eq!(p.verdict, Verdict::FitsResident);
        assert_eq!(p.kv_pool_bytes, 448 * 1024 * 1024);

        inv.routed_expert_bytes = 30 * 1024 * 1024 * 1024;
        inv.raw_total_bytes += inv.routed_expert_bytes;
        let p = plan(inv.clone(), opts.clone());
        assert_eq!(p.verdict, Verdict::FitsTiered);
        assert!(p.expert_hot_bytes <= 512 * 1024 * 1024);

        inv.routed_expert_bytes = 0;
        inv.dense_ffn_bytes = 24 * 1024 * 1024 * 1024;
        inv.raw_total_bytes = 26 * 1024 * 1024 * 1024;
        let p = plan(inv, opts);
        assert_eq!(p.verdict, Verdict::DenseExceedsVram);
    }

    #[test]
    fn workspace_scales_with_batch_and_context() {
        let inv = fake_inv();
        let mut opts = MemoryOptions {
            ctx: 4096,
            slots: 1,
            prefill_chunk: 512,
            attn_scap: Some(64),
            kv_int8: false,
            expert_cache_mb: 512,
            vram_budget_bytes: None,
            host_budget_bytes: None,
        };
        let a = estimate_workspace(&inv, &opts);
        // A03: scores are capped at scap (default 64) rows, not full width.
        assert_eq!(a.scores_bytes, 64 * 28 * 4096 * 4);
        opts.prefill_chunk = 128;
        let b = estimate_workspace(&inv, &opts);
        assert!(b.total_bytes < a.total_bytes);
        assert_eq!(b.batch_rows, 128);
    }

    #[test]
    fn workspace_rows_cover_mixed_step_and_scap_boundary() {
        let inv = fake_inv();
        let base = MemoryOptions {
            ctx: 4096,
            slots: 1,
            prefill_chunk: 512,
            attn_scap: Some(64),
            kv_int8: false,
            expert_cache_mb: 512,
            vram_budget_bytes: None,
            host_budget_bytes: None,
        };
        // Mixed-step worst case: one chunk plus the remaining decode slots.
        let o = MemoryOptions { slots: 8, prefill_chunk: 64,
            attn_scap: Some(64), ..base };
        let w = estimate_workspace(&inv, &o);
        assert_eq!(w.batch_rows, 64 + 8 - 1);
        // scap boundary: rows 63/64/65 — scores stop growing at 64.
        for (chunk, want_rows) in [(63usize, 63u64), (64, 64), (65, 65)] {
            let o = MemoryOptions { slots: 1, prefill_chunk: chunk,
            attn_scap: Some(64), ..base };
            let w = estimate_workspace(&inv, &o);
            assert_eq!(w.batch_rows, want_rows as usize);
            let want_scap = want_rows.min(64) as u64;
            assert_eq!(w.scores_bytes, want_scap * inv.n_head as u64 * 4096 * 4,
                "chunk {chunk} scores must follow min(rows, 64)");
        }
        // The cpuacc plane is counted: five embd planes, not four.
        let o = MemoryOptions { slots: 1, prefill_chunk: 64,
            attn_scap: Some(64), ..base };
        let w = estimate_workspace(&inv, &o);
        let es = inv.n_embd as u64;
        let nhd = (inv.n_head * inv.head_dim) as u64;
        let nkd = (inv.n_head_kv * inv.head_dim) as u64;
        let nff = inv.n_ff as u64;
        assert_eq!(w.activation_bytes, 64 * (5 * es + 2 * nhd + 2 * nkd + 3 * nff) * 4);
    }
}
