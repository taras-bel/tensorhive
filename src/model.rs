// model.rs — GGUF model configuration, tensor table and quantized matvec.

use crate::gguf::{Gguf, TensorInfo};
use crate::gpu::{Device, Gpu};
use crate::quant;
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub vocab: usize,
    /// Explicit head sizes when they differ from n_embd/n_head (Qwen4, MLA).
    pub key_len: Option<usize>,
    pub value_len: Option<usize>,
    /// NeoX-style rope pairing (x[j], x[j+hd/2]) instead of the llama-family
    /// adjacent pairs (x[2j], x[2j+1]). GGUF conversion permutes q/k weights
    /// only for llama-arch models; qwen/gptneox/falcon/phi ship unpermuted
    /// weights and need the rotate-half pairing. The wrong pairing silently
    /// corrupts attention at every position > 0 (position 0 is rotation
    /// invariant, so models still produce fluent-looking garbage).
    pub rope_neox: bool,
    /// rope frequency scaling: "none"/"linear"/"llama3" (yarn unsupported).
    /// factor <= 1.0 means no scaling. llama3 is wavelength-dependent:
    /// freq divided by factor for wavelengths above orig_len/low_freq,
    /// untouched below orig_len/high_freq, smooth interpolation between.
    pub rope_scale_type: String,
    pub rope_factor: f32,
    pub rope_low_freq: f32,
    pub rope_high_freq: f32,
    pub rope_orig_len: f32,
    /// MoE routing: renormalize the selected expert weights to sum to 1.
    /// Mixtral always does (and its GGUFs carry no key — hardcoded by arch);
    /// qwen2moe does NOT (norm_topk_prob=false), qwen3moe does. Wrong choice
    /// scales every expert contribution by up to ~2-3x for high-topk archs.
    pub expert_weights_norm: bool,
    /// DeepSeek-style constant multiplier on routing weights (1.0 = none).
    pub expert_weights_scale: f32,
    /// Sliding-window attention size (0 = full attention on every layer).
    /// Gemma2/3, Mistral, some long-context qwen2. Layers alternate with
    /// full-attention layers per swa_pattern.
    pub sliding_window: usize,
    /// Sliding-window pattern: layers where `il % swa_pattern == swa_pattern - 1`
    /// are global (full attention, global rope theta), the rest are local
    /// (sliding window, swa rope theta). Gemma3 uses 6 (5 local : 1 global).
    pub swa_pattern: usize,
    /// rope theta for sliding-window (local) layers — gemma3 uses 10k locally
    /// vs 1M globally. Equals rope_theta when the arch has no split.
    pub rope_theta_swa: f32,
    /// FFN activation: "silu" (llama/qwen/mixtral default) or "gelu" (gemma
    /// family, exact erf per llama.cpp ggml_gelu semantics).
    pub activation: String,
    /// Multiplier applied to token embeddings at lookup: gemma scales by
    /// sqrt(n_embd) at runtime (NOT folded into the GGUF weights); 1.0 elsewhere.
    pub embedding_scale: f32,
}

impl Config {
    fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .get_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        let get = |k: &str| -> Option<u64> { g.get_u64(&format!("{arch}.{k}")) };
        let n_layer = get("block_count").context("missing block_count")? as usize;
        let n_embd = get("embedding_length").context("missing embedding_length")? as usize;
        let n_head = get("attention.head_count").context("missing attention.head_count")? as usize;
        let n_head_kv = get("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        // Some architectures have no dense FFN (pure MoE) or use a different
        // key; fall back instead of refusing to load metadata.
        let n_ff = get("feed_forward_length")
            .or_else(|| get("expert_shared_feed_forward_length"))
            .or_else(|| get("expert_feed_forward_length"))
            .context("missing feed_forward_length")? as usize;
        let n_expert = get("expert_count").unwrap_or(0) as usize;
        let n_expert_used = get("expert_used_count").unwrap_or(0) as usize;
        let expert_ff = get("expert_feed_forward_length").unwrap_or(n_ff as u64) as usize;
        // rope.freq_base is a FLOAT32 in the GGUF spec (Mixtral ships 1e6).
        // Reading it through the integer accessor silently dropped it and
        // every position > 0 rotated with theta=10000 — 100x off — which
        // corrupts attention in all layers while leaving position 0 exact.
        let rope_theta = g
            .get_f32(&format!("{arch}.rope.freq_base"))
            .or_else(|| get("rope.freq_base").map(|v| v as f32))
            .unwrap_or(10_000.0);
        let eps = g
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let key_len = get("attention.key_length")
            .map(|v| v as usize)
            .or_else(|| {
                // Some architectures omit the metadata; the projection shape
                // is authoritative (Qwen3 has head_dim != n_embd/n_head).
                g.tensor("blk.0.attn_q.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|d| d as usize / n_head.max(1))
            })
            .filter(|v| *v > 0);
        let value_len = get("attention.value_length")
            .map(|v| v as usize)
            .or_else(|| {
                g.tensor("blk.0.attn_v.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|d| d as usize / n_head_kv.max(1))
            })
            .filter(|v| *v > 0);
        // vocab from token_embd dims [n_embd, vocab]
        let emb = g.tensor("token_embd.weight").context("missing token_embd.weight")?;
        let vocab = *emb.dims.get(1).context("token_embd has no vocab dim")? as usize;
        let rope_neox = matches!(
            arch.as_str(),
            "qwen2" | "qwen2moe" | "qwen2vl" | "qwen3" | "qwen3moe"
                | "gptneox" | "gptj" | "gpt2" | "falcon" | "phi" | "phi2" | "phi3"
                | "stablelm" | "openelm" | "olmo" | "olmo2" | "gemma" | "gemma2" | "gemma3"
        );
        let rope_scale_type = g
            .get_str(&format!("{arch}.rope.scaling.type"))
            .unwrap_or("none")
            .to_string();
        let rope_factor = g
            .get_f32(&format!("{arch}.rope.scaling.factor"))
            .unwrap_or(1.0);
        let rope_low_freq = g
            .get_f32(&format!("{arch}.rope.scaling.low_freq_factor"))
            .unwrap_or(1.0);
        let rope_high_freq = g
            .get_f32(&format!("{arch}.rope.scaling.high_freq_factor"))
            .unwrap_or(4.0);
        let rope_orig_len = g
            .get_f32(&format!("{arch}.rope.scaling.original_context_length"))
            .or_else(|| get("rope.scaling.original_context_length").map(|v| v as f32))
            .unwrap_or(8192.0);
        if rope_scale_type != "none" && rope_scale_type != "linear" && rope_scale_type != "llama3" {
            eprintln!("[model] WARNING: rope scaling type '{rope_scale_type}' unsupported — rope will be wrong past the original context length");
        }
        let expert_weights_norm = match g.get(&format!("{arch}.expert_weights_norm")) {
            Some(crate::gguf::MetaValue::Bool(b)) => *b,
            // Mixtral-family ggufs converted by llama.cpp carry arch "llama"
            // with llama.expert_count keys -- there is no separate "mixtral"
            // gguf arch. llama.cpp hardcodes norm_w=true for them, and both
            // reference implementations (HF modeling_mixtral, mistral-inference)
            // renormalize; without this fallback the MoE contribution silently
            // shrinks to the raw softmax mass (~25% at near-uniform routing).
            _ => arch == "mixtral" || arch == "qwen3moe" || arch == "grok"
                || (arch == "llama" && n_expert > 0),
        };
        let expert_weights_scale = g
            .get_f32(&format!("{arch}.expert_weights_scale"))
            .unwrap_or(1.0);
        let sliding_window = get("attention.sliding_window").unwrap_or(0) as usize;
        let swa_pattern = get("attention.sliding_window_pattern")
            .unwrap_or(if sliding_window > 0 && arch.starts_with("gemma") { 6 } else { 0 }) as usize;
        // Local layers of hybrid-SWA archs use a different rope base than the
        // global ones (gemma3: 10k local / 1M global). The GGUF key is often
        // absent — llama.cpp hardcodes the same 10k default.
        let rope_theta_swa = g
            .get_f32(&format!("{arch}.rope.freq_base_swa"))
            .unwrap_or(10_000.0);
        let activation = if arch.starts_with("gemma") { "gelu" } else { "silu" }.to_string();
        let embedding_scale = if arch.starts_with("gemma") {
            (n_embd as f32).sqrt()
        } else {
            1.0
        };
        Ok(Self {
            sliding_window,
            swa_pattern,
            rope_theta_swa,
            activation,
            embedding_scale,
            arch,
            rope_neox: if std::env::var("TENSORHIVE_ROPE_LLAMA").is_ok() { false } else if std::env::var("TENSORHIVE_ROPE_NEOX").is_ok() { true } else { rope_neox },
            rope_scale_type,
            expert_weights_norm,
            expert_weights_scale,
            rope_factor,
            rope_low_freq,
            rope_high_freq,
            rope_orig_len,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            n_ff,
            n_expert,
            n_expert_used,
            expert_ff,
            rope_theta,
            eps,
            vocab,
            key_len,
            value_len,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.key_len.unwrap_or(self.n_embd / self.n_head)
    }
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.n_expert_used > 0
    }
    /// Sliding-window (local) layer? dense_first=false semantics matching
    /// llama.cpp: `il % pattern < pattern - 1` is local; layers where
    /// `il % pattern == pattern - 1` are global full-attention.
    pub fn is_swa(&self, l: usize) -> bool {
        self.sliding_window > 0
            && self.swa_pattern > 0
            && l % self.swa_pattern < self.swa_pattern - 1
    }
    /// rope theta for a layer — split for hybrid-SWA archs.
    pub fn rope_theta_layer(&self, l: usize) -> f32 {
        if self.is_swa(l) { self.rope_theta_swa } else { self.rope_theta }
    }
    pub fn params_estimate(&self, tensors: &[TensorInfo]) -> u64 {
        tensors
            .iter()
            .map(|t| t.dims.iter().product::<u64>())
            .sum()
    }
}

pub struct Model {
    pub gguf: Gguf,
    pub cfg: Config,
    pub tok: Tokenizer,
    pub gpu: Option<Gpu>,
    /// Fraction of each matvec's rows sent to the GPU (rest runs on CPU
    /// concurrently). 1.0 = GPU only, 0.0 = CPU only.
    pub gpu_share: f32,
    tensors: HashMap<String, TensorInfo>,
    small: HashMap<String, Vec<f32>>,
}

impl Model {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_device(path, Device::Cpu)
    }

    /// Open a model and optionally bring up CUDA/OpenCL for its large matvecs.
    pub fn open_device(path: &Path, device: Device) -> Result<Self> {
        Self::open_device_shares(path, device, 1.0, 0.82)
    }

    /// Full control: `gpu_share` partitions matvec rows between GPU and CPU,
    /// `vram_share` caps how much of the free device memory the weight cache
    /// may reserve.
    pub fn open_device_shares(
        path: &Path,
        device: Device,
        gpu_share: f32,
        vram_share: f32,
    ) -> Result<Self> {
        let gpu = Gpu::create_with(device, vram_share);
        let gguf = Gguf::open(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let tensors: HashMap<String, TensorInfo> = gguf
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();
        let mut small = HashMap::new();
        for t in gguf.tensors.iter() {
            // Cache 1-D vectors (norms, biases) and the small MoE router.
            // Routers are 2-D but tiny (n_expert x embd); on a tiered model
            // they are read every layer of every token, and demand-paging
            // them back in costs far more than the few MB of RAM they need.
            let elems: u64 = t.dims.iter().product();
            let cacheable = (t.dims.len() == 1 && t.dims[0] as usize <= 1_000_000)
                || (t.dims.len() == 2 && elems <= 1_000_000 && t.name.contains("ffn_gate_inp"));
            if cacheable {
                if let Ok(v) = gguf.tensor_f32(t) {
                    small.insert(t.name.clone(), v);
                }
            }
        }
        Ok(Self {
            gguf,
            cfg,
            tok,
            gpu,
            gpu_share: gpu_share.clamp(0.0, 1.0),
            tensors,
            small,
        })
    }

    pub fn device_description(&self) -> String {
        match &self.gpu {
            Some(g) => g.description(),
            None => "cpu".to_string(),
        }
    }

    /// Refuse to run architectures whose forward pass this engine lacks,
    /// naming exactly what is missing instead of failing on a random tensor.
    /// Unified compatibility scan (A10+A13+C07): every rejection names the
    /// tensor or metadata key that forced it, and nothing unsupported may
    /// reach the first token silently. TENSORHIVE_UNSAFE_RUN=1 downgrades
    /// semantic rejections to warnings for research use; structural ones
    /// (hybrid architectures, missing per-layer tensors) stay fatal because
    /// the forward pass would panic rather than degrade.
    pub fn check_runnable(&self) -> Result<()> {
        let unsafe_run = std::env::var("TENSORHIVE_UNSAFE_RUN").is_ok();
        let mut semantic_rejects: Vec<String> = Vec::new();
        if self.cfg.arch == "qwen4exp" {
            bail!(
                "Qwen4 (qwen4exp) combines hybrid SSM/GDN layers, QSA compressed \
                 attention, hyper-connections and PLE n-gram embeddings; this engine \
                 can read and inspect the GGUF but does not implement that forward pass"
            );
        }
        // Hybrid architectures mix attention with SSM/GDN/linear layers, so
        // the plain attention tensor set is absent for some layers. Refuse up
        // front instead of failing later on a missing tensor mid-forward.
        if !self.has("blk.0.attn_q.weight") && self.has("blk.0.attn_norm.weight") {
            bail!(
                "architecture '{}' is a hybrid (no blk.0.attn_q.weight); this engine \
                 implements dense/MoE transformer attention only and can inspect \
                 this GGUF but not run it",
                self.cfg.arch
            );
        }
        // --- per-layer tensor and bias scan (A10/A13) -----------------
        // Not just layer 0: a model with a plain first layer and an
        // unsupported operation deeper in must be rejected all the same.
        for l in 0..self.cfg.n_layer {
            for required in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                if !self.has(&format!("blk.{l}.{required}")) {
                    bail!(
                        "layer {l} is missing blk.{l}.{required}: hybrid or nonstandard \
                         architecture — this engine implements dense/MoE transformer \
                         attention only"
                    );
                }
            }
            if self.cfg.is_moe() {
                if !self.has(&format!("blk.{l}.ffn_gate_inp.weight")) {
                    bail!("layer {l} is missing the MoE router blk.{l}.ffn_gate_inp.weight");
                }
            } else {
                for required in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    if !self.has(&format!("blk.{l}.{required}")) {
                        bail!(
                            "layer {l} is missing blk.{l}.{required}: ungated or nonstandard \
                             FFN is not implemented"
                        );
                    }
                }
            }
            // Biases the forward pass cannot apply (A10). Q/K/V biases ARE
            // implemented in both CPU and device paths; these are not:
            for suffix in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias", "attn_output.bias"] {
                if self.has(&format!("blk.{l}.{suffix}")) {
                    semantic_rejects.push(format!(
                        "blk.{l}.{suffix}: FFN/output-projection biases are not applied \
                         by any forward path"
                    ));
                }
            }
            // Router correction bias (DeepSeek-style aux-free balancing) is a
            // different operation from an FFN bias — selection-time addition
            // to routing logits — and is likewise not implemented.
            for suffix in ["ffn_gate_inp.bias", "exp_weights_b.weight"] {
                if self.has(&format!("blk.{l}.{suffix}")) {
                    semantic_rejects.push(format!(
                        "blk.{l}.{suffix}: router correction bias is not implemented \
                         (routing would ignore it)"
                    ));
                }
            }
        }

        // --- semantic registry scan (C07) -------------------------------
        if !matches!(
            self.cfg.rope_scale_type.as_str(),
            "none" | "linear" | "llama3" | ""
        ) {
            semantic_rejects.push(format!(
                "{}.rope.scaling.type='{}': only none/linear/llama3 are implemented \
                 (yarn and others would silently misrotate past the original context)",
                self.cfg.arch, self.cfg.rope_scale_type
            ));
        }
        const KNOWN_ARCHS: &[&str] = &[
            "llama", "mistral", "mixtral", "qwen2", "qwen2moe", "qwen2vl", "qwen3",
            "qwen3moe", "gemma", "gemma2", "gemma3", "gptneox", "gptj", "gpt2",
            "falcon", "phi", "phi2", "phi3", "stablelm", "openelm", "olmo", "olmo2",
            "grok", "deepseek2",
        ];
        if !KNOWN_ARCHS.contains(&self.cfg.arch.as_str()) {
            semantic_rejects.push(format!(
                "general.architecture='{}' is not in the semantics registry: activation, \
                 norm type, rope pairing and embedding scaling would be guessed",
                self.cfg.arch
            ));
        }
        // gemma2-style logit softcapping is not implemented anywhere.
        for key in ["attention.logit_softcapping", "attention.final_logit_softcapping"] {
            if self
                .gguf
                .get_f32(&format!("{}.{key}", self.cfg.arch))
                .map(|v| v != 0.0)
                .unwrap_or(false)
            {
                semantic_rejects.push(format!(
                    "{}.{key}: softcapped attention/final logits are not implemented",
                    self.cfg.arch
                ));
            }
        }
        // Sliding window without a pattern: only gemma has the hardcoded 5:1
        // family rule; for anything else the local/global split is unknown.
        if self.cfg.sliding_window > 0 && self.cfg.swa_pattern == 0 {
            semantic_rejects.push(format!(
                "{}.attention.sliding_window={} without sliding_window_pattern: \
                 the local/global layer assignment is unknown for this family",
                self.cfg.arch, self.cfg.sliding_window
            ));
        }

        if !semantic_rejects.is_empty() {
            let msg = semantic_rejects.join("
  ");
            if unsafe_run {
                eprintln!(
                    "[model] WARNING: running with unsupported semantics (TENSORHIVE_UNSAFE_RUN):\n  {msg}"
                );
            } else {
                bail!(
                    "model uses semantics this engine does not implement; output would be \
                     wrong rather than absent. First problems:
  {msg}
\
                     Set TENSORHIVE_UNSAFE_RUN=1 to run anyway for research comparison."
                );
            }
        }
        self.print_operator_plan();
        Ok(())
    }

    /// The operator plan implied by the weight inventory (C02 second slice):
    /// which (operation, dtype, shape) combinations the forward pass will
    /// actually need. Matvec decode always happens; wide-batch matmul happens
    /// in chunked prefill on device. Norm/rope/attention/kv are dtype-fixed.
    pub fn operator_plan(&self) -> Vec<(crate::capreg::Op, crate::capreg::DType, crate::capreg::Shape)> {
        use crate::capreg::{DType, Op, Shape};
        let mut dtypes: Vec<DType> = Vec::new();
        for t in &self.gguf.tensors {
            let n = &t.name;
            let is_matmul_weight = (n.contains("attn_q")
                || n.contains("attn_k")
                || n.contains("attn_v")
                || n.contains("attn_output")
                || n.contains("ffn_gate")
                || n.contains("ffn_up")
                || n.contains("ffn_down")
                || n == "output.weight")
                && n.ends_with(".weight");
            if !is_matmul_weight {
                continue;
            }
            let dt = match crate::quant::type_name(t.dtype) {
                "F32" => DType::F32,
                "F16" => DType::F16,
                "Q4_0" => DType::Q4_0,
                "Q4_1" => DType::Q4_1,
                "Q5_0" => DType::Q5_0,
                "Q5_1" => DType::Q5_1,
                "Q8_0" => DType::Q8_0,
                "Q2_K" => DType::Q2K,
                "Q3_K" => DType::Q3K,
                "Q4_K" => DType::Q4K,
                "Q5_K" => DType::Q5K,
                "Q6_K" => DType::Q6K,
                _ => continue,
            };
            if !dtypes.contains(&dt) {
                dtypes.push(dt);
            }
        }
        let mut plan = Vec::new();
        for dt in &dtypes {
            plan.push((Op::Matvec, *dt, Shape::Decode1));
            plan.push((Op::Matmul, *dt, Shape::WideBatch));
        }
        plan.push((Op::Attention, DType::F32, Shape::Decode1));
        plan.push((Op::Attention, DType::F32, Shape::WideBatch));
        plan.push((Op::RmsNorm, DType::F32, Shape::Decode1));
        plan.push((Op::Rope, DType::F32, Shape::Decode1));
        plan.push((Op::KvStore, DType::F32, Shape::Decode1));
        plan
    }

    /// One compact stderr line with the operator plan's registry verdict
    /// (C07 target: the actual operator plan is printed for every model).
    /// Informational, never fatal — semantic rejections happened above.
    fn print_operator_plan(&self) {
        use crate::capreg::Backend;
        let plan = self.operator_plan();
        let cuda_family: &[Backend] = &[
            Backend::CudaDp4a,
            Backend::CudaCustom,
            Backend::CudaMmq,
            Backend::CudaCublas,
        ];
        let cpu_family: &[Backend] = &[Backend::CpuVnni, Backend::CpuSimd, Backend::CpuScalar];
        let (family, label): (&[Backend], &str) = match self.gpu.as_ref() {
            Some(crate::gpu::Gpu::Cuda(_)) => (cuda_family, "cuda"),
            Some(crate::gpu::Gpu::OpenCl(_)) => (&[Backend::OpenCl], "opencl"),
            _ => (cpu_family, "cpu"),
        };
        match crate::capreg::first_missing_any(&plan, family) {
            None => eprintln!(
                "[opplan] {} ops planned for {}: all accelerated on {}",
                plan.len(),
                self.cfg.arch,
                label
            ),
            Some((op, dt, shape, st)) => eprintln!(
                "[opplan] {} ops planned for {}: first non-accelerated on {} — {:?}/{:?}/{:?} is {:?}",
                plan.len(),
                self.cfg.arch,
                label,
                op,
                dt,
                shape,
                st
            ),
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// BOS to prepend, if any. Qwen-style models set BOS == EOS ==
    /// `<|endoftext|>`; prepending that marker changes the prompt, so it is
    /// treated as "no BOS" (llama.cpp does the same via add_bos_token).
    pub fn bos_token(&self) -> Option<u32> {
        if !self.tok.add_bos {
            return None;
        }
        match (self.tok.bos, self.tok.eos) {
            (Some(b), Some(e)) if b == e => None,
            (Some(b), _) => Some(b),
            _ => None,
        }
    }

    pub fn small(&self, name: &str) -> Option<&[f32]> {
        self.small.get(name).map(|v| v.as_slice())
    }

    /// y = W x for a tensor shaped [cols, rows...].
    ///
    /// The accelerator path (if enabled) keeps compressed copies of large
    /// matrices in VRAM. With `gpu_share < 1` a slice of the output rows goes
    /// to the GPU while the rest is computed on the CPU at the same time, so
    /// both devices work on one matvec (the share is a work partition, not a
    /// hardware utilization setting). On any GPU failure this falls back to
    /// the SIMD CPU row kernel.
        /// Matvec against the cached small tensors (router weights, norms).
    /// Falls back to the mmap path for anything not cached.
    pub fn matvec_small(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        if let Some(w) = self.small.get(name) {
            let t = self.tensor(name)?;
            let cols = t.dims[0] as usize;
            let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
            if x.len() == cols && w.len() == rows * cols {
                use rayon::prelude::*;
                return Ok((0..rows)
                    .into_par_iter()
                    .map(|r| crate::simd::dot(&w[r * cols..(r + 1) * cols], x))
                    .collect());
            }
        }
        self.matvec(name, x)
    }

    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let cols = t.dims[0] as usize;
        if x.len() != cols {
            bail!("{name}: expected input {cols}, got {}", x.len());
        }
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.gguf.tensor_bytes(t)?;
        let bs = quant::block_size(t.dtype).unwrap_or(1).max(1);
        let dtype = t.dtype;
        // Quantize the activation once for every integer-capable tensor; the
        // rows then share it instead of dequantizing each weight block.
        let int_act = if quant::has_int_path(dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let cpu_rows = |start: usize, end: usize| -> Vec<f32> {
            (start..end)
                .into_par_iter()
                .map_init(
                    || vec![0f32; bs],
                    |buf, r| match &int_act {
                        Some(act) => quant::dot_q8(dtype, &data[r * rb..(r + 1) * rb], act)
                            .unwrap_or(0.0),
                        None => quant::dot_buf(dtype, &data[r * rb..(r + 1) * rb], x, buf)
                            .unwrap_or(0.0),
                    },
                )
                .collect()
        };
        if let Some(gpu) = &self.gpu {
            let share = self.gpu_share.clamp(0.0, 1.0);
            let gpu_rows = ((rows as f64 * share as f64) as usize).min(rows);
            if gpu_rows >= rows {
                if let Some(y) = gpu.matvec(name, rows, cols, dtype, data, x) {
                    return Ok(y);
                }
            } else if gpu_rows > 0 {
                // Run the GPU slice and the CPU slice concurrently.
                let (gpu_part, cpu_part) = std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        gpu.matvec_rows(name, rows, cols, dtype, data, x, 0, gpu_rows)
                    });
                    let cpu_part = cpu_rows(gpu_rows, rows);
                    (h.join().unwrap_or(None), cpu_part)
                });
                if let Some(mut y) = gpu_part {
                    y.extend(cpu_part);
                    return Ok(y);
                }
            }
        }
        Ok(cpu_rows(0, rows))
    }

    /// CPU-only matvec: for tiny matrices (the MoE router is 8 rows) the
    /// device round-trip costs orders of magnitude more than the compute —
    /// measured 0.26 ms per routed token per layer vs microseconds here.
    pub fn matvec_cpu(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let cols = t.dims[0] as usize;
        if x.len() != cols {
            anyhow::bail!("{name}: expected input {cols}, got {}", x.len());
        }
        let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.gguf.tensor_bytes(t)?;
        let bs = quant::block_size(t.dtype).unwrap_or(1).max(1);
        use rayon::prelude::*;
        // F32 rows are contiguous fp32: dot them whole. The generic block
        // path dequantizes one scalar per call here (block size 1), which is
        // pure call overhead — the reason routing cost 0.26 ms per token.
        if t.dtype == 0 {
            return Ok((0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    let wf = unsafe {
                        std::slice::from_raw_parts(row.as_ptr() as *const f32, cols)
                    };
                    crate::simd::dot(wf, x)
                })
                .collect());
        }
        let int_act = if quant::has_int_path(t.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        Ok((0..rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| match &int_act {
                    Some(act) => quant::dot_q8(t.dtype, &data[r * rb..(r + 1) * rb], act)
                        .unwrap_or(0.0),
                    None => quant::dot_buf(t.dtype, &data[r * rb..(r + 1) * rb], x, buf)
                        .unwrap_or(0.0),
                },
            )
            .collect())
    }

    /// Embedding row for a token.
    pub fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let t = self.tensor("token_embd.weight")?;
        let cols = t.dims[0] as usize;
        let vocab = t.dims[1] as usize;
        let tok = token as usize;
        if tok >= vocab {
            bail!("token {token} out of range ({vocab})");
        }
        let rb = quant::nbytes(t.dtype, cols)?;
        let data = self.gguf.tensor_bytes(t)?;
        let mut out = vec![0f32; cols];
        quant::dequant(t.dtype, &data[tok * rb..(tok + 1) * rb], &mut out)?;
        Ok(out)
    }

    /// One expert matrix from a 3-D tensor [cols, rows, experts].
    #[allow(dead_code)]
    pub fn expert_matrix(&self, name: &str, expert: usize) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        if t.dims.len() != 3 {
            bail!("{name}: expected 3-D tensor");
        }
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let experts = t.dims[2] as usize;
        if expert >= experts {
            bail!("{name}: expert {expert} out of range");
        }
        let per = cols * rows;
        let bytes = quant::nbytes(t.dtype, per)?;
        let data = self.gguf.tensor_bytes(t)?;
        let mut out = vec![0f32; per];
        quant::dequant(
            t.dtype,
            &data[expert * bytes..(expert + 1) * bytes],
            &mut out,
        )?;
        Ok(out)
    }

    pub fn expert_byte_range(&self, name: &str, expert: usize) -> Result<(u64, u64)> {
        let t = self.tensor(name)?;
        let per = t.dims[0] as usize * t.dims[1] as usize;
        let bytes = quant::nbytes(t.dtype, per)? as u64;
        Ok((expert as u64 * bytes, bytes))
    }

    /// Raw quantized expert slice: (dtype, cols, rows, packed bytes).
    pub fn expert_matrix_raw(
        &self,
        name: &str,
        expert: usize,
    ) -> Result<(u32, usize, usize, &[u8])> {
        let t = self.tensor(name)?;
        if t.dims.len() != 3 {
            bail!("{name}: expected 3-D tensor");
        }
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let experts = t.dims[2] as usize;
        if expert >= experts {
            bail!("{name}: expert {expert} out of range");
        }
        let per = cols * rows;
        let bytes = quant::nbytes(t.dtype, per)?;
        let data = self.gguf.tensor_bytes(t)?;
        Ok((
            t.dtype,
            cols,
            rows,
            &data[expert * bytes..(expert + 1) * bytes],
        ))
    }

    /// Advise the OS to read a whole transformer layer ahead of use.
    /// Returns the number of bytes covered by the hint.
    pub fn prefetch_layer(&self, layer: usize) -> u64 {
        let prefix = format!("blk.{layer}.");
        let mut total = 0u64;
        for t in &self.gguf.tensors {
            if t.name.starts_with(&prefix) {
                let n: u64 = t.dims.iter().product();
                if let Ok(bytes) = crate::quant::nbytes(t.dtype, n as usize) {
                    self.gguf.advise_range(t, 0, bytes as u64);
                    total += bytes as u64;
                }
            }
        }
        total
    }
    pub fn weight_types(&self) -> Vec<(String, usize)> {        let mut m: HashMap<String, usize> = HashMap::new();
        for t in &self.gguf.tensors {
            *m.entry(quant::type_name(t.dtype).to_string()).or_default() += 1;
        }
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }
}
