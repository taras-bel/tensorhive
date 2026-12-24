//! DFlash2 draft-model runtime for Muse-Glimmer speculative decoding.
//!
//! Adapted from dflash2.rs (qwen4exp) with three structural differences:
//!   * weights load from the official GGUF drafter and stay in native Q4_K —
//!     matmuls run through gemv_q4_k_batchv3 with on-the-fly q8 activation
//!     quantization instead of BF16 gemv kernels (saves ~3.5GB of VRAM);
//!   * attention inside the noise block is non-causal (dflash.attention.causal=0):
//!     every block position attends to all block positions, not just predecessors;
//!   * hyperparameters come from GGUF metadata (dflash.* keys), not a json config.
//!
//! Numerics do not need to be bitwise against any reference: acceptance quality
//! is the only thing draft numerics affect, verification corrects everything else.

use anyhow::{bail, Context, Result};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use crate::cuda::{Cuda, DevBuf};
use crate::gguf::Gguf;

#[derive(Debug, Clone)]
pub struct MuseDfConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub theta: f32,
    pub window: usize,
    pub block: usize,
    pub mask_token: u32,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub target_layers: Vec<usize>,
}

impl MuseDfConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let getu = |key: &str| -> Result<usize> {
            g.get_u64(key)
                .map(|x| x as usize)
                .with_context(|| format!("missing dflash metadata {key}"))
        };
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            bail!("draft gguf arch {arch:?}, expected \"dflash\"");
        }
        let mut target_layers = Vec::new();
        if let Some(arr) = g.get_array("dflash.target_layers") {
            for v in arr {
                if let Some(x) = v.as_u64() {
                    target_layers.push(x as usize);
                }
            }
        }
        if target_layers.len() != 5 {
            bail!("dflash.target_layers len {} != 5", target_layers.len());
        }
        let causal = match g.metadata.get("dflash.attention.causal") {
            Some(crate::gguf::MetaValue::Bool(b)) => u64::from(*b),
            other => other.and_then(|v| v.as_u64()).unwrap_or(1),
        };
        if causal != 0 {
            bail!("causal dflash draft not supported by musedflash (causal={causal})");
        }
        Ok(Self {
            hidden: getu("dflash.embedding_length")?,
            layers: getu("dflash.block_count")?,
            heads: getu("dflash.attention.head_count")?,
            kv_heads: getu("dflash.attention.head_count_kv")?,
            head_dim: getu("dflash.attention.key_length")?,
            intermediate: getu("dflash.feed_forward_length")?,
            eps: g.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            theta: g.get_f32("dflash.rope.freq_base").unwrap_or(500000.0),
            window: getu("dflash.attention.sliding_window")?,
            block: getu("dflash.block_size")?,
            mask_token: g.get_u64("tokenizer.ggml.mask_token_id")
                .or_else(|| g.get_u64("dflash.mask_token_id"))
                .map(|x| x as u32)
                .context("missing mask token id")?,
            conv_kernel: getu("dflash.conv_kernel_size")?,
            conv_group: getu("dflash.conv_group_size")?,
            rank: getu("dflash.selector_rank")?,
            top_k: getu("dflash.selector_top_k")?,
            target_layers,
        })
    }
}

struct MfLayer {
    qkv: DevBuf, // Q4_K rows [qdim + 2*kvdim][hidden], q then k then v
    qkv_rows: usize,
    o: DevBuf,      // Q4_K [hidden][qdim]
    gateup: DevBuf, // Q4_K [2*ff][hidden]
    down: DevBuf,   // Q4_K [hidden][ff]
    conv_a_proj: DevBuf, // BF16 [4*groups][hidden]
    conv_f_proj: DevBuf,
    attn_norm: DevBuf,   // F32 [hidden]
    post_norm: DevBuf,
    q_norm: DevBuf, // F32 [hd]
    k_norm: DevBuf,
    base_a: DevBuf, // F32 [2][2][hidden] memory layout (side,k,h)
    base_f: DevBuf,
    kcache: DevBuf, // F32 ring [cap][nkv*hd]
    vcache: DevBuf,
}

struct MfWorkspace {
    tapin: DevBuf,   // fp32 [block][5*hidden]
    x: DevBuf,       // fp32 [block][hidden]
    xn: DevBuf,
    convx: DevBuf,
    dynp: DevBuf,    // fp32 [block][4*groups]
    qkv: DevBuf,     // fp32 [block][qkv_dim]
    qout: DevBuf,
    kout: DevBuf,
    attout: DevBuf,
    tmp: DevBuf,
    gateup: DevBuf,
    ffh: DevBuf,
    kvbuf: DevBuf,
    selh: DevBuf,    // fp32 [block-1][rank]
    logits: DevBuf,  // fp32 [block-1][vocab]
    cand_ids: DevBuf,
    cand_vals: DevBuf,
    part_ids: DevBuf,
    part_vals: DevBuf,
    q8: DevBuf,      // int8 quantized activations [block][maxcols]
    q8d: DevBuf,     // fp32 scales [block][maxcols/32]
    yq: DevBuf,      // mmq q8_1 DS4-layout quantized activations scratch
}

pub struct MuseDflash {
    pub cfg: MuseDfConfig,
    pred_cb: Vec<u8>,
    succ_cb: Vec<u8>,
    fc_w: DevBuf,       // Q4_K [hidden][5*hidden]
    enc_norm: DevBuf,   // F32 enc.output_norm (commit path)
    final_norm: DevBuf, // F32 output_norm (noise forward tail)
    sel_h: DevBuf,      // BF16 [rank][hidden]
    layers: Vec<MfLayer>,
    ws: MfWorkspace,
    head_ptr: *mut c_void, // target output.weight Q4_K device copy
    head_pad: DevBuf,  // row-padded copy of the target head (vocab_pad rows) for MMQ
    vocab: usize,
    vocab_pad: usize,
    cap: usize,
    mask_embed: Vec<f32>,
}

fn alloc(cu: &Cuda, bytes: usize, what: &str) -> Result<DevBuf> {
    let Some(buf) = cu.alloc_buf(bytes) else {
        bail!("device allocation failed for {what} ({bytes} bytes)");
    };
    Ok(buf)
}

fn upload_gguf_tensor(cu: &Cuda, g: &Gguf, name: &str) -> Result<DevBuf> {
    let t = g.tensor(name).with_context(|| format!("missing gguf tensor {name}"))?;
    let bytes = g.tensor_bytes(t)?;
    let buf = alloc(cu, bytes.len(), name)?;
    if !cu.upload_bytes(&buf, bytes) {
        bail!("upload failed for {name}");
    }
    Ok(buf)
}

fn upload_concat(cu: &Cuda, g: &Gguf, names: &[&str], what: &str) -> Result<DevBuf> {
    let mut bytes = Vec::new();
    for n in names {
        let t = g.tensor(n).with_context(|| format!("missing gguf tensor {n}"))?;
        bytes.extend_from_slice(g.tensor_bytes(t)?);
    }
    let buf = alloc(cu, bytes.len(), what)?;
    if !cu.upload_bytes(&buf, &bytes) {
        bail!("upload failed for {what}");
    }
    Ok(buf)
}

unsafe fn padd(ptr: *mut c_void, bytes: usize) -> *mut c_void {
    unsafe { (ptr as *mut u8).add(bytes) as *mut c_void }
}

fn host_bf16(bytes: &[u8], index: usize) -> f32 {
    let off = index * 2;
    if off + 2 > bytes.len() {
        return 0.0;
    }
    f32::from_bits(((bytes[off] as u32) | ((bytes[off + 1] as u32) << 8)) << 16)
}

fn q4k_row_bytes(cols: usize) -> usize {
    (cols / 256) * 144
}

impl MuseDflash {
    pub fn load(
        cu: &Cuda,
        gguf_path: &Path,
        head_ptr: *mut c_void,
        vocab: usize,
        mask_embed: Vec<f32>,
    ) -> Result<Self> {
        let g = Gguf::open(gguf_path)?;
        let cfg = MuseDfConfig::from_gguf(&g)?;
        if cfg.conv_kernel != 2 {
            bail!("conv_kernel {} unsupported (expected 2)", cfg.conv_kernel);
        }
        if cfg.head_dim != 128 || cfg.hidden % cfg.conv_group != 0 {
            bail!(
                "unsupported geometry hd{} hidden{} group{}",
                cfg.head_dim,
                cfg.hidden,
                cfg.conv_group
            );
        }
        if mask_embed.len() != cfg.hidden {
            bail!("mask embedding len {} != hidden {}", mask_embed.len(), cfg.hidden);
        }
        let h = cfg.hidden;
        let ff = cfg.intermediate;
        let groups = h / cfg.conv_group;
        let qdim = cfg.heads * cfg.head_dim;
        let kvdim = cfg.kv_heads * cfg.head_dim;
        let qkv_rows = qdim + 2 * kvdim;

        // quantized weight dtype sanity: all large matmul weights must be Q4_K
        // for the raw-upload batchv3 path.
        const GGML_TYPE_Q4K: u32 = 12;
        for name in ["fc.weight"] {
            let t = g.tensor(name).context("missing fc.weight")?;
            if t.dtype != GGML_TYPE_Q4K {
                bail!("{name} dtype {} != Q4_K", t.dtype);
            }
        }

        let fc_w = upload_gguf_tensor(cu, &g, "fc.weight")?;
        let enc_norm = upload_gguf_tensor(cu, &g, "enc.output_norm.weight")?;
        let final_norm = upload_gguf_tensor(cu, &g, "output_norm.weight")?;
        let sel_h = upload_gguf_tensor(cu, &g, "selector_hidden.weight")?;
        // selector codebooks stay on host: each draft walks gather only a few
        // dozen rank-256 rows, and the two tables are 103MB each in bf16.
        let pred_cb = {
            let t = g.tensor("selector_predecessor.weight").context("missing selector_predecessor")?;
            g.tensor_bytes(t)?.to_vec()
        };
        let succ_cb = {
            let t = g.tensor("selector_successor.weight").context("missing selector_successor")?;
            g.tensor_bytes(t)?.to_vec()
        };
        let expect_cb = vocab * cfg.rank * 2;
        if pred_cb.len() != expect_cb || succ_cb.len() != expect_cb {
            bail!(
                "selector codebook size {}/{} != expected {}",
                pred_cb.len(),
                succ_cb.len(),
                expect_cb
            );
        }

        let cap = cfg.window + 64;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("blk.{l}");
            for (n, _rows) in [
                (format!("{p}.attn_q.weight"), qdim),
                (format!("{p}.attn_k.weight"), kvdim),
                (format!("{p}.attn_v.weight"), kvdim),
                (format!("{p}.attn_output.weight"), h),
                (format!("{p}.ffn_gate.weight"), ff),
                (format!("{p}.ffn_up.weight"), ff),
                (format!("{p}.ffn_down.weight"), h),
            ] {
                let t = g.tensor(&n).with_context(|| format!("missing {n}"))?;
                if t.dtype != GGML_TYPE_Q4K {
                    bail!("{n} dtype {} != Q4_K", t.dtype);
                }
            }
            let qkv = upload_concat(
                &cu,
                &g,
                &[
                    &format!("{p}.attn_q.weight"),
                    &format!("{p}.attn_k.weight"),
                    &format!("{p}.attn_v.weight"),
                ],
                &format!("{p}.qkv"),
            )?;
            let o = upload_gguf_tensor(cu, &g, &format!("{p}.attn_output.weight"))?;
            let gateup = upload_concat(
                &cu,
                &g,
                &[
                    &format!("{p}.ffn_gate.weight"),
                    &format!("{p}.ffn_up.weight"),
                ],
                &format!("{p}.gateup"),
            )?;
            let down = upload_gguf_tensor(cu, &g, &format!("{p}.ffn_down.weight"))?;
            let conv_a_proj = upload_gguf_tensor(cu, &g, &format!("{p}.attn_conv_proj.weight"))?;
            let conv_f_proj = upload_gguf_tensor(cu, &g, &format!("{p}.ffn_conv_proj.weight"))?;
            let attn_norm = upload_gguf_tensor(cu, &g, &format!("{p}.attn_norm.weight"))?;
            let post_norm = upload_gguf_tensor(cu, &g, &format!("{p}.ffn_norm.weight"))?;
            let q_norm = upload_gguf_tensor(cu, &g, &format!("{p}.attn_q_norm.weight"))?;
            let k_norm = upload_gguf_tensor(cu, &g, &format!("{p}.attn_k_norm.weight"))?;
            let base_a = upload_gguf_tensor(cu, &g, &format!("{p}.attn_conv_base"))?;
            let base_f = upload_gguf_tensor(cu, &g, &format!("{p}.ffn_conv_base"))?;
            let kcache = alloc(cu, cap * kvdim * 4, &format!("layer{l} k ring"))?;
            let vcache = alloc(cu, cap * kvdim * 4, &format!("layer{l} v ring"))?;
            layers.push(MfLayer {
                qkv,
                qkv_rows,
                o,
                gateup,
                down,
                conv_a_proj,
                conv_f_proj,
                attn_norm,
                post_norm,
                q_norm,
                k_norm,
                base_a,
                base_f,
                kcache,
                vcache,
            });
        }

        let b = cfg.block;
        let maxcols = 5 * h; // fc input is the widest activation
        // MMQ tiled gemm needs rows % 128: vocab 202048 is not divisible, so
        // the head weights live in a row-padded device copy. The pad rows are
        // never scanned by the top-k kernels (scan limit is the real vocab).
        let vocab_pad = (vocab + 127) & !127;
        let rb = q4k_row_bytes(h);
        let head_pad = alloc(cu, vocab_pad * rb, "muse-df padded head")?;
        if !cu.copy_d2d(head_pad.ptr(), head_ptr as *const c_void, vocab * rb) {
            bail!("padded head copy failed");
        }
        if vocab_pad > vocab {
            let tail = (vocab_pad - vocab) * rb;
            let zeros = vec![0u8; tail];
            if !cu.upload_bytes_raw(unsafe { padd(head_pad.ptr(), vocab * rb) }, &zeros) {
                bail!("padded head tail zero failed");
            }
        }
        let ws = MfWorkspace {
            tapin: alloc(cu, b * 5 * h * 4, "muse-df tapin")?,
            x: alloc(cu, b * h * 4, "muse-df x")?,
            xn: alloc(cu, b * h * 4, "muse-df xn")?,
            convx: alloc(cu, b * h * 4, "muse-df convx")?,
            dynp: alloc(cu, b * 4 * groups * 4, "muse-df dynp")?,
            qkv: alloc(cu, b * qkv_rows * 4, "muse-df qkv")?,
            qout: alloc(cu, b * qdim * 4, "muse-df qout")?,
            kout: alloc(cu, b * kvdim * 4, "muse-df kout")?,
            attout: alloc(cu, b * qdim * 4, "muse-df attout")?,
            tmp: alloc(cu, b * h.max(ff) * 4, "muse-df tmp")?,
            gateup: alloc(cu, b * 2 * ff * 4, "muse-df gateup")?,
            ffh: alloc(cu, b * ff * 4, "muse-df ffh")?,
            kvbuf: alloc(cu, b * 2 * kvdim * 4, "muse-df kvbuf")?,
            selh: alloc(cu, (b - 1) * cfg.rank * 4, "muse-df selh")?,
            logits: alloc(cu, (b - 1) * vocab_pad * 4, "muse-df logits")?,
            cand_ids: alloc(cu, (b - 1) * cfg.top_k * 4, "muse-df cand ids")?,
            cand_vals: alloc(cu, (b - 1) * cfg.top_k * 4, "muse-df cand vals")?,
            part_ids: alloc(cu, (b - 1) * 32 * 16 * 4, "muse-df part ids")?,
            part_vals: alloc(cu, (b - 1) * 32 * 16 * 4, "muse-df part vals")?,
            q8: alloc(cu, b * maxcols, "muse-df q8")?,
            q8d: alloc(cu, b * (maxcols / 32) * 4, "muse-df q8d")?,
            yq: alloc(cu, ((maxcols + 511) & !511) / 128 * (b + 32) * 144, "muse-df yq")?,
        };
        Ok(Self {
            cfg,
            pred_cb,
            succ_cb,
            fc_w,
            enc_norm,
            final_norm,
            sel_h,
            layers,
            ws,
            head_ptr,
            head_pad,
            vocab,
            vocab_pad,
            cap,
            mask_embed,
        })
    }

    /// quantize npos rows of fp32 activations [npos][cols] into the q8/q8d
    /// workspace, then run gemv_q4_k_batchv3. y layout [npos][rows].
    fn gemv_q4k(
        &self,
        cu: &Cuda,
        w: *mut c_void,
        x: *mut c_void,
        y: *mut c_void,
        rows: usize,
        cols: usize,
        npos: usize,
    ) -> Result<()> {
        if cols % 256 != 0 {
            bail!("gemv_q4k cols {cols} not divisible by 256");
        }
        // Tensor-core MMQ path for wide batches: dp4a batchv3 is compute-bound
        // past width ~4 (measured ~200 GB/s-effective at batch 16 regardless of
        // weight re-streaming), while MMQ offloads the multiply work to tensor
        // cores. Small batches stay on the memory-optimal dp4a kernel.
        if npos >= 8 && rows % 128 == 0 {
            if !cu.mmq_quantize_ds4(x, std::ptr::null_mut(), self.ws.yq.ptr(), cols, npos, cols) {
                bail!("mmq_quantize_ds4 failed rows{rows} cols{cols} w{npos}");
            }
            if !cu.mmq_q4k(w, self.ws.yq.ptr(), y, rows, cols, npos) {
                bail!("mmq_q4k failed rows{rows} cols{cols} w{npos}");
            }
            return Ok(());
        }
        // quantize_q8_batch(x, qs, d, n, nvec): treats x as nvec vectors of
        // length n — npos rows of cols elements each.
        let mut a_x = x;
        let mut a_qs = self.ws.q8.ptr();
        let mut a_d = self.ws.q8d.ptr();
        let mut a_n = cols as i32;
        let mut a_nv = npos as i32;
        let mut qargs = [
            Cuda::arg_ptr(&mut a_x),
            Cuda::arg_ptr(&mut a_qs),
            Cuda::arg_ptr(&mut a_d),
            Cuda::arg_i32(&mut a_n),
            Cuda::arg_i32(&mut a_nv),
        ];
        let nwarps = npos * (cols / 32);
        let qgrid = ((nwarps + 7) / 8) as u32;
        if !cu.launch("quantize_q8_batch", qgrid, 256, 0, &mut qargs) {
            bail!("quantize_q8_batch launch failed");
        }
        let mut a_w = w;
        let mut a_q8 = self.ws.q8.ptr();
        let mut a_q8d = self.ws.q8d.ptr();
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_batch = npos as i32;
        let mut a_rb = q4k_row_bytes(cols) as i32;
        let mut a_nb = (cols / 256) as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_w),
            Cuda::arg_ptr(&mut a_q8),
            Cuda::arg_ptr(&mut a_q8d),
            Cuda::arg_ptr(&mut a_y),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_cols),
            Cuda::arg_i32(&mut a_batch),
            Cuda::arg_i32(&mut a_rb),
            Cuda::arg_i32(&mut a_nb),
        ];
        // batchv3 geometry: one warp per row, 4 warps per block.
        let grid = ((rows + 3) / 4) as u32;
        if !cu.launch("gemv_q4_k_batchv3", grid, 128, 0, &mut args) {
            bail!("gemv_q4_k_batchv3 launch failed rows{rows} cols{cols}");
        }
        Ok(())
    }

    /// bf16 weight gemv for the small conv projections — same kernel the
    /// qwen4 draft uses. x fp32 [npos][cols], y fp32 [npos][rows].
    fn gemv_bf16(
        &self,
        cu: &Cuda,
        w: *mut c_void,
        x: *mut c_void,
        y: *mut c_void,
        rows: usize,
        cols: usize,
        npos: usize,
    ) -> Result<()> {
        let mut a_w = w;
        let mut a_x = x;
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_np = npos as i32;
        let mut a_xs = cols as i32;
        let mut a_ys = rows as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_w),
            Cuda::arg_ptr(&mut a_x),
            Cuda::arg_ptr(&mut a_y),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_cols),
            Cuda::arg_i32(&mut a_np),
            Cuda::arg_i32(&mut a_xs),
            Cuda::arg_i32(&mut a_ys),
        ];
        let grid = rows as u32;
        let shared = (cols * 2) as u32;
        if !cu.launch("df_gemv_bf16", grid, 256, shared, &mut args) {
            bail!("df_gemv_bf16 launch failed rows{rows} cols{cols}");
        }
        Ok(())
    }

    fn rms(&self, cu: &Cuda, x: *mut c_void, w: &DevBuf, out: *mut c_void, rows: usize, n: usize) -> Result<()> {
        let mut a_x = x;
        let mut a_w = w.ptr();
        let mut a_o = out;
        let mut a_n = n as i32;
        let mut a_eps = self.cfg.eps;
        let mut args = [
            Cuda::arg_ptr(&mut a_x),
            Cuda::arg_ptr(&mut a_w),
            Cuda::arg_ptr(&mut a_o),
            Cuda::arg_i32(&mut a_n),
            Cuda::arg_f32(&mut a_eps),
        ];
        if !cu.launch("df_rms_norm", rows as u32, 256, 0, &mut args) {
            bail!("df_rms_norm launch failed");
        }
        Ok(())
    }

    fn dynconv(
        &self,
        cu: &Cuda,
        kernel: &str,
        x: *mut c_void,
        dynp: *mut c_void,
        base: *mut c_void,
        out: *mut c_void,
        rows: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let groups = h / self.cfg.conv_group;
        let mut a_x = x;
        let mut a_d = dynp;
        let mut a_b = base;
        let mut a_o = out;
        let mut a_rows = rows as i32;
        let mut a_n = h as i32;
        let mut a_g = self.cfg.conv_group as i32;
        let mut a_ld = (4 * groups) as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_x),
            Cuda::arg_ptr(&mut a_d),
            Cuda::arg_ptr(&mut a_b),
            Cuda::arg_ptr(&mut a_o),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_n),
            Cuda::arg_i32(&mut a_g),
            Cuda::arg_i32(&mut a_ld),
        ];
        let grid = (rows * h).div_ceil(256) as u32;
        if !cu.launch(kernel, grid, 256, 0, &mut args) {
            bail!("{kernel} launch failed");
        }
        Ok(())
    }

    fn qk_rope(&self, cu: &Cuda, layer: &MfLayer, rows: usize, pos0: usize) -> Result<()> {
        let c = &self.cfg;
        let mut a_qkv = self.ws.qkv.ptr();
        let mut a_qn = layer.q_norm.ptr();
        let mut a_kn = layer.k_norm.ptr();
        let mut a_qo = self.ws.qout.ptr();
        let mut a_ko = self.ws.kout.ptr();
        let mut a_rows = rows as i32;
        let mut a_pos = pos0 as i32;
        let qkvstride = c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim;
        let mut a_stride = qkvstride as i32;
        let mut a_nh = c.heads as i32;
        let mut a_nkv = c.kv_heads as i32;
        let mut a_hd = c.head_dim as i32;
        let mut a_theta = c.theta;
        let mut a_eps = c.eps;
        let mut args = [
            Cuda::arg_ptr(&mut a_qkv),
            Cuda::arg_ptr(&mut a_qn),
            Cuda::arg_ptr(&mut a_kn),
            Cuda::arg_ptr(&mut a_qo),
            Cuda::arg_ptr(&mut a_ko),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_pos),
            Cuda::arg_i32(&mut a_stride),
            Cuda::arg_i32(&mut a_nh),
            Cuda::arg_i32(&mut a_nkv),
            Cuda::arg_i32(&mut a_hd),
            Cuda::arg_f32(&mut a_theta),
            Cuda::arg_f32(&mut a_eps),
        ];
        let grid = (rows * (c.heads + c.kv_heads)) as u32;
        if !cu.launch("df_qknorm_rope", grid, 128, 0, &mut args) {
            bail!("df_qknorm_rope launch failed");
        }
        Ok(())
    }

    fn attention(&self, cu: &Cuda, layer: &MfLayer, rows: usize, pos0: usize) -> Result<()> {
        let c = &self.cfg;
        let qkvstride = c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim;
        let mut a_q = self.ws.qout.ptr();
        let mut a_k = self.ws.kout.ptr();
        let mut a_qkv = self.ws.qkv.ptr();
        let mut a_kc = layer.kcache.ptr();
        let mut a_vc = layer.vcache.ptr();
        let mut a_o = self.ws.attout.ptr();
        let mut a_rows = rows as i32;
        let mut a_pos = pos0 as i32;
        let mut a_stride = qkvstride as i32;
        let mut a_nh = c.heads as i32;
        let mut a_nkv = c.kv_heads as i32;
        let mut a_hd = c.head_dim as i32;
        let mut a_cap = self.cap as i32;
        let mut a_win = c.window as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_q),
            Cuda::arg_ptr(&mut a_k),
            Cuda::arg_ptr(&mut a_qkv),
            Cuda::arg_ptr(&mut a_kc),
            Cuda::arg_ptr(&mut a_vc),
            Cuda::arg_ptr(&mut a_o),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_pos),
            Cuda::arg_i32(&mut a_stride),
            Cuda::arg_i32(&mut a_nh),
            Cuda::arg_i32(&mut a_nkv),
            Cuda::arg_i32(&mut a_hd),
            Cuda::arg_i32(&mut a_cap),
            Cuda::arg_i32(&mut a_win),
        ];
        let grid = (rows * c.heads) as u32;
        // non-causal variant: positions attend to all in-block keys
        if !cu.launch("df_attn_nc", grid, 128, 0, &mut args) {
            bail!("df_attn_nc launch failed");
        }
        Ok(())
    }

    fn swiglu(&self, cu: &Cuda, rows: usize) -> Result<()> {
        let ff = self.cfg.intermediate;
        let mut a_g = self.ws.gateup.ptr();
        let mut a_o = self.ws.ffh.ptr();
        let mut a_rows = rows as i32;
        let mut a_ff = ff as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_g),
            Cuda::arg_ptr(&mut a_o),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_ff),
        ];
        let grid = (rows * ff).div_ceil(256) as u32;
        if !cu.launch("df_swiglu", grid, 256, 0, &mut args) {
            bail!("df_swiglu launch failed");
        }
        Ok(())
    }

    /// Commit target hidden taps for rows at absolute positions pos0..pos0+rows-1.
    /// `taps` is row-major [rows][5*hidden] fp32, ordered by target_layers.
    pub fn commit(&self, cu: &Cuda, taps: &[f32], pos0: usize, rows: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let width = 5 * h;
        if taps.len() != rows * width {
            bail!("commit taps len {} != rows{width}x{rows}", taps.len());
        }
        let qrows = c.heads * c.head_dim;
        let kvrows = 2 * c.kv_heads * c.head_dim;
        let mut done = 0usize;
        while done < rows {
            let n = (rows - done).min(c.block);
            let chunk = &taps[done * width..(done + n) * width];
            if !cu.upload(&self.ws.tapin, chunk) {
                bail!("commit tap upload failed");
            }
            // g = enc_norm(fc(taps)) — fc is Q4_K [h][5h]
            self.gemv_q4k(cu, self.fc_w.ptr(), self.ws.tapin.ptr(), self.ws.x.ptr(), h, width, n)?;
            self.rms(cu, self.ws.x.ptr(), &self.enc_norm, self.ws.xn.ptr(), n, h)?;
            for layer in &self.layers {
                // k/v projection from g: the kv rows of the fused qkv weight
                let kv_w = unsafe { padd(layer.qkv.ptr(), qrows * q4k_row_bytes(h)) };
                self.gemv_q4k(cu, kv_w, self.ws.xn.ptr(), self.ws.kvbuf.ptr(), kvrows, h, n)?;
                let mut a_kv = self.ws.kvbuf.ptr();
                let mut a_kn = layer.k_norm.ptr();
                let mut a_kc = layer.kcache.ptr();
                let mut a_vc = layer.vcache.ptr();
                let mut a_rows = n as i32;
                let mut a_pos = (pos0 + done) as i32;
                let mut a_stride = kvrows as i32;
                let mut a_nkv = c.kv_heads as i32;
                let mut a_hd = c.head_dim as i32;
                let mut a_cap = self.cap as i32;
                let mut a_theta = c.theta;
                let mut a_eps = c.eps;
                let mut args = [
                    Cuda::arg_ptr(&mut a_kv),
                    Cuda::arg_ptr(&mut a_kn),
                    Cuda::arg_ptr(&mut a_kc),
                    Cuda::arg_ptr(&mut a_vc),
                    Cuda::arg_i32(&mut a_rows),
                    Cuda::arg_i32(&mut a_pos),
                    Cuda::arg_i32(&mut a_stride),
                    Cuda::arg_i32(&mut a_nkv),
                    Cuda::arg_i32(&mut a_hd),
                    Cuda::arg_i32(&mut a_cap),
                    Cuda::arg_f32(&mut a_theta),
                    Cuda::arg_f32(&mut a_eps),
                ];
                if !cu.launch("df_knorm_rope_write", (n * c.kv_heads) as u32, 128, 0, &mut args) {
                    bail!("df_knorm_rope_write launch failed");
                }
            }
            done += n;
        }
        Ok(())
    }

    /// Commit variant reading taps straight from the target engine's device
    /// capture buffer ([rows][5*hidden] row-major fp32, same layout): one
    /// device-to-device copy replaces the download+upload host roundtrip.
    pub fn commit_dev(&self, cu: &Cuda, taps_ptr: *const c_void, pos0: usize, rows: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let width = 5 * h;
        let qrows = c.heads * c.head_dim;
        let kvrows = 2 * c.kv_heads * c.head_dim;
        let mut done = 0usize;
        while done < rows {
            let n = (rows - done).min(c.block);
            let src = unsafe { (taps_ptr as *const u8).add(done * width * 4) as *const c_void };
            if !cu.copy_d2d(self.ws.tapin.ptr(), src, n * width * 4) {
                bail!("commit tap d2d copy failed");
            }
            self.gemv_q4k(cu, self.fc_w.ptr(), self.ws.tapin.ptr(), self.ws.x.ptr(), h, width, n)?;
            self.rms(cu, self.ws.x.ptr(), &self.enc_norm, self.ws.xn.ptr(), n, h)?;
            for layer in &self.layers {
                let kv_w = unsafe { padd(layer.qkv.ptr(), qrows * q4k_row_bytes(h)) };
                self.gemv_q4k(cu, kv_w, self.ws.xn.ptr(), self.ws.kvbuf.ptr(), kvrows, h, n)?;
                let mut a_kv = self.ws.kvbuf.ptr();
                let mut a_kn = layer.k_norm.ptr();
                let mut a_kc = layer.kcache.ptr();
                let mut a_vc = layer.vcache.ptr();
                let mut a_rows = n as i32;
                let mut a_pos = (pos0 + done) as i32;
                let mut a_stride = kvrows as i32;
                let mut a_nkv = c.kv_heads as i32;
                let mut a_hd = c.head_dim as i32;
                let mut a_cap = self.cap as i32;
                let mut a_theta = c.theta;
                let mut a_eps = c.eps;
                let mut args = [
                    Cuda::arg_ptr(&mut a_kv),
                    Cuda::arg_ptr(&mut a_kn),
                    Cuda::arg_ptr(&mut a_kc),
                    Cuda::arg_ptr(&mut a_vc),
                    Cuda::arg_i32(&mut a_rows),
                    Cuda::arg_i32(&mut a_pos),
                    Cuda::arg_i32(&mut a_stride),
                    Cuda::arg_i32(&mut a_nkv),
                    Cuda::arg_i32(&mut a_hd),
                    Cuda::arg_i32(&mut a_cap),
                    Cuda::arg_f32(&mut a_theta),
                    Cuda::arg_f32(&mut a_eps),
                ];
                if !cu.launch("df_knorm_rope_write", (n * c.kv_heads) as u32, 128, 0, &mut args) {
                    bail!("df_knorm_rope_write launch failed");
                }
            }
            done += n;
        }
        Ok(())
    }

    /// Draft one block at absolute anchor position `pos`.
    pub fn draft(&self, cu: &Cuda, anchor_id: u32, anchor_embed: &[f32], pos: usize) -> Result<Vec<u32>> {
        let c = &self.cfg;
        let h = c.hidden;
        let b = c.block;
        let ff = c.intermediate;
        let groups = h / c.conv_group;
        if anchor_embed.len() != h {
            bail!("anchor embedding len {} != hidden {}", anchor_embed.len(), h);
        }
        let mut xhost = vec![0f32; b * h];
        xhost[..h].copy_from_slice(anchor_embed);
        for r in 1..b {
            xhost[r * h..(r + 1) * h].copy_from_slice(&self.mask_embed);
        }
        if !cu.upload(&self.ws.x, &xhost) {
            bail!("draft embedding upload failed");
        }

        let qkv_dim = c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim;
        let qdim = c.heads * c.head_dim;
        let dyn_stage = 2 * groups;
        let conv_stage = 2 * h;
        for layer in &self.layers {
            // attention half: norm -> dynamic conv in -> qkv -> attn -> o -> conv out+residual
            self.rms(cu, self.ws.x.ptr(), &layer.attn_norm, self.ws.xn.ptr(), b, h)?;
            self.gemv_bf16(cu, layer.conv_a_proj.ptr(), self.ws.xn.ptr(), self.ws.dynp.ptr(), 4 * groups, h, b)?;
            self.dynconv(cu, "df_dynconv", self.ws.xn.ptr(), self.ws.dynp.ptr(), layer.base_a.ptr(), self.ws.convx.ptr(), b)?;
            self.gemv_q4k(cu, layer.qkv.ptr(), self.ws.convx.ptr(), self.ws.qkv.ptr(), layer.qkv_rows, h, b)?;
            self.qk_rope(cu, layer, b, pos)?;
            self.attention(cu, layer, b, pos)?;
            self.gemv_q4k(cu, layer.o.ptr(), self.ws.attout.ptr(), self.ws.tmp.ptr(), h, qdim, b)?;
            self.dynconv(
            cu,
                "df_dynconv_add",
                self.ws.tmp.ptr(),
                unsafe { padd(self.ws.dynp.ptr(), dyn_stage * 4) },
                unsafe { padd(layer.base_a.ptr(), conv_stage * 4) },
                self.ws.x.ptr(),
                b,
            )?;

            // MLP half: same conv topology around gate/up/down
            self.rms(cu, self.ws.x.ptr(), &layer.post_norm, self.ws.xn.ptr(), b, h)?;
            self.gemv_bf16(cu, layer.conv_f_proj.ptr(), self.ws.xn.ptr(), self.ws.dynp.ptr(), 4 * groups, h, b)?;
            self.dynconv(cu, "df_dynconv", self.ws.xn.ptr(), self.ws.dynp.ptr(), layer.base_f.ptr(), self.ws.convx.ptr(), b)?;
            self.gemv_q4k(cu, layer.gateup.ptr(), self.ws.convx.ptr(), self.ws.gateup.ptr(), 2 * ff, h, b)?;
            self.swiglu(cu, b)?;
            self.gemv_q4k(cu, layer.down.ptr(), self.ws.ffh.ptr(), self.ws.tmp.ptr(), h, ff, b)?;
            self.dynconv(
            cu,
                "df_dynconv_add",
                self.ws.tmp.ptr(),
                unsafe { padd(self.ws.dynp.ptr(), dyn_stage * 4) },
                unsafe { padd(layer.base_f.ptr(), conv_stage * 4) },
                self.ws.x.ptr(),
                b,
            )?;
        }

        self.rms(cu, self.ws.x.ptr(), &self.final_norm, self.ws.xn.ptr(), b, h)?;
        let draft_rows = b - 1;
        let x1 = unsafe { padd(self.ws.xn.ptr(), h * 4) };
        // selector hidden projection is BF16 [rank][hidden]
        self.gemv_bf16(cu, self.sel_h.ptr(), x1, self.ws.selh.ptr(), c.rank, h, draft_rows)?;

        // target Q4_K output head over rows 1..block-1 in one weight pass;
        // padded copy + padded row count so the tensor-core path applies.
        self.gemv_q4k(cu, self.head_pad.ptr(), x1, self.ws.logits.ptr(), self.vocab_pad, h, draft_rows)?;

        let nseg = self.vocab.div_ceil(8192).min(32).max(1);
        let seglen = self.vocab.div_ceil(nseg);
        let mut a_l = self.ws.logits.ptr();
        let mut a_pids = self.ws.part_ids.ptr();
        let mut a_pvals = self.ws.part_vals.ptr();
        let mut a_rows = draft_rows as i32;
        let mut a_vocab = self.vocab as i32;
        let mut a_stride = self.vocab_pad as i32;
        let mut a_nseg = nseg as i32;
        let mut a_seglen = seglen as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_l),
            Cuda::arg_ptr(&mut a_pids),
            Cuda::arg_ptr(&mut a_pvals),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_vocab),
            Cuda::arg_i32(&mut a_stride),
            Cuda::arg_i32(&mut a_nseg),
            Cuda::arg_i32(&mut a_seglen),
        ];
        if !cu.launch("df_topk16_part", (draft_rows * nseg) as u32, 256, 0, &mut args) {
            bail!("df_topk16_part launch failed");
        }
        let mut a_pi = self.ws.part_ids.ptr();
        let mut a_pv = self.ws.part_vals.ptr();
        let mut a_ids = self.ws.cand_ids.ptr();
        let mut a_vals = self.ws.cand_vals.ptr();
        let mut a_rows2 = draft_rows as i32;
        let mut a_nseg2 = nseg as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_pi),
            Cuda::arg_ptr(&mut a_pv),
            Cuda::arg_ptr(&mut a_ids),
            Cuda::arg_ptr(&mut a_vals),
            Cuda::arg_i32(&mut a_rows2),
            Cuda::arg_i32(&mut a_nseg2),
        ];
        if !cu.launch("df_topk16_merge", draft_rows as u32, 256, 0, &mut args) {
            bail!("df_topk16_merge launch failed");
        }
        if !cu.sync_dev() {
            bail!("muse-df draft sync failed");
        }

        let nsmall = draft_rows * c.top_k * 4;
        let mut idb = vec![0u8; nsmall];
        let mut vb = vec![0u8; nsmall];
        if !cu.download_ptr(self.ws.cand_ids.ptr(), &mut idb)
            || !cu.download_ptr(self.ws.cand_vals.ptr(), &mut vb)
        {
            bail!("candidate download failed");
        }
        let mut selh = vec![0f32; draft_rows * c.rank];
        if !cu.download(&self.ws.selh, &mut selh) {
            bail!("selector hidden download failed");
        }
        let ids: Vec<i32> = idb
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let vals: Vec<f32> = vb
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();

        // greedy lattice walk, host-side (identical math to dflash2.rs)
        let pred_cb = self.pred_cb.as_slice();
        let succ_cb = self.succ_cb.as_slice();
        let rank = c.rank;
        let top = c.top_k;
        let mut pred = anchor_id as usize;
        let mut path = Vec::with_capacity(draft_rows);
        for depth in 0..draft_rows {
            let hp = &selh[depth * rank..(depth + 1) * rank];
            let a_base = pred * rank;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = 0usize;
            for j in 0..top {
                let cand = ids[depth * top + j];
                if cand < 0 || cand as usize >= self.vocab {
                    continue;
                }
                let b_base = cand as usize * rank;
                let mut dot = 0f32;
                for r in 0..rank {
                    dot += host_bf16(succ_cb, b_base + r)
                        * host_bf16(pred_cb, a_base + r)
                        * hp[r];
                }
                let score = vals[depth * top + j] + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = cand as usize;
                }
            }
            pred = best_tok;
            path.push(best_tok as u32);
        }
        Ok(path)
    }
}
