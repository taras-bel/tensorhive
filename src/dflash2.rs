//! DFlash2 draft-model runtime for qwen4exp speculative decoding.
//!
//! This is deliberately a draft-quality implementation, not a bitwise model
//! implementation: activations stay fp32, projection weights stay BF16, and
//! only the target output head reuses the target model's Q8_0 device copy.
//! Correct speculative decoding does not depend on bitwise draft numerics;
//! acceptance quality does. The selector codebooks remain in the host mmap
//! because each block gathers only a few hundred rank-256 values from them.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use crate::cuda::{Cuda, DevBuf};
use crate::safetensors::{StDtype, StShard, StTensor};

#[derive(Debug, Clone)]
pub struct DflashConfig {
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
    pub causal: bool,
}

impl DflashConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let j: Value = serde_json::from_slice(&std::fs::read(path)?)
            .with_context(|| format!("parsing {}", path.display()))?;
        let dc = &j["dflash_config"];
        let getu = |v: &Value, name: &str| -> Result<usize> {
            v.get(name)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .with_context(|| format!("missing numeric config field {name}"))
        };
        let theta = j["rope_parameters"]["rope_theta"]
            .as_f64()
            .or_else(|| j["rope_theta"].as_f64())
            .unwrap_or(10_000_000.0) as f32;
        Ok(Self {
            hidden: getu(&j, "hidden_size")?,
            layers: getu(&j, "num_hidden_layers")?,
            heads: getu(&j, "num_attention_heads")?,
            kv_heads: getu(&j, "num_key_value_heads")?,
            head_dim: getu(&j, "head_dim")?,
            intermediate: getu(&j, "intermediate_size")?,
            eps: j["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            theta,
            window: getu(&j, "sliding_window")?,
            block: getu(dc, "block_size")?,
            mask_token: getu(dc, "mask_token_id")? as u32,
            conv_kernel: getu(dc, "conv_kernel_size")?,
            conv_group: getu(dc, "conv_group_size")?,
            rank: getu(dc, "selector_rank")?,
            top_k: getu(dc, "selector_top_k")?,
            causal: j["is_causal"].as_bool().unwrap_or(true),
        })
    }
}

struct DfLayer {
    qkv: DevBuf,       // BF16 rows [nh*hd + 2*nkv*hd][hidden], q then k then v
    o: DevBuf,         // BF16 [hidden][nh*hd]
    gateup: DevBuf,    // BF16 [2*ff][hidden], gate rows then up rows
    down: DevBuf,      // BF16 [hidden][ff]
    conv_a_proj: DevBuf,
    conv_f_proj: DevBuf,
    attn_norm: DevBuf,
    post_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    base_a: DevBuf,    // fp32 [2][2][hidden]
    base_f: DevBuf,
    kcache: DevBuf,    // fp32 [cap][nkv*hd]
    vcache: DevBuf,
}

struct DfWorkspace {
    tapin: DevBuf,   // fp32 [block][5*hidden]
    x: DevBuf,       // fp32 [block][hidden], residual stream
    xn: DevBuf,
    convx: DevBuf,
    dynp: DevBuf,    // fp32 [block][4*groups]
    qkv: DevBuf,     // fp32 [block][qkv_dim]
    qout: DevBuf,
    kout: DevBuf,
    attout: DevBuf,
    tmp: DevBuf,     // fp32 [block][max(hidden, ff)]
    gateup: DevBuf,  // fp32 [block][2*ff]
    ffh: DevBuf,
    kvbuf: DevBuf,   // fp32 [block][2*nkv*hd]
    selh: DevBuf,    // fp32 [block-1][rank]
    logits: DevBuf,  // fp32 [block-1][vocab]
    cand_ids: DevBuf,
    cand_vals: DevBuf,
    part_ids: DevBuf,
    part_vals: DevBuf,
}

#[derive(Debug, Default, Clone)]
pub struct DraftProfile {
    pub layer_ms: Vec<f32>,
    pub tail_pre_head_ms: f32,
    pub head_ms: f32,
    pub topk_ms: f32,
    pub selector_host_ms: f32,
}

pub struct Dflash2 {
    cu: Arc<Cuda>,
    pub cfg: DflashConfig,
    pred_cb: Vec<u8>,
    succ_cb: Vec<u8>,
    fc_w: DevBuf,
    hidden_norm: DevBuf,
    final_norm: DevBuf,
    sel_h: DevBuf,
    layers: Vec<DfLayer>,
    ws: DfWorkspace,
    head_ptr: *mut c_void,
    vocab: usize,
    cap: usize,
    mask_embed: Vec<f32>,
}

fn tensor<'a>(shard: &'a StShard, name: &str) -> Result<&'a StTensor> {
    shard
        .tensors
        .get(name)
        .with_context(|| format!("missing safetensors tensor {name}"))
}

fn expect_shape(t: &StTensor, name: &str, shape: &[u64]) -> Result<()> {
    if t.shape != shape {
        bail!("{name}: shape {:?}, expected {:?}", t.shape, shape);
    }
    Ok(())
}

fn upload_raw(cu: &Cuda, bytes: &[u8], what: &str) -> Result<DevBuf> {
    let Some(buf) = cu.alloc_buf(bytes.len()) else {
        bail!("device allocation failed for {what} ({} bytes)", bytes.len());
    };
    if !cu.upload_bytes(&buf, bytes) {
        bail!("device upload failed for {what}");
    }
    Ok(buf)
}

fn upload_tensor(cu: &Cuda, shard: &StShard, name: &str) -> Result<DevBuf> {
    let t = tensor(shard, name)?;
    if t.dtype != StDtype::BF16 {
        bail!("{name}: dtype {:?}, expected BF16", t.dtype);
    }
    upload_raw(cu, shard.bytes(t), name)
}

fn upload_concat(cu: &Cuda, shard: &StShard, names: &[&str], what: &str) -> Result<DevBuf> {
    let total: usize = names
        .iter()
        .map(|n| tensor(shard, n).map(|t| t.len_bytes() as usize))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    let mut bytes = Vec::with_capacity(total);
    for n in names {
        let t = tensor(shard, n)?;
        if t.dtype != StDtype::BF16 {
            bail!("{n}: dtype {:?}, expected BF16", t.dtype);
        }
        bytes.extend_from_slice(shard.bytes(t));
    }
    upload_raw(cu, &bytes, what)
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| {
            let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
            f32::from_bits(bits)
        })
        .collect()
}

fn upload_tensor_f32(cu: &Cuda, shard: &StShard, name: &str) -> Result<DevBuf> {
    let t = tensor(shard, name)?;
    if t.dtype != StDtype::BF16 {
        bail!("{name}: dtype {:?}, expected BF16", t.dtype);
    }
    let vals = bf16_to_f32(shard.bytes(t));
    let Some(buf) = cu.alloc_buf(vals.len() * 4) else {
        bail!("device allocation failed for {name}");
    };
    if !cu.upload(&buf, &vals) {
        bail!("device upload failed for {name}");
    }
    Ok(buf)
}

fn alloc(cu: &Cuda, bytes: usize, what: &str) -> Result<DevBuf> {
    let Some(buf) = cu.alloc_buf(bytes) else {
        bail!("device allocation failed for {what} ({bytes} bytes)");
    };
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

impl Dflash2 {
    pub fn load(
        cu: Arc<Cuda>,
        st_path: &Path,
        cfg_path: &Path,
        head_ptr: *mut c_void,
        vocab: usize,
        mask_embed: Vec<f32>,
    ) -> Result<Self> {
        let cfg = DflashConfig::load(cfg_path)?;
        if !cfg.causal {
            bail!("non-causal DFlash2 checkpoint is not supported by this runtime");
        }
        if cfg.conv_kernel != 2 {
            bail!("DFlash2 conv_kernel {} unsupported (expected 2)", cfg.conv_kernel);
        }
        if cfg.head_dim != 128 || cfg.hidden % cfg.conv_group != 0 {
            bail!(
                "unsupported DFlash2 geometry hd{} hidden{} group{}",
                cfg.head_dim,
                cfg.hidden,
                cfg.conv_group
            );
        }
        if mask_embed.len() != cfg.hidden {
            bail!("mask embedding len {} != hidden {}", mask_embed.len(), cfg.hidden);
        }
        let shard = StShard::open(st_path)?;
        let h = cfg.hidden;
        let ff = cfg.intermediate;
        let nh = cfg.heads;
        let nkv = cfg.kv_heads;
        let hd = cfg.head_dim;
        let groups = h / cfg.conv_group;
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let qkv_dim = qdim + 2 * kvdim;

        expect_shape(tensor(&shard, "fc.weight")?, "fc.weight", &[h as u64, (5 * h) as u64])?;
        let fc_w = upload_tensor(&cu, &shard, "fc.weight")?;
        let hidden_norm = upload_tensor_f32(&cu, &shard, "hidden_norm.weight")?;
        let final_norm = upload_tensor_f32(&cu, &shard, "norm.weight")?;
        expect_shape(
            tensor(&shard, "candidate_selector.hidden_projection.weight")?,
            "candidate_selector.hidden_projection.weight",
            &[cfg.rank as u64, h as u64],
        )?;
        let sel_h = upload_tensor(&cu, &shard, "candidate_selector.hidden_projection.weight")?;
        for name in [
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            expect_shape(tensor(&shard, name)?, name, &[vocab as u64, cfg.rank as u64])?;
        }
        // The selector gathers only a few dozen rows per draft, but in the full
        // target-engine process mmap-backed rows were repeatedly soft-faulting
        // under the large model/slab memory footprint: host selection cost rose
        // from ~0.08ms in the standalone probe to >2ms per round. Owning the
        // two 127MB tables as plain anonymous memory removes that page-fault
        // pathology for a one-time load cost.
        let pred_cb = shard
            .bytes(tensor(&shard, "candidate_selector.predecessor_codebook")?)
            .to_vec();
        let succ_cb = shard
            .bytes(tensor(&shard, "candidate_selector.successor_codebook")?)
            .to_vec();

        let cap = cfg.window + 64;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("layers.{l}");
            let qkv = upload_concat(
                &cu,
                &shard,
                &[
                    &format!("{p}.self_attn.q_proj.weight"),
                    &format!("{p}.self_attn.k_proj.weight"),
                    &format!("{p}.self_attn.v_proj.weight"),
                ],
                &format!("{p}.qkv"),
            )?;
            let o = upload_tensor(&cu, &shard, &format!("{p}.self_attn.o_proj.weight"))?;
            let gateup = upload_concat(
                &cu,
                &shard,
                &[
                    &format!("{p}.mlp.gate_proj.weight"),
                    &format!("{p}.mlp.up_proj.weight"),
                ],
                &format!("{p}.gateup"),
            )?;
            let down = upload_tensor(&cu, &shard, &format!("{p}.mlp.down_proj.weight"))?;
            let conv_a_proj = upload_tensor(&cu, &shard, &format!("{p}.attention_conv.kernel_projection.weight"))?;
            let conv_f_proj = upload_tensor(&cu, &shard, &format!("{p}.mlp_conv.kernel_projection.weight"))?;
            let attn_norm = upload_tensor_f32(&cu, &shard, &format!("{p}.input_layernorm.weight"))?;
            let post_norm = upload_tensor_f32(&cu, &shard, &format!("{p}.post_attention_layernorm.weight"))?;
            let q_norm = upload_tensor_f32(&cu, &shard, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = upload_tensor_f32(&cu, &shard, &format!("{p}.self_attn.k_norm.weight"))?;
            let base_a = upload_tensor_f32(&cu, &shard, &format!("{p}.attention_conv.base_kernel"))?;
            let base_f = upload_tensor_f32(&cu, &shard, &format!("{p}.mlp_conv.base_kernel"))?;
            let kcache = alloc(&cu, cap * kvdim * 4, &format!("layer{l} k ring"))?;
            let vcache = alloc(&cu, cap * kvdim * 4, &format!("layer{l} v ring"))?;
            layers.push(DfLayer {
                qkv,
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
        let ws = DfWorkspace {
            tapin: alloc(&cu, b * 5 * h * 4, "dflash tap input")?,
            x: alloc(&cu, b * h * 4, "dflash x")?,
            xn: alloc(&cu, b * h * 4, "dflash xn")?,
            convx: alloc(&cu, b * h * 4, "dflash convx")?,
            dynp: alloc(&cu, b * 4 * groups * 4, "dflash dyn")?,
            qkv: alloc(&cu, b * qkv_dim * 4, "dflash qkv")?,
            qout: alloc(&cu, b * qdim * 4, "dflash qout")?,
            kout: alloc(&cu, b * kvdim * 4, "dflash kout")?,
            attout: alloc(&cu, b * qdim * 4, "dflash attout")?,
            tmp: alloc(&cu, b * h.max(ff) * 4, "dflash tmp")?,
            gateup: alloc(&cu, b * 2 * ff * 4, "dflash gateup")?,
            ffh: alloc(&cu, b * ff * 4, "dflash ffh")?,
            kvbuf: alloc(&cu, b * 2 * kvdim * 4, "dflash kvbuf")?,
            selh: alloc(&cu, (b - 1) * cfg.rank * 4, "dflash selh")?,
            logits: alloc(&cu, (b - 1) * vocab * 4, "dflash logits")?,
            cand_ids: alloc(&cu, (b - 1) * cfg.top_k * 4, "dflash candidate ids")?,
            cand_vals: alloc(&cu, (b - 1) * cfg.top_k * 4, "dflash candidate values")?,
            part_ids: alloc(&cu, (b - 1) * 32 * 16 * 4, "dflash topk partial ids")?,
            part_vals: alloc(&cu, (b - 1) * 32 * 16 * 4, "dflash topk partial values")?,
        };
        Ok(Self {
            cu,
            cfg,
            pred_cb,
            succ_cb,
            fc_w,
            hidden_norm,
            final_norm,
            sel_h,
            layers,
            ws,
            head_ptr,
            vocab,
            cap,
            mask_embed,
        })
    }

    fn gemv(
        &self,
        w: *mut c_void,
        x: *mut c_void,
        y: *mut c_void,
        rows: usize,
        cols: usize,
        npos: usize,
        xstride: usize,
        ystride: usize,
    ) -> Result<()> {
        let mut a_w = w;
        let mut a_x = x;
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_np = npos as i32;
        let mut a_xs = xstride as i32;
        let mut a_ys = ystride as i32;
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
        if std::env::var_os("TENSORHIVE_DFLASH_GEMV").is_none()
            && xstride == cols
            && ystride == rows
            && self.cu.gemm_bf16_dev(w, x, y, rows, cols, npos)
        {
            return Ok(());
        }
        let grid = rows as u32; // one block per row; eight warps cover the block positions
        let shared = (cols * 2) as u32;
        if !self.cu.launch("df_gemv_bf16", grid, 256, shared, &mut args) {
            bail!("df_gemv_bf16 launch failed rows{rows} cols{cols}");
        }
        Ok(())
    }

    fn rms(&self, x: *mut c_void, w: &DevBuf, out: *mut c_void, rows: usize, n: usize) -> Result<()> {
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
        if !self.cu.launch("df_rms_norm", rows as u32, 256, 0, &mut args) {
            bail!("df_rms_norm launch failed");
        }
        Ok(())
    }

    fn dynconv(
        &self,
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
        if !self.cu.launch(kernel, grid, 256, 0, &mut args) {
            bail!("{kernel} launch failed");
        }
        Ok(())
    }

    fn qk_rope(&self, layer: &DfLayer, rows: usize, pos0: usize) -> Result<()> {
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
        if !self.cu.launch("df_qknorm_rope", grid, 128, 0, &mut args) {
            bail!("df_qknorm_rope launch failed");
        }
        Ok(())
    }

    fn attention(&self, layer: &DfLayer, rows: usize, pos0: usize) -> Result<()> {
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
        if !self.cu.launch("df_attn", grid, 128, 0, &mut args) {
            bail!("df_attn launch failed");
        }
        Ok(())
    }

    fn swiglu(&self, rows: usize) -> Result<()> {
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
        if !self.cu.launch("df_swiglu", grid, 256, 0, &mut args) {
            bail!("df_swiglu launch failed");
        }
        Ok(())
    }

    /// Commit target hidden taps for rows at absolute positions pos0..pos0+rows-1.
    /// `taps` is row-major [rows][5*hidden] fp32. Large prompts are chunked
    /// through the block-sized activation workspace.
    pub fn commit(&self, taps: &[f32], pos0: usize, rows: usize) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let width = 5 * h;
        if taps.len() != rows * width {
            bail!("commit taps len {} != rows{width}x{rows}", taps.len());
        }
        let qrows = c.heads * c.head_dim;
        let kvrows = 2 * c.kv_heads * c.head_dim;
        let qkv_cols = h;
        let qkv_row_bytes = qkv_cols * 2;
        let groups = h / c.conv_group;
        let mut done = 0usize;
        while done < rows {
            let n = (rows - done).min(c.block);
            let chunk = &taps[done * width..(done + n) * width];
            if !self.cu.upload(&self.ws.tapin, chunk) {
                bail!("commit tap upload failed");
            }
            self.gemv(
                self.fc_w.ptr(),
                self.ws.tapin.ptr(),
                self.ws.x.ptr(),
                h,
                width,
                n,
                width,
                h,
            )?;
            self.rms(self.ws.x.ptr(), &self.hidden_norm, self.ws.xn.ptr(), n, h)?;
            for layer in &self.layers {
                let kv_w = unsafe { padd(layer.qkv.ptr(), qrows * qkv_row_bytes) };
                self.gemv(
                    kv_w,
                    self.ws.xn.ptr(),
                    self.ws.kvbuf.ptr(),
                    kvrows,
                    qkv_cols,
                    n,
                    h,
                    kvrows,
                )?;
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
                if !self.cu.launch("df_knorm_rope_write", (n * c.kv_heads) as u32, 128, 0, &mut args) {
                    bail!("df_knorm_rope_write launch failed");
                }
            }
            done += n;
        }
        let _ = groups; // documents the geometry used by the draft conv path
        Ok(())
    }

    /// Draft one block at absolute anchor position `pos`. `anchor_embed` is the
    /// target embedding row of `anchor_id`, both because the input block needs
    /// the embedding and because the selector needs the predecessor token id.
    pub fn draft(&self, anchor_id: u32, anchor_embed: &[f32], pos: usize) -> Result<Vec<u32>> {
        self.draft_impl(anchor_id, anchor_embed, pos, None)
    }

    pub fn draft_profile(
        &self,
        anchor_id: u32,
        anchor_embed: &[f32],
        pos: usize,
    ) -> Result<(Vec<u32>, DraftProfile)> {
        let mut prof = DraftProfile::default();
        let path = self.draft_impl(anchor_id, anchor_embed, pos, Some(&mut prof))?;
        Ok((path, prof))
    }

    fn draft_impl(
        &self,
        anchor_id: u32,
        anchor_embed: &[f32],
        pos: usize,
        mut prof: Option<&mut DraftProfile>,
    ) -> Result<Vec<u32>> {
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
        if !self.cu.upload(&self.ws.x, &xhost) {
            bail!("draft embedding upload failed");
        }

        let qkv_dim = c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim;
        let dyn_stage = 2 * groups;
        let conv_stage = 2 * h;
        let profiling = prof.is_some();
        let ev_layer: Vec<*mut c_void> = if profiling {
            (0..2 * self.layers.len()).map(|_| self.cu.evt_new()).collect()
        } else {
            Vec::new()
        };
        let ev_tail0 = if profiling { self.cu.evt_new() } else { std::ptr::null_mut() };
        let ev_head0 = if profiling { self.cu.evt_new() } else { std::ptr::null_mut() };
        let ev_head1 = if profiling { self.cu.evt_new() } else { std::ptr::null_mut() };
        let ev_topk1 = if profiling { self.cu.evt_new() } else { std::ptr::null_mut() };
        for (li, layer) in self.layers.iter().enumerate() {
            if profiling {
                self.cu.evt_mark(ev_layer[2 * li]);
            }
            // attention half: norm -> dynamic conv prepare -> qkv -> attention -> o -> conv finish+residual
            self.rms(self.ws.x.ptr(), &layer.attn_norm, self.ws.xn.ptr(), b, h)?;
            self.gemv(
                layer.conv_a_proj.ptr(),
                self.ws.xn.ptr(),
                self.ws.dynp.ptr(),
                4 * groups,
                h,
                b,
                h,
                4 * groups,
            )?;
            self.dynconv(
                "df_dynconv",
                self.ws.xn.ptr(),
                self.ws.dynp.ptr(),
                layer.base_a.ptr(),
                self.ws.convx.ptr(),
                b,
            )?;
            self.gemv(
                layer.qkv.ptr(),
                self.ws.convx.ptr(),
                self.ws.qkv.ptr(),
                qkv_dim,
                h,
                b,
                h,
                qkv_dim,
            )?;
            self.qk_rope(layer, b, pos)?;
            self.attention(layer, b, pos)?;
            self.gemv(
                layer.o.ptr(),
                self.ws.attout.ptr(),
                self.ws.tmp.ptr(),
                h,
                c.heads * c.head_dim,
                b,
                c.heads * c.head_dim,
                h,
            )?;
            self.dynconv(
                "df_dynconv_add",
                self.ws.tmp.ptr(),
                unsafe { padd(self.ws.dynp.ptr(), dyn_stage * 4) },
                unsafe { padd(layer.base_a.ptr(), conv_stage * 4) },
                self.ws.x.ptr(),
                b,
            )?;

            // MLP half: same conv topology around gate/up/down.
            self.rms(self.ws.x.ptr(), &layer.post_norm, self.ws.xn.ptr(), b, h)?;
            self.gemv(
                layer.conv_f_proj.ptr(),
                self.ws.xn.ptr(),
                self.ws.dynp.ptr(),
                4 * groups,
                h,
                b,
                h,
                4 * groups,
            )?;
            self.dynconv(
                "df_dynconv",
                self.ws.xn.ptr(),
                self.ws.dynp.ptr(),
                layer.base_f.ptr(),
                self.ws.convx.ptr(),
                b,
            )?;
            self.gemv(
                layer.gateup.ptr(),
                self.ws.convx.ptr(),
                self.ws.gateup.ptr(),
                2 * ff,
                h,
                b,
                h,
                2 * ff,
            )?;
            self.swiglu(b)?;
            self.gemv(
                layer.down.ptr(),
                self.ws.ffh.ptr(),
                self.ws.tmp.ptr(),
                h,
                ff,
                b,
                ff,
                h,
            )?;
            self.dynconv(
                "df_dynconv_add",
                self.ws.tmp.ptr(),
                unsafe { padd(self.ws.dynp.ptr(), dyn_stage * 4) },
                unsafe { padd(layer.base_f.ptr(), conv_stage * 4) },
                self.ws.x.ptr(),
                b,
            )?;
            if profiling {
                self.cu.evt_mark(ev_layer[2 * li + 1]);
            }
        }

        if profiling {
            self.cu.evt_mark(ev_tail0);
        }
        self.rms(self.ws.x.ptr(), &self.final_norm, self.ws.xn.ptr(), b, h)?;
        let draft_rows = b - 1;
        let x1 = unsafe { padd(self.ws.xn.ptr(), h * 4) };
        self.gemv(
            self.sel_h.ptr(),
            x1,
            self.ws.selh.ptr(),
            c.rank,
            h,
            draft_rows,
            h,
            c.rank,
        )?;

        // Target Q8_0 output head, rows 1..block-1 in one weight pass.
        if profiling {
            self.cu.evt_mark(ev_head0);
        }
        let row_bytes = (h / 32) * 34;
        let nblocks = h / 32;
        let warps: u32 = 4;
        let grid = (((self.vocab / 2) as u32) + warps - 1) / warps;
        let mut a_w = self.head_ptr;
        let mut a_x = x1;
        let mut a_y = self.ws.logits.ptr();
        let mut a_rows = self.vocab as i32;
        let mut a_cols = h as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_np = draft_rows as i32;
        let mut a_xs = h as i32;
        let mut a_ys = self.vocab as i32;
        let mut args = [
            Cuda::arg_ptr(&mut a_w),
            Cuda::arg_ptr(&mut a_x),
            Cuda::arg_ptr(&mut a_y),
            Cuda::arg_i32(&mut a_rows),
            Cuda::arg_i32(&mut a_cols),
            Cuda::arg_i32(&mut a_rb),
            Cuda::arg_i32(&mut a_nb),
            Cuda::arg_i32(&mut a_np),
            Cuda::arg_i32(&mut a_xs),
            Cuda::arg_i32(&mut a_ys),
        ];
        if !self.cu.launch("gemv_q8_0_xf32_multi8_w", grid, warps * 32, 0, &mut args) {
            bail!("dflash output head launch failed");
        }
        if profiling {
            self.cu.evt_mark(ev_head1);
        }

        let nseg = self.vocab.div_ceil(8192).min(32).max(1);
        let seglen = self.vocab.div_ceil(nseg);
        let mut a_l = self.ws.logits.ptr();
        let mut a_pids = self.ws.part_ids.ptr();
        let mut a_pvals = self.ws.part_vals.ptr();
        let mut a_rows = draft_rows as i32;
        let mut a_vocab = self.vocab as i32;
        let mut a_stride = self.vocab as i32;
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
        if !self.cu.launch("df_topk16_part", (draft_rows * nseg) as u32, 256, 0, &mut args) {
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
        if !self.cu.launch("df_topk16_merge", draft_rows as u32, 256, 0, &mut args) {
            bail!("df_topk16_merge launch failed");
        }
        if profiling {
            self.cu.evt_mark(ev_topk1);
        }
        if !self.cu.sync_dev() {
            bail!("dflash draft sync failed");
        }

        let nsmall = draft_rows * c.top_k * 4;
        let mut idb = vec![0u8; nsmall];
        let mut vb = vec![0u8; nsmall];
        if !self.cu.download_ptr(self.ws.cand_ids.ptr(), &mut idb)
            || !self.cu.download_ptr(self.ws.cand_vals.ptr(), &mut vb)
        {
            bail!("dflash candidate download failed");
        }
        let mut selh = vec![0f32; draft_rows * c.rank];
        if !self.cu.download(&self.ws.selh, &mut selh) {
            bail!("dflash selector hidden download failed");
        }
        let ids: Vec<i32> = idb
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let vals: Vec<f32> = vb
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();

        let sel_host_t = std::time::Instant::now();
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
        if let Some(p) = prof.as_deref_mut() {
            p.layer_ms = (0..self.layers.len())
                .map(|li| self.cu.evt_ms(ev_layer[2 * li], ev_layer[2 * li + 1]))
                .collect();
            p.tail_pre_head_ms = self.cu.evt_ms(ev_tail0, ev_head0);
            p.head_ms = self.cu.evt_ms(ev_head0, ev_head1);
            p.topk_ms = self.cu.evt_ms(ev_head1, ev_topk1);
            p.selector_host_ms = sel_host_t.elapsed().as_secs_f32() * 1000.0;
        }
        if profiling {
            for e in ev_layer.into_iter().chain([ev_tail0, ev_head0, ev_head1, ev_topk1]) {
                self.cu.evt_free(e);
            }
        }
        Ok(path)
    }
}
