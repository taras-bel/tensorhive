//! Offline native-DFlash validation harness.
//!
//! Consumes the STAP tapdump format produced by TENSORHIVE_Q4_TAPDUMP and
//! reproduces eval_dflash.py's draft/acceptance loop using the Rust+CUDA
//! runtime. This isolates drafter correctness from speculative-decode
//! integration and rollback.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tensorhive::cuda::Cuda;
use tensorhive::dflash2::Dflash2;
use tensorhive::gguf::Gguf;
use tensorhive::quant;

fn row_f32(g: &Gguf, t: &tensorhive::gguf::TensorInfo, row: usize, out: &mut [f32]) -> Result<()> {
    let cols = t.dims[0] as usize;
    let rb = quant::nbytes(t.dtype, cols)?;
    let data = g.tensor_bytes(t)?;
    quant::dequant(t.dtype, &data[row * rb..(row + 1) * rb], out)
}

fn read_taps(path: &Path) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>, usize)> {
    let data = std::fs::read(path)?;
    if data.len() < 16 {
        bail!("tap file too short");
    }
    let magic = i32::from_le_bytes(data[0..4].try_into().unwrap());
    let ver = i32::from_le_bytes(data[4..8].try_into().unwrap());
    let n = i32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let nt = i32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    if magic != 0x50415453 || ver != 1 {
        bail!("bad tap magic {:x} ver {}", magic, ver);
    }
    let mut layers = Vec::with_capacity(nt);
    for i in 0..nt {
        let off = 16 + i * 4;
        layers.push(i32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
    }
    let width = nt * n;
    let rec = 8 + width * 4;
    let base = 16 + nt * 4;
    let count = (data.len() - base) / rec;
    let mut pos = Vec::with_capacity(count);
    let mut tok = Vec::with_capacity(count);
    let mut taps = vec![0f32; count * width];
    for i in 0..count {
        let off = base + i * rec;
        pos.push(i32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
        tok.push(i32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()));
        let src = &data[off + 8..off + rec];
        for (d, c) in taps[i * width..(i + 1) * width]
            .iter_mut()
            .zip(src.chunks_exact(4))
        {
            *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
    Ok((layers, pos, tok, taps, n))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/models/qwen4/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"));
    let tapfile = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/tmp/th-taps128.bin"));
    let prompt_len: usize = args.get(3).and_then(|x| x.parse().ok()).unwrap_or(6);
    let st_path = args
        .get(4)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/models/qwen4/dflash2.safetensors"));
    let cfg_path = args
        .get(5)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("D:/models/qwen4/dflash2-config.json"));

    let (layers, pos, tok, taps, n_embd) = read_taps(&tapfile)?;
    let npos = (*pos.iter().max().unwrap_or(&0) + 1) as usize;
    let width = layers.len() * n_embd;
    let mut seq = vec![0i32; npos];
    let mut feats = vec![0f32; npos * width];
    let mut seen = vec![false; npos];
    for i in 0..pos.len() {
        let p = pos[i] as usize;
        seq[p] = tok[i];
        feats[p * width..(p + 1) * width].copy_from_slice(&taps[i * width..(i + 1) * width]);
        seen[p] = true;
    }
    let missing = seen.iter().filter(|x| !**x).count();
    println!("tap rows {} positions {} missing {} layers {:?}", pos.len(), npos, missing, layers);
    if missing != 0 {
        bail!("tap positions incomplete");
    }

    let g = Gguf::open(&model)?;
    let embd_t = g.tensor("token_embd.weight").context("missing token_embd.weight")?;
    let head_t = g.tensor("output.weight").context("missing output.weight")?;
    let h_cols = head_t.dims[0] as usize;
    let h_rows: usize = head_t.dims[1..].iter().product::<u64>() as usize;
    let Some(cu0) = Cuda::load() else {
        bail!("CUDA unavailable");
    };
    let cu = Arc::new(cu0);
    let head_ptr = cu
        .quant_weight_ptr("output.weight", h_rows, h_cols, head_t.dtype, g.tensor_bytes(head_t)?)
        .context("output head device preload failed")?;

    let cfg = tensorhive::dflash2::DflashConfig::load(&cfg_path)?;
    let mut mask_embed = vec![0f32; h_cols];
    row_f32(&g, embd_t, cfg.mask_token as usize, &mut mask_embed)?;
    let t_load = std::time::Instant::now();
    let df = Dflash2::load(
        cu.clone(),
        &st_path,
        &cfg_path,
        head_ptr,
        h_rows,
        mask_embed,
    )?;
    println!("native drafter loaded in {:.1}s", t_load.elapsed().as_secs_f32());

    let causal = std::env::var_os("DFLASH_PROBE_CAUSAL").is_some();
    let t_commit = std::time::Instant::now();
    let initial_rows = if causal { prompt_len } else { npos };
    df.commit(&feats[..initial_rows * width], 0, initial_rows)?;
    if !cu.sync_dev() {
        bail!("commit sync failed");
    }
    println!(
        "context committed {} rows in {:.1}ms{}",
        initial_rows,
        t_commit.elapsed().as_secs_f32() * 1000.0,
        if causal { " (causal)" } else { "" }
    );

    let block = df.cfg.block;
    let draft_k: usize = std::env::var("DFLASH_PROBE_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(block - 1)
        .clamp(1, block - 1);
    let mut s = prompt_len;
    let mut rounds = 0usize;
    let mut sum_tokens = 0usize;
    let mut hist = vec![0usize; block + 1];
    let mut draft_ms = 0f32;
    let mut prof_sum = tensorhive::dflash2::DraftProfile::default();
    let mut first_printed = 0usize;
    let max_rounds: usize = std::env::var("DFLASH_PROBE_MAXROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    while s + 1 + draft_k <= npos && rounds < max_rounds {
        let anchor = seq[s] as u32;
        let mut emb = vec![0f32; n_embd];
        row_f32(&g, embd_t, anchor as usize, &mut emb)?;
        let t = std::time::Instant::now();
        let (path, prof) = df.draft_profile(anchor, &emb, s)?;
        draft_ms += t.elapsed().as_secs_f32() * 1000.0;
        if prof_sum.layer_ms.is_empty() {
            prof_sum.layer_ms = vec![0.0; prof.layer_ms.len()];
        }
        for (a, b) in prof_sum.layer_ms.iter_mut().zip(&prof.layer_ms) {
            *a += *b;
        }
        prof_sum.tail_pre_head_ms += prof.tail_pre_head_ms;
        prof_sum.head_ms += prof.head_ms;
        prof_sum.topk_ms += prof.topk_ms;
        prof_sum.selector_host_ms += prof.selector_host_ms;
        let truth: Vec<u32> = seq[s + 1..s + 1 + draft_k].iter().map(|x| *x as u32).collect();
        let mut acc = 0usize;
        while acc < draft_k && path[acc] == truth[acc] {
            acc += 1;
        }
        if first_printed < 5 {
            println!(
                "round s{} acc{} path {:?} truth {:?}",
                s,
                acc,
                &path[..path.len().min(7)],
                truth
            );
            first_printed += 1;
        }
        if let Some(trace) = std::env::var_os("DFLASH_PROBE_TRACE") {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&trace) {
                let ds = path[..draft_k]
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = writeln!(f, "{} {} {} {}", s, anchor, ds, acc + 1);
            }
        }
        hist[acc + 1] += 1;
        sum_tokens += acc + 1;
        rounds += 1;
        if causal {
            let rows = acc + 1;
            df.commit(&feats[s * width..(s + rows) * width], s, rows)?;
        }
        s += acc + 1;
    }
    println!(
        "native block{} k{} rounds{} tokens/round {:.3} hist {:?} draft {:.2}ms/round",
        block,
        draft_k,
        rounds,
        sum_tokens as f64 / rounds.max(1) as f64,
        hist,
        draft_ms / rounds.max(1) as f32
    );
    let rr = rounds.max(1) as f32;
    println!(
        "profile ms/round layers {:?} tail_pre_head {:.3} head {:.3} topk {:.3} selector_host {:.3}",
        prof_sum.layer_ms.iter().map(|x| x / rr).collect::<Vec<_>>(),
        prof_sum.tail_pre_head_ms / rr,
        prof_sum.head_ms / rr,
        prof_sum.topk_ms / rr,
        prof_sum.selector_host_ms / rr
    );
    Ok(())
}
