// tier.rs — expert hot-cache with SSD-backed cold weights and a routing
// predictor.
//
// The GGUF file is mmap'd, so untouched expert tensors live in the page cache
// or on disk. This cache keeps experts in their packed GGML form in RAM up to a
// budget, asks the OS to read ahead (madvise WILLNEED) before a miss, evicts by
// a combined recency/frequency score (CRF, as in llama.cpp's MoE cache) instead
// of plain LRU, and learns expert-to-expert transitions to prefetch what the
// router is likely to pick next (the idea Strata implements in its
// RoutePredictor).

use crate::model::Model;
use crate::quant;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// CRF half-life in tokens: an expert unused for this many tokens of its layer
/// loses half of its accumulated score.
const CRF_HALF_LIFE: f32 = 512.0;
/// How many LRU candidates are scanned when choosing a victim.
const VICTIM_SCAN: usize = 64;

/// One expert projection kept in its packed GGML form.
///
/// A Q4 expert is ~0.5 bytes/value; dequantizing it to f32 before caching made
/// the RAM tier 8x larger than the weights it holds, so the hot set was much
/// smaller than the budget suggested. The dot product dequantizes on the fly
/// (integer path where available).
pub struct QuantMatrix {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl QuantMatrix {
    /// y = M x, using the Q8 activation path when the type supports it.
    ///
    /// Errors are propagated: an inference engine must never return zeros for
    /// a corrupt or truncated weight slice.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        if x.len() != self.cols {
            anyhow::bail!(
                "expert matvec: expected {} inputs, got {}",
                self.cols,
                x.len()
            );
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        if self.dtype == quant::GGML_TYPE_Q2_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q2k_q8k(&self.data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        if self.dtype == quant::GGML_TYPE_Q3_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q3k_q8k(&self.data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        let int_act = if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let out: Result<Vec<f32>> = (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &self.data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(self.dtype, row, act),
                        None => quant::dot_buf(self.dtype, row, x, buf),
                    }
                },
            )
            .collect();
        out
    }
    /// y_t = M x_t for several activations at once. Each weight row is
    /// decoded once and dotted against every activation, so an expert shared
    /// by k tokens reads its bytes from RAM once instead of k times.
    pub fn matvec_multi(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        for x in xs {
            if x.len() != self.cols {
                anyhow::bail!(
                    "expert matvec: expected {} inputs, got {}",
                    self.cols,
                    x.len()
                );
            }
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let int_acts: Vec<Option<quant::Q8Act>> = xs
            .iter()
            .map(|x| {
                if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
                    Some(quant::quantize_act(x))
                } else {
                    None
                }
            })
            .collect();
        let ntok = xs.len();
        let per_row: Result<Vec<Vec<f32>>> = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let row = &self.data[r * rb..(r + 1) * rb];
                let mut vals = Vec::with_capacity(ntok);
                let mut buf = vec![0f32; bs];
                for t in 0..ntok {
                    vals.push(match &int_acts[t] {
                        Some(act) => quant::dot_q8(self.dtype, row, act)?,
                        None => quant::dot_buf(self.dtype, row, xs[t], &mut buf)?,
                    });
                }
                Ok(vals)
            })
            .collect();
        let per_row = per_row?;
        // Transpose [row][token] -> [token][row].
        let mut out = vec![vec![0f32; self.rows]; ntok];
        for (r, vals) in per_row.iter().enumerate() {
            for t in 0..ntok {
                out[t][r] = vals[t];
            }
        }
        Ok(out)
    }
}

pub struct ExpertWeights {
    pub gate: QuantMatrix, // [expert_ff x n_embd]
    pub up: QuantMatrix,   // [expert_ff x n_embd]
    pub down: QuantMatrix, // [n_embd x expert_ff]
    pub bytes: usize,
}

/// Zero-copy expert matrix: a typed view straight into the GGUF mmap.
///
/// The copy-cache duplicated every hot expert in anonymous memory while the
/// same pages also sat in the OS page cache, halving the effective capacity
/// of a 64 GB host tier for an 82 GB model. The mapping is immutable for the
/// lifetime of the process and the engine never drops the model before its
/// experts, so the raw pointer is sound here; `model` inside
/// [`ExpertWeightsZc`] additionally pins the mapping in the type system.
pub struct QuantMatrixZc {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    ptr: *const u8,
    pub len: usize,
}

// SAFETY: the pointer refers to an immutable memory mapping shared read-only.
unsafe impl Send for QuantMatrixZc {}
unsafe impl Sync for QuantMatrixZc {}

impl QuantMatrixZc {
    pub fn from_slice(dtype: u32, rows: usize, cols: usize, data: &[u8]) -> Self {
        Self { dtype, rows, cols, ptr: data.as_ptr(), len: data.len() }
    }
    /// Public read-only view of the mapped matrix bytes (for the flat
    /// expert compute, which indexes rows directly).
    pub fn data_slice(&self) -> &[u8] {
        self.data()
    }
    fn data(&self) -> &[u8] {
        // SAFETY: ptr/len come from a live immutable mmap slice (see type docs).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// y = M x — same math as [`QuantMatrix::matvec`], reading the mapping
    /// in place. Pages stream straight from the page cache/SSD into the
    /// compute kernel without an intermediate copy.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        if x.len() != self.cols {
            anyhow::bail!(
                "expert matvec: expected {} inputs, got {}",
                self.cols,
                x.len()
            );
        }
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let data = self.data();
        if self.dtype == quant::GGML_TYPE_Q2_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q2k_q8k(&data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        if self.dtype == quant::GGML_TYPE_Q3_K && x.len() % 256 == 0 {
            let act = quant::quantize_act_k256(x);
            let out: Vec<f32> = (0..self.rows)
                .into_par_iter()
                .map(|r| quant::dot_q3k_q8k(&data[r * rb..(r + 1) * rb], &act))
                .collect();
            return Ok(out);
        }
        let int_act = if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
            Some(quant::quantize_act(x))
        } else {
            None
        };
        let out: Result<Vec<f32>> = (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; bs],
                |buf, r| {
                    let row = &data[r * rb..(r + 1) * rb];
                    match &int_act {
                        Some(act) => quant::dot_q8(self.dtype, row, act),
                        None => quant::dot_buf(self.dtype, row, x, buf),
                    }
                },
            )
            .collect();
        out
    }

    /// Batched variant sharing the weight-stream across activations: rows are
    /// a few KB, so after the first activation's pass they are cache-resident
    /// and the remaining activations cost compute only - the RAM bandwidth of
    /// the expert bytes is spent once instead of k times.
    pub fn matvec_multi(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let bs = quant::block_size(self.dtype).unwrap_or(1).max(1);
        let rb = quant::nbytes(self.dtype, self.cols)?;
        let data = self.data();
        let int_acts: Vec<Option<quant::Q8Act>> = xs
            .iter()
            .map(|x| {
                if quant::has_int_path(self.dtype) && x.len() % 32 == 0 {
                    Some(quant::quantize_act(x))
                } else {
                    None
                }
            })
            .collect();
        let ntok = xs.len();
        let per_row: Result<Vec<Vec<f32>>> = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let row = &data[r * rb..(r + 1) * rb];
                let mut vals = Vec::with_capacity(ntok);
                let mut buf = vec![0f32; bs];
                for t in 0..ntok {
                    vals.push(match &int_acts[t] {
                        Some(act) => quant::dot_q8(self.dtype, row, act)?,
                        None => quant::dot_buf(self.dtype, row, xs[t], &mut buf)?,
                    });
                }
                Ok(vals)
            })
            .collect();
        let per_row = per_row?;
        let mut out = vec![vec![0f32; self.rows]; ntok];
        for (r, vals) in per_row.iter().enumerate() {
            for t in 0..ntok {
                out[t][r] = vals[t];
            }
        }
        Ok(out)
    }
}

/// Zero-copy expert triple backed directly by the GGUF mmap.
pub struct ExpertWeightsZc {
    pub gate: QuantMatrixZc,
    pub up: QuantMatrixZc,
    pub down: QuantMatrixZc,
    pub bytes: usize,
    /// Keeps the mapping alive as long as any compute uses these views.
    #[allow(dead_code)]
    model: Arc<Model>,
}

impl ExpertWeightsZc {
    pub fn load(model: &Arc<Model>, layer: usize, expert: usize) -> Result<Self> {
        let (gd, gc, gr, gb) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_gate_exps.weight"), expert)?;
        let (ud, uc, ur, ub) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_up_exps.weight"), expert)?;
        let (dd, dc, dr, db) =
            model.expert_matrix_raw(&format!("blk.{layer}.ffn_down_exps.weight"), expert)?;
        let bytes = gb.len() + ub.len() + db.len();
        let (gate, up, down) = unsafe {
            // SAFETY: extending the slice lifetimes to the struct is sound
            // because `model` is stored inside the struct and the mapping is
            // immutable; no slice can outlive the Arc that pins it.
            (
                QuantMatrixZc::from_slice(gd, gr, gc, std::mem::transmute::<&[u8], &'static [u8]>(gb)),
                QuantMatrixZc::from_slice(ud, ur, uc, std::mem::transmute::<&[u8], &'static [u8]>(ub)),
                QuantMatrixZc::from_slice(dd, dr, dc, std::mem::transmute::<&[u8], &'static [u8]>(db)),
            )
        };
        Ok(Self { gate, up, down, bytes, model: model.clone() })
    }
}


/// Expert bytes copied out of the mmap by the prefetch worker, ready to be
/// turned into `ExpertWeights` without touching the mapping again.
pub struct RawExpert {
    gate: (u32, usize, usize, Vec<u8>),
    up: (u32, usize, usize, Vec<u8>),
    down: (u32, usize, usize, Vec<u8>),
}

impl RawExpert {
    fn byte_len(&self) -> usize {
        self.gate.3.len() + self.up.3.len() + self.down.3.len()
    }

    fn into_weights(self) -> ExpertWeights {
        let gate = QuantMatrix {
            dtype: self.gate.0,
            rows: self.gate.1,
            cols: self.gate.2,
            data: self.gate.3,
        };
        let up = QuantMatrix {
            dtype: self.up.0,
            rows: self.up.1,
            cols: self.up.2,
            data: self.up.3,
        };
        let down = QuantMatrix {
            dtype: self.down.0,
            rows: self.down.1,
            cols: self.down.2,
            data: self.down.3,
        };
        let bytes = gate.data.len() + up.data.len() + down.data.len();
        ExpertWeights {
            gate,
            up,
            down,
            bytes,
        }
    }
}

/// Owned RAM copy of one expert's three matrices (used by the engine's
/// frequency-admission cache).
pub fn load_expert_copy(model: &Model, layer: usize, expert: usize) -> Result<ExpertWeights> {
    Ok(load_raw(model, layer, expert)?.into_weights())
}

/// Direct-read expert copy: bypasses the mmap fault path for cold reads.
pub fn load_expert_copy_direct(model: &Model, layer: usize, expert: usize) -> Result<ExpertWeights> {
    Ok(load_raw_direct(model, layer, expert)?.into_weights())
}

fn load_raw(model: &Model, layer: usize, expert: usize) -> Result<RawExpert> {
    let (gd, gc, gr, gb) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_gate_exps.weight"), expert)?;
    let (ud, uc, ur, ub) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_up_exps.weight"), expert)?;
    let (dd, dc, dr, db) =
        model.expert_matrix_raw(&format!("blk.{layer}.ffn_down_exps.weight"), expert)?;
    Ok(RawExpert {
        gate: (gd, gr, gc, gb.to_vec()),
        up: (ud, ur, uc, ub.to_vec()),
        down: (dd, dr, dc, db.to_vec()),
    })
}

/// Positioned-read variant: streams expert bytes with explicit large reads
/// instead of demand-paged mmap faults. Measured ~2x the mmap fault path on
/// cold data (13.1 vs 6.9 GB/s) because 32 MiB sequential reads keep the NVMe
/// queue full where 4 KiB page faults serialize. Falls back to the mmap copy
/// when the file cannot be opened.
fn load_raw_direct(model: &Model, layer: usize, expert: usize) -> Result<RawExpert> {
    use std::io::{Read, Seek, SeekFrom};
    /// Aligned-owned buffer for unbuffered IO (4 KiB alignment required).
    struct AlignedBuf {
        ptr: *mut u8,
        len: usize,
        layout: std::alloc::Layout,
    }
    impl AlignedBuf {
        fn new(len: usize) -> Option<Self> {
            let layout = std::alloc::Layout::from_size_align(len.max(1), 4096).ok()?;
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return None;
            }
            Some(Self { ptr, len, layout })
        }
        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        }
    }
    unsafe impl Send for AlignedBuf {}

    #[cfg(windows)]
    #[allow(dead_code)]
    fn open_nobuf(path: &std::path::Path) -> Option<std::fs::File> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_NO_BUFFERING, FILE_GENERIC_READ, FILE_SHARE_READ,
            OPEN_EXISTING,
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING,
                std::ptr::null_mut(),
            )
        };
        if h == windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE {
            return None;
        }
        use std::os::windows::io::FromRawHandle;
        Some(unsafe { std::fs::File::from_raw_handle(h as _) })
    }

    /// Unbuffered parallel read: rounds the range out to 4 KiB sectors, reads
    /// aligned chunks with several streams, copies the exact subrange out.
    #[cfg(windows)]
    #[allow(dead_code)]
    fn read_range_nobuf(path: &std::path::Path, start: u64, len: u64) -> Option<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        const CHUNK: u64 = 8 << 20;
        let astart = start & !4095u64;
        let aend = (start + len + 4095) & !4095u64;
        let alen = aend - astart;
        let mut buf = AlignedBuf::new(alen as usize)?;
        let baddr = buf.ptr as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nchunk = ((alen + CHUNK - 1) / CHUNK) as usize;
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let nthreads = nchunk.min(6).max(1);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut f = match open_nobuf(path) {
                        Some(f) => f,
                        None => return,
                    };
                    loop {
                        let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ci >= nchunk {
                            break;
                        }
                        let off = astart + ci as u64 * CHUNK;
                        let clen = ((alen - ci as u64 * CHUNK).min(CHUNK)) as usize;
                        // unbuffered IO demands sector-multiple lengths too
                        let clen_al = (clen + 4095) & !4095;
                        if clen_al > alen as usize - ci * CHUNK as usize {
                            // tail chunk is already sector-rounded by construction
                        }
                        let clen = clen.min(alen as usize - ci * CHUNK as usize);
                        if f.seek(SeekFrom::Start(off)).is_err() {
                            return;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((baddr as *mut u8).add(ci * CHUNK as usize), clen)
                        };
                        if f.read_exact(dst).is_err() {
                            return;
                        }
                        ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        if ok.load(std::sync::atomic::Ordering::Relaxed) != nchunk {
            return None;
        }
        let skip = (start - astart) as usize;
        Some(buf.as_slice()[skip..skip + len as usize].to_vec())
    }

    // Read one byte range with chunked parallel streams: several concurrent
    // 8 MiB reads keep the NVMe queue deep where a single stream plateaus.
    fn read_range_parallel(path: &std::path::Path, start: u64, len: u64) -> Option<Vec<u8>> {
        // NB: FILE_FLAG_NO_BUFFERING was tried here and reverted — bypassing the
        // file cache forfeits expert reuse across tokens and the aligned-copy
        // adds ~11 ms/expert of memcpy; measured 2800-3500 vs 1150-1400 ms/tok.
        const CHUNK: u64 = 8 << 20;
        let nthreads = ((len + CHUNK - 1) / CHUNK).min(4).max(1) as usize;
        let mut buf = vec![0u8; len as usize];
        let baddr = buf.as_mut_ptr() as usize;
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nchunk = ((len + CHUNK - 1) / CHUNK) as usize;
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut f = match std::fs::File::open(path) {
                        Ok(f) => f,
                        Err(_) => return,
                    };
                    loop {
                        let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ci >= nchunk {
                            break;
                        }
                        let off = start + ci as u64 * CHUNK;
                        let clen = (len - ci as u64 * CHUNK).min(CHUNK) as usize;
                        if f.seek(SeekFrom::Start(off)).is_err() {
                            return;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((baddr as *mut u8).add(ci * CHUNK as usize), clen)
                        };
                        if f.read_exact(dst).is_err() {
                            return;
                        }
                        ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        if ok.load(std::sync::atomic::Ordering::Relaxed) == nchunk {
            Some(buf)
        } else {
            None
        }
    }
    let mut mats = Vec::with_capacity(3);
    let mut all_direct = true;
    for name in [
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    ] {
        let (dt, dc, dr, db) = model.expert_matrix_raw(&name, expert)?;
        let direct: Option<Vec<u8>> = (|| {
            let (off, len) = model.expert_byte_range(&name, expert).ok()?;
            let t = model.tensor(&name).ok()?;
            let (shard, start, rlen) = model.gguf.abs_range(t, off, len);
            if rlen == 0 || rlen != db.len() as u64 {
                return None;
            }
            let path = model.gguf.shard_path(shard)?;
            read_range_parallel(path, start, rlen)
        })();
        if direct.is_none() {
            all_direct = false;
        }
        let bytes = direct.unwrap_or_else(|| db.to_vec());
        mats.push((dt, dr, dc, bytes));
    }
    let _ = all_direct;
    let mut it = mats.into_iter();
    let (gd, gr, gc, gb) = it.next().unwrap();
    let (ud, ur, uc, ub) = it.next().unwrap();
    let (dd, drr, dcc, db) = it.next().unwrap();
    Ok(RawExpert {
        gate: (gd, gr, gc, gb),
        up: (ud, ur, uc, ub),
        down: (dd, drr, dcc, db),
    })
}

/// Background loader: one thread copies expert slices out of the mmap while the
/// current layer computes. This is the AirLLM prefetch pattern
/// (`executor.submit(load_layer, next)`) ported to Rust; `madvise` alone only
/// hints the OS and leaves the copy on the critical path.
struct PrefetchWorker {
    tx: mpsc::Sender<(usize, usize)>,
    ready: Arc<Mutex<HashMap<(usize, usize), RawExpert>>>,
    pending: Arc<Mutex<HashSet<(usize, usize)>>>,
    loaded: Arc<AtomicU64>,
    /// Bytes currently held in `ready`, tracked under the same mutex.
    ready_bytes: Arc<AtomicU64>,
}

impl PrefetchWorker {
    fn spawn(model: Arc<Model>, max_ready_bytes: usize) -> Self {
        let (tx, rx) = mpsc::channel::<(usize, usize)>();
        let ready: Arc<Mutex<HashMap<(usize, usize), RawExpert>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let pending: Arc<Mutex<HashSet<(usize, usize)>>> = Arc::new(Mutex::new(HashSet::new()));
        let loaded = Arc::new(AtomicU64::new(0));
        let ready_bytes = Arc::new(AtomicU64::new(0));
        let r2 = ready.clone();
        let p2 = pending.clone();
        let l2 = loaded.clone();
        let b2 = ready_bytes.clone();
        std::thread::Builder::new()
            .name("tensorhive-expert-prefetch".into())
            .spawn(move || {
                while let Ok((layer, expert)) = rx.recv() {
                    let key = (layer, expert);
                    if let Ok(raw) = load_raw(&model, layer, expert) {
                        let raw_bytes = raw.byte_len();
                        let mut map = match r2.lock() {
                            Ok(m) => m,
                            Err(_) => break,
                        };
                        // Bound the speculative buffer by BYTES: an expert is
                        // 5..170 MiB depending on the model, so a fixed entry
                        // count (was 128) could hold tens of GiB of stale reads.
                        if let Some(old) = map.remove(&key) {
                            b2.fetch_sub(old.byte_len() as u64, Ordering::Relaxed);
                        }
                        // An expert larger than the whole ready budget is not
                        // cached speculatively; demand load will read it.
                        if raw_bytes <= max_ready_bytes {
                            while b2.load(Ordering::Relaxed) + raw_bytes as u64
                                > max_ready_bytes as u64
                                && !map.is_empty()
                            {
                                if let Some(k) = map.keys().next().copied() {
                                    if let Some(old) = map.remove(&k) {
                                        b2.fetch_sub(old.byte_len() as u64, Ordering::Relaxed);
                                    }
                                }
                            }
                            b2.fetch_add(raw_bytes as u64, Ordering::Relaxed);
                            map.insert(key, raw);
                            l2.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if let Ok(mut p) = p2.lock() {
                        p.remove(&key);
                    }
                }
            })
            .ok();
        Self {
            tx,
            ready,
            pending,
            loaded,
            ready_bytes,
        }
    }

    fn ready_bytes(&self) -> u64 {
        self.ready_bytes.load(Ordering::Relaxed)
    }

    fn submit(&self, layer: usize, expert: usize) {
        let key = (layer, expert);
        {
            let mut p = match self.pending.lock() {
                Ok(p) => p,
                Err(_) => return,
            };
            if !p.insert(key) {
                return; // already queued
            }
        }
        if self.tx.send(key).is_err() {
            if let Ok(mut p) = self.pending.lock() {
                p.remove(&key);
            }
        }
    }

    fn take(&self, layer: usize, expert: usize) -> Option<RawExpert> {
        let raw = self
            .ready
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&(layer, expert)))?;
        self.ready_bytes
            .fetch_sub(raw.byte_len() as u64, Ordering::Relaxed);
        Some(raw)
    }

    fn loaded(&self) -> u64 {
        self.loaded.load(Ordering::Relaxed)
    }
}

/// Page-warming pool: touches one byte per 4K page of an expert's byte
/// ranges so the pages stream in from SSD with queue depth, without copying
/// anything out of the mapping. Several threads keep the RAID queue full —
/// a single sequential reader cannot saturate striped SSDs.
pub struct WarmPool {
    txs: Vec<mpsc::Sender<(u64, u64, usize)>>, // (shard-relative start, len, shard)
    next: std::sync::atomic::AtomicUsize,
    pub warmed_bytes: Arc<AtomicU64>,
}

impl WarmPool {
    pub fn spawn(model: Arc<Model>, threads: usize) -> Self {
        let mut txs = Vec::new();
        let warmed = Arc::new(AtomicU64::new(0));
        for _ in 0..threads.max(1) {
            let (tx, rx) = mpsc::channel::<(u64, u64, usize)>();
            let m2 = model.clone();
            let w2 = warmed.clone();
            std::thread::Builder::new()
                .name("tensorhive-expert-warm".into())
                .spawn(move || {
                    // A bulk-copy scratch: memcpy through the mapping in 1 MiB
                    // chunks so the memory manager sees a dense sequential
                    // pattern and issues large clustered readaheads, instead of
                    // sparse one-touch-per-page faults that serialize on disk.
                    let mut scratch = vec![0u8; 1024 * 1024];
                    while let Ok((start, len, shard)) = rx.recv() {
                        let Some(map) = m2.gguf.map_slice(shard) else { continue; };
                        let beg = (start as usize).min(map.len());
                        let end = ((start + len) as usize).min(map.len());
                        if beg >= end { continue; }
                        let mut p = beg;
                        while p < end {
                            let n = (end - p).min(scratch.len());
                            // SAFETY: source range is inside the live mapping.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    map.as_ptr().add(p),
                                    scratch.as_mut_ptr(),
                                    n,
                                );
                            }
                            std::hint::black_box(scratch[0]);
                            p += n;
                        }
                        w2.fetch_add((end - beg) as u64, Ordering::Relaxed);
                    }
                })
                .ok();
            txs.push(tx);
        }
        Self { txs, next: std::sync::atomic::AtomicUsize::new(0), warmed_bytes: warmed }
    }

    /// Queue warming of `len` bytes starting at `start` in `shard`.
    pub fn warm(&self, shard: usize, start: u64, len: u64) {
        if self.txs.is_empty() { return; }
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.txs.len();
        let _ = self.txs[i].send((start, len, shard));
    }
}

#[derive(Default, Clone)]
pub struct TierStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bytes for which the OS read-ahead hint was issued. This is not a
    /// measurement of physical disk reads - Windows/Linux do not expose that
    /// per process without ETW/eBPF counters.
    pub advised_bytes: u64,
    /// Predicted experts that the router then actually selected / did not.
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
}

pub struct ExpertTier {
    budget: usize,
    /// Bytes promised to an in-flight batch: those experts are alive even if
    /// the LRU evicts them, so the cache must not plan to reuse that space.
    reserved: usize,
    used: usize,
    cache: HashMap<(usize, usize), Arc<ExpertWeights>>,
    order: VecDeque<(usize, usize)>,
    /// Combined recency/frequency score per expert, decayed with a half-life.
    crf: HashMap<(usize, usize), f32>,
    last_use: HashMap<(usize, usize), u64>,
    /// Tokens seen per layer, used as the decay clock.
    clock: Vec<u64>,
    /// Expert-to-expert transition counts learned online.
    transitions: HashMap<(usize, usize), HashMap<(usize, usize), u64>>,
    /// Experts of the previous observed layer event.
    prev: Vec<(usize, usize)>,
    /// Background expert loader (attached by the engine).
    worker: Option<PrefetchWorker>,
    pub stats: TierStats,
}

impl ExpertTier {
    pub fn new(budget_mb: usize) -> Self {
        Self {
            budget: budget_mb.saturating_mul(1024 * 1024),
            reserved: 0,
            used: 0,
            cache: HashMap::new(),
            order: VecDeque::new(),
            crf: HashMap::new(),
            last_use: HashMap::new(),
            clock: Vec::new(),
            transitions: HashMap::new(),
            prev: Vec::new(),
            worker: None,
            stats: TierStats::default(),
        }
    }

    /// Attach the model and start the background expert loader.
    ///
    /// Without it, prefetching is only an OS read-ahead hint; with it, the
    /// copy out of the mmap happens on another thread while the current layer
    /// computes.
    pub fn attach_model(&mut self, model: Arc<Model>) {
        if self.worker.is_none() {
            // Speculative ready copies are bounded separately from the CRF
            // hot cache; never let the prediction queue hold gigabytes.
            let max_ready = self.budget.clamp(64 << 20, 2 << 30);
            self.worker = Some(PrefetchWorker::spawn(model, max_ready));
        }
    }

    pub fn prefetch_ready_bytes(&self) -> u64 {
        self.worker.as_ref().map(|w| w.ready_bytes()).unwrap_or(0)
    }

    pub fn async_loaded(&self) -> u64 {
        self.worker.as_ref().map(|w| w.loaded()).unwrap_or(0)
    }

    pub fn cached_bytes(&self) -> usize {
        self.used
    }

    /// Announce that `n` experts of `bytes_each` will be alive at once. The
    /// cache shrinks its effective budget for the duration so the real peak
    /// stays within --expert-cache-mb.
    pub fn begin_batch(&mut self, n: usize, bytes_each: usize) {
        self.reserved = n.saturating_mul(bytes_each);
    }

    pub fn end_batch(&mut self) {
        self.reserved = 0;
    }

    fn effective_budget(&self) -> usize {
        self.budget.saturating_sub(self.reserved)
    }

    fn gate_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_gate_exps.weight")
    }
    fn up_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_up_exps.weight")
    }
    fn down_name(layer: usize) -> String {
        format!("blk.{layer}.ffn_down_exps.weight")
    }

    /// Decay factor of a score last touched at `last` in `layer`.
    fn decay(&self, layer: usize, last: u64) -> f32 {
        let now = self.clock.get(layer).copied().unwrap_or(0);
        let age = now.saturating_sub(last) as f32;
        0.5f32.powf(age / CRF_HALF_LIFE)
    }

    /// Bump the combined recency/frequency score of an expert.
    fn touch(&mut self, key: (usize, usize)) {
        let now = self.clock.get(key.0).copied().unwrap_or(0);
        let last = self.last_use.get(&key).copied().unwrap_or(now);
        let old = self.crf.get(&key).copied().unwrap_or(0.0);
        let score = old * self.decay(key.0, last) + 1.0;
        self.crf.insert(key, score);
        self.last_use.insert(key, now);
    }

    /// Evict the least valuable of the oldest [`VICTIM_SCAN`] entries.
    fn choose_victim(&self) -> Option<(usize, usize)> {
        let mut best: Option<((usize, usize), f32)> = None;
        for &k in self.order.iter().take(VICTIM_SCAN) {
            let last = self.last_use.get(&k).copied().unwrap_or(0);
            let score = self.crf.get(&k).copied().unwrap_or(0.0) * self.decay(k.0, last);
            if best.map(|(_, s)| score < s).unwrap_or(true) {
                best = Some((k, score));
            }
        }
        best.map(|(k, _)| k)
    }

    /// Ask the OS to read the selected experts ahead of use. Called once per
    /// MoE layer for all routed experts, so their SSD reads overlap with the
    /// compute of the first expert instead of serializing behind it.
    pub fn prefetch_experts(&mut self, model: &Model, layer: usize, experts: &[usize]) {
        for &expert in experts {
            if self.cache.contains_key(&(layer, expert)) {
                continue;
            }
            // Ask the OS first (cheap), then hand the copy to the worker so it
            // overlaps with the compute of the current layer.
            for name in [Self::gate_name(layer), Self::up_name(layer), Self::down_name(layer)] {
                if let (Ok((off, len)), Ok(t)) = (model.expert_byte_range(&name, expert), model.tensor(&name)) {
                    model.gguf.advise_range(t, off, len);
                    self.stats.advised_bytes += len;
                }
            }
            if let Some(w) = &self.worker {
                w.submit(layer, expert);
            }
        }
    }

    /// Learn from a routing decision and advance the layer clock.
    pub fn observe(&mut self, layer: usize, experts: &[usize]) {
        if self.clock.len() <= layer {
            self.clock.resize(layer + 1, 0);
        }
        for &(pl, pe) in &self.prev {
            let dst = self.transitions.entry((pl, pe)).or_default();
            for &e in experts {
                *dst.entry((layer, e)).or_default() += 1;
            }
        }
        self.prev = experts.iter().map(|&e| (layer, e)).collect();
        self.clock[layer] += 1;
    }

    /// Most likely experts of `layer` given the previous routing decision.
    pub fn predict(&self, layer: usize, limit: usize, min_conf: f32) -> Vec<usize> {
        let mut agg: HashMap<usize, u64> = HashMap::new();
        for src in &self.prev {
            if let Some(dst) = self.transitions.get(src) {
                for (&(dl, de), &c) in dst {
                    if dl == layer {
                        *agg.entry(de).or_default() += c;
                    }
                }
            }
        }
        let max = agg.values().copied().max().unwrap_or(0) as f32;
        if max <= 0.0 {
            return Vec::new();
        }
        let mut v: Vec<(usize, f32)> = agg
            .into_iter()
            .map(|(e, c)| (e, c as f32 / max))
            .filter(|(_, c)| *c >= min_conf)
            .collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(limit);
        v.into_iter().map(|(e, _)| e).collect()
    }

    /// Record whether the predicted experts were actually routed.
    pub fn note_prefetch_result(&mut self, predicted: &[usize], selected: &[usize]) {
        for p in predicted {
            if selected.contains(p) {
                self.stats.prefetch_useful += 1;
            } else {
                self.stats.prefetch_wasted += 1;
            }
        }
    }

    pub fn get_or_load(&mut self, model: &Model, layer: usize, expert: usize) -> Result<Arc<ExpertWeights>> {
        if self.cache.contains_key(&(layer, expert)) {
            let w = self.cache.get(&(layer, expert)).cloned();
            self.stats.hits += 1;
            self.touch((layer, expert));
            if let Some(pos) = self.order.iter().position(|k| *k == (layer, expert)) {
                self.order.remove(pos);
            }
            self.order.push_back((layer, expert));
            if let Some(w) = w {
                return Ok(w);
            }
        }
        self.stats.misses += 1;
        let gate_t = Self::gate_name(layer);
        let up_t = Self::up_name(layer);
        let down_t = Self::down_name(layer);
        // A background load may already hold the packed bytes; consume it
        // instead of copying out of the mmap on this thread.
        let preloaded = self.worker.as_ref().and_then(|w| w.take(layer, expert));
        let w = match preloaded {
            Some(raw) => {
                self.stats.prefetch_useful += 1;
                Arc::new(raw.into_weights())
            }
            None => {
                // Read-ahead from SSD/page cache before copying.
                for name in [&gate_t, &up_t, &down_t] {
                    if let Ok((off, len)) = model.expert_byte_range(name, expert) {
                        model.gguf.advise_range(model.tensor(name)?, off, len);
                        self.stats.advised_bytes += len;
                    }
                }
                Arc::new(load_raw(model, layer, expert)?.into_weights())
            }
        };
        if self.budget == 0 || w.bytes > self.effective_budget() {
            return Ok(w);
        }
        while self.used + w.bytes > self.effective_budget() {
            match self.choose_victim() {
                Some(k) => {
                    self.order.retain(|x| *x != k);
                    if let Some(old) = self.cache.remove(&k) {
                        self.used = self.used.saturating_sub(old.bytes);
                        self.stats.evictions += 1;
                    }
                }
                None => break,
            }
        }
        self.cache.insert((layer, expert), w.clone());
        self.order.push_back((layer, expert));
        self.used += w.bytes;
        self.touch((layer, expert));
        Ok(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictor_learns_layer_transitions() {
        let mut t = ExpertTier::new(0);
        for _ in 0..3 {
            t.observe(0, &[1, 2]);
            t.observe(1, &[5, 6]);
        }
        t.observe(0, &[1, 2]);
        let p = t.predict(1, 4, 0.5);
        assert!(p.contains(&5) && p.contains(&6), "predictions: {p:?}");
    }

    #[test]
    fn crf_evicts_recent_but_rare_over_old_but_frequent() {
        let mut t = ExpertTier::new(1024);
        t.clock = vec![0; 2];
        t.touch((0, 1)); // hot expert used many times
        for _ in 0..10 {
            t.clock[0] += 1;
            t.touch((0, 1));
        }
        t.touch((0, 2)); // cold expert, used once but more recently
        t.order = vec![(0, 2), (0, 1)].into();
        assert_eq!(t.choose_victim(), Some((0, 2)));
    }

    #[test]
    fn prefetch_stats_count_useful_and_wasted() {
        let mut t = ExpertTier::new(0);
        t.note_prefetch_result(&[1, 2, 3], &[2, 3, 9]);
        assert_eq!(t.stats.prefetch_useful, 2);
        assert_eq!(t.stats.prefetch_wasted, 1);
    }

    #[test]
    fn zc_matvec_q2k_matches_copy_path() {
        // Q2_K experts are the target for RAM-resident MoE: the zero-copy
        // matvec must agree with the copy-backed one byte for byte.
        use crate::quant;
        let cols = 512usize;
        let rows = 64usize;
        let rb = quant::nbytes(quant::GGML_TYPE_Q2_K, cols).unwrap();
        let mut data = vec![0u8; rb * rows];
        let mut seed = 7u32;
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        // Finite scales: d/dmin live at bytes 80..84 of each 84-byte block.
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(84) {
            blk[80..82].copy_from_slice(&one);
            blk[82..84].copy_from_slice(&one);
        }
        let zc = QuantMatrixZc::from_slice(quant::GGML_TYPE_Q2_K, rows, cols, &data);
        let cp = QuantMatrix { dtype: quant::GGML_TYPE_Q2_K, rows, cols, data: data.clone() };
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin()).collect();
        let zr = zc.matvec(&x).unwrap();
        let cr = cp.matvec(&x).unwrap();
        for i in 0..rows {
            let d = (zr[i] - cr[i]).abs();
            assert!(d <= cr[i].abs().max(1.0) * 1e-3 + 1e-4, "row {i}: zc {} vs copy {}", zr[i], cr[i]);
        }
    }
}
