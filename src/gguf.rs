// gguf.rs — GGUF v2/v3 reader (metadata, tensor table, mmap data).
//
// The file is memory-mapped read-only: weights are demand-paged by the OS.
// That is the "RAM/SSD tier" baseline — the engine never copies the whole
// model into RAM.

use crate::quant;
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U8(v) => Some(*v as u64),
            MetaValue::U16(v) => Some(*v as u64),
            MetaValue::U32(v) => Some(*v as u64),
            MetaValue::U64(v) => Some(*v),
            MetaValue::I8(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I16(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetaValue::F32(v) => Some(*v),
            MetaValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64,
    /// Index of the GGUF shard this tensor lives in (0 for single-file models).
    pub shard: usize,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = match self.pos.checked_add(n) {
            Some(e) if e <= self.data.len() => e,
            _ => bail!("unexpected end of file at offset {}", self.pos),
        };
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = usize::try_from(self.u64()?).context("string length overflow")?;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).to_string())
    }
    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.u32()? as i32),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::String(self.string()?),
            9 => {
                let inner = self.u32()?;
                if inner == 9 {
                    bail!("nested GGUF arrays are invalid");
                }
                let n = usize::try_from(self.u64()?).context("array length overflow")?;
                // Every element occupies at least one byte on the wire, so a
                // count beyond the remaining input is corrupt  refuse the
                // allocation instead of aborting on a huge Vec::with_capacity.
                if n > self.data.len().saturating_sub(self.pos) {
                    bail!("array of {n} elements exceeds remaining input");
                }
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(inner)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(self.f64()?),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
}

pub struct Gguf {
    pub version: u32,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    pub data_start: usize,
    /// One mmap per shard; multi-part models (`...-00001-of-00002.gguf`) are
    /// opened as a single logical model with tensors tagged by shard.
    maps: Vec<Mmap>,
    data_starts: Vec<usize>,
    /// Source file per shard, for direct positioned reads that bypass the
    /// demand-paged mmap path (measurably faster for cold streaming).
    shard_files: Vec<std::path::PathBuf>,
}

/// Byte length of a tensor payload with overflow-checked arithmetic.
fn tensor_data_len(t: &TensorInfo) -> Result<u64> {
    let mut n: u64 = 1;
    for d in &t.dims {
        n = n
            .checked_mul(*d)
            .with_context(|| format!("tensor {} dimensions overflow", t.name))?;
    }
    let n = usize::try_from(n).with_context(|| format!("tensor {} element count overflow", t.name))?;
    let len = quant::nbytes(t.dtype, n)?;
    u64::try_from(len).context("tensor byte length overflow")
}

/// Up-front structural validation of every tensor against its shard file:
/// computable size, aligned offset, extent inside the mapping and no
/// overlap with other tensors. Truncated or corrupt files fail here at
/// load time instead of halfway through inference. Tensors of unsupported
/// dtypes keep the lazy error path: their sizes cannot be computed, but
/// they may belong to a model this engine can still partially inspect.
fn validate_layout(tensors: &[TensorInfo], maps: &[Mmap], data_starts: &[usize], alignment: usize) -> Result<()> {
    let mut ranges: Vec<(usize, u64, u64, &str)> = Vec::with_capacity(tensors.len());
    for t in tensors {
        let map = maps
            .get(t.shard)
            .with_context(|| format!("tensor {} refers to missing shard {}", t.name, t.shard))?;
        if t.offset % alignment as u64 != 0 {
            bail!("tensor {} offset {} not aligned to {}", t.name, t.offset, alignment);
        }
        let mut elems: u64 = 1;
        for d in &t.dims {
            elems = elems
                .checked_mul(*d)
                .with_context(|| format!("tensor {} dimensions overflow", t.name))?;
        }
        let n = usize::try_from(elems)
            .with_context(|| format!("tensor {} element count overflow", t.name))?;
        // Unsupported dtypes keep the lazy error path: their size cannot be
        // computed, and the file may still be partially inspectable.
        let len = match quant::nbytes(t.dtype, n) {
            Ok(v) => v as u64,
            Err(_) => continue,
        };
        let start = (data_starts[t.shard] as u64)
            .checked_add(t.offset)
            .with_context(|| format!("tensor {} offset overflow", t.name))?;
        let end = start
            .checked_add(len)
            .with_context(|| format!("tensor {} extent overflow", t.name))?;
        if end > map.len() as u64 {
            bail!(
                "tensor {} extends past end of shard {} ({} bytes needed, file has {}): the file is truncated or corrupt",
                t.name,
                t.shard,
                end,
                map.len()
            );
        }
        ranges.push((t.shard, start, end, t.name.as_str()));
    }
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[0].0 == w[1].0 && w[1].1 < w[0].2 {
            bail!("tensors {} and {} overlap in shard {}", w[0].3, w[1].3, w[0].0);
        }
    }
    Ok(())
}

/// Split `model-00002-of-00003.gguf` into ("model", 2, 3).
fn parse_shard_name(name: &str) -> Option<(String, u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    // "model-00002-of-00003" -> ("model-00002-of", "00003")
    let (head, tail) = stem.rsplit_once('-')?;
    let total: u32 = tail.parse().ok()?;
    let head = head.strip_suffix("-of")?;
    let (prefix, idx) = head.rsplit_once('-')?;
    let idx: u32 = idx.parse().ok()?;
    if idx == 0 || total == 0 || idx > total || total > 9999 {
        return None;
    }
    Some((prefix.to_string(), idx, total))
}

/// Parse one GGUF shard's header; tensors are tagged with `shard`.
fn parse_shard(map: &Mmap, shard: usize) -> Result<(u32, HashMap<String, MetaValue>, Vec<TensorInfo>, usize)> {
    if map.len() < 24 {
        bail!("file too small for GGUF");
    }
    let mut r = Reader { data: map, pos: 0 };
    let magic = r.u32()?;
    if magic != GGUF_MAGIC {
        bail!("not a GGUF file (magic 0x{magic:08x})");
    }
    let version = r.u32()?;
    if version < 2 || version > 3 {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = r.u64()?;
    let meta_count = r.u64()?;
    // Wire minimums: a metadata entry is key-length(8)+type(4)+value(>=1),
    // a tensor entry name-length(8)+n_dims(4)+dtype(4)+offset(8). Counts
    // beyond what the remaining bytes can hold are corrupt; checking before
    // with_capacity keeps hostile files from aborting the process.
    let remaining = r.data.len().saturating_sub(r.pos) as u64;
    if meta_count > remaining / 13 {
        bail!("metadata count {meta_count} impossible for {} byte file", r.data.len());
    }
    if tensor_count > remaining / 24 {
        bail!("tensor count {tensor_count} impossible for {} byte file", r.data.len());
    }
    let tensor_count = tensor_count as usize;
    let meta_count = meta_count as usize;
    let mut metadata = HashMap::with_capacity(meta_count);
    for _ in 0..meta_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let value = r.value(ty)?;
        metadata.insert(key, value);
    }
    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = r.u32()? as usize;
        if n_dims > 8 {
            bail!("tensor {name} has {n_dims} dimensions");
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let dtype = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo { name, dims, dtype, offset, shard });
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    if alignment == 0 || alignment > (1 << 20) {
        bail!("implausible GGUF alignment {alignment}");
    }
    let alignment = alignment as usize;
    let data_start = align_up(r.pos, alignment);
    if data_start > map.len() {
        bail!("tensor data offset beyond end of file");
    }
    Ok((version, metadata, tensors, data_start))
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(unsafe { Mmap::map(&file)? })
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        // Multi-part models: open every shard and merge the tensor tables.
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let mut shard_paths: Vec<std::path::PathBuf> = Vec::new();
        if let Some((prefix, _idx, total)) = parse_shard_name(&fname) {
            let dir = path.parent().unwrap_or(Path::new("."));
            let mut all: Vec<std::path::PathBuf> = Vec::new();
            let mut complete = true;
            for i in 1..=total {
                let p = dir.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
                if !p.exists() {
                    complete = false;
                    break;
                }
                all.push(p);
            }
            // A name that merely looks like a shard must not break single-file
            // models: only use the set if every shard is present.
            if complete {
                shard_paths = all;
            } else {
                shard_paths.push(path.to_path_buf());
            }
        } else {
            shard_paths.push(path.to_path_buf());
        }

        let mut maps = Vec::with_capacity(shard_paths.len());
        let mut data_starts = Vec::with_capacity(shard_paths.len());
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut metadata: HashMap<String, MetaValue> = HashMap::new();
        let mut version = 0u32;
        for (i, p) in shard_paths.iter().enumerate() {
            let map = map_file(p)?;
            let (v, md, mut ts, ds) = parse_shard(&map, i)?;
            if i == 0 {
                version = v;
                metadata = md;
            }
            tensors.append(&mut ts);
            data_starts.push(ds);
            maps.push(map);
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        validate_layout(&tensors, &maps, &data_starts, alignment)?;
        let mut tensor_index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            tensor_index.entry(t.name.clone()).or_insert(i);
        }
        let data_start = data_starts[0];
        Ok(Self { version, metadata, tensors, tensor_index, data_start, maps, data_starts, shard_files: shard_paths })
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }
    pub fn get_array(&self, key: &str) -> Option<&[MetaValue]> {
        self.metadata.get(key).and_then(|v| v.as_array())
    }

    /// Absolute byte range of a tensor region within its shard mapping.
    pub fn abs_range(&self, t: &TensorInfo, byte_off: u64, byte_len: u64) -> (usize, u64, u64) {
        (t.shard, self.data_starts[t.shard] as u64 + t.offset + byte_off, byte_len)
    }

    /// Immutable view of a shard mapping for page-warming workers.
    pub fn map_slice(&self, shard: usize) -> Option<&[u8]> {
        self.maps.get(shard).map(|m| &m[..])
    }

    /// Absolute file position of a tensor's first payload byte:
    /// (shard index, offset within that shard's file).
    pub fn tensor_file_pos(&self, t: &TensorInfo) -> (usize, u64) {
        (t.shard, self.data_starts[t.shard] as u64 + t.offset)
    }

    /// Path of a shard file for direct positioned reads.
    pub fn shard_path(&self, shard: usize) -> Option<&std::path::Path> {
        self.shard_files.get(shard).map(|p| p.as_path())
    }

    /// Path of the primary shard.
    pub fn primary_path(&self) -> &std::path::Path {
        &self.shard_files[0]
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Byte length of a tensor's payload.
    pub fn tensor_nbytes(&self, t: &TensorInfo) -> Result<usize> {
        tensor_data_len(t).map(|v| v as usize)
    }

    /// Raw tensor bytes (memory-mapped, no copy).
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let len = self.tensor_nbytes(t)?;
        let map = self
            .maps
            .get(t.shard)
            .with_context(|| format!("tensor {} refers to missing shard {}", t.name, t.shard))?;
        let off = usize::try_from(t.offset).context("tensor offset overflow")?;
        let end = self.data_starts[t.shard]
            .checked_add(off)
            .and_then(|s| s.checked_add(len))
            .with_context(|| format!("tensor {} extent overflow", t.name))?;
        if end > map.len() {
            bail!("tensor {} extends past EOF", t.name);
        }
        Ok(&map[end - len..end])
    }

    /// Dequantize a whole tensor into f32.
    pub fn tensor_f32(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let n: u64 = t.dims.iter().product();
        let mut out = vec![0f32; n as usize];
        quant::dequant(t.dtype, self.tensor_bytes(t)?, &mut out)?;
        Ok(out)
    }

    /// Advise the OS that a byte range will be needed soon (SSD read-ahead).
    pub fn advise_range(&self, t: &TensorInfo, byte_off: u64, byte_len: u64) {
        let Some(map) = self.maps.get(t.shard) else {
            return;
        };
        let start = self.data_starts[t.shard] as u64 + t.offset + byte_off;
        let end = (start + byte_len).min(map.len() as u64);
        if start >= end {
            return;
        }
        let ptr = unsafe { map.as_ptr().add(start as usize) };
        let len = (end - start) as usize;
        #[cfg(unix)]
        unsafe {
            libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_WILLNEED);
        }
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{
                PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let entry = WIN32_MEMORY_RANGE_ENTRY {
                VirtualAddress: ptr as *mut std::ffi::c_void,
                NumberOfBytes: len,
            };
            let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
        }
        #[cfg(not(any(unix, windows)))]
        unsafe {
            // Portable fallback: touch one byte per page.
            let mut acc = 0u8;
            let mut i = 0usize;
            while i < len {
                acc ^= *ptr.add(i);
                i += 4096;
            }
            std::hint::black_box(acc);
        }
    }

    /// Advise the OS that a byte range of the mmap is no longer needed:
    /// the pages are dropped from memory and simply re-fault from the file
    /// if touched again. This is the memory-pressure valve of the tiered
    /// expert design — once an expert is uploaded to VRAM or copied into
    /// the RAM tier, its mmap bytes are dead weight that would otherwise
    /// sit in the working set forever on a model this close to RAM size.
    pub fn discard_range(&self, shard: usize, byte_start: u64, byte_len: u64) {
        // Gated behind an env var: each unlock walks thousands of page
        // table entries and the resulting TLB shootdowns stall every
        // compute core, which measured slower overall than the trimmer
        // pressure it relieved. Kept for experimentation.
        if std::env::var("TENSORHIVE_UNLOCK_DISCARD").is_err() {
            return;
        }
        let Some(map) = self.maps.get(shard) else {
            return;
        };
        // Round outward to whole pages; a neighbour expert's edge page
        // re-faults for free, while an unaligned call would fail outright.
        let page = 4096u64;
        let start = byte_start & !(page - 1);
        let end = ((byte_start + byte_len) + page - 1) & !(page - 1);
        let end = end.min(map.len() as u64);
        if start >= end {
            return;
        }
        let ptr = unsafe { map.as_ptr().add(start as usize) };
        let len = (end - start) as usize;
        #[cfg(unix)]
        unsafe {
            libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_DONTNEED);
        }
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::VirtualUnlock;
            // VirtualUnlock is the only Windows primitive that drops
            // file-backed pages from the process working set: the pages
            // revert to the standby list (still valid, counted available)
            // instead of being force-reloaded on the next reference.
            // DiscardVirtualMemory cannot do this job at all — it fails
            // with ERROR_USER_MAPPED_FILE on any file-backed view. The
            // ERROR_NOT_LOCKED return below is expected and harmless: the
            // unlock side effect applies regardless.
            let r = VirtualUnlock(ptr as *mut std::ffi::c_void, len);
            if std::env::var("TENSORHIVE_DISCARD_TRACE").is_ok() {
                use std::sync::atomic::AtomicU64 as A64;
                static N: A64 = A64::new(0);
                static BYTES: A64 = A64::new(0);
                static FAILS: A64 = A64::new(0);
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                if r == 0 {
                    let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if e != 158 {
                        FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let n = N.load(std::sync::atomic::Ordering::Relaxed);
                if n % 30 == 1 {
                    eprintln!(
                        "[discard] calls {} ok-bytes {:.1}GB fails {}",
                        n,
                        BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
                        FAILS.load(std::sync::atomic::Ordering::Relaxed)
                    );
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (ptr, len);
        }
    }

    pub fn file_size(&self) -> usize {
        self.maps.iter().map(|m| m.len()).sum()
    }

    /// Number of GGUF shards in this model.
    pub fn shards(&self) -> usize {
        self.maps.len()
    }
}

fn align_up(v: usize, a: usize) -> usize {    if a == 0 {
        v
    } else {
        (v + a - 1) / a * a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn shard_names_parse() {
        assert_eq!(
            parse_shard_name("model-00002-of-00003.gguf"),
            Some(("model".to_string(), 2, 3))
        );
        assert_eq!(
            parse_shard_name("dolphin-2.9.2-mixtral-8x22b.Q4_K_M-00001-of-00002.gguf"),
            Some(("dolphin-2.9.2-mixtral-8x22b.Q4_K_M".to_string(), 1, 2))
        );
        assert!(parse_shard_name("stories15M-q4_0.gguf").is_none());
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn sample_file() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes()); // tensors
        v.extend_from_slice(&2u64.to_le_bytes()); // metadata
        put_str(&mut v, "general.architecture");
        v.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut v, "llama");
        put_str(&mut v, "test.value");
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&42u32.to_le_bytes());
        // tensor info
        put_str(&mut v, "t");
        v.extend_from_slice(&2u32.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes()); // F32
        v.extend_from_slice(&0u64.to_le_bytes());
        while v.len() % 32 != 0 {
            v.push(0);
        }
        for x in [1.0f32, 2.0, 3.0, 4.0] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    #[test]
    fn parses_header_metadata_tensor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.gguf");
        let data = sample_file();
        std::fs::File::create(&path).unwrap().write_all(&data).unwrap();
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.get_str("general.architecture"), Some("llama"));
        assert_eq!(g.get_u64("test.value"), Some(42));
        let t = g.tensor("t").unwrap();
        assert_eq!(t.dims, vec![2, 2]);
        let f = g.tensor_f32(t).unwrap();
        assert_eq!(f, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rejects_non_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.bin");
        std::fs::write(&path, b"not a model").unwrap();
        assert!(Gguf::open(&path).is_err());
    }

    /// Build a file with the given tensor table `(name, dims, dtype, offset)`
    /// and raw payload bytes; caller controls padding.
    fn build_file(specs: &[(&str, &[u64], u32, u64)], payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut v, "general.architecture");
        v.extend_from_slice(&8u32.to_le_bytes());
        put_str(&mut v, "llama");
        for (name, dims, dtype, off) in specs {
            put_str(&mut v, name);
            v.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims.iter() {
                v.extend_from_slice(&d.to_le_bytes());
            }
            v.extend_from_slice(&dtype.to_le_bytes());
            v.extend_from_slice(&off.to_le_bytes());
        }
        while v.len() % 32 != 0 {
            v.push(0);
        }
        v.extend_from_slice(payload);
        v
    }

    fn open_err(data: &[u8]) -> String {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.gguf");
        std::fs::write(&path, data).unwrap();
        match Gguf::open(&path) {
            Ok(_) => panic!("corrupt file opened successfully"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn truncated_tensor_data_fails_at_open() {
        // Table parses fine but the payload is short: must fail at open,
        // not halfway through inference (A08).
        let data = sample_file();
        let err = open_err(&data[..data.len() - 1]);
        assert!(err.contains("truncated"), "unexpected error: {err}");
    }

    #[test]
    fn every_truncation_prefix_errors_cleanly() {
        // Sweep every strict prefix: none may open, panic or abort.
        let data = sample_file();
        for n in 0..data.len() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("sweep.gguf");
            std::fs::write(&path, &data[..n]).unwrap();
            assert!(Gguf::open(&path).is_err(), "prefix of {n} bytes must not open");
        }
    }

    #[test]
    fn overlapping_tensors_fail() {
        // t0 covers [0,64) of the data section, t1 starts at 32.
        let f = build_file(
            &[("a", &[4, 4], 0, 0), ("b", &[4, 4], 0, 32)],
            &[0u8; 128],
        );
        let err = open_err(&f);
        assert!(err.contains("overlap"), "unexpected error: {err}");
    }

    #[test]
    fn misaligned_offset_fails() {
        let f = build_file(&[("a", &[4], 0, 4)], &[0u8; 64]);
        let err = open_err(&f);
        assert!(err.contains("aligned"), "unexpected error: {err}");
    }

    #[test]
    fn dims_product_overflow_fails() {
        let f = build_file(&[("a", &[u64::MAX, u64::MAX], 0, 0)], &[0u8; 64]);
        let err = open_err(&f);
        assert!(err.contains("overflow"), "unexpected error: {err}");
    }

    #[test]
    fn huge_offset_fails() {
        let f = build_file(&[("a", &[4], 0, 1 << 40)], &[0u8; 64]);
        let err = open_err(&f);
        assert!(err.contains("truncated"), "unexpected error: {err}");
    }

    #[test]
    fn unsupported_dtype_stays_lazy() {
        // dtype 99 has no computable size: the file still opens (it may be
        // partially inspectable) but accessing the payload errors.
        let f = build_file(&[("a", &[32], 99, 0)], &[0u8; 64]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("u.gguf");
        std::fs::write(&path, &f).unwrap();
        let g = Gguf::open(&path).unwrap();
        let t = g.tensor("a").unwrap();
        assert!(g.tensor_bytes(t).is_err());
    }

    #[test]
    fn huge_counts_do_not_abort() {
        // tensor_count / meta_count of u64::MAX must error, not abort on a
        // huge with_capacity allocation.
        let mut v = Vec::new();
        v.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&u64::MAX.to_le_bytes());
        v.extend_from_slice(&u64::MAX.to_le_bytes());
        v.extend_from_slice(&[0u8; 256]);
        assert!(open_err(&v).len() > 1);
    }

    #[test]
    fn huge_array_len_does_not_abort() {
        let mut v = Vec::new();
        v.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes()); // tensors
        v.extend_from_slice(&1u64.to_le_bytes()); // metadata
        put_str(&mut v, "x");
        v.extend_from_slice(&9u32.to_le_bytes()); // array
        v.extend_from_slice(&0u32.to_le_bytes()); // of u8
        v.extend_from_slice(&u64::MAX.to_le_bytes());
        v.extend_from_slice(&[0u8; 64]);
        assert!(open_err(&v).len() > 1);
    }

    #[test]
    fn nested_arrays_rejected() {
        let mut v = Vec::new();
        v.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut v, "x");
        v.extend_from_slice(&9u32.to_le_bytes()); // array
        v.extend_from_slice(&9u32.to_le_bytes()); // of array  invalid
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&[0u8; 64]);
        assert!(open_err(&v).len() > 1);
    }

    #[test]
    fn random_corruption_never_panics() {
        // Deterministic byte flips across the header/table region: any
        // outcome is acceptable except a panic or abort.
        let data = sample_file();
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for _ in 0..200 {
            let mut m = data.clone();
            let pos = next() % 96;
            m[pos] ^= (next() as u8) | 1;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("fuzz.gguf");
            std::fs::write(&path, &m).unwrap();
            let _ = Gguf::open(&path);
        }
    }
}