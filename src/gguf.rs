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
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("unexpected end of file at offset {}", self.pos);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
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
        let n = self.u64()? as usize;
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
                let n = self.u64()? as usize;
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
    pub data_start: usize,
    map: Mmap,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let map = unsafe { Mmap::map(&file)? };
        if map.len() < 24 {
            bail!("file too small for GGUF");
        }
        let mut r = Reader { data: &map, pos: 0 };
        let magic = r.u32()?;
        if magic != GGUF_MAGIC {
            bail!("not a GGUF file (magic 0x{magic:08x})");
        }
        let version = r.u32()?;
        if version < 2 || version > 3 {
            bail!("unsupported GGUF version {version}");
        }
        let tensor_count = r.u64()? as usize;
        let meta_count = r.u64()? as usize;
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
            tensors.push(TensorInfo { name, dims, dtype, offset });
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let data_start = align_up(r.pos, alignment);
        if data_start > map.len() {
            bail!("tensor data offset beyond end of file");
        }
        Ok(Self { version, metadata, tensors, data_start, map })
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

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Byte length of a tensor's payload.
    pub fn tensor_nbytes(&self, t: &TensorInfo) -> Result<usize> {
        let n: u64 = t.dims.iter().product();
        quant::nbytes(t.dtype, n as usize)
    }

    /// Raw tensor bytes (memory-mapped, no copy).
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let len = self.tensor_nbytes(t)?;
        let start = self.data_start + t.offset as usize;
        if start + len > self.map.len() {
            bail!("tensor {} extends past EOF", t.name);
        }
        Ok(&self.map[start..start + len])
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
        let start = self.data_start as u64 + t.offset + byte_off;
        let end = (start + byte_len).min(self.map.len() as u64);
        if start >= end {
            return;
        }
        let ptr = unsafe { self.map.as_ptr().add(start as usize) };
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

    pub fn file_size(&self) -> usize {
        self.map.len()
    }
}

fn align_up(v: usize, a: usize) -> usize {
    if a == 0 {
        v
    } else {
        (v + a - 1) / a * a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
}
