//! Safetensors container reading (W0/ST1): single-file and sharded kits.
//! The format is deliberately trivial — u64 header length, JSON header,
//! raw tensor data — so this module stays small and total: every malformed
//! input is an error, never a partial read. No weight bytes are decoded
//! here; the container hands out byte slices and the converter decides
//! what to do with them.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum StDtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl StDtype {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U64" => Self::U64,
            "U32" => Self::U32,
            "U16" => Self::U16,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            _ => return None,
        })
    }
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StTensor {
    pub dtype: StDtype,
    /// Logical shape in HF order (out_dim first for Linear weights) —
    /// the converter reverses it into ggml order when writing.
    pub shape: Vec<u64>,
    /// Byte range inside the shard's data section.
    pub begin: u64,
    pub end: u64,
}

impl StTensor {
    pub fn len_bytes(&self) -> u64 {
        self.end - self.begin
    }
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// One mmap'd shard. Offsets in the JSON header are relative to the data
/// section (immediately after the 8+N header), which is what `data_start`
/// encodes in absolute file terms.
pub struct StShard {
    pub path: PathBuf,
    map: Mmap,
    data_start: usize,
    pub tensors: BTreeMap<String, StTensor>,
}

impl StShard {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }.context("mmap safetensors")?;
        if map.len() < 8 {
            bail!("{}: too short for a safetensors file", path.display());
        }
        let hlen = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
        if hlen > 256 * 1024 * 1024 {
            bail!("{}: implausible header length {hlen}", path.display());
        }
        if 8 + hlen > map.len() {
            bail!("{}: header truncated ({}+{hlen} > {})", path.display(), 8, map.len());
        }
        let json: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen])
            .context("parsing safetensors header json")?;
        let obj = json.as_object().context("safetensors header not an object")?;
        let mut tensors = BTreeMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype_str = v["dtype"].as_str().with_context(|| format!("{name}: no dtype"))?;
            let dtype = StDtype::parse(dtype_str)
                .with_context(|| format!("{name}: unknown dtype {dtype_str}"))?;
            let shape: Vec<u64> = v["shape"]
                .as_array()
                .with_context(|| format!("{name}: no shape"))?
                .iter()
                .map(|d| d.as_u64().unwrap_or(0))
                .collect();
            let offs = v["data_offsets"]
                .as_array()
                .with_context(|| format!("{name}: no data_offsets"))?;
            if offs.len() != 2 {
                bail!("{name}: data_offsets must have 2 entries");
            }
            let begin = offs[0].as_u64().unwrap_or(0);
            let end = offs[1].as_u64().unwrap_or(0);
            if end < begin {
                bail!("{name}: data_offsets inverted ({end} < {begin})");
            }
            // Structural cross-check: byte length must equal shape*dtype —
            // a mismatch means a corrupt or adversarial header.
            let expect = shape.iter().product::<u64>() * dtype.size() as u64;
            if expect != end - begin {
                bail!(
                    "{name}: shape×dtype = {expect} bytes but data_offsets span {} — corrupt header",
                    end - begin
                );
            }
            tensors.insert(name.clone(), StTensor { dtype, shape, begin, end });
        }
        let data_start = 8 + hlen;
        // Validate every tensor range against the actual file length now —
        // not when inference touches it.
        let data_len = (map.len() - data_start) as u64;
        for (name, t) in &tensors {
            if t.end > data_len {
                bail!(
                    "{name}: data range [{}..{}) past end of shard data ({data_len}) in {}",
                    t.begin,
                    t.end,
                    path.display()
                );
            }
        }
        Ok(Self { path: path.to_path_buf(), map, data_start, tensors })
    }

    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        &self.map[self.data_start + t.begin as usize..self.data_start + t.end as usize]
    }
}

/// A whole kit: one or more shards with a unified tensor index.
pub struct StModel {
    pub shards: Vec<StShard>,
    /// tensor name -> shard index. In single-file kits everything is 0.
    pub owner: BTreeMap<String, usize>,
}

impl StModel {
    /// Open a directory: if `model.safetensors.index.json` exists the kit is
    /// sharded and only the shards referenced by the weight map are loaded;
    /// otherwise a lone `.safetensors` file in the directory is the kit.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)
                .context("parsing safetensors index")?;
            let wm = j["weight_map"]
                .as_object()
                .context("index has no weight_map")?;
            let mut shard_names: Vec<String> = wm
                .values()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            shard_names.sort();
            shard_names.dedup();
            let mut shards = Vec::new();
            let mut shard_idx: BTreeMap<String, usize> = BTreeMap::new();
            for name in &shard_names {
                let p = dir.join(name);
                shards.push(StShard::open(&p)?);
                shard_idx.insert(name.clone(), shards.len() - 1);
            }
            let mut owner = BTreeMap::new();
            for (tensor, shard) in wm {
                let s = shard.as_str().unwrap_or("");
                let Some(&idx) = shard_idx.get(s) else {
                    bail!("weight_map references unknown shard {s}");
                };
                owner.insert(tensor.clone(), idx);
            }
            // Cross-check the map against reality both ways.
            for (tensor, &idx) in &owner {
                if !shards[idx].tensors.contains_key(tensor) {
                    bail!("index assigns {tensor} to {shard_names:?} but the shard lacks it");
                }
            }
            let in_shards: usize = shards.iter().map(|s| s.tensors.len()).sum();
            if in_shards != owner.len() {
                bail!(
                    "index covers {} tensors but shards physically hold {in_shards} — incomplete or stale index",
                    owner.len()
                );
            }
            Ok(Self { shards, owner })
        } else {
            let mut single: Option<PathBuf> = None;
            for ent in std::fs::read_dir(dir)? {
                let p = ent?.path();
                let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                if name.ends_with(".safetensors") && !name.contains("consolidated") {
                    if single.is_some() {
                        bail!("multiple loose .safetensors in {} without an index", dir.display());
                    }
                    single = Some(p);
                }
            }
            let Some(p) = single else {
                bail!("no .safetensors in {}", dir.display());
            };
            let shard = StShard::open(&p)?;
            let owner = shard.tensors.keys().map(|k| (k.clone(), 0usize)).collect();
            Ok(Self { shards: vec![shard], owner })
        }
    }

    /// Every tensor name in sorted order.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.owner.keys().map(|s| s.as_str()).collect()
    }

    pub fn tensor(&self, name: &str) -> Option<(&StTensor, &[u8])> {
        let &idx = self.owner.get(name)?;
        let shard = &self.shards[idx];
        let t = shard.tensors.get(name)?;
        Some((t, shard.bytes(t)))
    }
}
