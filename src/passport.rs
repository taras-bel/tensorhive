// passport.rs — artifact passport (C09): metadata-only inspection of model kits.
//
// A kit is a directory of local files or a Hub repo listing. The passport
// answers, WITHOUT loading any weights:
//   - which runnable weight variants exist (grouped split sets),
//   - which are incomplete or contradictory, and exactly why,
//   - which files are aux roles (mmproj / draft / adapter / tokenizer),
//   - for local GGUF: cross-validated split metadata from streamed headers.
//
// Design contract (docs/MODEL-COVERAGE-RU.md C09):
//   - a missing last part, a duplicate part number or a draft-only repo must
//     never surface as a runnable model;
//   - mmproj/projector files are never counted as base weights;
//   - header inspection streams bytes — no mmap of tensor data, no demand
//     paging of weights.

use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::gguf::{MetaValue, GGUF_MAGIC};

// ---------------------------------------------------------------------------
// File entries and roles
// ---------------------------------------------------------------------------

/// Uniform input record: one file of a kit, local or remote.
/// `name` is the kit-relative path with `/` separators (Hub rfilename form).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

impl FileEntry {
    pub fn new(name: &str, size: u64) -> Self {
        Self { name: name.replace('\\', "/"), size, sha256: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FileRole {
    /// Model weight file (.gguf/.safetensors/.bin) usable as a base variant.
    Weight,
    /// Same but with a deliberately renamed extension (unsloth `.gguf_file`
    /// layout variants) — weight content, needs rename before most tools.
    WeightRenamed,
    /// Multimodal projector / vision encoder — never a base weight.
    Mmproj,
    /// Speculative-draft/MTP weights — never offered as the main model.
    Draft,
    /// LoRA/adapter weights — require a base, never standalone.
    Adapter,
    Tokenizer,
    Config,
    /// Safetensors weight-map index.
    Index,
    Other,
}

fn base_name(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// Classify a kit-relative filename into a role. Rules are deliberately
/// conservative and auditable: the role of every file is reported back.
pub fn classify_role(name: &str) -> FileRole {
    let lower = name.to_ascii_lowercase();
    let base = base_name(&lower);
    // mmproj before generic weight extension checks — it is a .gguf too.
    if base.contains("mmproj") || base.contains("mm-proj") || base.contains("mm_proj") {
        return FileRole::Mmproj;
    }
    // Draft/MTP: unsloth uses `MTP/dflash-*`; community uses draft/eagle.
    let dir = lower.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    if dir.split('/').last() == Some("mtp")
        || base.starts_with("dflash")
        || base.starts_with("mtp-")
        || base.contains("-mtp-")
        || base.contains("draft")
        || base.contains("eagle")
    {
        return FileRole::Draft;
    }
    if base.contains("adapter") || base.contains("lora") {
        return FileRole::Adapter;
    }
    if matches!(
        base,
        "tokenizer.json"
            | "tokenizer.model"
            | "tokenizer_config.json"
            | "vocab.json"
            | "merges.txt"
            | "special_tokens_map.json"
            | "spiece.model"
    ) || base.starts_with("vocab.")
    {
        return FileRole::Tokenizer;
    }
    if matches!(
        base,
        "config.json"
            | "generation_config.json"
            | "processor_config.json"
            | "preprocessor_config.json"
            | "chat_template.json"
            | "chat_template.jinja"
            | "added_tokens.json"
    ) {
        return FileRole::Config;
    }
    if base.ends_with(".index.json") {
        return FileRole::Index;
    }
    if base.ends_with(".gguf_file") {
        return FileRole::WeightRenamed;
    }
    if base.ends_with(".gguf") || base.ends_with(".safetensors") || base.ends_with(".bin") {
        return FileRole::Weight;
    }
    FileRole::Other
}

// ---------------------------------------------------------------------------
// Split naming: `prefix-00002-of-00013.<ext>` — shared by gguf and safetensors
// ---------------------------------------------------------------------------

const WEIGHT_EXTS: [&str; 4] = [".gguf_file", ".gguf", ".safetensors", ".bin"];

/// Split a weight filename into (prefix, 1-based index, total), or None when
/// the name is not a numbered part. Extension-agnostic over weight formats.
pub fn parse_split_name(name: &str) -> Option<(String, u32, u32)> {
    let base = base_name(name);
    let lower = base.to_ascii_lowercase();
    // to_ascii_lowercase preserves byte length, so positions are transferable.
    let ext_len = WEIGHT_EXTS.iter().find(|e| lower.ends_with(*e))?.len();
    let stem = &base[..base.len() - ext_len];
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

// ---------------------------------------------------------------------------
// Variant grouping and validation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum VariantStatus {
    /// All numbered parts present exactly once, sizes known, totals consistent.
    Complete,
    /// Numbered parts missing — list in `missing`.
    Incomplete,
    /// Contradictory numbering (duplicates, inconsistent totals).
    Rejected,
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightVariant {
    /// Group identity: kit-relative directory + common stem (e.g. `UD-Q4_K_M/`).
    pub key: String,
    /// Ordered shard files (by split index; single file for unsplit weights).
    pub files: Vec<FileEntry>,
    pub total_bytes: u64,
    pub split_total: Option<u32>,
    pub missing: Vec<u32>,
    pub duplicates: Vec<u32>,
    pub renamed_layout: bool,
    pub status: VariantStatus,
    pub reasons: Vec<String>,
    /// Filled by local GGUF header cross-validation: architecture of the
    /// first part and sorted unique dtype names across inspected tensors.
    #[serde(default)]
    pub gguf_arch: Option<String>,
    #[serde(default)]
    pub dtypes: Vec<String>,
    /// C10 compat verdict compiled from the merged tensor inventory of all
    /// parts — same rule set the engine applies at load time.
    #[serde(default)]
    pub compat: Option<crate::recipe::CompatReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Passport {
    /// Directory path or Hub repo id.
    pub source: String,
    pub revision: Option<String>,
    /// HF config model_type / architectures when known.
    pub config_model_type: Option<String>,
    pub config_architectures: Vec<String>,
    /// GGUF architecture of locally inspected headers (first weight file).
    pub gguf_arch: Option<String>,
    pub variants: Vec<WeightVariant>,
    /// Aux files by role (never part of weight variants).
    pub mmproj: Vec<FileEntry>,
    pub drafts: Vec<FileEntry>,
    pub adapters: Vec<FileEntry>,
    pub tokenizer_files: Vec<FileEntry>,
    pub config_files: Vec<FileEntry>,
    pub indexes: Vec<FileEntry>,
    /// Kit-level blockers: why nothing here can be offered as a model.
    pub blockers: Vec<String>,
    /// Cross-validation notes from local header inspection.
    pub header_checks: Vec<String>,
}

impl Passport {
    /// True when at least one complete base-weight variant exists.
    pub fn has_runnable_candidate(&self) -> bool {
        self.variants.iter().any(|v| v.status == VariantStatus::Complete)
    }
}

fn dir_of(name: &str) -> &str {
    match name.rfind('/') {
        Some(i) => &name[..i],
        None => "",
    }
}

/// Group weight files into split-set variants and validate numbering.
/// Pure function over the file list — no disk, no network.
pub fn group_variants(weights: &[FileEntry]) -> Vec<WeightVariant> {
    // (dir, prefix, total) -> collected parts; single files keyed by full name.
    let mut split_groups: BTreeMap<(String, String, u32), Vec<(u32, FileEntry)>> = BTreeMap::new();
    let mut singles: Vec<FileEntry> = Vec::new();
    for f in weights {
        if let Some((prefix, idx, total)) = parse_split_name(&f.name) {
            split_groups
                .entry((dir_of(&f.name).to_string(), prefix, total))
                .or_default()
                .push((idx, f.clone()));
        } else {
            singles.push(f.clone());
        }
    }

    let mut out: Vec<WeightVariant> = Vec::new();
    // Inconsistent totals: same (dir, prefix) appearing with different totals.
    let mut totals_by_stem: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
    for ((dir, prefix, total), _) in &split_groups {
        totals_by_stem
            .entry((dir.clone(), prefix.clone()))
            .or_default()
            .push(*total);
    }

    for ((dir, prefix, total), mut parts) in split_groups {
        parts.sort_by_key(|(idx, _)| *idx);
        let mut seen = vec![false; total as usize + 1];
        let mut duplicates = Vec::new();
        let mut files = Vec::new();
        for (idx, f) in parts {
            if seen[idx as usize] {
                duplicates.push(idx);
            }
            seen[idx as usize] = true;
            files.push(f);
        }
        let missing: Vec<u32> = (1..=total).filter(|i| !seen[*i as usize]).collect();
        let mut reasons = Vec::new();
        let totals = totals_by_stem.get(&(dir.clone(), prefix.clone())).cloned().unwrap_or_default();
        let inconsistent = totals.len() > 1;
        if inconsistent {
            reasons.push(format!(
                "inconsistent split totals for {prefix}: {totals:?} — mixed-generation parts"
            ));
        }
        for d in &duplicates {
            reasons.push(format!("duplicate part {d:05}"));
        }
        for m in &missing {
            reasons.push(format!("missing part {m:05}-of-{total:05}"));
        }
        let status = if inconsistent || !duplicates.is_empty() {
            VariantStatus::Rejected
        } else if missing.is_empty() {
            VariantStatus::Complete
        } else {
            VariantStatus::Incomplete
        };
        let total_bytes = files.iter().map(|f| f.size).sum();
        let renamed_layout = files.iter().any(|f| f.name.to_ascii_lowercase().ends_with(".gguf_file"));
        let key = if dir.is_empty() {
            format!("{prefix}-{total:05}parts")
        } else {
            format!("{dir}/{prefix}-{total:05}parts")
        };
        out.push(WeightVariant {
            key,
            files,
            total_bytes,
            split_total: Some(total),
            missing,
            duplicates,
            renamed_layout,
            status,
            reasons,
            gguf_arch: None,
            dtypes: vec![],
            compat: None,
        });
    }

    for f in singles {
        let renamed_layout = f.name.to_ascii_lowercase().ends_with(".gguf_file");
        out.push(WeightVariant {
            key: f.name.clone(),
            total_bytes: f.size,
            files: vec![f],
            split_total: None,
            missing: vec![],
            duplicates: vec![],
            renamed_layout,
            status: VariantStatus::Complete,
            reasons: vec![],
            gguf_arch: None,
            dtypes: vec![],
            compat: None,
        });
    }
    out.sort_by(|a, b| a.key.cmp(&b.key));
    out
}

/// Build a passport from a uniform file listing. Pure — network/disk inputs
/// are gathered by callers. `revision`/`config_*` are Hub-side extras.
pub fn resolve_kit(
    source: &str,
    files: &[FileEntry],
    revision: Option<String>,
    config_model_type: Option<String>,
    config_architectures: Vec<String>,
) -> Passport {
    let mut weights = Vec::new();
    let mut mmproj = Vec::new();
    let mut drafts = Vec::new();
    let mut adapters = Vec::new();
    let mut tokenizer_files = Vec::new();
    let mut config_files = Vec::new();
    let mut indexes = Vec::new();
    for f in files {
        match classify_role(&f.name) {
            FileRole::Weight | FileRole::WeightRenamed => weights.push(f.clone()),
            FileRole::Mmproj => mmproj.push(f.clone()),
            FileRole::Draft => drafts.push(f.clone()),
            FileRole::Adapter => adapters.push(f.clone()),
            FileRole::Tokenizer => tokenizer_files.push(f.clone()),
            FileRole::Config => config_files.push(f.clone()),
            FileRole::Index => indexes.push(f.clone()),
            FileRole::Other => {}
        }
    }
    let variants = group_variants(&weights);
    let mut blockers = Vec::new();
    if variants.is_empty() {
        if !drafts.is_empty() && mmproj.is_empty() && adapters.is_empty() {
            blockers.push("repo contains only draft/speculative weights — no base model".to_string());
        } else if !mmproj.is_empty() {
            blockers.push("no base weights — only projector/aux files".to_string());
        } else {
            blockers.push("no weight files (.gguf/.safetensors/.bin) in kit".to_string());
        }
    } else if !variants.iter().any(|v| v.status == VariantStatus::Complete) {
        blockers.push("no complete weight variant — every split set has gaps or conflicts".to_string());
    }
    Passport {
        source: source.to_string(),
        revision,
        config_model_type,
        config_architectures,
        gguf_arch: None,
        variants,
        mmproj,
        drafts,
        adapters,
        tokenizer_files,
        config_files,
        indexes,
        blockers,
        header_checks: vec![],
    }
}

// ---------------------------------------------------------------------------
// Streaming GGUF header inspection — no mmap, no weight bytes read
// ---------------------------------------------------------------------------

/// Header-only view of one GGUF file.
#[derive(Debug, Clone)]
pub struct GgufHead {
    pub version: u32,
    /// Scalar and string metadata (arrays are skipped, counted in `arrays`).
    pub metadata: BTreeMap<String, MetaValue>,
    /// Array-valued metadata: key -> (element type, element count).
    pub arrays: BTreeMap<String, (u32, u64)>,
    /// (name, dims, dtype, offset) per tensor entry. Dims are kept because
    /// shape validation (C10) needs them; they cost a few bytes per tensor.
    pub tensors: Vec<(String, Vec<u64>, u32, u64)>,
    /// Bytes consumed by the header — everything after this is tensor data,
    /// which the inspector never reads.
    pub header_bytes: u64,
    pub file_len: u64,
}

impl GgufHead {
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }
    pub fn split_no(&self) -> Option<u64> {
        self.get_u64("split.no")
    }
    pub fn split_count(&self) -> Option<u64> {
        self.get_u64("split.count")
    }
    pub fn split_tensors(&self) -> Option<u64> {
        self.get_u64("split.tensors.count")
    }
}

/// Position-tracking streaming reader: tiny reads for scalars, seek-forward
/// skips for array payloads. Logical position is validated against file
/// length because seeking beyond EOF is not an error on its own.
struct HeadReader {
    f: File,
    pos: u64,
    len: u64,
}

impl HeadReader {
    fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = f.metadata()?.len();
        Ok(Self { f, pos: 0, len })
    }
    fn read_exact(&mut self, n: u64) -> Result<Vec<u8>> {
        if self.pos + n > self.len {
            bail!("unexpected end of file at offset {}", self.pos);
        }
        let mut buf = vec![0u8; n as usize];
        self.f.read_exact(&mut buf)?;
        self.pos += n;
        Ok(buf)
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        if self.pos + n > self.len {
            bail!("skip past end of file at offset {}", self.pos);
        }
        self.f.seek(SeekFrom::Current(n as i64))?;
        self.pos += n;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 16 * 1024 * 1024 {
            bail!("metadata string of {n} bytes implausible");
        }
        let b = self.read_exact(n)?;
        Ok(String::from_utf8_lossy(&b).to_string())
    }
    fn scalar(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.u32()? as i32),
            6 => MetaValue::F32(f32::from_bits(self.u32()?)),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::String(self.string()?),
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(f64::from_bits(self.u64()?)),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
    /// Skip one array payload without materializing it; returns element count.
    fn skip_array(&mut self, elem_ty: u32, count: u64) -> Result<()> {
        let fixed: Option<u64> = match elem_ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4 | 5 | 6 => Some(4),
            10 | 11 | 12 => Some(8),
            _ => None,
        };
        if let Some(sz) = fixed {
            let bytes = sz.checked_mul(count).context("array size overflow")?;
            return self.skip(bytes);
        }
        if elem_ty == 8 {
            // String array: iterate lengths, skip payloads — still no allocation
            // of the payload itself.
            for _ in 0..count {
                let n = self.u64()?;
                if n > 16 * 1024 * 1024 {
                    bail!("array string of {n} bytes implausible");
                }
                self.skip(n)?;
            }
            return Ok(());
        }
        bail!("unsupported GGUF array element type {elem_ty}");
    }
}

/// Stream-parse the header of one GGUF file. Tensor data bytes are never
/// touched: the reader stops at the end of the tensor table.
pub fn inspect_gguf_head(path: &Path) -> Result<GgufHead> {
    let mut r = HeadReader::open(path)?;
    let magic = r.u32()?;
    if magic != GGUF_MAGIC {
        bail!("not a GGUF file (magic 0x{magic:08x})");
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = r.u64()?;
    let meta_count = r.u64()?;
    if tensor_count > 1_000_000 || meta_count > 1_000_000 {
        bail!("implausible GGUF counts tensors={tensor_count} meta={meta_count}");
    }
    let mut metadata = BTreeMap::new();
    let mut arrays = BTreeMap::new();
    for _ in 0..meta_count {
        let key = r.string()?;
        let ty = r.u32()?;
        if ty == 9 {
            let elem = r.u32()?;
            let count = r.u64()?;
            if count > 100_000_000 {
                bail!("array of {count} elements implausible");
            }
            r.skip_array(elem, count)?;
            arrays.insert(key, (elem, count));
        } else {
            let v = r.scalar(ty)?;
            metadata.insert(key, v);
        }
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(65536) as usize);
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > 8 {
            bail!("tensor {name} has {n_dims} dimensions");
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let dtype = r.u32()?;
        let offset = r.u64()?;
        tensors.push((name, dims, dtype, offset));
    }
    Ok(GgufHead {
        version,
        metadata,
        arrays,
        tensors,
        header_bytes: r.pos,
        file_len: r.len,
    })
}

// ---------------------------------------------------------------------------
// Safetensors metadata validation (pure — network inputs gathered by callers)
// ---------------------------------------------------------------------------

/// Summary of a parsed safetensors header.
#[derive(Debug, Clone, Serialize)]
pub struct StHead {
    pub tensor_count: usize,
    pub dtypes: Vec<String>,
    pub total_bytes: u64,
    /// True when the tensor names look like a sharded weight map fragment.
    pub tensor_names_sample: Vec<String>,
}

/// Parse a safetensors header JSON document (the bytes after the u64 length
/// prefix). Pure — usable on range-probed bytes without the weight data.
pub fn parse_safetensors_header(json_bytes: &[u8]) -> Result<StHead> {
    let j: serde_json::Value = serde_json::from_slice(json_bytes).context("parsing safetensors header json")?;
    let obj = j.as_object().context("safetensors header is not an object")?;
    let mut count = 0;
    let mut dtypes = std::collections::BTreeSet::new();
    let mut total = 0u64;
    let mut sample = Vec::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        count += 1;
        if let Some(dt) = v["dtype"].as_str() {
            dtypes.insert(dt.to_string());
        }
        if let Some(offs) = v["data_offsets"].as_array() {
            if offs.len() == 2 {
                total = total.max(offs[1].as_u64().unwrap_or(0));
            }
        }
        if sample.len() < 4 {
            sample.push(name.clone());
        }
    }
    Ok(StHead {
        tensor_count: count,
        dtypes: dtypes.into_iter().collect(),
        total_bytes: total,
        tensor_names_sample: sample,
    })
}

/// Validate a parsed `*.index.json` weight map against the kit file listing.
/// Returns human-readable check lines; empty means fully consistent.
/// Pure function — testable without network.
pub fn validate_weight_map(
    weight_map: &std::collections::BTreeMap<String, String>,
    listing: &[FileEntry],
) -> Vec<String> {
    let mut checks = Vec::new();
    let mut referenced: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for (tensor, shard) in weight_map {
        *referenced.entry(shard.clone()).or_default() += 1;
        let _ = tensor;
    }
    let listed: std::collections::BTreeMap<&str, u64> = listing
        .iter()
        .filter(|f| f.name.ends_with(".safetensors"))
        .map(|f| (f.name.as_str(), f.size))
        .collect();
    // Every shard referenced by the index must exist in the listing.
    for (shard, n_tensors) in &referenced {
        if !listed.contains_key(shard.as_str()) {
            checks.push(format!(
                "index references {shard} ({n_tensors} tensors) but the file is absent from the kit"
            ));
        }
    }
    // Shards present but unreferenced: orphaned weight files (wasted download
    // or stale conversion artifact).
    for (name, size) in &listed {
        if !referenced.contains_key(*name) {
            checks.push(format!(
                "{name} ({:.2} GB) is not referenced by the index — orphan weight file",
                *size as f64 / 1e9
            ));
        }
    }
    if weight_map.is_empty() {
        checks.push("index weight_map is empty — corrupt or stale index".to_string());
    }
    checks
}

// ---------------------------------------------------------------------------
// Local kit scanning
// ---------------------------------------------------------------------------

/// Recursively collect weight/aux candidates under a directory (depth-limited),
/// as kit-relative slash paths.
pub fn scan_dir_files(root: &Path, depth: usize) -> Result<Vec<FileEntry>> {
    let mut out = Vec::new();
    scan_dir_into(root, root, depth, &mut out)?;
    Ok(out)
}

fn scan_dir_into(root: &Path, dir: &Path, depth: usize, out: &mut Vec<FileEntry>) -> Result<()> {
    if depth == 0 {
        return Ok(());
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return Ok(()),
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            scan_dir_into(root, &p, depth - 1, out)?;
        } else if p.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
            // Only files that could matter for a kit; skips caches and traces.
            if classify_role(&rel) != FileRole::Other {
                out.push(FileEntry::new(&rel, size));
            }
        }
    }
    Ok(())
}

/// Display label for a ggml dtype id. The engine's execution table names
/// only the types it implements; for everything else the passport reports
/// the exact numeric id instead of masking it as "unsupported" — a model
/// full of type#39 is the difference between "needs MXFP4 kernels" and
/// a mystery. Well-established llama.cpp enum ids outside our execution
/// set are shown by name; anything unverified stays numeric.
pub fn dtype_label(t: u32) -> String {
    match crate::quant::type_name(t) {
        "unsupported" => match t {
            // Stable llama.cpp ggml type enum values (additive since 2023).
            16 => "IQ2_XXS".to_string(),
            17 => "IQ2_XS".to_string(),
            18 => "IQ3_XXS".to_string(),
            19 => "IQ1_S".to_string(),
            21 => "IQ3_S".to_string(),
            22 => "IQ2_S".to_string(),
            23 => "IQ4_XS".to_string(),
            29 => "IQ1_M".to_string(),
            other => format!("type#{other}"),
        },
        known => known.to_string(),
    }
}

/// Cross-validate a complete-or-incomplete GGUF split set using streamed
/// headers of the parts that exist. Fills the variant's `gguf_arch`/`dtypes`
/// from what the headers actually declare and appends human-readable check
/// results to `checks`.
pub fn cross_validate_gguf(
    root: &Path,
    variant: &mut WeightVariant,
    checks: &mut Vec<String>,
) {
    let mut tensor_sum: u64 = 0;
    let mut expect_total: Option<u64> = None;
    let mut dtypes = std::collections::BTreeSet::new();
    // Merged tensor inventory across all parts — a split kit's graph is
    // only visible whole when the per-shard tables are unioned (C10).
    let mut union_tensors: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    let mut first_metadata: Option<BTreeMap<String, MetaValue>> = None;
    let mut first_arrays: Option<BTreeMap<String, (u32, u64)>> = None;
    for f in &variant.files {
        let path: PathBuf = root.join(f.name.replace('/', std::path::MAIN_SEPARATOR_STR));
        let head = match inspect_gguf_head(&path) {
            Ok(h) => h,
            Err(e) => {
                checks.push(format!("{}: header unreadable — {e}", f.name));
                continue;
            }
        };
        if first_metadata.is_none() {
            first_metadata = Some(head.metadata.clone());
            first_arrays = Some(head.arrays.clone());
        }
        union_tensors.extend(head.tensors.iter().cloned());
        if variant.gguf_arch.is_none() {
            variant.gguf_arch = head.get_str("general.architecture").map(|s| s.to_string());
        }
        for (_, _, dt, _) in &head.tensors {
            dtypes.insert(dtype_label(*dt));
        }
        tensor_sum += head.tensors.len() as u64;
        if let Some(total) = head.split_tensors() {
            match expect_total {
                None => expect_total = Some(total),
                Some(t) if t != total => checks.push(format!(
                    "{}: split.tensors.count {total} disagrees with earlier {t}",
                    f.name
                )),
                _ => {}
            }
        }
        // Filename numbering is 1-based, split.no is 0-based.
        if let Some((_, idx, total)) = parse_split_name(&f.name) {
            match head.split_no() {
                Some(no) if no + 1 != idx as u64 => checks.push(format!(
                    "{}: filename part {idx} but split.no {no}",
                    f.name
                )),
                None => checks.push(format!("{}: split.no missing in split-named file", f.name)),
                _ => {}
            }
            match head.split_count() {
                Some(c) if c != total as u64 => checks.push(format!(
                    "{}: filename total {total} but split.count {c}",
                    f.name
                )),
                None => checks.push(format!("{}: split.count missing in split-named file", f.name)),
                _ => {}
            }
        }
    }
    if let (Some(total), true) = (expect_total, tensor_sum > 0) {
        let inspected_parts = variant.files.len() as u64;
        if variant.missing.is_empty() && tensor_sum != total {
            checks.push(format!(
                "tensor table sum {tensor_sum} != split.tensors.count {total} — parts do not form the declared model"
            ));
        } else if !variant.missing.is_empty() {
            checks.push(format!(
                "{tensor_sum} tensors across {inspected_parts} inspected parts; declared total {total} — incomplete"
            ));
        }
    }
    variant.dtypes = dtypes.into_iter().collect();

    // C10: compile the graph recipe from the merged inventory and validate
    // it against the engine rule set. GGUF continuation shards carry only
    // the split keys — full metadata lives in part 1 — so a kit missing its
    // first part has no compilable recipe at all, and an incomplete kit's
    // first blocker must be the missing parts themselves, not a downstream
    // finding that assumes a whole graph.
    if let (Some(metadata), Some(arrays)) = (first_metadata, first_arrays) {
        let has_recipe_keys = metadata.contains_key("general.architecture")
            && metadata.keys().any(|k| k.ends_with(".block_count"));
        let merged = GgufHead {
            version: 3,
            metadata,
            arrays,
            tensors: union_tensors,
            header_bytes: 0,
            file_len: 0,
        };
        let recipe = crate::recipe::compile(&merged);
        let mut report = crate::recipe::validate(&recipe);
        if !variant.missing.is_empty() {
            report.structural.insert(
                0,
                format!(
                    "split kit incomplete: {} of {} parts present — merged tensor inventory is partial",
                    variant.files.len(),
                    variant.split_total.map(|t| t.to_string()).unwrap_or_else(|| "?".into())
                ),
            );
        }
        if !has_recipe_keys {
            report.structural.insert(
                0,
                "full GGUF metadata unavailable (lives in split part 1) — recipe not compilable"
                    .to_string(),
            );
        }
        variant.compat = Some(report);
    }
}
