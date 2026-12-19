// tests/passport.rs — C09 artifact passport acceptance tests.
//
// Every test works from metadata only: synthetic Hub-style file listings or
// tiny hand-written GGUF headers. No weights are downloaded or loaded; the
// biggest byte object any test creates is a few hundred bytes of header.

use tensorhive::passport as tp;
use tp::{classify_role, parse_split_name, FileEntry, FileRole, VariantStatus};

// ---------------------------------------------------------------------------
// Listing-driven fixtures (no disk)
// ---------------------------------------------------------------------------

fn split_files(prefix: &str, total: u32, part_size: u64, skip: &[u32]) -> Vec<FileEntry> {
    (1..=total)
        .filter(|i| !skip.contains(i))
        .map(|i| FileEntry::new(&format!("{prefix}-{i:05}-of-{total:05}.gguf"), part_size))
        .collect()
}

#[test]
fn kimi_13part_complete() {
    // Shape of unsloth/Kimi-K2.5-GGUF Q4_K_M: 13 parts. Sizes are invented,
    // structure is what matters.
    let files = split_files("Q4_K_M/Kimi-K2.5-Q4_K_M", 13, 47_000_000_000, &[]);
    let p = tp::resolve_kit("unsloth/Kimi-K2.5-GGUF", &files, Some("abc".into()), None, vec![]);
    assert_eq!(p.variants.len(), 1);
    let v = &p.variants[0];
    assert_eq!(v.status, VariantStatus::Complete);
    assert_eq!(v.files.len(), 13);
    assert!(v.missing.is_empty());
    assert_eq!(v.total_bytes, 13 * 47_000_000_000);
    assert!(p.blockers.is_empty());
    assert!(p.has_runnable_candidate());
}

#[test]
fn k3_19part_missing_last_is_not_runnable() {
    // Shape of unsloth/Kimi-K3-GGUF UD-Q2_K_XL: 19 parts, last one absent.
    let files = split_files("UD-Q2_K_XL/Kimi-K3-UD-Q2_K_XL", 19, 45_000_000_000, &[19]);
    let p = tp::resolve_kit("unsloth/Kimi-K3-GGUF", &files, None, None, vec![]);
    assert_eq!(p.variants.len(), 1);
    let v = &p.variants[0];
    assert_eq!(v.status, VariantStatus::Incomplete);
    assert_eq!(v.missing, vec![19]);
    assert!(
        v.reasons.iter().any(|r| r.contains("00019")),
        "reason must name the missing part, got {:?}",
        v.reasons
    );
    assert!(!p.has_runnable_candidate());
    assert!(!p.blockers.is_empty());
}

#[test]
fn duplicate_part_rejected() {
    let mut files = split_files("m/x-Q4_K_M", 2, 1000, &[]);
    // A stray copy of part 1 under a backup-looking name that still parses
    // as the same split index cannot exist with the canonical name — build
    // the duplicate by hand.
    files.push(FileEntry::new("m/x-Q4_K_M-00001-of-00002.gguf", 1000));
    let p = tp::resolve_kit("local", &files, None, None, vec![]);
    let v = &p.variants[0];
    assert_eq!(v.status, VariantStatus::Rejected);
    assert_eq!(v.duplicates, vec![1]);
}

#[test]
fn inconsistent_totals_rejected() {
    // Mixing parts from different conversion generations must never merge
    // into one variant.
    let files = vec![
        FileEntry::new("x-00001-of-00002.gguf", 1000),
        FileEntry::new("x-00002-of-00003.gguf", 1000),
    ];
    let p = tp::resolve_kit("local", &files, None, None, vec![]);
    assert!(
        p.variants.iter().all(|v| v.status != VariantStatus::Complete),
        "inconsistent totals must not yield a complete variant: {:?}",
        p.variants
    );
    assert!(!p.has_runnable_candidate());
}

#[test]
fn mmproj_never_completes_a_weight_set() {
    let mut files = split_files("UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M", 2, 8_000_000_000, &[2]);
    files.push(FileEntry::new("mmproj-F16.gguf", 900_000_000));
    let p = tp::resolve_kit("unsloth/Inkling-2-Mini-GGUF", &files, None, None, vec![]);
    assert_eq!(p.mmproj.len(), 1, "mmproj must be aux");
    let v = &p.variants[0];
    assert_eq!(v.status, VariantStatus::Incomplete, "mmproj must not fill the hole");
    assert_eq!(v.files.len(), 1, "only weight files count");
}

#[test]
fn draft_only_repo_blocked() {
    let files = vec![
        FileEntry::new("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 240_357_440),
        FileEntry::new("config.json", 4000),
    ];
    let p = tp::resolve_kit("unsloth/Qwen4-35B-A3B-GGUF", &files, None, None, vec![]);
    assert!(p.variants.is_empty(), "draft weights must not become a variant");
    assert_eq!(p.drafts.len(), 1);
    assert!(
        p.blockers.iter().any(|b| b.contains("draft")),
        "blocker must explain the draft-only situation: {:?}",
        p.blockers
    );
    assert!(!p.has_runnable_candidate());
}

#[test]
fn renamed_gguf_file_layout_detected() {
    // unsloth Inkling Mainline_Support uses intentional .gguf_file names.
    let files = vec![
        FileEntry::new("Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file", 16_610_544_608),
        FileEntry::new("Inkling-2-Mini-UD-Q4_K_M.gguf", 16_610_544_608),
    ];
    let p = tp::resolve_kit("unsloth/Inkling-2-Mini-GGUF", &files, None, None, vec![]);
    assert_eq!(p.variants.len(), 2, "root and Mainline_Support are separate layouts");
    let renamed: Vec<_> = p.variants.iter().filter(|v| v.renamed_layout).collect();
    assert_eq!(renamed.len(), 1);
    assert!(renamed[0].key.contains("Mainline_Support"));
}

#[test]
fn mixed_quant_dirs_are_separate_variants() {
    let mut files = split_files("Q2_K/Kimi-K2.5-Q2_K", 8, 46_000_000_000, &[]);
    files.extend(split_files("Q4_K_M/Kimi-K2.5-Q4_K_M", 13, 47_000_000_000, &[]));
    let p = tp::resolve_kit("unsloth/Kimi-K2.5-GGUF", &files, None, None, vec![]);
    assert_eq!(p.variants.len(), 2);
    assert!(p.variants.iter().all(|v| v.status == VariantStatus::Complete));
    // Byte totals must never merge across quant variants.
    let q2 = p.variants.iter().find(|v| v.key.contains("Q2_K/")).unwrap();
    assert_eq!(q2.total_bytes, 8 * 46_000_000_000);
}

#[test]
fn role_classification() {
    assert_eq!(classify_role("mmproj-F16.gguf"), FileRole::Mmproj);
    assert_eq!(classify_role("MTP/dflash-x.gguf"), FileRole::Draft);
    assert_eq!(classify_role("model.safetensors"), FileRole::Weight);
    assert_eq!(classify_role("model.safetensors.index.json"), FileRole::Index);
    assert_eq!(classify_role("tokenizer.json"), FileRole::Tokenizer);
    assert_eq!(classify_role("config.json"), FileRole::Config);
    assert_eq!(classify_role("x-00001-of-00002.gguf"), FileRole::Weight);
    assert_eq!(classify_role("adapters/lora-q4.gguf"), FileRole::Adapter);
    assert_eq!(classify_role("README.md"), FileRole::Other);
}

#[test]
fn split_name_edge_cases() {
    assert_eq!(
        parse_split_name("a/b/x-00002-of-00013.gguf"),
        Some(("x".to_string(), 2, 13))
    );
    assert_eq!(
        parse_split_name("model-00003-of-00007.safetensors"),
        Some(("model".to_string(), 3, 7))
    );
    assert!(parse_split_name("model.gguf").is_none());
    assert!(parse_split_name("x-00000-of-00002.gguf").is_none(), "part numbering is 1-based");
    assert!(parse_split_name("x-00003-of-00002.gguf").is_none(), "index beyond total invalid");
    assert!(parse_split_name("notes.txt").is_none());
}

// ---------------------------------------------------------------------------
// Synthetic GGUF headers on disk (bytes of header only — no weights)
// ---------------------------------------------------------------------------

fn wstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Write a minimal valid GGUF v3 header: arch metadata + optional split keys
/// + `n_tensors` one-dimensional tensor entries. Tensor data is ABSENT unless
/// `with_data` is set — headers must parse regardless.
fn write_gguf(
    path: &std::path::Path,
    arch: &str,
    split: Option<(u16, u16, i32)>,
    n_tensors: u64,
    with_data: bool,
) {
    let mut out = Vec::new();
    out.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF magic
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&n_tensors.to_le_bytes());
    let n_meta = if split.is_some() { 5u64 } else { 2u64 };
    out.extend_from_slice(&n_meta.to_le_bytes());
    // general.architecture (string, type 8)
    wstr(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    wstr(&mut out, arch);
    // general.name (string)
    wstr(&mut out, "general.name");
    out.extend_from_slice(&8u32.to_le_bytes());
    wstr(&mut out, "synthetic-test");
    if let Some((no, count, tensors_total)) = split {
        for (k, v) in [("split.no", no), ("split.count", count)] {
            wstr(&mut out, k);
            out.extend_from_slice(&2u32.to_le_bytes()); // u16
            out.extend_from_slice(&v.to_le_bytes());
        }
        wstr(&mut out, "split.tensors.count");
        out.extend_from_slice(&5u32.to_le_bytes()); // i32
        out.extend_from_slice(&tensors_total.to_le_bytes());
    }
    for i in 0..n_tensors {
        wstr(&mut out, &format!("blk.{i}.attn_q.weight"));
        out.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        out.extend_from_slice(&16u64.to_le_bytes()); // dim
        out.extend_from_slice(&8u32.to_le_bytes()); // dtype q8_0-ish, irrelevant
        out.extend_from_slice(&(i * 64).to_le_bytes()); // offset
    }
    if with_data {
        out.extend_from_slice(&[0u8; 4096]);
    }
    std::fs::write(path, out).unwrap();
}

#[test]
fn header_streams_without_tensor_data() {
    // Zero-weight-loading proof: the file ends right after the tensor table.
    // Any implementation that tried to read weight bytes would fail here.
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("tiny.gguf");
    write_gguf(&p, "llama", None, 7, false);
    let head = tp::inspect_gguf_head(&p).unwrap();
    assert_eq!(head.version, 3);
    assert_eq!(head.get_str("general.architecture"), Some("llama"));
    assert_eq!(head.tensors.len(), 7);
    assert!(head.header_bytes < 4096, "header must be small");
    assert_eq!(head.file_len, head.header_bytes, "file has no tensor data at all");
}

#[test]
fn local_split_cross_validation_passes_for_consistent_kit() {
    let dir = tempfile::tempdir().unwrap();
    // Two parts, tensor tables 3 + 2 = 5 = declared total.
    write_gguf(&dir.path().join("x-00001-of-00002.gguf"), "llama", Some((0, 2, 5)), 3, false);
    write_gguf(&dir.path().join("x-00002-of-00002.gguf"), "llama", Some((1, 2, 5)), 2, false);
    let files = tp::scan_dir_files(dir.path(), 2).unwrap();
    assert_eq!(files.len(), 2);
    let mut p = tp::resolve_kit("local", &files, None, None, vec![]);
    assert_eq!(p.variants[0].status, VariantStatus::Complete);
    let mut checks = Vec::new();
    tp::cross_validate_gguf(dir.path(), &mut p.variants[0], &mut checks);
    assert_eq!(p.variants[0].gguf_arch.as_deref(), Some("llama"));
    assert!(!p.variants[0].dtypes.is_empty(), "dtypes must be collected");
    assert!(checks.is_empty(), "consistent kit must produce no warnings: {checks:?}");
    p.header_checks = checks;
}

#[test]
fn header_split_no_mismatch_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    // Filename says part 1, but split.no says 1 (i.e. second part, 0-based).
    write_gguf(&dir.path().join("x-00001-of-00002.gguf"), "llama", Some((1, 2, 5)), 3, false);
    write_gguf(&dir.path().join("x-00002-of-00002.gguf"), "llama", Some((1, 2, 5)), 2, false);
    let files = tp::scan_dir_files(dir.path(), 2).unwrap();
    let mut p = tp::resolve_kit("local", &files, None, None, vec![]);
    let mut checks = Vec::new();
    tp::cross_validate_gguf(dir.path(), &mut p.variants[0], &mut checks);
    assert!(
        checks.iter().any(|c| c.contains("split.no")),
        "mismatched split.no must surface: {checks:?}"
    );
}

#[test]
fn tensor_sum_mismatch_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    // Both parts consistent in numbering, but tables sum to 4 != declared 5.
    write_gguf(&dir.path().join("x-00001-of-00002.gguf"), "llama", Some((0, 2, 5)), 3, false);
    write_gguf(&dir.path().join("x-00002-of-00002.gguf"), "llama", Some((1, 2, 5)), 1, false);
    let files = tp::scan_dir_files(dir.path(), 2).unwrap();
    let mut p = tp::resolve_kit("local", &files, None, None, vec![]);
    let mut checks = Vec::new();
    tp::cross_validate_gguf(dir.path(), &mut p.variants[0], &mut checks);
    assert!(
        checks.iter().any(|c| c.contains("split.tensors.count")),
        "tensor sum mismatch must surface: {checks:?}"
    );
}

#[test]
fn scan_ignores_non_kit_files() {
    let dir = tempfile::tempdir().unwrap();
    write_gguf(&dir.path().join("model.gguf"), "llama", None, 1, false);
    std::fs::write(dir.path().join("trace.jsonl"), b"{}\n").unwrap();
    std::fs::write(dir.path().join("README.md"), b"hi").unwrap();
    let files = tp::scan_dir_files(dir.path(), 2).unwrap();
    assert_eq!(files.len(), 1, "only model.gguf is kit-relevant: {files:?}");
}

// ---------------------------------------------------------------------------
// Safetensors metadata validation (pure functions)
// ---------------------------------------------------------------------------

#[test]
fn safetensors_header_parses() {
    let json = br#"{
        "__metadata__": {"format": "pt"},
        "model.layers.0.mlp.gate.weight": {"dtype": "BF16", "shape": [128, 64], "data_offsets": [0, 16384]},
        "model.layers.0.attn.q.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [16384, 24576]},
        "model.embed.weight": {"dtype": "F32", "shape": [100, 64], "data_offsets": [24576, 50176]}
    }"#;
    let head = tp::parse_safetensors_header(json).unwrap();
    assert_eq!(head.tensor_count, 3);
    assert_eq!(head.dtypes, vec!["BF16", "F32"]);
    assert_eq!(head.total_bytes, 50176);
    assert!(!head.tensor_names_sample.is_empty());
}

#[test]
fn weight_map_missing_shard_detected() {
    let mut wm = std::collections::BTreeMap::new();
    wm.insert("a.weight".to_string(), "model-00001-of-00002.safetensors".to_string());
    wm.insert("b.weight".to_string(), "model-00002-of-00002.safetensors".to_string());
    // Listing only has shard 1 — shard 2 absent.
    let listing = vec![FileEntry::new("model-00001-of-00002.safetensors", 1000)];
    let checks = tp::validate_weight_map(&wm, &listing);
    assert!(
        checks.iter().any(|c| c.contains("model-00002-of-00002.safetensors") && c.contains("absent")),
        "missing referenced shard must surface: {checks:?}"
    );
}

#[test]
fn weight_map_orphan_shard_detected() {
    let mut wm = std::collections::BTreeMap::new();
    wm.insert("a.weight".to_string(), "model-00001-of-00002.safetensors".to_string());
    let listing = vec![
        FileEntry::new("model-00001-of-00002.safetensors", 1000),
        FileEntry::new("model-00002-of-00002.safetensors", 1000),
    ];
    let checks = tp::validate_weight_map(&wm, &listing);
    assert!(
        checks.iter().any(|c| c.contains("orphan")),
        "unreferenced shard must surface as orphan: {checks:?}"
    );
}

#[test]
fn weight_map_consistent_is_quiet() {
    let mut wm = std::collections::BTreeMap::new();
    wm.insert("a.weight".to_string(), "model-00001-of-00002.safetensors".to_string());
    wm.insert("b.weight".to_string(), "model-00002-of-00002.safetensors".to_string());
    let listing = vec![
        FileEntry::new("model-00001-of-00002.safetensors", 1000),
        FileEntry::new("model-00002-of-00002.safetensors", 1000),
    ];
    assert!(tp::validate_weight_map(&wm, &listing).is_empty());
}
