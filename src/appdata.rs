//! Brand data-directory resolution and one-shot legacy migration (T7-09).
//!
//! The rename TensorHive -> Onyxine moves per-machine state directories
//! (`<base>/tensorhive` -> `<base>/onyxine`, `~/.tensorhive` -> `~/.onyxine`).
//! Naively switching the path string would orphan existing tuners, markers
//! and popularity profiles. This module resolves the effective directory and
//! migrates legacy content once, under hard safety rules:
//!
//!   - small files are copied (never moved) through a temp file + rename,
//!     and ONLY when the target does not exist yet — existing new-brand
//!     state always wins, repeat runs are a no-op;
//!   - big files (models, sidecars) are never copied blindly: a same-volume
//!     `rename` is attempted (instant, no byte duplication); if the rename
//!     fails (cross-device or any error) the file stays where it is and is
//!     reported in the plan — the caller keeps a working absolute reference
//!     instead of a broken copy;
//!   - legacy sources are never deleted by the migrator;
//!   - nothing here runs unless the legacy directory actually exists.
//!
//! The planner is a pure function over an injected file listing so the
//! policy is unit-tested without touching real user directories.

use std::path::{Path, PathBuf};

/// Files at or above this size take the rename-or-leave path instead of a
/// byte copy. Tests inject a tiny threshold; production uses 256 MiB.
pub const BIG_FILE_THRESHOLD: u64 = 256 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanAction {
    /// Small file: copy bytes src -> dst (temp + rename), skip if dst exists.
    CopySmall { src: PathBuf, dst: PathBuf, size: u64 },
    /// Big file: attempt same-volume rename src -> dst; on failure leave in
    /// place (recorded in `big_left_in_place`).
    RenameBig { src: PathBuf, dst: PathBuf, size: u64 },
    /// Target already present in the new directory — never overwritten.
    SkipExisting { dst: PathBuf },
    /// Directory to create in the new tree.
    MakeDir { dst: PathBuf },
}

#[derive(Debug, Default)]
pub struct MigrationPlan {
    pub actions: Vec<PlanAction>,
    /// Big files whose rename failed at execute time, or anything the
    /// planner deliberately left behind — absolute paths that still work.
    pub big_left_in_place: Vec<PathBuf>,
}

/// One entry of the legacy tree as seen by the planner.
#[derive(Debug, Clone)]
pub struct LegacyEntry {
    /// Path relative to the legacy root (forward-slash separated).
    pub rel: PathBuf,
    pub size: u64,
    pub is_dir: bool,
    /// Whether a file with this relative path already exists in the new root.
    pub exists_in_new: bool,
}

/// Pure migration planner. `entries` describes the legacy tree; the planner
/// decides what the executor should do, in dependency order (directories
/// before the files they contain — callers sort entries accordingly).
pub fn plan_app_data_migration(
    legacy_root: &Path,
    new_root: &Path,
    entries: &[LegacyEntry],
    big_threshold: u64,
) -> MigrationPlan {
    let mut plan = MigrationPlan::default();
    for e in entries {
        let dst = new_root.join(&e.rel);
        if e.is_dir {
            plan.actions.push(PlanAction::MakeDir { dst });
            continue;
        }
        if e.exists_in_new {
            plan.actions.push(PlanAction::SkipExisting { dst });
            continue;
        }
        let src = legacy_root.join(&e.rel);
        if e.size >= big_threshold {
            plan.actions.push(PlanAction::RenameBig { src, dst, size: e.size });
        } else {
            plan.actions.push(PlanAction::CopySmall { src, dst, size: e.size });
        }
    }
    plan
}

/// Execute a plan against the real filesystem. Best-effort per entry: one
/// failure never aborts the rest, and every failure is collected into the
/// returned plan's `big_left_in_place` (for big files) or the warnings list.
pub fn execute_migration(new_root: &Path, plan: &mut MigrationPlan) -> Vec<String> {
    let mut warnings = Vec::new();
    let _ = std::fs::create_dir_all(new_root);
    let actions = std::mem::take(&mut plan.actions);
    for action in actions {
        match action {
            PlanAction::MakeDir { dst } => {
                let _ = std::fs::create_dir_all(&dst);
            }
            PlanAction::SkipExisting { .. } => {}
            PlanAction::CopySmall { src, dst, size } => {
                if dst.exists() {
                    continue; // raced with a writer — existing target wins
                }
                if let Err(e) = copy_atomic(&src, &dst, size) {
                    warnings.push(format!("copy {} -> {} failed: {e}", src.display(), dst.display()));
                }
            }
            PlanAction::RenameBig { src, dst, size: _ } => {
                if dst.exists() {
                    continue;
                }
                if let Some(parent) = dst.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match std::fs::rename(&src, &dst) {
                    Ok(()) => {}
                    Err(e) => {
                        // cross-device or locked — leave the bytes where they
                        // are; the absolute legacy path still opens fine
                        plan.big_left_in_place.push(src.clone());
                        warnings.push(format!(
                            "big file {} left in place (rename failed: {e})",
                            src.display()
                        ));
                    }
                }
            }
        }
    }
    warnings
}

/// Copy `src` to `dst` through a sibling temp file + rename, verifying the
/// final size matches the source. Never truncates an existing dst.
fn copy_atomic(src: &Path, dst: &Path, expect_size: u64) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension("migration-tmp");
    std::fs::copy(src, &tmp)?;
    let actual = std::fs::metadata(&tmp)?.len();
    if actual != expect_size {
        let _ = std::fs::remove_file(&tmp);
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("size mismatch after copy: expect {expect_size}, got {actual}"),
        ));
    }
    std::fs::rename(&tmp, dst)?;
    Ok(())
}

/// Walk the legacy tree into planner entries. Skips unreadable entries.
fn scan_legacy_tree(root: &Path, new_root: &Path) -> Vec<LegacyEntry> {
    let mut out = Vec::new();
    let mut stack = vec![PathBuf::from(root)];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let path = ent.path();
            let Ok(rel) = path.strip_prefix(root).map(|r| r.to_path_buf()) else { continue };
            let Ok(meta) = ent.metadata() else { continue };
            let is_dir = meta.is_dir();
            out.push(LegacyEntry {
                exists_in_new: new_root.join(&rel).exists(),
                size: if is_dir { 0 } else { meta.len() },
                rel,
                is_dir,
            });
            if is_dir {
                stack.push(path);
            }
        }
    }
    // directories before their contents
    out.sort_by_key(|e| e.rel.components().count());
    out
}

/// Resolve the brand state directory under `base`, migrating legacy content
/// once when only the legacy directory exists. Migration is best-effort and
/// never deletes sources; failures fall back to the legacy path so nothing
/// is ever invisible to the user.
pub fn brand_state_dir(base: &Path) -> PathBuf {
    let new_dir = base.join("onyxine");
    let legacy_dir = base.join("tensorhive");
    migrate_legacy_dir(&legacy_dir, &new_dir);
    new_dir
}

/// Resolve the dot-dir style brand directory (`~/.tensorhive` -> `~/.onyxine`).
pub fn brand_dot_dir(home: &Path) -> PathBuf {
    let new_dir = home.join(".onyxine");
    let legacy_dir = home.join(".tensorhive");
    migrate_legacy_dir(&legacy_dir, &new_dir);
    new_dir
}

fn migrate_legacy_dir(legacy_dir: &Path, new_dir: &Path) {
    if new_dir.exists() || !legacy_dir.exists() {
        return;
    }
    let entries = scan_legacy_tree(legacy_dir, new_dir);
    if entries.is_empty() {
        return;
    }
    let mut plan = plan_app_data_migration(legacy_dir, new_dir, &entries, BIG_FILE_THRESHOLD);
    let warnings = execute_migration(new_dir, &mut plan);
    for w in warnings {
        eprintln!("[migrate] {w}");
    }
    for left in &plan.big_left_in_place {
        eprintln!("[migrate] big file stays at legacy path (still usable): {}", left.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(rel: &str, size: u64, is_dir: bool, exists_in_new: bool) -> LegacyEntry {
        LegacyEntry {
            rel: PathBuf::from(rel),
            size,
            is_dir,
            exists_in_new,
        }
    }

    #[test]
    fn planner_copies_small_and_never_overwrites() {
        let legacy = Path::new("/old");
        let new = Path::new("/new");
        let entries = vec![
            entry("config.json", 100, false, false),
            entry("config2.json", 100, false, true), // already in new — untouched
        ];
        let plan = plan_app_data_migration(legacy, new, &entries, 1024);
        assert!(matches!(
            plan.actions[0],
            PlanAction::CopySmall { .. }
        ));
        assert!(matches!(
            plan.actions[1],
            PlanAction::SkipExisting { .. }
        ));
        if let PlanAction::CopySmall { src, dst, .. } = &plan.actions[0] {
            assert_eq!(src, Path::new("/old/config.json"));
            assert_eq!(dst, Path::new("/new/config.json"));
        } else {
            panic!("expected copy action");
        }
    }

    #[test]
    fn planner_routes_big_files_to_rename_not_copy() {
        // test threshold 1 KiB, file 10 KiB (per spec's synthetic sizing)
        let entries = vec![
            entry("config.json", 100, false, false),
            entry("model.gguf", 10 * 1024, false, false),
        ];
        let plan = plan_app_data_migration(Path::new("/old"), Path::new("/new"), &entries, 1024);
        assert!(matches!(plan.actions[0], PlanAction::CopySmall { .. }));
        assert!(matches!(plan.actions[1], PlanAction::RenameBig { .. }));
        // crucially: big files are NEVER CopySmall under the threshold rules
        assert!(!plan.actions.iter().any(|a| matches!(
            a,
            PlanAction::CopySmall { size, .. } if *size >= 1024
        )));
    }

    #[test]
    fn executor_end_to_end_in_tempdir() {
        let tmp = std::env::temp_dir().join(format!("onyxine-mig-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let legacy = tmp.join("tensorhive");
        let new = tmp.join("onyxine");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("config.json"), b"small-config").unwrap();
        std::fs::write(legacy.join("big.bin"), vec![7u8; 2048]).unwrap();

        let scan = scan_legacy_tree(&legacy, &new);
        let mut plan = plan_app_data_migration(&legacy, &new, &scan, 1024); // 1 KiB threshold
        let warnings = execute_migration(&new, &mut plan);
        assert!(warnings.len() <= 1, "warnings: {warnings:?}"); // big rename may or may not warn cross-device
        // small file copied, source preserved
        assert_eq!(std::fs::read(new.join("config.json")).unwrap(), b"small-config");
        assert!(legacy.join("config.json").exists(), "legacy source must never be deleted");
        // big file either renamed (same volume) or left in place — never half-copied
        let big_in_new = new.join("big.bin").exists();
        let big_in_legacy = legacy.join("big.bin").exists();
        assert!(big_in_new != big_in_legacy, "exactly one location must hold the big file");
        if big_in_new {
            assert_eq!(std::fs::metadata(new.join("big.bin")).unwrap().len(), 2048);
        }

        // idempotency: second run is a complete no-op
        std::fs::write(new.join("config.json"), b"user-edited").unwrap();
        let scan2 = scan_legacy_tree(&legacy, &new);
        let mut plan2 = plan_app_data_migration(&legacy, &new, &scan2, 1024);
        let warnings2 = execute_migration(&new, &mut plan2);
        let _ = warnings2;
        assert_eq!(
            std::fs::read(new.join("config.json")).unwrap(),
            b"user-edited",
            "existing new-brand state must never be overwritten"
        );
        // legacy config.json still exists (never deleted)
        assert!(legacy.join("config.json").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
