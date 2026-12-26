//! rebrand.rs — T7-09 mechanical transformation tool (TensorHive -> Onyxine).
//!
//! stdlib-only single-file utility, compiled with rustc directly (no cargo):
//!   rustc -O -o rebrand.exe tools/rebrand.rs
//!   rebrand.exe <repo_root>           — scan mode: report rule hits + leftovers
//!   rebrand.exe <repo_root> --apply   — rewrite files in place (git-tracked;
//!                                       review with git diff afterwards)
//!
//! Transformation classes:
//!   ENGINE  src/*.rs except main.rs — env reads rerouted through the compat
//!           layer (`crate::envcfg`), test-side writes moved to ONYXINE_*.
//!   MAINBIN src/main.rs — same, but qualified `onyxine::envcfg`; plus crate
//!           path rewrite `tensorhive::` -> `onyxine::`.
//!   XTESTS  examples/*.rs, tests/*.rs — spec-sanctioned blanket literal
//!           rename TENSORHIVE_ -> ONYXINE_ plus crate path rewrite.
//!
//! The tool NEVER touches: build.rs, *.toml, workflows, installer/desktop/
//! mobile sources, README/docs — those are manual passes with trap logic
//! (zip roots, include_bytes, wire headers, data migration). Anything it
//! cannot safely classify is reported as a leftover for manual review.

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Engine,
    MainBin,
    Xtests,
}

struct Hit {
    rule: &'static str,
    count: usize,
}

/// Replace every occurrence of `head` with `replacement`, returning the new
/// text and the number of replacements. Plain byte-wise scan — the heads are
/// long fixed ASCII tokens, so false positives are impossible by construction.
fn swap(text: &str, head: &str, replacement: &str) -> (String, usize) {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut n = 0;
    while let Some(pos) = rest.find(head) {
        out.push_str(&rest[..pos]);
        out.push_str(replacement);
        rest = &rest[pos + head.len()..];
        n += 1;
    }
    out.push_str(rest);
    (out, n)
}

/// (head, replacement, rule label) — order matters: var_os before var.
fn engine_rules(qual: &str) -> Vec<(String, String, &'static str)> {
    vec![
        (
            "std::env::var_os(\"TENSORHIVE_".into(),
            format!("{qual}::var_os(\""),
            "var_os->compat",
        ),
        (
            "std::env::var(\"TENSORHIVE_".into(),
            format!("{qual}::var(\""),
            "var->compat",
        ),
        (
            "std::env::set_var(\"TENSORHIVE_".into(),
            "std::env::set_var(\"ONYXINE_".into(),
            "set_var->ONYXINE",
        ),
        (
            "std::env::remove_var(\"TENSORHIVE_".into(),
            "std::env::remove_var(\"ONYXINE_".into(),
            "remove_var->ONYXINE",
        ),
        (
            "env!(\"TENSORHIVE_".into(),
            "env!(\"ONYXINE_".into(),
            "env!->ONYXINE",
        ),
    ]
}

fn classify(path: &Path, root: &Path) -> Option<Class> {
    let rel = path.strip_prefix(root).ok()?.to_string_lossy().replace('\\', "/");
    if rel == "src/main.rs" {
        return Some(Class::MainBin);
    }
    if rel == "src/envcfg.rs" {
        // the compat implementation itself: legacy literals there are
        // deliberate (resolution logic + fallback tests) — fully manual
        return None;
    }
    if rel.starts_with("src/") && rel.ends_with(".rs") {
        return Some(Class::Engine);
    }
    if (rel.starts_with("examples/") || rel.starts_with("tests/")) && rel.ends_with(".rs") {
        return Some(Class::Xtests);
    }
    None
}

fn collect_rs_files(root: &Path, dir: &str, out: &mut Vec<PathBuf>) {
    let d = root.join(dir);
    if let Ok(entries) = fs::read_dir(&d) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if let Ok(entries2) = fs::read_dir(&p) {
                    for e2 in entries2.flatten() {
                        let p2 = e2.path();
                        if p2.extension().map(|x| x == "rs").unwrap_or(false) {
                            out.push(p2);
                        }
                    }
                }
            } else if p.extension().map(|x| x == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: rebrand <repo_root> [--apply]");
        std::process::exit(2);
    }
    let root = PathBuf::from(&args[1]);
    let apply = args.iter().any(|a| a == "--apply");

    let mut files = Vec::new();
    collect_rs_files(&root, "src", &mut files);
    collect_rs_files(&root, "examples", &mut files);
    collect_rs_files(&root, "tests", &mut files);
    files.sort();

    let mut total_hits: Vec<(String, usize)> = Vec::new();
    let mut files_changed = 0usize;
    let mut leftover_report = String::new();

    for file in &files {
        let class = match classify(file, &root) {
            Some(c) => c,
            None => continue,
        };
        let text = match fs::read_to_string(file) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("skip {}: {e}", file.display());
                continue;
            }
        };
        let mut cur = text.clone();
        let mut hits: Vec<Hit> = Vec::new();

        let rules: Vec<(String, String, &'static str)> = match class {
            Class::Engine => {
                let mut r = engine_rules("crate::envcfg");
                // canonical catch-all: every remaining mention of the legacy
                // prefix in engine code (string literals, match arms, pin
                // arrays, comments) becomes the canonical new name — the
                // compat layer keeps legacy functional from the outside, so
                // no literal inside the engine ever needs the old spelling
                r.push(("TENSORHIVE_".into(), "ONYXINE_".into(), "blanket-env"));
                r
            }
            Class::MainBin => {
                let mut r = engine_rules("onyxine::envcfg");
                r.push(("tensorhive::".into(), "onyxine::".into(), "crate-path"));
                r.push(("TENSORHIVE_".into(), "ONYXINE_".into(), "blanket-env"));
                r
            }
            Class::Xtests => vec![
                ("tensorhive::".into(), "onyxine::".into(), "crate-path"),
                ("TENSORHIVE_".into(), "ONYXINE_".into(), "blanket-env"),
            ],
        };

        for (head, replacement, label) in &rules {
            let (new, n) = swap(&cur, head, replacement);
            if n > 0 {
                cur = new;
                hits.push(Hit { rule: label, count: n });
                if let Some(t) = total_hits.iter_mut().find(|(l, _)| l == label) {
                    t.1 += n;
                } else {
                    total_hits.push((label.to_string(), n));
                }
            }
        }

        // leftover scan: anything still mentioning the brand in any casing
        for (lineno, line) in cur.lines().enumerate() {
            if line.contains("TENSORHIVE") || line.contains("tensorhive") || line.contains("TensorHive") {
                leftover_report.push_str(&format!(
                    "{}:{}: {}\n",
                    file.strip_prefix(&root).unwrap_or(file).display(),
                    lineno + 1,
                    line.trim().chars().take(140).collect::<String>()
                ));
            }
        }

        if cur != text {
            files_changed += 1;
            let rel = file.strip_prefix(&root).unwrap_or(file).display();
            let summary: Vec<String> = hits.iter().map(|h| format!("{} x{}", h.rule, h.count)).collect();
            println!("{}: {}", rel, summary.join(", "));
            if apply {
                fs::write(file, &cur).expect("write failed");
            }
        }
    }

    println!("\n=== totals ===");
    for (label, n) in &total_hits {
        println!("{label}: {n}");
    }
    println!("files changed: {files_changed}");
    println!("\n=== leftovers for manual review ===");
    println!("{leftover_report}");
    if !apply {
        println!("(scan mode — pass --apply to rewrite)");
    }
}
