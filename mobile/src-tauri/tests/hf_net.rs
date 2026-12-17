//! Network end-to-end validation — run manually with --ignored.

use std::path::PathBuf;
use tensorhive_mobile_lib::models::{catalog, download};

#[test]
#[ignore]
fn catalog_fetches_live_files() {
    let cat = catalog(64.0);
    assert!(cat.len() >= 15, "catalog entries: {}", cat.len());
    let with_files = cat.iter().filter(|c| !c.files.is_empty()).count();
    println!("entries: {}, with live file lists: {}", cat.len(), with_files);
    for c in cat.iter().take(3) {
        println!("{} [{}]: {} files, first: {:?}", c.name, c.repo, c.files.len(), c.files.first());
    }
    assert!(with_files > 10, "most repos should resolve live file lists");
}

#[test]
#[ignore]
fn download_streams_and_resumes() {
    let dir = PathBuf::from(std::env::var("TEMP").unwrap_or_else(|_| ".".into())).join("th-dltest");
    std::fs::create_dir_all(&dir).unwrap();
    let repo = "klosax/tinyllamas-stories-gguf";
    let file = "tinyllamas-stories-260k-f32.gguf";
    let dest = dir.join(file);
    let _ = std::fs::remove_file(&dest);
    let _ = std::fs::remove_file(dir.join(format!("{file}.part")));

    // 1. full download of the ~1MB file
    let mut events = 0usize;
    let mut last = String::new();
    let r = download(repo, file, &dir, |p| {
        events += 1;
        last = p.status.clone();
    });
    assert!(r.is_ok(), "download failed: {:?}", r.err());
    assert_eq!(last, "done");
    assert!(events >= 2, "events: {events}");
    let full = std::fs::read(&dest).unwrap();
    assert!(full.len() > 500_000, "size {}", full.len());
    println!("full download ok: {} bytes, {} events", full.len(), events);

    // 2. truncate into .part at half size, then resume — result must be
    //    byte-identical to the full download.
    let half = full.len() / 2;
    std::fs::write(dir.join(format!("{file}.part")), &full[..half]).unwrap();
    let _ = std::fs::remove_file(&dest);
    let mut saw_resume_offset = false;
    let r2 = download(repo, file, &dir, |p| {
        if p.downloaded >= half as u64 {
            saw_resume_offset = true;
        }
    });
    assert!(r2.is_ok(), "resume failed: {:?}", r2.err());
    assert!(saw_resume_offset, "resume should start at the .part offset");
    let resumed = std::fs::read(&dest).unwrap();
    assert_eq!(resumed, full, "resumed file must be byte-identical");
    println!("resume ok: byte-identical after resume from {half}");

    // 3. re-download of a complete file short-circuits to done.
    let mut short = String::new();
    let r3 = download(repo, file, &dir, |p| short = p.status.clone());
    assert!(r3.is_ok());
    assert_eq!(short, "done");
    println!("short-circuit ok");

    let _ = std::fs::remove_dir_all(&dir);
}
