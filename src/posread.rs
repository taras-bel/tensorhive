//! Cross-platform positioned reads. Windows calls this `seek_read` on
//! `os::windows::fs::FileExt`, unix calls it `read_at` on `os::unix::fs::FileExt`
//! — identical semantics (fill buf at absolute file offset without moving the
//! cursor), different names. This trait gives both one name so call sites
//! stay platform-free. Import `SeekRead` INSTEAD of the platform FileExt or
//! method resolution goes ambiguous on Windows.

use std::fs::File;
use std::io;

pub trait SeekRead {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> io::Result<usize>;
}

#[cfg(windows)]
impl SeekRead for File {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(self, buf, offset)
    }
}

#[cfg(unix)]
impl SeekRead for File {
    fn seek_read(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(self, buf, offset)
    }
}

/// Positioned read that returns only when `buf` is FULL. Raw `seek_read`
/// may legally fill fewer bytes than requested, and the expert-upload paths
/// used to treat `Ok(n < len)` as success — the unstaged tail of the pinned
/// slot still held the previous expert's bytes and got DMA'd into VRAM as
/// part of the new expert's weights (T1-05). EOF before completion is
/// `UnexpectedEof`; the caller decides whether a fallback copy can produce
/// the bytes another way, but a partial buffer is never acceptable.
pub fn read_full_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut got = 0usize;
    while got < buf.len() {
        match f.seek_read(&mut buf[got..], offset + got as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "positioned read hit EOF at {} of {} bytes (offset {})",
                        got,
                        buf.len(),
                        offset
                    ),
                ));
            }
            Ok(n) => got += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_full_at_fills_exactly() {
        let mut path = std::env::temp_dir().join(format!("th_posread_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&[7u8; 8192]).unwrap();
        }
        let f = File::open(&path).unwrap();
        let mut buf = vec![0u8; 4096];
        read_full_at(&f, &mut buf, 2048).unwrap();
        assert!(buf.iter().all(|&b| b == 7));
        let _ = std::fs::remove_file(&mut path);
    }

    #[test]
    fn read_full_at_eof_is_error_not_partial_success() {
        let mut path = std::env::temp_dir().join(format!("th_posread_eof_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&[3u8; 1024]).unwrap();
        }
        let f = File::open(&path).unwrap();
        // ask for 4096 bytes starting at 512 — only 512 exist past that point
        let mut buf = vec![0u8; 4096];
        let r = read_full_at(&f, &mut buf, 512);
        assert!(r.is_err(), "short file must be an error, not a silent partial");
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        let _ = std::fs::remove_file(&mut path);
    }

    #[test]
    fn read_full_at_exact_fit_is_ok() {
        let mut path = std::env::temp_dir().join(format!("th_posread_fit_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&[9u8; 2048]).unwrap();
        }
        let f = File::open(&path).unwrap();
        let mut buf = vec![0u8; 2048];
        read_full_at(&f, &mut buf, 0).unwrap();
        assert!(buf.iter().all(|&b| b == 9));
        let _ = std::fs::remove_file(&mut path);
    }
}
