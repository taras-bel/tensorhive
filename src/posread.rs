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
