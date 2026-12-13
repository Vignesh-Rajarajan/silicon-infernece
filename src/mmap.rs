use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::slice;

use crate::gguf::{GgufFile, TensorInfo};

const PROT_READ: i32 = 0x01;
const MAP_PRIVATE: i32 = 0x02;
const MAP_FAILED: *mut u8 = !0usize as *mut u8;

extern "C" {
    fn mmap(
        addr: *mut u8,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

/// Zero-dependency read-only memory map for instant, zero-copy GGUF tensor access.
///
/// On Apple Silicon (macOS arm64), `mmap` returns a 16 KB page-aligned pointer and maps
/// full 16 KB pages up to `ceil(len / 16384) * 16384`, which allows Metal's
/// `newBufferWithBytesNoCopy` to wrap the entire 7.23 GiB file with zero copies.
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

// SAFETY: The mapped region is immutable (PROT_READ, MAP_PRIVATE) for the lifetime of MmapFile.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Cannot mmap empty file",
            ));
        }

        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        Ok(Self { ptr, len })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns the byte offset from the start of the mapped file and metadata for `name`.
    pub fn tensor_offset(&self, gguf: &GgufFile, name: &str) -> io::Result<(usize, TensorInfo)> {
        let info = gguf.tensor(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Tensor not found: {name}"))
        })?;
        let start = (gguf.data_offset + info.offset) as usize;
        let end = start + info.byte_size as usize;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("Tensor '{}' exceeds mapped file bounds", info.name),
            ));
        }
        Ok((start, info.clone()))
    }

    /// Returns a zero-copy byte slice for a tensor's raw weight data.
    pub fn tensor_bytes<'a>(&'a self, gguf: &GgufFile, info: &TensorInfo) -> io::Result<&'a [u8]> {
        let start = (gguf.data_offset + info.offset) as usize;
        let end = start + info.byte_size as usize;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("Tensor '{}' exceeds mapped file bounds", info.name),
            ));
        }
        Ok(&self.as_bytes()[start..end])
    }

    pub fn tensor_by_name<'a>(&'a self, gguf: &GgufFile, name: &str) -> io::Result<(&'a [u8], TensorInfo)> {
        let info = gguf.tensor(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Tensor not found: {name}"))
        })?;
        let bytes = self.tensor_bytes(gguf, info)?;
        Ok((bytes, info.clone()))
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut u8, self.len);
        }
    }
}
