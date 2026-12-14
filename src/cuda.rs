// cuda.rs — optional CUDA backend, loaded at runtime.
//
// Two execution paths, both selected at runtime so the crate builds and runs
// everywhere:
//
//   1. Quantized GEMV kernels (src/cuda/kernels.cu, compiled to PTX by
//      build.rs). Weights stay compressed in VRAM; this is the fast path and
//      what `--device cuda` uses for F32/F16/Q4_0/Q8_0/Q2_K..Q6_K/Q8_K.
//   2. cuBLAS f16 GEMM fallback (weights dequantized once to f16 in VRAM) for
//      tensor types without a kernel.
//
// Every failure path (no driver, no VRAM, unsupported size) returns None and
// the caller falls back to the CPU row kernel — never a panic, never a silent
// wrong result. Set TENSORHIVE_CUDA=0 to force CPU, TENSORHIVE_GPU_DEBUG=1 to
// see which tensors become resident.

use crate::quant;
use half::f16;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;
type CudaGetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;

type CublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
#[allow(clippy::too_many_arguments)]
type CublasGemmEx = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

type CuModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32;
type CuLaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_OP_N: i32 = 0;
const CUDA_R_32F: i32 = 0;
const CUDA_R_16F: i32 = 2;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_GEMM_DEFAULT: i32 = -1;

/// Tensors smaller than this stay on the CPU: the host/device round trip and
/// the launch cost more than the row dot product itself.
const MIN_ELEMS: usize = 1 << 20;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Quant,
    F16,
}

struct DevTensor {
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    kind: Kind,
    row_bytes: usize,
    nblocks: usize,
}

struct Scratch {
    x: *mut c_void,
    y: *mut c_void,
    x16: *mut c_void,
    cap_x: usize,
    cap_y: usize,
}

pub struct Cuda {
    _cudart_lib: Library,
    _cublas_lib: Library,
    _cuda_lib: Option<Library>,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
    #[allow(dead_code)]
    mem_get_info: CudaMemGetInfo,
    sync: CudaDeviceSynchronize,
    gemm: CublasGemmEx,
    handle: *mut c_void,
    cu_launch: Option<CuLaunchKernel>,
    #[allow(dead_code)]
    module: *mut c_void,
    kernels: HashMap<&'static str, *mut c_void>,
    total_vram: usize,
    budget: usize,
    used: AtomicUsize,
    tensors: Mutex<HashMap<String, DevTensor>>,
    scratch: Mutex<Scratch>,
    pub device_count: i32,
    pub ptx_ready: bool,
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

fn cuda_dirs() -> Vec<String> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("TENSORHIVE_CUDA_DIR") {
        dirs.push(d);
    }
    for key in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(d) = std::env::var(key) {
            dirs.push(format!("{d}\\bin\\x64"));
            dirs.push(format!("{d}/bin"));
            dirs.push(format!("{d}\\bin"));
        }
    }
    #[cfg(windows)]
    {
        let root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA";
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut versions: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            versions.sort();
            versions.reverse();
            for v in versions {
                dirs.push(v.join("bin").join("x64").to_string_lossy().to_string());
                dirs.push(v.join("bin").to_string_lossy().to_string());
            }
        }
        dirs.push(r"C:\Windows\System32".to_string());
    }
    dirs
}

fn open_lib(dir: &str, names: &[&str]) -> Option<Library> {
    // LoadLibrary resolves dependent DLLs through PATH, so prepend the toolkit
    // directory before trying the bare name (cublas needs cudart and friends).
    if !dir.is_empty() {
        let cur = std::env::var("PATH").unwrap_or_default();
        let sep = if cfg!(windows) { ';' } else { ':' };
        if !cur.split(sep).any(|p| p.eq_ignore_ascii_case(dir)) {
            std::env::set_var("PATH", format!("{dir}{sep}{cur}"));
        }
    }
    for name in names {
        let full = if dir.is_empty() || name.contains('/') || name.contains('\\') {
            name.to_string()
        } else {
            format!("{dir}{}{name}", std::path::MAIN_SEPARATOR)
        };
        // SAFETY: the library stays alive inside `Cuda`; symbols are copied out.
        if let Ok(lib) = unsafe { Library::new(&full) } {
            return Some(lib);
        }
    }
    None
}

fn load_cudart() -> Option<Library> {
    let names: &[&str] = if cfg!(windows) {
        &["cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"]
    } else {
        &["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    };
    for dir in cuda_dirs() {
        if let Some(l) = open_lib(&dir, names) {
            return Some(l);
        }
    }
    open_lib("", names)
}

fn load_cublas() -> Option<Library> {
    let names: &[&str] = if cfg!(windows) {
        &["cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"]
    } else {
        &["libcublas.so.13", "libcublas.so.12", "libcublas.so"]
    };
    for dir in cuda_dirs() {
        if let Some(l) = open_lib(&dir, names) {
            return Some(l);
        }
    }
    open_lib("", names)
}

fn load_driver() -> Option<Library> {
    if cfg!(windows) {
        open_lib("", &["nvcuda.dll"])
    } else {
        open_lib("", &["libcuda.so.1", "libcuda.so"])
    }
}

fn kernel_name(dtype: u32) -> Option<(&'static str, usize)> {
    use quant::*;
    Some(match dtype {
        GGML_TYPE_F32 => ("gemv_f32", 4),
        GGML_TYPE_F16 => ("gemv_f16", 2),
        GGML_TYPE_Q4_0 => ("gemv_q4_0", 18),
        GGML_TYPE_Q8_0 => ("gemv_q8_0", 34),
        GGML_TYPE_Q2_K => ("gemv_q2_k", 84),
        GGML_TYPE_Q3_K => ("gemv_q3_k", 110),
        GGML_TYPE_Q4_K => ("gemv_q4_k", 144),
        GGML_TYPE_Q5_K => ("gemv_q5_k", 176),
        GGML_TYPE_Q6_K => ("gemv_q6_k", 210),
        GGML_TYPE_Q8_K => ("gemv_q8_k", 292),
        _ => return None,
    })
}

impl Cuda {
    /// Try to bring up CUDA. Returns None when there is no usable driver/GPU.
    pub fn load() -> Option<Self> {
        Self::load_with(0.82)
    }

    /// `vram_share` is the fraction of the free device memory the weight
    /// cache may reserve; the rest stays free for the display and other apps.
    pub fn load_with(vram_share: f32) -> Option<Self> {
        if std::env::var("TENSORHIVE_CUDA").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let cudart_lib = load_cudart()?;
        let cublas_lib = load_cublas()?;
        // SAFETY: symbol names and signatures are fixed by the CUDA runtime ABI.
        unsafe {
            let malloc: CudaMalloc = *cudart_lib.get(b"cudaMalloc\0").ok()?;
            let free: CudaFree = *cudart_lib.get(b"cudaFree\0").ok()?;
            let memcpy: CudaMemcpy = *cudart_lib.get(b"cudaMemcpy\0").ok()?;
            let mem_get_info: CudaMemGetInfo = *cudart_lib.get(b"cudaMemGetInfo\0").ok()?;
            let sync: CudaDeviceSynchronize = *cudart_lib.get(b"cudaDeviceSynchronize\0").ok()?;
            let get_count: CudaGetDeviceCount = *cudart_lib.get(b"cudaGetDeviceCount\0").ok()?;
            let create: CublasCreate = *cublas_lib.get(b"cublasCreate_v2\0").ok()?;
            let gemm: CublasGemmEx = *cublas_lib.get(b"cublasGemmEx\0").ok()?;

            let mut count = 0i32;
            if get_count(&mut count).failed() || count <= 0 {
                return None;
            }
            let mut handle: *mut c_void = std::ptr::null_mut();
            if create(&mut handle).failed() || handle.is_null() {
                return None;
            }
            let mut free_bytes = 0usize;
            let mut total = 0usize;
            if mem_get_info(&mut free_bytes, &mut total).failed() {
                return None;
            }
            let budget = (free_bytes as f64 * vram_share.clamp(0.1, 0.99) as f64) as usize;

            // Driver API + PTX module (optional: needs nvcc at build time).
            let mut cu_launch = None;
            let mut module: *mut c_void = std::ptr::null_mut();
            let mut ptx_ready = false;
            let mut cuda_lib = None;
            if !PTX.trim().is_empty() {
                cuda_lib = load_driver();
                if let Some(drv) = &cuda_lib {
                    if let (Ok(load), Ok(_get_fn), Ok(launch)) = (
                        drv.get::<CuModuleLoadData>(b"cuModuleLoadData\0"),
                        drv.get::<CuModuleGetFunction>(b"cuModuleGetFunction\0"),
                        drv.get::<CuLaunchKernel>(b"cuLaunchKernel\0"),
                    ) {
                        let mut ptx = PTX.as_bytes().to_vec();
                        ptx.push(0);
                        let rc = load(&mut module, ptx.as_ptr() as *const c_void);
                        if rc.failed() || module.is_null() {
                            if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
                                eprintln!("[gpu] cuModuleLoadData failed: CUresult={rc}");
                            }
                            module = std::ptr::null_mut();
                        } else {
                            cu_launch = Some(*launch);
                            ptx_ready = true;
                        }
                    }
                }
            }

            let mut kernels = HashMap::new();
            if ptx_ready {
                if let Some(drv) = &cuda_lib {
                    let get_fn: CuModuleGetFunction =
                        *drv.get(b"cuModuleGetFunction\0").ok()?;
                    for dtype in [
                        quant::GGML_TYPE_F32,
                        quant::GGML_TYPE_F16,
                        quant::GGML_TYPE_Q4_0,
                        quant::GGML_TYPE_Q8_0,
                        quant::GGML_TYPE_Q2_K,
                        quant::GGML_TYPE_Q3_K,
                        quant::GGML_TYPE_Q4_K,
                        quant::GGML_TYPE_Q5_K,
                        quant::GGML_TYPE_Q6_K,
                        quant::GGML_TYPE_Q8_K,
                    ] {
                        if let Some((name, _)) = kernel_name(dtype) {
                            let cname = format!("{name}\0");
                            let mut f: *mut c_void = std::ptr::null_mut();
                            if get_fn(&mut f, module, cname.as_ptr() as *const i8).failed()
                                || f.is_null()
                            {
                                ptx_ready = false;
                                break;
                            }
                            kernels.insert(name, f);
                        }
                    }
                }
            }

            Some(Self {
                _cudart_lib: cudart_lib,
                _cublas_lib: cublas_lib,
                _cuda_lib: cuda_lib,
                malloc,
                free,
                memcpy,
                mem_get_info,
                sync,
                gemm,
                handle,
                cu_launch,
                module,
                kernels,
                total_vram: total,
                budget,
                used: AtomicUsize::new(0),
                tensors: Mutex::new(HashMap::new()),
                scratch: Mutex::new(Scratch {
                    x: std::ptr::null_mut(),
                    y: std::ptr::null_mut(),
                    x16: std::ptr::null_mut(),
                    cap_x: 0,
                    cap_y: 0,
                }),
                device_count: count,
                ptx_ready,
            })
        }
    }

    pub fn vram_mb(&self) -> (usize, usize) {
        (
            self.used.load(Ordering::Relaxed) / 1048576,
            self.budget / 1048576,
        )
    }

    pub fn total_mb(&self) -> usize {
        self.total_vram / 1048576
    }

    fn reserve(&self, bytes: usize) -> bool {
        let cur = self.used.load(Ordering::Relaxed);
        if cur + bytes > self.budget {
            return false;
        }
        self.used.fetch_add(bytes, Ordering::Relaxed);
        true
    }

    fn alloc(&self, bytes: usize) -> Option<*mut c_void> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: cudaMalloc writes the pointer; on error it stays null.
        let rc = unsafe { (self.malloc)(&mut p, bytes) };
        if rc != 0 || p.is_null() {
            None
        } else {
            Some(p)
        }
    }

    fn upload_raw(&self, bytes: &[u8]) -> Option<*mut c_void> {
        let need = bytes.len();
        if !self.reserve(need) {
            return None;
        }
        let ptr = match self.alloc(need) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(need, Ordering::Relaxed);
                return None;
            }
        };
        // SAFETY: source slice is alive for the copy.
        let rc = unsafe {
            (self.memcpy)(
                ptr,
                bytes.as_ptr() as *const c_void,
                need,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            unsafe { (self.free)(ptr) };
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        Some(ptr)
    }

    fn upload_f16(&self, bytes: &[u8], dtype: u32, n: usize) -> Option<*mut c_void> {
        let need = n.checked_mul(2)?;
        if !self.reserve(need) {
            return None;
        }
        let mut host = vec![f16::ZERO; n];
        if quant::dequant_to_f16_par(dtype, bytes, &mut host).is_err() {
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        let ptr = match self.alloc(need) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(need, Ordering::Relaxed);
                return None;
            }
        };
        let rc = unsafe {
            (self.memcpy)(
                ptr,
                host.as_ptr() as *const c_void,
                need,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            unsafe { (self.free)(ptr) };
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        Some(ptr)
    }

    fn ensure_scratch(&self, s: &mut Scratch, cols: usize, rows: usize) -> bool {
        if s.cap_x < cols {
            if !s.x.is_null() {
                unsafe { (self.free)(s.x) };
            }
            if !s.x16.is_null() {
                unsafe { (self.free)(s.x16) };
            }
            s.x = match self.alloc(cols * 4) {
                Some(p) => p,
                None => {
                    s.cap_x = 0;
                    return false;
                }
            };
            s.x16 = match self.alloc(cols * 2) {
                Some(p) => p,
                None => {
                    s.cap_x = 0;
                    return false;
                }
            };
            s.cap_x = cols;
        }
        if s.cap_y < rows {
            if !s.y.is_null() {
                unsafe { (self.free)(s.y) };
            }
            s.y = match self.alloc(rows * 4) {
                Some(p) => p,
                None => {
                    s.cap_y = 0;
                    return false;
                }
            };
            s.cap_y = rows;
        }
        true
    }

    /// y = W x with W resident in VRAM in its quantized GGML form.
    /// Computes output rows start..start+count (full range from matvec).
    #[allow(clippy::too_many_arguments)]
    fn matvec_quant(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &[f32],
        kname: &'static str,
        block_bytes: usize,
        start: usize,
        count: usize,
    ) -> Option<Vec<f32>> {
        if count == 0 || start.checked_add(count)? > rows {
            return None;
        }
        let func = *self.kernels.get(kname)?;
        let cu_launch = self.cu_launch?;
        let nblocks = quant::nbytes(dtype, cols).ok()? / block_bytes;
        let mut cache = self.tensors.lock().ok()?;
        if !cache.contains_key(name) {
            let ptr = match self.upload_raw(bytes) {
                Some(p) => p,
                None => {
                    if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
                        eprintln!("[gpu] raw upload {name} failed");
                    }
                    return None;
                }
            };
            if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
                eprintln!(
                    "[gpu] resident quant {name} ({rows}x{cols} {}, {} MB)",
                    quant::type_name(dtype),
                    bytes.len() / 1048576
                );
            }
            cache.insert(
                name.to_string(),
                DevTensor {
                    ptr,
                    rows,
                    cols,
                    kind: Kind::Quant,
                    row_bytes: bytes.len() / rows.max(1),
                    nblocks,
                },
            );
        }
        let w = cache.get(name)?;
        if w.rows != rows || w.cols != cols || w.kind != Kind::Quant {
            return None;
        }
        let mut s = self.scratch.lock().ok()?;
        if !self.ensure_scratch(&mut s, cols, rows) {
            return None;
        }
        let rc = unsafe {
            (self.memcpy)(
                s.x,
                x.as_ptr() as *const c_void,
                cols * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            return None;
        }
        let mut args: [*mut c_void; 7] = [std::ptr::null_mut(); 7];
        // The kernel addresses rows relative to the base pointer, so a slice
        // is just an offset into the resident buffer.
        let mut a_w = unsafe { (w.ptr as *mut u8).add(start * w.row_bytes) } as *mut c_void;
        let mut a_x = s.x;
        let mut a_y = s.y;
        let mut a_rows = count as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = w.row_bytes as i32;
        let mut a_nb = w.nblocks as i32;
        args[0] = &mut a_w as *mut *mut c_void as *mut c_void;
        args[1] = &mut a_x as *mut *mut c_void as *mut c_void;
        args[2] = &mut a_y as *mut *mut c_void as *mut c_void;
        args[3] = &mut a_rows as *mut i32 as *mut c_void;
        args[4] = &mut a_cols as *mut i32 as *mut c_void;
        args[5] = &mut a_rb as *mut i32 as *mut c_void;
        args[6] = &mut a_nb as *mut i32 as *mut c_void;
        let warps = 4u32;
        let grid = ((count as u32) + warps - 1) / warps;
        // SAFETY: argument array matches the kernel signature in kernels.cu.
        let rc = unsafe {
            cu_launch(
                func,
                grid,
                1,
                1,
                warps * 32,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
                eprintln!("[gpu] cuLaunchKernel {kname} failed: CUresult={rc}");
            }
            return None;
        }
        let t_sync = std::time::Instant::now();
        if unsafe { (self.sync)() } != 0 {
            return None;
        }
        if std::env::var("TENSORHIVE_GPU_TIME").is_ok() {
            let ms = t_sync.elapsed().as_secs_f64() * 1000.0;
            if ms > 1.0 {
                eprintln!("[gpu-time] {name} {kname} {rows}x{cols} {ms:.2} ms");
            }
        }
        let mut out = vec![0f32; count];
        let rc = unsafe {
            (self.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                s.y,
                count * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != 0 {
            return None;
        }
        Some(out)
    }

    /// cuBLAS f16 fallback for tensor types without a custom kernel.
    #[allow(clippy::too_many_arguments)]
    fn matvec_f16(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &[f32],
        start: usize,
        count: usize,
    ) -> Option<Vec<f32>> {
        if count == 0 || start.checked_add(count)? > rows {
            return None;
        }
        let mut cache = self.tensors.lock().ok()?;
        if !cache.contains_key(name) {
            let n = rows.checked_mul(cols)?;
            let ptr = self.upload_f16(bytes, dtype, n)?;
            if std::env::var("TENSORHIVE_GPU_DEBUG").is_ok() {
                eprintln!(
                    "[gpu] resident f16 {name} ({rows}x{cols}, {} MB)",
                    n * 2 / 1048576
                );
            }
            cache.insert(
                name.to_string(),
                DevTensor {
                    ptr,
                    rows,
                    cols,
                    kind: Kind::F16,
                    row_bytes: cols * 2,
                    nblocks: 0,
                },
            );
        }
        let w = cache.get(name)?;
        if w.rows != rows || w.cols != cols || w.kind != Kind::F16 {
            return None;
        }
        let mut s = self.scratch.lock().ok()?;
        if !self.ensure_scratch(&mut s, cols, rows) {
            return None;
        }
        let x16: Vec<f16> = x.iter().map(|v| f16::from_f32(*v)).collect();
        let rc = unsafe {
            (self.memcpy)(
                s.x16,
                x16.as_ptr() as *const c_void,
                cols * 2,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            return None;
        }
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // Rows `start..start+count` of the resident f16 matrix.
        let a_ptr = unsafe { (w.ptr as *mut u8).add(start * cols * 2) } as *const c_void;
        let rc = unsafe {
            (self.gemm)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                count as i32,
                1,
                cols as i32,
                &alpha as *const f32 as *const c_void,
                a_ptr,
                CUDA_R_16F,
                cols as i32,
                s.x16,
                CUDA_R_16F,
                cols as i32,
                &beta as *const f32 as *const c_void,
                s.y,
                CUDA_R_32F,
                count as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if rc != 0 {
            return None;
        }
        if unsafe { (self.sync)() } != 0 {
            return None;
        }
        let mut out = vec![0f32; count];
        let rc = unsafe {
            (self.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                s.y,
                count * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != 0 {
            return None;
        }
        Some(out)
    }

    /// y = W x, choosing the best resident representation for this type.
    pub fn matvec(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &[f32],
    ) -> Option<Vec<f32>> {
        self.matvec_rows(name, rows, cols, dtype, bytes, x, 0, rows)
    }

    /// Compute rows `start..start+count` of y = W x on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_rows(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &[f32],
        start: usize,
        count: usize,
    ) -> Option<Vec<f32>> {
        if rows.checked_mul(cols)? < MIN_ELEMS || x.len() != cols {
            return None;
        }
        let mut out = None;
        if let Some((kname, block_bytes)) = kernel_name(dtype) {
            if self.ptx_ready {
                out = self.matvec_quant(
                    name, rows, cols, dtype, bytes, x, kname, block_bytes, start, count,
                );
            }
        }
        if out.is_none() {
            out = self.matvec_f16(name, rows, cols, dtype, bytes, x, start, count);
        }
        if std::env::var("TENSORHIVE_GPU_CHECK").is_ok() {
            if let Some(y) = &out {
                self.check(name, rows, cols, dtype, bytes, x, y);
            }
        }
        out
    }

    /// Compare GPU rows against the CPU dequant+dot reference (debug aid).
    fn check(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &[f32],
        y: &[f32],
    ) {
        let rb = bytes.len() / rows.max(1);
        let mut worst = 0f32;
        let mut bad_row = 0usize;
        for r in 0..rows.min(8) {
            let mut w = vec![0f32; cols];
            if quant::dequant(dtype, &bytes[r * rb..(r + 1) * rb], &mut w).is_err() {
                continue;
            }
            let want = crate::simd::dot(&w, x);
            let diff = (want - y[r]).abs();
            let rel = diff / want.abs().max(1.0);
            if rel > worst {
                worst = rel;
                bad_row = r;
            }
        }
        if worst > 1e-3 {
            eprintln!("[gpu-check] {name} {} worst rel {worst:.4} at row {bad_row}", quant::type_name(dtype));
        }
    }

    pub fn resident_tensors(&self) -> usize {
        self.tensors.lock().map(|m| m.len()).unwrap_or(0)
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.tensors.lock() {
            for (_, t) in cache.drain() {
                unsafe { (self.free)(t.ptr) };
            }
        }
        if let Ok(s) = self.scratch.lock() {
            for p in [s.x, s.y, s.x16] {
                if !p.is_null() {
                    unsafe { (self.free)(p) };
                }
            }
        }
    }
}

trait StatusExt {
    /// CUDA/cuBLAS return 0 on success.
    fn failed(&self) -> bool;
}

impl StatusExt for i32 {
    fn failed(&self) -> bool {
        *self != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_cuda_abi() {
        // Guard against accidental edits of the ABI enums.
        assert_eq!(super::CUDA_MEMCPY_HOST_TO_DEVICE, 1);
        assert_eq!(super::CUBLAS_OP_T, 1);
        assert_eq!(super::CUDA_R_16F, 2);
        assert_eq!(super::CUBLAS_COMPUTE_32F, 68);
    }

    /// Every registered GEMV kernel must reproduce the CPU dequant+dot path.
    /// Skipped automatically on machines without a CUDA device.
    #[test]
    fn quant_kernels_match_cpu() {
        let Some(cu) = Cuda::load() else {
            return;
        };
        if !cu.ptx_ready {
            return;
        }
        let types = [
            quant::GGML_TYPE_F32,
            quant::GGML_TYPE_F16,
            quant::GGML_TYPE_Q4_0,
            quant::GGML_TYPE_Q8_0,
            quant::GGML_TYPE_Q4_K,
            quant::GGML_TYPE_Q5_K,
            quant::GGML_TYPE_Q6_K,
            quant::GGML_TYPE_Q8_K,
        ];
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for dtype in types {
            let cols = 512;
            let rows = 2048; // 1M values, above MIN_ELEMS
            let per_row = quant::nbytes(dtype, cols).unwrap();
            let ts = quant::type_size(dtype).unwrap();
            let mut data = vec![0u8; per_row * rows];
            for b in data.iter_mut() {
                *b = next() as u8;
            }
            // Random bytes make NaN/Inf f16 scales; overwrite the scale fields
            // with small finite values so both paths compute real numbers.
            let one = half::f16::from_f32(0.05).to_le_bytes();
            for blk in data.chunks_mut(ts) {
                match dtype {
                    quant::GGML_TYPE_F32 => blk[..4].copy_from_slice(&0.01f32.to_le_bytes()),
                    quant::GGML_TYPE_F16 => blk[..2].copy_from_slice(&one),
                    quant::GGML_TYPE_Q4_0 | quant::GGML_TYPE_Q8_0 => {
                        blk[..2].copy_from_slice(&one)
                    }
                    quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q5_K => {
                        blk[..2].copy_from_slice(&one);
                        blk[2..4].copy_from_slice(&one);
                    }
                    quant::GGML_TYPE_Q6_K => blk[208..210].copy_from_slice(&one),
                    quant::GGML_TYPE_Q8_K => blk[..4].copy_from_slice(&0.01f32.to_le_bytes()),
                    _ => {}
                }
            }
            let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.01).sin()).collect();
            let name = format!("test.{}", quant::type_name(dtype));
            let got = match cu.matvec(&name, rows, cols, dtype, &data, &x) {
                Some(y) => y,
                None => panic!("no kernel produced output for {}", quant::type_name(dtype)),
            };
            let mut worst = 0f32;
            for r in 0..4 {
                let mut w = vec![0f32; cols];
                quant::dequant(dtype, &data[r * per_row..(r + 1) * per_row], &mut w).unwrap();
                let want = crate::simd::dot(&w, &x);
                let rel = (want - got[r]).abs() / want.abs().max(1.0);
                if rel > 5e-3 {
                    eprintln!(
                        "{} row {r}: want {want} got {} diff {}",
                        quant::type_name(dtype),
                        got[r],
                        want - got[r]
                    );
                }
                worst = worst.max(rel);
            }
            assert!(
                worst < 5e-3,
                "{} kernel mismatch: worst rel {worst}",
                quant::type_name(dtype)
            );
        }
    }
}
