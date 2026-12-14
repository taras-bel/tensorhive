// opencl.rs — portable GPU backend via the OpenCL 1.2/2.0 runtime.
//
// This is the mobile-GPU path: Android phones expose OpenCL through
// /vendor/lib64/libOpenCL.so (Adreno) or the Mali blob, and the same code runs
// on desktop NVIDIA/Intel GPUs, so it can be tested without a phone attached.
// Weights are dequantized to f32 and kept in device buffers; each matvec is one
// workgroup per output row with a local-memory reduction (coalesced reads).

use crate::quant;
use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

type ClGetPlatformIDs =
    unsafe extern "C" fn(u32, *mut *mut c_void, *mut u32) -> i32;
type ClGetDeviceIDs =
    unsafe extern "C" fn(*mut c_void, u64, u32, *mut *mut c_void, *mut u32) -> i32;
type ClGetDeviceInfo =
    unsafe extern "C" fn(*mut c_void, u32, usize, *mut c_void, *mut usize) -> i32;
type ClCreateContext = unsafe extern "C" fn(
    *const isize,
    u32,
    *const *mut c_void,
    *const c_void,
    *mut c_void,
    *mut i32,
) -> *mut c_void;
type ClCreateCommandQueue =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut i32) -> *mut c_void;
type ClCreateBuffer =
    unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void, *mut i32) -> *mut c_void;
type ClEnqueueWriteBuffer = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u32,
    usize,
    usize,
    *const c_void,
    u32,
    *const *mut c_void,
    *mut *mut c_void,
) -> i32;
type ClEnqueueReadBuffer = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u32,
    usize,
    usize,
    *mut c_void,
    u32,
    *const *mut c_void,
    *mut *mut c_void,
) -> i32;
type ClCreateProgramWithSource =
    unsafe extern "C" fn(*mut c_void, u32, *const *const i8, *const usize, *mut i32) -> *mut c_void;
type ClBuildProgram = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const *mut c_void,
    *const i8,
    *const c_void,
    *mut c_void,
) -> i32;
type ClGetProgramBuildInfo =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, usize, *mut c_void, *mut usize) -> i32;
type ClCreateKernel =
    unsafe extern "C" fn(*mut c_void, *const i8, *mut i32) -> *mut c_void;
type ClSetKernelArg =
    unsafe extern "C" fn(*mut c_void, u32, usize, *const c_void) -> i32;
type ClEnqueueNDRangeKernel = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u32,
    *const usize,
    *const usize,
    *const usize,
    u32,
    *const *mut c_void,
    *mut *mut c_void,
) -> i32;
type ClFinish = unsafe extern "C" fn(*mut c_void) -> i32;
type ClReleaseMemObject = unsafe extern "C" fn(*mut c_void) -> i32;

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
const CL_TRUE: u32 = 1;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const MAX_ALLOC: u32 = 0x1010;

const KERNEL: &str = r#"
// y[row] = dot(W[row, :], x), one workgroup per row.
__kernel void matvec(__global const float* w,
                     __global const float* x,
                     __global float* y,
                     const int rows,
                     const int cols,
                     const int row0,
                     __local float* scratch) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int n = get_local_size(0);
    if (row >= rows) return;
    __global const float* rp = w + (long)(row0 + row) * cols;
    float acc = 0.0f;
    for (int i = lid; i < cols; i += n) {
        acc += rp[i] * x[i];
    }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = scratch[0];
}
"#;

struct DevTensor {
    mem: *mut c_void,
    rows: usize,
    cols: usize,
}

struct Scratch {
    x: *mut c_void,
    y: *mut c_void,
    cap_x: usize,
    cap_y: usize,
}

pub struct OpenCl {
    _lib: Library,
    context: *mut c_void,
    queue: *mut c_void,
    kernel: *mut c_void,
    release_mem: ClReleaseMemObject,
    tensors: Mutex<HashMap<String, DevTensor>>,
    scratch: Mutex<Scratch>,
    budget: usize,
    used: AtomicUsize,
    pub device_name: String,
    pub total_mb: usize,
}

unsafe impl Send for OpenCl {}
unsafe impl Sync for OpenCl {}

fn ocl_dirs() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("TENSORHIVE_OPENCL_DIR") {
        v.push(p);
    }
    v
}

fn load_ocl() -> Option<Library> {
    let names: &[&str] = if cfg!(windows) {
        &["OpenCL.dll"]
    } else if cfg!(target_os = "android") {
        // Vendor blobs: absolute paths first, the NDK ships no OpenCL loader.
        &[
            "/vendor/lib64/libOpenCL.so",
            "/vendor/lib/libOpenCL.so",
            "/system/vendor/lib64/libOpenCL.so",
            "/system/lib64/libOpenCL.so",
            "/system/vendor/lib/libOpenCL.so",
            "/system/lib/libOpenCL.so",
            "libOpenCL.so",
        ]
    } else if cfg!(target_os = "macos") || cfg!(target_os = "ios") {
        &["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
    } else {
        &["libOpenCL.so.1", "libOpenCL.so"]
    };
    for dir in ocl_dirs() {
        for name in names {
            let full = format!("{dir}{}{name}", std::path::MAIN_SEPARATOR);
            if let Ok(lib) = unsafe { Library::new(&full) } {
                return Some(lib);
            }
        }
    }
    for name in names {
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

impl OpenCl {
    pub fn load() -> Option<Self> {
        Self::load_with(0.55)
    }

    /// ram_share caps how much of the device memory the weight cache uses.
    pub fn load_with(vram_share: f32) -> Option<Self> {
        if std::env::var("TENSORHIVE_OPENCL").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let lib = load_ocl()?;
        unsafe {
            let get_platforms: ClGetPlatformIDs = *lib.get(b"clGetPlatformIDs\0").ok()?;
            let get_devices: ClGetDeviceIDs = *lib.get(b"clGetDeviceIDs\0").ok()?;
            let get_info: ClGetDeviceInfo = *lib.get(b"clGetDeviceInfo\0").ok()?;
            let create_context: ClCreateContext = *lib.get(b"clCreateContext\0").ok()?;
            let create_queue: ClCreateCommandQueue =
                *lib.get(b"clCreateCommandQueue\0").ok()?;
            let write_buffer: ClEnqueueWriteBuffer =
                *lib.get(b"clEnqueueWriteBuffer\0").ok()?;
            let read_buffer: ClEnqueueReadBuffer = *lib.get(b"clEnqueueReadBuffer\0").ok()?;
            let create_program: ClCreateProgramWithSource =
                *lib.get(b"clCreateProgramWithSource\0").ok()?;
            let build: ClBuildProgram = *lib.get(b"clBuildProgram\0").ok()?;
            let build_info: ClGetProgramBuildInfo =
                *lib.get(b"clGetProgramBuildInfo\0").ok()?;
            let create_kernel: ClCreateKernel = *lib.get(b"clCreateKernel\0").ok()?;
            let set_arg: ClSetKernelArg = *lib.get(b"clSetKernelArg\0").ok()?;
            let enqueue: ClEnqueueNDRangeKernel =
                *lib.get(b"clEnqueueNDRangeKernel\0").ok()?;
            let finish: ClFinish = *lib.get(b"clFinish\0").ok()?;
            let release_mem: ClReleaseMemObject = *lib.get(b"clReleaseMemObject\0").ok()?;

            let mut nplat = 0u32;
            if get_platforms(0, std::ptr::null_mut(), &mut nplat) != 0 || nplat == 0 {
                return None;
            }
            let mut plats = vec![std::ptr::null_mut(); nplat as usize];
            if get_platforms(nplat, plats.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return None;
            }
            let mut device: *mut c_void = std::ptr::null_mut();
            for p in plats {
                let mut nd = 0u32;
                if get_devices(p, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut nd) == 0
                    && nd > 0
                {
                    let mut dev = vec![std::ptr::null_mut(); nd as usize];
                    if get_devices(p, CL_DEVICE_TYPE_GPU, nd, dev.as_mut_ptr(), &mut nd) == 0
                        && nd > 0
                    {
                        device = dev[0];
                        break;
                    }
                }
            }
            if device.is_null() {
                return None;
            }
            let mut name_buf = [0i8; 256];
            let mut got = 0usize;
            let _ = get_info(
                device,
                CL_DEVICE_NAME,
                name_buf.len(),
                name_buf.as_mut_ptr() as *mut c_void,
                &mut got,
            );
            let device_name = {
                let bytes: Vec<u8> = name_buf
                    .iter()
                    .take_while(|c| **c != 0)
                    .map(|c| *c as u8)
                    .collect();
                String::from_utf8_lossy(&bytes).to_string()
            };
            let mut global_mem = 0u64;
            let _ = get_info(
                device,
                CL_DEVICE_GLOBAL_MEM_SIZE,
                std::mem::size_of::<u64>(),
                &mut global_mem as *mut u64 as *mut c_void,
                &mut got,
            );
            let mut max_alloc = 0u64;
            let _ = get_info(
                device,
                MAX_ALLOC,
                std::mem::size_of::<u64>(),
                &mut max_alloc as *mut u64 as *mut c_void,
                &mut got,
            );
            let mut err = 0i32;
            let ctx = create_context(
                std::ptr::null(),
                1,
                &device,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut err,
            );
            if err != 0 || ctx.is_null() {
                return None;
            }
            let queue = create_queue(ctx, device, 0, &mut err);
            if err != 0 || queue.is_null() {
                return None;
            }
            let src_ptr = KERNEL.as_ptr() as *const i8;
            let src_len = KERNEL.len();
            let program = create_program(ctx, 1, &src_ptr, &src_len, &mut err);
            if err != 0 || program.is_null() {
                return None;
            }
            if build(
                program,
                1,
                &device,
                b"-cl-fast-relaxed-math\0".as_ptr() as *const i8,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) != 0
            {
                let mut log = vec![0u8; 4096];
                let mut log_len = 0usize;
                let _ = build_info(
                    program,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    log.len(),
                    log.as_mut_ptr() as *mut c_void,
                    &mut log_len,
                );
                let msg = String::from_utf8_lossy(&log[..log_len.min(log.len())]).to_string();
                eprintln!("[!] OpenCL kernel build failed: {msg}");
                return None;
            }
            let kernel = create_kernel(program, b"matvec\0".as_ptr() as *const i8, &mut err);
            if err != 0 || kernel.is_null() {
                return None;
            }
            let _ = (write_buffer, read_buffer, set_arg, enqueue, finish, release_mem);
            let budget = {
                let by_mem = (global_mem as f64 * vram_share.clamp(0.1, 0.99) as f64) as usize;
                let by_alloc = if max_alloc > 0 {
                    max_alloc as usize
                } else {
                    usize::MAX
                };
                by_mem.min(by_alloc)
            };
            Some(Self {
                _lib: lib,
                context: ctx,
                queue,
                kernel,
                release_mem,
                tensors: Mutex::new(HashMap::new()),
                scratch: Mutex::new(Scratch {
                    x: std::ptr::null_mut(),
                    y: std::ptr::null_mut(),
                    cap_x: 0,
                    cap_y: 0,
                }),
                budget,
                used: AtomicUsize::new(0),
                device_name,
                total_mb: global_mem as usize / 1048576,
            })
        }
    }

    fn write(&self, mem: *mut c_void, data: &[u8], len: usize) -> bool {
        // SAFETY: `mem` was created with at least `len` bytes.
        unsafe {
            let f: Symbol<ClEnqueueWriteBuffer> = match self.symbol(b"clEnqueueWriteBuffer\0") {
                Ok(s) => s,
                Err(_) => return false,
            };
            f(
                self.queue,
                mem,
                CL_TRUE,
                0,
                len,
                data.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    fn read(&self, mem: *mut c_void, out: &mut [u8], len: usize) -> bool {
        unsafe {
            let f: Symbol<ClEnqueueReadBuffer> = match self.symbol(b"clEnqueueReadBuffer\0") {
                Ok(s) => s,
                Err(_) => return false,
            };
            let err = f(
                self.queue,
                mem,
                CL_TRUE,
                0,
                len,
                out.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            err == 0
        }
    }

    fn symbol<T>(&self, name: &[u8]) -> Result<Symbol<'_, T>, libloading::Error> {
        unsafe { self._lib.get::<T>(name) }
    }

    fn kernel_call(&self) -> Option<(Symbol<'_, ClSetKernelArg>, Symbol<'_, ClEnqueueNDRangeKernel>, Symbol<'_, ClFinish>, Symbol<'_, ClCreateBuffer>, Symbol<'_, ClReleaseMemObject>)> {
        unsafe {
            Some((
                self._lib.get(b"clSetKernelArg\0").ok()?,
                self._lib.get(b"clEnqueueNDRangeKernel\0").ok()?,
                self._lib.get(b"clFinish\0").ok()?,
                self._lib.get(b"clCreateBuffer\0").ok()?,
                self._lib.get(b"clReleaseMemObject\0").ok()?,
            ))
        }
    }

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

    /// Compute rows start..start+count of y = W x on the device.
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
        if rows.checked_mul(cols)? < (1 << 20) || x.len() != cols {
            return None;
        }
        if count == 0 || start.checked_add(count)? > rows {
            return None;
        }
        let (set_arg, enqueue, finish, create_buffer, release) = self.kernel_call()?;
        let mut cache = self.tensors.lock().ok()?;
        if !cache.contains_key(name) {
            let n = rows.checked_mul(cols)?;
            let need = n.checked_mul(4)?;
            let cur = self.used.load(Ordering::Relaxed);
            if cur + need > self.budget {
                return None;
            }
            let mut host = vec![0f32; n];
            if quant::dequant_par(dtype, bytes, &mut host).is_err() {
                return None;
            }
            let mut err = 0i32;
            let mem = unsafe {
                create_buffer(
                    self.context,
                    CL_MEM_READ_ONLY,
                    need,
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if err != 0 || mem.is_null() {
                return None;
            }
            if !self.write(mem, bytemuck_cast(&host), need) {
                unsafe { release(mem) };
                return None;
            }
            self.used.fetch_add(need, Ordering::Relaxed);
            cache.insert(name.to_string(), DevTensor { mem, rows, cols });
        }
        let w = cache.get(name)?;
        if w.rows != rows || w.cols != cols {
            return None;
        }
        let mut s = self.scratch.lock().ok()?;
        if s.cap_x < cols {
            if !s.x.is_null() {
                unsafe { release(s.x) };
            }
            let mut err = 0i32;
            s.x = unsafe {
                create_buffer(
                    self.context,
                    CL_MEM_READ_ONLY,
                    cols * 4,
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if err != 0 || s.x.is_null() {
                s.cap_x = 0;
                return None;
            }
            s.cap_x = cols;
        }
        if s.cap_y < rows {
            if !s.y.is_null() {
                unsafe { release(s.y) };
            }
            let mut err = 0i32;
            s.y = unsafe {
                create_buffer(
                    self.context,
                    CL_MEM_WRITE_ONLY,
                    rows * 4,
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if err != 0 || s.y.is_null() {
                s.cap_y = 0;
                return None;
            }
            s.cap_y = rows;
        }
        let xbytes = bytemuck_cast(x);
        if !self.write(s.x, xbytes, cols * 4) {
            return None;
        }
        unsafe {
            if set_arg(self.kernel, 0, std::mem::size_of::<*mut c_void>(), &w.mem as *const _ as *const c_void) != 0
                || set_arg(self.kernel, 1, std::mem::size_of::<*mut c_void>(), &s.x as *const _ as *const c_void) != 0
                || set_arg(self.kernel, 2, std::mem::size_of::<*mut c_void>(), &s.y as *const _ as *const c_void) != 0
            {
                return None;
            }
        }
        let rows_i = count as i32;
        let cols_i = cols as i32;
        let row0_i = start as i32;
        unsafe {
            if set_arg(self.kernel, 3, std::mem::size_of::<i32>(), &rows_i as *const _ as *const c_void) != 0
                || set_arg(self.kernel, 4, std::mem::size_of::<i32>(), &cols_i as *const _ as *const c_void) != 0
                || set_arg(self.kernel, 5, std::mem::size_of::<i32>(), &row0_i as *const _ as *const c_void) != 0
            {
                return None;
            }
        }
        let local = 64usize;
        unsafe {
            if set_arg(
                self.kernel,
                6,
                local * 4,
                std::ptr::null(),
            ) != 0
            {
                return None;
            }
        }
        let global = [count * local];
        let local_sz = [local];
        let err = unsafe {
            enqueue(
                self.queue,
                self.kernel,
                1,
                std::ptr::null(),
                global.as_ptr(),
                local_sz.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if err != 0 {
            return None;
        }
        if unsafe { finish(self.queue) } != 0 {
            return None;
        }
        let mut out = vec![0f32; count];
        if !self.read(s.y, bytemuck_cast_mut(&mut out), count * 4) {
            return None;
        }
        Some(out)
    }

    pub fn vram_mb(&self) -> (usize, usize) {
        (
            self.used.load(Ordering::Relaxed) / 1048576,
            self.budget / 1048576,
        )
    }
}

impl Drop for OpenCl {
    fn drop(&mut self) {
        if let Ok(mut cache) = self.tensors.lock() {
            for (_, t) in cache.drain() {
                unsafe { (self.release_mem)(t.mem) };
            }
        }
        if let Ok(s) = self.scratch.lock() {
            if !s.x.is_null() {
                unsafe { (self.release_mem)(s.x) };
            }
            if !s.y.is_null() {
                unsafe { (self.release_mem)(s.y) };
            }
        }
    }
}

fn bytemuck_cast(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and the slice is immutable.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn bytemuck_cast_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 has no padding and the borrow is exclusive.
    unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v))
    }
}

#[allow(dead_code)]
fn _unused(_: ClCreateContext, _: ClGetDeviceInfo, _: ClCreateCommandQueue, _: ClGetPlatformIDs) {}
