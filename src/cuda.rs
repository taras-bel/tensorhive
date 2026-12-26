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
pub type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
type CudaSetDeviceFlags = unsafe extern "C" fn(i32) -> i32;
type CudaHostRegister = unsafe extern "C" fn(*mut c_void, usize, u32) -> i32;
type CudaHostGetDevicePointer = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u32) -> i32;
type CudaStreamWaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> i32;
type CudaEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CudaHostUnregister = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamQuery = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
type CudaFreeHost = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type CudaDeviceSynchronize = unsafe extern "C" fn() -> i32;
type CudaGetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;

type CublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasSetStream = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CublasGemmStridedBatchedEx = unsafe extern "C" fn(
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
    i64,
    *const c_void,
    i32,
    i32,
    i64,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i64,
    i32,
    i32,
    i32,
) -> i32;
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

type CuStreamCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CuStreamBeginCapture = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type CuStreamEndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type CuGraphInstantiate = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32;
type CuGraphInstantiateV2 =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut *mut c_void, *mut i8, usize) -> i32;
type CuGraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuGraphExecDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventCreate = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type CuEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CuEventElapsed = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32;
type CuEventDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CuEventQuery = unsafe extern "C" fn(*mut c_void) -> i32;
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
type CuFuncSetAttribute = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;

const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_OP_N: i32 = 0;
const CUDA_R_32F: i32 = 0;
const CUDA_R_16F: i32 = 2;
const CUDA_R_16BF: i32 = 14;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_GEMM_DEFAULT: i32 = -1;

/// Tensors smaller than this stay on the CPU: the host/device round trip and
/// the launch cost more than the row dot product itself.
const MIN_ELEMS: usize = 1 << 20;

pub static ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AC_CONV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AC_QK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AC_SOFTMAX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AC_PV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ELEM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CONV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CONV_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GEMM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GEMM_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));
// Baseline-arch build (compute_61): everything except the sm_80 int8
// tensor-core GEMM. Loaded instead of PTX on pre-Ampere devices where the
// compute_80 PTX cannot JIT.
const BASE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels-base.ptx"));
/// Arch floor the base module was actually compiled at (build-time cascade
/// winner, e.g. 61 on CUDA 12, 75 on CUDA 13; 999 when unavailable).
fn base_arch() -> i32 {
    include_str!(concat!(env!("OUT_DIR"), "/base_arch.txt"))
        .trim().parse().unwrap_or(999)
}

/// Lowest PTX arch (as a compute-capability integer, e.g. 75 for sm_75) the
/// embedded base module was compiled for — the hardware floor of this binary.
pub fn build_base_arch() -> i32 {
    base_arch()
}

/// Git short SHA of the build commit ("unknown" for tarball builds), exported
/// by build.rs — release verification matches it against the tag.
pub fn build_git_sha() -> &'static str {
    env!("TENSORHIVE_GIT_SHA")
}

/// SHA-256 of the kernels-manifest.txt embedded at build time — the freshness
/// contract of the vendored/compiled PTX (see build.rs). Two binaries with
/// different manifests embed kernels compiled from different CUDA sources.
pub fn build_ptx_manifest_sha256() -> &'static str {
    env!("TENSORHIVE_PTX_MANIFEST_SHA256")
}
const MMQ_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mmq.ptx"));

// Mangled names of the slim q2_K MMQ instantiations (see src/cuda/mmq-slim.cu;
// deterministic for the pinned nvcc — lookup failure degrades to dp4a).
const MMQ_NAME_J8: &[u8] = b"_Z9mul_mat_qIL9ggml_type10ELi8ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ_NAME_J16: &[u8] = b"_Z9mul_mat_qIL9ggml_type10ELi16ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ_NAME_J32: &[u8] = b"_Z9mul_mat_qIL9ggml_type10ELi32ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ_NAME_QUANT: &[u8] = b"quantize_mmq_d2s6\0";
// q3_K instantiation (ggml_type11) — the MoE down-projection dtype; the
// activation scale layout differs (D4 floats), hence the second quantize kernel.
const MMQ3_NAME_J8: &[u8] = b"_Z9mul_mat_qIL9ggml_type11ELi8ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ3_NAME_J16: &[u8] = b"_Z9mul_mat_qIL9ggml_type11ELi16ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ3_NAME_J32: &[u8] = b"_Z9mul_mat_qIL9ggml_type11ELi32ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ_NAME_QUANT_D4: &[u8] = b"quantize_mmq_d4\0";
// q5_K instantiation (ggml_type13) — dense attention-output projection.
const MMQ5_NAME_J8: &[u8] = b"_Z9mul_mat_qIL9ggml_type13ELi8ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ5_NAME_J16: &[u8] = b"_Z9mul_mat_qIL9ggml_type13ELi16ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ5_NAME_J32: &[u8] = b"_Z9mul_mat_qIL9ggml_type13ELi32ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ_NAME_QUANT_DS4: &[u8] = b"quantize_mmq_ds4\0";
// q4_K instantiation (ggml_type12) — Muse Glimmer transformer projections.
const MMQ4_NAME_J8: &[u8] = b"_Z9mul_mat_qIL9ggml_type12ELi8ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ4_NAME_J16: &[u8] = b"_Z9mul_mat_qIL9ggml_type12ELi16ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ4_NAME_J32: &[u8] = b"_Z9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
// q8_0 instantiation (ggml_type8) — dense attn_k/attn_v projections.
const MMQ8_NAME_J8: &[u8] = b"_Z9mul_mat_qIL9ggml_type8ELi8ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ8_NAME_J16: &[u8] = b"_Z9mul_mat_qIL9ggml_type8ELi16ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";
const MMQ8_NAME_J32: &[u8] = b"_Z9mul_mat_qIL9ggml_type8ELi32ELb0EL9ggml_prec30ELb0ELb1EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_\0";

// init_fastdiv_values from llama.cpp common-fastdiv.cuh — exact replication.
fn mmq_fastdiv(d: u32) -> [u32; 3] {
    assert!(d != 0);
    let mut l = 0u32;
    while l < 32 && (1u32 << l) < d {
        l += 1;
    }
    let mp = (((1u64 << 32) * ((1u64 << l) - d as u64) / d as u64) + 1) as u32;
    [mp, l, d]
}

/// Debug switches are read once: std::env::var takes a lock and scans the
/// process environment, which is far too expensive on every kernel launch.
fn dbg_flag(name: &str) -> bool {
    use std::sync::OnceLock;
    static DEBUG: OnceLock<bool> = OnceLock::new();
    static TIME: OnceLock<bool> = OnceLock::new();
    static CHECK: OnceLock<bool> = OnceLock::new();
    match name {
        "TENSORHIVE_GPU_DEBUG" => *DEBUG.get_or_init(|| std::env::var(name).is_ok()),
        "TENSORHIVE_GPU_TIME" => *TIME.get_or_init(|| std::env::var(name).is_ok()),
        _ => *CHECK.get_or_init(|| std::env::var(name).is_ok()),
    }
}

/// Whether TENSORHIVE_GPU_DEBUG is set (cached).
pub fn debug_enabled() -> bool {
    dbg_flag("TENSORHIVE_GPU_DEBUG")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Quant,
    F16,
}

#[derive(Clone, Copy)]
struct DevTensor {
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    kind: Kind,
    row_bytes: usize,
    nblocks: usize,
}

#[derive(Clone, Copy)]
struct Q8Tensor {
    w: *mut c_void,
    s: *mut c_void,
    rows: usize,
    cols: usize,
}

struct Scratch {
    x: *mut c_void,
    y: *mut c_void,
    x16: *mut c_void,
    q8: *mut c_void,
    q8d: *mut c_void,
    q8s: *mut c_void,
    bq8: *mut c_void,
    bf16: *mut c_void,
    cap_bf16: usize,
    aq16: *mut c_void,
    ak16: *mut c_void,
    av16: *mut c_void,
    cap_a16: usize,
    bq8d: *mut c_void,
    /// Byte capacity of `bq8d` (the number of scales grows with batch*cols).
    cap_bq_d: usize,
    cap_bq: usize,
    cap_x: usize,
    cap_y: usize,
    hx: *mut c_void,
    hy: *mut c_void,
    cap_hx: usize,
    cap_hy: usize,
    mmq_yq: *mut c_void,
    cap_mmq_yq: usize,
}

pub struct Cuda {
    _cudart_lib: Library,
    _cublas_lib: Option<Library>,
    _cuda_lib: Option<Library>,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
    memcpy_async: Option<CudaMemcpyAsync>,
    stream_query: Option<CudaStreamQuery>,
    host_register: Option<CudaHostRegister>,
    host_get_device_pointer: Option<CudaHostGetDevicePointer>,
    host_unregister: Option<CudaHostUnregister>,
    stream_wait_event: Option<CudaStreamWaitEvent>,
    event_record_rt: Option<CudaEventRecord>,
    host_alloc: Option<CudaHostAlloc>,
    free_host: Option<CudaFreeHost>,
    stream_sync: Option<CudaStreamSynchronize>,
    mem_get_info: CudaMemGetInfo,
    sync: CudaDeviceSynchronize,
    gemm: Option<CublasGemmEx>,
    gemm_batched: Option<CublasGemmStridedBatchedEx>,
    handle: *mut c_void,
    cu_launch: Option<CuLaunchKernel>,
    /// Every kernel goes to this stream so a decode step can be captured into
    /// a CUDA graph (capture is illegal on the legacy default stream).
    stream: *mut c_void,
    /// Upload-only stream: expert-weight DMA copies overlap the compute
    /// stream when synchronized with events, instead of serializing behind
    /// every kernel.
    copy_stream: *mut c_void,
    begin_capture: Option<CuStreamBeginCapture>,
    end_capture: Option<CuStreamEndCapture>,
    get_capture_info: Option<unsafe extern "C" fn(*mut c_void, *mut i32, *mut u64, *mut *mut c_void, *mut *mut c_void, *mut usize) -> i32>,
    evt_create: Option<CuEventCreate>,
    evt_record: Option<CuEventRecord>,
    evt_elapsed: Option<CuEventElapsed>,
    evt_destroy: Option<CuEventDestroy>
    ,evt_query: Option<CuEventQuery>,
    graph_instantiate: Option<CuGraphInstantiate>,
    graph_instantiate_v2: Option<CuGraphInstantiateV2>,
    graph_launch: Option<CuGraphLaunch>,
    graph_exec_destroy: Option<CuGraphExecDestroy>,
    stream_write_value32: Option<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>,
    stream_wait_value32: Option<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>,
    /// Executable graphs handed out to engines, freed with the device.
    graph_execs: Mutex<Vec<*mut c_void>>,
    /// Bumped whenever a cached weight buffer is added or replaced. A captured
    /// graph bakes in weight pointers, so it is only valid for one generation.
    weight_gen: std::sync::atomic::AtomicU64,
    #[allow(dead_code)]
    module: *mut c_void,
    kernels: HashMap<&'static str, *mut c_void>,
    #[allow(dead_code)]
    mmq_module: *mut c_void,
    mmq_j8: *mut c_void,
    mmq_j16: *mut c_void,
    mmq_j32: *mut c_void,
    mmq_quant: *mut c_void,
    mmq3_j8: *mut c_void,
    mmq3_j16: *mut c_void,
    mmq3_j32: *mut c_void,
    mmq_quant_d4: *mut c_void,
    mmq4_j8: *mut c_void,
    mmq4_j16: *mut c_void,
    mmq4_j32: *mut c_void,
    mmq5_j8: *mut c_void,
    mmq5_j16: *mut c_void,
    mmq5_j32: *mut c_void,
    mmq_quant_ds4: *mut c_void,
    mmq8_j8: *mut c_void,
    mmq8_j16: *mut c_void,
    mmq8_j32: *mut c_void,
    total_vram: usize,
    budget: usize,
    used: std::sync::Arc<AtomicUsize>,
    /// Highest value `used` ever reached; transient allocations (dequant
    /// source + destination, scratch growth) only show up here.
    highwater: std::sync::Arc<AtomicUsize>,
    tensors: Mutex<HashMap<String, DevTensor>>,
    /// f16 copies for tensor-core prefill, kept apart from the quantized
    /// cache so a prefill does not evict the weights decode needs.
    tensors_f16: Mutex<HashMap<String, DevTensor>>,
    /// Int8 weights (one f32 scale per 32 values) for tensor-core prefill.
    tensors_q8: Mutex<HashMap<String, Q8Tensor>>,
    scratch: Mutex<Scratch>,
    pub device_count: i32,
    /// Compute capability of device 0 as reported by the driver (0 when the
    /// attribute query failed) — preflight prints it for support verdicts.
    pub cc_major: i32,
    pub cc_minor: i32,
    pub ptx_ready: bool,
    /// Required kernels the loaded PTX module does not export. Empty when the
    /// module is fully populated; the reason `ptx_ready` is false otherwise.
    missing_kernels: Vec<&'static str>,
    /// Recycled pinned-staging pipelines for bulk uploads; checked out per
    /// upload and returned, so neither preload threads nor the lazy device
    /// path pay cudaHostAlloc per tensor.
    staged_pool: Mutex<Vec<StagedUpload>>,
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

/// Directory of the running executable — release bundles ship the CUDA
/// runtime flat next to the binary. Windows finds those through the
/// application-directory DLL search order automatically; linux dlopen with a
/// bare soname never looks beside the binary (no RPATH in a dlopen), so the
/// $ORIGIN-equivalent directory must be tried explicitly, and FIRST — the
/// bundled bits are the exact ones the release was verified against.
fn exe_dir() -> Option<String> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(|p| p.to_string_lossy().to_string())
}

fn load_cudart() -> Option<Library> {
    let names: &[&str] = if cfg!(windows) {
        &["cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"]
    } else {
        &["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    };
    if let Some(dir) = exe_dir() {
        if let Some(l) = open_lib(&dir, names) {
            return Some(l);
        }
    }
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
    if let Some(dir) = exe_dir() {
        if let Some(l) = open_lib(&dir, names) {
            return Some(l);
        }
    }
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

/// Kernels that use the split-K block mapping (one block per row).
pub static MV_UPL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MV_LCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MV_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MV_DNL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MV_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn is_splitk(kname: &str) -> bool {
    matches!(
        kname,
        "gemv_q4_0"
            | "gemv_q4_1"
            | "gemv_q5_0"
            | "gemv_q5_1"
            | "gemv_q8_0"
            | "gemv_q8_k"
            | "gemv_q4_k"
            | "gemv_q5_k"
            | "gemv_q6_k"
            | "gemv_tq1_0_splitk"
    )
}

/// dp4a kernels that take a pre-quantized Q8 activation.
fn kernel_name_q8(dtype: u32) -> Option<(&'static str, usize)> {
    use quant::*;
    Some(match dtype {
        GGML_TYPE_Q8_0 => ("gemv_q8_0_q8", 34),
        GGML_TYPE_Q2_K => ("gemv_q2_k_q8v2", 84),
        GGML_TYPE_Q3_K => ("gemv_q3_k_q8v2", 110),
        GGML_TYPE_Q5_K => ("gemv_q5_k_q8v2", 176),
        GGML_TYPE_Q4_K => ("gemv_q4_k_q8", 144),
        GGML_TYPE_Q6_K => ("gemv_q6_k_q8", 210),
        _ => return None,
    })
}

fn kernel_name_batch(dtype: u32) -> Option<(&'static str, usize)> {
    use quant::*;
    Some(match dtype {
        GGML_TYPE_Q8_0 => ("gemv_q8_0_batch", 34),
        GGML_TYPE_Q4_K => ("gemv_q4_k_batch", 144),
        GGML_TYPE_Q6_K => ("gemv_q6_k_batch", 210),
        GGML_TYPE_Q2_K => ("gemv_q2_k_batchv3", 84),
        GGML_TYPE_Q3_K => ("gemv_q3_k_batchv3", 110),
        GGML_TYPE_Q5_K => ("gemv_q5_k_batchv3", 176),
        _ => return None,
    })
}

static CUDA_CAPTURING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// True when a gemv kernel exists for this dtype — the filter warmup uses
/// to decide which weights are worth preloading into the device cache.
pub fn gemv_kernel_supported(dtype: u32) -> bool {
    kernel_name(dtype).is_some()
}

fn kernel_name(dtype: u32) -> Option<(&'static str, usize)> {
    use quant::*;
    Some(match dtype {
        GGML_TYPE_F32 => ("gemv_f32", 4),
        GGML_TYPE_F16 => ("gemv_f16", 2),
        GGML_TYPE_Q4_0 => ("gemv_q4_0", 18),
        GGML_TYPE_Q4_1 => ("gemv_q4_1", 20),
        GGML_TYPE_Q5_0 => ("gemv_q5_0", 22),
        GGML_TYPE_Q5_1 => ("gemv_q5_1", 24),
        GGML_TYPE_Q8_0 => ("gemv_q8_0", 34),
        GGML_TYPE_Q2_K => ("gemv_q2_k", 84),
        GGML_TYPE_Q3_K => ("gemv_q3_k", 110),
        GGML_TYPE_Q4_K => ("gemv_q4_k", 144),
        GGML_TYPE_Q5_K => ("gemv_q5_k", 176),
        GGML_TYPE_Q6_K => ("gemv_q6_k", 210),
        GGML_TYPE_Q8_K => ("gemv_q8_k", 292),
        GGML_TYPE_TQ1_0 => if std::env::var_os("TENSORHIVE_TQ_RB1").is_some() { ("gemv_tq1_0_splitk", 54) } else { ("gemv_tq1_0_splitk_rb2", 54) },
        _ => return None,
    })
}

/// Double-buffered pinned staging for bulk weight uploads: a private copy
/// stream, two pinned slots and completion events. One per thread — not
/// thread-safe. Released by `staged_destroy`.
pub struct StagedUpload {
    stream: *mut c_void,
    slots: [*mut c_void; 2],
    evts: [*mut c_void; 2],
    chunk: usize,
}

impl Cuda {
    /// Try to bring up CUDA. Returns None when there is no usable driver/GPU.
    pub fn load() -> Option<Self> {
        Self::load_with(0.82)
    }

    /// Load CUDA with the kernel-readiness gate applied (see `require_ready`):
    /// - Ok(Some) — device fully usable, every required kernel resolved;
    /// - Ok(None) — no device or kernels unusable, diagnostics already printed;
    /// - Err — `TENSORHIVE_GPU_STRICT` is set and the device failed the gate.
    ///
    /// `tag` is the engine name used in log lines (e.g. "qwen4exp"). Every
    /// model loader must enter the device through this gate rather than bare
    /// `Cuda::load()`: a present GPU with a half-populated kernel table is
    /// worse than no GPU, because it fails silently mid-forward.
    pub fn load_gated(tag: &str) -> Result<Option<Self>, String> {
        match Self::load() {
            Some(cu) => match cu.require_ready() {
                Ok(()) => {
                    eprintln!("[{tag}] CUDA dense offload enabled");
                    Ok(Some(cu))
                }
                Err(reason) => {
                    if crate::envcfg::env_bool("TENSORHIVE_GPU_STRICT", false) {
                        Err(format!(
                            "CUDA device path rejected (TENSORHIVE_GPU_STRICT): {reason}"
                        ))
                    } else {
                        eprintln!(
                            "[{tag}] CUDA device kernels unusable — CPU-only execution: {reason}"
                        );
                        Ok(None)
                    }
                }
            },
            None => {
                eprintln!("[{tag}] CUDA unavailable — CPU-only execution");
                Ok(None)
            }
        }
    }

    /// `vram_share` is the fraction of the free device memory the weight
    /// cache may reserve; the rest stays free for the display and other apps.
    pub fn load_with(vram_share: f32) -> Option<Self> {
        if std::env::var("TENSORHIVE_CUDA").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let cudart_lib = load_cudart()?;
        // cuBLAS is optional: it accelerates batched prefill GEMM/attention,
        // but the decode path is fully covered by the custom kernels. Shipping
        // without the (huge) cublasLt redistributable must not kill CUDA.
        let cublas_lib = load_cublas();
        if cublas_lib.is_none() {
            eprintln!("[cuda] cublas not found — batched-GEMM acceleration off, decode unaffected");
        }
        // SAFETY: symbol names and signatures are fixed by the CUDA runtime ABI.
        unsafe {
            let malloc: CudaMalloc = *cudart_lib.get(b"cudaMalloc\0").ok()?;
            let free: CudaFree = *cudart_lib.get(b"cudaFree\0").ok()?;
            let memcpy: CudaMemcpy = *cudart_lib.get(b"cudaMemcpy\0").ok()?;
            let memcpy_async: Option<CudaMemcpyAsync> =
                cudart_lib.get(b"cudaMemcpyAsync\0").ok().map(|s| *s);
            // Latency-critical on WDDM: interrupt-driven sync waits cost
            // hundreds of microseconds per wake; spinning returns within
            // microseconds of GPU completion. Must be set before the context
            // is created - this is the runtime-init entry point.
            if let Ok(f) = cudart_lib.get(b"cudaSetDeviceFlags\0") {
                let set_flags: CudaSetDeviceFlags = *f;
                // cudaDeviceScheduleSpin|cudaDeviceMapHost = 1|8. MapHost is
                // required for zero-copy expert-slab access even when spin is
                // disabled for an experiment.
                let flags = if std::env::var("TENSORHIVE_CUDA_NOSPIN").is_err() { 9 } else { 8 };
                let rc = set_flags(flags);
                if std::env::var("TENSORHIVE_DEBUG_CUDA").is_ok() {
                    eprintln!("[cuda] SetDeviceFlags({flags}) rc={rc}");
                }
            }
            let stream_query: Option<CudaStreamQuery> =
                cudart_lib.get(b"cudaStreamQuery\0").ok().map(|s| *s);
            let host_register: Option<CudaHostRegister> =
                cudart_lib.get(b"cudaHostRegister\0").ok().map(|s| *s);
            let host_get_device_pointer: Option<CudaHostGetDevicePointer> =
                cudart_lib.get(b"cudaHostGetDevicePointer\0").ok().map(|s| *s);
            let host_unregister: Option<CudaHostUnregister> =
                cudart_lib.get(b"cudaHostUnregister\0").ok().map(|s| *s);
            let stream_wait_event: Option<CudaStreamWaitEvent> =
                cudart_lib.get(b"cudaStreamWaitEvent\0").ok().map(|s| *s);
            let event_record_rt: Option<CudaEventRecord> =
                cudart_lib.get(b"cudaEventRecord\0").ok().map(|s| *s);
            let host_alloc: Option<CudaHostAlloc> =
                cudart_lib.get(b"cudaHostAlloc\0").ok().map(|s| *s);
            let free_host: Option<CudaFreeHost> =
                cudart_lib.get(b"cudaFreeHost\0").ok().map(|s| *s);
            let stream_sync: Option<CudaStreamSynchronize> =
                cudart_lib.get(b"cudaStreamSynchronize\0").ok().map(|s| *s);
            let mem_get_info: CudaMemGetInfo = *cudart_lib.get(b"cudaMemGetInfo\0").ok()?;
            let sync: CudaDeviceSynchronize = *cudart_lib.get(b"cudaDeviceSynchronize\0").ok()?;
            let get_count: CudaGetDeviceCount = *cudart_lib.get(b"cudaGetDeviceCount\0").ok()?;
            let create: Option<CublasCreate> = cublas_lib.as_ref()
                .and_then(|l| l.get::<CublasCreate>(b"cublasCreate_v2\0").ok().map(|s| *s));
            let set_stream: Option<CublasSetStream> = cublas_lib.as_ref()
                .and_then(|l| l.get::<CublasSetStream>(b"cublasSetStream_v2\0").ok().map(|s| *s));
            let gemm: Option<CublasGemmEx> = cublas_lib.as_ref()
                .and_then(|l| l.get::<CublasGemmEx>(b"cublasGemmEx\0").ok().map(|s| *s));
            let gemm_batched: Option<CublasGemmStridedBatchedEx> = cublas_lib.as_ref()
                .and_then(|l| l.get::<CublasGemmStridedBatchedEx>(b"cublasGemmStridedBatchedEx\0").ok().map(|s| *s));

            let mut count = 0i32;
            if get_count(&mut count).failed() || count <= 0 {
                return None;
            }
            let mut handle: *mut c_void = std::ptr::null_mut();
            if let Some(create) = create {
                if create(&mut handle).failed() {
                    handle = std::ptr::null_mut();
                }
            }
            let mut free_bytes = 0usize;
            let mut total = 0usize;
            if mem_get_info(&mut free_bytes, &mut total).failed() {
                return None;
            }
            // Compute capability drives the PTX module selection below:
            // the full kernels.ptx is compiled at compute_80 (Ampere) and
            // cannot JIT on Turing/Pascal at all, while kernels-base.ptx at
            // compute_61 JITs everywhere from sm_61 forward but lacks the
            // int8 tensor-core GEMM. Unknown cc (query missing) keeps the
            // historical optimistic behavior: try the full module.
            let mut cc_major = 0i32;
            let mut cc_minor = 0i32;
            if let Ok(get_attr) = cudart_lib.get::<unsafe extern "C" fn(*mut i32, i32, i32) -> i32>(b"cudaDeviceGetAttribute\0") {
                unsafe {
                    let _ = get_attr(&mut cc_major, 75, 0); // cudaDevAttrComputeCapabilityMajor
                    let _ = get_attr(&mut cc_minor, 76, 0); // cudaDevAttrComputeCapabilityMinor
                }
            }
            let budget = (free_bytes as f64 * vram_share.clamp(0.1, 0.99) as f64) as usize;

            // Driver API + PTX module (optional: needs nvcc at build time).
            let mut cu_launch = None;
            let mut stream: *mut c_void = std::ptr::null_mut();
            let mut copy_stream: *mut c_void = std::ptr::null_mut();
            let mut begin_capture = None;
            let mut end_capture = None;
            let mut stream_write_value32 = None;
            let mut stream_wait_value32 = None;
                        let mut get_capture_info = None;
            let mut evt_create = None;
            let mut evt_record = None;
            let mut evt_elapsed = None;
            let mut evt_destroy = None;
            let mut evt_query = None;
            let mut graph_instantiate = None;
            let mut graph_instantiate_v2 = None;
            let mut graph_launch = None;
            let mut graph_exec_destroy = None;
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
                        if let Ok(create_stream) = drv.get::<CuStreamCreate>(b"cuStreamCreate\0") {
                            let mut st: *mut c_void = std::ptr::null_mut();
                            // Non-blocking: a blocking stream implicitly
                            // synchronizes with the legacy stream, which makes
                            // capture impossible while other threads work.
                            if create_stream(&mut st, 0) == 0 {
                                stream = st;
                            }
                            let mut cst2: *mut c_void = std::ptr::null_mut();
                            if create_stream(&mut cst2, 0) == 0 {
                                copy_stream = cst2;
                            }
                            // cuBLAS must use our stream, or its GEMM races
                            // the kernels (f32->f16 conversion) launched there.
                            if let Some(set) = set_stream {
                                if !stream.is_null() {
                                    let _ = unsafe { set(handle, stream) };
                                }
                            }
                        }
                        // Versioned symbols: the unversioned names keep legacy ABIs.
                        begin_capture = drv.get::<CuStreamBeginCapture>(b"cuStreamBeginCapture_v2\0")
                            .or_else(|_| drv.get::<CuStreamBeginCapture>(b"cuStreamBeginCapture\0"))
                            .ok().map(|f| *f);
                        // stream memory operations: device-side semaphores that let
                        // the compute stream wait on upload completion without a
                        // host spin. _v2 takes full CUdeviceptr addressing.
                        stream_write_value32 = drv.get::<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>(b"cuStreamWriteValue32_v2\0")
                            .or_else(|_| drv.get::<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>(b"cuStreamWriteValue32\0"))
                            .ok().map(|f| *f);
                        stream_wait_value32 = drv.get::<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>(b"cuStreamWaitValue32_v2\0")
                            .or_else(|_| drv.get::<unsafe extern "C" fn(*mut c_void, u64, u32, u32) -> i32>(b"cuStreamWaitValue32\0"))
                            .ok().map(|f| *f);
                        end_capture = drv.get::<CuStreamEndCapture>(b"cuStreamEndCapture\0").ok().map(|f| *f);
                        get_capture_info = drv.get::<unsafe extern "C" fn(*mut c_void, *mut i32, *mut u64, *mut *mut c_void, *mut *mut c_void, *mut usize) -> i32>(b"cuStreamGetCaptureInfo_v2\0")
                            .or_else(|_| drv.get::<unsafe extern "C" fn(*mut c_void, *mut i32, *mut u64, *mut *mut c_void, *mut *mut c_void, *mut usize) -> i32>(b"cuStreamGetCaptureInfo\0"))
                            .ok().map(|f| *f);
                        graph_instantiate = drv.get::<CuGraphInstantiate>(b"cuGraphInstantiateWithFlags\0").ok().map(|f| *f);
                        graph_instantiate_v2 = drv.get::<CuGraphInstantiateV2>(b"cuGraphInstantiate_v2\0").ok().map(|f| *f);
                        graph_launch = drv.get::<CuGraphLaunch>(b"cuGraphLaunch\0").ok().map(|f| *f);
                        graph_exec_destroy = drv.get::<CuGraphExecDestroy>(b"cuGraphExecDestroy\0").ok().map(|f| *f);
                        evt_create = drv.get::<CuEventCreate>(b"cuEventCreate_v2\0")
                            .or_else(|_| drv.get::<CuEventCreate>(b"cuEventCreate\0")).ok().map(|f| *f);
                        evt_record = drv.get::<CuEventRecord>(b"cuEventRecord\0").ok().map(|f| *f);
                        evt_query = drv.get::<CuEventQuery>(b"cuEventQuery\0").ok().map(|f| *f);
                        evt_elapsed = drv.get::<CuEventElapsed>(b"cuEventElapsedTime\0").ok().map(|f| *f);
                        evt_destroy = drv.get::<CuEventDestroy>(b"cuEventDestroy_v2\0")
                            .or_else(|_| drv.get::<CuEventDestroy>(b"cuEventDestroy\0")).ok().map(|f| *f);
                        let cc = cc_major * 10 + cc_minor;
                        let chosen = if cc > 0 && cc < base_arch().min(61) {
                            // Below even the dp4a floor: cuBLAS f16 only.
                            ""
                        } else if cc > 0 && cc < base_arch() {
                            // Between the absolute floor and what the build
                            // toolchain could target (e.g. Pascal with a
                            // CUDA-13-built binary): no JIT possible.
                            ""
                        } else if (cc >= base_arch() && cc < 80
                            || std::env::var("TENSORHIVE_FORCE_BASE_ARCH").is_ok())
                            && !BASE_PTX.trim().is_empty() {
                            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                                eprintln!("[gpu] cc {cc_major}.{cc_minor} pre-Ampere: base-arch kernels");
                            }
                            BASE_PTX
                        } else {
                            PTX
                        };
                        let mut ptx = chosen.as_bytes().to_vec();
                        ptx.push(0);
                        let rc = if chosen.is_empty() { -1i32 } else { load(&mut module, ptx.as_ptr() as *const c_void) };
                        if rc.failed() || module.is_null() {
                            if chosen.is_empty() && cc > 0 {
                                // Not a debug detail but a supported-hardware
                                // verdict: this GPU predates the lowest PTX arch
                                // the build toolchain could emit (base_arch.txt).
                                // Silent empty-module loading here is how users
                                // ended up on a 3 tok/s CPU path with no clue.
                                eprintln!(
                                    "[gpu] compute capability {cc_major}.{cc_minor} is below the \
                                     minimum sm_{} this binary was built for — custom kernels \
                                     unavailable, falling back to host execution. \
                                     (CUDA 13 dropped pre-Turing PTX targets; rebuild with an \
                                     older toolkit to cover Pascal/Volta.)",
                                    base_arch()
                                );
                            } else if dbg_flag("TENSORHIVE_GPU_DEBUG") {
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

            // Optional second module: vendored llama.cpp q2_K tensor-core MMQ
            // kernels. Entirely additive — any failure leaves the pointers null
            // and the engine simply keeps the dp4a batchv3 path.
            let mut mmq_module: *mut c_void = std::ptr::null_mut();
            let mut mmq_j8: *mut c_void = std::ptr::null_mut();
            let mut mmq_j16: *mut c_void = std::ptr::null_mut();
            let mut mmq_j32: *mut c_void = std::ptr::null_mut();
            let mut mmq_quant: *mut c_void = std::ptr::null_mut();
            let mut mmq3_j8: *mut c_void = std::ptr::null_mut();
            let mut mmq3_j16: *mut c_void = std::ptr::null_mut();
            let mut mmq3_j32: *mut c_void = std::ptr::null_mut();
            let mut mmq_quant_d4: *mut c_void = std::ptr::null_mut();
            let mut mmq4_j8: *mut c_void = std::ptr::null_mut();
            let mut mmq4_j16: *mut c_void = std::ptr::null_mut();
            let mut mmq4_j32: *mut c_void = std::ptr::null_mut();
            let mut mmq5_j8: *mut c_void = std::ptr::null_mut();
            let mut mmq5_j16: *mut c_void = std::ptr::null_mut();
            let mut mmq5_j32: *mut c_void = std::ptr::null_mut();
            let mut mmq_quant_ds4: *mut c_void = std::ptr::null_mut();
            let mut mmq8_j8: *mut c_void = std::ptr::null_mut();
            let mut mmq8_j16: *mut c_void = std::ptr::null_mut();
            let mut mmq8_j32: *mut c_void = std::ptr::null_mut();
            if !MMQ_PTX.trim().is_empty() && ptx_ready {
                if let Some(drv) = &cuda_lib {
                    if let (Ok(load), Ok(get_fn), Ok(set_attr)) = (
                        drv.get::<CuModuleLoadData>(b"cuModuleLoadData\0"),
                        drv.get::<CuModuleGetFunction>(b"cuModuleGetFunction\0"),
                        drv.get::<CuFuncSetAttribute>(b"cuFuncSetAttribute\0"),
                    ) {
                        let mut ptx = MMQ_PTX.as_bytes().to_vec();
                        ptx.push(0);
                        if load(&mut mmq_module, ptx.as_ptr() as *const c_void) == 0 && !mmq_module.is_null() {
                            let mut grab = |name: &[u8]| -> *mut c_void {
                                let mut f: *mut c_void = std::ptr::null_mut();
                                unsafe {
                                    if get_fn(&mut f, mmq_module, name.as_ptr() as *const i8) == 0 && !f.is_null() {
                                        // dynamic shared usage exceeds the 48KB static
                                        // default — raise the opt-in limit once.
                                        let rc = set_attr(f, 8, 64 * 1024);
                                        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                                            eprintln!("[gpu] mmq set_attr rc={rc}");
                                        }
                                        return f;
                                    }
                                }
                                std::ptr::null_mut()
                            };
                            mmq_j8 = grab(MMQ_NAME_J8);
                            mmq_j16 = grab(MMQ_NAME_J16);
                            mmq_j32 = grab(MMQ_NAME_J32);
                            mmq_quant = grab(MMQ_NAME_QUANT);
                            mmq3_j8 = grab(MMQ3_NAME_J8);
                            mmq3_j16 = grab(MMQ3_NAME_J16);
                            mmq3_j32 = grab(MMQ3_NAME_J32);
                            mmq_quant_d4 = grab(MMQ_NAME_QUANT_D4);
                            mmq4_j8 = grab(MMQ4_NAME_J8);
                            mmq4_j16 = grab(MMQ4_NAME_J16);
                            mmq4_j32 = grab(MMQ4_NAME_J32);
                            mmq5_j8 = grab(MMQ5_NAME_J8);
                            mmq5_j16 = grab(MMQ5_NAME_J16);
                            mmq5_j32 = grab(MMQ5_NAME_J32);
                            mmq_quant_ds4 = grab(MMQ_NAME_QUANT_DS4);
                            mmq8_j8 = grab(MMQ8_NAME_J8);
                            mmq8_j16 = grab(MMQ8_NAME_J16);
                            mmq8_j32 = grab(MMQ8_NAME_J32);
                            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                                eprintln!(
                                    "[gpu] mmq module: j8={} j16={} j32={} quant={}",
                                    !mmq_j8.is_null(), !mmq_j16.is_null(), !mmq_j32.is_null(), !mmq_quant.is_null()
                                );
                            }
                        } else {
                            mmq_module = std::ptr::null_mut();
                        }
                    }
                }
            }

            let mut kernels = HashMap::new();
            // Kernels from the required set the module does not export. The
            // loops below never stop at the first gap: a partial list hides
            // the scale of the problem (v0.2.0 shipped 75 missing kernels and
            // every one of them had to be visible in one diagnostic).
            let mut missing: Vec<&'static str> = Vec::new();
            if ptx_ready {
                if let Some(drv) = &cuda_lib {
                    let get_fn: CuModuleGetFunction =
                        *drv.get(b"cuModuleGetFunction\0").ok()?;
                    for dtype in [
                        quant::GGML_TYPE_F32,
                        quant::GGML_TYPE_F16,
                        quant::GGML_TYPE_Q4_0,
                        quant::GGML_TYPE_Q4_1,
                        quant::GGML_TYPE_Q5_0,
                        quant::GGML_TYPE_Q5_1,
                        quant::GGML_TYPE_Q8_0,
                        quant::GGML_TYPE_Q2_K,
                        quant::GGML_TYPE_Q3_K,
                        quant::GGML_TYPE_Q4_K,
                        quant::GGML_TYPE_Q5_K,
                        quant::GGML_TYPE_Q6_K,
                        quant::GGML_TYPE_Q8_K,
                        quant::GGML_TYPE_TQ1_0,
                    ] {
                        if let Some((name, _)) = kernel_name(dtype) {
                            let cname = format!("{name}\0");
                            let mut f: *mut c_void = std::ptr::null_mut();
                            if get_fn(&mut f, module, cname.as_ptr() as *const i8).failed()
                                || f.is_null()
                            {
                                missing.push(name);
                                continue;
                            }
                            kernels.insert(name, f);
                        }
                    }
                    // Activation-path kernels used by the device forward.
                    if ptx_ready {
                        for name in [
                            "fwht1024",
                            "perm_vhead",
                            "gdn_conv_step",
                            "l2norm_rows",
                            "gdn_recurrence",
                            "gdn_gated_norm",
                            "rope_partial_q35",
                            "qgate_split",
                            "sigmoid_gate_inplace",
                            "silu_mul_inplace",
                            "vadd_inplace",
                            "rmsnorm",
                            "rmsnorm_add",
                            "rmsnorm_heads",
                            "rope",
                            "kv_store",
                            "attn",
                            "kv_store_int8",
                            "attn_int8",
                            "quantize_q8",
                            "dequant_q4_k_to_q8",
                            "dequant_q6_k_to_q8",
                            "dequant_q8_0_to_q8",
                            "gemm_q8_batch",
                            "gemv_q8_0_v2",
                            "gemv_q8_0_q8",
                            "gemv_q4_k_q8",
                            "gemv_q6_k_q8",
                            "gemv_q4_k_q8v2",
                            "gemv_q6_k_q8v2",
                            "gemv_q2_k_q8v2",
                            "gemv_q3_k_q8v2",
                            "gemv_tq1_0_splitk_rb2",
                            "m5_moe_up_sqrelu_q2k",
                            "m5_moe_down_accum_q2k",
                            "m5_moe_down_reduce",
                            "m5_wr_read",
                            "m5_wr_write",
                            "m5_conv_step",
                            "m5_l2norm_heads",
                            "m5_gdp_recurrence",
                            "m5_gated_rmsnorm_group",
                            "m5_sqrelu_inplace",
                            "m5_weighted_acc",
                            "gemv_f32",
                            "m5_layernorm",
                            "m5_idx_append",
                            "m5_idx_score",
                            "m5_attn_idx",
                            "dev_zero",
                            "kv_store",
                            "gemv_q5_k_q8v2",
                            "gemv_multi_q4k",
                            "gemv_q8_0_v2_rb2",
                            "silu_quant_multi",
                            "gemv_multi_q4k_rb2",
                            "gemv_multi_q5k_rb2",
                            "gemv_multi_q6k_rb2",
                            "gemv_multi_q4k_w",
                            "gemv_multi_q4k_tab",
                            "gemv_multi_q6k_w",
                            "silu_quant_multi_w",
                            "waxpy_win",
                            "waxpy_win_idx",
                            "gemv_multi_q8_0",
                            "gemv_multi_q8_0_w",
                            "gdn_conv_win",
                            "gdn_conv_histupd",
                            "gdn_rec_multi",
                            "hc_downlo_win",
                            "hc_downlo_wpos",
                            "gemv_q8_0_xf32_multi_w",
                            "hc_upmix_win",
                            "hc_upmix_wpos",
                            "hc_norm_win",
                            "gemv2_q8_0_q8_win",
                            "gemv3_q8_0_q8_win",
                            "gemv2_f32_win",
                            "qsa_prep_win",
                            "qsa_attn_part_win",
                            "qsa_attn_comb_win",
                            "tab_copy_win",
                            "exp_phasea_q4k_win",
                            "silu_quant_multi_win",
                            "exp_downcomb_q6k_win",
                            "gemv_q8_0_q8_combine_win",
                            "hc_combine_win",
                            "dcopy",
                            "tapcopy",
                            "df_gemv_bf16",
                            "df_rms_norm",
                            "df_dynconv",
                            "df_dynconv_add",
                            "df_qknorm_rope",
                            "df_knorm_rope_write",
                            "df_attn",
                            "df_attn_nc",
                            "df_swiglu",
                            "df_topk16",
                             "df_topk16_part",
                             "df_topk16_merge",
                            "gemv_q8_0_xf32_multi8_w",
                            "gemv_multi_q5k",
                            "gemv_multi_q6k",
                            "exp_downcomb_q5k",
                            "exp_downcomb_q6k",
                            "exp_phasea_q4k",
                            "gemv2_q8_0_q8",
                            "gemv3_q8_0_q8",
                            "gemv2_q8_0_q8_conv",
                            "gemv_q8_0_q8_combine",
                            "gemv2_f32",
                            "silu_mul_multi",
                            "waxpy_reduce",
                            "hc_norm",
                            "hc_lo",
                            "hc_downlo",
                            "hc_upmix",
                            "hc_gatemix",
                            "gdn_conv",
                            "gdn_rec",
                            "gdn_rec2",
                            "gdn_rec3",
                            "gdn_rec3_q8",
                            "tab_copy",
                            "tab_copy_wait",
                            "route_resolve",
                            "miss_doorbell",
                            "tab_patch",
                            "dev_zero",
                            "hc_combine_dev",
                            "qsa_prep",
                            "qsa_attn_dense",
                            "qsa_attn_part",
                            "qsa_attn_comb",
                            "qsa_attn_part_idx",
                            "qsa_attn_comb_idx",
                            "pos_set",
                            "pos_inc",
                            "wg_pos_echo",
                            "wg_embed_expand",
                            "gemv_bf16",
                            "ple_copy_emb",
                            "ple_gate",
                            "ple_gated_norm",
                            "ple_conv_axpy",
                            "f32_to_f16",
                             "f32_to_bf16",
                            "dequant_q4_k_f16",
                            "dequant_q6_k_f16",
                            "dequant_q8_0_f16",
                            "quantize_q8_batch",
                            "gemv_q8_0_batch",
                            "gemv_q4_k_batch",
                            "gemv_q6_k_batch",
                            "gemv_q4_k_batchv2",
                            "gemv_q4_k_batchv3",
                            "gemv_q6_k_batchv2",
                            "gemv_q6_k_batchv3",
                            "gemv_q2_k_batchv3",
                            "gemv_q3_k_batchv3",
                            "gemv_q5_k_batchv3",
                            "scatter_axpy_f32",
                            "rmsnorm_batch",
                            "add_batch_inplace",
                            "add_bias_batch",
                            "silu_mul_batch",
                            "rope_batch",
                            "rope_batch_pos",
                            "kv_store_batch",
                            "kv_store_paged_batch",
                            "kv_store_paged_int8_batch",
                            "kv_gather_paged",
                            "kv_gather_int8",
                            "axpy_inplace",
                            "fill_zero",
                            "attn_paged_batch",
                            "attn_paged_sk",
                            "attn_paged_sk_comb",
                            "attn_paged_int8_batch",
                            "attn_batch",
                            "attn_flash",
                            "attn_softmax_f16",
                            "add_inplace",
                            "silu_mul",
                            "sigmoid_mul",
                            "sigmoid_mul_batch",
                            "logit_transform",
                            "argmax_rows",
                            "gelu_mul",
                            "gelu_mul_batch",
                        ] {
                            let cname = format!("{name}\0");
                            let mut f: *mut c_void = std::ptr::null_mut();
                            if get_fn(&mut f, module, cname.as_ptr() as *const i8).failed()
                                || f.is_null()
                            {
                                // gemm_q8_batch is sm_80-only and absent from
                                // the base-arch module by design; every use
                                // site already falls back when it is missing.
                                if name == "gemm_q8_batch" {
                                    continue;
                                }
                                missing.push(name);
                                continue;
                            }
                            kernels.insert(name, f);
                        }
                    }
                }
            }
            if !missing.is_empty() {
                // Any gap disables device execution as a whole: kernels call
                // each other through shared tables, so running with a subset
                // is silent-corruption territory, not graceful degradation.
                // The full list is printed exactly once per process load —
                // this is the alarm v0.2.0 never raised.
                eprintln!(
                    "[gpu] PTX module is missing {} required kernels — device execution disabled:",
                    missing.len()
                );
                for chunk in missing.chunks(8) {
                    eprintln!("[gpu]   {}", chunk.join(" "));
                }
                eprintln!(
                    "[gpu] this binary's embedded PTX does not match its kernel requirements; \
                     rebuild with a working nvcc or regenerate src/cuda/prebuilt \
                     (TENSORHIVE_PTX_REFRESH=1, see build.rs)"
                );
                ptx_ready = false;
            }

            Some(Self {
                _cudart_lib: cudart_lib,
                _cublas_lib: cublas_lib,
                _cuda_lib: cuda_lib,
                malloc,
                free,
                memcpy,
                memcpy_async,
                stream_query,
                host_register,
                host_get_device_pointer,
                host_unregister,
                stream_wait_event,
                event_record_rt,
                host_alloc,
                free_host,
                stream_sync,
                mem_get_info,
                sync,
                gemm,
                gemm_batched,
                handle,
                cu_launch,
                stream,
                copy_stream,
                begin_capture,
                end_capture,
                get_capture_info,
                evt_create,
                evt_record,
                evt_elapsed,
                evt_destroy,
                evt_query,
                graph_instantiate,
                graph_instantiate_v2,
                graph_launch,
                graph_exec_destroy,
                stream_write_value32,
                stream_wait_value32,
                graph_execs: Mutex::new(Vec::new()),
                weight_gen: std::sync::atomic::AtomicU64::new(0),
                module,
                kernels,
                mmq_module,
                mmq_j8,
                mmq_j16,
                mmq_j32,
                mmq_quant,
                mmq3_j8,
                mmq3_j16,
                mmq3_j32,
                mmq_quant_d4,
                mmq4_j8,
                mmq4_j16,
                mmq4_j32,
                mmq5_j8,
                mmq5_j16,
                mmq5_j32,
                mmq_quant_ds4,
                mmq8_j8,
                mmq8_j16,
                mmq8_j32,
                total_vram: total,
                budget,
                used: std::sync::Arc::new(AtomicUsize::new(0)),
                highwater: std::sync::Arc::new(AtomicUsize::new(0)),
                tensors: Mutex::new(HashMap::new()),
                tensors_f16: Mutex::new(HashMap::new()),
                tensors_q8: Mutex::new(HashMap::new()),
                scratch: Mutex::new(Scratch {
                    x: std::ptr::null_mut(),
                    y: std::ptr::null_mut(),
                    x16: std::ptr::null_mut(),
                    q8: std::ptr::null_mut(),
                    q8d: std::ptr::null_mut(),
                    q8s: std::ptr::null_mut(),
                    bq8: std::ptr::null_mut(),
                    bf16: std::ptr::null_mut(),
                    cap_bf16: 0,
                    aq16: std::ptr::null_mut(),
                    ak16: std::ptr::null_mut(),
                    av16: std::ptr::null_mut(),
                    cap_a16: 0,
                    bq8d: std::ptr::null_mut(),
                    cap_bq_d: 0,
                    cap_bq: 0,
                    cap_x: 0,
            hx: std::ptr::null_mut(),
            hy: std::ptr::null_mut(),
            cap_hx: 0,
            cap_hy: 0,
                    cap_y: 0,
                    mmq_yq: std::ptr::null_mut(),
                    cap_mmq_yq: 0,
                }),
                device_count: count,
                cc_major,
                cc_minor,
                ptx_ready,
                missing_kernels: missing,
                staged_pool: Mutex::new(Vec::new()),
            })
        }
    }

    /// True once any f16 weight copy is resident (the dequantization cost
    /// has already been paid in this process).
    pub fn f16_cached(&self) -> bool {
        self.tensors_f16.lock().map(|m| !m.is_empty()).unwrap_or(false)
    }

    /// True when the PTX module and all kernels loaded.
    pub fn device_ready(&self) -> bool {
        self.ptx_ready
    }

    /// Required kernels the loaded PTX module does not export (empty when
    /// fully populated). Model loaders print this list when refusing the
    /// device path — never leave the user guessing which of ~200 kernels
    /// failed to resolve.
    pub fn missing_kernels(&self) -> &[&'static str] {
        &self.missing_kernels
    }

    /// The gate every model loader must pass before allocating device
    /// weights: Ok only when the module is fully populated, Err with the
    /// complete gap list otherwise. Discovering a missing kernel mid-forward
    /// is how silent corruption ships; discovering it here costs one line
    /// in the loader log.
    pub fn require_ready(&self) -> Result<(), String> {
        if self.ptx_ready {
            return Ok(());
        }
        if self.missing_kernels.is_empty() {
            Err(
                "CUDA PTX module did not load (driver JIT rejected it for this \
                 device, or the embedded module is empty)"
                    .to_string()
            )
        } else {
            Err(format!(
                "PTX module missing {} required kernels: {}",
                self.missing_kernels.len(),
                self.missing_kernels.join(" ")
            ))
        }
    }

    /// Like `require_ready`, but checks a caller-supplied list of additional
    /// kernels a specific model configuration needs (feature kernels beyond
    /// the always-required core set).
    pub fn require_kernels(&self, extra: &[&'static str]) -> Result<(), String> {
        self.require_ready()?;
        let absent: Vec<&'static str> = extra
            .iter()
            .copied()
            .filter(|n| !self.has_kernel(n))
            .collect();
        if absent.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "PTX module missing {} model-specific kernels: {}",
                absent.len(),
                absent.join(" ")
            ))
        }
    }

    /// True when the vendored q2_K tensor-core MMQ kernels are loaded.
    pub fn mmq_available(&self) -> bool {
        !self.mmq_j8.is_null() && !self.mmq_j16.is_null() && !self.mmq_j32.is_null() && !self.mmq_quant.is_null()
    }

    /// Quantize fp32 activations into the q8_1_mmq D2S6 layout consumed by the
    /// q2_K MMQ kernels (see docs/mmq-port-design.md). `x` is a device fp32
    /// buffer with `width`-independent rows of stride `row_stride` elements;
    /// `ids` is either null (dense rows) or a device i32 gather array of
    /// `width` entries. `yq` must hold (cols_padded/128)*width_padded blocks of
    /// 144 bytes where width_padded covers the MMQ tile columns (ntj*J).
    pub fn mmq_quantize_d2s6(
        &self,
        x: *mut c_void,
        ids: *mut c_void,
        yq: *mut c_void,
        cols: usize,
        width: usize,
        row_stride: usize,
    ) -> bool {
        if self.mmq_quant.is_null() || width == 0 {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let cols_padded = (cols + 511) & !511;
        let mut xarg = x as usize;
        let mut idsarg = ids as usize;
        let mut yqarg = yq as usize;
        let mut ne00 = cols as i64;
        let mut s01 = row_stride as i64;
        let mut ne0 = cols_padded as i64;
        let mut ne1 = width as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xarg as *mut usize as *mut c_void,
            &mut idsarg as *mut usize as *mut c_void,
            &mut yqarg as *mut usize as *mut c_void,
            &mut ne00 as *mut i64 as *mut c_void,
            &mut s01 as *mut i64 as *mut c_void,
            &mut ne0 as *mut i64 as *mut c_void,
            &mut ne1 as *mut i32 as *mut c_void,
        ];
        unsafe {
            cu_launch(
                self.mmq_quant,
                width.max(1) as u32,
                (cols_padded / 512).max(1) as u32,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    /// q2_K x q8_1_mmq tiled tensor-core GEMM for wide expert batches.
    /// x: device q2_K weights, rows x cols, contiguous superblocks.
    /// y: device q8_1_mmq activations from mmq_quantize_d2s6.
    /// dst: device fp32 output, width columns x rows, token-major
    ///      (token c occupies dst[c*rows .. (c+1)*rows), features contiguous).
    /// Tile width J follows the batch width; output rows must be a multiple of 128
    /// (non-fallback instantiation).
    pub fn mmq_q2k(
        &self,
        x: *mut c_void,
        y: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> bool {
        if width == 0 || rows == 0 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let (j, func) = if width <= 8 {
            (8usize, self.mmq_j8)
        } else if width <= 16 {
            (16usize, self.mmq_j16)
        } else {
            (32usize, self.mmq_j32)
        };
        if func.is_null() {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };

        let blocks_per_row = cols / 256;
        let ntj = width.div_ceil(j);
        let nti = rows / 128;
        if nti > 65535 {
            return false;
        }

        // shared memory: ids + x tile + padded y tile (mmq-config.cuh formulas,
        // q2_K MMA layout: I=128 rows, sram_stride 100 ints)
        let nbs_ids = j * 4;
        let nbs_x = 128 * 100 * 4;
        let nbs_y = j * 144;
        let nbs_y_pad = nbs_y.div_ceil(1024) * 1024;
        let shared = (nbs_ids + nbs_x + nbs_y_pad) as u32;

        let fd_blocks = mmq_fastdiv(blocks_per_row as u32);
        let fd_one = mmq_fastdiv(1);
        let fd_ntj = mmq_fastdiv(ntj as u32);
        let zero3 = [0u32; 3];

        // 31 positional kernel parameters, see mul_mat_q in mmq.cuh.
        let mut p_x = x as usize;
        let mut p_xgate = 0usize;
        let mut p_y = y as usize;
        let mut p_ids = 0usize;
        let mut p_spec = 0usize;
        let mut p_dst = dst as usize;
        let mut p_fixup = 0usize;
        let mut p_yscale = 0usize;
        let mut v_gluop = 0i32;
        let mut v_glulim = 0.0f32;
        let mut p_xscale = 0usize;
        let mut p_gscale = 0usize;
        let mut v_bpne = fd_blocks;
        let mut v_nrows = rows as i32;
        let mut v_ncolsdst = width as i32;
        let mut v_srowx = blocks_per_row as i32;
        let mut v_ncolsy = width as i32;
        let mut v_scoldst = rows as i32;
        let mut v_ratio = fd_one;
        let mut v_nchy = fd_one;
        let mut v_schx = (blocks_per_row * rows) as i32;
        let mut v_schy = (width * ((cols + 511) & !511) * 36 / (32 * 4)) as i32;
        let mut v_schdst = (rows * width) as i32;
        let mut v_sratio = fd_one;
        let mut v_nspy = fd_one;
        let mut v_sspx = v_schx;
        let mut v_sspy = v_schy;
        let mut v_sspdst = v_schdst;
        let mut v_ntj = fd_ntj;
        let mut v_ntizw = zero3;
        let mut v_tdst = 0i32; // GGML_TYPE_F32

        let mut params: [*mut c_void; 31] = [
            &mut p_x as *mut usize as *mut c_void,
            &mut p_xgate as *mut usize as *mut c_void,
            &mut p_y as *mut usize as *mut c_void,
            &mut p_ids as *mut usize as *mut c_void,
            &mut p_spec as *mut usize as *mut c_void,
            &mut p_dst as *mut usize as *mut c_void,
            &mut p_fixup as *mut usize as *mut c_void,
            &mut p_yscale as *mut usize as *mut c_void,
            &mut v_gluop as *mut i32 as *mut c_void,
            &mut v_glulim as *mut f32 as *mut c_void,
            &mut p_xscale as *mut usize as *mut c_void,
            &mut p_gscale as *mut usize as *mut c_void,
            &mut v_bpne as *mut [u32; 3] as *mut c_void,
            &mut v_nrows as *mut i32 as *mut c_void,
            &mut v_ncolsdst as *mut i32 as *mut c_void,
            &mut v_srowx as *mut i32 as *mut c_void,
            &mut v_ncolsy as *mut i32 as *mut c_void,
            &mut v_scoldst as *mut i32 as *mut c_void,
            &mut v_ratio as *mut [u32; 3] as *mut c_void,
            &mut v_nchy as *mut [u32; 3] as *mut c_void,
            &mut v_schx as *mut i32 as *mut c_void,
            &mut v_schy as *mut i32 as *mut c_void,
            &mut v_schdst as *mut i32 as *mut c_void,
            &mut v_sratio as *mut [u32; 3] as *mut c_void,
            &mut v_nspy as *mut [u32; 3] as *mut c_void,
            &mut v_sspx as *mut i32 as *mut c_void,
            &mut v_sspy as *mut i32 as *mut c_void,
            &mut v_sspdst as *mut i32 as *mut c_void,
            &mut v_ntj as *mut [u32; 3] as *mut c_void,
            &mut v_ntizw as *mut [u32; 3] as *mut c_void,
            &mut v_tdst as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                func,
                ntj as u32,
                nti as u32,
                1,
                32,
                8,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_q2k launch failed: CUresult={rc} rows={rows} cols={cols} width={width} j={j}");
            }
            rc == 0
        }
    }

    /// True when the q3_K MMQ kernels (down projection) are loaded.
    pub fn mmq3_available(&self) -> bool {
        !self.mmq3_j8.is_null() && !self.mmq3_j16.is_null() && !self.mmq3_j32.is_null() && !self.mmq_quant_d4.is_null()
    }

    /// D4-layout variant of mmq_quantize_d2s6 for q3_K consumers: one float
    /// scale per 32 values, no partial sums. Same buffer geometry.
    pub fn mmq_quantize_d4(
        &self,
        x: *mut c_void,
        ids: *mut c_void,
        yq: *mut c_void,
        cols: usize,
        width: usize,
        row_stride: usize,
    ) -> bool {
        if self.mmq_quant_d4.is_null() || width == 0 {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let cols_padded = (cols + 511) & !511;
        let mut xarg = x as usize;
        let mut idsarg = ids as usize;
        let mut yqarg = yq as usize;
        let mut ne00 = cols as i64;
        let mut s01 = row_stride as i64;
        let mut ne0 = cols_padded as i64;
        let mut ne1 = width as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xarg as *mut usize as *mut c_void,
            &mut idsarg as *mut usize as *mut c_void,
            &mut yqarg as *mut usize as *mut c_void,
            &mut ne00 as *mut i64 as *mut c_void,
            &mut s01 as *mut i64 as *mut c_void,
            &mut ne0 as *mut i64 as *mut c_void,
            &mut ne1 as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                self.mmq_quant_d4,
                width.max(1) as u32,
                (cols_padded / 512).max(1) as u32,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_quantize_d4 launch failed: CUresult={rc} cols={cols} width={width}");
            }
            rc == 0
        }
    }

    /// q3_K x q8_1_mmq(D4) tiled tensor-core GEMM — the down-projection twin of
    /// mmq_q2k. Differences: kernel symbols (ggml_type11) and the x-tile SRAM
    /// footprint (stride 84 vs 100 ints, mmq-config.cuh Q3_K layout).
    pub fn mmq_q3k(
        &self,
        x: *mut c_void,
        y: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> bool {
        if width == 0 || rows == 0 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let (j, func) = if width <= 8 {
            (8usize, self.mmq3_j8)
        } else if width <= 16 {
            (16usize, self.mmq3_j16)
        } else {
            (32usize, self.mmq3_j32)
        };
        if func.is_null() {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };

        let blocks_per_row = cols / 256;
        let ntj = width.div_ceil(j);
        let nti = rows / 128;
        if nti > 65535 {
            return false;
        }

        // Q3_K sram stride: 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2 + 4 = 84 ints.
        let nbs_ids = j * 4;
        let nbs_x = 128 * 84 * 4;
        let nbs_y = j * 144;
        let nbs_y_pad = nbs_y.div_ceil(1024) * 1024;
        let shared = (nbs_ids + nbs_x + nbs_y_pad) as u32;

        let fd_blocks = mmq_fastdiv(blocks_per_row as u32);
        let fd_one = mmq_fastdiv(1);
        let fd_ntj = mmq_fastdiv(ntj as u32);
        let zero3 = [0u32; 3];

        let mut p_x = x as usize;
        let mut p_xgate = 0usize;
        let mut p_y = y as usize;
        let mut p_ids = 0usize;
        let mut p_spec = 0usize;
        let mut p_dst = dst as usize;
        let mut p_fixup = 0usize;
        let mut p_yscale = 0usize;
        let mut v_gluop = 0i32;
        let mut v_glulim = 0.0f32;
        let mut p_xscale = 0usize;
        let mut p_gscale = 0usize;
        let mut v_bpne = fd_blocks;
        let mut v_nrows = rows as i32;
        let mut v_ncolsdst = width as i32;
        let mut v_srowx = blocks_per_row as i32;
        let mut v_ncolsy = width as i32;
        let mut v_scoldst = rows as i32;
        let mut v_ratio = fd_one;
        let mut v_nchy = fd_one;
        let mut v_schx = (blocks_per_row * rows) as i32;
        let mut v_schy = (width * ((cols + 511) & !511) * 36 / (32 * 4)) as i32;
        let mut v_schdst = (rows * width) as i32;
        let mut v_sratio = fd_one;
        let mut v_nspy = fd_one;
        let mut v_sspx = v_schx;
        let mut v_sspy = v_schy;
        let mut v_sspdst = v_schdst;
        let mut v_ntj = fd_ntj;
        let mut v_ntizw = zero3;
        let mut v_tdst = 0i32; // GGML_TYPE_F32

        let mut params: [*mut c_void; 31] = [
            &mut p_x as *mut usize as *mut c_void,
            &mut p_xgate as *mut usize as *mut c_void,
            &mut p_y as *mut usize as *mut c_void,
            &mut p_ids as *mut usize as *mut c_void,
            &mut p_spec as *mut usize as *mut c_void,
            &mut p_dst as *mut usize as *mut c_void,
            &mut p_fixup as *mut usize as *mut c_void,
            &mut p_yscale as *mut usize as *mut c_void,
            &mut v_gluop as *mut i32 as *mut c_void,
            &mut v_glulim as *mut f32 as *mut c_void,
            &mut p_xscale as *mut usize as *mut c_void,
            &mut p_gscale as *mut usize as *mut c_void,
            &mut v_bpne as *mut [u32; 3] as *mut c_void,
            &mut v_nrows as *mut i32 as *mut c_void,
            &mut v_ncolsdst as *mut i32 as *mut c_void,
            &mut v_srowx as *mut i32 as *mut c_void,
            &mut v_ncolsy as *mut i32 as *mut c_void,
            &mut v_scoldst as *mut i32 as *mut c_void,
            &mut v_ratio as *mut [u32; 3] as *mut c_void,
            &mut v_nchy as *mut [u32; 3] as *mut c_void,
            &mut v_schx as *mut i32 as *mut c_void,
            &mut v_schy as *mut i32 as *mut c_void,
            &mut v_schdst as *mut i32 as *mut c_void,
            &mut v_sratio as *mut [u32; 3] as *mut c_void,
            &mut v_nspy as *mut [u32; 3] as *mut c_void,
            &mut v_sspx as *mut i32 as *mut c_void,
            &mut v_sspy as *mut i32 as *mut c_void,
            &mut v_sspdst as *mut i32 as *mut c_void,
            &mut v_ntj as *mut [u32; 3] as *mut c_void,
            &mut v_ntizw as *mut [u32; 3] as *mut c_void,
            &mut v_tdst as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                func,
                ntj as u32,
                nti as u32,
                1,
                32,
                8,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_q3k launch failed: CUresult={rc} rows={rows} cols={cols} width={width} j={j}");
            }
            rc == 0
        }
    }

    /// True when the q4_K MMQ kernels are loaded. q4_K uses the same DS4
    /// activation quantizer as q5_K because both formats carry min terms.
    pub fn mmq4_available(&self) -> bool {
        !self.mmq4_j8.is_null() && !self.mmq4_j16.is_null() && !self.mmq4_j32.is_null() && !self.mmq_quant_ds4.is_null()
    }

    /// True when the q5_K MMQ kernels (dense attention-output) are loaded.
    pub fn mmq5_available(&self) -> bool {
        !self.mmq5_j8.is_null() && !self.mmq5_j16.is_null() && !self.mmq5_j32.is_null() && !self.mmq_quant_ds4.is_null()
    }

    /// DS4-layout variant for q5_K consumers: half2 (scale, sum) per 32 values.
    pub fn mmq_quantize_ds4(
        &self,
        x: *mut c_void,
        ids: *mut c_void,
        yq: *mut c_void,
        cols: usize,
        width: usize,
        row_stride: usize,
    ) -> bool {
        if self.mmq_quant_ds4.is_null() || width == 0 {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let cols_padded = (cols + 511) & !511;
        let mut xarg = x as usize;
        let mut idsarg = ids as usize;
        let mut yqarg = yq as usize;
        let mut ne00 = cols as i64;
        let mut s01 = row_stride as i64;
        let mut ne0 = cols_padded as i64;
        let mut ne1 = width as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xarg as *mut usize as *mut c_void,
            &mut idsarg as *mut usize as *mut c_void,
            &mut yqarg as *mut usize as *mut c_void,
            &mut ne00 as *mut i64 as *mut c_void,
            &mut s01 as *mut i64 as *mut c_void,
            &mut ne0 as *mut i64 as *mut c_void,
            &mut ne1 as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                self.mmq_quant_ds4,
                width.max(1) as u32,
                (cols_padded / 512).max(1) as u32,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_quantize_ds4 launch failed: CUresult={rc} cols={cols} width={width}");
            }
            rc == 0
        }
    }

    /// q8_0 x q8_1_mmq(D4) tiled tensor-core GEMM — dense attn_k/attn_v
    /// projections. Same Q8_1 sram stride as q5_K; activations use the
    /// existing D4 path since q8_0 carries no min terms. SRAM stride 76 ints (Q8_1 layout, mmq-config.cuh).
    pub fn mmq_q8a(
        &self,
        x: *mut c_void,
        y: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> bool {
        if width == 0 || rows == 0 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let (j, func) = if width <= 8 {
            (8usize, self.mmq8_j8)
        } else if width <= 16 {
            (16usize, self.mmq8_j16)
        } else {
            (32usize, self.mmq8_j32)
        };
        if func.is_null() {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };

        let blocks_per_row = cols / 32; // q8_0 blocks are 32 values — stride units are block_q8_0, unlike the 256-value K-quants
        let ntj = width.div_ceil(j);
        let nti = rows / 128;
        if nti > 65535 {
            return false;
        }

        let nbs_ids = j * 4;
        let nbs_x = 128 * 76 * 4;
        let nbs_y = j * 144;
        let nbs_y_pad = nbs_y.div_ceil(1024) * 1024;
        let shared = (nbs_ids + nbs_x + nbs_y_pad) as u32;

        let fd_blocks = mmq_fastdiv(blocks_per_row as u32);
        let fd_one = mmq_fastdiv(1);
        let fd_ntj = mmq_fastdiv(ntj as u32);
        let zero3 = [0u32; 3];

        let mut p_x = x as usize;
        let mut p_xgate = 0usize;
        let mut p_y = y as usize;
        let mut p_ids = 0usize;
        let mut p_spec = 0usize;
        let mut p_dst = dst as usize;
        let mut p_fixup = 0usize;
        let mut p_yscale = 0usize;
        let mut v_gluop = 0i32;
        let mut v_glulim = 0.0f32;
        let mut p_xscale = 0usize;
        let mut p_gscale = 0usize;
        let mut v_bpne = fd_blocks;
        let mut v_nrows = rows as i32;
        let mut v_ncolsdst = width as i32;
        let mut v_srowx = blocks_per_row as i32;
        let mut v_ncolsy = width as i32;
        let mut v_scoldst = rows as i32;
        let mut v_ratio = fd_one;
        let mut v_nchy = fd_one;
        let mut v_schx = (blocks_per_row * rows) as i32;
        let mut v_schy = (width * ((cols + 511) & !511) * 36 / (32 * 4)) as i32;
        let mut v_schdst = (rows * width) as i32;
        let mut v_sratio = fd_one;
        let mut v_nspy = fd_one;
        let mut v_sspx = v_schx;
        let mut v_sspy = v_schy;
        let mut v_sspdst = v_schdst;
        let mut v_ntj = fd_ntj;
        let mut v_ntizw = zero3;
        let mut v_tdst = 0i32; // GGML_TYPE_F32

        let mut params: [*mut c_void; 31] = [
            &mut p_x as *mut usize as *mut c_void,
            &mut p_xgate as *mut usize as *mut c_void,
            &mut p_y as *mut usize as *mut c_void,
            &mut p_ids as *mut usize as *mut c_void,
            &mut p_spec as *mut usize as *mut c_void,
            &mut p_dst as *mut usize as *mut c_void,
            &mut p_fixup as *mut usize as *mut c_void,
            &mut p_yscale as *mut usize as *mut c_void,
            &mut v_gluop as *mut i32 as *mut c_void,
            &mut v_glulim as *mut f32 as *mut c_void,
            &mut p_xscale as *mut usize as *mut c_void,
            &mut p_gscale as *mut usize as *mut c_void,
            &mut v_bpne as *mut [u32; 3] as *mut c_void,
            &mut v_nrows as *mut i32 as *mut c_void,
            &mut v_ncolsdst as *mut i32 as *mut c_void,
            &mut v_srowx as *mut i32 as *mut c_void,
            &mut v_ncolsy as *mut i32 as *mut c_void,
            &mut v_scoldst as *mut i32 as *mut c_void,
            &mut v_ratio as *mut [u32; 3] as *mut c_void,
            &mut v_nchy as *mut [u32; 3] as *mut c_void,
            &mut v_schx as *mut i32 as *mut c_void,
            &mut v_schy as *mut i32 as *mut c_void,
            &mut v_schdst as *mut i32 as *mut c_void,
            &mut v_sratio as *mut [u32; 3] as *mut c_void,
            &mut v_nspy as *mut [u32; 3] as *mut c_void,
            &mut v_sspx as *mut i32 as *mut c_void,
            &mut v_sspy as *mut i32 as *mut c_void,
            &mut v_sspdst as *mut i32 as *mut c_void,
            &mut v_ntj as *mut [u32; 3] as *mut c_void,
            &mut v_ntizw as *mut [u32; 3] as *mut c_void,
            &mut v_tdst as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                func,
                ntj as u32,
                nti as u32,
                1,
                32,
                8,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_q8a launch failed: CUresult={rc} rows={rows} cols={cols} width={width} j={j}");
            }
            rc == 0
        }
    }


    /// q4_K x q8_1_mmq(DS4) tiled tensor-core GEMM — Muse/dense transformer
    /// projections. SRAM stride 76 ints (Q8_1 layout, mmq-config.cuh).
    pub fn mmq_q4k(
        &self,
        x: *mut c_void,
        y: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> bool {
        if width == 0 || rows == 0 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let (j, func) = if width <= 8 {
            (8usize, self.mmq4_j8)
        } else if width <= 16 {
            (16usize, self.mmq4_j16)
        } else {
            (32usize, self.mmq4_j32)
        };
        if func.is_null() {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };

        let blocks_per_row = cols / 256;
        let ntj = width.div_ceil(j);
        let nti = rows / 128;
        if nti > 65535 {
            return false;
        }

        let nbs_ids = j * 4;
        let nbs_x = 128 * 76 * 4;
        let nbs_y = j * 144;
        let nbs_y_pad = nbs_y.div_ceil(1024) * 1024;
        let shared = (nbs_ids + nbs_x + nbs_y_pad) as u32;

        let fd_blocks = mmq_fastdiv(blocks_per_row as u32);
        let fd_one = mmq_fastdiv(1);
        let fd_ntj = mmq_fastdiv(ntj as u32);
        let zero3 = [0u32; 3];

        let mut p_x = x as usize;
        let mut p_xgate = 0usize;
        let mut p_y = y as usize;
        let mut p_ids = 0usize;
        let mut p_spec = 0usize;
        let mut p_dst = dst as usize;
        let mut p_fixup = 0usize;
        let mut p_yscale = 0usize;
        let mut v_gluop = 0i32;
        let mut v_glulim = 0.0f32;
        let mut p_xscale = 0usize;
        let mut p_gscale = 0usize;
        let mut v_bpne = fd_blocks;
        let mut v_nrows = rows as i32;
        let mut v_ncolsdst = width as i32;
        let mut v_srowx = blocks_per_row as i32;
        let mut v_ncolsy = width as i32;
        let mut v_scoldst = rows as i32;
        let mut v_ratio = fd_one;
        let mut v_nchy = fd_one;
        let mut v_schx = (blocks_per_row * rows) as i32;
        let mut v_schy = (width * ((cols + 511) & !511) * 36 / (32 * 4)) as i32;
        let mut v_schdst = (rows * width) as i32;
        let mut v_sratio = fd_one;
        let mut v_nspy = fd_one;
        let mut v_sspx = v_schx;
        let mut v_sspy = v_schy;
        let mut v_sspdst = v_schdst;
        let mut v_ntj = fd_ntj;
        let mut v_ntizw = zero3;
        let mut v_tdst = 0i32; // GGML_TYPE_F32

        let mut params: [*mut c_void; 31] = [
            &mut p_x as *mut usize as *mut c_void,
            &mut p_xgate as *mut usize as *mut c_void,
            &mut p_y as *mut usize as *mut c_void,
            &mut p_ids as *mut usize as *mut c_void,
            &mut p_spec as *mut usize as *mut c_void,
            &mut p_dst as *mut usize as *mut c_void,
            &mut p_fixup as *mut usize as *mut c_void,
            &mut p_yscale as *mut usize as *mut c_void,
            &mut v_gluop as *mut i32 as *mut c_void,
            &mut v_glulim as *mut f32 as *mut c_void,
            &mut p_xscale as *mut usize as *mut c_void,
            &mut p_gscale as *mut usize as *mut c_void,
            &mut v_bpne as *mut [u32; 3] as *mut c_void,
            &mut v_nrows as *mut i32 as *mut c_void,
            &mut v_ncolsdst as *mut i32 as *mut c_void,
            &mut v_srowx as *mut i32 as *mut c_void,
            &mut v_ncolsy as *mut i32 as *mut c_void,
            &mut v_scoldst as *mut i32 as *mut c_void,
            &mut v_ratio as *mut [u32; 3] as *mut c_void,
            &mut v_nchy as *mut [u32; 3] as *mut c_void,
            &mut v_schx as *mut i32 as *mut c_void,
            &mut v_schy as *mut i32 as *mut c_void,
            &mut v_schdst as *mut i32 as *mut c_void,
            &mut v_sratio as *mut [u32; 3] as *mut c_void,
            &mut v_nspy as *mut [u32; 3] as *mut c_void,
            &mut v_sspx as *mut i32 as *mut c_void,
            &mut v_sspy as *mut i32 as *mut c_void,
            &mut v_sspdst as *mut i32 as *mut c_void,
            &mut v_ntj as *mut [u32; 3] as *mut c_void,
            &mut v_ntizw as *mut [u32; 3] as *mut c_void,
            &mut v_tdst as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                func,
                ntj as u32,
                nti as u32,
                1,
                32,
                8,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_q4k launch failed: CUresult={rc} rows={rows} cols={cols} width={width} j={j}");
            }
            rc == 0
        }
    }


    /// q5_K x q8_1_mmq(DS4) tiled tensor-core GEMM — dense attention-output
    /// projections. SRAM stride 76 ints (Q8_1 layout, mmq-config.cuh).
    pub fn mmq_q5k(
        &self,
        x: *mut c_void,
        y: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> bool {
        if width == 0 || rows == 0 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let (j, func) = if width <= 8 {
            (8usize, self.mmq5_j8)
        } else if width <= 16 {
            (16usize, self.mmq5_j16)
        } else {
            (32usize, self.mmq5_j32)
        };
        if func.is_null() {
            return false;
        }
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };

        let blocks_per_row = cols / 256;
        let ntj = width.div_ceil(j);
        let nti = rows / 128;
        if nti > 65535 {
            return false;
        }

        let nbs_ids = j * 4;
        let nbs_x = 128 * 76 * 4;
        let nbs_y = j * 144;
        let nbs_y_pad = nbs_y.div_ceil(1024) * 1024;
        let shared = (nbs_ids + nbs_x + nbs_y_pad) as u32;

        let fd_blocks = mmq_fastdiv(blocks_per_row as u32);
        let fd_one = mmq_fastdiv(1);
        let fd_ntj = mmq_fastdiv(ntj as u32);
        let zero3 = [0u32; 3];

        let mut p_x = x as usize;
        let mut p_xgate = 0usize;
        let mut p_y = y as usize;
        let mut p_ids = 0usize;
        let mut p_spec = 0usize;
        let mut p_dst = dst as usize;
        let mut p_fixup = 0usize;
        let mut p_yscale = 0usize;
        let mut v_gluop = 0i32;
        let mut v_glulim = 0.0f32;
        let mut p_xscale = 0usize;
        let mut p_gscale = 0usize;
        let mut v_bpne = fd_blocks;
        let mut v_nrows = rows as i32;
        let mut v_ncolsdst = width as i32;
        let mut v_srowx = blocks_per_row as i32;
        let mut v_ncolsy = width as i32;
        let mut v_scoldst = rows as i32;
        let mut v_ratio = fd_one;
        let mut v_nchy = fd_one;
        let mut v_schx = (blocks_per_row * rows) as i32;
        let mut v_schy = (width * ((cols + 511) & !511) * 36 / (32 * 4)) as i32;
        let mut v_schdst = (rows * width) as i32;
        let mut v_sratio = fd_one;
        let mut v_nspy = fd_one;
        let mut v_sspx = v_schx;
        let mut v_sspy = v_schy;
        let mut v_sspdst = v_schdst;
        let mut v_ntj = fd_ntj;
        let mut v_ntizw = zero3;
        let mut v_tdst = 0i32; // GGML_TYPE_F32

        let mut params: [*mut c_void; 31] = [
            &mut p_x as *mut usize as *mut c_void,
            &mut p_xgate as *mut usize as *mut c_void,
            &mut p_y as *mut usize as *mut c_void,
            &mut p_ids as *mut usize as *mut c_void,
            &mut p_spec as *mut usize as *mut c_void,
            &mut p_dst as *mut usize as *mut c_void,
            &mut p_fixup as *mut usize as *mut c_void,
            &mut p_yscale as *mut usize as *mut c_void,
            &mut v_gluop as *mut i32 as *mut c_void,
            &mut v_glulim as *mut f32 as *mut c_void,
            &mut p_xscale as *mut usize as *mut c_void,
            &mut p_gscale as *mut usize as *mut c_void,
            &mut v_bpne as *mut [u32; 3] as *mut c_void,
            &mut v_nrows as *mut i32 as *mut c_void,
            &mut v_ncolsdst as *mut i32 as *mut c_void,
            &mut v_srowx as *mut i32 as *mut c_void,
            &mut v_ncolsy as *mut i32 as *mut c_void,
            &mut v_scoldst as *mut i32 as *mut c_void,
            &mut v_ratio as *mut [u32; 3] as *mut c_void,
            &mut v_nchy as *mut [u32; 3] as *mut c_void,
            &mut v_schx as *mut i32 as *mut c_void,
            &mut v_schy as *mut i32 as *mut c_void,
            &mut v_schdst as *mut i32 as *mut c_void,
            &mut v_sratio as *mut [u32; 3] as *mut c_void,
            &mut v_nspy as *mut [u32; 3] as *mut c_void,
            &mut v_sspx as *mut i32 as *mut c_void,
            &mut v_sspy as *mut i32 as *mut c_void,
            &mut v_sspdst as *mut i32 as *mut c_void,
            &mut v_ntj as *mut [u32; 3] as *mut c_void,
            &mut v_ntizw as *mut [u32; 3] as *mut c_void,
            &mut v_tdst as *mut i32 as *mut c_void,
        ];
        unsafe {
            let rc = cu_launch(
                func,
                ntj as u32,
                nti as u32,
                1,
                32,
                8,
                1,
                shared,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_DEBUG") && rc != 0 {
                eprintln!("[gpu] mmq_q5k launch failed: CUresult={rc} rows={rows} cols={cols} width={width} j={j}");
            }
            rc == 0
        }
    }

    /// Whether a device GEMV kernel exists for this tensor type — checks the
    /// actual function handle, not just the name mapping: a module missing
    /// one dtype's GEMV must not claim support for it.
    pub fn supports_dtype(&self, dtype: u32) -> bool {
        self.ptx_ready
            && kernel_name(dtype)
                .map(|(n, _)| self.has_kernel(n))
                .unwrap_or(false)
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

    pub fn budget_mb(&self) -> usize {
        self.budget / 1048576
    }

    /// Highest accounted device bytes since startup (MB).
    pub fn highwater_mb(&self) -> usize {
        self.highwater.load(Ordering::Relaxed) / 1048576
    }

    /// Accounted device bytes right now.
    pub fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// Physical free VRAM right now according to the driver, as opposed to
    /// the accounting-based `budget - used`: catches every consumer that the
    /// accounting does not know about (driver overhead, other allocators).
    pub fn free_vram_bytes(&self) -> usize {
        let mut free_b = 0usize;
        let mut total = 0usize;
        unsafe {
            if (self.mem_get_info)(&mut free_b, &mut total) == 0 { free_b } else { 0 }
        }
    }

    pub fn highwater_bytes(&self) -> usize {
        self.highwater.load(Ordering::Relaxed)
    }

    fn reserve(&self, bytes: usize) -> bool {
        let mut cur = self.used.load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(bytes) {
                Some(v) if v <= self.budget => v,
                _ => return false,
            };
            match self.used.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.highwater.fetch_max(next, Ordering::Relaxed);
                    return true;
                }
                Err(now) => cur = now,
            }
        }
    }

    /// Reserve budget and allocate; rolls the accounting back on malloc
    /// failure. Every scratch buffer goes through here so `used`/`highwater`
    /// see the real footprint.
    fn cached_alloc(&self, bytes: usize) -> Option<*mut c_void> {
        if !self.reserve(bytes) {
            return None;
        }
        match self.alloc_raw(bytes) {
            Some(p) => Some(p),
            None => {
                self.used.fetch_sub(bytes, Ordering::Relaxed);
                None
            }
        }
    }

    fn cached_free(&self, ptr: *mut c_void, bytes: usize) {
        if !ptr.is_null() {
            unsafe { (self.free)(ptr) };
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    pub fn alloc_raw(&self, bytes: usize) -> Option<*mut c_void> {
        if CUDA_CAPTURING.load(Ordering::Relaxed) {
            eprintln!("[capbug] alloc_raw {} bytes DURING CAPTURE", bytes);
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: cudaMalloc writes the pointer; on error it stays null.
        let rc = unsafe { (self.malloc)(&mut p, bytes) };
        if rc != 0 || p.is_null() {
            None
        } else {
            Some(p)
        }
    }

    /// Raw device allocation with ownership/lifetime management but without
    /// the global cache-budget accounting of `alloc_buf`: the expert cache is
    /// budgeted separately in qwen4exp and must not consume the dense-tensor
    /// budget as well.
    pub fn alloc_raw_owned(&self, bytes: usize) -> Option<DevBuf> {
        let ptr = self.alloc_raw(bytes)?;
        Some(DevBuf {
            ptr,
            bytes,
            free: self.free,
            used: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    pub fn upload_raw(&self, bytes: &[u8]) -> Option<*mut c_void> {
        let need = bytes.len();
        if CUDA_CAPTURING.load(Ordering::Relaxed) {
            eprintln!("[capbug] upload_raw {} bytes DURING CAPTURE", need);
        }
        // Bulk uploads go through the pinned double-buffered pipeline: the
        // pageable synchronous copy below measures ~2 GB/s aggregate under
        // parallel preload (driver bounce-buffer serialization), while the
        // staged path overlaps the mmap page-in with copy-engine DMA and
        // scales across threads. Small tensors keep the cheap direct copy —
        // the pipeline setup only pays at chunk sizes.
        if need >= (4 << 20) && !CUDA_CAPTURING.load(Ordering::Relaxed) {
            if let Some(st) = self.staged_acquire() {
                let r = self.upload_raw_staged(&st, bytes);
                self.staged_recycle(st);
                if r.is_some() {
                    return r;
                }
            }
        }
        if !self.reserve(need) {
            return None;
        }
        let ptr = match self.alloc_raw(need) {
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

    /// Allocate a staged-upload context: private non-blocking stream plus two
    /// pinned slots of `chunk` bytes. Returns None when any piece is missing;
    /// callers then fall back to the plain pageable upload.
    pub fn staged_new(&self, chunk: usize) -> Option<StagedUpload> {
        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[staged-new] memcpy_async={} evt_record={}",
                self.memcpy_async.is_some(), self.evt_record.is_some());
        }
        self.memcpy_async?;
        self.evt_record?;
        let stream = match self.create_stream() {
            Some(s) => s,
            None => {
                if dbg_flag("TENSORHIVE_GPU_DEBUG") { eprintln!("[staged-new] create_stream failed"); }
                return None;
            }
        };
        let s0 = self.pinned_alloc(chunk);
        let s1 = self.pinned_alloc(chunk);
        if s0.is_null() || s1.is_null() {
            if dbg_flag("TENSORHIVE_GPU_DEBUG") { eprintln!("[staged-new] pinned_alloc failed s0={} s1={}", s0.is_null(), s1.is_null()); }
            self.pinned_free(s0);
            self.pinned_free(s1);
            return None;
        }
        let e0 = self.evt_new();
        let e1 = self.evt_new();
        if e0.is_null() || e1.is_null() {
            if dbg_flag("TENSORHIVE_GPU_DEBUG") { eprintln!("[staged-new] evt_new failed"); }
            self.pinned_free(s0);
            self.pinned_free(s1);
            return None;
        }
        Some(StagedUpload { stream, slots: [s0, s1], evts: [e0, e1], chunk })
    }

    /// Release the pinned slots and events of a staging context. The stream
    /// is left to the context teardown at process exit — cuStreamDestroy is
    /// not in the loaded symbol set.
    pub fn staged_destroy(&self, st: StagedUpload) {
        self.pinned_free(st.slots[0]);
        self.pinned_free(st.slots[1]);
        if let Some(f) = self.evt_destroy {
            for e in st.evts {
                if !e.is_null() {
                    unsafe { f(e) };
                }
            }
        }
    }

    /// Check out a staging pipeline from the recycle pool, creating one when
    /// empty. Pooled instances are thread-confined by construction: only the
    /// holder touches its slots.
    pub fn staged_acquire(&self) -> Option<StagedUpload> {
        if let Ok(mut pool) = self.staged_pool.lock() {
            if let Some(st) = pool.pop() {
                return Some(st);
            }
        }
        self.staged_new(8 << 20)
    }

    /// Return a staging pipeline to the pool; excess instances are destroyed
    /// so pinned memory stays bounded.
    pub fn staged_recycle(&self, st: StagedUpload) {
        let mut destroy = false;
        match self.staged_pool.lock() {
            Ok(mut pool) => {
                if pool.len() < 6 {
                    pool.push(st);
                    return;
                }
                destroy = true;
            }
            Err(_) => destroy = true,
        }
        if destroy {
            self.staged_destroy(st);
        }
    }

    /// Upload through the pinned staging pipeline: the CPU copies a chunk
    /// into one pinned slot while the copy engine DMAs the other. Pageable
    /// synchronous copies aggregate ~2 GB/s under parallel preload (driver
    /// bounce-buffer serialization); the staged path overlaps the mmap
    /// page-in with gen5 DMA and scales with the preload threads.
    pub fn upload_raw_staged(&self, st: &StagedUpload, bytes: &[u8]) -> Option<*mut c_void> {
        let need = bytes.len();
        if CUDA_CAPTURING.load(Ordering::Relaxed) {
            eprintln!("[capbug] upload_raw_staged {} bytes DURING CAPTURE", need);
        }
        if !self.reserve(need) {
            return None;
        }
        let ta = std::time::Instant::now();
        let ptr = match self.alloc_raw(need) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(need, Ordering::Relaxed);
                return None;
            }
        };
        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[staged] alloc {} MB took {:.1} ms", need >> 20, ta.elapsed().as_nanos() as f64 / 1e6);
        }
        let mut ok = true;
        let prof = dbg_flag("TENSORHIVE_GPU_DEBUG");
        let mut t_alloc = std::time::Instant::now();
        let _ = &mut t_alloc;
        let mut nchunks_copy = 0u128;
        let mut nchunks_wait = 0u128;
        let mut nchunks_dma = 0u128;
        let nchunks = need.div_ceil(st.chunk);
        for i in 0..nchunks {
            let off = i * st.chunk;
            let len = st.chunk.min(need - off);
            let slot = i & 1;
            let tw = std::time::Instant::now();
            if i >= 2 {
                if std::env::var("TENSORHIVE_STAGED_SYNC").is_ok() {
                    if !self.sync_stream(st.stream) {
                        ok = false;
                        break;
                    }
                } else {
                    while !self.evt_query(st.evts[slot]) {
                        std::hint::spin_loop();
                    }
                }
            }
            nchunks_wait += tw.elapsed().as_nanos();
            let tc = std::time::Instant::now();
            // SAFETY: the slot is `chunk` bytes, len <= chunk, and the slot is
            // idle per the event wait above. Source slice outlives the copy.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(off), st.slots[slot] as *mut u8, len) };
            nchunks_copy += tc.elapsed().as_nanos();
            let dst = (ptr as usize + off) as *mut c_void;
            let td = std::time::Instant::now();
            if !self.memcpy_async_htod(dst, st.slots[slot] as *const c_void, len, st.stream) {
                ok = false;
                break;
            }
            if let Some(f) = self.evt_record {
                unsafe { f(st.evts[slot], st.stream) };
            }
            nchunks_dma += td.elapsed().as_nanos();
        }
        let ts = std::time::Instant::now();
        if ok {
            ok = self.sync_stream(st.stream);
        }
        if prof {
            eprintln!("[staged] {} MB: cpu-copy {:.1} ms wait {:.1} ms dma-enq {:.1} ms final-sync {:.1} ms",
                need >> 20,
                nchunks_copy as f64 / 1e6, nchunks_wait as f64 / 1e6,
                nchunks_dma as f64 / 1e6, ts.elapsed().as_nanos() as f64 / 1e6);
        }
        if !ok {
            unsafe { (self.free)(ptr) };
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        Some(ptr)
    }

    /// Dequantize weights into an f16 VRAM buffer on the GPU. Falls back to
    /// the CPU path (None) for types without a dequant kernel.
    fn upload_f16_gpu(&self, bytes: &[u8], dtype: u32, n: usize) -> Option<*mut c_void> {
        use quant::*;
        let (kname, block, threads) = match dtype {
            GGML_TYPE_Q4_K => ("dequant_q4_k_f16", 144usize, 256u32),
            GGML_TYPE_Q6_K => ("dequant_q6_k_f16", 210, 256),
            GGML_TYPE_Q8_0 => ("dequant_q8_0_f16", 34, 32),
            _ => return None,
        };
        let func = *self.kernels.get(kname)?;
        let cu_launch = self.cu_launch?;
        let bs = quant::block_size(dtype)?;
        if n % bs != 0 || bytes.len() < n / bs * block {
            return None;
        }
        let nblocks = n / bs;
        let need = n.checked_mul(2)?;
        if !self.reserve(need) {
            return None;
        }
        let dst = match self.alloc_raw(need) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(need, Ordering::Relaxed);
                return None;
            }
        };
        // Transient source copy: the quantized bytes must be on the device.
        if !self.reserve(bytes.len()) {
            unsafe { (self.free)(dst) };
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        let src = match self.alloc_raw(bytes.len()) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(bytes.len(), Ordering::Relaxed);
                unsafe { (self.free)(dst) };
                self.used.fetch_sub(need, Ordering::Relaxed);
                return None;
            }
        };
        let rc = unsafe {
            (self.memcpy)(src, bytes.as_ptr() as *const c_void, bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE)
        };
        let ok = rc == 0 && {
            let mut a_src = src;
            let mut a_dst = dst;
            let mut args = [Self::arg_ptr(&mut a_src), Self::arg_ptr(&mut a_dst)];
            unsafe {
                cu_launch(func, nblocks as u32, 1, 1, threads, 1, 1, 0,
                    self.stream, args.as_mut_ptr(), std::ptr::null_mut()) == 0
            }
        };
        unsafe { (self.free)(src) };
        self.used.fetch_sub(bytes.len(), Ordering::Relaxed);
        if !ok {
            unsafe { (self.free)(dst) };
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        Some(dst)
    }

    fn upload_f16(&self, bytes: &[u8], dtype: u32, n: usize) -> Option<*mut c_void> {
        if let Some(p) = self.upload_f16_gpu(bytes, dtype, n) {
            return Some(p);
        }
        let need = n.checked_mul(2)?;
        if !self.reserve(need) {
            return None;
        }
        let mut host = vec![f16::ZERO; n];
        if quant::dequant_to_f16_par(dtype, bytes, &mut host).is_err() {
            self.used.fetch_sub(need, Ordering::Relaxed);
            return None;
        }
        let ptr = match self.alloc_raw(need) {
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

    /// Scratch for [batch, cols] Q8 activations during prefill.
    fn ensure_batch_scratch(&self, s: &mut Scratch, batch_cols: usize, batch_nb: usize) -> bool {
        let need_d = batch_nb * 4;
        if s.cap_bq >= batch_cols && s.cap_bq_d >= need_d {
            return true;
        }
        self.cached_free(s.bq8, s.cap_bq);
        self.cached_free(s.bq8d, s.cap_bq_d);
        s.bq8 = std::ptr::null_mut();
        s.bq8d = std::ptr::null_mut();
        s.cap_bq = 0;
        s.cap_bq_d = 0;
        let Some(q) = self.cached_alloc(batch_cols) else { return false; };
        s.bq8 = q;
        s.cap_bq = batch_cols;
        let Some(d) = self.cached_alloc(need_d) else {
            self.cached_free(s.bq8, s.cap_bq);
            s.bq8 = std::ptr::null_mut();
            s.cap_bq = 0;
            return false;
        };
        s.bq8d = d;
        s.cap_bq_d = need_d;
        true
    }

    /// Staging buffers for the attention f16 operands: three buffers of at
    /// least `bytes` each (q, k, v copies).
    fn ensure_attn_scratch(&self, s: &mut Scratch, bytes: usize) -> bool {
        if s.cap_a16 >= bytes {
            return true;
        }
        for p in [s.aq16, s.ak16, s.av16] {
            self.cached_free(p, s.cap_a16);
        }
        s.aq16 = std::ptr::null_mut();
        s.ak16 = std::ptr::null_mut();
        s.av16 = std::ptr::null_mut();
        s.cap_a16 = 0;
        let a = self.cached_alloc(bytes);
        let b = if a.is_some() { self.cached_alloc(bytes) } else { None };
        let c = if b.is_some() { self.cached_alloc(bytes) } else { None };
        match (a, b, c) {
            (Some(a), Some(b), Some(c)) => {
                s.aq16 = a;
                s.ak16 = b;
                s.av16 = c;
                s.cap_a16 = bytes;
                true
            }
            (a, b, c) => {
                for q in [a, b, c] {
                    if let Some(p) = q {
                        self.cached_free(p, bytes);
                    }
                }
                false
            }
        }
    }

    /// Free the single-vector scratch group so it can be reallocated in one
    /// piece under the budget.
    fn reset_scratch_x(&self, s: &mut Scratch) {
        let nb = s.cap_x / 32 + 1;
        self.cached_free(s.x, s.cap_x * 4);
        self.cached_free(s.x16, s.cap_x * 2);
        self.cached_free(s.q8, s.cap_x);
        self.cached_free(s.q8d, nb * 4);
        self.cached_free(s.q8s, nb * 4);
        s.x = std::ptr::null_mut();
        s.x16 = std::ptr::null_mut();
        s.q8 = std::ptr::null_mut();
        s.q8d = std::ptr::null_mut();
        s.q8s = std::ptr::null_mut();
        s.cap_x = 0;
    }

    fn ensure_scratch(&self, s: &mut Scratch, cols: usize, rows: usize) -> bool {
        if s.cap_x < cols {
            self.reset_scratch_x(s);
            let nb = cols / 32 + 1;
            let allocs = [cols * 4, cols * 2, cols, nb * 4, nb * 4];
            let mut ptrs = [std::ptr::null_mut::<c_void>(); 5];
            for (i, &bytes) in allocs.iter().enumerate() {
                match self.cached_alloc(bytes) {
                    Some(p) => ptrs[i] = p,
                    None => {
                        for (j, &b) in allocs[..i].iter().enumerate() {
                            self.cached_free(ptrs[j], b);
                        }
                        return false;
                    }
                }
            }
            s.x = ptrs[0];
            s.x16 = ptrs[1];
            s.q8 = ptrs[2];
            s.q8d = ptrs[3];
            s.q8s = ptrs[4];
            s.cap_x = cols;
        }
        if s.cap_y < rows {
            self.cached_free(s.y, s.cap_y * 4);
            s.y = std::ptr::null_mut();
            s.cap_y = 0;
            match self.cached_alloc(rows * 4) {
                Some(p) => s.y = p,
                None => return false,
            }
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
                    if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                        eprintln!("[gpu] raw upload {name} failed");
                    }
                    return None;
                }
            };
            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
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
        MV_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        // Pinned staging both ways: a pageable sync memcpy on WDDM costs a
        // kernel-mode round trip with pipeline-flush semantics (~20us up,
        // ~70us down per call), while async copies from/to pinned memory are
        // fire-and-forget DMA folded into the single sync point below.
        // Measured WDDM behavior: small async DMA copies on the compute stream
        // cost MORE than the pageable sync memcpys they replace (the driver
        // fast-paths small synchronous copies), so the pinned path is opt-in
        // only. A/B: u5+s11+d19 ms/tok sync vs u4.6+s28+d31 pinned-async.
        let use_pinned = std::env::var_os("TENSORHIVE_PINNED_MV").is_some()
            && self.memcpy_async.is_some()
            && self.ensure_host_scratch(&mut s, cols, count);
        let rc = if use_pinned {
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), s.hx as *mut f32, cols);
                (self.memcpy_async.unwrap())(
                    s.x,
                    s.hx,
                    cols * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                )
            }
        } else {
            unsafe {
                (self.memcpy)(
                    s.x,
                    x.as_ptr() as *const c_void,
                    cols * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            }
        };
        MV_UPL_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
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
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        // Split-K kernels take one block per row; the others pack 4 rows per
        // block (one warp each).
        // rb2 kernels pack two rows per 8-warp block: half the grid, 256 threads.
        let rb2 = kname == "gemv_tq1_0_splitk_rb2";
        let grid = if rb2 {
            ((count as u32) + 1) / 2
        } else if is_splitk(kname) {
            count as u32
        } else {
            ((count as u32) + warps - 1) / warps
        };
        // SAFETY: argument array matches the kernel signature in kernels.cu.
        let rc = unsafe {
            cu_launch(
                func,
                grid,
                1,
                1,
                if rb2 { 256 } else { warps * 32 },
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                eprintln!("[gpu] cuLaunchKernel {kname} failed: CUresult={rc}");
            }
            return None;
        }
        // Enqueue the result download right behind the kernel: the copies are
        // stream-ordered, so a single sync covers launch + DMA. With pageable
        // downloads this needed two round trips through the driver.
        let mut out = vec![0f32; count];
        let td = std::time::Instant::now();
        if use_pinned {
            let rc2 = unsafe {
                (self.memcpy_async.unwrap())(
                    s.hy,
                    s.y,
                    count * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream,
                )
            };
            if rc2 != 0 {
                return None;
            }
        }
        let t_sync = std::time::Instant::now();
        if unsafe { (self.sync)() } != 0 {
            return None;
        }
        MV_SYNC_NS.fetch_add(t_sync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if dbg_flag("TENSORHIVE_GPU_TIME") {
            let ms = t_sync.elapsed().as_secs_f64() * 1000.0;
            if ms > 0.15 {
                eprintln!("[gpu-time] {name} {kname} {rows}x{cols} {ms:.2} ms");
            }
        }
        // Pinned sync download experiment: plain cudaMemcpy into pinned memory
        // skips the driver bounce-buffer staging that pageable copies pay, but
        // unlike the async variant it does not add a stream operation.
        let use_psync = std::env::var_os("TENSORHIVE_NOPINNED_SYNC").is_none()
            && self.ensure_host_scratch(&mut s, 0, count);
        let ok = if use_pinned {
            unsafe { std::ptr::copy_nonoverlapping(s.hy as *const f32, out.as_mut_ptr(), count) };
            true
        } else if use_psync {
            let rc = unsafe {
                (self.memcpy)(
                    s.hy,
                    s.y,
                    count * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            if rc == 0 {
                unsafe { std::ptr::copy_nonoverlapping(s.hy as *const f32, out.as_mut_ptr(), count) };
            }
            rc == 0
        } else {
            let rc = unsafe {
                (self.memcpy)(
                    out.as_mut_ptr() as *mut c_void,
                    s.y,
                    count * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            rc == 0
        };
        MV_DNL_NS.fetch_add(td.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if !ok {
            return None;
        }
        Some(out)
    }

    /// Grow the pinned host staging buffers to fit one activation upload and
    /// one result download. Pinned memory bypasses the driver's bounce
    /// buffering, which is where most of the per-matvec latency lives.
    fn ensure_host_scratch(&self, s: &mut Scratch, cols: usize, rows: usize) -> bool {
        if s.cap_hx < cols * 4 {
            if !s.hx.is_null() {
                self.pinned_free(s.hx);
                s.hx = std::ptr::null_mut();
                s.cap_hx = 0;
            }
            let nb = (cols * 4).max(1 << 16);
            let p = self.pinned_alloc(nb);
            if p.is_null() {
                return false;
            }
            s.hx = p;
            s.cap_hx = nb;
        }
        if s.cap_hy < rows * 4 {
            if !s.hy.is_null() {
                self.pinned_free(s.hy);
                s.hy = std::ptr::null_mut();
                s.cap_hy = 0;
            }
            let nb = (rows * 4).max(1 << 16);
            let p = self.pinned_alloc(nb);
            if p.is_null() {
                return false;
            }
            s.hy = p;
            s.cap_hy = nb;
        }
        true
    }

    /// Launch several independent quant gemvs that share one activation
    /// vector behind a single device sync. Per-matvec WDDM round trips cost
    /// ~130us each; batching removes all but one. Outputs are laid out
    /// contiguously in the scratch y buffer in request order and downloaded
    /// in a single copy.
    ///
    /// Each request: (name, rows, cols, dtype, bytes). Returns None when any
    /// weight cannot be resident or lacks a quant kernel — callers fall back
    /// to the per-matvec path.
    pub fn matvec_batch(
        &self,
        reqs: &[(&str, usize, usize, u32, &[u8])],
        x: &[f32],
    ) -> Option<Vec<Vec<f32>>> {
        if reqs.is_empty() {
            return Some(Vec::new());
        }
        let cu_launch = self.cu_launch?;
        // resolve kernels and weights first; any failure aborts the batch
        let mut resolved: Vec<(DevTensor, *mut c_void, usize, usize, bool)> = Vec::with_capacity(reqs.len());
        let mut total_rows = 0usize;
        let mut max_cols = 0usize;
        let dbg_mv = dbg_flag("TENSORHIVE_GPU_DEBUG");
        for &(name, rows, cols, dtype, bytes) in reqs {
            if x.len() != cols {
                if dbg_mv { eprintln!("[mv-fail] {name}: x.len {} != cols {cols}", x.len()); }
                return None;
            }
            let (kname, block_bytes) = match kernel_name(dtype) {
                Some(v) => v,
                None => { if dbg_mv { eprintln!("[mv-fail] {name}: no kernel dtype {dtype}"); } return None; }
            };
            let func = match self.kernels.get(kname) {
                Some(f) => *f,
                None => { if dbg_mv { eprintln!("[mv-fail] {name}: kernel {kname} not loaded"); } return None; }
            };
            let w = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::Quant) {
                Some(w) => w,
                None => { if dbg_mv { eprintln!("[mv-fail] {name}: weight_ref failed"); } return None; }
            };
            if w.rows != rows || w.cols != cols {
                return None;
            }
            let nb = quant::nbytes(dtype, cols).ok()? / block_bytes;
            let _ = nb;
            resolved.push((w, func, rows, cols, is_splitk(kname)));
            total_rows += rows;
            max_cols = max_cols.max(cols);
        }
        let mut s = self.scratch.lock().ok()?;
        if !self.ensure_scratch(&mut s, max_cols, total_rows) {
            if dbg_mv { eprintln!("[mv-fail] scratch alloc cols {max_cols} rows {total_rows}"); }
            return None;
        }
        // single activation upload
        let t_upl = std::time::Instant::now();
        let rc = unsafe {
            (self.memcpy)(
                s.x,
                x.as_ptr() as *const c_void,
                max_cols * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        MV_UPL_NS.fetch_add(t_upl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if rc != 0 {
            return None;
        }
        let t_lch = std::time::Instant::now();
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let mut y_off = 0usize;
        for (w, func, rows, cols, splitk) in resolved.iter().map(|(w, f, r, c, sk)| (w, *f, r, c, *sk)) {
            let mut a_w = w.ptr;
            let mut a_x = s.x;
            let mut a_y = unsafe { (s.y as *mut u8).add(y_off * 4) } as *mut c_void;
            let mut a_rows = *rows as i32;
            let mut a_cols = *cols as i32;
            let mut a_rb = w.row_bytes as i32;
            let mut a_nb = w.nblocks as i32;
            let mut args: [*mut c_void; 7] = [
                &mut a_w as *mut *mut c_void as *mut c_void,
                &mut a_x as *mut *mut c_void as *mut c_void,
                &mut a_y as *mut *mut c_void as *mut c_void,
                &mut a_rows as *mut i32 as *mut c_void,
                &mut a_cols as *mut i32 as *mut c_void,
                &mut a_rb as *mut i32 as *mut c_void,
                &mut a_nb as *mut i32 as *mut c_void,
            ];
            // Split-K kernels take one block per row; the others pack 4 rows
            // per block (one warp each) — same rule as matvec_quant.
            let grid = if splitk {
                *rows as u32
            } else {
                ((*rows as u32) + warps - 1) / warps
            };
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
                    self.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                if dbg_mv { eprintln!("[mv-fail] launch rc={rc}"); }
                return None;
            }
            y_off += rows;
        }
        MV_LCH_NS.fetch_add(t_lch.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_sync = std::time::Instant::now();
        if unsafe { (self.sync)() } != 0 {
            return None;
        }
        MV_SYNC_NS.fetch_add(t_sync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_dnl = std::time::Instant::now();
        // single contiguous download, then split per request
        let mut flat = vec![0f32; total_rows];
        let rc = unsafe {
            (self.memcpy)(
                flat.as_mut_ptr() as *mut c_void,
                s.y,
                total_rows * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        MV_DNL_NS.fetch_add(t_dnl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MV_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if rc != 0 {
            return None;
        }
        let mut outs = Vec::with_capacity(reqs.len());
        let mut off = 0usize;
        for (_, _, rows, _, _) in &resolved {
            outs.push(flat[off..off + rows].to_vec());
            off += rows;
        }
        if std::env::var("TENSORHIVE_GPU_CHECK").is_ok() {
            for (i, &(name, rows, cols, dtype, bytes)) in reqs.iter().enumerate() {
                self.check(name, rows, cols, dtype, bytes, x, &outs[i]);
            }
        }
        Some(outs)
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
                let w = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::F16) {
            Some(w) => w,
            None => return None,
        };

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
        let gemm = match self.gemm {
            Some(g) if !self.handle.is_null() => g,
            _ => return None,
        };
        let rc = unsafe {
            gemm(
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
        if let Some((mut kname, block_bytes)) = kernel_name(dtype) {
            if self.q8v2_eligible(dtype, rows, cols) {
                kname = "gemv_q8_0_v2";
            }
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

    // ------------------- device-resident forward primitives -------------------
    //
    // These operate on `DevBuf` allocations and never copy activations back
    // to the host, so a whole token can be enqueued with one sync.

    /// Allocate a device buffer. Small activation buffers are not counted
    /// against the weight-cache budget; the caller keeps them for the engine's
    /// lifetime.
    pub fn alloc_buf(&self, bytes: usize) -> Option<DevBuf> {
        // Activation/KV buffers count against the same budget as weights,
        // otherwise --vram-share would only limit half of the VRAM use.
        if !self.reserve(bytes) {
            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                eprintln!("[alloc] reserve failed for {bytes} bytes, used {} MB, budget {} MB",
                    self.used.load(Ordering::Relaxed) / 1048576, self.budget / 1048576);
            }
            return None;
        }
        let ptr = match self.alloc_raw(bytes) {
            Some(p) => p,
            None => {
                if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                    eprintln!("[alloc] cudaMalloc failed for {bytes} bytes");
                }
                self.used.fetch_sub(bytes, Ordering::Relaxed);
                return None;
            }
        };
        Some(DevBuf {
            ptr,
            bytes,
            free: self.free,
            used: self.used.clone(),
        })
    }

    pub fn upload(&self, dst: &DevBuf, src: &[f32]) -> bool {
        if CUDA_CAPTURING.load(Ordering::Relaxed) {
            eprintln!("[capbug] upload {} floats DURING CAPTURE", src.len());
        }
        if src.len() * 4 > dst.bytes {
            return false;
        }
        unsafe {
            (self.memcpy)(
                dst.ptr,
                src.as_ptr() as *const c_void,
                src.len() * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ) == 0
        }
    }

    /// Raw byte upload (e.g. zeroing an int8 buffer before first use).
    /// Synchronous host-to-device copy into a raw device allocation.
    /// Blocks until the bytes have fully landed; safe to consume from any
    /// stream afterwards.
    pub fn upload_bytes_raw(&self, dst: *mut c_void, src: &[u8]) -> bool {
        if dst.is_null() {
            return false;
        }
        unsafe {
            (self.memcpy)(
                dst,
                src.as_ptr() as *const c_void,
                src.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ) == 0
        }
    }

    pub fn upload_bytes(&self, dst: &DevBuf, src: &[u8]) -> bool {
        if src.len() > dst.bytes {
            return false;
        }
        unsafe {
            (self.memcpy)(
                dst.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ) == 0
        }
    }

    pub fn download(&self, src: &DevBuf, dst: &mut [f32]) -> bool {
        if dst.len() * 4 > src.bytes {
            return false;
        }
        unsafe {
            (self.memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr,
                dst.len() * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ) == 0
        }
    }

    pub fn sync_dev_public(&self) -> bool { self.sync_dev() }
    pub fn sync_dev(&self) -> bool {
        // A/B measurable: stream sync is semantically sufficient (all decode
        // work is on one stream) and on some WDDM stacks measurably cheaper
        // than a full device sync.
        if std::env::var_os("TENSORHIVE_STREAMSYNC").is_some() {
            if let Some(f) = self.stream_sync {
                return unsafe { f(self.stream) == 0 };
            }
        }
        // Spin-sync: WDDM blocking syncs release with ~0.5-2 ms granularity
        // after the work actually completes, which dominates the speculative
        // round-trip latency. An event query poll detects completion within
        // microseconds at the cost of one busy core. Default on; disable with
        // TENSORHIVE_NO_SPINSYNC.
        if std::env::var_os("TENSORHIVE_NO_SPINSYNC").is_none()
            && self.evt_record.is_some()
            && self.evt_query.is_some()
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static SPIN_EVT: AtomicUsize = AtomicUsize::new(0);
            let mut ev = SPIN_EVT.load(Ordering::Relaxed);
            if ev == 0 {
                let e = self.evt_new();
                if !e.is_null() {
                    SPIN_EVT.store(e as usize, Ordering::Relaxed);
                    ev = e as usize;
                }
            }
            if ev != 0 {
                let e = ev as *mut c_void;
                self.evt_mark(e);
                let mut spins = 0u32;
                loop {
                    if self.evt_query(e) {
                        return true;
                    }
                    spins += 1;
                    if spins & 0xFF == 0 {
                        std::thread::yield_now();
                    }
                }
            }
        }
        unsafe { (self.sync)() == 0 }
    }

    /// Force the driver to flush queued work to the GPU without waiting for
    /// completion. On WDDM the user-mode command buffer is otherwise submitted
    /// only at the next sync point, serializing submission latency behind the
    /// wait instead of overlapping it with host-side work.
    pub fn flush_stream(&self) {
        // Stream query invalidates capture (B06: rc=901), and the flush is a
        // pure submission-latency optimization — meaningless mid-capture
        // since nothing executes until the graph replays.
        if CUDA_CAPTURING.load(Ordering::Relaxed) {
            return;
        }
        if let Some(q) = self.stream_query {
            unsafe { q(self.stream) };
        }
    }

    /// User-mode completion probe for the compute stream: true when every
    /// enqueued operation has retired. Spinning on this avoids the kernel-mode
    /// blocking wait that cuStreamSynchronize/cuMemcpy blocking copies imply
    /// on WDDM — the wait itself is identical but the syscall overhead is not.
    pub fn query_stream_done(&self) -> Option<bool> {
        let q = self.stream_query?;
        Some(unsafe { q(self.stream) } == 0)
    }

    /// Main ordered compute stream. Exposed for rare in-stream memcpys that
    /// must capture into the same CUDA graph as the surrounding kernels.
    pub fn compute_stream(&self) -> *mut c_void {
        self.stream
    }

    /// Same flush kick for an arbitrary stream (the split-compute copy
    /// stream: without it WDDM may sit on the enqueued DMA until the sync
    /// point, defeating the overlap the copy was meant to create).
    pub fn flush_stream_raw(&self, stream: *mut c_void) {
        // Unlike flush_stream() this is used only for independent copy streams.
        // Capture runs in ThreadLocal mode, so querying/flushing those streams
        // from worker/watcher threads is legal while the decode thread captures.
        // Suppressing this flush leaves zero-copy admissions unsubmitted in the
        // WDDM user-mode buffer for exactly the interval when devres graphs need
        // them most: the first capture window is spent almost entirely inside
        // layer captures while prior graphs replay.
        if let (Some(q), false) = (self.stream_query, stream.is_null()) {
            unsafe { q(stream) };
        }
    }

    /// Page-locked host memory: sync copies to pageable memory stage through
    /// a driver bounce buffer and pay an extra copy plus latency; pinned
    /// destinations go straight over the wire.
    pub fn pinned_alloc(&self, bytes: usize) -> *mut c_void {
        if let Some(f) = self.host_alloc {
            let mut p: *mut c_void = std::ptr::null_mut();
            // cudaHostAllocDefault = 0
            if unsafe { f(&mut p, bytes, 0) } == 0 {
                return p;
            }
        }
        std::ptr::null_mut()
    }

    #[allow(dead_code)]
    pub fn pinned_free(&self, p: *mut c_void) {
        if let (Some(f), false) = (self.free_host, p.is_null()) {
            unsafe { f(p) };
        }
    }

    /// Pin an existing host allocation for DMA access. On large-page memory
    /// this is the enabler for copy-engine streaming straight out of the RAM
    /// tier: the pages are already non-pageable, registration only wires the
    /// address translation for the copy engine.
    pub fn host_register(&self, p: *mut c_void, bytes: usize) -> i32 {
        if let Some(f) = self.host_register {
            // cudaHostRegisterMapped: registrations already serve copy-engine
            // DMA, and mapping additionally lets kernels read the same slab
            // zero-copy when demand resolution cannot afford to wait for DMA.
            unsafe { f(p, bytes, 2) }
        } else {
            -1
        }
    }

    /// Device-accessible address for a mapped pinned host allocation. This is
    /// not necessarily the host virtual address on WDDM even under UVA.
    pub fn host_device_pointer(&self, p: *mut c_void) -> *mut c_void {
        if let Some(f) = self.host_get_device_pointer {
            let mut out: *mut c_void = std::ptr::null_mut();
            if unsafe { f(&mut out, p, 0) } == 0 {
                return out;
            }
        }
        std::ptr::null_mut()
    }

    #[allow(dead_code)]
    pub fn host_unregister(&self, p: *mut c_void) {
        if let (Some(f), false) = (self.host_unregister, p.is_null()) {
            unsafe { f(p) };
        }
    }

    /// Order `stream` behind the event without any host-side stall: the
    /// split-compute copy stream waits on the main stream's gemv completion
    /// this way before overwriting a ring slot.
    pub fn stream_wait_event(&self, stream: *mut c_void, evt: *mut c_void) -> bool {
        if let (Some(f), false, false) = (self.stream_wait_event, stream.is_null(), evt.is_null()) {
            unsafe { f(stream, evt, 0) == 0 }
        } else {
            false
        }
    }

    /// Record an event on an arbitrary stream (the runtime binding, unlike
    /// evt_mark which is pinned to the main stream).
    pub fn event_record_on(&self, evt: *mut c_void, stream: *mut c_void) -> bool {
        if let (Some(f), false) = (self.event_record_rt, evt.is_null()) {
            unsafe { f(evt, stream) == 0 }
        } else {
            false
        }
    }

    /// Debug helper: copy raw bytes out of an arbitrary device pointer.
    #[doc(hidden)]
    /// Plain synchronous DtoH memcpy into a pinned host buffer. Skips the
    /// pageable bounce-buffer staging; the caller copies out afterwards.
    pub fn download_pin(&self, src: *mut c_void, dst: *mut f32, floats: usize) -> bool {
        unsafe {
            (self.memcpy)(
                dst as *mut c_void,
                src,
                floats * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ) == 0
        }
    }

    pub fn download_ptr(&self, ptr: *mut c_void, dst: &mut [u8]) -> bool {
        unsafe {
            (self.memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                ptr,
                dst.len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ) == 0
        }
    }

    /// Integer GEMV against a raw device weight pointer (expert cache path).
    /// Same kernel selection as gemv_dev_dp4a but the weight is already
    /// resident — the caller owns its lifetime.
    pub fn gemv_dev_dp4a_raw(
        &self,
        wptr: *mut c_void,
        row_bytes: usize,
        nblocks: usize,
        rows: usize,
        cols: usize,
        dtype: u32,
        x: &DevBuf,
        y: &DevBuf,
    ) -> bool {
        let (kname, block_bytes) = match kernel_name_q8(dtype) {
            Some(v) => v,
            None => {
                // Types without a q8-activation kernel (Q2_K, Q3_K, Q5_K…)
                // still run in the expert cache: fall back to the plain
                // float-input gemv on the same raw pointer.
                return self.gemv_dev_raw_float(wptr, rows, cols, dtype, x, y);
            }
        };
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let qf = match self.kernels.get("quantize_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let _ = block_bytes;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_scratch(&mut s, cols, rows) {
            return false;
        }
        let mut a_x = x.ptr();
        let mut a_q = s.q8;
        let mut a_d = s.q8d;
        let mut a_s = s.q8s;
        let mut a_n = cols as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_s),
            Self::arg_i32(&mut a_n),
        ];
        let qwarps = (cols / 32) as u32;
        let qgrid = ((qwarps + 3) / 4).max(1);
        unsafe {
            if cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) != 0 {
                return false;
            }
        }
        let v2name = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 => {
                Some("gemv_q4_k_q8v2")
            }
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => Some("gemv_q6_k_q8v2"),
            t if t == quant::GGML_TYPE_Q2_K && cols % 256 == 0 => Some("gemv_q2_k_q8v2"),
            t if t == quant::GGML_TYPE_Q3_K && cols % 256 == 0 => Some("gemv_q3_k_q8v2"),
            t if t == quant::GGML_TYPE_Q5_K && cols % 256 == 0 => Some("gemv_q5_k_q8v2"),
            _ => None,
        };
        let v2func = v2name.and_then(|n| self.kernels.get(n)).copied();
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let (launch_func, grid, block) = if std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() {
            if let Some(f) = v2func {
                (f, ((rows + 3) / 4).max(1) as u32, 128)
            } else {
                (func, rows.max(1) as u32, warps * 32)
            }
        } else {
            (func, rows.max(1) as u32, warps * 32)
        };
        let mut a_w = wptr;
        let mut a_q8 = s.q8;
        let mut a_q8d = s.q8d;
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        drop(s);
        unsafe {
            cu_launch(
                launch_func, grid, 1, 1, block, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Quantize a device float vector into caller-owned q8 storage, once per
    /// chain. Uses the batch kernel with batch=1; the sum output the kernel
    /// writes is needed only by kernels that apply zero-point corrections —
    /// the dp4a gemv family here does not, so the sums go into a scratch.
    pub fn quantize_q8_ptr(
        &self,
        x: *mut c_void,
        cols: usize,
        q8: *mut c_void,
        q8d: *mut c_void,
    ) -> bool {
        let qf = match self.kernels.get("quantize_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_scratch(&mut s, cols, 1) {
            return false;
        }
        let mut a_x = x;
        let mut a_q = q8;
        let mut a_d = q8d;
        let mut a_s = s.q8s;
        let mut a_n = cols as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_s),
            Self::arg_i32(&mut a_n),
        ];
        let qwarps = (cols / 32) as u32;
        let qgrid = ((qwarps + 3) / 4).max(1);
        drop(s);
        unsafe {
            cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// dp4a gemv against pre-quantized activations — no quantize launch, the
    /// caller owns the q8 layout and shares it across all gemvs in a chain.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dev_q8x_ptr(
        &self,
        wptr: *mut c_void,
        row_bytes: usize,
        nblocks: usize,
        rows: usize,
        cols: usize,
        dtype: u32,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: *mut c_void,
    ) -> bool {
        let (kname, _bb) = match kernel_name_q8(dtype) {
            Some(v) => v,
            None => return false,
        };
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let v2name = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 => {
                Some("gemv_q4_k_q8v2")
            }
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => Some("gemv_q6_k_q8v2"),
            t if t == quant::GGML_TYPE_Q2_K && cols % 256 == 0 => Some("gemv_q2_k_q8v2"),
            t if t == quant::GGML_TYPE_Q3_K && cols % 256 == 0 => Some("gemv_q3_k_q8v2"),
            t if t == quant::GGML_TYPE_Q5_K && cols % 256 == 0 => Some("gemv_q5_k_q8v2"),
            _ => None,
        };
        let v2func = v2name.and_then(|n| self.kernels.get(n)).copied();
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let (launch_func, grid, block) = if std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() {
            if let Some(f) = v2func {
                (f, ((rows + 3) / 4).max(1) as u32, 128)
            } else {
                (func, rows.max(1) as u32, warps * 32)
            }
        } else {
            (func, rows.max(1) as u32, warps * 32)
        };
        let mut a_w = wptr;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        unsafe {
            cu_launch(
                launch_func, grid, 1, 1, block, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }



    /// Whether a kernel image registered under `name` is available — used by
    /// cross-site fusion predicates that must agree without launching.
    pub fn has_kernel(&self, name: &str) -> bool {
        self.kernels.get(name).is_some()
    }

    /// Merged two-matrix gemv against one q8-quantized input (dense chain
    /// fusion): rows [0, rows1) of the grid project w1 into y1, the next
    /// rows2 rows project w2 into y2. q8_0 weights only — the caller checks
    /// dtypes. Bitwise per-row identical to back-to-back gemv_q8_0_q8 calls.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv2_q8_0_q8_ptr(
        &self,
        w1: *mut c_void,
        w2: *mut c_void,
        q8: *mut c_void,
        q8d: *mut c_void,
        y1: *mut c_void,
        y2: *mut c_void,
        rows1: usize,
        rows2: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
    ) -> bool {
        let func = match self.kernels.get("gemv2_q8_0_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_w1 = w1;
        let mut a_w2 = w2;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y1 = y1;
        let mut a_y2 = y2;
        let mut a_rows1 = rows1 as i32;
        let mut a_rows2 = rows2 as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w1),
            Self::arg_ptr(&mut a_w2),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y1),
            Self::arg_ptr(&mut a_y2),
            Self::arg_i32(&mut a_rows1),
            Self::arg_i32(&mut a_rows2),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        unsafe {
            cu_launch(
                func, (rows1 + rows2).max(1) as u32, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Merged three-matrix q8_0 gemv against one q8-quantized input. Used by
    /// the QSA attention chain for q/k/v; bitwise per-row identical to three
    /// back-to-back gemv_q8_0_q8 launches.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv3_q8_0_q8_ptr(
        &self,
        w1: *mut c_void,
        w2: *mut c_void,
        w3: *mut c_void,
        q8: *mut c_void,
        q8d: *mut c_void,
        y1: *mut c_void,
        y2: *mut c_void,
        y3: *mut c_void,
        rows1: usize,
        rows2: usize,
        rows3: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
    ) -> bool {
        let func = match self.kernels.get("gemv3_q8_0_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_w1 = w1;
        let mut a_w2 = w2;
        let mut a_w3 = w3;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y1 = y1;
        let mut a_y2 = y2;
        let mut a_y3 = y3;
        let mut a_rows1 = rows1 as i32;
        let mut a_rows2 = rows2 as i32;
        let mut a_rows3 = rows3 as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w1),
            Self::arg_ptr(&mut a_w2),
            Self::arg_ptr(&mut a_w3),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y1),
            Self::arg_ptr(&mut a_y2),
            Self::arg_ptr(&mut a_y3),
            Self::arg_i32(&mut a_rows1),
            Self::arg_i32(&mut a_rows2),
            Self::arg_i32(&mut a_rows3),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        unsafe {
            cu_launch(
                func, (rows1 + rows2 + rows3).max(1) as u32, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// ssm_out gemv with hc residual-combine epilogue (dense chain fusion):
    /// bitwise-replicated gemv_q8_0_q8 plus res[s*E+row] += total*w(s) per
    /// stream. The caller must skip the standalone hc_combine_dev node.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_0_q8_combine_ptr(
        &self,
        wptr: *mut c_void,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: *mut c_void,
        res: *mut c_void,
        inj: *mut c_void,
        rows: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
        e: usize,
        hc: usize,
        inv: f32,
    ) -> bool {
        let func = match self.kernels.get("gemv_q8_0_q8_combine") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_w = wptr;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y;
        let mut a_res = res;
        let mut a_inj = inj;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_e = e as i32;
        let mut a_hc = hc as i32;
        let mut a_inv = inv;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_ptr(&mut a_res),
            Self::arg_ptr(&mut a_inj),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_i32(&mut a_e),
            Self::arg_i32(&mut a_hc),
            Self::arg_f32(&mut a_inv),
        ];
        unsafe {
            cu_launch(
                func, rows.max(1) as u32, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Merged two-matrix f32 gemv against one float input (router + shared-expert
    /// gate fusion). Bitwise per-row identical to back-to-back gemv_f32 calls.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv2_f32_ptr(
        &self,
        w1: *mut c_void,
        w2: *mut c_void,
        x: *mut c_void,
        y1: *mut c_void,
        y2: *mut c_void,
        rows1: usize,
        rows2: usize,
        cols: usize,
        row_bytes: usize,
    ) -> bool {
        let func = match self.kernels.get("gemv2_f32") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_w1 = w1;
        let mut a_w2 = w2;
        let mut a_x = x;
        let mut a_y1 = y1;
        let mut a_y2 = y2;
        let mut a_rows1 = rows1 as i32;
        let mut a_rows2 = rows2 as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w1),
            Self::arg_ptr(&mut a_w2),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_y1),
            Self::arg_ptr(&mut a_y2),
            Self::arg_i32(&mut a_rows1),
            Self::arg_i32(&mut a_rows2),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
        ];
        unsafe {
            // gemv2_f32 is warp-per-row: one 128-thread block covers four rows.
            // Launching rows-total blocks triples the grid with immediately
            // retiring empty blocks; the row index mapping is unchanged by the
            // smaller exact-cover grid, so numerics are unaffected.
            let grid = ((rows1 + rows2 + 3) / 4).max(1) as u32;
            cu_launch(
                func, grid, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Raw-pointer variant of gemv_dev_dp4a_raw for chain orchestration:
    /// quantizes the float x on device into the shared scratch, then runs the
    /// dp4a kernel family. Single-stream ordering makes the shared scratch
    /// safe across consecutive pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dev_dp4a_ptr(
        &self,
        wptr: *mut c_void,
        row_bytes: usize,
        nblocks: usize,
        rows: usize,
        cols: usize,
        dtype: u32,
        x: *mut c_void,
        y: *mut c_void,
    ) -> bool {
        let (kname, _block_bytes) = match kernel_name_q8(dtype) {
            Some(v) => v,
            None => return false,
        };
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let qf = match self.kernels.get("quantize_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_scratch(&mut s, cols, rows) {
            return false;
        }
        let mut a_x = x;
        let mut a_q = s.q8;
        let mut a_d = s.q8d;
        let mut a_s = s.q8s;
        let mut a_n = cols as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_s),
            Self::arg_i32(&mut a_n),
        ];
        let qwarps = (cols / 32) as u32;
        let qgrid = ((qwarps + 3) / 4).max(1);
        unsafe {
            if cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) != 0 {
                return false;
            }
        }
        let v2name = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 => {
                Some("gemv_q4_k_q8v2")
            }
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => Some("gemv_q6_k_q8v2"),
            t if t == quant::GGML_TYPE_Q2_K && cols % 256 == 0 => Some("gemv_q2_k_q8v2"),
            t if t == quant::GGML_TYPE_Q3_K && cols % 256 == 0 => Some("gemv_q3_k_q8v2"),
            t if t == quant::GGML_TYPE_Q5_K && cols % 256 == 0 => Some("gemv_q5_k_q8v2"),
            _ => None,
        };
        let v2func = v2name.and_then(|n| self.kernels.get(n)).copied();
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let (launch_func, grid, block) = if std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() {
            if let Some(f) = v2func {
                (f, ((rows + 3) / 4).max(1) as u32, 128)
            } else {
                (func, rows.max(1) as u32, warps * 32)
            }
        } else {
            (func, rows.max(1) as u32, warps * 32)
        };
        let mut a_w = wptr;
        let mut a_q8 = s.q8;
        let mut a_q8d = s.q8d;
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        drop(s);
        unsafe {
            cu_launch(
                launch_func, grid, 1, 1, block, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Multi-expert integer GEMV: one launch covers `nmat` weight matrices
    /// whose device pointers sit in a device-side table. All matrices share
    /// the dtype/geometry; the activation is either shared (strides 0) or
    /// strided per matrix. `y` is the launch-relative output base — callers
    /// position it so output rows land correctly in the per-expert layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_multi_raw(
        &self,
        dtype: u32,
        table: *mut c_void,
        rows_per: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
        nmat: usize,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: *mut c_void,
        act_stride_q8: usize,
        act_stride_d: usize,
        out_mat_stride: usize,
    ) -> bool {
        let want_rb2 = rows_per % 2 == 0 && std::env::var_os("TENSORHIVE_Q4_NORB2").is_none();
        let mut rb2 = false;
        let kname = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 => {
                rb2 = want_rb2;
                if rb2 { "gemv_multi_q4k_rb2" } else { "gemv_multi_q4k" }
            }
            t if t == quant::GGML_TYPE_Q5_K && row_bytes % 16 == 0 && cols % 256 == 0 => {
                rb2 = want_rb2;
                if rb2 { "gemv_multi_q5k_rb2" } else { "gemv_multi_q5k" }
            }
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => {
                rb2 = want_rb2;
                if rb2 { "gemv_multi_q6k_rb2" } else { "gemv_multi_q6k" }
            }
            t if t == quant::GGML_TYPE_Q8_0 && cols % 32 == 0 => "gemv_multi_q8_0",
            _ => return false,
        };
        let rows_total = nmat * rows_per;
        let mut a_t = table;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y;
        let mut a_rp = rows_per as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_sq8 = act_stride_q8 as i32;
        let mut a_sd = act_stride_d as i32;
        let mut a_oms = out_mat_stride as i32;
        let mut args = [
            Self::arg_ptr(&mut a_t),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rp),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_i32(&mut a_sq8),
            Self::arg_i32(&mut a_sd),
            Self::arg_i32(&mut a_oms),
        ];
        let blk: usize = std::env::var("TENSORHIVE_Q4_GMBLK").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let wpb = blk / 32;
        let grid = if rb2 {
            ((rows_total / 2 + wpb - 1) / wpb).max(1) as u32
        } else {
            ((rows_total + wpb - 1) / wpb).max(1) as u32
        };
        self.launch(kname, grid, blk as u32, 0, &mut args)
    }

    /// Windowed multi-position gemv: one weight read serves npos activation
    /// Fused multi-projection gemv for shared-input dense projections
    /// (q/k/v/gate or ffn gate/up): quantizes the activation ONCE into the
    /// scratch planes, then launches one grid covering every 256-row unit of
    /// every projection. Weight/output unit base pointers live in device
    /// memory tables built by the caller (unit u of a tensor at rows_per-row
    /// granularity). Numerics are bitwise-identical to back-to-back v2 gemvs:
    /// per-row lane math and reduce order are unchanged, and the quantize
    /// kernel is deterministic on the same input. total_rows must be a
    /// multiple of rows_per*1 (the grid covers total_rows/4 warps exactly).
    pub fn gemv_multi_tab_q4k(
        &self,
        x: &DevBuf,
        cols: usize,
        wtab: *mut c_void,
        ytab: *mut c_void,
        rows_per: usize,
        total_rows: usize,
    ) -> bool {
        if cols % 256 != 0 || rows_per == 0 || total_rows % rows_per != 0 {
            return false;
        }
        let func = match self.kernels.get("gemv_multi_q4k_tab") {
            Some(f) => *f,
            None => return false,
        };
        let qf = match self.kernels.get("quantize_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let row_bytes = cols / 256 * 144;
        let nblocks = cols / 256;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_scratch(&mut s, cols, total_rows) {
            return false;
        }
        let mut a_x = x.ptr();
        let mut a_q = s.q8;
        let mut a_d = s.q8d;
        let mut a_s = s.q8s;
        let mut a_n = cols as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_s),
            Self::arg_i32(&mut a_n),
        ];
        let qwarps = (cols / 32) as u32;
        let qgrid = ((qwarps + 3) / 4).max(1);
        let q8 = s.q8;
        let q8d = s.q8d;
        unsafe {
            if cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) != 0
            {
                return false;
            }
        }
        drop(s);
        let mut a_wt = wtab;
        let mut a_yt = ytab;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_rp = rows_per as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_wt),
            Self::arg_ptr(&mut a_yt),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_i32(&mut a_rp),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        let grid = ((total_rows + 3) / 4).max(1) as u32;
        unsafe {
            cu_launch(
                func, grid, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// positions (verify-window batching). dtype-selects gemv_multi_q4k_w or
    /// gemv_multi_q8_0_w; per-position outputs are bit-identical to the
    /// single-position kernels (same lane math and reduce tree). npos <= 8.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_multi_w(
        &self,
        dtype: u32,
        table: *mut c_void,
        rows_per: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
        nmat: usize,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: *mut c_void,
        act_stride_q8: usize,
        act_stride_d: usize,
        out_mat_stride: usize,
        npos: usize,
        act_pos_stride: usize,
        d_pos_stride: usize,
        pos_stride: usize,
    ) -> bool {
        if npos == 0 || npos > 8 {
            return false;
        }
        let kname = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 && npos <= 4 => "gemv_multi_q4k_w",
            t if t == quant::GGML_TYPE_Q8_0 && cols % 32 == 0 => "gemv_multi_q8_0_w",
            _ => return false,
        };
        let rows_total = nmat * rows_per;
        let mut a_t = table;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y;
        let mut a_rp = rows_per as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_sq8 = act_stride_q8 as i32;
        let mut a_sd = act_stride_d as i32;
        let mut a_oms = out_mat_stride as i32;
        let mut a_npos = npos as i32;
        let mut a_aps = act_pos_stride as i32;
        let mut a_dps = d_pos_stride as i32;
        let mut a_ps = pos_stride as i32;
        let mut args = [
            Self::arg_ptr(&mut a_t),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rp),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_i32(&mut a_sq8),
            Self::arg_i32(&mut a_sd),
            Self::arg_i32(&mut a_oms),
            Self::arg_i32(&mut a_npos),
            Self::arg_i32(&mut a_aps),
            Self::arg_i32(&mut a_dps),
            Self::arg_i32(&mut a_ps),
        ];
        let blk: usize = 128;
        let wpb = blk / 32;
        let grid = ((rows_total + wpb - 1) / wpb).max(1) as u32;
        self.launch(kname, grid, blk as u32, 0, &mut args)
    }

    /// fused phase-A: one launch for all routed gate/up mats plus the shared
    /// pair — removes one dependent boundary from the serial expert chain
    /// (measured 7-11us per boundary). Hardcoded shared boundary at mat 16
    /// (8 routed experts x gate/up interleaved). Returns false for non-q4k
    /// routed dtypes so the caller falls back to the split launches.
    #[allow(clippy::too_many_arguments)]
    pub fn exp_phasea_dev(
        &self,
        dtype: u32,
        table: *mut c_void,
        rows_per: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
        nmat: usize,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: *mut c_void,
        act_stride_q8: usize,
        act_stride_d: usize,
        out_mat_stride: usize,
    ) -> bool {
        let kname = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && row_bytes % 16 == 0 && cols % 256 == 0 => "exp_phasea_q4k",
            _ => return false,
        };
        let mut a_t = table;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y;
        let mut a_rp = rows_per as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_sq8 = act_stride_q8 as i32;
        let mut a_sd = act_stride_d as i32;
        let mut a_oms = out_mat_stride as i32;
        let mut args = [
            Self::arg_ptr(&mut a_t),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rp),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_i32(&mut a_sq8),
            Self::arg_i32(&mut a_sd),
            Self::arg_i32(&mut a_oms),
        ];
        let rows_total = nmat * rows_per;
        let blk: usize = std::env::var("TENSORHIVE_Q4_GMBLK").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let wpb = blk / 32;
        let grid = ((rows_total + wpb - 1) / wpb).max(1) as u32;
        self.launch(kname, grid, blk as u32, 0, &mut args)
    }

    /// fused phase-B down gemv + weighted combine: one launch replaces the
    /// routed down, shared down and waxpy_reduce nodes. Bitwise identical to
    /// the sequence it replaces — the per-row lane math is verbatim and the
    /// weighted accumulation runs in ascending expert order in lane 0.
    /// Returns false for unsupported dtypes so the caller falls back to the
    /// split sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn exp_downcomb_dev(
        &self,
        dtype: u32,
        table_down: *mut c_void,
        weights: *mut c_void,
        q8: *mut c_void,
        q8d: *mut c_void,
        out: *mut c_void,
        embd: usize,
        cols: usize,
        row_bytes: usize,
        nblocks: usize,
        nexp: usize,
        act_stride_q8: usize,
        act_stride_d: usize,
    ) -> bool {
        let kname = match dtype {
            t if t == quant::GGML_TYPE_Q5_K && row_bytes % 16 == 0 && cols % 256 == 0 => "exp_downcomb_q5k",
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => "exp_downcomb_q6k",
            _ => return false,
        };
        let mut a_t = table_down;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_we = weights;
        let mut a_out = out;
        let mut a_embd = embd as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_sq8 = act_stride_q8 as i32;
        let mut a_sd = act_stride_d as i32;
        let mut a_ne = nexp as i32;
        let mut args = [
            Self::arg_ptr(&mut a_t),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_we),
            Self::arg_ptr(&mut a_out),
            Self::arg_i32(&mut a_embd),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_i32(&mut a_sq8),
            Self::arg_i32(&mut a_sd),
            Self::arg_i32(&mut a_ne),
        ];
        let blk: usize = std::env::var("TENSORHIVE_Q4_GMBLK").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let wpb = blk / 32;
        let grid = ((embd + wpb - 1) / wpb).max(1) as u32;
        self.launch(kname, grid, blk as u32, 0, &mut args)
    }

    /// fused silu(g)*u + q8 quantization — one node instead of two, and
    /// the float intermediate never leaves registers.
    pub fn silu_quant_multi_dev(&self, gu: &DevBuf, q8: *mut c_void, q8d: *mut c_void, ff: usize, nexp: usize) -> bool {
        let (mut a_g, mut a_q, mut a_d, mut a_ff, mut a_ne) = (gu.ptr(), q8, q8d, ff as i32, nexp as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_i32(&mut a_ff),
            Self::arg_i32(&mut a_ne),
        ];
        let groups = nexp * (ff / 32);
        self.launch("silu_quant_multi", ((groups + 3) / 4) as u32, 128, 0, &mut args)
    }

    /// silu(g)*u over interleaved per-expert [gate|up] row blocks.
    pub fn silu_mul_multi_dev(&self, gu: &DevBuf, out: &DevBuf, ff: usize, nexp: usize) -> bool {
        let (mut a_g, mut a_o, mut a_ff) = (gu.ptr(), out.ptr(), ff as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_ff),
        ];
        let n = nexp * ff;
        self.launch("silu_mul_multi", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// out[i] = sum_e w[e] * y[e*embd + i] — weighted expert reduction.
    pub fn waxpy_reduce_dev(&self, y: &DevBuf, w: *mut c_void, out: &DevBuf, embd: usize, nexp: usize) -> bool {
        let (mut a_y, mut a_w, mut a_o) = (y.ptr(), w, out.ptr());
        let (mut a_e, mut a_n) = (embd as i32, nexp as i32);
        let mut args = [
            Self::arg_ptr(&mut a_y),
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_e),
            Self::arg_i32(&mut a_n),
        ];
        self.launch("waxpy_reduce", ((embd + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// y += a*x on device.
    /// Quantize a batch activation slab into caller-supplied q8/scale
    /// buffers (used when the quantized activations must survive subsequent
    /// quantize calls, e.g. the layer norm feeding many expert gemvs).
    pub fn quantize_q8_batch_to(
        &self,
        x: &DevBuf,
        batch: usize,
        cols: usize,
        q8: *mut c_void,
        q8d: *mut c_void,
    ) -> bool {
        let qf = match self.kernels.get("quantize_q8_batch") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let nb32 = cols / 32;
        let mut a_x = x.ptr();
        let mut a_q = q8;
        let mut a_d = q8d;
        let mut a_n = cols as i32;
        let mut a_nv = batch as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_i32(&mut a_n),
            Self::arg_i32(&mut a_nv),
        ];
        let qblocks = (batch * nb32) as u32;
        let qgrid = ((qblocks + 3) / 4).max(1);
        unsafe {
            cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Quantize a batch activation slab (batch x cols f32) into q8 rows plus
    /// per-32 scales, one launch. Returns false when scratch cannot grow.
    pub fn quantize_q8_batch_dev(&self, x: &DevBuf, batch: usize, cols: usize) -> bool {
        let qf = match self.kernels.get("quantize_q8_batch") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let nb32 = cols / 32;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_batch_scratch(&mut s, batch * cols, batch * nb32) {
            return false;
        }
        let mut a_x = x.ptr();
        let mut a_q = s.bq8;
        let mut a_d = s.bq8d;
        let mut a_n = cols as i32;
        let mut a_nv = batch as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_i32(&mut a_n),
            Self::arg_i32(&mut a_nv),
        ];
        let qblocks = (batch * nb32) as u32;
        let qgrid = ((qblocks + 3) / 4).max(1);
        unsafe {
            cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Device pointers of the batch-quantized activation scratch, valid after
    /// quantize_q8_batch_dev: (q8 rows, per-32 scales).
    pub fn batch_q8_ptrs(&self) -> Option<(*mut c_void, *mut c_void)> {
        let s = self.scratch.lock().ok()?;
        if s.bq8.is_null() || s.bq8d.is_null() {
            return None;
        }
        Some((s.bq8, s.bq8d))
    }

    /// Batched dp4a gemv from an already-quantized activation slab, with a
    /// device token-index array selecting which q8 row each batch lane reads.
    /// Output rows are written compactly in batch-lane order.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_batch_q8_idx_raw(
        &self,
        wptr: *mut c_void,
        row_bytes: usize,
        nblocks: usize,
        rows: usize,
        cols: usize,
        dtype: u32,
        q8: *mut c_void,
        q8d: *mut c_void,
        y: &DevBuf,
        batch: usize,
        tidx: *mut c_void,
    ) -> bool {
        if batch == 0 || rows == 0 {
            return false;
        }
        let kname = match dtype {
            t if t == quant::GGML_TYPE_Q2_K => "gemv_q2_k_batchv3",
            t if t == quant::GGML_TYPE_Q3_K => "gemv_q3_k_batchv3",
            _ => return false,
        };
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_w = wptr;
        let mut a_q8 = q8;
        let mut a_q8d = q8d;
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_batch = batch as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let mut a_tidx = tidx;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_batch),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_ptr(&mut a_tidx),
        ];
        let grid = ((rows as u32) + 3) / 4;
        unsafe {
            cu_launch(
                func, grid, 1, 1, 128, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// ff[idx[t]] += wgt[t] * x[t] for t in 0..n — one launch for the whole
    /// expert instead of per-token axpy chains.
    pub fn scatter_axpy_dev(
        &self,
        ff: &DevBuf,
        x: &DevBuf,
        idx: *mut c_void,
        wgt: *mut c_void,
        cols: usize,
        n: usize,
    ) -> bool {
        if n == 0 {
            return true;
        }
        let func = match self.kernels.get("scatter_axpy_f32") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_ff = ff.ptr();
        let mut a_x = x.ptr();
        let mut a_idx = idx;
        let mut a_w = wgt;
        let mut a_cols = cols as i32;
        let mut args = [
            Self::arg_ptr(&mut a_ff),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_idx),
            Self::arg_ptr(&mut a_w),
            Self::arg_i32(&mut a_cols),
        ];
        let gx = (((cols as u32) + 255) / 256).min(8);
        unsafe {
            cu_launch(
                func, gx, n as u32, 1, 256, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Async host-to-device copy of a small array on the compute stream;
    /// stream-ordered ahead of the kernels that consume it. The source must
    /// stay alive until the copy retires — use for small fixed data only.
    pub fn upload_async_dev(&self, dst: *mut c_void, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        unsafe {
            let f = match self.memcpy_async {
                Some(f) => f,
                None => return false,
            };
            f(dst, data.as_ptr() as *const c_void, data.len(), 1, self.stream) == 0
        }
    }

    /// Batched dp4a GEMV on a raw device weight pointer (expert offload path):
/// quantizes the batch activation slab once, then runs the token-grouped
/// batchv3 kernel so the compressed weights stream exactly once.
#[allow(clippy::too_many_arguments)]
pub fn gemv_batch_dp4a_raw(
    &self,
    wptr: *mut c_void,
    row_bytes: usize,
    nblocks: usize,
    rows: usize,
    cols: usize,
    dtype: u32,
    x: &DevBuf,
    y: &DevBuf,
    batch: usize,
    tidx: *mut c_void,
) -> bool {
    if batch == 0 || rows == 0 || cols % 256 != 0 {
        return false;
    }
    let kname = match dtype {
        t if t == quant::GGML_TYPE_Q2_K => "gemv_q2_k_batchv3",
        t if t == quant::GGML_TYPE_Q3_K => "gemv_q3_k_batchv3",
        _ => return false,
    };
    let func = match self.kernels.get(kname) {
        Some(f) => *f,
        None => return false,
    };
    let qf = match self.kernels.get("quantize_q8_batch") {
        Some(f) => *f,
        None => return false,
    };
    let cu_launch = match self.cu_launch {
        Some(f) => f,
        None => return false,
    };
    let nb32 = cols / 32;
    let mut s = match self.scratch.lock() {
        Ok(s) => s,
        Err(_) => return false,
    };
    if !self.ensure_batch_scratch(&mut s, batch * cols, batch * nb32) {
        return false;
    }
    // 1. quantize the batch activations in one launch
    let mut a_x = x.ptr();
    let mut a_q = s.bq8;
    let mut a_d = s.bq8d;
    let mut a_n = cols as i32;
    let mut a_nv = batch as i32;
    let mut qargs = [
        Self::arg_ptr(&mut a_x),
        Self::arg_ptr(&mut a_q),
        Self::arg_ptr(&mut a_d),
        Self::arg_i32(&mut a_n),
        Self::arg_i32(&mut a_nv),
    ];
    let qblocks = (batch * nb32) as u32;
    let qgrid = ((qblocks + 3) / 4).max(1);
    unsafe {
        if cu_launch(
            qf, qgrid, 1, 1, 128, 1, 1, 0,
            self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
        ) != 0 {
            return false;
        }
    }
    // 2. token-grouped batched gemv: warp-per-row, tokens in groups of 4
    let mut a_w = wptr;
    let mut a_q8 = s.bq8;
    let mut a_q8d = s.bq8d;
    let mut a_y = y.ptr();
    let mut a_rows = rows as i32;
    let mut a_cols = cols as i32;
    let mut a_batch = batch as i32;
    let mut a_rb = row_bytes as i32;
    let mut a_nb = nblocks as i32;
    let mut a_tidx = tidx;
    let mut args = [
        Self::arg_ptr(&mut a_w),
        Self::arg_ptr(&mut a_q8),
        Self::arg_ptr(&mut a_q8d),
        Self::arg_ptr(&mut a_y),
        Self::arg_i32(&mut a_rows),
        Self::arg_i32(&mut a_cols),
        Self::arg_i32(&mut a_batch),
        Self::arg_i32(&mut a_rb),
        Self::arg_i32(&mut a_nb),
        Self::arg_ptr(&mut a_tidx),
    ];
    let grid = ((rows as u32) + 3) / 4;
    unsafe {
        cu_launch(
            func, grid, 1, 1, 128, 1, 1, 0,
            self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
        ) == 0
    }
}

    pub fn axpy_dev(&self, y: &DevBuf, x: &DevBuf, a: f32, n: usize) -> bool {
        let f = match self.kernels.get("axpy_inplace") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_y = y.ptr();
        let mut a_x = x.ptr();
        let mut a_a = a;
        let mut a_n = n as i32;
        let mut args = [
            Self::arg_ptr(&mut a_y),
            Self::arg_ptr(&mut a_x),
            Self::arg_f32(&mut a_a),
            Self::arg_i32(&mut a_n),
        ];
        unsafe {
            launch(f, ((n + 255) / 256) as u32, 1, 1, 256, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut()) == 0
        }
    }

    /// Zero a device f32 buffer.
    pub fn fill_zero_dev(&self, y: &DevBuf, n: usize) -> bool {
        let f = match self.kernels.get("fill_zero") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut a_y = y.ptr();
        let mut a_n = n as i32;
        let mut args = [Self::arg_ptr(&mut a_y), Self::arg_i32(&mut a_n)];
        unsafe {
            launch(f, ((n + 255) / 256) as u32, 1, 1, 256, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut()) == 0
        }
    }

    /// Upload raw bytes into a fresh device allocation WITHOUT touching the
    /// weight-cache budget (expert cache manages its own accounting).
    /// Returns the raw pointer; ownership passes to the caller.
        /// Pinned staging buffer for PCIe DMA copies, or None when the runtime
    /// lacks hostAlloc. Reused across admissions by the single worker.
    pub fn alloc_pinned(&self, bytes: usize) -> Option<*mut c_void> {
        let f = self.host_alloc?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // cudaHostAllocDefault: DMA-capable pinned memory.
        let rc = unsafe { f(&mut ptr, bytes, 0) };
        if rc != 0 || ptr.is_null() {
            return None;
        }
        Some(ptr)
    }

    pub fn free_pinned(&self, ptr: *mut c_void) {
        if let Some(f) = self.free_host {
            unsafe { f(ptr) };
        }
    }

    /// Async host-to-device copy on the given stream: the copy engine does
    /// the PCIe transfer concurrently with compute on the main stream.
    pub fn memcpy_async_htod(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> bool {
        let Some(f) = self.memcpy_async else { return false };
        unsafe { f(dst, src, bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream) == 0 }
    }

    /// Async device-to-host copy on an explicit stream. When the destination
    /// is pinned memory this is capture-safe and is ordered with the surrounding
    /// kernels by the stream, unlike device writes posted directly over PCIe.
    pub fn memcpy_async_dtoh(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> bool {
        let Some(f) = self.memcpy_async else { return false };
        unsafe { f(dst, src, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream) == 0 }
    }

    /// Device-to-device copy on the compute stream — stream-ordered against
    /// the kernels that produced and will consume the data (speculative
    /// rollback snapshot copyback).
    pub fn copy_d2d(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> bool {
        const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
        let Some(f) = self.memcpy_async else { return false };
        unsafe { f(dst, src, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream) == 0 }
    }

    /// Wait for a single stream, not the whole device: the admission worker
    /// must not serialize against the decode stream.
    pub fn sync_stream(&self, stream: *mut c_void) -> bool {
        let Some(f) = self.stream_sync else { return false };
        unsafe { f(stream) == 0 }
    }

    /// A second stream for copy-engine work (non-blocking: never synchronizes
    /// with the legacy default stream implicitly).
    pub fn create_stream(&self) -> Option<*mut c_void> {
        // Runtime API first: it lazily makes the primary context current on
        // the calling thread, while a bare driver-API call on a worker thread
        // that never touched cudart has no current context and fails.
        type CudaStreamCreateWithFlags = unsafe extern "C" fn(*mut c_void, u32) -> i32;
        if let Ok(f) = unsafe { self._cudart_lib.get::<CudaStreamCreateWithFlags>(b"cudaStreamCreateWithFlags\0") } {
            let mut s: *mut c_void = std::ptr::null_mut();
            // cudaStreamNonBlocking = 0x1
            if unsafe { f(&mut s as *mut *mut c_void as *mut c_void, 1) } == 0 && !s.is_null() {
                return Some(s);
            }
        }
        let drv = self._cuda_lib.as_ref()?;
        let f = unsafe { drv.get::<CuStreamCreate>(b"cuStreamCreate\0").ok()? };
        let mut s: *mut c_void = std::ptr::null_mut();
        // CU_STREAM_NON_BLOCKING = 1
        if unsafe { f(&mut s, 1) } == 0 && !s.is_null() {
            Some(s)
        } else {
            None
        }
    }

    pub fn upload_raw_unmanaged(&self, bytes: &[u8]) -> Option<*mut c_void> {
        let ptr = self.alloc_raw(bytes.len())?;
        let rc = unsafe {
            (self.memcpy)(
                ptr,
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            unsafe { (self.free)(ptr) };
            return None;
        }
        Some(ptr)
    }

    /// Raw-pointer float-input GEMV for quant types that have no q8 kernel.
    /// The activation stays in f32; the kernel dequantizes weights inline.
    /// q8_0 warp-per-row v2 dispatch: v2bench measured 1036-1286 GB/s vs
    /// 480-680 splitk on the qwen4exp chain shapes, but loses below ~1024
    /// rows because the rows/4 grid starves the SMs. TENSORHIVE_NO_Q8V2
    /// forces the splitk path for A/B.
    fn q8v2_eligible(&self, dtype: u32, rows: usize, cols: usize) -> bool {
        dtype == quant::GGML_TYPE_Q8_0
            && rows >= 1024
            && cols % 32 == 0
            && std::env::var_os("TENSORHIVE_NO_Q8V2").is_none()
            && self.kernels.contains_key("gemv_q8_0_v2")
    }

    pub fn gemv_dev_raw_float(
        &self,
        wptr: *mut c_void,
        rows: usize,
        cols: usize,
        dtype: u32,
        x: &DevBuf,
        y: &DevBuf,
    ) -> bool {
        let (mut kname, block_bytes) = match kernel_name(dtype) {
            Some(v) => v,
            None => return false,
        };
        let mut rb2 = false;
        if self.q8v2_eligible(dtype, rows, cols) {
            if rows % 2 == 0 && std::env::var_os("TENSORHIVE_Q4_NORB2").is_none() {
                kname = "gemv_q8_0_v2_rb2";
                rb2 = true;
            } else {
                kname = "gemv_q8_0_v2";
            }
        }
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let row_bytes = match quant::nbytes(dtype, cols) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let nblocks = row_bytes / block_bytes.max(1);
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let tq_rb2 = kname == "gemv_tq1_0_splitk_rb2";
        let grid = if tq_rb2 {
            ((rows as u32) + 1) / 2
        } else if is_splitk(kname) {
            rows as u32
        } else if rb2 {
            (((rows / 2) as u32) + warps - 1) / warps
        } else {
            ((rows as u32) + warps - 1) / warps
        };
        let mut a_w = wptr;
        let mut a_x = x.ptr();
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        let mut args = args;
        unsafe {
            cu_launch(
                func, grid, 1, 1, if kname == "gemv_tq1_0_splitk_rb2" { 256 } else { warps * 32 }, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Raw-pointer variant of gemv_dev_raw_float for chained outputs that do
    /// not live in a DevBuf of their own (offset slots in a shared slab).
    pub fn gemv_dev_raw_float_ptr(
        &self,
        wptr: *mut c_void,
        rows: usize,
        cols: usize,
        dtype: u32,
        x: *mut c_void,
        y: *mut c_void,
    ) -> bool {
        let (mut kname, block_bytes) = match kernel_name(dtype) {
            Some(v) => v,
            None => return false,
        };
        let mut rb2 = false;
        if self.q8v2_eligible(dtype, rows, cols) {
            if rows % 2 == 0 && std::env::var_os("TENSORHIVE_Q4_NORB2").is_none() {
                kname = "gemv_q8_0_v2_rb2";
                rb2 = true;
            } else {
                kname = "gemv_q8_0_v2";
            }
        }
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let row_bytes = match quant::nbytes(dtype, cols) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let nblocks = row_bytes / block_bytes.max(1);
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let tq_rb2 = kname == "gemv_tq1_0_splitk_rb2";
        let grid = if tq_rb2 {
            ((rows as u32) + 1) / 2
        } else if is_splitk(kname) {
            rows as u32
        } else if rb2 {
            (((rows / 2) as u32) + warps - 1) / warps
        } else {
            ((rows as u32) + warps - 1) / warps
        };
        let mut a_w = wptr;
        let mut a_x = x;
        let mut a_y = y;
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = row_bytes as i32;
        let mut a_nb = nblocks as i32;
        let args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        let mut args = args;
        unsafe {
            cu_launch(
                func, grid, 1, 1, if kname == "gemv_tq1_0_splitk_rb2" { 256 } else { warps * 32 }, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            ) == 0
        }
    }

    /// The compute stream, for raw async memcpys that must order against
    /// kernel work on it.
    pub fn raw_stream(&self) -> *mut c_void {
        self.stream
    }

    /// The upload stream for overlapped expert DMA pipelines.
    /// Free/total VRAM in bytes, queried live from the runtime.
    pub fn mem_free_total(&self) -> Option<(usize, usize)> {
        let mut freeb = 0usize;
        let mut total = 0usize;
        let rc = unsafe { (self.mem_get_info)(&mut freeb, &mut total) };
        if rc == 0 { Some((freeb, total)) } else { None }
    }

    /// Raw cudaMemcpyAsync binding for worker-side pipelined uploads.
    pub fn memcpy_async_fn(&self) -> Option<CudaMemcpyAsync> {
        self.memcpy_async
    }

    pub fn copy_stream_raw(&self) -> *mut c_void {
        if self.copy_stream.is_null() {
            self.stream
        } else {
            self.copy_stream
        }
    }

    /// Free a pointer from upload_raw_unmanaged.
    pub fn free_raw(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe { (self.free)(ptr) };
        }
    }

    /// silu(gate) * up elementwise into out — pub wrapper already exists as
    /// silu_mul_dev; this re-exports nothing, kept for clarity of the expert
    /// chain call sites.

    pub fn launch(
        &self,
        kname: &str,
        grid: u32,
        block: u32,
        shared: u32,
        args: &mut [*mut c_void],
    ) -> bool {
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let grid = grid.max(1);
        unsafe {
            let rc = cu_launch(
                func,
                grid,
                1,
                1,
                block,
                1,
                1,
                shared,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if dbg_flag("TENSORHIVE_GPU_SYNC_DEBUG") {
                let src = match self.stream_sync {
                    Some(f) => f(self.stream),
                    None => -999,
                };
                eprintln!("[gpu-launch] {kname} grid={grid} block={block} rc={rc} sync={src}");
                return rc == 0 && src == 0;
            }
            if dbg_flag("TENSORHIVE_GPU_DEBUG") {
                eprintln!("[gpu-launch] {kname} grid={grid} block={block} rc={rc}");
            }
            rc == 0
        }
    }

    fn launch_2d(
        &self,
        kname: &str,
        grid_x: u32,
        grid_y: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> bool {
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        unsafe {
            cu_launch(
                func,
                grid_x.max(1),
                grid_y.max(1),
                1,
                block,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Monotonic id of the weight-cache contents.
    pub fn weight_generation(&self) -> u64 {
        self.weight_gen.load(Ordering::Relaxed)
    }

    /// True when a non-default stream was created (required for capture).
    pub fn stream_ready(&self) -> bool {
        !self.stream.is_null()
    }

    /// True when the driver exposes stream capture and graph launch.
    pub fn graphs_available(&self) -> bool {
        self.begin_capture.is_some()
            && self.end_capture.is_some()
            && (self.graph_instantiate.is_some() || self.graph_instantiate_v2.is_some())
            && self.graph_launch.is_some()
    }

    /// Capture is a process-wide operation in practice: two engines
    /// capturing at once (server pool, parallel tests) corrupt each other's
    /// stream state. One capture at a time, the rest keep running normally.
    pub fn capture_lock(&self) -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start capturing launches on the stream into a graph.
    pub fn begin_capture(&self) -> bool {
        let mode: i32 = std::env::var("TENSORHIVE_CAPTURE_MODE")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        match self.begin_capture {
            Some(f) => {
                let rc = unsafe { f(self.stream, mode) };
                if rc != 0 {
                    eprintln!("[graph] begin_capture rc={rc} mode={mode}");
                    return false;
                }
                CUDA_CAPTURING.store(true, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    fn end_capture(&self) -> *mut c_void {
        let mut g: *mut c_void = std::ptr::null_mut();
        match self.end_capture {
            Some(f) => {
                let rc = unsafe { f(self.stream, &mut g) };
                CUDA_CAPTURING.store(false, Ordering::Relaxed);
                if rc != 0 {
                    eprintln!("[graph] end_capture rc={rc}");
                    return std::ptr::null_mut();
                }
                g
            }
            None => std::ptr::null_mut(),
        }
    }

    fn instantiate_graph(&self, g: *mut c_void) -> *mut c_void {
        let mut e: *mut c_void = std::ptr::null_mut();
        if let Some(f) = self.graph_instantiate {
            let rc = unsafe { f(&mut e, g, 0) };
            if rc != 0 {
                eprintln!("[graph] instantiate rc={rc}");
                return std::ptr::null_mut();
            }
            return e;
        }
        if let Some(f) = self.graph_instantiate_v2 {
            let mut err_node: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { f(&mut e, g, &mut err_node, std::ptr::null_mut(), 0) };
            if rc != 0 {
                eprintln!("[graph] instantiate_v2 rc={rc}");
                return std::ptr::null_mut();
            }
            return e;
        }
        std::ptr::null_mut()
    }

    /// Capture status of the compute stream: 0 inactive, 1 active, 2 invalidated,
    /// -1 query unsupported. Polling this inside a capture is legal and pinpoints
    /// the operation that invalidated it (B06).
    pub fn capture_status(&self) -> i32 {
        match self.get_capture_info {
            Some(f) => {
                let mut st: i32 = -1;
                let mut id: u64 = 0;
                let mut g: *mut c_void = std::ptr::null_mut();
                let mut deps: *mut c_void = std::ptr::null_mut();
                let mut ndeps: usize = 0;
                let rc = unsafe { f(self.stream, &mut st, &mut id, &mut g, &mut deps, &mut ndeps) };
                if rc != 0 { -1 } else { st }
            }
            None => -1,
        }
    }

    /// Finish the capture, instantiate it and return a replayable handle.
    pub fn end_capture_instantiate(&self) -> Option<usize> {
        let g = self.end_capture();
        if g.is_null() {
            return None;
        }
        let e = self.instantiate_graph(g);
        if e.is_null() {
            return None;
        }
        if let Ok(mut v) = self.graph_execs.lock() {
            v.push(e);
        }
        Some(e as usize)
    }

    /// Replay a captured graph on the stream.
    /// Timing events for the optional profiler (never on hot paths).
    pub fn evt_new(&self) -> *mut c_void {
        let mut e: *mut c_void = std::ptr::null_mut();
        if let Some(f) = self.evt_create {
            unsafe { f(&mut e as *mut _ as *mut c_void, 0) };
        }
        e
    }
    pub fn evt_mark(&self, e: *mut c_void) {
        if let (Some(f), false) = (self.evt_record, e.is_null()) {
            unsafe { f(e, self.stream) };
        }
    }
    pub fn evt_ms(&self, a: *mut c_void, b: *mut c_void) -> f32 {
        let mut ms = 0f32;
        if let Some(f) = self.evt_elapsed {
            if !a.is_null() && !b.is_null() { unsafe { f(&mut ms, a, b) }; }
        }
        ms
    }

    /// True when the event has completed (all stream work before its record
    /// point is done). Host-side query, legal any time.
    pub fn evt_query(&self, e: *mut c_void) -> bool {
        if let (Some(f), false) = (self.evt_query, e.is_null()) {
            unsafe { f(e) == 0 }
        } else {
            // No query primitive: treat as complete only if there is no event
            // at all; a real event we cannot query must be presumed in flight.
            e.is_null()
        }
    }
    /// Record on the main compute stream; false when the record failed.
    /// Device-side semaphore write on the given stream: lands in-order after
    /// every copy enqueued before it, so observers know the data is ready.
    pub fn stream_write_value32(&self, stream: *mut c_void, addr: u64, val: u32) -> bool {
        match self.stream_write_value32 {
            Some(f) => unsafe { f(stream, addr, val, 0) == 0 },
            None => false,
        }
    }

    /// In-stream wait on the main compute stream until the device memory at
    /// addr reaches val (GEQ, monotonic sequence numbers). The host returns
    /// immediately -- the GPU itself idles, so downstream kernels never read
    /// half-uploaded weights and the host pipeline never stalls.
    pub fn stream_wait_value32_geq(&self, addr: u64, val: u32) -> bool {
        // CU_STREAM_WAIT_VALUE_GEQ = 0x0 — the cyclic greater-or-equal wait.
        // (0x3 is CU_STREAM_WAIT_VALUE_NOR, which for small monotone sequence
        // numbers is satisfied in every state — passing it made this wait a
        // silent no-op and corrupted every expert read under WV)
        match self.stream_wait_value32 {
            Some(f) => unsafe { f(self.stream, addr, val, 0x0) == 0 },
            None => false,
        }
    }

    pub fn memops_supported(&self) -> bool {
        self.stream_write_value32.is_some() && self.stream_wait_value32.is_some()
    }

    pub fn evt_record_main(&self, e: *mut c_void) -> bool {
        if let (Some(f), false) = (self.evt_record, e.is_null()) {
            unsafe { f(e, self.stream) == 0 }
        } else {
            false
        }
    }
    #[allow(dead_code)]
    pub fn evt_free(&self, e: *mut c_void) {
        if let (Some(f), false) = (self.evt_destroy, e.is_null()) {
            unsafe { f(e) };
        }
    }

    /// 2D-grid launch variant (gridX x gridY) — needed by kernels whose
    /// blockIdx.y carries the window position (hc_norm_win).
    pub fn launch_xy(
        &self,
        kname: &str,
        grid_x: u32,
        grid_y: u32,
        block: u32,
        shared: u32,
        args: &mut [*mut c_void],
    ) -> bool {
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        unsafe {
            let rc = cu_launch(
                func,
                grid_x.max(1),
                grid_y.max(1),
                1,
                block,
                1,
                1,
                shared,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            rc == 0
        }
    }
    pub fn launch_graph(&self, e: usize) -> bool {
        let e = e as *mut c_void;
        match self.graph_launch {
            Some(f) => unsafe { f(e, self.stream) == 0 },
            None => false,
        }
    }

    #[allow(dead_code)]
    fn launch_graph_ptr(&self, e: *mut c_void) -> bool {
        match self.graph_launch {
            Some(f) => unsafe { f(e, self.stream) == 0 },
            None => false,
        }
    }

    pub fn arg_ptr(p: &mut *mut c_void) -> *mut c_void {
        p as *mut *mut c_void as *mut c_void
    }

    pub fn arg_i64(v: &mut i64) -> *mut c_void {
        v as *mut i64 as *mut c_void
    }
    pub fn arg_i32(v: &mut i32) -> *mut c_void {
        v as *mut i32 as *mut c_void
    }

    pub fn arg_f32(v: &mut f32) -> *mut c_void {
        v as *mut f32 as *mut c_void
    }

    /// out = x / rms(x) * w
    pub fn rmsnorm_dev(&self, x: &DevBuf, w: &DevBuf, out: &DevBuf, n: usize, eps: f32) -> bool {
        let (mut a_x, mut a_w, mut a_o) = (x.ptr(), w.ptr(), out.ptr());
        let (mut a_n, mut a_eps) = (n as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
            Self::arg_f32(&mut a_eps),
        ];
        self.launch("rmsnorm", 1, 256, 0, &mut args)
    }

    /// mistral5 fused multi-expert up projection + clamped sqrelu (q2_k).
    pub fn launch_m5_moe_up(&self, h_out: *mut std::ffi::c_void, latent: *mut std::ffi::c_void,
                            ptrs: *mut std::ffi::c_void, k: usize, fe: usize, ld: usize,
                            clamp: f32) -> bool {
        let (mut a_h, mut a_x, mut a_p) = (h_out, latent, ptrs);
        let (mut a_k, mut a_fe, mut a_ld, mut a_c) = (k as i32, fe as i32, ld as i32, clamp);
        let mut args = [
            Self::arg_ptr(&mut a_h),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_p),
            Self::arg_i32(&mut a_k),
            Self::arg_i32(&mut a_fe),
            Self::arg_i32(&mut a_ld),
            Self::arg_f32(&mut a_c),
        ];
        self.launch_2d("m5_moe_up_sqrelu_q2k", ((fe as u32) + 127) / 128, k as u32, 128, &mut args)
    }

    /// mistral5 fused multi-expert down projection + weighted accumulate (q2_k).
    pub fn launch_m5_moe_down(&self, out: *mut std::ffi::c_void, h_in: *mut std::ffi::c_void,
                              ptrs: *mut std::ffi::c_void, weights: *mut std::ffi::c_void,
                              k: usize, fe: usize, ld: usize, up_bytes: usize) -> bool {
        let (mut a_o, mut a_h, mut a_p, mut a_w) = (out, h_in, ptrs, weights);
        let (mut a_k, mut a_fe, mut a_ld, mut a_ub) = (k as i32, fe as i32, ld as i32, up_bytes as i32);
        let mut args = [
            Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_h),
            Self::arg_ptr(&mut a_p),
            Self::arg_ptr(&mut a_w),
            Self::arg_i32(&mut a_k),
            Self::arg_i32(&mut a_fe),
            Self::arg_i32(&mut a_ld),
            Self::arg_i32(&mut a_ub),
        ];
        // hmm — caller passes out=partials scratch here; see launch_m5_moe_down_reduce
        self.launch_2d("m5_moe_down_accum_q2k", ((ld as u32) + 127) / 128, k as u32, 128, &mut args)
    }

    /// deterministic reduction of expert partials into the final routed vector
    pub fn launch_m5_moe_down_reduce(&self, out: *mut std::ffi::c_void, part: *mut std::ffi::c_void,
                                     k: usize, ld: usize) -> bool {
        let (mut a_o, mut a_p) = (out, part);
        let (mut a_k, mut a_l) = (k as i32, ld as i32);
        let mut args = [
            Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_p),
            Self::arg_i32(&mut a_k),
            Self::arg_i32(&mut a_l),
        ];
        self.launch("m5_moe_down_reduce", ((ld as u32) + 255) / 256, 256, 0, &mut args)
    }

    /// mistral5 wide-residual read: out[d] = sum_k sigmoid(logits[k]) r[k][d]
    pub fn launch_m5_wr_read(&self, out: *mut std::ffi::c_void, r: *mut std::ffi::c_void,
                             logits: *mut std::ffi::c_void, e: usize, k: usize) -> bool {
        let (mut a_o, mut a_r, mut a_l) = (out, r, logits);
        let (mut a_e, mut a_k) = (e as i32, k as i32);
        let mut args = [
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_r), Self::arg_ptr(&mut a_l),
            Self::arg_i32(&mut a_e), Self::arg_i32(&mut a_k),
        ];
        self.launch("m5_wr_read", ((e as u32) + 255) / 256, 256, 0, &mut args)
    }

    /// mistral5 wide-residual write
    pub fn launch_m5_wr_write(&self, r: *mut std::ffi::c_void, u: *mut std::ffi::c_void,
                              write_l: *mut std::ffi::c_void, retain_l: *mut std::ffi::c_void,
                              e: usize, k: usize, max_forget: f32) -> bool {
        let (mut a_r, mut a_u, mut a_w, mut a_rt) = (r, u, write_l, retain_l);
        let (mut a_e, mut a_k, mut a_mf) = (e as i32, k as i32, max_forget);
        let mut args = [
            Self::arg_ptr(&mut a_r), Self::arg_ptr(&mut a_u), Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_rt), Self::arg_i32(&mut a_e), Self::arg_i32(&mut a_k),
            Self::arg_f32(&mut a_mf),
        ];
        self.launch("m5_wr_write", ((e as u32) + 255) / 256, 256, 0, &mut args)
    }

    /// mistral5 causal depthwise conv step + silu + history shift
    pub fn launch_m5_conv(&self, out: *mut std::ffi::c_void, hist: *mut std::ffi::c_void,
                          x: *mut std::ffi::c_void, cw: *mut std::ffi::c_void,
                          c_dim: usize, ck: usize) -> bool {
        let (mut a_o, mut a_h, mut a_x, mut a_cw) = (out, hist, x, cw);
        let (mut a_cd, mut a_ck) = (c_dim as i32, ck as i32);
        let mut args = [
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_h), Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_cw), Self::arg_i32(&mut a_cd), Self::arg_i32(&mut a_ck),
        ];
        self.launch("m5_conv_step", ((c_dim as u32) + 255) / 256, 256, 0, &mut args)
    }

    /// mistral5 per-row l2 normalize; rows independent warps
    pub fn launch_m5_l2norm(&self, x: *mut std::ffi::c_void, n_rows: usize, hd: usize, scale: f32, do_scale: bool) -> bool {
        let mut a_x = x;
        let (mut a_n, mut a_hd, mut a_sc, mut a_ds) = (n_rows as i32, hd as i32, scale, if do_scale { 1i32 } else { 0i32 });
        let mut args = [
            Self::arg_ptr(&mut a_x), Self::arg_i32(&mut a_n), Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_sc), Self::arg_i32(&mut a_ds),
        ];
        self.launch("m5_l2norm_heads", n_rows as u32, 32, 0, &mut args)
    }

    /// mistral5 GDP delta-rule recurrence — one block per v-head
    #[allow(clippy::too_many_arguments)]
    pub fn launch_m5_gdp_recurrence(&self, s: *mut std::ffi::c_void, q: *mut std::ffi::c_void,
                                    k: *mut std::ffi::c_void, v: *mut std::ffi::c_void,
                                    beta: *mut std::ffi::c_void, dec: *mut std::ffi::c_void,
                                    a_log: *mut std::ffi::c_void, dt_bias: *mut std::ffi::c_void,
                                    o: *mut std::ffi::c_void, qk_d: usize, v_d: usize, nh: usize,
                                    group_rep: usize, decay_lb: f32, v_heads: usize) -> bool {
        let (mut a_s, mut a_q, mut a_k, mut a_v) = (s, q, k, v);
        let (mut a_b, mut a_d, mut a_al, mut a_dt, mut a_o) = (beta, dec, a_log, dt_bias, o);
        let (mut a_qd, mut a_vd, mut a_nh, mut a_gr, mut a_lb) =
            (qk_d as i32, v_d as i32, nh as i32, group_rep as i32, decay_lb);
        let mut args = [
            Self::arg_ptr(&mut a_s), Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_k),
            Self::arg_ptr(&mut a_v), Self::arg_ptr(&mut a_b), Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_al), Self::arg_ptr(&mut a_dt), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_qd), Self::arg_i32(&mut a_vd), Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_gr), Self::arg_f32(&mut a_lb),
        ];
        // one block per v-head, threads = v_d padded to a full warp so no
        // thread exits before the syncthreads points
        let threads = (((v_d as u32) + 31) / 32 * 32).max(32);
        self.launch("m5_gdp_recurrence", v_heads as u32, threads, 0, &mut args)
    }

    /// mistral5 gated group rmsnorm
    pub fn launch_m5_gated_rmsnorm(&self, out: *mut std::ffi::c_void, o: *mut std::ffi::c_void,
                                   gate: *mut std::ffi::c_void, w: *mut std::ffi::c_void,
                                   grp: usize, n_groups: usize, eps: f32) -> bool {
        let (mut a_o, mut a_oo, mut a_g, mut a_w) = (out, o, gate, w);
        let (mut a_grp, mut a_eps) = (grp as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_oo), Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_w), Self::arg_i32(&mut a_grp), Self::arg_f32(&mut a_eps),
        ];
        let shared = (grp * 4) as u32;
        self.launch("m5_gated_rmsnorm_group", n_groups as u32, 128, shared, &mut args)
    }

    /// mistral5 expert activation: clamped squared relu in place.    /// mistral5 expert activation: clamped squared relu in place.    /// mistral5 expert activation: clamped squared relu in place.
    pub fn launch_m5_sqrelu(&self, x: *mut std::ffi::c_void, n: usize, clamp: f32) -> bool {
        let (mut a_x, mut a_n, mut a_c) = (x, n as i32, clamp);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_i32(&mut a_n),
            Self::arg_f32(&mut a_c),
        ];
        self.launch("m5_sqrelu_inplace", ((n as u32) + 255) / 256, 256, 0, &mut args)
    }

    /// x += y then out = rmsnorm(x) * w, in one kernel.    /// x += y then out = rmsnorm(x) * w, in one kernel.
    pub fn rmsnorm_add_dev(&self, x: &DevBuf, y: &DevBuf, w: &DevBuf, out: &DevBuf,
                           n: usize, eps: f32) -> bool {
        let (mut a_x, mut a_y, mut a_w, mut a_o) = (x.ptr(), y.ptr(), w.ptr(), out.ptr());
        let (mut a_n, mut a_eps) = (n as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_x), Self::arg_ptr(&mut a_y), Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_o), Self::arg_i32(&mut a_n), Self::arg_f32(&mut a_eps),
        ];
        self.launch("rmsnorm_add", 1, 256, 0, &mut args)
    }

    /// Per-head RMSNorm in place (Qwen3 QK-norm): x is [n_heads, hd].
    pub fn rmsnorm_heads_dev(&self, x: &DevBuf, w: &DevBuf, n_heads: usize, hd: usize, eps: f32) -> bool {
        let (mut a_x, mut a_w) = (x.ptr(), w.ptr());
        let (mut a_hd, mut a_eps) = (hd as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_w),
            Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_eps),
        ];
        self.launch("rmsnorm_heads", n_heads as u32, 128, 0, &mut args)
    }

    /// Per-head RMSNorm in place for a [batch, n_heads, hd] activation plane.
    pub fn rmsnorm_heads_batch(&self, x: &DevBuf, w: &DevBuf, n_heads: usize, hd: usize, batch: usize, eps: f32) -> bool {
        let (mut a_x, mut a_w) = (x.ptr(), w.ptr());
        let (mut a_hd, mut a_eps) = (hd as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_w),
            Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_eps),
        ];
        self.launch_2d("rmsnorm_heads", n_heads as u32, batch as u32, 128, &mut args)
    }

    /// In-place RoPE on q and k.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_dev(
        &self,
        q: &DevBuf,
        k: &DevBuf,
        pos: &DevBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        theta: f32,
        neox: bool,
        scaling: (i32, f32, f32, f32, f32),
    ) -> bool {
        let (mut a_q, mut a_k) = (q.ptr(), k.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd) =
            (pos.ptr(), n_head as i32, n_kv as i32, hd as i32);
        let mut a_theta = theta;
        let mut a_neox = neox as i32;
        let (mut a_st, mut a_sf, mut a_sl, mut a_sh, mut a_so) = scaling;
        let mut args = [
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_k),
            Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_theta),
            Self::arg_i32(&mut a_neox),
            Self::arg_i32(&mut a_st),
            Self::arg_f32(&mut a_sf),
            Self::arg_f32(&mut a_sl),
            Self::arg_f32(&mut a_sh),
            Self::arg_f32(&mut a_so),
        ];
        let total = (n_head + n_kv) * (hd / 2);
        let grid = ((total + 255) / 256) as u32;
        self.launch("rope", grid, 256, 0, &mut args)
    }

    pub fn kv_store_dev(
        &self,
        k: &DevBuf,
        v: &DevBuf,
        kc: &DevBuf,
        vc: &DevBuf,
        pos: &DevBuf,
        n_kv: usize,
        hd: usize,
    ) -> bool {
        let (mut a_k, mut a_v, mut a_kc, mut a_vc) = (k.ptr(), v.ptr(), kc.ptr(), vc.ptr());
        let (mut a_pos, mut a_nkv, mut a_hd) = (pos.ptr(), n_kv as i32, hd as i32);
        let mut args = [
            Self::arg_ptr(&mut a_k),
            Self::arg_ptr(&mut a_v),
            Self::arg_ptr(&mut a_kc),
            Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
        ];
        let n = (n_kv * hd) as u32;
        self.launch("kv_store", (n + 127) / 128, 128, 0, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_dev(
        &self,
        q: &DevBuf,
        kc: &DevBuf,
        vc: &DevBuf,
        out: &DevBuf,
        scores: &DevBuf,
        pos: &DevBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        scale: f32,
        scores_stride: usize,
    ) -> bool {
        let (mut a_q, mut a_kc, mut a_vc, mut a_o, mut a_s) =
            (q.ptr(), kc.ptr(), vc.ptr(), out.ptr(), scores.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd) =
            (pos.ptr(), n_head as i32, n_kv as i32, hd as i32);
        let mut a_scale = scale;
        let mut a_ss = scores_stride as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_kc),
            Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_s),
            Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_scale),
            Self::arg_i32(&mut a_ss),
        ];
        self.launch("attn", n_head as u32, 128, 0, &mut args)
    }


    /// LayerNorm with weight+bias, single row of n floats (m5 DSA indexer).
    pub fn launch_m5_layernorm(&self, out: *mut std::ffi::c_void, x: *mut std::ffi::c_void,
                               w: *mut std::ffi::c_void, b: *mut std::ffi::c_void, n: usize, eps: f32) -> bool {
        let (mut a_o, mut a_x, mut a_w, mut a_b) = (out, x, w, b);
        let mut a_n = n as i32;
        let mut a_eps = eps;
        let mut args = [
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_w), Self::arg_ptr(&mut a_b),
            Self::arg_i32(&mut a_n), Self::arg_f32(&mut a_eps),
        ];
        self.launch("m5_layernorm", 1, 256, 0, &mut args)
    }

    /// Append one position to the idx_k cache.
    pub fn launch_m5_idx_append(&self, ki: *mut std::ffi::c_void, cache: *mut std::ffi::c_void,
                                pos: *mut std::ffi::c_void, dsa_dim: usize) -> bool {
        let (mut a_ki, mut a_c, mut a_p) = (ki, cache, pos);
        let mut a_d = dsa_dim as i32;
        let mut args = [
            Self::arg_ptr(&mut a_ki), Self::arg_ptr(&mut a_c),
            Self::arg_ptr(&mut a_p), Self::arg_i32(&mut a_d),
        ];
        self.launch("m5_idx_append", ((dsa_dim + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// DSA indexer scoring over positions 0..=pos. scores must be pre-zeroed.
    pub fn launch_m5_idx_score(&self, qi: *mut std::ffi::c_void, wi: *mut std::ffi::c_void,
                               cache: *mut std::ffi::c_void, scores: *mut std::ffi::c_void,
                               pos: *mut std::ffi::c_void, n_heads: usize, dim: usize, max_pos: usize, w_scale: f32) -> bool {
        let (mut a_q, mut a_w, mut a_c, mut a_s, mut a_p) = (qi, wi, cache, scores, pos);
        let mut a_nh = n_heads as i32;
        let mut a_d = dim as i32;
        let mut a_ws = w_scale;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_c), Self::arg_ptr(&mut a_s),
            Self::arg_ptr(&mut a_p), Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_d),
            Self::arg_f32(&mut a_ws),
        ];
        let warps = max_pos + 1;
        let threads = 128u32;
        let blocks = ((warps as u32 * 32) + threads - 1) / threads;
        self.launch("m5_idx_score", blocks.max(1), threads, 0, &mut args)
    }

    /// Attention over an explicit selected-position list (DSA path).
    pub fn launch_m5_attn_idx(&self, q: *mut std::ffi::c_void, kc: *mut std::ffi::c_void,
                              vc: *mut std::ffi::c_void, out: *mut std::ffi::c_void,
                              scores: *mut std::ffi::c_void, sel: *mut std::ffi::c_void,
                              n_sel: usize, n_head: usize, n_kv: usize, hd: usize, scale: f32) -> bool {
        let (mut a_q, mut a_kc, mut a_vc, mut a_o, mut a_s, mut a_sel) = (q, kc, vc, out, scores, sel);
        let (mut a_ns, mut a_nh, mut a_nkv, mut a_hd) = (n_sel as i32, n_head as i32, n_kv as i32, hd as i32);
        let mut a_scale = scale;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_kc),
            Self::arg_ptr(&mut a_vc), Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_s), Self::arg_ptr(&mut a_sel),
            Self::arg_i32(&mut a_ns), Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_scale),
        ];
        self.launch("m5_attn_idx", n_head as u32, 128, 0, &mut args)
    }

    /// Zero a device float buffer (n floats).
    pub fn dev_zero_f32(&self, ptr: *mut std::ffi::c_void, n: usize) -> bool {
        let mut a_p = ptr;
        let mut a_n = n as i32;
        let mut args = [Self::arg_ptr(&mut a_p), Self::arg_i32(&mut a_n)];
        self.launch("dev_zero", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// Append one position to the int8 K/V caches with per-head scales.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_int8_dev(
        &self,
        k: &DevBuf,
        v: &DevBuf,
        k8: &DevBuf,
        v8: &DevBuf,
        ks: &DevBuf,
        vs: &DevBuf,
        pos: &DevBuf,
        n_kv: usize,
        hd: usize,
    ) -> bool {
        let (mut a_k, mut a_v, mut a_k8, mut a_v8, mut a_ks, mut a_vs) =
            (k.ptr(), v.ptr(), k8.ptr(), v8.ptr(), ks.ptr(), vs.ptr());
        let (mut a_pos, mut a_nkv, mut a_hd) = (pos.ptr(), n_kv as i32, hd as i32);
        let mut args = [
            Self::arg_ptr(&mut a_k),
            Self::arg_ptr(&mut a_v),
            Self::arg_ptr(&mut a_k8),
            Self::arg_ptr(&mut a_v8),
            Self::arg_ptr(&mut a_ks),
            Self::arg_ptr(&mut a_vs),
            Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
        ];
        self.launch("kv_store_int8", n_kv as u32, 128, 0, &mut args)
    }

    /// Causal GQA attention over int8 K/V codes.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_int8_dev(
        &self,
        q: &DevBuf,
        k8: &DevBuf,
        v8: &DevBuf,
        ks: &DevBuf,
        vs: &DevBuf,
        out: &DevBuf,
        scores: &DevBuf,
        pos: &DevBuf,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        scale: f32,
        scores_stride: usize,
    ) -> bool {
        let (mut a_q, mut a_k8, mut a_v8, mut a_ks, mut a_vs, mut a_o, mut a_s) =
            (q.ptr(), k8.ptr(), v8.ptr(), ks.ptr(), vs.ptr(), out.ptr(), scores.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd) =
            (pos.ptr(), n_head as i32, n_kv as i32, hd as i32);
        let mut a_scale = scale;
        let mut a_ss = scores_stride as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_k8),
            Self::arg_ptr(&mut a_v8),
            Self::arg_ptr(&mut a_ks),
            Self::arg_ptr(&mut a_vs),
            Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_s),
            Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_scale),
            Self::arg_i32(&mut a_ss),
        ];
        self.launch("attn_int8", n_head as u32, 128, 0, &mut args)
    }

    pub fn add_dev(&self, x: &DevBuf, y: &DevBuf, n: usize) -> bool {
        let (mut a_x, mut a_y, mut a_n) = (x.ptr(), y.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_n),
        ];
        self.launch("add_inplace", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    pub fn silu_mul_dev(&self, gate: &DevBuf, up: &DevBuf, out: &DevBuf, n: usize) -> bool {
        let (mut a_g, mut a_u, mut a_o, mut a_n) = (gate.ptr(), up.ptr(), out.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_u),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch("silu_mul", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// sigmoid(gate) * x — Muse/afmoe attention output gate.
    pub fn sigmoid_mul_dev(&self, gate: &DevBuf, x: &DevBuf, out: &DevBuf, n: usize) -> bool {
        let (mut a_g, mut a_x, mut a_o, mut a_n) = (gate.ptr(), x.ptr(), out.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch("sigmoid_mul", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// LM-head output transform: scale first, then tanh softcap around zero.
    pub fn logit_transform_dev(&self, x: &DevBuf, n: usize, scale: f32, cap: f32) -> bool {
        let (mut a_x, mut a_n, mut a_scale, mut a_cap) = (x.ptr(), n as i32, scale, cap);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_i32(&mut a_n),
            Self::arg_f32(&mut a_scale),
            Self::arg_f32(&mut a_cap),
        ];
        self.launch("logit_transform", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// Greedy argmax over rows of a [batch, rows] logits matrix with the
    /// given row stride, device-side. First-index-wins ties, matching the
    /// host crate::sample::argmax. Output is batch u32 token ids.
    pub fn argmax_rows_dev(&self, x: &DevBuf, out: &DevBuf, rows: usize, batch: usize, stride: usize) -> bool {
        let (mut a_x, mut a_o, mut a_r, mut a_b, mut a_s) =
            (x.ptr(), out.ptr(), rows as i32, batch as i32, stride as i64);
        let mut args = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_r),
            Self::arg_i32(&mut a_b),
            Self::arg_i64(&mut a_s),
        ];
        self.launch("argmax_rows", batch as u32, 256, 0, &mut args)
    }

    /// Exact-erf gelu x up — gemma-family FFN activation (ggml_gelu semantics).
    pub fn gelu_mul_dev(&self, gate: &DevBuf, up: &DevBuf, out: &DevBuf, n: usize) -> bool {
        let (mut a_g, mut a_u, mut a_o, mut a_n) = (gate.ptr(), up.ptr(), out.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g),
            Self::arg_ptr(&mut a_u),
            Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch("gelu_mul", ((n + 255) / 256) as u32, 256, 0, &mut args)
    }

    pub fn rmsnorm_batch(&self, x: &DevBuf, w: &DevBuf, out: &DevBuf, n: usize, batch: usize, eps: f32) -> bool {
        let (mut a_x, mut a_w, mut a_o) = (x.ptr(), w.ptr(), out.ptr());
        let (mut a_n, mut a_eps) = (n as i32, eps);
        let mut args = [
            Self::arg_ptr(&mut a_x), Self::arg_ptr(&mut a_w), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n), Self::arg_f32(&mut a_eps),
        ];
        let t = std::time::Instant::now();
        let r = self.launch_2d("rmsnorm_batch", 1, batch as u32, 256, &mut args);
        ELEM_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// x[t] += bias for every token in the batch (one launch for all tokens).
    pub fn add_bias_batch(&self, x: &DevBuf, bias: &DevBuf, n: usize, batch: usize) -> bool {
        let (mut a_x, mut a_b, mut a_n) = (x.ptr(), bias.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_x), Self::arg_ptr(&mut a_b), Self::arg_i32(&mut a_n),
        ];
        self.launch_2d("add_bias_batch", ((n + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    pub fn add_batch(&self, x: &DevBuf, y: &DevBuf, n: usize, batch: usize) -> bool {
        let (mut a_x, mut a_y, mut a_n) = (x.ptr(), y.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_x), Self::arg_ptr(&mut a_y), Self::arg_i32(&mut a_n),
        ];
        self.launch_2d("add_batch_inplace", ((n + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    pub fn silu_mul_batch(&self, g: &DevBuf, u: &DevBuf, o: &DevBuf, n: usize, batch: usize) -> bool {
        let (mut a_g, mut a_u, mut a_o, mut a_n) = (g.ptr(), u.ptr(), o.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g), Self::arg_ptr(&mut a_u), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch_2d("silu_mul_batch", ((n + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    /// Batched sigmoid(gate) * x — Muse/afmoe attention output gate.
    pub fn sigmoid_mul_batch(&self, g: &DevBuf, x: &DevBuf, o: &DevBuf, n: usize, batch: usize) -> bool {
        let (mut a_g, mut a_x, mut a_o, mut a_n) = (g.ptr(), x.ptr(), o.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g), Self::arg_ptr(&mut a_x), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch_2d("sigmoid_mul_batch", ((n + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    /// Batched gelu(exact-erf) multiply for gemma-family FFNs.
    pub fn gelu_mul_batch(&self, g: &DevBuf, u: &DevBuf, o: &DevBuf, n: usize, batch: usize) -> bool {
        let (mut a_g, mut a_u, mut a_o, mut a_n) = (g.ptr(), u.ptr(), o.ptr(), n as i32);
        let mut args = [
            Self::arg_ptr(&mut a_g), Self::arg_ptr(&mut a_u), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_n),
        ];
        self.launch_2d("gelu_mul_batch", ((n + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_batch(&self, q: &DevBuf, k: &DevBuf, pos0: usize, n_head: usize,
                      n_kv: usize, hd: usize, theta: f32, batch: usize, neox: bool,
                      scaling: (i32, f32, f32, f32, f32)) -> bool {
        let (mut a_q, mut a_k) = (q.ptr(), k.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd) =
            (pos0 as i32, n_head as i32, n_kv as i32, hd as i32);
        let mut a_theta = theta;
        let mut a_neox = neox as i32;
        let (mut a_st, mut a_sf, mut a_sl, mut a_sh, mut a_so) = scaling;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_k), Self::arg_i32(&mut a_pos),
            Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_theta), Self::arg_i32(&mut a_neox),
            Self::arg_i32(&mut a_st), Self::arg_f32(&mut a_sf), Self::arg_f32(&mut a_sl),
            Self::arg_f32(&mut a_sh), Self::arg_f32(&mut a_so),
        ];
        let total = (n_head + n_kv) * hd / 2;
        self.launch_2d("rope_batch", ((total + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_batch(&self, k: &DevBuf, v: &DevBuf, kc: &DevBuf, vc: &DevBuf,
                          pos0: usize, n_kv: usize, hd: usize, batch: usize) -> bool {
        let (mut a_k, mut a_v, mut a_kc, mut a_vc) = (k.ptr(), v.ptr(), kc.ptr(), vc.ptr());
        let (mut a_pos, mut a_nkv, mut a_hd) = (pos0 as i32, n_kv as i32, hd as i32);
        let mut args = [
            Self::arg_ptr(&mut a_k), Self::arg_ptr(&mut a_v), Self::arg_ptr(&mut a_kc),
            Self::arg_ptr(&mut a_vc), Self::arg_i32(&mut a_pos), Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd),
        ];
        self.launch_2d("kv_store_batch", ((n_kv * hd + 127) / 128) as u32, batch as u32, 128, &mut args)
    }

    /// RoPE with one position per batch row (mixed batches, chunked prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batch_pos(&self, q: &DevBuf, k: &DevBuf, positions: &DevBuf,
                          n_head: usize, n_kv: usize, hd: usize, theta: f32,
                          batch: usize, neox: bool,
                          scaling: (i32, f32, f32, f32, f32)) -> bool {
        let (mut a_q, mut a_k, mut a_pos) = (q.ptr(), k.ptr(), positions.ptr());
        let (mut a_nh, mut a_nkv, mut a_hd) = (n_head as i32, n_kv as i32, hd as i32);
        let mut a_theta = theta;
        let mut a_neox = neox as i32;
        let (mut a_st, mut a_sf, mut a_sl, mut a_sh, mut a_so) = scaling;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_k), Self::arg_ptr(&mut a_pos),
            Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_theta), Self::arg_i32(&mut a_neox),
            Self::arg_i32(&mut a_st), Self::arg_f32(&mut a_sf), Self::arg_f32(&mut a_sl),
            Self::arg_f32(&mut a_sh), Self::arg_f32(&mut a_so),
        ];
        let total = (n_head + n_kv) * hd / 2;
        self.launch_2d("rope_batch_pos", ((total + 255) / 256) as u32, batch as u32, 256, &mut args)
    }

    /// Store one K/V row per batch token into paged KV blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_paged_batch(&self, k: &DevBuf, v: &DevBuf, kc: &DevBuf,
                                vc: &DevBuf, positions: &DevBuf, tables: &DevBuf,
                                table_stride: usize, n_kv: usize, hd: usize,
                                batch: usize, bs_shift: usize) -> bool {
        let (mut a_k, mut a_v, mut a_kc, mut a_vc) = (k.ptr(), v.ptr(), kc.ptr(), vc.ptr());
        let (mut a_pos, mut a_tbl) = (positions.ptr(), tables.ptr());
        let (mut a_ts, mut a_nkv, mut a_hd, mut a_sh) =
            (table_stride as i32, n_kv as i32, hd as i32, bs_shift as i32);
        let mut args = [
            Self::arg_ptr(&mut a_k), Self::arg_ptr(&mut a_v), Self::arg_ptr(&mut a_kc),
            Self::arg_ptr(&mut a_vc), Self::arg_ptr(&mut a_pos), Self::arg_ptr(&mut a_tbl),
            Self::arg_i32(&mut a_ts), Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd),
            Self::arg_i32(&mut a_sh),
        ];
        self.launch_2d("kv_store_paged_batch", ((n_kv * hd + 127) / 128) as u32,
                       batch as u32, 128, &mut args)
    }

    /// int8 paged KV store: one block per (kv head, row).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_paged_int8_batch(&self, k: &DevBuf, v: &DevBuf, k8: &DevBuf,
                                     v8: &DevBuf, ks: &DevBuf, vs: &DevBuf,
                                     positions: &DevBuf, tables: &DevBuf,
                                     table_stride: usize, n_kv: usize, hd: usize,
                                     batch: usize, bs_shift: usize) -> bool {
        let (mut a_k, mut a_v, mut a_k8, mut a_v8, mut a_ks, mut a_vs) =
            (k.ptr(), v.ptr(), k8.ptr(), v8.ptr(), ks.ptr(), vs.ptr());
        let (mut a_pos, mut a_tbl) = (positions.ptr(), tables.ptr());
        let (mut a_ts, mut a_nkv, mut a_hd, mut a_sh) =
            (table_stride as i32, n_kv as i32, hd as i32, bs_shift as i32);
        let mut args = [
            Self::arg_ptr(&mut a_k), Self::arg_ptr(&mut a_v), Self::arg_ptr(&mut a_k8),
            Self::arg_ptr(&mut a_v8), Self::arg_ptr(&mut a_ks), Self::arg_ptr(&mut a_vs),
            Self::arg_ptr(&mut a_pos), Self::arg_ptr(&mut a_tbl), Self::arg_i32(&mut a_ts),
            Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd), Self::arg_i32(&mut a_sh),
        ];
        self.launch_2d("kv_store_paged_int8_batch", n_kv as u32, batch as u32, 128, &mut args)
    }

    /// Copy `len` logical positions of a sequence into contiguous scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_gather_int8(&self, k8: &DevBuf, v8: &DevBuf, ks: &DevBuf,
                          vs: &DevBuf, kscr: &DevBuf, vscr: &DevBuf, table: &DevBuf,
                          len: usize, n_kv: usize, hd: usize, bs_shift: usize, base: usize) -> bool {
        let (mut a_k8, mut a_v8, mut a_ks, mut a_vs) =
            (k8.ptr(), v8.ptr(), ks.ptr(), vs.ptr());
        let (mut a_kscr, mut a_vscr) = (kscr.ptr(), vscr.ptr());
        let (mut a_tbl, mut a_len, mut a_nkv, mut a_hd, mut a_sh) =
            (table.ptr(), len as i32, n_kv as i32, hd as i32, bs_shift as i32);
        let mut a_base = base as i32;
        let mut args = [
            Self::arg_ptr(&mut a_k8), Self::arg_ptr(&mut a_v8), Self::arg_ptr(&mut a_ks),
            Self::arg_ptr(&mut a_vs), Self::arg_ptr(&mut a_kscr), Self::arg_ptr(&mut a_vscr),
            Self::arg_ptr(&mut a_tbl), Self::arg_i32(&mut a_len), Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd), Self::arg_i32(&mut a_sh), Self::arg_i32(&mut a_base),
        ];
        let total = len * n_kv * hd;
        self.launch("kv_gather_int8", ((total + 255) / 256) as u32, 256, 0, &mut args)
    }

    pub fn kv_gather_paged(&self, kc: &DevBuf, vc: &DevBuf, kscr: &DevBuf,
                           vscr: &DevBuf, table: &DevBuf, len: usize, n_kv: usize,
                           hd: usize, bs_shift: usize, base: usize) -> bool {
        let (mut a_kc, mut a_vc, mut a_ks, mut a_vs) =
            (kc.ptr(), vc.ptr(), kscr.ptr(), vscr.ptr());
        let (mut a_tbl, mut a_len, mut a_nkv, mut a_hd, mut a_sh) =
            (table.ptr(), len as i32, n_kv as i32, hd as i32, bs_shift as i32);
        let mut a_base = base as i32;
        let mut args = [
            Self::arg_ptr(&mut a_kc), Self::arg_ptr(&mut a_vc), Self::arg_ptr(&mut a_ks),
            Self::arg_ptr(&mut a_vs), Self::arg_ptr(&mut a_tbl), Self::arg_i32(&mut a_len),
            Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd), Self::arg_i32(&mut a_sh),
            Self::arg_i32(&mut a_base),
        ];
        let total = len * n_kv * hd;
        self.launch("kv_gather_paged", ((total + 255) / 256) as u32, 256, 0, &mut args)
    }

    /// Paged attention for a mixed batch: every row has its own position and
    /// block table row.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_paged_batch(&self, q: &DevBuf, kc: &DevBuf, vc: &DevBuf,
                            out: &DevBuf, scores: &DevBuf, positions: &DevBuf,
                            tables: &DevBuf, table_stride: usize, n_head: usize,
                            n_kv: usize, hd: usize, scale: f32, batch: usize,
                            scores_stride: usize, bs_shift: usize, win: usize) -> bool {
        let (mut a_q, mut a_kc, mut a_vc, mut a_o, mut a_s) =
            (q.ptr(), kc.ptr(), vc.ptr(), out.ptr(), scores.ptr());
        let (mut a_pos, mut a_tbl) = (positions.ptr(), tables.ptr());
        let (mut a_ts, mut a_nh, mut a_nkv, mut a_hd, mut a_ss, mut a_sh) =
            (table_stride as i32, n_head as i32, n_kv as i32, hd as i32,
             scores_stride as i32, bs_shift as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_kc), Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_s), Self::arg_ptr(&mut a_pos),
            Self::arg_ptr(&mut a_tbl), Self::arg_i32(&mut a_ts), Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd), Self::arg_f32(&mut a_scale),
            Self::arg_i32(&mut a_ss), Self::arg_i32(&mut a_sh), Self::arg_i32(&mut a_win),
        ];
        let t = std::time::Instant::now();
        let r = self.launch_2d("attn_paged_batch", n_head as u32, batch as u32, 128, &mut args);
        ATTN_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// Split-K flash-decode attention over paged f32 KV: positions split into
    /// up to 32 tiles computed in parallel blocks, merged with exact flash
    /// rescaling. Replaces attn_paged_batch for decode shapes — the old kernel
    /// serialized the position sweep inside each thread at ~2% occupancy.
    /// Tile geometry derives inside the kernels from device-side positions,
    /// so the pair is CUDA-graph safe. `part` scratch: batch*n_head*32*(hd+2)
    /// floats. Guards: hd % 32 == 0, 32 <= hd <= 128.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_paged_sk(&self, q: &DevBuf, kc: &DevBuf, vc: &DevBuf,
                         part: &DevBuf, out: &DevBuf, positions: &DevBuf,
                         tables: &DevBuf, table_stride: usize, n_head: usize,
                         n_kv: usize, hd: usize, scale: f32, batch: usize,
                         bs_shift: usize, win: usize, ctx: usize) -> bool {
        if hd % 32 != 0 || hd > 128 || hd < 32 {
            return false;
        }
        // Debug/verification gate: force the single-pass paged kernel so the
        // decode attention reduction order matches prefill bit-for-bit.
        if std::env::var("TENSORHIVE_NO_PSK").is_ok() {
            return false;
        }
        if !self.kernels.contains_key("attn_paged_sk") || !self.kernels.contains_key("attn_paged_sk_comb") {
            return false;
        }
        let (mut a_q, mut a_kc, mut a_vc, mut a_p) = (q.ptr(), kc.ptr(), vc.ptr(), part.ptr());
        let (mut a_pos, mut a_tbl) = (positions.ptr(), tables.ptr());
        let (mut a_ts, mut a_nh, mut a_nkv, mut a_hd, mut a_sh) =
            (table_stride as i32, n_head as i32, n_kv as i32, hd as i32, bs_shift as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut pargs = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_kc), Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_p), Self::arg_ptr(&mut a_pos), Self::arg_ptr(&mut a_tbl),
            Self::arg_i32(&mut a_ts), Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd), Self::arg_f32(&mut a_scale), Self::arg_i32(&mut a_sh),
            Self::arg_i32(&mut a_win),
        ];
        let t = std::time::Instant::now();
        let tile_max = ctx.div_ceil(32).max(64);
        let smem = (hd * 4 + 16 + 8 * hd * 4 + tile_max * 4 + 256) as u32;
        let gx = (n_head * batch) as u32;
        let r1 = self.launch_xy("attn_paged_sk", gx, 32, 256, smem, &mut pargs);
        if !r1 {
            return false;
        }
        let (mut a_p2, mut a_pos2, mut a_o) = (part.ptr(), positions.ptr(), out.ptr());
        let (mut a_nh2, mut a_hd2, mut a_win2) = (n_head as i32, hd as i32, win as i32);
        let mut cargs = [
            Self::arg_ptr(&mut a_p2), Self::arg_ptr(&mut a_pos2), Self::arg_ptr(&mut a_o),
            Self::arg_i32(&mut a_nh2), Self::arg_i32(&mut a_hd2), Self::arg_i32(&mut a_win2),
        ];
        let r2 = self.launch_xy("attn_paged_sk_comb", gx, 1, 128, 0, &mut cargs);
        if crate::cuda::debug_enabled() {
            eprintln!("[attn-sk] nh{n_head} b{batch} win{win} ok={r2}");
        }
        ATTN_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r2
    }

    /// Paged attention over int8 KV codes with per-head scales.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_paged_int8_batch(&self, q: &DevBuf, k8: &DevBuf, v8: &DevBuf,
                                 ks: &DevBuf, vs: &DevBuf, out: &DevBuf,
                                 scores: &DevBuf, positions: &DevBuf,
                                 tables: &DevBuf, table_stride: usize,
                                 n_head: usize, n_kv: usize, hd: usize, scale: f32,
                                 batch: usize, scores_stride: usize,
                                 bs_shift: usize, win: usize) -> bool {
        let (mut a_q, mut a_k8, mut a_v8, mut a_ks, mut a_vs, mut a_o, mut a_s) =
            (q.ptr(), k8.ptr(), v8.ptr(), ks.ptr(), vs.ptr(), out.ptr(), scores.ptr());
        let (mut a_pos, mut a_tbl) = (positions.ptr(), tables.ptr());
        let (mut a_ts, mut a_nh, mut a_nkv, mut a_hd, mut a_ss, mut a_sh) =
            (table_stride as i32, n_head as i32, n_kv as i32, hd as i32,
             scores_stride as i32, bs_shift as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_k8), Self::arg_ptr(&mut a_v8),
            Self::arg_ptr(&mut a_ks), Self::arg_ptr(&mut a_vs), Self::arg_ptr(&mut a_o),
            Self::arg_ptr(&mut a_s), Self::arg_ptr(&mut a_pos), Self::arg_ptr(&mut a_tbl),
            Self::arg_i32(&mut a_ts), Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_nkv),
            Self::arg_i32(&mut a_hd), Self::arg_f32(&mut a_scale), Self::arg_i32(&mut a_ss),
            Self::arg_i32(&mut a_sh), Self::arg_i32(&mut a_win),
        ];
        let t = std::time::Instant::now();
        let r = self.launch_2d("attn_paged_int8_batch", n_head as u32, batch as u32, 128, &mut args);
        ATTN_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_batch(&self, q: &DevBuf, kc: &DevBuf, vc: &DevBuf, out: &DevBuf,
                      scores: &DevBuf, pos0: usize, n_head: usize, n_kv: usize,
                      hd: usize, scale: f32, batch: usize, scores_stride: usize, win: usize, base: usize) -> bool {
        let (mut a_q, mut a_kc, mut a_vc, mut a_o, mut a_s) =
            (q.ptr(), kc.ptr(), vc.ptr(), out.ptr(), scores.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd, mut a_ss) =
            (pos0 as i32, n_head as i32, n_kv as i32, hd as i32, scores_stride as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut a_base = base as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_kc), Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_o), Self::arg_ptr(&mut a_s), Self::arg_i32(&mut a_pos),
            Self::arg_i32(&mut a_nh), Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd),
            Self::arg_f32(&mut a_scale), Self::arg_i32(&mut a_ss), Self::arg_i32(&mut a_win),
            Self::arg_i32(&mut a_base),
        ];
        let t = std::time::Instant::now();
        let r = self.launch_2d("attn_batch", n_head as u32, batch as u32, 128, &mut args);
        ATTN_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// Flash-attention prefill: queries are tiled FA_QT per CTA and K/V tiles
    /// are staged in shared memory once per tile.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash(&self, q: &DevBuf, kc: &DevBuf, vc: &DevBuf, out: &DevBuf,
                      pos0: usize, n_head: usize, n_kv: usize, hd: usize,
                      scale: f32, batch: usize, win: usize, base: usize) -> bool {
        if hd != 128 {
            return false;
        }
        let (mut a_q, mut a_kc, mut a_vc, mut a_o) = (q.ptr(), kc.ptr(), vc.ptr(), out.ptr());
        let (mut a_pos, mut a_nh, mut a_nkv, mut a_hd, mut a_b) =
            (pos0 as i32, n_head as i32, n_kv as i32, hd as i32, batch as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut a_base = base as i32;
        let mut args = [
            Self::arg_ptr(&mut a_q), Self::arg_ptr(&mut a_kc), Self::arg_ptr(&mut a_vc),
            Self::arg_ptr(&mut a_o), Self::arg_i32(&mut a_pos), Self::arg_i32(&mut a_nh),
            Self::arg_i32(&mut a_nkv), Self::arg_i32(&mut a_hd), Self::arg_f32(&mut a_scale),
            Self::arg_i32(&mut a_b), Self::arg_i32(&mut a_win), Self::arg_i32(&mut a_base),
        ];
        let grid_y = ((batch + 7) / 8) as u32;
        self.launch_2d("attn_flash", n_head as u32, grid_y, 128, &mut args)
    }

    /// y = W x through the dp4a path: quantize the activation to Q8 once, then
    /// run the integer GEMV. Returns false if the type has no dp4a kernel.
    pub fn gemv_dev_dp4a(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
    ) -> bool {
        let (kname, block_bytes) = match kernel_name_q8(dtype) {
            Some(v) => v,
            None => return false,
        };
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let qf = match self.kernels.get("quantize_q8") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let _nblocks = match quant::nbytes(dtype, cols) {
            Ok(n) => n / block_bytes,
            Err(_) => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_scratch(&mut s, cols, rows) {
            return false;
        }
        // 1. quantize the activation (one warp per 32 values)
        let mut a_x = x.ptr();
        let mut a_q = s.q8;
        let mut a_d = s.q8d;
        let mut a_s = s.q8s;
        let mut a_n = cols as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_ptr(&mut a_s),
            Self::arg_i32(&mut a_n),
        ];
        let qwarps = (cols / 32) as u32;
        let qgrid = ((qwarps + 3) / 4).max(1);
        unsafe {
            if cu_launch(
                qf,
                qgrid,
                1,
                1,
                128,
                1,
                1,
                0,
                self.stream,
                qargs.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return false;
            }
        }
        // 2. integer GEMV
                let w = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::Quant) {
            Some(w) => w,
            None => return false,
        };

        // Vectorized warp-per-row kernels measurably saturate the memory bus
        // (~836 vs ~620 GB/s on HBM-scale Q4_K shapes, RTX 5090 Laptop). They
        // need 16-byte aligned rows, which holds for every K-quant tensor
        // (row stride is a multiple of 144/210 ... only q4k's 144 guarantees
        // 16 | row_bytes, so the q6k variant uses 2-byte assembly loads).
        let v2name = match dtype {
            t if t == quant::GGML_TYPE_Q4_K && w.row_bytes % 16 == 0 && cols % 256 == 0 => {
                Some("gemv_q4_k_q8v2")
            }
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => Some("gemv_q6_k_q8v2"),
            _ => None,
        };
        let v2func = v2name.and_then(|n| self.kernels.get(n)).copied();
        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let (launch_func, grid, block) = if std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() {
            if let Some(f) = v2func {
                // one warp per row, four warps per block
                (f, ((rows + 3) / 4).max(1) as u32, 128)
            } else {
                (func, rows.max(1) as u32, warps * 32)
            }
        } else {
            (func, rows.max(1) as u32, warps * 32)
        };
        let mut a_w = w.ptr;
        let mut a_q8 = s.q8;
        let mut a_q8d = s.q8d;
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = w.row_bytes as i32;
        let mut a_nb = w.nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        unsafe {
            cu_launch(
                launch_func,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Strided batched f16 GEMM: `count` matrices with the given byte
    /// strides between consecutive A, B and C matrices.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f16_batched(
        &self,
        a: *mut c_void,
        b: *mut c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        stride_a: usize,
        stride_b: usize,
        stride_c: usize,
        transpose_a: bool,
        count: usize,
    ) -> bool {
        let f = match self.gemm_batched {
            Some(f) => f,
            None => return false,
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let op = if transpose_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let rc = unsafe {
            f(
                self.handle,
                op,
                CUBLAS_OP_N,
                m as i32,
                n as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                a,
                CUDA_R_16F,
                lda as i32,
                stride_a as i64,
                b,
                CUDA_R_16F,
                ldb as i32,
                stride_b as i64,
                &beta as *const f32 as *const c_void,
                c,
                CUDA_R_32F,
                ldc as i32,
                stride_c as i64,
                count as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if rc != 0 {
            eprintln!("[ac] strided gemm rc={rc} m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} opT={transpose_a} cnt={count}");
        }
        rc == 0
    }

    /// Attention through tensor cores: S = Q K^T for every head and O = P V as
    /// single batched cuBLAS f16 GEMMs, with one causal-softmax launch between
    /// them. `scores` holds n_head * batch * ctx f32 and `probs` the same
    /// count of f16.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_cublas(
        &self,
        q: &DevBuf,
        kc: &DevBuf,
        vc: &DevBuf,
        out: &DevBuf,
        scores: &DevBuf,
        probs: &DevBuf,
        pos0: usize,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        scale: f32,
        batch: usize,
        win: usize,
        base: usize,
    ) -> bool {
        let sm = match self.kernels.get("attn_softmax_f16") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        if !self.graphs_available() && self.gemm_batched.is_none() {
            return false;
        }
        let nhd = n_head * hd;
        let nkd = n_kv * hd;
        // B07: the scratch holds only positions [base, pos0 + batch) — every
        // position-sized quantity uses the compact length; masking math in
        // the softmax kernel stays in absolute positions.
        let p_len = pos0 + batch - base;
        // cuBLAS f16 GEMM needs the leading dimension to be a multiple of 8.
        let p_pad = (p_len + 7) & !7;
        let need = (batch * nhd).max(p_len * nkd) * 2;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_attn_scratch(&mut s, need) {
            return false;
        }
        let q16 = DevBuf::view(s.aq16, batch * nhd * 2);
        let k16 = DevBuf::view(s.ak16, p_len * nkd * 2);
        let v16 = DevBuf::view(s.av16, p_len * nkd * 2);
        let t_conv = std::time::Instant::now();
        // Convert the batch of queries and the live KV range to f16.
        for (src, dst, n) in [
            (q, &q16, batch * nhd),
            (kc, &k16, p_len * nkd),
            (vc, &v16, p_len * nkd),
        ] {
            let conv = match self.kernels.get("f32_to_f16") {
                Some(f) => *f,
                None => return false,
            };
            let mut a_src = src.ptr();
            let mut a_dst = dst.ptr();
            let mut a_n = n as i32;
            let mut args = [
                Self::arg_ptr(&mut a_src),
                Self::arg_ptr(&mut a_dst),
                Self::arg_i32(&mut a_n),
            ];
            unsafe {
                if launch(conv, ((n + 255) / 256) as u32, 1, 1, 256, 1, 1, 0,
                    std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()) != 0
                {
                    return false;
                }
            }
        }
        let timing = std::env::var("T_AC_TIME").is_ok();
        if timing {
            unsafe { (self.sync)() };
            AC_CONV_NS.fetch_add(t_conv.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t_qk = std::time::Instant::now();
        // S = K^T Q: C[P, B] = K^T[P, hd] x Q[hd, B]. Query heads that share a
        // KV head reuse the same K matrix, so one strided call per KV group.
        let heads_per_kv = n_head / n_kv;
        for g in 0..n_kv {
            let a = (k16.ptr() as usize + g * hd * 2) as *mut c_void;
            let b = (q16.ptr() as usize + g * heads_per_kv * hd * 2) as *mut c_void;
            let c = (scores.ptr() as usize + g * heads_per_kv * batch * p_len * 4) as *mut c_void;
            if !self.gemm_f16_batched(
                a, b, c, p_len, batch, hd, nkd, nhd, p_len,
                0, hd, batch * p_len, true, heads_per_kv,
            ) {
                return false;
            }
        }
        if timing {
            unsafe { (self.sync)() };
            AC_QK_NS.fetch_add(t_qk.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t_sm = std::time::Instant::now();
        // Causal softmax for every (head, token) in one launch.
        let mut a_sc = scores.ptr();
        let mut a_p = probs.ptr();
        let (mut a_b, mut a_pl, mut a_pos, mut a_rs, mut a_ps) =
            (batch as i32, p_len as i32, pos0 as i32, batch as i32, p_pad as i32);
        let mut a_scale = scale;
        let mut a_win = win as i32;
        let mut a_base = base as i32;
        let mut sargs = [
            Self::arg_ptr(&mut a_sc),
            Self::arg_ptr(&mut a_p),
            Self::arg_i32(&mut a_b),
            Self::arg_i32(&mut a_pl),
            Self::arg_i32(&mut a_pos),
            Self::arg_i32(&mut a_rs),
            Self::arg_i32(&mut a_ps),
            Self::arg_f32(&mut a_scale),
            Self::arg_i32(&mut a_win),
            Self::arg_i32(&mut a_base),
        ];
        unsafe {
            if launch(sm, n_head as u32, batch as u32, 1, 128, 1, 1, 0,
                std::ptr::null_mut(), sargs.as_mut_ptr(), std::ptr::null_mut()) != 0
            {
                return false;
            }
        }
        if timing {
            unsafe { (self.sync)() };
            AC_SOFTMAX_NS.fetch_add(t_sm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t_pv = std::time::Instant::now();
        // O = V^T P: C[hd, B] = V^T[hd, P] x P[P, B], again one call per KV
        // group (V is shared, the probability and output blocks are strided).
        let mut ok = true;
        for g in 0..n_kv {
            let a = (v16.ptr() as usize + g * hd * 2) as *mut c_void;
            let b = (probs.ptr() as usize + g * heads_per_kv * batch * p_pad * 2) as *mut c_void;
            let c = (out.ptr() as usize + g * heads_per_kv * hd * 4) as *mut c_void;
            ok = ok
                && self.gemm_f16_batched(
                    a, b, c, hd, batch, p_len, nkd, p_pad, nhd,
                    0, batch * p_pad, hd, false, heads_per_kv,
                );
        }
        if timing {
            unsafe { (self.sync)() };
            AC_PV_NS.fetch_add(t_pv.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// Return (and memoize) the int8 weight replica of a quantized tensor:
    /// symmetric per-32-block Q8 written straight from the quantized blocks.
    fn weight_q8(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> Option<Q8Tensor> {
        use quant::*;
        let mut cache = self.tensors_q8.lock().ok()?;
        if let Some(t) = cache.get(name) {
            if t.rows == rows && t.cols == cols {
                return Some(*t);
            }
        }
        if cols % 32 != 0 {
            return None;
        }
        let (kname, block, threads) = match dtype {
            GGML_TYPE_Q4_K => ("dequant_q4_k_to_q8", 144usize, 256u32),
            GGML_TYPE_Q6_K => ("dequant_q6_k_to_q8", 210, 256),
            GGML_TYPE_Q8_0 => ("dequant_q8_0_to_q8", 34, 32),
            _ => return None,
        };
        let bs = quant::block_size(dtype)?;
        let n = rows.checked_mul(cols)?;
        if n % bs != 0 || bytes.len() < n / bs * block {
            return None;
        }
        let nb = n / 32;
        let w_need = n;
        let s_need = nb.checked_mul(4)?;
        let qf = *self.kernels.get(kname)?;
        let launch = self.cu_launch?;
        if !self.reserve(w_need + s_need) {
            return None;
        }
        let wptr = match self.alloc_raw(w_need) {
            Some(p) => p,
            None => {
                self.used.fetch_sub(w_need + s_need, Ordering::Relaxed);
                return None;
            }
        };
        let sptr = match self.alloc_raw(s_need) {
            Some(p) => p,
            None => {
                unsafe { (self.free)(wptr) };
                self.used.fetch_sub(w_need + s_need, Ordering::Relaxed);
                return None;
            }
        };
        // Transient device copy of the quantized source bytes.
        let src_len = n / bs * block;
        let src = match self.upload_raw(&bytes[..src_len]) {
            Some(p) => p,
            None => {
                unsafe { (self.free)(wptr) };
                unsafe { (self.free)(sptr) };
                self.used.fetch_sub(w_need + s_need, Ordering::Relaxed);
                return None;
            }
        };
        let mut a_src = src;
        let mut a_dst = wptr;
        let mut a_sc = sptr;
        let mut args = [
            Self::arg_ptr(&mut a_src),
            Self::arg_ptr(&mut a_dst),
            Self::arg_ptr(&mut a_sc),
        ];
        let nblocks = n / bs;
        let rc = unsafe {
            launch(qf, nblocks as u32, 1, 1, threads, 1, 1, 0,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut())
        };
        unsafe { (self.free)(src) };
        self.used.fetch_sub(src_len, Ordering::Relaxed);
        if rc != 0 {
            unsafe { (self.free)(wptr) };
            unsafe { (self.free)(sptr) };
            self.used.fetch_sub(w_need + s_need, Ordering::Relaxed);
            return None;
        }
        let q = Q8Tensor { w: wptr, s: sptr, rows, cols };
        cache.insert(name.to_string(), q);
        Some(q)
    }

    /// Int8 tensor-core batched GEMM: Y[batch, rows] = X[batch, cols] * W^T
    /// with per-32-block f32 scales on both operands. Returns false when the
    /// dtype has no dequant kernel or the batch is unsuitable.
    pub fn gemm_dev_q8_batch(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
        batch: usize,
    ) -> bool {
        if batch == 0 || cols % 32 != 0 {
            return false;
        }
        let t = match self.weight_q8(name, rows, cols, dtype, bytes) {
            Some(t) => t,
            None => return false,
        };
        let nb = cols / 32;
        let qf = match self.kernels.get("quantize_q8_batch") {
            Some(f) => *f,
            None => return false,
        };
        let gf = match self.kernels.get("gemm_q8_batch") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_batch_scratch(&mut s, batch * cols, batch * nb) {
            return false;
        }
        // Quantize the activation batch to Q8 (already in the scratch buffers).
        let mut a_x = x.ptr();
        let mut a_q = s.bq8;
        let mut a_d = s.bq8d;
        let mut a_n = cols as i32;
        let mut a_nv = batch as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_i32(&mut a_n),
            Self::arg_i32(&mut a_nv),
        ];
        let qblocks = (batch * nb) as u32;
        let qgrid = ((qblocks + 3) / 4).max(1);
        unsafe {
            if launch(qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut()) != 0
            {
                return false;
            }
        }
        // Int8 tensor-core GEMM.
        let mut a_w = t.w;
        let mut a_ws = t.s;
        let mut a_xq = s.bq8;
        let mut a_xs = s.bq8d;
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_nbk = nb as i32;
        let mut a_batch = batch as i32;
        let mut gargs = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_ws),
            Self::arg_ptr(&mut a_xq),
            Self::arg_ptr(&mut a_xs),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_nbk),
            Self::arg_i32(&mut a_batch),
        ];
        let grid_x = ((rows + 127) / 128) as u32;
        let grid_y = ((batch + 255) / 256) as u32;
        unsafe {
            launch(gf, grid_x, grid_y, 1, 512, 1, 1, 0,
                self.stream, gargs.as_mut_ptr(), std::ptr::null_mut()) == 0
        }
    }

    /// BF16 tensor-core GEMM for already-resident BF16 weights and fp32
    /// device activations. Layout matches gemm_dev_batch: W row-major
    /// [rows,cols], X row-major [batch,cols], Y row-major [batch,rows]
    /// (equivalently column-major C [rows,batch]). Used by draft models whose
    /// native checkpoint format is BF16; only the tiny activation tile is
    /// converted on device.
    pub fn gemm_bf16_dev(
        &self,
        w_ptr: *mut c_void,
        x: *mut c_void,
        y: *mut c_void,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> bool {
        if batch == 0 || w_ptr.is_null() || x.is_null() || y.is_null() {
            return false;
        }
        let conv = match self.kernels.get("f32_to_bf16") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let gemm = match self.gemm {
            Some(g) if !self.handle.is_null() => g,
            _ => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if s.cap_bf16 < batch * cols {
            self.cached_free(s.bf16, s.cap_bf16 * 2);
            s.bf16 = std::ptr::null_mut();
            s.cap_bf16 = 0;
            s.bf16 = match self.cached_alloc(batch * cols * 2) {
                Some(p) => p,
                None => return false,
            };
            s.cap_bf16 = batch * cols;
        }
        let dx = s.bf16;
        let mut a_x = x;
        let mut a_dx = dx;
        let mut a_n = (batch * cols) as i32;
        let mut cargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_dx),
            Self::arg_i32(&mut a_n),
        ];
        let grid = ((batch * cols + 255) / 256) as u32;
        unsafe {
            if launch(conv, grid, 1, 1, 256, 1, 1, 0,
                self.stream, cargs.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return false;
            }
        }
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let rc = unsafe {
            gemm(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows as i32,
                batch as i32,
                cols as i32,
                &alpha as *const f32 as *const c_void,
                w_ptr as *const c_void,
                CUDA_R_16BF,
                cols as i32,
                dx as *const c_void,
                CUDA_R_16BF,
                cols as i32,
                &beta as *const f32 as *const c_void,
                y,
                CUDA_R_32F,
                rows as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        rc == 0
    }

    /// Batched GEMM through cuBLAS f16 (tensor cores). Weights are
    /// dequantized to f16 once and cached; the batch of activations is
    /// converted on the host. Returns false on unsupported weights.
    pub fn gemm_dev_batch(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
        batch: usize,
    ) -> bool {
        if batch == 0 {
            return false;
        }
                let w_ptr = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::F16) {
            Some(w) => w.ptr,
            None => return false,
        };

        // Convert the whole batch to f16 on the device. Round-tripping through
        // the host here would force a full sync before every GEMM.
        let conv = match self.kernels.get("f32_to_f16") {
            Some(f) => *f,
            None => return false,
        };
        let launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if s.cap_bf16 < batch * cols {
            self.cached_free(s.bf16, s.cap_bf16 * 2);
            s.bf16 = std::ptr::null_mut();
            s.cap_bf16 = 0;
            s.bf16 = match self.cached_alloc(batch * cols * 2) {
                Some(p) => p,
                None => return false,
            };
            s.cap_bf16 = batch * cols;
        }
        let dx = s.bf16;
        let mut a_x = x.ptr();
        let mut a_dx = dx;
        let mut a_n = (batch * cols) as i32;
        let mut cargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_dx),
            Self::arg_i32(&mut a_n),
        ];
        let grid = ((batch * cols + 255) / 256) as u32;
        unsafe {
            if launch(conv, grid, 1, 1, 256, 1, 1, 0,
                self.stream, cargs.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return false;
            }
        }
        let t_gemm = std::time::Instant::now();
        let ph = dbg_flag("TENSORHIVE_PHASE");
        if ph { unsafe { (self.sync)() }; }
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // Y row-major [batch, rows] == column-major [rows, batch].
        // A = W row-major [rows, cols] used as column-major [cols, rows],
        // transposed -> [rows, cols]; B = X row-major [batch, cols] as
        // column-major [cols, batch].
        let gemm = match self.gemm {
            Some(g) if !self.handle.is_null() => g,
            _ => return false,
        };
        let rc = unsafe {
            gemm(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows as i32,
                batch as i32,
                cols as i32,
                &alpha as *const f32 as *const c_void,
                w_ptr,
                CUDA_R_16F,
                cols as i32,
                dx,
                CUDA_R_16F,
                cols as i32,
                &beta as *const f32 as *const c_void,
                y.ptr(),
                CUDA_R_32F,
                rows as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if ph {
            unsafe { (self.sync)() };
            eprintln!("[gemm] {name} n{batch} {:.2} ms", t_gemm.elapsed().as_secs_f64()*1000.0);
        }
        GEMM_NS.fetch_add(t_gemm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        GEMM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        rc == 0
    }

    /// Return a device weight in the requested representation, replacing a
    /// cached entry of the other kind. Mixing f16 and quantized buffers under
    /// the same tensor name would make a later GEMV read f16 bytes as quants.
        /// Public raw-pointer accessor over the resident quantized-weight cache.
    /// Uploads lazily on first use exactly like weight_ref; the pointer is
    /// stable for the lifetime of the cache entry.
    pub fn weight_ptr_quant(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> Option<*mut c_void> {
        self.weight_ref(name, rows, cols, dtype, bytes, Kind::Quant).map(|w| w.ptr)
    }

fn weight_ref(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        want: Kind,
    ) -> Option<DevTensor> {
        let mut cache = match want {
            Kind::F16 => self.tensors_f16.lock().ok()?,
            Kind::Quant => self.tensors.lock().ok()?,
        };
        if let Some(w) = cache.get(name) {
            if w.kind == want && w.rows == rows && w.cols == cols {
                return Some(*w);
            }
        }
        let (ptr, row_bytes, nblocks) = match want {
            Kind::F16 => {
                let n = rows.checked_mul(cols)?;
                let t0 = std::time::Instant::now();
                let ptr = self.upload_f16(bytes, dtype, n)?;
                CONV_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                CONV_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (ptr, cols * 2, 0)
            }
            Kind::Quant => {
                let rb = bytes.len() / rows.max(1);
                let nb = quant::nbytes(dtype, cols).ok()? / quant::type_size(dtype)?;
                (self.upload_raw(bytes)?, rb, nb)
            }
        };
        if let Some(old) = cache.remove(name) {
            unsafe { (self.free)(old.ptr) };
            // Reclaim the budget reserved for the replaced buffer; otherwise
            // switching a tensor between f16 and quantized leaks VRAM credit.
            let old_bytes = match old.kind {
                Kind::F16 => old.rows * old.cols * 2,
                Kind::Quant => old.row_bytes * old.rows,
            };
            self.used.fetch_sub(old_bytes, Ordering::Relaxed);
        }
        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[gpu-upload] {name} rows={rows} cols={cols}");
        }
        let w = DevTensor { ptr, rows, cols, kind: want, row_bytes, nblocks };
        cache.insert(name.to_string(), w);
        self.weight_gen.fetch_add(1, Ordering::Relaxed);
        Some(w)
    }

    /// Startup warmup: upload a quantized weight into the device cache ahead
    /// of first use. Measured motivation: the lazy path pays a synchronous
    /// pageable cuMemcpy inside the first prefill's attention segment (~1.2 s
    /// of host time across the 56 layers at width 9, independent of batch
    /// width — a pure fixed warmup cost). Preloading in parallel threads at
    /// startup overlaps the disk-bound expert-tier fill, when PCIe would
    /// otherwise sit idle. Returns true when the cache holds the tensor on
    /// return (either pre-existing or freshly uploaded).
    /// Device pointer of a resident quant weight, uploading on first use.
    /// The chain launchers need raw pointers; the cache key is the tensor name.
    pub fn quant_weight_ptr(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> Option<*mut c_void> {
        if !self.preload_quant_weight(name, rows, cols, dtype, bytes) {
            return None;
        }
        let cache = self.tensors.lock().ok()?;
        let w = cache.get(name)?;
        if w.rows == rows && w.cols == cols && w.kind == Kind::Quant {
            Some(w.ptr)
        } else {
            None
        }
    }

    pub fn preload_quant_weight(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> bool {
        self.preload_quant_weight_impl(None, name, rows, cols, dtype, bytes)
    }

    /// preload_quant_weight through the pinned staging pipeline.
    pub fn preload_quant_weight_staged(
        &self,
        st: &StagedUpload,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> bool {
        self.preload_quant_weight_impl(Some(st), name, rows, cols, dtype, bytes)
    }

    fn preload_quant_weight_impl(
        &self,
        st: Option<&StagedUpload>,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
    ) -> bool {
        {
            let cache = match self.tensors.lock() {
                Ok(c) => c,
                Err(_) => return false,
            };
            if let Some(w) = cache.get(name) {
                if w.rows == rows && w.cols == cols && w.kind == Kind::Quant {
                    return true;
                }
            }
        }
        // Upload outside the cache lock: the memcpy dominates and other
        // preload threads must not serialize behind it. A racing first-use
        // upload wastes one copy at worst; the replace path frees it.
        let rb = bytes.len() / rows.max(1);
        let nb = match (quant::nbytes(dtype, cols), quant::type_size(dtype)) {
            (Ok(n), Some(ts)) if ts > 0 => n / ts,
            _ => return false,
        };
        let ptr = match st {
            Some(st) => self.upload_raw_staged(st, bytes),
            None => self.upload_raw(bytes),
        };
        let ptr = match ptr {
            Some(p) => p,
            None => return false,
        };
        let mut cache = match self.tensors.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        if let Some(w) = cache.get(name) {
            if w.rows == rows && w.cols == cols && w.kind == Kind::Quant {
                // Lost the race: drop the duplicate allocation.
                unsafe { (self.free)(ptr) };
                self.used.fetch_sub(bytes.len(), Ordering::Relaxed);
                return true;
            }
        }
        cache.insert(
            name.to_string(),
            DevTensor { ptr, rows, cols, kind: Kind::Quant, row_bytes: rb, nblocks: nb },
        );
        self.weight_gen.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Raw-pointer Q4_K MMQ gemm: weights already device-resident (no cache
    /// lookup), activations quantized into the shared mmq scratch. Output
    /// token-major: token c occupies dst[c*rows..(c+1)*rows).
    pub fn mmq_gemv_q4k_ptr(
        &self,
        w: *mut c_void,
        x: *mut c_void,
        dst: *mut c_void,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> bool {
        if batch == 0 || rows % 128 != 0 || cols % 256 != 0 || !self.mmq4_available() {
            return false;
        }
        let cols_padded = (cols + 511) & !511;
        let width_padded = batch + 32;
        let need = (cols_padded / 128) * width_padded * 144;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if s.cap_mmq_yq < need {
            self.cached_free(s.mmq_yq, s.cap_mmq_yq);
            s.mmq_yq = std::ptr::null_mut();
            s.cap_mmq_yq = 0;
            match self.cached_alloc(need) {
                Some(p) => {
                    s.mmq_yq = p;
                    s.cap_mmq_yq = need;
                }
                None => return false,
            }
        }
        let yq = s.mmq_yq;
        drop(s);
        if !self.mmq_quantize_ds4(x, std::ptr::null_mut(), yq, cols, batch, cols) {
            return false;
        }
        self.mmq_q4k(w, yq, dst, rows, cols, batch)
    }

    /// Y[batch, rows] = X[batch, cols] * W^T for a quantized weight matrix.
    /// The row's weights are loaded into shared memory once, then reused by
    /// every token in the batch (the same weight-reuse trick as ggml's mmq).
    /// True when the q8_0 MMQ kernels (dense attn_k/attn_v) are loaded.
    pub fn mmq8_available(&self) -> bool {
        !self.mmq8_j8.is_null() && !self.mmq8_j16.is_null() && !self.mmq8_j32.is_null() && !self.mmq_quant_d4.is_null()
    }

    /// Dense tensor-core GEMM through the vendored MMQ path: quantize the
    /// batch activations once into the matching q8_1_mmq layout, then run the
    /// tiled int8-mma kernel. q2_K/q4_K/q5_K/q8_0 only; the caller keeps its
    /// dp4a fallbacks for everything else. Writes token-major output rows exactly
    /// like gemv_dev_batch (token c occupies dst[c*rows..(c+1)*rows)).
    pub fn gemv_mmq_batch(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
        batch: usize,
    ) -> bool {
        if batch < 8 || rows % 128 != 0 || cols % 256 != 0 {
            return false;
        }
        let use2 = dtype == quant::GGML_TYPE_Q2_K && self.mmq_available();
        let use4 = dtype == quant::GGML_TYPE_Q4_K && self.mmq4_available();
        let use5 = dtype == quant::GGML_TYPE_Q5_K && self.mmq5_available();
        let use8 = dtype == quant::GGML_TYPE_Q8_0 && self.mmq8_available();
        if !use2 && !use4 && !use5 && !use8 {
            return false;
        }
        let w = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::Quant) {
            Some(w) => w,
            None => return false,
        };
        // grow-to-fit activation scratch
        let cols_padded = (cols + 511) & !511;
        let width_padded = batch + 32;
        let need = (cols_padded / 128) * width_padded * 144;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if s.cap_mmq_yq < need {
            self.cached_free(s.mmq_yq, s.cap_mmq_yq);
            s.mmq_yq = std::ptr::null_mut();
            s.cap_mmq_yq = 0;
            match self.cached_alloc(need) {
                Some(p) => {
                    s.mmq_yq = p;
                    s.cap_mmq_yq = need;
                }
                None => return false,
            }
        }
        let yq = s.mmq_yq;
        drop(s);
        let okq = if use2 {
            self.mmq_quantize_d2s6(x.ptr(), std::ptr::null_mut(), yq, cols, batch, cols)
        } else if use4 || use5 {
            self.mmq_quantize_ds4(x.ptr(), std::ptr::null_mut(), yq, cols, batch, cols)
        } else {
            self.mmq_quantize_d4(x.ptr(), std::ptr::null_mut(), yq, cols, batch, cols)
        };
        if !okq {
            return false;
        }
        let ok = if use2 {
            self.mmq_q2k(w.ptr, yq, y.ptr(), rows, cols, batch)
        } else if use4 {
            self.mmq_q4k(w.ptr, yq, y.ptr(), rows, cols, batch)
        } else if use5 {
            self.mmq_q5k(w.ptr, yq, y.ptr(), rows, cols, batch)
        } else {
            self.mmq_q8a(w.ptr, yq, y.ptr(), rows, cols, batch)
        };
        if crate::cuda::debug_enabled() {
            eprintln!("[mmq-dense] {name} q2={use2} q4={use4} q5={use5} q8={use8} b{batch} ok={ok}");
        }
        ok
    }

    /// Returns false for dtypes without a batch kernel; the caller falls back
    /// to per-token GEMV in that case.
    pub fn gemv_dev_batch(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
        batch: usize,
    ) -> bool {
        if batch == 0 || batch > 4096 {
            return false;
        }
        let (kname, block_bytes) = match kernel_name_batch(dtype) {
            Some(v) => v,
            None => {
                // No fused batch kernel for this dtype (e.g. Q2_K attention
                // weights): the weight bytes still sit in VRAM, so issuing
                // the single-token GEMV once per batch row costs only GPU
                // time — at decode-sized batches a handful of launches, and
                // even prefill-sized sweeps stay cheap next to the host-side
                // expert traffic this enables batching for.
                if batch > 1024 {
                    return false;
                }
                let mut all = true;
                for t in 0..batch {
                    let xv = DevBuf::view(
                        (x.ptr() as usize + t * cols * 4) as *mut std::ffi::c_void,
                        cols * 4,
                    );
                    let yv = DevBuf::view(
                        (y.ptr() as usize + t * rows * 4) as *mut std::ffi::c_void,
                        rows * 4,
                    );
                    // dp4a first: the legacy float kernel is 7-14x slower on
                    // the dtypes that lack a fused batch kernel (q2k/q5k
                    // attention projections), and prefill loops this per row.
                    let ok = self.gemv_dev_dp4a(name, rows, cols, dtype, bytes, &xv, &yv)
                        || self.gemv_dev(name, rows, cols, dtype, bytes, &xv, &yv);
                    if !ok {
                        all = false;
                        break;
                    }
                }
                return all;
            }
        };
        // The v2 batch kernels are bit-identical to the v2 single-token GEMV
        // (same lane map, same fp32 accumulation order) and stage each row in
        // shared memory with vectorized copies. Fall back to the split-k
        // kernels when the shape does not qualify or the kernel is missing.
        let v2name = match dtype {
            // batchv3 is bitwise identical to the single-token kernel (same
            // per-token fp32 order) but decodes each compressed weight once
            // per row instead of once per token.
            t if t == quant::GGML_TYPE_Q4_K && cols % 256 == 0 => Some("gemv_q4_k_batchv3"),
            t if t == quant::GGML_TYPE_Q6_K && cols % 256 == 0 => Some("gemv_q6_k_batchv3"),
            t if t == quant::GGML_TYPE_Q2_K && cols % 256 == 0 => Some("gemv_q2_k_batchv3"),
            t if t == quant::GGML_TYPE_Q3_K && cols % 256 == 0 => Some("gemv_q3_k_batchv3"),
            t if t == quant::GGML_TYPE_Q5_K && cols % 256 == 0 => Some("gemv_q5_k_batchv3"),
            _ => None,
        };
        let fallback = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let func = if std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() {
            v2name.and_then(|n| self.kernels.get(n)).copied().unwrap_or(fallback)
        } else {
            fallback
        };
        let q23 = v2name == Some("gemv_q2_k_batchv3") || v2name == Some("gemv_q3_k_batchv3");
        let v3n = q23 || v2name == Some("gemv_q4_k_batchv3") || v2name == Some("gemv_q6_k_batchv3")
            || v2name == Some("gemv_q5_k_batchv3");
        // For q4k/q6k the fallback kernel differs from the v3 one, so the v3
        // grid shape applies only when the v3 kernel was actually selected;
        // for q2k/q3k the v3 kernel is the only batch kernel in existence.
        let q235 = q23 || v2name == Some("gemv_q5_k_batchv3");
        let v3 = v3n && std::env::var("TENSORHIVE_NO_GEMV_V2").is_err() && (func != fallback || q235);
        let qf = match self.kernels.get("quantize_q8_batch") {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let nblocks = match quant::nbytes(dtype, cols) {
            Ok(n) => n / block_bytes,
            Err(_) => return false,
        };
        let nb32 = cols / 32;
        let mut s = match self.scratch.lock() {
            Ok(s) => s,
            Err(_) => return false,
        };
        if !self.ensure_batch_scratch(&mut s, batch * cols, batch * nb32) {
            return false;
        }
        // 1. quantize all batch activations in one launch
        let mut a_x = x.ptr();
        let mut a_q = s.bq8;
        let mut a_d = s.bq8d;
        let mut a_n = cols as i32;
        let mut a_nv = batch as i32;
        let mut qargs = [
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_q),
            Self::arg_ptr(&mut a_d),
            Self::arg_i32(&mut a_n),
            Self::arg_i32(&mut a_nv),
        ];
        let qblocks = (batch * nb32) as u32;
        let qgrid = ((qblocks + 3) / 4).max(1);
        unsafe {
            if cu_launch(
                qf, qgrid, 1, 1, 128, 1, 1, 0,
                self.stream, qargs.as_mut_ptr(), std::ptr::null_mut(),
            ) != 0 {
                return false;
            }
        }
        // 2. weight cache (same key as the single-token path)
        let mut cache = match self.tensors.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        if !cache.contains_key(name) {
            let ptr = match self.upload_raw(bytes) {
                Some(p) => p,
                None => {
                    if crate::cuda::debug_enabled() {
                        eprintln!("[gemvbatch] {name} upload_raw failed");
                    }
                    return false;
                }
            };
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
        let w = match cache.get(name) {
            Some(w) if w.rows == rows && w.cols == cols => w,
            _ => return false,
        };
        // Dynamic shared memory: row bytes (aligned) + one float per warp.
        let shared = ((w.row_bytes + 3) & !3) + 4 * 4;
        let mut a_w = w.ptr;
        let mut a_q8 = s.bq8;
        let mut a_q8d = s.bq8d;
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_batch = batch as i32;
        let mut a_rb = w.row_bytes as i32;
        let mut a_nb = w.nblocks as i32;
        // The q2k/q3k batchv3 kernels take a tenth token-index argument (null
        // here — identity mapping); extra entries are never read by the
        // 9-argument kernels, so passing it unconditionally is safe.
        let mut a_tidx: *mut c_void = std::ptr::null_mut();
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_q8),
            Self::arg_ptr(&mut a_q8d),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_batch),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
            Self::arg_ptr(&mut a_tidx),
        ];
        // batchv3 is warp-per-row (4 rows per 128-thread block) and needs no
        // shared staging; the shared-memory kernels use one block per row.
        let (grid, shm) = if v3 {
            ((rows as u32 + 3) / 4, 0u32)
        } else {
            (rows.max(1) as u32, shared as u32)
        };
        let rc = unsafe {
            cu_launch(
                func, grid, 1, 1, 128, 1, 1, shm,
                self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        if rc != 0 && crate::cuda::debug_enabled() {
            eprintln!("[gemvbatch] {name} dtype{dtype} rows{rows} cols{cols} b{batch} launch rc={rc} grid{grid} shm{shm}");
        }
        rc == 0
    }

    /// y = W x with both activation buffers on the device (no host round trip).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dev(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: u32,
        bytes: &[u8],
        x: &DevBuf,
        y: &DevBuf,
    ) -> bool {
        let (mut kname, block_bytes) = match kernel_name(dtype) {
            Some(v) => v,
            None => return false,
        };
        let mut rb2 = false;
        if self.q8v2_eligible(dtype, rows, cols) {
            if rows % 2 == 0 && std::env::var_os("TENSORHIVE_Q4_NORB2").is_none() {
                kname = "gemv_q8_0_v2_rb2";
                rb2 = true;
            } else {
                kname = "gemv_q8_0_v2";
            }
        }
        let func = match self.kernels.get(kname) {
            Some(f) => *f,
            None => return false,
        };
        let cu_launch = match self.cu_launch {
            Some(f) => f,
            None => return false,
        };
        let _nblocks = match quant::nbytes(dtype, cols) {
            Ok(n) => n / block_bytes,
            Err(_) => return false,
        };
        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[gpu-gemv] {name} begin");
        }
                let w = match self.weight_ref(name, rows, cols, dtype, bytes, Kind::Quant) {
            Some(w) => w,
            None => return false,
        };

        let warps: u32 = std::env::var("TENSORHIVE_GEMV_WARPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16);
        let tq_rb2 = kname == "gemv_tq1_0_splitk_rb2";
        let grid = if tq_rb2 {
            ((rows as u32) + 1) / 2
        } else if is_splitk(kname) {
            rows as u32
        } else if rb2 {
            (((rows / 2) as u32) + warps - 1) / warps
        } else {
            ((rows as u32) + warps - 1) / warps
        };
        let mut a_w = w.ptr;
        let mut a_x = x.ptr();
        let mut a_y = y.ptr();
        let mut a_rows = rows as i32;
        let mut a_cols = cols as i32;
        let mut a_rb = w.row_bytes as i32;
        let mut a_nb = w.nblocks as i32;
        let mut args = [
            Self::arg_ptr(&mut a_w),
            Self::arg_ptr(&mut a_x),
            Self::arg_ptr(&mut a_y),
            Self::arg_i32(&mut a_rows),
            Self::arg_i32(&mut a_cols),
            Self::arg_i32(&mut a_rb),
            Self::arg_i32(&mut a_nb),
        ];
        if dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[gpu-gemv] {name} {rows}x{cols}");
        }
        let rc = unsafe {
            cu_launch(
                func,
                grid,
                1,
                1,
                if rb2 || tq_rb2 { 256 } else { warps * 32 },
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 && dbg_flag("TENSORHIVE_GPU_DEBUG") {
            eprintln!("[gpu-gemv] {name} LAUNCH FAILED rc={rc} kname={kname} grid={grid} warps={warps} xptr={:?} yptr={:?}", x.ptr(), y.ptr());
        }
        rc == 0
    }
}

/// A device allocation that frees itself. Keeps a copy of `cudaFree` so it
/// does not borrow the `Cuda` that created it.
pub struct DevBuf {
    ptr: *mut c_void,
    bytes: usize,
    free: CudaFree,
    used: std::sync::Arc<AtomicUsize>,
}

impl DevBuf {
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Non-owning view into a slice of another device buffer. Lets the
    /// prefill path reuse every single-token kernel at a token offset without
    /// duplicating their launch glue.
    pub fn view(ptr: *mut c_void, bytes: usize) -> Self {
        Self {
            ptr,
            bytes,
            free: noop_free,
            used: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

unsafe extern "C" fn noop_free(_: *mut c_void) -> i32 {
    0
}

pub static DEVBUF_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DEVBUF_DROP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            DEVBUF_DROPS.fetch_add(1, Ordering::Relaxed);
            DEVBUF_DROP_BYTES.fetch_add(self.bytes as u64, Ordering::Relaxed);
            unsafe { (self.free)(self.ptr) };
            self.ptr = std::ptr::null_mut();
            self.used.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl Drop for Cuda {
    fn drop(&mut self) {
        if let (Ok(mut g), Some(destroy)) = (self.graph_execs.lock(), self.graph_exec_destroy) {
            for e in g.drain(..) {
                unsafe { destroy(e) };
            }
        }
        if let Ok(mut cache) = self.tensors.lock() {
            for (_, t) in cache.drain() {
                unsafe { (self.free)(t.ptr) };
            }
        }
        if let Ok(mut cache) = self.tensors_f16.lock() {
            for (_, t) in cache.drain() {
                unsafe { (self.free)(t.ptr) };
            }
        }
        if let Ok(mut cache) = self.tensors_q8.lock() {
            for (_, t) in cache.drain() {
                unsafe { (self.free)(t.w) };
                unsafe { (self.free)(t.s) };
            }
        }
        if let Ok(s) = self.scratch.lock() {
            for p in [s.x, s.y, s.x16, s.q8, s.q8d, s.q8s, s.bq8, s.bq8d, s.bf16, s.aq16, s.ak16, s.av16] {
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

    /// Device-side position buffer for the kernels that read it.
    fn pos_buf(cu: &Cuda, pos: usize) -> DevBuf {
        let b = cu.alloc_buf(4).unwrap();
        assert!(cu.upload_bytes(&b, &(pos as i32).to_le_bytes()));
        b
    }

    #[test]
    fn constants_match_cuda_abi() {
        // Guard against accidental edits of the ABI enums.
        assert_eq!(super::CUDA_MEMCPY_HOST_TO_DEVICE, 1);
        assert_eq!(super::CUBLAS_OP_T, 1);
        assert_eq!(super::CUDA_R_16F, 2);
        assert_eq!(super::CUBLAS_COMPUTE_32F, 68);
    }

    /// Device primitives must match the CPU reference one by one.
    #[test]
    fn device_primitives_match_cpu() {
        let Some(cu) = Cuda::load() else {
            return;
        };
        if !cu.device_ready() {
            return;
        }
        let n = 896;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + i as f32 * 0.01).collect();
        let dev_x = cu.alloc_buf(n * 4).unwrap();
        let dev_w = cu.alloc_buf(n * 4).unwrap();
        let dev_o = cu.alloc_buf(n * 4).unwrap();
        assert!(cu.upload(&dev_x, &x));
        assert!(cu.upload(&dev_w, &w));
        assert!(cu.rmsnorm_dev(&dev_x, &dev_w, &dev_o, n, 1e-5));
        assert!(cu.sync_dev());
        let mut got = vec![0f32; n];
        assert!(cu.download(&dev_o, &mut got));
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / n as f32 + 1e-5).sqrt();
        for i in 0..n {
            let want = x[i] / rms * w[i];
            assert!((got[i] - want).abs() < 1e-4, "rmsnorm at {i}: {} vs {want}", got[i]);
        }

        // rope: compare against the CPU implementation for one head.
        let hd = 8;
        let q = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let dev_q = cu.alloc_buf(q.len() * 4).unwrap();
        let dev_k = cu.alloc_buf(q.len() * 4).unwrap();
        assert!(cu.upload(&dev_q, &q));
        assert!(cu.upload(&dev_k, &q));
        assert!(cu.rope_dev(&dev_q, &dev_k, &pos_buf(&cu, 3), 1, 1, hd, 10000.0, false, (0, 1.0, 1.0, 4.0, 8192.0)));
        assert!(cu.sync_dev());
        let mut got_q = vec![0f32; hd];
        assert!(cu.download(&dev_q, &mut got_q));
        let mut want_q = q.clone();
        crate::engine::rope_for_test(&mut want_q, 1, hd, 3, 10000.0);
        for i in 0..hd {
            assert!((got_q[i] - want_q[i]).abs() < 1e-5, "rope at {i}");
        }

        // kv_store + attention against a CPU reference.
        let (nh, nkv, hd, ctx, pos) = (2usize, 1usize, 8usize, 16usize, 3usize);
        let kc_host: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.03).cos()).collect();
        let vc_host: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.05).sin()).collect();
        let q_host: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.07).sin()).collect();
        let k_new: Vec<f32> = (0..nkv * hd).map(|i| (i as f32 * 0.11).cos()).collect();
        let v_new: Vec<f32> = (0..nkv * hd).map(|i| (i as f32 * 0.13).sin()).collect();
        let d_kc = cu.alloc_buf(kc_host.len() * 4).unwrap();
        let d_vc = cu.alloc_buf(vc_host.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q_host.len() * 4).unwrap();
        let d_kn = cu.alloc_buf(k_new.len() * 4).unwrap();
        let d_vn = cu.alloc_buf(v_new.len() * 4).unwrap();
        let d_out = cu.alloc_buf(nh * hd * 4).unwrap();
        let d_scores = cu.alloc_buf(nh * ctx * 4).unwrap();
        assert!(cu.upload(&d_kc, &kc_host));
        assert!(cu.upload(&d_vc, &vc_host));
        assert!(cu.upload(&d_q, &q_host));
        assert!(cu.upload(&d_kn, &k_new));
        assert!(cu.upload(&d_vn, &v_new));
        assert!(cu.kv_store_dev(&d_kn, &d_vn, &d_kc, &d_vc, &pos_buf(&cu, pos), nkv, hd));
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(cu.attn_dev(&d_q, &d_kc, &d_vc, &d_out, &d_scores, &pos_buf(&cu, pos), nh, nkv, hd, scale, ctx));
        assert!(cu.sync_dev());
        let mut out = vec![0f32; nh * hd];
        assert!(cu.download(&d_out, &mut out));
        for h in 0..nh {
            let mut scores = vec![0f32; pos + 1];
            for p in 0..=pos {
                for i in 0..hd {
                    let kv = if p == pos { k_new[i] } else { kc_host[p * nkv * hd + i] };
                    scores[p] += q_host[h * hd + i] * kv;
                }
                scores[p] *= scale;
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
            for p in 0..=pos {
                let wgt = (scores[p] - mx).exp() / sum;
                for i in 0..hd {
                    let vv = if p == pos { v_new[i] } else { vc_host[p * nkv * hd + i] };
                    let want = wgt * vv;
                    let _ = want;
                }
            }
            for i in 0..hd {
                let mut want = 0f32;
                for p in 0..=pos {
                    let wgt = (scores[p] - mx).exp() / sum;
                    let vv = if p == pos { v_new[i] } else { vc_host[p * nkv * hd + i] };
                    want += wgt * vv;
                }
                assert!((out[h * hd + i] - want).abs() < 1e-4, "attn h{h} d{i}");
            }
        }

        // gemv_dev: same result as the host-copy matvec path.
        let dtype = crate::quant::GGML_TYPE_Q4_K;
        let (rows, cols) = (2048usize, 512usize);
        let ts = crate::quant::type_size(dtype).unwrap();
        let per_row = crate::quant::nbytes(dtype, cols).unwrap();
        let mut data = vec![0u8; per_row * rows];
        let mut seed = 7u32;
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        // keep the f16 scales finite
        let one = half::f16::from_f32(0.05).to_le_bytes();
        for blk in data.chunks_mut(ts) {
            blk[..2].copy_from_slice(&one);
            blk[2..4].copy_from_slice(&one);
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.02).sin()).collect();
        let d_x = cu.alloc_buf(cols * 4).unwrap();
        let d_y = cu.alloc_buf(rows * 4).unwrap();
        assert!(cu.upload(&d_x, &x));
        assert!(cu.gemv_dev("test.gemv_dev", rows, cols, dtype, &data, &d_x, &d_y));
        assert!(cu.sync_dev());
        let mut got = vec![0f32; rows];
        assert!(cu.download(&d_y, &mut got));
        for r in 0..4 {
            let mut w = vec![0f32; cols];
            crate::quant::dequant(dtype, &data[r * per_row..(r + 1) * per_row], &mut w).unwrap();
            let want = crate::simd::dot(&w, &x);
            assert!((got[r] - want).abs() < want.abs().max(1.0) * 5e-3, "gemv row {r}");
        }

        // int8 KV store + attention against a reference with the same rounding.
        let (nh, nkv, hd, ctx, pos) = (2usize, 1usize, 8usize, 16usize, 3usize);
        let k_new: Vec<f32> = (0..nkv * hd).map(|i| (i as f32 * 0.21).sin() * 3.0).collect();
        let v_new: Vec<f32> = (0..nkv * hd).map(|i| (i as f32 * 0.17).cos() * 2.0).collect();
        let q_host: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.07).sin()).collect();
        let d_k8 = cu.alloc_buf(ctx * nkv * hd).unwrap();
        let d_v8 = cu.alloc_buf(ctx * nkv * hd).unwrap();
        let d_ks = cu.alloc_buf(ctx * nkv * 4).unwrap();
        let d_vs = cu.alloc_buf(ctx * nkv * 4).unwrap();
        let d_kn = cu.alloc_buf(k_new.len() * 4).unwrap();
        let d_vn = cu.alloc_buf(v_new.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q_host.len() * 4).unwrap();
        let d_out = cu.alloc_buf(nh * hd * 4).unwrap();
        let d_scores = cu.alloc_buf(nh * ctx * 4).unwrap();
        assert!(cu.upload(&d_kn, &k_new));
        assert!(cu.upload(&d_vn, &v_new));
        assert!(cu.upload(&d_q, &q_host));
        // The cache starts zeroed; earlier positions are 0 in the reference.
        assert!(cu.upload_bytes(&d_k8, &vec![0u8; ctx * nkv * hd]));
        assert!(cu.upload_bytes(&d_v8, &vec![0u8; ctx * nkv * hd]));
        assert!(cu.upload(&d_ks, &vec![0f32; ctx * nkv]));
        assert!(cu.upload(&d_vs, &vec![0f32; ctx * nkv]));
        assert!(cu.kv_store_int8_dev(
            &d_kn, &d_vn, &d_k8, &d_v8, &d_ks, &d_vs, &pos_buf(&cu, pos), nkv, hd
        ));
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(cu.attn_int8_dev(
            &d_q, &d_k8, &d_v8, &d_ks, &d_vs, &d_out, &d_scores, &pos_buf(&cu, pos), nh, nkv, hd, scale, ctx
        ));
        assert!(cu.sync_dev());
        let mut out = vec![0f32; nh * hd];
        assert!(cu.download(&d_out, &mut out));
        // Reference: same per-head symmetric quantization (round half to even,
        // matching __float2int_rn), zero-filled history.
        let quant = |src: &[f32]| -> (Vec<i8>, f32) {
            let mx = src.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            (
                src.iter()
                    .map(|v| (v / s).clamp(-127.0, 127.0).round_ties_even() as i8)
                    .collect(),
                s,
            )
        };
        let (kq, ks) = quant(&k_new);
        let (vq, vs) = quant(&v_new);
        for h in 0..nh {
            let mut scores = vec![0f32; pos + 1];
            for i in 0..hd {
                scores[pos] += q_host[h * hd + i] * kq[i] as f32;
            }
            scores[pos] *= ks * scale;
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|s| (s - mx).exp()).sum();
            let wgt = (scores[pos] - mx).exp() / sum;
            for i in 0..hd {
                let want = wgt * vs * vq[i] as f32;
                assert!((out[h * hd + i] - want).abs() < 2e-3, "attn_int8 h{h} d{i}: got {} want {want}", out[h * hd + i]);
            }
        }
    }

    /// dp4a GEMV must match a hand-computed integer reference.
    #[test]
    fn dp4a_gemv_matches_cpu() {
        let Some(cu) = Cuda::load() else {
            return;
        };
        if !cu.device_ready() {
            return;
        }
        let cols = 512usize;
        let rows = 2048usize;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.03).sin()).collect();
        let mut seed = 4242u32;
        let dtype = quant::GGML_TYPE_Q8_0;
        let per_row = quant::nbytes(dtype, cols).unwrap();
        let mut data = vec![0u8; per_row * rows];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(34) {
            blk[..2].copy_from_slice(&one);
        }
        let d_x = cu.alloc_buf(cols * 4).unwrap();
        let d_y = cu.alloc_buf(rows * 4).unwrap();
        assert!(cu.upload(&d_x, &x));
        assert!(cu.gemv_dev_dp4a("dp4a.q8_0", rows, cols, dtype, &data, &d_x, &d_y));
        assert!(cu.sync_dev());
        let mut got = vec![0f32; rows];
        assert!(cu.download(&d_y, &mut got));
        let act = quant::quantize_act(&x);
        {
            // Check the on-device Q8 activation against the CPU one.
            let s = cu.scratch.lock().unwrap();
            let mut q8 = vec![0u8; cols];
            assert!(cu.download_ptr(s.q8, &mut q8));
            let mut d = vec![0f32; cols / 32 + 1];
            let mut db = vec![0u8; d.len() * 4];
            assert!(cu.download_ptr(s.q8d, &mut db));
            for (i, v) in db.chunks_exact(4).enumerate() {
                d[i] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            }
            let cpu_q: Vec<i8> = act.qs.clone();
            let same_q = q8.iter().enumerate().all(|(i, b)| *b as i8 == cpu_q[i]);
            let max_dd = d
                .iter()
                .zip(act.d.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("DBG q8 equal={same_q} max scale diff={max_dd}");
        }
        for r in 0..4 {
            // Hand-computed reference straight from the block layout.
            let mut want = 0f64;
            for b in 0..(cols / 32) {
                let blk = &data[r * per_row + b * 34..r * per_row + (b + 1) * 34];
                let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                let mut ip = 0i64;
                for i in 0..32 {
                    ip += (blk[2 + i] as i8 as i64) * (act.qs[b * 32 + i] as i64);
                }
                want += d as f64 * act.d[b] as f64 * ip as f64;
            }
            let rel = (got[r] as f64 - want).abs() / want.abs().max(1.0);
            eprintln!("DBG row {r}: gpu={} manual={want} rel={rel}", got[r]);
            assert!(rel < 1e-3, "row {r} differs from the manual reference");
        }

        // Q4_K: same activation, compared against the CPU integer path (which
        // the float-parity test already validates).
        for dtype in [quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K] {
            let per_row = quant::nbytes(dtype, cols).unwrap();
            let ts = quant::type_size(dtype).unwrap();
            let mut data = vec![0u8; per_row * rows];
            for b in data.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = seed as u8;
            }
            for blk in data.chunks_mut(ts) {
                if dtype == quant::GGML_TYPE_Q6_K {
                    blk[208..210].copy_from_slice(&one);
                } else {
                    blk[..2].copy_from_slice(&one);
                    blk[2..4].copy_from_slice(&one);
                }
            }
            let d_y2 = cu.alloc_buf(rows * 4).unwrap();
            let name = format!("dp4a.{}", quant::type_name(dtype));
            assert!(cu.gemv_dev_dp4a(&name, rows, cols, dtype, &data, &d_x, &d_y2));
            assert!(cu.sync_dev());
            let mut got = vec![0f32; rows];
            assert!(cu.download(&d_y2, &mut got));
            for r in 0..4 {
                let want =
                    quant::dot_q8(dtype, &data[r * per_row..(r + 1) * per_row], &act).unwrap();
                let rel = (got[r] - want).abs() / want.abs().max(1.0);
                eprintln!(
                    "DBG {} row {r}: gpu={} cpu_int={want} rel={rel}",
                    quant::type_name(dtype),
                    got[r]
                );
                assert!(
                    rel < 1e-3,
                    "{} row {r} differs from the CPU int path",
                    quant::type_name(dtype)
                );
            }
        }
    }

    /// Batched GEMV must reproduce the per-token integer path for every
    /// token in the batch - this is the correctness gate for prefill reuse.
    #[test]
    fn dp4a_batch_matches_sequential() {
        let Some(cu) = Cuda::load() else {
            return;
        };
        if !cu.device_ready() {
            return;
        }
        let cols = 512usize;
        let rows = 2048usize;
        let batch = 4usize;
        let mut seed = 991u32;
        let dtype = quant::GGML_TYPE_Q4_K;
        let per_row = quant::nbytes(dtype, cols).unwrap();
        let mut data = vec![0u8; per_row * rows];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(144) {
            blk[..2].copy_from_slice(&one);
            blk[2..4].copy_from_slice(&one);
        }
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let d_x = cu.alloc_buf(batch * cols * 4).unwrap();
        let d_y = cu.alloc_buf(batch * rows * 4).unwrap();
        assert!(cu.upload(&d_x, &x));
        assert!(cu.gemv_dev_batch("batch.q4_k", rows, cols, dtype, &data, &d_x, &d_y, batch));
        assert!(cu.sync_dev());
        let mut got = vec![0f32; batch * rows];
        assert!(cu.download(&d_y, &mut got));
        for t in 0..batch {
            let act = quant::quantize_act(&x[t * cols..(t + 1) * cols]);
            for r in 0..4 {
                let want = quant::dot_q8(dtype, &data[r * per_row..(r + 1) * per_row], &act)
                    .unwrap();
                let v = got[t * rows + r];
                let rel = (v - want).abs() / want.abs().max(1.0);
                eprintln!("DBG batch t{t} r{r}: gpu={v} cpu_int={want} rel={rel}");
                assert!(rel < 1e-3, "batch token {t} row {r} mismatch");
            }
        }
    }

    /// The on-device f16 dequant must match the CPU dequant bit for bit.
    #[test]
    fn gpu_f16_dequant_matches_cpu() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        for dtype in [quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q8_0] {
            let n = 2048usize;
            let ts = quant::type_size(dtype).unwrap();
            let bs = quant::block_size(dtype).unwrap();
            let mut data = vec![0u8; n / bs * ts];
            let mut seed = 31u32;
            for b in data.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = seed as u8;
            }
            let one = half::f16::from_f32(0.02).to_le_bytes();
            for blk in data.chunks_mut(ts) {
                match dtype {
                    quant::GGML_TYPE_Q6_K => blk[208..210].copy_from_slice(&one),
                    quant::GGML_TYPE_Q8_0 => blk[..2].copy_from_slice(&one),
                    _ => {
                        blk[..2].copy_from_slice(&one);
                        blk[2..4].copy_from_slice(&one);
                    }
                }
            }
            let mut want = vec![half::f16::ZERO; n];
            quant::dequant_to_f16_par(dtype, &data, &mut want).unwrap();
            let ptr = match cu.upload_f16_gpu(&data, dtype, n) {
                Some(p) => p,
                None => panic!("no GPU dequant kernel for {}", quant::type_name(dtype)),
            };
            let mut got = vec![0u8; n * 2];
            assert!(cu.download_ptr(ptr, &mut got));
            let mut worst = 0u16;
            for i in 0..n {
                let g = u16::from_le_bytes([got[2 * i], got[2 * i + 1]]);
                let w = want[i].to_bits();
                if g != w {
                    let d = (half::f16::from_bits(g).to_f32() - half::f16::from_bits(w).to_f32()).abs();
                    if d > half::f16::from_bits(worst).to_f32() { worst = g; }
                }
            }
            let mut ndiff = 0;
            for i in 0..n {
                let g = u16::from_le_bytes([got[2 * i], got[2 * i + 1]]);
                if g != want[i].to_bits() { ndiff += 1; }
            }
            eprintln!("DBG gpu-dequant {} ndiff={ndiff}/{n}", quant::type_name(dtype));
            assert_eq!(ndiff, 0, "{} GPU dequant differs from CPU", quant::type_name(dtype));
        }
    }

    /// Microbench: q2k/q5k/q6k v2 gemv bandwidth calibration.
    #[test]
    #[ignore = "calibration bench: run explicitly with --ignored"]
    fn gemv_v2_bench() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        for &(dtype, rbs, tag) in &[
            (quant::GGML_TYPE_Q2_K, 84usize, "q2k"),
            (quant::GGML_TYPE_Q5_K, 176, "q5k"),
            (quant::GGML_TYPE_Q6_K, 210, "q6k"),
        ] {
            let (rows, cols) = (19968usize, 6656usize);
            let nblk = cols / 256;
            let row_bytes = nblk * rbs;
            let total = rows * row_bytes;
            let w = vec![0u8; total];
            let x = vec![1.0f32; cols];
            let d_w = cu.alloc_buf(total).unwrap();
            let d_x = cu.alloc_buf(cols * 4).unwrap();
            let d_y = cu.alloc_buf(rows * 4).unwrap();
            assert!(cu.upload_bytes_raw(d_w.ptr(), &w));
            assert!(cu.upload(&d_x, &x));
            let reps = 30;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                assert!(cu.gemv_dev_dp4a(match dtype { quant::GGML_TYPE_Q2_K => "benchv2", quant::GGML_TYPE_Q5_K => "benchv5", _ => "benchv6" }, rows, cols, dtype, &w, &d_x, &d_y));
            }
            assert!(cu.sync_dev());
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            eprintln!("DBG gemv {tag} rows{rows} cols{cols}: {ms:.3}ms {:.0}GB/s", total as f64 / (ms * 1e6));
        }
    }

    /// Microbench: q8_0 gemv bandwidth calibration vs q4k.
    #[test]
    #[ignore = "calibration bench: run explicitly with --ignored"]
    fn gemv_q8_bench() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        for &(rows, cols) in &[(6656usize, 19968usize), (19968, 6656)] {
            let nblk = cols / 32;
            let row_bytes = nblk * 34;
            let total = rows * row_bytes;
            let mut w = vec![0u8; total];
            for r in 0..rows.min(4) {
                for blk in 0..nblk {
                    let off = r * row_bytes + blk * 34;
                    w[off] = 0x20; w[off + 1] = 0x28;
                    for q in 0..32 { w[off + 2 + q] = 1; }
                }
            }
            let x = vec![1.0f32; cols];
            let d_w = cu.alloc_buf(total).unwrap();
            let d_x = cu.alloc_buf(cols * 4).unwrap();
            let d_y = cu.alloc_buf(rows * 4).unwrap();
            assert!(cu.upload_bytes_raw(d_w.ptr(), &w));
            assert!(cu.upload(&d_x, &x));
            let reps = 30;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                assert!(cu.gemv_dev_dp4a(if rows == 6656 { "bench8a" } else { "bench8b" }, rows, cols, quant::GGML_TYPE_Q8_0, &w, &d_x, &d_y));
            }
            assert!(cu.sync_dev());
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            eprintln!("DBG gemv q8_0 rows{rows} cols{cols}: {ms:.3}ms {:.0}GB/s", total as f64 / (ms * 1e6));
        }
    }

    /// Microbench: q4k gemv bandwidth at muse ffn shapes (decode decode-critical).
    #[test]
    #[ignore = "calibration bench: run explicitly with --ignored"]
    fn gemv_q4k_bench() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        // muse ffn_down: rows 6656 cols 19968; ffn_gate rows 19968 cols 6656
        for &(rows, cols) in &[(6656usize, 19968usize), (19968, 6656), (4096, 6656)] {
            let nblk = cols / 256;
            let row_bytes = nblk * 144;
            let total = rows * row_bytes;
            let mut w = vec![0u8; total];
            let mut seed = 5u32;
            for b in w.iter_mut().step_by(997) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = seed as u8;
            }
            // make scales non-zero so results are finite: patch each block header
            for r in 0..rows.min(4) {
                let base = r * row_bytes;
                for blk in 0..nblk {
                    let off = base + blk * 144;
                    w[off] = 0x20; w[off + 1] = 0x28; // d ~ small positive fp16
                    w[off + 2] = 0x00; w[off + 3] = 0x00;
                    for s in 0..12 { w[off + 4 + s] = 0x11; }
                }
            }
            let x = vec![1.0f32; cols];
            let mut y = vec![0f32; rows];
            let d_w = cu.alloc_buf(total).unwrap();
            let d_x = cu.alloc_buf(cols * 4).unwrap();
            let d_y = cu.alloc_buf(rows * 4).unwrap();
            assert!(cu.upload_bytes_raw(d_w.ptr(), &w));
            assert!(cu.upload(&d_x, &x));
            let reps = 30;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                assert!(cu.gemv_dev_dp4a(if rows == 6656 { "bench4a" } else if rows == 19968 { "bench4b" } else { "bench4c" }, rows, cols, quant::GGML_TYPE_Q4_K, &w, &d_x, &d_y));
            }
            assert!(cu.sync_dev());
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let gbs = total as f64 / (ms * 1e6);
            eprintln!("DBG gemv q4k rows{rows} cols{cols}: {ms:.3}ms {gbs:.0}GB/s");
            assert!(cu.download(&d_y, &mut y));
        }
    }

    /// Microbench: old single-block vs split-K paged attention at decode shape.
    #[test]
    #[ignore = "calibration bench: run explicitly with --ignored"]
    fn attn_paged_sk_bench() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (nh, nkv, hd, ctx) = (32usize, 2usize, 128usize, 4096usize);
        let bs_shift = 4usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let pos = 2400usize;
        let nblocks = (ctx + 15) / 16;
        let table: Vec<i32> = (0..nblocks as i32).collect();
        let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.013).sin()).collect();
        let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.017).cos()).collect();
        let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.019).sin()).collect();
        let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
        let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o = cu.alloc_buf(q.len() * 4).unwrap();
        let d_s = cu.alloc_buf(nh * ctx * 4).unwrap();
        let d_part = cu.alloc_buf(nh * 32 * (hd + 2) * 4).unwrap();
        let d_pos = cu.alloc_buf(4).unwrap();
        let d_tbl = cu.alloc_buf(table.len() * 4).unwrap();
        assert!(cu.upload(&d_k, &kc));
        assert!(cu.upload(&d_v, &vc));
        assert!(cu.upload(&d_q, &q));
        let one = [f32::from_le_bytes((pos as i32).to_le_bytes()); 1];
        assert!(cu.upload(&d_pos, &one));
        let raw: Vec<u8> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
        let floats: Vec<f32> = raw.chunks(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
        assert!(cu.upload(&d_tbl, &floats));
        let reps = 50;
        // warmup
        for _ in 0..3 {
            assert!(cu.attn_paged_batch(&d_q, &d_k, &d_v, &d_o, &d_s, &d_pos, &d_tbl, nblocks, nh, nkv, hd, scale, 1, ctx, bs_shift, 0));
            assert!(cu.attn_paged_sk(&d_q, &d_k, &d_v, &d_part, &d_o, &d_pos, &d_tbl, nblocks, nh, nkv, hd, scale, 1, bs_shift, 0, ctx));
        }
        assert!(cu.sync_dev());
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_paged_batch(&d_q, &d_k, &d_v, &d_o, &d_s, &d_pos, &d_tbl, nblocks, nh, nkv, hd, scale, 1, ctx, bs_shift, 0));
        }
        assert!(cu.sync_dev());
        let t_old = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_paged_sk(&d_q, &d_k, &d_v, &d_part, &d_o, &d_pos, &d_tbl, nblocks, nh, nkv, hd, scale, 1, bs_shift, 0, ctx));
        }
        assert!(cu.sync_dev());
        let t_new = t1.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        eprintln!("DBG attn bench pos{pos}: old {t_old:.3}ms new {t_new:.3}ms speedup {:.1}x", t_old / t_new);
    }

    /// Split-K paged decode attention must match the reference single-block kernel.
    #[test]
    fn attn_paged_sk_matches_batch() {
        // TENSORHIVE_NO_PSK gates the wrapper under test, so a leaked pin from
        // a concurrently running engine test would fail the launch asserts
        // rather than the numerics. Serialize and sanitize.
        let _gpu = crate::engine::tests::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_psk = std::env::var("TENSORHIVE_NO_PSK").ok();
        unsafe { std::env::remove_var("TENSORHIVE_NO_PSK") };
        struct PskRestore(Option<String>);
        impl Drop for PskRestore {
            fn drop(&mut self) {
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("TENSORHIVE_NO_PSK", v),
                        None => std::env::remove_var("TENSORHIVE_NO_PSK"),
                    }
                }
            }
        }
        let _psk = PskRestore(saved_psk);
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (nh, nkv, hd, ctx) = (32usize, 2usize, 128usize, 4096usize);
        let bs_shift = 4usize; // 16-token blocks
        let scale = 1.0 / (hd as f32).sqrt();
        for &(pos, win) in &[(37usize, 0usize), (300, 0), (1500, 0), (2400, 0), (2400, 512), (4095, 0)] {
            // paged layout: shuffled block table over enough blocks
            let nblocks = (ctx + 15) / 16;
            let mut table: Vec<i32> = (0..nblocks as i32).collect();
            // deterministic shuffle
            let mut seed = 7u32;
            for i in (1..nblocks).rev() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let j = (seed as usize) % (i + 1);
                table.swap(i, j);
            }
            let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.013).sin()).collect();
            let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.017).cos()).collect();
            let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.019).sin()).collect();
            let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
            let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
            let d_q = cu.alloc_buf(q.len() * 4).unwrap();
            let d_o1 = cu.alloc_buf(q.len() * 4).unwrap();
            let d_o2 = cu.alloc_buf(q.len() * 4).unwrap();
            let d_s = cu.alloc_buf(nh * ctx * 4).unwrap();
            let d_part = cu.alloc_buf(nh * 32 * (hd + 2) * 4).unwrap();
            let d_pos = cu.alloc_buf(4).unwrap();
            let d_tbl = cu.alloc_buf(table.len() * 4).unwrap();
            assert!(cu.upload(&d_k, &kc));
            assert!(cu.upload(&d_v, &vc));
            assert!(cu.upload(&d_q, &q));
            assert!(cu.upload(&d_pos, &[pos as f32]));
            // positions are ints, not floats — write raw
            assert!(cu.download(&d_pos, &mut vec![0f32;1]) || true);
            unsafe {
                let pbytes = (pos as i32).to_le_bytes();
                let mut one = [0f32; 1];
                one[0] = f32::from_le_bytes(pbytes);
                assert!(cu.upload(&d_pos, &one));
            }
            assert!(cu.upload(&d_tbl, &table.iter().map(|&x| x as f32).collect::<Vec<_>>()));
            // table as raw int bytes
            unsafe {
                let raw: Vec<u8> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
                let floats: Vec<f32> = raw.chunks(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
                assert!(cu.upload(&d_tbl, &floats));
            }
            assert!(cu.attn_paged_batch(&d_q, &d_k, &d_v, &d_o1, &d_s, &d_pos, &d_tbl, nblocks as usize, nh, nkv, hd, scale, 1, ctx, bs_shift, win));
            assert!(cu.attn_paged_sk(&d_q, &d_k, &d_v, &d_part, &d_o2, &d_pos, &d_tbl, nblocks as usize, nh, nkv, hd, scale, 1, bs_shift, win, ctx));
            assert!(cu.sync_dev());
            let mut o1 = vec![0f32; q.len()];
            let mut o2 = vec![0f32; q.len()];
            assert!(cu.download(&d_o1, &mut o1));
            assert!(cu.download(&d_o2, &mut o2));
            let mut worst = 0f32;
            for i in 0..o1.len() {
                worst = worst.max((o1[i] - o2[i]).abs());
            }
            eprintln!("DBG attn_sk pos={pos} win={win} worst={worst:.6}");
            assert!(worst < 2e-4, "split-K paged attention diverges at pos {pos} win {win}: {worst}");
        }
    }

    /// Flash-attention prefill must match the reference batched kernel.
    #[test]
    fn attn_flash_matches_batch() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (nh, nkv, hd, ctx, batch, pos0) = (28usize, 4usize, 128usize, 512usize, 128usize, 300usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.013).sin()).collect();
        let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.017).cos()).collect();
        let q: Vec<f32> = (0..batch * nh * hd).map(|i| (i as f32 * 0.019).sin()).collect();
        let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
        let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o1 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o2 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_s = cu.alloc_buf(nh * batch * ctx * 4).unwrap();
        assert!(cu.upload(&d_k, &kc));
        assert!(cu.upload(&d_v, &vc));
        assert!(cu.upload(&d_q, &q));
        let reps = 20;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o1, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, 0, 0));
        }
        assert!(cu.sync_dev());
        let t_batch = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_flash(&d_q, &d_k, &d_v, &d_o2, pos0, nh, nkv, hd, scale, batch, 0, 0));
        }
        assert!(cu.sync_dev());
        let t_flash = t1.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        eprintln!("DBG attn kernel ms: batch={t_batch:.3} flash={t_flash:.3} (nh={nh} batch={batch} pos={pos0})");
        let mut o1 = vec![0f32; q.len()];
        let mut o2 = vec![0f32; q.len()];
        assert!(cu.download(&d_o1, &mut o1));
        assert!(cu.download(&d_o2, &mut o2));
        let mut worst = 0f32;
        for i in 0..o1.len() {
            worst = worst.max((o1[i] - o2[i]).abs());
        }
        // CPU reference for the first few (token, head) pairs.
        let mut worst_cpu = (0f32, 0f32);
        for t in 0..batch {
            let pos = pos0 + t;
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let mut sc = vec![0f32; pos + 1];
                for pp in 0..=pos {
                    let mut s = 0f32;
                    for i in 0..hd {
                        s += q[(t * nh + h) * hd + i] * kc[(pp * nkv + kvh) * hd + i];
                    }
                    sc[pp] = s * scale;
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                for v in sc.iter_mut() { *v = (*v - mx).exp(); }
                let sum: f32 = sc.iter().sum();
                for i in 0..hd {
                    let mut a = 0f32;
                    for pp in 0..=pos { a += sc[pp] * vc[(pp * nkv + kvh) * hd + i]; }
                    let want = a / sum;
                    let idx = (t * nh + h) * hd + i;
                    worst_cpu.0 = worst_cpu.0.max((o1[idx] - want).abs());
                    worst_cpu.1 = worst_cpu.1.max((o2[idx] - want).abs());
                }
            }
        }
        eprintln!("DBG vs cpu: batch={:.6} flash={:.6}", worst_cpu.0, worst_cpu.1);
        eprintln!("DBG flash vs batch worst={worst} o1[0]={} o2[0]={}", o1[0], o2[0]);
        assert!(worst < 1e-3, "flash attention mismatch {worst}");
    }

    /// Minimal batched f16 GEMM check with small dims.
    #[test]
    fn gemm_batched_min_smoke() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        // C(m,n) = A(k,m)^T * B(k,n): m=8, n=4, k=16, 2 batches.
        let (m, n, k, count) = (8usize, 4usize, 16usize, 2usize);
        let mut av = vec![0f32; count * k * m];
        let mut bv = vec![0f32; count * k * n];
        for (i, v) in av.iter_mut().enumerate() { *v = ((i * 7) % 13) as f32 * 0.1; }
        for (i, v) in bv.iter_mut().enumerate() { *v = ((i * 5) % 11) as f32 * 0.1; }
        let a16: Vec<u16> = av.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let b16: Vec<u16> = bv.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let da = cu.alloc_buf(a16.len() * 2).unwrap();
        let db = cu.alloc_buf(b16.len() * 2).unwrap();
        let dc = cu.alloc_buf(count * m * n * 4).unwrap();
        let ab: Vec<u8> = a16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bb: Vec<u8> = b16.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(cu.upload_bytes(&da, &ab));
        assert!(cu.upload_bytes(&db, &bb));
        assert!(cu.gemm_f16_batched(
            da.ptr(), db.ptr(), dc.ptr(), m, n, k,
            k, k, m, k * m, k * n, m * n, true, count
        ));
        assert!(cu.sync_dev());
        let mut got = vec![0f32; count * m * n];
        assert!(cu.download(&dc, &mut got));
        // CPU: C[p,t] = sum_d A[d,p] * B[d,t]
        for b in 0..count {
            for p in 0..m {
                for t in 0..n {
                    let mut want = 0f32;
                    for d in 0..k {
                        want += av[b * k * m + d + p * k] * bv[b * k * n + d + t * k];
                    }
                    let g = got[b * m * n + p + t * m];
                    assert!((g - want).abs() < 0.05, "batch {b} ({p},{t}): got {g} want {want}");
                }
            }
        }
    }

    /// Tensor-core attention must match the reference batched kernel.
    #[test]
    fn attn_cublas_matches_batch() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let nh = 28usize;
        let nkv = 4usize;
        let hd = 128usize;
        let ctx: usize = std::env::var("T_AC_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let batch: usize = std::env::var("T_AC_B").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let pos0: usize = std::env::var("T_AC_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        
        let scale = 1.0 / (hd as f32).sqrt();
        let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.013).sin()).collect();
        let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.017).cos()).collect();
        let q: Vec<f32> = (0..batch * nh * hd).map(|i| (i as f32 * 0.019).sin()).collect();
        let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
        let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o1 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o2 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_s = cu.alloc_buf(nh * batch * ctx * 4).unwrap();
        let d_pr = cu.alloc_buf(nh * batch * (ctx + 8) * 2).unwrap();
        assert!(cu.upload(&d_k, &kc));
        assert!(cu.upload(&d_v, &vc));
        assert!(cu.upload(&d_q, &q));
        assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o1, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, 0, 0));
        // Warm up every kernel (cuBLAS picks an algorithm on first call).
        assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o1, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, 0, 0));
        assert!(cu.attn_cublas(&d_q, &d_k, &d_v, &d_o2, &d_s, &d_pr, pos0, nh, nkv, hd, scale, batch, 0, 0));
        assert!(cu.attn_flash(&d_q, &d_k, &d_v, &d_o2, pos0, nh, nkv, hd, scale, batch, 0, 0));
        assert!(cu.sync_dev());
        let reps = 10;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o1, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, 0, 0));
        }
        assert!(cu.sync_dev());
        let t_ref = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let t1 = std::time::Instant::now();
        for it in 0..reps {
            let ok = cu.attn_cublas(&d_q, &d_k, &d_v, &d_o2, &d_s, &d_pr, pos0, nh, nkv, hd, scale, batch, 0, 0);
            if !ok {
                eprintln!("[ac] iteration {it} failed");
                panic!("attn_cublas failed");
            }
        }
        assert!(cu.sync_dev());
        let t_new = t1.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let t2 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.attn_flash(&d_q, &d_k, &d_v, &d_o2, pos0, nh, nkv, hd, scale, batch, 0, 0));
        }
        assert!(cu.sync_dev());
        let t_flash = t2.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let mut o1 = vec![0f32; q.len()];
        let mut o2 = vec![0f32; q.len()];
        assert!(cu.download(&d_o1, &mut o1));
        assert!(cu.download(&d_o2, &mut o2));
        let mut worst = 0f32;
        for i in 0..o1.len() {
            worst = worst.max((o1[i] - o2[i]).abs());
        }
        eprintln!("DBG attn_cublas worst={worst} batch={t_ref:.3} ms flash={t_flash:.3} ms cublas={t_new:.3} ms");
        assert!(worst < 5e-3, "cublas attention mismatch {worst}");

        // B07 oracle: windowed attention on compacted scratch. batch() on the
        // full data with base=0 is the reference (itself CPU-oracle-checked);
        // cublas on the same data compacted below the window with base>0 must
        // reproduce it within the f16 tolerance.
        let win = 128usize;
        let base = if pos0 + 1 > win { pos0 + 1 - win } else { 0 };
        if base > 0 {
            let nkd = nkv * hd;
            let kcomp = kc[base * nkd..].to_vec();
            let vcomp = vc[base * nkd..].to_vec();
            let d_kc2 = cu.alloc_buf(kcomp.len() * 4).unwrap();
            let d_vc2 = cu.alloc_buf(vcomp.len() * 4).unwrap();
            assert!(cu.upload(&d_kc2, &kcomp));
            assert!(cu.upload(&d_vc2, &vcomp));
            // reference: batch kernel on the SAME compacted inputs with base
            assert!(cu.attn_batch(&d_q, &d_kc2, &d_vc2, &d_o1, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, win, base));
            assert!(cu.attn_cublas(&d_q, &d_kc2, &d_vc2, &d_o2, &d_s, &d_pr, pos0, nh, nkv, hd, scale, batch, win, base));
            assert!(cu.sync_dev());
            let mut r1 = vec![0f32; q.len()];
            let mut r2 = vec![0f32; q.len()];
            assert!(cu.download(&d_o1, &mut r1));
            assert!(cu.download(&d_o2, &mut r2));
            let mut worst_rb = 0f32;
            for i in 0..r1.len() {
                worst_rb = worst_rb.max((r1[i] - r2[i]).abs());
            }
            eprintln!("DBG cublas rebased worst={worst_rb}");
            assert!(worst_rb < 5e-3, "cublas rebased attention mismatch {worst_rb}");
        }
    }

    /// Timing probe for one prefill-sized GEMM: f16 cuBLAS vs int8 MMA.
    /// Run with `cargo test --release --lib gemm_q8_batch_timing_probe -- --ignored --nocapture`
    /// (`T_Q8_B` selects the batch size, default 512).
    #[test]
    #[ignore]
    fn gemm_q8_batch_timing_probe() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let cols = 3584usize;
        let rows = 18944usize;
        let batch: usize = std::env::var("T_Q8_B").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let dtype = quant::GGML_TYPE_Q4_K;
        let per_row = quant::nbytes(dtype, cols).unwrap();
        let mut data = vec![0u8; per_row * rows];
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(144) {
            blk[..2].copy_from_slice(&one);
            blk[2..4].copy_from_slice(&one);
        }
        let x: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.011).sin()).collect();
        let dx = cu.alloc_buf(batch * cols * 4).unwrap();
        let dy = cu.alloc_buf(batch * rows * 4).unwrap();
        assert!(cu.upload(&dx, &x));
        let reps = 4usize;
        assert!(cu.gemm_dev_batch("probe.f16", rows, cols, dtype, &data, &dx, &dy, batch));
        assert!(cu.sync_dev());
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.gemm_dev_batch("probe.f16", rows, cols, dtype, &data, &dx, &dy, batch));
        }
        assert!(cu.sync_dev());
        let f16_ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        assert!(cu.gemm_dev_q8_batch("probe.q8", rows, cols, dtype, &data, &dx, &dy, batch));
        assert!(cu.sync_dev());
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            assert!(cu.gemm_dev_q8_batch("probe.q8", rows, cols, dtype, &data, &dx, &dy, batch));
        }
        assert!(cu.sync_dev());
        let q8_ms = t1.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;
        eprintln!("DBG gemm probe: f16 {f16_ms:.2} ms ({:.1} TFLOPS), q8 {q8_ms:.2} ms ({:.1} TOPS)",
            flops / (f16_ms * 1e9), flops / (q8_ms * 1e9));
    }

    /// Paged KV kernels: scattered block tables must reproduce the
    /// contiguous attn_batch result, and store/gather must round-trip through
    /// physical blocks.
    #[test]
    fn paged_kv_matches_contiguous() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (n_head, n_kv, hd) = (8usize, 2usize, 32usize);
        let shift = 4usize; // block size 16
        let block = 1usize << shift;
        let n_blocks = 8usize;
        let cap = n_blocks * block;
        let nkd = n_kv * hd;
        let nhd = n_head * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let tables: Vec<i32> = vec![
            5, 2, 0,  // seq 0: 20 tokens
            1, 7, 0,  // seq 1: 37 tokens
        ];
        let lens = [20usize, 37usize];
        let table_stride = 3usize;
        // Contiguous per-sequence KV for the reference kernel.
        let k0: Vec<f32> = (0..lens[0] * nkd).map(|i| (i as f32 * 0.013).sin()).collect();
        let v0: Vec<f32> = (0..lens[0] * nkd).map(|i| (i as f32 * 0.017).cos()).collect();
        let k1: Vec<f32> = (0..lens[1] * nkd).map(|i| (i as f32 * 0.019).sin()).collect();
        let v1: Vec<f32> = (0..lens[1] * nkd).map(|i| (i as f32 * 0.023).cos()).collect();
        // The same data scattered into physical blocks.
        let mut kp = vec![0f32; cap * nkd];
        let mut vp = vec![0f32; cap * nkd];
        for p in 0..lens[0] {
            let phys = (tables[p >> shift] as usize) << shift | (p & (block - 1));
            kp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&k0[p * nkd..(p + 1) * nkd]);
            vp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&v0[p * nkd..(p + 1) * nkd]);
        }
        for p in 0..lens[1] {
            let phys = (tables[table_stride + (p >> shift)] as usize) << shift | (p & (block - 1));
            kp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&k1[p * nkd..(p + 1) * nkd]);
            vp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&v1[p * nkd..(p + 1) * nkd]);
        }
        let q: Vec<f32> = (0..2 * nhd).map(|i| (i as f32 * 0.031).sin()).collect();
        let d_q = cu.alloc_buf(2 * nhd * 4).unwrap();
        let d_k0 = cu.alloc_buf(k0.len() * 4).unwrap();
        let d_v0 = cu.alloc_buf(v0.len() * 4).unwrap();
        let d_k1 = cu.alloc_buf(k1.len() * 4).unwrap();
        let d_v1 = cu.alloc_buf(v1.len() * 4).unwrap();
        let d_kp = cu.alloc_buf(kp.len() * 4).unwrap();
        let d_vp = cu.alloc_buf(vp.len() * 4).unwrap();
        assert!(cu.upload(&d_q, &q));
        assert!(cu.upload(&d_k0, &k0));
        assert!(cu.upload(&d_v0, &v0));
        assert!(cu.upload(&d_k1, &k1));
        assert!(cu.upload(&d_v1, &v1));
        assert!(cu.upload(&d_kp, &kp));
        assert!(cu.upload(&d_vp, &vp));
        let positions: Vec<i32> = vec![(lens[0] - 1) as i32, (lens[1] - 1) as i32];
        let d_pos = cu.alloc_buf(2 * 4).unwrap();
        assert!(cu.upload_bytes(&d_pos, &positions.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
        let d_tbl = cu.alloc_buf(tables.len() * 4).unwrap();
        assert!(cu.upload_bytes(&d_tbl, &tables.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
        let d_o_ref = cu.alloc_buf(2 * nhd * 4).unwrap();
        let d_o_pg = cu.alloc_buf(2 * nhd * 4).unwrap();
        let d_sc = cu.alloc_buf(2 * n_head * 64 * 4).unwrap();
        // References: one token at its position over the contiguous cache.
        let q0 = DevBuf::view(d_q.ptr(), nhd * 4);
        let o0 = DevBuf::view(d_o_ref.ptr(), nhd * 4);
        assert!(cu.attn_batch(&q0, &d_k0, &d_v0, &o0, &d_sc, lens[0] - 1, n_head, n_kv,
                              hd, scale, 1, 64, 0, 0));
        let q1 = DevBuf::view((d_q.ptr() as usize + nhd * 4) as *mut std::ffi::c_void, nhd * 4);
        let o1 = DevBuf::view((d_o_ref.ptr() as usize + nhd * 4) as *mut std::ffi::c_void, nhd * 4);
        assert!(cu.attn_batch(&q1, &d_k1, &d_v1, &o1, &d_sc, lens[1] - 1, n_head, n_kv,
                              hd, scale, 1, 64, 0, 0));
        // Paged: both rows in one launch, each over its own table.
        assert!(cu.attn_paged_batch(&d_q, &d_kp, &d_vp, &d_o_pg, &d_sc, &d_pos,
                                    &d_tbl, table_stride, n_head, n_kv, hd, scale, 2, 64, shift, 0));
        assert!(cu.sync_dev());
        let (mut r, mut p) = (vec![0f32; 2 * nhd], vec![0f32; 2 * nhd]);
        assert!(cu.download(&d_o_ref, &mut r));
        assert!(cu.download(&d_o_pg, &mut p));
        let mut worst = 0f32;
        for i in 0..r.len() {
            worst = worst.max((r[i] - p[i]).abs());
        }
        assert!(worst < 1e-4, "paged attn mismatch {worst}");

        // Gather the whole of sequence 1 through its shuffled table.
        let d_kscr = cu.alloc_buf(k1.len() * 4).unwrap();
        let d_vscr = cu.alloc_buf(v1.len() * 4).unwrap();
        let tbl1 = DevBuf::view((d_tbl.ptr() as usize + table_stride * 4) as *mut std::ffi::c_void,
                                table_stride * 4);
        assert!(cu.kv_gather_paged(&d_kp, &d_vp, &d_kscr, &d_vscr, &tbl1, lens[1], n_kv, hd, shift, 0));
        assert!(cu.sync_dev());
        let (mut gk, mut gv) = (vec![0f32; k1.len()], vec![0f32; v1.len()]);
        assert!(cu.download(&d_kscr, &mut gk));
        assert!(cu.download(&d_vscr, &mut gv));
        assert!(gk == k1 && gv == v1, "gather mismatch");

        // Store rows into paged slots and read them back through the tables.
        let d_knew = cu.alloc_buf(2 * nkd * 4).unwrap();
        let d_vnew = cu.alloc_buf(2 * nkd * 4).unwrap();
        let knew: Vec<f32> = (0..2 * nkd).map(|i| (i as f32 * 0.07).sin()).collect();
        let vnew: Vec<f32> = (0..2 * nkd).map(|i| (i as f32 * 0.09).cos()).collect();
        assert!(cu.upload(&d_knew, &knew));
        assert!(cu.upload(&d_vnew, &vnew));
        assert!(cu.kv_store_paged_batch(&d_knew, &d_vnew, &d_kp, &d_vp, &d_pos,
                                        &d_tbl, table_stride, n_kv, hd, 2, shift));
        assert!(cu.sync_dev());
        let (mut kp2, mut vp2) = (vec![0f32; kp.len()], vec![0f32; vp.len()]);
        assert!(cu.download(&d_kp, &mut kp2));
        assert!(cu.download(&d_vp, &mut vp2));
        for row in 0..2usize {
            let pos = positions[row] as usize;
            let phys = (tables[row * table_stride + (pos >> shift)] as usize) << shift | (pos & (block - 1));
            assert!(kp2[phys * nkd..(phys + 1) * nkd] == knew[row * nkd..(row + 1) * nkd]);
            assert!(vp2[phys * nkd..(phys + 1) * nkd] == vnew[row * nkd..(row + 1) * nkd]);
        }
    }

    /// Scratch staging must be counted under the same budget as weights and
    /// roll back cleanly when grown.
    #[test]
    fn scratch_ledger_counts_staging() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let before = cu.used_bytes();
        {
            let mut s = cu.scratch.lock().unwrap();
            assert!(cu.ensure_batch_scratch(&mut s, 1024, 32));
            assert!(cu.ensure_attn_scratch(&mut s, 4096));
        }
        let grown = cu.used_bytes();
        assert!(grown >= before + 1024 + 32 * 4 + 3 * 4096);
        assert!(cu.highwater_bytes() >= grown);
        // Growing a second time accounts the difference (old freed first).
        {
            let mut s = cu.scratch.lock().unwrap();
            assert!(cu.ensure_batch_scratch(&mut s, 2048, 64));
        }
        let grown2 = cu.used_bytes();
        assert!(grown2 >= grown + (2048 - 1024) + (64 - 32) * 4);
        assert!(cu.highwater_bytes() >= grown2);
        // Shrinking request must not allocate or free anything.
        {
            let mut s = cu.scratch.lock().unwrap();
            assert!(cu.ensure_batch_scratch(&mut s, 512, 16));
        }
        assert_eq!(cu.used_bytes(), grown2);
    }

    /// Int8 tensor-core batched GEMM must match the f16 cuBLAS path.
    #[test]
    fn gemm_q8_batch_matches_f16() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (cols, rows, batch) = (512usize, 256usize, 40usize);
        let dtype = quant::GGML_TYPE_Q4_K;
        let per_row = quant::nbytes(dtype, cols).unwrap();
        let mut seed = 99u32;
        let mut data = vec![0u8; per_row * rows];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(144) {
            blk[..2].copy_from_slice(&one);
            blk[2..4].copy_from_slice(&one);
        }
        let x: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.011).sin()).collect();
        let dx = cu.alloc_buf(batch * cols * 4).unwrap();
        let dy1 = cu.alloc_buf(batch * rows * 4).unwrap();
        let dy2 = cu.alloc_buf(batch * rows * 4).unwrap();
        assert!(cu.upload(&dx, &x));
        assert!(cu.gemm_dev_batch("f16ref", rows, cols, dtype, &data, &dx, &dy1, batch));
        assert!(cu.gemm_dev_q8_batch("q8ref", rows, cols, dtype, &data, &dx, &dy2, batch));
        assert!(cu.sync_dev());
        let (mut a, mut b) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        assert!(cu.download(&dy1, &mut a));
        assert!(cu.download(&dy2, &mut b));
        let mut maxabs = 0f32;
        let mut worst_abs = 0f32;
        let mut sum_sq_a = 0f64;
        let mut sum_sq_e = 0f64;
        for i in 0..a.len() {
            maxabs = maxabs.max(a[i].abs());
            worst_abs = worst_abs.max((a[i] - b[i]).abs());
            sum_sq_a += (a[i] as f64) * (a[i] as f64);
            sum_sq_e += ((a[i] - b[i]) as f64) * ((a[i] - b[i]) as f64);
        }
        let rms_rel = (sum_sq_e / sum_sq_a).sqrt();
        // Per-32-block symmetric Q8 is the only approximation here; its
        // expected RMS error is well under one percent of the signal.
        assert!(worst_abs <= 0.01 * maxabs.max(1e-6));
        assert!(rms_rel < 0.01, "q8 gemm mismatch rms_rel={rms_rel}");
    }

    /// cuBLAS f16 batched GEMM must reproduce the quantized batched GEMV.
    #[test]
    fn gemm_batch_matches_gemv() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (cols, rows, batch) = (512usize, 256usize, 4usize);
        let dtype = quant::GGML_TYPE_Q4_K;
        let per_row = quant::nbytes(dtype, cols).unwrap();
        let mut seed = 77u32;
        let mut data = vec![0u8; per_row * rows];
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = seed as u8;
        }
        let one = half::f16::from_f32(0.02).to_le_bytes();
        for blk in data.chunks_mut(144) { blk[..2].copy_from_slice(&one); blk[2..4].copy_from_slice(&one); }
        let x: Vec<f32> = (0..batch*cols).map(|i| (i as f32 * 0.017).sin()).collect();
        let dx = cu.alloc_buf(batch*cols*4).unwrap();
        let dy1 = cu.alloc_buf(batch*rows*4).unwrap();
        let dy2 = cu.alloc_buf(batch*rows*4).unwrap();
        assert!(cu.upload(&dx, &x));
        assert!(cu.gemm_dev_batch("gemmtest", rows, cols, dtype, &data, &dx, &dy1, batch));
        assert!(cu.gemv_dev_batch("gemvtest", rows, cols, dtype, &data, &dx, &dy2, batch));
        assert!(cu.sync_dev());
        let (mut a, mut b) = (vec![0f32; batch*rows], vec![0f32; batch*rows]);
        assert!(cu.download(&dy1, &mut a));
        assert!(cu.download(&dy2, &mut b));
        let mut worst = 0.0f32;
        for i in 0..a.len() { worst = worst.max((a[i]-b[i]).abs() / b[i].abs().max(1.0)); }
        eprintln!("DBG gemm vs gemv worst rel={worst} a0={} b0={} a1={} b1={}", a[0], b[0], a[1], b[1]);
        assert!(worst < 5e-2, "batched GEMM mismatch {worst}");
    }

    /// attn_batch must reproduce attn_dev with identical inputs (batch=1).
    #[test]
    fn attn_batch_matches_single() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (nh, nkv, hd, ctx) = (8usize, 2usize, 32usize, 16usize);
        let pos = 7usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let kc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.05).sin()).collect();
        let vc: Vec<f32> = (0..ctx * nkv * hd).map(|i| (i as f32 * 0.07).cos()).collect();
        let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.11).sin()).collect();
        let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
        let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
        let d_q = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o1 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_o2 = cu.alloc_buf(q.len() * 4).unwrap();
        let d_s1 = cu.alloc_buf(nh * ctx * 4).unwrap();
        let d_s2 = cu.alloc_buf(nh * ctx * 4).unwrap();
        assert!(cu.upload(&d_k, &kc));
        assert!(cu.upload(&d_v, &vc));
        assert!(cu.upload(&d_q, &q));
        assert!(cu.attn_dev(&d_q, &d_k, &d_v, &d_o1, &d_s1, &pos_buf(&cu, pos), nh, nkv, hd, scale, ctx));
        assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o2, &d_s2, pos, nh, nkv, hd, scale, 1, ctx, 0, 0));
        assert!(cu.sync_dev());
        let mut o1 = vec![0f32; q.len()];
        let mut o2 = vec![0f32; q.len()];
        assert!(cu.download(&d_o1, &mut o1));
        assert!(cu.download(&d_o2, &mut o2));
        let mut cpu = vec![0f32; q.len()];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let mut sc = vec![0f32; pos + 1];
            for pp in 0..=pos {
                let mut s = 0.0f32;
                for i in 0..hd {
                    s += q[h * hd + i] * kc[(pp * nkv + kvh) * hd + i];
                }
                sc[pp] = s * scale;
            }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            for v in sc.iter_mut() { *v = (*v - mx).exp(); }
            let sum: f32 = sc.iter().sum();
            for i in 0..hd {
                let mut a = 0.0f32;
                for pp in 0..=pos { a += sc[pp] * vc[(pp * nkv + kvh) * hd + i]; }
                cpu[h * hd + i] = a / sum;
            }
        }
        let mut s2 = vec![0f32; nh * ctx];
        assert!(cu.download(&d_s2, &mut s2));
        eprintln!("DBG sp head0={:?} s1 head0={:?}", &s2[..8], &s2[16..24]);
        eprintln!("DBG cpu[0]={} o1[0]={} o2[0]={}", cpu[0], o1[0], o2[0]);
        let mut worst = 0.0f32;
        for i in 0..o1.len() { worst = worst.max((o1[i] - cpu[i]).abs()); }
        eprintln!("DBG attn_dev vs cpu worst={worst}");
        let mut worst = 0.0f32;
        for i in 0..o1.len() { worst = worst.max((o2[i] - cpu[i]).abs()); }
        eprintln!("DBG attn_batch vs cpu worst={worst}");
        assert!(worst < 1e-3, "attn_batch mismatch {worst}");
    }


    /// Independent reference for one (token, head): causal softmax over exactly
    /// the keys the sliding window leaves visible, [pos+1-win, pos]; win 0 = all.
    fn attn_ref_row(qr: &[f32], kc: &[f32], vc: &[f32], n_head: usize, n_kv: usize,
                    hd: usize, scale: f32, pos: usize, win: usize, h: usize) -> Vec<f32> {
        let lo = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
        let kvh = h / (n_head / n_kv);
        let keys: Vec<usize> = (lo..=pos).collect();
        let mut sc = vec![0f32; keys.len()];
        for (si, &pp) in keys.iter().enumerate() {
            let mut s = 0f32;
            for i in 0..hd { s += qr[h * hd + i] * kc[(pp * n_kv + kvh) * hd + i]; }
            sc[si] = s * scale;
        }
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for v in sc.iter_mut() { *v = (*v - mx).exp(); }
        let sum: f32 = sc.iter().sum();
        let mut out = vec![0f32; hd];
        for i in 0..hd {
            let mut a = 0f32;
            for (si, &pp) in keys.iter().enumerate() { a += sc[si] * vc[(pp * n_kv + kvh) * hd + i]; }
            out[i] = a / sum;
        }
        out
    }

    /// Sliding-window masking in attn_batch / attn_paged_batch / attn_flash must
    /// match the independent CPU reference over exactly the visible keys.
    /// Window off/1/17/512, positions at window edges and flash 32-key tile
    /// boundaries, non-zero chunk starts, a partial flash query tile (batch 9
    /// over FA_QT 8) and separate reversed tables per paged row.
    #[test]
    fn attn_window_matches_cpu() {
        let Some(cu) = Cuda::load() else { return; };
        if !cu.device_ready() { return; }
        let (nh, nkv) = (4usize, 2usize);
        let pos_list = [0usize, 15, 16, 510, 511, 512, 513, 1024];
        let win_list = [0usize, 1, 17, 512];
        let shift = 4usize;
        let block = 1usize << shift;
        let mut worst_batch = 0f32;
        let mut worst_paged = 0f32;
        let mut checked = 0usize;
        // attn_batch and attn_paged_batch at hd=32.
        let hd = 32usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let (nkd, nhd) = (nkv * hd, nh * hd);
        for &win in &win_list {
            for &pos0 in &pos_list {
                for &batch in &[1usize, 3usize] {
                    let ctx = pos0 + batch;
                    let kc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.013 + 0.7).sin()).collect();
                    let vc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.017 + 0.3).cos()).collect();
                    let q: Vec<f32> = (0..batch * nhd).map(|i| (i as f32 * 0.019 + 0.1).sin()).collect();
                    let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
                    let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
                    let d_q = cu.alloc_buf(q.len() * 4).unwrap();
                    let d_o = cu.alloc_buf(q.len() * 4).unwrap();
                    let d_s = cu.alloc_buf(nh * batch * ctx * 4).unwrap();
                    assert!(cu.upload(&d_k, &kc));
                    assert!(cu.upload(&d_v, &vc));
                    assert!(cu.upload(&d_q, &q));
                    assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, win, 0),
                        "attn_batch launch win={win} pos0={pos0} batch={batch}");
                    // Same KV scattered through per-row reversed block tables.
                    let bpr = ctx.div_ceil(block);
                    let mut kp = vec![0f32; batch * bpr * block * nkd];
                    let mut vp = vec![0f32; batch * bpr * block * nkd];
                    let mut tables = vec![0i32; batch * bpr];
                    for r in 0..batch {
                        for lb in 0..bpr {
                            tables[r * bpr + lb] = (r * bpr + (bpr - 1 - lb)) as i32;
                        }
                        for p in 0..ctx {
                            let phys = ((tables[r * bpr + (p >> shift)] as usize) << shift) | (p & (block - 1));
                            kp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&kc[p * nkd..(p + 1) * nkd]);
                            vp[phys * nkd..(phys + 1) * nkd].copy_from_slice(&vc[p * nkd..(p + 1) * nkd]);
                        }
                    }
                    let positions: Vec<i32> = (0..batch).map(|r| (pos0 + r) as i32).collect();
                    let d_kp = cu.alloc_buf(kp.len() * 4).unwrap();
                    let d_vp = cu.alloc_buf(vp.len() * 4).unwrap();
                    let d_op = cu.alloc_buf(q.len() * 4).unwrap();
                    let d_pos = cu.alloc_buf(positions.len() * 4).unwrap();
                    let d_tbl = cu.alloc_buf(tables.len() * 4).unwrap();
                    assert!(cu.upload(&d_kp, &kp));
                    assert!(cu.upload(&d_vp, &vp));
                    assert!(cu.upload_bytes(&d_pos, &positions.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
                    assert!(cu.upload_bytes(&d_tbl, &tables.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
                    assert!(cu.attn_paged_batch(&d_q, &d_kp, &d_vp, &d_op, &d_s, &d_pos,
                                                &d_tbl, bpr, nh, nkv, hd, scale, batch, ctx, shift, win),
                        "paged launch win={win} pos0={pos0} batch={batch}");
                    assert!(cu.sync_dev());
                    let (mut gb, mut gp) = (vec![0f32; q.len()], vec![0f32; q.len()]);
                    assert!(cu.download(&d_o, &mut gb));
                    assert!(cu.download(&d_op, &mut gp));
                    for t in 0..batch {
                        let pos = pos0 + t;
                        for h in 0..nh {
                            let r = attn_ref_row(&q[t * nhd..(t + 1) * nhd], &kc, &vc, nh, nkv, hd, scale, pos, win, h);
                            for i in 0..hd {
                                let x = (t * nh + h) * hd + i;
                                worst_batch = worst_batch.max((gb[x] - r[i]).abs());
                                worst_paged = worst_paged.max((gp[x] - r[i]).abs());
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        eprintln!("DBG window hd=32: worst batch={worst_batch} paged={worst_paged} over {checked} values");
        assert!(worst_batch < 2e-3, "attn_batch window mismatch {worst_batch}");
        assert!(worst_paged < 2e-3, "attn_paged_batch window mismatch {worst_paged}");
        // B07: the compacted-scratch oracle. When the gather skips positions
        // below the window, consumers index kc/vc with (p - base). Compact the
        // same test data by dropping the first base positions, run with the
        // base argument, and compare against the same absolute-position CPU
        // reference — the outputs must match the non-rebased run exactly.
        let mut worst_rebased = 0f32;
        let mut checked_rb = 0usize;
        for &pos0 in &[513usize, 1024] {
            for &batch in &[1usize, 3usize] {
                let win = 512usize;
                let ctx = pos0 + batch;
                let base = pos0 + 1 - win;
                let kc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.013 + 0.7).sin()).collect();
                let vc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.017 + 0.3).cos()).collect();
                let q: Vec<f32> = (0..batch * nhd).map(|i| (i as f32 * 0.019 + 0.1).sin()).collect();
                // Compact: scratch row x holds absolute position x + base.
                let kcomp = kc[base * nkd..].to_vec();
                let vcomp = vc[base * nkd..].to_vec();
                let d_k = cu.alloc_buf(kcomp.len() * 4).unwrap();
                let d_v = cu.alloc_buf(vcomp.len() * 4).unwrap();
                let d_q = cu.alloc_buf(q.len() * 4).unwrap();
                let d_o = cu.alloc_buf(q.len() * 4).unwrap();
                let d_s = cu.alloc_buf(nh * batch * ctx * 4).unwrap();
                assert!(cu.upload(&d_k, &kcomp));
                assert!(cu.upload(&d_v, &vcomp));
                assert!(cu.upload(&d_q, &q));
                assert!(cu.attn_batch(&d_q, &d_k, &d_v, &d_o, &d_s, pos0, nh, nkv, hd, scale, batch, ctx, win, base),
                    "rebased launch pos0={pos0} batch={batch}");
                assert!(cu.sync_dev());
                let mut gb = vec![0f32; q.len()];
                assert!(cu.download(&d_o, &mut gb));
                for t in 0..batch {
                    let pos = pos0 + t;
                    for h in 0..nh {
                        let r = attn_ref_row(&q[t * nhd..(t + 1) * nhd], &kc, &vc, nh, nkv, hd, scale, pos, win, h);
                        for i in 0..hd {
                            let x = (t * nh + h) * hd + i;
                            worst_rebased = worst_rebased.max((gb[x] - r[i]).abs());
                            checked_rb += 1;
                        }
                    }
                }
            }
        }
        eprintln!("DBG window rebased: worst={worst_rebased} over {checked_rb} values");
        assert!(worst_rebased < 2e-3, "attn_batch rebased window mismatch {worst_rebased}");

        // attn_flash requires hd=128; batch 9 crosses the FA_QT=8 query tile.
        let hd = 128usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let (nkd, nhd) = (nkv * hd, nh * hd);
        let mut worst_flash = 0f32;
        let mut fchecked = 0usize;
        for &win in &win_list {
            for &pos0 in &pos_list {
                for &batch in &[1usize, 3usize, 9usize] {
                    let ctx = pos0 + batch;
                    let kc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.011 + 0.7).sin()).collect();
                    let vc: Vec<f32> = (0..ctx * nkd).map(|i| (i as f32 * 0.013 + 0.3).cos()).collect();
                    let q: Vec<f32> = (0..batch * nhd).map(|i| (i as f32 * 0.017 + 0.1).sin()).collect();
                    let d_k = cu.alloc_buf(kc.len() * 4).unwrap();
                    let d_v = cu.alloc_buf(vc.len() * 4).unwrap();
                    let d_q = cu.alloc_buf(q.len() * 4).unwrap();
                    let d_o = cu.alloc_buf(q.len() * 4).unwrap();
                    assert!(cu.upload(&d_k, &kc));
                    assert!(cu.upload(&d_v, &vc));
                    assert!(cu.upload(&d_q, &q));
                    assert!(cu.attn_flash(&d_q, &d_k, &d_v, &d_o, pos0, nh, nkv, hd, scale, batch, win, 0),
                        "flash launch win={win} pos0={pos0} batch={batch}");
                    assert!(cu.sync_dev());
                    let mut gf = vec![0f32; q.len()];
                    assert!(cu.download(&d_o, &mut gf));
                    for t in 0..batch {
                        let pos = pos0 + t;
                        for h in 0..nh {
                            let r = attn_ref_row(&q[t * nhd..(t + 1) * nhd], &kc, &vc, nh, nkv, hd, scale, pos, win, h);
                            for i in 0..hd {
                                worst_flash = worst_flash.max((gf[(t * nh + h) * hd + i] - r[i]).abs());
                                fchecked += 1;
                            }
                        }
                    }
                }
            }
        }
        eprintln!("DBG window hd=128 flash: worst={worst_flash} over {fchecked} values");
        assert!(worst_flash < 2e-3, "attn_flash window mismatch {worst_flash}");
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
            quant::GGML_TYPE_Q4_1,
            quant::GGML_TYPE_Q5_0,
            quant::GGML_TYPE_Q5_1,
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

    /// T1-07: m5_moe_down writes K weighted partials laid out part[k*LD+row]
    /// and the reduction must sum them in fixed order. The mistral5 expert
    /// chain reduces IN-PLACE (out == part), which is only safe because every
    /// thread reads all its inputs strictly before its single write — this
    /// test proves both the arithmetic and the aliasing safety on hardware.
    #[test]
    fn m5_moe_down_reduce_matches_cpu_inplace_and_outofplace() {
        let Some(cu) = Cuda::load() else {
            return;
        };
        if !cu.device_ready() {
            return;
        }
        let ld = 512usize;
        for k in [4usize, 8] {
            // deterministic pseudo-random partials — sin-mix like elsewhere
            let part: Vec<f32> = (0..k * ld)
                .map(|i| ((i as f32) * 0.37 + k as f32).sin() * 2.0)
                .collect();
            let want: Vec<f32> = (0..ld)
                .map(|row| (0..k).map(|kk| part[kk * ld + row]).sum::<f32>())
                .collect();
            // out-of-place: reduce into a separate buffer
            let dev_part = cu.alloc_buf(k * ld * 4).unwrap();
            let dev_out = cu.alloc_buf(ld * 4).unwrap();
            assert!(cu.upload(&dev_part, &part));
            assert!(cu.launch_m5_moe_down_reduce(dev_out.ptr(), dev_part.ptr(), k, ld));
            assert!(cu.sync_dev());
            let mut got = vec![0f32; ld];
            assert!(cu.download(&dev_out, &mut got));
            for row in 0..ld {
                assert!(
                    (got[row] - want[row]).abs() < 1e-4,
                    "out-of-place k{k} row{row}: want {} got {}",
                    want[row],
                    got[row]
                );
            }
            // in-place: fresh upload, reduce onto itself, first ld floats
            assert!(cu.upload(&dev_part, &part));
            assert!(cu.launch_m5_moe_down_reduce(dev_part.ptr(), dev_part.ptr(), k, ld));
            assert!(cu.sync_dev());
            let mut got2 = vec![0f32; ld];
            assert!(cu.download(&dev_part, &mut got2));
            for row in 0..ld {
                assert!(
                    (got2[row] - want[row]).abs() < 1e-4,
                    "in-place k{k} row{row}: want {} got {}",
                    want[row],
                    got2[row]
                );
            }
        }
    }
}
