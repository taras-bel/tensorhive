// gpu.rs — device selection and the matvec dispatch shared by CUDA/OpenCL.

use crate::cuda::Cuda;
use crate::opencl::OpenCl;
use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Auto,
    Cuda,
    OpenCl,
    Npu,
}

impl Device {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "cpu" => Device::Cpu,
            "auto" => Device::Auto,
            "cuda" | "nvidia" | "gpu" => Device::Cuda,
            "opencl" | "ocl" | "mali" | "adreno" => Device::OpenCl,
            "npu" | "openvino" => Device::Npu,
            other => bail!("unknown device {other} (cpu|auto|cuda|opencl|npu)"),
        })
    }
}

pub enum Gpu {
    Cuda(Cuda),
    OpenCl(OpenCl),
}

/// Load CUDA and apply the kernel-readiness gate: a device whose PTX kernel
/// table is incomplete counts as absent (Ok(None) with the reason printed),
/// never as a partially working accelerator. TENSORHIVE_GPU_STRICT turns the
/// refusal into a hard error for callers whose user demanded the device.
fn load_cuda_gated(share: f32, strict: bool) -> Result<Option<Cuda>> {
    match Cuda::load_with(share) {
        Some(cu) => match cu.require_ready() {
            Ok(()) => Ok(Some(cu)),
            Err(reason) => {
                if strict {
                    Err(anyhow::anyhow!(
                        "CUDA device path rejected (TENSORHIVE_GPU_STRICT): {reason}"
                    ))
                } else {
                    eprintln!(
                        "[gpu] CUDA device kernels unusable — treating device as absent: {reason}"
                    );
                    Ok(None)
                }
            }
        },
        None => Ok(None),
    }
}

impl Gpu {
    /// Bring up the requested accelerator with the default VRAM policy.
    pub fn create(device: Device) -> Result<Option<Gpu>> {
        Self::create_with(device, 0.82)
    }

    /// `vram_share` is the fraction of free device memory the weight cache
    /// may reserve (0.85 leaves ~15% headroom for the display and other apps).
    ///
    /// A CUDA device whose PTX kernel table is incomplete counts as ABSENT
    /// here, never as a partially working accelerator: an explicit
    /// `--device cuda` then falls back to host compute with a printed reason
    /// (or hard-errors under TENSORHIVE_GPU_STRICT), while `--device auto`
    /// falls through to OpenCL. Silent mid-forward fallback is not an option.
    pub fn create_with(device: Device, vram_share: f32) -> Result<Option<Gpu>> {
        let share = vram_share.clamp(0.1, 0.99);
        let strict = crate::envcfg::env_bool("TENSORHIVE_GPU_STRICT", false);
        match device {
            Device::Cpu | Device::Npu => Ok(None),
            // An explicit `--device cuda` is a demand, not a preference:
            // silent CPU fallback on a broken device path is exactly the
            // 3 tok/s surprise this gate exists to prevent. Only an explicit
            // TENSORHIVE_GPU_STRICT=0 downgrades it back to fallback.
            Device::Cuda => {
                let explicit_strict =
                    crate::envcfg::env_bool("TENSORHIVE_GPU_STRICT", true);
                match load_cuda_gated(share, explicit_strict)? {
                    Some(cu) => Ok(Some(Gpu::Cuda(cu))),
                    None => {
                        if explicit_strict {
                            Err(anyhow::anyhow!(
                                "--device cuda requested but no usable CUDA device path \
                                 exists (no driver/runtime, or kernel table incomplete — \
                                 see messages above). Use --device auto for fallback, or \
                                 TENSORHIVE_GPU_STRICT=0 to force CPU tolerance."
                            ))
                        } else {
                            Ok(None)
                        }
                    }
                }
            }
            Device::OpenCl => Ok(OpenCl::load_with(share).map(Gpu::OpenCl)),
            Device::Auto => {
                if let Some(cu) = load_cuda_gated(share, strict)? {
                    Ok(Some(Gpu::Cuda(cu)))
                } else {
                    Ok(OpenCl::load_with(share).map(Gpu::OpenCl))
                }
            }
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Gpu::Cuda(_) => "cuda",
            Gpu::OpenCl(_) => "opencl",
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

    /// Compute output rows `start..start+count` of y = W x on the device.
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
        match self {
            Gpu::Cuda(c) => c.matvec_rows(name, rows, cols, dtype, bytes, x, start, count),
            Gpu::OpenCl(o) => o.matvec_rows(name, rows, cols, dtype, bytes, x, start, count),
        }
    }

    pub fn description(&self) -> String {
        match self {
            Gpu::Cuda(c) => format!(
                "cuda ({} devices, {} MB VRAM, {} tensors resident, {} MB used)",
                c.device_count,
                c.total_mb(),
                c.resident_tensors(),
                c.vram_mb().0
            ),
            Gpu::OpenCl(o) => format!(
                "opencl ({}, {} MB device memory, {} MB used)",
                o.device_name,
                o.total_mb,
                o.vram_mb().0
            ),
        }
    }
}
