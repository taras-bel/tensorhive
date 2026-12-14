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

impl Gpu {
    /// Bring up the requested accelerator with the default VRAM policy.
    pub fn create(device: Device) -> Option<Gpu> {
        Self::create_with(device, 0.82)
    }

    /// `vram_share` is the fraction of free device memory the weight cache
    /// may reserve (0.85 leaves ~15% headroom for the display and other apps).
    pub fn create_with(device: Device, vram_share: f32) -> Option<Gpu> {
        let share = vram_share.clamp(0.1, 0.99);
        match device {
            Device::Cpu | Device::Npu => None,
            Device::Cuda => Cuda::load_with(share).map(Gpu::Cuda),
            Device::OpenCl => OpenCl::load_with(share).map(Gpu::OpenCl),
            Device::Auto => Cuda::load_with(share)
                .map(Gpu::Cuda)
                .or_else(|| OpenCl::load_with(share).map(Gpu::OpenCl)),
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
