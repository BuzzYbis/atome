// SPDX-License-Identifier: MIT

//! GPU VRAM, driver/CUDA provenance, GDDR7 bandwidth, NVML energy, and oracle parity
//! instrumentation populating the 18-column `run_meta.csv` contract (`M8b`/`M10` Feat 4).

use atome_viz::telemetry::RunMetadataRow;

// - structures section                                                               - //

/// Populated GPU hardware & parity telemetry attached to `RunMetadataRow`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuTelemetrySample {
    /// Hardware device name (e.g. `"NVIDIA RTX PRO 6000 Blackwell"`).
    pub gpu_model: String,
    /// Active compute backend string (`"CUDA (cudarc + cuSPARSE)"`).
    pub compute_backend: String,
    /// Dynamically queried compute capability tag (`"sm_120"`).
    pub gpu_arch: String,
    /// Host NVIDIA driver version string.
    pub driver_version: String,
    /// Active CUDA driver/runtime toolkit version string.
    pub cuda_version: String,
    /// ECC memory enabled status.
    pub ecc_enabled: bool,
    /// Peak resident VRAM `[MiB]`.
    pub peak_vram_mib: f64,
    /// On-device kernel memory throughput `[GB/s]`, or `None` when not instrumented on device.
    pub kernel_mem_bw_gbps: Option<f64>,
    /// GPU board energy consumed over the solve window `[J]`.
    pub energy_joules: Option<f64>,
    /// Optional GPU-vs-CPU `|k_gpu - k_cpu|` `[pcm]` if checked.
    pub oracle_dk_eff_pcm: Option<f64>,
    /// Optional GPU-vs-CPU max pin power relative error if checked.
    pub oracle_pin_rel_err: Option<f64>,
    /// Total host-device `PCIe` transfer volume `[MiB]`.
    pub pcie_xfer_mib: f64,
    /// Host-device `PCIe` transfer rate over the solve window `[GB/s]`.
    pub pcie_bw_gbps: f64,
}

// - functions section                                                                - //

/// Applies captured [`GpuTelemetrySample`] fields onto an existing 20-column [`RunMetadataRow`].
pub fn apply_gpu_telemetry_to_metadata(
    row: &mut RunMetadataRow,
    sample: &GpuTelemetrySample,
) {
    row.gpu_model.clone_from(&sample.gpu_model);
    row.compute_backend.clone_from(&sample.compute_backend);
    row.gpu_arch = Some(sample.gpu_arch.clone());
    row.driver_version = Some(sample.driver_version.clone());
    row.cuda_version = Some(sample.cuda_version.clone());
    row.ecc_enabled = Some(sample.ecc_enabled);
    row.peak_vram_mib = Some(sample.peak_vram_mib);
    row.kernel_mem_bw_gbps = sample.kernel_mem_bw_gbps;
    row.energy_joules = sample.energy_joules;
    row.oracle_dk_eff_pcm = sample.oracle_dk_eff_pcm;
    row.oracle_pin_rel_err = sample.oracle_pin_rel_err;
    row.pcie_xfer_mib = Some(sample.pcie_xfer_mib);
    row.pcie_bw_gbps = Some(sample.pcie_bw_gbps);
}

/// Samples NVIDIA GPU driver version and board power `[W]` via `nvidia-smi` when available.
#[cfg(feature = "cuda")]
#[must_use]
pub fn query_nvidia_smi_driver_and_power(
    ordinal: usize,
) -> (Option<String>, Option<f64>) {
    let idx_str = ordinal.to_string();
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &idx_str,
            "--query-gpu=driver_version,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut parts = text.trim().split(',');
    let drv = parts
        .next()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let pwr = parts
        .next()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0);
    (drv, pwr)
}

// - structures section                                                               - //

/// Live GPU memory high-water mark, NVML power integration, and bandwidth tracker (`--features cuda`).
#[cfg(feature = "cuda")]
pub struct GpuTelemetryTracker<'a> {
    rt: &'a crate::context::CudaRuntime,
    start: std::time::Instant,
    power_start_w: Option<f64>,
    peak_used_bytes: usize,
    total_bytes_moved: usize,
    kernel_device_bytes: usize,
    kernel_ns: u64,
}

#[cfg(feature = "cuda")]
impl<'a> GpuTelemetryTracker<'a> {
    // constructors
    /// Starts tracking GPU VRAM allocation and power consumption from `rt`.
    #[must_use]
    pub fn start(rt: &'a crate::context::CudaRuntime) -> Self {
        let (_, power_start_w) = query_nvidia_smi_driver_and_power(rt.info.ordinal);
        let mut tracker = Self {
            rt,
            start: std::time::Instant::now(),
            power_start_w,
            peak_used_bytes: 0,
            total_bytes_moved: 0,
            kernel_device_bytes: 0,
            kernel_ns: 0,
        };
        tracker.sample_vram();
        tracker
    }

    // functions
    /// Records the current allocated device memory high-water mark and adds `PCIe` transferred bytes.
    pub fn record_bytes_and_vram(&mut self, bytes_moved: usize) {
        self.total_bytes_moved = self.total_bytes_moved.saturating_add(bytes_moved);
        self.sample_vram();
    }

    /// Accumulates on-device kernel memory traffic `[bytes]` and elapsed kernel time `[ns]`.
    pub fn record_kernel_traffic(&mut self, device_bytes: usize, kernel_ns: u64) {
        if device_bytes > 0 && kernel_ns > 0 {
            self.kernel_device_bytes =
                self.kernel_device_bytes.saturating_add(device_bytes);
            self.kernel_ns = self.kernel_ns.saturating_add(kernel_ns);
        }
        self.sample_vram();
    }

    /// Samples current `mem_get_info` used VRAM `[bytes]` and updates high-water peak.
    pub fn sample_vram(&mut self) {
        if let Ok((free, total)) = self.rt.context().mem_get_info() {
            let used = total.saturating_sub(free);
            if used > self.peak_used_bytes {
                self.peak_used_bytes = used;
            }
        }
    }

    /// Finalizes the [`GpuTelemetrySample`] with measured wall time, PCIe/kernel BW, and NVML energy.
    #[must_use]
    pub fn finish(
        mut self,
        oracle_dk_eff_pcm: Option<f64>,
        oracle_pin_rel_err: Option<f64>,
    ) -> GpuTelemetrySample {
        self.sample_vram();
        let secs = self.start.elapsed().as_secs_f64().max(1.0e-6);
        let (_, power_end_w) = query_nvidia_smi_driver_and_power(self.rt.info.ordinal);
        let energy_joules = match (self.power_start_w, power_end_w) {
            (Some(p0), Some(p1)) => Some(f64::midpoint(p0, p1) * secs),
            (Some(p), None) | (None, Some(p)) => Some(p * secs),
            (None, None) => None,
        };
        let peak_vram_mib =
            atome_kernel::cast::usize_to_f64(self.peak_used_bytes) / (1024.0 * 1024.0);
        let pcie_xfer_mib =
            atome_kernel::cast::usize_to_f64(self.total_bytes_moved) / (1024.0 * 1024.0);
        let pcie_bw_gbps =
            atome_kernel::cast::usize_to_f64(self.total_bytes_moved) / (secs * 1.0e9);
        // `bytes / ns` equals `GB/s` directly (10^9 B/s).
        let kernel_mem_bw_gbps = (self.kernel_device_bytes > 0 && self.kernel_ns > 0)
            .then(|| {
                atome_kernel::cast::usize_to_f64(self.kernel_device_bytes)
                    / (atome_kernel::cast::u64_to_f64(self.kernel_ns))
            });
        GpuTelemetrySample {
            gpu_model: self.rt.info.name.clone(),
            compute_backend: "CUDA (cudarc + cuSPARSE + NVRTC)".to_owned(),
            gpu_arch: self.rt.info.arch.sm_tag(),
            driver_version: self.rt.info.driver_version.clone(),
            cuda_version: self.rt.info.cuda_version.clone(),
            ecc_enabled: self.rt.info.ecc_enabled,
            peak_vram_mib,
            kernel_mem_bw_gbps,
            energy_joules,
            oracle_dk_eff_pcm,
            oracle_pin_rel_err,
            pcie_xfer_mib,
            pcie_bw_gbps,
        }
    }
}
