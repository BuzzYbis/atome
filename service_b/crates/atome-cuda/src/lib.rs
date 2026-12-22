// SPDX-License-Identifier: MIT

//! Isolated Blackwell RTX / `cudarc` GPU backend crate for Atome (`M8b`/`M8c`).
//!
//! All CUDA driver / NVRTC / `cuSPARSE` / `cuBLAS` dependencies live strictly in this crate and
//! behind `--features cuda`, leaving default macOS builds 100% pure Rust and Creusot/Kani-safe.

use std::path::PathBuf;

use atome_data::GpuBufferLayout;

pub mod atg_gpu;
pub mod context;
pub mod cram_gpu;
pub mod error;
pub mod gpu_bench;
pub mod kernels;
pub mod launch;
pub mod nvrtc_cache;
pub mod operators;
pub mod oracle_verify;
pub mod sp3_gpu;
pub mod subchannel_gpu;
pub mod telemetry;

pub use error::{CudaError, Result as CudaResult};

#[cfg(feature = "cuda")]
pub use atg_gpu::GpuAtgInt8Engine;
pub use atg_gpu::{
    AtgGemmCert, AtgGemmMode, AtgInt8BenchRow, build_deterministic_gemm_inputs,
    format_atg_int8_csv, write_atg_int8_csv,
};
#[cfg(feature = "cuda")]
pub use context::CudaRuntime;
pub use context::{GpuArch, GpuDeviceInfo};
#[cfg(feature = "cuda")]
pub use cram_gpu::GpuCram16Engine;
pub use cram_gpu::{
    GpuCramBatchResult, MAX_CRAM_WORKSPACE_BYTES, MAX_CRAM_ZONES_PER_CHUNK,
    cram_chunk_zones,
};
pub use gpu_bench::{
    GpuBenchCompareRow, GpuCmfdStageProfile, GpuKernelBenchRow, GpuPeakSpec,
    GpuStageBreakdownRow, PrecondAblationRow, TimingStats, compare_bench_rows,
    compute_timing_stats, format_gpu_bench_summary, format_precond_ablation_summary,
    lookup_known_peak_bw_gbps, read_micro_bench_csv, stage_rows_from_spx33g,
    write_micro_bench_csv, write_precond_ablation_csv, write_stage_breakdown_csv,
};
#[cfg(feature = "cuda")]
pub use gpu_bench::{query_device_peak_spec, sample_used_vram_mib, time_cuda_events};
#[cfg(feature = "cuda")]
pub use kernels::GpuKernelLibrary;
pub use kernels::{
    ATG_INT8_KERNEL_SRC, CMFD_RESIDENT_KERNEL_SRC, CRAM16_BATCHED_KERNEL_SRC,
    SP3_BSR_KERNEL_SRC, SUBCHANNEL_TH_KERNEL_SRC, checked_grid_1d,
    is_nvrtc_header_free_clean, validate_embedded_kernels_metadata,
};
pub use launch::{
    BlockRule, GridRule, KERNEL_SIGS, KernelSig, ParamKind, kernel_sig,
    parse_cu_signatures,
};
pub use nvrtc_cache::PtxDiskCache;
pub use operators::{CudaDepletionEngine, CudaNeutronicsOperator, CudaSubchannelTh};
pub use oracle_verify::GpuOracleParityReport;
#[cfg(feature = "cuda")]
pub use oracle_verify::{OracleSpxCtx, verify_gpu_against_cpu_oracle};
pub use sp3_gpu::{
    DedupScatterTable, GpuEigenAndAdjointOut, MAX_DEDUP_SCATTER_BYTES, PrecondPrecision,
    bsr_fits_all_groups_resident, bsr_fits_all_groups_resident_with_precond,
    build_diag_inv_f32, canonicalize_flux_sign, deduplicate_flat_scatter,
    deduplicate_state_scatter, uniform_positive_flux_seed,
};
#[cfg(feature = "cuda")]
pub use sp3_gpu::{
    GpuBatchedResidentCmfd, GpuCmfdSweeper, GpuCoarseEigen, GpuCoarseEigenStats,
    GpuResidentCmfd, GpuSp3SessionCache, GpuSp3Solver, GpuSpaceTimeLinear, GpuWielandt,
    GpuWielandtStats, ResidentGpuStats, SharedResidentGeom, gpu_compact_sp3_enabled,
    gpu_device_coarse_enabled, gpu_shared_base_enabled, gpu_wielandt_enabled,
};
#[cfg(feature = "cuda")]
pub use subchannel_gpu::GpuSubchannelEngine;
pub use subchannel_gpu::{
    GpuSubchannelBatchOut, GpuSubchannelBatchSummaryOut, estimate_tier2b_th_vram_bytes,
};
#[cfg(feature = "cuda")]
pub use telemetry::GpuTelemetryTracker;
pub use telemetry::{GpuTelemetrySample, apply_gpu_telemetry_to_metadata};

// - constants section                                                                - //

/// Maximum VRAM budget `[bytes]` allowed for single-core full-core 33-group execution (`6 GiB`).
pub const DEFAULT_GPU_VRAM_CAP_BYTES: usize = 6 * 1024 * 1024 * 1024;

// - enumerations section                                                             - //

/// Locked M8b GPU within-group neutronics storage and solver architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuNeutronicsStrategy {
    /// Primary M8b baseline: stream 1 group at a time using a reusable `i32` BSR buffer + `f32`
    /// within-group preconditioner + lean Krylov + `1G`/`2G` CMFD acceleration.
    SingleGroupReusableBsrSp3Cmfd,
    /// Matrix-free face-based `SP3` `SpMV` reading cell cross sections directly from GPU `SoA` buffers.
    MatrixFreeFaceSp3Cmfd,
    /// Level 2 Trigonal-Z NEM response-matrix / `D_hat` outer sweep with `1G`/`2G` CMFD.
    TrigonalNemOuterCmfd,
}

// - structures section                                                               - //

/// Runtime GPU execution parameters carrying the M8c `batch_size` warp-batching stride hook.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuRunConfig {
    /// Neutronics GPU memory & operator strategy.
    pub strategy: GpuNeutronicsStrategy,
    /// Simultaneous core replica count (`1` for M8b single-core, `B <= 64` for M8c BEPU/sweeps).
    pub batch_size: usize,
    /// Store/apply within-group preconditioner in FP32 while keeping outer vectors in strict FP64.
    pub precond_f32: bool,
    /// Lean restarted GMRES basis depth (or `BiCGSTAB` workspace bound).
    pub gmres_restart: usize,
    /// Optional persistent directory for SHA-256-keyed NVRTC `.ptx` artifacts.
    pub ptx_cache_dir: Option<PathBuf>,
}

impl Default for GpuRunConfig {
    // required functions
    fn default() -> Self {
        Self {
            strategy: GpuNeutronicsStrategy::SingleGroupReusableBsrSp3Cmfd,
            batch_size: 1,
            precond_f32: true,
            gmres_restart: 10,
            ptx_cache_dir: None,
        }
    }
}

impl GpuRunConfig {
    // functions
    /// Validates replica batching bounds and Krylov workspace parameters.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `batch_size` or `gmres_restart` is out of range.
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.batch_size == 0 || self.batch_size > GpuBufferLayout::MAX_BATCH_SIZE {
            return Err(CudaError::InvalidInput(format!(
                "GpuRunConfig batch_size={} must be in 1..={}",
                self.batch_size,
                GpuBufferLayout::MAX_BATCH_SIZE
            )));
        }
        if self.gmres_restart == 0 || self.gmres_restart > 16 {
            return Err(CudaError::InvalidInput(format!(
                "GpuRunConfig gmres_restart={} must be in 1..=16 to stay under VRAM ceiling",
                self.gmres_restart
            )));
        }
        Ok(())
    }
}

// - functions section                                                                - //

/// Estimates working-set VRAM `[bytes]` for multi-group flux + Krylov basis + operator matrices
/// under the chosen [`GpuNeutronicsStrategy`].
///
/// # Errors
/// Returns [`CudaError::InvalidInput`] on integer overflow or invalid configuration.
pub fn estimate_core_vram_bytes(
    layout: &GpuBufferLayout,
    nnz_blocks_per_group: usize,
    cfg: &GpuRunConfig,
) -> Result<usize, CudaError> {
    cfg.validate()?;
    let flux_bytes = layout.vram_bytes_f64()?;
    let krylov_vecs = cfg.gmres_restart.saturating_add(4);
    let basis_bytes = flux_bytes.checked_mul(krylov_vecs).ok_or_else(|| {
        CudaError::InvalidInput("GPU Krylov basis VRAM overflow".to_owned())
    })?;
    let single_group_bsr_bytes = nnz_blocks_per_group
        .checked_mul(4 * std::mem::size_of::<f64>() + std::mem::size_of::<i32>())
        .ok_or_else(|| {
            CudaError::InvalidInput("GPU BSR matrix VRAM overflow".to_owned())
        })?;
    let matrix_bytes = match cfg.strategy {
        GpuNeutronicsStrategy::SingleGroupReusableBsrSp3Cmfd => single_group_bsr_bytes,
        GpuNeutronicsStrategy::MatrixFreeFaceSp3Cmfd => layout
            .n_groups
            .saturating_mul(layout.n_cells)
            .saturating_mul(6 * std::mem::size_of::<f64>()),
        GpuNeutronicsStrategy::TrigonalNemOuterCmfd => {
            single_group_bsr_bytes.saturating_add(layout.n_cells.saturating_mul(160))
        }
    };
    let precond_bytes = if cfg.precond_f32 {
        single_group_bsr_bytes / 2
    } else {
        single_group_bsr_bytes
    };
    flux_bytes
        .checked_add(basis_bytes)
        .and_then(|v| v.checked_add(matrix_bytes))
        .and_then(|v| v.checked_add(precond_bytes))
        .ok_or_else(|| {
            CudaError::InvalidInput("GPU total VRAM estimate overflow".to_owned())
        })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, feature = "cuda"))]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::ThermalHydraulicsModel;
    use atome_depletion::DepletionEngine;
    use atome_neutronics::{NeutronicsOperator, TransportMode};
    use atome_viz::telemetry::{RunMetadataRow, write_run_metadata_csv};

    #[test]
    fn blackwell_rtx_sm120_arch_and_ecc_warning_work() {
        let arch = GpuArch::BLACKWELL_RTX;
        assert_eq!(arch.sm_tag(), "sm_120");
        assert_eq!(arch.nvrtc_arch_flag(), "--gpu-architecture=compute_120");
        assert!(arch.is_blackwell_rtx());

        let mut info = GpuDeviceInfo {
            ordinal: 0,
            name: "NVIDIA RTX PRO 6000 Blackwell".to_owned(),
            arch,
            ecc_enabled: true,
            driver_version: "575.51".to_owned(),
            cuda_version: "13.4".to_owned(),
            total_vram_bytes: 96 * 1024 * 1024 * 1024,
        };
        assert!(info.ecc_warning().is_none());
        info.ecc_enabled = false;
        assert!(info.ecc_warning().unwrap().contains("ECC is DISABLED"));
    }

    #[test]
    fn ptx_disk_cache_roundtrip_and_key_sensitivity() {
        let dir = std::env::temp_dir()
            .join(format!("atome_cuda_ptx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = PtxDiskCache::new(&dir);
        let k_src = "extern \"C\" __global__ void sp3_axpy(double *y) { y[0] = 1.0; }";
        let bw = GpuArch::BLACKWELL_RTX;
        let ada = GpuArch { major: 8, minor: 9 };
        let opts_bw = PtxDiskCache::nvrtc_options(bw, &[]);
        let opts_f32 =
            PtxDiskCache::nvrtc_options(bw, &["-DATOME_PRECOND_F32=1".to_owned()]);
        assert_eq!(
            opts_bw,
            vec![bw.nvrtc_arch_flag(), "--std=c++20".to_owned()]
        );
        let key = PtxDiskCache::cache_key(bw, &opts_bw, k_src);
        assert_ne!(
            key,
            PtxDiskCache::cache_key(ada, &PtxDiskCache::nvrtc_options(ada, &[]), k_src)
        );
        assert_ne!(key, PtxDiskCache::cache_key(bw, &opts_f32, k_src));
        assert_ne!(key, PtxDiskCache::cache_key(bw, &opts_bw, "/* edited */"));
        assert_eq!(
            cache.load_cached(bw, "sp3_axpy", &opts_bw, k_src).unwrap(),
            None
        );
        let written = cache
            .store_cached(bw, "sp3_axpy", &opts_bw, k_src, ".version 8.7\n")
            .unwrap();
        assert!(written.exists());
        assert_eq!(
            cache
                .load_cached(bw, "sp3_axpy", &opts_bw, k_src)
                .unwrap()
                .as_deref(),
            Some(".version 8.7\n")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trait_boundaries_and_33g_220k_vram_budget_under_6gib() {
        let cfg = GpuRunConfig::default();
        let neut: Box<dyn NeutronicsOperator> = Box::new(
            CudaNeutronicsOperator::try_new(TransportMode::TransportSp3, cfg.clone())
                .unwrap(),
        );
        let depl: Box<dyn DepletionEngine> =
            Box::new(CudaDepletionEngine::try_new(cfg.clone()).unwrap());
        let th: Box<dyn ThermalHydraulicsModel> =
            Box::new(CudaSubchannelTh::try_new(cfg.clone()).unwrap());
        let _ = (neut.mode(), &depl, &th);

        let layout = GpuBufferLayout::single_core(33, 220_560, 2).unwrap();
        let neut_vram = estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap();
        let th_vram = estimate_tier2b_th_vram_bytes(358, 225, 40, 28).unwrap();
        let total_vram = neut_vram + th_vram + MAX_CRAM_WORKSPACE_BYTES;
        assert!(
            total_vram < DEFAULT_GPU_VRAM_CAP_BYTES,
            "full Tier 2b total VRAM estimate {total_vram} exceeds 6 GiB limit"
        );
    }

    #[test]
    fn embedded_cu_kernels_cram_chunks_and_20col_telemetry_work() {
        assert!(validate_embedded_kernels_metadata());
        assert!(!is_nvrtc_header_free_clean("double x = NAN;"));
        assert!(!is_nvrtc_header_free_clean("double x = std::sqrt(1.0);"));
        assert!(is_nvrtc_header_free_clean(
            "// NAN in comment\ndouble x = 0.0;"
        ));
        assert!(is_nvrtc_header_free_clean("double my_NAN_val = 0.0;"));
        assert_eq!(cram_chunk_zones(16, 64).unwrap(), 64);
        assert_eq!(
            cram_chunk_zones(16, 10_000).unwrap(),
            MAX_CRAM_ZONES_PER_CHUNK
        );
        let c300 = cram_chunk_zones(300, 5_000).unwrap();
        assert!(c300 > 0 && c300 * 300 * 300 * 16 <= MAX_CRAM_WORKSPACE_BYTES);

        let mut row = RunMetadataRow {
            sim_name: "m8b_bench".to_owned(),
            platform: "Linux x86_64".to_owned(),
            cpu_model: "AMD EPYC".to_owned(),
            cpu_cores: 16,
            ram_gib: 64.0,
            gpu_model: "None".to_owned(),
            compute_backend: "CPU".to_owned(),
            build_profile: "release".to_owned(),
            wall_time_ms: 420.5,
            gpu_arch: None,
            driver_version: None,
            cuda_version: None,
            ecc_enabled: None,
            peak_vram_mib: None,
            kernel_mem_bw_gbps: None,
            energy_joules: None,
            oracle_dk_eff_pcm: None,
            oracle_pin_rel_err: None,
            pcie_xfer_mib: None,
            pcie_bw_gbps: None,
        };
        apply_gpu_telemetry_to_metadata(
            &mut row,
            &GpuTelemetrySample {
                gpu_model: "NVIDIA RTX 5090".to_owned(),
                compute_backend: "CUDA (cudarc + cuSPARSE + NVRTC)".to_owned(),
                gpu_arch: "sm_120".to_owned(),
                driver_version: "575.51".to_owned(),
                cuda_version: "13.4".to_owned(),
                ecc_enabled: true,
                peak_vram_mib: 2450.25,
                kernel_mem_bw_gbps: Some(1120.4),
                energy_joules: Some(125.0),
                oracle_dk_eff_pcm: Some(1.2e-11),
                oracle_pin_rel_err: Some(3.4e-15),
                pcie_xfer_mib: 12.5,
                pcie_bw_gbps: 0.42,
            },
        );
        let csv_path = std::env::temp_dir()
            .join(format!("atome_cuda_meta_{}.csv", std::process::id()));
        write_run_metadata_csv(&csv_path, &row).expect("write 20-col run_meta");
        let text = std::fs::read_to_string(&csv_path).expect("read");
        assert!(
            text.contains("kernel_mem_bw_gbps")
                && text.contains("pcie_xfer_mib,pcie_bw_gbps")
                && text.contains(",1120.40,125.00,")
                && text.contains(",12.50,0.420")
        );
        let _ = std::fs::remove_file(&csv_path);
    }
}
