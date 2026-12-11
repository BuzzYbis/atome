//! Isolated Blackwell RTX / `cudarc` GPU backend crate for Atome (`M8b`/`M8c`).
//!
//! All CUDA driver / NVRTC / `cuSPARSE` / `cuBLAS` dependencies live strictly in this crate and
//! behind `--features cuda`, leaving default macOS builds 100% pure Rust and Creusot/Kani-safe.

use std::path::PathBuf;

use atome_data::{GpuBufferLayout, SolverErr};

pub mod context;
pub mod nvrtc_cache;
pub mod operators;

#[cfg(feature = "cuda")]
pub use context::CudaRuntime;
pub use context::{GpuArch, GpuDeviceInfo};
pub use nvrtc_cache::PtxDiskCache;
pub use operators::{CudaDepletionEngine, CudaNeutronicsOperator, CudaSubchannelTh};

/// Maximum VRAM budget `[bytes]` allowed for single-core M8b full-core 33-group execution (`6 GiB`).
pub const MAX_M8B_VRAM_BYTES: usize = 6 * 1024 * 1024 * 1024;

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
    /// Validates replica batching bounds and Krylov workspace parameters.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `batch_size` or `gmres_restart` is out of range.
    pub fn validate(&self) -> Result<(), SolverErr> {
        if self.batch_size == 0 || self.batch_size > GpuBufferLayout::MAX_BATCH_SIZE {
            return Err(SolverErr::InvalidInput(format!(
                "GpuRunConfig batch_size={} must be in 1..={}",
                self.batch_size,
                GpuBufferLayout::MAX_BATCH_SIZE
            )));
        }
        if self.gmres_restart == 0 || self.gmres_restart > 16 {
            return Err(SolverErr::InvalidInput(format!(
                "GpuRunConfig gmres_restart={} must be in 1..=16 to stay under VRAM ceiling",
                self.gmres_restart
            )));
        }
        Ok(())
    }
}

/// Estimates working-set VRAM `[bytes]` for multi-group flux + Krylov basis + operator matrices + TH
/// buffers under the chosen [`GpuNeutronicsStrategy`].
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on integer overflow or invalid configuration.
pub fn estimate_core_vram_bytes(
    layout: &GpuBufferLayout,
    nnz_blocks_per_group: usize,
    cfg: &GpuRunConfig,
) -> Result<usize, SolverErr> {
    cfg.validate()?;
    let flux_bytes = layout.vram_bytes_f64()?;
    let krylov_vecs = cfg.gmres_restart.saturating_add(4);
    let basis_bytes = flux_bytes
        .checked_mul(krylov_vecs)
        .ok_or_else(|| SolverErr::InvalidInput("GPU Krylov basis VRAM overflow".to_owned()))?;
    let single_group_bsr_bytes = nnz_blocks_per_group
        .checked_mul(4 * std::mem::size_of::<f64>() + std::mem::size_of::<i32>())
        .ok_or_else(|| SolverErr::InvalidInput("GPU BSR matrix VRAM overflow".to_owned()))?;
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
        .ok_or_else(|| SolverErr::InvalidInput("GPU total VRAM estimate overflow".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::ThermalHydraulicsModel;
    use atome_depletion::DepletionEngine;
    use atome_neutronics::{NeutronicsOperator, TransportMode};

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
        let dir = std::env::temp_dir().join(format!("atome_cuda_ptx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = PtxDiskCache::new(&dir);
        let k_src = "extern \"C\" __global__ void sp3_axpy(double *y) { y[0] = 1.0; }";
        let bw = GpuArch::BLACKWELL_RTX;
        let ada = GpuArch { major: 8, minor: 9 };
        let opts_bw = PtxDiskCache::nvrtc_options(bw, &[]);
        let opts_f32 = PtxDiskCache::nvrtc_options(bw, &["-DATOME_PRECOND_F32=1".to_owned()]);
        assert_eq!(opts_bw, vec![bw.nvrtc_arch_flag()]);
        // Architecture, options and source each change the key.
        let key = PtxDiskCache::cache_key(bw, &opts_bw, k_src);
        assert_ne!(
            key,
            PtxDiskCache::cache_key(ada, &PtxDiskCache::nvrtc_options(ada, &[]), k_src)
        );
        assert_ne!(key, PtxDiskCache::cache_key(bw, &opts_f32, k_src));
        assert_ne!(key, PtxDiskCache::cache_key(bw, &opts_bw, "/* edited */"));
        // Option boundaries are unambiguous ("ab" + "c" differs from "a" + "bc").
        let split1 = ["ab".to_owned(), "c".to_owned()];
        let split2 = ["a".to_owned(), "bc".to_owned()];
        assert_ne!(
            PtxDiskCache::cache_key(bw, &split1, k_src),
            PtxDiskCache::cache_key(bw, &split2, k_src)
        );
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
        // A variant compiled with other options is a separate entry.
        assert_eq!(
            cache.load_cached(bw, "sp3_axpy", &opts_f32, k_src).unwrap(),
            None
        );
        // No temporary file is left behind by the atomic store.
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .path()
                    .to_string_lossy()
                    .contains(".tmp")
            })
            .count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trait_boundaries_and_33g_220k_vram_budget_under_6gib() {
        let cfg = GpuRunConfig::default();
        let neut: Box<dyn NeutronicsOperator> = Box::new(
            CudaNeutronicsOperator::try_new(TransportMode::TransportSp3, cfg.clone()).unwrap(),
        );
        let depl: Box<dyn DepletionEngine> =
            Box::new(CudaDepletionEngine::try_new(cfg.clone()).unwrap());
        let th: Box<dyn ThermalHydraulicsModel> =
            Box::new(CudaSubchannelTh::try_new(cfg.clone()).unwrap());
        let _ = (neut.mode(), &depl, &th);

        // 33 groups * 220,560 Tri(1) cells * 2 SP3 moments; ~6 faces/cell => ~7 * 220,560 nonzeros/group
        let layout = GpuBufferLayout::single_core(33, 220_560, 2).unwrap();
        let vram = estimate_core_vram_bytes(&layout, 7 * 220_560, &cfg).unwrap();
        assert!(
            vram < MAX_M8B_VRAM_BYTES,
            "single-group 33G VRAM estimate {vram} exceeds 6 GiB limit"
        );
    }
}
