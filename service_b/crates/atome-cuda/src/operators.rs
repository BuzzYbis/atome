// SPDX-License-Identifier: MIT

//! Drop-in CUDA trait adapters matching `atome-neutronics`, `atome-depletion`, and
//! `atome-data` interfaces with M8c `batch_size` warp-batching hooks.

use crate::CudaError;
#[cfg(feature = "cuda")]
use std::sync::Arc;

use atome_data::{
    CoreBoundaryInputs, EigenTol, FluxSnapshot, MacroXsField, ThField,
    ThermalHydraulicsModel,
};
use atome_depletion::{BatemanBuilder, DepletionEngine};
use atome_mesh::GeometryEngine;
use atome_neutronics::{
    EigenSolution, MultiGroupOperator, NeutronicsOperator, TransportMode,
};

use crate::GpuRunConfig;

// - structures section                                                               - //

/// CUDA GPU implementation boundary for [`NeutronicsOperator`] (`M8b` `cuSPARSE`/NVRTC backend).
pub struct CudaNeutronicsOperator {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Shared GPU strategy, mixed-precision precond, PTX cache, and M8c `batch_size` config.
    pub config: GpuRunConfig,
    #[cfg(feature = "cuda")]
    runtime: Option<Arc<crate::context::CudaRuntime>>,
    #[cfg(feature = "cuda")]
    kernels: Option<Arc<crate::kernels::GpuKernelLibrary>>,
}

impl std::fmt::Debug for CudaNeutronicsOperator {
    // required functions
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaNeutronicsOperator")
            .field("mode", &self.mode)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Clone for CudaNeutronicsOperator {
    // required functions
    fn clone(&self) -> Self {
        Self {
            mode: self.mode,
            config: self.config.clone(),
            #[cfg(feature = "cuda")]
            runtime: self.runtime.clone(),
            #[cfg(feature = "cuda")]
            kernels: self.kernels.clone(),
        }
    }
}

impl CudaNeutronicsOperator {
    // constructors
    /// Constructs a headless CUDA neutronics operator adapter after validating `config`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` violates M8b/M8c bounds.
    pub fn try_new(mode: TransportMode, config: GpuRunConfig) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            mode,
            config,
            #[cfg(feature = "cuda")]
            runtime: None,
            #[cfg(feature = "cuda")]
            kernels: None,
        })
    }

    /// Constructs a live GPU-bound CUDA neutronics operator (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` violates M8b/M8c bounds.
    #[cfg(feature = "cuda")]
    pub fn with_runtime(
        mode: TransportMode,
        config: GpuRunConfig,
        runtime: Arc<crate::context::CudaRuntime>,
        kernels: Arc<crate::kernels::GpuKernelLibrary>,
    ) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            mode,
            config,
            runtime: Some(runtime),
            kernels: Some(kernels),
        })
    }
}

impl NeutronicsOperator for CudaNeutronicsOperator {
    // required functions
    fn mode(&self) -> TransportMode {
        self.mode
    }

    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, atome_neutronics::NeutronicsError> {
        MultiGroupOperator::assemble(
            self.mode,
            mesh,
            xs,
            atome_neutronics::PrecondKind::BlockJacobi,
        )
    }

    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, atome_neutronics::NeutronicsError> {
        #[cfg(feature = "cuda")]
        if let (Some(rt), Some(lib)) = (&self.runtime, &self.kernels) {
            let gpu = crate::sp3_gpu::GpuSp3Solver::new(rt, lib);
            let (keff, phi, outer_iters, _) =
                gpu.solve_single_eigen_gpu(op, false, tol, None)?;
            return Ok(EigenSolution {
                keff,
                flux: atome_data::FluxVec(phi),
                outer_iters,
                residual: tol.k_tol,
            });
        }
        let _ = (op, tol);
        Err(atome_neutronics::NeutronicsError::InvalidInput(format!(
            "CudaNeutronicsOperator::solve_eigenvalue ({:?}, batch={}) requires CudaNeutronicsOperator::with_runtime on a CUDA host",
            self.config.strategy, self.config.batch_size
        )))
    }

    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, atome_neutronics::NeutronicsError> {
        #[cfg(feature = "cuda")]
        if let (Some(rt), Some(lib)) = (&self.runtime, &self.kernels) {
            let gpu = crate::sp3_gpu::GpuSp3Solver::new(rt, lib);
            let seed = keff_fwd.map(|k| {
                (
                    crate::sp3_gpu::uniform_positive_flux_seed(op.mode, op.total_dof()),
                    k,
                )
            });
            let init = seed.as_ref().map(|(v, k)| (v.as_slice(), *k));
            let (keff, phi, outer_iters, _) =
                gpu.solve_single_eigen_gpu(op, true, tol, init)?;
            return Ok(EigenSolution {
                keff,
                flux: atome_data::FluxVec(phi),
                outer_iters,
                residual: tol.k_tol,
            });
        }
        let _ = (op, keff_fwd, tol);
        Err(atome_neutronics::NeutronicsError::InvalidInput(format!(
            "CudaNeutronicsOperator::solve_adjoint ({:?}, batch={}) requires CudaNeutronicsOperator::with_runtime on a CUDA host",
            self.config.strategy, self.config.batch_size
        )))
    }
}

/// CUDA GPU implementation boundary for batched [`DepletionEngine`] (`CRAM-16` on Blackwell).
pub struct CudaDepletionEngine {
    /// GPU execution configuration (including M8c `batch_size` hook).
    pub config: GpuRunConfig,
    #[cfg(feature = "cuda")]
    runtime: Option<Arc<crate::context::CudaRuntime>>,
    #[cfg(feature = "cuda")]
    kernels: Option<Arc<crate::kernels::GpuKernelLibrary>>,
}

impl std::fmt::Debug for CudaDepletionEngine {
    // required functions
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDepletionEngine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Clone for CudaDepletionEngine {
    // required functions
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            #[cfg(feature = "cuda")]
            runtime: self.runtime.clone(),
            #[cfg(feature = "cuda")]
            kernels: self.kernels.clone(),
        }
    }
}

impl CudaDepletionEngine {
    // constructors
    /// Constructs a headless CUDA depletion engine adapter after validating `config`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` fails validation.
    pub fn try_new(config: GpuRunConfig) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            config,
            #[cfg(feature = "cuda")]
            runtime: None,
            #[cfg(feature = "cuda")]
            kernels: None,
        })
    }

    /// Constructs a live GPU-bound CUDA depletion engine (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` fails validation.
    #[cfg(feature = "cuda")]
    pub fn with_runtime(
        config: GpuRunConfig,
        runtime: Arc<crate::context::CudaRuntime>,
        kernels: Arc<crate::kernels::GpuKernelLibrary>,
    ) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            config,
            runtime: Some(runtime),
            kernels: Some(kernels),
        })
    }
}

impl DepletionEngine for CudaDepletionEngine {
    // required functions
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, atome_depletion::DepletionError> {
        let flux_slice = fluxes.first().map_or(&[][..], |s| s.zone_flux.as_slice());
        #[cfg(feature = "cuda")]
        if let (Some(rt), Some(lib)) = (&self.runtime, &self.kernels) {
            let th = ThField::from_bulk(
                vec![atome_data::Kelvin::new(900.0)],
                vec![atome_data::Kelvin::new(720.0)],
                vec![atome_data::Kelvin::new(720.0)],
                vec![840.0],
                vec![atome_data::Pascal::new(150_000.0)],
                vec![atome_data::KgPerS::new(1.0)],
                vec![atome_data::Kelvin::new(400.0)],
            );
            let (indptr, indices, values) =
                bateman.assemble_csr(0, &th, n_init, flux_slice)?;
            let n_u32 = atome_kernel::cast::usize_to_u32(n_init.len())?;
            let csr = atome_data::CsrMatrixF64 {
                n_rows: n_u32,
                n_cols: n_u32,
                indptr,
                indices,
                values,
            };
            let canonical = atome_depletion::canonicalize_bateman_csr(&csr)?;
            let cu = canonical.to_cusparse_i32()?;
            let eng = crate::cram_gpu::GpuCram16Engine::new(rt, lib);
            let mut res = eng.deplete_batched_shared_csr(
                n_init.len(),
                &cu.row_ptr,
                &cu.col_idx,
                &[&cu.values],
                &[dt_s],
                &[n_init],
                1,
                true,
            )?;
            return res.n_final_zones.pop().ok_or_else(|| {
                atome_depletion::DepletionError::NonConverged(
                    "GPU CRAM-16 returned empty output".to_owned(),
                )
            });
        }
        let _ = (bateman, flux_slice, dt_s, n_init);
        Err(atome_depletion::DepletionError::InvalidInput(format!(
            "CudaDepletionEngine::deplete_zone (batch={}) requires CudaDepletionEngine::with_runtime on a CUDA host",
            self.config.batch_size
        )))
    }
}

/// CUDA GPU implementation boundary for full-core pin-by-pin [`ThermalHydraulicsModel`].
pub struct CudaSubchannelTh {
    /// GPU execution configuration (including M8c `batch_size` hook).
    pub config: GpuRunConfig,
    #[cfg(feature = "cuda")]
    runtime: Option<Arc<crate::context::CudaRuntime>>,
    #[cfg(feature = "cuda")]
    kernels: Option<Arc<crate::kernels::GpuKernelLibrary>>,
}

impl std::fmt::Debug for CudaSubchannelTh {
    // required functions
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaSubchannelTh")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Clone for CudaSubchannelTh {
    // required functions
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            #[cfg(feature = "cuda")]
            runtime: self.runtime.clone(),
            #[cfg(feature = "cuda")]
            kernels: self.kernels.clone(),
        }
    }
}

impl CudaSubchannelTh {
    // constructors
    /// Constructs a headless CUDA subchannel TH adapter after validating `config`.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` fails validation.
    pub fn try_new(config: GpuRunConfig) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            config,
            #[cfg(feature = "cuda")]
            runtime: None,
            #[cfg(feature = "cuda")]
            kernels: None,
        })
    }

    /// Constructs a live GPU-bound CUDA subchannel TH adapter (`--features cuda`).
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] if `config` fails validation.
    #[cfg(feature = "cuda")]
    pub fn with_runtime(
        config: GpuRunConfig,
        runtime: Arc<crate::context::CudaRuntime>,
        kernels: Arc<crate::kernels::GpuKernelLibrary>,
    ) -> Result<Self, CudaError> {
        config.validate()?;
        Ok(Self {
            config,
            runtime: Some(runtime),
            kernels: Some(kernels),
        })
    }

    // functions
    /// Returns a [`crate::subchannel_gpu::GpuSubchannelEngine`] bound to the attached runtime.
    ///
    /// # Errors
    /// Returns [`CudaError::InvalidInput`] when constructed headless without [`Self::with_runtime`].
    #[cfg(feature = "cuda")]
    pub fn engine(
        &self,
    ) -> Result<crate::subchannel_gpu::GpuSubchannelEngine<'_>, CudaError> {
        match (&self.runtime, &self.kernels) {
            (Some(rt), Some(lib)) => {
                Ok(crate::subchannel_gpu::GpuSubchannelEngine::new(rt, lib))
            }
            _ => Err(CudaError::InvalidInput(
                "CudaSubchannelTh requires with_runtime on a CUDA host".to_owned(),
            )),
        }
    }
}

impl ThermalHydraulicsModel for CudaSubchannelTh {
    // required functions
    fn solve_steady(
        &self,
        _power: &[f64],
        _bc: &CoreBoundaryInputs,
    ) -> Result<ThField, atome_data::DataError> {
        Err(atome_data::DataError::InvalidInput(format!(
            "CudaSubchannelTh::solve_steady (batch={}) executes full Tier 2b bundles via GpuSubchannelEngine::solve_homogeneous_batch_steady",
            self.config.batch_size
        )))
    }

    fn step_implicit(
        &self,
        _prev: &ThField,
        _power: &[f64],
        _bc: &CoreBoundaryInputs,
        _dt: f64,
    ) -> Result<ThField, atome_data::DataError> {
        Err(atome_data::DataError::InvalidInput(format!(
            "CudaSubchannelTh::step_implicit (batch={}) awaits M8b transient subchannel kernel",
            self.config.batch_size
        )))
    }
}
