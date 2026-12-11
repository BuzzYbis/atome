//! Drop-in CUDA trait adapters matching `atome-neutronics`, `atome-depletion`, and
//! `atome-data` interfaces with M8c `batch_size` warp-batching hooks.

use atome_data::{
    CoreBoundaryInputs, EigenTol, FluxSnapshot, MacroXsField, SolverErr, ThField,
    ThermalHydraulicsModel,
};
use atome_depletion::{BatemanBuilder, DepletionEngine};
use atome_mesh::GeometryEngine;
use atome_neutronics::{EigenSolution, MultiGroupOperator, NeutronicsOperator, TransportMode};

use crate::GpuRunConfig;

/// CUDA GPU implementation boundary for [`NeutronicsOperator`] (`M8b` `cuSPARSE`/NVRTC backend).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaNeutronicsOperator {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Shared GPU strategy, mixed-precision precond, PTX cache, and M8c `batch_size` config.
    pub config: GpuRunConfig,
}

impl CudaNeutronicsOperator {
    /// Constructs a CUDA neutronics operator scaffold after validating `config`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `config` violates M8b/M8c bounds.
    pub fn try_new(mode: TransportMode, config: GpuRunConfig) -> Result<Self, SolverErr> {
        config.validate()?;
        Ok(Self { mode, config })
    }
}

impl NeutronicsOperator for CudaNeutronicsOperator {
    fn mode(&self) -> TransportMode {
        self.mode
    }

    fn assemble_system(
        &self,
        _mesh: &dyn GeometryEngine,
        _xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaNeutronicsOperator::assemble_system ({:?}, batch={}) awaits M8b CUDA device kernel execution",
            self.config.strategy, self.config.batch_size
        )))
    }

    fn solve_eigenvalue(
        &self,
        _op: &MultiGroupOperator,
        _tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaNeutronicsOperator::solve_eigenvalue ({:?}, batch={}) awaits M8b CUDA device kernel execution",
            self.config.strategy, self.config.batch_size
        )))
    }

    fn solve_adjoint(
        &self,
        _op: &MultiGroupOperator,
        _keff_fwd: Option<f64>,
        _tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaNeutronicsOperator::solve_adjoint ({:?}, batch={}) awaits M8b CUDA device kernel execution",
            self.config.strategy, self.config.batch_size
        )))
    }
}

/// CUDA GPU implementation boundary for batched [`DepletionEngine`] (`CRAM-16` on Blackwell).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDepletionEngine {
    /// GPU execution configuration (including M8c `batch_size` hook).
    pub config: GpuRunConfig,
}

impl CudaDepletionEngine {
    /// Constructs a CUDA depletion engine scaffold after validating `config`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `config` fails validation.
    pub fn try_new(config: GpuRunConfig) -> Result<Self, SolverErr> {
        config.validate()?;
        Ok(Self { config })
    }
}

impl DepletionEngine for CudaDepletionEngine {
    fn deplete_zone(
        &self,
        _bateman: &dyn BatemanBuilder,
        _fluxes: &[FluxSnapshot],
        _dt_s: f64,
        _n_init: &[f64],
    ) -> Result<Vec<f64>, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaDepletionEngine::deplete_zone (batch={}) awaits M8b batched CUDA CRAM-16 kernel",
            self.config.batch_size
        )))
    }
}

/// CUDA GPU implementation boundary for full-core pin-by-pin [`ThermalHydraulicsModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaSubchannelTh {
    /// GPU execution configuration (including M8c `batch_size` hook).
    pub config: GpuRunConfig,
}

impl CudaSubchannelTh {
    /// Constructs a CUDA subchannel TH scaffold after validating `config`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `config` fails validation.
    pub fn try_new(config: GpuRunConfig) -> Result<Self, SolverErr> {
        config.validate()?;
        Ok(Self { config })
    }
}

impl ThermalHydraulicsModel for CudaSubchannelTh {
    fn solve_steady(&self, _power: &[f64], _bc: &CoreBoundaryInputs) -> Result<ThField, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaSubchannelTh::solve_steady (batch={}) awaits M8a/M8b GPU subchannel TH kernel",
            self.config.batch_size
        )))
    }

    fn step_implicit(
        &self,
        _prev: &ThField,
        _power: &[f64],
        _bc: &CoreBoundaryInputs,
        _dt: f64,
    ) -> Result<ThField, SolverErr> {
        Err(SolverErr::InvalidInput(format!(
            "CudaSubchannelTh::step_implicit (batch={}) awaits M8a/M8b GPU subchannel TH kernel",
            self.config.batch_size
        )))
    }
}
