// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-cuda`.

use atome_data::DataError;
use atome_depletion::DepletionError;
use atome_io::IoError;
use atome_kernel::SolverErr;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use atome_viz::VizError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for CUDA backend, NVRTC cache, and oracle routines.
pub type Result<T> = std::result::Result<T, CudaError>;

/// Crate-qualified result alias for downstream callers.
pub type CudaResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-cuda` device orchestration, kernels, and parity checks.
#[derive(Debug, Error)]
pub enum CudaError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Failure originating from `atome-data`.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Failure originating from `atome-io`.
    #[error(transparent)]
    Io(#[from] IoError),
    /// Failure originating from `atome-mesh`.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// Failure originating from `atome-neutronics`.
    #[error(transparent)]
    Neutronics(#[from] NeutronicsError),
    /// Failure originating from `atome-depletion`.
    #[error(transparent)]
    Depletion(#[from] DepletionError),
    /// Failure originating from `atome-th`.
    #[error(transparent)]
    Th(#[from] ThError),
    /// Failure originating from `atome-viz`.
    #[error(transparent)]
    Viz(#[from] VizError),
    /// Filesystem or OS I/O error.
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),
    /// CUDA driver, context, memory, or launch failure.
    #[error("CUDA device error: {0}")]
    Device(String),
    /// NVRTC compilation or PTX cache failure.
    #[error("NVRTC error: {0}")]
    Nvrtc(String),
    /// Invalid dimension, descriptor, non-finite number, or domain violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Iterative device solver did not converge within the configured budget.
    #[error("non-converged: {0}")]
    NonConverged(String),
    /// CPU-oracle parity or reference verification mismatch.
    #[error("oracle parity mismatch: {0}")]
    OracleMismatch(String),
}

impl From<CudaError> for NeutronicsError {
    // required functions
    fn from(err: CudaError) -> Self {
        match err {
            CudaError::Kernel(e) => Self::Kernel(e),
            CudaError::Data(e) => Self::Data(e),
            CudaError::Mesh(e) => Self::Mesh(e),
            CudaError::Neutronics(e) => e,
            CudaError::InvalidInput(msg) => Self::InvalidInput(msg),
            CudaError::NonConverged(msg) => Self::NonConverged(msg),
            other => Self::Backend(other.to_string()),
        }
    }
}

impl From<CudaError> for DepletionError {
    // required functions
    fn from(err: CudaError) -> Self {
        match err {
            CudaError::Kernel(e) => Self::Kernel(e),
            CudaError::Data(e) => Self::Data(e),
            CudaError::Neutronics(e) => Self::Neutronics(e),
            CudaError::Depletion(e) => e,
            CudaError::InvalidInput(msg) => Self::InvalidInput(msg),
            CudaError::NonConverged(msg) => Self::NonConverged(msg),
            other => Self::SparseLu(other.to_string()),
        }
    }
}

impl From<CudaError> for DataError {
    // required functions
    fn from(err: CudaError) -> Self {
        match err {
            CudaError::Kernel(e) => Self::Kernel(e),
            CudaError::Data(e) => e,
            CudaError::Th(e) => Self::from(e),
            CudaError::InvalidInput(msg) => Self::InvalidInput(msg),
            other => Self::ThermalHydraulics(other.to_string()),
        }
    }
}
