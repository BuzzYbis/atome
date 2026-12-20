// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-th`.

use atome_data::DataError;
use atome_kernel::SolverErr;
use atome_kernel::units::Kelvin;
use atome_mesh::MeshError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for pin, channel, subchannel, and TH coupling routines.
pub type Result<T> = std::result::Result<T, ThError>;

/// Crate-qualified result alias for downstream callers.
pub type ThResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-th` EOS, pin conduction, hydraulics, and TH coupling.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ThError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Failure originating from `atome-data`.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Failure originating from `atome-mesh`.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// Invalid dimension, non-finite number, or domain violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Iterative thermal-hydraulics or Picard/Anderson loop did not converge.
    #[error("non-converged: {0}")]
    NonConverged(String),
    /// Sodium saturation margin violated at the enclosed node temperature `[K]`.
    #[error("sodium boiling alarm at {} K", .0.get())]
    BoilingAlarm(Kelvin),
    /// Fuel solidus or cladding melting limit reached at the enclosed temperature `[K]`.
    #[error("fuel/clad melt alarm at {} K", .0.get())]
    MeltAlarm(Kelvin),
}

impl From<ThError> for DataError {
    // required functions
    fn from(err: ThError) -> Self {
        match err {
            ThError::Kernel(e) => Self::Kernel(e),
            ThError::Data(e) => e,
            ThError::Mesh(e) => Self::ThermalHydraulics(e.to_string()),
            ThError::InvalidInput(msg) => Self::InvalidInput(msg),
            ThError::NonConverged(msg) => Self::ThermalHydraulics(msg),
            ThError::BoilingAlarm(t) => Self::Kernel(SolverErr::BoilingAlarm(t)),
            ThError::MeltAlarm(t) => Self::Kernel(SolverErr::MeltAlarm(t)),
        }
    }
}
