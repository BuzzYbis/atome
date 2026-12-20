// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-data`.

use atome_kernel::SolverErr;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for pure domain-data and bundle routines.
pub type Result<T> = std::result::Result<T, DataError>;

/// Crate-qualified result alias for downstream callers.
pub type DataResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-data` validators, bundle builders, and core-map models.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum DataError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Invalid dimension, non-finite number, or domain violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Malformed or inconsistent [`crate::NuclearDataBundle`] dataset or metadata.
    #[error("invalid bundle: {0}")]
    InvalidBundle(String),
    /// Malformed CSR/BSR sparse matrix layout or values.
    #[error("invalid matrix: {0}")]
    InvalidMatrix(String),
    /// Invalid core-map geometry, zone assignment, or assembly coordinates.
    #[error("invalid core map: {0}")]
    InvalidCoreMap(String),
    /// Failure raised by a [`crate::ThermalHydraulicsModel`] implementation.
    #[error("thermal-hydraulics error: {0}")]
    ThermalHydraulics(String),
}
