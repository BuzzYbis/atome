// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-depletion`.

use atome_data::DataError;
use atome_kernel::SolverErr;
use atome_neutronics::NeutronicsError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for Bateman assembly, CRAM, and burnup coupling routines.
pub type Result<T> = std::result::Result<T, DepletionError>;

/// Crate-qualified result alias for downstream callers.
pub type DepletionResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-depletion` builders, sparse LU, and CRAM engines.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum DepletionError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Failure originating from `atome-data`.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Failure originating from `atome-neutronics`.
    #[error(transparent)]
    Neutronics(#[from] NeutronicsError),
    /// Invalid dimension, non-finite number, or domain violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Iterative coupling step did not converge within the configured budget.
    #[error("non-converged: {0}")]
    NonConverged(String),
    /// Bateman transmutation or decay-matrix assembly failure.
    #[error("Bateman assembly error: {0}")]
    Bateman(String),
    /// Complex sparse LU factorization or back-substitution failure.
    #[error("sparse LU error: {0}")]
    SparseLu(String),
}
