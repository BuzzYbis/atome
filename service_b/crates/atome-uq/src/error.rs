// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-uq`.

use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for ensemble UQ routines.
pub type Result<T> = std::result::Result<T, UqError>;

/// Crate-qualified result alias for downstream callers.
pub type UqResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors of the ensemble engine.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum UqError {
    /// The request is malformed (sizes, bounds, non-finite values).
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A replica solve failed.
    #[error("replica solve: {0}")]
    Solver(String),
    /// A search or factorization did not converge.
    #[error("not converged: {0}")]
    NonConverged(String),
}
