// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-kernel` (`zero` external dependencies).
//!
//! Defines [`SolverErr`] (also re-exported as [`KernelError`]) and [`KernelResult`] so
//! pure verified kernels report failures without panicking while remaining compatible with
//! Creusot proofs (`Display` and `std::error::Error` are gated under `#[cfg(not(creusot))]`).

#[cfg(not(creusot))]
use std::fmt;

use crate::units::Kelvin;

// - types section                                                                    - //

/// Alias for [`SolverErr`] matching the workspace per-crate error naming convention.
pub type KernelError = SolverErr;

/// Convenience result alias for `atome-kernel` functions returning [`SolverErr`].
pub type KernelResult<T> = Result<T, SolverErr>;

// - enumerations section                                                             - //

/// Typed solver failure domain returned cleanly across pure physics boundaries without
/// panicking.
#[derive(Clone, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub enum SolverErr {
    /// Iterative solver reached maximum iteration budget without meeting tolerance.
    NonConverged(String),
    /// Invalid dimension, non-finite number, or domain violation detected at entry.
    InvalidInput(String),
    /// Sodium saturation margin violated at the enclosed node temperature `[K]`.
    BoilingAlarm(Kelvin),
    /// Fuel solidus or cladding melting limit reached at the enclosed temperature `[K]`.
    MeltAlarm(Kelvin),
    /// PCQM adaptive macro-step shrank below configured minimum step size `dt_min` `[s]`.
    MinStepExceeded(f64),
    /// Bundle SHA-256 or structural metadata integrity failure.
    IntegrityError(String),
}

#[cfg(not(creusot))]
impl fmt::Display for SolverErr {
    // required functions
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonConverged(msg) => write!(f, "non-converged: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::BoilingAlarm(t) => write!(f, "sodium boiling alarm at {} K", t.get()),
            Self::MeltAlarm(t) => write!(f, "fuel/clad melt alarm at {} K", t.get()),
            Self::MinStepExceeded(dt) => {
                write!(f, "minimum step size exceeded (dt_min = {dt} s)")
            }
            Self::IntegrityError(msg) => write!(f, "integrity error: {msg}"),
        }
    }
}

#[cfg(not(creusot))]
impl std::error::Error for SolverErr {
    // empty impl
}
