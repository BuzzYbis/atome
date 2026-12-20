// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-neutronics`.

use atome_data::DataError;
use atome_kernel::SolverErr;
use atome_mesh::MeshError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for transport, nodal, eigenvalue, and transient solvers.
pub type Result<T> = std::result::Result<T, NeutronicsError>;

/// Crate-qualified result alias for downstream callers.
pub type NeutronicsResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-neutronics` cross-section providers and solvers.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum NeutronicsError {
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
    /// Iterative solver hit its iteration budget without meeting tolerance.
    #[error("non-converged: {0}")]
    NonConverged(String),
    /// Adaptive transient macro-step shrank below configured minimum `dt_min` `[s]`.
    #[error("minimum step size exceeded (dt_min = {0} s)")]
    MinStepExceeded(f64),
    /// Cross-section evaluation, self-shielding, or interpolation error.
    #[error("cross-section error: {0}")]
    CrossSection(String),
    /// Failure reported by an external or device-accelerated solver backend.
    #[error("backend error: {0}")]
    Backend(String),
}

// - implementations section                                                          - //

impl NeutronicsError {
    /// Returns `true` when this error wraps a single-phase sodium [`SolverErr::BoilingAlarm`].
    #[must_use]
    pub const fn is_boiling_alarm(&self) -> bool {
        matches!(
            self,
            Self::Kernel(SolverErr::BoilingAlarm(_))
                | Self::Data(DataError::Kernel(SolverErr::BoilingAlarm(_)))
        )
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use atome_data::DataError;
    use atome_kernel::SolverErr;
    use atome_kernel::units::Kelvin;

    use super::NeutronicsError;

    #[test]
    fn is_boiling_alarm_matches_direct_and_data_wrapped_errors() {
        let direct =
            NeutronicsError::Kernel(SolverErr::BoilingAlarm(Kelvin::new(1226.0)));
        let wrapped = NeutronicsError::Data(DataError::Kernel(SolverErr::BoilingAlarm(
            Kelvin::new(1226.0),
        )));
        let other = NeutronicsError::InvalidInput("not boiling".to_owned());

        assert!(direct.is_boiling_alarm());
        assert!(wrapped.is_boiling_alarm());
        assert!(!other.is_boiling_alarm());
    }
}
