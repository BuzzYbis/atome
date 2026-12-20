// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-mesh`.

use atome_data::DataError;
use atome_kernel::SolverErr;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for mesh construction, topology, and expansion routines.
pub type Result<T> = std::result::Result<T, MeshError>;

/// Crate-qualified result alias for downstream callers.
pub type MeshResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-mesh` geometry builders and [`crate::GeometryEngine`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MeshError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Failure from an `atome-data` validation helper.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Invalid mesh dimensions, coordinates, pitches, or region mapping.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),
    /// Inconsistent face/cell incidence or connectivity graph.
    #[error("mesh topology error: {0}")]
    Topology(String),
    /// Thermal-mechanical expansion domain or positivity violation.
    #[error("mesh expansion error: {0}")]
    Expansion(String),
    /// Conformal explicit pin-cutout construction or lookup error.
    #[error("pin cutout error: {0}")]
    Cutout(String),
}
