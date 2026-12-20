// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-io`.

use atome_data::DataError;
use atome_kernel::SolverErr;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for filesystem, HDF5, JSON, and oracle I/O routines.
pub type Result<T> = std::result::Result<T, IoError>;

/// Crate-qualified result alias for downstream callers.
pub type IoResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by `atome-io` bundle loaders, HDF5 stubs, and oracle parsers.
#[derive(Debug, Error)]
pub enum IoError {
    /// Failure originating from a verified `atome-kernel` routine.
    #[error(transparent)]
    Kernel(#[from] SolverErr),
    /// Failure constructing or validating an `atome-data` domain object.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Filesystem or OS I/O error.
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),
    /// JSON manifest or metadata serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// HDF5 library or dataset access error.
    #[error("HDF5 error: {0}")]
    Hdf5(String),
    /// SHA-256 checksum or structural integrity check failure.
    #[error("integrity error: {0}")]
    Integrity(String),
    /// Invalid path, shape, or caller-supplied argument.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}
