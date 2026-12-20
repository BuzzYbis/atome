// SPDX-License-Identifier: MIT

//! Typed error definitions for `atome-viz`.

use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for visualization and export routines.
pub type Result<T> = std::result::Result<T, VizError>;

/// Crate-qualified result alias for downstream callers.
pub type VizResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Errors returned by visualization and file export backends.
#[derive(Debug, Error)]
pub enum VizError {
    /// Filesystem or buffered stream I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid or non-finite visualization/mesh input data.
    #[error("invalid visualization data: {0}")]
    InvalidData(String),
    /// Graphics backend rendering failure.
    #[error("render error: {0}")]
    Render(String),
}
