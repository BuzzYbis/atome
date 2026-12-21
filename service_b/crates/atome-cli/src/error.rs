// SPDX-License-Identifier: MIT

//! Typed CLI error definitions for `atome-cli`.

use std::process::ExitCode;

use atome_data::DataError;
use atome_depletion::DepletionError;
use atome_io::IoError;
use atome_kernel::SolverErr;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use atome_uq::UqError;
use atome_viz::VizError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for CLI subcommands and orchestration helpers.
pub type Result<T> = std::result::Result<T, CliError>;

/// Crate-qualified result alias for callers outside `error`.
pub type CliResult<T> = Result<T>;

// - enumerations section                                                             - //

/// Unified error type at the `atome-cli` boundary, wrapping all subsystem crate errors.
#[derive(Debug, Error)]
pub enum CliError {
    /// Failure originating from `atome-kernel`.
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
    /// Failure originating from `atome-uq`.
    #[error(transparent)]
    Uq(#[from] UqError),
    /// Failure originating from `atome-viz`.
    #[error(transparent)]
    Viz(#[from] VizError),
    /// Failure originating from `atome-cuda`.
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] atome_cuda::CudaError),
    /// Filesystem or OS I/O error.
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),
    /// Invalid CLI flag, argument count, or subcommand usage.
    #[error("usage error: {0}")]
    Usage(String),
    /// Uncategorized runtime failure from a subcommand driver.
    #[error("{0}")]
    Runtime(String),
}

impl CliError {
    // functions

    /// Maps this error to a process exit code (`2` for usage errors, `1` otherwise).
    #[must_use = "return this ExitCode from main"]
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Usage(_) => ExitCode::from(2),
            _ => ExitCode::FAILURE,
        }
    }
}

impl From<String> for CliError {
    // required functions
    fn from(msg: String) -> Self {
        Self::Runtime(msg)
    }
}
