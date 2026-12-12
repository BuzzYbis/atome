//! `atome-uq`: the M8c ensemble engine (`docs/M8C_DESIGN.md`).
//!
//! An ensemble is one core solved many times with perturbed inputs. This crate holds everything
//! that does not depend on the physics:
//! - [`sampling`]: seeded, replayable draws (`C19`), simple random or Latin-hypercube, turned
//!   into strictly positive multipliers, optionally correlated through a [`covariance`] factor;
//! - [`covariance`]: PSD clipping and Cholesky factors of relative covariance matrices, the
//!   Service B side of the `/uq/covariances/` pipeline;
//! - [`stats`]: moments, one-sided 95/95 Wilks bounds (`C20`), Spearman rank sensitivities and
//!   fan-chart envelopes of time series;
//! - [`ensemble`]: the runner over a [`BatchSolver`], which the CPU replica loop, the GPU
//!   replica sessions and the batched kernels all implement;
//! - [`search`]: Brent root finding of a control parameter, steppable so a whole batch of
//!   replicas advances one solve per round (operational critical search).
//!
//! The physics (which cross section a multiplier scales, how a replica is solved) lives with the
//! callers: `atome-cli uq-ensemble` and the M8c drivers.

pub mod covariance;
pub mod ensemble;
pub mod sampling;
pub mod search;
pub mod stats;

pub use covariance::CovarianceFactor;
pub use ensemble::{BatchSolver, EnsembleRun, ReplicaLoop, ReplicaSolver, run_ensemble};
pub use sampling::{Design, Parameter, Scheme, inverse_normal_cdf};
pub use search::{BrentSearch, CriticalPoint, critical_search};
pub use stats::{FanChart, Moments, OutputSummary, WilksBounds};

/// Errors of the ensemble engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UqError {
    /// The request is malformed (sizes, bounds, non-finite values).
    InvalidInput(String),
    /// A replica solve failed.
    Solver(String),
    /// A search or factorization did not converge.
    NonConverged(String),
}

impl std::fmt::Display for UqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::Solver(m) => write!(f, "replica solve: {m}"),
            Self::NonConverged(m) => write!(f, "not converged: {m}"),
        }
    }
}

impl std::error::Error for UqError {}
