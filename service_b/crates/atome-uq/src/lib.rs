// SPDX-License-Identifier: MIT

//! `atome-uq`: the BEPU uncertainty ensemble engine (`docs/BEPU_DESIGN.md`).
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
pub mod error;
pub mod sampling;
pub mod search;
pub mod stats;

pub use covariance::CovarianceFactor;
pub use ensemble::{BatchSolver, EnsembleRun, ReplicaLoop, ReplicaSolver, run_ensemble};
pub use error::{Result as UqResult, UqError};
pub use sampling::{Design, Parameter, Scheme, inverse_normal_cdf};
pub use search::{BrentSearch, CriticalPoint, critical_search};
pub use stats::{FanChart, Moments, OutputSummary, WilksBounds};
