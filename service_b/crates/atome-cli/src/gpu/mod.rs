// SPDX-License-Identifier: MIT

//! GPU kernel benchmarks, SHA-256 CPU-oracle verification, profiling, and report assets.

#[cfg(feature = "cuda")]
pub(crate) mod bench;
pub(crate) mod oracle;
#[cfg(feature = "cuda")]
pub(crate) mod profile;
#[cfg(feature = "cuda")]
pub(crate) mod report;

pub use oracle::run_dump_oracle;
