// SPDX-License-Identifier: MIT

//! Contract and bundle verification CLI commands.

pub(crate) mod contracts;

pub use contracts::{ContractsSummary, run_verify_contracts};
