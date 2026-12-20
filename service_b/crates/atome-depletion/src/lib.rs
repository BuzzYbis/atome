// SPDX-License-Identifier: MIT

//! Bateman assembly and substepped CRAM-14/16 isotopic depletion engine (`ATOME-SPEC-01` Ch. 4,
//! `ATOME-SPEC-02` Ch. 4).
//!
//! Data flow: assemble canonical `C9` Bateman CSR matrices (`bateman`) -> compute fill-reducing
//! `SymbolicOrdering` and complex LU factors with Smith division (`c64`, `sparse_lu`) -> apply
//! substepped CRAM-14/16 matrix exponentials (`cram`) -> couple time-varying fluxes via `CE/LI` /
//! `LE/QI` CF4 integrators and poison substepping (`coupling`) -> report breeding and burnup
//! metrics (`metrics`).

pub mod bateman;
pub mod c64;
pub mod coupling;
pub mod cram;
pub mod error;
pub mod metrics;
pub mod sparse_lu;

use atome_data::{FluxSnapshot, ThField};
pub use error::{DepletionError, Result as DepletionResult};

pub use bateman::{
    BARN_TO_CM2, BatemanOptions, BundleBatemanBuilder, YieldMode, ZAI_I135, ZAI_ND149,
    ZAI_PM149, ZAI_SM149, ZAI_TE135, ZAI_XE135, assemble_bateman_from_micro_xs,
    check_closed_chain_column_balance,
};
pub use c64::C64;
pub use coupling::{
    BurnupConfig, BurnupStepStats, BurnupStepper, CramDepletionEngine, DepletionCoupling,
    FluxEvaluation, combine_bateman_csr, estimate_equilibrium_poison_abs_fraction_pcm,
    integrate_celi_cf4, integrate_time_varying_bateman,
};
pub use cram::{
    CRAM14_ALPHA0, CRAM16_ALPHA0, CramConfig, CramFactorizedStep, CramForm, CramOrder,
    CramStepResult, canonicalize_bateman_csr, cram_expm_vec, cram_expm_vec_with_ordering,
    deplete_zones_parallel,
};
pub use metrics::{
    AVOGADRO_MOL_INV, BreedingMetrics, BreedingWeights, JOULE_PER_KG_PER_GWD_THM,
    ZoneKind, compute_breeding_metrics, heavy_metal_mass_kg, hm_consumption_g_per_mwd,
    specific_burnup_gwd_per_thm,
};
pub use sparse_lu::{SparseComplexLu, SymbolicOrdering};

// - constants section                                                                - //

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-depletion";

// - types section                                                                    - //

/// Raw CSR triplet `(indptr, indices, values)`.
pub type CsrTriplet = (Vec<u32>, Vec<u32>, Vec<f64>);

// - traits section                                                                   - //

/// Trait assembling zone-wise sparse Bateman depletion matrices from shielded microscopic data.
pub trait BatemanBuilder: Send + Sync {
    // required functions
    /// Assembles the canonical Bateman CSR triplet `(indptr, indices, values)` (strictly sorted
    /// columns per row, explicit diagonal slot) for `zone_id`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if zone data, temperatures, densities, or fluxes fail validation.
    fn assemble_csr(
        &self,
        zone_id: usize,
        th: &ThField,
        zone_densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrTriplet, DepletionError>;
}

/// Trait integrating zone-wise Bateman ODEs over a depletion step.
pub trait DepletionEngine: Send + Sync {
    // required functions
    /// Depletes `n_init` over interval `dt_s` (`[s]`) given piecewise flux snapshots.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if inputs mismatch or the matrix exponential solver fails.
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, DepletionError>;
}

// - functions section                                                                - //

/// Smoke-test link helper verifying workspace dependency wiring.
#[must_use]
pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(2, 1)
}
