//! Bateman assembly and substepped CRAM-14/16 isotopic depletion engine (`ATOME-SPEC-01` Ch. 4,
//! `ATOME-SPEC-02` Ch. 4).

pub mod bateman;
pub mod c64;
pub mod coupling;
pub mod cram;
pub mod metrics;
pub mod sparse_lu;

use atome_data::{FluxSnapshot, SolverErr, ThField};

pub use bateman::{
    BARN_TO_CM2, BatemanOptions, BundleBatemanBuilder, YieldMode, ZAI_I135, ZAI_ND149, ZAI_PM149,
    ZAI_SM149, ZAI_TE135, ZAI_XE135, assemble_bateman_from_micro_xs,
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
    AVOGADRO_MOL_INV, BreedingMetrics, BreedingWeights, JOULE_PER_KG_PER_GWD_THM, ZoneKind,
    compute_breeding_metrics, heavy_metal_mass_kg, hm_consumption_g_per_mwd,
    specific_burnup_gwd_per_thm,
};
pub use sparse_lu::{SparseComplexLu, SymbolicOrdering};

/// Crate identifier string.
pub const CRATE_NAME: &str = "atome-depletion";

/// Raw CSR triplet `(indptr, indices, values)`.
pub type CsrTriplet = (Vec<u32>, Vec<u32>, Vec<f64>);

/// Trait assembling zone-wise sparse Bateman depletion matrices from shielded microscopic data.
pub trait BatemanBuilder: Send + Sync {
    /// Assembles the canonical Bateman CSR triplet `(indptr, indices, values)` for `zone_id`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if zone data, temperatures, densities, or fluxes fail validation.
    fn assemble_csr(
        &self,
        zone_id: usize,
        th: &ThField,
        zone_densities: &[f64],
        zone_flux: &[f64],
    ) -> Result<CsrTriplet, SolverErr>;
}

/// Trait integrating zone-wise Bateman ODEs over a depletion step.
pub trait DepletionEngine: Send + Sync {
    /// Depletes `n_init` over interval `dt_s` given piecewise flux snapshots.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if inputs mismatch or the matrix exponential solver fails.
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, SolverErr>;
}

/// Smoke-test link helper verifying workspace dependency wiring.
#[must_use]
pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(2, 1)
}
