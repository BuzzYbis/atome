//! Bateman assembly and substepped CRAM-14/16 isotopic depletion engine.

use atome_data::{FluxSnapshot, SolverErr, ThField};

pub const CRATE_NAME: &str = "atome-depletion";

/// Raw CSR triplet `(indptr, indices, values)`.
pub type CsrTriplet = (Vec<u32>, Vec<u32>, Vec<f64>);

pub trait BatemanBuilder: Send + Sync {
    fn assemble_csr(
        &self,
        zone_id: usize,
        th: &ThField,
        zone_flux: &[f64],
    ) -> Result<CsrTriplet, SolverErr>;
}

pub trait DepletionEngine: Send + Sync {
    fn deplete_zone(
        &self,
        bateman: &dyn BatemanBuilder,
        fluxes: &[FluxSnapshot],
        dt_s: f64,
        n_init: &[f64],
    ) -> Result<Vec<f64>, SolverErr>;
}

pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(2, 1)
}
