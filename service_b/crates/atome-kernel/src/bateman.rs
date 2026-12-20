// SPDX-License-Identifier: MIT

//! Creusot-verified Bateman matrix indexing and non-negative nuclide density clamping (Milestone 4, C9).
//!
//! Single source of truth for `ATOME-SPEC-01` Sec. 4.1 (`P2`) & `ATOME-SPEC-02` Sec. 4.2 (`alg:cram16`):
//! - Proves assembled Bateman triplet and canonical CSR indices stay strictly `< N_nuc` with sorted rows
//!   and diagonal presence;
//! - Proves over ghost `Real` that clamping residual negative densities to zero preserves entrywise
//!   non-negativity `N_k >= 0` and exact clamped-density accounting `sum(clamp(N)) - sum(loss(N)) == sum(N)`.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(creusot)]
use crate::bsr::{bsr_has_all_diagonals, bsr_valid};
use crate::bsr::{find_bsr_entry, validate_bsr_has_all_diagonals, validate_bsr_pattern};
#[cfg(creusot)]
use crate::csr::csr_indptr_le;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

/// Relative clamped-density threshold triggering an accuracy warning in `alg:cram16`.
#[cfg(not(creusot))]
pub const CLAMP_WARN_REL_THRESHOLD: f64 = 1.0e-10;

// - functions section                                                                - //

/// Logic predicate asserting all Bateman `(row, col)` triplet indices are strictly `< n_nuc`.
#[logic(open)]
pub fn bateman_triplets_in_bounds(n_nuc: Int, rows: Seq<u32>, cols: Seq<u32>) -> bool {
    pearlite! {
        rows.len() == cols.len()
            && forall<k: Int> 0 <= k && k < rows.len() ==>
                rows[k]@ < n_nuc && cols[k]@ < n_nuc
    }
}

/// Validates Bateman `(row, col)` triplet arrays in `O(nnz)` time and proves equivalence to
/// `bateman_triplets_in_bounds`.
#[requires(n_nuc@ <= u32::MAX@)]
#[ensures(result == bateman_triplets_in_bounds(n_nuc@, rows@, cols@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_bateman_triplets(n_nuc: usize, rows: &[u32], cols: &[u32]) -> bool {
    if rows.len() != cols.len() {
        return false;
    }
    let n = rows.len();
    let mut k: usize = 0;
    #[invariant(k@ <= n@)]
    #[invariant(forall<j: Int> 0 <= j && j < k@ ==> rows@[j]@ < n_nuc@ && cols@[j]@ < n_nuc@)]
    #[variant(n@ - k@)]
    while k < n {
        if (rows[k] as usize) >= n_nuc || (cols[k] as usize) >= n_nuc {
            return false;
        }
        k += 1;
    }
    true
}

/// Logic predicate for a canonical square `n_nuc x n_nuc` Bateman CSR matrix:
/// valid square CSR structure, strictly sorted columns per row, and all diagonal slots `(r, r)` present.
#[logic(open)]
pub fn bateman_csr_valid(n_nuc: Int, indptr: Seq<u32>, indices: Seq<u32>) -> bool {
    pearlite! {
        bsr_valid(n_nuc, indptr, indices)
            && bsr_has_all_diagonals(n_nuc, indptr, indices)
    }
}

/// Validates a canonical `n_nuc x n_nuc` Bateman CSR sparsity structure and proves equivalence to
/// `bateman_csr_valid`.
#[requires(n_nuc@ < u32::MAX@)]
#[ensures(result == bateman_csr_valid(n_nuc@, indptr@, indices@))]
#[must_use]
pub fn validate_bateman_csr(n_nuc: usize, indptr: &[u32], indices: &[u32]) -> bool {
    if !validate_bsr_pattern(n_nuc, indptr, indices) {
        return false;
    }
    validate_bsr_has_all_diagonals(n_nuc, indptr, indices)
}

/// Binary-searches canonical Bateman row `row` for column `col`, proving returned indices stay strictly
/// within `[indptr[row], indptr[row + 1])`.
#[requires(n_nuc@ < u32::MAX@)]
#[requires(bateman_csr_valid(n_nuc@, indptr@, indices@))]
#[requires(row@ < n_nuc@ && col@ < n_nuc@)]
#[ensures(match result {
    Some(idx) => indptr@[row@]@ <= idx@ && idx@ < indptr@[row@ + 1]@ && idx@ < indices@.len() && indices@[idx@]@ == col@,
    None => forall<k: Int> indptr@[row@]@ <= k && k < indptr@[row@ + 1]@ ==> indices@[k]@ != col@,
})]
#[must_use]
#[allow(
    unused_variables,
    reason = "ghost snapshot uses n_nuc while runtime delegates directly to find_bsr_entry"
)]
pub fn find_bateman_entry(
    n_nuc: usize,
    indptr: &[u32],
    indices: &[u32],
    row: usize,
    col: u32,
) -> Option<usize> {
    let _ =
        snapshot! { csr_indptr_le(n_nuc@, n_nuc@, indptr@, indices@, row@ + 1, n_nuc@) };
    find_bsr_entry(indptr, indices, row, col)
}

/// Clamps negative floating-point noise `x < 0` to `0` in exact `Real` arithmetic.
#[logic(open)]
pub fn clamp_nonneg_real(x: Real) -> Real {
    pearlite! {
        if x >= Real::from_int(0) { x } else { Real::from_int(0) }
    }
}

/// Returns the non-negative magnitude removed when clamping `x` (`-x` for `x < 0`, `0` otherwise).
#[logic(open)]
pub fn clamped_loss_real(x: Real) -> Real {
    pearlite! {
        if x >= Real::from_int(0) { Real::from_int(0) } else { -x }
    }
}

/// Proves elementwise non-negativity and exact accounting `clamp(x) - loss(x) == x` in `Real`.
#[logic]
#[ensures(
    clamp_nonneg_real(x) >= Real::from_int(0)
        && clamped_loss_real(x) >= Real::from_int(0)
        && clamp_nonneg_real(x) - clamped_loss_real(x) == x
)]
pub fn clamp_nonneg_exact_accounting(x: Real) {}

/// Sum of raw entries of `s: Seq<Real>`.
#[logic(open)]
#[variant(s.len())]
pub fn seq_sum_real(s: Seq<Real>) -> Real {
    pearlite! {
        if s.len() <= 0 {
            Real::from_int(0)
        } else {
            seq_sum_real(s.subsequence(0, s.len() - 1)) + s[s.len() - 1]
        }
    }
}

/// Sum of clamped non-negative entries `clamp_nonneg_real(s[i])`.
#[logic(open)]
#[variant(s.len())]
pub fn seq_clamped_sum_real(s: Seq<Real>) -> Real {
    pearlite! {
        if s.len() <= 0 {
            Real::from_int(0)
        } else {
            seq_clamped_sum_real(s.subsequence(0, s.len() - 1))
                + clamp_nonneg_real(s[s.len() - 1])
        }
    }
}

/// Total clamped-away density `sum_i clamped_loss_real(s[i])`.
#[logic(open)]
#[variant(s.len())]
pub fn seq_clamped_loss_real(s: Seq<Real>) -> Real {
    pearlite! {
        if s.len() <= 0 {
            Real::from_int(0)
        } else {
            seq_clamped_loss_real(s.subsequence(0, s.len() - 1))
                + clamped_loss_real(s[s.len() - 1])
        }
    }
}

/// Proves vector-wide non-negativity of clamped totals and exact atom-accounting balance:
/// `seq_clamped_sum_real(s) - seq_clamped_loss_real(s) == seq_sum_real(s)`.
#[logic]
#[ensures(
    seq_clamped_sum_real(s) >= Real::from_int(0)
        && seq_clamped_loss_real(s) >= Real::from_int(0)
        && seq_clamped_sum_real(s) - seq_clamped_loss_real(s) == seq_sum_real(s)
)]
#[variant(s.len())]
pub fn clamp_vector_accounting(s: Seq<Real>) {
    if s.len() > 0 {
        clamp_vector_accounting(s.subsequence(0, s.len() - 1));
        clamp_nonneg_exact_accounting(s[s.len() - 1]);
    }
}

/// Proves every clamped element `i in [0, s.len())` satisfies `clamp_nonneg_real(s[i]) >= 0`.
#[logic]
#[requires(0 <= i && i < s.len())]
#[ensures(clamp_nonneg_real(s[i]) >= Real::from_int(0))]
pub fn clamp_vector_entrywise_nonneg(s: Seq<Real>, i: Int) {
    clamp_nonneg_exact_accounting(s[i]);
}

// - structures section                                                               - //

/// Summary of post-CRAM non-negative clamping and clamped-density tracking (`ATOME-SPEC-02` Alg. 4).
#[cfg(not(creusot))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClampSummary {
    /// Sum of all non-negative nuclide densities before clamping `[atoms/b-cm]`.
    pub total_positive_density: f64,
    /// Sum of magnitudes `|N_k|` of clamped negative entries `[atoms/b-cm]`.
    pub total_clamped_density: f64,
    /// Ratio of `total_clamped_density` to `total_positive_density`.
    pub relative_clamped_density: f64,
    /// Largest single clamped negative entry magnitude `max(-N_k, 0)`.
    pub max_negative_magnitude: f64,
    /// Number of negative nuclide entries set to `0.0`.
    pub clamped_count: usize,
    /// True when `relative_clamped_density > CLAMP_WARN_REL_THRESHOLD`.
    pub exceeds_warn_threshold: bool,
}

// - functions section                                                                - //

/// Builds a [`SolverErr::InvalidInput`] error for Bateman validation failures.
#[cfg(not(creusot))]
fn bateman_invalid(msg: &'static str) -> SolverErr {
    SolverErr::InvalidInput(msg.to_string())
}

/// Clamps negative round-off values in `densities` to `0.0`, accumulating total clamped density
/// (`ATOME-SPEC-02` Algorithm 4, `C9`) without mutating any entry if a non-finite value is present.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if any entry is non-finite or the accumulated sum overflows.
#[cfg(not(creusot))]
pub fn clamp_nuclide_densities_f64(
    densities: &mut [f64],
) -> Result<ClampSummary, SolverErr> {
    let mut total_positive_density = 0.0_f64;
    let mut total_clamped_density = 0.0_f64;
    for &v in densities.iter() {
        if !v.is_finite() {
            return Err(bateman_invalid(
                "nuclide vector contains non-finite density",
            ));
        }
        if v < 0.0 {
            total_clamped_density += -v;
        } else {
            total_positive_density += v;
        }
    }
    if !total_positive_density.is_finite() || !total_clamped_density.is_finite() {
        return Err(bateman_invalid(
            "nuclide density sum overflowed IEEE-754 f64",
        ));
    }

    let mut max_negative_magnitude = 0.0_f64;
    let mut clamped_count = 0_usize;
    for d in densities.iter_mut() {
        let v = *d;
        if v < 0.0 {
            let mag = -v;
            if mag > max_negative_magnitude {
                max_negative_magnitude = mag;
            }
            clamped_count += 1;
            *d = 0.0;
        } else if v == 0.0 {
            *d = 0.0;
        }
    }

    let relative_clamped_density = if total_positive_density > 0.0 {
        total_clamped_density / total_positive_density
    } else if total_clamped_density > 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(ClampSummary {
        total_positive_density,
        total_clamped_density,
        relative_clamped_density,
        max_negative_magnitude,
        clamped_count,
        exceeds_warn_threshold: relative_clamped_density > CLAMP_WARN_REL_THRESHOLD,
    })
}
