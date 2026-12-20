// SPDX-License-Identifier: MIT

//! Creusot-verified radial pin TDMA elimination (`P5a`) & index safety (Milestone 5, C11).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 5.1 (`Proof P5a`):
//! - Proves over ghost `Real` that under weak diagonal dominance (`b_k >= |a_k| + |c_k|`,
//!   adiabatic bore `a_0 = 0`, outer convective conductance `b_{N_r-1} > |a_{N_r-1}|`, and
//!   strictly negative couplings `a_k < 0, c_k < 0`), every Thomas forward-elimination pivot
//!   remains strictly positive (`b_k' > 0`), requiring no pivoting in steady or transient solves;
//! - Proves TDMA back-substitution index bounds and wraps runtime `f64` Thomas elimination with
//!   explicit finite and pivot-magnitude guards.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

/// Minimum pivot magnitude permitted in runtime `f64` Thomas elimination.
#[cfg(not(creusot))]
pub const TDMA_PIVOT_EPS: f64 = 1.0e-30;

// - functions section                                                                - //

/// Ghost `Real` specification of `Proof P5a` radial pin tridiagonal matrix hypotheses.
#[logic(open)]
pub fn tdma_p5a_valid(a: Seq<Real>, b: Seq<Real>, c: Seq<Real>) -> bool {
    pearlite! {
        let n = a.len();
        n >= 2
            && b.len() == n
            && c.len() == n
            && a[0] == Real::from_int(0)
            && c[n - 1] == Real::from_int(0)
            && (forall<k: Int> 1 <= k && k < n ==> a[k] < Real::from_int(0))
            && (forall<k: Int> 0 <= k && k < n - 1 ==> c[k] < Real::from_int(0))
            && (forall<k: Int> 0 <= k && k < n - 1 ==> b[k] >= -a[k] - c[k])
            && b[n - 1] > -a[n - 1]
    }
}

/// Exact Thomas forward-elimination pivot `b_k'` defined recursively in `Real`.
#[logic(open)]
#[variant(k)]
pub fn tdma_pivot(a: Seq<Real>, b: Seq<Real>, c: Seq<Real>, k: Int) -> Real {
    pearlite! {
        if k <= 0 {
            b[0]
        } else {
            b[k] - (a[k] * c[k - 1]) / tdma_pivot(a, b, c, k - 1)
        }
    }
}

/// Elementary inequality helper for `Real`: if `x > 0`, `y > 0`, and `z >= y`, then `(x * y) / z <= x`.
#[logic]
#[requires(x > Real::from_int(0) && y > Real::from_int(0) && z >= y)]
#[ensures((x * y) / z <= x)]
pub fn lemma_pos_mul_div_le(x: Real, y: Real, z: Real) {}

/// Inductive `Proof P5a`: for every `k in [0, n)`, `b_k' >= -c_k > 0` for `k < n - 1`, and
/// `b_{n-1}' >= b_{n-1} + a_{n-1} > 0` at the outer convective surface.
#[logic]
#[variant(k)]
#[requires(tdma_p5a_valid(a, b, c))]
#[requires(0 <= k && k < a.len())]
#[ensures(tdma_pivot(a, b, c, k) > Real::from_int(0))]
#[ensures(k < a.len() - 1 ==> tdma_pivot(a, b, c, k) >= -c[k])]
#[ensures(k == a.len() - 1 ==> tdma_pivot(a, b, c, k) >= b[k] + a[k])]
pub fn tdma_p5a_pivot_bound(a: Seq<Real>, b: Seq<Real>, c: Seq<Real>, k: Int) {
    if k > 0 {
        tdma_p5a_pivot_bound(a, b, c, k - 1);
        lemma_pos_mul_div_le(-a[k], -c[k - 1], tdma_pivot(a, b, c, k - 1));
    }
}

/// Corollary of `Proof P5a`: every forward-elimination pivot `0 <= k < n` is strictly positive.
#[logic]
#[requires(tdma_p5a_valid(a, b, c))]
#[requires(0 <= k && k < a.len())]
#[ensures(tdma_pivot(a, b, c, k) > Real::from_int(0))]
pub fn tdma_p5a_all_pivots_positive(a: Seq<Real>, b: Seq<Real>, c: Seq<Real>, k: Int) {
    tdma_p5a_pivot_bound(a, b, c, k);
}

/// Validates uniform TDMA vector lengths (`n >= 2`) for zero-panic indexing.
#[ensures(result == (n@ >= 2
    && a_len@ == n@
    && b_len@ == n@
    && c_len@ == n@
    && d_len@ == n@
    && x_len@ == n@))]
#[must_use]
pub fn validate_tdma_dims(
    n: usize,
    a_len: usize,
    b_len: usize,
    c_len: usize,
    d_len: usize,
    x_len: usize,
) -> bool {
    n >= 2 && a_len == n && b_len == n && c_len == n && d_len == n && x_len == n
}

/// Maps back-substitution step `step in [0, n - 1)` to `(i, i + 1)` with `i = n - 2 - step`.
#[requires(n@ >= 2 && step@ < n@ - 1)]
#[ensures(result.0@ == n@ - 2 - step@)]
#[ensures(result.1@ == result.0@ + 1 && result.1@ < n@)]
#[must_use]
pub fn tdma_backsub_index(step: usize, n: usize) -> (usize, usize) {
    let i = n - 2 - step;
    (i, i + 1)
}

/// Builds a [`SolverErr::InvalidInput`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn tdma_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput(
            "invalid TDMA system dimensions or non-finite inputs".to_string(),
        )
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Builds a [`SolverErr::NonConverged`] error, avoiding formatting closures under `kani`.
#[cfg(not(creusot))]
fn tdma_nonconv(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::NonConverged("TDMA pivot near zero or non-finite".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::NonConverged(msg())
    }
}

/// Solves tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]` using Thomas (TDMA)
/// into caller-supplied workspace slices `c_prime` and `d_prime`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` on dimension/workspace mismatch or non-finite inputs, or
/// `SolverErr::NonConverged` if any forward elimination pivot is `<= TDMA_PIVOT_EPS` or overflows.
#[cfg(not(creusot))]
pub fn solve_tdma_f64(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    x: &mut [f64],
    c_prime: &mut [f64],
    d_prime: &mut [f64],
) -> Result<(), SolverErr> {
    let n = b.len();
    if !validate_tdma_dims(n, a.len(), b.len(), c.len(), d.len(), x.len()) {
        return Err(tdma_invalid(|| {
            format!(
                "TDMA requires equal lengths >= 2 (n={n}, a={}, b={}, c={}, d={}, x={})",
                a.len(),
                b.len(),
                c.len(),
                d.len(),
                x.len()
            )
        }));
    }
    if c_prime.len() < n || d_prime.len() < n {
        return Err(tdma_invalid(|| {
            format!(
                "TDMA workspace too small (need {n}, c_prime={}, d_prime={})",
                c_prime.len(),
                d_prime.len()
            )
        }));
    }
    if a.iter()
        .chain(b.iter())
        .chain(c.iter())
        .chain(d.iter())
        .any(|v| !v.is_finite())
    {
        return Err(tdma_invalid(|| {
            "TDMA inputs contain non-finite coefficient or RHS".to_string()
        }));
    }

    let b0 = b[0];
    if !b0.is_finite() || b0.abs() <= TDMA_PIVOT_EPS {
        return Err(tdma_nonconv(|| {
            format!("TDMA zero/singular pivot at row 0: b0={b0}")
        }));
    }
    c_prime[0] = c[0] / b0;
    d_prime[0] = d[0] / b0;
    if !c_prime[0].is_finite() || !d_prime[0].is_finite() {
        return Err(tdma_nonconv(|| {
            "TDMA non-finite eliminated entry at row 0".to_string()
        }));
    }

    for k in 1..n {
        let denom = b[k] - a[k] * c_prime[k - 1];
        if !denom.is_finite() || denom.abs() <= TDMA_PIVOT_EPS {
            return Err(tdma_nonconv(|| {
                format!("TDMA singular or non-finite pivot at row {k}: denom={denom}")
            }));
        }
        c_prime[k] = if k + 1 < n { c[k] / denom } else { 0.0 };
        d_prime[k] = (d[k] - a[k] * d_prime[k - 1]) / denom;
        if !c_prime[k].is_finite() || !d_prime[k].is_finite() {
            return Err(tdma_nonconv(|| {
                format!("TDMA overflow during forward elimination at row {k}")
            }));
        }
    }

    x[n - 1] = d_prime[n - 1];
    if !x[n - 1].is_finite() {
        return Err(tdma_nonconv(|| {
            "TDMA non-finite solution at outer boundary node".to_string()
        }));
    }
    for step in 0..(n - 1) {
        let (i, i_next) = tdma_backsub_index(step, n);
        let xi = d_prime[i] - c_prime[i] * x[i_next];
        if !xi.is_finite() {
            return Err(tdma_nonconv(|| {
                format!("TDMA non-finite solution during back-substitution at row {i}")
            }));
        }
        x[i] = xi;
    }

    Ok(())
}
