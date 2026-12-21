// SPDX-License-Identifier: MIT

//! Creusot-verified `Sn` quadrature weight/indexing and `SPH` factor positivity validators (`C41`).
//!
//! Guards `atome-neutronics/src/sn.rs` and `atome-neutronics/src/sph.rs`:
//! 1. [`sph_region_group_index`] & [`sn_octant_angle_index`]: overflow-free flat tensor indexing
//!    with exact `Some`/`None` completeness;
//! 2. `sph_scaling_preserves_positivity`: ghost `Real` proof that any bounded SPH factor
//!    `0 < mu_min <= mu <= mu_max` preserves positivity of `mu * sigma`, `D / mu`, and `mu * inv_v`;
//! 3. `sn_weight_sum_positive`: inductive `Real` proof that any non-empty sequence of positive
//!    quadrature weights has a strictly positive total weight;
//! 4. [`clamp_sph_factor_f64`] & [`validate_sn_quadrature_f64`]: checked runtime guards.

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
use crate::batch_layout::radix_step_bound;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Flat index `region * n_groups + group` for whole-core SPH factor arrays `[region][group]` (`C41`).
#[ensures(match result {
    Some(idx) => region@ < n_regions@ && group@ < n_groups@
        && idx@ == region@ * n_groups@ + group@
        && idx@ < n_regions@ * n_groups@,
    None => region@ >= n_regions@ || group@ >= n_groups@
        || n_regions@ * n_groups@ > usize::MAX@,
})]
#[must_use]
pub fn sph_region_group_index(
    region: usize,
    n_regions: usize,
    group: usize,
    n_groups: usize,
) -> Option<usize> {
    if region >= n_regions || group >= n_groups {
        return None;
    }
    let _total = n_regions.checked_mul(n_groups)?;
    let _ = snapshot! { radix_step_bound(region@, n_regions@, group@, n_groups@) };
    Some(region * n_groups + group)
}

/// Flat index `octant * n_per_octant + local` for 3D `Sn` angular quadrature directions
/// (`octant < 8`, `local < n_per_octant`) (`C41`).
#[ensures(match result {
    Some(idx) => octant@ < 8 && local@ < n_per_octant@
        && idx@ == octant@ * n_per_octant@ + local@
        && idx@ < 8 * n_per_octant@,
    None => octant@ >= 8 || local@ >= n_per_octant@
        || 8 * n_per_octant@ > usize::MAX@,
})]
#[must_use]
pub fn sn_octant_angle_index(
    octant: usize,
    local: usize,
    n_per_octant: usize,
) -> Option<usize> {
    if octant >= 8 || local >= n_per_octant {
        return None;
    }
    let _total = n_per_octant.checked_mul(8)?;
    let _ = snapshot! { radix_step_bound(octant@, 8, local@, n_per_octant@) };
    Some(octant * n_per_octant + local)
}

/// Ghost `Real` theorem (`C41`): any SPH factor `mu` clamped in `[mu_min, mu_max]` with
/// `0 < mu_min <= mu_max` keeps scaled macroscopic XS `mu * sigma > 0`, diffusion `d / mu > 0`,
/// and inverse velocity `mu * inv_v > 0` strictly positive and preserves reaction-rate equivalence
/// `(mu * sigma) * (phi / mu) == sigma * phi`.
#[logic]
#[requires(Real::from_int(0) < mu_min && mu_min <= mu && mu <= mu_max)]
#[requires(sigma > Real::from_int(0) && d > Real::from_int(0) && inv_v > Real::from_int(0))]
#[ensures(mu > Real::from_int(0))]
#[ensures(mu * sigma > Real::from_int(0))]
#[ensures(d / mu > Real::from_int(0))]
#[ensures(mu * inv_v > Real::from_int(0))]
#[ensures((mu * sigma) * (phi / mu) == sigma * phi)]
pub fn sph_scaling_preserves_positivity(
    mu: Real,
    mu_min: Real,
    mu_max: Real,
    sigma: Real,
    d: Real,
    inv_v: Real,
    phi: Real,
) {
}

/// Recursive sum of `Real` quadrature weights `w[0..k]`.
#[logic(open)]
#[variant(k)]
pub fn sn_weight_sum_real(w: Seq<Real>, k: Int) -> Real {
    pearlite! {
        if k <= 0 {
            Real::from_int(0)
        } else {
            sn_weight_sum_real(w, k - 1) + w[k - 1]
        }
    }
}

/// Inductive `Real` proof (`C41`): a non-empty sequence of strictly positive quadrature weights
/// has a strictly positive sum.
#[logic]
#[requires(1 <= k && k <= w.len())]
#[requires(forall<i: Int> 0 <= i && i < k ==> w[i] > Real::from_int(0))]
#[ensures(sn_weight_sum_real(w, k) > Real::from_int(0))]
#[variant(k)]
pub fn sn_weight_sum_positive(w: Seq<Real>, k: Int) {
    if k > 1 {
        sn_weight_sum_positive(w, k - 1);
    }
}

/// Clamps raw SPH equivalence factor `raw` into `[mu_min, mu_max]` (`0 < mu_min <= mu_max`),
/// rejecting non-finite or non-positive inputs (`C41`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite or non-positive inputs or inverted bounds.
#[cfg(not(creusot))]
#[inline]
pub fn clamp_sph_factor_f64(
    raw: f64,
    mu_min: f64,
    mu_max: f64,
) -> Result<f64, SolverErr> {
    if !raw.is_finite()
        || raw <= 0.0
        || !mu_min.is_finite()
        || mu_min <= 0.0
        || !mu_max.is_finite()
        || mu_max < mu_min
    {
        return Err(SolverErr::InvalidInput(format!(
            "invalid SPH factor inputs (raw={raw}, mu_min={mu_min}, mu_max={mu_max})"
        )));
    }
    Ok(raw.clamp(mu_min, mu_max))
}

/// Validates a 3D `Sn` discrete-ordinates quadrature set (`weights`, `mu`, `eta`, `xi`) (`C41`):
/// - non-empty equal-length slices;
/// - every weight finite and strictly positive (`> 0.0`);
/// - every direction cosine finite and normalized `|mu^2 + eta^2 + xi^2 - 1| <= tol`;
/// - total weight sum matches `target_sum` within `tol`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if any quadrature invariant is violated.
#[cfg(not(creusot))]
pub fn validate_sn_quadrature_f64(
    weights: &[f64],
    mu: &[f64],
    eta: &[f64],
    xi: &[f64],
    target_sum: f64,
    tol: f64,
) -> Result<(), SolverErr> {
    let n = weights.len();
    if n == 0
        || mu.len() != n
        || eta.len() != n
        || xi.len() != n
        || !target_sum.is_finite()
        || target_sum <= 0.0
        || !tol.is_finite()
        || tol < 0.0
    {
        return Err(SolverErr::InvalidInput(
            "invalid Sn quadrature slice lengths or target tolerance".to_string(),
        ));
    }
    let mut w_sum = 0.0_f64;
    for i in 0..n {
        let w = weights[i];
        let mx = mu[i];
        let my = eta[i];
        let mz = xi[i];
        if !w.is_finite()
            || w <= 0.0
            || !mx.is_finite()
            || !my.is_finite()
            || !mz.is_finite()
        {
            return Err(SolverErr::InvalidInput(format!(
                "non-finite or non-positive Sn quadrature entry at angle {i}"
            )));
        }
        let norm2 = mx * mx + my * my + mz * mz;
        if !norm2.is_finite() || (norm2 - 1.0).abs() > tol {
            return Err(SolverErr::InvalidInput(format!(
                "Sn direction cosine {i} not unit-normalized (norm^2={norm2})"
            )));
        }
        w_sum += w;
    }
    if !w_sum.is_finite() || (w_sum - target_sum).abs() > tol {
        return Err(SolverErr::InvalidInput(format!(
            "Sn quadrature weight sum {w_sum} deviates from target {target_sum} beyond tol {tol}"
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c41_sph_and_sn_quadrature_validators() {
        assert_eq!(sph_region_group_index(2, 5, 32, 33), Some(2 * 33 + 32));
        assert_eq!(sph_region_group_index(5, 5, 0, 33), None);
        assert_eq!(sph_region_group_index(0, usize::MAX, 0, 2), None);

        assert_eq!(sn_octant_angle_index(7, 2, 3), Some(23));
        assert_eq!(sn_octant_angle_index(8, 0, 3), None);
        assert_eq!(sn_octant_angle_index(0, 3, 3), None);

        assert!((clamp_sph_factor_f64(0.2, 0.5, 2.0).unwrap() - 0.5).abs() < 1e-15);
        assert!(clamp_sph_factor_f64(f64::NAN, 0.5, 2.0).is_err());
        assert!(clamp_sph_factor_f64(1.0, 2.0, 0.5).is_err());

        let c = 1.0_f64 / 3.0_f64.sqrt();
        let w = [0.125; 8];
        let mu = [c, -c, c, -c, c, -c, c, -c];
        let eta = [c, c, -c, -c, c, c, -c, -c];
        let xi = [c, c, c, c, -c, -c, -c, -c];
        assert!(validate_sn_quadrature_f64(&w, &mu, &eta, &xi, 1.0, 1.0e-12).is_ok());
        assert!(validate_sn_quadrature_f64(&w, &mu, &eta, &xi, 2.0, 1.0e-12).is_err());
        let mut bad_w = w;
        bad_w[0] = 0.0;
        assert!(
            validate_sn_quadrature_f64(&bad_w, &mu, &eta, &xi, 1.0, 1.0e-12).is_err()
        );
    }
}
