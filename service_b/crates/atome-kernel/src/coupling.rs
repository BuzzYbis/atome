// SPDX-License-Identifier: MIT

//! Creusot-verified current-consistent CMFD face couplings (`C31`, Milestone 8b performance pass).
//!
//! The nonlinear CMFD correction `d_hat = (tau (phi_i - phi_j) - J) / (phi_i + phi_j)` makes the
//! coarse face term `(tau - d_hat) phi_i - (tau + d_hat) phi_j` reproduce the fine net current `J`
//! exactly, but once `|d_hat| > tau` one of the two coefficients turns negative: the coarse operator
//! loses its M-matrix structure (negative diagonals, positive off-diagonals) and Krylov / `ILU(0)`
//! coarse solves stall. For such faces [`consistent_face_coupling_f64`] switches to the upwind pair
//!
//! - `J >= 0`: `tau' = J / (2 phi_i)`, `d_hat' = -tau'` (coefficients `J / phi_i` and `0`);
//! - `J < 0`: `tau' = d_hat' = -J / (2 phi_j)` (coefficients `0` and `-J / phi_j`),
//!
//! which reproduces the same `J` with both coefficients non-negative
//! (`upwind_coupling_consistent`). The coarse operator therefore stays an M-matrix and the
//! converged CMFD fixed point (where the coarse problem reproduces every fine current) is unchanged.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

// - functions section                                                                - //

/// Net current of the face term `(tau - d_hat) phi_i - (tau + d_hat) phi_j`.
#[logic(open)]
pub fn face_current_real(tau: Real, d_hat: Real, phi_i: Real, phi_j: Real) -> Real {
    pearlite! { (tau - d_hat) * phi_i - (tau + d_hat) * phi_j }
}

/// Ghost `Real` theorem: for positive fluxes the upwind pair reproduces the current `J` exactly with
/// both face coefficients `tau' - d_hat'` (on `phi_i`) and `tau' + d_hat'` (on `phi_j`) non-negative.
#[logic]
#[requires(phi_i > Real::from_int(0) && phi_j > Real::from_int(0))]
#[ensures(j >= Real::from_int(0) ==> {
    let t = j / (Real::from_int(2) * phi_i);
    t - (-t) >= Real::from_int(0)
        && t + (-t) == Real::from_int(0)
        && face_current_real(t, -t, phi_i, phi_j) == j
})]
#[ensures(j < Real::from_int(0) ==> {
    let t = -j / (Real::from_int(2) * phi_j);
    t + t > Real::from_int(0)
        && t - t == Real::from_int(0)
        && face_current_real(t, t, phi_i, phi_j) == j
})]
pub fn upwind_coupling_consistent(phi_i: Real, phi_j: Real, j: Real) {
    proof_assert! { Real::from_int(2) * phi_i > Real::from_int(0) };
    proof_assert! { Real::from_int(2) * phi_j > Real::from_int(0) };
    proof_assert! { j / (Real::from_int(2) * phi_i) * (Real::from_int(2) * phi_i) == j };
    proof_assert! { -j / (Real::from_int(2) * phi_j) * (Real::from_int(2) * phi_j) == -j };
}

/// Ghost `Real` theorem: inside `|d_hat| <= tau` the standard pair keeps both coefficients
/// non-negative (the non-strict form of `C24`'s `cmfd_d_hat_m_matrix_bound`).
#[logic]
#[requires(tau >= Real::from_int(0))]
#[requires(-tau <= d_hat && d_hat <= tau)]
#[ensures(tau - d_hat >= Real::from_int(0) && tau + d_hat >= Real::from_int(0))]
pub fn standard_coupling_nonnegative(tau: Real, d_hat: Real) {}

/// Current-consistent face coupling `(tau_eff, d_hat_eff)`: the standard nonlinear pair
/// `(tau, d_hat)` when `|d_hat| <= tau`, otherwise the upwind pair of the module docs.
///
/// `j` is the net current from the owner `i` to the neighbour `j` reproduced by both pairs; callers
/// guarantee `phi_i, phi_j > 0` (the CMFD assembly floor-guards smaller fluxes separately). For
/// finite inputs both returned coefficients `tau_eff - d_hat_eff` and `tau_eff + d_hat_eff` are
/// non-negative in floating point as well (Kani `check_consistent_face_coupling_signs`; the real
/// arithmetic is the Creusot lemma `upwind_coupling_consistent`).
#[cfg(not(creusot))]
#[must_use]
pub fn consistent_face_coupling_f64(
    tau: f64,
    d_hat: f64,
    j: f64,
    phi_i: f64,
    phi_j: f64,
) -> (f64, f64) {
    if d_hat.abs() <= tau {
        return (tau, d_hat);
    }
    if j >= 0.0 {
        let t = 0.5 * (j / phi_i);
        (t, -t)
    } else {
        let t = 0.5 * (-j / phi_j);
        (t, t)
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::consistent_face_coupling_f64;

    fn current(tau: f64, d: f64, pi: f64, pj: f64) -> f64 {
        (tau - d) * pi - (tau + d) * pj
    }

    #[test]
    fn coupling_reproduces_current_and_keeps_signs() {
        let cases = [
            (2.0, 1.0, 3.0, 1.5),
            (0.5, 0.2, 4.0, 1.0),
            (0.5, 0.2, 1.0, 4.0),
            (1.0e-3, 0.7, 2.0e-6, 5.0e-7),
            (3.0, 1.0, 1.0, 1.0),
        ];
        for &(tau, pi, pj, j_scale) in &cases {
            for j in [j_scale, -j_scale, 40.0 * j_scale, -40.0 * j_scale, 0.0] {
                let d_raw = (tau * (pi - pj) - j) / (pi + pj);
                let (t, d) = consistent_face_coupling_f64(tau, d_raw, j, pi, pj);
                assert!(
                    t - d >= 0.0 && t + d >= 0.0,
                    "signs: tau={tau} j={j} -> ({t}, {d})"
                );
                let back = current(t, d, pi, pj);
                assert!(
                    (back - j).abs() <= 1.0e-12 * j.abs().max(tau * (pi + pj)),
                    "current: tau={tau} j={j} back={back}"
                );
                if d_raw.abs() <= tau {
                    assert_eq!(
                        (t.to_bits(), d.to_bits()),
                        (tau.to_bits(), d_raw.to_bits())
                    );
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::consistent_face_coupling_f64;

    /// For finite inputs with positive fluxes and bounded magnitudes, both face coefficients of the
    /// returned pair are non-negative, and the standard pair is returned unchanged inside the band.
    #[kani::proof]
    fn check_consistent_face_coupling_signs() {
        let tau: f64 = kani::any();
        let d_hat: f64 = kani::any();
        let j: f64 = kani::any();
        let phi_i: f64 = kani::any();
        let phi_j: f64 = kani::any();
        kani::assume(tau.is_finite() && tau >= 0.0 && tau <= 1.0e6);
        kani::assume(d_hat.is_finite() && d_hat.abs() <= 1.0e6);
        kani::assume(j.is_finite() && j.abs() <= 1.0e6);
        kani::assume(phi_i.is_finite() && phi_i >= 1.0e-6 && phi_i <= 1.0e6);
        kani::assume(phi_j.is_finite() && phi_j >= 1.0e-6 && phi_j <= 1.0e6);
        let (t, d) = consistent_face_coupling_f64(tau, d_hat, j, phi_i, phi_j);
        assert!(t - d >= 0.0);
        assert!(t + d >= 0.0);
        if d_hat.abs() <= tau {
            assert!(t.to_bits() == tau.to_bits() && d.to_bits() == d_hat.to_bits());
        }
    }
}
