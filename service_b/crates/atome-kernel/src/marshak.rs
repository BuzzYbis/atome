// SPDX-License-Identifier: MIT

//! Creusot-verified SP3 / P1 Marshak boundary elimination (`Milestone 2, C6` & `Proof P3`).
//!
//! Single source of truth for `ATOME-SPEC-02` Sec. 1.4, Eqs. (1.4)-(1.9): both the Creusot
//! `Real` ghost lemmas and the executable `f64` boundary matrix builder share the same
//! `define_rat_const!` coefficients.
//!
//! Note on matrix factor ordering vs. `ATOME-SPEC-02`: this kernel builds
//! `K = I + gamma * B * diag(s0, s2)` and `H = K^(-1) * (gamma * B)`, whereas `ATOME-SPEC-02`
//! writes `K_spec = I + diag(s0, s2) * gamma * B` and `H = (gamma * B) * K_spec^(-1)`.
//! By Sylvester's determinant identity (`det(I + A C) = det(I + C A)`) and the push-through
//! identity (`(I + A C)^(-1) A = A (I + C A)^(-1)` with `A = gamma * B`, `C = diag(s0, s2)`),
//! `det(K) == det(K_spec)` and the resulting boundary matrix `H` is identical, while the
//! off-diagonal entries of `K` itself differ from `K_spec` (`gamma * b12 * s2` vs. `s0 * gamma * b12`).

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use crate::define_rat_const;
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

define_rat_const!(B11_NUM, B11_DEN, B11_RAT, b11_real, b11_f64, 1, 2);
define_rat_const!(B12_NUM, B12_DEN, B12_RAT, b12_real, b12_f64, -3, 8);
define_rat_const!(B21_NUM, B21_DEN, B21_RAT, b21_real, b21_f64, -3, 40);
define_rat_const!(B22_NUM, B22_DEN, B22_RAT, b22_real, b22_f64, 21, 40);
define_rat_const!(W22_NUM, W22_DEN, W22_RAT, w22_real, w22_f64, 5, 1);

// - functions section                                                                - //

/// Albedo-to-Marshak parameter `gamma = (1 - alpha) / (1 + alpha)`.
#[logic(open)]
pub fn marshak_gamma_real(alpha: Real) -> Real {
    pearlite! { (Real::from_int(1) - alpha) / (Real::from_int(1) + alpha) }
}

/// Determinant `det(K)` of `K = I + gamma * B * diag(s0, s2)` where `s0 = d / D0`, `s2 = d / D2`.
/// Matches `det(I + diag(s0, s2) * gamma * B)` in `ATOME-SPEC-02` by Sylvester's identity,
/// though `K` itself differs in off-diagonal entries (`k12 = gamma*b12*s2` vs `s0*gamma*b12`).
#[logic(open)]
pub fn marshak_det_k_real(gamma: Real, s0: Real, s2: Real) -> Real {
    pearlite! {
        let k11 = Real::from_int(1) + gamma * b11_real() * s0;
        let k12 = gamma * b12_real() * s2;
        let k21 = gamma * b21_real() * s0;
        let k22 = Real::from_int(1) + gamma * b22_real() * s2;
        k11 * k22 - k12 * k21
    }
}

/// Numerator `(wh11, wh12, wh21, wh22)` of `W * H = det(K)^(-1) * W * adj(K) * (gamma * B)`.
#[logic(open)]
pub fn marshak_wh_num_real(gamma: Real, s0: Real, s2: Real) -> (Real, Real, Real, Real) {
    pearlite! {
        let k11 = Real::from_int(1) + gamma * b11_real() * s0;
        let k12 = gamma * b12_real() * s2;
        let k21 = gamma * b21_real() * s0;
        let k22 = Real::from_int(1) + gamma * b22_real() * s2;
        let gb11 = gamma * b11_real();
        let gb12 = gamma * b12_real();
        let gb21 = gamma * b21_real();
        let gb22 = gamma * b22_real();
        let m11 = k22 * gb11 - k12 * gb21;
        let m12 = k22 * gb12 - k12 * gb22;
        let m21 = -k21 * gb11 + k11 * gb21;
        let m22 = -k21 * gb12 + k11 * gb22;
        (m11, m12, w22_real() * m21, w22_real() * m22)
    }
}

/// Proves `0 <= alpha <= 1 ==> 0 <= gamma <= 1`.
#[logic]
#[requires(Real::from_int(0) <= alpha && alpha <= Real::from_int(1))]
#[ensures(Real::from_int(0) <= marshak_gamma_real(alpha) && marshak_gamma_real(alpha) <= Real::from_int(1))]
pub fn marshak_gamma_bounds(alpha: Real) {}

/// Proves `det(K) >= 1` for all physical `gamma in [0, 1]` and `s0, s2 > 0`.
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures(marshak_det_k_real(gamma, s0, s2) >= Real::from_int(1))]
pub fn marshak_det_ge_one(gamma: Real, s0: Real, s2: Real) {
    proof_assert! {
        b11_real() > Real::from_int(0)
            && b22_real() > Real::from_int(0)
            && b11_real() * b22_real() - b12_real() * b21_real() > Real::from_int(0)
    };
}

/// Proves `W * H` is symmetric (`wh12 == wh21`) and positive semi-definite (`wh11 >= 0`, `wh22 >= 0`, `det >= 0`).
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures({
    let (wh11, wh12, wh21, wh22) = marshak_wh_num_real(gamma, s0, s2);
    wh12 == wh21
        && wh11 >= Real::from_int(0)
        && wh22 >= Real::from_int(0)
        && wh11 * wh22 - wh12 * wh21 >= Real::from_int(0)
})]
pub fn marshak_wh_sym_psd(gamma: Real, s0: Real, s2: Real) {}

/// Proves exact equivalence between unfactored `marshak_det_k_real` / `marshak_wh_num_real`
/// and the factored `gamma*B + gamma^2*det(B)*diag(s2, s0)` representation evaluated at runtime.
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures({
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let g2_det_b = gamma * gamma * det_b;
    let det_factored = Real::from_int(1)
        + gamma * (b11_real() * s0 + b22_real() * s2)
        + g2_det_b * s0 * s2;
    let (wh11, wh12, wh21, wh22) = marshak_wh_num_real(gamma, s0, s2);
    marshak_det_k_real(gamma, s0, s2) == det_factored
        && wh11 == gamma * b11_real() + g2_det_b * s2
        && wh12 == gamma * b12_real()
        && wh21 == w22_real() * (gamma * b21_real())
        && wh22 == w22_real() * (gamma * b22_real() + g2_det_b * s0)
})]
pub fn marshak_factored_form_equiv(gamma: Real, s0: Real, s2: Real) {}

/// Helper lemma: proves the rescaled Marshak denominator `den_scaled` satisfies
/// `den_scaled * (d0 * d2) == det_k` and `den_scaled >= det(B) > 0`.
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures({
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let den_scaled = u0 * u2 + b11_real() * v0 * u2 + b22_real() * u0 * v2 + det_b * v0 * v2;
    d0 >= one
        && d2 >= one
        && den_scaled >= det_b
        && den_scaled > Real::from_int(0)
        && den_scaled * (d0 * d2) == marshak_det_k_real(gamma, s0, s2)
})]
pub fn marshak_rescaled_den_equiv(gamma: Real, s0: Real, s2: Real) {
    marshak_factored_form_equiv(gamma, s0, s2);
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let den_scaled =
        u0 * u2 + b11_real() * v0 * u2 + b22_real() * u0 * v2 + det_b * v0 * v2;
    proof_assert! { d0 >= one && d2 >= one };
    proof_assert! { u0 * d0 == one && v0 * d0 == gamma * s0 && u0 + v0 == one };
    proof_assert! { u2 * d2 == one && v2 * d2 == gamma * s2 && u2 + v2 == one };
    proof_assert! { u0 > Real::from_int(0) && v0 >= Real::from_int(0) };
    proof_assert! { u2 > Real::from_int(0) && v2 >= Real::from_int(0) };
    proof_assert! { det_b > Real::from_int(0) && det_b <= b11_real() && det_b <= b22_real() && det_b <= one };
    proof_assert! {
        den_scaled - det_b
            == (one - det_b) * u0 * u2
                + (b11_real() - det_b) * v0 * u2
                + (b22_real() - det_b) * u0 * v2
    };
}

/// Helper lemma: proves the four rescaled Marshak numerator identities `n_ij * (d0 * d2) == wh_ij`.
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures({
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let scale = d0 * d2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let g0 = gamma * u0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let g2 = gamma * u2;
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let (wh11, wh12, wh21, wh22) = marshak_wh_num_real(gamma, s0, s2);
    (b11_real() * g0 * u2 + det_b * g0 * v2) * scale == wh11
        && (b12_real() * g0 * u2) * scale == wh12
        && (w22_real() * (b21_real() * u0 * g2)) * scale == wh21
        && (w22_real() * (b22_real() * u0 * g2 + det_b * v0 * g2)) * scale == wh22
})]
pub fn marshak_rescaled_num_equiv(gamma: Real, s0: Real, s2: Real) {
    marshak_factored_form_equiv(gamma, s0, s2);
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let g0 = gamma * u0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let g2 = gamma * u2;
    proof_assert! { d0 >= one && d2 >= one };
    proof_assert! { u0 * d0 == one && v0 * d0 == gamma * s0 && g0 * d0 == gamma };
    proof_assert! { u2 * d2 == one && v2 * d2 == gamma * s2 && g2 * d2 == gamma };
    proof_assert! { (g0 * u2) * (d0 * d2) == gamma && (g0 * v2) * (d0 * d2) == gamma * gamma * s2 };
    proof_assert! { (u0 * g2) * (d0 * d2) == gamma && (v0 * g2) * (d0 * d2) == gamma * gamma * s0 };
}

/// Helper lemma: elementary rational cancellation `(num / den) == (num * scale) / (den * scale)`
/// and scalar-factor pullout `c * (num / den) == (c * num) / den`.
#[logic]
#[requires(den > Real::from_int(0) && scale > Real::from_int(0))]
#[requires(num * scale == big_num && den * scale == big_den)]
#[ensures(num / den == big_num / big_den)]
pub fn marshak_ratio_cancel(
    num: Real,
    den: Real,
    scale: Real,
    big_num: Real,
    big_den: Real,
) {
    let q = num / den;
    proof_assert! { big_den > Real::from_int(0) };
    proof_assert! { q * den == num };
    proof_assert! { q * big_den == (q * den) * scale && q * big_den == big_num };
}

/// Helper lemma: `c * (num / den) == (c * num) / den` for `den > 0`.
#[logic]
#[requires(den > Real::from_int(0))]
#[ensures(c * (num / den) == (c * num) / den)]
pub fn marshak_mul_div(c: Real, num: Real, den: Real) {}

/// Proves that the overflow-free `(1 + gamma * s0) * (1 + gamma * s2)` rescaled representation
/// evaluated by `marshak_surface_matrix_f64` equals `marshak_wh_num_real / marshak_det_k_real`
/// identically over `Real`, with rescaled denominator bounded below by `det(B) = 15/64`.
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0) && s2 > Real::from_int(0))]
#[ensures({
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let g0 = gamma * u0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let g2 = gamma * u2;
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let den_scaled = u0 * u2 + b11_real() * v0 * u2 + b22_real() * u0 * v2 + det_b * v0 * v2;
    let det_k = marshak_det_k_real(gamma, s0, s2);
    let (wh11, wh12, wh21, wh22) = marshak_wh_num_real(gamma, s0, s2);
    let h00_s = (b11_real() * g0 * u2 + det_b * g0 * v2) / den_scaled;
    let h02_s = (b12_real() * g0 * u2) / den_scaled;
    let h20_s = (b21_real() * u0 * g2) / den_scaled;
    let h22_s = (b22_real() * u0 * g2 + det_b * v0 * g2) / den_scaled;
    den_scaled * (d0 * d2) == det_k
        && den_scaled >= det_b
        && h00_s == wh11 / det_k
        && h02_s == wh12 / det_k
        && w22_real() * h20_s == wh21 / det_k
        && w22_real() * h22_s == wh22 / det_k
})]
pub fn marshak_rescaled_equals_factored(gamma: Real, s0: Real, s2: Real) {
    marshak_rescaled_den_equiv(gamma, s0, s2);
    marshak_rescaled_num_equiv(gamma, s0, s2);
    let one = Real::from_int(1);
    let d0 = one + gamma * s0;
    let d2 = one + gamma * s2;
    let scale = d0 * d2;
    let u0 = one / d0;
    let v0 = (gamma * s0) / d0;
    let g0 = gamma * u0;
    let u2 = one / d2;
    let v2 = (gamma * s2) / d2;
    let g2 = gamma * u2;
    let det_b = b11_real() * b22_real() - b12_real() * b21_real();
    let den_scaled =
        u0 * u2 + b11_real() * v0 * u2 + b22_real() * u0 * v2 + det_b * v0 * v2;
    let det_k = marshak_det_k_real(gamma, s0, s2);
    let (wh11, wh12, wh21, wh22) = marshak_wh_num_real(gamma, s0, s2);
    let n00 = b11_real() * g0 * u2 + det_b * g0 * v2;
    let n02 = b12_real() * g0 * u2;
    let raw20 = b21_real() * u0 * g2;
    let raw22 = b22_real() * u0 * g2 + det_b * v0 * g2;
    let n20 = w22_real() * raw20;
    let n22 = w22_real() * raw22;
    proof_assert! { scale > Real::from_int(0) };
    marshak_ratio_cancel(n00, den_scaled, scale, wh11, det_k);
    marshak_ratio_cancel(n02, den_scaled, scale, wh12, det_k);
    marshak_ratio_cancel(n20, den_scaled, scale, wh21, det_k);
    marshak_ratio_cancel(n22, den_scaled, scale, wh22, det_k);
    marshak_mul_div(w22_real(), raw20, den_scaled);
    marshak_mul_div(w22_real(), raw22, den_scaled);
}

/// Proves exact P1 scalar Robin limit when second-moment coupling vanishes (`b12 = b21 = b22 = 0`).
#[logic]
#[requires(Real::from_int(0) <= gamma && gamma <= Real::from_int(1))]
#[requires(s0 > Real::from_int(0))]
#[ensures({
    let k11 = Real::from_int(1) + gamma * b11_real() * s0;
    let h00 = (gamma * b11_real()) / k11;
    k11 >= Real::from_int(1) && h00 >= Real::from_int(0) && h00 <= b11_real()
})]
pub fn marshak_p1_limit(gamma: Real, s0: Real) {}

/// Evaluates overflow-free rescaling `(1/(1+p), p/(1+p), gamma/(1+p))` for `p = gamma * d_ib / d`.
#[cfg(not(creusot))]
#[inline]
fn marshak_scale_component(gamma: f64, d: f64, d_ib: f64) -> (f64, f64, f64) {
    let s = d_ib / d;
    let p = if s.is_finite() {
        gamma * s
    } else {
        (gamma * d_ib) / d
    };
    if p.is_finite() {
        let denom = 1.0 + p;
        let u = 1.0 / denom;
        let v = p / denom;
        let g = gamma * u;
        (u, v, g)
    } else {
        // Thick-cell asymptotic limit: 1/(1 + gamma*s) -> 0, p/(1+p) -> 1, gamma/(1 + gamma*s) -> d / d_ib
        (0.0, 1.0, d / d_ib)
    }
}

/// Computes the 2x2 Marshak boundary matrix `H_{g,i,b} = K^(-1) * (gamma * B)` in `f64`
/// using the exact same `b11..b22` constants proved above and overflow-free `(1 + gamma*s_m)` rescaling.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `alpha` is outside `[0, 1]` or diffusion lengths are non-positive,
/// or `SolverErr::NonConverged` if numerical inversion fails finiteness/determinant bounds.
#[cfg(not(creusot))]
#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 yields identically zero Marshak matrix"
)]
pub fn marshak_surface_matrix_f64(
    alpha: f64,
    d0: f64,
    d2: f64,
    d_ib: f64,
) -> Result<[[f64; 2]; 2], SolverErr> {
    if !alpha.is_finite()
        || alpha < 0.0
        || alpha > 1.0
        || !d0.is_finite()
        || d0 <= 0.0
        || !d2.is_finite()
        || d2 <= 0.0
        || !d_ib.is_finite()
        || d_ib <= 0.0
    {
        return Err(SolverErr::InvalidInput(
            "invalid Marshak domain inputs (require alpha in [0,1], d0,d2,d_ib > 0)"
                .to_string(),
        ));
    }
    if alpha == 1.0 {
        return Ok([[0.0, 0.0], [0.0, 0.0]]);
    }
    let gamma = (1.0 - alpha) / (1.0 + alpha);
    let (u0, v0, g0) = marshak_scale_component(gamma, d0, d_ib);
    let (u2, v2, g2) = marshak_scale_component(gamma, d2, d_ib);

    let b11 = b11_f64();
    let b12 = b12_f64();
    let b21 = b21_f64();
    let b22 = b22_f64();
    let det_b = b11 * b22 - b12 * b21;

    // Rescaled by 1 / ((1 + gamma*s0) * (1 + gamma*s2)):
    //   den_scaled in [det_b, 1] = [15/64, 1] across all positive finite inputs.
    let den_scaled = u0 * u2 + b11 * v0 * u2 + b22 * u0 * v2 + det_b * v0 * v2;
    if !den_scaled.is_finite() || den_scaled < det_b - 1.0e-12 {
        return Err(SolverErr::NonConverged(
            "Marshak rescaled determinant guard violated".to_string(),
        ));
    }
    let inv_den = 1.0 / den_scaled;
    let h00 = (b11 * g0 * u2 + det_b * g0 * v2) * inv_den;
    let h02 = (b12 * g0 * u2) * inv_den;
    let h20 = (b21 * u0 * g2) * inv_den;
    let h22 = (b22 * u0 * g2 + det_b * v0 * g2) * inv_den;
    if !h00.is_finite() || !h02.is_finite() || !h20.is_finite() || !h22.is_finite() {
        return Err(SolverErr::NonConverged(
            "Marshak matrix entry non-finite".to_string(),
        ));
    }

    Ok([[h00, h02], [h20, h22]])
}

/// Computes the exact P1 scalar Marshak Robin coefficient `h00` in `f64`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `alpha` is outside `[0, 1]` or diffusion lengths are non-positive,
/// or `SolverErr::NonConverged` if `h00` is non-finite.
#[cfg(not(creusot))]
#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 yields identically zero scalar Robin coefficient"
)]
pub fn marshak_p1_robin_f64(alpha: f64, d0: f64, d_ib: f64) -> Result<f64, SolverErr> {
    if !alpha.is_finite()
        || alpha < 0.0
        || alpha > 1.0
        || !d0.is_finite()
        || d0 <= 0.0
        || !d_ib.is_finite()
        || d_ib <= 0.0
    {
        return Err(SolverErr::InvalidInput(
            "invalid P1 Marshak inputs (require alpha in [0,1], d0,d_ib > 0)".to_string(),
        ));
    }
    if alpha == 1.0 {
        return Ok(0.0);
    }
    let gamma = (1.0 - alpha) / (1.0 + alpha);
    let s0 = d_ib / d0;
    if !s0.is_finite() {
        return Ok(0.0);
    }
    let gb11 = gamma * b11_f64();
    let k11 = 1.0 + gb11 * s0;
    if !k11.is_finite() {
        return Ok(0.0);
    }
    let h00 = gb11 / k11;
    if !h00.is_finite() {
        return Err(SolverErr::NonConverged(
            "Marshak P1 result non-finite".to_string(),
        ));
    }
    Ok(h00)
}
