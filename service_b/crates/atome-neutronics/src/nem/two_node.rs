// SPDX-License-Identifier: MIT

//! 1D analytical `SP3` and `P1` two-node and boundary nodal expansion kernels.

use atome_kernel::marshak::{b11_f64, b12_f64, b21_f64, b22_f64};
use atome_mesh::BoundaryCond;

use crate::NeutronicsError;

// - structures section                                                               - //

/// Analytical 1D SP3 2x2 eigendecomposition `A = T * diag(lambda0_sq, lambda2_sq) * T^{-1}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sp3EigenModes {
    /// Smaller eigenvalue `lambda_0^2` (`>= 0.0`, strictly `> 0.0` when `sig_r > 0.0`) `[cm^-2]`.
    pub lambda0_sq: f64,
    /// Larger eigenvalue `lambda_2^2 > 0.0` `[cm^-2]`.
    pub lambda2_sq: f64,
    /// Spatial decay rate `sqrt(lambda_0^2)` `[cm^-1]`.
    pub lambda0: f64,
    /// Spatial decay rate `sqrt(lambda_2^2)` `[cm^-1]`.
    pub lambda2: f64,
    /// 2x2 eigenvector matrix `T` in row-major order `[t00, t01, t10, t11]`.
    pub t_mat: [f64; 4],
    /// 2x2 inverse eigenvector matrix `T^{-1}` in row-major order `[i00, i01, i10, i11]`.
    pub t_inv: [f64; 4],
}

// - functions section                                                                - //

/// Analytically diagonalizes the 1D SP3 2x2 operator
/// `A = [[Sig_r/D0, -2*Sig_r/D0], [-2*Sig_r/(5*D2), (4*Sig_r/5 + Sig_t2)/D2]]`
/// into real eigenvalues `lambda_0^2, lambda_2^2` and eigenvector matrices `T, T^{-1}`
/// with cancellation-free quadratic roots and a zero-`Sig_r` diffusion fallback.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if diffusion or cross-section inputs are non-finite or
/// out of physical domain (`d0 <= 0`, `d2 <= 0`, `sig_t2 <= 0`, `sig_r < 0`).
pub fn sp3_1d_eigen_modes(
    d0: f64,
    d2: f64,
    sig_r: f64,
    sig_t2: f64,
) -> Result<Sp3EigenModes, NeutronicsError> {
    if !d0.is_finite()
        || d0 <= 0.0
        || !d2.is_finite()
        || d2 <= 0.0
        || !sig_t2.is_finite()
        || sig_t2 <= 0.0
        || !sig_r.is_finite()
        || sig_r < 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid 1D SP3 eigendecomposition inputs (d0={d0}, d2={d2}, sig_r={sig_r}, sig_t2={sig_t2})"
        )));
    }
    if sig_r <= 1.0e-300 {
        let lam2_sq = sig_t2 / d2;
        return Ok(Sp3EigenModes {
            lambda0_sq: 0.0,
            lambda2_sq: lam2_sq,
            lambda0: 0.0,
            lambda2: lam2_sq.sqrt(),
            t_mat: [1.0, 0.0, 0.0, 1.0],
            t_inv: [1.0, 0.0, 0.0, 1.0],
        });
    }

    let a = sig_r / d0;
    let b = -2.0 * sig_r / d0;
    let c = -0.4 * sig_r / d2;
    let d = (0.8 * sig_r + sig_t2) / d2;

    let delta = a - d;
    let disc_sqrt = delta.hypot(2.0 * (b * c).sqrt());
    let lam2_sq = 0.5 * (a + d + disc_sqrt);
    let det_a = (sig_r * sig_t2) / (d0 * d2);
    let lam0_sq = (det_a / lam2_sq).max(0.0);

    let (t_mat, t_inv) = if delta <= 0.0 {
        let shift = f64::midpoint(-delta, disc_sqrt);
        let t10 = -c / shift;
        let t01 = b / shift;
        let det_t = 1.0 - t01 * t10;
        let inv = 1.0 / det_t;
        ([1.0, t01, t10, 1.0], [inv, -t01 * inv, -t10 * inv, inv])
    } else {
        let shift = f64::midpoint(delta, disc_sqrt);
        let t00 = -b / shift;
        let t11 = c / shift;
        let det_t = t00 * t11 - 1.0;
        let inv = 1.0 / det_t;
        ([t00, 1.0, 1.0, t11], [t11 * inv, -inv, -inv, t00 * inv])
    };

    Ok(Sp3EigenModes {
        lambda0_sq: lam0_sq,
        lambda2_sq: lam2_sq,
        lambda0: lam0_sq.sqrt(),
        lambda2: lam2_sq.sqrt(),
        t_mat,
        t_inv,
    })
}

// - structures section                                                               - //

/// Single-node 1D SP3 data along a face-normal direction `xi in [-d_cm, +d_cm]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemNode1d {
    /// Centroid-to-face half-width `d` `[cm]` (`dz / 2` axially, `d_tri` laterally).
    pub d_cm: f64,
    /// Zeroth-moment diffusion coefficient `D0` `[cm]`.
    pub d0: f64,
    /// Second-moment diffusion coefficient `D2` `[cm]`.
    pub d2: f64,
    /// Group removal cross section `Sig_r = Sig_t - Sig_s0(g->g)` `[cm^-1]`.
    pub sig_r: f64,
    /// Second-moment total cross section `Sig_t2` `[cm^-1]`.
    pub sig_t2: f64,
    /// Node-averaged composite zeroth-moment flux `phi0_hat`.
    pub phi0_hat: f64,
    /// Node-averaged second-moment flux `phi2`.
    pub phi2: f64,
    /// Isotropic source Legendre moments `[Q_0, Q_1, Q_2]` `[cm^-3 s^-1]`.
    pub q0_moments: [f64; 3],
    /// Zeroth-moment transverse leakage Legendre moments `[L_0, L_1, L_2]` `[cm^-3 s^-1]`.
    pub l0_moments: [f64; 3],
    /// Second-moment transverse leakage Legendre moments `[L2_0, L2_1, L2_2]` `[cm^-3 s^-1]`.
    pub l2_moments: [f64; 3],
}

/// Analytical interface currents and fluxes returned by the 1D SP3 nodal solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoNodeSp3Current {
    /// Interface zeroth-moment normal current `J_0^{NEM}` (directed from owner to neighbor).
    pub j0: f64,
    /// Interface second-moment normal current `J_2^{NEM}` (directed from owner to neighbor).
    pub j2: f64,
    /// Continuous interface composite zeroth-moment flux `phi0_hat_f`.
    pub phi0_hat_f: f64,
    /// Continuous interface second-moment flux `phi2_f`.
    pub phi2_f: f64,
}

// - functions section                                                                - //

/// Overflow-free evaluation of `(beta0, alpha0, alpha2)` for dimensionless root `kappa = lambda * d`:
/// - `beta0(k) = k * coth(k)`
/// - `alpha0(k) = (k * coth(k) - 1) / k^2`
/// - `alpha2(k) = (1 - 3 * alpha0(k)) / k^2`
#[inline]
pub(super) fn hyperbolic_basis_coeffs(kappa: f64) -> (f64, f64, f64) {
    let k2 = kappa * kappa;
    if kappa < 0.2 {
        // Taylor expansion avoids catastrophic cancellation in `(k coth k - 1)/k^2` and `(1 - 3*a0)/k^2`.
        let a0 = 1.0 / 3.0
            + k2 * (-1.0 / 45.0
                + k2 * (2.0 / 945.0 + k2 * (-1.0 / 4725.0 + k2 * (2.0 / 93_555.0))));
        let a2 = 1.0 / 15.0
            + k2 * (-2.0 / 315.0 + k2 * (1.0 / 1575.0 + k2 * (-2.0 / 31_185.0)));
        let b0 = 1.0 + k2 * a0;
        (b0, a0, a2)
    } else if kappa > 40.0 {
        // For `kappa > 40`, `exp(-2*kappa) < 2e-35`, so `coth(kappa) == 1.0` to full `f64` precision.
        let b0 = kappa;
        let a0 = (b0 - 1.0) / k2;
        let a2 = (1.0 - 3.0 * a0) / k2;
        (b0, a0, a2)
    } else {
        let e2 = (-2.0 * kappa).exp();
        let coth_k = (1.0 + e2) / (1.0 - e2);
        let b0 = kappa * coth_k;
        let a0 = (b0 - 1.0) / k2;
        let a2 = (1.0 - 3.0 * a0) / k2;
        (b0, a0, a2)
    }
}

/// Multiplies a row-major `2x2` matrix `m = [m00, m01, m10, m11]` by column vector `v`.
#[inline]
pub(super) fn mat2_vec(m: [f64; 4], v: [f64; 2]) -> [f64; 2] {
    [m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]]
}

/// Solves a `2x2` linear system `m * x = rhs` via Cramer's rule, rejecting non-finite or
/// near-singular determinants (`|det| <= 1e-300`).
#[inline]
pub(super) fn solve_2x2(
    m: [[f64; 2]; 2],
    rhs: [f64; 2],
) -> Result<[f64; 2], NeutronicsError> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if !det.is_finite() || det.abs() <= 1.0e-300 {
        return Err(NeutronicsError::NonConverged(
            "singular 2x2 nodal interface matrix".to_string(),
        ));
    }
    let inv = 1.0 / det;
    Ok([
        (m[1][1] * rhs[0] - m[0][1] * rhs[1]) * inv,
        (m[0][0] * rhs[1] - m[1][0] * rhs[0]) * inv,
    ])
}

// - structures section                                                               - //

/// Assembled 1D `SP3` interface data for one node side: surface conductance `K` `[1/cm]`
/// (`k_mat`) plus homogeneous (`k_e`) and particular (`d_t_g`) current terms.
pub(super) struct NodeInterfaceMatrices {
    pub(super) k_mat: [[f64; 2]; 2],
    pub(super) k_e: [f64; 2],
    pub(super) d_t_g: [f64; 2],
}

/// Flux-independent part of one node's 1D SP3 interface problem: the conductance matrix `K` plus
/// precomputed exact linear interface operators mapping `(phi0_hat, phi2, s0, s1, s2)` directly to
/// `v = K e - D T g_+` (which equals `K e + D T g_-` on the neighbor side with un-negated odd
/// moments). It depends only on `(D0, D2, Sig_r, Sig_t2, d)`, so an NLI solve evaluates it once
/// per material and half-width ([`NemStaticsCache`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct NodeStatics {
    pub(super) modes: Sp3EigenModes,
    pub(super) hyp0: (f64, f64, f64),
    pub(super) hyp2: (f64, f64, f64),
    pub(super) k_mat: [[f64; 2]; 2],
    pub(super) c_phi: [[f64; 2]; 2],
    pub(super) c_s0: [[f64; 2]; 2],
    pub(super) c_s1: [[f64; 2]; 2],
    pub(super) c_s2: [[f64; 2]; 2],
    pub(super) c_q1: [f64; 2],
    pub(super) c_q2: [f64; 2],
    pub(super) inv_d0: f64,
    pub(super) inv_d2: f64,
    pub(super) r0: f64,
    pub(super) r2: f64,
    pub(super) d2_sq: f64,
}

// - functions section                                                                - //

/// Multiplies two `2x2` matrices stored as row arrays `[[a00, a01], [a10, a11]]`.
#[inline]
pub(super) fn mul_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Precomputes the flux-independent [`NodeStatics`] interface operators for a single node
/// from `(d0, d2)` `[cm]`, removal/second-order total XS `(sig_r, sig_t2)` `[cm^-1]`, and
/// half-width `d` `[cm]`.
pub(super) fn node_statics(
    d0: f64,
    d2: f64,
    sig_r: f64,
    sig_t2: f64,
    d: f64,
) -> Result<NodeStatics, NeutronicsError> {
    if !d.is_finite() || d <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid nodal half-width d_cm={d}"
        )));
    }
    let modes = sp3_1d_eigen_modes(d0, d2, sig_r, sig_t2)?;
    let hyp0 = hyperbolic_basis_coeffs(modes.lambda0 * d);
    let hyp2 = hyperbolic_basis_coeffs(modes.lambda2 * d);
    let (b0_0, a0_0, a2_0) = hyp0;
    let (b0_2, a0_2, a2_2) = hyp2;
    let t = modes.t_mat;
    let ti = modes.t_inv;
    let r0 = d0 / d;
    let r2 = d2 / d;
    let k00 = r0 * (t[0] * b0_0 * ti[0] + t[1] * b0_2 * ti[2]);
    let k01 = r0 * (t[0] * b0_0 * ti[1] + t[1] * b0_2 * ti[3]);
    let k10 = r2 * (t[2] * b0_0 * ti[0] + t[3] * b0_2 * ti[2]);
    let k11 = r2 * (t[2] * b0_0 * ti[1] + t[3] * b0_2 * ti[3]);
    let k_mat = [[k00, k01], [k10, k11]];
    let inv_d0 = 1.0 / d0;
    let inv_d2 = 1.0 / d2;
    let d2_sq = d * d;

    let t_2x2 = [[t[0], t[1]], [t[2], t[3]]];
    let ti_2x2 = [[ti[0], ti[1]], [ti[2], ti[3]]];
    let s_inv = [
        [ti[0] * inv_d0, ti[1] * inv_d2],
        [ti[2] * inv_d0, ti[3] * inv_d2],
    ];
    let kt = mul_2x2(k_mat, t_2x2);
    let dt = [[r0 * t[0], r0 * t[1]], [r2 * t[2], r2 * t[3]]];
    let lam0 = modes.lambda0_sq;
    let lam2 = modes.lambda2_sq;

    let m_phi = [
        [
            kt[0][0] * (1.0 + d2_sq * lam0 * a0_0) - dt[0][0] * (d2_sq * lam0),
            kt[0][1] * (1.0 + d2_sq * lam2 * a0_2) - dt[0][1] * (d2_sq * lam2),
        ],
        [
            kt[1][0] * (1.0 + d2_sq * lam0 * a0_0) - dt[1][0] * (d2_sq * lam0),
            kt[1][1] * (1.0 + d2_sq * lam2 * a0_2) - dt[1][1] * (d2_sq * lam2),
        ],
    ];
    let m_s0 = [
        [
            dt[0][0] * d2_sq - kt[0][0] * (d2_sq * a0_0),
            dt[0][1] * d2_sq - kt[0][1] * (d2_sq * a0_2),
        ],
        [
            dt[1][0] * d2_sq - kt[1][0] * (d2_sq * a0_0),
            dt[1][1] * d2_sq - kt[1][1] * (d2_sq * a0_2),
        ],
    ];
    let m_s1 = [
        [dt[0][0] * (d2_sq * a0_0), dt[0][1] * (d2_sq * a0_2)],
        [dt[1][0] * (d2_sq * a0_0), dt[1][1] * (d2_sq * a0_2)],
    ];
    let m_s2 = [
        [kt[0][0] * (d2_sq * a2_0), kt[0][1] * (d2_sq * a2_2)],
        [kt[1][0] * (d2_sq * a2_0), kt[1][1] * (d2_sq * a2_2)],
    ];
    let c_phi = mul_2x2(m_phi, ti_2x2);
    let c_s0 = mul_2x2(m_s0, s_inv);
    let c_s1 = mul_2x2(m_s1, s_inv);
    let c_s2 = mul_2x2(m_s2, s_inv);
    let c_q1 = [c_s1[0][0] - 0.4 * c_s1[0][1], c_s1[1][0] - 0.4 * c_s1[1][1]];
    let c_q2 = [c_s2[0][0] - 0.4 * c_s2[0][1], c_s2[1][0] - 0.4 * c_s2[1][1]];

    Ok(NodeStatics {
        modes,
        hyp0,
        hyp2,
        k_mat,
        c_phi,
        c_s0,
        c_s1,
        c_s2,
        c_q1,
        c_q2,
        inv_d0,
        inv_d2,
        r0,
        r2,
        d2_sq,
    })
}

// - structures section                                                               - //

/// Compact flux-independent SP3 node interface coefficients (`176 B` vs `352 B` [`NodeStatics`]),
/// holding only the fields accessed in the hot `D_hat` update loop for 2x higher L1 cache density.
#[derive(Clone, Copy, Debug)]
pub(super) struct FastNodeStatics {
    pub(super) k_mat: [[f64; 2]; 2],
    pub(super) c_phi: [[f64; 2]; 2],
    pub(super) c_s0: [[f64; 2]; 2],
    pub(super) c_s1: [[f64; 2]; 2],
    pub(super) c_s2: [[f64; 2]; 2],
    pub(super) c_q1: [f64; 2],
    pub(super) c_q2: [f64; 2],
}

impl From<NodeStatics> for FastNodeStatics {
    // required functions
    #[inline]
    fn from(s: NodeStatics) -> Self {
        Self {
            k_mat: s.k_mat,
            c_phi: s.c_phi,
            c_s0: s.c_s0,
            c_s1: s.c_s1,
            c_s2: s.c_s2,
            c_q1: s.c_q1,
            c_q2: s.c_q2,
        }
    }
}

// - functions section                                                                - //

/// Evaluates the transverse-leakage-independent part of `v = K e - D T g_+` directly from
/// precomputed [`FastNodeStatics`].
#[inline]
pub(super) fn node_v_base_from_statics(
    st: &FastNodeStatics,
    p0h: f64,
    p2: f64,
    q0: f64,
    q1: f64,
    q2: f64,
) -> [f64; 2] {
    let q2_src = -0.4 * q0;
    [
        st.c_phi[0][0] * p0h
            + st.c_phi[0][1] * p2
            + st.c_s0[0][0] * q0
            + st.c_s0[0][1] * q2_src
            + st.c_q1[0] * q1
            + st.c_q2[0] * q2,
        st.c_phi[1][0] * p0h
            + st.c_phi[1][1] * p2
            + st.c_s0[1][0] * q0
            + st.c_s0[1][1] * q2_src
            + st.c_q1[1] * q1
            + st.c_q2[1] * q2,
    ]
}

/// Adds flat transverse-leakage contribution `-C_{s0} [l0_0, l2_0]` to `v_base`.
#[inline]
pub(super) fn node_v_add_tl_flat(
    st: &FastNodeStatics,
    base: [f64; 2],
    l0_0: f64,
    l2_0: f64,
) -> [f64; 2] {
    [
        base[0] - (st.c_s0[0][0] * l0_0 + st.c_s0[0][1] * l2_0),
        base[1] - (st.c_s0[1][0] * l0_0 + st.c_s0[1][1] * l2_0),
    ]
}

/// Adds quadratic transverse-leakage contribution `-C_{s0} l_0 - C_{s1} l_1 - C_{s2} l_2` to `v_base`.
#[inline]
pub(super) fn node_v_add_tl_quad(
    st: &FastNodeStatics,
    base: [f64; 2],
    l0: [f64; 3],
    l2: [f64; 3],
) -> [f64; 2] {
    [
        base[0]
            - (st.c_s0[0][0] * l0[0] + st.c_s0[0][1] * l2[0])
            - (st.c_s1[0][0] * l0[1] + st.c_s1[0][1] * l2[1])
            - (st.c_s2[0][0] * l0[2] + st.c_s2[0][1] * l2[2]),
        base[1]
            - (st.c_s0[1][0] * l0[0] + st.c_s0[1][1] * l2[0])
            - (st.c_s1[1][0] * l0[1] + st.c_s1[1][1] * l2[1])
            - (st.c_s2[1][0] * l0[2] + st.c_s2[1][1] * l2[2]),
    ]
}

/// Fused flat-TL `v_side` from [`FastNodeStatics`] combining `(q0 - l0_0, -0.4*q0 - l2_0)` into a
/// single 2x2 multiply (4 fewer multiplies per side-group and zero reads of `c_s1`/`c_s2`).
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "fused flat-TL SP3 node interface source evaluation on hot path"
)]
pub(super) fn node_v_flat_from_statics(
    st: &FastNodeStatics,
    p0h: f64,
    p2: f64,
    q0: f64,
    q1: f64,
    q2: f64,
    l0_0: f64,
    l2_0: f64,
) -> [f64; 2] {
    let s0_0 = q0 - l0_0;
    let s0_2 = -0.4 * q0 - l2_0;
    [
        st.c_phi[0][0] * p0h
            + st.c_phi[0][1] * p2
            + st.c_s0[0][0] * s0_0
            + st.c_s0[0][1] * s0_2
            + st.c_q1[0] * q1
            + st.c_q2[0] * q2,
        st.c_phi[1][0] * p0h
            + st.c_phi[1][1] * p2
            + st.c_s0[1][0] * s0_0
            + st.c_s0[1][1] * s0_2
            + st.c_q1[1] * q1
            + st.c_q2[1] * q2,
    ]
}

/// Fused quadratic-TL `v_side` from [`FastNodeStatics`].
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "fused quadratic-TL SP3 node interface source evaluation on hot path"
)]
pub(super) fn node_v_quad_from_statics(
    st: &FastNodeStatics,
    p0h: f64,
    p2: f64,
    q0: f64,
    q1: f64,
    q2: f64,
    l0: [f64; 3],
    l2: [f64; 3],
) -> [f64; 2] {
    let s0_0 = q0 - l0[0];
    let s0_2 = -0.4 * q0 - l2[0];
    [
        st.c_phi[0][0] * p0h
            + st.c_phi[0][1] * p2
            + st.c_s0[0][0] * s0_0
            + st.c_s0[0][1] * s0_2
            + st.c_q1[0] * q1
            + st.c_q2[0] * q2
            - (st.c_s1[0][0] * l0[1] + st.c_s1[0][1] * l2[1])
            - (st.c_s2[0][0] * l0[2] + st.c_s2[0][1] * l2[2]),
        st.c_phi[1][0] * p0h
            + st.c_phi[1][1] * p2
            + st.c_s0[1][0] * s0_0
            + st.c_s0[1][1] * s0_2
            + st.c_q1[1] * q1
            + st.c_q2[1] * q2
            - (st.c_s1[1][0] * l0[1] + st.c_s1[1][1] * l2[1])
            - (st.c_s2[1][0] * l0[2] + st.c_s2[1][1] * l2[2]),
    ]
}

/// Division-free two-node SP3 interface current using precomputed `(K_own + K_nei)^{-1}`.
#[inline]
pub(super) fn two_node_from_pair_inv(
    k_own: [[f64; 2]; 2],
    k_sum_inv: [[f64; 2]; 2],
    v_own: [f64; 2],
    v_nei: [f64; 2],
) -> TwoNodeSp3Current {
    let r0 = v_own[0] + v_nei[0];
    let r1 = v_own[1] + v_nei[1];
    let p0_f = k_sum_inv[0][0] * r0 + k_sum_inv[0][1] * r1;
    let p2_f = k_sum_inv[1][0] * r0 + k_sum_inv[1][1] * r1;
    let j0 = v_own[0] - (k_own[0][0] * p0_f + k_own[0][1] * p2_f);
    let j2 = v_own[1] - (k_own[1][0] * p0_f + k_own[1][1] * p2_f);
    TwoNodeSp3Current {
        j0,
        j2,
        phi0_hat_f: p0_f,
        phi2_f: p2_f,
    }
}

/// Boundary closure directly from precomputed `K_own` and `v_own = K e - D T g_+`.
#[inline]
pub(super) fn boundary_from_v(
    k_mat: [[f64; 2]; 2],
    v_own: [f64; 2],
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    boundary_from_interface(
        &NodeInterfaceMatrices {
            k_mat,
            k_e: v_own,
            d_t_g: [0.0, 0.0],
        },
        bc,
        group,
        n_groups,
    )
}

/// Flux-dependent completion of [`NodeStatics`] for one node: the source / leakage particular
/// solution and the interface terms `K e` and `D T g` (zero divisions on the hot path).
#[inline]
pub(super) fn node_interface_from_statics(
    node: &NemNode1d,
    st: &NodeStatics,
    at_plus_face: bool,
) -> NodeInterfaceMatrices {
    let modes = &st.modes;
    let d2_sq = st.d2_sq;
    let psi_bar = mat2_vec(modes.t_inv, [node.phi0_hat, node.phi2]);
    let inv_d0 = st.inv_d0;
    let inv_d2 = st.inv_d2;

    let mut q_tilde = [[0.0_f64; 3]; 2];
    for (m, (&qm, (&lm0, &lm2))) in node
        .q0_moments
        .iter()
        .zip(node.l0_moments.iter().zip(node.l2_moments.iter()))
        .enumerate()
    {
        let s0 = qm - lm0;
        let s2 = -0.4 * qm - lm2;
        let qt = mat2_vec(modes.t_inv, [s0 * inv_d0, s2 * inv_d2]);
        q_tilde[0][m] = qt[0];
        q_tilde[1][m] = qt[1];
    }

    let (_, a0_0, a2_0) = st.hyp0;
    let (_, a0_2, a2_2) = st.hyp2;

    let e0 = psi_bar[0]
        + d2_sq * (modes.lambda0_sq * psi_bar[0] - q_tilde[0][0]) * a0_0
        + d2_sq * q_tilde[0][2] * a2_0;
    let e2 = psi_bar[1]
        + d2_sq * (modes.lambda2_sq * psi_bar[1] - q_tilde[1][0]) * a0_2
        + d2_sq * q_tilde[1][2] * a2_2;

    let sign = if at_plus_face { 1.0 } else { -1.0 };
    let g0 = sign * d2_sq * (modes.lambda0_sq * psi_bar[0] - q_tilde[0][0])
        - d2_sq * q_tilde[0][1] * a0_0;
    let g2 = sign * d2_sq * (modes.lambda2_sq * psi_bar[1] - q_tilde[1][0])
        - d2_sq * q_tilde[1][1] * a0_2;

    let t = modes.t_mat;
    let [[k00, k01], [k10, k11]] = st.k_mat;
    let te = mat2_vec(t, [e0, e2]);
    let k_e = [k00 * te[0] + k01 * te[1], k10 * te[0] + k11 * te[1]];
    let tg = mat2_vec(t, [g0, g2]);
    let d_t_g = [st.r0 * tg[0], st.r2 * tg[1]];

    NodeInterfaceMatrices {
        k_mat: st.k_mat,
        k_e,
        d_t_g,
    }
}

/// Builds [`NodeInterfaceMatrices`] directly from node parameters without an external cache
/// (`at_plus_face = true` for owner `+d`, `false` for neighbor `-d`).
pub(super) fn build_node_interface_matrices(
    node: &NemNode1d,
    at_plus_face: bool,
) -> Result<NodeInterfaceMatrices, NeutronicsError> {
    let st = node_statics(node.d0, node.d2, node.sig_r, node.sig_t2, node.d_cm)?;
    Ok(node_interface_from_statics(node, &st, at_plus_face))
}

/// Solves the coupled 1D SP3 Helmholtz ODEs across an interior face `(owner -> neighbor)`
/// using the exact hyperbolic basis `(cosh, sinh)` plus quadratic source and transverse-leakage
/// polynomials, enforcing continuity of `(phi0_hat, phi2)` and `(J0, J2)`.
///
/// # Errors
/// Returns [`NeutronicsError`] if nodal metrics/cross sections fail domain checks or the interface matrix is singular.
pub fn solve_two_node_sp3_current(
    owner: &NemNode1d,
    neighbor: &NemNode1d,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    let m_own = build_node_interface_matrices(owner, true)?;
    let m_nei = build_node_interface_matrices(neighbor, false)?;
    two_node_from_interfaces(&m_own, &m_nei)
}

/// Interface flux continuity and owner-side currents of two assembled node interfaces.
pub(super) fn two_node_from_interfaces(
    m_own: &NodeInterfaceMatrices,
    m_nei: &NodeInterfaceMatrices,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    let lhs = [
        [
            m_own.k_mat[0][0] + m_nei.k_mat[0][0],
            m_own.k_mat[0][1] + m_nei.k_mat[0][1],
        ],
        [
            m_own.k_mat[1][0] + m_nei.k_mat[1][0],
            m_own.k_mat[1][1] + m_nei.k_mat[1][1],
        ],
    ];
    let rhs = [
        m_own.k_e[0] + m_nei.k_e[0] - m_own.d_t_g[0] + m_nei.d_t_g[0],
        m_own.k_e[1] + m_nei.k_e[1] - m_own.d_t_g[1] + m_nei.d_t_g[1],
    ];
    let phi_f = solve_2x2(lhs, rhs)?;
    let j0 = m_own.k_e[0]
        - (m_own.k_mat[0][0] * phi_f[0] + m_own.k_mat[0][1] * phi_f[1])
        - m_own.d_t_g[0];
    let j2 = m_own.k_e[1]
        - (m_own.k_mat[1][0] * phi_f[0] + m_own.k_mat[1][1] * phi_f[1])
        - m_own.d_t_g[1];

    Ok(TwoNodeSp3Current {
        j0,
        j2,
        phi0_hat_f: phi_f[0],
        phi2_f: phi_f[1],
    })
}

/// Solves the 1D SP3 Helmholtz ODE on an external boundary node `owner` subject to the exact
/// Marshak SP3 boundary condition (`atome_kernel::marshak`) or homogeneous Dirichlet condition.
///
/// # Errors
/// Returns [`NeutronicsError`] if boundary data, albedo index, or node parameters fail validation.
pub fn solve_boundary_sp3_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    let m_own = build_node_interface_matrices(owner, true)?;
    boundary_from_interface(&m_own, bc, group, n_groups)
}

/// Boundary-condition closure of an assembled owner node interface.
#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 produces identically zero boundary currents"
)]
pub(super) fn boundary_from_interface(
    m_own: &NodeInterfaceMatrices,
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    match bc {
        BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            if !alpha.is_finite() || alpha < 0.0 || alpha > 1.0 {
                return Err(NeutronicsError::InvalidInput(format!(
                    "invalid Marshak albedo {alpha}"
                )));
            }
            if alpha == 1.0 {
                let phi_f = solve_2x2(
                    m_own.k_mat,
                    [m_own.k_e[0] - m_own.d_t_g[0], m_own.k_e[1] - m_own.d_t_g[1]],
                )?;
                return Ok(TwoNodeSp3Current {
                    j0: 0.0,
                    j2: 0.0,
                    phi0_hat_f: phi_f[0],
                    phi2_f: phi_f[1],
                });
            }
            let gamma = (1.0 - alpha) / (1.0 + alpha);
            let gb = [
                [gamma * b11_f64(), gamma * b12_f64()],
                [gamma * b21_f64(), gamma * b22_f64()],
            ];
            let lhs = [
                [m_own.k_mat[0][0] + gb[0][0], m_own.k_mat[0][1] + gb[0][1]],
                [m_own.k_mat[1][0] + gb[1][0], m_own.k_mat[1][1] + gb[1][1]],
            ];
            let rhs = [m_own.k_e[0] - m_own.d_t_g[0], m_own.k_e[1] - m_own.d_t_g[1]];
            let phi_f = solve_2x2(lhs, rhs)?;
            let j0 = gb[0][0] * phi_f[0] + gb[0][1] * phi_f[1];
            let j2 = gb[1][0] * phi_f[0] + gb[1][1] * phi_f[1];
            Ok(TwoNodeSp3Current {
                j0,
                j2,
                phi0_hat_f: phi_f[0],
                phi2_f: phi_f[1],
            })
        }
        BoundaryCond::DirichletZero => Ok(TwoNodeSp3Current {
            j0: m_own.k_e[0] - m_own.d_t_g[0],
            j2: m_own.k_e[1] - m_own.d_t_g[1],
            phi0_hat_f: 0.0,
            phi2_f: 0.0,
        }),
        BoundaryCond::MmsFlux(vals) => {
            let (g0, g2) = if vals.len() == 2 * n_groups {
                (vals[2 * group], vals[2 * group + 1])
            } else if vals.len() == n_groups {
                (vals[group], 0.0)
            } else {
                return Err(NeutronicsError::InvalidInput(
                    "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                ));
            };
            let j0 = m_own.k_e[0]
                - (m_own.k_mat[0][0] * g0 + m_own.k_mat[0][1] * g2)
                - m_own.d_t_g[0];
            let j2 = m_own.k_e[1]
                - (m_own.k_mat[1][0] * g0 + m_own.k_mat[1][1] * g2)
                - m_own.d_t_g[1];
            Ok(TwoNodeSp3Current {
                j0,
                j2,
                phi0_hat_f: g0,
                phi2_f: g2,
            })
        }
    }
}

/// Scalar 1D `P1` equivalent of `build_node_interface_matrices`, returning `(k, k * e0, d_t_g0)`
/// for half-width `d_cm` `[cm]` (`at_plus_face = true` for owner, `false` for neighbor).
pub(super) fn build_node_p1_scalar(
    node: &NemNode1d,
    at_plus_face: bool,
) -> (f64, f64, f64) {
    let d = node.d_cm;
    let d2_sq = d * d;
    let lam_sq = node.sig_r / node.d0;
    let lam = lam_sq.sqrt();
    let (b0, a0, a2) = hyperbolic_basis_coeffs(lam * d);
    let q0_t = (node.q0_moments[0] - node.l0_moments[0]) / node.d0;
    let q1_t = (node.q0_moments[1] - node.l0_moments[1]) / node.d0;
    let q2_t = (node.q0_moments[2] - node.l0_moments[2]) / node.d0;
    let e0 =
        node.phi0_hat + d2_sq * (lam_sq * node.phi0_hat - q0_t) * a0 + d2_sq * q2_t * a2;
    let sign = if at_plus_face { 1.0 } else { -1.0 };
    let g0 = sign * d2_sq * (lam_sq * node.phi0_hat - q0_t) - d2_sq * q1_t * a0;
    let k = (node.d0 / d) * b0;
    (k, k * e0, (node.d0 / d) * g0)
}

/// Solves the coupled 1D `P1` diffusion equation across an interior face `(owner -> neighbor)`,
/// returning `j0`, `phi0_hat_f`, and zeroed `SP3` second-moment fields.
pub(super) fn solve_two_node_p1_current(
    owner: &NemNode1d,
    neighbor: &NemNode1d,
) -> TwoNodeSp3Current {
    let (k_o, ke_o, dg_o) = build_node_p1_scalar(owner, true);
    let (k_n, ke_n, dg_n) = build_node_p1_scalar(neighbor, false);
    let phi_f = (ke_o + ke_n - dg_o + dg_n) / (k_o + k_n);
    let j0 = ke_o - k_o * phi_f - dg_o;
    TwoNodeSp3Current {
        j0,
        j2: 0.0,
        phi0_hat_f: phi_f,
        phi2_f: 0.0,
    }
}

/// Solves the 1D `P1` Helmholtz ODE on an external boundary node with `Albedo` or
/// `DirichletZero` closure (rejects `BoundaryCond::MmsFlux`).
#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 yields identically zero boundary current"
)]
pub(super) fn solve_boundary_p1_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    let (k_o, ke_o, dg_o) = build_node_p1_scalar(owner, true);
    match bc {
        BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            if !alpha.is_finite() || alpha < 0.0 || alpha > 1.0 {
                return Err(NeutronicsError::InvalidInput(format!(
                    "invalid Marshak albedo {alpha}"
                )));
            }
            if alpha == 1.0 {
                return Ok(TwoNodeSp3Current {
                    j0: 0.0,
                    j2: 0.0,
                    phi0_hat_f: (ke_o - dg_o) / k_o,
                    phi2_f: 0.0,
                });
            }
            let gamma = (1.0 - alpha) / (1.0 + alpha);
            let gb00 = gamma * b11_f64();
            let phi_f = (ke_o - dg_o) / (k_o + gb00);
            Ok(TwoNodeSp3Current {
                j0: gb00 * phi_f,
                j2: 0.0,
                phi0_hat_f: phi_f,
                phi2_f: 0.0,
            })
        }
        BoundaryCond::DirichletZero => Ok(TwoNodeSp3Current {
            j0: ke_o - dg_o,
            j2: 0.0,
            phi0_hat_f: 0.0,
            phi2_f: 0.0,
        }),
        BoundaryCond::MmsFlux(_) => Err(NeutronicsError::InvalidInput(
            "TrigonalNemSolver does not support BoundaryCond::MmsFlux".to_string(),
        )),
    }
}
