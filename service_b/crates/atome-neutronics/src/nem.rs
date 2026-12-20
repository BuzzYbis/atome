// SPDX-License-Identifier: MIT

//! Level 2 Trigonal-Z Nodal `SP3` & `P1` solver via Nonlinear Nodal-Equivalence Iteration (`NLI`),
//! exact 1D hyperbolic + quadratic two-node nodal solver, exact algebraic discrete adjoint,
//! and bilinear forward-adjoint rod-cusping macroscopic cross-section blending
//! (`ATOME-SPEC-02` Sec. 1.3, Duerigen & Fridman 2012, Beckert & Grundmann 2008).
//!
//! # Architecture & Data Flow
//! - **1D analytical two-node kernel** ([`sp3_1d_eigen_modes`], [`solve_two_node_sp3_current`],
//!   [`solve_boundary_sp3_current`]): solves coupled `SP3` (or scalar `P1`) 1D Helmholtz ODEs
//!   with exact `cosh`/`sinh` basis functions, precomputed flux-independent `NodeStatics` /
//!   `FastNodeStatics` operators, and `(K_own + K_nei)^{-1}` tables in `NemStaticsCache`.
//! - **Mesh topology & transverse leakage** (`NemMeshTopo`, `reconstruct_tl_l0_l2_all_groups`,
//!   `reconstruct_legendre_moments_m12_all_groups`): builds collinear/triangular directional
//!   supports and positivity-limited quadratic Legendre moments with material-similarity and
//!   monotone soft-saturation jump weights.
//! - **Tiled `D_hat` updates & M-matrix conditioning** (`DhatState`, `perform_dhat_update`,
//!   `interior_dhat_targets`, `boundary_dhat_targets`): runs 4-pass parallel updates in
//!   `DHAT_TILE` (`48`-face) tiles with adaptive per-face relaxation (`adaptive_face_omega`),
//!   pole-free `C31`/`pCMFD` conditioning clamps, and non-reentrant boundary guards, writing
//!   packed `[tile][group][local_f]` records into `asm_packed`.
//! - **Compact operator & within-group Krylov sweeps** (`CompactNemBsr`, [`NodalOperator`],
//!   `FlatScatter`): omits structurally zero off-diagonal `b[1]` entries on `SP3` face blocks
//!   (`28 B/nnz` vs `36 B/nnz`) and solves non-symmetric `M_{gg}^{NEM}` via right-preconditioned
//!   `BiCGSTAB` (with automatic `GMRES(m)` fallback) using deterministic 4-slab parallel dots.
//! - **1G-`CMFD` `NLI` outer loop & selective tail refinement** (`Nem1gCmfdAccel`,
//!   `TrigonalNemSolver::run_nli_cmfd_loop`, `run_selective_dhat_burst`): interleaves
//!   `ILU(0)`-preconditioned (or offloaded) 1G coarse eigensolves with `D_hat` updates, a `C28`
//!   damping ladder, and inner active-group refinement bursts before final full-group checks.
//! - **Warm-start seeding, frozen adjoint & kinetics** ([`NemMeshSetup`], [`NemWarmState`],
//!   `TrigonalNemSolver::solve_adjoint`, [`compute_nodal_kinetics_params`]): reuses geometry
//!   and converged `D_hat` state across coupled steps, lazily builds exact algebraic transposes
//!   `((M^{NEM})^T, F^T)`, and evaluates effective delayed-neutron kinetics parameters.
//! - **Bilinear rod-cusping blending** ([`blend_partial_rod_macro_xs`]): solves a 16-subcell
//!   1D forward/adjoint `TDMA` problem across partially rodded tip cells to eliminate cusping.

use crate::NeutronicsError;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::aggregate::{block_aggregate_count, block_aggregate_of};
use atome_kernel::bsr::find_bsr_entry;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_kernel::csr::csr_row_range;
use atome_kernel::damping::{
    damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_kernel::marshak::{
    b11_f64, b12_f64, b21_f64, b22_f64, marshak_p1_robin_f64, marshak_surface_matrix_f64,
};
use atome_kernel::nodal::{prism_face_slot, tri_in_hex_neighbor};
use atome_kernel::tdma::solve_tdma_f64;
use atome_kernel::transpose::reverse_group_index;
use atome_kernel::wielandt::{
    wielandt_cs_f64, wielandt_delta_min_f64, wielandt_shift_f64, wielandt_shift_raise_f64,
};
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};

use crate::cmfd::coarse_iter::{
    CoarseEigenSolver, CoarseOutcome, CoarseRequest, CoarseSystem,
};
use crate::eigen::{EigenSolution, KineticsParams};
use crate::krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, dot, eisenstat_walker_tol,
    gmres_matrix_free, p1_matvec, sp3_matvec,
};
use crate::sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_within_group_with_pattern,
};

// - enumerations section                                                             - //

/// Spatial polynomial order of the transverse-leakage approximation inside 1D nodal equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransverseLeakageOrder {
    /// Constant (flat) transverse leakage within each nodal prism.
    Flat,
    /// Quadratic Legendre polynomial transverse leakage fitted across neighboring nodes.
    Quadratic,
}

/// Spatial axes on which nonlinear nodal `D_hat` coupling corrections are applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NodalAxisMode {
    /// Apply nodal `D_hat` equivalence on all faces (3D axial + lateral).
    #[default]
    Full3d,
    /// Apply nodal `D_hat` equivalence on axial faces only (keep FVM laterally).
    AxialOnly,
    /// Apply nodal `D_hat` equivalence on lateral faces only (keep FVM axially).
    RadialOnly,
}

/// Non-symmetric within-group Krylov linear solver for `M_{gg}^{NEM}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodalKrylovSolver {
    /// Right-preconditioned restarted `GMRES(m)` (immune to `BiCGSTAB` breakdowns).
    Gmres,
    /// Right-preconditioned zero-alloc `BiCGSTAB` with automatic `GMRES(m)` fallback (default).
    BiCgStab,
}

// - structures section                                                               - //

/// Runtime configuration for Level 2 Trigonal-Z NEM eigenvalue and adjoint solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrigonalNemConfig {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Transverse-leakage polynomial order (`Flat` or `Quadratic`).
    pub tl_order: TransverseLeakageOrder,
    /// Spatial axes on which nodal `D_hat` coupling is active (`Full3d`, `AxialOnly`, or `RadialOnly`).
    pub axis_mode: NodalAxisMode,
    /// Non-symmetric within-group linear solver (`Gmres` or `BiCgStab`).
    pub krylov_solver: NodalKrylovSolver,
    /// SPD FVM preconditioner kind used to precondition `M_{gg}^{NEM}`.
    pub precond: PrecondKind,
    /// Whether thermal upscatter Gauss-Seidel sweeps are enabled.
    pub allow_upscatter: bool,
    /// Maximum outer Wielandt / power eigenvalue iterations.
    pub max_outer: usize,
    /// Maximum inner Krylov iterations per within-group solve.
    pub max_inner: usize,
    /// Restart subspace size for within-group and Wielandt `GMRES(m)`.
    pub gmres_restart: usize,
    /// Number of unshifted power warmup steps inside Wielandt solves.
    pub wielandt_warm: usize,
    /// Minimum Wielandt shift margin `delta_min`.
    pub wielandt_delta_min: f64,
    /// Adaptive Wielandt shift factor `c_s`.
    pub wielandt_cs: f64,
    /// Number of outer eigenvalue iterations between `D_hat` nodal coupling updates.
    pub nodal_update_every: usize,
    /// Maximum number of nonlinear nodal `D_hat` update cycles.
    pub max_nodal_iters: usize,
    /// Under-relaxation damping factor `omega in (0, 1]` applied to `D_hat` updates.
    pub d_hat_damping: f64,
    /// Safety limiter `|d_hat| <= d_hat_max_ratio * tau` applied during early NLI iterations.
    pub d_hat_max_ratio: f64,
    /// Convergence tolerance for the normalized nodal current equivalence residual.
    pub d_hat_tol: f64,
    /// Late-phase relaxation release: once the previous update's nodal current residual is
    /// `<= d_hat_release_res`, `D_hat` updates use `omega = 1`. The damped `d_hat_damping` only
    /// stabilizes the large early corrections; the fixed point does not depend on `omega`
    /// (`0.0` keeps every update damped).
    pub d_hat_release_res: f64,
    /// Whether 1-group CMFD coarse acceleration is interleaved with NLI `D_hat` updates.
    pub use_cmfd_accel: bool,
}

impl Default for TrigonalNemConfig {
    // required functions
    fn default() -> Self {
        Self {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            axis_mode: NodalAxisMode::Full3d,
            krylov_solver: NodalKrylovSolver::BiCgStab,
            precond: PrecondKind::Auto,
            allow_upscatter: false,
            max_outer: 200,
            max_inner: 1_000,
            gmres_restart: 25,
            wielandt_warm: 2,
            wielandt_delta_min: wielandt_delta_min_f64(),
            wielandt_cs: wielandt_cs_f64(),
            nodal_update_every: 2,
            max_nodal_iters: 80,
            d_hat_damping: 0.5,
            d_hat_max_ratio: 0.95,
            d_hat_tol: 1.0e-8,
            d_hat_release_res: 5.0e-2,
            use_cmfd_accel: true,
        }
    }
}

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
fn hyperbolic_basis_coeffs(kappa: f64) -> (f64, f64, f64) {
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
fn mat2_vec(m: [f64; 4], v: [f64; 2]) -> [f64; 2] {
    [m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]]
}

/// Solves a `2x2` linear system `m * x = rhs` via Cramer's rule, rejecting non-finite or
/// near-singular determinants (`|det| <= 1e-300`).
#[inline]
fn solve_2x2(m: [[f64; 2]; 2], rhs: [f64; 2]) -> Result<[f64; 2], NeutronicsError> {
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
struct NodeInterfaceMatrices {
    k_mat: [[f64; 2]; 2],
    k_e: [f64; 2],
    d_t_g: [f64; 2],
}

/// Flux-independent part of one node's 1D SP3 interface problem: the conductance matrix `K` plus
/// precomputed exact linear interface operators mapping `(phi0_hat, phi2, s0, s1, s2)` directly to
/// `v = K e - D T g_+` (which equals `K e + D T g_-` on the neighbor side with un-negated odd
/// moments). It depends only on `(D0, D2, Sig_r, Sig_t2, d)`, so an NLI solve evaluates it once
/// per material and half-width ([`NemStaticsCache`]).
#[derive(Clone, Copy, Debug)]
struct NodeStatics {
    modes: Sp3EigenModes,
    hyp0: (f64, f64, f64),
    hyp2: (f64, f64, f64),
    k_mat: [[f64; 2]; 2],
    c_phi: [[f64; 2]; 2],
    c_s0: [[f64; 2]; 2],
    c_s1: [[f64; 2]; 2],
    c_s2: [[f64; 2]; 2],
    c_q1: [f64; 2],
    c_q2: [f64; 2],
    inv_d0: f64,
    inv_d2: f64,
    r0: f64,
    r2: f64,
    d2_sq: f64,
}

// - functions section                                                                - //

/// Multiplies two `2x2` matrices stored as row arrays `[[a00, a01], [a10, a11]]`.
#[inline]
fn mul_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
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
fn node_statics(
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
struct FastNodeStatics {
    k_mat: [[f64; 2]; 2],
    c_phi: [[f64; 2]; 2],
    c_s0: [[f64; 2]; 2],
    c_s1: [[f64; 2]; 2],
    c_s2: [[f64; 2]; 2],
    c_q1: [f64; 2],
    c_q2: [f64; 2],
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
fn node_v_base_from_statics(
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
fn node_v_add_tl_flat(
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
fn node_v_add_tl_quad(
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
fn node_v_flat_from_statics(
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
fn node_v_quad_from_statics(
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
fn two_node_from_pair_inv(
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
fn boundary_from_v(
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
fn node_interface_from_statics(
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
fn build_node_interface_matrices(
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
fn two_node_from_interfaces(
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
fn boundary_from_interface(
    m_own: &NodeInterfaceMatrices,
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    match bc {
        BoundaryCond::Albedo(alphas) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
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
fn build_node_p1_scalar(node: &NemNode1d, at_plus_face: bool) -> (f64, f64, f64) {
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
fn solve_two_node_p1_current(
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
fn solve_boundary_p1_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
) -> Result<TwoNodeSp3Current, NeutronicsError> {
    let (k_o, ke_o, dg_o) = build_node_p1_scalar(owner, true);
    match bc {
        BoundaryCond::Albedo(alphas) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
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

// === Mesh Sparsity & Directional Topology ===

// - enumerations section                                                             - //

/// Precomputed CSR/BSR block indices touched by a single mesh face during `D_hat` assembly.
#[derive(Clone, Copy, Debug)]
enum NemFaceSlots {
    Interior {
        k_ii: usize,
        k_jj: usize,
        k_ij: usize,
        k_ji: usize,
    },
    Boundary {
        k_ii: usize,
    },
}

// - structures section                                                               - //

/// Diagonal and per-face BSR/CSR slot tables derived once from a [`MeshSparsityPattern`].
struct NemSparsitySlots {
    diag_slots: Vec<usize>,
    face_slots: Vec<NemFaceSlots>,
}

impl NemSparsitySlots {
    // constructors
    /// Looks up diagonal and interior/boundary face matrix slots for every face in `faces`.
    fn from_pattern(
        pattern: &MeshSparsityPattern,
        faces: &[FaceDescriptor],
    ) -> Result<Self, NeutronicsError> {
        let nc = pattern.n_cells();
        let indptr = pattern.indptr();
        let indices = pattern.indices();
        let mut diag_slot = Vec::with_capacity(nc);
        for i in 0..nc {
            let cu = usize_to_u32(i)?;
            let slot = find_bsr_entry(indptr, indices, i, cu).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "missing diagonal slot for cell {i}"
                ))
            })?;
            diag_slot.push(slot);
        }
        let mut face_slots = Vec::with_capacity(faces.len());
        for f in faces {
            let slot = match f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let o_u32 = usize_to_u32(f.owner)?;
                    let n_u32 = usize_to_u32(neighbor)?;
                    let k_ij = find_bsr_entry(indptr, indices, f.owner, n_u32)
                        .ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "missing BSR off-diag slot (i,j)".to_string(),
                            )
                        })?;
                    let k_ji = find_bsr_entry(indptr, indices, neighbor, o_u32)
                        .ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "missing BSR off-diag slot (j,i)".to_string(),
                            )
                        })?;
                    NemFaceSlots::Interior {
                        k_ii: diag_slot[f.owner],
                        k_jj: diag_slot[neighbor],
                        k_ij,
                        k_ji,
                    }
                }
                FaceKind::Boundary(_) => NemFaceSlots::Boundary {
                    k_ii: diag_slot[f.owner],
                },
            };
            face_slots.push(slot);
        }
        Ok(Self {
            diag_slots: diag_slot,
            face_slots,
        })
    }
}

/// Back-side connectivity descriptor from a cell to a face's opposite side for directional
/// Legendre reconstruction.
#[derive(Clone, Copy, Debug)]
struct CellFaceRef {
    face_idx: usize,
    is_owner: bool,
    other_cell: Option<usize>,
    d_other: f64,
    normal: [f64; 3],
    is_axial: bool,
}

// - enumerations section                                                             - //

/// Upstream (`-u`) stencil support behind a node opposite the target face.
#[derive(Clone, Debug)]
enum BackSupport {
    CollinearInterior { cell: usize, ratio: f64 },
    CollinearBoundary { kind: BoundarySupport },
    TriangularBack { cells: [usize; 2], count: usize },
    None,
}

/// Classified boundary condition used by one-sided Legendre and transverse-leakage closures.
#[derive(Clone, Copy, Debug)]
enum BoundarySupport {
    Reflective,
    DirichletZero,
    Albedo { gamma: f64 },
    General,
}

// - structures section                                                               - //

/// Precomputed directional 1D stencil topology for one side (owner or neighbor) of a face.
/// Width ratios `ratio` are dimensionless (`d_other / d_self`).
#[derive(Clone, Debug)]
struct FaceSideTopo {
    d_self: f64,
    is_axial: bool,
    opp_face_idx: Option<usize>,
    back: BackSupport,
    back2_cell: Option<(usize, f64)>,
    fwd_cell: Option<(usize, f64)>,
    fwd2_cell: Option<(usize, f64)>,
    fwd_boundary: Option<BoundarySupport>,
}

/// Cached per-cell face adjacency and per-face-side directional stencils for a mesh.
struct NemMeshTopo {
    cell_faces: Vec<Vec<CellFaceRef>>,
    owner_side: Vec<FaceSideTopo>,
    neighbor_side: Vec<Option<FaceSideTopo>>,
    has_axial_faces: bool,
}

// - functions section                                                                - //

/// Unit direction vector from `from` to `to` `[cm]`, defaulting to `+x` if degenerate.
fn unit_normal(from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let len = dx.hypot(dy).hypot(dz);
    if len <= 1.0e-30 {
        [1.0, 0.0, 0.0]
    } else {
        [dx / len, dy / len, dz / len]
    }
}

/// Maps a face [`BoundaryCond`] to its [`BoundarySupport`] tag using group 0 albedo to detect
/// exact reflective (`alpha == 1`) vs Robin `gamma = (1 - alpha) / (1 + alpha)` boundaries.
fn boundary_support_kind(bc: &BoundaryCond) -> BoundarySupport {
    match bc {
        BoundaryCond::DirichletZero => BoundarySupport::DirichletZero,
        BoundaryCond::Albedo(a) => {
            let alpha = a.first().copied().unwrap_or(0.0);
            if (alpha - 1.0).abs() < 1.0e-12 {
                BoundarySupport::Reflective
            } else {
                let gamma = (1.0 - alpha) / (1.0 + alpha).max(1.0e-30);
                BoundarySupport::Albedo { gamma }
            }
        }
        BoundaryCond::MmsFlux(_) => BoundarySupport::General,
    }
}

/// Builds the 1-hop directional [`FaceSideTopo`] for one cell-face pair; selects a collinear
/// opposite face when `dot < -0.98`, otherwise collects up to two back-facing triangular neighbors
/// with `dot < -0.15`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal directional topology builder takes cell face descriptor geometry"
)]
fn build_side_topo(
    cell: usize,
    d_self: f64,
    n_out: [f64; 3],
    is_axial: bool,
    fwd_cell: Option<(usize, f64)>,
    fwd_boundary: Option<BoundarySupport>,
    c_faces: &[CellFaceRef],
    faces: &[FaceDescriptor],
) -> FaceSideTopo {
    let mut opp_face_idx = None;
    let mut best_dot = -0.98_f64;
    for cf in c_faces {
        let dp =
            cf.normal[0] * n_out[0] + cf.normal[1] * n_out[1] + cf.normal[2] * n_out[2];
        if dp < best_dot {
            best_dot = dp;
            opp_face_idx = Some(cf.face_idx);
        }
    }
    let back = if let Some(opp_idx) = opp_face_idx {
        let opp_cf = c_faces.iter().find(|c| c.face_idx == opp_idx);
        match opp_cf.and_then(|c| c.other_cell.map(|oc| (oc, c.d_other))) {
            Some((oc, d_o)) => BackSupport::CollinearInterior {
                cell: oc,
                ratio: d_o / d_self,
            },
            None => match &faces[opp_idx].kind {
                FaceKind::Boundary(bc) => BackSupport::CollinearBoundary {
                    kind: boundary_support_kind(bc),
                },
                FaceKind::Interior { .. } => BackSupport::None,
            },
        }
    } else {
        let mut back_cells = [0_usize; 2];
        let mut count = 0_usize;
        for cf in c_faces {
            if cf.is_axial != is_axial {
                continue;
            }
            let dp = cf.normal[0] * n_out[0]
                + cf.normal[1] * n_out[1]
                + cf.normal[2] * n_out[2];
            if dp < -0.15
                && let Some(oc) = cf.other_cell
                && count < 2
            {
                back_cells[count] = oc;
                count += 1;
            }
        }
        if count > 0 {
            BackSupport::TriangularBack {
                cells: back_cells,
                count,
            }
        } else {
            BackSupport::None
        }
    };
    let _ = cell;
    FaceSideTopo {
        d_self,
        is_axial,
        opp_face_idx,
        back,
        back2_cell: None,
        fwd_cell,
        fwd2_cell: None,
        fwd_boundary,
    }
}

/// Second pass over face sides populating 2-hop collinear neighbors (`fwd2_cell`, `back2_cell`)
/// and cumulative half-width ratios for one-sided quadratic reconstruction.
fn populate_two_hop_collinear(
    faces: &[FaceDescriptor],
    owner_side: &mut [FaceSideTopo],
    neighbor_side: &mut [Option<FaceSideTopo>],
) {
    let nf = faces.len();
    let orig_owner = owner_side.to_vec();
    let orig_neighbor = neighbor_side.to_vec();
    let back_of_cell_on_face = |face_idx: usize, cell: usize| -> Option<(usize, f64)> {
        let side = if faces[face_idx].owner == cell {
            &orig_owner[face_idx]
        } else {
            orig_neighbor[face_idx].as_ref()?
        };
        match side.back {
            BackSupport::CollinearInterior { cell: c2, ratio } => Some((c2, ratio)),
            _ => None,
        }
    };

    for f_idx in 0..nf {
        // owner_side[f_idx]
        if let Some((r_cell, rr)) = orig_owner[f_idx].fwd_cell
            && let Some((r2, r_r2)) = back_of_cell_on_face(f_idx, r_cell)
        {
            owner_side[f_idx].fwd2_cell = Some((r2, rr * r_r2));
        }
        if let BackSupport::CollinearInterior {
            cell: l_cell,
            ratio: rl,
        } = orig_owner[f_idx].back
            && let Some(opp_idx) = orig_owner[f_idx].opp_face_idx
            && let Some((l2, r_l2)) = back_of_cell_on_face(opp_idx, l_cell)
        {
            owner_side[f_idx].back2_cell = Some((l2, rl * r_l2));
        }
        // neighbor_side[f_idx]
        if let Some(ns) = orig_neighbor[f_idx].as_ref() {
            if let Some((o_cell, ro)) = ns.fwd_cell
                && let Some((o2, r_o2)) = back_of_cell_on_face(f_idx, o_cell)
                && let Some(dst) = neighbor_side[f_idx].as_mut()
            {
                dst.fwd2_cell = Some((o2, ro * r_o2));
            }
            if let BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            } = ns.back
                && let Some(opp_idx) = ns.opp_face_idx
                && let Some((l2, r_l2)) = back_of_cell_on_face(opp_idx, l_cell)
                && let Some(dst) = neighbor_side[f_idx].as_mut()
            {
                dst.back2_cell = Some((l2, rl * r_l2));
            }
        }
    }
}

/// Verifies the `C24` `prism_face_slot` and `tri_in_hex_neighbor` lookup invariants on every
/// 5-face triangular-prism cell in `cell_faces`.
fn validate_nodal_prism_and_tri_slots(
    cell_faces: &[Vec<CellFaceRef>],
) -> Result<(), NeutronicsError> {
    for (cell, c_faces) in cell_faces.iter().enumerate() {
        if c_faces.len() == 5 {
            if prism_face_slot(cell, 4).is_none() {
                return Err(NeutronicsError::InvalidInput(format!(
                    "C24 prism_face_slot overflow at cell {cell}"
                )));
            }
            let tri = cell % 6;
            let has_both = tri_in_hex_neighbor(tri, 0).is_some()
                && tri_in_hex_neighbor(tri, 1).is_some()
                && tri_in_hex_neighbor(tri, 2).is_none();
            if !has_both {
                return Err(NeutronicsError::InvalidInput(format!(
                    "C24 tri_in_hex_neighbor invariant failed at tri {tri}"
                )));
            }
        }
    }
    Ok(())
}

impl NemMeshTopo {
    // constructors
    /// Constructs [`NemMeshTopo`] from `mesh` geometry, classifying axial faces by
    /// `|n_z| > 0.9` and populating 1-hop and 2-hop directional stencils.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    fn build(mesh: &dyn GeometryEngine) -> Result<Self, NeutronicsError> {
        let nc = mesh.num_cells();
        let centroids = mesh.cell_centroids();
        let faces = mesh.faces();
        let mut cell_faces = vec![Vec::new(); nc];
        let mut has_axial_faces = false;

        for (f_idx, f) in faces.iter().enumerate() {
            if f.area_cm2 == 0.0 {
                continue;
            }
            let n_own = unit_normal(centroids[f.owner], f.center_cm);
            let is_ax = n_own[2].abs() > 0.9;
            has_axial_faces |= is_ax;
            match f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    cell_faces[f.owner].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: true,
                        other_cell: Some(neighbor),
                        d_other: d_neighbor_cm,
                        normal: n_own,
                        is_axial: is_ax,
                    });
                    let n_nei = unit_normal(centroids[neighbor], f.center_cm);
                    cell_faces[neighbor].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: false,
                        other_cell: Some(f.owner),
                        d_other: f.d_owner_cm,
                        normal: n_nei,
                        is_axial: is_ax,
                    });
                }
                FaceKind::Boundary(_) => {
                    cell_faces[f.owner].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: true,
                        other_cell: None,
                        d_other: f.d_owner_cm,
                        normal: n_own,
                        is_axial: is_ax,
                    });
                }
            }
        }

        let mut owner_side = Vec::with_capacity(faces.len());
        let mut neighbor_side = Vec::with_capacity(faces.len());
        for f in faces {
            let n_own = unit_normal(centroids[f.owner], f.center_cm);
            let is_ax = n_own[2].abs() > 0.9;
            match &f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    let os = build_side_topo(
                        f.owner,
                        f.d_owner_cm,
                        n_own,
                        is_ax,
                        Some((*neighbor, d_neighbor_cm / f.d_owner_cm)),
                        None,
                        &cell_faces[f.owner],
                        faces,
                    );
                    let n_nei = unit_normal(centroids[*neighbor], f.center_cm);
                    let ns = build_side_topo(
                        *neighbor,
                        *d_neighbor_cm,
                        n_nei,
                        is_ax,
                        Some((f.owner, f.d_owner_cm / *d_neighbor_cm)),
                        None,
                        &cell_faces[*neighbor],
                        faces,
                    );
                    owner_side.push(os);
                    neighbor_side.push(Some(ns));
                }
                FaceKind::Boundary(bc) => {
                    let os = build_side_topo(
                        f.owner,
                        f.d_owner_cm,
                        n_own,
                        is_ax,
                        None,
                        Some(boundary_support_kind(bc)),
                        &cell_faces[f.owner],
                        faces,
                    );
                    owner_side.push(os);
                    neighbor_side.push(None);
                }
            }
        }

        populate_two_hop_collinear(faces, &mut owner_side, &mut neighbor_side);
        validate_nodal_prism_and_tri_slots(&cell_faces)?;
        Ok(Self {
            cell_faces,
            owner_side,
            neighbor_side,
            has_axial_faces,
        })
    }
}

/// Fits cell-average-preserving quadratic Legendre moments `[c0, c1, c2]` on `[-1, 1]` from
/// `cell` (`yi`) and two collinear one-sided neighbors `(y1, r1)` and `(y2, r2)` oriented by
/// `dir_sign` (`+1.0` or `-1.0`), falling back to linear when the Vandermonde system is singular.
fn one_sided_quadratic_moments(
    yi: f64,
    y1: f64,
    r1: f64,
    y2: f64,
    r2: f64,
    dir_sign: f64,
) -> [f64; 3] {
    let u1 = 1.0 + r1;
    let p1 = u1 * (1.0 + 2.0 * r1);
    let a0 = 1.0 + 2.0 * r1;
    let b0 = a0 + 2.0 * r2;
    let u2 = a0 + r2;
    let p2 = 0.5 * (a0.powi(2) + a0 * b0 + b0.powi(2) - 1.0);
    let det = u1 * p2 - u2 * p1;
    if det.abs() <= 1.0e-30 {
        return [yi, dir_sign * (y1 - yi) / u1, 0.0];
    }
    let dy1 = y1 - yi;
    let dy2 = y2 - yi;
    let c2 = (u1 * dy2 - u2 * dy1) / det;
    let c1 = (dy1 - p1 * c2) / u1;
    [yi, dir_sign * c1, c2]
}

/// Reconstructs Legendre moments `[c0, c1, c2]` for group `g` at a collinear boundary using
/// exact `DirichletZero`, `Reflective`, or Marshak `Albedo` Robin constraints (or 2-hop one-sided
/// quadratic when `d0` is smooth within `0.1%`).
#[allow(
    clippy::too_many_arguments,
    reason = "reconstructs boundary Legendre moments along +u or -u from contiguous cell-major arrays"
)]
#[inline]
fn reconstruct_collinear_boundary_g(
    cell: usize,
    side: &FaceSideTopo,
    phi0_cell: &[f64],
    d0: &[f64],
    ng: usize,
    g: usize,
    kind: BoundarySupport,
    adj_cell: usize,
    r_adj: f64,
    y_adj: f64,
    dir_sign: f64,
) -> [f64; 3] {
    let yi = phi0_cell[cell * ng + g];
    let hop2 = if dir_sign > 0.0 {
        side.fwd2_cell
    } else {
        side.back2_cell
    };
    let smooth_3 = |c1: usize, c2: usize| -> bool {
        let di = d0[cell * ng + g];
        let d1 = d0[c1 * ng + g];
        let d2 = d0[c2 * ng + g];
        (di - d1).abs() <= 1.0e-3 * di.max(d1) && (d1 - d2).abs() <= 1.0e-3 * d1.max(d2)
    };

    match kind {
        BoundarySupport::DirichletZero => {
            let c2 = ((y_adj - yi) / (1.0 + r_adj) - yi) / (2.0 + 2.0 * r_adj);
            let c1 = dir_sign * (yi + c2);
            [yi, c1, c2]
        }
        BoundarySupport::Reflective => {
            let c2 = (y_adj - yi) / ((1.0 + r_adj) * (4.0 + 2.0 * r_adj));
            let c1 = dir_sign * 3.0 * c2;
            [yi, c1, c2]
        }
        BoundarySupport::Albedo { gamma } => {
            let di = d0[cell * ng + g].max(1.0e-30);
            let kb = gamma * b11_f64() * side.d_self / di;
            let slope = (y_adj - yi) / (1.0 + r_adj);
            let c2 = ((1.0 + kb) * slope - kb * yi)
                / (4.0 + 2.0 * r_adj + 2.0 * kb * (1.0 + r_adj));
            let c1 = dir_sign * ((kb * yi + (3.0 + kb) * c2) / (1.0 + kb));
            [yi, c1, c2]
        }
        BoundarySupport::General => {
            if let Some((c2_cell, r2)) = hop2
                && smooth_3(adj_cell, c2_cell)
            {
                one_sided_quadratic_moments(
                    yi,
                    y_adj,
                    r_adj,
                    phi0_cell[c2_cell * ng + g],
                    r2,
                    dir_sign,
                )
            } else {
                [yi, dir_sign * (y_adj - yi) / (1.0 + r_adj), 0.0]
            }
        }
    }
}

/// Zhang-Shu positivity-preserving limiter for a Legendre quadratic `p(u) = y0 + c1*u + c2*(3u^2-1)/2`
/// on `u in [-1, 1]` representing a non-negative physical flux `y0 >= 0`.
///
/// Exact identity (`theta = 1.0`, zero modification) whenever `p(u) >= 0` on `[-1, 1]`, preserving
/// full high-order accuracy in smooth regions while preventing unphysical negative source undershoots
/// across steep fast-group exponential decays (e.g. core -> blanket -> sodium plenum in 33G).
#[inline]
fn limit_positive_legendre(m: [f64; 3]) -> [f64; 3] {
    let [y0, c1, c2] = m;
    if y0 <= 0.0 {
        return [y0, 0.0, 0.0];
    }
    if y0 >= c1.abs() + c2.abs() {
        return m;
    }
    let mut p_min = (y0 - c1 + c2).min(y0 + c1 + c2);
    if c2 > 0.0 && c1.abs() < 3.0 * c2 {
        let p_vert = y0 - 0.5 * c2 - (c1 * c1) / (6.0 * c2);
        p_min = p_min.min(p_vert);
    }
    if p_min >= 0.0 {
        return m;
    }
    let denom = y0 - p_min;
    if denom <= 1.0e-300 {
        return [y0, 0.0, 0.0];
    }
    let theta = (y0 / denom).clamp(0.0, 1.0);
    [y0, theta * c1, theta * c2]
}

/// Reconstructs positivity-preserving `[c1, c2]` Legendre moments across groups `0..n_eval`
/// for one `(cell, side)` in a single pass (`c0` equals `phi0_cell[cell * ng + g]`), hoisting
/// topology invariants outside the group loop for contiguous `[c1, c2]` output.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "loop-interchanged face-side Legendre moment reconstruction with geometry-specialized fast paths"
)]
fn reconstruct_legendre_moments_m12_all_groups(
    cell: usize,
    side: &FaceSideTopo,
    phi0_cell: &[f64],
    d0: &[f64],
    statics: Option<&NemStaticsCache>,
    ng: usize,
    n_eval: usize,
    out: &mut [[f64; 2]],
) {
    let p_i = &phi0_cell[cell * ng..(cell + 1) * ng];
    let d0_of = |c: usize| -> &[f64] {
        statics.map_or_else(|| &d0[c * ng..(c + 1) * ng], |sc| sc.d0_row(c))
    };
    let eff = |yi: f64, di: f64, vo: f64, dj: f64, r: f64| -> f64 {
        if di.to_bits() == dj.to_bits() {
            vo
        } else {
            let weight = (dj * (1.0 + r)) / (dj + r * di);
            yi + weight * (vo - yi)
        }
    };

    match (&side.back, side.fwd_cell, side.fwd_boundary) {
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            Some((r_cell, rr)),
            _,
        ) => {
            let lc = *l_cell;
            let rl = *rl;
            let p_l = &phi0_cell[lc * ng..(lc + 1) * ng];
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_sum = 1.0 / (1.0 + rl + rr);
            let c1_scale = 1.0 + 2.0 * rr;
            if statics
                .is_some_and(|sc| sc.same_mat(cell, lc) && sc.same_mat(cell, r_cell))
            {
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let yl = p_l[g];
                    let yr = p_r[g];
                    let c2 =
                        f64::midpoint((yl - yi) * inv_1pl, (yr - yi) * inv_1pr) * inv_sum;
                    let c1 = (yr - yi) * inv_1pr - c1_scale * c2;
                    let m = limit_positive_legendre([yi, c1, c2]);
                    out[g] = [m[1], m[2]];
                }
            } else {
                let d_i = d0_of(cell);
                let d_l = d0_of(lc);
                let d_r = d0_of(r_cell);
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let di = d_i[g];
                    let yl = eff(yi, di, p_l[g], d_l[g], rl);
                    let yr = eff(yi, di, p_r[g], d_r[g], rr);
                    let c2 =
                        f64::midpoint((yl - yi) * inv_1pl, (yr - yi) * inv_1pr) * inv_sum;
                    let c1 = (yr - yi) * inv_1pr - c1_scale * c2;
                    let m = limit_positive_legendre([yi, c1, c2]);
                    out[g] = [m[1], m[2]];
                }
            }
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_r = d0_of(r_cell);
            for g in 0..n_eval {
                let yr = eff(p_i[g], d_i[g], p_r[g], d_r[g], rr);
                let m = limit_positive_legendre(reconstruct_collinear_boundary_g(
                    cell, side, phi0_cell, d0, ng, g, *kind, r_cell, rr, yr, 1.0,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let p_l = &phi0_cell[*l_cell * ng..(*l_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_l = d0_of(*l_cell);
            for g in 0..n_eval {
                let yl = eff(p_i[g], d_i[g], p_l[g], d_l[g], *rl);
                let m = limit_positive_legendre(reconstruct_collinear_boundary_g(
                    cell, side, phi0_cell, d0, ng, g, b_kind, *l_cell, *rl, yl, -1.0,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (BackSupport::TriangularBack { cells, count }, Some((r_cell, rr)), _)
            if *count == 2 =>
        {
            let c0 = cells[0];
            let c1 = cells[1];
            let p_b0 = &phi0_cell[c0 * ng..(c0 + 1) * ng];
            let p_b1 = &phi0_cell[c1 * ng..(c1 + 1) * ng];
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let u_r = 1.0 + rr;
            let p2_r = 0.5 * (3.0 * u_r * u_r - 1.0);
            let inv_denom = 1.0 / (u_r + p2_r);
            if statics.is_some_and(|sc| {
                sc.same_mat(cell, c0)
                    && sc.same_mat(cell, c1)
                    && sc.same_mat(cell, r_cell)
            }) {
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let yl = f64::midpoint(p_b0[g], p_b1[g]);
                    let yr = p_r[g];
                    let c2 = (u_r * (yl - yi) + (yr - yi)) * inv_denom;
                    let c1_m = c2 - (yl - yi);
                    let m = limit_positive_legendre([yi, c1_m, c2]);
                    out[g] = [m[1], m[2]];
                }
            } else {
                let d_i = d0_of(cell);
                let d_b0 = d0_of(c0);
                let d_b1 = d0_of(c1);
                let d_r = d0_of(r_cell);
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let di = d_i[g];
                    let yl0 = eff(yi, di, p_b0[g], d_b0[g], 1.0);
                    let yl1 = eff(yi, di, p_b1[g], d_b1[g], 1.0);
                    let yl = f64::midpoint(yl0, yl1);
                    let yr = eff(yi, di, p_r[g], d_r[g], rr);
                    let c2 = (u_r * (yl - yi) + (yr - yi)) * inv_denom;
                    let c1_m = c2 - (yl - yi);
                    let m = limit_positive_legendre([yi, c1_m, c2]);
                    out[g] = [m[1], m[2]];
                }
            }
        }
        (BackSupport::TriangularBack { cells, count }, fwd_cell, fwd_boundary) => {
            let inv_cnt = 1.0 / usize_to_f64(*count);
            let d_i = d0_of(cell);
            for g in 0..n_eval {
                let yi = p_i[g];
                let di = d_i[g];
                let mut yl_sum = 0.0_f64;
                for &c in cells.iter().take(*count) {
                    yl_sum += eff(yi, di, phi0_cell[c * ng + g], d0_of(c)[g], 1.0);
                }
                let yl = yl_sum * inv_cnt;
                let fwd = fwd_cell.map(|(r_cell, rr)| {
                    (
                        eff(yi, di, phi0_cell[r_cell * ng + g], d0_of(r_cell)[g], rr),
                        rr,
                    )
                });
                let m = limit_positive_legendre(reconstruct_triangular_moments(
                    yi,
                    yl,
                    fwd,
                    fwd_boundary,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (_, Some((r_cell, rr)), _) => {
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_r = d0_of(r_cell);
            let inv_1pr = 1.0 / (1.0 + rr);
            for g in 0..n_eval {
                let yi = p_i[g];
                let yr = eff(yi, d_i[g], p_r[g], d_r[g], rr);
                let m = limit_positive_legendre([yi, (yr - yi) * inv_1pr, 0.0]);
                out[g] = [m[1], m[2]];
            }
        }
        _ => {
            out[..n_eval].fill([0.0, 0.0]);
        }
    }
}

/// Fits Legendre moments `[c0, c1, c2]` across a triangular node with averaged back value `yl`
/// at `u = -1` and optional forward neighbor `(yr, rr)` or boundary closure at `u = +1`.
fn reconstruct_triangular_moments(
    yi: f64,
    yl: f64,
    fwd: Option<(f64, f64)>,
    fwd_boundary: Option<BoundarySupport>,
) -> [f64; 3] {
    if let Some((yr, rr)) = fwd {
        let u_r = 1.0 + rr;
        let p2_r = 0.5 * (3.0 * u_r * u_r - 1.0);
        let denom = u_r + p2_r;
        let c2 = (u_r * (yl - yi) + (yr - yi)) / denom;
        let c1 = c2 - (yl - yi);
        return [yi, c1, c2];
    }
    match fwd_boundary {
        Some(BoundarySupport::DirichletZero) => {
            // yi + c1 + c2 = 0 and yi - c1 + c2 = yl => c1 = -0.5 * yl, c2 = 0.5 * yl - yi
            [yi, -0.5 * yl, 0.5 * yl - yi]
        }
        Some(BoundarySupport::Reflective) => {
            // yi - c1 + c2 = yl and c1 + 3 c2 = 0 => c1 = -3 c2 => 4 c2 = yl - yi
            let c2 = 0.25 * (yl - yi);
            [yi, -3.0 * c2, c2]
        }
        Some(BoundarySupport::General | BoundarySupport::Albedo { .. }) => {
            [yi, yi - yl, 0.0]
        }
        None => [yi, 0.0, 0.0],
    }
}

// === Within-Group Preconditioners & Flat Scattering ===

// - enumerations section                                                             - //

/// Mode-dispatched SPD FVM preconditioner used as right preconditioner for `M_{gg}^{NEM}`.
#[derive(Clone, Debug)]
enum NemPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl NemPrecond {
    // constructors
    /// Builds the `SP3` block-`2x2` or scalar `P1` preconditioner matching `op`.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    fn build(
        op: &WithinGroupOperator,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        match op {
            WithinGroupOperator::Sp3(m) => {
                Ok(Self::Sp3(Block2x2Precond::build(m, kind)?))
            }
            WithinGroupOperator::P1(m) => Ok(Self::P1(ScalarPrecond::build(m, kind)?)),
        }
    }

    // functions
    /// Applies `z = P^{-1} r`.
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Sp3(p) => p.apply(r, z),
            Self::P1(p) => p.apply(r, z),
        }
    }
}

// - structures section                                                               - //

/// Material-deduplicated off-diagonal scattering operator (`cell -> mat_id -> CSR rows`).
/// On full-core SPX meshes (~100k cells, ~10 unique materials) this shrinks scatter storage from
/// ~500 MB to ~400 KB so every `dhat` and `sweep` lookup stays L1/L2 cache-resident (bit-exact).
#[derive(Clone, Debug, Default)]
struct FlatScatter {
    cell_mat: Vec<u32>,
    n_mats: usize,
    indptr: Vec<u32>,
    other: Vec<u32>,
    values: Vec<f64>,
    /// Starting source group if row `mat * n_groups + g` has contiguous `other == [g0..g0+len]`,
    /// enabling direct slice NEON dot products without indirect `u32` indexing (`u16::MAX` otherwise).
    contig_start: Vec<u16>,
}

// - functions section                                                                - //

/// Detects CSR rows whose column indices form a contiguous range `[g0..g0+len]`, returning
/// `g0` (or `u16::MAX` when non-contiguous or `g0` overflows `u16`).
fn build_contig_starts(indptr: &[u32], other: &[u32]) -> Vec<u16> {
    let n_rows = indptr.len().saturating_sub(1);
    let mut out = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let (rs, re) = csr_row_range(indptr, r);
        if rs == re {
            out.push(0);
            continue;
        }
        let g0 = other[rs];
        let is_contig = other[rs..re]
            .iter()
            .enumerate()
            .all(|(k, &c)| u32_to_usize(c) == u32_to_usize(g0) + k);
        if is_contig && let Ok(s) = u16::try_from(g0) {
            out.push(s);
        } else {
            out.push(u16::MAX);
        }
    }
    out
}

// - types section                                                                    - //

/// Hash-map key uniquely identifying a material's off-diagonal scattering CSR by bit pattern.
type ScatterMatKey = (Vec<u32>, Vec<u32>, Vec<u64>);

impl FlatScatter {
    // constructors
    /// Deduplicates per-cell isotropic scattering CSR matrices by bit-exact `(indptr, cols, vals)`
    /// keys and strips diagonal and zero entries (`g_src == g_dst`).
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    fn build(
        per_cell: &[CsrMatrixF64],
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let mut mat_map: HashMap<ScatterMatKey, u32> = HashMap::new();
        let mut cell_mat = Vec::with_capacity(per_cell.len());
        let mut indptr = Vec::new();
        let mut other = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        let mut key_ind = Vec::new();
        let mut key_col = Vec::new();
        let mut key_val = Vec::new();

        let mut rep_cell_idx: Vec<usize> = Vec::new();
        let mut last_mid: Option<u32> = None;

        let csr_bit_eq = |a: &CsrMatrixF64, b: &CsrMatrixF64| -> bool {
            a.indptr == b.indptr
                && a.indices == b.indices
                && a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(b.values.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };

        for (c_idx, mat) in per_cell.iter().enumerate() {
            if let Some(prev_id) = last_mid
                && csr_bit_eq(mat, &per_cell[rep_cell_idx[u32_to_usize(prev_id)]])
            {
                cell_mat.push(prev_id);
                continue;
            }
            // No linear scan over earlier materials: bit-equal CSRs have equal keys, so the
            // hash lookup below returns the same id in O(1). The scan was O(cells x materials)
            // and dominated setup once TH feedback gave each fuel cell its own cross sections.
            key_ind.clear();
            key_col.clear();
            key_val.clear();
            key_ind.push(0_u32);
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for (&c, &v) in
                        mat.indices[rs..re].iter().zip(mat.values[rs..re].iter())
                    {
                        if u32_to_usize(c) != g && v != 0.0 {
                            key_col.push(c);
                            key_val.push(v.to_bits());
                        }
                    }
                }
                key_ind.push(usize_to_u32(key_col.len())?);
            }
            let key = (key_ind.clone(), key_col.clone(), key_val.clone());
            let mid = if let Some(&existing) = mat_map.get(&key) {
                existing
            } else {
                let id = usize_to_u32(mat_map.len())?;
                for g in 0..n_groups {
                    let s = u32_to_usize(key_ind[g]);
                    let e = u32_to_usize(key_ind[g + 1]);
                    other.extend_from_slice(&key_col[s..e]);
                    for &bits in &key_val[s..e] {
                        values.push(f64::from_bits(bits));
                    }
                    indptr.push(usize_to_u32(other.len())?);
                }
                mat_map.insert(key, id);
                rep_cell_idx.push(c_idx);
                id
            };
            last_mid = Some(mid);
            cell_mat.push(mid);
        }
        let contig_start = build_contig_starts(&indptr, &other);
        Ok(Self {
            cell_mat,
            n_mats: mat_map.len(),
            indptr,
            other,
            values,
            contig_start,
        })
    }

    // functions
    /// Returns the `(src_groups, sig_s0)` slice `[cm^-1]` for destination group `g` in `cell`.
    #[inline]
    fn row(&self, cell: usize, g: usize, n_groups: usize) -> (&[u32], &[f64]) {
        let mat = u32_to_usize(self.cell_mat[cell]);
        let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + g);
        (&self.other[rs..re], &self.values[rs..re])
    }

    /// Computes cell-average total source `q0[0..n_groups]` using direct contiguous slice dot
    /// products whenever scattering rows are contiguous.
    #[inline]
    fn compute_source_m0_all_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss0: f64,
        p0_row: &[f64],
        n_groups: usize,
        out_q0: &mut [f64],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        for g in 0..n_groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let mut q0 = chi_row[g] * fiss0;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        q0 += v * p0_row[u32_to_usize(o)];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &p0_row[s..s + vals.len()];
                    for (&v, &p) in vals.iter().zip(src) {
                        q0 += v * p;
                    }
                }
            }
            out_q0[g] = q0;
        }
    }

    /// Computes cell-average total source `q0[g]` for a selected subset `groups`.
    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "selective-group scatter/fission cell-average source kernel"
    )]
    fn compute_source_m0_for_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss0: f64,
        p0_row: &[f64],
        n_groups: usize,
        groups: &[usize],
        out_q0: &mut [f64],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        for &g in groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let mut q0 = chi_row[g] * fiss0;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        q0 += v * p0_row[u32_to_usize(o)];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &p0_row[s..s + vals.len()];
                    for (&v, &p) in vals.iter().zip(src) {
                        q0 += v * p;
                    }
                }
            }
            out_q0[g] = q0;
        }
    }

    /// Computes `[q1, q2]` for a selected subset `groups` of one `(cell, face_side)`.
    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "selective-group scatter/fission moment source kernel"
    )]
    fn compute_source_m12_for_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss: [f64; 2],
        side_m12: &[[f64; 2]],
        n_groups: usize,
        groups: &[usize],
        out_q12: &mut [[f64; 2]],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        let f0 = fiss[0];
        let f1 = fiss[1];
        for &g in groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let chi_g = chi_row[g];
            let mut q0 = chi_g * f0;
            let mut q1 = chi_g * f1;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        let m = side_m12[u32_to_usize(o)];
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &side_m12[s..s + vals.len()];
                    for (&v, m) in vals.iter().zip(src) {
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                }
            }
            out_q12[g] = [q0, q1];
        }
    }

    /// Computes `[q1, q2]` for ALL `n_groups` of one `(cell, face_side)` in a single per-material
    /// pass using direct contiguous slice dot products whenever scattering rows are contiguous
    /// (bit-exact with per-group `build_cell_source_m12`, zero indirect `u32` gathers in fast cores).
    #[inline]
    fn compute_source_m12_all_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss: [f64; 2],
        side_m12: &[[f64; 2]],
        n_groups: usize,
        out_q12: &mut [[f64; 2]],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        let f0 = fiss[0];
        let f1 = fiss[1];
        for g in 0..n_groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let chi_g = chi_row[g];
            let mut q0 = chi_g * f0;
            let mut q1 = chi_g * f1;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        let m = side_m12[u32_to_usize(o)];
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &side_m12[s..s + vals.len()];
                    for (&v, m) in vals.iter().zip(src) {
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                }
            }
            out_q12[g] = [q0, q1];
        }
    }

    /// Transposes each unique material's `n_groups x n_groups` off-diagonal scatter CSR for exact
    /// discrete adjoint sweeps while sharing `cell_mat`.
    fn transpose_cells(
        &self,
        _n_cells: usize,
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let n_rows = self.n_mats * n_groups;
        let mut indptr = Vec::with_capacity(n_rows + 1);
        indptr.push(0_u32);
        let mut other = Vec::with_capacity(self.other.len());
        let mut values = Vec::with_capacity(self.values.len());
        let mut counts = vec![0_usize; n_groups];
        let mut slots = vec![0_usize; n_groups];
        for mat in 0..self.n_mats {
            counts.fill(0);
            for dst in 0..n_groups {
                let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + dst);
                for &src in &self.other[rs..re] {
                    counts[u32_to_usize(src)] += 1;
                }
            }
            let mut acc = other.len();
            for (slot, &c) in slots.iter_mut().zip(&counts) {
                *slot = acc;
                acc += c;
                indptr.push(usize_to_u32(acc)?);
            }
            other.resize(acc, 0);
            values.resize(acc, 0.0);
            for dst in 0..n_groups {
                let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + dst);
                for (&src, &v) in self.other[rs..re].iter().zip(&self.values[rs..re]) {
                    let slot = &mut slots[u32_to_usize(src)];
                    other[*slot] = usize_to_u32(dst)?;
                    values[*slot] = v;
                    *slot += 1;
                }
            }
        }
        let contig_start = build_contig_starts(&indptr, &other);
        Ok(Self {
            cell_mat: self.cell_mat.clone(),
            n_mats: self.n_mats,
            indptr,
            other,
            values,
            contig_start,
        })
    }
}

// - structures section                                                               - //

/// Lazily materialized exact algebraic discrete transpose `((M^{NEM})^T, S^T)` owned by
/// [`NodalOperator`].
#[derive(Clone, Debug)]
struct AdjointNodalParts {
    within_group: Vec<WithinGroupOperator>,
    scat_flat: FlatScatter,
}

impl AdjointNodalParts {
    // constructors
    /// Transposes every within-group operator and the material-deduplicated scatter table.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    fn build(
        within_group: &[WithinGroupOperator],
        scat_flat: &FlatScatter,
        n_cells: usize,
    ) -> Result<Self, NeutronicsError> {
        let mut wg_t = Vec::with_capacity(within_group.len());
        for op in within_group {
            let op_t = match op {
                WithinGroupOperator::Sp3(m) => WithinGroupOperator::Sp3(m.transpose()?),
                WithinGroupOperator::P1(m) => WithinGroupOperator::P1(m.transpose()?),
            };
            wg_t.push(op_t);
        }
        let scat_t = scat_flat.transpose_cells(n_cells, within_group.len())?;
        Ok(Self {
            within_group: wg_t,
            scat_flat: scat_t,
        })
    }
}

/// Safe compact `SP3` within-group NEM operator (`toward-m10.md` §3.2 Row A): diagonal blocks
/// stay full 2x2 while off-diagonal face blocks omit the structurally zero `b[1]` entry
/// (`[b0, b2, b3]`, 28 B/nnz vs 36 B/nnz, bit-exact for finite `x`).
#[derive(Clone, Debug)]
struct CompactNemBsr {
    nc: usize,
    diag: Vec<[f64; 4]>,
    off_ptr: Vec<u32>,
    lower_end: Vec<u32>,
    off_cols: Vec<u32>,
    off_vals: Vec<[f64; 3]>,
}

/// Packed 16-byte face slot map for fast sequential `CompactNemBsr` assembly (`owner == u32::MAX`
/// marks zero-area faces; `neighbor == u32::MAX` marks boundary faces).
#[derive(Clone, Copy)]
struct CompactFaceEntry {
    owner: u32,
    neighbor: u32,
    off_ij: u32,
    off_ji: u32,
}

impl CompactNemBsr {
    // functions
    /// Converts a `Bsr2x2MatrixF64` into compact form, returning `None` if any off-diagonal
    /// block has nonzero `b[1]` or indices overflow `u32`.
    fn try_from_bsr(m: &Bsr2x2MatrixF64) -> Option<Self> {
        let nc = u32_to_usize(m.n_cells);
        if m.indptr.len() != nc + 1 || m.blocks.len() != m.indices.len() {
            return None;
        }
        let n_off = m.indices.len().saturating_sub(nc);
        let mut diag = Vec::with_capacity(nc);
        let mut off_ptr = Vec::with_capacity(nc + 1);
        let mut lower_end = Vec::with_capacity(nc);
        let mut off_cols = Vec::with_capacity(n_off);
        let mut off_vals = Vec::with_capacity(n_off);
        off_ptr.push(0_u32);
        for r in 0..nc {
            let (s, e) = csr_row_range(&m.indptr, r);
            let mut d = None;
            let mut lower = u32::try_from(off_cols.len()).ok()?;
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                let cu = u32_to_usize(c);
                if cu == r {
                    d = Some(*b);
                    lower = u32::try_from(off_cols.len()).ok()?;
                    continue;
                }
                if b[1].to_bits() != 0 {
                    return None;
                }
                if cu < r {
                    lower = u32::try_from(off_cols.len() + 1).ok()?;
                }
                off_cols.push(c);
                off_vals.push([b[0], b[2], b[3]]);
            }
            diag.push(d?);
            lower_end.push(lower);
            off_ptr.push(u32::try_from(off_cols.len()).ok()?);
        }
        Some(Self {
            nc,
            diag,
            off_ptr,
            lower_end,
            off_cols,
            off_vals,
        })
    }

    /// Updates `diag` and `off_vals` in place from `m` (zero allocations when sparsity is unchanged).
    fn update_values_from_bsr(&mut self, m: &Bsr2x2MatrixF64) -> bool {
        let nc = self.nc;
        if u32_to_usize(m.n_cells) != nc
            || m.indptr.len() != nc + 1
            || m.blocks.len() != m.indices.len()
        {
            return false;
        }
        let mut off_k = 0_usize;
        for r in 0..nc {
            let (s, e) = csr_row_range(&m.indptr, r);
            if u32_to_usize(self.off_ptr[r]) != off_k {
                return false;
            }
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                let cu = u32_to_usize(c);
                if cu == r {
                    self.diag[r] = *b;
                    continue;
                }
                if b[1].to_bits() != 0
                    || off_k >= self.off_cols.len()
                    || self.off_cols[off_k] != c
                {
                    return false;
                }
                self.off_vals[off_k] = [b[0], b[2], b[3]];
                off_k += 1;
            }
        }
        off_k == self.off_vals.len()
    }

    /// Direct face-slot assembly into `CompactNemBsr` from the immutable FVM compact base using
    /// cache-tiled `[tile][group][local_f]` packed `D_hat` records (contiguous 2 KB streaming reads
    /// per tile instead of 2.9 KB cross-group strides).
    fn assemble_from_fvm_tiled_into(
        fvm_base: &Self,
        face_map: &[CompactFaceEntry],
        asm_packed: &[[f64; 4]],
        ng: usize,
        group: usize,
        dst: &mut Self,
    ) {
        dst.diag.copy_from_slice(&fvm_base.diag);
        dst.off_vals.copy_from_slice(&fvm_base.off_vals);
        let nf = face_map.len();
        let n_tiles = nf.div_ceil(DHAT_TILE);
        for t in 0..n_tiles {
            let f_start = t * DHAT_TILE;
            let n_local = (nf - f_start).min(DHAT_TILE);
            let p_base = (t * ng + group) * DHAT_TILE;
            let p_slice = &asm_packed[p_base..p_base + n_local];
            let fm_slice = &face_map[f_start..f_start + n_local];
            // Off-diagonal `SP3` face blocks omit the structurally zero `b[1]` entry, so `p`
            // packs `[dt0, dh0, 5*dh20, 5*dh2]` for interior faces and `[a*dh0, 5*a*dh20, 5*a*dh2, 0]`
            // for boundary faces, streaming sequentially across `local_f` inside each `(tile, group)`.
            for (fm, p) in fm_slice.iter().zip(p_slice) {
                if fm.owner == u32::MAX {
                    continue;
                }
                let owner = u32_to_usize(fm.owner);
                if fm.neighbor == u32::MAX {
                    let di = &mut dst.diag[owner];
                    di[0] += p[0];
                    di[2] += p[1];
                    di[3] += p[2];
                } else {
                    let neighbor = u32_to_usize(fm.neighbor);
                    let dt0 = p[0];
                    let dh0 = p[1];
                    let dh20_5 = p[2];
                    let dh2_5 = p[3];
                    let di = &mut dst.diag[owner];
                    di[0] += dt0 - dh0;
                    di[2] -= dh20_5;
                    di[3] -= dh2_5;
                    let dj = &mut dst.diag[neighbor];
                    dj[0] += dt0 + dh0;
                    dj[2] += dh20_5;
                    dj[3] += dh2_5;
                    let oij = &mut dst.off_vals[u32_to_usize(fm.off_ij)];
                    oij[0] -= dt0 + dh0;
                    oij[1] -= dh20_5;
                    oij[2] -= dh2_5;
                    let oji = &mut dst.off_vals[u32_to_usize(fm.off_ji)];
                    oji[0] -= dt0 - dh0;
                    oji[1] += dh20_5;
                    oji[2] += dh2_5;
                }
            }
        }
    }

    /// Writes the converged `CompactNemBsr` diagonal and off-diagonal blocks back into `dst` (bit-exact,
    /// eliminating the 450 MB `fvm_within.clone()` on startup when `compact_within` is active).
    fn write_back_to_bsr(&self, dst: &mut Bsr2x2MatrixF64) {
        let nc = self.nc;
        let mut off_k = 0_usize;
        for r in 0..nc {
            let (s, e) = csr_row_range(&dst.indptr, r);
            for (&c, blk) in dst.indices[s..e].iter().zip(dst.blocks[s..e].iter_mut()) {
                if u32_to_usize(c) == r {
                    *blk = self.diag[r];
                } else {
                    let v = self.off_vals[off_k];
                    *blk = [v[0], 0.0, v[1], v[2]];
                    off_k += 1;
                }
            }
        }
    }

    /// Precomputes the 16-byte [`CompactFaceEntry`] map linking each mesh face to its `(i, j)`
    /// and `(j, i)` offsets in `off_vals` via binary search.
    fn build_face_off_slots(
        &self,
        faces: &[FaceDescriptor],
    ) -> Option<Vec<CompactFaceEntry>> {
        let mut out = Vec::with_capacity(faces.len());
        for f in faces {
            if f.area_cm2 == 0.0 {
                out.push(CompactFaceEntry {
                    owner: u32::MAX,
                    neighbor: u32::MAX,
                    off_ij: 0,
                    off_ji: 0,
                });
                continue;
            }
            let owner = u32::try_from(f.owner).ok()?;
            match f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let s_i = u32_to_usize(self.off_ptr[f.owner]);
                    let e_i = u32_to_usize(self.off_ptr[f.owner + 1]);
                    let n_u32 = u32::try_from(neighbor).ok()?;
                    let pos_ij = self.off_cols[s_i..e_i].binary_search(&n_u32).ok()?;
                    let s_j = u32_to_usize(self.off_ptr[neighbor]);
                    let e_j = u32_to_usize(self.off_ptr[neighbor + 1]);
                    let pos_ji = self.off_cols[s_j..e_j].binary_search(&owner).ok()?;
                    out.push(CompactFaceEntry {
                        owner,
                        neighbor: n_u32,
                        off_ij: u32::try_from(s_i + pos_ij).ok()?,
                        off_ji: u32::try_from(s_j + pos_ji).ok()?,
                    });
                }
                FaceKind::Boundary(_) => out.push(CompactFaceEntry {
                    owner,
                    neighbor: u32::MAX,
                    off_ij: 0,
                    off_ji: 0,
                }),
            }
        }
        Some(out)
    }

    /// Computes `y = A * x` in `SP3` 2-DOF block layout, splitting lower/upper off-diagonals
    /// around `diag[r]` and parallelizing in 4+ slabs when `nc >= 8_192`.
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.nc;
        let (x_pairs, x_rem) = x.as_chunks::<2>();
        let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
        assert!(
            x_rem.is_empty()
                && y_rem.is_empty()
                && x_pairs.len() == nc
                && y_pairs.len() == nc
        );
        let row_kernel = |r: usize, y_out: &mut [f64; 2]| {
            let s = u32_to_usize(self.off_ptr[r]);
            let mid = u32_to_usize(self.lower_end[r]);
            let e = u32_to_usize(self.off_ptr[r + 1]);
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            for (&c, v) in self.off_cols[s..mid].iter().zip(&self.off_vals[s..mid]) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[0] + v[2] * xv[1];
            }
            let d = self.diag[r];
            let xr = x_pairs[r];
            acc0 += d[0] * xr[0] + d[1] * xr[1];
            acc1 += d[2] * xr[0] + d[3] * xr[1];
            for (&c, v) in self.off_cols[mid..e].iter().zip(&self.off_vals[mid..e]) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[0] + v[2] * xv[1];
            }
            y_out[0] = acc0;
            y_out[1] = acc1;
        };
        if nc < 8_192 {
            for (r, y_out) in y_pairs.iter_mut().enumerate() {
                row_kernel(r, y_out);
            }
            return;
        }
        let chunk_cells = nc.div_ceil(4).max(2048);
        y_pairs
            .par_chunks_mut(chunk_cells)
            .enumerate()
            .for_each(|(blk_idx, y_chunk)| {
                let r_start = blk_idx * chunk_cells;
                for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                    row_kernel(r_start + local_r, y_out);
                }
            });
    }
}

/// Converged multi-group nodal operator `(M^{NEM}, F)` holding the non-symmetric within-group
/// operators at the converged `D_hat` coupling, SPD FVM preconditioners, and lazily built
/// exact algebraic discrete transposes `((M^{NEM})^T, F^T)`.
#[derive(Clone, Debug)]
pub struct NodalOperator {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Number of mesh cells.
    pub n_cells: usize,
    /// Number of energy groups.
    pub n_groups: usize,
    /// Number of delayed neutron precursor families.
    pub delayed_groups: usize,
    /// Cell volumes `[cm^3]`.
    pub cell_volumes: Vec<f64>,
    within_group: Vec<WithinGroupOperator>,
    compact_within: Vec<Option<CompactNemBsr>>,
    preconds: Vec<NemPrecond>,
    adjoint: OnceLock<AdjointNodalParts>,
    scat_flat: FlatScatter,
    /// Whether any cell contains nonzero upscattering (`g_src > g_dst`).
    pub has_upscatter: bool,
    /// Lowest destination group index receiving nonzero upscatter (`n_groups` if none).
    first_upscatter_group: usize,
    /// Cell-group `nu * Sigma_f` `[1/cm]`.
    pub nu_sig_f: Vec<f64>,
    /// Total fission spectrum `chi`.
    pub chi: Vec<f64>,
    /// Prompt fission spectrum `chi_p`.
    pub chi_p: Vec<f64>,
    /// Delayed fission spectrum `chi_d`.
    pub chi_d: Vec<f64>,
    /// Delayed precursor yield fraction `beta_i`.
    pub beta_i: Vec<f64>,
    /// Reciprocal group neutron speeds `1 / v_g` `[s/cm]`.
    pub inv_vel: Vec<f64>,
    /// Prompt fission energy deposition `kappa_p * Sigma_f`.
    pub kappa_prompt_sig_f: Vec<f64>,
    /// Decay heat energy deposition `kappa_d * Sigma_f`.
    pub kappa_decay_sig_f: Vec<f64>,
    krylov_solver: NodalKrylovSolver,
    allow_upscatter: bool,
    max_inner: usize,
    gmres_restart: usize,
}

impl NodalOperator {
    // functions
    /// Unknowns per energy group (`2 * n_cells` in `SP3`, `n_cells` in `P1`).
    #[must_use]
    pub fn dof_per_group(&self) -> usize {
        match self.mode {
            TransportMode::TransportSp3 => 2 * self.n_cells,
            TransportMode::DiffusionP1 => self.n_cells,
        }
    }

    /// Total unknowns across all energy groups.
    #[must_use]
    pub fn total_dof(&self) -> usize {
        self.n_groups * self.dof_per_group()
    }

    /// Physical scalar flux `phi_0` in cell `cell`, group `g` (`phi0_hat - 2 * phi2` in `SP3`).
    #[inline]
    #[must_use]
    pub fn scalar_flux_at(&self, vec: &[f64], g: usize, cell: usize) -> f64 {
        let g_off = g * self.dof_per_group();
        match self.mode {
            TransportMode::TransportSp3 => {
                vec[g_off + 2 * cell] - 2.0 * vec[g_off + 2 * cell + 1]
            }
            TransportMode::DiffusionP1 => vec[g_off + cell],
        }
    }

    /// Read-only access to the converged within-group nodal operators `M_{gg}^{NEM}`.
    #[must_use]
    pub fn within_group(&self) -> &[WithinGroupOperator] {
        &self.within_group
    }

    /// Returns (or lazily initializes) the exact discrete adjoint operator cache.
    fn adjoint_parts(&self) -> Result<&AdjointNodalParts, NeutronicsError> {
        if let Some(a) = self.adjoint.get() {
            return Ok(a);
        }
        let built =
            AdjointNodalParts::build(&self.within_group, &self.scat_flat, self.n_cells)?;
        let _ = self.adjoint.set(built);
        self.adjoint.get().ok_or_else(|| {
            NeutronicsError::NonConverged(
                "nodal adjoint operator cache unset".to_string(),
            )
        })
    }

    /// Extracts physical scalar flux `phi_0` laid out as `[g * n_cells + cell]` for all groups.
    fn scalar_flux_all(&self, x: &[f64]) -> Vec<f64> {
        let dof_g = self.dof_per_group();
        let mut phi = Vec::with_capacity(self.n_groups * self.n_cells);
        for g in 0..self.n_groups {
            let xg = &x[g * dof_g..(g + 1) * dof_g];
            match self.mode {
                TransportMode::TransportSp3 => {
                    phi.extend(xg.as_chunks::<2>().0.iter().map(|p| p[0] - 2.0 * p[1]));
                }
                TransportMode::DiffusionP1 => phi.extend_from_slice(xg),
            }
        }
        phi
    }

    /// Accumulates an isotropic source `q` into group slice `g_off` of `y` at cell `i`
    /// (`[q, -2 * q]` in `SP3`, `[q]` in `P1`).
    #[inline]
    fn add_source_at(&self, y: &mut [f64], g_off: usize, i: usize, q: f64) {
        match self.mode {
            TransportMode::TransportSp3 => {
                y[g_off + 2 * i] += q;
                y[g_off + 2 * i + 1] += -2.0 * q;
            }
            TransportMode::DiffusionP1 => {
                y[g_off + i] += q;
            }
        }
    }

    /// Accumulates `sign * V_i * sum_{g' != g} Sig_s(g' -> g) phi_{g',i}` into `y` for all cells.
    fn add_flat_scatter(
        &self,
        flat: &FlatScatter,
        phi: &[f64],
        sign: f64,
        y: &mut [f64],
    ) {
        let (nc, ng, dof_g) = (self.n_cells, self.n_groups, self.dof_per_group());
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            for g in 0..ng {
                let (others, vals) = flat.row(i, g, ng);
                if others.is_empty() {
                    continue;
                }
                let mut scat = 0.0_f64;
                for (&o, &v) in others.iter().zip(vals) {
                    scat += v * phi[u32_to_usize(o) * nc + i];
                }
                if scat != 0.0 {
                    let q = if sign < 0.0 { -vol * scat } else { vol * scat };
                    self.add_source_at(y, g * dof_g, i, q);
                }
            }
        }
    }

    /// Evaluates `y = M^{NEM} * x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_m vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (g, wg) in self.within_group.iter().enumerate() {
            let s = g * dof_g;
            if let Some(cmp) = self.compact_within.get(g).and_then(Option::as_ref) {
                cmp.matvec(&x[s..s + dof_g], &mut y[s..s + dof_g]);
            } else {
                matvec_within_nem(wg, &x[s..s + dof_g], &mut y[s..s + dof_g]);
            }
        }
        if !self.scat_flat.other.is_empty() {
            let phi = self.scalar_flux_all(x);
            self.add_flat_scatter(&self.scat_flat, &phi, -1.0, &mut y);
        }
        Ok(y)
    }

    /// Evaluates `y = (M^{NEM})^T * x` (exact algebraic transpose).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_m_transpose vector length mismatch".to_string(),
            ));
        }
        let adj = self.adjoint_parts()?;
        let mut y = vec![0.0_f64; total];
        for (g, wgt) in adj.within_group.iter().enumerate() {
            let s = g * dof_g;
            matvec_within_nem(wgt, &x[s..s + dof_g], &mut y[s..s + dof_g]);
        }
        if !adj.scat_flat.other.is_empty() {
            let phi = self.scalar_flux_all(x);
            self.add_flat_scatter(&adj.scat_flat, &phi, -1.0, &mut y);
        }
        Ok(y)
    }

    /// Zero-allocation parallel evaluation of `y = F * x` into caller-provided `y` and `fiss_rate`
    /// scratch (`fiss_rate.len() == n_cells`, `y.len() == total_dof()`).
    fn apply_f_into(
        &self,
        x: &[f64],
        fiss_rate: &mut [f64],
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total || y.len() != total || fiss_rate.len() != self.n_cells {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_f_into buffer length mismatch".to_string(),
            ));
        }
        let (nc, ng) = (self.n_cells, self.n_groups);
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let vols = &self.cell_volumes;
        let nsf = &self.nu_sig_f;
        let compute_cell_fiss = |i: usize| -> f64 {
            let base = i * ng;
            let mut fr = 0.0_f64;
            if is_sp3 {
                for g_src in 0..ng {
                    let s = nsf[base + g_src];
                    if s != 0.0 {
                        let off = g_src * dof_g + 2 * i;
                        fr += s * (x[off] - 2.0 * x[off + 1]);
                    }
                }
            } else {
                for g_src in 0..ng {
                    let s = nsf[base + g_src];
                    if s != 0.0 {
                        fr += s * x[g_src * dof_g + i];
                    }
                }
            }
            fr * vols[i]
        };
        if nc >= 4_096 {
            let chunk = nc.div_ceil(4).max(1_024);
            fiss_rate
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(blk, dst)| {
                    let i0 = blk * chunk;
                    for (k, out) in dst.iter_mut().enumerate() {
                        *out = compute_cell_fiss(i0 + k);
                    }
                });
            let chi = &self.chi;
            y.par_chunks_mut(dof_g).enumerate().for_each(|(g_dst, yg)| {
                if is_sp3 {
                    let (pairs, _) = yg.as_chunks_mut::<2>();
                    for (i, (&fr, out)) in
                        fiss_rate.iter().zip(pairs.iter_mut()).enumerate()
                    {
                        if fr == 0.0 {
                            out[0] = 0.0;
                            out[1] = 0.0;
                        } else {
                            let c = chi[i * ng + g_dst];
                            let q = c * fr;
                            out[0] = q;
                            out[1] = -2.0 * q;
                        }
                    }
                } else {
                    for (i, (&fr, out)) in fiss_rate.iter().zip(yg.iter_mut()).enumerate()
                    {
                        *out = if fr == 0.0 {
                            0.0
                        } else {
                            chi[i * ng + g_dst] * fr
                        };
                    }
                }
            });
        } else {
            for (i, out) in fiss_rate.iter_mut().enumerate() {
                *out = compute_cell_fiss(i);
            }
            y.fill(0.0);
            for (i, &fr) in fiss_rate.iter().enumerate() {
                if fr != 0.0 {
                    let base = i * ng;
                    for g_dst in 0..ng {
                        let c = self.chi[base + g_dst];
                        if c != 0.0 {
                            self.add_source_at(y, g_dst * dof_g, i, c * fr);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates `y = F * x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let mut y = vec![0.0_f64; self.total_dof()];
        let mut fiss_rate = vec![0.0_f64; self.n_cells];
        self.apply_f_into(x, &mut fiss_rate, &mut y)?;
        Ok(y)
    }

    /// Evaluates `y = F^T * x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_f_transpose vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        let (nc, ng) = (self.n_cells, self.n_groups);
        let phi = self.scalar_flux_all(x);
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * ng;
            let mut adj_fiss = 0.0_f64;
            for g_dst in 0..ng {
                adj_fiss += self.chi[base + g_dst] * phi[g_dst * nc + i];
            }
            adj_fiss *= vol;
            if adj_fiss != 0.0 {
                for g_src in 0..ng {
                    let nsf = self.nu_sig_f[base + g_src];
                    if nsf != 0.0 {
                        self.add_source_at(&mut y, g_src * dof_g, i, nsf * adj_fiss);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F_{d,i} * x` for delayed family `family_idx`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `family_idx` is out of range or `x.len()` mismatches.
    pub fn apply_f_delayed_i(
        &self,
        family_idx: usize,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if family_idx >= self.delayed_groups || x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "invalid delayed family index or flux vector length".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * self.n_groups;
            let beta = self.beta_i[i * self.delayed_groups + family_idx];
            if beta == 0.0 {
                continue;
            }
            let mut fiss_rate = 0.0_f64;
            for g_src in 0..self.n_groups {
                fiss_rate +=
                    self.nu_sig_f[base + g_src] * self.scalar_flux_at(x, g_src, i);
            }
            let prod = vol * beta * fiss_rate;
            if prod != 0.0 {
                let chi_base = (i * self.delayed_groups + family_idx) * self.n_groups;
                for g_dst in 0..self.n_groups {
                    let c = self.chi_d[chi_base + g_dst];
                    if c != 0.0 {
                        self.add_source_at(&mut y, g_dst * dof_g, i, c * prod);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = V^{-1} * x` (`times-5` scaled in `SP3`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_v_inv(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_v_inv vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for g in 0..self.n_groups {
            let g_off = g * dof_g;
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let w = vol * self.inv_vel[i * self.n_groups + g];
                match self.mode {
                    TransportMode::TransportSp3 => {
                        let p0h = x[g_off + 2 * i];
                        let p2 = x[g_off + 2 * i + 1];
                        y[g_off + 2 * i] = w * (p0h - 2.0 * p2);
                        y[g_off + 2 * i + 1] = w * (-2.0 * p0h + 9.0 * p2);
                    }
                    TransportMode::DiffusionP1 => {
                        y[g_off + i] = w * x[g_off + i];
                    }
                }
            }
        }
        Ok(y)
    }

    /// Solves a single within-group system `M_{gg} x_g = rhs` (or transpose when `adjoint`) using
    /// `GMRES(m)` or right-preconditioned `BiCGSTAB` with automatic `GMRES(m)` fallback on breakdown.
    fn solve_within_group_into(
        &self,
        group_adj: (bool, usize),
        rhs: &[f64],
        x0: Option<&[f64]>,
        tol: f64,
        ws: &mut NemKrylovScratch,
        out: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let (adjoint, g) = group_adj;
        let wg = if adjoint {
            &self.adjoint_parts()?.within_group[g]
        } else {
            &self.within_group[g]
        };
        let compact = if adjoint {
            None
        } else {
            self.compact_within.get(g).and_then(Option::as_ref)
        };
        let prec = &self.preconds[g];
        let n = rhs.len();
        let mut apply_a = |v: &[f64], y: &mut [f64]| {
            if let Some(c) = compact {
                c.matvec(v, y);
            } else {
                matvec_within_nem(wg, v, y);
            }
        };
        let mut apply_p = |r: &[f64], z: &mut [f64]| prec.apply(r, z);
        let max_restarts = (self.max_inner / self.gmres_restart.max(1)).max(4);
        match self.krylov_solver {
            NodalKrylovSolver::Gmres => {
                let gm = ws.ensure_gmres(n, self.gmres_restart);
                let iters = gmres_nem_inplace(
                    n,
                    &mut apply_a,
                    &mut apply_p,
                    rhs,
                    x0,
                    self.gmres_restart,
                    tol,
                    max_restarts,
                    gm,
                )?;
                out[..n].copy_from_slice(&gm.x[..n]);
                Ok(iters)
            }
            NodalKrylovSolver::BiCgStab => {
                match bicgstab_nem_inplace(
                    n,
                    &mut apply_a,
                    &mut apply_p,
                    rhs,
                    x0,
                    tol,
                    self.max_inner,
                    &mut ws.bicg,
                ) {
                    Ok(iters) => {
                        out[..n].copy_from_slice(&ws.bicg.x[..n]);
                        Ok(iters)
                    }
                    Err(NeutronicsError::NonConverged(_)) => {
                        let gm = ws.ensure_gmres(n, self.gmres_restart);
                        let iters = gmres_nem_inplace(
                            n,
                            &mut apply_a,
                            &mut apply_p,
                            rhs,
                            x0,
                            self.gmres_restart,
                            tol,
                            max_restarts,
                            gm,
                        )?;
                        out[..n].copy_from_slice(&gm.x[..n]);
                        Ok(iters)
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }

    /// Solves the full multi-group scattering system `M x = rhs` (or `M^T x = rhs`) via
    /// Gauss-Seidel group sweeps (single down-scatter pass when upscatter is absent, up to `120`
    /// sweeps otherwise) reusing `ws`.
    #[allow(
        clippy::too_many_lines,
        reason = "multigroup Gauss-Seidel/upscatter sweep with direct downscatter fast path"
    )]
    fn solve_group_sweep_into(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        ws: &mut NemSweepWorkspace,
        x: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if rhs.len() != total || x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "nodal group sweep rhs length mismatch".to_string(),
            ));
        }
        if !self.allow_upscatter && self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let upscat_active = self.allow_upscatter && self.has_upscatter;
        let b_norm = if upscat_active {
            let bn = par_dot(rhs, rhs).sqrt();
            if !bn.is_finite() {
                return Err(NeutronicsError::InvalidInput(
                    "nodal group sweep rhs contains non-finite value".to_string(),
                ));
            }
            if bn == 0.0 {
                x.fill(0.0);
                return Ok(0);
            }
            bn
        } else {
            1.0
        };
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        let upscat_tol = inner_tol;
        let within_tol = if upscat_active {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if upscat_active { 120 } else { 1 };
        let nc = self.n_cells;
        let ng = self.n_groups;
        ws.ensure_phi0_cell(nc * ng);
        if upscat_active {
            match x_init {
                Some(init) if init.len() == total => x.copy_from_slice(init),
                _ => x.fill(0.0),
            }
            // Populate initial group-major scalar flux for all groups before upscatter sweeps.
            fill_phi0_grp_all(self.mode, nc, ng, x, &mut ws.phi0_cell);
        }

        let mut total_krylov_iters = 0_usize;
        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            let start_step = if sweep == 0 || !upscat_active || adjoint {
                0
            } else {
                self.first_upscatter_group.min(ng)
            };
            for step in start_step..ng {
                let g = if adjoint {
                    reverse_group_index(ng, step)
                } else {
                    step
                };
                let g_off = g * dof_g;
                self.build_group_rhs_cached(
                    flat,
                    g,
                    &rhs[g_off..g_off + dof_g],
                    &ws.phi0_cell,
                    &mut ws.group_rhs,
                );
                if upscat_active {
                    let x0 = if x_init.is_some() || sweep > 0 {
                        Some(&x[g_off..g_off + dof_g])
                    } else {
                        None
                    };
                    total_krylov_iters += self.solve_within_group_into(
                        (adjoint, g),
                        &ws.group_rhs,
                        x0,
                        within_tol,
                        &mut ws.krylov,
                        &mut ws.sol_g,
                    )?;
                    let x_g = &mut x[g_off..g_off + dof_g];
                    for (&sk, &xk) in ws.sol_g.iter().zip(x_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                    x_g.copy_from_slice(&ws.sol_g);
                    update_phi0_grp(
                        self.mode,
                        nc,
                        &ws.sol_g,
                        &mut ws.phi0_cell[g * nc..(g + 1) * nc],
                    );
                } else {
                    let x0 = x_init
                        .filter(|init| init.len() == total)
                        .map(|init| &init[g_off..g_off + dof_g]);
                    let x_g = &mut x[g_off..g_off + dof_g];
                    total_krylov_iters += self.solve_within_group_into(
                        (adjoint, g),
                        &ws.group_rhs,
                        x0,
                        within_tol,
                        &mut ws.krylov,
                        x_g,
                    )?;
                    update_phi0_grp(
                        self.mode,
                        nc,
                        x_g,
                        &mut ws.phi0_cell[g * nc..(g + 1) * nc],
                    );
                }
            }
            if !upscat_active {
                return Ok(total_krylov_iters);
            }
            if max_delta <= upscat_tol * max_norm.max(1.0) {
                let res_vec = if adjoint {
                    self.apply_m_transpose(x)?
                } else {
                    self.apply_m(x)?
                };
                let res_norm = rhs
                    .iter()
                    .zip(&res_vec)
                    .map(|(bi, yi)| (bi - yi).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if res_norm <= upscat_tol * 4.0 * b_norm {
                    return Ok(total_krylov_iters);
                }
            }
        }
        Err(NeutronicsError::NonConverged(
            "nodal upscatter sweep did not converge".to_string(),
        ))
    }

    /// Solves the within-group linear system `M_{gg} phi_g = rhs_g + sum_{g'<g} S_{g<-g'} phi_{g'}`
    /// in-place for a sorted ascending subset `active_groups` (fast down-scatter only, `!has_upscatter`),
    /// reusing and updating `ws.phi0_cell` from the preceding full sweep.
    fn solve_group_subset_into(
        &self,
        active_groups: &[usize],
        rhs: &[f64],
        inner_tol: f64,
        ws: &mut NemSweepWorkspace,
        x: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let nc = self.n_cells;
        let ng = self.n_groups;
        ws.ensure_phi0_cell(nc * ng);
        let mut total_iters = 0_usize;
        for &g in active_groups {
            let g_off = g * dof_g;
            self.build_group_rhs_cached(
                &self.scat_flat,
                g,
                &rhs[g_off..g_off + dof_g],
                &ws.phi0_cell,
                &mut ws.group_rhs,
            );
            let x_g = &mut x[g_off..g_off + dof_g];
            total_iters += self.solve_within_group_into(
                (false, g),
                &ws.group_rhs,
                Some(x_g),
                inner_tol,
                &mut ws.krylov,
                &mut ws.sol_g,
            )?;
            x_g.copy_from_slice(&ws.sol_g);
            update_phi0_grp(self.mode, nc, x_g, &mut ws.phi0_cell[g * nc..(g + 1) * nc]);
        }
        Ok(total_iters)
    }

    /// Fused parallel `group_rhs = rhs_g + V * sum_{g' != g} Sig_s(g' -> g) phi0_{g'}` (eliminates
    /// a serial `1.6 MB` copy per group and uses contiguous scattering rows when available).
    #[allow(
        clippy::too_many_lines,
        reason = "fused parallel group-RHS copy and L1-tiled in-scatter accumulation"
    )]
    fn build_group_rhs_cached(
        &self,
        flat: &FlatScatter,
        g: usize,
        rhs_g: &[f64],
        phi0_grp: &[f64],
        group_rhs: &mut [f64],
    ) {
        if flat.other.is_empty() {
            group_rhs.copy_from_slice(rhs_g);
            return;
        }
        let nc = self.n_cells;
        let ng = self.n_groups;
        let vols = &self.cell_volumes;
        match self.mode {
            TransportMode::TransportSp3 => {
                let (rhs_pairs, _) = group_rhs.as_chunks_mut::<2>();
                let (src_pairs, _) = rhs_g.as_chunks::<2>();
                if nc >= 8_192 {
                    rhs_pairs
                        .par_chunks_mut(256)
                        .zip(src_pairs.par_chunks(256))
                        .enumerate()
                        .for_each(|(blk, (chunk, src_chunk))| {
                            let i0 = blk * 256;
                            for (k, (out, &src)) in
                                chunk.iter_mut().zip(src_chunk.iter()).enumerate()
                            {
                                let i = i0 + k;
                                let (others, vals) = flat.row(i, g, ng);
                                let mut in_scat = 0.0_f64;
                                for (&other, &v) in others.iter().zip(vals) {
                                    in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                                }
                                let q = vols[i] * in_scat;
                                out[0] = src[0] + q;
                                out[1] = src[1] - 2.0 * q;
                            }
                        });
                } else {
                    for (i, ((out, &src), &vol)) in rhs_pairs
                        .iter_mut()
                        .zip(src_pairs.iter())
                        .zip(vols.iter())
                        .enumerate()
                    {
                        let (others, vals) = flat.row(i, g, ng);
                        let mut in_scat = 0.0_f64;
                        for (&other, &v) in others.iter().zip(vals) {
                            in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                        }
                        let q = vol * in_scat;
                        out[0] = src[0] + q;
                        out[1] = src[1] - 2.0 * q;
                    }
                }
            }
            TransportMode::DiffusionP1 => {
                for (i, ((out, &src), &vol)) in group_rhs
                    .iter_mut()
                    .zip(rhs_g.iter())
                    .zip(vols.iter())
                    .enumerate()
                {
                    let (others, vals) = flat.row(i, g, ng);
                    let mut in_scat = 0.0_f64;
                    for (&other, &v) in others.iter().zip(vals) {
                        in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                    }
                    *out = src + vol * in_scat;
                }
            }
        }
    }
}

// - functions section                                                                - //

/// Populates group-major scalar flux `phi0_grp[g * nc + cell]` for all groups in parallel.
fn fill_phi0_grp_all(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    x: &[f64],
    phi0_grp: &mut [f64],
) {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    phi0_grp[..nc * ng]
        .par_chunks_mut(nc)
        .enumerate()
        .for_each(|(g, dst)| {
            let xg = &x[g * dof_g..(g + 1) * dof_g];
            update_phi0_grp(mode, nc, xg, dst);
        });
}

/// Extracts physical scalar flux `phi_0` for one group into `dst[..nc]` (`phi0_hat - 2 * phi2`
/// in `SP3`), parallelized in `4_096`-cell chunks when `nc >= 8_192`.
fn update_phi0_grp(mode: TransportMode, nc: usize, sol_g: &[f64], dst: &mut [f64]) {
    match mode {
        TransportMode::TransportSp3 => {
            let (pairs, _) = sol_g.as_chunks::<2>();
            if nc >= 8_192 {
                dst[..nc]
                    .par_chunks_mut(4_096)
                    .zip(pairs[..nc].par_chunks(4_096))
                    .for_each(|(dc, pc)| {
                        for (out, p) in dc.iter_mut().zip(pc.iter()) {
                            *out = p[0] - 2.0 * p[1];
                        }
                    });
            } else {
                for (out, p) in dst[..nc].iter_mut().zip(pairs.iter()) {
                    *out = p[0] - 2.0 * p[1];
                }
            }
        }
        TransportMode::DiffusionP1 => {
            dst[..nc].copy_from_slice(&sol_g[..nc]);
        }
    }
}

/// Dispatches `y = op * x` to `sp3_matvec` or `p1_matvec`.
fn matvec_within_nem(op: &WithinGroupOperator, x: &[f64], y: &mut [f64]) {
    match op {
        WithinGroupOperator::Sp3(m) => sp3_matvec(m, x, y),
        WithinGroupOperator::P1(m) => p1_matvec(m, x, y),
    }
}

// - structures section                                                               - //

/// Reusable length-`n` work vectors for zero-allocation right-preconditioned `BiCGSTAB`.
struct NemBicgScratch {
    x: Vec<f64>,
    r: Vec<f64>,
    r_hat: Vec<f64>,
    p: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    s: Vec<f64>,
    z: Vec<f64>,
    t: Vec<f64>,
}

impl NemBicgScratch {
    // constructors
    /// Allocates nine length-`n` zero-initialized work vectors for `BiCGSTAB`.
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0_f64; n],
            r: vec![0.0_f64; n],
            r_hat: vec![0.0_f64; n],
            p: vec![0.0_f64; n],
            y: vec![0.0_f64; n],
            v: vec![0.0_f64; n],
            s: vec![0.0_f64; n],
            z: vec![0.0_f64; n],
            t: vec![0.0_f64; n],
        }
    }
}

/// Reusable Arnoldi/Hessenberg workspace for zero-allocation right-preconditioned `GMRES(m)`.
struct NemGmresScratch {
    m_cap: usize,
    x: Vec<f64>,
    w: Vec<f64>,
    v: Vec<f64>,
    z: Vec<f64>,
    h: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y: Vec<f64>,
}

impl NemGmresScratch {
    // constructors
    /// Allocates Arnoldi basis `v`, preconditioned vectors `z`, and Hessenberg buffers for
    /// subspace capacity `m_cap`.
    fn new(n: usize, m_cap: usize) -> Self {
        let mc = m_cap.max(1);
        Self {
            m_cap: mc,
            x: vec![0.0_f64; n],
            w: vec![0.0_f64; n],
            v: vec![0.0_f64; (mc + 1) * n],
            z: vec![0.0_f64; mc * n],
            h: vec![0.0_f64; (mc + 1) * mc],
            cs: vec![0.0_f64; mc],
            sn: vec![0.0_f64; mc],
            g: vec![0.0_f64; mc + 1],
            y: vec![0.0_f64; mc],
        }
    }
}

/// Combined within-group Krylov scratch allocating `GMRES(m)` storage lazily on fallback/selection.
struct NemKrylovScratch {
    bicg: NemBicgScratch,
    gmres: Option<NemGmresScratch>,
}

impl NemKrylovScratch {
    // constructors
    /// Initializes `BiCGSTAB` buffers of length `n` with `GMRES(m)` storage deferred until needed.
    fn new(n: usize) -> Self {
        Self {
            bicg: NemBicgScratch::new(n),
            gmres: None,
        }
    }

    // functions
    /// Ensures the lazy `GMRES(m)` scratch holds at least length `n` and restart capacity `restart`.
    fn ensure_gmres(&mut self, n: usize, restart: usize) -> &mut NemGmresScratch {
        let m_cap = restart.min(n).max(1);
        let rebuild = self
            .gmres
            .as_ref()
            .is_none_or(|g| g.x.len() < n || g.m_cap < m_cap);
        if rebuild {
            self.gmres = Some(NemGmresScratch::new(n, m_cap));
        }
        self.gmres
            .get_or_insert_with(|| NemGmresScratch::new(n, m_cap))
    }
}

/// Per-sweep scratch buffers holding Krylov state, group RHS/solution, and group-major `phi0_cell`.
struct NemSweepWorkspace {
    krylov: NemKrylovScratch,
    group_rhs: Vec<f64>,
    sol_g: Vec<f64>,
    phi0_cell: Vec<f64>,
}

impl NemSweepWorkspace {
    // constructors
    /// Allocates per-group scratch buffers sized to `dof_g`.
    fn new(dof_g: usize) -> Self {
        Self {
            krylov: NemKrylovScratch::new(dof_g),
            group_rhs: vec![0.0_f64; dof_g],
            sol_g: vec![0.0_f64; dof_g],
            phi0_cell: Vec::new(),
        }
    }

    // functions
    fn ensure_phi0_cell(&mut self, len: usize) {
        if self.phi0_cell.len() < len {
            self.phi0_cell.resize(len, 0.0);
        }
    }
}

// - functions section                                                                - //

/// Deterministic 4-slab parallel dot product matching `dot` precision without thread-order jitter.
fn par_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 65_536 {
        return dot(&a[..n], &b[..n]);
    }
    // Fixed 4-slab split + ordered final sum keeps floating-point associativity deterministic
    // regardless of Rayon worker scheduling.
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    a[..n]
        .par_chunks(chunk)
        .zip(b[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|((ac, bc), p_out)| {
            *p_out = dot(ac, bc);
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel fused `r = b - v`, `r_hat = r`, `p = r` returning `r . r`
/// (eliminates two serial 1.6 MB copies and duplicate residual pass on `BiCGSTAB` entry).
fn bicg_init_r_rhat_p(
    n: usize,
    b: &[f64],
    v: &[f64],
    r: &mut [f64],
    r_hat: &mut [f64],
    p: &mut [f64],
) -> f64 {
    if n < 65_536 {
        let mut rr = 0.0_f64;
        for i in 0..n {
            let val = b[i] - v[i];
            r[i] = val;
            r_hat[i] = val;
            p[i] = val;
            rr += val * val;
        }
        return rr;
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    r[..n]
        .par_chunks_mut(chunk)
        .zip(r_hat[..n].par_chunks_mut(chunk))
        .zip(p[..n].par_chunks_mut(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .enumerate()
        .for_each(|(blk, (((rc, rhc), pc), p_out))| {
            let off = blk * chunk;
            let len = rc.len();
            let bc = &b[off..off + len];
            let vc = &v[off..off + len];
            let mut acc = 0.0_f64;
            for i in 0..len {
                let val = bc[i] - vc[i];
                rc[i] = val;
                rhc[i] = val;
                pc[i] = val;
                acc += val * val;
            }
            *p_out = acc;
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel `BiCGSTAB` fused `s = r - alpha * v` returning `s . s`.
fn bicg_s_and_ss(n: usize, r: &[f64], v: &[f64], alpha: f64, s: &mut [f64]) -> f64 {
    if n < 65_536 {
        let mut ss = 0.0_f64;
        for ((sk, &rk), &vk) in s[..n].iter_mut().zip(&r[..n]).zip(&v[..n]) {
            let val = rk - alpha * vk;
            *sk = val;
            ss += val * val;
        }
        return ss;
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    s[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|(((sc, rc), vc), p_out)| {
            let mut acc = 0.0_f64;
            for ((sk, &rk), &vk) in sc.iter_mut().zip(rc).zip(vc) {
                let val = rk - alpha * vk;
                *sk = val;
                acc += val * val;
            }
            *p_out = acc;
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel fused `(t.t, t.s)`.
fn bicg_tt_ts(n: usize, t: &[f64], s: &[f64]) -> (f64, f64) {
    if n < 65_536 {
        let mut tt = 0.0_f64;
        let mut ts = 0.0_f64;
        for (&tk, &sk) in t[..n].iter().zip(&s[..n]) {
            tt += tk * tk;
            ts += tk * sk;
        }
        return (tt, ts);
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [(0.0_f64, 0.0_f64); 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    t[..n]
        .par_chunks(chunk)
        .zip(s[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|((tc, sc), p_out)| {
            let mut ltt = 0.0_f64;
            let mut lts = 0.0_f64;
            for (&tk, &sk) in tc.iter().zip(sc) {
                ltt += tk * tk;
                lts += tk * sk;
            }
            *p_out = (ltt, lts);
        });
    let mut tt = 0.0_f64;
    let mut ts = 0.0_f64;
    for &(ltt, lts) in &part[..n_slabs] {
        tt += ltt;
        ts += lts;
    }
    (tt, ts)
}

/// Deterministic 4-slab parallel fused `x += alpha*y + omega*z`, `r = s - omega*t`, returning `(r.r, r_hat.r)`.
#[allow(
    clippy::too_many_arguments,
    reason = "fused BiCGSTAB update and dual inner product avoiding three passes over memory"
)]
fn bicg_xr_and_dots(
    n: usize,
    alpha: f64,
    omega: f64,
    y: &[f64],
    z: &[f64],
    s: &[f64],
    t: &[f64],
    r_hat: &[f64],
    x: &mut [f64],
    r: &mut [f64],
) -> (f64, f64) {
    if n < 65_536 {
        let mut rr = 0.0_f64;
        let mut rho = 0.0_f64;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            let ri = s[i] - omega * t[i];
            r[i] = ri;
            rr += ri * ri;
            rho += r_hat[i] * ri;
        }
        return (rr, rho);
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [(0.0_f64, 0.0_f64); 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    x[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks_mut(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .enumerate()
        .for_each(|(blk, ((xc, rc), p_out))| {
            let off = blk * chunk;
            let len = xc.len();
            let yc = &y[off..off + len];
            let zc = &z[off..off + len];
            let sc = &s[off..off + len];
            let tc = &t[off..off + len];
            let rhc = &r_hat[off..off + len];
            let mut lrr = 0.0_f64;
            let mut lrho = 0.0_f64;
            for i in 0..len {
                xc[i] += alpha * yc[i] + omega * zc[i];
                let ri = sc[i] - omega * tc[i];
                rc[i] = ri;
                lrr += ri * ri;
                lrho += rhc[i] * ri;
            }
            *p_out = (lrr, lrho);
        });
    let mut rr = 0.0_f64;
    let mut rho = 0.0_f64;
    for &(lrr, lrho) in &part[..n_slabs] {
        rr += lrr;
        rho += lrho;
    }
    (rr, rho)
}

/// Deterministic 4-slab parallel `BiCGSTAB` search-direction update `p = r + beta * (p - omega * v)`.
fn bicg_update_p(n: usize, beta: f64, omega: f64, r: &[f64], v: &[f64], p: &mut [f64]) {
    if n < 65_536 {
        for ((pk, &rk), &vk) in p[..n].iter_mut().zip(&r[..n]).zip(&v[..n]) {
            *pk = rk + beta * (*pk - omega * vk);
        }
        return;
    }
    let chunk = n.div_ceil(4).max(4_096);
    p[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .for_each(|((pc, rc), vc)| {
            for ((pk, &rk), &vk) in pc.iter_mut().zip(rc).zip(vc) {
                *pk = rk + beta * (*pk - omega * vk);
            }
        });
}

/// Zero-allocation right-preconditioned `BiCGSTAB` solving `A x = b` in place into `ws.x`,
/// returning iteration count or [`NeutronicsError::NonConverged`] on breakdown/stagnation.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation in-place BiCGSTAB solver"
)]
fn bicgstab_nem_inplace<FMat, FPrec>(
    n: usize,
    apply_a: &mut FMat,
    apply_prec: &mut FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    ws: &mut NemBicgScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let b_norm = par_dot(&b[..n], &b[..n]).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "BiCGSTAB rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        ws.x[..n].fill(0.0);
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    let breakdown_tol = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);

    match x0 {
        Some(init) if init.len() >= n => ws.x[..n].copy_from_slice(&init[..n]),
        _ => ws.x[..n].fill(0.0),
    }
    apply_a(&ws.x[..n], &mut ws.v[..n]);
    let mut rho_old =
        bicg_init_r_rhat_p(n, b, &ws.v, &mut ws.r, &mut ws.r_hat, &mut ws.p);
    if rho_old.sqrt() <= abs_tol {
        return Ok(0);
    }

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        apply_prec(&ws.p[..n], &mut ws.y[..n]);
        apply_a(&ws.y[..n], &mut ws.v[..n]);
        let denom = par_dot(&ws.r_hat[..n], &ws.v[..n]);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        let ss = bicg_s_and_ss(n, &ws.r, &ws.v, alpha, &mut ws.s);
        if ss.sqrt() <= abs_tol {
            for (xk, &yk) in ws.x[..n].iter_mut().zip(&ws.y[..n]) {
                *xk += alpha * yk;
            }
            return Ok(iter + 1);
        }

        apply_prec(&ws.s[..n], &mut ws.z[..n]);
        apply_a(&ws.z[..n], &mut ws.t[..n]);
        let (tt, ts) = bicg_tt_ts(n, &ws.t, &ws.s);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = ts / tt;
        let (rr_new, rho_new) = bicg_xr_and_dots(
            n, alpha, omega, &ws.y, &ws.z, &ws.s, &ws.t, &ws.r_hat, &mut ws.x, &mut ws.r,
        );
        let r_norm = rr_new.sqrt();
        if !r_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB diverged".to_string(),
            ));
        }
        if r_norm <= abs_tol {
            return Ok(iter + 1);
        }
        if omega.abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega vanished".to_string(),
            ));
        }
        let beta = (rho_new / rho_old) * (alpha / omega);
        bicg_update_p(n, beta, omega, &ws.r, &ws.v, &mut ws.p);
        rho_old = rho_new;
    }
    Err(NeutronicsError::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

/// Executes one right-preconditioned Arnoldi cycle of up to `m` steps using twice-applied
/// modified Gram-Schmidt (`DGKS`) orthogonalization and Givens rotations on the Hessenberg system.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation GMRES Arnoldi cycle"
)]
fn gmres_nem_arnoldi_cycle_inplace<FMat, FPrec>(
    n: usize,
    m: usize,
    abs_tol: f64,
    apply_a: &mut FMat,
    apply_prec: &mut FPrec,
    b: &[f64],
    ws: &mut NemGmresScratch,
    total_iters: &mut usize,
) -> Result<bool, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    apply_a(&ws.x[..n], &mut ws.w[..n]);
    for (wk, &bk) in ws.w[..n].iter_mut().zip(&b[..n]) {
        *wk = bk - *wk;
    }
    let beta = dot(&ws.w[..n], &ws.w[..n]).sqrt();
    if !beta.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "GMRES residual non-finite".to_string(),
        ));
    }
    if beta <= abs_tol {
        return Ok(true);
    }

    for (dst, &src) in ws.v[..n].iter_mut().zip(&ws.w[..n]) {
        *dst = src / beta;
    }
    ws.h[..(m + 1) * m].fill(0.0);
    ws.g[..=m].fill(0.0);
    ws.g[0] = beta;

    let mut k_done = 0_usize;
    for j in 0..m {
        let off = j * n;
        apply_prec(&ws.v[off..off + n], &mut ws.z[off..off + n]);
        apply_a(&ws.z[off..off + n], &mut ws.w[..n]);
        for _pass in 0..2 {
            for i in 0..=j {
                let v_i = &ws.v[i * n..(i + 1) * n];
                let hij = dot(&ws.w[..n], v_i);
                ws.h[i * m + j] += hij;
                for (wr, &vr) in ws.w[..n].iter_mut().zip(v_i) {
                    *wr -= hij * vr;
                }
            }
        }
        let h_next = dot(&ws.w[..n], &ws.w[..n]).sqrt();
        ws.h[(j + 1) * m + j] = h_next;
        let v_next = &mut ws.v[(j + 1) * n..(j + 2) * n];
        if h_next > 1.0e-30 {
            let inv_h = 1.0 / h_next;
            for (dst, &wi) in v_next.iter_mut().zip(&ws.w[..n]) {
                *dst = wi * inv_h;
            }
        } else {
            v_next.fill(0.0);
        }
        for i in 0..j {
            let h_ij = ws.h[i * m + j];
            let h_i1j = ws.h[(i + 1) * m + j];
            ws.h[i * m + j] = ws.cs[i] * h_ij + ws.sn[i] * h_i1j;
            ws.h[(i + 1) * m + j] = -ws.sn[i] * h_ij + ws.cs[i] * h_i1j;
        }
        let h_jj = ws.h[j * m + j];
        let h_j1j = ws.h[(j + 1) * m + j];
        let rho = h_jj.hypot(h_j1j);
        if rho > 0.0 {
            ws.cs[j] = h_jj / rho;
            ws.sn[j] = h_j1j / rho;
        } else {
            ws.cs[j] = 1.0;
            ws.sn[j] = 0.0;
        }
        ws.h[j * m + j] = ws.cs[j] * h_jj + ws.sn[j] * h_j1j;
        ws.h[(j + 1) * m + j] = 0.0;
        ws.g[j + 1] = -ws.sn[j] * ws.g[j];
        ws.g[j] *= ws.cs[j];
        *total_iters += 1;
        k_done = j + 1;
        if ws.g[j + 1].abs() <= abs_tol || h_next <= 1.0e-30 {
            break;
        }
    }

    for i in (0..k_done).rev() {
        let mut sum = ws.g[i];
        for col in (i + 1)..k_done {
            sum -= ws.h[i * m + col] * ws.y[col];
        }
        if ws.h[i * m + i].abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "GMRES singular Hessenberg pivot".to_string(),
            ));
        }
        ws.y[i] = sum / ws.h[i * m + i];
    }
    for (j, &yj) in ws.y[..k_done].iter().enumerate() {
        let z_j = &ws.z[j * n..(j + 1) * n];
        for (xr, &zr) in ws.x[..n].iter_mut().zip(z_j) {
            *xr += yj * zr;
        }
    }
    Ok(ws.g[k_done].abs() <= abs_tol)
}

/// Zero-allocation restarted right-preconditioned `GMRES(m)` solving `A x = b` into `ws.x`,
/// with round-off stagnation acceptance below `roundoff_floor`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation restarted GMRES(m) solver"
)]
fn gmres_nem_inplace<FMat, FPrec>(
    n: usize,
    apply_a: &mut FMat,
    apply_prec: &mut FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    restart: usize,
    tol: f64,
    max_restarts: usize,
    ws: &mut NemGmresScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let m = restart.min(ws.m_cap).min(n).max(1);
    let b_norm = dot(&b[..n], &b[..n]).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "GMRES rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        ws.x[..n].fill(0.0);
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    match x0 {
        Some(init) if init.len() >= n => ws.x[..n].copy_from_slice(&init[..n]),
        _ => ws.x[..n].fill(0.0),
    }
    let mut total_iters = 0_usize;
    let roundoff_floor =
        (1.0e-10 * b_norm).max(256.0 * f64::EPSILON * usize_to_f64(n).sqrt() * b_norm);
    let mut prev_res = f64::INFINITY;
    let mut stagnated = 0_usize;
    for _ in 0..=max_restarts {
        if gmres_nem_arnoldi_cycle_inplace(
            n,
            m,
            abs_tol,
            apply_a,
            apply_prec,
            b,
            ws,
            &mut total_iters,
        )? {
            return Ok(total_iters);
        }
        // Accept inner solves stagnating below the IEEE-754 round-off floor (e.g. 6.7e-12 vs 1e-13).
        let cyc_res = ws.g[m].abs();
        if cyc_res.is_finite() && cyc_res <= roundoff_floor && cyc_res >= 0.95 * prev_res
        {
            stagnated += 1;
            if stagnated >= 2 {
                return Ok(total_iters);
            }
        } else {
            stagnated = 0;
        }
        prev_res = cyc_res;
    }
    apply_a(&ws.x[..n], &mut ws.w[..n]);
    let r_norm = b[..n]
        .iter()
        .zip(&ws.w[..n])
        .map(|(&bi, &axi)| (bi - axi).powi(2))
        .sum::<f64>()
        .sqrt();
    if r_norm <= abs_tol || (r_norm <= roundoff_floor && stagnated >= 1) {
        Ok(total_iters)
    } else {
        Err(NeutronicsError::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

/// Computes core-wide effective kinetics parameters from forward & adjoint nodal eigenvectors.
///
/// # Errors
/// Returns [`NeutronicsError`] if flux lengths mismatch `op` or `<Phi_adj, F Phi>` vanishes.
pub fn compute_nodal_kinetics_params(
    op: &NodalOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, NeutronicsError> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(NeutronicsError::InvalidInput(
            "nodal kinetics flux length mismatch".to_string(),
        ));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "nodal kinetics denominator <Phi_adj, F Phi> vanished".to_string(),
        ));
    }
    let v_inv_phi = op.apply_v_inv(&phi_fwd.0)?;
    let lambda_gen_s = dot(&phi_adj.0, &v_inv_phi) / denom;
    let mut beta_eff_i = Vec::with_capacity(op.delayed_groups);
    let mut beta_eff = 0.0_f64;
    for d in 0..op.delayed_groups {
        let f_d_phi = op.apply_f_delayed_i(d, &phi_fwd.0)?;
        let bi = dot(&phi_adj.0, &f_d_phi) / denom;
        beta_eff += bi;
        beta_eff_i.push(bi);
    }
    Ok(KineticsParams {
        beta_eff_i,
        beta_eff,
        lambda_gen_s,
    })
}

// - structures section                                                               - //

/// Output of a Level 2 Trigonal-Z NEM eigenvalue solve.
#[derive(Clone, Debug)]
pub struct NodalEigenSolution {
    /// Converged effective multiplication factor `k_eff`.
    pub keff: f64,
    /// Converged multi-group flux eigenvector `[phi0_hat, phi2]` (or `phi0` in `P1`).
    pub flux: FluxVec,
    /// Total outer eigenvalue iterations executed across the NLI solve.
    pub outer_iters: usize,
    /// Number of nonlinear nodal `D_hat` coupling updates performed.
    pub nodal_updates: usize,
    /// Final converged normalized nodal current equivalence residual.
    pub max_d_hat_residual: f64,
    /// Normalized global eigenvalue residual `||M^{NEM} Phi - (1/k) F Phi||_2 / ||F Phi||_2`.
    pub residual: f64,
    /// Converged nodal operator `(M^{NEM}, F)` for exact discrete adjoint & kinetics.
    pub nem_operator: NodalOperator,
}

// - functions section                                                                - //

/// Configuration of the next `D_hat` update: smoothly ramps `d_hat_damping` toward `1.0` once the
/// previous update's residual drops below `max(d_hat_release_res, 0.25)` over one decade (while
/// per-face adaptive damping keeps oscillating faces damped individually).
fn dhat_update_config(cfg: &TrigonalNemConfig, prev_residual: f64) -> TrigonalNemConfig {
    let mut eff = *cfg;
    let start_res = cfg.d_hat_release_res.max(0.25);
    if prev_residual <= start_res && cfg.d_hat_release_res > 0.0 {
        let ratio = (start_res / prev_residual.max(1.0e-30)).max(1.0);
        let t = (ratio.log10() * 0.8).clamp(0.0, 1.0);
        eff.d_hat_damping = cfg.d_hat_damping + (1.0 - cfg.d_hat_damping) * t;
    }
    eff
}

// === NLI State, D_hat Equivalence & Wielandt Outer Loop ===

// - structures section                                                               - //

/// Per-face adaptive damping metadata (`8 B`, kept separate from the `32 B` `[f64; 4]` coupling
/// values so `refresh_nli_currents_from_fields` and `refresh_nli_j0_only` stream only `32 B/fg`
/// instead of `88 B/fg`).
#[derive(Clone, Copy)]
struct FaceDampMeta {
    /// Per-face adaptive relaxation multiplier in `[0.25, 2.4]`, halved on `Delta D_hat` sign flips
    /// and secant/Aitken-accelerated on monotone slowly contracting modes.
    omega_f: f32,
    /// Previous step's `Delta D_hat` (preserving sign and contraction ratio in `4 B`).
    prev_delta: f32,
}

impl Default for FaceDampMeta {
    // required functions
    #[inline]
    fn default() -> Self {
        Self {
            omega_f: 1.0,
            prev_delta: 0.0,
        }
    }
}

// - functions section                                                                - //

/// Updates a face's adaptive relaxation factor: halves into `[0.25, 1.0]` on sign flips,
/// recovers `1.35x` toward `1.0` on monotone steps, and once global damping has released
/// (`base_omega >= 0.99`) applies damped per-face secant/Aitken over-relaxation up to `2.4`
/// on genuinely slow monotone Picard modes (`0.45 <= r <= 0.92`, M-matrix guarded at caller).
#[inline]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 storage in 8-byte per-face damping metadata"
)]
fn adaptive_face_omega(meta: &mut FaceDampMeta, base_omega: f64, delta: f64) -> f64 {
    if delta != 0.0 && delta.is_finite() {
        let prev = f64::from(meta.prev_delta);
        if prev != 0.0 && (prev > 0.0) != (delta > 0.0) {
            meta.omega_f = (meta.omega_f.min(1.0) * 0.5).max(0.25);
        } else if prev != 0.0 {
            let w_prev = f64::from(meta.omega_f);
            if w_prev < 1.0 {
                meta.omega_f = (w_prev * 1.35).min(1.0) as f32;
            } else if base_omega >= 0.99 {
                let ad = delta.abs();
                let ap = prev.abs();
                if ad >= 0.50 * ap && ad <= 0.92 * ap {
                    let r = ad / ap;
                    let w_opt = (0.75 * w_prev / (1.0 - r)).clamp(1.0, 1.85);
                    let w_next =
                        (0.5 * w_prev + 0.5 * w_opt).min(w_prev * 1.25).min(1.85);
                    meta.omega_f = w_next as f32;
                } else if ad < 0.25 * ap && w_prev > 1.0 {
                    meta.omega_f = (0.5 * w_prev + 0.5).max(1.0) as f32;
                }
            }
        }
        let stored = if delta.abs() >= 1.0e-35 {
            delta
        } else {
            delta.signum() * 1.0e-35
        };
        meta.prev_delta = stored as f32;
    }
    let cap = if base_omega >= 0.99 { 1.85 } else { 1.0 };
    (base_omega * f64::from(meta.omega_f)).clamp(0.1, cap)
}

// - constants section                                                                - //

/// Face-tile width for cache-tiled parallel `D_hat` updates and packed `asm_packed` assembly
/// (`[tile * n_groups * DHAT_TILE + g * DHAT_TILE + local_f]`).
const DHAT_TILE: usize = 48;

// - structures section                                                               - //

/// Mutable nonlinear nodal-equivalence (`D_hat`) coupling state and immutable deduplicated
/// face conductance/statics tables shared across `NLI` outer cycles.
struct DhatState {
    n_groups: usize,
    n_faces: usize,
    /// Face-major `[f_idx * n_groups + g]` compact nodal coupling values (`32 B` each):
    /// - Interior face: `[delta_tau0, d_hat0, d_hat2, d_hat20]`
    /// - Boundary face: `[0.0, dh_bnd0, dh_bnd2, dh_bnd20]`
    vals: Vec<[f64; 4]>,
    /// Face-major `[f_idx * n_groups + g]` adaptive damping state (`8 B` each, untouched by refreshes).
    meta: Vec<FaceDampMeta>,
    /// Deduplicated immutable `(tau0, tau2)` table slot per face (`u32::MAX` for boundary/zero-area).
    tau_slot: Vec<u32>,
    /// `[slot * n_groups + g]` precomputed `[tau0, tau2]` (typically < 100 KB, L2-resident on SPX).
    tau_table: Vec<[f64; 2]>,
    /// Cache-tiled `[tile * n_groups * DHAT_TILE + g * DHAT_TILE + local_f]` packed assembly terms
    /// (`[dt0, dh0, 5*dh20, 5*dh2]` for interior; `[area*dh_bnd0, 5*area*dh_bnd20, 5*area*dh_bnd2, 0]`
    /// for boundary) enabling contiguous 2 KB streaming reads per tile during `CompactNemBsr` assembly.
    asm_packed: Vec<[f64; 4]>,
    /// Collapsed 1-group net currents per face (`sum_g j0[f, g]`, `2 MB` vs `136 MB` multi-group `face_j0/j2`).
    face_j0_1g: Vec<f64>,
    /// Precomputed cell-major `[cell * n_groups + g]` removal cross section `sig_t - sig_s0[g,g]`.
    sig_r: Vec<f64>,
    /// Per-cell flag indicating at least one nonzero `nu_sig_f` group (skips fission loops in non-fissile cells).
    cell_has_fission: Vec<bool>,
    /// Flux-independent node data and L1-resident material XS tables, built on the first `SP3` update.
    statics: Option<NemStaticsCache>,
}

/// Cell-major `[cell * ng + g]` flux moments and leakages (48 B contiguous per cell-group so
/// `update_one_face_all_groups` streams sequentially across `g = 0..ng` instead of taking 6 strided
/// 800 KB cache misses per group).
#[derive(Clone, Copy, Default)]
struct CellNodalField {
    p0h: f64,
    p2: f64,
    tot0: f64,
    tot2: f64,
    lat0: f64,
    lat2: f64,
}

/// Persistent per-solve scratch buffers for [`perform_dhat_update`] (zero per-update allocation).
struct DhatScratch {
    phi0_cell: Vec<f64>,
    q0_cell: Vec<f64>,
    cell_fields: Vec<CellNodalField>,
    nli_j0: Vec<f64>,
    nli_j2: Vec<f64>,
}

impl DhatScratch {
    // constructors
    /// Allocates persistent Pass 1–3 scratch buffers for `nc` cells, `nf` faces, and `ng` groups.
    fn new(nc: usize, nf: usize, ng: usize) -> Self {
        Self {
            phi0_cell: vec![0.0_f64; nc * ng],
            q0_cell: vec![0.0_f64; nc * ng],
            cell_fields: vec![CellNodalField::default(); nc * ng],
            nli_j0: vec![0.0_f64; nf * ng],
            nli_j2: vec![0.0_f64; nf * ng],
        }
    }
}

/// Compact [`FastNodeStatics`] of every face side, precomputed `(K_own + K_nei)^{-1}` of every
/// unique interior face pair, and material-deduplicated L1-resident XS tables (`~13 KB` vs `130 MB`
/// per-cell XS arrays on SPX).
struct NemStaticsCache {
    n_groups: usize,
    /// Deduplicated material ID per cell (`nc` entries) matching `(d0, d2, sig_r, sig_t, sig_t2, nu_sig_f, chi, scat)`.
    cell_mat: Vec<u32>,
    /// `[mat * n_groups + g]` L1-resident material diffusion and reaction tables.
    mat_d0: Vec<f64>,
    mat_d2: Vec<f64>,
    mat_sig_t: Vec<f64>,
    mat_nu_sig_f: Vec<f64>,
    mat_chi: Vec<f64>,
    mat_has_fission: Vec<bool>,
    /// Slot of each face side: `[2 * f]` owner, `[2 * f + 1]` neighbor (`u32::MAX` = no side).
    side_slot: Vec<u32>,
    /// `[slot * n_groups + g]`.
    table: Vec<FastNodeStatics>,
    /// Unique `(slot_own, slot_nei)` pair index per face (`u32::MAX` for boundary or singular pair).
    pair_slot: Vec<u32>,
    /// `[pair * n_groups + g]` precomputed `(K_own + K_nei)^{-1}` eliminating per-face-group divisions.
    pair_k_inv: Vec<[[f64; 2]; 2]>,
}

impl NemStaticsCache {
    // constructors
    /// `None` when any slot fails the nodal domain checks: the uncached path then reports the
    /// error exactly where it did before (only on active faces).
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds FastNodeStatics slots, L1 XS tables, and (K_own+K_nei)^-1 tables"
    )]
    fn build(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        sig_r: &[f64],
    ) -> Option<Self> {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let faces = mesh.faces();
        let mut cell_mat = vec![0_u32; nc];
        let mut rep_cell: Vec<usize> = Vec::new();
        let mut scat_buckets: Vec<Vec<u32>> = vec![Vec::new(); scat_flat.n_mats.max(1)];

        let cell_xs_eq = |a: usize, b: usize| -> bool {
            let ba = a * ng;
            let bb = b * ng;
            for g in 0..ng {
                if xs.d0[ba + g].to_bits() != xs.d0[bb + g].to_bits()
                    || xs.d2[ba + g].to_bits() != xs.d2[bb + g].to_bits()
                    || sig_r[ba + g].to_bits() != sig_r[bb + g].to_bits()
                    || xs.sig_t[ba + g].to_bits() != xs.sig_t[bb + g].to_bits()
                    || xs.sig_t2[ba + g].to_bits() != xs.sig_t2[bb + g].to_bits()
                    || xs.nu_sig_f[ba + g].to_bits() != xs.nu_sig_f[bb + g].to_bits()
                    || xs.chi[ba + g].to_bits() != xs.chi[bb + g].to_bits()
                {
                    return false;
                }
            }
            true
        };

        for (cell, cm_out) in cell_mat.iter_mut().enumerate().take(nc) {
            let sm = u32_to_usize(scat_flat.cell_mat[cell]);
            let bucket = &mut scat_buckets[sm];
            let found = bucket
                .iter()
                .copied()
                .find(|&id| cell_xs_eq(cell, rep_cell[u32_to_usize(id)]));
            let id = if let Some(existing) = found {
                existing
            } else {
                let next = u32::try_from(rep_cell.len()).ok()?;
                rep_cell.push(cell);
                bucket.push(next);
                next
            };
            *cm_out = id;
        }

        let n_mats = rep_cell.len();
        let mut mat_d0 = Vec::with_capacity(n_mats * ng);
        let mut mat_d2 = Vec::with_capacity(n_mats * ng);
        let mut mat_sig_t = Vec::with_capacity(n_mats * ng);
        let mut mat_nu_sig_f = Vec::with_capacity(n_mats * ng);
        let mut mat_chi = Vec::with_capacity(n_mats * ng);
        let mut mat_has_fission = Vec::with_capacity(n_mats);
        for &rc in &rep_cell {
            let b = rc * ng;
            mat_d0.extend_from_slice(&xs.d0[b..b + ng]);
            mat_d2.extend_from_slice(&xs.d2[b..b + ng]);
            mat_sig_t.extend_from_slice(&xs.sig_t[b..b + ng]);
            mat_nu_sig_f.extend_from_slice(&xs.nu_sig_f[b..b + ng]);
            mat_chi.extend_from_slice(&xs.chi[b..b + ng]);
            mat_has_fission.push(xs.nu_sig_f[b..b + ng].iter().any(|&v| v != 0.0));
        }

        let mut slot_of: HashMap<(u32, u64), u32> = HashMap::new();
        let mut side_slot = vec![u32::MAX; 2 * faces.len()];
        let mut table: Vec<FastNodeStatics> = Vec::new();
        let mut pair_of: HashMap<(u32, u32), u32> = HashMap::new();
        let mut pair_slot = vec![u32::MAX; faces.len()];
        let mut pair_k_inv: Vec<[[f64; 2]; 2]> = Vec::new();

        for (f_idx, f) in faces.iter().enumerate() {
            let neighbor = match &f.kind {
                FaceKind::Interior { neighbor, .. } => topo.neighbor_side[f_idx]
                    .as_ref()
                    .map(|side| (*neighbor, side)),
                FaceKind::Boundary(_) => None,
            };
            let sides = [Some((f.owner, &topo.owner_side[f_idx])), neighbor];
            for (k, side) in sides.iter().enumerate() {
                let Some((cell, side)) = side else { continue };
                let mat = cell_mat[*cell];
                let slot_key = (mat, side.d_self.to_bits());
                let slot = if let Some(&slot) = slot_of.get(&slot_key) {
                    slot
                } else {
                    let slot = u32::try_from(slot_of.len()).ok()?;
                    let rc = rep_cell[u32_to_usize(mat)];
                    for g in 0..ng {
                        let idx = rc * ng + g;
                        let ns = node_statics(
                            xs.d0[idx],
                            xs.d2[idx],
                            sig_r[idx],
                            xs.sig_t2[idx],
                            side.d_self,
                        )
                        .ok()?;
                        table.push(FastNodeStatics::from(ns));
                    }
                    slot_of.insert(slot_key, slot);
                    slot
                };
                side_slot[2 * f_idx + k] = slot;
            }
            let so = side_slot[2 * f_idx];
            let sn = side_slot[2 * f_idx + 1];
            if so != u32::MAX && sn != u32::MAX {
                let pid = if let Some(&pid) = pair_of.get(&(so, sn)) {
                    pid
                } else {
                    let s_own =
                        &table[u32_to_usize(so) * ng..(u32_to_usize(so) + 1) * ng];
                    let s_nei =
                        &table[u32_to_usize(sn) * ng..(u32_to_usize(sn) + 1) * ng];
                    let mut invs = Vec::with_capacity(ng);
                    let mut ok = true;
                    for g in 0..ng {
                        let ko = s_own[g].k_mat;
                        let kn = s_nei[g].k_mat;
                        let m00 = ko[0][0] + kn[0][0];
                        let m01 = ko[0][1] + kn[0][1];
                        let m10 = ko[1][0] + kn[1][0];
                        let m11 = ko[1][1] + kn[1][1];
                        let det = m00 * m11 - m01 * m10;
                        if !det.is_finite() || det.abs() <= 1.0e-30 {
                            ok = false;
                            break;
                        }
                        let inv = 1.0 / det;
                        invs.push([[m11 * inv, -m01 * inv], [-m10 * inv, m00 * inv]]);
                    }
                    let pid = if ok {
                        let pid = u32::try_from(pair_k_inv.len() / ng).ok()?;
                        pair_k_inv.extend_from_slice(&invs);
                        pid
                    } else {
                        u32::MAX
                    };
                    pair_of.insert((so, sn), pid);
                    pid
                };
                pair_slot[f_idx] = pid;
            }
        }
        Some(Self {
            n_groups: ng,
            cell_mat,
            mat_d0,
            mat_d2,
            mat_sig_t,
            mat_nu_sig_f,
            mat_chi,
            mat_has_fission,
            side_slot,
            table,
            pair_slot,
            pair_k_inv,
        })
    }

    // functions
    /// Returns the `[0..n_groups]` [`FastNodeStatics`] slice for face `f_idx`'s owner or neighbor side.
    #[inline]
    fn side_slice(&self, f_idx: usize, neighbor: bool) -> Option<&[FastNodeStatics]> {
        let slot = *self.side_slot.get(2 * f_idx + usize::from(neighbor))?;
        if slot == u32::MAX {
            return None;
        }
        let s = u32_to_usize(slot) * self.n_groups;
        self.table.get(s..s + self.n_groups)
    }

    /// Returns the precomputed `(K_own + K_nei)^{-1}` slice across all groups for interior face `f_idx`.
    #[inline]
    fn pair_inv_slice(&self, f_idx: usize) -> Option<&[[[f64; 2]; 2]]> {
        let pid = *self.pair_slot.get(f_idx)?;
        if pid == u32::MAX {
            return None;
        }
        let s = u32_to_usize(pid) * self.n_groups;
        self.pair_k_inv.get(s..s + self.n_groups)
    }

    #[inline]
    fn d0_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_d0[m..m + self.n_groups]
    }

    #[inline]
    fn d2_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_d2[m..m + self.n_groups]
    }

    #[inline]
    fn sig_t_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_sig_t[m..m + self.n_groups]
    }

    #[inline]
    fn chi_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_chi[m..m + self.n_groups]
    }

    #[inline]
    fn nsf_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_nu_sig_f[m..m + self.n_groups]
    }

    #[inline]
    fn has_fission(&self, cell: usize) -> bool {
        self.mat_has_fission[u32_to_usize(self.cell_mat[cell])]
    }

    #[inline]
    fn same_mat(&self, a: usize, b: usize) -> bool {
        self.cell_mat[a] == self.cell_mat[b]
    }
}

impl DhatState {
    // constructors
    /// Builds [`DhatState`] with deduplicated `(tau0, tau2)` tables, cell-major removal XS
    /// `sig_r` `[cm^-1]`, fission masks, and zero-initialized `asm_packed` tiles.
    #[allow(
        clippy::too_many_lines,
        reason = "builds compact D_hat arrays and deduplicated L2-resident (tau0, tau2) face tables"
    )]
    fn new(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        scat_flat: &FlatScatter,
    ) -> Self {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let mesh_faces = mesh.faces();
        let nf = mesh_faces.len();

        // Deduplicate per-cell `(d0, d2)` profiles (seeded by `scat_flat.cell_mat` buckets) so
        // `(tau0, tau2)` per face collapses from 137 MB to ~40-100 KB on homogeneous/zoned cores.
        let mut cell_dmat = vec![0_u32; nc];
        let mut rep_cell: Vec<usize> = Vec::new();
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); scat_flat.n_mats.max(1)];
        let d_eq = |a: usize, b: usize| -> bool {
            let ba = a * ng;
            let bb = b * ng;
            for g in 0..ng {
                if xs.d0[ba + g].to_bits() != xs.d0[bb + g].to_bits()
                    || xs.d2[ba + g].to_bits() != xs.d2[bb + g].to_bits()
                {
                    return false;
                }
            }
            true
        };
        for (cell, dm_out) in cell_dmat.iter_mut().enumerate().take(nc) {
            let sm = u32_to_usize(scat_flat.cell_mat[cell]);
            let bucket = &mut buckets[sm];
            let found = bucket
                .iter()
                .copied()
                .find(|&id| d_eq(cell, rep_cell[u32_to_usize(id)]));
            let id = if let Some(existing) = found {
                existing
            } else {
                let next = u32::try_from(rep_cell.len()).unwrap_or(u32::MAX);
                rep_cell.push(cell);
                bucket.push(next);
                next
            };
            *dm_out = id;
        }

        let mut tau_map: HashMap<(u32, u32, u64, u64, u64), u32> = HashMap::new();
        let mut tau_slot = vec![u32::MAX; nf];
        let mut tau_table: Vec<[f64; 2]> = Vec::new();
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            if f.area_cm2 == 0.0 {
                continue;
            }
            if let FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } = f.kind
            {
                let mo = cell_dmat[f.owner];
                let mn = cell_dmat[neighbor];
                let key = (
                    mo,
                    mn,
                    f.area_cm2.to_bits(),
                    f.d_owner_cm.to_bits(),
                    d_neighbor_cm.to_bits(),
                );
                let slot = if let Some(&s) = tau_map.get(&key) {
                    s
                } else {
                    let s = u32::try_from(tau_table.len() / ng).unwrap_or(u32::MAX);
                    let i_base = f.owner * ng;
                    let j_base = neighbor * ng;
                    for g in 0..ng {
                        let t0 = f.area_cm2
                            / (f.d_owner_cm / xs.d0[i_base + g]
                                + d_neighbor_cm / xs.d0[j_base + g]);
                        let t2 = f.area_cm2
                            / (f.d_owner_cm / xs.d2[i_base + g]
                                + d_neighbor_cm / xs.d2[j_base + g]);
                        tau_table.push([t0, t2]);
                    }
                    tau_map.insert(key, s);
                    s
                };
                tau_slot[f_idx] = slot;
            }
        }

        let mut sig_r = vec![0.0_f64; nc * ng];
        sig_r
            .par_chunks_mut(ng)
            .enumerate()
            .for_each(|(cell, dst)| {
                let base = cell * ng;
                let s0 = &xs.sig_s0_cells[cell];
                for (g, out) in dst.iter_mut().enumerate() {
                    *out = xs.sig_t[base + g] - s0.diag_entry(g);
                }
            });
        let cell_has_fission: Vec<bool> = (0..nc)
            .map(|c| xs.nu_sig_f[c * ng..(c + 1) * ng].iter().any(|&v| v != 0.0))
            .collect();
        let asm_packed = vec![[0.0_f64; 4]; nf.div_ceil(DHAT_TILE) * ng * DHAT_TILE];
        Self {
            n_groups: ng,
            n_faces: nf,
            vals: vec![[0.0_f64; 4]; nf * ng],
            meta: vec![FaceDampMeta::default(); nf * ng],
            tau_slot,
            tau_table,
            asm_packed,
            face_j0_1g: vec![0.0_f64; nf],
            sig_r,
            cell_has_fission,
            statics: None,
        }
    }

    // functions
    /// Seeds nonlinear `D_hat` coupling terms from a previous converged solve while retaining
    /// freshly computed `tau0`/`tau2` for the updated cross sections.
    fn seed_from_warm(&mut self, mesh: &dyn GeometryEngine, prev: &[[f64; 4]]) {
        let ng = self.n_groups;
        let mesh_faces = mesh.faces();
        self.vals.copy_from_slice(prev);
        self.meta.fill(FaceDampMeta::default());
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            let s = f_idx * ng;
            let t_idx = f_idx / DHAT_TILE;
            let lf = f_idx % DHAT_TILE;
            let is_bnd = matches!(f.kind, FaceKind::Boundary(_));
            for g in 0..ng {
                let v = self.vals[s + g];
                self.asm_packed[(t_idx * ng + g) * DHAT_TILE + lf] = if is_bnd {
                    let a = f.area_cm2;
                    [a * v[1], 5.0 * a * v[3], 5.0 * a * v[2], 0.0]
                } else {
                    [v[0], v[1], 5.0 * v[3], 5.0 * v[2]]
                };
            }
        }
    }

    /// Cache-friendly refresh of `nli_j0` and `nli_j2` reading compact `32 B` `vals`, L2-resident
    /// `tau_table`, and contiguous cell-major `cell_fields` in `DHAT_TILE`-face (`48`-face) tiles.
    /// When `active_groups` is `Some(ag)`, only those groups are refreshed.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "parallel tiled NLI current refresh supporting full-group and selective-group updates"
    )]
    fn refresh_nli_currents_from_fields(
        &self,
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cell_fields: &[CellNodalField],
        active_groups: Option<&[usize]>,
        out_j0: &mut [f64],
        out_j2: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let ng = self.n_groups;
        let mesh_faces = mesh.faces();
        let vals_ro = &self.vals;
        let tau_slot = &self.tau_slot;
        let tau_table = &self.tau_table;
        let is_sp3 = mode == TransportMode::TransportSp3;
        let update_one = |f_idx: usize,
                          j0_slice: &mut [f64],
                          j2_slice: &mut [f64]|
         -> Result<(), NeutronicsError> {
            let f = &mesh_faces[f_idx];
            if f.area_cm2 == 0.0 {
                return Ok(());
            }
            let v_slice = &vals_ro[f_idx * ng..(f_idx + 1) * ng];
            let cf_i = &cell_fields[f.owner * ng..(f.owner + 1) * ng];
            let inv_area = 1.0 / f.area_cm2;
            match &f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let cf_j = &cell_fields[*neighbor * ng..(*neighbor + 1) * ng];
                    let ts = u32_to_usize(tau_slot[f_idx]) * ng;
                    let taus = &tau_table[ts..ts + ng];
                    if let Some(ag) = active_groups {
                        if is_sp3 {
                            for &g in ag {
                                let p0_i = cf_i[g].p0h;
                                let p2_i = cf_i[g].p2;
                                let p0_j = cf_j[g].p0h;
                                let p2_j = cf_j[g].p2;
                                let v = v_slice[g];
                                let [t0, t2] = taus[g];
                                let t0e = t0 + v[0];
                                let dh0 = v[1];
                                j0_slice[g] =
                                    ((t0e - dh0) * p0_i - (t0e + dh0) * p0_j) * inv_area;
                                let dh2 = v[2];
                                j2_slice[g] = ((t2 - dh2) * p2_i
                                    - (t2 + dh2) * p2_j
                                    - v[3] * (p0_i + p0_j))
                                    * inv_area;
                            }
                        } else {
                            for &g in ag {
                                let v = v_slice[g];
                                let t0e = taus[g][0] + v[0];
                                let dh0 = v[1];
                                j0_slice[g] = ((t0e - dh0) * cf_i[g].p0h
                                    - (t0e + dh0) * cf_j[g].p0h)
                                    * inv_area;
                                j2_slice[g] = 0.0;
                            }
                        }
                    } else if is_sp3 {
                        for g in 0..ng {
                            let p0_i = cf_i[g].p0h;
                            let p2_i = cf_i[g].p2;
                            let p0_j = cf_j[g].p0h;
                            let p2_j = cf_j[g].p2;
                            let v = v_slice[g];
                            let [t0, t2] = taus[g];
                            let t0e = t0 + v[0];
                            let dh0 = v[1];
                            j0_slice[g] =
                                ((t0e - dh0) * p0_i - (t0e + dh0) * p0_j) * inv_area;
                            let dh2 = v[2];
                            j2_slice[g] = ((t2 - dh2) * p2_i
                                - (t2 + dh2) * p2_j
                                - v[3] * (p0_i + p0_j))
                                * inv_area;
                        }
                    } else {
                        for g in 0..ng {
                            let v = v_slice[g];
                            let t0e = taus[g][0] + v[0];
                            let dh0 = v[1];
                            j0_slice[g] = ((t0e - dh0) * cf_i[g].p0h
                                - (t0e + dh0) * cf_j[g].p0h)
                                * inv_area;
                            j2_slice[g] = 0.0;
                        }
                    }
                }
                FaceKind::Boundary(bc) => {
                    let eval_bnd_g = |g: usize,
                                      j0_out: &mut f64,
                                      j2_out: &mut f64|
                     -> Result<(), NeutronicsError> {
                        let p0_i = cf_i[g].p0h;
                        let p2_i = cf_i[g].p2;
                        let v = v_slice[g];
                        let (jfvm0, jfvm2, _, _) = fvm_boundary_current_and_diag(
                            mode,
                            bc,
                            xs,
                            (g, f.owner),
                            f.d_owner_cm,
                            p0_i,
                            p2_i,
                        )?;
                        *j0_out = jfvm0 + v[1] * p0_i;
                        *j2_out = if is_sp3 {
                            jfvm2 + v[2] * p2_i + v[3] * p0_i
                        } else {
                            0.0
                        };
                        Ok(())
                    };
                    if let Some(ag) = active_groups {
                        for &g in ag {
                            eval_bnd_g(g, &mut j0_slice[g], &mut j2_slice[g])?;
                        }
                    } else {
                        for g in 0..ng {
                            eval_bnd_g(g, &mut j0_slice[g], &mut j2_slice[g])?;
                        }
                    }
                }
            }
            Ok(())
        };
        if self.n_faces >= 512 {
            out_j0
                .par_chunks_mut(DHAT_TILE * ng)
                .zip(out_j2.par_chunks_mut(DHAT_TILE * ng))
                .enumerate()
                .try_for_each(|(t_idx, (j0_t, j2_t))| {
                    let f_base = t_idx * DHAT_TILE;
                    let n_local = j0_t.len() / ng;
                    for lf in 0..n_local {
                        let s = lf * ng;
                        update_one(
                            f_base + lf,
                            &mut j0_t[s..s + ng],
                            &mut j2_t[s..s + ng],
                        )?;
                    }
                    Ok::<(), NeutronicsError>(())
                })?;
        } else {
            for (f_idx, (j0_s, j2_s)) in
                out_j0.chunks_mut(ng).zip(out_j2.chunks_mut(ng)).enumerate()
            {
                update_one(f_idx, j0_s, j2_s)?;
            }
        }
        Ok(())
    }

    /// Fast 1G-collapsed `face_j0_1g` refresh for the 1G CMFD accelerator: reads compact `32 B`
    /// `vals` + L2-resident `tau_table`, sums `j0` across `g = 0..ng` in registers, and writes one
    /// `f64` per face (`2 MB` vs `68 MB`, eliminating 33x multi-group traffic in `cmfd.assemble_matrix`).
    fn refresh_nli_j0_only(
        &mut self,
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        phi: &[f64],
        p0h_cell: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = self.n_groups;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let is_sp3 = mode == TransportMode::TransportSp3;
        let tile = 256_usize;
        p0h_cell
            .par_chunks_mut(tile * ng)
            .enumerate()
            .for_each(|(t_idx, p_tile)| {
                let c_base = t_idx * tile;
                let n_local = p_tile.len() / ng;
                for lc in 0..n_local {
                    let cell = c_base + lc;
                    let row = &mut p_tile[lc * ng..(lc + 1) * ng];
                    if is_sp3 {
                        for (g, out) in row.iter_mut().enumerate().take(ng) {
                            *out = phi[g * dof_g + 2 * cell];
                        }
                    } else {
                        for (g, out) in row.iter_mut().enumerate().take(ng) {
                            *out = phi[g * dof_g + cell];
                        }
                    }
                }
            });
        let mesh_faces = mesh.faces();
        let vals_ro = &self.vals;
        let tau_slot = &self.tau_slot;
        let tau_table = &self.tau_table;
        let p0h_ro: &[f64] = p0h_cell;
        let eval_j0_1g = |f_idx: usize| -> Result<f64, NeutronicsError> {
            let f = &mesh_faces[f_idx];
            if f.area_cm2 == 0.0 {
                return Ok(0.0);
            }
            let v_slice = &vals_ro[f_idx * ng..(f_idx + 1) * ng];
            let pi = &p0h_ro[f.owner * ng..(f.owner + 1) * ng];
            match &f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let pj = &p0h_ro[*neighbor * ng..(*neighbor + 1) * ng];
                    let ts = u32_to_usize(tau_slot[f_idx]) * ng;
                    let taus = &tau_table[ts..ts + ng];
                    let mut sum = 0.0_f64;
                    for g in 0..ng {
                        let v = v_slice[g];
                        let t0e = taus[g][0] + v[0];
                        let dh0 = v[1];
                        sum += (t0e - dh0) * pi[g] - (t0e + dh0) * pj[g];
                    }
                    Ok(sum / f.area_cm2)
                }
                FaceKind::Boundary(bc) => {
                    let mut sum = 0.0_f64;
                    for g in 0..ng {
                        let p0_i = pi[g];
                        let p2_i = if is_sp3 {
                            phi[g * dof_g + 2 * f.owner + 1]
                        } else {
                            0.0
                        };
                        let (jfvm0, _, _, _) = fvm_boundary_current_and_diag(
                            mode,
                            bc,
                            xs,
                            (g, f.owner),
                            f.d_owner_cm,
                            p0_i,
                            p2_i,
                        )?;
                        sum += jfvm0 + v_slice[g][1] * p0_i;
                    }
                    Ok(sum)
                }
            }
        };
        if self.n_faces >= 512 {
            self.face_j0_1g
                .par_chunks_mut(DHAT_TILE)
                .enumerate()
                .try_for_each(|(t_idx, dst_t)| {
                    let f_base = t_idx * DHAT_TILE;
                    for (lf, out) in dst_t.iter_mut().enumerate() {
                        *out = eval_j0_1g(f_base + lf)?;
                    }
                    Ok::<(), NeutronicsError>(())
                })?;
        } else {
            for (f_idx, out) in self.face_j0_1g.iter_mut().enumerate() {
                *out = eval_j0_1g(f_idx)?;
            }
        }
        Ok(())
    }
}

// - functions section                                                                - //

/// Evaluates FVM boundary net currents `(jfvm0, jfvm2)` and diagonal surface conductances
/// `(h00, h22)` `[1/cm]` for `Albedo` (Marshak Robin) or `DirichletZero` boundaries.
fn fvm_boundary_current_and_diag(
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
) -> Result<(f64, f64, f64, f64), NeutronicsError> {
    let (group, cell) = cell_grp;
    let idx = cell * xs.n_groups + group;
    let d0 = xs.d0[idx];
    let d2 = xs.d2[idx];
    match (mode, bc) {
        (TransportMode::TransportSp3, BoundaryCond::Albedo(alphas)) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h = marshak_surface_matrix_f64(alpha, d0, d2, d_own)?;
            Ok((
                h[0][0] * p0_i + h[0][1] * p2_i,
                h[1][0] * p0_i + h[1][1] * p2_i,
                h[0][0],
                h[1][1],
            ))
        }
        (TransportMode::DiffusionP1, BoundaryCond::Albedo(alphas)) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h00 = marshak_p1_robin_f64(alpha, d0, d_own)?;
            Ok((h00 * p0_i, 0.0, h00, 0.0))
        }
        (TransportMode::TransportSp3, BoundaryCond::DirichletZero) => {
            let h00 = d0 / d_own;
            let h22 = d2 / d_own;
            Ok((h00 * p0_i, h22 * p2_i, h00, h22))
        }
        (TransportMode::DiffusionP1, BoundaryCond::DirichletZero) => {
            let h00 = d0 / d_own;
            Ok((h00 * p0_i, 0.0, h00, 0.0))
        }
        (_, BoundaryCond::MmsFlux(_)) => Err(NeutronicsError::InvalidInput(
            "TrigonalNemSolver does not accept BoundaryCond::MmsFlux".to_string(),
        )),
    }
}

/// Reassembles within-group nodal operator `dst` from the immutable `fvm_op` base plus `dhat`
/// equivalence corrections for `group`, refreshing `compact_dst` in place when `n_cells >= 2_048`.
fn assemble_nem_group_from_fvm_into(
    fvm_op: &WithinGroupOperator,
    mesh: &dyn GeometryEngine,
    slots: &NemSparsitySlots,
    dhat: &DhatState,
    group: usize,
    dst: &mut WithinGroupOperator,
    compact_dst: &mut Option<CompactNemBsr>,
) -> Result<(), NeutronicsError> {
    let ng = dhat.n_groups;
    let faces = mesh.faces();
    match (fvm_op, dst) {
        (WithinGroupOperator::Sp3(fvm_bsr), WithinGroupOperator::Sp3(dst_bsr)) => {
            dst_bsr.blocks.copy_from_slice(&fvm_bsr.blocks);
            let blocks = &mut dst_bsr.blocks;
            for (f_idx, (f, slot)) in
                faces.iter().zip(slots.face_slots.iter()).enumerate()
            {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let v = dhat.vals[f_idx * ng + group];
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dt0 = v[0];
                        let dh0 = v[1];
                        let dh2 = v[2];
                        let dh20 = v[3];
                        blocks[*k_ii][0] += dt0 - dh0;
                        blocks[*k_ij][0] -= dt0 + dh0;
                        blocks[*k_jj][0] += dt0 + dh0;
                        blocks[*k_ji][0] -= dt0 - dh0;

                        blocks[*k_ii][3] -= 5.0 * dh2;
                        blocks[*k_ij][3] -= 5.0 * dh2;
                        blocks[*k_jj][3] += 5.0 * dh2;
                        blocks[*k_ji][3] += 5.0 * dh2;

                        blocks[*k_ii][2] -= 5.0 * dh20;
                        blocks[*k_ij][2] -= 5.0 * dh20;
                        blocks[*k_jj][2] += 5.0 * dh20;
                        blocks[*k_ji][2] += 5.0 * dh20;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        let area = f.area_cm2;
                        blocks[*k_ii][0] += area * v[1];
                        blocks[*k_ii][2] += 5.0 * area * v[3];
                        blocks[*k_ii][3] += 5.0 * area * v[2];
                    }
                }
            }
            if u32_to_usize(dst_bsr.n_cells) >= 2_048 {
                let updated = compact_dst
                    .as_mut()
                    .is_some_and(|c| c.update_values_from_bsr(dst_bsr));
                if !updated {
                    *compact_dst = CompactNemBsr::try_from_bsr(dst_bsr);
                }
            } else {
                *compact_dst = None;
            }
            Ok(())
        }
        (WithinGroupOperator::P1(fvm_csr), WithinGroupOperator::P1(dst_csr)) => {
            dst_csr.values.copy_from_slice(&fvm_csr.values);
            let values = &mut dst_csr.values;
            for (f_idx, (f, slot)) in
                faces.iter().zip(slots.face_slots.iter()).enumerate()
            {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let v = dhat.vals[f_idx * ng + group];
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dt0 = v[0];
                        let dh0 = v[1];
                        values[*k_ii] += dt0 - dh0;
                        values[*k_ij] -= dt0 + dh0;
                        values[*k_jj] += dt0 + dh0;
                        values[*k_ji] -= dt0 - dh0;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        values[*k_ii] += f.area_cm2 * v[1];
                    }
                }
            }
            *compact_dst = None;
            Ok(())
        }
        _ => Err(NeutronicsError::InvalidInput(
            "mismatched FVM/NEM within-group operator mode".to_string(),
        )),
    }
}

// - structures section                                                               - //

/// Read-only per-update snapshot shared across parallel face tiles inside `perform_dhat_update`.
struct CellNodalContext<'a> {
    mode: TransportMode,
    mesh: &'a dyn GeometryEngine,
    xs: &'a MacroXsField,
    topo: &'a NemMeshTopo,
    scat_flat: &'a FlatScatter,
    tl_order: TransverseLeakageOrder,
    keff: f64,
    sig_r: &'a [f64],
    cell_has_fission: &'a [bool],
    phi0_cell: &'a [f64],
    /// Precomputed cell-average total source `q0[cell * ng + g]` (identical across all faces of a cell).
    q0_cell: &'a [f64],
    /// Cell-major `[cell * ng + g]` flux moments and leakages (48 B contiguous per cell-group).
    cell_fields: &'a [CellNodalField],
    /// Face-major `[f_idx * ng + g]` snapshot of NLI currents from start of update.
    face_j0: &'a [f64],
    face_j2: &'a [f64],
    /// Deduplicated immutable `(tau0, tau2)` table per interior face.
    tau_slot: &'a [u32],
    tau_table: &'a [[f64; 2]],
    /// Cached flux-independent node data and L1-resident material XS tables (`SP3`; `None` = uncached).
    statics: Option<&'a NemStaticsCache>,
}

// - functions section                                                                - //

/// Computes `(m1, m2)` Legendre moments of the cell fission source `nu_sig_f / k_eff * phi0`
/// for one `(cell, face_side)` using L1-resident material XS rows when cached.
#[inline]
fn compute_side_fission_m12(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    side_m12: &[[f64; 2]],
) -> [f64; 2] {
    let nsf_slice = if let Some(sc) = ctx.statics {
        if !sc.has_fission(cell) {
            return [0.0, 0.0];
        }
        sc.nsf_row(cell)
    } else {
        if !ctx.cell_has_fission[cell] {
            return [0.0, 0.0];
        }
        let ng = ctx.xs.n_groups;
        &ctx.xs.nu_sig_f[cell * ng..(cell + 1) * ng]
    };
    let inv_k = 1.0 / ctx.keff;
    let mut f = [0.0_f64; 2];
    for (&nsf, m) in nsf_slice.iter().zip(side_m12.iter()) {
        let w = nsf * inv_k;
        f[0] += w * m[0];
        f[1] += w * m[1];
    }
    f
}

/// Computes `[q1, q2]` total source Legendre moments for a single `(cell, group)` from fission
/// moments and off-diagonal isotropic scattering.
#[inline]
fn build_cell_source_m12(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    side_m12: &[[f64; 2]],
    side_fiss: [f64; 2],
) -> [f64; 2] {
    let ng = ctx.xs.n_groups;
    let chi_g = ctx.xs.chi[cell * ng + group];
    let mut q0 = chi_g * side_fiss[0];
    let mut q1 = chi_g * side_fiss[1];
    // Off-diagonal isotropic scattering contribution into `group` (zeros already stripped at build).
    let (others, vals) = ctx.scat_flat.row(cell, group, ng);
    for (&o, &v) in others.iter().zip(vals) {
        let m = side_m12[u32_to_usize(o)];
        q0 += v * m[0];
        q1 += v * m[1];
    }
    [q0, q1]
}

/// Computes the flat transverse leakage `(l0, l2)` perpendicular to `side` for `(cell, group)`
/// by subtracting the directional face-pair current divergence from total cell leakage.
fn cell_transverse_leakages_for_face(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    face_idx: usize,
    side: &FaceSideTopo,
) -> (f64, f64) {
    let ng = ctx.xs.n_groups;
    let cf = ctx.cell_fields[cell * ng + group];
    let tot0 = cf.tot0;
    let tot2 = cf.tot2;

    if let Some(opp_idx) = side.opp_face_idx {
        let faces = ctx.mesh.faces();
        let gf = face_idx * ng + group;
        let sgn_f = if faces[face_idx].owner == cell {
            1.0
        } else {
            -1.0
        };
        let j_f0 = sgn_f * ctx.face_j0[gf];
        let j_f2 = sgn_f * ctx.face_j2[gf];
        let g_opp = opp_idx * ng + group;
        let sgn_o = if faces[opp_idx].owner == cell {
            1.0
        } else {
            -1.0
        };
        let j_o0 = sgn_o * ctx.face_j0[g_opp];
        let j_o2 = sgn_o * ctx.face_j2[g_opp];
        let len = 2.0 * side.d_self;
        let l_dir0 = (j_f0 + j_o0) / len;
        let l_dir2 = (j_f2 + j_o2) / len;
        (tot0 - l_dir0, tot2 - l_dir2)
    } else if ctx.topo.has_axial_faces {
        // Lateral triangular face in 3D Hex-Z: reuse precomputed planar leakage `cf.lat0/2`
        // (`tot = ax + lat`, so `ax + 0.5 * lat = tot - 0.5 * lat`) without re-scanning cell faces.
        (tot0 - 0.5 * cf.lat0, tot2 - 0.5 * cf.lat2)
    } else {
        // Pure 2D triangular face: half of planar divergence plus optional Bz^2 term.
        let bz2 = ctx.mesh.axial_buckling_sq().unwrap_or(0.0);
        let (d0_g, d2_g) = if let Some(sc) = ctx.statics {
            (sc.d0_row(cell)[group], sc.d2_row(cell)[group])
        } else {
            let idx = cell * ng + group;
            (ctx.xs.d0[idx], ctx.xs.d2[idx])
        };
        let bz0 = d0_g * bz2 * cf.p0h;
        let bz2_term = d2_g * bz2 * cf.p2;
        let lat0 = tot0 - bz0;
        let lat2 = tot2 - bz2_term;
        (bz0 + 0.5 * lat0, bz2_term + 0.5 * lat2)
    }
}

/// Smooth fourth-order material-similarity weight `1 / (1 + (jump / 0.03)^4)` in `(0, 1]`
/// suppressing transverse-leakage stencil coupling across discontinuous XS interfaces.
fn material_similarity_weight(
    xs: &MacroXsField,
    cell_i: usize,
    cell_j: usize,
    group: usize,
) -> f64 {
    let ng = xs.n_groups;
    let ii = cell_i * ng + group;
    let jj = cell_j * ng + group;
    let rel_d0 = (xs.d0[ii] - xs.d0[jj]).abs() / xs.d0[ii].max(xs.d0[jj]).max(1.0e-30);
    let rel_st =
        (xs.sig_t[ii] - xs.sig_t[jj]).abs() / xs.sig_t[ii].max(xs.sig_t[jj]).max(1.0e-30);
    let max_nsf = xs.nu_sig_f[ii].abs().max(xs.nu_sig_f[jj].abs());
    let rel_nsf = if max_nsf > 1.0e-12 {
        (xs.nu_sig_f[ii] - xs.nu_sig_f[jj]).abs() / max_nsf
    } else {
        0.0
    };
    let jump = rel_d0.max(rel_st).max(rel_nsf);
    let x = jump / 0.03;
    1.0 / (1.0 + x * x * x * x)
}

/// Monotone C^inf contractive soft-saturation weight for transverse-leakage reconstruction:
/// `w(r) = (1 + (r/R)^4)^{-1/4}` guarantees `g(r) = r * w(r)` is strictly increasing with
/// `0 < g'(r) <= 1` everywhere (eliminating fold/hysteresis domino waves across steep fast-group
/// reflector gradients while staying `>= 0.999` on smooth core profiles and bounding step jumps
/// smoothly to `<= R`).
#[inline]
fn tl_step_jump_weight(yi: f64, y_side: f64, d_opp: f64) -> f64 {
    let yi_abs = yi.abs();
    let d_side = (y_side - yi).abs();
    let ys_abs = y_side.abs();
    let r = if d_opp <= yi_abs {
        d_side.min(ys_abs) / yi_abs.max(1.0e-30)
    } else {
        (d_side / d_opp.max(1.0e-30)).min(ys_abs / yi_abs.max(1.0e-30))
    };
    let x = r * 0.25;
    let x2 = x * x;
    let x4 = x2 * x2;
    if x4 <= 1.0e-16 {
        return 1.0;
    }
    1.0 / (1.0 + x4).sqrt().sqrt()
}

// - structures section                                                               - //

/// Precomputed geometry coefficients for one-sided quadratic Legendre reconstruction (zero
/// divisions inside the group loop).
#[derive(Clone, Copy)]
struct OneSidedQuadCoeffs {
    inv_u1: f64,
    u1: f64,
    p1: f64,
    u2: f64,
    inv_det: f64,
    valid_quad: bool,
    dir: f64,
}

impl OneSidedQuadCoeffs {
    // constructors
    /// Precomputes Vandermonde coefficients for half-width ratios `(r1, r2)` and axis sign `dir`.
    #[inline]
    fn new(r1: f64, r2: f64, dir: f64) -> Self {
        let u1 = 1.0 + r1;
        let p1 = u1 * (1.0 + 2.0 * r1);
        let a0 = 1.0 + 2.0 * r1;
        let b0 = a0 + 2.0 * r2;
        let u2 = a0 + r2;
        let p2 = 0.5 * (a0.powi(2) + a0 * b0 + b0.powi(2) - 1.0);
        let det = u1 * p2 - u2 * p1;
        let valid_quad = det.abs() > 1.0e-30;
        Self {
            inv_u1: 1.0 / u1,
            u1,
            p1,
            u2,
            inv_det: if valid_quad { 1.0 / det } else { 0.0 },
            valid_quad,
            dir,
        }
    }

    // functions
    /// Evaluates blended one-sided quadratic/linear Legendre moments `[yi, c1, c2]` weighted by `w12`.
    #[inline]
    fn eval(&self, yi: f64, y1: f64, y2: f64, w12: f64) -> [f64; 3] {
        let dy1 = y1 - yi;
        let lin1 = self.dir * dy1 * self.inv_u1;
        if w12 <= 0.0 || !self.valid_quad {
            return [yi, lin1, 0.0];
        }
        let dy2 = y2 - yi;
        let c2 = (self.u1 * dy2 - self.u2 * dy1) * self.inv_det;
        let c1 = self.dir * (dy1 - self.p1 * c2) * self.inv_u1;
        [yi, w12 * c1 + (1.0 - w12) * lin1, w12 * c2]
    }
}

// - functions section                                                                - //

/// Fast path for [`material_similarity_weight`] returning `1.0` when both cells share a
/// deduplicated material ID or bit-identical `(d0, sig_t, nu_sig_f)`.
#[inline]
fn cell_pair_mat_sim(ctx: &CellNodalContext<'_>, ci: usize, cj: usize, g: usize) -> f64 {
    if let Some(sc) = ctx.statics {
        if sc.same_mat(ci, cj) {
            return 1.0;
        }
        let d0i = sc.d0_row(ci)[g];
        let d0j = sc.d0_row(cj)[g];
        let sti = sc.sig_t_row(ci)[g];
        let stj = sc.sig_t_row(cj)[g];
        let nsfi = sc.nsf_row(ci)[g];
        let nsfj = sc.nsf_row(cj)[g];
        let rel_d0 = (d0i - d0j).abs() / d0i.max(d0j).max(1.0e-30);
        let rel_st = (sti - stj).abs() / sti.max(stj).max(1.0e-30);
        let max_nsf = nsfi.abs().max(nsfj.abs());
        let rel_nsf = if max_nsf > 1.0e-12 {
            (nsfi - nsfj).abs() / max_nsf
        } else {
            0.0
        };
        let x = rel_d0.max(rel_st).max(rel_nsf) / 0.03;
        return 1.0 / (1.0 + x * x * x * x);
    }
    let ng = ctx.xs.n_groups;
    if ctx.scat_flat.cell_mat[ci] == ctx.scat_flat.cell_mat[cj]
        && ctx.xs.d0[ci * ng + g].to_bits() == ctx.xs.d0[cj * ng + g].to_bits()
        && ctx.xs.sig_t[ci * ng + g].to_bits() == ctx.xs.sig_t[cj * ng + g].to_bits()
        && ctx.xs.nu_sig_f[ci * ng + g].to_bits()
            == ctx.xs.nu_sig_f[cj * ng + g].to_bits()
    {
        1.0
    } else {
        material_similarity_weight(ctx.xs, ci, cj, g)
    }
}

/// Diffusion-coefficient-scaled neighbor transverse leakage `v_other * (d_i / d_other)`,
/// bit-exact pass-through when `d_i` and `d_other` match.
#[inline]
fn scale_tl_val(v_other: f64, di: f64, do_val: f64) -> f64 {
    if di.to_bits() == do_val.to_bits() {
        v_other
    } else {
        v_other * (di / do_val.max(1.0e-30))
    }
}

/// Loop-interchanged quadratic transverse-leakage reconstruction for BOTH `l0` and `l2` across
/// ALL groups `0..ng` in a single pass (zero `&dyn Fn` calls, hoisted topology/reciprocals,
/// L1-resident material XS tables, shared `mat_sim` across `l0` and `l2`).
#[allow(
    clippy::too_many_lines,
    reason = "loop-interchanged L0+L2 quadratic transverse-leakage reconstruction hoisting topology and reciprocals"
)]
fn reconstruct_tl_l0_l2_all_groups(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    side: &FaceSideTopo,
    groups: Option<&[usize]>,
    l0_out: &mut [[f64; 3]],
    l2_out: &mut [[f64; 3]],
) {
    let ng = ctx.xs.n_groups;
    let is_sp3 = ctx.mode == TransportMode::TransportSp3;
    let cf_i = &ctx.cell_fields[cell * ng..(cell + 1) * ng];
    let d0_of = |c: usize| -> &[f64] {
        ctx.statics
            .map_or_else(|| &ctx.xs.d0[c * ng..(c + 1) * ng], |sc| sc.d0_row(c))
    };
    let d2_of = |c: usize| -> &[f64] {
        ctx.statics
            .map_or_else(|| &ctx.xs.d2[c * ng..(c + 1) * ng], |sc| sc.d2_row(c))
    };
    let d0_i = d0_of(cell);
    let d2_i = d2_of(cell);

    match (&side.back, side.fwd_cell, side.fwd_boundary) {
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            Some((r_cell, rr)),
            _,
        ) => {
            let lc = *l_cell;
            let rl = *rl;
            let cf_l = &ctx.cell_fields[lc * ng..(lc + 1) * ng];
            let cf_r = &ctx.cell_fields[r_cell * ng..(r_cell + 1) * ng];
            let d0_l = d0_of(lc);
            let d0_r = d0_of(r_cell);
            let d2_l = d2_of(lc);
            let d2_r = d2_of(r_cell);
            let same_l = ctx.statics.is_some_and(|sc| sc.same_mat(cell, lc));
            let same_r = ctx.statics.is_some_and(|sc| sc.same_mat(cell, r_cell));
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_sum = 1.0 / (1.0 + rl + rr);
            let c1_scale = 1.0 + 2.0 * rr;
            let lo_q = side
                .back2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rl, r2, -1.0)));
            let ro_q = side
                .fwd2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rr, r2, 1.0)));

            let mut eval_g = |g: usize| {
                let ms_l = if same_l {
                    1.0
                } else {
                    cell_pair_mat_sim(ctx, cell, lc, g)
                };
                let ms_r = if same_r {
                    1.0
                } else {
                    cell_pair_mat_sim(ctx, cell, r_cell, g)
                };
                let ms_l2 = lo_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, lc, c2, g));
                let ms_r2 =
                    ro_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, r_cell, c2, g));

                // L0
                let yi0 = cf_i[g].lat0;
                let di0 = d0_i[g].max(1.0e-30);
                let yl0 = if same_l {
                    cf_l[g].lat0
                } else {
                    scale_tl_val(cf_l[g].lat0, di0, d0_l[g])
                };
                let yr0 = if same_r {
                    cf_r[g].lat0
                } else {
                    scale_tl_val(cf_r[g].lat0, di0, d0_r[g])
                };
                let wl0 = ms_l * tl_step_jump_weight(yi0, yl0, (yr0 - yi0).abs());
                let wr0 = ms_r * tl_step_jump_weight(yi0, yr0, (yl0 - yi0).abs());
                let wc0 = wl0 * wr0;
                let wlo0 = wl0 * (1.0 - wr0);
                let wro0 = (1.0 - wl0) * wr0;
                let mut m1 = 0.0_f64;
                let mut m2 = 0.0_f64;
                if wc0 > 0.0 {
                    let c2_c =
                        f64::midpoint((yl0 - yi0) * inv_1pl, (yr0 - yi0) * inv_1pr)
                            * inv_sum;
                    let c1_c = (yr0 - yi0) * inv_1pr - c1_scale * c2_c;
                    m1 += wc0 * c1_c;
                    m2 += wc0 * c2_c;
                }
                if wlo0 > 0.0 {
                    let m_lo = if let Some((c2, qc)) = lo_q {
                        let y2 = scale_tl_val(
                            ctx.cell_fields[c2 * ng + g].lat0,
                            di0,
                            d0_of(c2)[g],
                        );
                        let w12 = ms_l2 * tl_step_jump_weight(yl0, y2, (yl0 - yi0).abs());
                        qc.eval(yi0, yl0, y2, w12)
                    } else {
                        [yi0, -(yl0 - yi0) * inv_1pl, 0.0]
                    };
                    m1 += wlo0 * m_lo[1];
                    m2 += wlo0 * m_lo[2];
                }
                if wro0 > 0.0 {
                    let m_ro = if let Some((c2, qc)) = ro_q {
                        let y2 = scale_tl_val(
                            ctx.cell_fields[c2 * ng + g].lat0,
                            di0,
                            d0_of(c2)[g],
                        );
                        let w12 = ms_r2 * tl_step_jump_weight(yr0, y2, (yr0 - yi0).abs());
                        qc.eval(yi0, yr0, y2, w12)
                    } else {
                        [yi0, (yr0 - yi0) * inv_1pr, 0.0]
                    };
                    m1 += wro0 * m_ro[1];
                    m2 += wro0 * m_ro[2];
                }
                l0_out[g] = [yi0, m1, m2];

                // L2
                if is_sp3 {
                    let yi2 = cf_i[g].lat2;
                    let di2 = d2_i[g].max(1.0e-30);
                    let yl2 = if same_l {
                        cf_l[g].lat2
                    } else {
                        scale_tl_val(cf_l[g].lat2, di2, d2_l[g])
                    };
                    let yr2 = if same_r {
                        cf_r[g].lat2
                    } else {
                        scale_tl_val(cf_r[g].lat2, di2, d2_r[g])
                    };
                    let wl2 = ms_l * tl_step_jump_weight(yi2, yl2, (yr2 - yi2).abs());
                    let wr2 = ms_r * tl_step_jump_weight(yi2, yr2, (yl2 - yi2).abs());
                    let wc2 = wl2 * wr2;
                    let wlo2 = wl2 * (1.0 - wr2);
                    let wro2 = (1.0 - wl2) * wr2;
                    let mut n1 = 0.0_f64;
                    let mut n2 = 0.0_f64;
                    if wc2 > 0.0 {
                        let c2_c =
                            f64::midpoint((yl2 - yi2) * inv_1pl, (yr2 - yi2) * inv_1pr)
                                * inv_sum;
                        let c1_c = (yr2 - yi2) * inv_1pr - c1_scale * c2_c;
                        n1 += wc2 * c1_c;
                        n2 += wc2 * c2_c;
                    }
                    if wlo2 > 0.0 {
                        let m_lo = if let Some((c2, qc)) = lo_q {
                            let y2 = scale_tl_val(
                                ctx.cell_fields[c2 * ng + g].lat2,
                                di2,
                                d2_of(c2)[g],
                            );
                            let w12 =
                                ms_l2 * tl_step_jump_weight(yl2, y2, (yl2 - yi2).abs());
                            qc.eval(yi2, yl2, y2, w12)
                        } else {
                            [yi2, -(yl2 - yi2) * inv_1pl, 0.0]
                        };
                        n1 += wlo2 * m_lo[1];
                        n2 += wlo2 * m_lo[2];
                    }
                    if wro2 > 0.0 {
                        let m_ro = if let Some((c2, qc)) = ro_q {
                            let y2 = scale_tl_val(
                                ctx.cell_fields[c2 * ng + g].lat2,
                                di2,
                                d2_of(c2)[g],
                            );
                            let w12 =
                                ms_r2 * tl_step_jump_weight(yr2, y2, (yr2 - yi2).abs());
                            qc.eval(yi2, yr2, y2, w12)
                        } else {
                            [yi2, (yr2 - yi2) * inv_1pr, 0.0]
                        };
                        n1 += wro2 * m_ro[1];
                        n2 += wro2 * m_ro[2];
                    }
                    l2_out[g] = [yi2, n1, n2];
                } else {
                    l2_out[g] = [0.0; 3];
                }
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
            }
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let cf_r = &ctx.cell_fields[r_cell * ng..(r_cell + 1) * ng];
            let d0_r = d0_of(r_cell);
            let d2_r = d2_of(r_cell);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_dir = 1.0 / (2.0 + 2.0 * rr);
            let inv_ref = 1.0 / ((1.0 + rr) * (4.0 + 2.0 * rr));
            let ro_q = side
                .fwd2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rr, r2, 1.0)));

            let mut eval_g = |g: usize| {
                let ms_r = cell_pair_mat_sim(ctx, cell, r_cell, g);
                let ms_r2 =
                    ro_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, r_cell, c2, g));
                let eval_bnd =
                    |yi: f64, di: f64, vr: f64, dr: f64, is_l2: bool| -> [f64; 3] {
                        let yr = scale_tl_val(vr, di, dr);
                        let wr = ms_r * tl_step_jump_weight(yi, yr, 0.0);
                        if wr <= 0.0 {
                            return [yi, 0.0, 0.0];
                        }
                        let m_b = match kind {
                            BoundarySupport::DirichletZero => {
                                let c2 = ((yr - yi) * inv_1pr - yi) * inv_dir;
                                [yi, yi + c2, c2]
                            }
                            BoundarySupport::Reflective => {
                                let c2 = (yr - yi) * inv_ref;
                                [yi, 3.0 * c2, c2]
                            }
                            BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                                if let Some((c2, qc)) = ro_q {
                                    let (v2, d2v) = if is_l2 {
                                        (ctx.cell_fields[c2 * ng + g].lat2, d2_of(c2)[g])
                                    } else {
                                        (ctx.cell_fields[c2 * ng + g].lat0, d0_of(c2)[g])
                                    };
                                    let y2 = scale_tl_val(v2, di, d2v);
                                    let w12 = ms_r2
                                        * tl_step_jump_weight(yr, y2, (yr - yi).abs());
                                    qc.eval(yi, yr, y2, w12)
                                } else {
                                    [yi, (yr - yi) * inv_1pr, 0.0]
                                }
                            }
                        };
                        [yi, wr * m_b[1], wr * m_b[2]]
                    };
                l0_out[g] = eval_bnd(
                    cf_i[g].lat0,
                    d0_i[g].max(1.0e-30),
                    cf_r[g].lat0,
                    d0_r[g],
                    false,
                );
                l2_out[g] = if is_sp3 {
                    eval_bnd(
                        cf_i[g].lat2,
                        d2_i[g].max(1.0e-30),
                        cf_r[g].lat2,
                        d2_r[g],
                        true,
                    )
                } else {
                    [0.0; 3]
                };
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
            }
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let lc = *l_cell;
            let rl = *rl;
            let cf_l = &ctx.cell_fields[lc * ng..(lc + 1) * ng];
            let d0_l = d0_of(lc);
            let d2_l = d2_of(lc);
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_dir = 1.0 / (2.0 + 2.0 * rl);
            let inv_ref = 1.0 / ((1.0 + rl) * (4.0 + 2.0 * rl));
            let lo_q = side
                .back2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rl, r2, -1.0)));

            let mut eval_g = |g: usize| {
                let ms_l = cell_pair_mat_sim(ctx, cell, lc, g);
                let ms_l2 = lo_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, lc, c2, g));
                let eval_bnd =
                    |yi: f64, di: f64, vl: f64, dl: f64, is_l2: bool| -> [f64; 3] {
                        let yl = scale_tl_val(vl, di, dl);
                        let wl = ms_l * tl_step_jump_weight(yi, yl, 0.0);
                        if wl <= 0.0 {
                            return [yi, 0.0, 0.0];
                        }
                        let m_b = match b_kind {
                            BoundarySupport::DirichletZero => {
                                let c2 = ((yl - yi) * inv_1pl - yi) * inv_dir;
                                [yi, -(yi + c2), c2]
                            }
                            BoundarySupport::Reflective => {
                                let c2 = (yl - yi) * inv_ref;
                                [yi, -3.0 * c2, c2]
                            }
                            BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                                if let Some((c2, qc)) = lo_q {
                                    let (v2, d2v) = if is_l2 {
                                        (ctx.cell_fields[c2 * ng + g].lat2, d2_of(c2)[g])
                                    } else {
                                        (ctx.cell_fields[c2 * ng + g].lat0, d0_of(c2)[g])
                                    };
                                    let y2 = scale_tl_val(v2, di, d2v);
                                    let w12 = ms_l2
                                        * tl_step_jump_weight(yl, y2, (yl - yi).abs());
                                    qc.eval(yi, yl, y2, w12)
                                } else {
                                    [yi, -(yl - yi) * inv_1pl, 0.0]
                                }
                            }
                        };
                        [yi, wl * m_b[1], wl * m_b[2]]
                    };
                l0_out[g] = eval_bnd(
                    cf_i[g].lat0,
                    d0_i[g].max(1.0e-30),
                    cf_l[g].lat0,
                    d0_l[g],
                    false,
                );
                l2_out[g] = if is_sp3 {
                    eval_bnd(
                        cf_i[g].lat2,
                        d2_i[g].max(1.0e-30),
                        cf_l[g].lat2,
                        d2_l[g],
                        true,
                    )
                } else {
                    [0.0; 3]
                };
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
            }
        }
        _ => {
            if let Some(ag) = groups {
                for &g in ag {
                    l0_out[g] = [cf_i[g].lat0, 0.0, 0.0];
                    l2_out[g] = if is_sp3 {
                        [cf_i[g].lat2, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    };
                }
            } else {
                for g in 0..ng {
                    l0_out[g] = [cf_i[g].lat0, 0.0, 0.0];
                    l2_out[g] = if is_sp3 {
                        [cf_i[g].lat2, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    };
                }
            }
        }
    }
}

/// Scalar fallback reconstructing quadratic transverse-leakage moments `[l0, l1, l2]` for one
/// `(cell, group, side)` with material-similarity and monotone step-jump blending.
#[allow(
    clippy::too_many_lines,
    reason = "transverse-leakage Legendre moment reconstruction with equal-material fast paths and WENO step damping"
)]
fn reconstruct_tl_moments(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    side: &FaceSideTopo,
    d_arr: &[f64],
    val_fn: &dyn Fn(usize) -> f64,
) -> [f64; 3] {
    let ng = ctx.xs.n_groups;
    let yi = val_fn(cell);
    let di = d_arr[cell * ng + group].max(1.0e-30);
    let cell_mats = &ctx.scat_flat.cell_mat;
    let mat_sim = |ci: usize, cj: usize| -> f64 {
        if cell_mats[ci] == cell_mats[cj]
            && ctx.xs.d0[ci * ng + group].to_bits()
                == ctx.xs.d0[cj * ng + group].to_bits()
            && ctx.xs.sig_t[ci * ng + group].to_bits()
                == ctx.xs.sig_t[cj * ng + group].to_bits()
            && ctx.xs.nu_sig_f[ci * ng + group].to_bits()
                == ctx.xs.nu_sig_f[cj * ng + group].to_bits()
        {
            1.0
        } else {
            material_similarity_weight(ctx.xs, ci, cj, group)
        }
    };
    let scaled_val = |other: usize| -> f64 {
        let do_val = d_arr[other * ng + group].max(1.0e-30);
        if di.to_bits() == do_val.to_bits() {
            val_fn(other)
        } else {
            val_fn(other) * (di / do_val)
        }
    };
    let one_sided_smooth =
        |c1: usize, r1: f64, c2_opt: Option<(usize, f64)>, dir: f64| -> [f64; 3] {
            let y1 = scaled_val(c1);
            let lin = [yi, dir * (y1 - yi) / (1.0 + r1), 0.0];
            if let Some((c2, r2)) = c2_opt {
                let y2 = scaled_val(c2);
                let w12 = mat_sim(c1, c2) * tl_step_jump_weight(y1, y2, (y1 - yi).abs());
                if w12 <= 0.0 {
                    lin
                } else {
                    let quad = one_sided_quadratic_moments(yi, y1, r1, y2, r2, dir);
                    [yi, w12 * quad[1] + (1.0 - w12) * lin[1], w12 * quad[2]]
                }
            } else {
                lin
            }
        };

    match (&side.back, side.fwd_cell, side.fwd_boundary) {
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            Some((r_cell, rr)),
            _,
        ) => {
            let yl = scaled_val(*l_cell);
            let yr = scaled_val(r_cell);
            let wl =
                mat_sim(cell, *l_cell) * tl_step_jump_weight(yi, yl, (yr - yi).abs());
            let wr = mat_sim(cell, r_cell) * tl_step_jump_weight(yi, yr, (yl - yi).abs());
            let wc = wl * wr;
            let wlo = wl * (1.0 - wr);
            let wro = (1.0 - wl) * wr;
            let wflat = (1.0 - wl) * (1.0 - wr);
            let mut m0 = wflat * yi;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            if wc > 0.0 {
                let c2_c = f64::midpoint((yl - yi) / (1.0 + rl), (yr - yi) / (1.0 + rr))
                    / (1.0 + rl + rr);
                let c1_c = (yr - yi) / (1.0 + rr) - (1.0 + 2.0 * rr) * c2_c;
                m0 += wc * yi;
                m1 += wc * c1_c;
                m2 += wc * c2_c;
            }
            if wlo > 0.0 {
                let m_lo = one_sided_smooth(*l_cell, *rl, side.back2_cell, -1.0);
                m0 += wlo * m_lo[0];
                m1 += wlo * m_lo[1];
                m2 += wlo * m_lo[2];
            }
            if wro > 0.0 {
                let m_ro = one_sided_smooth(r_cell, rr, side.fwd2_cell, 1.0);
                m0 += wro * m_ro[0];
                m1 += wro * m_ro[1];
                m2 += wro * m_ro[2];
            }
            [m0, m1, m2]
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let yr = scaled_val(r_cell);
            let wr = mat_sim(cell, r_cell) * tl_step_jump_weight(yi, yr, 0.0);
            if wr <= 0.0 {
                return [yi, 0.0, 0.0];
            }
            let m_b = match kind {
                BoundarySupport::DirichletZero => {
                    let c2 = ((yr - yi) / (1.0 + rr) - yi) / (2.0 + 2.0 * rr);
                    [yi, yi + c2, c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yr - yi) / ((1.0 + rr) * (4.0 + 2.0 * rr));
                    [yi, 3.0 * c2, c2]
                }
                BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                    one_sided_smooth(r_cell, rr, side.fwd2_cell, 1.0)
                }
            };
            [yi, wr * m_b[1], wr * m_b[2]]
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let yl = scaled_val(*l_cell);
            let wl = mat_sim(cell, *l_cell) * tl_step_jump_weight(yi, yl, 0.0);
            if wl <= 0.0 {
                return [yi, 0.0, 0.0];
            }
            let m_b = match b_kind {
                BoundarySupport::DirichletZero => {
                    let c2 = ((yl - yi) / (1.0 + rl) - yi) / (2.0 + 2.0 * rl);
                    [yi, -(yi + c2), c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yl - yi) / ((1.0 + rl) * (4.0 + 2.0 * rl));
                    [yi, -3.0 * c2, c2]
                }
                BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                    one_sided_smooth(*l_cell, *rl, side.back2_cell, -1.0)
                }
            };
            [yi, wl * m_b[1], wl * m_b[2]]
        }
        _ => [yi, 0.0, 0.0],
    }
}

/// Builds a single 1D nodal input [`NemNode1d`] for `cell` and `group` on `side`, negating odd
/// Legendre moments (`q1`, `l1`) when `is_neighbor = true` to align with the owner's `+u` axis.
#[allow(
    clippy::too_many_arguments,
    reason = "builds 1D nodal input for owner (aligned with +u) or neighbor (negating odd P1 moments)"
)]
fn build_node_1d(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    face_idx: usize,
    side: &FaceSideTopo,
    side_m12: &[[f64; 2]],
    side_fiss: [f64; 2],
    is_neighbor: bool,
) -> NemNode1d {
    let ng = ctx.xs.n_groups;
    let idx = cell * ng + group;
    let cf = ctx.cell_fields[idx];
    let sig_r = ctx.sig_r[idx];
    let q12 = build_cell_source_m12(ctx, cell, group, side_m12, side_fiss);
    let mut q0_moments = [ctx.q0_cell[idx], q12[0], q12[1]];

    let (mut l0_moments, mut l2_moments) = match ctx.tl_order {
        TransverseLeakageOrder::Flat => {
            let (l0, l2) =
                cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
            ([l0, 0.0, 0.0], [l2, 0.0, 0.0])
        }
        TransverseLeakageOrder::Quadratic => {
            if side.is_axial {
                let m0 =
                    reconstruct_tl_moments(ctx, cell, group, side, &ctx.xs.d0, &|c| {
                        ctx.cell_fields[c * ng + group].lat0
                    });
                let m2 = if ctx.mode == TransportMode::TransportSp3 {
                    reconstruct_tl_moments(ctx, cell, group, side, &ctx.xs.d2, &|c| {
                        ctx.cell_fields[c * ng + group].lat2
                    })
                } else {
                    [0.0; 3]
                };
                (m0, m2)
            } else {
                let (l0, l2) =
                    cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
                ([l0, 0.0, 0.0], [l2, 0.0, 0.0])
            }
        }
    };
    if is_neighbor {
        q0_moments[1] = -q0_moments[1];
        l0_moments[1] = -l0_moments[1];
        l2_moments[1] = -l2_moments[1];
    }

    NemNode1d {
        d_cm: side.d_self,
        d0: ctx.xs.d0[idx],
        d2: ctx.xs.d2[idx],
        sig_r,
        sig_t2: ctx.xs.sig_t2[idx],
        phi0_hat: cf.p0h,
        phi2: cf.p2,
        q0_moments,
        l0_moments,
        l2_moments,
    }
}

/// Computes the M-matrix-safe pCMFD/C31 interior face targets `(dt0, dh0, dh2, dh20)`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "computes M-matrix-safe interior face coupling targets with conditioning cap"
)]
fn interior_dhat_targets(
    area: f64,
    t0: f64,
    t2: f64,
    phi_ij: (f64, f64, f64, f64),
    j0: f64,
    j2: f64,
    r_max: f64,
    t0_cap: f64,
) -> (f64, f64, f64, f64) {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let s0 = p0_i + p0_j;
    let d0 = p0_i - p0_j;
    let aj0 = area * j0;

    let inv_s0 = if s0.abs() > 1.0e-30 { 1.0 / s0 } else { 0.0 };

    // Pole-free C31 / pCMFD coupling: always preserves M-matrix signs (tau_eff +- dh0 >= 0) with
    // C^0 continuity across |raw| = t0 and bounded conditioning (tau_eff <= t0_cap).
    let (dt0_tgt, dh0_tgt) = if p0_i > 1.0e-30 && p0_j > 1.0e-30 {
        let raw = (t0 * d0 - aj0) * inv_s0;
        let (t_c, dh_c) = consistent_face_coupling_f64(t0, raw, aj0, p0_i, p0_j);
        if t_c <= t0_cap {
            (t_c - t0, dh_c)
        } else {
            let scale = t0_cap / t_c;
            (t0_cap - t0, dh_c * scale)
        }
    } else if p0_i > 1.0e-30 && aj0 >= 0.0 {
        let t_c = (0.5 * (aj0 / p0_i)).clamp(0.0, t0_cap);
        (t_c - t0, -t_c)
    } else if p0_j > 1.0e-30 && aj0 <= 0.0 {
        let t_c = (0.5 * (-aj0 / p0_j)).clamp(0.0, t0_cap);
        (t_c - t0, t_c)
    } else {
        // Unrepresentable uphill current from a non-positive SP3 nodal moment: stay M-matrix FVM.
        (0.0, 0.0)
    };

    let s2 = p2_i + p2_j;
    let d2 = p2_i - p2_j;
    let diff2 = t2 * d2 - area * j2;
    let lim2 = r_max * t2;
    let reg2 = (0.05 * s0) * (0.05 * s0) + 1.0e-60;
    let dh2_tgt = ((s2 * diff2) / (s2 * s2 + reg2)).clamp(-lim2, lim2);
    let dh20_cap = (4.0 * t0).max(2.0 * (t0 + dt0_tgt));
    let dh20_tgt = if inv_s0 == 0.0 {
        0.0
    } else {
        ((diff2 - dh2_tgt * s2) * inv_s0).clamp(-dh20_cap, dh20_cap)
    };
    (dt0_tgt, dh0_tgt, dh2_tgt, dh20_tgt)
}

/// Applies an adaptive damped, M-matrix-guarded `D_hat` update in place on one interior
/// face-group, returning `(err0, err2, |area * j0|)` measured against realizable target currents.
#[allow(
    clippy::too_many_arguments,
    reason = "computes and applies M-matrix-safe pCMFD/C31 damped D_hat update in place for one interior face group"
)]
fn update_interior_face_dhat_inplace(
    area: f64,
    tau: [f64; 2],
    phi_ij: (f64, f64, f64, f64),
    j_nem: TwoNodeSp3Current,
    val: &mut [f64; 4],
    meta: &mut FaceDampMeta,
    omega: f64,
    r_max: f64,
) -> (f64, f64, f64) {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let [t0, t2] = tau;
    let [dt0_old, dh0_old, dh2_old, dh20_old] = *val;
    let t0_cur = t0 + dt0_old;

    let j0_nli = (t0_cur - dh0_old) * p0_i - (t0_cur + dh0_old) * p0_j;
    let j2_nli = (t2 - dh2_old) * p2_i - (t2 + dh2_old) * p2_j - dh20_old * (p0_i + p0_j);
    // Keep early unconverged sweeps tightly conditioned (11 * t0), then relax to 25 * t0 once
    // global damping has settled so optically thick downhill thermal absorber interfaces (e.g.
    // real JEFF-3.3 B4C groups 24..32) reproduce exact two-node currents without degrading IC(0)
    // / BiCGSTAB conditioning on spurious uphill zero-flux 1D TL overshoots.
    let t0_cap = if omega >= 0.99 { 25.0 * t0 } else { 11.0 * t0 };
    let (dt0_tgt, dh0_tgt, dh2_tgt, dh20_tgt) =
        interior_dhat_targets(area, t0, t2, phi_ij, j_nem.j0, j_nem.j2, r_max, t0_cap);

    // Measure the NLI fixed-point residual against the M-matrix-realizable target currents.
    // On every unclamped face (>99.95% of faces, including all active core faces) j0_tgt == aj0
    // and j2_tgt == aj2 to machine precision; on faces capped by M-matrix conditioning (e.g.
    // uphill 1D TL overshoot out of a ~1e-13 black-absorber thermal cell) this prevents an
    // unachievable residual floor from deadlocking an already converged fixed point.
    let t0_tgt = t0 + dt0_tgt;
    let j0_tgt = (t0_tgt - dh0_tgt) * p0_i - (t0_tgt + dh0_tgt) * p0_j;
    let j2_tgt = (t2 - dh2_tgt) * p2_i - (t2 + dh2_tgt) * p2_j - dh20_tgt * (p0_i + p0_j);
    let err0 = (j0_tgt - j0_nli).abs();
    let err2 = (j2_tgt - j2_nli).abs();

    let delta0 = (dh0_tgt - dh0_old) + (dt0_tgt - dt0_old);
    let mut eff_w = adaptive_face_omega(meta, omega, delta0);
    let mut dt0_new = (1.0 - eff_w) * dt0_old + eff_w * dt0_tgt;
    let mut dh0_new = (1.0 - eff_w) * dh0_old + eff_w * dh0_tgt;
    if eff_w > 1.0 {
        let t_eff = t0 + dt0_new;
        if !(t_eff >= dh0_new.abs() && t_eff <= t0_cap) {
            eff_w = 1.0;
            meta.omega_f = 1.0;
            dt0_new = dt0_tgt;
            dh0_new = dh0_tgt;
        }
    }
    let eff_w2 = eff_w.min(1.35);
    let dh20_cap = (4.0 * t0).max(2.0 * (t0 + dt0_new));
    *val = [
        dt0_new,
        dh0_new,
        ((1.0 - eff_w2) * dh2_old + eff_w2 * dh2_tgt).clamp(-r_max * t2, r_max * t2),
        ((1.0 - eff_w2) * dh20_old + eff_w2 * dh20_tgt).clamp(-dh20_cap, dh20_cap),
    ];
    (err0, err2, (area * j_nem.j0).abs())
}

/// Computes M-matrix-safe boundary targets `(tgt0, tgt2, tgt20, j0_phys)`.
#[allow(
    clippy::too_many_arguments,
    reason = "computes M-matrix-safe boundary nodal targets shared by Pass 4 and inner TL refinement"
)]
fn boundary_dhat_targets(
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
    j0: f64,
    j2: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), NeutronicsError> {
    let (jfvm0, jfvm2, h00, h22) =
        fvm_boundary_current_and_diag(mode, bc, xs, cell_grp, d_own, p0_i, p2_i)?;
    // Physical non-reentrant boundary condition: a vacuum/albedo boundary (`h00 > 0`) cannot
    // inject neutrons into a positive-flux cell (`j0 >= 0`), filtering spurious negative currents
    // from 1D transverse-leakage mismatches in outer reflector corners.
    let j0_phys = if h00 > 1.0e-30 && p0_i > 0.0 && j0 < 0.0 {
        0.0
    } else {
        j0
    };
    let (group, cell) = cell_grp;
    let idx = cell * xs.n_groups + group;
    let scale0 = (xs.d0[idx] / d_own).max(h00).max(1.0e-6);
    let scale2 = (xs.d2[idx] / d_own).max(h22).max(1.0e-6);
    let upper0 = 200.0 * scale0;
    let upper2 = 200.0 * scale2;
    let lower0 = if h00 <= 1.0e-30 { 0.0 } else { -h00 };
    let lower2 = if h22 <= 1.0e-30 { 0.0 } else { -h22 };

    let dj0 = j0_phys - jfvm0;
    let dj2 = j2 - jfvm2;
    let tgt0 = if p0_i > 1.0e-30 {
        (dj0 / p0_i).clamp(lower0, upper0)
    } else {
        0.0
    };
    let reg2 = (0.05 * p0_i) * (0.05 * p0_i) + 1.0e-60;
    let w2 = (p2_i * p2_i) / (p2_i * p2_i + reg2);
    let tgt2 = if p2_i.abs() > 1.0e-30 {
        (w2 * dj2 / p2_i).clamp(lower2, upper2)
    } else {
        0.0
    };
    let tgt20 = if p0_i > 1.0e-30 {
        ((dj2 - tgt2 * p2_i) / p0_i).clamp(-upper0, upper0)
    } else {
        0.0
    };
    Ok((tgt0, tgt2, tgt20, j0_phys, jfvm0, jfvm2))
}

/// Applies an adaptive damped, non-reentrant boundary `D_hat` update in place on one boundary
/// face-group, returning `(err0, err2, |area * j0_phys|)`.
#[allow(
    clippy::too_many_arguments,
    reason = "computes and applies M-matrix-safe damped boundary nodal correction in place"
)]
fn update_boundary_face_dhat_inplace(
    area: f64,
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
    j_nem: TwoNodeSp3Current,
    val: &mut [f64; 4],
    meta: &mut FaceDampMeta,
    omega: f64,
) -> Result<(f64, f64, f64), NeutronicsError> {
    let (tgt0, tgt2, tgt20, j0_phys, jfvm0, jfvm2) = boundary_dhat_targets(
        mode, bc, xs, cell_grp, d_own, p0_i, p2_i, j_nem.j0, j_nem.j2,
    )?;
    let [_, bnd0_old, bnd2_old, bnd20_old] = *val;
    let j0_nli = area * (jfvm0 + bnd0_old * p0_i);
    let j2_nli = area * (jfvm2 + bnd2_old * p2_i + bnd20_old * p0_i);
    let j0_tgt = area * (jfvm0 + tgt0 * p0_i);
    let j2_tgt = area * (jfvm2 + tgt2 * p2_i + tgt20 * p0_i);
    let err0 = (j0_tgt - j0_nli).abs();
    let err2 = (j2_tgt - j2_nli).abs();

    let eff_w = adaptive_face_omega(meta, omega, tgt0 - bnd0_old).min(1.0);
    *val = [
        0.0,
        (1.0 - eff_w) * bnd0_old + eff_w * tgt0,
        (1.0 - eff_w) * bnd2_old + eff_w * tgt2,
        (1.0 - eff_w) * bnd20_old + eff_w * tgt20,
    ];
    Ok((err0, err2, (area * j0_phys).abs()))
}

// - structures section                                                               - //

/// Per-thread scratch buffers reused across all faces in a parallel `D_hat` fold tile.
struct DhatThreadScratch {
    m_own: Vec<[f64; 2]>,
    m_nei: Vec<[f64; 2]>,
    q12_own: Vec<[f64; 2]>,
    q12_nei: Vec<[f64; 2]>,
    l0_own: Vec<[f64; 3]>,
    l2_own: Vec<[f64; 3]>,
    l0_nei: Vec<[f64; 3]>,
    l2_nei: Vec<[f64; 3]>,
    group_err: Vec<f64>,
}

impl DhatThreadScratch {
    // constructors
    /// Allocates thread-local moment, source, TL, and per-group error arrays sized to `ng`.
    fn new(ng: usize) -> Self {
        Self {
            m_own: vec![[0.0_f64; 2]; ng],
            m_nei: vec![[0.0_f64; 2]; ng],
            q12_own: vec![[0.0_f64; 2]; ng],
            q12_nei: vec![[0.0_f64; 2]; ng],
            l0_own: vec![[0.0_f64; 3]; ng],
            l2_own: vec![[0.0_f64; 3]; ng],
            l0_nei: vec![[0.0_f64; 3]; ng],
            l2_nei: vec![[0.0_f64; 3]; ng],
            group_err: vec![0.0_f64; ng],
        }
    }
}

// - functions section                                                                - //

/// Pass 4 per-face kernel: reconstructs owner/neighbor Legendre & TL moments, solves all
/// requested `groups` of face `f_idx`, updates `val_slice`/`meta_slice`, and writes packed
/// `[tile][group][local_f]` terms into `asm_tile`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "loop-interchanged per-face all-groups or selective-groups D_hat update writing cache-tiled packed assembly entries"
)]
fn update_one_face_all_groups(
    cfg: &TrigonalNemConfig,
    ctx: &CellNodalContext<'_>,
    f_idx: usize,
    local_f: usize,
    f: &FaceDescriptor,
    groups: &[usize],
    is_selective: bool,
    val_slice: &mut [[f64; 4]],
    meta_slice: &mut [FaceDampMeta],
    asm_tile: &mut [[f64; 4]],
    ts: &mut DhatThreadScratch,
) -> Result<(f64, f64, WorstFaceDiag), NeutronicsError> {
    let mut worst = WorstFaceDiag::default();
    if f.area_cm2 == 0.0 || groups.is_empty() {
        return Ok((0.0, 0.0, worst));
    }
    let side_o = &ctx.topo.owner_side[f_idx];
    let active = match cfg.axis_mode {
        NodalAxisMode::Full3d => true,
        NodalAxisMode::AxialOnly => side_o.is_axial,
        NodalAxisMode::RadialOnly => !side_o.is_axial,
    };
    if !active {
        return Ok((0.0, 0.0, worst));
    }
    let ng = ctx.xs.n_groups;
    let max_ag = groups.last().copied().unwrap_or(0);
    let need_fiss_own = if !is_selective {
        ctx.statics
            .map_or(ctx.cell_has_fission[f.owner], |sc| sc.has_fission(f.owner))
    } else if let Some(sc) = ctx.statics {
        sc.has_fission(f.owner) && groups.iter().any(|&g| sc.chi_row(f.owner)[g] != 0.0)
    } else {
        ctx.cell_has_fission[f.owner]
    };
    let n_m12_own = if !is_selective || need_fiss_own {
        ng
    } else {
        max_ag + 1
    };
    reconstruct_legendre_moments_m12_all_groups(
        f.owner,
        side_o,
        ctx.phi0_cell,
        &ctx.xs.d0,
        ctx.statics,
        ng,
        n_m12_own,
        &mut ts.m_own,
    );
    let fiss_own = if need_fiss_own {
        compute_side_fission_m12(ctx, f.owner, &ts.m_own)
    } else {
        [0.0, 0.0]
    };
    let mut local_err = 0.0_f64;
    let mut local_ref = 0.0_f64;
    let use_quad_tl =
        ctx.tl_order == TransverseLeakageOrder::Quadratic && side_o.is_axial;
    let opt_groups = is_selective.then_some(groups);
    if use_quad_tl {
        reconstruct_tl_l0_l2_all_groups(
            ctx,
            f.owner,
            side_o,
            opt_groups,
            &mut ts.l0_own,
            &mut ts.l2_own,
        );
    }

    match &f.kind {
        FaceKind::Interior { neighbor, .. } => {
            let n_side = ctx.topo.neighbor_side[f_idx].as_ref().ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "missing neighbor side topology".to_string(),
                )
            })?;
            let need_fiss_nei = if !is_selective {
                ctx.statics.map_or(ctx.cell_has_fission[*neighbor], |sc| {
                    sc.has_fission(*neighbor)
                })
            } else if let Some(sc) = ctx.statics {
                sc.has_fission(*neighbor)
                    && groups.iter().any(|&g| sc.chi_row(*neighbor)[g] != 0.0)
            } else {
                ctx.cell_has_fission[*neighbor]
            };
            let n_m12_nei = if !is_selective || need_fiss_nei {
                ng
            } else {
                max_ag + 1
            };
            reconstruct_legendre_moments_m12_all_groups(
                *neighbor,
                n_side,
                ctx.phi0_cell,
                &ctx.xs.d0,
                ctx.statics,
                ng,
                n_m12_nei,
                &mut ts.m_nei,
            );
            let fiss_nei = if need_fiss_nei {
                compute_side_fission_m12(ctx, *neighbor, &ts.m_nei)
            } else {
                [0.0, 0.0]
            };
            let n_quad_tl =
                ctx.tl_order == TransverseLeakageOrder::Quadratic && n_side.is_axial;
            if n_quad_tl {
                reconstruct_tl_l0_l2_all_groups(
                    ctx,
                    *neighbor,
                    n_side,
                    opt_groups,
                    &mut ts.l0_nei,
                    &mut ts.l2_nei,
                );
            }
            let tau_base = u32_to_usize(ctx.tau_slot[f_idx]) * ng;
            let taus = &ctx.tau_table[tau_base..tau_base + ng];
            let fast_sp3 = if cfg.mode == TransportMode::TransportSp3 {
                ctx.statics.and_then(|sc| {
                    Some((
                        sc,
                        sc.side_slice(f_idx, false)?,
                        sc.side_slice(f_idx, true)?,
                        sc.pair_inv_slice(f_idx)?,
                    ))
                })
            } else {
                None
            };
            if let Some((sc, own_st, nei_st, pair_inv)) = fast_sp3 {
                if is_selective {
                    ctx.scat_flat.compute_source_m12_for_groups(
                        f.owner,
                        sc.chi_row(f.owner),
                        fiss_own,
                        &ts.m_own,
                        ng,
                        groups,
                        &mut ts.q12_own,
                    );
                    ctx.scat_flat.compute_source_m12_for_groups(
                        *neighbor,
                        sc.chi_row(*neighbor),
                        fiss_nei,
                        &ts.m_nei,
                        ng,
                        groups,
                        &mut ts.q12_nei,
                    );
                } else {
                    ctx.scat_flat.compute_source_m12_all_groups(
                        f.owner,
                        sc.chi_row(f.owner),
                        fiss_own,
                        &ts.m_own,
                        ng,
                        &mut ts.q12_own,
                    );
                    ctx.scat_flat.compute_source_m12_all_groups(
                        *neighbor,
                        sc.chi_row(*neighbor),
                        fiss_nei,
                        &ts.m_nei,
                        ng,
                        &mut ts.q12_nei,
                    );
                }
                let cf_o = &ctx.cell_fields[f.owner * ng..(f.owner + 1) * ng];
                let cf_n = &ctx.cell_fields[*neighbor * ng..(*neighbor + 1) * ng];
                let q0_o = &ctx.q0_cell[f.owner * ng..(f.owner + 1) * ng];
                let q0_n = &ctx.q0_cell[*neighbor * ng..(*neighbor + 1) * ng];
                let own_lat3d_flat = !use_quad_tl
                    && side_o.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                let nei_lat3d_flat = !n_quad_tl
                    && n_side.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                let area = f.area_cm2;
                let omega = cfg.d_hat_damping;
                let r_max = cfg.d_hat_max_ratio;
                let q12_o = &ts.q12_own[..ng];
                let q12_n = &ts.q12_nei[..ng];
                let l0_o = &ts.l0_own[..ng];
                let l2_o = &ts.l2_own[..ng];
                let l0_n = &ts.l0_nei[..ng];
                let l2_n = &ts.l2_nei[..ng];
                let g_err = &mut ts.group_err[..ng];
                if !is_selective && own_lat3d_flat && nei_lat3d_flat {
                    for g in 0..ng {
                        let [q1_o, q2_o] = q12_o[g];
                        let [q1_n, q2_n] = q12_n[g];
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let v_own = node_v_flat_from_statics(
                            &own_st[g],
                            cfo.p0h,
                            cfo.p2,
                            q0_o[g],
                            q1_o,
                            q2_o,
                            cfo.tot0 - 0.5 * cfo.lat0,
                            cfo.tot2 - 0.5 * cfo.lat2,
                        );
                        let v_nei = node_v_flat_from_statics(
                            &nei_st[g],
                            cfn.p0h,
                            cfn.p2,
                            q0_n[g],
                            q1_n,
                            q2_n,
                            cfn.tot0 - 0.5 * cfn.lat0,
                            cfn.tot2 - 0.5 * cfn.lat2,
                        );
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                } else if !is_selective && use_quad_tl && n_quad_tl {
                    for g in 0..ng {
                        let [q1_o, q2_o] = q12_o[g];
                        let [q1_n, q2_n] = q12_n[g];
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let v_own = node_v_quad_from_statics(
                            &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o, l0_o[g],
                            l2_o[g],
                        );
                        let v_nei = node_v_quad_from_statics(
                            &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n, l0_n[g],
                            l2_n[g],
                        );
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                } else {
                    for &g in groups {
                        let [q1_o, q2_o] = q12_o[g];
                        let [q1_n, q2_n] = q12_n[g];
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let v_own = if use_quad_tl {
                            node_v_quad_from_statics(
                                &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o,
                                l0_o[g], l2_o[g],
                            )
                        } else if own_lat3d_flat {
                            node_v_flat_from_statics(
                                &own_st[g],
                                cfo.p0h,
                                cfo.p2,
                                q0_o[g],
                                q1_o,
                                q2_o,
                                cfo.tot0 - 0.5 * cfo.lat0,
                                cfo.tot2 - 0.5 * cfo.lat2,
                            )
                        } else {
                            let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                                ctx, f.owner, g, f_idx, side_o,
                            );
                            node_v_flat_from_statics(
                                &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o, l0_0,
                                l2_0,
                            )
                        };
                        let v_nei = if n_quad_tl {
                            node_v_quad_from_statics(
                                &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n,
                                l0_n[g], l2_n[g],
                            )
                        } else if nei_lat3d_flat {
                            node_v_flat_from_statics(
                                &nei_st[g],
                                cfn.p0h,
                                cfn.p2,
                                q0_n[g],
                                q1_n,
                                q2_n,
                                cfn.tot0 - 0.5 * cfn.lat0,
                                cfn.tot2 - 0.5 * cfn.lat2,
                            )
                        } else {
                            let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                                ctx, *neighbor, g, f_idx, n_side,
                            );
                            node_v_flat_from_statics(
                                &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n, l0_0,
                                l2_0,
                            )
                        };
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                }
            } else {
                for &g in groups {
                    let o_node = build_node_1d(
                        ctx, f.owner, g, f_idx, side_o, &ts.m_own, fiss_own, false,
                    );
                    let n_node = build_node_1d(
                        ctx, *neighbor, g, f_idx, n_side, &ts.m_nei, fiss_nei, true,
                    );
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_two_node_sp3_current(&o_node, &n_node)?
                        }
                        TransportMode::DiffusionP1 => {
                            solve_two_node_p1_current(&o_node, &n_node)
                        }
                    };
                    let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                        f.area_cm2,
                        taus[g],
                        (o_node.phi0_hat, n_node.phi0_hat, o_node.phi2, n_node.phi2),
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                        cfg.d_hat_max_ratio,
                    );
                    let v = val_slice[g];
                    asm_tile[g * DHAT_TILE + local_f] =
                        [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: false,
                            p0_i: o_node.phi0_hat,
                            p0_j: n_node.phi0_hat,
                            aj0: f.area_cm2 * j_nem.j0,
                            aj2: f.area_cm2 * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            }
        }
        FaceKind::Boundary(bc) => {
            let own_st_opt = if cfg.mode == TransportMode::TransportSp3 {
                ctx.statics
                    .and_then(|sc| Some((sc, sc.side_slice(f_idx, false)?)))
            } else {
                None
            };
            if let Some((sc, own_st)) = own_st_opt {
                if is_selective {
                    ctx.scat_flat.compute_source_m12_for_groups(
                        f.owner,
                        sc.chi_row(f.owner),
                        fiss_own,
                        &ts.m_own,
                        ng,
                        groups,
                        &mut ts.q12_own,
                    );
                } else {
                    ctx.scat_flat.compute_source_m12_all_groups(
                        f.owner,
                        sc.chi_row(f.owner),
                        fiss_own,
                        &ts.m_own,
                        ng,
                        &mut ts.q12_own,
                    );
                }
                let cf_o = &ctx.cell_fields[f.owner * ng..(f.owner + 1) * ng];
                let q0_o = &ctx.q0_cell[f.owner * ng..(f.owner + 1) * ng];
                let own_lat3d_flat = !use_quad_tl
                    && side_o.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                for &g in groups {
                    let [q1_o, q2_o] = ts.q12_own[g];
                    let cfo = cf_o[g];
                    let p0_o = cfo.p0h;
                    let p2_o = cfo.p2;
                    let vb_own = node_v_base_from_statics(
                        &own_st[g], p0_o, p2_o, q0_o[g], q1_o, q2_o,
                    );
                    let v_own = if use_quad_tl {
                        node_v_add_tl_quad(&own_st[g], vb_own, ts.l0_own[g], ts.l2_own[g])
                    } else if own_lat3d_flat {
                        node_v_add_tl_flat(
                            &own_st[g],
                            vb_own,
                            cfo.tot0 - 0.5 * cfo.lat0,
                            cfo.tot2 - 0.5 * cfo.lat2,
                        )
                    } else {
                        let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                            ctx, f.owner, g, f_idx, side_o,
                        );
                        node_v_add_tl_flat(&own_st[g], vb_own, l0_0, l2_0)
                    };
                    let j_nem = boundary_from_v(own_st[g].k_mat, v_own, bc, g, ng)?;
                    let (e0_g, e2_g, r_g) = update_boundary_face_dhat_inplace(
                        f.area_cm2,
                        cfg.mode,
                        bc,
                        ctx.xs,
                        (g, f.owner),
                        f.d_owner_cm,
                        p0_o,
                        p2_o,
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                    )?;
                    let v = val_slice[g];
                    let area = f.area_cm2;
                    asm_tile[g * DHAT_TILE + local_f] =
                        [area * v[1], 5.0 * area * v[3], 5.0 * area * v[2], 0.0];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: true,
                            p0_i: p0_o,
                            p0_j: 0.0,
                            aj0: area * j_nem.j0,
                            aj2: area * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            } else {
                for &g in groups {
                    let o_node = build_node_1d(
                        ctx, f.owner, g, f_idx, side_o, &ts.m_own, fiss_own, false,
                    );
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_boundary_sp3_current(&o_node, bc, g, ng)?
                        }
                        TransportMode::DiffusionP1 => {
                            solve_boundary_p1_current(&o_node, bc, g)?
                        }
                    };
                    let (e0_g, e2_g, r_g) = update_boundary_face_dhat_inplace(
                        f.area_cm2,
                        cfg.mode,
                        bc,
                        ctx.xs,
                        (g, f.owner),
                        f.d_owner_cm,
                        o_node.phi0_hat,
                        o_node.phi2,
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                    )?;
                    let v = val_slice[g];
                    let area = f.area_cm2;
                    asm_tile[g * DHAT_TILE + local_f] =
                        [area * v[1], 5.0 * area * v[3], 5.0 * area * v[2], 0.0];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: true,
                            p0_i: o_node.phi0_hat,
                            p0_j: 0.0,
                            aj0: area * j_nem.j0,
                            aj2: area * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            }
        }
    }
    Ok((local_err, local_ref, worst))
}

/// Pass 1 of `perform_dhat_update`: extracts cell-major `phi0_cell`, `(p0h, p2)` into `cell_fields`,
/// and precomputes the cell-average total source `q0_cell[cell * ng + g]` ONCE per cell (eliminating
/// ~5x redundant `m0` fission + scattering accumulations across the 5 faces of every cell).
/// Pass 1 of `perform_dhat_update`: extracts cell-major flux moments `(phi0_cell, cell_fields)`
/// and precomputes cell-average sources `q0_cell` in `256`-cell parallel tiles.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single parallel pass extracting cell-major flux moments and cell-average sources for full or selective groups"
)]
fn extract_cell_flux_and_q0_into(
    mode: TransportMode,
    nc: usize,
    xs: &MacroXsField,
    scat_flat: &FlatScatter,
    cell_has_fission: &[bool],
    statics: Option<&NemStaticsCache>,
    phi: &[f64],
    keff: f64,
    active_groups: Option<&[usize]>,
    phi_dirty_groups: Option<&[usize]>,
    phi0_cell: &mut [f64],
    q0_cell: &mut [f64],
    cell_fields: &mut [CellNodalField],
) {
    let ng = xs.n_groups;
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    let tile = 256_usize;
    let is_sp3 = mode == TransportMode::TransportSp3;
    let inv_k = 1.0 / keff;

    phi0_cell
        .par_chunks_mut(tile * ng)
        .zip(q0_cell.par_chunks_mut(tile * ng))
        .zip(cell_fields.par_chunks_mut(tile * ng))
        .enumerate()
        .for_each(|(t_idx, ((p0_tile, q0_tile), cf_tile))| {
            let c_base = t_idx * tile;
            let n_local = p0_tile.len() / ng;
            for local_c in 0..n_local {
                let cell = c_base + local_c;
                let s = local_c * ng;
                let p0_row = &mut p0_tile[s..s + ng];
                let q0_row = &mut q0_tile[s..s + ng];
                let cf_row = &mut cf_tile[s..s + ng];
                if let Some(ag) = active_groups {
                    let dirty = phi_dirty_groups.unwrap_or(ag);
                    if is_sp3 {
                        for &g in dirty {
                            let off = g * dof_g + 2 * cell;
                            let h = phi[off];
                            let q2 = phi[off + 1];
                            p0_row[g] = h - 2.0 * q2;
                            cf_row[g].p0h = h;
                            cf_row[g].p2 = q2;
                        }
                    } else {
                        for &g in dirty {
                            let h = phi[g * dof_g + cell];
                            p0_row[g] = h;
                            cf_row[g].p0h = h;
                            cf_row[g].p2 = 0.0;
                        }
                    }
                    for &g in ag {
                        cf_row[g].tot0 = 0.0;
                        cf_row[g].tot2 = 0.0;
                        cf_row[g].lat0 = 0.0;
                        cf_row[g].lat2 = 0.0;
                    }
                    let (has_fiss, nsf_s, chi_s) = if let Some(sc) = statics {
                        (sc.has_fission(cell), sc.nsf_row(cell), sc.chi_row(cell))
                    } else {
                        let xs_base = cell * ng;
                        (
                            cell_has_fission[cell],
                            &xs.nu_sig_f[xs_base..xs_base + ng],
                            &xs.chi[xs_base..xs_base + ng],
                        )
                    };
                    let fiss0 = if has_fiss && ag.iter().any(|&g| chi_s[g] != 0.0) {
                        let mut sum = 0.0_f64;
                        for (&nsf, &p0) in nsf_s.iter().zip(p0_row.iter()) {
                            sum += (nsf * inv_k) * p0;
                        }
                        sum
                    } else {
                        0.0
                    };
                    scat_flat.compute_source_m0_for_groups(
                        cell, chi_s, fiss0, p0_row, ng, ag, q0_row,
                    );
                } else {
                    if is_sp3 {
                        for g in 0..ng {
                            let off = g * dof_g + 2 * cell;
                            let h = phi[off];
                            let q2 = phi[off + 1];
                            p0_row[g] = h - 2.0 * q2;
                            cf_row[g] = CellNodalField {
                                p0h: h,
                                p2: q2,
                                tot0: 0.0,
                                tot2: 0.0,
                                lat0: 0.0,
                                lat2: 0.0,
                            };
                        }
                    } else {
                        for g in 0..ng {
                            let h = phi[g * dof_g + cell];
                            p0_row[g] = h;
                            cf_row[g] = CellNodalField {
                                p0h: h,
                                p2: 0.0,
                                tot0: 0.0,
                                tot2: 0.0,
                                lat0: 0.0,
                                lat2: 0.0,
                            };
                        }
                    }
                    let (has_fiss, nsf_s, chi_s) = if let Some(sc) = statics {
                        (sc.has_fission(cell), sc.nsf_row(cell), sc.chi_row(cell))
                    } else {
                        let xs_base = cell * ng;
                        (
                            cell_has_fission[cell],
                            &xs.nu_sig_f[xs_base..xs_base + ng],
                            &xs.chi[xs_base..xs_base + ng],
                        )
                    };
                    let fiss0 = if has_fiss {
                        let mut sum = 0.0_f64;
                        for (&nsf, &p0) in nsf_s.iter().zip(p0_row.iter()) {
                            sum += (nsf * inv_k) * p0;
                        }
                        sum
                    } else {
                        0.0
                    };
                    scat_flat.compute_source_m0_all_groups(
                        cell, chi_s, fiss0, p0_row, ng, q0_row,
                    );
                }
            }
        });
}

/// Pass 3 of `perform_dhat_update`: accumulates total and planar leakages into `cell_fields`
/// from the contiguous face-major `face_j0/j2` current snapshot (for all groups or `active_groups`).
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "parallel cell-tile leakage accumulation into contiguous CellNodalField"
)]
fn accumulate_cell_leakages_into(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    face_j0: &[f64],
    face_j2: &[f64],
    active_groups: Option<&[usize]>,
    cell_fields: &mut [CellNodalField],
) {
    let ng = xs.n_groups;
    let faces = mesh.faces();
    let vols = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);
    let tile = 256_usize;
    let is_sp3 = mode == TransportMode::TransportSp3;

    cell_fields
        .par_chunks_mut(tile * ng)
        .enumerate()
        .for_each(|(t_idx, cf_tile)| {
            let c_base = t_idx * tile;
            let n_local = cf_tile.len() / ng;
            for local_c in 0..n_local {
                let cell = c_base + local_c;
                let inv_vol = 1.0 / vols[cell];
                let s = local_c * ng;
                let cf_row = &mut cf_tile[s..s + ng];
                if let Some(ag) = active_groups {
                    for cf in &topo.cell_faces[cell] {
                        let area_sgn = faces[cf.face_idx].area_cm2
                            * if cf.is_owner { 1.0 } else { -1.0 };
                        let f_off = cf.face_idx * ng;
                        let fj0 = &face_j0[f_off..f_off + ng];
                        let fj2 = &face_j2[f_off..f_off + ng];
                        if cf.is_axial {
                            for &g in ag {
                                cf_row[g].tot0 += area_sgn * fj0[g];
                                cf_row[g].tot2 += area_sgn * fj2[g];
                            }
                        } else {
                            for &g in ag {
                                let a0 = area_sgn * fj0[g];
                                let a2 = area_sgn * fj2[g];
                                cf_row[g].tot0 += a0;
                                cf_row[g].tot2 += a2;
                                cf_row[g].lat0 += a0;
                                cf_row[g].lat2 += a2;
                            }
                        }
                    }
                    let xs_base = cell * ng;
                    if bz2 == 0.0 {
                        for &g in ag {
                            let c = &mut cf_row[g];
                            c.tot0 *= inv_vol;
                            c.lat0 *= inv_vol;
                            if is_sp3 {
                                c.tot2 *= inv_vol;
                                c.lat2 *= inv_vol;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    } else {
                        for &g in ag {
                            let c = &mut cf_row[g];
                            let idx = xs_base + g;
                            let bz0 = xs.d0[idx] * bz2 * c.p0h;
                            let bz2_v = xs.d2[idx] * bz2 * c.p2;
                            c.tot0 = c.tot0 * inv_vol + bz0;
                            c.lat0 = c.lat0 * inv_vol + bz0;
                            if is_sp3 {
                                c.tot2 = c.tot2 * inv_vol + bz2_v;
                                c.lat2 = c.lat2 * inv_vol + bz2_v;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    }
                } else {
                    for cf in &topo.cell_faces[cell] {
                        let area_sgn = faces[cf.face_idx].area_cm2
                            * if cf.is_owner { 1.0 } else { -1.0 };
                        let f_off = cf.face_idx * ng;
                        let fj0 = &face_j0[f_off..f_off + ng];
                        let fj2 = &face_j2[f_off..f_off + ng];
                        if cf.is_axial {
                            for g in 0..ng {
                                cf_row[g].tot0 += area_sgn * fj0[g];
                                cf_row[g].tot2 += area_sgn * fj2[g];
                            }
                        } else {
                            for g in 0..ng {
                                let a0 = area_sgn * fj0[g];
                                let a2 = area_sgn * fj2[g];
                                cf_row[g].tot0 += a0;
                                cf_row[g].tot2 += a2;
                                cf_row[g].lat0 += a0;
                                cf_row[g].lat2 += a2;
                            }
                        }
                    }
                    let xs_base = cell * ng;
                    if bz2 == 0.0 {
                        for c in cf_row.iter_mut().take(ng) {
                            c.tot0 *= inv_vol;
                            c.lat0 *= inv_vol;
                            if is_sp3 {
                                c.tot2 *= inv_vol;
                                c.lat2 *= inv_vol;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    } else {
                        for (g, c) in cf_row.iter_mut().enumerate().take(ng) {
                            let idx = xs_base + g;
                            let bz0 = xs.d0[idx] * bz2 * c.p0h;
                            let bz2_v = xs.d2[idx] * bz2 * c.p2;
                            c.tot0 = c.tot0 * inv_vol + bz0;
                            c.lat0 = c.lat0 * inv_vol + bz0;
                            if is_sp3 {
                                c.tot2 = c.tot2 * inv_vol + bz2_v;
                                c.lat2 = c.lat2 * inv_vol + bz2_v;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    }
                }
            }
        });
}

// - structures section                                                               - //

/// Diagnostic record capturing the single `(face, group)` with the largest current mismatch
/// during a `D_hat` update for `ATOME_NEM_PROFILE` traces.
#[derive(Clone, Copy, Debug, Default)]
struct WorstFaceDiag {
    err: f64,
    f_idx: usize,
    g: usize,
    is_bnd: bool,
    p0_i: f64,
    p0_j: f64,
    aj0: f64,
    aj2: f64,
    omega_f: f32,
}

impl WorstFaceDiag {
    // functions
    fn max_by_err(self, other: Self) -> Self {
        if other.err > self.err { other } else { self }
    }
}

// - types section                                                                    - //

/// Parallel fold accumulator `(max_err, max_ref, worst_diag, thread_scratch)` for Pass 4.
type DhatFoldAcc = (f64, f64, WorstFaceDiag, DhatThreadScratch);
/// Output of [`perform_dhat_update`]: `(rel_dhat_res, eff_ref, worst_diag, per_group_rel_err)`.
type DhatUpdateOut = (f64, f64, WorstFaceDiag, Vec<f64>);

// - functions section                                                                - //

/// Executes one 4-pass nonlinear nodal-equivalence `D_hat` update (Pass 1: cell moments & `q0`,
/// Pass 2: pre-update `NLI` currents, Pass 3: cell leakages, Pass 4: `DHAT_TILE`-tiled two-node
/// solves and packed assembly updates).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "performs one loop-interchanged zero-alloc nonlinear nodal-equivalence D_hat update (full or selective)"
)]
fn perform_dhat_update(
    cfg: &TrigonalNemConfig,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    scat_flat: &FlatScatter,
    phi: &[f64],
    keff: f64,
    active_groups: Option<&[usize]>,
    phi_dirty_groups: Option<&[usize]>,
    ref_floor: f64,
    dhat: &mut DhatState,
    scratch: &mut DhatScratch,
    sub_ns: Option<&mut [u64; 4]>,
) -> Result<DhatUpdateOut, NeutronicsError> {
    let ng = xs.n_groups;
    let nc = mesh.num_cells();
    let mesh_faces = mesh.faces();
    let nf = mesh_faces.len();
    if dhat.statics.is_none() && cfg.mode == TransportMode::TransportSp3 {
        dhat.statics = NemStaticsCache::build(mesh, xs, topo, scat_flat, &dhat.sig_r);
    }
    let statics = dhat.statics.take();
    let all_groups_buf: Vec<usize> = if active_groups.is_none() {
        (0..ng).collect()
    } else {
        Vec::new()
    };
    let groups_slice: &[usize] = active_groups.unwrap_or(&all_groups_buf);
    let is_selective = active_groups.is_some();

    let t1 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 1: extract cell-major flux moments and precompute cell-average total sources q0_cell.
    extract_cell_flux_and_q0_into(
        cfg.mode,
        nc,
        xs,
        scat_flat,
        &dhat.cell_has_fission,
        statics.as_ref(),
        phi,
        keff,
        active_groups,
        phi_dirty_groups,
        &mut scratch.phi0_cell,
        &mut scratch.q0_cell,
        &mut scratch.cell_fields,
    );
    let t2 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 2: refresh pre-update NLI currents directly into `scratch.nli_j0/j2` reading contiguous
    // `cell_fields` (zero cross-group strided reads from `phi`, zero extra swap needed).
    dhat.refresh_nli_currents_from_fields(
        cfg.mode,
        mesh,
        xs,
        &scratch.cell_fields,
        active_groups,
        &mut scratch.nli_j0,
        &mut scratch.nli_j2,
    )?;
    let t3 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 3: accumulate total & planar leakages per cell from `scratch.nli_j0/j2`.
    accumulate_cell_leakages_into(
        cfg.mode,
        mesh,
        xs,
        topo,
        &scratch.nli_j0,
        &scratch.nli_j2,
        active_groups,
        &mut scratch.cell_fields,
    );
    let t4 = sub_ns.is_some().then(std::time::Instant::now);
    let ctx = CellNodalContext {
        mode: cfg.mode,
        mesh,
        xs,
        topo,
        scat_flat,
        tl_order: cfg.tl_order,
        keff,
        sig_r: &dhat.sig_r,
        cell_has_fission: &dhat.cell_has_fission,
        phi0_cell: &scratch.phi0_cell,
        q0_cell: &scratch.q0_cell,
        cell_fields: &scratch.cell_fields,
        face_j0: &scratch.nli_j0,
        face_j2: &scratch.nli_j2,
        tau_slot: &dhat.tau_slot,
        tau_table: &dhat.tau_table,
        statics: statics.as_ref(),
    };
    let (max_err, max_ref, worst, mut group_err) = if nf >= 256 {
        // Reductions are all `f64::max` (commutative and associative), so parallel tile folding
        // yields bit-exact residuals across Rayon worker schedules while reusing `DhatThreadScratch`.
        dhat.vals
            .par_chunks_mut(DHAT_TILE * ng)
            .zip(dhat.meta.par_chunks_mut(DHAT_TILE * ng))
            .zip(dhat.asm_packed.par_chunks_mut(ng * DHAT_TILE))
            .enumerate()
            .try_fold(
                || {
                    (
                        0.0_f64,
                        1.0e-30_f64,
                        WorstFaceDiag::default(),
                        DhatThreadScratch::new(ng),
                    )
                },
                |(mut e_acc, mut r_acc, mut w_acc, mut ts),
                 (t_idx, ((val_tile, meta_tile), asm_tile))|
                 -> Result<DhatFoldAcc, NeutronicsError> {
                    let f_base = t_idx * DHAT_TILE;
                    let n_local = val_tile.len() / ng;
                    for local_f in 0..n_local {
                        let f_idx = f_base + local_f;
                        let s = local_f * ng;
                        let (e_f, r_f, w_f) = update_one_face_all_groups(
                            cfg,
                            &ctx,
                            f_idx,
                            local_f,
                            &mesh_faces[f_idx],
                            groups_slice,
                            is_selective,
                            &mut val_tile[s..s + ng],
                            &mut meta_tile[s..s + ng],
                            asm_tile,
                            &mut ts,
                        )?;
                        e_acc = e_acc.max(e_f);
                        r_acc = r_acc.max(r_f);
                        w_acc = w_acc.max_by_err(w_f);
                    }
                    Ok((e_acc, r_acc, w_acc, ts))
                },
            )
            .map(|r| r.map(|(e, rf, w, ts)| (e, rf, w, ts.group_err)))
            .try_reduce(
                || {
                    (
                        0.0_f64,
                        1.0e-30_f64,
                        WorstFaceDiag::default(),
                        vec![0.0_f64; ng],
                    )
                },
                |(e1, r1, w1, mut g1), (e2, r2, w2, g2)| {
                    for (a, b) in g1.iter_mut().zip(g2) {
                        *a = a.max(b);
                    }
                    Ok((e1.max(e2), r1.max(r2), w1.max_by_err(w2), g1))
                },
            )?
    } else {
        let mut e_acc = 0.0_f64;
        let mut r_acc = 1.0e-30_f64;
        let mut w_acc = WorstFaceDiag::default();
        let mut ts = DhatThreadScratch::new(ng);
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            let s = f_idx * ng;
            let t_idx = f_idx / DHAT_TILE;
            let local_f = f_idx % DHAT_TILE;
            let asm_base = t_idx * ng * DHAT_TILE;
            let (e_f, r_f, w_f) = update_one_face_all_groups(
                cfg,
                &ctx,
                f_idx,
                local_f,
                f,
                groups_slice,
                is_selective,
                &mut dhat.vals[s..s + ng],
                &mut dhat.meta[s..s + ng],
                &mut dhat.asm_packed[asm_base..asm_base + ng * DHAT_TILE],
                &mut ts,
            )?;
            e_acc = e_acc.max(e_f);
            r_acc = r_acc.max(r_f);
            w_acc = w_acc.max_by_err(w_f);
        }
        (e_acc, r_acc, w_acc, ts.group_err)
    };
    if let (Some(out), Some(t1), Some(t2), Some(t3), Some(t4)) = (sub_ns, t1, t2, t3, t4)
    {
        let now = std::time::Instant::now();
        out[0] = out[0]
            .saturating_add(u64::try_from(t2.duration_since(t1).as_nanos()).unwrap_or(0));
        out[1] = out[1]
            .saturating_add(u64::try_from(t3.duration_since(t2).as_nanos()).unwrap_or(0));
        out[2] = out[2]
            .saturating_add(u64::try_from(t4.duration_since(t3).as_nanos()).unwrap_or(0));
        out[3] = out[3].saturating_add(
            u64::try_from(now.duration_since(t4).as_nanos()).unwrap_or(0),
        );
    }
    dhat.statics = statics;
    let eff_ref = max_ref.max(ref_floor).max(1.0e-30);
    for v in &mut group_err {
        *v /= eff_ref;
    }
    Ok((max_err / eff_ref, eff_ref, worst, group_err))
}

// - structures section                                                               - //

/// Interior coarse-graph face entry aggregated across `fine_start..fine_end` fine mesh faces.
struct CoarseIntFace {
    na: usize,
    nb: usize,
    area: f64,
    d_a: f64,
    d_b: f64,
    k_aa: usize,
    k_bb: usize,
    k_ab: usize,
    k_ba: usize,
    /// Range in `coarse_fine_refs`: `(fine_face_idx, sign_f64)`.
    fine_start: usize,
    fine_end: usize,
}

/// Boundary coarse-graph face entry aggregated across `fine_start..fine_end` fine mesh faces.
struct CoarseBndFace {
    node: usize,
    area: f64,
    k_aa: usize,
    fine_start: usize,
    fine_end: usize,
}

/// Zero-allocation 1-group `CMFD` accelerator collapsing the fine multi-group `NLI` state onto
/// unaggregated cells or `C27` spatial blocks, solving the coarse eigenproblem with `ILU(0)` (or
/// optional offload), and prolonging the flux ratio back onto all groups.
struct Nem1gCmfdAccel {
    n_cells: usize,
    n_nodes: usize,
    spatial_block: usize,
    n_groups: usize,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    cell_volumes: Vec<f64>,
    node_volumes: Vec<f64>,
    bz2: f64,
    scat_col: Vec<f64>,
    sum_s_unw: Vec<f64>,
    chi_1g: Vec<f64>,
    coarse_int: Vec<CoarseIntFace>,
    coarse_bnd: Vec<CoarseBndFace>,
    coarse_fine_refs: Vec<(usize, f64)>,
    values: Vec<f64>,
    lu: Vec<f64>,
    inv_diag: Vec<f64>,
    is_ilu: bool,
    shifted_lu: Vec<f64>,
    shifted_inv_diag: Vec<f64>,
    shifted_is_ilu: bool,
    phi_raw: Vec<f64>,
    phi_pos: Vec<f64>,
    sig_r: Vec<f64>,
    sig_bz: Vec<f64>,
    d_1g: Vec<f64>,
    diag_f: Vec<f64>,
    c_phi: Vec<f64>,
    c_q: Vec<f64>,
    c_phi_t: Vec<f64>,
    c_q_t: Vec<f64>,
    c_rhs: Vec<f64>,
    c_mv: Vec<f64>,
    c_diag: Vec<f64>,
    krylov: NemKrylovScratch,
}

// - constants section                                                                - //

/// `BiCGSTAB` cap of an offloaded 1G eigensolve (the CMFD default `coarse_max_inner`: Jacobi
/// preconditioning needs more iterations than the CPU path's `ILU(0)`).
const NEM_OFFLOAD_MAX_INNER: usize = 500;

// - functions section                                                                - //

fn csr_1g_matvec(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    diag_f_shift: Option<(&[usize], &[f64], f64)>,
    x: &[f64],
    y: &mut [f64],
) {
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let re = u32_to_usize(indptr[i + 1]);
        let mut sum = 0.0_f64;
        for (&col, &val) in indices[rs..re].iter().zip(&values[rs..re]) {
            sum += val * x[u32_to_usize(col)];
        }
        y[i] = sum;
    }
    if let Some((diag_slots, diag_f, inv_ks)) = diag_f_shift {
        let _ = diag_slots;
        for (yi, (&df, &xi)) in y[..n].iter_mut().zip(diag_f[..n].iter().zip(&x[..n])) {
            *yi -= inv_ks * df * xi;
        }
    }
}

/// Attempts in-place 1G `ILU(0)` factorization of CSR matrix `values` with optional Wielandt shift
/// `-inv_ks * diag_f` and diagonal regularization `diag_shift`, returning `false` on pivot collapse.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation in-place 1G ILU(0) factorization"
)]
fn try_ilu0_1g(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    diag_slots: &[usize],
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    diag_shift: f64,
    pivot_floor: f64,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    lu.copy_from_slice(values);
    if let Some((diag_f, inv_ks)) = diag_f_shift {
        for (i, &ds) in diag_slots.iter().enumerate() {
            lu[ds] -= inv_ks * diag_f[i];
        }
    }
    if diag_shift > 0.0 {
        for &ds in diag_slots {
            lu[ds] += diag_shift;
        }
    }
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let ds = diag_slots[i];
        let re = u32_to_usize(indptr[i + 1]);
        for k in rs..ds {
            let j = u32_to_usize(indices[k]);
            let l_ik = lu[k] * inv_diag[j];
            if !l_ik.is_finite() {
                return false;
            }
            lu[k] = l_ik;
            let j_ds = diag_slots[j];
            let j_re = u32_to_usize(indptr[j + 1]);
            let mut pi = k + 1;
            let mut pj = j_ds + 1;
            while pi < re && pj < j_re {
                match indices[pi].cmp(&indices[pj]) {
                    Ordering::Equal => {
                        lu[pi] -= l_ik * lu[pj];
                        pi += 1;
                        pj += 1;
                    }
                    Ordering::Less => pi += 1,
                    Ordering::Greater => pj += 1,
                }
            }
        }
        let d = lu[ds];
        if !d.is_finite() || d <= pivot_floor {
            return false;
        }
        inv_diag[i] = 1.0 / d;
    }
    true
}

/// Factors 1G CSR matrix via [`try_ilu0_1g`] with escalating diagonal shifts (`1x, 4x, 16x`),
/// falling back to clamped Jacobi (`false`) if every shift fails.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation 1G ILU(0) factorization with diagonal-shift and Jacobi fallback"
)]
fn factor_ilu0_1g(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    diag_slots: &[usize],
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let mut sum_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for (i, &ds) in diag_slots.iter().enumerate() {
        let base_d = values[ds];
        sum_diag += base_d.abs();
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => base_d - inv_ks * diag_f[i],
            None => base_d,
        };
        min_diag = min_diag.min(d);
    }
    let mean_diag = (sum_diag / usize_to_f64(n.max(1))).max(1.0e-30);
    let pivot_floor = 1.0e-12 * mean_diag;
    if try_ilu0_1g(
        n,
        indptr,
        indices,
        diag_slots,
        values,
        diag_f_shift,
        0.0,
        pivot_floor,
        lu,
        inv_diag,
    ) {
        return true;
    }
    let base_shift = if min_diag <= 0.0 {
        (-min_diag) + 0.1 * mean_diag
    } else {
        0.1 * mean_diag
    };
    for mult in [1.0, 4.0, 16.0] {
        if try_ilu0_1g(
            n,
            indptr,
            indices,
            diag_slots,
            values,
            diag_f_shift,
            base_shift * mult,
            pivot_floor,
            lu,
            inv_diag,
        ) {
            return true;
        }
    }
    for (i, &ds) in diag_slots.iter().enumerate() {
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => values[ds] - inv_ks * diag_f[i],
            None => values[ds],
        };
        let safe_d = if d.abs() >= pivot_floor {
            d
        } else if d < 0.0 {
            -pivot_floor
        } else {
            pivot_floor
        };
        inv_diag[i] = 1.0 / safe_d;
    }
    false
}

/// Applies the factored 1G `ILU(0)` forward/back substitution (or diagonal Jacobi when
/// `is_ilu = false`) to solve `P z = r`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation 1G ILU(0)/Jacobi triangular solve"
)]
fn apply_ilu0_1g(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    diag_slots: &[usize],
    lu: &[f64],
    inv_diag: &[f64],
    is_ilu: bool,
    r: &[f64],
    z: &mut [f64],
) {
    if !is_ilu {
        for ((zi, &ri), &di) in z[..n].iter_mut().zip(&r[..n]).zip(&inv_diag[..n]) {
            *zi = ri * di;
        }
        return;
    }
    for i in 0..n {
        let rs = u32_to_usize(indptr[i]);
        let ds = diag_slots[i];
        let mut sum = r[i];
        for idx in rs..ds {
            sum -= lu[idx] * z[u32_to_usize(indices[idx])];
        }
        z[i] = sum;
    }
    for i in (0..n).rev() {
        let ds = diag_slots[i];
        let re = u32_to_usize(indptr[i + 1]);
        let mut sum = z[i];
        for idx in (ds + 1)..re {
            sum -= lu[idx] * z[u32_to_usize(indices[idx])];
        }
        z[i] = sum * inv_diag[i];
    }
}

// - types section                                                                    - //

/// Tuple returned by coarse-graph builders:
/// `(indptr, indices, diag_slots, coarse_int, coarse_bnd, coarse_fine_refs)`.
type CoarseGraphParts = (
    Vec<u32>,
    Vec<u32>,
    Vec<usize>,
    Vec<CoarseIntFace>,
    Vec<CoarseBndFace>,
    Vec<(usize, f64)>,
);

// - structures section                                                               - //

/// Temporary descriptor of one fine interior face mapped onto an ordered coarse node pair `(na < nb)`.
struct FineIntEntry {
    f_idx: usize,
    sgn: f64,
    area: f64,
    da: f64,
    db: f64,
}

// - functions section                                                                - //

/// Builds a 1:1 unaggregated coarse `CMFD` graph reusing the fine mesh CSR sparsity and slots.
fn build_coarse_graph_unaggregated(
    faces: &[FaceDescriptor],
    pattern: &MeshSparsityPattern,
    slots: &NemSparsitySlots,
) -> CoarseGraphParts {
    let mut coarse_fine_refs = Vec::new();
    let mut c_int = Vec::new();
    let mut c_bnd = Vec::new();
    for (f_idx, (f, slot)) in faces.iter().zip(&slots.face_slots).enumerate() {
        if f.area_cm2 <= 0.0 {
            continue;
        }
        match (&f.kind, slot) {
            (
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                },
                NemFaceSlots::Interior {
                    k_ii,
                    k_jj,
                    k_ij,
                    k_ji,
                },
            ) => {
                let fs = coarse_fine_refs.len();
                coarse_fine_refs.push((f_idx, 1.0));
                c_int.push(CoarseIntFace {
                    na: f.owner,
                    nb: *neighbor,
                    area: f.area_cm2,
                    d_a: f.d_owner_cm,
                    d_b: *d_neighbor_cm,
                    k_aa: *k_ii,
                    k_bb: *k_jj,
                    k_ab: *k_ij,
                    k_ba: *k_ji,
                    fine_start: fs,
                    fine_end: fs + 1,
                });
            }
            (FaceKind::Boundary(_), NemFaceSlots::Boundary { k_ii }) => {
                let fs = coarse_fine_refs.len();
                coarse_fine_refs.push((f_idx, 1.0));
                c_bnd.push(CoarseBndFace {
                    node: f.owner,
                    area: f.area_cm2,
                    k_aa: *k_ii,
                    fine_start: fs,
                    fine_end: fs + 1,
                });
            }
            _ => {}
        }
    }
    (
        pattern.indptr().to_vec(),
        pattern.indices().to_vec(),
        slots.diag_slots.clone(),
        c_int,
        c_bnd,
        coarse_fine_refs,
    )
}

/// Builds a block-aggregated (`C27`) coarse `CMFD` CSR graph with volume-weighted node centroids
/// and signed area-weighted fine-to-coarse face current references.
#[allow(
    clippy::too_many_lines,
    reason = "builds aggregated C27 coarse CMFD CSR graph, face references, and volume-weighted hex centroids"
)]
fn build_coarse_graph_aggregated(
    faces: &[FaceDescriptor],
    cell_vols: &[f64],
    cell_centroids: &[[f64; 3]],
    spatial_block: usize,
    n_nodes: usize,
) -> CoarseGraphParts {
    let mut node_centroids = vec![[0.0_f64; 3]; n_nodes];
    for (a, nc_out) in node_centroids.iter_mut().enumerate() {
        let mut v_sum = 0.0_f64;
        let mut c_sum = [0.0_f64; 3];
        let base = a * spatial_block;
        for k in 0..spatial_block {
            let v = cell_vols[base + k];
            let cc = cell_centroids[base + k];
            v_sum += v;
            c_sum[0] += v * cc[0];
            c_sum[1] += v * cc[1];
            c_sum[2] += v * cc[2];
        }
        if v_sum > 0.0 {
            let inv = 1.0 / v_sum;
            *nc_out = [c_sum[0] * inv, c_sum[1] * inv, c_sum[2] * inv];
        }
    }
    let mut int_map: HashMap<(usize, usize), Vec<FineIntEntry>> = HashMap::new();
    let mut bnd_map: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = (0..n_nodes).map(|a| vec![a]).collect();
    for (f_idx, f) in faces.iter().enumerate() {
        if f.area_cm2 <= 0.0 {
            continue;
        }
        let na = block_aggregate_of(f.owner, spatial_block, n_nodes).unwrap_or(0);
        match f.kind {
            FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } => {
                let nb =
                    block_aggregate_of(neighbor, spatial_block, n_nodes).unwrap_or(0);
                if na == nb {
                    continue;
                }
                if na < nb {
                    int_map.entry((na, nb)).or_default().push(FineIntEntry {
                        f_idx,
                        sgn: 1.0,
                        area: f.area_cm2,
                        da: f.d_owner_cm,
                        db: d_neighbor_cm,
                    });
                } else {
                    int_map.entry((nb, na)).or_default().push(FineIntEntry {
                        f_idx,
                        sgn: -1.0,
                        area: f.area_cm2,
                        da: d_neighbor_cm,
                        db: f.d_owner_cm,
                    });
                }
                adj[na].push(nb);
                adj[nb].push(na);
            }
            FaceKind::Boundary(_) => {
                bnd_map.entry(na).or_default().push((f_idx, f.area_cm2));
            }
        }
    }
    let mut indptr = Vec::with_capacity(n_nodes + 1);
    let mut indices = Vec::new();
    let mut diag_slots = vec![0_usize; n_nodes];
    indptr.push(0_u32);
    for (a, nbrs) in adj.iter_mut().enumerate() {
        nbrs.sort_unstable();
        nbrs.dedup();
        for &b in nbrs.iter() {
            if b == a {
                diag_slots[a] = indices.len();
            }
            indices.push(u32::try_from(b).unwrap_or(u32::MAX));
        }
        indptr.push(u32::try_from(indices.len()).unwrap_or(u32::MAX));
    }
    let find_slot = |row: usize, col: usize| -> usize {
        let (rs, re) = csr_row_range(&indptr, row);
        let target = u32::try_from(col).unwrap_or(u32::MAX);
        indices[rs..re]
            .binary_search(&target)
            .map_or(diag_slots[row], |pos| rs + pos)
    };
    let mut coarse_fine_refs = Vec::new();
    let mut int_keys: Vec<(usize, usize)> = int_map.keys().copied().collect();
    int_keys.sort_unstable();
    let mut c_int = Vec::with_capacity(int_keys.len());
    for (na, nb) in int_keys {
        let list = &int_map[&(na, nb)];
        let fs = coarse_fine_refs.len();
        let mut area_sum = 0.0_f64;
        let mut da_sum = 0.0_f64;
        let mut db_sum = 0.0_f64;
        for e in list {
            coarse_fine_refs.push((e.f_idx, e.sgn * e.area));
            area_sum += e.area;
            da_sum += e.area * e.da;
            db_sum += e.area * e.db;
        }
        let ca = node_centroids[na];
        let cb = node_centroids[nb];
        let dx = cb[0] - ca[0];
        let dy = cb[1] - ca[1];
        let dz = cb[2] - ca[2];
        let half_dist = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
        let (d_a, d_b) = if half_dist > 1.0e-6 {
            (half_dist, half_dist)
        } else {
            (
                (da_sum / area_sum).max(1.0e-6),
                (db_sum / area_sum).max(1.0e-6),
            )
        };
        c_int.push(CoarseIntFace {
            na,
            nb,
            area: area_sum,
            d_a,
            d_b,
            k_aa: diag_slots[na],
            k_bb: diag_slots[nb],
            k_ab: find_slot(na, nb),
            k_ba: find_slot(nb, na),
            fine_start: fs,
            fine_end: coarse_fine_refs.len(),
        });
    }
    let mut bnd_keys: Vec<usize> = bnd_map.keys().copied().collect();
    bnd_keys.sort_unstable();
    let mut c_bnd = Vec::with_capacity(bnd_keys.len());
    for node in bnd_keys {
        let list = &bnd_map[&node];
        let fs = coarse_fine_refs.len();
        let mut area_sum = 0.0_f64;
        for &(f_idx, area) in list {
            coarse_fine_refs.push((f_idx, area));
            area_sum += area;
        }
        c_bnd.push(CoarseBndFace {
            node,
            area: area_sum,
            k_aa: diag_slots[node],
            fine_start: fs,
            fine_end: coarse_fine_refs.len(),
        });
    }
    (indptr, indices, diag_slots, c_int, c_bnd, coarse_fine_refs)
}

impl Nem1gCmfdAccel {
    // constructors
    /// Constructs `Nem1gCmfdAccel` with either 1:1 or `C27` block-aggregated coarse topology
    /// and precomputed cell-to-cell scattering column sums.
    fn new(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        pattern: &MeshSparsityPattern,
        slots: &NemSparsitySlots,
        scat_flat: &FlatScatter,
        sig_r: &[f64],
    ) -> Self {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let vols = mesh.cell_volumes();
        let n_mats = scat_flat.n_mats.max(1);
        let mut mat_off_col = vec![0.0_f64; n_mats * ng];
        let mut mat_off_sum = vec![0.0_f64; n_mats];
        for (m, sum_out) in mat_off_sum.iter_mut().enumerate().take(n_mats) {
            let m_off = m * ng;
            let mut sum_off = 0.0_f64;
            for g in 0..ng {
                let (rs, re) = csr_row_range(&scat_flat.indptr, m_off + g);
                for (&col, &val) in scat_flat.other[rs..re]
                    .iter()
                    .zip(&scat_flat.values[rs..re])
                {
                    mat_off_col[m_off + u32_to_usize(col)] += val;
                    sum_off += val;
                }
            }
            *sum_out = sum_off;
        }
        let mut scat_col = vec![0.0_f64; nc * ng];
        let mut sum_s_unw = vec![0.0_f64; nc];
        let mut chi_1g = vec![0.0_f64; nc];
        let cell_mats = &scat_flat.cell_mat;
        scat_col
            .par_chunks_mut(ng)
            .zip(sum_s_unw.par_iter_mut())
            .zip(chi_1g.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((sc_row, su), chi_out))| {
                let m = u32_to_usize(cell_mats[i]);
                let m_off = m * ng;
                let off = i * ng;
                let mut sum_diag = 0.0_f64;
                for g in 0..ng {
                    let diag_g = xs.sig_t[off + g] - sig_r[off + g];
                    sc_row[g] = diag_g + mat_off_col[m_off + g];
                    sum_diag += diag_g;
                }
                *su = sum_diag + mat_off_sum[m];
                *chi_out = xs.chi[off..off + ng].iter().sum();
            });

        // C27 contiguous hexagon-layer aggregation on large subdivided cores (e.g. SPX Tri(1) 18L:
        // 99,252 cells -> 16,542 hex-layer nodes, cutting 1G CMFD time 16x); keep unaggregated 1:1
        // nodes on small cores (<16,384 cells) where direct ILU(0) is sub-millisecond.
        let raw_blk = mesh.cmfd_spatial_block();
        let (spatial_block, n_nodes) = if raw_blk > 1 && nc >= 16_384 {
            match block_aggregate_count(nc, raw_blk) {
                Some(n_agg) => (raw_blk, n_agg),
                None => (1, nc),
            }
        } else {
            (1, nc)
        };

        let mut node_volumes = vec![0.0_f64; n_nodes];
        for (a, nv) in node_volumes.iter_mut().enumerate() {
            let mut v = 0.0_f64;
            for k in 0..spatial_block {
                v += vols[a * spatial_block + k];
            }
            *nv = v;
        }

        let faces = mesh.faces();
        let centroids = mesh.cell_centroids();
        let (indptr, indices, diag_slots, coarse_int, coarse_bnd, coarse_fine_refs) =
            if spatial_block == 1 {
                build_coarse_graph_unaggregated(faces, pattern, slots)
            } else {
                build_coarse_graph_aggregated(
                    faces,
                    vols,
                    centroids,
                    spatial_block,
                    n_nodes,
                )
            };

        let nnz = indices.len();
        Self {
            n_cells: nc,
            n_nodes,
            spatial_block,
            n_groups: ng,
            indptr,
            indices,
            diag_slots,
            cell_volumes: vols.to_vec(),
            node_volumes,
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            scat_col,
            sum_s_unw,
            chi_1g,
            coarse_int,
            coarse_bnd,
            coarse_fine_refs,
            values: vec![0.0_f64; nnz],
            lu: vec![0.0_f64; nnz],
            inv_diag: vec![0.0_f64; n_nodes],
            is_ilu: false,
            shifted_lu: vec![0.0_f64; nnz],
            shifted_inv_diag: vec![0.0_f64; n_nodes],
            shifted_is_ilu: false,
            phi_raw: vec![0.0_f64; n_nodes],
            phi_pos: vec![0.0_f64; n_nodes],
            sig_r: vec![0.0_f64; n_nodes],
            sig_bz: vec![0.0_f64; n_nodes],
            d_1g: vec![0.0_f64; n_nodes],
            diag_f: vec![0.0_f64; n_nodes],
            c_phi: vec![0.0_f64; n_nodes],
            c_q: vec![0.0_f64; n_nodes],
            c_phi_t: vec![0.0_f64; n_nodes],
            c_q_t: vec![0.0_f64; n_nodes],
            c_rhs: vec![0.0_f64; n_nodes],
            c_mv: vec![0.0_f64; n_nodes],
            c_diag: vec![0.0_f64; n_nodes],
            krylov: NemKrylovScratch::new(n_nodes),
        }
    }

    // functions
    /// Flux-weights multi-group cross sections (`sig_r`, `sig_bz`, `d_1g`, `diag_f`) onto each
    /// coarse node using the latest fine scalar flux `phi`.
    #[allow(
        clippy::too_many_lines,
        reason = "1G CMFD cell-level cross-section collapse slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn collapse_cells(
        &mut self,
        xs: &MacroXsField,
        mode: TransportMode,
        phi: &[f64],
        flux_floor: f64,
    ) {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let blk = self.spatial_block;
        let bz2 = self.bz2;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let count_f = usize_to_f64(ng);
        let cell_vols = &self.cell_volumes;
        let node_vols = &self.node_volumes;
        let scat_col = &self.scat_col;
        let sum_s_unw = &self.sum_s_unw;
        let chi_1g = &self.chi_1g;

        self.phi_raw
            .par_iter_mut()
            .zip(self.phi_pos.par_iter_mut())
            .zip(self.sig_r.par_iter_mut())
            .zip(self.d_1g.par_iter_mut())
            .zip(self.sig_bz.par_iter_mut())
            .zip(self.diag_f.par_iter_mut())
            .enumerate()
            .for_each(
                |(node, (((((p_raw, p_pos), sr_out), d_out), sbz_out), df_out))| {
                    let nv = node_vols[node];
                    let i_start = node * blk;
                    let i_end = i_start + blk;
                    let (
                        mut vp0,
                        mut vst,
                        mut vscat,
                        mut vd0,
                        mut vd0h,
                        mut vnsf,
                        mut vchi_nsf,
                    ) = (
                        0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64,
                    );
                    for i in i_start..i_end {
                        let vol = cell_vols[i];
                        let xs_base = i * ng;
                        let (mut sp0, mut sst, mut sscat, mut sd0, mut sd0h, mut snsf) =
                            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                        for g in 0..ng {
                            let idx = xs_base + g;
                            let g_off = g * dof_g;
                            let (p0, p0h) = match mode {
                                TransportMode::TransportSp3 => {
                                    let h = phi[g_off + 2 * i];
                                    (h - 2.0 * phi[g_off + 2 * i + 1], h)
                                }
                                TransportMode::DiffusionP1 => {
                                    (phi[g_off + i], phi[g_off + i])
                                }
                            };
                            sp0 += p0;
                            sst += xs.sig_t[idx] * p0;
                            sscat += scat_col[idx] * p0;
                            sd0 += xs.d0[idx] * p0;
                            if bz2 != 0.0 {
                                sd0h += xs.d0[idx] * p0h;
                            }
                            snsf += xs.nu_sig_f[idx] * p0;
                        }
                        vp0 += vol * sp0;
                        vst += vol * sst;
                        vscat += vol * sscat;
                        vd0 += vol * sd0;
                        vd0h += vol * sd0h;
                        vnsf += vol * snsf;
                        vchi_nsf += vol * snsf * chi_1g[i];
                    }
                    let avg_p0 = vp0 / nv;
                    *p_raw = avg_p0;
                    if avg_p0 > flux_floor {
                        let d_val = vd0 / vp0;
                        let d_safe = if d_val > 0.0 && d_val.is_finite() {
                            d_val
                        } else {
                            let xs_base = i_start * ng;
                            xs.d0[xs_base..xs_base + ng].iter().sum::<f64>() / count_f
                        };
                        let sbz_v = if bz2 == 0.0 { 0.0 } else { bz2 * vd0h / vp0 };
                        *p_pos = avg_p0;
                        *sr_out = (vst - vscat) / vp0;
                        *d_out = d_safe;
                        *sbz_out = sbz_v;
                        *df_out = nv * (vchi_nsf / vp0);
                    } else {
                        let i = i_start;
                        let xs_base = i * ng;
                        let uw_st: f64 = xs.sig_t[xs_base..xs_base + ng].iter().sum();
                        let uw_d0: f64 =
                            xs.d0[xs_base..xs_base + ng].iter().sum::<f64>() / count_f;
                        let uw_nsf: f64 = xs.nu_sig_f[xs_base..xs_base + ng].iter().sum();
                        let _ = vnsf;
                        *p_pos = flux_floor;
                        *sr_out = (uw_st - sum_s_unw[i]) / count_f;
                        *d_out = uw_d0;
                        *sbz_out = bz2 * uw_d0;
                        *df_out = nv * (uw_nsf / count_f) * chi_1g[i];
                    }
                },
            );
    }

    /// Assembles the M-matrix-safe 1G `CMFD` CSR matrix from collapsed cross sections and
    /// `face_j0_1g` using `C31` current-consistent face coupling and non-reentrant boundary clamps.
    fn assemble_matrix(&mut self, face_j0_1g: &[f64], od_damping: f64) {
        self.values.fill(0.0);
        for (a, (&vol, &ds)) in self.node_volumes.iter().zip(&self.diag_slots).enumerate()
        {
            // Preserve exact 1G balance (including negative sig_r from (n,2n) multiplication);
            // only guard against non-positive collapsed removal on unphysical non-positive iterates.
            let removal = self.sig_r[a] + self.sig_bz[a];
            let safe_removal = if self.phi_raw[a] <= 0.0 && removal < 0.0 {
                0.0
            } else {
                removal
            };
            self.values[ds] += vol * safe_removal;
        }
        let phi_max = self.phi_pos.iter().copied().fold(0.0_f64, f64::max);
        let safe_floor = (1.0e-10 * phi_max).max(1.0e-30);
        let blk1 = self.spatial_block == 1;

        for cf in &self.coarse_int {
            let mut aj = 0.0_f64;
            for &(f_idx, weight) in &self.coarse_fine_refs[cf.fine_start..cf.fine_end] {
                let j0_sum = face_j0_1g[f_idx];
                aj += if blk1 {
                    cf.area * j0_sum
                } else {
                    weight * j0_sum
                };
            }
            let phi_i = self.phi_pos[cf.na];
            let phi_j = self.phi_pos[cf.nb];
            let h_f = cf.d_a + cf.d_b;
            let d_i = self.d_1g[cf.na] + 0.25 * od_damping * h_f;
            let d_j = self.d_1g[cf.nb] + 0.25 * od_damping * h_f;
            let tau_raw = cf.area / (cf.d_a / d_i + cf.d_b / d_j);
            let raw_dh = (tau_raw * (phi_i - phi_j) - aj) / (phi_i + phi_j);
            // C31 M-matrix-safe current-consistent face coupling: guarantees tau_c ± dh >= 0.
            let (tau_c, dh) = if phi_i < safe_floor || phi_j < safe_floor {
                (
                    tau_raw,
                    atome_kernel::nodal::nodal_d_hat_clamp_f64(raw_dh, tau_raw, 0.95)
                        .unwrap_or_else(|_| {
                            raw_dh.clamp(-0.95 * tau_raw, 0.95 * tau_raw)
                        }),
                )
            } else {
                consistent_face_coupling_f64(tau_raw, raw_dh, aj, phi_i, phi_j)
            };
            self.values[cf.k_aa] += tau_c - dh;
            self.values[cf.k_bb] += tau_c + dh;
            self.values[cf.k_ab] -= tau_c + dh;
            self.values[cf.k_ba] -= tau_c - dh;
        }
        for bf in &self.coarse_bnd {
            let mut aj = 0.0_f64;
            for &(f_idx, weight) in &self.coarse_fine_refs[bf.fine_start..bf.fine_end] {
                let j0_sum = face_j0_1g[f_idx];
                aj += if blk1 {
                    bf.area * j0_sum
                } else {
                    weight * j0_sum
                };
            }
            let phi_i = self.phi_pos[bf.node];
            let ah_b = if phi_i < safe_floor {
                let h_diff = bf.area
                    * (self.d_1g[bf.node] / self.node_volumes[bf.node].cbrt().max(1.0));
                (aj / safe_floor).clamp(0.0, 100.0 * h_diff.max(1.0))
            } else {
                aj / phi_i
            };
            // C31: an inward net boundary current on early iterates would make the coarse diagonal
            // negative and break M-matrix ILU(0); clamp to 0 (inactive at convergence).
            let ah_b = if ah_b < 0.0 { 0.0 } else { ah_b };
            self.values[bf.k_aa] += ah_b;
        }
    }

    /// Solves the 1G linear system `(A - inv_ks * F) z = c_rhs` using `ILU(0)`/`BiCGSTAB`
    /// (with `GMRES(m)` fallback on breakdown).
    fn solve_linear_1g(
        &mut self,
        inv_ks: Option<f64>,
        tol: f64,
        max_inner: usize,
        gmres_restart: usize,
        use_x0: bool,
    ) -> Result<(), NeutronicsError> {
        let nn = self.n_nodes;
        if !self.is_ilu && self.inv_diag.iter().all(|&v| v == 0.0) {
            self.is_ilu = factor_ilu0_1g(
                nn,
                &self.indptr,
                &self.indices,
                &self.diag_slots,
                &self.values,
                None,
                &mut self.lu,
                &mut self.inv_diag,
            );
        }
        let shift = inv_ks.map(|iks| (&self.diag_slots[..], &self.diag_f[..], iks));
        // Reuse the unshifted ILU(0) factor first to avoid refactoring on every Wielandt step;
        // refactor the shifted operator only if the unshifted preconditioner fails to converge.
        {
            let indptr = &self.indptr;
            let indices = &self.indices;
            let diag_slots = &self.diag_slots;
            let values = &self.values;
            let lu = &self.lu[..];
            let inv_d = &self.inv_diag[..];
            let is_ilu = self.is_ilu;
            let mut apply_a = |v: &[f64], out: &mut [f64]| {
                csr_1g_matvec(nn, indptr, indices, values, shift, v, out);
            };
            let mut apply_p = |r: &[f64], z: &mut [f64]| {
                apply_ilu0_1g(nn, indptr, indices, diag_slots, lu, inv_d, is_ilu, r, z);
            };
            let x0 = if use_x0 { Some(&self.c_phi[..]) } else { None };
            if bicgstab_nem_inplace(
                nn,
                &mut apply_a,
                &mut apply_p,
                &self.c_rhs,
                x0,
                tol,
                max_inner.min(20),
                &mut self.krylov.bicg,
            )
            .is_ok()
            {
                self.c_phi_t.copy_from_slice(&self.krylov.bicg.x);
                return Ok(());
            }
        }
        let (lu, inv_d, is_ilu) = if let Some(iks) = inv_ks {
            self.shifted_is_ilu = factor_ilu0_1g(
                nn,
                &self.indptr,
                &self.indices,
                &self.diag_slots,
                &self.values,
                Some((&self.diag_f, iks)),
                &mut self.shifted_lu,
                &mut self.shifted_inv_diag,
            );
            (
                &self.shifted_lu[..],
                &self.shifted_inv_diag[..],
                self.shifted_is_ilu,
            )
        } else {
            (&self.lu[..], &self.inv_diag[..], self.is_ilu)
        };
        let indptr = &self.indptr;
        let indices = &self.indices;
        let diag_slots = &self.diag_slots;
        let values = &self.values;
        let mut apply_a = |v: &[f64], out: &mut [f64]| {
            csr_1g_matvec(nn, indptr, indices, values, shift, v, out);
        };
        let mut apply_p = |r: &[f64], z: &mut [f64]| {
            apply_ilu0_1g(nn, indptr, indices, diag_slots, lu, inv_d, is_ilu, r, z);
        };
        let x0 = if use_x0 { Some(&self.c_phi[..]) } else { None };
        let res = bicgstab_nem_inplace(
            nn,
            &mut apply_a,
            &mut apply_p,
            &self.c_rhs,
            x0,
            tol,
            max_inner.min(80),
            &mut self.krylov.bicg,
        );
        match res {
            Ok(_) => {
                self.c_phi_t.copy_from_slice(&self.krylov.bicg.x);
                Ok(())
            }
            Err(NeutronicsError::NonConverged(_)) => {
                let restart = gmres_restart.clamp(10, 20);
                let gm = self.krylov.ensure_gmres(nn, restart);
                gmres_nem_inplace(
                    nn,
                    &mut apply_a,
                    &mut apply_p,
                    &self.c_rhs,
                    x0,
                    restart,
                    tol,
                    4,
                    gm,
                )?;
                self.c_phi_t.copy_from_slice(&gm.x);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Solves the 1G coarse eigenvalue problem via power/Wielandt iteration starting from `k_cur`,
    /// returning the updated `(k_coarse, converged)`.
    fn solve_eigen_1g(
        &mut self,
        k_init: f64,
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, NeutronicsError> {
        let nn = self.n_nodes;
        self.is_ilu = factor_ilu0_1g(
            nn,
            &self.indptr,
            &self.indices,
            &self.diag_slots,
            &self.values,
            None,
            &mut self.lu,
            &mut self.inv_diag,
        );
        self.c_phi.copy_from_slice(&self.phi_pos);
        for (dst, (&df, &p)) in
            self.c_q.iter_mut().zip(self.diag_f.iter().zip(&self.c_phi))
        {
            *dst = df * p;
        }
        let q0_norm = dot(&self.c_q, &self.c_q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "1G coarse fission vanished".to_string(),
            ));
        }
        for v in &mut self.c_phi {
            *v /= q0_norm;
        }
        for v in &mut self.c_q {
            *v /= q0_norm;
        }
        csr_1g_matvec(
            nn,
            &self.indptr,
            &self.indices,
            &self.values,
            None,
            &self.c_phi,
            &mut self.c_mv,
        );
        let inv_k0 = 1.0 / k_init;
        let res0 = self
            .c_mv
            .iter()
            .zip(&self.c_q)
            .map(|(&m, &qi)| (m - inv_k0 * qi).powi(2))
            .sum::<f64>()
            .sqrt();
        if res0 <= 1.0e-12 {
            return Ok(k_init);
        }

        let eff_tol = tol.min(res0 * 0.01).max(1.0e-12);
        let mut k = k_init;
        let mut k_prev = k_init;
        let inner_floor = (eff_tol * 0.01).clamp(1.0e-13, 1.0e-4);
        let mut outer_rel = res0.clamp(inner_floor, 1.0);
        let warm_limit = usize::from(res0 >= 0.05);

        for iter in 0..max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, inner_floor);
            let k_next = if iter < warm_limit {
                self.c_rhs.copy_from_slice(&self.c_q);
                self.solve_linear_1g(None, inner_tol, max_inner, gmres_restart, true)?;
                for (dst, (&df, &p)) in self
                    .c_q_t
                    .iter_mut()
                    .zip(self.diag_f.iter().zip(&self.c_phi_t))
                {
                    *dst = df * p;
                }
                let qq = dot(&self.c_q, &self.c_q);
                let qq_t = dot(&self.c_q, &self.c_q_t);
                if qq_t <= 0.0 || !qq_t.is_finite() {
                    return Err(NeutronicsError::NonConverged(
                        "1G coarse warmup non-positive".to_string(),
                    ));
                }
                qq_t / qq
            } else {
                self.wielandt_step_1g(k, k_prev, inner_tol, max_inner, gmres_restart)?
            };
            let qt_norm = dot(&self.c_q_t, &self.c_q_t).sqrt();
            if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "1G coarse fission collapsed".to_string(),
                ));
            }
            for i in 0..nn {
                self.c_phi_t[i] /= qt_norm;
                self.c_q_t[i] /= qt_norm;
            }
            let dk = (k_next - k).abs();
            let dq = self
                .c_q_t
                .iter()
                .zip(&self.c_q)
                .map(|(&a, &b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            outer_rel = dq.max(dk / k_next.max(1.0e-30));
            k_prev = k;
            k = k_next;
            self.c_phi.copy_from_slice(&self.c_phi_t);
            self.c_q.copy_from_slice(&self.c_q_t);
            if dk <= eff_tol * k.max(1.0) && dq <= eff_tol {
                return Ok(k);
            }
        }
        Ok(k)
    }

    /// Executes one Wielandt-shifted coarse 1G power step reusing the cached shifted `ILU(0)` factor.
    fn wielandt_step_1g(
        &mut self,
        k: f64,
        k_prev: f64,
        inner_tol: f64,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, NeutronicsError> {
        let delta_min = 0.08_f64;
        let mut k_s = wielandt_shift_f64(k, k_prev, delta_min, 5.0)?;
        for _attempt in 0..3 {
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            for (dst, &qi) in self.c_rhs.iter_mut().zip(&self.c_q) {
                *dst = (inv_k - inv_ks) * qi;
            }
            if self
                .solve_linear_1g(Some(inv_ks), inner_tol, max_inner, gmres_restart, true)
                .is_ok()
            {
                for (dst, (&df, &p)) in self
                    .c_q_t
                    .iter_mut()
                    .zip(self.diag_f.iter().zip(&self.c_phi_t))
                {
                    *dst = df * p;
                }
                let qq = dot(&self.c_q, &self.c_q);
                let qq_t = dot(&self.c_q, &self.c_q_t);
                if qq_t > 0.0 && qq_t.is_finite() {
                    let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                    if inv_k_new > 0.0 && inv_k_new.is_finite() {
                        return Ok(1.0 / inv_k_new);
                    }
                }
            }
            k_s = wielandt_shift_raise_f64(k_s, k, delta_min)?;
        }
        self.c_rhs.copy_from_slice(&self.c_q);
        self.solve_linear_1g(None, inner_tol, max_inner, gmres_restart, true)?;
        for (dst, (&df, &p)) in self
            .c_q_t
            .iter_mut()
            .zip(self.diag_f.iter().zip(&self.c_phi_t))
        {
            *dst = df * p;
        }
        let qq = dot(&self.c_q, &self.c_q);
        let qq_t = dot(&self.c_q, &self.c_q_t);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "1G coarse fallback non-positive".to_string(),
            ));
        }
        Ok(qq_t / qq)
    }

    /// Multiplies each fine cell's group fluxes by the damped coarse ratio `c_phi / phi_pos`
    /// (skipping prolongation if any ratio is non-finite or non-positive).
    fn prolong_into(&self, mode: TransportMode, omega: f64, phi: &mut [f64]) -> bool {
        let nc = self.n_cells;
        let nn = self.n_nodes;
        let blk = self.spatial_block;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let mut vol_sum_new = 0.0_f64;
        let mut vol_sum_old = 0.0_f64;
        for (a, &vol) in self.node_volumes.iter().enumerate() {
            vol_sum_new += vol * self.c_phi[a];
            vol_sum_old += vol * self.phi_pos[a];
        }
        if !vol_sum_new.is_finite() || vol_sum_new.abs() <= 1.0e-30 {
            return false;
        }
        let sign = if vol_sum_new * vol_sum_old < 0.0 {
            -1.0
        } else {
            1.0
        };
        let scale = sign * (vol_sum_old.abs() / vol_sum_new.abs());
        if !scale.is_finite() || scale <= 0.0 {
            return false;
        }
        let nonpos = self
            .c_phi
            .iter()
            .filter(|&&v| !(v * sign).is_finite() || (v * sign) <= 0.0)
            .count();
        if nonpos * 4 > nn {
            return false;
        }
        let ratios: Vec<f64> = (0..nn)
            .map(|a| {
                let old_v = self.phi_pos[a];
                let new_v = self.c_phi[a] * scale;
                if old_v > 1.0e-30 && new_v > 0.0 && new_v.is_finite() {
                    atome_kernel::nodal::cmfd_prolong_damped_f64(
                        new_v / old_v,
                        omega,
                        0.1,
                        10.0,
                    )
                    .unwrap_or(1.0)
                } else {
                    1.0
                }
            })
            .collect();
        phi.par_chunks_mut(dof_g).for_each(|phi_g| match mode {
            TransportMode::TransportSp3 => {
                for (a, &ratio) in ratios.iter().enumerate() {
                    let i0 = a * blk;
                    for i in i0..i0 + blk {
                        phi_g[2 * i] *= ratio;
                        phi_g[2 * i + 1] *= ratio;
                    }
                }
            }
            TransportMode::DiffusionP1 => {
                for (a, &ratio) in ratios.iter().enumerate() {
                    let i0 = a * blk;
                    for v in &mut phi_g[i0..i0 + blk] {
                        *v *= ratio;
                    }
                }
            }
        });
        true
    }

    /// Runs one full 1G-`CMFD` cycle: collapse XS, assemble matrix, solve (offloaded or CPU
    /// `ILU(0)`), and prolong onto fine flux `phi`, returning `(k_next, prolonged)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "executes one zero-alloc 1G-CMFD condensation, eigensolve, and prolongation step"
    )]
    fn step(
        &mut self,
        xs: &MacroXsField,
        mode: TransportMode,
        phi: &mut [f64],
        k_cur: f64,
        face_j0: &[f64],
        coarse_tol: f64,
        max_outer: usize,
        omega: f64,
        od_damping: f64,
        max_inner: usize,
        gmres_restart: usize,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> (f64, bool) {
        self.collapse_cells(xs, mode, phi, 1.0e-30);
        self.assemble_matrix(face_j0, od_damping);
        let offloaded =
            offload.and_then(|o| self.offload_eigen_1g(o, k_cur, coarse_tol, max_outer));
        let solved = match offloaded {
            Some(k_cmfd) => Ok(k_cmfd),
            None => self.solve_eigen_1g(
                k_cur,
                coarse_tol,
                max_outer,
                max_inner,
                gmres_restart,
            ),
        };
        match solved {
            Ok(k_cmfd) => {
                let prolonged = self.prolong_into(mode, omega, phi);
                (if prolonged { k_cmfd } else { k_cur }, prolonged)
            }
            Err(_) => (k_cur, false),
        }
    }

    /// The 1G eigensolve of [`Self::solve_eigen_1g`] offered to `offload` (the coarse algorithm
    /// with Jacobi `BiCGSTAB`, e.g. on the device): the eigenvalue with `c_phi` set, or `None`
    /// (declined, broke down or failed: the CPU `ILU(0)` solve runs instead).
    fn offload_eigen_1g(
        &mut self,
        offload: &mut (dyn CoarseEigenSolver + '_),
        k_cur: f64,
        tol: f64,
        max_outer: usize,
    ) -> Option<f64> {
        for (d, &slot) in self.c_diag.iter_mut().zip(&self.diag_slots) {
            *d = self.values[slot];
        }
        let sys = CoarseSystem {
            n: self.n_nodes,
            indptr: &self.indptr,
            indices: &self.indices,
            values: &self.values,
            diag: &self.c_diag,
            diag_f: &self.diag_f,
            phi_init: &self.phi_pos,
        };
        let req = CoarseRequest::new(k_cur, tol, max_outer, NEM_OFFLOAD_MAX_INNER);
        match offload.coarse_eigen(&sys, &req, &mut self.c_phi) {
            Ok(CoarseOutcome::Solved { k, .. }) if k.is_finite() && k > 0.0 => Some(k),
            _ => None,
        }
    }
}

/// Adaptive coarse `CMFD` `(tol, max_outer)` schedule tightened as the fine outer residual drops.
fn cmfd_adaptive_schedule(outer_rel: f64, k_tol: f64, fiss_tol: f64) -> (f64, usize) {
    let min_tol = (fiss_tol * 0.02).min(k_tol * 0.05).min(1.0e-3);
    if outer_rel > 1.0e-3 {
        let ct = (outer_rel * 0.1).clamp(min_tol, 1.0e-3);
        let cap = if outer_rel > 1.0e-1 {
            8_usize
        } else if outer_rel > 1.0e-2 {
            10_usize
        } else {
            12_usize
        };
        (ct, cap)
    } else {
        let ct = (outer_rel * 0.05).clamp(min_tol, 1.0e-4);
        (ct, 20)
    }
}

/// Packages assembled within-group operators, preconditioners, compact `SP3` mirrors, and
/// kinetics cross sections into a [`NodalOperator`].
#[allow(
    clippy::too_many_arguments,
    reason = "constructs NodalOperator from assembled within-group operators and MacroXsField"
)]
fn build_nodal_operator(
    config: TrigonalNemConfig,
    n_cells: usize,
    n_groups: usize,
    cell_volumes: Vec<f64>,
    within_group: Vec<WithinGroupOperator>,
    preconds: Vec<NemPrecond>,
    scat_flat: FlatScatter,
    has_upscatter: bool,
    first_upscatter_group: usize,
    xs: &MacroXsField,
) -> NodalOperator {
    let compact_within: Vec<Option<CompactNemBsr>> = within_group
        .par_iter()
        .map(|wg| match wg {
            WithinGroupOperator::Sp3(m) if n_cells >= 2_048 => {
                CompactNemBsr::try_from_bsr(m)
            }
            _ => None,
        })
        .collect();
    NodalOperator {
        mode: config.mode,
        n_cells,
        n_groups,
        delayed_groups: xs.delayed_groups,
        cell_volumes,
        within_group,
        compact_within,
        preconds,
        adjoint: OnceLock::new(),
        scat_flat,
        has_upscatter,
        first_upscatter_group,
        nu_sig_f: xs.nu_sig_f.clone(),
        chi: xs.chi.clone(),
        chi_p: xs.chi_p.clone(),
        chi_d: xs.chi_d.clone(),
        beta_i: xs.beta_i.clone(),
        inv_vel: xs.inv_vel.clone(),
        kappa_prompt_sig_f: xs.kappa_prompt_sig_f.clone(),
        kappa_decay_sig_f: xs.kappa_decay_sig_f.clone(),
        krylov_solver: config.krylov_solver,
        allow_upscatter: config.allow_upscatter,
        max_inner: config.max_inner,
        gmres_restart: config.gmres_restart,
    }
}

// - structures section                                                               - //

/// Geometry-only cached NEM mesh setup (`MeshSparsityPattern`, `NemSparsitySlots`, `NemMeshTopo`),
/// reusable across coupled depletion, thermal-hydraulic, and rod-motion steps on the same mesh.
pub struct NemMeshSetup {
    n_cells: usize,
    n_faces: usize,
    pattern: MeshSparsityPattern,
    slots: NemSparsitySlots,
    topo: NemMeshTopo,
}

impl NemMeshSetup {
    // constructors
    /// Builds the geometry-only NEM setup for `mesh`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mesh` sparsity or nodal side topology construction fails.
    pub fn build(mesh: &dyn GeometryEngine) -> Result<Self, NeutronicsError> {
        let pattern = MeshSparsityPattern::build(mesh)?;
        let slots = NemSparsitySlots::from_pattern(&pattern, mesh.faces())?;
        let topo = NemMeshTopo::build(mesh)?;
        Ok(Self {
            n_cells: mesh.num_cells(),
            n_faces: mesh.faces().len(),
            pattern,
            slots,
            topo,
        })
    }

    // functions
    /// Number of cells this setup was built for.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }
}

/// Converged NEM warm-start state `(flux, keff, D_hat)` reusable across coupled depletion,
/// thermal-hydraulic, and reactivity perturbation steps so the next solve starts near the
/// converged nonlinear nodal fixed point.
#[derive(Clone)]
pub struct NemWarmState {
    flux: FluxVec,
    keff: f64,
    n_groups: usize,
    n_faces: usize,
    dhat_vals: Vec<[f64; 4]>,
}

impl NemWarmState {
    // functions
    /// Eigenvalue captured in this warm state.
    #[must_use]
    pub fn keff(&self) -> f64 {
        self.keff
    }

    /// Flux vector captured in this warm state.
    #[must_use]
    pub fn flux(&self) -> &FluxVec {
        &self.flux
    }
}

/// Level 2 Trigonal-Z Nodal SP3 & P1 solver driving Nonlinear Nodal-Equivalence Iteration (NLI)
/// atop `GeometryEngine` (`HexZMesh` / `Hex2dMesh` / `RzMesh`) and `NodalOperator`.
#[derive(Clone, Debug)]
pub struct TrigonalNemSolver {
    config: TrigonalNemConfig,
}

impl TrigonalNemSolver {
    // constructors
    /// Creates a new [`TrigonalNemSolver`] with the specified configuration.
    #[must_use]
    pub fn new(config: TrigonalNemConfig) -> Self {
        Self { config }
    }

    // functions
    /// Returns a copy of the solver configuration.
    #[must_use]
    pub fn config(&self) -> TrigonalNemConfig {
        self.config
    }

    /// Solves the nonlinear nodal-equivalence (NLI) multi-group eigenvalue problem on `mesh` and `xs`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mesh`, `xs`, `config`, or `tol` fail validation or iterations fail to converge.
    pub fn solve_eigenvalue(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let _span = tracing::debug_span!(
            "nem_solve_eigenvalue",
            cells = mesh.num_cells(),
            groups = xs.n_groups
        )
        .entered();
        self.solve_eigenvalue_with_guess(mesh, xs, tol, None)
    }

    /// Solves the nonlinear nodal-equivalence (NLI) eigenvalue problem starting from an optional
    /// warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_with_guess(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        self.solve_eigenvalue_offload(mesh, xs, tol, guess, None)
    }

    /// [`Self::solve_eigenvalue_with_guess`] with the cell-level 1G CMFD eigensolves of the NLI
    /// cycles offered to `offload` (a device coarse solver: the coarse algorithm with Jacobi
    /// `BiCGSTAB`); a declined, failed or broken-down offloaded solve falls back to the CPU
    /// `ILU(0)` solve of that cycle. The accelerator only steers the NLI iteration: the converged
    /// nodal eigenpair is the CPU one within the outer tolerances.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_offload(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (sol, _) =
            self.solve_eigenvalue_internal(mesh, xs, tol, None, guess, None, offload)?;
        Ok(sol)
    }

    /// Solves the NLI eigenvalue problem reusing an optional geometry-only [`NemMeshSetup`] and
    /// optional converged [`NemWarmState`] (`flux`, `keff`, and `D_hat` nodal coupling), returning
    /// both the converged solution and a refreshed [`NemWarmState`] for the next coupled step.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails, `setup` dimensions mismatch `mesh`, or NLI fails to converge.
    pub fn solve_eigenvalue_warm(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        setup: Option<&NemMeshSetup>,
        warm: Option<&NemWarmState>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<(NodalEigenSolution, NemWarmState), NeutronicsError> {
        let guess = warm.map(|w| (&w.flux, w.keff));
        self.solve_eigenvalue_internal(mesh, xs, tol, setup, guess, warm, offload)
    }

    /// Unified `NLI` eigenvalue driver supporting cold starts, cached `NemMeshSetup`, `D_hat`
    /// warm-start seeding, and optional offloaded 1G `CMFD` coarse eigensolves.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "unified NLI eigenvalue driver supporting cold start, cached NemMeshSetup, and D_hat warm starts"
    )]
    fn solve_eigenvalue_internal(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        setup: Option<&NemMeshSetup>,
        guess: Option<(&FluxVec, f64)>,
        warm: Option<&NemWarmState>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<(NodalEigenSolution, NemWarmState), NeutronicsError> {
        self.validate_inputs(mesh, xs, tol)?;
        // The inner within-group solves must resolve the flux an order below the D_hat gate:
        // otherwise the NLI fixed point stalls on Krylov noise (warm JEFF Tri(1) depletion solves
        // with inner_floor 1e-7 against d_hat_tol 1e-8 limit-cycled at d_hat_res ~5e-7 with the
        // flux change pinned at ~2e-7 until the 80-update cap). Only ever tightens the caller's floor.
        let tol_eff = EigenTol {
            inner_floor: tol.inner_floor.min(0.1 * self.config.d_hat_tol),
            ..*tol
        };
        let tol = &tol_eff;
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let nf = mesh.faces().len();
        let prof_setup = NemCycleTimings::from_env().is_some();
        let ts0 = prof_setup.then(std::time::Instant::now);
        let owned_setup = if let Some(s) = setup {
            if s.n_cells != nc || s.n_faces != nf {
                return Err(NeutronicsError::InvalidInput(format!(
                    "NemMeshSetup mismatch: expected ({}, {}), got ({nc}, {nf})",
                    s.n_cells, s.n_faces
                )));
            }
            None
        } else {
            Some(NemMeshSetup::build(mesh)?)
        };
        let ts1 = prof_setup.then(std::time::Instant::now);
        let s_ref = setup.or(owned_setup.as_ref()).ok_or_else(|| {
            NeutronicsError::InvalidInput("missing NemMeshSetup".to_string())
        })?;
        let pattern = &s_ref.pattern;
        let slots = &s_ref.slots;
        let topo = &s_ref.topo;

        let built_groups: Vec<(WithinGroupOperator, NemPrecond)> = (0..ng)
            .into_par_iter()
            .map(
                |g| -> Result<(WithinGroupOperator, NemPrecond), NeutronicsError> {
                    let (wg, _) = assemble_within_group_with_pattern(
                        self.config.mode,
                        mesh,
                        xs,
                        g,
                        pattern,
                    )?;
                    let prec = NemPrecond::build(&wg, self.config.precond)?;
                    Ok((wg, prec))
                },
            )
            .collect::<Result<Vec<_>, NeutronicsError>>()?;
        let ts2 = prof_setup.then(std::time::Instant::now);
        let mut fvm_within = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        for (wg, prec) in built_groups {
            fvm_within.push(wg);
            preconds.push(prec);
        }
        let (has_upscatter, first_upscatter_group) = detect_upscatter_range(xs)?;
        if !self.config.allow_upscatter && has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let scat_flat = FlatScatter::build(&xs.sig_s0_cells, ng)?;

        let mut dhat = DhatState::new(mesh, xs, &scat_flat);
        let ts3 = prof_setup.then(std::time::Instant::now);
        if let Some(w) = warm
            && w.n_groups == ng
            && w.n_faces == nf
            && w.dhat_vals.len() == dhat.vals.len()
        {
            dhat.seed_from_warm(mesh, &w.dhat_vals);
        }
        let skip_fvm_clone = self.config.use_cmfd_accel
            && self.config.mode == TransportMode::TransportSp3
            && nc >= 2_048;
        let (fvm_backup, nem_init_within) = if skip_fvm_clone {
            (Vec::new(), fvm_within)
        } else {
            let copy = fvm_within.clone();
            (fvm_within, copy)
        };
        let mut nem_op = build_nodal_operator(
            self.config,
            nc,
            ng,
            mesh.cell_volumes().to_vec(),
            nem_init_within,
            preconds,
            scat_flat.clone(),
            has_upscatter,
            first_upscatter_group,
            xs,
        );
        let ts4 = prof_setup.then(std::time::Instant::now);

        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(&nem_op, false, guess)?;

        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());
        let mut dhat_scratch = DhatScratch::new(nc, nf, ng);
        let mut total_outer = 0_usize;
        if guess.is_none() {
            let init_warm = if self.config.use_cmfd_accel {
                1_usize
            } else {
                self.config.wielandt_warm.clamp(2, 4)
            };
            self.run_fvm_warmup(
                &nem_op,
                tol,
                init_warm,
                &mut sweep_ws,
                &mut phi,
                &mut q,
                &mut k,
                &mut k_prev,
                &mut outer_rel,
                &mut total_outer,
            )?;
        }
        let ts5 = prof_setup.then(std::time::Instant::now);

        let state = (
            &mut phi,
            &mut q,
            &mut k,
            &mut k_prev,
            &mut outer_rel,
            &mut total_outer,
        );
        let sol = if self.config.use_cmfd_accel {
            let mut cmfd_accel =
                Nem1gCmfdAccel::new(mesh, xs, pattern, slots, &scat_flat, &dhat.sig_r);
            if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4), Some(t5)) =
                (ts0, ts1, ts2, ts3, ts4, ts5)
            {
                let t6 = std::time::Instant::now();
                tracing::debug!(
                    total_ms = t6.duration_since(t0).as_secs_f64() * 1e3,
                    mesh_setup_ms = t1.duration_since(t0).as_secs_f64() * 1e3,
                    fvm_ic0_ms = t2.duration_since(t1).as_secs_f64() * 1e3,
                    scat_dhat_ms = t3.duration_since(t2).as_secs_f64() * 1e3,
                    nodal_op_ms = t4.duration_since(t3).as_secs_f64() * 1e3,
                    warmup_ms = t5.duration_since(t4).as_secs_f64() * 1e3,
                    cmfd_new_ms = t6.duration_since(t5).as_secs_f64() * 1e3,
                    cells = mesh.num_cells(),
                    scat_mats = scat_flat.n_mats,
                    tau_slots = dhat.tau_table.len() / dhat.n_groups.max(1),
                    warm = warm.is_some(),
                    "nem-setup"
                );
            }
            self.run_nli_cmfd_loop(
                mesh,
                xs,
                tol,
                slots,
                topo,
                &scat_flat,
                &fvm_backup,
                &mut dhat,
                &mut nem_op,
                &mut cmfd_accel,
                &mut sweep_ws,
                &mut dhat_scratch,
                state,
                offload,
            )?
        } else {
            self.run_nli_wielandt_loop(
                mesh,
                xs,
                tol,
                slots,
                topo,
                &scat_flat,
                &fvm_backup,
                &mut dhat,
                &mut nem_op,
                &mut sweep_ws,
                &mut dhat_scratch,
                state,
            )?
        };
        let warm_out = NemWarmState {
            flux: sol.flux.clone(),
            keff: sol.keff,
            n_groups: ng,
            n_faces: nf,
            dhat_vals: dhat.vals,
        };
        Ok((sol, warm_out))
    }

    /// Performs `init_warm` initial `FVM` power (or Wielandt-shifted) iterations to build a smooth
    /// starting flux before the first nonlinear `D_hat` update.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal FVM warmup helper mutating the NLI outer iteration state"
    )]
    fn run_fvm_warmup(
        &self,
        nem_op: &NodalOperator,
        tol: &EigenTol,
        init_warm: usize,
        sweep_ws: &mut NemSweepWorkspace,
        phi: &mut Vec<f64>,
        q: &mut Vec<f64>,
        k: &mut f64,
        k_prev: &mut f64,
        outer_rel: &mut f64,
        total_outer: &mut usize,
    ) -> Result<(), NeutronicsError> {
        for step in 0..init_warm {
            let inner_tol = if self.config.use_cmfd_accel {
                1.0e-2
            } else {
                eisenstat_walker_tol(*outer_rel, tol.inner_floor)
            };
            let (k_next, phi_t, q_t) = if step < 2 || self.config.use_cmfd_accel {
                unshifted_step_ws(nem_op, false, phi, q, inner_tol, sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    false,
                    (*k, *k_prev, inner_tol),
                    (phi, q),
                    sweep_ws,
                )?
            };
            let (pn, qn, _, dphi, dq) =
                normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
            *outer_rel = dq.max(dphi);
            *k_prev = *k;
            *k = k_next;
            *phi = pn;
            *q = qn;
            *total_outer += 1;
        }
        Ok(())
    }
}

/// Per-phase wall-clock breakdown of the NEM NLI/CMFD outer loop (`ATOME_NEM_PROFILE=1` summary, `=2` per-cycle trace).
#[derive(Clone, Copy, Debug, Default)]
struct NemCycleTimings {
    trace: bool,
    dhat_ns: u64,
    assemble_ns: u64,
    sweep_ns: u64,
    refresh_ns: u64,
    cmfd_ns: u64,
    fission_norm_ns: u64,
    dhat_p1_ns: u64,
    dhat_p2_ns: u64,
    dhat_p3_ns: u64,
    dhat_p4_ns: u64,
    sweep_krylov_iters: usize,
    cycles: usize,
    nodal_updates: usize,
    last_worst: WorstFaceDiag,
}

impl NemCycleTimings {
    // constructors
    /// Enables timing capture when `ATOME_NEM_PROFILE` is set to a non-zero value (`"2"` adds per-cycle traces).
    fn from_env() -> Option<Self> {
        let v = std::env::var("ATOME_NEM_PROFILE").ok()?;
        let t = v.trim();
        if t.is_empty() || t == "0" {
            None
        } else {
            Some(Self {
                trace: t == "2",
                ..Self::default()
            })
        }
    }

    // functions
    fn elapsed_ns(t0: std::time::Instant) -> u64 {
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Emits the accumulated per-phase timing breakdown and worst-face diagnostic via `tracing`.
    fn report(&self, label: &str, k: f64, dhat_res: f64) {
        let total = self
            .dhat_ns
            .saturating_add(self.assemble_ns)
            .saturating_add(self.sweep_ns)
            .saturating_add(self.refresh_ns)
            .saturating_add(self.cmfd_ns)
            .saturating_add(self.fission_norm_ns);
        let ms = |ns: u64| atome_kernel::cast::u64_to_f64(ns) * 1.0e-6;
        let pct = |ns: u64| {
            if total == 0 {
                0.0
            } else {
                100.0 * atome_kernel::cast::u64_to_f64(ns)
                    / atome_kernel::cast::u64_to_f64(total)
            }
        };
        tracing::debug!(
            label,
            cycles = self.cycles,
            nodal_upd = self.nodal_updates,
            k,
            dhat_res,
            total_ms = ms(total),
            dhat_ms = ms(self.dhat_ns),
            dhat_pct = pct(self.dhat_ns),
            dhat_p1_ms = ms(self.dhat_p1_ns),
            dhat_p2_ms = ms(self.dhat_p2_ns),
            dhat_p3_ms = ms(self.dhat_p3_ns),
            dhat_p4_ms = ms(self.dhat_p4_ns),
            asm_ms = ms(self.assemble_ns),
            asm_pct = pct(self.assemble_ns),
            sweep_ms = ms(self.sweep_ns),
            sweep_pct = pct(self.sweep_ns),
            sweep_iters = self.sweep_krylov_iters,
            refresh_ms = ms(self.refresh_ns),
            refresh_pct = pct(self.refresh_ns),
            cmfd_ms = ms(self.cmfd_ns),
            cmfd_pct = pct(self.cmfd_ns),
            fiss_ms = ms(self.fission_norm_ns),
            fiss_pct = pct(self.fission_norm_ns),
            "nem-profile"
        );
        let w = self.last_worst;
        if w.err > 0.0 {
            tracing::debug!(
                face = w.f_idx,
                g = w.g,
                bnd = w.is_bnd,
                err = w.err,
                p0_i = w.p0_i,
                p0_j = w.p0_j,
                aj0 = w.aj0,
                aj2 = w.aj2,
                wf = w.omega_f,
                "nem-profile worst face"
            );
        }
    }
}

// - types section                                                                    - //

/// Immutable compact `SP3` FVM base matrices paired with packed face off-diagonal slot indices.
type CompactAsmCtx<'a> = (&'a [Option<CompactNemBsr>], &'a [CompactFaceEntry]);

// - functions section                                                                - //

/// Computes `rhs_work = inv_k * q`, parallelized across 4 slabs when `len >= 65_536`.
fn scale_rhs_inv_k(q: &[f64], inv_k: f64, rhs_work: &mut [f64]) {
    if rhs_work.len() >= 65_536 {
        let chunk = rhs_work.len().div_ceil(4).max(4_096);
        rhs_work
            .par_chunks_mut(chunk)
            .zip(q.par_chunks(chunk))
            .for_each(|(dst_c, q_c)| {
                for (dst, &qi) in dst_c.iter_mut().zip(q_c) {
                    *dst = inv_k * qi;
                }
            });
    } else {
        for (dst, &qi) in rhs_work.iter_mut().zip(q.iter()) {
            *dst = inv_k * qi;
        }
    }
}

impl TrigonalNemSolver {
    // functions
    /// Iteratively refines only the lagging `active_groups` (up to `max_burst` inner `D_hat` +
    /// subset sweep steps) once the global flux shape has settled in fast down-scatter cores.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "selective inner D_hat+within-group refinement burst on lagging groups before full-33G verification"
    )]
    fn run_selective_dhat_burst(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        compact_asm: Option<CompactAsmCtx<'_>>,
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        rhs_work: &mut [f64],
        phi: &mut [f64],
        q: &[f64],
        k: f64,
        sel_thresh: f64,
        max_burst: usize,
        ref_floor: f64,
        dhat_res_prev: f64,
        last_group_err: &mut [f64],
        active_groups: &mut Vec<usize>,
        nodal_updates: &mut usize,
        mut timings: Option<&mut NemCycleTimings>,
    ) -> Result<bool, NeutronicsError> {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        // Sync scratch buffers once with the freshly updated (phi, q, k) from the full cycle.
        scale_rhs_inv_k(q, 1.0 / k, rhs_work);
        sweep_ws.ensure_phi0_cell(nc * ng);
        fill_phi0_grp_all(self.config.mode, nc, ng, phi, &mut sweep_ws.phi0_cell);
        extract_cell_flux_and_q0_into(
            self.config.mode,
            nc,
            xs,
            scat_flat,
            &dhat.cell_has_fission,
            dhat.statics.as_ref(),
            phi,
            k,
            None,
            None,
            &mut dhat_scratch.phi0_cell,
            &mut dhat_scratch.q0_cell,
            &mut dhat_scratch.cell_fields,
        );

        let mut phi_dirty: Vec<usize> = Vec::new();
        let mut sub_res_prev = dhat_res_prev;
        let mut active_mask = vec![false; ng];
        let mut did_any = false;
        let mut sub_steps = 0_usize;

        for _step in 0..max_burst {
            if active_groups.is_empty()
                || *nodal_updates + 2 >= self.config.max_nodal_iters
            {
                break;
            }
            let t_dhat = timings.is_some().then(std::time::Instant::now);
            let mut sub_ns = [0_u64; 4];
            let (sub_res, _, sub_worst, sub_g_err) = perform_dhat_update(
                &dhat_update_config(&self.config, sub_res_prev),
                mesh,
                xs,
                topo,
                scat_flat,
                phi,
                k,
                Some(active_groups.as_slice()),
                Some(phi_dirty.as_slice()),
                ref_floor,
                dhat,
                dhat_scratch,
                timings.is_some().then_some(&mut sub_ns),
            )?;
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_dhat) {
                p.dhat_ns = p.dhat_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.dhat_p1_ns = p.dhat_p1_ns.saturating_add(sub_ns[0]);
                p.dhat_p2_ns = p.dhat_p2_ns.saturating_add(sub_ns[1]);
                p.dhat_p3_ns = p.dhat_p3_ns.saturating_add(sub_ns[2]);
                p.dhat_p4_ns = p.dhat_p4_ns.saturating_add(sub_ns[3]);
                p.nodal_updates += 1;
                p.last_worst = sub_worst;
            }
            *nodal_updates += 1;
            sub_steps += 1;
            did_any = true;
            sub_res_prev = sub_res;

            active_mask.fill(false);
            for &g in active_groups.iter() {
                last_group_err[g] = sub_g_err[g];
                active_mask[g] = true;
            }

            let t_asm = timings.is_some().then(std::time::Instant::now);
            let dhat_ro: &DhatState = dhat;
            if let Some((fvm_compact, off_slots)) = compact_asm {
                let asm_packed = &dhat_ro.asm_packed;
                nem_op.compact_within[..ng]
                    .par_iter_mut()
                    .zip(fvm_compact[..ng].par_iter())
                    .enumerate()
                    .for_each(|(g, (dst_opt, src_opt))| {
                        if active_mask[g]
                            && let (Some(dst_c), Some(src_c)) =
                                (dst_opt.as_mut(), src_opt.as_ref())
                        {
                            CompactNemBsr::assemble_from_fvm_tiled_into(
                                src_c, off_slots, asm_packed, ng, g, dst_c,
                            );
                        }
                    });
            } else {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        if active_mask[g] {
                            assemble_nem_group_from_fvm_into(
                                fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                            )
                        } else {
                            Ok(())
                        }
                    })?;
            }
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_asm) {
                p.assemble_ns = p
                    .assemble_ns
                    .saturating_add(NemCycleTimings::elapsed_ns(t0));
            }

            let sub_tol = (1.0e-2 * sub_res).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6);
            let t_sweep = timings.is_some().then(std::time::Instant::now);
            let sweep_iters = nem_op.solve_group_subset_into(
                active_groups,
                rhs_work,
                sub_tol,
                sweep_ws,
                phi,
            )?;
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_sweep) {
                p.sweep_ns = p.sweep_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.sweep_krylov_iters = p.sweep_krylov_iters.saturating_add(sweep_iters);
            }

            let next_active: Vec<usize> = active_groups
                .iter()
                .copied()
                .filter(|&g| sub_g_err[g] > sel_thresh)
                .collect();
            if let Some(p) = timings.as_ref()
                && p.trace
            {
                tracing::debug!(
                    step = sub_steps,
                    ng_act_prev = active_groups.len(),
                    ng_act_next = next_active.len(),
                    sub_dh = sub_res,
                    w_f = sub_worst.f_idx,
                    g = sub_worst.g,
                    wf = sub_worst.omega_f,
                    "nem-burst"
                );
            }
            phi_dirty.clear();
            phi_dirty.extend_from_slice(active_groups);
            *active_groups = next_active;
        }
        Ok(did_any)
    }

    /// Runs one interleaved 1G-`CMFD` `NLI` cycle: optional `D_hat` update + assembly, within-group
    /// multi-group sweep, 1G `j0` refresh, coarse `CMFD` solve/prolongation, and outer normalization.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single 1G-CMFD NLI cycle helper decomposed from run_nli_cmfd_loop"
    )]
    fn run_one_cmfd_nli_cycle(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        compact_asm: Option<CompactAsmCtx<'_>>,
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        cmfd: &mut Nem1gCmfdAccel,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        work_vecs: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
        ctrl: (usize, bool, f64, &mut f64, &mut usize),
        dhat_diag: (&mut f64, &mut Vec<f64>),
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
        timings: Option<&mut NemCycleTimings>,
    ) -> Result<(f64, f64, f64), NeutronicsError> {
        let (rhs_work, phi_work, q_work, fiss_rate) = work_vecs;
        let (cycle, dhat_frozen, cmfd_omega, max_d_hat_residual, nodal_updates) = ctrl;
        let (last_max_ref, last_group_err) = dhat_diag;
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        let mut prof = timings;
        if !dhat_frozen {
            let t_dhat = prof.is_some().then(std::time::Instant::now);
            let mut sub_ns = [0_u64; 4];
            let (dh_res, eff_ref, worst, g_err) = perform_dhat_update(
                &dhat_update_config(&self.config, *max_d_hat_residual),
                mesh,
                xs,
                topo,
                scat_flat,
                phi,
                *k,
                None,
                None,
                0.0,
                dhat,
                dhat_scratch,
                prof.is_some().then_some(&mut sub_ns),
            )?;
            *max_d_hat_residual = dh_res;
            *last_max_ref = eff_ref;
            *last_group_err = g_err;
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_dhat) {
                p.dhat_ns = p.dhat_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.dhat_p1_ns = p.dhat_p1_ns.saturating_add(sub_ns[0]);
                p.dhat_p2_ns = p.dhat_p2_ns.saturating_add(sub_ns[1]);
                p.dhat_p3_ns = p.dhat_p3_ns.saturating_add(sub_ns[2]);
                p.dhat_p4_ns = p.dhat_p4_ns.saturating_add(sub_ns[3]);
                p.nodal_updates += 1;
                p.last_worst = worst;
            }
            *nodal_updates += 1;
            let t_asm = prof.is_some().then(std::time::Instant::now);
            let dhat_ro: &DhatState = dhat;
            if let Some((fvm_compact, off_slots)) = compact_asm {
                let asm_packed = &dhat_ro.asm_packed;
                nem_op.compact_within[..ng]
                    .par_iter_mut()
                    .zip(fvm_compact[..ng].par_iter())
                    .enumerate()
                    .for_each(|(g, (dst_opt, src_opt))| {
                        if let (Some(dst_c), Some(src_c)) =
                            (dst_opt.as_mut(), src_opt.as_ref())
                        {
                            CompactNemBsr::assemble_from_fvm_tiled_into(
                                src_c, off_slots, asm_packed, ng, g, dst_c,
                            );
                        }
                    });
            } else {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        assemble_nem_group_from_fvm_into(
                            fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                        )
                    })?;
            }
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_asm) {
                p.assemble_ns = p
                    .assemble_ns
                    .saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
        }
        scale_rhs_inv_k(q, 1.0 / *k, rhs_work);
        let inner_tol = if *outer_rel > 1.0e-3 {
            (1.0e-3 * *outer_rel).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6)
        } else {
            (1.0e-2 * *outer_rel).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6)
        };
        let t_sweep = prof.is_some().then(std::time::Instant::now);
        let sweep_iters = nem_op.solve_group_sweep_into(
            false,
            rhs_work,
            inner_tol,
            Some(phi),
            sweep_ws,
            phi_work,
        )?;
        if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_sweep) {
            p.sweep_ns = p.sweep_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            p.sweep_krylov_iters = p.sweep_krylov_iters.saturating_add(sweep_iters);
        }
        let skip_cmfd = *outer_rel <= 2.0e-8
            && (*max_d_hat_residual <= self.config.d_hat_tol.max(5.0e-7) || dhat_frozen);
        let (k_cmfd, prolonged) = if skip_cmfd {
            (*k, false)
        } else {
            let t_ref = prof.is_some().then(std::time::Instant::now);
            dhat.refresh_nli_j0_only(
                self.config.mode,
                mesh,
                xs,
                phi_work,
                &mut dhat_scratch.phi0_cell,
            )?;
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_ref) {
                p.refresh_ns =
                    p.refresh_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
            let t_cmfd = prof.is_some().then(std::time::Instant::now);
            let (coarse_tol, coarse_max_outer) =
                cmfd_adaptive_schedule(*outer_rel, tol.k_tol, tol.fiss_tol);
            let (od_damping, eff_cmfd_omega) = if *outer_rel > 2.0e-4 {
                (0.02, cmfd_omega)
            } else {
                (0.10, cmfd_omega)
            };
            let res_cmfd = cmfd.step(
                xs,
                self.config.mode,
                phi_work,
                *k,
                &dhat.face_j0_1g,
                coarse_tol,
                coarse_max_outer,
                eff_cmfd_omega,
                od_damping,
                self.config.max_inner,
                self.config.gmres_restart,
                offload,
            );
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_cmfd) {
                p.cmfd_ns = p.cmfd_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
            res_cmfd
        };
        let t_fiss = prof.is_some().then(std::time::Instant::now);
        nem_op.apply_f_into(phi_work, fiss_rate, q_work)?;
        let k_next = if prolonged {
            k_cmfd
        } else {
            let qq = par_dot(q, q);
            let qq_t = par_dot(q, q_work);
            if qq_t > 0.0 && qq_t.is_finite() {
                *k * (qq_t / qq)
            } else {
                *k
            }
        };
        let (dk, dphi, dq) =
            normalize_outer_step_inplace(phi, q, phi_work, q_work, *k, k_next)?;
        if let (Some(p), Some(t0)) = (prof, t_fiss) {
            p.fission_norm_ns = p
                .fission_norm_ns
                .saturating_add(NemCycleTimings::elapsed_ns(t0));
            p.cycles += 1;
        }
        *outer_rel = dq.max(dphi);
        *k_prev = *k;
        *k = k_next;
        *total_outer += 1;
        let _ = cycle;
        Ok((dk, dphi, dq))
    }

    /// Drives the 1G-`CMFD`-accelerated `NLI` outer loop with adaptive `D_hat` cadence, `C28`
    /// damping ladder, selective active-group tail refinement bursts, and fail-fast freeze checks.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "1G-CMFD accelerated NLI outer loop interleaved with D_hat updates"
    )]
    fn run_nli_cmfd_loop(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        cmfd: &mut Nem1gCmfdAccel,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        mut offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;
        let mut damp_level = 0_u8;
        let mut prev_dq = f64::INFINITY;
        let max_cycles = self.config.max_outer.saturating_sub(*total_outer).max(1);
        let total = nem_op.total_dof();
        let mut rhs_work = vec![0.0_f64; total];
        let mut phi_work = vec![0.0_f64; total];
        let mut q_work = vec![0.0_f64; total];
        let mut fiss_rate = vec![0.0_f64; mesh.num_cells()];
        let mut timings = NemCycleTimings::from_env();
        let ng = xs.n_groups;
        let all_compact = nem_op.compact_within.len() == ng
            && nem_op.compact_within.iter().all(Option::is_some);
        let fvm_compact: Vec<Option<CompactNemBsr>> = if all_compact {
            nem_op.compact_within.clone()
        } else {
            Vec::new()
        };
        let compact_off_slots = if all_compact {
            fvm_compact
                .first()
                .and_then(Option::as_ref)
                .and_then(|c| c.build_face_off_slots(mesh.faces()))
        } else {
            None
        };
        let sync_full_within = |nem_op: &mut NodalOperator| {
            if compact_off_slots.is_some() {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter())
                    .for_each(|(dst_g, cmp_opt)| {
                        if let (WithinGroupOperator::Sp3(bsr), Some(cmp)) =
                            (dst_g, cmp_opt.as_ref())
                        {
                            cmp.write_back_to_bsr(bsr);
                        }
                    });
            }
        };

        let mut last_max_ref = 1.0e-30_f64;
        let mut last_group_err = vec![f64::INFINITY; ng];
        let mut ran_burst = false;

        for cycle in 0..max_cycles {
            let cmfd_omega = damping_omega(damp_level);
            let compact_asm = compact_off_slots
                .as_deref()
                .map(|off| (&fvm_compact[..], off));
            // Adaptive D_hat cadence: once initial shape settles (cycle >= 4) and D_hat residual is
            // already well ahead of the outer flux residual, alternate cheap sweep+CMFD cycles with
            // D_hat updates to cut D_hat+assembly work without slowing flux convergence.
            let skip_dhat = dhat_frozen
                || (!ran_burst
                    && cycle >= 4
                    && cycle % 2 == 1
                    && *outer_rel > 1.0e-3
                    && max_d_hat_residual <= 0.5 * *outer_rel
                    && max_d_hat_residual > dhat_gate);
            ran_burst = false;
            let (dk, dphi, dq) = self.run_one_cmfd_nli_cycle(
                mesh,
                xs,
                tol,
                slots,
                topo,
                scat_flat,
                fvm_within,
                compact_asm,
                dhat,
                nem_op,
                cmfd,
                sweep_ws,
                dhat_scratch,
                (&mut rhs_work, &mut phi_work, &mut q_work, &mut fiss_rate),
                (
                    cycle,
                    skip_dhat,
                    cmfd_omega,
                    &mut max_d_hat_residual,
                    &mut nodal_updates,
                ),
                (&mut last_max_ref, &mut last_group_err),
                (phi, q, k, k_prev, outer_rel, total_outer),
                offload.as_deref_mut(),
                timings.as_mut(),
            )?;
            if let Some(p) = timings.as_ref()
                && p.trace
            {
                let w = p.last_worst;
                let n_dirty = last_group_err
                    .iter()
                    .filter(|&&e| e > 0.25 * dhat_gate)
                    .count();
                let t_cum_ns = p.dhat_ns
                    + p.assemble_ns
                    + p.sweep_ns
                    + p.refresh_ns
                    + p.cmfd_ns
                    + p.fission_norm_ns;
                tracing::debug!(
                    cyc = cycle,
                    upd = nodal_updates,
                    skip = usize::from(skip_dhat),
                    k = *k,
                    dk,
                    dphi,
                    dq,
                    dh = max_d_hat_residual,
                    dirty_g = n_dirty,
                    damp = damp_level,
                    w_f = w.f_idx,
                    g = w.g,
                    wf = w.omega_f,
                    t_cum_ms =
                        std::time::Duration::from_nanos(t_cum_ns).as_secs_f64() * 1e3,
                    dhat_cum_ms =
                        std::time::Duration::from_nanos(p.dhat_ns).as_secs_f64() * 1e3,
                    sweep_cum_ms =
                        std::time::Duration::from_nanos(p.sweep_ns).as_secs_f64() * 1e3,
                    "nem-trace"
                );
            }
            // C28 damping ladder: step deeper on a genuine spike (normalized by cmfd_omega so
            // recovering from a damped step cannot self-trigger a 2-cycle ping-pong).
            let dq_eff = dq / cmfd_omega.max(0.1);
            let spiked = cycle >= 1 && dq_eff > 2.5 * prev_dq;
            damp_level = damping_level_next(damp_level, spiked);
            prev_dq = dq_eff;

            let eff_dhat_gate = if dhat_frozen {
                dhat_gate.max(1.0e-6)
            } else {
                dhat_gate
            };
            if (!skip_dhat || dhat_frozen)
                && damping_accepts_convergence(damp_level)
                && max_d_hat_residual <= eff_dhat_gate
                && dk < tol.k_tol
                && dphi < tol.flux_tol
                && dq < tol.fiss_tol
            {
                let res = eigen_residual(nem_op, false, *k, phi)?;
                if res <= tol.fiss_tol.min(tol.k_tol).max(1.0e-12) {
                    sync_full_within(nem_op);
                    if let Some(p) = timings {
                        p.report("converged", *k, max_d_hat_residual);
                    }
                    return Ok(finalize_nodal_solution(
                        nem_op,
                        phi,
                        q,
                        (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                    ));
                }
            }
            // Active-group selective tail refinement: once the global flux shape has settled in a
            // fast down-scatter core and only a small subset of groups lag behind `dhat_gate`,
            // refine those groups cheaply in an inner burst before the next mandatory full-33G cycle.
            if !dhat_frozen
                && !skip_dhat
                && !nem_op.has_upscatter
                && ng >= 8
                && damping_accepts_convergence(damp_level)
                && max_d_hat_residual > dhat_gate
                && *outer_rel <= 5.0e-6
                && nodal_updates + 2 < self.config.max_nodal_iters
            {
                let sel_thresh = 0.25 * dhat_gate;
                let mut active_groups: Vec<usize> = (0..ng)
                    .filter(|&g| last_group_err[g] > sel_thresh)
                    .collect();
                if !active_groups.is_empty() && active_groups.len() <= (ng * 3) / 4 {
                    ran_burst = self.run_selective_dhat_burst(
                        mesh,
                        xs,
                        tol,
                        slots,
                        topo,
                        scat_flat,
                        fvm_within,
                        compact_asm,
                        dhat,
                        nem_op,
                        sweep_ws,
                        dhat_scratch,
                        &mut rhs_work,
                        phi,
                        q,
                        *k,
                        sel_thresh,
                        16,
                        last_max_ref,
                        max_d_hat_residual,
                        &mut last_group_err,
                        &mut active_groups,
                        &mut nodal_updates,
                        timings.as_mut(),
                    )?;
                }
            }
            if (max_d_hat_residual <= dhat_gate && *outer_rel <= dhat_gate.max(1.0e-6))
                || nodal_updates >= self.config.max_nodal_iters
            {
                dhat_frozen = true;
            }
            // Fail fast: once D_hat is frozen above the exit gate, no further cycle can pass it.
            if dhat_frozen && max_d_hat_residual > dhat_gate.max(1.0e-6) {
                break;
            }
            if *total_outer >= self.config.max_outer {
                break;
            }
        }

        let res = eigen_residual(nem_op, false, *k, phi)?;
        if max_d_hat_residual <= dhat_gate.max(1.0e-6)
            && res <= tol.fiss_tol.max(1.0e-11) * 20.0
        {
            sync_full_within(nem_op);
            if let Some(p) = timings {
                p.report("converged_tail", *k, max_d_hat_residual);
            }
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        if let Some(p) = timings {
            p.report("non_converged", *k, max_d_hat_residual);
        }

        Err(NeutronicsError::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

    /// Executes up to `step_budget` unshifted or Wielandt-shifted outer eigenvalue substeps on the
    /// frozen `nem_op`, returning `Some(solution)` if all convergence gates pass.
    #[allow(
        clippy::too_many_arguments,
        reason = "runs Wielandt outer substeps between NLI D_hat updates"
    )]
    fn run_wielandt_substeps(
        &self,
        nem_op: &NodalOperator,
        tol: &EigenTol,
        sweep_ws: &mut NemSweepWorkspace,
        step_budget: usize,
        dhat_stats: (usize, f64),
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
    ) -> Result<Option<NodalEigenSolution>, NeutronicsError> {
        let (nodal_updates, max_d_hat_residual) = dhat_stats;
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let dhat_gate = self.config.d_hat_tol;
        for _sub in 0..step_budget {
            if *total_outer >= self.config.max_outer {
                break;
            }
            let inner_tol = eisenstat_walker_tol(*outer_rel, tol.inner_floor);
            let (k_next, phi_t, q_t) = if *total_outer < self.config.wielandt_warm {
                unshifted_step_ws(nem_op, false, phi, q, inner_tol, sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    false,
                    (*k, *k_prev, inner_tol),
                    (phi, q),
                    sweep_ws,
                )?
            };
            let (pn, qn, dk, dphi, dq) =
                normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
            *outer_rel = dq.max(dphi);
            *k_prev = *k;
            *k = k_next;
            *phi = pn;
            *q = qn;
            *total_outer += 1;

            if max_d_hat_residual <= dhat_gate
                && dk < tol.k_tol
                && dphi < tol.flux_tol
                && dq < tol.fiss_tol
            {
                let res = eigen_residual(nem_op, false, *k, phi)?;
                if res <= tol.fiss_tol.max(1.0e-12) * 10.0 {
                    return Ok(Some(finalize_nodal_solution(
                        nem_op,
                        phi,
                        q,
                        (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                    )));
                }
            }
        }
        Ok(None)
    }

    /// Drives the unaccelerated Wielandt `NLI` outer loop alternating full `D_hat` updates with
    /// `nodal_update_every` outer eigenvalue substeps until convergence or freeze.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal NLI fixed-point loop mutating D_hat, within-group operators, and outer state"
    )]
    fn run_nli_wielandt_loop(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;

        for _nodal_iter in 0..self.config.max_nodal_iters {
            if !dhat_frozen {
                let (dh_res, _, _, _) = perform_dhat_update(
                    &dhat_update_config(&self.config, max_d_hat_residual),
                    mesh,
                    xs,
                    topo,
                    scat_flat,
                    phi,
                    *k,
                    None,
                    None,
                    0.0,
                    dhat,
                    dhat_scratch,
                    None,
                )?;
                max_d_hat_residual = dh_res;
                nodal_updates += 1;
                let dhat_ro: &DhatState = dhat;
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        assemble_nem_group_from_fvm_into(
                            fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                        )
                    })?;
            }

            let step_budget = if dhat_frozen {
                self.config.max_outer.saturating_sub(*total_outer)
            } else {
                self.config.nodal_update_every.max(1)
            };
            if let Some(sol) = self.run_wielandt_substeps(
                nem_op,
                tol,
                sweep_ws,
                step_budget,
                (nodal_updates, max_d_hat_residual),
                (phi, q, k, k_prev, outer_rel, total_outer),
            )? {
                return Ok(sol);
            }
            if max_d_hat_residual <= dhat_gate && *outer_rel <= dhat_gate.max(1.0e-6) {
                dhat_frozen = true;
            }
            if *total_outer >= self.config.max_outer {
                break;
            }
        }

        let res = eigen_residual(nem_op, false, *k, phi)?;
        if max_d_hat_residual <= dhat_gate.max(1.0e-6)
            && res <= tol.fiss_tol.max(1.0e-11) * 20.0
        {
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        Err(NeutronicsError::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

    /// Solves the exact algebraic discrete adjoint eigenvalue problem `(M^{NEM})^T Phi^dagger = (1/k^dagger) F^T Phi^dagger`
    /// using the converged `D_hat` coupling stored inside `nem_op`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if adjoint iterations fail to converge or `k_adj` mismatches `keff_fwd`.
    pub fn solve_adjoint(
        &self,
        nem_op: &NodalOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        let sol = self.solve_frozen_eigen(nem_op, true, None, tol)?;
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if let Some(kf) = keff_fwd
            && (sol.keff - kf).abs() >= k_gate
        {
            return Err(NeutronicsError::NonConverged(format!(
                "nodal adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
                sol.keff
            )));
        }
        Ok(sol)
    }

    /// Converges the forward eigenpair `M^{NEM} Phi = (1/k) F Phi` of the frozen operator `nem_op`
    /// (no further `D_hat` updates) to the same tight tolerances as [`Self::solve_adjoint`],
    /// starting from `guess` (typically the NLI solution). The NLI loop stops at the caller's
    /// `k_tol`, so comparing its `k` with the adjoint `k` below that tolerance measures the NLI
    /// stopping point, not the adjoint: compare the adjoint against this instead.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the iterations fail to converge.
    pub fn solve_frozen_forward(
        &self,
        nem_op: &NodalOperator,
        guess: Option<(&FluxVec, f64)>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_frozen_eigen(nem_op, false, guess, tol)
    }

    /// Forward or adjoint Wielandt power iteration on a frozen nodal operator at
    /// `k_tol <= 1e-12`, `fiss_tol <= 1e-11`.
    fn solve_frozen_eigen(
        &self,
        nem_op: &NodalOperator,
        adjoint: bool,
        guess: Option<(&FluxVec, f64)>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-12),
            flux_tol: tol.flux_tol.min(1.0e-10),
            fiss_tol: tol.fiss_tol.min(1.0e-11),
            inner_floor: tol.inner_floor.min(1.0e-13),
        };
        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(nem_op, adjoint, guess)?;
        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());

        for iter in 0..self.config.max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, eff_tol.inner_floor);
            let (k_next, phi_t, q_t) = if iter < self.config.wielandt_warm {
                unshifted_step_ws(nem_op, adjoint, &phi, &q, inner_tol, &mut sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    adjoint,
                    (k, k_prev, inner_tol),
                    (&phi, &q),
                    &mut sweep_ws,
                )?
            };
            let (pn, qn, dk, dphi, dq) =
                normalize_outer_step(&phi, &q, &phi_t, &q_t, k, k_next)?;
            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            phi = pn;
            q = qn;

            if dk < eff_tol.k_tol && dphi < eff_tol.flux_tol && dq < eff_tol.fiss_tol {
                let res = eigen_residual(nem_op, adjoint, k, &phi)?;
                if res <= eff_tol.fiss_tol.max(1.0e-12) * 10.0 {
                    canonicalize_sign(nem_op, &mut phi, &mut q);
                    return Ok(EigenSolution {
                        keff: k,
                        flux: FluxVec(phi),
                        outer_iters: iter + 1,
                        residual: res,
                    });
                }
            }
        }
        let which = if adjoint { "adjoint" } else { "frozen forward" };
        Err(NeutronicsError::NonConverged(format!(
            "nodal {which} solver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    /// Validates solver config bounds, `EigenTol`, `MacroXsField` dimensions, and rejects
    /// unsupported `BoundaryCond::MmsFlux` boundary faces.
    fn validate_inputs(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<(), NeutronicsError> {
        validate_eigen_tol(tol)?;
        if !self.config.d_hat_damping.is_finite()
            || self.config.d_hat_damping <= 0.0
            || self.config.d_hat_damping > 1.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_damping {} (must be in (0, 1])",
                self.config.d_hat_damping
            )));
        }
        if !self.config.d_hat_max_ratio.is_finite() || self.config.d_hat_max_ratio <= 0.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_max_ratio {}",
                self.config.d_hat_max_ratio
            )));
        }
        if !self.config.d_hat_tol.is_finite() || self.config.d_hat_tol <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_tol {}",
                self.config.d_hat_tol
            )));
        }
        if self.config.max_nodal_iters == 0 {
            return Err(NeutronicsError::InvalidInput(
                "max_nodal_iters must be >= 1".to_string(),
            ));
        }
        if mesh.num_cells() == 0 || xs.n_groups == 0 || xs.n_cells != mesh.num_cells() {
            return Err(NeutronicsError::InvalidInput(
                "mesh and MacroXsField cell/group count mismatch".to_string(),
            ));
        }
        if mesh
            .faces()
            .iter()
            .any(|f| matches!(f.kind, FaceKind::Boundary(BoundaryCond::MmsFlux(_))))
        {
            return Err(NeutronicsError::InvalidInput(
                "TrigonalNemSolver does not accept BoundaryCond::MmsFlux faces"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Performs one matrix-free Wielandt-shifted inverse iteration solving
    /// `(M - (1/k_s) F) phi_t = (1/k - 1/k_s) F phi` via restarted `GMRES(m)`, falling back to an
    /// unshifted step if the shift fails to converge.
    fn wielandt_shifted_step(
        &self,
        op: &NodalOperator,
        adjoint: bool,
        k_cfg: (f64, f64, f64),
        pq: (&[f64], &[f64]),
        sweep_ws: &mut NemSweepWorkspace,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), NeutronicsError> {
        let (k, k_prev, inner_tol) = k_cfg;
        let (phi, q) = pq;
        let n = op.total_dof();
        let mut k_s = wielandt_shift_f64(
            k,
            k_prev,
            self.config.wielandt_delta_min,
            self.config.wielandt_cs,
        )?;
        for attempt in 0..8 {
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            let rhs: Vec<f64> = q.iter().map(|&qi| (inv_k - inv_ks) * qi).collect();
            let apply_shifted = |v: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
                let mut mv = if adjoint {
                    op.apply_m_transpose(v)?
                } else {
                    op.apply_m(v)?
                };
                let fv = if adjoint {
                    op.apply_f_transpose(v)?
                } else {
                    op.apply_f(v)?
                };
                for (o, &f) in mv.iter_mut().zip(&fv) {
                    *o -= inv_ks * f;
                }
                Ok(mv)
            };
            let apply_prec = |r: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
                let inner_p = if attempt == 0 {
                    (0.5 * inner_tol.sqrt()).clamp(1.0e-3, 1.0e-2)
                } else {
                    (inner_tol * 0.1).clamp(1.0e-13, 1.0e-5)
                };
                let mut out = vec![0.0_f64; n];
                op.solve_group_sweep_into(adjoint, r, inner_p, None, sweep_ws, &mut out)?;
                Ok(out)
            };
            match gmres_matrix_free(
                n,
                apply_shifted,
                apply_prec,
                &rhs,
                Some(phi),
                self.config.gmres_restart,
                inner_tol,
                8,
            ) {
                Ok((phi_t, _)) => {
                    let q_t = if adjoint {
                        op.apply_f_transpose(&phi_t)?
                    } else {
                        op.apply_f(&phi_t)?
                    };
                    let qq = dot(q, q);
                    let qq_t = dot(q, &q_t);
                    if qq_t > 0.0 && qq_t.is_finite() {
                        let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                        if inv_k_new > 0.0 && inv_k_new.is_finite() {
                            return Ok((1.0 / inv_k_new, phi_t, q_t));
                        }
                    }
                }
                Err(NeutronicsError::NonConverged(_)) => {}
                Err(e) => return Err(e),
            }
            k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
        }
        unshifted_step_ws(op, adjoint, phi, q, inner_tol, sweep_ws)
    }
}

/// Validates that every tolerance in `EigenTol` is strictly positive and finite.
fn validate_eigen_tol(tol: &EigenTol) -> Result<(), NeutronicsError> {
    if !tol.k_tol.is_finite()
        || tol.k_tol <= 0.0
        || !tol.flux_tol.is_finite()
        || tol.flux_tol <= 0.0
        || !tol.fiss_tol.is_finite()
        || tol.fiss_tol <= 0.0
        || !tol.inner_floor.is_finite()
        || tol.inner_floor <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid EigenTol: {tol:?}"
        )));
    }
    Ok(())
}

/// Validates per-cell scattering CSRs and returns `(has_upscatter, first_upscatter_dst_group)`.
fn detect_upscatter_range(xs: &MacroXsField) -> Result<(bool, usize), NeutronicsError> {
    let ng = xs.n_groups;
    let mut has = false;
    let mut first_g = ng;
    for (i, s0) in xs.sig_s0_cells.iter().enumerate() {
        s0.validate("MacroXsField sig_s0")?;
        if u32_to_usize(s0.n_rows) != ng || u32_to_usize(s0.n_cols) != ng {
            return Err(NeutronicsError::InvalidInput(format!(
                "cell {i} sig_s0 CSR dimensions != {ng}x{ng}"
            )));
        }
        for dst in 0..ng {
            let (rs, re) = csr_row_range(&s0.indptr, dst);
            for k in rs..re {
                if u32_to_usize(s0.indices[k]) > dst && s0.values[k] != 0.0 {
                    has = true;
                    first_g = first_g.min(dst);
                }
            }
        }
    }
    Ok((has, first_g))
}

// - types section                                                                    - //

/// Outer iteration state `(phi, q, k, k_prev, outer_rel)` (or `(phi_next, q_next, dk, dphi, dq)`
/// after normalization).
type OuterStateTuple = (Vec<f64>, Vec<f64>, f64, f64, f64);

// - functions section                                                                - //

/// Initializes normalized `(phi, q, k, k_prev, outer_rel)` from an optional finite `guess` or a
/// uniform flat flux, rejecting non-fissile cores with zero fission source.
fn init_nodal_state(
    op: &NodalOperator,
    adjoint: bool,
    guess: Option<(&FluxVec, f64)>,
) -> Result<OuterStateTuple, NeutronicsError> {
    let n = op.total_dof();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        let mut phi = phi0.0.clone();
        let mut q = if adjoint {
            op.apply_f_transpose(&phi)?
        } else {
            op.apply_f(&phi)?
        };
        let q_norm = dot(&q, &q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut phi {
                *v /= q_norm;
            }
            for v in &mut q {
                *v /= q_norm;
            }
            return Ok((phi, q, k0, k0, 1.0e-2));
        }
    }
    let mut phi = vec![0.0_f64; n];
    let dof_g = op.dof_per_group();
    for g in 0..op.n_groups {
        let g_off = g * dof_g;
        for i in 0..op.n_cells {
            match op.mode {
                TransportMode::TransportSp3 => phi[g_off + 2 * i] = 1.0,
                TransportMode::DiffusionP1 => phi[g_off + i] = 1.0,
            }
        }
    }
    let mut q = if adjoint {
        op.apply_f_transpose(&phi)?
    } else {
        op.apply_f(&phi)?
    };
    let q_norm = dot(&q, &q).sqrt();
    if q_norm <= 1.0e-30 || !q_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "initial fission source is zero (non-fissile core)".to_string(),
        ));
    }
    for v in &mut phi {
        *v /= q_norm;
    }
    for v in &mut q {
        *v /= q_norm;
    }
    Ok((phi, q, 1.0, 1.0, 1.0))
}

/// Performs one unshifted power iteration `M phi_t = q` (or transpose) and returns the Rayleigh
/// quotient eigenvalue estimate `(k_next, phi_t, q_t)`.
fn unshifted_step_ws(
    op: &NodalOperator,
    adjoint: bool,
    phi: &[f64],
    q: &[f64],
    inner_tol: f64,
    sweep_ws: &mut NemSweepWorkspace,
) -> Result<(f64, Vec<f64>, Vec<f64>), NeutronicsError> {
    let mut phi_t = vec![0.0_f64; op.total_dof()];
    op.solve_group_sweep_into(adjoint, q, inner_tol, Some(phi), sweep_ws, &mut phi_t)?;
    let q_t = if adjoint {
        op.apply_f_transpose(&phi_t)?
    } else {
        op.apply_f(&phi_t)?
    };
    let qq = dot(q, q);
    let qq_t = dot(q, &q_t);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "non-positive Rayleigh inner product in nodal unshifted step".to_string(),
        ));
    }
    Ok((qq_t / qq, phi_t, q_t))
}

/// Zero-allocation parallel in-place outer normalization (`phi <- phi_t / ||q_t||_2`,
/// `q <- q_t / ||q_t||_2`) with deterministic 4-slab reductions.
fn normalize_outer_step_inplace(
    phi: &mut [f64],
    q: &mut [f64],
    phi_t: &[f64],
    q_t: &[f64],
    k: f64,
    k_next: f64,
) -> Result<(f64, f64, f64), NeutronicsError> {
    let qt_norm = par_dot(q_t, q_t).sqrt();
    if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source norm collapsed in nodal iteration".to_string(),
        ));
    }
    let inv_norm = 1.0 / qt_norm;
    let n = phi.len();
    let (phi_max, dphi_max, dq_sq) = if n < 65_536 {
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut dqs = 0.0_f64;
        for i in 0..n {
            let pn = phi_t[i] * inv_norm;
            let qn = q_t[i] * inv_norm;
            pm = pm.max(pn.abs());
            dm = dm.max((pn - phi[i]).abs());
            let dq = qn - q[i];
            dqs += dq * dq;
            phi[i] = pn;
            q[i] = qn;
        }
        (pm, dm, dqs)
    } else {
        const SLABS: usize = 4;
        let chunk = n.div_ceil(SLABS);
        let n_slabs = n.div_ceil(chunk);
        let mut part = [(0.0_f64, 0.0_f64, 0.0_f64); SLABS];
        part[..n_slabs]
            .par_iter_mut()
            .zip(phi.par_chunks_mut(chunk))
            .zip(q.par_chunks_mut(chunk))
            .zip(phi_t.par_chunks(chunk))
            .zip(q_t.par_chunks(chunk))
            .for_each(|((((out, p_c), q_c), pt_c), qt_c)| {
                let mut pm = 0.0_f64;
                let mut dm = 0.0_f64;
                let mut dqs = 0.0_f64;
                for i in 0..p_c.len() {
                    let pn = pt_c[i] * inv_norm;
                    let qn = qt_c[i] * inv_norm;
                    pm = pm.max(pn.abs());
                    dm = dm.max((pn - p_c[i]).abs());
                    let dq = qn - q_c[i];
                    dqs += dq * dq;
                    p_c[i] = pn;
                    q_c[i] = qn;
                }
                *out = (pm, dm, dqs);
            });
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut dqs = 0.0_f64;
        for &(lpm, ldm, ldqs) in &part[..n_slabs] {
            pm = pm.max(lpm);
            dm = dm.max(ldm);
            dqs += ldqs;
        }
        (pm, dm, dqs)
    };
    let dk = (k_next - k).abs();
    Ok((dk, dphi_max / phi_max.max(1.0e-30), dq_sq.sqrt()))
}

/// Allocating variant of `normalize_outer_step_inplace` returning `(phi_next, q_next, dk, dphi, dq)`.
fn normalize_outer_step(
    phi: &[f64],
    q: &[f64],
    phi_t: &[f64],
    q_t: &[f64],
    k: f64,
    k_next: f64,
) -> Result<OuterStateTuple, NeutronicsError> {
    let qt_norm = par_dot(q_t, q_t).sqrt();
    if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source norm collapsed in nodal iteration".to_string(),
        ));
    }
    let phi_next: Vec<f64> = phi_t.iter().map(|&v| v / qt_norm).collect();
    let q_next: Vec<f64> = q_t.iter().map(|&v| v / qt_norm).collect();
    let dk = (k_next - k).abs();
    let phi_max = phi_next
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let dphi = phi_next
        .iter()
        .zip(phi)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / phi_max;
    let dq = q_next
        .iter()
        .zip(q)
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    Ok((phi_next, q_next, dk, dphi, dq))
}

/// Computes the normalized eigenvalue residual `||M Phi - (1/k) F Phi||_2 / ||F Phi||_2`
/// (or its discrete transpose when `adjoint = true`).
fn eigen_residual(
    op: &NodalOperator,
    adjoint: bool,
    keff: f64,
    phi: &[f64],
) -> Result<f64, NeutronicsError> {
    let m_phi = if adjoint {
        op.apply_m_transpose(phi)?
    } else {
        op.apply_m(phi)?
    };
    let f_phi = if adjoint {
        op.apply_f_transpose(phi)?
    } else {
        op.apply_f(phi)?
    };
    let f_norm = dot(&f_phi, &f_phi).sqrt();
    if f_norm <= 1.0e-30 {
        return Err(NeutronicsError::NonConverged(
            "nodal fission source vanished".to_string(),
        ));
    }
    let inv_k = 1.0 / keff;
    let res_sq: f64 = m_phi
        .iter()
        .zip(&f_phi)
        .map(|(mi, fi)| (mi - inv_k * fi).powi(2))
        .sum();
    Ok(res_sq.sqrt() / f_norm)
}

/// Canonicalizes eigenvector sign and packages the converged fields into [`NodalEigenSolution`].
fn finalize_nodal_solution(
    nem_op: &NodalOperator,
    phi: &mut [f64],
    q: &mut [f64],
    stats: (f64, usize, usize, f64, f64),
) -> NodalEigenSolution {
    let (keff, outer_iters, nodal_updates, max_d_hat_residual, residual) = stats;
    canonicalize_sign(nem_op, phi, q);
    NodalEigenSolution {
        keff,
        flux: FluxVec(phi.to_vec()),
        outer_iters,
        nodal_updates,
        max_d_hat_residual,
        residual,
        nem_operator: nem_op.clone(),
    }
}

/// Flips `(phi, q)` together if the largest-magnitude physical scalar flux `phi_0` is negative.
fn canonicalize_sign(op: &NodalOperator, phi: &mut [f64], q: &mut [f64]) {
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..op.n_groups {
        for i in 0..op.n_cells {
            let s = op.scalar_flux_at(phi, g, i);
            if s.abs() > best_abs {
                best_abs = s.abs();
                best_val = s;
            }
        }
    }
    if best_val < 0.0 {
        for v in phi.iter_mut() {
            *v = -*v;
        }
        for v in q.iter_mut() {
            *v = -*v;
        }
    }
}

// === Bilinear Flux-Weighted Rod-Cusping Macro-XS Blending ===

/// Extracts physical scalar flux `phi_0` in `[g * nc + cell]` layout from either a `P1`
/// (`nc * ng`) or `SP3` (`2 * nc * ng`) [`FluxVec`].
fn extract_scalar_flux(
    flux: &FluxVec,
    nc: usize,
    ng: usize,
) -> Result<Vec<f64>, NeutronicsError> {
    if flux.0.len() == nc * ng {
        Ok(flux.0.clone())
    } else if flux.0.len() == 2 * nc * ng {
        let mut out = Vec::with_capacity(nc * ng);
        for g in 0..ng {
            let g_off = g * 2 * nc;
            for i in 0..nc {
                out.push(flux.0[g_off + 2 * i] - 2.0 * flux.0[g_off + 2 * i + 1]);
            }
        }
        Ok(out)
    } else {
        Err(NeutronicsError::InvalidInput(format!(
            "reference flux length {} mismatches nc*ng ({}) or 2*nc*ng ({})",
            flux.0.len(),
            nc * ng,
            2 * nc * ng
        )))
    }
}

/// Returns `(dz_cm, bottom_cell, top_cell)` for `cell` from axial faces (`|n_z| > 0.9`),
/// defaulting `dz` to `10.0 cm` when `mesh` is `None` or lacks axial faces.
fn find_axial_neighbors_and_dz(
    mesh: Option<&dyn GeometryEngine>,
    cell: usize,
) -> (f64, Option<usize>, Option<usize>) {
    let Some(m) = mesh else {
        return (10.0_f64, None, None);
    };
    let centroids = m.cell_centroids();
    let cz = centroids[cell][2];
    let mut bot = None;
    let mut top = None;
    let mut d_sum = 0.0_f64;
    let mut d_cnt = 0_usize;
    for f in m.faces() {
        if f.area_cm2 == 0.0 {
            continue;
        }
        let involves_cell = f.owner == cell
            || matches!(f.kind, FaceKind::Interior { neighbor, .. } if neighbor == cell);
        if !involves_cell {
            continue;
        }
        let n = unit_normal(centroids[cell], f.center_cm);
        if n[2].abs() <= 0.9 {
            continue;
        }
        let d_self = if f.owner == cell {
            f.d_owner_cm
        } else if let FaceKind::Interior { d_neighbor_cm, .. } = f.kind {
            d_neighbor_cm
        } else {
            continue;
        };
        d_sum += d_self;
        d_cnt += 1;
        if let FaceKind::Interior { neighbor, .. } = f.kind {
            let other = if f.owner == cell { neighbor } else { f.owner };
            if centroids[other][2] < cz {
                bot = Some(other);
            } else {
                top = Some(other);
            }
        }
    }
    let dz = if d_cnt > 0 {
        2.0 * d_sum / usize_to_f64(d_cnt)
    } else {
        10.0
    };
    (dz, bot, top)
}

// - structures section                                                               - //

/// Preallocated tridiagonal matrix and Thomas-algorithm scratch buffers for 1D subcell solves.
struct SubcellTdmaWork {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    cp: Vec<f64>,
    dp: Vec<f64>,
}

impl SubcellTdmaWork {
    // constructors
    /// Allocates zero-initialized tridiagonal buffers of length `n_sub`.
    fn new(n_sub: usize) -> Self {
        Self {
            a: vec![0.0_f64; n_sub],
            b: vec![0.0_f64; n_sub],
            c: vec![0.0_f64; n_sub],
            d: vec![0.0_f64; n_sub],
            x: vec![0.0_f64; n_sub],
            cp: vec![0.0_f64; n_sub],
            dp: vec![0.0_f64; n_sub],
        }
    }
}

// - functions section                                                                - //

/// Populates the `2 * n_half`-subcell harmonic-averaged 1D axial diffusion stencil across
/// unrodded (lower) and rodded (upper) halves, returning boundary conductances `(tau_l, tau_r)`.
#[allow(
    clippy::too_many_arguments,
    reason = "fills 16-subcell tridiagonal stencil for forward and adjoint 1D TDMA rod-tip solves"
)]
fn fill_subcell_tridiag_stencil(
    du: f64,
    dr: f64,
    sru: f64,
    srr: f64,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    w: &mut SubcellTdmaWork,
) -> (f64, f64) {
    let n_sub = 2 * n_half;
    let mut tau_l_bnd = 0.0_f64;
    let mut tau_r_bnd = 0.0_f64;
    for k in 0..n_sub {
        let is_r = k >= n_half;
        let hk = if is_r { hz_r } else { hz_u };
        let dk = if is_r { dr } else { du };
        let srk = if is_r { srr } else { sru };
        let tau_l = if k == 0 {
            tau_l_bnd = 2.0 * du / hz_u;
            tau_l_bnd
        } else {
            let d_prev = if k > n_half { dr } else { du };
            let h_prev = if k > n_half { hz_r } else { hz_u };
            1.0 / (0.5 * h_prev / d_prev + 0.5 * hk / dk)
        };
        let tau_r = if k + 1 == n_sub {
            tau_r_bnd = 2.0 * dr / hz_r;
            tau_r_bnd
        } else {
            let d_next = if k + 1 >= n_half { dr } else { du };
            let h_next = if k + 1 >= n_half { hz_r } else { hz_u };
            1.0 / (0.5 * hk / dk + 0.5 * h_next / d_next)
        };
        w.a[k] = if k == 0 { 0.0 } else { -tau_l };
        w.c[k] = if k + 1 == n_sub { 0.0 } else { -tau_r };
        w.b[k] = srk * hk + tau_l + tau_r;
    }
    (tau_l_bnd, tau_r_bnd)
}

/// Solves the 1D forward down-scatter multi-group problem across the `2 * n_half` axial subcells
/// of a partially rodded node using Dirichlet boundary fluxes from axial neighbors.
#[allow(
    clippy::too_many_arguments,
    reason = "1D forward 16-subcell TDMA sweep for partially rodded tip cell"
)]
fn subcell_forward_sweep(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    bot_top: (Option<usize>, Option<usize>),
    phi_fwd: &[f64],
    nc: usize,
    w: &mut SubcellTdmaWork,
) -> Result<Vec<f64>, NeutronicsError> {
    let n_sub = 2 * n_half;
    let ng = xs_u.n_groups;
    let (bot_cell, top_cell) = bot_top;
    let s0_u = &xs_u.sig_s0_cells[cell];
    let s0_r = &xs_r.sig_s0_cells[cell];
    let mut fwd_sub = vec![0.0_f64; ng * n_sub];

    for g in 0..ng {
        let idx = cell * ng + g;
        let sru = (xs_u.sig_t[idx] - s0_u.diag_entry(g)).max(0.0);
        let srr = (xs_r.sig_t[idx] - s0_r.diag_entry(g)).max(0.0);
        let (tl_bnd, tr_bnd) = fill_subcell_tridiag_stencil(
            xs_u.d0[idx],
            xs_r.d0[idx],
            sru,
            srr,
            hz_u,
            hz_r,
            n_half,
            w,
        );
        let phi_ref = phi_fwd[g * nc + cell].abs().max(1.0e-30);
        let phi_bot =
            bot_cell.map_or(phi_ref, |bc| phi_fwd[g * nc + bc].abs().max(1.0e-30));
        let phi_top =
            top_cell.map_or(phi_ref, |tc| phi_fwd[g * nc + tc].abs().max(1.0e-30));
        let (rs_u, re_u) = csr_row_range(&s0_u.indptr, g);
        let (rs_r, re_r) = csr_row_range(&s0_r.indptr, g);

        for k in 0..n_sub {
            let is_r = k >= n_half;
            let hk = if is_r { hz_r } else { hz_u };
            let (rs, re, s0) = if is_r {
                (rs_r, re_r, s0_r)
            } else {
                (rs_u, re_u, s0_u)
            };
            let mut src = 0.0_f64;
            for p in rs..re {
                let sg = u32_to_usize(s0.indices[p]);
                if sg < g {
                    src += s0.values[p] * fwd_sub[sg * n_sub + k];
                }
            }
            let chi_g = if is_r { xs_r.chi[idx] } else { xs_u.chi[idx] };
            if chi_g != 0.0 {
                let fiss: f64 = (0..ng)
                    .map(|gs| {
                        let nsf = if is_r {
                            xs_r.nu_sig_f[cell * ng + gs]
                        } else {
                            xs_u.nu_sig_f[cell * ng + gs]
                        };
                        nsf * phi_fwd[gs * nc + cell].abs()
                    })
                    .sum();
                src += chi_g * fiss;
            }
            w.d[k] = src * hk
                + if k == 0 { tl_bnd * phi_bot } else { 0.0 }
                + if k + 1 == n_sub {
                    tr_bnd * phi_top
                } else {
                    0.0
                };
        }
        solve_tdma_f64(&w.a, &w.b, &w.c, &w.d, &mut w.x, &mut w.cp, &mut w.dp)?;
        fwd_sub[g * n_sub..(g + 1) * n_sub].copy_from_slice(&w.x);
    }
    Ok(fwd_sub)
}

/// Solves the 1D reverse-group adjoint problem across the `2 * n_half` axial subcells of a
/// partially rodded node using Dirichlet adjoint boundary values from axial neighbors.
#[allow(
    clippy::too_many_arguments,
    reason = "1D adjoint 16-subcell TDMA sweep for partially rodded tip cell"
)]
fn subcell_adjoint_sweep(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    hz_u: f64,
    hz_r: f64,
    n_half: usize,
    bot_top: (Option<usize>, Option<usize>),
    phi_adj: &[f64],
    nc: usize,
    w: &mut SubcellTdmaWork,
) -> Result<Vec<f64>, NeutronicsError> {
    let n_sub = 2 * n_half;
    let ng = xs_u.n_groups;
    let (bot_cell, top_cell) = bot_top;
    let s0_u = &xs_u.sig_s0_cells[cell];
    let s0_r = &xs_r.sig_s0_cells[cell];
    let mut adj_sub = vec![0.0_f64; ng * n_sub];

    for step in 0..ng {
        let g = reverse_group_index(ng, step);
        let idx = cell * ng + g;
        let sru = (xs_u.sig_t[idx] - s0_u.diag_entry(g)).max(0.0);
        let srr = (xs_r.sig_t[idx] - s0_r.diag_entry(g)).max(0.0);
        let (tl_bnd, tr_bnd) = fill_subcell_tridiag_stencil(
            xs_u.d0[idx],
            xs_r.d0[idx],
            sru,
            srr,
            hz_u,
            hz_r,
            n_half,
            w,
        );
        let adj_ref = phi_adj[g * nc + cell].abs().max(1.0e-30);
        let adj_bot =
            bot_cell.map_or(adj_ref, |bc| phi_adj[g * nc + bc].abs().max(1.0e-30));
        let adj_top =
            top_cell.map_or(adj_ref, |tc| phi_adj[g * nc + tc].abs().max(1.0e-30));

        for k in 0..n_sub {
            let is_r = k >= n_half;
            let hk = if is_r { hz_r } else { hz_u };
            let s0 = if is_r { s0_r } else { s0_u };
            let mut src = 0.0_f64;
            for gd in (g + 1)..ng {
                let (rs, re) = csr_row_range(&s0.indptr, gd);
                for p in rs..re {
                    if u32_to_usize(s0.indices[p]) == g {
                        src += s0.values[p] * adj_sub[gd * n_sub + k];
                    }
                }
            }
            let nsf_g = if is_r {
                xs_r.nu_sig_f[idx]
            } else {
                xs_u.nu_sig_f[idx]
            };
            if nsf_g != 0.0 {
                let adj_f: f64 = (0..ng)
                    .map(|gd| {
                        let cg = if is_r {
                            xs_r.chi[cell * ng + gd]
                        } else {
                            xs_u.chi[cell * ng + gd]
                        };
                        cg * phi_adj[gd * nc + cell].abs()
                    })
                    .sum();
                src += nsf_g * adj_f;
            }
            w.d[k] = src * hk
                + if k == 0 { tl_bnd * adj_bot } else { 0.0 }
                + if k + 1 == n_sub {
                    tr_bnd * adj_top
                } else {
                    0.0
                };
        }
        solve_tdma_f64(&w.a, &w.b, &w.c, &w.d, &mut w.x, &mut w.cp, &mut w.dp)?;
        adj_sub[g * n_sub..(g + 1) * n_sub].copy_from_slice(&w.x);
    }
    Ok(adj_sub)
}

/// Computes per-group diagonal (`w_diag`) and group-pair scattering (`w_scat`) bilinear blending
/// weights in `[0, 1]` via a 16-subcell (`N_HALF = 8`) 1D forward/adjoint `TDMA` solve.
#[allow(
    clippy::too_many_arguments,
    reason = "1D adaptive 16-subcell forward-adjoint TDMA solve inside a partially rodded node"
)]
fn subcell_bilinear_weights(
    xs_u: &MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    eta: f64,
    dz: f64,
    bot_top: (Option<usize>, Option<usize>),
    phi_fwd: &[f64],
    phi_adj: &[f64],
    nc: usize,
) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
    const N_HALF: usize = 8;
    let hz_u = ((1.0 - eta) * dz) / usize_to_f64(N_HALF);
    let hz_r = (eta * dz) / usize_to_f64(N_HALF);
    let mut w = SubcellTdmaWork::new(2 * N_HALF);
    let fwd_sub = subcell_forward_sweep(
        xs_u, xs_r, cell, hz_u, hz_r, N_HALF, bot_top, phi_fwd, nc, &mut w,
    )?;
    let adj_sub = subcell_adjoint_sweep(
        xs_u, xs_r, cell, hz_u, hz_r, N_HALF, bot_top, phi_adj, nc, &mut w,
    )?;
    Ok(integrate_subcell_bilinear_weights(
        xs_u.n_groups,
        N_HALF,
        hz_u,
        hz_r,
        eta,
        &fwd_sub,
        &adj_sub,
    ))
}

/// Integrates `|phi_fwd(g_src) * phi_adj(g_dst)| * dz_k` over rodded vs total subcells to form
/// `(w_diag[g], w_scat[g_dst * ng + g_src])`, falling back to volume fraction `eta` if degenerate.
fn integrate_subcell_bilinear_weights(
    ng: usize,
    n_half: usize,
    hz_u: f64,
    hz_r: f64,
    eta: f64,
    fwd_sub: &[f64],
    adj_sub: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_sub = 2 * n_half;
    let mut w_diag = vec![eta; ng];
    let mut w_scat = vec![eta; ng * ng];
    for g_dst in 0..ng {
        for g_src in 0..ng {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for k in 0..n_sub {
                let is_r = k >= n_half;
                let hk = if is_r { hz_r } else { hz_u };
                let term = hk
                    * fwd_sub[g_src * n_sub + k].abs()
                    * adj_sub[g_dst * n_sub + k].abs();
                den += term;
                if is_r {
                    num += term;
                }
            }
            let w = if den > 1.0e-30 {
                (num / den).clamp(0.0, 1.0)
            } else {
                eta
            };
            w_scat[g_dst * ng + g_src] = w;
            if g_dst == g_src {
                w_diag[g_dst] = w;
            }
        }
    }
    (w_diag, w_scat)
}

/// Merges unrodded and rodded isotropic scattering CSR matrices for one cell using per-entry
/// weights `w_scat[dst * ng + src]`, keeping diagonal and nonzero off-diagonal entries sorted.
fn blend_scatter_csr(
    s_u: &CsrMatrixF64,
    s_r: &CsrMatrixF64,
    ng: usize,
    w_scat: &[f64],
) -> Result<CsrMatrixF64, NeutronicsError> {
    let mut row_map: HashMap<usize, f64> = HashMap::new();
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);

    for dst in 0..ng {
        row_map.clear();
        let (rsu, reu) = csr_row_range(&s_u.indptr, dst);
        for p in rsu..reu {
            let src = u32_to_usize(s_u.indices[p]);
            let w = w_scat[dst * ng + src];
            *row_map.entry(src).or_insert(0.0) += (1.0 - w) * s_u.values[p];
        }
        let (rsr, rer) = csr_row_range(&s_r.indptr, dst);
        for p in rsr..rer {
            let src = u32_to_usize(s_r.indices[p]);
            let w = w_scat[dst * ng + src];
            *row_map.entry(src).or_insert(0.0) += w * s_r.values[p];
        }
        let mut cols: Vec<usize> = row_map.keys().copied().collect();
        cols.sort_unstable();
        for c in cols {
            let val = row_map.get(&c).copied().unwrap_or(0.0);
            if val != 0.0 || c == dst {
                indices.push(usize_to_u32(c)?);
                values.push(val);
            }
        }
        indptr.push(usize_to_u32(indices.len())?);
    }
    let ng_u32 = usize_to_u32(ng)?;
    Ok(CsrMatrixF64 {
        n_rows: ng_u32,
        n_cols: ng_u32,
        indptr,
        indices,
        values,
    })
}

/// Blends unrodded (`xs_unrodded`) and rodded (`xs_rodded`) macroscopic cross sections across
/// partially rodded tip cells (`0 < rodded_frac[i] < 1`) using bilinear forward-adjoint flux
/// weighting (`ATOME-SPEC-01` Sec. 3, or volume weighting when `ref_flux` is `None`), eliminating
/// control-rod cusping across arbitrary fractional insertions.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if field dimensions mismatch, `rodded_frac` contains
/// out-of-range (`< 0` or `> 1`) / non-finite fractions, or `ref_flux` dimensions mismatch.
#[expect(
    clippy::float_cmp,
    reason = "exact endpoints eta == 0.0 and eta == 1.0 select unrodded/rodded XS without blending"
)]
pub fn blend_partial_rod_macro_xs(
    xs_unrodded: &MacroXsField,
    xs_rodded: &MacroXsField,
    rodded_frac: &[f64],
    ref_flux: Option<(&FluxVec, &FluxVec)>,
    mesh: Option<&dyn GeometryEngine>,
) -> Result<MacroXsField, NeutronicsError> {
    let nc = xs_unrodded.n_cells;
    let ng = xs_unrodded.n_groups;
    let idel = xs_unrodded.delayed_groups;
    if xs_rodded.n_cells != nc
        || xs_rodded.n_groups != ng
        || xs_rodded.delayed_groups != idel
        || rodded_frac.len() != nc
    {
        return Err(NeutronicsError::InvalidInput(
            "blend_partial_rod_macro_xs dimension mismatch".to_string(),
        ));
    }
    if rodded_frac
        .iter()
        .any(|&eta| !eta.is_finite() || eta < 0.0 || eta > 1.0)
    {
        return Err(NeutronicsError::InvalidInput(
            "rodded_frac values must be finite and in [0.0, 1.0]".to_string(),
        ));
    }
    if let Some(m) = mesh
        && m.num_cells() != nc
    {
        return Err(NeutronicsError::InvalidInput(
            "mesh cell count mismatch in blend_partial_rod_macro_xs".to_string(),
        ));
    }

    let scalar_refs = match ref_flux {
        Some((pf, pa)) => Some((
            extract_scalar_flux(pf, nc, ng)?,
            extract_scalar_flux(pa, nc, ng)?,
        )),
        None => None,
    };

    let mut out = xs_unrodded.clone();
    for (cell, &eta) in rodded_frac.iter().enumerate() {
        if eta == 0.0 {
            continue;
        }
        if eta == 1.0 {
            copy_rodded_cell(&mut out, xs_rodded, cell, ng, idel);
            continue;
        }

        let (w_diag, w_scat) = if let Some((ref pf, ref pa)) = scalar_refs {
            let (dz, bot, top) = find_axial_neighbors_and_dz(mesh, cell);
            subcell_bilinear_weights(
                xs_unrodded,
                xs_rodded,
                cell,
                eta,
                dz,
                (bot, top),
                pf,
                pa,
                nc,
            )?
        } else {
            (vec![eta; ng], vec![eta; ng * ng])
        };

        for (g, &w) in w_diag.iter().enumerate() {
            let idx = cell * ng + g;
            let u = 1.0 - w;
            out.sig_t[idx] = u * xs_unrodded.sig_t[idx] + w * xs_rodded.sig_t[idx];
            out.sig_tr[idx] = u * xs_unrodded.sig_tr[idx] + w * xs_rodded.sig_tr[idx];
            out.sig_t2[idx] = u * xs_unrodded.sig_t2[idx] + w * xs_rodded.sig_t2[idx];
            out.d0[idx] = u * xs_unrodded.d0[idx] + w * xs_rodded.d0[idx];
            out.d2[idx] = u * xs_unrodded.d2[idx] + w * xs_rodded.d2[idx];
            out.sig_a[idx] = u * xs_unrodded.sig_a[idx] + w * xs_rodded.sig_a[idx];
            out.nu_sig_f[idx] =
                u * xs_unrodded.nu_sig_f[idx] + w * xs_rodded.nu_sig_f[idx];
            out.kappa_prompt_sig_f[idx] = u * xs_unrodded.kappa_prompt_sig_f[idx]
                + w * xs_rodded.kappa_prompt_sig_f[idx];
            out.kappa_decay_sig_f[idx] = u * xs_unrodded.kappa_decay_sig_f[idx]
                + w * xs_rodded.kappa_decay_sig_f[idx];
            out.chi[idx] = u * xs_unrodded.chi[idx] + w * xs_rodded.chi[idx];
            out.chi_p[idx] = u * xs_unrodded.chi_p[idx] + w * xs_rodded.chi_p[idx];
            out.inv_vel[idx] = u * xs_unrodded.inv_vel[idx] + w * xs_rodded.inv_vel[idx];
        }
        let w_mean: f64 = w_diag.iter().sum::<f64>() / usize_to_f64(ng);
        let u_mean = 1.0 - w_mean;
        for d in 0..idel {
            let b_idx = cell * idel + d;
            out.beta_i[b_idx] =
                u_mean * xs_unrodded.beta_i[b_idx] + w_mean * xs_rodded.beta_i[b_idx];
            for (g, &w) in w_diag.iter().enumerate() {
                let c_idx = b_idx * ng + g;
                out.chi_d[c_idx] =
                    (1.0 - w) * xs_unrodded.chi_d[c_idx] + w * xs_rodded.chi_d[c_idx];
            }
        }
        out.sig_s0_cells[cell] = blend_scatter_csr(
            &xs_unrodded.sig_s0_cells[cell],
            &xs_rodded.sig_s0_cells[cell],
            ng,
            &w_scat,
        )?;
    }

    Ok(out)
}

/// Copies all macroscopic, delayed-neutron, and scattering cross sections of fully rodded cell
/// `cell` (`eta == 1.0`) verbatim from `xs_r` into `out`.
fn copy_rodded_cell(
    out: &mut MacroXsField,
    xs_r: &MacroXsField,
    cell: usize,
    ng: usize,
    idel: usize,
) {
    let s = cell * ng;
    let e = s + ng;
    out.sig_t[s..e].copy_from_slice(&xs_r.sig_t[s..e]);
    out.sig_tr[s..e].copy_from_slice(&xs_r.sig_tr[s..e]);
    out.sig_t2[s..e].copy_from_slice(&xs_r.sig_t2[s..e]);
    out.d0[s..e].copy_from_slice(&xs_r.d0[s..e]);
    out.d2[s..e].copy_from_slice(&xs_r.d2[s..e]);
    out.sig_a[s..e].copy_from_slice(&xs_r.sig_a[s..e]);
    out.nu_sig_f[s..e].copy_from_slice(&xs_r.nu_sig_f[s..e]);
    out.kappa_prompt_sig_f[s..e].copy_from_slice(&xs_r.kappa_prompt_sig_f[s..e]);
    out.kappa_decay_sig_f[s..e].copy_from_slice(&xs_r.kappa_decay_sig_f[s..e]);
    out.chi[s..e].copy_from_slice(&xs_r.chi[s..e]);
    out.chi_p[s..e].copy_from_slice(&xs_r.chi_p[s..e]);
    out.inv_vel[s..e].copy_from_slice(&xs_r.inv_vel[s..e]);
    let bs = cell * idel;
    let be = bs + idel;
    out.beta_i[bs..be].copy_from_slice(&xs_r.beta_i[bs..be]);
    let cs = cell * idel * ng;
    let ce = cs + idel * ng;
    out.chi_d[cs..ce].copy_from_slice(&xs_r.chi_d[cs..ce]);
    out.sig_s0_cells[cell] = xs_r.sig_s0_cells[cell].clone();
}
