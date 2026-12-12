//! Level 2 Trigonal-Z Nodal SP3 & P1 solver via Nonlinear Nodal-Equivalence Iteration (NLI),
//! exact 1D hyperbolic + quadratic two-node nodal solver, exact algebraic discrete adjoint,
//! and bilinear forward-adjoint rod-cusping macroscopic cross-section blending
//! (`ATOME-SPEC-02` Sec. 1.3, Duerigen & Fridman 2012, Beckert & Grundmann 2008).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField, SolverErr};
use atome_kernel::bsr::find_bsr_entry;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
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

use crate::cmfd::coarse_iter::{CoarseEigenSolver, CoarseOutcome, CoarseRequest, CoarseSystem};
use crate::eigen::{EigenSolution, KineticsParams};
use crate::krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, dot, eisenstat_walker_tol, gmres_matrix_free,
    p1_matvec, sp3_matvec,
};
use crate::sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator, assemble_within_group_with_pattern,
};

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
            d_hat_release_res: 1.0e-3,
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

/// Analytically diagonalizes the 1D SP3 2x2 operator
/// `A = [[Sig_r/D0, -2*Sig_r/D0], [-2*Sig_r/(5*D2), (4*Sig_r/5 + Sig_t2)/D2]]`
/// into real eigenvalues `lambda_0^2, lambda_2^2` and eigenvector matrices `T, T^{-1}`
/// with cancellation-free quadratic roots and a zero-`Sig_r` diffusion fallback.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if diffusion or cross-section inputs are non-finite or
/// out of physical domain (`d0 <= 0`, `d2 <= 0`, `sig_t2 <= 0`, `sig_r < 0`).
pub fn sp3_1d_eigen_modes(
    d0: f64,
    d2: f64,
    sig_r: f64,
    sig_t2: f64,
) -> Result<Sp3EigenModes, SolverErr> {
    if !d0.is_finite()
        || d0 <= 0.0
        || !d2.is_finite()
        || d2 <= 0.0
        || !sig_t2.is_finite()
        || sig_t2 <= 0.0
        || !sig_r.is_finite()
        || sig_r < 0.0
    {
        return Err(SolverErr::InvalidInput(format!(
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

/// Overflow-free evaluation of `(beta0, alpha0, alpha2)` for dimensionless root `kappa = lambda * d`:
/// - `beta0(k) = k * coth(k)`
/// - `alpha0(k) = (k * coth(k) - 1) / k^2`
/// - `alpha2(k) = (1 - 3 * alpha0(k)) / k^2`
#[inline]
fn hyperbolic_basis_coeffs(kappa: f64) -> (f64, f64, f64) {
    let k2 = kappa * kappa;
    if kappa < 0.2 {
        let a0 = 1.0 / 3.0
            + k2 * (-1.0 / 45.0
                + k2 * (2.0 / 945.0 + k2 * (-1.0 / 4725.0 + k2 * (2.0 / 93_555.0))));
        let a2 = 1.0 / 15.0 + k2 * (-2.0 / 315.0 + k2 * (1.0 / 1575.0 + k2 * (-2.0 / 31_185.0)));
        let b0 = 1.0 + k2 * a0;
        (b0, a0, a2)
    } else if kappa > 40.0 {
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

#[inline]
fn mat2_vec(m: [f64; 4], v: [f64; 2]) -> [f64; 2] {
    [m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1]]
}

#[inline]
fn solve_2x2(m: [[f64; 2]; 2], rhs: [f64; 2]) -> Result<[f64; 2], SolverErr> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if !det.is_finite() || det.abs() <= 1.0e-300 {
        return Err(SolverErr::NonConverged(
            "singular 2x2 nodal interface matrix".to_string(),
        ));
    }
    let inv = 1.0 / det;
    Ok([
        (m[1][1] * rhs[0] - m[0][1] * rhs[1]) * inv,
        (m[0][0] * rhs[1] - m[1][0] * rhs[0]) * inv,
    ])
}

struct NodeInterfaceMatrices {
    k_mat: [[f64; 2]; 2],
    k_e: [f64; 2],
    d_t_g: [f64; 2],
}

/// Flux-independent part of one node's 1D SP3 interface problem: the eigenmodes of the 2x2
/// operator, the hyperbolic basis coefficients of both modes and the conductance matrix `K`.
/// It depends only on `(D0, D2, Sig_r, Sig_t2, d)`, so an NLI solve evaluates it once per material
/// and half-width ([`NemStaticsCache`]) instead of at every face, group and `D_hat` update.
#[derive(Clone, Copy, Debug)]
struct NodeStatics {
    modes: Sp3EigenModes,
    hyp0: (f64, f64, f64),
    hyp2: (f64, f64, f64),
    k_mat: [[f64; 2]; 2],
}

fn node_statics(
    d0: f64,
    d2: f64,
    sig_r: f64,
    sig_t2: f64,
    d: f64,
) -> Result<NodeStatics, SolverErr> {
    if !d.is_finite() || d <= 0.0 {
        return Err(SolverErr::InvalidInput(format!(
            "invalid nodal half-width d_cm={d}"
        )));
    }
    let modes = sp3_1d_eigen_modes(d0, d2, sig_r, sig_t2)?;
    let hyp0 = hyperbolic_basis_coeffs(modes.lambda0 * d);
    let hyp2 = hyperbolic_basis_coeffs(modes.lambda2 * d);
    let (b0_0, b0_2) = (hyp0.0, hyp2.0);
    let t = modes.t_mat;
    let ti = modes.t_inv;
    let r0 = d0 / d;
    let r2 = d2 / d;
    let k00 = r0 * (t[0] * b0_0 * ti[0] + t[1] * b0_2 * ti[2]);
    let k01 = r0 * (t[0] * b0_0 * ti[1] + t[1] * b0_2 * ti[3]);
    let k10 = r2 * (t[2] * b0_0 * ti[0] + t[3] * b0_2 * ti[2]);
    let k11 = r2 * (t[2] * b0_0 * ti[1] + t[3] * b0_2 * ti[3]);
    Ok(NodeStatics {
        modes,
        hyp0,
        hyp2,
        k_mat: [[k00, k01], [k10, k11]],
    })
}

/// Flux-dependent completion of [`NodeStatics`] for one node: the source / leakage particular
/// solution and the interface terms `K e` and `D T g` (same arithmetic as the uncached path).
fn node_interface_from_statics(
    node: &NemNode1d,
    st: &NodeStatics,
    at_plus_face: bool,
) -> NodeInterfaceMatrices {
    let modes = &st.modes;
    let d = node.d_cm;
    let d2_sq = d * d;
    let psi_bar = mat2_vec(modes.t_inv, [node.phi0_hat, node.phi2]);

    let mut q_tilde = [[0.0_f64; 3]; 2];
    for (m, (&qm, (&lm0, &lm2))) in node
        .q0_moments
        .iter()
        .zip(node.l0_moments.iter().zip(node.l2_moments.iter()))
        .enumerate()
    {
        let s0 = qm - lm0;
        let s2 = -0.4 * qm - lm2;
        let rhs_d = [s0 / node.d0, s2 / node.d2];
        let qt = mat2_vec(modes.t_inv, rhs_d);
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
    let r0 = node.d0 / d;
    let r2 = node.d2 / d;
    let [[k00, k01], [k10, k11]] = st.k_mat;
    let te = mat2_vec(t, [e0, e2]);
    let k_e = [k00 * te[0] + k01 * te[1], k10 * te[0] + k11 * te[1]];
    let tg = mat2_vec(t, [g0, g2]);
    let d_t_g = [r0 * tg[0], r2 * tg[1]];

    NodeInterfaceMatrices {
        k_mat: st.k_mat,
        k_e,
        d_t_g,
    }
}

fn build_node_interface_matrices(
    node: &NemNode1d,
    at_plus_face: bool,
) -> Result<NodeInterfaceMatrices, SolverErr> {
    let st = node_statics(node.d0, node.d2, node.sig_r, node.sig_t2, node.d_cm)?;
    Ok(node_interface_from_statics(node, &st, at_plus_face))
}

/// Solves the coupled 1D SP3 Helmholtz ODEs across an interior face `(owner -> neighbor)`
/// using the exact hyperbolic basis `(cosh, sinh)` plus quadratic source and transverse-leakage
/// polynomials, enforcing continuity of `(phi0_hat, phi2)` and `(J0, J2)`.
///
/// # Errors
/// Returns [`SolverErr`] if nodal metrics/cross sections fail domain checks or the interface matrix is singular.
pub fn solve_two_node_sp3_current(
    owner: &NemNode1d,
    neighbor: &NemNode1d,
) -> Result<TwoNodeSp3Current, SolverErr> {
    let m_own = build_node_interface_matrices(owner, true)?;
    let m_nei = build_node_interface_matrices(neighbor, false)?;
    two_node_from_interfaces(&m_own, &m_nei)
}

/// Interface flux continuity and owner-side currents of two assembled node interfaces.
fn two_node_from_interfaces(
    m_own: &NodeInterfaceMatrices,
    m_nei: &NodeInterfaceMatrices,
) -> Result<TwoNodeSp3Current, SolverErr> {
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
/// Returns [`SolverErr`] if boundary data, albedo index, or node parameters fail validation.
pub fn solve_boundary_sp3_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, SolverErr> {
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
) -> Result<TwoNodeSp3Current, SolverErr> {
    match bc {
        BoundaryCond::Albedo(alphas) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
                SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
            })?;
            if !alpha.is_finite() || alpha < 0.0 || alpha > 1.0 {
                return Err(SolverErr::InvalidInput(format!(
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
                return Err(SolverErr::InvalidInput(
                    "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                ));
            };
            let j0 =
                m_own.k_e[0] - (m_own.k_mat[0][0] * g0 + m_own.k_mat[0][1] * g2) - m_own.d_t_g[0];
            let j2 =
                m_own.k_e[1] - (m_own.k_mat[1][0] * g0 + m_own.k_mat[1][1] * g2) - m_own.d_t_g[1];
            Ok(TwoNodeSp3Current {
                j0,
                j2,
                phi0_hat_f: g0,
                phi2_f: g2,
            })
        }
    }
}

fn build_node_p1_scalar(node: &NemNode1d, at_plus_face: bool) -> (f64, f64, f64) {
    let d = node.d_cm;
    let d2_sq = d * d;
    let lam_sq = node.sig_r / node.d0;
    let lam = lam_sq.sqrt();
    let (b0, a0, a2) = hyperbolic_basis_coeffs(lam * d);
    let q0_t = (node.q0_moments[0] - node.l0_moments[0]) / node.d0;
    let q1_t = (node.q0_moments[1] - node.l0_moments[1]) / node.d0;
    let q2_t = (node.q0_moments[2] - node.l0_moments[2]) / node.d0;
    let e0 = node.phi0_hat + d2_sq * (lam_sq * node.phi0_hat - q0_t) * a0 + d2_sq * q2_t * a2;
    let sign = if at_plus_face { 1.0 } else { -1.0 };
    let g0 = sign * d2_sq * (lam_sq * node.phi0_hat - q0_t) - d2_sq * q1_t * a0;
    let k = (node.d0 / d) * b0;
    (k, k * e0, (node.d0 / d) * g0)
}

fn solve_two_node_p1_current(owner: &NemNode1d, neighbor: &NemNode1d) -> TwoNodeSp3Current {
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

#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 yields identically zero boundary current"
)]
fn solve_boundary_p1_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
) -> Result<TwoNodeSp3Current, SolverErr> {
    let (k_o, ke_o, dg_o) = build_node_p1_scalar(owner, true);
    match bc {
        BoundaryCond::Albedo(alphas) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
                SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
            })?;
            if !alpha.is_finite() || alpha < 0.0 || alpha > 1.0 {
                return Err(SolverErr::InvalidInput(format!(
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
        BoundaryCond::MmsFlux(_) => Err(SolverErr::InvalidInput(
            "TrigonalNemSolver does not support BoundaryCond::MmsFlux".to_string(),
        )),
    }
}

// === Mesh Sparsity & Directional Topology ===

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

struct NemSparsitySlots {
    diag_slots: Vec<usize>,
    face_slots: Vec<NemFaceSlots>,
}

impl NemSparsitySlots {
    fn from_pattern(
        pattern: &MeshSparsityPattern,
        faces: &[FaceDescriptor],
    ) -> Result<Self, SolverErr> {
        let nc = pattern.n_cells();
        let indptr = pattern.indptr();
        let indices = pattern.indices();
        let mut diag_slot = Vec::with_capacity(nc);
        for i in 0..nc {
            let cu = usize_to_u32(i)?;
            let slot = find_bsr_entry(indptr, indices, i, cu).ok_or_else(|| {
                SolverErr::InvalidInput(format!("missing diagonal slot for cell {i}"))
            })?;
            diag_slot.push(slot);
        }
        let mut face_slots = Vec::with_capacity(faces.len());
        for f in faces {
            let slot = match f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let o_u32 = usize_to_u32(f.owner)?;
                    let n_u32 = usize_to_u32(neighbor)?;
                    let k_ij =
                        find_bsr_entry(indptr, indices, f.owner, n_u32).ok_or_else(|| {
                            SolverErr::InvalidInput("missing BSR off-diag slot (i,j)".to_string())
                        })?;
                    let k_ji =
                        find_bsr_entry(indptr, indices, neighbor, o_u32).ok_or_else(|| {
                            SolverErr::InvalidInput("missing BSR off-diag slot (j,i)".to_string())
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

#[derive(Clone, Copy, Debug)]
struct CellFaceRef {
    face_idx: usize,
    is_owner: bool,
    other_cell: Option<usize>,
    d_other: f64,
    normal: [f64; 3],
    is_axial: bool,
}

#[derive(Clone, Debug)]
enum BackSupport {
    CollinearInterior { cell: usize, ratio: f64 },
    CollinearBoundary { kind: BoundarySupport },
    TriangularBack { cells: [usize; 2], count: usize },
    None,
}

#[derive(Clone, Copy, Debug)]
enum BoundarySupport {
    Reflective,
    DirichletZero,
    Albedo { gamma: f64 },
    General,
}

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

struct NemMeshTopo {
    cell_faces: Vec<Vec<CellFaceRef>>,
    owner_side: Vec<FaceSideTopo>,
    neighbor_side: Vec<Option<FaceSideTopo>>,
    has_axial_faces: bool,
}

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
        let dp = cf.normal[0] * n_out[0] + cf.normal[1] * n_out[1] + cf.normal[2] * n_out[2];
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
            let dp = cf.normal[0] * n_out[0] + cf.normal[1] * n_out[1] + cf.normal[2] * n_out[2];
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

fn validate_nodal_prism_and_tri_slots(cell_faces: &[Vec<CellFaceRef>]) -> Result<(), SolverErr> {
    for (cell, c_faces) in cell_faces.iter().enumerate() {
        if c_faces.len() == 5 {
            for local_face in 0..c_faces.len() {
                let _slot = prism_face_slot(cell, local_face).ok_or_else(|| {
                    SolverErr::InvalidInput(format!(
                        "C24 prism_face_slot overflow at cell {cell}, face {local_face}"
                    ))
                })?;
            }
            let tri = cell % 6;
            let has_both = tri_in_hex_neighbor(tri, 0).is_some()
                && tri_in_hex_neighbor(tri, 1).is_some()
                && tri_in_hex_neighbor(tri, 2).is_none();
            if !has_both {
                return Err(SolverErr::InvalidInput(format!(
                    "C24 tri_in_hex_neighbor invariant failed at tri {tri}"
                )));
            }
        }
    }
    Ok(())
}

impl NemMeshTopo {
    fn build(mesh: &dyn GeometryEngine) -> Result<Self, SolverErr> {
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

#[allow(
    clippy::too_many_arguments,
    reason = "reconstructs boundary Legendre moments along +u or -u from neighbor cell and optional 2-hop cell"
)]
fn reconstruct_collinear_boundary(
    cell: usize,
    side: &FaceSideTopo,
    values: &[f64],
    d_weights: Option<(&[f64], usize, usize)>,
    kind: BoundarySupport,
    adj_cell: usize,
    r_adj: f64,
    y_adj: f64,
    dir_sign: f64,
) -> [f64; 3] {
    let yi = values[cell];
    let hop2 = if dir_sign > 0.0 {
        side.fwd2_cell
    } else {
        side.back2_cell
    };
    let smooth_3 = |c1: usize, c2: usize| -> bool {
        if let Some((d_arr, ng, g)) = d_weights {
            let di = d_arr[cell * ng + g];
            let d1 = d_arr[c1 * ng + g];
            let d2 = d_arr[c2 * ng + g];
            (di - d1).abs() <= 1.0e-3 * di.max(d1) && (d1 - d2).abs() <= 1.0e-3 * d1.max(d2)
        } else {
            true
        }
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
            if let Some((d_arr, ng, g)) = d_weights {
                let di = d_arr[cell * ng + g].max(1.0e-30);
                let kb = gamma * b11_f64() * side.d_self / di;
                let slope = (y_adj - yi) / (1.0 + r_adj);
                let c2 =
                    ((1.0 + kb) * slope - kb * yi) / (4.0 + 2.0 * r_adj + 2.0 * kb * (1.0 + r_adj));
                let c1 = dir_sign * ((kb * yi + (3.0 + kb) * c2) / (1.0 + kb));
                [yi, c1, c2]
            } else if let Some((c2_cell, r2)) = hop2
                && smooth_3(adj_cell, c2_cell)
            {
                one_sided_quadratic_moments(yi, y_adj, r_adj, values[c2_cell], r2, dir_sign)
            } else {
                [yi, dir_sign * (y_adj - yi) / (1.0 + r_adj), 0.0]
            }
        }
        BoundarySupport::General => {
            if let Some((c2_cell, r2)) = hop2
                && smooth_3(adj_cell, c2_cell)
            {
                one_sided_quadratic_moments(yi, y_adj, r_adj, values[c2_cell], r2, dir_sign)
            } else {
                [yi, dir_sign * (y_adj - yi) / (1.0 + r_adj), 0.0]
            }
        }
    }
}

/// Reconstructs Legendre `[y_0, y_1, y_2]` moments on `u in [-1, 1]` along the direction of `side`.
fn reconstruct_legendre_moments(
    cell: usize,
    side: &FaceSideTopo,
    values: &[f64],
    d_weights: Option<(&[f64], usize, usize)>,
) -> [f64; 3] {
    let yi = values[cell];
    let eff_val = |other: usize, d_other_ratio: f64| -> f64 {
        let vo = values[other];
        if let Some((d_arr, ng, g)) = d_weights {
            let di = d_arr[cell * ng + g];
            let dj = d_arr[other * ng + g];
            let weight = (dj * (1.0 + d_other_ratio)) / (dj + d_other_ratio * di);
            yi + weight * (vo - yi)
        } else {
            vo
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
            let yl = eff_val(*l_cell, *rl);
            let yr = eff_val(r_cell, rr);
            let c2 =
                f64::midpoint((yl - yi) / (1.0 + rl), (yr - yi) / (1.0 + rr)) / (1.0 + rl + rr);
            let c1 = (yr - yi) / (1.0 + rr) - (1.0 + 2.0 * rr) * c2;
            [yi, c1, c2]
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let yr = eff_val(r_cell, rr);
            reconstruct_collinear_boundary(
                cell, side, values, d_weights, *kind, r_cell, rr, yr, 1.0,
            )
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let yl = eff_val(*l_cell, *rl);
            reconstruct_collinear_boundary(
                cell, side, values, d_weights, b_kind, *l_cell, *rl, yl, -1.0,
            )
        }
        (BackSupport::TriangularBack { cells, count }, fwd_cell, fwd_boundary) => {
            let mut yl_sum = 0.0_f64;
            for &c in cells.iter().take(*count) {
                yl_sum += eff_val(c, 1.0);
            }
            let yl = yl_sum / usize_to_f64(*count);
            let fwd = fwd_cell.map(|(r_cell, rr)| (eff_val(r_cell, rr), rr));
            reconstruct_triangular_moments(yi, yl, fwd, fwd_boundary)
        }
        (_, Some((r_cell, rr)), _) => {
            let yr = eff_val(r_cell, rr);
            [yi, (yr - yi) / (1.0 + rr), 0.0]
        }
        _ => [yi, 0.0, 0.0],
    }
}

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
        Some(BoundarySupport::General | BoundarySupport::Albedo { .. }) => [yi, yi - yl, 0.0],
        None => [yi, 0.0, 0.0],
    }
}

// === Within-Group Preconditioners & Flat Scattering ===

#[derive(Clone, Debug)]
enum NemPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl NemPrecond {
    fn build(op: &WithinGroupOperator, kind: PrecondKind) -> Result<Self, SolverErr> {
        match op {
            WithinGroupOperator::Sp3(m) => Ok(Self::Sp3(Block2x2Precond::build(m, kind)?)),
            WithinGroupOperator::P1(m) => Ok(Self::P1(ScalarPrecond::build(m, kind)?)),
        }
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Sp3(p) => p.apply(r, z),
            Self::P1(p) => p.apply(r, z),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct FlatScatter {
    indptr: Vec<u32>,
    other: Vec<u32>,
    values: Vec<f64>,
}

impl FlatScatter {
    fn build(per_cell: &[CsrMatrixF64], n_groups: usize) -> Result<Self, SolverErr> {
        let mut indptr = Vec::with_capacity(per_cell.len() * n_groups + 1);
        let mut other = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        for mat in per_cell {
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for (&c, &v) in mat.indices[rs..re].iter().zip(mat.values[rs..re].iter()) {
                        if u32_to_usize(c) != g {
                            other.push(c);
                            values.push(v);
                        }
                    }
                }
                indptr.push(usize_to_u32(other.len())?);
            }
        }
        Ok(Self {
            indptr,
            other,
            values,
        })
    }

    #[inline]
    fn row(&self, cell: usize, g: usize, n_groups: usize) -> (&[u32], &[f64]) {
        let (rs, re) = csr_row_range(&self.indptr, cell * n_groups + g);
        (&self.other[rs..re], &self.values[rs..re])
    }

    fn transpose_cells(&self, n_cells: usize, n_groups: usize) -> Result<Self, SolverErr> {
        let n_rows = n_cells * n_groups;
        let mut indptr = Vec::with_capacity(n_rows + 1);
        indptr.push(0_u32);
        let mut other = Vec::with_capacity(self.other.len());
        let mut values = Vec::with_capacity(self.values.len());
        let mut counts = vec![0_usize; n_groups];
        let mut slots = vec![0_usize; n_groups];
        for cell in 0..n_cells {
            counts.fill(0);
            for dst in 0..n_groups {
                for &src in self.row(cell, dst, n_groups).0 {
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
                let (srcs, vals) = self.row(cell, dst, n_groups);
                for (&src, &v) in srcs.iter().zip(vals) {
                    let slot = &mut slots[u32_to_usize(src)];
                    other[*slot] = usize_to_u32(dst)?;
                    values[*slot] = v;
                    *slot += 1;
                }
            }
        }
        Ok(Self {
            indptr,
            other,
            values,
        })
    }
}

#[derive(Clone, Debug)]
struct AdjointNodalParts {
    within_group: Vec<WithinGroupOperator>,
    scat_flat: FlatScatter,
}

impl AdjointNodalParts {
    fn build(
        within_group: &[WithinGroupOperator],
        scat_flat: &FlatScatter,
        n_cells: usize,
    ) -> Result<Self, SolverErr> {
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
    preconds: Vec<NemPrecond>,
    adjoint: OnceLock<AdjointNodalParts>,
    scat_flat: FlatScatter,
    /// Whether any cell contains nonzero upscattering (`g_src > g_dst`).
    pub has_upscatter: bool,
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
            TransportMode::TransportSp3 => vec[g_off + 2 * cell] - 2.0 * vec[g_off + 2 * cell + 1],
            TransportMode::DiffusionP1 => vec[g_off + cell],
        }
    }

    /// Read-only access to the converged within-group nodal operators `M_{gg}^{NEM}`.
    #[must_use]
    pub fn within_group(&self) -> &[WithinGroupOperator] {
        &self.within_group
    }

    fn adjoint_parts(&self) -> Result<&AdjointNodalParts, SolverErr> {
        if let Some(a) = self.adjoint.get() {
            return Ok(a);
        }
        let built = AdjointNodalParts::build(&self.within_group, &self.scat_flat, self.n_cells)?;
        let _ = self.adjoint.set(built);
        self.adjoint.get().ok_or_else(|| {
            SolverErr::NonConverged("nodal adjoint operator cache unset".to_string())
        })
    }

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

    fn add_flat_scatter(&self, flat: &FlatScatter, phi: &[f64], sign: f64, y: &mut [f64]) {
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
    /// Returns [`SolverErr::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "NodalOperator::apply_m vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (g, wg) in self.within_group.iter().enumerate() {
            let s = g * dof_g;
            matvec_within_nem(wg, &x[s..s + dof_g], &mut y[s..s + dof_g]);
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
    /// Returns [`SolverErr::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m_transpose(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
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

    /// Evaluates `y = F * x`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
                "NodalOperator::apply_f vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        let (nc, ng) = (self.n_cells, self.n_groups);
        let phi = self.scalar_flux_all(x);
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * ng;
            let mut fiss_rate = 0.0_f64;
            for g_src in 0..ng {
                fiss_rate += self.nu_sig_f[base + g_src] * phi[g_src * nc + i];
            }
            fiss_rate *= vol;
            if fiss_rate != 0.0 {
                for g_dst in 0..ng {
                    let c = self.chi[base + g_dst];
                    if c != 0.0 {
                        self.add_source_at(&mut y, g_dst * dof_g, i, c * fiss_rate);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F^T * x`.
    ///
    /// # Errors
    /// Returns [`SolverErr::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f_transpose(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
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
    /// Returns [`SolverErr::InvalidInput`] if `family_idx` is out of range or `x.len()` mismatches.
    pub fn apply_f_delayed_i(&self, family_idx: usize, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if family_idx >= self.delayed_groups || x.len() != total {
            return Err(SolverErr::InvalidInput(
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
                fiss_rate += self.nu_sig_f[base + g_src] * self.scalar_flux_at(x, g_src, i);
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
    /// Returns [`SolverErr::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_v_inv(&self, x: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(SolverErr::InvalidInput(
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

    fn solve_within_group_into(
        &self,
        group_adj: (bool, usize),
        rhs: &[f64],
        x0: Option<&[f64]>,
        tol: f64,
        ws: &mut NemKrylovScratch,
        out: &mut [f64],
    ) -> Result<(), SolverErr> {
        let (adjoint, g) = group_adj;
        let wg = if adjoint {
            &self.adjoint_parts()?.within_group[g]
        } else {
            &self.within_group[g]
        };
        let prec = &self.preconds[g];
        let n = rhs.len();
        let mut apply_a = |v: &[f64], y: &mut [f64]| matvec_within_nem(wg, v, y);
        let mut apply_p = |r: &[f64], z: &mut [f64]| prec.apply(r, z);
        let max_restarts = (self.max_inner / self.gmres_restart.max(1)).max(4);
        match self.krylov_solver {
            NodalKrylovSolver::Gmres => {
                let gm = ws.ensure_gmres(n, self.gmres_restart);
                gmres_nem_inplace(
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
                Ok(())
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
                    Ok(_) => {
                        out[..n].copy_from_slice(&ws.bicg.x[..n]);
                        Ok(())
                    }
                    Err(SolverErr::NonConverged(_)) => {
                        let gm = ws.ensure_gmres(n, self.gmres_restart);
                        gmres_nem_inplace(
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
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn solve_group_sweep_into(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        ws: &mut NemSweepWorkspace,
        x: &mut [f64],
    ) -> Result<(), SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if rhs.len() != total || x.len() != total {
            return Err(SolverErr::InvalidInput(
                "nodal group sweep rhs length mismatch".to_string(),
            ));
        }
        if !self.allow_upscatter && self.has_upscatter {
            return Err(SolverErr::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
            ));
        }
        let b_norm = dot(rhs, rhs).sqrt();
        if !b_norm.is_finite() {
            return Err(SolverErr::InvalidInput(
                "nodal group sweep rhs contains non-finite value".to_string(),
            ));
        }
        if b_norm == 0.0 {
            x.fill(0.0);
            return Ok(());
        }
        match x_init {
            Some(init) if init.len() == total => x.copy_from_slice(init),
            _ => x.fill(0.0),
        }
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if self.allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if self.allow_upscatter { 300 } else { 1 };

        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            for step in 0..self.n_groups {
                let g = if adjoint {
                    reverse_group_index(self.n_groups, step)
                } else {
                    step
                };
                let g_off = g * dof_g;
                ws.group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                self.accumulate_in_scatter(flat, g, x, &mut ws.group_rhs);
                let x0 = if x_init.is_some() || sweep > 0 {
                    Some(&x[g_off..g_off + dof_g])
                } else {
                    None
                };
                self.solve_within_group_into(
                    (adjoint, g),
                    &ws.group_rhs,
                    x0,
                    within_tol,
                    &mut ws.krylov,
                    &mut ws.sol_g,
                )?;
                let x_g = &mut x[g_off..g_off + dof_g];
                if self.allow_upscatter {
                    for (&sk, &xk) in ws.sol_g.iter().zip(x_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                }
                x_g.copy_from_slice(&ws.sol_g);
            }
            if !self.allow_upscatter {
                return Ok(());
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
                    return Ok(());
                }
            }
        }
        Err(SolverErr::NonConverged(
            "nodal upscatter sweep did not converge".to_string(),
        ))
    }

    fn accumulate_in_scatter(
        &self,
        flat: &FlatScatter,
        g: usize,
        x: &[f64],
        group_rhs: &mut [f64],
    ) {
        if flat.other.is_empty() {
            return;
        }
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let (others, vals) = flat.row(i, g, self.n_groups);
            if others.is_empty() {
                continue;
            }
            let mut in_scat = 0.0_f64;
            for (&other, &v) in others.iter().zip(vals) {
                in_scat += v * self.scalar_flux_at(x, u32_to_usize(other), i);
            }
            if in_scat != 0.0 {
                self.add_source_at(group_rhs, 0, i, vol * in_scat);
            }
        }
    }
}

fn matvec_within_nem(op: &WithinGroupOperator, x: &[f64], y: &mut [f64]) {
    match op {
        WithinGroupOperator::Sp3(m) => sp3_matvec(m, x, y),
        WithinGroupOperator::P1(m) => p1_matvec(m, x, y),
    }
}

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

struct NemKrylovScratch {
    bicg: NemBicgScratch,
    gmres: Option<NemGmresScratch>,
}

impl NemKrylovScratch {
    fn new(n: usize) -> Self {
        Self {
            bicg: NemBicgScratch::new(n),
            gmres: None,
        }
    }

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

struct NemSweepWorkspace {
    krylov: NemKrylovScratch,
    group_rhs: Vec<f64>,
    sol_g: Vec<f64>,
}

impl NemSweepWorkspace {
    fn new(dof_g: usize) -> Self {
        Self {
            krylov: NemKrylovScratch::new(dof_g),
            group_rhs: vec![0.0_f64; dof_g],
            sol_g: vec![0.0_f64; dof_g],
        }
    }
}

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
) -> Result<usize, SolverErr>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let b_norm = dot(&b[..n], &b[..n]).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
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
    for ((r, &bk), &vk) in ws.r[..n].iter_mut().zip(&b[..n]).zip(&ws.v[..n]) {
        *r = bk - vk;
    }
    if dot(&ws.r[..n], &ws.r[..n]).sqrt() <= abs_tol {
        return Ok(0);
    }
    ws.r_hat[..n].copy_from_slice(&ws.r[..n]);
    ws.p[..n].copy_from_slice(&ws.r[..n]);
    let mut rho_old = dot(&ws.r_hat[..n], &ws.r[..n]);

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        apply_prec(&ws.p[..n], &mut ws.y[..n]);
        apply_a(&ws.y[..n], &mut ws.v[..n]);
        let denom = dot(&ws.r_hat[..n], &ws.v[..n]);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        for ((sk, &rk), &vk) in ws.s[..n].iter_mut().zip(&ws.r[..n]).zip(&ws.v[..n]) {
            *sk = rk - alpha * vk;
        }
        if dot(&ws.s[..n], &ws.s[..n]).sqrt() <= abs_tol {
            for (xk, &yk) in ws.x[..n].iter_mut().zip(&ws.y[..n]) {
                *xk += alpha * yk;
            }
            return Ok(iter + 1);
        }

        apply_prec(&ws.s[..n], &mut ws.z[..n]);
        apply_a(&ws.z[..n], &mut ws.t[..n]);
        let tt = dot(&ws.t[..n], &ws.t[..n]);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = dot(&ws.t[..n], &ws.s[..n]) / tt;
        for (((xk, rk), (&yk, &zk)), (&sk, &tk)) in ws.x[..n]
            .iter_mut()
            .zip(&mut ws.r[..n])
            .zip(ws.y[..n].iter().zip(&ws.z[..n]))
            .zip(ws.s[..n].iter().zip(&ws.t[..n]))
        {
            *xk += alpha * yk + omega * zk;
            *rk = sk - omega * tk;
        }
        let r_norm = dot(&ws.r[..n], &ws.r[..n]).sqrt();
        if !r_norm.is_finite() {
            return Err(SolverErr::NonConverged("BiCGSTAB diverged".to_string()));
        }
        if r_norm <= abs_tol {
            return Ok(iter + 1);
        }
        if omega.abs() <= 1.0e-30 {
            return Err(SolverErr::NonConverged(
                "BiCGSTAB omega vanished".to_string(),
            ));
        }
        let rho_new = dot(&ws.r_hat[..n], &ws.r[..n]);
        let beta = (rho_new / rho_old) * (alpha / omega);
        for ((pk, &rk), &vk) in ws.p[..n].iter_mut().zip(&ws.r[..n]).zip(&ws.v[..n]) {
            *pk = rk + beta * (*pk - omega * vk);
        }
        rho_old = rho_new;
    }
    Err(SolverErr::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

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
) -> Result<bool, SolverErr>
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
        return Err(SolverErr::NonConverged(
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
            return Err(SolverErr::NonConverged(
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
) -> Result<usize, SolverErr>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let m = restart.min(ws.m_cap).min(n).max(1);
    let b_norm = dot(&b[..n], &b[..n]).sqrt();
    if !b_norm.is_finite() {
        return Err(SolverErr::InvalidInput(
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
    }
    apply_a(&ws.x[..n], &mut ws.w[..n]);
    let r_norm = b[..n]
        .iter()
        .zip(&ws.w[..n])
        .map(|(&bi, &axi)| (bi - axi).powi(2))
        .sum::<f64>()
        .sqrt();
    if r_norm <= abs_tol {
        Ok(total_iters)
    } else {
        Err(SolverErr::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

/// Computes core-wide effective kinetics parameters from forward & adjoint nodal eigenvectors.
///
/// # Errors
/// Returns [`SolverErr`] if flux lengths mismatch `op` or `<Phi_adj, F Phi>` vanishes.
pub fn compute_nodal_kinetics_params(
    op: &NodalOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, SolverErr> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(SolverErr::InvalidInput(
            "nodal kinetics flux length mismatch".to_string(),
        ));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(SolverErr::InvalidInput(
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

/// Configuration of the next `D_hat` update: `omega = 1` once the previous update's nodal
/// current residual is at or below `d_hat_release_res` (late phase), `d_hat_damping` before.
fn dhat_update_config(cfg: &TrigonalNemConfig, prev_residual: f64) -> TrigonalNemConfig {
    let mut eff = *cfg;
    if prev_residual <= cfg.d_hat_release_res {
        eff.d_hat_damping = 1.0;
    }
    eff
}

// === NLI State, D_hat Equivalence & Wielandt Outer Loop ===

struct DhatState {
    n_groups: usize,
    n_faces: usize,
    tau0: Vec<f64>,
    tau2: Vec<f64>,
    d_hat0: Vec<f64>,
    delta_tau0: Vec<f64>,
    d_hat2: Vec<f64>,
    delta_tau2: Vec<f64>,
    d_hat20: Vec<f64>,
    dh_bnd0: Vec<f64>,
    dh_bnd2: Vec<f64>,
    dh_bnd20: Vec<f64>,
    face_j0: Vec<f64>,
    face_j2: Vec<f64>,
    /// Flux-independent node data of this solve's cross sections, built on the first `SP3` update.
    statics: Option<NemStaticsCache>,
}

/// [`NodeStatics`] of every face side of one solve, deduplicated by exact material (bit patterns of
/// `D0, D2, Sig_r, Sig_t2` over all groups) and half-width: a handful of slots on SPX cores, so the
/// eigenmodes, `exp`-based basis and `K` matrices leave the per-update face loop.
struct NemStaticsCache {
    n_groups: usize,
    /// Slot of each face side: `[2 * f]` owner, `[2 * f + 1]` neighbor (`u32::MAX` = no side).
    side_slot: Vec<u32>,
    /// `[slot * n_groups + g]`.
    table: Vec<NodeStatics>,
}

impl NemStaticsCache {
    /// `None` when any slot fails the nodal domain checks: the uncached path then reports the
    /// error exactly where it did before (only on active faces).
    fn build(mesh: &dyn GeometryEngine, xs: &MacroXsField, topo: &NemMeshTopo) -> Option<Self> {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let faces = mesh.faces();
        let mut mat_of: HashMap<Vec<u64>, u32> = HashMap::new();
        let mut cell_mat = Vec::with_capacity(nc);
        let mut rep_cell: Vec<usize> = Vec::new();
        let mut key = Vec::with_capacity(4 * ng);
        for cell in 0..nc {
            key.clear();
            for g in 0..ng {
                let idx = cell * ng + g;
                let sig_r = xs.sig_t[idx] - xs.sig_s0_cells[cell].diag_entry(g);
                key.extend([
                    xs.d0[idx].to_bits(),
                    xs.d2[idx].to_bits(),
                    sig_r.to_bits(),
                    xs.sig_t2[idx].to_bits(),
                ]);
            }
            let next = u32::try_from(mat_of.len()).ok()?;
            let id = *mat_of.entry(key.clone()).or_insert_with(|| {
                rep_cell.push(cell);
                next
            });
            cell_mat.push(id);
        }
        let mut slot_of: HashMap<(u32, u64), u32> = HashMap::new();
        let mut side_slot = vec![u32::MAX; 2 * faces.len()];
        let mut table: Vec<NodeStatics> = Vec::new();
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
                        let sig_r = xs.sig_t[idx] - xs.sig_s0_cells[rc].diag_entry(g);
                        table.push(
                            node_statics(
                                xs.d0[idx],
                                xs.d2[idx],
                                sig_r,
                                xs.sig_t2[idx],
                                side.d_self,
                            )
                            .ok()?,
                        );
                    }
                    slot_of.insert(slot_key, slot);
                    slot
                };
                side_slot[2 * f_idx + k] = slot;
            }
        }
        Some(Self {
            n_groups: ng,
            side_slot,
            table,
        })
    }

    fn get(&self, f_idx: usize, neighbor: bool, g: usize) -> Option<&NodeStatics> {
        let slot = *self.side_slot.get(2 * f_idx + usize::from(neighbor))?;
        if slot == u32::MAX {
            return None;
        }
        self.table.get(u32_to_usize(slot) * self.n_groups + g)
    }
}

impl DhatState {
    fn new(mesh: &dyn GeometryEngine, xs: &MacroXsField) -> Self {
        let ng = xs.n_groups;
        let faces = mesh.faces();
        let nf = faces.len();
        let mut tau0 = vec![0.0_f64; ng * nf];
        let mut tau2 = vec![0.0_f64; ng * nf];
        for g in 0..ng {
            for (f_idx, f) in faces.iter().enumerate() {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                if let FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } = f.kind
                {
                    let i_idx = f.owner * ng + g;
                    let j_idx = neighbor * ng + g;
                    tau0[g * nf + f_idx] =
                        f.area_cm2 / (f.d_owner_cm / xs.d0[i_idx] + d_neighbor_cm / xs.d0[j_idx]);
                    tau2[g * nf + f_idx] =
                        f.area_cm2 / (f.d_owner_cm / xs.d2[i_idx] + d_neighbor_cm / xs.d2[j_idx]);
                }
            }
        }
        Self {
            n_groups: ng,
            n_faces: nf,
            tau0,
            tau2,
            d_hat0: vec![0.0_f64; ng * nf],
            delta_tau0: vec![0.0_f64; ng * nf],
            d_hat2: vec![0.0_f64; ng * nf],
            delta_tau2: vec![0.0_f64; ng * nf],
            d_hat20: vec![0.0_f64; ng * nf],
            dh_bnd0: vec![0.0_f64; ng * nf],
            dh_bnd2: vec![0.0_f64; ng * nf],
            dh_bnd20: vec![0.0_f64; ng * nf],
            face_j0: vec![0.0_f64; ng * nf],
            face_j2: vec![0.0_f64; ng * nf],
            statics: None,
        }
    }

    fn refresh_nli_currents(
        &mut self,
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        phi: &[f64],
    ) -> Result<(), SolverErr> {
        let nc = mesh.num_cells();
        let ng = self.n_groups;
        let nf = self.n_faces;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        for g in 0..ng {
            let xg = &phi[g * dof_g..(g + 1) * dof_g];
            for (f_idx, f) in mesh.faces().iter().enumerate() {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let gf = g * nf + f_idx;
                let (p0_i, p2_i) = read_cell_moments(mode, xg, f.owner);
                match &f.kind {
                    FaceKind::Interior { neighbor, .. } => {
                        let (p0_j, p2_j) = read_cell_moments(mode, xg, *neighbor);
                        let t0e = self.tau0[gf] + self.delta_tau0[gf];
                        let dh0 = self.d_hat0[gf];
                        self.face_j0[gf] = ((t0e - dh0) * p0_i - (t0e + dh0) * p0_j) / f.area_cm2;
                        let t2e = self.tau2[gf] + self.delta_tau2[gf];
                        let dh2 = self.d_hat2[gf];
                        self.face_j2[gf] = if mode == TransportMode::TransportSp3 {
                            ((t2e - dh2) * p2_i
                                - (t2e + dh2) * p2_j
                                - self.d_hat20[gf] * (p0_i + p0_j))
                                / f.area_cm2
                        } else {
                            0.0
                        };
                    }
                    FaceKind::Boundary(bc) => {
                        let (jfvm0, jfvm2, _, _) = fvm_boundary_current_and_diag(
                            mode,
                            bc,
                            xs,
                            (g, f.owner),
                            f.d_owner_cm,
                            p0_i,
                            p2_i,
                        )?;
                        self.face_j0[gf] = jfvm0 + self.dh_bnd0[gf] * p0_i;
                        self.face_j2[gf] = if mode == TransportMode::TransportSp3 {
                            jfvm2 + self.dh_bnd2[gf] * p2_i + self.dh_bnd20[gf] * p0_i
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn read_cell_moments(mode: TransportMode, xg: &[f64], cell: usize) -> (f64, f64) {
    match mode {
        TransportMode::TransportSp3 => (xg[2 * cell], xg[2 * cell + 1]),
        TransportMode::DiffusionP1 => (xg[cell], 0.0),
    }
}

fn fvm_boundary_current_and_diag(
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
) -> Result<(f64, f64, f64, f64), SolverErr> {
    let (group, cell) = cell_grp;
    let idx = cell * xs.n_groups + group;
    let d0 = xs.d0[idx];
    let d2 = xs.d2[idx];
    match (mode, bc) {
        (TransportMode::TransportSp3, BoundaryCond::Albedo(alphas)) => {
            let alpha = *alphas.get(group).ok_or_else(|| {
                SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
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
                SolverErr::InvalidInput("Albedo vec shorter than n_groups".to_string())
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
        (_, BoundaryCond::MmsFlux(_)) => Err(SolverErr::InvalidInput(
            "TrigonalNemSolver does not accept BoundaryCond::MmsFlux".to_string(),
        )),
    }
}

fn assemble_nem_group_from_fvm_into(
    fvm_op: &WithinGroupOperator,
    mesh: &dyn GeometryEngine,
    slots: &NemSparsitySlots,
    dhat: &DhatState,
    group: usize,
    dst: &mut WithinGroupOperator,
) -> Result<(), SolverErr> {
    let nf = dhat.n_faces;
    let faces = mesh.faces();
    match (fvm_op, dst) {
        (WithinGroupOperator::Sp3(fvm_bsr), WithinGroupOperator::Sp3(dst_bsr)) => {
            dst_bsr.blocks.copy_from_slice(&fvm_bsr.blocks);
            let blocks = &mut dst_bsr.blocks;
            for (f_idx, (f, slot)) in faces.iter().zip(slots.face_slots.iter()).enumerate() {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let gf = group * nf + f_idx;
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dh0 = dhat.d_hat0[gf];
                        let dt0 = dhat.delta_tau0[gf];
                        let dt2 = dhat.delta_tau2[gf];
                        let dh2 = dhat.d_hat2[gf];
                        let dh20 = dhat.d_hat20[gf];
                        blocks[*k_ii][0] += dt0 - dh0;
                        blocks[*k_ij][0] -= dt0 + dh0;
                        blocks[*k_jj][0] += dt0 + dh0;
                        blocks[*k_ji][0] -= dt0 - dh0;

                        blocks[*k_ii][3] += 5.0 * (dt2 - dh2);
                        blocks[*k_ij][3] -= 5.0 * (dt2 + dh2);
                        blocks[*k_jj][3] += 5.0 * (dt2 + dh2);
                        blocks[*k_ji][3] -= 5.0 * (dt2 - dh2);

                        blocks[*k_ii][2] -= 5.0 * dh20;
                        blocks[*k_ij][2] -= 5.0 * dh20;
                        blocks[*k_jj][2] += 5.0 * dh20;
                        blocks[*k_ji][2] += 5.0 * dh20;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        let area = f.area_cm2;
                        blocks[*k_ii][0] += area * dhat.dh_bnd0[gf];
                        blocks[*k_ii][2] += 5.0 * area * dhat.dh_bnd20[gf];
                        blocks[*k_ii][3] += 5.0 * area * dhat.dh_bnd2[gf];
                    }
                }
            }
            Ok(())
        }
        (WithinGroupOperator::P1(fvm_csr), WithinGroupOperator::P1(dst_csr)) => {
            dst_csr.values.copy_from_slice(&fvm_csr.values);
            let values = &mut dst_csr.values;
            for (f_idx, (f, slot)) in faces.iter().zip(slots.face_slots.iter()).enumerate() {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let gf = group * nf + f_idx;
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dh0 = dhat.d_hat0[gf];
                        let dt0 = dhat.delta_tau0[gf];
                        values[*k_ii] += dt0 - dh0;
                        values[*k_ij] -= dt0 + dh0;
                        values[*k_jj] += dt0 + dh0;
                        values[*k_ji] -= dt0 - dh0;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        values[*k_ii] += f.area_cm2 * dhat.dh_bnd0[gf];
                    }
                }
            }
            Ok(())
        }
        _ => Err(SolverErr::InvalidInput(
            "mismatched FVM/NEM within-group operator mode".to_string(),
        )),
    }
}

struct CellNodalContext<'a> {
    mode: TransportMode,
    mesh: &'a dyn GeometryEngine,
    xs: &'a MacroXsField,
    topo: &'a NemMeshTopo,
    scat_flat: &'a FlatScatter,
    tl_order: TransverseLeakageOrder,
    keff: f64,
    phi0_scalar: &'a [f64],
    phi0_hat: &'a [f64],
    phi2: &'a [f64],
    tot_l0: &'a [f64],
    tot_l2: &'a [f64],
    face_j0: &'a [f64],
    face_j2: &'a [f64],
    /// Cached flux-independent node data (`SP3`; `None` = evaluate per face).
    statics: Option<&'a NemStaticsCache>,
}

fn build_cell_source_moments(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    side: &FaceSideTopo,
) -> [f64; 3] {
    let nc = ctx.mesh.num_cells();
    let ng = ctx.xs.n_groups;

    let mut q = [0.0_f64; 3];
    let base = cell * ng;
    let chi_g = ctx.xs.chi[base + group];

    // Self-group fission contribution
    for g_src in 0..ng {
        let nsf = ctx.xs.nu_sig_f[base + g_src];
        if nsf != 0.0 && chi_g != 0.0 {
            let fg = &ctx.phi0_scalar[g_src * nc..(g_src + 1) * nc];
            let m = reconstruct_legendre_moments(cell, side, fg, Some((&ctx.xs.d0, ng, g_src)));
            let w = chi_g * nsf / ctx.keff;
            q[0] += w * m[0];
            q[1] += w * m[1];
            q[2] += w * m[2];
        }
    }

    // Off-diagonal isotropic scattering contribution into `group`
    let (others, vals) = ctx.scat_flat.row(cell, group, ng);
    for (&o, &v) in others.iter().zip(vals) {
        if v != 0.0 {
            let g_src = u32_to_usize(o);
            let fg = &ctx.phi0_scalar[g_src * nc..(g_src + 1) * nc];
            let m = reconstruct_legendre_moments(cell, side, fg, Some((&ctx.xs.d0, ng, g_src)));
            q[0] += v * m[0];
            q[1] += v * m[1];
            q[2] += v * m[2];
        }
    }
    q
}

fn cell_transverse_leakages_for_face(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    face_idx: usize,
    side: &FaceSideTopo,
) -> (f64, f64) {
    let nc = ctx.mesh.num_cells();
    let nf = ctx.mesh.faces().len();
    let faces = ctx.mesh.faces();
    let vol = ctx.mesh.cell_volumes()[cell];
    let tot0 = ctx.tot_l0[group * nc + cell];
    let tot2 = ctx.tot_l2[group * nc + cell];
    let gf = group * nf + face_idx;
    let sgn_f = if faces[face_idx].owner == cell {
        1.0
    } else {
        -1.0
    };
    let j_f0 = sgn_f * ctx.face_j0[gf];
    let j_f2 = sgn_f * ctx.face_j2[gf];

    if let Some(opp_idx) = side.opp_face_idx {
        let g_opp = group * nf + opp_idx;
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
        // Lateral triangular face in 3D Hex-Z: axial leakage is transverse, plus half of 2D lateral divergence.
        let mut ax0 = 0.0_f64;
        let mut ax2 = 0.0_f64;
        for cf in &ctx.topo.cell_faces[cell] {
            if cf.is_axial {
                let sgn = if cf.is_owner { 1.0 } else { -1.0 };
                let gc = group * nf + cf.face_idx;
                ax0 += faces[cf.face_idx].area_cm2 * sgn * ctx.face_j0[gc];
                ax2 += faces[cf.face_idx].area_cm2 * sgn * ctx.face_j2[gc];
            }
        }
        ax0 /= vol;
        ax2 /= vol;
        let lat0 = tot0 - ax0;
        let lat2 = tot2 - ax2;
        (ax0 + 0.5 * lat0, ax2 + 0.5 * lat2)
    } else {
        // Pure 2D triangular face: half of planar divergence plus optional Bz^2 term.
        let bz2 = ctx.mesh.axial_buckling_sq().unwrap_or(0.0);
        let idx = cell * ctx.xs.n_groups + group;
        let bz0 = ctx.xs.d0[idx] * bz2 * ctx.phi0_hat[group * nc + cell];
        let bz2_term = ctx.xs.d2[idx] * bz2 * ctx.phi2[group * nc + cell];
        let lat0 = tot0 - bz0;
        let lat2 = tot2 - bz2_term;
        (bz0 + 0.5 * lat0, bz2_term + 0.5 * lat2)
    }
}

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
    let rel_st = (xs.sig_t[ii] - xs.sig_t[jj]).abs() / xs.sig_t[ii].max(xs.sig_t[jj]).max(1.0e-30);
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
    let scaled_val = |other: usize| -> f64 {
        let do_val = d_arr[other * ng + group].max(1.0e-30);
        val_fn(other) * (di / do_val)
    };
    let one_sided_smooth =
        |c1: usize, r1: f64, c2_opt: Option<(usize, f64)>, dir: f64| -> [f64; 3] {
            let y1 = scaled_val(c1);
            let lin = [yi, dir * (y1 - yi) / (1.0 + r1), 0.0];
            if let Some((c2, r2)) = c2_opt {
                let w12 = material_similarity_weight(ctx.xs, c1, c2, group);
                let y2 = scaled_val(c2);
                let quad = one_sided_quadratic_moments(yi, y1, r1, y2, r2, dir);
                [yi, w12 * quad[1] + (1.0 - w12) * lin[1], w12 * quad[2]]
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
            let wl = material_similarity_weight(ctx.xs, cell, *l_cell, group);
            let wr = material_similarity_weight(ctx.xs, cell, r_cell, group);
            let yl = scaled_val(*l_cell);
            let yr = scaled_val(r_cell);
            let c2_c =
                f64::midpoint((yl - yi) / (1.0 + rl), (yr - yi) / (1.0 + rr)) / (1.0 + rl + rr);
            let c1_c = (yr - yi) / (1.0 + rr) - (1.0 + 2.0 * rr) * c2_c;
            let m_c = [yi, c1_c, c2_c];
            let m_lo = one_sided_smooth(*l_cell, *rl, side.back2_cell, -1.0);
            let m_ro = one_sided_smooth(r_cell, rr, side.fwd2_cell, 1.0);
            let wc = wl * wr;
            let wlo = wl * (1.0 - wr);
            let wro = (1.0 - wl) * wr;
            let wflat = (1.0 - wl) * (1.0 - wr);
            [
                wc * m_c[0] + wlo * m_lo[0] + wro * m_ro[0] + wflat * yi,
                wc * m_c[1] + wlo * m_lo[1] + wro * m_ro[1],
                wc * m_c[2] + wlo * m_lo[2] + wro * m_ro[2],
            ]
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let wr = material_similarity_weight(ctx.xs, cell, r_cell, group);
            let yr = scaled_val(r_cell);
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
            let wl = material_similarity_weight(ctx.xs, cell, *l_cell, group);
            let yl = scaled_val(*l_cell);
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
    is_neighbor: bool,
    l0_cell_buf: &[f64],
    l2_cell_buf: &[f64],
) -> NemNode1d {
    let nc = ctx.mesh.num_cells();
    let ng = ctx.xs.n_groups;
    let idx = cell * ng + group;
    let sig_t = ctx.xs.sig_t[idx];
    let sig_s0_gg = ctx.xs.sig_s0_cells[cell].diag_entry(group);
    let sig_r = sig_t - sig_s0_gg;
    let mut q0_moments = build_cell_source_moments(ctx, cell, group, side);

    let (mut l0_moments, mut l2_moments) = match ctx.tl_order {
        TransverseLeakageOrder::Flat => {
            let (l0, l2) = cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
            ([l0, 0.0, 0.0], [l2, 0.0, 0.0])
        }
        TransverseLeakageOrder::Quadratic => {
            if side.is_axial {
                let m0 =
                    reconstruct_tl_moments(ctx, cell, group, side, &ctx.xs.d0, &|c| l0_cell_buf[c]);
                let m2 = if ctx.mode == TransportMode::TransportSp3 {
                    reconstruct_tl_moments(ctx, cell, group, side, &ctx.xs.d2, &|c| l2_cell_buf[c])
                } else {
                    [0.0; 3]
                };
                (m0, m2)
            } else {
                let (l0, l2) = cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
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
        phi0_hat: ctx.phi0_hat[group * nc + cell],
        phi2: ctx.phi2[group * nc + cell],
        q0_moments,
        l0_moments,
        l2_moments,
    }
}

#[derive(Clone, Copy, Default)]
struct FaceDhatEval {
    active: bool,
    is_interior: bool,
    delta_tau0: f64,
    d_hat0: f64,
    d_hat2: f64,
    d_hat20: f64,
    dh_bnd0: f64,
    dh_bnd2: f64,
    dh_bnd20: f64,
    face_j0: f64,
    face_j2: f64,
    err_max: f64,
    ref_abs: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "computes damped D_hat update and zero-crossing-safe phi2 split for one interior face"
)]
fn eval_interior_face_dhat(
    gf: usize,
    area: f64,
    phi_ij: (f64, f64, f64, f64),
    j_nem: TwoNodeSp3Current,
    dhat: &DhatState,
    omega: f64,
    r_max: f64,
    enforce_clamp: bool,
) -> FaceDhatEval {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let t0 = dhat.tau0[gf];
    let t2 = dhat.tau2[gf];
    let t0_cur = t0 + dhat.delta_tau0[gf];

    let j0_nli = (t0_cur - dhat.d_hat0[gf]) * p0_i - (t0_cur + dhat.d_hat0[gf]) * p0_j;
    let j2_nli = (t2 + dhat.delta_tau2[gf] - dhat.d_hat2[gf]) * p2_i
        - (t2 + dhat.delta_tau2[gf] + dhat.d_hat2[gf]) * p2_j
        - dhat.d_hat20[gf] * (p0_i + p0_j);
    let err0 = (area * j_nem.j0 - j0_nli).abs();
    let err2 = (area * j_nem.j2 - j2_nli).abs();

    let s0 = p0_i + p0_j;
    let d0 = p0_i - p0_j;
    let aj0 = area * j_nem.j0;
    let safe_r = r_max.clamp(0.5, 0.98);
    let dt0_tgt = if s0.abs() > 1.0e-30 {
        let mut req_t = t0;
        let denom_j = 2.0 * p0_j - (1.0 - safe_r) * s0;
        if denom_j > 1.0e-30 && -aj0 > req_t * denom_j {
            req_t = req_t.max(-aj0 / denom_j);
        }
        let denom_i = 2.0 * p0_i - (1.0 - safe_r) * s0;
        if denom_i > 1.0e-30 && aj0 > req_t * denom_i {
            req_t = req_t.max(aj0 / denom_i);
        }
        (req_t - t0).clamp(0.0, 10.0 * t0)
    } else {
        0.0
    };
    let t0_tgt = t0 + dt0_tgt;
    let diff0 = t0_tgt * d0 - aj0;
    let lim0 = safe_r * t0_tgt;
    let dh0_tgt = if s0.abs() > 1.0e-30 {
        let raw = diff0 / s0;
        if enforce_clamp {
            raw.clamp(-lim0, lim0)
        } else {
            raw.clamp(-2.0 * t0_tgt, 2.0 * t0_tgt)
        }
    } else {
        0.0
    };

    let s2 = p2_i + p2_j;
    let d2 = p2_i - p2_j;
    let diff2 = t2 * d2 - area * j_nem.j2;
    let lim2 = r_max * t2;
    let reg2 = (0.05 * s0) * (0.05 * s0) + 1.0e-60;
    let w2 = (s2 * s2) / (s2 * s2 + reg2);
    let dh2_tgt = if s2.abs() > 1.0e-30 {
        (w2 * diff2 / s2).clamp(-lim2, lim2)
    } else {
        0.0
    };
    let dh20_tgt = if s0.abs() > 1.0e-30 {
        let raw20 = (diff2 - dh2_tgt * s2) / s0;
        if enforce_clamp {
            raw20.clamp(-t0, t0)
        } else {
            raw20.clamp(-2.0 * t0, 2.0 * t0)
        }
    } else {
        0.0
    };

    FaceDhatEval {
        active: true,
        is_interior: true,
        delta_tau0: (1.0 - omega) * dhat.delta_tau0[gf] + omega * dt0_tgt,
        d_hat0: (1.0 - omega) * dhat.d_hat0[gf] + omega * dh0_tgt,
        d_hat2: (1.0 - omega) * dhat.d_hat2[gf] + omega * dh2_tgt,
        d_hat20: (1.0 - omega) * dhat.d_hat20[gf] + omega * dh20_tgt,
        face_j0: j_nem.j0,
        face_j2: j_nem.j2,
        err_max: err0.max(err2),
        ref_abs: aj0.abs(),
        ..FaceDhatEval::default()
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "computes damped boundary nodal correction matching FVM Marshak baseline"
)]
fn eval_boundary_face_dhat(
    gf: usize,
    area: f64,
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
    j_nem: TwoNodeSp3Current,
    dhat: &DhatState,
    omega: f64,
) -> Result<FaceDhatEval, SolverErr> {
    let (jfvm0, jfvm2, h00, h22) =
        fvm_boundary_current_and_diag(mode, bc, xs, cell_grp, d_own, p0_i, p2_i)?;
    let j0_nli = area * (jfvm0 + dhat.dh_bnd0[gf] * p0_i);
    let j2_nli = area * (jfvm2 + dhat.dh_bnd2[gf] * p2_i + dhat.dh_bnd20[gf] * p0_i);
    let err0 = (area * j_nem.j0 - j0_nli).abs();
    let err2 = (area * j_nem.j2 - j2_nli).abs();

    let (group, cell) = cell_grp;
    let idx = cell * xs.n_groups + group;
    let scale0 = (xs.d0[idx] / d_own).max(h00).max(1.0e-6);
    let scale2 = (xs.d2[idx] / d_own).max(h22).max(1.0e-6);
    let upper0 = 20.0 * scale0;
    let upper2 = 20.0 * scale2;
    let lower0 = if h00 <= 1.0e-30 {
        0.0
    } else {
        -(h00 + 4.0 * scale0)
    };
    let lower2 = if h22 <= 1.0e-30 {
        0.0
    } else {
        -(h22 + 4.0 * scale2)
    };

    let dj0 = j_nem.j0 - jfvm0;
    let dj2 = j_nem.j2 - jfvm2;
    let tgt0 = if p0_i.abs() > 1.0e-30 {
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
    let tgt20 = if p0_i.abs() > 1.0e-30 {
        ((dj2 - tgt2 * p2_i) / p0_i).clamp(-upper0, upper0)
    } else {
        0.0
    };

    Ok(FaceDhatEval {
        active: true,
        is_interior: false,
        dh_bnd0: (1.0 - omega) * dhat.dh_bnd0[gf] + omega * tgt0,
        dh_bnd2: (1.0 - omega) * dhat.dh_bnd2[gf] + omega * tgt2,
        dh_bnd20: (1.0 - omega) * dhat.dh_bnd20[gf] + omega * tgt20,
        face_j0: j_nem.j0,
        face_j2: j_nem.j2,
        err_max: err0.max(err2),
        ref_abs: (area * j_nem.j0).abs(),
        ..FaceDhatEval::default()
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "evaluates nodal current and D_hat update for one face in group g"
)]
fn eval_one_face_dhat(
    cfg: &TrigonalNemConfig,
    ctx: &CellNodalContext<'_>,
    dhat: &DhatState,
    g: usize,
    f_idx: usize,
    f: &FaceDescriptor,
    l0_buf: &[f64],
    l2_buf: &[f64],
    enforce_clamp: bool,
) -> Result<FaceDhatEval, SolverErr> {
    if f.area_cm2 == 0.0 {
        return Ok(FaceDhatEval::default());
    }
    let side_o = &ctx.topo.owner_side[f_idx];
    let active = match cfg.axis_mode {
        NodalAxisMode::Full3d => true,
        NodalAxisMode::AxialOnly => side_o.is_axial,
        NodalAxisMode::RadialOnly => !side_o.is_axial,
    };
    if !active {
        return Ok(FaceDhatEval::default());
    }
    let nf = dhat.n_faces;
    let gf = g * nf + f_idx;
    let o_node = build_node_1d(ctx, f.owner, g, f_idx, side_o, false, l0_buf, l2_buf);
    let p0_i = o_node.phi0_hat;
    let p2_i = o_node.phi2;
    match &f.kind {
        FaceKind::Interior { neighbor, .. } => {
            let n_side = ctx.topo.neighbor_side[f_idx].as_ref().ok_or_else(|| {
                SolverErr::InvalidInput("missing neighbor side topology".to_string())
            })?;
            let n_node = build_node_1d(ctx, *neighbor, g, f_idx, n_side, true, l0_buf, l2_buf);
            let cached = ctx
                .statics
                .and_then(|sc| Some((sc.get(f_idx, false, g)?, sc.get(f_idx, true, g)?)));
            let j_nem = match (cfg.mode, cached) {
                (TransportMode::TransportSp3, Some((s_own, s_nei))) => two_node_from_interfaces(
                    &node_interface_from_statics(&o_node, s_own, true),
                    &node_interface_from_statics(&n_node, s_nei, false),
                )?,
                (TransportMode::TransportSp3, None) => {
                    solve_two_node_sp3_current(&o_node, &n_node)?
                }
                (TransportMode::DiffusionP1, _) => solve_two_node_p1_current(&o_node, &n_node),
            };
            Ok(eval_interior_face_dhat(
                gf,
                f.area_cm2,
                (p0_i, n_node.phi0_hat, p2_i, n_node.phi2),
                j_nem,
                dhat,
                cfg.d_hat_damping,
                cfg.d_hat_max_ratio,
                enforce_clamp,
            ))
        }
        FaceKind::Boundary(bc) => {
            let cached = ctx.statics.and_then(|sc| sc.get(f_idx, false, g));
            let j_nem = match cfg.mode {
                TransportMode::TransportSp3 => match cached {
                    Some(s_own) => boundary_from_interface(
                        &node_interface_from_statics(&o_node, s_own, true),
                        bc,
                        g,
                        ctx.xs.n_groups,
                    )?,
                    None => solve_boundary_sp3_current(&o_node, bc, g, ctx.xs.n_groups)?,
                },
                TransportMode::DiffusionP1 => solve_boundary_p1_current(&o_node, bc, g)?,
            };
            eval_boundary_face_dhat(
                gf,
                f.area_cm2,
                cfg.mode,
                bc,
                ctx.xs,
                (g, f.owner),
                f.d_owner_cm,
                p0_i,
                p2_i,
                j_nem,
                dhat,
                cfg.d_hat_damping,
            )
        }
    }
}

#[inline]
fn apply_face_dhat_eval(gf: usize, ev: &FaceDhatEval, dhat: &mut DhatState) {
    if !ev.active {
        return;
    }
    if ev.is_interior {
        dhat.delta_tau0[gf] = ev.delta_tau0;
        dhat.d_hat0[gf] = ev.d_hat0;
        dhat.d_hat2[gf] = ev.d_hat2;
        dhat.delta_tau2[gf] = 0.0;
        dhat.d_hat20[gf] = ev.d_hat20;
    } else {
        dhat.dh_bnd0[gf] = ev.dh_bnd0;
        dhat.dh_bnd2[gf] = ev.dh_bnd2;
        dhat.dh_bnd20[gf] = ev.dh_bnd20;
    }
    dhat.face_j0[gf] = ev.face_j0;
    dhat.face_j2[gf] = ev.face_j2;
}

#[allow(
    clippy::too_many_arguments,
    reason = "computes cell-wise total leakages and planar transverse-leakage buffers per group"
)]
fn compute_group_leakages(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    face_j0: &[f64],
    face_j2: &[f64],
    phi0_hat: &[f64],
    phi2: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    let faces = mesh.faces();
    let nf = faces.len();
    let vols = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);

    let mut tot_l0 = vec![0.0_f64; ng * nc];
    let mut tot_l2 = vec![0.0_f64; ng * nc];
    let mut ax_tl0 = vec![0.0_f64; ng * nc];
    let mut ax_tl2 = vec![0.0_f64; ng * nc];

    for g in 0..ng {
        for (cell, &vol) in vols.iter().enumerate().take(nc) {
            let mut sum0 = 0.0_f64;
            let mut sum2 = 0.0_f64;
            let mut lat0 = 0.0_f64;
            let mut lat2 = 0.0_f64;
            for cf in &topo.cell_faces[cell] {
                let sgn = if cf.is_owner { 1.0 } else { -1.0 };
                let gf = g * nf + cf.face_idx;
                let f_area = faces[cf.face_idx].area_cm2;
                let a0 = f_area * sgn * face_j0[gf];
                let a2 = f_area * sgn * face_j2[gf];
                sum0 += a0;
                sum2 += a2;
                if !cf.is_axial {
                    lat0 += a0;
                    lat2 += a2;
                }
            }
            let idx = cell * ng + g;
            let gc = g * nc + cell;
            let bz0 = xs.d0[idx] * bz2 * phi0_hat[gc];
            let bz2_v = xs.d2[idx] * bz2 * phi2[gc];
            tot_l0[gc] = sum0 / vol + bz0;
            tot_l2[gc] = if mode == TransportMode::TransportSp3 {
                sum2 / vol + bz2_v
            } else {
                0.0
            };
            ax_tl0[gc] = lat0 / vol + bz0;
            ax_tl2[gc] = if mode == TransportMode::TransportSp3 {
                lat2 / vol + bz2_v
            } else {
                0.0
            };
        }
    }
    (tot_l0, tot_l2, ax_tl0, ax_tl2)
}

fn split_flux_moments(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    phi: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut phi0_scalar = vec![0.0_f64; ng * nc];
    let mut phi0_hat = vec![0.0_f64; ng * nc];
    let mut phi2 = vec![0.0_f64; ng * nc];
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for g in 0..ng {
        let xg = &phi[g * dof_g..(g + 1) * dof_g];
        let out_off = g * nc;
        match mode {
            TransportMode::TransportSp3 => {
                for i in 0..nc {
                    let p0h = xg[2 * i];
                    let p2 = xg[2 * i + 1];
                    phi0_hat[out_off + i] = p0h;
                    phi2[out_off + i] = p2;
                    phi0_scalar[out_off + i] = p0h - 2.0 * p2;
                }
            }
            TransportMode::DiffusionP1 => {
                for i in 0..nc {
                    let p0 = xg[i];
                    phi0_hat[out_off + i] = p0;
                    phi0_scalar[out_off + i] = p0;
                }
            }
        }
    }
    (phi0_scalar, phi0_hat, phi2)
}

#[allow(
    clippy::too_many_arguments,
    reason = "performs one full nonlinear nodal-equivalence D_hat update across all groups and faces"
)]
fn perform_dhat_update(
    cfg: &TrigonalNemConfig,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    scat_flat: &FlatScatter,
    phi: &[f64],
    keff: f64,
    dhat: &mut DhatState,
    face_evals: &mut [FaceDhatEval],
    enforce_clamp: bool,
) -> Result<f64, SolverErr> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    let faces = mesh.faces();
    let nf = faces.len();

    let (phi0_scalar, phi0_hat, phi2) = split_flux_moments(cfg.mode, nc, ng, phi);
    if dhat.statics.is_none() && cfg.mode == TransportMode::TransportSp3 {
        dhat.statics = NemStaticsCache::build(mesh, xs, topo);
    }
    let statics = dhat.statics.take();
    dhat.refresh_nli_currents(cfg.mode, mesh, xs, phi)?;
    let nli_j0 = dhat.face_j0.clone();
    let nli_j2 = dhat.face_j2.clone();
    let (tot_l0, tot_l2, ax_tl0, ax_tl2) =
        compute_group_leakages(cfg.mode, mesh, xs, topo, &nli_j0, &nli_j2, &phi0_hat, &phi2);

    let ctx = CellNodalContext {
        mode: cfg.mode,
        mesh,
        xs,
        topo,
        scat_flat,
        tl_order: cfg.tl_order,
        keff,
        phi0_scalar: &phi0_scalar,
        phi0_hat: &phi0_hat,
        phi2: &phi2,
        tot_l0: &tot_l0,
        tot_l2: &tot_l2,
        face_j0: &nli_j0,
        face_j2: &nli_j2,
        statics: statics.as_ref(),
    };

    let mut max_err = 0.0_f64;
    let mut max_ref = 1.0e-30_f64;

    for g in 0..ng {
        let l0_buf = &ax_tl0[g * nc..(g + 1) * nc];
        let l2_buf = &ax_tl2[g * nc..(g + 1) * nc];
        if nf >= 1024 && face_evals.len() >= nf {
            let eval_slice = &mut face_evals[..nf];
            let dhat_ro: &DhatState = dhat;
            eval_slice.par_iter_mut().enumerate().try_for_each(
                |(f_idx, out)| -> Result<(), SolverErr> {
                    *out = eval_one_face_dhat(
                        cfg,
                        &ctx,
                        dhat_ro,
                        g,
                        f_idx,
                        &faces[f_idx],
                        l0_buf,
                        l2_buf,
                        enforce_clamp,
                    )?;
                    Ok(())
                },
            )?;
            for (f_idx, ev) in eval_slice.iter().enumerate() {
                apply_face_dhat_eval(g * nf + f_idx, ev, dhat);
                max_err = max_err.max(ev.err_max);
                max_ref = max_ref.max(ev.ref_abs);
            }
        } else {
            for (f_idx, f) in faces.iter().enumerate() {
                let ev = eval_one_face_dhat(
                    cfg,
                    &ctx,
                    dhat,
                    g,
                    f_idx,
                    f,
                    l0_buf,
                    l2_buf,
                    enforce_clamp,
                )?;
                apply_face_dhat_eval(g * nf + f_idx, &ev, dhat);
                max_err = max_err.max(ev.err_max);
                max_ref = max_ref.max(ev.ref_abs);
            }
        }
    }
    dhat.statics = statics;
    Ok(max_err / max_ref)
}

struct Nem1gCmfdAccel {
    n_cells: usize,
    n_groups: usize,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    cell_volumes: Vec<f64>,
    bz2: f64,
    scat_col: Vec<f64>,
    sum_s_unw: Vec<f64>,
    chi_1g: Vec<f64>,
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

/// `BiCGSTAB` cap of an offloaded 1G eigensolve (the CMFD default `coarse_max_inner`: Jacobi
/// preconditioning needs more iterations than the CPU path's `ILU(0)`).
const NEM_OFFLOAD_MAX_INNER: usize = 500;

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

impl Nem1gCmfdAccel {
    fn new(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        pattern: &MeshSparsityPattern,
        slots: &NemSparsitySlots,
    ) -> Self {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let nnz = pattern.indices().len();
        let mut scat_col = vec![0.0_f64; nc * ng];
        let mut sum_s_unw = vec![0.0_f64; nc];
        let mut chi_1g = vec![0.0_f64; nc];
        for (i, s0_i) in xs.sig_s0_cells.iter().enumerate() {
            let off = i * ng;
            let mut sum_chi = 0.0_f64;
            for g in 0..ng {
                sum_chi += xs.chi[off + g];
                let (rs, re) = csr_row_range(&s0_i.indptr, g);
                for (&col, &val) in s0_i.indices[rs..re].iter().zip(&s0_i.values[rs..re]) {
                    scat_col[off + u32_to_usize(col)] += val;
                    sum_s_unw[i] += val;
                }
            }
            chi_1g[i] = sum_chi;
        }
        Self {
            n_cells: nc,
            n_groups: ng,
            indptr: pattern.indptr().to_vec(),
            indices: pattern.indices().to_vec(),
            diag_slots: slots.diag_slots.clone(),
            cell_volumes: mesh.cell_volumes().to_vec(),
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            scat_col,
            sum_s_unw,
            chi_1g,
            values: vec![0.0_f64; nnz],
            lu: vec![0.0_f64; nnz],
            inv_diag: vec![0.0_f64; nc],
            is_ilu: false,
            shifted_lu: vec![0.0_f64; nnz],
            shifted_inv_diag: vec![0.0_f64; nc],
            shifted_is_ilu: false,
            phi_raw: vec![0.0_f64; nc],
            phi_pos: vec![0.0_f64; nc],
            sig_r: vec![0.0_f64; nc],
            sig_bz: vec![0.0_f64; nc],
            d_1g: vec![0.0_f64; nc],
            diag_f: vec![0.0_f64; nc],
            c_phi: vec![0.0_f64; nc],
            c_q: vec![0.0_f64; nc],
            c_phi_t: vec![0.0_f64; nc],
            c_q_t: vec![0.0_f64; nc],
            c_rhs: vec![0.0_f64; nc],
            c_mv: vec![0.0_f64; nc],
            c_diag: vec![0.0_f64; nc],
            krylov: NemKrylovScratch::new(nc),
        }
    }

    fn collapse_cells(
        &mut self,
        xs: &MacroXsField,
        mode: TransportMode,
        phi: &[f64],
        flux_floor: f64,
    ) {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let count_f = usize_to_f64(ng);
        for i in 0..nc {
            let xs_base = i * ng;
            let (mut sum_p0, mut sum_st, mut sum_scat, mut sum_d0, mut sum_d0h, mut sum_nsf) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for g in 0..ng {
                let idx = xs_base + g;
                let g_off = g * dof_g;
                let (p0, p0h) = match mode {
                    TransportMode::TransportSp3 => {
                        let h = phi[g_off + 2 * i];
                        (h - 2.0 * phi[g_off + 2 * i + 1], h)
                    }
                    TransportMode::DiffusionP1 => (phi[g_off + i], phi[g_off + i]),
                };
                sum_p0 += p0;
                sum_st += xs.sig_t[idx] * p0;
                sum_scat += self.scat_col[idx] * p0;
                sum_d0 += xs.d0[idx] * p0;
                if self.bz2 != 0.0 {
                    sum_d0h += xs.d0[idx] * p0h;
                }
                sum_nsf += xs.nu_sig_f[idx] * p0;
            }
            self.phi_raw[i] = sum_p0;
            let (pos, sr, d, sbz, nsf) = if sum_p0 > flux_floor {
                let d_val = sum_d0 / sum_p0;
                let d_safe = if d_val > 0.0 && d_val.is_finite() {
                    d_val
                } else {
                    xs.d0[xs_base..xs_base + ng].iter().sum::<f64>() / count_f
                };
                let sbz_v = if self.bz2 == 0.0 {
                    0.0
                } else {
                    self.bz2 * sum_d0h / sum_p0
                };
                (
                    sum_p0,
                    (sum_st - sum_scat) / sum_p0,
                    d_safe,
                    sbz_v,
                    sum_nsf / sum_p0,
                )
            } else {
                let uw_st: f64 = xs.sig_t[xs_base..xs_base + ng].iter().sum();
                let uw_d0: f64 = xs.d0[xs_base..xs_base + ng].iter().sum::<f64>() / count_f;
                let uw_nsf: f64 = xs.nu_sig_f[xs_base..xs_base + ng].iter().sum();
                (
                    flux_floor,
                    (uw_st - self.sum_s_unw[i]) / count_f,
                    uw_d0,
                    self.bz2 * uw_d0,
                    uw_nsf / count_f,
                )
            };
            self.phi_pos[i] = pos;
            self.sig_r[i] = sr;
            self.d_1g[i] = d;
            self.sig_bz[i] = sbz;
            self.diag_f[i] = self.cell_volumes[i] * nsf * self.chi_1g[i];
        }
    }

    fn assemble_matrix(
        &mut self,
        mesh: &dyn GeometryEngine,
        slots: &NemSparsitySlots,
        face_j0: &[f64],
        od_damping: f64,
    ) {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let faces = mesh.faces();
        let nf = faces.len();
        self.values.fill(0.0);
        for (i, (&vol, &ds)) in self.cell_volumes.iter().zip(&self.diag_slots).enumerate() {
            self.values[ds] += vol * (self.sig_r[i] + self.sig_bz[i]);
        }
        let phi_max = self.phi_pos.iter().copied().fold(0.0_f64, f64::max);
        let safe_floor = (1.0e-10 * phi_max).max(1.0e-30);
        for (f_idx, (f, slot)) in faces.iter().zip(&slots.face_slots).enumerate() {
            if f.area_cm2 <= 0.0 {
                continue;
            }
            let mut j0_sum = 0.0_f64;
            for g in 0..ng {
                j0_sum += face_j0[g * nf + f_idx];
            }
            let aj = f.area_cm2 * j0_sum;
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
                    let i = f.owner;
                    let j = *neighbor;
                    let phi_i = self.phi_pos[i];
                    let phi_j = self.phi_pos[j];
                    let h_f = f.d_owner_cm + *d_neighbor_cm;
                    let d_i = self.d_1g[i] + 0.25 * od_damping * h_f;
                    let d_j = self.d_1g[j] + 0.25 * od_damping * h_f;
                    let tau_c = f.area_cm2 / (f.d_owner_cm / d_i + *d_neighbor_cm / d_j);
                    let raw_dh = (tau_c * (phi_i - phi_j) - aj) / (phi_i + phi_j);
                    let dh = if phi_i < safe_floor || phi_j < safe_floor {
                        raw_dh.clamp(-0.95 * tau_c, 0.95 * tau_c)
                    } else {
                        raw_dh
                    };
                    self.values[*k_ii] += tau_c - dh;
                    self.values[*k_jj] += tau_c + dh;
                    self.values[*k_ij] -= tau_c + dh;
                    self.values[*k_ji] -= tau_c - dh;
                }
                (FaceKind::Boundary(_), NemFaceSlots::Boundary { k_ii }) => {
                    let phi_i = self.phi_pos[f.owner];
                    let ah_b = if phi_i < safe_floor {
                        let h_diff = f.area_cm2
                            * (self.d_1g[f.owner] / self.cell_volumes[f.owner].cbrt().max(1.0));
                        (aj / safe_floor).clamp(0.0, 100.0 * h_diff.max(1.0))
                    } else {
                        aj / phi_i
                    };
                    self.values[*k_ii] += ah_b;
                }
                _ => {}
            }
        }
        let _ = nc;
    }

    fn solve_linear_1g(
        &mut self,
        inv_ks: Option<f64>,
        tol: f64,
        max_inner: usize,
        gmres_restart: usize,
        use_x0: bool,
    ) -> Result<(), SolverErr> {
        let nc = self.n_cells;
        let (lu, inv_d, is_ilu, shift) = if let Some(iks) = inv_ks {
            self.shifted_is_ilu = factor_ilu0_1g(
                nc,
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
                Some((&self.diag_slots[..], &self.diag_f[..], iks)),
            )
        } else {
            if !self.is_ilu && self.inv_diag.iter().all(|&v| v == 0.0) {
                self.is_ilu = factor_ilu0_1g(
                    nc,
                    &self.indptr,
                    &self.indices,
                    &self.diag_slots,
                    &self.values,
                    None,
                    &mut self.lu,
                    &mut self.inv_diag,
                );
            }
            (&self.lu[..], &self.inv_diag[..], self.is_ilu, None)
        };
        let indptr = &self.indptr;
        let indices = &self.indices;
        let diag_slots = &self.diag_slots;
        let values = &self.values;
        let mut apply_a = |v: &[f64], out: &mut [f64]| {
            csr_1g_matvec(nc, indptr, indices, values, shift, v, out);
        };
        let mut apply_p = |r: &[f64], z: &mut [f64]| {
            apply_ilu0_1g(nc, indptr, indices, diag_slots, lu, inv_d, is_ilu, r, z);
        };
        let x0 = if use_x0 { Some(&self.c_phi[..]) } else { None };
        let res = bicgstab_nem_inplace(
            nc,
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
            Err(SolverErr::NonConverged(_)) => {
                let restart = gmres_restart.clamp(10, 20);
                let gm = self.krylov.ensure_gmres(nc, restart);
                gmres_nem_inplace(
                    nc,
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

    fn solve_eigen_1g(
        &mut self,
        k_init: f64,
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, SolverErr> {
        let nc = self.n_cells;
        self.is_ilu = factor_ilu0_1g(
            nc,
            &self.indptr,
            &self.indices,
            &self.diag_slots,
            &self.values,
            None,
            &mut self.lu,
            &mut self.inv_diag,
        );
        self.c_phi.copy_from_slice(&self.phi_pos);
        for (dst, (&df, &p)) in self.c_q.iter_mut().zip(self.diag_f.iter().zip(&self.c_phi)) {
            *dst = df * p;
        }
        let q0_norm = dot(&self.c_q, &self.c_q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(SolverErr::NonConverged(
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
            nc,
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
        if res0 <= (tol * 0.1).min(1.0e-11) {
            return Ok(k_init);
        }

        let mut k = k_init;
        let mut k_prev = k_init;
        let inner_floor = (tol * 0.01).clamp(1.0e-13, 1.0e-4);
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
                    return Err(SolverErr::NonConverged(
                        "1G coarse warmup non-positive".to_string(),
                    ));
                }
                qq_t / qq
            } else {
                self.wielandt_step_1g(k, k_prev, inner_tol, max_inner, gmres_restart)?
            };
            let qt_norm = dot(&self.c_q_t, &self.c_q_t).sqrt();
            if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
                return Err(SolverErr::NonConverged(
                    "1G coarse fission collapsed".to_string(),
                ));
            }
            for i in 0..nc {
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
            if dk <= tol * k.max(1.0) && dq <= tol {
                return Ok(k);
            }
        }
        Ok(k)
    }

    fn wielandt_step_1g(
        &mut self,
        k: f64,
        k_prev: f64,
        inner_tol: f64,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<f64, SolverErr> {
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
            return Err(SolverErr::NonConverged(
                "1G coarse fallback non-positive".to_string(),
            ));
        }
        Ok(qq_t / qq)
    }

    fn prolong_into(&self, mode: TransportMode, omega: f64, phi: &mut [f64]) -> bool {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let mut vol_sum_new = 0.0_f64;
        let mut vol_sum_old = 0.0_f64;
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            vol_sum_new += vol * self.c_phi[i];
            vol_sum_old += vol * self.phi_pos[i];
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
        if nonpos * 4 > nc {
            return false;
        }
        for i in 0..nc {
            let old_v = self.phi_pos[i];
            let new_v = self.c_phi[i] * scale;
            let raw_ratio = if old_v > 1.0e-30 && new_v > 0.0 && new_v.is_finite() {
                (new_v / old_v).clamp(0.1, 10.0)
            } else {
                1.0
            };
            let ratio = 1.0 + omega * (raw_ratio - 1.0);
            for g in 0..ng {
                let g_off = g * dof_g;
                match mode {
                    TransportMode::TransportSp3 => {
                        phi[g_off + 2 * i] *= ratio;
                        phi[g_off + 2 * i + 1] *= ratio;
                    }
                    TransportMode::DiffusionP1 => phi[g_off + i] *= ratio,
                }
            }
        }
        true
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "executes one zero-alloc 1G-CMFD condensation, eigensolve, and prolongation step"
    )]
    fn step(
        &mut self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        mode: TransportMode,
        slots: &NemSparsitySlots,
        phi: &mut [f64],
        k_cur: f64,
        face_j0: &[f64],
        coarse_tol: f64,
        max_outer: usize,
        omega: f64,
        max_inner: usize,
        gmres_restart: usize,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> (f64, bool) {
        self.collapse_cells(xs, mode, phi, 1.0e-30);
        self.assemble_matrix(mesh, slots, face_j0, 0.05);
        let offloaded =
            offload.and_then(|o| self.offload_eigen_1g(o, k_cur, coarse_tol, max_outer));
        let solved = match offloaded {
            Some(k_cmfd) => Ok(k_cmfd),
            None => self.solve_eigen_1g(k_cur, coarse_tol, max_outer, max_inner, gmres_restart),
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
            n: self.n_cells,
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

fn cmfd_adaptive_schedule(outer_rel: f64, fiss_tol: f64) -> (f64, usize) {
    let min_tol = (fiss_tol * 0.1).min(1.0e-3);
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
        (ct, 100)
    }
}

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
    xs: &MacroXsField,
) -> NodalOperator {
    NodalOperator {
        mode: config.mode,
        n_cells,
        n_groups,
        delayed_groups: xs.delayed_groups,
        cell_volumes,
        within_group,
        preconds,
        adjoint: OnceLock::new(),
        scat_flat,
        has_upscatter,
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

/// Level 2 Trigonal-Z Nodal SP3 & P1 solver driving Nonlinear Nodal-Equivalence Iteration (NLI)
/// atop `GeometryEngine` (`HexZMesh` / `Hex2dMesh` / `RzMesh`) and `NodalOperator`.
#[derive(Clone, Debug)]
pub struct TrigonalNemSolver {
    config: TrigonalNemConfig,
}

impl TrigonalNemSolver {
    /// Creates a new [`TrigonalNemSolver`] with the specified configuration.
    #[must_use]
    pub fn new(config: TrigonalNemConfig) -> Self {
        Self { config }
    }

    /// Returns a copy of the solver configuration.
    #[must_use]
    pub fn config(&self) -> TrigonalNemConfig {
        self.config
    }

    /// Solves the nonlinear nodal-equivalence (NLI) multi-group eigenvalue problem on `mesh` and `xs`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if `mesh`, `xs`, `config`, or `tol` fail validation or iterations fail to converge.
    pub fn solve_eigenvalue(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<NodalEigenSolution, SolverErr> {
        self.solve_eigenvalue_with_guess(mesh, xs, tol, None)
    }

    /// Solves the nonlinear nodal-equivalence (NLI) eigenvalue problem starting from an optional
    /// warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_with_guess(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<NodalEigenSolution, SolverErr> {
        self.solve_eigenvalue_offload(mesh, xs, tol, guess, None)
    }

    /// [`Self::solve_eigenvalue_with_guess`] with the cell-level 1G CMFD eigensolves of the NLI
    /// cycles offered to `offload` (a device coarse solver: the coarse algorithm with Jacobi
    /// `BiCGSTAB`); a declined, failed or broken-down offloaded solve falls back to the CPU
    /// `ILU(0)` solve of that cycle. The accelerator only steers the NLI iteration: the converged
    /// nodal eigenpair is the CPU one within the outer tolerances.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_offload(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, SolverErr> {
        self.validate_inputs(mesh, xs, tol)?;
        let pattern = MeshSparsityPattern::build(mesh)?;
        let slots = NemSparsitySlots::from_pattern(&pattern, mesh.faces())?;
        let topo = NemMeshTopo::build(mesh)?;
        let ng = xs.n_groups;
        let nc = mesh.num_cells();

        let mut fvm_within = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        for g in 0..ng {
            let (wg, _) =
                assemble_within_group_with_pattern(self.config.mode, mesh, xs, g, &pattern)?;
            let prec = NemPrecond::build(&wg, self.config.precond)?;
            fvm_within.push(wg);
            preconds.push(prec);
        }
        let has_upscatter = detect_upscatter(xs)?;
        if !self.config.allow_upscatter && has_upscatter {
            return Err(SolverErr::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
            ));
        }
        let scat_flat = FlatScatter::build(&xs.sig_s0_cells, ng)?;

        let mut dhat = DhatState::new(mesh, xs);
        let mut nem_op = build_nodal_operator(
            self.config,
            nc,
            ng,
            mesh.cell_volumes().to_vec(),
            fvm_within.clone(),
            preconds,
            scat_flat.clone(),
            has_upscatter,
            xs,
        );

        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(&nem_op, false, guess)?;

        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());
        let mut face_evals = vec![FaceDhatEval::default(); mesh.faces().len()];
        let mut total_outer = 0_usize;
        if guess.is_none() {
            let init_warm = if self.config.use_cmfd_accel {
                2_usize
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
        dhat.refresh_nli_currents(self.config.mode, mesh, xs, &phi)?;

        let state = (
            &mut phi,
            &mut q,
            &mut k,
            &mut k_prev,
            &mut outer_rel,
            &mut total_outer,
        );
        if self.config.use_cmfd_accel {
            let mut cmfd_accel = Nem1gCmfdAccel::new(mesh, xs, &pattern, &slots);
            self.run_nli_cmfd_loop(
                mesh,
                xs,
                tol,
                &slots,
                &topo,
                &scat_flat,
                &fvm_within,
                &mut dhat,
                &mut nem_op,
                &mut cmfd_accel,
                &mut sweep_ws,
                &mut face_evals,
                state,
                offload,
            )
        } else {
            self.run_nli_wielandt_loop(
                mesh,
                xs,
                tol,
                &slots,
                &topo,
                &scat_flat,
                &fvm_within,
                &mut dhat,
                &mut nem_op,
                &mut sweep_ws,
                &mut face_evals,
                state,
            )
        }
    }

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
    ) -> Result<(), SolverErr> {
        for step in 0..init_warm {
            let inner_tol = eisenstat_walker_tol(*outer_rel, tol.inner_floor);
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
            let (pn, qn, _, dphi, dq) = normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
            *outer_rel = dq.max(dphi);
            *k_prev = *k;
            *k = k_next;
            *phi = pn;
            *q = qn;
            *total_outer += 1;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "single 1G-CMFD NLI cycle updating D_hat, solving fine sweep, and prolonging"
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
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        cmfd: &mut Nem1gCmfdAccel,
        sweep_ws: &mut NemSweepWorkspace,
        face_evals: &mut [FaceDhatEval],
        work_vecs: (&mut [f64], &mut [f64]),
        ctrl: (usize, bool, f64, &mut f64, &mut usize),
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<(f64, f64, f64), SolverErr> {
        let (rhs_work, phi_work) = work_vecs;
        let (cycle, dhat_frozen, cmfd_omega, max_d_hat_residual, nodal_updates) = ctrl;
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        if !dhat_frozen {
            let enforce_clamp = *nodal_updates < (self.config.max_nodal_iters / 2).max(4);
            *max_d_hat_residual = perform_dhat_update(
                &dhat_update_config(&self.config, *max_d_hat_residual),
                mesh,
                xs,
                topo,
                scat_flat,
                phi,
                *k,
                dhat,
                face_evals,
                enforce_clamp,
            )?;
            *nodal_updates += 1;
            for (g, fvm_g) in fvm_within.iter().enumerate().take(ng) {
                assemble_nem_group_from_fvm_into(
                    fvm_g,
                    mesh,
                    slots,
                    dhat,
                    g,
                    &mut nem_op.within_group[g],
                )?;
            }
        }
        let inv_k = 1.0 / *k;
        for (dst, &qi) in rhs_work.iter_mut().zip(q.iter()) {
            *dst = inv_k * qi;
        }
        let inner_tol = if *outer_rel > 1.0e-3 {
            (0.05 * *outer_rel).clamp(tol.inner_floor.min(5.0e-3), 5.0e-3)
        } else {
            (0.02 * *outer_rel).clamp(tol.inner_floor.min(1.0e-3), 1.0e-3)
        };
        nem_op.solve_group_sweep_into(false, rhs_work, inner_tol, Some(phi), sweep_ws, phi_work)?;
        dhat.refresh_nli_currents(self.config.mode, mesh, xs, phi_work)?;
        let (coarse_tol, coarse_max_outer) = cmfd_adaptive_schedule(*outer_rel, tol.fiss_tol);
        let (k_cmfd, prolonged) = cmfd.step(
            mesh,
            xs,
            self.config.mode,
            slots,
            phi_work,
            *k,
            &dhat.face_j0,
            coarse_tol,
            coarse_max_outer,
            cmfd_omega,
            self.config.max_inner,
            self.config.gmres_restart,
            offload,
        );
        let q_t = nem_op.apply_f(phi_work)?;
        let k_next = if prolonged {
            k_cmfd
        } else {
            let qq = dot(q, q);
            let qq_t = dot(q, &q_t);
            if qq_t > 0.0 && qq_t.is_finite() {
                *k * (qq_t / qq)
            } else {
                *k
            }
        };
        let (pn, qn, dk, dphi, dq) = normalize_outer_step(phi, q, phi_work, &q_t, *k, k_next)?;
        *outer_rel = dq.max(dphi);
        *k_prev = *k;
        *k = k_next;
        *phi = pn;
        *q = qn;
        *total_outer += 1;
        let _ = cycle;
        Ok((dk, dphi, dq))
    }

    #[allow(
        clippy::too_many_arguments,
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
        face_evals: &mut [FaceDhatEval],
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        mut offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, SolverErr> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;
        let mut cmfd_omega = 1.0_f64;
        let mut prev_dq = f64::INFINITY;
        let max_cycles = self.config.max_outer.saturating_sub(*total_outer).max(1);
        let total = nem_op.total_dof();
        let mut rhs_work = vec![0.0_f64; total];
        let mut phi_work = vec![0.0_f64; total];

        for cycle in 0..max_cycles {
            let (dk, dphi, dq) = self.run_one_cmfd_nli_cycle(
                mesh,
                xs,
                tol,
                slots,
                topo,
                scat_flat,
                fvm_within,
                dhat,
                nem_op,
                cmfd,
                sweep_ws,
                face_evals,
                (&mut rhs_work, &mut phi_work),
                (
                    cycle,
                    dhat_frozen,
                    cmfd_omega,
                    &mut max_d_hat_residual,
                    &mut nodal_updates,
                ),
                (phi, q, k, k_prev, outer_rel, total_outer),
                offload.as_deref_mut(),
            )?;
            if cycle >= 1 && dq > 2.5 * prev_dq {
                cmfd_omega = (cmfd_omega * 0.5).max(0.125);
            }
            prev_dq = dq;

            if max_d_hat_residual <= dhat_gate
                && dk < tol.k_tol
                && dphi < tol.flux_tol
                && dq < tol.fiss_tol
            {
                let res = eigen_residual(nem_op, false, *k, phi)?;
                if res <= tol.fiss_tol.max(1.0e-12) * 10.0 {
                    return Ok(finalize_nodal_solution(
                        nem_op,
                        phi,
                        q,
                        (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                    ));
                }
            }
            if (max_d_hat_residual <= dhat_gate && *outer_rel <= dhat_gate.max(1.0e-6))
                || nodal_updates >= self.config.max_nodal_iters
            {
                dhat_frozen = true;
            }
            if *total_outer >= self.config.max_outer {
                break;
            }
        }

        let res = eigen_residual(nem_op, false, *k, phi)?;
        if max_d_hat_residual <= dhat_gate.max(1.0e-6) && res <= tol.fiss_tol.max(1.0e-11) * 20.0 {
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        Err(SolverErr::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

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
    ) -> Result<Option<NodalEigenSolution>, SolverErr> {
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
            let (pn, qn, dk, dphi, dq) = normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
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
        face_evals: &mut [FaceDhatEval],
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
    ) -> Result<NodalEigenSolution, SolverErr> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;

        for nodal_iter in 0..self.config.max_nodal_iters {
            if !dhat_frozen {
                let enforce_clamp = nodal_iter < (self.config.max_nodal_iters / 2).max(4);
                max_d_hat_residual = perform_dhat_update(
                    &dhat_update_config(&self.config, max_d_hat_residual),
                    mesh,
                    xs,
                    topo,
                    scat_flat,
                    phi,
                    *k,
                    dhat,
                    face_evals,
                    enforce_clamp,
                )?;
                nodal_updates += 1;
                for (g, fvm_g) in fvm_within.iter().enumerate().take(ng) {
                    assemble_nem_group_from_fvm_into(
                        fvm_g,
                        mesh,
                        slots,
                        dhat,
                        g,
                        &mut nem_op.within_group[g],
                    )?;
                }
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
        if max_d_hat_residual <= dhat_gate.max(1.0e-6) && res <= tol.fiss_tol.max(1.0e-11) * 20.0 {
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        Err(SolverErr::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

    /// Solves the exact algebraic discrete adjoint eigenvalue problem `(M^{NEM})^T Phi^dagger = (1/k^dagger) F^T Phi^dagger`
    /// using the converged `D_hat` coupling stored inside `nem_op`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] if adjoint iterations fail to converge or `k_adj` mismatches `keff_fwd`.
    pub fn solve_adjoint(
        &self,
        nem_op: &NodalOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, SolverErr> {
        validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-12),
            flux_tol: tol.flux_tol.min(1.0e-10),
            fiss_tol: tol.fiss_tol.min(1.0e-11),
            inner_floor: tol.inner_floor.min(1.0e-13),
        };
        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(nem_op, true, None)?;
        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());

        for iter in 0..self.config.max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, eff_tol.inner_floor);
            let (k_next, phi_t, q_t) = if iter < self.config.wielandt_warm {
                unshifted_step_ws(nem_op, true, &phi, &q, inner_tol, &mut sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    true,
                    (k, k_prev, inner_tol),
                    (&phi, &q),
                    &mut sweep_ws,
                )?
            };
            let (pn, qn, dk, dphi, dq) = normalize_outer_step(&phi, &q, &phi_t, &q_t, k, k_next)?;
            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            phi = pn;
            q = qn;

            if dk < eff_tol.k_tol && dphi < eff_tol.flux_tol && dq < eff_tol.fiss_tol {
                let res = eigen_residual(nem_op, true, k, &phi)?;
                if res <= eff_tol.fiss_tol.max(1.0e-12) * 10.0 {
                    let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
                    if let Some(kf) = keff_fwd
                        && (k - kf).abs() >= k_gate
                    {
                        return Err(SolverErr::NonConverged(format!(
                            "nodal adjoint eigenvalue mismatch: k_adj={k} vs k_fwd={kf} (gate={k_gate})"
                        )));
                    }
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
        Err(SolverErr::NonConverged(format!(
            "nodal adjoint solver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    fn validate_inputs(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<(), SolverErr> {
        validate_eigen_tol(tol)?;
        if !self.config.d_hat_damping.is_finite()
            || self.config.d_hat_damping <= 0.0
            || self.config.d_hat_damping > 1.0
        {
            return Err(SolverErr::InvalidInput(format!(
                "invalid d_hat_damping {} (must be in (0, 1])",
                self.config.d_hat_damping
            )));
        }
        if !self.config.d_hat_max_ratio.is_finite() || self.config.d_hat_max_ratio <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "invalid d_hat_max_ratio {}",
                self.config.d_hat_max_ratio
            )));
        }
        if !self.config.d_hat_tol.is_finite() || self.config.d_hat_tol <= 0.0 {
            return Err(SolverErr::InvalidInput(format!(
                "invalid d_hat_tol {}",
                self.config.d_hat_tol
            )));
        }
        if self.config.max_nodal_iters == 0 {
            return Err(SolverErr::InvalidInput(
                "max_nodal_iters must be >= 1".to_string(),
            ));
        }
        if mesh.num_cells() == 0 || xs.n_groups == 0 || xs.n_cells != mesh.num_cells() {
            return Err(SolverErr::InvalidInput(
                "mesh and MacroXsField cell/group count mismatch".to_string(),
            ));
        }
        if mesh
            .faces()
            .iter()
            .any(|f| matches!(f.kind, FaceKind::Boundary(BoundaryCond::MmsFlux(_))))
        {
            return Err(SolverErr::InvalidInput(
                "TrigonalNemSolver does not accept BoundaryCond::MmsFlux faces".to_string(),
            ));
        }
        Ok(())
    }

    fn wielandt_shifted_step(
        &self,
        op: &NodalOperator,
        adjoint: bool,
        k_cfg: (f64, f64, f64),
        pq: (&[f64], &[f64]),
        sweep_ws: &mut NemSweepWorkspace,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), SolverErr> {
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
            let apply_shifted = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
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
            let apply_prec = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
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
                Err(SolverErr::NonConverged(_)) => {}
                Err(e) => return Err(e),
            }
            k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
        }
        unshifted_step_ws(op, adjoint, phi, q, inner_tol, sweep_ws)
    }
}

fn validate_eigen_tol(tol: &EigenTol) -> Result<(), SolverErr> {
    if !tol.k_tol.is_finite()
        || tol.k_tol <= 0.0
        || !tol.flux_tol.is_finite()
        || tol.flux_tol <= 0.0
        || !tol.fiss_tol.is_finite()
        || tol.fiss_tol <= 0.0
        || !tol.inner_floor.is_finite()
        || tol.inner_floor <= 0.0
    {
        return Err(SolverErr::InvalidInput(format!(
            "invalid EigenTol: {tol:?}"
        )));
    }
    Ok(())
}

fn detect_upscatter(xs: &MacroXsField) -> Result<bool, SolverErr> {
    let ng = xs.n_groups;
    for (i, s0) in xs.sig_s0_cells.iter().enumerate() {
        s0.validate("MacroXsField sig_s0")?;
        if u32_to_usize(s0.n_rows) != ng || u32_to_usize(s0.n_cols) != ng {
            return Err(SolverErr::InvalidInput(format!(
                "cell {i} sig_s0 CSR dimensions != {ng}x{ng}"
            )));
        }
        for dst in 0..ng {
            let (rs, re) = csr_row_range(&s0.indptr, dst);
            for k in rs..re {
                if u32_to_usize(s0.indices[k]) > dst && s0.values[k] != 0.0 {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

type OuterStateTuple = (Vec<f64>, Vec<f64>, f64, f64, f64);

fn init_nodal_state(
    op: &NodalOperator,
    adjoint: bool,
    guess: Option<(&FluxVec, f64)>,
) -> Result<OuterStateTuple, SolverErr> {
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
        return Err(SolverErr::InvalidInput(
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

fn unshifted_step_ws(
    op: &NodalOperator,
    adjoint: bool,
    phi: &[f64],
    q: &[f64],
    inner_tol: f64,
    sweep_ws: &mut NemSweepWorkspace,
) -> Result<(f64, Vec<f64>, Vec<f64>), SolverErr> {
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
        return Err(SolverErr::NonConverged(
            "non-positive Rayleigh inner product in nodal unshifted step".to_string(),
        ));
    }
    Ok((qq_t / qq, phi_t, q_t))
}

fn normalize_outer_step(
    phi: &[f64],
    q: &[f64],
    phi_t: &[f64],
    q_t: &[f64],
    k: f64,
    k_next: f64,
) -> Result<OuterStateTuple, SolverErr> {
    let qt_norm = dot(q_t, q_t).sqrt();
    if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
        return Err(SolverErr::NonConverged(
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

fn eigen_residual(
    op: &NodalOperator,
    adjoint: bool,
    keff: f64,
    phi: &[f64],
) -> Result<f64, SolverErr> {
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
        return Err(SolverErr::NonConverged(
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

fn extract_scalar_flux(flux: &FluxVec, nc: usize, ng: usize) -> Result<Vec<f64>, SolverErr> {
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
        Err(SolverErr::InvalidInput(format!(
            "reference flux length {} mismatches nc*ng ({}) or 2*nc*ng ({})",
            flux.0.len(),
            nc * ng,
            2 * nc * ng
        )))
    }
}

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
) -> Result<Vec<f64>, SolverErr> {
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
        let phi_bot = bot_cell.map_or(phi_ref, |bc| phi_fwd[g * nc + bc].abs().max(1.0e-30));
        let phi_top = top_cell.map_or(phi_ref, |tc| phi_fwd[g * nc + tc].abs().max(1.0e-30));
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
) -> Result<Vec<f64>, SolverErr> {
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
        let adj_bot = bot_cell.map_or(adj_ref, |bc| phi_adj[g * nc + bc].abs().max(1.0e-30));
        let adj_top = top_cell.map_or(adj_ref, |tc| phi_adj[g * nc + tc].abs().max(1.0e-30));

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
) -> Result<(Vec<f64>, Vec<f64>), SolverErr> {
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
                let term = hk * fwd_sub[g_src * n_sub + k].abs() * adj_sub[g_dst * n_sub + k].abs();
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

fn blend_scatter_csr(
    s_u: &CsrMatrixF64,
    s_r: &CsrMatrixF64,
    ng: usize,
    w_scat: &[f64],
) -> Result<CsrMatrixF64, SolverErr> {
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
/// Returns [`SolverErr::InvalidInput`] if field dimensions mismatch, `rodded_frac` contains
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
) -> Result<MacroXsField, SolverErr> {
    let nc = xs_unrodded.n_cells;
    let ng = xs_unrodded.n_groups;
    let idel = xs_unrodded.delayed_groups;
    if xs_rodded.n_cells != nc
        || xs_rodded.n_groups != ng
        || xs_rodded.delayed_groups != idel
        || rodded_frac.len() != nc
    {
        return Err(SolverErr::InvalidInput(
            "blend_partial_rod_macro_xs dimension mismatch".to_string(),
        ));
    }
    if rodded_frac
        .iter()
        .any(|&eta| !eta.is_finite() || eta < 0.0 || eta > 1.0)
    {
        return Err(SolverErr::InvalidInput(
            "rodded_frac values must be finite and in [0.0, 1.0]".to_string(),
        ));
    }
    if let Some(m) = mesh
        && m.num_cells() != nc
    {
        return Err(SolverErr::InvalidInput(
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
            out.nu_sig_f[idx] = u * xs_unrodded.nu_sig_f[idx] + w * xs_rodded.nu_sig_f[idx];
            out.kappa_prompt_sig_f[idx] =
                u * xs_unrodded.kappa_prompt_sig_f[idx] + w * xs_rodded.kappa_prompt_sig_f[idx];
            out.kappa_decay_sig_f[idx] =
                u * xs_unrodded.kappa_decay_sig_f[idx] + w * xs_rodded.kappa_decay_sig_f[idx];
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
