//! Level 2 Trigonal-Z Nodal SP3 & P1 solver via Nonlinear Nodal-Equivalence Iteration (NLI),
//! exact 1D hyperbolic + quadratic two-node nodal solver, exact algebraic discrete adjoint,
//! and bilinear forward-adjoint rod-cusping macroscopic cross-section blending
//! (`ATOME-SPEC-02` Sec. 1.3, Duerigen & Fridman 2012, Beckert & Grundmann 2008).

use std::collections::HashMap;
use std::sync::OnceLock;

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, EigenTol, FluxVec, MacroXsField, SolverErr};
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

use crate::eigen::{EigenSolution, KineticsParams};
use crate::krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, bicgstab_matrix_free, dot, eisenstat_walker_tol,
    gmres_matrix_free, p1_matvec, sp3_matvec,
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

/// Non-symmetric within-group Krylov linear solver for `M_{gg}^{NEM}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodalKrylovSolver {
    /// Right-preconditioned restarted `GMRES(m)` (default; immune to `BiCGSTAB` breakdowns).
    Gmres,
    /// Right-preconditioned `BiCGSTAB` with automatic `GMRES(m)` fallback on breakdown.
    BiCgStab,
}

/// Runtime configuration for Level 2 Trigonal-Z NEM eigenvalue and adjoint solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrigonalNemConfig {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Transverse-leakage polynomial order (`Flat` or `Quadratic`).
    pub tl_order: TransverseLeakageOrder,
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
}

impl Default for TrigonalNemConfig {
    fn default() -> Self {
        Self {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            krylov_solver: NodalKrylovSolver::Gmres,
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

fn build_node_interface_matrices(
    node: &NemNode1d,
    at_plus_face: bool,
) -> Result<NodeInterfaceMatrices, SolverErr> {
    if !node.d_cm.is_finite() || node.d_cm <= 0.0 {
        return Err(SolverErr::InvalidInput(format!(
            "invalid nodal half-width d_cm={}",
            node.d_cm
        )));
    }
    let modes = sp3_1d_eigen_modes(node.d0, node.d2, node.sig_r, node.sig_t2)?;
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

    let (b0_0, a0_0, a2_0) = hyperbolic_basis_coeffs(modes.lambda0 * d);
    let (b0_2, a0_2, a2_2) = hyperbolic_basis_coeffs(modes.lambda2 * d);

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
    let ti = modes.t_inv;
    let r0 = node.d0 / d;
    let r2 = node.d2 / d;
    let k00 = r0 * (t[0] * b0_0 * ti[0] + t[1] * b0_2 * ti[2]);
    let k01 = r0 * (t[0] * b0_0 * ti[1] + t[1] * b0_2 * ti[3]);
    let k10 = r2 * (t[2] * b0_0 * ti[0] + t[3] * b0_2 * ti[2]);
    let k11 = r2 * (t[2] * b0_0 * ti[1] + t[3] * b0_2 * ti[3]);
    let k_mat = [[k00, k01], [k10, k11]];

    let te = mat2_vec(t, [e0, e2]);
    let k_e = [k00 * te[0] + k01 * te[1], k10 * te[0] + k11 * te[1]];
    let tg = mat2_vec(t, [g0, g2]);
    let d_t_g = [r0 * tg[0], r2 * tg[1]];

    Ok(NodeInterfaceMatrices { k_mat, k_e, d_t_g })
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
#[expect(
    clippy::float_cmp,
    reason = "exact reflective albedo alpha == 1.0 produces identically zero boundary currents"
)]
pub fn solve_boundary_sp3_current(
    owner: &NemNode1d,
    bc: &BoundaryCond,
    group: usize,
    n_groups: usize,
) -> Result<TwoNodeSp3Current, SolverErr> {
    let m_own = build_node_interface_matrices(owner, true)?;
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
        Ok(Self { face_slots })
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
    General,
}

#[derive(Clone, Debug)]
struct FaceSideTopo {
    d_self: f64,
    is_axial: bool,
    opp_face_idx: Option<usize>,
    back: BackSupport,
    fwd_cell: Option<(usize, f64)>,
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
            if a.first().is_some_and(|&v| (v - 1.0).abs() < 1.0e-12) {
                BoundarySupport::Reflective
            } else {
                BoundarySupport::General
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
        fwd_cell,
        fwd_boundary,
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

        validate_nodal_prism_and_tri_slots(&cell_faces)?;
        Ok(Self {
            cell_faces,
            owner_side,
            neighbor_side,
            has_axial_faces,
        })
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
            match kind {
                BoundarySupport::DirichletZero => {
                    let denom = 2.0 * (1.0 + rr) * (1.0 + rr);
                    let c2 = ((yr - yi) / (1.0 + rr) - yi) / (2.0 + 2.0 * rr);
                    let _ = denom;
                    let c1 = yi + c2;
                    [yi, c1, c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yr - yi) / ((1.0 + rr) * (4.0 + 2.0 * rr));
                    let c1 = 3.0 * c2;
                    [yi, c1, c2]
                }
                BoundarySupport::General => {
                    let c1 = (yr - yi) / (1.0 + rr);
                    [yi, c1, 0.0]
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
            let yl = eff_val(*l_cell, *rl);
            match b_kind {
                BoundarySupport::DirichletZero => {
                    let c2 = ((yl - yi) / (1.0 + rl) - yi) / (2.0 + 2.0 * rl);
                    let c1 = -(yi + c2);
                    [yi, c1, c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yl - yi) / ((1.0 + rl) * (4.0 + 2.0 * rl));
                    let c1 = -3.0 * c2;
                    [yi, c1, c2]
                }
                BoundarySupport::General => {
                    let c1 = -(yl - yi) / (1.0 + rl);
                    [yi, c1, 0.0]
                }
            }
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
        Some(BoundarySupport::General) => [yi, yi - yl, 0.0],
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

    fn solve_within_group(
        &self,
        adjoint: bool,
        g: usize,
        rhs: &[f64],
        x0: Option<&[f64]>,
        tol: f64,
    ) -> Result<Vec<f64>, SolverErr> {
        let wg = if adjoint {
            &self.adjoint_parts()?.within_group[g]
        } else {
            &self.within_group[g]
        };
        let prec = &self.preconds[g];
        let n = rhs.len();
        let apply_a = |v: &[f64]| -> Result<Vec<f64>, SolverErr> {
            let mut out = vec![0.0_f64; n];
            matvec_within_nem(wg, v, &mut out);
            Ok(out)
        };
        let apply_p = |r: &[f64]| -> Result<Vec<f64>, SolverErr> {
            let mut z = vec![0.0_f64; n];
            prec.apply(r, &mut z);
            Ok(z)
        };
        match self.krylov_solver {
            NodalKrylovSolver::Gmres => {
                let max_restarts = (self.max_inner / self.gmres_restart.max(1)).max(4);
                let (sol, _) = gmres_matrix_free(
                    n,
                    apply_a,
                    apply_p,
                    rhs,
                    x0,
                    self.gmres_restart,
                    tol,
                    max_restarts,
                )?;
                Ok(sol)
            }
            NodalKrylovSolver::BiCgStab => {
                match bicgstab_matrix_free(n, apply_a, apply_p, rhs, x0, tol, self.max_inner) {
                    Ok((sol, _)) => Ok(sol),
                    Err(SolverErr::NonConverged(_)) => {
                        let max_restarts = (self.max_inner / self.gmres_restart.max(1)).max(4);
                        let (sol, _) = gmres_matrix_free(
                            n,
                            apply_a,
                            apply_p,
                            rhs,
                            x0,
                            self.gmres_restart,
                            tol,
                            max_restarts,
                        )?;
                        Ok(sol)
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn solve_group_sweep(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, SolverErr> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if rhs.len() != total {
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
            return Ok(vec![0.0_f64; total]);
        }
        let mut x = match x_init {
            Some(init) if init.len() == total => init.to_vec(),
            _ => vec![0.0_f64; total],
        };
        let mut group_rhs = vec![0.0_f64; dof_g];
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
                group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                self.accumulate_in_scatter(flat, g, &x, &mut group_rhs);
                let x0 = if x_init.is_some() || sweep > 0 {
                    Some(&x[g_off..g_off + dof_g])
                } else {
                    None
                };
                let sol_g = self.solve_within_group(adjoint, g, &group_rhs, x0, within_tol)?;
                let x_g = &mut x[g_off..g_off + dof_g];
                if self.allow_upscatter {
                    for (&sk, &xk) in sol_g.iter().zip(x_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                }
                x_g.copy_from_slice(&sol_g);
            }
            if !self.allow_upscatter {
                return Ok(x);
            }
            if max_delta <= upscat_tol * max_norm.max(1.0) {
                let res_vec = if adjoint {
                    self.apply_m_transpose(&x)?
                } else {
                    self.apply_m(&x)?
                };
                let res_norm = rhs
                    .iter()
                    .zip(&res_vec)
                    .map(|(bi, yi)| (bi - yi).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if res_norm <= upscat_tol * 4.0 * b_norm {
                    return Ok(x);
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

fn assemble_nem_group_from_fvm(
    mode: TransportMode,
    fvm_op: &WithinGroupOperator,
    mesh: &dyn GeometryEngine,
    slots: &NemSparsitySlots,
    dhat: &DhatState,
    group: usize,
) -> WithinGroupOperator {
    let nf = dhat.n_faces;
    let faces = mesh.faces();
    match fvm_op {
        WithinGroupOperator::Sp3(fvm_bsr) => {
            let mut blocks = fvm_bsr.blocks.clone();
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
            let _ = mode;
            WithinGroupOperator::Sp3(Bsr2x2MatrixF64 {
                n_cells: fvm_bsr.n_cells,
                indptr: fvm_bsr.indptr.clone(),
                indices: fvm_bsr.indices.clone(),
                blocks,
            })
        }
        WithinGroupOperator::P1(fvm_csr) => {
            let mut values = fvm_csr.values.clone();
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
            WithinGroupOperator::P1(CsrMatrixF64 {
                n_rows: fvm_csr.n_rows,
                n_cols: fvm_csr.n_cols,
                indptr: fvm_csr.indptr.clone(),
                indices: fvm_csr.indices.clone(),
                values,
            })
        }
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
                let m0 = reconstruct_legendre_moments(cell, side, l0_cell_buf, None);
                let m2 = if ctx.mode == TransportMode::TransportSp3 {
                    reconstruct_legendre_moments(cell, side, l2_cell_buf, None)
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

#[allow(
    clippy::too_many_arguments,
    reason = "computes damped D_hat update and zero-crossing-safe phi2 split for one interior face"
)]
fn update_interior_face_dhat(
    gf: usize,
    area: f64,
    phi_ij: (f64, f64, f64, f64),
    j_nem: TwoNodeSp3Current,
    dhat: &mut DhatState,
    omega: f64,
    r_max: f64,
    enforce_clamp: bool,
) -> (f64, f64) {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let t0 = dhat.tau0[gf];
    let t2 = dhat.tau2[gf];
    let t0_cur = t0 + dhat.delta_tau0[gf];

    // Current NLI flux-matrix prediction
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
    // Stabilized M-matrix ODCMFD shift: ensure |d_hat0| <= safe_r * (tau0 + delta_tau0) when possible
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
    dhat.delta_tau0[gf] = (1.0 - omega) * dhat.delta_tau0[gf] + omega * dt0_tgt;
    dhat.d_hat0[gf] = (1.0 - omega) * dhat.d_hat0[gf] + omega * dh0_tgt;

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

    dhat.d_hat2[gf] = (1.0 - omega) * dhat.d_hat2[gf] + omega * dh2_tgt;
    dhat.delta_tau2[gf] = 0.0;
    dhat.d_hat20[gf] = (1.0 - omega) * dhat.d_hat20[gf] + omega * dh20_tgt;
    dhat.face_j0[gf] = j_nem.j0;
    dhat.face_j2[gf] = j_nem.j2;

    (err0, err2)
}

#[allow(
    clippy::too_many_arguments,
    reason = "computes damped boundary nodal correction matching FVM Marshak baseline"
)]
fn update_boundary_face_dhat(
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
    dhat: &mut DhatState,
    omega: f64,
    r_max: f64,
) -> Result<(f64, f64), SolverErr> {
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
    let _ = r_max;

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

    dhat.dh_bnd0[gf] = (1.0 - omega) * dhat.dh_bnd0[gf] + omega * tgt0;
    dhat.dh_bnd2[gf] = (1.0 - omega) * dhat.dh_bnd2[gf] + omega * tgt2;
    dhat.dh_bnd20[gf] = (1.0 - omega) * dhat.dh_bnd20[gf] + omega * tgt20;
    dhat.face_j0[gf] = j_nem.j0;
    dhat.face_j2[gf] = j_nem.j2;

    Ok((err0, err2))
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
    enforce_clamp: bool,
) -> Result<f64, SolverErr> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    let faces = mesh.faces();
    let nf = faces.len();

    let (phi0_scalar, phi0_hat, phi2) = split_flux_moments(cfg.mode, nc, ng, phi);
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
    };

    let mut max_err = 0.0_f64;
    let mut max_ref = 1.0e-30_f64;

    for g in 0..ng {
        let l0_buf = &ax_tl0[g * nc..(g + 1) * nc];
        let l2_buf = &ax_tl2[g * nc..(g + 1) * nc];
        for (f_idx, f) in faces.iter().enumerate() {
            if f.area_cm2 == 0.0 {
                continue;
            }
            let gf = g * nf + f_idx;
            let side_o = &topo.owner_side[f_idx];
            let o_node = build_node_1d(&ctx, f.owner, g, f_idx, side_o, false, l0_buf, l2_buf);
            let p0_i = o_node.phi0_hat;
            let p2_i = o_node.phi2;
            match &f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let n_side = topo.neighbor_side[f_idx].as_ref().ok_or_else(|| {
                        SolverErr::InvalidInput("missing neighbor side topology".to_string())
                    })?;
                    let n_node =
                        build_node_1d(&ctx, *neighbor, g, f_idx, n_side, true, l0_buf, l2_buf);
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_two_node_sp3_current(&o_node, &n_node)?
                        }
                        TransportMode::DiffusionP1 => solve_two_node_p1_current(&o_node, &n_node),
                    };
                    max_ref = max_ref.max((f.area_cm2 * j_nem.j0).abs());
                    let (e0, e2) = update_interior_face_dhat(
                        gf,
                        f.area_cm2,
                        (p0_i, n_node.phi0_hat, p2_i, n_node.phi2),
                        j_nem,
                        dhat,
                        cfg.d_hat_damping,
                        cfg.d_hat_max_ratio,
                        enforce_clamp,
                    );
                    max_err = max_err.max(e0).max(e2);
                }
                FaceKind::Boundary(bc) => {
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_boundary_sp3_current(&o_node, bc, g, ng)?
                        }
                        TransportMode::DiffusionP1 => solve_boundary_p1_current(&o_node, bc, g)?,
                    };
                    max_ref = max_ref.max((f.area_cm2 * j_nem.j0).abs());
                    let (e0, e2) = update_boundary_face_dhat(
                        gf,
                        f.area_cm2,
                        cfg.mode,
                        bc,
                        xs,
                        (g, f.owner),
                        f.d_owner_cm,
                        p0_i,
                        p2_i,
                        j_nem,
                        dhat,
                        cfg.d_hat_damping,
                        cfg.d_hat_max_ratio,
                    )?;
                    max_err = max_err.max(e0).max(e2);
                }
            }
        }
    }
    Ok(max_err / max_ref)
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

        let mut total_outer = 0_usize;
        if guess.is_none() {
            let init_warm = self.config.wielandt_warm.clamp(2, 4);
            self.run_fvm_warmup(
                &nem_op,
                tol,
                init_warm,
                &mut phi,
                &mut q,
                &mut k,
                &mut k_prev,
                &mut outer_rel,
                &mut total_outer,
            )?;
        }
        dhat.refresh_nli_currents(self.config.mode, mesh, xs, &phi)?;

        self.run_nli_loop(
            mesh,
            xs,
            tol,
            &slots,
            &topo,
            &scat_flat,
            &fvm_within,
            &mut dhat,
            &mut nem_op,
            (
                &mut phi,
                &mut q,
                &mut k,
                &mut k_prev,
                &mut outer_rel,
                &mut total_outer,
            ),
        )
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
        phi: &mut Vec<f64>,
        q: &mut Vec<f64>,
        k: &mut f64,
        k_prev: &mut f64,
        outer_rel: &mut f64,
        total_outer: &mut usize,
    ) -> Result<(), SolverErr> {
        for step in 0..init_warm {
            let inner_tol = eisenstat_walker_tol(*outer_rel, tol.inner_floor);
            let (k_next, phi_t, q_t) = if step < 2 {
                unshifted_step(nem_op, false, phi, q, inner_tol)?
            } else {
                self.wielandt_shifted_step(nem_op, false, (*k, *k_prev, inner_tol), (phi, q))?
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
        reason = "internal NLI fixed-point loop mutating D_hat, within-group operators, and outer state"
    )]
    fn run_nli_loop(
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
                    &self.config,
                    mesh,
                    xs,
                    topo,
                    scat_flat,
                    phi,
                    *k,
                    dhat,
                    enforce_clamp,
                )?;
                nodal_updates += 1;
                for (g, fvm_g) in fvm_within.iter().enumerate().take(ng) {
                    nem_op.within_group[g] =
                        assemble_nem_group_from_fvm(self.config.mode, fvm_g, mesh, slots, dhat, g);
                }
            }

            let step_budget = if dhat_frozen {
                self.config.max_outer.saturating_sub(*total_outer)
            } else {
                self.config.nodal_update_every.max(1)
            };

            for _sub in 0..step_budget {
                if *total_outer >= self.config.max_outer {
                    break;
                }
                let inner_tol = eisenstat_walker_tol(*outer_rel, tol.inner_floor);
                let (k_next, phi_t, q_t) = if *total_outer < self.config.wielandt_warm {
                    unshifted_step(nem_op, false, phi, q, inner_tol)?
                } else {
                    self.wielandt_shifted_step(nem_op, false, (*k, *k_prev, inner_tol), (phi, q))?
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
                        return Ok(finalize_nodal_solution(
                            nem_op,
                            phi,
                            q,
                            (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                        ));
                    }
                }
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

        for iter in 0..self.config.max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, eff_tol.inner_floor);
            let (k_next, phi_t, q_t) = if iter < self.config.wielandt_warm {
                unshifted_step(nem_op, true, &phi, &q, inner_tol)?
            } else {
                self.wielandt_shifted_step(nem_op, true, (k, k_prev, inner_tol), (&phi, &q))?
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
                op.solve_group_sweep(adjoint, r, inner_p, None)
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
        unshifted_step(op, adjoint, phi, q, inner_tol)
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

fn unshifted_step(
    op: &NodalOperator,
    adjoint: bool,
    phi: &[f64],
    q: &[f64],
    inner_tol: f64,
) -> Result<(f64, Vec<f64>, Vec<f64>), SolverErr> {
    let phi_t = op.solve_group_sweep(adjoint, q, inner_tol, Some(phi))?;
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
