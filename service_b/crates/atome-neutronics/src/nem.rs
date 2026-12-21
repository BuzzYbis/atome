// SPDX-License-Identifier: MIT

//! Level 2 Trigonal-Z Nodal `SP3` & `P1` solver via Nonlinear Nodal-Equivalence Iteration (`NLI`),
//! exact 1D hyperbolic + quadratic two-node nodal solver, exact algebraic discrete adjoint,
//! and bilinear forward-adjoint rod-cusping macroscopic cross-section blending
//! (`ATOME-SPEC-02` Sec. 1.3, Duerigen & Fridman 2012, Beckert & Grundmann 2008).

use atome_kernel::wielandt::{wielandt_cs_f64, wielandt_delta_min_f64};

use crate::krylov::PrecondKind;
use crate::sp3::TransportMode;

mod cmfd_accel;
mod dhat;
mod dhat_update;
mod operator;
mod rod_cusping;
mod solver;
mod topo;
mod two_node;

pub use operator::{NodalEigenSolution, NodalOperator, compute_nodal_kinetics_params};
pub use rod_cusping::blend_partial_rod_macro_xs;
pub use solver::{NemMeshSetup, NemWarmState, TrigonalNemSolver};
pub use two_node::{
    NemNode1d, Sp3EigenModes, TwoNodeSp3Current, solve_boundary_sp3_current,
    solve_two_node_sp3_current, sp3_1d_eigen_modes,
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::dhat::{FaceDampMeta, adaptive_face_omega};
    use super::operator::par_dot;
    use super::rod_cusping::blend_scatter_csr;
    use crate::krylov::dot;
    use atome_data::CsrMatrixF64;
    use atome_kernel::cast::usize_to_f64;

    #[test]
    fn adaptive_face_omega_halves_on_sign_flip_and_caps_at_185() {
        let mut meta = FaceDampMeta::default();
        let w0 = adaptive_face_omega(&mut meta, 1.0, 1.0e-3);
        assert!((w0 - 1.0).abs() < 1.0e-6);
        // Sign flip halves omega into [0.25, 1.0].
        let w1 = adaptive_face_omega(&mut meta, 1.0, -5.0e-4);
        assert!((w1 - 0.5).abs() < 1.0e-6);
        // Monotone slow contraction accelerates smoothly and stays capped at 1.85.
        let mut d = -5.0e-4;
        for _ in 0..20 {
            d *= 0.8;
            let w = adaptive_face_omega(&mut meta, 1.0, d);
            assert!(
                (0.25..=1.85 + 1.0e-6).contains(&w),
                "omega={w} out of [0.25, 1.85]"
            );
        }
        assert!(f64::from(meta.omega_f) > 1.0);
    }

    #[test]
    fn par_dot_matches_serial_dot_across_threshold() {
        let n = 70_000_usize;
        let a: Vec<f64> = (0..n)
            .map(|i| usize_to_f64((i % 97) + 1) * 1.0e-3)
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| usize_to_f64(((i * 7) % 89) + 1) * 1.0e-3)
            .collect();
        let serial = dot(&a, &b);
        let parallel = par_dot(&a, &b);
        assert!(
            (serial - parallel).abs() <= 1.0e-11 * serial.abs(),
            "serial={serial} parallel={parallel}"
        );
    }

    #[test]
    fn blend_scatter_csr_merges_and_sorts_columns() {
        let su = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.1, 0.2, 0.3],
        };
        let sr = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            values: vec![0.5, 0.05, 0.7],
        };
        let w = [0.5_f64; 4];
        let blended = blend_scatter_csr(&su, &sr, 2, &w).expect("blend scatter");
        assert_eq!(blended.indptr, vec![0, 2, 4]);
        assert_eq!(blended.indices, vec![0, 1, 0, 1]);
        assert!((blended.values[0] - 0.3).abs() < 1.0e-15);
        assert!((blended.values[1] - 0.025).abs() < 1.0e-15);
        assert!((blended.values[2] - 0.1).abs() < 1.0e-15);
        assert!((blended.values[3] - 0.5).abs() < 1.0e-15);
    }
}
