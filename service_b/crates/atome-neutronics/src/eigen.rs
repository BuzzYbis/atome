// SPDX-License-Identifier: MIT

//! Multi-group SP3/P1 eigensolvers (Adaptive Wielandt-Shifted Power Iteration & Krylov-Schur),
//! exact algebraic discrete adjoint (`M^T`, `F^T`), kinetics parameters, power normalization,
//! and exact perturbation reactivity (`ATOME-SPEC-01` Secs. 2.4-2.5, `ATOME-SPEC-02` Ch. 2).

use atome_data::{EigenTol, FluxVec, MacroXsField};
use atome_kernel::wielandt::{wielandt_cs_f64, wielandt_delta_min_f64};
use atome_mesh::GeometryEngine;

use crate::NeutronicsError;
use crate::krylov::{KrylovProfile, PrecondKind};
use crate::sp3::TransportMode;

mod operator;
mod schur;
mod solver;
mod spacetime;
#[cfg(test)]
mod tests;

pub(crate) use operator::GroupSweepWorkspace;
pub use operator::{FlatScatterView, MultiGroupOperator, StateScatter, StateScatterView};
pub use solver::{
    FvmNeutronicsSolver, ProfiledEigen, compute_kinetics_params, exact_perturbation_rho,
    normalize_power,
};
pub use spacetime::{SpaceTimeCmfd, SpaceTimeLinearCache, TimeShiftedMPrecond};

// - enumerations section                                                             - //

/// Outer eigenvalue algorithm selector (`ATOME-SPEC-02` Sec. 2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EigenSolverKind {
    /// Power iteration accelerated with adaptive Wielandt shifting (`alg:wielandt`).
    Wielandt,
    /// Restarted Krylov-Schur eigensolver (with multi-mode capability).
    KrylovSchur,
}

// - structures section                                                               - //

/// Runtime configuration for multi-group eigenvalue and adjoint solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenConfig {
    /// Outer eigenvalue algorithm (`Wielandt` or `KrylovSchur`).
    pub solver: EigenSolverKind,
    /// Within-group linear solver preconditioner (`BlockJacobi`, `Ic0`, or `Auto` = exact envelope
    /// Cholesky on small low-bandwidth meshes, `IC(0)` otherwise).
    pub precond: PrecondKind,
    /// Whether thermal upscatter Gauss-Seidel sweeps are enabled.
    pub allow_upscatter: bool,
    /// Maximum outer eigenvalue iterations / restarts.
    pub max_outer: usize,
    /// Maximum inner PCG iterations per within-group solve.
    pub max_inner: usize,
    /// GMRES restart subspace size for shifted Wielandt solves.
    pub gmres_restart: usize,
    /// Number of unshifted power warmup iterations before activating Wielandt shift.
    pub wielandt_warm: usize,
    /// Minimum Wielandt shift margin `delta_min`.
    pub wielandt_delta_min: f64,
    /// Wielandt adaptive shift safety factor `c_s`.
    pub wielandt_cs: f64,
    /// Subspace dimension for restarted Krylov-Schur mode extraction.
    pub krylov_dim: usize,
}

impl Default for EigenConfig {
    // required functions
    fn default() -> Self {
        Self {
            solver: EigenSolverKind::Wielandt,
            precond: PrecondKind::Auto,
            allow_upscatter: false,
            max_outer: 200,
            max_inner: 5000,
            gmres_restart: 25,
            wielandt_warm: 3,
            wielandt_delta_min: wielandt_delta_min_f64(),
            wielandt_cs: wielandt_cs_f64(),
            krylov_dim: 20,
        }
    }
}

/// Output of a forward or adjoint eigenvalue solve.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenSolution {
    /// Converged fundamental (or harmonic) effective multiplication factor.
    pub keff: f64,
    /// Converged multi-group flux eigenvector.
    pub flux: FluxVec,
    /// Number of outer iterations / restarts executed.
    pub outer_iters: usize,
    /// Normalized residual `||M Phi - (1/k) F Phi||_2 / ||F Phi||_2`.
    pub residual: f64,
}

/// Wall-clock breakdown of [`MultiGroupOperator::assemble`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssembleProfile {
    /// Nanoseconds spent assembling within-group `SP3` / `P1` matrices.
    pub within_group_ns: u64,
    /// Nanoseconds spent transposing within-group matrices (`M^T`).
    pub transpose_ns: u64,
    /// Nanoseconds spent factoring forward and transposed preconditioners.
    pub precond_build_ns: u64,
    /// Nanoseconds spent transposing per-cell scattering matrices (`S_0^T`).
    pub scatter_transpose_ns: u64,
}

impl AssembleProfile {
    // functions
    /// Accumulates all assembly stage counters from `other` into `self`.
    pub fn add_assign(&mut self, other: Self) {
        self.within_group_ns = self.within_group_ns.saturating_add(other.within_group_ns);
        self.transpose_ns = self.transpose_ns.saturating_add(other.transpose_ns);
        self.precond_build_ns =
            self.precond_build_ns.saturating_add(other.precond_build_ns);
        self.scatter_transpose_ns = self
            .scatter_transpose_ns
            .saturating_add(other.scatter_transpose_ns);
    }

    /// Total assembly time in nanoseconds.
    #[must_use]
    pub fn total_ns(&self) -> u64 {
        self.within_group_ns
            .saturating_add(self.transpose_ns)
            .saturating_add(self.precond_build_ns)
            .saturating_add(self.scatter_transpose_ns)
    }
}

/// Detailed wall-clock and iteration breakdown of eigenvalue and discrete adjoint solves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EigenProfile {
    /// Outer Wielandt iterations or Krylov-Schur restarts executed.
    pub outer_iters: u64,
    /// Unshifted power warmup outer iterations executed (`iter < wielandt_warm`).
    pub warm_iters: u64,
    /// Shifted Wielandt outer iterations executed (`iter >= wielandt_warm`).
    pub shifted_iters: u64,
    /// Wielandt dynamic shift backoff retries or unshifted fallbacks executed.
    pub shift_backoffs: u64,
    /// Inner matrix-free GMRES iterations executed across shifted Wielandt steps.
    pub gmres_iters: u64,
    /// Multi-group Gauss-Seidel sweeps (`M^{-1}` or `(M^T)^{-1}`) executed.
    pub group_sweeps: u64,
    /// Nanoseconds spent inside unshifted warmup outer iterations.
    pub warm_ns: u64,
    /// Nanoseconds spent inside shifted Wielandt outer iterations.
    pub shifted_ns: u64,
    /// Nanoseconds spent inside matrix-free GMRES during shifted Wielandt steps.
    pub gmres_ns: u64,
    /// Nanoseconds spent accumulating inter-group scattering RHS contributions.
    pub scatter_rhs_ns: u64,
    /// Nanoseconds spent applying fission operators (`F` / `F^T`).
    pub apply_fiss_ns: u64,
    /// Nanoseconds spent applying loss operators (`M` / `M^T`).
    pub apply_loss_ns: u64,
    /// Cumulative within-group Krylov solver counters.
    pub krylov: KrylovProfile,
    /// Total outer solve wall-clock nanoseconds.
    pub total_ns: u64,
}

impl EigenProfile {
    // functions
    /// Accumulates all solver stage counters from `other` into `self`.
    pub fn add_assign(&mut self, other: Self) {
        self.outer_iters = self.outer_iters.saturating_add(other.outer_iters);
        self.warm_iters = self.warm_iters.saturating_add(other.warm_iters);
        self.shifted_iters = self.shifted_iters.saturating_add(other.shifted_iters);
        self.shift_backoffs = self.shift_backoffs.saturating_add(other.shift_backoffs);
        self.gmres_iters = self.gmres_iters.saturating_add(other.gmres_iters);
        self.group_sweeps = self.group_sweeps.saturating_add(other.group_sweeps);
        self.warm_ns = self.warm_ns.saturating_add(other.warm_ns);
        self.shifted_ns = self.shifted_ns.saturating_add(other.shifted_ns);
        self.gmres_ns = self.gmres_ns.saturating_add(other.gmres_ns);
        self.scatter_rhs_ns = self.scatter_rhs_ns.saturating_add(other.scatter_rhs_ns);
        self.apply_fiss_ns = self.apply_fiss_ns.saturating_add(other.apply_fiss_ns);
        self.apply_loss_ns = self.apply_loss_ns.saturating_add(other.apply_loss_ns);
        self.krylov.add_assign(other.krylov);
        self.total_ns = self.total_ns.saturating_add(other.total_ns);
    }
}

/// Core-wide effective kinetics parameters computed from critical forward & adjoint flux
/// (`ATOME-SPEC-01` Eq. 2.11).
#[derive(Clone, Debug, PartialEq)]
pub struct KineticsParams {
    /// Effective delayed neutron fraction per delayed precursor family.
    pub beta_eff_i: Vec<f64>,
    /// Total effective delayed neutron fraction.
    pub beta_eff: f64,
    /// Prompt neutron generation time in seconds.
    pub lambda_gen_s: f64,
}

// - traits section                                                                   - //

/// Core neutronics solver contract (`ATOME-SPEC-02` Sec. 6.3).
pub trait NeutronicsOperator: Send + Sync {
    // required functions
    /// Returns the transport approximation mode (`TransportSp3` or `DiffusionP1`).
    fn mode(&self) -> TransportMode;
    /// Assembles the multi-group forward and transposed operators for `mesh` and `xs`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mesh` or `xs` fail validation or assembly.
    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, NeutronicsError>;
    /// Solves for the fundamental forward multiplication factor and flux eigenvector.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError>;
    /// Solves the discrete algebraic adjoint eigenvalue problem and validates criticality agreement.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError>;
}
