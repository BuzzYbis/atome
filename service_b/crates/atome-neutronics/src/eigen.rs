// SPDX-License-Identifier: MIT

//! Multi-group SP3/P1 eigensolvers (Adaptive Wielandt-Shifted Power Iteration & Krylov-Schur),
//! exact algebraic discrete adjoint (`M^T`, `F^T`), kinetics parameters, power normalization,
//! and exact perturbation reactivity (`ATOME-SPEC-01` Secs. 2.4-2.5, `ATOME-SPEC-02` Ch. 2).

use crate::NeutronicsError;
use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::bsr::find_bsr_entry;
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::transpose::reverse_group_index;
use atome_kernel::wielandt::{
    wielandt_cs_f64, wielandt_delta_min_f64, wielandt_shift_f64, wielandt_shift_raise_f64,
};
use atome_mesh::{BoundaryCond, GeometryEngine};
use rayon::prelude::*;

use crate::krylov::{
    Block2x2Precond, CompactSp3, GmresWorkspace, KrylovProfile, PAR_CELL_THRESHOLD,
    PcgWorkspace, PrecondKind, ScalarPrecond, dot, eisenstat_walker_tol, elapsed_ns,
    gmres_matrix_free_ws, p1_matvec, solve_p1_pcg_validated_ws_into_slice,
    solve_sp3_compact_pcg_ws_into_slice, solve_sp3_pcg_validated_ws_into_slice,
    sp3_matvec,
};
use crate::sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_within_group_with_pattern_prevalidated, validate_mesh_and_xs_all_groups,
};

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

// - enumerations section                                                             - //

/// Within-group preconditioner wrapper over `SP3` (`2x2` BSR) and `P1` (scalar CSR).
#[derive(Clone, Debug)]
enum WithinGroupPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl WithinGroupPrecond {
    // constructors
    fn build(
        op: &WithinGroupOperator,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        match op {
            WithinGroupOperator::Sp3(m) => {
                Ok(Self::Sp3(Block2x2Precond::build_validated(m, kind)?))
            }
            WithinGroupOperator::P1(m) => {
                Ok(Self::P1(ScalarPrecond::build_validated(m, kind)?))
            }
        }
    }

    // functions
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Sp3(p) => p.apply(r, z),
            Self::P1(p) => p.apply(r, z),
        }
    }
}

// - functions section                                                                - //

/// Dispatches a within-group matvec `y = A_g * x`, preferring [`CompactSp3`] when available.
fn matvec_within(
    op: &WithinGroupOperator,
    compact: Option<&CompactSp3>,
    x: &[f64],
    y: &mut [f64],
) {
    match (op, compact) {
        (WithinGroupOperator::Sp3(_), Some(c)) => c.matvec(x, y),
        (WithinGroupOperator::Sp3(m), None) => sp3_matvec(m, x, y),
        (WithinGroupOperator::P1(m), _) => p1_matvec(m, x, y),
    }
}

/// Compact (2-value face coupling) form of an `SP3` within-group operator, if applicable.
fn compact_within(
    op: &WithinGroupOperator,
) -> Result<Option<CompactSp3>, NeutronicsError> {
    match op {
        WithinGroupOperator::Sp3(m) => CompactSp3::try_from_bsr(m),
        WithinGroupOperator::P1(_) => Ok(None),
    }
}

// - constants section                                                                - //

/// Exact algebraic transpose of a within-group operator. Its sparsity is the symmetric mesh
/// pattern, whose own transpose map comes from the same `csr_transpose_u32_map`, so the result
/// is bitwise identical to [`MeshSparsityPattern`]'s pattern-based transpose.
/// Relative entrywise tolerance under which a within-group block counts as self-adjoint: assembly
/// evaluates `a_ij` and `a_ji` separately, and they agree to `~1e-16` of the largest entry.
const SELF_ADJOINT_RTOL: f64 = 1.0e-12;

// - functions section                                                                - //

/// `true` when `a` and `b` share a pattern and agree entrywise within [`SELF_ADJOINT_RTOL`] of
/// the largest magnitude in `a`.
fn within_near_equal(a: &WithinGroupOperator, b: &WithinGroupOperator) -> bool {
    fn close(x: &[f64], y: &[f64], scale: f64) -> bool {
        x.iter()
            .zip(y)
            .all(|(p, q)| (p - q).abs() <= SELF_ADJOINT_RTOL * scale)
    }
    match (a, b) {
        (WithinGroupOperator::Sp3(ma), WithinGroupOperator::Sp3(mb)) => {
            if ma.indptr != mb.indptr || ma.indices != mb.indices {
                return false;
            }
            let scale = ma
                .blocks
                .iter()
                .flatten()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            ma.blocks
                .iter()
                .zip(&mb.blocks)
                .all(|(x, y)| close(x, y, scale))
        }
        (WithinGroupOperator::P1(ma), WithinGroupOperator::P1(mb)) => {
            if ma.indptr != mb.indptr || ma.indices != mb.indices {
                return false;
            }
            let scale = ma.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            close(&ma.values, &mb.values, scale)
        }
        _ => false,
    }
}

/// Exact algebraic transpose of a within-group operator (`M_g^T`).
fn transpose_within(
    op: &WithinGroupOperator,
) -> Result<WithinGroupOperator, NeutronicsError> {
    match op {
        WithinGroupOperator::Sp3(m) => Ok(WithinGroupOperator::Sp3(m.transpose()?)),
        WithinGroupOperator::P1(m) => Ok(WithinGroupOperator::P1(m.transpose()?)),
    }
}

/// Dispatches workspace-backed in-place within-group `PCG` for `SP3` (compact or BSR) or `P1`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-backed in-place within-group PCG dispatcher"
)]
fn solve_within_with_precond_into_slice(
    op: &WithinGroupOperator,
    compact: Option<&CompactSp3>,
    precond: &WithinGroupPrecond,
    rhs: &[f64],
    x_out: &mut [f64],
    use_x_as_init: bool,
    tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<usize, NeutronicsError> {
    match (op, precond) {
        (WithinGroupOperator::Sp3(m), WithinGroupPrecond::Sp3(p)) => match compact {
            Some(c) => solve_sp3_compact_pcg_ws_into_slice(
                m,
                c,
                p,
                rhs,
                x_out,
                use_x_as_init,
                tol,
                max_iter,
                ws,
                prof,
            ),
            None => solve_sp3_pcg_validated_ws_into_slice(
                m,
                p,
                rhs,
                x_out,
                use_x_as_init,
                tol,
                max_iter,
                ws,
                prof,
            ),
        },
        (WithinGroupOperator::P1(m), WithinGroupPrecond::P1(p)) => {
            solve_p1_pcg_validated_ws_into_slice(
                m,
                p,
                rhs,
                x_out,
                use_x_as_init,
                tol,
                max_iter,
                ws,
                prof,
            )
        }
        _ => Err(NeutronicsError::InvalidInput(
            "WithinGroupOperator and preconditioner variant mismatch".to_string(),
        )),
    }
}

// - structures section                                                               - //

/// Complete assembled multi-group forward and `C7`-transposed adjoint discrete operator (`M, F, M^T, F^T`).
#[derive(Clone, Debug)]
pub struct MultiGroupOperator {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Number of mesh cells.
    pub n_cells: usize,
    /// Number of energy groups.
    pub n_groups: usize,
    /// Number of delayed neutron precursor families.
    pub delayed_groups: usize,
    /// Cell volumes in `cm^3`.
    pub cell_volumes: Vec<f64>,
    within_group: Vec<WithinGroupOperator>,
    /// Compact `SP3` product forms of `within_group` (`None` for `P1`).
    compact: Vec<Option<CompactSp3>>,
    /// `C7`-transposed adjoint parts, built on the first adjoint use: forward-only workloads
    /// (burnup, coupled TH, transients, perturbation solves) never pay for the transposes.
    adjoint: OnceLock<AdjointParts>,
    /// Forward within-group preconditioners, factored lazily on the first forward group solve:
    /// transient steps solve only the time-shifted operator, which carries its own factors.
    preconds: OnceLock<Vec<WithinGroupPrecond>>,
    /// Adjoint (`M^T`) preconditioners, factored lazily on the first adjoint solve so forward-only
    /// workloads (burnup, coupled TH) never pay for a second set of factorizations.
    preconds_t: OnceLock<Vec<WithinGroupPrecond>>,
    precond_kind: PrecondKind,
    /// Contiguous inter-group (`src != dst`) per-cell `S_0` scattering over rows `(cell, dst)`.
    scat_flat: FlatScatter,
    /// Whether any cell contains nonzero upscattering (`g_src > g_dst`).
    pub has_upscatter: bool,
    /// Cell-group `nu * Sigma_f` `[1/cm]`.
    pub nu_sig_f: Vec<f64>,
    /// Total fission spectrum `chi`.
    pub chi: Vec<f64>,
    /// Prompt fission spectrum `chi_p`.
    pub chi_p: Vec<f64>,
    /// Delayed fission spectrum `chi_d` per cell, family, group.
    pub chi_d: Vec<f64>,
    /// Delayed precursor yield fraction `beta_i` per cell and family.
    pub beta_i: Vec<f64>,
    /// Reciprocal group neutron speeds `1 / v_g` `[s/cm]`.
    pub inv_vel: Vec<f64>,
    /// Prompt fission energy deposition `kappa_p * Sigma_f` `[J*cm^2]`.
    pub kappa_prompt_sig_f: Vec<f64>,
    /// Decay heat energy deposition `kappa_d * Sigma_f` `[J*cm^2]`.
    pub kappa_decay_sig_f: Vec<f64>,
}

/// Flattened inter-group scattering: one CSR over rows `cell * G + g` holding only the
/// off-diagonal (`g' != g`) entries of the per-cell `G x G` matrices, in their original order, so
/// the hot loss/scatter loops stream contiguous arrays instead of chasing per-cell heap buffers.
#[derive(Clone, Debug, Default)]
struct FlatScatter {
    indptr: Vec<u32>,
    other: Vec<u32>,
    values: Vec<f64>,
}

impl FlatScatter {
    // constructors
    fn build(
        per_cell: &[CsrMatrixF64],
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let mut indptr = Vec::with_capacity(per_cell.len() * n_groups + 1);
        let mut other = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        for mat in per_cell {
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for (&c, &v) in
                        mat.indices[rs..re].iter().zip(mat.values[rs..re].iter())
                    {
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

    // functions
    /// Off-diagonal entries `(g', value)` of row `(cell, g)`.
    #[inline]
    fn row(&self, cell: usize, g: usize, n_groups: usize) -> (&[u32], &[f64]) {
        let (rs, re) = csr_row_range(&self.indptr, cell * n_groups + g);
        (&self.other[rs..re], &self.values[rs..re])
    }
}

/// Borrowed read-only view over flattened inter-group off-diagonal scattering CSR tables.
#[derive(Clone, Copy, Debug)]
pub struct FlatScatterView<'a> {
    /// Row pointers of length `n_cells * n_groups + 1`.
    pub indptr: &'a [u32],
    /// Source/destination group indices per off-diagonal entry.
    pub other: &'a [u32],
    /// Microscopic/macroscopic scattering cross-section values `[1/cm]`.
    pub values: &'a [f64],
}

impl FlatScatter {
    // functions
    /// Per-cell transpose over rows `(cell, src)`: row `(cell, src)` lists `(dst, S_0[dst][src])`
    /// in ascending `dst`, the entry order a CSR transpose of each cell matrix produces, so the
    /// result is bitwise identical to flattening the transposed `S_0^T` matrices.
    fn transpose_cells(
        &self,
        n_cells: usize,
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let n_rows = n_cells * n_groups;
        if self.indptr.len() != n_rows + 1 {
            return Err(NeutronicsError::InvalidInput(
                "flat scatter row count mismatch".to_string(),
            ));
        }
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
                    let src = u32_to_usize(src);
                    let c = counts.get_mut(src).ok_or_else(|| {
                        NeutronicsError::InvalidInput(format!(
                            "cell {cell} scatter source group {src} >= {n_groups}"
                        ))
                    })?;
                    *c += 1;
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

// - constants section                                                                - //

/// Cells per parallel block of the group-sweep scatter-source and scalar-flux kernels.
const SWEEP_CELL_BLOCK: usize = 4_096;

// - structures section                                                               - //

/// `C7`-transposed adjoint parts of a [`MultiGroupOperator`]: within-group `M_g^T`, their compact
/// `SP3` forms, and the inter-group `S_0^T` (rows `(cell, src)`).
#[derive(Clone, Debug)]
struct AdjointParts {
    within_group: Vec<WithinGroupOperator>,
    compact: Vec<Option<CompactSp3>>,
    scat_flat: FlatScatter,
}

impl AdjointParts {
    // constructors
    fn build(
        within_group: &[WithinGroupOperator],
        scat_flat: &FlatScatter,
        n_cells: usize,
    ) -> Result<Self, NeutronicsError> {
        let ng = within_group.len();
        let transpose_one = |op: &WithinGroupOperator| -> Result<_, NeutronicsError> {
            let op_t = transpose_within(op)?;
            let compact_t = compact_within(&op_t)?;
            Ok((op_t, compact_t))
        };
        let pairs: Vec<(WithinGroupOperator, Option<CompactSp3>)> =
            if ng >= 2 && n_cells >= 1_000 {
                within_group
                    .par_iter()
                    .map(transpose_one)
                    .collect::<Result<_, _>>()?
            } else {
                within_group
                    .iter()
                    .map(transpose_one)
                    .collect::<Result<_, _>>()?
            };
        let (within_group, compact) = pairs.into_iter().unzip();
        Ok(Self {
            within_group,
            compact,
            scat_flat: scat_flat.transpose_cells(n_cells, ng)?,
        })
    }
}

/// Per-group assembly output collected across parallel group workers.
struct GroupAsmEntry {
    op_g: WithinGroupOperator,
    compact_g: Option<CompactSp3>,
    wg_ns: u64,
}

// - functions section                                                                - //

/// Assembles one within-group operator and its optional [`CompactSp3`] representation.
fn assemble_group_entry(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    g: usize,
    pattern: &MeshSparsityPattern,
    record_prof: bool,
) -> Result<GroupAsmEntry, NeutronicsError> {
    let t0 = record_prof.then(Instant::now);
    let (op_g, _) =
        assemble_within_group_with_pattern_prevalidated(mode, mesh, xs, g, pattern)?;
    let compact_g = compact_within(&op_g)?;
    let wg_ns = t0.map_or(0, elapsed_ns);

    Ok(GroupAsmEntry {
        op_g,
        compact_g,
        wg_ns,
    })
}

/// Factors the forward within-group preconditioners, in parallel across groups for large meshes.
fn build_forward_preconds(
    within_group: &[WithinGroupOperator],
    kind: PrecondKind,
    n_cells: usize,
) -> Result<Vec<WithinGroupPrecond>, NeutronicsError> {
    let ng = within_group.len();
    if ng >= 2 && n_cells >= 1_000 {
        within_group
            .par_iter()
            .map(|op| WithinGroupPrecond::build(op, kind))
            .collect()
    } else {
        within_group
            .iter()
            .map(|op| WithinGroupPrecond::build(op, kind))
            .collect()
    }
}

/// Validates every per-cell `S_0` (dimensions and CSR invariants, as the eager transpose did)
/// and reports whether any cell upscatters (`g_src > g_dst`). Identical matrices are checked once.
fn validate_scatter_cells(xs: &MacroXsField) -> Result<bool, NeutronicsError> {
    let ng = xs.n_groups;
    let mut has_upscatter = false;
    let mut s0_cache: Vec<(&CsrMatrixF64, bool)> = Vec::with_capacity(8);

    for (i, s0) in xs.sig_s0_cells.iter().enumerate() {
        if let Some(&(_, cell_up)) = s0_cache.iter().find(|&&(k, _)| *k == *s0) {
            has_upscatter |= cell_up;
            continue;
        }
        if u32_to_usize(s0.n_rows) != ng || u32_to_usize(s0.n_cols) != ng {
            return Err(NeutronicsError::InvalidInput(format!(
                "cell {i} sig_s0 CSR dimensions != {ng}x{ng}"
            )));
        }
        s0.validate("CsrMatrixF64::transpose source")?;
        let mut cell_up = false;
        for dst in 0..ng {
            let (rs, re) = csr_row_range(&s0.indptr, dst);
            for k in rs..re {
                let src = u32_to_usize(s0.indices[k]);
                if src > dst && s0.values[k] != 0.0 {
                    cell_up = true;
                }
            }
        }
        has_upscatter |= cell_up;
        if s0_cache.len() < 8 {
            s0_cache.push((s0, cell_up));
        }
    }
    Ok(has_upscatter)
}

// - types section                                                                    - //

/// Paired per-group within-group operators and optional compact `SP3` views.
type WithinGroupBundle = (Vec<WithinGroupOperator>, Vec<Option<CompactSp3>>);

// - functions section                                                                - //

/// Factors the adjoint within-group preconditioners (cloning the forward factor whenever the
/// transposed operator is bitwise identical), in parallel across groups for large meshes.
fn build_adjoint_preconds(
    within_group: &[WithinGroupOperator],
    within_group_t: &[WithinGroupOperator],
    preconds: &[WithinGroupPrecond],
    kind: PrecondKind,
    n_cells: usize,
) -> Result<Vec<WithinGroupPrecond>, NeutronicsError> {
    let build_one = |g: usize| -> Result<WithinGroupPrecond, NeutronicsError> {
        if within_group_t[g] == within_group[g] {
            Ok(preconds[g].clone())
        } else {
            WithinGroupPrecond::build(&within_group_t[g], kind)
        }
    };
    let ng = within_group_t.len();
    if ng >= 2 && n_cells >= 1_000 {
        (0..ng).into_par_iter().map(build_one).collect()
    } else {
        (0..ng).map(build_one).collect()
    }
}

/// Prevalidates mesh/XS and assembles all energy-group operators (in parallel when `ng >= 2, nc >= 1000`).
fn assemble_all_groups_bundle(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    pattern: &MeshSparsityPattern,
    prof: Option<&mut AssembleProfile>,
) -> Result<WithinGroupBundle, NeutronicsError> {
    validate_mesh_and_xs_all_groups(mesh, xs, pattern)?;
    let ng = xs.n_groups;
    let nc = xs.n_cells;
    let record_prof = prof.is_some();
    let t_wall = record_prof.then(Instant::now);
    let use_par = ng >= 2 && nc >= 1_000;
    let entries: Vec<GroupAsmEntry> = if use_par {
        (0..ng)
            .into_par_iter()
            .map(|g| assemble_group_entry(mode, mesh, xs, g, pattern, record_prof))
            .collect::<Result<Vec<_>, NeutronicsError>>()?
    } else {
        (0..ng)
            .map(|g| assemble_group_entry(mode, mesh, xs, g, pattern, record_prof))
            .collect::<Result<Vec<_>, NeutronicsError>>()?
    };
    let par_wall_ns = t_wall.map_or(0, elapsed_ns);

    let mut within_group = Vec::with_capacity(ng);
    let mut compact = Vec::with_capacity(ng);
    let mut sum_wg = 0_u128;
    for entry in entries {
        sum_wg += u128::from(entry.wg_ns);
        within_group.push(entry.op_g);
        compact.push(entry.compact_g);
    }

    if let Some(p) = prof {
        let wg = if use_par {
            par_wall_ns
        } else {
            u64::try_from(sum_wg).unwrap_or(u64::MAX)
        };
        p.within_group_ns = p.within_group_ns.saturating_add(wg);
    }
    Ok((within_group, compact))
}

// - structures section                                                               - //

/// Reusable scratch buffers for multi-group Gauss-Seidel / within-group `PCG` sweeps.
#[derive(Default)]
pub(crate) struct GroupSweepWorkspace {
    pub(crate) x: Vec<f64>,
    group_rhs: Vec<f64>,
    phi0_cell: Vec<f64>,
    phi_scratch: Vec<f64>,
    res_buf: Vec<f64>,
    pcg_ws: PcgWorkspace,
}

impl GroupSweepWorkspace {
    // functions
    fn ensure(&mut self, total: usize, dof_g: usize, n_cells: usize, n_groups: usize) {
        if self.x.len() != total {
            self.x.resize(total, 0.0);
        }
        if self.group_rhs.len() != dof_g {
            self.group_rhs.resize(dof_g, 0.0);
        }
        let n_cg = n_cells * n_groups;
        if self.phi0_cell.len() != n_cg {
            self.phi0_cell.resize(n_cg, 0.0);
        }
    }
}

impl MultiGroupOperator {
    // functions
    /// Cell-level sparsity pattern `(indptr, indices)` the operator was assembled on: a verbatim
    /// copy of the mesh's [`crate::sp3::MeshSparsityPattern`], shared by every group (`None` for an
    /// operator without groups).
    pub(crate) fn cell_pattern(&self) -> Option<(&[u32], &[u32])> {
        self.within_group.first().map(|w| match w {
            WithinGroupOperator::Sp3(m) => (m.indptr.as_slice(), m.indices.as_slice()),
            WithinGroupOperator::P1(m) => (m.indptr.as_slice(), m.indices.as_slice()),
        })
    }

    /// Forward within-group preconditioners, factored on first use (thread-safe; a racing
    /// duplicate build is discarded).
    fn forward_preconds(&self) -> Result<&[WithinGroupPrecond], NeutronicsError> {
        if let Some(p) = self.preconds.get() {
            return Ok(p);
        }
        let built =
            build_forward_preconds(&self.within_group, self.precond_kind, self.n_cells)?;
        let _ = self.preconds.set(built);
        self.preconds.get().map(Vec::as_slice).ok_or_else(|| {
            NeutronicsError::NonConverged(
                "forward preconditioner cache unset".to_string(),
            )
        })
    }

    /// `C7`-transposed adjoint parts, built on first use (thread-safe; a racing duplicate build
    /// is discarded).
    fn adjoint_parts(&self) -> Result<&AdjointParts, NeutronicsError> {
        if let Some(a) = self.adjoint.get() {
            return Ok(a);
        }
        let built =
            AdjointParts::build(&self.within_group, &self.scat_flat, self.n_cells)?;
        let _ = self.adjoint.set(built);
        self.adjoint.get().ok_or_else(|| {
            NeutronicsError::NonConverged("adjoint operator cache unset".to_string())
        })
    }

    /// Whether every within-group block equals its exact `C7` transpose up to assembly round-off
    /// (same pattern, entries within [`SELF_ADJOINT_RTOL`] of the block's largest magnitude), i.e.
    /// the adjoint differs from the forward problem only through `S_0^T` and `F^T`. The transposes
    /// are built (and cached for the adjoint sweeps) on first use.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the transposed parts cannot be built.
    pub(crate) fn within_group_self_adjoint(&self) -> Result<bool, NeutronicsError> {
        let adj = self.adjoint_parts()?;
        Ok(adj
            .within_group
            .iter()
            .zip(&self.within_group)
            .all(|(t, f)| within_near_equal(f, t)))
    }

    /// Adjoint within-group preconditioners, factored on first use (thread-safe; a racing
    /// duplicate build is discarded).
    fn adjoint_preconds(&self) -> Result<&[WithinGroupPrecond], NeutronicsError> {
        if let Some(p) = self.preconds_t.get() {
            return Ok(p);
        }
        let built = build_adjoint_preconds(
            &self.within_group,
            &self.adjoint_parts()?.within_group,
            self.forward_preconds()?,
            self.precond_kind,
            self.n_cells,
        )?;
        let _ = self.preconds_t.set(built);
        self.preconds_t.get().map(Vec::as_slice).ok_or_else(|| {
            NeutronicsError::NonConverged(
                "adjoint preconditioner cache unset".to_string(),
            )
        })
    }

    /// Total unknowns across all groups (`G * 2 * n_cells` in `SP3`, `G * n_cells` in `P1`).
    #[must_use]
    pub fn total_dof(&self) -> usize {
        self.n_groups * self.dof_per_group()
    }

    /// Unknowns per energy group (`2 * n_cells` in `SP3`, `n_cells` in `P1`).
    #[must_use]
    pub fn dof_per_group(&self) -> usize {
        match self.mode {
            TransportMode::TransportSp3 => 2 * self.n_cells,
            TransportMode::DiffusionP1 => self.n_cells,
        }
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

    /// Cell volumes (`cm^3`) in canonical cell index order.
    #[must_use]
    pub fn cell_volumes(&self) -> &[f64] {
        &self.cell_volumes
    }

    /// Flattened CSR scatter slices `(indptr, other, values)` returned by [`Self::flat_scatter_parts`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if lazy adjoint assembly fails.
    pub fn flat_scatter_parts(
        &self,
        adjoint: bool,
    ) -> Result<FlatScatterView<'_>, NeutronicsError> {
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        Ok(FlatScatterView {
            indptr: &flat.indptr,
            other: &flat.other,
            values: &flat.values,
        })
    }

    /// Computes `sqrt(sum_g || |A_g| |phi_g| ||_2^2)` across all within-group matrices for
    /// Oettli--Prager backward-error floor evaluation on ill-conditioned high-aspect grids.
    #[must_use]
    pub(crate) fn abs_within_group_norm(&self, phi: &[f64]) -> f64 {
        let dof_g = self.dof_per_group();
        if phi.len() != self.total_dof() {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        for (g, wg) in self.within_group.iter().enumerate() {
            let pg = &phi[g * dof_g..(g + 1) * dof_g];
            match wg {
                WithinGroupOperator::Sp3(m) => {
                    for i in 0..self.n_cells {
                        let (s, e) = csr_row_range(&m.indptr, i);
                        let (mut a0, mut a1) = (0.0_f64, 0.0_f64);
                        for k in s..e {
                            let col = u32_to_usize(m.indices[k]);
                            let x0 = pg[2 * col].abs();
                            let x1 = pg[2 * col + 1].abs();
                            let b = m.blocks[k];
                            a0 += b[0].abs() * x0 + b[1].abs() * x1;
                            a1 += b[2].abs() * x0 + b[3].abs() * x1;
                        }
                        sum_sq += a0 * a0 + a1 * a1;
                    }
                }
                WithinGroupOperator::P1(m) => {
                    for i in 0..self.n_cells {
                        let (s, e) = csr_row_range(&m.indptr, i);
                        let mut a0 = 0.0_f64;
                        for k in s..e {
                            let col = u32_to_usize(m.indices[k]);
                            a0 += m.values[k].abs() * pg[col].abs();
                        }
                        sum_sq += a0 * a0;
                    }
                }
            }
        }
        sum_sq.sqrt()
    }

    /// Assembles all `G` within-group blocks, `C7`-verified transposed blocks and per-cell scattering
    /// transposes, and builds `IC(0)` / Block-Jacobi preconditioners.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `xs` dimensions mismatch `mesh`, MMS boundary faces are present, or assembly fails.
    pub fn assemble(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        let pattern = MeshSparsityPattern::build(mesh)?;
        Self::assemble_impl(mode, mesh, xs, precond, &pattern, None)
    }

    /// Assembles the multi-group operator using a precomputed immutable [`MeshSparsityPattern`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `pattern`, `mesh`, or `xs` fail validation or assembly.
    pub fn assemble_with_pattern(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
        pattern: &MeshSparsityPattern,
    ) -> Result<Self, NeutronicsError> {
        Self::assemble_impl(mode, mesh, xs, precond, pattern, None)
    }

    /// Assembles the multi-group operator and returns an [`AssembleProfile`] stage timing breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `xs` dimensions mismatch `mesh`, MMS boundary faces are present, or assembly fails.
    pub fn assemble_profiled(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
    ) -> Result<(Self, AssembleProfile), NeutronicsError> {
        let pattern = MeshSparsityPattern::build(mesh)?;
        Self::assemble_profiled_with_pattern(mode, mesh, xs, precond, &pattern)
    }

    /// Assembles the multi-group operator with a cached [`MeshSparsityPattern`] and returns
    /// an [`AssembleProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `pattern`, `mesh`, or `xs` fail validation or assembly.
    pub fn assemble_profiled_with_pattern(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
        pattern: &MeshSparsityPattern,
    ) -> Result<(Self, AssembleProfile), NeutronicsError> {
        let mut prof = AssembleProfile::default();
        let op = Self::assemble_impl(mode, mesh, xs, precond, pattern, Some(&mut prof))?;
        Ok((op, prof))
    }

    fn assemble_impl(
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
        pattern: &MeshSparsityPattern,
        mut prof: Option<&mut AssembleProfile>,
    ) -> Result<Self, NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let i_del = xs.delayed_groups;
        if nc == 0 || ng == 0 {
            return Err(NeutronicsError::InvalidInput(
                "MultiGroupOperator requires n_cells > 0 and n_groups > 0".to_string(),
            ));
        }
        if xs.n_cells != nc
            || xs.sig_s0_cells.len() != nc
            || xs.nu_sig_f.len() != nc * ng
            || xs.chi.len() != nc * ng
            || xs.chi_p.len() != nc * ng
            || xs.inv_vel.len() != nc * ng
            || xs.kappa_prompt_sig_f.len() != nc * ng
            || xs.kappa_decay_sig_f.len() != nc * ng
            || xs.beta_i.len() != nc * i_del
            || xs.chi_d.len() != nc * i_del * ng
        {
            return Err(NeutronicsError::InvalidInput(
                "MacroXsField dimensions do not match mesh n_cells / n_groups / delayed_groups"
                    .to_string(),
            ));
        }
        if mesh.faces().iter().any(|f| {
            matches!(
                f.kind,
                atome_mesh::FaceKind::Boundary(BoundaryCond::MmsFlux(_))
            )
        }) {
            return Err(NeutronicsError::InvalidInput(
                "MultiGroupOperator::assemble does not accept BoundaryCond::MmsFlux faces"
                    .to_string(),
            ));
        }

        let (within_group, compact) =
            assemble_all_groups_bundle(mode, mesh, xs, pattern, prof.as_deref_mut())?;
        // Profiled assemblies factor eagerly so the `precond` stage stays attributed to assembly.
        let preconds = OnceLock::new();
        if let Some(p) = prof.as_deref_mut() {
            let t_prec = Instant::now();
            let built = build_forward_preconds(&within_group, precond, nc)?;
            let _ = preconds.set(built);
            p.precond_build_ns = p.precond_build_ns.saturating_add(elapsed_ns(t_prec));
        }

        let t_scat = prof.as_ref().map(|_| Instant::now());
        let has_upscatter = validate_scatter_cells(xs)?;
        let scat_flat = FlatScatter::build(&xs.sig_s0_cells, ng)?;
        if let (Some(p), Some(s)) = (prof, t_scat) {
            p.scatter_transpose_ns = p.scatter_transpose_ns.saturating_add(elapsed_ns(s));
        }

        Ok(Self {
            mode,
            n_cells: nc,
            n_groups: ng,
            delayed_groups: i_del,
            cell_volumes: mesh.cell_volumes().to_vec(),
            within_group,
            compact,
            adjoint: OnceLock::new(),
            preconds,
            preconds_t: OnceLock::new(),
            precond_kind: precond,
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
        })
    }

    #[inline]
    fn add_isotropic_source(
        &self,
        out_group: &mut [f64],
        cell: usize,
        q_density_times_vol: f64,
    ) {
        match self.mode {
            TransportMode::TransportSp3 => {
                out_group[2 * cell] += q_density_times_vol;
                out_group[2 * cell + 1] += -2.0 * q_density_times_vol;
            }
            TransportMode::DiffusionP1 => {
                out_group[cell] += q_density_times_vol;
            }
        }
    }

    /// Scalar fluxes `phi0[g * n_cells + i]` for every group, reusing `phi` without allocating
    /// when already sized.
    fn scalar_flux_all_into(&self, x: &[f64], phi: &mut Vec<f64>) {
        let dof_g = self.dof_per_group();
        let need = self.n_groups * self.n_cells;
        phi.clear();
        if phi.capacity() < need {
            phi.reserve(need - phi.capacity());
        }
        for g in 0..self.n_groups {
            let xg = &x[g * dof_g..(g + 1) * dof_g];
            match self.mode {
                TransportMode::TransportSp3 => {
                    phi.extend(xg.as_chunks::<2>().0.iter().map(|p| p[0] - 2.0 * p[1]));
                }
                TransportMode::DiffusionP1 => phi.extend_from_slice(xg),
            }
        }
    }

    /// Scalar fluxes `phi0[g * n_cells + i]` for every group, evaluated once per operator application
    /// with exactly the expression of [`Self::scalar_flux_at`] (`phi0_hat - 2 * phi2` in `SP3`).
    fn scalar_flux_all(&self, x: &[f64]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(self.n_groups * self.n_cells);
        self.scalar_flux_all_into(x, &mut phi);
        phi
    }

    /// Adds `q` as an isotropic source in cell `i` of the group block starting at `g_off`
    /// (same arithmetic as [`Self::add_isotropic_source`]).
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

    /// Accumulates `sign * V_i * sum_{g' != g} S(i, g <- g') phi0(g', i)` into `y` for every group
    /// using the flattened scattering `flat` and precomputed scalar fluxes `phi`.
    fn add_flat_scatter(
        &self,
        flat: &FlatScatter,
        phi: &[f64],
        sign: f64,
        y: &mut [f64],
    ) {
        let (nc, ng, dof_g) = (self.n_cells, self.n_groups, self.dof_per_group());
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let eval_group = |g: usize, y_g: &mut [f64]| {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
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
                    if is_sp3 {
                        y_g[2 * i] += q;
                        y_g[2 * i + 1] += -2.0 * q;
                    } else {
                        y_g[i] += q;
                    }
                }
            }
        };
        if ng >= 4 && nc >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, y_g)| eval_group(g, y_g));
        } else {
            for (g, y_g) in y.chunks_mut(dof_g).enumerate() {
                eval_group(g, y_g);
            }
        }
    }

    /// Writes `y = M * x` (within-group loss minus off-diagonal `g' != g` scatter) into `y`.
    pub(crate) fn apply_m_into(
        &self,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_m vector length mismatch".to_string(),
            ));
        }
        if self.n_groups >= 4 && self.n_cells >= 256 {
            y.par_chunks_mut(dof_g).enumerate().for_each(|(g, y_g)| {
                let s = g * dof_g;
                matvec_within(
                    &self.within_group[g],
                    self.compact[g].as_ref(),
                    &x[s..s + dof_g],
                    y_g,
                );
            });
        } else {
            for (g, wg) in self.within_group.iter().enumerate().take(self.n_groups) {
                let s = g * dof_g;
                let e = s + dof_g;
                matvec_within(wg, self.compact[g].as_ref(), &x[s..e], &mut y[s..e]);
            }
        }
        if !self.scat_flat.other.is_empty() {
            self.scalar_flux_all_into(x, phi_scratch);
            self.add_flat_scatter(&self.scat_flat, phi_scratch, -1.0, y);
        }
        Ok(())
    }

    /// Evaluates `y = M * x` (loss + within-group operator minus off-diagonal `g' != g` scatter).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let total = self.total_dof();
        let mut y = vec![0.0_f64; total];
        let mut phi_scratch = Vec::new();
        self.apply_m_into(x, &mut phi_scratch, &mut y)?;
        Ok(y)
    }

    /// Writes `y = M^T * x` (exact algebraic discrete adjoint loss operator) into `y`.
    pub(crate) fn apply_m_transpose_into(
        &self,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_m_transpose vector length mismatch".to_string(),
            ));
        }
        let adj = self.adjoint_parts()?;
        for (g, wgt) in adj.within_group.iter().enumerate().take(self.n_groups) {
            let s = g * dof_g;
            let e = s + dof_g;
            matvec_within(wgt, adj.compact[g].as_ref(), &x[s..e], &mut y[s..e]);
        }
        if !adj.scat_flat.other.is_empty() {
            self.scalar_flux_all_into(x, phi_scratch);
            self.add_flat_scatter(&adj.scat_flat, phi_scratch, -1.0, y);
        }
        Ok(())
    }

    /// Evaluates `y = M^T * x` (exact algebraic transpose via the lazily built `C7` transposes `M_g^T` and `S_0^T`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_m_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let total = self.total_dof();
        let mut y = vec![0.0_f64; total];
        let mut phi_scratch = Vec::new();
        self.apply_m_transpose_into(x, &mut phi_scratch, &mut y)?;
        Ok(y)
    }

    /// Shared fission matvec kernel evaluating cell rates with `prod_xs` and emitting with `emit_xs`
    /// (swapped to `(chi, nu_sig_f)` for the discrete adjoint `F^T`).
    fn apply_f_impl(
        &self,
        x: &[f64],
        prod_xs: &[f64],
        emit_xs: &[f64],
        cell_rate_buf: &mut Vec<f64>,
        y: &mut [f64],
    ) {
        let (nc, ng, dof_g) = (self.n_cells, self.n_groups, self.dof_per_group());
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        cell_rate_buf.resize(nc, 0.0);

        let eval_rate = |i0: usize, rates: &mut [f64]| {
            for (loc, rate) in rates.iter_mut().enumerate() {
                let i = i0 + loc;
                let base = i * ng;
                let mut r = 0.0_f64;
                for g_src in 0..ng {
                    let g_off = g_src * dof_g;
                    let phi0 = if is_sp3 {
                        x[g_off + 2 * i] - 2.0 * x[g_off + 2 * i + 1]
                    } else {
                        x[g_off + i]
                    };
                    r += prod_xs[base + g_src] * phi0;
                }
                *rate = r * self.cell_volumes[i];
            }
        };

        if nc.saturating_mul(ng) >= 65_536 {
            const FISS_CELL_BLK: usize = 1_024;
            cell_rate_buf[..nc]
                .par_chunks_mut(FISS_CELL_BLK)
                .enumerate()
                .for_each(|(b, rates)| eval_rate(b * FISS_CELL_BLK, rates));
        } else {
            eval_rate(0, &mut cell_rate_buf[..nc]);
        }

        let cell_rates = &cell_rate_buf[..nc];
        let write_group = |g_dst: usize, yg: &mut [f64]| {
            for (i, &r) in cell_rates.iter().enumerate() {
                let q = if r == 0.0 {
                    0.0
                } else {
                    emit_xs[i * ng + g_dst] * r
                };
                if is_sp3 {
                    yg[2 * i] = q;
                    yg[2 * i + 1] = -2.0 * q;
                } else {
                    yg[i] = q;
                }
            }
        };

        if nc.saturating_mul(ng) >= 65_536 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g_dst, yg)| write_group(g_dst, yg));
        } else {
            for (g_dst, yg) in y.chunks_mut(dof_g).enumerate() {
                write_group(g_dst, yg);
            }
        }
    }

    /// Writes `y = F * x` (total fission production source) into `y`.
    pub(crate) fn apply_f_into(
        &self,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let total = self.total_dof();
        if x.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_f vector length mismatch".to_string(),
            ));
        }
        self.apply_f_impl(x, &self.nu_sig_f, &self.chi, phi_scratch, y);
        Ok(())
    }

    /// Evaluates `y = F * x` (total fission production source).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let total = self.total_dof();
        let mut y = vec![0.0_f64; total];
        let mut phi_scratch = Vec::new();
        self.apply_f_into(x, &mut phi_scratch, &mut y)?;
        Ok(y)
    }

    /// Writes `y = F^T * x` (discrete adjoint fission source) into `y`.
    pub(crate) fn apply_f_transpose_into(
        &self,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let total = self.total_dof();
        if x.len() != total || y.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_f_transpose vector length mismatch".to_string(),
            ));
        }
        self.apply_f_impl(x, &self.chi, &self.nu_sig_f, phi_scratch, y);
        Ok(())
    }

    /// Evaluates `y = F^T * x` (exact transposed fission source).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_f_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let total = self.total_dof();
        let mut y = vec![0.0_f64; total];
        let mut phi_scratch = Vec::new();
        self.apply_f_transpose_into(x, &mut phi_scratch, &mut y)?;
        Ok(y)
    }

    /// Evaluates `y = F_{d,i} * x` for delayed neutron family `family_idx` (`ATOME-SPEC-01` Eq. 2.11).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `family_idx` is out of range or `x.len()` mismatches [`Self::total_dof`].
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
            let delayed_prod = vol * beta * fiss_rate;
            if delayed_prod != 0.0 {
                let chi_base = (i * self.delayed_groups + family_idx) * self.n_groups;
                for g_dst in 0..self.n_groups {
                    let c = self.chi_d[chi_base + g_dst];
                    if c != 0.0 {
                        let d_off = g_dst * dof_g;
                        self.add_isotropic_source(
                            &mut y[d_off..d_off + dof_g],
                            i,
                            c * delayed_prod,
                        );
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates `y = F_p * x` (prompt fission production `(1 - sum_i beta_i) chi_p <nuSigma_f, phi0>`,
    /// `ATOME-SPEC-02` Eq. 3.1).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_f_prompt(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_f_prompt vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        let (nc, ng, idel) = (self.n_cells, self.n_groups, self.delayed_groups);
        let phi = self.scalar_flux_all(x);
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let mut beta_tot = 0.0_f64;
            let b_base = i * idel;
            for d in 0..idel {
                beta_tot += self.beta_i[b_base + d];
            }
            let prompt_frac = 1.0 - beta_tot;
            if prompt_frac == 0.0 {
                continue;
            }
            let base = i * ng;
            let mut fiss_rate = 0.0_f64;
            for g_src in 0..ng {
                fiss_rate += self.nu_sig_f[base + g_src] * phi[g_src * nc + i];
            }
            let prod = vol * prompt_frac * fiss_rate;
            if prod != 0.0 {
                for g_dst in 0..ng {
                    let c = self.chi_p[base + g_dst];
                    if c != 0.0 {
                        self.add_source_at(&mut y, g_dst * dof_g, i, c * prod);
                    }
                }
            }
        }
        Ok(y)
    }

    /// Evaluates fused transient fission source
    /// `y = inv_k0 * (F_p + sum_i w_{i,1} F_{d,i}) x` in one cell pass (`ATOME-SPEC-02` Eq. 3.8).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `w1.len() != delayed_groups` or `x.len() != total_dof`.
    pub fn apply_transient_fission(
        &self,
        inv_k0: f64,
        w1: &[f64],
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if w1.len() != self.delayed_groups || x.len() != total || !inv_k0.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "apply_transient_fission weight or flux length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        let (nc, ng, idel) = (self.n_cells, self.n_groups, self.delayed_groups);
        let phi = self.scalar_flux_all(x);
        let mut fiss_prod = vec![0.0_f64; nc];
        if nc >= 512 {
            fiss_prod
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, prod_out)| {
                    let base = i * ng;
                    let mut fiss_rate = 0.0_f64;
                    for g_src in 0..ng {
                        fiss_rate += self.nu_sig_f[base + g_src] * phi[g_src * nc + i];
                    }
                    *prod_out = self.cell_volumes[i] * inv_k0 * fiss_rate;
                });
        } else {
            for (i, (&vol, prod_out)) in self
                .cell_volumes
                .iter()
                .zip(fiss_prod.iter_mut())
                .enumerate()
            {
                let base = i * ng;
                let mut fiss_rate = 0.0_f64;
                for g_src in 0..ng {
                    fiss_rate += self.nu_sig_f[base + g_src] * phi[g_src * nc + i];
                }
                *prod_out = vol * inv_k0 * fiss_rate;
            }
        }
        let is_sp3 = matches!(self.mode, TransportMode::TransportSp3);
        let fill_group = |g_dst: usize, y_g: &mut [f64]| {
            for (i, &prod) in fiss_prod.iter().enumerate() {
                if prod == 0.0 {
                    continue;
                }
                let base = i * ng;
                let b_base = i * idel;
                let mut beta_tot = 0.0_f64;
                for d in 0..idel {
                    beta_tot += self.beta_i[b_base + d];
                }
                let mut src = prod * (1.0 - beta_tot) * self.chi_p[base + g_dst];
                for (d, &wd) in w1.iter().enumerate() {
                    let bd = self.beta_i[b_base + d];
                    if bd != 0.0 && wd != 0.0 {
                        src += prod * wd * bd * self.chi_d[(b_base + d) * ng + g_dst];
                    }
                }
                if src != 0.0 {
                    if is_sp3 {
                        y_g[2 * i] += src;
                        y_g[2 * i + 1] -= 2.0 * src;
                    } else {
                        y_g[i] += src;
                    }
                }
            }
        };
        if ng >= 4 && nc >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g_dst, y_g)| fill_group(g_dst, y_g));
        } else {
            for (g_dst, y_g) in y.chunks_mut(dof_g).enumerate() {
                fill_group(g_dst, y_g);
            }
        }
        Ok(y)
    }

    /// Accumulates delayed precursor emission `X_{d,i} u = V_k chi_{d,k,i,g} u_k [1; -2]`
    /// into output flux residual vector `y` (`ATOME-SPEC-02` Eq. 3.1).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `family_idx` is out of range or vector lengths mismatch `self`.
    pub fn apply_precursor_emission(
        &self,
        family_idx: usize,
        rate_per_cm3: &[f64],
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        if family_idx >= self.delayed_groups
            || rate_per_cm3.len() != self.n_cells
            || y.len() != self.total_dof()
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_precursor_emission invalid family index or vector length"
                    .to_string(),
            ));
        }
        for (i, (&vol, &rate)) in self
            .cell_volumes
            .iter()
            .zip(rate_per_cm3.iter())
            .enumerate()
        {
            let emit = vol * rate;
            if emit == 0.0 {
                continue;
            }
            let chi_base = (i * self.delayed_groups + family_idx) * self.n_groups;
            for g_dst in 0..self.n_groups {
                let c = self.chi_d[chi_base + g_dst];
                if c != 0.0 {
                    self.add_source_at(y, g_dst * dof_g, i, c * emit);
                }
            }
        }
        Ok(())
    }

    /// Computes per-cell fission neutron source density `sum_g nu * Sigma_{f,k,g} * phi_{0,k,g}` `[1/(cm^3*s)]`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn cell_fission_source_rate(
        &self,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        if x.len() != self.total_dof() {
            return Err(NeutronicsError::InvalidInput(
                "cell_fission_source_rate vector length mismatch".to_string(),
            ));
        }
        let (nc, ng) = (self.n_cells, self.n_groups);
        let phi = self.scalar_flux_all(x);
        let mut out = vec![0.0_f64; nc];
        for (i, rate_i) in out.iter_mut().enumerate() {
            let base = i * ng;
            let mut s = 0.0_f64;
            for g in 0..ng {
                s += self.nu_sig_f[base + g] * phi[g * nc + i];
            }
            *rate_i = s;
        }
        Ok(out)
    }

    /// Computes per-cell instantaneous prompt power density and delayed-decay-source power density
    /// `(q_prompt_w_cm3, q_decay_w_cm3)` `[W/cm^3]` (`ATOME-SPEC-01` Eq. 2.15).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn cell_prompt_and_decay_power(
        &self,
        x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
        if x.len() != self.total_dof() {
            return Err(NeutronicsError::InvalidInput(
                "cell_prompt_and_decay_power vector length mismatch".to_string(),
            ));
        }
        let (nc, ng) = (self.n_cells, self.n_groups);
        let phi = self.scalar_flux_all(x);
        let mut q_p = vec![0.0_f64; nc];
        let mut q_d = vec![0.0_f64; nc];
        for i in 0..nc {
            let base = i * ng;
            let mut sp = 0.0_f64;
            let mut sd = 0.0_f64;
            for g in 0..ng {
                let p0 = phi[g * nc + i];
                sp += self.kappa_prompt_sig_f[base + g] * p0;
                sd += self.kappa_decay_sig_f[base + g] * p0;
            }
            q_p[i] = sp;
            q_d[i] = sd;
        }
        Ok((q_p, q_d))
    }

    /// Evaluates `y = V_ref^{-1} * x` (`ATOME-SPEC-02` Eq. 3.3) using frozen reference volumes
    /// `volumes` (ensuring `<Phi_0^dagger, V_0^{-1} dPsi/dt> = 0` under thermal expansion).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `volumes.len() != n_cells` or `x.len() != total_dof`.
    pub fn apply_v_inv_with_volumes(
        &self,
        volumes: &[f64],
        include_phi2_dt: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if volumes.len() != self.n_cells || x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "apply_v_inv_with_volumes length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let ng = self.n_groups;
        let is_sp3 = matches!(self.mode, TransportMode::TransportSp3);
        let fill_group = |g: usize, y_g: &mut [f64]| {
            let g_off = g * dof_g;
            for (i, &vol) in volumes.iter().enumerate() {
                let w = vol * self.inv_vel[i * ng + g];
                if is_sp3 {
                    let p0h = x[g_off + 2 * i];
                    let p2 = x[g_off + 2 * i + 1];
                    y_g[2 * i] = w * (p0h - 2.0 * p2);
                    y_g[2 * i + 1] = w * (-2.0 * p0h + c22 * p2);
                } else {
                    y_g[i] = w * x[g_off + i];
                }
            }
        };
        if ng >= 4 && self.n_cells >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, y_g)| fill_group(g, y_g));
        } else {
            for (g, y_g) in y.chunks_mut(dof_g).enumerate() {
                fill_group(g, y_g);
            }
        }
        Ok(y)
    }

    /// Evaluates `y = V^{-1} * x` (`ATOME-SPEC-01` Eq. 2.8 & Proof P1a, times-5 scaled in `SP3`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `x.len()` does not equal [`Self::total_dof`].
    pub fn apply_v_inv(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        self.apply_v_inv_with_volumes(&self.cell_volumes, true, x)
    }

    /// Accumulates off-diagonal in-scatter `sum_{g' != g} V * sig_s0[g, g'] * phi0[g']` into
    /// `group_rhs` using the cell-major scalar flux cache `phi0_cell[cell * ng + g]`.
    fn accumulate_in_scatter_rhs_cell_cache(
        &self,
        flat: &FlatScatter,
        g: usize,
        phi0_cell: &[f64],
        group_rhs: &mut [f64],
    ) {
        if flat.other.is_empty() {
            return;
        }
        let ng = self.n_groups;
        let per_cell = self.dof_per_group() / self.n_cells.max(1);
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        // One cell block: the per-cell sums and source writes of the serial loop (bitwise the same
        // result for any block split; `add_source_at` semantics with the block-local index).
        let block = |i0: usize, rhs: &mut [f64]| {
            let n_loc = rhs.len() / per_cell;
            for (loc, &vol) in self.cell_volumes[i0..i0 + n_loc].iter().enumerate() {
                let i = i0 + loc;
                let (others, vals) = flat.row(i, g, ng);
                if others.is_empty() {
                    continue;
                }
                let phi_i = &phi0_cell[i * ng..(i + 1) * ng];
                let mut in_scat = 0.0_f64;
                for (&other, &v) in others.iter().zip(vals) {
                    in_scat += v * phi_i[u32_to_usize(other)];
                }
                if in_scat != 0.0 {
                    let q = vol * in_scat;
                    if is_sp3 {
                        rhs[2 * loc] += q;
                        rhs[2 * loc + 1] += -2.0 * q;
                    } else {
                        rhs[loc] += q;
                    }
                }
            }
        };
        let n = self.n_cells * per_cell;
        if self.n_cells >= PAR_CELL_THRESHOLD {
            group_rhs[..n]
                .par_chunks_mut(SWEEP_CELL_BLOCK * per_cell)
                .enumerate()
                .for_each(|(b, rhs)| block(b * SWEEP_CELL_BLOCK, rhs));
        } else {
            block(0, &mut group_rhs[..n]);
        }
    }

    /// Copies group `g`'s physical scalar flux (`phi0 - 2 * phi2` in `SP3`) into `phi0_cell`.
    fn update_phi0_cell_group(&self, x_g: &[f64], g: usize, phi0_cell: &mut [f64]) {
        let ng = self.n_groups;
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let block = |x: &[f64], phi: &mut [f64]| {
            if is_sp3 {
                let (pairs, _) = x.as_chunks::<2>();
                for (i, p) in pairs.iter().enumerate() {
                    phi[i * ng + g] = p[0] - 2.0 * p[1];
                }
            } else {
                for (i, &v) in x.iter().enumerate() {
                    phi[i * ng + g] = v;
                }
            }
        };
        let per_cell = if is_sp3 { 2 } else { 1 };
        let n_cells = x_g.len() / per_cell;
        if n_cells >= PAR_CELL_THRESHOLD {
            phi0_cell[..n_cells * ng]
                .par_chunks_mut(SWEEP_CELL_BLOCK * ng)
                .zip(x_g.par_chunks(SWEEP_CELL_BLOCK * per_cell))
                .for_each(|(phi, x)| block(x, phi));
        } else {
            block(x_g, phi0_cell);
        }
    }

    /// Populates the full cell-major scalar flux cache `phi0_cell[cell * ng + g]` from `x`.
    fn init_phi0_cell_all(&self, x: &[f64], phi0_cell: &mut [f64]) {
        let dof_g = self.dof_per_group();
        for g in 0..self.n_groups {
            let g_off = g * dof_g;
            self.update_phi0_cell_group(&x[g_off..g_off + dof_g], g, phi0_cell);
        }
    }

    /// Within-group operator, compact product form, and preconditioner of group `g` (forward or
    /// `C7`-transposed adjoint).
    fn group_system(
        &self,
        adjoint: bool,
        g: usize,
    ) -> Result<
        (
            &WithinGroupOperator,
            Option<&CompactSp3>,
            &WithinGroupPrecond,
        ),
        NeutronicsError,
    > {
        Ok(if adjoint {
            let adj = self.adjoint_parts()?;
            (
                &adj.within_group[g],
                adj.compact[g].as_ref(),
                &self.adjoint_preconds()?[g],
            )
        } else {
            (
                &self.within_group[g],
                self.compact[g].as_ref(),
                &self.forward_preconds()?[g],
            )
        })
    }

    /// Validates sweep RHS length, upscatter policy, and finiteness, returning `||rhs||_2`.
    fn validate_group_sweep_inputs(
        &self,
        rhs: &[f64],
        allow_upscatter: bool,
    ) -> Result<f64, NeutronicsError> {
        let total = self.total_dof();
        if rhs.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "group sweep rhs length mismatch".to_string(),
            ));
        }
        if !allow_upscatter && self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let b_norm = dot(rhs, rhs).sqrt();
        if !b_norm.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "group sweep rhs contains non-finite value".to_string(),
            ));
        }
        Ok(b_norm)
    }

    /// Solves `M x = rhs` (or `M^T x = rhs` when `adjoint`) by group Gauss-Seidel (downscatter in
    /// one sweep; reverse group order for adjoint) writing the solution into `ws.x`.
    pub(crate) fn solve_group_sweep_into(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        ws: &mut GroupSweepWorkspace,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let (inner_tol, allow_upscatter, max_inner) = inner_cfg;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        let b_norm = self.validate_group_sweep_inputs(rhs, allow_upscatter)?;
        ws.ensure(total, dof_g, self.n_cells, self.n_groups);
        if b_norm == 0.0 {
            ws.x.fill(0.0);
            return Ok(());
        }

        let has_init = match x_init {
            Some(init) if init.len() == total => {
                ws.x.copy_from_slice(init);
                if allow_upscatter {
                    self.init_phi0_cell_all(&ws.x, &mut ws.phi0_cell);
                }
                true
            }
            _ => {
                ws.x.fill(0.0);
                false
            }
        };
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };

        for sweep in 0..max_sweeps {
            if let Some(p) = prof.as_deref_mut() {
                p.group_sweeps = p.group_sweeps.saturating_add(1);
            }
            for step in 0..self.n_groups {
                let g = if adjoint {
                    reverse_group_index(self.n_groups, step)
                } else {
                    step
                };
                let g_off = g * dof_g;
                ws.group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                let t_sc = prof.as_ref().map(|_| Instant::now());
                self.accumulate_in_scatter_rhs_cell_cache(
                    flat,
                    g,
                    &ws.phi0_cell,
                    &mut ws.group_rhs,
                );
                if let (Some(p), Some(s)) = (prof.as_deref_mut(), t_sc) {
                    p.scatter_rhs_ns = p.scatter_rhs_ns.saturating_add(elapsed_ns(s));
                }
                let (op_g, compact_g, prec_g) = self.group_system(adjoint, g)?;
                let kprof = prof.as_deref_mut().map(|p| &mut p.krylov);
                let use_x_init = has_init || sweep > 0;
                solve_within_with_precond_into_slice(
                    op_g,
                    compact_g,
                    prec_g,
                    &ws.group_rhs,
                    &mut ws.x[g_off..g_off + dof_g],
                    use_x_init,
                    within_tol,
                    max_inner,
                    &mut ws.pcg_ws,
                    kprof,
                )?;
                if step + 1 < self.n_groups || allow_upscatter {
                    self.update_phi0_cell_group(
                        &ws.x[g_off..g_off + dof_g],
                        g,
                        &mut ws.phi0_cell,
                    );
                }
            }
            if !allow_upscatter {
                return Ok(());
            }
            if ws.res_buf.len() != total {
                ws.res_buf.resize(total, 0.0);
            }
            if adjoint {
                self.apply_m_transpose_into(&ws.x, &mut ws.phi_scratch, &mut ws.res_buf)?;
            } else {
                self.apply_m_into(&ws.x, &mut ws.phi_scratch, &mut ws.res_buf)?;
            }
            let res_norm = rhs
                .iter()
                .zip(&ws.res_buf)
                .map(|(bi, yi)| (bi - yi).powi(2))
                .sum::<f64>()
                .sqrt();
            if b_norm == 0.0 || res_norm <= upscat_tol * 4.0 * b_norm {
                return Ok(());
            }
        }
        Err(NeutronicsError::NonConverged(
            "upscatter Gauss-Seidel sweep did not converge".to_string(),
        ))
    }

    /// Allocating wrapper around [`Self::solve_group_sweep_into`].
    fn solve_group_sweep(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let mut ws = GroupSweepWorkspace::default();
        self.solve_group_sweep_into(adjoint, rhs, inner_cfg, x_init, &mut ws, prof)?;
        Ok(ws.x)
    }

    /// Applies `M^{-1} rhs` via forward Gauss-Seidel group sweep (`g = 0 .. G-1`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if dimensions fail, disallowed upscatter is present, or an inner solve fails.
    pub fn solve_m_inv(
        &self,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        self.solve_group_sweep(
            false,
            rhs,
            (inner_tol, allow_upscatter, max_inner),
            x_init,
            None,
        )
    }

    /// Applies `(M^T)^{-1} rhs` via `C7`-verified reverse Gauss-Seidel sweep (`g = G-1 .. 0`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if dimensions fail, disallowed upscatter is present, or an inner solve fails.
    pub fn solve_mt_inv(
        &self,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        self.solve_group_sweep(
            true,
            rhs,
            (inner_tol, allow_upscatter, max_inner),
            x_init,
            None,
        )
    }

    /// Read-only access to the within-group `SP3` 2x2 BSR operator for energy group `g`.
    #[must_use]
    pub fn within_group_sp3_bsr(&self, g: usize) -> Option<&Bsr2x2MatrixF64> {
        match self.within_group.get(g)? {
            WithinGroupOperator::Sp3(m) => Some(m),
            WithinGroupOperator::P1(_) => None,
        }
    }

    /// Read-only access to the `C7`-transposed within-group `SP3` 2x2 BSR operator for group `g`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if lazy adjoint transpose assembly fails.
    pub fn within_group_sp3_bsr_transpose(
        &self,
        g: usize,
    ) -> Result<Option<&Bsr2x2MatrixF64>, NeutronicsError> {
        let adj = self.adjoint_parts()?;
        Ok(match adj.within_group.get(g) {
            Some(WithinGroupOperator::Sp3(m)) => Some(m),
            _ => None,
        })
    }

    /// Accumulates off-diagonal forward in-scatter RHS contribution `+S_0(g'!=g -> g) phi(g')`
    /// (with `-2` moment weighting on `phi2` in `SP3` mode) into `out`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on group or slice dimension mismatch.
    pub fn apply_offdiag_scatter_group(
        &self,
        flux: &[f64],
        g: usize,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        self.accumulate_offdiag_scatter_impl(false, flux, g, out)
    }

    /// Accumulates off-diagonal transposed adjoint in-scatter RHS contribution `+S_0^T` into `out`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on dimension mismatch or lazy adjoint assembly failure.
    pub fn apply_offdiag_scatter_group_transpose(
        &self,
        adj: &[f64],
        g: usize,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        self.accumulate_offdiag_scatter_impl(true, adj, g, out)
    }

    /// Populates a caller-owned cell-major scalar flux buffer `phi0_cell` (`len == n_cells * n_groups`)
    /// from the full multi-group flux vector `flux` for zero-allocation repeated group sweeps.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on length mismatch.
    pub fn init_phi0_cell_cache(
        &self,
        flux: &[f64],
        phi0_cell: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let expect_phi0 = self.n_cells.checked_mul(self.n_groups).ok_or_else(|| {
            NeutronicsError::InvalidInput("phi0_cell size overflow".to_owned())
        })?;
        if flux.len() != self.total_dof() || phi0_cell.len() != expect_phi0 {
            return Err(NeutronicsError::InvalidInput(
                "init_phi0_cell_cache buffer dimension mismatch".to_owned(),
            ));
        }
        self.init_phi0_cell_all(flux, phi0_cell);
        Ok(())
    }

    /// Updates group `g` of a caller-owned `phi0_cell` cache after solving within-group vector `x_g`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on group or buffer dimension mismatch.
    pub fn update_phi0_cell_cache_group(
        &self,
        x_g: &[f64],
        g: usize,
        phi0_cell: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let expect_phi0 = self.n_cells.checked_mul(self.n_groups).ok_or_else(|| {
            NeutronicsError::InvalidInput("phi0_cell size overflow".to_owned())
        })?;
        if g >= self.n_groups
            || x_g.len() != self.dof_per_group()
            || phi0_cell.len() != expect_phi0
        {
            return Err(NeutronicsError::InvalidInput(
                "update_phi0_cell_cache_group buffer dimension mismatch".to_owned(),
            ));
        }
        self.update_phi0_cell_group(x_g, g, phi0_cell);
        Ok(())
    }

    /// Accumulates off-diagonal forward (`adjoint == false`) or transposed (`adjoint == true`)
    /// in-scatter RHS into `out` from a pre-populated `phi0_cell` cache without heap allocations.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on dimension mismatch or lazy adjoint assembly failure.
    pub fn accumulate_offdiag_scatter_cached(
        &self,
        adjoint: bool,
        g: usize,
        phi0_cell: &[f64],
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let expect_phi0 = self.n_cells.checked_mul(self.n_groups).ok_or_else(|| {
            NeutronicsError::InvalidInput("phi0_cell size overflow".to_owned())
        })?;
        let dof_g = self.dof_per_group();
        if g >= self.n_groups || phi0_cell.len() != expect_phi0 || out.len() != dof_g {
            return Err(NeutronicsError::InvalidInput(
                "accumulate_offdiag_scatter_cached buffer dimension mismatch".to_owned(),
            ));
        }
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        self.accumulate_in_scatter_rhs_cell_cache(flat, g, phi0_cell, out);
        Ok(())
    }

    /// Adds off-diagonal in-scatter (forward or adjoint) into group `g`'s RHS buffer `out`.
    fn accumulate_offdiag_scatter_impl(
        &self,
        adjoint: bool,
        flux: &[f64],
        g: usize,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        if g >= self.n_groups || flux.len() != self.total_dof() || out.len() != dof_g {
            return Err(NeutronicsError::InvalidInput(
                "off-diagonal scatter group or buffer dimension mismatch".to_owned(),
            ));
        }
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        if flat.other.is_empty() {
            return Ok(());
        }
        let mut phi0_cell = vec![0.0_f64; self.n_cells * self.n_groups];
        self.init_phi0_cell_all(flux, &mut phi0_cell);
        self.accumulate_in_scatter_rhs_cell_cache(flat, g, &phi0_cell, out);
        Ok(())
    }

    /// Computes cell-major scalar flux `phi_cell[i * ng + g]` so all energy groups of cell `i`
    /// are L1-cache-contiguous during scatter and fission dot products.
    fn scalar_flux_cell_major(&self, x: &[f64]) -> Vec<f64> {
        let (nc, ng, dof_g) = (self.n_cells, self.n_groups, self.dof_per_group());
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let mut phi_cell = vec![0.0_f64; nc * ng];
        let fill_cell = |i: usize, p_i: &mut [f64]| {
            for (g, slot) in p_i.iter_mut().enumerate() {
                let g_off = g * dof_g;
                *slot = if is_sp3 {
                    x[g_off + 2 * i] - 2.0 * x[g_off + 2 * i + 1]
                } else {
                    x[g_off + i]
                };
            }
        };
        if nc >= 512 {
            phi_cell
                .par_chunks_mut(ng)
                .enumerate()
                .for_each(|(i, p_i)| fill_cell(i, p_i));
        } else {
            for (i, p_i) in phi_cell.chunks_mut(ng).enumerate() {
                fill_cell(i, p_i);
            }
        }
        phi_cell
    }

    /// Directly computes the restricted 1-group cell-wise row-0 residual
    /// `b_c[i] = sum_g (r - (gamma_t V_ref^{-1} + M - F_tr) y)_{i, g, 0}` into a compact
    /// `Vec<f64>` of length `n_cells` without allocating full `O(N*G)` residual vectors or
    /// evaluating SP3 row-1 (`phi_2`) moments.
    ///
    /// Algebraically identical to `cmfd.restrict_row0(&(r - apply_space_time_a(y)))`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch.
    #[allow(
        clippy::too_many_arguments,
        reason = "direct row-0 coarse residual mirrors apply_space_time_a parameters"
    )]
    pub(crate) fn restrict_space_time_residual_row0(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        inv_k0: f64,
        w1: &[f64],
        r: &[f64],
        y: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let (nc, ng, dof_g, total) = (
            self.n_cells,
            self.n_groups,
            self.dof_per_group(),
            self.total_dof(),
        );
        if volumes.len() != nc
            || w1.len() != self.delayed_groups
            || r.len() != total
            || y.len() != total
        {
            return Err(NeutronicsError::InvalidInput(
                "restrict_space_time_residual_row0 dimension mismatch".to_string(),
            ));
        }
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let i_del = self.delayed_groups;
        let phi_cell = self.scalar_flux_cell_major(y);

        let eval_cell = |i: usize| -> f64 {
            let vol = self.cell_volumes[i];
            let base = i * ng;
            let p_i = &phi_cell[base..base + ng];
            let fiss_sum: f64 = self.nu_sig_f[base..base + ng]
                .iter()
                .zip(p_i)
                .map(|(&nsf, &pg)| nsf * pg)
                .sum();
            let fr = fiss_sum * inv_k0 * vol;
            let b_base = i * i_del;
            let beta_tot: f64 = self.beta_i[b_base..b_base + i_del].iter().sum();
            let chi_tot = if fr == 0.0 {
                0.0
            } else {
                let mut cs = 0.0_f64;
                for g in 0..ng {
                    let mut del_em = 0.0_f64;
                    for (d, &wd) in w1.iter().enumerate() {
                        del_em += wd
                            * self.beta_i[b_base + d]
                            * self.chi_d[(i * i_del + d) * ng + g];
                    }
                    cs += (1.0 - beta_tot) * self.chi_p[base + g] + del_em;
                }
                cs * fr
            };

            let mut res_i = chi_tot;
            for (g, &pg) in p_i.iter().enumerate() {
                let g_off = g * dof_g;
                let r0 = if is_sp3 {
                    r[g_off + 2 * i]
                } else {
                    r[g_off + i]
                };
                let l_row0 = match &self.within_group[g] {
                    WithinGroupOperator::Sp3(bsr) => {
                        let (s, e) = csr_row_range(&bsr.indptr, i);
                        let y_g = &y[g_off..g_off + dof_g];
                        let mut acc = 0.0_f64;
                        for k in s..e {
                            let col = u32_to_usize(bsr.indices[k]);
                            let blk = bsr.blocks[k];
                            acc += blk[0] * y_g[2 * col] + blk[1] * y_g[2 * col + 1];
                        }
                        acc
                    }
                    WithinGroupOperator::P1(csr) => {
                        let (s, e) = csr_row_range(&csr.indptr, i);
                        let y_g = &y[g_off..g_off + dof_g];
                        let mut acc = 0.0_f64;
                        for k in s..e {
                            acc += csr.values[k] * y_g[u32_to_usize(csr.indices[k])];
                        }
                        acc
                    }
                };
                let time_term = if gamma_t > 0.0 {
                    gamma_t * volumes[i] * self.inv_vel[base + g] * pg
                } else {
                    0.0
                };
                let mut scat = 0.0_f64;
                if !self.scat_flat.other.is_empty() {
                    let (others, vals) = self.scat_flat.row(i, g, ng);
                    for (&o, &v) in others.iter().zip(vals) {
                        scat += v * p_i[u32_to_usize(o)];
                    }
                }
                res_i += r0 - l_row0 - time_term + vol * scat;
            }
            res_i
        };

        let out: Vec<f64> = if nc >= 512 {
            (0..nc).into_par_iter().map(eval_cell).collect()
        } else {
            (0..nc).map(eval_cell).collect()
        };
        Ok(out)
    }

    /// Fused allocation-minimal space-time matrix-vector product:
    /// `y = (gamma_t V_ref^{-1} + M - F_tr) x`.
    ///
    /// Computes `within_group`, `gamma_t V_ref^{-1}`, off-diagonal scatter, and transient fission
    /// into a single `y` vector (sharing one scalar-flux scratch buffer and parallelizing across
    /// energy groups), avoiding two extra `O(N*G)` allocations and passes per GMRES iteration.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or invalid `gamma_t` / `w1`.
    #[allow(
        clippy::too_many_arguments,
        reason = "fused space-time matvec takes time-shift, volume, and delayed-weight parameters"
    )]
    pub fn apply_space_time_a(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let (nc, ng, dof_g, total) = (
            self.n_cells,
            self.n_groups,
            self.dof_per_group(),
            self.total_dof(),
        );
        if !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != nc
            || w1.len() != self.delayed_groups
            || x.len() != total
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_space_time_a dimension or parameter mismatch".to_string(),
            ));
        }
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let i_del = self.delayed_groups;
        let phi_cell = self.scalar_flux_cell_major(x);
        let cell_fiss = |i: usize| -> f64 {
            let base = i * ng;
            let s: f64 = self.nu_sig_f[base..base + ng]
                .iter()
                .zip(&phi_cell[base..base + ng])
                .map(|(&nsf, &pg)| nsf * pg)
                .sum();
            s * inv_k0 * self.cell_volumes[i]
        };
        let fiss_rate: Vec<f64> = if nc >= 512 {
            (0..nc).into_par_iter().map(cell_fiss).collect()
        } else {
            (0..nc).map(cell_fiss).collect()
        };

        let mut y = vec![0.0_f64; total];
        let eval_group = |g: usize, y_g: &mut [f64]| {
            let s = g * dof_g;
            let x_g = &x[s..s + dof_g];
            matvec_within(&self.within_group[g], self.compact[g].as_ref(), x_g, y_g);
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                if gamma_t > 0.0 {
                    let w = gamma_t * volumes[i] * self.inv_vel[i * ng + g];
                    if is_sp3 {
                        let p0h = x_g[2 * i];
                        let p2 = x_g[2 * i + 1];
                        y_g[2 * i] += w * (p0h - 2.0 * p2);
                        y_g[2 * i + 1] += w * (-2.0 * p0h + c22 * p2);
                    } else {
                        y_g[i] += w * x_g[i];
                    }
                }
                let mut src = 0.0_f64;
                if !self.scat_flat.other.is_empty() {
                    let (others, vals) = self.scat_flat.row(i, g, ng);
                    if !others.is_empty() {
                        let p_i = &phi_cell[i * ng..(i + 1) * ng];
                        let mut scat = 0.0_f64;
                        for (&o, &v) in others.iter().zip(vals) {
                            scat += v * p_i[u32_to_usize(o)];
                        }
                        src += vol * scat;
                    }
                }
                let fr = fiss_rate[i];
                if fr != 0.0 {
                    let b_base = i * i_del;
                    let mut beta_tot = 0.0_f64;
                    let mut del_em = 0.0_f64;
                    for (d, &wd) in w1.iter().enumerate() {
                        let bd = self.beta_i[b_base + d];
                        beta_tot += bd;
                        del_em += wd * bd * self.chi_d[(i * i_del + d) * ng + g];
                    }
                    let chi_eff = (1.0 - beta_tot) * self.chi_p[i * ng + g] + del_em;
                    src += chi_eff * fr;
                }
                if src != 0.0 {
                    if is_sp3 {
                        y_g[2 * i] -= src;
                        y_g[2 * i + 1] += 2.0 * src;
                    } else {
                        y_g[i] -= src;
                    }
                }
            }
        };
        if ng >= 4 && nc >= 256 {
            y.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, y_g)| eval_group(g, y_g));
        } else {
            for (g, y_g) in y.chunks_mut(dof_g).enumerate() {
                eval_group(g, y_g);
            }
        }
        Ok(y)
    }

    /// Evaluates `y = (gamma_t V_ref^{-1} + M) x` for time-shifted implicit neutron solves.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or negative/non-finite `gamma_t`.
    pub fn apply_time_shifted_m(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        if !gamma_t.is_finite() || gamma_t < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid time-shift coefficient gamma_t={gamma_t}"
            )));
        }
        let mut y = self.apply_m(x)?;
        if gamma_t > 0.0 {
            let vx = self.apply_v_inv_with_volumes(volumes, include_phi2_dt, x)?;
            for (yi, &vi) in y.iter_mut().zip(vx.iter()) {
                *yi += gamma_t * vi;
            }
        }
        Ok(y)
    }

    /// Builds a group-wise preconditioner for `(gamma_t V_ref^{-1} + M)` where `gamma_t = alpha_0 / dt`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `gamma_t < 0`, `volumes` mismatches `n_cells`, or diagonal blocks fail SPD checks.
    pub fn build_time_shifted_precond(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
    ) -> Result<TimeShiftedMPrecond, NeutronicsError> {
        self.build_time_shifted_precond_with_kind(
            gamma_t,
            volumes,
            include_phi2_dt,
            self.precond_kind,
        )
    }

    /// Builds per-group time-shifted operators `(gamma_t V_ref^{-1} + M_{gg})` with an explicit
    /// preconditioner kind (allowing transient assembly to pass `PrecondKind::None` for the
    /// steady operator and factorize only the time-shifted blocks once).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `gamma_t < 0`, volume lengths mismatch, or preconditioner build fails.
    pub fn build_time_shifted_precond_with_kind(
        &self,
        gamma_t: f64,
        volumes: &[f64],
        include_phi2_dt: bool,
        precond_kind: PrecondKind,
    ) -> Result<TimeShiftedMPrecond, NeutronicsError> {
        if !gamma_t.is_finite()
            || gamma_t < 0.0
            || volumes.len() != self.n_cells
            || volumes.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(NeutronicsError::InvalidInput(
                "invalid time-shifted preconditioner inputs".to_string(),
            ));
        }
        let ng = self.n_groups;
        let nc = self.n_cells;
        let c22 = if include_phi2_dt { 9.0 } else { 4.0 };
        let build_group = |g: usize| -> Result<
            (WithinGroupOperator, Option<CompactSp3>, WithinGroupPrecond),
            NeutronicsError,
        > {
            let mut op_g = self.within_group[g].clone();
            if gamma_t > 0.0 {
                match &mut op_g {
                    WithinGroupOperator::Sp3(bsr) => {
                        for (i, &vol) in volumes.iter().enumerate().take(nc) {
                            let w = gamma_t * vol * self.inv_vel[i * ng + g];
                            let col_u32 = usize_to_u32(i)?;
                            let k = find_bsr_entry(&bsr.indptr, &bsr.indices, i, col_u32)
                                .ok_or_else(|| {
                                    NeutronicsError::InvalidInput(format!(
                                        "missing BSR diagonal ({i},{i}) in time-shifted build"
                                    ))
                                })?;
                            bsr.blocks[k][0] += w;
                            bsr.blocks[k][1] += -2.0 * w;
                            bsr.blocks[k][2] += -2.0 * w;
                            bsr.blocks[k][3] += c22 * w;
                        }
                    }
                    WithinGroupOperator::P1(csr) => {
                        for (i, &vol) in volumes.iter().enumerate().take(nc) {
                            let w = gamma_t * vol * self.inv_vel[i * ng + g];
                            let col_u32 = usize_to_u32(i)?;
                            let k = find_bsr_entry(&csr.indptr, &csr.indices, i, col_u32)
                                .ok_or_else(|| {
                                    NeutronicsError::InvalidInput(format!(
                                        "missing CSR diagonal ({i},{i}) in time-shifted build"
                                    ))
                                })?;
                            csr.values[k] += w;
                        }
                    }
                }
            }
            let comp_g = compact_within(&op_g)?;
            let prec_g = WithinGroupPrecond::build(&op_g, precond_kind)?;
            Ok((op_g, comp_g, prec_g))
        };
        let parts: Vec<_> = if ng >= 4 && nc >= 256 {
            (0..ng)
                .into_par_iter()
                .map(build_group)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..ng).map(build_group).collect::<Result<Vec<_>, _>>()?
        };
        let mut within_group = Vec::with_capacity(ng);
        let mut compact = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        for (op_g, comp_g, prec_g) in parts {
            within_group.push(op_g);
            compact.push(comp_g);
            preconds.push(prec_g);
        }
        Ok(TimeShiftedMPrecond {
            within_group,
            compact,
            preconds,
        })
    }

    /// Builds an exact cell-wise 1-group Galerkin CMFD preconditioner for the space-time operator
    /// `A_st = gamma_t V_ref^{-1} + M - F_tr` using reference flux `phi_ref` (`toward-m10.md` §2.3).
    ///
    /// Returns `Ok(None)` when the mesh is too small (`< 4` cells), sparsity patterns differ across
    /// groups, or the coarse operator cannot be safely factored (caller falls back to fine `M^{-1}`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] only if `apply_time_shifted_m` or `apply_transient_fission` fails.
    /// Builds the exact Galerkin `1G` space-time `CMFD` coarse operator on the shared mesh CSR
    /// pattern and factors its full-matrix `ILU(0)` preconditioner.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "exact Galerkin 1G space-time CMFD assembly validates shared CSR pattern, collapses within-group coupling, and factors full-matrix ILU(0)"
    )]
    pub(crate) fn build_space_time_1g_cmfd(
        &self,
        gamma_t: f64,
        ref_volumes: &[f64],
        include_phi2_dt: bool,
        inv_k0: f64,
        w1: &[f64],
        phi_ref: &[f64],
    ) -> Result<Option<SpaceTimeCmfd>, NeutronicsError> {
        let nc = self.n_cells;
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        if nc < 4 || ng == 0 || phi_ref.len() != self.total_dof() {
            return Ok(None);
        }
        let max_phi = phi_ref.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_phi.is_finite() || max_phi <= 0.0 {
            return Ok(None);
        }
        let (indptr0, indices0): (&[u32], &[u32]) = match &self.within_group[0] {
            WithinGroupOperator::Sp3(b) => (&b.indptr, &b.indices),
            WithinGroupOperator::P1(c) => (&c.indptr, &c.indices),
        };
        for wg in &self.within_group[1..] {
            let (ip, idx): (&[u32], &[u32]) = match wg {
                WithinGroupOperator::Sp3(b) => (&b.indptr, &b.indices),
                WithinGroupOperator::P1(c) => (&c.indptr, &c.indices),
            };
            if ip != indptr0 || idx != indices0 {
                return Ok(None);
            }
        }
        let mut diag_slots = Vec::with_capacity(nc);
        for i in 0..nc {
            let (s, e) = csr_row_range(indptr0, i);
            let mut found = None;
            for k in s..e {
                let c = u32_to_usize(indices0[k]);
                if k > s && indices0[k] <= indices0[k - 1] {
                    return Ok(None);
                }
                if c == i {
                    found = Some(k);
                }
            }
            let Some(ds) = found else {
                return Ok(None);
            };
            diag_slots.push(ds);
        }

        let mut a_ref =
            self.apply_time_shifted_m(gamma_t, ref_volumes, include_phi2_dt, phi_ref)?;
        let f_ref = self.apply_transient_fission(inv_k0, w1, phi_ref)?;
        for (ai, &fi) in a_ref.iter_mut().zip(&f_ref) {
            *ai -= fi;
        }

        let nnz = indices0.len();
        let is_sp3 = matches!(self.mode, TransportMode::TransportSp3);
        let stride = if is_sp3 { 2 } else { 1 };
        let compute_row = |i: usize| -> Vec<f64> {
            let (s, e) = csr_row_range(indptr0, i);
            let mut row_vals = vec![0.0_f64; e - s];
            let mut row_sum = 0.0_f64;
            for g in 0..ng {
                row_sum += a_ref[g * dof_g + stride * i];
            }
            let mut off_sum = 0.0_f64;
            let mut diag_local = 0_usize;
            for (loc, k) in (s..e).enumerate() {
                let j = u32_to_usize(indices0[k]);
                if j == i {
                    diag_local = loc;
                    continue;
                }
                let mut v = 0.0_f64;
                if is_sp3 {
                    for (g, wg) in self.within_group.iter().enumerate() {
                        if let WithinGroupOperator::Sp3(bsr) = wg {
                            let blk = bsr.blocks[k];
                            let p0h = phi_ref[g * dof_g + 2 * j];
                            let p2 = phi_ref[g * dof_g + 2 * j + 1];
                            v += blk[0] * p0h + blk[1] * p2;
                        }
                    }
                } else {
                    for (g, wg) in self.within_group.iter().enumerate() {
                        if let WithinGroupOperator::P1(csr) = wg {
                            v += csr.values[k] * phi_ref[g * dof_g + j];
                        }
                    }
                }
                row_vals[loc] = v;
                off_sum += v;
            }
            row_vals[diag_local] = row_sum - off_sum;
            row_vals
        };

        let mut values = Vec::with_capacity(nnz);
        if nc >= 512 {
            let rows: Vec<Vec<f64>> = (0..nc).into_par_iter().map(compute_row).collect();
            for r in rows {
                values.extend_from_slice(&r);
            }
        } else {
            for i in 0..nc {
                values.extend_from_slice(&compute_row(i));
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }

        let mean_diag =
            diag_slots.iter().map(|&ds| values[ds].abs()).sum::<f64>() / usize_to_f64(nc);
        if !mean_diag.is_finite() || mean_diag <= 0.0 {
            return Ok(None);
        }
        // Full-matrix serial ILU(0) over all `nc` coarse cells: preserves every axial and lateral
        // edge (no slab-boundary coupling loss on near-critical cores) and runs completely inside
        // L2 cache without Rayon thread-pool barriers. Regularizes any near-zero pivot locally
        // instead of aborting the whole factorization to Jacobi.
        let mut lu = values.clone();
        let mut inv_diag = vec![0.0_f64; nc];
        let pivot_floor = (1.0e-8 * mean_diag).max(1.0e-30);
        let mut is_ilu = true;
        for i in 0..nc {
            let (s_i, e_i) = csr_row_range(indptr0, i);
            let d_i = diag_slots[i];
            for k in s_i..d_i {
                let col = u32_to_usize(indices0[k]);
                let mult = lu[k] * inv_diag[col];
                if !mult.is_finite() {
                    is_ilu = false;
                    break;
                }
                lu[k] = mult;
                let (_, e_c) = csr_row_range(indptr0, col);
                let mut p_c = diag_slots[col] + 1;
                let mut p_i = k + 1;
                while p_c < e_c && p_i < e_i {
                    let jc = indices0[p_c];
                    let ji = indices0[p_i];
                    match jc.cmp(&ji) {
                        std::cmp::Ordering::Equal => {
                            lu[p_i] -= mult * lu[p_c];
                            p_c += 1;
                            p_i += 1;
                        }
                        std::cmp::Ordering::Less => p_c += 1,
                        std::cmp::Ordering::Greater => p_i += 1,
                    }
                }
            }
            if !is_ilu {
                break;
            }
            let raw_piv = lu[d_i];
            if !raw_piv.is_finite() {
                is_ilu = false;
                break;
            }
            let piv = if raw_piv.abs() < pivot_floor {
                let sign = if raw_piv < 0.0 { -1.0 } else { 1.0 };
                let reg = sign * pivot_floor;
                lu[d_i] = reg;
                reg
            } else {
                raw_piv
            };
            inv_diag[i] = 1.0 / piv;
        }
        if !is_ilu {
            for (i, &ds) in diag_slots.iter().enumerate() {
                let d = values[ds];
                if !d.is_finite() || d.abs() <= 1.0e-30 {
                    return Ok(None);
                }
                inv_diag[i] = 1.0 / d;
            }
        }
        Ok(Some(SpaceTimeCmfd {
            nc,
            ng,
            dof_g,
            is_sp3,
            indptr: indptr0.to_vec(),
            indices: indices0.to_vec(),
            diag_slots,
            values,
            lu,
            inv_diag,
            is_ilu,
            phi_ref: phi_ref.to_vec(),
        }))
    }

    /// Applies `(gamma_t V_ref^{-1} + M)^{-1} rhs` via forward Gauss-Seidel group sweep using a
    /// prebuilt [`TimeShiftedMPrecond`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on dimension mismatch, disallowed upscatter, or inner PCG failure.
    /// Strictly linear block-downscatter preconditioner for `(gamma_t V_ref^{-1} + M)^{-1} rhs`
    /// using `n_sweeps` fixed Richardson-preconditioned `IC(0)` sweeps per group (no nested PCG).
    ///
    /// Being a fixed linear operator, it preserves exact right-preconditioned GMRES orthogonality
    /// and converges to full `linear_tol` (including `1e-13` verification tolerances) while
    /// avoiding serial per-group inner PCG solves.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch or if upscatter is present.
    pub fn apply_time_shifted_m_precond(
        &self,
        precond: &TimeShiftedMPrecond,
        rhs: &[f64],
        n_sweeps: usize,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if precond.within_group.len() != ng || rhs.len() != total || n_sweeps == 0 {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond dimension mismatch".to_string(),
            ));
        }
        if self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "apply_time_shifted_m_precond requires downscatter-only operator"
                    .to_string(),
            ));
        }
        let mut x = vec![0.0_f64; total];
        let mut group_rhs = vec![0.0_f64; dof_g];
        let mut phi0_cell = vec![0.0_f64; self.n_cells * ng];
        let mut tmp = if n_sweeps > 1 {
            vec![0.0_f64; dof_g]
        } else {
            Vec::new()
        };
        let mut corr = if n_sweeps > 1 {
            vec![0.0_f64; dof_g]
        } else {
            Vec::new()
        };
        for g in 0..ng {
            let g_off = g * dof_g;
            group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
            self.accumulate_in_scatter_rhs_cell_cache(
                &self.scat_flat,
                g,
                &phi0_cell,
                &mut group_rhs,
            );
            let x_g = &mut x[g_off..g_off + dof_g];
            precond.preconds[g].apply(&group_rhs, x_g);
            for _ in 1..n_sweeps {
                matvec_within(
                    &precond.within_group[g],
                    precond.compact[g].as_ref(),
                    x_g,
                    &mut tmp,
                );
                for (ti, &bi) in tmp.iter_mut().zip(group_rhs.iter()) {
                    *ti = bi - *ti;
                }
                precond.preconds[g].apply(&tmp, &mut corr);
                for (xi, &ci) in x_g.iter_mut().zip(corr.iter()) {
                    *xi += ci;
                }
            }
            if g + 1 < ng {
                self.update_phi0_cell_group(x_g, g, &mut phi0_cell);
            }
        }
        Ok(x)
    }

    /// Solves `(gamma_t V_ref^{-1} + M) x = rhs` via per-group preconditioned PCG sweeps
    /// (supporting thermal upscatter Gauss-Seidel when `allow_upscatter` is `true`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on length mismatch, invalid upscatter setting, or non-convergence.
    pub fn solve_time_shifted_m_inv(
        &self,
        precond: &TimeShiftedMPrecond,
        rhs: &[f64],
        inner_tol: f64,
        allow_upscatter: bool,
        max_inner: usize,
        x_init: Option<&[f64]>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let ng = self.n_groups;
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if precond.within_group.len() != ng || rhs.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "time-shifted M^{-1} length mismatch".to_string(),
            ));
        }
        if !allow_upscatter && self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let b_norm = dot(rhs, rhs).sqrt();
        if !b_norm.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "time-shifted rhs contains non-finite value".to_string(),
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
        let mut phi0_cell = vec![0.0_f64; self.n_cells * ng];
        if x_init.is_some() && allow_upscatter {
            self.init_phi0_cell_all(&x, &mut phi0_cell);
        }
        let mut pcg_ws = PcgWorkspace::default();
        let upscat_tol = inner_tol.min(1.0e-8);
        let within_tol = if allow_upscatter {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if allow_upscatter { 300 } else { 1 };
        let mut prev_g = vec![0.0_f64; if allow_upscatter { dof_g } else { 0 }];
        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            for g in 0..ng {
                let g_off = g * dof_g;
                group_rhs.copy_from_slice(&rhs[g_off..g_off + dof_g]);
                self.accumulate_in_scatter_rhs_cell_cache(
                    &self.scat_flat,
                    g,
                    &phi0_cell,
                    &mut group_rhs,
                );
                if allow_upscatter {
                    prev_g.copy_from_slice(&x[g_off..g_off + dof_g]);
                }
                solve_within_with_precond_into_slice(
                    &precond.within_group[g],
                    precond.compact[g].as_ref(),
                    &precond.preconds[g],
                    &group_rhs,
                    &mut x[g_off..g_off + dof_g],
                    allow_upscatter && sweep > 0,
                    within_tol,
                    max_inner,
                    &mut pcg_ws,
                    None,
                )?;
                let x_g = &x[g_off..g_off + dof_g];
                if allow_upscatter {
                    for (&sk, &xk) in x_g.iter().zip(prev_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                }
                if g + 1 < ng || allow_upscatter {
                    self.update_phi0_cell_group(x_g, g, &mut phi0_cell);
                }
            }
            if !allow_upscatter || max_delta <= upscat_tol * max_norm.max(1.0) {
                return Ok(x);
            }
        }
        Err(NeutronicsError::NonConverged(
            "time-shifted upscatter sweep did not converge".to_string(),
        ))
    }
}

/// Prebuilt `(gamma_t V_ref^{-1} + M)` within-group operators and preconditioners for transient
/// linear solves (`ATOME-SPEC-02` Eqs. 3.8 & 3.12).
#[derive(Clone, Debug)]
pub struct TimeShiftedMPrecond {
    within_group: Vec<WithinGroupOperator>,
    compact: Vec<Option<CompactSp3>>,
    preconds: Vec<WithinGroupPrecond>,
}

/// Exact 1-group cell-wise Galerkin CMFD coarse preconditioner for the space-time linear system
/// `(gamma_t V^{-1} + M - F_tr) x = b` (`toward-m10.md` §2.3 & Finding #11).
pub(crate) struct SpaceTimeCmfd {
    nc: usize,
    ng: usize,
    dof_g: usize,
    is_sp3: bool,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    values: Vec<f64>,
    lu: Vec<f64>,
    inv_diag: Vec<f64>,
    is_ilu: bool,
    phi_ref: Vec<f64>,
}

impl SpaceTimeCmfd {
    // functions
    pub(crate) fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.nc;
        for (i, yi) in y[..nc].iter_mut().enumerate() {
            let (s, e) = csr_row_range(&self.indptr, i);
            let mut acc = 0.0_f64;
            for (&col, &val) in self.indices[s..e].iter().zip(&self.values[s..e]) {
                acc += val * x[u32_to_usize(col)];
            }
            *yi = acc;
        }
    }

    fn apply_precond(&self, rhs: &[f64], out: &mut [f64]) {
        let nc = self.nc;
        if !self.is_ilu {
            for ((dst, &r), &id) in
                out[..nc].iter_mut().zip(&rhs[..nc]).zip(&self.inv_diag)
            {
                *dst = r * id;
            }
            return;
        }
        for i in 0..nc {
            let s = u32_to_usize(self.indptr[i]);
            let d = self.diag_slots[i];
            let mut sum = rhs[i];
            for k in s..d {
                sum -= self.lu[k] * out[u32_to_usize(self.indices[k])];
            }
            out[i] = sum;
        }
        for i in (0..nc).rev() {
            let d = self.diag_slots[i];
            let e = u32_to_usize(self.indptr[i + 1]);
            let mut sum = out[i];
            for k in (d + 1)..e {
                sum -= self.lu[k] * out[u32_to_usize(self.indices[k])];
            }
            out[i] = sum * self.inv_diag[i];
        }
    }

    /// Restricts a fine residual vector onto cell-wise 1-group balance by summing row-0 entries
    /// across all energy groups `g = 0..ng`.
    pub(crate) fn restrict_row0(&self, fine: &[f64]) -> Vec<f64> {
        let (nc, ng, dof_g) = (self.nc, self.ng, self.dof_g);
        let stride = if self.is_sp3 { 2 } else { 1 };
        let mut r_c = vec![0.0_f64; nc];
        if nc >= 4096 {
            r_c.par_iter_mut().enumerate().for_each(|(i, ri)| {
                let mut sum = 0.0_f64;
                for g in 0..ng {
                    sum += fine[g * dof_g + stride * i];
                }
                *ri = sum;
            });
        } else {
            for (i, ri) in r_c.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for g in 0..ng {
                    sum += fine[g * dof_g + stride * i];
                }
                *ri = sum;
            }
        }
        r_c
    }

    /// Prolongs coarse cell multipliers `e_c` using `phi_ref` and accumulates into `fine` in place.
    pub(crate) fn prolong_add(&self, e_c: &[f64], fine: &mut [f64]) {
        let (nc, dof_g) = (self.nc, self.dof_g);
        let is_sp3 = self.is_sp3;
        let update_group = |g: usize, f_g: &mut [f64]| {
            let p_g = &self.phi_ref[g * dof_g..(g + 1) * dof_g];
            if is_sp3 {
                for (i, &ec) in e_c.iter().enumerate().take(nc) {
                    f_g[2 * i] += ec * p_g[2 * i];
                    f_g[2 * i + 1] += ec * p_g[2 * i + 1];
                }
            } else {
                for (i, &ec) in e_c.iter().enumerate().take(nc) {
                    f_g[i] += ec * p_g[i];
                }
            }
        };
        if self.ng >= 4 && nc >= 256 {
            fine.par_chunks_mut(dof_g)
                .enumerate()
                .for_each(|(g, f_g)| update_group(g, f_g));
        } else {
            for (g, f_g) in fine.chunks_mut(dof_g).enumerate() {
                update_group(g, f_g);
            }
        }
    }

    /// Solves the 1-group Galerkin coarse system `A_c e_c = R(r_fine)` via L2-cache serial
    /// full-matrix `ILU(0)` `BiCGSTAB` to relative tolerance `rel_tol`.
    pub(crate) fn solve_correction(
        &self,
        r_fine: &[f64],
        rel_tol: f64,
    ) -> Option<Vec<f64>> {
        let b = self.restrict_row0(r_fine);
        self.solve_coarse_rhs(b, rel_tol, 80)
    }

    /// Solves `A_c e_c = b` for a pre-restricted coarse RHS `b` (`len == nc`) with capped iterations.
    pub(crate) fn solve_coarse_rhs(
        &self,
        b: Vec<f64>,
        rel_tol: f64,
        max_iters: usize,
    ) -> Option<Vec<f64>> {
        let n = self.nc;
        if b.len() != n {
            return None;
        }
        let b_norm = dot(&b, &b).sqrt();
        if !b_norm.is_finite() {
            return None;
        }
        if b_norm == 0.0 {
            return Some(vec![0.0_f64; n]);
        }
        let tol = rel_tol.clamp(1.0e-12, 1.0e-2) * b_norm;
        let mut x = vec![0.0_f64; n];
        let mut r = b.clone();
        let r_hat = b;
        let mut p = r.clone();
        let mut v = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        let mut s = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        let mut t = vec![0.0_f64; n];

        let mut rho_prev = dot(&r_hat, &r);
        if !rho_prev.is_finite() || rho_prev.abs() <= 1.0e-300 {
            return None;
        }

        for _iter in 0..max_iters.max(1) {
            self.apply_precond(&p, &mut y);
            self.matvec(&y, &mut v);
            let denom = dot(&r_hat, &v);
            if !denom.is_finite() || denom.abs() <= 1.0e-300 {
                return None;
            }
            let alpha = rho_prev / denom;
            let mut s_norm_sq = 0.0_f64;
            for ((sk, &rk), &vk) in s.iter_mut().zip(&r).zip(&v) {
                let sv = rk - alpha * vk;
                *sk = sv;
                s_norm_sq += sv * sv;
            }
            if !s_norm_sq.is_finite() {
                return None;
            }
            if s_norm_sq.sqrt() <= tol {
                for (xk, &yk) in x.iter_mut().zip(&y) {
                    *xk += alpha * yk;
                }
                return x.iter().all(|val| val.is_finite()).then_some(x);
            }

            self.apply_precond(&s, &mut z);
            self.matvec(&z, &mut t);
            let mut tt = 0.0_f64;
            let mut ts = 0.0_f64;
            for (&tk, &sk) in t.iter().zip(&s) {
                tt += tk * tk;
                ts += tk * sk;
            }
            if !tt.is_finite() || tt <= 1.0e-300 || !ts.is_finite() {
                return None;
            }
            let omega = ts / tt;
            if !omega.is_finite() || omega == 0.0 {
                return None;
            }
            let mut r_norm_sq = 0.0_f64;
            for i in 0..n {
                x[i] += alpha * y[i] + omega * z[i];
                let ri = s[i] - omega * t[i];
                r[i] = ri;
                r_norm_sq += ri * ri;
            }
            if !r_norm_sq.is_finite() {
                return None;
            }
            if r_norm_sq.sqrt() <= tol {
                return x.iter().all(|val| val.is_finite()).then_some(x);
            }
            let rho_new = dot(&r_hat, &r);
            if !rho_new.is_finite() || rho_new.abs() <= 1.0e-300 {
                return None;
            }
            let beta = (rho_new / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                return None;
            }
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            rho_prev = rho_new;
        }
        x.iter().all(|val| val.is_finite()).then_some(x)
    }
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

// - structures section                                                               - //

/// Default Level 1 FVM-SP3 / P1 multi-group criticality & discrete adjoint solver.
#[derive(Clone, Copy, Debug)]
pub struct FvmNeutronicsSolver {
    /// Transport approximation (`TransportSp3` or `DiffusionP1`).
    pub mode: TransportMode,
    /// Eigenvalue solver configuration parameters.
    pub config: EigenConfig,
}

/// Borrowed Arnoldi basis and real Schur `(Q, T)` matrices passed to [`FvmNeutronicsSolver::extract_ritz_solutions`].
struct SchurContext<'a> {
    basis: &'a [Vec<f64>],
    q: &'a [Vec<f64>],
    t: &'a [Vec<f64>],
    t_norm: f64,
}

// - types section                                                                    - //

/// Initial Wielandt state `(phi, q, k, k_prev, outer_rel, warm_cap)`.
type WielandtInitState = (Vec<f64>, Vec<f64>, f64, f64, f64, usize);

/// Paired eigenvalue solution and detailed profiling counters.
pub type ProfiledEigen = (EigenSolution, EigenProfile);

// - structures section                                                               - //

/// Reusable workspace for Wielandt-shifted power iteration and its inner `FGMRES` solves.
#[derive(Default)]
struct WielandtWorkspace {
    sweep_ws: GroupSweepWorkspace,
    gmres_ws: GmresWorkspace,
    phi_scratch: Vec<f64>,
    fv_buf: Vec<f64>,
    rhs: Vec<f64>,
    phi_t: Vec<f64>,
    q_t: Vec<f64>,
    phi_next: Vec<f64>,
    q_next: Vec<f64>,
}

impl WielandtWorkspace {
    // constructors
    fn new(n: usize) -> Self {
        Self {
            sweep_ws: GroupSweepWorkspace::default(),
            gmres_ws: GmresWorkspace::default(),
            phi_scratch: Vec::new(),
            fv_buf: vec![0.0_f64; n],
            rhs: vec![0.0_f64; n],
            phi_t: vec![0.0_f64; n],
            q_t: vec![0.0_f64; n],
            phi_next: vec![0.0_f64; n],
            q_next: vec![0.0_f64; n],
        }
    }
}

impl FvmNeutronicsSolver {
    // constructors
    /// Constructs a new `FvmNeutronicsSolver` with transport `mode` and solver `config`.
    #[must_use]
    pub fn new(mode: TransportMode, config: EigenConfig) -> Self {
        Self { mode, config }
    }

    // functions
    /// Writes `M * x` (forward) or `M^T * x` (adjoint) into `y`.
    pub(crate) fn apply_loss_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        if adjoint {
            op.apply_m_transpose_into(x, phi_scratch, y)
        } else {
            op.apply_m_into(x, phi_scratch, y)
        }
    }

    /// Returns `F * x` (forward) or `F^T * x` (adjoint).
    fn apply_fiss(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        if adjoint {
            op.apply_f_transpose(x)
        } else {
            op.apply_f(x)
        }
    }

    /// Writes `F * x` (forward) or `F^T * x` (adjoint) into `y`.
    pub(crate) fn apply_fiss_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        if adjoint {
            op.apply_f_transpose_into(x, phi_scratch, y)
        } else {
            op.apply_f_into(x, phi_scratch, y)
        }
    }

    fn apply_loss_timed_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        Self::apply_loss_into(op, adjoint, x, phi_scratch, y)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_loss_ns = p.apply_loss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(())
    }

    fn apply_fiss_timed(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        let out = Self::apply_fiss(op, adjoint, x)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_fiss_ns = p.apply_fiss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(out)
    }

    fn apply_fiss_timed_into(
        op: &MultiGroupOperator,
        adjoint: bool,
        x: &[f64],
        phi_scratch: &mut Vec<f64>,
        y: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let t0 = prof.as_ref().map(|_| Instant::now());
        Self::apply_fiss_into(op, adjoint, x, phi_scratch, y)?;
        if let (Some(p), Some(s)) = (prof.as_deref_mut(), t0) {
            p.apply_fiss_ns = p.apply_fiss_ns.saturating_add(elapsed_ns(s));
        }
        Ok(())
    }

    fn solve_loss_inv(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<Vec<f64>, NeutronicsError> {
        op.solve_group_sweep(
            adjoint,
            rhs,
            (
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
            ),
            x_init,
            prof,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal zero-allocation group sweep wrapper"
    )]
    fn solve_loss_inv_into(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        ws: &mut GroupSweepWorkspace,
        prof: Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        op.solve_group_sweep_into(
            adjoint,
            rhs,
            (
                inner_tol,
                self.config.allow_upscatter,
                self.config.max_inner,
            ),
            x_init,
            ws,
            prof,
        )
    }

    /// Computes relative eigenpair residual `||M phi - F phi / k||_2 / ||F phi||_2` (or adjoint).
    fn eigen_residual(
        op: &MultiGroupOperator,
        adjoint: bool,
        keff: f64,
        phi: &[f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        let n = op.total_dof();
        let mut m_phi = vec![0.0_f64; n];
        let mut f_phi = vec![0.0_f64; n];
        let mut phi_scratch = Vec::new();
        Self::eigen_residual_ws(
            op,
            adjoint,
            keff,
            phi,
            &mut phi_scratch,
            &mut m_phi,
            &mut f_phi,
            prof,
        )
    }

    /// Zero-allocation relative eigenpair residual using caller-owned `m_phi` and `f_phi` buffers.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal zero-allocation residual helper"
    )]
    fn eigen_residual_ws(
        op: &MultiGroupOperator,
        adjoint: bool,
        keff: f64,
        phi: &[f64],
        phi_scratch: &mut Vec<f64>,
        m_phi: &mut [f64],
        f_phi: &mut [f64],
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        Self::apply_loss_timed_into(op, adjoint, phi, phi_scratch, m_phi, prof)?;
        Self::apply_fiss_timed_into(op, adjoint, phi, phi_scratch, f_phi, prof)?;
        let f_norm = dot(f_phi, f_phi).sqrt();
        if f_norm <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "fission source F * Phi vanished".to_string(),
            ));
        }
        let inv_k = 1.0 / keff;
        let res_sq: f64 = m_phi
            .iter()
            .zip(f_phi.iter())
            .map(|(mi, fi)| (mi - inv_k * fi).powi(2))
            .sum();
        Ok(res_sq.sqrt() / f_norm)
    }

    /// Flips `(phi, q)` together if the largest-magnitude physical scalar flux is negative.
    pub(crate) fn canonicalize_sign(
        op: &MultiGroupOperator,
        phi: &mut [f64],
        q: &mut [f64],
    ) {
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

    /// Checks that all four tolerances in `tol` are finite and strictly positive.
    pub(crate) fn validate_eigen_tol(tol: &EigenTol) -> Result<(), NeutronicsError> {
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
                "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
            )));
        }
        Ok(())
    }

    /// Solves `(M - F / k_s) phi_t = q` via flexible `GMRES` right-preconditioned by one group sweep.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal shifted-GMRES attempt helper using shared workspace"
    )]
    fn run_shifted_gmres_attempt(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inv_ks: f64,
        inner_tol: f64,
        attempt: usize,
        phi: &[f64],
        ws: &mut WielandtWorkspace,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<usize, NeutronicsError> {
        let n = op.total_dof();
        let prof_cell = prof.as_deref_mut().map(RefCell::new);
        let mat_cell = RefCell::new((&mut ws.phi_scratch, &mut ws.fv_buf));
        let sweep_cell = RefCell::new(&mut ws.sweep_ws);
        let apply_shifted = |v: &[f64], out: &mut [f64]| -> Result<(), NeutronicsError> {
            let mut mc = mat_cell.try_borrow_mut().map_err(|_| {
                NeutronicsError::NonConverged(
                    "reentrant shifted matvec borrow".to_string(),
                )
            })?;
            let (phi_scr, fv_buf) = &mut *mc;
            if let Some(cell) = prof_cell.as_ref() {
                let mut p = cell.try_borrow_mut().map_err(|_| {
                    NeutronicsError::NonConverged("reentrant profile borrow".to_string())
                })?;
                let mut opt = Some(&mut **p);
                Self::apply_loss_timed_into(op, adjoint, v, phi_scr, out, &mut opt)?;
                Self::apply_fiss_timed_into(op, adjoint, v, phi_scr, fv_buf, &mut opt)?;
            } else {
                Self::apply_loss_into(op, adjoint, v, phi_scr, out)?;
                Self::apply_fiss_into(op, adjoint, v, phi_scr, fv_buf)?;
            }
            for (o, &f) in out.iter_mut().zip(fv_buf.iter()) {
                *o -= inv_ks * f;
            }
            Ok(())
        };
        let apply_prec = |r: &[f64], out: &mut [f64]| -> Result<(), NeutronicsError> {
            let inner_p = if attempt == 0 {
                (0.5 * inner_tol.sqrt()).clamp(5.0e-3, 2.0e-2)
            } else {
                (inner_tol * 0.1).clamp(1.0e-13, 1.0e-5)
            };
            let mut sw = sweep_cell.try_borrow_mut().map_err(|_| {
                NeutronicsError::NonConverged("reentrant sweep borrow".to_string())
            })?;
            if let Some(cell) = prof_cell.as_ref() {
                let mut p = cell.try_borrow_mut().map_err(|_| {
                    NeutronicsError::NonConverged("reentrant profile borrow".to_string())
                })?;
                self.solve_loss_inv_into(
                    op,
                    adjoint,
                    r,
                    inner_p,
                    None,
                    *sw,
                    Some(&mut **p),
                )?;
            } else {
                self.solve_loss_inv_into(op, adjoint, r, inner_p, None, *sw, None)?;
            }
            out.copy_from_slice(&sw.x[..n]);
            Ok(())
        };
        gmres_matrix_free_ws(
            n,
            apply_shifted,
            apply_prec,
            &ws.rhs[..n],
            &mut ws.phi_t[..n],
            Some(phi),
            self.config.gmres_restart,
            inner_tol,
            8,
            &mut ws.gmres_ws,
        )
    }

    /// Computes one adaptive Wielandt shift `k_s`, backing off toward unshifted iteration up to
    /// 8 attempts if `<q, F phi_t>` is non-positive.
    fn wielandt_shifted_step(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        k_cfg: (f64, f64, f64),
        pq: (&[f64], &[f64]),
        ws: &mut WielandtWorkspace,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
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
            if attempt > 0
                && let Some(p) = prof.as_deref_mut()
            {
                p.shift_backoffs = p.shift_backoffs.saturating_add(1);
            }
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            for (dst, &qi) in ws.rhs[..n].iter_mut().zip(q.iter()) {
                *dst = (inv_k - inv_ks) * qi;
            }
            let t_gm = prof.as_ref().map(|_| Instant::now());
            let gm_res = self.run_shifted_gmres_attempt(
                op, adjoint, inv_ks, inner_tol, attempt, phi, ws, &mut prof,
            );
            if let (Some(p), Some(start)) = (prof.as_deref_mut(), t_gm) {
                p.gmres_ns = p.gmres_ns.saturating_add(elapsed_ns(start));
            }
            match gm_res {
                Ok(gm_iters) => {
                    if let Some(p) = prof.as_deref_mut() {
                        p.gmres_iters = p
                            .gmres_iters
                            .saturating_add(u64::try_from(gm_iters).unwrap_or(0));
                    }
                    Self::apply_fiss_timed_into(
                        op,
                        adjoint,
                        &ws.phi_t[..n],
                        &mut ws.phi_scratch,
                        &mut ws.q_t[..n],
                        &mut prof,
                    )?;
                    let qq = dot(q, q);
                    let qq_t = dot(q, &ws.q_t[..n]);
                    if qq_t > 0.0 && qq_t.is_finite() {
                        let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                        if inv_k_new > 0.0 && inv_k_new.is_finite() {
                            return Ok(1.0 / inv_k_new);
                        }
                    }
                }
                Err(NeutronicsError::NonConverged(_)) => {}
                Err(e) => return Err(e),
            }
            k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
        }

        if let Some(p) = prof.as_deref_mut() {
            p.shift_backoffs = p.shift_backoffs.saturating_add(1);
        }
        self.solve_loss_inv_into(
            op,
            adjoint,
            q,
            inner_tol,
            Some(phi),
            &mut ws.sweep_ws,
            prof.as_deref_mut(),
        )?;
        ws.phi_t[..n].copy_from_slice(&ws.sweep_ws.x[..n]);
        Self::apply_fiss_timed_into(
            op,
            adjoint,
            &ws.phi_t[..n],
            &mut ws.phi_scratch,
            &mut ws.q_t[..n],
            &mut prof,
        )?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_t[..n]);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "Wielandt dynamic shift backoff and unshifted fallback failed to restore <q, F phi_tilde> > 0"
                    .to_string(),
            ));
        }
        Ok(qq_t / qq)
    }

    /// Constructs a normalized flat-flux starting state `(phi, q = F phi)` for cold eigenvalue runs.
    fn init_flat_fission_guess(
        op: &MultiGroupOperator,
        adjoint: bool,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<(Vec<f64>, Vec<f64>), NeutronicsError> {
        let n = op.total_dof();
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
        let mut q = Self::apply_fiss_timed(op, adjoint, &phi, prof)?;
        let q0_norm = dot(&q, &q).sqrt();
        if q0_norm <= 1.0e-30 {
            return Err(NeutronicsError::InvalidInput(
                "initial fission source is zero (non-fissile core)".to_string(),
            ));
        }
        for v in &mut phi {
            *v /= q0_norm;
        }
        for v in &mut q {
            *v /= q0_norm;
        }
        Ok((phi, q))
    }

    /// Initializes Wielandt iteration from a valid warm guess (capping warmup to at most 1 step if
    /// already close) or falls back to [`Self::init_flat_fission_guess`].
    fn init_wielandt_state(
        op: &MultiGroupOperator,
        adjoint: bool,
        guess: Option<(&FluxVec, f64)>,
        prof: &mut Option<&mut EigenProfile>,
    ) -> Result<WielandtInitState, NeutronicsError> {
        let n = op.total_dof();
        if let Some((phi0, k0)) = guess
            && phi0.0.len() == n
            && phi0.0.iter().all(|v| v.is_finite())
            && k0.is_finite()
            && k0 > 0.0
        {
            let mut phi = phi0.0.clone();
            let mut q = Self::apply_fiss_timed(op, adjoint, &phi, prof)?;
            let q_norm = dot(&q, &q).sqrt();
            if q_norm > 1.0e-30 && q_norm.is_finite() {
                for v in &mut phi {
                    *v /= q_norm;
                }
                for v in &mut q {
                    *v /= q_norm;
                }
                let mut m_phi = vec![0.0_f64; n];
                Self::apply_loss_timed_into(
                    op,
                    adjoint,
                    &phi,
                    &mut Vec::new(),
                    &mut m_phi,
                    prof,
                )?;
                let inv_k0 = 1.0 / k0;
                let res_k0: f64 = m_phi
                    .iter()
                    .zip(&q)
                    .map(|(&mi, &qi)| {
                        let d = mi - inv_k0 * qi;
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                if res_k0.is_finite() {
                    let warm_cap = usize::from(res_k0 >= 0.05);
                    let outer_rel = res_k0.clamp(1.0e-6, 1.0);
                    return Ok((phi, q, k0, k0, outer_rel, warm_cap));
                }
            }
        }
        let (phi, q) = Self::init_flat_fission_guess(op, adjoint, prof)?;
        Ok((phi, q, 1.0, 1.0, 1.0, usize::MAX))
    }

    /// Executes one unshifted power-iteration warmup step `M phi_t = q` and Rayleigh update.
    fn wielandt_warmup_step(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inner_tol: f64,
        pq: (&[f64], &[f64]),
        ws: &mut WielandtWorkspace,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<f64, NeutronicsError> {
        let (phi, q) = pq;
        let n = op.total_dof();
        let t_branch = prof.as_ref().map(|_| Instant::now());
        self.solve_loss_inv_into(
            op,
            adjoint,
            q,
            inner_tol,
            Some(phi),
            &mut ws.sweep_ws,
            prof.as_deref_mut(),
        )?;
        ws.phi_t[..n].copy_from_slice(&ws.sweep_ws.x[..n]);
        Self::apply_fiss_timed_into(
            op,
            adjoint,
            &ws.phi_t[..n],
            &mut ws.phi_scratch,
            &mut ws.q_t[..n],
            &mut prof,
        )?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_t[..n]);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "non-positive Rayleigh inner product during warmup".to_string(),
            ));
        }
        if let (Some(p), Some(start)) = (prof, t_branch) {
            p.warm_iters = p.warm_iters.saturating_add(1);
            p.warm_ns = p.warm_ns.saturating_add(elapsed_ns(start));
        }
        Ok(qq_t / qq)
    }

    /// Normalizes `(phi_t, q_t)` by `||q_t||_2` and returns relative deltas `(dphi, dq)`.
    fn normalize_wielandt_step(
        n: usize,
        phi: &[f64],
        q: &[f64],
        ws: &mut WielandtWorkspace,
    ) -> Result<(f64, f64), NeutronicsError> {
        let qt_norm = dot(&ws.q_t[..n], &ws.q_t[..n]).sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed in Wielandt iteration".to_string(),
            ));
        }
        let inv_qn = 1.0 / qt_norm;
        let mut phi_max = 1.0e-30_f64;
        for (dst, &src) in ws.phi_next[..n].iter_mut().zip(&ws.phi_t[..n]) {
            let v = src * inv_qn;
            *dst = v;
            phi_max = phi_max.max(v.abs());
        }
        for (dst, &src) in ws.q_next[..n].iter_mut().zip(&ws.q_t[..n]) {
            *dst = src * inv_qn;
        }
        let dphi = ws.phi_next[..n]
            .iter()
            .zip(phi)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / phi_max;
        let dq = ws.q_next[..n]
            .iter()
            .zip(q)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok((dphi, dq))
    }

    /// Runs adaptive Wielandt-shifted power iteration to convergence and gates the true residual
    /// against both `tol.fiss_tol` and the floating-point roundoff floor.
    fn solve_wielandt(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel, warm_cap) =
            Self::init_wielandt_state(op, adjoint, guess, &mut prof)?;
        let warm_limit = self.config.wielandt_warm.min(warm_cap);
        let n = op.total_dof();
        let mut ws = WielandtWorkspace::new(n);

        for iter in 0..self.config.max_outer {
            if let Some(p) = prof.as_deref_mut() {
                p.outer_iters = p.outer_iters.saturating_add(1);
            }
            let inner_tol = eisenstat_walker_tol(outer_rel, tol.inner_floor);
            let k_next = if iter < warm_limit {
                self.wielandt_warmup_step(
                    op,
                    adjoint,
                    inner_tol,
                    (&phi, &q),
                    &mut ws,
                    prof.as_deref_mut(),
                )?
            } else {
                let t_branch = prof.as_ref().map(|_| Instant::now());
                let k_new = self.wielandt_shifted_step(
                    op,
                    adjoint,
                    (k, k_prev, inner_tol),
                    (&phi, &q),
                    &mut ws,
                    prof.as_deref_mut(),
                )?;
                if let (Some(p), Some(start)) = (prof.as_deref_mut(), t_branch) {
                    p.shifted_iters = p.shifted_iters.saturating_add(1);
                    p.shifted_ns = p.shifted_ns.saturating_add(elapsed_ns(start));
                }
                k_new
            };

            let (dphi, dq) = Self::normalize_wielandt_step(n, &phi, &q, &mut ws)?;
            let dk = (k_next - k).abs();
            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            std::mem::swap(&mut phi, &mut ws.phi_next);
            std::mem::swap(&mut q, &mut ws.q_next);

            if dk < tol.k_tol && dphi < tol.flux_tol && dq < tol.fiss_tol {
                let res = Self::eigen_residual_ws(
                    op,
                    adjoint,
                    k,
                    &phi,
                    &mut ws.phi_scratch,
                    &mut ws.phi_t,
                    &mut ws.q_t,
                    &mut prof,
                )?;
                let f_norm = dot(&ws.q_t[..n], &ws.q_t[..n]).sqrt().max(1.0e-30);
                let res_floor = 64.0
                    * f64::EPSILON
                    * (op.abs_within_group_norm(&phi) / f_norm + 1.0 / k);
                if res <= (tol.fiss_tol.max(1.0e-12) * 10.0).max(res_floor) {
                    Self::canonicalize_sign(op, &mut phi, &mut q);
                    return Ok(EigenSolution {
                        keff: k,
                        flux: FluxVec(phi),
                        outer_iters: iter + 1,
                        residual: res,
                    });
                }
            }
        }

        Err(NeutronicsError::NonConverged(format!(
            "Wielandt eigensolver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    /// Extends the Arnoldi basis `V_{j+1}` and Hessenberg matrix `H` for operator `M^{-1} F` using
    /// two-pass classical Gram-Schmidt re-orthogonalization.
    fn expand_arnoldi_basis(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        inner_floor: f64,
        range: std::ops::Range<usize>,
        basis_h: (&mut Vec<Vec<f64>>, &mut [Vec<f64>]),
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<(), NeutronicsError> {
        let (basis, h) = basis_h;
        let n = op.total_dof();
        for j in range {
            let fv = Self::apply_fiss_timed(op, adjoint, &basis[j], &mut prof)?;
            let mut w = self.solve_loss_inv(
                op,
                adjoint,
                &fv,
                inner_floor,
                None,
                prof.as_deref_mut(),
            )?;
            let w_norm_init = dot(&w, &w).sqrt();
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot(&w, &basis[i]);
                    h[i][j] += hij;
                    for row in 0..n {
                        w[row] -= hij * basis[i][row];
                    }
                }
            }
            let h_next = dot(&w, &w).sqrt();
            let v_next = if h_next > 1.0e-13 * w_norm_init.max(1.0e-30) {
                h[j + 1][j] = h_next;
                let inv = 1.0 / h_next;
                w.into_iter().map(|wi| wi * inv).collect()
            } else {
                h[j + 1][j] = 0.0;
                random_orthogonal_unit(basis, j + 1)
            };
            if basis.len() == j + 1 {
                basis.push(v_next);
            } else {
                basis[j + 1] = v_next;
            }
        }
        Ok(())
    }

    /// Extracts the leading `n_modes` converged real Ritz eigenpairs from the sorted real Schur form.
    fn extract_ritz_solutions(
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
        restart: usize,
        schur: &SchurContext<'_>,
    ) -> Result<(Vec<EigenSolution>, bool), NeutronicsError> {
        let (basis, q, t, t_norm) = (schur.basis, schur.q, schur.t, schur.t_norm);
        let n = op.total_dof();
        let m_sub = q.len();
        let mut solutions = Vec::with_capacity(n_modes);
        let mut all_conv = true;
        let mut idx = 0usize;

        while solutions.len() < n_modes && idx < m_sub {
            if is_subdiag_nonzero(t, idx, t_norm) {
                idx += 2;
                continue;
            }
            let lam = t[idx][idx];
            if lam <= 0.0 || !lam.is_finite() {
                all_conv = false;
                idx += 1;
                continue;
            }
            let y = upper_schur_eigenvector(t, idx, t_norm);
            let mut ritz_q = vec![0.0_f64; m_sub];
            for r in 0..m_sub {
                let mut sum = 0.0;
                for c in 0..=idx {
                    sum += q[r][c] * y[c];
                }
                ritz_q[r] = sum;
            }
            let ritz_norm = dot(&ritz_q, &ritz_q).sqrt().max(1.0e-30);
            for v in &mut ritz_q {
                *v /= ritz_norm;
            }

            let mut phi = vec![0.0_f64; n];
            for (c, &rc) in ritz_q.iter().enumerate() {
                for row in 0..n {
                    phi[row] += rc * basis[c][row];
                }
            }
            let mut dummy_prof: Option<&mut EigenProfile> = None;
            let res = match Self::eigen_residual(op, adjoint, lam, &phi, &mut dummy_prof)
            {
                Ok(r) => r,
                Err(NeutronicsError::NonConverged(_)) => {
                    all_conv = false;
                    idx += 1;
                    continue;
                }
                Err(e) => return Err(e),
            };
            if res > tol.fiss_tol.max(tol.k_tol * 10.0) {
                all_conv = false;
            }
            let mut dummy_q = Vec::new();
            Self::canonicalize_sign(op, &mut phi, &mut dummy_q);
            solutions.push(EigenSolution {
                keff: lam,
                flux: FluxVec(phi),
                outer_iters: restart + 1,
                residual: res,
            });
            idx += 1;
        }
        Ok((solutions, all_conv))
    }

    /// Computes the top `n_modes` eigenvalues and eigenvectors of `M^{-1} F` (or `(M^T)^{-1} F^T`)
    /// using Krylov-Schur restarted Arnoldi (`ATOME-SPEC-02` Sec. 2.3).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `n_modes` or `tol` are invalid, inner solves fail, or modes fail to converge.
    pub fn solve_krylov_schur_modes(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
    ) -> Result<Vec<EigenSolution>, NeutronicsError> {
        self.solve_krylov_schur_modes_impl(op, adjoint, n_modes, tol, None)
    }

    /// Computes the leading `n_modes` forward or discrete-adjoint eigenpairs via restarted Krylov-Schur.
    fn solve_krylov_schur_modes_impl(
        &self,
        op: &MultiGroupOperator,
        adjoint: bool,
        n_modes: usize,
        tol: &EigenTol,
        mut prof: Option<&mut EigenProfile>,
    ) -> Result<Vec<EigenSolution>, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let n = op.total_dof();
        if n_modes == 0 || n_modes > n {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid n_modes={n_modes} for total_dof={n}"
            )));
        }

        let m_sub = self.config.krylov_dim.max(n_modes + 6).min(n);
        let p_keep = n_modes
            .max(m_sub / 2)
            .min(m_sub.saturating_sub(2))
            .max(n_modes);

        let mut v0 = vec![1.0_f64; n];
        if n_modes > 1 {
            for (idx, val) in v0.iter_mut().enumerate() {
                *val += 0.17 * (usize_to_f64((idx * 37 + 11) % 23) - 11.0) / 11.0;
            }
        }
        let v0_norm = dot(&v0, &v0).sqrt();
        for val in &mut v0 {
            *val /= v0_norm;
        }

        let mut basis: Vec<Vec<f64>> = vec![v0];
        let mut h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
        let mut k_start = 0usize;

        for restart in 0..self.config.max_outer {
            if let Some(p) = prof.as_deref_mut() {
                p.outer_iters = p.outer_iters.saturating_add(1);
            }
            self.expand_arnoldi_basis(
                op,
                adjoint,
                tol.inner_floor,
                k_start..m_sub,
                (&mut basis, &mut h),
                prof.as_deref_mut(),
            )?;

            let hm: Vec<Vec<f64>> =
                h[..m_sub].iter().map(|r| r[..m_sub].to_vec()).collect();
            let (mut q, mut t) = real_schur_qr(&hm)?;
            sort_schur_descending(&mut q, &mut t);
            let t_norm = schur_frobenius_norm(&t);

            let (solutions, all_conv) = Self::extract_ritz_solutions(
                op,
                adjoint,
                n_modes,
                tol,
                restart,
                &SchurContext {
                    basis: &basis,
                    q: &q,
                    t: &t,
                    t_norm,
                },
            )?;
            if all_conv && solutions.len() == n_modes {
                return Ok(solutions);
            }

            let mut p = p_keep.min(m_sub.saturating_sub(1)).max(1);
            if p < m_sub && is_subdiag_nonzero(&t, p - 1, t_norm) {
                if p + 1 < m_sub {
                    p += 1;
                } else {
                    p = p.saturating_sub(1).max(1);
                }
            }

            let mut new_basis = vec![vec![0.0_f64; n]; p];
            for (col, v) in new_basis.iter_mut().enumerate() {
                for (row_q, q_row) in q.iter().enumerate().take(m_sub) {
                    let c_val = q_row[col];
                    for (v_row, &b_row) in v.iter_mut().zip(&basis[row_q]) {
                        *v_row += c_val * b_row;
                    }
                }
            }
            new_basis.push(basis[m_sub].clone());

            let beta_last = h[m_sub][m_sub - 1];
            h = vec![vec![0.0_f64; m_sub]; m_sub + 1];
            for r in 0..p {
                h[r][..p].copy_from_slice(&t[r][..p]);
            }
            h[p][..p].copy_from_slice(
                &q[m_sub - 1][..p]
                    .iter()
                    .map(|&v| beta_last * v)
                    .collect::<Vec<_>>(),
            );

            basis = new_basis;
            k_start = p;
        }

        Err(NeutronicsError::NonConverged(format!(
            "Krylov-Schur did not converge {n_modes} mode(s) in {} restarts",
            self.config.max_outer
        )))
    }
}

impl FvmNeutronicsSolver {
    // functions
    /// Dispatches forward eigenvalue solves to [`Self::solve_wielandt`] or Krylov-Schur.
    fn solve_eigenvalue_impl(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        match self.config.solver {
            EigenSolverKind::Wielandt => self.solve_wielandt(op, false, tol, guess, prof),
            EigenSolverKind::KrylovSchur => {
                let mut modes =
                    self.solve_krylov_schur_modes_impl(op, false, 1, tol, prof)?;
                Ok(modes.remove(0))
            }
        }
    }

    /// Solves the exact discrete adjoint eigenvalue problem with tightened tolerances and optional
    /// forward-eigenvalue consistency check.
    fn solve_adjoint_impl(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        prof: Option<&mut EigenProfile>,
    ) -> Result<EigenSolution, NeutronicsError> {
        Self::validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-9),
            flux_tol: tol.flux_tol.min(1.0e-8),
            fiss_tol: tol.fiss_tol.min(1.0e-9),
            inner_floor: tol.inner_floor.min(1.0e-11),
        };
        let sol = match self.config.solver {
            EigenSolverKind::Wielandt => {
                self.solve_wielandt(op, true, &eff_tol, guess, prof)?
            }
            EigenSolverKind::KrylovSchur => {
                let mut modes =
                    self.solve_krylov_schur_modes_impl(op, true, 1, &eff_tol, prof)?;
                modes.remove(0)
            }
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if let Some(kf) = keff_fwd
            && (sol.keff - kf).abs() >= k_gate
        {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
                sol.keff
            )));
        }
        let res_gate = (eff_tol.fiss_tol * 10.0).min(1.0e-8);
        if sol.residual > res_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint residual {} > {res_gate}",
                sol.residual
            )));
        }
        Ok(sol)
    }

    /// Solves the fundamental forward eigenvalue problem starting from an optional warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_with_guess(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_eigenvalue_impl(op, tol, guess, None)
    }

    /// Solves the fundamental forward eigenvalue problem and returns an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_profiled(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        self.solve_eigenvalue_profiled_with_guess(op, tol, None)
    }

    /// Warm-started profiled forward eigenvalue solve returning an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the core is non-fissile or outer iterations fail to converge.
    pub fn solve_eigenvalue_profiled_with_guess(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        let mut prof = EigenProfile::default();
        let t0 = Instant::now();
        let sol = self.solve_eigenvalue_impl(op, tol, guess, Some(&mut prof))?;
        prof.total_ns = elapsed_ns(t0);
        Ok((sol, prof))
    }

    /// Solves the discrete algebraic adjoint eigenvalue problem from an optional warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_with_guess(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_adjoint_impl(op, keff_fwd, tol, guess, None)
    }

    /// Solves the discrete algebraic adjoint eigenvalue problem and returns an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_profiled(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        self.solve_adjoint_profiled_with_guess(op, keff_fwd, tol, None)
    }

    /// Warm-started profiled discrete adjoint solve returning an [`EigenProfile`] breakdown.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the adjoint solver fails to converge or mismatches `keff_fwd`.
    pub fn solve_adjoint_profiled_with_guess(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<(EigenSolution, EigenProfile), NeutronicsError> {
        let mut prof = EigenProfile::default();
        let t0 = Instant::now();
        let sol = self.solve_adjoint_impl(op, keff_fwd, tol, guess, Some(&mut prof))?;
        prof.total_ns = elapsed_ns(t0);
        Ok((sol, prof))
    }

    /// Concurrently solves both forward and discrete algebraic adjoint eigenvalue problems via
    /// `rayon::join` and validates criticality agreement (`|k_adj - k_fwd| < tol`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if either solve fails to converge or their eigenvalues mismatch.
    pub fn solve_forward_and_adjoint(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(EigenSolution, EigenSolution), NeutronicsError> {
        let (fwd, adj) = if op.n_cells >= PAR_CELL_THRESHOLD {
            let fwd = self.solve_eigenvalue_impl(op, tol, None, None)?;
            let adj = self.solve_adjoint_impl(
                op,
                Some(fwd.keff),
                tol,
                Some((&fwd.flux, fwd.keff)),
                None,
            )?;
            (fwd, adj)
        } else {
            let (fwd_res, adj_res) = rayon::join(
                || self.solve_eigenvalue_impl(op, tol, None, None),
                || self.solve_adjoint_impl(op, None, tol, None, None),
            );
            (fwd_res?, adj_res?)
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if (adj.keff - fwd.keff).abs() >= k_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={} (gate={k_gate})",
                adj.keff, fwd.keff
            )));
        }
        Ok((fwd, adj))
    }

    /// Solves forward and discrete adjoint problems and returns both [`EigenProfile`] breakdowns.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if either solve fails to converge or their eigenvalues mismatch.
    pub fn solve_forward_and_adjoint_profiled(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<(ProfiledEigen, ProfiledEigen), NeutronicsError> {
        let ((fwd, fwd_p), (adj, adj_p)) = if op.n_cells >= PAR_CELL_THRESHOLD {
            let (fwd, fwd_p) = self.solve_eigenvalue_profiled(op, tol)?;
            let (adj, adj_p) = self.solve_adjoint_profiled_with_guess(
                op,
                Some(fwd.keff),
                tol,
                Some((&fwd.flux, fwd.keff)),
            )?;
            ((fwd, fwd_p), (adj, adj_p))
        } else {
            let (fwd_res, adj_res) = rayon::join(
                || self.solve_eigenvalue_profiled(op, tol),
                || self.solve_adjoint_profiled(op, None, tol),
            );
            (fwd_res?, adj_res?)
        };
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if (adj.keff - fwd.keff).abs() >= k_gate {
            return Err(NeutronicsError::NonConverged(format!(
                "discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={} (gate={k_gate})",
                adj.keff, fwd.keff
            )));
        }
        Ok(((fwd, fwd_p), (adj, adj_p)))
    }
}

impl NeutronicsOperator for FvmNeutronicsSolver {
    // required functions
    fn mode(&self) -> TransportMode {
        self.mode
    }

    fn assemble_system(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
    ) -> Result<MultiGroupOperator, NeutronicsError> {
        MultiGroupOperator::assemble(self.mode, mesh, xs, self.config.precond)
    }

    fn solve_eigenvalue(
        &self,
        op: &MultiGroupOperator,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_eigenvalue_impl(op, tol, None, None)
    }

    fn solve_adjoint(
        &self,
        op: &MultiGroupOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_adjoint_impl(op, keff_fwd, tol, None, None)
    }
}

// - functions section                                                                - //

/// Rescales `flux` to match prescribed thermal power `p_th_watts` (`ATOME-SPEC-01` Eq. 2.14).
///
/// # Errors
/// Returns [`NeutronicsError`] if `p_th_watts` is invalid, `flux` length mismatches, or fission power is non-positive.
pub fn normalize_power(
    op: &MultiGroupOperator,
    flux: &FluxVec,
    p_th_watts: f64,
) -> Result<FluxVec, NeutronicsError> {
    if !p_th_watts.is_finite() || p_th_watts <= 0.0 || flux.0.len() != op.total_dof() {
        return Err(NeutronicsError::InvalidInput(
            "invalid thermal power or flux vector length".to_string(),
        ));
    }
    let mut raw_power = 0.0_f64;
    for (i, &vol) in op.cell_volumes.iter().enumerate() {
        let base = i * op.n_groups;
        for g in 0..op.n_groups {
            let ksf = op.kappa_prompt_sig_f[base + g] + op.kappa_decay_sig_f[base + g];
            raw_power += vol * ksf * op.scalar_flux_at(&flux.0, g, i);
        }
    }
    if !raw_power.is_finite() || raw_power <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "integrated fission power is non-positive; cannot normalize flux".to_string(),
        ));
    }
    let scale = p_th_watts / raw_power;
    Ok(FluxVec(flux.0.iter().map(|&v| v * scale).collect()))
}

/// Computes core-wide effective delayed neutron fractions `beta_eff,i`, total `beta_eff`,
/// and prompt neutron generation time `Lambda` (`ATOME-SPEC-01` Eq. 2.11).
///
/// # Errors
/// Returns [`NeutronicsError`] if flux dimensions mismatch `op` or `<Phi_adj, F Phi>` vanishes.
pub fn compute_kinetics_params(
    op: &MultiGroupOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, NeutronicsError> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(NeutronicsError::InvalidInput(format!(
            "kinetics flux vector lengths ({}, {}) != total_dof ({total})",
            phi_fwd.0.len(),
            phi_adj.0.len()
        )));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "kinetics denominator <Phi_adj, F Phi> vanished".to_string(),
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

/// Computes exact perturbation reactivity `Delta rho = 1/k0 - 1/k = <Phi_adj0, (1/k0 dF - dM) Phi_pert> / <Phi_adj0, F_pert Phi_pert>`
/// (`ATOME-SPEC-01` Eq. 2.18 & Proof P1b).
///
/// # Errors
/// Returns [`NeutronicsError`] if `k0` is non-positive, operators/fluxes mismatch, or the denominator vanishes.
pub fn exact_perturbation_rho(
    op0: &MultiGroupOperator,
    op_pert: &MultiGroupOperator,
    k0: f64,
    phi_adj0: &FluxVec,
    phi_pert: &FluxVec,
) -> Result<f64, NeutronicsError> {
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "k0 must be positive and finite".to_string(),
        ));
    }
    if op0.mode != op_pert.mode
        || op0.n_cells != op_pert.n_cells
        || op0.n_groups != op_pert.n_groups
    {
        return Err(NeutronicsError::InvalidInput(
            "exact_perturbation_rho operators must match in mode, n_cells, and n_groups"
                .to_string(),
        ));
    }
    let total = op0.total_dof();
    if phi_adj0.0.len() != total || phi_pert.0.len() != total {
        return Err(NeutronicsError::InvalidInput(format!(
            "exact_perturbation_rho flux lengths ({}, {}) != total_dof ({total})",
            phi_adj0.0.len(),
            phi_pert.0.len()
        )));
    }
    let m0_p = op0.apply_m(&phi_pert.0)?;
    let mp_p = op_pert.apply_m(&phi_pert.0)?;
    let f0_p = op0.apply_f(&phi_pert.0)?;
    let fp_p = op_pert.apply_f(&phi_pert.0)?;

    let denom = dot(&phi_adj0.0, &fp_p);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
            "exact perturbation denominator <Phi_adj0, F_pert Phi_pert> vanished"
                .to_string(),
        ));
    }
    let inv_k0 = 1.0 / k0;
    let num: f64 = phi_adj0
        .0
        .iter()
        .enumerate()
        .map(|(i, &a)| a * (inv_k0 * (fp_p[i] - f0_p[i]) - (mp_p[i] - m0_p[i])))
        .sum();
    Ok(num / denom)
}

// === Small Dense Hessenberg & Real Schur Helpers for Krylov-Schur (m <= 30) ===

/// Generates a deterministic full-support unit vector orthogonal to `basis[..k]` for Arnoldi
/// breakdown restarts.
fn random_orthogonal_unit(basis: &[Vec<f64>], k: usize) -> Vec<f64> {
    let n = basis[0].len();
    // Try dense full-support deterministic vectors first so we don't pick a ker(F) standard axis
    for seed in 0_usize..8 {
        let mut w: Vec<f64> = (0..n)
            .map(|i| {
                (usize_to_f64(i + 1) * usize_to_f64(seed + 3) * 1.137_f64).sin() + 0.5
            })
            .collect();
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    // Full-rank deterministic basis fallback guaranteeing linear independence up to dimension n
    for s in 0..n {
        let mut w = vec![0.0_f64; n];
        w[(k + s) % n] = 1.0;
        for _pass in 0..2 {
            for b in basis.iter().take(k) {
                let proj = dot(&w, b);
                for (wi, &bi) in w.iter_mut().zip(b.iter()) {
                    *wi -= proj * bi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if nm > 1.0e-10 {
            return w.into_iter().map(|wi| wi / nm).collect();
        }
    }
    let mut e = vec![0.0_f64; n];
    e[k % n] = 1.0;
    e
}

// - types section                                                                    - //

/// Dense `(Q, T)` orthogonal-transform matrix pair returned by Hessenberg and real Schur reductions.
type DensePair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

// - functions section                                                                - //

/// Reduces general square matrix `A` to upper Hessenberg `H = Q^T A Q` via Householder reflections.
#[allow(
    clippy::needless_range_loop,
    reason = "Householder panel reflections update explicit submatrix row/col ranges"
)]
fn reduce_to_hessenberg(a: &[Vec<f64>]) -> DensePair {
    let n = a.len();
    let mut h = a.to_vec();
    let mut q = vec![vec![0.0_f64; n]; n];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if n <= 2 {
        return (q, h);
    }

    for k in 0..(n - 2) {
        let len = n - (k + 1);
        let mut x = vec![0.0_f64; len];
        for i in 0..len {
            x[i] = h[k + 1 + i][k];
        }
        let norm_x = dot(&x, &x).sqrt();
        if norm_x <= 1.0e-30 {
            continue;
        }
        let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
        x[0] += sign * norm_x;
        let v_norm_sq = dot(&x, &x);
        if v_norm_sq <= 1.0e-30 {
            continue;
        }
        let tau = 2.0 / v_norm_sq;

        // H <- (I - tau x x^T) H on rows k+1..n, cols k..n
        for col in k..n {
            let mut d = 0.0;
            for i in 0..len {
                d += x[i] * h[k + 1 + i][col];
            }
            for i in 0..len {
                h[k + 1 + i][col] -= tau * d * x[i];
            }
        }
        // H <- H (I - tau x x^T) on rows 0..n, cols k+1..n
        for row in h.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
        // Q <- Q (I - tau x x^T)
        for row in q.iter_mut().take(n) {
            let mut d = 0.0;
            for i in 0..len {
                d += row[k + 1 + i] * x[i];
            }
            for i in 0..len {
                row[k + 1 + i] -= tau * d * x[i];
            }
        }
    }
    for (row_idx, row) in h.iter_mut().enumerate().take(n).skip(2) {
        for val in &mut row[..(row_idx - 1)] {
            *val = 0.0;
        }
    }
    (q, h)
}

/// Applies a length-3 Householder similarity reflection at row/column `k` to Hessenberg `h` and `q`.
#[inline]
#[allow(
    clippy::needless_range_loop,
    reason = "3-element Householder similarity transform indexes sliding row/column windows"
)]
fn apply_householder_3(
    h: &mut [Vec<f64>],
    q: &mut [Vec<f64>],
    k: usize,
    lo: usize,
    v: [f64; 3],
) {
    let n = h.len();
    let len = (n - k).min(3);
    let mut vn_sq = 0.0;
    for &vi in &v[..len] {
        vn_sq += vi * vi;
    }
    if vn_sq <= 1.0e-30 {
        return;
    }
    let tau = 2.0 / vn_sq;
    // Left apply on rows k..k+len, cols lo..n
    for col in lo..n {
        let mut d = 0.0;
        for i in 0..len {
            d += v[i] * h[k + i][col];
        }
        for i in 0..len {
            h[k + i][col] -= tau * d * v[i];
        }
    }
    // Right apply on rows 0..hi_row, cols k..k+len
    let hi_row = (k + len + 1).min(n);
    for row in h.iter_mut().take(hi_row) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
    for row in q.iter_mut().take(n) {
        let mut d = 0.0;
        for i in 0..len {
            d += row[k + i] * v[i];
        }
        for i in 0..len {
            row[k + i] -= tau * d * v[i];
        }
    }
}

/// Computes Frobenius norm `||H||_F`.
fn schur_frobenius_norm(h: &[Vec<f64>]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for row in h {
        for &v in row {
            sum_sq += v * v;
        }
    }
    sum_sq.sqrt()
}

/// Returns `true` if subdiagonal entry `t[i + 1][i]` exceeds `1e-14` relative to local/global scale.
#[inline]
fn is_subdiag_nonzero(t: &[Vec<f64>], i: usize, t_norm: f64) -> bool {
    if i + 1 >= t.len() {
        return false;
    }
    let scale = (t[i][i].abs() + t[i + 1][i + 1].abs())
        .max(t_norm)
        .max(1.0e-30);
    t[i + 1][i].abs() > 1.0e-14 * scale
}

/// Francis implicit double-shift QR yielding real Schur factorization `A * Q = Q * T`.
fn real_schur_qr(a: &[Vec<f64>]) -> Result<DensePair, NeutronicsError> {
    let n = a.len();
    if n == 0 {
        return Err(NeutronicsError::InvalidInput(
            "empty Schur matrix".to_string(),
        ));
    }
    let (mut q, mut h) = reduce_to_hessenberg(a);
    let h_norm = schur_frobenius_norm(&h);
    let eps = f64::EPSILON;

    let mut p = n;
    let mut iters = 0usize;
    let max_qr_iters = 80 * n.max(1);

    while p > 2 && iters < max_qr_iters {
        iters += 1;
        // Scan upward for LAPACK DLAHQR-style deflation (safe on zero-eigenvalue clusters)
        let mut l = p - 1;
        while l > 0 {
            let s = (h[l - 1][l - 1].abs() + h[l][l].abs())
                .max(h_norm)
                .max(1.0e-30);
            if h[l][l - 1].abs() <= eps * s {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == p - 1 {
            p -= 1;
            continue;
        }
        if l == p - 2 {
            p -= 2;
            continue;
        }

        // Wilkinson double shift from trailing 2x2 block of h[l..p, l..p]
        let (tr, det) = if iters.is_multiple_of(15) {
            // Exceptional shift to escape symmetry stagnation
            let w = h[p - 1][p - 2].abs() + h[p - 2][p - 3].abs();
            (1.5 * w, w * w)
        } else {
            let a11 = h[p - 2][p - 2];
            let a12 = h[p - 2][p - 1];
            let a21 = h[p - 1][p - 2];
            let a22 = h[p - 1][p - 1];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        let h00 = h[l][l];
        let h01 = h[l][l + 1];
        let h10 = h[l + 1][l];
        let h11 = h[l + 1][l + 1];
        let h21 = h[l + 2][l + 1];

        let mut x = h00 * (h00 - tr) + h01 * h10 + det;
        let mut y = h10 * (h00 + h11 - tr);
        let mut z = h10 * h21;
        let scale = x.abs() + y.abs() + z.abs();
        if scale > 0.0 {
            x /= scale;
            y /= scale;
            z /= scale;
        }

        for k in l..(p - 1) {
            let mut v = [x, y, z];
            let nr = if k + 2 < p { 3 } else { 2 };
            let mut nm_sq = 0.0;
            for vi in v.iter().take(nr) {
                nm_sq += vi * vi;
            }
            let nm = nm_sq.sqrt();
            if nm > 1.0e-30 {
                let sgn = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sgn * nm;
                if nr == 2 {
                    v[2] = 0.0;
                }
                let col_lo = if k > l { k - 1 } else { l };
                apply_householder_3(&mut h, &mut q, k, col_lo, v);
            }
            if k + 1 < p - 1 {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 < p { h[k + 3][k] } else { 0.0 };
            }
        }
    }

    if p > 2 {
        return Err(NeutronicsError::NonConverged(format!(
            "real_schur_qr did not converge in {max_qr_iters} iterations (active p={p})"
        )));
    }

    // Zero strict lower entries and machine-epsilon subdiagonals before splitting real 2x2 blocks
    let final_norm = schur_frobenius_norm(&h);
    let subdiag_eps = 16.0 * eps;
    for i in 1..n {
        let s = (h[i - 1][i - 1].abs() + h[i][i].abs())
            .max(final_norm)
            .max(1.0e-30);
        if h[i][i - 1].abs() <= subdiag_eps * s {
            h[i][i - 1] = 0.0;
        }
        for val in &mut h[i][..i.saturating_sub(1)] {
            *val = 0.0;
        }
    }
    split_real_2x2_blocks(&mut q, &mut h);
    Ok((q, h))
}

/// Converts any remaining 2x2 diagonal blocks with two real eigenvalues into upper triangular 1x1 blocks.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates across row and column slices"
)]
fn split_real_2x2_blocks(q: &mut [Vec<f64>], h: &mut [Vec<f64>]) {
    let n = h.len();
    let h_norm = schur_frobenius_norm(h);
    let subdiag_eps = 16.0 * f64::EPSILON;
    for i in 0..n.saturating_sub(1) {
        let s = (h[i][i].abs() + h[i + 1][i + 1].abs())
            .max(h_norm)
            .max(1.0e-30);
        if h[i + 1][i].abs() <= subdiag_eps * s {
            h[i + 1][i] = 0.0;
            continue;
        }
        let a = h[i][i];
        let b = h[i][i + 1];
        let e = h[i + 1][i];
        let d = h[i + 1][i + 1];
        let disc = (a - d) * (a - d) + 4.0 * b * e;
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let lam = 0.5 * (a + d + if a >= d { sqrt_disc } else { -sqrt_disc });
        let (x0, y0) = (b, lam - a);
        let (x1, y1) = (lam - d, e);
        let (x, y) = if x0 * x0 + y0 * y0 >= x1 * x1 + y1 * y1 {
            (x0, y0)
        } else {
            (x1, y1)
        };
        let rho = x.hypot(y);
        if rho <= 1.0e-30 {
            continue;
        }
        let c = x / rho;
        let s = y / rho;
        for col in 0..n {
            let h0 = h[i][col];
            let h1 = h[i + 1][col];
            h[i][col] = c * h0 + s * h1;
            h[i + 1][col] = -s * h0 + c * h1;
        }
        for row in h.iter_mut().take(n) {
            let h0 = row[i];
            let h1 = row[i + 1];
            row[i] = c * h0 + s * h1;
            row[i + 1] = -s * h0 + c * h1;
        }
        h[i + 1][i] = 0.0;
        for row in q.iter_mut().take(n) {
            let q0 = row[i];
            let q1 = row[i + 1];
            row[i] = c * q0 + s * q1;
            row[i + 1] = -s * q0 + c * q1;
        }
    }
}

/// Returns `(block_size, real_part_key)` for the Schur diagonal block starting at row `i`.
fn schur_block_score(t: &[Vec<f64>], i: usize, t_norm: f64) -> (usize, f64) {
    if is_subdiag_nonzero(t, i, t_norm) {
        (2, f64::midpoint(t[i][i], t[i + 1][i + 1]))
    } else {
        (1, t[i][i])
    }
}

/// Solves small dense linear system `a * x = b` via Gaussian elimination with partial pivoting.
#[allow(
    clippy::needless_range_loop,
    reason = "dense Gaussian elimination indexes active submatrix pivot rows and columns"
)]
fn solve_dense_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let k = b.len();
    for col in 0..k {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for r in (col + 1)..k {
            if a[r][col].abs() > piv_val {
                piv_val = a[r][col].abs();
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-30 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let inv_p = 1.0 / a[col][col];
        for r in (col + 1)..k {
            let fac = a[r][col] * inv_p;
            a[r][col] = 0.0;
            for c in (col + 1)..k {
                a[r][c] -= fac * a[col][c];
            }
            b[r] -= fac * b[col];
        }
    }
    let mut x = vec![0.0_f64; k];
    for r in (0..k).rev() {
        let mut s = b[r];
        for c in (r + 1)..k {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Extends 2 linearly independent `k`-vectors into a `k x k` orthogonal matrix `U` (columns stored in `u[row][col]`).
#[allow(
    clippy::needless_range_loop,
    reason = "transposes orthogonal column vectors into dense k x k Schur rotation matrix"
)]
fn orthogonal_basis_from_2_cols(v0: &[f64], v1: &[f64]) -> Option<Vec<Vec<f64>>> {
    let k = v0.len();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for raw in [v0, v1] {
        let mut w = raw.to_vec();
        for _ in 0..2 {
            for prev in &cols {
                let proj = dot(&w, prev);
                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= proj * pi;
                }
            }
        }
        let nm = dot(&w, &w).sqrt();
        if !nm.is_finite() || nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / nm).collect());
    }
    while cols.len() < k {
        let mut best_w: Option<Vec<f64>> = None;
        let mut best_nm = 0.0_f64;
        for axis in 0..k {
            let mut w = vec![0.0_f64; k];
            w[axis] = 1.0;
            for _ in 0..2 {
                for prev in &cols {
                    let proj = dot(&w, prev);
                    for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                        *wi -= proj * pi;
                    }
                }
            }
            let nm = dot(&w, &w).sqrt();
            if nm.is_finite() && nm > best_nm {
                best_nm = nm;
                best_w = Some(w);
            }
        }
        let w = best_w?;
        if best_nm <= 1.0e-12 {
            return None;
        }
        cols.push(w.into_iter().map(|wi| wi / best_nm).collect());
    }
    let mut u = vec![vec![0.0_f64; k]; k];
    for r in 0..k {
        for c in 0..k {
            u[r][c] = cols[c][r];
        }
    }
    Some(u)
}

/// Applies an orthogonal similarity update `T <- U^T T U`, `Q <- Q U` on diagonal block `i..i+k`.
#[allow(
    clippy::needless_range_loop,
    reason = "small Schur orthogonal block similarity updates explicit sub-blocks of T and Q"
)]
fn apply_small_ortho_schur(
    q: &mut [Vec<f64>],
    t: &mut [Vec<f64>],
    i: usize,
    u: &[Vec<f64>],
) {
    let n = t.len();
    let k = u.len();
    // T <- U^T T on rows i..i+k
    let mut row_tmp = vec![vec![0.0_f64; n]; k];
    for r in 0..k {
        for col in 0..n {
            let mut sum = 0.0;
            for m in 0..k {
                sum += u[m][r] * t[i + m][col];
            }
            row_tmp[r][col] = sum;
        }
    }
    t[i..i + k].clone_from_slice(&row_tmp[..k]);
    // T <- T U on cols i..i+k and Q <- Q U on cols i..i+k
    for mat in [t, q] {
        for row in mat.iter_mut().take(n) {
            let mut col_tmp = vec![0.0_f64; k];
            for c in 0..k {
                let mut sum = 0.0;
                for m in 0..k {
                    sum += row[i + m] * u[m][c];
                }
                col_tmp[c] = sum;
            }
            row[i..i + k].copy_from_slice(&col_tmp[..k]);
        }
    }
}

/// Swaps adjacent 1x1 real Schur diagonal blocks `(i, i+1)` using a single Givens rotation.
#[allow(
    clippy::needless_range_loop,
    reason = "Givens similarity updates row i/i+1 and column i/i+1 across Schur matrices"
)]
fn swap_1x1_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let n = t.len();
    let d = t[i + 1][i + 1] - t[i][i];
    let b = t[i][i + 1];
    let rho = b.hypot(d);
    if rho <= 1.0e-30 {
        return false;
    }
    // Givens G = [[c, -s], [s, c]] on indices (i, i+1) with vector (b, d)
    let c = b / rho;
    let s = d / rho;

    // T <- G^T T on rows i, i+1
    for col in 0..n {
        let t0 = t[i][col];
        let t1 = t[i + 1][col];
        t[i][col] = c * t0 + s * t1;
        t[i + 1][col] = -s * t0 + c * t1;
    }
    // T <- T G on cols i, i+1
    for row in t.iter_mut().take(n) {
        let t0 = row[i];
        let t1 = row[i + 1];
        row[i] = c * t0 + s * t1;
        row[i + 1] = -s * t0 + c * t1;
    }
    t[i + 1][i] = 0.0;
    for row in q.iter_mut().take(n) {
        let q0 = row[i];
        let q1 = row[i + 1];
        row[i] = c * q0 + s * q1;
        row[i + 1] = -s * q0 + c * q1;
    }
    true
}

/// Swaps an adjacent 2x2 Schur block at `(i, i+1)` with a 1x1 block at `i+2`.
#[allow(
    clippy::needless_range_loop,
    reason = "Sylvester system and Schur block swap operate over coupled matrix indices"
)]
fn swap_2x2_1x1_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let n = t.len();
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let lam = t[i + 2][i + 2];

    let d00 = a00 - lam;
    let d11 = a11 - lam;
    let det = d00 * d11 - a01 * a10;
    if det.abs() <= 1.0e-30 {
        return false;
    }
    let r0 = -t[i][i + 2];
    let r1 = -t[i + 1][i + 2];
    let x0 = (d11 * r0 - a01 * r1) / det;
    let x1 = (-a10 * r0 + d00 * r1) / det;

    let vnorm = (x0 * x0 + x1 * x1 + 1.0).sqrt();
    let mut w = [x0 / vnorm, x1 / vnorm, 1.0 / vnorm];
    let sgn = if w[0] >= 0.0 { 1.0 } else { -1.0 };
    w[0] += sgn;
    let w_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if w_sq <= 1.0e-30 {
        return false;
    }
    let tau = 2.0 / w_sq;

    for col in i..n {
        let d = w[0] * t[i][col] + w[1] * t[i + 1][col] + w[2] * t[i + 2][col];
        t[i][col] -= tau * d * w[0];
        t[i + 1][col] -= tau * d * w[1];
        t[i + 2][col] -= tau * d * w[2];
    }
    let hi_row = (i + 3).min(n);
    for row in t.iter_mut().take(hi_row) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    for row in q.iter_mut().take(n) {
        let d = row[i] * w[0] + row[i + 1] * w[1] + row[i + 2] * w[2];
        row[i] -= tau * d * w[0];
        row[i + 1] -= tau * d * w[1];
        row[i + 2] -= tau * d * w[2];
    }
    t[i + 1][i] = 0.0;
    t[i + 2][i] = 0.0;
    true
}

/// Swaps an adjacent 1x1 Schur block at `i` with a 2x2 block at `(i+1, i+2)`.
fn swap_1x1_2x2_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let a = t[i][i];
    let b00 = t[i + 1][i + 1];
    let b01 = t[i + 1][i + 2];
    let b10 = t[i + 2][i + 1];
    let b11 = t[i + 2][i + 2];
    let c0 = t[i][i + 1];
    let c1 = t[i][i + 2];

    let Some(x) =
        solve_dense_small(vec![vec![b00 - a, b10], vec![b01, b11 - a]], vec![c0, c1])
    else {
        return false;
    };
    let Some(u) = orthogonal_basis_from_2_cols(&[x[0], 1.0, 0.0], &[x[1], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    true
}

/// Swaps an adjacent pair of 2x2 Schur blocks at `(i, i+1)` and `(i+2, i+3)`.
fn swap_2x2_2x2_schur(q: &mut [Vec<f64>], t: &mut [Vec<f64>], i: usize) -> bool {
    let a00 = t[i][i];
    let a01 = t[i][i + 1];
    let a10 = t[i + 1][i];
    let a11 = t[i + 1][i + 1];
    let b00 = t[i + 2][i + 2];
    let b01 = t[i + 2][i + 3];
    let b10 = t[i + 3][i + 2];
    let b11 = t[i + 3][i + 3];
    let c00 = t[i][i + 2];
    let c01 = t[i][i + 3];
    let c10 = t[i + 1][i + 2];
    let c11 = t[i + 1][i + 3];

    let sys = vec![
        vec![b00 - a00, b10, -a01, 0.0],
        vec![b01, b11 - a00, 0.0, -a01],
        vec![-a10, 0.0, b00 - a11, b10],
        vec![0.0, -a10, b01, b11 - a11],
    ];
    let Some(x) = solve_dense_small(sys, vec![c00, c01, c10, c11]) else {
        return false;
    };
    let Some(u) =
        orthogonal_basis_from_2_cols(&[x[0], x[2], 1.0, 0.0], &[x[1], x[3], 0.0, 1.0])
    else {
        return false;
    };
    apply_small_ortho_schur(q, t, i, &u);
    t[i + 2][i] = 0.0;
    t[i + 2][i + 1] = 0.0;
    t[i + 3][i] = 0.0;
    t[i + 3][i + 1] = 0.0;
    true
}

/// Bubble-sorts real Schur `1x1` and `2x2` blocks in descending order of real eigenvalue part.
fn sort_schur_descending(q: &mut [Vec<f64>], t: &mut [Vec<f64>]) {
    let n = t.len();
    if n < 2 {
        return;
    }
    let t_norm = schur_frobenius_norm(t);
    for _pass in 0..n {
        let mut any_swapped = false;
        let mut i = 0usize;
        while i + 1 < n {
            let (sz1, s1) = schur_block_score(t, i, t_norm);
            let next = i + sz1;
            if next >= n {
                break;
            }
            let (sz2, s2) = schur_block_score(t, next, t_norm);
            let mut did_swap = false;
            if s2 > s1 {
                did_swap = match (sz1, sz2) {
                    (1, 1) => swap_1x1_schur(q, t, i),
                    (2, 1) => swap_2x2_1x1_schur(q, t, i),
                    (1, 2) => swap_1x1_2x2_schur(q, t, i),
                    (2, 2) => swap_2x2_2x2_schur(q, t, i),
                    _ => false,
                };
                if did_swap {
                    any_swapped = true;
                }
            }
            if did_swap {
                i += sz2;
            } else {
                i += sz1;
            }
        }
        if !any_swapped {
            break;
        }
    }
}

/// Computes right eigenvector `y` of upper quasi-triangular `T[0..=idx, 0..=idx]` for `T[idx][idx]`.
fn upper_schur_eigenvector(t: &[Vec<f64>], idx: usize, t_norm: f64) -> Vec<f64> {
    let lam = t[idx][idx];
    let mut y = vec![0.0_f64; idx + 1];
    y[idx] = 1.0;
    let pivot_tol = 1.0e-12 * t_norm.max(1.0);
    let mut r = idx;
    while r > 0 {
        let hi = r - 1;
        if hi >= 1 && is_subdiag_nonzero(t, hi - 1, t_norm) {
            let mut rhs0 = 0.0;
            let mut rhs1 = 0.0;
            for c in (hi + 1)..=idx {
                rhs0 -= t[hi - 1][c] * y[c];
                rhs1 -= t[hi][c] * y[c];
            }
            let d00 = t[hi - 1][hi - 1] - lam;
            let a01 = t[hi - 1][hi];
            let a10 = t[hi][hi - 1];
            let d11 = t[hi][hi] - lam;
            let det = d00 * d11 - a01 * a10;
            if det.abs() <= pivot_tol * pivot_tol && rhs0.hypot(rhs1) <= 10.0 * pivot_tol
            {
                y[hi - 1] = 0.0;
                y[hi] = 0.0;
            } else {
                let safe_det = if det.abs() > 1.0e-24 {
                    det
                } else if det >= 0.0 {
                    1.0e-24
                } else {
                    -1.0e-24
                };
                y[hi - 1] = (d11 * rhs0 - a01 * rhs1) / safe_det;
                y[hi] = (-a10 * rhs0 + d00 * rhs1) / safe_det;
            }
            r -= 2;
        } else {
            let mut rhs = 0.0;
            for c in (hi + 1)..=idx {
                rhs -= t[hi][c] * y[c];
            }
            let diag = t[hi][hi] - lam;
            if diag.abs() <= pivot_tol {
                // Degenerate / nearly invariant mode: nullspace component orthogonal to y[idx] = 1
                y[hi] = 0.0;
            } else {
                y[hi] = rhs / diag;
            }
            r -= 1;
        }
    }
    y
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::Bsr2x2MatrixF64;
    use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
    use atome_mesh::{BoundaryCond, FaceKind, RzMesh};

    fn make_dense_csr(n: usize, mat: &[Vec<f64>]) -> CsrMatrixF64 {
        let mut indptr = Vec::with_capacity(n + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for row in mat.iter().take(n) {
            for (c, &v) in row.iter().enumerate().take(n) {
                if v != 0.0 {
                    indices.push(usize_to_u32(c).unwrap());
                    values.push(v);
                }
            }
            indptr.push(usize_to_u32(indices.len()).unwrap());
        }
        let n_u32 = usize_to_u32(n).unwrap();
        CsrMatrixF64 {
            n_rows: n_u32,
            n_cols: n_u32,
            indptr,
            indices,
            values,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test builder exposes explicit material group parameters"
    )]
    fn build_uniform_xs(
        n_cells: usize,
        ng: usize,
        delayed_groups: usize,
        sig_t: &[f64],
        sig_t2: &[f64],
        d0: &[f64],
        d2: &[f64],
        nu_sig_f: &[f64],
        chi: &[f64],
        chi_p: &[f64],
        chi_d: &[f64],
        beta_i: &[f64],
        inv_vel: &[f64],
        kappa_sf: &[f64],
        s0_dense: &[Vec<f64>],
    ) -> MacroXsField {
        let s0 = make_dense_csr(ng, s0_dense);
        let mut sig_s0_cells = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            sig_s0_cells.push(s0.clone());
        }
        let mut st_all = Vec::with_capacity(n_cells * ng);
        let mut str_all = Vec::with_capacity(n_cells * ng);
        let mut st2_all = Vec::with_capacity(n_cells * ng);
        let mut d0_all = Vec::with_capacity(n_cells * ng);
        let mut d2_all = Vec::with_capacity(n_cells * ng);
        let mut sa_all = Vec::with_capacity(n_cells * ng);
        let mut nsf_all = Vec::with_capacity(n_cells * ng);
        let mut ksf_all = Vec::with_capacity(n_cells * ng);
        let mut kdsf_all = Vec::with_capacity(n_cells * ng);
        let mut chi_all = Vec::with_capacity(n_cells * ng);
        let mut chip_all = Vec::with_capacity(n_cells * ng);
        let mut iv_all = Vec::with_capacity(n_cells * ng);
        let mut chid_all = Vec::with_capacity(n_cells * delayed_groups * ng);
        let mut beta_all = Vec::with_capacity(n_cells * delayed_groups);

        for _ in 0..n_cells {
            for g in 0..ng {
                let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
                st_all.push(sig_t[g]);
                str_all.push(sig_t[g]);
                st2_all.push(sig_t2[g]);
                d0_all.push(d0[g]);
                d2_all.push(d2[g]);
                sa_all.push((sig_t[g] - s_col_sum).max(0.0));
                nsf_all.push(nu_sig_f[g]);
                ksf_all.push(kappa_sf[g]);
                kdsf_all.push(0.0);
                chi_all.push(chi[g]);
                chip_all.push(chi_p[g]);
                iv_all.push(inv_vel[g]);
            }
            beta_all.extend_from_slice(beta_i);
            chid_all.extend_from_slice(chi_d);
        }

        MacroXsField {
            n_cells,
            n_groups: ng,
            delayed_groups,
            sig_t: st_all,
            sig_tr: str_all,
            sig_t2: st2_all,
            d0: d0_all,
            d2: d2_all,
            sig_a: sa_all,
            nu_sig_f: nsf_all,
            kappa_prompt_sig_f: ksf_all,
            kappa_decay_sig_f: kdsf_all,
            chi: chi_all,
            chi_p: chip_all,
            chi_d: chid_all,
            beta_i: beta_all,
            inv_vel: iv_all,
            sig_s0_cells,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test helper overwrites explicit material group parameters per cell"
    )]
    fn set_region_xs(
        xs: &mut MacroXsField,
        cell: usize,
        ng: usize,
        delayed_groups: usize,
        sig_t: &[f64],
        sig_t2: &[f64],
        d0: &[f64],
        d2: &[f64],
        nu_sig_f: &[f64],
        chi: &[f64],
        beta_i: &[f64],
        inv_vel: &[f64],
        kappa_sf: &[f64],
        s0_dense: &[Vec<f64>],
    ) {
        for g in 0..ng {
            let idx = cell * ng + g;
            let s_col_sum: f64 = (0..ng).map(|dst| s0_dense[dst][g]).sum();
            xs.sig_t[idx] = sig_t[g];
            xs.sig_tr[idx] = sig_t[g];
            xs.sig_t2[idx] = sig_t2[g];
            xs.d0[idx] = d0[g];
            xs.d2[idx] = d2[g];
            xs.sig_a[idx] = (sig_t[g] - s_col_sum).max(0.0);
            xs.nu_sig_f[idx] = nu_sig_f[g];
            xs.chi[idx] = chi[g];
            xs.chi_p[idx] = chi[g];
            xs.inv_vel[idx] = inv_vel[g];
            xs.kappa_prompt_sig_f[idx] = kappa_sf[g];
            xs.kappa_decay_sig_f[idx] = 0.0;
        }
        let b_off = cell * delayed_groups;
        xs.beta_i[b_off..b_off + delayed_groups].copy_from_slice(beta_i);
        xs.sig_s0_cells[cell] = make_dense_csr(ng, s0_dense);
    }

    fn build_two_region_sfr_core(
        nr: usize,
        nz: usize,
        r_split: f64,
        r_max: f64,
        h: f64,
    ) -> (RzMesh, MacroXsField) {
        let nr_f = usize_to_f64(nr);
        let nz_f = usize_to_f64(nz);
        let r_edges: Vec<f64> =
            (0..=nr).map(|i| r_max * usize_to_f64(i) / nr_f).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| h * usize_to_f64(i) / nz_f).collect();
        let mut regions = vec![0usize; nr * nz];
        for iz in 0..nz {
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            for ir in 0..nr {
                let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
                let cell = iz * nr + ir;
                regions[cell] = if r_mid < r_split && z_mid > 0.15 * h && z_mid < 0.85 * h
                {
                    0 // inner MOX fuel
                } else if z_mid >= 0.85 * h && r_mid < 0.35 * r_split {
                    2 // strong absorber control rod tip at top center
                } else {
                    1 // outer blanket / reflector
                };
            }
        }
        let ng = 2;
        let del = 2;
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regions.clone(),
            BoundaryCond::Albedo(vec![0.0; ng]),
        )
        .unwrap();

        let chi = [0.95, 0.05];
        let chi_d = [0.6, 0.4, 0.8, 0.2];
        let mut xs = build_uniform_xs(
            nr * nz,
            ng,
            del,
            &[0.18, 0.32],
            &[0.18, 0.32],
            &[1.85, 1.05],
            &[0.42, 0.24],
            &[0.0085, 0.0155],
            &chi,
            &chi,
            &chi_d,
            &[0.0012, 0.0024],
            &[5.0e-9, 5.0e-8],
            &[2.0e-12, 3.8e-12],
            &[vec![0.155, 0.0], vec![0.018, 0.285]],
        );

        for (cell, &reg) in regions.iter().enumerate() {
            match reg {
                0 => {} // inner MOX already set
                1 => set_region_xs(
                    &mut xs,
                    cell,
                    ng,
                    del,
                    &[0.20, 0.35],
                    &[0.20, 0.35],
                    &[1.60, 0.92],
                    &[0.36, 0.21],
                    &[0.0020, 0.0032],
                    &chi,
                    &[0.0020, 0.0040],
                    &[5.0e-9, 5.0e-8],
                    &[4.5e-13, 7.2e-13],
                    &[vec![0.175, 0.0], vec![0.020, 0.330]],
                ),
                _ => set_region_xs(
                    &mut xs,
                    cell,
                    ng,
                    del,
                    &[0.22, 0.45],
                    &[0.22, 0.45],
                    &[1.40, 0.72],
                    &[0.32, 0.16],
                    &[0.0, 0.0],
                    &chi,
                    &[0.0, 0.0],
                    &[5.0e-9, 5.0e-8],
                    &[0.0, 0.0],
                    &[vec![0.170, 0.0], vec![0.012, 0.320]],
                ),
            }
        }
        (mesh, xs)
    }

    fn analytical_2g_buckling_keff(xs: &MacroXsField, b2: f64, sp3: bool) -> f64 {
        let s0 = &xs.sig_s0_cells[0];
        let (rs, re) = csr_row_range(&s0.indptr, 1);
        let s10 = (rs..re)
            .find_map(|k| (s0.indices[k] == 0).then_some(s0.values[k]))
            .unwrap_or(0.0);
        let sr = [
            xs.sig_t[0] - xs.sig_s0_cells[0].diag_entry(0),
            xs.sig_t[1] - xs.sig_s0_cells[0].diag_entry(1),
        ];
        let mut s_eff = [0.0; 2];
        for g in 0..2 {
            s_eff[g] = if sp3 {
                sr[g]
                    + xs.d0[g] * b2 * (5.0 * xs.d2[g] * b2 + 5.0 * xs.sig_t2[g])
                        / (4.0 * xs.d0[g] * b2 + 5.0 * xs.d2[g] * b2 + 5.0 * xs.sig_t2[g])
            } else {
                sr[g] + xs.d0[g] * b2
            };
        }
        let v0 = xs.chi[0] / s_eff[0];
        let v1 = (xs.chi[1] + s10 * v0) / s_eff[1];
        xs.nu_sig_f[0] * v0 + xs.nu_sig_f[1] * v1
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "3x3 Gaussian elimination updates triangular matrix rows/columns directly"
    )]
    fn solve_dense_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
        for k in 0..3 {
            let mut piv = k;
            for r in (k + 1)..3 {
                if a[r][k].abs() > a[piv][k].abs() {
                    piv = r;
                }
            }
            a.swap(k, piv);
            b.swap(k, piv);
            let inv = 1.0 / a[k][k];
            for r in (k + 1)..3 {
                let f = a[r][k] * inv;
                for c in k..3 {
                    a[r][c] -= f * a[k][c];
                }
                b[r] -= f * b[k];
            }
        }
        let mut x = [0.0; 3];
        for r in (0..3).rev() {
            let mut rhs = b[r];
            for c in (r + 1)..3 {
                rhs -= a[r][c] * x[c];
            }
            x[r] = rhs / a[r][r];
        }
        x
    }

    #[test]
    fn algebraic_transpose_identity_sp3_and_p1() {
        let r_edges = vec![0.0, 20.0, 45.0, 70.0];
        let z_edges = vec![0.0, 30.0, 70.0, 100.0];
        let regions = vec![0, 1, 0, 1, 2, 1, 0, 2, 1];
        let ng = 3;
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regions,
            BoundaryCond::Albedo(vec![0.15, 0.30, 0.45]),
        )
        .unwrap();

        let s0_base = vec![
            vec![0.12, 0.002, 0.001],
            vec![0.030, 0.22, 0.012],
            vec![0.005, 0.045, 0.30],
        ];
        let mut xs = build_uniform_xs(
            9,
            ng,
            1,
            &[0.18, 0.30, 0.42],
            &[0.18, 0.30, 0.42],
            &[1.9, 1.2, 0.85],
            &[0.45, 0.28, 0.19],
            &[0.007, 0.011, 0.018],
            &[0.82, 0.16, 0.02],
            &[0.82, 0.16, 0.02],
            &[0.7, 0.2, 0.1],
            &[0.0034],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[2.0e-12; 3],
            &s0_base,
        );
        // Make heterogeneous in cell 4 (absorber + higher upscatter) and cell 1
        set_region_xs(
            &mut xs,
            4,
            ng,
            1,
            &[0.24, 0.40, 0.55],
            &[0.24, 0.40, 0.55],
            &[1.3, 0.9, 0.6],
            &[0.3, 0.22, 0.14],
            &[0.001, 0.002, 0.004],
            &[0.9, 0.08, 0.02],
            &[0.002],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[3.0e-13; 3],
            &[
                vec![0.14, 0.004, 0.002],
                vec![0.02, 0.26, 0.025],
                vec![0.004, 0.05, 0.35],
            ],
        );

        for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
            let op =
                MultiGroupOperator::assemble(mode, &mesh, &xs, PrecondKind::Ic0).unwrap();
            let n = op.total_dof();
            let u: Vec<f64> = (0..n)
                .map(|i| (usize_to_f64((i * 19 + 5) % 29) - 14.0) * 0.13)
                .collect();
            let v: Vec<f64> = (0..n)
                .map(|i| (usize_to_f64((i * 31 + 7) % 37) - 18.0) * 0.09)
                .collect();

            let mv = op.apply_m(&v).unwrap();
            let mtu = op.apply_m_transpose(&u).unwrap();
            let umv = dot(&u, &mv);
            let mtuv = dot(&mtu, &v);
            assert!(
                (umv - mtuv).abs() / umv.abs().max(1.0) < 1.0e-14,
                "{mode:?} M transpose mismatch: umv={umv}, mtuv={mtuv}"
            );

            let fv = op.apply_f(&v).unwrap();
            let ftu = op.apply_f_transpose(&u).unwrap();
            let ufv = dot(&u, &fv);
            let ftuv = dot(&ftu, &v);
            assert!(
                (ufv - ftuv).abs() / ufv.abs().max(1.0) < 1.0e-14,
                "{mode:?} F transpose mismatch: ufv={ufv}, ftuv={ftuv}"
            );

            // Sanity: Bsr2x2 symmetry preserves structural identity too
            let _ = std::mem::size_of::<Bsr2x2MatrixF64>();
        }
    }

    fn verify_two_group_kinf(tol: &EigenTol) {
        let mesh = RzMesh::new(
            vec![0.0, 15.0, 30.0, 45.0],
            vec![0.0, 20.0, 40.0, 60.0],
            vec![0; 9],
            BoundaryCond::Albedo(vec![1.0, 1.0]),
        )
        .unwrap();
        let xs = build_uniform_xs(
            9,
            2,
            1,
            &[0.20, 0.36],
            &[0.20, 0.36],
            &[1.7, 0.95],
            &[0.4, 0.22],
            &[0.008, 0.019],
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[0.7, 0.3],
            &[0.0035],
            &[5.0e-9, 5.0e-8],
            &[2.5e-12; 2],
            &[vec![0.165, 0.0], vec![0.022, 0.335]],
        );
        let exact_kinf = crate::xs::two_group_kinf(&xs, 0).unwrap();

        for mode in [TransportMode::DiffusionP1, TransportMode::TransportSp3] {
            for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
                let solver = FvmNeutronicsSolver::new(
                    mode,
                    EigenConfig {
                        solver: solver_kind,
                        precond: PrecondKind::Ic0,
                        allow_upscatter: false,
                        ..Default::default()
                    },
                );
                let op = solver.assemble_system(&mesh, &xs).unwrap();
                let sol = solver.solve_eigenvalue(&op, tol).unwrap();
                assert!(
                    (sol.keff - exact_kinf).abs() < 1.0e-12,
                    "{mode:?}/{solver_kind:?} k_inf={}, expected={exact_kinf}",
                    sol.keff
                );
                if mode == TransportMode::TransportSp3 {
                    let f = &sol.flux.0;
                    let max_p0 = (0..op.n_cells)
                        .flat_map(|c| {
                            (0..op.n_groups)
                                .map(move |g| f[g * 2 * op.n_cells + 2 * c].abs())
                        })
                        .fold(0.0_f64, f64::max);
                    let max_p2 = (0..op.n_cells)
                        .flat_map(|c| {
                            (0..op.n_groups)
                                .map(move |g| f[g * 2 * op.n_cells + 2 * c + 1].abs())
                        })
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_p2 / max_p0.max(1.0) < 1.0e-12,
                        "SP3 phi2 must vanish in infinite homogeneous medium, ratio={}",
                        max_p2 / max_p0
                    );
                }
            }
        }
    }

    #[test]
    fn analytical_kinf_two_group_and_upscatter_multigroup() {
        let tol = EigenTol::verification();
        verify_two_group_kinf(&tol);

        // Case B: 3-group with nonzero upscattering (g=2 -> g=1 and g=1 -> g=0)
        let mesh3 = RzMesh::new(
            vec![0.0, 20.0, 40.0],
            vec![0.0, 20.0, 40.0],
            vec![0; 4],
            BoundaryCond::Albedo(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let s0_up = [
            vec![0.14, 0.004, 0.0],
            vec![0.025, 0.22, 0.015],
            vec![0.005, 0.035, 0.30],
        ];
        let st3 = [0.18, 0.28, 0.38];
        let nsf3 = [0.007, 0.012, 0.020];
        let chi3 = [0.85, 0.13, 0.02];
        let xs3 = build_uniform_xs(
            4,
            3,
            1,
            &st3,
            &st3,
            &[1.8, 1.1, 0.8],
            &[0.4, 0.25, 0.18],
            &nsf3,
            &chi3,
            &chi3,
            &chi3,
            &[0.003],
            &[5.0e-9, 5.0e-8, 3.0e-7],
            &[2.0e-12; 3],
            &s0_up,
        );
        let mut m0 = [[0.0; 3]; 3];
        for dst in 0..3 {
            for src in 0..3 {
                m0[dst][src] = if dst == src {
                    st3[dst] - s0_up[dst][dst]
                } else {
                    -s0_up[dst][src]
                };
            }
        }
        let y0 = solve_dense_3x3(m0, chi3);
        let exact_k3: f64 = (0..3).map(|g| nsf3[g] * y0[g]).sum();

        for solver_kind in [EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
            let solver = FvmNeutronicsSolver::new(
                TransportMode::TransportSp3,
                EigenConfig {
                    solver: solver_kind,
                    allow_upscatter: true,
                    ..Default::default()
                },
            );
            let op3 = solver.assemble_system(&mesh3, &xs3).unwrap();
            let sol3 = solver.solve_eigenvalue(&op3, &tol).unwrap();
            assert!(
                (sol3.keff - exact_k3).abs() < 1.0e-12,
                "3-group upscatter {solver_kind:?}: got {}, expected={exact_k3}",
                sol3.keff
            );
        }

        // Adjoint with thermal upscatter enabled in SP3 and DiffusionP1
        let tol_ver = EigenTol::verification();
        for mode in [TransportMode::TransportSp3, TransportMode::DiffusionP1] {
            let solver_up = FvmNeutronicsSolver::new(
                mode,
                EigenConfig {
                    allow_upscatter: true,
                    ..Default::default()
                },
            );
            let op_up = solver_up.assemble_system(&mesh3, &xs3).unwrap();
            let fwd_up = solver_up.solve_eigenvalue(&op_up, &tol_ver).unwrap();
            let adj_up = solver_up
                .solve_adjoint(&op_up, Some(fwd_up.keff), &tol_ver)
                .unwrap();
            assert!((fwd_up.keff - exact_k3).abs() < 1.0e-12);
            assert!((adj_up.keff - fwd_up.keff).abs() < 1.0e-12);
        }
    }

    #[test]
    fn analytical_1d_slab_and_2d_cylinder_buckling_p1_and_sp3() {
        let xs_template = |n_cells: usize| {
            build_uniform_xs(
                n_cells,
                2,
                1,
                &[0.20, 0.34],
                &[0.20, 0.34],
                &[2.2, 1.3],
                &[0.52, 0.30],
                &[0.009, 0.017],
                &[0.95, 0.05],
                &[0.95, 0.05],
                &[0.7, 0.3],
                &[0.0035],
                &[5.0e-9, 5.0e-8],
                &[2.5e-12; 2],
                &[vec![0.165, 0.0], vec![0.025, 0.312]],
            )
        };
        let tol = EigenTol::verification();

        // 1. 1D slab along z (radial wall Albedo=1.0, bottom/top DirichletZero => B^2 = (pi/H)^2)
        let h_slab = 80.0;
        let r_slab = 40.0;
        let solve_slab = |nz: usize, mode: TransportMode| -> f64 {
            let nz_f = usize_to_f64(nz);
            let z_edges: Vec<f64> =
                (0..=nz).map(|i| h_slab * usize_to_f64(i) / nz_f).collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[0] - r_slab).abs() < 1.0e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0, 1.0]));
                }
            }
            let xs = xs_template(nz);
            let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
            let op = solver.assemble_system(&mesh, &xs).unwrap();
            solver.solve_eigenvalue(&op, &tol).unwrap().keff
        };

        let b2_slab = (std::f64::consts::PI / h_slab).powi(2);
        let xs1 = xs_template(1);
        let k_slab_p1_exact = analytical_2g_buckling_keff(&xs1, b2_slab, false);
        let k_slab_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_slab, true);

        let k_slab_p1_20 = solve_slab(20, TransportMode::DiffusionP1);
        let k_slab_p1_40 = solve_slab(40, TransportMode::DiffusionP1);
        let k_slab_p1_rich = (4.0 * k_slab_p1_40 - k_slab_p1_20) / 3.0;
        assert!(
            (k_slab_p1_rich - k_slab_p1_exact).abs() < 1.0e-6,
            "1D slab P1 Richardson={k_slab_p1_rich} vs exact={k_slab_p1_exact}"
        );

        let k_slab_sp3_20 = solve_slab(20, TransportMode::TransportSp3);
        let k_slab_sp3_40 = solve_slab(40, TransportMode::TransportSp3);
        let k_slab_sp3_rich = (4.0 * k_slab_sp3_40 - k_slab_sp3_20) / 3.0;
        assert!(
            (k_slab_sp3_rich - k_slab_sp3_exact).abs() < 1.0e-6,
            "1D slab SP3 Richardson={k_slab_sp3_rich} vs exact={k_slab_sp3_exact}"
        );
        assert!(k_slab_sp3_rich > k_slab_p1_rich);

        // 2. 2D finite cylinder (DirichletZero on R, bottom, top => B^2 = (j_{0,1}/R)^2 + (pi/H)^2)
        let r_cyl = 55.0;
        let h_cyl = 90.0;
        let solve_cyl = |nr: usize, nz: usize, mode: TransportMode| -> f64 {
            let (nr_f, nz_f) = (usize_to_f64(nr), usize_to_f64(nz));
            let r_edges: Vec<f64> =
                (0..=nr).map(|i| r_cyl * usize_to_f64(i) / nr_f).collect();
            let z_edges: Vec<f64> =
                (0..=nz).map(|i| h_cyl * usize_to_f64(i) / nz_f).collect();
            let mesh = RzMesh::new(
                r_edges,
                z_edges,
                vec![0; nr * nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            let xs = xs_template(nr * nz);
            let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
            let op = solver.assemble_system(&mesh, &xs).unwrap();
            solver.solve_eigenvalue(&op, &tol).unwrap().keff
        };

        let j01 = 2.404_825_557_695_773_f64;
        let b2_cyl = (j01 / r_cyl).powi(2) + (std::f64::consts::PI / h_cyl).powi(2);
        let k_cyl_p1_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, false);
        let k_cyl_sp3_exact = analytical_2g_buckling_keff(&xs1, b2_cyl, true);

        let k_cyl_p1_32 = solve_cyl(32, 32, TransportMode::DiffusionP1);
        let k_cyl_p1_64 = solve_cyl(64, 64, TransportMode::DiffusionP1);
        let k_cyl_p1_rich = (4.0 * k_cyl_p1_64 - k_cyl_p1_32) / 3.0;
        assert!(
            (k_cyl_p1_rich - k_cyl_p1_exact).abs() < 1.0e-6,
            "2D cylinder P1 Richardson={k_cyl_p1_rich} vs exact={k_cyl_p1_exact}"
        );

        let k_cyl_sp3_32 = solve_cyl(32, 32, TransportMode::TransportSp3);
        let k_cyl_sp3_64 = solve_cyl(64, 64, TransportMode::TransportSp3);
        let k_cyl_sp3_rich = (4.0 * k_cyl_sp3_64 - k_cyl_sp3_32) / 3.0;
        assert!(
            (k_cyl_sp3_rich - k_cyl_sp3_exact).abs() < 1.0e-6,
            "2D cylinder SP3 Richardson={k_cyl_sp3_rich} vs exact={k_cyl_sp3_exact}"
        );
        assert!(k_cyl_sp3_rich > k_cyl_p1_rich);
    }

    fn verify_homogeneous_kinetics(
        wielandt_solver: &FvmNeutronicsSolver,
        tol: &EigenTol,
    ) {
        let refl_mesh = RzMesh::new(
            vec![0.0, 20.0],
            vec![0.0, 20.0],
            vec![0],
            BoundaryCond::Albedo(vec![1.0, 1.0]),
        )
        .unwrap();
        let inv_vel_hom = [1.0e-8, 4.0e-8];
        let beta_hom = [0.0011, 0.0024];
        let chi_hom = [0.85, 0.15];
        let chi_d_hom = [0.5, 0.5, 0.25, 0.75];
        let hom_xs = build_uniform_xs(
            1,
            2,
            2,
            &[0.18, 0.32],
            &[0.18, 0.32],
            &[1.8, 1.0],
            &[0.4, 0.22],
            &[0.008, 0.016],
            &chi_hom,
            &chi_hom,
            &chi_d_hom,
            &beta_hom,
            &inv_vel_hom,
            &[2.0e-12; 2],
            &[vec![0.155, 0.0], vec![0.018, 0.295]],
        );
        let op_hom = wielandt_solver
            .assemble_system(&refl_mesh, &hom_xs)
            .unwrap();
        let fwd_hom = wielandt_solver.solve_eigenvalue(&op_hom, tol).unwrap();
        let adj_hom = wielandt_solver
            .solve_adjoint(&op_hom, Some(fwd_hom.keff), tol)
            .unwrap();
        let kin_hom =
            compute_kinetics_params(&op_hom, &fwd_hom.flux, &adj_hom.flux).unwrap();

        let p0 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 0, 0);
        let p1 = op_hom.scalar_flux_at(&fwd_hom.flux.0, 1, 0);
        let a0 = op_hom.scalar_flux_at(&adj_hom.flux.0, 0, 0);
        let a1 = op_hom.scalar_flux_at(&adj_hom.flux.0, 1, 0);
        let fiss_rate = 0.008 * p0 + 0.016 * p1;
        let chi_adj = chi_hom[0] * a0 + chi_hom[1] * a1;
        let denom_ex = fiss_rate * chi_adj;
        let lambda_ex = (inv_vel_hom[0] * a0 * p0 + inv_vel_hom[1] * a1 * p1) / denom_ex;
        let b0_ex =
            beta_hom[0] * fiss_rate * (chi_d_hom[0] * a0 + chi_d_hom[1] * a1) / denom_ex;
        let b1_ex =
            beta_hom[1] * fiss_rate * (chi_d_hom[2] * a0 + chi_d_hom[3] * a1) / denom_ex;
        assert!((kin_hom.lambda_gen_s - lambda_ex).abs() / lambda_ex < 1.0e-12);
        assert!((kin_hom.beta_eff_i[0] - b0_ex).abs() < 1.0e-12);
        assert!((kin_hom.beta_eff_i[1] - b1_ex).abs() < 1.0e-12);
        assert!((kin_hom.beta_eff - (b0_ex + b1_ex)).abs() < 1.0e-12);
    }

    fn verify_perturbation_power_and_kinetics(
        wielandt_solver: &FvmNeutronicsSolver,
        mesh: &RzMesh,
        xs: &mut MacroXsField,
        op0: &MultiGroupOperator,
        fwd_w: &EigenSolution,
        adj_w: &EigenSolution,
        tol: &EigenTol,
    ) {
        for (cell, &reg) in mesh.cell_regions().iter().enumerate() {
            if reg == 0 {
                for g in 0..xs.n_groups {
                    let idx = cell * xs.n_groups + g;
                    let delta_a = 0.03 * xs.sig_a[idx];
                    xs.sig_a[idx] += delta_a;
                    xs.sig_t[idx] += delta_a;
                    xs.sig_tr[idx] += delta_a;
                    xs.sig_t2[idx] += delta_a;
                    xs.nu_sig_f[idx] *= 1.02;
                }
            }
        }
        let op_pert = wielandt_solver.assemble_system(mesh, xs).unwrap();
        let fwd_pert = wielandt_solver.solve_eigenvalue(&op_pert, tol).unwrap();
        let rho_exact = exact_perturbation_rho(
            op0,
            &op_pert,
            fwd_w.keff,
            &adj_w.flux,
            &fwd_pert.flux,
        )
        .unwrap();
        let rho_direct = 1.0 / fwd_w.keff - 1.0 / fwd_pert.keff;
        assert!((rho_exact - rho_direct).abs() < 1.0e-10);

        let norm_flux = normalize_power(op0, &fwd_w.flux, 3.0e9).unwrap();
        let mut integrated_p = 0.0_f64;
        for (i, &vol) in op0.cell_volumes.iter().enumerate() {
            let base = i * op0.n_groups;
            for g in 0..op0.n_groups {
                let ksf =
                    op0.kappa_prompt_sig_f[base + g] + op0.kappa_decay_sig_f[base + g];
                integrated_p += vol * ksf * op0.scalar_flux_at(&norm_flux.0, g, i);
            }
        }
        assert!((integrated_p - 3.0e9).abs() / 3.0e9 < 1.0e-13);

        let kin_het = compute_kinetics_params(op0, &fwd_w.flux, &adj_w.flux).unwrap();
        assert_eq!(kin_het.beta_eff_i.len(), 2);
        assert!(kin_het.beta_eff > 0.0 && kin_het.beta_eff < 0.01);
        assert!(kin_het.lambda_gen_s > 0.0 && kin_het.lambda_gen_s < 1.0e-3);
    }

    #[test]
    fn discrete_adjoint_biorthogonality_perturbation_and_kinetics_verification_mode() {
        let tol = EigenTol::verification();
        let (mesh, mut xs) = build_two_region_sfr_core(6, 6, 45.0, 70.0, 100.0);

        // 1. Wielandt forward & adjoint + Krylov-Schur single-mode comparison
        let wielandt_solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::Wielandt,
                ..Default::default()
            },
        );
        let op0 = wielandt_solver.assemble_system(&mesh, &xs).unwrap();
        let fwd_w = wielandt_solver.solve_eigenvalue(&op0, &tol).unwrap();
        let adj_w = wielandt_solver
            .solve_adjoint(&op0, Some(fwd_w.keff), &tol)
            .unwrap();
        assert!((adj_w.keff - fwd_w.keff).abs() < 1.0e-12);
        assert!(adj_w.residual < 1.0e-10, "adj residual={}", adj_w.residual);

        let ks_solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::KrylovSchur,
                krylov_dim: 24,
                ..Default::default()
            },
        );
        let fwd_ks = ks_solver.solve_eigenvalue(&op0, &tol).unwrap();
        assert!((fwd_ks.keff - fwd_w.keff).abs() < 1.0e-12);

        // 2. Multi-mode biorthogonality: <Phi_m^adj, F Phi_n> = 0 for m != n
        let modes_fwd = ks_solver
            .solve_krylov_schur_modes(&op0, false, 2, &tol)
            .unwrap();
        let modes_adj = ks_solver
            .solve_krylov_schur_modes(&op0, true, 2, &tol)
            .unwrap();
        assert_eq!(modes_fwd.len(), 2);
        assert_eq!(modes_adj.len(), 2);
        assert!(modes_fwd[0].keff > modes_fwd[1].keff && modes_fwd[1].keff > 0.0);
        assert!((modes_fwd[0].keff - modes_adj[0].keff).abs() < 1.0e-11);
        assert!((modes_fwd[1].keff - modes_adj[1].keff).abs() < 1.0e-10);

        let f_phi1 = op0.apply_f(&modes_fwd[0].flux.0).unwrap();
        let f_phi2 = op0.apply_f(&modes_fwd[1].flux.0).unwrap();
        let n_a1 = dot(&modes_adj[0].flux.0, &modes_adj[0].flux.0).sqrt();
        let n_a2 = dot(&modes_adj[1].flux.0, &modes_adj[1].flux.0).sqrt();
        let n_f1 = dot(&f_phi1, &f_phi1).sqrt();
        let n_f2 = dot(&f_phi2, &f_phi2).sqrt();
        let bio12 = dot(&modes_adj[0].flux.0, &f_phi2).abs() / (n_a1 * n_f2);
        let bio21 = dot(&modes_adj[1].flux.0, &f_phi1).abs() / (n_a2 * n_f1);
        assert!(bio12 < 1.0e-10, "bio12={bio12}");
        assert!(bio21 < 1.0e-10, "bio21={bio21}");

        // 3 & 4. Exact perturbation, power normalization & heterogeneous kinetics
        verify_perturbation_power_and_kinetics(
            &wielandt_solver,
            &mesh,
            &mut xs,
            &op0,
            &fwd_w,
            &adj_w,
            &tol,
        );

        // 5. Analytical check of compute_kinetics_params on homogeneous 1-region reflective core
        verify_homogeneous_kinetics(&wielandt_solver, &tol);
    }

    #[test]
    #[allow(
        clippy::needless_range_loop,
        reason = "dense Schur matrix product and orthogonality assertions index i, j, k"
    )]
    fn schur_qr_rank_deficient_and_sort_with_mixed_2x2_blocks() {
        // Matrix containing two complex conjugate pairs (-2 +- 3i and 1 +- 2i),
        // real eigenvalues (0.5 and 4.0), and a zero block to stress DLAHQR deflation and (1,2)/(2,1)/(2,2) swaps.
        let a = vec![
            vec![-2.0, -3.0, 0.3, -0.4, 0.2, 0.1, 0.0],
            vec![3.0, -2.0, 0.5, 0.2, -0.1, 0.3, 0.0],
            vec![0.0, 0.0, 0.5, 0.6, -0.2, 0.4, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, -2.0, 0.7, 0.0],
            vec![0.0, 0.0, 0.0, 2.0, 1.0, -0.5, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.2],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (mut q, mut t) = real_schur_qr(&a).expect("real_schur_qr succeeds");
        sort_schur_descending(&mut q, &mut t);
        let n = a.len();
        let t_norm = schur_frobenius_norm(&t);

        // Verify AQ == QT and Q^T Q == I
        for i in 0..n {
            for j in 0..n {
                let aq: f64 = (0..n).map(|k| a[i][k] * q[k][j]).sum();
                let qt: f64 = (0..n).map(|k| q[i][k] * t[k][j]).sum();
                assert!((aq - qt).abs() < 1e-10, "AQ!=QT at ({i},{j}): {aq} vs {qt}");
                let qtq: f64 = (0..n).map(|k| q[k][i] * q[k][j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((qtq - expected).abs() < 1e-10, "Q^TQ!=I at ({i},{j})");
            }
        }
        // Check blocks are sorted descending: 4.0 (1x1), 1+-2i (2x2, score=1), 0.5 (1x1), 0 (1x1), -2+-3i (2x2, score=-2)
        let mut idx = 0usize;
        let mut prev_score = f64::INFINITY;
        while idx < n {
            let (sz, sc) = schur_block_score(&t, idx, t_norm);
            assert!(
                sc <= prev_score + 1e-11,
                "blocks out of descending order: {prev_score} -> {sc}"
            );
            prev_score = sc;
            idx += sz;
        }
        // Strict lower entries below Schur form are zero
        for i in 2..n {
            for j in 0..(i - 1) {
                assert!(
                    t[i][j].abs() < 1e-10,
                    "nonzero fill at ({i},{j}): {}",
                    t[i][j]
                );
            }
        }

        // Also test rank-deficient zero-eigenvalue cluster (all 1e-16 perturbations around zero)
        let rank_def = vec![
            vec![1.5, 0.2, 0.1, -0.3, 0.05],
            vec![0.0, 0.0, 1e-16, 0.0, 0.0],
            vec![0.0, -1e-16, 0.0, 1e-16, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1e-16],
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (_qr, tr) =
            real_schur_qr(&rank_def).expect("rank-deficient Schur must deflate cleanly");
        assert!((tr[0][0] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn eigen_hex2d_degenerate_modes_wielandt_backoff_and_diffusion_perturbation() {
        let tol = EigenTol::verification();
        // 1. Symmetric Hex2D (with Bz^2) Krylov-Schur multi-restart & 3 degenerate/harmonic modes
        let coords = atome_mesh::hex_ring_coords(1);
        let regs = vec![0usize; coords.len()];
        let hex = atome_mesh::Hex2dMesh::new(
            &coords,
            &regs,
            18.0,
            atome_mesh::HexSubdivision::Tri(1),
            Some(2.0e-4),
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let nc = hex.num_cells();
        let xs_hex = build_uniform_xs(
            nc,
            2,
            1,
            &[0.20, 0.34],
            &[0.20, 0.34],
            &[2.2, 1.3],
            &[0.52, 0.30],
            &[0.010, 0.018],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.7, 0.3],
            &[0.0035],
            &[5.0e-9, 5.0e-8],
            &[2.5e-12; 2],
            &[vec![0.165, 0.0], vec![0.025, 0.312]],
        );
        let ks_hex = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                solver: EigenSolverKind::KrylovSchur,
                krylov_dim: 8, // force multi-restart while resolving 3 modes
                max_outer: 40,
                ..Default::default()
            },
        );
        let op_hex = ks_hex.assemble_system(&hex, &xs_hex).unwrap();
        let modes = ks_hex
            .solve_krylov_schur_modes(&op_hex, false, 3, &tol)
            .unwrap();
        assert_eq!(modes.len(), 3);
        assert!(
            modes[0].keff > modes[1].keff && modes[1].keff > 0.0 && modes[2].keff > 0.0
        );
        // Check symmetric eigenvectors didn't collapse (modes 1 & 2 distinct)
        let dot12 = dot(&modes[1].flux.0, &modes[2].flux.0).abs()
            / (dot(&modes[1].flux.0, &modes[1].flux.0).sqrt()
                * dot(&modes[2].flux.0, &modes[2].flux.0).sqrt());
        assert!(
            dot12 < 0.999,
            "degenerate Hex2D eigenvectors collapsed (cos={dot12})"
        );

        // 2. Wielandt shift backoff exercised via tight delta_min = 1e-6 and zero warmup
        let (rz, mut xs_rz) = build_two_region_sfr_core(4, 4, 40.0, 60.0, 100.0);
        let w_tight = FvmNeutronicsSolver::new(
            TransportMode::DiffusionP1,
            EigenConfig {
                solver: EigenSolverKind::Wielandt,
                wielandt_warm: 0,
                wielandt_delta_min: 1.0e-6,
                ..Default::default()
            },
        );
        let op0 = w_tight.assemble_system(&rz, &xs_rz).unwrap();
        let fwd0 = w_tight.solve_eigenvalue(&op0, &tol).unwrap();
        let adj0 = w_tight.solve_adjoint(&op0, Some(fwd0.keff), &tol).unwrap();
        assert!((adj0.keff - fwd0.keff).abs() < 1e-12);

        // 3. exact_perturbation_rho perturbing d0, d2, and sig_s0 consistently
        for (cell, &reg) in rz.cell_regions().iter().enumerate() {
            if reg == 0 {
                for g in 0..xs_rz.n_groups {
                    let idx = cell * xs_rz.n_groups + g;
                    xs_rz.d0[idx] *= 1.05;
                    xs_rz.d2[idx] *= 1.03;
                    xs_rz.sig_tr[idx] = 1.0 / (3.0 * xs_rz.d0[idx]);
                }
                // Perturb group 0 -> 1 down-scatter and keep sig_s0 consistent
                let idx_off = u32_to_usize(xs_rz.sig_s0_cells[cell].indptr[1]);
                xs_rz.sig_s0_cells[cell].values[idx_off] += 0.002;
                let idx_d0 = u32_to_usize(xs_rz.sig_s0_cells[cell].indptr[0]);
                xs_rz.sig_s0_cells[cell].values[idx_d0] -= 0.002;
            }
        }
        let op_p = w_tight.assemble_system(&rz, &xs_rz).unwrap();
        let fwd_p = w_tight.solve_eigenvalue(&op_p, &tol).unwrap();
        let rho_exact =
            exact_perturbation_rho(&op0, &op_p, fwd0.keff, &adj0.flux, &fwd_p.flux)
                .unwrap();
        let rho_direct = 1.0 / fwd0.keff - 1.0 / fwd_p.keff;
        assert!(
            (rho_exact - rho_direct).abs() < 1e-10,
            "d0/d2/sig_s0 perturbation mismatch: exact={rho_exact} vs direct={rho_direct}"
        );
    }

    #[test]
    fn kinetics_lambda_is_unscaled_generation_time_at_deep_subcriticality() {
        let mut p1_set = Vec::with_capacity(2);
        let mut sp3_small = (0.0_f64, 0.0_f64);
        let tol = EigenTol::verification();
        let lam_exact = 2.0e-8_f64 / 0.005_f64;

        for (idx, &r_max) in [15.0_f64, 55.0_f64].iter().enumerate() {
            let dr = r_max / 4.0;
            let rz = atome_mesh::RzMesh::new(
                vec![0.0, dr, 2.0 * dr, 3.0 * dr, r_max],
                vec![0.0, dr, 2.0 * dr, 3.0 * dr, r_max],
                vec![0; 16],
                BoundaryCond::Albedo(vec![0.0]),
            )
            .unwrap();
            let xs = build_uniform_xs(
                16,
                1,
                1,
                &[0.20],
                &[0.20],
                &[1.65],
                &[0.40],
                &[0.005],
                &[1.0],
                &[1.0],
                &[1.0],
                &[0.0038],
                &[2.0e-8],
                &[2.0e-12],
                &[vec![0.194]],
            );
            let p1 = FvmNeutronicsSolver::new(
                TransportMode::DiffusionP1,
                EigenConfig::default(),
            );
            let op_p1 = p1.assemble_system(&rz, &xs).unwrap();
            let fwd_p1 = p1.solve_eigenvalue(&op_p1, &tol).unwrap();
            let adj_p1 = p1.solve_adjoint(&op_p1, Some(fwd_p1.keff), &tol).unwrap();
            let kin_p1 =
                compute_kinetics_params(&op_p1, &fwd_p1.flux, &adj_p1.flux).unwrap();
            p1_set.push((fwd_p1.keff, kin_p1.lambda_gen_s, kin_p1.beta_eff));

            if idx == 0 {
                let sp3 = FvmNeutronicsSolver::new(
                    TransportMode::TransportSp3,
                    EigenConfig::default(),
                );
                let op_sp3 = sp3.assemble_system(&rz, &xs).unwrap();
                let fwd_sp3 = sp3.solve_eigenvalue(&op_sp3, &tol).unwrap();
                let adj_sp3 = sp3
                    .solve_adjoint(&op_sp3, Some(fwd_sp3.keff), &tol)
                    .unwrap();
                let kin_sp3 =
                    compute_kinetics_params(&op_sp3, &fwd_sp3.flux, &adj_sp3.flux)
                        .unwrap();
                sp3_small = (fwd_sp3.keff, kin_sp3.lambda_gen_s);
            }
        }

        let (k_small, lam_small, beta_small) = p1_set[0];
        let (k_large, lam_large, _) = p1_set[1];
        assert!(
            k_small < 0.25 && k_large > k_small + 0.25,
            "expected deep subcritical vs larger core: k_small={k_small}, k_large={k_large}"
        );
        assert!(
            (lam_small - lam_exact).abs() / lam_exact < 1.0e-11,
            "P1 Lambda must equal 1/(v*nu_sig_f) = {lam_exact:.6e}, got {lam_small:.6e}"
        );
        assert!((lam_small - lam_large).abs() < 1.0e-15);
        assert!((beta_small - 0.0038).abs() < 1.0e-12);
        // Verify SP3 also reports unscaled generation time Lambda (~4.14 us), not k*Lambda (< 0.4 us).
        assert!(sp3_small.0 < 0.25 && sp3_small.1 >= 0.99 * lam_exact);
    }

    /// Three-group, 9-cell `RZ` cross sections with heterogeneous down- and upscatter.
    fn upscatter_test_xs() -> MacroXsField {
        let mut xs = build_uniform_xs(
            9,
            3,
            1,
            &[0.18, 0.30, 0.42],
            &[0.18, 0.30, 0.42],
            &[1.9, 1.2, 0.85],
            &[0.45, 0.28, 0.19],
            &[0.007, 0.011, 0.018],
            &[0.82, 0.16, 0.02],
            &[0.82, 0.16, 0.02],
            &[0.7, 0.2, 0.1],
            &[0.0034],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[2.0e-12; 3],
            &[
                vec![0.12, 0.002, 0.001],
                vec![0.030, 0.22, 0.012],
                vec![0.005, 0.045, 0.30],
            ],
        );
        set_region_xs(
            &mut xs,
            4,
            3,
            1,
            &[0.24, 0.40, 0.55],
            &[0.24, 0.40, 0.55],
            &[1.3, 0.9, 0.6],
            &[0.3, 0.22, 0.14],
            &[0.001, 0.002, 0.004],
            &[0.9, 0.08, 0.02],
            &[0.002],
            &[1.0e-8, 5.0e-8, 2.0e-7],
            &[3.0e-13; 3],
            &[
                vec![0.14, 0.004, 0.002],
                vec![0.02, 0.26, 0.025],
                vec![0.004, 0.05, 0.35],
            ],
        );
        xs
    }

    #[test]
    fn lazy_scatter_transpose_is_bitwise_identical_to_cellwise_csr_transpose() {
        let xs = upscatter_test_xs();
        let ng = xs.n_groups;
        let flat = FlatScatter::build(&xs.sig_s0_cells, ng).unwrap();
        let t_cells: Vec<CsrMatrixF64> = xs
            .sig_s0_cells
            .iter()
            .map(|m| m.transpose().unwrap())
            .collect();
        let expected = FlatScatter::build(&t_cells, ng).unwrap();
        let got = flat.transpose_cells(xs.n_cells, ng).unwrap();
        assert_eq!(got.indptr, expected.indptr);
        assert_eq!(got.other, expected.other);
        assert_eq!(got.values.len(), expected.values.len());
        assert!(
            got.values
                .iter()
                .zip(&expected.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            validate_scatter_cells(&xs).unwrap(),
            "upscatter must be detected"
        );
    }

    #[test]
    fn forward_work_never_builds_adjoint_parts() {
        let mesh = RzMesh::new(
            vec![0.0, 20.0, 45.0, 70.0],
            vec![0.0, 30.0, 70.0, 100.0],
            vec![0, 1, 0, 1, 2, 1, 0, 2, 1],
            BoundaryCond::Albedo(vec![0.15, 0.30, 0.45]),
        )
        .unwrap();
        let xs = upscatter_test_xs();
        let solver = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                allow_upscatter: true,
                ..EigenConfig::default()
            },
        );
        let op = solver.assemble_system(&mesh, &xs).unwrap();
        let fwd = solver
            .solve_eigenvalue(&op, &EigenTol::production())
            .unwrap();
        assert!(fwd.keff.is_finite() && fwd.keff > 0.0);
        assert!(
            op.adjoint.get().is_none(),
            "forward solve built the adjoint"
        );
        let adj = solver
            .solve_adjoint(&op, Some(fwd.keff), &EigenTol::production())
            .unwrap();
        assert!(op.adjoint.get().is_some(), "adjoint solve must build it");
        assert!((adj.keff - fwd.keff).abs() < 1.0e-8 * fwd.keff);
    }

    #[test]
    fn wielandt_warm_start_matches_cold_and_cuts_outer_iterations() {
        let rz = atome_mesh::RzMesh::new(
            vec![0.0, 5.0, 10.0, 15.0, 20.0],
            vec![0.0, 10.0, 20.0, 30.0, 40.0],
            vec![0; 16],
            BoundaryCond::Albedo(vec![0.0]),
        )
        .unwrap();
        let xs0 = build_uniform_xs(
            16,
            1,
            1,
            &[0.20],
            &[0.20],
            &[1.65],
            &[0.40],
            &[0.005],
            &[1.0],
            &[1.0],
            &[1.0],
            &[0.0038],
            &[2.0e-8],
            &[2.0e-12],
            &[vec![0.194]],
        );
        let xs1 = build_uniform_xs(
            16,
            1,
            1,
            &[0.202],
            &[0.202],
            &[1.64],
            &[0.40],
            &[0.00505],
            &[1.0],
            &[1.0],
            &[1.0],
            &[0.0038],
            &[2.0e-8],
            &[2.0e-12],
            &[vec![0.1955]],
        );
        let sp3 =
            FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
        let op0 = sp3.assemble_system(&rz, &xs0).unwrap();
        let op1 = sp3.assemble_system(&rz, &xs1).unwrap();
        let tol = EigenTol::production();

        let sol0 = sp3.solve_eigenvalue(&op0, &tol).unwrap();
        let cold1 = sp3.solve_eigenvalue(&op1, &tol).unwrap();
        let warm1 = sp3
            .solve_eigenvalue_with_guess(&op1, &tol, Some((&sol0.flux, sol0.keff)))
            .unwrap();

        assert!(
            (warm1.keff - cold1.keff).abs() < 1e-10,
            "warm keff {} != cold keff {}",
            warm1.keff,
            cold1.keff
        );
        assert!(
            warm1.outer_iters < cold1.outer_iters,
            "expected warm_iters ({}) < cold_iters ({})",
            warm1.outer_iters,
            cold1.outer_iters
        );
    }

    #[test]
    fn concurrent_forward_adjoint_matches_sequential_to_1e12() {
        let rz = atome_mesh::RzMesh::new(
            vec![0.0, 5.0, 10.0, 15.0, 20.0],
            vec![0.0, 10.0, 20.0, 30.0, 40.0],
            vec![0; 16],
            BoundaryCond::Albedo(vec![0.0, 0.0]),
        )
        .unwrap();
        let sc = [vec![0.14, 0.0], vec![0.04, 0.22]];
        let xs = build_uniform_xs(
            16,
            2,
            1,
            &[0.19, 0.28],
            &[0.18, 0.26],
            &[1.70, 1.15],
            &[0.50, 0.35],
            &[0.008, 0.015],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.0038],
            &[2.0e-8, 4.0e-7],
            &[2.0e-12, 5.0e-12],
            &sc,
        );
        let solver =
            FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
        let op = solver.assemble_system(&rz, &xs).unwrap();
        let tol = EigenTol::verification();

        let (fwd_con, adj_con) = solver.solve_forward_and_adjoint(&op, &tol).unwrap();
        let fwd_seq = solver.solve_eigenvalue(&op, &tol).unwrap();
        let adj_seq = solver.solve_adjoint(&op, None, &tol).unwrap();

        assert!((fwd_con.keff - fwd_seq.keff).abs() < 1e-11);
        assert!((adj_con.keff - adj_seq.keff).abs() < 1e-11);
        assert!((fwd_con.keff - adj_con.keff).abs() < 1e-11);

        let aligned_rel_err = |a: &[f64], b: &[f64]| -> f64 {
            let sign = if dot(a, b) >= 0.0 { 1.0 } else { -1.0 };
            let diff_sq: f64 = a
                .iter()
                .zip(b)
                .map(|(&u, &v)| (u - sign * v) * (u - sign * v))
                .sum();
            diff_sq.sqrt() / dot(b, b).sqrt().max(1.0)
        };
        assert!(aligned_rel_err(&fwd_con.flux.0, &fwd_seq.flux.0) < 1e-10);
        assert!(aligned_rel_err(&adj_con.flux.0, &adj_seq.flux.0) < 1e-10);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end test verifies exact Galerkin 1G identity and GMRES iteration reduction"
    )]
    fn space_time_1g_cmfd_satisfies_galerkin_identity_and_cuts_gmres_iters() {
        let r_edges: Vec<f64> = (0..=8).map(|i| 20.0 * usize_to_f64(i)).collect();
        let z_edges: Vec<f64> = (0..=6).map(|i| 20.0 * usize_to_f64(i)).collect();
        let rz = atome_mesh::RzMesh::new(
            r_edges,
            z_edges,
            vec![0; 48],
            BoundaryCond::Albedo(vec![0.0, 0.0]),
        )
        .unwrap();
        let sc = [vec![0.14, 0.0], vec![0.04, 0.22]];
        let xs = build_uniform_xs(
            48,
            2,
            1,
            &[0.19, 0.28],
            &[0.18, 0.26],
            &[1.70, 1.15],
            &[0.50, 0.35],
            &[0.008, 0.015],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.95, 0.05],
            &[0.0038],
            &[2.0e-8, 4.0e-7],
            &[2.0e-12, 5.0e-12],
            &sc,
        );
        let solver =
            FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
        let op = solver.assemble_system(&rz, &xs).unwrap();
        let eig = solver
            .solve_eigenvalue(&op, &EigenTol::verification())
            .unwrap();
        let gamma_t = 0.5;
        let inv_k0 = 1.0 / eig.keff;
        let w1 = vec![0.05; op.delayed_groups];
        let vols = rz.cell_volumes();
        let cmfd = op
            .build_space_time_1g_cmfd(gamma_t, vols, true, inv_k0, &w1, &eig.flux.0)
            .unwrap()
            .expect("space-time 1G-CMFD must build on 48-cell SP3 RZ mesh");

        // 1. Exact Galerkin identity: A_c * e_c == R * A_st * (P * e_c) to machine precision.
        let nc = op.n_cells;
        let e_c: Vec<f64> = (0..nc)
            .map(|i| 1.0 + 0.2 * (usize_to_f64(i) * 0.37).sin())
            .collect();
        let mut pe = vec![0.0_f64; op.total_dof()];
        cmfd.prolong_add(&e_c, &mut pe);
        let mut a_pe = op.apply_time_shifted_m(gamma_t, vols, true, &pe).unwrap();
        let f_pe = op.apply_transient_fission(inv_k0, &w1, &pe).unwrap();
        for (a, &f) in a_pe.iter_mut().zip(&f_pe) {
            *a -= f;
        }
        let r_a_pe = cmfd.restrict_row0(&a_pe);
        let mut ac_ec = vec![0.0_f64; nc];
        cmfd.matvec(&e_c, &mut ac_ec);
        let max_err = r_a_pe
            .iter()
            .zip(&ac_ec)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        let scale = r_a_pe.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        assert!(
            max_err / scale < 1.0e-12,
            "Galerkin identity rel err {:.3e} >= 1e-12",
            max_err / scale
        );

        // 2. Compare GMRES with and without 1G-CMFD on a slow transient step (gamma_t = 0.5).
        let rhs = op
            .apply_v_inv_with_volumes(vols, true, &eig.flux.0)
            .unwrap();
        let precond = op.build_time_shifted_precond(gamma_t, vols, true).unwrap();
        let apply_a = |x: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
            let mut y = op.apply_time_shifted_m(gamma_t, vols, true, x)?;
            let f = op.apply_transient_fission(inv_k0, &w1, x)?;
            for (yi, &fi) in y.iter_mut().zip(&f) {
                *yi -= fi;
            }
            Ok(y)
        };
        let (sol_plain, it_plain) = crate::krylov::gmres_matrix_free(
            op.total_dof(),
            apply_a,
            |r| op.solve_time_shifted_m_inv(&precond, r, 1.0e-12, false, 500, None),
            &rhs,
            None,
            25,
            1.0e-10,
            6,
        )
        .unwrap();
        let (sol_cmfd, it_cmfd) = crate::krylov::gmres_matrix_free(
            op.total_dof(),
            apply_a,
            |r| {
                let mut y =
                    op.solve_time_shifted_m_inv(&precond, r, 1.0e-12, false, 500, None)?;
                let fy = op.apply_transient_fission(inv_k0, &w1, &y)?;
                if let Some(ec) = cmfd.solve_correction(&fy, 1.0e-10) {
                    cmfd.prolong_add(&ec, &mut y);
                }
                Ok(y)
            },
            &rhs,
            None,
            25,
            1.0e-10,
            6,
        )
        .unwrap();
        let diff = sol_plain
            .iter()
            .zip(&sol_cmfd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let norm = sol_plain.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        assert!(
            diff / norm < 1.0e-9,
            "CMFD vs plain rel diff {:.3e}",
            diff / norm
        );
        assert!(
            it_cmfd < it_plain,
            "1G-CMFD must reduce GMRES iters (got cmfd={it_cmfd}, plain={it_plain})"
        );
    }
}
