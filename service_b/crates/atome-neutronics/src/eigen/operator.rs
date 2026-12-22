// SPDX-License-Identifier: MIT

//! Multi-group SP3/P1 linear operator assembly, scattering/fission matvecs, and within-group sweeps.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use atome_data::{Bsr2x2MatrixF64, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::transpose::reverse_group_index;
use atome_mesh::{BoundaryCond, GeometryEngine};
use rayon::prelude::*;

use super::{AssembleProfile, EigenProfile};
use crate::NeutronicsError;
use crate::krylov::{
    Block2x2Precond, CompactSp3, CompactSp3View, KrylovProfile, PAR_CELL_THRESHOLD,
    PcgWorkspace, PrecondKind, ScalarPrecond, dot, elapsed_ns, p1_matvec,
    solve_p1_pcg_validated_ws_into_slice, solve_sp3_compact_pcg_ws_into_slice,
    solve_sp3_pcg_validated_ws_into_slice, sp3_matvec,
};
use crate::sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_compact_sp3_with_pattern_no_rhs,
    assemble_within_group_with_pattern_prevalidated_diag,
    validate_mesh_and_xs_all_groups,
};

// - enumerations section                                                             - //

/// Within-group preconditioner wrapper over `SP3` (`2x2` BSR) and `P1` (scalar CSR).
#[derive(Clone, Debug)]
pub(super) enum WithinGroupPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl WithinGroupPrecond {
    // constructors
    pub(super) fn build(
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
    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Sp3(p) => p.apply(r, z),
            Self::P1(p) => p.apply(r, z),
        }
    }
}

// - functions section                                                                - //

/// Dispatches a within-group matvec `y = A_g * x`, preferring [`CompactSp3`] when available.
pub(super) fn matvec_within(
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
pub(super) fn compact_within(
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
pub(super) const SELF_ADJOINT_RTOL: f64 = 1.0e-12;

// - functions section                                                                - //

/// `true` when `a` and `b` share a pattern and agree entrywise within [`SELF_ADJOINT_RTOL`] of
/// the largest magnitude in `a`.
pub(super) fn within_near_equal(
    a: &WithinGroupOperator,
    b: &WithinGroupOperator,
) -> bool {
    pub(super) fn close(x: &[f64], y: &[f64], scale: f64) -> bool {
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
pub(super) fn transpose_within(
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
pub(super) fn solve_within_with_precond_into_slice(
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

/// Shared `(indptr, indices)` cell-level CSR sparsity pattern.
pub(super) type SharedCellCsr = (Arc<[u32]>, Arc<[u32]>);

// - enumerations section                                                             - //

/// Within-group matrix storage of a [`MultiGroupOperator`], making full-BSR vs.
/// steady-compact invariants explicit at compile time so empty-`within_group` indexing
/// cannot occur.
#[derive(Clone, Debug)]
pub(super) enum WithinGroupStorage {
    /// Complete forward BSR/CSR matrices per group, paired with optional `CompactSp3` views.
    Full {
        ops: Vec<WithinGroupOperator>,
        compact: Vec<Option<CompactSp3>>,
    },
    /// Steady-state forward `SP3` compact-only storage (omits full `2x2` BSR matrices).
    SteadyCompact(Vec<CompactSp3>),
}

impl WithinGroupStorage {
    // functions
    /// Borrows full per-group operators, returning [`NeutronicsError::InvalidInput`] on
    /// compact-only storage.
    pub(super) fn full_ops(
        &self,
        caller: &str,
    ) -> Result<&[WithinGroupOperator], NeutronicsError> {
        match self {
            Self::Full { ops, .. } => Ok(ops),
            Self::SteadyCompact(_) => Err(NeutronicsError::InvalidInput(format!(
                "{caller} requires full within-group BSR operator"
            ))),
        }
    }

    /// Borrows full per-group operators together with their optional `CompactSp3` forms.
    pub(super) fn full_parts(
        &self,
        caller: &str,
    ) -> Result<(&[WithinGroupOperator], &[Option<CompactSp3>]), NeutronicsError> {
        match self {
            Self::Full { ops, compact } => Ok((ops, compact)),
            Self::SteadyCompact(_) => Err(NeutronicsError::InvalidInput(format!(
                "{caller} requires full within-group BSR operator"
            ))),
        }
    }

    /// Returns group 0's CSR pattern when full operators are present.
    pub(super) fn first_pattern(&self) -> Option<(&[u32], &[u32])> {
        let Self::Full { ops, .. } = self else {
            return None;
        };
        ops.first().map(|w| match w {
            WithinGroupOperator::Sp3(m) => (m.indptr.as_slice(), m.indices.as_slice()),
            WithinGroupOperator::P1(m) => (m.indptr.as_slice(), m.indices.as_slice()),
        })
    }

    /// Borrows the compact `SP3` representation of group `g`, if present.
    pub(super) fn compact_at(&self, g: usize) -> Option<&CompactSp3> {
        match self {
            Self::Full { compact, .. } => compact.get(g)?.as_ref(),
            Self::SteadyCompact(cs) => cs.get(g),
        }
    }

    /// Borrows the full `2x2` BSR `SP3` operator of group `g`, if present.
    pub(super) fn sp3_bsr_at(&self, g: usize) -> Option<&Bsr2x2MatrixF64> {
        let Self::Full { ops, .. } = self else {
            return None;
        };
        match ops.get(g)? {
            WithinGroupOperator::Sp3(m) => Some(m),
            WithinGroupOperator::P1(_) => None,
        }
    }

    /// Applies group `g`'s within-group operator `y_g = A_g * x_g` (compact preferred).
    pub(super) fn matvec_group(&self, g: usize, x_g: &[f64], y_g: &mut [f64]) {
        match self {
            Self::Full { ops, compact } => {
                if let Some(c) = compact[g].as_ref() {
                    c.matvec(x_g, y_g);
                } else {
                    matvec_within(&ops[g], None, x_g, y_g);
                }
            }
            Self::SteadyCompact(cs) => cs[g].matvec(x_g, y_g),
        }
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
    /// Cached cell-level sparsity pattern (`indptr`, `indices`) shared by all groups, populated
    /// even for steady-compact operators.
    pub(super) pattern_cell_csr: Option<SharedCellCsr>,
    /// Within-group storage (`Full` BSR/CSR + optional compact, or `SteadyCompact`).
    pub(super) within: WithinGroupStorage,
    /// `C7`-transposed adjoint parts, built on the first adjoint use: forward-only workloads
    /// (burnup, coupled TH, transients, perturbation solves) never pay for the transposes.
    pub(super) adjoint: OnceLock<AdjointParts>,
    /// Forward within-group preconditioners, factored lazily on the first forward group solve:
    /// transient steps solve only the time-shifted operator, which carries its own factors.
    pub(super) preconds: OnceLock<Vec<WithinGroupPrecond>>,
    /// Adjoint (`M^T`) preconditioners, factored lazily on the first adjoint solve so forward-only
    /// workloads (burnup, coupled TH) never pay for a second set of factorizations.
    pub(super) preconds_t: OnceLock<Vec<WithinGroupPrecond>>,
    pub(super) precond_kind: PrecondKind,
    /// Contiguous inter-group (`src != dst`) per-state `S_0` scattering indexed by cell state.
    pub(super) scat_flat: StateScatter,
    /// Lazily expanded cell-level `FlatScatter` materialized only when `flat_scatter_parts` runs.
    pub(super) flat_cache: OnceLock<FlatScatter>,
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

/// State-indexed inter-group off-diagonal (`g' != g`) scattering CSR storing one matrix per
/// unique XS state (`O(n_states)` memory and transpose cost) plus `cell_to_state`.
#[derive(Clone, Debug, Default)]
pub struct StateScatter {
    pub(super) cell_to_state: Vec<u32>,
    pub(super) state_indptr: Vec<u32>,
    pub(super) state_other: Vec<u32>,
    pub(super) state_values: Vec<f64>,
}

impl StateScatter {
    // constructors
    /// Builds the state-indexed off-diagonal (`g' != g`) scattering CSR from `xs`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if scatter CSR indices overflow `u32`.
    pub fn build(xs: &MacroXsField) -> Result<Self, NeutronicsError> {
        let n_groups = xs.n_groups;
        let s0_states = xs.state_sig_s0();
        let mut total_nnz = 0_usize;
        for mat in s0_states {
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for &col in &mat.indices[rs..re] {
                        if u32_to_usize(col) != g {
                            total_nnz += 1;
                        }
                    }
                }
            }
        }
        let mut state_indptr = Vec::with_capacity(s0_states.len() * n_groups + 1);
        state_indptr.push(0_u32);
        let mut state_other = Vec::with_capacity(total_nnz);
        let mut state_values = Vec::with_capacity(total_nnz);
        for mat in s0_states {
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for (&c, &v) in
                        mat.indices[rs..re].iter().zip(mat.values[rs..re].iter())
                    {
                        if u32_to_usize(c) != g {
                            state_other.push(c);
                            state_values.push(v);
                        }
                    }
                }
                state_indptr.push(usize_to_u32(state_other.len())?);
            }
        }
        Ok(Self {
            cell_to_state: xs.cell_to_state().to_vec(),
            state_indptr,
            state_other,
            state_values,
        })
    }

    // functions
    /// Returns a borrowed read-only [`StateScatterView`] over this state scatter table.
    #[must_use]
    pub fn view(&self) -> StateScatterView<'_> {
        StateScatterView {
            cell_to_state: &self.cell_to_state,
            state_indptr: &self.state_indptr,
            state_other: &self.state_other,
            state_values: &self.state_values,
        }
    }

    /// Returns `true` when there are no off-diagonal inter-group scattering entries.
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.state_other.is_empty()
    }

    /// Off-diagonal entries `(g', value)` of row `(cell, g)`.
    #[inline]
    pub(super) fn row(&self, cell: usize, g: usize, n_groups: usize) -> (&[u32], &[f64]) {
        let s = u32_to_usize(self.cell_to_state[cell]);
        let (rs, re) = csr_row_range(&self.state_indptr, s * n_groups + g);
        (&self.state_other[rs..re], &self.state_values[rs..re])
    }

    /// Transposes each unique state's off-diagonal scattering matrix (`O(n_states)` work).
    pub(super) fn transpose_states(
        &self,
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let n_rows = self.state_indptr.len().saturating_sub(1);
        if n_groups == 0 || !n_rows.is_multiple_of(n_groups) {
            return Err(NeutronicsError::InvalidInput(
                "state scatter row count mismatch".to_string(),
            ));
        }
        let n_states = n_rows / n_groups;
        let mut state_indptr = Vec::with_capacity(n_rows + 1);
        state_indptr.push(0_u32);
        let mut state_other = Vec::with_capacity(self.state_other.len());
        let mut state_values = Vec::with_capacity(self.state_values.len());
        let mut counts = vec![0_usize; n_groups];
        let mut slots = vec![0_usize; n_groups];
        for s in 0..n_states {
            counts.fill(0);
            for dst in 0..n_groups {
                let (rs, re) = csr_row_range(&self.state_indptr, s * n_groups + dst);
                for &src in &self.state_other[rs..re] {
                    let src = u32_to_usize(src);
                    let c = counts.get_mut(src).ok_or_else(|| {
                        NeutronicsError::InvalidInput(format!(
                            "state {s} scatter source group {src} >= {n_groups}"
                        ))
                    })?;
                    *c += 1;
                }
            }
            let mut acc = state_other.len();
            for (slot, &c) in slots.iter_mut().zip(&counts) {
                *slot = acc;
                acc += c;
                state_indptr.push(usize_to_u32(acc)?);
            }
            state_other.resize(acc, 0);
            state_values.resize(acc, 0.0);
            for dst in 0..n_groups {
                let (rs, re) = csr_row_range(&self.state_indptr, s * n_groups + dst);
                for (&src, &v) in self.state_other[rs..re]
                    .iter()
                    .zip(&self.state_values[rs..re])
                {
                    let slot = &mut slots[u32_to_usize(src)];
                    state_other[*slot] = usize_to_u32(dst)?;
                    state_values[*slot] = v;
                    *slot += 1;
                }
            }
        }
        Ok(Self {
            cell_to_state: self.cell_to_state.clone(),
            state_indptr,
            state_other,
            state_values,
        })
    }

    /// Expands this state-indexed CSR into a legacy per-cell [`FlatScatter`].
    pub(super) fn to_flat(
        &self,
        n_groups: usize,
    ) -> Result<FlatScatter, NeutronicsError> {
        let nc = self.cell_to_state.len();
        let mut state_nnz = Vec::with_capacity(
            self.state_indptr.len().saturating_sub(1) / n_groups.max(1),
        );
        let n_states = self.state_indptr.len().saturating_sub(1) / n_groups.max(1);
        for s in 0..n_states {
            let base = s * n_groups;
            let nnz = u32_to_usize(self.state_indptr[base + n_groups])
                .saturating_sub(u32_to_usize(self.state_indptr[base]));
            state_nnz.push(nnz);
        }
        let total_nnz: usize = self
            .cell_to_state
            .iter()
            .map(|&s| state_nnz[u32_to_usize(s)])
            .sum();
        let mut indptr = Vec::with_capacity(nc * n_groups + 1);
        indptr.push(0_u32);
        let mut other = Vec::with_capacity(total_nnz);
        let mut values = Vec::with_capacity(total_nnz);
        for &s_u32 in &self.cell_to_state {
            let s = u32_to_usize(s_u32);
            for g in 0..n_groups {
                let (rs, re) = csr_row_range(&self.state_indptr, s * n_groups + g);
                other.extend_from_slice(&self.state_other[rs..re]);
                values.extend_from_slice(&self.state_values[rs..re]);
                indptr.push(usize_to_u32(other.len())?);
            }
        }
        Ok(FlatScatter {
            indptr,
            other,
            values,
        })
    }
}

/// Borrowed read-only view over state-indexed inter-group off-diagonal scattering CSR tables.
#[derive(Clone, Copy, Debug)]
pub struct StateScatterView<'a> {
    /// Unique scattering state index for each cell (`len == n_cells`).
    pub cell_to_state: &'a [u32],
    /// State CSR row pointers of length `n_states * n_groups + 1`.
    pub state_indptr: &'a [u32],
    /// Source/destination group indices per off-diagonal state entry.
    pub state_other: &'a [u32],
    /// Macroscopic scattering cross-section values `[1/cm]`.
    pub state_values: &'a [f64],
}

/// Flattened inter-group scattering: one CSR over rows `cell * G + g` holding only the
/// off-diagonal (`g' != g`) entries of the per-cell `G x G` matrices, in their original order.
#[derive(Clone, Debug, Default)]
pub(super) struct FlatScatter {
    pub(super) indptr: Vec<u32>,
    pub(super) other: Vec<u32>,
    pub(super) values: Vec<f64>,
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

/// Expands a state-indexed `[n_states * stride]` array to cell-major `[n_cells * stride]`,
/// parallelizing across cells when `n_cells * stride >= 65_536`.
pub(super) fn expand_state_array_par(
    xs: &MacroXsField,
    state_arr: &[f64],
    stride: usize,
) -> Vec<f64> {
    if stride == 0 || xs.n_cells.saturating_mul(stride) < 65_536 {
        return xs.expand_state_array(state_arr, stride);
    }
    let mut out = vec![0.0_f64; xs.n_cells * stride];
    out.par_chunks_mut(stride).enumerate().for_each(|(i, dst)| {
        let off = xs.state_of_cell(i) * stride;
        dst.copy_from_slice(&state_arr[off..off + stride]);
    });
    out
}

// - constants section                                                                - //

/// Cells per parallel block of the group-sweep scatter-source and scalar-flux kernels.
pub(super) const SWEEP_CELL_BLOCK: usize = 4_096;

// - structures section                                                               - //

/// `C7`-transposed adjoint parts of a [`MultiGroupOperator`]: within-group `M_g^T`, their compact
/// `SP3` forms, and the state-indexed inter-group `S_0^T` (rows `(state, src)`).
#[derive(Clone, Debug)]
pub(super) struct AdjointParts {
    pub(super) within_group: Vec<WithinGroupOperator>,
    pub(super) compact: Vec<Option<CompactSp3>>,
    pub(super) scat_flat: StateScatter,
    pub(super) flat_cache: OnceLock<FlatScatter>,
}

impl AdjointParts {
    // constructors
    pub(super) fn build(
        within_group: &[WithinGroupOperator],
        scat_flat: &StateScatter,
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
            scat_flat: scat_flat.transpose_states(ng)?,
            flat_cache: OnceLock::new(),
        })
    }
}

/// Per-group assembly output collected across parallel group workers.
pub(super) struct GroupAsmEntry {
    op_g: WithinGroupOperator,
    compact_g: Option<CompactSp3>,
    wg_ns: u64,
}

// - functions section                                                                - //

/// Assembles one within-group operator and its optional [`CompactSp3`] representation.
pub(super) fn assemble_group_entry(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    sig_s0_diag: &[f64],
    g: usize,
    pattern: &MeshSparsityPattern,
    record_prof: bool,
) -> Result<GroupAsmEntry, NeutronicsError> {
    let t0 = record_prof.then(Instant::now);
    let op_g = assemble_within_group_with_pattern_prevalidated_diag(
        mode,
        mesh,
        xs,
        sig_s0_diag,
        g,
        pattern,
    )?;
    let compact_g = match &op_g {
        WithinGroupOperator::Sp3(m) => {
            CompactSp3::from_bsr_with_shared_pattern(m, pattern)?
        }
        WithinGroupOperator::P1(_) => None,
    };
    let wg_ns = t0.map_or(0, elapsed_ns);

    Ok(GroupAsmEntry {
        op_g,
        compact_g,
        wg_ns,
    })
}

/// Factors the forward within-group preconditioners, in parallel across groups for large meshes.
pub(super) fn build_forward_preconds(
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

// - types section                                                                    - //

/// Paired per-group within-group operators and optional compact `SP3` views.
pub(super) type WithinGroupBundle = (Vec<WithinGroupOperator>, Vec<Option<CompactSp3>>);

// - functions section                                                                - //

/// Factors the adjoint within-group preconditioners (cloning the forward factor whenever the
/// transposed operator is bitwise identical), in parallel across groups for large meshes.
pub(super) fn build_adjoint_preconds(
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
pub(super) fn assemble_all_groups_bundle(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    pattern: &MeshSparsityPattern,
    prof: Option<&mut AssembleProfile>,
) -> Result<(WithinGroupBundle, bool), NeutronicsError> {
    let (sig_s0_diag, has_upscatter) =
        validate_mesh_and_xs_all_groups(mesh, xs, pattern)?;
    let ng = xs.n_groups;
    let nc = xs.n_cells;
    let record_prof = prof.is_some();
    let t_wall = record_prof.then(Instant::now);
    let use_par = ng >= 2 && nc >= 1_000;
    let entries: Vec<GroupAsmEntry> = if use_par {
        (0..ng)
            .into_par_iter()
            .map(|g| {
                assemble_group_entry(
                    mode,
                    mesh,
                    xs,
                    &sig_s0_diag,
                    g,
                    pattern,
                    record_prof,
                )
            })
            .collect::<Result<Vec<_>, NeutronicsError>>()?
    } else {
        (0..ng)
            .map(|g| {
                assemble_group_entry(
                    mode,
                    mesh,
                    xs,
                    &sig_s0_diag,
                    g,
                    pattern,
                    record_prof,
                )
            })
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
    Ok(((within_group, compact), has_upscatter))
}

// - structures section                                                               - //

/// Reusable scratch buffers for multi-group Gauss-Seidel / within-group `PCG` sweeps.
#[derive(Default)]
pub(crate) struct GroupSweepWorkspace {
    pub(crate) x: Vec<f64>,
    pub(super) group_rhs: Vec<f64>,
    pub(super) phi0_cell: Vec<f64>,
    pub(super) phi_scratch: Vec<f64>,
    pub(super) res_buf: Vec<f64>,
    pub(super) pcg_ws: PcgWorkspace,
}

impl GroupSweepWorkspace {
    // functions
    pub(super) fn ensure(
        &mut self,
        total: usize,
        dof_g: usize,
        n_cells: usize,
        n_groups: usize,
    ) {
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
    /// Cell-level sparsity pattern `(indptr, indices)` the operator was assembled on: a verbatim
    /// copy of the mesh's [`crate::sp3::MeshSparsityPattern`], shared by every group (`None` for an
    /// operator without groups).
    #[must_use]
    pub fn cell_pattern(&self) -> Option<(&[u32], &[u32])> {
        if let Some((ip, ix)) = self.pattern_cell_csr.as_ref() {
            return Some((ip.as_ref(), ix.as_ref()));
        }
        self.within.first_pattern()
    }

    /// Forward within-group preconditioners, factored on first use (thread-safe; a racing
    /// duplicate build is discarded).
    pub(super) fn forward_preconds(
        &self,
    ) -> Result<&[WithinGroupPrecond], NeutronicsError> {
        let ops = self.within.full_ops("forward_preconds")?;
        if let Some(p) = self.preconds.get() {
            return Ok(p);
        }
        let built = build_forward_preconds(ops, self.precond_kind, self.n_cells)?;
        let _ = self.preconds.set(built);
        self.preconds.get().map(Vec::as_slice).ok_or_else(|| {
            NeutronicsError::NonConverged(
                "forward preconditioner cache unset".to_string(),
            )
        })
    }

    /// `C7`-transposed adjoint parts, built on first use (thread-safe; a racing duplicate build
    /// is discarded).
    pub(super) fn adjoint_parts(&self) -> Result<&AdjointParts, NeutronicsError> {
        let ops = self.within.full_ops("adjoint_parts")?;
        if let Some(a) = self.adjoint.get() {
            return Ok(a);
        }
        let built = AdjointParts::build(ops, &self.scat_flat, self.n_cells)?;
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
        let ops = self.within.full_ops("within_group_self_adjoint")?;
        let adj = self.adjoint_parts()?;
        Ok(adj
            .within_group
            .iter()
            .zip(ops)
            .all(|(t, f)| within_near_equal(f, t)))
    }

    /// Adjoint within-group preconditioners, factored on first use (thread-safe; a racing
    /// duplicate build is discarded).
    pub(super) fn adjoint_preconds(
        &self,
    ) -> Result<&[WithinGroupPrecond], NeutronicsError> {
        let ops = self.within.full_ops("adjoint_preconds")?;
        if let Some(p) = self.preconds_t.get() {
            return Ok(p);
        }
        let built = build_adjoint_preconds(
            ops,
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

    /// State-indexed CSR scatter slices returned by [`Self::state_scatter_parts`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if lazy adjoint assembly fails.
    pub fn state_scatter_parts(
        &self,
        adjoint: bool,
    ) -> Result<StateScatterView<'_>, NeutronicsError> {
        let scat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        Ok(StateScatterView {
            cell_to_state: &scat.cell_to_state,
            state_indptr: &scat.state_indptr,
            state_other: &scat.state_other,
            state_values: &scat.state_values,
        })
    }

    /// Flattened CSR scatter slices `(indptr, other, values)` returned by [`Self::flat_scatter_parts`].
    /// Materialized lazily on first call.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if lazy adjoint assembly or scatter expansion fails.
    pub fn flat_scatter_parts(
        &self,
        adjoint: bool,
    ) -> Result<FlatScatterView<'_>, NeutronicsError> {
        let (scat, cache) = if adjoint {
            let adj = self.adjoint_parts()?;
            (&adj.scat_flat, &adj.flat_cache)
        } else {
            (&self.scat_flat, &self.flat_cache)
        };
        let flat = if let Some(f) = cache.get() {
            f
        } else {
            let built = scat.to_flat(self.n_groups)?;
            let _ = cache.set(built);
            cache.get().ok_or_else(|| {
                NeutronicsError::NonConverged("flat scatter cache unset".to_string())
            })?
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
        for g in 0..self.n_groups {
            let pg = &phi[g * dof_g..(g + 1) * dof_g];
            match &self.within {
                WithinGroupStorage::Full { ops, .. } => {
                    let Some(wg) = ops.get(g) else { continue };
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
                WithinGroupStorage::SteadyCompact(cs) => {
                    let Some(c) = cs.get(g) else { continue };
                    let cv = c.as_view();
                    for i in 0..self.n_cells {
                        let (s, e) = csr_row_range(cv.off_ptr, i);
                        let m_split = u32_to_usize(cv.lower_end[i]);
                        let (mut a0, mut a1) = (0.0_f64, 0.0_f64);
                        for k in s..m_split {
                            let col = u32_to_usize(cv.off_cols[k]);
                            let v = cv.off_vals[k];
                            a0 += v[0].abs() * pg[2 * col].abs();
                            a1 += v[1].abs() * pg[2 * col + 1].abs();
                        }
                        let d = cv.diag[i];
                        let x0 = pg[2 * i].abs();
                        let x1 = pg[2 * i + 1].abs();
                        a0 += d[0].abs() * x0 + d[1].abs() * x1;
                        a1 += d[2].abs() * x0 + d[3].abs() * x1;
                        for k in m_split..e {
                            let col = u32_to_usize(cv.off_cols[k]);
                            let v = cv.off_vals[k];
                            a0 += v[0].abs() * pg[2 * col].abs();
                            a1 += v[1].abs() * pg[2 * col + 1].abs();
                        }
                        sum_sq += a0 * a0 + a1 * a1;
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

    /// Assembles a steady-state forward `SP3` operator directly into [`CompactSp3`] matrices
    /// (bypassing full `2x2` BSR allocation) and expands only `nu_sig_f` and `chi`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `pattern`, `mesh`, or `xs` fail validation, `MmsFlux`
    /// boundary faces are present, or `pattern` lacks a valid `C18` compact layout.
    pub fn assemble_steady_compact_with_pattern(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        precond: PrecondKind,
        pattern: &MeshSparsityPattern,
    ) -> Result<Self, NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = xs.n_groups;
        let i_del = xs.delayed_groups;
        if nc == 0 || ng == 0 {
            return Err(NeutronicsError::InvalidInput(
                "MultiGroupOperator requires n_cells > 0 and n_groups > 0".to_string(),
            ));
        }
        if xs.n_cells != nc || xs.validate_shapes().is_err() {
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
        let (sig_s0_diag, has_upscatter) =
            validate_mesh_and_xs_all_groups(mesh, xs, pattern)?;
        let use_par = ng >= 2 && nc >= 1_000;
        let compacts: Vec<CompactSp3> = if use_par {
            (0..ng)
                .into_par_iter()
                .map(|g| {
                    assemble_compact_sp3_with_pattern_no_rhs(
                        mesh,
                        xs,
                        &sig_s0_diag,
                        g,
                        pattern,
                    )
                })
                .collect::<Result<Vec<_>, NeutronicsError>>()?
        } else {
            (0..ng)
                .map(|g| {
                    assemble_compact_sp3_with_pattern_no_rhs(
                        mesh,
                        xs,
                        &sig_s0_diag,
                        g,
                        pattern,
                    )
                })
                .collect::<Result<Vec<_>, NeutronicsError>>()?
        };
        let scat_flat = StateScatter::build(xs)?;
        Ok(Self {
            mode: TransportMode::TransportSp3,
            n_cells: nc,
            n_groups: ng,
            delayed_groups: i_del,
            cell_volumes: mesh.cell_volumes().to_vec(),
            pattern_cell_csr: Some((pattern.indptr_arc(), pattern.indices_arc())),
            within: WithinGroupStorage::SteadyCompact(compacts),
            adjoint: OnceLock::new(),
            preconds: OnceLock::new(),
            preconds_t: OnceLock::new(),
            precond_kind: precond,
            scat_flat,
            flat_cache: OnceLock::new(),
            has_upscatter,
            nu_sig_f: expand_state_array_par(xs, xs.state_nu_sig_f(), ng),
            chi: expand_state_array_par(xs, xs.state_chi(), ng),
            chi_p: Vec::new(),
            chi_d: Vec::new(),
            beta_i: Vec::new(),
            inv_vel: Vec::new(),
            kappa_prompt_sig_f: Vec::new(),
            kappa_decay_sig_f: Vec::new(),
        })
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

    pub(super) fn assemble_impl(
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
        if xs.n_cells != nc || xs.validate_shapes().is_err() {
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

        let ((within_group, compact), has_upscatter) =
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
        let scat_flat = StateScatter::build(xs)?;
        if let (Some(p), Some(s)) = (prof, t_scat) {
            p.scatter_transpose_ns = p.scatter_transpose_ns.saturating_add(elapsed_ns(s));
        }

        Ok(Self {
            mode,
            n_cells: nc,
            n_groups: ng,
            delayed_groups: i_del,
            cell_volumes: mesh.cell_volumes().to_vec(),
            pattern_cell_csr: Some((pattern.indptr_arc(), pattern.indices_arc())),
            within: WithinGroupStorage::Full {
                ops: within_group,
                compact,
            },
            adjoint: OnceLock::new(),
            preconds,
            preconds_t: OnceLock::new(),
            precond_kind: precond,
            scat_flat,
            flat_cache: OnceLock::new(),
            has_upscatter,
            nu_sig_f: expand_state_array_par(xs, xs.state_nu_sig_f(), ng),
            chi: expand_state_array_par(xs, xs.state_chi(), ng),
            chi_p: expand_state_array_par(xs, xs.state_chi_p(), ng),
            chi_d: expand_state_array_par(xs, xs.state_chi_d(), i_del * ng),
            beta_i: expand_state_array_par(xs, xs.state_beta_i(), i_del),
            inv_vel: expand_state_array_par(xs, xs.state_inv_vel(), ng),
            kappa_prompt_sig_f: expand_state_array_par(
                xs,
                xs.state_kappa_prompt_sig_f(),
                ng,
            ),
            kappa_decay_sig_f: expand_state_array_par(
                xs,
                xs.state_kappa_decay_sig_f(),
                ng,
            ),
        })
    }

    #[inline]
    pub(super) fn add_isotropic_source(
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
    pub(super) fn scalar_flux_all_into(&self, x: &[f64], phi: &mut Vec<f64>) {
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
    pub(super) fn scalar_flux_all(&self, x: &[f64]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(self.n_groups * self.n_cells);
        self.scalar_flux_all_into(x, &mut phi);
        phi
    }

    /// Adds `q` as an isotropic source in cell `i` of the group block starting at `g_off`
    /// (same arithmetic as [`Self::add_isotropic_source`]).
    #[inline]
    pub(super) fn add_source_at(&self, y: &mut [f64], g_off: usize, i: usize, q: f64) {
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
    /// using the state-indexed scattering `flat` and precomputed scalar fluxes `phi`.
    pub(super) fn add_flat_scatter(
        &self,
        flat: &StateScatter,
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
                self.within.matvec_group(g, &x[s..s + dof_g], y_g);
            });
        } else {
            for g in 0..self.n_groups {
                let s = g * dof_g;
                let e = s + dof_g;
                self.within.matvec_group(g, &x[s..e], &mut y[s..e]);
            }
        }
        if !self.scat_flat.is_empty() {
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
        if self.n_groups >= 4 && self.n_cells >= 256 {
            y.par_chunks_mut(dof_g).enumerate().for_each(|(g, y_g)| {
                let s = g * dof_g;
                matvec_within(
                    &adj.within_group[g],
                    adj.compact[g].as_ref(),
                    &x[s..s + dof_g],
                    y_g,
                );
            });
        } else {
            for (g, wgt) in adj.within_group.iter().enumerate().take(self.n_groups) {
                let s = g * dof_g;
                let e = s + dof_g;
                matvec_within(wgt, adj.compact[g].as_ref(), &x[s..e], &mut y[s..e]);
            }
        }
        if !adj.scat_flat.is_empty() {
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
    pub(super) fn apply_f_impl(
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
        if self.beta_i.len() != self.n_cells * self.delayed_groups
            || self.chi_d.len() != self.n_cells * self.delayed_groups * self.n_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_f_delayed_i requires full kinetics/power operator tables"
                    .to_string(),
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
        if self.beta_i.len() != self.n_cells * self.delayed_groups
            || self.chi_p.len() != self.n_cells * self.n_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_f_prompt requires full kinetics/power operator tables".to_string(),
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
        if self.beta_i.len() != self.n_cells * self.delayed_groups
            || self.chi_p.len() != self.n_cells * self.n_groups
            || self.chi_d.len() != self.n_cells * self.delayed_groups * self.n_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "apply_transient_fission requires full kinetics/power operator tables"
                    .to_string(),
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
        if self.chi_d.len() != self.n_cells * self.delayed_groups * self.n_groups {
            return Err(NeutronicsError::InvalidInput(
                "apply_precursor_emission requires full kinetics/power operator tables"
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
        if self.kappa_prompt_sig_f.len() != self.n_cells * self.n_groups
            || self.kappa_decay_sig_f.len() != self.n_cells * self.n_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "cell_prompt_and_decay_power requires full kinetics/power operator tables"
                    .to_string(),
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
        if self.inv_vel.len() != self.n_cells * self.n_groups {
            return Err(NeutronicsError::InvalidInput(
                "apply_v_inv_with_volumes requires full kinetics/power operator tables"
                    .to_string(),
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
    pub(super) fn accumulate_in_scatter_rhs_cell_cache(
        &self,
        flat: &StateScatter,
        g: usize,
        phi0_cell: &[f64],
        group_rhs: &mut [f64],
    ) {
        if flat.is_empty() {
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
    pub(super) fn update_phi0_cell_group(
        &self,
        x_g: &[f64],
        g: usize,
        phi0_cell: &mut [f64],
    ) {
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
    pub(super) fn init_phi0_cell_all(&self, x: &[f64], phi0_cell: &mut [f64]) {
        let dof_g = self.dof_per_group();
        for g in 0..self.n_groups {
            let g_off = g * dof_g;
            self.update_phi0_cell_group(&x[g_off..g_off + dof_g], g, phi0_cell);
        }
    }

    /// Within-group operator, compact product form, and preconditioner of group `g` (forward or
    /// `C7`-transposed adjoint).
    pub(super) fn group_system(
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
            let preconds = self.adjoint_preconds()?;
            let op = adj.within_group.get(g).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "adjoint group {g} missing within-group operator"
                ))
            })?;
            let compact = adj.compact.get(g).and_then(Option::as_ref);
            let precond = preconds.get(g).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "adjoint group {g} missing preconditioner"
                ))
            })?;
            (op, compact, precond)
        } else {
            let (ops, compacts) = self.within.full_parts("group_system")?;
            let preconds = self.forward_preconds()?;
            let op = ops.get(g).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "forward group {g} missing within-group operator"
                ))
            })?;
            let compact = compacts.get(g).and_then(Option::as_ref);
            let precond = preconds.get(g).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "forward group {g} missing preconditioner"
                ))
            })?;
            (op, compact, precond)
        })
    }

    /// Validates sweep RHS length, upscatter policy, and finiteness, returning `||rhs||_2`.
    pub(super) fn validate_group_sweep_inputs(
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
    pub(super) fn solve_group_sweep(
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
        self.within.sp3_bsr_at(g)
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

    /// Read-only zero-copy view of the `C18`-validated compact `SP3` operator for group `g`.
    #[must_use]
    pub fn within_group_sp3_compact(&self, g: usize) -> Option<CompactSp3View<'_>> {
        self.within.compact_at(g).map(CompactSp3::as_view)
    }

    /// Read-only zero-copy view of the `C7`-transposed, `C18`-validated compact `SP3` operator
    /// for group `g`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if lazy adjoint transpose assembly fails.
    pub fn within_group_sp3_compact_transpose(
        &self,
        g: usize,
    ) -> Result<Option<CompactSp3View<'_>>, NeutronicsError> {
        let adj = self.adjoint_parts()?;
        Ok(adj
            .compact
            .get(g)
            .and_then(|opt| opt.as_ref().map(CompactSp3::as_view)))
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
    pub(super) fn accumulate_offdiag_scatter_impl(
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
        if flat.is_empty() {
            return Ok(());
        }
        let mut phi0_cell = vec![0.0_f64; self.n_cells * self.n_groups];
        self.init_phi0_cell_all(flux, &mut phi0_cell);
        self.accumulate_in_scatter_rhs_cell_cache(flat, g, &phi0_cell, out);
        Ok(())
    }

    /// Computes cell-major scalar flux `phi_cell[i * ng + g]` so all energy groups of cell `i`
    /// are L1-cache-contiguous during scatter and fission dot products.
    pub(super) fn scalar_flux_cell_major(&self, x: &[f64]) -> Vec<f64> {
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
}
