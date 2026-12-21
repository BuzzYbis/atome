// SPDX-License-Identifier: MIT

//! 1-Group and 2-Group Optimally Damped Coarse-Mesh Finite Difference (`odCMFD`) acceleration
//! for multi-group `SP3` and `P1` FVM (and external nodal current) eigenvalue solves.

use atome_kernel::nodal::validate_coarse_group_map;

use crate::NeutronicsError;
use crate::eigen::{EigenSolution, GroupSweepWorkspace, MultiGroupOperator};

mod agg;
pub(crate) mod coarse_iter;
mod coarse_op;
mod collapse;
mod cycle;
mod mesh_cache;
pub(crate) mod resident;

pub use coarse_op::{CoarseCmfdOperator, condense_coarse_flux};
pub use collapse::{condense_cmfd_operator, condense_cmfd_operator_with_mode};
pub use cycle::{
    solve_adjoint_cmfd, solve_adjoint_cmfd_partitioned,
    solve_adjoint_cmfd_partitioned_with_sweeper, solve_adjoint_cmfd_with_sweeper,
    solve_eigenvalue_cmfd, solve_eigenvalue_cmfd_partitioned,
    solve_eigenvalue_cmfd_partitioned_with_sweeper, solve_eigenvalue_cmfd_with_sweeper,
};

#[allow(unused_imports, reason = "re-exported for sibling cmfd submodules")]
use coarse_op::{
    CoarseOpView, CoarseSolveWorkspace, CoarseWithin, solve_coarse_eigenvalue_ws,
};
#[allow(unused_imports, reason = "re-exported for sibling cmfd submodules")]
use collapse::{
    CellCollapseBuffers, assemble_coarse_group_within_into, canonicalize_sign,
    canonicalize_sign_meta, collapse_cell_xs_into, compute_boundary_aj,
    compute_interior_aj, fine_eigen_residual_ws, prolong_multiplicative,
    validate_eigen_tol,
};
#[allow(unused_imports, reason = "re-exported for sibling cmfd submodules")]
use cycle::{
    CMFD_NO_PROGRESS_CYCLES, CMFD_RESIDUAL_FLOOR, coarse_adaptive_schedule,
    restart_progress_on_failed_check, step_deltas, validate_cmfd_inputs,
    wielandt_fallback_solution,
};
#[allow(unused_imports, reason = "re-exported for sibling cmfd submodules")]
use mesh_cache::{
    CmfdMeshCache, CmfdMeshTopology, PRECOMPUTE_PAR_MIN_CELL_GROUPS, find_csr_slot,
};

// - enumerations section                                                             - //

/// Coarse-group energy condensation partitioning mode for CMFD acceleration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmfdGroupMode {
    /// Collapse all fine energy groups into a single coarse group (`G_c = 1`).
    OneGroup,
    /// Collapse fine energy groups into two coarse groups (`G_c = 2`):
    /// fast `[0..fast_split)` and epithermal/thermal `[fast_split..n_groups)`.
    TwoGroup {
        /// Number of fine groups assigned to the fast coarse group (`1 <= fast_split < n_groups`).
        fast_split: usize,
    },
}

// - structures section                                                               - //

/// Runtime configuration for 1-group / 2-group `odCMFD` eigenvalue acceleration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmfdConfig {
    /// Coarse-group partitioning (`OneGroup` or `TwoGroup { fast_split }`).
    pub group_mode: CmfdGroupMode,
    /// Optimal diffusive damping parameter `theta >= 0` (`D_od = D_C + theta * h / 4`).
    pub od_damping: f64,
    /// Number of fine-group Gauss-Seidel transport sweeps per CMFD cycle (`>= 1`).
    pub fine_sweeps_per_cycle: usize,
    /// Maximum number of outer CMFD cycles.
    pub max_cycles: usize,
    /// Maximum outer Wielandt iterations for each coarse CMFD eigensolve.
    pub coarse_max_outer: usize,
    /// Maximum inner Krylov iterations per coarse within-group solve.
    pub coarse_max_inner: usize,
    /// GMRES restart subspace dimension for shifted coarse Wielandt steps.
    pub coarse_gmres_restart: usize,
    /// Strict positivity floor guard for coarse scalar flux denominators.
    pub flux_floor: f64,
    /// Minimum multiplicative prolongation factor clamp (`> 0`).
    pub min_prolong_ratio: f64,
    /// Maximum multiplicative prolongation factor clamp (`> min_prolong_ratio`).
    pub max_prolong_ratio: f64,
    /// Whether to fall back to unaccelerated Wielandt if CMFD stalls or diverges.
    pub allow_wielandt_fallback: bool,
    /// Spatial aggregation: `1` = one coarse node per fine cell; `b >= 2` = every `b`
    /// consecutive fine cells form one coarse node (Creusot `C27` block map), e.g. the
    /// `cells_per_hex` triangles of one hexagon per axial layer of a `Tri(k)` Hex-Z mesh.
    pub spatial_block: usize,
    /// Fine-group power sweeps before the first coarse solve of a cold start (`>= 1`; a warm
    /// start skips them). One sweep from the flat guess leaves face currents far from any
    /// eigenmode: on the `919`-hexagon `Hex1` core the first 1G coarse solve then took `2,479`
    /// `BiCGSTAB` iterations (`21` breakdowns), against `19` after three sweeps.
    pub init_sweeps: usize,
}

impl Default for CmfdConfig {
    // required functions
    fn default() -> Self {
        Self {
            group_mode: CmfdGroupMode::OneGroup,
            od_damping: 0.05,
            fine_sweeps_per_cycle: 1,
            max_cycles: 150,
            coarse_max_outer: 100,
            coarse_max_inner: 500,
            coarse_gmres_restart: 20,
            flux_floor: 1.0e-30,
            min_prolong_ratio: 0.1,
            max_prolong_ratio: 10.0,
            allow_wielandt_fallback: true,
            spatial_block: 1,
            init_sweeps: 3,
        }
    }
}

/// Variable-size contiguous cell-to-node spatial partition (`C33`) for `1G-odCMFD` on hybrid
/// meshes (e.g. `PinCutoutHexZMesh` grouping homogenized and cutout assemblies into `919 x N_z`
/// assembly-level coarse nodes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpatialPartition {
    n_cells: usize,
    n_nodes: usize,
    node_indptr: Vec<usize>,
    cell_to_node: Vec<usize>,
}

impl SpatialPartition {
    // functions
    /// Builds and validates a `C33` CSR node partition covering `0..n_cells`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `node_indptr` violates strict monotonicity, empty
    /// nodes, or `n_cells` endpoint matching.
    pub fn try_new(
        n_cells: usize,
        node_indptr: Vec<usize>,
    ) -> Result<Self, NeutronicsError> {
        let n_nodes = node_indptr.len().saturating_sub(1);
        if !atome_kernel::aggregate::validate_node_indptr(n_cells, n_nodes, &node_indptr)
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "SpatialPartition failed Creusot C33 validate_node_indptr (n_cells={n_cells}, n_nodes={n_nodes})"
            )));
        }
        let mut cell_to_node = vec![0_usize; n_cells];
        if !atome_kernel::aggregate::build_cell_to_node(
            n_cells,
            n_nodes,
            &node_indptr,
            &mut cell_to_node,
        ) {
            return Err(NeutronicsError::InvalidInput(
                "SpatialPartition failed Creusot C33 build_cell_to_node".to_string(),
            ));
        }
        Ok(Self {
            n_cells,
            n_nodes,
            node_indptr,
            cell_to_node,
        })
    }

    /// Fine cell count `n_cells`.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Coarse node count `n_nodes`.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Strictly ascending CSR offsets (`len == n_nodes + 1`, `node_indptr[n_nodes] == n_cells`).
    #[must_use]
    pub fn node_indptr(&self) -> &[usize] {
        &self.node_indptr
    }

    /// Owning coarse node `a < n_nodes` for each fine cell `0..n_cells`.
    #[must_use]
    pub fn cell_to_node(&self) -> &[usize] {
        &self.cell_to_node
    }
}

/// Output of a CMFD-accelerated multi-group eigenvalue solve.
#[derive(Clone, Debug, PartialEq)]
pub struct CmfdEigenSolution {
    /// Converged eigenvalue, fine-group flux vector, cycle/iteration count, and final residual.
    pub solution: EigenSolution,
    /// Number of CMFD coarse acceleration cycles executed.
    pub cmfd_cycles: usize,
    /// Total number of fine-group multi-group Gauss-Seidel sweeps executed.
    pub fine_sweeps: usize,
    /// Cumulative wall-clock nanoseconds spent in coarse CMFD condensation, assembly, and solve.
    pub cmfd_wall_ns: u64,
    /// Cumulative wall-clock nanoseconds spent in fine-group sweeps and residual/fission work.
    pub fine_wall_ns: u64,
}

/// Contiguous monotonic fine-to-coarse group mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoarseGroupMap {
    /// Number of fine energy groups.
    pub n_fine: usize,
    /// Number of coarse energy groups (`1` or `2`).
    pub n_coarse: usize,
    /// Monotonic coarse group index `fine_to_coarse[g] < n_coarse` for each fine group `g`.
    pub fine_to_coarse: Vec<usize>,
    /// Inclusive-start / exclusive-end `(g_start, g_end)` bounds for each coarse group.
    pub coarse_bounds: Vec<(usize, usize)>,
}

impl CoarseGroupMap {
    // constructors
    /// Constructs a contiguous monotonic mapping from `n_groups` fine groups according to `mode`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `n_groups == 0` or `fast_split` is out of `1..n_groups`.
    pub fn build(n_groups: usize, mode: CmfdGroupMode) -> Result<Self, NeutronicsError> {
        if n_groups == 0 {
            return Err(NeutronicsError::InvalidInput(
                "CoarseGroupMap requires n_groups >= 1".to_string(),
            ));
        }
        let (n_coarse, fine_to_coarse, coarse_bounds) = match mode {
            CmfdGroupMode::OneGroup => {
                (1_usize, vec![0_usize; n_groups], vec![(0, n_groups)])
            }
            CmfdGroupMode::TwoGroup { fast_split } => {
                if n_groups < 2 || fast_split == 0 || fast_split >= n_groups {
                    return Err(NeutronicsError::InvalidInput(format!(
                        "TwoGroup fast_split={fast_split} must satisfy 1 <= fast_split < n_groups ({n_groups})"
                    )));
                }
                let mut map = Vec::with_capacity(n_groups);
                for g in 0..n_groups {
                    map.push(usize::from(g >= fast_split));
                }
                (2_usize, map, vec![(0, fast_split), (fast_split, n_groups)])
            }
        };
        if !validate_coarse_group_map(&fine_to_coarse, n_coarse) {
            return Err(NeutronicsError::InvalidInput(
                "C24 validate_coarse_group_map rejected group collapse".to_string(),
            ));
        }
        Ok(Self {
            n_fine: n_groups,
            n_coarse,
            fine_to_coarse,
            coarse_bounds,
        })
    }
}

/// Precomputed CSR matrix slots and geometric coefficients for one interior mesh face.
#[derive(Clone, Copy, Debug)]
struct InteriorFaceSlot {
    f_idx: usize,
    owner: usize,
    neighbor: usize,
    k_ii: usize,
    k_jj: usize,
    k_ij: usize,
    k_ji: usize,
    area: f64,
    d_own: f64,
    d_nei: f64,
}

/// Precomputed CSR diagonal slot and Marshak table index for one boundary mesh face.
#[derive(Clone, Copy, Debug)]
struct BoundaryFaceSlot {
    f_idx: usize,
    owner: usize,
    k_ii: usize,
    area: f64,
    bnd_idx: usize,
}

// - enumerations section                                                             - //

/// Which eigenproblem a CMFD solve accelerates.
///
/// The within-group `SP3` (`times-5` scaled) and `P1` blocks are symmetric and the scalar-flux
/// extraction `(1, -2)` equals the source injection, so `M^T phi* = (1/k) F^T phi*` is again a
/// forward-form multigroup problem with transposed scattering `S_0^T` and swapped spectrum and
/// production (`F^T = nu_sig_f chi^T`). [`Direction::Adjoint`] runs the unchanged machinery on
/// that transposed problem: adjoint group sweeps, `F^T` sources, transposed collapse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Forward,
    Adjoint,
}

impl Direction {
    // functions
    fn is_adjoint(self) -> bool {
        self == Self::Adjoint
    }

    /// `y = F x` (forward) or `y = F^T x` (adjoint).
    fn apply_f_into(
        self,
        op: &MultiGroupOperator,
        x: &[f64],
        scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        match self {
            Self::Forward => op.apply_f_into(x, scratch, y),
            Self::Adjoint => op.apply_f_transpose_into(x, scratch, y),
        }
    }

    /// `y = M x` (forward) or `y = M^T x` (adjoint).
    fn apply_m_into(
        self,
        op: &MultiGroupOperator,
        x: &[f64],
        scratch: &mut Vec<f64>,
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        match self {
            Self::Forward => op.apply_m_into(x, scratch, y),
            Self::Adjoint => op.apply_m_transpose_into(x, scratch, y),
        }
    }

    /// Allocating `F x` / `F^T x`.
    fn apply_f(
        self,
        op: &MultiGroupOperator,
        x: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        match self {
            Self::Forward => op.apply_f(x),
            Self::Adjoint => op.apply_f_transpose(x),
        }
    }
}

// - traits section                                                                   - //

/// Pluggable multi-group within-group transport sweep (`M^{-1} rhs` or `M^{-T} rhs`)
/// used by `odCMFD` acceleration ([`CpuFineGroupSweeper`] by default; GPU BSR PCG under `--features cuda`).
pub trait FineGroupSweeper {
    // required functions
    /// Solves one fine multi-group Gauss-Seidel sweep into `x_out` (same length as `rhs`).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if any within-group linear solve fails or dimensions mismatch.
    fn sweep_into(
        &mut self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        x_out: &mut [f64],
    ) -> Result<(), NeutronicsError>;
}

// - structures section                                                               - //

/// Default pure-Rust CPU multi-group sweep implementation delegating to [`MultiGroupOperator`].
#[derive(Default)]
pub struct CpuFineGroupSweeper {
    ws: GroupSweepWorkspace,
}

impl CpuFineGroupSweeper {
    // constructors
    /// Creates a reusable CPU multi-group transport sweeper.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for CpuFineGroupSweeper {
    // required functions
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuFineGroupSweeper")
            .finish_non_exhaustive()
    }
}

impl FineGroupSweeper for CpuFineGroupSweeper {
    // required functions
    fn sweep_into(
        &mut self,
        op: &MultiGroupOperator,
        adjoint: bool,
        rhs: &[f64],
        inner_cfg: (f64, bool, usize),
        x_init: Option<&[f64]>,
        x_out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        if x_out.len() != rhs.len() {
            return Err(NeutronicsError::InvalidInput(
                "CpuFineGroupSweeper x_out length mismatch".to_string(),
            ));
        }
        op.solve_group_sweep_into(adjoint, rhs, inner_cfg, x_init, &mut self.ws, None)?;
        x_out.copy_from_slice(&self.ws.x);
        Ok(())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    /// Replays the progress record over `(dq, failed check residual)` cycles and returns the cycle
    /// at which the no-progress fallback fires.
    fn fallback_cycle(cycles: &[(f64, Option<f64>)]) -> Option<usize> {
        let (mut best_dq, mut best_cycle, mut best_check_res) =
            (f64::INFINITY, 0, f64::INFINITY);
        for (i, &(dq, failed_check)) in cycles.iter().enumerate() {
            let n = i + 1;
            if dq < best_dq {
                best_dq = dq;
                best_cycle = n;
            }
            if let Some(res) = failed_check {
                restart_progress_on_failed_check(
                    res,
                    &mut best_check_res,
                    &mut best_dq,
                    &mut best_cycle,
                    n,
                );
            }
            if n >= best_cycle + CMFD_NO_PROGRESS_CYCLES {
                return Some(n);
            }
        }
        None
    }

    #[test]
    fn a_stagnant_warm_start_check_does_not_latch_the_progress_record() {
        // Round-off first cycle (failed check), then a geometric decay to the gate.
        let mut cycles = vec![(2.4e-16, Some(4.5e-7))];
        cycles.extend((1..=13_i32).map(|i| (1.1e-6 * 0.35_f64.powi(i), None)));
        assert_eq!(fallback_cycle(&cycles), None);
    }

    #[test]
    fn a_residual_stuck_above_the_gate_still_falls_back() {
        // Every cycle a failed check at the same floor, with round-off deltas that set no new best:
        // only the first check restarts the record, which the second cycle's `dq` then holds.
        let cycles = vec![(1.0e-16, Some(3.0e-11)); 40];
        assert_eq!(fallback_cycle(&cycles), Some(2 + CMFD_NO_PROGRESS_CYCLES));
    }
}
