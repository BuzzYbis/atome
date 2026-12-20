// SPDX-License-Identifier: MIT

//! 1-Group and 2-Group Optimally Damped Coarse-Mesh Finite Difference (`odCMFD`) acceleration
//! for multi-group `SP3` and `P1` FVM (and external nodal current) eigenvalue solves.

use crate::NeutronicsError;
use std::time::Instant;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_kernel::csr::csr_row_range;
use atome_kernel::damping::{
    damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_kernel::nodal::validate_coarse_group_map;
use atome_kernel::stall::{failed_check_restarts, no_progress, progress_best_cycle};
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};

use rayon::prelude::*;

use crate::coarse_krylov::{
    CsrPattern, DiagShift, PivotRule, SlabIluPlan, XrUpdate, apply_ilu0_slabs, axpy,
    dot_tt_ts, factor_ilu0_slabs, pdot, residual_into, update_p, update_s, update_x_r,
};
use crate::eigen::{
    EigenConfig, EigenSolution, FvmNeutronicsSolver, GroupSweepWorkspace,
    MultiGroupOperator,
};
use crate::krylov::{PAR_CELL_THRESHOLD, dot, eisenstat_walker_tol, elapsed_ns};

mod agg;
pub(crate) mod coarse_iter;
pub(crate) mod resident;
use crate::sp3::{MeshSparsityPattern, TransportMode};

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

/// Precomputed mesh sparsity slots and fine-group face transmissibilities / Marshak boundary tables.
#[derive(Clone, Debug)]
struct CmfdMeshCache {
    n_cells: usize,
    n_faces: usize,
    n_groups: usize,
    mode: TransportMode,
    cell_volumes: Vec<f64>,
    bz2: f64,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    /// Slab partition and in-slab row windows of the coarse pattern (`C26`).
    ilu_plan: SlabIluPlan,
    interior_faces: Vec<InteriorFaceSlot>,
    boundary_faces: Vec<BoundaryFaceSlot>,
    /// Face-major `[int_idx * n_groups + g]` interior harmonic transmissibilities.
    fine_tau0_fm: Vec<f64>,
    /// Boundary-major `[bnd_idx * n_groups + g]` boundary Marshak `[h00, h02]` entries.
    fine_bnd_h_fm: Vec<[f64; 2]>,
    /// Pre-collapsed per-cell scattering column sums `[(i * gc + c_dst) * ng + g_src]`.
    scat_col: Vec<f64>,
    /// Unweighted scattering block sums `[i * gc * gc + c_dst * gc + c_src]`.
    sum_s_unw: Vec<f64>,
    /// Precomputed summed coarse fission spectrum `[i * gc + c]`.
    chi_coarse: Vec<f64>,
    /// `true` when the tables describe the transposed (adjoint) problem: `scat_col` and
    /// `sum_s_unw` from `S_0^T`, `chi_coarse` from `nu_sig_f`, production read from `chi`.
    adjoint: bool,
}

// - functions section                                                                - //

/// Looks up entry `(row, col)` in sorted CSR `(indptr, indices)`, returning an error if missing.
fn find_csr_slot(
    indptr: &[u32],
    indices: &[u32],
    row: usize,
    col: usize,
) -> Result<usize, NeutronicsError> {
    let col_u32 = usize_to_u32(col)?;
    atome_kernel::bsr::find_bsr_entry(indptr, indices, row, col_u32).ok_or_else(|| {
        NeutronicsError::InvalidInput(format!(
            "missing CSR sparsity entry ({row}, {col})"
        ))
    })
}

/// Validates non-empty mesh/XS dimensions and flat `[n_cells * n_groups]` slice lengths for `CMFD`.
fn validate_xs_dims(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
) -> Result<(), NeutronicsError> {
    let nc = mesh.num_cells();
    let ng = xs.n_groups;
    if nc == 0 || ng == 0 || xs.n_cells != nc {
        return Err(NeutronicsError::InvalidInput(
            "CMFD requires non-empty mesh matching MacroXsField n_cells and n_groups > 0"
                .to_string(),
        ));
    }
    if xs.sig_t.len() != nc * ng
        || xs.d0.len() != nc * ng
        || xs.d2.len() != nc * ng
        || xs.nu_sig_f.len() != nc * ng
        || xs.chi.len() != nc * ng
        || xs.sig_s0_cells.len() != nc
    {
        return Err(NeutronicsError::InvalidInput(
            "MacroXsField slice lengths do not match n_cells * n_groups".to_string(),
        ));
    }
    Ok(())
}

// - constants section                                                                - //

/// Cells per problem above which the per-cell scattering precompute runs in parallel (each cell's
/// sums are unchanged, so the tables are bit-identical either way).
const PRECOMPUTE_PAR_MIN_CELL_GROUPS: usize = 65_536;

// - functions section                                                                - //

/// Per-cell scattering column sums `scat_col[c_dst][g_src]`, unweighted coarse block sums
/// `sum_s_unw[c_dst][c_src]` and summed spectrum `chi_coarse[c]` of the solved problem.
fn precompute_scatter_and_chi(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    adjoint: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nc = xs.n_cells;
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let mut scat_col = vec![0.0_f64; nc * gc * ng];
    let mut sum_s_unw = vec![0.0_f64; nc * gc * gc];
    let mut chi_coarse = vec![0.0_f64; nc * gc];
    let cell = |i: usize, sc: &mut [f64], su: &mut [f64], ch: &mut [f64]| {
        if adjoint {
            scatter_and_chi_cell_transposed(xs, group_map, i, sc, su, ch);
        } else {
            scatter_and_chi_cell(xs, group_map, i, sc, su, ch);
        }
    };
    if nc * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
        scat_col
            .par_chunks_mut(gc * ng)
            .zip(sum_s_unw.par_chunks_mut(gc * gc))
            .zip(chi_coarse.par_chunks_mut(gc))
            .enumerate()
            .for_each(|(i, ((sc, su), ch))| cell(i, sc, su, ch));
    } else {
        for (i, ((sc, su), ch)) in scat_col
            .chunks_mut(gc * ng)
            .zip(sum_s_unw.chunks_mut(gc * gc))
            .zip(chi_coarse.chunks_mut(gc))
            .enumerate()
        {
            cell(i, sc, su, ch);
        }
    }
    (scat_col, sum_s_unw, chi_coarse)
}

/// One cell of [`precompute_scatter_and_chi`] (forward problem).
fn scatter_and_chi_cell(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    i: usize,
    scat_col: &mut [f64],
    sum_s_unw: &mut [f64],
    chi_coarse: &mut [f64],
) {
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let s0_i = &xs.sig_s0_cells[i];
    let xs_base = i * ng;
    for (c_dst, &(gs_d, ge_d)) in group_map.coarse_bounds.iter().enumerate() {
        let dst_off = c_dst * ng;
        let mut sum_chi = 0.0_f64;
        for g_dst in gs_d..ge_d {
            sum_chi += xs.chi[xs_base + g_dst];
            let (rs, re) = csr_row_range(&s0_i.indptr, g_dst);
            for (&col_u32, &s_val) in
                s0_i.indices[rs..re].iter().zip(&s0_i.values[rs..re])
            {
                let g_src = u32_to_usize(col_u32);
                let c_src = group_map.fine_to_coarse[g_src];
                scat_col[dst_off + g_src] += s_val;
                sum_s_unw[c_dst * gc + c_src] += s_val;
            }
        }
        chi_coarse[c_dst] = sum_chi;
    }
}

/// One cell of [`precompute_scatter_and_chi`] for the transposed problem: the forward entry
/// `S(g_dst <- g_src)` is the adjoint entry `S^T(g_src <- g_dst)`, and the adjoint spectrum is
/// `nu_sig_f` (`F^T = nu_sig_f chi^T`).
fn scatter_and_chi_cell_transposed(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    i: usize,
    scat_col: &mut [f64],
    sum_s_unw: &mut [f64],
    chi_coarse: &mut [f64],
) {
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let s0_i = &xs.sig_s0_cells[i];
    let xs_base = i * ng;
    for g_row in 0..ng {
        let c_row = group_map.fine_to_coarse[g_row];
        let (rs, re) = csr_row_range(&s0_i.indptr, g_row);
        for (&col_u32, &s_val) in s0_i.indices[rs..re].iter().zip(&s0_i.values[rs..re]) {
            let g_col = u32_to_usize(col_u32);
            let c_col = group_map.fine_to_coarse[g_col];
            // Adjoint destination `g_col`, adjoint source `g_row`.
            scat_col[c_col * ng + g_row] += s_val;
            sum_s_unw[c_col * gc + c_row] += s_val;
        }
    }
    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        chi_coarse[c] = xs.nu_sig_f[xs_base + gs..xs_base + ge].iter().sum();
    }
}

/// Fine-group conductances `tau0[f * ng + g] = A_f / (d_own / D0_i + d_nei / D0_j)` of the
/// interior faces. Each entry is computed alone (in parallel on large meshes), so the table is the
/// same at any thread count.
fn interior_face_conductances(
    faces: &[InteriorFaceSlot],
    xs: &MacroXsField,
) -> Result<Vec<f64>, NeutronicsError> {
    let ng = xs.n_groups;
    let mut tau0 = vec![0.0_f64; faces.len() * ng];
    let face = |(out, f): (&mut [f64], &InteriorFaceSlot)| -> bool {
        let d0_i = &xs.d0[f.owner * ng..(f.owner + 1) * ng];
        let d0_j = &xs.d0[f.neighbor * ng..(f.neighbor + 1) * ng];
        let mut valid = true;
        for ((t, &di), &dj) in out.iter_mut().zip(d0_i).zip(d0_j) {
            valid &= !(di <= 0.0 || dj <= 0.0);
            *t = f.area / (f.d_own / di + f.d_nei / dj);
        }
        valid
    };
    let valid = if tau0.len() >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
        tau0.par_chunks_mut(ng).zip(faces.par_iter()).all(face)
    } else {
        tau0.chunks_mut(ng).zip(faces).all(face)
    };
    if !valid {
        return Err(NeutronicsError::InvalidInput(
            "non-positive diffusion coefficient d0".to_string(),
        ));
    }
    Ok(tau0)
}

/// The cell pattern of a CMFD solve: the operator's when given (see [`CmfdMeshCache::build`]),
/// otherwise built from `mesh`.
fn cell_pattern_for(
    mesh: &dyn GeometryEngine,
    op_pattern: Option<(&[u32], &[u32])>,
) -> Result<(Vec<u32>, Vec<u32>), NeutronicsError> {
    let (indptr, indices) = if let Some((p, i)) = op_pattern {
        (p.to_vec(), i.to_vec())
    } else {
        let pattern = MeshSparsityPattern::build(mesh)?;
        (pattern.indptr().to_vec(), pattern.indices().to_vec())
    };
    let end = indptr.last().map(|&e| u32_to_usize(e));
    if indptr.len() != mesh.num_cells() + 1 || end != Some(indices.len()) {
        return Err(NeutronicsError::InvalidInput(
            "CMFD cell pattern does not match the mesh".to_string(),
        ));
    }
    Ok((indptr, indices))
}

/// Rejects a face whose cells lie outside the `nc`-cell mesh (the topology check the operator's
/// pattern was validated with, repeated for the faces the CMFD tables index directly).
fn check_face_cells(
    f_idx: usize,
    f: &FaceDescriptor,
    nc: usize,
) -> Result<(), NeutronicsError> {
    let out_of_range = match &f.kind {
        FaceKind::Interior { neighbor, .. } => f.owner >= nc || *neighbor >= nc,
        FaceKind::Boundary(_) => f.owner >= nc,
    };
    if out_of_range {
        return Err(NeutronicsError::InvalidInput(format!(
            "face {f_idx} references a cell outside the {nc}-cell mesh"
        )));
    }
    Ok(())
}

impl CmfdMeshCache {
    // functions
    /// Production cross section of the solved problem: `nu_sig_f` (forward) or `chi` (adjoint).
    fn production<'x>(&self, xs: &'x MacroXsField) -> &'x [f64] {
        if self.adjoint { &xs.chi } else { &xs.nu_sig_f }
    }

    fn direction(&self) -> Direction {
        if self.adjoint {
            Direction::Adjoint
        } else {
            Direction::Forward
        }
    }

    // constructors
    /// Builds the fine-mesh tables of a CMFD solve.
    ///
    /// `op_pattern` is the cell pattern of the operator assembled on `mesh`
    /// ([`MultiGroupOperator::cell_pattern`]): it is the pattern [`MeshSparsityPattern::build`]
    /// returns, so passing it skips that per-solve rebuild and its mesh topology validation (about
    /// 60 ms per solve on the `220,560`-cell `spx-bench` mesh, M2). Every face is still range-checked
    /// and looked up in it.
    fn build(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        mode: TransportMode,
        group_map: &CoarseGroupMap,
        dir: Direction,
        op_pattern: Option<(&[u32], &[u32])>,
    ) -> Result<Self, NeutronicsError> {
        validate_xs_dims(mesh, xs)?;
        let nc = mesh.num_cells();
        let (indptr, indices) = cell_pattern_for(mesh, op_pattern)?;
        let ng = xs.n_groups;
        let faces_desc = mesh.faces();
        let n_faces = faces_desc.len();
        let mut diag_slots = Vec::with_capacity(nc);
        for i in 0..nc {
            diag_slots.push(find_csr_slot(&indptr, &indices, i, i)?);
        }
        let ilu_plan = SlabIluPlan::build(
            nc,
            CsrPattern {
                indptr: &indptr,
                indices: &indices,
                diag_slots: &diag_slots,
            },
        )
        .ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "CMFD coarse pattern rejected by the C26 slab row windows".to_string(),
            )
        })?;

        let mut interior_faces = Vec::with_capacity(n_faces);
        let mut boundary_faces = Vec::new();
        let mut bnd_entries: Vec<(usize, f64, &BoundaryCond)> = Vec::new();

        for (f_idx, f) in faces_desc.iter().enumerate() {
            if f.area_cm2 <= 0.0 {
                continue;
            }
            check_face_cells(f_idx, f, nc)?;
            match &f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    let i = f.owner;
                    let j = *neighbor;
                    let d_nei = *d_neighbor_cm;
                    if d_nei <= 0.0 || !d_nei.is_finite() {
                        return Err(NeutronicsError::InvalidInput(
                            "invalid interior face neighbor distance".to_string(),
                        ));
                    }
                    let k_ii = diag_slots[i];
                    let k_jj = diag_slots[j];
                    let k_ij = find_csr_slot(&indptr, &indices, i, j)?;
                    let k_ji = find_csr_slot(&indptr, &indices, j, i)?;
                    interior_faces.push(InteriorFaceSlot {
                        f_idx,
                        owner: i,
                        neighbor: j,
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                        area: f.area_cm2,
                        d_own: f.d_owner_cm,
                        d_nei,
                    });
                }
                FaceKind::Boundary(bc) => {
                    let i = f.owner;
                    let bnd_idx = bnd_entries.len();
                    bnd_entries.push((i, f.d_owner_cm, bc));
                    boundary_faces.push(BoundaryFaceSlot {
                        f_idx,
                        owner: i,
                        k_ii: diag_slots[i],
                        area: f.area_cm2,
                        bnd_idx,
                    });
                }
            }
        }

        let fine_tau0_fm = interior_face_conductances(&interior_faces, xs)?;
        let fine_bnd_h_fm = Self::build_boundary_table(&bnd_entries, mode, xs)?;
        let (scat_col, sum_s_unw, chi_coarse) =
            precompute_scatter_and_chi(xs, group_map, dir.is_adjoint());

        Ok(Self {
            n_cells: nc,
            n_faces,
            n_groups: ng,
            mode,
            cell_volumes: mesh.cell_volumes().to_vec(),
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            indptr,
            indices,
            diag_slots,
            ilu_plan,
            interior_faces,
            boundary_faces,
            fine_tau0_fm,
            fine_bnd_h_fm,
            scat_col,
            sum_s_unw,
            chi_coarse,
            adjoint: dir.is_adjoint(),
        })
    }

    // functions
    fn build_boundary_table(
        bnd_entries: &[(usize, f64, &BoundaryCond)],
        mode: TransportMode,
        xs: &MacroXsField,
    ) -> Result<Vec<[f64; 2]>, NeutronicsError> {
        let ng = xs.n_groups;
        let n_bnd = bnd_entries.len();
        let mut out = vec![[0.0_f64; 2]; n_bnd * ng];
        let face = |&(i, d_own, bc): &(usize, f64, &BoundaryCond),
                    h_out: &mut [[f64; 2]]|
         -> Result<(), NeutronicsError> {
            for (g, slot) in h_out.iter_mut().enumerate() {
                let idx = i * ng + g;
                let d0 = xs.d0[idx];
                let d2 = xs.d2[idx];
                let h = match (mode, bc) {
                    (_, BoundaryCond::MmsFlux(_)) => {
                        return Err(NeutronicsError::InvalidInput(
                            "CMFD does not accept BoundaryCond::MmsFlux faces"
                                .to_string(),
                        ));
                    }
                    (_, BoundaryCond::DirichletZero) => [d0 / d_own, 0.0],
                    (TransportMode::DiffusionP1, BoundaryCond::Albedo(alphas)) => {
                        let alpha = *alphas.get(g).ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "Albedo vec shorter than n_groups".to_string(),
                            )
                        })?;
                        [marshak_p1_robin_f64(alpha, d0, d_own)?, 0.0]
                    }
                    (TransportMode::TransportSp3, BoundaryCond::Albedo(alphas)) => {
                        let alpha = *alphas.get(g).ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "Albedo vec shorter than n_groups".to_string(),
                            )
                        })?;
                        let m = marshak_surface_matrix_f64(alpha, d0, d2, d_own)?;
                        [m[0][0], m[0][1]]
                    }
                };
                *slot = h;
            }
            Ok(())
        };
        if n_bnd * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
            // Every face is computed alone; the first error in face order is reported.
            let faces: Vec<Result<(), NeutronicsError>> = out
                .par_chunks_mut(ng)
                .zip(bnd_entries.par_iter())
                .map(|(h_out, e)| face(e, h_out))
                .collect();
            faces.into_iter().collect::<Result<(), NeutronicsError>>()?;
        } else {
            for (h_out, e) in out.chunks_mut(ng).zip(bnd_entries) {
                face(e, h_out)?;
            }
        }
        Ok(out)
    }
}

/// Collapses fine-group flux `phi` (`TransportSp3` or `DiffusionP1`) into coarse scalar flux
/// `Phi_C[c * n_cells + i] = sum_{g in C} phi0[g, i]`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] if `phi` length mismatches `(mode, n_cells, group_map.n_fine)`.
pub fn condense_coarse_flux(
    mode: TransportMode,
    n_cells: usize,
    group_map: &CoarseGroupMap,
    phi: &[f64],
) -> Result<Vec<f64>, NeutronicsError> {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * n_cells,
        TransportMode::DiffusionP1 => n_cells,
    };
    if phi.len() != group_map.n_fine * dof_g {
        return Err(NeutronicsError::InvalidInput(
            "condense_coarse_flux vector length mismatch".to_string(),
        ));
    }
    let mut phi_c = vec![0.0_f64; group_map.n_coarse * n_cells];
    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let c_off = c * n_cells;
        for g in gs..ge {
            let g_off = g * dof_g;
            match mode {
                TransportMode::TransportSp3 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] +=
                            phi[g_off + 2 * i] - 2.0 * phi[g_off + 2 * i + 1];
                    }
                }
                TransportMode::DiffusionP1 => {
                    for i in 0..n_cells {
                        phi_c[c_off + i] += phi[g_off + i];
                    }
                }
            }
        }
    }
    Ok(phi_c)
}

/// Parallel/serial scalar CSR matrix-vector product `y = A * x` on `[0..n]`.
fn csr_matvec_slices(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    if n < PAR_CELL_THRESHOLD {
        for (r, y_out) in y.iter_mut().enumerate().take(n) {
            let (start, end) = csr_row_range(indptr, r);
            let mut acc = 0.0_f64;
            for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                acc += val * x[u32_to_usize(col)];
            }
            *y_out = acc;
        }
        return;
    }
    let slabs = (rayon::current_num_threads() / 2).clamp(2, 4);
    let chunk_rows = n.div_ceil(slabs).max(2048);
    y[..n]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_rows;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(indptr, r);
                let mut acc = 0.0_f64;
                for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                    acc += val * x[u32_to_usize(col)];
                }
                *y_out = acc;
            }
        });
}

/// Fused parallel/serial `1G` shifted matvec `y = (M - diag_f / k_s) * x` for Wielandt solves.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation fused 1-group shifted (M - (1/k_s) F) SpMV"
)]
fn csr_shifted_matvec_1g(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    values: &[f64],
    diag_f: &[f64],
    inv_ks: f64,
    x: &[f64],
    y: &mut [f64],
) {
    if n < PAR_CELL_THRESHOLD {
        for r in 0..n {
            let (start, end) = csr_row_range(indptr, r);
            let mut acc = 0.0_f64;
            for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                acc += val * x[u32_to_usize(col)];
            }
            y[r] = acc - inv_ks * diag_f[r] * x[r];
        }
        return;
    }
    let slabs = (rayon::current_num_threads() / 2).clamp(2, 4);
    let chunk_rows = n.div_ceil(slabs).max(2048);
    y[..n]
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_rows;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(indptr, r);
                let mut acc = 0.0_f64;
                for (&col, &val) in indices[start..end].iter().zip(&values[start..end]) {
                    acc += val * x[u32_to_usize(col)];
                }
                *y_out = acc - inv_ks * diag_f[r] * x[r];
            }
        });
}

/// Factors the shifted coarse operator `A - inv_ks diag(df)` into the slab `ILU(0)` of `plan`,
/// retrying with local pivot stabilization (`allow_local_stab`), growing diagonal shifts, and a
/// final Jacobi fallback (returns `false`, `inv_diag` then holds the Jacobi inverse diagonal).
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation slab ILU(0) factorization with diagonal-shift and Jacobi fallback"
)]
fn factor_ilu0_or_jacobi_inplace(
    plan: &SlabIluPlan,
    pat: CsrPattern<'_>,
    values: &[f64],
    diag_f_shift: Option<(&[f64], f64)>,
    allow_local_stab: bool,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let n = pat.diag_slots.len();
    let mut sum_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for (i, &ds) in pat.diag_slots.iter().enumerate() {
        let base_d = values[ds];
        sum_diag += base_d.abs();
        let d = match diag_f_shift {
            Some((diag_f, inv_ks)) => base_d - inv_ks * diag_f[i],
            None => base_d,
        };
        if d < min_diag {
            min_diag = d;
        }
    }
    let mean_diag = (sum_diag / usize_to_f64(n.max(1))).max(1.0e-30);
    let pivot_floor = 1.0e-12 * mean_diag;
    let strict = PivotRule::Strict { floor: pivot_floor };
    let shift0 = DiagShift {
        fission: diag_f_shift,
        constant: 0.0,
    };

    if factor_ilu0_slabs(plan, pat, values, shift0, strict, lu, inv_diag) {
        return true;
    }
    if allow_local_stab {
        let rule = PivotRule::LocalStab {
            global_floor: 0.05 * mean_diag,
        };
        if factor_ilu0_slabs(plan, pat, values, shift0, rule, lu, inv_diag) {
            return true;
        }
    }

    let base_shift = if min_diag <= 0.0 {
        (-min_diag) + 0.1 * mean_diag
    } else {
        0.1 * mean_diag
    };
    for mult in [1.0, 4.0, 16.0] {
        let shift = DiagShift {
            fission: diag_f_shift,
            constant: base_shift * mult,
        };
        if factor_ilu0_slabs(plan, pat, values, shift, strict, lu, inv_diag) {
            return true;
        }
    }

    for (i, &ds) in pat.diag_slots.iter().enumerate() {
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

/// Applies the slab `ILU(0)` factor (or its Jacobi fallback): `z = M^{-1} r`.
fn apply_precond_slices(
    op: &CoarseOpView<'_>,
    lu: &[f64],
    inv_diag: &[f64],
    is_ilu: bool,
    r: &[f64],
    z: &mut [f64],
) {
    apply_ilu0_slabs(op.plan, op.pattern(), lu, inv_diag, is_ilu, r, z);
}

// - structures section                                                               - //

/// Reusable vector scratch buffers for zero-allocation coarse `BiCGSTAB` solves.
struct BicgScratch {
    x: Vec<f64>,
    r: Vec<f64>,
    r_hat: Vec<f64>,
    p: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    s: Vec<f64>,
    z: Vec<f64>,
    t: Vec<f64>,
    improved: bool,
}

impl BicgScratch {
    // constructors
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            r: vec![0.0; n],
            r_hat: vec![0.0; n],
            p: vec![0.0; n],
            y: vec![0.0; n],
            v: vec![0.0; n],
            s: vec![0.0; n],
            z: vec![0.0; n],
            t: vec![0.0; n],
            improved: false,
        }
    }
}

// - functions section                                                                - //

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation in-place BiCGSTAB solver"
)]
fn bicgstab_inplace<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_prec: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    ws: &mut BicgScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    ws.improved = false;
    let b_norm = pdot(n, b, b).sqrt();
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
    residual_into(n, &mut ws.r, b, &ws.v);
    let init_r_norm = pdot(n, &ws.r, &ws.r).sqrt();
    if init_r_norm <= abs_tol {
        return Ok(0);
    }
    ws.r_hat[..n].copy_from_slice(&ws.r[..n]);
    ws.p[..n].copy_from_slice(&ws.r[..n]);
    let mut rho_old = pdot(n, &ws.r_hat, &ws.r);

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        apply_prec(&ws.p[..n], &mut ws.y[..n]);
        apply_a(&ws.y[..n], &mut ws.v[..n]);
        let denom = pdot(n, &ws.r_hat, &ws.v);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        if update_s(n, &mut ws.s, &ws.r, &ws.v, alpha).sqrt() <= abs_tol {
            axpy(n, &mut ws.x, &ws.y, alpha);
            return Ok(iter + 1);
        }

        apply_prec(&ws.s[..n], &mut ws.z[..n]);
        apply_a(&ws.z[..n], &mut ws.t[..n]);
        let (tt, ts) = dot_tt_ts(n, &ws.t, &ws.s);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = ts / tt;
        let r_norm = update_x_r(
            n,
            XrUpdate {
                x: &mut ws.x,
                r: &mut ws.r,
                s: &ws.s,
                y: &ws.y,
                z: &ws.z,
                t: &ws.t,
            },
            alpha,
            omega,
        )
        .sqrt();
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
        let rho_new = pdot(n, &ws.r_hat, &ws.r);
        let beta = (rho_new / rho_old) * (alpha / omega);
        update_p(n, &mut ws.p, &ws.r, &ws.v, beta, omega);
        rho_old = rho_new;
    }
    let final_r_norm = pdot(n, &ws.r, &ws.r).sqrt();
    if final_r_norm.is_finite() && final_r_norm < init_r_norm {
        // The improved iterate stays in `ws.x`; callers read `ws.improved`.
        ws.improved = true;
    }
    Err(NeutronicsError::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

// - structures section                                                               - //

struct GmresScratch {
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

impl GmresScratch {
    // constructors
    fn new(n: usize, m_cap: usize) -> Self {
        let mc = m_cap.max(1);
        Self {
            m_cap: mc,
            x: vec![0.0; n],
            w: vec![0.0; n],
            v: vec![0.0; (mc + 1) * n],
            z: vec![0.0; mc * n],
            h: vec![0.0; (mc + 1) * mc],
            cs: vec![0.0; mc],
            sn: vec![0.0; mc],
            g: vec![0.0; mc + 1],
            y: vec![0.0; mc],
        }
    }
}

// - functions section                                                                - //

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation GMRES Arnoldi cycle"
)]
fn gmres_arnoldi_cycle_inplace<FMat, FPrec>(
    n: usize,
    m: usize,
    abs_tol: f64,
    apply_a: &mut FMat,
    apply_prec: &mut FPrec,
    b: &[f64],
    ws: &mut GmresScratch,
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

    let v0 = &mut ws.v[..n];
    for (dst, &src) in v0.iter_mut().zip(&ws.w[..n]) {
        *dst = src / beta;
    }
    ws.h[..(m + 1) * m].fill(0.0);
    ws.g[..=m].fill(0.0);
    ws.g[0] = beta;

    let mut k_done = 0_usize;
    for j in 0..m {
        let v_j_off = j * n;
        let z_j_off = j * n;
        apply_prec(&ws.v[v_j_off..v_j_off + n], &mut ws.z[z_j_off..z_j_off + n]);
        apply_a(&ws.z[z_j_off..z_j_off + n], &mut ws.w[..n]);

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

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation restarted GMRES(m) solver"
)]
fn gmres_inplace<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_prec: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    restart: usize,
    tol: f64,
    max_restarts: usize,
    ws: &mut GmresScratch,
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
    for _ in 0..=max_restarts {
        if gmres_arnoldi_cycle_inplace(
            n,
            m,
            abs_tol,
            &mut apply_a,
            &mut apply_prec,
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
        Err(NeutronicsError::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

// - structures section                                                               - //

/// Reusable slab `ILU(0)` factors (unshifted `M` and shifted `M - F/k_s`) and per-group RHS buffers.
struct CoarsePrecondScratch {
    lu: Vec<Vec<f64>>,
    inv_diag: Vec<Vec<f64>>,
    is_ilu: Vec<bool>,
    m_precond_ready: bool,
    diag_f: Vec<f64>,
    shifted_lu: Vec<Vec<f64>>,
    shifted_inv_diag: Vec<Vec<f64>>,
    shifted_is_ilu: Vec<bool>,
    last_shifted_inv_ks: f64,
    group_rhs: Vec<f64>,
    group_corr: Vec<f64>,
}

impl CoarsePrecondScratch {
    // constructors
    fn new(nc: usize, gc: usize, nnz: usize) -> Self {
        Self {
            lu: vec![vec![0.0_f64; nnz]; gc],
            inv_diag: vec![vec![0.0_f64; nc]; gc],
            is_ilu: vec![false; gc],
            m_precond_ready: false,
            diag_f: vec![0.0_f64; gc * nc],
            shifted_lu: vec![vec![0.0_f64; nnz]; gc],
            shifted_inv_diag: vec![vec![0.0_f64; nc]; gc],
            shifted_is_ilu: vec![false; gc],
            last_shifted_inv_ks: f64::NAN,
            group_rhs: vec![0.0_f64; nc],
            group_corr: vec![0.0_f64; nc],
        }
    }
}

/// Workspace holding preconditioners, Krylov scratch, and outer eigenvectors for coarse solves.
struct CoarseSolveWorkspace {
    precond: CoarsePrecondScratch,
    bicg: BicgScratch,
    gmres: GmresScratch,
    c_phi: Vec<f64>,
    c_q: Vec<f64>,
    c_phi_t: Vec<f64>,
    c_q_t: Vec<f64>,
    c_rhs: Vec<f64>,
    c_mv: Vec<f64>,
}

impl CoarseSolveWorkspace {
    // constructors
    fn new(nc: usize, gc: usize, nnz: usize, gmres_restart: usize) -> Self {
        let total = gc * nc;
        let m_cap = gmres_restart.max(20).min(total.max(1));
        Self {
            precond: CoarsePrecondScratch::new(nc, gc, nnz),
            bicg: BicgScratch::new(total),
            gmres: GmresScratch::new(total, m_cap),
            c_phi: vec![0.0_f64; total],
            c_q: vec![0.0_f64; total],
            c_phi_t: vec![0.0_f64; total],
            c_q_t: vec![0.0_f64; total],
            c_rhs: vec![0.0_f64; total],
            c_mv: vec![0.0_f64; total],
        }
    }
}

// - enumerations section                                                             - //

/// Borrowed per-coarse-group matrix value storage (assembled slices or owned `CsrMatrixF64`).
enum CoarseWithin<'a> {
    Slices(&'a [Vec<f64>]),
    Csrs(&'a [CsrMatrixF64]),
}

impl CoarseWithin<'_> {
    // functions
    #[inline]
    fn values(&self, c: usize) -> &[f64] {
        match self {
            Self::Slices(v) => &v[c],
            Self::Csrs(m) => &m[c].values,
        }
    }
}

// - structures section                                                               - //

/// Zero-copy borrowed view over an assembled coarse `1G`/`2G` `CMFD` operator.
struct CoarseOpView<'a> {
    n_cells: usize,
    n_coarse: usize,
    indptr: &'a [u32],
    indices: &'a [u32],
    diag_slots: &'a [usize],
    /// Slab partition of the coarse rows for the parallel `ILU(0)` (`C26` windows).
    plan: &'a SlabIluPlan,
    cell_volumes: &'a [f64],
    within: CoarseWithin<'a>,
    sig_s_offdiag: &'a [f64],
    has_upscatter: bool,
    nu_sig_f: &'a [f64],
    chi: &'a [f64],
}

impl CoarseOpView<'_> {
    // functions
    /// Borrowed CSR pattern of the coarse within-group operators.
    fn pattern(&self) -> CsrPattern<'_> {
        CsrPattern {
            indptr: self.indptr,
            indices: self.indices,
            diag_slots: self.diag_slots,
        }
    }

    /// Computes `y = M * x` (within-group CSR matvecs minus off-diagonal coarse scattering).
    fn apply_m_into(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let s = c * nc;
            csr_matvec_slices(
                nc,
                self.indptr,
                self.indices,
                self.within.values(c),
                &x[s..s + nc],
                &mut y[s..s + nc],
            );
        }
        if gc > 1 {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let base = i * gc * gc;
                for c_dst in 0..gc {
                    let mut scat = 0.0_f64;
                    for c_src in 0..gc {
                        if c_src != c_dst {
                            scat += self.sig_s_offdiag[base + c_dst * gc + c_src]
                                * x[c_src * nc + i];
                        }
                    }
                    if scat != 0.0 {
                        y[c_dst * nc + i] -= vol * scat;
                    }
                }
            }
        }
    }

    /// Computes `y = F * x` (coarse-group fission production source).
    fn apply_f_into(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        y[..gc * nc].fill(0.0);
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let base = i * gc;
            let mut fiss = 0.0_f64;
            for c_src in 0..gc {
                fiss += self.nu_sig_f[base + c_src] * x[c_src * nc + i];
            }
            let src = vol * fiss;
            if src != 0.0 {
                for c_dst in 0..gc {
                    let c_val = self.chi[base + c_dst];
                    if c_val != 0.0 {
                        y[c_dst * nc + i] += c_val * src;
                    }
                }
            }
        }
    }

    /// Computes fused `y = (M - F / k_s) * x` for multi-group (`gc >= 2`) coarse Wielandt steps.
    fn apply_shifted_2g_into(&self, inv_ks: f64, x: &[f64], y: &mut [f64]) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let s = c * nc;
            csr_matvec_slices(
                nc,
                self.indptr,
                self.indices,
                self.within.values(c),
                &x[s..s + nc],
                &mut y[s..s + nc],
            );
        }
        if gc == 2 {
            let (y0, y1) = y[..2 * nc].split_at_mut(nc);
            let x0 = &x[..nc];
            let x1 = &x[nc..2 * nc];
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let s_base = i * 4;
                let f_base = i * 2;
                let x0i = x0[i];
                let x1i = x1[i];
                let fiss_src = inv_ks
                    * vol
                    * (self.nu_sig_f[f_base] * x0i + self.nu_sig_f[f_base + 1] * x1i);
                y0[i] -= vol * self.sig_s_offdiag[s_base + 1] * x1i
                    + self.chi[f_base] * fiss_src;
                y1[i] -= vol * self.sig_s_offdiag[s_base + 2] * x0i
                    + self.chi[f_base + 1] * fiss_src;
            }
            return;
        }
        for (i, &vol) in self.cell_volumes.iter().enumerate() {
            let s_base = i * gc * gc;
            let f_base = i * gc;
            let mut fiss = 0.0_f64;
            for c_src in 0..gc {
                fiss += self.nu_sig_f[f_base + c_src] * x[c_src * nc + i];
            }
            let fiss_src = inv_ks * vol * fiss;
            for c_dst in 0..gc {
                let mut scat = 0.0_f64;
                for c_src in 0..gc {
                    if c_src != c_dst {
                        scat += self.sig_s_offdiag[s_base + c_dst * gc + c_src]
                            * x[c_src * nc + i];
                    }
                }
                y[c_dst * nc + i] -= vol * scat + self.chi[f_base + c_dst] * fiss_src;
            }
        }
    }

    fn reset_cycle_preconds(&self, pre: &mut CoarsePrecondScratch) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        pre.m_precond_ready = false;
        pre.last_shifted_inv_ks = f64::NAN;
        for c in 0..gc {
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let idx = i * gc + c;
                pre.diag_f[c * nc + i] = vol * self.chi[idx] * self.nu_sig_f[idx];
            }
        }
    }

    fn ensure_m_preconds(&self, pre: &mut CoarsePrecondScratch) {
        if pre.m_precond_ready {
            return;
        }
        pre.m_precond_ready = true;
        let gc = self.n_coarse;
        for c in 0..gc {
            pre.is_ilu[c] = factor_ilu0_or_jacobi_inplace(
                self.plan,
                self.pattern(),
                self.within.values(c),
                None,
                gc > 1,
                &mut pre.lu[c],
                &mut pre.inv_diag[c],
            );
        }
    }

    fn build_shifted_preconds_into(&self, inv_ks: f64, pre: &mut CoarsePrecondScratch) {
        if pre.last_shifted_inv_ks.is_finite()
            && (inv_ks - pre.last_shifted_inv_ks).abs() <= 1.0e-3 * inv_ks.abs().max(1.0)
        {
            return;
        }
        pre.last_shifted_inv_ks = inv_ks;
        let nc = self.n_cells;
        let gc = self.n_coarse;
        for c in 0..gc {
            let df_c = &pre.diag_f[c * nc..(c + 1) * nc];
            let ok = factor_ilu0_or_jacobi_inplace(
                self.plan,
                self.pattern(),
                self.within.values(c),
                Some((df_c, inv_ks)),
                gc > 1,
                &mut pre.shifted_lu[c],
                &mut pre.shifted_inv_diag[c],
            );
            if ok {
                pre.shifted_is_ilu[c] = true;
            } else {
                self.ensure_m_preconds(pre);
                if pre.is_ilu[c] {
                    pre.shifted_lu[c].copy_from_slice(&pre.lu[c]);
                    pre.shifted_inv_diag[c].copy_from_slice(&pre.inv_diag[c]);
                    pre.shifted_is_ilu[c] = true;
                } else {
                    pre.shifted_is_ilu[c] = false;
                }
            }
        }
    }

    fn apply_precond_gs_into(
        &self,
        pre: &mut CoarsePrecondScratch,
        use_shifted: bool,
        inv_ks: f64,
        r: &[f64],
        z: &mut [f64],
    ) {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        let (lus, invs, is_ilus) = if use_shifted {
            (&pre.shifted_lu, &pre.shifted_inv_diag, &pre.shifted_is_ilu)
        } else {
            (&pre.lu, &pre.inv_diag, &pre.is_ilu)
        };
        if gc == 1 {
            apply_precond_slices(self, &lus[0], &invs[0], is_ilus[0], r, z);
            return;
        }
        apply_precond_slices(self, &lus[0], &invs[0], is_ilus[0], &r[..nc], &mut z[..nc]);
        for c in 1..gc {
            let off = c * nc;
            pre.group_rhs[..nc].copy_from_slice(&r[off..off + nc]);
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let s_base = i * gc * gc + c * gc;
                let f_base = i * gc;
                let mut coup = 0.0_f64;
                for c_src in 0..c {
                    let s_term = self.sig_s_offdiag[s_base + c_src];
                    let f_term = if use_shifted {
                        inv_ks * self.chi[f_base + c] * self.nu_sig_f[f_base + c_src]
                    } else {
                        0.0
                    };
                    coup += (s_term + f_term) * z[c_src * nc + i];
                }
                pre.group_rhs[i] += vol * coup;
            }
            apply_precond_slices(
                self,
                &lus[c],
                &invs[c],
                is_ilus[c],
                &pre.group_rhs[..nc],
                &mut z[off..off + nc],
            );
        }
        if use_shifted && gc == 2 {
            // Backward 1 -> 0 fission (and upscatter) sweep completes Symmetric Block Gauss-Seidel.
            let z1 = &z[nc..2 * nc];
            for (i, &vol) in self.cell_volumes.iter().enumerate() {
                let f_base = i * 2;
                let s_01 = if self.has_upscatter {
                    self.sig_s_offdiag[i * 4 + 1]
                } else {
                    0.0
                };
                let f_01 = inv_ks * self.chi[f_base] * self.nu_sig_f[f_base + 1];
                pre.group_rhs[i] = vol * (s_01 + f_01) * z1[i];
            }
            apply_precond_slices(
                self,
                &lus[0],
                &invs[0],
                is_ilus[0],
                &pre.group_rhs[..nc],
                &mut pre.group_corr[..nc],
            );
            for (z0i, &ci) in z[..nc].iter_mut().zip(&pre.group_corr[..nc]) {
                *z0i += ci;
            }
        }
    }
}

// - functions section                                                                - //

/// Solves one coarse within-group linear system via slab-`ILU(0)` `BiCGSTAB`, falling back to `GMRES`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation within-group linear solver"
)]
fn solve_within_group_ws(
    op: &CoarseOpView<'_>,
    c: usize,
    lu_c: &[f64],
    inv_diag_c: &[f64],
    is_ilu_c: bool,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    gmres_restart: usize,
    bicg: &mut BicgScratch,
    gmres: &mut GmresScratch,
) -> Result<bool, NeutronicsError> {
    let nc = op.n_cells;
    let mat_vals = op.within.values(c);
    let apply_a = |v: &[f64], out: &mut [f64]| {
        csr_matvec_slices(nc, op.indptr, op.indices, mat_vals, v, out);
    };
    let apply_prec = |r: &[f64], z: &mut [f64]| {
        apply_precond_slices(op, lu_c, inv_diag_c, is_ilu_c, r, z);
    };
    match bicgstab_inplace(nc, apply_a, apply_prec, rhs, x0, tol, max_iter, bicg) {
        Ok(_) => Ok(true),
        Err(NeutronicsError::NonConverged(_)) => {
            gmres_inplace(
                nc,
                apply_a,
                apply_prec,
                rhs,
                x0,
                gmres_restart.max(5),
                tol,
                8,
                gmres,
            )?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// Solves `M c_phi_t = c_q` on the coarse operator by Gauss-Seidel sweeps over coarse groups.
fn solve_m_inv_ws(
    op: &CoarseOpView<'_>,
    use_c_phi_init: bool,
    tol: f64,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(), NeutronicsError> {
    op.ensure_m_preconds(&mut ws.precond);
    let nc = op.n_cells;
    let gc = op.n_coarse;
    let total = gc * nc;
    let b_norm = dot(&ws.c_q[..total], &ws.c_q[..total]).sqrt();
    if b_norm == 0.0 {
        ws.c_phi_t[..total].fill(0.0);
        return Ok(());
    }
    if use_c_phi_init {
        ws.c_phi_t[..total].copy_from_slice(&ws.c_phi[..total]);
    } else {
        ws.c_phi_t[..total].fill(0.0);
    }
    let upscat = op.has_upscatter && gc > 1;
    let max_sweeps = if upscat { 80 } else { 1 };
    let within_tol = if upscat {
        (tol * 0.25).max(1.0e-12)
    } else {
        tol
    };

    for sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for c in 0..gc {
            let off = c * nc;
            ws.precond.group_rhs[..nc].copy_from_slice(&ws.c_q[off..off + nc]);
            if gc > 1 {
                for (i, &vol) in op.cell_volumes.iter().enumerate() {
                    let base = i * gc * gc + c * gc;
                    let mut scat = 0.0_f64;
                    for c_src in 0..gc {
                        if c_src != c {
                            scat += op.sig_s_offdiag[base + c_src]
                                * ws.c_phi_t[c_src * nc + i];
                        }
                    }
                    ws.precond.group_rhs[i] += vol * scat;
                }
            }
            let g_x0 = if use_c_phi_init || sweep > 0 {
                Some(&ws.c_phi_t[off..off + nc])
            } else {
                None
            };
            let used_bicg = solve_within_group_ws(
                op,
                c,
                &ws.precond.lu[c],
                &ws.precond.inv_diag[c],
                ws.precond.is_ilu[c],
                &ws.precond.group_rhs[..nc],
                g_x0,
                within_tol,
                max_inner,
                gmres_restart,
                &mut ws.bicg,
                &mut ws.gmres,
            )?;
            let sol = if used_bicg {
                &ws.bicg.x[..nc]
            } else {
                &ws.gmres.x[..nc]
            };
            if upscat {
                for (&sk, &xk) in sol.iter().zip(&ws.c_phi_t[off..off + nc]) {
                    max_delta = max_delta.max((sk - xk).abs());
                    max_norm = max_norm.max(sk.abs());
                }
            }
            ws.c_phi_t[off..off + nc].copy_from_slice(sol);
        }
        if !upscat || max_delta <= tol * max_norm.max(1.0) {
            return Ok(());
        }
    }
    Err(NeutronicsError::NonConverged(
        "coarse upscatter Gauss-Seidel sweep did not converge".to_string(),
    ))
}

/// Solves `(M - F / k_s) c_phi_t = c_rhs` using `BiCGSTAB` with `GMRES` fallback for `1G` or `2G+`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation shifted linear solve for Wielandt step"
)]
fn try_shifted_krylov_step(
    op: &CoarseOpView<'_>,
    inv_ks: f64,
    inner_tol: f64,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(), NeutronicsError> {
    let nc = op.n_cells;
    let gc = op.n_coarse;
    let total = gc * nc;
    op.build_shifted_preconds_into(inv_ks, &mut ws.precond);

    let pre = &mut ws.precond;
    let rhs = &ws.c_rhs[..total];
    let x0 = Some(&ws.c_phi[..total]);
    let used_bicg = if gc == 1 {
        let vals0 = op.within.values(0);
        let apply_a = |v: &[f64], out: &mut [f64]| {
            csr_shifted_matvec_1g(
                nc,
                op.indptr,
                op.indices,
                vals0,
                &pre.diag_f[..nc],
                inv_ks,
                v,
                out,
            );
        };
        let apply_prec = |r: &[f64], z: &mut [f64]| {
            apply_precond_slices(
                op,
                &pre.shifted_lu[0],
                &pre.shifted_inv_diag[0],
                pre.shifted_is_ilu[0],
                r,
                z,
            );
        };
        let (bicg_cap, gmres_restarts) = if inner_tol < 1.0e-9 {
            (max_inner.min(100), 6)
        } else {
            (max_inner.min(60), 3)
        };
        match bicgstab_inplace(
            total,
            apply_a,
            apply_prec,
            rhs,
            x0,
            inner_tol,
            bicg_cap,
            &mut ws.bicg,
        ) {
            Ok(_) => true,
            Err(NeutronicsError::NonConverged(_)) => {
                gmres_inplace(
                    total,
                    apply_a,
                    apply_prec,
                    rhs,
                    x0,
                    gmres_restart.clamp(10, 15),
                    inner_tol,
                    gmres_restarts,
                    &mut ws.gmres,
                )?;
                false
            }
            Err(e) => return Err(e),
        }
    } else {
        let apply_a = |v: &[f64], out: &mut [f64]| {
            op.apply_shifted_2g_into(inv_ks, v, out);
        };
        let mut apply_prec = |r: &[f64], z: &mut [f64]| {
            op.apply_precond_gs_into(pre, true, inv_ks, r, z);
        };
        let (bicg_cap, gmres_restarts) = if inner_tol < 1.0e-9 {
            (max_inner.min(60), 5)
        } else {
            (max_inner.min(30), 2)
        };
        match bicgstab_inplace(
            total,
            apply_a,
            &mut apply_prec,
            rhs,
            x0,
            inner_tol,
            bicg_cap,
            &mut ws.bicg,
        ) {
            Ok(_) => true,
            Err(NeutronicsError::NonConverged(_)) => {
                let gm_x0 = if ws.bicg.improved {
                    Some(&ws.bicg.x[..total])
                } else {
                    x0
                };
                gmres_inplace(
                    total,
                    apply_a,
                    apply_prec,
                    rhs,
                    gm_x0,
                    gmres_restart.clamp(15, 20),
                    inner_tol,
                    gmres_restarts,
                    &mut ws.gmres,
                )?;
                false
            }
            Err(e) => return Err(e),
        }
    };
    let sol = if used_bicg {
        &ws.bicg.x[..total]
    } else {
        &ws.gmres.x[..total]
    };
    ws.c_phi_t[..total].copy_from_slice(sol);
    Ok(())
}

/// Performs one adaptive Wielandt-shifted step on the coarse operator, raising `delta_min` and
/// falling back to unshifted inverse power if shifted Krylov attempts fail.
fn shifted_wielandt_step_ws(
    op: &CoarseOpView<'_>,
    k: f64,
    k_prev: f64,
    delta_min: &mut f64,
    inner_cfg: (f64, usize, usize),
    ws: &mut CoarseSolveWorkspace,
) -> Result<f64, NeutronicsError> {
    let (inner_tol, max_inner, gmres_restart) = inner_cfg;
    let total = op.n_coarse * op.n_cells;
    let max_attempts = if op.n_coarse == 2 { 2_usize } else { 3_usize };
    let mut k_s = wielandt_shift_f64(k, k_prev, *delta_min, 5.0)?;

    for _attempt in 0..max_attempts {
        let inv_k = 1.0 / k;
        let inv_ks = 1.0 / k_s;
        for (dst, &qi) in ws.c_rhs[..total].iter_mut().zip(&ws.c_q[..total]) {
            *dst = (inv_k - inv_ks) * qi;
        }
        if try_shifted_krylov_step(op, inv_ks, inner_tol, max_inner, gmres_restart, ws)
            .is_ok()
        {
            op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
            let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
            let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
            if qq_t > 0.0 && qq_t.is_finite() {
                let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                if inv_k_new > 0.0 && inv_k_new.is_finite() {
                    return Ok(1.0 / inv_k_new);
                }
            }
        }
        k_s = wielandt_shift_raise_f64(k_s, k, *delta_min)?;
    }

    // Raise floor for subsequent outer steps in this cycle so a stiff shift is not retried verbatim.
    *delta_min = (*delta_min * 2.0).min(1.0 * k.max(1.0));

    // Cheap ILU(0)-preconditioned inverse power fallback (never nested Krylov-inside-Krylov).
    solve_m_inv_ws(op, true, inner_tol, max_inner, gmres_restart, ws)?;
    op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
    let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
    let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "coarse CMFD eigensolve failed to keep positive Rayleigh quotient"
                .to_string(),
        ));
    }
    Ok(qq_t / qq)
}

/// Initializes normalized `(c_phi, c_q)` from `phi_init` and returns the initial eigenpair residual.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse Wielandt eigensolve"
)]
fn init_coarse_eigen_state(
    op: &CoarseOpView<'_>,
    k_init: f64,
    phi_init: &[f64],
    ws: &mut CoarseSolveWorkspace,
) -> Result<f64, NeutronicsError> {
    let total = op.n_coarse * op.n_cells;
    ws.c_phi[..total].copy_from_slice(phi_init);
    if op.n_coarse == 1 {
        for (dst, (&df, &p)) in ws.c_q[..total]
            .iter_mut()
            .zip(ws.precond.diag_f[..total].iter().zip(&ws.c_phi[..total]))
        {
            *dst = df * p;
        }
    } else {
        op.apply_f_into(&ws.c_phi[..total], &mut ws.c_q[..total]);
    }
    let q0_norm = dot(&ws.c_q[..total], &ws.c_q[..total]).sqrt();
    if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "coarse fission source vanished".to_string(),
        ));
    }
    for v in &mut ws.c_phi[..total] {
        *v /= q0_norm;
    }
    for v in &mut ws.c_q[..total] {
        *v /= q0_norm;
    }

    op.apply_m_into(&ws.c_phi[..total], &mut ws.c_mv[..total]);
    let inv_k0 = 1.0 / k_init;
    Ok(ws.c_mv[..total]
        .iter()
        .zip(&ws.c_q[..total])
        .map(|(&m, &qi)| (m - inv_k0 * qi).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Solves the condensed coarse `1G`/`2G` eigenvalue problem via adaptive Wielandt iteration.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse Wielandt solver"
)]
fn solve_coarse_eigenvalue_ws(
    op: &CoarseOpView<'_>,
    k_init: f64,
    phi_init: &[f64],
    tol: f64,
    max_outer: usize,
    called_from_cmfd: bool,
    max_inner: usize,
    gmres_restart: usize,
    ws: &mut CoarseSolveWorkspace,
) -> Result<(f64, usize), NeutronicsError> {
    let total = op.n_coarse * op.n_cells;
    if phi_init.len() != total
        || !k_init.is_finite()
        || k_init <= 0.0
        || !tol.is_finite()
        || tol <= 0.0
        || max_outer == 0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid CoarseCmfdOperator::solve_eigenvalue inputs".to_string(),
        ));
    }
    op.reset_cycle_preconds(&mut ws.precond);
    let res0 = init_coarse_eigen_state(op, k_init, phi_init, ws)?;
    let skip_gate = if called_from_cmfd {
        (tol * 0.1).min(1.0e-11)
    } else {
        tol
    };
    if res0 <= skip_gate {
        return Ok((k_init, 0));
    }
    let eff_tol = tol;

    let mut k = k_init;
    let mut k_prev = k_init;
    let mut outer_rel = res0.clamp(eff_tol.min(1.0e-6), 1.0);
    let warm_limit = usize::from(res0 >= 0.05);
    let inner_floor = (eff_tol * 0.01).clamp(1.0e-13, 1.0e-4);
    let mut delta_min = if op.n_coarse == 2 { 0.14_f64 } else { 0.08_f64 };

    for iter in 0..max_outer {
        let inner_tol = eisenstat_walker_tol(outer_rel, inner_floor);
        let k_next = if iter < warm_limit {
            solve_m_inv_ws(op, true, inner_tol, max_inner, gmres_restart, ws)?;
            if op.n_coarse == 1 {
                for (dst, (&df, &p)) in ws.c_q_t[..total]
                    .iter_mut()
                    .zip(ws.precond.diag_f[..total].iter().zip(&ws.c_phi_t[..total]))
                {
                    *dst = df * p;
                }
            } else {
                op.apply_f_into(&ws.c_phi_t[..total], &mut ws.c_q_t[..total]);
            }
            let qq = dot(&ws.c_q[..total], &ws.c_q[..total]);
            let qq_t = dot(&ws.c_q[..total], &ws.c_q_t[..total]);
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "non-positive coarse warmup Rayleigh quotient".to_string(),
                ));
            }
            qq_t / qq
        } else {
            shifted_wielandt_step_ws(
                op,
                k,
                k_prev,
                &mut delta_min,
                (inner_tol, max_inner, gmres_restart),
                ws,
            )?
        };

        let qt_norm = dot(&ws.c_q_t[..total], &ws.c_q_t[..total]).sqrt();
        if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "coarse fission norm collapsed".to_string(),
            ));
        }
        for i in 0..total {
            ws.c_phi_t[i] /= qt_norm;
            ws.c_q_t[i] /= qt_norm;
        }
        let dk = (k_next - k).abs();
        let dq = ws.c_q_t[..total]
            .iter()
            .zip(&ws.c_q[..total])
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        outer_rel = dq.max(dk / k_next.max(1.0e-30));
        k_prev = k;
        k = k_next;
        ws.c_phi[..total].copy_from_slice(&ws.c_phi_t[..total]);
        ws.c_q[..total].copy_from_slice(&ws.c_q_t[..total]);

        if dk <= eff_tol * k.max(1.0) && dq <= eff_tol {
            return Ok((k, iter + 1));
        }
    }
    if called_from_cmfd {
        return Ok((k, max_outer));
    }
    Err(NeutronicsError::NonConverged(format!(
        "coarse CMFD eigensolve did not converge in {max_outer} iterations"
    )))
}

// - structures section                                                               - //

/// Condensed `1`-group or `2`-group non-symmetric CMFD operator preserving exact fine-group
/// reaction rates, net face currents, and boundary currents.
#[derive(Clone, Debug)]
pub struct CoarseCmfdOperator {
    /// Number of spatial mesh cells.
    pub n_cells: usize,
    /// Number of coarse energy groups (`1` or `2`).
    pub n_coarse: usize,
    /// Cell volumes `[cm^3]`.
    pub cell_volumes: Vec<f64>,
    /// Non-symmetric within-coarse-group CSR operators `[n_coarse]`.
    pub within_group: Vec<CsrMatrixF64>,
    /// Diagonal entry index per cell inside each `within_group[c]`.
    pub diag_slots: Vec<usize>,
    /// Flux-weighted coarse removal cross-section `[i * n_coarse + c]`.
    pub sig_r_coarse: Vec<f64>,
    /// Flux-weighted coarse diffusion coefficient `[i * n_coarse + c]`.
    pub d_coarse: Vec<f64>,
    /// Inter-coarse-group scattering `[i * n_coarse * n_coarse + c_dst * n_coarse + c_src]`.
    pub sig_s_offdiag: Vec<f64>,
    /// Whether any cell exhibits coarse upscatter (`c_src > c_dst`).
    pub has_upscatter: bool,
    /// Flux-weighted coarse fission neutron production `[i * n_coarse + c]`.
    pub nu_sig_f: Vec<f64>,
    /// Summed coarse fission spectrum `[i * n_coarse + c]`.
    pub chi: Vec<f64>,
    /// Coarse harmonic face transmissibility `tau_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub tau_faces: Vec<f64>,
    /// Coarse face coupling correction `d_hat_{C,f}` (`[c * n_faces + f]`, `0` on boundary).
    pub d_hat_faces: Vec<f64>,
    /// Coarse boundary equivalence coefficient `H_{C,b}` (`[c * n_faces + f]`, `0` on interior).
    pub h_bnd_faces: Vec<f64>,
}

impl CoarseCmfdOperator {
    // functions
    /// Total coarse degrees of freedom (`n_coarse * n_cells`).
    #[must_use]
    pub fn total_dof(&self) -> usize {
        self.n_coarse * self.n_cells
    }

    /// Evaluates `y = M_cmfd * x` (within-group loss/leakage minus inter-coarse-group scatter).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc || self.within_group.len() != gc {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator::apply_m length mismatch".to_string(),
            ));
        }
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let mut y = vec![0.0_f64; gc * nc];
        view.apply_m_into(x, &mut y);
        Ok(y)
    }

    /// Evaluates `y = F_cmfd * x` (coarse fission source).
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len() != self.total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let nc = self.n_cells;
        let gc = self.n_coarse;
        if x.len() != gc * nc {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator::apply_f length mismatch".to_string(),
            ));
        }
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let mut y = vec![0.0_f64; gc * nc];
        view.apply_f_into(x, &mut y);
        Ok(y)
    }

    /// Slab `ILU(0)` plan of the coarse pattern (`C26` windows).
    fn ilu_plan(&self) -> Result<SlabIluPlan, NeutronicsError> {
        let mat0 = self.within_group.first().ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "invalid CoarseCmfdOperator dimensions".to_string(),
            )
        })?;
        SlabIluPlan::build(
            self.n_cells,
            CsrPattern {
                indptr: &mat0.indptr,
                indices: &mat0.indices,
                diag_slots: &self.diag_slots,
            },
        )
        .ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "CoarseCmfdOperator pattern rejected by the C26 slab row windows"
                    .to_string(),
            )
        })
    }

    fn as_view<'a>(
        &'a self,
        plan: &'a SlabIluPlan,
    ) -> Result<CoarseOpView<'a>, NeutronicsError> {
        let gc = self.n_coarse;
        if gc == 0
            || self.within_group.len() != gc
            || self.diag_slots.len() != self.n_cells
            || self.cell_volumes.len() != self.n_cells
        {
            return Err(NeutronicsError::InvalidInput(
                "invalid CoarseCmfdOperator dimensions".to_string(),
            ));
        }
        let mat0 = &self.within_group[0];
        let nnz = mat0.values.len();
        if self
            .within_group
            .iter()
            .any(|m| m.values.len() != nnz || m.indptr.len() != self.n_cells + 1)
        {
            return Err(NeutronicsError::InvalidInput(
                "CoarseCmfdOperator within_group CSR shape mismatch".to_string(),
            ));
        }
        Ok(CoarseOpView {
            n_cells: self.n_cells,
            n_coarse: gc,
            indptr: &mat0.indptr,
            indices: &mat0.indices,
            diag_slots: &self.diag_slots,
            plan,
            cell_volumes: &self.cell_volumes,
            within: CoarseWithin::Csrs(&self.within_group),
            sig_s_offdiag: &self.sig_s_offdiag,
            has_upscatter: self.has_upscatter,
            nu_sig_f: &self.nu_sig_f,
            chi: &self.chi,
        })
    }

    /// Solves the non-symmetric coarse CMFD generalized eigenvalue problem
    /// `M_cmfd Phi = (1 / k_cmfd) F_cmfd Phi` via Wielandt-shifted GMRES/BiCGSTAB with ILU(0).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if initial guess is non-fissile, preconditioning fails, or iterations do not converge.
    pub fn solve_eigenvalue(
        &self,
        k_init: f64,
        phi_init: &[f64],
        tol: f64,
        max_outer: usize,
        max_inner: usize,
        gmres_restart: usize,
    ) -> Result<(f64, Vec<f64>, usize), NeutronicsError> {
        let plan = self.ilu_plan()?;
        let view = self.as_view(&plan)?;
        let nnz = self.within_group[0].values.len();
        let mut ws =
            CoarseSolveWorkspace::new(self.n_cells, self.n_coarse, nnz, gmres_restart);
        let (k, iters) = solve_coarse_eigenvalue_ws(
            &view,
            k_init,
            phi_init,
            tol,
            max_outer,
            false,
            max_inner,
            gmres_restart,
            &mut ws,
        )?;
        Ok((k, ws.c_phi, iters))
    }
}

/// Reusable cell-major flux-transposition and collapsed coarse cross-section buffers.
struct CellCollapseBuffers {
    p0_cell: Vec<f64>,
    p0h_cell: Vec<f64>,
    phi_c_raw: Vec<f64>,
    phi_c_pos: Vec<f64>,
    sig_r_coarse: Vec<f64>,
    sig_bz_coarse: Vec<f64>,
    d_coarse: Vec<f64>,
    sig_s_offdiag: Vec<f64>,
    has_upscatter: bool,
    nu_sig_f: Vec<f64>,
    chi: Vec<f64>,
    scat_rates: Vec<f64>,
}

impl CellCollapseBuffers {
    // constructors
    fn new(nc: usize, ng: usize, gc: usize, mode: TransportMode) -> Self {
        let is_sp3 = mode == TransportMode::TransportSp3;
        Self {
            p0_cell: vec![0.0_f64; nc * ng],
            p0h_cell: if is_sp3 {
                vec![0.0_f64; nc * ng]
            } else {
                Vec::new()
            },
            phi_c_raw: vec![0.0_f64; gc * nc],
            phi_c_pos: vec![0.0_f64; gc * nc],
            sig_r_coarse: vec![0.0_f64; nc * gc],
            sig_bz_coarse: vec![0.0_f64; nc * gc],
            d_coarse: vec![0.0_f64; nc * gc],
            sig_s_offdiag: vec![0.0_f64; nc * gc * gc],
            has_upscatter: false,
            nu_sig_f: vec![0.0_f64; nc * gc],
            chi: vec![0.0_f64; nc * gc],
            scat_rates: vec![0.0_f64; gc * gc],
        }
    }
}

// - functions section                                                                - //

/// Transposes group-major flux slice `[g * dof_g + ...]` into cell-major `p0_cell`/`p0h_cell`
/// (`[loc_i * ng + g]`) for a contiguous cell chunk.
fn transpose_flux_chunk(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    phi: &[f64],
    i_start: usize,
    p0_chunk: &mut [f64],
    p0h_chunk: &mut [f64],
) {
    let chunk_cells = p0_chunk.len() / ng;
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    for g in 0..ng {
        match mode {
            TransportMode::TransportSp3 => {
                let xg = &phi
                    [g * dof_g + 2 * i_start..g * dof_g + 2 * (i_start + chunk_cells)];
                for (loc_i, pair) in xg.as_chunks::<2>().0.iter().enumerate() {
                    let cell_g = loc_i * ng + g;
                    p0_chunk[cell_g] = pair[0] - 2.0 * pair[1];
                    p0h_chunk[cell_g] = pair[0];
                }
            }
            TransportMode::DiffusionP1 => {
                let xg = &phi[g * dof_g + i_start..g * dof_g + i_start + chunk_cells];
                for (loc_i, &val) in xg.iter().enumerate() {
                    p0_chunk[loc_i * ng + g] = val;
                }
            }
        }
    }
}

/// Parallel/serial transpose of group-major fine flux into cell-major scalar and `phi0_hat` caches.
fn transpose_flux_by_cell_into(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    phi: &[f64],
    p0_cell: &mut [f64],
    p0h_cell: &mut [f64],
) {
    if nc * ng < 131_072 {
        transpose_flux_chunk(mode, nc, ng, phi, 0, p0_cell, p0h_cell);
        return;
    }
    let slabs = rayon::current_num_threads().clamp(2, 8);
    let chunk_cells = nc.div_ceil(slabs).max(64);
    let elem_chunk = chunk_cells * ng;
    if mode == TransportMode::TransportSp3 {
        p0_cell
            .par_chunks_mut(elem_chunk)
            .zip(p0h_cell.par_chunks_mut(elem_chunk))
            .enumerate()
            .for_each(|(blk, (p0_c, p0h_c))| {
                transpose_flux_chunk(mode, nc, ng, phi, blk * chunk_cells, p0_c, p0h_c);
            });
    } else {
        p0_cell
            .par_chunks_mut(elem_chunk)
            .enumerate()
            .for_each(|(blk, p0_c)| {
                transpose_flux_chunk(mode, nc, ng, phi, blk * chunk_cells, p0_c, &mut []);
            });
    }
}

/// Collapses one fine cell's cross sections into 1 energy group using flux weighting (or unweighted
/// fallback when total flux is below `flux_floor`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal per-cell 1G XS collapse kernel"
)]
fn collapse_cell_1g_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    flux_floor: f64,
    i: usize,
    p0_i: &[f64],
    p0h_i: &[f64],
    raw_i: &mut f64,
    pos_i: &mut f64,
    sig_r_i: &mut f64,
    sig_bz_i: &mut f64,
    d_i: &mut f64,
    nsf_i: &mut f64,
) {
    let ng = cache.n_groups;
    let xs_base = i * ng;
    let prod = cache.production(xs);
    let scat_cell = &cache.scat_col[xs_base..xs_base + ng];
    let (mut sum_p0, mut sum_st, mut sum_scat, mut sum_d0, mut sum_d0h, mut sum_nsf) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for g in 0..ng {
        let idx = xs_base + g;
        let p0 = p0_i[g];
        sum_p0 += p0;
        sum_st += xs.sig_t[idx] * p0;
        sum_scat += scat_cell[g] * p0;
        sum_d0 += xs.d0[idx] * p0;
        if cache.bz2 != 0.0 {
            sum_d0h += xs.d0[idx] * p0h_i[g];
        }
        sum_nsf += prod[idx] * p0;
    }
    *raw_i = sum_p0;
    if sum_p0 > flux_floor {
        *pos_i = sum_p0;
        *sig_r_i = (sum_st - sum_scat) / sum_p0;
        let d_val = sum_d0 / sum_p0;
        *d_i = if d_val > 0.0 && d_val.is_finite() {
            d_val
        } else {
            xs.d0[xs_base..xs_base + ng].iter().sum::<f64>() / usize_to_f64(ng)
        };
        *sig_bz_i = if cache.bz2 == 0.0 {
            0.0
        } else {
            cache.bz2 * sum_d0h / sum_p0
        };
        *nsf_i = sum_nsf / sum_p0;
    } else {
        let count_f = usize_to_f64(ng);
        let uw_st: f64 = xs.sig_t[xs_base..xs_base + ng].iter().sum();
        let uw_d0: f64 = xs.d0[xs_base..xs_base + ng].iter().sum();
        let uw_nsf: f64 = prod[xs_base..xs_base + ng].iter().sum();
        *pos_i = flux_floor;
        *sig_r_i = (uw_st - cache.sum_s_unw[i]) / count_f;
        *d_i = uw_d0 / count_f;
        *sig_bz_i = cache.bz2 * *d_i;
        *nsf_i = uw_nsf / count_f;
    }
}

// - types section                                                                    - //

type Collapse2gFluxOut<'a> = (&'a mut f64, &'a mut f64, &'a mut f64, &'a mut f64);
type Collapse2gXsOut<'a> = (
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
);

// - functions section                                                                - //

fn collapse_cell_1g_into(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    if nc * ng < 131_072 {
        for i in 0..nc {
            let xs_base = i * ng;
            let p0_i = &bufs.p0_cell[xs_base..xs_base + ng];
            let p0h_i = if bufs.p0h_cell.is_empty() {
                p0_i
            } else {
                &bufs.p0h_cell[xs_base..xs_base + ng]
            };
            collapse_cell_1g_item(
                cache,
                xs,
                flux_floor,
                i,
                p0_i,
                p0h_i,
                &mut bufs.phi_c_raw[i],
                &mut bufs.phi_c_pos[i],
                &mut bufs.sig_r_coarse[i],
                &mut bufs.sig_bz_coarse[i],
                &mut bufs.d_coarse[i],
                &mut bufs.nu_sig_f[i],
            );
        }
    } else {
        let slabs = rayon::current_num_threads().clamp(2, 8);
        let chunk = nc.div_ceil(slabs).max(64);
        let p0_all = &bufs.p0_cell;
        let p0h_all = &bufs.p0h_cell;
        (
            bufs.phi_c_raw.par_chunks_mut(chunk),
            bufs.phi_c_pos.par_chunks_mut(chunk),
            bufs.sig_r_coarse.par_chunks_mut(chunk),
            bufs.sig_bz_coarse.par_chunks_mut(chunk),
            bufs.d_coarse.par_chunks_mut(chunk),
            bufs.nu_sig_f.par_chunks_mut(chunk),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(blk, (raw_c, pos_c, sr_c, sbz_c, d_c, nsf_c))| {
                let i_start = blk * chunk;
                for loc in 0..raw_c.len() {
                    let i = i_start + loc;
                    let xs_base = i * ng;
                    let p0_i = &p0_all[xs_base..xs_base + ng];
                    let p0h_i = if p0h_all.is_empty() {
                        p0_i
                    } else {
                        &p0h_all[xs_base..xs_base + ng]
                    };
                    collapse_cell_1g_item(
                        cache,
                        xs,
                        flux_floor,
                        i,
                        p0_i,
                        p0h_i,
                        &mut raw_c[loc],
                        &mut pos_c[loc],
                        &mut sr_c[loc],
                        &mut sbz_c[loc],
                        &mut d_c[loc],
                        &mut nsf_c[loc],
                    );
                }
            });
    }
}

fn collapse_cell_2g_parallel(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let (gs0, ge0) = group_map.coarse_bounds[0];
    let (gs1, ge1) = group_map.coarse_bounds[1];
    let slabs = rayon::current_num_threads().clamp(2, 8);
    let chunk = nc.div_ceil(slabs).max(64);
    let p0_all = &bufs.p0_cell;
    let p0h_all = &bufs.p0h_cell;
    let (raw0, raw1) = bufs.phi_c_raw.split_at_mut(nc);
    let (pos0, pos1) = bufs.phi_c_pos.split_at_mut(nc);
    let any_upscat: bool = (
        raw0.par_chunks_mut(chunk),
        raw1.par_chunks_mut(chunk),
        pos0.par_chunks_mut(chunk),
        pos1.par_chunks_mut(chunk),
        bufs.sig_r_coarse.par_chunks_mut(2 * chunk),
        bufs.sig_bz_coarse.par_chunks_mut(2 * chunk),
        bufs.d_coarse.par_chunks_mut(2 * chunk),
        bufs.nu_sig_f.par_chunks_mut(2 * chunk),
        bufs.sig_s_offdiag.par_chunks_mut(4 * chunk),
    )
        .into_par_iter()
        .enumerate()
        .map(|(blk, (r0, r1, p0, p1, sr, sbz, d, nsf, ss))| {
            let i_start = blk * chunk;
            let mut upscat = false;
            for loc in 0..r0.len() {
                let i = i_start + loc;
                let xs_base = i * ng;
                let p0_i = &p0_all[xs_base..xs_base + ng];
                let p0h_i = if p0h_all.is_empty() {
                    p0_i
                } else {
                    &p0h_all[xs_base..xs_base + ng]
                };
                let u = collapse_cell_2g_item(
                    cache,
                    xs,
                    ((gs0, ge0), (gs1, ge1)),
                    flux_floor,
                    i,
                    p0_i,
                    p0h_i,
                    (&mut r0[loc], &mut r1[loc], &mut p0[loc], &mut p1[loc]),
                    (
                        &mut sr[2 * loc..2 * loc + 2],
                        &mut sbz[2 * loc..2 * loc + 2],
                        &mut d[2 * loc..2 * loc + 2],
                        &mut nsf[2 * loc..2 * loc + 2],
                        &mut ss[4 * loc..4 * loc + 4],
                    ),
                );
                upscat |= u;
            }
            upscat
        })
        .reduce(|| false, |a, b| a || b);
    bufs.has_upscatter = any_upscat;
}

/// Dispatches flux transposition and `1G`/`2G`/multi-group cell cross-section condensation.
fn collapse_cell_xs_into(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let gc = group_map.n_coarse;
    bufs.has_upscatter = false;
    bufs.chi.copy_from_slice(&cache.chi_coarse);

    transpose_flux_by_cell_into(
        cache.mode,
        nc,
        ng,
        phi,
        &mut bufs.p0_cell,
        &mut bufs.p0h_cell,
    );

    if gc == 1 {
        collapse_cell_1g_into(cache, xs, flux_floor, bufs);
    } else if gc == 2 && nc * ng >= 131_072 {
        collapse_cell_2g_parallel(cache, xs, group_map, flux_floor, bufs);
    } else {
        for i in 0..nc {
            collapse_cell_mg_item(cache, xs, group_map, flux_floor, i, bufs);
        }
    }
}

/// Collapses one fine cell into 2 coarse groups, returning `true` if nonzero upscatter exists.
#[allow(
    clippy::too_many_arguments,
    reason = "internal per-cell 2G XS collapse kernel for parallel chunks"
)]
fn collapse_cell_2g_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    bounds: ((usize, usize), (usize, usize)),
    flux_floor: f64,
    i: usize,
    p0_i: &[f64],
    p0h_i: &[f64],
    flux_out: Collapse2gFluxOut<'_>,
    xs_out: Collapse2gXsOut<'_>,
) -> bool {
    let ng = cache.n_groups;
    let xs_base = i * ng;
    let prod = cache.production(xs);
    let scat_cell = &cache.scat_col[i * 2 * ng..(i + 1) * 2 * ng];
    let unw_cell = &cache.sum_s_unw[i * 4..(i + 1) * 4];
    let ((gs0, ge0), (gs1, ge1)) = bounds;
    let [c0, c1] = [&scat_cell[..ng], &scat_cell[ng..2 * ng]];
    let (mut s00, mut s01, mut s10, mut s11) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for g in gs0..ge0 {
        let p = p0_i[g];
        s00 += c0[g] * p;
        s10 += c1[g] * p;
    }
    for g in gs1..ge1 {
        let p = p0_i[g];
        s01 += c0[g] * p;
        s11 += c1[g] * p;
    }
    let (raw0, raw1, pos0, pos1) = flux_out;
    let (sr, sbz, d, nsf, ss) = xs_out;
    let mut raws = [0.0_f64; 2];
    for (c, (gs, ge)) in [(gs0, ge0), (gs1, ge1)].into_iter().enumerate() {
        let (mut sp0, mut sst, mut sd0, mut sd0h, mut snsf) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for g in gs..ge {
            let idx = xs_base + g;
            let p0 = p0_i[g];
            sp0 += p0;
            sst += xs.sig_t[idx] * p0;
            sd0 += xs.d0[idx] * p0;
            if cache.bz2 != 0.0 {
                sd0h += xs.d0[idx] * p0h_i[g];
            }
            snsf += prod[idx] * p0;
        }
        raws[c] = sp0;
        let s_self = if c == 0 { s00 } else { s11 };
        if sp0 > flux_floor {
            sr[c] = (sst - s_self) / sp0;
            let dv = sd0 / sp0;
            d[c] = if dv > 0.0 && dv.is_finite() {
                dv
            } else {
                xs.d0[xs_base + gs..xs_base + ge].iter().sum::<f64>()
                    / usize_to_f64(ge - gs)
            };
            sbz[c] = if cache.bz2 == 0.0 {
                0.0
            } else {
                cache.bz2 * sd0h / sp0
            };
            nsf[c] = snsf / sp0;
        } else {
            let cf = usize_to_f64(ge - gs);
            let uw_st: f64 = xs.sig_t[xs_base + gs..xs_base + ge].iter().sum();
            let uw_d0: f64 = xs.d0[xs_base + gs..xs_base + ge].iter().sum();
            let uw_nsf: f64 = prod[xs_base + gs..xs_base + ge].iter().sum();
            sr[c] = (uw_st - unw_cell[c * 2 + c]) / cf;
            d[c] = uw_d0 / cf;
            sbz[c] = cache.bz2 * d[c];
            nsf[c] = uw_nsf / cf;
        }
    }
    *raw0 = raws[0];
    *raw1 = raws[1];
    *pos0 = if raws[0] > flux_floor {
        raws[0]
    } else {
        flux_floor
    };
    *pos1 = if raws[1] > flux_floor {
        raws[1]
    } else {
        flux_floor
    };
    let v01 = if raws[1] > flux_floor {
        s01 / raws[1]
    } else {
        unw_cell[1] / usize_to_f64(ge1 - gs1)
    };
    let v10 = if raws[0] > flux_floor {
        s10 / raws[0]
    } else {
        unw_cell[2] / usize_to_f64(ge0 - gs0)
    };
    ss[1] = v01;
    ss[2] = v10;
    v01 != 0.0
}

/// Generic `G_c`-group flux-weighted cell cross-section collapse (with `flux_floor` guard).
fn collapse_cell_mg_item(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    i: usize,
    bufs: &mut CellCollapseBuffers,
) {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let gc = group_map.n_coarse;
    let xs_base = i * ng;
    let prod = cache.production(xs);
    let p0_i = &bufs.p0_cell[xs_base..xs_base + ng];
    let p0h_i = if bufs.p0h_cell.is_empty() {
        p0_i
    } else {
        &bufs.p0h_cell[xs_base..xs_base + ng]
    };
    let scat_cell = &cache.scat_col[i * gc * ng..(i + 1) * gc * ng];
    let unw_cell = &cache.sum_s_unw[i * gc * gc..(i + 1) * gc * gc];

    for c_dst in 0..gc {
        let col_dst = &scat_cell[c_dst * ng..(c_dst + 1) * ng];
        for (c_src, &(gs_s, ge_s)) in group_map.coarse_bounds.iter().enumerate() {
            let mut acc = 0.0_f64;
            for g_src in gs_s..ge_s {
                acc += col_dst[g_src] * p0_i[g_src];
            }
            bufs.scat_rates[c_dst * gc + c_src] = acc;
        }
    }

    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let (mut sum_p0, mut sum_st, mut sum_d0, mut sum_d0h, mut sum_nsf) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for g in gs..ge {
            let idx = xs_base + g;
            let p0 = p0_i[g];
            sum_p0 += p0;
            sum_st += xs.sig_t[idx] * p0;
            sum_d0 += xs.d0[idx] * p0;
            if cache.bz2 != 0.0 {
                sum_d0h += xs.d0[idx] * p0h_i[g];
            }
            sum_nsf += prod[idx] * p0;
        }

        bufs.phi_c_raw[c * nc + i] = sum_p0;
        let out_idx = i * gc + c;
        if sum_p0 > flux_floor {
            bufs.phi_c_pos[c * nc + i] = sum_p0;
            bufs.sig_r_coarse[out_idx] = (sum_st - bufs.scat_rates[c * gc + c]) / sum_p0;
            let d_val = sum_d0 / sum_p0;
            bufs.d_coarse[out_idx] = if d_val > 0.0 && d_val.is_finite() {
                d_val
            } else {
                xs.d0[xs_base + gs..xs_base + ge].iter().sum::<f64>()
                    / usize_to_f64(ge - gs)
            };
            bufs.sig_bz_coarse[out_idx] = if cache.bz2 == 0.0 {
                0.0
            } else {
                cache.bz2 * sum_d0h / sum_p0
            };
            bufs.nu_sig_f[out_idx] = sum_nsf / sum_p0;
        } else {
            let count_f = usize_to_f64(ge - gs);
            let uw_st: f64 = xs.sig_t[xs_base + gs..xs_base + ge].iter().sum();
            let uw_d0: f64 = xs.d0[xs_base + gs..xs_base + ge].iter().sum();
            let uw_nsf: f64 = prod[xs_base + gs..xs_base + ge].iter().sum();
            bufs.phi_c_pos[c * nc + i] = flux_floor;
            bufs.sig_r_coarse[out_idx] = (uw_st - unw_cell[c * gc + c]) / count_f;
            bufs.d_coarse[out_idx] = uw_d0 / count_f;
            bufs.sig_bz_coarse[out_idx] = cache.bz2 * bufs.d_coarse[out_idx];
            bufs.nu_sig_f[out_idx] = uw_nsf / count_f;
        }
    }

    let s_base = i * gc * gc;
    for c_dst in 0..gc {
        for c_src in 0..gc {
            if c_src == c_dst {
                continue;
            }
            let (gs_s, ge_s) = group_map.coarse_bounds[c_src];
            let val = if bufs.phi_c_raw[c_src * nc + i] > flux_floor {
                bufs.scat_rates[c_dst * gc + c_src] / bufs.phi_c_raw[c_src * nc + i]
            } else {
                unw_cell[c_dst * gc + c_src] / usize_to_f64(ge_s - gs_s)
            };
            bufs.sig_s_offdiag[s_base + c_dst * gc + c_src] = val;
            bufs.has_upscatter |= c_src > c_dst && val != 0.0;
        }
    }
}

/// Computes area-integrated coarse-group net current `A * J` across one interior face from
/// external `face_j0` or fine `P1`/`SP3` harmonic transmissibilities.
#[inline]
fn compute_interior_aj(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    int_idx: usize,
    iface: &InteriorFaceSlot,
    gs: usize,
    ge: usize,
    face_j0: Option<&[f64]>,
) -> f64 {
    if let Some(j0) = face_j0 {
        let nf = cache.n_faces;
        let mut sum = 0.0_f64;
        for g in gs..ge {
            sum += iface.area * j0[g * nf + iface.f_idx];
        }
        return sum;
    }
    let ng = cache.n_groups;
    let p0h = if bufs.p0h_cell.is_empty() {
        &bufs.p0_cell
    } else {
        &bufs.p0h_cell
    };
    let p_own = &p0h[iface.owner * ng + gs..iface.owner * ng + ge];
    let p_nei = &p0h[iface.neighbor * ng + gs..iface.neighbor * ng + ge];
    let tau_f = &cache.fine_tau0_fm[int_idx * ng + gs..int_idx * ng + ge];
    let (t4, t_rem) = tau_f.as_chunks::<4>();
    let (o4, o_rem) = p_own.as_chunks::<4>();
    let (n4, n_rem) = p_nei.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ((tc, oc), nc) in t4.iter().zip(o4).zip(n4) {
        s0 += tc[0] * (oc[0] - nc[0]);
        s1 += tc[1] * (oc[1] - nc[1]);
        s2 += tc[2] * (oc[2] - nc[2]);
        s3 += tc[3] * (oc[3] - nc[3]);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for ((&t, &o), &n) in t_rem.iter().zip(o_rem).zip(n_rem) {
        sum += t * (o - n);
    }
    sum
}

/// Computes area-integrated coarse-group outward boundary current `A * J` from external `face_j0`
/// or fine Marshak `[h00, h02]` surface coefficients.
#[inline]
fn compute_boundary_aj(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    phi: &[f64],
    bface: &BoundaryFaceSlot,
    gs: usize,
    ge: usize,
    face_j0: Option<&[f64]>,
) -> f64 {
    if let Some(j0) = face_j0 {
        let nf = cache.n_faces;
        let mut sum = 0.0_f64;
        for g in gs..ge {
            sum += bface.area * j0[g * nf + bface.f_idx];
        }
        return sum;
    }
    let ng = cache.n_groups;
    let nc = cache.n_cells;
    let b_h = &cache.fine_bnd_h_fm[bface.bnd_idx * ng + gs..bface.bnd_idx * ng + ge];
    let mut sum = 0.0_f64;
    match cache.mode {
        TransportMode::DiffusionP1 => {
            let p_own = &bufs.p0_cell[bface.owner * ng + gs..bface.owner * ng + ge];
            for k in 0..(ge - gs) {
                sum += b_h[k][0] * p_own[k];
            }
        }
        TransportMode::TransportSp3 => {
            let p_own = &bufs.p0h_cell[bface.owner * ng + gs..bface.owner * ng + ge];
            let dof_g = 2 * nc;
            let p2_idx = 2 * bface.owner + 1;
            for (k, g) in (gs..ge).enumerate() {
                sum += b_h[k][0] * p_own[k] + b_h[k][1] * phi[g * dof_g + p2_idx];
            }
        }
    }
    bface.area * sum
}

/// Assembles one coarse group's non-symmetric CSR diffusion+drift matrix (`odCMFD` nonlinear
/// coupling factor `D_hat`) and optional face-diagnostic outputs.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation per-coarse-group CSR matrix and face-coupling assembly helper"
)]
fn assemble_coarse_group_within_into(
    cache: &CmfdMeshCache,
    bufs: &CellCollapseBuffers,
    phi: &[f64],
    c: usize,
    gs_ge: (usize, usize),
    gc: usize,
    od_damping: f64,
    face_j0: Option<&[f64]>,
    aj_int: &mut [f64],
    values: &mut [f64],
    mut face_diag_out: Option<(&mut [f64], &mut [f64], &mut [f64])>,
) {
    let nc = cache.n_cells;
    let nf = cache.n_faces;
    let (gs, ge) = gs_ge;
    values.fill(0.0);
    let c_cell_off = c * nc;
    let c_face_off = c * nf;

    for (i, (&vol, &ds)) in cache.cell_volumes.iter().zip(&cache.diag_slots).enumerate() {
        let idx = i * gc + c;
        // `C31`: a negative collapsed removal (the fine scalar flux can still have negative
        // entries early in the iteration) is clamped to zero so the coarse diagonal stays
        // non-negative; NaN propagates. Inactive at convergence.
        let removal = bufs.sig_r_coarse[idx] + bufs.sig_bz_coarse[idx];
        values[ds] += vol * if removal < 0.0 { 0.0 } else { removal };
    }
    let phi_c_slice = &bufs.phi_c_pos[c_cell_off..c_cell_off + nc];
    let phi_max = phi_c_slice.iter().copied().fold(0.0_f64, f64::max);
    let safe_phi_floor = (1.0e-10 * phi_max).max(1.0e-30);

    let par_aj = face_j0.is_none() && cache.interior_faces.len() * (ge - gs) >= 131_072;
    if par_aj {
        let slabs = rayon::current_num_threads().clamp(2, 8);
        let chunk = cache.interior_faces.len().div_ceil(slabs).max(256);
        aj_int
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(blk, aj_c)| {
                let start = blk * chunk;
                for (loc, aj_out) in aj_c.iter_mut().enumerate() {
                    let int_idx = start + loc;
                    *aj_out = compute_interior_aj(
                        cache,
                        bufs,
                        int_idx,
                        &cache.interior_faces[int_idx],
                        gs,
                        ge,
                        None,
                    );
                }
            });
    }

    for (int_idx, iface) in cache.interior_faces.iter().enumerate() {
        let aj = if par_aj {
            aj_int[int_idx]
        } else {
            compute_interior_aj(cache, bufs, int_idx, iface, gs, ge, face_j0)
        };
        let phi_i = bufs.phi_c_pos[c_cell_off + iface.owner];
        let phi_j = bufs.phi_c_pos[c_cell_off + iface.neighbor];
        let d_i = bufs.d_coarse[iface.owner * gc + c];
        let d_j = bufs.d_coarse[iface.neighbor * gc + c];
        let h_f = iface.d_own + iface.d_nei;
        let d_od_i = if od_damping > 0.0 {
            d_i + 0.25 * od_damping * h_f
        } else {
            d_i
        };
        let d_od_j = if od_damping > 0.0 {
            d_j + 0.25 * od_damping * h_f
        } else {
            d_j
        };
        let tau_raw = iface.area / (iface.d_own / d_od_i + iface.d_nei / d_od_j);
        let raw_d_hat = (tau_raw * (phi_i - phi_j) - aj) / (phi_i + phi_j);
        // `C31`: beyond `|d_hat| <= tau` switch to the current-consistent upwind pair so the coarse
        // operator stays an M-matrix (the floor-guarded clamp keeps its own band).
        let (tau_c, d_hat) = if phi_i < safe_phi_floor || phi_j < safe_phi_floor {
            (
                tau_raw,
                atome_kernel::nodal::nodal_d_hat_clamp_f64(raw_d_hat, tau_raw, 0.95)
                    .unwrap_or_else(|_| raw_d_hat.clamp(-0.95 * tau_raw, 0.95 * tau_raw)),
            )
        } else {
            consistent_face_coupling_f64(tau_raw, raw_d_hat, aj, phi_i, phi_j)
        };

        if let Some((tau_faces, d_hat_faces, _)) = &mut face_diag_out {
            tau_faces[c_face_off + iface.f_idx] = tau_c;
            d_hat_faces[c_face_off + iface.f_idx] = d_hat;
        }
        values[iface.k_ii] += tau_c - d_hat;
        values[iface.k_jj] += tau_c + d_hat;
        values[iface.k_ij] -= tau_c + d_hat;
        values[iface.k_ji] -= tau_c - d_hat;
    }

    for bface in &cache.boundary_faces {
        let aj = compute_boundary_aj(cache, bufs, phi, bface, gs, ge, face_j0);
        let phi_i = bufs.phi_c_pos[c_cell_off + bface.owner];
        let ah_b = if phi_i < safe_phi_floor {
            let d_i = bufs.d_coarse[bface.owner * gc + c];
            let h_diff =
                bface.area * (d_i / cache.cell_volumes[bface.owner].cbrt().max(1.0));
            (aj / safe_phi_floor).clamp(0.0, 100.0 * h_diff.max(1.0))
        } else {
            aj / phi_i
        };
        // `C31`: an inward net boundary current (inconsistent early iterates) would make the
        // coefficient negative; it is clamped to zero (inactive at convergence, where boundary
        // currents leave the core). NaN propagates.
        let ah_b = if ah_b < 0.0 { 0.0 } else { ah_b };
        if let Some((_, _, h_bnd_faces)) = &mut face_diag_out {
            h_bnd_faces[c_face_off + bface.f_idx] = ah_b / bface.area;
        }
        values[bface.k_ii] += ah_b;
    }
}

fn condense_with_cache(
    cache: &CmfdMeshCache,
    phi: &[f64],
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    od_damping: f64,
    flux_floor: f64,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    let nc = cache.n_cells;
    let ng = cache.n_groups;
    let nf = cache.n_faces;
    let gc = group_map.n_coarse;
    let dof_g = match cache.mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    if phi.len() != ng * dof_g {
        return Err(NeutronicsError::InvalidInput(
            "condense_cmfd_operator flux vector length mismatch".to_string(),
        ));
    }
    if !od_damping.is_finite()
        || od_damping < 0.0
        || !flux_floor.is_finite()
        || flux_floor <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid od_damping or flux_floor in CMFD condensation".to_string(),
        ));
    }
    if let Some(j0) = face_j0
        && j0.len() != ng * nf
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "face_j0 length ({}) != n_groups * n_faces ({})",
            j0.len(),
            ng * nf
        )));
    }

    let mut bufs = CellCollapseBuffers::new(nc, ng, gc, cache.mode);
    collapse_cell_xs_into(cache, xs, phi, group_map, flux_floor, &mut bufs);

    let nc_u32 = usize_to_u32(nc)?;
    let nnz = cache.indices.len();
    let mut within_group = Vec::with_capacity(gc);
    let mut tau_faces = vec![0.0_f64; gc * nf];
    let mut d_hat_faces = vec![0.0_f64; gc * nf];
    let mut h_bnd_faces = vec![0.0_f64; gc * nf];
    let mut aj_int = vec![0.0_f64; cache.interior_faces.len()];

    for (c, &gs_ge) in group_map.coarse_bounds.iter().enumerate() {
        let mut values = vec![0.0_f64; nnz];
        assemble_coarse_group_within_into(
            cache,
            &bufs,
            phi,
            c,
            gs_ge,
            gc,
            od_damping,
            face_j0,
            &mut aj_int,
            &mut values,
            Some((&mut tau_faces, &mut d_hat_faces, &mut h_bnd_faces)),
        );
        within_group.push(CsrMatrixF64 {
            n_rows: nc_u32,
            n_cols: nc_u32,
            indptr: cache.indptr.clone(),
            indices: cache.indices.clone(),
            values,
        });
    }

    Ok(CoarseCmfdOperator {
        n_cells: nc,
        n_coarse: gc,
        cell_volumes: cache.cell_volumes.clone(),
        within_group,
        diag_slots: cache.diag_slots.clone(),
        sig_r_coarse: bufs.sig_r_coarse,
        d_coarse: bufs.d_coarse,
        sig_s_offdiag: bufs.sig_s_offdiag,
        has_upscatter: bufs.has_upscatter,
        nu_sig_f: bufs.nu_sig_f,
        chi: bufs.chi,
        tau_faces,
        d_hat_faces,
        h_bnd_faces,
    })
}

/// Condenses `mesh`, `xs`, and fine-group flux `phi` into a [`CoarseCmfdOperator`] for explicit
/// [`TransportMode`] (`TransportSp3` or `DiffusionP1`) with optional external face currents
/// `face_j0` (`len == n_groups * mesh.faces().len()`, indexed `g * n_faces + face_idx`).
///
/// # Errors
/// Returns [`NeutronicsError`] if mesh/XS/flux/current dimensions or parameters fail validation.
#[allow(
    clippy::too_many_arguments,
    reason = "standalone CMFD condensation accepts optional external face currents for NEM coupling"
)]
pub fn condense_cmfd_operator_with_mode(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    mode: TransportMode,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    od_damping: f64,
    flux_floor: f64,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    if group_map.n_fine != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(format!(
            "CoarseGroupMap n_fine ({}) != xs.n_groups ({})",
            group_map.n_fine, xs.n_groups
        )));
    }
    let cache =
        CmfdMeshCache::build(mesh, xs, mode, group_map, Direction::Forward, None)?;
    condense_with_cache(&cache, phi, xs, group_map, od_damping, flux_floor, face_j0)
}

/// Condenses `mesh`, `xs`, `op`, and fine-group flux `phi` into a [`CoarseCmfdOperator`]
/// (matching `sp3.rs` transmissibilities/Marshak matrices or accepting external `face_j0`).
///
/// # Errors
/// Returns [`NeutronicsError`] if mesh, `xs`, `op`, `phi`, or `face_j0` fail validation.
pub fn condense_cmfd_operator(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    cfg: &CmfdConfig,
    face_j0: Option<&[f64]>,
) -> Result<CoarseCmfdOperator, NeutronicsError> {
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(
            "MultiGroupOperator dimensions do not match MacroXsField".to_string(),
        ));
    }
    condense_cmfd_operator_with_mode(
        mesh,
        xs,
        op.mode,
        phi,
        group_map,
        cfg.od_damping,
        cfg.flux_floor,
        face_j0,
    )
}

/// Validates that all four [`EigenTol`] tolerances are finite and strictly positive.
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
            "invalid EigenTol (all tolerances must be finite and > 0.0): {tol:?}"
        )));
    }
    Ok(())
}

/// Computes relative eigenpair residual `||M phi - q / k||_2 / ||q||_2` (forward or adjoint).
fn fine_eigen_residual_ws(
    op: &MultiGroupOperator,
    dir: Direction,
    keff: f64,
    phi: &[f64],
    q: &[f64],
    scalar_scratch: &mut Vec<f64>,
    m_buf: &mut [f64],
) -> Result<f64, NeutronicsError> {
    dir.apply_m_into(op, phi, scalar_scratch, m_buf)?;
    let f_norm = dot(q, q).sqrt();
    if f_norm <= 1.0e-30 || !f_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source F * Phi vanished".to_string(),
        ));
    }
    let inv_k = 1.0 / keff;
    let res_sq: f64 = m_buf
        .iter()
        .zip(q)
        .map(|(&mi, &qi)| (mi - inv_k * qi).powi(2))
        .sum();
    Ok(res_sq.sqrt() / f_norm)
}

/// Flips `phi` in place so the largest-magnitude physical scalar flux is non-negative.
pub(crate) fn canonicalize_sign_meta(
    n_groups: usize,
    n_cells: usize,
    mode: TransportMode,
    phi: &mut [f64],
) {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * n_cells,
        TransportMode::DiffusionP1 => n_cells,
    };
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..n_groups {
        let g_off = g * dof_g;
        for i in 0..n_cells {
            let s = match mode {
                TransportMode::TransportSp3 => {
                    phi[g_off + 2 * i] - 2.0 * phi[g_off + 2 * i + 1]
                }
                TransportMode::DiffusionP1 => phi[g_off + i],
            };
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
    }
}

fn canonicalize_sign(op: &MultiGroupOperator, phi: &mut [f64]) {
    canonicalize_sign_meta(op.n_groups, op.n_cells, op.mode, phi);
}

/// Applies optimally damped multiplicative coarse-to-fine prolongation ratios to `phi`; returns
/// `false` if sign canonicalization fails or more than 25% of coarse values are non-positive.
fn prolong_multiplicative(
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    phi_c_old: &[f64],
    phi_c_new: &[f64],
    cfg: &CmfdConfig,
    omega: f64,
    phi: &mut [f64],
) -> bool {
    let nc = op.n_cells;
    let gc = group_map.n_coarse;
    let dof_g = op.dof_per_group();

    // Canonicalize coarse sign by largest volume-weighted sum.
    let mut vol_sum_new = 0.0_f64;
    let mut vol_sum_old = 0.0_f64;
    for c in 0..gc {
        let off = c * nc;
        for (i, &vol) in op.cell_volumes.iter().enumerate() {
            vol_sum_new += vol * phi_c_new[off + i];
            vol_sum_old += vol * phi_c_old[off + i];
        }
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

    let mut nonpos_count = 0_usize;
    for val in phi_c_new {
        if !(val * sign).is_finite() || (val * sign) <= 0.0 {
            nonpos_count += 1;
        }
    }
    if nonpos_count * 4 > gc * nc {
        return false;
    }

    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let off = c * nc;
        for i in 0..nc {
            let old_v = phi_c_old[off + i];
            let new_v = phi_c_new[off + i] * scale;
            let ratio = if old_v > cfg.flux_floor && new_v > 0.0 && new_v.is_finite() {
                atome_kernel::nodal::cmfd_prolong_damped_f64(
                    new_v / old_v,
                    omega,
                    cfg.min_prolong_ratio,
                    cfg.max_prolong_ratio,
                )
                .unwrap_or(1.0)
            } else {
                1.0
            };
            for g in gs..ge {
                let g_off = g * dof_g;
                match op.mode {
                    TransportMode::TransportSp3 => {
                        phi[g_off + 2 * i] *= ratio;
                        phi[g_off + 2 * i + 1] *= ratio;
                    }
                    TransportMode::DiffusionP1 => {
                        phi[g_off + i] *= ratio;
                    }
                }
            }
        }
    }
    true
}

// - structures section                                                               - //

/// Reusable host-side workspace buffers owned across all cycles of an `odCMFD` solve.
struct CmfdWorkspace {
    phi_work: Vec<f64>,
    q_work: Vec<f64>,
    fine_rhs: Vec<f64>,
    q_buf: Vec<f64>,
    m_buf: Vec<f64>,
    scalar_scratch: Vec<f64>,
    sweep_x: Vec<f64>,
    aj_int: Vec<f64>,
    within_values: Vec<Vec<f64>>,
    cell_bufs: CellCollapseBuffers,
    coarse_ws: CoarseSolveWorkspace,
    /// Spatial aggregation state (`CmfdConfig::spatial_block >= 2`).
    agg: Option<agg::AggState>,
}

impl CmfdWorkspace {
    // constructors
    fn new(
        cache: &CmfdMeshCache,
        total_fine_dof: usize,
        gc: usize,
        gmres_restart: usize,
    ) -> Self {
        let nc = cache.n_cells;
        let ng = cache.n_groups;
        let nnz = cache.indices.len();
        Self {
            phi_work: vec![0.0_f64; total_fine_dof],
            q_work: vec![0.0_f64; total_fine_dof],
            fine_rhs: vec![0.0_f64; total_fine_dof],
            q_buf: vec![0.0_f64; total_fine_dof],
            m_buf: vec![0.0_f64; total_fine_dof],
            scalar_scratch: Vec::with_capacity(nc * ng),
            sweep_x: vec![0.0_f64; total_fine_dof],
            aj_int: vec![0.0_f64; cache.interior_faces.len()],
            within_values: vec![vec![0.0_f64; nnz]; gc],
            cell_bufs: CellCollapseBuffers::new(nc, ng, gc, cache.mode),
            coarse_ws: CoarseSolveWorkspace::new(nc, gc, nnz, gmres_restart),
            agg: None,
        }
    }
}

// - functions section                                                                - //

#[allow(
    clippy::too_many_arguments,
    reason = "initializes CMFD flux and fission source with pluggable fine-group sweeper"
)]
fn initialize_cmfd_state(
    op: &MultiGroupOperator,
    dir: Direction,
    eigen_cfg: &EigenConfig,
    init_sweeps: usize,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
    fine_sweeps: &mut usize,
    fine_wall_ns: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>, f64), NeutronicsError> {
    let n = op.total_dof();
    let t0 = Instant::now();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        let mut phi = phi0.0.clone();
        let mut q = dir.apply_f(op, &phi)?;
        let q_norm = dot(&q, &q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut phi {
                *v /= q_norm;
            }
            for v in &mut q {
                *v /= q_norm;
            }
            *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
            return Ok((phi, q, k0));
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
    let mut q = dir.apply_f(op, &phi)?;
    let q0_norm = dot(&q, &q).sqrt();
    if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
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

    // `init_sweeps` fine power sweeps establish physical face currents before the first CMFD
    // solve; the last one also yields the starting Rayleigh quotient.
    let inner_cfg = (
        eisenstat_walker_tol(1.0, tol.inner_floor),
        eigen_cfg.allow_upscatter,
        eigen_cfg.max_inner,
    );
    let mut sweep_x = vec![0.0_f64; n];
    for _ in 1..init_sweeps.max(1) {
        sweeper.sweep_into(
            op,
            dir.is_adjoint(),
            &q,
            inner_cfg,
            Some(&phi),
            &mut sweep_x,
        )?;
        *fine_sweeps += 1;
        let q_new = dir.apply_f(op, &sweep_x)?;
        let qn = dot(&q_new, &q_new).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source vanished during a CMFD start sweep".to_string(),
            ));
        }
        for (dst, &src) in phi.iter_mut().zip(&sweep_x) {
            *dst = src / qn;
        }
        for (dst, &src) in q.iter_mut().zip(&q_new) {
            *dst = src / qn;
        }
    }
    sweeper.sweep_into(
        op,
        dir.is_adjoint(),
        &q,
        inner_cfg,
        Some(&phi),
        &mut sweep_x,
    )?;
    *fine_sweeps += 1;
    let mut phi_init = sweep_x;
    let mut q_init = dir.apply_f(op, &phi_init)?;
    let qq_t = dot(&q, &q_init);
    let qq = dot(&q, &q);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "initial fine sweep produced non-positive Rayleigh quotient".to_string(),
        ));
    }
    let k0 = qq_t / qq;
    let q1_norm = dot(&q_init, &q_init).sqrt();
    for v in &mut phi_init {
        *v /= q1_norm;
    }
    for v in &mut q_init {
        *v /= q1_norm;
    }
    *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
    Ok((phi_init, q_init, k0))
}

/// Executes `n_sweeps` fine-group Gauss-Seidel power sweeps with Rayleigh `k_est` updates and
/// fission-source normalization.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation fine-group sweep helper reusing workspace buffers"
)]
fn run_fine_sweeps_ws(
    op: &MultiGroupOperator,
    dir: Direction,
    eigen_cfg: &EigenConfig,
    n_sweeps: usize,
    inner_tol: f64,
    sweeper: &mut dyn FineGroupSweeper,
    phi: &mut [f64],
    q: &mut [f64],
    ws: &mut CmfdWorkspace,
    k_est: &mut f64,
) -> Result<(), NeutronicsError> {
    let total = phi.len();
    for _ in 0..n_sweeps.max(1) {
        let inv_k = 1.0 / *k_est;
        for (dst, &qi) in ws.fine_rhs.iter_mut().zip(q.iter()) {
            *dst = inv_k * qi;
        }
        sweeper.sweep_into(
            op,
            dir.is_adjoint(),
            &ws.fine_rhs,
            (inner_tol, eigen_cfg.allow_upscatter, eigen_cfg.max_inner),
            Some(phi),
            &mut ws.sweep_x[..total],
        )?;
        let phi_new = &ws.sweep_x[..total];
        dir.apply_f_into(op, phi_new, &mut ws.scalar_scratch, &mut ws.q_buf)?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_buf);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fine-group sweep produced non-positive Rayleigh quotient".to_string(),
            ));
        }
        *k_est *= qq_t / qq;
        let qn = dot(&ws.q_buf, &ws.q_buf).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed during CMFD fine sweep".to_string(),
            ));
        }
        let inv_qn = 1.0 / qn;
        for (dst, &src) in phi.iter_mut().zip(phi_new) {
            *dst = src * inv_qn;
        }
        for (dst, &src) in q.iter_mut().zip(&ws.q_buf) {
            *dst = src * inv_qn;
        }
    }
    Ok(())
}

/// Collapses XS, assembles and solves the coarse `CMFD` problem, and applies damped prolongation
/// into `ws.phi_work`; returns `(k_coarse, prolonged)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse CMFD step and multiplicative prolongation helper"
)]
fn apply_cmfd_coarse_step_ws(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    coarse_tol: f64,
    coarse_max_outer: usize,
    omega: f64,
    k: f64,
    phi: &[f64],
    ws: &mut CmfdWorkspace,
) -> (f64, bool) {
    let nc = cache.n_cells;
    let gc = group_map.n_coarse;
    collapse_cell_xs_into(
        cache,
        xs,
        phi,
        group_map,
        cmfd_cfg.flux_floor,
        &mut ws.cell_bufs,
    );
    if let Some(state) = ws.agg.as_mut() {
        ws.phi_work.copy_from_slice(phi);
        return agg::apply_agg_coarse_step(
            state,
            cache,
            &ws.cell_bufs,
            op,
            group_map,
            cmfd_cfg,
            (coarse_tol, coarse_max_outer),
            (omega, k),
            phi,
            &mut ws.phi_work,
        );
    }
    for (c, &gs_ge) in group_map.coarse_bounds.iter().enumerate() {
        assemble_coarse_group_within_into(
            cache,
            &ws.cell_bufs,
            phi,
            c,
            gs_ge,
            gc,
            cmfd_cfg.od_damping,
            None,
            &mut ws.aj_int,
            &mut ws.within_values[c],
            None,
        );
    }

    let view = CoarseOpView {
        n_cells: nc,
        n_coarse: gc,
        indptr: &cache.indptr,
        indices: &cache.indices,
        diag_slots: &cache.diag_slots,
        plan: &cache.ilu_plan,
        cell_volumes: &cache.cell_volumes,
        within: CoarseWithin::Slices(&ws.within_values),
        sig_s_offdiag: &ws.cell_bufs.sig_s_offdiag,
        has_upscatter: ws.cell_bufs.has_upscatter,
        nu_sig_f: &ws.cell_bufs.nu_sig_f,
        chi: &ws.cell_bufs.chi,
    };

    ws.phi_work.copy_from_slice(phi);
    if let Ok((k_c, _)) = solve_coarse_eigenvalue_ws(
        &view,
        k,
        &ws.cell_bufs.phi_c_raw,
        coarse_tol,
        coarse_max_outer,
        true,
        cmfd_cfg.coarse_max_inner,
        cmfd_cfg.coarse_gmres_restart,
        &mut ws.coarse_ws,
    ) && prolong_multiplicative(
        op,
        group_map,
        &ws.cell_bufs.phi_c_raw,
        &ws.coarse_ws.c_phi[..gc * nc],
        cmfd_cfg,
        omega,
        &mut ws.phi_work,
    ) {
        return (k_c, true);
    }
    (k, false)
}

/// Falls back to CPU [`FvmNeutronicsSolver`] Wielandt iteration seeded with the best `CMFD` iterate.
fn wielandt_fallback_solution(
    op: &MultiGroupOperator,
    (dir, keff_fwd): (Direction, Option<f64>),
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    best_phi: Vec<f64>,
    best_k: f64,
    counts: (usize, usize, u64, u64),
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let (cmfd_cycles, fine_sweeps, cmfd_wall_ns, mut fine_wall_ns) = counts;
    let t_fb = Instant::now();
    let fb_solver = FvmNeutronicsSolver::new(op.mode, *eigen_cfg);
    let guess = Some((&FluxVec(best_phi), best_k));
    let sol = match dir {
        Direction::Forward => fb_solver.solve_eigenvalue_with_guess(op, tol, guess)?,
        Direction::Adjoint => {
            fb_solver.solve_adjoint_with_guess(op, keff_fwd, tol, guess)?
        }
    };
    fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t_fb));
    Ok(CmfdEigenSolution {
        solution: sol,
        cmfd_cycles,
        fine_sweeps,
        cmfd_wall_ns,
        fine_wall_ns,
    })
}

/// Computes relative max-norm flux delta and L2 fission-source delta between consecutive cycles.
fn step_deltas(
    phi_new: &[f64],
    phi_old: &[f64],
    q_new: &[f64],
    q_old: &[f64],
) -> (f64, f64) {
    const DELTA_BLK: usize = 16_384;
    let (phi_max_raw, diff_max) = if phi_new.len() >= 65_536 {
        phi_new
            .par_chunks(DELTA_BLK)
            .zip(phi_old.par_chunks(DELTA_BLK))
            .map(|(a, b)| {
                let mut pm = 0.0_f64;
                let mut dm = 0.0_f64;
                for (&x, &y) in a.iter().zip(b) {
                    pm = pm.max(x.abs());
                    dm = dm.max((x - y).abs());
                }
                (pm, dm)
            })
            .reduce(|| (0.0_f64, 0.0_f64), |u, v| (u.0.max(v.0), u.1.max(v.1)))
    } else {
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        for (&x, &y) in phi_new.iter().zip(phi_old) {
            pm = pm.max(x.abs());
            dm = dm.max((x - y).abs());
        }
        (pm, dm)
    };
    let dphi = diff_max / phi_max_raw.max(1.0e-30);
    let dq_sq = if q_new.len() >= 65_536 {
        let partial: Vec<f64> = q_new
            .par_chunks(DELTA_BLK)
            .zip(q_old.par_chunks(DELTA_BLK))
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| {
                        let d = x - y;
                        d * d
                    })
                    .sum::<f64>()
            })
            .collect();
        partial.into_iter().sum::<f64>()
    } else {
        q_new
            .iter()
            .zip(q_old)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
    };
    (dphi, dq_sq.sqrt())
}

/// Validates `tol`, `xs`/`op` dimensions, upscatter consistency, and positive `CMFD` loop limits.
fn validate_cmfd_inputs(
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(), NeutronicsError> {
    validate_eigen_tol(tol)?;
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(
            "MultiGroupOperator dimensions do not match MacroXsField".to_string(),
        ));
    }
    if op.has_upscatter && !eigen_cfg.allow_upscatter {
        return Err(NeutronicsError::InvalidInput(
            "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
        ));
    }
    if cmfd_cfg.fine_sweeps_per_cycle == 0 || cmfd_cfg.max_cycles == 0 {
        return Err(NeutronicsError::InvalidInput(
            "CmfdConfig requires fine_sweeps_per_cycle >= 1 and max_cycles >= 1"
                .to_string(),
        ));
    }
    Ok(())
}

// - structures section                                                               - //

/// Mutable outer-cycle state, adaptive damping ladder, best-iterate checkpoint, and wall timers.
struct CmfdCycleState {
    phi: Vec<f64>,
    q: Vec<f64>,
    k: f64,
    outer_rel: f64,
    /// Prolongation relaxation `2^-omega_level` (`C28` ladder, `omega_level <= 3`).
    omega: f64,
    omega_level: u8,
    inner_tighten: f64,
    prev_dq: f64,
    stall_count: usize,
    best_k: f64,
    best_phi: Vec<f64>,
    best_dq: f64,
    /// `cmfd_cycles` at the last `best_dq` improvement (no-progress fallback trigger).
    best_cycle: usize,
    /// Lowest residual of a failed convergence check (see `restart_progress_on_failed_check`).
    best_check_res: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    cmfd_wall_ns: u64,
    fine_wall_ns: u64,
}

// - functions section                                                                - //

/// Selects adaptive `(coarse_tol, coarse_max_outer)` from the current fine outer residual.
#[allow(
    clippy::too_many_arguments,
    reason = "internal single CMFD cycle execution helper reusing workspace"
)]
fn coarse_adaptive_schedule(
    outer_rel: f64,
    fiss_tol: f64,
    configured_max_outer: usize,
) -> (f64, usize) {
    let min_coarse_tol = (fiss_tol * 0.05).min(1.0e-3);
    if outer_rel > 1.0e-3 {
        let ct = (outer_rel * 0.1).clamp(min_coarse_tol, 1.0e-3);
        let cap = if outer_rel > 1.0e-1 {
            8_usize
        } else if outer_rel > 1.0e-2 {
            10_usize
        } else {
            12_usize
        };
        (ct, cap.min(configured_max_outer.max(1)))
    } else {
        let ct = (outer_rel * 0.05).clamp(min_coarse_tol, 1.0e-4);
        (ct, configured_max_outer.max(1))
    }
}

/// Recomputes and normalizes `q_work = F phi_work` after a prolonged coarse update (reverting to
/// `st.phi`/`st.q` if the fission source norm collapses).
fn update_prolonged_fission_source(
    op: &MultiGroupOperator,
    dir: Direction,
    k_est: &mut f64,
    prolonged: bool,
    st: &CmfdCycleState,
    ws: &mut CmfdWorkspace,
) -> Result<(), NeutronicsError> {
    if prolonged {
        dir.apply_f_into(op, &ws.phi_work, &mut ws.scalar_scratch, &mut ws.q_buf)?;
        let qn = dot(&ws.q_buf, &ws.q_buf).sqrt();
        if qn > 1.0e-30 && qn.is_finite() {
            let inv_qn = 1.0 / qn;
            if ws.phi_work.len() >= 65_536 {
                ws.phi_work.par_chunks_mut(16_384).for_each(|c| {
                    for v in c {
                        *v *= inv_qn;
                    }
                });
                ws.q_work
                    .par_chunks_mut(16_384)
                    .zip(ws.q_buf.par_chunks(16_384))
                    .for_each(|(dst_c, src_c)| {
                        for (dst, &src) in dst_c.iter_mut().zip(src_c) {
                            *dst = src * inv_qn;
                        }
                    });
            } else {
                for v in &mut ws.phi_work {
                    *v *= inv_qn;
                }
                for (dst, &src) in ws.q_work.iter_mut().zip(&ws.q_buf) {
                    *dst = src * inv_qn;
                }
            }
            return Ok(());
        }
        *k_est = st.k;
    }
    ws.phi_work.copy_from_slice(&st.phi);
    ws.q_work.copy_from_slice(&st.q);
    Ok(())
}

/// Executes one full `odCMFD` cycle (coarse step, prolongation, fine sweeps, damping update, and
/// convergence gate); returns `Some(solution)` on convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "internal CMFD outer cycle step taking workspace, cycle state, and fine sweeper"
)]
fn run_one_cmfd_cycle(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    cycle: usize,
    sweeper: &mut dyn FineGroupSweeper,
    st: &mut CmfdCycleState,
    ws: &mut CmfdWorkspace,
) -> Result<Option<CmfdEigenSolution>, NeutronicsError> {
    let t_cmfd = Instant::now();
    let (coarse_tol, coarse_max_outer) =
        coarse_adaptive_schedule(st.outer_rel, tol.fiss_tol, cmfd_cfg.coarse_max_outer);

    let (mut k_est, prolonged) = apply_cmfd_coarse_step_ws(
        cache,
        xs,
        op,
        group_map,
        cmfd_cfg,
        coarse_tol,
        coarse_max_outer,
        st.omega,
        st.k,
        &st.phi,
        ws,
    );
    st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(elapsed_ns(t_cmfd));
    st.cmfd_cycles += 1;

    let dir = cache.direction();
    let t_fine = Instant::now();
    update_prolonged_fission_source(op, dir, &mut k_est, prolonged, st, ws)?;
    // Never below `1e-13`: the within-group PCG cannot certify a tighter relative residual on large
    // meshes (the Wielandt Eisenstat-Walker forcing uses the same floor in Verification Mode).
    let eff_inner_floor = (tol.inner_floor.min(1.0e-3) * st.inner_tighten).max(1.0e-13);
    let inner_tol = if st.outer_rel > 1.0e-3 {
        (0.05 * st.outer_rel).clamp(eff_inner_floor, 5.0e-3)
    } else {
        (0.02 * st.outer_rel * st.inner_tighten).clamp(eff_inner_floor, 1.0e-3)
    };
    let mut phi_work = std::mem::take(&mut ws.phi_work);
    let mut q_work = std::mem::take(&mut ws.q_work);
    run_fine_sweeps_ws(
        op,
        dir,
        eigen_cfg,
        cmfd_cfg.fine_sweeps_per_cycle,
        inner_tol,
        sweeper,
        &mut phi_work,
        &mut q_work,
        ws,
        &mut k_est,
    )?;
    ws.phi_work = phi_work;
    ws.q_work = q_work;
    st.fine_sweeps += cmfd_cfg.fine_sweeps_per_cycle;

    let dk = (k_est - st.k).abs();
    let (dphi, dq) = step_deltas(&ws.phi_work, &st.phi, &ws.q_work, &st.q);

    st.k = k_est;
    std::mem::swap(&mut st.phi, &mut ws.phi_work);
    std::mem::swap(&mut st.q, &mut ws.q_work);
    st.outer_rel = dq.max(dphi);

    if dq < st.best_dq {
        st.best_dq = dq;
        st.best_k = st.k;
        st.best_phi.copy_from_slice(&st.phi);
        st.best_cycle = progress_best_cycle(st.best_cycle, st.cmfd_cycles, true);
    }

    // Converged only on a cycle that applied the full prolongation (`C28`): right after a damped
    // (`omega < 1`) cycle of an alternating iteration the step is small while the error the next
    // full step exposes is not (`919`-hexagon `Hex1`: flux `L2` error `1.9e-8` vs `5e-9`).
    if damping_accepts_convergence(st.omega_level)
        && dk < tol.k_tol
        && dphi < tol.flux_tol.max(1.0e-12)
        && dq < tol.fiss_tol.max(1.0e-12)
    {
        let res = fine_eigen_residual_ws(
            op,
            dir,
            st.k,
            &st.phi,
            &st.q,
            &mut ws.scalar_scratch,
            &mut ws.m_buf,
        )?;
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
        if res < tol.fiss_tol.max(CMFD_RESIDUAL_FLOOR) {
            canonicalize_sign(op, &mut st.phi);
            return Ok(Some(CmfdEigenSolution {
                solution: EigenSolution {
                    keff: st.k,
                    flux: FluxVec(std::mem::take(&mut st.phi)),
                    outer_iters: st.cmfd_cycles,
                    residual: res,
                },
                cmfd_cycles: st.cmfd_cycles,
                fine_sweeps: st.fine_sweeps,
                cmfd_wall_ns: st.cmfd_wall_ns,
                fine_wall_ns: st.fine_wall_ns,
            }));
        }
        st.inner_tighten = (st.inner_tighten * 0.1).max(1.0e-3);
        st.outer_rel = res.min(st.outer_rel);
        restart_progress_on_failed_check(
            res,
            &mut st.best_check_res,
            &mut st.best_dq,
            &mut st.best_cycle,
            st.cmfd_cycles,
        );
    } else {
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
    }

    // `C28` damping ladder: a spike halves `omega` (floor `1/8`), every other cycle doubles it back
    // (cap `1`). A halving that persisted kept `919`-hexagon `Hex1` 1G-CMFD at `omega = 0.5` for 73
    // of its 82 cycles (contraction `0.83`); restoring alternates `1 / 0.5` there (42 cycles).
    let spike = cycle >= 1 && dq > 2.5 * st.prev_dq && dq > 10.0 * tol.fiss_tol;
    if spike {
        st.stall_count += 1;
    } else {
        st.stall_count = 0;
    }
    st.omega_level = damping_level_next(st.omega_level, spike);
    st.omega = damping_omega(st.omega_level);
    st.prev_dq = dq;
    Ok(None)
}

// - constants section                                                                - //

/// Smallest certifiable fine eigen-residual: the Wielandt acceptance floor
/// (`10 * max(fiss_tol, 1e-12)` at Verification Mode `fiss_tol = 1e-12`), below which the residual
/// of a converged eigenpair is round-off on `O(1e5)`-cell meshes.
const CMFD_RESIDUAL_FLOOR: f64 = 1.0e-11;

/// Cycles without a new best fission-source change after which a CMFD solve hands over to the
/// Wielandt fallback (restored prolongation can alternate without ever reaching 3 stalls in a row).
const CMFD_NO_PROGRESS_CYCLES: usize = 12;

// - functions section                                                                - //

/// Restarts the no-progress record after a failed convergence check that reached a new lowest
/// residual.
///
/// The deltas that admitted the check measured how far the iterate moved, not how far it is from
/// the solution: the first cycle of a near-converged warm start runs inner solves loose enough to
/// leave the iterate in place (`dq = 2.4e-16` at a residual of `4.5e-7`, `spx-bench` coupled
/// steady state). Kept as the best fission-source change, that round-off would never be beaten by
/// the converging cycles that follow (`dq ~ 1e-12`), and the solve would hand over to the Wielandt
/// fallback after `CMFD_NO_PROGRESS_CYCLES`. A falling check residual is progress in its own right;
/// a residual stuck at a floor above the gate sets no new low, so the record is left alone and the
/// fallback still fires.
fn restart_progress_on_failed_check(
    res: f64,
    best_check_res: &mut f64,
    best_dq: &mut f64,
    best_cycle: &mut usize,
    cmfd_cycles: usize,
) {
    if failed_check_restarts(res, *best_check_res) {
        *best_check_res = res;
        *best_dq = f64::INFINITY;
        *best_cycle = progress_best_cycle(*best_cycle, cmfd_cycles, true);
    }
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem using 1-group or 2-group `odCMFD`
/// acceleration alternating with `1..2` fine-group Gauss-Seidel transport sweeps.
///
/// Guarantees exact fixed-point preservation (`||M Phi - (1/k) F Phi||_2 / ||F Phi||_2 <
/// max(tol.fiss_tol, 1e-11)` and `|Delta k| < tol.k_tol`), with under-relaxation and Wielandt
/// fallback if CMFD stalls. With `CmfdConfig::spatial_block >= 2` the coarse problem lives on
/// aggregated nodes (same fixed point, far smaller coarse solves).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, core is non-fissile, or convergence is not achieved.
pub fn solve_eigenvalue_cmfd(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let _span = tracing::debug_span!(
        "solve_eigenvalue_cmfd",
        cells = mesh.num_cells(),
        groups = xs.n_groups
    )
    .entered();
    let mut cpu = CpuFineGroupSweeper::new();
    solve_eigenvalue_cmfd_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, &mut cpu,
    )
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem using 1-group or 2-group `odCMFD`
/// acceleration with a pluggable [`FineGroupSweeper`] (`CpuFineGroupSweeper` or CUDA GPU BSR PCG).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, core is non-fissile, or convergence is not achieved.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd with a pluggable FineGroupSweeper"
)]
pub fn solve_eigenvalue_cmfd_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Forward,
        keff_fwd: None,
    };
    solve_cmfd_impl(&problem, eigen_cfg, cmfd_cfg, tol, guess, None, sweeper)
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem with `1G`/`2G` `odCMFD` over
/// an explicit [`SpatialPartition`] (`C33`, e.g. assembly-level coarse nodes on
/// [`atome_mesh::PinCutoutHexZMesh`]).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, partition mismatches `op.n_cells`, or solve
/// does not converge.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd with a C33 SpatialPartition"
)]
pub fn solve_eigenvalue_cmfd_partitioned(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_eigenvalue_cmfd_partitioned_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, partition, &mut cpu,
    )
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem with `odCMFD` over a `C33`
/// [`SpatialPartition`] using a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation or convergence is not achieved.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd_with_sweeper with a C33 SpatialPartition"
)]
pub fn solve_eigenvalue_cmfd_partitioned_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Forward,
        keff_fwd: None,
    };
    solve_cmfd_impl(
        &problem,
        eigen_cfg,
        cmfd_cfg,
        tol,
        guess,
        Some(partition),
        sweeper,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` with the same `odCMFD`
/// machinery, run on the transposed problem (adjoint group sweeps, `F^T` sources, coarse tables
/// collapsed from `S_0^T` with `chi` and `nu_sig_f` swapped; see `Direction`).
///
/// The fixed point is the exact discrete adjoint of [`FvmNeutronicsSolver::solve_adjoint_with_guess`]:
/// acceptance needs `||M^T phi* - (1/k) F^T phi*||_2 / ||F^T phi*||_2 < max(fiss_tol, 1e-11)` at the
/// adjoint's tightened tolerances, and `|k* - keff_fwd| < min(10 k_tol, 1e-7)` when `keff_fwd` is
/// given. Operators whose within-group blocks are not self-adjoint (the face currents the coarse
/// problem matches would then differ from the rows of `M^T`) go straight to the Wielandt adjoint.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd plus the forward eigenvalue gate"
)]
pub fn solve_adjoint_cmfd(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_adjoint_cmfd_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, &mut cpu,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` using `odCMFD` acceleration
/// with a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd with a pluggable FineGroupSweeper"
)]
pub fn solve_adjoint_cmfd_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    solve_adjoint_cmfd_inner(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, None, sweeper,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` using `odCMFD` over a `C33`
/// [`SpatialPartition`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd with a C33 SpatialPartition"
)]
pub fn solve_adjoint_cmfd_partitioned(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_adjoint_cmfd_partitioned_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, partition, &mut cpu,
    )
}

/// Solves the discrete algebraic adjoint using `odCMFD` over a `C33` [`SpatialPartition`] with
/// a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd_with_sweeper with a C33 SpatialPartition"
)]
pub fn solve_adjoint_cmfd_partitioned_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    solve_adjoint_cmfd_inner(
        mesh,
        xs,
        op,
        eigen_cfg,
        cmfd_cfg,
        tol,
        keff_fwd,
        guess,
        Some(partition),
        sweeper,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared adjoint CMFD driver supporting optional C33 SpatialPartition"
)]
fn solve_adjoint_cmfd_inner(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    validate_eigen_tol(tol)?;
    let eff_tol = EigenTol {
        k_tol: tol.k_tol.min(1.0e-9),
        flux_tol: tol.flux_tol.min(1.0e-8),
        fiss_tol: tol.fiss_tol.min(1.0e-9),
        inner_floor: tol.inner_floor.min(1.0e-11),
    };
    if !op.within_group_self_adjoint()? {
        let t0 = Instant::now();
        let sol = FvmNeutronicsSolver::new(op.mode, *eigen_cfg)
            .solve_adjoint_with_guess(op, keff_fwd, tol, guess)?;
        return Ok(CmfdEigenSolution {
            solution: sol,
            cmfd_cycles: 0,
            fine_sweeps: 0,
            cmfd_wall_ns: 0,
            fine_wall_ns: elapsed_ns(t0),
        });
    }
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Adjoint,
        keff_fwd,
    };
    let sol = solve_cmfd_impl(
        &problem, eigen_cfg, cmfd_cfg, &eff_tol, guess, partition, sweeper,
    )?;
    let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
    if let Some(kf) = keff_fwd
        && (sol.solution.keff - kf).abs() >= k_gate
    {
        return Err(NeutronicsError::NonConverged(format!(
            "CMFD discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
            sol.solution.keff
        )));
    }
    Ok(sol)
}

// - structures section                                                               - //

/// The eigenproblem one CMFD solve works on.
struct CmfdProblem<'a> {
    mesh: &'a dyn GeometryEngine,
    xs: &'a MacroXsField,
    op: &'a MultiGroupOperator,
    dir: Direction,
    /// Forward eigenvalue passed on to the adjoint Wielandt fallback's gate.
    keff_fwd: Option<f64>,
}

// - functions section                                                                - //

fn solve_cmfd_impl(
    problem: &CmfdProblem<'_>,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let &CmfdProblem {
        mesh,
        xs,
        op,
        dir,
        keff_fwd,
    } = problem;
    validate_cmfd_inputs(xs, op, eigen_cfg, cmfd_cfg, tol)?;
    let group_map = CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?;
    let cache =
        CmfdMeshCache::build(mesh, xs, op.mode, &group_map, dir, op.cell_pattern())?;
    let mut ws = CmfdWorkspace::new(
        &cache,
        op.total_dof(),
        group_map.n_coarse,
        cmfd_cfg.coarse_gmres_restart,
    );
    if let Some(part) = partition {
        ws.agg = Some(agg::AggState::build(
            mesh,
            &cache,
            group_map.n_coarse,
            agg::SpatialAgg::from_partition(part.clone(), cache.n_cells)?,
            cmfd_cfg.coarse_gmres_restart,
        )?);
    } else if cmfd_cfg.spatial_block > 1 {
        ws.agg = Some(agg::AggState::build(
            mesh,
            &cache,
            group_map.n_coarse,
            agg::SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block)?,
            cmfd_cfg.coarse_gmres_restart,
        )?);
    }

    let mut fine_sweeps = 0_usize;
    let mut fine_wall_ns = 0_u64;
    let (phi, q, k) = initialize_cmfd_state(
        op,
        dir,
        eigen_cfg,
        cmfd_cfg.init_sweeps,
        tol,
        guess,
        sweeper,
        &mut fine_sweeps,
        &mut fine_wall_ns,
    )?;

    let mut st = CmfdCycleState {
        best_k: k,
        best_phi: phi.clone(),
        phi,
        q,
        k,
        outer_rel: 1.0,
        omega: damping_omega(0),
        omega_level: 0,
        inner_tighten: 1.0,
        prev_dq: f64::INFINITY,
        stall_count: 0,
        best_dq: f64::INFINITY,
        best_cycle: 0,
        best_check_res: f64::INFINITY,
        cmfd_cycles: 0,
        fine_sweeps,
        cmfd_wall_ns: 0,
        fine_wall_ns,
    };

    for cycle in 0..cmfd_cfg.max_cycles {
        if let Some(sol) = run_one_cmfd_cycle(
            &cache, xs, op, &group_map, eigen_cfg, cmfd_cfg, tol, cycle, sweeper,
            &mut st, &mut ws,
        )? {
            return Ok(sol);
        }
        let stalled = no_progress(st.cmfd_cycles, st.best_cycle, CMFD_NO_PROGRESS_CYCLES);
        if cmfd_cfg.allow_wielandt_fallback && (st.stall_count >= 3 || stalled) {
            return wielandt_fallback_solution(
                op,
                (dir, keff_fwd),
                eigen_cfg,
                tol,
                st.best_phi,
                st.best_k,
                (
                    st.cmfd_cycles,
                    st.fine_sweeps,
                    st.cmfd_wall_ns,
                    st.fine_wall_ns,
                ),
            );
        }
    }

    if cmfd_cfg.allow_wielandt_fallback {
        return wielandt_fallback_solution(
            op,
            (dir, keff_fwd),
            eigen_cfg,
            tol,
            st.best_phi,
            st.best_k,
            (
                st.cmfd_cycles,
                st.fine_sweeps,
                st.cmfd_wall_ns,
                st.fine_wall_ns,
            ),
        );
    }

    Err(NeutronicsError::NonConverged(format!(
        "CMFD eigensolver did not converge in {} cycles (last k={})",
        cmfd_cfg.max_cycles, st.k
    )))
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
