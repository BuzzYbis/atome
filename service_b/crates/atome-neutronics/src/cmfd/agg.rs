// SPDX-License-Identifier: MIT

//! Spatially aggregated (coarse-mesh) odCMFD.
//!
//! With `CmfdConfig::spatial_block = b > 1`, every `b` consecutive fine cells form one coarse node
//! (Creusot `C27` block map): on a Hex-Z mesh with `Tri(k)` subdivision the `6 k^2` triangles of one
//! hexagon in one axial layer. The coarse problem is condensed exactly from the current fine
//! solution:
//! * node reaction rates are the sums of the cell rates of the energy-collapsed fine cells,
//! * the net current through every coarse face is the sum of the fine face currents on it
//!   (fine faces inside a node cancel in its balance and are skipped),
//! * `D~` uses the node centroid-to-face distances and `D^` closes the face current exactly,
//!
//! so a converged fine eigenpair is a fixed point of the aggregated cycle, exactly as for the
//! cell-wise CMFD. The coarse eigenproblem is solved by the same Wielandt / slab-`ILU(0)` machinery
//! on `n / b` nodes, and the multiplicative prolongation scales every fine cell of a node by the
//! node ratio.

use crate::NeutronicsError;
use atome_kernel::aggregate::{block_aggregate_count, block_aggregate_of};
use atome_kernel::cast::usize_to_u32;
use atome_mesh::GeometryEngine;
use rayon::prelude::*;

use super::{
    BoundaryFaceSlot, CellCollapseBuffers, CmfdConfig, CmfdMeshCache, CoarseGroupMap,
    CoarseOpView, CoarseSolveWorkspace, CoarseWithin, InteriorFaceSlot, SpatialPartition,
    assemble_coarse_group_within_into, compute_boundary_aj, compute_interior_aj,
    find_csr_slot, prolong_multiplicative, solve_coarse_eigenvalue_ws,
};
use crate::coarse_krylov::{CsrPattern, SlabIluPlan};
use crate::eigen::MultiGroupOperator;
use crate::sp3::TransportMode;

// - constants section                                                                - //

/// Fine faces from which the per-node current sums run in parallel (one sum per coarse face,
/// accumulated in the serial order, so the result is bitwise independent of the thread count).
const PAR_FACES: usize = 16_384;

// - enumerations section                                                             - //

/// Spatial aggregation mapping: uniform `C27` contiguous block size or `C33` variable CSR
/// partition.
#[derive(Clone, Debug)]
pub(super) enum SpatialAgg {
    Uniform { block: usize, n_agg: usize },
    Partition(SpatialPartition),
}

impl SpatialAgg {
    // functions
    pub(super) fn uniform(n_cells: usize, block: usize) -> Result<Self, NeutronicsError> {
        let n_agg = block_aggregate_count(n_cells, block).ok_or_else(|| {
            agg_err("spatial_block must be >= 1 and divide the cell count")
        })?;
        Ok(Self::Uniform { block, n_agg })
    }

    // constructors
    pub(super) fn from_partition(
        part: SpatialPartition,
        expected_cells: usize,
    ) -> Result<Self, NeutronicsError> {
        if part.n_cells() != expected_cells {
            return Err(agg_err(&format!(
                "SpatialPartition n_cells ({}) != fine n_cells ({expected_cells})",
                part.n_cells()
            )));
        }
        Ok(Self::Partition(part))
    }

    // functions
    pub(super) fn n_nodes(&self) -> usize {
        match self {
            Self::Uniform { n_agg, .. } => *n_agg,
            Self::Partition(p) => p.n_nodes(),
        }
    }

    pub(super) fn node_of(&self, cell: usize) -> Option<usize> {
        match self {
            Self::Uniform { block, n_agg } => block_aggregate_of(cell, *block, *n_agg),
            Self::Partition(p) => atome_kernel::aggregate::partition_node_of(
                p.cell_to_node(),
                p.node_indptr(),
                p.n_cells(),
                p.n_nodes(),
                cell,
            ),
        }
    }

    pub(super) fn node_range(&self, node: usize) -> std::ops::Range<usize> {
        match self {
            Self::Uniform { block, .. } => (node * *block)..((node + 1) * *block),
            Self::Partition(p) => {
                let ptr = p.node_indptr();
                ptr[node]..ptr[node + 1]
            }
        }
    }

    pub(super) fn node_cell_count(&self, node: usize) -> usize {
        match self {
            Self::Uniform { block, .. } => *block,
            Self::Partition(p) => {
                let ptr = p.node_indptr();
                ptr[node + 1] - ptr[node]
            }
        }
    }

    pub(super) fn uniform_block(&self) -> Option<usize> {
        match self {
            Self::Uniform { block, .. } => Some(*block),
            Self::Partition(_) => None,
        }
    }

    pub(super) fn partition(&self) -> Option<&SpatialPartition> {
        match self {
            Self::Uniform { .. } => None,
            Self::Partition(p) => Some(p),
        }
    }
}

// - structures section                                                               - //

/// Coarse-node topology of a spatial aggregation and the fine faces composing each coarse face.
pub(super) struct AggPlan {
    pub(super) agg: SpatialAgg,
    /// Coarse "mesh cache": nodes as cells, coarse faces, coarse CSR pattern and slab plan.
    pub(super) coarse: CmfdMeshCache,
    /// CSR offsets of each coarse interior face into `cif_fine`.
    pub(super) cif_ptr: Vec<usize>,
    /// `(fine interior-face slot, orientation)`: `+1` if the fine owner lies in the coarse owner.
    pub(super) cif_fine: Vec<(usize, f64)>,
}

// - types section                                                                    - //

/// Coarse faces, CSR offsets of their fine members, and the `(fine slot, orientation)` members.
type CoarseFaceGroups = (Vec<CoarseFaceAcc>, Vec<usize>, Vec<(usize, f64)>);

/// Coarse CSR row pointer, column indices, and diagonal slots.
type CoarseCsr = (Vec<u32>, Vec<u32>, Vec<usize>);

// - structures section                                                               - //

/// Per-cycle buffers of the aggregated coarse problem.
pub(super) struct AggBuffers {
    bufs: CellCollapseBuffers,
    j0: Vec<f64>,
    aj_int: Vec<f64>,
    within_values: Vec<Vec<f64>>,
    old_fine: Vec<f64>,
    new_fine: Vec<f64>,
    coarse_ws: CoarseSolveWorkspace,
    /// Diagonal of the assembled `1G` node operator (device coarse solve).
    sys_diag: Vec<f64>,
    /// Diagonal fission operator `vol chi nsf` of the nodes (device coarse solve).
    sys_diag_f: Vec<f64>,
}

/// Aggregation plan (shareable across replica lanes via `Arc`) and its reusable buffers.
pub(super) struct AggState {
    plan: std::sync::Arc<AggPlan>,
    bufs: AggBuffers,
}

// - functions section                                                                - //

/// Wraps a message into a spatial-CMFD-aggregation `NeutronicsError::InvalidInput`.
fn agg_err(msg: &str) -> NeutronicsError {
    NeutronicsError::InvalidInput(format!("spatial CMFD aggregation: {msg}"))
}

/// 3D Euclidean dot product `a . b`.
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D vector difference `a - b`.
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Volume-weighted node volumes and centroids.
fn node_volumes_centroids(
    mesh: &dyn GeometryEngine,
    fine: &CmfdMeshCache,
    agg: &SpatialAgg,
) -> Result<(Vec<f64>, Vec<[f64; 3]>), NeutronicsError> {
    let n_agg = agg.n_nodes();
    let cents = mesh.cell_centroids();
    if cents.len() != fine.n_cells {
        return Err(agg_err("centroid count mismatch"));
    }
    let mut vol = vec![0.0_f64; n_agg];
    let mut cen = vec![[0.0_f64; 3]; n_agg];
    for (i, (&v, c)) in fine.cell_volumes.iter().zip(cents).enumerate() {
        let a = agg
            .node_of(i)
            .ok_or_else(|| agg_err("cell outside nodes"))?;
        vol[a] += v;
        for (ca, &x) in cen[a].iter_mut().zip(c) {
            *ca += v * x;
        }
    }
    for (c, &v) in cen.iter_mut().zip(&vol) {
        if v <= 0.0 || !v.is_finite() {
            return Err(agg_err("non-positive node volume"));
        }
        for x in c.iter_mut() {
            *x /= v;
        }
    }
    Ok((vol, cen))
}

// - structures section                                                               - //

/// Coarse interior face: owner/neighbor nodes, area, area-weighted centre, and the owner-frame
/// node-to-face distance estimates of each side (`[lo, hi]` area-weighted sums and areas).
struct CoarseFaceAcc {
    lo: usize,
    hi: usize,
    area: f64,
    center_area: [f64; 3],
    /// Whether a member fine face is a periodic (rotational) coupling with distant centroids.
    periodic: bool,
    side_h_area: [f64; 2],
    side_area: [f64; 2],
}

// - functions section                                                                - //

/// Owner-frame distance `(x_f - c_A) . n_f` from node centroid `c_A` to fine face `f`, with the
/// face normal `n_f` taken from the fine owner centroid (valid across periodic couplings, where
/// the stored face centre and owner distance live in the owner's frame), and whether the face is a
/// periodic coupling (`|c_j - c_i| > 1.05 (d_i + d_j)`).
fn owner_frame_face_h(
    cents: &[[f64; 3]],
    fs: &InteriorFaceSlot,
    xf: [f64; 3],
    c_node: [f64; 3],
) -> (Option<f64>, bool) {
    let ci = cents[fs.owner];
    let cj = cents[fs.neighbor];
    let dij = sub3(cj, ci);
    let periodic = dot3(dij, dij).sqrt() > 1.05 * (fs.d_own + fs.d_nei);
    let r = sub3(xf, ci);
    let len = dot3(r, r).sqrt();
    if len <= 0.0 || !len.is_finite() {
        return (None, periodic);
    }
    let n = [r[0] / len, r[1] / len, r[2] / len];
    let h = dot3(sub3(xf, c_node), n);
    ((h > 0.0 && h.is_finite()).then_some(h), periodic)
}

/// Groups the fine interior faces between distinct nodes into coarse faces `(lo < hi)`.
fn group_coarse_faces(
    mesh: &dyn GeometryEngine,
    fine: &CmfdMeshCache,
    agg: &SpatialAgg,
    cen: &[[f64; 3]],
) -> Result<CoarseFaceGroups, NeutronicsError> {
    let faces = mesh.faces();
    let cents = mesh.cell_centroids();
    let mut entries: Vec<(usize, usize, usize, f64)> = Vec::new();
    for (int_idx, f) in fine.interior_faces.iter().enumerate() {
        let a = agg.node_of(f.owner).ok_or_else(|| agg_err("owner"))?;
        let b = agg.node_of(f.neighbor).ok_or_else(|| agg_err("neighbor"))?;
        if a != b {
            let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
            entries.push((lo, hi, int_idx, sign));
        }
    }
    // The keys are unique (one entry per fine face), so both sorts give the same order.
    if entries.len() >= super::PRECOMPUTE_PAR_MIN_CELL_GROUPS {
        entries.par_sort_unstable_by_key(|e| (e.0, e.1, e.2));
    } else {
        entries.sort_unstable_by_key(|e| (e.0, e.1, e.2));
    }
    let mut acc: Vec<CoarseFaceAcc> = Vec::new();
    let mut ptr = vec![0_usize];
    let mut members = Vec::with_capacity(entries.len());
    for &(lo, hi, int_idx, sign) in &entries {
        let fs = &fine.interior_faces[int_idx];
        let center = faces
            .get(fs.f_idx)
            .ok_or_else(|| agg_err("face index"))?
            .center_cm;
        if acc.last().is_none_or(|f| f.lo != lo || f.hi != hi) {
            if !acc.is_empty() {
                ptr.push(members.len());
            }
            acc.push(CoarseFaceAcc {
                lo,
                hi,
                area: 0.0,
                center_area: [0.0; 3],
                periodic: false,
                side_h_area: [0.0; 2],
                side_area: [0.0; 2],
            });
        }
        let side = usize::from(sign < 0.0);
        let owner_node = if side == 0 { lo } else { hi };
        let (h_own, periodic) = owner_frame_face_h(cents, fs, center, cen[owner_node]);
        if let Some(f) = acc.last_mut() {
            f.area += fs.area;
            for (ca, &x) in f.center_area.iter_mut().zip(&center) {
                *ca += fs.area * x;
            }
            f.periodic |= periodic;
            if let Some(h) = h_own {
                f.side_h_area[side] += fs.area * h;
                f.side_area[side] += fs.area;
            }
        }
        members.push((int_idx, sign));
    }
    ptr.push(members.len());
    if acc.is_empty() {
        ptr = vec![0];
    }
    Ok((acc, ptr, members))
}

/// Node-centroid to coarse-face distances `(h_lo, h_hi)`: the orthogonal projections on the
/// centroid line for ordinary faces; for periodic couplings (centroids in different frames) the
/// owner-frame estimates of each side, mirrored onto a side that owns none of the fine faces.
fn coarse_face_distances(
    f: &CoarseFaceAcc,
    cen: &[[f64; 3]],
) -> Result<(f64, f64), NeutronicsError> {
    if f.area <= 0.0 || !f.area.is_finite() {
        return Err(agg_err("non-positive coarse face area"));
    }
    if f.periodic {
        let side =
            |s: usize| (f.side_area[s] > 0.0).then(|| f.side_h_area[s] / f.side_area[s]);
        return match (side(0), side(1)) {
            (Some(a), Some(b)) => Ok((a, b)),
            (Some(a), None) => Ok((a, a)),
            (None, Some(b)) => Ok((b, b)),
            (None, None) => {
                Err(agg_err("periodic coarse face without owner-frame distance"))
            }
        };
    }
    let xf = [
        f.center_area[0] / f.area,
        f.center_area[1] / f.area,
        f.center_area[2] / f.area,
    ];
    let d = sub3(cen[f.hi], cen[f.lo]);
    let len = dot3(d, d).sqrt();
    if len <= 0.0 || !len.is_finite() {
        return Err(agg_err("coincident node centroids"));
    }
    let u = [d[0] / len, d[1] / len, d[2] / len];
    let h_lo = dot3(sub3(xf, cen[f.lo]), u);
    let h_hi = dot3(sub3(cen[f.hi], xf), u);
    if h_lo > 0.0 && h_hi > 0.0 && h_lo.is_finite() && h_hi.is_finite() {
        Ok((h_lo, h_hi))
    } else {
        Err(agg_err("coarse face not between its node centroids"))
    }
}

/// Coarse CSR pattern (diagonal + face neighbours, sorted) and diagonal slots.
fn coarse_pattern(
    n_agg: usize,
    acc: &[CoarseFaceAcc],
) -> Result<CoarseCsr, NeutronicsError> {
    let mut adj: Vec<Vec<u32>> = (0..n_agg)
        .map(|a| usize_to_u32(a).map(|v| vec![v]))
        .collect::<Result<_, _>>()?;
    for f in acc {
        adj[f.lo].push(usize_to_u32(f.hi)?);
        adj[f.hi].push(usize_to_u32(f.lo)?);
    }
    let mut indptr = Vec::with_capacity(n_agg + 1);
    let mut indices = Vec::new();
    indptr.push(0_u32);
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
        indices.extend_from_slice(row);
        indptr.push(usize_to_u32(indices.len())?);
    }
    let mut diag = Vec::with_capacity(n_agg);
    for a in 0..n_agg {
        diag.push(find_csr_slot(&indptr, &indices, a, a)?);
    }
    Ok((indptr, indices, diag))
}

impl AggPlan {
    // constructors
    /// Builds the aggregation of `block` consecutive fine cells into coarse nodes. `block = 1` is the
    /// trivial aggregation (one node per cell, one fine member per coarse face): the CPU driver keeps
    /// its own cell-level path for it, the resident driver uses this one (same fixed point).
    fn build(
        mesh: &dyn GeometryEngine,
        fine: &CmfdMeshCache,
        gc: usize,
        agg: SpatialAgg,
    ) -> Result<Self, NeutronicsError> {
        let n_agg = agg.n_nodes();
        let (vol, cen) = node_volumes_centroids(mesh, fine, &agg)?;
        let (acc, cif_ptr, cif_fine) = group_coarse_faces(mesh, fine, &agg, &cen)?;
        let (indptr, indices, diag_slots) = coarse_pattern(n_agg, &acc)?;
        let build_face = |(cf, f): (usize, &CoarseFaceAcc)| -> Result<InteriorFaceSlot, NeutronicsError> {
            let (h_lo, h_hi) = coarse_face_distances(f, &cen)?;
            Ok(InteriorFaceSlot {
                f_idx: cf,
                owner: f.lo,
                neighbor: f.hi,
                k_ii: diag_slots[f.lo],
                k_jj: diag_slots[f.hi],
                k_ij: find_csr_slot(&indptr, &indices, f.lo, f.hi)?,
                k_ji: find_csr_slot(&indptr, &indices, f.hi, f.lo)?,
                area: f.area,
                d_own: h_lo,
                d_nei: h_hi,
            })
        };
        let interior_faces: Vec<InteriorFaceSlot> = if acc.len() >= PAR_FACES {
            acc.par_iter()
                .enumerate()
                .map(build_face)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            acc.iter()
                .enumerate()
                .map(build_face)
                .collect::<Result<Vec<_>, _>>()?
        };
        let n_cif = interior_faces.len();
        let mut boundary_faces = Vec::with_capacity(fine.boundary_faces.len());
        for (b, bf) in fine.boundary_faces.iter().enumerate() {
            let a = agg.node_of(bf.owner).ok_or_else(|| agg_err("bnd"))?;
            boundary_faces.push(BoundaryFaceSlot {
                f_idx: n_cif + b,
                owner: a,
                k_ii: diag_slots[a],
                area: bf.area,
                bnd_idx: b,
            });
        }
        let ilu_plan = SlabIluPlan::build(
            n_agg,
            CsrPattern {
                indptr: &indptr,
                indices: &indices,
                diag_slots: &diag_slots,
            },
        )
        .ok_or_else(|| agg_err("coarse pattern rejected by the C26 slab row windows"))?;
        let coarse = CmfdMeshCache {
            n_cells: n_agg,
            n_faces: n_cif + boundary_faces.len(),
            n_groups: gc,
            mode: TransportMode::DiffusionP1,
            cell_volumes: vol,
            bz2: fine.bz2,
            indptr,
            indices,
            diag_slots,
            ilu_plan: Some(ilu_plan),
            interior_faces,
            boundary_faces,
            fine_tau0_fm: Vec::new(),
            fine_bnd_h_fm: Vec::new(),
            scat_col: Vec::new(),
            sum_s_unw: Vec::new(),
            chi_coarse: vec![0.0_f64; n_agg * gc],
            // Node tables are rebuilt from the already-collapsed fine-cell buffers every cycle,
            // so the coarse cache itself is direction-free.
            adjoint: fine.adjoint,
            sig_t_flat: std::sync::OnceLock::new(),
            d0_flat: std::sync::OnceLock::new(),
        };
        Ok(Self {
            agg,
            coarse,
            cif_ptr,
            cif_fine,
        })
    }
}

impl AggState {
    // constructors
    /// Builds a shareable [`AggPlan`] for `gc` coarse groups.
    pub(super) fn build_plan(
        mesh: &dyn GeometryEngine,
        fine: &CmfdMeshCache,
        gc: usize,
        agg: SpatialAgg,
    ) -> Result<std::sync::Arc<AggPlan>, NeutronicsError> {
        Ok(std::sync::Arc::new(AggPlan::build(mesh, fine, gc, agg)?))
    }

    /// Allocates per-lane scratch buffers backed by a shared [`AggPlan`].
    pub(super) fn from_shared_plan(
        plan: std::sync::Arc<AggPlan>,
        fine_n_cells: usize,
        gc: usize,
        gmres_restart: usize,
    ) -> Self {
        let n_agg = plan.coarse.n_cells;
        let nnz = plan.coarse.indices.len();
        let nf = plan.coarse.n_faces;
        let bufs = AggBuffers {
            bufs: CellCollapseBuffers::new(n_agg, gc, gc, TransportMode::DiffusionP1),
            j0: vec![0.0_f64; gc * nf],
            aj_int: vec![0.0_f64; plan.coarse.interior_faces.len()],
            within_values: vec![vec![0.0_f64; nnz]; gc],
            old_fine: vec![0.0_f64; gc * fine_n_cells],
            new_fine: vec![0.0_f64; gc * fine_n_cells],
            coarse_ws: CoarseSolveWorkspace::new(n_agg, gc, nnz, gmres_restart),
            sys_diag: vec![0.0_f64; n_agg],
            sys_diag_f: vec![0.0_f64; n_agg],
        };
        Self { plan, bufs }
    }

    /// Builds the aggregation plan and buffers for `gc` coarse groups.
    pub(super) fn build(
        mesh: &dyn GeometryEngine,
        fine: &CmfdMeshCache,
        gc: usize,
        agg: SpatialAgg,
        gmres_restart: usize,
    ) -> Result<Self, NeutronicsError> {
        let plan = Self::build_plan(mesh, fine, gc, agg)?;
        Ok(Self::from_shared_plan(
            plan,
            fine.n_cells,
            gc,
            gmres_restart,
        ))
    }
}

impl AggState {
    // functions
    /// Spatial aggregation rule (uniform `C27` block or `C33` variable partition).
    pub(super) fn spatial_agg(&self) -> &SpatialAgg {
        &self.plan.agg
    }

    /// Fine cells per node (`1` when variable-partitioned; uniform block size otherwise).
    pub(super) fn block(&self) -> usize {
        self.plan.agg.uniform_block().unwrap_or(1)
    }

    /// Node "mesh cache" (node volumes, coarse faces with their areas, boundary faces).
    pub(super) fn coarse(&self) -> &CmfdMeshCache {
        &self.plan.coarse
    }

    /// CSR offsets of each coarse interior face into its `(fine interior slot, orientation)` members.
    pub(super) fn coarse_face_members(&self) -> (&[usize], &[(usize, f64)]) {
        (&self.plan.cif_ptr, &self.plan.cif_fine)
    }

    /// Node-level scratch shaped like the state's own node buffers.
    pub(super) fn new_node_scratch(&self, gc: usize) -> CellCollapseBuffers {
        CellCollapseBuffers::new(
            self.plan.coarse.n_cells,
            gc,
            gc,
            TransportMode::DiffusionP1,
        )
    }

    /// Host restriction of `phi` (fine cells already collapsed in `fine_bufs`) into `node` and `j0`,
    /// exactly the arithmetic of [`restrict_into_state`].
    #[allow(
        clippy::too_many_arguments,
        reason = "host restriction into caller-owned node and face buffers"
    )]
    pub(super) fn restrict_host(
        &self,
        fine: &CmfdMeshCache,
        fine_bufs: &CellCollapseBuffers,
        group_map: &CoarseGroupMap,
        flux_floor: f64,
        phi: &[f64],
        node: &mut CellCollapseBuffers,
        j0: &mut [f64],
    ) {
        let gc = group_map.n_coarse;
        aggregate_cells(&self.plan, fine, fine_bufs, gc, flux_floor, node);
        aggregate_currents(&self.plan, fine, fine_bufs, phi, group_map, j0);
    }

    /// Loads a `1G` node restriction (computed elsewhere, e.g. on a GPU) into the state's buffers.
    pub(super) fn load_restriction(&mut self, r: &super::resident::CoarseRestriction) {
        let b = &mut self.bufs.bufs;
        b.phi_c_raw.copy_from_slice(&r.raw);
        b.phi_c_pos.copy_from_slice(&r.pos);
        b.sig_r_coarse.copy_from_slice(&r.sig_r);
        b.sig_bz_coarse.copy_from_slice(&r.sig_bz);
        b.d_coarse.copy_from_slice(&r.d);
        b.nu_sig_f.copy_from_slice(&r.nsf);
        b.chi.copy_from_slice(&r.chi);
        b.has_upscatter = false;
        self.bufs.j0.copy_from_slice(&r.j0);
    }

    /// Fills the diagonal and the diagonal fission operator of the assembled `1G` node operator
    /// (call after [`assemble_coarse_state`], before [`Self::coarse_system`]).
    pub(super) fn prepare_coarse_system(&mut self) {
        let coarse = &self.plan.coarse;
        let ab = &mut self.bufs;
        let values = &ab.within_values[0];
        for (i, (&ds, &vol)) in coarse
            .diag_slots
            .iter()
            .zip(&coarse.cell_volumes)
            .enumerate()
        {
            ab.sys_diag[i] = values[ds];
            ab.sys_diag_f[i] = vol * ab.bufs.chi[i] * ab.bufs.nu_sig_f[i];
        }
    }

    /// The assembled `1G` node problem with the restricted node flux as start.
    pub(super) fn coarse_system(&self) -> super::coarse_iter::CoarseSystem<'_> {
        let coarse = &self.plan.coarse;
        let n = coarse.n_cells;
        super::coarse_iter::CoarseSystem {
            n,
            indptr: &coarse.indptr,
            indices: &coarse.indices,
            values: &self.bufs.within_values[0],
            diag: &self.bufs.sys_diag,
            diag_f: &self.bufs.sys_diag_f,
            phi_init: &self.bufs.bufs.phi_c_raw[..n],
        }
    }

    /// Stores a node flux solved outside the CPU coarse solve (device) as the coarse solution.
    pub(super) fn store_coarse_solution(&mut self, phi: &[f64]) {
        let n = self.plan.coarse.n_cells;
        self.bufs.coarse_ws.c_phi[..n].copy_from_slice(&phi[..n]);
    }

    /// Node count.
    pub(super) fn n_nodes(&self) -> usize {
        self.plan.coarse.n_cells
    }

    /// `(restricted node flux, node flux of the last coarse solve)` (`1G`).
    pub(super) fn node_fluxes(&self) -> (&[f64], &[f64]) {
        let n = self.plan.coarse.n_cells;
        (
            &self.bufs.bufs.phi_c_raw[..n],
            &self.bufs.coarse_ws.c_phi[..n],
        )
    }
}

/// Condenses the energy-collapsed fine cells into node flux, rates, scattering and spectrum.
fn aggregate_cells(
    plan: &AggPlan,
    fine: &CmfdMeshCache,
    fb: &CellCollapseBuffers,
    gc: usize,
    flux_floor: f64,
    cb: &mut CellCollapseBuffers,
) {
    let nc = fine.n_cells;
    let n_agg = plan.coarse.n_cells;
    cb.has_upscatter = fb.has_upscatter;
    for a in 0..n_agg {
        let cells = plan.agg.node_range(a);
        let mut fiss = 0.0_f64;
        for c in 0..gc {
            let (mut s_raw, mut w, mut s_r, mut s_bz, mut s_d, mut s_f) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for i in cells.clone() {
                let v = fine.cell_volumes[i];
                let wi = v * fb.phi_c_pos[c * nc + i];
                let idx = i * gc + c;
                s_raw += v * fb.phi_c_raw[c * nc + i];
                w += wi;
                s_r += wi * fb.sig_r_coarse[idx];
                s_bz += wi * fb.sig_bz_coarse[idx];
                s_d += wi * fb.d_coarse[idx];
                s_f += wi * fb.nu_sig_f[idx];
            }
            let raw = s_raw / plan.coarse.cell_volumes[a];
            cb.phi_c_raw[c * n_agg + a] = raw;
            cb.phi_c_pos[c * n_agg + a] = if raw > flux_floor { raw } else { flux_floor };
            let ia = a * gc + c;
            cb.sig_r_coarse[ia] = s_r / w;
            cb.sig_bz_coarse[ia] = s_bz / w;
            cb.d_coarse[ia] = s_d / w;
            cb.nu_sig_f[ia] = s_f / w;
            fiss += s_f;
        }
        aggregate_scatter_chi(plan, fine, fb, gc, a, fiss, cb);
    }
}

/// Node inter-group scattering (source-flux weighted) and fission spectrum (fission weighted).
fn aggregate_scatter_chi(
    plan: &AggPlan,
    fine: &CmfdMeshCache,
    fb: &CellCollapseBuffers,
    gc: usize,
    a: usize,
    fiss: f64,
    cb: &mut CellCollapseBuffers,
) {
    let nc = fine.n_cells;
    let cells = plan.agg.node_range(a);
    let first_cell = cells.start;
    if gc > 1 {
        for dst in 0..gc {
            for src in 0..gc {
                if dst == src {
                    continue;
                }
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for i in cells.clone() {
                    let wi = fine.cell_volumes[i] * fb.phi_c_pos[src * nc + i];
                    num += wi * fb.sig_s_offdiag[i * gc * gc + dst * gc + src];
                    den += wi;
                }
                cb.sig_s_offdiag[a * gc * gc + dst * gc + src] = num / den;
            }
        }
    }
    for c in 0..gc {
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for i in cells.clone() {
            let mut f_i = 0.0_f64;
            for cp in 0..gc {
                f_i += fb.nu_sig_f[i * gc + cp] * fb.phi_c_pos[cp * nc + i];
            }
            let wi = if fiss > 0.0 {
                fine.cell_volumes[i] * f_i
            } else {
                fine.cell_volumes[i]
            };
            num += wi * fb.chi[i * gc + c];
            den += wi;
        }
        cb.chi[a * gc + c] = if den > 0.0 {
            num / den
        } else {
            fb.chi[first_cell * gc + c]
        };
    }
}

/// Coarse face current densities `j0[c * nf + F]` from the fine face currents on each face.
fn aggregate_currents(
    plan: &AggPlan,
    fine: &CmfdMeshCache,
    fb: &CellCollapseBuffers,
    phi: &[f64],
    group_map: &CoarseGroupMap,
    j0: &mut [f64],
) {
    let nf = plan.coarse.n_faces;
    let n_cif = plan.coarse.interior_faces.len();
    let parallel =
        plan.cif_fine.len() >= PAR_FACES && rayon::current_thread_index().is_none();
    for (c, &(gs, ge)) in group_map.coarse_bounds.iter().enumerate() {
        let (j_int, j_bnd) = j0[c * nf..(c + 1) * nf].split_at_mut(n_cif);
        let interior = |(cf, out): (usize, &mut f64)| {
            let mut aj = 0.0_f64;
            for &(int_idx, sign) in &plan.cif_fine[plan.cif_ptr[cf]..plan.cif_ptr[cf + 1]]
            {
                let fs = &fine.interior_faces[int_idx];
                aj += sign * compute_interior_aj(fine, fb, int_idx, fs, gs, ge, None);
            }
            *out = aj / plan.coarse.interior_faces[cf].area;
        };
        let boundary = |(b, out): (usize, &mut f64)| {
            let bf = &fine.boundary_faces[b];
            *out = compute_boundary_aj(fine, fb, phi, bf, gs, ge, None) / bf.area;
        };
        if parallel {
            j_int
                .par_iter_mut()
                .enumerate()
                .with_min_len(512)
                .for_each(interior);
            j_bnd
                .par_iter_mut()
                .enumerate()
                .with_min_len(512)
                .for_each(boundary);
        } else {
            j_int.iter_mut().enumerate().for_each(interior);
            j_bnd.iter_mut().enumerate().for_each(boundary);
        }
    }
}

/// Fine-level restriction of `phi` onto the nodes: collapsed node cross sections in the state's
/// node buffers and coarse-face currents in its `j0` (interior faces, then boundary faces).
pub(super) fn restrict_into_state(
    state: &mut AggState,
    fine: &CmfdMeshCache,
    fine_bufs: &CellCollapseBuffers,
    group_map: &CoarseGroupMap,
    flux_floor: f64,
    phi: &[f64],
) {
    let AggState { plan, bufs: ab } = state;
    let gc = group_map.n_coarse;
    aggregate_cells(plan, fine, fine_bufs, gc, flux_floor, &mut ab.bufs);
    aggregate_currents(plan, fine, fine_bufs, phi, group_map, &mut ab.j0);
}

/// Assembles the node problem from the restricted state (`face_j0` supplied, so the fine flux is
/// never read) and solves its eigenproblem; `Some(k_c)` leaves the node flux in the coarse
/// workspace (`coarse_ws.c_phi`), next to the restricted node flux (`bufs.phi_c_raw`).
pub(super) fn coarse_solve_state(
    state: &mut AggState,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    sched: (f64, usize),
    k: f64,
) -> Option<f64> {
    assemble_coarse_state(state, group_map, cmfd_cfg);
    solve_assembled_state(state, group_map, cmfd_cfg, sched, k)
}

/// Assembles the node operators of every coarse group from the restricted state.
pub(super) fn assemble_coarse_state(
    state: &mut AggState,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
) {
    let AggState { plan, bufs: ab } = state;
    let gc = group_map.n_coarse;
    for c in 0..gc {
        assemble_coarse_group_within_into(
            &plan.coarse,
            &ab.bufs,
            &[],
            c,
            (c, c + 1),
            gc,
            cmfd_cfg.od_damping,
            Some(&ab.j0),
            &mut ab.aj_int,
            &mut ab.within_values[c],
            None,
        );
    }
}

/// CPU eigensolve of the assembled node problem (see [`coarse_solve_state`]).
pub(super) fn solve_assembled_state(
    state: &mut AggState,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    (coarse_tol, coarse_max_outer): (f64, usize),
    k: f64,
) -> Option<f64> {
    let AggState { plan, bufs: ab } = state;
    let gc = group_map.n_coarse;
    let n_agg = plan.coarse.n_cells;
    let ilu_plan = plan.coarse.ilu_plan.as_ref()?;
    let view = CoarseOpView {
        n_cells: n_agg,
        n_coarse: gc,
        indptr: &plan.coarse.indptr,
        indices: &plan.coarse.indices,
        diag_slots: &plan.coarse.diag_slots,
        plan: ilu_plan,
        cell_volumes: &plan.coarse.cell_volumes,
        within: CoarseWithin::Slices(&ab.within_values),
        sig_s_offdiag: &ab.bufs.sig_s_offdiag,
        has_upscatter: ab.bufs.has_upscatter,
        nu_sig_f: &ab.bufs.nu_sig_f,
        chi: &ab.bufs.chi,
    };
    solve_coarse_eigenvalue_ws(
        &view,
        k,
        &ab.bufs.phi_c_raw,
        coarse_tol,
        coarse_max_outer,
        true,
        cmfd_cfg.coarse_max_inner,
        cmfd_cfg.coarse_gmres_restart,
        &mut ab.coarse_ws,
    )
    .ok()
    .map(|(k_c, _)| k_c)
}

/// One aggregated coarse step: condense, solve the node eigenproblem, prolong into `phi_work`.
/// Returns the coarse eigenvalue and whether the prolongation was applied.
#[allow(
    clippy::too_many_arguments,
    reason = "internal aggregated CMFD step mirroring the cell-wise coarse step"
)]
pub(super) fn apply_agg_coarse_step(
    state: &mut AggState,
    fine: &CmfdMeshCache,
    fine_bufs: &CellCollapseBuffers,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    coarse_sched: (f64, usize),
    (omega, k): (f64, f64),
    phi: &[f64],
    phi_work: &mut [f64],
) -> (f64, bool) {
    restrict_into_state(state, fine, fine_bufs, group_map, cmfd_cfg.flux_floor, phi);
    let Some(k_c) = coarse_solve_state(state, group_map, cmfd_cfg, coarse_sched, k)
    else {
        return (k, false);
    };
    let AggState { plan, bufs: ab } = state;
    let gc = group_map.n_coarse;
    let n_agg = plan.coarse.n_cells;
    let nc = fine.n_cells;
    for c in 0..gc {
        for a in 0..n_agg {
            let old_v = ab.bufs.phi_c_raw[c * n_agg + a];
            let new_v = ab.coarse_ws.c_phi[c * n_agg + a];
            for i in plan.agg.node_range(a) {
                ab.old_fine[c * nc + i] = old_v;
                ab.new_fine[c * nc + i] = new_v;
            }
        }
    }
    if prolong_multiplicative(
        op,
        group_map,
        &ab.old_fine,
        &ab.new_fine,
        cmfd_cfg,
        omega,
        phi_work,
    ) {
        (k_c, true)
    } else {
        (k, false)
    }
}
