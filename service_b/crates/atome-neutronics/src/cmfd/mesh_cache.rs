// SPDX-License-Identifier: MIT

//! Precomputed per-mesh CMFD geometry, sparsity pattern, slab `ILU(0)` plan, and face conductances.

use std::sync::OnceLock;

use atome_data::MacroXsField;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};
use rayon::prelude::*;

use super::{BoundaryFaceSlot, CoarseGroupMap, Direction, InteriorFaceSlot};
use crate::NeutronicsError;
use crate::coarse_krylov::{CsrPattern, SlabIluPlan};
use crate::sp3::{MeshSparsityPattern, TransportMode};

// - structures section                                                               - //

/// Mesh-invariant CSR pattern, face slot lookups, and optional fine `SlabIluPlan` shared across
/// all replica lanes in a batched resident `odCMFD` solve.
#[derive(Clone, Debug)]
pub(super) struct CmfdMeshTopology {
    pub(super) n_cells: usize,
    pub(super) n_faces: usize,
    pub(super) cell_volumes: Vec<f64>,
    pub(super) bz2: f64,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    diag_slots: Vec<usize>,
    ilu_plan: Option<SlabIluPlan>,
    pub(super) interior_faces: Vec<InteriorFaceSlot>,
    pub(super) boundary_faces: Vec<BoundaryFaceSlot>,
    /// `(owner, d_owner_cm, face_index)` for boundary faces (avoids borrowing `mesh`).
    pub(super) bnd_meta: Vec<(usize, f64, usize)>,
}

impl CmfdMeshTopology {
    // constructors
    /// Builds mesh-invariant CMFD topology with parallel diagonal and interior-face CSR lookups.
    pub(super) fn build(
        mesh: &dyn GeometryEngine,
        op_pattern: Option<(&[u32], &[u32])>,
        build_ilu: bool,
    ) -> Result<Self, NeutronicsError> {
        let nc = mesh.num_cells();
        let (indptr, indices) = cell_pattern_for(mesh, op_pattern)?;
        let faces_desc = mesh.faces();
        let n_faces = faces_desc.len();
        let diag_slots = if nc >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
            (0..nc)
                .into_par_iter()
                .map(|i| find_csr_slot(&indptr, &indices, i, i))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..nc)
                .map(|i| find_csr_slot(&indptr, &indices, i, i))
                .collect::<Result<Vec<_>, _>>()?
        };
        let ilu_plan = if build_ilu {
            Some(
                SlabIluPlan::build(
                    nc,
                    CsrPattern {
                        indptr: &indptr,
                        indices: &indices,
                        diag_slots: &diag_slots,
                    },
                )
                .ok_or_else(|| {
                    NeutronicsError::InvalidInput(
                        "CMFD coarse pattern rejected by the C26 slab row windows"
                            .to_string(),
                    )
                })?,
            )
        } else {
            None
        };
        let mut raw_int: Vec<(usize, usize, usize, f64, f64, f64)> =
            Vec::with_capacity(n_faces);
        let mut boundary_faces = Vec::new();
        let mut bnd_meta = Vec::new();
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
                    let d_nei = *d_neighbor_cm;
                    if d_nei <= 0.0 || !d_nei.is_finite() {
                        return Err(NeutronicsError::InvalidInput(
                            "invalid interior face neighbor distance".to_string(),
                        ));
                    }
                    raw_int.push((
                        f_idx,
                        f.owner,
                        *neighbor,
                        f.area_cm2,
                        f.d_owner_cm,
                        d_nei,
                    ));
                }
                FaceKind::Boundary(_) => {
                    let i = f.owner;
                    let bnd_idx = bnd_meta.len();
                    bnd_meta.push((i, f.d_owner_cm, f_idx));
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
        let interior_faces =
            resolve_interior_slots(&indptr, &indices, &diag_slots, &raw_int)?;
        Ok(Self {
            n_cells: nc,
            n_faces,
            cell_volumes: mesh.cell_volumes().to_vec(),
            bz2: mesh.axial_buckling_sq().unwrap_or(0.0),
            indptr,
            indices,
            diag_slots,
            ilu_plan,
            interior_faces,
            boundary_faces,
            bnd_meta,
        })
    }

    // functions
    /// Returns `true` when `(n_cells, indptr, indices)` match `op_pattern` exactly.
    pub(super) fn matches_pattern(
        &self,
        n_cells: usize,
        op_pattern: Option<(&[u32], &[u32])>,
    ) -> bool {
        n_cells == self.n_cells
            && op_pattern.is_some_and(|(ip, ix)| {
                ip == self.indptr.as_slice() && ix == self.indices.as_slice()
            })
    }
}

/// Resolves CSR off-diagonal slot indices for all interior faces (in parallel when large).
fn resolve_interior_slots(
    indptr: &[u32],
    indices: &[u32],
    diag_slots: &[usize],
    raw_int: &[(usize, usize, usize, f64, f64, f64)],
) -> Result<Vec<InteriorFaceSlot>, NeutronicsError> {
    let map_int = |&(f_idx, i, j, area, d_own, d_nei): &(
        usize,
        usize,
        usize,
        f64,
        f64,
        f64,
    )|
     -> Result<InteriorFaceSlot, NeutronicsError> {
        let k_ij = find_csr_slot(indptr, indices, i, j)?;
        let k_ji = find_csr_slot(indptr, indices, j, i)?;
        Ok(InteriorFaceSlot {
            f_idx,
            owner: i,
            neighbor: j,
            k_ii: diag_slots[i],
            k_jj: diag_slots[j],
            k_ij,
            k_ji,
            area,
            d_own,
            d_nei,
        })
    };
    if raw_int.len() >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
        raw_int.par_iter().map(map_int).collect()
    } else {
        raw_int.iter().map(map_int).collect()
    }
}

// - structures section                                                               - //

/// Precomputed mesh sparsity slots and fine-group face transmissibilities / Marshak boundary tables.
#[derive(Clone, Debug)]
pub(super) struct CmfdMeshCache {
    pub(super) n_cells: usize,
    pub(super) n_faces: usize,
    pub(super) n_groups: usize,
    pub(super) mode: TransportMode,
    pub(super) cell_volumes: Vec<f64>,
    pub(super) bz2: f64,
    pub(super) indptr: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) diag_slots: Vec<usize>,
    /// Slab partition and in-slab row windows of the coarse pattern (`C26`).
    /// `None` on device-resident fine caches that never run the CPU fine `ILU(0)` solver.
    pub(super) ilu_plan: Option<SlabIluPlan>,
    pub(super) interior_faces: Vec<InteriorFaceSlot>,
    pub(super) boundary_faces: Vec<BoundaryFaceSlot>,
    /// Face-major `[int_idx * n_groups + g]` interior harmonic transmissibilities.
    pub(super) fine_tau0_fm: Vec<f64>,
    /// Boundary-major `[bnd_idx * n_groups + g]` boundary Marshak `[h00, h02]` entries.
    pub(super) fine_bnd_h_fm: Vec<[f64; 2]>,
    /// Pre-collapsed per-cell scattering column sums `[(i * gc + c_dst) * ng + g_src]`.
    pub(super) scat_col: Vec<f64>,
    /// Unweighted scattering block sums `[i * gc * gc + c_dst * gc + c_src]`.
    pub(super) sum_s_unw: Vec<f64>,
    /// Precomputed summed coarse fission spectrum `[i * gc + c]`.
    pub(super) chi_coarse: Vec<f64>,
    /// `true` when the tables describe the transposed (adjoint) problem: `scat_col` and
    /// `sum_s_unw` from `S_0^T`, `chi_coarse` from `nu_sig_f`, production read from `chi`.
    pub(super) adjoint: bool,
    /// Lazy flat cell-major `[n_cells * n_groups]` `sig_t` materialized only for GPU/resident tables.
    pub(super) sig_t_flat: OnceLock<Vec<f64>>,
    /// Lazy flat cell-major `[n_cells * n_groups]` `d0` materialized only for GPU/resident tables.
    pub(super) d0_flat: OnceLock<Vec<f64>>,
}

// - functions section                                                                - //

/// Looks up entry `(row, col)` in sorted CSR `(indptr, indices)`, returning an error if missing.
pub(super) fn find_csr_slot(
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
pub(super) fn validate_xs_dims(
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
    xs.validate_shapes().map_err(|e| {
        NeutronicsError::InvalidInput(format!("MacroXsField shape mismatch: {e}"))
    })?;
    Ok(())
}

// - constants section                                                                - //

/// Cells per problem above which the per-cell scattering precompute runs in parallel (each cell's
/// sums are unchanged, so the tables are bit-identical either way).
pub(super) const PRECOMPUTE_PAR_MIN_CELL_GROUPS: usize = 65_536;

// - functions section                                                                - //

/// Per-cell scattering column sums `scat_col[c_dst][g_src]`, unweighted coarse block sums
/// `sum_s_unw[c_dst][c_src]` and summed spectrum `chi_coarse[c]` of the solved problem.
///
/// Computed once per unique XS state and expanded across cells by `state_of_cell` (bit-identical
/// to evaluating every cell independently, and up to `20,000x` faster on isothermal meshes).
pub(super) fn precompute_scatter_and_chi(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    adjoint: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nc = xs.n_cells;
    let ns = xs.n_states();
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let sc_stride = gc * ng;
    let su_stride = gc * gc;
    let mut state_sc = vec![0.0_f64; ns * sc_stride];
    let mut state_su = vec![0.0_f64; ns * su_stride];
    let mut state_ch = vec![0.0_f64; ns * gc];
    let fill_state = |s: usize, sc: &mut [f64], su: &mut [f64], ch: &mut [f64]| {
        if adjoint {
            scatter_and_chi_state_transposed(xs, group_map, s, sc, su, ch);
        } else {
            scatter_and_chi_state(xs, group_map, s, sc, su, ch);
        }
    };
    if ns * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS
        && rayon::current_thread_index().is_none()
    {
        state_sc
            .par_chunks_mut(sc_stride)
            .zip(state_su.par_chunks_mut(su_stride))
            .zip(state_ch.par_chunks_mut(gc))
            .enumerate()
            .for_each(|(s, ((sc, su), ch))| fill_state(s, sc, su, ch));
    } else {
        for (s, ((sc, su), ch)) in state_sc
            .chunks_mut(sc_stride)
            .zip(state_su.chunks_mut(su_stride))
            .zip(state_ch.chunks_mut(gc))
            .enumerate()
        {
            fill_state(s, sc, su, ch);
        }
    }
    let mut scat_col = vec![0.0_f64; nc * sc_stride];
    let mut sum_s_unw = vec![0.0_f64; nc * su_stride];
    let mut chi_coarse = vec![0.0_f64; nc * gc];
    let expand_cell = |i: usize, sc: &mut [f64], su: &mut [f64], ch: &mut [f64]| {
        let s = xs.state_of_cell(i);
        sc.copy_from_slice(&state_sc[s * sc_stride..(s + 1) * sc_stride]);
        su.copy_from_slice(&state_su[s * su_stride..(s + 1) * su_stride]);
        ch.copy_from_slice(&state_ch[s * gc..(s + 1) * gc]);
    };
    if nc * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS
        && rayon::current_thread_index().is_none()
    {
        scat_col
            .par_chunks_mut(sc_stride)
            .zip(sum_s_unw.par_chunks_mut(su_stride))
            .zip(chi_coarse.par_chunks_mut(gc))
            .enumerate()
            .for_each(|(i, ((sc, su), ch))| expand_cell(i, sc, su, ch));
    } else {
        for (i, ((sc, su), ch)) in scat_col
            .chunks_mut(sc_stride)
            .zip(sum_s_unw.chunks_mut(su_stride))
            .zip(chi_coarse.chunks_mut(gc))
            .enumerate()
        {
            expand_cell(i, sc, su, ch);
        }
    }
    (scat_col, sum_s_unw, chi_coarse)
}

/// Expands a state-indexed `[n_states * ng]` array to cell-major `[n_cells * ng]`, using
/// `rayon` when `n_cells * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS`.
pub(super) fn expand_state_array_par(
    xs: &MacroXsField,
    state_arr: &[f64],
    ng: usize,
) -> Vec<f64> {
    if xs.n_cells * ng < PRECOMPUTE_PAR_MIN_CELL_GROUPS
        || rayon::current_thread_index().is_some()
    {
        return xs.expand_state_array(state_arr, ng);
    }
    let mut out = vec![0.0_f64; xs.n_cells * ng];
    out.par_chunks_mut(ng).enumerate().for_each(|(i, dst)| {
        let off = xs.state_of_cell(i) * ng;
        dst.copy_from_slice(&state_arr[off..off + ng]);
    });
    out
}

/// One unique XS state of [`precompute_scatter_and_chi`] (forward problem).
fn scatter_and_chi_state(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    s: usize,
    scat_col: &mut [f64],
    sum_s_unw: &mut [f64],
    chi_coarse: &mut [f64],
) {
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let s0_i = &xs.state_sig_s0()[s];
    let chi_i = &xs.state_chi()[s * ng..(s + 1) * ng];
    for (c_dst, &(gs_d, ge_d)) in group_map.coarse_bounds.iter().enumerate() {
        let dst_off = c_dst * ng;
        let mut sum_chi = 0.0_f64;
        for (g_dst, &chi_g) in chi_i.iter().enumerate().take(ge_d).skip(gs_d) {
            sum_chi += chi_g;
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

/// One unique XS state of [`precompute_scatter_and_chi`] for the transposed problem: the forward
/// entry `S(g_dst <- g_src)` is the adjoint entry `S^T(g_src <- g_dst)`, and the adjoint spectrum
/// is `nu_sig_f` (`F^T = nu_sig_f chi^T`).
fn scatter_and_chi_state_transposed(
    xs: &MacroXsField,
    group_map: &CoarseGroupMap,
    s: usize,
    scat_col: &mut [f64],
    sum_s_unw: &mut [f64],
    chi_coarse: &mut [f64],
) {
    let ng = xs.n_groups;
    let gc = group_map.n_coarse;
    let s0_i = &xs.state_sig_s0()[s];
    let nsf_i = &xs.state_nu_sig_f()[s * ng..(s + 1) * ng];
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
        chi_coarse[c] = nsf_i[gs..ge].iter().sum();
    }
}

/// Fine-group conductances `tau0[f * ng + g] = A_f / (d_own / D0_i + d_nei / D0_j)` of the
/// interior faces. Each entry is computed alone (in parallel on large meshes), so the table is the
/// same at any thread count.
pub(super) fn interior_face_conductances(
    faces: &[InteriorFaceSlot],
    xs: &MacroXsField,
) -> Result<Vec<f64>, NeutronicsError> {
    let ng = xs.n_groups;
    let mut tau0 = vec![0.0_f64; faces.len() * ng];
    let face = |(out, f): (&mut [f64], &InteriorFaceSlot)| -> bool {
        let d0_i = xs.cell_d0(f.owner);
        let d0_j = xs.cell_d0(f.neighbor);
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

/// Fine-group conductances `tau0[m * ng + g]` computed strictly for the coarse interior face
/// members in `cif_fine`, skipping intra-node faces that cancel during aggregation.
pub(super) fn cif_face_conductances(
    interior_faces: &[InteriorFaceSlot],
    cif_fine: &[(usize, f64)],
    xs: &MacroXsField,
) -> Result<Vec<f64>, NeutronicsError> {
    let ng = xs.n_groups;
    let mut tau0 = vec![0.0_f64; cif_fine.len() * ng];
    let member = |(out, &(int_idx, _)): (&mut [f64], &(usize, f64))| -> bool {
        let f = &interior_faces[int_idx];
        let d0_i = xs.cell_d0(f.owner);
        let d0_j = xs.cell_d0(f.neighbor);
        let mut valid = true;
        for ((t, &di), &dj) in out.iter_mut().zip(d0_i).zip(d0_j) {
            valid &= !(di <= 0.0 || dj <= 0.0);
            *t = f.area / (f.d_own / di + f.d_nei / dj);
        }
        valid
    };
    let valid = if tau0.len() >= PRECOMPUTE_PAR_MIN_CELL_GROUPS
        && rayon::current_thread_index().is_none()
    {
        tau0.par_chunks_mut(ng).zip(cif_fine.par_iter()).all(member)
    } else {
        tau0.chunks_mut(ng).zip(cif_fine).all(member)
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
pub(super) fn cell_pattern_for(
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
pub(super) fn check_face_cells(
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
    /// State-indexed production cross section of the solved problem: `nu_sig_f` (forward) or `chi` (adjoint).
    pub(super) fn production<'x>(&self, xs: &'x MacroXsField) -> &'x [f64] {
        if self.adjoint {
            xs.state_chi()
        } else {
            xs.state_nu_sig_f()
        }
    }

    /// Flat cell-major `[n_cells * n_groups]` `sig_t`, materialized lazily for resident/GPU tables.
    pub(super) fn sig_t_flat(&self, xs: &MacroXsField) -> &[f64] {
        self.sig_t_flat
            .get_or_init(|| expand_state_array_par(xs, xs.state_sig_t(), self.n_groups))
    }

    /// Flat cell-major `[n_cells * n_groups]` `d0`, materialized lazily for resident/GPU tables.
    pub(super) fn d0_flat(&self, xs: &MacroXsField) -> &[f64] {
        self.d0_flat
            .get_or_init(|| expand_state_array_par(xs, xs.state_d0(), self.n_groups))
    }

    pub(super) fn direction(&self) -> Direction {
        if self.adjoint {
            Direction::Adjoint
        } else {
            Direction::Forward
        }
    }

    // constructors
    /// Builds the fine-mesh tables of a CMFD solve including the CPU fine `SlabIluPlan`.
    ///
    /// `op_pattern` is the cell pattern of the operator assembled on `mesh`
    /// ([`MultiGroupOperator::cell_pattern`]): it is the pattern [`MeshSparsityPattern::build`]
    /// returns, so passing it skips that per-solve rebuild and its mesh topology validation (about
    /// 60 ms per solve on the `220,560`-cell `spx-bench` mesh, M2). Every face is still range-checked
    /// and looked up in it.
    pub(super) fn build(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        mode: TransportMode,
        group_map: &CoarseGroupMap,
        dir: Direction,
        op_pattern: Option<(&[u32], &[u32])>,
    ) -> Result<Self, NeutronicsError> {
        validate_xs_dims(mesh, xs)?;
        let topo = CmfdMeshTopology::build(mesh, op_pattern, true)?;
        Self::from_topology(mesh, &topo, xs, mode, group_map, dir)
    }

    /// Builds fine-mesh CMFD tables without the unused fine `SlabIluPlan` (resident solves).
    pub(super) fn build_without_ilu(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        mode: TransportMode,
        group_map: &CoarseGroupMap,
        dir: Direction,
        op_pattern: Option<(&[u32], &[u32])>,
    ) -> Result<Self, NeutronicsError> {
        validate_xs_dims(mesh, xs)?;
        let topo = CmfdMeshTopology::build(mesh, op_pattern, false)?;
        Self::from_topology(mesh, &topo, xs, mode, group_map, dir)
    }

    /// Builds a topology-only `CmfdMeshCache` shell (no XS-dependent face/scatter tables) for
    /// constructing a shared [`super::agg::AggPlan`] without allocating `fine_tau0_fm`.
    pub(super) fn shell_from_topology(
        topo: &CmfdMeshTopology,
        n_groups: usize,
        mode: TransportMode,
        dir: Direction,
    ) -> Self {
        Self {
            n_cells: topo.n_cells,
            n_faces: topo.n_faces,
            n_groups,
            mode,
            cell_volumes: topo.cell_volumes.clone(),
            bz2: topo.bz2,
            indptr: topo.indptr.clone(),
            indices: topo.indices.clone(),
            diag_slots: topo.diag_slots.clone(),
            ilu_plan: topo.ilu_plan.clone(),
            interior_faces: topo.interior_faces.clone(),
            boundary_faces: topo.boundary_faces.clone(),
            fine_tau0_fm: Vec::new(),
            fine_bnd_h_fm: Vec::new(),
            scat_col: Vec::new(),
            sum_s_unw: Vec::new(),
            chi_coarse: Vec::new(),
            adjoint: dir.is_adjoint(),
            sig_t_flat: OnceLock::new(),
            d0_flat: OnceLock::new(),
        }
    }

    /// Materializes XS-dependent CMFD tables from a shared mesh-invariant [`CmfdMeshTopology`].
    pub(super) fn from_topology(
        mesh: &dyn GeometryEngine,
        topo: &CmfdMeshTopology,
        xs: &MacroXsField,
        mode: TransportMode,
        group_map: &CoarseGroupMap,
        dir: Direction,
    ) -> Result<Self, NeutronicsError> {
        validate_xs_dims(mesh, xs)?;
        if mesh.num_cells() != topo.n_cells {
            return Err(NeutronicsError::InvalidInput(
                "CMFD topology cell count does not match mesh".to_string(),
            ));
        }
        let faces_desc = mesh.faces();
        let bnd_entries: Vec<(usize, f64, &BoundaryCond)> = topo
            .bnd_meta
            .iter()
            .map(|&(owner, d_own, f_idx)| match faces_desc.get(f_idx) {
                Some(f) => match &f.kind {
                    FaceKind::Boundary(bc) => Ok((owner, d_own, bc)),
                    FaceKind::Interior { .. } => Err(NeutronicsError::InvalidInput(
                        format!("CMFD topology face {f_idx} is no longer a boundary"),
                    )),
                },
                None => Err(NeutronicsError::InvalidInput(format!(
                    "CMFD topology face {f_idx} out of bounds"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fine_tau0_fm = interior_face_conductances(&topo.interior_faces, xs)?;
        let fine_bnd_h_fm = Self::build_boundary_table(&bnd_entries, mode, xs)?;
        let (scat_col, sum_s_unw, chi_coarse) =
            precompute_scatter_and_chi(xs, group_map, dir.is_adjoint());
        Ok(Self {
            n_cells: topo.n_cells,
            n_faces: topo.n_faces,
            n_groups: xs.n_groups,
            mode,
            cell_volumes: topo.cell_volumes.clone(),
            bz2: topo.bz2,
            indptr: topo.indptr.clone(),
            indices: topo.indices.clone(),
            diag_slots: topo.diag_slots.clone(),
            ilu_plan: topo.ilu_plan.clone(),
            interior_faces: topo.interior_faces.clone(),
            boundary_faces: topo.boundary_faces.clone(),
            fine_tau0_fm,
            fine_bnd_h_fm,
            scat_col,
            sum_s_unw,
            chi_coarse,
            adjoint: dir.is_adjoint(),
            sig_t_flat: OnceLock::new(),
            d0_flat: OnceLock::new(),
        })
    }

    // functions
    pub(super) fn build_boundary_table(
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
            let s = xs.state_of_cell(i);
            let d0_s = &xs.state_d0()[s * ng..(s + 1) * ng];
            let d2_s = &xs.state_d2()[s * ng..(s + 1) * ng];
            for (g, slot) in h_out.iter_mut().enumerate() {
                let d0 = d0_s[g];
                let d2 = d2_s[g];
                let h = match (mode, bc) {
                    (_, BoundaryCond::MmsFlux(_)) => {
                        return Err(NeutronicsError::InvalidInput(
                            "CMFD does not accept BoundaryCond::MmsFlux faces"
                                .to_string(),
                        ));
                    }
                    (_, BoundaryCond::DirichletZero) => [d0 / d_own, 0.0],
                    (
                        TransportMode::DiffusionP1,
                        BoundaryCond::Vacuum
                        | BoundaryCond::Reflective
                        | BoundaryCond::Albedo(_),
                    ) => {
                        let alpha = bc.marshak_albedo(g).ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "Albedo vec shorter than n_groups".to_string(),
                            )
                        })?;
                        [marshak_p1_robin_f64(alpha, d0, d_own)?, 0.0]
                    }
                    (
                        TransportMode::TransportSp3,
                        BoundaryCond::Vacuum
                        | BoundaryCond::Reflective
                        | BoundaryCond::Albedo(_),
                    ) => {
                        let alpha = bc.marshak_albedo(g).ok_or_else(|| {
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
        if n_bnd * ng >= PRECOMPUTE_PAR_MIN_CELL_GROUPS
            && rayon::current_thread_index().is_none()
        {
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
