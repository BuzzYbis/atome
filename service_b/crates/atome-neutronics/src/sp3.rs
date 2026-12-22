// SPDX-License-Identifier: MIT

//! Level 1 cell-centered finite-volume `SP3` and `P1` within-group assembly, `PCG` solvers, and
//! `MMS` verification.
//!
//! - **`SP3` scaling:** multiplies the second-moment (`phi2`) equation by `5`, symmetrizing the
//!   `2x2` per-cell Marshak and interior coupling blocks over interleaved `[2 * cell, 2 * cell + 1]`
//!   unknowns (`[phi0, phi2]`).
//! - **Cross sections:** indexed as `[cell * n_groups + group]` with removal
//!   `sig_r = sig_t - sig_s0[g,g]` `[cm^-1]`, `sig_t2` `[cm^-1]`, and diffusion coefficients
//!   `d0`, `d2` `[cm]`.
//! - **`P1` mode:** emits scalar CSR matrices on `[cell]` unknowns with `d0` and `sig_r`.

use crate::NeutronicsError;
use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, MacroXsField};
use atome_kernel::bsr::validate_bsr_symmetric_with_diag;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_kernel::transpose::csr_transpose_u32_map;
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};
use rayon::prelude::*;
use std::sync::Arc;

// - enumerations section                                                             - //

/// Runtime neutronics angular transport approximation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportMode {
    /// Simplified spherical harmonics `SP3` coupled `(phi0, phi2)` transport operator.
    TransportSp3,
    /// Scalar `P1` diffusion operator.
    DiffusionP1,
}

/// Unified within-group sparse operator returned by [`assemble_within_group`].
#[derive(Clone, Debug, PartialEq)]
pub enum WithinGroupOperator {
    /// 2x2 block-sparse `SP3` within-group operator.
    Sp3(Bsr2x2MatrixF64),
    /// Scalar CSR `P1` within-group operator.
    P1(CsrMatrixF64),
}

// - functions section                                                                - //

/// Dispatches within-group assembly to `SP3` (2x2 BSR) or `P1` (scalar CSR) according to `mode`.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mesh`, `xs`, or `group` fail validation or assembly.
pub fn assemble_within_group(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(WithinGroupOperator, Vec<f64>), NeutronicsError> {
    match mode {
        TransportMode::TransportSp3 => {
            let (mat, rhs) = assemble_within_group_sp3(mesh, xs, group)?;
            Ok((WithinGroupOperator::Sp3(mat), rhs))
        }
        TransportMode::DiffusionP1 => {
            let (mat, rhs) = assemble_within_group_p1(mesh, xs, group)?;
            Ok((WithinGroupOperator::P1(mat), rhs))
        }
    }
}

/// Solves a [`WithinGroupOperator`] system `A x = rhs` via PCG according to `mode`.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mode` mismatches `op`, dimensions fail validation, or PCG breaks down / fails to converge.
pub fn solve_within_group_pcg(
    mode: TransportMode,
    op: &WithinGroupOperator,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    match (mode, op) {
        (TransportMode::TransportSp3, WithinGroupOperator::Sp3(mat)) => {
            solve_sp3_pcg(mat, rhs, tol, max_iter)
        }
        (TransportMode::DiffusionP1, WithinGroupOperator::P1(mat)) => {
            solve_p1_pcg(mat, rhs, tol, max_iter)
        }
        _ => Err(NeutronicsError::InvalidInput(
            "TransportMode does not match WithinGroupOperator variant".to_string(),
        )),
    }
}

/// Assembles a within-group operator using a precomputed immutable [`MeshSparsityPattern`].
///
/// # Errors
/// Returns [`NeutronicsError`] if `pattern`, `mesh`, `xs`, or `group` fail validation or assembly.
pub fn assemble_within_group_with_pattern(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<(WithinGroupOperator, Vec<f64>), NeutronicsError> {
    match mode {
        TransportMode::TransportSp3 => {
            let (mat, rhs) =
                assemble_within_group_sp3_with_pattern(mesh, xs, group, pattern)?;
            Ok((WithinGroupOperator::Sp3(mat), rhs))
        }
        TransportMode::DiffusionP1 => {
            let (mat, rhs) =
                assemble_within_group_p1_with_pattern(mesh, xs, group, pattern)?;
            Ok((WithinGroupOperator::P1(mat), rhs))
        }
    }
}

/// Assembles a within-group operator using prevalidated `xs`, pre-extracted flat
/// `sig_s0_diag` (`[n_cells * n_groups]`), and [`MeshSparsityPattern`], skipping unused
/// RHS allocation for `SP3`.
pub(crate) fn assemble_within_group_with_pattern_prevalidated_diag(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    sig_s0_diag: &[f64],
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<WithinGroupOperator, NeutronicsError> {
    match mode {
        TransportMode::TransportSp3 => {
            let mat =
                assemble_sp3_with_pattern_no_rhs(mesh, xs, sig_s0_diag, group, pattern)?;
            Ok(WithinGroupOperator::Sp3(mat))
        }
        TransportMode::DiffusionP1 => {
            let (mat, _) = assemble_p1_with_pattern_core(mesh, xs, group, pattern)?;
            Ok(WithinGroupOperator::P1(mat))
        }
    }
}

// - enumerations section                                                             - //

/// Precomputed BSR/CSR value-array indices touched by one mesh face during assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaceSparsitySlots {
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

/// Precomputed compact off-diagonal value-array indices touched by one mesh face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompactFaceSlots {
    Interior { k_off_ij: usize, k_off_ji: usize },
    Boundary,
}

// - structures section                                                               - //

/// Immutable precomputed BSR/CSR sparsity graph, face lookup slots, and `C7` transpose permutation
/// for a [`GeometryEngine`] mesh (`Objective 5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshSparsityPattern {
    n_cells: usize,
    n_faces: usize,
    indptr: Arc<[u32]>,
    indices: Arc<[u32]>,
    diag_slot: Vec<usize>,
    face_slots: Vec<FaceSparsitySlots>,
    compact_off_ptr: Arc<[u32]>,
    compact_lower_end: Arc<[u32]>,
    compact_off_cols: Arc<[u32]>,
    compact_face_slots: Vec<CompactFaceSlots>,
    compact_valid: bool,
}

// - functions section                                                                - //

/// Returns the value-array index of entry `(row, col)` in sorted CSR/BSR `(indptr, indices)`.
fn find_bsr_slot(
    indptr: &[u32],
    indices: &[u32],
    row: usize,
    col: usize,
) -> Result<usize, NeutronicsError> {
    let col_u32 = usize_to_u32(col)?;
    atome_kernel::bsr::find_bsr_entry(indptr, indices, row, col_u32).ok_or_else(|| {
        NeutronicsError::InvalidInput(format!(
            "missing BSR/CSR sparsity entry ({row}, {col}) violating C5 invariant"
        ))
    })
}

/// Builds a symmetric, row-sorted CSR/BSR sparsity pattern `(indptr, indices)` containing the
/// diagonal and every interior-face cell pair.
fn build_flat_bsr_pattern(
    n_cells: usize,
    faces: &[FaceDescriptor],
) -> Result<(Vec<u32>, Vec<u32>), NeutronicsError> {
    if n_cells == 0 {
        return Err(NeutronicsError::InvalidInput(
            "mesh must contain at least one cell".to_string(),
        ));
    }
    if n_cells >= u32_to_usize(u32::MAX) {
        return Err(NeutronicsError::InvalidInput(
            "mesh n_cells exceeds u32::MAX - 1".to_string(),
        ));
    }
    let mut deg = vec![1_usize; n_cells];
    for f in faces {
        if let FaceKind::Interior { neighbor, .. } = f.kind {
            deg[f.owner] += 1;
            deg[neighbor] += 1;
        }
    }
    let mut raw_starts = Vec::with_capacity(n_cells + 1);
    let mut total_est = 0_usize;
    for &d in &deg {
        raw_starts.push(total_est);
        total_est += d;
    }
    raw_starts.push(total_est);

    let mut raw = vec![0_u32; total_est];
    let mut cursor = raw_starts[..n_cells].to_vec();
    for (i, pos) in cursor.iter_mut().enumerate() {
        raw[*pos] = usize_to_u32(i)?;
        *pos += 1;
    }
    for f in faces {
        if let FaceKind::Interior { neighbor, .. } = f.kind {
            let p_own = cursor[f.owner];
            raw[p_own] = usize_to_u32(neighbor)?;
            cursor[f.owner] = p_own + 1;
            let p_nei = cursor[neighbor];
            raw[p_nei] = usize_to_u32(f.owner)?;
            cursor[neighbor] = p_nei + 1;
        }
    }

    let mut indptr = Vec::with_capacity(n_cells + 1);
    indptr.push(0_u32);
    let mut indices = Vec::with_capacity(total_est);
    for i in 0..n_cells {
        let row_slice = &mut raw[raw_starts[i]..raw_starts[i + 1]];
        row_slice.sort_unstable();
        let mut prev: Option<u32> = None;
        for &col in row_slice.iter() {
            if prev != Some(col) {
                indices.push(col);
                prev = Some(col);
            }
        }
        if indices.len() > u32_to_usize(u32::MAX) {
            return Err(NeutronicsError::InvalidInput(
                "BSR nnz exceeds u32::MAX".to_string(),
            ));
        }
        indptr.push(usize_to_u32(indices.len())?);
    }
    if !validate_bsr_symmetric_with_diag(n_cells, &indptr, &indices) {
        return Err(NeutronicsError::InvalidInput(
            "constructed BSR pattern failed Creusot C5 symmetry/diagonal invariant"
                .to_string(),
        ));
    }
    Ok((indptr, indices))
}

impl MeshSparsityPattern {
    // constructors
    /// Validates mesh topology (`C4`), constructs the `C5`-verified symmetric sorted BSR/CSR pattern,
    /// and caches cell-diagonal slots, per-face lookup slots, and the `C7` transpose permutation.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if topology validation fails, indices overflow `u32::MAX`, or `C5`/`C7` fails.
    pub fn build(mesh: &dyn GeometryEngine) -> Result<Self, NeutronicsError> {
        mesh.validate_topology()?;
        let n_cells = mesh.num_cells();
        let faces = mesh.faces();
        let (indptr, indices) = build_flat_bsr_pattern(n_cells, faces)?;
        let mut diag_slot = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            diag_slot.push(find_bsr_slot(&indptr, &indices, i, i)?);
        }
        let mut face_slots = Vec::with_capacity(faces.len());
        for f in faces {
            let slot = match f.kind {
                FaceKind::Interior { neighbor, .. } => FaceSparsitySlots::Interior {
                    k_ii: diag_slot[f.owner],
                    k_jj: diag_slot[neighbor],
                    k_ij: find_bsr_slot(&indptr, &indices, f.owner, neighbor)?,
                    k_ji: find_bsr_slot(&indptr, &indices, neighbor, f.owner)?,
                },
                FaceKind::Boundary(_) => FaceSparsitySlots::Boundary {
                    k_ii: diag_slot[f.owner],
                },
            };
            face_slots.push(slot);
        }
        let (t_indptr, t_indices, _) =
            csr_transpose_u32_map(n_cells, n_cells, &indptr, &indices)?;
        if t_indptr != indptr || t_indices != indices {
            return Err(NeutronicsError::InvalidInput(
                "symmetric mesh pattern transpose mismatch".to_string(),
            ));
        }
        let (
            compact_off_ptr,
            compact_lower_end,
            compact_off_cols,
            compact_face_slots,
            compact_valid,
        ) = build_compact_pattern_and_slots(n_cells, faces, &indptr, &indices)?;
        Ok(Self {
            n_cells,
            n_faces: faces.len(),
            indptr: Arc::from(indptr),
            indices: Arc::from(indices),
            diag_slot,
            face_slots,
            compact_off_ptr: Arc::from(compact_off_ptr),
            compact_lower_end: Arc::from(compact_lower_end),
            compact_off_cols: Arc::from(compact_off_cols),
            compact_face_slots,
            compact_valid,
        })
    }

    // functions
    /// Number of mesh cells covered by this sparsity pattern.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Total non-zero BSR/CSR entries per group.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row pointer array of length `n_cells + 1`.
    #[must_use]
    pub fn indptr(&self) -> &[u32] {
        &self.indptr
    }

    /// Sorted column index array of length `nnz`.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    #[must_use]
    pub(crate) fn indptr_arc(&self) -> Arc<[u32]> {
        Arc::clone(&self.indptr)
    }

    #[must_use]
    pub(crate) fn indices_arc(&self) -> Arc<[u32]> {
        Arc::clone(&self.indices)
    }

    #[must_use]
    pub(crate) fn compact_valid(&self) -> bool {
        self.compact_valid
    }

    #[must_use]
    pub(crate) fn compact_off_ptr_arc(&self) -> Arc<[u32]> {
        Arc::clone(&self.compact_off_ptr)
    }

    #[must_use]
    pub(crate) fn compact_lower_end_arc(&self) -> Arc<[u32]> {
        Arc::clone(&self.compact_lower_end)
    }

    #[must_use]
    pub(crate) fn compact_off_cols_arc(&self) -> Arc<[u32]> {
        Arc::clone(&self.compact_off_cols)
    }

    /// Compact `C18` row pointers of length `n_cells + 1`.
    #[must_use]
    pub fn compact_off_ptr(&self) -> &[u32] {
        &self.compact_off_ptr
    }

    /// Compact `C18` strict lower-end indices of length `n_cells`.
    #[must_use]
    pub fn compact_lower_end(&self) -> &[u32] {
        &self.compact_lower_end
    }

    /// Compact `C18` off-diagonal column indices.
    #[must_use]
    pub fn compact_off_cols(&self) -> &[u32] {
        &self.compact_off_cols
    }

    /// Returns `true` if this pattern carries a validated `C18` compact `SP3` layout.
    #[must_use]
    pub fn has_compact_layout(&self) -> bool {
        self.compact_valid
    }

    #[must_use]
    pub(crate) fn diag_slot(&self, cell: usize) -> usize {
        self.diag_slot[cell]
    }

    #[must_use]
    pub(crate) fn face_slots(&self) -> &[FaceSparsitySlots] {
        &self.face_slots
    }

    /// Verifies that `mesh` has the same cell and face counts as this cached sparsity pattern.
    fn check_mesh_compat(
        &self,
        mesh: &dyn GeometryEngine,
    ) -> Result<(), NeutronicsError> {
        if mesh.num_cells() != self.n_cells || mesh.faces().len() != self.n_faces {
            return Err(NeutronicsError::InvalidInput(format!(
                "MeshSparsityPattern mismatch: pattern (cells={}, faces={}) vs mesh (cells={}, faces={})",
                self.n_cells,
                self.n_faces,
                mesh.num_cells(),
                mesh.faces().len()
            )));
        }
        Ok(())
    }
}

/// Built compact `C18` sparsity layout and per-face slot indices for a mesh.
type CompactPatternBuild = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<CompactFaceSlots>, bool);

/// Builds and `C18`-validates the strict lower/upper off-diagonal compact pattern and per-face
/// slot indices once per mesh.
fn build_compact_pattern_and_slots(
    n_cells: usize,
    faces: &[FaceDescriptor],
    indptr: &[u32],
    indices: &[u32],
) -> Result<CompactPatternBuild, NeutronicsError> {
    let n_off_est = indices.len().saturating_sub(n_cells);
    let mut off_ptr = Vec::with_capacity(n_cells + 1);
    let mut lower_end = Vec::with_capacity(n_cells);
    let mut off_cols = Vec::with_capacity(n_off_est);
    off_ptr.push(0_u32);
    for r in 0..n_cells {
        let (s, e) = csr_row_range(indptr, r);
        let mut lower = usize_to_u32(off_cols.len())?;
        for &c in &indices[s..e] {
            let cu = u32_to_usize(c);
            if cu == r {
                lower = usize_to_u32(off_cols.len())?;
                continue;
            }
            if cu < r {
                lower = usize_to_u32(off_cols.len() + 1)?;
            }
            off_cols.push(c);
        }
        lower_end.push(lower);
        off_ptr.push(usize_to_u32(off_cols.len())?);
    }
    let valid = atome_kernel::split::validate_strict_split(
        n_cells, &off_ptr, &off_cols, &lower_end,
    ) && !off_cols.is_empty();
    let mut compact_face_slots = Vec::with_capacity(if valid { faces.len() } else { 0 });
    if valid {
        for f in faces {
            let slot = match f.kind {
                FaceKind::Interior { neighbor, .. } => CompactFaceSlots::Interior {
                    k_off_ij: find_bsr_slot(&off_ptr, &off_cols, f.owner, neighbor)?,
                    k_off_ji: find_bsr_slot(&off_ptr, &off_cols, neighbor, f.owner)?,
                },
                FaceKind::Boundary(_) => CompactFaceSlots::Boundary,
            };
            compact_face_slots.push(slot);
        }
    }
    Ok((off_ptr, lower_end, off_cols, compact_face_slots, valid))
}

/// Validates mesh graph topology (`C4`) and constructs the symmetric sorted BSR/CSR pattern (`C5`).
///
/// # Errors
/// Returns [`NeutronicsError`] if topology validation fails, the mesh is empty, or indices exceed `u32::MAX`.
pub fn build_mesh_bsr_pattern(
    mesh: &dyn GeometryEngine,
) -> Result<(Vec<u32>, Vec<u32>), NeutronicsError> {
    mesh.validate_topology()?;
    build_flat_bsr_pattern(mesh.num_cells(), mesh.faces())
}

/// Validates a cell's `sig_s0` CSR matrix, skipping re-validation if it matches a recently
/// checked matrix stored in `cache` (at most 8 distinct material templates).
fn validate_s0_cell_cached<'a>(
    s0_cell: &'a Arc<CsrMatrixF64>,
    cell_idx: usize,
    ng: usize,
    cache: &mut Vec<&'a Arc<CsrMatrixF64>>,
) -> Result<(), NeutronicsError> {
    if cache
        .iter()
        .any(|&cached| Arc::ptr_eq(cached, s0_cell) || **cached == **s0_cell)
    {
        return Ok(());
    }
    s0_cell
        .validate("MacroXsField sig_s0")
        .map_err(|e| match e {
            atome_data::DataError::InvalidInput(m) => {
                NeutronicsError::InvalidInput(m.replacen(
                    "MacroXsField sig_s0",
                    &format!("MacroXsField cell {cell_idx} sig_s0"),
                    1,
                ))
            }
            other => NeutronicsError::Data(other),
        })?;
    if u32_to_usize(s0_cell.n_rows) != ng || u32_to_usize(s0_cell.n_cols) != ng {
        return Err(NeutronicsError::InvalidInput(format!(
            "cell {cell_idx} sig_s0 CSR dimensions != {ng}x{ng}"
        )));
    }
    if cache.len() < 8 {
        cache.push(s0_cell);
    }
    Ok(())
}

/// Validates mesh cell volumes `[cm^3]`, optional axial buckling `B_z^2` `[cm^-2]`, and
/// `MacroXsField` flat slice lengths against `n_cells * n_groups`.
fn validate_mesh_xs_header(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
) -> Result<(), NeutronicsError> {
    let n_cells = mesh.num_cells();
    let volumes = mesh.cell_volumes();
    if volumes.len() != n_cells || volumes.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(NeutronicsError::InvalidInput(
            "mesh cell_volumes invalid or length mismatch".to_string(),
        ));
    }
    if let Some(bz2) = mesh.axial_buckling_sq()
        && (!bz2.is_finite() || bz2 < 0.0)
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid axial_buckling_sq {bz2}"
        )));
    }
    if xs.n_cells != n_cells {
        return Err(NeutronicsError::InvalidInput(format!(
            "MacroXsField n_cells ({}) != mesh n_cells ({n_cells})",
            xs.n_cells
        )));
    }
    xs.validate_shapes().map_err(|e| {
        NeutronicsError::InvalidInput(format!("MacroXsField shape mismatch: {e}"))
    })?;
    Ok(())
}

/// Single-pass parallel validation of `pattern`, `mesh`, and every unique state/group entry of `xs`,
/// simultaneously validating per-state `S_0` CSR structure (with `Arc::ptr_eq` caching),
/// checking for upscatter, and extracting state-indexed `sig_s0_diag` (`[n_states * n_groups]`).
pub(crate) fn validate_mesh_and_xs_all_groups(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    pattern: &MeshSparsityPattern,
) -> Result<(Vec<f64>, bool), NeutronicsError> {
    pattern.check_mesh_compat(mesh)?;
    validate_mesh_xs_header(mesh, xs)?;
    let n_states = xs.n_states();
    let ng = xs.n_groups;
    let st_arr = xs.state_sig_t();
    let st2_arr = xs.state_sig_t2();
    let d0_arr = xs.state_d0();
    let d2_arr = xs.state_d2();
    let s0_states = xs.state_sig_s0();
    let mut sig_s0_diag = vec![0.0_f64; n_states * ng];
    let chunk_states =
        (n_states / (rayon::current_num_threads() * 4).max(1)).clamp(64, 4_096);
    let has_up = sig_s0_diag
        .par_chunks_mut(chunk_states * ng)
        .enumerate()
        .try_fold(
            || false,
            |mut acc_up, (chunk_idx, diag_chunk)| -> Result<bool, NeutronicsError> {
                let s_start = chunk_idx * chunk_states;
                let n_local = diag_chunk.len() / ng;
                let mut prev_ptr: Option<&Arc<CsrMatrixF64>> = None;
                let mut prev_up = false;
                let mut prev_diag = vec![0.0_f64; ng];
                let mut seen: Vec<(&Arc<CsrMatrixF64>, bool)> = Vec::with_capacity(8);
                for loc in 0..n_local {
                    let s = s_start + loc;
                    let s0_cell = &s0_states[s];
                    let diag_row = &mut diag_chunk[loc * ng..(loc + 1) * ng];
                    let cell_up = if let Some(p) = prev_ptr
                        && Arc::ptr_eq(p, s0_cell)
                    {
                        diag_row.copy_from_slice(&prev_diag);
                        prev_up
                    } else if let Some(&(_, cup)) = seen
                        .iter()
                        .find(|&&(k, _)| Arc::ptr_eq(k, s0_cell) || **k == **s0_cell)
                    {
                        for (g, dslot) in diag_row.iter_mut().enumerate().take(ng) {
                            *dslot = s0_cell.diag_entry(g);
                        }
                        prev_diag.copy_from_slice(diag_row);
                        cup
                    } else {
                        if u32_to_usize(s0_cell.n_rows) != ng
                            || u32_to_usize(s0_cell.n_cols) != ng
                        {
                            return Err(NeutronicsError::InvalidInput(format!(
                                "state {s} sig_s0 CSR dimensions != {ng}x{ng}"
                            )));
                        }
                        s0_cell.validate("CsrMatrixF64::transpose source")?;
                        let mut cup = false;
                        for (dst, dslot) in diag_row.iter_mut().enumerate().take(ng) {
                            let (rs, re) = csr_row_range(&s0_cell.indptr, dst);
                            let mut dv = 0.0;
                            for k in rs..re {
                                let src = u32_to_usize(s0_cell.indices[k]);
                                let val = s0_cell.values[k];
                                if src == dst {
                                    dv = val;
                                } else if src > dst && val != 0.0 {
                                    cup = true;
                                }
                            }
                            *dslot = dv;
                        }
                        prev_diag.copy_from_slice(diag_row);
                        if seen.len() < 8 {
                            seen.push((s0_cell, cup));
                        }
                        cup
                    };
                    prev_ptr = Some(s0_cell);
                    prev_up = cell_up;
                    acc_up |= cell_up;

                    let base = s * ng;
                    for (group, &s0_gg) in diag_row.iter().enumerate().take(ng) {
                        let idx = base + group;
                        let sig_t = st_arr[idx];
                        let sig_t2 = st2_arr[idx];
                        let d0 = d0_arr[idx];
                        let d2 = d2_arr[idx];
                        let sig_r = sig_t - s0_gg;
                        if !sig_t.is_finite()
                            || sig_t < 0.0
                            || !sig_t2.is_finite()
                            || sig_t2 <= 0.0
                            || !d0.is_finite()
                            || d0 <= 0.0
                            || !d2.is_finite()
                            || d2 <= 0.0
                            || !sig_r.is_finite()
                            || sig_r < 0.0
                        {
                            return Err(NeutronicsError::InvalidInput(format!(
                                "state {s} group {group} invalid XS \
                                 (sig_t={sig_t}, sig_r={sig_r}, sig_t2={sig_t2}, \
                                 d0={d0}, d2={d2})"
                            )));
                        }
                    }
                }
                Ok(acc_up)
            },
        )
        .try_reduce(|| false, |a, b| Ok(a | b))?;
    Ok((sig_s0_diag, has_up))
}

/// Validates `mesh` and `xs` fields required to assemble a single energy `group`.
fn validate_xs_for_mesh(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(), NeutronicsError> {
    validate_mesh_xs_header(mesh, xs)?;
    if group >= xs.n_groups {
        return Err(NeutronicsError::InvalidInput(format!(
            "group {group} >= xs.n_groups ({})",
            xs.n_groups
        )));
    }
    let ng = xs.n_groups;
    let st_arr = xs.state_sig_t();
    let st2_arr = xs.state_sig_t2();
    let d0_arr = xs.state_d0();
    let d2_arr = xs.state_d2();
    let mut s0_cache: Vec<&Arc<CsrMatrixF64>> = Vec::with_capacity(8);
    for (s, s0_state) in xs.state_sig_s0().iter().enumerate() {
        validate_s0_cell_cached(s0_state, s, ng, &mut s0_cache)?;
        let idx = s * ng + group;
        let sig_t = st_arr[idx];
        let sig_t2 = st2_arr[idx];
        let d0 = d0_arr[idx];
        let d2 = d2_arr[idx];
        let sig_r = sig_t - s0_state.diag_entry(group);
        if !sig_t.is_finite()
            || sig_t < 0.0
            || !sig_t2.is_finite()
            || sig_t2 <= 0.0
            || !d0.is_finite()
            || d0 <= 0.0
            || !d2.is_finite()
            || d2 <= 0.0
            || !sig_r.is_finite()
            || sig_r < 0.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "state {s} group {group} invalid XS (sig_t={sig_t}, sig_r={sig_r}, sig_t2={sig_t2}, d0={d0}, d2={d2})"
            )));
        }
    }
    Ok(())
}

/// Checks that a face has finite positive owner distance `d_owner_cm` `[cm]` and non-negative
/// `area_cm2` `[cm^2]`.
fn validate_face_geom(f: &FaceDescriptor) -> Result<(), NeutronicsError> {
    if f.d_owner_cm <= 0.0
        || !f.d_owner_cm.is_finite()
        || !f.area_cm2.is_finite()
        || f.area_cm2 < 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid mesh face geometry (area or d_owner_cm)".to_string(),
        ));
    }
    Ok(())
}

/// Accumulates one `SP3` boundary face (times-5 Marshak Robin, Dirichlet zero, or `MmsFlux`)
/// into the owner cell's diagonal `2x2` block and RHS.
fn assemble_sp3_boundary_face(
    bc: &BoundaryCond,
    grp: (usize, usize),
    geom_xs: (f64, f64, f64, f64),
    i: usize,
    diag_blk: &mut [f64; 4],
    rhs: Option<&mut [f64]>,
) -> Result<(), NeutronicsError> {
    let (group, ng) = grp;
    let (area, d_own, d0_i, d2_i) = geom_xs;
    match bc {
        BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h = marshak_surface_matrix_f64(alpha, d0_i, d2_i, d_own)?;
            diag_blk[0] += area * h[0][0];
            diag_blk[1] += area * h[0][1];
            diag_blk[2] += 5.0 * area * h[1][0];
            diag_blk[3] += 5.0 * area * h[1][1];
        }
        BoundaryCond::DirichletZero => {
            diag_blk[0] += area * d0_i / d_own;
            diag_blk[3] += 5.0 * area * d2_i / d_own;
        }
        BoundaryCond::MmsFlux(vals) => {
            let (g0, g2) = if vals.len() == 2 * ng {
                (vals[2 * group], vals[2 * group + 1])
            } else if vals.len() == ng {
                (vals[group], 0.0)
            } else {
                return Err(NeutronicsError::InvalidInput(
                    "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                ));
            };
            if !g0.is_finite() || !g2.is_finite() {
                return Err(NeutronicsError::InvalidInput(
                    "MmsFlux contains non-finite value".to_string(),
                ));
            }
            let c0 = area * d0_i / d_own;
            let c2 = 5.0 * area * d2_i / d_own;
            diag_blk[0] += c0;
            diag_blk[3] += c2;
            if let Some(rhs_buf) = rhs {
                rhs_buf[2 * i] += c0 * g0;
                rhs_buf[2 * i + 1] += c2 * g2;
            }
        }
    }
    Ok(())
}

/// Loops over all mesh faces and accumulates harmonic-average `SP3` interior coupling and boundary
/// contributions into `blocks` and optional `rhs`.
fn assemble_sp3_faces_with_pattern(
    mesh: &dyn GeometryEngine,
    grp: (usize, usize),
    d0_g: &[f64],
    d2_g: &[f64],
    pattern: &MeshSparsityPattern,
    blocks: &mut [[f64; 4]],
    mut rhs: Option<&mut [f64]>,
) -> Result<(), NeutronicsError> {
    let (group, ng) = grp;
    for (f, slot) in mesh.faces().iter().zip(pattern.face_slots.iter()) {
        let i = f.owner;
        let area = f.area_cm2;
        if area == 0.0 {
            continue;
        }
        validate_face_geom(f)?;
        let d0_i = d0_g[i];
        let d2_i = d2_g[i];

        match (&f.kind, *slot) {
            (
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                },
                FaceSparsitySlots::Interior {
                    k_ii,
                    k_jj,
                    k_ij,
                    k_ji,
                },
            ) => {
                let j = *neighbor;
                let dj = *d_neighbor_cm;
                if dj <= 0.0 || !dj.is_finite() {
                    return Err(NeutronicsError::InvalidInput(
                        "invalid interior neighbor distance".to_string(),
                    ));
                }
                let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_g[j]);
                let five_tau2 = 5.0 * (area / (f.d_owner_cm / d2_i + dj / d2_g[j]));
                blocks[k_ii][0] += tau0;
                blocks[k_ii][3] += five_tau2;
                blocks[k_jj][0] += tau0;
                blocks[k_jj][3] += five_tau2;
                blocks[k_ij][0] -= tau0;
                blocks[k_ij][3] -= five_tau2;
                blocks[k_ji][0] -= tau0;
                blocks[k_ji][3] -= five_tau2;
            }
            (FaceKind::Boundary(bc), FaceSparsitySlots::Boundary { k_ii }) => {
                assemble_sp3_boundary_face(
                    bc,
                    (group, ng),
                    (area, f.d_owner_cm, d0_i, d2_i),
                    i,
                    &mut blocks[k_ii],
                    rhs.as_deref_mut(),
                )?;
            }
            _ => {
                return Err(NeutronicsError::InvalidInput(
                    "MeshSparsityPattern face kind mismatch".to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Core prevalidated `SP3` within-group `2x2` BSR assembly (volumetric reaction/buckling blocks
/// plus interior/boundary face sweep).
fn assemble_sp3_with_pattern_core(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<(Bsr2x2MatrixF64, Vec<f64>), NeutronicsError> {
    let n_cells = pattern.n_cells;
    let ng = xs.n_groups;
    let mut blocks = vec![[0.0_f64; 4]; pattern.indices.len()];
    let mut rhs = vec![0.0_f64; 2 * n_cells];
    let mut d0_g = Vec::with_capacity(n_cells);
    let mut d2_g = Vec::with_capacity(n_cells);
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);

    for (i, (&v, &k)) in volumes
        .iter()
        .zip(pattern.diag_slot.iter())
        .enumerate()
        .take(n_cells)
    {
        let s = xs.state_of_cell(i);
        let idx = s * ng + group;
        let sig_t = xs.state_sig_t()[idx];
        let sig_s0_gg = xs.state_sig_s0()[s].diag_entry(group);
        let sig_r = sig_t - sig_s0_gg;
        let sig_t2 = xs.state_sig_t2()[idx];
        let d0 = xs.state_d0()[idx];
        let d2 = xs.state_d2()[idx];
        d0_g.push(d0);
        d2_g.push(d2);
        // Times-5 scaled SP3 volumetric block for [phi0, phi2]: multiplying the second-moment
        // equation by 5 yields symmetric off-diagonals -2 * V * sig_r and diagonal (4 sig_r + 5 sig_t2 + 5 d2 B_z^2).
        blocks[k][0] += v * (sig_r + d0 * bz2);
        blocks[k][1] += -2.0 * v * sig_r;
        blocks[k][2] += -2.0 * v * sig_r;
        blocks[k][3] += v * (4.0 * sig_r + 5.0 * sig_t2 + 5.0 * d2 * bz2);
    }

    assemble_sp3_faces_with_pattern(
        mesh,
        (group, ng),
        &d0_g,
        &d2_g,
        pattern,
        &mut blocks,
        Some(&mut rhs),
    )?;
    if blocks.iter().any(|b| b.iter().any(|v| !v.is_finite())) {
        return Err(NeutronicsError::InvalidInput(
            "within-group SP3: BSR contains non-finite block entry".to_string(),
        ));
    }

    Ok((
        Bsr2x2MatrixF64 {
            n_cells: usize_to_u32(n_cells)?,
            indptr: pattern.indptr.to_vec(),
            indices: pattern.indices.to_vec(),
            blocks,
        },
        rhs,
    ))
}

/// Assembles the symmetric `times-5` scaled within-group operator directly into a
/// [`crate::krylov::CompactSp3`] matrix using precomputed `C18` compact face slots, bypassing
/// full `2x2` BSR allocation and conversion.
pub(crate) fn assemble_compact_sp3_with_pattern_no_rhs(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    sig_s0_diag: &[f64],
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<crate::krylov::CompactSp3, NeutronicsError> {
    if !pattern.compact_valid {
        return Err(NeutronicsError::InvalidInput(
            "MeshSparsityPattern does not carry a valid C18 compact SP3 layout"
                .to_string(),
        ));
    }
    let n_cells = mesh.num_cells();
    let ng = xs.n_groups;
    let mut diag = vec![[0.0_f64; 4]; n_cells];
    let mut off_vals = vec![[0.0_f64; 2]; pattern.compact_off_cols.len()];
    let mut d0_g = Vec::with_capacity(n_cells);
    let mut d2_g = Vec::with_capacity(n_cells);
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);
    for (i, (&v, blk)) in volumes
        .iter()
        .zip(diag.iter_mut())
        .enumerate()
        .take(n_cells)
    {
        let s = xs.state_of_cell(i);
        let idx = s * ng + group;
        let sig_t = xs.state_sig_t()[idx];
        let sig_r = sig_t - sig_s0_diag[idx];
        let sig_t2 = xs.state_sig_t2()[idx];
        let d0 = xs.state_d0()[idx];
        let d2 = xs.state_d2()[idx];
        d0_g.push(d0);
        d2_g.push(d2);
        blk[0] += v * (sig_r + d0 * bz2);
        blk[1] += -2.0 * v * sig_r;
        blk[2] += -2.0 * v * sig_r;
        blk[3] += v * (4.0 * sig_r + 5.0 * sig_t2 + 5.0 * d2 * bz2);
    }
    for (f, slot) in mesh.faces().iter().zip(pattern.compact_face_slots.iter()) {
        let i = f.owner;
        let area = f.area_cm2;
        if area == 0.0 {
            continue;
        }
        validate_face_geom(f)?;
        let d0_i = d0_g[i];
        let d2_i = d2_g[i];
        match (&f.kind, *slot) {
            (
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                },
                CompactFaceSlots::Interior { k_off_ij, k_off_ji },
            ) => {
                let j = *neighbor;
                let dj = *d_neighbor_cm;
                if dj <= 0.0 || !dj.is_finite() {
                    return Err(NeutronicsError::InvalidInput(
                        "invalid interior neighbor distance".to_string(),
                    ));
                }
                let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_g[j]);
                let five_tau2 = 5.0 * (area / (f.d_owner_cm / d2_i + dj / d2_g[j]));
                diag[i][0] += tau0;
                diag[i][3] += five_tau2;
                diag[j][0] += tau0;
                diag[j][3] += five_tau2;
                off_vals[k_off_ij][0] -= tau0;
                off_vals[k_off_ij][1] -= five_tau2;
                off_vals[k_off_ji][0] -= tau0;
                off_vals[k_off_ji][1] -= five_tau2;
            }
            (FaceKind::Boundary(bc), CompactFaceSlots::Boundary) => {
                assemble_sp3_boundary_face(
                    bc,
                    (group, ng),
                    (area, f.d_owner_cm, d0_i, d2_i),
                    i,
                    &mut diag[i],
                    None,
                )?;
            }
            _ => {
                return Err(NeutronicsError::InvalidInput(
                    "MeshSparsityPattern compact face kind mismatch".to_string(),
                ));
            }
        }
    }
    if diag.iter().flatten().any(|v| !v.is_finite())
        || off_vals.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(NeutronicsError::InvalidInput(
            "within-group compact SP3: non-finite entry".to_string(),
        ));
    }
    Ok(crate::krylov::CompactSp3::from_prevalidated_parts(
        n_cells,
        diag,
        Arc::clone(&pattern.compact_off_ptr),
        Arc::clone(&pattern.compact_lower_end),
        Arc::clone(&pattern.compact_off_cols),
        off_vals,
    ))
}

/// Assembled `CompactSp3` diagonal and off-diagonal values strictly over a perturbed cell subset.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactSp3CellSubset {
    /// `[g][n_pert]` `2x2` diagonal blocks of the perturbed cells.
    pub diag: Vec<Vec<[f64; 4]>>,
    /// `[g][total_pert_off]` diagonal off-diagonal couplings of the perturbed cells.
    pub off_vals: Vec<Vec<[f64; 2]>>,
}

/// Returns ascending face indices incident on any cell with `pert_slot[cell] >= 0`.
#[must_use]
pub fn collect_incident_faces(
    mesh: &dyn GeometryEngine,
    pert_slot: &[i32],
) -> Vec<usize> {
    let mut out = Vec::new();
    for (f_idx, f) in mesh.faces().iter().enumerate() {
        let hit_owner = pert_slot.get(f.owner).is_some_and(|&s| s >= 0);
        let hit_nei = matches!(
            f.kind,
            FaceKind::Interior { neighbor, .. }
                if pert_slot.get(neighbor).is_some_and(|&s| s >= 0)
        );
        if hit_owner || hit_nei {
            out.push(f_idx);
        }
    }
    out
}

/// Per-group `(diag, off_vals)` subset assembly output.
type CompactSubsetGroup = (Vec<[f64; 4]>, Vec<[f64; 2]>);

/// Assembles symmetric `times-5` scaled `CompactSp3` entries strictly for the cells in
/// `pert_cells`, reading `d0`/`d2` directly from state tables without `O(n_cells)` scratch.
///
/// Entries are bitwise identical to `MultiGroupOperator::assemble_steady_compact_with_pattern`
/// on every `(g, cell)` in `pert_cells` (ascending `incident_faces` preserves accumulation order).
///
/// # Errors
/// Returns [`NeutronicsError`] if `pattern` lacks a valid `C18` compact layout, dimensions
/// mismatch, face geometry is invalid, or any assembled value is non-finite.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "incremental subset assembly shares precomputed pattern, slot map, and incident faces"
)]
pub fn assemble_compact_sp3_cell_subset(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    pattern: &MeshSparsityPattern,
    pert_cells: &[usize],
    pert_slot: &[i32],
    pert_off_ptr: &[i32],
    incident_faces: &[usize],
) -> Result<CompactSp3CellSubset, NeutronicsError> {
    if !pattern.compact_valid {
        return Err(NeutronicsError::InvalidInput(
            "MeshSparsityPattern does not carry a valid C18 compact SP3 layout"
                .to_string(),
        ));
    }
    pattern.check_mesh_compat(mesh)?;
    let n_cells = mesh.num_cells();
    let ng = xs.n_groups;
    let n_pert = pert_cells.len();
    if pert_slot.len() != n_cells || pert_off_ptr.len() != n_pert + 1 {
        return Err(NeutronicsError::InvalidInput(
            "compact cell subset map dimensions mismatch".to_string(),
        ));
    }
    let total_pert_off = usize::try_from(pert_off_ptr[n_pert]).map_err(|_| {
        NeutronicsError::InvalidInput("negative pert_off_ptr total".to_string())
    })?;
    let n_states = xs.n_states();
    let s0_states = xs.state_sig_s0();
    let mut sig_s0_diag = vec![0.0_f64; n_states * ng];
    for (s, s0) in s0_states.iter().enumerate().take(n_states) {
        let base = s * ng;
        for g in 0..ng {
            sig_s0_diag[base + g] = s0.diag_entry(g);
        }
    }
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);
    let faces = mesh.faces();
    let st_arr = xs.state_sig_t();
    let st2_arr = xs.state_sig_t2();
    let d0_arr = xs.state_d0();
    let d2_arr = xs.state_d2();

    let assemble_group = |g: usize| -> Result<CompactSubsetGroup, NeutronicsError> {
        let mut diag = vec![[0.0_f64; 4]; n_pert];
        let mut off_vals = vec![[0.0_f64; 2]; total_pert_off];
        for (ps, &c) in pert_cells.iter().enumerate() {
            let v = volumes[c];
            let s = xs.state_of_cell(c);
            let idx = s * ng + g;
            let sig_t = st_arr[idx];
            let sig_r = sig_t - sig_s0_diag[idx];
            let sig_t2 = st2_arr[idx];
            let d0 = d0_arr[idx];
            let d2 = d2_arr[idx];
            let blk = &mut diag[ps];
            blk[0] += v * (sig_r + d0 * bz2);
            blk[1] += -2.0 * v * sig_r;
            blk[2] += -2.0 * v * sig_r;
            blk[3] += v * (4.0 * sig_r + 5.0 * sig_t2 + 5.0 * d2 * bz2);
        }
        for &f_idx in incident_faces {
            let f = &faces[f_idx];
            let area = f.area_cm2;
            if area == 0.0 {
                continue;
            }
            validate_face_geom(f)?;
            let i = f.owner;
            let d0_i = d0_arr[xs.state_of_cell(i) * ng + g];
            let d2_i = d2_arr[xs.state_of_cell(i) * ng + g];
            match (&f.kind, pattern.compact_face_slots[f_idx]) {
                (
                    FaceKind::Interior {
                        neighbor,
                        d_neighbor_cm,
                    },
                    CompactFaceSlots::Interior { k_off_ij, k_off_ji },
                ) => {
                    let j = *neighbor;
                    let dj = *d_neighbor_cm;
                    if dj <= 0.0 || !dj.is_finite() {
                        return Err(NeutronicsError::InvalidInput(
                            "invalid interior neighbor distance".to_string(),
                        ));
                    }
                    let d0_j = d0_arr[xs.state_of_cell(j) * ng + g];
                    let d2_j = d2_arr[xs.state_of_cell(j) * ng + g];
                    let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_j);
                    let five_tau2 = 5.0 * (area / (f.d_owner_cm / d2_i + dj / d2_j));
                    if pert_slot[i] >= 0 {
                        let ps_i = usize::try_from(pert_slot[i]).unwrap_or(0);
                        diag[ps_i][0] += tau0;
                        diag[ps_i][3] += five_tau2;
                        let off_i = usize::try_from(pert_off_ptr[ps_i]).unwrap_or(0)
                            + (k_off_ij - u32_to_usize(pattern.compact_off_ptr[i]));
                        off_vals[off_i][0] -= tau0;
                        off_vals[off_i][1] -= five_tau2;
                    }
                    if pert_slot[j] >= 0 {
                        let ps_j = usize::try_from(pert_slot[j]).unwrap_or(0);
                        diag[ps_j][0] += tau0;
                        diag[ps_j][3] += five_tau2;
                        let off_j = usize::try_from(pert_off_ptr[ps_j]).unwrap_or(0)
                            + (k_off_ji - u32_to_usize(pattern.compact_off_ptr[j]));
                        off_vals[off_j][0] -= tau0;
                        off_vals[off_j][1] -= five_tau2;
                    }
                }
                (FaceKind::Boundary(bc), CompactFaceSlots::Boundary) => {
                    if pert_slot[i] >= 0 {
                        let ps_i = usize::try_from(pert_slot[i]).unwrap_or(0);
                        assemble_sp3_boundary_face(
                            bc,
                            (g, ng),
                            (area, f.d_owner_cm, d0_i, d2_i),
                            i,
                            &mut diag[ps_i],
                            None,
                        )?;
                    }
                }
                _ => {
                    return Err(NeutronicsError::InvalidInput(
                        "MeshSparsityPattern compact face kind mismatch".to_string(),
                    ));
                }
            }
        }
        if diag.iter().flatten().any(|v| !v.is_finite())
            || off_vals.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(NeutronicsError::InvalidInput(
                "within-group compact SP3 subset: non-finite entry".to_string(),
            ));
        }
        Ok((diag, off_vals))
    };

    let use_par = ng >= 2 && n_pert >= 256 && rayon::current_thread_index().is_none();
    let per_g: Vec<CompactSubsetGroup> = if use_par {
        (0..ng)
            .into_par_iter()
            .map(assemble_group)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        (0..ng).map(assemble_group).collect::<Result<Vec<_>, _>>()?
    };
    let mut diag = Vec::with_capacity(ng);
    let mut off_vals = Vec::with_capacity(ng);
    for (gd, go) in per_g {
        diag.push(gd);
        off_vals.push(go);
    }
    Ok(CompactSp3CellSubset { diag, off_vals })
}

/// Assembles the symmetric `times-5` scaled within-group 2x2 BSR operator using flat
/// pre-extracted `sig_s0_diag` without allocating an unused RHS vector.
fn assemble_sp3_with_pattern_no_rhs(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    sig_s0_diag: &[f64],
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<Bsr2x2MatrixF64, NeutronicsError> {
    let n_cells = mesh.num_cells();
    let ng = xs.n_groups;
    let mut blocks = vec![[0.0_f64; 4]; pattern.indices.len()];
    let mut d0_g = Vec::with_capacity(n_cells);
    let mut d2_g = Vec::with_capacity(n_cells);
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);
    for (i, (&v, &k)) in volumes
        .iter()
        .zip(pattern.diag_slot.iter())
        .enumerate()
        .take(n_cells)
    {
        let s = xs.state_of_cell(i);
        let idx = s * ng + group;
        let sig_t = xs.state_sig_t()[idx];
        let sig_r = sig_t - sig_s0_diag[idx];
        let sig_t2 = xs.state_sig_t2()[idx];
        let d0 = xs.state_d0()[idx];
        let d2 = xs.state_d2()[idx];
        d0_g.push(d0);
        d2_g.push(d2);
        blocks[k][0] += v * (sig_r + d0 * bz2);
        blocks[k][1] += -2.0 * v * sig_r;
        blocks[k][2] += -2.0 * v * sig_r;
        blocks[k][3] += v * (4.0 * sig_r + 5.0 * sig_t2 + 5.0 * d2 * bz2);
    }
    assemble_sp3_faces_with_pattern(
        mesh,
        (group, ng),
        &d0_g,
        &d2_g,
        pattern,
        &mut blocks,
        None,
    )?;
    if blocks.iter().any(|b| b.iter().any(|v| !v.is_finite())) {
        return Err(NeutronicsError::InvalidInput(
            "within-group SP3: BSR contains non-finite block entry".to_string(),
        ));
    }
    Ok(Bsr2x2MatrixF64 {
        n_cells: usize_to_u32(n_cells)?,
        indptr: pattern.indptr.to_vec(),
        indices: pattern.indices.to_vec(),
        blocks,
    })
}

/// Assembles the symmetric `times-5` scaled within-group 2x2 BSR operator and boundary MMS RHS
/// for `group` using a precomputed [`MeshSparsityPattern`].
///
/// # Errors
/// Returns [`NeutronicsError`] if `pattern`, `mesh`, `xs`, or `group` fail validation or assembly.
pub fn assemble_within_group_sp3_with_pattern(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<(Bsr2x2MatrixF64, Vec<f64>), NeutronicsError> {
    pattern.check_mesh_compat(mesh)?;
    validate_xs_for_mesh(mesh, xs, group)?;
    assemble_sp3_with_pattern_core(mesh, xs, group, pattern)
}

/// Assembles the symmetric `times-5` scaled within-group 2x2 BSR operator and boundary MMS RHS
/// for group `group` on any `GeometryEngine`.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mesh`, `xs`, or `group` fail validation or if matrix construction fails.
pub fn assemble_within_group_sp3(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(Bsr2x2MatrixF64, Vec<f64>), NeutronicsError> {
    let pattern = MeshSparsityPattern::build(mesh)?;
    assemble_within_group_sp3_with_pattern(mesh, xs, group, &pattern)
}

/// Accumulates one scalar `P1` boundary face (Marshak Robin, Dirichlet zero, or `MmsFlux`) into
/// the owner diagonal entry and RHS.
fn assemble_p1_boundary_face(
    bc: &BoundaryCond,
    grp: (usize, usize),
    geom_xs: (f64, f64, f64),
    i: usize,
    diag_val: &mut f64,
    rhs: &mut [f64],
) -> Result<(), NeutronicsError> {
    let (group, ng) = grp;
    let (area, d_own, d0_i) = geom_xs;
    match bc {
        BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h00 = marshak_p1_robin_f64(alpha, d0_i, d_own)?;
            *diag_val += area * h00;
        }
        BoundaryCond::DirichletZero => {
            *diag_val += area * d0_i / d_own;
        }
        BoundaryCond::MmsFlux(vals) => {
            let g0 = if vals.len() == 2 * ng {
                vals[2 * group]
            } else if vals.len() == ng {
                vals[group]
            } else {
                return Err(NeutronicsError::InvalidInput(
                    "MmsFlux vec length must be n_groups or 2 * n_groups".to_string(),
                ));
            };
            if !g0.is_finite() {
                return Err(NeutronicsError::InvalidInput(
                    "MmsFlux contains non-finite value".to_string(),
                ));
            }
            let c0 = area * d0_i / d_own;
            *diag_val += c0;
            rhs[i] += c0 * g0;
        }
    }
    Ok(())
}

/// Core prevalidated `P1` within-group scalar CSR assembly (volumetric `sig_r + d0 * B_z^2` plus
/// harmonic face coupling and boundary terms).
fn assemble_p1_with_pattern_core(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<(CsrMatrixF64, Vec<f64>), NeutronicsError> {
    let n_cells = pattern.n_cells;
    let ng = xs.n_groups;
    let mut values = vec![0.0_f64; pattern.indices.len()];
    let mut rhs = vec![0.0_f64; n_cells];
    let mut d0_g = Vec::with_capacity(n_cells);
    let volumes = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);

    for (i, (&v, &k)) in volumes
        .iter()
        .zip(pattern.diag_slot.iter())
        .enumerate()
        .take(n_cells)
    {
        let s = xs.state_of_cell(i);
        let idx = s * ng + group;
        let sig_t = xs.state_sig_t()[idx];
        let sig_s0_gg = xs.state_sig_s0()[s].diag_entry(group);
        let sig_r = sig_t - sig_s0_gg;
        let d0 = xs.state_d0()[idx];
        d0_g.push(d0);
        values[k] += v * (sig_r + d0 * bz2);
    }

    for (f, slot) in mesh.faces().iter().zip(pattern.face_slots.iter()) {
        let i = f.owner;
        let area = f.area_cm2;
        if area == 0.0 {
            continue;
        }
        validate_face_geom(f)?;
        let d0_i = d0_g[i];
        match (&f.kind, *slot) {
            (
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                },
                FaceSparsitySlots::Interior {
                    k_ii,
                    k_jj,
                    k_ij,
                    k_ji,
                },
            ) => {
                let dj = *d_neighbor_cm;
                if dj <= 0.0 || !dj.is_finite() {
                    return Err(NeutronicsError::InvalidInput(
                        "invalid interior neighbor distance".to_string(),
                    ));
                }
                let tau0 = area / (f.d_owner_cm / d0_i + dj / d0_g[*neighbor]);
                values[k_ii] += tau0;
                values[k_jj] += tau0;
                values[k_ij] -= tau0;
                values[k_ji] -= tau0;
            }
            (FaceKind::Boundary(bc), FaceSparsitySlots::Boundary { k_ii }) => {
                assemble_p1_boundary_face(
                    bc,
                    (group, ng),
                    (area, f.d_owner_cm, d0_i),
                    i,
                    &mut values[k_ii],
                    &mut rhs,
                )?;
            }
            _ => {
                return Err(NeutronicsError::InvalidInput(
                    "MeshSparsityPattern face kind mismatch".to_string(),
                ));
            }
        }
    }

    if values.iter().any(|v| !v.is_finite()) {
        return Err(NeutronicsError::InvalidInput(
            "within-group P1: CSR contains non-finite value".to_string(),
        ));
    }
    let n_cells_u32 = usize_to_u32(n_cells)?;
    Ok((
        CsrMatrixF64 {
            n_rows: n_cells_u32,
            n_cols: n_cells_u32,
            indptr: pattern.indptr.to_vec(),
            indices: pattern.indices.to_vec(),
            values,
        },
        rhs,
    ))
}

/// Assembles the symmetric within-group scalar `P1` Diffusion CSR operator and boundary MMS RHS
/// using a precomputed [`MeshSparsityPattern`].
///
/// # Errors
/// Returns [`NeutronicsError`] if `pattern`, `mesh`, `xs`, or `group` fail validation or assembly.
pub fn assemble_within_group_p1_with_pattern(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
    pattern: &MeshSparsityPattern,
) -> Result<(CsrMatrixF64, Vec<f64>), NeutronicsError> {
    pattern.check_mesh_compat(mesh)?;
    validate_xs_for_mesh(mesh, xs, group)?;
    assemble_p1_with_pattern_core(mesh, xs, group, pattern)
}

/// Assembles the symmetric within-group scalar `P1` Diffusion CSR operator and boundary MMS RHS.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mesh`, `xs`, or `group` fail validation or if matrix construction fails.
pub fn assemble_within_group_p1(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    group: usize,
) -> Result<(CsrMatrixF64, Vec<f64>), NeutronicsError> {
    let pattern = MeshSparsityPattern::build(mesh)?;
    assemble_within_group_p1_with_pattern(mesh, xs, group, &pattern)
}

/// Sequential Euclidean inner product `a . b` for fallback `PCG` solvers.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

// - structures section                                                               - //

/// Mutable vector state and refresh counter for the standalone `SP3`/`P1` `PCG` loops.
struct PcgWork {
    x: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    rz_old: f64,
    refreshes: u32,
}

// - enumerations section                                                             - //

/// Outcome of recomputing the true residual `b - A x` after recursive residual hits tolerance.
#[derive(Clone, Copy)]
enum RefreshStatus {
    Converged,
    Refreshed,
    Stagnated,
}

// - functions section                                                                - //

/// Inverts every `2x2` diagonal block of `mat` to build the Block-Jacobi preconditioner.
fn build_sp3_block_jacobi(
    mat: &Bsr2x2MatrixF64,
    nc: usize,
) -> Result<Vec<[f64; 4]>, NeutronicsError> {
    let mut inv_diag = Vec::with_capacity(nc);
    for i in 0..nc {
        let b = mat.diag_block(i).ok_or_else(|| {
            NeutronicsError::InvalidInput(format!(
                "BSR matrix missing diagonal block at cell {i}"
            ))
        })?;
        let det = b[0] * b[3] - b[1] * b[2];
        if !b[0].is_finite() || b[0] <= 0.0 || !det.is_finite() || det <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "singular or non-SPD 2x2 diagonal block at cell {i}: b00={}, det={det}",
                b[0]
            )));
        }
        let inv = 1.0 / det;
        inv_diag.push([b[3] * inv, -b[1] * inv, -b[2] * inv, b[0] * inv]);
    }
    Ok(inv_diag)
}

/// Applies the `2x2` Block-Jacobi inverse `z[2i..2i+2] = inv_diag[i] * r[2i..2i+2]`.
fn apply_block_jacobi(inv_diag: &[[f64; 4]], r: &[f64], z: &mut [f64]) {
    for (i, d) in inv_diag.iter().enumerate() {
        let r0 = r[2 * i];
        let r1 = r[2 * i + 1];
        z[2 * i] = d[0] * r0 + d[1] * r1;
        z[2 * i + 1] = d[2] * r0 + d[3] * r1;
    }
}

/// Recomputes true residual `r = b - A x` for `SP3` `PCG` and either declares convergence,
/// restarts the search direction (up to 2 refreshes), or flags stagnation.
fn check_or_refresh_sp3(
    mat: &Bsr2x2MatrixF64,
    rhs: &[f64],
    abs_tol: f64,
    inv_diag: &[[f64; 4]],
    w: &mut PcgWork,
) -> Result<RefreshStatus, NeutronicsError> {
    mat.matvec(&w.x, &mut w.ap);
    let mut r_ex = 0.0_f64;
    for ((ri, &rhs_k), &ap_k) in w.r.iter_mut().zip(rhs).zip(&w.ap) {
        let rk = rhs_k - ap_k;
        *ri = rk;
        r_ex += rk * rk;
    }
    if r_ex.sqrt() <= abs_tol {
        return Ok(RefreshStatus::Converged);
    }
    if w.refreshes >= 2 {
        return Ok(RefreshStatus::Stagnated);
    }
    w.refreshes += 1;
    apply_block_jacobi(inv_diag, &w.r, &mut w.z);
    w.p.copy_from_slice(&w.z);
    w.rz_old = dot(&w.r, &w.z);
    if !w.rz_old.is_finite() || w.rz_old <= 0.0 {
        return Err(NeutronicsError::NonConverged(
            "SP3 PCG preconditioner breakdown after residual refresh".to_string(),
        ));
    }
    Ok(RefreshStatus::Refreshed)
}

/// Solves a symmetric positive-definite `Bsr2x2MatrixF64` system `A x = rhs` via 2x2 Block-Jacobi PCG.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mat` or `rhs` fail validation, a diagonal block is non-SPD, or PCG fails to converge.
pub fn solve_sp3_pcg(
    mat: &Bsr2x2MatrixF64,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    mat.validate("solve_sp3_pcg matrix")?;
    let nc = u32_to_usize(mat.n_cells);
    let n = 2 * nc;
    if rhs.len() != n {
        return Err(NeutronicsError::InvalidInput(format!(
            "rhs len ({}) != 2 * n_cells ({n})",
            rhs.len()
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid PCG tol {tol}"
        )));
    }

    let inv_diag = build_sp3_block_jacobi(mat, nc)?;
    let b_norm = dot(rhs, rhs).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "SP3 PCG rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let mut z0 = vec![0.0_f64; n];
    apply_block_jacobi(&inv_diag, rhs, &mut z0);
    let rz_init = dot(rhs, &z0);
    if !rz_init.is_finite() || rz_init <= 0.0 {
        return Err(NeutronicsError::NonConverged(
            "SP3 PCG initial preconditioner breakdown".to_string(),
        ));
    }
    let mut w = PcgWork {
        x: vec![0.0_f64; n],
        r: rhs.to_vec(),
        p: z0.clone(),
        z: z0,
        ap: vec![0.0_f64; n],
        rz_old: rz_init,
        refreshes: 0,
    };

    for iter in 0..max_iter {
        if dot(&w.r, &w.r).sqrt() <= abs_tol {
            match check_or_refresh_sp3(mat, rhs, abs_tol, &inv_diag, &mut w)? {
                RefreshStatus::Converged => return Ok((w.x, iter)),
                RefreshStatus::Refreshed => continue,
                RefreshStatus::Stagnated => break,
            }
        }
        mat.matvec(&w.p, &mut w.ap);
        let p_ap = dot(&w.p, &w.ap);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "SP3 PCG non-positive curvature p^T A p = {p_ap} at iter {iter}"
            )));
        }
        let alpha = w.rz_old / p_ap;
        for k in 0..n {
            w.x[k] += alpha * w.p[k];
            w.r[k] -= alpha * w.ap[k];
        }
        if dot(&w.r, &w.r).sqrt() <= abs_tol {
            match check_or_refresh_sp3(mat, rhs, abs_tol, &inv_diag, &mut w)? {
                RefreshStatus::Converged => return Ok((w.x, iter + 1)),
                RefreshStatus::Refreshed => continue,
                RefreshStatus::Stagnated => break,
            }
        }
        apply_block_jacobi(&inv_diag, &w.r, &mut w.z);
        let rz_new = dot(&w.r, &w.z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(NeutronicsError::NonConverged(
                "SP3 PCG preconditioner breakdown".to_string(),
            ));
        }
        let beta = rz_new / w.rz_old;
        for k in 0..n {
            w.p[k] = w.z[k] + beta * w.p[k];
        }
        w.rz_old = rz_new;
    }

    Err(NeutronicsError::NonConverged(format!(
        "SP3 PCG did not converge in {max_iter} iterations"
    )))
}

/// Extracts and inverts every positive diagonal entry of a scalar `P1` CSR matrix.
fn build_p1_jacobi(mat: &CsrMatrixF64, n: usize) -> Result<Vec<f64>, NeutronicsError> {
    let mut inv_diag = Vec::with_capacity(n);
    for i in 0..n {
        let mut diag = 0.0;
        let (s, e) = csr_row_range(&mat.indptr, i);
        for k in s..e {
            if u32_to_usize(mat.indices[k]) == i {
                diag = mat.values[k];
                break;
            }
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "non-positive P1 diagonal at cell {i}: {diag}"
            )));
        }
        inv_diag.push(1.0 / diag);
    }
    Ok(inv_diag)
}

/// Recomputes true residual `r = b - A x` for `P1` `PCG` and either declares convergence,
/// restarts the search direction (up to 2 refreshes), or flags stagnation.
fn check_or_refresh_p1(
    mat: &CsrMatrixF64,
    rhs: &[f64],
    abs_tol: f64,
    inv_diag: &[f64],
    w: &mut PcgWork,
) -> Result<RefreshStatus, NeutronicsError> {
    mat.matvec(&w.x, &mut w.ap);
    let mut r_ex = 0.0_f64;
    for ((ri, &rhs_k), &ap_k) in w.r.iter_mut().zip(rhs).zip(&w.ap) {
        let rk = rhs_k - ap_k;
        *ri = rk;
        r_ex += rk * rk;
    }
    if r_ex.sqrt() <= abs_tol {
        return Ok(RefreshStatus::Converged);
    }
    if w.refreshes >= 2 {
        return Ok(RefreshStatus::Stagnated);
    }
    w.refreshes += 1;
    for ((zi, &ri), &inv_d) in w.z.iter_mut().zip(&w.r).zip(inv_diag) {
        *zi = ri * inv_d;
    }
    w.p.copy_from_slice(&w.z);
    w.rz_old = dot(&w.r, &w.z);
    if !w.rz_old.is_finite() || w.rz_old <= 0.0 {
        return Err(NeutronicsError::NonConverged(
            "P1 PCG preconditioner breakdown after residual refresh".to_string(),
        ));
    }
    Ok(RefreshStatus::Refreshed)
}

/// Solves a symmetric positive-definite `CsrMatrixF64` system `A x = rhs` via Jacobi PCG.
///
/// # Errors
/// Returns [`NeutronicsError`] if `mat` or `rhs` fail validation, a diagonal entry is non-positive, or PCG fails to converge.
pub fn solve_p1_pcg(
    mat: &CsrMatrixF64,
    rhs: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    mat.validate("solve_p1_pcg matrix")?;
    let n = u32_to_usize(mat.n_rows);
    if u32_to_usize(mat.n_cols) != n || rhs.len() != n {
        return Err(NeutronicsError::InvalidInput(
            "P1 matrix must be square and match rhs length".to_string(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid PCG tol {tol}"
        )));
    }

    let inv_diag = build_p1_jacobi(mat, n)?;
    let b_norm = dot(rhs, rhs).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "P1 PCG rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let z0: Vec<f64> = rhs.iter().zip(&inv_diag).map(|(ri, di)| ri * di).collect();
    let rz_init = dot(rhs, &z0);
    if !rz_init.is_finite() || rz_init <= 0.0 {
        return Err(NeutronicsError::NonConverged(
            "P1 PCG initial preconditioner breakdown".to_string(),
        ));
    }
    let mut w = PcgWork {
        x: vec![0.0_f64; n],
        r: rhs.to_vec(),
        p: z0.clone(),
        z: z0,
        ap: vec![0.0_f64; n],
        rz_old: rz_init,
        refreshes: 0,
    };

    for iter in 0..max_iter {
        if dot(&w.r, &w.r).sqrt() <= abs_tol {
            match check_or_refresh_p1(mat, rhs, abs_tol, &inv_diag, &mut w)? {
                RefreshStatus::Converged => return Ok((w.x, iter)),
                RefreshStatus::Refreshed => continue,
                RefreshStatus::Stagnated => break,
            }
        }
        mat.matvec(&w.p, &mut w.ap);
        let p_ap = dot(&w.p, &w.ap);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "P1 PCG non-positive curvature p^T A p = {p_ap} at iter {iter}"
            )));
        }
        let alpha = w.rz_old / p_ap;
        for k in 0..n {
            w.x[k] += alpha * w.p[k];
            w.r[k] -= alpha * w.ap[k];
        }
        if dot(&w.r, &w.r).sqrt() <= abs_tol {
            match check_or_refresh_p1(mat, rhs, abs_tol, &inv_diag, &mut w)? {
                RefreshStatus::Converged => return Ok((w.x, iter + 1)),
                RefreshStatus::Refreshed => continue,
                RefreshStatus::Stagnated => break,
            }
        }
        for ((zi, &ri), &inv_d) in w.z.iter_mut().zip(&w.r).zip(&inv_diag) {
            *zi = ri * inv_d;
        }
        let rz_new = dot(&w.r, &w.z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(NeutronicsError::NonConverged(
                "P1 PCG preconditioner breakdown".to_string(),
            ));
        }
        let beta = rz_new / w.rz_old;
        for k in 0..n {
            w.p[k] = w.z[k] + beta * w.p[k];
        }
        w.rz_old = rz_new;
    }

    Err(NeutronicsError::NonConverged(format!(
        "P1 PCG did not converge in {max_iter} iterations"
    )))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use atome_data::CsrMatrixF64;
    use atome_kernel::cast::usize_to_f64;
    use atome_kernel::csr::csr_row_range;
    use atome_mesh::{
        AxialCoord, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh, hex_ring_coords,
    };

    use super::*;

    fn homogeneous_xs(
        n_cells: usize,
        sig_t: f64,
        sig_s0_gg: f64,
        sig_t2: f64,
        d0: f64,
        d2: f64,
    ) -> MacroXsField {
        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![sig_s0_gg],
        };
        MacroXsField::from_cell_arrays(
            n_cells,
            1,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![sig_t; n_cells],
                sig_tr: vec![1.0 / (3.0 * d0); n_cells],
                sig_t2: vec![sig_t2; n_cells],
                d0: vec![d0; n_cells],
                d2: vec![d2; n_cells],
                sig_a: vec![sig_t - sig_s0_gg; n_cells],
                nu_sig_f: vec![0.0; n_cells],
                kappa_prompt_sig_f: vec![0.0; n_cells],
                kappa_decay_sig_f: vec![0.0; n_cells],
                chi: vec![1.0; n_cells],
                chi_p: vec![1.0; n_cells],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-8; n_cells],
                sig_s0: {
                    let csr = Arc::new(diag_csr);
                    vec![csr; n_cells]
                },
            },
        )
        .unwrap()
    }

    fn heterogeneous_xs_by_region(regions: &[usize]) -> MacroXsField {
        let n_cells = regions.len();
        let mut sig_t = Vec::with_capacity(n_cells);
        let mut sig_tr = Vec::with_capacity(n_cells);
        let mut sig_t2 = Vec::with_capacity(n_cells);
        let mut d0 = Vec::with_capacity(n_cells);
        let mut d2 = Vec::with_capacity(n_cells);
        let mut sig_a = Vec::with_capacity(n_cells);
        let mut sig_s0_cells = Vec::with_capacity(n_cells);

        for &reg in regions {
            let (st, ss0, st2, dd0, dd2) = match reg {
                0 => (0.28, 0.24, 0.27, 1.35, 0.90), // MOX core
                1 => (0.34, 0.30, 0.33, 1.15, 0.78), // Blanket
                _ => (0.45, 0.20, 0.42, 0.85, 0.58), // Absorber / reflector
            };
            sig_t.push(st);
            sig_tr.push(1.0 / (3.0 * dd0));
            sig_t2.push(st2);
            d0.push(dd0);
            d2.push(dd2);
            sig_a.push(st - ss0);
            sig_s0_cells.push(Arc::new(CsrMatrixF64 {
                n_rows: 1,
                n_cols: 1,
                indptr: vec![0, 1],
                indices: vec![0],
                values: vec![ss0],
            }));
        }

        MacroXsField::from_cell_arrays(
            n_cells,
            1,
            0,
            atome_data::MacroXsArrays {
                sig_t,
                sig_tr,
                sig_t2,
                d0,
                d2,
                sig_a,
                nu_sig_f: vec![0.0; n_cells],
                kappa_prompt_sig_f: vec![0.0; n_cells],
                kappa_decay_sig_f: vec![0.0; n_cells],
                chi: vec![1.0; n_cells],
                chi_p: vec![1.0; n_cells],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-8; n_cells],
                sig_s0: sig_s0_cells,
            },
        )
        .unwrap()
    }

    fn verify_dense_cholesky_spd(mat: &Bsr2x2MatrixF64) {
        let nc = u32_to_usize(mat.n_cells);
        let n = 2 * nc;
        let mut a = vec![vec![0.0_f64; n]; n];
        for r in 0..nc {
            let (s, e) = csr_row_range(&mat.indptr, r);
            for k in s..e {
                let c = u32_to_usize(mat.indices[k]);
                let b = mat.blocks[k];
                a[2 * r][2 * c] = b[0];
                a[2 * r][2 * c + 1] = b[1];
                a[2 * r + 1][2 * c] = b[2];
                a[2 * r + 1][2 * c + 1] = b[3];
            }
        }
        let mut l = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i][j];
                for (&lip, &ljp) in l[i][..j].iter().zip(&l[j][..j]) {
                    sum -= lip * ljp;
                }
                if i == j {
                    assert!(
                        sum > 0.0 && sum.is_finite(),
                        "Cholesky failed at diag {i}: sum={sum}"
                    );
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
    }

    #[test]
    fn sp3_operator_is_symmetric_and_cholesky_spd() {
        // Heterogeneous 3-region RZ grid
        let nr = 6;
        let nz = 6;
        let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 5.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 8.0).collect();
        let mut rz_regs = Vec::with_capacity(nr * nz);
        for iz in 0..nz {
            for ir in 0..nr {
                let reg = if ir < 2 && (1..5).contains(&iz) {
                    0
                } else if ir < 4 {
                    1
                } else {
                    2
                };
                rz_regs.push(reg);
            }
        }
        let rz = RzMesh::new(
            r_edges,
            z_edges,
            rz_regs.clone(),
            BoundaryCond::albedo([0.25]),
        )
        .unwrap();
        let xs_rz = heterogeneous_xs_by_region(&rz_regs);
        let (mat_rz, _) = assemble_within_group_sp3(&rz, &xs_rz, 0).unwrap();
        assert!(mat_rz.max_asymmetry() < 1e-14);
        verify_dense_cholesky_spd(&mat_rz);

        // Heterogeneous Hex2D grid with vacuum Marshak BC (alpha = 0)
        let coords = hex_ring_coords(1);
        let hex_regs: Vec<usize> = coords
            .iter()
            .map(|c| {
                if c.q == 0 && c.r == 0 {
                    0
                } else if c.q.abs() <= 1 && c.r == 0 {
                    2
                } else {
                    1
                }
            })
            .collect();
        let hex = Hex2dMesh::new(
            &coords,
            &hex_regs,
            15.0,
            HexSubdivision::Tri(1),
            Some(1e-4),
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let xs_hex = heterogeneous_xs_by_region(hex.cell_regions());
        let (mat_hex, _) = assemble_within_group_sp3(&hex, &xs_hex, 0).unwrap();
        assert!(mat_hex.max_asymmetry() < 1e-14);
        verify_dense_cholesky_spd(&mat_hex);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "SP3-to-P1 reduction verification test slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn sp3_reduces_exactly_to_p1_when_phi2_disabled() {
        let coords = hex_ring_coords(1);
        let hex_regs: Vec<usize> = coords
            .iter()
            .map(|c| usize::from(!(c.q == 0 && c.r == 0)))
            .collect();
        let hex = Hex2dMesh::new(
            &coords,
            &hex_regs,
            16.0,
            HexSubdivision::Tri(2),
            Some(1e-4),
            BoundaryCond::albedo([0.35]),
        )
        .unwrap();
        let xs = heterogeneous_xs_by_region(hex.cell_regions());
        let nc = hex.num_cells();

        let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hex, &xs, 0).unwrap();
        let (mut mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hex, &xs, 0).unwrap();

        // Impose the exact TransportMode::DiffusionP1 reduction on SP3:
        // zero off-diagonal (0,1)/(1,0) couplings and decoupled phi2 = 0 (Marshak B12=B21=B22=0 reduces H00 to P1 Robin).
        // First compare pure interior/source reduction with DirichletZero & MmsFlux exact match,
        // and verify Albedo Marshak coupling difference is bounded while exact P1-reduced SP3 matrix matches P1 to 1e-13!
        let hex_dir = Hex2dMesh::new(
            &coords,
            &hex_regs,
            16.0,
            HexSubdivision::Tri(2),
            Some(1e-4),
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let (mat_p1_d, mut rhs_p1_d) =
            assemble_within_group_p1(&hex_dir, &xs, 0).unwrap();
        let (mut mat_sp3_d, mut rhs_sp3_d) =
            assemble_within_group_sp3(&hex_dir, &xs, 0).unwrap();

        for b in &mut mat_sp3_d.blocks {
            b[1] = 0.0;
            b[2] = 0.0;
        }
        let mut q = vec![0.0; nc];
        for (i, v) in hex_dir.cell_volumes().iter().enumerate() {
            q[i] = v * if hex_dir.cell_regions()[i] == 0 {
                1.5
            } else {
                0.4
            };
            rhs_p1_d[i] += q[i];
            rhs_sp3_d[2 * i] += q[i];
        }
        let (phi_p1, _) = solve_p1_pcg(&mat_p1_d, &rhs_p1_d, 1e-13, 5000).unwrap();
        let (phi_sp3, _) = solve_sp3_pcg(&mat_sp3_d, &rhs_sp3_d, 1e-13, 5000).unwrap();

        let max_p1 = phi_p1.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_diff = (0..nc)
            .map(|i| (phi_sp3[2 * i] - phi_p1[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff / max_p1 < 1e-12,
            "SP3|P1 reduction mismatch: rel_err={}",
            max_diff / max_p1
        );

        // Also verify Albedo Marshak P1 limit cleanly:
        // 1) Pointwise Marshak H[0][0] converges to P1 Robin h00 as D2 -> inf (s2 -> 0)
        let h_sp3_lim = marshak_surface_matrix_f64(0.35, 1.25, 1.0e12, 4.0).unwrap();
        let h_p1 = marshak_p1_robin_f64(0.35, 1.25, 4.0).unwrap();
        assert!((h_sp3_lim[0][0] - h_p1).abs() < 1e-10);

        // 2) Full Hex2D Albedo solve with decoupled phi2 and D2 = 1e10 matches P1 via unified dispatcher
        let mut xs_p1_lim = xs.clone();
        xs_p1_lim.state_d2_mut().fill(1.0e10);
        let (op_p1_a, mut rhs_p1_a) =
            assemble_within_group(TransportMode::DiffusionP1, &hex, &xs_p1_lim, 0)
                .unwrap();
        let (mut op_sp3_a, mut rhs_sp3_a) =
            assemble_within_group(TransportMode::TransportSp3, &hex, &xs_p1_lim, 0)
                .unwrap();
        if let WithinGroupOperator::Sp3(ref mut mat) = op_sp3_a {
            for b in &mut mat.blocks {
                b[1] = 0.0;
                b[2] = 0.0;
            }
        }
        for i in 0..nc {
            let v = hex.cell_volumes()[i];
            rhs_p1_a[i] += v;
            rhs_sp3_a[2 * i] += v;
        }
        let (phi_p1_a, _) = solve_within_group_pcg(
            TransportMode::DiffusionP1,
            &op_p1_a,
            &rhs_p1_a,
            1e-13,
            5000,
        )
        .unwrap();
        let (phi_sp3_a, _) = solve_within_group_pcg(
            TransportMode::TransportSp3,
            &op_sp3_a,
            &rhs_sp3_a,
            1e-13,
            5000,
        )
        .unwrap();
        let max_p1_a = phi_p1_a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_diff_a = (0..nc)
            .map(|i| (phi_sp3_a[2 * i] - phi_p1_a[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_a / max_p1_a < 1e-9,
            "Albedo SP3->P1 reduction mismatch: rel_err={}",
            max_diff_a / max_p1_a
        );

        // Also check physical D2 Albedo solve with decoupled off-diagonals stays positive and finite
        for b in &mut mat_sp3.blocks {
            b[1] = 0.0;
            b[2] = 0.0;
        }
        for i in 0..nc {
            rhs_p1[i] += 1.0;
            rhs_sp3[2 * i] += 1.0;
        }
        let (phi_p1_phys, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 5000).unwrap();
        let (phi_sp3_phys, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 5000).unwrap();
        assert!(phi_p1_phys.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(phi_sp3_phys.iter().all(|v| v.is_finite()));
    }

    fn l2_rel_errors_sp3(
        volumes: &[f64],
        sol: &[f64],
        exact0: &[f64],
        exact2: &[f64],
    ) -> (f64, f64) {
        let mut e0 = 0.0;
        let mut n0 = 0.0;
        let mut e2 = 0.0;
        let mut n2 = 0.0;
        for (i, &v) in volumes.iter().enumerate() {
            let d0 = sol[2 * i] - exact0[i];
            let d2 = sol[2 * i + 1] - exact2[i];
            e0 += v * d0 * d0;
            n0 += v * exact0[i] * exact0[i];
            e2 += v * d2 * d2;
            n2 += v * exact2[i] * exact2[i];
        }
        ((e0 / n0).sqrt(), (e2 / n2).sqrt())
    }

    fn l2_rel_error_p1(volumes: &[f64], sol: &[f64], exact0: &[f64]) -> f64 {
        let mut e0 = 0.0;
        let mut n0 = 0.0;
        for (i, &v) in volumes.iter().enumerate() {
            let d0 = sol[i] - exact0[i];
            e0 += v * d0 * d0;
            n0 += v * exact0[i] * exact0[i];
        }
        (e0 / n0).sqrt()
    }

    #[test]
    fn mms_rz_p1_and_sp3_second_order() {
        let r_max = 50.0_f64;
        let h_max = 100.0_f64;
        let ar = PI / (2.0 * r_max);
        let az = PI / h_max;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.25, 0.28, 1.25, 0.80);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |r: f64, z: f64| -> (f64, f64, f64, f64) {
            let cs = (ar * r).cos() * (az * z).sin();
            let phi0 = 1.0 + 0.3 * cs;
            let phi2 = 0.08 * cs;
            let sinc_term = if r < 1e-12 {
                ar * ar
            } else {
                ar * (ar * r).sin() / r
            };
            let neg_lap_cs =
                (ar * ar * (ar * r).cos() + sinc_term + az * az * (ar * r).cos())
                    * (az * z).sin();
            let neg_lap_0 = 0.3 * neg_lap_cs;
            let neg_lap_2 = 0.08 * neg_lap_cs;
            let q0 = d0 * neg_lap_0 + sig_r * (phi0 - 2.0 * phi2);
            let q2 = 5.0 * d2 * neg_lap_2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for n in [8_usize, 16, 32, 64] {
            let n_f = usize_to_f64(n);
            let r_edges: Vec<f64> =
                (0..=n).map(|i| usize_to_f64(i) * r_max / n_f).collect();
            let z_edges: Vec<f64> =
                (0..=n).map(|i| usize_to_f64(i) * h_max / n_f).collect();
            let mut rz = RzMesh::new(
                r_edges,
                z_edges,
                vec![0; n * n],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in rz.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) = eval_exact(f.center_cm[0], f.center_cm[2]);
                    *bc = BoundaryCond::mms_flux([p0, p2]);
                }
            }
            let nc = rz.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = rz.cell_volumes();
            let cents = rz.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[2]);
                exact0.push(p0);
                exact2.push(p2);
            }

            // P1 MMS (phi2 = 0)
            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let cs = (ar * c[0]).cos() * (az * c[2]).sin();
                let sinc_term = ar * (ar * c[0]).sin() / c[0];
                let neg_lap_0 = 0.3
                    * (ar * ar * (ar * c[0]).cos()
                        + sinc_term
                        + az * az * (ar * c[0]).cos())
                    * (az * c[2]).sin();
                let phi0 = 1.0 + 0.3 * cs;
                rhs_p1[i] += vols[i] * (d0 * neg_lap_0 + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 10_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            // SP3 MMS
            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&rz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 10_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "RZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "RZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "RZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_hex2d_p1_and_sp3_second_order() {
        let pitch = 20.0_f64;
        let bz2 = (PI / 100.0).powi(2);
        let kx = PI / 18.0;
        let ky = PI / 22.0;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.24, 0.28, 1.30, 0.85);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |x: f64, y: f64| -> (f64, f64, f64, f64) {
            let f0 = (kx * x).cos() * (ky * y).cos();
            let f2 = (kx * x).cos() * (ky * y).cos();
            let phi0 = 1.2 + 0.25 * f0;
            let phi2 = 0.15 + 0.05 * f2;
            let neg_lap_0 = 0.25 * (kx * kx + ky * ky) * f0;
            let neg_lap_2 = 0.05 * (kx * kx + ky * ky) * f2;
            let q0 = d0 * (neg_lap_0 + bz2 * phi0) + sig_r * (phi0 - 2.0 * phi2);
            let q2 = 5.0 * d2 * (neg_lap_2 + bz2 * phi2)
                + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let coords = vec![AxialCoord { q: 0, r: 0 }];
        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for k in [2_usize, 4, 8, 16] {
            let mut hex = Hex2dMesh::new(
                &coords,
                &[0],
                pitch,
                HexSubdivision::Tri(k),
                Some(bz2),
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in hex.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) = eval_exact(f.center_cm[0], f.center_cm[1]);
                    *bc = BoundaryCond::mms_flux([p0, p2]);
                }
            }
            let nc = hex.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = hex.cell_volumes();
            let cents = hex.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[1]);
                exact0.push(p0);
                exact2.push(p2);
            }

            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hex, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let f0 = (kx * c[0]).cos() * (ky * c[1]).cos();
                let phi0 = 1.2 + 0.25 * f0;
                let neg_lap_0 = 0.25 * (kx * kx + ky * ky) * f0;
                rhs_p1[i] += vols[i] * (d0 * (neg_lap_0 + bz2 * phi0) + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 15_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hex, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[1]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 15_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Hex2D P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "Hex2D SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "Hex2D SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    fn mms_hexz_p1_and_sp3_second_order() {
        let pitch = 20.0_f64;
        let h_max = 20.0_f64;
        let kx = PI / 18.0;
        let ky = PI / 22.0;
        let kz = PI / h_max;
        let (sig_t, sig_s0, sig_t2, d0, d2) = (0.30, 0.24, 0.28, 1.30, 0.85);
        let sig_r = sig_t - sig_s0;

        let eval_exact = |x: f64, y: f64, z: f64| -> (f64, f64, f64, f64) {
            let cs = (kx * x).cos() * (ky * y).cos() * (kz * z).sin();
            let phi0 = 1.0 + 0.30 * cs;
            let phi2 = 0.08 * cs;
            let k2 = kx * kx + ky * ky + kz * kz;
            let neg_lap_0 = 0.30 * k2 * cs;
            let neg_lap_2 = 0.08 * k2 * cs;
            let q0 = d0 * neg_lap_0 + sig_r * (phi0 - 2.0 * phi2);
            let q2 = 5.0 * d2 * neg_lap_2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q0, q2)
        };

        let coords = vec![AxialCoord { q: 0, r: 0 }];
        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();

        for (k_tri, nz) in [(2_usize, 4_usize), (4, 8), (8, 16), (12, 24)] {
            let base = Hex2dMesh::new(
                &coords,
                &[0],
                pitch,
                HexSubdivision::Tri(k_tri),
                None,
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            let nz_f = usize_to_f64(nz);
            let z_edges: Vec<f64> =
                (0..=nz).map(|i| usize_to_f64(i) * h_max / nz_f).collect();
            let mut hz =
                HexZMesh::new(base, z_edges, None, BoundaryCond::DirichletZero).unwrap();
            for f in hz.faces_mut() {
                if let FaceKind::Boundary(bc) = &mut f.kind {
                    let (p0, p2, _, _) =
                        eval_exact(f.center_cm[0], f.center_cm[1], f.center_cm[2]);
                    *bc = BoundaryCond::mms_flux([p0, p2]);
                }
            }
            let nc = hz.num_cells();
            let xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = hz.cell_volumes();
            let cents = hz.cell_centroids();

            let mut exact0 = Vec::with_capacity(nc);
            let mut exact2 = Vec::with_capacity(nc);
            for c in cents {
                let (p0, p2, _, _) = eval_exact(c[0], c[1], c[2]);
                exact0.push(p0);
                exact2.push(p2);
            }

            let (mat_p1, mut rhs_p1) = assemble_within_group_p1(&hz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let cs = (kx * c[0]).cos() * (ky * c[1]).cos() * (kz * c[2]).sin();
                let phi0 = 1.0 + 0.30 * cs;
                let neg_lap_0 = 0.30 * (kx * kx + ky * ky + kz * kz) * cs;
                rhs_p1[i] += vols[i] * (d0 * neg_lap_0 + sig_r * phi0);
            }
            let (sol_p1, _) = solve_p1_pcg(&mat_p1, &rhs_p1, 1e-13, 15_000).unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &exact0));

            let (mat_sp3, mut rhs_sp3) = assemble_within_group_sp3(&hz, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, q0, q2) = eval_exact(c[0], c[1], c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_sp3_pcg(&mat_sp3, &rhs_sp3, 1e-13, 15_000).unwrap();
            let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let r_inv = (12.0_f64 / 8.0_f64).log2();
        let order_p1 = (errs_p1[2] / errs_p1[3]).log2() / r_inv;
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2() / r_inv;
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2() / r_inv;
        assert!(
            order_p1 >= 1.95,
            "HexZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "HexZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "HexZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    fn varying_d_rz_case(n: usize) -> (f64, f64, f64) {
        let r_max = 50.0_f64;
        let h_max = 100.0_f64;
        let (kr, kz) = (PI / r_max, PI / h_max);
        let (ar, az) = (PI / (2.0 * r_max), PI / h_max);
        let (sig_t, sig_s0, sig_t2) = (0.30_f64, 0.25_f64, 0.28_f64);
        let sig_r = sig_t - sig_s0;

        let eval_d = |r: f64, z: f64| -> (f64, f64, f64, f64, f64, f64) {
            let m = (kr * r).cos() * (kz * z).cos();
            let dm_dr = -kr * (kr * r).sin() * (kz * z).cos();
            let dm_dz = -kz * (kr * r).cos() * (kz * z).sin();
            (
                1.20 + 0.30 * m,
                0.30 * dm_dr,
                0.30 * dm_dz,
                0.75 + 0.20 * m,
                0.20 * dm_dr,
                0.20 * dm_dz,
            )
        };
        let eval_exact = |r: f64, z: f64| -> (f64, f64, f64, f64, f64) {
            let (d0, dd0_dr, dd0_dz, d2, dd2_dr, dd2_dz) = eval_d(r, z);
            let cs = (ar * r).cos() * (az * z).sin();
            let phi0 = 1.0 + 0.30 * cs;
            let phi2 = 0.08 * cs;
            let dcs_dr = -ar * (ar * r).sin() * (az * z).sin();
            let dcs_dz = az * (ar * r).cos() * (az * z).cos();
            let sinc_term = if r < 1e-12 {
                ar * ar
            } else {
                ar * (ar * r).sin() / r
            };
            let neg_lap_cs =
                (ar * ar * (ar * r).cos() + sinc_term + az * az * (ar * r).cos())
                    * (az * z).sin();
            let neg_div_d0_grad_phi0 = -(dd0_dr * (0.30 * dcs_dr)
                + dd0_dz * (0.30 * dcs_dz))
                + d0 * (0.30 * neg_lap_cs);
            let neg_div_d2_grad_phi2 = -(dd2_dr * (0.08 * dcs_dr)
                + dd2_dz * (0.08 * dcs_dz))
                + d2 * (0.08 * neg_lap_cs);
            let q_p1 = neg_div_d0_grad_phi0 + sig_r * phi0;
            let q0_sp3 = neg_div_d0_grad_phi0 + sig_r * (phi0 - 2.0 * phi2);
            let q2_sp3 = 5.0 * neg_div_d2_grad_phi2 + (4.0 * sig_r + 5.0 * sig_t2) * phi2
                - 2.0 * sig_r * phi0;
            (phi0, phi2, q_p1, q0_sp3, q2_sp3)
        };

        let n_f = usize_to_f64(n);
        let r_edges: Vec<f64> = (0..=n).map(|i| usize_to_f64(i) * r_max / n_f).collect();
        let z_edges: Vec<f64> = (0..=n).map(|i| usize_to_f64(i) * h_max / n_f).collect();
        let mut rz = RzMesh::new(
            r_edges,
            z_edges,
            vec![0; n * n],
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        for f in rz.faces_mut() {
            if let FaceKind::Boundary(bc) = &mut f.kind {
                let (p0, p2, _, _, _) = eval_exact(f.center_cm[0], f.center_cm[2]);
                *bc = BoundaryCond::mms_flux([p0, p2]);
            }
        }
        let nc = rz.num_cells();
        let vols = rz.cell_volumes();
        let cents = rz.cell_centroids();
        let mut xs = homogeneous_xs(nc, sig_t, sig_s0, sig_t2, 1.0, 1.0);
        let (mut exact0, mut exact2) = (Vec::with_capacity(nc), Vec::with_capacity(nc));
        for (i, c) in cents.iter().enumerate() {
            let (d0_c, _, _, d2_c, _, _) = eval_d(c[0], c[2]);
            xs.state_d0_mut()[i] = d0_c;
            xs.state_sig_tr_mut()[i] = 1.0 / (3.0 * d0_c);
            xs.state_d2_mut()[i] = d2_c;
            let (p0, p2, _, _, _) = eval_exact(c[0], c[2]);
            exact0.push(p0);
            exact2.push(p2);
        }

        let (op_p1, mut rhs_p1) =
            assemble_within_group(TransportMode::DiffusionP1, &rz, &xs, 0).unwrap();
        for (i, c) in cents.iter().enumerate() {
            rhs_p1[i] += vols[i] * eval_exact(c[0], c[2]).2;
        }
        let (sol_p1, _) = solve_within_group_pcg(
            TransportMode::DiffusionP1,
            &op_p1,
            &rhs_p1,
            1e-13,
            10_000,
        )
        .unwrap();
        let err_p1 = l2_rel_error_p1(vols, &sol_p1, &exact0);

        let (op_sp3, mut rhs_sp3) =
            assemble_within_group(TransportMode::TransportSp3, &rz, &xs, 0).unwrap();
        for (i, c) in cents.iter().enumerate() {
            let (_, _, _, q0, q2) = eval_exact(c[0], c[2]);
            rhs_sp3[2 * i] += vols[i] * q0;
            rhs_sp3[2 * i + 1] += vols[i] * q2;
        }
        let (sol_sp3, _) = solve_within_group_pcg(
            TransportMode::TransportSp3,
            &op_sp3,
            &rhs_sp3,
            1e-13,
            10_000,
        )
        .unwrap();
        let (e0, e2) = l2_rel_errors_sp3(vols, &sol_sp3, &exact0, &exact2);
        (err_p1, e0, e2)
    }

    #[test]
    fn mms_rz_spatially_varying_d_second_order_with_harmonic_transmissibilities() {
        let mut errs_p1 = Vec::new();
        let mut errs_sp3_0 = Vec::new();
        let mut errs_sp3_2 = Vec::new();
        for n in [8_usize, 16, 32, 64] {
            let (ep1, e0, e2) = varying_d_rz_case(n);
            errs_p1.push(ep1);
            errs_sp3_0.push(e0);
            errs_sp3_2.push(e2);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3_0 = (errs_sp3_0[2] / errs_sp3_0[3]).log2();
        let order_sp3_2 = (errs_sp3_2[2] / errs_sp3_2[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Varying-D RZ P1 MMS order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3_0 >= 1.95,
            "Varying-D RZ SP3 phi0 MMS order {order_sp3_0} < 1.95 ({errs_sp3_0:?})"
        );
        assert!(
            order_sp3_2 >= 1.95,
            "Varying-D RZ SP3 phi2 MMS order {order_sp3_2} < 1.95 ({errs_sp3_2:?})"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "MMS Marshak albedo convergence test slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn mms_marshak_albedo_robin_second_order_p1_and_sp3() {
        let r_slab = 10.0;
        let h_slab = 12.0;
        let alpha = 0.25_f64;
        let d0 = 1.4_f64;
        let d2 = 0.7_f64;
        let sig_r = 0.025_f64;
        let sig_t = 0.25_f64;
        let sig_s0 = sig_t - sig_r;
        let sig_t2 = 0.28_f64;

        let b0 = 0.6_f64;
        let c0 = 0.25_f64;
        let b2 = 0.12_f64;
        let c2 = 0.05_f64;
        let dphi0_h = -b0 * std::f64::consts::FRAC_PI_2 / h_slab + 2.0 * c0 / h_slab;
        let dphi2_h = -b2 * std::f64::consts::FRAC_PI_2 / h_slab + 2.0 * c2 / h_slab;
        let j0_in = -d0 * dphi0_h;
        let j2_in = -d2 * dphi2_h;

        let h_surf_p1 =
            atome_kernel::marshak::marshak_p1_robin_f64(alpha, d0, 1.0e-12).unwrap();
        let h_surf_sp3 =
            atome_kernel::marshak::marshak_surface_matrix_f64(alpha, d0, d2, 1.0e-12)
                .unwrap();
        let a0_p1 = j0_in / h_surf_p1 - c0;
        let det_h =
            h_surf_sp3[0][0] * h_surf_sp3[1][1] - h_surf_sp3[0][1] * h_surf_sp3[1][0];
        let p0h_sp3 = (h_surf_sp3[1][1] * j0_in - h_surf_sp3[0][1] * j2_in) / det_h;
        let p2h_sp3 = (-h_surf_sp3[1][0] * j0_in + h_surf_sp3[0][0] * j2_in) / det_h;
        let a0_sp3 = p0h_sp3 - c0;
        let a2_sp3 = p2h_sp3 - c2;

        let eval_sp3 = |z: f64| -> (f64, f64, f64, f64) {
            let arg = std::f64::consts::FRAC_PI_2 * z / h_slab;
            let s = z / h_slab;
            let p0 = a0_sp3 + b0 * arg.cos() + c0 * s * s;
            let p2 = a2_sp3 + b2 * arg.cos() + c2 * s * s;
            let p0_zz = -b0 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c0 / (h_slab * h_slab);
            let p2_zz = -b2 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c2 / (h_slab * h_slab);
            let q0 = -d0 * p0_zz + sig_r * (p0 - 2.0 * p2);
            let q2 =
                -5.0 * d2 * p2_zz - 2.0 * sig_r * p0 + (4.0 * sig_r + 5.0 * sig_t2) * p2;
            (p0, p2, q0, q2)
        };
        let eval_p1 = |z: f64| -> (f64, f64) {
            let arg = std::f64::consts::FRAC_PI_2 * z / h_slab;
            let s = z / h_slab;
            let p0 = a0_p1 + b0 * arg.cos() + c0 * s * s;
            let p0_zz = -b0 * (std::f64::consts::FRAC_PI_2 / h_slab).powi(2) * arg.cos()
                + 2.0 * c0 / (h_slab * h_slab);
            let q0 = -d0 * p0_zz + sig_r * p0;
            (p0, q0)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3 = Vec::new();
        for nz in [16usize, 32, 64, 128] {
            let nz_f = usize_to_f64(nz);
            let z_edges: Vec<f64> =
                (0..=nz).map(|i| h_slab * usize_to_f64(i) / nz_f).collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::Reflective,
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[2] - h_slab).abs() < 1e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::albedo([alpha]));
                }
            }
            let xs = homogeneous_xs(nz, sig_t, sig_s0, sig_t2, d0, d2);
            let vols = mesh.cell_volumes();
            let cents = mesh.cell_centroids();

            let (op_p1, mut rhs_p1) =
                assemble_within_group(TransportMode::DiffusionP1, &mesh, &xs, 0).unwrap();
            let mut ex_p1 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                let (p0, q0) = eval_p1(c[2]);
                ex_p1.push(p0);
                rhs_p1[i] += vols[i] * q0;
            }
            let (sol_p1, _) = solve_within_group_pcg(
                TransportMode::DiffusionP1,
                &op_p1,
                &rhs_p1,
                1e-11,
                10_000,
            )
            .unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &ex_p1));

            let (op_sp3, mut rhs_sp3) =
                assemble_within_group(TransportMode::TransportSp3, &mesh, &xs, 0)
                    .unwrap();
            let mut ex0 = Vec::with_capacity(nz);
            let mut ex2 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                let (p0, p2, q0, q2) = eval_sp3(c[2]);
                ex0.push(p0);
                ex2.push(p2);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_within_group_pcg(
                TransportMode::TransportSp3,
                &op_sp3,
                &rhs_sp3,
                1e-11,
                10_000,
            )
            .unwrap();
            let (e0, _e2) = l2_rel_errors_sp3(vols, &sol_sp3, &ex0, &ex2);
            errs_sp3.push(e0);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3 = (errs_sp3[2] / errs_sp3[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Marshak Robin P1 order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3 >= 1.95,
            "Marshak Robin SP3 order {order_sp3} < 1.95 ({errs_sp3:?})"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "MMS discontinuous-D interface test slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn mms_step_discontinuous_d_interface_second_order() {
        let r_slab = 10.0;
        let d0_l = 0.8_f64;
        let d0_r = 3.2_f64;
        let d2_l = 0.4_f64;
        let d2_r = 1.6_f64;
        let sig_t = 0.26;
        let sig_s0 = 0.22;
        let sig_r = sig_t - sig_s0;
        let sig_t2 = 0.30;

        let eval_z = |z: f64| -> (f64, f64, f64, f64, f64) {
            let (d0_z, d2_z, p0, p2, p0_zz, p2_zz) = if z < 0.0 {
                let b0_l = 0.8_f64;
                let b2_l = 0.2_f64;
                let p0 = (1.0 - z * z) + b0_l * z * (1.0 + z);
                let p2 = 0.25 * (1.0 - z * z) + b2_l * z * (1.0 + z);
                let p0_zz = -2.0 + 2.0 * b0_l;
                let p2_zz = -0.5 + 2.0 * b2_l;
                (d0_l, d2_l, p0, p2, p0_zz, p2_zz)
            } else {
                let b0_r = (d0_l / d0_r) * 0.8_f64;
                let b2_r = (d2_l / d2_r) * 0.2_f64;
                let p0 = (1.0 - z * z) + b0_r * z * (1.0 - z);
                let p2 = 0.25 * (1.0 - z * z) + b2_r * z * (1.0 - z);
                let p0_zz = -2.0 - 2.0 * b0_r;
                let p2_zz = -0.5 - 2.0 * b2_r;
                (d0_r, d2_r, p0, p2, p0_zz, p2_zz)
            };
            let q_p1 = -d0_z * p0_zz + sig_r * p0;
            let q0_sp3 = -d0_z * p0_zz + sig_r * (p0 - 2.0 * p2);
            let q2_sp3 = -5.0 * d2_z * p2_zz - 2.0 * sig_r * p0
                + (4.0 * sig_r + 5.0 * sig_t2) * p2;
            (p0, p2, q_p1, q0_sp3, q2_sp3)
        };

        let mut errs_p1 = Vec::new();
        let mut errs_sp3 = Vec::new();
        for nz in [16usize, 32, 64, 128] {
            let nz_f = usize_to_f64(nz);
            let z_edges: Vec<f64> = (0..=nz)
                .map(|i| -1.0 + 2.0 * usize_to_f64(i) / nz_f)
                .collect();
            let mut mesh = RzMesh::new(
                vec![0.0, r_slab],
                z_edges,
                vec![0; nz],
                BoundaryCond::DirichletZero,
            )
            .unwrap();
            for f in mesh.faces_mut() {
                if matches!(f.kind, FaceKind::Boundary(_))
                    && (f.center_cm[0] - r_slab).abs() < 1e-12
                {
                    f.kind = FaceKind::Boundary(BoundaryCond::Reflective);
                }
            }
            let vols = mesh.cell_volumes();
            let cents = mesh.cell_centroids();
            let mut xs = homogeneous_xs(nz, sig_t, sig_s0, sig_t2, d0_l, d2_l);
            let mut ex0 = Vec::with_capacity(nz);
            let mut ex2 = Vec::with_capacity(nz);
            for (i, c) in cents.iter().enumerate() {
                if c[2] >= 0.0 {
                    xs.state_d0_mut()[i] = d0_r;
                    xs.state_d2_mut()[i] = d2_r;
                    xs.state_sig_tr_mut()[i] = 1.0 / (3.0 * d0_r);
                }
                let (p0, p2, _, _, _) = eval_z(c[2]);
                ex0.push(p0);
                ex2.push(p2);
            }

            let (op_p1, mut rhs_p1) =
                assemble_within_group(TransportMode::DiffusionP1, &mesh, &xs, 0).unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, qp1, _, _) = eval_z(c[2]);
                rhs_p1[i] += vols[i] * qp1;
            }
            let (sol_p1, _) = solve_within_group_pcg(
                TransportMode::DiffusionP1,
                &op_p1,
                &rhs_p1,
                1e-11,
                10_000,
            )
            .unwrap();
            errs_p1.push(l2_rel_error_p1(vols, &sol_p1, &ex0));

            let (op_sp3, mut rhs_sp3) =
                assemble_within_group(TransportMode::TransportSp3, &mesh, &xs, 0)
                    .unwrap();
            for (i, c) in cents.iter().enumerate() {
                let (_, _, _, q0, q2) = eval_z(c[2]);
                rhs_sp3[2 * i] += vols[i] * q0;
                rhs_sp3[2 * i + 1] += vols[i] * q2;
            }
            let (sol_sp3, _) = solve_within_group_pcg(
                TransportMode::TransportSp3,
                &op_sp3,
                &rhs_sp3,
                1e-11,
                10_000,
            )
            .unwrap();
            let (e0, _) = l2_rel_errors_sp3(vols, &sol_sp3, &ex0, &ex2);
            errs_sp3.push(e0);
        }

        let order_p1 = (errs_p1[2] / errs_p1[3]).log2();
        let order_sp3 = (errs_sp3[2] / errs_sp3[3]).log2();
        assert!(
            order_p1 >= 1.95,
            "Step-D P1 order {order_p1} < 1.95 ({errs_p1:?})"
        );
        assert!(
            order_sp3 >= 1.95,
            "Step-D SP3 order {order_sp3} < 1.95 ({errs_sp3:?})"
        );
    }

    #[test]
    fn mesh_sparsity_pattern_assembly_and_expansion_match_direct() {
        let (nr, nz) = (6usize, 8usize);
        let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 5.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 10.0).collect();
        let regs: Vec<usize> = (0..(nr * nz)).map(|c| c % 2).collect();
        let mut mesh =
            RzMesh::new(r_edges, z_edges, regs.clone(), BoundaryCond::albedo([0.15]))
                .unwrap();

        let nc = mesh.num_cells();
        let mut xs = homogeneous_xs(nc, 0.30, 0.24, 0.27, 1.5, 0.65);
        for (i, &reg) in regs.iter().enumerate() {
            if reg == 1 {
                xs.state_sig_t_mut()[i] = 0.24;
                xs.state_d0_mut()[i] = 1.9;
                xs.state_d2_mut()[i] = 0.85;
                xs.state_sig_tr_mut()[i] = 1.0 / (3.0 * xs.state_d0()[i]);
                xs.state_sig_t2_mut()[i] = 0.22;
                Arc::make_mut(&mut xs.state_sig_s0_mut()[i]).values[0] = 0.19;
            }
        }

        let pattern = MeshSparsityPattern::build(&mesh).unwrap();
        let (mat_pat, rhs_pat) =
            assemble_within_group_sp3_with_pattern(&mesh, &xs, 0, &pattern).unwrap();
        let (mat_dir, rhs_dir) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        assert_eq!(mat_pat, mat_dir);
        assert_eq!(rhs_pat, rhs_dir);

        let (p1_pat, p1_rhs_pat) =
            assemble_within_group_p1_with_pattern(&mesh, &xs, 0, &pattern).unwrap();
        let (p1_dir, p1_rhs_dir) = assemble_within_group_p1(&mesh, &xs, 0).unwrap();
        assert_eq!(p1_pat, p1_dir);
        assert_eq!(p1_rhs_pat, p1_rhs_dir);

        let mut asym = mat_pat.clone();
        for (k, blk) in asym.blocks.iter_mut().enumerate() {
            blk[1] += 1.0e-3 * usize_to_f64((k % 5) + 1);
            blk[2] -= 2.0e-3 * usize_to_f64((k % 3) + 1);
        }
        let asym_t = asym.transpose().unwrap();
        assert_eq!(
            (&asym_t.indptr, &asym_t.indices),
            (&asym.indptr, &asym.indices),
            "the transpose of a pattern-structured matrix keeps the symmetric mesh pattern"
        );
        let x: Vec<f64> = (0..2 * nc).map(|i| 0.5 + 0.03 * usize_to_f64(i)).collect();
        let y: Vec<f64> = (0..2 * nc)
            .map(|i| 1.0 - 0.02 * usize_to_f64(i % 13))
            .collect();
        let (mut ax, mut aty) = (vec![0.0; 2 * nc], vec![0.0; 2 * nc]);
        asym.matvec(&x, &mut ax);
        asym_t.matvec(&y, &mut aty);
        let lhs: f64 = y.iter().zip(&ax).map(|(a, b)| a * b).sum();
        let rhs: f64 = x.iter().zip(&aty).map(|(a, b)| a * b).sum();
        let rel_err = (lhs - rhs).abs() / lhs.abs().max(1.0);
        assert!(
            rel_err < 1e-14,
            "transpose dot mismatch: {lhs} vs {rhs} (rel={rel_err})"
        );

        mesh.apply_expansion(0.008, &vec![0.012; nz]).unwrap();
        let (mat_exp_pat, rhs_exp_pat) =
            assemble_within_group_sp3_with_pattern(&mesh, &xs, 0, &pattern).unwrap();
        let (mat_exp_dir, rhs_exp_dir) =
            assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        assert_eq!(mat_exp_pat, mat_exp_dir);
        assert_eq!(rhs_exp_pat, rhs_exp_dir);

        let (p1_exp_pat, p1_exp_rhs_pat) =
            assemble_within_group_p1_with_pattern(&mesh, &xs, 0, &pattern).unwrap();
        let (p1_exp_dir, p1_exp_rhs_dir) =
            assemble_within_group_p1(&mesh, &xs, 0).unwrap();
        assert_eq!(p1_exp_pat, p1_exp_dir);
        assert_eq!(p1_exp_rhs_pat, p1_exp_rhs_dir);
    }

    #[test]
    fn assemble_compact_sp3_matches_bsr_bitwise() {
        let coords = atome_mesh::hex_ring_coords(1);
        let regs2d = vec![0_usize; coords.len()];
        let base_hex = Hex2dMesh::new(
            &coords,
            &regs2d,
            17.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::albedo([0.2]),
        )
        .unwrap();
        let mesh_hex = HexZMesh::new(
            base_hex,
            vec![0.0, 10.0, 20.0, 30.0],
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let base_tri = Hex2dMesh::new(
            &coords,
            &regs2d,
            17.0,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::albedo([0.2]),
        )
        .unwrap();
        let mesh_tri = HexZMesh::new(
            base_tri,
            vec![0.0, 10.0, 20.0, 30.0],
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        for (label, mesh) in [("hex1", &mesh_hex), ("tri1", &mesh_tri)] {
            let nc = mesh.num_cells();
            let mut xs = homogeneous_xs(nc, 0.30, 0.24, 0.27, 1.5, 0.65);
            for i in 0..nc {
                if i % 3 == 1 {
                    xs.state_sig_t_mut()[i] = 0.24;
                    xs.state_d0_mut()[i] = 1.9;
                    xs.state_d2_mut()[i] = 0.85;
                    xs.state_sig_t2_mut()[i] = 0.22;
                    Arc::make_mut(&mut xs.state_sig_s0_mut()[i]).values[0] = 0.19;
                }
            }
            let pat = MeshSparsityPattern::build(mesh).unwrap();
            let (sig_s0_diag, _) =
                validate_mesh_and_xs_all_groups(mesh, &xs, &pat).unwrap();
            let bsr = assemble_sp3_with_pattern_no_rhs(mesh, &xs, &sig_s0_diag, 0, &pat)
                .unwrap();
            let from_bsr = crate::krylov::CompactSp3::try_from_bsr(&bsr)
                .unwrap()
                .expect("compact from bsr");
            let direct = assemble_compact_sp3_with_pattern_no_rhs(
                mesh,
                &xs,
                &sig_s0_diag,
                0,
                &pat,
            )
            .unwrap();
            let a = from_bsr.as_view();
            let b = direct.as_view();
            assert_eq!(a.n_cells, b.n_cells, "{label}");
            assert_eq!(a.off_ptr, b.off_ptr, "{label}");
            assert_eq!(a.lower_end, b.lower_end, "{label}");
            assert_eq!(a.off_cols, b.off_cols, "{label}");
            assert!(
                a.diag
                    .iter()
                    .flatten()
                    .zip(b.diag.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{label} diag bits mismatch"
            );
            assert!(
                a.off_vals
                    .iter()
                    .flatten()
                    .zip(b.off_vals.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{label} off_vals bits mismatch"
            );
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "builds base/perturbed hex meshes and checks every cell entry bit-for-bit"
    )]
    fn compact_sp3_cell_subset_matches_full_assembly_bit_exact() {
        let coords = hex_ring_coords(2);
        let n_hex = coords.len();
        let nz = 3_usize;
        let base_2d = Hex2dMesh::new(
            &coords,
            &vec![0_usize; n_hex],
            17.9,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let mesh = HexZMesh::new(
            base_2d,
            vec![0.0, 10.0, 20.0, 30.0],
            Some(vec![0_usize; n_hex * 6 * nz]),
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let pat = MeshSparsityPattern::build(&mesh).unwrap();
        let nc = mesh.num_cells();
        let ng = 3_usize;
        let mat_a = CsrMatrixF64 {
            n_rows: 3,
            n_cols: 3,
            indptr: vec![0, 2, 4, 6],
            indices: vec![0, 1, 0, 1, 1, 2],
            values: vec![0.10, 0.02, 0.03, 0.12, 0.04, 0.15],
        };
        let s0_a = Arc::new(mat_a.clone());
        let mut s0_b = mat_a;
        s0_b.values = vec![0.08, 0.01, 0.02, 0.09, 0.03, 0.11];
        let s0_b = Arc::new(s0_b);
        let make_xs = |pert: bool| {
            let mut c2s = vec![0_u32; nc];
            if pert {
                for slot in c2s.iter_mut().take(6) {
                    *slot = 1;
                }
            }
            let mut arr = atome_data::MacroXsArrays::with_capacity(2, ng, 1);
            arr.sig_t
                .extend_from_slice(&[0.3, 0.4, 0.5, 0.45, 0.55, 0.65]);
            arr.sig_tr
                .extend_from_slice(&[0.3, 0.4, 0.5, 0.45, 0.55, 0.65]);
            arr.sig_t2
                .extend_from_slice(&[0.35, 0.45, 0.55, 0.50, 0.60, 0.70]);
            arr.d0.extend_from_slice(&[1.2, 0.9, 0.7, 0.8, 0.6, 0.5]);
            arr.d2.extend_from_slice(&[0.4, 0.3, 0.2, 0.3, 0.2, 0.15]);
            arr.sig_a
                .extend_from_slice(&[0.05, 0.06, 0.07, 0.10, 0.12, 0.14]);
            arr.sig_s0.push(Arc::clone(&s0_a));
            arr.sig_s0.push(Arc::clone(&s0_b));
            arr.nu_sig_f
                .extend_from_slice(&[0.05, 0.02, 0.01, 0.0, 0.0, 0.0]);
            arr.chi.extend_from_slice(&[0.8, 0.2, 0.0, 0.8, 0.2, 0.0]);
            arr.chi_p.extend_from_slice(&[0.8, 0.2, 0.0, 0.8, 0.2, 0.0]);
            arr.chi_d.extend_from_slice(&[0.8, 0.2, 0.0, 0.8, 0.2, 0.0]);
            arr.beta_i.extend_from_slice(&[0.0035, 0.0035]);
            arr.kappa_prompt_sig_f.extend_from_slice(&[1.0; 6]);
            arr.kappa_decay_sig_f.extend_from_slice(&[0.0; 6]);
            arr.inv_vel.extend_from_slice(&[1.0e-8; 6]);
            MacroXsField::from_state_arrays(c2s, ng, 1, arr).unwrap()
        };
        let base_xs = make_xs(false);
        let pert_xs = make_xs(true);
        let base_op = crate::MultiGroupOperator::assemble_steady_compact_with_pattern(
            &mesh,
            &base_xs,
            crate::PrecondKind::BlockJacobi,
            &pat,
        )
        .unwrap();
        let full_op = crate::MultiGroupOperator::assemble_steady_compact_with_pattern(
            &mesh,
            &pert_xs,
            crate::PrecondKind::BlockJacobi,
            &pat,
        )
        .unwrap();
        // 1-hop expansion of changed cells 0..6.
        let mut mark = vec![false; nc];
        for c in 0..6 {
            mark[c] = true;
            for &col in &pat.indices()
                [u32_to_usize(pat.indptr()[c])..u32_to_usize(pat.indptr()[c + 1])]
            {
                mark[u32_to_usize(col)] = true;
            }
        }
        let mut pert_slot = vec![-1_i32; nc];
        let mut pert_cells = Vec::new();
        let mut pert_off_ptr = vec![0_i32];
        let mut tot = 0_usize;
        for (c, &m) in mark.iter().enumerate() {
            if !m {
                continue;
            }
            pert_slot[c] = i32::try_from(pert_cells.len()).unwrap();
            pert_cells.push(c);
            tot += u32_to_usize(pat.compact_off_ptr()[c + 1])
                - u32_to_usize(pat.compact_off_ptr()[c]);
            pert_off_ptr.push(i32::try_from(tot).unwrap());
        }
        let inc = collect_incident_faces(&mesh, &pert_slot);
        let sub = assemble_compact_sp3_cell_subset(
            &mesh,
            &pert_xs,
            &pat,
            &pert_cells,
            &pert_slot,
            &pert_off_ptr,
            &inc,
        )
        .unwrap();
        for g in 0..ng {
            let bv = base_op.within_group_sp3_compact(g).unwrap();
            let fv = full_op.within_group_sp3_compact(g).unwrap();
            for (c, &slot) in pert_slot.iter().enumerate().take(nc) {
                let s = u32_to_usize(pat.compact_off_ptr()[c]);
                let e = u32_to_usize(pat.compact_off_ptr()[c + 1]);
                if slot >= 0 {
                    let ps = usize::try_from(slot).unwrap();
                    for m in 0..4 {
                        assert_eq!(sub.diag[g][ps][m].to_bits(), fv.diag[c][m].to_bits());
                    }
                    let po0 = usize::try_from(pert_off_ptr[ps]).unwrap();
                    for j in 0..(e - s) {
                        for m in 0..2 {
                            assert_eq!(
                                sub.off_vals[g][po0 + j][m].to_bits(),
                                fv.off_vals[s + j][m].to_bits()
                            );
                        }
                    }
                } else {
                    for m in 0..4 {
                        assert_eq!(bv.diag[c][m].to_bits(), fv.diag[c][m].to_bits());
                    }
                    for j in s..e {
                        for m in 0..2 {
                            assert_eq!(
                                bv.off_vals[j][m].to_bits(),
                                fv.off_vals[j][m].to_bits()
                            );
                        }
                    }
                }
            }
        }
    }
}
