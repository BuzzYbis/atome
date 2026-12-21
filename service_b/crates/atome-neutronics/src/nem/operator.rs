// SPDX-License-Identifier: MIT

//! Nodal multi-group operator, compact BSR storage, flat scattering, preconditioners,
//! within-group Krylov sweeps, and nodal kinetics parameter evaluation.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64, FluxVec, MacroXsField};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::transpose::reverse_group_index;
use atome_mesh::{FaceDescriptor, FaceKind};
use rayon::prelude::*;

use super::dhat::DHAT_TILE;
use super::{NodalKrylovSolver, TrigonalNemConfig};
use crate::NeutronicsError;
use crate::coarse_krylov::{
    BicgParams, GmresParams, GmresScratch, XrUpdate, gmres_inplace,
};
use crate::eigen::KineticsParams;
use crate::krylov::{
    Block2x2Precond, PrecondKind, ScalarPrecond, dot, p1_matvec, sp3_matvec,
};
use crate::sp3::{TransportMode, WithinGroupOperator};

// === Within-Group Preconditioners & Flat Scattering ===

// - enumerations section                                                             - //

/// Mode-dispatched SPD FVM preconditioner used as right preconditioner for `M_{gg}^{NEM}`.
#[derive(Clone, Debug)]
pub(super) enum NemPrecond {
    Sp3(Block2x2Precond),
    P1(ScalarPrecond),
}

impl NemPrecond {
    // constructors
    /// Builds the `SP3` block-`2x2` or scalar `P1` preconditioner matching `op`.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    pub(super) fn build(
        op: &WithinGroupOperator,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        match op {
            WithinGroupOperator::Sp3(m) => {
                Ok(Self::Sp3(Block2x2Precond::build(m, kind)?))
            }
            WithinGroupOperator::P1(m) => Ok(Self::P1(ScalarPrecond::build(m, kind)?)),
        }
    }

    // functions
    /// Applies `z = P^{-1} r`.
    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Sp3(p) => p.apply(r, z),
            Self::P1(p) => p.apply(r, z),
        }
    }
}

// - structures section                                                               - //

/// Material-deduplicated off-diagonal scattering operator (`cell -> mat_id -> CSR rows`).
/// On full-core SPX meshes (~100k cells, ~10 unique materials) this shrinks scatter storage from
/// ~500 MB to ~400 KB so every `dhat` and `sweep` lookup stays L1/L2 cache-resident (bit-exact).
#[derive(Clone, Debug, Default)]
pub(super) struct FlatScatter {
    pub(super) cell_mat: Vec<u32>,
    pub(super) n_mats: usize,
    pub(super) indptr: Vec<u32>,
    pub(super) other: Vec<u32>,
    pub(super) values: Vec<f64>,
    /// Starting source group if row `mat * n_groups + g` has contiguous `other == [g0..g0+len]`,
    /// enabling direct slice NEON dot products without indirect `u32` indexing (`u16::MAX` otherwise).
    pub(super) contig_start: Vec<u16>,
}

// - functions section                                                                - //

/// Detects CSR rows whose column indices form a contiguous range `[g0..g0+len]`, returning
/// `g0` (or `u16::MAX` when non-contiguous or `g0` overflows `u16`).
pub(super) fn build_contig_starts(indptr: &[u32], other: &[u32]) -> Vec<u16> {
    let n_rows = indptr.len().saturating_sub(1);
    let mut out = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let (rs, re) = csr_row_range(indptr, r);
        if rs == re {
            out.push(0);
            continue;
        }
        let g0 = other[rs];
        let is_contig = other[rs..re]
            .iter()
            .enumerate()
            .all(|(k, &c)| u32_to_usize(c) == u32_to_usize(g0) + k);
        if is_contig && let Ok(s) = u16::try_from(g0) {
            out.push(s);
        } else {
            out.push(u16::MAX);
        }
    }
    out
}

// - types section                                                                    - //

/// Hash-map key uniquely identifying a material's off-diagonal scattering CSR by bit pattern.
pub(super) type ScatterMatKey = (Vec<u32>, Vec<u32>, Vec<u64>);

impl FlatScatter {
    // constructors
    /// Deduplicates per-cell isotropic scattering CSR matrices by bit-exact `(indptr, cols, vals)`
    /// keys and strips diagonal and zero entries (`g_src == g_dst`).
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    pub(super) fn build(xs: &MacroXsField) -> Result<Self, NeutronicsError> {
        let s0_states = xs.state_sig_s0();
        let n_groups = xs.n_groups;
        let mut mat_map: HashMap<ScatterMatKey, u32> = HashMap::new();
        let mut state_mat = Vec::with_capacity(s0_states.len());
        let mut indptr = Vec::new();
        let mut other = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        let mut key_ind = Vec::new();
        let mut key_col = Vec::new();
        let mut key_val = Vec::new();

        let mut rep_state_idx: Vec<usize> = Vec::new();
        let mut last_mid: Option<u32> = None;

        let csr_bit_eq = |a: &CsrMatrixF64, b: &CsrMatrixF64| -> bool {
            a.indptr == b.indptr
                && a.indices == b.indices
                && a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(b.values.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };

        for (s_idx, mat) in s0_states.iter().enumerate() {
            if let Some(prev_id) = last_mid {
                let rep = &s0_states[rep_state_idx[u32_to_usize(prev_id)]];
                if Arc::ptr_eq(mat, rep) || csr_bit_eq(mat, rep) {
                    state_mat.push(prev_id);
                    continue;
                }
            }
            key_ind.clear();
            key_col.clear();
            key_val.clear();
            key_ind.push(0_u32);
            for g in 0..n_groups {
                if g + 1 < mat.indptr.len() {
                    let (rs, re) = csr_row_range(&mat.indptr, g);
                    for (&c, &v) in
                        mat.indices[rs..re].iter().zip(mat.values[rs..re].iter())
                    {
                        if u32_to_usize(c) != g && v != 0.0 {
                            key_col.push(c);
                            key_val.push(v.to_bits());
                        }
                    }
                }
                key_ind.push(usize_to_u32(key_col.len())?);
            }
            let key = (key_ind.clone(), key_col.clone(), key_val.clone());
            let mid = if let Some(&existing) = mat_map.get(&key) {
                existing
            } else {
                let id = usize_to_u32(mat_map.len())?;
                for g in 0..n_groups {
                    let s = u32_to_usize(key_ind[g]);
                    let e = u32_to_usize(key_ind[g + 1]);
                    other.extend_from_slice(&key_col[s..e]);
                    for &bits in &key_val[s..e] {
                        values.push(f64::from_bits(bits));
                    }
                    indptr.push(usize_to_u32(other.len())?);
                }
                mat_map.insert(key, id);
                rep_state_idx.push(s_idx);
                id
            };
            last_mid = Some(mid);
            state_mat.push(mid);
        }
        let cell_mat: Vec<u32> = xs
            .cell_to_state()
            .iter()
            .map(|&s| state_mat[u32_to_usize(s)])
            .collect();
        let contig_start = build_contig_starts(&indptr, &other);
        Ok(Self {
            cell_mat,
            n_mats: mat_map.len(),
            indptr,
            other,
            values,
            contig_start,
        })
    }

    // functions
    /// Returns the `(src_groups, sig_s0)` slice `[cm^-1]` for destination group `g` in `cell`.
    #[inline]
    pub(super) fn row(&self, cell: usize, g: usize, n_groups: usize) -> (&[u32], &[f64]) {
        let mat = u32_to_usize(self.cell_mat[cell]);
        let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + g);
        (&self.other[rs..re], &self.values[rs..re])
    }

    /// Computes cell-average total source `q0[0..n_groups]` using direct contiguous slice dot
    /// products whenever scattering rows are contiguous.
    #[inline]
    pub(super) fn compute_source_m0_all_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss0: f64,
        p0_row: &[f64],
        n_groups: usize,
        out_q0: &mut [f64],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        for g in 0..n_groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let mut q0 = chi_row[g] * fiss0;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        q0 += v * p0_row[u32_to_usize(o)];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &p0_row[s..s + vals.len()];
                    for (&v, &p) in vals.iter().zip(src) {
                        q0 += v * p;
                    }
                }
            }
            out_q0[g] = q0;
        }
    }

    /// Computes cell-average total source `q0[g]` for a selected subset `groups`.
    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "selective-group scatter/fission cell-average source kernel"
    )]
    pub(super) fn compute_source_m0_for_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss0: f64,
        p0_row: &[f64],
        n_groups: usize,
        groups: &[usize],
        out_q0: &mut [f64],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        for &g in groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let mut q0 = chi_row[g] * fiss0;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        q0 += v * p0_row[u32_to_usize(o)];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &p0_row[s..s + vals.len()];
                    for (&v, &p) in vals.iter().zip(src) {
                        q0 += v * p;
                    }
                }
            }
            out_q0[g] = q0;
        }
    }

    /// Computes `[q1, q2]` for a selected subset `groups` of one `(cell, face_side)`.
    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "selective-group scatter/fission moment source kernel"
    )]
    pub(super) fn compute_source_m12_for_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss: [f64; 2],
        side_m12: &[[f64; 2]],
        n_groups: usize,
        groups: &[usize],
        out_q12: &mut [[f64; 2]],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        let f0 = fiss[0];
        let f1 = fiss[1];
        for &g in groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let chi_g = chi_row[g];
            let mut q0 = chi_g * f0;
            let mut q1 = chi_g * f1;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        let m = side_m12[u32_to_usize(o)];
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &side_m12[s..s + vals.len()];
                    for (&v, m) in vals.iter().zip(src) {
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                }
            }
            out_q12[g] = [q0, q1];
        }
    }

    /// Computes `[q1, q2]` for ALL `n_groups` of one `(cell, face_side)` in a single per-material
    /// pass using direct contiguous slice dot products whenever scattering rows are contiguous
    /// (bit-exact with per-group `build_cell_source_m12`, zero indirect `u32` gathers in fast cores).
    #[inline]
    pub(super) fn compute_source_m12_all_groups(
        &self,
        cell: usize,
        chi_row: &[f64],
        fiss: [f64; 2],
        side_m12: &[[f64; 2]],
        n_groups: usize,
        out_q12: &mut [[f64; 2]],
    ) {
        let mat_base = u32_to_usize(self.cell_mat[cell]) * n_groups;
        let f0 = fiss[0];
        let f1 = fiss[1];
        for g in 0..n_groups {
            let row_idx = mat_base + g;
            let (rs, re) = csr_row_range(&self.indptr, row_idx);
            let chi_g = chi_row[g];
            let mut q0 = chi_g * f0;
            let mut q1 = chi_g * f1;
            let vals = &self.values[rs..re];
            if !vals.is_empty() {
                let g0 = self.contig_start[row_idx];
                if g0 == u16::MAX {
                    for (&o, &v) in self.other[rs..re].iter().zip(vals) {
                        let m = side_m12[u32_to_usize(o)];
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                } else {
                    let s = usize::from(g0);
                    let src = &side_m12[s..s + vals.len()];
                    for (&v, m) in vals.iter().zip(src) {
                        q0 += v * m[0];
                        q1 += v * m[1];
                    }
                }
            }
            out_q12[g] = [q0, q1];
        }
    }

    /// Transposes each unique material's `n_groups x n_groups` off-diagonal scatter CSR for exact
    /// discrete adjoint sweeps while sharing `cell_mat`.
    pub(super) fn transpose_cells(
        &self,
        _n_cells: usize,
        n_groups: usize,
    ) -> Result<Self, NeutronicsError> {
        let n_rows = self.n_mats * n_groups;
        let mut indptr = Vec::with_capacity(n_rows + 1);
        indptr.push(0_u32);
        let mut other = Vec::with_capacity(self.other.len());
        let mut values = Vec::with_capacity(self.values.len());
        let mut counts = vec![0_usize; n_groups];
        let mut slots = vec![0_usize; n_groups];
        for mat in 0..self.n_mats {
            counts.fill(0);
            for dst in 0..n_groups {
                let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + dst);
                for &src in &self.other[rs..re] {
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
                let (rs, re) = csr_row_range(&self.indptr, mat * n_groups + dst);
                for (&src, &v) in self.other[rs..re].iter().zip(&self.values[rs..re]) {
                    let slot = &mut slots[u32_to_usize(src)];
                    other[*slot] = usize_to_u32(dst)?;
                    values[*slot] = v;
                    *slot += 1;
                }
            }
        }
        let contig_start = build_contig_starts(&indptr, &other);
        Ok(Self {
            cell_mat: self.cell_mat.clone(),
            n_mats: self.n_mats,
            indptr,
            other,
            values,
            contig_start,
        })
    }
}

// - structures section                                                               - //

/// Lazily materialized exact algebraic discrete transpose `((M^{NEM})^T, S^T)` owned by
/// [`NodalOperator`].
#[derive(Clone, Debug)]
pub(super) struct AdjointNodalParts {
    pub(super) within_group: Vec<WithinGroupOperator>,
    pub(super) scat_flat: FlatScatter,
}

impl AdjointNodalParts {
    // constructors
    /// Transposes every within-group operator and the material-deduplicated scatter table.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    pub(super) fn build(
        within_group: &[WithinGroupOperator],
        scat_flat: &FlatScatter,
        n_cells: usize,
    ) -> Result<Self, NeutronicsError> {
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

/// Safe compact `SP3` within-group NEM operator (`toward-m10.md` §3.2 Row A): diagonal blocks
/// stay full 2x2 while off-diagonal face blocks omit the structurally zero `b[1]` entry
/// (`[b0, b2, b3]`, 28 B/nnz vs 36 B/nnz, bit-exact for finite `x`).
#[derive(Clone, Debug)]
pub(super) struct CompactNemBsr {
    pub(super) nc: usize,
    pub(super) diag: Vec<[f64; 4]>,
    pub(super) off_ptr: Vec<u32>,
    pub(super) lower_end: Vec<u32>,
    pub(super) off_cols: Vec<u32>,
    pub(super) off_vals: Vec<[f64; 3]>,
}

/// Packed 16-byte face slot map for fast sequential `CompactNemBsr` assembly (`owner == u32::MAX`
/// marks zero-area faces; `neighbor == u32::MAX` marks boundary faces).
#[derive(Clone, Copy)]
pub(super) struct CompactFaceEntry {
    pub(super) owner: u32,
    pub(super) neighbor: u32,
    pub(super) off_ij: u32,
    pub(super) off_ji: u32,
}

impl CompactNemBsr {
    // functions
    /// Converts a `Bsr2x2MatrixF64` into compact form, returning `None` if any off-diagonal
    /// block has nonzero `b[1]` or indices overflow `u32`.
    pub(super) fn try_from_bsr(m: &Bsr2x2MatrixF64) -> Option<Self> {
        let nc = u32_to_usize(m.n_cells);
        if m.indptr.len() != nc + 1 || m.blocks.len() != m.indices.len() {
            return None;
        }
        let n_off = m.indices.len().saturating_sub(nc);
        let mut diag = Vec::with_capacity(nc);
        let mut off_ptr = Vec::with_capacity(nc + 1);
        let mut lower_end = Vec::with_capacity(nc);
        let mut off_cols = Vec::with_capacity(n_off);
        let mut off_vals = Vec::with_capacity(n_off);
        off_ptr.push(0_u32);
        for r in 0..nc {
            let (s, e) = csr_row_range(&m.indptr, r);
            let mut d = None;
            let mut lower = u32::try_from(off_cols.len()).ok()?;
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                let cu = u32_to_usize(c);
                if cu == r {
                    d = Some(*b);
                    lower = u32::try_from(off_cols.len()).ok()?;
                    continue;
                }
                if b[1].to_bits() != 0 {
                    return None;
                }
                if cu < r {
                    lower = u32::try_from(off_cols.len() + 1).ok()?;
                }
                off_cols.push(c);
                off_vals.push([b[0], b[2], b[3]]);
            }
            diag.push(d?);
            lower_end.push(lower);
            off_ptr.push(u32::try_from(off_cols.len()).ok()?);
        }
        Some(Self {
            nc,
            diag,
            off_ptr,
            lower_end,
            off_cols,
            off_vals,
        })
    }

    /// Updates `diag` and `off_vals` in place from `m` (zero allocations when sparsity is unchanged).
    pub(super) fn update_values_from_bsr(&mut self, m: &Bsr2x2MatrixF64) -> bool {
        let nc = self.nc;
        if u32_to_usize(m.n_cells) != nc
            || m.indptr.len() != nc + 1
            || m.blocks.len() != m.indices.len()
        {
            return false;
        }
        let mut off_k = 0_usize;
        for r in 0..nc {
            let (s, e) = csr_row_range(&m.indptr, r);
            if u32_to_usize(self.off_ptr[r]) != off_k {
                return false;
            }
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                let cu = u32_to_usize(c);
                if cu == r {
                    self.diag[r] = *b;
                    continue;
                }
                if b[1].to_bits() != 0
                    || off_k >= self.off_cols.len()
                    || self.off_cols[off_k] != c
                {
                    return false;
                }
                self.off_vals[off_k] = [b[0], b[2], b[3]];
                off_k += 1;
            }
        }
        off_k == self.off_vals.len()
    }

    /// Direct face-slot assembly into `CompactNemBsr` from the immutable FVM compact base using
    /// cache-tiled `[tile][group][local_f]` packed `D_hat` records (contiguous 2 KB streaming reads
    /// per tile instead of 2.9 KB cross-group strides).
    pub(super) fn assemble_from_fvm_tiled_into(
        fvm_base: &Self,
        face_map: &[CompactFaceEntry],
        asm_packed: &[[f64; 4]],
        ng: usize,
        group: usize,
        dst: &mut Self,
    ) {
        dst.diag.copy_from_slice(&fvm_base.diag);
        dst.off_vals.copy_from_slice(&fvm_base.off_vals);
        let nf = face_map.len();
        let n_tiles = nf.div_ceil(DHAT_TILE);
        for t in 0..n_tiles {
            let f_start = t * DHAT_TILE;
            let n_local = (nf - f_start).min(DHAT_TILE);
            let p_base = (t * ng + group) * DHAT_TILE;
            let p_slice = &asm_packed[p_base..p_base + n_local];
            let fm_slice = &face_map[f_start..f_start + n_local];
            // Off-diagonal `SP3` face blocks omit the structurally zero `b[1]` entry, so `p`
            // packs `[dt0, dh0, 5*dh20, 5*dh2]` for interior faces and `[a*dh0, 5*a*dh20, 5*a*dh2, 0]`
            // for boundary faces, streaming sequentially across `local_f` inside each `(tile, group)`.
            for (fm, p) in fm_slice.iter().zip(p_slice) {
                if fm.owner == u32::MAX {
                    continue;
                }
                let owner = u32_to_usize(fm.owner);
                if fm.neighbor == u32::MAX {
                    let di = &mut dst.diag[owner];
                    di[0] += p[0];
                    di[2] += p[1];
                    di[3] += p[2];
                } else {
                    let neighbor = u32_to_usize(fm.neighbor);
                    let dt0 = p[0];
                    let dh0 = p[1];
                    let dh20_5 = p[2];
                    let dh2_5 = p[3];
                    let di = &mut dst.diag[owner];
                    di[0] += dt0 - dh0;
                    di[2] -= dh20_5;
                    di[3] -= dh2_5;
                    let dj = &mut dst.diag[neighbor];
                    dj[0] += dt0 + dh0;
                    dj[2] += dh20_5;
                    dj[3] += dh2_5;
                    let oij = &mut dst.off_vals[u32_to_usize(fm.off_ij)];
                    oij[0] -= dt0 + dh0;
                    oij[1] -= dh20_5;
                    oij[2] -= dh2_5;
                    let oji = &mut dst.off_vals[u32_to_usize(fm.off_ji)];
                    oji[0] -= dt0 - dh0;
                    oji[1] += dh20_5;
                    oji[2] += dh2_5;
                }
            }
        }
    }

    /// Writes the converged `CompactNemBsr` diagonal and off-diagonal blocks back into `dst` (bit-exact,
    /// eliminating the 450 MB `fvm_within.clone()` on startup when `compact_within` is active).
    pub(super) fn write_back_to_bsr(&self, dst: &mut Bsr2x2MatrixF64) {
        let nc = self.nc;
        let mut off_k = 0_usize;
        for r in 0..nc {
            let (s, e) = csr_row_range(&dst.indptr, r);
            for (&c, blk) in dst.indices[s..e].iter().zip(dst.blocks[s..e].iter_mut()) {
                if u32_to_usize(c) == r {
                    *blk = self.diag[r];
                } else {
                    let v = self.off_vals[off_k];
                    *blk = [v[0], 0.0, v[1], v[2]];
                    off_k += 1;
                }
            }
        }
    }

    /// Precomputes the 16-byte [`CompactFaceEntry`] map linking each mesh face to its `(i, j)`
    /// and `(j, i)` offsets in `off_vals` via binary search.
    pub(super) fn build_face_off_slots(
        &self,
        faces: &[FaceDescriptor],
    ) -> Option<Vec<CompactFaceEntry>> {
        let mut out = Vec::with_capacity(faces.len());
        for f in faces {
            if f.area_cm2 == 0.0 {
                out.push(CompactFaceEntry {
                    owner: u32::MAX,
                    neighbor: u32::MAX,
                    off_ij: 0,
                    off_ji: 0,
                });
                continue;
            }
            let owner = u32::try_from(f.owner).ok()?;
            match f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let s_i = u32_to_usize(self.off_ptr[f.owner]);
                    let e_i = u32_to_usize(self.off_ptr[f.owner + 1]);
                    let n_u32 = u32::try_from(neighbor).ok()?;
                    let pos_ij = self.off_cols[s_i..e_i].binary_search(&n_u32).ok()?;
                    let s_j = u32_to_usize(self.off_ptr[neighbor]);
                    let e_j = u32_to_usize(self.off_ptr[neighbor + 1]);
                    let pos_ji = self.off_cols[s_j..e_j].binary_search(&owner).ok()?;
                    out.push(CompactFaceEntry {
                        owner,
                        neighbor: n_u32,
                        off_ij: u32::try_from(s_i + pos_ij).ok()?,
                        off_ji: u32::try_from(s_j + pos_ji).ok()?,
                    });
                }
                FaceKind::Boundary(_) => out.push(CompactFaceEntry {
                    owner,
                    neighbor: u32::MAX,
                    off_ij: 0,
                    off_ji: 0,
                }),
            }
        }
        Some(out)
    }

    /// Computes `y = A * x` in `SP3` 2-DOF block layout, splitting lower/upper off-diagonals
    /// around `diag[r]` and parallelizing in 4+ slabs when `nc >= 8_192`.
    pub(super) fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = self.nc;
        let (x_pairs, x_rem) = x.as_chunks::<2>();
        let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
        assert!(
            x_rem.is_empty()
                && y_rem.is_empty()
                && x_pairs.len() == nc
                && y_pairs.len() == nc
        );
        let row_kernel = |r: usize, y_out: &mut [f64; 2]| {
            let s = u32_to_usize(self.off_ptr[r]);
            let mid = u32_to_usize(self.lower_end[r]);
            let e = u32_to_usize(self.off_ptr[r + 1]);
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            for (&c, v) in self.off_cols[s..mid].iter().zip(&self.off_vals[s..mid]) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[0] + v[2] * xv[1];
            }
            let d = self.diag[r];
            let xr = x_pairs[r];
            acc0 += d[0] * xr[0] + d[1] * xr[1];
            acc1 += d[2] * xr[0] + d[3] * xr[1];
            for (&c, v) in self.off_cols[mid..e].iter().zip(&self.off_vals[mid..e]) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[0] + v[2] * xv[1];
            }
            y_out[0] = acc0;
            y_out[1] = acc1;
        };
        if nc < 8_192 {
            for (r, y_out) in y_pairs.iter_mut().enumerate() {
                row_kernel(r, y_out);
            }
            return;
        }
        let chunk_cells = nc.div_ceil(rayon::current_num_threads().max(1)).max(2048);
        y_pairs
            .par_chunks_mut(chunk_cells)
            .enumerate()
            .for_each(|(blk_idx, y_chunk)| {
                let r_start = blk_idx * chunk_cells;
                for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                    row_kernel(r_start + local_r, y_out);
                }
            });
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
    pub(super) within_group: Vec<WithinGroupOperator>,
    pub(super) compact_within: Vec<Option<CompactNemBsr>>,
    pub(super) preconds: Vec<NemPrecond>,
    pub(super) adjoint: OnceLock<AdjointNodalParts>,
    pub(super) scat_flat: FlatScatter,
    /// Whether any cell contains nonzero upscattering (`g_src > g_dst`).
    pub has_upscatter: bool,
    /// Lowest destination group index receiving nonzero upscatter (`n_groups` if none).
    pub(super) first_upscatter_group: usize,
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
    pub(super) krylov_solver: NodalKrylovSolver,
    pub(super) allow_upscatter: bool,
    pub(super) max_inner: usize,
    pub(super) gmres_restart: usize,
}

impl NodalOperator {
    // functions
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
            TransportMode::TransportSp3 => {
                vec[g_off + 2 * cell] - 2.0 * vec[g_off + 2 * cell + 1]
            }
            TransportMode::DiffusionP1 => vec[g_off + cell],
        }
    }

    /// Read-only access to the converged within-group nodal operators `M_{gg}^{NEM}`.
    #[must_use]
    pub fn within_group(&self) -> &[WithinGroupOperator] {
        &self.within_group
    }

    /// Returns (or lazily initializes) the exact discrete adjoint operator cache.
    pub(super) fn adjoint_parts(&self) -> Result<&AdjointNodalParts, NeutronicsError> {
        if let Some(a) = self.adjoint.get() {
            return Ok(a);
        }
        let built =
            AdjointNodalParts::build(&self.within_group, &self.scat_flat, self.n_cells)?;
        let _ = self.adjoint.set(built);
        self.adjoint.get().ok_or_else(|| {
            NeutronicsError::NonConverged(
                "nodal adjoint operator cache unset".to_string(),
            )
        })
    }

    /// Extracts physical scalar flux `phi_0` laid out as `[g * n_cells + cell]` for all groups.
    pub(super) fn scalar_flux_all(&self, x: &[f64]) -> Vec<f64> {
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

    /// Accumulates an isotropic source `q` into group slice `g_off` of `y` at cell `i`
    /// (`[q, -2 * q]` in `SP3`, `[q]` in `P1`).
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

    /// Accumulates `sign * V_i * sum_{g' != g} Sig_s(g' -> g) phi_{g',i}` into `y` for all cells.
    pub(super) fn add_flat_scatter(
        &self,
        flat: &FlatScatter,
        phi: &[f64],
        sign: f64,
        y: &mut [f64],
    ) {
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
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_m vector length mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0_f64; total];
        for (g, wg) in self.within_group.iter().enumerate() {
            let s = g * dof_g;
            if let Some(cmp) = self.compact_within.get(g).and_then(Option::as_ref) {
                cmp.matvec(&x[s..s + dof_g], &mut y[s..s + dof_g]);
            } else {
                matvec_within_nem(wg, &x[s..s + dof_g], &mut y[s..s + dof_g]);
            }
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
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_m_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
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

    /// Zero-allocation parallel evaluation of `y = F * x` into caller-provided `y` and `fiss_rate`
    /// scratch (`fiss_rate.len() == n_cells`, `y.len() == total_dof()`).
    pub(super) fn apply_f_into(
        &self,
        x: &[f64],
        fiss_rate: &mut [f64],
        y: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total || y.len() != total || fiss_rate.len() != self.n_cells {
            return Err(NeutronicsError::InvalidInput(
                "NodalOperator::apply_f_into buffer length mismatch".to_string(),
            ));
        }
        let (nc, ng) = (self.n_cells, self.n_groups);
        let is_sp3 = self.mode == TransportMode::TransportSp3;
        let vols = &self.cell_volumes;
        let nsf = &self.nu_sig_f;
        let compute_cell_fiss = |i: usize| -> f64 {
            let base = i * ng;
            let mut fr = 0.0_f64;
            if is_sp3 {
                for g_src in 0..ng {
                    let s = nsf[base + g_src];
                    if s != 0.0 {
                        let off = g_src * dof_g + 2 * i;
                        fr += s * (x[off] - 2.0 * x[off + 1]);
                    }
                }
            } else {
                for g_src in 0..ng {
                    let s = nsf[base + g_src];
                    if s != 0.0 {
                        fr += s * x[g_src * dof_g + i];
                    }
                }
            }
            fr * vols[i]
        };
        if nc >= 4_096 {
            let chunk = nc.div_ceil(4).max(1_024);
            fiss_rate
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(blk, dst)| {
                    let i0 = blk * chunk;
                    for (k, out) in dst.iter_mut().enumerate() {
                        *out = compute_cell_fiss(i0 + k);
                    }
                });
            let chi = &self.chi;
            y.par_chunks_mut(dof_g).enumerate().for_each(|(g_dst, yg)| {
                if is_sp3 {
                    let (pairs, _) = yg.as_chunks_mut::<2>();
                    for (i, (&fr, out)) in
                        fiss_rate.iter().zip(pairs.iter_mut()).enumerate()
                    {
                        if fr == 0.0 {
                            out[0] = 0.0;
                            out[1] = 0.0;
                        } else {
                            let c = chi[i * ng + g_dst];
                            let q = c * fr;
                            out[0] = q;
                            out[1] = -2.0 * q;
                        }
                    }
                } else {
                    for (i, (&fr, out)) in fiss_rate.iter().zip(yg.iter_mut()).enumerate()
                    {
                        *out = if fr == 0.0 {
                            0.0
                        } else {
                            chi[i * ng + g_dst] * fr
                        };
                    }
                }
            });
        } else {
            for (i, out) in fiss_rate.iter_mut().enumerate() {
                *out = compute_cell_fiss(i);
            }
            y.fill(0.0);
            for (i, &fr) in fiss_rate.iter().enumerate() {
                if fr != 0.0 {
                    let base = i * ng;
                    for g_dst in 0..ng {
                        let c = self.chi[base + g_dst];
                        if c != 0.0 {
                            self.add_source_at(y, g_dst * dof_g, i, c * fr);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates `y = F * x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let mut y = vec![0.0_f64; self.total_dof()];
        let mut fiss_rate = vec![0.0_f64; self.n_cells];
        self.apply_f_into(x, &mut fiss_rate, &mut y)?;
        Ok(y)
    }

    /// Evaluates `y = F^T * x`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_f_transpose(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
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
    /// Returns [`NeutronicsError::InvalidInput`] if `family_idx` is out of range or `x.len()` mismatches.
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
    /// Returns [`NeutronicsError::InvalidInput`] if `x.len()` does not match `total_dof()`.
    pub fn apply_v_inv(&self, x: &[f64]) -> Result<Vec<f64>, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if x.len() != total {
            return Err(NeutronicsError::InvalidInput(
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

    /// Solves a single within-group system `M_{gg} x_g = rhs` (or transpose when `adjoint`) using
    /// `GMRES(m)` or right-preconditioned `BiCGSTAB` with automatic `GMRES(m)` fallback on breakdown.
    pub(super) fn solve_within_group_into(
        &self,
        group_adj: (bool, usize),
        rhs: &[f64],
        x0: Option<&[f64]>,
        tol: f64,
        ws: &mut NemKrylovScratch,
        out: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let (adjoint, g) = group_adj;
        let wg = if adjoint {
            &self.adjoint_parts()?.within_group[g]
        } else {
            &self.within_group[g]
        };
        let compact = if adjoint {
            None
        } else {
            self.compact_within.get(g).and_then(Option::as_ref)
        };
        let prec = &self.preconds[g];
        let n = rhs.len();
        let mut apply_a = |v: &[f64], y: &mut [f64]| {
            if let Some(c) = compact {
                c.matvec(v, y);
            } else {
                matvec_within_nem(wg, v, y);
            }
        };
        let mut apply_p = |r: &[f64], z: &mut [f64]| prec.apply(r, z);
        let max_restarts = (self.max_inner / self.gmres_restart.max(1)).max(4);
        match self.krylov_solver {
            NodalKrylovSolver::Gmres => {
                let gm = ws.ensure_gmres(n, self.gmres_restart);
                let iters = gmres_inplace(
                    n,
                    &mut apply_a,
                    &mut apply_p,
                    rhs,
                    x0,
                    GmresParams::with_roundoff_stagnation(
                        self.gmres_restart,
                        tol,
                        max_restarts,
                    ),
                    gm,
                )?;
                out[..n].copy_from_slice(&gm.x[..n]);
                Ok(iters)
            }
            NodalKrylovSolver::BiCgStab => {
                match bicgstab_nem_inplace(
                    n,
                    &mut apply_a,
                    &mut apply_p,
                    rhs,
                    x0,
                    BicgParams {
                        tol,
                        max_iter: self.max_inner,
                    },
                    &mut ws.bicg,
                ) {
                    Ok(iters) => {
                        out[..n].copy_from_slice(&ws.bicg.x[..n]);
                        Ok(iters)
                    }
                    Err(NeutronicsError::NonConverged(_)) => {
                        let gm = ws.ensure_gmres(n, self.gmres_restart);
                        let iters = gmres_inplace(
                            n,
                            &mut apply_a,
                            &mut apply_p,
                            rhs,
                            x0,
                            GmresParams::with_roundoff_stagnation(
                                self.gmres_restart,
                                tol,
                                max_restarts,
                            ),
                            gm,
                        )?;
                        out[..n].copy_from_slice(&gm.x[..n]);
                        Ok(iters)
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }

    /// Solves the full multi-group scattering system `M x = rhs` (or `M^T x = rhs`) via
    /// Gauss-Seidel group sweeps (single down-scatter pass when upscatter is absent, up to `120`
    /// sweeps otherwise) reusing `ws`.
    #[allow(
        clippy::too_many_lines,
        reason = "multigroup Gauss-Seidel/upscatter sweep with direct downscatter fast path"
    )]
    pub(super) fn solve_group_sweep_into(
        &self,
        adjoint: bool,
        rhs: &[f64],
        inner_tol: f64,
        x_init: Option<&[f64]>,
        ws: &mut NemSweepWorkspace,
        x: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let total = self.total_dof();
        if rhs.len() != total || x.len() != total {
            return Err(NeutronicsError::InvalidInput(
                "nodal group sweep rhs length mismatch".to_string(),
            ));
        }
        if !self.allow_upscatter && self.has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let upscat_active = self.allow_upscatter && self.has_upscatter;
        let b_norm = if upscat_active {
            let bn = par_dot(rhs, rhs).sqrt();
            if !bn.is_finite() {
                return Err(NeutronicsError::InvalidInput(
                    "nodal group sweep rhs contains non-finite value".to_string(),
                ));
            }
            if bn == 0.0 {
                x.fill(0.0);
                return Ok(0);
            }
            bn
        } else {
            1.0
        };
        let flat = if adjoint {
            &self.adjoint_parts()?.scat_flat
        } else {
            &self.scat_flat
        };
        let upscat_tol = inner_tol;
        let within_tol = if upscat_active {
            (upscat_tol * 0.25).max(1.0e-14)
        } else {
            inner_tol
        };
        let max_sweeps = if upscat_active { 120 } else { 1 };
        let nc = self.n_cells;
        let ng = self.n_groups;
        ws.ensure_phi0_cell(nc * ng);
        if upscat_active {
            match x_init {
                Some(init) if init.len() == total => x.copy_from_slice(init),
                _ => x.fill(0.0),
            }
            // Populate initial group-major scalar flux for all groups before upscatter sweeps.
            fill_phi0_grp_all(self.mode, nc, ng, x, &mut ws.phi0_cell);
        }

        let mut total_krylov_iters = 0_usize;
        for sweep in 0..max_sweeps {
            let mut max_delta = 0.0_f64;
            let mut max_norm = 0.0_f64;
            let start_step = if sweep == 0 || !upscat_active || adjoint {
                0
            } else {
                self.first_upscatter_group.min(ng)
            };
            for step in start_step..ng {
                let g = if adjoint {
                    reverse_group_index(ng, step)
                } else {
                    step
                };
                let g_off = g * dof_g;
                self.build_group_rhs_cached(
                    flat,
                    g,
                    &rhs[g_off..g_off + dof_g],
                    &ws.phi0_cell,
                    &mut ws.group_rhs,
                );
                if upscat_active {
                    let x0 = if x_init.is_some() || sweep > 0 {
                        Some(&x[g_off..g_off + dof_g])
                    } else {
                        None
                    };
                    total_krylov_iters += self.solve_within_group_into(
                        (adjoint, g),
                        &ws.group_rhs,
                        x0,
                        within_tol,
                        &mut ws.krylov,
                        &mut ws.sol_g,
                    )?;
                    let x_g = &mut x[g_off..g_off + dof_g];
                    for (&sk, &xk) in ws.sol_g.iter().zip(x_g.iter()) {
                        max_delta = max_delta.max((sk - xk).abs());
                        max_norm = max_norm.max(sk.abs());
                    }
                    x_g.copy_from_slice(&ws.sol_g);
                    update_phi0_grp(
                        self.mode,
                        nc,
                        &ws.sol_g,
                        &mut ws.phi0_cell[g * nc..(g + 1) * nc],
                    );
                } else {
                    let x0 = x_init
                        .filter(|init| init.len() == total)
                        .map(|init| &init[g_off..g_off + dof_g]);
                    let x_g = &mut x[g_off..g_off + dof_g];
                    total_krylov_iters += self.solve_within_group_into(
                        (adjoint, g),
                        &ws.group_rhs,
                        x0,
                        within_tol,
                        &mut ws.krylov,
                        x_g,
                    )?;
                    update_phi0_grp(
                        self.mode,
                        nc,
                        x_g,
                        &mut ws.phi0_cell[g * nc..(g + 1) * nc],
                    );
                }
            }
            if !upscat_active {
                return Ok(total_krylov_iters);
            }
            if max_delta <= upscat_tol * max_norm.max(1.0) {
                let res_vec = if adjoint {
                    self.apply_m_transpose(x)?
                } else {
                    self.apply_m(x)?
                };
                let res_norm = rhs
                    .iter()
                    .zip(&res_vec)
                    .map(|(bi, yi)| (bi - yi).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if res_norm <= upscat_tol * 4.0 * b_norm {
                    return Ok(total_krylov_iters);
                }
            }
        }
        Err(NeutronicsError::NonConverged(
            "nodal upscatter sweep did not converge".to_string(),
        ))
    }

    /// Solves the within-group linear system `M_{gg} phi_g = rhs_g + sum_{g'<g} S_{g<-g'} phi_{g'}`
    /// in-place for a sorted ascending subset `active_groups` (fast down-scatter only, `!has_upscatter`),
    /// reusing and updating `ws.phi0_cell` from the preceding full sweep.
    pub(super) fn solve_group_subset_into(
        &self,
        active_groups: &[usize],
        rhs: &[f64],
        inner_tol: f64,
        ws: &mut NemSweepWorkspace,
        x: &mut [f64],
    ) -> Result<usize, NeutronicsError> {
        let dof_g = self.dof_per_group();
        let nc = self.n_cells;
        let ng = self.n_groups;
        ws.ensure_phi0_cell(nc * ng);
        let mut total_iters = 0_usize;
        for &g in active_groups {
            let g_off = g * dof_g;
            self.build_group_rhs_cached(
                &self.scat_flat,
                g,
                &rhs[g_off..g_off + dof_g],
                &ws.phi0_cell,
                &mut ws.group_rhs,
            );
            let x_g = &mut x[g_off..g_off + dof_g];
            total_iters += self.solve_within_group_into(
                (false, g),
                &ws.group_rhs,
                Some(x_g),
                inner_tol,
                &mut ws.krylov,
                &mut ws.sol_g,
            )?;
            x_g.copy_from_slice(&ws.sol_g);
            update_phi0_grp(self.mode, nc, x_g, &mut ws.phi0_cell[g * nc..(g + 1) * nc]);
        }
        Ok(total_iters)
    }

    /// Fused parallel `group_rhs = rhs_g + V * sum_{g' != g} Sig_s(g' -> g) phi0_{g'}` (eliminates
    /// a serial `1.6 MB` copy per group and uses contiguous scattering rows when available).
    #[allow(
        clippy::too_many_lines,
        reason = "fused parallel group-RHS copy and L1-tiled in-scatter accumulation"
    )]
    pub(super) fn build_group_rhs_cached(
        &self,
        flat: &FlatScatter,
        g: usize,
        rhs_g: &[f64],
        phi0_grp: &[f64],
        group_rhs: &mut [f64],
    ) {
        if flat.other.is_empty() {
            group_rhs.copy_from_slice(rhs_g);
            return;
        }
        let nc = self.n_cells;
        let ng = self.n_groups;
        let vols = &self.cell_volumes;
        match self.mode {
            TransportMode::TransportSp3 => {
                let (rhs_pairs, _) = group_rhs.as_chunks_mut::<2>();
                let (src_pairs, _) = rhs_g.as_chunks::<2>();
                if nc >= 8_192 {
                    rhs_pairs
                        .par_chunks_mut(256)
                        .zip(src_pairs.par_chunks(256))
                        .enumerate()
                        .for_each(|(blk, (chunk, src_chunk))| {
                            let i0 = blk * 256;
                            for (k, (out, &src)) in
                                chunk.iter_mut().zip(src_chunk.iter()).enumerate()
                            {
                                let i = i0 + k;
                                let (others, vals) = flat.row(i, g, ng);
                                let mut in_scat = 0.0_f64;
                                for (&other, &v) in others.iter().zip(vals) {
                                    in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                                }
                                let q = vols[i] * in_scat;
                                out[0] = src[0] + q;
                                out[1] = src[1] - 2.0 * q;
                            }
                        });
                } else {
                    for (i, ((out, &src), &vol)) in rhs_pairs
                        .iter_mut()
                        .zip(src_pairs.iter())
                        .zip(vols.iter())
                        .enumerate()
                    {
                        let (others, vals) = flat.row(i, g, ng);
                        let mut in_scat = 0.0_f64;
                        for (&other, &v) in others.iter().zip(vals) {
                            in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                        }
                        let q = vol * in_scat;
                        out[0] = src[0] + q;
                        out[1] = src[1] - 2.0 * q;
                    }
                }
            }
            TransportMode::DiffusionP1 => {
                for (i, ((out, &src), &vol)) in group_rhs
                    .iter_mut()
                    .zip(rhs_g.iter())
                    .zip(vols.iter())
                    .enumerate()
                {
                    let (others, vals) = flat.row(i, g, ng);
                    let mut in_scat = 0.0_f64;
                    for (&other, &v) in others.iter().zip(vals) {
                        in_scat += v * phi0_grp[u32_to_usize(other) * nc + i];
                    }
                    *out = src + vol * in_scat;
                }
            }
        }
    }
}

// - functions section                                                                - //

/// Populates group-major scalar flux `phi0_grp[g * nc + cell]` for all groups in parallel.
pub(super) fn fill_phi0_grp_all(
    mode: TransportMode,
    nc: usize,
    ng: usize,
    x: &[f64],
    phi0_grp: &mut [f64],
) {
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    phi0_grp[..nc * ng]
        .par_chunks_mut(nc)
        .enumerate()
        .for_each(|(g, dst)| {
            let xg = &x[g * dof_g..(g + 1) * dof_g];
            update_phi0_grp(mode, nc, xg, dst);
        });
}

/// Extracts physical scalar flux `phi_0` for one group into `dst[..nc]` (`phi0_hat - 2 * phi2`
/// in `SP3`), parallelized in `4_096`-cell chunks when `nc >= 8_192`.
pub(super) fn update_phi0_grp(
    mode: TransportMode,
    nc: usize,
    sol_g: &[f64],
    dst: &mut [f64],
) {
    match mode {
        TransportMode::TransportSp3 => {
            let (pairs, _) = sol_g.as_chunks::<2>();
            if nc >= 8_192 {
                dst[..nc]
                    .par_chunks_mut(4_096)
                    .zip(pairs[..nc].par_chunks(4_096))
                    .for_each(|(dc, pc)| {
                        for (out, p) in dc.iter_mut().zip(pc.iter()) {
                            *out = p[0] - 2.0 * p[1];
                        }
                    });
            } else {
                for (out, p) in dst[..nc].iter_mut().zip(pairs.iter()) {
                    *out = p[0] - 2.0 * p[1];
                }
            }
        }
        TransportMode::DiffusionP1 => {
            dst[..nc].copy_from_slice(&sol_g[..nc]);
        }
    }
}

/// Dispatches `y = op * x` to `sp3_matvec` or `p1_matvec`.
pub(super) fn matvec_within_nem(op: &WithinGroupOperator, x: &[f64], y: &mut [f64]) {
    match op {
        WithinGroupOperator::Sp3(m) => sp3_matvec(m, x, y),
        WithinGroupOperator::P1(m) => p1_matvec(m, x, y),
    }
}

// - structures section                                                               - //

/// Reusable length-`n` work vectors for zero-allocation right-preconditioned `BiCGSTAB`.
pub(super) struct NemBicgScratch {
    pub(super) x: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) r_hat: Vec<f64>,
    pub(super) p: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) v: Vec<f64>,
    pub(super) s: Vec<f64>,
    pub(super) z: Vec<f64>,
    pub(super) t: Vec<f64>,
}

impl NemBicgScratch {
    // constructors
    /// Allocates nine length-`n` zero-initialized work vectors for `BiCGSTAB`.
    pub(super) fn new(n: usize) -> Self {
        Self {
            x: vec![0.0_f64; n],
            r: vec![0.0_f64; n],
            r_hat: vec![0.0_f64; n],
            p: vec![0.0_f64; n],
            y: vec![0.0_f64; n],
            v: vec![0.0_f64; n],
            s: vec![0.0_f64; n],
            z: vec![0.0_f64; n],
            t: vec![0.0_f64; n],
        }
    }
}

/// Combined within-group Krylov scratch allocating `GMRES(m)` storage lazily on fallback/selection.
pub(super) struct NemKrylovScratch {
    pub(super) bicg: NemBicgScratch,
    pub(super) gmres: Option<GmresScratch>,
}

impl NemKrylovScratch {
    // constructors
    /// Initializes `BiCGSTAB` buffers of length `n` with `GMRES(m)` storage deferred until needed.
    pub(super) fn new(n: usize) -> Self {
        Self {
            bicg: NemBicgScratch::new(n),
            gmres: None,
        }
    }

    // functions
    /// Ensures the lazy `GMRES(m)` scratch holds at least length `n` and restart capacity `restart`.
    pub(super) fn ensure_gmres(&mut self, n: usize, restart: usize) -> &mut GmresScratch {
        let m_cap = restart.min(n).max(1);
        let rebuild = self
            .gmres
            .as_ref()
            .is_none_or(|g| g.x.len() < n || g.m_cap < m_cap);
        if rebuild {
            self.gmres = Some(GmresScratch::new(n, m_cap));
        }
        self.gmres
            .get_or_insert_with(|| GmresScratch::new(n, m_cap))
    }
}

/// Per-sweep scratch buffers holding Krylov state, group RHS/solution, and group-major `phi0_cell`.
pub(super) struct NemSweepWorkspace {
    pub(super) krylov: NemKrylovScratch,
    pub(super) group_rhs: Vec<f64>,
    pub(super) sol_g: Vec<f64>,
    pub(super) phi0_cell: Vec<f64>,
}

impl NemSweepWorkspace {
    // constructors
    /// Allocates per-group scratch buffers sized to `dof_g`.
    pub(super) fn new(dof_g: usize) -> Self {
        Self {
            krylov: NemKrylovScratch::new(dof_g),
            group_rhs: vec![0.0_f64; dof_g],
            sol_g: vec![0.0_f64; dof_g],
            phi0_cell: Vec::new(),
        }
    }

    // functions
    pub(super) fn ensure_phi0_cell(&mut self, len: usize) {
        if self.phi0_cell.len() < len {
            self.phi0_cell.resize(len, 0.0);
        }
    }
}

// - functions section                                                                - //

/// Deterministic 4-slab parallel dot product matching `dot` precision without thread-order jitter.
pub(super) fn par_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 65_536 {
        return dot(&a[..n], &b[..n]);
    }
    // Fixed 4-slab split + ordered final sum keeps floating-point associativity deterministic
    // regardless of Rayon worker scheduling.
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    a[..n]
        .par_chunks(chunk)
        .zip(b[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|((ac, bc), p_out)| {
            *p_out = dot(ac, bc);
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel fused `r = b - v`, `r_hat = r`, `p = r` returning `r . r`
/// (eliminates two serial 1.6 MB copies and duplicate residual pass on `BiCGSTAB` entry).
pub(super) fn bicg_init_r_rhat_p(
    n: usize,
    b: &[f64],
    v: &[f64],
    r: &mut [f64],
    r_hat: &mut [f64],
    p: &mut [f64],
) -> f64 {
    if n < 65_536 {
        let mut rr = 0.0_f64;
        for i in 0..n {
            let val = b[i] - v[i];
            r[i] = val;
            r_hat[i] = val;
            p[i] = val;
            rr += val * val;
        }
        return rr;
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    r[..n]
        .par_chunks_mut(chunk)
        .zip(r_hat[..n].par_chunks_mut(chunk))
        .zip(p[..n].par_chunks_mut(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .enumerate()
        .for_each(|(blk, (((rc, rhc), pc), p_out))| {
            let off = blk * chunk;
            let len = rc.len();
            let bc = &b[off..off + len];
            let vc = &v[off..off + len];
            let mut acc = 0.0_f64;
            for i in 0..len {
                let val = bc[i] - vc[i];
                rc[i] = val;
                rhc[i] = val;
                pc[i] = val;
                acc += val * val;
            }
            *p_out = acc;
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel `BiCGSTAB` fused `s = r - alpha * v` returning `s . s`.
pub(super) fn bicg_s_and_ss(
    n: usize,
    r: &[f64],
    v: &[f64],
    alpha: f64,
    s: &mut [f64],
) -> f64 {
    if n < 65_536 {
        let mut ss = 0.0_f64;
        for ((sk, &rk), &vk) in s[..n].iter_mut().zip(&r[..n]).zip(&v[..n]) {
            let val = rk - alpha * vk;
            *sk = val;
            ss += val * val;
        }
        return ss;
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [0.0_f64; 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    s[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|(((sc, rc), vc), p_out)| {
            let mut acc = 0.0_f64;
            for ((sk, &rk), &vk) in sc.iter_mut().zip(rc).zip(vc) {
                let val = rk - alpha * vk;
                *sk = val;
                acc += val * val;
            }
            *p_out = acc;
        });
    part[..n_slabs].iter().sum()
}

/// Deterministic 4-slab parallel fused `(t.t, t.s)`.
pub(super) fn bicg_tt_ts(n: usize, t: &[f64], s: &[f64]) -> (f64, f64) {
    if n < 65_536 {
        let mut tt = 0.0_f64;
        let mut ts = 0.0_f64;
        for (&tk, &sk) in t[..n].iter().zip(&s[..n]) {
            tt += tk * tk;
            ts += tk * sk;
        }
        return (tt, ts);
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [(0.0_f64, 0.0_f64); 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    t[..n]
        .par_chunks(chunk)
        .zip(s[..n].par_chunks(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .for_each(|((tc, sc), p_out)| {
            let mut ltt = 0.0_f64;
            let mut lts = 0.0_f64;
            for (&tk, &sk) in tc.iter().zip(sc) {
                ltt += tk * tk;
                lts += tk * sk;
            }
            *p_out = (ltt, lts);
        });
    let mut tt = 0.0_f64;
    let mut ts = 0.0_f64;
    for &(ltt, lts) in &part[..n_slabs] {
        tt += ltt;
        ts += lts;
    }
    (tt, ts)
}

/// Deterministic 4-slab parallel fused `x += alpha*y + omega*z`, `r = s - omega*t`, returning `(r.r, r_hat.r)`.
pub(super) fn bicg_xr_and_dots(
    n: usize,
    alpha: f64,
    omega: f64,
    r_hat: &[f64],
    u: XrUpdate<'_>,
) -> (f64, f64) {
    let XrUpdate { x, r, s, y, z, t } = u;
    if n < 65_536 {
        let mut rr = 0.0_f64;
        let mut rho = 0.0_f64;
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            let ri = s[i] - omega * t[i];
            r[i] = ri;
            rr += ri * ri;
            rho += r_hat[i] * ri;
        }
        return (rr, rho);
    }
    let chunk = n.div_ceil(4).max(4_096);
    let mut part = [(0.0_f64, 0.0_f64); 4];
    let n_slabs = n.div_ceil(chunk).min(4);
    x[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks_mut(chunk))
        .zip(part[..n_slabs].par_iter_mut())
        .enumerate()
        .for_each(|(blk, ((xc, rc), p_out))| {
            let off = blk * chunk;
            let len = xc.len();
            let yc = &y[off..off + len];
            let zc = &z[off..off + len];
            let sc = &s[off..off + len];
            let tc = &t[off..off + len];
            let rhc = &r_hat[off..off + len];
            let mut lrr = 0.0_f64;
            let mut lrho = 0.0_f64;
            for i in 0..len {
                xc[i] += alpha * yc[i] + omega * zc[i];
                let ri = sc[i] - omega * tc[i];
                rc[i] = ri;
                lrr += ri * ri;
                lrho += rhc[i] * ri;
            }
            *p_out = (lrr, lrho);
        });
    let mut rr = 0.0_f64;
    let mut rho = 0.0_f64;
    for &(lrr, lrho) in &part[..n_slabs] {
        rr += lrr;
        rho += lrho;
    }
    (rr, rho)
}

/// Parallel `BiCGSTAB` search-direction update `p = r + beta * (p - omega * v)`.
pub(super) fn bicg_update_p(
    n: usize,
    beta: f64,
    omega: f64,
    r: &[f64],
    v: &[f64],
    p: &mut [f64],
) {
    if n < 65_536 {
        for ((pk, &rk), &vk) in p[..n].iter_mut().zip(&r[..n]).zip(&v[..n]) {
            *pk = rk + beta * (*pk - omega * vk);
        }
        return;
    }
    let chunk = n.div_ceil(rayon::current_num_threads().max(1)).max(4_096);
    p[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .for_each(|((pc, rc), vc)| {
            for ((pk, &rk), &vk) in pc.iter_mut().zip(rc).zip(vc) {
                *pk = rk + beta * (*pk - omega * vk);
            }
        });
}

/// Zero-allocation right-preconditioned `BiCGSTAB` solving `A x = b` in place into `ws.x`,
/// returning iteration count or [`NeutronicsError::NonConverged`] on breakdown/stagnation.
pub(super) fn bicgstab_nem_inplace<FMat, FPrec>(
    n: usize,
    apply_a: &mut FMat,
    apply_prec: &mut FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    params: BicgParams,
    ws: &mut NemBicgScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let (tol, max_iter) = (params.tol, params.max_iter);
    let b_norm = par_dot(&b[..n], &b[..n]).sqrt();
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
    let mut rho_old =
        bicg_init_r_rhat_p(n, b, &ws.v, &mut ws.r, &mut ws.r_hat, &mut ws.p);
    if rho_old.sqrt() <= abs_tol {
        return Ok(0);
    }

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        apply_prec(&ws.p[..n], &mut ws.y[..n]);
        apply_a(&ws.y[..n], &mut ws.v[..n]);
        let denom = par_dot(&ws.r_hat[..n], &ws.v[..n]);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        let ss = bicg_s_and_ss(n, &ws.r, &ws.v, alpha, &mut ws.s);
        if ss.sqrt() <= abs_tol {
            for (xk, &yk) in ws.x[..n].iter_mut().zip(&ws.y[..n]) {
                *xk += alpha * yk;
            }
            return Ok(iter + 1);
        }

        apply_prec(&ws.s[..n], &mut ws.z[..n]);
        apply_a(&ws.z[..n], &mut ws.t[..n]);
        let (tt, ts) = bicg_tt_ts(n, &ws.t, &ws.s);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = ts / tt;
        let (rr_new, rho_new) = bicg_xr_and_dots(
            n,
            alpha,
            omega,
            &ws.r_hat,
            XrUpdate {
                x: &mut ws.x,
                r: &mut ws.r,
                s: &ws.s,
                y: &ws.y,
                z: &ws.z,
                t: &ws.t,
            },
        );
        let r_norm = rr_new.sqrt();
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
        let beta = (rho_new / rho_old) * (alpha / omega);
        bicg_update_p(n, beta, omega, &ws.r, &ws.v, &mut ws.p);
        rho_old = rho_new;
    }
    Err(NeutronicsError::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

/// Computes core-wide effective kinetics parameters from forward & adjoint nodal eigenvectors.
///
/// # Errors
/// Returns [`NeutronicsError`] if flux lengths mismatch `op` or `<Phi_adj, F Phi>` vanishes.
pub fn compute_nodal_kinetics_params(
    op: &NodalOperator,
    phi_fwd: &FluxVec,
    phi_adj: &FluxVec,
) -> Result<KineticsParams, NeutronicsError> {
    let total = op.total_dof();
    if phi_fwd.0.len() != total || phi_adj.0.len() != total {
        return Err(NeutronicsError::InvalidInput(
            "nodal kinetics flux length mismatch".to_string(),
        ));
    }
    let f_phi = op.apply_f(&phi_fwd.0)?;
    let denom = dot(&phi_adj.0, &f_phi);
    if !denom.is_finite() || denom.abs() <= 1.0e-30 {
        return Err(NeutronicsError::InvalidInput(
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

// - structures section                                                               - //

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

// - functions section                                                                - //

/// Configuration of the next `D_hat` update: smoothly ramps `d_hat_damping` toward `1.0` once the
/// previous update's residual drops below `max(d_hat_release_res, 0.25)` over one decade (while
/// per-face adaptive damping keeps oscillating faces damped individually).
pub(super) fn dhat_update_config(
    cfg: &TrigonalNemConfig,
    prev_residual: f64,
) -> TrigonalNemConfig {
    let mut eff = *cfg;
    let start_res = cfg.d_hat_release_res.max(0.25);
    if prev_residual <= start_res && cfg.d_hat_release_res > 0.0 {
        let ratio = (start_res / prev_residual.max(1.0e-30)).max(1.0);
        let t = (ratio.log10() * 0.8).clamp(0.0, 1.0);
        eff.d_hat_damping = cfg.d_hat_damping + (1.0 - cfg.d_hat_damping) * t;
    }
    eff
}
