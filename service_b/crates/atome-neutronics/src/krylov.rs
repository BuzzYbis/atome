// SPDX-License-Identifier: MIT

//! Within-group Krylov solvers (`PCG` with `IC(0)` / Block-Jacobi, `GMRES(m)`, `BiCGSTAB`)
//! and Eisenstat-Walker adaptive inner forcing (`ATOME-SPEC-02` Sec. 2.2).

use crate::NeutronicsError;
use std::cmp::Ordering;
use std::time::Instant;

use atome_data::{Bsr2x2MatrixF64, CsrMatrixF64};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::split::validate_strict_split;
use rayon::prelude::*;

use crate::envelope::BlockEnvelopeCholesky;
use crate::ndchol::{BlockNdCholesky, ExactFactor, exact_factor};

// - constants section                                                                - //

/// Cell count above which `SP3`/`P1` matvecs and slab-parallel `IC(0)` split across threads.
pub(crate) const PAR_CELL_THRESHOLD: usize = 8_192;
/// Vector length above which `PCG` `axpy`/norm2 and direction updates run in parallel chunks.
const PAR_VEC_THRESHOLD: usize = 65_536;
/// Upper bound on parallel vector-kernel slabs (sizes stack-allocated partial-sum arrays).
const MAX_PAR_SLABS: usize = 8;

/// Fixed parallel slab count independent of `rayon::current_num_threads()` so IC(0) and
/// parallel reduction trees are strictly thread-invariant (`docs/FP_DETERMINISM.md`).
const FIXED_PAR_SLABS: usize = 4;

// - functions section                                                                - //

/// Returns the fixed thread-invariant slab count used by parallel `IC(0)` and reductions.
fn parallel_slab_count() -> usize {
    FIXED_PAR_SLABS
}

/// Computes `y = A * x` on flat 2-component unknowns `[phi0_hat_0, phi2_0, ...]`, parallelizing
/// across cell chunks for large meshes (`nc >= 8192`).
///
/// # Panics
/// Panics if `x.len() != 2 * n_cells` or `y.len() != 2 * n_cells`.
pub fn sp3_matvec(mat: &Bsr2x2MatrixF64, x: &[f64], y: &mut [f64]) {
    let nc = u32_to_usize(mat.n_cells);
    if nc < PAR_CELL_THRESHOLD {
        mat.matvec(x, y);
        return;
    }
    let (x_pairs, x_rem) = x.as_chunks::<2>();
    let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
    assert!(
        x_rem.is_empty()
            && y_rem.is_empty()
            && x_pairs.len() == nc
            && y_pairs.len() == nc
    );
    let chunk_cells = nc.div_ceil(parallel_slab_count()).max(2048);
    y_pairs
        .par_chunks_mut(chunk_cells)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_cells;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(&mat.indptr, r);
                let cols = &mat.indices[start..end];
                let blks = &mat.blocks[start..end];
                let mut acc0 = 0.0;
                let mut acc1 = 0.0;
                for (&col, b) in cols.iter().zip(blks.iter()) {
                    let xv = x_pairs[u32_to_usize(col)];
                    acc0 += b[0] * xv[0] + b[1] * xv[1];
                    acc1 += b[2] * xv[0] + b[3] * xv[1];
                }
                y_out[0] = acc0;
                y_out[1] = acc1;
            }
        });
}

/// Computes `y = A * x` on scalar CSR unknowns, parallelizing across row chunks for large meshes (`n >= 8192`).
///
/// # Panics
/// Panics if `x.len() != n_cols` or `y.len() != n_rows`.
pub fn p1_matvec(mat: &CsrMatrixF64, x: &[f64], y: &mut [f64]) {
    let nr = u32_to_usize(mat.n_rows);
    let nc = u32_to_usize(mat.n_cols);
    if nr < PAR_CELL_THRESHOLD {
        mat.matvec(x, y);
        return;
    }
    assert_eq!(x.len(), nc);
    assert_eq!(y.len(), nr);
    let chunk_rows = nr.div_ceil(parallel_slab_count()).max(2048);
    y.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(blk_idx, y_chunk)| {
            let r_start = blk_idx * chunk_rows;
            for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let (start, end) = csr_row_range(&mat.indptr, r);
                let cols = &mat.indices[start..end];
                let vals = &mat.values[start..end];
                let mut acc = 0.0;
                for (&col, &val) in cols.iter().zip(vals.iter()) {
                    acc += val * x[u32_to_usize(col)];
                }
                *y_out = acc;
            }
        });
}

/// Row-range kernel `y_r = (A x)_r` returning the partial dot product `sum_r x_r . y_r`.
#[inline]
fn bsr_rows_matvec_dot(
    mat: &Bsr2x2MatrixF64,
    x_pairs: &[[f64; 2]],
    y_chunk: &mut [[f64; 2]],
    r_start: usize,
) -> f64 {
    let mut d = 0.0_f64;
    let indptr = &mat.indptr;
    let indices = &mat.indices;
    let blocks = &mat.blocks;
    assert!(indptr.len() > r_start + y_chunk.len());
    let mut start = u32_to_usize(indptr[r_start]);
    for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
        let r = r_start + local_r;
        let end = u32_to_usize(indptr[r + 1]);
        let cols = &indices[start..end];
        let blks = &blocks[start..end];
        start = end;
        let mut acc0 = 0.0;
        let mut acc1 = 0.0;
        for (&col, b) in cols.iter().zip(blks.iter()) {
            let xv = x_pairs[u32_to_usize(col)];
            acc0 += b[0] * xv[0] + b[1] * xv[1];
            acc1 += b[2] * xv[0] + b[3] * xv[1];
        }
        *y_out = [acc0, acc1];
        let xr = x_pairs[r];
        d += xr[0] * acc0 + xr[1] * acc1;
    }
    d
}

/// Computes `y = A * x` and returns `x . y` in the same pass (fused PCG curvature `p^T A p`),
/// with a deterministic fixed-chunk reduction on large meshes.
///
/// # Panics
/// Panics if `x.len() != 2 * n_cells` or `y.len() != 2 * n_cells`.
pub(crate) fn sp3_matvec_dot(mat: &Bsr2x2MatrixF64, x: &[f64], y: &mut [f64]) -> f64 {
    let nc = u32_to_usize(mat.n_cells);
    let (x_pairs, x_rem) = x.as_chunks::<2>();
    let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
    assert!(
        x_rem.is_empty()
            && y_rem.is_empty()
            && x_pairs.len() == nc
            && y_pairs.len() == nc
    );
    if nc < PAR_CELL_THRESHOLD {
        return bsr_rows_matvec_dot(mat, x_pairs, y_pairs, 0);
    }
    let chunk_cells = nc.div_ceil(parallel_slab_count()).max(2048);
    let n_slabs = nc.div_ceil(chunk_cells);
    if n_slabs <= MAX_PAR_SLABS {
        let mut partial = [0.0_f64; MAX_PAR_SLABS];
        y_pairs
            .par_chunks_mut(chunk_cells)
            .zip(partial[..n_slabs].par_iter_mut())
            .enumerate()
            .for_each(|(blk_idx, (y_chunk, p_out))| {
                *p_out =
                    bsr_rows_matvec_dot(mat, x_pairs, y_chunk, blk_idx * chunk_cells);
            });
        return partial[..n_slabs].iter().sum();
    }
    let partial: Vec<f64> = y_pairs
        .par_chunks_mut(chunk_cells)
        .enumerate()
        .map(|(blk_idx, y_chunk)| {
            bsr_rows_matvec_dot(mat, x_pairs, y_chunk, blk_idx * chunk_cells)
        })
        .collect();
    partial.into_iter().sum()
}

/// Row-range kernel `y_r = (A x)_r` returning the partial dot product `sum_r x_r y_r`.
#[inline]
fn csr_rows_matvec_dot(
    mat: &CsrMatrixF64,
    x: &[f64],
    y_chunk: &mut [f64],
    r_start: usize,
) -> f64 {
    let mut d = 0.0_f64;
    let indptr = &mat.indptr;
    let indices = &mat.indices;
    let values = &mat.values;
    assert!(indptr.len() > r_start + y_chunk.len());
    let mut start = u32_to_usize(indptr[r_start]);
    for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
        let r = r_start + local_r;
        let end = u32_to_usize(indptr[r + 1]);
        let cols = &indices[start..end];
        let vals = &values[start..end];
        start = end;
        let mut acc = 0.0;
        for (&col, &val) in cols.iter().zip(vals.iter()) {
            acc += val * x[u32_to_usize(col)];
        }
        *y_out = acc;
        d += x[r] * acc;
    }
    d
}

/// Computes `y = A * x` and returns `x . y` in the same pass for square scalar CSR matrices.
///
/// # Panics
/// Panics if the matrix is not square or `x`/`y` lengths do not match its order.
pub(crate) fn p1_matvec_dot(mat: &CsrMatrixF64, x: &[f64], y: &mut [f64]) -> f64 {
    let nr = u32_to_usize(mat.n_rows);
    assert!(u32_to_usize(mat.n_cols) == nr && x.len() == nr && y.len() == nr);
    if nr < PAR_CELL_THRESHOLD {
        return csr_rows_matvec_dot(mat, x, y, 0);
    }
    let chunk_rows = nr.div_ceil(parallel_slab_count()).max(2048);
    let n_slabs = nr.div_ceil(chunk_rows);
    if n_slabs <= MAX_PAR_SLABS {
        let mut partial = [0.0_f64; MAX_PAR_SLABS];
        y.par_chunks_mut(chunk_rows)
            .zip(partial[..n_slabs].par_iter_mut())
            .enumerate()
            .for_each(|(blk_idx, (y_chunk, p_out))| {
                *p_out = csr_rows_matvec_dot(mat, x, y_chunk, blk_idx * chunk_rows);
            });
        return partial[..n_slabs].iter().sum();
    }
    let partial: Vec<f64> = y
        .par_chunks_mut(chunk_rows)
        .enumerate()
        .map(|(blk_idx, y_chunk)| {
            csr_rows_matvec_dot(mat, x, y_chunk, blk_idx * chunk_rows)
        })
        .collect();
    partial.into_iter().sum()
}

// - structures section                                                               - //

/// Read-only borrowed view of a `C18`-validated compact `SP3` within-group operator
/// (`4` diagonal entries per cell plus `2` diagonal entries per off-diagonal face coupling).
#[derive(Clone, Copy, Debug)]
pub struct CompactSp3View<'a> {
    /// Number of mesh cells.
    pub n_cells: usize,
    /// Contiguous `2x2` diagonal blocks `[n_cells][4]`.
    pub diag: &'a [[f64; 4]],
    /// Strict off-diagonal CSR row pointers (`n_cells + 1`).
    pub off_ptr: &'a [u32],
    /// Per-row split index separating lower (`col < r`) and upper (`col > r`) off-diagonals.
    pub lower_end: &'a [u32],
    /// Strict off-diagonal column indices (`n_off`).
    pub off_cols: &'a [u32],
    /// Contiguous off-diagonal `(phi0, phi2)` coupling pairs `[n_off][2]`.
    pub off_vals: &'a [[f64; 2]],
}

/// Compact `SP3` within-group operator: full 2x2 diagonal blocks plus the diagonal face-coupling
/// blocks `[-tau0, 0; 0, -5 tau2]` stored as two values (the FVM-SP3 interior faces never couple
/// `phi0` with `phi2`). Entries keep the BSR column order (lower, diagonal, upper), so products
/// are bitwise identical to [`Bsr2x2MatrixF64::matvec`] while streaming ~40 % fewer bytes.
#[derive(Clone, Debug)]
pub(crate) struct CompactSp3 {
    nc: usize,
    pub(crate) diag: Vec<[f64; 4]>,
    off_ptr: std::sync::Arc<[u32]>,
    lower_end: std::sync::Arc<[u32]>,
    off_cols: std::sync::Arc<[u32]>,
    off_vals: Vec<[f64; 2]>,
}

impl CompactSp3 {
    // constructors
    /// Constructs a compact `SP3` operator from prevalidated shared index arrays.
    pub(crate) fn from_prevalidated_parts(
        nc: usize,
        diag: Vec<[f64; 4]>,
        off_ptr: std::sync::Arc<[u32]>,
        lower_end: std::sync::Arc<[u32]>,
        off_cols: std::sync::Arc<[u32]>,
        off_vals: Vec<[f64; 2]>,
    ) -> Self {
        Self {
            nc,
            diag,
            off_ptr,
            lower_end,
            off_cols,
            off_vals,
        }
    }

    // functions
    /// Borrows this compact `SP3` operator as a zero-copy [`CompactSp3View`].
    pub(crate) fn as_view(&self) -> CompactSp3View<'_> {
        CompactSp3View {
            n_cells: self.nc,
            diag: &self.diag,
            off_ptr: &self.off_ptr,
            lower_end: &self.lower_end,
            off_cols: &self.off_cols,
            off_vals: &self.off_vals,
        }
    }

    /// Builds the compact form, reusing `pattern`'s `C18`-validated `Arc<[u32]>` index arrays when
    /// compatible and falling back to [`Self::try_from_bsr`] otherwise.
    pub(crate) fn from_bsr_with_shared_pattern(
        m: &Bsr2x2MatrixF64,
        pattern: &crate::sp3::MeshSparsityPattern,
    ) -> Result<Option<Self>, NeutronicsError> {
        if !pattern.compact_valid() {
            return Self::try_from_bsr(m);
        }
        let nc = u32_to_usize(m.n_cells);
        if nc != pattern.n_cells()
            || m.indptr.as_slice() != pattern.indptr()
            || m.indices.as_slice() != pattern.indices()
            || m.blocks.len() != m.indices.len()
        {
            return Self::try_from_bsr(m);
        }
        let off_ptr = pattern.compact_off_ptr_arc();
        let lower_end = pattern.compact_lower_end_arc();
        let off_cols = pattern.compact_off_cols_arc();
        let mut diag = Vec::with_capacity(nc);
        let mut off_vals = Vec::with_capacity(off_cols.len());
        for r in 0..nc {
            let (s, e) = csr_row_range(&m.indptr, r);
            let mut d = None;
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                if u32_to_usize(c) == r {
                    d = Some(*b);
                } else {
                    if b[1].to_bits() != 0 || b[2].to_bits() != 0 {
                        return Ok(None);
                    }
                    off_vals.push([b[0], b[3]]);
                }
            }
            let Some(d) = d else {
                return Ok(None);
            };
            diag.push(d);
        }
        if off_vals.len() != off_cols.len() {
            return Self::try_from_bsr(m);
        }
        Ok(Some(Self::from_prevalidated_parts(
            nc, diag, off_ptr, lower_end, off_cols, off_vals,
        )))
    }

    /// Builds the compact form, or `None` if any off-diagonal block couples the two moments or a
    /// diagonal block is missing (then the BSR kernels are used unchanged).
    pub(crate) fn try_from_bsr(
        m: &Bsr2x2MatrixF64,
    ) -> Result<Option<Self>, NeutronicsError> {
        let nc = u32_to_usize(m.n_cells);
        if m.indptr.len() != nc + 1 || m.blocks.len() != m.indices.len() {
            return Ok(None);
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
            let mut lower = usize_to_u32(off_cols.len())?;
            for (&c, b) in m.indices[s..e].iter().zip(m.blocks[s..e].iter()) {
                let cu = u32_to_usize(c);
                if cu == r {
                    d = Some(*b);
                    lower = usize_to_u32(off_cols.len())?;
                    continue;
                }
                if b[1].to_bits() != 0 || b[2].to_bits() != 0 {
                    return Ok(None);
                }
                if cu < r {
                    lower = usize_to_u32(off_cols.len() + 1)?;
                }
                off_cols.push(c);
                off_vals.push([b[0], b[3]]);
            }
            let Some(d) = d else {
                return Ok(None);
            };
            diag.push(d);
            lower_end.push(lower);
            off_ptr.push(usize_to_u32(off_cols.len())?);
        }
        // C18: every row splits at `lower_end` into columns `< r` then `> r` (no diagonal), so the
        // lower / diagonal / upper streaming order reproduces the BSR product. A pattern that
        // fails the check (unsorted or duplicated columns) keeps the BSR kernels.
        if !validate_strict_split(nc, &off_ptr, &off_cols, &lower_end) {
            return Ok(None);
        }
        Ok(Some(Self {
            nc,
            diag,
            off_ptr: std::sync::Arc::from(off_ptr),
            lower_end: std::sync::Arc::from(lower_end),
            off_cols: std::sync::Arc::from(off_cols),
            off_vals,
        }))
    }

    /// Row-range kernel `y_r = (A x)_r`, returning the partial dot `sum_r x_r . y_r`.
    #[inline]
    fn rows_matvec_dot(
        &self,
        x_pairs: &[[f64; 2]],
        y_chunk: &mut [[f64; 2]],
        r_start: usize,
    ) -> f64 {
        let mut dsum = 0.0_f64;
        let off_ptr = &self.off_ptr;
        let lower_end = &self.lower_end;
        let off_cols = &self.off_cols;
        let off_vals = &self.off_vals;
        let diag = &self.diag;
        assert!(off_ptr.len() > r_start + y_chunk.len());
        assert!(lower_end.len() >= r_start + y_chunk.len());
        assert!(diag.len() >= r_start + y_chunk.len());
        let mut s = u32_to_usize(off_ptr[r_start]);
        for (local_r, y_out) in y_chunk.iter_mut().enumerate() {
            let r = r_start + local_r;
            let m = u32_to_usize(lower_end[r]);
            let e = u32_to_usize(off_ptr[r + 1]);
            let mut acc0 = 0.0;
            let mut acc1 = 0.0;
            for (&c, v) in off_cols[s..m].iter().zip(off_vals[s..m].iter()) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[1];
            }
            let b = diag[r];
            let xr = x_pairs[r];
            acc0 += b[0] * xr[0] + b[1] * xr[1];
            acc1 += b[2] * xr[0] + b[3] * xr[1];
            for (&c, v) in off_cols[m..e].iter().zip(off_vals[m..e].iter()) {
                let xv = x_pairs[u32_to_usize(c)];
                acc0 += v[0] * xv[0];
                acc1 += v[1] * xv[1];
            }
            s = e;
            *y_out = [acc0, acc1];
            dsum += xr[0] * acc0 + xr[1] * acc1;
        }
        dsum
    }

    /// `y = A x` returning `x . y` (deterministic fixed-chunk reduction on large meshes).
    ///
    /// # Panics
    /// Panics if `x.len()` or `y.len()` differs from `2 * n_cells`.
    pub(crate) fn matvec_dot(&self, x: &[f64], y: &mut [f64]) -> f64 {
        let nc = self.nc;
        let (x_pairs, x_rem) = x.as_chunks::<2>();
        let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
        assert!(
            x_rem.is_empty()
                && y_rem.is_empty()
                && x_pairs.len() == nc
                && y_pairs.len() == nc
        );
        if nc < PAR_CELL_THRESHOLD {
            return self.rows_matvec_dot(x_pairs, y_pairs, 0);
        }
        let chunk_cells = nc.div_ceil(parallel_slab_count()).max(2048);
        let n_slabs = nc.div_ceil(chunk_cells);
        if n_slabs <= MAX_PAR_SLABS {
            let mut partial = [0.0_f64; MAX_PAR_SLABS];
            y_pairs
                .par_chunks_mut(chunk_cells)
                .zip(partial[..n_slabs].par_iter_mut())
                .enumerate()
                .for_each(|(blk_idx, (y_chunk, p_out))| {
                    *p_out =
                        self.rows_matvec_dot(x_pairs, y_chunk, blk_idx * chunk_cells);
                });
            return partial[..n_slabs].iter().sum();
        }
        let partial: Vec<f64> = y_pairs
            .par_chunks_mut(chunk_cells)
            .enumerate()
            .map(|(blk_idx, y_chunk)| {
                self.rows_matvec_dot(x_pairs, y_chunk, blk_idx * chunk_cells)
            })
            .collect();
        partial.into_iter().sum()
    }

    /// `y = A x`.
    ///
    /// # Panics
    /// Panics if `x.len()` or `y.len()` differs from `2 * n_cells`.
    pub(crate) fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let _ = self.matvec_dot(x, y);
    }
}

/// Wall-clock nanosecond and iteration counters accumulated inside within-group Krylov solves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KrylovProfile {
    /// Number of within-group Krylov linear solves invoked.
    pub calls: u64,
    /// Total inner Krylov iterations executed across all calls.
    pub iters: u64,
    /// Number of explicit residual refreshes triggered near convergence.
    pub residual_refreshes: u64,
    /// Cumulative nanoseconds spent inside sparse matrix-vector products (`matvec`).
    pub spmv_ns: u64,
    /// Cumulative nanoseconds spent applying preconditioners (`M^{-1} r`).
    pub precond_ns: u64,
    /// Cumulative nanoseconds in forward preconditioner sweep (`L y = r` or Jacobi).
    pub precond_fwd_ns: u64,
    /// Cumulative nanoseconds in backward preconditioner sweep (`L^T z = y`).
    pub precond_bwd_ns: u64,
    /// Cumulative nanoseconds spent in dot products and vector updates (`axpy`).
    pub vec_ns: u64,
    /// Cumulative nanoseconds spent in inner dot products (`dot`).
    pub dot_ns: u64,
    /// Cumulative nanoseconds spent in vector `axpy` and direction updates.
    pub axpy_ns: u64,
    /// Cumulative nanoseconds spent in exact residual refresh checks.
    pub refresh_ns: u64,
    /// Cumulative nanoseconds spent allocating buffers and forming initial residuals.
    pub alloc_init_ns: u64,
}

impl KrylovProfile {
    // functions
    /// Accumulates all counters from `other` into `self`.
    pub fn add_assign(&mut self, other: Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.iters = self.iters.saturating_add(other.iters);
        self.residual_refreshes = self
            .residual_refreshes
            .saturating_add(other.residual_refreshes);
        self.spmv_ns = self.spmv_ns.saturating_add(other.spmv_ns);
        self.precond_ns = self.precond_ns.saturating_add(other.precond_ns);
        self.precond_fwd_ns = self.precond_fwd_ns.saturating_add(other.precond_fwd_ns);
        self.precond_bwd_ns = self.precond_bwd_ns.saturating_add(other.precond_bwd_ns);
        self.vec_ns = self.vec_ns.saturating_add(other.vec_ns);
        self.dot_ns = self.dot_ns.saturating_add(other.dot_ns);
        self.axpy_ns = self.axpy_ns.saturating_add(other.axpy_ns);
        self.refresh_ns = self.refresh_ns.saturating_add(other.refresh_ns);
        self.alloc_init_ns = self.alloc_init_ns.saturating_add(other.alloc_init_ns);
    }

    /// Total profiled time summed across `spmv_ns`, `precond_ns`, `vec_ns`, `refresh_ns`, and `alloc_init_ns`.
    #[must_use]
    pub fn total_ns(&self) -> u64 {
        self.spmv_ns
            .saturating_add(self.precond_ns)
            .saturating_add(self.vec_ns)
            .saturating_add(self.refresh_ns)
            .saturating_add(self.alloc_init_ns)
    }
}

// - functions section                                                                - //

/// Returns elapsed nanoseconds since `t0`, saturating at `u64::MAX`.
#[inline]
pub(crate) fn elapsed_ns(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

// - enumerations section                                                             - //

/// Within-group preconditioner selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecondKind {
    /// Diagonal (scalar or 2x2 block) Jacobi preconditioner.
    BlockJacobi,
    /// Incomplete Cholesky with zero fill (`IC(0)`), falling back to Jacobi if unstable.
    Ic0,
    /// Exact reverse-Cuthill-McKee envelope Cholesky for small, low-bandwidth `SP3` operators
    /// (`n_cells <= 16384`, mean envelope width `<= 64` blocks), otherwise `IC(0)`. Intended for
    /// operators reused across many inner solves (eigenvalue / burnup / coupled TH loops).
    Auto,
}

// - functions section                                                                - //

/// Eisenstat-Walker adaptive inner forcing (`ATOME-SPEC-02` Sec. 2.2):
/// `eta_in = max(inner_floor, min(1e-2, 0.1 * outer_res))`.
#[inline]
#[must_use]
pub fn eisenstat_walker_tol(outer_res: f64, inner_floor: f64) -> f64 {
    let floor = if inner_floor.is_finite() && inner_floor > 0.0 {
        inner_floor
    } else {
        1.0e-12
    };
    if !outer_res.is_finite() || outer_res <= 0.0 {
        floor
    } else {
        (0.1 * outer_res).min(1.0e-2).max(floor)
    }
}

/// Four-way unrolled Euclidean dot product `a . b` over `min(a.len(), b.len())` elements.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

// - types section                                                                    - //

/// Upper-triangular CSR `(indptr, indices, values)` stored in reversed row order.
type UpperCsr<T> = (Vec<u32>, Vec<u32>, Vec<T>);

// - functions section                                                                - //

/// Transposes a strict-lower CSR factor into reversed-row upper CSR `U = L^T` so backward
/// substitution streams sequentially in memory.
fn transpose_lower_csr_to_upper_rev<T: Copy>(
    n: usize,
    l_indptr: &[u32],
    l_indices: &[u32],
    l_vals: &[T],
    tx: impl Fn(T) -> T,
) -> Result<UpperCsr<T>, NeutronicsError> {
    let mut counts = vec![0usize; n];
    for &col in l_indices {
        let j = u32_to_usize(col);
        if j < n {
            counts[n - 1 - j] += 1;
        }
    }
    let mut u_indptr = Vec::with_capacity(n + 1);
    u_indptr.push(0_u32);
    let mut acc = 0usize;
    for &c in &counts {
        acc += c;
        u_indptr.push(usize_to_u32(acc)?);
    }
    let nnz = l_indices.len();
    let mut u_indices = vec![0_u32; nnz];
    let mut u_vals: Vec<Option<T>> = vec![None; nnz];
    let mut next_pos: Vec<usize> =
        u_indptr[..n].iter().map(|&p| u32_to_usize(p)).collect();
    for i in 0..n {
        let i_u32 = usize_to_u32(i)?;
        let (s, e) = csr_row_range(l_indptr, i);
        for (&col, &val) in l_indices[s..e].iter().zip(l_vals[s..e].iter()) {
            let rev_j = n - 1 - u32_to_usize(col);
            let dst = next_pos[rev_j];
            u_indices[dst] = i_u32;
            u_vals[dst] = Some(tx(val));
            next_pos[rev_j] = dst + 1;
        }
    }
    let packed = u_vals.into_iter().flatten().collect();
    Ok((u_indptr, u_indices, packed))
}

// - structures section                                                               - //

/// Opaque scalar subdomain `IC(0)` core factor used by [`ScalarSlabFactor`].
#[derive(Clone, Debug)]
pub struct ScalarIc0Core {
    n: usize,
    l_indptr: Vec<u32>,
    l_indices: Vec<u32>,
    l_values: Vec<f64>,
    u_indptr_rev: Vec<u32>,
    u_indices_rev: Vec<u32>,
    u_values_rev: Vec<f64>,
    inv_diag: Vec<f64>,
    inv_diag_rev: Vec<f64>,
}

// - enumerations section                                                             - //

/// Disjoint scalar subdomain factor stored in [`ScalarPrecond::ParallelIc0`].
#[derive(Clone, Debug)]
pub enum ScalarSlabFactor {
    /// Diagonal Jacobi fallback on the subdomain.
    Jacobi(Vec<f64>),
    /// Incomplete Cholesky `IC(0)` factor on the subdomain.
    Ic0(ScalarIc0Core),
}

impl ScalarIc0Core {
    // functions
    /// Factors the block-Jacobi diagonal subdomain `[start, end)` of `mat` with scalar `IC(0)`,
    /// falling back to diagonal Jacobi on breakdown or non-positive pivot.
    fn factor_range(
        mat: &CsrMatrixF64,
        start: usize,
        end: usize,
    ) -> Result<ScalarSlabFactor, NeutronicsError> {
        let len = end - start;
        let mut jacobi_inv = Vec::with_capacity(len);
        let mut l_indptr = Vec::with_capacity(len + 1);
        l_indptr.push(0_u32);
        let mut l_indices: Vec<u32> = Vec::with_capacity(len * 4);
        let mut l_values = Vec::with_capacity(len * 4);
        let mut inv_diag = vec![0.0_f64; len];
        let mut fallback_jacobi = false;

        for li in 0..len {
            let gi = start + li;
            let (s, e) = csr_row_range(&mat.indptr, gi);
            let mut a_ii = 0.0_f64;
            let row_start = l_indices.len();
            let mut row_sq_sum = 0.0_f64;

            for (&col_u32, &a_val) in
                mat.indices[s..e].iter().zip(mat.values[s..e].iter())
            {
                let c = u32_to_usize(col_u32);
                if c == gi {
                    a_ii = a_val;
                    continue;
                }
                if c < start || c > gi || fallback_jacobi {
                    continue;
                }
                let j = c - start;
                let js = u32_to_usize(l_indptr[j]);
                let je = u32_to_usize(l_indptr[j + 1]);
                let mut pi = row_start;
                let pi_end = l_indices.len();
                let mut pj = js;
                let mut acc = 0.0_f64;
                while pi < pi_end && pj < je {
                    let ci = l_indices[pi];
                    let cj = l_indices[pj];
                    match ci.cmp(&cj) {
                        Ordering::Equal => {
                            acc += l_values[pi] * l_values[pj];
                            pi += 1;
                            pj += 1;
                        }
                        Ordering::Less => pi += 1,
                        Ordering::Greater => pj += 1,
                    }
                }
                let l_ij = (a_val - acc) * inv_diag[j];
                l_indices.push(usize_to_u32(j)?);
                l_values.push(l_ij);
                row_sq_sum += l_ij * l_ij;
            }

            if !a_ii.is_finite() || a_ii <= 0.0 {
                return Err(NeutronicsError::NonConverged(format!(
                    "non-positive scalar diagonal at row {gi}: {a_ii}"
                )));
            }
            jacobi_inv.push(1.0 / a_ii);
            if !fallback_jacobi {
                let d_rem = a_ii - row_sq_sum;
                if !d_rem.is_finite() || d_rem <= 1.0e-14 * a_ii.abs().max(1.0) {
                    fallback_jacobi = true;
                } else {
                    inv_diag[li] = 1.0 / d_rem.sqrt();
                    l_indptr.push(usize_to_u32(l_indices.len())?);
                }
            }
        }

        if fallback_jacobi {
            return Ok(ScalarSlabFactor::Jacobi(jacobi_inv));
        }

        let (u_indptr_rev, u_indices_rev, u_values_rev) =
            transpose_lower_csr_to_upper_rev(
                len,
                &l_indptr,
                &l_indices,
                &l_values,
                |v| v,
            )?;
        let inv_diag_rev: Vec<f64> = inv_diag.iter().copied().rev().collect();
        Ok(ScalarSlabFactor::Ic0(Self {
            n: len,
            l_indptr,
            l_indices,
            l_values,
            u_indptr_rev,
            u_indices_rev,
            u_values_rev,
            inv_diag,
            inv_diag_rev,
        }))
    }

    /// Forward substitution `z = L^{-1} r` (or diagonal Jacobi scaling).
    #[inline]
    fn apply_fwd(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..self.n {
            let mut sum = r[i];
            let s = u32_to_usize(self.l_indptr[i]);
            let e = u32_to_usize(self.l_indptr[i + 1]);
            for (&j, &lij) in self.l_indices[s..e].iter().zip(self.l_values[s..e].iter())
            {
                sum -= lij * z[u32_to_usize(j)];
            }
            z[i] = sum * self.inv_diag[i];
        }
    }

    /// Backward substitution `z <- L^{-T} z` in reversed row order (no-op for Jacobi).
    #[inline]
    fn apply_bwd(&self, z: &mut [f64]) {
        let n = self.n;
        for rev_i in 0..n {
            let i = n - 1 - rev_i;
            let mut sum = z[i];
            let s = u32_to_usize(self.u_indptr_rev[rev_i]);
            let e = u32_to_usize(self.u_indptr_rev[rev_i + 1]);
            for (&j, &uij) in self.u_indices_rev[s..e]
                .iter()
                .zip(self.u_values_rev[s..e].iter())
            {
                sum -= uij * z[u32_to_usize(j)];
            }
            z[i] = sum * self.inv_diag_rev[rev_i];
        }
    }
}

/// Scalar `IC(0)` incomplete Cholesky preconditioner for SPD `CsrMatrixF64` (falls back to Jacobi
/// automatically if any diagonal pivot drops non-positive).
#[derive(Clone, Debug)]
pub enum ScalarPrecond {
    /// Point-Jacobi inverse diagonal preconditioner.
    Jacobi {
        /// Reciprocal diagonal entries `1 / A_{ii}`.
        inv_diag: Vec<f64>,
    },
    /// Zero-fill incomplete Cholesky factor `L` with forward-streaming reversed-row `U = L^T`.
    Ic0 {
        /// Matrix order.
        n: usize,
        /// Strict lower-triangle row pointer array.
        l_indptr: Vec<u32>,
        /// Strict lower-triangle column indices.
        l_indices: Vec<u32>,
        /// Strict lower-triangle entries `L_{ij}`.
        l_values: Vec<f64>,
        /// Strict upper-triangle `U = L^T` row pointer array (reversed row order).
        u_indptr: Vec<u32>,
        /// Strict upper-triangle `U = L^T` column indices (reversed row order).
        u_indices: Vec<u32>,
        /// Strict upper-triangle `U = L^T` entries (reversed row order).
        u_values: Vec<f64>,
        /// Reciprocal Cholesky diagonal entries `1 / L_{ii}`.
        inv_diag: Vec<f64>,
        /// Reciprocal Cholesky diagonal entries in reversed row order.
        inv_diag_rev: Vec<f64>,
    },
    /// Contiguous block-diagonal domain-decomposed parallel `IC(0)` preconditioner for large meshes.
    ParallelIc0 {
        /// Matrix order.
        n: usize,
        /// Rows per slab chunk (last slab may be shorter).
        chunk_rows: usize,
        /// Disjoint domain-decomposed scalar `IC(0)` slabs.
        slabs: Vec<ScalarSlabFactor>,
    },
}

impl ScalarPrecond {
    // constructors
    /// Builds a scalar preconditioner (`BlockJacobi` or `IC(0)`) for square SPD matrix `mat`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mat` fails validation, is non-square, or has a non-positive diagonal.
    pub fn build(mat: &CsrMatrixF64, kind: PrecondKind) -> Result<Self, NeutronicsError> {
        mat.validate("ScalarPrecond::build matrix")?;
        Self::build_validated(mat, kind)
    }

    // functions
    /// Builds a scalar preconditioner (`BlockJacobi` or `IC(0)`) assuming `mat` is already validated.
    pub(crate) fn build_validated(
        mat: &CsrMatrixF64,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        let n = u32_to_usize(mat.n_rows);
        if u32_to_usize(mat.n_cols) != n {
            return Err(NeutronicsError::InvalidInput(
                "ScalarPrecond requires a square CSR matrix".to_string(),
            ));
        }

        if matches!(kind, PrecondKind::BlockJacobi) {
            let mut jacobi_inv = Vec::with_capacity(n);
            for i in 0..n {
                let mut d = 0.0;
                let (s, e) = csr_row_range(&mat.indptr, i);
                for (&col, &val) in mat.indices[s..e].iter().zip(mat.values[s..e].iter())
                {
                    if u32_to_usize(col) == i {
                        d = val;
                        break;
                    }
                }
                if !d.is_finite() || d <= 0.0 {
                    return Err(NeutronicsError::NonConverged(format!(
                        "non-positive scalar diagonal at row {i}: {d}"
                    )));
                }
                jacobi_inv.push(1.0 / d);
            }
            return Ok(Self::Jacobi {
                inv_diag: jacobi_inv,
            });
        }

        if n >= PAR_CELL_THRESHOLD {
            let p = parallel_slab_count();
            let chunk_rows = n.div_ceil(p).max(1024);
            let ranges: Vec<(usize, usize)> = (0..n)
                .step_by(chunk_rows)
                .map(|s| (s, (s + chunk_rows).min(n)))
                .collect();
            let slabs: Vec<ScalarSlabFactor> = ranges
                .into_par_iter()
                .map(|(s, e)| ScalarIc0Core::factor_range(mat, s, e))
                .collect::<Result<Vec<_>, NeutronicsError>>()?;
            return Ok(Self::ParallelIc0 {
                n,
                chunk_rows,
                slabs,
            });
        }

        match ScalarIc0Core::factor_range(mat, 0, n)? {
            ScalarSlabFactor::Jacobi(inv_diag) => Ok(Self::Jacobi { inv_diag }),
            ScalarSlabFactor::Ic0(core) => Ok(Self::Ic0 {
                n: core.n,
                l_indptr: core.l_indptr,
                l_indices: core.l_indices,
                l_values: core.l_values,
                u_indptr: core.u_indptr_rev,
                u_indices: core.u_indices_rev,
                u_values: core.u_values_rev,
                inv_diag: core.inv_diag,
                inv_diag_rev: core.inv_diag_rev,
            }),
        }
    }

    /// Applies the preconditioner `z = M^{-1} r`.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match the preconditioner order.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        if let Self::ParallelIc0 {
            n,
            chunk_rows,
            slabs,
        } = self
        {
            assert!(r.len() == *n && z.len() == *n);
            z.par_chunks_mut(*chunk_rows)
                .zip(r.par_chunks(*chunk_rows))
                .zip(slabs.par_iter())
                .for_each(|((z_c, r_c), slab)| match slab {
                    ScalarSlabFactor::Jacobi(inv_diag) => {
                        for ((dst, &ri), &di) in
                            z_c.iter_mut().zip(r_c.iter()).zip(inv_diag)
                        {
                            *dst = ri * di;
                        }
                    }
                    ScalarSlabFactor::Ic0(core) => {
                        core.apply_fwd(r_c, z_c);
                        core.apply_bwd(z_c);
                    }
                });
        } else {
            self.apply_fwd(r, z);
            self.apply_bwd(z);
        }
    }

    /// Applies `z = M^{-1} r` and returns `r . z`, fusing the dot product into each parallel slab.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match the preconditioner order.
    pub(crate) fn apply_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        if let Self::ParallelIc0 {
            n,
            chunk_rows,
            slabs,
        } = self
        {
            assert!(r.len() == *n && z.len() == *n);
            let n_slabs = n.div_ceil(*chunk_rows);
            if n_slabs <= MAX_PAR_SLABS {
                let mut partial = [0.0_f64; MAX_PAR_SLABS];
                z.par_chunks_mut(*chunk_rows)
                    .zip(r.par_chunks(*chunk_rows))
                    .zip(slabs.par_iter())
                    .zip(partial[..n_slabs].par_iter_mut())
                    .for_each(|(((z_c, r_c), slab), p_out)| {
                        match slab {
                            ScalarSlabFactor::Jacobi(inv_diag) => {
                                for ((dst, &ri), &di) in
                                    z_c.iter_mut().zip(r_c.iter()).zip(inv_diag)
                                {
                                    *dst = ri * di;
                                }
                            }
                            ScalarSlabFactor::Ic0(core) => {
                                core.apply_fwd(r_c, z_c);
                                core.apply_bwd(z_c);
                            }
                        }
                        *p_out = dot(r_c, z_c);
                    });
                return partial[..n_slabs].iter().sum();
            }
            let partial: Vec<f64> = z
                .par_chunks_mut(*chunk_rows)
                .zip(r.par_chunks(*chunk_rows))
                .zip(slabs.par_iter())
                .map(|((z_c, r_c), slab)| {
                    match slab {
                        ScalarSlabFactor::Jacobi(inv_diag) => {
                            for ((dst, &ri), &di) in
                                z_c.iter_mut().zip(r_c.iter()).zip(inv_diag)
                            {
                                *dst = ri * di;
                            }
                        }
                        ScalarSlabFactor::Ic0(core) => {
                            core.apply_fwd(r_c, z_c);
                            core.apply_bwd(z_c);
                        }
                    }
                    dot(r_c, z_c)
                })
                .collect();
            return partial.into_iter().sum();
        }
        self.apply(r, z);
        dot(r, z)
    }

    /// Profiled [`Self::apply_dot`]: returns `(fwd_ns, bwd_ns, r . z)` (dot time folded into `bwd_ns`).
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match the preconditioner order.
    pub(crate) fn apply_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64) {
        let (f_ns, b_ns) = self.apply_profiled(r, z);
        let t0 = Instant::now();
        let d = dot(r, z);
        (f_ns, b_ns.saturating_add(elapsed_ns(t0)), d)
    }

    /// Applies the preconditioner and returns `(fwd_ns, bwd_ns)` nanosecond timings.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match the preconditioner order.
    pub fn apply_profiled(&self, r: &[f64], z: &mut [f64]) -> (u64, u64) {
        if let Self::ParallelIc0 {
            n,
            chunk_rows,
            slabs,
        } = self
        {
            assert!(r.len() == *n && z.len() == *n);
            let t_wall = Instant::now();
            let (sum_f, sum_b) = z
                .par_chunks_mut(*chunk_rows)
                .zip(r.par_chunks(*chunk_rows))
                .zip(slabs.par_iter())
                .map(|((z_c, r_c), slab)| match slab {
                    ScalarSlabFactor::Jacobi(inv_diag) => {
                        let t0 = Instant::now();
                        for ((dst, &ri), &di) in
                            z_c.iter_mut().zip(r_c.iter()).zip(inv_diag)
                        {
                            *dst = ri * di;
                        }
                        (u128::from(elapsed_ns(t0)), 0_u128)
                    }
                    ScalarSlabFactor::Ic0(core) => {
                        let t0 = Instant::now();
                        core.apply_fwd(r_c, z_c);
                        let f_ns = elapsed_ns(t0);
                        let t1 = Instant::now();
                        core.apply_bwd(z_c);
                        (u128::from(f_ns), u128::from(elapsed_ns(t1)))
                    }
                })
                .reduce(|| (0_u128, 0_u128), |a, b| (a.0 + b.0, a.1 + b.1));
            let wall = elapsed_ns(t_wall);
            let tot = (sum_f + sum_b).max(1);
            let fwd_ns = u64::try_from((u128::from(wall) * sum_f) / tot).unwrap_or(wall);
            return (fwd_ns, wall.saturating_sub(fwd_ns));
        }
        let t0 = Instant::now();
        self.apply_fwd(r, z);
        let fwd_ns = elapsed_ns(t0);
        let t1 = Instant::now();
        self.apply_bwd(z);
        let bwd_ns = elapsed_ns(t1);
        (fwd_ns, bwd_ns)
    }

    /// Forward substitution `z = L^{-1} r` (or diagonal Jacobi scaling).
    #[inline]
    fn apply_fwd(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Jacobi { inv_diag } => {
                for ((dst, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                    *dst = ri * di;
                }
            }
            Self::Ic0 {
                n,
                l_indptr,
                l_indices,
                l_values,
                inv_diag,
                ..
            } => {
                for i in 0..*n {
                    let mut sum = r[i];
                    let s = u32_to_usize(l_indptr[i]);
                    let e = u32_to_usize(l_indptr[i + 1]);
                    for (&j, &lij) in l_indices[s..e].iter().zip(l_values[s..e].iter()) {
                        sum -= lij * z[u32_to_usize(j)];
                    }
                    z[i] = sum * inv_diag[i];
                }
            }
            Self::ParallelIc0 { .. } => {}
        }
    }

    /// Backward substitution `z <- L^{-T} z` in reversed row order (no-op for Jacobi).
    #[inline]
    fn apply_bwd(&self, z: &mut [f64]) {
        if let Self::Ic0 {
            n,
            u_indptr,
            u_indices,
            u_values,
            inv_diag_rev,
            ..
        } = self
        {
            let n_len = *n;
            for rev_i in 0..n_len {
                let i = n_len - 1 - rev_i;
                let mut sum = z[i];
                let s = u32_to_usize(u_indptr[rev_i]);
                let e = u32_to_usize(u_indptr[rev_i + 1]);
                for (&j, &uij) in u_indices[s..e].iter().zip(u_values[s..e].iter()) {
                    sum -= uij * z[u32_to_usize(j)];
                }
                z[i] = sum * inv_diag_rev[rev_i];
            }
        }
    }
}

// - functions section                                                                - //

/// Inverts a row-major `2x2` SPD-candidate block, returning `None` if non-positive or singular.
#[inline]
fn invert_2x2(b: [f64; 4]) -> Option<[f64; 4]> {
    if !b[0].is_finite() || b[0] <= 0.0 || !b[3].is_finite() || b[3] <= 0.0 {
        return None;
    }
    let det = b[0] * b[3] - b[1] * b[2];
    let scale = (b[0].abs() * b[3].abs()).max(1.0);
    if !det.is_finite() || det <= 1.0e-30 * scale {
        return None;
    }
    let inv = 1.0 / det;
    Some([b[3] * inv, -b[1] * inv, -b[2] * inv, b[0] * inv])
}

/// 2x2 block `L_i` lower-triangular Cholesky factor `[l00, 0, l10, l11]` and its inverse `[il00, 0, il10, il11]`.
#[inline]
pub(crate) fn cholesky_2x2_spd(d: [f64; 4]) -> Option<([f64; 4], [f64; 4])> {
    let d00 = d[0];
    let d01 = f64::midpoint(d[1], d[2]);
    let d11 = d[3];
    if !d00.is_finite() || d00 <= 1.0e-14 {
        return None;
    }
    let l00 = d00.sqrt();
    let l10 = d01 / l00;
    let rem = d11 - l10 * l10;
    if !rem.is_finite() || rem <= 1.0e-14 * d11.abs().max(1.0) {
        return None;
    }
    let l11 = rem.sqrt();
    let l = [l00, 0.0, l10, l11];
    let il00 = 1.0 / l00;
    let il11 = 1.0 / l11;
    let il10 = -l10 * il00 * il11;
    let l_inv = [il00, 0.0, il10, il11];
    Some((l, l_inv))
}

/// Computes the row-major `2x2` product `a * b^T`.
#[inline]
pub(crate) fn mat2_mul_transpose(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    // A * B^T
    [
        a[0] * b[0] + a[1] * b[1],
        a[0] * b[2] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[1],
        a[2] * b[2] + a[3] * b[3],
    ]
}

// - structures section                                                               - //

/// `f64` latency-optimized 2x2 block `IC(0)` factor (`G = L_D^{-1} L`, `H = L_D^{-T} L^T`).
#[derive(Clone, Debug)]
struct ScaledBlockIc0 {
    nc: usize,
    l_indptr: Vec<u32>,
    l_indices: Vec<u32>,
    l_blocks: Vec<[f64; 4]>,
    u_indptr_rev: Vec<u32>,
    u_indices_rev: Vec<u32>,
    u_blocks_rev: Vec<[f64; 4]>,
    diag_l_inv: Vec<[f64; 4]>,
    diag_lt_inv_rev: Vec<[f64; 4]>,
}

// - enumerations section                                                             - //

/// Result of a slab `IC(0)` factorization attempt (2x2 block-Jacobi fallback on breakdown).
enum ScaledSlab {
    Jacobi(Vec<[f64; 4]>),
    Ic0(ScaledBlockIc0),
}

// - functions section                                                                - //

/// Rounds a 2x2 block to `f32` storage (preconditioner-only data; arithmetic stays `f64`).
#[inline]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "deliberate f64 -> f32 rounding of preconditioner factor storage"
)]
fn round_block_f32(b: [f64; 4]) -> [f32; 4] {
    [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32]
}

// - structures section                                                               - //

/// Opaque mixed-precision 2x2 block subdomain `IC(0)` core used by [`BlockSlabFactor`] on large
/// meshes. The factor is stored as `L~ = L_D (I + G~)` with unit-lower `G~ = f32(L_D^{-1} L)` and an
/// exact transposed copy `G~^T` for the backward sweep, while the diagonal blocks `L_D^{-1}` stay
/// `f64`. `M~ = L~ L~^T` is therefore exactly symmetric positive definite, within ~1e-7 relative
/// of `IC(0)`, and the bandwidth-bound sweeps stream half the factor bytes.
#[derive(Clone, Debug)]
pub struct BlockIc0Core {
    nc: usize,
    l_indptr: Vec<u32>,
    l_indices: Vec<u32>,
    g_blocks: Vec<[f32; 4]>,
    u_indptr_rev: Vec<u32>,
    u_indices_rev: Vec<u32>,
    gt_blocks_rev: Vec<[f32; 4]>,
    diag_l_inv: Vec<[f64; 4]>,
    diag_lt_inv_rev: Vec<[f64; 4]>,
}

// - enumerations section                                                             - //

/// Disjoint 2x2 block subdomain factor stored in [`Block2x2Precond::ParallelIc0`].
#[derive(Clone, Debug)]
pub enum BlockSlabFactor {
    /// 2x2 block-Jacobi fallback on the subdomain.
    Jacobi(Vec<[f64; 4]>),
    /// 2x2 block incomplete Cholesky `IC(0)` factor on the subdomain.
    Ic0(BlockIc0Core),
}

// - functions section                                                                - //

/// Rewrites a 2x2 block `IC(0)` factor into latency-optimized sweep form (`ATOME` Pass 4):
/// forward blocks become `G_ij = L_ii^{-1} L_ij` and backward blocks `H_ij = L_ii^{-T} L_ji^T`, so
/// each sweep row is `z_i = L_ii^{-1} r_i - sum_j G_ij z_j` with the diagonal solve off the
/// row-to-row dependency chain. Backward rows are reordered so the most recently solved neighbour
/// (`i + 1`) is subtracted last, keeping far-neighbour terms off the critical path too.
/// Mathematically identical to `(L L^T)^{-1}`; only floating-point rounding order changes.
fn scale_ic0_blocks_for_short_chains(
    l_indptr: &[u32],
    l_blocks: &mut [[f64; 4]],
    diag_l_inv: &[[f64; 4]],
    u_indptr_rev: &[u32],
    u_indices_rev: &mut [u32],
    u_blocks_rev: &mut [[f64; 4]],
    diag_lt_inv_rev: &[[f64; 4]],
) {
    // Lower-triangular inverse `[a, 0, c, d]` times block `B` (row-major).
    let lmul = |li: [f64; 4], b: [f64; 4]| {
        [
            li[0] * b[0],
            li[0] * b[1],
            li[2] * b[0] + li[3] * b[2],
            li[2] * b[1] + li[3] * b[3],
        ]
    };
    // Upper-triangular inverse `[a, b, 0, d]` times block `B` (row-major).
    let umul = |ui: [f64; 4], b: [f64; 4]| {
        [
            ui[0] * b[0] + ui[1] * b[2],
            ui[0] * b[1] + ui[1] * b[3],
            ui[3] * b[2],
            ui[3] * b[3],
        ]
    };
    for (i, li) in diag_l_inv.iter().enumerate() {
        let (s, e) = csr_row_range(l_indptr, i);
        for blk in &mut l_blocks[s..e] {
            *blk = lmul(*li, *blk);
        }
    }
    for (rev_i, ui) in diag_lt_inv_rev.iter().enumerate() {
        let (s, e) = csr_row_range(u_indptr_rev, rev_i);
        for blk in &mut u_blocks_rev[s..e] {
            *blk = umul(*ui, *blk);
        }
        u_indices_rev[s..e].reverse();
        u_blocks_rev[s..e].reverse();
    }
}

/// C18: an `IC(0)` slab factor must be strictly lower triangular (`mid[r] = row end`), which the
/// forward/backward sweeps and their dependency order assume.
fn ensure_strictly_lower(
    n: usize,
    l_indptr: &[u32],
    l_indices: &[u32],
) -> Result<(), NeutronicsError> {
    if validate_strict_split(n, l_indptr, l_indices, &l_indptr[1..]) {
        Ok(())
    } else {
        Err(NeutronicsError::InvalidInput(
            "IC(0) slab factor pattern is not strictly lower triangular (C18)"
                .to_string(),
        ))
    }
}

impl ScaledBlockIc0 {
    // functions
    #[allow(
        clippy::too_many_lines,
        reason = "slab-local scaled 2x2 block IC(0) factorization slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn factor_range(
        mat: &Bsr2x2MatrixF64,
        start: usize,
        end: usize,
    ) -> Result<ScaledSlab, NeutronicsError> {
        let len = end - start;
        let mut jacobi_inv = Vec::with_capacity(len);
        let mut l_indptr = Vec::with_capacity(len + 1);
        l_indptr.push(0_u32);
        let mut l_indices: Vec<u32> = Vec::with_capacity(len * 4);
        let mut l_blocks: Vec<[f64; 4]> = Vec::with_capacity(len * 4);
        let mut diag_l_inv = vec![[0.0_f64; 4]; len];
        let mut fallback_jacobi = false;

        for li in 0..len {
            let gi = start + li;
            let (s, e) = csr_row_range(&mat.indptr, gi);
            let mut found_diag = None;
            let row_start = l_indices.len();
            let mut sum_llt = [0.0_f64; 4];

            for (&col_u32, &a_blk) in
                mat.indices[s..e].iter().zip(mat.blocks[s..e].iter())
            {
                let c = u32_to_usize(col_u32);
                if c == gi {
                    found_diag = Some(a_blk);
                    continue;
                }
                if c < start || c > gi || fallback_jacobi {
                    continue;
                }
                let j = c - start;
                let js = u32_to_usize(l_indptr[j]);
                let je = u32_to_usize(l_indptr[j + 1]);
                let mut pi = row_start;
                let pi_end = l_indices.len();
                let mut pj = js;
                let mut acc = [0.0_f64; 4];
                while pi < pi_end && pj < je {
                    let ci = l_indices[pi];
                    let cj = l_indices[pj];
                    match ci.cmp(&cj) {
                        Ordering::Equal => {
                            let p = mat2_mul_transpose(l_blocks[pi], l_blocks[pj]);
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            acc[3] += p[3];
                            pi += 1;
                            pj += 1;
                        }
                        Ordering::Less => pi += 1,
                        Ordering::Greater => pj += 1,
                    }
                }
                let s_ij = [
                    a_blk[0] - acc[0],
                    a_blk[1] - acc[1],
                    a_blk[2] - acc[2],
                    a_blk[3] - acc[3],
                ];
                let l_ij = mat2_mul_transpose(s_ij, diag_l_inv[j]);
                let llt = mat2_mul_transpose(l_ij, l_ij);
                sum_llt[0] += llt[0];
                sum_llt[1] += llt[1];
                sum_llt[2] += llt[2];
                sum_llt[3] += llt[3];
                l_indices.push(usize_to_u32(j)?);
                l_blocks.push(l_ij);
            }

            let a_ii = found_diag.ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "BSR matrix missing diagonal block at cell {gi}"
                ))
            })?;
            let inv = invert_2x2(a_ii).ok_or_else(|| {
                NeutronicsError::NonConverged(format!(
                    "singular 2x2 diagonal block at cell {gi}"
                ))
            })?;
            jacobi_inv.push(inv);

            if !fallback_jacobi {
                let d_rem = [
                    a_ii[0] - sum_llt[0],
                    a_ii[1] - sum_llt[1],
                    a_ii[2] - sum_llt[2],
                    a_ii[3] - sum_llt[3],
                ];
                if let Some((_, l_inv)) = cholesky_2x2_spd(d_rem) {
                    diag_l_inv[li] = l_inv;
                    l_indptr.push(usize_to_u32(l_indices.len())?);
                } else {
                    fallback_jacobi = true;
                }
            }
        }

        if fallback_jacobi {
            return Ok(ScaledSlab::Jacobi(jacobi_inv));
        }
        ensure_strictly_lower(len, &l_indptr, &l_indices)?;

        let (u_indptr_rev, mut u_indices_rev, mut u_blocks_rev) =
            transpose_lower_csr_to_upper_rev(
                len,
                &l_indptr,
                &l_indices,
                &l_blocks,
                |b| [b[0], b[2], b[1], b[3]],
            )?;
        let diag_lt_inv_rev: Vec<[f64; 4]> = diag_l_inv
            .iter()
            .rev()
            .map(|d| [d[0], d[2], d[1], d[3]])
            .collect();
        scale_ic0_blocks_for_short_chains(
            &l_indptr,
            &mut l_blocks,
            &diag_l_inv,
            &u_indptr_rev,
            &mut u_indices_rev,
            &mut u_blocks_rev,
            &diag_lt_inv_rev,
        );

        Ok(ScaledSlab::Ic0(Self {
            nc: len,
            l_indptr,
            l_indices,
            l_blocks,
            u_indptr_rev,
            u_indices_rev,
            u_blocks_rev,
            diag_l_inv,
            diag_lt_inv_rev,
        }))
    }
}

impl BlockIc0Core {
    // constructors
    /// Builds the mixed-precision slab core from the `f64` scaled factor (uses its `G` blocks and
    /// recomputes the exact transpose of their `f32` rounding for the backward sweep).
    fn from_scaled(sc: &ScaledBlockIc0) -> Result<Self, NeutronicsError> {
        let g_blocks: Vec<[f32; 4]> =
            sc.l_blocks.iter().map(|&b| round_block_f32(b)).collect();
        let (u_indptr_rev, mut u_indices_rev, gt_rev_f64) =
            transpose_lower_csr_to_upper_rev(
                sc.nc,
                &sc.l_indptr,
                &sc.l_indices,
                &sc.l_blocks,
                |b| [b[0], b[2], b[1], b[3]],
            )?;
        let mut gt_blocks_rev: Vec<[f32; 4]> =
            gt_rev_f64.iter().map(|&b| round_block_f32(b)).collect();
        for rev_i in 0..sc.nc {
            let (s, e) = csr_row_range(&u_indptr_rev, rev_i);
            u_indices_rev[s..e].reverse();
            gt_blocks_rev[s..e].reverse();
        }
        Ok(Self {
            nc: sc.nc,
            l_indptr: sc.l_indptr.clone(),
            l_indices: sc.l_indices.clone(),
            g_blocks,
            u_indptr_rev,
            u_indices_rev,
            gt_blocks_rev,
            diag_l_inv: sc.diag_l_inv.clone(),
            diag_lt_inv_rev: sc.diag_lt_inv_rev.clone(),
        })
    }

    // functions
    /// Forward sweep `y_i = L_ii^{-1} r_i - sum_{j<i} G~_ij y_j`.
    #[inline]
    fn apply_fwd(&self, r: &[f64], z: &mut [f64]) {
        let nc = self.nc;
        let (r_pairs, r_rem) = r.as_chunks::<2>();
        let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
        assert!(
            r_rem.is_empty()
                && z_rem.is_empty()
                && r_pairs.len() == nc
                && z_pairs.len() == nc
                && self.l_indptr.len() > nc
                && self.diag_l_inv.len() == nc
        );
        let l_indptr = &self.l_indptr;
        let l_indices = &self.l_indices;
        let g_blocks = &self.g_blocks;
        let mut s = u32_to_usize(l_indptr[0]);
        for (i, ri) in r_pairs.iter().enumerate() {
            let e = u32_to_usize(l_indptr[i + 1]);
            let li = self.diag_l_inv[i];
            let mut s0 = li[0] * ri[0];
            let mut s1 = li[2] * ri[0] + li[3] * ri[1];
            for (&j, g) in l_indices[s..e].iter().zip(g_blocks[s..e].iter()) {
                let yj = z_pairs[u32_to_usize(j)];
                s0 -= f64::from(g[0]) * yj[0] + f64::from(g[1]) * yj[1];
                s1 -= f64::from(g[2]) * yj[0] + f64::from(g[3]) * yj[1];
            }
            s = e;
            z_pairs[i] = [s0, s1];
        }
    }

    /// Backward sweep on `w = L_D^T z`: `w_i = y_i - sum_{j>i} G~_ji^T w_j` (no diagonal on the
    /// row-to-row chain, nearest neighbour last), then the diagonal pass `z_i = L_ii^{-T} w_i`.
    #[inline]
    fn apply_bwd(&self, z: &mut [f64]) {
        let nc = self.nc;
        let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
        assert!(
            z_rem.is_empty()
                && z_pairs.len() == nc
                && self.u_indptr_rev.len() > nc
                && self.diag_lt_inv_rev.len() == nc
        );
        let u_indptr_rev = &self.u_indptr_rev;
        let u_indices_rev = &self.u_indices_rev;
        let gt_blocks_rev = &self.gt_blocks_rev;
        let mut s = u32_to_usize(u_indptr_rev[0]);
        for rev_i in 0..nc {
            let i = nc - 1 - rev_i;
            let e = u32_to_usize(u_indptr_rev[rev_i + 1]);
            let yi = z_pairs[i];
            let mut s0 = yi[0];
            let mut s1 = yi[1];
            for (&j, u) in u_indices_rev[s..e].iter().zip(gt_blocks_rev[s..e].iter()) {
                let wj = z_pairs[u32_to_usize(j)];
                s0 -= f64::from(u[0]) * wj[0] + f64::from(u[1]) * wj[1];
                s1 -= f64::from(u[2]) * wj[0] + f64::from(u[3]) * wj[1];
            }
            s = e;
            z_pairs[i] = [s0, s1];
        }
        for (zi, lt) in z_pairs.iter_mut().zip(self.diag_lt_inv_rev.iter().rev()) {
            let w = *zi;
            *zi = [lt[0] * w[0] + lt[1] * w[1], lt[3] * w[1]];
        }
    }
}

/// Applies cell-wise `2x2` inverse diagonal blocks over interleaved `[phi0, phi2]` pairs.
fn apply_block_jacobi_pairs(inv_diag: &[[f64; 4]], r: &[f64], z: &mut [f64]) {
    let (r_pairs, r_rem) = r.as_chunks::<2>();
    let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
    assert!(
        r_rem.is_empty()
            && z_rem.is_empty()
            && r_pairs.len() == inv_diag.len()
            && z_pairs.len() == inv_diag.len()
    );
    for ((dst, &ri), &d) in z_pairs.iter_mut().zip(r_pairs.iter()).zip(inv_diag.iter()) {
        *dst = [d[0] * ri[0] + d[1] * ri[1], d[2] * ri[0] + d[3] * ri[1]];
    }
}

// - enumerations section                                                             - //

/// 2x2 Block `IC(0)` incomplete Cholesky preconditioner for SPD `Bsr2x2MatrixF64` (`SP3`).
/// Falls back automatically to 2x2 Block-Jacobi if any diagonal block fails SPD factorization.
#[derive(Clone, Debug)]
pub enum Block2x2Precond {
    /// Cell-wise 2x2 inverse diagonal block preconditioner.
    BlockJacobi {
        /// Inverted 2x2 diagonal blocks per cell.
        inv_diag: Vec<[f64; 4]>,
    },
    /// Block zero-fill incomplete Cholesky factor `L` with forward-streaming reversed-row `U = L^T`.
    Ic0 {
        /// Number of mesh cells.
        nc: usize,
        /// Strict lower-triangle block row pointer array.
        l_indptr: Vec<u32>,
        /// Strict lower-triangle block column indices.
        l_indices: Vec<u32>,
        /// Strict lower-triangle 2x2 blocks pre-scaled as `G_{ij} = L_{ii}^{-1} L_{ij}`.
        l_blocks: Vec<[f64; 4]>,
        /// Strict upper-triangle `U = L^T` block row pointer array (reversed row order).
        u_indptr: Vec<u32>,
        /// Strict upper-triangle `U = L^T` block column indices (reversed row order).
        u_indices: Vec<u32>,
        /// Strict upper-triangle blocks pre-scaled as `H_{ij} = L_{ii}^{-T} L_{ji}^T` (reversed row
        /// order, nearest solved neighbour last).
        u_blocks: Vec<[f64; 4]>,
        /// Lower-triangular Cholesky inverse `L_{ii}^{-1}` per cell.
        diag_l_inv: Vec<[f64; 4]>,
        /// Transposed inverse `(L_{ii}^{-1})^T` in reversed row order.
        diag_lt_inv: Vec<[f64; 4]>,
    },
    /// Exact envelope Cholesky factor `P A P^T = L L^T` (selected by [`PrecondKind::Auto`]).
    Envelope(BlockEnvelopeCholesky),
    /// Exact nested-dissection multifrontal Cholesky factor (selected by [`PrecondKind::Auto`]
    /// where its fill-reducing ordering clearly beats the envelope).
    NestedDissection(BlockNdCholesky),
    /// Contiguous block-diagonal domain-decomposed parallel `IC(0)` preconditioner for large meshes.
    ParallelIc0 {
        /// Number of mesh cells.
        nc: usize,
        /// Cells per slab chunk (last slab may be shorter).
        chunk_cells: usize,
        /// Disjoint domain-decomposed 2x2 block `IC(0)` slabs.
        slabs: Vec<BlockSlabFactor>,
    },
}

impl Block2x2Precond {
    // constructors
    /// Builds a 2x2 block preconditioner (`BlockJacobi` or `IC(0)`) for SPD BSR matrix `mat`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mat` fails validation or has a singular/missing diagonal block.
    pub fn build(
        mat: &Bsr2x2MatrixF64,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        mat.validate("Block2x2Precond::build matrix")?;
        Self::build_validated(mat, kind)
    }

    // functions
    /// Builds a `2x2` block preconditioner assuming `mat` has already passed BSR validation.
    pub(crate) fn build_validated(
        mat: &Bsr2x2MatrixF64,
        kind: PrecondKind,
    ) -> Result<Self, NeutronicsError> {
        let nc = u32_to_usize(mat.n_cells);
        if matches!(kind, PrecondKind::BlockJacobi) {
            let mut jacobi_inv = Vec::with_capacity(nc);
            for i in 0..nc {
                let (s, e) = csr_row_range(&mat.indptr, i);
                let mut b_diag = None;
                for (&col_u32, &blk) in
                    mat.indices[s..e].iter().zip(mat.blocks[s..e].iter())
                {
                    if u32_to_usize(col_u32) == i {
                        b_diag = Some(blk);
                        break;
                    }
                }
                let b = b_diag.ok_or_else(|| {
                    NeutronicsError::InvalidInput(format!(
                        "BSR matrix missing diagonal block at cell {i}"
                    ))
                })?;
                let inv = invert_2x2(b).ok_or_else(|| {
                    NeutronicsError::NonConverged(format!(
                        "singular 2x2 diagonal block at cell {i}"
                    ))
                })?;
                jacobi_inv.push(inv);
            }
            return Ok(Self::BlockJacobi {
                inv_diag: jacobi_inv,
            });
        }

        if matches!(kind, PrecondKind::Auto) {
            match exact_factor(mat)? {
                Some(ExactFactor::Envelope(fac)) => {
                    return Ok(Self::Envelope(fac));
                }
                Some(ExactFactor::Nd(fac)) => {
                    return Ok(Self::NestedDissection(fac));
                }
                None => {}
            }
        }

        if nc >= PAR_CELL_THRESHOLD {
            let p = parallel_slab_count();
            let chunk_cells = nc.div_ceil(p).max(1024);
            let ranges: Vec<(usize, usize)> = (0..nc)
                .step_by(chunk_cells)
                .map(|s| (s, (s + chunk_cells).min(nc)))
                .collect();
            let slabs: Vec<BlockSlabFactor> = ranges
                .into_par_iter()
                .map(|(s, e)| match ScaledBlockIc0::factor_range(mat, s, e)? {
                    ScaledSlab::Jacobi(inv) => Ok(BlockSlabFactor::Jacobi(inv)),
                    ScaledSlab::Ic0(sc) => {
                        Ok(BlockSlabFactor::Ic0(BlockIc0Core::from_scaled(&sc)?))
                    }
                })
                .collect::<Result<Vec<_>, NeutronicsError>>()?;
            return Ok(Self::ParallelIc0 {
                nc,
                chunk_cells,
                slabs,
            });
        }

        match ScaledBlockIc0::factor_range(mat, 0, nc)? {
            ScaledSlab::Jacobi(inv_diag) => Ok(Self::BlockJacobi { inv_diag }),
            ScaledSlab::Ic0(core) => Ok(Self::Ic0 {
                nc: core.nc,
                l_indptr: core.l_indptr,
                l_indices: core.l_indices,
                l_blocks: core.l_blocks,
                u_indptr: core.u_indptr_rev,
                u_indices: core.u_indices_rev,
                u_blocks: core.u_blocks_rev,
                diag_l_inv: core.diag_l_inv,
                diag_lt_inv: core.diag_lt_inv_rev,
            }),
        }
    }

    /// Applies the 2x2 block preconditioner `z = M^{-1} r`.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * nc`.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        if let Self::ParallelIc0 {
            nc,
            chunk_cells,
            slabs,
        } = self
        {
            assert!(r.len() == 2 * *nc && z.len() == 2 * *nc);
            let step = 2 * *chunk_cells;
            z.par_chunks_mut(step)
                .zip(r.par_chunks(step))
                .zip(slabs.par_iter())
                .for_each(|((z_c, r_c), slab)| match slab {
                    BlockSlabFactor::Jacobi(inv_diag) => {
                        apply_block_jacobi_pairs(inv_diag, r_c, z_c);
                    }
                    BlockSlabFactor::Ic0(core) => {
                        core.apply_fwd(r_c, z_c);
                        core.apply_bwd(z_c);
                    }
                });
        } else if let Self::Envelope(fac) = self {
            fac.apply(r, z);
        } else if let Self::NestedDissection(fac) = self {
            fac.apply(r, z);
        } else {
            self.apply_fwd(r, z);
            self.apply_bwd(z);
        }
    }

    /// Applies `z = M^{-1} r` and returns `r . z`, fusing the dot product into each parallel slab
    /// while its `z` chunk is still cache-resident (deterministic fixed-slab reduction).
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * nc`.
    pub(crate) fn apply_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        if let Self::ParallelIc0 {
            nc,
            chunk_cells,
            slabs,
        } = self
        {
            assert!(r.len() == 2 * *nc && z.len() == 2 * *nc);
            let step = 2 * *chunk_cells;
            let n_slabs = slabs.len();
            if n_slabs <= MAX_PAR_SLABS {
                let mut partial = [0.0_f64; MAX_PAR_SLABS];
                z.par_chunks_mut(step)
                    .zip(r.par_chunks(step))
                    .zip(slabs.par_iter())
                    .zip(partial[..n_slabs].par_iter_mut())
                    .for_each(|(((z_c, r_c), slab), p_out)| {
                        match slab {
                            BlockSlabFactor::Jacobi(inv_diag) => {
                                apply_block_jacobi_pairs(inv_diag, r_c, z_c);
                            }
                            BlockSlabFactor::Ic0(core) => {
                                core.apply_fwd(r_c, z_c);
                                core.apply_bwd(z_c);
                            }
                        }
                        *p_out = dot(r_c, z_c);
                    });
                return partial[..n_slabs].iter().sum();
            }
            let partial: Vec<f64> = z
                .par_chunks_mut(step)
                .zip(r.par_chunks(step))
                .zip(slabs.par_iter())
                .map(|((z_c, r_c), slab)| {
                    match slab {
                        BlockSlabFactor::Jacobi(inv_diag) => {
                            apply_block_jacobi_pairs(inv_diag, r_c, z_c);
                        }
                        BlockSlabFactor::Ic0(core) => {
                            core.apply_fwd(r_c, z_c);
                            core.apply_bwd(z_c);
                        }
                    }
                    dot(r_c, z_c)
                })
                .collect();
            return partial.into_iter().sum();
        }
        self.apply(r, z);
        dot(r, z)
    }

    /// Profiled [`Self::apply_dot`]: returns `(fwd_ns, bwd_ns, r . z)` (dot time folded into `bwd_ns`).
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * nc`.
    pub(crate) fn apply_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64) {
        if let Self::ParallelIc0 {
            nc,
            chunk_cells,
            slabs,
        } = self
        {
            assert!(r.len() == 2 * *nc && z.len() == 2 * *nc);
            let step = 2 * *chunk_cells;
            let t_wall = Instant::now();
            let parts: Vec<(u128, u128, f64)> = z
                .par_chunks_mut(step)
                .zip(r.par_chunks(step))
                .zip(slabs.par_iter())
                .map(|((z_c, r_c), slab)| match slab {
                    BlockSlabFactor::Jacobi(inv_diag) => {
                        let t0 = Instant::now();
                        apply_block_jacobi_pairs(inv_diag, r_c, z_c);
                        let d = dot(r_c, z_c);
                        (u128::from(elapsed_ns(t0)), 0_u128, d)
                    }
                    BlockSlabFactor::Ic0(core) => {
                        let t0 = Instant::now();
                        core.apply_fwd(r_c, z_c);
                        let f_ns = elapsed_ns(t0);
                        let t1 = Instant::now();
                        core.apply_bwd(z_c);
                        let d = dot(r_c, z_c);
                        (u128::from(f_ns), u128::from(elapsed_ns(t1)), d)
                    }
                })
                .collect();
            let wall = elapsed_ns(t_wall);
            let (mut sum_f, mut sum_b, mut d) = (0_u128, 0_u128, 0.0_f64);
            for (f, b, dd) in parts {
                sum_f += f;
                sum_b += b;
                d += dd;
            }
            let tot = (sum_f + sum_b).max(1);
            let fwd_ns = u64::try_from((u128::from(wall) * sum_f) / tot).unwrap_or(wall);
            return (fwd_ns, wall.saturating_sub(fwd_ns), d);
        }
        let (f_ns, b_ns) = self.apply_profiled(r, z);
        let t0 = Instant::now();
        let d = dot(r, z);
        (f_ns, b_ns.saturating_add(elapsed_ns(t0)), d)
    }

    /// Applies the 2x2 block preconditioner and returns `(fwd_ns, bwd_ns)` nanosecond timings.
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * nc`.
    pub fn apply_profiled(&self, r: &[f64], z: &mut [f64]) -> (u64, u64) {
        if let Self::ParallelIc0 {
            nc,
            chunk_cells,
            slabs,
        } = self
        {
            assert!(r.len() == 2 * *nc && z.len() == 2 * *nc);
            let step = 2 * *chunk_cells;
            let t_wall = Instant::now();
            let (sum_f, sum_b) = z
                .par_chunks_mut(step)
                .zip(r.par_chunks(step))
                .zip(slabs.par_iter())
                .map(|((z_c, r_c), slab)| match slab {
                    BlockSlabFactor::Jacobi(inv_diag) => {
                        let t0 = Instant::now();
                        apply_block_jacobi_pairs(inv_diag, r_c, z_c);
                        (u128::from(elapsed_ns(t0)), 0_u128)
                    }
                    BlockSlabFactor::Ic0(core) => {
                        let t0 = Instant::now();
                        core.apply_fwd(r_c, z_c);
                        let f_ns = elapsed_ns(t0);
                        let t1 = Instant::now();
                        core.apply_bwd(z_c);
                        (u128::from(f_ns), u128::from(elapsed_ns(t1)))
                    }
                })
                .reduce(|| (0_u128, 0_u128), |a, b| (a.0 + b.0, a.1 + b.1));
            let wall = elapsed_ns(t_wall);
            let tot = (sum_f + sum_b).max(1);
            let fwd_ns = u64::try_from((u128::from(wall) * sum_f) / tot).unwrap_or(wall);
            return (fwd_ns, wall.saturating_sub(fwd_ns));
        }
        if let Self::NestedDissection(fac) = self {
            return fac.apply_timed(r, z);
        }
        if let Self::Envelope(fac) = self {
            let t0 = Instant::now();
            let mut y = vec![[0.0_f64; 2]; fac.n_cells()];
            fac.forward(r, &mut y);
            let fwd_ns = elapsed_ns(t0);
            let t1 = Instant::now();
            fac.backward(&mut y, z);
            return (fwd_ns, elapsed_ns(t1));
        }
        let t0 = Instant::now();
        self.apply_fwd(r, z);
        let fwd_ns = elapsed_ns(t0);
        let t1 = Instant::now();
        self.apply_bwd(z);
        let bwd_ns = elapsed_ns(t1);
        (fwd_ns, bwd_ns)
    }

    /// Forward substitution `z = L^{-1} r` (or diagonal Jacobi scaling).
    #[inline]
    fn apply_fwd(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::BlockJacobi { inv_diag } => {
                apply_block_jacobi_pairs(inv_diag, r, z);
            }
            Self::Ic0 {
                nc,
                l_indptr,
                l_indices,
                l_blocks,
                diag_l_inv,
                ..
            } => {
                let (r_pairs, r_rem) = r.as_chunks::<2>();
                let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
                assert!(
                    r_rem.is_empty()
                        && z_rem.is_empty()
                        && r_pairs.len() == *nc
                        && z_pairs.len() == *nc
                );
                for (i, ri) in r_pairs.iter().enumerate() {
                    let s = u32_to_usize(l_indptr[i]);
                    let e = u32_to_usize(l_indptr[i + 1]);
                    let li = diag_l_inv[i];
                    let mut s0 = li[0] * ri[0];
                    let mut s1 = li[2] * ri[0] + li[3] * ri[1];
                    for (&j, g) in l_indices[s..e].iter().zip(l_blocks[s..e].iter()) {
                        let yj = z_pairs[u32_to_usize(j)];
                        s0 -= g[0] * yj[0] + g[1] * yj[1];
                        s1 -= g[2] * yj[0] + g[3] * yj[1];
                    }
                    z_pairs[i] = [s0, s1];
                }
            }
            Self::ParallelIc0 { .. } | Self::Envelope(_) | Self::NestedDissection(_) => {}
        }
    }

    /// Backward substitution `z <- L^{-T} z` in reversed row order (no-op for Jacobi).
    #[inline]
    fn apply_bwd(&self, z: &mut [f64]) {
        if let Self::Ic0 {
            nc,
            u_indptr,
            u_indices,
            u_blocks,
            diag_lt_inv,
            ..
        } = self
        {
            let nc_len = *nc;
            let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
            assert!(z_rem.is_empty() && z_pairs.len() == nc_len);
            for rev_i in 0..nc_len {
                let i = nc_len - 1 - rev_i;
                let s = u32_to_usize(u_indptr[rev_i]);
                let e = u32_to_usize(u_indptr[rev_i + 1]);
                let zi = z_pairs[i];
                let lt = diag_lt_inv[rev_i];
                let mut s0 = lt[0] * zi[0] + lt[1] * zi[1];
                let mut s1 = lt[3] * zi[1];
                for (&j, h) in u_indices[s..e].iter().zip(u_blocks[s..e].iter()) {
                    let zj = z_pairs[u32_to_usize(j)];
                    s0 -= h[0] * zj[0] + h[1] * zj[1];
                    s1 -= h[2] * zj[0] + h[3] * zj[1];
                }
                z_pairs[i] = [s0, s1];
            }
        }
    }
}

// - traits section                                                                   - //

trait PcgSystem {
    // required functions
    fn tag(&self) -> &'static str;
    fn validate_and_dim(&self, rhs_len: usize) -> Result<usize, NeutronicsError>;
    fn dim_checked(&self, rhs_len: usize) -> Result<usize, NeutronicsError>;
    fn matvec(&self, v: &[f64], out: &mut [f64]);
    fn matvec_dot(&self, v: &[f64], out: &mut [f64]) -> f64;
    fn precond_dot(&self, r: &[f64], z: &mut [f64]) -> f64;
    fn precond_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64);
    fn abs_matvec_norm(&self, x: &[f64]) -> f64;
}

impl PcgSystem for (&Bsr2x2MatrixF64, &Block2x2Precond) {
    // required functions
    fn tag(&self) -> &'static str {
        "SP3"
    }

    fn validate_and_dim(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        self.0.validate("SP3 PCG matrix")?;
        self.dim_checked(rhs_len)
    }

    fn dim_checked(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        let nc = u32_to_usize(self.0.n_cells);
        let n = 2 * nc;
        if rhs_len != n
            || self.0.indptr.len() != nc + 1
            || self.0.blocks.len() != self.0.indices.len()
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "SP3 rhs/BSR dimension mismatch (rhs={rhs_len}, 2*n_cells={n})"
            )));
        }
        Ok(n)
    }

    fn matvec(&self, v: &[f64], out: &mut [f64]) {
        sp3_matvec(self.0, v, out);
    }

    fn matvec_dot(&self, v: &[f64], out: &mut [f64]) -> f64 {
        sp3_matvec_dot(self.0, v, out)
    }

    fn precond_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        self.1.apply_dot(r, z)
    }

    fn precond_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64) {
        self.1.apply_profiled_dot(r, z)
    }

    fn abs_matvec_norm(&self, x: &[f64]) -> f64 {
        let nc = u32_to_usize(self.0.n_cells);
        let mut sum_sq = 0.0_f64;
        for i in 0..nc {
            let (s, e) = csr_row_range(&self.0.indptr, i);
            let mut a0 = 0.0_f64;
            let mut a1 = 0.0_f64;
            for k in s..e {
                let col = u32_to_usize(self.0.indices[k]);
                let x0 = x[2 * col].abs();
                let x1 = x[2 * col + 1].abs();
                let b = self.0.blocks[k];
                a0 += b[0].abs() * x0 + b[1].abs() * x1;
                a1 += b[2].abs() * x0 + b[3].abs() * x1;
            }
            sum_sq += a0 * a0 + a1 * a1;
        }
        sum_sq.sqrt()
    }
}

// - structures section                                                               - //

/// `SP3` PCG system using the [`CompactSp3`] operator for products (validation via the BSR).
struct CompactSp3System<'a> {
    bsr: &'a Bsr2x2MatrixF64,
    compact: &'a CompactSp3,
    precond: &'a Block2x2Precond,
}

impl PcgSystem for CompactSp3System<'_> {
    // required functions
    fn tag(&self) -> &'static str {
        "SP3"
    }

    fn validate_and_dim(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        (self.bsr, self.precond).validate_and_dim(rhs_len)
    }

    fn dim_checked(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        let n = (self.bsr, self.precond).dim_checked(rhs_len)?;
        if 2 * self.compact.nc != n {
            return Err(NeutronicsError::InvalidInput(
                "compact SP3 operator dimension mismatch".to_string(),
            ));
        }
        Ok(n)
    }

    fn matvec(&self, v: &[f64], out: &mut [f64]) {
        self.compact.matvec(v, out);
    }

    fn matvec_dot(&self, v: &[f64], out: &mut [f64]) -> f64 {
        self.compact.matvec_dot(v, out)
    }

    fn precond_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        self.precond.apply_dot(r, z)
    }

    fn precond_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64) {
        self.precond.apply_profiled_dot(r, z)
    }

    fn abs_matvec_norm(&self, x: &[f64]) -> f64 {
        (self.bsr, self.precond).abs_matvec_norm(x)
    }
}

impl PcgSystem for (&CsrMatrixF64, &ScalarPrecond) {
    // required functions
    fn tag(&self) -> &'static str {
        "P1"
    }

    fn validate_and_dim(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        self.0.validate("P1 PCG matrix")?;
        self.dim_checked(rhs_len)
    }

    fn dim_checked(&self, rhs_len: usize) -> Result<usize, NeutronicsError> {
        let n = u32_to_usize(self.0.n_rows);
        if u32_to_usize(self.0.n_cols) != n
            || rhs_len != n
            || self.0.indptr.len() != n + 1
            || self.0.values.len() != self.0.indices.len()
        {
            return Err(NeutronicsError::InvalidInput(
                "P1 matrix must be square and match rhs length".to_string(),
            ));
        }
        Ok(n)
    }

    fn matvec(&self, v: &[f64], out: &mut [f64]) {
        p1_matvec(self.0, v, out);
    }

    fn matvec_dot(&self, v: &[f64], out: &mut [f64]) -> f64 {
        p1_matvec_dot(self.0, v, out)
    }

    fn precond_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        self.1.apply_dot(r, z)
    }

    fn precond_profiled_dot(&self, r: &[f64], z: &mut [f64]) -> (u64, u64, f64) {
        self.1.apply_profiled_dot(r, z)
    }

    fn abs_matvec_norm(&self, x: &[f64]) -> f64 {
        let n = u32_to_usize(self.0.n_rows);
        let mut sum_sq = 0.0_f64;
        for i in 0..n {
            let (s, e) = csr_row_range(&self.0.indptr, i);
            let mut row_abs = 0.0_f64;
            for k in s..e {
                let col = u32_to_usize(self.0.indices[k]);
                row_abs += self.0.values[k].abs() * x[col].abs();
            }
            sum_sq += row_abs * row_abs;
        }
        sum_sq.sqrt()
    }
}

// - functions section                                                                - //

/// Fused `out = A v` returning `v . out` (timed as `spmv`).
#[inline]
fn timed_matvec_dot<S: PcgSystem>(
    sys: &S,
    v: &[f64],
    out: &mut [f64],
    prof: &mut Option<&mut KrylovProfile>,
) -> f64 {
    if let Some(p) = prof.as_deref_mut() {
        let t0 = Instant::now();
        let d = sys.matvec_dot(v, out);
        p.spmv_ns = p.spmv_ns.saturating_add(elapsed_ns(t0));
        d
    } else {
        sys.matvec_dot(v, out)
    }
}

/// Fused `z = M^{-1} r` returning `r . z` (timed as `precond`).
#[inline]
fn timed_precond_dot<S: PcgSystem>(
    sys: &S,
    r: &[f64],
    z: &mut [f64],
    prof: &mut Option<&mut KrylovProfile>,
) -> f64 {
    if let Some(p) = prof.as_deref_mut() {
        let (fwd_ns, bwd_ns, d) = sys.precond_profiled_dot(r, z);
        p.precond_fwd_ns = p.precond_fwd_ns.saturating_add(fwd_ns);
        p.precond_bwd_ns = p.precond_bwd_ns.saturating_add(bwd_ns);
        p.precond_ns = p.precond_ns.saturating_add(fwd_ns.saturating_add(bwd_ns));
        d
    } else {
        sys.precond_dot(r, z)
    }
}

/// Profiled wrapper around [`dot`], crediting `dot_ns` and `vec_ns` when `prof` is `Some`.
#[inline]
fn timed_dot(a: &[f64], b: &[f64], prof: &mut Option<&mut KrylovProfile>) -> f64 {
    if let Some(p) = prof.as_deref_mut() {
        let t0 = Instant::now();
        let d = dot(a, b);
        let ns = elapsed_ns(t0);
        p.dot_ns = p.dot_ns.saturating_add(ns);
        p.vec_ns = p.vec_ns.saturating_add(ns);
        d
    } else {
        dot(a, b)
    }
}

/// Fused `x += alpha * p`, `r -= alpha * ap`, returning `||r||_2^2` with 4-way unrolled accumulators.
#[inline]
fn axpy_norm2_chunk(
    x: &mut [f64],
    r: &mut [f64],
    p_dir: &[f64],
    ap: &[f64],
    alpha: f64,
) -> f64 {
    let n = x.len();
    let (xc, xr) = x[..n].as_chunks_mut::<4>();
    let (rc, rr) = r[..n].as_chunks_mut::<4>();
    let (pc, pr_tail) = p_dir[..n].as_chunks::<4>();
    let (apc, apr) = ap[..n].as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (((xv, rv), pv), apv) in xc
        .iter_mut()
        .zip(rc.iter_mut())
        .zip(pc.iter())
        .zip(apc.iter())
    {
        xv[0] += alpha * pv[0];
        xv[1] += alpha * pv[1];
        xv[2] += alpha * pv[2];
        xv[3] += alpha * pv[3];
        let r0 = rv[0] - alpha * apv[0];
        let r1 = rv[1] - alpha * apv[1];
        let r2 = rv[2] - alpha * apv[2];
        let r3 = rv[3] - alpha * apv[3];
        rv[0] = r0;
        rv[1] = r1;
        rv[2] = r2;
        rv[3] = r3;
        s0 += r0 * r0;
        s1 += r1 * r1;
        s2 += r2 * r2;
        s3 += r3 * r3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (((xv, rv), &pv), &apv) in xr
        .iter_mut()
        .zip(rr.iter_mut())
        .zip(pr_tail.iter())
        .zip(apr.iter())
    {
        *xv += alpha * pv;
        let rn = *rv - alpha * apv;
        *rv = rn;
        sum += rn * rn;
    }
    sum
}

/// Parallel/serial fused `PCG` state update returning the squared recursive residual norm.
#[inline]
fn timed_pcg_axpy_norm2(
    x: &mut [f64],
    r: &mut [f64],
    p_dir: &[f64],
    ap: &[f64],
    alpha: f64,
    prof: &mut Option<&mut KrylovProfile>,
) -> f64 {
    let t0 = prof.as_ref().map(|_| Instant::now());
    let n = x.len();
    let sum = if n >= PAR_VEC_THRESHOLD {
        let chunk_elems = ((n / 4).div_ceil(parallel_slab_count()) * 4).max(4096);
        let n_slabs = n.div_ceil(chunk_elems);
        if n_slabs <= MAX_PAR_SLABS {
            let mut partial = [0.0_f64; MAX_PAR_SLABS];
            x[..n]
                .par_chunks_mut(chunk_elems)
                .zip(r[..n].par_chunks_mut(chunk_elems))
                .zip(p_dir[..n].par_chunks(chunk_elems))
                .zip(ap[..n].par_chunks(chunk_elems))
                .zip(partial[..n_slabs].par_iter_mut())
                .for_each(|((((xc, rc), pc), apc), p_out)| {
                    *p_out = axpy_norm2_chunk(xc, rc, pc, apc, alpha);
                });
            partial[..n_slabs].iter().sum()
        } else {
            let chunk_sums: Vec<f64> = x[..n]
                .par_chunks_mut(chunk_elems)
                .zip(r[..n].par_chunks_mut(chunk_elems))
                .zip(p_dir[..n].par_chunks(chunk_elems))
                .zip(ap[..n].par_chunks(chunk_elems))
                .map(|(((xc, rc), pc), apc)| axpy_norm2_chunk(xc, rc, pc, apc, alpha))
                .collect();
            chunk_sums.into_iter().sum()
        }
    } else {
        axpy_norm2_chunk(x, r, p_dir, ap, alpha)
    };
    if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t0) {
        let ns = elapsed_ns(start);
        pr.axpy_ns = pr.axpy_ns.saturating_add(ns);
        pr.vec_ns = pr.vec_ns.saturating_add(ns);
    }
    sum
}

/// Parallel/serial `PCG` search-direction update `p_dir = z + beta * p_dir`.
#[inline]
fn timed_pcg_direction(
    p_dir: &mut [f64],
    z: &[f64],
    beta: f64,
    prof: &mut Option<&mut KrylovProfile>,
) {
    let t0 = prof.as_ref().map(|_| Instant::now());
    let n = p_dir.len();
    if n >= PAR_VEC_THRESHOLD {
        let chunk_elems = ((n / 4).div_ceil(parallel_slab_count()) * 4).max(4096);
        p_dir
            .par_chunks_mut(chunk_elems)
            .zip(z.par_chunks(chunk_elems))
            .for_each(|(pc, zc)| {
                for (pk, &zk) in pc.iter_mut().zip(zc.iter()) {
                    *pk = zk + beta * *pk;
                }
            });
    } else {
        for (pk, &zk) in p_dir.iter_mut().zip(z.iter()) {
            *pk = zk + beta * *pk;
        }
    }
    if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t0) {
        let ns = elapsed_ns(start);
        pr.axpy_ns = pr.axpy_ns.saturating_add(ns);
        pr.vec_ns = pr.vec_ns.saturating_add(ns);
    }
}

// - enumerations section                                                             - //

/// Outcome of recomputing the true residual `b - A x` during `PCG`.
enum RefreshOutcome {
    Converged,
    Refreshed(f64),
    MaxRefreshes,
}

// - functions section                                                                - //

/// Recomputes `r = b - A x` to guard against recursive residual drift; restarts search direction
/// up to twice and accepts the roundoff floor `64 * eps * (||b|| + |||A| |x|||)`.
fn pcg_check_and_refresh<S: PcgSystem>(
    sys: &S,
    rhs: &[f64],
    (abs_tol, b_norm): (f64, f64),
    x: &[f64],
    ap_r_z_p: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
    refreshes: &mut u32,
    prof: &mut Option<&mut KrylovProfile>,
) -> Result<RefreshOutcome, NeutronicsError> {
    let (ap_work, r, z, p_dir) = ap_r_z_p;
    let t_ref = prof.as_ref().map(|_| Instant::now());
    sys.matvec(x, ap_work);
    let mut r_ex = 0.0_f64;
    for k in 0..x.len() {
        let rk = rhs[k] - ap_work[k];
        r[k] = rk;
        r_ex += rk * rk;
    }
    let true_res = r_ex.sqrt();
    if true_res <= abs_tol {
        if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t_ref) {
            pr.refresh_ns = pr.refresh_ns.saturating_add(elapsed_ns(start));
        }
        return Ok(RefreshOutcome::Converged);
    }
    if *refreshes >= 2 {
        let roundoff_floor = 64.0 * f64::EPSILON * (b_norm + sys.abs_matvec_norm(x));
        if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t_ref) {
            pr.refresh_ns = pr.refresh_ns.saturating_add(elapsed_ns(start));
        }
        if true_res <= roundoff_floor {
            return Ok(RefreshOutcome::Converged);
        }
        return Ok(RefreshOutcome::MaxRefreshes);
    }
    *refreshes += 1;
    if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t_ref) {
        pr.residual_refreshes = pr.residual_refreshes.saturating_add(1);
        pr.refresh_ns = pr.refresh_ns.saturating_add(elapsed_ns(start));
    }
    let rz = timed_precond_dot(sys, r, z, prof);
    p_dir.copy_from_slice(z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(NeutronicsError::NonConverged(format!(
            "{} PCG preconditioner breakdown after residual refresh",
            sys.tag()
        )));
    }
    Ok(RefreshOutcome::Refreshed(rz))
}

// - structures section                                                               - //

/// Reusable scratch vectors (`ap`, `r`, `z`, `p_dir`) for zero-allocation `PCG` solves.
#[derive(Default)]
pub(crate) struct PcgWorkspace {
    pub(crate) ap: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) z: Vec<f64>,
    pub(crate) p_dir: Vec<f64>,
}

impl PcgWorkspace {
    // functions
    fn ensure(&mut self, n: usize) {
        if self.ap.len() < n {
            self.ap.resize(n, 0.0);
            self.r.resize(n, 0.0);
            self.z.resize(n, 0.0);
            self.p_dir.resize(n, 0.0);
        }
    }
}

// - functions section                                                                - //

/// Initializes `x_out` and residual `r = b - A x_out` (or zero guess if disabled/non-finite);
/// returns `true` if the initial residual already meets `abs_tol`.
fn init_pcg_residual<S: PcgSystem>(
    sys: &S,
    rhs: &[f64],
    x_out: &mut [f64],
    cfg: (bool, f64, f64),
    ws: &mut PcgWorkspace,
    prof: &mut Option<&mut KrylovProfile>,
) -> bool {
    let (use_x_as_init, tol, abs_tol) = cfg;
    let n = rhs.len();
    let t_alloc = prof.as_ref().map(|_| Instant::now());
    let valid_init = use_x_as_init && x_out.iter().all(|v| v.is_finite());
    ws.ensure(n);
    let (ap, r) = (&mut ws.ap[..n], &mut ws.r[..n]);
    if valid_init {
        sys.matvec(x_out, ap);
        for ((rk, &bi), &axi) in r.iter_mut().zip(rhs).zip(ap.iter()) {
            *rk = bi - axi;
        }
    } else {
        x_out.fill(0.0);
        r.copy_from_slice(rhs);
    }
    if let (Some(pr), Some(start)) = (prof.as_deref_mut(), t_alloc) {
        pr.alloc_init_ns = pr.alloc_init_ns.saturating_add(elapsed_ns(start));
    }
    (valid_init || tol >= 1.0) && timed_dot(r, r, prof).sqrt() <= abs_tol
}

/// Zero-allocation in-place `PCG` solver driver writing the solution directly into `x_out`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation in-place PCG driver writing directly into x_out"
)]
fn solve_pcg_generic_into_slice<S: PcgSystem>(
    sys: &S,
    rhs: &[f64],
    x_out: &mut [f64],
    use_x_as_init: bool,
    tol: f64,
    max_iter: usize,
    validate_matrix: bool,
    ws: &mut PcgWorkspace,
    mut prof: Option<&mut KrylovProfile>,
) -> Result<usize, NeutronicsError> {
    let n = if validate_matrix {
        sys.validate_and_dim(rhs.len())?
    } else {
        sys.dim_checked(rhs.len())?
    };
    let tag = sys.tag();
    if x_out.len() != n {
        return Err(NeutronicsError::InvalidInput(format!(
            "{tag} PCG x_out length ({}) != {n}",
            x_out.len()
        )));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid PCG tol {tol}"
        )));
    }
    let b_norm = timed_dot(rhs, rhs, &mut prof).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(format!(
            "{tag} PCG rhs contains non-finite value"
        )));
    }
    if let Some(p) = prof.as_deref_mut() {
        p.calls = p.calls.saturating_add(1);
    }
    if b_norm == 0.0 {
        x_out.fill(0.0);
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    if init_pcg_residual(
        sys,
        rhs,
        x_out,
        (use_x_as_init, tol, abs_tol),
        ws,
        &mut prof,
    ) {
        return Ok(0);
    }
    let (ap, r, z, p_dir) = (
        &mut ws.ap[..n],
        &mut ws.r[..n],
        &mut ws.z[..n],
        &mut ws.p_dir[..n],
    );

    let mut rz_old = timed_precond_dot(sys, r, z, &mut prof);
    p_dir.copy_from_slice(z);
    if !rz_old.is_finite() || rz_old <= 0.0 {
        return Err(NeutronicsError::NonConverged(format!(
            "{tag} PCG initial preconditioner breakdown"
        )));
    }
    let mut residual_refreshes = 0u32;

    for iter in 0..max_iter {
        let p_ap = timed_matvec_dot(sys, p_dir, ap, &mut prof);
        if !p_ap.is_finite() || p_ap <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "{tag} PCG non-positive curvature p^T A p = {p_ap} at iter {iter}"
            )));
        }
        let alpha = rz_old / p_ap;
        let r_sq = timed_pcg_axpy_norm2(x_out, r, p_dir, ap, alpha, &mut prof);
        if let Some(pr) = prof.as_deref_mut() {
            pr.iters = pr.iters.saturating_add(1);
        }
        if r_sq.sqrt() <= abs_tol {
            if iter == 0 && residual_refreshes == 0 && r_sq.sqrt() <= 0.5 * abs_tol {
                return Ok(1);
            }
            if tol >= 1.0e-6 && residual_refreshes == 0 {
                return Ok(iter + 1);
            }
            match pcg_check_and_refresh(
                sys,
                rhs,
                (abs_tol, b_norm),
                x_out,
                (ap, r, z, p_dir),
                &mut residual_refreshes,
                &mut prof,
            )? {
                RefreshOutcome::Converged => return Ok(iter + 1),
                RefreshOutcome::Refreshed(rz) => {
                    rz_old = rz;
                    continue;
                }
                RefreshOutcome::MaxRefreshes => break,
            }
        }
        let rz_new = timed_precond_dot(sys, r, z, &mut prof);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(NeutronicsError::NonConverged(format!(
                "{tag} PCG preconditioner breakdown"
            )));
        }
        timed_pcg_direction(p_dir, z, rz_new / rz_old, &mut prof);
        rz_old = rz_new;
    }

    Err(NeutronicsError::NonConverged(format!(
        "{tag} PCG did not converge in {max_iter} iterations"
    )))
}

/// Workspace-backed `PCG` driver returning a newly allocated solution vector and iteration count.
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-backed PCG driver"
)]
fn solve_pcg_generic_into<S: PcgSystem>(
    sys: &S,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    validate_matrix: bool,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    let mut x = match x0 {
        Some(init) if init.len() == rhs.len() => init.to_vec(),
        _ => vec![0.0_f64; rhs.len()],
    };
    let use_init = x0.is_some_and(|init| init.len() == rhs.len());
    let iters = solve_pcg_generic_into_slice(
        sys,
        rhs,
        &mut x,
        use_init,
        tol,
        max_iter,
        validate_matrix,
        ws,
        prof,
    )?;
    Ok((x, iters))
}

/// Convenience `PCG` driver that allocates a temporary [`PcgWorkspace`] per call.
fn solve_pcg_generic<S: PcgSystem>(
    sys: &S,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    validate_matrix: bool,
    prof: Option<&mut KrylovProfile>,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    let mut ws = PcgWorkspace::default();
    solve_pcg_generic_into(sys, rhs, x0, tol, max_iter, validate_matrix, &mut ws, prof)
}

/// Validates `mat`, attempts a compact `2`-value face-coupling matvec wrapper, and solves `SP3` `PCG`.
pub(crate) fn solve_sp3_pcg_into(
    mat: &Bsr2x2MatrixF64,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    prof: Option<&mut KrylovProfile>,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    mat.validate("SP3 PCG matrix")?;
    // One pass builds the compact (2-value face coupling) operator; its products are bitwise
    // identical to the BSR kernels while streaming ~40 % fewer bytes per PCG iteration.
    if let Some(compact) = CompactSp3::try_from_bsr(mat)? {
        let mut ws = PcgWorkspace::default();
        return solve_sp3_compact_pcg_ws_into(
            mat, &compact, precond, rhs, x0, tol, max_iter, &mut ws, prof,
        );
    }
    solve_pcg_generic(&(mat, precond), rhs, x0, tol, max_iter, false, prof)
}

/// Workspace-reusing in-place `SP3` `PCG` on a pre-validated BSR matrix.
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-reusing in-place SP3 PCG helper"
)]
pub(crate) fn solve_sp3_pcg_validated_ws_into_slice(
    mat: &Bsr2x2MatrixF64,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x_out: &mut [f64],
    use_x_as_init: bool,
    tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<usize, NeutronicsError> {
    solve_pcg_generic_into_slice(
        &(mat, precond),
        rhs,
        x_out,
        use_x_as_init,
        tol,
        max_iter,
        false,
        ws,
        prof,
    )
}

/// Workspace-reusing in-place `SP3` PCG on a pre-validated BSR matrix using [`CompactSp3`].
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-reusing in-place compact SP3 PCG helper"
)]
pub(crate) fn solve_sp3_compact_pcg_ws_into_slice(
    mat: &Bsr2x2MatrixF64,
    compact: &CompactSp3,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x_out: &mut [f64],
    use_x_as_init: bool,
    tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<usize, NeutronicsError> {
    let sys = CompactSp3System {
        bsr: mat,
        compact,
        precond,
    };
    solve_pcg_generic_into_slice(
        &sys,
        rhs,
        x_out,
        use_x_as_init,
        tol,
        max_iter,
        false,
        ws,
        prof,
    )
}

/// Workspace-reusing `SP3` PCG on a pre-validated BSR matrix using its [`CompactSp3`] products.
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-reusing compact SP3 PCG helper"
)]
pub(crate) fn solve_sp3_compact_pcg_ws_into(
    mat: &Bsr2x2MatrixF64,
    compact: &CompactSp3,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    let sys = CompactSp3System {
        bsr: mat,
        compact,
        precond,
    };
    solve_pcg_generic_into(&sys, rhs, x0, tol, max_iter, false, ws, prof)
}

/// Validates `mat` and solves scalar `P1` `PCG` with optional initial guess and profile.
pub(crate) fn solve_p1_pcg_into(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
    prof: Option<&mut KrylovProfile>,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    solve_pcg_generic(&(mat, precond), rhs, x0, tol, max_iter, true, prof)
}

/// Workspace-reusing in-place `P1` `PCG` on a pre-validated scalar CSR matrix.
#[allow(
    clippy::too_many_arguments,
    reason = "internal workspace-reusing in-place P1 PCG helper"
)]
pub(crate) fn solve_p1_pcg_validated_ws_into_slice(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    rhs: &[f64],
    x_out: &mut [f64],
    use_x_as_init: bool,
    tol: f64,
    max_iter: usize,
    ws: &mut PcgWorkspace,
    prof: Option<&mut KrylovProfile>,
) -> Result<usize, NeutronicsError> {
    solve_pcg_generic_into_slice(
        &(mat, precond),
        rhs,
        x_out,
        use_x_as_init,
        tol,
        max_iter,
        false,
        ws,
        prof,
    )
}

/// Solves SPD `Bsr2x2MatrixF64` system `mat * x = rhs` via preconditioned PCG with optional warm start.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions or tolerance fail validation, PCG breaks down, or max iterations are reached.
pub fn solve_sp3_pcg_precond(
    mat: &Bsr2x2MatrixF64,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    solve_sp3_pcg_into(mat, precond, rhs, x0, tol, max_iter, None)
}

/// Solves SPD `Bsr2x2MatrixF64` system `mat * x = rhs` via PCG and records [`KrylovProfile`] counters.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions or tolerance fail validation, PCG breaks down, or max iterations are reached.
pub fn solve_sp3_pcg_profiled(
    mat: &Bsr2x2MatrixF64,
    precond: &Block2x2Precond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, KrylovProfile), NeutronicsError> {
    let mut prof = KrylovProfile::default();
    let (x, iters) =
        solve_sp3_pcg_into(mat, precond, rhs, x0, tol, max_iter, Some(&mut prof))?;
    Ok((x, iters, prof))
}

/// Solves SPD `CsrMatrixF64` system `mat * x = rhs` via preconditioned PCG with optional warm start.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions or tolerance fail validation, PCG breaks down, or max iterations are reached.
pub fn solve_p1_pcg_precond(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError> {
    solve_p1_pcg_into(mat, precond, rhs, x0, tol, max_iter, None)
}

/// Solves SPD `CsrMatrixF64` system `mat * x = rhs` via PCG and records [`KrylovProfile`] counters.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions or tolerance fail validation, PCG breaks down, or max iterations are reached.
pub fn solve_p1_pcg_profiled(
    mat: &CsrMatrixF64,
    precond: &ScalarPrecond,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, KrylovProfile), NeutronicsError> {
    let mut prof = KrylovProfile::default();
    let (x, iters) =
        solve_p1_pcg_into(mat, precond, rhs, x0, tol, max_iter, Some(&mut prof))?;
    Ok((x, iters, prof))
}

/// Executes one right-preconditioned flexible `GMRES(m)` Arnoldi cycle using allocating callbacks.
fn gmres_arnoldi_cycle<FMat, FPrec>(
    n: usize,
    m: usize,
    abs_tol: f64,
    apply_a: &mut FMat,
    apply_precond: &mut FPrec,
    b: &[f64],
    state: &mut (&mut [f64], &mut usize),
) -> Result<bool, NeutronicsError>
where
    FMat: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
    FPrec: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
{
    let (x, total_iters) = (&mut *state.0, &mut *state.1);
    let ax = apply_a(x)?;
    let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
    let beta = dot(&r, &r).sqrt();
    if !beta.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "GMRES residual non-finite".to_string(),
        ));
    }
    if beta <= abs_tol {
        return Ok(true);
    }

    let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    let mut z_list: Vec<Vec<f64>> = Vec::with_capacity(m);
    v.push(r.iter().map(|&ri| ri / beta).collect());

    let mut h = vec![vec![0.0_f64; m]; m + 1];
    let mut cs = vec![0.0_f64; m];
    let mut sn = vec![0.0_f64; m];
    let mut g = vec![0.0_f64; m + 1];
    g[0] = beta;

    let mut k_done = 0usize;
    for j in 0..m {
        let z_j = apply_precond(&v[j])?;
        let mut w = apply_a(&z_j)?;
        z_list.push(z_j);

        for _pass in 0..2 {
            for (i, v_i) in v.iter().enumerate().take(j + 1) {
                let hij = dot(&w, v_i);
                h[i][j] += hij;
                // Zipped (bounds-check-free, vectorizable) MGS update; same arithmetic order.
                for (w_r, &v_r) in w.iter_mut().zip(v_i.iter()) {
                    *w_r -= hij * v_r;
                }
            }
        }
        let h_next = dot(&w, &w).sqrt();
        h[j + 1][j] = h_next;
        if h_next > 1.0e-30 {
            let inv_h = 1.0 / h_next;
            v.push(w.iter().map(|&wi| wi * inv_h).collect());
        } else {
            v.push(vec![0.0; n]);
        }

        for i in 0..j {
            let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
            h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
            h[i][j] = tmp;
        }
        let rho = h[j][j].hypot(h[j + 1][j]);
        if rho > 0.0 {
            cs[j] = h[j][j] / rho;
            sn[j] = h[j + 1][j] / rho;
        } else {
            cs[j] = 1.0;
            sn[j] = 0.0;
        }
        h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
        h[j + 1][j] = 0.0;

        let g_next = -sn[j] * g[j];
        g[j] *= cs[j];
        g[j + 1] = g_next;

        *total_iters += 1;
        k_done = j + 1;
        if g[j + 1].abs() <= abs_tol || h_next <= 1.0e-30 {
            break;
        }
    }

    let mut y = vec![0.0_f64; k_done];
    for i in (0..k_done).rev() {
        let mut sum = g[i];
        for col in (i + 1)..k_done {
            sum -= h[i][col] * y[col];
        }
        if h[i][i].abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "GMRES singular Hessenberg pivot".to_string(),
            ));
        }
        y[i] = sum / h[i][i];
    }
    for (&yj, z_j) in y.iter().zip(z_list.iter()) {
        for (x_r, &z_r) in x.iter_mut().zip(z_j.iter()) {
            *x_r += yj * z_r;
        }
    }
    Ok(g[k_done].abs() <= abs_tol)
}

/// Matrix-free right-preconditioned restarted `GMRES(m)` solving `A x = b` (`ATOME-SPEC-02` Sec. 2.3).
/// Uses twice-applied Modified Gram-Schmidt for orthogonality down to `< 1e-13` Verification Mode tolerances.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions/tolerance are invalid, operator closures fail, or GMRES does not converge.
#[allow(
    clippy::too_many_arguments,
    reason = "public matrix-free GMRES signature exposes operator, preconditioner, and solver controls"
)]
pub fn gmres_matrix_free<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_precond: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    restart: usize,
    tol: f64,
    max_restarts: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError>
where
    FMat: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
    FPrec: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
{
    if b.len() != n || restart == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "invalid GMRES dimensions, restart, or tolerance".to_string(),
        ));
    }
    let m = restart.min(n).max(1);
    let b_norm = dot(b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "GMRES rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;

    let mut x = match x0 {
        Some(init) if init.len() == n => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let mut total_iters = 0usize;

    let mut state = (x.as_mut_slice(), &mut total_iters);
    for _cycle in 0..=max_restarts {
        if gmres_arnoldi_cycle(
            n,
            m,
            abs_tol,
            &mut apply_a,
            &mut apply_precond,
            b,
            &mut state,
        )? {
            return Ok((x, total_iters));
        }
    }

    // Final exact residual check
    let ax = apply_a(&x)?;
    let r_norm = b
        .iter()
        .zip(&ax)
        .map(|(bi, axi)| (bi - axi).powi(2))
        .sum::<f64>()
        .sqrt();
    if r_norm <= abs_tol {
        Ok((x, total_iters))
    } else {
        Err(NeutronicsError::NonConverged(format!(
            "GMRES did not converge in {total_iters} iterations (rel_res={:.3e})",
            r_norm / b_norm
        )))
    }
}

// - structures section                                                               - //

/// Reusable Arnoldi basis, preconditioned directions, Hessenberg, and Givens buffers for `FGMRES(m)`.
#[derive(Default)]
pub struct GmresWorkspace {
    w: Vec<f64>,
    v: Vec<f64>,
    z: Vec<f64>,
    h: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y: Vec<f64>,
}

impl GmresWorkspace {
    // functions
    fn ensure(&mut self, n: usize, m: usize) {
        if self.w.len() < n {
            self.w.resize(n, 0.0);
        }
        let v_need = (m + 1) * n;
        if self.v.len() < v_need {
            self.v.resize(v_need, 0.0);
        }
        let z_need = m * n;
        if self.z.len() < z_need {
            self.z.resize(z_need, 0.0);
        }
        let h_need = (m + 1) * m;
        if self.h.len() < h_need {
            self.h.resize(h_need, 0.0);
        }
        if self.cs.len() < m {
            self.cs.resize(m, 0.0);
            self.sn.resize(m, 0.0);
            self.y.resize(m, 0.0);
        }
        if self.g.len() < m + 1 {
            self.g.resize(m + 1, 0.0);
        }
    }
}

// - functions section                                                                - //

/// Executes one zero-allocation flexible `GMRES(m)` cycle with two-pass classical Gram-Schmidt
/// re-orthogonalization and Givens rotations over `ws`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation restarted GMRES Arnoldi cycle"
)]
fn gmres_arnoldi_cycle_ws<FMat, FPrec>(
    n: usize,
    m: usize,
    abs_tol: f64,
    apply_a: &mut FMat,
    apply_precond: &mut FPrec,
    b: &[f64],
    x: &mut [f64],
    ws: &mut GmresWorkspace,
    total_iters: &mut usize,
) -> Result<bool, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]) -> Result<(), NeutronicsError>,
    FPrec: FnMut(&[f64], &mut [f64]) -> Result<(), NeutronicsError>,
{
    apply_a(x, &mut ws.w[..n])?;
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

    for (dst, &src) in ws.v[..n].iter_mut().zip(&ws.w[..n]) {
        *dst = src / beta;
    }
    ws.h[..(m + 1) * m].fill(0.0);
    ws.g[..=m].fill(0.0);
    ws.g[0] = beta;

    let mut k_done = 0usize;
    for j in 0..m {
        let z_off = j * n;
        apply_precond(&ws.v[z_off..z_off + n], &mut ws.z[z_off..z_off + n])?;
        apply_a(&ws.z[z_off..z_off + n], &mut ws.w[..n])?;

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
        let rho = ws.h[j * m + j].hypot(ws.h[(j + 1) * m + j]);
        if rho > 0.0 {
            ws.cs[j] = ws.h[j * m + j] / rho;
            ws.sn[j] = ws.h[(j + 1) * m + j] / rho;
        } else {
            ws.cs[j] = 1.0;
            ws.sn[j] = 0.0;
        }
        ws.h[j * m + j] = ws.cs[j] * ws.h[j * m + j] + ws.sn[j] * ws.h[(j + 1) * m + j];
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
        for (xr, &zr) in x[..n].iter_mut().zip(z_j) {
            *xr += yj * zr;
        }
    }
    Ok(ws.g[k_done].abs() <= abs_tol)
}

/// Zero-allocation restarted flexible `GMRES(m)` driver writing the solution into `x_out`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation restarted GMRES(m) driver"
)]
/// Reusable-workspace variant of [`gmres_matrix_free`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid tolerances/dimensions, operator failure, or non-convergence.
pub fn gmres_matrix_free_ws<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_precond: FPrec,
    b: &[f64],
    x_out: &mut [f64],
    x0: Option<&[f64]>,
    restart: usize,
    tol: f64,
    max_restarts: usize,
    ws: &mut GmresWorkspace,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]) -> Result<(), NeutronicsError>,
    FPrec: FnMut(&[f64], &mut [f64]) -> Result<(), NeutronicsError>,
{
    if b.len() != n || x_out.len() != n || restart == 0 || !tol.is_finite() || tol <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(
            "invalid GMRES dimensions, restart, or tolerance".to_string(),
        ));
    }
    let m = restart.min(n).max(1);
    let b_norm = dot(b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "GMRES rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        x_out.fill(0.0);
        return Ok(0);
    }
    let abs_tol = tol * b_norm;
    ws.ensure(n, m);
    match x0 {
        Some(init) if init.len() == n => x_out.copy_from_slice(init),
        _ => x_out.fill(0.0),
    }
    let mut total_iters = 0usize;
    for _cycle in 0..=max_restarts {
        if gmres_arnoldi_cycle_ws(
            n,
            m,
            abs_tol,
            &mut apply_a,
            &mut apply_precond,
            b,
            x_out,
            ws,
            &mut total_iters,
        )? {
            return Ok(total_iters);
        }
    }

    apply_a(x_out, &mut ws.w[..n])?;
    let r_norm = b
        .iter()
        .zip(&ws.w[..n])
        .map(|(bi, axi)| (bi - axi).powi(2))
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

/// Matrix-free right-preconditioned `BiCGSTAB` fallback for non-symmetric linear systems.
///
/// # Errors
/// Returns [`NeutronicsError`] if dimensions/tolerance are invalid, closures fail, or `BiCGSTAB` breaks down / diverges.
pub fn bicgstab_matrix_free<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_precond: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize), NeutronicsError>
where
    FMat: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
    FPrec: FnMut(&[f64]) -> Result<Vec<f64>, NeutronicsError>,
{
    if b.len() != n || !tol.is_finite() || tol <= 0.0 {
        return Err(NeutronicsError::InvalidInput(
            "invalid BiCGSTAB dimensions or tolerance".to_string(),
        ));
    }
    let b_norm = dot(b, b).sqrt();
    if !b_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "BiCGSTAB rhs contains non-finite value".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok((vec![0.0; n], 0));
    }
    let abs_tol = tol * b_norm;
    let breakdown_tol = 1.0e-30 * (b_norm * b_norm).max(1.0e-300);

    let mut x = match x0 {
        Some(init) if init.len() == n => init.to_vec(),
        _ => vec![0.0_f64; n],
    };
    let ax0 = apply_a(&x)?;
    let mut r: Vec<f64> = b.iter().zip(&ax0).map(|(bi, axi)| bi - axi).collect();
    if dot(&r, &r).sqrt() <= abs_tol {
        return Ok((x, 0));
    }

    let r_hat = r.clone();
    let mut p = r.clone();
    let mut rho_old = dot(&r_hat, &r);

    for iter in 0..max_iter {
        if rho_old.abs() <= breakdown_tol || !rho_old.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB rho breakdown".to_string(),
            ));
        }
        let y = apply_precond(&p)?;
        let v = apply_a(&y)?;
        let denom = dot(&r_hat, &v);
        if denom.abs() <= breakdown_tol || !denom.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB alpha breakdown".to_string(),
            ));
        }
        let alpha = rho_old / denom;
        let s: Vec<f64> = r.iter().zip(&v).map(|(ri, vi)| ri - alpha * vi).collect();
        if dot(&s, &s).sqrt() <= abs_tol {
            for k in 0..n {
                x[k] += alpha * y[k];
            }
            return Ok((x, iter + 1));
        }

        let z = apply_precond(&s)?;
        let t = apply_a(&z)?;
        let tt = dot(&t, &t);
        if tt <= breakdown_tol || !tt.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega breakdown".to_string(),
            ));
        }
        let omega = dot(&t, &s) / tt;
        for k in 0..n {
            x[k] += alpha * y[k] + omega * z[k];
            r[k] = s[k] - omega * t[k];
        }
        if dot(&r, &r).sqrt() <= abs_tol {
            return Ok((x, iter + 1));
        }
        let rho_new = dot(&r_hat, &r);
        if omega.abs() <= 1.0e-30 {
            return Err(NeutronicsError::NonConverged(
                "BiCGSTAB omega == 0 breakdown".to_string(),
            ));
        }
        let beta = (rho_new / rho_old) * (alpha / omega);
        for k in 0..n {
            p[k] = r[k] + beta * (p[k] - omega * v[k]);
        }
        rho_old = rho_new;
    }

    Err(NeutronicsError::NonConverged(format!(
        "BiCGSTAB did not converge in {max_iter} iterations"
    )))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sp3::{assemble_within_group_p1, assemble_within_group_sp3};
    use atome_kernel::cast::usize_to_f64;
    use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};

    #[test]
    fn ic0_reduces_pcg_iterations_versus_jacobi_and_agrees_to_1e13() {
        let nr = 10usize;
        let nz = 10usize;
        let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 4.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 5.0).collect();
        let regs: Vec<usize> =
            (0..(nr * nz)).map(|k| usize::from((k % nr) >= 5)).collect();
        let mesh = RzMesh::new(
            r_edges,
            z_edges,
            regs.clone(),
            BoundaryCond::albedo(vec![0.1]),
        )
        .unwrap();
        let nc = mesh.num_cells();

        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.24],
        };
        let xs = atome_data::MacroXsField::from_cell_arrays(
            nc,
            1,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![0.28; nc],
                sig_tr: vec![0.25; nc],
                sig_t2: vec![0.27; nc],
                d0: vec![1.33; nc],
                d2: vec![0.85; nc],
                sig_a: vec![0.04; nc],
                nu_sig_f: vec![0.0; nc],
                kappa_prompt_sig_f: vec![0.0; nc],
                kappa_decay_sig_f: vec![0.0; nc],
                chi: vec![1.0; nc],
                chi_p: vec![1.0; nc],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-8; nc],
                sig_s0: {
                    let csr = std::sync::Arc::new(diag_csr);
                    vec![csr; nc]
                },
            },
        )
        .unwrap();

        // P1 IC(0) vs Block-Jacobi
        let (mat_p1, _) = assemble_within_group_p1(&mesh, &xs, 0).unwrap();
        let rhs_p1: Vec<f64> = mesh.cell_volumes().to_vec();
        let p_jac = ScalarPrecond::build(&mat_p1, PrecondKind::BlockJacobi).unwrap();
        let p_ic0 = ScalarPrecond::build(&mat_p1, PrecondKind::Ic0).unwrap();
        let (x_jac, it_jac) =
            solve_p1_pcg_precond(&mat_p1, &p_jac, &rhs_p1, None, 1e-13, 5000).unwrap();
        let (x_ic0, it_ic0) =
            solve_p1_pcg_precond(&mat_p1, &p_ic0, &rhs_p1, None, 1e-13, 5000).unwrap();
        assert!(
            it_ic0 < it_jac,
            "P1 IC(0) ({it_ic0}) not < Jacobi ({it_jac})"
        );
        let max_d_p1 = x_jac
            .iter()
            .zip(&x_ic0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_d_p1 < 1e-12, "P1 diff={max_d_p1}");

        // SP3 2x2 Block IC(0) vs Block-Jacobi
        let (mat_sp3, _) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        let mut rhs_sp3 = vec![0.0; 2 * nc];
        for (i, &v) in mesh.cell_volumes().iter().enumerate() {
            rhs_sp3[2 * i] = v;
            rhs_sp3[2 * i + 1] = -2.0 * v;
        }
        let sp_jac = Block2x2Precond::build(&mat_sp3, PrecondKind::BlockJacobi).unwrap();
        let sp_ic0 = Block2x2Precond::build(&mat_sp3, PrecondKind::Ic0).unwrap();
        let (s_jac, sit_jac) =
            solve_sp3_pcg_precond(&mat_sp3, &sp_jac, &rhs_sp3, None, 1e-13, 5000)
                .unwrap();
        let (s_ic0, sit_ic0) =
            solve_sp3_pcg_precond(&mat_sp3, &sp_ic0, &rhs_sp3, None, 1e-13, 5000)
                .unwrap();
        assert!(
            sit_ic0 < sit_jac,
            "SP3 IC(0) ({sit_ic0}) not < Jacobi ({sit_jac})"
        );
        let max_norm_sp3 = s_ic0
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let max_d_sp3 = s_jac
            .iter()
            .zip(&s_ic0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_d_sp3 / max_norm_sp3 < 1e-12,
            "SP3 rel diff={}",
            max_d_sp3 / max_norm_sp3
        );
    }

    #[test]
    fn gmres_and_bicgstab_solve_nonsymmetric_system_to_1e13() {
        let a = [
            [4.0, -1.0, 0.2, 0.0],
            [-0.5, 5.0, -1.2, 0.3],
            [0.1, -0.4, 6.0, -1.5],
            [0.0, 0.2, -0.8, 3.5],
        ];
        let x_true = [1.2, -0.7, 2.5, 0.4];
        let mut b = [0.0; 4];
        for r in 0..4 {
            for c in 0..4 {
                b[r] += a[r][c] * x_true[c];
            }
        }
        let apply = |v: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
            let mut out = vec![0.0; 4];
            for r in 0..4 {
                for c in 0..4 {
                    out[r] += a[r][c] * v[c];
                }
            }
            Ok(out)
        };
        let precond = |v: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
            Ok((0..4).map(|i| v[i] / a[i][i]).collect())
        };

        let (x_gmres, _) =
            gmres_matrix_free(4, apply, precond, &b, None, 4, 1e-14, 5).unwrap();
        let (x_bicg, _) =
            bicgstab_matrix_free(4, apply, precond, &b, None, 1e-14, 50).unwrap();
        for i in 0..4 {
            assert!((x_gmres[i] - x_true[i]).abs() < 1e-13);
            assert!((x_bicg[i] - x_true[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn block_ic0_gather_backward_matches_explicit_llt_to_1e14() {
        let nc_mesh = 24usize;
        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.25],
        };
        let xs = atome_data::MacroXsField::from_cell_arrays(
            nc_mesh,
            1,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![0.28; nc_mesh],
                sig_tr: vec![0.25; nc_mesh],
                sig_t2: vec![0.27; nc_mesh],
                d0: vec![1.6; nc_mesh],
                d2: vec![0.7; nc_mesh],
                sig_a: vec![0.03; nc_mesh],
                nu_sig_f: vec![0.0; nc_mesh],
                kappa_prompt_sig_f: vec![0.0; nc_mesh],
                kappa_decay_sig_f: vec![0.0; nc_mesh],
                chi: vec![1.0; nc_mesh],
                chi_p: vec![1.0; nc_mesh],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-8; nc_mesh],
                sig_s0: {
                    let csr = std::sync::Arc::new(diag_csr);
                    vec![csr; nc_mesh]
                },
            },
        )
        .unwrap();
        let mesh = RzMesh::new(
            vec![0.0, 5.0, 10.0, 15.0, 20.0],
            vec![0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            vec![0; nc_mesh],
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let (mat, _) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        let precond = Block2x2Precond::build(&mat, PrecondKind::Ic0).unwrap();
        let Block2x2Precond::Ic0 {
            nc,
            ref l_indptr,
            ref l_indices,
            ref l_blocks,
            ref diag_l_inv,
            ..
        } = precond
        else {
            panic!("expected IC0");
        };
        let rhs: Vec<f64> = (0..2 * nc).map(|i| 1.0 + 0.1 * usize_to_f64(i)).collect();
        let mut z_fast = vec![0.0; 2 * nc];
        precond.apply(&rhs, &mut z_fast);

        // Stored forward blocks are pre-scaled `G_ij = L_ii^{-1} L_ij`; rebuild the raw factor
        // `L_ij = L_ii G_ij` (with `L_ii` the inverse of the lower-triangular `L_ii^{-1}`).
        let l_blocks: Vec<[f64; 4]> = (0..nc)
            .flat_map(|i| {
                let li = diag_l_inv[i];
                let l_ii = [1.0 / li[0], 0.0, -li[2] / (li[0] * li[3]), 1.0 / li[3]];
                let (s, e) = (u32_to_usize(l_indptr[i]), u32_to_usize(l_indptr[i + 1]));
                l_blocks[s..e]
                    .iter()
                    .map(move |g| {
                        [
                            l_ii[0] * g[0],
                            l_ii[0] * g[1],
                            l_ii[2] * g[0] + l_ii[3] * g[2],
                            l_ii[2] * g[1] + l_ii[3] * g[3],
                        ]
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut z_ref = vec![0.0; 2 * nc];
        for i in 0..nc {
            let mut s0 = rhs[2 * i];
            let mut s1 = rhs[2 * i + 1];
            for k in u32_to_usize(l_indptr[i])..u32_to_usize(l_indptr[i + 1]) {
                let j = u32_to_usize(l_indices[k]);
                let b = l_blocks[k];
                s0 -= b[0] * z_ref[2 * j] + b[1] * z_ref[2 * j + 1];
                s1 -= b[2] * z_ref[2 * j] + b[3] * z_ref[2 * j + 1];
            }
            let li = diag_l_inv[i];
            z_ref[2 * i] = li[0] * s0 + li[1] * s1;
            z_ref[2 * i + 1] = li[2] * s0 + li[3] * s1;
        }
        for i in (0..nc).rev() {
            let li = diag_l_inv[i];
            let (y0, y1) = (z_ref[2 * i], z_ref[2 * i + 1]);
            let z0 = li[0] * y0 + li[2] * y1;
            let z1 = li[1] * y0 + li[3] * y1;
            z_ref[2 * i] = z0;
            z_ref[2 * i + 1] = z1;
            for k in u32_to_usize(l_indptr[i])..u32_to_usize(l_indptr[i + 1]) {
                let j = u32_to_usize(l_indices[k]);
                let b = l_blocks[k];
                z_ref[2 * j] -= b[0] * z0 + b[2] * z1;
                z_ref[2 * j + 1] -= b[1] * z0 + b[3] * z1;
            }
        }
        let err = z_fast
            .iter()
            .zip(&z_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-14, "IC0 gather bwd mismatch={err}");
    }

    #[test]
    fn compact_sp3_matvec_is_bitwise_identical_to_bsr_serial_and_parallel() {
        for &(nr, nz) in &[(20usize, 30usize), (60, 140)] {
            let nc = nr * nz;
            let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 2.0).collect();
            let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 1.5).collect();
            let regs: Vec<usize> =
                (0..nc).map(|c| usize::from((c % nr) >= nr / 2)).collect();
            let mesh =
                RzMesh::new(r_edges, z_edges, regs, BoundaryCond::albedo(vec![0.1]))
                    .unwrap();
            let diag_csr = CsrMatrixF64 {
                n_rows: 1,
                n_cols: 1,
                indptr: vec![0, 1],
                indices: vec![0],
                values: vec![0.24],
            };
            let xs = atome_data::MacroXsField::from_cell_arrays(
                nc,
                1,
                0,
                atome_data::MacroXsArrays {
                    sig_t: vec![0.27; nc],
                    sig_tr: vec![0.25; nc],
                    sig_t2: vec![0.26; nc],
                    d0: (0..nc).map(|c| 1.2 + 0.01 * usize_to_f64(c % 13)).collect(),
                    d2: vec![0.7; nc],
                    sig_a: vec![0.03; nc],
                    nu_sig_f: vec![0.0; nc],
                    kappa_prompt_sig_f: vec![0.0; nc],
                    kappa_decay_sig_f: vec![0.0; nc],
                    chi: vec![1.0; nc],
                    chi_p: vec![1.0; nc],
                    chi_d: Vec::new(),
                    beta_i: Vec::new(),
                    inv_vel: vec![1e-8; nc],
                    sig_s0: {
                        let csr = std::sync::Arc::new(diag_csr);
                        vec![csr; nc]
                    },
                },
            )
            .unwrap();
            let (mat, _) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
            let compact = CompactSp3::try_from_bsr(&mat)
                .unwrap()
                .expect("diagonal face couplings");
            let x: Vec<f64> = (0..2 * nc)
                .map(|i| 1.0 + 0.003 * usize_to_f64(i % 29) - 0.5 * usize_to_f64(i % 2))
                .collect();
            let mut y_bsr = vec![0.0; 2 * nc];
            let mut y_cmp = vec![0.0; 2 * nc];
            mat.matvec(&x, &mut y_bsr);
            let d_cmp = compact.matvec_dot(&x, &mut y_cmp);
            assert!(
                y_bsr
                    .iter()
                    .zip(&y_cmp)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let d_ref = sp3_matvec_dot(&mat, &x, &mut y_bsr);
            assert!((d_cmp - d_ref).abs() <= 1.0e-12 * d_ref.abs());
        }
    }

    #[test]
    fn parallel_ic0_and_spmv_are_spd_and_match_serial_to_1e12() {
        let (nr, nz) = (60usize, 140usize);
        let nc = nr * nz;
        assert!(nc >= PAR_CELL_THRESHOLD);
        let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 2.0).collect();
        let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 1.5).collect();
        let regs: Vec<usize> = (0..nc).map(|c| usize::from((c % nr) >= 35)).collect();
        let mesh =
            RzMesh::new(r_edges, z_edges, regs, BoundaryCond::albedo(vec![0.1])).unwrap();
        let diag_csr = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![0.24],
        };
        let xs = atome_data::MacroXsField::from_cell_arrays(
            nc,
            1,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![0.27; nc],
                sig_tr: vec![0.25; nc],
                sig_t2: vec![0.26; nc],
                d0: vec![1.5; nc],
                d2: vec![0.7; nc],
                sig_a: vec![0.03; nc],
                nu_sig_f: vec![0.0; nc],
                kappa_prompt_sig_f: vec![0.0; nc],
                kappa_decay_sig_f: vec![0.0; nc],
                chi: vec![1.0; nc],
                chi_p: vec![1.0; nc],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-8; nc],
                sig_s0: {
                    let csr = std::sync::Arc::new(diag_csr);
                    vec![csr; nc]
                },
            },
        )
        .unwrap();
        let (mat, _) = assemble_within_group_sp3(&mesh, &xs, 0).unwrap();
        let rhs: Vec<f64> = (0..2 * nc)
            .map(|i| {
                if i % 2 == 0 {
                    1.0 + 0.01 * usize_to_f64(i % 17)
                } else {
                    0.05
                }
            })
            .collect();
        let precond = Block2x2Precond::build(&mat, PrecondKind::Ic0).unwrap();
        assert!(matches!(precond, Block2x2Precond::ParallelIc0 { .. }));

        let (mut y_par, mut y_ser) = (vec![0.0; 2 * nc], vec![0.0; 2 * nc]);
        sp3_matvec(&mat, &rhs, &mut y_par);
        mat.matvec(&rhs, &mut y_ser);
        assert_eq!(y_par, y_ser);

        let y_probe: Vec<f64> = (0..2 * nc)
            .map(|i| 0.7 - 0.02 * usize_to_f64((i * 3) % 19))
            .collect();
        let (mut px, mut py) = (vec![0.0; 2 * nc], vec![0.0; 2 * nc]);
        precond.apply(&rhs, &mut px);
        precond.apply(&y_probe, &mut py);
        let x_px = dot(&rhs, &px);
        assert!(x_px > 0.0 && x_px.is_finite());
        let sym_rel = (dot(&rhs, &py) - dot(&y_probe, &px)).abs() / x_px.max(1.0);
        assert!(sym_rel < 1e-12, "ParallelIc0 symmetry rel err {sym_rel}");

        let (x_par, _) =
            solve_sp3_pcg_precond(&mat, &precond, &rhs, None, 1e-13, 2_000).unwrap();
        let mut ax = vec![0.0; 2 * nc];
        sp3_matvec(&mat, &x_par, &mut ax);
        let res_sq: f64 = ax.iter().zip(&rhs).map(|(a, b)| (a - b) * (a - b)).sum();
        let rel_res = res_sq.sqrt() / dot(&rhs, &rhs).sqrt();
        assert!(rel_res < 1e-12, "ParallelIc0 PCG rel_res={rel_res}");

        let jac = Block2x2Precond::build(&mat, PrecondKind::BlockJacobi).unwrap();
        let (x_jac, _) =
            solve_sp3_pcg_precond(&mat, &jac, &rhs, None, 1e-13, 4_000).unwrap();
        let diff_sq: f64 = x_par
            .iter()
            .zip(&x_jac)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let rel_diff = diff_sq.sqrt() / dot(&x_jac, &x_jac).sqrt();
        assert!(
            rel_diff < 1e-11,
            "ParallelIc0 vs Jacobi rel_diff={rel_diff}"
        );
    }
}
