// SPDX-License-Identifier: MIT

//! Pure, zero-IO flat FP64 `SoA`/CSR domain structs and `NuclearDataBundle` validation.
//!
//! Designed for O(1) device upload to large-GPU simulation backends without pointer-chasing
//! or IO dependencies. Core components:
//! - [`f64_order_key`] and verified strictly-ascending axis bracketing (`atome-kernel`);
//! - [`CsrMatrixF64`] and symmetric 2x2 [`Bsr2x2MatrixF64`] sparse operators with Creusot-proved
//!   transpose/symmetry validation and `i32` `cuSPARSE` exports;
//! - [`NuclearDataBundle`] immutable schema `1.0.0`/`1.5.0`/`2.0.0` storage (cross sections,
//!   Bondarenko factors, `GROUPR` scattering closure, optional SPH, pin form factors, covariances);
//! - [`MacroXsField`], [`ThField`], [`ThermalHydraulicsModel`], and [`GpuBufferLayout`]
//!   (`[group][cell][comp][replica]` batching).

pub use atome_kernel::units::*;

pub mod core_map;
pub mod error;
pub mod macro_xs;
pub use core_map::{
    AssemblyEntry, AssemblyZone, BenchmarkScorecard, ControlRodBank, CoreInventory,
    CoreMap, CrwTransientResult, OecdBurnupResult, PinReconResult, ScorecardProvenance,
    SpxCorePreset, SpxStartupResult, canonical_sector120_coord, hex_ring_of,
    in_sector120_fundamental, reconstruct_core_pin_powers,
};
pub use error::{DataError, Result as DataResult};
pub use macro_xs::{MacroXsArrays, MacroXsField, MacroXsState};

use atome_kernel::bsr::{find_bsr_entry, validate_bsr_symmetric_with_diag};
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::{csr_row_range, validate_csr};
use atome_kernel::interp::{find_bracket_u64, is_strictly_ascending_u64};
use atome_kernel::prefix::exclusive_prefix_sum;
use atome_kernel::transpose::{csr_transpose_u32_map, transpose_block2x2_f64};
use atome_kernel::zai::is_valid_bundle_zai;
use std::sync::Arc;

// - constants section                                                                - //

/// Exact SI Joules per electronvolt (2019 SI redefinition).
pub const EV_TO_JOULE: f64 = 1.602_176_634e-19;

// - functions section                                                                - //

/// Converts a finite `f64` into a strictly order-preserving `u64` total-order key.
#[inline]
#[must_use]
pub fn f64_order_key(v: f64) -> u64 {
    // Canonicalize `-0.0` to `+0.0` so signed zeros share one key.
    let normalized = if v == 0.0 { 0.0 } else { v };
    let bits = normalized.to_bits();
    // IEEE-754 total-order bijection: invert all bits for negatives, flip sign bit for >= 0.
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

/// Encodes a finite strictly ascending `f64` axis into `u64` order keys verified by `atome-kernel`.
///
/// # Errors
/// Returns `DataError::InvalidInput` if `axis.len() < 2`, contains non-finite values,
/// or is not strictly ascending.
pub fn encode_strictly_ascending_f64_keys(
    axis: &[f64],
    name: &str,
) -> Result<Vec<u64>, DataError> {
    if axis.len() < 2 {
        return Err(DataError::InvalidInput(format!(
            "axis `{name}` must have at least 2 points (got {})",
            axis.len()
        )));
    }
    let mut keys = Vec::with_capacity(axis.len());
    for &v in axis {
        if !v.is_finite() {
            return Err(DataError::InvalidInput(format!(
                "axis `{name}` contains non-finite value"
            )));
        }
        keys.push(f64_order_key(v));
    }
    if !is_strictly_ascending_u64(&keys) {
        return Err(DataError::InvalidInput(format!(
            "axis `{name}` is not strictly ascending"
        )));
    }
    Ok(keys)
}

/// Binary-searches a pre-validated strictly ascending `f64`/`u64`-key axis using Creusot-proved
/// `atome_kernel::interp::find_bracket_u64`.
///
/// # Errors
/// Returns `DataError::InvalidInput` if `x` is non-finite or `axis`/`keys` fail strictly-ascending invariants.
pub fn find_bracket_f64(
    axis: &[f64],
    keys: &[u64],
    x: f64,
) -> Result<(usize, usize), DataError> {
    if !x.is_finite() {
        return Err(DataError::InvalidInput(
            "interpolation query value is non-finite".to_string(),
        ));
    }
    if axis.len() < 2 || axis.len() != keys.len() || !is_strictly_ascending_u64(keys) {
        return Err(DataError::InvalidInput(
            "invalid interpolation axis/key invariant".to_string(),
        ));
    }
    Ok(find_bracket_u64(keys, f64_order_key(x)))
}

// - structures section                                                               - //

/// Flat GPU-ready CSR matrix (`row = dst g`, `col = src g'`) with `u32` indices and `f64` values.
///
/// # Invariants
/// Validated instances (via [`Self::validate`]) satisfy Creusot `C3` CSR structure invariants:
/// - `indptr.len() == n_rows + 1`, with `indptr[0] == 0` and `indptr[n_rows] == indices.len()`.
/// - `indptr` is monotonically non-decreasing.
/// - Every `col` in `indices` satisfies `col < n_cols`.
/// - `values.len() == indices.len()` and every entry in `values` is finite.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrixF64 {
    /// Number of CSR rows.
    pub n_rows: u32,
    /// Number of CSR columns.
    pub n_cols: u32,
    /// CSR row offset pointers (`len == n_rows + 1`).
    pub indptr: Vec<u32>,
    /// CSR column indices (`len == values.len()`).
    pub indices: Vec<u32>,
    /// Nonzero scalar matrix values aligned with `indices`.
    pub values: Vec<f64>,
}

impl CsrMatrixF64 {
    /// Number of CSR rows as `usize`.
    #[inline]
    #[must_use]
    pub fn n_rows(&self) -> usize {
        u32_to_usize(self.n_rows)
    }

    /// Number of CSR columns as `usize`.
    #[inline]
    #[must_use]
    pub fn n_cols(&self) -> usize {
        u32_to_usize(self.n_cols)
    }

    /// Number of stored structural nonzero entries (`values.len()`).
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// CSR row offset slice (`len == n_rows + 1`).
    #[inline]
    #[must_use]
    pub fn indptr(&self) -> &[u32] {
        &self.indptr
    }

    /// CSR column index slice (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// CSR nonzero value slice (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Bounds-checked `(start, end)` entry range in `indices`/`values` for `row`, or `None` if
    /// `row >= n_rows()` or `indptr` is malformed.
    #[inline]
    #[must_use]
    pub fn row_range(&self, row: usize) -> Option<(usize, usize)> {
        if row >= self.n_rows() || row + 1 >= self.indptr.len() {
            return None;
        }
        let start = u32_to_usize(self.indptr[row]);
        let end = u32_to_usize(self.indptr[row + 1]);
        (start <= end && end <= self.indices.len() && end <= self.values.len())
            .then_some((start, end))
    }

    /// Bounds-checked `(cols, vals)` slices for `row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> Option<(&[u32], &[f64])> {
        let (start, end) = self.row_range(row)?;
        Some((&self.indices[start..end], &self.values[start..end]))
    }

    /// Matrix entry `A[row, col]`, returning `0.0` if absent or out of range.
    #[must_use]
    pub fn entry(&self, row: usize, col: usize) -> f64 {
        let Some((cols, vals)) = self.row_entries(row) else {
            return 0.0;
        };
        let Ok(col_u32) = u32::try_from(col) else {
            return 0.0;
        };
        if let Ok(pos) = cols.binary_search(&col_u32) {
            return vals[pos];
        }
        // Fallback for unsorted rows in synthetic fixtures.
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if c == col_u32 {
                return v;
            }
        }
        0.0
    }

    /// Validates CSR structure, index bounds, and value finiteness.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if `indptr`/`indices` fail C3 invariants or values contain non-finite entries.
    pub fn validate(&self, label: &str) -> Result<(), DataError> {
        let nr = u32_to_usize(self.n_rows);
        let nc = u32_to_usize(self.n_cols);
        if nr == usize::MAX {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: n_rows overflow"
            )));
        }
        if !validate_csr(nr, nc, &self.indptr, &self.indices) {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: invalid CSR indptr/indices structure"
            )));
        }
        if self.values.len() != self.indices.len() {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: CSR values length ({}) != indices length ({})",
                self.values.len(),
                self.indices.len()
            )));
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: CSR contains non-finite value"
            )));
        }
        Ok(())
    }

    /// Outgoing column sum `sum_{g' != g} sigma_{l, g -> g'}` for source group `src_g = g`.
    /// Note CSR rows store `dst g'` and columns store `src g`.
    #[must_use]
    pub fn off_diag_column_sum(&self, src_g: usize) -> f64 {
        let mut sum = 0.0;
        let nr = u32_to_usize(self.n_rows);
        // CSR stores rows (`dst`), so accumulating column `src_g` scans every non-diagonal row.
        for dst in 0..nr {
            if dst == src_g {
                continue;
            }
            let (start, end) = csr_row_range(&self.indptr, dst);
            for k in start..end {
                if u32_to_usize(self.indices[k]) == src_g {
                    sum += self.values[k];
                }
            }
        }
        sum
    }

    /// Diagonal entry `sigma_{l, g -> g}` (returns 0.0 if absent).
    #[must_use]
    pub fn diag_entry(&self, g: usize) -> f64 {
        if g >= u32_to_usize(self.n_rows) {
            return 0.0;
        }
        let (start, end) = csr_row_range(&self.indptr, g);
        if start == end {
            return 0.0;
        }
        let Ok(g_u32) = u32::try_from(g) else {
            return 0.0;
        };
        let cols = &self.indices[start..end];
        if cols[cols.len() - 1] == g_u32 {
            return self.values[end - 1];
        }
        if let Ok(pos) = cols.binary_search(&g_u32) {
            self.values[start + pos]
        } else {
            // Fallback for synthetic unsorted CSR fixtures constructed pre-validation.
            for k in start..end {
                if self.indices[k] == g_u32 {
                    return self.values[k];
                }
            }
            0.0
        }
    }

    /// Computes `y = A * x` for an `n_rows x n_cols` CSR matrix.
    ///
    /// # Panics
    /// Panics if `x.len() != n_cols` or `y.len() != n_rows`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nr = u32_to_usize(self.n_rows);
        assert_eq!(x.len(), u32_to_usize(self.n_cols));
        assert_eq!(y.len(), nr);
        for (r, y_r) in y.iter_mut().enumerate().take(nr) {
            let (start, end) = csr_row_range(&self.indptr, r);
            let cols = &self.indices[start..end];
            let vals = &self.values[start..end];
            let mut acc = 0.0;
            for (&col, &val) in cols.iter().zip(vals.iter()) {
                acc += val * x[u32_to_usize(col)];
            }
            *y_r = acc;
        }
    }

    /// Maximum entrywise asymmetry `max_{i,j} |A_{ij} - A_{ji}|`.
    #[must_use]
    pub fn max_asymmetry(&self) -> f64 {
        let nr = u32_to_usize(self.n_rows);
        let mut max_diff = 0.0_f64;
        for r in 0..nr {
            let (start, end) = csr_row_range(&self.indptr, r);
            for k in start..end {
                let c = u32_to_usize(self.indices[k]);
                let v_rc = self.values[k];
                let (c_start, c_end) = csr_row_range(&self.indptr, c);
                let mut v_cr = 0.0;
                for k2 in c_start..c_end {
                    if u32_to_usize(self.indices[k2]) == r {
                        v_cr = self.values[k2];
                        break;
                    }
                }
                max_diff = max_diff.max((v_rc - v_cr).abs());
            }
        }
        max_diff
    }

    /// Computes the exact algebraic CSR transpose `A^T` using Creusot-verified `C7` [`csr_transpose_u32_map`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if source validation or CSR transpose invariants fail.
    pub fn transpose(&self) -> Result<Self, DataError> {
        self.validate("CsrMatrixF64::transpose source")?;
        let nr = u32_to_usize(self.n_rows);
        let nc = u32_to_usize(self.n_cols);
        let (t_indptr, t_indices, perm) =
            csr_transpose_u32_map(nr, nc, &self.indptr, &self.indices)?;
        let values: Vec<f64> = perm.into_iter().map(|k| self.values[k]).collect();
        let out = Self {
            n_rows: self.n_cols,
            n_cols: self.n_rows,
            indptr: t_indptr,
            indices: t_indices,
            values,
        };
        out.validate("CsrMatrixF64::transpose result")?;
        Ok(out)
    }

    /// Exports this CSR matrix into signed 32-bit `cuSPARSE` index arrays (`row_ptr`, `col_idx`).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if validation fails or any dimension/index exceeds `i32::MAX`.
    pub fn to_cusparse_i32(&self) -> Result<CuSparseCsrI32, DataError> {
        self.validate("CsrMatrixF64::to_cusparse_i32")?;
        let n_rows = i32::try_from(self.n_rows).map_err(|_| {
            DataError::InvalidMatrix("CSR n_rows exceeds i32::MAX".to_string())
        })?;
        let n_cols = i32::try_from(self.n_cols).map_err(|_| {
            DataError::InvalidMatrix("CSR n_cols exceeds i32::MAX".to_string())
        })?;
        let nnz = i32::try_from(self.values.len()).map_err(|_| {
            DataError::InvalidMatrix("CSR nnz exceeds i32::MAX".to_string())
        })?;
        let row_ptr = u32_slice_to_i32(&self.indptr, "CSR row_ptr")?;
        let col_idx = u32_slice_to_i32(&self.indices, "CSR col_idx")?;
        Ok(CuSparseCsrI32 {
            n_rows,
            n_cols,
            nnz,
            row_ptr,
            col_idx,
            values: self.values.clone(),
        })
    }
}

/// GPU-native signed 32-bit CSR descriptor (`cuSPARSE` `CUSPARSE_INDEX_32I`).
#[derive(Clone, Debug, PartialEq)]
pub struct CuSparseCsrI32 {
    /// Number of matrix rows (`i32` for `cuSPARSE`).
    pub n_rows: i32,
    /// Number of matrix columns (`i32` for `cuSPARSE`).
    pub n_cols: i32,
    /// Number of stored nonzeros.
    pub nnz: i32,
    /// CSR row offset pointers (`len == n_rows + 1`).
    pub row_ptr: Vec<i32>,
    /// CSR column indices (`len == nnz`).
    pub col_idx: Vec<i32>,
    /// Nonzero FP64 values (`len == nnz`).
    pub values: Vec<f64>,
}

/// Checked narrowing conversion of a `u32` CSR/BSR index slice to `i32` for `cuSPARSE`.
fn u32_slice_to_i32(src: &[u32], label: &str) -> Result<Vec<i32>, DataError> {
    let mut out = Vec::with_capacity(src.len());
    for &v in src {
        let converted = i32::try_from(v).map_err(|_| {
            DataError::InvalidMatrix(format!("{label}: index {v} exceeds i32::MAX"))
        })?;
        out.push(converted);
    }
    Ok(out)
}

/// Pure VTK unstructured geometry data produced by `GeometryEngine` for `atome-viz`.
#[derive(Clone, Debug, PartialEq)]
pub struct VtkGeometryData {
    /// Vertex 3D coordinates `(x, y, z)` `[m]`.
    pub points: Vec<[f64; 3]>,
    /// Flat cell-vertex connectivity indices.
    pub connectivity: Vec<u32>,
    /// Cumulative cell-vertex offset array (`len == n_cells`).
    pub offsets: Vec<u32>,
    /// VTK cell type tag per cell (e.g., `16` quadratic/hexagonal prism or `42` polyhedron).
    pub cell_types: Vec<u8>,
}

/// GPU-ready flat symmetric 2x2 block-sparse-row matrix (`SP3` within-group operator).
///
/// # Invariants
/// Validated instances (via [`Self::validate`]) satisfy Creusot `C5` BSR structure invariants:
/// - Square `n_cells x n_cells` block dimensions (`2 * n_cells` scalar unknowns).
/// - `indptr.len() == n_cells + 1`, with `indptr[0] == 0` and `indptr[n_cells] == indices.len()`.
/// - Block column indices within each row are strictly ascending and `< n_cells`.
/// - Every row contains its diagonal block (`col == row`) and has structurally symmetric sparsity.
/// - `blocks.len() == indices.len()`, each stored row-major as `[b00, b01, b10, b11]` with finite entries.
#[derive(Clone, Debug, PartialEq)]
pub struct Bsr2x2MatrixF64 {
    /// Square matrix block dimension (`n_cells`).
    pub n_cells: u32,
    /// BSR row offset pointers (`len == n_cells + 1`).
    pub indptr: Vec<u32>,
    /// Strictly ascending block column indices per row (`len == blocks.len()`).
    pub indices: Vec<u32>,
    /// Flat row-major 2x2 blocks `[b00, b01, b10, b11]` per nonzero entry.
    pub blocks: Vec<[f64; 4]>,
}

impl Bsr2x2MatrixF64 {
    /// Number of mesh cells (block rows / columns) as `usize`.
    #[inline]
    #[must_use]
    pub fn n_cells(&self) -> usize {
        u32_to_usize(self.n_cells)
    }

    /// Number of stored 2x2 blocks (`blocks.len()`).
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// BSR row offset slice (`len == n_cells + 1`).
    #[inline]
    #[must_use]
    pub fn indptr(&self) -> &[u32] {
        &self.indptr
    }

    /// BSR block column index slice (`len == num_blocks`).
    #[inline]
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Flat row-major 2x2 block slice (`len == num_blocks`).
    #[inline]
    #[must_use]
    pub fn blocks(&self) -> &[[f64; 4]] {
        &self.blocks
    }

    /// Bounds-checked `(start, end)` block range in `indices`/`blocks` for `row`, or `None` if
    /// `row >= n_cells()` or `indptr` is malformed.
    #[inline]
    #[must_use]
    pub fn row_range(&self, row: usize) -> Option<(usize, usize)> {
        if row >= self.n_cells() || row + 1 >= self.indptr.len() {
            return None;
        }
        let start = u32_to_usize(self.indptr[row]);
        let end = u32_to_usize(self.indptr[row + 1]);
        (start <= end && end <= self.indices.len() && end <= self.blocks.len())
            .then_some((start, end))
    }

    /// Bounds-checked `(cols, blks)` slices for block `row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn row_blocks(&self, row: usize) -> Option<(&[u32], &[[f64; 4]])> {
        let (start, end) = self.row_range(row)?;
        Some((&self.indices[start..end], &self.blocks[start..end]))
    }

    /// Returns the 2x2 block `[b00, b01, b10, b11]` at `(row, col)`, or `None` if absent or out of range.
    #[must_use]
    pub fn block_at(&self, row: usize, col: usize) -> Option<[f64; 4]> {
        if row >= self.n_cells() || col >= self.n_cells() || row + 1 >= self.indptr.len()
        {
            return None;
        }
        let col_u32 = usize_to_u32(col).ok()?;
        let k = find_bsr_entry(&self.indptr, &self.indices, row, col_u32)?;
        self.blocks.get(k).copied()
    }

    /// Validates structural symmetry, diagonal presence, sorted columns, and finite 2x2 blocks.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if BSR structure fails `C5` validation or blocks contain non-finite floats.
    pub fn validate(&self, label: &str) -> Result<(), DataError> {
        let nc = u32_to_usize(self.n_cells);
        if nc >= u32_to_usize(u32::MAX) {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: n_cells overflow"
            )));
        }
        if !validate_bsr_symmetric_with_diag(nc, &self.indptr, &self.indices) {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: invalid or asymmetric BSR sparsity pattern"
            )));
        }
        if self.blocks.len() != self.indices.len() {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: BSR blocks length ({}) != indices length ({})",
                self.blocks.len(),
                self.indices.len()
            )));
        }
        if self.blocks.iter().any(|b| b.iter().any(|v| !v.is_finite())) {
            return Err(DataError::InvalidMatrix(format!(
                "{label}: BSR contains non-finite block entry"
            )));
        }
        Ok(())
    }

    /// Computes `y = A * x` on flat 2-component unknowns `[phi0_hat_0, phi2_0, ...]`.
    ///
    /// # Panics
    /// Panics if `x.len() != 2 * n_cells` or `y.len() != 2 * n_cells`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let nc = u32_to_usize(self.n_cells);
        let (x_pairs, x_rem) = x.as_chunks::<2>();
        let (y_pairs, y_rem) = y.as_chunks_mut::<2>();
        assert!(
            x_rem.is_empty()
                && y_rem.is_empty()
                && x_pairs.len() == nc
                && y_pairs.len() == nc
        );
        for (r, y_out) in y_pairs.iter_mut().enumerate() {
            let (start, end) = csr_row_range(&self.indptr, r);
            let cols = &self.indices[start..end];
            let blks = &self.blocks[start..end];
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
    }

    /// Returns the 2x2 diagonal block `[b00, b01, b10, b11]` for cell `row`, or `None` if absent.
    #[must_use]
    pub fn diag_block(&self, row: usize) -> Option<[f64; 4]> {
        if row >= u32_to_usize(self.n_cells) || row + 1 >= self.indptr.len() {
            return None;
        }
        let col = usize_to_u32(row).ok()?;
        let k = find_bsr_entry(&self.indptr, &self.indices, row, col)?;
        self.blocks.get(k).copied()
    }

    /// Maximum entrywise block-transpose asymmetry `max |A_{ij} - A_{ji}^T|`.
    #[must_use]
    pub fn max_asymmetry(&self) -> f64 {
        let nc = u32_to_usize(self.n_cells);
        let mut max_diff = 0.0_f64;
        for r in 0..nc {
            let Ok(r_u32) = usize_to_u32(r) else {
                return f64::INFINITY;
            };
            let (start, end) = csr_row_range(&self.indptr, r);
            for k in start..end {
                let c = u32_to_usize(self.indices[k]);
                let a = self.blocks[k];
                let Some(k2) = find_bsr_entry(&self.indptr, &self.indices, c, r_u32)
                else {
                    return f64::INFINITY;
                };
                let b = self.blocks[k2];
                // Block-matrix symmetry compares A_{ij} against (A_{ji})^T (swap off-diagonals).
                max_diff = max_diff
                    .max((a[0] - b[0]).abs())
                    .max((a[1] - b[2]).abs())
                    .max((a[2] - b[1]).abs())
                    .max((a[3] - b[3]).abs());
            }
        }
        max_diff
    }

    /// Computes the exact algebraic 2x2-block transpose `A^T` using Creusot-verified `C7`
    /// [`csr_transpose_u32_map`] and [`transpose_block2x2_f64`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if source validation or BSR transpose invariants fail.
    pub fn transpose(&self) -> Result<Self, DataError> {
        self.validate("Bsr2x2MatrixF64::transpose source")?;
        let nc = u32_to_usize(self.n_cells);
        let (t_indptr, t_indices, perm) =
            csr_transpose_u32_map(nc, nc, &self.indptr, &self.indices)?;
        let blocks: Vec<[f64; 4]> = perm
            .into_iter()
            .map(|k| transpose_block2x2_f64(self.blocks[k]))
            .collect();
        let out = Self {
            n_cells: self.n_cells,
            indptr: t_indptr,
            indices: t_indices,
            blocks,
        };
        out.validate("Bsr2x2MatrixF64::transpose result")?;
        Ok(out)
    }

    /// Exports this 2x2 BSR operator into signed 32-bit `cuSPARSE` index arrays and row-major
    /// flat `f64` values (`CUSPARSE_DIRECTION_ROW`, `blockDim = 2`).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if validation fails or any dimension/index exceeds `i32::MAX`.
    pub fn to_cusparse_i32(&self) -> Result<CuSparseBsr2x2I32, DataError> {
        self.validate("Bsr2x2MatrixF64::to_cusparse_i32")?;
        let n_blocks = i32::try_from(self.n_cells).map_err(|_| {
            DataError::InvalidMatrix("BSR n_blocks exceeds i32::MAX".to_string())
        })?;
        let nnz_blocks = i32::try_from(self.blocks.len()).map_err(|_| {
            DataError::InvalidMatrix("BSR nnz_blocks exceeds i32::MAX".to_string())
        })?;
        let row_ptr = u32_slice_to_i32(&self.indptr, "BSR row_ptr")?;
        let col_idx = u32_slice_to_i32(&self.indices, "BSR col_idx")?;
        let mut values = Vec::with_capacity(self.blocks.len().saturating_mul(4));
        for b in &self.blocks {
            values.extend_from_slice(b);
        }
        Ok(CuSparseBsr2x2I32 {
            n_blocks,
            nnz_blocks,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Narrows every 2x2 FP64 block entry to flat row-major `f32` for mixed-precision GPU
    /// within-group preconditioning on throughput-oriented accelerators (e.g. Blackwell RTX).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidMatrix`] if any entry is non-finite or overflows `f32::MAX`.
    pub fn values_f32_flat(&self) -> Result<Vec<f32>, DataError> {
        let mut out = Vec::with_capacity(self.blocks.len().saturating_mul(4));
        let f32_lim = f64::from(f32::MAX);
        for b in &self.blocks {
            for &v in b {
                if !v.is_finite() || v.abs() > f32_lim {
                    return Err(DataError::InvalidMatrix(
                        "BSR entry non-finite or overflows f32".to_string(),
                    ));
                }
                #[allow(
                    clippy::as_conversions,
                    clippy::cast_possible_truncation,
                    reason = "explicitly checked finite and within f32::MAX for mixed-precision GPU preconditioning"
                )]
                let narrow = v as f32;
                out.push(narrow);
            }
        }
        Ok(out)
    }
}

/// GPU-native 2x2 block-sparse-row descriptor (`cuSPARSE` `i32` indices, flat row-major blocks).
#[derive(Clone, Debug, PartialEq)]
pub struct CuSparseBsr2x2I32 {
    /// Number of 2x2 block rows/columns (`i32` for `cuSPARSE`).
    pub n_blocks: i32,
    /// Number of stored nonzero 2x2 blocks.
    pub nnz_blocks: i32,
    /// BSR row offset pointers (`len == n_blocks + 1`).
    pub row_ptr: Vec<i32>,
    /// BSR block column indices (`len == nnz_blocks`).
    pub col_idx: Vec<i32>,
    /// Flat row-major 2x2 FP64 blocks (`len == 4 * nnz_blocks`).
    pub values: Vec<f64>,
}

/// Shared GPU buffer layout descriptor carrying an explicit `batch_size` stride hook (`1` for
/// single-core M8b, up to `64` for warp-batched `[group][cell][comp][replica]` M8c ensembles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBufferLayout {
    /// Number of energy groups.
    pub n_groups: usize,
    /// Number of spatial mesh cells.
    pub n_cells: usize,
    /// Scalar flux components per `(group, cell)` (`2` for `SP3`, `1` for `P1`).
    pub components_per_cell: usize,
    /// Number of simultaneous core replicas (`1` for M8b, `B <= 64` for M8c BEPU/sweeps).
    pub batch_size: usize,
}

impl GpuBufferLayout {
    /// Maximum supported replica batch width (the Creusot-proved `C21` bound).
    pub const MAX_BATCH_SIZE: usize = atome_kernel::batch_layout::MAX_BATCH;

    /// Constructs a validated single-core (`batch_size = 1`) buffer descriptor.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] on zero dimensions or element-count overflow.
    pub fn single_core(
        n_groups: usize,
        n_cells: usize,
        components_per_cell: usize,
    ) -> Result<Self, DataError> {
        Self::batched(n_groups, n_cells, components_per_cell, 1)
    }

    /// Constructs a validated batched (`1 <= batch_size <= 64`) buffer descriptor.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any dimension is zero, `batch_size > 64`, or total
    /// elements overflow `usize`.
    pub fn batched(
        n_groups: usize,
        n_cells: usize,
        components_per_cell: usize,
        batch_size: usize,
    ) -> Result<Self, DataError> {
        if n_groups == 0 || n_cells == 0 || components_per_cell == 0 {
            return Err(DataError::InvalidInput(
                "GpuBufferLayout dimensions must be > 0".to_string(),
            ));
        }
        if batch_size == 0 || batch_size > Self::MAX_BATCH_SIZE {
            return Err(DataError::InvalidInput(format!(
                "GpuBufferLayout batch_size={batch_size} must lie in 1..={}",
                Self::MAX_BATCH_SIZE
            )));
        }
        let layout = Self {
            n_groups,
            n_cells,
            components_per_cell,
            batch_size,
        };
        let _ = layout.total_elements()?;
        Ok(layout)
    }

    /// Checked total scalar element count across `[group][cell][comp][replica]` (Creusot `C21`
    /// `batch_total`: exact product, or an error on a zero dimension, `batch_size > 64` or
    /// `usize` overflow).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if the layout is invalid or overflows `usize`.
    pub fn total_elements(&self) -> Result<usize, DataError> {
        atome_kernel::batch_layout::batch_total(
            self.n_groups,
            self.n_cells,
            self.components_per_cell,
            self.batch_size,
        )
        .ok_or_else(|| {
            DataError::InvalidInput("GpuBufferLayout element count overflow".to_string())
        })
    }

    /// Byte size required when storing one vector in strict FP64.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] on byte-count overflow.
    pub fn vram_bytes_f64(&self) -> Result<usize, DataError> {
        self.total_elements()?
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| {
                DataError::InvalidInput("GpuBufferLayout f64 byte overflow".to_string())
            })
    }

    /// Byte size required when storing one vector in FP32.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] on byte-count overflow.
    pub fn vram_bytes_f32(&self) -> Result<usize, DataError> {
        self.total_elements()?
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                DataError::InvalidInput("GpuBufferLayout f32 byte overflow".to_string())
            })
    }

    /// Linear offset for `(group, cell, comp, replica)` in `[group][cell][comp][replica]` order
    /// (`replica` stride `= 1` for warp-coalesced memory loads across replicas).
    ///
    /// # Errors
    /// Returns [`DataError::InvalidInput`] if any coordinate is out of bounds.
    pub fn index(
        &self,
        group: usize,
        cell: usize,
        comp: usize,
        replica: usize,
    ) -> Result<usize, DataError> {
        // Creusot `C21` `batch_offset`: the offset is exactly the mixed-radix formula and lies
        // strictly inside the buffer for every in-range coordinate (no overflow possible).
        atome_kernel::batch_layout::batch_offset(
            self.n_groups,
            self.n_cells,
            self.components_per_cell,
            self.batch_size,
            group,
            cell,
            comp,
            replica,
        )
        .ok_or_else(|| {
            DataError::InvalidInput("GpuBufferLayout index out of bounds".to_string())
        })
    }
}

/// Lightweight manifest metadata parsed from `manifest.json` plus normalized interpolation axes.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    /// Contract schema version (`"1.0.0"`, `"1.5.0"`, or `"2.0.0"`).
    pub schema_version: String,
    /// Evaluated library tag (e.g., `"JEFF-3.3"`, `"SYNTH-2G"`).
    pub library_id: String,
    /// Provenance SHA-256 recorded for upstream evaluation inputs.
    pub sha256_provenance: String,
    /// Cryptographic SHA-256 digest of binary `bundle.h5`.
    pub bundle_sha256: String,
    /// NJOY version used to emit GENDF (if applicable).
    pub njoy_version: String,
    /// `OpenMC` version used for reference tallies / SPH factors (if applicable).
    pub openmc_version: String,
    /// HDF5 library version recorded at emission time.
    pub hdf5_version: String,
    /// Descending multigroup energy bin edges `[eV]` (`len == num_groups + 1`).
    pub energy_bounds_ev: Vec<f64>,
    /// Number of energy groups `G`.
    pub num_groups: usize,
    /// Number of delayed neutron precursor families `I`.
    pub delayed_group_count: usize,
    /// Delayed precursor decay constants `[s^-1]` (`len == delayed_group_count`).
    pub delayed_lambda_s_inv: Vec<f64>,
    /// Maximum scattering Legendre order `L_max`.
    pub legendre_order_max: usize,
    /// Whether thermal upscattering entries may exist.
    pub allow_upscatter: bool,
    /// Tabulated Bondarenko temperatures `[K]`.
    pub temperature_grid_k: Vec<f64>,
    /// Ascending `sqrt(T)` grid points `[K^(1/2)]`.
    pub sqrt_t_grid: Vec<f64>,
    /// Total-order `u64` keys paired with `sqrt_t_grid`.
    pub sqrt_t_keys: Vec<u64>,
    /// Raw background cross-section grid `[b]` in bundle file order.
    pub sigma0_grid_b_raw: Vec<f64>,
    /// Ascending background cross-section grid `[b]`.
    pub sigma0_grid_b_asc: Vec<f64>,
    /// Ascending `ln(sigma0)` grid points.
    pub ln_sigma0_grid_asc: Vec<f64>,
    /// Total-order `u64` keys paired with `ln_sigma0_grid_asc`.
    pub ln_sigma0_keys: Vec<u64>,
    /// True if raw `sigma0_grid_b_raw` was descending and reversed during ingestion.
    pub sigma0_was_reversed: bool,
    /// Ordered spatial region identifiers.
    pub region_ids: Vec<String>,
    /// Ordered cross-section reaction names in `sigma_inf`.
    pub rx_names: Vec<String>,
    /// Ordered self-shielded reaction names in `f_factors`.
    pub rx_ss_names: Vec<String>,
    /// Ordered canonical `ZAI` keys matching `NuclearDataBundle::nuclides()`.
    pub nuclide_zais: Vec<u32>,
}

impl Manifest {
    /// Returns the index of reaction `name` inside `rx_names`.
    #[must_use]
    pub fn rx_index(&self, name: &str) -> Option<usize> {
        self.rx_names.iter().position(|r| r == name)
    }

    /// Returns the index of self-shielded reaction `name` inside `rx_ss_names`.
    #[must_use]
    pub fn rx_ss_index(&self, name: &str) -> Option<usize> {
        self.rx_ss_names.iter().position(|r| r == name)
    }
}

/// Radioactive decay daughters and branching ratios for one nuclide.
#[derive(Clone, Debug, PartialEq)]
pub struct DecayBranching {
    /// Discrete ENDF-6 decay mode codes (`0..=7`).
    pub mode_id: Vec<u8>,
    /// Daughter nuclide canonical `ZAI` identifiers.
    pub target_zais: Vec<u32>,
    /// Normalized decay branching fractions summing to `1.0` for unstable nuclides.
    pub branching_ratios: Vec<f64>,
}

/// Neutron-induced transmutation reaction channels and multigroup isomeric branching ratios.
#[derive(Clone, Debug, PartialEq)]
pub struct TransmutationBranching {
    /// Supported transmutation channel identifiers (`0..=5`).
    pub rx_id: Vec<u8>,
    /// Product nuclide canonical `ZAI` identifiers.
    pub target_zais: Vec<u32>,
    /// Flat `[K_t * G]` per-group branching/isomeric yield weights in `[0, 1]`.
    pub isomeric_ratios: Vec<f64>, // flat [K_t * G]
}

/// Energy-dependent neutron-induced and spontaneous fission product yield tables.
#[derive(Clone, Debug, PartialEq)]
pub struct FissionYields {
    /// Ascending incident neutron energies `[eV]` for yield interpolation (`len == N_E`).
    pub incident_energies_ev: Vec<f64>,
    /// Canonical fission product `ZAI` identifiers (`len == K_y`).
    pub product_zais: Vec<u32>,
    /// Flat `[N_E * K_y]` independent fission product yields.
    pub indep_yields: Vec<f64>, // flat [N_E * K_y]
    /// Flat `[N_E * K_y]` cumulative fission product yields.
    pub cum_yields: Vec<f64>, // flat [N_E * K_y]
    /// Spontaneous fission product `ZAI` identifiers (`len == K_sf`).
    pub sf_product_zais: Vec<u32>,
    /// Spontaneous fission independent yields (`len == K_sf`).
    pub sf_yields: Vec<f64>,
}

/// Per-nuclide nuclear data stored in flat contiguous arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclideData {
    /// Canonical nuclide key `10000*Z + 10*A + M` (or `9900000..=9909999` for LFP).
    pub zai: u32,
    /// Relative atomic mass `[amu]`.
    pub atomic_mass_amu: f64,
    /// Total radioactive decay constant `[s^-1]`.
    pub decay_lambda_s_inv: f64,
    /// Spontaneous fission decay constant `[s^-1]`.
    pub lambda_sf_s_inv: f64,
    /// Prompt energy release per fission `[J]`.
    pub kappa_prompt_j: f64,
    /// Beta/gamma decay energy release per fission `[J]`.
    pub kappa_decay_j: f64,
    /// Capture energy release per radiative capture event `[J]`.
    pub kappa_capture_j: f64,
    /// Infinite-dilute multigroup microscopic cross sections (`flat [N_rx * G]`) `[b]`.
    pub sigma_inf: Vec<f64>, // flat [N_rx * G]
    /// Bondarenko self-shielding factors (`flat [N_rx_ss * N_T * N_s0_asc * G]`).
    pub f_factors: Arc<[f64]>, // flat [N_rx_ss * N_T * N_s0_asc * G]
    /// Multigroup Legendre scattering matrices (`len == legendre_order_max + 1`).
    pub scatter_l: Vec<CsrMatrixF64>, // len = legendre_order_max + 1
    /// Prompt fission spectrum `[G]` normalized to `1.0`.
    pub chi_prompt: Vec<f64>, // [G]
    /// Delayed fission spectra (`flat [I * G]`), each family normalized to `1.0`.
    pub chi_delayed: Vec<f64>, // flat [I * G]
    /// Prompt neutron multiplicity per fission `[G]`.
    pub nu_prompt: Vec<f64>, // [G]
    /// Delayed neutron multiplicity per fission (`flat [I * G]`).
    pub nu_delayed: Vec<f64>, // flat [I * G]
    /// Radioactive decay daughter chains.
    pub decay_branching: DecayBranching,
    /// Transmutation channels and group-dependent isomeric ratios.
    pub transmutation_branching: TransmutationBranching,
    /// Fission product yields.
    pub fission_yields: FissionYields,
}

/// Heterogeneous equivalence escape cross-section metadata (Bell-Wigner / Dancoff).
#[derive(Clone, Debug, PartialEq)]
pub struct EscapeXsMetadata {
    /// Rational approximation Bell enhancement factor `a_Bell > 0`.
    pub bell_factor: f64,
    /// Region mean chord lengths `[cm]` (`len == N_reg`).
    pub mean_chord_cm: Vec<f64>, // [N_reg]
    /// Region/group Dancoff correction factors in `[0, 1]` (`flat [N_reg * G]`).
    pub dancoff: Vec<f64>, // flat [N_reg * G]
    /// Macroscopic escape cross section `[cm^-1]` (`flat [N_reg * G]`).
    pub sigma_e_cm_inv: Vec<f64>, // flat [N_reg * G]
}

/// ANS-5.1 exponential sum representation of shutdown fission-product decay heat.
#[derive(Clone, Debug, PartialEq)]
pub struct DecayHeatMetadata {
    /// Fractional weights `alpha_h` summing to `1.0`.
    pub alpha_h: Vec<f64>, // [J]
    /// Decay constants `lambda_h` `[s^-1]`.
    pub lambda_h_s_inv: Vec<f64>, // [J]
}

impl DecayHeatMetadata {
    /// Canonical 23-group ANSI/ANS-5.1 U-235 decay-heat constants (`NUREG/CR-4356` / `ANS-5.1-1979`)
    /// matching `service_a/lib/atome_bundle/pipeline.ml`.
    #[must_use]
    pub fn ans51_default_23() -> Self {
        let lambda_h_s_inv = vec![
            2.2138e+1, 5.1587e-1, 1.9594e-1, 1.0314e-1, 3.3656e-2, 1.1681e-2, 3.5870e-3,
            1.3930e-3, 6.2630e-4, 1.8906e-4, 5.4988e-5, 2.0958e-5, 1.0010e-5, 2.5438e-6,
            6.6361e-7, 1.2290e-7, 2.7213e-8, 4.3714e-9, 7.5780e-10, 2.4786e-10,
            2.2384e-13, 2.4600e-14, 1.5699e-14,
        ];
        let alpha_ans = [
            6.5057e-1, 5.1264e-1, 2.4384e-1, 1.3850e-1, 5.5440e-2, 2.2225e-2, 3.3088e-3,
            9.3015e-4, 8.0943e-4, 1.9567e-4, 3.2535e-5, 7.5595e-6, 2.5232e-6, 4.9948e-7,
            1.8531e-7, 2.6608e-8, 2.2398e-9, 8.1641e-12, 8.7797e-11, 2.5131e-14,
            3.2176e-16, 4.5038e-17, 7.4791e-17,
        ];
        // Convert ANS-5.1 decay-power impulse coefficients to normalized energy weights (a_h / lambda_h).
        let raw_e: Vec<f64> = alpha_ans
            .iter()
            .zip(&lambda_h_s_inv)
            .map(|(&a, &lam)| a / lam)
            .collect();
        let total_e: f64 = raw_e.iter().sum();
        let alpha_h = raw_e.into_iter().map(|e| e / total_e).collect();
        Self {
            alpha_h,
            lambda_h_s_inv,
        }
    }
}

/// Multigroup relative covariance of one nuclide's reactions (bundle schema `2.0.0`,
/// `/uq/covariances/{Z}_{A}_{M}`), written by Service A from `NJOY` `ERRORR` output: the
/// PSD-clipped matrix and a factor `L` with `L L^T = rel_cov`.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclideCovariance {
    /// Nuclide `ZAI`.
    pub zai: u32,
    /// Reaction codes in matrix order (`ENDF` `MT`; `1018` = prompt fission spectrum).
    pub reactions: Vec<u32>,
    /// Energy groups `G` (the bundle's).
    pub n_groups: usize,
    /// Relative covariance, row-major `[N * N]` with `N = reactions.len() * n_groups` and index
    /// `r * G + g` (group `0` = highest energy).
    pub rel_cov: Vec<f64>,
    /// Lower-triangular factor `L`, row-major `[N * N]`.
    pub factor: Vec<f64>,
    /// Relative Frobenius change of the PSD clip, `||C - C_clip||_F / ||C||_F`.
    pub clip_frobenius_rel: f64,
}

impl NuclideCovariance {
    /// Matrix order `N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.reactions.len() * self.n_groups
    }

    /// Checks shapes, unique reactions, finiteness, symmetry (`1e-9` relative), non-negative
    /// diagonal, lower-triangularity of `factor`, and `L L^T = rel_cov` (`1e-7` relative).
    ///
    /// # Errors
    /// Returns `DataError::InvalidBundle` naming the first violated condition.
    pub fn validate(&self, n_groups: usize) -> Result<(), DataError> {
        let bad = |why: &str| {
            Err(DataError::InvalidBundle(format!(
                "covariance of ZAI {}: {why}",
                self.zai
            )))
        };
        if self.n_groups != n_groups {
            return bad("group count differs from the bundle's");
        }
        if self.reactions.is_empty() {
            return bad("no reactions");
        }
        for (i, &mt) in self.reactions.iter().enumerate() {
            if self.reactions[..i].contains(&mt) {
                return bad("duplicate reaction MT");
            }
        }
        let Some(n) = self.reactions.len().checked_mul(self.n_groups) else {
            return bad("matrix order overflows");
        };
        let Some(nn) = n.checked_mul(n) else {
            return bad("matrix order overflows");
        };
        if self.rel_cov.len() != nn || self.factor.len() != nn {
            return bad("matrix lengths differ from N * N");
        }
        if !self.clip_frobenius_rel.is_finite() || self.clip_frobenius_rel < 0.0 {
            return bad("invalid clip Frobenius change");
        }
        if self
            .rel_cov
            .iter()
            .chain(&self.factor)
            .any(|v| !v.is_finite())
        {
            return bad("non-finite entry");
        }
        let scale = self
            .rel_cov
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let upper_tol = 1.0e-12 * scale.sqrt();
        for i in 0..n {
            if self.rel_cov[i * n + i] < -1.0e-12 * scale {
                return bad("negative variance");
            }
            for j in (i + 1)..n {
                if (self.rel_cov[i * n + j] - self.rel_cov[j * n + i]).abs()
                    > 1.0e-9 * scale
                {
                    return bad("matrix is not symmetric");
                }
                if self.factor[i * n + j].abs() > upper_tol {
                    return bad("factor is not lower-triangular");
                }
            }
        }
        // Verify `L L^T = rel_cov` over the lower triangle (symmetry already checked above).
        let llt_tol = 1.0e-7 * scale;
        for i in 0..n {
            let ri = i * n;
            for j in 0..=i {
                let rj = j * n;
                let mut acc = 0.0_f64;
                for k in 0..=j {
                    acc += self.factor[ri + k] * self.factor[rj + k];
                }
                if !acc.is_finite() || (acc - self.rel_cov[ri + j]).abs() > llt_tol {
                    return bad("factor L does not satisfy L L^T = rel_cov");
                }
            }
        }
        Ok(())
    }
}

/// Immutable metadata shared via `Arc` across perturbed `NuclearDataBundle` replicas.
#[derive(Clone, Debug, PartialEq)]
struct BundleStaticData {
    manifest: Manifest,
    inv_velocity_s_per_cm: Vec<f64>, // flat [N_reg * G]
    escape_xs: EscapeXsMetadata,
    decay_heat: DecayHeatMetadata,
    /// Optional flat `[N_reg * G]` Superhomogenization (SPH) equivalence factors.
    sph_factors: Option<Vec<f64>>,
    /// Exclusive prefix offsets `[N_reg + 1]` into `pin_recon_factors` (Creusot `C16`).
    pin_recon_offsets: Vec<u32>,
    /// Flat per-region pin power form factors (`mean == 1.0` per populated region).
    pin_recon_factors: Vec<f64>,
    /// Schema `2.0.0` multigroup covariances (empty for `1.0.0` / `1.5.0`).
    covariances: Vec<NuclideCovariance>,
}

/// Immutable, validated in-memory `NuclearDataBundle` (Schema v1.0 / v1.5 / v2.0).
///
/// All fields are private and can only be constructed via [`NuclearDataBundle::try_new`] or
/// [`NuclearDataBundle::try_new_with_pin_recon`], guaranteeing at the type level that all
/// structural, physics, and Creusot-verified axis invariants hold for the lifetime of the value.
#[derive(Clone, Debug, PartialEq)]
pub struct NuclearDataBundle {
    shared: Arc<BundleStaticData>,
    nuclides: Vec<NuclideData>,
    /// Optional per-region collapsed nuclide tables indexed by `region_ids` (`None` = fallback to `nuclides`).
    region_nuclides: Option<Vec<Option<Vec<NuclideData>>>>,
}

impl NuclearDataBundle {
    /// Constructs a `NuclearDataBundle` after running full [`NuclearDataBundle::validate`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any structural, axis, or conservation invariant fails.
    pub fn try_new(
        manifest: Manifest,
        inv_velocity_s_per_cm: Vec<f64>,
        escape_xs: EscapeXsMetadata,
        decay_heat: DecayHeatMetadata,
        sph_factors: Option<Vec<f64>>,
        nuclides: Vec<NuclideData>,
    ) -> Result<Self, DataError> {
        Self::try_new_with_pin_recon(
            manifest,
            inv_velocity_s_per_cm,
            escape_xs,
            decay_heat,
            sph_factors,
            None,
            nuclides,
        )
    }

    /// Constructs a Schema v1.5 `NuclearDataBundle` including optional per-region pin power form
    /// factors `/pin_recon/{region_id}/form_factors`, verified via Creusot `C16` prefix offsets.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if any structural, axis, form-factor, or conservation
    /// invariant fails.
    pub fn try_new_with_pin_recon(
        manifest: Manifest,
        inv_velocity_s_per_cm: Vec<f64>,
        escape_xs: EscapeXsMetadata,
        decay_heat: DecayHeatMetadata,
        sph_factors: Option<Vec<f64>>,
        pin_recon_by_region: Option<Vec<Option<Vec<f64>>>>,
        nuclides: Vec<NuclideData>,
    ) -> Result<Self, DataError> {
        let n_reg = manifest.region_ids.len();
        let (pin_recon_offsets, pin_recon_factors) = match pin_recon_by_region {
            None => (vec![0_u32; n_reg + 1], Vec::new()),
            Some(by_reg) => {
                if by_reg.len() != n_reg {
                    return Err(DataError::InvalidBundle(format!(
                        "pin_recon_by_region len {} != region_ids len {n_reg}",
                        by_reg.len()
                    )));
                }
                let counts: Vec<usize> = by_reg
                    .iter()
                    .map(|opt| opt.as_ref().map_or(0, Vec::len))
                    .collect();
                let ptrs = exclusive_prefix_sum(&counts)?;
                let mut offsets = Vec::with_capacity(ptrs.len());
                for &p in &ptrs {
                    offsets.push(usize_to_u32(p)?);
                }
                let total = *ptrs.last().unwrap_or(&0);
                let mut flat = Vec::with_capacity(total);
                for (r_idx, opt) in by_reg.into_iter().enumerate() {
                    if let Some(ff) = opt {
                        if ff.is_empty() || ff.iter().any(|&v| !v.is_finite() || v <= 0.0)
                        {
                            return Err(DataError::InvalidBundle(format!(
                                "pin_recon region {} empty or non-positive",
                                manifest.region_ids[r_idx]
                            )));
                        }
                        flat.extend_from_slice(&ff);
                    }
                }
                (offsets, flat)
            }
        };
        let bundle = Self {
            shared: Arc::new(BundleStaticData {
                manifest,
                inv_velocity_s_per_cm,
                escape_xs,
                decay_heat,
                sph_factors,
                pin_recon_offsets,
                pin_recon_factors,
                covariances: Vec::new(),
            }),
            nuclides,
            region_nuclides: None,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    /// This bundle with the multigroup covariances `covariances` (schema `2.0.0`): each must
    /// belong to a nuclide of the bundle, once, and pass [`NuclideCovariance::validate`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if a covariance is invalid, duplicated or of an unknown
    /// nuclide.
    pub fn with_covariances(
        mut self,
        covariances: Vec<NuclideCovariance>,
    ) -> Result<Self, DataError> {
        let g = self.shared.manifest.num_groups;
        for (i, c) in covariances.iter().enumerate() {
            if self.nuclide_by_zai(c.zai).is_none() {
                return Err(DataError::InvalidBundle(format!(
                    "covariance of ZAI {} has no nuclide in the bundle",
                    c.zai
                )));
            }
            if covariances[..i].iter().any(|d| d.zai == c.zai) {
                return Err(DataError::InvalidBundle(format!(
                    "duplicate covariance of ZAI {}",
                    c.zai
                )));
            }
            c.validate(g)?;
        }
        Arc::make_mut(&mut self.shared).covariances = covariances;
        Ok(self)
    }

    /// The schema `2.0.0` multigroup covariances (empty without them).
    #[must_use]
    pub fn covariances(&self) -> &[NuclideCovariance] {
        &self.shared.covariances
    }

    /// A copy whose nuclide data are replaced by `nuclides` (the same nuclides in the same
    /// order), revalidated: the M8c replicas carry perturbed nuclide data.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if the nuclide list changes identity or order, or the
    /// copy fails [`NuclearDataBundle::validate`].
    pub fn with_nuclides(&self, nuclides: Vec<NuclideData>) -> Result<Self, DataError> {
        self.with_nuclides_and_regions(nuclides, self.region_nuclides.clone())
    }

    /// Lightweight replica constructor sharing immutable bundle metadata and covariances
    /// via `Arc`, replacing and validating only `nuclides` and optional `region_nuclides`.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if nuclide identity/order changes or any replaced
    /// nuclide/region record fails validation.
    pub fn with_nuclides_and_regions(
        &self,
        nuclides: Vec<NuclideData>,
        region_nuclides: Option<Vec<Option<Vec<NuclideData>>>>,
    ) -> Result<Self, DataError> {
        if nuclides.len() != self.nuclides.len()
            || nuclides
                .iter()
                .zip(&self.nuclides)
                .any(|(a, b)| a.zai != b.zai)
        {
            return Err(DataError::InvalidBundle(
                "with_nuclides: the nuclides must keep their identity and order"
                    .to_string(),
            ));
        }
        let normalized_reg = match region_nuclides {
            Some(by_reg) if by_reg.len() == self.shared.manifest.region_ids.len() => {
                if by_reg.iter().any(Option::is_some) {
                    Some(by_reg)
                } else {
                    None
                }
            }
            Some(by_reg) => {
                return Err(DataError::InvalidBundle(format!(
                    "region_nuclides len {} != region_ids len {}",
                    by_reg.len(),
                    self.shared.manifest.region_ids.len()
                )));
            }
            None => None,
        };
        let bundle = Self {
            shared: Arc::clone(&self.shared),
            nuclides,
            region_nuclides: normalized_reg,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    /// Returns the bundle metadata manifest.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.shared.manifest
    }

    /// Returns flat `[N_reg * G]` region-wise inverse neutron velocities `[s cm^-1]`.
    #[must_use]
    pub fn inv_velocity_s_per_cm(&self) -> &[f64] {
        &self.shared.inv_velocity_s_per_cm
    }

    /// Returns heterogeneous escape cross-section metadata.
    #[must_use]
    pub fn escape_xs(&self) -> &EscapeXsMetadata {
        &self.shared.escape_xs
    }

    /// Returns ANS-5.1 decay-heat representation.
    #[must_use]
    pub fn decay_heat(&self) -> &DecayHeatMetadata {
        &self.shared.decay_heat
    }

    /// Returns optional flat `[N_reg * G]` SPH factors if present in the bundle.
    #[must_use]
    pub fn sph_factors(&self) -> Option<&[f64]> {
        self.shared.sph_factors.as_deref()
    }

    /// Returns Tier 1 normalized pin power form factors `[N_pin]` for `region_idx`, if present.
    #[must_use]
    pub fn pin_form_factors(&self, region_idx: usize) -> Option<&[f64]> {
        let start = self.shared.pin_recon_offsets.get(region_idx).copied()?;
        let end = self.shared.pin_recon_offsets.get(region_idx + 1).copied()?;
        if start >= end {
            return None;
        }
        self.shared
            .pin_recon_factors
            .get(u32_to_usize(start)..u32_to_usize(end))
    }

    /// True if any region in the bundle carries Schema v1.5 pin power form factors.
    #[must_use]
    pub fn has_pin_form_factors(&self) -> bool {
        !self.shared.pin_recon_factors.is_empty()
    }

    /// Attaches optional per-region nuclide tables `/region_nuclides/{reg_id}/{Z_A_M}`,
    /// validating region count, manifest `ZAI` alignment, and all nuclide invariants
    /// (records, branching/yields, and NJOY GROUPR closure).
    ///
    /// # Errors
    /// Returns `DataError::InvalidBundle` if any region table count, ZAI order, or nuclide record
    /// violates bundle invariants.
    pub fn with_region_nuclides(
        mut self,
        region_nuclides: Vec<Option<Vec<NuclideData>>>,
    ) -> Result<Self, DataError> {
        let n_reg = self.shared.manifest.region_ids.len();
        if region_nuclides.len() != n_reg {
            return Err(DataError::InvalidBundle(format!(
                "region_nuclides len {} != region_ids len {n_reg}",
                region_nuclides.len()
            )));
        }
        let any = region_nuclides.iter().any(Option::is_some);
        self.region_nuclides = if any { Some(region_nuclides) } else { None };
        self.validate()?;
        Ok(self)
    }

    /// True if this bundle carries region-collapsed nuclide tables.
    #[must_use]
    pub fn has_region_nuclides(&self) -> bool {
        self.region_nuclides.is_some()
    }

    /// Returns the nuclide tables for `region_idx`, falling back to [`Self::nuclides`] when
    /// no per-region table was populated for that region.
    #[must_use]
    pub fn nuclides_for_region(&self, region_idx: usize) -> &[NuclideData] {
        self.region_nuclides
            .as_ref()
            .and_then(|by_reg| by_reg.get(region_idx))
            .and_then(|opt| opt.as_deref())
            .unwrap_or(&self.nuclides)
    }

    /// Returns slice of validated per-nuclide datasets in manifest ZAI order.
    #[must_use]
    pub fn nuclides(&self) -> &[NuclideData] {
        &self.nuclides
    }

    /// `O(log N_T)` bracket search in `sqrt(T)` using the pre-validated `sqrt_t_keys` invariant.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if `sqrt_t` is non-finite.
    pub fn bracket_sqrt_t(&self, sqrt_t: f64) -> Result<(usize, usize), DataError> {
        if !sqrt_t.is_finite() {
            return Err(DataError::InvalidInput(
                "interpolation query sqrt(T) is non-finite".to_string(),
            ));
        }
        Ok(find_bracket_u64(
            &self.shared.manifest.sqrt_t_keys,
            f64_order_key(sqrt_t),
        ))
    }

    /// `O(log N_s0)` bracket search in `ln(sigma0)` using the pre-validated `ln_sigma0_keys` invariant.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if `ln_sigma0` is non-finite.
    pub fn bracket_ln_sigma0(&self, ln_sigma0: f64) -> Result<(usize, usize), DataError> {
        if !ln_sigma0.is_finite() {
            return Err(DataError::InvalidInput(
                "interpolation query ln(sigma0) is non-finite".to_string(),
            ));
        }
        Ok(find_bracket_u64(
            &self.shared.manifest.ln_sigma0_keys,
            f64_order_key(ln_sigma0),
        ))
    }

    /// Looks up nuclide data matching canonical `zai`.
    #[must_use]
    pub fn nuclide_by_zai(&self, zai: u32) -> Option<&NuclideData> {
        self.nuclides.iter().find(|n| n.zai == zai)
    }

    /// Returns group-indexed SPH factor slice `[G]` for `region_idx`, if present.
    #[must_use]
    pub fn region_sph(&self, region_idx: usize) -> Option<&[f64]> {
        let g = self.shared.manifest.num_groups;
        self.shared.sph_factors.as_ref().and_then(|s| {
            let start = region_idx.checked_mul(g)?;
            let end = start.checked_add(g)?;
            s.get(start..end)
        })
    }

    /// Validates all manifest axes, metadata invariants, cross-sections, branching tables,
    /// yields, optional per-region nuclide tables, and NJOY GROUPR scattering diagonal closures.
    ///
    /// # Errors
    /// Returns `DataError::InvalidBundle` if any schema, ordering, positivity, or conservation check fails.
    pub fn validate(&self) -> Result<(), DataError> {
        let (n_reg, g) = self.validate_manifest_axes_and_regions()?;
        self.validate_core_metadata(n_reg, g)?;

        let m = &self.shared.manifest;
        let idx_t = m.rx_index("total").ok_or_else(|| {
            DataError::InvalidBundle("rx_names missing 'total'".to_string())
        })?;
        let idx_a = m.rx_index("absorption").ok_or_else(|| {
            DataError::InvalidBundle("rx_names missing 'absorption'".to_string())
        })?;
        let idx_f = m.rx_index("fission").ok_or_else(|| {
            DataError::InvalidBundle("rx_names missing 'fission'".to_string())
        })?;
        let idx_n2n = m.rx_index("n2n").ok_or_else(|| {
            DataError::InvalidBundle("rx_names missing 'n2n'".to_string())
        })?;
        let idx_n3n = m.rx_index("n3n");

        self.validate_nuclide_table(
            &self.nuclides,
            "nuclides",
            g,
            (idx_t, idx_a, idx_f, idx_n2n, idx_n3n),
        )?;

        if let Some(ref by_reg) = self.region_nuclides {
            if by_reg.len() != n_reg {
                return Err(DataError::InvalidBundle(format!(
                    "region_nuclides len {} != region_ids len {n_reg}",
                    by_reg.len()
                )));
            }
            for (r_idx, reg_opt) in by_reg.iter().enumerate() {
                if let Some(reg_nucs) = reg_opt {
                    let ctx_label = format!("region_nuclides '{}'", m.region_ids[r_idx]);
                    self.validate_nuclide_table(
                        reg_nucs,
                        &ctx_label,
                        g,
                        (idx_t, idx_a, idx_f, idx_n2n, idx_n3n),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Validates a complete nuclide table (base or per-region override) against manifest ZAIs,
    /// scalar/XS/scattering invariants, branching/yields, and NJOY GROUPR closure.
    fn validate_nuclide_table(
        &self,
        table: &[NuclideData],
        ctx_label: &str,
        g: usize,
        rx_idxs: (usize, usize, usize, usize, Option<usize>),
    ) -> Result<(), DataError> {
        let m = &self.shared.manifest;
        let (idx_t, idx_a, idx_f, idx_n2n, idx_n3n) = rx_idxs;
        if table.len() != m.nuclide_zais.len() {
            return Err(DataError::InvalidBundle(format!(
                "{ctx_label}: count {} != {}",
                table.len(),
                m.nuclide_zais.len()
            )));
        }
        let mut seen_zais = std::collections::HashSet::with_capacity(table.len());
        for (nuc_i, nuc) in table.iter().enumerate() {
            if !is_valid_bundle_zai(nuc.zai) || nuc.zai != m.nuclide_zais[nuc_i] {
                return Err(DataError::InvalidBundle(format!(
                    "{ctx_label}: invalid or mismatched nuclide ZAI {} at {nuc_i} (expected {})",
                    nuc.zai, m.nuclide_zais[nuc_i]
                )));
            }
            if !seen_zais.insert(nuc.zai) {
                return Err(DataError::InvalidBundle(format!(
                    "{ctx_label}: duplicate nuclide ZAI {}",
                    nuc.zai
                )));
            }
            self.validate_nuclide_record(nuc, idx_f, g)?;
            self.validate_nuclide_branching_and_yields(nuc, g)?;
            Self::validate_nuclide_groupr_closure(
                nuc, g, idx_t, idx_a, idx_n2n, idx_n3n,
            )?;
        }
        Ok(())
    }

    /// Checks schema version, strictly decreasing positive `energy_bounds_ev`, and unique path-safe `region_ids`.
    fn validate_manifest_axes_and_regions(&self) -> Result<(usize, usize), DataError> {
        let m = &self.shared.manifest;
        if !matches!(m.schema_version.as_str(), "1.0.0" | "1.5.0" | "2.0.0") {
            return Err(DataError::InvalidBundle(format!(
                "unsupported schema_version '{}'",
                m.schema_version
            )));
        }
        let g = m.num_groups;
        if g == 0 {
            return Err(DataError::InvalidBundle(
                "num_groups must be >= 1".to_string(),
            ));
        }
        if m.energy_bounds_ev.len() != g.saturating_add(1) {
            return Err(DataError::InvalidBundle(format!(
                "energy_bounds_ev length ({}) != num_groups + 1 ({})",
                m.energy_bounds_ev.len(),
                g.saturating_add(1)
            )));
        }
        for i in 0..g {
            if !m.energy_bounds_ev[i].is_finite()
                || !m.energy_bounds_ev[i + 1].is_finite()
                || m.energy_bounds_ev[i] <= m.energy_bounds_ev[i + 1]
            {
                return Err(DataError::InvalidBundle(format!(
                    "energy_bounds_ev not strictly decreasing at index {i}"
                )));
            }
        }
        if m.energy_bounds_ev[g] <= 0.0 || !m.energy_bounds_ev[0].is_finite() {
            return Err(DataError::InvalidBundle(
                "energy_bounds_ev must be finite and strictly positive".to_string(),
            ));
        }

        let n_reg = m.region_ids.len();
        if n_reg == 0 {
            return Err(DataError::InvalidBundle(
                "region_ids cannot be empty".to_string(),
            ));
        }
        let mut seen_regs = std::collections::HashSet::with_capacity(n_reg);
        for reg_id in &m.region_ids {
            if reg_id.is_empty()
                || reg_id.contains('/')
                || reg_id.contains('\\')
                || reg_id.contains('\0')
                || reg_id == "."
                || reg_id.contains("..")
            {
                return Err(DataError::InvalidBundle(format!(
                    "unsafe region_id '{reg_id}'"
                )));
            }
            if !seen_regs.insert(reg_id.as_str()) {
                return Err(DataError::InvalidBundle(format!(
                    "duplicate region_id '{reg_id}'"
                )));
            }
        }
        Ok((n_reg, g))
    }

    /// Validates `inv_velocity_s_per_cm`, escape XS, `ANS-5.1` decay heat, optional SPH and
    /// pin form-factor offsets/means, total-order lookup keys, delayed constants, and nuclide count.
    fn validate_core_metadata(&self, n_reg: usize, g: usize) -> Result<(), DataError> {
        let s = &self.shared;
        let m = &s.manifest;
        let reg_g = n_reg.checked_mul(g).ok_or_else(|| {
            DataError::InvalidBundle("region_ids * num_groups overflow".to_string())
        })?;
        if s.inv_velocity_s_per_cm.len() != reg_g
            || s.inv_velocity_s_per_cm
                .iter()
                .any(|&v| v <= 0.0 || !v.is_finite())
        {
            return Err(DataError::InvalidBundle(
                "invalid /metadata/inv_velocity_s_per_cm".to_string(),
            ));
        }
        if !s.escape_xs.bell_factor.is_finite()
            || s.escape_xs.bell_factor <= 0.0
            || s.escape_xs.mean_chord_cm.len() != n_reg
            || s.escape_xs
                .mean_chord_cm
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
            || s.escape_xs.dancoff.len() != reg_g
            || s.escape_xs
                .dancoff
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            || s.escape_xs.sigma_e_cm_inv.len() != reg_g
            || s.escape_xs
                .sigma_e_cm_inv
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(DataError::InvalidBundle(
                "invalid /metadata/escape_xs shapes or bounds".to_string(),
            ));
        }
        let alpha_sum: f64 = s.decay_heat.alpha_h.iter().sum();
        if s.decay_heat.alpha_h.is_empty()
            || s.decay_heat.alpha_h.len() != s.decay_heat.lambda_h_s_inv.len()
            || s.decay_heat
                .alpha_h
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0)
            || s.decay_heat
                .lambda_h_s_inv
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
            || !alpha_sum.is_finite()
            || (alpha_sum - 1.0).abs() > 1e-5
        {
            return Err(DataError::InvalidBundle(
                "invalid /metadata/decay_heat_ans51".to_string(),
            ));
        }
        if let Some(ref sph) = s.sph_factors
            && (sph.len() != reg_g || sph.iter().any(|&v| !v.is_finite() || v <= 0.0))
        {
            return Err(DataError::InvalidBundle(
                "invalid /macro_tables/*/sph_factors (length != N_reg*G or non-positive)"
                    .to_string(),
            ));
        }
        if s.pin_recon_offsets.len() != n_reg + 1
            || s.pin_recon_offsets[0] != 0
            || u32_to_usize(s.pin_recon_offsets[n_reg]) != s.pin_recon_factors.len()
        {
            return Err(DataError::InvalidBundle(
                "invalid Schema v1.5 pin_recon_offsets structure".to_string(),
            ));
        }
        for r_idx in 0..n_reg {
            let st = u32_to_usize(s.pin_recon_offsets[r_idx]);
            let en = u32_to_usize(s.pin_recon_offsets[r_idx + 1]);
            if en < st {
                return Err(DataError::InvalidBundle(
                    "non-monotonic pin_recon_offsets".to_string(),
                ));
            }
            if en > st {
                let slice = &s.pin_recon_factors[st..en];
                if slice.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                    return Err(DataError::InvalidBundle(format!(
                        "pin_recon region {} contains non-positive or non-finite factor",
                        m.region_ids[r_idx]
                    )));
                }
                let sum: f64 = slice.iter().sum();
                let n_f = f64::from(usize_to_u32(slice.len())?);
                if ((sum / n_f) - 1.0).abs() > 1.0e-9 {
                    return Err(DataError::InvalidBundle(format!(
                        "pin_recon region {} mean factor {:.12} != 1.0",
                        m.region_ids[r_idx],
                        sum / n_f
                    )));
                }
            }
        }
        if m.sqrt_t_grid.len() < 2
            || m.sqrt_t_keys.len() != m.sqrt_t_grid.len()
            || !is_strictly_ascending_u64(&m.sqrt_t_keys)
            || m.sqrt_t_grid
                .iter()
                .zip(&m.sqrt_t_keys)
                .any(|(&v, &k)| k != f64_order_key(v))
        {
            return Err(DataError::InvalidBundle(
                "invalid sqrt(T) grid/keys".to_string(),
            ));
        }
        if m.ln_sigma0_grid_asc.len() < 2
            || m.ln_sigma0_keys.len() != m.ln_sigma0_grid_asc.len()
            || !is_strictly_ascending_u64(&m.ln_sigma0_keys)
            || m.ln_sigma0_grid_asc
                .iter()
                .zip(&m.ln_sigma0_keys)
                .any(|(&v, &k)| k != f64_order_key(v))
        {
            return Err(DataError::InvalidBundle(
                "invalid ln(sigma0) grid/keys".to_string(),
            ));
        }
        let i_del = m.delayed_group_count;
        if m.delayed_lambda_s_inv.len() != i_del
            || m.delayed_lambda_s_inv
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(DataError::InvalidBundle(
                "delayed_lambda_s_inv length or domain mismatch".to_string(),
            ));
        }
        if self.nuclides.is_empty() {
            return Err(DataError::InvalidBundle(
                "nuclides cannot be empty".to_string(),
            ));
        }
        if self.nuclides.len() != m.nuclide_zais.len() {
            return Err(DataError::InvalidBundle(
                "nuclide count mismatch".to_string(),
            ));
        }
        Ok(())
    }

    /// Validates one nuclide's scalars, `sigma_inf` `[N_rx * G]`, `f_factors` `[N_rx_ss * N_T * N_s0 * G]`,
    /// Legendre CSR scattering matrices, physical `nu` bounds, `nu_fission` consistency, and normalized `chi`.
    #[allow(
        clippy::too_many_lines,
        reason = "sequential per-nuclide schema validation slightly exceeds 120 lines after wrapping"
    )]
    fn validate_nuclide_record(
        &self,
        nuc: &NuclideData,
        idx_f: usize,
        g: usize,
    ) -> Result<(), DataError> {
        let m = &self.shared.manifest;
        let n_rx = m.rx_names.len();
        let n_rx_ss = m.rx_ss_names.len();
        let n_t = m.temperature_grid_k.len();
        let n_s0 = m.sigma0_grid_b_asc.len();
        let i_del = m.delayed_group_count;

        let sigma_inf_len = n_rx.checked_mul(g).ok_or_else(|| {
            DataError::InvalidBundle("n_rx * num_groups overflow".to_string())
        })?;
        let f_factors_len = n_rx_ss
            .checked_mul(n_t)
            .and_then(|v| v.checked_mul(n_s0))
            .and_then(|v| v.checked_mul(g))
            .ok_or_else(|| {
                DataError::InvalidBundle("f_factors dimension overflow".to_string())
            })?;
        let delayed_g_len = i_del.checked_mul(g).ok_or_else(|| {
            DataError::InvalidBundle(
                "delayed_group_count * num_groups overflow".to_string(),
            )
        })?;

        if !nuc.atomic_mass_amu.is_finite()
            || nuc.atomic_mass_amu <= 0.0
            || !nuc.decay_lambda_s_inv.is_finite()
            || nuc.decay_lambda_s_inv < 0.0
            || !nuc.lambda_sf_s_inv.is_finite()
            || nuc.lambda_sf_s_inv < 0.0
            || !nuc.kappa_prompt_j.is_finite()
            || nuc.kappa_prompt_j < 0.0
            || !nuc.kappa_decay_j.is_finite()
            || nuc.kappa_decay_j < 0.0
            || !nuc.kappa_capture_j.is_finite()
            || nuc.kappa_capture_j < 0.0
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid scalar metadata",
                nuc.zai
            )));
        }
        if nuc.sigma_inf.len() != sigma_inf_len
            || nuc.sigma_inf.iter().any(|&v| v < 0.0 || !v.is_finite())
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid sigma_inf shape or values",
                nuc.zai
            )));
        }
        if nuc.f_factors.len() != f_factors_len
            || nuc.f_factors.iter().any(|&v| v <= 0.0 || !v.is_finite())
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid f_factors shape or values",
                nuc.zai
            )));
        }
        if nuc.scatter_l.len() != m.legendre_order_max.saturating_add(1) {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} scatter_l order count mismatch",
                nuc.zai
            )));
        }
        for (l, mat) in nuc.scatter_l.iter().enumerate() {
            if u32_to_usize(mat.n_rows) != g || u32_to_usize(mat.n_cols) != g {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} scatter_l{l} dimensions != {g}x{g}",
                    nuc.zai
                )));
            }
            mat.validate(&format!("nuclide {} scatter_l{l}", nuc.zai))?;
            if !m.allow_upscatter {
                for dst in 0..g {
                    let (start, end) = csr_row_range(&mat.indptr, dst);
                    for k in start..end {
                        let src = u32_to_usize(mat.indices[k]);
                        if src > dst && mat.values[k].abs() > 0.0 {
                            return Err(DataError::InvalidBundle(format!(
                                "nuclide {} scatter_l{l} has nonzero upscatter ({src} -> {dst}) while allow_upscatter=false",
                                nuc.zai
                            )));
                        }
                    }
                }
            }
        }

        let is_fissile = nuc.nu_prompt.iter().any(|&v| v > 0.0)
            || (0..g).any(|grp| nuc.sigma_inf[idx_f * g + grp] > 0.0);
        if nuc.chi_prompt.len() != g
            || nuc.chi_delayed.len() != delayed_g_len
            || nuc.nu_prompt.len() != g
            || nuc.nu_delayed.len() != delayed_g_len
            || nuc.chi_prompt.iter().any(|&v| !v.is_finite() || v < 0.0)
            || nuc.chi_delayed.iter().any(|&v| !v.is_finite() || v < 0.0)
            || nuc.nu_prompt.iter().any(|&v| !v.is_finite() || v < 0.0)
            || nuc.nu_delayed.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} fission_spectra shape or domain mismatch",
                nuc.zai
            )));
        }
        let idx_nu_f = m.rx_index("nu_fission");
        for grp in 0..g {
            let nu_p = nuc.nu_prompt[grp];
            if nu_p > 20.0 {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} g={grp} unphysical nu_prompt={nu_p} > 20",
                    nuc.zai
                )));
            }
            let nu_d_sum: f64 = (0..i_del).map(|d| nuc.nu_delayed[d * g + grp]).sum();
            if nu_d_sum > 1.0 {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} g={grp} unphysical nu_delayed sum={nu_d_sum} > 1",
                    nuc.zai
                )));
            }
            if let Some(idx_nf) = idx_nu_f {
                let sig_f = nuc.sigma_inf[idx_f * g + grp];
                let nu_sig_f = nuc.sigma_inf[idx_nf * g + grp];
                let expected = (nu_p + nu_d_sum) * sig_f;
                let tol = 1.0e-2 * nu_sig_f.max(expected) + 1.0e-9;
                if (nu_sig_f - expected).abs() > tol {
                    return Err(DataError::InvalidBundle(format!(
                        "nuclide {} g={grp} nu_fission={nu_sig_f} disagrees with \
                         (nu_p+nu_d)*sig_f={expected}",
                        nuc.zai
                    )));
                }
            }
        }
        if is_fissile {
            let chi_p_sum: f64 = nuc.chi_prompt.iter().sum();
            if (chi_p_sum - 1.0).abs() > 1e-10 {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} chi_prompt sum {chi_p_sum} != 1",
                    nuc.zai
                )));
            }
            for d in 0..i_del {
                let chi_d_sum: f64 = nuc.chi_delayed[d * g..(d + 1) * g].iter().sum();
                if (chi_d_sum - 1.0).abs() > 1e-10 {
                    return Err(DataError::InvalidBundle(format!(
                        "nuclide {} chi_delayed[{d}] sum {chi_d_sum} != 1",
                        nuc.zai
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates decay branching fractions (sum to `1.0`), transmutation isomeric ratios `[K_t * G]`,
    /// per-reaction branching sums (`<= 1.0`), supported `rx_id` codes, and fission product yields.
    fn validate_nuclide_branching_and_yields(
        &self,
        nuc: &NuclideData,
        g: usize,
    ) -> Result<(), DataError> {
        let m = &self.shared.manifest;
        let kd = nuc.decay_branching.mode_id.len();
        if nuc.decay_branching.target_zais.len() != kd
            || nuc.decay_branching.branching_ratios.len() != kd
            || nuc.decay_branching.mode_id.iter().any(|&mid| mid > 7)
            || nuc
                .decay_branching
                .target_zais
                .iter()
                .any(|&tz| !is_valid_bundle_zai(tz))
            || nuc
                .decay_branching
                .branching_ratios
                .iter()
                .any(|&b| b < 0.0 || !b.is_finite())
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid decay_branching shape or entry",
                nuc.zai
            )));
        }
        if nuc.decay_lambda_s_inv > 0.0 && kd > 0 {
            let total_br: f64 = nuc.decay_branching.branching_ratios.iter().sum();
            if (total_br - 1.0).abs() > 1e-10 {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} decay branching sum {total_br} != 1",
                    nuc.zai
                )));
            }
        }

        let kt = nuc.transmutation_branching.rx_id.len();
        let kt_g = kt.checked_mul(g).ok_or_else(|| {
            DataError::InvalidBundle(
                "transmutation_branching kt * g overflow".to_string(),
            )
        })?;
        if nuc.transmutation_branching.target_zais.len() != kt
            || nuc.transmutation_branching.isomeric_ratios.len() != kt_g
            || nuc
                .transmutation_branching
                .target_zais
                .iter()
                .any(|&tz| !is_valid_bundle_zai(tz))
            || nuc
                .transmutation_branching
                .isomeric_ratios
                .iter()
                .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid transmutation_branching shape or entry",
                nuc.zai
            )));
        }
        for &rx_id in &nuc.transmutation_branching.rx_id {
            if rx_id > 5
                || (rx_id == 4
                    && m.rx_index("nn_prime")
                        .or_else(|| m.rx_index("inelastic"))
                        .is_none())
                || (rx_id == 5 && m.rx_index("n3n").is_none())
            {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} unsupported or missing rx_names for transmutation rx_id {rx_id}",
                    nuc.zai
                )));
            }
        }
        if kt > 0 {
            for grp in 0..g {
                let mut rx_sums = [0.0_f64; 6];
                for (k, &rx_id) in nuc.transmutation_branching.rx_id.iter().enumerate() {
                    rx_sums[usize::from(rx_id)] +=
                        nuc.transmutation_branching.isomeric_ratios[k * g + grp];
                }
                for (rx_id, &sum) in rx_sums.iter().enumerate() {
                    if sum > 1.0 + 1.0e-9 {
                        return Err(DataError::InvalidBundle(format!(
                            "nuclide {} transmutation rx_id {rx_id} group {grp} isomeric ratio sum {sum} > 1",
                            nuc.zai
                        )));
                    }
                }
            }
        }

        Self::validate_nuclide_fission_yields(nuc)
    }

    /// Validates neutron-induced `[N_E * K_y]` and spontaneous fission product yield tables.
    fn validate_nuclide_fission_yields(nuc: &NuclideData) -> Result<(), DataError> {
        let fy = &nuc.fission_yields;
        let ne = fy.incident_energies_ev.len();
        let ky = fy.product_zais.len();
        let ne_ky = ne.checked_mul(ky).ok_or_else(|| {
            DataError::InvalidBundle("fission_yields ne * ky overflow".to_string())
        })?;
        if (ne == 0) != (ky == 0)
            || fy.indep_yields.len() != ne_ky
            || fy.cum_yields.len() != ne_ky
            || fy.incident_energies_ev.windows(2).any(|w| w[0] >= w[1])
            || fy
                .incident_energies_ev
                .iter()
                .chain(fy.indep_yields.iter())
                .chain(fy.cum_yields.iter())
                .any(|&v| !v.is_finite() || v < 0.0)
            || fy.product_zais.iter().any(|&pz| !is_valid_bundle_zai(pz))
            || fy.sf_yields.len() != fy.sf_product_zais.len()
            || fy.sf_yields.iter().any(|&v| !v.is_finite() || v < 0.0)
            || fy
                .sf_product_zais
                .iter()
                .any(|&pz| !is_valid_bundle_zai(pz))
        {
            return Err(DataError::InvalidBundle(format!(
                "nuclide {} invalid fission_yields shape or domain",
                nuc.zai
            )));
        }
        Ok(())
    }

    /// Enforces NJOY `GROUPR` `P0` scattering diagonal balance per source group in a single
    /// `O(nnz)` pass:
    /// `sig_s0(g -> g) = sig_t - sig_a + sig_n2n + 2 * sig_n3n - sum_{g' != g} sig_s0(g -> g')`.
    fn validate_nuclide_groupr_closure(
        nuc: &NuclideData,
        g: usize,
        idx_t: usize,
        idx_a: usize,
        idx_n2n: usize,
        idx_n3n: Option<usize>,
    ) -> Result<(), DataError> {
        let s0 = &nuc.scatter_l[0];
        let mut diag = vec![0.0_f64; g];
        let mut off_diag = vec![0.0_f64; g];
        for (dst, diag_slot) in diag.iter_mut().enumerate() {
            let (start, end) = csr_row_range(&s0.indptr, dst);
            for k in start..end {
                let src = u32_to_usize(s0.indices[k]);
                if src == dst {
                    *diag_slot += s0.values[k];
                } else {
                    off_diag[src] += s0.values[k];
                }
            }
        }
        for src_g in 0..g {
            let sig_t = nuc.sigma_inf[idx_t * g + src_g];
            let sig_a = nuc.sigma_inf[idx_a * g + src_g];
            let sig_n2n = nuc.sigma_inf[idx_n2n * g + src_g];
            let sig_n3n = idx_n3n.map_or(0.0, |i| nuc.sigma_inf[i * g + src_g]);
            // Particle balance counts (n,2n) as +1 and (n,3n) as +2 net scattered neutrons.
            let expected_diag = sig_t - sig_a + sig_n2n + 2.0 * sig_n3n - off_diag[src_g];
            let actual_diag = diag[src_g];
            if expected_diag < -1e-11 {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} group {src_g} negative implied elastic diagonal {expected_diag}",
                    nuc.zai
                )));
            }
            let tol = 1e-9 * sig_t.abs().max(1.0);
            if (actual_diag - expected_diag).abs() > tol {
                return Err(DataError::InvalidBundle(format!(
                    "nuclide {} group {src_g} scatter_l0 diagonal {actual_diag} != NJOY GROUPR closure {expected_diag}",
                    nuc.zai
                )));
            }
        }
        Ok(())
    }
}

/// Flat `SoA` thermal-hydraulic field across channels & axial/radial nodes.
///
/// Stores both bulk core/channel coupling fields (`t_eff`, `t_clad`, `t_na`, `rho_na`, `p_na`,
/// `mdot_ch`, `boiling_margin`) and complete transient state (`t_pin`, `h_na`, `h_in_ch`,
/// `h_out_ch`, `q_wall`) so `ThermalHydraulicsModel::step_implicit` remains pure and rollback-safe.
#[derive(Clone, Debug, PartialEq)]
pub struct ThField {
    /// Number of parallel TH channels.
    pub n_channels: usize,
    /// Number of axial nodes per channel.
    pub n_axial: usize,
    /// Number of radial pin shells per axial node (`0` if bulk-only).
    pub n_radial: usize,
    /// Effective Doppler fuel temperature per `(channel, axial)` node.
    pub t_eff: Vec<Kelvin>,
    /// Mean cladding temperature per `(channel, axial)` node.
    pub t_clad: Vec<Kelvin>,
    /// Bulk liquid sodium coolant temperature per `(channel, axial)` node.
    pub t_na: Vec<Kelvin>,
    /// Liquid sodium mass density `[kg/m^3]` per `(channel, axial)` node.
    pub rho_na: Vec<f64>,
    /// Local sodium coolant static pressure per `(channel, axial)` node.
    pub p_na: Vec<Pascal>,
    /// Channel coolant mass flow rate `[n_channels]`.
    pub mdot_ch: Vec<KgPerS>,
    /// Local subcooling margin `T_sat - T_Na` per `(channel, axial)` node.
    pub boiling_margin: Vec<Kelvin>,
    /// Radial pin shell temperatures (`[n_channels * n_axial * n_radial]`).
    pub t_pin: Vec<Kelvin>,
    /// Peak fuel shell temperature per `(channel, axial)` node.
    pub t_fuel_max: Vec<Kelvin>,
    /// Reconstructed cladding inner surface temperature `T_ci` per `(channel, axial)` node.
    pub t_clad_inner: Vec<Kelvin>,
    /// Reconstructed cladding outer surface temperature `T_co` per `(channel, axial)` node.
    pub t_clad_outer: Vec<Kelvin>,
    /// Wall heat flux `q''_w` `[W/m^2]` per `(channel, axial)` node.
    pub q_wall: Vec<f64>,
    /// Nodal thermal power `[W]` deposited per `(channel, axial)` node when this state was solved.
    pub q_node_w: Vec<f64>,
    /// Sodium specific enthalpy per `(channel, axial)` node.
    pub h_na: Vec<JPerKg>,
    /// Channel inlet sodium specific enthalpy `[n_channels]`.
    pub h_in_ch: Vec<JPerKg>,
    /// Channel outlet sodium specific enthalpy `[n_channels]`.
    pub h_out_ch: Vec<JPerKg>,
    /// Core plenum-to-plenum pressure drop `Delta P_core`.
    pub delta_p_core: Pascal,
}

impl ThField {
    /// Constructs a `ThField` from bulk vectors without detailed pin-shell/enthalpy history.
    #[must_use]
    pub fn from_bulk(
        t_eff: Vec<Kelvin>,
        t_clad: Vec<Kelvin>,
        t_na: Vec<Kelvin>,
        rho_na: Vec<f64>,
        p_na: Vec<Pascal>,
        mdot_ch: Vec<KgPerS>,
        boiling_margin: Vec<Kelvin>,
    ) -> Self {
        let n_channels = mdot_ch.len();
        let n_axial = t_eff.len().checked_div(n_channels).unwrap_or(0);
        Self {
            n_channels,
            n_axial,
            n_radial: 0,
            t_eff,
            t_clad: t_clad.clone(),
            t_na,
            rho_na,
            p_na,
            mdot_ch,
            boiling_margin,
            t_pin: Vec::new(),
            t_fuel_max: Vec::new(),
            t_clad_inner: t_clad,
            t_clad_outer: Vec::new(),
            q_wall: Vec::new(),
            q_node_w: Vec::new(),
            h_na: Vec::new(),
            h_in_ch: Vec::new(),
            h_out_ch: Vec::new(),
            delta_p_core: Pascal::new(0.0),
        }
    }
}

/// Core thermal-hydraulic boundary conditions and control-rod positions at a time step.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreBoundaryInputs {
    /// Inlet sodium temperatures per channel `[n_channels]`.
    pub t_in: Vec<Kelvin>,
    /// Total core primary coolant mass flow rate `[kg/s]`.
    pub mdot_core: KgPerS,
    /// Upper core outlet plenum pressure `[Pa]`.
    pub p_out: Pascal,
    /// Control-rod bank insertion heights `[cm]`.
    pub z_cr: Vec<f64>,
}

// - traits section                                                                   - //

/// Pure, rollback-safe TH stepper: consumes `prev: &ThField` cleanly without mutating `t_n` state.
pub trait ThermalHydraulicsModel: Send + Sync {
    // required functions
    /// Solves the steady-state coupled thermal-hydraulic field for zonal power `power` and boundary conditions `bc`.
    ///
    /// # Errors
    /// Returns `DataError` on invalid inputs, invalid thermal state, or non-convergence.
    fn solve_steady(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<ThField, DataError>;

    /// Advances the thermal-hydraulic state implicitly from `prev` over time step `dt` `[s]`.
    ///
    /// # Errors
    /// Returns `DataError` on invalid inputs, mismatched state dimensions, or solver failure.
    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, DataError>;
}

/// Diagnostic metrics returned by one transient solver macro-step (`ATOME-SPEC-02` Sec. 6.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepStats {
    /// Accepted time step size `[s]`.
    pub dt_used: f64,
    /// Suggested next macro-step size from the adaptive controller `[s]`.
    pub dt_next: f64,
    /// Relative shape distortion `eta_Psi` at step acceptance (`0.0` for `DirectImplicit`).
    pub shape_err: f64,
    /// Inner implicit TH + prompt-expansion Picard iterations executed.
    pub picard_iters: usize,
    /// Number of PCQM macro-step rejections prior to acceptance.
    pub rejections: usize,
    /// Total space-time linear Krylov iterations executed during the step.
    pub krylov_iters: usize,
}

/// Contiguous scalar group-flux vector across mesh cells and energy groups.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxVec(pub Vec<f64>);

/// Time-stamped multigroup zone-averaged scalar flux snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct FluxSnapshot {
    /// Simulation timestamp `[s]`.
    pub t_s: f64,
    /// Zone-averaged multigroup flux values.
    pub zone_flux: Vec<f64>,
}

/// Stopping tolerances for power/Wielandt eigenvalue and fixed-source neutronics solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenTol {
    /// Relative `k_eff` convergence tolerance.
    pub k_tol: f64,
    /// Relative scalar flux residual tolerance.
    pub flux_tol: f64,
    /// Relative fission source residual tolerance.
    pub fiss_tol: f64,
    /// Minimum inner linear solver relative tolerance floor.
    pub inner_floor: f64,
}

impl EigenTol {
    /// Production stopping criteria (`ATOME-SPEC-02` Table 2.1).
    #[must_use]
    pub const fn production() -> Self {
        Self {
            k_tol: 1.0e-8,
            flux_tol: 1.0e-6,
            fiss_tol: 1.0e-7,
            inner_floor: 1.0e-9,
        }
    }

    /// High-precision Verification Mode stopping criteria (`ATOME-SPEC-02` Sec. 2.1 & ROADMAP M3).
    #[must_use]
    pub const fn verification() -> Self {
        Self {
            k_tol: 1.0e-13,
            flux_tol: 1.0e-12,
            fiss_tol: 1.0e-12,
            inner_floor: 1.0e-13,
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "test explicitly verifies f64_order_key matches IEEE-754 exact equality"
    )]
    fn f64_order_key_edge_cases_and_exhaustive_grid() {
        // Signed zeros normalize to identical key
        assert_eq!(f64_order_key(-0.0), f64_order_key(0.0));

        // Canonical ordered ladder covering extremes, subnormals, normal bounds, and signed zero
        let mut grid: Vec<f64> = vec![
            f64::MIN,
            -1.0e150,
            -1.0e10,
            -1.0,
            -1.0e-12,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1_u64 << 51),
            -f64::from_bits(1),
            0.0,
            f64::from_bits(1),
            f64::from_bits(1_u64 << 51),
            f64::MIN_POSITIVE,
            1.0e-12,
            1.0,
            1.0e10,
            1.0e150,
            f64::MAX,
        ];
        // Add dense log-spaced points across +/- 1e-30..1e30
        for exp in -30..=30 {
            let p = 10.0_f64.powi(exp);
            grid.push(-p);
            grid.push(p);
        }
        grid.sort_by(f64::total_cmp);
        grid.dedup();

        // Exhaustive O(N^2) pairwise order-preservation check
        for &a in &grid {
            for &b in &grid {
                let ka = f64_order_key(a);
                let kb = f64_order_key(b);
                assert_eq!(a < b, ka < kb, "order mismatch for a={a}, b={b}");
                assert_eq!(a == b, ka == kb, "eq mismatch for a={a}, b={b}");
            }
        }
        // Check -0.0 against every grid element
        for &b in &grid {
            assert_eq!((-0.0_f64) < b, f64_order_key(-0.0) < f64_order_key(b));
            assert_eq!((-0.0_f64) == b, f64_order_key(-0.0) == f64_order_key(b));
        }
    }

    struct BundleParts {
        manifest: Manifest,
        inv_vel: Vec<f64>,
        esc: EscapeXsMetadata,
        dh: DecayHeatMetadata,
        sph: Option<Vec<f64>>,
        nucs: Vec<NuclideData>,
    }

    fn minimal_valid_bundle_parts() -> BundleParts {
        let temps = vec![300.0_f64, 900.0];
        let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
        let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t").unwrap();
        let s0_asc = vec![10.0_f64, 100.0];
        let ln_s0: Vec<f64> = s0_asc.iter().map(|s| s.ln()).collect();
        let ln_sigma0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0").unwrap();
        let manifest = Manifest {
            schema_version: "1.0.0".to_string(),
            library_id: "UNIT".to_string(),
            sha256_provenance: "0".repeat(64),
            bundle_sha256: "0".repeat(64),
            njoy_version: "2016.78".to_string(),
            openmc_version: "0.15.0".to_string(),
            hdf5_version: "2.3.0".to_string(),
            energy_bounds_ev: vec![1.0e7, 1.0e-5],
            num_groups: 1,
            delayed_group_count: 1,
            delayed_lambda_s_inv: vec![0.08],
            legendre_order_max: 0,
            allow_upscatter: false,
            temperature_grid_k: temps,
            sqrt_t_grid: sqrt_t,
            sqrt_t_keys,
            sigma0_grid_b_raw: s0_asc.clone(),
            sigma0_grid_b_asc: s0_asc,
            ln_sigma0_grid_asc: ln_s0,
            ln_sigma0_keys,
            sigma0_was_reversed: false,
            region_ids: vec!["core".to_string()],
            rx_names: vec![
                "total".to_string(),
                "absorption".to_string(),
                "fission".to_string(),
                "n2n".to_string(),
            ],
            rx_ss_names: vec!["total".to_string()],
            nuclide_zais: vec![110_230],
        };
        let s0 = CsrMatrixF64 {
            n_rows: 1,
            n_cols: 1,
            indptr: vec![0, 1],
            indices: vec![0],
            values: vec![3.0],
        };
        let na23 = NuclideData {
            zai: 110_230,
            atomic_mass_amu: 22.99,
            decay_lambda_s_inv: 0.0,
            lambda_sf_s_inv: 0.0,
            kappa_prompt_j: 0.0,
            kappa_decay_j: 0.0,
            kappa_capture_j: 1.0e-12,
            sigma_inf: vec![3.1, 0.1, 0.0, 0.0],
            f_factors: vec![1.0; 4].into(),
            scatter_l: vec![s0],
            chi_prompt: vec![0.0],
            chi_delayed: vec![0.0],
            nu_prompt: vec![0.0],
            nu_delayed: vec![0.0],
            decay_branching: DecayBranching {
                mode_id: vec![],
                target_zais: vec![],
                branching_ratios: vec![],
            },
            transmutation_branching: TransmutationBranching {
                rx_id: vec![],
                target_zais: vec![],
                isomeric_ratios: vec![],
            },
            fission_yields: FissionYields {
                incident_energies_ev: vec![],
                product_zais: vec![],
                indep_yields: vec![],
                cum_yields: vec![],
                sf_product_zais: vec![],
                sf_yields: vec![],
            },
        };
        let inv_vel = vec![1.0e-8];
        let esc = EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6],
            dancoff: vec![0.3],
            sigma_e_cm_inv: vec![1.1],
        };
        let dh = DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        };
        BundleParts {
            manifest,
            inv_vel,
            esc,
            dh,
            sph: None,
            nucs: vec![na23],
        }
    }

    #[test]
    fn bundle_try_new_enforces_extended_invariants() {
        // Baseline valid + SF-only fission yields passes
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].fission_yields.sf_product_zais = vec![541_350];
        p.nucs[0].fission_yields.sf_yields = vec![0.06];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_ok()
        );

        // Unsafe region_id rejected
        let mut p = minimal_valid_bundle_parts();
        p.manifest.region_ids = vec!["../bad".to_string()];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Dancoff out of [0, 1] rejected
        let mut p = minimal_valid_bundle_parts();
        p.esc.dancoff = vec![1.2];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Non-positive decay_heat lambda rejected
        let mut p = minimal_valid_bundle_parts();
        p.dh.lambda_h_s_inv = vec![0.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Duplicate ZAIs rejected
        let mut p = minimal_valid_bundle_parts();
        p.manifest.nuclide_zais.push(110_230);
        p.nucs.push(p.nucs[0].clone());
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Mismatched decay_branching lengths rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].decay_branching.mode_id = vec![1];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Invalid target ZAI in transmutation_branching rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![1];
        p.nucs[0].transmutation_branching.target_zais = vec![999_999_999];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Unsupported transmutation rx_id (> 5) or missing optional rx_names rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![6];
        p.nucs[0].transmutation_branching.target_zais = vec![922_350];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].transmutation_branching.rx_id = vec![4];
        p.nucs[0].transmutation_branching.target_zais = vec![922_350];
        p.nucs[0].transmutation_branching.isomeric_ratios = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Mismatched sf_yields length rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].fission_yields.sf_product_zais = vec![541_350];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );

        // Unphysical nu_prompt > 20 (simulating old nu / sig_f GENDF bug) rejected
        let mut p = minimal_valid_bundle_parts();
        p.nucs[0].nu_prompt = vec![1.0e8];
        p.nucs[0].chi_prompt = vec![1.0];
        p.nucs[0].chi_delayed = vec![1.0];
        assert!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs)
                .is_err()
        );
    }

    #[test]
    fn cusparse_i32_exports_and_gpu_buffer_layout_match_contracts() {
        let csr = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            values: vec![1.5, -0.25, 2.0],
        };
        let csr_i32 = csr.to_cusparse_i32().expect("csr i32");
        assert_eq!(csr_i32.n_rows, 2);
        assert_eq!(csr_i32.nnz, 3);
        assert_eq!(csr_i32.row_ptr, vec![0, 2, 3]);
        assert_eq!(csr_i32.col_idx, vec![0, 1, 1]);

        let bsr = Bsr2x2MatrixF64 {
            n_cells: 2,
            indptr: vec![0, 2, 4],
            indices: vec![0, 1, 0, 1],
            blocks: vec![
                [4.0, -0.5, -0.5, 9.0],
                [-0.2, 0.0, 0.0, -0.1],
                [-0.2, 0.0, 0.0, -0.1],
                [5.0, -0.4, -0.4, 8.0],
            ],
        };
        let bsr_i32 = bsr.to_cusparse_i32().expect("bsr i32");
        assert_eq!(bsr_i32.n_blocks, 2);
        assert_eq!(bsr_i32.nnz_blocks, 4);
        assert_eq!(bsr_i32.values.len(), 16);
        let f32_vals = bsr.values_f32_flat().expect("bsr f32");
        assert_eq!(f32_vals.len(), 16);
        assert!((f64::from(f32_vals[0]) - 4.0).abs() < 1.0e-6);

        let too_big = u32_slice_to_i32(&[u32::MAX], "overflow");
        assert!(too_big.is_err());

        let m8b = GpuBufferLayout::single_core(33, 220_560, 2).expect("m8b layout");
        assert_eq!(m8b.vram_bytes_f64().unwrap(), 116_455_680);
        assert_eq!(m8b.vram_bytes_f32().unwrap(), 58_227_840);

        let m8c = GpuBufferLayout::batched(33, 220_560, 2, 32).expect("m8c layout");
        let idx0 = m8c.index(5, 100, 1, 0).expect("idx0");
        let idx1 = m8c.index(5, 100, 1, 1).expect("idx1");
        assert_eq!(idx1 - idx0, 1);
        assert!(GpuBufferLayout::batched(33, 100, 2, 65).is_err());
    }

    #[test]
    fn region_nuclides_validation_and_fallback() {
        let mut p = minimal_valid_bundle_parts();
        p.manifest.region_ids = vec!["reg0".to_string(), "reg1".to_string()];
        let g = p.manifest.num_groups;
        p.inv_vel = vec![1.0e-8; 2 * g];
        p.esc.mean_chord_cm = vec![0.5, 0.5];
        p.esc.dancoff = vec![0.2; 2 * g];
        p.esc.sigma_e_cm_inv = vec![1.0; 2 * g];
        let base_nuc = p.nucs[0].clone();
        let mut reg0_nuc = base_nuc.clone();
        reg0_nuc.sigma_inf[0] += 0.5;
        reg0_nuc.scatter_l[0].values[0] += 0.5;
        let bundle = NuclearDataBundle::try_new(
            p.manifest.clone(),
            p.inv_vel.clone(),
            p.esc.clone(),
            p.dh.clone(),
            p.sph.clone(),
            p.nucs.clone(),
        )
        .unwrap();
        assert!(!bundle.has_region_nuclides());
        assert!(
            (bundle.nuclides_for_region(0)[0].sigma_inf[0] - base_nuc.sigma_inf[0]).abs()
                < 1e-12
        );

        let with_reg = bundle
            .clone()
            .with_region_nuclides(vec![Some(vec![reg0_nuc.clone()]), None])
            .unwrap();
        assert!(with_reg.has_region_nuclides());
        assert!(
            (with_reg.nuclides_for_region(0)[0].sigma_inf[0] - reg0_nuc.sigma_inf[0])
                .abs()
                < 1e-12
        );
        assert!(
            (with_reg.nuclides_for_region(1)[0].sigma_inf[0] - base_nuc.sigma_inf[0])
                .abs()
                < 1e-12
        );

        // Violating GROUPR closure in a region override is rejected by both constructors.
        let mut bad_closure = base_nuc.clone();
        bad_closure.sigma_inf[0] += 0.5;
        assert!(matches!(
            bundle
                .clone()
                .with_region_nuclides(vec![Some(vec![bad_closure.clone()]), None]),
            Err(DataError::InvalidBundle(_))
        ));
        assert!(matches!(
            bundle.with_nuclides_and_regions(
                p.nucs.clone(),
                Some(vec![Some(vec![bad_closure]), None]),
            ),
            Err(DataError::InvalidBundle(_))
        ));

        let mut bad_zai = base_nuc;
        bad_zai.zai = 922_380;
        let err = with_reg
            .with_region_nuclides(vec![Some(vec![bad_zai]), None])
            .unwrap_err();
        assert!(matches!(err, DataError::InvalidBundle(_)), "got {err:?}");
    }

    #[test]
    fn bundle_enforces_upscatter_transmutation_sum_and_covariance_factor() {
        // Nonzero upscatter rejected when allow_upscatter == false.
        let mut p = minimal_valid_bundle_parts();
        p.manifest.num_groups = 2;
        p.manifest.energy_bounds_ev = vec![1.0e7, 1.0e5, 1.0e-5];
        p.inv_vel = vec![1.0e-8, 2.0e-8];
        p.esc.dancoff = vec![0.3, 0.3];
        p.esc.sigma_e_cm_inv = vec![1.1, 1.1];
        p.nucs[0].sigma_inf = vec![3.1, 4.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0];
        p.nucs[0].f_factors = vec![1.0; 8].into();
        p.nucs[0].chi_prompt = vec![0.0, 0.0];
        p.nucs[0].chi_delayed = vec![0.0, 0.0];
        p.nucs[0].nu_prompt = vec![0.0, 0.0];
        p.nucs[0].nu_delayed = vec![0.0, 0.0];
        // col 1 -> row 0 (upscatter = 0.5) while allow_upscatter = false.
        p.nucs[0].scatter_l = vec![CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            values: vec![3.0, 0.5, 3.5],
        }];
        assert!(matches!(
            NuclearDataBundle::try_new(
                p.manifest.clone(),
                p.inv_vel.clone(),
                p.esc.clone(),
                p.dh.clone(),
                p.sph.clone(),
                p.nucs.clone(),
            ),
            Err(DataError::InvalidBundle(_))
        ));
        p.manifest.allow_upscatter = true;
        let bundle = NuclearDataBundle::try_new(
            p.manifest.clone(),
            p.inv_vel.clone(),
            p.esc.clone(),
            p.dh.clone(),
            p.sph.clone(),
            p.nucs.clone(),
        )
        .unwrap();

        // Covariance with bogus L != sqrt(rel_cov) rejected; valid Cholesky L accepted.
        let bad_cov = NuclideCovariance {
            zai: 110_230,
            reactions: vec![2],
            n_groups: 2,
            rel_cov: vec![0.04, 0.0, 0.0, 0.09],
            factor: vec![0.0; 4],
            clip_frobenius_rel: 0.0,
        };
        assert!(matches!(
            bundle.clone().with_covariances(vec![bad_cov]),
            Err(DataError::InvalidBundle(_))
        ));
        let good_cov = NuclideCovariance {
            zai: 110_230,
            reactions: vec![2],
            n_groups: 2,
            rel_cov: vec![0.04, 0.0, 0.0, 0.09],
            factor: vec![0.2, 0.0, 0.0, 0.3],
            clip_frobenius_rel: 0.0,
        };
        assert!(bundle.with_covariances(vec![good_cov]).is_ok());

        // Transmutation isomeric ratio sum > 1.0 rejected.
        p.nucs[0].transmutation_branching = TransmutationBranching {
            rx_id: vec![1, 1],
            target_zais: vec![110_240, 110_241],
            isomeric_ratios: vec![0.7, 0.5, 0.6, 0.5],
        };
        assert!(matches!(
            NuclearDataBundle::try_new(p.manifest, p.inv_vel, p.esc, p.dh, p.sph, p.nucs),
            Err(DataError::InvalidBundle(_))
        ));
    }

    #[test]
    fn csr_accessors_preserve_bounds_and_lookup_contracts() {
        let csr = CsrMatrixF64 {
            n_rows: 2,
            n_cols: 3,
            indptr: vec![0, 2, 3],
            indices: vec![0, 2, 1],
            values: vec![1.5, -2.0, 3.25],
        };
        assert_eq!((csr.n_rows(), csr.n_cols(), csr.nnz()), (2, 3, 3));
        assert_eq!(csr.indptr(), &[0, 2, 3]);
        assert_eq!(csr.indices(), &[0, 2, 1]);
        assert_eq!(csr.values(), &[1.5, -2.0, 3.25]);
        assert_eq!(csr.row_range(0), Some((0, 2)));
        assert_eq!(csr.row_range(2), None);
        assert_eq!(csr.row_entries(1), Some((&[1_u32][..], &[3.25_f64][..])));
        assert_eq!(csr.row_entries(2), None);
        assert!((csr.entry(0, 2) - (-2.0)).abs() < 1e-15);
        assert!(csr.entry(1, 0).abs() < 1e-15);
        assert!(csr.entry(9, 0).abs() < 1e-15);
    }

    #[test]
    fn bsr_accessors_preserve_bounds_and_lookup_contracts() {
        let bsr = Bsr2x2MatrixF64 {
            n_cells: 2,
            indptr: vec![0, 2, 4],
            indices: vec![0, 1, 0, 1],
            blocks: vec![
                [1.0, 0.1, 0.1, 2.0],
                [-0.5, 0.0, 0.0, -0.25],
                [-0.5, 0.0, 0.0, -0.25],
                [1.5, 0.2, 0.2, 2.5],
            ],
        };
        assert_eq!((bsr.n_cells(), bsr.num_blocks()), (2, 4));
        assert_eq!(bsr.indptr(), &[0, 2, 4]);
        assert_eq!(bsr.indices(), &[0, 1, 0, 1]);
        assert_eq!(bsr.blocks().len(), 4);
        assert_eq!(bsr.row_range(1), Some((2, 4)));
        assert_eq!(bsr.row_range(2), None);
        assert_eq!(
            bsr.row_blocks(0).map(|(c, b)| (c.len(), b.len())),
            Some((2, 2))
        );
        assert_eq!(bsr.block_at(0, 1), Some([-0.5, 0.0, 0.0, -0.25]));
        assert_eq!(bsr.block_at(0, 0), bsr.diag_block(0));
        assert_eq!(bsr.block_at(2, 0), None);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn check_f64_order_key_total_order() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        kani::assume(a.is_finite() && b.is_finite());
        let ka = f64_order_key(a);
        let kb = f64_order_key(b);
        assert!((a < b) == (ka < kb));
        assert!((a == b) == (ka == kb));
        assert!(f64_order_key(-0.0) == f64_order_key(0.0));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn check_find_bracket_f64_bounds() {
        let a0: f64 = kani::any();
        let a1: f64 = kani::any();
        let a2: f64 = kani::any();
        let x: f64 = kani::any();
        kani::assume(a0.is_finite() && a1.is_finite() && a2.is_finite());
        kani::assume(a0 < a1 && a1 < a2);
        let axis = [a0, a1, a2];
        let keys = [f64_order_key(a0), f64_order_key(a1), f64_order_key(a2)];
        match find_bracket_f64(&axis, &keys, x) {
            Ok((lo, hi)) => {
                assert!(x.is_finite());
                assert!(lo < hi && hi == lo + 1 && hi < axis.len());
            }
            Err(_) => {
                assert!(!x.is_finite());
            }
        }
    }
}
