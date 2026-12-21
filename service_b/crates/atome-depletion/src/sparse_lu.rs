// SPDX-License-Identifier: MIT

//! Fill-reducing Minimum Degree (`SymbolicOrdering`) and Gilbert–Peierls sparse complex LU.
//!
//! `SymbolicOrdering` is computed once from the symmetrized sparsity graph `A + A^T`
//! and reused across all CRAM poles, internal substeps, and burnup zones (`ATOME-SPEC-02` Sec. 4.2).
//! `SparseComplexLu` factors `P (h A - theta I) P^T` once per pole `k` via left-looking
//! Gilbert–Peierls DFS reachability with threshold partial pivoting (`0.1 * max_abs`) and
//! precomputed [`SmithDiv`] reciprocals, reusing cached `(L_k, U_k)` across all `M_sub` substeps.

use crate::DepletionError;
use std::collections::BTreeSet;
use std::sync::Arc;

use atome_data::CsrMatrixF64;
use atome_kernel::bateman::validate_bateman_csr;
use atome_kernel::cast::u32_to_usize;
use atome_kernel::cram_lu::{check_complex_pivot_f64, validate_pivot_perm};
use atome_kernel::csr::csr_row_range;

use crate::c64::{C64, SmithDiv};

// - structures section                                                               - //

/// Fill-reducing symmetric permutation `P` for sparse LU (`new_idx -> old_idx`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolicOrdering {
    /// Matrix dimension `n`.
    pub n: usize,
    /// `perm[new] = old`.
    pub perm: Vec<usize>,
    /// `inv_perm[old] = new`.
    pub inv_perm: Vec<usize>,
}

impl SymbolicOrdering {
    // constructors
    /// Identity permutation `0..n`.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let perm: Vec<usize> = (0..n).collect();
        let inv_perm = perm.clone();
        Self { n, perm, inv_perm }
    }

    /// Computes a Minimum-Degree fill-reducing heuristic permutation (with a degree-48 hub clique cap)
    /// on the symmetrized graph `A + A^T`.
    ///
    /// Keeps dense fissioning actinide rows near the end of the elimination order to avoid
    /// unnecessary fill-in inside light-nuclide decay and activation chains.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if `n_nuc >= u32::MAX` or `(indptr, indices)` fail canonical Bateman validation.
    pub fn compute_min_degree(
        n_nuc: usize,
        indptr: &[u32],
        indices: &[u32],
    ) -> Result<Self, DepletionError> {
        if n_nuc >= u32_to_usize(u32::MAX) {
            return Err(DepletionError::InvalidInput(
                "n_nuc >= u32::MAX in SymbolicOrdering::compute_min_degree".to_string(),
            ));
        }
        if !validate_bateman_csr(n_nuc, indptr, indices) {
            return Err(DepletionError::InvalidInput(
                "invalid canonical Bateman CSR in SymbolicOrdering::compute_min_degree"
                    .to_string(),
            ));
        }
        if n_nuc <= 2 {
            return Ok(Self::identity(n_nuc));
        }

        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_nuc];
        for (r, _) in (0..n_nuc).enumerate() {
            let (start, end) = csr_row_range(indptr, r);
            for &col in &indices[start..end] {
                let c = u32_to_usize(col);
                if r != c {
                    adj[r].insert(c);
                    adj[c].insert(r);
                }
            }
        }

        let mut eliminated = vec![false; n_nuc];
        let mut perm = Vec::with_capacity(n_nuc);
        let mut deg: Vec<usize> = adj.iter().map(BTreeSet::len).collect();

        for _step in 0..n_nuc {
            let mut best_u = usize::MAX;
            let mut best_deg = usize::MAX;
            for (u, &elim) in eliminated.iter().enumerate() {
                if !elim && deg[u] < best_deg {
                    best_deg = deg[u];
                    best_u = u;
                    // Degree <= 1 introduces zero fill-in, so no better candidate exists.
                    if best_deg <= 1 {
                        break;
                    }
                }
            }
            debug_assert!(best_u < n_nuc);
            eliminated[best_u] = true;
            perm.push(best_u);

            let nbrs: Vec<usize> = adj[best_u]
                .iter()
                .copied()
                .filter(|&v| !eliminated[v])
                .collect();
            for &v in &nbrs {
                adj[v].remove(&best_u);
            }

            // Merge clique among active neighbors (cap full clique insertion above 48 to keep O(nnz) speed
            // on dense fission hubs while preserving exact minimum-degree behavior on decay subgraphs).
            if nbrs.len() <= 48 {
                for a in 0..nbrs.len() {
                    let va = nbrs[a];
                    for &vb in nbrs.iter().skip(a + 1) {
                        adj[va].insert(vb);
                        adj[vb].insert(va);
                    }
                }
                for &v in &nbrs {
                    deg[v] = adj[v].len();
                }
            } else {
                // Approximate upper-bound degree update avoids quadratic clique insertion on hubs.
                for &v in &nbrs {
                    deg[v] = adj[v].len().saturating_add(nbrs.len() - 1);
                }
            }
        }

        let inv_perm = atome_kernel::perm::invert_permutation(&perm)?;
        Ok(Self {
            n: n_nuc,
            perm,
            inv_perm,
        })
    }

    /// Returns `true` if `ordering` is a valid `C39` bijection for an `n x n` matrix.
    #[must_use]
    pub fn is_valid_for(&self, n: usize) -> bool {
        self.n == n && validate_pivot_perm(n, &self.perm, &self.inv_perm)
    }
}

/// Shared symbolic structure of a [`SparseComplexLu`] factorization (`p_row`, `L`/`U` column
/// sparsity, and fill-reducing [`SymbolicOrdering`]), reference-counted across CRAM poles.
#[derive(Clone, Debug)]
struct SymbolicLuPattern {
    /// Pivot row mapping: `p_row[k]` is the permuted matrix row chosen as pivot at step `k`.
    p_row: Vec<usize>,
    /// Lower factor `L` column pointers (`len == n + 1`).
    l_col_ptr: Vec<usize>,
    /// Lower factor `L` off-diagonal row indices.
    l_row_idx: Vec<usize>,
    /// Upper factor `U` column pointers (`len == n + 1`).
    u_col_ptr: Vec<usize>,
    /// Upper factor `U` strictly upper step indices (`s < k`).
    u_row_idx: Vec<usize>,
    /// Fill-reducing permutation `P_amd`.
    ordering: SymbolicOrdering,
}

/// Sparse complex LU factorization `P_piv * (P_amd * (h A - theta I) * P_amd^T) = L * U`
/// using Gilbert–Peierls left-looking DFS reachability and threshold partial pivoting.
#[derive(Clone, Debug)]
pub struct SparseComplexLu {
    /// Matrix dimension `n`.
    pub n: usize,
    /// Shared symbolic sparsity pattern, pivot sequence, and fill-reducing ordering.
    pattern: Arc<SymbolicLuPattern>,
    /// Lower factor `L` off-diagonal values aligned with `pattern.l_row_idx`.
    l_vals: Vec<C64>,
    /// Upper factor `U` strictly upper values aligned with `pattern.u_row_idx`.
    u_vals: Vec<C64>,
    /// Precomputed Smith reciprocal divisors for the diagonal pivots `U_{kk}`.
    u_diag_div: Vec<SmithDiv>,
}

/// Column-compressed complex matrix `P_amd * (h * A - theta * I) * P_amd^T` (unsorted columns).
struct CscMatrixC64 {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    vals: Vec<C64>,
}

// - functions section                                                                - //

/// Transposes canonical CSR `csr` into permuted, shifted CSC `P_amd * (h_scale * A - theta_shift * I) * P_amd^T`
/// via two-pass counting sort.
fn build_permuted_shifted_csc(
    csr: &CsrMatrixF64,
    h_scale: f64,
    theta_shift: C64,
    ordering: &SymbolicOrdering,
) -> Result<CscMatrixC64, DepletionError> {
    let n = u32_to_usize(csr.n_rows);
    let mut col_counts = vec![0_usize; n];
    for &idx_u32 in &csr.indices {
        let c_new = ordering.inv_perm[u32_to_usize(idx_u32)];
        col_counts[c_new] += 1;
    }
    let mut m_col_ptr = Vec::with_capacity(n + 1);
    let mut acc = 0_usize;
    for &cnt in &col_counts {
        m_col_ptr.push(acc);
        acc += cnt;
    }
    m_col_ptr.push(acc);

    let nnz = acc;
    let mut m_row_idx = vec![0_usize; nnz];
    let mut m_vals = vec![C64::ZERO; nnz];
    let mut write_pos = m_col_ptr[..n].to_vec();

    for r_old in 0..n {
        let r_new = ordering.inv_perm[r_old];
        let (start, end) = csr_row_range(&csr.indptr, r_old);
        for k in start..end {
            let c_old = u32_to_usize(csr.indices[k]);
            let c_new = ordering.inv_perm[c_old];
            let a_val = csr.values[k];
            if !a_val.is_finite() {
                return Err(DepletionError::InvalidInput(
                    "non-finite Bateman CSR matrix entry".to_string(),
                ));
            }
            // Subtracting complex pole `theta = re + i * im` shifts the diagonal imaginary part to `-im`.
            let val = if r_old == c_old {
                C64::new(h_scale * a_val - theta_shift.re, -theta_shift.im)
            } else {
                C64::from_real(h_scale * a_val)
            };
            if !val.is_finite() {
                return Err(DepletionError::InvalidInput(
                    "shifted Bateman entry overflowed".to_string(),
                ));
            }
            let pos = write_pos[c_new];
            m_row_idx[pos] = r_new;
            m_vals[pos] = val;
            write_pos[c_new] += 1;
        }
    }
    Ok(CscMatrixC64 {
        col_ptr: m_col_ptr,
        row_idx: m_row_idx,
        vals: m_vals,
    })
}

/// Reusable scratch buffers and growing CSC `L`/`U` builders for Gilbert–Peierls left-looking LU.
struct LuWork {
    p_row: Vec<usize>,
    /// Inverse pivot map: `pinv[matrix_row] = Some(step)` once chosen as pivot, else `None`.
    pinv: Vec<Option<usize>>,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_vals: Vec<C64>,
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
    u_vals: Vec<C64>,
    u_diag: Vec<C64>,
    /// Dense column accumulator cleared sparsely via `touched_rows` after each column.
    x: Vec<C64>,
    marked: Vec<bool>,
    /// Iterative DFS frames `(row, pivot_step, next_l_pos)` avoiding recursion on deep decay chains.
    dfs_stack: Vec<(usize, usize, usize)>,
    /// Post-order list of reachable pivoted `(row, step)` nodes (reversed for topological solve).
    xi_pivoted: Vec<(usize, usize)>,
    unpivoted_rows: Vec<usize>,
    /// All rows touched in `x` and `marked` during the current column step.
    touched_rows: Vec<usize>,
}

impl LuWork {
    /// Allocates `n`-sized work vectors and factor buffers reserved for `nnz` initial entries.
    fn new(n: usize, nnz: usize) -> Self {
        Self {
            p_row: vec![0_usize; n],
            pinv: vec![None; n],
            l_col_ptr: vec![0],
            l_row_idx: Vec::with_capacity(nnz),
            l_vals: Vec::with_capacity(nnz),
            u_col_ptr: vec![0],
            u_row_idx: Vec::with_capacity(nnz),
            u_vals: Vec::with_capacity(nnz),
            u_diag: vec![C64::ZERO; n],
            x: vec![C64::ZERO; n],
            marked: vec![false; n],
            dfs_stack: Vec::new(),
            xi_pivoted: Vec::new(),
            unpivoted_rows: Vec::new(),
            touched_rows: Vec::new(),
        }
    }

    /// Factors column `k` of `m` via iterative Gilbert–Peierls DFS reachability, reverse-postorder
    /// sparse triangular solve, threshold partial pivoting (`0.1 * max_abs`), and sparse reset.
    fn factor_column(
        &mut self,
        k: usize,
        m: &CscMatrixC64,
    ) -> Result<(), DepletionError> {
        self.xi_pivoted.clear();
        self.unpivoted_rows.clear();
        self.touched_rows.clear();

        for pos in m.col_ptr[k]..m.col_ptr[k + 1] {
            let row = m.row_idx[pos];
            self.x[row] = self.x[row] + m.vals[pos];
            if !self.marked[row] {
                self.marked[row] = true;
                self.touched_rows.push(row);
                if let Some(step) = self.pinv[row] {
                    // Iterative post-order DFS over the directed dependency graph of `L`: every
                    // pivoted node is appended to `xi_pivoted` after all of its descendants finish.
                    self.dfs_stack.push((row, step, self.l_col_ptr[step]));
                    while let Some((cur_row, cur_step, cur_pos)) = self.dfs_stack.pop() {
                        if cur_pos < self.l_col_ptr[cur_step + 1] {
                            self.dfs_stack.push((cur_row, cur_step, cur_pos + 1));
                            let child_row = self.l_row_idx[cur_pos];
                            if !self.marked[child_row] {
                                self.marked[child_row] = true;
                                self.touched_rows.push(child_row);
                                if let Some(child_step) = self.pinv[child_row] {
                                    self.dfs_stack.push((
                                        child_row,
                                        child_step,
                                        self.l_col_ptr[child_step],
                                    ));
                                } else {
                                    self.unpivoted_rows.push(child_row);
                                }
                            }
                        } else {
                            self.xi_pivoted.push((cur_row, cur_step));
                        }
                    }
                } else {
                    self.unpivoted_rows.push(row);
                }
            }
        }

        // Reverse post-order is a topological order of reachable columns: each pivot `step`
        // eliminates into all downstream rows before those rows are consumed as `x_s`.
        for &(piv_row, step) in self.xi_pivoted.iter().rev() {
            let x_s = self.x[piv_row];
            if !x_s.is_zero() {
                for l_pos in self.l_col_ptr[step]..self.l_col_ptr[step + 1] {
                    let target = self.l_row_idx[l_pos];
                    self.x[target] = self.x[target] - self.l_vals[l_pos] * x_s;
                }
                self.u_row_idx.push(step);
                self.u_vals.push(x_s);
            }
        }
        self.u_col_ptr.push(self.u_row_idx.len());

        let (mut max_abs, mut max_row) = (-1.0_f64, usize::MAX);
        for &r in &self.unpivoted_rows {
            let xr = self.x[r];
            if !xr.is_finite() {
                return Err(DepletionError::NonConverged(format!(
                    "non-finite candidate pivot in SparseComplexLu at step {k}"
                )));
            }
            // |re| + |im| >= hypot(re, im) always; skip hypot when the L1 upper bound cannot beat max_abs.
            if xr.re.abs() + xr.im.abs() > max_abs {
                let mag = xr.abs();
                if !mag.is_finite() {
                    return Err(DepletionError::NonConverged(format!(
                        "non-finite pivot magnitude in SparseComplexLu at step {k}"
                    )));
                }
                if mag > max_abs {
                    max_abs = mag;
                    max_row = r;
                }
            }
        }
        if max_row == usize::MAX || !max_abs.is_finite() || max_abs == 0.0 {
            return Err(DepletionError::NonConverged(format!(
                "zero or non-finite pivot in SparseComplexLu at step {k}"
            )));
        }
        // Prefer the natural diagonal `k` when within `0.1 * max_abs` to preserve `P_amd` fill
        // ordering while keeping `|L|` multipliers bounded by 10.
        let ipiv = if self.pinv[k].is_none()
            && self.marked[k]
            && self.x[k].abs() >= 0.1 * max_abs
        {
            k
        } else {
            max_row
        };

        let pivot = self.x[ipiv];
        if check_complex_pivot_f64(pivot.re, pivot.im, 0.0).is_err() {
            return Err(DepletionError::NonConverged(format!(
                "singular or non-finite pivot in SparseComplexLu at step {k}"
            )));
        }
        self.pinv[ipiv] = Some(k);
        self.p_row[k] = ipiv;
        self.u_diag[k] = pivot;
        let piv_div = SmithDiv::from_divisor(pivot);

        for &r in &self.unpivoted_rows {
            if r != ipiv {
                let val = piv_div.div_num(self.x[r]);
                if !val.is_finite() {
                    return Err(DepletionError::NonConverged(format!(
                        "overflow in L multiplier at step {k}"
                    )));
                }
                if !val.is_zero() {
                    self.l_row_idx.push(r);
                    self.l_vals.push(val);
                }
            }
        }
        self.l_col_ptr.push(self.l_row_idx.len());

        // Sparse reset keeps per-column cleanup proportional to column fill rather than `O(n)`.
        for &r in &self.touched_rows {
            self.x[r] = C64::ZERO;
            self.marked[r] = false;
        }
        Ok(())
    }
}

impl SparseComplexLu {
    /// Total stored nonzeros `nnz(L_off) + nnz(U_strict) + n`.
    #[must_use]
    pub fn nnz_lu(&self) -> usize {
        self.l_vals.len() + self.u_vals.len() + self.n
    }

    /// Factorizes `(h_scale * A - theta_shift * I)` under `ordering`.
    ///
    /// # Errors
    /// Returns [`DepletionError`] if dimensions, shifts, or CSR invariants fail validation, or a zero/non-finite pivot is encountered.
    pub fn factorize_shifted(
        csr: &CsrMatrixF64,
        h_scale: f64,
        theta_shift: C64,
        ordering: &SymbolicOrdering,
    ) -> Result<Self, DepletionError> {
        let n = u32_to_usize(csr.n_rows);
        if n >= u32_to_usize(u32::MAX) || u32_to_usize(csr.n_cols) != n {
            return Err(DepletionError::InvalidInput(
                "SparseComplexLu requires square matrix with n < u32::MAX".to_string(),
            ));
        }
        if !h_scale.is_finite() || !theta_shift.is_finite() {
            return Err(DepletionError::InvalidInput(
                "non-finite shift or scale in SparseComplexLu".to_string(),
            ));
        }
        if !validate_bateman_csr(n, &csr.indptr, &csr.indices)
            || csr.values.len() != csr.indices.len()
        {
            return Err(DepletionError::InvalidInput(
                "invalid canonical Bateman CSR in SparseComplexLu".to_string(),
            ));
        }
        if !ordering.is_valid_for(n) {
            return Err(DepletionError::InvalidInput(
                "SymbolicOrdering dimension mismatch in SparseComplexLu".to_string(),
            ));
        }
        if n == 0 {
            return Ok(Self {
                n: 0,
                pattern: Arc::new(SymbolicLuPattern {
                    p_row: Vec::new(),
                    l_col_ptr: vec![0],
                    l_row_idx: Vec::new(),
                    u_col_ptr: vec![0],
                    u_row_idx: Vec::new(),
                    ordering: ordering.clone(),
                }),
                l_vals: Vec::new(),
                u_vals: Vec::new(),
                u_diag_div: Vec::new(),
            });
        }

        let m = build_permuted_shifted_csc(csr, h_scale, theta_shift, ordering)?;
        let mut work = LuWork::new(n, m.vals.len());
        for k in 0..n {
            work.factor_column(k, &m)?;
        }
        let u_diag_div = work
            .u_diag
            .iter()
            .map(|&p| SmithDiv::from_divisor(p))
            .collect();

        Ok(Self {
            n,
            pattern: Arc::new(SymbolicLuPattern {
                p_row: work.p_row,
                l_col_ptr: work.l_col_ptr,
                l_row_idx: work.l_row_idx,
                u_col_ptr: work.u_col_ptr,
                u_row_idx: work.u_row_idx,
                ordering: ordering.clone(),
            }),
            l_vals: work.l_vals,
            u_vals: work.u_vals,
            u_diag_div,
        })
    }

    /// Numeric-only refactorization reusing the pivot sequence and `(L, U)` sparsity pattern of a
    /// template factor `template` (e.g. CRAM pole 1 reused for poles 2..8). Falls back transparently
    /// to full Gilbert–Peierls [`Self::factorize_shifted`] if any column encounters unexpected fill
    /// or fails the `0.1 * max_abs` threshold pivot test.
    ///
    /// # Errors
    /// Returns [`DepletionError`] on invalid inputs or singular pivots.
    #[allow(
        clippy::too_many_lines,
        reason = "guarded numeric-only symbolic reuse path with automatic Gilbert-Peierls fallback"
    )]
    pub fn factorize_shifted_with_template(
        csr: &CsrMatrixF64,
        h_scale: f64,
        theta_shift: C64,
        ordering: &SymbolicOrdering,
        template: &Self,
    ) -> Result<Self, DepletionError> {
        let n = u32_to_usize(csr.n_rows);
        let pat = &template.pattern;
        if n == 0 || n != template.n || pat.ordering != *ordering {
            return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
        }
        if n >= u32_to_usize(u32::MAX) || u32_to_usize(csr.n_cols) != n {
            return Err(DepletionError::InvalidInput(
                "SparseComplexLu requires square matrix with n < u32::MAX".to_string(),
            ));
        }
        if !h_scale.is_finite() || !theta_shift.is_finite() {
            return Err(DepletionError::InvalidInput(
                "non-finite shift or scale in SparseComplexLu".to_string(),
            ));
        }
        if !validate_bateman_csr(n, &csr.indptr, &csr.indices)
            || csr.values.len() != csr.indices.len()
        {
            return Err(DepletionError::InvalidInput(
                "invalid canonical Bateman CSR in SparseComplexLu".to_string(),
            ));
        }
        if !ordering.is_valid_for(n) {
            return Err(DepletionError::InvalidInput(
                "SymbolicOrdering dimension mismatch in SparseComplexLu".to_string(),
            ));
        }

        let m = build_permuted_shifted_csc(csr, h_scale, theta_shift, ordering)?;
        let mut l_vals = vec![C64::ZERO; template.l_vals.len()];
        let mut u_vals = vec![C64::ZERO; template.u_vals.len()];
        let mut u_diag_div = Vec::with_capacity(n);
        let mut x = vec![C64::ZERO; n];
        if pat.p_row.iter().any(|&row| row >= n) {
            return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
        }
        let mut in_u_or_l = vec![0_u32; n];
        let mut stamp = 0_u32;
        let mut touched = Vec::with_capacity(32);

        for k in 0..n {
            // Generation-counter stamping avoids an `O(n)` clear of `in_u_or_l` per column unless
            // the `u32` counter wraps around to 0.
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_u_or_l.fill(0);
                stamp = 1;
            }
            touched.clear();
            let u_start = pat.u_col_ptr[k];
            let u_end = pat.u_col_ptr[k + 1];
            let l_start = pat.l_col_ptr[k];
            let l_end = pat.l_col_ptr[k + 1];
            let ipiv = pat.p_row[k];

            // Mark template's expected nonzeros for column k.
            in_u_or_l[ipiv] = stamp;
            for &step in &pat.u_row_idx[u_start..u_end] {
                in_u_or_l[pat.p_row[step]] = stamp;
            }
            for &r in &pat.l_row_idx[l_start..l_end] {
                in_u_or_l[r] = stamp;
            }

            // Scatter column k of M into x and verify no unexpected nonzero outside template.
            let mut pattern_ok = true;
            for pos in m.col_ptr[k]..m.col_ptr[k + 1] {
                let row = m.row_idx[pos];
                if in_u_or_l[row] != stamp {
                    pattern_ok = false;
                    break;
                }
                x[row] = x[row] + m.vals[pos];
                touched.push(row);
            }
            if !pattern_ok {
                return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
            }

            // Triangular solve in template's recorded topological order (u_row_idx[u_start..u_end]).
            for (&step, u_slot) in pat.u_row_idx[u_start..u_end]
                .iter()
                .zip(&mut u_vals[u_start..u_end])
            {
                let piv_row = pat.p_row[step];
                let x_s = x[piv_row];
                *u_slot = x_s;
                if !x_s.is_zero() {
                    let ls = pat.l_col_ptr[step];
                    let le = pat.l_col_ptr[step + 1];
                    for (&target, &l_val) in
                        pat.l_row_idx[ls..le].iter().zip(&l_vals[ls..le])
                    {
                        if in_u_or_l[target] != stamp {
                            pattern_ok = false;
                            break;
                        }
                        x[target] = x[target] - l_val * x_s;
                        touched.push(target);
                    }
                    if !pattern_ok {
                        break;
                    }
                }
            }
            if !pattern_ok {
                return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
            }

            // Guarded pivot check: confirm template pivot satisfies `C39` non-singularity
            // and `>= 0.1 * max_abs` over unpivoted rows.
            let pivot = x[ipiv];
            let Ok(piv_abs) = check_complex_pivot_f64(pivot.re, pivot.im, 0.0) else {
                return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
            };
            let mut max_abs = piv_abs;
            for &r in &pat.l_row_idx[l_start..l_end] {
                let xr = x[r];
                if !xr.is_finite() {
                    return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
                }
                if xr.re.abs() + xr.im.abs() > max_abs {
                    let mag = xr.abs();
                    if !mag.is_finite() {
                        return Self::factorize_shifted(
                            csr,
                            h_scale,
                            theta_shift,
                            ordering,
                        );
                    }
                    if mag > max_abs {
                        max_abs = mag;
                    }
                }
            }
            if !max_abs.is_finite() || piv_abs < 0.1 * max_abs {
                return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
            }

            let piv_div = SmithDiv::from_divisor(pivot);
            u_diag_div.push(piv_div);
            for (&r, l_slot) in pat.l_row_idx[l_start..l_end]
                .iter()
                .zip(&mut l_vals[l_start..l_end])
            {
                let val = piv_div.div_num(x[r]);
                if !val.is_finite() {
                    return Self::factorize_shifted(csr, h_scale, theta_shift, ordering);
                }
                *l_slot = val;
            }

            // Clear dense scratch x on all touched rows.
            x[ipiv] = C64::ZERO;
            for &step in &pat.u_row_idx[u_start..u_end] {
                x[pat.p_row[step]] = C64::ZERO;
            }
            for &r in &pat.l_row_idx[l_start..l_end] {
                x[r] = C64::ZERO;
            }
            for &r in &touched {
                x[r] = C64::ZERO;
            }
        }

        Ok(Self {
            n,
            pattern: Arc::clone(&template.pattern),
            l_vals,
            u_vals,
            u_diag_div,
        })
    }

    /// Solves `(h_scale * A - theta_shift * I) * out = rhs` using the cached LU factors and scratch
    /// buffers `w` and `y` (`len == n`), avoiding per-substep heap allocations.
    pub fn solve_real_rhs_with_work(
        &self,
        rhs: &[f64],
        out: &mut [C64],
        w: &mut [C64],
        y: &mut [C64],
    ) {
        let n = self.n;
        let pat = &self.pattern;
        debug_assert_eq!(rhs.len(), n);
        debug_assert_eq!(out.len(), n);
        debug_assert_eq!(w.len(), n);
        debug_assert_eq!(y.len(), n);

        // Permute RHS into P_amd * rhs
        for new_i in 0..n {
            w[new_i] = C64::from_real(rhs[pat.ordering.perm[new_i]]);
        }

        // Forward substitution L * y = P_piv * w
        for k in 0..n {
            let y_k = w[pat.p_row[k]];
            y[k] = y_k;
            if !y_k.is_zero() {
                for l_pos in pat.l_col_ptr[k]..pat.l_col_ptr[k + 1] {
                    let r = pat.l_row_idx[l_pos];
                    w[r] = w[r] - self.l_vals[l_pos] * y_k;
                }
            }
        }

        // Backward substitution U * z = y (stored in w[0..n]) using precomputed Smith divisors.
        for k in (0..n).rev() {
            let z_k = self.u_diag_div[k].div_num(y[k]);
            w[k] = z_k;
            if !z_k.is_zero() {
                for u_pos in pat.u_col_ptr[k]..pat.u_col_ptr[k + 1] {
                    let s = pat.u_row_idx[u_pos];
                    y[s] = y[s] - self.u_vals[u_pos] * z_k;
                }
            }
        }

        // Unpermute out = P_amd^T * z
        for new_i in 0..n {
            out[pat.ordering.perm[new_i]] = w[new_i];
        }
    }

    /// Convenience wrapper allocating scratch buffers once and solving `(h A - theta I) * out = rhs`.
    pub fn solve_real_rhs(&self, rhs: &[f64], out: &mut [C64]) {
        let mut w = vec![C64::ZERO; self.n];
        let mut y = vec![C64::ZERO; self.n];
        self.solve_real_rhs_with_work(rhs, out, &mut w, &mut y);
    }
}
