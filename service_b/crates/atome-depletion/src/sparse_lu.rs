//! Fill-reducing Minimum Degree (`SymbolicOrdering`) and Gilbert–Peierls sparse complex LU.
//!
//! `SymbolicOrdering` is computed once from the symmetrized sparsity graph `A + A^T`
//! and reused across all CRAM poles, internal substeps, and burnup zones (`ATOME-SPEC-02` Sec. 4.2).
//! `SparseComplexLu` factors `P (h A - theta I) P^T` once per pole `k` and reuses cached
//! `(L_k, U_k)` across all `M_sub` CRAM substeps.

use std::collections::BTreeSet;

use atome_data::{CsrMatrixF64, SolverErr};
use atome_kernel::bateman::validate_bateman_csr;
use atome_kernel::csr::csr_row_range;

use crate::c64::C64;

/// Fill-reducing symmetric permutation `P` for sparse LU (`new_idx -> old_idx`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolicOrdering {
    pub n: usize,
    /// `perm[new] = old`.
    pub perm: Vec<usize>,
    /// `inv_perm[old] = new`.
    pub inv_perm: Vec<usize>,
}

impl SymbolicOrdering {
    /// Identity permutation `0..n`.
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
    pub fn compute_min_degree(
        n_nuc: usize,
        indptr: &[u32],
        indices: &[u32],
    ) -> Result<Self, SolverErr> {
        if n_nuc >= u32::MAX as usize {
            return Err(SolverErr::InvalidInput(
                "n_nuc >= u32::MAX in SymbolicOrdering::compute_min_degree".to_string(),
            ));
        }
        if !validate_bateman_csr(n_nuc, indptr, indices) {
            return Err(SolverErr::InvalidInput(
                "invalid canonical Bateman CSR in SymbolicOrdering::compute_min_degree".to_string(),
            ));
        }
        if n_nuc <= 2 {
            return Ok(Self::identity(n_nuc));
        }

        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_nuc];
        for r in 0..n_nuc {
            let (start, end) = csr_row_range(indptr, r);
            for &col in &indices[start..end] {
                let c = col as usize;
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
                for &v in &nbrs {
                    deg[v] = adj[v].len().saturating_add(nbrs.len() - 1);
                }
            }
        }

        let mut inv_perm = vec![0_usize; n_nuc];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }
        Ok(Self {
            n: n_nuc,
            perm,
            inv_perm,
        })
    }

    pub fn is_valid_for(&self, n: usize) -> bool {
        self.n == n && self.perm.len() == n && self.inv_perm.len() == n
    }
}

/// Sparse complex LU factorization `P_piv * (P_amd * (h A - theta I) * P_amd^T) = L * U`
/// using Gilbert–Peierls left-looking DFS reachability and threshold partial pivoting.
#[derive(Clone, Debug)]
pub struct SparseComplexLu {
    pub n: usize,
    /// Pivot row mapping: `p_row[k]` is the permuted matrix row chosen as pivot at step `k`.
    p_row: Vec<usize>,
    /// Lower factor `L` stored by columns (`k = 0..n`): unit diagonal at `p_row[k]` is implicit,
    /// off-diagonal entries record `(matrix_row, l_val)` with `pinv[matrix_row] > k`.
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_vals: Vec<C64>,
    /// Upper factor `U` stored by columns (`k = 0..n`): strictly upper `(step_s, u_val)` with `s < k`,
    /// plus explicit diagonal pivot `u_diag[k] = U_{kk}`.
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
    u_vals: Vec<C64>,
    u_diag: Vec<C64>,
    ordering: SymbolicOrdering,
}

impl SparseComplexLu {
    /// Total stored nonzeros `nnz(L_off) + nnz(U_strict) + n`.
    pub fn nnz_lu(&self) -> usize {
        self.l_vals.len() + self.u_vals.len() + self.n
    }

    /// Factorizes `(h_scale * A - theta_shift * I)` under `ordering`.
    pub fn factorize_shifted(
        csr: &CsrMatrixF64,
        h_scale: f64,
        theta_shift: C64,
        ordering: &SymbolicOrdering,
    ) -> Result<Self, SolverErr> {
        let n = csr.n_rows as usize;
        if n >= u32::MAX as usize || csr.n_cols as usize != n {
            return Err(SolverErr::InvalidInput(
                "SparseComplexLu requires square matrix with n < u32::MAX".to_string(),
            ));
        }
        if !h_scale.is_finite() || !theta_shift.is_finite() {
            return Err(SolverErr::InvalidInput(
                "non-finite shift or scale in SparseComplexLu".to_string(),
            ));
        }
        if !validate_bateman_csr(n, &csr.indptr, &csr.indices)
            || csr.values.len() != csr.indices.len()
        {
            return Err(SolverErr::InvalidInput(
                "invalid canonical Bateman CSR in SparseComplexLu".to_string(),
            ));
        }
        if !ordering.is_valid_for(n) {
            return Err(SolverErr::InvalidInput(
                "SymbolicOrdering dimension mismatch in SparseComplexLu".to_string(),
            ));
        }
        if n == 0 {
            return Ok(Self {
                n: 0,
                p_row: Vec::new(),
                l_col_ptr: vec![0],
                l_row_idx: Vec::new(),
                l_vals: Vec::new(),
                u_col_ptr: vec![0],
                u_row_idx: Vec::new(),
                u_vals: Vec::new(),
                u_diag: Vec::new(),
                ordering: ordering.clone(),
            });
        }

        // Convert P_amd * (h A - theta I) * P_amd^T into CSC format.
        let mut col_counts = vec![0_usize; n];
        for k in 0..csr.indices.len() {
            let c_new = ordering.inv_perm[csr.indices[k] as usize];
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
                let c_old = csr.indices[k] as usize;
                let c_new = ordering.inv_perm[c_old];
                let a_val = csr.values[k];
                if !a_val.is_finite() {
                    return Err(SolverErr::InvalidInput(
                        "non-finite Bateman CSR matrix entry".to_string(),
                    ));
                }
                let val = if r_old == c_old {
                    C64::new(h_scale * a_val - theta_shift.re, -theta_shift.im)
                } else {
                    C64::from_real(h_scale * a_val)
                };
                if !val.is_finite() {
                    return Err(SolverErr::InvalidInput(
                        "shifted Bateman entry overflowed".to_string(),
                    ));
                }
                let pos = write_pos[c_new];
                m_row_idx[pos] = r_new;
                m_vals[pos] = val;
                write_pos[c_new] += 1;
            }
        }

        let mut p_row = vec![0_usize; n];
        let mut pinv: Vec<Option<usize>> = vec![None; n];
        let mut l_col_ptr: Vec<usize> = Vec::with_capacity(n + 1);
        let mut l_row_idx: Vec<usize> = Vec::with_capacity(nnz);
        let mut l_vals: Vec<C64> = Vec::with_capacity(nnz);
        let mut u_col_ptr: Vec<usize> = Vec::with_capacity(n + 1);
        let mut u_row_idx: Vec<usize> = Vec::with_capacity(nnz);
        let mut u_vals: Vec<C64> = Vec::with_capacity(nnz);
        let mut u_diag = vec![C64::ZERO; n];

        l_col_ptr.push(0);
        u_col_ptr.push(0);

        // Workspaces reused across all n columns (Gilbert–Peierls O(flops) sparse reach).
        let mut x = vec![C64::ZERO; n];
        let mut marked = vec![false; n];
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut xi_pivoted: Vec<usize> = Vec::new();
        let mut unpivoted_rows: Vec<usize> = Vec::new();
        let mut touched_rows: Vec<usize> = Vec::new();

        for k in 0..n {
            xi_pivoted.clear();
            unpivoted_rows.clear();
            touched_rows.clear();

            // 1. Reachability DFS in L's active columns for entries in M[:, k].
            for pos in m_col_ptr[k]..m_col_ptr[k + 1] {
                let row = m_row_idx[pos];
                x[row] = x[row] + m_vals[pos];
                if !marked[row] {
                    marked[row] = true;
                    touched_rows.push(row);
                    if let Some(step) = pinv[row] {
                        dfs_stack.push((row, l_col_ptr[step]));
                        while let Some((cur_row, cur_pos)) = dfs_stack.pop() {
                            let cur_step = pinv[cur_row].expect("pivoted step");
                            let col_end = l_col_ptr[cur_step + 1];
                            if cur_pos < col_end {
                                dfs_stack.push((cur_row, cur_pos + 1));
                                let child_row = l_row_idx[cur_pos];
                                if !marked[child_row] {
                                    marked[child_row] = true;
                                    touched_rows.push(child_row);
                                    if let Some(child_step) = pinv[child_row] {
                                        dfs_stack.push((child_row, l_col_ptr[child_step]));
                                    } else {
                                        unpivoted_rows.push(child_row);
                                    }
                                }
                            } else {
                                xi_pivoted.push(cur_row);
                            }
                        }
                    } else {
                        unpivoted_rows.push(row);
                    }
                }
            }

            // 2. Left-looking triangular solve over pivoted reachable nodes in topological order.
            for &piv_row in xi_pivoted.iter().rev() {
                let step = pinv[piv_row].expect("pivoted row");
                let x_s = x[piv_row];
                if !x_s.is_zero() {
                    for l_pos in l_col_ptr[step]..l_col_ptr[step + 1] {
                        let target = l_row_idx[l_pos];
                        x[target] = x[target] - l_vals[l_pos] * x_s;
                    }
                    u_row_idx.push(step);
                    u_vals.push(x_s);
                }
            }
            u_col_ptr.push(u_row_idx.len());

            // 3. Threshold partial pivoting among untouched rows (`thresh = 0.1` prefers AMD diagonal).
            let mut max_abs = -1.0_f64;
            let mut max_row = usize::MAX;
            for &r in &unpivoted_rows {
                let mag = x[r].abs();
                if mag > max_abs {
                    max_abs = mag;
                    max_row = r;
                }
            }
            if max_row == usize::MAX || !max_abs.is_finite() || max_abs == 0.0 {
                return Err(SolverErr::NonConverged(format!(
                    "zero or non-finite pivot in SparseComplexLu at step {k}"
                )));
            }
            let ipiv = if pinv[k].is_none() && marked[k] && x[k].abs() >= 0.1 * max_abs {
                k
            } else {
                max_row
            };

            let pivot = x[ipiv];
            if !pivot.is_finite() || pivot.is_zero() {
                return Err(SolverErr::NonConverged(format!(
                    "singular pivot in SparseComplexLu at step {k}"
                )));
            }

            pinv[ipiv] = Some(k);
            p_row[k] = ipiv;
            u_diag[k] = pivot;

            // 4. Write strictly lower multipliers to column k of L.
            for &r in &unpivoted_rows {
                if r != ipiv {
                    let val = x[r] / pivot;
                    if !val.is_finite() {
                        return Err(SolverErr::NonConverged(format!(
                            "overflow in L multiplier at step {k}"
                        )));
                    }
                    if !val.is_zero() {
                        l_row_idx.push(r);
                        l_vals.push(val);
                    }
                }
            }
            l_col_ptr.push(l_row_idx.len());

            // 5. O(nnz_col) clean reset of touched workspace slots.
            for &r in &touched_rows {
                x[r] = C64::ZERO;
                marked[r] = false;
            }
        }

        Ok(Self {
            n,
            p_row,
            l_col_ptr,
            l_row_idx,
            l_vals,
            u_col_ptr,
            u_row_idx,
            u_vals,
            u_diag,
            ordering: ordering.clone(),
        })
    }

    /// Solves `(h_scale * A - theta_shift * I) * out = rhs` using the cached LU factors and `work`
    /// (`work.len() == n`), avoiding per-substep heap allocations.
    pub fn solve_real_rhs_with_work(
        &self,
        rhs: &[f64],
        out: &mut [C64],
        w: &mut [C64],
        y: &mut [C64],
    ) {
        let n = self.n;
        debug_assert_eq!(rhs.len(), n);
        debug_assert_eq!(out.len(), n);
        debug_assert_eq!(w.len(), n);
        debug_assert_eq!(y.len(), n);

        // Permute RHS into P_amd * rhs
        for new_i in 0..n {
            w[new_i] = C64::from_real(rhs[self.ordering.perm[new_i]]);
        }

        // Forward substitution L * y = P_piv * w
        for k in 0..n {
            let y_k = w[self.p_row[k]];
            y[k] = y_k;
            if !y_k.is_zero() {
                for l_pos in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    let r = self.l_row_idx[l_pos];
                    w[r] = w[r] - self.l_vals[l_pos] * y_k;
                }
            }
        }

        // Backward substitution U * z = y (stored in w[0..n])
        for k in (0..n).rev() {
            let z_k = y[k] / self.u_diag[k];
            w[k] = z_k;
            if !z_k.is_zero() {
                for u_pos in self.u_col_ptr[k]..self.u_col_ptr[k + 1] {
                    let s = self.u_row_idx[u_pos];
                    y[s] = y[s] - self.u_vals[u_pos] * z_k;
                }
            }
        }

        // Unpermute out = P_amd^T * z
        for new_i in 0..n {
            out[self.ordering.perm[new_i]] = w[new_i];
        }
    }

    /// Convenience wrapper allocating scratch buffers once and solving `(h A - theta I) * out = rhs`.
    pub fn solve_real_rhs(&self, rhs: &[f64], out: &mut [C64]) {
        let mut w = vec![C64::ZERO; self.n];
        let mut y = vec![C64::ZERO; self.n];
        self.solve_real_rhs_with_work(rhs, out, &mut w, &mut y);
    }
}
