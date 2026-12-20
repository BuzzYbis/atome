// SPDX-License-Identifier: MIT

//! Exact envelope (variable-band) 2x2 block Cholesky factorization `P A P^T = L L^T` for small,
//! low-bandwidth SPD `SP3` within-group operators.
//!
//! On structured `RZ` meshes of a few thousand cells, a reverse Cuthill-McKee ordering keeps the
//! envelope narrow (`~min(n_r, n_z)` blocks per row), so one exact factorization per assembly is
//! cheaper than tens of `IC(0)`-preconditioned PCG iterations in every one of the ~20-30 inner
//! solves issued per assembly by the Wielandt/FGMRES eigensolver. PCG then converges in a single
//! iteration (plus its exact residual check), turning the latency-bound `IC(0)` sweeps into
//! contiguous, vectorizable dense dot products and `axpy` updates.

use crate::NeutronicsError;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use atome_data::Bsr2x2MatrixF64;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::csr::csr_row_range;
use atome_kernel::perm::invert_permutation;
use atome_kernel::prefix::envelope_row_ptr;

use crate::krylov::{cholesky_2x2_spd, mat2_mul_transpose};

// - constants section                                                                - //

/// Largest mesh (cells) for which the exact envelope factor is attempted.
pub(crate) const ENVELOPE_MAX_CELLS: usize = 16_384;
/// Largest admissible mean envelope width (2x2 blocks per row) after reordering.
pub(crate) const ENVELOPE_MAX_MEAN_WIDTH: usize = 64;
/// Envelope size (2x2 blocks) above which the factorization is row-pipelined across threads.
const PARALLEL_FACTOR_MIN_ENV: usize = 120_000;

// - functions section                                                                - //

/// Worker threads for one pipelined factorization: `available_parallelism / 4` clamped to
/// `[1, 4]` (2 on an 8-core Apple M2, so the two energy groups factored concurrently fill the
/// four performance cores).
fn envelope_factor_threads(env: usize) -> usize {
    if env < PARALLEL_FACTOR_MIN_ENV {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get() / 4)
        .clamp(1, 4)
}

// - types section                                                                    - //

/// Factored strict-lower envelope blocks and diagonal inverses.
type FactorParts = (Vec<[f64; 4]>, Vec<[f64; 4]>);

/// Rows (index, mutable envelope segment) dealt to one pipelined factorization worker.
type RowWork<'a> = Vec<(usize, &'a mut [[f64; 4]])>;

// - structures section                                                               - //

/// Permuted envelope layout shared by the factorization workers.
struct EnvelopeLayout<'m> {
    mat: &'m Bsr2x2MatrixF64,
    perm: &'m [usize],
    inv: &'m [usize],
    first: &'m [usize],
}

// - traits section                                                                   - //

/// Deterministic IEEE-754 arithmetic lane abstraction (`toward-m10.md` §3.4.1).
///
/// Used to express straight-line 2x2 block kernels once for both production `f64` execution
/// (where LLVM on Apple M2 auto-vectorizes `factor_envelope_serial` and `forward` to NEON
/// `fmul.2d`/`fadd.2d`) and exact-interning symbolic `Term` DAG equivalence proofs in tests.
trait Lane: Copy {
    // required functions
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
}

impl Lane for f64 {
    // required functions
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
}

// - functions section                                                                - //

/// Generic 2-row step of `p += a * b^T` where each `L` carries one column across the block's rows.
#[inline]
fn accumulate_lt_step_rows<L: Lane>(
    p_col0: &mut L,
    p_col1: &mut L,
    a_col0: L,
    a_col1: L,
    b: [L; 4],
) {
    *p_col0 = p_col0.add(a_col0.mul(b[0]).add(a_col1.mul(b[1])));
    *p_col1 = p_col1.add(a_col0.mul(b[2]).add(a_col1.mul(b[3])));
}

/// Generic 2-row step of `L_ij = (A_ij - p) * L_jj^{-T}`.
#[inline]
fn finish_block_rows<L: Lane>(
    a_col0: L,
    a_col1: L,
    p_col0: L,
    p_col1: L,
    dinv: [L; 4],
) -> (L, L) {
    let s0 = a_col0.sub(p_col0);
    let s1 = a_col1.sub(p_col1);
    (
        s0.mul(dinv[0]).add(s1.mul(dinv[1])),
        s0.mul(dinv[2]).add(s1.mul(dinv[3])),
    )
}

/// `p += sum_t a_t b_t^T` over paired 2x2 blocks (ascending order).
#[inline]
fn accumulate_lt(p: &mut [f64; 4], a_s: &[[f64; 4]], b_s: &[[f64; 4]]) {
    for (a, b) in a_s.iter().zip(b_s.iter()) {
        let mut r0_c0 = p[0];
        let mut r0_c1 = p[1];
        accumulate_lt_step_rows(&mut r0_c0, &mut r0_c1, a[0], a[1], *b);
        p[0] = r0_c0;
        p[1] = r0_c1;

        let mut r1_c0 = p[2];
        let mut r1_c1 = p[3];
        accumulate_lt_step_rows(&mut r1_c0, &mut r1_c1, a[2], a[3], *b);
        p[2] = r1_c0;
        p[3] = r1_c1;
    }
}

/// `L_ij = (A_ij - p) L_jj^{-T}`.
#[inline]
fn finish_block(a_ij: [f64; 4], p: [f64; 4], dinv_j: [f64; 4]) -> [f64; 4] {
    let (l00, l01) = finish_block_rows(a_ij[0], a_ij[1], p[0], p[1], dinv_j);
    let (l10, l11) = finish_block_rows(a_ij[2], a_ij[3], p[2], p[3], dinv_j);
    [l00, l01, l10, l11]
}

/// Factors permuted row `i` into `cur` (strict-lower envelope blocks `L_ik`, zero-initialized) and
/// returns `L_ii^{-1}`. `row_of(j)` yields the finished row `j` and `L_jj^{-1}`. Returns `None` on a
/// missing diagonal, a non-SPD pivot, or an aborted dependency.
#[inline]
fn factor_envelope_row<'r>(
    lay: &EnvelopeLayout<'_>,
    i: usize,
    cur: &mut [[f64; 4]],
    mut row_of: impl FnMut(usize) -> Option<(&'r [[f64; 4]], [f64; 4])>,
) -> Option<[f64; 4]> {
    let fi = lay.first[i];
    let mut a_ii = None;
    let (s, e) = csr_row_range(&lay.mat.indptr, lay.perm[i]);
    for (&c, &blk) in lay.mat.indices[s..e]
        .iter()
        .zip(lay.mat.blocks[s..e].iter())
    {
        let j = lay.inv[u32_to_usize(c)];
        if j == i {
            a_ii = Some(blk);
        } else if j < i {
            cur[j - fi] = blk;
        }
    }
    let a_ii = a_ii?;

    let mut jj = 0;
    // Two columns at a time: `L_ij` and `L_i,j+1` share the loads of row `i`'s segment. Each
    // accumulator still sums its terms in ascending `k`, so the factor is bitwise identical.
    while jj + 1 < cur.len() {
        let j = fi + jj;
        let (row_j, dinv_j) = row_of(j)?;
        let (row_j1, dinv_j1) = row_of(j + 1)?;
        let (fj, fj1) = (lay.first[j], lay.first[j + 1]);
        let (k0, k01) = (fi.max(fj), fi.max(fj1));
        // Column `j` sums `k in [k0, j)`; column `j + 1` sums `k in [k01, j)` plus `k = j` when
        // row `j + 1` reaches column `j` (`fj1 <= j`). Shared range: `[ks, j)`.
        let ks = k0.max(k01).min(j);
        let (seg_i, rest) = cur.split_at_mut(jj);
        let mut p = [0.0_f64; 4];
        let mut q = [0.0_f64; 4];
        if k0 < ks {
            accumulate_lt(&mut p, &seg_i[k0 - fi..ks - fi], &row_j[k0 - fj..ks - fj]);
        }
        if k01 < ks {
            accumulate_lt(
                &mut q,
                &seg_i[k01 - fi..ks - fi],
                &row_j1[k01 - fj1..ks - fj1],
            );
        }
        if ks < j {
            let (a_s, b_s, c_s) = (
                &seg_i[ks - fi..],
                &row_j[ks - fj..j - fj],
                &row_j1[ks - fj1..j - fj1],
            );
            for ((a, b), c) in a_s.iter().zip(b_s.iter()).zip(c_s.iter()) {
                p[0] += a[0] * b[0] + a[1] * b[1];
                p[1] += a[0] * b[2] + a[1] * b[3];
                p[2] += a[2] * b[0] + a[3] * b[1];
                p[3] += a[2] * b[2] + a[3] * b[3];
                q[0] += a[0] * c[0] + a[1] * c[1];
                q[1] += a[0] * c[2] + a[1] * c[3];
                q[2] += a[2] * c[0] + a[3] * c[1];
                q[3] += a[2] * c[2] + a[3] * c[3];
            }
        }
        let l_ij = finish_block(rest[0], p, dinv_j);
        rest[0] = l_ij;
        // Remaining `k = j` term of column `j + 1` uses the block just computed.
        if fj1 <= j {
            accumulate_lt(&mut q, &[l_ij], &row_j1[j - fj1..=j - fj1]);
        }
        rest[1] = finish_block(rest[1], q, dinv_j1);
        jj += 2;
    }
    if jj < cur.len() {
        let j = fi + jj;
        let (row_j, dinv_j) = row_of(j)?;
        let fj = lay.first[j];
        let k0 = fi.max(fj);
        let (seg_i, rest) = cur.split_at_mut(jj);
        let mut p = [0.0_f64; 4];
        accumulate_lt(&mut p, &seg_i[k0 - fi..], &row_j[k0 - fj..]);
        rest[0] = finish_block(rest[0], p, dinv_j);
    }

    let mut d = a_ii;
    for l in cur.iter() {
        let llt = mat2_mul_transpose(*l, *l);
        d[0] -= llt[0];
        d[1] -= llt[1];
        d[2] -= llt[2];
        d[3] -= llt[3];
    }
    cholesky_2x2_spd(d).map(|(_, l_inv)| l_inv)
}

/// Sequential row-by-row envelope factorization.
fn factor_envelope_serial(
    lay: &EnvelopeLayout<'_>,
    row_ptr: &[usize],
) -> Option<FactorParts> {
    let nc = lay.first.len();
    let mut blocks = vec![[0.0_f64; 4]; row_ptr[nc]];
    let mut diag_inv = vec![[0.0_f64; 4]; nc];
    for i in 0..nc {
        let (prev, cur_tail) = blocks.split_at_mut(row_ptr[i]);
        let cur = &mut cur_tail[..row_ptr[i + 1] - row_ptr[i]];
        let prev: &[[f64; 4]] = prev;
        let dinv: &[[f64; 4]] = &diag_inv;
        let li = factor_envelope_row(lay, i, cur, |j| {
            Some((&prev[row_ptr[j]..row_ptr[j + 1]], dinv[j]))
        })?;
        diag_inv[i] = li;
    }
    Some((blocks, diag_inv))
}

/// Spins until row `j` and its diagonal inverse are published (or a peer aborts).
fn wait_published<'b>(
    rows: &[OnceLock<&'b [[f64; 4]]>],
    diag: &[OnceLock<[f64; 4]>],
    failed: &AtomicBool,
    j: usize,
) -> Option<(&'b [[f64; 4]], [f64; 4])> {
    let mut spins = 0_u32;
    loop {
        if let Some(&r) = rows[j].get() {
            // The diagonal is published before the row, so it is visible here.
            return diag[j].get().map(|d| (r, *d));
        }
        if failed.load(Ordering::Acquire) {
            return None;
        }
        if spins < 2048 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Row-pipelined envelope factorization on `threads` scoped OS threads: rows are dealt
/// round-robin, each worker computes its row while earlier rows finish, and waits only for the
/// last few in-flight rows (critical path ~`2w` of the `~w^2/2` block products per row). Every
/// row performs exactly the serial arithmetic, so the factor is bitwise identical.
fn factor_envelope_parallel(
    lay: &EnvelopeLayout<'_>,
    row_ptr: &[usize],
    threads: usize,
) -> Option<FactorParts> {
    let nc = lay.first.len();
    let mut blocks = vec![[0.0_f64; 4]; row_ptr[nc]];
    let diag_pub: Vec<OnceLock<[f64; 4]>> = (0..nc).map(|_| OnceLock::new()).collect();
    let failed = AtomicBool::new(false);
    {
        let rows_pub: Vec<OnceLock<&[[f64; 4]]>> =
            (0..nc).map(|_| OnceLock::new()).collect();
        let mut work: Vec<RowWork<'_>> = (0..threads)
            .map(|_| Vec::with_capacity(nc / threads + 1))
            .collect();
        let mut rest: &mut [[f64; 4]] = &mut blocks;
        for i in 0..nc {
            let (row, tail) =
                std::mem::take(&mut rest).split_at_mut(row_ptr[i + 1] - row_ptr[i]);
            work[i % threads].push((i, row));
            rest = tail;
        }
        std::thread::scope(|sc| {
            for list in work {
                let (rows_pub, diag_pub, failed) = (&rows_pub, &diag_pub, &failed);
                sc.spawn(move || {
                    for (i, row) in list {
                        let res = factor_envelope_row(lay, i, row, |j| {
                            wait_published(rows_pub, diag_pub, failed, j)
                        });
                        let Some(li) = res else {
                            failed.store(true, Ordering::Release);
                            return;
                        };
                        let _ = diag_pub[i].set(li);
                        let shared: &[[f64; 4]] = row;
                        let _ = rows_pub[i].set(shared);
                    }
                });
            }
        });
    }
    if failed.load(Ordering::Acquire) {
        return None;
    }
    let diag_inv = diag_pub
        .into_iter()
        .map(OnceLock::into_inner)
        .collect::<Option<Vec<_>>>()?;
    Some((blocks, diag_inv))
}

// - structures section                                                               - //

/// Exact 2x2 block envelope Cholesky factor `P A P^T = L L^T` (row-oriented skyline storage).
///
/// Structural invariants are machine-checked at construction: `perm` is a bijection (Creusot
/// `C15`) and `(first, row_ptr)` is a valid envelope layout (Creusot `C16`).
#[derive(Clone, Debug)]
pub struct BlockEnvelopeCholesky {
    nc: usize,
    /// `perm[new] = old` cell index.
    perm: Vec<u32>,
    /// First stored column (in permuted numbering) of each permuted row.
    first: Vec<u32>,
    /// Offset of row `i`'s strict-lower envelope segment inside `blocks` (`len == nc + 1`).
    row_ptr: Vec<usize>,
    /// Strict-lower envelope blocks `L_ik`, `k in first[i]..i`, row-major `[l00, l01, l10, l11]`.
    blocks: Vec<[f64; 4]>,
    /// Lower-triangular inverse diagonal factors `L_ii^{-1} = [il00, 0, il10, il11]`.
    diag_inv: Vec<[f64; 4]>,
}

// - functions section                                                                - //

/// Symmetric cell adjacency of a structurally symmetric BSR pattern (diagonal excluded).
fn neighbor_degrees(nc: usize, indptr: &[u32], indices: &[u32]) -> Vec<usize> {
    (0..nc)
        .map(|i| {
            let (s, e) = csr_row_range(indptr, i);
            indices[s..e]
                .iter()
                .filter(|&&c| u32_to_usize(c) != i)
                .count()
        })
        .collect()
}

/// Breadth-first level structure rooted at `root`, restricted to its connected component.
/// Returns `(last_level_nodes, eccentricity)`.
fn bfs_last_level(
    root: usize,
    indptr: &[u32],
    indices: &[u32],
    stamp: &mut [u32],
    tag: u32,
) -> (Vec<usize>, usize) {
    let mut level_nodes = vec![root];
    stamp[root] = tag;
    let mut depth = 0usize;
    loop {
        let mut next = Vec::new();
        for &v in &level_nodes {
            let (s, e) = csr_row_range(indptr, v);
            for &c in &indices[s..e] {
                let w = u32_to_usize(c);
                if stamp[w] != tag {
                    stamp[w] = tag;
                    next.push(w);
                }
            }
        }
        if next.is_empty() {
            return (level_nodes, depth);
        }
        level_nodes = next;
        depth += 1;
    }
}

/// Reverse Cuthill-McKee ordering (`perm[new] = old`) with George-Liu pseudo-peripheral roots.
fn reverse_cuthill_mckee(nc: usize, indptr: &[u32], indices: &[u32]) -> Vec<usize> {
    let degree = neighbor_degrees(nc, indptr, indices);
    let mut placed = vec![false; nc];
    let mut stamp = vec![0_u32; nc];
    let mut tag = 0_u32;
    let mut order = Vec::with_capacity(nc);
    let mut by_degree: Vec<usize> = (0..nc).collect();
    by_degree.sort_by_key(|&v| degree[v]);
    let mut nbrs = Vec::new();

    for &seed in &by_degree {
        if placed[seed] {
            continue;
        }
        // George-Liu pseudo-peripheral node search inside this component.
        let mut root = seed;
        let mut ecc = 0usize;
        for _ in 0..8 {
            tag = tag.wrapping_add(1).max(1);
            let (last, depth) = bfs_last_level(root, indptr, indices, &mut stamp, tag);
            let candidate = last
                .iter()
                .copied()
                .min_by_key(|&v| degree[v])
                .unwrap_or(root);
            if depth <= ecc && ecc > 0 {
                break;
            }
            ecc = depth;
            if candidate == root {
                break;
            }
            root = candidate;
        }

        let mut queue = VecDeque::from([root]);
        placed[root] = true;
        while let Some(v) = queue.pop_front() {
            order.push(v);
            nbrs.clear();
            let (s, e) = csr_row_range(indptr, v);
            for &c in &indices[s..e] {
                let w = u32_to_usize(c);
                if !placed[w] {
                    placed[w] = true;
                    nbrs.push(w);
                }
            }
            nbrs.sort_by_key(|&w| degree[w]);
            queue.extend(nbrs.iter().copied());
        }
    }
    // Reversing the concatenated Cuthill-McKee order reverses every component's order in place.
    order.reverse();
    order
}

/// Envelope `first[i]` (permuted numbering) and total strict-lower envelope block count.
fn envelope_profile(
    perm: &[usize],
    inv: &[usize],
    indptr: &[u32],
    indices: &[u32],
) -> (Vec<usize>, usize) {
    let mut first = Vec::with_capacity(perm.len());
    let mut total = 0usize;
    for (i, &old) in perm.iter().enumerate() {
        let (s, e) = csr_row_range(indptr, old);
        let fi = indices[s..e]
            .iter()
            .map(|&c| inv[u32_to_usize(c)])
            .min()
            .unwrap_or(i)
            .min(i);
        total += i - fi;
        first.push(fi);
    }
    (first, total)
}

/// Pattern-only cost of the envelope factor [`BlockEnvelopeCholesky::try_build`] would build:
/// `(strict-lower envelope blocks, factor block multiply-adds, admissible)` under the better of
/// the natural and reverse Cuthill-McKee orderings. `admissible` repeats the size and mean-width
/// gates of `try_build`.
///
/// # Errors
/// Returns [`NeutronicsError`] if the RCM ordering fails `C15` validation.
pub(crate) fn envelope_estimate(
    nc: usize,
    indptr: &[u32],
    indices: &[u32],
) -> Result<(usize, usize, bool), NeutronicsError> {
    let natural: Vec<usize> = (0..nc).collect();
    let (first_nat, env_nat) = envelope_profile(&natural, &natural, indptr, indices);
    let rcm = reverse_cuthill_mckee(nc, indptr, indices);
    let rcm_inv = invert_permutation(&rcm)?;
    let (first_rcm, env_rcm) = envelope_profile(&rcm, &rcm_inv, indptr, indices);
    let (first, env) = if env_rcm < env_nat {
        (first_rcm, env_rcm)
    } else {
        (first_nat, env_nat)
    };
    // Row `i`, column `j` in `first[i]..i` costs a dot product over `max(first[i], first[j])..j`;
    // the diagonal block costs `i - first[i]` more block products.
    let mut macs = 0_usize;
    for (i, &fi) in first.iter().enumerate() {
        for (j, &fj) in first.iter().enumerate().take(i).skip(fi) {
            macs += j - fi.max(fj);
        }
        macs += i - fi;
    }
    let admissible =
        nc > 0 && nc <= ENVELOPE_MAX_CELLS && env <= ENVELOPE_MAX_MEAN_WIDTH * nc;
    Ok((env, macs, admissible))
}

impl BlockEnvelopeCholesky {
    // functions
    /// Attempts an exact envelope factorization of the (pre-validated, structurally symmetric) SPD
    /// matrix `mat`. Returns `Ok(None)` when the mesh is too large, the envelope too wide, or a
    /// pivot fails the SPD check, so callers can fall back to `IC(0)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] only if an index exceeds `u32` range.
    pub(crate) fn try_build(
        mat: &Bsr2x2MatrixF64,
    ) -> Result<Option<Self>, NeutronicsError> {
        let nc = u32_to_usize(mat.n_cells);
        if nc == 0 || nc > ENVELOPE_MAX_CELLS {
            return Ok(None);
        }
        let natural: Vec<usize> = (0..nc).collect();
        let (first_nat, env_nat) =
            envelope_profile(&natural, &natural, &mat.indptr, &mat.indices);
        let rcm = reverse_cuthill_mckee(nc, &mat.indptr, &mat.indices);
        // C15: the ordering must be a bijection before any row is gathered through it.
        let rcm_inv = invert_permutation(&rcm)?;
        let (first_rcm, env_rcm) =
            envelope_profile(&rcm, &rcm_inv, &mat.indptr, &mat.indices);
        let (perm, inv, first, env) = if env_rcm < env_nat {
            (rcm, rcm_inv, first_rcm, env_rcm)
        } else {
            (natural.clone(), natural, first_nat, env_nat)
        };
        if env > ENVELOPE_MAX_MEAN_WIDTH * nc {
            return Ok(None);
        }

        // C16: `first[i] <= i` and `row_ptr[i + 1] - row_ptr[i] == i - first[i]`, so every factor
        // segment is exactly as long as the `first[i]..i` window it is zipped with.
        let row_ptr = envelope_row_ptr(&first)?;
        let lay = EnvelopeLayout {
            mat,
            perm: &perm,
            inv: &inv,
            first: &first,
        };
        let threads = envelope_factor_threads(env);
        let factored = if threads > 1 {
            factor_envelope_parallel(&lay, &row_ptr, threads)
        } else {
            factor_envelope_serial(&lay, &row_ptr)
        };
        let Some((blocks, diag_inv)) = factored else {
            return Ok(None);
        };
        if blocks.len() != row_ptr[nc] || diag_inv.len() != nc {
            return Err(NeutronicsError::InvalidInput(
                "envelope factor storage does not match its C16 layout".to_string(),
            ));
        }

        let perm_u32 = perm
            .iter()
            .map(|&v| usize_to_u32(v))
            .collect::<Result<Vec<_>, _>>()?;
        let first_u32 = first
            .iter()
            .map(|&v| usize_to_u32(v))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(Self {
            nc,
            perm: perm_u32,
            first: first_u32,
            row_ptr,
            blocks,
            diag_inv,
        }))
    }

    /// Number of cells (2x2 block rows) in the factor.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.nc
    }

    /// Strict-lower envelope block count `sum_i (i - first[i])`.
    #[must_use]
    pub fn envelope_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Forward substitution `y = L^{-1} P r` into permuted work vector `y` (pairs).
    pub(crate) fn forward(&self, r: &[f64], y: &mut [[f64; 2]]) {
        let (r_pairs, r_rem) = r.as_chunks::<2>();
        assert!(r_rem.is_empty() && r_pairs.len() == self.nc && y.len() == self.nc);
        for i in 0..self.nc {
            let fi = u32_to_usize(self.first[i]);
            let seg = &self.blocks[self.row_ptr[i]..self.row_ptr[i + 1]];
            let ri = r_pairs[u32_to_usize(self.perm[i])];
            let (done, _) = y.split_at(i);
            let ys = &done[fi..];
            // Four interleaved accumulator pairs shorten the floating-point add dependency chain.
            let mut acc = [[0.0_f64; 2]; 4];
            let (l_quads, l_rem) = seg.as_chunks::<4>();
            let (y_quads, y_rem) = ys.as_chunks::<4>();
            for (l4, y4) in l_quads.iter().zip(y_quads.iter()) {
                for ((a, l), yk) in acc.iter_mut().zip(l4.iter()).zip(y4.iter()) {
                    a[0] += l[0] * yk[0] + l[1] * yk[1];
                    a[1] += l[2] * yk[0] + l[3] * yk[1];
                }
            }
            for ((a, l), yk) in acc.iter_mut().zip(l_rem.iter()).zip(y_rem.iter()) {
                a[0] += l[0] * yk[0] + l[1] * yk[1];
                a[1] += l[2] * yk[0] + l[3] * yk[1];
            }
            let s0 = ri[0] - ((acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]));
            let s1 = ri[1] - ((acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]));
            let li = self.diag_inv[i];
            y[i] = [li[0] * s0, li[2] * s0 + li[3] * s1];
        }
    }

    /// Backward substitution `x = L^{-T} y` in place (column-oriented), then `z = P^T x`.
    pub(crate) fn backward(&self, y: &mut [[f64; 2]], z: &mut [f64]) {
        let (z_pairs, z_rem) = z.as_chunks_mut::<2>();
        assert!(z_rem.is_empty() && z_pairs.len() == self.nc && y.len() == self.nc);
        for i in (0..self.nc).rev() {
            let fi = u32_to_usize(self.first[i]);
            let li = self.diag_inv[i];
            let yi = y[i];
            let x0 = li[0] * yi[0] + li[2] * yi[1];
            let x1 = li[3] * yi[1];
            y[i] = [x0, x1];
            let seg = &self.blocks[self.row_ptr[i]..self.row_ptr[i + 1]];
            for (yk, l) in y[fi..i].iter_mut().zip(seg.iter()) {
                yk[0] -= l[0] * x0 + l[2] * x1;
                yk[1] -= l[1] * x0 + l[3] * x1;
            }
            z_pairs[u32_to_usize(self.perm[i])] = [x0, x1];
        }
    }

    /// Applies the exact inverse `z = A^{-1} r` (up to rounding).
    ///
    /// # Panics
    /// Panics if `r.len()` or `z.len()` does not match `2 * n_cells`.
    pub fn apply(&self, r: &[f64], z: &mut [f64]) {
        let mut y = vec![[0.0_f64; 2]; self.nc];
        self.forward(r, &mut y);
        self.backward(&mut y, z);
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_spd(nx: usize, ny: usize) -> Bsr2x2MatrixF64 {
        let nc = nx * ny;
        let mut indptr = vec![0_u32];
        let mut indices = Vec::new();
        let mut blocks = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iy * nx + ix;
                let mut row: Vec<(usize, [f64; 4])> = Vec::new();
                // Symmetric off-diagonal blocks: A_ij = A_ji = A_ij^T, varying with the pair.
                let off = |a: usize, b: usize| {
                    let w = 0.01 * f64::from(u32::try_from(a.min(b) % 7).unwrap());
                    [-1.0 - w, -0.1, -0.1, -0.5]
                };
                if iy > 0 {
                    row.push((i - nx, off(i, i - nx)));
                }
                if ix > 0 {
                    row.push((i - 1, off(i, i - 1)));
                }
                row.push((i, [8.0, 0.4, 0.4, 6.0]));
                if ix + 1 < nx {
                    row.push((i + 1, off(i, i + 1)));
                }
                if iy + 1 < ny {
                    row.push((i + nx, off(i, i + nx)));
                }
                for (c, b) in row {
                    indices.push(u32::try_from(c).unwrap());
                    blocks.push(b);
                }
                indptr.push(u32::try_from(indices.len()).unwrap());
            }
        }
        Bsr2x2MatrixF64 {
            n_cells: u32::try_from(nc).unwrap(),
            indptr,
            indices,
            blocks,
        }
    }

    #[test]
    fn envelope_handles_disconnected_components_and_empty_rows() {
        // Block-diagonal union of two grids (second offset): rows starting a component have an
        // empty envelope, exercising the two-column kernel's `first[j + 1] = j + 1` edge case.
        let a = grid_spd(7, 5);
        let b = grid_spd(4, 6);
        let (na, nb) = (u32_to_usize(a.n_cells), u32_to_usize(b.n_cells));
        let mut indptr = a.indptr.clone();
        let mut indices = a.indices.clone();
        let mut blocks = a.blocks.clone();
        let off = u32::try_from(na).unwrap();
        let base = *indptr.last().unwrap();
        for &ptr in &b.indptr[1..] {
            indptr.push(base + ptr);
        }
        indices.extend(b.indices.iter().map(|&c| c + off));
        blocks.extend_from_slice(&b.blocks);
        let mat = Bsr2x2MatrixF64 {
            n_cells: u32::try_from(na + nb).unwrap(),
            indptr,
            indices,
            blocks,
        };
        mat.validate("two components").unwrap();
        let fac = BlockEnvelopeCholesky::try_build(&mat).unwrap().unwrap();
        let n = na + nb;
        let x_ref: Vec<f64> = (0..2 * n)
            .map(|k| 0.5 + 0.01 * f64::from(u32::try_from(k % 23).unwrap()))
            .collect();
        let mut rhs = vec![0.0; 2 * n];
        mat.matvec(&x_ref, &mut rhs);
        let mut x = vec![0.0; 2 * n];
        fac.apply(&rhs, &mut x);
        let err = x
            .iter()
            .zip(&x_ref)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1.0e-12, "max err {err:e}");
    }

    #[test]
    fn two_column_kernel_handles_empty_inner_row_envelope() {
        // Path 0 - 2 - 1 in natural order: row 2's envelope spans columns {0, 1} while row 1 has
        // no lower neighbour (`first[1] = 1`), so the paired columns (0, 1) hit `first[j+1] > j`.
        let off = [-1.0, -0.2, -0.2, -0.6];
        let mat = Bsr2x2MatrixF64 {
            n_cells: 3,
            indptr: vec![0, 2, 4, 7],
            indices: vec![0, 2, 1, 2, 0, 1, 2],
            blocks: vec![
                [5.0, 0.3, 0.3, 4.0],
                off,
                [6.0, 0.1, 0.1, 5.0],
                off,
                off,
                off,
                [7.0, 0.2, 0.2, 6.0],
            ],
        };
        mat.validate("path").unwrap();
        let fac = BlockEnvelopeCholesky::try_build(&mat).unwrap().unwrap();
        assert_eq!(fac.envelope_blocks(), 2);
        let x_ref = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5];
        let mut rhs = vec![0.0; 6];
        mat.matvec(&x_ref, &mut rhs);
        let mut x = vec![0.0; 6];
        fac.apply(&rhs, &mut x);
        let err = x
            .iter()
            .zip(&x_ref)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1.0e-13, "max err {err:e}");
    }

    #[test]
    fn pipelined_parallel_factor_is_bitwise_identical_to_serial() {
        let mat = grid_spd(41, 29);
        let nc = u32_to_usize(mat.n_cells);
        let perm = reverse_cuthill_mckee(nc, &mat.indptr, &mat.indices);
        let mut inv = vec![0usize; nc];
        for (n, &o) in perm.iter().enumerate() {
            inv[o] = n;
        }
        let (first, _) = envelope_profile(&perm, &inv, &mat.indptr, &mat.indices);
        let mut row_ptr = vec![0usize];
        for (i, &fi) in first.iter().enumerate() {
            row_ptr.push(row_ptr[i] + (i - fi));
        }
        let lay = EnvelopeLayout {
            mat: &mat,
            perm: &perm,
            inv: &inv,
            first: &first,
        };
        let (bs, ds) = factor_envelope_serial(&lay, &row_ptr).unwrap();
        for threads in [2usize, 3, 4] {
            let (bp, dp) = factor_envelope_parallel(&lay, &row_ptr, threads).unwrap();
            let same = |a: &[[f64; 4]], b: &[[f64; 4]]| {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| {
                        x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits())
                    })
            };
            assert!(same(&bs, &bp) && same(&ds, &dp), "threads={threads}");
        }
    }

    #[test]
    fn envelope_cholesky_is_exact_inverse_and_rcm_narrows_envelope() {
        let mat = grid_spd(37, 23);
        mat.validate("grid").unwrap();
        let fac = BlockEnvelopeCholesky::try_build(&mat).unwrap().unwrap();
        let nc = u32_to_usize(mat.n_cells);
        // RCM on a 37x23 grid orders along the short side: mean width well below natural 37.
        assert!(
            fac.envelope_blocks() < 30 * nc,
            "env={}",
            fac.envelope_blocks()
        );
        let x_ref: Vec<f64> = (0..2 * nc)
            .map(|k| 1.0 + 0.001 * f64::from(u32::try_from(k % 97).unwrap()))
            .collect();
        let mut b = vec![0.0; 2 * nc];
        mat.matvec(&x_ref, &mut b);
        let mut x = vec![0.0; 2 * nc];
        fac.apply(&b, &mut x);
        let err = x
            .iter()
            .zip(&x_ref)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1.0e-12, "max err {err:e}");
    }

    /// Exact-interning uninterpreted-FP operation DAG (`toward-m10.md` §3.4.1).
    ///
    /// Uses a `BTreeMap` keyed by full `(Op, OperandIds)` — never a lossy hash — so equal node
    /// IDs prove identical IEEE-754 operations on identical operands in identical order across all
    /// inputs (including `±0.0`, subnormals, and `±Inf`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum TermNode {
        Input(u32),
        Add(u32, u32),
        Sub(u32, u32),
        Mul(u32, u32),
        MulAdd(u32, u32, u32),
    }

    struct TermDag {
        nodes: std::collections::BTreeMap<TermNode, u32>,
        next_id: u32,
    }

    impl TermDag {
        fn new() -> Self {
            Self {
                nodes: std::collections::BTreeMap::new(),
                next_id: 0,
            }
        }

        fn intern(&mut self, node: TermNode) -> u32 {
            if let Some(&id) = self.nodes.get(&node) {
                return id;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.nodes.insert(node, id);
            id
        }

        fn input(&mut self, sym: u32) -> u32 {
            self.intern(TermNode::Input(sym))
        }
    }

    #[derive(Clone, Copy)]
    struct SymLane<'a> {
        id: u32,
        dag: &'a std::cell::RefCell<TermDag>,
    }

    impl<'a> SymLane<'a> {
        fn sym(dag: &'a std::cell::RefCell<TermDag>, k: u32) -> Self {
            let id = dag.borrow_mut().input(k);
            Self { id, dag }
        }

        fn mul_add_op(self, b: Self, c: Self) -> Self {
            let id = self
                .dag
                .borrow_mut()
                .intern(TermNode::MulAdd(self.id, b.id, c.id));
            Self { id, dag: self.dag }
        }
    }

    impl Lane for SymLane<'_> {
        fn add(self, rhs: Self) -> Self {
            let id = self.dag.borrow_mut().intern(TermNode::Add(self.id, rhs.id));
            Self { id, dag: self.dag }
        }

        fn sub(self, rhs: Self) -> Self {
            let id = self.dag.borrow_mut().intern(TermNode::Sub(self.id, rhs.id));
            Self { id, dag: self.dag }
        }

        fn mul(self, rhs: Self) -> Self {
            let id = self.dag.borrow_mut().intern(TermNode::Mul(self.id, rhs.id));
            Self { id, dag: self.dag }
        }
    }

    /// 2-lane vector wrapper matching a 128-bit `f64x2` / NEON row-paired instantiation.
    #[derive(Clone, Copy)]
    struct Lane2<T: Lane>([T; 2]);

    impl<T: Lane> Lane for Lane2<T> {
        fn add(self, rhs: Self) -> Self {
            Self([self.0[0].add(rhs.0[0]), self.0[1].add(rhs.0[1])])
        }

        fn sub(self, rhs: Self) -> Self {
            Self([self.0[0].sub(rhs.0[0]), self.0[1].sub(rhs.0[1])])
        }

        fn mul(self, rhs: Self) -> Self {
            Self([self.0[0].mul(rhs.0[0]), self.0[1].mul(rhs.0[1])])
        }
    }

    #[test]
    fn envelope_lane_term_instantiation_proves_bitwise_equivalence_and_rejects_mutants() {
        let dag = std::cell::RefCell::new(TermDag::new());
        let mk = |k: u32| SymLane::sym(&dag, k);

        // Prove straight-line `accumulate_lt` + `finish_block` over block lengths 0..=4.
        for len in 0_u32..=4 {
            let p_init = [mk(0), mk(1), mk(2), mk(3)];
            let a_ij = [mk(4), mk(5), mk(6), mk(7)];
            let dinv = [mk(8), mk(9), mk(10), mk(11)];
            let mut a_blocks = Vec::new();
            let mut b_blocks = Vec::new();
            for t in 0..len {
                let base = 100 + 8 * t;
                a_blocks.push([mk(base), mk(base + 1), mk(base + 2), mk(base + 3)]);
                b_blocks.push([mk(base + 4), mk(base + 5), mk(base + 6), mk(base + 7)]);
            }

            // Reference scalar DAG: verbatim formula of `accumulate_lt` + `finish_block`.
            let mut p_ref = p_init;
            for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
                p_ref[0] = p_ref[0].add(a[0].mul(b[0]).add(a[1].mul(b[1])));
                p_ref[1] = p_ref[1].add(a[0].mul(b[2]).add(a[1].mul(b[3])));
                p_ref[2] = p_ref[2].add(a[2].mul(b[0]).add(a[3].mul(b[1])));
                p_ref[3] = p_ref[3].add(a[2].mul(b[2]).add(a[3].mul(b[3])));
            }
            let s_ref = [
                a_ij[0].sub(p_ref[0]),
                a_ij[1].sub(p_ref[1]),
                a_ij[2].sub(p_ref[2]),
                a_ij[3].sub(p_ref[3]),
            ];
            let l_ref = [
                s_ref[0].mul(dinv[0]).add(s_ref[1].mul(dinv[1])),
                s_ref[0].mul(dinv[2]).add(s_ref[1].mul(dinv[3])),
                s_ref[2].mul(dinv[0]).add(s_ref[3].mul(dinv[1])),
                s_ref[2].mul(dinv[2]).add(s_ref[3].mul(dinv[3])),
            ];

            // 2-lane row-paired SIMD instantiation of the generic kernel.
            let mut p_c0 = Lane2([p_init[0], p_init[2]]);
            let mut p_c1 = Lane2([p_init[1], p_init[3]]);
            for (a, b) in a_blocks.iter().zip(b_blocks.iter()) {
                let b_splat = [
                    Lane2([b[0], b[0]]),
                    Lane2([b[1], b[1]]),
                    Lane2([b[2], b[2]]),
                    Lane2([b[3], b[3]]),
                ];
                accumulate_lt_step_rows(
                    &mut p_c0,
                    &mut p_c1,
                    Lane2([a[0], a[2]]),
                    Lane2([a[1], a[3]]),
                    b_splat,
                );
            }
            let dinv_splat = [
                Lane2([dinv[0], dinv[0]]),
                Lane2([dinv[1], dinv[1]]),
                Lane2([dinv[2], dinv[2]]),
                Lane2([dinv[3], dinv[3]]),
            ];
            let (l_c0, l_c1) = finish_block_rows(
                Lane2([a_ij[0], a_ij[2]]),
                Lane2([a_ij[1], a_ij[3]]),
                p_c0,
                p_c1,
                dinv_splat,
            );
            let l_simd = [l_c0.0[0], l_c1.0[0], l_c0.0[1], l_c1.0[1]];

            for elem in 0..4 {
                assert_eq!(
                    l_simd[elem].id, l_ref[elem].id,
                    "DAG mismatch at len={len}, elem={elem}"
                );
            }
        }

        // Seeded mutant checks (§3.4.1): each bug MUST produce a distinct DAG node ID.
        let p0 = mk(0);
        let a = [mk(10), mk(11), mk(12), mk(13)];
        let b = [mk(20), mk(21), mk(22), mk(23)];
        let ref_p0 = p0.add(a[0].mul(b[0]).add(a[1].mul(b[1])));

        // Mutant 1: lane swap (a[2] instead of a[0]).
        let mut1_lane_swap = p0.add(a[2].mul(b[0]).add(a[1].mul(b[1])));
        assert_ne!(mut1_lane_swap.id, ref_p0.id, "mutant 1 (lane swap) escaped");

        // Mutant 2: reassociated sum `(p0 + a0*b0) + a1*b1` != `p0 + (a0*b0 + a1*b1)`.
        let mut2_reassoc = p0.add(a[0].mul(b[0])).add(a[1].mul(b[1]));
        assert_ne!(mut2_reassoc.id, ref_p0.id, "mutant 2 (reassoc) escaped");

        // Mutant 3: FMA in place of unfused `mul + add`.
        let mut3_fma = p0.add(a[0].mul_add_op(b[0], a[1].mul(b[1])));
        assert_ne!(mut3_fma.id, ref_p0.id, "mutant 3 (FMA) escaped");

        // Mutant 4: wrong operand (`b[2]` in place of `b[1]`).
        let mut4_operand = p0.add(a[0].mul(b[0]).add(a[1].mul(b[2])));
        assert_ne!(
            mut4_operand.id, ref_p0.id,
            "mutant 4 (wrong operand) escaped"
        );
    }
}
