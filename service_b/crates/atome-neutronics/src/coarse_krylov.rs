// SPDX-License-Identifier: MIT

//! Slab-parallel scalar `ILU(0)` factorization / sweeps and parallel `BiCGSTAB` vector kernels for
//! the non-symmetric coarse (`1`-group or per-coarse-group) CMFD operators.
//!
//! Rows are split into `S` contiguous slabs. The slab `ILU(0)` factor keeps only the couplings
//! whose column lies inside the row's own slab (block Jacobi across slab interfaces), so every
//! slab is factored and swept independently on its own core. The in-slab part of each sorted CSR
//! row is the contiguous window `[lo_start[i], hi_end[i])`, located once per sparsity pattern with
//! the Creusot-proved `C26` row-window search and slab partition. With a single slab the factor
//! and both triangular sweeps are bitwise identical to the serial natural-order `ILU(0)`.

use std::cmp::Ordering;

use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::slab::{slab_count_for, slab_range, sorted_row_window};
use rayon::prelude::*;

use crate::NeutronicsError;
use crate::krylov::dot;

// - constants section                                                                - //

/// Minimum row count before the coarse kernels split work into parallel slabs. Below it the
/// block-Jacobi slab cut weakens `ILU(0)` more than the parallel sweeps gain (`16,542`-node
/// `SPX-919-33G` 1G-CMFD: `82 -> 150` cycles at 4 slabs, while the `36,760`-node aggregated
/// `Tri(1)` x `40` coarse problem keeps its `22` cycles and runs `8 %` faster), so smaller
/// operators stay serial and bitwise identical to the natural-order `ILU(0)`.
const PAR_ROWS: usize = 32_768;
/// Minimum vector length before the `BiCGSTAB` vector updates run in parallel chunks.
const PAR_VEC: usize = 16_384;
/// Upper bound on parallel chunks per vector kernel (fixed-size partial-sum buffers).
const MAX_CHUNKS: usize = 8;
/// Fixed parallel slab count independent of thread count (`docs/FP_DETERMINISM.md`).
const FIXED_SLABS: usize = 4;

// - functions section                                                                - //

/// Returns `true` when already running on a rayon worker thread (avoids nested-pool thrashing).
#[inline]
fn in_rayon_worker() -> bool {
    rayon::current_thread_index().is_some()
}

/// Number of parallel slabs used for an `n`-row coarse operator (`1` below [`PAR_ROWS`],
/// otherwise [`FIXED_SLABS`], independent of `rayon::current_num_threads()`).
fn host_slab_count(n: usize) -> usize {
    if n < PAR_ROWS { 1 } else { FIXED_SLABS }
}

// - structures section                                                               - //

/// Borrowed sorted CSR sparsity pattern with the diagonal entry slot of every row.
#[derive(Clone, Copy)]
pub(crate) struct CsrPattern<'a> {
    /// Row pointer (`n + 1` entries, `indptr[0] == 0`).
    pub(crate) indptr: &'a [u32],
    /// Strictly ascending column indices per row.
    pub(crate) indices: &'a [u32],
    /// Entry index of the diagonal of every row.
    pub(crate) diag_slots: &'a [usize],
}

/// Per-pattern slab partition and in-slab row windows for the slab `ILU(0)`.
#[derive(Clone, Debug)]
pub(crate) struct SlabIluPlan {
    n: usize,
    chunk: usize,
    n_slabs: usize,
    lo_start: Vec<u32>,
    hi_end: Vec<u32>,
}

impl SlabIluPlan {
    // constructors
    /// Builds the slab plan for an `n`-row pattern with the host slab count, or `None` if the
    /// pattern is malformed (unsorted row, missing diagonal, out-of-range column).
    pub(crate) fn build(n: usize, pat: CsrPattern<'_>) -> Option<Self> {
        Self::build_with_slabs(n, pat, host_slab_count(n))
    }

    // functions
    /// Builds the slab plan with an explicit slab count (`1` = serial `ILU(0)`).
    pub(crate) fn build_with_slabs(
        n: usize,
        pat: CsrPattern<'_>,
        slabs: usize,
    ) -> Option<Self> {
        if pat.indptr.len() != n + 1
            || pat.diag_slots.len() != n
            || pat.indptr.first() != Some(&0)
        {
            return None;
        }
        let (n_slabs, chunk) = slab_count_for(n, slabs)?;
        let mut lo_start = Vec::with_capacity(n);
        let mut hi_end = Vec::with_capacity(n);
        for s in 0..n_slabs {
            let (lo, hi) = slab_range(n, chunk, s)?;
            for i in lo..hi {
                let rs = u32_to_usize(pat.indptr[i]);
                let re = u32_to_usize(*pat.indptr.get(i + 1)?);
                let ds = pat.diag_slots[i];
                let (a, b) = sorted_row_window(pat.indices, rs, re, lo, hi)?;
                if !(a <= ds && ds < b) || u32_to_usize(pat.indices[ds]) != i {
                    return None;
                }
                lo_start.push(usize_to_u32(a).ok()?);
                hi_end.push(usize_to_u32(b).ok()?);
            }
        }
        Some(Self {
            n,
            chunk,
            n_slabs,
            lo_start,
            hi_end,
        })
    }
}

/// Diagonal modification applied to the matrix before factoring: `A - inv_ks * diag(df) + c I`.
#[derive(Clone, Copy)]
pub(crate) struct DiagShift<'a> {
    /// Optional fission diagonal `df` and shift `1 / k_s` (Wielandt-shifted operator).
    pub(crate) fission: Option<(&'a [f64], f64)>,
    /// Constant diagonal shift `c >= 0` (stabilization retry).
    pub(crate) constant: f64,
}

// - enumerations section                                                             - //

/// Pivot acceptance rule of the factorization.
#[derive(Clone, Copy)]
pub(crate) enum PivotRule {
    /// Reject the factor if a pivot is non-finite or `<= floor`.
    Strict {
        /// Smallest admissible pivot.
        floor: f64,
    },
    /// Replace every pivot below `max(0.2 |a_ii|, global_floor)` by that floor.
    LocalStab {
        /// Global pivot floor (`0.05 * mean |a_ii|`).
        global_floor: f64,
    },
}

// - structures section                                                               - //

/// One slab of rows `[lo, hi)` with its factor rows and inverse pivots.
struct SlabJob<'a> {
    lo: usize,
    hi: usize,
    lu: &'a mut [f64],
    inv: &'a mut [f64],
}

// - functions section                                                                - //

/// Eliminates the in-slab lower entries of row `i` (offsets `base` into `lu`, `lo` into `inv`).
/// Returns `false` if a multiplier is non-finite.
#[inline]
fn eliminate_row(
    i: usize,
    (lo, base): (usize, usize),
    pat: CsrPattern<'_>,
    plan: &SlabIluPlan,
    lu: &mut [f64],
    inv: &[f64],
) -> bool {
    let ds = pat.diag_slots[i];
    let re = u32_to_usize(plan.hi_end[i]);
    for k in u32_to_usize(plan.lo_start[i])..ds {
        let j = u32_to_usize(pat.indices[k]);
        let l_ik = lu[k - base] * inv[j - lo];
        if !l_ik.is_finite() {
            return false;
        }
        lu[k - base] = l_ik;
        let j_re = u32_to_usize(plan.hi_end[j]);
        let mut pi = k + 1;
        let mut pj = pat.diag_slots[j] + 1;
        while pi < re && pj < j_re {
            match pat.indices[pi].cmp(&pat.indices[pj]) {
                Ordering::Equal => {
                    lu[pi - base] -= l_ik * lu[pj - base];
                    pi += 1;
                    pj += 1;
                }
                Ordering::Less => pi += 1,
                Ordering::Greater => pj += 1,
            }
        }
    }
    true
}

/// Factors the rows of one slab in place. Returns `false` on a rejected pivot or multiplier.
fn factor_slab(
    job: SlabJob<'_>,
    pat: CsrPattern<'_>,
    plan: &SlabIluPlan,
    values: &[f64],
    shift: DiagShift<'_>,
    rule: PivotRule,
) -> bool {
    let SlabJob { lo, hi, lu, inv } = job;
    let base = u32_to_usize(pat.indptr[lo]);
    let end = u32_to_usize(pat.indptr[hi]);
    lu.copy_from_slice(&values[base..end]);
    for i in lo..hi {
        let ds = pat.diag_slots[i];
        if let Some((df, inv_ks)) = shift.fission {
            lu[ds - base] -= inv_ks * df[i];
        }
        if shift.constant > 0.0 {
            lu[ds - base] += shift.constant;
        }
    }
    for i in lo..hi {
        if !eliminate_row(i, (lo, base), pat, plan, lu, inv) {
            return false;
        }
        let d = lu[pat.diag_slots[i] - base];
        let pivot = match rule {
            PivotRule::Strict { floor } => {
                if !d.is_finite() || d <= floor {
                    return false;
                }
                d
            }
            PivotRule::LocalStab { global_floor } => {
                if !d.is_finite() {
                    return false;
                }
                let local_floor =
                    (0.20 * values[pat.diag_slots[i]].abs()).max(global_floor);
                if d < local_floor { local_floor } else { d }
            }
        };
        inv[i - lo] = 1.0 / pivot;
    }
    true
}

/// Factors `A - inv_ks diag(df) + c I` into the slab `ILU(0)` held in `lu` / `inv_diag`
/// (all slabs in parallel). Returns `false` if any slab rejects a pivot.
///
/// # Panics
/// Panics if `lu.len()` differs from the pattern's entry count or `inv_diag.len() != n`.
pub(crate) fn factor_ilu0_slabs(
    plan: &SlabIluPlan,
    pat: CsrPattern<'_>,
    values: &[f64],
    shift: DiagShift<'_>,
    rule: PivotRule,
    lu: &mut [f64],
    inv_diag: &mut [f64],
) -> bool {
    let n = plan.n;
    assert!(lu.len() == u32_to_usize(pat.indptr[n]) && inv_diag.len() == n);
    let mut jobs = Vec::with_capacity(plan.n_slabs);
    let (mut lu_rest, mut inv_rest) = (lu, inv_diag);
    for s in 0..plan.n_slabs {
        let lo = s * plan.chunk;
        let hi = (lo + plan.chunk).min(n);
        let nnz_s = u32_to_usize(pat.indptr[hi]) - u32_to_usize(pat.indptr[lo]);
        let (lu_s, lu_next) = lu_rest.split_at_mut(nnz_s);
        let (inv_s, inv_next) = inv_rest.split_at_mut(hi - lo);
        lu_rest = lu_next;
        inv_rest = inv_next;
        jobs.push(SlabJob {
            lo,
            hi,
            lu: lu_s,
            inv: inv_s,
        });
    }
    if jobs.len() == 1 || in_rayon_worker() {
        return jobs
            .into_iter()
            .all(|job| factor_slab(job, pat, plan, values, shift, rule));
    }
    let ok: Vec<bool> = jobs
        .into_par_iter()
        .map(|job| factor_slab(job, pat, plan, values, shift, rule))
        .collect();
    ok.into_iter().all(|v| v)
}

/// Forward and backward in-slab sweeps of rows `[lo, lo + z.len())`.
#[inline]
fn sweep_slab(
    lo: usize,
    pat: CsrPattern<'_>,
    plan: &SlabIluPlan,
    lu: &[f64],
    inv_diag: &[f64],
    r: &[f64],
    z: &mut [f64],
) {
    let len = z.len();
    for li in 0..len {
        let i = lo + li;
        let ds = pat.diag_slots[i];
        let mut sum = r[li];
        for idx in u32_to_usize(plan.lo_start[i])..ds {
            sum -= lu[idx] * z[u32_to_usize(pat.indices[idx]) - lo];
        }
        z[li] = sum;
    }
    for li in (0..len).rev() {
        let i = lo + li;
        let ds = pat.diag_slots[i];
        let mut sum = z[li];
        for idx in (ds + 1)..u32_to_usize(plan.hi_end[i]) {
            sum -= lu[idx] * z[u32_to_usize(pat.indices[idx]) - lo];
        }
        z[li] = sum * inv_diag[i];
    }
}

/// Applies the slab `ILU(0)` (or the Jacobi fallback when `is_ilu == false`): `z = M^{-1} r`.
///
/// # Panics
/// Panics if `r` or `z` is shorter than the plan's row count.
pub(crate) fn apply_ilu0_slabs(
    plan: &SlabIluPlan,
    pat: CsrPattern<'_>,
    lu: &[f64],
    inv_diag: &[f64],
    is_ilu: bool,
    r: &[f64],
    z: &mut [f64],
) {
    let n = plan.n;
    let (r, z) = (&r[..n], &mut z[..n]);
    if !is_ilu {
        if n >= PAR_ROWS && !in_rayon_worker() {
            z.par_chunks_mut(plan.chunk)
                .zip(r.par_chunks(plan.chunk))
                .zip(inv_diag[..n].par_chunks(plan.chunk))
                .for_each(|((zc, rc), dc)| {
                    for ((zi, &ri), &di) in zc.iter_mut().zip(rc).zip(dc) {
                        *zi = ri * di;
                    }
                });
        } else {
            for ((zi, &ri), &di) in z.iter_mut().zip(r).zip(&inv_diag[..n]) {
                *zi = ri * di;
            }
        }
        return;
    }
    if plan.n_slabs == 1 || in_rayon_worker() {
        for (s, (zc, rc)) in z
            .chunks_mut(plan.chunk)
            .zip(r.chunks(plan.chunk))
            .enumerate()
        {
            sweep_slab(s * plan.chunk, pat, plan, lu, inv_diag, rc, zc);
        }
        return;
    }
    z.par_chunks_mut(plan.chunk)
        .zip(r.par_chunks(plan.chunk))
        .enumerate()
        .for_each(|(s, (zc, rc))| {
            sweep_slab(s * plan.chunk, pat, plan, lu, inv_diag, rc, zc);
        });
}

/// Fixed chunk length of the parallel vector kernels for an `n`-vector (`n` when serial),
/// depending on `n` only for thread-invariant reductions (`docs/FP_DETERMINISM.md`).
fn vec_chunk(n: usize) -> usize {
    if n < PAR_VEC {
        return n.max(1);
    }
    ((n / 4).div_ceil(FIXED_SLABS) * 4).max(4096)
}

/// Sums `f(chunk_index, start, len)` over fixed chunks in chunk order (deterministic for a given
/// thread count), running chunks in parallel for long vectors.
fn chunked_sum<F>(n: usize, f: F) -> f64
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let chunk = vec_chunk(n);
    let n_chunks = n.div_ceil(chunk);
    if n_chunks <= 1 {
        return f(0, n);
    }
    if in_rayon_worker() {
        let mut acc = 0.0_f64;
        for c in 0..n_chunks {
            let s = c * chunk;
            acc += f(s, chunk.min(n - s));
        }
        return acc;
    }
    if n_chunks <= MAX_CHUNKS {
        let mut partial = [0.0_f64; MAX_CHUNKS];
        partial[..n_chunks]
            .par_iter_mut()
            .enumerate()
            .for_each(|(c, out)| {
                let s = c * chunk;
                *out = f(s, chunk.min(n - s));
            });
        return partial[..n_chunks].iter().sum();
    }
    let partial: Vec<f64> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let s = c * chunk;
            f(s, chunk.min(n - s))
        })
        .collect();
    partial.into_iter().sum()
}

/// Dot product `a . b` over the first `n` entries (serial [`dot`] below [`PAR_VEC`]).
pub(crate) fn pdot(n: usize, a: &[f64], b: &[f64]) -> f64 {
    if n < PAR_VEC {
        return dot(&a[..n], &b[..n]);
    }
    chunked_sum(n, |s, len| dot(&a[s..s + len], &b[s..s + len]))
}

/// `BiCGSTAB` step `s = r - alpha v`, returning `||s||_2^2`.
pub(crate) fn update_s(n: usize, s: &mut [f64], r: &[f64], v: &[f64], alpha: f64) -> f64 {
    if n < PAR_VEC {
        for k in 0..n {
            s[k] = r[k] - alpha * v[k];
        }
        return dot(&s[..n], &s[..n]);
    }
    let chunk = vec_chunk(n);
    if in_rayon_worker() {
        for k in 0..n {
            s[k] = r[k] - alpha * v[k];
        }
        return chunked_sum(n, |st, len| dot(&s[st..st + len], &s[st..st + len]));
    }
    s[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .for_each(|((sc, rc), vc)| {
            for ((sk, &rk), &vk) in sc.iter_mut().zip(rc).zip(vc) {
                *sk = rk - alpha * vk;
            }
        });
    chunked_sum(n, |st, len| dot(&s[st..st + len], &s[st..st + len]))
}

/// `(t . t, t . s)` over the first `n` entries.
pub(crate) fn dot_tt_ts(n: usize, t: &[f64], s: &[f64]) -> (f64, f64) {
    if n < PAR_VEC {
        return (dot(&t[..n], &t[..n]), dot(&t[..n], &s[..n]));
    }
    let tt = chunked_sum(n, |st, len| dot(&t[st..st + len], &t[st..st + len]));
    let ts = chunked_sum(n, |st, len| dot(&t[st..st + len], &s[st..st + len]));
    (tt, ts)
}

// - structures section                                                               - //

/// Mutable `BiCGSTAB` solution/residual pair and read-only step vectors.
pub(crate) struct XrUpdate<'a> {
    /// Iterate `x` (updated `x += alpha y + omega z`).
    pub(crate) x: &'a mut [f64],
    /// Residual `r` (overwritten `r = s - omega t`).
    pub(crate) r: &'a mut [f64],
    /// Intermediate residual `s`.
    pub(crate) s: &'a [f64],
    /// Preconditioned search direction `y = M^{-1} p`.
    pub(crate) y: &'a [f64],
    /// Preconditioned stabilizer direction `z = M^{-1} s`.
    pub(crate) z: &'a [f64],
    /// `t = A z`.
    pub(crate) t: &'a [f64],
}

// - functions section                                                                - //

/// `BiCGSTAB` update `x += alpha y + omega z`, `r = s - omega t`, returning `||r||_2^2`.
pub(crate) fn update_x_r(n: usize, u: XrUpdate<'_>, alpha: f64, omega: f64) -> f64 {
    let XrUpdate { x, r, s, y, z, t } = u;
    if n < PAR_VEC {
        for k in 0..n {
            x[k] += alpha * y[k] + omega * z[k];
            r[k] = s[k] - omega * t[k];
        }
        return dot(&r[..n], &r[..n]);
    }
    let chunk = vec_chunk(n);
    if in_rayon_worker() {
        for k in 0..n {
            x[k] += alpha * y[k] + omega * z[k];
            r[k] = s[k] - omega * t[k];
        }
        let r_ro: &[f64] = r;
        return chunked_sum(n, |st, len| dot(&r_ro[st..st + len], &r_ro[st..st + len]));
    }
    x[..n]
        .par_chunks_mut(chunk)
        .zip(r[..n].par_chunks_mut(chunk))
        .enumerate()
        .for_each(|(c, (xc, rc))| {
            let st = c * chunk;
            for (k, (xk, rk)) in xc.iter_mut().zip(rc.iter_mut()).enumerate() {
                let g = st + k;
                *xk += alpha * y[g] + omega * z[g];
                *rk = s[g] - omega * t[g];
            }
        });
    let r_ro: &[f64] = r;
    chunked_sum(n, |st, len| dot(&r_ro[st..st + len], &r_ro[st..st + len]))
}

/// `BiCGSTAB` direction update `p = r + beta (p - omega v)`.
pub(crate) fn update_p(
    n: usize,
    p: &mut [f64],
    r: &[f64],
    v: &[f64],
    beta: f64,
    omega: f64,
) {
    if n < PAR_VEC || in_rayon_worker() {
        for k in 0..n {
            p[k] = r[k] + beta * (p[k] - omega * v[k]);
        }
        return;
    }
    let chunk = vec_chunk(n);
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

/// `x += alpha y` over the first `n` entries.
pub(crate) fn axpy(n: usize, x: &mut [f64], y: &[f64], alpha: f64) {
    if n < PAR_VEC || in_rayon_worker() {
        for k in 0..n {
            x[k] += alpha * y[k];
        }
        return;
    }
    let chunk = vec_chunk(n);
    x[..n]
        .par_chunks_mut(chunk)
        .zip(y[..n].par_chunks(chunk))
        .for_each(|(xc, yc)| {
            for (xk, &yk) in xc.iter_mut().zip(yc) {
                *xk += alpha * yk;
            }
        });
}

/// `r = b - v` over the first `n` entries.
pub(crate) fn residual_into(n: usize, r: &mut [f64], b: &[f64], v: &[f64]) {
    if n < PAR_VEC || in_rayon_worker() {
        for ((rk, &bk), &vk) in r[..n].iter_mut().zip(&b[..n]).zip(&v[..n]) {
            *rk = bk - vk;
        }
        return;
    }
    let chunk = vec_chunk(n);
    r[..n]
        .par_chunks_mut(chunk)
        .zip(b[..n].par_chunks(chunk))
        .zip(v[..n].par_chunks(chunk))
        .for_each(|((rc, bc), vc)| {
            for ((rk, &bk), &vk) in rc.iter_mut().zip(bc).zip(vc) {
                *rk = bk - vk;
            }
        });
}

// - structures section                                                               - //

/// Reusable Arnoldi/Hessenberg workspace for zero-allocation right-preconditioned `GMRES(m)`.
pub(crate) struct GmresScratch {
    pub(crate) m_cap: usize,
    pub(crate) x: Vec<f64>,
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
    /// Allocates Arnoldi basis `v`, preconditioned vectors `z`, and Hessenberg buffers for
    /// subspace capacity `m_cap`.
    pub(crate) fn new(n: usize, m_cap: usize) -> Self {
        let mc = m_cap.max(1);
        Self {
            m_cap: mc,
            x: vec![0.0_f64; n],
            w: vec![0.0_f64; n],
            v: vec![0.0_f64; (mc + 1) * n],
            z: vec![0.0_f64; mc * n],
            h: vec![0.0_f64; (mc + 1) * mc],
            cs: vec![0.0_f64; mc],
            sn: vec![0.0_f64; mc],
            g: vec![0.0_f64; mc + 1],
            y: vec![0.0_f64; mc],
        }
    }
}

/// Solver parameters for zero-allocation in-place `BiCGSTAB`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BicgParams {
    pub(crate) tol: f64,
    pub(crate) max_iter: usize,
}

impl BicgParams {
    // constructors
    pub(crate) const fn new(tol: f64, max_iter: usize) -> Self {
        Self { tol, max_iter }
    }
}

/// Solver parameters for zero-allocation restarted right-preconditioned [`gmres_inplace`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct GmresParams {
    pub(crate) restart: usize,
    pub(crate) tol: f64,
    pub(crate) max_restarts: usize,
    pub(crate) accept_roundoff_stagnation: bool,
}

impl GmresParams {
    // constructors
    /// Strict tolerance parameters (no early stagnation acceptance).
    pub(crate) const fn strict(restart: usize, tol: f64, max_restarts: usize) -> Self {
        Self {
            restart,
            tol,
            max_restarts,
            accept_roundoff_stagnation: false,
        }
    }

    /// Tolerance parameters accepting IEEE-754 round-off floor stagnation after two flat cycles.
    pub(crate) const fn with_roundoff_stagnation(
        restart: usize,
        tol: f64,
        max_restarts: usize,
    ) -> Self {
        Self {
            restart,
            tol,
            max_restarts,
            accept_roundoff_stagnation: true,
        }
    }
}

// - functions section                                                                - //

/// Executes one right-preconditioned Arnoldi cycle of up to `m` steps using twice-applied
/// modified Gram-Schmidt (`DGKS`) orthogonalization and Givens rotations.
fn gmres_arnoldi_cycle_inplace<FMat, FPrec>(
    (n, m, abs_tol): (usize, usize, f64),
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

    for (dst, &src) in ws.v[..n].iter_mut().zip(&ws.w[..n]) {
        *dst = src / beta;
    }
    ws.h[..(m + 1) * m].fill(0.0);
    ws.g[..=m].fill(0.0);
    ws.g[0] = beta;

    let mut k_done = 0_usize;
    for j in 0..m {
        let off = j * n;
        apply_prec(&ws.v[off..off + n], &mut ws.z[off..off + n]);
        apply_a(&ws.z[off..off + n], &mut ws.w[..n]);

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

/// Zero-allocation restarted right-preconditioned `GMRES(m)` solving `A x = b` into `ws.x`.
pub(crate) fn gmres_inplace<FMat, FPrec>(
    n: usize,
    mut apply_a: FMat,
    mut apply_prec: FPrec,
    b: &[f64],
    x0: Option<&[f64]>,
    params: GmresParams,
    ws: &mut GmresScratch,
) -> Result<usize, NeutronicsError>
where
    FMat: FnMut(&[f64], &mut [f64]),
    FPrec: FnMut(&[f64], &mut [f64]),
{
    let m = params.restart.min(ws.m_cap).min(n).max(1);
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
    let abs_tol = params.tol * b_norm;
    match x0 {
        Some(init) if init.len() >= n => ws.x[..n].copy_from_slice(&init[..n]),
        _ => ws.x[..n].fill(0.0),
    }
    let mut total_iters = 0_usize;
    let roundoff_floor =
        (1.0e-10 * b_norm).max(256.0 * f64::EPSILON * usize_to_f64(n).sqrt() * b_norm);
    let mut prev_res = f64::INFINITY;
    let mut stagnated = 0_usize;
    for _ in 0..=params.max_restarts {
        if gmres_arnoldi_cycle_inplace(
            (n, m, abs_tol),
            &mut apply_a,
            &mut apply_prec,
            b,
            ws,
            &mut total_iters,
        )? {
            return Ok(total_iters);
        }
        if params.accept_roundoff_stagnation {
            let cyc_res = ws.g[m].abs();
            if cyc_res.is_finite()
                && cyc_res <= roundoff_floor
                && cyc_res >= 0.95 * prev_res
            {
                stagnated += 1;
                if stagnated >= 2 {
                    return Ok(total_iters);
                }
            } else {
                stagnated = 0;
            }
            prev_res = cyc_res;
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test fixtures")]
mod tests {
    use super::*;

    /// Non-symmetric 5-point operator on an `nx x ny` grid (diagonally dominant).
    fn grid_matrix(nx: usize, ny: usize) -> (Vec<u32>, Vec<u32>, Vec<usize>, Vec<f64>) {
        let n = nx * ny;
        let (mut indptr, mut indices, mut diag, mut vals) =
            (vec![0_u32], vec![], vec![], vec![]);
        for i in 0..n {
            let (x, y) = (i % nx, i / nx);
            let mut row: Vec<(usize, f64)> = vec![(i, 4.4 + 0.01 * usize_to_f64_t(i))];
            if y > 0 {
                row.push((i - nx, -1.0));
            }
            if x > 0 {
                row.push((i - 1, -1.1));
            }
            if x + 1 < nx {
                row.push((i + 1, -0.9));
            }
            if y + 1 < ny {
                row.push((i + nx, -1.0));
            }
            row.sort_by_key(|e| e.0);
            for (c, v) in row {
                if c == i {
                    diag.push(indices.len());
                }
                indices.push(usize_to_u32(c).unwrap());
                vals.push(v);
            }
            indptr.push(usize_to_u32(indices.len()).unwrap());
        }
        (indptr, indices, diag, vals)
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "test data"
    )]
    fn usize_to_f64_t(v: usize) -> f64 {
        v as f64
    }

    /// Textbook natural-order `ILU(0)` on the full rows (the pre-slab serial reference).
    fn reference_ilu0(
        indptr: &[u32],
        indices: &[u32],
        diag: &[usize],
        vals: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let n = diag.len();
        let mut lu = vals.to_vec();
        let mut inv = vec![0.0; n];
        for i in 0..n {
            let (rs, re) = (u32_to_usize(indptr[i]), u32_to_usize(indptr[i + 1]));
            for k in rs..diag[i] {
                let j = u32_to_usize(indices[k]);
                let l = lu[k] * inv[j];
                lu[k] = l;
                let (mut pi, mut pj) = (k + 1, diag[j] + 1);
                let j_re = u32_to_usize(indptr[j + 1]);
                while pi < re && pj < j_re {
                    match indices[pi].cmp(&indices[pj]) {
                        Ordering::Equal => {
                            lu[pi] -= l * lu[pj];
                            pi += 1;
                            pj += 1;
                        }
                        Ordering::Less => pi += 1,
                        Ordering::Greater => pj += 1,
                    }
                }
            }
            inv[i] = 1.0 / lu[diag[i]];
        }
        (lu, inv)
    }

    #[test]
    fn single_slab_ilu0_is_bitwise_serial_and_slabs_are_independent_blocks() {
        let (nx, ny) = (7, 9);
        let n = nx * ny;
        let (indptr, indices, diag, vals) = grid_matrix(nx, ny);
        let pat = CsrPattern {
            indptr: &indptr,
            indices: &indices,
            diag_slots: &diag,
        };
        let shift = DiagShift {
            fission: None,
            constant: 0.0,
        };
        let rule = PivotRule::Strict { floor: 1.0e-12 };
        let (ref_lu, ref_inv) = reference_ilu0(&indptr, &indices, &diag, &vals);
        let plan1 = SlabIluPlan::build_with_slabs(n, pat, 1).unwrap();
        let (mut lu, mut inv) = (vec![0.0; vals.len()], vec![0.0; n]);
        assert!(factor_ilu0_slabs(
            &plan1, pat, &vals, shift, rule, &mut lu, &mut inv
        ));
        assert!(
            lu.iter()
                .zip(&ref_lu)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            inv.iter()
                .zip(&ref_inv)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        // Three slabs: every slab equals an independent ILU(0) of its diagonal block.
        let plan3 = SlabIluPlan::build_with_slabs(n, pat, 3).unwrap();
        let (mut lu3, mut inv3) = (vec![0.0; vals.len()], vec![0.0; n]);
        assert!(factor_ilu0_slabs(
            &plan3, pat, &vals, shift, rule, &mut lu3, &mut inv3
        ));
        let chunk = n.div_ceil(3);
        for s in 0..3 {
            let (lo, hi) = (s * chunk, ((s + 1) * chunk).min(n));
            let (mut bp, mut bi, mut bd, mut bv) = (vec![0_u32], vec![], vec![], vec![]);
            let mut map = vec![];
            for i in lo..hi {
                for k in u32_to_usize(indptr[i])..u32_to_usize(indptr[i + 1]) {
                    let c = u32_to_usize(indices[k]);
                    if (lo..hi).contains(&c) {
                        if c == i {
                            bd.push(bi.len());
                        }
                        bi.push(usize_to_u32(c - lo).unwrap());
                        bv.push(vals[k]);
                        map.push(k);
                    }
                }
                bp.push(usize_to_u32(bi.len()).unwrap());
            }
            let (blu, binv) = reference_ilu0(&bp, &bi, &bd, &bv);
            for (b, &k) in map.iter().enumerate() {
                assert_eq!(blu[b].to_bits(), lu3[k].to_bits());
            }
            for (li, i) in (lo..hi).enumerate() {
                assert_eq!(binv[li].to_bits(), inv3[i].to_bits());
            }
        }

        // The sweeps invert the factor: (L U) z = r for the single-slab factor.
        let r: Vec<f64> = (0..n).map(|i| 1.0 + usize_to_f64_t(i % 5)).collect();
        let mut z = vec![0.0; n];
        apply_ilu0_slabs(&plan1, pat, &lu, &inv, true, &r, &mut z);
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut acc = z[i] / inv[i];
            for k in (diag[i] + 1)..u32_to_usize(indptr[i + 1]) {
                acc += lu[k] * z[u32_to_usize(indices[k])];
            }
            y[i] = acc;
        }
        for i in 0..n {
            let mut acc = y[i];
            for k in u32_to_usize(indptr[i])..diag[i] {
                acc += lu[k] * y[u32_to_usize(indices[k])];
            }
            assert!((acc - r[i]).abs() < 1.0e-12 * r[i].abs().max(1.0));
        }
    }

    #[test]
    fn nested_rayon_worker_matches_parallel_kernels_bit_exact() {
        let (nx, ny) = (180, 100);
        let n = nx * ny;
        let (indptr, indices, diag, vals) = grid_matrix(nx, ny);
        let pat = CsrPattern {
            indptr: &indptr,
            indices: &indices,
            diag_slots: &diag,
        };
        let plan = SlabIluPlan::build_with_slabs(n, pat, 4).unwrap();
        let shift = DiagShift {
            fission: None,
            constant: 0.0,
        };
        let rule = PivotRule::Strict { floor: 1.0e-12 };
        let r: Vec<f64> = (0..n).map(|i| 0.5 + usize_to_f64_t(i % 13) * 0.1).collect();
        let v: Vec<f64> = (0..n)
            .map(|i| 0.25 + usize_to_f64_t(i % 7) * 0.05)
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| -0.3 + usize_to_f64_t(i % 11) * 0.04)
            .collect();
        let (mut lu_p, mut inv_p) = (vec![0.0; vals.len()], vec![0.0; n]);
        assert!(factor_ilu0_slabs(
            &plan, pat, &vals, shift, rule, &mut lu_p, &mut inv_p
        ));
        let mut z_p = vec![0.0; n];
        apply_ilu0_slabs(&plan, pat, &lu_p, &inv_p, true, &r, &mut z_p);
        let dp = pdot(n, &r, &v);
        let mut s_p = vec![0.0; n];
        let s2_p = update_s(n, &mut s_p, &r, &v, 0.37);
        let (mut x_p, mut rx_p) = (vec![1.0; n], vec![0.0; n]);
        let r2_p = update_x_r(
            n,
            XrUpdate {
                x: &mut x_p,
                r: &mut rx_p,
                s: &s_p,
                y: &y,
                z: &z_p,
                t: &v,
            },
            0.29,
            0.41,
        );

        let (mut lu_s, mut inv_s) = (vec![0.0; vals.len()], vec![0.0; n]);
        let mut z_s = vec![0.0; n];
        let mut s_s = vec![0.0; n];
        let (mut x_s, mut rx_s) = (vec![1.0; n], vec![0.0; n]);
        let (mut ds, mut s2_s, mut r2_s) = (0.0, 0.0, 0.0);
        rayon::scope(|scope| {
            scope.spawn(|_| {
                assert!(factor_ilu0_slabs(
                    &plan, pat, &vals, shift, rule, &mut lu_s, &mut inv_s
                ));
                apply_ilu0_slabs(&plan, pat, &lu_s, &inv_s, true, &r, &mut z_s);
                ds = pdot(n, &r, &v);
                s2_s = update_s(n, &mut s_s, &r, &v, 0.37);
                r2_s = update_x_r(
                    n,
                    XrUpdate {
                        x: &mut x_s,
                        r: &mut rx_s,
                        s: &s_s,
                        y: &y,
                        z: &z_s,
                        t: &v,
                    },
                    0.29,
                    0.41,
                );
            });
        });
        assert!(
            lu_p.iter()
                .zip(&lu_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            inv_p
                .iter()
                .zip(&inv_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            z_p.iter()
                .zip(&z_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(dp.to_bits(), ds.to_bits());
        assert_eq!(s2_p.to_bits(), s2_s.to_bits());
        assert!(
            s_p.iter()
                .zip(&s_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(r2_p.to_bits(), r2_s.to_bits());
        assert!(
            x_p.iter()
                .zip(&x_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            rx_p.iter()
                .zip(&rx_s)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
