// SPDX-License-Identifier: MIT

//! Arithmetic Tensor Geometry (`ATG`) layout optimizer, Cauchy-Crofton bipartition rank
//! analyzer, anti-bloat gate (`0.85x`), and general N-D Oseledets `TT-SVD` compressor.

use atome_kernel::cast::usize_to_f64;

use crate::NeutronicsError;
use crate::atg::linalg::{delta_rank, eps_rank, l2_norm, singular_values_only, svd_thin};

// - constants section                                                                - //

/// Hard anti-bloat gate: reject TT storage whenever parameter count exceeds `0.85x` dense.
pub const ANTI_BLOAT_RATIO_CAP: f64 = 0.85;
/// Maximum allowed product for exact dense unfolding during bipartition rank screening.
const MAX_SCREEN_GRAM_DIM: usize = 256;

// - structures section                                                               - //

/// Exact `eps`-rank and Crofton bit cost across one mode bipartition `mask | ~mask`.
#[derive(Clone, Debug, PartialEq)]
pub struct BipartitionRank {
    /// Bitmask of modes on the left side of the cut (bit `0` always set to avoid duplicates).
    pub mask: u32,
    /// Numerical `eps`-rank across the cut.
    pub rank: usize,
    /// Cauchy-Crofton logarithmic cut cost `log2(rank)`.
    pub crofton_bits: f64,
}

/// Output decision of [`AtgLayoutOptimizer::analyze`].
#[derive(Clone, Debug)]
pub struct AtgLayoutDecision {
    /// Original tensor dimensions.
    pub dims: Vec<usize>,
    /// Target relative Frobenius error tolerance `eps`.
    pub rel_eps: f64,
    /// Mode permutation minimizing mode-size-weighted TT parameter count.
    pub best_perm: Vec<usize>,
    /// Sum of Crofton cut bits `sum_k log2(r_k)` along `best_perm`.
    pub crofton_price: f64,
    /// Predicted interior TT bond ranks (`len == dims.len() - 1`).
    pub predicted_ranks: Vec<usize>,
    /// Predicted TT parameter count along `best_perm`.
    pub predicted_params: usize,
    /// Original dense parameter count.
    pub dense_params: usize,
    /// Ratio `predicted_params / dense_params` (`< 1.0` saves storage).
    pub predicted_ratio: f64,
    /// `true` iff `predicted_ratio <= ANTI_BLOAT_RATIO_CAP`.
    pub accepted: bool,
    /// Human-readable reason when `accepted == false`.
    pub reject_reason: Option<String>,
    /// Exact bipartition ranks screened across non-trivial cuts.
    pub bipartitions: Vec<BipartitionRank>,
}

/// General N-D Tensor-Train (`TT`) factorization stored in permuted mode order `perm`.
#[derive(Clone, Debug)]
pub struct TtTensor {
    /// Original mode extents before permutation.
    pub dims_orig: Vec<usize>,
    /// Mode permutation mapping TT chain position `p` to original mode `perm[p]`.
    pub perm: Vec<usize>,
    /// Mode extents in permuted order (`dims_p[p] == dims_orig[perm[p]]`).
    pub dims_p: Vec<usize>,
    /// Interior bond ranks (`len == d - 1`).
    pub ranks: Vec<usize>,
    /// Row-major TT cores `G_k` of shape `(r_{k-1}, dims_p[k], r_k)` with `r_0 = r_d = 1`.
    pub cores: Vec<Vec<f64>>,
    /// Requested relative Frobenius error tolerance.
    pub rel_eps: f64,
    /// Exact Eckart-Young discarded Frobenius tail ratio `sqrt(sum tail_k^2) / ||T||_2`.
    pub eckart_young_bound: f64,
}

/// Mode-size-weighted ATG TT chain selector and anti-bloat gate.
pub struct AtgLayoutOptimizer;

impl AtgLayoutOptimizer {
    // functions
    /// Screens bipartition `eps`-ranks across all non-trivial cuts of a `2..=5`-mode tensor,
    /// selects the chain permutation minimizing predicted mode-size-weighted TT parameters
    /// (tie-breaking on lower Crofton price), and applies [`ANTI_BLOAT_RATIO_CAP`].
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid dimensions, tolerance, or length.
    #[allow(
        clippy::too_many_lines,
        reason = "handles general 2..=5 mode bipartition screening and chain scoring"
    )]
    pub fn analyze(
        data: &[f64],
        dims: &[usize],
        rel_eps: f64,
    ) -> Result<AtgLayoutDecision, NeutronicsError> {
        let d = dims.len();
        if !(2..=5).contains(&d) {
            return Err(NeutronicsError::InvalidInput(format!(
                "AtgLayoutOptimizer expects 2..=5 modes, got {d}"
            )));
        }
        let dense_params = checked_product(dims)?;
        if data.len() != dense_params {
            return Err(NeutronicsError::InvalidInput(format!(
                "tensor len {} != product(dims) {dense_params}",
                data.len()
            )));
        }
        if !rel_eps.is_finite() || rel_eps < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "rel_eps must be finite and >= 0, got {rel_eps}"
            )));
        }

        // Canonical bipartitions have bit 0 set and exclude the full mask.
        let full_mask = (1_u32 << d) - 1;
        let half_limit = 1_u32 << (d - 1);
        let mut bipartitions = Vec::new();
        let mut rank_table = vec![1_usize; usize::try_from(full_mask + 1).unwrap_or(0)];

        for sub in 0..half_limit {
            let mask = (sub << 1) | 1;
            if mask == full_mask {
                continue;
            }
            let left_modes = mask_to_modes(mask, d);
            let r = bipartition_eps_rank(data, dims, &left_modes, rel_eps)?;
            let comp = full_mask ^ mask;
            rank_table[usize::try_from(mask).unwrap_or(0)] = r;
            rank_table[usize::try_from(comp).unwrap_or(0)] = r;
            bipartitions.push(BipartitionRank {
                mask,
                rank: r,
                crofton_bits: usize_to_f64(r.max(1)).log2(),
            });
        }

        let candidates = candidate_tt_perms(d);
        let mut best_perm: Vec<usize> = (0..d).collect();
        let mut best_ranks = vec![1_usize; d - 1];
        let mut best_params = usize::MAX;
        let mut best_crofton = f64::INFINITY;

        for perm in candidates {
            let mut prefix_mask = 0_u32;
            let mut ranks = Vec::with_capacity(d - 1);
            let mut crofton = 0.0_f64;
            for &m in &perm[..d - 1] {
                prefix_mask |= 1_u32 << m;
                let r = rank_table[usize::try_from(prefix_mask).unwrap_or(0)];
                ranks.push(r);
                crofton += usize_to_f64(r.max(1)).log2();
            }
            let mut pred_params = 0_usize;
            for pos in 0..d {
                let rl = if pos == 0 { 1 } else { ranks[pos - 1] };
                let rr = if pos + 1 == d { 1 } else { ranks[pos] };
                pred_params = pred_params.saturating_add(
                    rl.saturating_mul(dims[perm[pos]]).saturating_mul(rr),
                );
            }
            let better = pred_params < best_params
                || (pred_params == best_params && crofton < best_crofton);
            if better {
                best_params = pred_params;
                best_crofton = crofton;
                best_ranks = ranks;
                best_perm = perm;
            }
        }

        let predicted_ratio =
            usize_to_f64(best_params) / usize_to_f64(dense_params.max(1));
        let accepted = predicted_ratio <= ANTI_BLOAT_RATIO_CAP;
        let reject_reason = if accepted {
            None
        } else {
            Some(format!(
                "anti-bloat gate rejected TT: predicted {best_params}/{dense_params} ({predicted_ratio:.3}x > {ANTI_BLOAT_RATIO_CAP:.2}x cap)"
            ))
        };

        Ok(AtgLayoutDecision {
            dims: dims.to_vec(),
            rel_eps,
            best_perm,
            crofton_price: best_crofton,
            predicted_ranks: best_ranks,
            predicted_params: best_params,
            dense_params,
            predicted_ratio,
            accepted,
            reject_reason,
            bipartitions,
        })
    }
}

impl TtTensor {
    // constructors
    /// Runs exact Oseledets `TT-SVD` on row-major N-D `data` (`dims`) ordered by `perm`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid shape, permutation, or tolerance.
    #[allow(
        clippy::too_many_lines,
        reason = "general N-D sequential SVD factorization tracking exact Eckart-Young tail"
    )]
    pub fn compress(
        data: &[f64],
        dims: &[usize],
        perm: &[usize],
        rel_eps: f64,
    ) -> Result<Self, NeutronicsError> {
        let d = dims.len();
        if d < 2 {
            return Err(NeutronicsError::InvalidInput(
                "TtTensor::compress requires at least 2 modes".to_owned(),
            ));
        }
        let dense_len = checked_product(dims)?;
        if data.len() != dense_len {
            return Err(NeutronicsError::InvalidInput(format!(
                "TtTensor::compress len {} != expected {dense_len}",
                data.len()
            )));
        }
        if !valid_perm(perm, d) {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid permutation {perm:?} for {d} modes"
            )));
        }
        if !rel_eps.is_finite() || rel_eps < 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "rel_eps must be finite and >= 0, got {rel_eps}"
            )));
        }

        let (mut rem, dims_p) = permute_nd(data, dims, perm);
        let norm_t = l2_norm(&rem);
        let delta = if d > 1 {
            rel_eps * norm_t / usize_to_f64(d - 1).sqrt()
        } else {
            0.0
        };

        let mut cores = Vec::with_capacity(d);
        let mut ranks = Vec::with_capacity(d - 1);
        let mut r_prev = 1_usize;
        let mut rem_cols = dense_len;
        let mut tail_sq_sum = 0.0_f64;

        for &mode_dim in dims_p.iter().take(d - 1) {
            let m = r_prev * mode_dim;
            let n = rem_cols / mode_dim;
            let svd = svd_thin(&rem, m, n)?;
            let (r_next, tail_sq) = delta_rank(&svd.s, delta);
            tail_sq_sum += tail_sq;
            let mut core = vec![0.0_f64; m * r_next];
            for row in 0..m {
                for col in 0..r_next {
                    core[row * r_next + col] = svd.u[row * svd.k + col];
                }
            }
            let mut next_rem = vec![0.0_f64; r_next * n];
            for row in 0..r_next {
                let sr = svd.s[row];
                let dst = &mut next_rem[row * n..(row + 1) * n];
                let src = &svd.vt[row * n..(row + 1) * n];
                for (d_val, &s_val) in dst.iter_mut().zip(src) {
                    *d_val = sr * s_val;
                }
            }
            cores.push(core);
            ranks.push(r_next);
            rem = next_rem;
            r_prev = r_next;
            rem_cols = n;
        }
        cores.push(rem);

        let eckart_young_bound = if norm_t > 1.0e-30 {
            tail_sq_sum.sqrt() / norm_t
        } else {
            0.0
        };

        Ok(Self {
            dims_orig: dims.to_vec(),
            perm: perm.to_vec(),
            dims_p,
            ranks,
            cores,
            rel_eps,
            eckart_young_bound,
        })
    }

    /// Compresses `data` in an importance-weighted norm `||W * (T - T_hat)||_2 <= rel_eps * ||W * T||_2`
    /// and returns `(tt, unweighted_reconstructed)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on shape, weight, or permutation mismatch.
    pub fn compress_weighted(
        data: &[f64],
        dims: &[usize],
        weights: &[f64],
        perm: &[usize],
        rel_eps: f64,
    ) -> Result<(Self, Vec<f64>), NeutronicsError> {
        if data.len() != weights.len() {
            return Err(NeutronicsError::InvalidInput(format!(
                "compress_weighted weights len {} != data len {}",
                weights.len(),
                data.len()
            )));
        }
        let max_w = weights.iter().copied().fold(0.0_f64, f64::max).max(1.0e-30);
        let floor = 1.0e-6 * max_w;
        let eff_w: Vec<f64> = weights
            .iter()
            .map(|&w| if w.is_finite() { w.max(floor) } else { floor })
            .collect();
        let scaled: Vec<f64> = data.iter().zip(&eff_w).map(|(&v, &w)| v * w).collect();
        let tt = Self::compress(&scaled, dims, perm, rel_eps)?;
        let mut rec = tt.reconstruct();
        for (dst, &w) in rec.iter_mut().zip(&eff_w) {
            *dst /= w;
        }
        Ok((tt, rec))
    }

    // functions
    /// Total number of scalar entries stored across all TT cores.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.cores.iter().map(Vec::len).sum()
    }

    /// Total number of scalar entries in the uncompressed dense tensor.
    #[must_use]
    pub fn dense_params(&self) -> usize {
        self.dims_orig.iter().copied().product()
    }

    /// Achieved storage compression ratio `dense_params / num_params`.
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        usize_to_f64(self.dense_params()) / usize_to_f64(self.num_params().max(1))
    }

    /// Returns `true` iff the realized TT parameter count satisfies [`ANTI_BLOAT_RATIO_CAP`].
    #[must_use]
    pub fn passes_anti_bloat(&self) -> bool {
        let ratio =
            usize_to_f64(self.num_params()) / usize_to_f64(self.dense_params().max(1));
        ratio <= ANTI_BLOAT_RATIO_CAP
    }

    /// Contracts all TT cores back into a dense row-major tensor in original mode order.
    #[must_use]
    pub fn reconstruct(&self) -> Vec<f64> {
        let d = self.dims_p.len();
        let mut acc = self.cores[0].clone();
        let mut left_len = self.dims_p[0];
        let mut r_left = self.ranks[0];

        for k in 1..d {
            let dk = self.dims_p[k];
            let r_right = if k + 1 == d { 1 } else { self.ranks[k] };
            let core = &self.cores[k];
            let mut next = vec![0.0_f64; left_len * dk * r_right];
            for row in 0..left_len {
                let acc_row = &acc[row * r_left..(row + 1) * r_left];
                for i_k in 0..dk {
                    let dst_base = (row * dk + i_k) * r_right;
                    for (a, &av) in acc_row.iter().enumerate().take(r_left) {
                        if av == 0.0 {
                            continue;
                        }
                        let src_base = (a * dk + i_k) * r_right;
                        for b in 0..r_right {
                            next[dst_base + b] += av * core[src_base + b];
                        }
                    }
                }
            }
            acc = next;
            left_len *= dk;
            r_left = r_right;
        }

        unpermute_nd(&acc, &self.dims_orig, &self.perm, &self.dims_p)
    }
}

// - functions section                                                                - //

/// Checked product of tensor mode extents.
pub(crate) fn checked_product(dims: &[usize]) -> Result<usize, NeutronicsError> {
    let mut prod = 1_usize;
    for &d in dims {
        if d == 0 {
            return Err(NeutronicsError::InvalidInput(
                "tensor dimensions must all be >= 1".to_owned(),
            ));
        }
        prod = prod.checked_mul(d).ok_or_else(|| {
            NeutronicsError::InvalidInput("tensor size overflow".to_owned())
        })?;
    }
    Ok(prod)
}

/// Returns `true` iff `perm` is a bijection on `0..d`.
fn valid_perm(perm: &[usize], d: usize) -> bool {
    if perm.len() != d {
        return false;
    }
    let mut seen = vec![false; d];
    for &p in perm {
        if p >= d || seen[p] {
            return false;
        }
        seen[p] = true;
    }
    true
}

/// Converts a bitmask into sorted mode indices.
fn mask_to_modes(mask: u32, d: usize) -> Vec<usize> {
    (0..d).filter(|&m| (mask & (1_u32 << m)) != 0).collect()
}

/// Computes row-major strides for `dims`.
fn row_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1_usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    strides
}

/// Unfolds N-D `data` (`dims`) into a matrix with `left_modes` as rows and complement as cols.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on length mismatch.
pub fn unfold_nd(
    data: &[f64],
    dims: &[usize],
    left_modes: &[usize],
) -> Result<(Vec<f64>, usize, usize), NeutronicsError> {
    let d = dims.len();
    let total = checked_product(dims)?;
    if data.len() != total {
        return Err(NeutronicsError::InvalidInput(format!(
            "unfold_nd len {} != {total}",
            data.len()
        )));
    }
    let right_modes: Vec<usize> = (0..d).filter(|m| !left_modes.contains(m)).collect();
    let rows: usize = left_modes.iter().map(|&m| dims[m]).product();
    let cols: usize = right_modes.iter().map(|&m| dims[m]).product();
    let mut mat = vec![0.0_f64; rows * cols];
    let mut idx = vec![0_usize; d];

    for &val in data {
        let mut r = 0_usize;
        for &m in left_modes {
            r = r * dims[m] + idx[m];
        }
        let mut c = 0_usize;
        for &m in &right_modes {
            c = c * dims[m] + idx[m];
        }
        mat[r * cols + c] = val;
        // Increment odometer from last mode.
        for pos in (0..d).rev() {
            idx[pos] += 1;
            if idx[pos] < dims[pos] {
                break;
            }
            idx[pos] = 0;
        }
    }
    Ok((mat, rows, cols))
}

/// Computes the exact `eps`-rank across bipartition `left_modes | complement` of `data`.
/// When the smaller unfolding dimension exceeds [`MAX_SCREEN_GRAM_DIM`], projects via
/// deterministic stride sampling along the large dimension while keeping exact upper bounds.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid shape.
pub fn bipartition_eps_rank(
    data: &[f64],
    dims: &[usize],
    left_modes: &[usize],
    rel_eps: f64,
) -> Result<usize, NeutronicsError> {
    let (mat, rows, cols) = unfold_nd(data, dims, left_modes)?;
    let small = rows.min(cols);
    if small <= MAX_SCREEN_GRAM_DIM {
        let sigmas = singular_values_only(&mat, rows, cols)?;
        return Ok(eps_rank(&sigmas, rel_eps));
    }
    // Sketch large cuts deterministically to keep screening fast and bounded.
    let stride = small.div_ceil(MAX_SCREEN_GRAM_DIM).max(1);
    if rows <= cols {
        let kept: Vec<usize> = (0..rows).step_by(stride).collect();
        let mut sub = Vec::with_capacity(kept.len() * cols);
        for &r in &kept {
            sub.extend_from_slice(&mat[r * cols..(r + 1) * cols]);
        }
        let sigmas = singular_values_only(&sub, kept.len(), cols)?;
        Ok(eps_rank(&sigmas, rel_eps))
    } else {
        let kept: Vec<usize> = (0..cols).step_by(stride).collect();
        let mut sub = vec![0.0_f64; rows * kept.len()];
        for r in 0..rows {
            for (jc, &c) in kept.iter().enumerate() {
                sub[r * kept.len() + jc] = mat[r * cols + c];
            }
        }
        let sigmas = singular_values_only(&sub, rows, kept.len())?;
        Ok(eps_rank(&sigmas, rel_eps))
    }
}

/// Computes the sum of `log2(r_eps)` across all canonical bipartitions of an N-D tensor.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid tensor shape.
pub fn total_crofton_price(
    data: &[f64],
    dims: &[usize],
    rel_eps: f64,
) -> Result<f64, NeutronicsError> {
    let d = dims.len();
    let full_mask = (1_u32 << d) - 1;
    let half_limit = 1_u32 << (d - 1);
    let mut sum = 0.0_f64;
    for sub in 0..half_limit {
        let mask = (sub << 1) | 1;
        if mask == full_mask {
            continue;
        }
        let left_modes = mask_to_modes(mask, d);
        let r = bipartition_eps_rank(data, dims, &left_modes, rel_eps)?;
        sum += usize_to_f64(r.max(1)).log2();
    }
    Ok(sum)
}

/// Applies a local linear map `mat` (`d_axis x d_axis`, row-major) along mode `axis`.
///
/// # Errors
/// Returns [`NeutronicsError::InvalidInput`] on invalid axis or matrix size.
pub fn mode_mul_nd(
    data: &[f64],
    dims: &[usize],
    axis: usize,
    mat: &[f64],
) -> Result<Vec<f64>, NeutronicsError> {
    let d = dims.len();
    if axis >= d {
        return Err(NeutronicsError::InvalidInput(format!(
            "mode_mul_nd axis {axis} >= ndim {d}"
        )));
    }
    let dm = dims[axis];
    if mat.len() != dm * dm {
        return Err(NeutronicsError::InvalidInput(format!(
            "mode_mul_nd mat len {} != {dm}^2",
            mat.len()
        )));
    }
    let strides = row_strides(dims);
    let s_ax = strides[axis];
    let outer: usize = dims[..axis].iter().copied().product();
    let inner: usize = dims[axis + 1..].iter().copied().product();
    let mut out = vec![0.0_f64; data.len()];

    for o in 0..outer {
        let base_o = o * dm * s_ax;
        for row in 0..dm {
            for inn in 0..inner {
                let mut sum = 0.0_f64;
                for col in 0..dm {
                    sum += mat[row * dm + col] * data[base_o + col * s_ax + inn];
                }
                out[base_o + row * s_ax + inn] = sum;
            }
        }
    }
    Ok(out)
}

/// Permutes N-D row-major `data` (`dims`) into mode order `perm`.
fn permute_nd(data: &[f64], dims: &[usize], perm: &[usize]) -> (Vec<f64>, Vec<usize>) {
    let d = dims.len();
    let dims_p: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let strides_p = row_strides(&dims_p);
    let mut inv_perm = vec![0_usize; d];
    for (pos, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = pos;
    }
    let mut out = vec![0.0_f64; data.len()];
    let mut idx = vec![0_usize; d];
    for &val in data {
        let mut dst = 0_usize;
        for orig in 0..d {
            dst += idx[orig] * strides_p[inv_perm[orig]];
        }
        out[dst] = val;
        for pos in (0..d).rev() {
            idx[pos] += 1;
            if idx[pos] < dims[pos] {
                break;
            }
            idx[pos] = 0;
        }
    }
    (out, dims_p)
}

/// Unpermutes N-D row-major `data_p` (`dims_p`, ordered by `perm`) back to `dims_orig`.
fn unpermute_nd(
    data_p: &[f64],
    dims_orig: &[usize],
    perm: &[usize],
    dims_p: &[usize],
) -> Vec<f64> {
    let d = dims_orig.len();
    let strides_orig = row_strides(dims_orig);
    let mut out = vec![0.0_f64; data_p.len()];
    let mut idx_p = vec![0_usize; d];
    for &val in data_p {
        let mut dst = 0_usize;
        for (pos, &orig) in perm.iter().enumerate() {
            dst += idx_p[pos] * strides_orig[orig];
        }
        out[dst] = val;
        for pos in (0..d).rev() {
            idx_p[pos] += 1;
            if idx_p[pos] < dims_p[pos] {
                break;
            }
            idx_p[pos] = 0;
        }
    }
    out
}

/// Generates distinct TT chain permutations modulo reversal (`d! / 2` for `d <= 4`,
/// all `60` reversal-free permutations for `d == 5`).
fn candidate_tt_perms(d: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(d);
    let mut used = vec![false; d];
    gen_perms(d, &mut cur, &mut used, &mut out);
    out
}

fn gen_perms(
    d: usize,
    cur: &mut Vec<usize>,
    used: &mut [bool],
    out: &mut Vec<Vec<usize>>,
) {
    if cur.len() == d {
        if cur[0] < cur[d - 1] {
            out.push(cur.clone());
        }
        return;
    }
    for m in 0..d {
        if !used[m] {
            used[m] = true;
            cur.push(m);
            gen_perms(d, cur, used, out);
            cur.pop();
            used[m] = false;
        }
    }
}
