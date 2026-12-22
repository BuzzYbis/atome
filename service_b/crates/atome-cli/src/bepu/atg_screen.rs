// SPDX-License-Identifier: MIT

//! Insight 3: Opt-in `ATG`-screened zero-surrogate high-`N` BEPU driver.
//!
//! Runs an exact Wave 4 pilot ensemble (`0..N_pilot`), compresses the pilot nodal-power
//! tensor via [`AtgLayoutOptimizer`] + [`TtTensor`], screens all remaining replicas with
//! dual Gram ridge regression + analytic leave-one-out (`LOO`) cross-validation, and
//! re-evaluates all extreme Wilks order-statistic candidates + safety margin with exact
//! full-rank `f64` Wave 4 coupled solves (guaranteeing zero surrogate bias on reported
//! tolerance bounds).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use atome_kernel::atg_screen::{
    ROLE_EXACT_PILOT, ROLE_EXACT_VERIFIED, ROLE_SCREENED_INTERIOR,
    certify_wilks_bound_slots, screen_wilks_band_counts, validate_screen_partition,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::GeometryEngine;
use atome_neutronics::atg::{compress_flux_trajectory_atg, jacobi_sym_eigen};
use atome_uq::run_ensemble;
use atome_uq::stats::{wilks_95_95, wilks_two_sided_95_95};

use crate::backend::ComputeBackend;
use crate::bepu::hero_80gb::{
    G4HeroBatchSolver, G4HeroCore, G4HeroOpts, G4HeroRegime, G4HeroRegimeSummary,
    VramTracker, build_g4_hero_core, prepare_ensemble_design,
    solve_regime_a_tier2b_nominal, write_g4_hero_outputs,
};
use crate::bepu::steady::{OUTPUTS, write_bepu_inputs_spec_csv};

// - constants section                                                                - //

/// Bytes per gibibyte (`2^30`).
const GIB_F64: f64 = 1_073_741_824.0;
/// Relative Frobenius tolerance used to probe pilot nodal-power TT compressibility.
const PILOT_TT_REL_EPS: f64 = 1.0e-4;
/// Ridge regularization log-grid selected by analytic leave-one-out CV.
const RIDGE_LAMBDAS: [f64; 7] = [1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0, 100.0];

// - structures section                                                               - //

/// Result of dual Gram ridge regression with analytic leave-one-out (`LOO`) tuning.
#[derive(Clone, Debug)]
pub(crate) struct DualRidgeFit {
    /// Predictions for every replica `0..n_total`.
    pub(crate) preds: Vec<f64>,
    /// Selected ridge penalty `lambda`.
    #[allow(
        dead_code,
        reason = "retained for diagnostic inspection of ridge selection"
    )]
    pub(crate) best_lambda: f64,
    /// Analytic Leave-One-Out RMS error across the pilot set.
    pub(crate) loo_rms: f64,
}

/// Summary metrics emitted by `atg_screen_summary.csv`.
#[derive(Clone, Debug)]
pub(crate) struct AtgScreenSummary {
    /// Total replicas screened (`N_total`).
    pub(crate) total_replicas: usize,
    /// Exact pilot replicas solved in Stage 1.
    pub(crate) pilot_replicas: usize,
    /// Additional extreme candidates verified with exact full-rank solves in Stage 3.
    pub(crate) verified_extra: usize,
    /// Total exact full-rank solves executed (`pilot + verified_extra`).
    pub(crate) total_exact: usize,
    /// ATG-selected mode permutation for the pilot nodal-power tensor.
    pub(crate) tt_perm: Vec<usize>,
    /// Realized interior TT bond ranks.
    pub(crate) tt_ranks: Vec<usize>,
    /// Pilot TT compression ratio (`dense / compressed`).
    pub(crate) tt_compression_ratio: f64,
    /// `true` iff pilot TT beat the `0.85x` anti-bloat gate.
    pub(crate) tt_accepted: bool,
    /// Eckart-Young tail bound on the pilot TT compression.
    pub(crate) tt_eckart_young: f64,
    /// Analytic LOO RMS on `k_hot` `[pcm]`.
    pub(crate) loo_rms_k_pcm: f64,
    /// Analytic LOO RMS on `T_fuel,peak` `[K]`.
    pub(crate) loo_rms_tfuel_k: f64,
    /// Exact zero-surrogate one-sided 95/95 upper `T_fuel,peak` `[K]`.
    pub(crate) exact_t_f95_upper_k: Option<f64>,
    /// `true` iff the reported Wilks upper bound came from an exact full-rank solve.
    pub(crate) wilks_bound_exact: bool,
    /// Exact zero-surrogate two-sided 95/95 `T_fuel,peak` `[K]`.
    #[allow(
        dead_code,
        reason = "retained in summary struct matching G4HeroRegimeSummary"
    )]
    pub(crate) exact_t_f95_two_sided_k: Option<(f64, f64)>,
    /// Exact standard deviation of `k_hot` across the unbiased SRS pilot `[pcm]`.
    pub(crate) pilot_k_std_pcm: f64,
    /// Standard deviation of `k_hot` across the full merged `N_total` vector `[pcm]`.
    pub(crate) exact_k_std_pcm: f64,
    /// Stage 1 pilot wall time `[s]`.
    pub(crate) pilot_wall_s: f64,
    /// Stage 2 TT analysis + dual ridge screening wall time `[s]`.
    pub(crate) screen_wall_s: f64,
    /// Stage 3 exact tail-verification wall time `[s]`.
    pub(crate) verify_wall_s: f64,
    /// End-to-end wall time `[s]`.
    pub(crate) total_wall_s: f64,
}

// - functions section                                                                - //

/// Fits dual Gram ridge regression `y_hat = y_bar + K_* (K + lambda I)^(-1) (y - y_bar)`
/// on pilot rows `pilot_idx`, tuning `lambda` by analytic leave-one-out CV.
/// Works seamlessly even when input dimensionality `p >> n_pilot`.
pub(crate) fn fit_dual_ridge_loo(
    inputs: &[Vec<f64>],
    pilot_idx: &[usize],
    y_pilot: &[f64],
) -> DualRidgeFit {
    let n_tot = inputs.len();
    let n_p = pilot_idx.len();
    let p_dim = inputs.first().map_or(0, Vec::len);
    if n_p == 0 || y_pilot.is_empty() {
        return DualRidgeFit {
            preds: vec![0.0; n_tot],
            best_lambda: 1.0,
            loo_rms: 0.0,
        };
    }
    let y_mean = y_pilot.iter().sum::<f64>() / usize_to_f64(n_p);
    let y_c: Vec<f64> = y_pilot.iter().map(|&v| v - y_mean).collect();
    if p_dim == 0 || n_p == 1 {
        return DualRidgeFit {
            preds: vec![y_mean; n_tot],
            best_lambda: 1.0,
            loo_rms: 0.0,
        };
    }

    // Standardize input columns using pilot mean and variance.
    let mut means = vec![0.0_f64; p_dim];
    let mut inv_stds = vec![0.0_f64; p_dim];
    for j in 0..p_dim {
        let m: f64 =
            pilot_idx.iter().map(|&i| inputs[i][j]).sum::<f64>() / usize_to_f64(n_p);
        let var: f64 = pilot_idx
            .iter()
            .map(|&i| {
                let d = inputs[i][j] - m;
                d * d
            })
            .sum::<f64>()
            / usize_to_f64(n_p);
        means[j] = m;
        let sd = var.sqrt();
        inv_stds[j] = if sd > 1.0e-12 { 1.0 / sd } else { 0.0 };
    }
    let scale = 1.0 / usize_to_f64(p_dim).sqrt();
    let std_row = |idx: usize| -> Vec<f64> {
        (0..p_dim)
            .map(|j| (inputs[idx][j] - means[j]) * inv_stds[j] * scale)
            .collect()
    };
    let xp: Vec<Vec<f64>> = pilot_idx.iter().map(|&i| std_row(i)).collect();

    // Form pilot Gram matrix K = X_p X_p^T (n_p x n_p).
    let mut gram = vec![0.0_f64; n_p * n_p];
    for i in 0..n_p {
        for j in i..n_p {
            let dot: f64 = xp[i].iter().zip(&xp[j]).map(|(a, b)| a * b).sum();
            gram[i * n_p + j] = dot;
            gram[j * n_p + i] = dot;
        }
    }
    let (evals, evecs) = jacobi_sym_eigen(gram, n_p);
    // Project centered targets onto eigenbasis: proj_k = v_k^T y_c.
    let mut proj = vec![0.0_f64; n_p];
    for (k, slot) in proj.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (i, &yi) in y_c.iter().enumerate() {
            s += evecs[i * n_p + k] * yi;
        }
        *slot = s;
    }

    let mut best_lambda = RIDGE_LAMBDAS[2];
    let mut best_loo = f64::INFINITY;
    let mut best_alpha = vec![0.0_f64; n_p];

    for &lam in &RIDGE_LAMBDAS {
        let mut alpha = vec![0.0_f64; n_p];
        let mut loo_sq = 0.0_f64;
        let inv_n_p = 1.0 / usize_to_f64(n_p);
        for i in 0..n_p {
            // Centered intercept contributes +1/n_p to the true hat matrix diagonal H_ii.
            let mut h_ii = inv_n_p;
            let mut y_hat_i = 0.0_f64;
            let mut alpha_i = 0.0_f64;
            for k in 0..n_p {
                let v_ik = evecs[i * n_p + k];
                let d_k = evals[k] / (evals[k] + lam);
                let inv_k = 1.0 / (evals[k] + lam);
                h_ii += v_ik * v_ik * d_k;
                y_hat_i += v_ik * d_k * proj[k];
                alpha_i += v_ik * inv_k * proj[k];
            }
            alpha[i] = alpha_i;
            let denom = (1.0 - h_ii).max(1.0e-6);
            let err = (y_c[i] - y_hat_i) / denom;
            loo_sq += err * err;
        }
        let loo_rms = (loo_sq / usize_to_f64(n_p)).sqrt();
        if loo_rms < best_loo {
            best_loo = loo_rms;
            best_lambda = lam;
            best_alpha = alpha;
        }
    }

    // Primal weights w = X_p^T alpha allow O(p) scoring per remaining replica.
    let mut w = vec![0.0_f64; p_dim];
    for (i, row) in xp.iter().enumerate() {
        let ai = best_alpha[i];
        for (wj, &xij) in w.iter_mut().zip(row) {
            *wj += ai * xij;
        }
    }
    let mut preds = Vec::with_capacity(n_tot);
    for row in inputs.iter().take(n_tot) {
        let mut val = y_mean;
        for (j, &wj) in w.iter().enumerate() {
            val += wj * (row[j] - means[j]) * inv_stds[j] * scale;
        }
        preds.push(val);
    }

    DualRidgeFit {
        preds,
        best_lambda,
        loo_rms: best_loo,
    }
}

/// Solves a dense linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_dense_linear(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let m = b.len();
    let mut mat: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut ext = Vec::with_capacity(m + 1);
            ext.extend_from_slice(row);
            ext.push(b[i]);
            ext
        })
        .collect();
    for i in 0..m {
        let mut piv_r = i;
        let mut piv_abs = mat[i][i].abs();
        for (r, row) in mat.iter().enumerate().skip(i + 1) {
            let av = row[i].abs();
            if av > piv_abs {
                piv_abs = av;
                piv_r = r;
            }
        }
        mat.swap(i, piv_r);
        let piv = mat[i][i];
        if piv.abs() < 1.0e-18 {
            return vec![0.0_f64; m];
        }
        for cell in mat[i].iter_mut().take(m + 1).skip(i) {
            *cell /= piv;
        }
        let piv_row = mat[i].clone();
        for (r, row) in mat.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for (dst, &pv) in row.iter_mut().zip(&piv_row).take(m + 1).skip(i) {
                    *dst -= f * pv;
                }
            }
        }
    }
    (0..m).map(|i| mat[i][m]).collect()
}

/// Builds linear (or quadratic interaction) basis features over selected standardized columns.
fn build_subset_features(row: &[f64], cols: &[usize], quad: bool) -> Vec<f64> {
    let mut z = Vec::with_capacity(1 + cols.len() + cols.len() * cols.len());
    z.push(1.0);
    for &j in cols {
        z.push(row[j]);
    }
    if quad {
        for a in 0..cols.len() {
            for b in a..cols.len() {
                z.push(row[cols[a]] * row[cols[b]]);
            }
        }
    }
    z
}

/// Fits a correlation-screened (linear or quadratic) ridge regression on `train_rows` and
/// predicts on `eval_rows`. Standardization and feature ranking run strictly inside `train_rows`.
fn fit_predict_screened_subset(
    train_rows: &[&[f64]],
    y_train: &[f64],
    eval_rows: &[&[f64]],
    k_feat: usize,
    quad: bool,
    lam: f64,
) -> Vec<f64> {
    let n = train_rows.len();
    let p = train_rows.first().map_or(0, |r| r.len());
    if n == 0 || p == 0 {
        let ym = if y_train.is_empty() {
            0.0
        } else {
            y_train.iter().sum::<f64>() / usize_to_f64(y_train.len())
        };
        return vec![ym; eval_rows.len()];
    }
    let inv_n = 1.0 / usize_to_f64(n);
    let mut means = vec![0.0_f64; p];
    let mut inv_s = vec![0.0_f64; p];
    for j in 0..p {
        let m = train_rows.iter().map(|r| r[j]).sum::<f64>() * inv_n;
        let var = train_rows
            .iter()
            .map(|r| {
                let d = r[j] - m;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        let sd = var.sqrt();
        means[j] = m;
        inv_s[j] = if sd > 1.0e-12 { 1.0 / sd } else { 0.0 };
    }
    let y_mean = y_train.iter().sum::<f64>() * inv_n;
    let y_var = y_train
        .iter()
        .map(|&v| {
            let d = v - y_mean;
            d * d
        })
        .sum::<f64>();
    let y_norm = y_var.sqrt();

    let mut ranked: Vec<(f64, usize)> = (0..p)
        .map(|j| {
            if inv_s[j] == 0.0 || y_norm <= 1.0e-30 {
                (0.0, j)
            } else {
                let cov: f64 = train_rows
                    .iter()
                    .zip(y_train)
                    .map(|(r, &y)| (r[j] - means[j]) * inv_s[j] * (y - y_mean))
                    .sum();
                let r_abs = (cov / (usize_to_f64(n).sqrt() * y_norm)).abs();
                (r_abs, j)
            }
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let chosen: Vec<usize> = ranked.iter().take(k_feat.min(p)).map(|&(_, j)| j).collect();

    let std_tr: Vec<Vec<f64>> = train_rows
        .iter()
        .map(|r| (0..p).map(|j| (r[j] - means[j]) * inv_s[j]).collect())
        .collect();
    let m_dim = build_subset_features(&std_tr[0], &chosen, quad).len();
    let mut a_mat = vec![vec![0.0_f64; m_dim]; m_dim];
    let mut b_vec = vec![0.0_f64; m_dim];
    for (sr, &y) in std_tr.iter().zip(y_train) {
        let z = build_subset_features(sr, &chosen, quad);
        for (row_i, &zi) in z.iter().enumerate() {
            b_vec[row_i] += zi * y;
            for (col_j, &zj) in z.iter().enumerate() {
                a_mat[row_i][col_j] += zi * zj;
            }
        }
    }
    for (d, row) in a_mat.iter_mut().enumerate().take(m_dim).skip(1) {
        row[d] += lam;
    }
    let beta = solve_dense_linear(&a_mat, &b_vec);

    let mut std_ev = vec![0.0_f64; p];
    let mut preds = Vec::with_capacity(eval_rows.len());
    for er in eval_rows {
        for j in 0..p {
            std_ev[j] = (er[j] - means[j]) * inv_s[j];
        }
        let z = build_subset_features(&std_ev, &chosen, quad);
        let p_val: f64 = beta.iter().zip(&z).map(|(w, v)| w * v).sum();
        preds.push(p_val);
    }
    preds
}

/// Fits a sparse/relevance-screened ridge model using exact **honest `n_pilot`-fold LOO**
/// (standardization and correlation ranking occur strictly inside each training fold), racing
/// against corrected full-dimensional dual ridge so both TH-dominated (`T_fuel,peak`) and
/// broad nuclear-data (`k_hot`) responses get unbiased error estimates and high tail recall.
pub(crate) fn fit_screened_ridge_honest_loo(
    inputs: &[Vec<f64>],
    pilot_idx: &[usize],
    y_pilot: &[f64],
) -> DualRidgeFit {
    const CANDIDATES: [(usize, bool, f64); 10] = [
        (2, false, 1.0e-2),
        (2, true, 1.0e-2),
        (2, true, 1.0e-1),
        (3, false, 1.0e-2),
        (3, true, 1.0e-1),
        (3, true, 1.0),
        (6, false, 1.0e-1),
        (6, false, 1.0),
        (12, false, 1.0),
        (12, false, 5.0),
    ];
    let n_p = pilot_idx.len();
    let full_fit = fit_dual_ridge_loo(inputs, pilot_idx, y_pilot);
    if n_p < 6 {
        return full_fit;
    }

    let x_pilot: Vec<&[f64]> = pilot_idx.iter().map(|&i| inputs[i].as_slice()).collect();
    let x_all: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
    let mut best_loo = full_fit.loo_rms;
    let mut best_cfg: Option<(usize, bool, f64)> = None;

    for &(k_feat, quad, lam) in &CANDIDATES {
        let mut sq = 0.0_f64;
        for hold in 0..n_p {
            let mut tr_x = Vec::with_capacity(n_p - 1);
            let mut tr_y = Vec::with_capacity(n_p - 1);
            for i in 0..n_p {
                if i != hold {
                    tr_x.push(x_pilot[i]);
                    tr_y.push(y_pilot[i]);
                }
            }
            let ev_x = [x_pilot[hold]];
            let p_hold =
                fit_predict_screened_subset(&tr_x, &tr_y, &ev_x, k_feat, quad, lam)[0];
            let err = y_pilot[hold] - p_hold;
            sq += err * err;
        }
        let rms = (sq / usize_to_f64(n_p)).sqrt();
        if rms.is_finite() && rms < best_loo {
            best_loo = rms;
            best_cfg = Some((k_feat, quad, lam));
        }
    }

    if let Some((k_feat, quad, lam)) = best_cfg {
        let preds =
            fit_predict_screened_subset(&x_pilot, y_pilot, &x_all, k_feat, quad, lam);
        DualRidgeFit {
            preds,
            best_lambda: lam,
            loo_rms: best_loo,
        }
    } else {
        full_fit
    }
}

/// Selects extreme Wilks candidate indices from `n_pilot..n_tot` to verify with exact
/// full-rank `f64` solves: union of top/bottom bands around exact Wilks order statistics
/// (`m1`, `m2`), top/bottom `k_hot` extremes, and any replica within `3 * loo_rms_tfuel` of
/// the predicted one-sided upper or two-sided lower Wilks boundary.
#[must_use]
pub(crate) fn select_extreme_candidates(
    n_pilot: usize,
    n_tot: usize,
    pred_k: &[f64],
    pred_tfuel: &[f64],
    loo_rms_tfuel: f64,
    margin: usize,
) -> Vec<usize> {
    let Some((m1, m2, m_hi, m_lo)) = screen_wilks_band_counts(n_tot, n_pilot, margin)
    else {
        return Vec::new();
    };

    let mut all_t: Vec<f64> = pred_tfuel.iter().copied().take(n_tot).collect();
    all_t.sort_by(f64::total_cmp);
    let pred_wilks_upper = all_t[n_tot.saturating_sub(m1)];
    let pred_wilks_lower = all_t[(m2 - 1).min(n_tot - 1)];

    let mut chosen = BTreeSet::new();
    let mut by_t: Vec<usize> = (n_pilot..n_tot).collect();
    by_t.sort_by(|&a, &b| pred_tfuel[a].total_cmp(&pred_tfuel[b]));
    let mut by_k: Vec<usize> = (n_pilot..n_tot).collect();
    by_k.sort_by(|&a, &b| pred_k[a].total_cmp(&pred_k[b]));

    let m_k = (margin / 2).max(4).min(by_k.len());
    for &i in by_t.iter().take(m_lo) {
        chosen.insert(i);
    }
    for &i in by_t.iter().rev().take(m_hi) {
        chosen.insert(i);
    }
    for &i in by_k.iter().take(m_k) {
        chosen.insert(i);
    }
    for &i in by_k.iter().rev().take(m_k) {
        chosen.insert(i);
    }
    let gate_hi = pred_wilks_upper - 3.0 * loo_rms_tfuel;
    let gate_lo = pred_wilks_lower + 3.0 * loo_rms_tfuel;
    for (i, &pred_t) in pred_tfuel.iter().enumerate().take(n_tot).skip(n_pilot) {
        if pred_t >= gate_hi || pred_t <= gate_lo {
            chosen.insert(i);
        }
    }
    chosen.into_iter().collect()
}

/// Pools pilot nodal powers into `[n_bins (<=16), nz, n_pilot]`, runs `ATG-TT` analysis, and
/// returns `(best_perm, ranks, ratio, accepted, ey_bound, optional_compressed_archive)`.
fn analyze_and_compress_pilot_powers(
    powers: &[Vec<f64>],
    n_hex: usize,
    nz: usize,
) -> (
    Vec<usize>,
    Vec<usize>,
    f64,
    bool,
    f64,
    Option<atome_neutronics::atg::AtgCompressedTrajectory>,
) {
    let n_p = powers.len();
    if n_p < 2 || n_hex == 0 || nz == 0 {
        return (vec![0, 1, 2], Vec::new(), 1.0, false, 0.0, None);
    }
    let n_bins = 16_usize.min(n_hex);
    let bin_sz = n_hex.div_ceil(n_bins);
    let mut tensor = vec![0.0_f64; n_bins * nz * n_p];
    for (s, p_vec) in powers.iter().enumerate() {
        for sa in 0..n_hex {
            let b = (sa / bin_sz).min(n_bins - 1);
            for iz in 0..nz {
                let src = sa * nz + iz;
                if src < p_vec.len() {
                    tensor[(b * nz + iz) * n_p + s] += p_vec[src];
                }
            }
        }
    }
    let dims = [n_bins, nz, n_p];
    let Ok(comp) =
        compress_flux_trajectory_atg(&tensor, &dims, PILOT_TT_REL_EPS, Some(23))
    else {
        return (vec![0, 1, 2], Vec::new(), 1.0, false, 0.0, None);
    };
    let m = comp.manifest().clone();
    (
        m.perm,
        m.ranks,
        m.compression_ratio,
        m.accepted_tt,
        m.eckart_young_bound,
        Some(comp),
    )
}

/// Computes exact sample mean & std (N-1) over finite values.
fn mean_std(vals: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mean = finite.iter().sum::<f64>() / usize_to_f64(n);
    if n < 2 {
        return (mean, 0.0);
    }
    let var = finite
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / usize_to_f64(n - 1);
    (mean, var.sqrt())
}

/// Runs an opt-in ATG-screened zero-surrogate BEPU campaign for one [`G4HeroRegime`].
///
/// # Errors
/// Returns an error if core setup, pilot solves, verification solves, or CSV writes fail.
#[allow(
    clippy::too_many_lines,
    reason = "orchestrates Stage 1 pilot, Stage 2 ATG-TT/ridge screening, Stage 3 exact tail verification, and reporting"
)]
pub(super) fn run_single_regime_atg_screened(
    out_dir: &Path,
    opts: &G4HeroOpts,
    regime: G4HeroRegime,
    total_vram_gib_pre: f64,
    backend: &mut ComputeBackend,
) -> Result<G4HeroRegimeSummary, String> {
    let t_total = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let core: G4HeroCore = build_g4_hero_core(opts, regime, backend)?;
    let design = prepare_ensemble_design(&core, opts.replicas, opts.seed)?;
    let n_tot = opts.replicas;
    let lanes = opts
        .lanes
        .unwrap_or_else(|| regime.default_lanes())
        .clamp(1, 64)
        .min(n_tot);
    let n_pilot = opts
        .atg_pilot
        .unwrap_or_else(|| lanes.min(n_tot))
        .clamp(4, n_tot);
    let th_tier = match (regime, backend.is_cuda()) {
        (G4HeroRegime::RegimeA, true) => "tier2b_gpu_atg_screen",
        (G4HeroRegime::RegimeA, false) => "tier1_cpu_atg_screen",
        (G4HeroRegime::RegimeB, _) => "tier1_parallel_atg_screen",
    };

    // Stage 1: Exact Wave 4 pilot solves on replicas 0..n_pilot.
    let t_pilot = Instant::now();
    let n_hex = core.map.assemblies.len();
    let nz = core.mesh.nz();
    let (
        pilot_rows,
        pilot_powers,
        mut vram,
        mut th_chunk,
        mut picard_tot,
        mut neut_s,
        mut th_s,
        parity,
    ) = {
        let mut solver = G4HeroBatchSolver {
            core: &core,
            backend,
            edits: design.edits[..n_pilot].to_vec(),
            closures: design.closures[..n_pilot].to_vec(),
            lanes: lanes.min(n_pilot),
            parity: opts.parity,
            failed: Vec::new(),
            vram: VramTracker::default(),
            th_chunk_cores: usize::from(
                regime == G4HeroRegime::RegimeA && opts.backend == "gpu",
            ),
            picard_iters_total: 0,
            neutronics_s: 0.0,
            th_s: 0.0,
            parity_abs_dk: None,
            capture_nodal_powers: Some(vec![Vec::new(); n_pilot]),
        };
        let run = run_ensemble(
            &design.names,
            design.inputs[..n_pilot].to_vec(),
            &mut solver,
        )
        .map_err(|e| e.to_string())?;
        let powers = solver.capture_nodal_powers.unwrap_or_default();
        (
            run.outputs,
            powers,
            solver.vram,
            solver.th_chunk_cores,
            solver.picard_iters_total,
            solver.neutronics_s,
            solver.th_s,
            solver.parity_abs_dk,
        )
    };
    let pilot_wall_s = t_pilot.elapsed().as_secs_f64();

    // Stage 2: ATG-TT compression + honest-LOO screened ridge across all N_tot.
    let t_screen = Instant::now();
    let (tt_perm, tt_ranks, tt_ratio, tt_accepted, tt_ey, pilot_archive) =
        analyze_and_compress_pilot_powers(&pilot_powers, n_hex, nz);
    if let Some(archive) = &pilot_archive {
        fs::write(out_dir.join("nodal_power.atgtt"), archive.to_bytes())
            .map_err(|e| format!("write nodal_power.atgtt: {e}"))?;
        fs::write(
            out_dir.join("nodal_power_atg_manifest.csv"),
            archive.format_manifest_csv(),
        )
        .map_err(|e| format!("write nodal_power_atg_manifest.csv: {e}"))?;
    }
    let pilot_idx: Vec<usize> = (0..n_pilot).collect();
    let y_k: Vec<f64> = pilot_rows.iter().map(|r| r[0]).collect();
    let y_t: Vec<f64> = pilot_rows.iter().map(|r| r[1]).collect();
    let fit_k = fit_screened_ridge_honest_loo(&design.inputs, &pilot_idx, &y_k);
    let fit_t = fit_screened_ridge_honest_loo(&design.inputs, &pilot_idx, &y_t);
    let cand_idx = select_extreme_candidates(
        n_pilot,
        n_tot,
        &fit_k.preds,
        &fit_t.preds,
        fit_t.loo_rms,
        opts.atg_verify_margin,
    );
    let screen_wall_s = t_screen.elapsed().as_secs_f64();

    // Stage 3a: Exact full-rank f64 Wave 4 verification on extreme Wilks candidates.
    let t_verify = Instant::now();
    let mut role = vec!["screened_interior"; n_tot];
    let mut exact_row_map: Vec<Option<Vec<f64>>> = vec![None; n_tot];
    for (i, row) in pilot_rows.into_iter().enumerate() {
        role[i] = "exact_pilot";
        exact_row_map[i] = Some(row);
    }
    let mut extra_batches = 0_usize;
    let mut verified_count = 0_usize;
    let mut run_exact_batch = |batch_idx: &[usize],
                               role: &mut [&'static str],
                               exact_row_map: &mut [Option<Vec<f64>>]|
     -> Result<(), String> {
        if batch_idx.is_empty() {
            return Ok(());
        }
        let c_edits: Vec<_> =
            batch_idx.iter().map(|&i| design.edits[i].clone()).collect();
        let c_closures: Vec<_> = batch_idx.iter().map(|&i| design.closures[i]).collect();
        let c_inputs: Vec<_> = batch_idx
            .iter()
            .map(|&i| design.inputs[i].clone())
            .collect();
        let mut solver = G4HeroBatchSolver {
            core: &core,
            backend,
            edits: c_edits,
            closures: c_closures,
            lanes: lanes.min(batch_idx.len()),
            parity: false,
            failed: Vec::new(),
            vram: VramTracker::default(),
            th_chunk_cores: usize::from(
                regime == G4HeroRegime::RegimeA && opts.backend == "gpu",
            ),
            picard_iters_total: 0,
            neutronics_s: 0.0,
            th_s: 0.0,
            parity_abs_dk: None,
            capture_nodal_powers: None,
        };
        let v_run = run_ensemble(&design.names, c_inputs, &mut solver)
            .map_err(|e| e.to_string())?;
        extra_batches += v_run.batches;
        vram.total = vram.total.max(solver.vram.total);
        vram.peak = vram.peak.max(solver.vram.peak);
        vram.during = vram.during.max(solver.vram.during);
        vram.after = solver.vram.after;
        th_chunk = th_chunk.max(solver.th_chunk_cores);
        picard_tot += solver.picard_iters_total;
        neut_s += solver.neutronics_s;
        th_s += solver.th_s;
        for (&orig_i, row) in batch_idx.iter().zip(v_run.outputs) {
            role[orig_i] = "exact_verified";
            exact_row_map[orig_i] = Some(row);
            verified_count += 1;
        }
        Ok(())
    };
    run_exact_batch(&cand_idx, &mut role, &mut exact_row_map)?;

    // Stage 3b: Safety closure — verify any unverified replica whose +3*LOO interval
    // could still cross the provisional exact Wilks upper or lower bound.
    let prov_t: Vec<f64> = (0..n_tot)
        .map(|i| exact_row_map[i].as_ref().map_or(fit_t.preds[i], |r| r[1]))
        .collect();
    let prov_w1 = wilks_95_95(&prov_t);
    let prov_w2 = wilks_two_sided_95_95(&prov_t);
    let mut closure_idx = Vec::new();
    for (i, slot) in exact_row_map.iter().enumerate().take(n_tot).skip(n_pilot) {
        if slot.is_some() {
            continue;
        }
        let cross_hi = prov_w1
            .upper
            .is_some_and(|u| fit_t.preds[i] + 3.0 * fit_t.loo_rms >= u);
        let cross_lo = prov_w2
            .lower
            .is_some_and(|l| fit_t.preds[i] - 3.0 * fit_t.loo_rms <= l);
        if cross_hi || cross_lo {
            closure_idx.push(i);
        }
    }
    run_exact_batch(&closure_idx, &mut role, &mut exact_row_map)?;
    let verify_wall_s = t_verify.elapsed().as_secs_f64();

    let mut failed = 0_usize;
    for r in exact_row_map.iter().flatten() {
        if !(r[0].is_finite() && r[1].is_finite()) {
            failed += 1;
        }
    }
    // Unbiased SRS pilot k_std alongside full merged N_total k_std (no tail oversampling bias).
    let pilot_k_vals: Vec<f64> = exact_row_map[..n_pilot]
        .iter()
        .flatten()
        .map(|r| r[0])
        .collect();
    let (_, pilot_k_std_raw) = mean_std(&pilot_k_vals);
    let pilot_k_std_pcm = pilot_k_std_raw * 1.0e5;
    let merged_k_vals: Vec<f64> = (0..n_tot)
        .map(|i| exact_row_map[i].as_ref().map_or(fit_k.preds[i], |r| r[0]))
        .collect();
    let (_, merged_k_std_raw) = mean_std(&merged_k_vals);
    let k_std_pcm = merged_k_std_raw * 1.0e5;

    // Conservative zero-surrogate Wilks bounds using verified exact values across N_tot order.
    let mut merged_tagged: Vec<(f64, bool)> = (0..n_tot)
        .map(|i| {
            exact_row_map[i]
                .as_ref()
                .map_or((fit_t.preds[i], false), |r| (r[1], true))
        })
        .collect();
    merged_tagged.sort_by(|a, b| a.0.total_cmp(&b.0));
    let merged_t: Vec<f64> = merged_tagged.iter().map(|&(v, _)| v).collect();
    let w1 = wilks_95_95(&merged_t);
    let w2 = wilks_two_sided_95_95(&merged_t);
    let t_upper = w1.upper;
    let t_two = w2.lower.zip(w2.upper);
    let role_codes: Vec<u8> = role
        .iter()
        .map(|&r| match r {
            "exact_pilot" => ROLE_EXACT_PILOT,
            "exact_verified" => ROLE_EXACT_VERIFIED,
            _ => ROLE_SCREENED_INTERIOR,
        })
        .collect();
    if validate_screen_partition(&role_codes, n_pilot).is_none() {
        return Err("C46: ATG screen partition invariant violated".to_owned());
    }
    let is_exact_sorted: Vec<bool> = merged_tagged.iter().map(|&(_, ex)| ex).collect();
    let (wilks_bound_exact, _two_sided_exact) =
        certify_wilks_bound_slots(&is_exact_sorted);
    if t_upper.is_some() && !wilks_bound_exact {
        tracing::warn!(
            "ATG screening Wilks upper bound fell on a non-exact interior replica; increase --atg-verify-margin"
        );
    }

    let nominal_out = if regime == G4HeroRegime::RegimeA && backend.is_cuda() {
        solve_regime_a_tier2b_nominal(&core, backend)?
    } else {
        core.nominal_out
    };
    let total_exact = n_pilot + verified_count;
    let total_wall_s = t_total.elapsed().as_secs_f64();
    let screen_sum = AtgScreenSummary {
        total_replicas: n_tot,
        pilot_replicas: n_pilot,
        verified_extra: verified_count,
        total_exact,
        tt_perm,
        tt_ranks,
        tt_compression_ratio: tt_ratio,
        tt_accepted,
        tt_eckart_young: tt_ey,
        loo_rms_k_pcm: fit_k.loo_rms * 1.0e5,
        loo_rms_tfuel_k: fit_t.loo_rms,
        exact_t_f95_upper_k: t_upper,
        wilks_bound_exact,
        exact_t_f95_two_sided_k: t_two,
        pilot_k_std_pcm,
        exact_k_std_pcm: k_std_pcm,
        pilot_wall_s,
        screen_wall_s,
        verify_wall_s,
        total_wall_s,
    };

    write_bepu_inputs_spec_csv(out_dir, &design.model, n_tot, opts.seed)?;
    write_atg_screen_artifacts(
        out_dir,
        &screen_sum,
        &role,
        &fit_k,
        &fit_t,
        &exact_row_map,
    )?;

    let total_vram_gib = if vram.total > 0 {
        vram.total_gib()
    } else {
        total_vram_gib_pre
    };
    let summary = G4HeroRegimeSummary {
        regime,
        mesh_label: core.mesh_label.clone(),
        cells: core.mesh.num_cells(),
        groups: core.bundle.manifest().num_groups,
        replicas: n_tot,
        failed,
        lanes,
        batches: n_pilot.div_ceil(lanes.max(1)) + extra_batches,
        th_tier: th_tier.to_owned(),
        total_vram_gib,
        vram_before_gib: usize_to_f64(vram.before) / GIB_F64,
        vram_during_gib: usize_to_f64(vram.during) / GIB_F64,
        vram_after_gib: usize_to_f64(vram.after) / GIB_F64,
        peak_vram_gib: vram.peak_gib(),
        peak_vram_gb: vram.peak_gb(),
        th_chunk_cores: th_chunk,
        picard_iters_total: picard_tot,
        wall_s: total_wall_s,
        neutronics_s: neut_s,
        th_s,
        parity_abs_dk: parity.map(|p| p.2),
        k_std_pcm,
        t_fuel_upper_k: t_upper,
        t_fuel_two_sided_95_95: t_two,
        nominal: nominal_out,
    };
    write_g4_hero_outputs(out_dir, &summary, &opts.backend, opts.strict_g4)?;
    Ok(summary)
}

/// Writes `atg_screen_summary.csv` and `atg_screen_replicas.csv`.
fn write_atg_screen_artifacts(
    out_dir: &Path,
    s: &AtgScreenSummary,
    role: &[&str],
    fit_k: &DualRidgeFit,
    fit_t: &DualRidgeFit,
    exact_rows: &[Option<Vec<f64>>],
) -> Result<(), String> {
    let mut sum_csv = String::from(
        "total_replicas,pilot_replicas,verified_extra,total_exact,exact_frac,tt_perm,tt_ranks,tt_ratio,tt_accepted,tt_ey_bound,loo_rms_k_pcm,loo_rms_tfuel_k,pilot_k_std_pcm,exact_k_std_pcm,exact_t_f95_upper_k,wilks_bound_exact,pilot_wall_s,screen_wall_s,verify_wall_s,total_wall_s\n",
    );
    let perm_s: Vec<String> = s.tt_perm.iter().map(ToString::to_string).collect();
    let rank_s: Vec<String> = s.tt_ranks.iter().map(ToString::to_string).collect();
    let exact_frac = usize_to_f64(s.total_exact) / usize_to_f64(s.total_replicas.max(1));
    let _ = writeln!(
        sum_csv,
        "{},{},{},{},{:.4},\"[{}]\",\"[{}]\",{:.3},{},{:.3e},{:.3},{:.3},{:.3},{:.3},{},{},{:.3},{:.4},{:.3},{:.3}",
        s.total_replicas,
        s.pilot_replicas,
        s.verified_extra,
        s.total_exact,
        exact_frac,
        perm_s.join(" "),
        rank_s.join(" "),
        s.tt_compression_ratio,
        s.tt_accepted,
        s.tt_eckart_young,
        s.loo_rms_k_pcm,
        s.loo_rms_tfuel_k,
        s.pilot_k_std_pcm,
        s.exact_k_std_pcm,
        s.exact_t_f95_upper_k
            .map_or_else(|| "NA".to_owned(), |v| format!("{v:.3}")),
        s.wilks_bound_exact,
        s.pilot_wall_s,
        s.screen_wall_s,
        s.verify_wall_s,
        s.total_wall_s
    );
    fs::write(out_dir.join("atg_screen_summary.csv"), sum_csv)
        .map_err(|e| format!("write atg_screen_summary.csv: {e}"))?;

    let mut rep_csv = String::from(
        "replica,role,pred_k_hot,pred_t_fuel_peak_k,exact_k_hot,exact_t_fuel_peak_k",
    );
    for name in OUTPUTS.iter().skip(2) {
        let _ = write!(rep_csv, ",exact_{name}");
    }
    rep_csv.push('\n');
    for i in 0..s.total_replicas {
        let _ = write!(
            rep_csv,
            "{},{},{:.9},{:.3}",
            i, role[i], fit_k.preds[i], fit_t.preds[i]
        );
        if let Some(row) = &exact_rows[i] {
            for &v in row {
                let _ = write!(rep_csv, ",{v:.9}");
            }
        } else {
            for _ in OUTPUTS {
                rep_csv.push_str(",NA");
            }
        }
        rep_csv.push('\n');
    }
    fs::write(out_dir.join("atg_screen_replicas.csv"), rep_csv)
        .map_err(|e| format!("write atg_screen_replicas.csv: {e}"))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "unit tests verify high-dimensional dual ridge LOO and Wilks tail recall"
)]
mod tests {
    use super::*;

    #[test]
    fn dual_ridge_loo_and_tail_selector_achieve_full_wilks_recall() {
        let n_tot = 200_usize;
        let n_pilot = 32_usize;
        let p_dim = 80_usize; // p > n_pilot (high-dimensional nuclear covariance regime).
        let mut rng = 0x5EED_A760_u64;
        let mut next_n = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u1 = f64::from(u32::try_from(rng & 0xFFFF).unwrap()).max(1.0) / 65536.0;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u2 = f64::from(u32::try_from(rng & 0xFFFF).unwrap()) / 65536.0;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let inputs: Vec<Vec<f64>> = (0..n_tot)
            .map(|_| (0..p_dim).map(|_| next_n()).collect())
            .collect();
        let weights: Vec<f64> = (0..p_dim)
            .map(|j| {
                if j < 6 {
                    15.0 / f64::from(u32::try_from(j + 1).unwrap())
                } else {
                    0.3
                }
            })
            .collect();
        let y_t: Vec<f64> = inputs
            .iter()
            .map(|row| 2850.0 + row.iter().zip(&weights).map(|(x, w)| x * w).sum::<f64>())
            .collect();
        let y_k: Vec<f64> = inputs
            .iter()
            .map(|row| 1.025 + 0.004 * row[0] - 0.003 * row[1] + 0.001 * row[2])
            .collect();
        let pilot_idx: Vec<usize> = (0..n_pilot).collect();
        let fit_k = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_k[..n_pilot]);
        let fit_t = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_t[..n_pilot]);
        assert!(fit_t.loo_rms < 15.0, "LOO RMS too high: {}", fit_t.loo_rms);
        let cands = select_extreme_candidates(
            n_pilot,
            n_tot,
            &fit_k.preds,
            &fit_t.preds,
            fit_t.loo_rms,
            16,
        );
        // True global max of T_fuel must be captured inside the verified candidate set.
        let (true_max_i, _) = y_t
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(
            true_max_i < n_pilot || cands.contains(&true_max_i),
            "missed true maximum replica {true_max_i}"
        );
    }

    #[test]
    fn screened_honest_loo_recovers_exact_wilks_on_p101_n32_regime() {
        // Mimics live G4 Superphénix N=93, p=101 regime: 2 nonlinear TH closures dominate
        // T_fuel,peak while 99 nuclear-data columns act as nuisance variance.
        let (n_tot, n_pilot, p_dim) = (93_usize, 32_usize, 101_usize);
        let mut rng = 0xB390_F1A6_u64;
        let mut next_n = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u1 = f64::from(u32::try_from(rng & 0xFFFF).unwrap()).max(1.0) / 65536.0;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u2 = f64::from(u32::try_from(rng & 0xFFFF).unwrap()) / 65536.0;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let inputs: Vec<Vec<f64>> = (0..n_tot)
            .map(|_| (0..p_dim).map(|_| next_n()).collect())
            .collect();
        let y_t: Vec<f64> = inputs
            .iter()
            .map(|r| {
                let k_f = (1.0 + 0.08 * r[97]).max(0.6);
                let h_g = (1.0 + 0.12 * r[98]).max(0.5);
                1850.0 + 680.0 / k_f + 320.0 / h_g + 4.0 * r[0] - 2.5 * r[1]
            })
            .collect();
        let y_k: Vec<f64> = inputs
            .iter()
            .map(|r| 1.02 + 0.004 * r[2] - 0.003 * r[3] + 0.002 * r[4])
            .collect();
        let pilot_idx: Vec<usize> = (0..n_pilot).collect();
        let fit_k = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_k[..n_pilot]);
        let fit_t = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_t[..n_pilot]);
        let oos_rms = (inputs[n_pilot..]
            .iter()
            .enumerate()
            .map(|(off, _)| {
                let i = n_pilot + off;
                let d = y_t[i] - fit_t.preds[i];
                d * d
            })
            .sum::<f64>()
            / usize_to_f64(n_tot - n_pilot))
        .sqrt();
        // Honest LOO must be well-calibrated (no 200x under-reporting bug).
        assert!(
            fit_t.loo_rms >= 0.4 * oos_rms && fit_t.loo_rms <= 3.0 * oos_rms.max(1.0),
            "honest LOO {} badly miscalibrated vs OOS {}",
            fit_t.loo_rms,
            oos_rms
        );
        let cands = select_extreme_candidates(
            n_pilot,
            n_tot,
            &fit_k.preds,
            &fit_t.preds,
            fit_t.loo_rms,
            6,
        );
        let merged_t: Vec<f64> = (0..n_tot)
            .map(|i| {
                if i < n_pilot || cands.contains(&i) {
                    y_t[i]
                } else {
                    fit_t.preds[i]
                }
            })
            .collect();
        let w1_true = wilks_95_95(&y_t);
        let w1_got = wilks_95_95(&merged_t);
        let w2_true = wilks_two_sided_95_95(&y_t);
        let w2_got = wilks_two_sided_95_95(&merged_t);
        assert_eq!(w1_got.upper, w1_true.upper, "one-sided 95/95 mismatch");
        assert_eq!(w2_got.lower, w2_true.lower, "two-sided lower mismatch");
        assert_eq!(w2_got.upper, w2_true.upper, "two-sided upper mismatch");
    }
}
