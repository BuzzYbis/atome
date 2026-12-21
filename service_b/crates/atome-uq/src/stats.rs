// SPDX-License-Identifier: MIT

//! Ensemble statistics: moments, one-sided 95/95 Wilks bounds (`C20`), Spearman rank
//! sensitivities and fan-chart envelopes of time series.

use atome_kernel::cast::usize_to_f64;
use atome_kernel::wilks::{
    wilks_lower_95_95, wilks_order_95_95,
    wilks_two_sided_95_95 as kernel_wilks_two_sided_95_95, wilks_upper_95_95,
};

// - constants section                                                                - //

/// Minimal i.i.d. SRS run counts for simultaneous two-sided 95/95 Wilks tolerance intervals:
/// order 1 (`[X_(1), X_(N)]`) requires `N = 93` (confidence `0.950024`), order 2
/// (`[X_(2), X_(N-1)]`) requires `N = 153` (confidence `0.9503+`).
pub use atome_kernel::wilks::WILKS_TWO_SIDED_95_95_SIZES;

// - structures section                                                               - //

/// Sample mean and (unbiased) standard deviation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    /// Mean.
    pub mean: f64,
    /// Standard deviation (`n - 1` normalization; `0` for one sample).
    pub std: f64,
}

/// Mean and standard deviation of `v` (`NaN` mean for an empty sample).
#[must_use]
pub fn moments(v: &[f64]) -> Moments {
    let n = usize_to_f64(v.len());
    let mean = v.iter().sum::<f64>() / n;
    let ss: f64 = v.iter().map(|x| (x - mean) * (x - mean)).sum();
    let std = if v.len() > 1 {
        (ss / (n - 1.0)).sqrt()
    } else {
        0.0
    };
    Moments { mean, std }
}

/// One-sided 95/95 Wilks bounds of a sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WilksBounds {
    /// Order `m` (`0` below 59 runs, then `1`, `2`, `3` from 59, 93, 124 runs).
    pub order: usize,
    /// The `m`-th smallest value (`None` below 59 runs).
    pub lower: Option<f64>,
    /// The `m`-th largest value (`None` below 59 runs).
    pub upper: Option<f64>,
}

/// Computes one-sided and two-sided 95/95 Wilks bounds from an already-validated sorted slice.
fn wilks_pair_from_sorted(sorted: &[f64]) -> (WilksBounds, WilksBounds) {
    let one_sided = WilksBounds {
        order: wilks_order_95_95(sorted.len()),
        lower: wilks_lower_95_95(sorted),
        upper: wilks_upper_95_95(sorted),
    };
    let two_sided = match kernel_wilks_two_sided_95_95(sorted) {
        Some((order, lo, hi)) => WilksBounds {
            order,
            lower: Some(lo),
            upper: Some(hi),
        },
        None => WilksBounds {
            order: 0,
            lower: None,
            upper: None,
        },
    };
    (one_sided, two_sided)
}

/// One-sided 95/95 Wilks bounds of `v` (indices proved in range by `C20`).
/// Returns empty bounds (`order = 0`, `None`) if any sample is non-finite (`NaN`/`±Inf`).
#[must_use]
pub fn wilks_95_95(v: &[f64]) -> WilksBounds {
    if v.iter().any(|x| !x.is_finite()) {
        return WilksBounds {
            order: 0,
            lower: None,
            upper: None,
        };
    }
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    wilks_pair_from_sorted(&sorted).0
}

/// Simultaneous two-sided 95/95 Wilks tolerance interval `[X_(m), X_(N-m+1)]` of `v` under
/// i.i.d. simple random sampling (order 0 below `93` runs, order 1 for `93..153`, order 2 for
/// `N >= 153`). Reuses the `C20`-verified index helpers [`wilks_lower_index`] and
/// [`wilks_upper_index`]. Returns empty bounds if any sample is non-finite (`NaN`/`±Inf`).
#[must_use]
pub fn wilks_two_sided_95_95(v: &[f64]) -> WilksBounds {
    if v.iter().any(|x| !x.is_finite()) {
        return WilksBounds {
            order: 0,
            lower: None,
            upper: None,
        };
    }
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    wilks_pair_from_sorted(&sorted).1
}

/// Mid-ranks `1..=n` of `v` (exact average rank across tied values so constant slices yield uniform ranks).
#[must_use]
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut r = vec![0.0; v.len()];
    let mut start = 0usize;
    while start < idx.len() {
        let val = v[idx[start]];
        let mut end = start + 1;
        while end < idx.len() && v[idx[end]].total_cmp(&val).is_eq() {
            end += 1;
        }
        // Average of 1-based ranks `(start + 1)..=end` is `(start + 1 + end) / 2.0`.
        let mid_rank = 0.5 * usize_to_f64(start + 1 + end);
        for &i in &idx[start..end] {
            r[i] = mid_rank;
        }
        start = end;
    }
    r
}

/// Pearson correlation of two equal-length samples (`0` for a constant sample).
#[must_use]
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = usize_to_f64(a.len().max(1));
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

/// Spearman rank correlation of two equal-length samples.
#[must_use]
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

/// Statistics of one output quantity over an ensemble.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputSummary {
    /// Output label.
    pub name: String,
    /// Mean and standard deviation.
    pub moments: Moments,
    /// One-sided 95/95 Wilks bounds.
    pub wilks: WilksBounds,
    /// Simultaneous two-sided 95/95 Wilks interval (`None` below 93 i.i.d. runs).
    pub wilks_two_sided: WilksBounds,
    /// Spearman rank correlation with each input parameter.
    pub spearman: Vec<f64>,
}

/// Summaries of every output: `inputs` is `[replica][parameter]`, `outputs` is
/// `[replica][output]`, `names` labels the outputs.
#[must_use]
pub fn summarize(
    names: &[String],
    inputs: &[Vec<f64>],
    outputs: &[Vec<f64>],
) -> Vec<OutputSummary> {
    let n_params = inputs.first().map_or(0, Vec::len);
    let param_ranks: Vec<Vec<f64>> = (0..n_params)
        .map(|p| {
            let col: Vec<f64> = inputs.iter().map(|r| r[p]).collect();
            ranks(&col)
        })
        .collect();
    names
        .iter()
        .enumerate()
        .map(|(o, name)| {
            let y: Vec<f64> = outputs.iter().map(|r| r[o]).collect();
            let y_ranks = ranks(&y);
            let (wilks, wilks_two_sided) = if y.iter().any(|x| !x.is_finite()) {
                let empty = WilksBounds {
                    order: 0,
                    lower: None,
                    upper: None,
                };
                (empty, empty)
            } else {
                let mut sorted = y.clone();
                sorted.sort_by(f64::total_cmp);
                wilks_pair_from_sorted(&sorted)
            };
            OutputSummary {
                name: name.clone(),
                moments: moments(&y),
                wilks,
                wilks_two_sided,
                spearman: param_ranks.iter().map(|xr| pearson(xr, &y_ranks)).collect(),
            }
        })
        .collect()
}

/// Mean and 95/95 Wilks envelopes of an ensemble of time series.
#[derive(Clone, Debug, PartialEq)]
pub struct FanChart {
    /// Time points.
    pub time: Vec<f64>,
    /// Ensemble mean at each time.
    pub mean: Vec<f64>,
    /// Lower one-sided 95/95 bound at each time (`None` below 59 runs).
    pub lower: Vec<Option<f64>>,
    /// Upper one-sided 95/95 bound at each time (`None` below 59 runs).
    pub upper: Vec<Option<f64>>,
}

/// Fan chart of `series` (`[replica][time]`, every replica on the shared `time` grid). Each
/// time's bounds are its own order statistics, so the envelope is pointwise.
#[must_use]
pub fn fan_chart(time: &[f64], series: &[Vec<f64>]) -> FanChart {
    let mut chart = FanChart {
        time: time.to_vec(),
        mean: Vec::with_capacity(time.len()),
        lower: Vec::with_capacity(time.len()),
        upper: Vec::with_capacity(time.len()),
    };
    for t in 0..time.len() {
        let col: Vec<f64> = series.iter().filter_map(|s| s.get(t).copied()).collect();
        let w = wilks_95_95(&col);
        chart.mean.push(moments(&col).mean);
        chart.lower.push(w.lower);
        chart.upper.push(w.upper);
    }
    chart
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "exact order statistics are compared exactly"
    )]
    use super::*;

    #[test]
    fn moments_and_wilks_follow_the_order_statistics() {
        let v: Vec<f64> = (0..59).map(|i| usize_to_f64((i * 37) % 59)).collect();
        let m = moments(&v);
        assert!((m.mean - 29.0).abs() < 1.0e-12);
        let w = wilks_95_95(&v);
        assert_eq!((w.order, w.lower, w.upper), (1, Some(0.0), Some(58.0)));
        let v93: Vec<f64> = (0..93).map(usize_to_f64).collect();
        let w = wilks_95_95(&v93);
        assert_eq!((w.order, w.lower, w.upper), (2, Some(1.0), Some(91.0)));
        assert_eq!(wilks_95_95(&v[..58]).order, 0);
        assert_eq!(wilks_95_95(&v[..58]).upper, None);
    }

    #[test]
    fn spearman_sees_monotone_relations() {
        let x: Vec<f64> = (0..20).map(usize_to_f64).collect();
        let up: Vec<f64> = x.iter().map(|v| v.powi(3)).collect();
        let down: Vec<f64> = x.iter().map(|v| -v.exp()).collect();
        assert!((spearman(&x, &up) - 1.0).abs() < 1.0e-12);
        assert!((spearman(&x, &down) + 1.0).abs() < 1.0e-12);
        assert_eq!(pearson(&x, &[1.0; 20]), 0.0);
    }

    #[test]
    fn spearman_averages_ties_and_is_zero_on_constants() {
        assert_eq!(ranks(&[5.0, 5.0, 5.0, 5.0]), vec![2.5; 4]);
        assert_eq!(ranks(&[10.0, 20.0, 20.0, 30.0]), vec![1.0, 2.5, 2.5, 4.0]);
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let c = [42.0; 5];
        assert_eq!(spearman(&x, &c), 0.0);
        assert_eq!(spearman(&c, &x), 0.0);
    }

    #[test]
    fn two_sided_wilks_sizes_and_bounds_match_exact_binomial_coverage() {
        /// Exact `P(at least m below q_2.5 AND at least m above q_97.5)` = `P(at least 2m in tails)`
        /// approximated via exact order-statistic Beta-binomial tail sum `1 - sum_{j=0}^{2m-1} C(n,j) q^j p^{n-j}`.
        fn two_sided_confidence(n: usize, m: usize) -> f64 {
            let (p, q) = (0.95_f64, 0.05_f64);
            let mut miss = 0.0_f64;
            let mut ln_c = 0.0_f64;
            for j in 0..(2 * m) {
                if j > 0 {
                    ln_c += usize_to_f64(n + 1 - j).ln() - usize_to_f64(j).ln();
                }
                let jf = usize_to_f64(j);
                let nf = usize_to_f64(n);
                miss += (ln_c + jf * q.ln() + (nf - jf) * p.ln()).exp();
            }
            1.0 - miss
        }

        for (i, &n) in WILKS_TWO_SIDED_95_95_SIZES.iter().enumerate() {
            let m = i + 1;
            assert!(two_sided_confidence(n, m) >= 0.95, "order {m}: N = {n}");
            assert!(
                two_sided_confidence(n - 1, m) < 0.95,
                "order {m}: N - 1 = {}",
                n - 1
            );
        }
        let v153: Vec<f64> = (0..153).map(usize_to_f64).collect();
        assert_eq!(
            wilks_two_sided_95_95(&v153[..59]),
            WilksBounds {
                order: 0,
                lower: None,
                upper: None,
            }
        );
        assert_eq!(
            wilks_two_sided_95_95(&v153[..92]),
            WilksBounds {
                order: 0,
                lower: None,
                upper: None,
            }
        );
        assert_eq!(
            wilks_two_sided_95_95(&v153[..93]),
            WilksBounds {
                order: 1,
                lower: Some(0.0),
                upper: Some(92.0),
            }
        );
        assert_eq!(
            wilks_two_sided_95_95(&v153),
            WilksBounds {
                order: 2,
                lower: Some(1.0),
                upper: Some(151.0),
            }
        );
    }

    #[test]
    fn fan_chart_is_pointwise() {
        let time = [0.0, 1.0];
        let series: Vec<Vec<f64>> = (0..59)
            .map(|r| vec![usize_to_f64(r), -usize_to_f64(r)])
            .collect();
        let f = fan_chart(&time, &series);
        assert_eq!(f.upper, vec![Some(58.0), Some(0.0)]);
        assert_eq!(f.lower, vec![Some(0.0), Some(-58.0)]);
    }

    #[test]
    fn wilks_rejects_nan_and_inf_samples() {
        let mut v: Vec<f64> = (0..93).map(usize_to_f64).collect();
        v[10] = f64::NAN;
        let empty = WilksBounds {
            order: 0,
            lower: None,
            upper: None,
        };
        assert_eq!(wilks_95_95(&v), empty);
        assert_eq!(wilks_two_sided_95_95(&v), empty);
        v[10] = f64::INFINITY;
        assert_eq!(wilks_95_95(&v), empty);
        assert_eq!(wilks_two_sided_95_95(&v), empty);
    }
}
