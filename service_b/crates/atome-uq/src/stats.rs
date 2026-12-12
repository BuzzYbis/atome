//! Ensemble statistics: moments, one-sided 95/95 Wilks bounds (`C20`), Spearman rank
//! sensitivities and fan-chart envelopes of time series.

use atome_kernel::cast::usize_to_f64;
use atome_kernel::wilks::{wilks_lower_95_95, wilks_order_95_95, wilks_upper_95_95};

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

/// One-sided 95/95 Wilks bounds of `v` (indices proved in range by `C20`).
#[must_use]
pub fn wilks_95_95(v: &[f64]) -> WilksBounds {
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    WilksBounds {
        order: wilks_order_95_95(sorted.len()),
        lower: wilks_lower_95_95(&sorted),
        upper: wilks_upper_95_95(&sorted),
    }
}

/// Ranks `1..=n` of `v` (ties broken by position; continuous samples have none).
#[must_use]
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut r = vec![0.0; v.len()];
    for (rank, &i) in idx.iter().enumerate() {
        r[i] = usize_to_f64(rank + 1);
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
    let columns: Vec<Vec<f64>> = (0..n_params)
        .map(|p| inputs.iter().map(|r| r[p]).collect())
        .collect();
    names
        .iter()
        .enumerate()
        .map(|(o, name)| {
            let y: Vec<f64> = outputs.iter().map(|r| r[o]).collect();
            OutputSummary {
                name: name.clone(),
                moments: moments(&y),
                wilks: wilks_95_95(&y),
                spearman: columns.iter().map(|x| spearman(x, &y)).collect(),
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
    fn fan_chart_is_pointwise() {
        let time = [0.0, 1.0];
        let series: Vec<Vec<f64>> = (0..59)
            .map(|r| vec![usize_to_f64(r), -usize_to_f64(r)])
            .collect();
        let f = fan_chart(&time, &series);
        assert_eq!(f.upper, vec![Some(58.0), Some(0.0)]);
        assert_eq!(f.lower, vec![Some(0.0), Some(-58.0)]);
    }
}
