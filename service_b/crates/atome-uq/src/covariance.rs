// SPDX-License-Identifier: MIT

//! Correlated parameters: PSD clipping and Cholesky factors of relative covariance matrices.
//!
//! This is the Service B side of the `/uq/covariances/` pipeline (M8c). A relative covariance
//! matrix `C` (as evaluated nuclear-data covariances come, sometimes slightly indefinite after
//! processing) is:
//! 1. symmetrized and checked;
//! 2. clipped to the nearest positive semi-definite matrix in the Frobenius norm: a cyclic Jacobi
//!    eigendecomposition `C = V Λ Vᵀ`, negative eigenvalues set to zero. The Frobenius change
//!    `‖C − C⁺‖_F = sqrt(Σ λ⁻²)` is reported, as Service A logs it;
//! 3. split into standard deviations `σ_p = sqrt(C⁺_pp)` and the correlation matrix
//!    `R = C⁺ / (σ σᵀ)`;
//! 4. factored as `R = L Lᵀ` (a semi-definite Cholesky: columns with a vanishing pivot are zero).
//!
//! A replica's correlated normals are then `L z` and its multipliers `1 + σ_p (L z)_p`.

use std::fmt::Write as _;

use atome_kernel::cast::usize_to_f64;

use crate::UqError;

// - constants section                                                                - //

/// Pivot below which a correlation column is treated as linearly dependent (semi-definite).
const PIVOT_TOL: f64 = 1.0e-12;
/// Largest relative asymmetry accepted before symmetrizing.
const SYMMETRY_TOL: f64 = 1.0e-9;

// - structures section                                                               - //

/// Standard deviations and the Cholesky factor of a PSD-clipped correlation matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct CovarianceFactor {
    names: Vec<String>,
    sigma: Vec<f64>,
    /// Lower-triangular factor `L` of the correlation matrix, row-major `n x n`.
    l: Vec<f64>,
    /// `‖C − C⁺‖_F`, the Frobenius norm removed by the PSD clip.
    clip_frobenius: f64,
    /// `‖C‖_F`.
    norm_frobenius: f64,
}

impl CovarianceFactor {
    // constructors
    /// Factors the relative covariance matrix `cov` (row-major `n x n`, `n = names.len()`).
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] if the sizes disagree, an entry is not finite, the matrix
    /// is not symmetric (beyond rounding) or a variance is negative after clipping; returns
    /// [`UqError::NonConverged`] if the Jacobi sweeps do not converge.
    pub fn from_relative_covariance(
        names: &[String],
        cov: &[f64],
    ) -> Result<Self, UqError> {
        let n = names.len();
        if n == 0 || cov.len() != n * n {
            return Err(UqError::InvalidInput(format!(
                "covariance of {} entries for {n} parameters",
                cov.len()
            )));
        }
        if cov.iter().any(|v| !v.is_finite()) {
            return Err(UqError::InvalidInput(
                "covariance has a non-finite entry".to_owned(),
            ));
        }
        let norm_frobenius = cov.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut sym = cov.to_vec();
        // Check relative skew against ||C||_F and average pairs into an exact symmetric matrix.
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b) = (cov[i * n + j], cov[j * n + i]);
                if (a - b).abs() > SYMMETRY_TOL * norm_frobenius.max(f64::MIN_POSITIVE) {
                    return Err(UqError::InvalidInput(format!(
                        "covariance is not symmetric at ({i}, {j}): {a} vs {b}"
                    )));
                }
                let m = f64::midpoint(a, b);
                sym[i * n + j] = m;
                sym[j * n + i] = m;
            }
        }
        let (eig, vecs) = jacobi_eigen(&sym, n)?;
        let clip_frobenius = eig
            .iter()
            .filter(|&&l| l < 0.0)
            .map(|l| l * l)
            .sum::<f64>()
            .sqrt();
        let mut psd = vec![0.0_f64; n * n];
        for (k, &lam) in eig.iter().enumerate() {
            let lam = lam.max(0.0);
            if lam <= 0.0 {
                continue;
            }
            for i in 0..n {
                let vi = vecs[i * n + k] * lam;
                for j in 0..n {
                    psd[i * n + j] += vi * vecs[j * n + k];
                }
            }
        }
        let sigma: Vec<f64> = (0..n).map(|i| psd[i * n + i].max(0.0).sqrt()).collect();
        let mut corr = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                corr[i * n + j] = if i == j {
                    1.0
                } else if sigma[i] > 0.0 && sigma[j] > 0.0 {
                    // Guard against rounding slightly past ±1 after PSD clipping.
                    (psd[i * n + j] / (sigma[i] * sigma[j])).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
        }
        let l = cholesky_semidefinite(&corr, n);
        Ok(Self {
            names: names.to_vec(),
            sigma,
            l,
            clip_frobenius,
            norm_frobenius,
        })
    }

    /// Diagonal (uncorrelated) factor of the relative standard deviations `sigma`.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] if the sizes disagree or a deviation is negative or not
    /// finite.
    pub fn diagonal(names: &[String], sigma: &[f64]) -> Result<Self, UqError> {
        if names.len() != sigma.len() || sigma.iter().any(|s| !s.is_finite() || *s < 0.0)
        {
            return Err(UqError::InvalidInput(
                "diagonal factor needs one finite sigma >= 0 per name".to_owned(),
            ));
        }
        let n = names.len();
        if n == 0 {
            return Err(UqError::InvalidInput(
                "covariance of 0 entries for 0 parameters".to_owned(),
            ));
        }
        let mut l = vec![0.0_f64; n * n];
        let mut norm_sq = 0.0_f64;
        for (i, &s) in sigma.iter().enumerate() {
            l[i * n + i] = 1.0;
            let var = s * s;
            norm_sq += var * var;
        }
        Ok(Self {
            names: names.to_vec(),
            sigma: sigma.to_vec(),
            l,
            clip_frobenius: 0.0,
            norm_frobenius: norm_sq.sqrt(),
        })
    }

    /// Number of parameters.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.sigma.len()
    }

    /// Whether the factor has no parameter.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.sigma.is_empty()
    }

    /// Parameter labels.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Relative standard deviations `σ`.
    #[must_use]
    pub fn sigma(&self) -> &[f64] {
        &self.sigma
    }

    /// The lower-triangular correlation factor `L`, row-major.
    #[must_use]
    pub fn factor(&self) -> &[f64] {
        &self.l
    }

    /// `‖C − C⁺‖_F / ‖C‖_F`: the relative Frobenius change of the PSD clip.
    #[must_use]
    pub fn clip_relative(&self) -> f64 {
        self.clip_frobenius / self.norm_frobenius.max(f64::MIN_POSITIVE)
    }

    /// Correlated standard normals `L z` from independent ones `z`.
    #[must_use]
    pub fn correlate(&self, z: &[f64]) -> Vec<f64> {
        let n = self.sigma.len();
        (0..n)
            .map(|i| {
                (0..=i)
                    .map(|j| self.l[i * n + j] * z.get(j).copied().unwrap_or(0.0))
                    .sum()
            })
            .collect()
    }

    /// The clipped relative covariance `σ_i σ_j (L Lᵀ)_ij`.
    #[must_use]
    pub fn covariance(&self) -> Vec<f64> {
        let n = self.sigma.len();
        let mut c = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let r: f64 = (0..=i.min(j))
                    .map(|k| self.l[i * n + k] * self.l[j * n + k])
                    .sum();
                c[i * n + j] = self.sigma[i] * self.sigma[j] * r;
            }
        }
        c
    }

    /// Parses a relative covariance matrix in CSV: a header `name,<p0>,<p1>,...` and one row per
    /// parameter `<p_i>,c_i0,c_i1,...`.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] if the table is malformed, then the errors of
    /// [`Self::from_relative_covariance`].
    pub fn from_csv(text: &str) -> Result<Self, UqError> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines
            .next()
            .ok_or_else(|| UqError::InvalidInput("empty covariance CSV".to_owned()))?;
        let names: Vec<String> = header
            .split(',')
            .skip(1)
            .map(|s| s.trim().to_owned())
            .collect();
        let n = names.len();
        let mut cov = Vec::with_capacity(n * n);
        for (i, line) in lines.enumerate() {
            let mut cells = line.split(',');
            let label = cells.next().unwrap_or("").trim();
            if names.get(i).is_none_or(|nm| nm != label) {
                return Err(UqError::InvalidInput(format!(
                    "covariance row {i} is '{label}', expected '{}'",
                    names.get(i).map_or("", String::as_str)
                )));
            }
            let mut row_len = 0_usize;
            for c in cells {
                cov.push(c.trim().parse::<f64>().map_err(|e| {
                    UqError::InvalidInput(format!("covariance entry '{c}': {e}"))
                })?);
                row_len += 1;
            }
            if row_len != n {
                return Err(UqError::InvalidInput(format!(
                    "covariance row {i} has {row_len} entries, expected {n}"
                )));
            }
        }
        Self::from_relative_covariance(&names, &cov)
    }

    /// The factor as CSV: `name,sigma,l_0,...,l_{n-1}` per parameter.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let n = self.sigma.len();
        let mut out = String::from("name,sigma");
        for j in 0..n {
            let _ = write!(out, ",l{j}");
        }
        out.push('\n');
        for i in 0..n {
            let _ = write!(out, "{},{:.12e}", self.names[i], self.sigma[i]);
            for j in 0..n {
                let _ = write!(out, ",{:.12e}", self.l[i * n + j]);
            }
            out.push('\n');
        }
        out
    }
}

// - functions section                                                                - //

/// Cyclic Jacobi eigendecomposition of the symmetric `n x n` matrix `a`: eigenvalues and the
/// eigenvectors as the columns of a row-major matrix.
fn jacobi_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), UqError> {
    let mut m = a.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = m.iter().map(|x| x * x).sum();
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum();
        if off <= 1.0e-30 * total.max(f64::MIN_POSITIVE) {
            let eig = (0..n).map(|i| m[i * n + i]).collect();
            return Ok((eig, v));
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                // Smaller-magnitude root of t^2 + 2*theta*t - 1 = 0 avoids cancellation.
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                // Similarity update M <- G^T M G: rotate columns (right), then rows (left).
                for k in 0..n {
                    let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                // Accumulate eigenvectors as V <- V G so columns stay orthonormal.
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    Err(UqError::NonConverged(format!(
        "Jacobi eigendecomposition of a {n} x {n} covariance"
    )))
}

/// Lower Cholesky factor of the PSD correlation matrix `r`; a pivot below [`PIVOT_TOL`] marks a
/// linearly dependent column, which is left zero.
fn cholesky_semidefinite(r: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let d = r[j * n + j] - (0..j).map(|k| l[j * n + k] * l[j * n + k]).sum::<f64>();
        // Zero-pivot skip yields a rank-deficient lower factor without pivoting.
        if d <= PIVOT_TOL {
            continue;
        }
        let ljj = d.sqrt();
        l[j * n + j] = ljj;
        for i in (j + 1)..n {
            let s =
                r[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = s / ljj;
        }
    }
    l
}

/// Sample covariance `[n x n]` of `rows` (`[sample][variable]`), for tests and diagnostics.
#[must_use]
pub fn sample_covariance(rows: &[Vec<f64>]) -> Vec<f64> {
    let n = rows.first().map_or(0, Vec::len);
    if rows.len() < 2 {
        return vec![0.0_f64; n * n];
    }
    let m = usize_to_f64(rows.len());
    let mean: Vec<f64> = (0..n)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / m)
        .collect();
    let mut c = vec![0.0_f64; n * n];
    for r in rows {
        for i in 0..n {
            for j in 0..n {
                c[i * n + j] += (r[i] - mean[i]) * (r[j] - mean[j]);
            }
        }
    }
    for x in &mut c {
        *x /= m - 1.0;
    }
    c
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests unwrap fixtures")]
    use super::*;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}")).collect()
    }

    #[test]
    fn positive_definite_covariance_round_trips() {
        let s = [0.02, 0.05, 0.01];
        let rho = [[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]];
        let cov: Vec<f64> = (0..9)
            .map(|k| s[k / 3] * s[k % 3] * rho[k / 3][k % 3])
            .collect();
        let f = CovarianceFactor::from_relative_covariance(&names(3), &cov).unwrap();
        assert!(f.clip_relative() < 1.0e-14, "{}", f.clip_relative());
        for (a, b) in f.covariance().iter().zip(&cov) {
            assert!((a - b).abs() < 1.0e-15, "{a} vs {b}");
        }
        for (got, want) in f.sigma().iter().zip(&s) {
            assert!((got - want).abs() < 1.0e-15);
        }
        // L is lower triangular.
        assert!(f.factor()[1].abs() < 1.0e-300 && f.factor()[2].abs() < 1.0e-300);
    }

    #[test]
    fn indefinite_covariance_is_clipped_to_the_nearest_psd_matrix() {
        // Correlations 0.9, 0.9, -0.9 are not jointly realizable: one negative eigenvalue.
        let rho = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]];
        let cov: Vec<f64> = (0..9).map(|k| 0.04 * rho[k / 3][k % 3]).collect();
        let f = CovarianceFactor::from_relative_covariance(&names(3), &cov).unwrap();
        assert!(f.clip_relative() > 1.0e-3, "{}", f.clip_relative());
        let c = f.covariance();
        // The clipped matrix is PSD: its factorization reproduces it.
        let g = CovarianceFactor::from_relative_covariance(&names(3), &c).unwrap();
        assert!(g.clip_relative() < 1.0e-10, "{}", g.clip_relative());
    }

    #[test]
    fn correlated_samples_reproduce_the_covariance() {
        use crate::sampling::{Design, Parameter, Scheme};
        let s = [0.03, 0.02];
        let cov = vec![
            s[0] * s[0],
            0.7 * s[0] * s[1],
            0.7 * s[0] * s[1],
            s[1] * s[1],
        ];
        let f = CovarianceFactor::from_relative_covariance(&names(2), &cov).unwrap();
        let d = Design::new(
            7,
            4000,
            vec![Parameter::new("p0", 0.0), Parameter::new("p1", 0.0)],
            Scheme::Random,
        )
        .with_correlation(f);
        let m = d.multipliers().unwrap();
        let c = sample_covariance(&m);
        for (got, want) in c.iter().zip(&cov) {
            assert!((got - want).abs() < 0.08 * s[0] * s[0], "{got} vs {want}");
        }
    }

    #[test]
    fn csv_round_trip_and_refusals() {
        let text = "name,a,b\na,4e-4,1e-4\nb,1e-4,9e-4\n";
        let f = CovarianceFactor::from_csv(text).unwrap();
        assert_eq!(f.names(), ["a".to_owned(), "b".to_owned()]);
        assert!(f.to_csv().starts_with("name,sigma,l0,l1\na,"));
        assert!(CovarianceFactor::from_csv("name,a,b\nb,1,0\na,0,1\n").is_err());
        assert!(CovarianceFactor::from_csv("name,a,b\na,1,0.5\nb,0.1,1\n").is_err());
        assert!(CovarianceFactor::from_csv("name,a,b\na,1,0,0\nb,1\n").is_err());
        assert!(CovarianceFactor::diagonal(&names(2), &[0.1, -0.1]).is_err());
        assert_eq!(sample_covariance(&[vec![3.0, 5.0]]), vec![0.0; 4]);
    }
}
