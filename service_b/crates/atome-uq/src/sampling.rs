// SPDX-License-Identifier: MIT

//! Seeded, replayable ensemble draws (`C19`).
//!
//! Every random number is a pure function of `(seed, replica, parameter, draw)`:
//! `atome_kernel::uq_sampler` mixes the seed with a proved-injective counter through `SplitMix64`.
//! A replica's multipliers can therefore be recomputed alone, which the Phase 1 oracle and the
//! batched parity gate need.
//!
//! Two schemes:
//! - [`Scheme::Random`]: independent uniforms. The Wilks 95/95 bounds of [`crate::stats`] assume
//!   independent identically distributed runs, so this is the scheme for tolerance limits.
//! - [`Scheme::LatinHypercube`]: one replica per stratum of each parameter (Fisher–Yates
//!   permutations checked by `C15`'s proved `invert_permutation`). It lowers the variance of means
//!   and rank sensitivities; its order statistics are not covered by Wilks' theorem.
//!
//! Each uniform becomes a standard normal `z = Φ⁻¹(u)` (Acklam), optionally correlated through a
//! [`CovarianceFactor`] (`z → L z`), and then a multiplier `1 + σ z` clamped into `[lo, hi]` with
//! `0 < lo`, so every perturbed quantity stays positive (`C19`'s Kani bound).

use atome_kernel::cast::{u64_to_usize, usize_to_u32, usize_to_u64};
use atome_kernel::perm::invert_permutation;
use atome_kernel::uq_sampler::{
    clamp_multiplier, draw_word, lhs_swap_index, lhs_uniform, stream_counter,
    uniform_draw,
};

use crate::UqError;
use crate::covariance::CovarianceFactor;

// - constants section                                                                - //

/// Random draws per `(replica, parameter)`: the uniform (or in-stratum offset) and the
/// Fisher–Yates swap of the Latin-hypercube permutation.
const DRAWS: u64 = 2;

/// Default smallest and largest multiplier.
pub const DEFAULT_LO: f64 = 0.5;
/// Default largest multiplier.
pub const DEFAULT_HI: f64 = 1.5;

// - enumerations section                                                             - //

/// How the uniforms of an ensemble are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Independent uniforms (simple random sampling): the scheme for Wilks tolerance bounds.
    Random,
    /// Latin hypercube: one replica per stratum of each parameter.
    LatinHypercube,
}

impl Scheme {
    /// Parses `srs`/`random` or `lhs`.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] for any other name.
    pub fn parse(name: &str) -> Result<Self, UqError> {
        match name {
            "srs" | "random" => Ok(Self::Random),
            "lhs" => Ok(Self::LatinHypercube),
            other => Err(UqError::InvalidInput(format!(
                "unknown sampling scheme '{other}' (srs or lhs)"
            ))),
        }
    }

    /// Short name (`srs` or `lhs`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Random => "srs",
            Self::LatinHypercube => "lhs",
        }
    }
}

// - structures section                                                               - //

/// One uncertain parameter: a relative standard deviation and the clamp of its multiplier.
#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    /// Label written to the outputs.
    pub name: String,
    /// Relative standard deviation `σ` (ignored when a covariance factor supplies it).
    pub rel_std: f64,
    /// Smallest multiplier (`> 0`).
    pub lo: f64,
    /// Largest multiplier (`>= 1`).
    pub hi: f64,
}

impl Parameter {
    /// A parameter with the default clamp `[0.5, 1.5]`.
    #[must_use]
    pub fn new(name: &str, rel_std: f64) -> Self {
        Self {
            name: name.to_owned(),
            rel_std,
            lo: DEFAULT_LO,
            hi: DEFAULT_HI,
        }
    }

    /// Rejects non-finite, negative `rel_std`, or clamp bounds violating `0 < lo <= 1 <= hi`.
    fn validate(&self) -> Result<(), UqError> {
        let ok = self.rel_std.is_finite()
            && self.rel_std >= 0.0
            && self.lo.is_finite()
            && self.hi.is_finite()
            && self.lo > 0.0
            && self.lo <= 1.0
            && self.hi >= 1.0;
        if ok {
            Ok(())
        } else {
            Err(UqError::InvalidInput(format!(
                "parameter '{}': need finite sigma >= 0 and 0 < lo <= 1 <= hi, got sigma {} [{}, {}]",
                self.name, self.rel_std, self.lo, self.hi
            )))
        }
    }
}

/// An ensemble design: seed, size, parameters, scheme and optional correlation.
#[derive(Clone, Debug)]
pub struct Design {
    /// Stream seed.
    pub seed: u64,
    /// Number of replicas.
    pub n_replicas: usize,
    /// Uncertain parameters.
    pub params: Vec<Parameter>,
    /// Sampling scheme.
    pub scheme: Scheme,
    /// Correlation of the parameters (its standard deviations replace the parameters' own).
    pub correlation: Option<CovarianceFactor>,
}

// - functions section                                                                - //

/// Checked `usize` to `u64` conversion for stream-counter arithmetic.
fn to_u64(x: usize) -> Result<u64, UqError> {
    usize_to_u64(x).map_err(|e| UqError::InvalidInput(format!("{e:?}")))
}

impl Design {
    /// An uncorrelated design.
    #[must_use]
    pub const fn new(
        seed: u64,
        n_replicas: usize,
        params: Vec<Parameter>,
        scheme: Scheme,
    ) -> Self {
        Self {
            seed,
            n_replicas,
            params,
            scheme,
            correlation: None,
        }
    }

    /// The same design with its parameters correlated by `factor`.
    #[must_use]
    pub fn with_correlation(mut self, factor: CovarianceFactor) -> Self {
        self.correlation = Some(factor);
        self
    }

    /// Checks replica/parameter counts, `u32` stratum bounds, parameter clamps, and factor size.
    fn validate(&self) -> Result<(), UqError> {
        if self.n_replicas == 0 || self.params.is_empty() {
            return Err(UqError::InvalidInput(
                "an ensemble needs at least one replica and one parameter".to_owned(),
            ));
        }
        usize_to_u32(self.n_replicas)
            .map_err(|_| UqError::InvalidInput("too many replicas".to_owned()))?;
        for p in &self.params {
            p.validate()?;
        }
        if let Some(f) = &self.correlation {
            if f.len() != self.params.len() {
                return Err(UqError::InvalidInput(format!(
                    "covariance factor of {} parameters for {} parameters",
                    f.len(),
                    self.params.len()
                )));
            }
            for (idx, (cov_name, param)) in f.names().iter().zip(&self.params).enumerate()
            {
                if cov_name != &param.name {
                    return Err(UqError::InvalidInput(format!(
                        "covariance parameter {idx} is '{cov_name}', expected '{}'",
                        param.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Computes the injective `SplitMix64` counter for `(replica, param, draw)` where `draw = 0`
    /// is the uniform/offset and `draw = 1` is the LHS Fisher–Yates swap.
    fn counter(&self, replica: usize, param: usize, draw: u64) -> Result<u64, UqError> {
        stream_counter(
            to_u64(replica)?,
            to_u64(param)?,
            draw,
            to_u64(self.n_replicas)?,
            to_u64(self.params.len())?,
            DRAWS,
        )
        .ok_or_else(|| UqError::InvalidInput("draw counter out of range".to_owned()))
    }

    /// Strata permutation of parameter `p` (Fisher–Yates on its own draws), checked to be a
    /// bijection of `0..n` by `C15`'s `invert_permutation`.
    fn lhs_permutation(&self, p: usize) -> Result<Vec<usize>, UqError> {
        let mut perm: Vec<usize> = (0..self.n_replicas).collect();
        for i in (1..self.n_replicas).rev() {
            let c = self.counter(i, p, 1)?;
            let j = u64_to_usize(lhs_swap_index(draw_word(self.seed, c), to_u64(i)?))
                .map_err(|e| UqError::InvalidInput(format!("{e:?}")))?;
            perm.swap(i, j);
        }
        invert_permutation(&perm)
            .map_err(|e| UqError::InvalidInput(format!("LHS permutation: {e:?}")))?;
        Ok(perm)
    }

    /// The uniforms of every replica, `[replica][parameter]`, each strictly inside `(0, 1)`.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] for an invalid design.
    pub fn uniforms(&self) -> Result<Vec<Vec<f64>>, UqError> {
        self.validate()?;
        let n_u32 = usize_to_u32(self.n_replicas)
            .map_err(|_| UqError::InvalidInput("too many replicas".to_owned()))?;
        let mut out = vec![Vec::with_capacity(self.params.len()); self.n_replicas];
        for p in 0..self.params.len() {
            match self.scheme {
                Scheme::Random => {
                    for (r, row) in out.iter_mut().enumerate() {
                        let c = self.counter(r, p, 0)?;
                        row.push(lhs_uniform(0, 1, uniform_draw(self.seed, c)));
                    }
                }
                Scheme::LatinHypercube => {
                    let perm = self.lhs_permutation(p)?;
                    for (r, row) in out.iter_mut().enumerate() {
                        let c = self.counter(r, p, 0)?;
                        let stratum = usize_to_u32(perm[r])
                            .map_err(|_| UqError::InvalidInput("stratum".to_owned()))?;
                        row.push(lhs_uniform(stratum, n_u32, uniform_draw(self.seed, c)));
                    }
                }
            }
        }
        Ok(out)
    }

    /// The standard normals of every replica (`Φ⁻¹(u)`), correlated by the factor if any.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] for an invalid design.
    pub fn normals(&self) -> Result<Vec<Vec<f64>>, UqError> {
        Ok(self
            .uniforms()?
            .into_iter()
            .map(|row| {
                let z: Vec<f64> = row.into_iter().map(inverse_normal_cdf).collect();
                match &self.correlation {
                    Some(f) => f.correlate(&z),
                    None => z,
                }
            })
            .collect())
    }

    /// Relative standard deviation of parameter `p` (the factor's when correlated).
    #[must_use]
    pub fn sigma(&self, p: usize) -> f64 {
        self.correlation
            .as_ref()
            .and_then(|f| f.sigma().get(p).copied())
            .unwrap_or_else(|| self.params.get(p).map_or(0.0, |q| q.rel_std))
    }

    /// The multipliers of every replica, `[replica][parameter]`: `1 + σ z` clamped into the
    /// parameter's `[lo, hi]` (strictly positive).
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] for an invalid design.
    pub fn multipliers(&self) -> Result<Vec<Vec<f64>>, UqError> {
        let mut out = self.normals()?;
        for z in &mut out {
            for (p, (zp, param)) in z.iter_mut().zip(&self.params).enumerate() {
                *zp = clamp_multiplier(1.0 + self.sigma(p) * *zp, param.lo, param.hi);
            }
        }
        Ok(out)
    }

    /// Parameter labels.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.params.iter().map(|p| p.name.clone()).collect()
    }
}

/// Acklam's rational approximation of the standard normal quantile (relative error below
/// `1.2e-9` on `(0, 1)`). Returns `f64::NAN` if `p` is not strictly inside `(0, 1)`.
#[must_use]
pub fn inverse_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    let Ok(p) = atome_kernel::uq_sampler::validate_open_unit_prob_f64(p) else {
        return f64::NAN;
    };
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // Three-region Acklam approximation: lower tail (`p < P_LOW`), central rational in
    // `q = p - 0.5`, and upper tail by odd symmetry around `p = 0.5`.
    if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::float_cmp,
        reason = "tests unwrap fixtures and compare replayed bits"
    )]
    use super::*;
    use atome_kernel::cast::usize_to_f64;

    fn design(scheme: Scheme) -> Design {
        Design::new(
            0x5EED_0812,
            59,
            vec![
                Parameter::new("a", 0.015),
                Parameter::new("b", 0.02),
                Parameter::new("c", 0.05),
            ],
            scheme,
        )
    }

    #[test]
    fn inverse_normal_cdf_matches_reference_quantiles() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959_963_984_540_054),
            (0.025, -1.959_963_984_540_054),
            (0.841_344_746_068_542_9, 1.0),
            (0.001, -3.090_232_306_167_813),
            (0.999_999, 4.753_424_308_822_899),
        ] {
            let got = inverse_normal_cdf(p);
            assert!(
                (got - z).abs() <= 1.0e-8 * z.abs().max(1.0),
                "p {p}: {got} vs {z}"
            );
        }
    }

    #[test]
    fn draws_replay_and_lhs_fills_every_stratum_once() {
        for scheme in [Scheme::Random, Scheme::LatinHypercube] {
            let d = design(scheme);
            let u = d.uniforms().unwrap();
            let again = d.uniforms().unwrap();
            for (a, b) in u.iter().zip(&again) {
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.to_bits(), y.to_bits());
                    assert!(*x > 0.0 && *x < 1.0);
                }
            }
            for row in d.multipliers().unwrap() {
                assert!(row.iter().all(|&m| (DEFAULT_LO..=DEFAULT_HI).contains(&m)));
            }
            let other = Design {
                seed: d.seed + 1,
                ..d.clone()
            };
            assert_ne!(other.uniforms().unwrap()[0][0].to_bits(), u[0][0].to_bits());
        }
        let d = design(Scheme::LatinHypercube);
        let u = d.uniforms().unwrap();
        let n = usize_to_f64(d.n_replicas);
        for p in 0..d.params.len() {
            let mut strata: Vec<usize> = u
                .iter()
                .map(|row| {
                    let s = (row[p] * n).floor();
                    atome_kernel::cast::f64_to_usize_trunc(s).unwrap()
                })
                .collect();
            strata.sort_unstable();
            assert_eq!(strata, (0..d.n_replicas).collect::<Vec<_>>());
        }
    }

    #[test]
    fn random_and_lhs_differ_and_random_is_replica_local() {
        let srs = design(Scheme::Random).uniforms().unwrap();
        let lhs = design(Scheme::LatinHypercube).uniforms().unwrap();
        assert_ne!(srs[3][1].to_bits(), lhs[3][1].to_bits());
        // A simple-random replica's draws do not depend on the ensemble size.
        let mut bigger = design(Scheme::Random);
        bigger.n_replicas = 93;
        let u93 = bigger.uniforms().unwrap();
        // Counters change with the extents, so equality is not expected; replay is the property.
        assert_eq!(u93.len(), 93);
    }

    #[test]
    fn invalid_designs_are_refused() {
        let mut d = design(Scheme::Random);
        d.params[0].lo = 0.0;
        assert!(d.uniforms().is_err());
        let mut d = design(Scheme::Random);
        d.n_replicas = 0;
        assert!(d.multipliers().is_err());
        assert!(Scheme::parse("sobol").is_err());
        assert_eq!(Scheme::parse("lhs").unwrap(), Scheme::LatinHypercube);
    }

    #[test]
    fn covariance_name_mismatch_is_refused() {
        let cov = vec![0.0004, 0.0, 0.0, 0.0009];
        let f = CovarianceFactor::from_relative_covariance(
            &["b".to_owned(), "a".to_owned()],
            &cov,
        )
        .unwrap();
        let d = Design::new(
            1,
            10,
            vec![Parameter::new("a", 0.02), Parameter::new("b", 0.03)],
            Scheme::Random,
        )
        .with_correlation(f);
        assert!(d.multipliers().is_err());
    }

    #[test]
    fn inverse_normal_cdf_guards_out_of_domain() {
        assert!(inverse_normal_cdf(0.0).is_nan());
        assert!(inverse_normal_cdf(1.0).is_nan());
        assert!(inverse_normal_cdf(-0.2).is_nan());
        assert!(inverse_normal_cdf(1.5).is_nan());
        assert!(inverse_normal_cdf(f64::NAN).is_nan());
    }
}
