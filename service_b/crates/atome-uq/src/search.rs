// SPDX-License-Identifier: MIT

//! Operational critical search: Brent root finding of a control parameter.
//!
//! In the operational mode of M8c every replica trims its control bank until `k_eff = 1` before
//! the quantities of interest are evaluated. [`BrentSearch`] is Brent's method (inverse quadratic
//! interpolation, secant and bisection steps, Brent 1973) written as a state machine: it proposes
//! the next point, the caller solves it and reports the value. A batch of replicas therefore
//! advances in lockstep, one batched solve per round, each replica with its own search;
//! [`critical_search`] drives one search with a closure.

use crate::UqError;

// - structures section                                                               - //

/// Result of a converged search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CriticalPoint {
    /// Control parameter at the root.
    pub position: f64,
    /// Function value there (`k - target`).
    pub residual: f64,
    /// Solves spent, the two bracket ends included.
    pub evaluations: usize,
}

// - enumerations section                                                             - //

/// State machine phase of [`BrentSearch`]: evaluate `lo`, then `hi`, iterate, or finish.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    NeedLo,
    NeedHi,
    Iterate,
    Done,
    Failed,
}

/// Brent's method as a steppable state machine on `f(x) = 0`, `x in [lo, hi]`.
#[derive(Clone, Debug)]
pub struct BrentSearch {
    phase: Phase,
    a: f64,
    b: f64,
    c: f64,
    fa: f64,
    fb: f64,
    fc: f64,
    d: f64,
    e: f64,
    tol_x: f64,
    tol_f: f64,
    evals: usize,
    max_evals: usize,
}

impl BrentSearch {
    // constructors
    /// A search on `[lo, hi]` stopping when the bracket is below `tol_x` or `|f| <= tol_f`, after
    /// at most `max_evals` solves.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] unless `lo < hi`, both finite, and `tol_x`, `tol_f` are
    /// finite and positive and `max_evals >= 3`.
    pub fn new(
        lo: f64,
        hi: f64,
        tol_x: f64,
        tol_f: f64,
        max_evals: usize,
    ) -> Result<Self, UqError> {
        let ok = lo.is_finite()
            && hi.is_finite()
            && lo < hi
            && tol_x.is_finite()
            && tol_x > 0.0
            && tol_f.is_finite()
            && tol_f > 0.0
            && max_evals >= 3;
        if !ok {
            return Err(UqError::InvalidInput(format!(
                "Brent search needs finite lo < hi and positive tolerances: [{lo}, {hi}] tol {tol_x}/{tol_f}, {max_evals} evaluations"
            )));
        }
        Ok(Self {
            phase: Phase::NeedLo,
            a: lo,
            b: hi,
            c: hi,
            fa: f64::NAN,
            fb: f64::NAN,
            fc: f64::NAN,
            d: hi - lo,
            e: hi - lo,
            tol_x,
            tol_f,
            evals: 0,
            max_evals,
        })
    }

    // functions
    /// The point to solve next, or `None` once converged.
    #[must_use]
    pub const fn next_point(&self) -> Option<f64> {
        match self.phase {
            Phase::NeedLo => Some(self.a),
            Phase::NeedHi | Phase::Iterate => Some(self.b),
            Phase::Done | Phase::Failed => None,
        }
    }

    /// Whether the search has converged.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// The root once converged.
    #[must_use]
    pub fn result(&self) -> Option<CriticalPoint> {
        (self.phase == Phase::Done).then_some(CriticalPoint {
            position: self.b,
            residual: self.fb,
            evaluations: self.evals,
        })
    }

    /// Reports `f(next_point())`.
    ///
    /// # Errors
    /// Returns [`UqError::InvalidInput`] for a non-finite value or a call after convergence,
    /// [`UqError::NonConverged`] if `[lo, hi]` does not bracket a root or the evaluation budget is
    /// spent.
    pub fn observe(&mut self, f: f64) -> Result<(), UqError> {
        if !f.is_finite() {
            return Err(UqError::InvalidInput(format!("search value {f}")));
        }
        self.evals += 1;
        match self.phase {
            Phase::NeedLo => {
                self.fa = f;
                self.phase = Phase::NeedHi;
                Ok(())
            }
            Phase::NeedHi => {
                self.fb = f;
                if (self.fa > 0.0 && self.fb > 0.0) || (self.fa < 0.0 && self.fb < 0.0) {
                    self.phase = Phase::Failed;
                    return Err(UqError::NonConverged(format!(
                        "[{}, {}] does not bracket the target (f {} and {})",
                        self.a, self.b, self.fa, self.fb
                    )));
                }
                self.c = self.b;
                self.fc = self.fb;
                self.phase = Phase::Iterate;
                self.advance()
            }
            Phase::Iterate => {
                self.fb = f;
                self.advance()
            }
            Phase::Done | Phase::Failed => {
                Err(UqError::InvalidInput("search already finished".to_owned()))
            }
        }
    }

    /// One Brent step from the latest `(b, fb)`: either converge or move `b` to the next point.
    fn advance(&mut self) -> Result<(), UqError> {
        // Maintain bracket invariant: `b` and `c` have opposite signs.
        if (self.fb > 0.0 && self.fc > 0.0) || (self.fb < 0.0 && self.fc < 0.0) {
            self.c = self.a;
            self.fc = self.fa;
            self.d = self.b - self.a;
            self.e = self.d;
        }
        // Keep `b` as the best current estimate (`|f(b)| <= |f(c)|`).
        if self.fc.abs() < self.fb.abs() {
            self.a = self.b;
            self.b = self.c;
            self.c = self.a;
            self.fa = self.fb;
            self.fb = self.fc;
            self.fc = self.fa;
        }
        let tol1 = 2.0 * f64::EPSILON * self.b.abs() + 0.5 * self.tol_x;
        let xm = 0.5 * (self.c - self.b);
        if xm.abs() <= tol1 || self.fb.abs() <= self.tol_f {
            self.phase = Phase::Done;
            return Ok(());
        }
        if self.evals >= self.max_evals {
            self.phase = Phase::Failed;
            return Err(UqError::NonConverged(format!(
                "Brent search: {} evaluations, bracket half-width {xm:e}, residual {:e}",
                self.evals, self.fb
            )));
        }
        if self.e.abs() >= tol1 && self.fa.abs() > self.fb.abs() {
            let s = self.fb / self.fa;
            let (mut p, mut q);
            if (self.a - self.c).abs() <= f64::MIN_POSITIVE {
                // Secant step when `a` and `c` coincide (only two distinct points).
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                // Inverse quadratic interpolation through `(a, fa)`, `(b, fb)`, `(c, fc)`.
                let qq = self.fa / self.fc;
                let r = self.fb / self.fc;
                p = s * (2.0 * xm * qq * (qq - r) - (self.b - self.a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            // Accept interpolation only if it stays inside 3/4 of the bracket and halves `e`.
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (self.e * q).abs();
            if 2.0 * p < min1.min(min2) {
                self.e = self.d;
                self.d = p / q;
            } else {
                self.d = xm;
                self.e = self.d;
            }
        } else {
            self.d = xm;
            self.e = self.d;
        }
        self.a = self.b;
        self.fa = self.fb;
        self.b += if self.d.abs() > tol1 {
            self.d
        } else {
            // Enforce a minimum step toward `c` to guarantee bracket shrinkage.
            tol1.copysign(xm)
        };
        Ok(())
    }
}

// - functions section                                                                - //

/// Root of `value(x) - target` on `[lo, hi]` by Brent's method.
///
/// # Errors
/// Returns the errors of [`BrentSearch`] and of `value`.
pub fn critical_search<F>(
    mut value: F,
    lo: f64,
    hi: f64,
    target: f64,
    tol_x: f64,
    tol_f: f64,
    max_evals: usize,
) -> Result<CriticalPoint, UqError>
where
    F: FnMut(f64) -> Result<f64, UqError>,
{
    let mut s = BrentSearch::new(lo, hi, tol_x, tol_f, max_evals)?;
    while let Some(x) = s.next_point() {
        s.observe(value(x)? - target)?;
    }
    s.result().ok_or_else(|| {
        UqError::NonConverged("Brent search ended without a root".to_owned())
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "tests unwrap fixtures")]
    use super::*;

    #[test]
    fn finds_roots_of_monotone_and_curved_functions() {
        // A rod-worth-like S-curve: k(x) = 1.05 - 0.1 (3x^2 - 2x^3).
        let k = |x: f64| Ok(1.05 - 0.1 * (3.0 * x * x - 2.0 * x * x * x));
        let p = critical_search(k, 0.0, 1.0, 1.0, 1.0e-12, 1.0e-12, 60).unwrap();
        let want = k(p.position).unwrap();
        assert!((want - 1.0).abs() <= 1.0e-12, "{p:?}");
        assert!(p.evaluations < 15, "{p:?}");
        let cubic = |x: f64| Ok(x * x * x - 2.0 * x - 5.0);
        let r = critical_search(cubic, 2.0, 3.0, 0.0, 1.0e-14, 1.0e-300, 80).unwrap();
        assert!(
            (r.position - 2.094_551_481_542_327).abs() < 1.0e-12,
            "{r:?}"
        );
    }

    #[test]
    fn lockstep_searches_advance_independently() {
        let targets = [0.2_f64, 0.5, 0.9];
        let mut searches: Vec<BrentSearch> = targets
            .iter()
            .map(|_| BrentSearch::new(0.0, 1.0, 1.0e-13, 1.0e-13, 60).unwrap())
            .collect();
        let mut rounds = 0;
        while searches.iter().any(|s| !s.is_done()) {
            rounds += 1;
            for (s, t) in searches.iter_mut().zip(targets) {
                if let Some(x) = s.next_point() {
                    s.observe(x.sqrt() - t).unwrap();
                }
            }
        }
        for (s, t) in searches.iter().zip(targets) {
            let p = s.result().unwrap();
            assert!((p.position.sqrt() - t).abs() < 1.0e-12, "{p:?}");
        }
        assert!(rounds < 20);
    }

    #[test]
    fn unbracketed_and_bad_searches_are_refused() {
        assert!(
            critical_search(|x| Ok(x + 2.0), 0.0, 1.0, 0.0, 1.0e-9, 1.0e-9, 20).is_err()
        );
        assert!(BrentSearch::new(1.0, 0.0, 1.0e-9, 1.0e-9, 20).is_err());
        let mut s = BrentSearch::new(0.0, 1.0, 1.0e-9, 1.0e-9, 20).unwrap();
        assert!(s.observe(f64::NAN).is_err());
        let mut unbr = BrentSearch::new(0.0, 1.0, 1.0e-9, 1.0e-9, 20).unwrap();
        unbr.observe(1.0).unwrap();
        assert!(unbr.observe(2.0).is_err());
        assert_eq!(unbr.next_point(), None);
    }
}
