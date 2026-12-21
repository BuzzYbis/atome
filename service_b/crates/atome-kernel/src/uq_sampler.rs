// SPDX-License-Identifier: MIT

//! Creusot-verified Latin-hypercube sampling indices (`C19`, Milestone 8c).
//!
//! Every random number of an ensemble is a pure function of `(seed, replica, parameter, draw)`:
//! [`uniform_draw`] applies `SplitMix64` to the seed mixed with the counter
//! `((replica * n_params) + param) * n_draws + draw`, so a replica can be replayed alone, bit for
//! bit. `C19` proves:
//! 1. [`stream_counter`] returns that counter for every in-range coordinate whenever the three
//!    extents fit in `u64`, strictly below their product, and `None` otherwise; [`stream_decode`]
//!    inverts it and lemma `mixed_radix_unique` makes the map injective, so distinct draws never
//!    share a counter (`SplitMix64` is a bijection of `u64`, so they never share a random word
//!    either);
//! 2. [`lhs_swap_index`] maps a random word to a Fisher–Yates swap partner `j <= i`, so the
//!    shuffle never indexes out of range; the resulting strata permutation is then checked with
//!    `C15`'s proved `validate_perm_pair` (via [`crate::perm::invert_permutation`]);
//! 3. [`lhs_uniform`] lands in `(0, 1)` (Kani `check_lhs_uniform_open_unit_interval`) and in its
//!    stratum: the rounded numerator `s + v` stays in `[s, s + 1]` (Kani
//!    `check_lhs_stratum_numerator`), and IEEE-754 division rounds monotonically, so
//!    `(s + v) / n` lies between the rounded bounds `s / n` and `(s + 1) / n`;
//!    [`clamp_multiplier`] keeps every sampled multiplier inside `[lo, hi]`, hence strictly
//!    positive, NaN included (Kani `check_clamp_multiplier`).

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(creusot)]
use crate::batch_layout::{mul_ge_factor, radix_step_bound};
#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// A larger high digit outweighs any low digit: `a >= b + 1` and `n > 0` give `a n >= b n + n`.
#[logic]
#[requires(a >= b + 1 && n > 0)]
#[ensures(a * n >= b * n + n)]
pub fn high_digit_step(a: Int, b: Int, n: Int) {}

/// Mixed-radix digits are unique: `x * n + y == x2 * n + y2` with `0 <= y, y2 < n` forces
/// `x == x2` and `y == y2`.
#[logic]
#[requires(0 < n && 0 <= y && y < n && 0 <= y2 && y2 < n)]
#[requires(x * n + y == x2 * n + y2)]
#[ensures(x == x2 && y == y2)]
pub fn mixed_radix_unique(x: Int, y: Int, x2: Int, y2: Int, n: Int) {
    if x > x2 {
        high_digit_step(x, x2, n);
    } else if x2 > x {
        high_digit_step(x2, x, n);
    }
}

/// Counter of draw `draw` of parameter `param` of replica `replica`:
/// `((replica * n_params) + param) * n_draws + draw`. `None` when a coordinate is out of range or
/// `n_replicas * n_params * n_draws` overflows `u64`.
#[ensures(match result {
    Some(c) => replica@ < n_replicas@ && param@ < n_params@ && draw@ < n_draws@
        && c@ == (replica@ * n_params@ + param@) * n_draws@ + draw@
        && c@ < n_replicas@ * n_params@ * n_draws@,
    None => true,
})]
#[ensures(replica@ < n_replicas@ && param@ < n_params@ && draw@ < n_draws@
    && n_replicas@ * n_params@ * n_draws@ <= u64::MAX@ ==> result != None)]
#[must_use]
pub fn stream_counter(
    replica: u64,
    param: u64,
    draw: u64,
    n_replicas: u64,
    n_params: u64,
    n_draws: u64,
) -> Option<u64> {
    if replica >= n_replicas || param >= n_params || draw >= n_draws {
        return None;
    }
    let _ = snapshot! { mul_ge_factor(n_replicas@ * n_params@, n_draws@) };
    let rp = n_replicas.checked_mul(n_params)?;
    let _total = rp.checked_mul(n_draws)?;
    let _ = snapshot! { radix_step_bound(replica@, n_replicas@, param@, n_params@) };
    let _ = snapshot! {
        radix_step_bound(replica@ * n_params@ + param@, n_replicas@ * n_params@, draw@, n_draws@)
    };
    let row = replica * n_params + param;
    Some(row * n_draws + draw)
}

/// Inverse of [`stream_counter`]: the coordinate `(replica, param, draw)` of `counter`.
#[requires(n_params@ > 0 && n_draws@ > 0)]
#[ensures(result.1@ < n_params@ && result.2@ < n_draws@)]
#[ensures((result.0@ * n_params@ + result.1@) * n_draws@ + result.2@ == counter@)]
#[must_use]
pub fn stream_decode(counter: u64, n_params: u64, n_draws: u64) -> (u64, u64, u64) {
    let draw = counter % n_draws;
    let row = counter / n_draws;
    (row / n_params, row % n_params, draw)
}

/// Distinct in-range draws have distinct counters (two applications of [`mixed_radix_unique`]).
#[logic]
#[requires(0 < n_params && 0 < n_draws)]
#[requires(0 <= r && 0 <= p && p < n_params && 0 <= d && d < n_draws)]
#[requires(0 <= r2 && 0 <= p2 && p2 < n_params && 0 <= d2 && d2 < n_draws)]
#[requires((r * n_params + p) * n_draws + d == (r2 * n_params + p2) * n_draws + d2)]
#[ensures(r == r2 && p == p2 && d == d2)]
pub fn stream_counter_injective(
    r: Int,
    p: Int,
    d: Int,
    r2: Int,
    p2: Int,
    d2: Int,
    n_params: Int,
    n_draws: Int,
) {
    mixed_radix_unique(r * n_params + p, d, r2 * n_params + p2, d2, n_draws);
    mixed_radix_unique(r, p, r2, p2, n_params);
}

/// Fisher–Yates swap partner of position `i` from the random word `word`: `word mod (i + 1)`,
/// always `<= i` (modulo bias below `2^-44` for the at most `2^20` strata of an ensemble).
#[requires(i@ < u64::MAX@)]
#[ensures(result@ <= i@)]
#[must_use]
pub fn lhs_swap_index(word: u64, i: u64) -> u64 {
    word % (i + 1)
}

/// `SplitMix64` finalizer, a bijection of `u64`.
#[cfg(not(creusot))]
#[must_use]
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Random 64-bit word of `counter` in the stream of `seed`.
#[cfg(not(creusot))]
#[must_use]
pub fn draw_word(seed: u64, counter: u64) -> u64 {
    splitmix64(splitmix64(seed) ^ counter)
}

/// Uniform `[0, 1)` variate of `counter` in the stream of `seed` (53 random bits).
#[cfg(not(creusot))]
#[must_use]
pub fn uniform_draw(seed: u64, counter: u64) -> f64 {
    crate::cast::u64_to_f64(draw_word(seed, counter) >> 11)
        * (1.0 / 9_007_199_254_740_992.0)
}

// - constants section                                                                - //

/// Largest `f64` below `1`.
#[cfg(not(creusot))]
const ONE_BELOW: f64 = 1.0 - f64::EPSILON / 2.0;

// - functions section                                                                - //

/// Ghost `Real` theorem (`C40`): any probability strictly inside `(0, 1)` stays strictly inside
/// `(0, 1)` under reflection `1 - p`, preserving antisymmetry of `inverse_normal_cdf`.
#[logic]
#[requires(Real::from_int(0) < p && p < Real::from_int(1))]
#[ensures(Real::from_int(0) < Real::from_int(1) - p && Real::from_int(1) - p < Real::from_int(1))]
pub fn open_unit_prob_reflect(p: Real) {}

/// Validates that probability `p` lies strictly inside the open unit interval `(0, 1)` (`C40`)
/// before evaluating `inverse_normal_cdf`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `p` is non-finite or outside `(0, 1)`.
#[cfg(not(creusot))]
#[inline]
pub fn validate_open_unit_prob_f64(p: f64) -> Result<f64, SolverErr> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SolverErr::InvalidInput(format!(
            "probability p={p} outside open unit interval (0, 1)"
        )));
    }
    Ok(p)
}

/// Latin-hypercube uniform of stratum `stratum` of `n` with in-stratum offset `v in [0, 1)`:
/// `(stratum + v) / n`, kept inside `(0, 1)` so an inverse CDF stays finite.
///
/// Guards against `n == 0` and non-finite `v` so the result always lies strictly in `(0, 1)`.
#[cfg(not(creusot))]
#[must_use]
pub fn lhs_uniform(stratum: u32, n: u32, v: f64) -> f64 {
    if n == 0 || !v.is_finite() {
        return 0.5;
    }
    let raw = (f64::from(stratum) + v) / f64::from(n);
    if raw.is_nan() {
        0.5
    } else {
        raw.clamp(f64::MIN_POSITIVE, ONE_BELOW)
    }
}

/// Checked variant of [`lhs_uniform`] that rejects `n == 0`, `stratum >= n`, or `v` outside `[0, 1)`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if stratum/count/offset violate LHS invariants.
#[cfg(not(creusot))]
pub fn lhs_uniform_checked(stratum: u32, n: u32, v: f64) -> Result<f64, SolverErr> {
    if n == 0 || stratum >= n || !v.is_finite() || v < 0.0 || v >= 1.0 {
        return Err(SolverErr::InvalidInput(format!(
            "invalid LHS uniform inputs (stratum={stratum}, n={n}, v={v})"
        )));
    }
    Ok(((f64::from(stratum) + v) / f64::from(n)).clamp(f64::MIN_POSITIVE, ONE_BELOW))
}

/// Sampled multiplier clamped into `[lo, hi]` (`0 < lo <= hi` finite); a NaN maps to `lo`,
/// and invalid bounds (`!lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > hi`) fall back
/// safely to `1.0` so the multiplier stays finite and strictly positive.
#[cfg(not(creusot))]
#[must_use]
pub fn clamp_multiplier(m: f64, lo: f64, hi: f64) -> f64 {
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > hi {
        return 1.0;
    }
    if m.is_nan() { lo } else { m.max(lo).min(hi) }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn counters_round_trip_and_refuse_out_of_range() {
        let (nr, np, nd) = (5_u64, 3_u64, 2_u64);
        let mut expect = 0_u64;
        for r in 0..nr {
            for p in 0..np {
                for d in 0..nd {
                    assert_eq!(stream_counter(r, p, d, nr, np, nd), Some(expect));
                    assert_eq!(stream_decode(expect, np, nd), (r, p, d));
                    expect += 1;
                }
            }
        }
        assert_eq!(stream_counter(nr, 0, 0, nr, np, nd), None);
        assert_eq!(stream_counter(0, 0, 0, u64::MAX, 2, 2), None);
    }

    #[test]
    fn draws_replay_and_swaps_stay_in_range() {
        assert_eq!(uniform_draw(7, 42).to_bits(), uniform_draw(7, 42).to_bits());
        assert_ne!(uniform_draw(7, 42).to_bits(), uniform_draw(7, 43).to_bits());
        assert_ne!(uniform_draw(7, 42).to_bits(), uniform_draw(8, 42).to_bits());
        for i in [0_u64, 1, 2, 58, 1 << 40, u64::MAX - 1] {
            for w in [0_u64, 1, u64::MAX / 3, u64::MAX] {
                assert!(lhs_swap_index(w, i) <= i);
            }
        }
        assert_eq!(lhs_swap_index(58, 58), 58);
        assert_eq!(lhs_swap_index(59, 58), 0);
    }

    #[test]
    fn lhs_uniforms_and_multipliers_stay_in_range() {
        for (s, n) in [(0_u32, 59_u32), (58, 59), (0, 1)] {
            for v in [0.0, 0.5, ONE_BELOW] {
                let u = lhs_uniform(s, n, v);
                assert!(u > 0.0 && u < 1.0);
                assert!(u >= f64::from(s) / f64::from(n) || s == 0);
            }
        }
        assert_eq!(
            clamp_multiplier(f64::NAN, 0.1, 3.0).to_bits(),
            0.1_f64.to_bits()
        );
        assert!(clamp_multiplier(-2.0, 0.1, 3.0) > 0.0);
        assert!(clamp_multiplier(f64::INFINITY, 0.1, 3.0) <= 3.0);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{clamp_multiplier, lhs_uniform};

    /// For any `(stratum, n, v)` — including `n == 0`, `NaN`, and `Inf` — `lhs_uniform` returns a
    /// finite value strictly inside `(0, 1)`, so the inverse normal CDF of every draw stays finite.
    #[kani::proof]
    fn check_lhs_uniform_open_unit_interval() {
        let n: u32 = kani::any();
        let s: u32 = kani::any();
        let v: f64 = kani::any();
        let u = lhs_uniform(s, n, v);
        assert!(u.is_finite() && u > 0.0 && u < 1.0);
    }

    /// The rounded stratum numerator `s + v` stays inside `[s, s + 1]` for every offset in
    /// `[0, 1)`; with the monotone rounding of IEEE-754 division this puts `(s + v) / n` between
    /// the rounded stratum bounds `s / n` and `(s + 1) / n`.
    #[kani::proof]
    fn check_lhs_stratum_numerator() {
        let s: u32 = kani::any();
        let v: f64 = kani::any();
        kani::assume(s < 65_536);
        kani::assume(v.is_finite() && v >= 0.0 && v < 1.0);
        let x = f64::from(s) + v;
        assert!(x >= f64::from(s) && x <= f64::from(s) + 1.0);
    }

    /// Every sampled multiplier, NaN, infinities, and invalid bounds included, is finite and
    /// strictly positive, and lies in `[lo, hi]` whenever `0 < lo <= hi` are finite.
    #[kani::proof]
    fn check_clamp_multiplier() {
        let m: f64 = kani::any();
        let lo: f64 = kani::any();
        let hi: f64 = kani::any();
        let c = clamp_multiplier(m, lo, hi);
        assert!(c.is_finite() && c > 0.0);
        if lo.is_finite() && hi.is_finite() && lo > 0.0 && lo <= hi {
            assert!(c >= lo && c <= hi);
        }
    }
}
