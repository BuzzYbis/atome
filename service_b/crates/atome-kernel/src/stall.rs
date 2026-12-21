// SPDX-License-Identifier: MIT

//! Creusot-verified stall-aware stopping rules (`C32`, Milestone 8b Pass 16).
//!
//! Two hot-path iterations decide from their last update whether to go on, and both used to stall
//! on round-off (`docs/REVIEW.md` §19):
//! 1. **The CMFD no-progress record.** The CMFD driver hands a solve to the Wielandt fallback after
//!    `window` cycles without a new best fission-source change. A failed convergence check also
//!    renews the record when its residual is a new low ([`failed_check_restarts`]): the round-off
//!    deltas of a near-converged warm start's first cycle are no measure of progress. `C32` proves
//!    the cycle bookkeeping: [`progress_best_cycle`] keeps `best_cycle <= cycle`, and [`no_progress`]
//!    holds exactly from `window` cycles after the last renewal, so a solve stuck at a residual floor
//!    still reaches the fallback.
//! 2. **The pin Picard stop.** [`picard_stop`] ends the radial pin iteration at its tolerance, or
//!    once an update below the TDMA round-off floor ([`picard_round_off_floor`]) has stopped
//!    shrinking. Kani bounds the floating-point rule (`check_picard_stop`): it always stops at the
//!    tolerance, never stops a shrinking update above it, never stops above the floor, and never
//!    stops on a NaN update; and the floor of a pin up to `4,096` shells at up to `1e5 K` is finite
//!    and non-negative (`check_picard_round_off_floor`).

use creusot_std::prelude::*;

// - functions section                                                                - //

/// Cycle of the CMFD progress record after cycle `cycle`: `cycle` when the record was renewed (a
/// new best fission-source change, or a failed check at a new lowest residual), else unchanged.
#[requires(best_cycle@ <= cycle@)]
#[ensures(result@ <= cycle@)]
#[ensures(renewed ==> result@ == cycle@)]
#[ensures(!renewed ==> result@ == best_cycle@)]
#[must_use]
pub fn progress_best_cycle(best_cycle: usize, cycle: usize, renewed: bool) -> usize {
    if renewed { cycle } else { best_cycle }
}

/// Whether `window` cycles have passed since the record at `best_cycle` (the no-progress fallback
/// trigger), in the overflow-free form of `cycle >= best_cycle + window`.
#[requires(best_cycle@ <= cycle@)]
#[ensures(result == (cycle@ >= best_cycle@ + window@))]
#[must_use]
pub fn no_progress(cycle: usize, best_cycle: usize, window: usize) -> bool {
    cycle - best_cycle >= window
}

/// Logic model of the record after one cycle (see [`progress_best_cycle`]).
#[logic(open)]
pub fn record_after(best: Int, cycle: Int, renewed: bool) -> Int {
    if renewed { cycle } else { best }
}

/// Bounded fallback latency: from a record at `best`, cycles without a renewal keep it, so the
/// trigger is off for the `window` cycles that follow and on from `best + window`.
#[logic]
#[requires(0 <= best && best <= cycle && 0 <= window)]
#[ensures(record_after(best, cycle, false) == best)]
#[ensures(cycle < best + window ==> !(cycle >= record_after(best, cycle, false) + window))]
#[ensures(cycle >= best + window ==> cycle >= record_after(best, cycle, false) + window)]
#[ensures(record_after(best, cycle, true) == cycle)]
pub fn no_progress_latency(best: Int, cycle: Int, window: Int) {}

/// Whether a failed CMFD convergence check renews the progress record: its residual is strictly
/// below the lowest residual of the earlier failed checks (`false` for a NaN residual, so the stored
/// low only ever decreases).
#[cfg(not(creusot))]
#[must_use]
pub fn failed_check_restarts(res: f64, best_check_res: f64) -> bool {
    res < best_check_res
}

// - constants section                                                                - //

/// Round-off floor of a converged pin Picard update, in units of `EPS * t_max` per radial shell.
///
/// The TDMA reproduces a converged profile only to a few ulps per shell of its hottest shell: at
/// `2,400 K` the updates of a `104`-shell pin settle between `4e-11` and `1.7e-10 K`, above the
/// `1e-11 K` verification tolerance. Before this floor the iteration wandered on round-off until a
/// lucky update or its iteration cap: 44.4 iterations per pin on average in `profile th --fine`,
/// 8.9 with it.
#[cfg(not(creusot))]
pub const PICARD_FLOOR_ULPS_PER_SHELL: f64 = 8.0;

// - functions section                                                                - //

/// Round-off floor of the updates of an `n_shells` pin TDMA whose hottest shell is at `t_max`.
///
/// Returns `0.0` for non-finite or negative `t_max` so a diverging solve can never produce an
/// infinite floor.
#[cfg(not(creusot))]
#[must_use]
pub fn picard_round_off_floor(n_shells: usize, t_max: f64) -> f64 {
    if !t_max.is_finite() || t_max <= 0.0 {
        return 0.0;
    }
    let floor = PICARD_FLOOR_ULPS_PER_SHELL
        * crate::cast::usize_to_f64(n_shells)
        * f64::EPSILON
        * t_max;
    if floor.is_finite() && floor >= 0.0 {
        floor
    } else {
        0.0
    }
}

/// Whether a Picard iteration stops after an update of size `max_diff` (the previous one was
/// `prev_diff`, `f64::INFINITY` before the first): below `tol`, or at most `floor` without having
/// shrunk, so that further updates are round-off.
///
/// Rejects non-finite or negative `max_diff`, non-finite or non-positive `tol`, and non-finite or
/// negative `floor` so a corrupted or diverging iterate never falsely stops.
#[cfg(not(creusot))]
#[must_use]
pub fn picard_stop_below(max_diff: f64, prev_diff: f64, tol: f64, floor: f64) -> bool {
    if !max_diff.is_finite() || max_diff < 0.0 || !tol.is_finite() || tol <= 0.0 {
        return false;
    }
    if max_diff < tol {
        return true;
    }
    if !floor.is_finite() || floor < 0.0 || prev_diff.is_nan() {
        return false;
    }
    max_diff <= floor && max_diff >= prev_diff
}

/// [`picard_stop_below`] at the round-off floor of an `n_shells` pin TDMA whose hottest shell is at
/// `t_max` ([`picard_round_off_floor`]).
#[cfg(not(creusot))]
#[must_use]
pub fn picard_stop(
    max_diff: f64,
    prev_diff: f64,
    tol: f64,
    n_shells: usize,
    t_max: f64,
) -> bool {
    picard_stop_below(
        max_diff,
        prev_diff,
        tol,
        picard_round_off_floor(n_shells, t_max),
    )
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picard_stop_follows_the_tolerance_and_the_floor() {
        let (n, t_max) = (104, 2_400.0);
        let floor = picard_round_off_floor(n, t_max);
        assert!(floor > 4.0e-10 && floor < 5.0e-10);
        assert!(picard_stop(5.0e-12, f64::INFINITY, 1.0e-11, n, t_max));
        assert!(!picard_stop(1.0e-10, 2.0e-10, 1.0e-11, n, t_max));
        assert!(picard_stop(1.0e-10, 0.9e-10, 1.0e-11, n, t_max));
        assert!(!picard_stop(1.0e-9, 0.5e-9, 1.0e-11, n, t_max));
        assert!(!picard_stop(f64::NAN, f64::INFINITY, 1.0e-11, n, t_max));
        assert!(!picard_stop(1.0e50, 1.0e10, 1.0e-11, n, f64::INFINITY));
        assert!(!picard_stop(-1.0, f64::INFINITY, 1.0e-11, n, t_max));
        assert!(!picard_stop_below(1.0e5, 1.0e2, 1.0e-11, f64::INFINITY));
    }

    #[test]
    fn the_record_renews_only_on_a_new_low() {
        let mut best = f64::INFINITY;
        let mut renewals = 0;
        for res in [4.5e-7, 5.0e-7, 1.0e-8, 1.0e-8, f64::NAN, 2.0e-9] {
            if failed_check_restarts(res, best) {
                best = res;
                renewals += 1;
            }
        }
        assert_eq!((renewals, best), (3, 2.0e-9));
        assert_eq!(progress_best_cycle(3, 7, true), 7);
        assert_eq!(progress_best_cycle(3, 7, false), 3);
        assert!(!no_progress(14, 3, 12) && no_progress(15, 3, 12));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{picard_round_off_floor, picard_stop_below};

    /// For any inputs: never stops on NaN, Inf, or negative `max_diff`; never stops on non-finite
    /// `floor` above `tol`; stops below valid `tol`; never stops a shrinking update above `tol`.
    #[kani::proof]
    fn check_picard_stop() {
        let max_diff: f64 = kani::any();
        let prev_diff: f64 = kani::any();
        let tol: f64 = kani::any();
        let floor: f64 = kani::any();
        let stop = picard_stop_below(max_diff, prev_diff, tol, floor);
        if !max_diff.is_finite() || max_diff < 0.0 || !tol.is_finite() || tol <= 0.0 {
            assert!(!stop);
        } else {
            if max_diff < tol {
                assert!(stop);
            }
            if max_diff >= tol
                && (!floor.is_finite() || floor < 0.0 || prev_diff.is_nan())
            {
                assert!(!stop);
            }
            if max_diff >= tol && max_diff < prev_diff {
                assert!(!stop);
            }
            if stop && max_diff >= tol {
                assert!(floor.is_finite() && max_diff <= floor && max_diff >= prev_diff);
            }
        }
    }

    /// The round-off floor is always finite and non-negative for every `n_shells` and `t_max`
    /// (including `NaN`, `+Inf`, `-Inf`, and negative inputs).
    #[kani::proof]
    fn check_picard_round_off_floor() {
        let n_shells: usize = kani::any();
        let t_max: f64 = kani::any();
        let floor = picard_round_off_floor(n_shells, t_max);
        assert!(floor.is_finite() && floor >= 0.0);
    }
}
