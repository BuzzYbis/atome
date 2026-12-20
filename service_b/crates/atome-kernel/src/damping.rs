// SPDX-License-Identifier: MIT

//! Creusot-verified odCMFD prolongation damping ladder (Milestone 7 performance pass 13, `C28`).
//!
//! The multiplicative CMFD prolongation is relaxed by `omega = 2^-level` with
//! `level in 0..=DAMPING_MAX_LEVEL` (`omega in {1, 1/2, 1/4, 1/8}`). A cycle whose fission-source
//! change spikes deepens the level (halves `omega`, floor `1/8`); every other cycle lifts it
//! (doubles `omega`, cap `1`). `C28` proves the schedule the CMFD driver relies on:
//! 1. [`damping_level_next`] stays in `0..=DAMPING_MAX_LEVEL` and is exactly `min(level + 1, 3)`
//!    after a spike and `max(level - 1, 0)` otherwise, so the ladder cannot stick at a damped
//!    level once the spikes stop (lemma `calm_cycles_restore_full_prolongation`: three calm
//!    cycles from any level reach `omega = 1`);
//! 2. [`damping_accepts_convergence`] holds exactly at level `0`: a converged eigenpair is only
//!    accepted from a cycle that applied the full prolongation;
//! 3. [`damping_omega`] maps each level to its exact power of two (Kani: the level ladder
//!    reproduces the floating-point rule `max(omega / 2, 1/8)` / `min(2 omega, 1)` bit for bit).

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Deepest damping level (`omega = 1/8`).
pub const DAMPING_MAX_LEVEL: u8 = 3;

// - functions section                                                                - //

/// Level after one CMFD cycle: one step deeper after a fission-source spike (capped at
/// [`DAMPING_MAX_LEVEL`]), one step back towards the full prolongation otherwise.
#[requires(level@ <= 3)]
#[ensures(result@ <= 3)]
#[ensures(spike ==> result@ == if level@ < 3 { level@ + 1 } else { 3 })]
#[ensures(!spike ==> result@ == if level@ > 0 { level@ - 1 } else { 0 })]
#[must_use]
pub fn damping_level_next(level: u8, spike: bool) -> u8 {
    if spike {
        if level < DAMPING_MAX_LEVEL {
            level + 1
        } else {
            DAMPING_MAX_LEVEL
        }
    } else if level > 0 {
        level - 1
    } else {
        0
    }
}

/// Logic model of [`damping_level_next`] after a calm (spike-free) cycle.
#[logic(open)]
pub fn calm_step(level: Int) -> Int {
    if level > 0 { level - 1 } else { 0 }
}

/// Three calm cycles from any admissible level restore the full prolongation (`level 0`).
#[logic]
#[requires(0 <= level && level <= 3)]
#[ensures(calm_step(calm_step(calm_step(level))) == 0)]
pub fn calm_cycles_restore_full_prolongation(level: Int) {}

/// Whether a cycle at `level` may accept convergence: only with the full prolongation.
#[ensures(result == (level@ == 0))]
#[must_use]
pub fn damping_accepts_convergence(level: u8) -> bool {
    level == 0
}

/// Relaxation factor `omega = 2^-level` of an admissible level (exact powers of two).
#[cfg(not(creusot))]
#[must_use]
pub fn damping_omega(level: u8) -> f64 {
    match level {
        0 => 1.0,
        1 => 0.5,
        2 => 0.25,
        _ => 0.125,
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the ladder values are exact powers of two"
)]
mod tests {
    use super::*;

    #[test]
    fn ladder_matches_the_float_halve_double_rule() {
        for level in 0..=DAMPING_MAX_LEVEL {
            let w = damping_omega(level);
            assert_eq!(
                damping_omega(damping_level_next(level, true)),
                (w * 0.5).max(0.125)
            );
            assert_eq!(
                damping_omega(damping_level_next(level, false)),
                (w * 2.0).min(1.0)
            );
            assert_eq!(damping_accepts_convergence(level), w == 1.0);
        }
        let mut level = DAMPING_MAX_LEVEL;
        for _ in 0..3 {
            level = damping_level_next(level, false);
        }
        assert_eq!(level, 0);
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "exact powers of two are compared bitwise")]
    fn damping_ladder_exhaustive_matches_float_rule() {
        for level in 0..=DAMPING_MAX_LEVEL {
            for spike in [false, true] {
                let w = damping_omega(level);
                let next = damping_level_next(level, spike);
                let w_rule = if spike {
                    (w * 0.5).max(0.125)
                } else {
                    (w * 2.0).min(1.0)
                };
                assert!(next <= DAMPING_MAX_LEVEL);
                assert_eq!(damping_omega(next).to_bits(), w_rule.to_bits());
                assert_eq!(
                    damping_accepts_convergence(next),
                    damping_omega(next) == 1.0
                );
            }
        }
    }
}
