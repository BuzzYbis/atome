// SPDX-License-Identifier: MIT

//! Creusot- and Kani-verified Ozaki multi-slice `INT8` Two-Error `(b, q, S)` bit-budget
//! and `s8x4` buffer sizing (`C43`).
//!
//! Guards `atome-neutronics::atg::dyadic` and `atome-cuda::atg_gpu`:
//! 1. [`ozaki_effective_bits`] returns exact effective precision `b_eff = 7 * S - 1` for
//!    `1 <= S <= 8`;
//! 2. [`ozaki_guard_bits`] returns exact guard bits `q = 7 * S + 2` (`>= b_eff + 2`);
//! 3. [`ozaki_slice_dot_bound`] separates the per-slice `i32` dot bound
//!    `k * 127^2 <= i32::MAX` from the cross-slice `i64` bound `S * k * 127^2 < i64::MAX / 2`;
//! 4. [`ozaki_packed_k_words`] and [`ozaki_packed_buf_len`] prove exact overflow-checked
//!    `__dp4a` word counts and packed buffer lengths;
//! 5. [`ozaki_plan_slices_f64`] and [`quantize_dyadic_scalar_f64`] are checked symbolically
//!    over `f64` with Kani (no transcendental `exp2`/`log2` inside CBMC).

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - constants section                                                                - //

/// Signed mantissa bits carried per `INT8` Ozaki slice (`[-127, 127]`).
pub const OZAKI_SLICE_BITS: u32 = 7;

/// Minimum guard bits above `b` to prevent modular carry wraparound `G_q`.
pub const OZAKI_GUARD_BITS_MIN: u32 = 2;

/// Maximum supported Ozaki slice count (`8 * 7 = 56 > 53` FP64 mantissa bits).
pub const OZAKI_MAX_SLICES: usize = 8;

/// Maximum product magnitude `127 * 127 = 16,129` of two signed Ozaki `INT8` entries.
pub const OZAKI_PROD_BOUND: i64 = 16_129;

/// Largest inner dimension `k` keeping a single `(s_a, s_b)` `i32` dot product wrap-free.
pub const OZAKI_MAX_K_I32_SAFE: usize = 133_144;

/// Exact IEEE-754 `2^(-(7*S - 1))` error ceilings for `S = 1..=8` (zero `exp2()` needed).
#[cfg(not(creusot))]
pub const OZAKI_EST_REL_ERR: [f64; 8] = [
    1.0 / 64.0,
    1.0 / 8_192.0,
    1.0 / 1_048_576.0,
    1.0 / 134_217_728.0,
    1.0 / 17_179_869_184.0,
    1.0 / 2_199_023_255_552.0,
    1.0 / 281_474_976_710_656.0,
    (1.0 / 1_048_576.0) / 34_359_738_368.0,
];

// - functions section                                                                - //

/// Effective guaranteed fractional precision `b_eff = 7 * n_slices - 1` for `1..=8` slices.
#[ensures(match result {
    Some(b) => 1 <= n_slices@ && n_slices@ <= OZAKI_MAX_SLICES@
        && b@ == 7 * n_slices@ - 1,
    None => n_slices@ == 0 || n_slices@ > OZAKI_MAX_SLICES@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot Coma proof session requires direct range-checked integer casts"
)]
pub fn ozaki_effective_bits(n_slices: usize) -> Option<u32> {
    if n_slices == 0 || n_slices > OZAKI_MAX_SLICES {
        return None;
    }
    let s = n_slices as u32;
    Some(s * OZAKI_SLICE_BITS - 1)
}

/// Required modular guard bits `q = 7 * n_slices + 2` (`>= b_eff + 2`) for `1..=8` slices.
#[ensures(match result {
    Some(q) => 1 <= n_slices@ && n_slices@ <= OZAKI_MAX_SLICES@
        && q@ == 7 * n_slices@ + 2
        && q@ >= (7 * n_slices@ - 1) + 2,
    None => n_slices@ == 0 || n_slices@ > OZAKI_MAX_SLICES@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot Coma proof session requires direct range-checked integer casts"
)]
pub fn ozaki_guard_bits(n_slices: usize) -> Option<u32> {
    if n_slices == 0 || n_slices > OZAKI_MAX_SLICES {
        return None;
    }
    let s = n_slices as u32;
    Some(s * OZAKI_SLICE_BITS + OZAKI_GUARD_BITS_MIN)
}

/// Computes `(max_slice_dot_bound_i64, wraparound_free)` for `(n_slices, k_inner)` (`C43`).
///
/// Separately checks the per-slice `i32` dot bound `k_inner * 16_129 <= i32::MAX` and the
/// cross-slice `i64` accumulator bound `n_slices * k_inner * 16_129 < i64::MAX / 2`.
#[ensures(match result {
    Some((bound, safe)) => 1 <= n_slices@ && n_slices@ <= OZAKI_MAX_SLICES@
        && safe == (k_inner@ * 16_129 <= i32::MAX@
            && n_slices@ * (k_inner@ * 16_129) < i64::MAX@ / 2)
        && (safe ==> bound@ == k_inner@ * 16_129),
    None => n_slices@ == 0 || n_slices@ > OZAKI_MAX_SLICES@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    reason = "Creusot Coma proof session requires direct range-checked integer casts"
)]
pub fn ozaki_slice_dot_bound(n_slices: usize, k_inner: usize) -> Option<(i64, bool)> {
    if n_slices == 0 || n_slices > OZAKI_MAX_SLICES {
        return None;
    }
    let max_i32_u = i32::MAX as usize;
    if k_inner > max_i32_u {
        return Some((i64::MAX, false));
    }
    let k_i64 = k_inner as i64;
    let s_i64 = n_slices as i64;
    let bound = k_i64 * OZAKI_PROD_BOUND;
    let diag_bound = s_i64 * bound;
    let safe = bound <= (i32::MAX as i64) && diag_bound < i64::MAX / 2;
    Some((bound, safe))
}

/// Number of packed 4-byte `i32` words per row (`ceil(cols / 4)`), or `None` on zero or
/// `usize` overflow (`C43`).
#[ensures(match result {
    Some(kw) => cols@ > 0 && cols@ <= usize::MAX@ - 3
        && kw@ >= 1 && 4 * kw@ >= cols@ && 4 * (kw@ - 1) < cols@,
    None => cols@ == 0 || cols@ > usize::MAX@ - 3,
})]
#[must_use]
#[allow(
    clippy::manual_div_ceil,
    reason = "Creusot Coma proof session verifies (cols + 3) / 4 directly"
)]
pub fn ozaki_packed_k_words(cols: usize) -> Option<usize> {
    if cols == 0 || cols > usize::MAX - 3 {
        return None;
    }
    Some((cols + 3) / 4)
}

/// Exact packed `s8x4` buffer length `n_slices * rows * ceil(cols / 4)`, or `None` on invalid
/// dimensions or `usize` overflow (`C43`).
#[ensures(match result {
    Some(total) => 1 <= n_slices@ && n_slices@ <= OZAKI_MAX_SLICES@
        && rows@ > 0 && cols@ > 0 && cols@ <= usize::MAX@ - 3
        && total@ == n_slices@ * rows@ * ((cols@ + 3) / 4),
    None => n_slices@ == 0 || n_slices@ > OZAKI_MAX_SLICES@
        || rows@ == 0 || cols@ == 0 || cols@ > usize::MAX@ - 3
        || n_slices@ * rows@ * ((cols@ + 3) / 4) > usize::MAX@,
})]
#[must_use]
pub fn ozaki_packed_buf_len(n_slices: usize, rows: usize, cols: usize) -> Option<usize> {
    if n_slices == 0 || n_slices > OZAKI_MAX_SLICES || rows == 0 {
        return None;
    }
    let kw = ozaki_packed_k_words(cols)?;
    let sr = n_slices.checked_mul(rows)?;
    sr.checked_mul(kw)
}

/// Selects the minimum Ozaki slice count `S in 1..=8` with
/// `OZAKI_EST_REL_ERR[S - 1] <= target_rel_err` (`8` if target is tighter than `2^-55`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `target_rel_err` is non-finite or `<= 0.0`.
#[cfg(not(creusot))]
pub fn ozaki_plan_slices_f64(target_rel_err: f64) -> Result<usize, SolverErr> {
    if !target_rel_err.is_finite() || target_rel_err <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "target_rel_err must be finite and > 0".to_string(),
        ));
    }
    for (idx, &est) in OZAKI_EST_REL_ERR.iter().enumerate() {
        if est <= target_rel_err {
            return Ok(idx + 1);
        }
    }
    Ok(OZAKI_MAX_SLICES)
}

/// Quantizes a single finite `f64` value onto the dyadic lattice `step * Z` (`step > 0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] on non-finite `val`, invalid `step`, or overflow.
#[cfg(not(creusot))]
pub fn quantize_dyadic_scalar_f64(val: f64, step: f64) -> Result<f64, SolverErr> {
    if !val.is_finite() || !step.is_finite() || step <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "quantize_dyadic_scalar_f64 requires finite val and finite step > 0"
                .to_string(),
        ));
    }
    let q = (val / step).round() * step;
    if !q.is_finite() {
        return Err(SolverErr::InvalidInput(
            "quantize_dyadic_scalar_f64 overflowed f64".to_string(),
        ));
    }
    Ok(q)
}

#[cfg(kani)]
mod kani_proofs {
    use super::{OZAKI_EST_REL_ERR, ozaki_plan_slices_f64, quantize_dyadic_scalar_f64};

    #[kani::proof]
    fn check_c43_ozaki_plan_slices_f64() {
        let target: f64 = kani::any();
        match ozaki_plan_slices_f64(target) {
            Err(_) => {
                assert!(!target.is_finite() || target <= 0.0);
            }
            Ok(s) => {
                assert!(target.is_finite() && target > 0.0);
                assert!((1..=8).contains(&s));
                if s > 1 {
                    assert!(OZAKI_EST_REL_ERR[s - 2] > target);
                }
                if s < 8 {
                    assert!(OZAKI_EST_REL_ERR[s - 1] <= target);
                }
            }
        }
    }

    #[kani::proof]
    fn check_c43_quantize_dyadic_scalar_f64() {
        let val_bad: f64 = kani::any();
        let step_bad: f64 = kani::any();
        if !val_bad.is_finite() || !step_bad.is_finite() || step_bad <= 0.0 {
            assert!(quantize_dyadic_scalar_f64(val_bad, step_bad).is_err());
        }

        let val: f64 = kani::any();
        let idx: u8 = kani::any();
        kani::assume(idx < 5);
        kani::assume(val.is_finite() && (-1.0e6..=1.0e6).contains(&val));
        let step = match idx {
            0 => 1.0 / 64.0,
            1 => 1.0 / 1_024.0,
            2 => 1.0 / 65_536.0,
            3 => 1.0,
            _ => 16.0,
        };
        let Ok(q) = quantize_dyadic_scalar_f64(val, step) else {
            kani::assert(false, "valid bounded dyadic quantization must succeed");
            return;
        };
        assert!(q.is_finite());
        let tol = 0.5 * step + 1.0e-12 * val.abs().max(step);
        assert!((q - val).abs() <= tol);
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c43_ozaki_table_and_plan() {
        for (i, &est) in OZAKI_EST_REL_ERR.iter().enumerate() {
            let s = i + 1;
            let b_eff = ozaki_effective_bits(s).unwrap();
            let q = ozaki_guard_bits(s).unwrap();
            assert_eq!(b_eff, u32::try_from(7 * s - 1).unwrap());
            assert_eq!(q, u32::try_from(7 * s + 2).unwrap());
            let want = (-f64::from(b_eff)).exp2();
            assert_eq!(est.to_bits(), want.to_bits(), "mismatch at S={s}");
        }
        assert_eq!(ozaki_effective_bits(0), None);
        assert_eq!(ozaki_effective_bits(9), None);
        assert_eq!(ozaki_guard_bits(0), None);
        assert_eq!(ozaki_guard_bits(9), None);
        assert_eq!(ozaki_plan_slices_f64(1.0e-8).unwrap(), 4);
        assert_eq!(ozaki_plan_slices_f64(1.0e-12).unwrap(), 6);
        assert_eq!(ozaki_plan_slices_f64(1.0e-16).unwrap(), 8);
        assert!(ozaki_plan_slices_f64(0.0).is_err());
        assert!(ozaki_plan_slices_f64(f64::NAN).is_err());
    }

    #[test]
    fn c43_ozaki_bounds_packing_and_dyadic() {
        assert_eq!(
            ozaki_slice_dot_bound(8, OZAKI_MAX_K_I32_SAFE),
            Some((133_144 * 16_129, true))
        );
        assert_eq!(
            ozaki_slice_dot_bound(8, OZAKI_MAX_K_I32_SAFE + 1),
            Some((133_145 * 16_129, false))
        );
        assert_eq!(
            ozaki_slice_dot_bound(8, usize::MAX),
            Some((i64::MAX, false))
        );
        assert_eq!(ozaki_slice_dot_bound(0, 16), None);

        assert_eq!(ozaki_packed_k_words(0), None);
        assert_eq!(ozaki_packed_k_words(usize::MAX), None);
        assert_eq!(ozaki_packed_k_words(1), Some(1));
        assert_eq!(ozaki_packed_k_words(4), Some(1));
        assert_eq!(ozaki_packed_k_words(5), Some(2));
        assert_eq!(ozaki_packed_buf_len(6, 16, 33), Some(6 * 16 * 9));

        assert!(quantize_dyadic_scalar_f64(1.26, 0.25).is_ok());
        assert!(quantize_dyadic_scalar_f64(1.0, 0.0).is_err());
    }
}
