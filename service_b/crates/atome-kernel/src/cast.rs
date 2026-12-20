// SPDX-License-Identifier: MIT

//! Audited, explicitly checked numeric conversion helpers (`#[cfg(not(creusot))]`).
//!
//! Centralizes the tiny set of widening, checked narrowing, and bounded floating-point
//! conversions needed across Atome's index, FFI, and visualization boundaries so arbitrary
//! silent `as` casts remain forbidden everywhere else via `clippy::as_conversions`.

use crate::units::SolverErr;

// - functions section                                                                - //

/// Builds a [`SolverErr::InvalidInput`] error, avoiding formatting closures under `kani`.
fn cast_invalid(msg: impl FnOnce() -> String) -> SolverErr {
    #[cfg(kani)]
    {
        let _ = msg;
        SolverErr::InvalidInput("invalid numeric cast".to_string())
    }
    #[cfg(not(kani))]
    {
        SolverErr::InvalidInput(msg())
    }
}

/// Zero-cost lossless widening from `u32` CSR/mesh indices into `usize`.
#[inline]
#[must_use]
pub const fn u32_to_usize(x: u32) -> usize {
    const {
        assert!(usize::BITS >= 32, "Atome targets >= 32-bit platforms");
    }
    #[allow(
        clippy::as_conversions,
        reason = "compile-time assertion guarantees usize::BITS >= 32 so widening cannot truncate"
    )]
    {
        x as usize
    }
}

/// Checked narrowing conversion from `usize` to `u32`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` exceeds `u32::MAX`.
#[inline]
pub fn usize_to_u32(x: usize) -> Result<u32, SolverErr> {
    u32::try_from(x).map_err(|_| cast_invalid(|| format!("index {x} exceeds u32::MAX")))
}

/// Checked conversion from `usize` to `u64` (never overflows on `<= 64`-bit targets).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `usize` exceeds `u64::MAX`.
#[inline]
pub fn usize_to_u64(x: usize) -> Result<u64, SolverErr> {
    u64::try_from(x).map_err(|_| cast_invalid(|| format!("length {x} exceeds u64::MAX")))
}

/// Checked narrowing conversion from `u64` to `usize`.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` exceeds `usize::MAX`.
#[inline]
pub fn u64_to_usize(x: u64) -> Result<usize, SolverErr> {
    usize::try_from(x)
        .map_err(|_| cast_invalid(|| format!("size {x} exceeds usize::MAX")))
}

/// Audited conversion from `usize` to `f64`.
///
/// Exact for all counts `<= u32::MAX` (and exact up to `2^53`); large 64-bit counts round to
/// nearest IEEE-754 `f64`.
#[inline]
#[must_use]
pub fn usize_to_f64(x: usize) -> f64 {
    if let Ok(u) = u32::try_from(x) {
        return f64::from(u);
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "exact path handled via u32; >= 2^32 counts round to nearest IEEE-754 f64"
    )]
    {
        x as f64
    }
}

/// Audited conversion from `u64` to `f64`.
///
/// Exact for values `<= u32::MAX` (and exact up to `2^53`); larger values round to nearest `f64`.
#[inline]
#[must_use]
pub fn u64_to_f64(x: u64) -> f64 {
    if let Ok(u) = u32::try_from(x) {
        return f64::from(u);
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "exact path handled via u32; >= 2^32 counts round to nearest IEEE-754 f64"
    )]
    {
        x as f64
    }
}

/// Audited conversion from `i64` to `f64`.
///
/// Exact for `i32`-range values (and up to `|x| <= 2^53`); larger signed integers round to nearest
/// `f64`.
#[inline]
#[must_use]
pub fn i64_to_f64(x: i64) -> f64 {
    if let Ok(i) = i32::try_from(x) {
        return f64::from(i);
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "exact path handled via i32; >= 2^31 magnitudes round to nearest IEEE-754 f64"
    )]
    {
        x as f64
    }
}

/// Checked truncation from a finite non-negative `f64` to `usize`.
///
/// Validates finiteness, non-negativity, and exact IEEE-754 integer bound `<= 2^53 - 1` (plus
/// `u32::MAX` compatibility on 32-bit platforms) before truncating.
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` is non-finite, negative, or exceeds representable
/// safe integer range.
#[inline]
pub fn f64_to_usize_trunc(x: f64) -> Result<usize, SolverErr> {
    const MAX_EXACT_SAFE: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
    if !x.is_finite() || x < 0.0 || x > MAX_EXACT_SAFE {
        return Err(cast_invalid(|| {
            format!("float {x} out of range for usize truncation")
        }));
    }
    let max_target = usize_to_f64(usize::MAX);
    if x >= max_target {
        return Err(cast_invalid(|| {
            format!("float {x} exceeds target usize::MAX")
        }));
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite, non-negative, and bounded strictly below min(2^53, usize::MAX)"
    )]
    Ok(x as usize)
}

/// Checked rounding from finite `f64` into signed `i32` (used for rendering coordinates).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` is non-finite or its rounded value lies outside
/// `[i32::MIN, i32::MAX]`.
#[inline]
pub fn f64_to_i32_round(x: f64) -> Result<i32, SolverErr> {
    if !x.is_finite() {
        return Err(cast_invalid(|| {
            format!("non-finite float {x} cannot convert to i32")
        }));
    }
    let r = x.round();
    if r < f64::from(i32::MIN) || r > f64::from(i32::MAX) {
        return Err(cast_invalid(|| {
            format!("rounded float {r} out of i32 range")
        }));
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "finiteness and exact [i32::MIN, i32::MAX] range verified after rounding"
    )]
    Ok(r as i32)
}

/// Checked rounding from finite non-negative `f64` into `u32` (used for dimensions & grids).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `x` is non-finite, negative, or rounds past `u32::MAX`.
#[inline]
pub fn f64_to_u32_round(x: f64) -> Result<u32, SolverErr> {
    if !x.is_finite() || x < 0.0 {
        return Err(cast_invalid(|| {
            format!("float {x} out of non-negative u32 range")
        }));
    }
    let r = x.round();
    if r > f64::from(u32::MAX) {
        return Err(cast_invalid(|| {
            format!("rounded float {r} exceeds u32::MAX")
        }));
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finiteness, non-negativity, and <= u32::MAX verified after rounding"
    )]
    Ok(r as u32)
}

/// Clamps and rounds `x` into a byte `[0, 255]`, mapping `NaN` defensively to `0`.
#[inline]
#[must_use]
pub fn f64_to_u8_clamped(x: f64) -> u8 {
    if !x.is_finite() {
        return if x.is_nan() {
            0
        } else if x.is_sign_positive() {
            255
        } else {
            0
        };
    }
    let clamped = x.clamp(0.0, 255.0).round();
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite value explicitly clamped to [0.0, 255.0] and rounded"
    )]
    {
        clamped as u8
    }
}
