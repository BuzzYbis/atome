// SPDX-License-Identifier: MIT

//! Minimal overflow-safe IEEE-754 complex double (`C64`) arithmetic for CRAM solves.
//!
//! Division uses Smith's scaled algorithm so stiff Bateman eigenvalues and CRAM poles never
//! overflow or underflow `c^2 + d^2`. [`SmithDiv`] precomputes the pivot branch, ratio `r`, and
//! denominator `denom` once per diagonal pivot for bit-identical reuse in sparse LU inner loops.

use core::ops::{Add, Div, Mul, Neg, Sub};

// - structures section                                                               - //

/// Complex double-precision scalar `re + i * im`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    // constants
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// Multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    // constructors
    /// Constructs a complex number `re + i * im`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs a purely real complex number `re + 0i`.
    #[inline]
    #[must_use]
    pub fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Returns the complex conjugate `re - i * im`.
    #[inline]
    #[must_use]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns the Euclidean modulus `hypot(re, im)`.
    #[inline]
    #[must_use]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Multiplies both components by real scalar `s`.
    #[inline]
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// Returns `true` if both `re` and `im` are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Returns `true` if both `re` and `im` equal zero.
    #[inline]
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
}

impl Add for C64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for C64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Neg for C64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Mul for C64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for C64 {
    type Output = Self;

    /// Overflow-safe Smith complex division algorithm for stiff Bateman matrices.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let (a, b) = (self.re, self.im);
        let (c, d) = (rhs.re, rhs.im);
        // Smith's scaling normalizes by the larger-magnitude component (`|c|` or `|d|`) so the
        // intermediate ratio `r` satisfies `|r| <= 1`, avoiding `c^2 + d^2` overflow/underflow.
        if c.abs() >= d.abs() {
            let r = d / c;
            let denom = c + d * r;
            Self {
                re: (a + b * r) / denom,
                im: (b - a * r) / denom,
            }
        } else {
            let r = c / d;
            let denom = c * r + d;
            Self {
                re: (a * r + b) / denom,
                im: (b * r - a) / denom,
            }
        }
    }
}

/// Precomputed Smith complex-division parameters `(r, denom)` for a fixed divisor `c + i * d`.
///
/// Reproduces [`C64::div`] bit for bit while hoisting the branch and two pivot operations out of
/// inner elimination and back-substitution loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmithDiv {
    /// Scaled component ratio `d / c` (when `re_dom`) or `c / d`, always satisfying `|r| <= 1`.
    r: f64,
    /// Scaled denominator `c + d * r` or `c * r + d`.
    denom: f64,
    /// `true` when `|c| >= |d|` (real-part-dominant scaling branch).
    re_dom: bool,
}

impl SmithDiv {
    // constructors
    /// Precomputes Smith division factors for divisor `rhs`.
    #[inline]
    #[must_use]
    pub fn from_divisor(rhs: C64) -> Self {
        let (c, d) = (rhs.re, rhs.im);
        // Smith's scaling normalizes by the larger-magnitude component (`|c|` or `|d|`) so the
        // intermediate ratio `r` satisfies `|r| <= 1`, avoiding `c^2 + d^2` overflow/underflow.
        if c.abs() >= d.abs() {
            let r = d / c;
            Self {
                r,
                denom: c + d * r,
                re_dom: true,
            }
        } else {
            let r = c / d;
            Self {
                r,
                denom: c * r + d,
                re_dom: false,
            }
        }
    }

    /// Evaluates `num / rhs` bit-identically to [`C64::div`].
    #[inline]
    #[must_use]
    pub fn div_num(self, num: C64) -> C64 {
        let (a, b) = (num.re, num.im);
        if self.re_dom {
            C64 {
                re: (a + b * self.r) / self.denom,
                im: (b - a * self.r) / self.denom,
            }
        } else {
            C64 {
                re: (a * self.r + b) / self.denom,
                im: (b * self.r - a) / self.denom,
            }
        }
    }
}
