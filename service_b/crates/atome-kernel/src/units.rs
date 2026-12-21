// SPDX-License-Identifier: MIT

//! Strongly-typed physical unit newtypes and error types at the solver boundary.
//!
//! Wraps raw `f64` scalars in `#[repr(transparent)]` newtypes (`CmInv`, `Kelvin`, `Pascal`,
//! `JPerKg`, `KgPerS`, `JPerMolK`, `JPerKgK`) alongside the shared [`SolverErr`] enum so
//! dimensional mismatches fail at compile time with zero runtime overhead.

// - structures section                                                               - //

/// Macroscopic inverse length `[cm^-1]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct CmInv(f64);

/// Absolute thermodynamic temperature `[K]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct Kelvin(f64);

/// Static fluid or mechanical pressure `[Pa]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct Pascal(f64);

/// Specific enthalpy `[J kg^-1]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerKg(f64);

/// Coolant mass flow rate `[kg s^-1]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct KgPerS(f64);

/// Molar entropy or gas constant `[J mol^-1 K^-1]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerMolK(f64);

/// Specific isobaric heat capacity `[J kg^-1 K^-1]`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerKgK(f64);

impl CmInv {
    // constructors
    /// Wraps a scalar macroscopic inverse-length value `[cm^-1]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `cm^-1`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Kelvin {
    // constructors
    /// Wraps a thermodynamic temperature value `[K]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `K`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Pascal {
    // constructors
    /// Wraps a pressure value `[Pa]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `Pa`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl JPerKg {
    // constructors
    /// Wraps a specific enthalpy value `[J kg^-1]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `J kg^-1`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl KgPerS {
    // constructors
    /// Wraps a mass flow rate value `[kg s^-1]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `kg s^-1`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl JPerMolK {
    // constructors
    /// Wraps a molar heat capacity or gas constant value `[J mol^-1 K^-1]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `J mol^-1 K^-1`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl JPerKgK {
    // constructors
    /// Wraps a specific heat capacity value `[J kg^-1 K^-1]`.
    #[inline]
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self(v)
    }

    // functions
    /// Returns the underlying value in `J kg^-1 K^-1`.
    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

pub use crate::error::SolverErr;
