//! Strongly-typed physical unit newtypes and error types at the solver boundary.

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
    /// Wraps a scalar macroscopic inverse-length value `[cm^-1]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `cm^-1`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Kelvin {
    /// Wraps a thermodynamic temperature value `[K]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `K`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Pascal {
    /// Wraps a pressure value `[Pa]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `Pa`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerKg {
    /// Wraps a specific enthalpy value `[J kg^-1]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `J kg^-1`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl KgPerS {
    /// Wraps a mass flow rate value `[kg s^-1]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `kg s^-1`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerMolK {
    /// Wraps a molar heat capacity or gas constant value `[J mol^-1 K^-1]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `J mol^-1 K^-1`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerKgK {
    /// Wraps a specific heat capacity value `[J kg^-1 K^-1]`.
    #[must_use]
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    /// Returns the underlying value in `J kg^-1 K^-1`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

/// Typed solver failure domain returned cleanly across pure physics boundaries without panicking.
#[derive(Clone, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub enum SolverErr {
    /// Iterative solver reached maximum iteration budget without meeting tolerance.
    NonConverged(String),
    /// Invalid dimension, non-finite number, or domain violation detected at entry.
    InvalidInput(String),
    /// Sodium saturation margin violated at the enclosed node temperature `[K]`.
    BoilingAlarm(Kelvin),
    /// Fuel solidus or cladding melting limit reached at the enclosed temperature `[K]`.
    MeltAlarm(Kelvin),
    /// PCQM adaptive macro-step shrank below configured minimum step size `dt_min` `[s]`.
    MinStepExceeded(f64),
    /// Bundle SHA-256 or structural metadata integrity failure.
    IntegrityError(String),
}
