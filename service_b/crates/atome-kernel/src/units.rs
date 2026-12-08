//! Strongly-typed physical unit newtypes and error types at the solver boundary.

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct CmInv(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct Kelvin(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct Pascal(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerKg(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct KgPerS(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerMolK(f64);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub struct JPerKgK(f64);

impl CmInv {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl Kelvin {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl Pascal {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerKg {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl KgPerS {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerMolK {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl JPerKgK {
    pub fn new(v: f64) -> Self {
        Self(v)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq))]
pub enum SolverErr {
    NonConverged(String),
    InvalidInput(String),
    BoilingAlarm(Kelvin),
    MeltAlarm(Kelvin),
    IntegrityError(String),
}
