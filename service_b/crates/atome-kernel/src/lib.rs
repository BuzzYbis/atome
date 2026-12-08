//! Formally verified discrete indexing, encoding, and algebraic invariant kernels (`C1`–`C14`).

#[cfg_attr(not(creusot), allow(unused_imports))]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

/// Smoke-test executable contract verifying Creusot + SMT pipeline (Milestone 0).
#[requires(a@ + b@ <= u32::MAX@)]
#[ensures(result@ == a@ + b@)]
pub fn smoke_checked_add(a: u32, b: u32) -> u32 {
    a + b
}

/// Smoke-test ghost `Real` lemma verifying Why3/SMT real arithmetic for C6 & C11.
#[logic]
#[requires(x > Real::from_int(0))]
#[requires(y > Real::from_int(0))]
#[ensures(x + y > Real::from_int(0))]
pub fn smoke_positive_real_sum(x: Real, y: Real) {}

#[cfg(test)]
mod tests {
    use super::smoke_checked_add;

    #[test]
    fn smoke_checked_add_works() {
        assert_eq!(smoke_checked_add(2, 3), 5);
    }
}
