//! Single-source exact rational constants shared between Creusot `Real` specs, runtime `f64`,
//! and `i128` rational differential tests.

/// Defines a single exact rational `num / den` constant once and derives:
/// - `#[constant(eval)] pub const $num_id: i64` and `$den_id: i64`
/// - `#[logic(open)] pub fn $real_fn() -> Real` for Creusot specifications
/// - `pub const fn $f64_fn() -> f64` for runtime IEEE-754 execution
/// - `#[cfg(test)] pub const $rat_id: (i128, i128)` for exact rational unit checks
#[macro_export]
macro_rules! define_rat_const {
    ($num_id:ident, $den_id:ident, $rat_id:ident, $real_fn:ident, $f64_fn:ident, $num:expr, $den:expr) => {
        #[creusot_std::prelude::constant(eval)]
        pub const $num_id: i64 = $num;
        #[creusot_std::prelude::constant(eval)]
        pub const $den_id: i64 = $den;

        #[cfg(test)]
        pub const $rat_id: (i128, i128) = ($num as i128, $den as i128);

        #[creusot_std::prelude::logic(open)]
        pub fn $real_fn() -> creusot_std::logic::real::Real {
            pearlite! {
                creusot_std::logic::real::Real::from_int($num_id@)
                    / creusot_std::logic::real::Real::from_int($den_id@)
            }
        }

        #[cfg(not(creusot))]
        const _: () = {
            assert!($den_id != 0);
        };
        #[cfg(not(creusot))]
        #[inline]
        pub const fn $f64_fn() -> f64 {
            ($num_id as f64) / ($den_id as f64)
        }
    };
}
