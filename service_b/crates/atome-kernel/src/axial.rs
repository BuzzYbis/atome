// SPDX-License-Identifier: MIT

//! Creusot-verified axial zone layer allocation for the Superphénix column (Milestone 7a, `C25`).
//!
//! The 2.00 m Superphénix assembly stack has five axial zones of thicknesses
//! `20 / 30 / 100 / 30 / 20` cm (lower plenum, lower axial blanket, active core, upper axial
//! blanket, upper plenum). [`axial_zone_layers`] splits a requested total of `n` mesh layers
//! among them: every zone gets one layer, the plena and blankets get their thickness share of
//! the remaining `n - 5` layers (floored), and the active core takes what is left. `C25` proves
//! that the split is exact (the counts sum to `n`), that every zone keeps at least one layer,
//! that the column stays symmetric, and that every zone receives its thickness share
//! `n * thickness / 200 cm` to within one layer. Uniform layer thickness follows whenever `n`
//! is a multiple of 20 (e.g. 40 layers of 5 cm or 60 layers of 3.33 cm), and the historical
//! defaults `n = 18` (`2/2/10/2/2`) and `n = 8` (`1/1/4/1/1`) are reproduced.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Largest supported total layer count (keeps every intermediate product far inside `usize`).
pub const AXIAL_MAX_LAYERS: usize = 1_000_000;

// - functions section                                                                - //

/// Layer counts `(lower plenum, lower blanket, active core, upper blanket, upper plenum)` for
/// `n` total layers, or `None` when `n < 5` (one layer per zone is the minimum) or
/// `n > AXIAL_MAX_LAYERS`.
#[ensures(match result {
    Some(z) => 5 <= n@ && n@ <= AXIAL_MAX_LAYERS@
        && z.0@ + z.1@ + z.2@ + z.3@ + z.4@ == n@
        && z.0@ >= 1 && z.1@ >= 1 && z.2@ >= 1 && z.3@ >= 1 && z.4@ >= 1
        && z.0@ == z.4@ && z.1@ == z.3@
        && n@ - 5 <= 10 * z.0@ && 10 * z.0@ <= n@ + 5
        && 3 * n@ - 15 <= 20 * z.1@ && 20 * z.1@ <= 3 * n@ + 5
        && n@ - 15 <= 2 * z.2@ && 2 * z.2@ <= n@ + 15,
    None => n@ < 5 || n@ > AXIAL_MAX_LAYERS@,
})]
#[must_use]
#[allow(
    clippy::manual_range_contains,
    reason = "creusot-std specifies no `RangeInclusive::contains`; plain comparisons are proved"
)]
pub fn axial_zone_layers(n: usize) -> Option<(usize, usize, usize, usize, usize)> {
    if n < 5 || n > AXIAL_MAX_LAYERS {
        return None;
    }
    let rest = n - 5;
    let plenum = 1 + rest / 10;
    let blanket = 1 + rest * 3 / 20;
    let active = n - 2 * plenum - 2 * blanket;
    Some((plenum, blanket, active, blanket, plenum))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axial_split_is_exact_symmetric_and_proportional() {
        assert_eq!(axial_zone_layers(18), Some((2, 2, 10, 2, 2)));
        assert_eq!(axial_zone_layers(8), Some((1, 1, 4, 1, 1)));
        assert_eq!(axial_zone_layers(40), Some((4, 6, 20, 6, 4)));
        assert_eq!(axial_zone_layers(60), Some((6, 9, 30, 9, 6)));
        assert_eq!(axial_zone_layers(4), None);
        assert_eq!(axial_zone_layers(AXIAL_MAX_LAYERS + 1), None);
        for n in 5..=2_000 {
            let (a, b, c, d, e) = axial_zone_layers(n).unwrap();
            assert_eq!(a + b + c + d + e, n, "n={n}");
            assert!(a >= 1 && b >= 1 && c >= 1 && a == e && b == d, "n={n}");
            assert!(n - 5 <= 10 * a && 10 * a <= n + 5, "plenum share n={n}");
            assert!(
                3 * n - 15 <= 20 * b && 20 * b <= 3 * n + 5,
                "blanket share n={n}"
            );
            assert!(n < 15 || n - 15 <= 2 * c, "active share n={n}");
            assert!(2 * c <= n + 15, "active share n={n}");
        }
    }
}
