// SPDX-License-Identifier: MIT

//! Creusot-verified canonical `ZAI` nuclide encoding and decoding (Milestone 1, `C1`).
//!
//! Encodes `(Z, A, M)` triples into `ZAI = 10000 * Z + 10 * A + M` with zero overflow,
//! proves encode/decode bijectivity over valid IUPAC bounds (`Z <= 118, A <= 300, M <= 9`),
//! and classifies reserved lumped fission product (`LFP`) keys in `[9_900_000, 9_909_999]`.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Maximum supported IUPAC atomic number `Z`.
pub const Z_MAX: u32 = 118;
/// Maximum supported mass number `A`.
pub const A_MAX: u32 = 300;
/// Maximum supported isomeric state digit `M`.
pub const M_MAX: u32 = 9;
/// Maximum encoded physical `(Z, A, M)` `ZAI` key.
pub const MAX_PHYSICAL_ZAI: u32 = Z_MAX * 10_000 + A_MAX * 10 + M_MAX;
/// Inclusive minimum reserved key for lumped fission products (`LFP`).
pub const LFP_MIN: u32 = 9_900_000;
/// Inclusive maximum reserved key for lumped fission products (`LFP`).
pub const LFP_MAX: u32 = 9_909_999;

// - functions section                                                                - //

/// Predicate defining valid physical `(Z, A, M)` nuclide triples.
#[logic(open)]
pub fn valid_nuclide_triple(z: u32, a: u32, m: u32) -> bool {
    pearlite! { z@ <= 118 && a@ <= 300 && m@ <= 9 }
}

/// Predicate defining valid encoded physical `ZAI` keys.
#[logic(open)]
pub fn valid_physical_zai(zai: u32) -> bool {
    pearlite! { zai@ <= 118 * 10000 + 300 * 10 + 9 && (zai@ % 10000) / 10 <= 300 }
}

/// Encodes `(Z, A, M)` into canonical `ZAI = 10000 * Z + 10 * A + M` with zero overflow.
#[requires(valid_nuclide_triple(z, a, m))]
#[ensures(result@ == z@ * 10000 + a@ * 10 + m@)]
#[ensures(valid_physical_zai(result))]
#[must_use]
pub fn zai_encode(z: u32, a: u32, m: u32) -> u32 {
    z * 10_000 + a * 10 + m
}

/// Decodes a valid canonical physical `ZAI` back into `(Z, A, M)`.
#[requires(valid_physical_zai(zai))]
#[ensures(result.0@ == zai@ / 10000)]
#[ensures(result.1@ == (zai@ % 10000) / 10)]
#[ensures(result.2@ == zai@ % 10)]
#[ensures(valid_nuclide_triple(result.0, result.1, result.2))]
#[ensures(result.0@ * 10000 + result.1@ * 10 + result.2@ == zai@)]
#[must_use]
pub fn zai_decode(zai: u32) -> (u32, u32, u32) {
    let z = zai / 10_000;
    let rem = zai % 10_000;
    let a = rem / 10;
    let m = rem % 10;
    (z, a, m)
}

/// Proves `zai_decode(zai_encode(z, a, m)) == (z, a, m)` for all valid triples.
#[logic]
#[requires(valid_nuclide_triple(z, a, m))]
#[ensures({
    let zai = z@ * 10000 + a@ * 10 + m@;
    zai / 10000 == z@ && (zai % 10000) / 10 == a@ && zai % 10 == m@
})]
pub fn zai_bijection_lemma(z: u32, a: u32, m: u32) {}

/// Returns `true` if `zai` lies in the reserved lumped pseudo-FP range `9900000..=9909999`.
#[ensures(result == (9_900_000 <= zai@ && zai@ <= 9_909_999))]
#[must_use]
#[allow(
    clippy::manual_range_contains,
    reason = "Creusot specification uses explicit >= && <= conjunction"
)]
pub fn is_lfp_zai(zai: u32) -> bool {
    zai >= LFP_MIN && zai <= LFP_MAX
}

/// Checked runtime wrapper for encoding physical `(Z, A, M)` triples.
#[ensures(match result {
    Some(zai) => valid_nuclide_triple(z, a, m)
        && valid_physical_zai(zai)
        && zai@ == z@ * 10000 + a@ * 10 + m@,
    None => !valid_nuclide_triple(z, a, m),
})]
#[must_use]
pub fn zai_encode_checked(z: u32, a: u32, m: u32) -> Option<u32> {
    if z <= Z_MAX && a <= A_MAX && m <= M_MAX {
        Some(zai_encode(z, a, m))
    } else {
        None
    }
}

/// Checked runtime wrapper for decoding physical `ZAI` keys.
#[ensures(match result {
    Some((z, a, m)) => valid_physical_zai(zai)
        && valid_nuclide_triple(z, a, m)
        && z@ * 10000 + a@ * 10 + m@ == zai@,
    None => !valid_physical_zai(zai),
})]
#[must_use]
pub fn zai_decode_checked(zai: u32) -> Option<(u32, u32, u32)> {
    if zai <= MAX_PHYSICAL_ZAI && (zai % 10_000) / 10 <= A_MAX {
        Some(zai_decode(zai))
    } else {
        None
    }
}

/// Returns `true` for either a valid physical nuclide `ZAI` or a reserved `LFP_*` key.
#[ensures(result == (valid_physical_zai(zai) || (9_900_000 <= zai@ && zai@ <= 9_909_999)))]
#[must_use]
pub fn is_valid_bundle_zai(zai: u32) -> bool {
    zai_decode_checked(zai).is_some() || is_lfp_zai(zai)
}
