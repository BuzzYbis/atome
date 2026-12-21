// SPDX-License-Identifier: MIT

//! Creusot-verified hexagonal-lattice counts and index bijections (Milestone 7a/8a preparation,
//! C17).
//!
//! ATOME's full-core and pin-bundle models are concentric hexagonal lattices, indexed here by
//! *outermost ring index* `R` (centre = ring 0, as in `atome-mesh::hex_ring_coords`):
//! - the 919-assembly Superphénix core is `R = 17`, and its 120° rotational sector holds 307;
//! - the 271-pin MOX and 91-pin radial-blanket bundles are `R = 9` and `R = 5`;
//! - those bundles hold 546 and 186 wire-wrapped subchannels (`6R^2` interior, `6R` edge,
//!   `6` corner).
//!
//! `C17` proves the closed forms, the ring-major `(ring, pos) <-> index` bijection used for
//! assembly and pin numbering, and the layer-major `(layer, hex, sub) <-> cell` bijection of
//! extruded `HexZ` / `Tri(k)` prism meshes. Every count and index stays `<= u32::MAX` on the
//! supported domain [`HEX_MAX_RING`], so the result also fits the solvers' `u32` index arrays.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Largest supported outermost ring index: every patch count and ring-major index stays
/// `<= u32::MAX` (`3 R (R + 1) + 1 = 4,294,802,197` at `R = 37,836`).
pub const HEX_MAX_RING: usize = 37_836;

// - functions section                                                                - //

/// Hexagons in rings `0..r`, i.e. the ring-major index of ring `r`'s first hexagon
/// (`0` for `r = 0`, `3r(r - 1) + 1` otherwise).
#[logic(open)]
pub fn hex_ring_start(r: Int) -> Int {
    pearlite! { if r == 0 { 0 } else { 3 * r * (r - 1) + 1 } }
}

/// Hexagons in ring `r` (`1` for the centre, `6r` otherwise).
#[logic(open)]
pub fn hex_ring_len(r: Int) -> Int {
    pearlite! { if r == 0 { 1 } else { 6 * r } }
}

/// Proves consecutive ring starts differ by the ring length.
#[logic]
#[requires(r >= 0)]
#[ensures(hex_ring_start(r + 1) == hex_ring_start(r) + hex_ring_len(r))]
pub fn hex_ring_start_step(r: Int) {}

/// Proves ring starts are non-decreasing in the ring index.
#[logic]
#[requires(0 <= a && a <= b)]
#[ensures(hex_ring_start(a) <= hex_ring_start(b))]
#[variant(b - a)]
pub fn hex_ring_start_mono(a: Int, b: Int) {
    if a < b {
        hex_ring_start_mono(a + 1, b);
    }
}

/// Proves the supported domain keeps every patch count `<= u32::MAX`.
#[logic]
#[requires(0 <= r && r <= 37_836)]
#[ensures(3 * r * (r + 1) + 1 <= 4_294_802_197)]
#[ensures(4_294_802_197 <= u32::MAX@)]
pub fn hex_patch_bound(r: Int) {}

/// Proves ring-major indexing is injective: the only ring whose index window
/// `[hex_ring_start(s), hex_ring_start(s + 1))` contains `hex_ring_start(r) + p`
/// (with `0 <= p < hex_ring_len(r)`) is `s = r`.
#[logic]
#[requires(r >= 0 && s >= 0 && 0 <= p && p < hex_ring_len(r))]
#[requires(hex_ring_start(s) <= hex_ring_start(r) + p)]
#[requires(hex_ring_start(r) + p < hex_ring_start(s + 1))]
#[ensures(s == r)]
pub fn hex_ring_index_unique(r: Int, s: Int, p: Int) {
    if s < r {
        hex_ring_start_mono(s + 1, r);
    } else if r < s {
        hex_ring_start_mono(r + 1, s);
    }
}

/// Number of hexagons `3R(R + 1) + 1` in a hexagonal patch with outermost ring index `R`
/// (919 assemblies for `R = 17`, 271 pins for `R = 9`, 91 pins for `R = 5`).
#[requires(outer_ring@ <= HEX_MAX_RING@)]
#[ensures(result@ == hex_ring_start(outer_ring@ + 1))]
#[ensures(result@ == 3 * outer_ring@ * (outer_ring@ + 1) + 1)]
#[ensures(result@ <= u32::MAX@)]
#[must_use]
pub fn hex_patch_count(outer_ring: usize) -> usize {
    let _ = snapshot! { hex_patch_bound(outer_ring@) };
    3 * outer_ring * (outer_ring + 1) + 1
}

/// Number of hexagons `R(R + 1) + 1` in a 120° rotational sector of the patch, centre included
/// (307 of the 919 Superphénix assemblies).
#[requires(outer_ring@ <= HEX_MAX_RING@)]
#[ensures(result@ == outer_ring@ * (outer_ring@ + 1) + 1)]
#[ensures(3 * (result@ - 1) + 1 == hex_ring_start(outer_ring@ + 1))]
#[must_use]
pub fn hex_sector120_count(outer_ring: usize) -> usize {
    let _ = snapshot! { hex_patch_bound(outer_ring@) };
    outer_ring * (outer_ring + 1) + 1
}

/// Ring-major index `hex_ring_start(ring) + pos` of position `pos` in ring `ring`, or `None` when
/// `pos >= hex_ring_len(ring)`.
#[requires(ring@ <= HEX_MAX_RING@)]
#[ensures(match result {
    Some(v) => pos@ < hex_ring_len(ring@)
        && v@ == hex_ring_start(ring@) + pos@
        && v@ < hex_ring_start(ring@ + 1)
        && v@ <= u32::MAX@,
    None => pos@ >= hex_ring_len(ring@),
})]
#[must_use]
pub fn hex_ring_pos_to_index(ring: usize, pos: usize) -> Option<usize> {
    let _ = snapshot! { hex_patch_bound(ring@) };
    let _ = snapshot! { hex_ring_start_step(ring@) };
    if ring == 0 {
        if pos == 0 {
            return Some(0);
        }
        return None;
    }
    if pos >= 6 * ring {
        return None;
    }
    Some(3 * ring * (ring - 1) + 1 + pos)
}

/// Inverse of [`hex_ring_pos_to_index`]: the ring containing ring-major index `idx` and the
/// position inside it (`O(sqrt(idx))`, panic-free).
#[requires(idx@ <= u32::MAX@)]
#[ensures(hex_ring_start(result.0@) <= idx@ && idx@ < hex_ring_start(result.0@ + 1))]
#[ensures(result.1@ == idx@ - hex_ring_start(result.0@))]
#[ensures(result.1@ < hex_ring_len(result.0@))]
#[must_use]
pub fn hex_index_to_ring_pos(idx: usize) -> (usize, usize) {
    let mut ring: usize = 0;
    let mut start: usize = 0;
    let mut len: usize = 1;
    #[invariant(start@ == hex_ring_start(ring@))]
    #[invariant(len@ == hex_ring_len(ring@))]
    #[invariant(start@ <= idx@)]
    #[invariant(ring@ <= start@)]
    #[variant(idx@ - start@)]
    while idx - start >= len {
        let _ = snapshot! { hex_ring_start_step(ring@) };
        start += len;
        ring += 1;
        len = 6 * ring;
    }
    let _ = snapshot! { hex_ring_start_step(ring@) };
    (ring, idx - start)
}

/// Subchannel counts `(interior, edge, corner) = (6R^2, 6R, 6)` of a wire-wrapped bundle whose
/// pins fill rings `0..=R`: triangular subchannels bounded by three pins, subchannels between two
/// outer-ring pins and the duct wall, and the six duct corners (546 for the 271-pin MOX bundle,
/// 186 for the 91-pin blanket bundle). The total equals `2 * pins + 4` for every full bundle.
#[requires(outer_ring@ >= 1 && outer_ring@ <= HEX_MAX_RING@)]
#[ensures(result.0@ == 6 * outer_ring@ * outer_ring@)]
#[ensures(result.1@ == 6 * outer_ring@)]
#[ensures(result.2@ == 6)]
#[ensures(result.0@ + result.1@ + result.2@ == 2 * hex_ring_start(outer_ring@ + 1) + 4)]
#[must_use]
pub fn bundle_subchannel_counts(outer_ring: usize) -> (usize, usize, usize) {
    let _ = snapshot! { hex_patch_bound(outer_ring@) };
    (6 * outer_ring * outer_ring, 6 * outer_ring, 6)
}

/// Layer-major prism cell index `(layer * n_hex + hex) * cells_per_hex + sub` of an extruded
/// `HexZ` mesh (`atome-mesh` stores `Hex2D` cells hex-major then sub-cell, layer by layer), or
/// `None` on `usize` overflow.
#[requires(hex@ < n_hex@ && sub@ < cells_per_hex@)]
#[ensures(match result {
    Some(v) => v@ == (layer@ * n_hex@ + hex@) * cells_per_hex@ + sub@,
    None => (layer@ * n_hex@ + hex@) * cells_per_hex@ + sub@ > usize::MAX@,
})]
#[must_use]
pub fn prism_cell_index(
    layer: usize,
    hex: usize,
    sub: usize,
    n_hex: usize,
    cells_per_hex: usize,
) -> Option<usize> {
    let lh = layer.checked_mul(n_hex)?;
    let col = lh.checked_add(hex)?;
    let base = col.checked_mul(cells_per_hex)?;
    base.checked_add(sub)
}

/// Inverse of [`prism_cell_index`]: `(layer, hex, sub)` of prism cell `cell`.
#[requires(n_hex@ > 0 && cells_per_hex@ > 0)]
#[ensures(result.1@ < n_hex@ && result.2@ < cells_per_hex@)]
#[ensures((result.0@ * n_hex@ + result.1@) * cells_per_hex@ + result.2@ == cell@)]
#[must_use]
pub fn prism_cell_decode(
    cell: usize,
    n_hex: usize,
    cells_per_hex: usize,
) -> (usize, usize, usize) {
    let col = cell / cells_per_hex;
    let sub = cell % cells_per_hex;
    let layer = col / n_hex;
    let hex = col % n_hex;
    (layer, hex, sub)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{
        HEX_MAX_RING, bundle_subchannel_counts, hex_index_to_ring_pos, hex_patch_count,
        hex_ring_pos_to_index, hex_sector120_count, prism_cell_decode, prism_cell_index,
    };

    #[test]
    fn hex_counts_match_superphenix_core_and_bundles() {
        assert_eq!(hex_patch_count(0), 1);
        assert_eq!(hex_patch_count(17), 919);
        assert_eq!(hex_sector120_count(17), 307);
        assert_eq!(hex_patch_count(9), 271);
        assert_eq!(hex_patch_count(5), 91);
        assert_eq!(bundle_subchannel_counts(9), (486, 54, 6));
        let (i, e, c) = bundle_subchannel_counts(5);
        assert_eq!(i + e + c, 186);
        assert!(u32::try_from(hex_patch_count(HEX_MAX_RING)).is_ok());
        assert!(u32::try_from(hex_patch_count(HEX_MAX_RING + 1)).is_err());
    }

    #[test]
    fn ring_major_and_prism_indices_round_trip() {
        let n = hex_patch_count(12);
        for idx in 0..n {
            let (ring, pos) = hex_index_to_ring_pos(idx);
            assert!(ring <= 12);
            assert_eq!(hex_ring_pos_to_index(ring, pos), Some(idx));
        }
        assert_eq!(hex_ring_pos_to_index(0, 1), None);
        assert_eq!(hex_ring_pos_to_index(3, 18), None);
        assert_eq!(hex_ring_pos_to_index(3, 17), Some(hex_patch_count(3) - 1));
        assert_eq!(hex_index_to_ring_pos(919 - 1), (17, 6 * 17 - 1));

        let (n_hex, cph, nz) = (7_usize, 6_usize, 4_usize);
        let mut expect = 0_usize;
        for layer in 0..nz {
            for hex in 0..n_hex {
                for sub in 0..cph {
                    assert_eq!(
                        prism_cell_index(layer, hex, sub, n_hex, cph),
                        Some(expect)
                    );
                    assert_eq!(prism_cell_decode(expect, n_hex, cph), (layer, hex, sub));
                    expect += 1;
                }
            }
        }
        assert_eq!(prism_cell_index(usize::MAX, 0, 0, 2, 1), None);
    }
}
