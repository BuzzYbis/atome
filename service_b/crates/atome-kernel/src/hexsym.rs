// SPDX-License-Identifier: MIT

//! Creusot-verified 120° rotational symmetry of the hexagonal lattice (Milestone 7a, `C23`).
//!
//! Hexagons carry axial coordinates `(q, r)` (cube coordinates `(q, r, -q - r)`), the hexagonal
//! ring of `(q, r)` is `max(|q|, |r|, |q + r|)`, the 120° rotation about the central hexagon is
//! `R120(q, r) = (-q - r, q)`, and the fundamental sector keeps the centre plus every hexagon
//! with `r > 0` and `q + r >= 0`. The Superphénix 120° sector model (`307` of the `919`
//! assemblies, `CoreMap::to_sector_120`) rests on the facts `C23` proves:
//! 1. `R120` has order 3 and preserves rings (`rot120_order3`, `rot120_ring`);
//! 2. the sector is a fundamental domain: every hexagon other than the centre has exactly one of
//!    its three orbit images inside it (`sector120_partition`);
//! 3. a sector-major enumeration `index <-> (ring, pos) <-> (q, r)` is a bijection onto the
//!    sector, with `2k` hexagons on ring `k >= 1`: the index of a sector hexagon of ring `k` lies
//!    in `[k(k - 1) + 1, k(k + 1) + 1)` and determines the hexagon (`sector120_index_unique`), so
//!    a sector of outermost ring `R` holds exactly `R(R + 1) + 1` hexagons (`C17`'s
//!    `hex_sector120_count`);
//! 4. the executable routines match these definitions and never overflow: they reject
//!    coordinates outside `|q|, |r| <= HEX_COORD_MAX` instead of wrapping or panicking.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Largest supported axial coordinate magnitude (`|q|, |r| <= HEX_COORD_MAX`): every
/// intermediate (`-q - r`, `|q + r|`, sector indices up to ring `HEX_COORD_MAX`) stays inside
/// `i32`, and every patch up to `C17`'s `HEX_MAX_RING` lies in the domain.
pub const HEX_COORD_MAX: i32 = 37_836;

// - functions section                                                                - //

/// `|x|` on mathematical integers.
#[logic(open)]
pub fn iabs(x: Int) -> Int {
    pearlite! { if x >= 0 { x } else { -x } }
}

/// `max(a, b)` on mathematical integers.
#[logic(open)]
pub fn imax(a: Int, b: Int) -> Int {
    pearlite! { if a >= b { a } else { b } }
}

/// Hexagonal ring `max(|q|, |r|, |q + r|)` of the axial coordinate `p = (q, r)`.
#[logic(open)]
pub fn hex_ring_of(p: (Int, Int)) -> Int {
    pearlite! { imax(imax(iabs(p.0), iabs(p.1)), iabs(p.0 + p.1)) }
}

/// Whether `p = (q, r)` lies in the fundamental 120° sector (centre, or `r > 0` and `q + r >= 0`).
#[logic(open)]
pub fn in_sector120(p: (Int, Int)) -> bool {
    pearlite! { (p.0 == 0 && p.1 == 0) || (p.1 > 0 && p.0 + p.1 >= 0) }
}

/// The 120° rotation `R120(q, r) = (-q - r, q)` about the central hexagon.
#[logic(open)]
pub fn rot120(p: (Int, Int)) -> (Int, Int) {
    pearlite! { (-p.0 - p.1, p.0) }
}

/// Coordinate domain of the executable routines: `|q|, |r| <= HEX_COORD_MAX`.
#[logic(open)]
pub fn coord_in_domain(p: (Int, Int)) -> bool {
    pearlite! { iabs(p.0) <= HEX_COORD_MAX@ && iabs(p.1) <= HEX_COORD_MAX@ }
}

/// Sector-major index of the first sector hexagon of ring `k` (`0` for the centre,
/// `k(k - 1) + 1` otherwise).
#[logic(open)]
pub fn sector120_ring_start(k: Int) -> Int {
    pearlite! { if k == 0 { 0 } else { k * (k - 1) + 1 } }
}

/// Sector hexagons on ring `k` (`1` for the centre, `2k` otherwise).
#[logic(open)]
pub fn sector120_ring_len(k: Int) -> Int {
    pearlite! { if k == 0 { 1 } else { 2 * k } }
}

/// Coordinate of position `pos` on sector ring `k >= 1`: `(k - 1 - pos, min(pos + 1, k))`, which
/// walks the `q >= 0` edge `q + r = k` for `pos < k`, then the outer edge `r = k`.
#[logic(open)]
pub fn sector120_coord(k: Int, pos: Int) -> (Int, Int) {
    pearlite! {
        if k == 0 { (0, 0) } else if pos < k { (k - 1 - pos, pos + 1) } else { (k - 1 - pos, k) }
    }
}

/// Sector-major index of a sector hexagon: `0` for the centre, otherwise
/// `sector120_ring_start(k) + (k - 1 - q)` with `k` its ring.
#[logic(open)]
pub fn sector120_index(p: (Int, Int)) -> Int {
    pearlite! {
        if p.0 == 0 && p.1 == 0 { 0 } else {
            sector120_ring_start(hex_ring_of(p)) + hex_ring_of(p) - 1 - p.0
        }
    }
}

/// Proves `R120` has order 3 (`R120^2(q, r) = (r, -q - r)`).
#[logic]
#[ensures(rot120(rot120(p)) == (p.1, -p.0 - p.1))]
#[ensures(rot120(rot120(rot120(p))) == p)]
pub fn rot120_order3(p: (Int, Int)) {}

/// Proves `R120` preserves the hexagonal ring.
#[logic]
#[ensures(hex_ring_of(rot120(p)) == hex_ring_of(p))]
pub fn rot120_ring(p: (Int, Int)) {}

/// Proves the sector is a fundamental domain of `R120`: every hexagon other than the centre has
/// exactly one of its three orbit images `p`, `R120(p)`, `R120^2(p)` inside the sector.
#[logic]
#[requires(!(p.0 == 0 && p.1 == 0))]
#[ensures(in_sector120(p) || in_sector120(rot120(p)) || in_sector120(rot120(rot120(p))))]
#[ensures(!(in_sector120(p) && in_sector120(rot120(p))))]
#[ensures(!(in_sector120(p) && in_sector120(rot120(rot120(p)))))]
#[ensures(!(in_sector120(rot120(p)) && in_sector120(rot120(rot120(p)))))]
pub fn sector120_partition(p: (Int, Int)) {
    rot120_order3(p);
}

/// Proves consecutive sector ring starts differ by the sector ring length.
#[logic]
#[requires(k >= 0)]
#[ensures(sector120_ring_start(k + 1) == sector120_ring_start(k) + sector120_ring_len(k))]
pub fn sector120_ring_start_step(k: Int) {}

/// Proves sector ring starts are non-decreasing in the ring index.
#[logic]
#[requires(0 <= a && a <= b)]
#[ensures(sector120_ring_start(a) <= sector120_ring_start(b))]
#[variant(b - a)]
pub fn sector120_ring_start_mono(a: Int, b: Int) {
    if a < b {
        sector120_ring_start_step(a);
        sector120_ring_start_mono(a + 1, b);
    }
}

/// Proves the enumeration is sound: position `pos < 2k` of ring `k >= 1` is a sector hexagon of
/// ring `k` whose index is `sector120_ring_start(k) + pos`.
#[logic]
#[requires(k >= 1 && 0 <= pos && pos < 2 * k)]
#[ensures(in_sector120(sector120_coord(k, pos)))]
#[ensures(hex_ring_of(sector120_coord(k, pos)) == k)]
#[ensures(sector120_index(sector120_coord(k, pos)) == sector120_ring_start(k) + pos)]
pub fn sector120_enum_sound(k: Int, pos: Int) {}

/// Proves the enumeration is complete: every sector hexagon other than the centre is position
/// `k - 1 - q < 2k` of its ring `k >= 1`.
#[logic]
#[requires(in_sector120(p) && !(p.0 == 0 && p.1 == 0))]
#[ensures(hex_ring_of(p) >= 1)]
#[ensures(0 <= hex_ring_of(p) - 1 - p.0 && hex_ring_of(p) - 1 - p.0 < 2 * hex_ring_of(p))]
#[ensures(sector120_coord(hex_ring_of(p), hex_ring_of(p) - 1 - p.0) == p)]
pub fn sector120_enum_complete(p: (Int, Int)) {}

/// Proves a sector index lies in its ring's window `[start(k), start(k + 1))`.
#[logic]
#[requires(in_sector120(p))]
#[ensures(sector120_ring_start(hex_ring_of(p)) <= sector120_index(p))]
#[ensures(sector120_index(p) < sector120_ring_start(hex_ring_of(p) + 1))]
pub fn sector120_index_window(p: (Int, Int)) {
    sector120_ring_start_step(hex_ring_of(p));
    if !(p.0 == 0 && p.1 == 0) {
        sector120_enum_complete(p);
    }
}

/// Proves the sector-major index is injective on the sector: two sector hexagons with the same
/// index are the same hexagon.
#[logic]
#[requires(in_sector120(p) && in_sector120(s))]
#[requires(sector120_index(p) == sector120_index(s))]
#[ensures(p == s)]
pub fn sector120_index_unique(p: (Int, Int), s: (Int, Int)) {
    sector120_index_window(p);
    sector120_index_window(s);
    let (kp, ks) = (hex_ring_of(p), hex_ring_of(s));
    if kp < ks {
        sector120_ring_start_mono(kp + 1, ks);
    } else if ks < kp {
        sector120_ring_start_mono(ks + 1, kp);
    }
    if !(p.0 == 0 && p.1 == 0) {
        sector120_enum_complete(p);
    }
    if !(s.0 == 0 && s.1 == 0) {
        sector120_enum_complete(s);
    }
}

/// Whether `(q, r)` lies in the fundamental 120° sector. Total on `i32`: `q + r >= 0` is tested
/// as `q >= -r` under `r > 0`, which cannot overflow.
#[ensures(result == in_sector120((q@, r@)))]
#[must_use]
pub fn sector120_contains(q: i32, r: i32) -> bool {
    (q == 0 && r == 0) || (r > 0 && q >= -r)
}

/// Whether `(q, r)` lies in the coordinate domain `|q|, |r| <= HEX_COORD_MAX`.
#[ensures(result == coord_in_domain((q@, r@)))]
#[must_use]
#[allow(
    clippy::manual_range_contains,
    reason = "creusot-std specifies no `RangeInclusive::contains`; plain comparisons are proved"
)]
pub fn hex_coord_in_domain(q: i32, r: i32) -> bool {
    -HEX_COORD_MAX <= q && q <= HEX_COORD_MAX && -HEX_COORD_MAX <= r && r <= HEX_COORD_MAX
}

/// Hexagonal ring `max(|q|, |r|, |q + r|)`, or `None` outside the coordinate domain.
#[ensures(match result {
    Some(m) => coord_in_domain((q@, r@)) && m@ == hex_ring_of((q@, r@)),
    None => !coord_in_domain((q@, r@)),
})]
#[must_use]
pub fn hex_ring_checked(q: i32, r: i32) -> Option<i32> {
    if !hex_coord_in_domain(q, r) {
        return None;
    }
    let s = q + r;
    let aq = if q < 0 { -q } else { q };
    let ar = if r < 0 { -r } else { r };
    let a_s = if s < 0 { -s } else { s };
    let m = if aq >= ar { aq } else { ar };
    Some(if m >= a_s { m } else { a_s })
}

/// The 120° rotation `R120(q, r) = (-q - r, q)`, or `None` outside the coordinate domain.
#[ensures(match result {
    Some(t) => coord_in_domain((q@, r@))
        && (t.0@, t.1@) == rot120((q@, r@))
        && hex_ring_of((t.0@, t.1@)) == hex_ring_of((q@, r@)),
    None => !coord_in_domain((q@, r@)),
})]
#[must_use]
pub fn hex_rotate120(q: i32, r: i32) -> Option<(i32, i32)> {
    if !hex_coord_in_domain(q, r) {
        return None;
    }
    let _ = snapshot! { rot120_ring((q@, r@)) };
    Some((-q - r, q))
}

/// Canonical fundamental-sector representative of the `R120` orbit of `(q, r)` (the orbit image
/// inside the sector, `(q, r)` itself when already there), or `None` outside the domain.
#[ensures(match result {
    Some(c) => coord_in_domain((q@, r@))
        && in_sector120((c.0@, c.1@))
        && hex_ring_of((c.0@, c.1@)) == hex_ring_of((q@, r@))
        && ((c.0@, c.1@) == (q@, r@)
            || (c.0@, c.1@) == rot120((q@, r@))
            || (c.0@, c.1@) == rot120(rot120((q@, r@))))
        && (in_sector120((q@, r@)) ==> (c.0@, c.1@) == (q@, r@)),
    None => !coord_in_domain((q@, r@)),
})]
#[must_use]
pub fn hex_sector120_canonical(q: i32, r: i32) -> Option<(i32, i32)> {
    if !hex_coord_in_domain(q, r) {
        return None;
    }
    let _ = snapshot! { rot120_order3((q@, r@)) };
    let _ = snapshot! { rot120_ring((q@, r@)) };
    let _ = snapshot! { rot120_ring(rot120((q@, r@))) };
    if sector120_contains(q, r) {
        return Some((q, r));
    }
    let _ = snapshot! { sector120_partition((q@, r@)) };
    let (q1, r1) = (-q - r, q);
    if sector120_contains(q1, r1) {
        return Some((q1, r1));
    }
    Some((r, -q - r))
}

/// Sector-major index of a sector hexagon (`0` for the centre, `k(k - 1) + 1 + (k - 1 - q)` on
/// ring `k`), or `None` outside the sector, the domain, or ring `HEX_COORD_MAX`. Distinct sector
/// hexagons get distinct indices (`sector120_index_unique`), and ring `k` maps onto
/// `[k(k - 1) + 1, k(k + 1) + 1)`.
#[ensures(match result {
    Some(i) => in_sector120((q@, r@))
        && coord_in_domain((q@, r@))
        && hex_ring_of((q@, r@)) <= HEX_COORD_MAX@
        && i@ == sector120_index((q@, r@))
        && sector120_ring_start(hex_ring_of((q@, r@))) <= i@
        && i@ < sector120_ring_start(hex_ring_of((q@, r@)) + 1),
    None => !in_sector120((q@, r@))
        || !coord_in_domain((q@, r@))
        || hex_ring_of((q@, r@)) > HEX_COORD_MAX@,
})]
#[must_use]
pub fn hex_sector120_index(q: i32, r: i32) -> Option<i32> {
    if !sector120_contains(q, r) {
        return None;
    }
    let k = hex_ring_checked(q, r)?;
    if k > HEX_COORD_MAX {
        return None;
    }
    let _ = snapshot! { sector120_index_window((q@, r@)) };
    if k == 0 {
        return Some(0);
    }
    Some(k * (k - 1) + 1 + (k - 1 - q))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sector120_rotation_partition_and_enumeration_match_brute_force() {
        let rmax = 17_i32;
        let mut sector = Vec::new();
        for q in -rmax..=rmax {
            for r in -rmax..=rmax {
                let ring = hex_ring_checked(q, r).unwrap();
                assert_eq!(ring, q.abs().max(r.abs()).max((q + r).abs()));
                if ring > rmax {
                    continue;
                }
                let (q1, r1) = hex_rotate120(q, r).unwrap();
                let (q2, r2) = (r, -q - r);
                assert_eq!(hex_rotate120(q1, r1), Some((q2, r2)));
                assert_eq!(hex_rotate120(q2, r2), Some((q, r)));
                assert_eq!(hex_ring_checked(q1, r1), Some(ring));
                let hits = [(q, r), (q1, r1), (q2, r2)]
                    .iter()
                    .filter(|&&(a, b)| sector120_contains(a, b))
                    .count();
                assert_eq!(hits, if (q, r) == (0, 0) { 3 } else { 1 });
                let c = hex_sector120_canonical(q, r).unwrap();
                assert!(sector120_contains(c.0, c.1));
                assert!(c == (q, r) || c == (q1, r1) || c == (q2, r2));
                if sector120_contains(q, r) {
                    sector.push((hex_sector120_index(q, r).unwrap(), (q, r)));
                } else {
                    assert_eq!(hex_sector120_index(q, r), None);
                }
            }
        }
        sector.sort_unstable();
        assert_eq!(sector.len(), 307);
        for (expected, &(idx, _)) in sector.iter().enumerate() {
            assert_eq!(usize::try_from(idx).unwrap(), expected);
        }
    }

    #[test]
    fn out_of_domain_coordinates_are_rejected_without_overflow() {
        for (q, r) in [
            (i32::MIN, 0),
            (0, i32::MIN),
            (i32::MAX, i32::MAX),
            (HEX_COORD_MAX + 1, 0),
            (0, -HEX_COORD_MAX - 1),
        ] {
            assert_eq!(hex_ring_checked(q, r), None);
            assert_eq!(hex_rotate120(q, r), None);
            assert_eq!(hex_sector120_canonical(q, r), None);
            assert_eq!(hex_sector120_index(q, r), None);
        }
        assert!(!sector120_contains(i32::MIN, i32::MIN));
        assert!(sector120_contains(i32::MAX, i32::MAX));
        assert_eq!(
            hex_ring_checked(HEX_COORD_MAX, HEX_COORD_MAX),
            Some(2 * HEX_COORD_MAX)
        );
        assert_eq!(hex_sector120_index(HEX_COORD_MAX, HEX_COORD_MAX), None);
        let top = hex_sector120_index(-HEX_COORD_MAX, HEX_COORD_MAX).unwrap();
        assert_eq!(top, HEX_COORD_MAX * (HEX_COORD_MAX + 1));
    }
}
