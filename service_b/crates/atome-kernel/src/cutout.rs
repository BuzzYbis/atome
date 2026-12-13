//! Creusot-verified Tier 3 pin-cutout geometry, CSR assembly-partition slicing (`C34`), and
//! conformal 1D flat-interface interval overlay conservation (`C35`) (Milestone 9).
//!
//! - `C34`: full and corner-truncated hexagonal pin counts ([`cutout_pin_count`]), pin-matched rim
//!   slot counts ([`cutout_rim_count`]), round-trip local `(pin | rim(flat, slot))` decoding
//!   ([`cutout_local_rim_index`], [`cutout_decode_local_cell`]), variable-cells-per-SA 3D extrusion
//!   bijections ([`cutout_3d_cell_index`], [`cutout_3d_cell_decode`], [`cutout_sa_3d_range`]),
//!   per-SA pin count bounds ([`validate_cutout_pin_counts`]), and ghost `Real` area & nuclide
//!   conservation lemmas.
//! - `C35`: exact two-pointer 1D interval overlay ([`overlay_flat_intervals`]) merging mismatched
//!   outer-flat discretizations (e.g. `Tri(1)`/`Hex1` single segment vs `R + 1` cutout rim segments
//!   or two adjacent cutout assemblies) with contiguous `[0, total_len]` tiling and zero gaps or
//!   overlaps.

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

#[cfg(creusot)]
use crate::aggregate::{is_valid_node_indptr, node_indptr_le};

/// Largest supported outermost pin ring index (`C34`), well within `u32` limits.
pub const CUTOUT_MAX_RING: usize = 64;

/// Decoded role of a local 2D cell inside a pin-resolved cutout assembly (`C34`).
#[derive(std::clone::Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum CutoutLocalCell {
    /// Explicit interior or boundary fuel/absorber/steel pin `0..n_pins`.
    Pin(usize),
    /// Polygonal hexcan/coolant/inter-wrapper rim cell `(flat < 6, slot < slots_per_flat)`.
    Rim {
        /// Assembly flat index `0..6`.
        flat: usize,
        /// Tangential slot index `0..slots_per_flat` along flat `flat`.
        slot: usize,
    },
}

/// Logic closed form for the pin count in a cutout assembly of outermost ring `outer_ring`.
#[logic(open)]
pub fn cutout_pin_count_spec(outer_ring: Int, truncate_corners: bool) -> Int {
    pearlite! {
        if truncate_corners {
            3 * outer_ring * (outer_ring + 1) - 5
        } else {
            3 * outer_ring * (outer_ring + 1) + 1
        }
    }
}

/// Number of explicit pins inside a hexagonal assembly of outermost ring `outer_ring`, with
/// optional removal of the 6 extreme ring-`R` corner pins (e.g. `R=9,false -> 271` MOX,
/// `R=5,false -> 91` blanket, `R=3,true -> 31` SCP absorber, `R=5,true -> 85` DIMEP steel rods).
#[requires(outer_ring@ <= CUTOUT_MAX_RING@)]
#[requires(!truncate_corners || outer_ring@ >= 2)]
#[ensures(result@ >= 1)]
#[ensures(result@ == cutout_pin_count_spec(outer_ring@, truncate_corners))]
#[ensures(!truncate_corners ==> result@ == 3 * outer_ring@ * (outer_ring@ + 1) + 1)]
#[ensures(truncate_corners ==> result@ == 3 * outer_ring@ * (outer_ring@ + 1) - 5)]
#[must_use]
pub fn cutout_pin_count(outer_ring: usize, truncate_corners: bool) -> usize {
    let full = 3 * outer_ring * (outer_ring + 1) + 1;
    if truncate_corners { full - 6 } else { full }
}

/// Number of pin-matched hexcan/edge-coolant/inter-wrapper rim cells `6 * (outer_ring + 1)`
/// bordering the 6 outer flats of a cutout assembly (`60` MOX, `36` blanket/DIMEP, `24` SCP).
#[requires(outer_ring@ >= 1 && outer_ring@ <= CUTOUT_MAX_RING@)]
#[ensures(result@ == 6 * (outer_ring@ + 1))]
#[ensures(result@ >= 12)]
#[must_use]
pub fn cutout_rim_count(outer_ring: usize) -> usize {
    6 * (outer_ring + 1)
}

/// Total 2D cells (`pins + rim`) in one cutout assembly (`331` MOX, `127` blanket, `55` SCP,
/// `121` DIMEP).
#[requires(outer_ring@ >= 1 && outer_ring@ <= CUTOUT_MAX_RING@)]
#[requires(!truncate_corners || outer_ring@ >= 2)]
#[ensures(result@ == cutout_pin_count_spec(outer_ring@, truncate_corners) + 6 * (outer_ring@ + 1))]
#[ensures(result@ >= 13)]
#[must_use]
pub fn cutout_sa_cell_count(outer_ring: usize, truncate_corners: bool) -> usize {
    cutout_pin_count(outer_ring, truncate_corners) + cutout_rim_count(outer_ring)
}

/// Local 2D cell index `n_pins + flat * slots_per_flat + slot` of rim cell `(flat, slot)`, or
/// `None` when `flat >= 6` or `slot >= slots_per_flat`.
#[requires(slots_per_flat@ >= 1)]
#[requires(n_pins@ + 6 * slots_per_flat@ <= usize::MAX@)]
#[ensures(match result {
    Some(idx) => flat@ < 6
        && slot@ < slots_per_flat@
        && idx@ == n_pins@ + flat@ * slots_per_flat@ + slot@
        && n_pins@ <= idx@
        && idx@ < n_pins@ + 6 * slots_per_flat@,
    None => flat@ >= 6 || slot@ >= slots_per_flat@,
})]
#[must_use]
pub fn cutout_local_rim_index(
    n_pins: usize,
    flat: usize,
    slot: usize,
    slots_per_flat: usize,
) -> Option<usize> {
    if flat >= 6 || slot >= slots_per_flat {
        return None;
    }
    Some(n_pins + flat * slots_per_flat + slot)
}

/// Inverse of [`cutout_local_rim_index`] & pin numbering: decodes `local < n_pins + 6 * slots_per_flat`
/// back into `Pin(local)` or `Rim { flat, slot }`, returning `None` if out of range (`C34`).
#[requires(slots_per_flat@ >= 1)]
#[requires(n_pins@ + 6 * slots_per_flat@ <= usize::MAX@)]
#[ensures(match result {
    Some(CutoutLocalCell::Pin(p)) => p@ == local@ && local@ < n_pins@,
    Some(CutoutLocalCell::Rim { flat, slot }) => flat@ < 6
        && slot@ < slots_per_flat@
        && local@ == n_pins@ + flat@ * slots_per_flat@ + slot@
        && local@ >= n_pins@
        && local@ < n_pins@ + 6 * slots_per_flat@,
    None => local@ >= n_pins@ + 6 * slots_per_flat@,
})]
#[must_use]
pub fn cutout_decode_local_cell(
    local: usize,
    n_pins: usize,
    slots_per_flat: usize,
) -> Option<CutoutLocalCell> {
    if local < n_pins {
        return Some(CutoutLocalCell::Pin(local));
    }
    let rim_off = local - n_pins;
    let total_rim = 6 * slots_per_flat;
    if rim_off >= total_rim {
        return None;
    }
    let flat = rim_off / slots_per_flat;
    let slot = rim_off % slots_per_flat;
    Some(CutoutLocalCell::Rim { flat, slot })
}

/// Layer-major 3D cell index `layer * n2d + cell_2d` for an extruded variable-cells-per-SA
/// 2D cutout mesh, returning `None` on out-of-bounds `cell_2d >= n2d` or `usize` overflow (`C34`).
#[requires(cell_2d@ < n2d@)]
#[ensures(match result {
    Some(v) => v@ == layer@ * n2d@ + cell_2d@,
    None => true,
})]
#[must_use]
pub fn cutout_3d_cell_index(layer: usize, n2d: usize, cell_2d: usize) -> Option<usize> {
    let base = layer.checked_mul(n2d)?;
    base.checked_add(cell_2d)
}

/// Exact inverse of [`cutout_3d_cell_index`]: decodes `cell_3d` into `(layer, cell_2d)` (`C34`).
#[requires(n2d@ > 0)]
#[ensures(result.1@ < n2d@)]
#[ensures(result.0@ * n2d@ + result.1@ == cell_3d@)]
#[must_use]
pub fn cutout_3d_cell_decode(cell_3d: usize, n2d: usize) -> (usize, usize) {
    (cell_3d / n2d, cell_3d % n2d)
}

/// Checked 3D cell range `(start, end)` belonging to assembly `sa` in axial `layer` of an extruded
/// cutout mesh whose 2D per-assembly partition is `sa_2d_indptr` (`C34`).
#[requires(is_valid_node_indptr(sa_2d_indptr@, n2d@, n_sa@))]
#[ensures(match result {
    Some((s, e)) => sa@ < n_sa@
        && s@ == layer@ * n2d@ + sa_2d_indptr@[sa@]@
        && e@ == layer@ * n2d@ + sa_2d_indptr@[sa@ + 1]@
        && s@ < e@
        && e@ <= (layer@ + 1) * n2d@,
    None => true,
})]
#[must_use]
pub fn cutout_sa_3d_range(
    layer: usize,
    sa: usize,
    n_sa: usize,
    n2d: usize,
    sa_2d_indptr: &[usize],
) -> Option<(usize, usize)> {
    if sa >= n_sa {
        return None;
    }
    let layer_base = layer.checked_mul(n2d)?;
    let _ = snapshot! { node_indptr_le(sa_2d_indptr@, n2d@, n_sa@, sa@ + 1, n_sa@) };
    let local_s = sa_2d_indptr[sa];
    let local_e = sa_2d_indptr[sa + 1];
    let s = layer_base.checked_add(local_s)?;
    let e = layer_base.checked_add(local_e)?;
    Some((s, e))
}

/// Logic predicate asserting each assembly `sa < n_sa` has `sa_pin_counts[sa]` within its 2D cell
/// slice `[sa_2d_indptr[sa], sa_2d_indptr[sa + 1])` (`C34`).
#[logic(open)]
pub fn valid_cutout_pin_counts_spec(
    n_sa: Int,
    sa_2d_indptr: Seq<usize>,
    sa_pin_counts: Seq<usize>,
) -> bool {
    pearlite! {
        sa_pin_counts.len() == n_sa
            && (forall<sa: Int> 0 <= sa && sa < n_sa ==>
                sa_pin_counts[sa]@ <= sa_2d_indptr[sa + 1]@ - sa_2d_indptr[sa]@)
    }
}

/// Validates that `sa_pin_counts` has length `n_sa` and every entry fits in the assembly's 2D
/// cell range (`0` for homogenized SAs, `n_pins` for cutout SAs) (`C34`).
#[requires(is_valid_node_indptr(sa_2d_indptr@, n2d@, n_sa@))]
#[ensures(result == valid_cutout_pin_counts_spec(n_sa@, sa_2d_indptr@, sa_pin_counts@))]
#[must_use]
pub fn validate_cutout_pin_counts(
    n_sa: usize,
    n2d: usize,
    sa_2d_indptr: &[usize],
    sa_pin_counts: &[usize],
) -> bool {
    let _ = n2d;
    if sa_pin_counts.len() != n_sa {
        return false;
    }
    let mut sa: usize = 0;
    #[invariant(sa@ <= n_sa@)]
    #[invariant(forall<j: Int> 0 <= j && j < sa@ ==>
        sa_pin_counts@[j]@ <= sa_2d_indptr@[j + 1]@ - sa_2d_indptr@[j]@)]
    #[variant(n_sa@ - sa@)]
    while sa < n_sa {
        let len_sa = sa_2d_indptr[sa + 1] - sa_2d_indptr[sa];
        if sa_pin_counts[sa] > len_sa {
            return false;
        }
        sa += 1;
    }
    true
}

/// Ghost `Real` area conservation lemma (`C34`): if a cutout partitions an assembly of area
/// `a_sa` into pins of total area `a_pins` and rim of total area `a_rim = a_sa - a_pins`
/// with `0 < a_pins < a_sa`, both sub-areas are strictly positive and sum to `a_sa`.
#[logic]
#[requires(a_sa > Real::from_int(0))]
#[requires(a_pins > Real::from_int(0) && a_pins < a_sa)]
#[requires(a_rim == a_sa - a_pins)]
#[ensures(a_rim > Real::from_int(0) && a_pins + a_rim == a_sa)]
pub fn cutout_area_conservation_lemma(a_sa: Real, a_pins: Real, a_rim: Real) {}

/// Ghost `Real` nuclide conservation lemma (`C34`): splitting homogenized density `n_hom` into
/// pin-fraction `alpha` on area `a_pins` (`n_pin = alpha * n_hom * a_sa / a_pins`) and
/// `(1 - alpha)` on area `a_rim` preserves total atoms `a_pins * n_pin + a_rim * n_rim == a_sa * n_hom`.
#[logic]
#[requires(a_sa > Real::from_int(0) && a_pins > Real::from_int(0) && a_rim > Real::from_int(0))]
#[requires(a_pins + a_rim == a_sa)]
#[requires(n_pin * a_pins == alpha * a_sa * n_hom)]
#[requires(n_rim * a_rim == (Real::from_int(1) - alpha) * a_sa * n_hom)]
#[ensures(a_pins * n_pin + a_rim * n_rim == a_sa * n_hom)]
pub fn cutout_nuclide_conservation_lemma(
    a_sa: Real,
    a_pins: Real,
    a_rim: Real,
    n_hom: Real,
    alpha: Real,
    n_pin: Real,
    n_rim: Real,
) {
}

/// Logic predicate asserting `ticks` is a strictly ascending breakpoint sequence partitioning
/// `[0, total_len]` (`total_len > 0`, `ticks.len() >= 2`) (`C35`).
#[logic(open)]
pub fn is_valid_ticks(ticks: Seq<u64>, total_len: u64) -> bool {
    pearlite! {
        total_len@ > 0
            && ticks.len() >= 2
            && ticks[0]@ == 0
            && ticks[ticks.len() - 1]@ == total_len@
            && (forall<i: Int> 0 <= i && i + 1 < ticks.len() ==> ticks[i]@ < ticks[i + 1]@)
    }
}

/// Ghost strict monotonicity lemma for valid 1D breakpoint ticks (`C35`): `a < b ==> ticks[a] < ticks[b]`.
#[logic]
#[requires(is_valid_ticks(ticks, total_len))]
#[requires(0 <= a && a < b && b < ticks.len())]
#[ensures(ticks[a]@ < ticks[b]@)]
#[variant(b - a)]
pub fn ticks_strict_lt(ticks: Seq<u64>, total_len: u64, a: Int, b: Int) {
    if a + 1 < b {
        ticks_strict_lt(ticks, total_len, a + 1, b);
    }
}

/// Ghost lemma proving strict monotonicity makes tick values injective (`C35`): if `ticks[a] == ticks[b]`
/// then `a == b`.
#[logic]
#[requires(is_valid_ticks(ticks, total_len))]
#[requires(0 <= a && a < ticks.len() && 0 <= b && b < ticks.len())]
#[requires(ticks[a]@ == ticks[b]@)]
#[ensures(a == b)]
pub fn ticks_injective(ticks: Seq<u64>, total_len: u64, a: Int, b: Int) {
    if a < b {
        ticks_strict_lt(ticks, total_len, a, b);
    } else if b < a {
        ticks_strict_lt(ticks, total_len, b, a);
    }
}

/// Validates that `ticks` forms a strictly ascending partition `[0, ..., total_len]` (`C35`).
#[ensures(result == is_valid_ticks(ticks@, total_len))]
#[must_use]
pub fn validate_flat_ticks(ticks: &[u64], total_len: u64) -> bool {
    let len = ticks.len();
    if total_len == 0 || len < 2 || ticks[0] != 0 || ticks[len - 1] != total_len {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ + 1 <= len@)]
    #[invariant(forall<j: Int> 0 <= j && j < i@ ==> ticks@[j]@ < ticks@[j + 1]@)]
    #[variant(len@ - 1 - i@)]
    while i + 1 < len {
        if ticks[i] >= ticks[i + 1] {
            return false;
        }
        i += 1;
    }
    true
}

/// Two-pointer exact 1D interval overlay merging breakpoint partitions `ticks_a` (`k_a` segments)
/// and `ticks_b` (`k_b` segments) over `[0, total_len]` into `m <= k_a + k_b` contiguous sub-faces
/// (`out_a[k] < k_a`, `out_b[k] < k_b`, `out_lo[k] < out_hi[k]`, `out_lo[0] == 0`,
/// `out_hi[m - 1] == total_len`, `out_hi[k] == out_lo[k + 1]`) (`C35`).
#[requires(is_valid_ticks(ticks_a@, total_len))]
#[requires(is_valid_ticks(ticks_b@, total_len))]
#[requires(out_a@.len() >= (ticks_a@.len() - 1) + (ticks_b@.len() - 1))]
#[requires(out_b@.len() >= (ticks_a@.len() - 1) + (ticks_b@.len() - 1))]
#[requires(out_lo@.len() >= (ticks_a@.len() - 1) + (ticks_b@.len() - 1))]
#[requires(out_hi@.len() >= (ticks_a@.len() - 1) + (ticks_b@.len() - 1))]
#[ensures(match result {
    Some(m) => m@ >= 1
        && m@ <= (ticks_a@.len() - 1) + (ticks_b@.len() - 1)
        && (^out_lo)@[0]@ == 0
        && (^out_hi)@[m@ - 1]@ == total_len@
        && (forall<k: Int> 0 <= k && k < m@ ==>
            (^out_a)@[k]@ < ticks_a@.len() - 1
            && (^out_b)@[k]@ < ticks_b@.len() - 1
            && (^out_lo)@[k]@ < (^out_hi)@[k]@)
        && (forall<k: Int> 0 <= k && k + 1 < m@ ==>
            (^out_hi)@[k]@ == (^out_lo)@[k + 1]@),
    None => false,
})]
#[allow(
    clippy::too_many_arguments,
    reason = "Creusot C35 slice-mutating two-pointer merge avoids heap allocation"
)]
pub fn overlay_flat_intervals(
    ticks_a: &[u64],
    ticks_b: &[u64],
    total_len: u64,
    out_a: &mut [usize],
    out_b: &mut [usize],
    out_lo: &mut [u64],
    out_hi: &mut [u64],
) -> Option<usize> {
    let _ = total_len;
    let ka = ticks_a.len() - 1;
    let kb = ticks_b.len() - 1;
    let mut ia: usize = 0;
    let mut ib: usize = 0;
    let mut m: usize = 0;
    let mut cur: u64 = 0;

    #[invariant(ia@ <= ka@ && ib@ <= kb@)]
    #[invariant(m@ <= ia@ + ib@)]
    #[invariant(cur@ <= total_len@)]
    #[invariant((ia@ == ka@) == (cur@ == total_len@))]
    #[invariant((ib@ == kb@) == (cur@ == total_len@))]
    #[invariant(ia@ < ka@ ==> cur@ < ticks_a@[ia@ + 1]@)]
    #[invariant(ib@ < kb@ ==> cur@ < ticks_b@[ib@ + 1]@)]
    #[invariant(out_a@.len() >= ka@ + kb@)]
    #[invariant(out_b@.len() >= ka@ + kb@)]
    #[invariant(out_lo@.len() >= ka@ + kb@)]
    #[invariant(out_hi@.len() >= ka@ + kb@)]
    #[invariant(m@ == 0 ==> cur@ == 0)]
    #[invariant(m@ > 0 ==> out_lo@[0]@ == 0 && out_hi@[m@ - 1]@ == cur@)]
    #[invariant(forall<k: Int> 0 <= k && k < m@ ==>
        out_a@[k]@ < ka@
        && out_b@[k]@ < kb@
        && out_lo@[k]@ < out_hi@[k]@)]
    #[invariant(forall<k: Int> 0 <= k && k + 1 < m@ ==>
        out_hi@[k]@ == out_lo@[k + 1]@)]
    #[variant((ka@ - ia@) + (kb@ - ib@))]
    while ia < ka && ib < kb {
        let next_a = ticks_a[ia + 1];
        let next_b = ticks_b[ib + 1];
        let next = if next_a <= next_b { next_a } else { next_b };
        out_a[m] = ia;
        out_b[m] = ib;
        out_lo[m] = cur;
        out_hi[m] = next;
        m += 1;
        cur = next;
        if next_a <= next_b {
            ia += 1;
            let _ = snapshot! { ticks_injective(ticks_a@, total_len, ia@, ka@) };
        }
        if next_b <= next_a {
            ib += 1;
            let _ = snapshot! { ticks_injective(ticks_b@, total_len, ib@, kb@) };
        }
    }
    Some(m)
}

#[cfg(kani)]
mod kani_proofs {
    use super::{
        CutoutLocalCell, cutout_3d_cell_decode, cutout_3d_cell_index, cutout_decode_local_cell,
        cutout_local_rim_index, cutout_pin_count, cutout_rim_count, cutout_sa_3d_range,
        cutout_sa_cell_count, overlay_flat_intervals, validate_cutout_pin_counts,
        validate_flat_ticks,
    };
    use crate::aggregate::validate_node_indptr;

    /// `C34`: local pin/rim encoding and decoding round-trips for arbitrary assembly cutouts.
    #[kani::proof]
    fn kani_verify_c34_cutout_bijection() {
        let ring = usize::from(kani::any::<u8>()) % 9 + 2;
        let trunc = kani::any::<bool>();
        let np = cutout_pin_count(ring, trunc);
        let nr = cutout_rim_count(ring);
        let nc = cutout_sa_cell_count(ring, trunc);
        assert!(nc == np + nr);
        let slots = ring + 1;
        assert!(nr == 6 * slots);

        let local = usize::from(kani::any::<u16>());
        if local < nc {
            match cutout_decode_local_cell(local, np, slots).unwrap() {
                CutoutLocalCell::Pin(p) => assert!(p == local && p < np),
                CutoutLocalCell::Rim { flat, slot } => {
                    assert!(flat < 6 && slot < slots);
                    assert!(cutout_local_rim_index(np, flat, slot, slots) == Some(local));
                }
            }
        } else {
            assert!(cutout_decode_local_cell(local, np, slots).is_none());
        }

        let layer = usize::from(kani::any::<u8>()) % 8;
        let n2d = usize::from(kani::any::<u8>()) % 16 + 1;
        let c2 = usize::from(kani::any::<u8>()) % n2d;
        let c3 = cutout_3d_cell_index(layer, n2d, c2).unwrap();
        assert!(cutout_3d_cell_decode(c3, n2d) == (layer, c2));
    }

    /// `C34`: 3D assembly cell range and per-SA pin count validation are exact and panic-free.
    #[kani::proof]
    fn kani_verify_c34_sa_range_and_pin_counts() {
        let s0 = usize::from(kani::any::<u8>()) % 4 + 1;
        let s1 = usize::from(kani::any::<u8>()) % 4 + 1;
        let s2 = usize::from(kani::any::<u8>()) % 4 + 1;
        let indptr = [0, s0, s0 + s1, s0 + s1 + s2];
        let n2d = indptr[3];
        assert!(validate_node_indptr(n2d, 3, &indptr));

        let p0 = usize::from(kani::any::<u8>()) % (s0 + 1);
        let p1 = usize::from(kani::any::<u8>()) % (s1 + 1);
        let p2 = usize::from(kani::any::<u8>()) % (s2 + 1);
        assert!(validate_cutout_pin_counts(3, n2d, &indptr, &[p0, p1, p2]));

        let layer = usize::from(kani::any::<u8>()) % 8;
        let sa = usize::from(kani::any::<u8>()) % 4;
        let res = cutout_sa_3d_range(layer, sa, 3, n2d, &indptr);
        if sa < 3 {
            let (lo, hi) = res.unwrap();
            assert!(lo < hi && hi <= (layer + 1) * n2d);
        } else {
            assert!(res.is_none());
        }
    }

    /// `C35`: arbitrary strictly ascending breakpoints on `[0, 100]` overlay contiguously with
    /// exact total length preservation (`sum(hi - lo) == 100`).
    #[kani::proof]
    fn kani_verify_c35_flat_overlay_conservation() {
        let a1 = u64::from(kani::any::<u8>()) % 98 + 1;
        let a2 = u64::from(kani::any::<u8>()) % 98 + 1;
        let b1 = u64::from(kani::any::<u8>()) % 98 + 1;
        kani::assume(a1 < a2 && a2 < 100 && b1 < 100);
        let ta = [0_u64, a1, a2, 100];
        let tb = [0_u64, b1, 100];
        assert!(validate_flat_ticks(&ta, 100));
        assert!(validate_flat_ticks(&tb, 100));

        let mut oa = [0_usize; 5];
        let mut ob = [0_usize; 5];
        let mut olo = [0_u64; 5];
        let mut ohi = [0_u64; 5];
        let m =
            overlay_flat_intervals(&ta, &tb, 100, &mut oa, &mut ob, &mut olo, &mut ohi).unwrap();
        assert!(m >= 1 && m <= 5);
        assert!(olo[0] == 0 && ohi[m - 1] == 100);
        let mut total = 0_u64;
        for k in 0..5 {
            if k < m {
                assert!(oa[k] < 3 && ob[k] < 2 && olo[k] < ohi[k]);
                total += ohi[k] - olo[k];
                if k + 1 < m {
                    assert!(ohi[k] == olo[k + 1]);
                }
            }
        }
        assert!(total == 100);
    }
}

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::aggregate::validate_node_indptr;

    #[test]
    fn c34_cutout_counts_match_spx_bundles() {
        assert_eq!(cutout_pin_count(9, false), 271);
        assert_eq!(cutout_pin_count(5, false), 91);
        assert_eq!(cutout_pin_count(3, true), 31);
        assert_eq!(cutout_pin_count(5, true), 85);

        assert_eq!(cutout_rim_count(9), 60);
        assert_eq!(cutout_rim_count(5), 36);
        assert_eq!(cutout_rim_count(3), 24);

        assert_eq!(cutout_sa_cell_count(9, false), 331);
        assert_eq!(cutout_sa_cell_count(5, false), 127);
        assert_eq!(cutout_sa_cell_count(3, true), 55);
        assert_eq!(cutout_sa_cell_count(5, true), 121);
    }

    #[test]
    fn c34_cutout_decode_and_3d_ranges_roundtrip() {
        let np = 31_usize;
        let slots = 4_usize;
        for local in 0..(np + 6 * slots) {
            match cutout_decode_local_cell(local, np, slots).unwrap() {
                CutoutLocalCell::Pin(p) => assert_eq!(p, local),
                CutoutLocalCell::Rim { flat, slot } => {
                    assert_eq!(cutout_local_rim_index(np, flat, slot, slots), Some(local));
                }
            }
        }
        assert_eq!(cutout_decode_local_cell(np + 6 * slots, np, slots), None);

        let indptr = [0_usize, 1, 56, 387, 393];
        let n2d = 393;
        assert!(validate_node_indptr(n2d, 4, &indptr));
        assert!(validate_cutout_pin_counts(
            4,
            n2d,
            &indptr,
            &[0, 31, 271, 0]
        ));
        assert!(!validate_cutout_pin_counts(
            4,
            n2d,
            &indptr,
            &[2, 31, 271, 0]
        ));
        assert_eq!(cutout_sa_3d_range(2, 1, 4, n2d, &indptr), Some((787, 842)));
        let c3 = cutout_3d_cell_index(2, n2d, 70).unwrap();
        assert_eq!(cutout_3d_cell_decode(c3, n2d), (2, 70));
    }

    #[test]
    fn c35_flat_overlay_merges_mismatched_edges_exactly() {
        let total = 1_000_000_u64;
        // 1 homogenized background flat vs 4 SCP rim segments.
        let ta = [0_u64, total];
        let tb = [0_u64, 210_000, 500_000, 790_000, total];
        assert!(validate_flat_ticks(&ta, total));
        assert!(validate_flat_ticks(&tb, total));

        let mut oa = [0_usize; 5];
        let mut ob = [0_usize; 5];
        let mut olo = [0_u64; 5];
        let mut ohi = [0_u64; 5];
        let m =
            overlay_flat_intervals(&ta, &tb, total, &mut oa, &mut ob, &mut olo, &mut ohi).unwrap();
        assert_eq!(m, 4);
        assert_eq!(&oa[..m], &[0, 0, 0, 0]);
        assert_eq!(&ob[..m], &[0, 1, 2, 3]);
        assert_eq!(&ohi[..m], &[210_000, 500_000, 790_000, total]);

        // 10 MOX rim segments vs 4 SCP rim segments sharing exact midpoint 500_000.
        let tc = [
            0_u64, 80_000, 190_000, 290_000, 395_000, 500_000, 605_000, 710_000, 810_000, 920_000,
            total,
        ];
        assert!(validate_flat_ticks(&tc, total));
        let mut oa2 = [0_usize; 14];
        let mut ob2 = [0_usize; 14];
        let mut olo2 = [0_u64; 14];
        let mut ohi2 = [0_u64; 14];
        let m2 = overlay_flat_intervals(&tb, &tc, total, &mut oa2, &mut ob2, &mut olo2, &mut ohi2)
            .unwrap();
        assert_eq!(m2, 12);
        let sum: u64 = (0..m2).map(|k| ohi2[k] - olo2[k]).sum();
        assert_eq!(sum, total);
        for k in 0..(m2 - 1) {
            assert_eq!(ohi2[k], olo2[k + 1]);
        }
        assert!(!validate_flat_ticks(&[0, 50, 50, 100], 100));
    }
}
