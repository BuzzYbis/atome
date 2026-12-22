// SPDX-License-Identifier: MIT

//! Creusot-verified batched GPU buffer layout `[group][cell][comp][replica]` (Milestone 8c,
//! `C21`, proved ahead of M8b/M8c).
//!
//! Multigroup flux vectors of `B` simultaneous core replicas (`B = 1` for the M8b single-core
//! solver, `B <= 64` for the M8c warp-batched ensembles) are stored replica-fastest, so the `B`
//! lanes of a warp load adjacent words. `C21` proves:
//! 1. [`batch_total`] returns the exact element count `G * N * K * B` or `None` (zero
//!    dimension, `B > 64`, or `usize` overflow);
//! 2. [`batch_offset`] returns `((g * N + c) * K + k) * B + r`, strictly below the total, for
//!    every in-range coordinate, so no address computation can overflow or leave the buffer;
//! 3. [`batch_decode`] inverts it (mixed-radix bijection between coordinates and offsets);
//! 4. the lane-batched PCG's batch arrays (M8c Phase 2): [`lane_slot`] and [`table_slot`] stay
//!    below their array sizes for at most [`MAX_BATCH`] lanes, and [`lane_mask`] has one `0`/`1`
//!    flag per lane, `1` exactly for the active lanes.

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Largest supported replica batch width (two warps of 32 lanes).
pub const MAX_BATCH: usize = 64;

// - functions section                                                                - //

/// Proves the mixed-radix step bound `x * y_n + y < x_n * y_n` for `0 <= x < x_n`, `0 <= y < y_n`.
#[logic]
#[requires(0 <= x && x < x_n && 0 <= y && y < y_n)]
#[ensures(x * y_n + y < x_n * y_n)]
#[ensures(0 <= x * y_n + y)]
pub fn radix_step_bound(x: Int, x_n: Int, y: Int, y_n: Int) {}

/// Proves `x <= x * y` for `x >= 0` and `y >= 1` (a product never shrinks below a factor).
#[logic]
#[requires(0 <= x && 1 <= y)]
#[ensures(x <= x * y)]
pub fn mul_ge_factor(x: Int, y: Int) {}

/// Exact element count `n_groups * n_cells * n_comp * batch`, or `None` when a dimension is
/// zero, `batch > MAX_BATCH`, or the product overflows `usize`.
#[ensures(match result {
    Some(t) => n_groups@ > 0 && n_cells@ > 0 && n_comp@ > 0 && batch@ > 0
        && batch@ <= MAX_BATCH@
        && t@ == n_groups@ * n_cells@ * n_comp@ * batch@,
    None => n_groups@ == 0 || n_cells@ == 0 || n_comp@ == 0 || batch@ == 0
        || batch@ > MAX_BATCH@
        || n_groups@ * n_cells@ * n_comp@ * batch@ > usize::MAX@,
})]
#[must_use]
pub fn batch_total(
    n_groups: usize,
    n_cells: usize,
    n_comp: usize,
    batch: usize,
) -> Option<usize> {
    if n_groups == 0 || n_cells == 0 || n_comp == 0 || batch == 0 || batch > MAX_BATCH {
        return None;
    }
    let gc = n_groups.checked_mul(n_cells)?;
    let gck = gc.checked_mul(n_comp)?;
    gck.checked_mul(batch)
}

/// Offset `((g * n_cells + c) * n_comp + k) * batch + r` of an in-range coordinate, or `None`
/// when a coordinate is out of range or the layout itself is invalid (see [`batch_total`]).
#[ensures(match result {
    Some(v) => g@ < n_groups@ && c@ < n_cells@ && k@ < n_comp@ && r@ < batch@
        && batch@ <= MAX_BATCH@
        && v@ == ((g@ * n_cells@ + c@) * n_comp@ + k@) * batch@ + r@
        && v@ < n_groups@ * n_cells@ * n_comp@ * batch@,
    None => g@ >= n_groups@ || c@ >= n_cells@ || k@ >= n_comp@ || r@ >= batch@
        || batch@ > MAX_BATCH@
        || n_groups@ * n_cells@ * n_comp@ * batch@ > usize::MAX@,
})]
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "four extents and four coordinates of one layout"
)]
pub fn batch_offset(
    n_groups: usize,
    n_cells: usize,
    n_comp: usize,
    batch: usize,
    g: usize,
    c: usize,
    k: usize,
    r: usize,
) -> Option<usize> {
    let _total = batch_total(n_groups, n_cells, n_comp, batch)?;
    if g >= n_groups || c >= n_cells || k >= n_comp || r >= batch {
        return None;
    }
    let _ = snapshot! { mul_ge_factor(n_groups@ * n_cells@, n_comp@) };
    let _ = snapshot! { mul_ge_factor(n_groups@ * n_cells@ * n_comp@, batch@) };
    let _ = snapshot! { mul_ge_factor(g@, n_cells@) };
    let _ = snapshot! { radix_step_bound(g@, n_groups@, c@, n_cells@) };
    let _ = snapshot! { radix_step_bound(g@ * n_cells@ + c@, n_groups@ * n_cells@, k@, n_comp@) };
    let _ = snapshot! {
        radix_step_bound(
            (g@ * n_cells@ + c@) * n_comp@ + k@,
            n_groups@ * n_cells@ * n_comp@,
            r@,
            batch@,
        )
    };
    let col = g * n_cells + c;
    let lane_row = col * n_comp + k;
    Some(lane_row * batch + r)
}

/// Inverse of [`batch_offset`]: the coordinate `(g, c, k, r)` of offset `idx`.
#[requires(n_cells@ > 0 && n_comp@ > 0 && batch@ > 0)]
#[ensures(result.1@ < n_cells@ && result.2@ < n_comp@ && result.3@ < batch@)]
#[ensures(((result.0@ * n_cells@ + result.1@) * n_comp@ + result.2@) * batch@ + result.3@ == idx@)]
#[must_use]
pub fn batch_decode(
    idx: usize,
    n_cells: usize,
    n_comp: usize,
    batch: usize,
) -> (usize, usize, usize, usize) {
    let r = idx % batch;
    let lane_row = idx / batch;
    let k = lane_row % n_comp;
    let col = lane_row / n_comp;
    let c = col % n_cells;
    let g = col / n_cells;
    (g, c, k, r)
}

/// Slot `lane * width + slot` of a lane-major `[lane][width]` batch array (the lane-batched PCG's
/// scalars and block partials), or `None` when `lane >= lanes`, `slot >= width`,
/// `lanes > MAX_BATCH` or `lanes * width` overflows `usize`.
#[ensures(match result {
    Some(v) => lane@ < lanes@ && slot@ < width@ && lanes@ <= MAX_BATCH@
        && v@ == lane@ * width@ + slot@ && v@ < lanes@ * width@,
    None => lanes@ > MAX_BATCH@ || lane@ >= lanes@ || slot@ >= width@
        || lanes@ * width@ > usize::MAX@,
})]
#[must_use]
pub fn lane_slot(lanes: usize, width: usize, lane: usize, slot: usize) -> Option<usize> {
    if lanes > MAX_BATCH || lane >= lanes || slot >= width {
        return None;
    }
    let _total = lanes.checked_mul(width)?;
    let _ = snapshot! { radix_step_bound(lane@, lanes@, slot@, width@) };
    Some(lane * width + slot)
}

/// Slot `table * lanes + lane` of a table-major `[table][lane]` pointer table (one table per
/// lane-batched vector), or `None` when `table >= tables`, `lane >= lanes`, `lanes > MAX_BATCH`
/// or `tables * lanes` overflows `usize`.
#[ensures(match result {
    Some(v) => table@ < tables@ && lane@ < lanes@ && lanes@ <= MAX_BATCH@
        && v@ == table@ * lanes@ + lane@ && v@ < tables@ * lanes@,
    None => lanes@ > MAX_BATCH@ || table@ >= tables@ || lane@ >= lanes@
        || tables@ * lanes@ > usize::MAX@,
})]
#[must_use]
pub fn table_slot(
    tables: usize,
    lanes: usize,
    table: usize,
    lane: usize,
) -> Option<usize> {
    if lanes > MAX_BATCH || table >= tables || lane >= lanes {
        return None;
    }
    let _total = tables.checked_mul(lanes)?;
    let _ = snapshot! { radix_step_bound(table@, tables@, lane@, lanes@) };
    Some(table * lanes + lane)
}

/// The device lane mask of `active`: one entry per lane, `1` for an active lane and `0`
/// otherwise, so a lane-batched launch over `active.len()` lanes reads only `0`/`1` flags within
/// the array; `None` above [`MAX_BATCH`] lanes.
#[ensures(match result {
    Some(m) => active@.len() <= MAX_BATCH@ && m@.len() == active@.len()
        && forall<i: Int> 0 <= i && i < m@.len() ==>
            (m@[i]@ == 0 || m@[i]@ == 1) && (m@[i]@ == 1) == active@[i],
    None => active@.len() > MAX_BATCH@,
})]
#[must_use]
pub fn lane_mask(active: &[bool]) -> Option<Vec<i32>> {
    if active.len() > MAX_BATCH {
        return None;
    }
    let mut out: Vec<i32> = Vec::new();
    let mut i: usize = 0;
    #[invariant(i@ <= active@.len())]
    #[invariant(out@.len() == i@)]
    #[invariant(forall<j: Int> 0 <= j && j < i@ ==>
        (out@[j]@ == 0 || out@[j]@ == 1) && (out@[j]@ == 1) == active@[j])]
    #[variant(active@.len() - i@)]
    while i < active.len() {
        if active[i] {
            out.push(1);
        } else {
            out.push(0);
        }
        i += 1;
    }
    Some(out)
}

// - constants section                                                                - //

/// Number of per-lane vector/scatter pointer tables in [`batched_vec_slot_min_len`] (`C36`).
pub const VEC_TABLE_SLOTS: usize = 14;
/// Number of per-lane group-matrix pointer tables in [`batched_mat_slot_min_len`] (`C36`).
pub const MAT_TABLE_SLOTS: usize = 2;
/// Register-tile lane width used by the shared-base `CompactSp3` CUDA kernels (`C47`).
pub const SHARED_BASE_TILE_LANES: usize = 4;

// - functions section                                                                - //

/// Minimum required device buffer element count for slot `slot` of the lane-batched vector
/// pointer table (`C36`, `atome-cuda/src/sp3_gpu/resident/batched.rs`), or `None` if `slot` is
/// invalid or the extent overflows `usize`.
///
/// Slot layout:
/// - `0..6` (`T_P`, `T_AP`, `T_X`, `T_R`, `T_Z`, `T_B`): `2 * n_cells`
/// - `6..8` (`T_RHS`, `T_XALL`): `2 * n_cells * n_groups`
/// - `8` (`T_PHI0`): `n_cells * n_groups`
/// - `9..11` (`T_VOL`, `T_MATID`): `n_cells`
/// - `11..14` (`T_INDPTR`, `T_OTHER`, `T_MATVALS`): `1` (scatter table length checked separately)
#[ensures(match result {
    Some(need) => slot@ < VEC_TABLE_SLOTS@ && n_cells@ > 0 && n_groups@ > 0
        && (slot@ < 6 ==> need@ == 2 * n_cells@)
        && (slot@ == 6 || slot@ == 7 ==> need@ == 2 * n_cells@ * n_groups@)
        && (slot@ == 8 ==> need@ == n_cells@ * n_groups@)
        && (slot@ == 9 || slot@ == 10 ==> need@ == n_cells@)
        && (slot@ >= 11 ==> need@ == 1),
    None => slot@ >= VEC_TABLE_SLOTS@ || n_cells@ == 0 || n_groups@ == 0
        || (slot@ < 6 && 2 * n_cells@ > usize::MAX@)
        || ((slot@ == 6 || slot@ == 7) && 2 * n_cells@ * n_groups@ > usize::MAX@)
        || (slot@ == 8 && n_cells@ * n_groups@ > usize::MAX@),
})]
#[must_use]
pub fn batched_vec_slot_min_len(
    slot: usize,
    n_cells: usize,
    n_groups: usize,
) -> Option<usize> {
    if slot >= VEC_TABLE_SLOTS || n_cells == 0 || n_groups == 0 {
        return None;
    }
    if slot < 6 {
        n_cells.checked_mul(2)
    } else if slot < 8 {
        let _ = snapshot! { mul_ge_factor(2 * n_cells@, n_groups@) };
        let ndof = n_cells.checked_mul(2)?;
        ndof.checked_mul(n_groups)
    } else if slot == 8 {
        n_cells.checked_mul(n_groups)
    } else if slot < 11 {
        Some(n_cells)
    } else {
        Some(1)
    }
}

/// Minimum required device buffer element count for slot `slot` of the lane-batched matrix
/// pointer table (`C36`: slot `0` = `2x2` BSR values `4 * nnz_blocks`, slot `1` = `f32` diagonal
/// inverse `4 * n_cells`), or `None` on invalid slot, zero extent, or `usize` overflow.
#[ensures(match result {
    Some(need) => slot@ < MAT_TABLE_SLOTS@ && n_cells@ > 0 && nnz_blocks@ > 0
        && (slot@ == 0 ==> need@ == 4 * nnz_blocks@)
        && (slot@ == 1 ==> need@ == 4 * n_cells@),
    None => slot@ >= MAT_TABLE_SLOTS@ || n_cells@ == 0 || nnz_blocks@ == 0
        || (slot@ == 0 && 4 * nnz_blocks@ > usize::MAX@)
        || (slot@ == 1 && 4 * n_cells@ > usize::MAX@),
})]
#[must_use]
pub fn batched_mat_slot_min_len(
    slot: usize,
    n_cells: usize,
    nnz_blocks: usize,
) -> Option<usize> {
    if slot >= MAT_TABLE_SLOTS || n_cells == 0 || nnz_blocks == 0 {
        return None;
    }
    if slot == 0 {
        nnz_blocks.checked_mul(4)
    } else {
        n_cells.checked_mul(4)
    }
}

/// Number of `K = 4` register tiles covering `n_lanes` (`1..=MAX_BATCH`), or `None` outside
/// range (`C47`).
#[ensures(match result {
    Some(t) => 1 <= n_lanes@ && n_lanes@ <= MAX_BATCH@
        && t@ >= 1 && t@ * 4 >= n_lanes@ && (t@ - 1) * 4 < n_lanes@,
    None => n_lanes@ == 0 || n_lanes@ > MAX_BATCH@,
})]
#[must_use]
pub fn shared_base_tile_count(n_lanes: usize) -> Option<usize> {
    if n_lanes == 0 || n_lanes > MAX_BATCH {
        return None;
    }
    Some((n_lanes + 3) / SHARED_BASE_TILE_LANES)
}

/// Base lane index and active lane count `(tile_base, tile_len)` for tile `tile` of a `K = 4`
/// shared-base launch over `n_lanes` (`C47`).
#[ensures(match result {
    Some((base, len)) => 1 <= n_lanes@ && n_lanes@ <= MAX_BATCH@
        && tile@ < (n_lanes@ + 3) / 4
        && base@ == tile@ * 4
        && base@ < n_lanes@
        && 1 <= len@ && len@ <= 4
        && base@ + len@ <= n_lanes@,
    None => n_lanes@ == 0 || n_lanes@ > MAX_BATCH@ || tile@ >= (n_lanes@ + 3) / 4,
})]
#[must_use]
pub fn shared_base_tile_bounds(n_lanes: usize, tile: usize) -> Option<(usize, usize)> {
    let t = shared_base_tile_count(n_lanes)?;
    if tile >= t {
        return None;
    }
    let base = tile * SHARED_BASE_TILE_LANES;
    let rem = n_lanes - base;
    let len = if rem < SHARED_BASE_TILE_LANES {
        rem
    } else {
        SHARED_BASE_TILE_LANES
    };
    Some((base, len))
}

/// Proves every `lane in 0..n_lanes` maps bijectively to `(lane / 4, lane % 4)` inside its
/// `K = 4` shared-base register tile (`C47`).
#[logic]
#[requires(1 <= n_lanes && n_lanes <= MAX_BATCH@ && 0 <= lane && lane < n_lanes)]
#[ensures(lane / 4 < (n_lanes + 3) / 4)]
#[ensures(0 <= lane % 4 && lane % 4 < 4)]
#[ensures((lane / 4) * 4 + (lane % 4) == lane)]
pub fn shared_base_tile_partition_bijection(n_lanes: Int, lane: Int) {}

/// Predicate: valid sparse shared-base perturbation overlay map (`<= 25%` perturbed cells,
/// monotone non-negative CSR pointers, matching per-row off-diagonal counts) (`C47`).
#[logic(open)]
pub fn is_valid_shared_base_pert_map(
    n_cells: Int,
    off_ptr: Seq<i32>,
    pert_slot: Seq<i32>,
    pert_off_ptr: Seq<i32>,
    n_pert: Int,
) -> bool {
    pearlite! {
        n_cells > 0
            && n_pert * 4 <= n_cells
            && off_ptr.len() == n_cells + 1
            && pert_slot.len() == n_cells
            && pert_off_ptr.len() == n_pert + 1
            && off_ptr[0]@ >= 0
            && pert_off_ptr[0]@ == 0
            && (forall<c: Int> 0 <= c && c < n_cells ==>
                0 <= off_ptr[c]@ && off_ptr[c]@ <= off_ptr[c + 1]@)
            && (forall<s: Int> 0 <= s && s < n_pert ==>
                0 <= pert_off_ptr[s]@ && pert_off_ptr[s]@ <= pert_off_ptr[s + 1]@)
            && (forall<c: Int> 0 <= c && c < n_cells ==>
                pert_slot[c]@ == -1
                    || (0 <= pert_slot[c]@
                        && pert_slot[c]@ < n_pert
                        && pert_off_ptr[pert_slot[c]@ + 1]@ - pert_off_ptr[pert_slot[c]@]@
                            == off_ptr[c + 1]@ - off_ptr[c]@))
    }
}

/// Validates a shared-base perturbation overlay map (`C47`).
#[ensures(result == is_valid_shared_base_pert_map(n_cells@, off_ptr@, pert_slot@, pert_off_ptr@, n_pert@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "Creusot Coma proof session requires direct range-checked i32-to-usize casts"
)]
pub fn validate_shared_base_pert_map(
    n_cells: usize,
    off_ptr: &[i32],
    pert_slot: &[i32],
    pert_off_ptr: &[i32],
    n_pert: usize,
) -> bool {
    if n_cells == 0 || n_pert > n_cells / 4 {
        return false;
    }
    let Some(off_last) = off_ptr.len().checked_sub(1) else {
        return false;
    };
    let Some(pert_last) = pert_off_ptr.len().checked_sub(1) else {
        return false;
    };
    if off_last != n_cells || pert_slot.len() != n_cells || pert_last != n_pert {
        return false;
    }
    if off_ptr[0] < 0 || pert_off_ptr[0] != 0 {
        return false;
    }
    let mut c: usize = 0;
    #[invariant(c@ <= n_cells@)]
    #[invariant(forall<k: Int> 0 <= k && k < c@ ==>
        0 <= off_ptr@[k]@ && off_ptr@[k]@ <= off_ptr@[k + 1]@)]
    #[variant(n_cells@ - c@)]
    while c < n_cells {
        if off_ptr[c] < 0 || off_ptr[c] > off_ptr[c + 1] {
            return false;
        }
        c += 1;
    }
    let mut s: usize = 0;
    #[invariant(s@ <= n_pert@)]
    #[invariant(forall<k: Int> 0 <= k && k < s@ ==>
        0 <= pert_off_ptr@[k]@ && pert_off_ptr@[k]@ <= pert_off_ptr@[k + 1]@)]
    #[variant(n_pert@ - s@)]
    while s < n_pert {
        if pert_off_ptr[s] < 0 || pert_off_ptr[s] > pert_off_ptr[s + 1] {
            return false;
        }
        s += 1;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n_cells@)]
    #[invariant(forall<k: Int> 0 <= k && k < i@ ==>
        pert_slot@[k]@ == -1
            || (0 <= pert_slot@[k]@
                && pert_slot@[k]@ < n_pert@
                && pert_off_ptr@[pert_slot@[k]@ + 1]@ - pert_off_ptr@[pert_slot@[k]@]@
                    == off_ptr@[k + 1]@ - off_ptr@[k]@))]
    #[variant(n_cells@ - i@)]
    while i < n_cells {
        let slot = pert_slot[i];
        if slot != -1 {
            if slot < 0 {
                return false;
            }
            let su = slot as usize;
            if su >= n_pert {
                return false;
            }
            let w_pert = pert_off_ptr[su + 1] - pert_off_ptr[su];
            let w_base = off_ptr[i + 1] - off_ptr[i];
            if w_pert != w_base {
                return false;
            }
        }
        i += 1;
    }
    true
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn batched_layout_round_trips_and_rejects_bad_shapes() {
        let (ng, nc, nk, b) = (3_usize, 5_usize, 2_usize, 4_usize);
        assert_eq!(batch_total(ng, nc, nk, b), Some(120));
        let mut expect = 0_usize;
        for g in 0..ng {
            for c in 0..nc {
                for k in 0..nk {
                    for r in 0..b {
                        assert_eq!(batch_offset(ng, nc, nk, b, g, c, k, r), Some(expect));
                        assert_eq!(batch_decode(expect, nc, nk, b), (g, c, k, r));
                        expect += 1;
                    }
                }
            }
        }
        assert_eq!(batch_offset(ng, nc, nk, b, ng, 0, 0, 0), None);
        assert_eq!(batch_offset(ng, nc, nk, b, 0, 0, 0, b), None);
        assert_eq!(batch_total(1, 1, 1, MAX_BATCH + 1), None);
        assert_eq!(batch_total(0, 1, 1, 1), None);
        assert_eq!(batch_total(usize::MAX, 2, 1, 1), None);
        assert_eq!(batch_offset(usize::MAX, 2, 1, 1, 0, 0, 0, 0), None);
        // 33 groups x 220,560 Tri(1) cells x 2 SP3 moments x 64 replicas fits easily.
        assert_eq!(batch_total(33, 220_560, 2, 64), Some(33 * 220_560 * 2 * 64));
    }

    #[test]
    fn lane_batched_slots_and_masks_stay_in_range() {
        // Lane-batched PCG arrays: scalars [lane][8], pointer tables [table][lane], lane mask.
        assert_eq!(lane_slot(4, 8, 3, 7), Some(31));
        assert_eq!(lane_slot(4, 8, 4, 0), None);
        assert_eq!(lane_slot(4, 8, 0, 8), None);
        assert_eq!(lane_slot(MAX_BATCH + 1, 8, 0, 0), None);
        assert_eq!(lane_slot(2, usize::MAX, 1, 0), None);
        assert_eq!(table_slot(5, 6, 4, 5), Some(29));
        assert_eq!(table_slot(5, 6, 5, 0), None);
        assert_eq!(lane_mask(&[true, false, true]), Some(std::vec![1, 0, 1]));
        assert_eq!(lane_mask(&[false; MAX_BATCH + 1]), None);
    }

    #[test]
    fn c36_batched_slot_extents_match_kernel_bounds() {
        let (nc, ng, nnz) = (1_000_usize, 33_usize, 5_800_usize);
        for s in 0..6 {
            assert_eq!(batched_vec_slot_min_len(s, nc, ng), Some(2 * nc));
        }
        assert_eq!(batched_vec_slot_min_len(6, nc, ng), Some(2 * nc * ng));
        assert_eq!(batched_vec_slot_min_len(7, nc, ng), Some(2 * nc * ng));
        assert_eq!(batched_vec_slot_min_len(8, nc, ng), Some(nc * ng));
        assert_eq!(batched_vec_slot_min_len(9, nc, ng), Some(nc));
        assert_eq!(batched_vec_slot_min_len(10, nc, ng), Some(nc));
        for s in 11..VEC_TABLE_SLOTS {
            assert_eq!(batched_vec_slot_min_len(s, nc, ng), Some(1));
        }
        assert_eq!(batched_vec_slot_min_len(VEC_TABLE_SLOTS, nc, ng), None);
        assert_eq!(batched_vec_slot_min_len(0, 0, ng), None);
        assert_eq!(batched_vec_slot_min_len(6, usize::MAX, 2), None);
        assert_eq!(batched_mat_slot_min_len(0, nc, nnz), Some(4 * nnz));
        assert_eq!(batched_mat_slot_min_len(1, nc, nnz), Some(4 * nc));
        assert_eq!(batched_mat_slot_min_len(MAT_TABLE_SLOTS, nc, nnz), None);
        assert_eq!(batched_mat_slot_min_len(0, nc, 0), None);
    }

    #[test]
    fn c47_shared_base_tiles_and_pert_map() {
        assert_eq!(shared_base_tile_count(0), None);
        assert_eq!(shared_base_tile_count(MAX_BATCH + 1), None);
        for n in 1..=MAX_BATCH {
            let t = shared_base_tile_count(n).unwrap();
            assert_eq!(t, n.div_ceil(4));
            let mut covered = 0_usize;
            for tile in 0..t {
                let (base, len) = shared_base_tile_bounds(n, tile).unwrap();
                assert_eq!(base, covered);
                assert!((1..=4).contains(&len));
                covered += len;
            }
            assert_eq!(covered, n);
            assert_eq!(shared_base_tile_bounds(n, t), None);
        }

        let off_ptr = [0_i32, 2, 5, 7, 10, 12, 15, 17, 20];
        let pert_slot = [-1_i32, 0, -1, -1, -1, 1, -1, -1];
        let pert_off_ptr = [0_i32, 3, 6];
        assert!(validate_shared_base_pert_map(
            8,
            &off_ptr,
            &pert_slot,
            &pert_off_ptr,
            2
        ));
        // > 25% perturbed rejected (3 * 4 > 8)
        assert!(!validate_shared_base_pert_map(
            8,
            &off_ptr,
            &pert_slot,
            &[0, 3, 6, 9],
            3
        ));
        // Bad slot rejected
        let mut bad_slot = pert_slot;
        bad_slot[1] = 2;
        assert!(!validate_shared_base_pert_map(
            8,
            &off_ptr,
            &bad_slot,
            &pert_off_ptr,
            2
        ));
        // Mismatched off-diagonal width rejected
        assert!(!validate_shared_base_pert_map(
            8,
            &off_ptr,
            &pert_slot,
            &[0, 2, 5],
            2
        ));
    }
}
