// SPDX-License-Identifier: MIT

//! Creusot-verified subchannel flat-SoA indexing, `i32` CSR graph bounds, GPU grid launch math,
//! and Cheng–Todreas wire-wrap mixing closure (`C29`, Milestone 8a/8b).
//!
//! Covers:
//! 1. Flat 3D subchannel `SoA` indexing `(sa, sc, iz) <-> (sa * n_sub + sc) * n_axial + iz`;
//! 2. Flat 4D pin-shell `SoA` indexing `(sa, pin, iz, shell) <-> ...`;
//! 3. Signed `i32` subchannel-to-subchannel CSR adjacency validation (no self-loops, in-bounds);
//! 4. Signed `i32` pin-to-subchannel / subchannel-to-pin CSR map validation;
//! 5. Checked 1D CUDA launch grid calculation [`cuda_grid_dim_1d`];
//! 6. Cheng–Todreas (1986) / `DASSH` wire-wrap mixing & conduction parameters [`ct_wire_mixing_f64`].

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::closures::{
    ct_mix_cm_lam_f64, ct_mix_cm_turb_f64, ct_mix_cs_lam_f64, ct_mix_cs_turb_f64,
    ct_mix_kappa_f64, ct_regime_bounds_f64,
};
#[cfg(not(creusot))]
use crate::units::SolverErr;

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

/// Exact element count `n_sa * n_sub * n_axial`, or `None` on zero extent or `usize` overflow.
#[ensures(match result {
    Some(t) => n_sa@ > 0 && n_sub@ > 0 && n_axial@ > 0
        && t@ == n_sa@ * n_sub@ * n_axial@,
    None => n_sa@ == 0 || n_sub@ == 0 || n_axial@ == 0
        || n_sa@ * n_sub@ * n_axial@ > usize::MAX@,
})]
#[must_use]
pub fn subchannel_soa_len(n_sa: usize, n_sub: usize, n_axial: usize) -> Option<usize> {
    if n_sa == 0 || n_sub == 0 || n_axial == 0 {
        return None;
    }
    let ss = n_sa.checked_mul(n_sub)?;
    ss.checked_mul(n_axial)
}

/// Flat subchannel `SoA` offset `(sa * n_sub + sc) * n_axial + iz`, proven strictly below total.
#[ensures(match result {
    Some(v) => sa@ < n_sa@ && sc@ < n_sub@ && iz@ < n_axial@
        && v@ == (sa@ * n_sub@ + sc@) * n_axial@ + iz@
        && v@ < n_sa@ * n_sub@ * n_axial@,
    None => sa@ >= n_sa@ || sc@ >= n_sub@ || iz@ >= n_axial@
        || n_sa@ * n_sub@ * n_axial@ > usize::MAX@,
})]
#[must_use]
pub fn subchannel_soa_offset(
    n_sa: usize,
    n_sub: usize,
    n_axial: usize,
    sa: usize,
    sc: usize,
    iz: usize,
) -> Option<usize> {
    let _total = subchannel_soa_len(n_sa, n_sub, n_axial)?;
    if sa >= n_sa || sc >= n_sub || iz >= n_axial {
        return None;
    }
    let _ = snapshot! { mul_ge_factor(n_sa@ * n_sub@, n_axial@) };
    let _ = snapshot! { mul_ge_factor(sa@, n_sub@) };
    let _ = snapshot! { radix_step_bound(sa@, n_sa@, sc@, n_sub@) };
    let _ =
        snapshot! { radix_step_bound(sa@ * n_sub@ + sc@, n_sa@ * n_sub@, iz@, n_axial@) };
    Some((sa * n_sub + sc) * n_axial + iz)
}

/// Exact inverse of [`subchannel_soa_offset`]: `(sa, sc, iz)` from flat subchannel offset `idx`.
#[requires(n_sub@ > 0 && n_axial@ > 0)]
#[ensures(result.1@ < n_sub@ && result.2@ < n_axial@)]
#[ensures((result.0@ * n_sub@ + result.1@) * n_axial@ + result.2@ == idx@)]
#[must_use]
pub fn subchannel_soa_decode(
    idx: usize,
    n_sub: usize,
    n_axial: usize,
) -> (usize, usize, usize) {
    let iz = idx % n_axial;
    let row = idx / n_axial;
    let sc = row % n_sub;
    let sa = row / n_sub;
    (sa, sc, iz)
}

/// Exact element count `n_sa * n_pin * n_axial * n_shell`, or `None` on zero extent or overflow.
#[ensures(match result {
    Some(t) => n_sa@ > 0 && n_pin@ > 0 && n_axial@ > 0 && n_shell@ > 0
        && t@ == n_sa@ * n_pin@ * n_axial@ * n_shell@,
    None => n_sa@ == 0 || n_pin@ == 0 || n_axial@ == 0 || n_shell@ == 0
        || n_sa@ * n_pin@ * n_axial@ * n_shell@ > usize::MAX@,
})]
#[must_use]
pub fn pin_shell_soa_len(
    n_sa: usize,
    n_pin: usize,
    n_axial: usize,
    n_shell: usize,
) -> Option<usize> {
    if n_sa == 0 || n_pin == 0 || n_axial == 0 || n_shell == 0 {
        return None;
    }
    let sp = n_sa.checked_mul(n_pin)?;
    let spa = sp.checked_mul(n_axial)?;
    spa.checked_mul(n_shell)
}

/// Flat pin-shell `SoA` offset `((sa * n_pin + pin) * n_axial + iz) * n_shell + shell`.
#[ensures(match result {
    Some(v) => sa@ < n_sa@ && pin@ < n_pin@ && iz@ < n_axial@ && shell@ < n_shell@
        && v@ == ((sa@ * n_pin@ + pin@) * n_axial@ + iz@) * n_shell@ + shell@
        && v@ < n_sa@ * n_pin@ * n_axial@ * n_shell@,
    None => sa@ >= n_sa@ || pin@ >= n_pin@ || iz@ >= n_axial@ || shell@ >= n_shell@
        || n_sa@ * n_pin@ * n_axial@ * n_shell@ > usize::MAX@,
})]
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "four extents and four coordinates of one pin-shell SoA tensor"
)]
pub fn pin_shell_soa_offset(
    n_sa: usize,
    n_pin: usize,
    n_axial: usize,
    n_shell: usize,
    sa: usize,
    pin: usize,
    iz: usize,
    shell: usize,
) -> Option<usize> {
    let _total = pin_shell_soa_len(n_sa, n_pin, n_axial, n_shell)?;
    if sa >= n_sa || pin >= n_pin || iz >= n_axial || shell >= n_shell {
        return None;
    }
    let _ = snapshot! { mul_ge_factor(n_sa@ * n_pin@, n_axial@) };
    let _ = snapshot! { mul_ge_factor(n_sa@ * n_pin@ * n_axial@, n_shell@) };
    let _ = snapshot! { mul_ge_factor(sa@, n_pin@) };
    let _ = snapshot! { radix_step_bound(sa@, n_sa@, pin@, n_pin@) };
    let _ = snapshot! { radix_step_bound(sa@ * n_pin@ + pin@, n_sa@ * n_pin@, iz@, n_axial@) };
    let _ = snapshot! {
        radix_step_bound(
            (sa@ * n_pin@ + pin@) * n_axial@ + iz@,
            n_sa@ * n_pin@ * n_axial@,
            shell@,
            n_shell@,
        )
    };
    let sp = sa * n_pin + pin;
    let spa = sp * n_axial + iz;
    Some(spa * n_shell + shell)
}

/// Exact inverse of [`pin_shell_soa_offset`]: `(sa, pin, iz, shell)`.
#[requires(n_pin@ > 0 && n_axial@ > 0 && n_shell@ > 0)]
#[ensures(result.1@ < n_pin@ && result.2@ < n_axial@ && result.3@ < n_shell@)]
#[ensures(((result.0@ * n_pin@ + result.1@) * n_axial@ + result.2@) * n_shell@ + result.3@ == idx@)]
#[must_use]
pub fn pin_shell_soa_decode(
    idx: usize,
    n_pin: usize,
    n_axial: usize,
    n_shell: usize,
) -> (usize, usize, usize, usize) {
    let shell = idx % n_shell;
    let spa = idx / n_shell;
    let iz = spa % n_axial;
    let sp = spa / n_axial;
    let pin = sp % n_pin;
    let sa = sp / n_pin;
    (sa, pin, iz, shell)
}

/// Logic predicate for one valid signed `i32` subchannel CSR row `row` (no self-loops, in-bounds).
#[logic(open)]
pub fn subchannel_row_ok(
    row: Int,
    n_sub: Int,
    row_ptr: Seq<i32>,
    col_idx: Seq<i32>,
) -> bool {
    pearlite! {
        forall<k: Int> row_ptr[row]@ <= k && k < row_ptr[row + 1]@ ==>
            0 <= col_idx[k]@ && col_idx[k]@ < n_sub && col_idx[k]@ != row
    }
}

/// Logic predicate for valid signed `i32` subchannel-to-subchannel CSR adjacency without self-loops.
#[logic(open)]
pub fn subchannel_csr_valid(n_sub: Int, row_ptr: Seq<i32>, col_idx: Seq<i32>) -> bool {
    pearlite! {
        row_ptr.len() == n_sub + 1
            && row_ptr[0]@ == 0
            && row_ptr[n_sub]@ == col_idx.len()
            && (forall<r: Int> 0 <= r && r < n_sub ==>
                0 <= row_ptr[r]@ && row_ptr[r]@ <= row_ptr[r + 1]@)
            && (forall<r: Int> 0 <= r && r < n_sub ==>
                subchannel_row_ok(r, n_sub, row_ptr, col_idx))
    }
}

/// Logic predicate for valid signed `i32` pin-to-subchannel (or subchannel-to-pin) CSR mapping.
#[logic(open)]
pub fn pin_sub_map_valid(
    n_rows: Int,
    n_cols: Int,
    row_ptr: Seq<i32>,
    col_idx: Seq<i32>,
) -> bool {
    pearlite! {
        row_ptr.len() == n_rows + 1
            && row_ptr[0]@ == 0
            && row_ptr[n_rows]@ == col_idx.len()
            && (forall<r: Int> 0 <= r && r < n_rows ==>
                0 <= row_ptr[r]@ && row_ptr[r]@ <= row_ptr[r + 1]@)
            && (forall<k: Int> 0 <= k && k < col_idx.len() ==>
                0 <= col_idx[k]@ && col_idx[k]@ < n_cols)
    }
}

/// Monotonicity lemma for signed `i32` CSR row pointers.
#[logic]
#[requires(row_ptr.len() == n_rows + 1)]
#[requires(forall<r: Int> 0 <= r && r < n_rows ==> row_ptr[r]@ <= row_ptr[r + 1]@)]
#[requires(0 <= a && a <= b && b <= n_rows)]
#[ensures(row_ptr[a]@ <= row_ptr[b]@)]
#[variant(b - a)]
pub fn i32_ptr_mono(n_rows: Int, row_ptr: Seq<i32>, a: Int, b: Int) {
    if a < b {
        i32_ptr_mono(n_rows, row_ptr, a + 1, b);
    }
}

/// Validates one signed `i32` subchannel CSR row `row` (helper splitting `validate_subchannel_csr_i32`).
#[requires(row@ < n_sub@ && n_sub@ <= i32::MAX@ && row@ + 1 < row_ptr@.len())]
#[requires(0 <= row_ptr@[row@]@ && row_ptr@[row@]@ <= row_ptr@[row@ + 1]@)]
#[requires(row_ptr@[row@ + 1]@ <= col_idx@.len())]
#[ensures(result == subchannel_row_ok(row@, n_sub@, row_ptr@, col_idx@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "Creusot Coma proof session requires direct i32-to-usize casts after explicit >= 0 check"
)]
fn validate_subchannel_row_i32(
    row: usize,
    n_sub: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut k = start;
    #[invariant(start@ <= k@ && k@ <= end@)]
    #[invariant(forall<m: Int> start@ <= m && m < k@ ==>
        0 <= col_idx@[m]@ && col_idx@[m]@ < n_sub@ && col_idx@[m]@ != row@)]
    #[variant(end@ - k@)]
    while k < end {
        let c = col_idx[k];
        if c < 0 || (c as usize) >= n_sub || (c as usize) == row {
            return false;
        }
        k += 1;
    }
    true
}

/// Validates signed `i32` subchannel CSR arrays (monotonic pointers, in-bounds targets, no self-loops).
#[requires(n_sub@ <= i32::MAX@)]
#[requires(n_sub@ < usize::MAX@)]
#[ensures(result == subchannel_csr_valid(n_sub@, row_ptr@, col_idx@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "Creusot Coma proof session requires direct i32-to-usize casts after explicit >= 0 check"
)]
pub fn validate_subchannel_csr_i32(
    n_sub: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    if row_ptr.len() != n_sub + 1 {
        return false;
    }
    if row_ptr[0] != 0 {
        return false;
    }
    if row_ptr[n_sub] < 0 || (row_ptr[n_sub] as usize) != col_idx.len() {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n_sub@)]
    #[invariant(forall<j: Int> 0 <= j && j < r@ ==>
        0 <= row_ptr@[j]@ && row_ptr@[j]@ <= row_ptr@[j + 1]@)]
    #[variant(n_sub@ - r@)]
    while r < n_sub {
        if row_ptr[r] < 0 || row_ptr[r] > row_ptr[r + 1] {
            return false;
        }
        r += 1;
    }
    let mut row: usize = 0;
    #[invariant(row@ <= n_sub@)]
    #[invariant(forall<j: Int> 0 <= j && j < row@ ==>
        subchannel_row_ok(j, n_sub@, row_ptr@, col_idx@))]
    #[variant(n_sub@ - row@)]
    while row < n_sub {
        let _ = snapshot! { i32_ptr_mono(n_sub@, row_ptr@, row@ + 1, n_sub@) };
        if !validate_subchannel_row_i32(row, n_sub, row_ptr, col_idx) {
            proof_assert! { !subchannel_csr_valid(n_sub@, row_ptr@, col_idx@) };
            return false;
        }
        row += 1;
    }
    true
}

/// Logic predicate: row `r` of a signed `i32` subchannel CSR has strictly ascending unique columns.
#[logic(open)]
pub fn subchannel_row_strictly_sorted(
    r: Int,
    row_ptr: Seq<i32>,
    col_idx: Seq<i32>,
) -> bool {
    pearlite! {
        forall<a: Int, b: Int>
            row_ptr[r]@ <= a && a < b && b < row_ptr[r + 1]@
            ==> col_idx[a]@ < col_idx[b]@
    }
}

/// Logic predicate: each row of a signed `i32` subchannel CSR has strictly ascending unique columns.
#[logic(open)]
pub fn subchannel_rows_strictly_sorted(
    n_sub: Int,
    row_ptr: Seq<i32>,
    col_idx: Seq<i32>,
) -> bool {
    pearlite! {
        forall<r: Int> 0 <= r && r < n_sub ==>
            subchannel_row_strictly_sorted(r, row_ptr, col_idx)
    }
}

/// Logic predicate: structural symmetry of signed `i32` subchannel cross-flow graph (`(r,c) <=> (c,r)`).
#[logic(open)]
pub fn subchannel_csr_symmetric(
    n_sub: Int,
    row_ptr: Seq<i32>,
    col_idx: Seq<i32>,
) -> bool {
    pearlite! {
        forall<r: Int, k: Int>
            0 <= r && r < n_sub && row_ptr[r]@ <= k && k < row_ptr[r + 1]@ ==>
            exists<k2: Int>
                row_ptr[col_idx[k]@]@ <= k2
                && k2 < row_ptr[col_idx[k]@ + 1]@
                && col_idx[k2]@ == r
    }
}

/// Binary-searches sorted signed `i32` CSR row `row` for `target` (`C29`).
#[requires(row@ + 1 < row_ptr@.len())]
#[requires(0 <= row_ptr@[row@]@ && row_ptr@[row@]@ <= row_ptr@[row@ + 1]@)]
#[requires(row_ptr@[row@ + 1]@ <= col_idx@.len())]
#[requires(forall<a: Int, b: Int> row_ptr@[row@]@ <= a && a < b && b < row_ptr@[row@ + 1]@ ==> col_idx@[a]@ < col_idx@[b]@)]
#[ensures(match result {
    Some(k) => row_ptr@[row@]@ <= k@ && k@ < row_ptr@[row@ + 1]@ && col_idx@[k@]@ == target@,
    None => forall<k: Int> row_ptr@[row@]@ <= k && k < row_ptr@[row@ + 1]@ ==> col_idx@[k]@ != target@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    reason = "Creusot binary-search loop requires explicit comparisons and i32-to-usize casts"
)]
pub fn find_subchannel_entry_i32(
    row_ptr: &[i32],
    col_idx: &[i32],
    row: usize,
    target: i32,
) -> Option<usize> {
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut lo = start;
    let mut hi = end;
    #[invariant(start@ <= lo@ && lo@ <= hi@ && hi@ <= end@)]
    #[invariant(forall<k: Int> start@ <= k && k < lo@ ==> col_idx@[k]@ < target@)]
    #[invariant(forall<k: Int> hi@ <= k && k < end@ ==> target@ < col_idx@[k]@)]
    #[variant(hi@ - lo@)]
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let c = col_idx[mid];
        if c == target {
            return Some(mid);
        } else if c < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// Validates a single signed `i32` row has strictly ascending columns (no duplicate neighbors).
#[requires(row@ + 1 < row_ptr@.len())]
#[requires(0 <= row_ptr@[row@]@ && row_ptr@[row@]@ <= row_ptr@[row@ + 1]@)]
#[requires(row_ptr@[row@ + 1]@ <= col_idx@.len())]
#[ensures(result == subchannel_row_strictly_sorted(row@, row_ptr@, col_idx@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "Creusot requires direct i32-to-usize casts after >= 0 precondition"
)]
fn validate_subchannel_row_sorted_i32(
    row: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    if end <= start {
        return true;
    }
    let mut k = start;
    #[invariant(start@ <= k@ && k@ < end@)]
    #[invariant(forall<a: Int, b: Int> start@ <= a && a < b && b <= k@ ==> col_idx@[a]@ < col_idx@[b]@)]
    #[variant(end@ - 1 - k@)]
    while k < end - 1 {
        if col_idx[k] >= col_idx[k + 1] {
            return false;
        }
        k += 1;
    }
    true
}

/// Validates that a valid signed `i32` subchannel CSR has strictly ascending unique neighbors
/// in every row (`C29`).
#[requires(n_sub@ <= i32::MAX@ && n_sub@ < usize::MAX@)]
#[requires(subchannel_csr_valid(n_sub@, row_ptr@, col_idx@))]
#[ensures(result == subchannel_rows_strictly_sorted(n_sub@, row_ptr@, col_idx@))]
#[must_use]
fn validate_subchannel_csr_sorted_i32(
    n_sub: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    let mut r: usize = 0;
    #[invariant(r@ <= n_sub@)]
    #[invariant(subchannel_rows_strictly_sorted(r@, row_ptr@, col_idx@))]
    #[variant(n_sub@ - r@)]
    while r < n_sub {
        let _ = snapshot! { i32_ptr_mono(n_sub@, row_ptr@, r@ + 1, n_sub@) };
        if !validate_subchannel_row_sorted_i32(r, row_ptr, col_idx) {
            proof_assert! { !subchannel_rows_strictly_sorted(n_sub@, row_ptr@, col_idx@) };
            return false;
        }
        r += 1;
    }
    true
}

/// Validates structural symmetry `(r, c) <=> (c, r)` on a sorted signed `i32` subchannel CSR (`C29`).
#[requires(n_sub@ <= i32::MAX@ && n_sub@ < usize::MAX@)]
#[requires(subchannel_csr_valid(n_sub@, row_ptr@, col_idx@))]
#[requires(subchannel_rows_strictly_sorted(n_sub@, row_ptr@, col_idx@))]
#[ensures(result == subchannel_csr_symmetric(n_sub@, row_ptr@, col_idx@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Creusot verifies 0 <= r < n_sub <= i32::MAX before i32/usize conversions"
)]
fn validate_subchannel_csr_sym_only_i32(
    n_sub: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    let mut row: usize = 0;
    #[invariant(row@ <= n_sub@)]
    #[invariant(forall<r0: Int, k0: Int>
        0 <= r0 && r0 < row@ && row_ptr@[r0]@ <= k0 && k0 < row_ptr@[r0 + 1]@ ==>
        exists<k2: Int>
            row_ptr@[col_idx@[k0]@]@ <= k2
            && k2 < row_ptr@[col_idx@[k0]@ + 1]@
            && col_idx@[k2]@ == r0)]
    #[variant(n_sub@ - row@)]
    while row < n_sub {
        let _ = snapshot! { i32_ptr_mono(n_sub@, row_ptr@, row@ + 1, n_sub@) };
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut k = start;
        #[invariant(start@ <= k@ && k@ <= end@ && end@ <= col_idx@.len())]
        #[invariant(forall<k0: Int> start@ <= k0 && k0 < k@ ==>
            exists<k2: Int>
                row_ptr@[col_idx@[k0]@]@ <= k2
                && k2 < row_ptr@[col_idx@[k0]@ + 1]@
                && col_idx@[k2]@ == row@)]
        #[variant(end@ - k@)]
        while k < end {
            proof_assert! { subchannel_row_ok(row@, n_sub@, row_ptr@, col_idx@) };
            proof_assert! { 0 <= col_idx@[k@]@ && col_idx@[k@]@ < n_sub@ };
            let col = col_idx[k] as usize;
            let _ = snapshot! { i32_ptr_mono(n_sub@, row_ptr@, col@ + 1, n_sub@) };
            proof_assert! { subchannel_row_strictly_sorted(col@, row_ptr@, col_idx@) };
            match find_subchannel_entry_i32(row_ptr, col_idx, col, row as i32) {
                None => {
                    proof_assert! {
                        0 <= row@ && row@ < n_sub@
                            && row_ptr@[row@]@ <= k@ && k@ < row_ptr@[row@ + 1]@
                            && col_idx@[k@]@ == col@
                            && !(exists<k2: Int>
                                row_ptr@[col_idx@[k@]@]@ <= k2
                                && k2 < row_ptr@[col_idx@[k@]@ + 1]@
                                && col_idx@[k2]@ == row@)
                    };
                    proof_assert! { !subchannel_csr_symmetric(n_sub@, row_ptr@, col_idx@) };
                    return false;
                }
                Some(_k2) => {
                    proof_assert! {
                        row_ptr@[col_idx@[k@]@]@ <= _k2@
                            && _k2@ < row_ptr@[col_idx@[k@]@ + 1]@
                            && col_idx@[_k2@]@ == row@
                    };
                }
            }
            k += 1;
        }
        row += 1;
    }
    true
}

/// Validates that a signed `i32` subchannel CSR graph is valid (no self-loops), has strictly
/// ascending unique neighbors per row, and is structurally symmetric (`(r, c) <=> (c, r)`) (`C29`).
#[requires(n_sub@ <= i32::MAX@)]
#[requires(n_sub@ < usize::MAX@)]
#[ensures(result == (
    subchannel_csr_valid(n_sub@, row_ptr@, col_idx@)
        && subchannel_rows_strictly_sorted(n_sub@, row_ptr@, col_idx@)
        && subchannel_csr_symmetric(n_sub@, row_ptr@, col_idx@)
))]
#[must_use]
pub fn validate_subchannel_csr_symmetric_i32(
    n_sub: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    validate_subchannel_csr_i32(n_sub, row_ptr, col_idx)
        && validate_subchannel_csr_sorted_i32(n_sub, row_ptr, col_idx)
        && validate_subchannel_csr_sym_only_i32(n_sub, row_ptr, col_idx)
}

/// Validates signed `i32` pin-to-subchannel (or subchannel-to-pin) CSR mapping arrays.
#[requires(n_rows@ < usize::MAX@)]
#[requires(n_cols@ <= i32::MAX@)]
#[ensures(result == pin_sub_map_valid(n_rows@, n_cols@, row_ptr@, col_idx@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "Creusot Coma proof session requires direct i32-to-usize casts after explicit >= 0 check"
)]
pub fn validate_pin_subchannel_map_i32(
    n_rows: usize,
    n_cols: usize,
    row_ptr: &[i32],
    col_idx: &[i32],
) -> bool {
    if row_ptr.len() != n_rows + 1 {
        return false;
    }
    if row_ptr[0] != 0 {
        return false;
    }
    if row_ptr[n_rows] < 0 || (row_ptr[n_rows] as usize) != col_idx.len() {
        return false;
    }
    let mut r: usize = 0;
    #[invariant(r@ <= n_rows@)]
    #[invariant(forall<j: Int> 0 <= j && j < r@ ==>
        0 <= row_ptr@[j]@ && row_ptr@[j]@ <= row_ptr@[j + 1]@)]
    #[variant(n_rows@ - r@)]
    while r < n_rows {
        if row_ptr[r] < 0 || row_ptr[r] > row_ptr[r + 1] {
            return false;
        }
        r += 1;
    }
    let nnz = col_idx.len();
    let mut k: usize = 0;
    #[invariant(k@ <= nnz@)]
    #[invariant(forall<j: Int> 0 <= j && j < k@ ==> 0 <= col_idx@[j]@ && col_idx@[j]@ < n_cols@)]
    #[variant(nnz@ - k@)]
    while k < nnz {
        let c = col_idx[k];
        if c < 0 || (c as usize) >= n_cols {
            return false;
        }
        k += 1;
    }
    true
}

/// Checked 1D CUDA grid block count `ceil(n_items / block_size)` (or `Some(0)` when `n_items == 0`).
#[ensures(match result {
    Some(g) => block_size@ > 0
        && g@ * block_size@ >= n_items@
        && (n_items@ == 0 ==> g@ == 0)
        && (n_items@ > 0 ==> (g@ - 1) * block_size@ < n_items@),
    None => block_size@ == 0
        || (n_items@ > 0 && ((n_items@ - 1) / block_size@ + 1) > u32::MAX@),
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot verifies explicit <= u32::MAX bound before truncating cast"
)]
pub fn cuda_grid_dim_1d(n_items: usize, block_size: u32) -> Option<u32> {
    if block_size == 0 {
        return None;
    }
    if n_items == 0 {
        return Some(0);
    }
    let bs = block_size as usize;
    let blocks = (n_items - 1) / bs + 1;
    if blocks > u32::MAX as usize {
        return None;
    }
    Some(blocks as u32)
}

/// Evaluates Cheng–Todreas (1986) / `DASSH` wire-wrapped subchannel mixing parameters
/// `(eps_1_star, c_1l, kappa_s)` (`ATOME-SPEC-01` Ch. 5 extension for Tier 2 subchannel TH).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if Reynolds number or bundle ratios lie outside valid bounds,
/// or [`SolverErr::NonConverged`] if any evaluated dimensionless mixing coefficient is non-positive
/// or non-finite.
#[cfg(not(creusot))]
pub fn ct_wire_mixing_f64(
    re_b: f64,
    p_over_d: f64,
    hw_over_d: f64,
    d_wire_over_d: f64,
    w_over_d: f64,
) -> Result<(f64, f64, f64), SolverErr> {
    if !re_b.is_finite() || re_b <= 0.0 {
        return Err(SolverErr::InvalidInput(
            "ct_wire_mixing Re_b must be finite and > 0".to_owned(),
        ));
    }
    if !hw_over_d.is_finite() || hw_over_d < 4.0 || hw_over_d > 52.0 {
        return Err(SolverErr::InvalidInput(
            "ct_wire_mixing H_w/D outside [4, 52]".to_owned(),
        ));
    }
    if !d_wire_over_d.is_finite() || d_wire_over_d < 0.005 || d_wire_over_d > 0.5 {
        return Err(SolverErr::InvalidInput(
            "ct_wire_mixing d_wire/D outside [0.005, 0.5]".to_owned(),
        ));
    }
    if !w_over_d.is_finite() || w_over_d < 0.5 || w_over_d > 2.5 {
        return Err(SolverErr::InvalidInput(
            "ct_wire_mixing W/D outside [0.5, 2.5]".to_owned(),
        ));
    }
    let (re_bl, re_bt) = ct_regime_bounds_f64(p_over_d)?;

    let psi = if re_b <= re_bl {
        0.0
    } else if re_b >= re_bt {
        1.0
    } else {
        ((re_b / re_bl).ln() / (re_bt / re_bl).ln()).clamp(0.0, 1.0)
    };
    let tan_theta = std::f64::consts::PI * (1.0 + d_wire_over_d) / hw_over_d;
    let a1_bare =
        (3.0_f64.sqrt() / 4.0) * p_over_d * p_over_d - std::f64::consts::FRAC_PI_8;
    let ar1 = std::f64::consts::FRAC_PI_8 * ((1.0 + d_wire_over_d).powi(2) - 1.0);
    let a2_bare = p_over_d * w_over_d - std::f64::consts::FRAC_PI_8;
    if !a1_bare.is_finite()
        || a1_bare <= 0.0
        || !a2_bare.is_finite()
        || a2_bare <= 0.0
        || !ar1.is_finite()
        || ar1 <= 0.0
    {
        return Err(SolverErr::InvalidInput(
            "ct_wire_mixing non-positive bare subchannel flow area".to_owned(),
        ));
    }

    let gap_ratio = p_over_d - 1.0;
    let c_m = ((ct_mix_cm_lam_f64()
        + (ct_mix_cm_turb_f64() - ct_mix_cm_lam_f64()) * psi)
        * gap_ratio.powf(-0.5))
    .clamp(0.02, 2.0);
    let eps_1_star = c_m * (ar1 / a1_bare).sqrt() * tan_theta;

    let c_s = (ct_mix_cs_lam_f64() + (ct_mix_cs_turb_f64() - ct_mix_cs_lam_f64()) * psi)
        * hw_over_d.powf(0.3);
    let c_1l = c_s * (ar1 / a2_bare).sqrt() * tan_theta;

    let kappa_s = (ct_mix_kappa_f64() * p_over_d * gap_ratio.powf(-0.3)).clamp(0.5, 2.5);
    if !eps_1_star.is_finite()
        || eps_1_star <= 0.0
        || !c_1l.is_finite()
        || c_1l <= 0.0
        || !kappa_s.is_finite()
        || kappa_s <= 0.0
    {
        return Err(SolverErr::NonConverged(
            "ct_wire_mixing evaluated non-positive or non-finite parameters".to_owned(),
        ));
    }
    Ok((eps_1_star, c_1l, kappa_s))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn subchannel_and_pin_shell_soa_bijections_hold() {
        let (nsa, nsub, nz) = (3_usize, 5_usize, 4_usize);
        assert_eq!(subchannel_soa_len(nsa, nsub, nz), Some(60));
        let mut idx = 0_usize;
        for sa in 0..nsa {
            for sc in 0..nsub {
                for iz in 0..nz {
                    assert_eq!(
                        subchannel_soa_offset(nsa, nsub, nz, sa, sc, iz),
                        Some(idx)
                    );
                    assert_eq!(subchannel_soa_decode(idx, nsub, nz), (sa, sc, iz));
                    idx += 1;
                }
            }
        }
        assert_eq!(subchannel_soa_offset(nsa, nsub, nz, nsa, 0, 0), None);
        assert_eq!(subchannel_soa_len(0, nsub, nz), None);
        assert_eq!(subchannel_soa_len(usize::MAX, 2, 1), None);

        let (np, ns) = (2_usize, 3_usize);
        assert_eq!(pin_shell_soa_len(2, np, 3, ns), Some(36));
        let mut p_idx = 0_usize;
        for sa in 0..2 {
            for pin in 0..np {
                for iz in 0..3 {
                    for sh in 0..ns {
                        assert_eq!(
                            pin_shell_soa_offset(2, np, 3, ns, sa, pin, iz, sh),
                            Some(p_idx)
                        );
                        assert_eq!(
                            pin_shell_soa_decode(p_idx, np, 3, ns),
                            (sa, pin, iz, sh)
                        );
                        p_idx += 1;
                    }
                }
            }
        }
        assert_eq!(
            pin_shell_soa_len(190, 271, 40, 32),
            Some(190 * 271 * 40 * 32)
        );
    }

    #[test]
    fn csr_validators_and_cuda_grid_work() {
        let rp = [0_i32, 1, 3, 4];
        let ci = [1_i32, 0, 2, 1];
        assert!(validate_subchannel_csr_i32(3, &rp, &ci));
        assert!(validate_subchannel_csr_symmetric_i32(3, &rp, &ci));
        assert!(validate_pin_subchannel_map_i32(3, 3, &rp, &ci));

        // Duplicate neighbor and asymmetric edge rejected by symmetric validator.
        assert!(!validate_subchannel_csr_symmetric_i32(
            3,
            &[0, 2, 3, 4],
            &[1, 1, 0, 1]
        ));
        assert!(!validate_subchannel_csr_symmetric_i32(
            3,
            &[0, 1, 2, 2],
            &[1, 2]
        ));

        // Self-loop rejected for subchannel graph, accepted for pin->sub map.
        let ci_self = [0_i32, 0, 2, 1];
        assert!(!validate_subchannel_csr_i32(3, &rp, &ci_self));
        assert!(validate_pin_subchannel_map_i32(3, 3, &rp, &ci_self));
        assert!(!validate_subchannel_csr_i32(3, &[0, 1, 3, 5], &ci));
        assert!(!validate_pin_subchannel_map_i32(3, 2, &rp, &ci));

        assert_eq!(cuda_grid_dim_1d(0, 256), Some(0));
        assert_eq!(cuda_grid_dim_1d(1, 256), Some(1));
        assert_eq!(cuda_grid_dim_1d(256, 256), Some(1));
        assert_eq!(cuda_grid_dim_1d(257, 256), Some(2));
        assert_eq!(cuda_grid_dim_1d(10, 0), None);
    }

    #[test]
    fn ct_wire_mixing_matches_dassh_mox_range() {
        let (eps1, c1l, kappa_s) = ct_wire_mixing_f64(
            8.0e4,
            9.80 / 8.50,
            300.0 / 8.50,
            1.20 / 8.50,
            (9.80 / 8.50) * 1.0,
        )
        .expect("MOX mixing");
        assert!(eps1 > 0.01 && eps1 < 0.06, "unexpected eps1={eps1}");
        assert!(c1l > 0.04 && c1l < 0.25, "unexpected c1l={c1l}");
        assert!(
            kappa_s > 0.5 && kappa_s <= 2.5,
            "unexpected kappa={kappa_s}"
        );
        assert!(ct_wire_mixing_f64(-1.0, 1.15, 35.0, 0.14, 1.15).is_err());
    }
}
