//! Creusot-verified CUDA launch contracts (`C30`, Milestone 8b): the checks the host runs before
//! every kernel launch of `atome-cuda` (`launch::CheckedLaunch`), so a launch whose arguments do not
//! cover the kernel's indexing is refused instead of reading or writing out of bounds.
//!
//! 1. [`reduce_launch_grid`]: grid of a `256`-thread deterministic block reduction over `n`
//!    elements capped at `max_blocks`: `1 <= grid <= max_blocks`, and no all-idle block
//!    (`(grid - 1) * 256 < n` for `n >= 1`). The grid depends on `n` and the cap only, so the
//!    per-block partial sums, and their in-order total, are the same on every device;
//! 2. [`i32_count`] / [`i64_count`]: a count passed as a kernel `int` / `long long`;
//! 3. [`checked_extent2`] / [`checked_extent3`]: element extents `a b` / `a b c` without `usize`
//!    overflow;
//! 4. [`extent_covers`]: a bound device slice of `len` elements covers an extent;
//! 5. [`block_size_ok`]: the block size a kernel's shared-memory reductions accept (exactly `256`
//!    for trees starting at slot `128`, a power of two up to `256` for `blockDim`-halving trees).

use creusot_std::prelude::*;

/// Threads per block of the deterministic reduction kernels (shared arrays of `256` slots).
pub const REDUCE_BLOCK: u32 = 256;

/// Block-size rule of a kernel (encoded `0` any, `1` exactly `256`, `2` power of two `<= 256`).
pub const BLOCK_RULE_ANY: u8 = 0;
/// Exactly [`REDUCE_BLOCK`] threads (tree reductions hard-coded to start at slot `128`).
pub const BLOCK_RULE_EXACT_256: u8 = 1;
/// A power of two up to `256` threads (`blockDim`-halving trees over `256`-slot arrays).
pub const BLOCK_RULE_POW2_LE_256: u8 = 2;

/// Grid of a `256`-thread block reduction over `n` elements, at most `max_blocks` blocks.
#[ensures(match result {
    Some(g) => 1 <= g@ && g@ <= max_blocks@ && (n@ >= 1 ==> (g@ - 1) * 256 < n@),
    None => max_blocks@ == 0,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot verifies grid <= max_blocks <= u32::MAX before the narrowing cast"
)]
pub fn reduce_launch_grid(n: usize, max_blocks: u32) -> Option<u32> {
    if max_blocks == 0 {
        return None;
    }
    if n == 0 {
        return Some(1);
    }
    let need = (n - 1) / 256 + 1;
    proof_assert! { (n@ - 1) / 256 * 256 <= n@ - 1 };
    let cap = max_blocks as usize;
    let g = if need < cap { need } else { cap };
    proof_assert! { g@ <= max_blocks@ && 1 <= g@ };
    proof_assert! { (g@ - 1) * 256 <= (need@ - 1) * 256 };
    Some(g as u32)
}

/// `n` as a kernel `int`, or `None` above `i32::MAX`.
#[ensures(match result {
    Some(v) => v@ == n@ && n@ <= i32::MAX@,
    None => n@ > i32::MAX@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "Creusot verifies n <= i32::MAX before the narrowing cast"
)]
pub fn i32_count(n: usize) -> Option<i32> {
    if n > i32::MAX as usize {
        return None;
    }
    Some(n as i32)
}

/// `n` as a kernel `long long`, or `None` above `i64::MAX`.
#[ensures(match result {
    Some(v) => v@ == n@ && n@ <= i64::MAX@,
    None => n@ > i64::MAX@,
})]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Creusot verifies n <= i64::MAX before the narrowing cast"
)]
pub fn i64_count(n: usize) -> Option<i64> {
    if n > i64::MAX as usize {
        return None;
    }
    Some(n as i64)
}

/// Extent `a b`, or `None` on `usize` overflow.
#[ensures(match result {
    Some(e) => e@ == a@ * b@,
    None => a@ * b@ > usize::MAX@,
})]
#[must_use]
pub fn checked_extent2(a: usize, b: usize) -> Option<usize> {
    a.checked_mul(b)
}

/// Extent `a b c`, or `None` when `a b` or `a b c` overflows `usize`.
#[ensures(match result {
    Some(e) => e@ == a@ * b@ * c@,
    None => a@ * b@ > usize::MAX@ || a@ * b@ * c@ > usize::MAX@,
})]
#[must_use]
pub fn checked_extent3(a: usize, b: usize, c: usize) -> Option<usize> {
    let ab = a.checked_mul(b)?;
    ab.checked_mul(c)
}

/// Whether a device slice of `len` elements covers a kernel extent of `need` elements.
#[ensures(result == (need@ <= len@))]
#[must_use]
pub fn extent_covers(len: usize, need: usize) -> bool {
    need <= len
}

/// Whether `block` threads satisfy a kernel's block rule (`BLOCK_RULE_*`; any rule also needs
/// `1 <= block <= 1024`, the CUDA per-block limit).
#[ensures(result == (1 <= block@ && block@ <= 1024
    && (rule@ == 1 ==> block@ == 256)
    && (rule@ != 2 || block@ == 1 || block@ == 2 || block@ == 4 || block@ == 8 || block@ == 16
        || block@ == 32 || block@ == 64 || block@ == 128 || block@ == 256)
    && rule@ <= 2))]
#[must_use]
pub fn block_size_ok(rule: u8, block: u32) -> bool {
    if block == 0 || block > 1024 || rule > 2 {
        return false;
    }
    match rule {
        1 => block == 256,
        2 => matches!(block, 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_grid_and_counts() {
        assert_eq!(reduce_launch_grid(0, 512), Some(1));
        assert_eq!(reduce_launch_grid(1, 512), Some(1));
        assert_eq!(reduce_launch_grid(256, 512), Some(1));
        assert_eq!(reduce_launch_grid(257, 512), Some(2));
        assert_eq!(reduce_launch_grid(14_556_960, 512), Some(512));
        assert_eq!(reduce_launch_grid(10, 0), None);
        assert_eq!(i32_count(2_147_483_647), Some(i32::MAX));
        assert_eq!(i32_count(2_147_483_648), None);
        assert_eq!(checked_extent3(220_560, 33, 2), Some(14_556_960));
        assert_eq!(checked_extent3(usize::MAX, 2, 0), None);
        assert!(extent_covers(10, 10) && !extent_covers(9, 10));
        assert!(
            block_size_ok(BLOCK_RULE_EXACT_256, 256) && !block_size_ok(BLOCK_RULE_EXACT_256, 128)
        );
        assert!(
            block_size_ok(BLOCK_RULE_POW2_LE_256, 128)
                && !block_size_ok(BLOCK_RULE_POW2_LE_256, 96)
        );
        assert!(block_size_ok(BLOCK_RULE_ANY, 96) && !block_size_ok(BLOCK_RULE_ANY, 2048));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{block_size_ok, checked_extent3, i32_count, reduce_launch_grid};

    /// For every element count and cap, the reduction grid is in `1..=cap` with no idle block, so
    /// `per_block * cap` partial slots always cover `per_block * grid` writes.
    #[kani::proof]
    fn check_reduce_launch_grid() {
        let n: usize = kani::any();
        let cap: u32 = kani::any();
        match reduce_launch_grid(n, cap) {
            Some(g) => {
                assert!(g >= 1 && g <= cap);
                let g = usize::try_from(g).unwrap_or(usize::MAX);
                assert!(n == 0 || (g - 1) * 256 < n);
                let slots = 3_usize.checked_mul(usize::try_from(cap).unwrap_or(usize::MAX));
                assert!(slots.is_none_or(|s| s >= 3 * g));
            }
            None => assert!(cap == 0),
        }
    }

    /// `int` counts round-trip exactly and refuse everything above `i32::MAX`.
    #[kani::proof]
    fn check_i32_count_round_trip() {
        let n: usize = kani::any();
        match i32_count(n) {
            Some(v) => assert!(usize::try_from(v).ok() == Some(n)),
            None => assert!(n > usize::try_from(i32::MAX).unwrap_or(usize::MAX)),
        }
    }

    /// Bounded extents match the exact product (`u16` operands keep the solver fast).
    #[kani::proof]
    fn check_extent3_exact() {
        let a = usize::from(kani::any::<u16>());
        let b = usize::from(kani::any::<u8>());
        let c = usize::from(kani::any::<u8>());
        assert!(checked_extent3(a, b, c) == Some(a * b * c));
    }

    /// The block rules accept exactly their documented block sizes.
    #[kani::proof]
    fn check_block_rules() {
        let rule: u8 = kani::any();
        let block: u32 = kani::any();
        let ok = block_size_ok(rule, block);
        if ok {
            assert!((1..=1024).contains(&block) && rule <= 2);
            if rule == 1 {
                assert!(block == 256);
            }
            if rule == 2 {
                assert!(block <= 256 && block.is_power_of_two());
            }
        }
    }
}
