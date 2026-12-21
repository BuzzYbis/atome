// SPDX-License-Identifier: MIT

//! Creusot-verified HDF5 dataset shape, product overflow, and buffer-length validators (`C38`).
//!
//! Guards the `atome-io` `libhdf5` FFI boundary against rank overflow (`> HDF5_MAX_RANK`),
//! silent `usize` product wraparound, oversized allocations (`> HDF5_MAX_DATASET_ELEMS`), and
//! mismatched caller/C-buffer element counts (including `OpenMC` tally `[n_bins, n_scores, 2]`
//! writers and readers).

use creusot_std::prelude::*;

// - constants section                                                                - //

/// Maximum supported HDF5 dataset rank (matches `dims[16]` in `atome-io/src/hdf5.rs`).
pub const HDF5_MAX_RANK: usize = 16;

/// Safe upper bound on elements read from a single HDF5 dataset (512 MiB for `f64`).
pub const HDF5_MAX_DATASET_ELEMS: usize = 64 * 1024 * 1024;

// - functions section                                                                - //

/// Exact mathematical product of `dims[0..k]` (`1` for `k <= 0`).
#[logic(open)]
#[variant(k)]
pub fn shape_product_prefix(dims: Seq<usize>, k: Int) -> Int {
    pearlite! {
        if k <= 0 {
            1
        } else {
            shape_product_prefix(dims, k - 1) * dims[k - 1]@
        }
    }
}

/// Exact mathematical product of all dimensions in `dims` (`1` for scalar rank `0`).
#[logic(open)]
pub fn shape_product(dims: Seq<usize>) -> Int {
    pearlite! { shape_product_prefix(dims, dims.len()) }
}

/// Proves every prefix product of `usize` dimensions is non-negative.
#[logic]
#[requires(0 <= k && k <= dims.len())]
#[ensures(shape_product_prefix(dims, k) >= 0)]
#[variant(k)]
pub fn shape_product_prefix_nonneg(dims: Seq<usize>, k: Int) {
    if k > 0 {
        shape_product_prefix_nonneg(dims, k - 1);
    }
}

/// Computes the exact element count `prod(dims)` for an HDF5 dataset shape of rank
/// `<= HDF5_MAX_RANK`, returning `None` if rank exceeds `HDF5_MAX_RANK`, any running prefix
/// product overflows `usize`, or the final product exceeds `max_elems` (`C38`).
#[ensures(match result {
    Some(total) => dims@.len() <= HDF5_MAX_RANK@
        && total@ == shape_product(dims@)
        && total@ <= max_elems@
        && (forall<k: Int> 1 <= k && k <= dims@.len() ==>
            shape_product_prefix(dims@, k) <= usize::MAX@),
    None => dims@.len() > HDF5_MAX_RANK@
        || shape_product(dims@) > max_elems@
        || (exists<k: Int> 1 <= k && k <= dims@.len()
            && shape_product_prefix(dims@, k) > usize::MAX@),
})]
#[must_use]
pub fn checked_hdf5_shape_len(dims: &[usize], max_elems: usize) -> Option<usize> {
    if dims.len() > HDF5_MAX_RANK {
        return None;
    }
    let n = dims.len();
    let mut acc: usize = 1;
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(acc@ == shape_product_prefix(dims@, i@))]
    #[invariant(forall<k: Int> 1 <= k && k <= i@ ==>
        shape_product_prefix(dims@, k) <= usize::MAX@)]
    #[variant(n@ - i@)]
    while i < n {
        let Some(next) = acc.checked_mul(dims[i]) else {
            proof_assert! { shape_product_prefix(dims@, i@ + 1) > usize::MAX@ };
            return None;
        };
        acc = next;
        i += 1;
    }
    if acc > max_elems {
        return None;
    }
    Some(acc)
}

/// Validates that `dims` has rank `<= HDF5_MAX_RANK`, its prefix products do not overflow
/// `usize`, and its exact element count equals `expected_len <= max_elems` (`C38`).
#[ensures(result == (dims@.len() <= HDF5_MAX_RANK@
    && shape_product(dims@) == expected_len@
    && expected_len@ <= max_elems@
    && !(exists<k: Int> 1 <= k && k <= dims@.len()
        && shape_product_prefix(dims@, k) > usize::MAX@)))]
#[must_use]
pub fn validate_hdf5_buffer_len(
    dims: &[usize],
    expected_len: usize,
    max_elems: usize,
) -> bool {
    match checked_hdf5_shape_len(dims, max_elems) {
        Some(total) => total == expected_len,
        None => false,
    }
}

/// Validates that an `OpenMC` tally buffer of length `buf_len` matches `[n_bins, n_scores, 2]`
/// (mean and std-dev pairs) without `usize` overflow (`C38`).
#[ensures(result == (n_bins@ * n_scores@ <= usize::MAX@
    && n_bins@ * n_scores@ * 2 <= usize::MAX@
    && n_bins@ * n_scores@ * 2 == buf_len@))]
#[must_use]
pub fn validate_hdf5_openmc_tally_len(
    n_bins: usize,
    n_scores: usize,
    buf_len: usize,
) -> bool {
    let Some(bs) = n_bins.checked_mul(n_scores) else {
        return false;
    };
    let Some(total) = bs.checked_mul(2) else {
        return false;
    };
    total == buf_len
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c38_hdf5_shape_product_and_buffer_guards() {
        assert_eq!(checked_hdf5_shape_len(&[], HDF5_MAX_DATASET_ELEMS), Some(1));
        assert_eq!(
            checked_hdf5_shape_len(&[4, 5, 6, 33], HDF5_MAX_DATASET_ELEMS),
            Some(3_960)
        );
        assert_eq!(
            checked_hdf5_shape_len(&[0, 100], HDF5_MAX_DATASET_ELEMS),
            Some(0)
        );
        assert_eq!(
            checked_hdf5_shape_len(&[usize::MAX, 2], HDF5_MAX_DATASET_ELEMS),
            None
        );
        assert_eq!(
            checked_hdf5_shape_len(&[1024, 1024, 1024], HDF5_MAX_DATASET_ELEMS),
            None
        );
        assert_eq!(
            checked_hdf5_shape_len(&[1; HDF5_MAX_RANK + 1], HDF5_MAX_DATASET_ELEMS),
            None
        );

        assert!(validate_hdf5_buffer_len(
            &[33, 220_560],
            33 * 220_560,
            HDF5_MAX_DATASET_ELEMS
        ));
        assert!(!validate_hdf5_buffer_len(
            &[33, 220_560],
            33 * 220_560 - 1,
            HDF5_MAX_DATASET_ELEMS
        ));

        assert!(validate_hdf5_openmc_tally_len(100, 4, 800));
        assert!(!validate_hdf5_openmc_tally_len(100, 4, 799));
        assert!(!validate_hdf5_openmc_tally_len(usize::MAX, 2, 0));
    }
}
