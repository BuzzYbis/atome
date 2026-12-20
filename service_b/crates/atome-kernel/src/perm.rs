// SPDX-License-Identifier: MIT

//! Creusot-verified permutation pairs for fill-reducing reorderings (Milestone 7 preparation, C15).
//!
//! Scope: `C15` proves that [`validate_perm_pair`] is equivalent to the bijection predicate
//! `is_perm_pair` (every entry in range, `inv[perm[i]] == i` and `perm[inv[j]] == j`). The
//! envelope Cholesky's reverse Cuthill-McKee ordering (`atome-neutronics`) builds its inverse with
//! [`invert_permutation`], which is translation-validated by this proven check before any factor
//! row is gathered through it; future nested-dissection and hex-lattice renumberings (M7a/M7b)
//! reuse the same guard.

use creusot_std::prelude::*;

#[cfg(not(creusot))]
use crate::units::SolverErr;

// - functions section                                                                - //

/// Logic predicate: `perm` and `inv` are mutually inverse permutations of `0..n`.
#[logic(open)]
pub fn is_perm_pair(perm: Seq<usize>, inv: Seq<usize>) -> bool {
    pearlite! {
        perm.len() == inv.len()
            && (forall<i: Int> 0 <= i && i < perm.len() ==>
                perm[i]@ < inv.len() && inv[perm[i]@]@ == i)
            && (forall<j: Int> 0 <= j && j < inv.len() ==>
                inv[j]@ < perm.len() && perm[inv[j]@]@ == j)
    }
}

/// Proves a permutation pair is symmetric: `(perm, inv)` valid implies `(inv, perm)` valid.
#[logic]
#[requires(is_perm_pair(perm, inv))]
#[ensures(is_perm_pair(inv, perm))]
pub fn perm_pair_symmetric(perm: Seq<usize>, inv: Seq<usize>) {}

/// Proves the forward map of a permutation pair is injective (no two rows share a target).
#[logic]
#[requires(is_perm_pair(perm, inv))]
#[requires(0 <= a && a < perm.len() && 0 <= b && b < perm.len())]
#[requires(perm[a] == perm[b])]
#[ensures(a == b)]
pub fn perm_pair_injective(perm: Seq<usize>, inv: Seq<usize>, a: Int, b: Int) {}

/// Logic predicate: `map` sends every source index to a target `< n_targets` (a total map, e.g.
/// neutronics cells onto thermal-hydraulic nodes; several sources may share a target).
#[logic(open)]
pub fn is_total_index_map(map: Seq<usize>, n_targets: Int) -> bool {
    pearlite! { forall<c: Int> 0 <= c && c < map.len() ==> map[c]@ < n_targets }
}

/// Proves both halves of a permutation pair are total index maps onto `0..n`.
#[logic]
#[requires(is_perm_pair(perm, inv))]
#[ensures(is_total_index_map(perm, inv.len()) && is_total_index_map(inv, perm.len()))]
pub fn perm_pair_total(perm: Seq<usize>, inv: Seq<usize>) {}

/// Validates in `O(n)` that `map` has one entry per source and every entry indexes a target
/// `< n_targets`, proving the result equals `map.len() == n_sources && is_total_index_map`.
/// Scattering per-source quantities through such a map loses nothing, so the target sum equals
/// the source sum (energy conservation of power deposition).
#[ensures(result == (map@.len() == n_sources@ && is_total_index_map(map@, n_targets@)))]
#[must_use]
pub fn validate_index_map(map: &[usize], n_sources: usize, n_targets: usize) -> bool {
    if map.len() != n_sources {
        return false;
    }
    let mut c: usize = 0;
    #[invariant(c@ <= n_sources@)]
    #[invariant(forall<a: Int> 0 <= a && a < c@ ==> map@[a]@ < n_targets@)]
    #[variant(n_sources@ - c@)]
    while c < n_sources {
        if map[c] >= n_targets {
            return false;
        }
        c += 1;
    }
    true
}

/// Validates in `O(n)` that `perm` and `inv` are mutually inverse permutations of `0..n` and
/// proves the result equals `is_perm_pair`.
#[ensures(result == is_perm_pair(perm@, inv@))]
#[must_use]
pub fn validate_perm_pair(perm: &[usize], inv: &[usize]) -> bool {
    let n = perm.len();
    if inv.len() != n {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n@)]
    #[invariant(forall<a: Int> 0 <= a && a < i@ ==> perm@[a]@ < n@ && inv@[perm@[a]@]@ == a)]
    #[variant(n@ - i@)]
    while i < n {
        let p = perm[i];
        if p >= n || inv[p] != i {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    #[invariant(j@ <= n@)]
    #[invariant(forall<a: Int> 0 <= a && a < n@ ==> perm@[a]@ < n@ && inv@[perm@[a]@]@ == a)]
    #[invariant(forall<b: Int> 0 <= b && b < j@ ==> inv@[b]@ < n@ && perm@[inv@[b]@]@ == b)]
    #[variant(n@ - j@)]
    while j < n {
        let q = inv[j];
        if q >= n || perm[q] != j {
            return false;
        }
        j += 1;
    }
    true
}

/// Builds the inverse `inv[perm[i]] = i` of a candidate permutation and validates the pair with
/// the Creusot-proved [`validate_perm_pair`] (`O(n)` time, one allocation).
///
/// # Errors
/// Returns `SolverErr::InvalidInput` if `perm` is not a permutation of `0..perm.len()` (an entry
/// out of range or repeated).
#[cfg(not(creusot))]
pub fn invert_permutation(perm: &[usize]) -> Result<Vec<usize>, SolverErr> {
    let n = perm.len();
    let mut inv = std::vec![usize::MAX; n];
    for (i, &p) in perm.iter().enumerate() {
        if p >= n || inv[p] != usize::MAX {
            return Err(SolverErr::InvalidInput(
                "C15: permutation entry out of range or repeated".to_string(),
            ));
        }
        inv[p] = i;
    }
    if !validate_perm_pair(perm, &inv) {
        return Err(SolverErr::InvalidInput(
            "C15: permutation inverse failed validate_perm_pair".to_string(),
        ));
    }
    Ok(inv)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::{invert_permutation, validate_index_map, validate_perm_pair};

    #[test]
    fn invert_and_validate_permutations() {
        let perm = [3_usize, 0, 4, 1, 2];
        let inv = invert_permutation(&perm).unwrap();
        assert_eq!(inv, vec![1, 3, 4, 0, 2]);
        assert!(validate_perm_pair(&perm, &inv));
        assert!(validate_perm_pair(&inv, &perm));
        assert!(validate_perm_pair(&[], &[]));
        assert_eq!(invert_permutation(&[]).unwrap(), Vec::<usize>::new());

        // Repeated entry, out-of-range entry, and mismatched / inconsistent pairs are rejected.
        assert!(invert_permutation(&[0, 0, 1]).is_err());
        assert!(invert_permutation(&[0, 3, 1]).is_err());
        assert!(!validate_perm_pair(&[0, 1], &[0]));
        assert!(!validate_perm_pair(&[1, 0], &[0, 1]));
        assert!(!validate_perm_pair(&[0, 2], &[0, 1]));

        assert!(validate_index_map(&[2, 0, 2, 1], 4, 3));
        assert!(!validate_index_map(&[2, 0, 3], 3, 3));
        assert!(!validate_index_map(&[0, 1], 3, 3));
        assert!(validate_index_map(&[], 0, 0));
    }

    /// Bounded-exhaustive completeness and soundness: every candidate of length `<= 4` with
    /// entries `< 6` (1,555 cases) is inverted exactly when it is a permutation.
    #[test]
    fn invert_permutation_is_exact_on_every_small_candidate() {
        for len in 0..=4_usize {
            let total = 6_usize.pow(u32::try_from(len).unwrap());
            for code in 0..total {
                let mut c = code;
                let cand: Vec<usize> = (0..len)
                    .map(|_| {
                        let d = c % 6;
                        c /= 6;
                        d
                    })
                    .collect();
                let mut sorted = cand.clone();
                sorted.sort_unstable();
                let is_perm = sorted.iter().enumerate().all(|(i, &v)| i == v);
                match invert_permutation(&cand) {
                    Ok(inv) => {
                        assert!(is_perm, "{cand:?}");
                        assert!(validate_perm_pair(&cand, &inv));
                        assert!(cand.iter().enumerate().all(|(i, &p)| inv[p] == i));
                    }
                    Err(_) => assert!(!is_perm, "{cand:?}"),
                }
            }
        }
    }
}
