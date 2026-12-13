//! Creusot-verified contiguous block (`C27`) and variable-partition CSR (`C33`) aggregation
//! of fine cells into coarse CMFD nodes.
//!
//! - `C27` (uniform `spatial_block = b`): [`block_aggregate_count`], [`block_aggregate_of`], and
//!   [`block_member`] group `b` consecutive fine cells per coarse node.
//! - `C33` (variable-partition CSR, Milestone 9): [`validate_node_indptr`],
//!   [`validate_cell_to_node`], [`partition_node_slice`], [`partition_node_of`], and
//!   [`build_cell_to_node`] support mixed-resolution meshes (e.g. `PinCutoutHexZMesh` with `1`/`6`
//!   homogenized cells in background assemblies and `55`–`331` pin+rim cells in cutout assemblies),
//!   guaranteeing total, disjoint, contiguous coverage of `0..n_cells` over `0..n_nodes`.

use creusot_std::prelude::*;

/// Number of coarse nodes `n / b`, or `None` unless `n >= 1`, `b >= 1` and `b` divides `n`.
#[ensures(match result {
    Some(n_agg) => 1 <= b@ && 1 <= n_agg@ && n_agg@ * b@ == n@,
    None => n@ == 0 || b@ == 0 || n@ % b@ != 0,
})]
#[must_use]
#[allow(
    clippy::manual_is_multiple_of,
    reason = "Creusot has no `is_multiple_of` specification; the proof reasons on `%`"
)]
pub fn block_aggregate_count(n: usize, b: usize) -> Option<usize> {
    if n == 0 || b == 0 || n % b != 0 {
        return None;
    }
    let n_agg = n / b;
    proof_assert! { n@ == b@ * n_agg@ + n@ % b@ };
    Some(n_agg)
}

/// Coarse node `i / b` of fine cell `i`, or `None` when `b == 0` or `i >= n_agg * b`.
#[ensures(match result {
    Some(a) => 1 <= b@ && a@ < n_agg@ && a@ * b@ <= i@ && i@ < a@ * b@ + b@,
    None => b@ == 0 || n_agg@ * b@ <= i@,
})]
#[must_use]
pub fn block_aggregate_of(i: usize, b: usize, n_agg: usize) -> Option<usize> {
    if b == 0 {
        return None;
    }
    let a = i / b;
    proof_assert! { i@ == b@ * a@ + i@ % b@ && 0 <= i@ % b@ && i@ % b@ < b@ };
    if a >= n_agg {
        proof_assert! { n_agg@ * b@ <= a@ * b@ };
        return None;
    }
    proof_assert! { (a@ + 1) * b@ <= n_agg@ * b@ };
    Some(a)
}

/// Fine cell `a b + k` (member `k` of node `a`), or `None` when `k >= b` or `a >= n_agg`.
#[ensures(match result {
    Some(i) => k@ < b@ && a@ < n_agg@ && i@ == a@ * b@ + k@ && i@ < n_agg@ * b@,
    None => b@ <= k@ || n_agg@ <= a@ || n_agg@ * b@ > usize::MAX@,
})]
#[must_use]
pub fn block_member(a: usize, k: usize, b: usize, n_agg: usize) -> Option<usize> {
    if k >= b || a >= n_agg {
        return None;
    }
    let total = n_agg.checked_mul(b)?;
    proof_assert! { (a@ + 1) * b@ <= n_agg@ * b@ };
    let _ = total;
    Some(a * b + k)
}

/// Logic predicate asserting `node_indptr` forms a strictly ascending, non-empty partition of
/// `0..n_cells` into `n_nodes >= 1` contiguous node slices (`C33`).
#[logic(open)]
pub fn is_valid_node_indptr(indptr: Seq<usize>, n_cells: Int, n_nodes: Int) -> bool {
    pearlite! {
        n_nodes > 0
            && indptr.len() == n_nodes + 1
            && indptr[0]@ == 0
            && indptr[n_nodes]@ == n_cells
            && (forall<a: Int> 0 <= a && a < n_nodes ==> indptr[a]@ < indptr[a + 1]@)
    }
}

/// Logic predicate asserting every cell `i < n_cells` maps to a valid node `a < n_nodes` whose CSR
/// window `[node_indptr[a], node_indptr[a + 1])` contains `i` (`C33`).
#[logic(open)]
pub fn is_valid_cell_to_node(
    cell_to_node: Seq<usize>,
    indptr: Seq<usize>,
    n_cells: Int,
    n_nodes: Int,
) -> bool {
    pearlite! {
        cell_to_node.len() == n_cells
            && (forall<i: Int> 0 <= i && i < n_cells ==>
                cell_to_node[i]@ < n_nodes
                && indptr[cell_to_node[i]@]@ <= i
                && i < indptr[cell_to_node[i]@ + 1]@)
    }
}

/// Ghost monotonicity lemma: under [`is_valid_node_indptr`], `a <= b` implies `indptr[a] <= indptr[b]`.
#[logic]
#[requires(is_valid_node_indptr(indptr, n_cells, n_nodes))]
#[requires(0 <= a && a <= b && b <= n_nodes)]
#[ensures(indptr[a]@ <= indptr[b]@)]
#[variant(b - a)]
pub fn node_indptr_le(indptr: Seq<usize>, n_cells: Int, n_nodes: Int, a: Int, b: Int) {
    if a < b {
        node_indptr_le(indptr, n_cells, n_nodes, a + 1, b);
    }
}

/// Validates variable-partition CSR offsets `node_indptr` (`O(n_nodes)`) and proves exact
/// equivalence to [`is_valid_node_indptr`] (`C33`).
#[ensures(result == is_valid_node_indptr(node_indptr@, n_cells@, n_nodes@))]
#[must_use]
pub fn validate_node_indptr(n_cells: usize, n_nodes: usize, node_indptr: &[usize]) -> bool {
    if n_nodes == 0 || node_indptr.len() < 2 || node_indptr.len() - 1 != n_nodes {
        return false;
    }
    if node_indptr[0] != 0 || node_indptr[n_nodes] != n_cells {
        return false;
    }
    let mut a: usize = 0;
    #[invariant(a@ <= n_nodes@)]
    #[invariant(forall<j: Int> 0 <= j && j < a@ ==> node_indptr@[j]@ < node_indptr@[j + 1]@)]
    #[variant(n_nodes@ - a@)]
    while a < n_nodes {
        if node_indptr[a] >= node_indptr[a + 1] {
            return false;
        }
        a += 1;
    }
    true
}

/// Validates an inverse `cell_to_node` lookup table against a `C33`-valid `node_indptr`.
#[requires(is_valid_node_indptr(node_indptr@, n_cells@, n_nodes@))]
#[ensures(result == is_valid_cell_to_node(cell_to_node@, node_indptr@, n_cells@, n_nodes@))]
#[must_use]
pub fn validate_cell_to_node(
    n_cells: usize,
    n_nodes: usize,
    node_indptr: &[usize],
    cell_to_node: &[usize],
) -> bool {
    if cell_to_node.len() != n_cells {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= n_cells@)]
    #[invariant(forall<j: Int> 0 <= j && j < i@ ==>
        cell_to_node@[j]@ < n_nodes@
        && node_indptr@[cell_to_node@[j]@]@ <= j
        && j < node_indptr@[cell_to_node@[j]@ + 1]@)]
    #[variant(n_cells@ - i@)]
    while i < n_cells {
        let a = cell_to_node[i];
        if a >= n_nodes {
            return false;
        }
        if i < node_indptr[a] || i >= node_indptr[a + 1] {
            return false;
        }
        i += 1;
    }
    true
}

/// Returns panic-free contiguous cell bounds `(start, end)` for node `node < n_nodes` (`C33`).
#[requires(is_valid_node_indptr(node_indptr@, n_cells@, n_nodes@))]
#[ensures(match result {
    Some((s, e)) => node@ < n_nodes@
        && s@ == node_indptr@[node@]@
        && e@ == node_indptr@[node@ + 1]@
        && s@ < e@
        && e@ <= n_cells@,
    None => node@ >= n_nodes@,
})]
#[must_use]
pub fn partition_node_slice(
    node_indptr: &[usize],
    n_cells: usize,
    n_nodes: usize,
    node: usize,
) -> Option<(usize, usize)> {
    let _ = n_cells;
    if node >= n_nodes {
        return None;
    }
    let _ = snapshot! { node_indptr_le(node_indptr@, n_cells@, n_nodes@, node@ + 1, n_nodes@) };
    Some((node_indptr[node], node_indptr[node + 1]))
}

/// Returns the owning node `a < n_nodes` for fine cell `cell < n_cells` (`C33`).
#[requires(is_valid_node_indptr(node_indptr@, n_cells@, n_nodes@))]
#[requires(is_valid_cell_to_node(cell_to_node@, node_indptr@, n_cells@, n_nodes@))]
#[ensures(match result {
    Some(a) => cell@ < n_cells@
        && a@ == cell_to_node@[cell@]@
        && a@ < n_nodes@
        && node_indptr@[a@]@ <= cell@
        && cell@ < node_indptr@[a@ + 1]@,
    None => cell@ >= n_cells@,
})]
#[must_use]
pub fn partition_node_of(
    cell_to_node: &[usize],
    node_indptr: &[usize],
    n_cells: usize,
    n_nodes: usize,
    cell: usize,
) -> Option<usize> {
    let _ = (node_indptr, n_nodes);
    if cell >= n_cells {
        return None;
    }
    Some(cell_to_node[cell])
}

/// Populates `out[0..n_cells]` with the inverse `cell_to_node` table from `node_indptr`, returning
/// `true` iff inputs are valid (`C33`).
#[ensures(result ==> is_valid_node_indptr(node_indptr@, n_cells@, n_nodes@)
    && is_valid_cell_to_node((^out)@, node_indptr@, n_cells@, n_nodes@))]
pub fn build_cell_to_node(
    n_cells: usize,
    n_nodes: usize,
    node_indptr: &[usize],
    out: &mut [usize],
) -> bool {
    if !validate_node_indptr(n_cells, n_nodes, node_indptr) || out.len() != n_cells {
        return false;
    }
    let mut a: usize = 0;
    #[invariant(a@ <= n_nodes@)]
    #[invariant(out@.len() == n_cells@)]
    #[invariant(node_indptr@[a@]@ <= n_cells@)]
    #[invariant(forall<j: Int> 0 <= j && j < node_indptr@[a@]@ ==>
        out@[j]@ < n_nodes@
        && node_indptr@[out@[j]@]@ <= j
        && j < node_indptr@[out@[j]@ + 1]@)]
    #[variant(n_nodes@ - a@)]
    while a < n_nodes {
        let s = node_indptr[a];
        let e = node_indptr[a + 1];
        let _ = snapshot! { node_indptr_le(node_indptr@, n_cells@, n_nodes@, a@ + 1, n_nodes@) };
        let mut i = s;
        #[invariant(s@ <= i@ && i@ <= e@)]
        #[invariant(e@ <= n_cells@)]
        #[invariant(out@.len() == n_cells@)]
        #[invariant(forall<j: Int> 0 <= j && j < i@ ==>
            out@[j]@ < n_nodes@
            && node_indptr@[out@[j]@]@ <= j
            && j < node_indptr@[out@[j]@ + 1]@)]
        #[variant(e@ - i@)]
        while i < e {
            out[i] = a;
            i += 1;
        }
        a += 1;
    }
    true
}

#[cfg(kani)]
mod kani_proofs {
    use super::{
        block_aggregate_count, block_aggregate_of, block_member, build_cell_to_node,
        partition_node_of, partition_node_slice, validate_cell_to_node, validate_node_indptr,
    };

    /// Every fine cell maps to one node and back (`b <= 8`, `n_agg <= 16`), with uniform fibres.
    #[kani::proof]
    fn check_block_aggregation_round_trip() {
        let b = usize::from(kani::any::<u8>());
        let n_agg = usize::from(kani::any::<u8>());
        let i = usize::from(kani::any::<u8>());
        kani::assume(b >= 1 && b <= 8 && n_agg >= 1 && n_agg <= 16 && i < n_agg * b);
        assert!(block_aggregate_count(n_agg * b, b) == Some(n_agg));
        let Some(a) = block_aggregate_of(i, b, n_agg) else {
            panic!("every cell below n_agg * b belongs to a node");
        };
        assert!(a < n_agg && a * b <= i && i < a * b + b);
        assert!(block_member(a, i - a * b, b, n_agg) == Some(i));
    }

    /// [`block_member`] never panics and decomposes its cell as `a * b + k` with `k < b` and
    /// `a < n_agg` (8-bit operands; the `cell < n_agg * b` bound is the Creusot `C27` proof).
    #[kani::proof]
    fn check_block_member_overflow_free() {
        let a = usize::from(kani::any::<u8>());
        let k = usize::from(kani::any::<u8>());
        let b = usize::from(kani::any::<u8>());
        let n_agg = usize::from(kani::any::<u8>());
        if let Some(cell) = block_member(a, k, b, n_agg) {
            assert!(k < b && a < n_agg && cell >= k && cell - k == a * b);
        }
    }

    /// `C33`: arbitrary 3-node variable-size CSR partition builds a valid total inverse map and
    /// round-trips without panicking (`CBMC` bounded verification).
    #[kani::proof]
    #[kani::unwind(8)]
    fn kani_verify_c33_variable_partition() {
        let s0 = usize::from(kani::any::<u8>()) % 2 + 1;
        let s1 = usize::from(kani::any::<u8>()) % 2 + 1;
        let s2 = usize::from(kani::any::<u8>()) % 2 + 1;
        let indptr = [0, s0, s0 + s1, s0 + s1 + s2];
        let n_cells = indptr[3];
        assert!(validate_node_indptr(n_cells, 3, &indptr));
        let mut c2n = [0_usize; 6];
        assert!(build_cell_to_node(n_cells, 3, &indptr, &mut c2n[..n_cells]));
        assert!(validate_cell_to_node(n_cells, 3, &indptr, &c2n[..n_cells]));
        let c = usize::from(kani::any::<u8>());
        if c < n_cells {
            let a = partition_node_of(&c2n[..n_cells], &indptr, n_cells, 3, c).unwrap();
            let (lo, hi) = partition_node_slice(&indptr, n_cells, 3, a).unwrap();
            assert!(lo <= c && c < hi && hi <= n_cells);
        } else {
            assert!(partition_node_of(&c2n[..n_cells], &indptr, n_cells, 3, c).is_none());
        }
        assert!(partition_node_slice(&indptr, n_cells, 3, 3).is_none());
    }
}

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn c33_variable_partition_validates_and_roundtrips() {
        // Simulates mixed Hex1(1), Tri1(6), Scp31(55), Mox271(331) nodes.
        let sizes = [1_usize, 6, 55, 331, 6, 1];
        let mut indptr = std::vec![0_usize];
        for s in sizes {
            indptr.push(indptr.last().unwrap() + s);
        }
        let n_cells = *indptr.last().unwrap();
        let n_nodes = sizes.len();
        assert!(validate_node_indptr(n_cells, n_nodes, &indptr));
        let mut c2n = std::vec![0_usize; n_cells];
        assert!(build_cell_to_node(n_cells, n_nodes, &indptr, &mut c2n));
        assert!(validate_cell_to_node(n_cells, n_nodes, &indptr, &c2n));

        for (a, &sz) in sizes.iter().enumerate() {
            let (s, e) = partition_node_slice(&indptr, n_cells, n_nodes, a).unwrap();
            assert_eq!(e - s, sz);
            for c in s..e {
                assert_eq!(
                    partition_node_of(&c2n, &indptr, n_cells, n_nodes, c),
                    Some(a)
                );
            }
        }
        assert_eq!(
            partition_node_slice(&indptr, n_cells, n_nodes, n_nodes),
            None
        );
        assert_eq!(
            partition_node_of(&c2n, &indptr, n_cells, n_nodes, n_cells),
            None
        );

        // Reject invalid indptr cases.
        assert!(!validate_node_indptr(n_cells, 0, &[0]));
        assert!(!validate_node_indptr(n_cells, n_nodes, &indptr[..n_nodes]));
        let mut empty_node = indptr.clone();
        empty_node[2] = empty_node[1];
        assert!(!validate_node_indptr(n_cells, n_nodes, &empty_node));
        assert!(!validate_node_indptr(n_cells + 1, n_nodes, &indptr));
        assert!(!validate_cell_to_node(
            n_cells,
            n_nodes,
            &indptr,
            &c2n[..n_cells - 1]
        ));
        let mut bad_c2n = c2n.clone();
        bad_c2n[0] = 1;
        assert!(!validate_cell_to_node(n_cells, n_nodes, &indptr, &bad_c2n));
    }

    #[test]
    fn block_aggregation_is_total_contiguous_and_round_trips() {
        assert_eq!(block_aggregate_count(0, 6), None);
        assert_eq!(block_aggregate_count(13, 6), None);
        assert_eq!(block_aggregate_count(12, 0), None);
        for b in 1_usize..9 {
            for n_agg in 1_usize..20 {
                let n = n_agg * b;
                assert_eq!(block_aggregate_count(n, b), Some(n_agg));
                for i in 0..n {
                    let a = block_aggregate_of(i, b, n_agg).unwrap();
                    let k = i - a * b;
                    assert!(k < b);
                    assert_eq!(block_member(a, k, b, n_agg), Some(i));
                }
                assert_eq!(block_aggregate_of(n, b, n_agg), None);
                assert_eq!(block_member(n_agg, 0, b, n_agg), None);
                assert_eq!(block_member(0, b, b, n_agg), None);
            }
        }
        assert_eq!(block_member(0, 0, 2, usize::MAX), None);
    }
}
