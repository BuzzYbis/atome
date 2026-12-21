// SPDX-License-Identifier: MIT

//! Creusot-verified unified cell-face mesh graph invariants (Milestone 2, `C4`).
//!
//! Defines the `mesh_graph_valid` predicate ensuring owner/neighbor indices stay strictly
//! below `n_cells < u32::MAX`, interior faces connect distinct cells, and boundary faces use
//! [`BOUNDARY_NEIGHBOR`], paired with an `O(n_faces)` runtime validator.

use creusot_std::prelude::*;

#[cfg(creusot)]
use crate::csr::csr_valid;
use crate::csr::validate_csr;

// - constants section                                                                - //

/// Sentinel `neighbor` value marking a boundary face (no adjacent neighbor cell).
pub const BOUNDARY_NEIGHBOR: u32 = u32::MAX;

// - functions section                                                                - //

/// Logic predicate asserting that every face's `owner` and `neighbor` indices are in bounds,
/// interior faces connect two distinct cells (`owner != neighbor`), and `n_cells < u32::MAX`.
#[logic(open)]
pub fn mesh_graph_valid(n_cells: Int, owners: Seq<u32>, neighbors: Seq<u32>) -> bool {
    pearlite! {
        0 <= n_cells
            && n_cells < u32::MAX@
            && owners.len() == neighbors.len()
            && (forall<f: Int> 0 <= f && f < owners.len() ==>
                owners[f]@ < n_cells
                    && (neighbors[f]@ == u32::MAX@
                        || (neighbors[f]@ < n_cells && neighbors[f]@ != owners[f]@)))
    }
}

/// Validates oriented face connectivity in `O(n_faces)` and proves equivalence to `mesh_graph_valid`.
#[requires(n_cells@ < u32::MAX@)]
#[ensures(result == mesh_graph_valid(n_cells@, owners@, neighbors@))]
#[must_use]
#[allow(
    clippy::as_conversions,
    reason = "Creusot Coma proof session requires direct u32-to-usize widening casts"
)]
pub fn validate_mesh_graph(n_cells: usize, owners: &[u32], neighbors: &[u32]) -> bool {
    let nf = owners.len();
    if neighbors.len() != nf {
        return false;
    }
    let mut f: usize = 0;
    #[invariant(f@ <= nf@)]
    #[invariant(forall<j: Int> 0 <= j && j < f@ ==>
        owners@[j]@ < n_cells@
            && (neighbors@[j]@ == u32::MAX@
                || (neighbors@[j]@ < n_cells@ && neighbors@[j]@ != owners@[j]@)))]
    #[variant(nf@ - f@)]
    while f < nf {
        let own = owners[f] as usize;
        if own >= n_cells {
            return false;
        }
        let neigh_u32 = neighbors[f];
        if neigh_u32 != BOUNDARY_NEIGHBOR {
            let neigh = neigh_u32 as usize;
            if neigh >= n_cells || neigh == own {
                return false;
            }
        }
        f += 1;
    }
    true
}

/// Logic predicate asserting every cell's face reference list points within `[0, n_faces)`.
#[logic(open)]
pub fn cell_face_refs_valid(
    n_cells: Int,
    n_faces: Int,
    cell_face_indptr: Seq<u32>,
    cell_face_indices: Seq<u32>,
) -> bool {
    pearlite! { csr_valid(n_cells, n_faces, cell_face_indptr, cell_face_indices) }
}

/// Validates cell-to-face CSR incidence arrays in `O(n_cells + nnz)`.
#[requires(n_cells@ < usize::MAX@)]
#[requires(n_faces@ <= u32::MAX@)]
#[ensures(result == cell_face_refs_valid(n_cells@, n_faces@, cell_face_indptr@, cell_face_indices@))]
#[must_use]
pub fn validate_cell_face_refs(
    n_cells: usize,
    n_faces: usize,
    cell_face_indptr: &[u32],
    cell_face_indices: &[u32],
) -> bool {
    validate_csr(n_cells, n_faces, cell_face_indptr, cell_face_indices)
}

/// Ghost lemma proving metric-only thermal expansion (`n_cells`, `owners`, `neighbors` unchanged)
/// preserves `mesh_graph_valid`.
#[logic]
#[requires(mesh_graph_valid(n_cells, owners_before, neighbors_before))]
#[requires(owners_after == owners_before && neighbors_after == neighbors_before)]
#[ensures(mesh_graph_valid(n_cells, owners_after, neighbors_after))]
pub fn expansion_preserves_mesh_graph(
    n_cells: Int,
    owners_before: Seq<u32>,
    neighbors_before: Seq<u32>,
    owners_after: Seq<u32>,
    neighbors_after: Seq<u32>,
) {
}

/// Executable expansion topology preservation guard for `RzMesh`/`Hex2dMesh`/`HexZMesh::apply_expansion`.
#[requires(n_cells@ < u32::MAX@)]
#[ensures(result == (owners_after@ == owners_before@
    && neighbors_after@ == neighbors_before@
    && mesh_graph_valid(n_cells@, owners_after@, neighbors_after@)))]
#[must_use]
pub fn verify_expansion_topology_preserved(
    n_cells: usize,
    owners_before: &[u32],
    neighbors_before: &[u32],
    owners_after: &[u32],
    neighbors_after: &[u32],
) -> bool {
    let nf = owners_before.len();
    if owners_after.len() != nf
        || neighbors_before.len() != nf
        || neighbors_after.len() != nf
    {
        return false;
    }
    let mut i: usize = 0;
    #[invariant(i@ <= nf@)]
    #[invariant(forall<j: Int> 0 <= j && j < i@ ==>
        owners_after@[j] == owners_before@[j]
            && neighbors_after@[j] == neighbors_before@[j])]
    #[variant(nf@ - i@)]
    while i < nf {
        if owners_after[i] != owners_before[i]
            || neighbors_after[i] != neighbors_before[i]
        {
            return false;
        }
        i += 1;
    }
    proof_assert! {
        owners_after@.ext_eq(owners_before@) && neighbors_after@.ext_eq(neighbors_before@)
    };
    validate_mesh_graph(n_cells, owners_after, neighbors_after)
}
