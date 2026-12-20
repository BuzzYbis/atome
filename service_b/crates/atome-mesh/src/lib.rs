// SPDX-License-Identifier: MIT

//! Unified polyhedral cell-face mesh and thermal expansion (`RZ`, `Hex2D`, `HexZ`).
//!
//! Defines the [`GeometryEngine`] contract shared by `RzMesh`, `Hex2dMesh`, `HexZMesh`,
//! `PinCutoutHex2dMesh`, and `PinCutoutHexZMesh`. Every mesh enforces finite positive cell
//! metrics, unique undirected interior face pairs, and Creusot-proved `C4` graph/CSR
//! invariants (`validate_mesh_graph`, `validate_cell_face_refs`), with idempotent
//! cold-reference thermal expansion verified by `verify_expansion_topology_preserved`.

use std::collections::HashSet;

use atome_data::VtkGeometryData;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
use atome_kernel::graph::{
    BOUNDARY_NEIGHBOR, validate_cell_face_refs, validate_mesh_graph,
    verify_expansion_topology_preserved,
};

pub mod error;
pub mod hex;
pub mod pin_cutout;
pub mod rz;
pub use error::{MeshError, Result as MeshResult};

pub use hex::{
    AxialCoord, AxialZoneKind, Hex2dMesh, HexSubdivision, HexZMesh, SpxRegionIndices,
    build_core_regions_3d, build_superphenix_axial_z_edges, hex_ring_coords,
    hex_sector120_coords,
};
pub use pin_cutout::{
    CutoutCellRole, CutoutClusterPreset, CutoutKind, CutoutSaInfo, CutoutZoneRegionIds,
    PinCutoutHex2dMesh, PinCutoutHexZMesh, build_cutout_regions_3d,
    build_spx_cutout_cluster,
};
pub use rz::RzMesh;

// - constants section                                                                - //

/// Human-readable crate identifier returned by CLI diagnostics.
pub const CRATE_NAME: &str = "atome-mesh";

// - types section                                                                    - //

/// Tuple `(volumes, centroids, faces)` returned by internal mesh geometry builders.
pub(crate) type BuiltMeshGeom = (Vec<f64>, Vec<[f64; 3]>, Vec<FaceDescriptor>);

// - enumerations section                                                             - //

/// Neutronic boundary condition assigned to exterior mesh faces.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundaryCond {
    /// Group-wise Marshak albedo reflection `[G]` (`0 = vacuum`, `1 = fully reflective`).
    Albedo(Vec<f64>),
    /// Homogeneous zero-flux Dirichlet exterior boundary condition.
    DirichletZero,
    /// Prescribed outward normal flux `[G]` for manufactured-solution (`MMS`) verification.
    MmsFlux(Vec<f64>),
}

/// Topological classification of a mesh face relative to its `owner` cell.
#[derive(Clone, Debug, PartialEq)]
pub enum FaceKind {
    /// Shared interior interface between `owner` and `neighbor`.
    Interior {
        /// Neighboring cell index `< num_cells`.
        neighbor: usize,
        /// Orthogonal distance from face centroid to `neighbor` cell centroid `[cm]`.
        d_neighbor_cm: f64,
    },
    /// Exterior domain boundary face carrying a [`BoundaryCond`].
    Boundary(BoundaryCond),
}

// - structures section                                                               - //

/// Oriented mesh face metric and adjacency descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceDescriptor {
    /// Owning cell index `< num_cells`.
    pub owner: usize,
    /// Interior connectivity or exterior boundary condition.
    pub kind: FaceKind,
    /// Face area in `3D` or edge length in `2D` (`[cm^2]` / `[cm]`).
    pub area_cm2: f64,
    /// Orthogonal distance from face centroid to `owner` cell centroid `[cm]`.
    pub d_owner_cm: f64,
    /// Geometric centroid `[x, y, z]` `[cm]`.
    pub center_cm: [f64; 3],
}

// - traits section                                                                   - //

/// Unified finite-volume geometry contract (`RZ`, `Hex2D`, `HexZ`) for transport & depletion.
pub trait GeometryEngine: Send + Sync {
    // required functions
    /// Total number of finite-volume control cells.
    fn num_cells(&self) -> usize;
    /// Cell volumes (`[cm^3]` in 3D, `[cm^2]` in 2D) of length `num_cells()`.
    fn cell_volumes(&self) -> &[f64];
    /// Cell centroids `[x, y, z]` `[cm]` of length `num_cells()`.
    fn cell_centroids(&self) -> &[[f64; 3]];
    /// Material region indices matching bundle `region_ids`, of length `num_cells()`.
    fn cell_regions(&self) -> &[usize];
    /// Oriented interior and exterior boundary faces.
    fn faces(&self) -> &[FaceDescriptor];
    /// Mutable access to mesh faces (used for per-face boundary assignments).
    fn faces_mut(&mut self) -> &mut [FaceDescriptor];
    /// Optional transverse axial buckling `B_z^2` `[cm^-2]` for 2D planar models.
    fn axial_buckling_sq(&self) -> Option<f64>;
    /// Natural contiguous coarse-mesh spatial aggregation block size (`C27`), e.g. `cells_per_hex()`
    /// (`6 k^2` triangles per hexagon-layer) on `Tri(k)` hexagonal meshes and `1` otherwise.
    fn cmfd_spatial_block(&self) -> usize {
        1
    }
    /// Idempotent update relative to immutable cold reference geometry.
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` on non-physical strains (`<= -1`) or broken topology.
    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]) -> Result<(), MeshError>;
    /// Exports pure VTK unstructured geometry ready for `atome-viz`.
    fn export_vtk_geometry(&self) -> VtkGeometryData;

    /// Verifies cell-face graph invariants via Creusot-proved `atome_kernel::graph::validate_mesh_graph`.
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` if any metric, index bound, or Creusot `C4` graph check fails.
    fn validate_topology(&self) -> Result<(), MeshError> {
        let n_cells = self.num_cells();
        // `u32::MAX` is reserved as `BOUNDARY_NEIGHBOR` sentinel in the C4 face graph.
        if n_cells >= u32_to_usize(u32::MAX) {
            return Err(MeshError::InvalidGeometry(
                "mesh n_cells exceeds u32::MAX - 1".to_string(),
            ));
        }
        let volumes = self.cell_volumes();
        let centroids = self.cell_centroids();
        let regions = self.cell_regions();
        if volumes.len() != n_cells
            || centroids.len() != n_cells
            || regions.len() != n_cells
        {
            return Err(MeshError::InvalidGeometry(
                "mesh cell array lengths mismatch num_cells".to_string(),
            ));
        }
        if volumes.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(MeshError::InvalidGeometry(
                "mesh contains non-finite or non-positive cell volume".to_string(),
            ));
        }
        if centroids
            .iter()
            .any(|c| c.iter().any(|&coord| !coord.is_finite()))
        {
            return Err(MeshError::InvalidGeometry(
                "mesh contains non-finite cell centroid".to_string(),
            ));
        }

        let faces = self.faces();
        let (owners, neighbors) = extract_face_graph(faces)?;
        let mut seen_interior_pairs = HashSet::new();
        let mut cell_face_lists = vec![Vec::new(); n_cells];

        for (f_idx, f) in faces.iter().enumerate() {
            if !f.area_cm2.is_finite()
                || f.area_cm2 < 0.0
                || !f.d_owner_cm.is_finite()
                || f.d_owner_cm <= 0.0
                || f.center_cm.iter().any(|&c| !c.is_finite())
            {
                return Err(MeshError::InvalidGeometry(format!(
                    "face {f_idx} has invalid geometry metrics"
                )));
            }
            if f.owner >= n_cells {
                return Err(MeshError::InvalidGeometry(format!(
                    "face {f_idx} owner {} >= n_cells ({n_cells})",
                    f.owner
                )));
            }
            cell_face_lists[f.owner].push(u32::try_from(f_idx).map_err(|_| {
                MeshError::InvalidGeometry("face index exceeds u32".to_string())
            })?);
            if let FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } = &f.kind
            {
                if !d_neighbor_cm.is_finite() || *d_neighbor_cm <= 0.0 {
                    return Err(MeshError::InvalidGeometry(format!(
                        "interior face {f_idx} has invalid d_neighbor_cm={d_neighbor_cm}"
                    )));
                }
                if *neighbor >= n_cells {
                    return Err(MeshError::InvalidGeometry(format!(
                        "face {f_idx} neighbor {neighbor} >= n_cells ({n_cells})"
                    )));
                }
                let o = owners[f_idx];
                let nb = neighbors[f_idx];
                // Canonical undirected key rejects duplicate interior faces in either orientation.
                let pair = if o < nb { (o, nb) } else { (nb, o) };
                if !seen_interior_pairs.insert(pair) {
                    return Err(MeshError::InvalidGeometry(format!(
                        "duplicate interior face between cells {} and {}",
                        pair.0, pair.1
                    )));
                }
                cell_face_lists[*neighbor].push(u32::try_from(f_idx).map_err(|_| {
                    MeshError::InvalidGeometry("face index exceeds u32".to_string())
                })?);
            }
        }
        if !validate_mesh_graph(n_cells, &owners, &neighbors) {
            return Err(MeshError::InvalidGeometry(
                "mesh face graph failed Creusot C4 topology check".to_string(),
            ));
        }

        let mut cell_face_indptr = Vec::with_capacity(n_cells + 1);
        let mut cell_face_ids = Vec::with_capacity(faces.len() * 2);
        cell_face_indptr.push(0_u32);
        for flist in cell_face_lists {
            cell_face_ids.extend_from_slice(&flist);
            let end_u32 = u32::try_from(cell_face_ids.len()).map_err(|_| {
                MeshError::InvalidGeometry("cell_face_ids exceeds u32".to_string())
            })?;
            cell_face_indptr.push(end_u32);
        }
        if !validate_cell_face_refs(
            n_cells,
            faces.len(),
            &cell_face_indptr,
            &cell_face_ids,
        ) {
            return Err(MeshError::InvalidGeometry(
                "mesh cell-face CSR failed Creusot C4 check".to_string(),
            ));
        }
        Ok(())
    }
}

// - functions section                                                                - //

/// Packs face descriptors into parallel `u32` `(owners, neighbors)` arrays for Creusot `C4`
/// checks, encoding exterior boundary faces with `BOUNDARY_NEIGHBOR`.
pub(crate) fn extract_face_graph(
    faces: &[FaceDescriptor],
) -> Result<(Vec<u32>, Vec<u32>), MeshError> {
    let mut owners = Vec::with_capacity(faces.len());
    let mut neighbors = Vec::with_capacity(faces.len());
    let max_cell = u32_to_usize(u32::MAX);
    for f in faces {
        if f.owner >= max_cell {
            return Err(MeshError::InvalidGeometry(
                "face owner exceeds u32::MAX - 1".to_string(),
            ));
        }
        owners.push(usize_to_u32(f.owner)?);
        match &f.kind {
            FaceKind::Interior { neighbor, .. } => {
                if *neighbor >= max_cell {
                    return Err(MeshError::InvalidGeometry(
                        "face neighbor exceeds u32::MAX - 1".to_string(),
                    ));
                }
                neighbors.push(usize_to_u32(*neighbor)?);
            }
            FaceKind::Boundary(_) => neighbors.push(BOUNDARY_NEIGHBOR),
        }
    }
    Ok((owners, neighbors))
}

/// Verifies that thermal expansion preserved face count, owner IDs, and neighbor IDs
/// via Creusot-proved `C4` `verify_expansion_topology_preserved`.
pub(crate) fn check_expansion_preserved(
    n_cells: usize,
    faces_before: &[FaceDescriptor],
    faces_after: &[FaceDescriptor],
) -> Result<(), MeshError> {
    let (owners_before, neighbors_before) = extract_face_graph(faces_before)?;
    let (owners_after, neighbors_after) = extract_face_graph(faces_after)?;
    if !verify_expansion_topology_preserved(
        n_cells,
        &owners_before,
        &neighbors_before,
        &owners_after,
        &neighbors_after,
    ) {
        return Err(MeshError::InvalidGeometry(
            "apply_expansion violated Creusot C4 topology preservation".to_string(),
        ));
    }
    Ok(())
}

/// Smoke link check exercising `atome-kernel` linkage.
#[must_use]
pub fn smoke_link() -> u32 {
    atome_kernel::smoke_checked_add(1, 0)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn rz_mesh_volumes_expansion_idempotence_and_vtk() {
        let mut rz = RzMesh::new(
            vec![0.0, 5.0, 10.0],
            vec![0.0, 10.0, 30.0],
            vec![0, 1, 0, 1],
            BoundaryCond::DirichletZero,
        )
        .expect("rz mesh");
        assert_eq!(rz.num_cells(), 4);
        assert!(rz.validate_topology().is_ok());

        let total_vol: f64 = rz.cell_volumes().iter().sum();
        let expected = PI * 100.0 * 30.0;
        assert!((total_vol - expected).abs() < 1e-10);

        let before_faces: Vec<(usize, Option<usize>)> = rz
            .faces()
            .iter()
            .map(|f| {
                let n = match f.kind {
                    FaceKind::Interior { neighbor, .. } => Some(neighbor),
                    FaceKind::Boundary(_) => None,
                };
                (f.owner, n)
            })
            .collect();

        // Apply expansion twice with same strains -> idempotent!
        rz.apply_expansion(0.02, &[0.01, 0.03]).expect("expand 1");
        let vols_1 = rz.cell_volumes().to_vec();
        rz.apply_expansion(0.02, &[0.01, 0.03]).expect("expand 2");
        assert_eq!(vols_1, rz.cell_volumes());
        assert!(rz.validate_topology().is_ok());

        let after_faces: Vec<(usize, Option<usize>)> = rz
            .faces()
            .iter()
            .map(|f| {
                let n = match f.kind {
                    FaceKind::Interior { neighbor, .. } => Some(neighbor),
                    FaceKind::Boundary(_) => None,
                };
                (f.owner, n)
            })
            .collect();
        assert_eq!(before_faces, after_faces);

        let expanded_vol: f64 = rz.cell_volumes().iter().sum();
        let expected_exp = PI * (10.2_f64).powi(2) * (10.0 * 1.01 + 20.0 * 1.03);
        assert!((expanded_vol - expected_exp).abs() < 1e-9);

        let vtk = rz.export_vtk_geometry();
        assert_eq!(vtk.points.len(), 9);
        assert_eq!(vtk.cell_types, vec![9, 9, 9, 9]);
        assert_eq!(vtk.offsets, vec![4, 8, 12, 16]);
    }

    #[test]
    fn hex2d_and_hexz_volumes_topology_and_vtk() {
        let coords = hex_ring_coords(1);
        assert_eq!(coords.len(), 7);
        let regions: Vec<usize> = coords
            .iter()
            .map(|c| usize::from(!(c.q == 0 && c.r == 0)))
            .collect();
        let pitch = 17.99_f64;
        let sqrt3 = 3.0_f64.sqrt();
        let hex_area = 0.5 * sqrt3 * pitch * pitch;

        for sub in [
            HexSubdivision::Hex1,
            HexSubdivision::Tri(1),
            HexSubdivision::Tri(2),
        ] {
            let mut h2d = Hex2dMesh::new(
                &coords,
                &regions,
                pitch,
                sub,
                Some(1e-4),
                BoundaryCond::DirichletZero,
            )
            .expect("hex2d");
            assert!(h2d.validate_topology().is_ok());
            let total_area: f64 = h2d.cell_volumes().iter().sum();
            assert!((total_area - 7.0 * hex_area).abs() < 1e-8);
            assert_eq!(h2d.axial_buckling_sq(), Some(1e-4));

            h2d.apply_expansion(0.01, &[0.0]).expect("expand hex2d");
            let exp_area: f64 = h2d.cell_volumes().iter().sum();
            assert!((exp_area - 7.0 * hex_area * 1.01 * 1.01).abs() < 1e-8);
            assert!(h2d.validate_topology().is_ok());

            let vtk2 = h2d.export_vtk_geometry();
            assert_eq!(vtk2.cell_types.len(), h2d.num_cells());

            let hz = HexZMesh::new(
                Hex2dMesh::new(
                    &coords,
                    &regions,
                    pitch,
                    sub,
                    None,
                    BoundaryCond::DirichletZero,
                )
                .unwrap(),
                vec![0.0, 50.0, 100.0],
                None,
                BoundaryCond::DirichletZero,
            )
            .expect("hexz");
            assert!(hz.validate_topology().is_ok());
            assert_eq!(hz.num_cells(), 2 * h2d.num_cells());
            let total_vol: f64 = hz.cell_volumes().iter().sum();
            assert!((total_vol - 7.0 * hex_area * 100.0).abs() < 1e-6);

            let vtk3 = hz.export_vtk_geometry();
            assert_eq!(vtk3.cell_types.len(), hz.num_cells());
            match sub {
                HexSubdivision::Hex1 => {
                    assert!(vtk3.cell_types.iter().all(|&t| t == 16));
                }
                HexSubdivision::Tri(_) => {
                    assert!(vtk3.cell_types.iter().all(|&t| t == 13));
                }
            }
        }
    }
}
