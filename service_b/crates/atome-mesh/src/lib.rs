// SPDX-License-Identifier: MIT

//! Unified polyhedral cell-face mesh and thermal expansion (`RZ`, `Hex2D`, `HexZ`).
//!
//! Defines the [`GeometryEngine`] contract shared by `RzMesh`, `Hex2dMesh`, `HexZMesh`,
//! `PinCutoutHex2dMesh`, and `PinCutoutHexZMesh`. Every mesh enforces finite positive cell
//! metrics, unique undirected interior face pairs, and Creusot-proved `C4` graph/CSR
//! invariants (`validate_mesh_graph`, `validate_cell_face_refs`), with idempotent
//! cold-reference thermal expansion verified by `verify_expansion_topology_preserved`.

use std::collections::HashSet;
use std::sync::Arc;

use atome_data::VtkGeometryData;
use atome_kernel::cast::{u32_to_usize, usize_to_u32};
#[cfg(test)]
use atome_kernel::graph::verify_expansion_topology_preserved;
use atome_kernel::graph::{
    BOUNDARY_NEIGHBOR, validate_cell_face_refs, validate_mesh_graph,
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
    /// Marshak vacuum boundary condition (`alpha = 0` for every group; zero heap allocation).
    Vacuum,
    /// Fully reflective symmetry boundary condition (`alpha = 1` for every group; zero heap allocation).
    Reflective,
    /// Group-wise Marshak albedo reflection `[G]` (`0 = vacuum`, `1 = fully reflective`), shared via `Arc`.
    Albedo(Arc<[f64]>),
    /// Homogeneous zero-flux Dirichlet exterior boundary condition.
    DirichletZero,
    /// Prescribed outward normal flux `[G]` for manufactured-solution (`MMS`) verification, shared via `Arc`.
    MmsFlux(Arc<[f64]>),
}

impl BoundaryCond {
    // constructors

    /// Constructs a shared group-wise Marshak albedo boundary condition (`Arc<[f64]>`).
    #[must_use]
    pub fn albedo(alphas: impl Into<Arc<[f64]>>) -> Self {
        Self::Albedo(alphas.into())
    }

    /// Constructs a shared prescribed outward normal flux boundary condition (`Arc<[f64]>`).
    #[must_use]
    pub fn mms_flux(vals: impl Into<Arc<[f64]>>) -> Self {
        Self::MmsFlux(vals.into())
    }

    // functions

    /// Returns the Marshak albedo for energy group `group` (`0.0` for [`Self::Vacuum`],
    /// `1.0` for [`Self::Reflective`], or `alphas[group]` for [`Self::Albedo`]).
    #[must_use]
    pub fn marshak_albedo(&self, group: usize) -> Option<f64> {
        match self {
            Self::Vacuum => Some(0.0),
            Self::Reflective => Some(1.0),
            Self::Albedo(alphas) => alphas.get(group).copied(),
            Self::DirichletZero | Self::MmsFlux(_) => None,
        }
    }

    /// Returns `true` when this boundary condition is vacuum (`Vacuum` or all-zero `Albedo`).
    #[must_use]
    pub fn is_vacuum(&self) -> bool {
        match self {
            Self::Vacuum => true,
            Self::Albedo(a) => !a.is_empty() && a.iter().all(|&v| v.abs() < 1.0e-12),
            Self::Reflective | Self::DirichletZero | Self::MmsFlux(_) => false,
        }
    }

    /// Returns `true` when this boundary condition is reflective (`Reflective` or all-one `Albedo`).
    #[must_use]
    pub fn is_reflective(&self) -> bool {
        match self {
            Self::Reflective => true,
            Self::Albedo(a) => {
                !a.is_empty() && a.iter().all(|&v| (v - 1.0).abs() < 1.0e-12)
            }
            Self::Vacuum | Self::DirichletZero | Self::MmsFlux(_) => false,
        }
    }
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
            return Err(MeshError::Topology(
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
        let mut seen_interior_pairs = HashSet::with_capacity(faces.len());
        let mut counts = vec![0_usize; n_cells];

        for (f_idx, f) in faces.iter().enumerate() {
            if !f.area_cm2.is_finite()
                || f.area_cm2 <= 0.0
                || !f.d_owner_cm.is_finite()
                || f.d_owner_cm <= 0.0
                || f.center_cm.iter().any(|&c| !c.is_finite())
            {
                return Err(MeshError::InvalidGeometry(format!(
                    "face {f_idx} has invalid geometry metrics"
                )));
            }
            if f.owner >= n_cells {
                return Err(MeshError::Topology(format!(
                    "face {f_idx} owner {} >= n_cells ({n_cells})",
                    f.owner
                )));
            }
            u32::try_from(f_idx)
                .map_err(|_| MeshError::Topology("face index exceeds u32".to_string()))?;
            counts[f.owner] += 1;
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
                    return Err(MeshError::Topology(format!(
                        "face {f_idx} neighbor {neighbor} >= n_cells ({n_cells})"
                    )));
                }
                let o = owners[f_idx];
                let nb = neighbors[f_idx];
                // Canonical undirected key rejects duplicate interior faces in either orientation.
                let pair = if o < nb { (o, nb) } else { (nb, o) };
                if !seen_interior_pairs.insert(pair) {
                    return Err(MeshError::Topology(format!(
                        "duplicate interior face between cells {} and {}",
                        pair.0, pair.1
                    )));
                }
                counts[*neighbor] += 1;
            }
        }
        if !validate_mesh_graph(n_cells, &owners, &neighbors) {
            return Err(MeshError::Topology(
                "mesh face graph failed Creusot C4 topology check".to_string(),
            ));
        }

        let (cell_face_indptr, cell_face_ids) =
            build_cell_face_csr(n_cells, faces, &counts)?;
        if !validate_cell_face_refs(
            n_cells,
            faces.len(),
            &cell_face_indptr,
            &cell_face_ids,
        ) {
            return Err(MeshError::Topology(
                "mesh cell-face CSR failed Creusot C4 check".to_string(),
            ));
        }
        Ok(())
    }
}

// - functions section                                                                - //

/// Builds the cell-to-face incidence CSR from pre-counted per-cell degrees in two linear passes.
fn build_cell_face_csr(
    n_cells: usize,
    faces: &[FaceDescriptor],
    counts: &[usize],
) -> Result<(Vec<u32>, Vec<u32>), MeshError> {
    let mut cell_face_indptr = Vec::with_capacity(n_cells + 1);
    cell_face_indptr.push(0_u32);
    let mut total_inc = 0_usize;
    for &c in counts {
        total_inc = total_inc.checked_add(c).ok_or_else(|| {
            MeshError::Topology("cell_face_ids count overflow".to_string())
        })?;
        let end_u32 = u32::try_from(total_inc)
            .map_err(|_| MeshError::Topology("cell_face_ids exceeds u32".to_string()))?;
        cell_face_indptr.push(end_u32);
    }
    let mut cell_face_ids = vec![0_u32; total_inc];
    let mut cursor = cell_face_indptr[..n_cells].to_vec();
    for (f_idx, f) in faces.iter().enumerate() {
        let f_u32 = u32::try_from(f_idx)
            .map_err(|_| MeshError::Topology("face index exceeds u32".to_string()))?;
        let p_own = u32_to_usize(cursor[f.owner]);
        cell_face_ids[p_own] = f_u32;
        cursor[f.owner] += 1;
        if let FaceKind::Interior { neighbor, .. } = &f.kind {
            let p_nei = u32_to_usize(cursor[*neighbor]);
            cell_face_ids[p_nei] = f_u32;
            cursor[*neighbor] += 1;
        }
    }
    Ok((cell_face_indptr, cell_face_ids))
}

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
#[cfg(test)]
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
        return Err(MeshError::Expansion(
            "apply_expansion violated Creusot C4 topology preservation".to_string(),
        ));
    }
    Ok(())
}

/// Summary bounds `(min_vol, max_vol, min_area, max_area)` from a validated
/// 2D planar radial expansion, used to pre-flight 3D extruded expansions with zero allocations.
pub(crate) struct PlanarExpansionBounds {
    pub(crate) min_vol: f64,
    pub(crate) max_vol: f64,
    pub(crate) min_area: f64,
    pub(crate) max_area: f64,
}

/// Pre-flight read-only validation of planar radial expansion `s = 1 + eps_r` against immutable
/// cold-reference arrays (zero allocations; guarantees rollback safety before in-place mutation).
#[allow(
    clippy::too_many_arguments,
    reason = "borrows immutable cold-reference SoA arrays without copying"
)]
pub(crate) fn validate_planar_expansion(
    mesh_name: &str,
    eps_r: f64,
    eps_z: &[f64],
    cold_pitch_cm: f64,
    cold_points_2d: &[[f64; 2]],
    cold_volumes: &[f64],
    cold_centroids: &[[f64; 3]],
    faces: &[FaceDescriptor],
    cold_face_areas: &[f64],
    cold_face_d_owner: &[f64],
    cold_face_d_neighbor: &[Option<f64>],
    cold_face_centers: &[[f64; 3]],
) -> Result<PlanarExpansionBounds, MeshError> {
    if !eps_r.is_finite() || eps_r <= -1.0 {
        return Err(MeshError::Expansion(format!(
            "invalid radial strain eps_r={eps_r}"
        )));
    }
    if eps_z.iter().any(|&e| !e.is_finite() || e <= -1.0) {
        return Err(MeshError::Expansion(
            "eps_z contains invalid strain <= -1.0 or non-finite".to_string(),
        ));
    }
    let s = 1.0 + eps_r;
    let s2 = s * s;
    let new_pitch = cold_pitch_cm * s;
    if !new_pitch.is_finite() || new_pitch <= 0.0 {
        return Err(MeshError::Expansion(format!(
            "expanded {mesh_name} pitch_cm underflowed/overflowed"
        )));
    }
    if cold_points_2d
        .iter()
        .any(|p| !(p[0] * s).is_finite() || !(p[1] * s).is_finite())
        || cold_centroids.iter().any(|c| {
            !(c[0] * s).is_finite() || !(c[1] * s).is_finite() || !c[2].is_finite()
        })
    {
        return Err(MeshError::Expansion(format!(
            "expanded {mesh_name} coordinates became non-finite"
        )));
    }
    let mut min_vol_2d = f64::INFINITY;
    let mut max_vol_2d = 0.0_f64;
    for &v0 in cold_volumes {
        let v = v0 * s2;
        if !v.is_finite() || v <= 0.0 {
            return Err(MeshError::Expansion(format!(
                "expanded {mesh_name} volume became non-finite or non-positive"
            )));
        }
        min_vol_2d = min_vol_2d.min(v);
        max_vol_2d = max_vol_2d.max(v);
    }
    let mut min_area_2d = f64::INFINITY;
    let mut max_area_2d = 0.0_f64;
    for (f_idx, f) in faces.iter().enumerate() {
        let a = cold_face_areas[f_idx] * s;
        let d_own = cold_face_d_owner[f_idx] * s;
        let c0 = cold_face_centers[f_idx];
        if !a.is_finite()
            || a <= 0.0
            || !d_own.is_finite()
            || d_own <= 0.0
            || !(c0[0] * s).is_finite()
            || !(c0[1] * s).is_finite()
            || !c0[2].is_finite()
        {
            return Err(MeshError::Expansion(format!(
                "expanded {mesh_name} face metric became non-finite or non-positive"
            )));
        }
        if matches!(f.kind, FaceKind::Interior { .. }) {
            let dn0 = cold_face_d_neighbor[f_idx].ok_or_else(|| {
                MeshError::Expansion(format!(
                    "{mesh_name} interior face missing cold d_neighbor"
                ))
            })?;
            let dn = dn0 * s;
            if !dn.is_finite() || dn <= 0.0 {
                return Err(MeshError::Expansion(format!(
                    "expanded {mesh_name} interior d_neighbor became non-finite or non-positive"
                )));
            }
        }
        min_area_2d = min_area_2d.min(a);
        max_area_2d = max_area_2d.max(a);
    }
    Ok(PlanarExpansionBounds {
        min_vol: min_vol_2d,
        max_vol: max_vol_2d,
        min_area: min_area_2d,
        max_area: max_area_2d,
    })
}

/// Scales planar 2D geometry metrics in place from immutable cold-reference arrays without
/// allocating or altering topology (`owner`, `neighbor`, or `BoundaryCond`).
#[allow(
    clippy::too_many_arguments,
    reason = "mutates planar SoA arrays in place from immutable cold references"
)]
pub(crate) fn scale_planar_expansion_in_place(
    eps_r: f64,
    cold_pitch_cm: f64,
    pitch_cm: &mut f64,
    cold_points_2d: &[[f64; 2]],
    points_2d: &mut [[f64; 2]],
    cold_volumes: &[f64],
    volumes: &mut [f64],
    cold_centroids: &[[f64; 3]],
    centroids: &mut [[f64; 3]],
    faces: &mut [FaceDescriptor],
    cold_face_areas: &[f64],
    cold_face_d_owner: &[f64],
    cold_face_d_neighbor: &[Option<f64>],
    cold_face_centers: &[[f64; 3]],
) {
    let s = 1.0 + eps_r;
    let s2 = s * s;
    *pitch_cm = cold_pitch_cm * s;
    for (dst, &p0) in points_2d.iter_mut().zip(cold_points_2d.iter()) {
        *dst = [p0[0] * s, p0[1] * s];
    }
    for (dst, &v0) in volumes.iter_mut().zip(cold_volumes.iter()) {
        *dst = v0 * s2;
    }
    for (dst, &c0) in centroids.iter_mut().zip(cold_centroids.iter()) {
        *dst = [c0[0] * s, c0[1] * s, c0[2]];
    }
    for (f_idx, f) in faces.iter_mut().enumerate() {
        f.area_cm2 = cold_face_areas[f_idx] * s;
        f.d_owner_cm = cold_face_d_owner[f_idx] * s;
        let c0 = cold_face_centers[f_idx];
        f.center_cm = [c0[0] * s, c0[1] * s, c0[2]];
        if let FaceKind::Interior { d_neighbor_cm, .. } = &mut f.kind
            && let Some(dn0) = cold_face_d_neighbor[f_idx]
        {
            *d_neighbor_cm = dn0 * s;
        }
    }
}

/// Validates axial `eps_z` expansion against `cold_z_edges` and 2D planar expansion bounds
/// without heap allocation, returning `(min_dz, max_dz)` on success.
pub(crate) fn validate_extruded_axial_expansion(
    mesh_name: &str,
    cold_z_edges: &[f64],
    eps_z: &[f64],
    planar: &PlanarExpansionBounds,
) -> Result<(), MeshError> {
    let nz = cold_z_edges.len().saturating_sub(1);
    if !(eps_z.len() == 1 || eps_z.len() == nz) {
        return Err(MeshError::Expansion(format!(
            "eps_z length ({}) must be 1 or nz ({nz})",
            eps_z.len()
        )));
    }
    if eps_z.iter().any(|&e| !e.is_finite() || e <= -1.0) {
        return Err(MeshError::Expansion(
            "eps_z contains invalid strain <= -1.0 or non-finite".to_string(),
        ));
    }
    let mut z_cur = cold_z_edges[0];
    if !z_cur.is_finite() {
        return Err(MeshError::Expansion(format!(
            "{mesh_name} cold_z_edges[0] is non-finite"
        )));
    }
    let mut min_dz = f64::INFINITY;
    let mut max_dz = 0.0_f64;
    for iz in 0..nz {
        let ez = if eps_z.len() == 1 {
            eps_z[0]
        } else {
            eps_z[iz]
        };
        let dz0 = cold_z_edges[iz + 1] - cold_z_edges[iz];
        let z_next = z_cur + dz0 * (1.0 + ez);
        let dz = z_next - z_cur;
        if !z_next.is_finite()
            || z_next <= z_cur
            || !dz.is_finite()
            || dz <= 0.0
            || (0.5 * dz) <= 0.0
        {
            return Err(MeshError::Expansion(format!(
                "expanded {mesh_name} z_edges are non-finite or not strictly ascending"
            )));
        }
        min_dz = min_dz.min(dz);
        max_dz = max_dz.max(dz);
        z_cur = z_next;
    }
    let min_vol = planar.min_vol * min_dz;
    let max_vol = planar.max_vol * max_dz;
    let min_area = planar.min_area * min_dz;
    let max_area = planar.max_area * max_dz;
    if !(0.5 * max_dz).is_finite()
        || !min_vol.is_finite()
        || min_vol <= 0.0
        || !max_vol.is_finite()
        || !min_area.is_finite()
        || min_area <= 0.0
        || !max_area.is_finite()
    {
        return Err(MeshError::Expansion(format!(
            "expanded {mesh_name} 3D geometry became non-finite or non-positive"
        )));
    }
    Ok(())
}

/// Scales extruded 3D mesh `z_edges`, `volumes`, `centroids`, and `faces` in place from
/// an already-expanded 2D base mesh and `cold_z_edges` with zero heap allocations.
#[allow(
    clippy::too_many_arguments,
    reason = "updates extruded 3D geometry arrays in place without allocation"
)]
pub(crate) fn scale_extruded_3d_in_place(
    cold_z_edges: &[f64],
    eps_z: &[f64],
    z_edges: &mut [f64],
    base_volumes: &[f64],
    base_centroids: &[[f64; 3]],
    base_faces: &[FaceDescriptor],
    volumes: &mut [f64],
    centroids: &mut [[f64; 3]],
    faces: &mut [FaceDescriptor],
) {
    let nz = cold_z_edges.len() - 1;
    let n2d = base_volumes.len();
    let n_lat = base_faces.len();

    z_edges[0] = cold_z_edges[0];
    for iz in 0..nz {
        let ez = if eps_z.len() == 1 {
            eps_z[0]
        } else {
            eps_z[iz]
        };
        let dz0 = cold_z_edges[iz + 1] - cold_z_edges[iz];
        z_edges[iz + 1] = z_edges[iz] + dz0 * (1.0 + ez);
    }

    for iz in 0..nz {
        let dz = z_edges[iz + 1] - z_edges[iz];
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        let c_off = iz * n2d;
        for i2d in 0..n2d {
            let c2 = base_centroids[i2d];
            volumes[c_off + i2d] = base_volumes[i2d] * dz;
            centroids[c_off + i2d] = [c2[0], c2[1], z_mid];
        }
        let f_off = iz * n_lat;
        for (j, f2d) in base_faces.iter().enumerate() {
            let dst = &mut faces[f_off + j];
            dst.area_cm2 = f2d.area_cm2 * dz;
            dst.d_owner_cm = f2d.d_owner_cm;
            dst.center_cm = [f2d.center_cm[0], f2d.center_cm[1], z_mid];
            if let (
                FaceKind::Interior { d_neighbor_cm, .. },
                FaceKind::Interior {
                    d_neighbor_cm: d2_nei,
                    ..
                },
            ) = (&mut dst.kind, &f2d.kind)
            {
                *d_neighbor_cm = *d2_nei;
            }
        }
    }

    let axial_start = nz * n_lat;
    let faces_per_col = nz + 1;
    let dz0 = z_edges[1] - z_edges[0];
    let dzn = z_edges[nz] - z_edges[nz - 1];
    for i2d in 0..n2d {
        let area_z = base_volumes[i2d];
        let c2 = base_centroids[i2d];
        let col_base = axial_start + i2d * faces_per_col;

        let bot = &mut faces[col_base];
        bot.area_cm2 = area_z;
        bot.d_owner_cm = 0.5 * dz0;
        bot.center_cm = [c2[0], c2[1], z_edges[0]];

        for iz in 0..(nz - 1) {
            let dz_own = z_edges[iz + 1] - z_edges[iz];
            let dz_nei = z_edges[iz + 2] - z_edges[iz + 1];
            let mid = &mut faces[col_base + 1 + iz];
            mid.area_cm2 = area_z;
            mid.d_owner_cm = 0.5 * dz_own;
            mid.center_cm = [c2[0], c2[1], z_edges[iz + 1]];
            if let FaceKind::Interior { d_neighbor_cm, .. } = &mut mid.kind {
                *d_neighbor_cm = 0.5 * dz_nei;
            }
        }

        let top = &mut faces[col_base + nz];
        top.area_cm2 = area_z;
        top.d_owner_cm = 0.5 * dzn;
        top.center_cm = [c2[0], c2[1], z_edges[nz]];
    }
}

/// Validates that axial layer edges `z_edges` contain at least 2 finite, strictly ascending
/// coordinates, returning the axial layer count `nz = z_edges.len() - 1`.
pub(crate) fn validate_extruded_z_edges(z_edges: &[f64]) -> Result<usize, MeshError> {
    if z_edges.len() < 2 || z_edges.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidGeometry(
            "z_edges must have >= 2 finite coordinates".to_string(),
        ));
    }
    if z_edges.windows(2).any(|w| w[1] <= w[0]) {
        return Err(MeshError::InvalidGeometry(
            "z_edges must be strictly ascending".to_string(),
        ));
    }
    Ok(z_edges.len() - 1)
}

/// Resolves 3D cell region assignments for an extruded planar mesh across `nz` axial layers.
/// If `cell_regions_3d` is `None`, repeats `base_regions` uniformly across every layer.
pub(crate) fn resolve_extruded_regions(
    mesh_name: &str,
    base_regions: &[usize],
    nz: usize,
    cell_regions_3d: Option<Vec<usize>>,
    map_err: fn(String) -> MeshError,
) -> Result<Vec<usize>, MeshError> {
    let n2d = base_regions.len();
    let total_cells = nz
        .checked_mul(n2d)
        .ok_or_else(|| map_err(format!("{mesh_name} nz * n2d overflow")))?;
    if let Some(r) = cell_regions_3d {
        if r.len() != total_cells {
            return Err(map_err(format!(
                "cell_regions_3d len ({}) != nz * n2d ({total_cells})",
                r.len(),
            )));
        }
        Ok(r)
    } else {
        let mut r = Vec::with_capacity(total_cells);
        for _ in 0..nz {
            r.extend_from_slice(base_regions);
        }
        Ok(r)
    }
}

/// Extrudes a 2D planar mesh across `z_edges` into 3D cells (`iz * n2d + i2d`), layer-ordered
/// lateral faces (`area * dz`), and column-ordered bottom/interior/top axial faces (`area = V_2d`).
pub(crate) fn extrude_planar_geometry_3d(
    base_2d: &impl GeometryEngine,
    z_edges: &[f64],
    axial_bc: &BoundaryCond,
) -> BuiltMeshGeom {
    let n2d = base_2d.num_cells();
    let nz = z_edges.len() - 1;
    let base_vols = base_2d.cell_volumes();
    let base_centroids = base_2d.cell_centroids();
    let base_faces = base_2d.faces();

    let mut volumes = Vec::with_capacity(nz * n2d);
    let mut centroids = Vec::with_capacity(nz * n2d);
    for iz in 0..nz {
        let dz = z_edges[iz + 1] - z_edges[iz];
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        for i2d in 0..n2d {
            let c2 = base_centroids[i2d];
            volumes.push(base_vols[i2d] * dz);
            centroids.push([c2[0], c2[1], z_mid]);
        }
    }

    let mut faces = Vec::with_capacity(nz * base_faces.len() + (nz + 1) * n2d);
    for iz in 0..nz {
        let dz = z_edges[iz + 1] - z_edges[iz];
        let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
        let offset = iz * n2d;
        for f2d in base_faces {
            let kind = match &f2d.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => FaceKind::Interior {
                    neighbor: offset + *neighbor,
                    d_neighbor_cm: *d_neighbor_cm,
                },
                FaceKind::Boundary(bc) => FaceKind::Boundary(bc.clone()),
            };
            faces.push(FaceDescriptor {
                owner: offset + f2d.owner,
                kind,
                area_cm2: f2d.area_cm2 * dz,
                d_owner_cm: f2d.d_owner_cm,
                center_cm: [f2d.center_cm[0], f2d.center_cm[1], z_mid],
            });
        }
    }

    let dz0 = z_edges[1] - z_edges[0];
    let dzn = z_edges[nz] - z_edges[nz - 1];
    for i2d in 0..n2d {
        let area_z = base_vols[i2d];
        let c2 = base_centroids[i2d];
        faces.push(FaceDescriptor {
            owner: i2d,
            kind: FaceKind::Boundary(axial_bc.clone()),
            area_cm2: area_z,
            d_owner_cm: 0.5 * dz0,
            center_cm: [c2[0], c2[1], z_edges[0]],
        });
        for iz in 0..(nz - 1) {
            let dz_own = z_edges[iz + 1] - z_edges[iz];
            let dz_nei = z_edges[iz + 2] - z_edges[iz + 1];
            faces.push(FaceDescriptor {
                owner: iz * n2d + i2d,
                kind: FaceKind::Interior {
                    neighbor: (iz + 1) * n2d + i2d,
                    d_neighbor_cm: 0.5 * dz_nei,
                },
                area_cm2: area_z,
                d_owner_cm: 0.5 * dz_own,
                center_cm: [c2[0], c2[1], z_edges[iz + 1]],
            });
        }
        faces.push(FaceDescriptor {
            owner: (nz - 1) * n2d + i2d,
            kind: FaceKind::Boundary(axial_bc.clone()),
            area_cm2: area_z,
            d_owner_cm: 0.5 * dzn,
            center_cm: [c2[0], c2[1], z_edges[nz]],
        });
    }

    (volumes, centroids, faces)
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

    #[test]
    fn boundary_cond_arc_sharing_and_inplace_expansion_preserves_c4_and_rollback() {
        assert!(std::mem::size_of::<BoundaryCond>() <= 24);
        assert!(std::mem::size_of::<FaceDescriptor>() <= 72);
        assert_eq!(BoundaryCond::Vacuum.marshak_albedo(32), Some(0.0));
        assert_eq!(BoundaryCond::Reflective.marshak_albedo(32), Some(1.0));

        let expected_arc: Arc<[f64]> = Arc::from(vec![0.25; 33]);
        let shared = BoundaryCond::Albedo(Arc::clone(&expected_arc));
        let coords = hex_ring_coords(1);
        let regs = vec![0_usize; coords.len()];
        let base =
            Hex2dMesh::new(&coords, &regs, 17.90, HexSubdivision::Hex1, None, shared)
                .unwrap();
        // Every exterior face shares the same Arc<[f64]> allocation with zero per-face heap clone.
        for f in base.faces() {
            if let FaceKind::Boundary(BoundaryCond::Albedo(a)) = &f.kind {
                assert!(Arc::ptr_eq(a, &expected_arc));
            }
        }

        let mut hz =
            HexZMesh::new(base, vec![0.0, 20.0, 50.0], None, BoundaryCond::Vacuum)
                .unwrap();
        let faces_before = hz.faces().to_vec();
        hz.apply_expansion(0.02, &[0.01, 0.03]).unwrap();
        check_expansion_preserved(hz.num_cells(), &faces_before, hz.faces()).unwrap();
        assert!(hz.validate_topology().is_ok());

        // Overflowing strain must fail cleanly without mutating any mesh field.
        let snapshot = hz.clone();
        assert!(hz.apply_expansion(1.0e308, &[0.0]).is_err());
        assert_eq!(hz, snapshot);

        let mut rz = RzMesh::new(
            vec![1.0, 5.0, 10.0],
            vec![0.0, 10.0, 30.0],
            vec![0, 1, 0, 1],
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let rz_faces_before = rz.faces().to_vec();
        rz.apply_expansion(0.015, &[0.01, 0.02]).unwrap();
        check_expansion_preserved(rz.num_cells(), &rz_faces_before, rz.faces()).unwrap();
        assert!(rz.validate_topology().is_ok());
        let rz_snap = rz.clone();
        assert!(rz.apply_expansion(1.0e308, &[0.0]).is_err());
        assert_eq!(rz, rz_snap);
    }
}
