// SPDX-License-Identifier: MIT

//! 2D axisymmetric R-Z ring finite-volume mesh (`RzMesh`).
//!
//! Cells are ordered row-major as `iz * nr + ir` with exact annular volumes
//! `pi * (r_hi^2 - r_lo^2) * dz` `[cm^3]` and orthogonal centroid-to-face distances
//! `0.5 * dr` / `0.5 * dz` `[cm]`. Thermal expansion is computed idempotently from
//! immutable cold-state edges while preserving per-face boundary conditions and `C4` topology.

use std::f64::consts::PI;

use crate::MeshError;
use atome_data::VtkGeometryData;
use atome_kernel::cast::usize_to_u32;

use crate::{
    BoundaryCond, BuiltMeshGeom, FaceDescriptor, FaceKind, GeometryEngine,
    check_expansion_preserved,
};

// - structures section                                                               - //

/// Structured cylindrical `(r, z)` mesh indexed by `iz * nr + ir`.
#[derive(Clone, Debug, PartialEq)]
pub struct RzMesh {
    cold_r_edges: Vec<f64>,
    cold_z_edges: Vec<f64>,
    r_edges: Vec<f64>,
    z_edges: Vec<f64>,
    regions: Vec<usize>,
    volumes: Vec<f64>,
    centroids: Vec<[f64; 3]>,
    faces: Vec<FaceDescriptor>,
}

// - functions section                                                                - //

/// Validates that an edge coordinate slice has at least 2 finite strictly ascending entries
/// (and starts at `>= 0.0` when `require_nonneg` is set).
fn check_strictly_ascending_nonneg(
    edges: &[f64],
    label: &str,
    require_nonneg: bool,
) -> Result<(), MeshError> {
    if edges.len() < 2 {
        return Err(MeshError::InvalidGeometry(format!(
            "{label} requires at least 2 edges"
        )));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidGeometry(format!(
            "{label} contains non-finite edge"
        )));
    }
    if require_nonneg && edges[0] < 0.0 {
        return Err(MeshError::InvalidGeometry(format!(
            "{label} starting edge must be >= 0.0"
        )));
    }
    for w in edges.windows(2) {
        if w[1] <= w[0] {
            return Err(MeshError::InvalidGeometry(format!(
                "{label} must be strictly ascending"
            )));
        }
    }
    Ok(())
}

impl RzMesh {
    /// Builds a 2D axisymmetric `R-Z` mesh with cell ordering `iz * nr + ir`.
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` if `r_edges`/`z_edges` are non-ascending or `regions` mismatches `nr * nz`.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "ergonomic public constructor takes owned BoundaryCond matching Hex2dMesh::new"
    )]
    pub fn new(
        r_edges: Vec<f64>,
        z_edges: Vec<f64>,
        regions: Vec<usize>,
        default_bc: BoundaryCond,
    ) -> Result<Self, MeshError> {
        check_strictly_ascending_nonneg(&r_edges, "r_edges", true)?;
        check_strictly_ascending_nonneg(&z_edges, "z_edges", false)?;
        let nr = r_edges.len() - 1;
        let nz = z_edges.len() - 1;
        if regions.len() != nr * nz {
            return Err(MeshError::InvalidGeometry(format!(
                "regions length ({}) != nr * nz ({})",
                regions.len(),
                nr * nz
            )));
        }

        let cold_r_edges = r_edges.clone();
        let cold_z_edges = z_edges.clone();
        let (volumes, centroids, faces) =
            Self::build_geometry(&r_edges, &z_edges, &default_bc, None)?;

        let mesh = Self {
            cold_r_edges,
            cold_z_edges,
            r_edges,
            z_edges,
            regions,
            volumes,
            centroids,
            faces,
        };
        mesh.validate_topology()?;
        Ok(mesh)
    }

    /// Number of radial annular zones `N_r`.
    #[must_use]
    pub fn nr(&self) -> usize {
        self.r_edges.len() - 1
    }

    /// Number of axial layers `N_z`.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.z_edges.len() - 1
    }

    /// Radial node boundary coordinates `[cm]` (`len == nr() + 1`).
    #[must_use]
    pub fn r_edges(&self) -> &[f64] {
        &self.r_edges
    }

    /// Axial layer boundary coordinates `[cm]` (`len == nz() + 1`).
    #[must_use]
    pub fn z_edges(&self) -> &[f64] {
        &self.z_edges
    }

    /// Builds ring cell metrics and radial-then-axial face lists, replaying `existing_bcs`
    /// in deterministic face order during thermal expansion when supplied.
    fn build_geometry(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
        existing_bcs: Option<&[BoundaryCond]>,
    ) -> Result<BuiltMeshGeom, MeshError> {
        let nr = r_edges.len() - 1;
        let nz = z_edges.len() - 1;
        let mut volumes = Vec::with_capacity(nr * nz);
        let mut centroids = Vec::with_capacity(nr * nz);
        for iz in 0..nz {
            let dz = z_edges[iz + 1] - z_edges[iz];
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            for ir in 0..nr {
                let r_lo = r_edges[ir];
                let r_hi = r_edges[ir + 1];
                let vol = PI * (r_hi * r_hi - r_lo * r_lo) * dz;
                volumes.push(vol);
                // Arithmetic midpoint gives exact `0.5 * dr` distance to both radial faces.
                centroids.push([f64::midpoint(r_lo, r_hi), 0.0, z_mid]);
            }
        }

        let mut faces = Vec::new();
        let mut bc_cursor = 0_usize;
        Self::append_radial_faces(
            r_edges,
            z_edges,
            default_bc,
            existing_bcs,
            &mut bc_cursor,
            &mut faces,
        )?;
        Self::append_axial_faces(
            r_edges,
            z_edges,
            default_bc,
            existing_bcs,
            &mut bc_cursor,
            &mut faces,
        )?;

        if let Some(bcs) = existing_bcs
            && bc_cursor != bcs.len()
        {
            return Err(MeshError::InvalidGeometry(format!(
                "RzMesh boundary condition count mismatch: used {bc_cursor}, had {}",
                bcs.len()
            )));
        }
        Ok((volumes, centroids, faces))
    }

    /// Returns the next saved boundary condition at `*cursor` (advancing it) or clones `default_bc`.
    fn take_bc(
        default_bc: &BoundaryCond,
        existing_bcs: Option<&[BoundaryCond]>,
        cursor: &mut usize,
    ) -> Result<BoundaryCond, MeshError> {
        let out = if let Some(bcs) = existing_bcs {
            bcs.get(*cursor)
                .ok_or_else(|| {
                    MeshError::InvalidGeometry(
                        "RzMesh boundary condition count mismatch during rebuild"
                            .to_string(),
                    )
                })?
                .clone()
        } else {
            default_bc.clone()
        };
        *cursor += 1;
        Ok(out)
    }

    /// Appends cylindrical radial faces per axial layer (`area = 2 * pi * r * dz [cm^2]`):
    /// inner boundary (omitted when `r_edges[0] == 0.0`), interior rings, and outer boundary.
    fn append_radial_faces(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
        existing_bcs: Option<&[BoundaryCond]>,
        bc_cursor: &mut usize,
        faces: &mut Vec<FaceDescriptor>,
    ) -> Result<(), MeshError> {
        let nr = r_edges.len() - 1;
        let nz = z_edges.len() - 1;
        for iz in 0..nz {
            let dz = z_edges[iz + 1] - z_edges[iz];
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            if r_edges[0] > 0.0 {
                let dr = r_edges[1] - r_edges[0];
                faces.push(FaceDescriptor {
                    owner: iz * nr,
                    kind: FaceKind::Boundary(Self::take_bc(
                        default_bc,
                        existing_bcs,
                        bc_cursor,
                    )?),
                    area_cm2: 2.0 * PI * r_edges[0] * dz,
                    d_owner_cm: 0.5 * dr,
                    center_cm: [r_edges[0], 0.0, z_mid],
                });
            }
            for ir in 0..(nr - 1) {
                let owner = iz * nr + ir;
                let neighbor = iz * nr + (ir + 1);
                let r_f = r_edges[ir + 1];
                let dr_own = r_edges[ir + 1] - r_edges[ir];
                let dr_nei = r_edges[ir + 2] - r_edges[ir + 1];
                faces.push(FaceDescriptor {
                    owner,
                    kind: FaceKind::Interior {
                        neighbor,
                        d_neighbor_cm: 0.5 * dr_nei,
                    },
                    area_cm2: 2.0 * PI * r_f * dz,
                    d_owner_cm: 0.5 * dr_own,
                    center_cm: [r_f, 0.0, z_mid],
                });
            }
            let r_max = r_edges[nr];
            let dr_last = r_edges[nr] - r_edges[nr - 1];
            faces.push(FaceDescriptor {
                owner: iz * nr + (nr - 1),
                kind: FaceKind::Boundary(Self::take_bc(
                    default_bc,
                    existing_bcs,
                    bc_cursor,
                )?),
                area_cm2: 2.0 * PI * r_max * dz,
                d_owner_cm: 0.5 * dr_last,
                center_cm: [r_max, 0.0, z_mid],
            });
        }
        Ok(())
    }

    /// Appends annular axial faces per radial ring (`area = pi * (r_hi^2 - r_lo^2) [cm^2]`):
    /// bottom boundary, interior axial interfaces, and top boundary.
    fn append_axial_faces(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
        existing_bcs: Option<&[BoundaryCond]>,
        bc_cursor: &mut usize,
        faces: &mut Vec<FaceDescriptor>,
    ) -> Result<(), MeshError> {
        let nr = r_edges.len() - 1;
        let nz = z_edges.len() - 1;
        for ir in 0..nr {
            let r_lo = r_edges[ir];
            let r_hi = r_edges[ir + 1];
            let r_mid = f64::midpoint(r_lo, r_hi);
            let area_z = PI * (r_hi * r_hi - r_lo * r_lo);

            let dz0 = z_edges[1] - z_edges[0];
            faces.push(FaceDescriptor {
                owner: ir,
                kind: FaceKind::Boundary(Self::take_bc(
                    default_bc,
                    existing_bcs,
                    bc_cursor,
                )?),
                area_cm2: area_z,
                d_owner_cm: 0.5 * dz0,
                center_cm: [r_mid, 0.0, z_edges[0]],
            });

            for iz in 0..(nz - 1) {
                let owner = iz * nr + ir;
                let neighbor = (iz + 1) * nr + ir;
                let dz_own = z_edges[iz + 1] - z_edges[iz];
                let dz_nei = z_edges[iz + 2] - z_edges[iz + 1];
                faces.push(FaceDescriptor {
                    owner,
                    kind: FaceKind::Interior {
                        neighbor,
                        d_neighbor_cm: 0.5 * dz_nei,
                    },
                    area_cm2: area_z,
                    d_owner_cm: 0.5 * dz_own,
                    center_cm: [r_mid, 0.0, z_edges[iz + 1]],
                });
            }

            let dzn = z_edges[nz] - z_edges[nz - 1];
            faces.push(FaceDescriptor {
                owner: (nz - 1) * nr + ir,
                kind: FaceKind::Boundary(Self::take_bc(
                    default_bc,
                    existing_bcs,
                    bc_cursor,
                )?),
                area_cm2: area_z,
                d_owner_cm: 0.5 * dzn,
                center_cm: [r_mid, 0.0, z_edges[nz]],
            });
        }
        Ok(())
    }
}

impl GeometryEngine for RzMesh {
    fn num_cells(&self) -> usize {
        self.volumes.len()
    }

    fn cell_volumes(&self) -> &[f64] {
        &self.volumes
    }

    fn cell_centroids(&self) -> &[[f64; 3]] {
        &self.centroids
    }

    fn cell_regions(&self) -> &[usize] {
        &self.regions
    }

    fn faces(&self) -> &[FaceDescriptor] {
        &self.faces
    }

    fn faces_mut(&mut self) -> &mut [FaceDescriptor] {
        &mut self.faces
    }

    fn axial_buckling_sq(&self) -> Option<f64> {
        None
    }

    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]) -> Result<(), MeshError> {
        if !eps_r.is_finite() || eps_r <= -1.0 {
            return Err(MeshError::InvalidGeometry(format!(
                "invalid radial strain eps_r={eps_r}"
            )));
        }
        let nz = self.nz();
        if !(eps_z.len() == 1 || eps_z.len() == nz) {
            return Err(MeshError::InvalidGeometry(format!(
                "eps_z length ({}) must be 1 or nz ({nz})",
                eps_z.len()
            )));
        }
        if eps_z.iter().any(|&e| !e.is_finite() || e <= -1.0) {
            return Err(MeshError::InvalidGeometry(
                "eps_z contains invalid strain <= -1.0 or non-finite".to_string(),
            ));
        }

        let s_r = 1.0 + eps_r;
        let new_r_edges: Vec<f64> =
            self.cold_r_edges.iter().map(|&r0| r0 * s_r).collect();
        check_strictly_ascending_nonneg(&new_r_edges, "scaled r_edges", true)?;
        // Reject collapse of an inner annular boundary to the axis, which drops boundary faces.
        if (self.cold_r_edges[0] > 0.0) != (new_r_edges[0] > 0.0) {
            return Err(MeshError::InvalidGeometry(
                "radial expansion underflowed inner r_edge to 0.0, altering BC topology"
                    .to_string(),
            ));
        }

        // Accumulate expanded axial edges from the fixed cold lower elevation.
        let mut new_z_edges = vec![0.0_f64; self.cold_z_edges.len()];
        new_z_edges[0] = self.cold_z_edges[0];
        for iz in 0..nz {
            let ez = if eps_z.len() == 1 {
                eps_z[0]
            } else {
                eps_z[iz]
            };
            let dz0 = self.cold_z_edges[iz + 1] - self.cold_z_edges[iz];
            new_z_edges[iz + 1] = new_z_edges[iz] + dz0 * (1.0 + ez);
        }
        check_strictly_ascending_nonneg(&new_z_edges, "scaled z_edges", false)?;

        // Face emission order is invariant across expansions, so BCs replay 1-to-1.
        let existing_bcs: Vec<BoundaryCond> = self
            .faces
            .iter()
            .filter_map(|f| match &f.kind {
                FaceKind::Boundary(bc) => Some(bc.clone()),
                FaceKind::Interior { .. } => None,
            })
            .collect();
        let dummy = BoundaryCond::DirichletZero;
        let (volumes, centroids, faces) = Self::build_geometry(
            &new_r_edges,
            &new_z_edges,
            &dummy,
            Some(&existing_bcs),
        )?;
        check_expansion_preserved(self.num_cells(), &self.faces, &faces)?;

        self.r_edges = new_r_edges;
        self.z_edges = new_z_edges;
        self.volumes = volumes;
        self.centroids = centroids;
        self.faces = faces;
        self.validate_topology()?;
        Ok(())
    }

    fn export_vtk_geometry(&self) -> VtkGeometryData {
        let nr = self.nr();
        let nz = self.nz();
        let n_r_pts = nr + 1;
        let mut points = Vec::with_capacity(n_r_pts * (nz + 1));
        for &z in &self.z_edges {
            for &r in &self.r_edges {
                points.push([r, 0.0, z]);
            }
        }
        let n_cells = nr * nz;
        let mut connectivity = Vec::with_capacity(4 * n_cells);
        let mut offsets = Vec::with_capacity(n_cells);
        let mut cell_types = Vec::with_capacity(n_cells);
        let mut off = 0_u32;
        for iz in 0..nz {
            for ir in 0..nr {
                let p0 = usize_to_u32(iz * n_r_pts + ir).unwrap_or(u32::MAX);
                let p1 = p0 + 1;
                let p2 = usize_to_u32((iz + 1) * n_r_pts + ir + 1).unwrap_or(u32::MAX);
                let p3 = usize_to_u32((iz + 1) * n_r_pts + ir).unwrap_or(u32::MAX);
                connectivity.extend_from_slice(&[p0, p1, p2, p3]);
                off += 4;
                offsets.push(off);
                cell_types.push(9); // VTK_QUAD
            }
        }
        VtkGeometryData {
            points,
            connectivity,
            offsets,
            cell_types,
        }
    }
}
