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

use crate::{BoundaryCond, BuiltMeshGeom, FaceDescriptor, FaceKind, GeometryEngine};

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
        let n_cells = nr.checked_mul(nz).ok_or_else(|| {
            MeshError::InvalidGeometry("RzMesh nr * nz overflow".to_string())
        })?;
        if regions.len() != n_cells {
            return Err(MeshError::InvalidGeometry(format!(
                "regions length ({}) != nr * nz ({n_cells})",
                regions.len(),
            )));
        }

        let cold_r_edges = r_edges.clone();
        let cold_z_edges = z_edges.clone();
        let (volumes, centroids, faces) =
            Self::build_geometry(&r_edges, &z_edges, &default_bc);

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

    /// Builds ring cell metrics and radial-then-axial face lists with `default_bc` on exterior faces.
    fn build_geometry(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
    ) -> BuiltMeshGeom {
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
        Self::append_radial_faces(r_edges, z_edges, default_bc, &mut faces);
        Self::append_axial_faces(r_edges, z_edges, default_bc, &mut faces);
        (volumes, centroids, faces)
    }

    /// Appends cylindrical radial faces per axial layer (`area = 2 * pi * r * dz [cm^2]`):
    /// inner boundary (omitted when `r_edges[0] == 0.0`), interior rings, and outer boundary.
    fn append_radial_faces(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
        faces: &mut Vec<FaceDescriptor>,
    ) {
        let nr = r_edges.len() - 1;
        let nz = z_edges.len() - 1;
        for iz in 0..nz {
            let dz = z_edges[iz + 1] - z_edges[iz];
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            if r_edges[0] > 0.0 {
                let dr = r_edges[1] - r_edges[0];
                faces.push(FaceDescriptor {
                    owner: iz * nr,
                    kind: FaceKind::Boundary(default_bc.clone()),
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
                kind: FaceKind::Boundary(default_bc.clone()),
                area_cm2: 2.0 * PI * r_max * dz,
                d_owner_cm: 0.5 * dr_last,
                center_cm: [r_max, 0.0, z_mid],
            });
        }
    }

    /// Appends annular axial faces per radial ring (`area = pi * (r_hi^2 - r_lo^2) [cm^2]`):
    /// bottom boundary, interior axial interfaces, and top boundary.
    fn append_axial_faces(
        r_edges: &[f64],
        z_edges: &[f64],
        default_bc: &BoundaryCond,
        faces: &mut Vec<FaceDescriptor>,
    ) {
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
                kind: FaceKind::Boundary(default_bc.clone()),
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
                kind: FaceKind::Boundary(default_bc.clone()),
                area_cm2: area_z,
                d_owner_cm: 0.5 * dzn,
                center_cm: [r_mid, 0.0, z_edges[nz]],
            });
        }
    }

    /// Pre-flight read-only validation of RZ thermal expansion strains and scaled metrics
    /// (zero allocations; preserves rollback safety before in-place mutation).
    fn validate_rz_expansion(&self, eps_r: f64, eps_z: &[f64]) -> Result<(), MeshError> {
        if !eps_r.is_finite() || eps_r <= -1.0 {
            return Err(MeshError::Expansion(format!(
                "invalid radial strain eps_r={eps_r}"
            )));
        }
        let nr = self.nr();
        let nz = self.nz();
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

        let s_r = 1.0 + eps_r;
        let r0 = self.cold_r_edges[0] * s_r;
        if !r0.is_finite() || r0 < 0.0 {
            return Err(MeshError::Expansion(
                "scaled r_edges[0] is non-finite or negative".to_string(),
            ));
        }
        // Reject collapse of an inner annular boundary to the axis, which would alter BC topology.
        if (self.cold_r_edges[0] > 0.0) != (r0 > 0.0) {
            return Err(MeshError::Expansion(
                "radial expansion underflowed inner r_edge to 0.0, altering BC topology"
                    .to_string(),
            ));
        }
        let mut r_prev = r0;
        let mut min_area_z = f64::INFINITY;
        let mut max_area_z = 0.0_f64;
        let mut min_r_pos = if r0 > 0.0 { r0 } else { f64::INFINITY };
        for ir in 0..nr {
            let r_hi = self.cold_r_edges[ir + 1] * s_r;
            let dr = r_hi - r_prev;
            let area_z = PI * (r_hi * r_hi - r_prev * r_prev);
            if !r_hi.is_finite()
                || r_hi <= r_prev
                || (0.5 * dr) <= 0.0
                || !area_z.is_finite()
                || area_z <= 0.0
            {
                return Err(MeshError::Expansion(
                    "scaled r_edges are non-finite or non-ascending".to_string(),
                ));
            }
            min_r_pos = min_r_pos.min(r_hi);
            min_area_z = min_area_z.min(area_z);
            max_area_z = max_area_z.max(area_z);
            r_prev = r_hi;
        }
        let max_r = r_prev;

        let mut z_cur = self.cold_z_edges[0];
        let mut min_dz = f64::INFINITY;
        let mut max_dz = 0.0_f64;
        for iz in 0..nz {
            let ez = if eps_z.len() == 1 {
                eps_z[0]
            } else {
                eps_z[iz]
            };
            let dz0 = self.cold_z_edges[iz + 1] - self.cold_z_edges[iz];
            let z_next = z_cur + dz0 * (1.0 + ez);
            let dz = z_next - z_cur;
            if !z_next.is_finite()
                || z_next <= z_cur
                || !dz.is_finite()
                || dz <= 0.0
                || (0.5 * dz) <= 0.0
            {
                return Err(MeshError::Expansion(
                    "scaled z_edges are non-finite or not strictly ascending".to_string(),
                ));
            }
            min_dz = min_dz.min(dz);
            max_dz = max_dz.max(dz);
            z_cur = z_next;
        }
        let min_vol = min_area_z * min_dz;
        let max_vol = max_area_z * max_dz;
        let min_rad_area = 2.0 * PI * min_r_pos * min_dz;
        let max_rad_area = 2.0 * PI * max_r * max_dz;
        if !min_vol.is_finite()
            || min_vol <= 0.0
            || !max_vol.is_finite()
            || !min_rad_area.is_finite()
            || min_rad_area <= 0.0
            || !max_rad_area.is_finite()
        {
            return Err(MeshError::Expansion(
                "expanded RzMesh geometry became non-finite or non-positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Updates `r_edges`, `z_edges`, `volumes`, `centroids`, and `faces` metrics in place
    /// after [`Self::validate_rz_expansion`] succeeds (zero allocations, BCs untouched).
    fn scale_rz_in_place(&mut self, eps_r: f64, eps_z: &[f64]) {
        let nr = self.nr();
        let nz = self.nz();
        let s_r = 1.0 + eps_r;
        for (dst, &r0) in self.r_edges.iter_mut().zip(self.cold_r_edges.iter()) {
            *dst = r0 * s_r;
        }
        self.z_edges[0] = self.cold_z_edges[0];
        for iz in 0..nz {
            let ez = if eps_z.len() == 1 {
                eps_z[0]
            } else {
                eps_z[iz]
            };
            let dz0 = self.cold_z_edges[iz + 1] - self.cold_z_edges[iz];
            self.z_edges[iz + 1] = self.z_edges[iz] + dz0 * (1.0 + ez);
        }

        let mut f_idx = 0_usize;
        for iz in 0..nz {
            let dz = self.z_edges[iz + 1] - self.z_edges[iz];
            let z_mid = f64::midpoint(self.z_edges[iz], self.z_edges[iz + 1]);
            for ir in 0..nr {
                let r_lo = self.r_edges[ir];
                let r_hi = self.r_edges[ir + 1];
                let c = iz * nr + ir;
                self.volumes[c] = PI * (r_hi * r_hi - r_lo * r_lo) * dz;
                self.centroids[c] = [f64::midpoint(r_lo, r_hi), 0.0, z_mid];
            }
            if self.r_edges[0] > 0.0 {
                let dr = self.r_edges[1] - self.r_edges[0];
                let f = &mut self.faces[f_idx];
                f.area_cm2 = 2.0 * PI * self.r_edges[0] * dz;
                f.d_owner_cm = 0.5 * dr;
                f.center_cm = [self.r_edges[0], 0.0, z_mid];
                f_idx += 1;
            }
            for ir in 0..(nr - 1) {
                let r_f = self.r_edges[ir + 1];
                let dr_own = self.r_edges[ir + 1] - self.r_edges[ir];
                let dr_nei = self.r_edges[ir + 2] - self.r_edges[ir + 1];
                let f = &mut self.faces[f_idx];
                f.area_cm2 = 2.0 * PI * r_f * dz;
                f.d_owner_cm = 0.5 * dr_own;
                f.center_cm = [r_f, 0.0, z_mid];
                if let FaceKind::Interior { d_neighbor_cm, .. } = &mut f.kind {
                    *d_neighbor_cm = 0.5 * dr_nei;
                }
                f_idx += 1;
            }
            let r_max = self.r_edges[nr];
            let dr_last = self.r_edges[nr] - self.r_edges[nr - 1];
            let f = &mut self.faces[f_idx];
            f.area_cm2 = 2.0 * PI * r_max * dz;
            f.d_owner_cm = 0.5 * dr_last;
            f.center_cm = [r_max, 0.0, z_mid];
            f_idx += 1;
        }

        let dz0 = self.z_edges[1] - self.z_edges[0];
        let dzn = self.z_edges[nz] - self.z_edges[nz - 1];
        for ir in 0..nr {
            let r_lo = self.r_edges[ir];
            let r_hi = self.r_edges[ir + 1];
            let r_mid = f64::midpoint(r_lo, r_hi);
            let area_z = PI * (r_hi * r_hi - r_lo * r_lo);

            let bot = &mut self.faces[f_idx];
            bot.area_cm2 = area_z;
            bot.d_owner_cm = 0.5 * dz0;
            bot.center_cm = [r_mid, 0.0, self.z_edges[0]];
            f_idx += 1;

            for iz in 0..(nz - 1) {
                let dz_own = self.z_edges[iz + 1] - self.z_edges[iz];
                let dz_nei = self.z_edges[iz + 2] - self.z_edges[iz + 1];
                let mid = &mut self.faces[f_idx];
                mid.area_cm2 = area_z;
                mid.d_owner_cm = 0.5 * dz_own;
                mid.center_cm = [r_mid, 0.0, self.z_edges[iz + 1]];
                if let FaceKind::Interior { d_neighbor_cm, .. } = &mut mid.kind {
                    *d_neighbor_cm = 0.5 * dz_nei;
                }
                f_idx += 1;
            }

            let top = &mut self.faces[f_idx];
            top.area_cm2 = area_z;
            top.d_owner_cm = 0.5 * dzn;
            top.center_cm = [r_mid, 0.0, self.z_edges[nz]];
            f_idx += 1;
        }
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
        self.validate_rz_expansion(eps_r, eps_z)?;
        self.scale_rz_in_place(eps_r, eps_z);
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
