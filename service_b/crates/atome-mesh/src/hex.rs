// SPDX-License-Identifier: MIT

//! 2D Hexagonal (`Hex2dMesh`) and 3D extruded Hex-Z (`HexZMesh`) finite-volume meshes.
//!
//! - Uses flat-topped axial coordinates `(q, r)` with flat-to-flat `pitch_cm` and side
//!   `pitch_cm / sqrt(3)`.
//! - `Hex1` and `Tri(k)` vertices are interned on an exact integer `(u, v)` triangular lattice
//!   scaled by `k` to eliminate floating-point cracks across shared assembly interfaces.
//! - Each `Tri(k)` hexagon emits `6 * k^2` contiguous triangles (`6` sextants of `k^2` children),
//!   matching the `C27` coarse-mesh spatial aggregation block size.
//! - Sector `120°` domains apply exact `C_3` quotient stitching, pairing cut faces across
//!   `R120` orbits and scaling the rotation-fixed center hex `(0, 0)` volume/faces by `1/3`.
//! - `HexZMesh` extrudes the 2D base across `z_edges` with cell layout `iz * n2d + i2d` (`C17`)
//!   and supports continuous partial-node axial rod-weight fractions (`C24`).

use std::collections::BTreeMap;

use atome_data::{
    AssemblyZone, ControlRodBank, CoreMap, VtkGeometryData, canonical_sector120_coord,
    hex_ring_of, in_sector120_fundamental,
};
use atome_kernel::cast::{i64_to_f64, u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::hexgeom::prism_cell_index;

use crate::{
    BoundaryCond, BuiltMeshGeom, FaceDescriptor, FaceKind, GeometryEngine, MeshError,
    check_expansion_preserved,
};

// - enumerations section                                                             - //

/// Sub-assembly tessellation level within each hexagonal assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexSubdivision {
    /// Whole hexagon control volume (6 lateral faces).
    Hex1,
    /// `6 * k * k` equilateral triangles per hexagon (`k = 1 => 6`, `k = 2 => 24`, `k = 4 => 96`).
    Tri(usize),
}

// - structures section                                                               - //

/// Cube/axial hexagonal lattice coordinate `(q, r)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AxialCoord {
    /// Axial column coordinate `q`.
    pub q: i32,
    /// Axial row coordinate `r`.
    pub r: i32,
}

// - functions section                                                                - //

/// Generates all hexagonal axial coordinates within `n_rings` (`max(|q|, |r|, |q+r|) <= n_rings`).
#[must_use]
pub fn hex_ring_coords(n_rings: usize) -> Vec<AxialCoord> {
    let Ok(n) = i32::try_from(n_rings) else {
        return Vec::new();
    };
    let mut coords = Vec::new();
    for q in -n..=n {
        let r1 = (-n).max(-q - n);
        let r2 = n.min(-q + n);
        for r in r1..=r2 {
            coords.push(AxialCoord { q, r });
        }
    }
    coords
}

/// Generates connected 120° rotational symmetry sector coordinates (`307` for `R = 17`),
/// matching [`atome_kernel::hexgeom::hex_sector120_count`].
#[must_use]
pub fn hex_sector120_coords(n_rings: usize) -> Vec<AxialCoord> {
    hex_ring_coords(n_rings)
        .into_iter()
        .filter(|c| in_sector120_fundamental(c.q, c.r))
        .collect()
}

/// Rounds fractional axial coordinates `(xf, yf)` to the nearest integer hex via cube-coordinate
/// rounding preserving `rx + ry + rz == 0`.
fn cube_round_axial(xf: f64, yf: f64) -> AxialCoord {
    let zf = -xf - yf;
    let mut rx = xf.round();
    let mut ry = yf.round();
    let rz = zf.round();
    let x_diff = (rx - xf).abs();
    let y_diff = (ry - yf).abs();
    let z_diff = (rz - zf).abs();
    // Recompute whichever axis had the largest rounding residual to restore `rx + ry + rz == 0`.
    if x_diff > y_diff && x_diff > z_diff {
        rx = -ry - rz;
    } else if y_diff > z_diff {
        ry = -rx - rz;
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "cube-rounded coordinates for bounded finite reactor rings fit easily within i32"
    )]
    AxialCoord {
        q: rx as i32,
        r: ry as i32,
    }
}

/// Axial layer zone classification for the full 2.00 m Superphénix assembly stack
/// (`0.20 m` lower plenum -> `0.30 m` lower axial blanket -> `1.00 m` active MOX ->
/// `0.30 m` upper axial blanket -> `0.20 m` upper plenum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxialZoneKind {
    /// Lower sodium plenum / shielding nozzle (`0.20 m`).
    LowerPlenum,
    /// Lower depleted UO2 axial blanket (`0.30 m`).
    LowerBlanket,
    /// Active MOX fissile column (`1.00 m`).
    ActiveCore,
    /// Upper depleted UO2 axial blanket (`0.30 m`).
    UpperBlanket,
    /// Upper fission-gas / sodium outlet plenum (`0.20 m`).
    UpperPlenum,
}

/// Lookup table of `NuclearDataBundle` region indices for building 3D Superphénix core models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpxRegionIndices {
    /// Inner-core MOX region index.
    pub ic_mox: usize,
    /// Outer-core MOX region index.
    pub oc_mox: usize,
    /// Radial blanket depleted UO2 region index.
    pub rad_blanket: usize,
    /// Axial blanket depleted UO2 region index.
    pub ax_blanket: usize,
    /// Main SCP B4C absorber region index.
    pub scp_abs: usize,
    /// Withdrawn control-rod sodium follower region index.
    pub scp_foll: usize,
    /// Backup SAC B4C absorber region index.
    pub sac_abs: usize,
    /// Steel diluent DIMEP region index.
    pub dimep_dil: usize,
    /// Peripheral neutron guide channel `GDN` region index.
    pub neutron_guide: usize,
    /// 316Ti steel reflector region index.
    pub steel_refl: usize,
    /// Upper/lower sodium plenum region index.
    pub na_plenum: usize,
}

/// Builds axial layer edges `[cm]` (`200.0 cm` total, spanning `20..50` lower blanket, `50..150`
/// active core, `150..180` upper blanket) together with each layer's [`AxialZoneKind`].
#[must_use]
pub fn build_superphenix_axial_z_edges(
    nz_plenum_bot: usize,
    nz_lb: usize,
    nz_active: usize,
    nz_ub: usize,
    nz_plenum_top: usize,
) -> (Vec<f64>, Vec<AxialZoneKind>) {
    let segs = [
        (nz_plenum_bot.max(1), 20.0_f64, AxialZoneKind::LowerPlenum),
        (nz_lb.max(1), 30.0_f64, AxialZoneKind::LowerBlanket),
        (nz_active.max(1), 100.0_f64, AxialZoneKind::ActiveCore),
        (nz_ub.max(1), 30.0_f64, AxialZoneKind::UpperBlanket),
        (nz_plenum_top.max(1), 20.0_f64, AxialZoneKind::UpperPlenum),
    ];
    let mut z_edges = vec![0.0_f64];
    let mut kinds = Vec::new();
    let mut z_cur = 0.0_f64;
    for (n, thickness, kind) in segs {
        let dz = thickness / usize_to_f64(n);
        for _ in 0..n {
            z_cur += dz;
            z_edges.push(z_cur);
            kinds.push(kind);
        }
    }
    (z_edges, kinds)
}

/// Assigns per-cell 3D material region indices (`len = nz * n_hex * cells_per_hex`) using
/// Creusot-proved `C17` [`prism_cell_index`] across active MOX, 1.60 m radial blanket, DIMEP
/// diluents, reflectors, and top-down inserted `SCP` (inner/outer) and `SAC` absorber curtains.
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if any `prism_cell_index` overflows `usize`.
pub fn build_core_regions_3d(
    map: &CoreMap,
    axial_zones: &[AxialZoneKind],
    cells_per_hex: usize,
    scp_inner_ins_frac: f64,
    scp_outer_ins_frac: f64,
    sac_ins_frac: f64,
    regs: SpxRegionIndices,
) -> Result<Vec<usize>, MeshError> {
    let nz = axial_zones.len();
    let n_hex = map.assemblies.len();
    let total = nz
        .checked_mul(n_hex)
        .and_then(|v| v.checked_mul(cells_per_hex))
        .ok_or_else(|| {
            MeshError::InvalidGeometry("3D region count overflow".to_string())
        })?;
    let mut out = vec![0_usize; total];

    let stack_indices: Vec<usize> = axial_zones
        .iter()
        .enumerate()
        .filter_map(|(iz, z)| {
            matches!(
                z,
                AxialZoneKind::LowerBlanket
                    | AxialZoneKind::ActiveCore
                    | AxialZoneKind::UpperBlanket
            )
            .then_some(iz)
        })
        .collect();
    let active_indices: Vec<usize> = axial_zones
        .iter()
        .enumerate()
        .filter_map(|(iz, z)| matches!(z, AxialZoneKind::ActiveCore).then_some(iz))
        .collect();
    let active_lo = active_indices.first().copied().unwrap_or(0);
    let active_hi = active_indices
        .last()
        .copied()
        .unwrap_or_else(|| nz.saturating_sub(1));
    let n_active = active_indices.len().max(1);
    let cutoff_layer = |frac: f64| -> usize {
        let f = frac.clamp(0.0, 1.0);
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "f is clamped in [0.0, 1.0] and n_active is small axial plane count"
        )]
        let ins_layers = (f * usize_to_f64(n_active)).round() as usize;
        (active_hi + 1).saturating_sub(ins_layers.min(n_active))
    };
    let scp_in_cut = cutoff_layer(scp_inner_ins_frac);
    let scp_out_cut = cutoff_layer(scp_outer_ins_frac);
    let sac_cut = cutoff_layer(sac_ins_frac);
    let _ = stack_indices;

    for (iz, &ax) in axial_zones.iter().enumerate() {
        for (sa_idx, sa) in map.assemblies.iter().enumerate() {
            let reg = match (sa.zone, ax) {
                (AssemblyZone::InnerCoreMox, AxialZoneKind::ActiveCore) => regs.ic_mox,
                (AssemblyZone::OuterCoreMox, AxialZoneKind::ActiveCore) => regs.oc_mox,
                (
                    AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox,
                    AxialZoneKind::LowerBlanket | AxialZoneKind::UpperBlanket,
                ) => regs.ax_blanket,
                (
                    AssemblyZone::RadialBlanket,
                    AxialZoneKind::LowerBlanket
                    | AxialZoneKind::ActiveCore
                    | AxialZoneKind::UpperBlanket,
                ) => regs.rad_blanket,
                (
                    AssemblyZone::InnerCoreMox
                    | AssemblyZone::OuterCoreMox
                    | AssemblyZone::RadialBlanket,
                    AxialZoneKind::LowerPlenum | AxialZoneKind::UpperPlenum,
                ) => regs.na_plenum,
                (AssemblyZone::MainControlRod, _) => {
                    let cut = match sa.cr_bank {
                        ControlRodBank::ScpInner => scp_in_cut,
                        _ => scp_out_cut,
                    };
                    if iz >= cut && iz >= active_lo {
                        regs.scp_abs
                    } else {
                        regs.scp_foll
                    }
                }
                (AssemblyZone::BackupShutdown, _) => {
                    if iz >= sac_cut && iz >= active_lo {
                        regs.sac_abs
                    } else {
                        regs.scp_foll
                    }
                }
                (AssemblyZone::SteelDiluent, _) => regs.dimep_dil,
                (AssemblyZone::NeutronGuide, _) => regs.neutron_guide,
                (AssemblyZone::SteelReflector, _) => regs.steel_refl,
            };
            for sub in 0..cells_per_hex {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cells_per_hex)
                    .ok_or_else(|| {
                        MeshError::InvalidGeometry("C17 prism index overflow".to_string())
                    })?;
                out[cell] = reg;
            }
        }
    }
    Ok(out)
}

/// Six CCW unit corner offsets `(du, dv)` in the scaled triangular lattice (`u` along `+x`,
/// `v` along `60°`).
const CORNER_DIRS: [(i64, i64); 6] = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];

/// Deduplicates a vertex at integer lattice key `(iu, iv)` (scaled by `k_i64`) and maps it to
/// Cartesian `[x, y]` `[cm]`, preventing floating-point seam cracks between neighbors.
fn intern_lattice_point(
    pt_map: &mut BTreeMap<(i64, i64), u32>,
    points_2d: &mut Vec<[f64; 2]>,
    key: (i64, i64),
    side: f64,
    pitch_cm: f64,
    k_i64: i64,
) -> Result<u32, MeshError> {
    if let Some(&idx) = pt_map.get(&key) {
        return Ok(idx);
    }
    let idx = u32::try_from(points_2d.len()).map_err(|_| {
        MeshError::InvalidGeometry("hex lattice vertex count exceeds u32".to_string())
    })?;
    let kf = i64_to_f64(k_i64);
    let x = side * (i64_to_f64(key.0) + 0.5 * i64_to_f64(key.1)) / kf;
    let y = 0.5 * pitch_cm * i64_to_f64(key.1) / kf;
    points_2d.push([x, y]);
    pt_map.insert(key, idx);
    Ok(idx)
}

/// Flat-topped hexagonal 2D lattice mesh (`Hex1` or `6 * k^2` equilateral triangles per hex).
#[derive(Clone, Debug, PartialEq)]
pub struct Hex2dMesh {
    subdivision: HexSubdivision,
    cold_pitch_cm: f64,
    pitch_cm: f64,
    axial_buckling_sq: Option<f64>,
    regions: Vec<usize>,
    cold_points_2d: Vec<[f64; 2]>,
    points_2d: Vec<[f64; 2]>,
    verts_per_cell: usize,
    cell_vertices: Vec<u32>,
    cold_volumes: Vec<f64>,
    volumes: Vec<f64>,
    cold_centroids: Vec<[f64; 3]>,
    centroids: Vec<[f64; 3]>,
    faces: Vec<FaceDescriptor>,
    cold_face_areas: Vec<f64>,
    cold_face_d_owner: Vec<f64>,
    cold_face_d_neighbor: Vec<Option<f64>>,
    cold_face_centers: Vec<[f64; 3]>,
    /// Number of cells belonging to each input hex assembly (`1` for `Hex1`, `6*k*k` for `Tri(k)`).
    cells_per_hex: usize,
}

/// Output tuple `(points_2d, cell_vertices, regions, volumes, centroids, cell_d_norm)`.
type HexCellBuild = (
    Vec<[f64; 2]>,
    Vec<u32>,
    Vec<usize>,
    Vec<f64>,
    Vec<[f64; 3]>,
    Vec<f64>,
);

/// Maps sub-triangle centroid keys `(su, sv)` to cell indices plus the central `(0, 0)` hex range.
type TriQuotientMaps = (BTreeMap<(i64, i64), usize>, Option<(usize, usize)>);

/// Assembled 2D face descriptors paired with immutable cold-reference metrics for expansion.
struct HexFaceBuild {
    faces: Vec<FaceDescriptor>,
    cold_face_areas: Vec<f64>,
    cold_face_d_owner: Vec<f64>,
    cold_face_d_neighbor: Vec<Option<f64>>,
    cold_face_centers: Vec<[f64; 3]>,
}

impl Hex2dMesh {
    /// Builds a 2D hexagonal lattice mesh from `(q, r)` assembly coordinates and per-hex region IDs.
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` if `coords` is empty, duplicates exist, `pitch_cm <= 0`,
    /// or non-manifold polygon edges are encountered.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "ergonomic public constructor takes owned BoundaryCond matching RzMesh::new"
    )]
    pub fn new(
        coords: &[AxialCoord],
        hex_regions: &[usize],
        pitch_cm: f64,
        subdivision: HexSubdivision,
        axial_buckling_sq: Option<f64>,
        default_bc: BoundaryCond,
    ) -> Result<Self, MeshError> {
        let (k_sub, cells_per_hex, verts_per_cell) = Self::validate_hex2d_inputs(
            coords,
            hex_regions,
            pitch_cm,
            subdivision,
            axial_buckling_sq,
        )?;

        let (points_2d, cell_vertices, regions, volumes, centroids, cell_d_norm) =
            Self::build_hex2d_cells(
                coords,
                hex_regions,
                pitch_cm,
                subdivision,
                k_sub,
                cells_per_hex,
                verts_per_cell,
            )?;

        let face_build = Self::build_hex2d_faces(
            &points_2d,
            &cell_vertices,
            verts_per_cell,
            &cell_d_norm,
            &default_bc,
        )?;

        let mesh = Self {
            subdivision,
            cold_pitch_cm: pitch_cm,
            pitch_cm,
            axial_buckling_sq,
            regions,
            cold_points_2d: points_2d.clone(),
            points_2d,
            verts_per_cell,
            cell_vertices,
            cold_volumes: volumes.clone(),
            volumes,
            cold_centroids: centroids.clone(),
            centroids,
            faces: face_build.faces,
            cold_face_areas: face_build.cold_face_areas,
            cold_face_d_owner: face_build.cold_face_d_owner,
            cold_face_d_neighbor: face_build.cold_face_d_neighbor,
            cold_face_centers: face_build.cold_face_centers,
            cells_per_hex,
        };
        mesh.validate_topology()?;
        Ok(mesh)
    }

    /// Applies exact `C_3` (`120°`) rotational quotient boundary conditions on `Hex1` and `Tri(k)`
    /// sectors (pairing interior cut faces directly across `R120` orbits and scaling the fixed
    /// central hex `(0, 0)` volume and internal/adjacent cut face areas by `1/3`), while leaving
    /// true outer core perimeter faces at vacuum (`Albedo(0.0)`).
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` if `num_groups == 0`, periodic partner lookup fails,
    /// or topology validation fails.
    pub fn apply_sector120_symmetry_bcs(
        &mut self,
        outer_ring: usize,
        num_groups: usize,
    ) -> Result<(), MeshError> {
        if num_groups == 0 {
            return Err(MeshError::InvalidGeometry(
                "num_groups must be >= 1 for symmetry BCs".to_string(),
            ));
        }
        match self.subdivision {
            HexSubdivision::Hex1 => {
                self.apply_sector120_quotient_hex1(outer_ring, num_groups)
            }
            HexSubdivision::Tri(k_sub) => {
                self.apply_sector120_quotient_tri(k_sub, outer_ring, num_groups)
            }
        }
    }

    /// Maps a `Tri(k_sub)` cell centroid `(cx, cy)` `[cm]` to `((q, r), (su, sv))`, where `(su, sv)`
    /// is its unique integer coordinate on the `3 * k_sub`-refined `(u, v)` triangular lattice.
    fn tri_lattice_coords(
        &self,
        k_sub: usize,
        cx: f64,
        cy: f64,
    ) -> ((i32, i32), (i64, i64)) {
        let sqrt3 = 3.0_f64.sqrt();
        let side = self.pitch_cm / sqrt3;
        let kf = usize_to_f64(k_sub);
        let qf = (2.0 / 3.0) * cx / side;
        let rf = (cy / self.pitch_cm) - 0.5 * qf;
        let a = cube_round_axial(qf, rf);
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "rounded integer sub-triangle lattice sum coordinates fit cleanly in i64"
        )]
        let sv = (6.0 * cy * kf / self.pitch_cm).round() as i64;
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "rounded integer sub-triangle lattice sum coordinates fit cleanly in i64"
        )]
        let su = (3.0 * cx * kf / side - 0.5 * i64_to_f64(sv)).round() as i64;
        ((a.q, a.r), (su, sv))
    }

    /// Indexes every `Tri(k_sub)` cell by its integer `(su, sv)` centroid key and locates the
    /// contiguous cell range of the central `(0, 0)` hex if present in the sector.
    fn build_tri_quotient_maps(
        &self,
        k_sub: usize,
    ) -> Result<TriQuotientMaps, MeshError> {
        let cph = self.cells_per_hex;
        let mut tri_key_to_cell: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        for (c, cen) in self.centroids.iter().enumerate() {
            let (_, key) = self.tri_lattice_coords(k_sub, cen[0], cen[1]);
            if tri_key_to_cell.insert(key, c).is_some() {
                return Err(MeshError::InvalidGeometry(format!(
                    "duplicate Tri({k_sub}) centroid key {key:?}"
                )));
            }
        }
        let n_hex = self.centroids.len() / cph;
        let inv_cph = 1.0 / usize_to_f64(cph);
        let mut center_range = None;
        for h in 0..n_hex {
            let start = h * cph;
            let end = start + cph;
            let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
            for cen in &self.centroids[start..end] {
                sx += cen[0];
                sy += cen[1];
            }
            let (qr, _) = self.tri_lattice_coords(k_sub, sx * inv_cph, sy * inv_cph);
            if qr == (0, 0) {
                center_range = Some((start, end));
                break;
            }
        }
        Ok((tri_key_to_cell, center_range))
    }

    /// Converts a `Tri(k)` sector cut face at `f_idx` into a periodic interior face paired with
    /// `target`, keeping only canonical `owner < target` entries (or scaling central `(0, 0)`
    /// self-orbit faces by `1/3` and summing coincident pairs into `add_areas`).
    fn link_tri_cut_face(
        &mut self,
        f_idx: usize,
        target: usize,
        in_center: bool,
        pair_to_face: &mut BTreeMap<(usize, usize), usize>,
        keep: &mut [bool],
        add_areas: &mut Vec<(usize, f64)>,
    ) {
        let owner = self.faces[f_idx].owner;
        if in_center {
            let area_scaled = self.faces[f_idx].area_cm2 / 3.0;
            self.faces[f_idx].area_cm2 = area_scaled;
            self.cold_face_areas[f_idx] /= 3.0;
            let pair = (owner.min(target), owner.max(target));
            if let Some(&existing_idx) = pair_to_face.get(&pair) {
                add_areas.push((existing_idx, area_scaled));
                keep[f_idx] = false;
            } else {
                let d_own = self.faces[f_idx].d_owner_cm;
                self.faces[f_idx].kind = FaceKind::Interior {
                    neighbor: target,
                    d_neighbor_cm: d_own,
                };
                self.cold_face_d_neighbor[f_idx] = Some(self.cold_face_d_owner[f_idx]);
                pair_to_face.insert(pair, f_idx);
            }
        } else if owner < target {
            if let Some(&existing_idx) = pair_to_face.get(&(owner, target)) {
                let area_add = self.faces[f_idx].area_cm2;
                add_areas.push((existing_idx, area_add));
                keep[f_idx] = false;
            } else {
                let d_own = self.faces[f_idx].d_owner_cm;
                self.faces[f_idx].kind = FaceKind::Interior {
                    neighbor: target,
                    d_neighbor_cm: d_own,
                };
                self.cold_face_d_neighbor[f_idx] = Some(self.cold_face_d_owner[f_idx]);
                pair_to_face.insert((owner, target), f_idx);
            }
        } else {
            keep[f_idx] = false;
        }
    }

    /// Applies exact `120°` (`C_3`) rotational quotient stitching on a `Tri(k_sub)` sector mesh,
    /// leaving outer core perimeter faces at vacuum (`Albedo(0.0)`).
    fn apply_sector120_quotient_tri(
        &mut self,
        k_sub: usize,
        outer_ring: usize,
        num_groups: usize,
    ) -> Result<(), MeshError> {
        let (tri_key_to_cell, center_range) = self.build_tri_quotient_maps(k_sub)?;
        if let Some((cs, ce)) = center_range {
            for c in cs..ce {
                self.volumes[c] /= 3.0;
                self.cold_volumes[c] /= 3.0;
            }
            for (f_idx, f) in self.faces.iter_mut().enumerate() {
                if let FaceKind::Interior { neighbor, .. } = f.kind
                    && ((cs..ce).contains(&f.owner) || (cs..ce).contains(&neighbor))
                {
                    f.area_cm2 /= 3.0;
                    self.cold_face_areas[f_idx] /= 3.0;
                }
            }
        }

        let mut pair_to_face: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (idx, f) in self.faces.iter().enumerate() {
            if let FaceKind::Interior { neighbor, .. } = f.kind {
                pair_to_face.insert((f.owner.min(neighbor), f.owner.max(neighbor)), idx);
            }
        }

        let mut keep = vec![true; self.faces.len()];
        let mut add_areas: Vec<(usize, f64)> = Vec::new();
        for f_idx in 0..self.faces.len() {
            let FaceKind::Boundary(_) = self.faces[f_idx].kind else {
                continue;
            };
            let owner = self.faces[f_idx].owner;
            let oc = self.centroids[owner];
            let fc = self.faces[f_idx].center_cm;
            // Reflect centroid across the face midpoint to identify the virtual neighbor cell.
            let px = 2.0 * fc[0] - oc[0];
            let py = 2.0 * fc[1] - oc[1];
            let (nbr_qr, (su, sv)) = self.tri_lattice_coords(k_sub, px, py);
            let nbr_ring = hex_ring_of(nbr_qr.0, nbr_qr.1);
            if nbr_ring > outer_ring || in_sector120_fundamental(nbr_qr.0, nbr_qr.1) {
                self.faces[f_idx].kind =
                    FaceKind::Boundary(BoundaryCond::Albedo(vec![0.0; num_groups]));
                continue;
            }
            // `(u, v)` shares the exact `R120(a, b) = (-a - b, a)` / `R240(a, b) = (b, -a - b)`
            // rotation law with axial `(q, r)`.
            let r1 = (-nbr_qr.0 - nbr_qr.1, nbr_qr.0);
            let canon_key = if in_sector120_fundamental(r1.0, r1.1) {
                (-su - sv, su)
            } else {
                let r2 = (nbr_qr.1, -nbr_qr.0 - nbr_qr.1);
                if !in_sector120_fundamental(r2.0, r2.1) {
                    return Err(MeshError::InvalidGeometry(
                        "Tri(k) C23 sector canonical rotation failed".to_string(),
                    ));
                }
                (sv, -su - sv)
            };
            let Some(&target) = tri_key_to_cell.get(&canon_key) else {
                return Err(MeshError::InvalidGeometry(format!(
                    "Tri({k_sub}) sector120 periodic partner {canon_key:?} missing"
                )));
            };
            let in_center =
                center_range.is_some_and(|(cs, ce)| (cs..ce).contains(&owner));
            self.link_tri_cut_face(
                f_idx,
                target,
                in_center,
                &mut pair_to_face,
                &mut keep,
                &mut add_areas,
            );
        }
        for (idx, add_a) in add_areas {
            self.faces[idx].area_cm2 += add_a;
            self.cold_face_areas[idx] += add_a;
        }
        self.compact_faces_by_mask(&keep);
        self.validate_topology()
    }

    /// Compacts `faces` and parallel cold-reference metric arrays in place according to `keep`
    /// using swap-and-truncate (does not preserve face order).
    fn compact_faces_by_mask(&mut self, keep: &[bool]) {
        let mut w = 0_usize;
        for (i, &keep_flag) in keep.iter().enumerate() {
            if keep_flag {
                if w != i {
                    self.faces.swap(w, i);
                    self.cold_face_areas.swap(w, i);
                    self.cold_face_d_owner.swap(w, i);
                    self.cold_face_d_neighbor.swap(w, i);
                    self.cold_face_centers.swap(w, i);
                }
                w += 1;
            }
        }
        self.faces.truncate(w);
        self.cold_face_areas.truncate(w);
        self.cold_face_d_owner.truncate(w);
        self.cold_face_d_neighbor.truncate(w);
        self.cold_face_centers.truncate(w);
    }

    /// Applies exact `120°` (`C_3`) rotational quotient stitching on a `Hex1` sector mesh,
    /// scaling the fixed `(0, 0)` hex volume by `1/3` and setting its cut faces reflective.
    fn apply_sector120_quotient_hex1(
        &mut self,
        outer_ring: usize,
        num_groups: usize,
    ) -> Result<(), MeshError> {
        let sqrt3 = 3.0_f64.sqrt();
        let side = self.pitch_cm / sqrt3;
        let to_axial = |cx: f64, cy: f64| -> (i32, i32) {
            let qf = (2.0 / 3.0) * cx / side;
            let rf = (cy / self.pitch_cm) - 0.5 * qf;
            let a = cube_round_axial(qf, rf);
            (a.q, a.r)
        };
        let mut qr_to_cell: BTreeMap<(i32, i32), usize> = BTreeMap::new();
        for (c, cen) in self.centroids.iter().enumerate() {
            qr_to_cell.insert(to_axial(cen[0], cen[1]), c);
        }
        let center_cell = qr_to_cell.get(&(0, 0)).copied();
        if let Some(cc) = center_cell {
            self.volumes[cc] /= 3.0;
            self.cold_volumes[cc] /= 3.0;
        }
        let mut pair_to_face: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (idx, f) in self.faces.iter().enumerate() {
            if let FaceKind::Interior { neighbor, .. } = f.kind {
                pair_to_face.insert((f.owner.min(neighbor), f.owner.max(neighbor)), idx);
            }
        }
        let mut keep = vec![true; self.faces.len()];
        let mut double_area_faces = Vec::new();
        for (f_idx, keep_flag) in keep.iter_mut().enumerate() {
            let FaceKind::Boundary(_) = self.faces[f_idx].kind else {
                continue;
            };
            let owner = self.faces[f_idx].owner;
            let oc = self.centroids[owner];
            let fc = self.faces[f_idx].center_cm;
            let nbr = to_axial(fc[0] + (fc[0] - oc[0]), fc[1] + (fc[1] - oc[1]));
            let nbr_ring = hex_ring_of(nbr.0, nbr.1);
            let is_cut =
                nbr_ring <= outer_ring && !in_sector120_fundamental(nbr.0, nbr.1);
            if !is_cut {
                self.faces[f_idx].kind =
                    FaceKind::Boundary(BoundaryCond::Albedo(vec![0.0; num_groups]));
                continue;
            }
            if center_cell == Some(owner) {
                // Center hex is fixed under C_3, so its cut faces act as zero-net-current walls.
                self.faces[f_idx].kind =
                    FaceKind::Boundary(BoundaryCond::Albedo(vec![1.0; num_groups]));
                continue;
            }
            let Some(canon) = canonical_sector120_coord(nbr.0, nbr.1) else {
                return Err(MeshError::InvalidGeometry(
                    "C23 sector canonical lookup failed".to_string(),
                ));
            };
            let Some(&target) = qr_to_cell.get(&canon) else {
                return Err(MeshError::InvalidGeometry(format!(
                    "sector120 periodic partner {canon:?} missing"
                )));
            };
            if owner < target {
                if let Some(&existing_idx) = pair_to_face.get(&(owner, target)) {
                    double_area_faces.push(existing_idx);
                    *keep_flag = false;
                } else {
                    let d_own = self.faces[f_idx].d_owner_cm;
                    self.faces[f_idx].kind = FaceKind::Interior {
                        neighbor: target,
                        d_neighbor_cm: d_own,
                    };
                    self.cold_face_d_neighbor[f_idx] =
                        Some(self.cold_face_d_owner[f_idx]);
                }
            } else {
                *keep_flag = false;
            }
        }
        for idx in double_area_faces {
            self.faces[idx].area_cm2 *= 2.0;
            self.cold_face_areas[idx] *= 2.0;
        }
        self.compact_faces_by_mask(&keep);
        self.validate_topology()
    }

    /// Validates `Hex2dMesh` constructor inputs and returns `(k_sub, cells_per_hex, verts_per_cell)`.
    fn validate_hex2d_inputs(
        coords: &[AxialCoord],
        hex_regions: &[usize],
        pitch_cm: f64,
        subdivision: HexSubdivision,
        axial_buckling_sq: Option<f64>,
    ) -> Result<(usize, usize, usize), MeshError> {
        if coords.is_empty() {
            return Err(MeshError::InvalidGeometry(
                "coords must contain at least one hexagon".to_string(),
            ));
        }
        if coords.len() != hex_regions.len() {
            return Err(MeshError::InvalidGeometry(format!(
                "coords len ({}) != hex_regions len ({})",
                coords.len(),
                hex_regions.len()
            )));
        }
        if !pitch_cm.is_finite() || pitch_cm <= 0.0 {
            return Err(MeshError::InvalidGeometry(format!(
                "pitch_cm={pitch_cm} must be finite and > 0"
            )));
        }
        if let Some(bz2) = axial_buckling_sq
            && (!bz2.is_finite() || bz2 < 0.0)
        {
            return Err(MeshError::InvalidGeometry(
                "axial_buckling_sq must be finite and >= 0.0".to_string(),
            ));
        }
        let mut seen_coords = BTreeMap::new();
        for (i, &c) in coords.iter().enumerate() {
            if seen_coords.insert(c, i).is_some() {
                return Err(MeshError::InvalidGeometry(format!(
                    "duplicate AxialCoord ({}, {})",
                    c.q, c.r
                )));
            }
        }
        match subdivision {
            HexSubdivision::Hex1 => Ok((1_usize, 1_usize, 6_usize)),
            HexSubdivision::Tri(0) => Err(MeshError::InvalidGeometry(
                "HexSubdivision::Tri(k) requires k >= 1".to_string(),
            )),
            HexSubdivision::Tri(k) => {
                let cph =
                    k.checked_mul(k)
                        .and_then(|v| v.checked_mul(6))
                        .ok_or_else(|| {
                            MeshError::InvalidGeometry(
                                "HexSubdivision::Tri(k) cell count overflow".to_string(),
                            )
                        })?;
                Ok((k, cph, 3_usize))
            }
        }
    }

    /// Tessellates input hexagons into interned `Hex1` or contiguous `6 * k^2` `Tri(k)` cells
    /// (`m` in `0..6` sextant order), returning cell geometry and uniform normal distances
    /// (`0.5 * pitch_cm` for `Hex1`, inradius `s_tri / (2 * sqrt(3))` for `Tri(k)`).
    #[allow(
        clippy::too_many_lines,
        reason = "hexagonal and trigonal cell tessellation slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn build_hex2d_cells(
        coords: &[AxialCoord],
        hex_regions: &[usize],
        pitch_cm: f64,
        subdivision: HexSubdivision,
        k_sub: usize,
        cells_per_hex: usize,
        verts_per_cell: usize,
    ) -> Result<HexCellBuild, MeshError> {
        let sqrt3 = 3.0_f64.sqrt();
        let side = pitch_cm / sqrt3;
        let hex_area = 0.5 * sqrt3 * pitch_cm * pitch_cm;
        let k_i64 = i64::try_from(k_sub).map_err(|_| {
            MeshError::InvalidGeometry("HexSubdivision k exceeds i64".to_string())
        })?;
        let total_cells = coords.len().checked_mul(cells_per_hex).ok_or_else(|| {
            MeshError::InvalidGeometry("hex total cell count overflow".to_string())
        })?;

        let mut pt_map: BTreeMap<(i64, i64), u32> = BTreeMap::new();
        let mut points_2d: Vec<[f64; 2]> = Vec::new();
        let mut cell_vertices: Vec<u32> =
            Vec::with_capacity(total_cells * verts_per_cell);
        let mut regions: Vec<usize> = Vec::with_capacity(total_cells);
        let mut volumes: Vec<f64> = Vec::with_capacity(total_cells);
        let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(total_cells);
        let mut cell_d_norm: Vec<f64> = Vec::with_capacity(total_cells);

        for (h_idx, &coord) in coords.iter().enumerate() {
            let qi = i64::from(coord.q);
            let ri = i64::from(coord.r);
            let iu_c = k_i64.checked_mul(qi - ri).ok_or_else(|| {
                MeshError::InvalidGeometry("hex lattice coordinate overflow".to_string())
            })?;
            let iv_c = k_i64.checked_mul(qi + 2 * ri).ok_or_else(|| {
                MeshError::InvalidGeometry("hex lattice coordinate overflow".to_string())
            })?;
            let q = f64::from(coord.q);
            let r = f64::from(coord.r);
            let cx = 1.5 * side * q;
            let cy = pitch_cm * (r + 0.5 * q);

            match subdivision {
                HexSubdivision::Hex1 => {
                    for &(du, dv) in &CORNER_DIRS {
                        let key = (iu_c + k_i64 * du, iv_c + k_i64 * dv);
                        let v_idx = intern_lattice_point(
                            &mut pt_map,
                            &mut points_2d,
                            key,
                            side,
                            pitch_cm,
                            k_i64,
                        )?;
                        cell_vertices.push(v_idx);
                    }
                    regions.push(hex_regions[h_idx]);
                    volumes.push(hex_area);
                    centroids.push([cx, cy, 0.0]);
                    cell_d_norm.push(0.5 * pitch_cm);
                }
                HexSubdivision::Tri(k) => {
                    let s_tri = side / usize_to_f64(k);
                    let tri_area = 0.25 * sqrt3 * s_tri * s_tri;
                    let d_tri = s_tri / (2.0 * sqrt3);
                    for m in 0..6 {
                        let d1 = CORNER_DIRS[m];
                        let d2 = CORNER_DIRS[(m + 1) % 6];
                        let mut grid = vec![vec![0_u32; k + 1]; k + 1];
                        for (a, row) in grid.iter_mut().enumerate().take(k + 1) {
                            let ai = i64::try_from(a).map_err(|_| {
                                MeshError::InvalidGeometry(
                                    "tri index overflow".to_string(),
                                )
                            })?;
                            for (b, slot) in row.iter_mut().enumerate().take((k - a) + 1)
                            {
                                let bi = i64::try_from(b).map_err(|_| {
                                    MeshError::InvalidGeometry(
                                        "tri index overflow".to_string(),
                                    )
                                })?;
                                let key = (
                                    iu_c + ai * d1.0 + bi * d2.0,
                                    iv_c + ai * d1.1 + bi * d2.1,
                                );
                                *slot = intern_lattice_point(
                                    &mut pt_map,
                                    &mut points_2d,
                                    key,
                                    side,
                                    pitch_cm,
                                    k_i64,
                                )?;
                            }
                        }
                        let mut push_tri = |i0: u32, i1: u32, i2: u32| {
                            let p0 = points_2d[u32_to_usize(i0)];
                            let p1 = points_2d[u32_to_usize(i1)];
                            let p2 = points_2d[u32_to_usize(i2)];
                            let tc = [
                                (p0[0] + p1[0] + p2[0]) / 3.0,
                                (p0[1] + p1[1] + p2[1]) / 3.0,
                                0.0,
                            ];
                            cell_vertices.extend_from_slice(&[i0, i1, i2]);
                            regions.push(hex_regions[h_idx]);
                            volumes.push(tri_area);
                            centroids.push(tc);
                            cell_d_norm.push(d_tri);
                        };
                        // Each sextant emits k^2 contiguous triangles (upward + downward pairs)
                        // with consistent CCW winding so `C27` CMFD blocks align with hex layers.
                        for a in 0..k {
                            for b in 0..(k - a) {
                                push_tri(grid[a][b], grid[a + 1][b], grid[a][b + 1]);
                                if a + b + 2 <= k {
                                    push_tri(
                                        grid[a + 1][b],
                                        grid[a + 1][b + 1],
                                        grid[a][b + 1],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok((
            points_2d,
            cell_vertices,
            regions,
            volumes,
            centroids,
            cell_d_norm,
        ))
    }

    /// Builds unique undirected face descriptors from `cell_vertices`, rejecting non-manifold
    /// edges shared by more than two cells.
    fn build_hex2d_faces(
        points_2d: &[[f64; 2]],
        cell_vertices: &[u32],
        verts_per_cell: usize,
        cell_d_norm: &[f64],
        default_bc: &BoundaryCond,
    ) -> Result<HexFaceBuild, MeshError> {
        let mut edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (cell_id, verts) in cell_vertices.chunks_exact(verts_per_cell).enumerate() {
            for e in 0..verts_per_cell {
                let u = u32_to_usize(verts[e]);
                let v = u32_to_usize(verts[(e + 1) % verts_per_cell]);
                let key = if u < v { (u, v) } else { (v, u) };
                edge_map.entry(key).or_default().push(cell_id);
            }
        }

        let mut faces = Vec::with_capacity(edge_map.len());
        let mut cold_face_areas = Vec::with_capacity(edge_map.len());
        let mut cold_face_d_owner = Vec::with_capacity(edge_map.len());
        let mut cold_face_d_neighbor = Vec::with_capacity(edge_map.len());
        let mut cold_face_centers = Vec::with_capacity(edge_map.len());

        for ((u, v), inc) in edge_map {
            let pu = points_2d[u];
            let pv = points_2d[v];
            let area = (pv[0] - pu[0]).hypot(pv[1] - pu[1]);
            let center = [
                f64::midpoint(pu[0], pv[0]),
                f64::midpoint(pu[1], pv[1]),
                0.0,
            ];
            match inc.as_slice() {
                [owner] => {
                    let d_own = cell_d_norm[*owner];
                    faces.push(FaceDescriptor {
                        owner: *owner,
                        kind: FaceKind::Boundary(default_bc.clone()),
                        area_cm2: area,
                        d_owner_cm: d_own,
                        center_cm: center,
                    });
                    cold_face_areas.push(area);
                    cold_face_d_owner.push(d_own);
                    cold_face_d_neighbor.push(None);
                    cold_face_centers.push(center);
                }
                [owner, neighbor] => {
                    let d_own = cell_d_norm[*owner];
                    let d_nei = cell_d_norm[*neighbor];
                    faces.push(FaceDescriptor {
                        owner: *owner,
                        kind: FaceKind::Interior {
                            neighbor: *neighbor,
                            d_neighbor_cm: d_nei,
                        },
                        area_cm2: area,
                        d_owner_cm: d_own,
                        center_cm: center,
                    });
                    cold_face_areas.push(area);
                    cold_face_d_owner.push(d_own);
                    cold_face_d_neighbor.push(Some(d_nei));
                    cold_face_centers.push(center);
                }
                other => {
                    return Err(MeshError::InvalidGeometry(format!(
                        "non-manifold hex edge ({u}, {v}) shared by {} cells",
                        other.len()
                    )));
                }
            }
        }
        Ok(HexFaceBuild {
            faces,
            cold_face_areas,
            cold_face_d_owner,
            cold_face_d_neighbor,
            cold_face_centers,
        })
    }

    /// Number of 2D cells belonging to each hexagonal assembly (`1` or `6*k*k`).
    #[must_use]
    pub fn cells_per_hex(&self) -> usize {
        self.cells_per_hex
    }

    /// Flat-to-flat assembly pitch `[cm]`.
    #[must_use]
    pub fn pitch_cm(&self) -> f64 {
        self.pitch_cm
    }

    /// Sub-assembly tessellation mode (`Hex1` or `Tri(k)`).
    #[must_use]
    pub fn subdivision(&self) -> HexSubdivision {
        self.subdivision
    }

    /// Unique 2D vertex coordinates `(x, y)` `[cm]`.
    #[must_use]
    pub fn points_2d(&self) -> &[[f64; 2]] {
        &self.points_2d
    }

    /// Number of vertices per polygon cell (`6` for `Hex1`, `3` for `Tri(k)`).
    #[must_use]
    pub fn verts_per_cell(&self) -> usize {
        self.verts_per_cell
    }

    /// Flat cell-vertex index list (`len == num_cells() * verts_per_cell()`).
    #[must_use]
    pub fn cell_vertices(&self) -> &[u32] {
        &self.cell_vertices
    }
}

impl GeometryEngine for Hex2dMesh {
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
        self.axial_buckling_sq
    }

    fn cmfd_spatial_block(&self) -> usize {
        self.cells_per_hex()
    }

    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]) -> Result<(), MeshError> {
        if !eps_r.is_finite() || eps_r <= -1.0 {
            return Err(MeshError::InvalidGeometry(format!(
                "invalid radial strain eps_r={eps_r}"
            )));
        }
        if eps_z.iter().any(|&e| !e.is_finite() || e <= -1.0) {
            return Err(MeshError::InvalidGeometry(
                "eps_z contains invalid strain <= -1.0 or non-finite".to_string(),
            ));
        }
        let s = 1.0 + eps_r;
        let s2 = s * s;
        let new_pitch = self.cold_pitch_cm * s;
        if !new_pitch.is_finite() || new_pitch <= 0.0 {
            return Err(MeshError::InvalidGeometry(
                "expanded pitch_cm underflowed/overflowed".to_string(),
            ));
        }
        let new_points_2d: Vec<[f64; 2]> = self
            .cold_points_2d
            .iter()
            .map(|p0| [p0[0] * s, p0[1] * s])
            .collect();
        let new_volumes: Vec<f64> = self.cold_volumes.iter().map(|&v0| v0 * s2).collect();
        let new_centroids: Vec<[f64; 3]> = self
            .cold_centroids
            .iter()
            .map(|c0| [c0[0] * s, c0[1] * s, c0[2]])
            .collect();
        let mut new_faces = self.faces.clone();
        for (f_idx, f) in new_faces.iter_mut().enumerate() {
            f.area_cm2 = self.cold_face_areas[f_idx] * s;
            f.d_owner_cm = self.cold_face_d_owner[f_idx] * s;
            let c0 = self.cold_face_centers[f_idx];
            f.center_cm = [c0[0] * s, c0[1] * s, c0[2]];
            if let FaceKind::Interior { d_neighbor_cm, .. } = &mut f.kind {
                let cold_dn = self.cold_face_d_neighbor[f_idx].ok_or_else(|| {
                    MeshError::InvalidGeometry(
                        "interior face missing cold neighbor d".to_string(),
                    )
                })?;
                *d_neighbor_cm = cold_dn * s;
            }
        }
        if new_volumes.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || new_faces.iter().any(|f| {
                !f.area_cm2.is_finite()
                    || f.area_cm2 <= 0.0
                    || !f.d_owner_cm.is_finite()
                    || f.d_owner_cm <= 0.0
            })
        {
            return Err(MeshError::InvalidGeometry(
                "expanded Hex2dMesh geometry became non-finite or non-positive"
                    .to_string(),
            ));
        }
        check_expansion_preserved(self.num_cells(), &self.faces, &new_faces)?;

        self.pitch_cm = new_pitch;
        self.points_2d = new_points_2d;
        self.volumes = new_volumes;
        self.centroids = new_centroids;
        self.faces = new_faces;
        self.validate_topology()?;
        Ok(())
    }

    fn export_vtk_geometry(&self) -> VtkGeometryData {
        let points: Vec<[f64; 3]> =
            self.points_2d.iter().map(|p| [p[0], p[1], 0.0]).collect();
        let n_cells = self.volumes.len();
        let mut connectivity = Vec::with_capacity(self.cell_vertices.len());
        let mut offsets = Vec::with_capacity(n_cells);
        let mut cell_types = Vec::with_capacity(n_cells);
        let vtk_ty = match self.subdivision {
            HexSubdivision::Hex1 => 7_u8,   // VTK_POLYGON
            HexSubdivision::Tri(_) => 5_u8, // VTK_TRIANGLE
        };
        for verts in self.cell_vertices.chunks_exact(self.verts_per_cell) {
            connectivity.extend_from_slice(verts);
            offsets.push(usize_to_u32(connectivity.len()).unwrap_or(u32::MAX));
            cell_types.push(vtk_ty);
        }
        VtkGeometryData {
            points,
            connectivity,
            offsets,
            cell_types,
        }
    }
}

/// 3D extruded Hexagonal-Z mesh combining a `Hex2dMesh` base with axial layers `z_edges`.
#[derive(Clone, Debug, PartialEq)]
pub struct HexZMesh {
    base_2d: Hex2dMesh,
    cold_z_edges: Vec<f64>,
    z_edges: Vec<f64>,
    regions: Vec<usize>,
    volumes: Vec<f64>,
    centroids: Vec<[f64; 3]>,
    faces: Vec<FaceDescriptor>,
    n_lateral_faces_per_layer: usize,
}

impl HexZMesh {
    /// Builds a 3D Hex-Z mesh extruded across `z_edges`.
    /// `cell_regions_3d` (optional): if `None`, extrudes `base_2d.cell_regions()` uniformly in `z`;
    /// if `Some(r)`, must have length `(z_edges.len() - 1) * base_2d.num_cells()`.
    ///
    /// # Errors
    /// Returns `MeshError::InvalidGeometry` if `z_edges` has fewer than 2 ascending edges or
    /// `cell_regions_3d` mismatches `nz * n2d`.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "ergonomic public constructor takes owned BoundaryCond matching RzMesh::new"
    )]
    pub fn new(
        base_2d: Hex2dMesh,
        z_edges: Vec<f64>,
        cell_regions_3d: Option<Vec<usize>>,
        axial_bc: BoundaryCond,
    ) -> Result<Self, MeshError> {
        if z_edges.len() < 2 || z_edges.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::InvalidGeometry(
                "z_edges must have >= 2 finite coordinates".to_string(),
            ));
        }
        for w in z_edges.windows(2) {
            if w[1] <= w[0] {
                return Err(MeshError::InvalidGeometry(
                    "z_edges must be strictly ascending".to_string(),
                ));
            }
        }
        let n2d = base_2d.num_cells();
        let nz = z_edges.len() - 1;
        let regions = if let Some(r) = cell_regions_3d {
            if r.len() != nz * n2d {
                return Err(MeshError::InvalidGeometry(format!(
                    "cell_regions_3d len ({}) != nz * n2d ({})",
                    r.len(),
                    nz * n2d
                )));
            }
            r
        } else {
            let mut r = Vec::with_capacity(nz * n2d);
            for _ in 0..nz {
                r.extend_from_slice(base_2d.cell_regions());
            }
            r
        };

        let cold_z_edges = z_edges.clone();
        let n_lateral_faces_per_layer = base_2d.faces().len();
        let (volumes, centroids, faces) =
            Self::build_3d(&base_2d, &z_edges, &axial_bc, None, None)?;

        let mesh = Self {
            base_2d,
            cold_z_edges,
            z_edges,
            regions,
            volumes,
            centroids,
            faces,
            n_lateral_faces_per_layer,
        };
        mesh.validate_topology()?;
        Ok(mesh)
    }

    /// Underlying 2D planar base mesh extruded into 3D.
    #[must_use]
    pub fn base_2d(&self) -> &Hex2dMesh {
        &self.base_2d
    }

    /// Number of extruded axial layers `N_z`.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.z_edges.len() - 1
    }

    /// Axial layer edge coordinates `[cm]` (`len == nz() + 1`).
    #[must_use]
    pub fn z_edges(&self) -> &[f64] {
        &self.z_edges
    }

    /// Extrudes 2D base metrics into 3D cells (`iz * n2d + i2d`) and emits layer-ordered lateral
    /// faces followed by column-ordered axial faces, optionally replaying saved BCs.
    fn build_3d(
        base_2d: &Hex2dMesh,
        z_edges: &[f64],
        axial_bc: &BoundaryCond,
        existing_lateral_bcs: Option<&[BoundaryCond]>,
        existing_axial_bcs: Option<&[BoundaryCond]>,
    ) -> Result<BuiltMeshGeom, MeshError> {
        let n2d = base_2d.num_cells();
        let nz = z_edges.len() - 1;
        let mut volumes = Vec::with_capacity(nz * n2d);
        let mut centroids = Vec::with_capacity(nz * n2d);
        for iz in 0..nz {
            let dz = z_edges[iz + 1] - z_edges[iz];
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            for i2d in 0..n2d {
                let c2 = base_2d.cell_centroids()[i2d];
                volumes.push(base_2d.cell_volumes()[i2d] * dz);
                centroids.push([c2[0], c2[1], z_mid]);
            }
        }

        let mut faces = Vec::with_capacity(nz * base_2d.faces().len() + (nz + 1) * n2d);
        Self::append_3d_lateral_faces(
            base_2d,
            z_edges,
            existing_lateral_bcs,
            &mut faces,
        )?;
        Self::append_3d_axial_faces(
            base_2d,
            z_edges,
            axial_bc,
            existing_axial_bcs,
            &mut faces,
        )?;
        Ok((volumes, centroids, faces))
    }

    /// Extrudes 2D faces across each axial layer (`area * dz [cm^2]`), preserving per-layer
    /// lateral boundary conditions when `existing_lateral_bcs` is provided.
    fn append_3d_lateral_faces(
        base_2d: &Hex2dMesh,
        z_edges: &[f64],
        existing_lateral_bcs: Option<&[BoundaryCond]>,
        faces: &mut Vec<FaceDescriptor>,
    ) -> Result<(), MeshError> {
        let n2d = base_2d.num_cells();
        let nz = z_edges.len() - 1;
        let mut lat_bc_idx = 0_usize;
        for iz in 0..nz {
            let dz = z_edges[iz + 1] - z_edges[iz];
            let z_mid = f64::midpoint(z_edges[iz], z_edges[iz + 1]);
            let offset = iz * n2d;
            for f2d in base_2d.faces() {
                let kind = match &f2d.kind {
                    FaceKind::Interior {
                        neighbor,
                        d_neighbor_cm,
                    } => FaceKind::Interior {
                        neighbor: offset + *neighbor,
                        d_neighbor_cm: *d_neighbor_cm,
                    },
                    FaceKind::Boundary(bc) => {
                        let preserved = if let Some(bcs) = existing_lateral_bcs {
                            let out = bcs
                                .get(lat_bc_idx)
                                .ok_or_else(|| {
                                    MeshError::InvalidGeometry(
                                        "HexZ lateral boundary condition count mismatch"
                                            .to_string(),
                                    )
                                })?
                                .clone();
                            lat_bc_idx += 1;
                            out
                        } else {
                            bc.clone()
                        };
                        FaceKind::Boundary(preserved)
                    }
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
        if let Some(bcs) = existing_lateral_bcs
            && lat_bc_idx != bcs.len()
        {
            return Err(MeshError::InvalidGeometry(
                "HexZ lateral boundary condition count mismatch".to_string(),
            ));
        }
        Ok(())
    }

    /// Emits bottom, interior axial, and top horizontal faces column-by-column (`area = cell_2d_vol`),
    /// preserving per-face axial BCs when `existing_axial_bcs` is provided.
    fn append_3d_axial_faces(
        base_2d: &Hex2dMesh,
        z_edges: &[f64],
        axial_bc: &BoundaryCond,
        existing_axial_bcs: Option<&[BoundaryCond]>,
        faces: &mut Vec<FaceDescriptor>,
    ) -> Result<(), MeshError> {
        let n2d = base_2d.num_cells();
        let nz = z_edges.len() - 1;
        let mut ax_bc_idx = 0_usize;
        let mut next_ax_bc = || -> Result<BoundaryCond, MeshError> {
            let out = if let Some(bcs) = existing_axial_bcs {
                bcs.get(ax_bc_idx)
                    .ok_or_else(|| {
                        MeshError::InvalidGeometry(
                            "HexZ axial boundary condition count mismatch".to_string(),
                        )
                    })?
                    .clone()
            } else {
                axial_bc.clone()
            };
            ax_bc_idx += 1;
            Ok(out)
        };

        for i2d in 0..n2d {
            let area_z = base_2d.cell_volumes()[i2d];
            let c2 = base_2d.cell_centroids()[i2d];
            let dz0 = z_edges[1] - z_edges[0];
            faces.push(FaceDescriptor {
                owner: i2d,
                kind: FaceKind::Boundary(next_ax_bc()?),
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
            let dzn = z_edges[nz] - z_edges[nz - 1];
            faces.push(FaceDescriptor {
                owner: (nz - 1) * n2d + i2d,
                kind: FaceKind::Boundary(next_ax_bc()?),
                area_cm2: area_z,
                d_owner_cm: 0.5 * dzn,
                center_cm: [c2[0], c2[1], z_edges[nz]],
            });
        }
        if let Some(bcs) = existing_axial_bcs
            && ax_bc_idx != bcs.len()
        {
            return Err(MeshError::InvalidGeometry(
                "HexZ axial boundary condition count mismatch".to_string(),
            ));
        }
        Ok(())
    }
}

impl GeometryEngine for HexZMesh {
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

    fn cmfd_spatial_block(&self) -> usize {
        self.base_2d.cells_per_hex()
    }

    fn apply_expansion(&mut self, eps_r: f64, eps_z: &[f64]) -> Result<(), MeshError> {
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
        let mut new_base = self.base_2d.clone();
        new_base.apply_expansion(eps_r, eps_z)?;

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
        if new_z_edges.iter().any(|v| !v.is_finite())
            || new_z_edges.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(MeshError::InvalidGeometry(
                "expanded z_edges are non-finite or not strictly ascending".to_string(),
            ));
        }

        let axial_start = nz * self.n_lateral_faces_per_layer;
        let existing_lateral_bcs: Vec<BoundaryCond> = self.faces[..axial_start]
            .iter()
            .filter_map(|f| match &f.kind {
                FaceKind::Boundary(bc) => Some(bc.clone()),
                FaceKind::Interior { .. } => None,
            })
            .collect();
        let existing_axial_bcs: Vec<BoundaryCond> = self.faces[axial_start..]
            .iter()
            .filter_map(|f| match &f.kind {
                FaceKind::Boundary(bc) => Some(bc.clone()),
                FaceKind::Interior { .. } => None,
            })
            .collect();
        let dummy = BoundaryCond::DirichletZero;
        let (volumes, centroids, faces) = Self::build_3d(
            &new_base,
            &new_z_edges,
            &dummy,
            Some(&existing_lateral_bcs),
            Some(&existing_axial_bcs),
        )?;
        check_expansion_preserved(self.num_cells(), &self.faces, &faces)?;

        self.base_2d = new_base;
        self.z_edges = new_z_edges;
        self.volumes = volumes;
        self.centroids = centroids;
        self.faces = faces;
        self.validate_topology()?;
        Ok(())
    }

    fn export_vtk_geometry(&self) -> VtkGeometryData {
        let n_pts_2d = self.base_2d.points_2d.len();
        let nz = self.nz();
        let mut points = Vec::with_capacity((nz + 1) * n_pts_2d);
        for &z in &self.z_edges {
            for &p2 in &self.base_2d.points_2d {
                points.push([p2[0], p2[1], z]);
            }
        }
        let n2d = self.base_2d.num_cells();
        let n_cells = nz * n2d;
        let mut connectivity =
            Vec::with_capacity(2 * nz * self.base_2d.cell_vertices.len());
        let mut offsets = Vec::with_capacity(n_cells);
        let mut cell_types = Vec::with_capacity(n_cells);
        let vtk_ty = match self.base_2d.subdivision {
            HexSubdivision::Hex1 => 16_u8,   // VTK_HEXAGONAL_PRISM
            HexSubdivision::Tri(_) => 13_u8, // VTK_WEDGE
        };

        for iz in 0..nz {
            let bot = usize_to_u32(iz * n_pts_2d).unwrap_or(u32::MAX);
            let top = usize_to_u32((iz + 1) * n_pts_2d).unwrap_or(u32::MAX);
            for verts in self
                .base_2d
                .cell_vertices
                .chunks_exact(self.base_2d.verts_per_cell)
            {
                match self.base_2d.subdivision {
                    HexSubdivision::Hex1 => {
                        for &v in verts {
                            connectivity.push(bot + v);
                        }
                        for &v in verts {
                            connectivity.push(top + v);
                        }
                    }
                    HexSubdivision::Tri(_) => {
                        // VTK_WEDGE (13) in VTK <= 9.6 / ParaView 5.x requires CW bottom (0,1,2)
                        // so RHR normal points away from top (3,4,5) (-z).
                        connectivity.extend_from_slice(&[
                            bot + verts[0],
                            bot + verts[2],
                            bot + verts[1],
                            top + verts[0],
                            top + verts[2],
                            top + verts[1],
                        ]);
                    }
                }
                offsets.push(usize_to_u32(connectivity.len()).unwrap_or(u32::MAX));
                cell_types.push(vtk_ty);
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

/// Continuous per-cell absorber volume fraction `eta in [0.0, 1.0]` for 3D Hex-Z partial-node
/// control-rod insertion (rod-cusping mitigation).
#[derive(Clone, Debug, PartialEq)]
pub struct AxialRodWeights {
    /// Per-cell absorber fraction (`len = nz * n_hex * cells_per_hex`), indexed via `prism_cell_index`.
    pub cell_rodded_frac: Vec<f64>,
}

/// Axial layer span and tip overlap fraction for one top-down control-rod bank (`C24`).
struct BankRodSpan {
    /// Axial layer containing the partially inserted rod tip (when `tip_frac > 0`).
    tip_layer: usize,
    /// Lowest axial layer that is fully rodded (`eta = 1.0`).
    full_start: usize,
    /// Absorber volume fraction in `[0.0, 1.0)` inside `tip_layer`.
    tip_frac: f64,
}

impl BankRodSpan {
    /// Decomposes continuous top-down insertion `ins_frac` in `[0.0, 1.0]` over `n_active`
    /// layers into fully rodded count plus tip fraction, validated via Creusot `C24`.
    fn from_ins_frac(
        active_lo: usize,
        active_hi: usize,
        n_active: usize,
        ins_frac: f64,
    ) -> Result<Self, MeshError> {
        if !ins_frac.is_finite() || !(0.0..=1.0).contains(&ins_frac) {
            return Err(MeshError::InvalidGeometry(format!(
                "control-rod insertion fraction {ins_frac} must be finite and in [0.0, 1.0]"
            )));
        }
        let raw_layers = ins_frac * usize_to_f64(n_active);
        let ins_layers =
            atome_kernel::cast::f64_to_usize_trunc(raw_layers.floor())?.min(n_active);
        let tip_frac = (raw_layers - usize_to_f64(ins_layers)).clamp(0.0, 1.0);
        let (tip_layer, full_start) = atome_kernel::nodal::rod_tip_axial_layer(
            active_lo, active_hi, n_active, ins_layers,
        )
        .ok_or_else(|| {
            MeshError::InvalidGeometry(
                "active axial span failed Creusot C24 rod_tip_axial_layer bounds"
                    .to_string(),
            )
        })?;
        Ok(Self {
            tip_layer,
            full_start,
            tip_frac,
        })
    }

    /// Returns the absorber volume fraction `eta` in `[0.0, 1.0]` for axial layer `iz`.
    fn layer_eta(&self, iz: usize, active_lo: usize, active_hi: usize) -> f64 {
        if iz >= self.full_start && iz >= active_lo {
            1.0
        } else if iz == self.tip_layer && iz >= active_lo && iz <= active_hi {
            self.tip_frac
        } else {
            0.0
        }
    }
}

/// Builds continuous per-cell absorber volume fractions `eta in [0.0, 1.0]` (`len = nz * n_hex * cells_per_hex`)
/// for top-down control-rod insertion, validated against Creusot `C24`
/// [`atome_kernel::nodal::rod_tip_axial_layer`].
///
/// Fully rodded layers (`iz >= full_start`) receive `1.0`, the single tip layer receives the exact
/// fractional overlap `0 < eta < 1` whenever `ins_frac * n_active` is non-integer, and layers
/// below the tip as well as non-control-rod assemblies receive `0.0`.
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if `cells_per_hex == 0`, `axial_zones` has no contiguous
/// `ActiveCore` span, any insertion fraction is outside `[0.0, 1.0]`, or cell indexing overflows.
pub fn build_core_rod_weights_3d(
    map: &CoreMap,
    axial_zones: &[AxialZoneKind],
    cells_per_hex: usize,
    scp_inner_ins_frac: f64,
    scp_outer_ins_frac: f64,
    sac_ins_frac: f64,
) -> Result<AxialRodWeights, MeshError> {
    if cells_per_hex == 0 || axial_zones.is_empty() {
        return Err(MeshError::InvalidGeometry(
            "build_core_rod_weights_3d requires non-empty axial_zones and cells_per_hex >= 1"
                .to_string(),
        ));
    }
    let nz = axial_zones.len();
    let n_hex = map.assemblies.len();
    let total = nz
        .checked_mul(n_hex)
        .and_then(|v| v.checked_mul(cells_per_hex))
        .ok_or_else(|| {
            MeshError::InvalidGeometry("3D rod weight count overflow".to_string())
        })?;

    let active_indices: Vec<usize> = axial_zones
        .iter()
        .enumerate()
        .filter_map(|(iz, z)| matches!(z, AxialZoneKind::ActiveCore).then_some(iz))
        .collect();
    let (&active_lo, &active_hi) = active_indices
        .first()
        .zip(active_indices.last())
        .ok_or_else(|| {
            MeshError::InvalidGeometry(
                "axial_zones must contain at least one ActiveCore layer".to_string(),
            )
        })?;
    let n_active = active_indices.len();

    let scp_in =
        BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, scp_inner_ins_frac)?;
    let scp_out =
        BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, scp_outer_ins_frac)?;
    let sac = BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, sac_ins_frac)?;

    let mut cell_rodded_frac = vec![0.0_f64; total];
    for iz in 0..nz {
        for (sa_idx, sa) in map.assemblies.iter().enumerate() {
            let eta = match sa.zone {
                AssemblyZone::MainControlRod => {
                    let span = match sa.cr_bank {
                        ControlRodBank::ScpInner => &scp_in,
                        _ => &scp_out,
                    };
                    span.layer_eta(iz, active_lo, active_hi)
                }
                AssemblyZone::BackupShutdown => sac.layer_eta(iz, active_lo, active_hi),
                _ => 0.0,
            };
            for sub in 0..cells_per_hex {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cells_per_hex)
                    .ok_or_else(|| {
                        MeshError::InvalidGeometry("C17 prism index overflow".to_string())
                    })?;
                cell_rodded_frac[cell] = eta;
            }
        }
    }

    Ok(AxialRodWeights { cell_rodded_frac })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hexz_apply_expansion_preserves_custom_per_layer_lateral_and_axial_bcs() {
        let base = Hex2dMesh::new(
            &[AxialCoord { q: 0, r: 0 }],
            &[0],
            16.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let mut hz = HexZMesh::new(
            base,
            vec![0.0, 20.0, 50.0],
            None,
            BoundaryCond::DirichletZero,
        )
        .unwrap();

        let n_lat = hz.n_lateral_faces_per_layer;
        let axial_start = hz.nz() * n_lat;
        // Assign distinct custom BCs per layer on lateral faces and per end on axial faces
        for (idx, f) in hz.faces_mut().iter_mut().enumerate() {
            if let FaceKind::Boundary(bc) = &mut f.kind {
                if idx < axial_start {
                    let layer = idx / n_lat;
                    *bc = if layer == 0 {
                        BoundaryCond::Albedo(vec![0.15])
                    } else {
                        BoundaryCond::MmsFlux(vec![1.0 + usize_to_f64(idx)])
                    };
                } else {
                    *bc = BoundaryCond::Albedo(vec![0.42]);
                }
            }
        }

        let bcs_before: Vec<Option<BoundaryCond>> = hz
            .faces()
            .iter()
            .map(|f| match &f.kind {
                FaceKind::Boundary(bc) => Some(bc.clone()),
                FaceKind::Interior { .. } => None,
            })
            .collect();

        hz.apply_expansion(0.02, &[0.01, 0.03]).unwrap();
        let vols_after_first = hz.cell_volumes().to_vec();
        hz.apply_expansion(0.02, &[0.01, 0.03]).unwrap();
        assert_eq!(vols_after_first, hz.cell_volumes());

        let bcs_after: Vec<Option<BoundaryCond>> = hz
            .faces()
            .iter()
            .map(|f| match &f.kind {
                FaceKind::Boundary(bc) => Some(bc.clone()),
                FaceKind::Interior { .. } => None,
            })
            .collect();
        assert_eq!(bcs_before, bcs_after);
    }

    #[test]
    fn hex2d_no_internal_boundary_crack_at_sfr_pitch() {
        let coords = hex_ring_coords(2);
        let regs = vec![0usize; coords.len()];
        for (sub, expected_outer_bcs) in [
            (HexSubdivision::Hex1, 30usize),
            (HexSubdivision::Tri(2), 60usize),
        ] {
            let mesh = Hex2dMesh::new(
                &coords,
                &regs,
                19.0702,
                sub,
                Some(1.0e-4),
                BoundaryCond::DirichletZero,
            )
            .expect("hex2d at SFR pitch");
            let n_bc = mesh
                .faces()
                .iter()
                .filter(|f| matches!(f.kind, FaceKind::Boundary(_)))
                .count();
            assert_eq!(
                n_bc, expected_outer_bcs,
                "exact lattice must produce {expected_outer_bcs} outer BCs for {sub:?}, got {n_bc}"
            );
        }

        let neg_bz2 = Hex2dMesh::new(
            &coords,
            &regs,
            19.0702,
            HexSubdivision::Hex1,
            Some(-1.0),
            BoundaryCond::DirichletZero,
        )
        .unwrap_err();
        assert!(matches!(neg_bz2, MeshError::InvalidGeometry(_)));
    }

    #[test]
    fn hexz_vtk_wedge_bottom_face_normal_points_outward_minus_z() {
        let base = Hex2dMesh::new(
            &[AxialCoord { q: 0, r: 0 }],
            &[0],
            16.0,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::DirichletZero,
        )
        .unwrap();
        let hz = HexZMesh::new(base, vec![0.0, 10.0], None, BoundaryCond::DirichletZero)
            .unwrap();
        let vtk = hz.export_vtk_geometry();
        assert!(vtk.cell_types.iter().all(|&t| t == 13));
        let p0 = vtk.points[u32_to_usize(vtk.connectivity[0])];
        let p1 = vtk.points[u32_to_usize(vtk.connectivity[1])];
        let p2 = vtk.points[u32_to_usize(vtk.connectivity[2])];
        let u = [p1[0] - p0[0], p1[1] - p0[1]];
        let v = [p2[0] - p0[0], p2[1] - p0[1]];
        let cross_z = u[0] * v[1] - u[1] * v[0];
        assert!(
            cross_z < 0.0,
            "VTK_WEDGE bottom face (0,1,2) must be CW (-z normal) for VTK<=9.6, got cross_z={cross_z}"
        );
    }

    #[test]
    fn superphenix_307_sector_symmetry_and_919_hex_z_regions() {
        let coords = hex_sector120_coords(17);
        assert_eq!(coords.len(), 307);
        let regs = vec![0_usize; coords.len()];
        let mut sec = Hex2dMesh::new(
            &coords,
            &regs,
            17.90,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Albedo(vec![0.0; 2]),
        )
        .unwrap();
        sec.apply_sector120_symmetry_bcs(17, 2).unwrap();
        let n_refl = sec
            .faces()
            .iter()
            .filter(|f| {
                matches!(
                    &f.kind,
                    FaceKind::Boundary(BoundaryCond::Albedo(a))
                        if a.first().is_some_and(|&v| (v - 1.0).abs() < 1.0e-12)
                )
            })
            .count();
        let n_vac = sec
            .faces()
            .iter()
            .filter(|f| {
                matches!(
                    &f.kind,
                    FaceKind::Boundary(BoundaryCond::Albedo(a))
                        if a.first().is_some_and(|&v| v.abs() < 1.0e-12)
                )
            })
            .count();
        let reg_vol = 0.5 * 3.0_f64.sqrt() * 17.90 * 17.90;
        let cc_vol = sec
            .cell_volumes()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!((cc_vol - reg_vol / 3.0).abs() < 1.0e-10);
        // Exact C_3 quotient leaves 4 reflective cut faces on (0,0) and 70 outer R=17 vacuum faces.
        assert_eq!(
            n_refl, 4,
            "expected 4 reflective faces on center hex, got {n_refl}"
        );
        assert_eq!(
            n_vac, 70,
            "expected 1/3 of 210 outer R=17 faces = 70, got {n_vac}"
        );
        sec.apply_expansion(0.01, &[0.0]).unwrap();

        let map = CoreMap::superphenix_919().unwrap();
        let (z_edges, ax_kinds) = build_superphenix_axial_z_edges(1, 1, 4, 1, 1);
        assert_eq!(z_edges.len(), 9);
        assert!((z_edges[8] - 200.0).abs() < 1.0e-12);
        let reg_lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let regs_3d =
            build_core_regions_3d(&map, &ax_kinds, 1, 0.5, 0.5, 0.0, reg_lut).unwrap();
        assert_eq!(regs_3d.len(), 919 * 8);
        assert!(regs_3d.contains(&4) && regs_3d.contains(&5) && regs_3d.contains(&7));
    }

    fn assert_sa_rod_profile(
        weights: &AxialRodWeights,
        ax_kinds: &[AxialZoneKind],
        n_hex: usize,
        cph: usize,
        sa_idx: usize,
        expected_frac: f64,
        is_cr: bool,
    ) {
        let n_active = ax_kinds
            .iter()
            .filter(|z| matches!(z, AxialZoneKind::ActiveCore))
            .count();
        for sub in 0..cph {
            let mut active_sum = 0.0_f64;
            let mut n_partial = 0_usize;
            for (iz, &ax) in ax_kinds.iter().enumerate() {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cph).unwrap();
                let eta = weights.cell_rodded_frac[cell];
                match ax {
                    AxialZoneKind::ActiveCore => {
                        active_sum += eta;
                        if eta > 0.0 && eta < 1.0 {
                            n_partial += 1;
                        }
                    }
                    AxialZoneKind::LowerPlenum | AxialZoneKind::LowerBlanket => {
                        assert_eq!(eta.to_bits(), 0.0_f64.to_bits());
                    }
                    AxialZoneKind::UpperBlanket | AxialZoneKind::UpperPlenum => {
                        let expect_top = if is_cr { 1.0_f64 } else { 0.0_f64 };
                        assert_eq!(eta.to_bits(), expect_top.to_bits());
                    }
                }
            }
            let expected_sum = expected_frac * usize_to_f64(n_active);
            assert!(
                (active_sum - expected_sum).abs() < 1.0e-12,
                "sa={sa_idx}, sub={sub}: got {active_sum}, expected {expected_sum}"
            );
            let expected_partial =
                usize::from((expected_sum - expected_sum.round()).abs() > 1.0e-12);
            assert_eq!(n_partial, expected_partial);
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "rod-weight conservation test slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn partial_node_rod_weights_conserve_insertion_depth_and_match_c24() {
        let map = CoreMap::superphenix_919().unwrap().to_sector_120().unwrap();
        let n_hex = map.assemblies.len();
        let (_, ax_kinds) = build_superphenix_axial_z_edges(1, 1, 10, 1, 1);

        let scp_in_idx = map
            .assemblies
            .iter()
            .position(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpInner
            })
            .unwrap();
        let scp_out_idx = map
            .assemblies
            .iter()
            .position(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpOuter
            })
            .unwrap();
        let sac_idx = map
            .assemblies
            .iter()
            .position(|a| a.zone == AssemblyZone::BackupShutdown)
            .unwrap();
        let fuel_idx = map
            .assemblies
            .iter()
            .position(|a| a.zone == AssemblyZone::InnerCoreMox)
            .unwrap();

        let cph = 6_usize;
        for ins in [0.0_f64, 0.35, 0.40, 1.0] {
            let weights = build_core_rod_weights_3d(
                &map,
                &ax_kinds,
                cph,
                ins,
                ins * 0.5,
                1.0 - ins,
            )
            .unwrap();
            assert_eq!(weights.cell_rodded_frac.len(), ax_kinds.len() * n_hex * cph);
            assert!(
                weights
                    .cell_rodded_frac
                    .iter()
                    .all(|&eta| eta.is_finite() && (0.0..=1.0).contains(&eta))
            );

            for (sa_idx, expected_frac, is_cr) in [
                (scp_in_idx, ins, true),
                (scp_out_idx, ins * 0.5, true),
                (sac_idx, 1.0 - ins, true),
                (fuel_idx, 0.0, false),
            ] {
                assert_sa_rod_profile(
                    &weights,
                    &ax_kinds,
                    n_hex,
                    cph,
                    sa_idx,
                    expected_frac,
                    is_cr,
                );
            }
        }

        // Exact parity with build_core_regions_3d at integer-layer insertion 0.40.
        let reg_lut = SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let regs_04 =
            build_core_regions_3d(&map, &ax_kinds, 1, 0.40, 0.40, 0.0, reg_lut).unwrap();
        let w_04 =
            build_core_rod_weights_3d(&map, &ax_kinds, 1, 0.40, 0.40, 0.0).unwrap();
        for (cell, &reg) in regs_04.iter().enumerate() {
            if reg == reg_lut.scp_abs || reg == reg_lut.sac_abs {
                assert_eq!(w_04.cell_rodded_frac[cell].to_bits(), 1.0_f64.to_bits());
            } else {
                assert_eq!(w_04.cell_rodded_frac[cell].to_bits(), 0.0_f64.to_bits());
            }
        }

        // Error guards: out-of-range fraction, zero cells_per_hex, non-contiguous active span.
        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 1, -0.01, 0.0, 0.0).is_err());
        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 1, 1.01, 0.0, 0.0).is_err());
        assert!(
            build_core_rod_weights_3d(&map, &ax_kinds, 1, f64::NAN, 0.0, 0.0).is_err()
        );
        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 0, 0.5, 0.5, 0.0).is_err());
        let non_contig = [
            AxialZoneKind::ActiveCore,
            AxialZoneKind::UpperBlanket,
            AxialZoneKind::ActiveCore,
        ];
        assert!(build_core_rod_weights_3d(&map, &non_contig, 1, 0.5, 0.5, 0.0).is_err());
    }

    #[test]
    fn superphenix_307_sector_tri_quotient_volumes_and_bcs() {
        let coords = hex_sector120_coords(17);
        let regs = vec![0_usize; coords.len()];
        let reg_vol = 0.5 * 3.0_f64.sqrt() * 17.90 * 17.90;
        let expected_sec_vol = (919.0 / 3.0) * reg_vol;
        for k_sub in [1_usize, 2_usize] {
            let mut sec = Hex2dMesh::new(
                &coords,
                &regs,
                17.90,
                HexSubdivision::Tri(k_sub),
                None,
                BoundaryCond::Albedo(vec![0.0; 2]),
            )
            .unwrap();
            sec.apply_sector120_symmetry_bcs(17, 2).unwrap();
            let total_vol: f64 = sec.cell_volumes().iter().sum();
            assert!(
                (total_vol - expected_sec_vol).abs() / expected_sec_vol < 1.0e-12,
                "Tri({k_sub}) sector total volume {total_vol} != 1/3 full 919 ({expected_sec_vol})"
            );
            let n_refl = sec
                .faces()
                .iter()
                .filter(|f| {
                    matches!(
                        &f.kind,
                        FaceKind::Boundary(BoundaryCond::Albedo(a))
                            if a.first().is_some_and(|&v| (v - 1.0).abs() < 1.0e-12)
                    )
                })
                .count();
            let n_vac = sec
                .faces()
                .iter()
                .filter(|f| {
                    matches!(
                        &f.kind,
                        FaceKind::Boundary(BoundaryCond::Albedo(a))
                            if a.first().is_some_and(|&v| v.abs() < 1.0e-12)
                    )
                })
                .count();
            assert_eq!(
                n_refl, 0,
                "Tri({k_sub}) quotient must have zero reflective BCs"
            );
            assert_eq!(
                n_vac,
                70 * k_sub,
                "Tri({k_sub}) outer R=17 vacuum face count mismatch"
            );
            sec.apply_expansion(0.01, &[0.0]).unwrap();
        }
    }
}
