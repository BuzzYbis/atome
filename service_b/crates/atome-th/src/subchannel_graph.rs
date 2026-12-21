// SPDX-License-Identifier: MIT

//! Flat `i32` CSR & `SoA` subchannel adjacency graphs for 271-pin MOX (`546` subchannels)
//! and 91-pin radial blanket (`186` subchannels) wire-wrapped hexagonal bundles (`M8a`/`M8b`).
//!
//! Zero Array-of-Structures (`Vec<Subchannel>`) or runtime `HashMap` lookups occur during solves:
//! once constructed via [`SubchannelGraph::try_build`], every per-subchannel metric, neighbor link,
//! and pin-to-subchannel/subchannel-to-pin weight lives in contiguous `Vec<f64>` and signed `i32`
//! CSR buffers validated by Creusot `C17` (`bundle_subchannel_counts`) and `C29`
//! (`validate_subchannel_csr_i32`, `validate_pin_subchannel_map_i32`).

use crate::ThError;
use crate::materials::BundleGeometry;
use atome_kernel::cast::usize_to_f64;
use atome_kernel::hexgeom::{bundle_subchannel_counts, hex_patch_count};
use atome_kernel::subchannel::{
    validate_pin_subchannel_map_i32, validate_subchannel_csr_symmetric_i32,
};
use atome_mesh::hex_ring_coords;
use std::collections::BTreeMap;

// - constants section                                                                - //

/// Subchannel classification code stored in flat [`SubchannelGraph::sub_kind`].
pub const SUB_KIND_INTERIOR: u8 = 0;
/// Edge/wall subchannel classification code stored in flat [`SubchannelGraph::sub_kind`].
pub const SUB_KIND_EDGE: u8 = 1;
/// Corner subchannel classification code stored in flat [`SubchannelGraph::sub_kind`].
pub const SUB_KIND_CORNER: u8 = 2;
/// Axial-coordinate unit directions `(dq, dr)` to the 6 hexagonal bundle corners in `CCW` order.
const CORNER_DIRS: [(i32, i32); 6] = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
/// Outward unit normals `[nx, ny]` for the 6 inner hexcan flat walls aligned with `CORNER_DIRS`.
const WALL_NORMALS: [[f64; 2]; 6] = [
    [0.866_025_403_784_438_6, 0.5],
    [0.0, 1.0],
    [-0.866_025_403_784_438_6, 0.5],
    [-0.866_025_403_784_438_6, -0.5],
    [0.0, -1.0],
    [0.866_025_403_784_438_6, -0.5],
];

// - types section                                                                    - //

/// Non-overlapping 2D polygon mesh `(points_cm, verts_per_cell, cell_vertices)` for SVG heatmaps.
pub type SubchannelPolygonMesh = (Vec<[f64; 2]>, usize, Vec<u32>);
/// `(coord_to_idx, pin_x_m, pin_y_m, pin_q, pin_r, pin_ring)` produced by [`build_pin_coords_and_map`].
type PinCoordsBuilt = (
    BTreeMap<(i32, i32), usize>,
    Vec<f64>,
    Vec<f64>,
    Vec<i32>,
    Vec<i32>,
    Vec<u16>,
);
/// Signed `i32` CSR matrix tuple `(row_ptr, col_idx, weights)`.
type WeightedCsr = (Vec<i32>, Vec<i32>, Vec<f64>);
/// Forward `(pin_sub)` and transpose `(sub_pin)` weighted CSR connectivity maps.
type PinSubCsrPair = (WeightedCsr, WeightedCsr);

// - structures section                                                               - //

/// Immutable flat `SoA` + signed `i32` CSR subchannel and pin-bundle connectivity graph.
#[derive(Clone, Debug, PartialEq)]
pub struct SubchannelGraph {
    /// Outermost pin ring index `R` (`9` for 271-pin MOX, `5` for 91-pin RB).
    pub outer_ring: usize,
    /// Total fuel/blanket pins `3R(R+1)+1`.
    pub n_pins: usize,
    /// Total subchannels `6R^2 + 6R + 6` (`546` for MOX, `186` for RB).
    pub n_sub: usize,
    /// Number of interior triangular subchannels `6R^2`.
    pub n_interior: usize,
    /// Number of wall/edge subchannels `6R`.
    pub n_edge: usize,
    /// Number of hexcan corner subchannels `6`.
    pub n_corner: usize,
    /// Validated wire-wrapped hexagonal bundle geometry.
    pub bundle: BundleGeometry,
    /// Pin-center-to-flat-wall normal distance `W = (D_flat_in - sqrt(3)*R*p) / 2` `[m]`.
    pub pin_wall_dist_m: f64,
    /// Pin-to-hexcan-wall minimum gap `W - D / 2` `[m]`.
    pub edge_wall_gap_m: f64,
    /// Counter-clockwise wire-wrap perimeter swirl orientation flag.
    pub swirl_ccw: bool,
    /// Pin center `x` coordinates `[m]` (`len == n_pins`).
    pub pin_x_m: Vec<f64>,
    /// Pin center `y` coordinates `[m]` (`len == n_pins`).
    pub pin_y_m: Vec<f64>,
    /// Pin axial column coordinate `q` (`len == n_pins`).
    pub pin_q: Vec<i32>,
    /// Pin axial row coordinate `r` (`len == n_pins`).
    pub pin_r: Vec<i32>,
    /// Pin ring index `0..=outer_ring` (`len == n_pins`).
    pub pin_ring: Vec<u16>,
    /// Subchannel kind (`0` = Interior, `1` = Edge, `2` = Corner; `len == n_sub`).
    pub sub_kind: Vec<u8>,
    /// Subchannel coolant flow cross-sectional area `A_i` `[m^2]` (`len == n_sub`).
    pub area_m2: Vec<f64>,
    /// Subchannel heated pin perimeter `P_{h,i}` `[m]` (`len == n_sub`).
    pub p_heated_m: Vec<f64>,
    /// Subchannel total wetted perimeter `P_{w,i}` `[m]` (`len == n_sub`).
    pub p_wetted_m: Vec<f64>,
    /// Subchannel hydraulic diameter `D_{h,i} = 4 A_i / P_{w,i}` `[m]` (`len == n_sub`).
    pub d_h_m: Vec<f64>,
    /// Subchannel centroid `x` `[m]` (`len == n_sub`).
    pub x_m: Vec<f64>,
    /// Subchannel centroid `y` `[m]` (`len == n_sub`).
    pub y_m: Vec<f64>,
    /// Symmetric subchannel adjacency CSR row pointers (`len == n_sub + 1`).
    pub adj_row_ptr: Vec<i32>,
    /// Symmetric subchannel adjacency CSR neighbor indices (`< n_sub`).
    pub adj_col_idx: Vec<i32>,
    /// Inter-subchannel gap width `g_{ij}` `[m]` aligned with `adj_col_idx`.
    pub adj_gap_width_m: Vec<f64>,
    /// Inter-subchannel centroid distance `delta_{ij}` `[m]` aligned with `adj_col_idx`.
    pub adj_centroid_dist_m: Vec<f64>,
    /// Perimeter swirl direction (`+1` outflow along swirl, `-1` inflow, `0` non-perimeter).
    pub adj_swirl_dir: Vec<i8>,
    /// Forward pin-to-subchannel CSR row pointers (`len == n_pins + 1`).
    pub pin_sub_row_ptr: Vec<i32>,
    /// Forward pin-to-subchannel CSR subchannel indices (`< n_sub`).
    pub pin_sub_col_idx: Vec<i32>,
    /// Pin-to-subchannel angular sector weights (each pin row sums to `1.0`).
    pub pin_sub_weight: Vec<f64>,
    /// Reverse subchannel-to-pin CSR row pointers (`len == n_sub + 1`).
    pub sub_pin_row_ptr: Vec<i32>,
    /// Reverse subchannel-to-pin CSR pin indices (`< n_pins`).
    pub sub_pin_col_idx: Vec<i32>,
    /// Reverse subchannel-to-pin pin power fraction weights aligned with `sub_pin_col_idx`.
    pub sub_pin_weight: Vec<f64>,
}

impl SubchannelGraph {
    // constructors
    /// Builds and verifies a flat `SoA` + signed `i32` CSR wire-wrapped hexagonal subchannel graph.
    ///
    /// # Errors
    /// Returns [`ThError::InvalidInput`] if `outer_ring < 1`, `bundle.n_pins` mismatches
    /// `hex_patch_count(outer_ring)`, wall clearance is non-positive, or any CSR/conservation gate
    /// fails.
    pub fn try_build(
        outer_ring: usize,
        bundle: BundleGeometry,
        swirl_ccw: bool,
    ) -> Result<Self, ThError> {
        if outer_ring == 0 {
            return Err(ThError::InvalidInput(
                "SubchannelGraph requires outer_ring >= 1".to_owned(),
            ));
        }
        let n_pins = hex_patch_count(outer_ring);
        if bundle.n_pins != n_pins {
            return Err(ThError::InvalidInput(format!(
                "bundle.n_pins={} mismatches hex_patch_count({})={n_pins}",
                bundle.n_pins, outer_ring
            )));
        }
        let (n_interior, n_edge, n_corner) = bundle_subchannel_counts(outer_ring);
        let n_sub = n_interior + n_edge + n_corner;
        let pin_wall_dist_m = 0.5
            * (bundle.d_flat_in_m
                - 3.0_f64.sqrt() * usize_to_f64(outer_ring) * bundle.pin_pitch_m);
        let edge_wall_gap_m = pin_wall_dist_m - 0.5 * bundle.d_pin_m;
        if pin_wall_dist_m <= 0.0 || edge_wall_gap_m <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "negative bundle pin-to-wall clearance W={pin_wall_dist_m:.4e}, gap={edge_wall_gap_m:.4e}"
            )));
        }
        let gc = sub_geom_consts(&bundle, pin_wall_dist_m)?;
        let (coord_map, pin_x_m, pin_y_m, pin_q, pin_r, pin_ring) =
            build_pin_coords_and_map(outer_ring, bundle.pin_pitch_m);
        let mut raw = SubchannelBuildRaw {
            sub_kind: Vec::with_capacity(n_sub),
            area_m2: Vec::with_capacity(n_sub),
            p_heated_m: Vec::with_capacity(n_sub),
            p_wetted_m: Vec::with_capacity(n_sub),
            d_h_m: Vec::with_capacity(n_sub),
            x_m: Vec::with_capacity(n_sub),
            y_m: Vec::with_capacity(n_sub),
            interior_tri_pins: Vec::with_capacity(n_interior),
            edge_key_to_perim: BTreeMap::new(),
            perim_loop: Vec::with_capacity(n_edge + n_corner),
            pin_links: vec![Vec::new(); n_pins],
        };
        let r_outer = i32::try_from(outer_ring)
            .map_err(|_| ThError::InvalidInput("outer_ring exceeds i32".to_owned()))?;
        populate_interior_subchannels(
            r_outer, &coord_map, &pin_x_m, &pin_y_m, &gc, &mut raw,
        );
        populate_perimeter_subchannels(
            outer_ring, &coord_map, &pin_x_m, &pin_y_m, &gc, &mut raw,
        )?;
        Self::verify_geometric_conservation(n_sub, &bundle, &raw)?;
        let (
            adj_row_ptr,
            adj_col_idx,
            adj_gap_width_m,
            adj_centroid_dist_m,
            adj_swirl_dir,
        ) = build_adjacency_csr(&bundle, edge_wall_gap_m, swirl_ccw, &raw)?;
        let (
            (pin_sub_row_ptr, pin_sub_col_idx, pin_sub_weight),
            (sub_pin_row_ptr, sub_pin_col_idx, sub_pin_weight),
        ) = build_pin_sub_csr(n_pins, n_sub, &raw.pin_links)?;

        Ok(Self {
            outer_ring,
            n_pins,
            n_sub,
            n_interior,
            n_edge,
            n_corner,
            bundle,
            pin_wall_dist_m,
            edge_wall_gap_m,
            swirl_ccw,
            pin_x_m,
            pin_y_m,
            pin_q,
            pin_r,
            pin_ring,
            sub_kind: raw.sub_kind,
            area_m2: raw.area_m2,
            p_heated_m: raw.p_heated_m,
            p_wetted_m: raw.p_wetted_m,
            d_h_m: raw.d_h_m,
            x_m: raw.x_m,
            y_m: raw.y_m,
            adj_row_ptr,
            adj_col_idx,
            adj_gap_width_m,
            adj_centroid_dist_m,
            adj_swirl_dir,
            pin_sub_row_ptr,
            pin_sub_col_idx,
            pin_sub_weight,
            sub_pin_row_ptr,
            sub_pin_col_idx,
            sub_pin_weight,
        })
    }

    // functions
    /// Checks that summed subchannel areas and perimeters match `bundle` to `1e-12` relative error.
    fn verify_geometric_conservation(
        n_sub: usize,
        bundle: &BundleGeometry,
        raw: &SubchannelBuildRaw,
    ) -> Result<(), ThError> {
        if raw.sub_kind.len() != n_sub {
            return Err(ThError::InvalidInput(format!(
                "built {} subchannels != expected {n_sub}",
                raw.sub_kind.len()
            )));
        }
        let area_sum: f64 = raw.area_m2.iter().sum();
        let ph_sum: f64 = raw.p_heated_m.iter().sum();
        let pw_sum: f64 = raw.p_wetted_m.iter().sum();
        if (area_sum - bundle.a_flow_m2).abs() / bundle.a_flow_m2 > 1.0e-12
            || (ph_sum - bundle.p_heated_m).abs() / bundle.p_heated_m > 1.0e-12
            || (pw_sum - bundle.p_wetted_m).abs() / bundle.p_wetted_m > 1.0e-12
        {
            return Err(ThError::InvalidInput(format!(
                "subchannel geometric conservation failure: A={area_sum:.6e}/{} Ph={ph_sum:.6e}/{} Pw={pw_sum:.6e}/{}",
                bundle.a_flow_m2, bundle.p_heated_m, bundle.p_wetted_m
            )));
        }
        Ok(())
    }

    // constructors
    /// Canonical Superphénix 271-pin fissile MOX bundle (`outer_ring = 9`, `546` subchannels).
    ///
    /// # Errors
    /// Returns [`ThError::InvalidInput`] only if invariant checks fail.
    pub fn superphenix_mox_271() -> Result<Self, ThError> {
        Self::try_build(9, BundleGeometry::superphenix_fissile(), true)
    }

    /// Canonical Superphénix 91-pin radial blanket bundle (`outer_ring = 5`, `186` subchannels).
    ///
    /// # Errors
    /// Returns [`ThError::InvalidInput`] only if invariant checks fail.
    pub fn superphenix_rb_91() -> Result<Self, ThError> {
        Self::try_build(5, BundleGeometry::superphenix_blanket(), true)
    }

    // functions
    /// Maps `SubchannelGraph` column-major pin index `pin` (`0..n_pins`) to its canonical
    /// concentric ring-major index (`hex_ring_pos_to_index(ring, pos)` matching bundle form factors).
    #[must_use]
    pub fn pin_ring_major_index(&self, pin: usize) -> usize {
        let q = self.pin_q[pin];
        let r = self.pin_r[pin];
        let ring_i = q.abs().max(r.abs()).max((q + r).abs());
        if ring_i == 0 {
            return 0;
        }
        let pos_i = if q + r == ring_i && r >= 0 && r < ring_i {
            r
        } else if r == ring_i && q <= 0 && q > -ring_i {
            ring_i - q
        } else if q == -ring_i && r > 0 && r <= ring_i {
            2 * ring_i + (ring_i - r)
        } else if q + r == -ring_i && r <= 0 && r > -ring_i {
            3 * ring_i - r
        } else if r == -ring_i && q >= 0 && q < ring_i {
            4 * ring_i + q
        } else {
            5 * ring_i + (ring_i + r)
        };
        let ring_u = usize::try_from(ring_i).unwrap_or(0);
        let pos_u = usize::try_from(pos_i).unwrap_or(0);
        atome_kernel::hexgeom::hex_ring_pos_to_index(ring_u, pos_u).unwrap_or(0)
    }

    /// Exports non-overlapping 2D polygon vertices `(points_cm, verts_per_cell, cell_vertices)`
    /// matching [`Self::sub_kind`] order (`Interior`, `Edge`, `Corner`) for SVG heatmaps.
    ///
    /// # Errors
    /// Returns [`ThError::InvalidInput`] on unexpected CSR/geometry state.
    pub fn export_viz_polygons_cm(&self) -> Result<SubchannelPolygonMesh, ThError> {
        let mut points_cm = Vec::with_capacity(self.n_sub * 4);
        let mut cell_vertices = Vec::with_capacity(self.n_sub * 4);
        let r_i32 = i32::try_from(self.outer_ring)
            .map_err(|_| ThError::InvalidInput("outer_ring overflow".to_owned()))?;
        let mut coord_map = BTreeMap::new();
        for (idx, c) in hex_ring_coords(self.outer_ring).iter().enumerate() {
            coord_map.insert((c.q, c.r), idx);
        }

        let push_quad = |pts: [[f64; 2]; 4],
                         points: &mut Vec<[f64; 2]>,
                         cells: &mut Vec<u32>|
         -> Result<(), ThError> {
            let base = u32::try_from(points.len())
                .map_err(|_| ThError::InvalidInput("viz vertex overflow".to_owned()))?;
            for p in pts {
                points.push([p[0] * 100.0, p[1] * 100.0]);
            }
            cells.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            Ok(())
        };

        for sc in 0..self.n_interior {
            let start = usize::try_from(self.sub_pin_row_ptr[sc])
                .map_err(|_| ThError::InvalidInput("sub_pin row_ptr".to_owned()))?;
            let end = usize::try_from(self.sub_pin_row_ptr[sc + 1])
                .map_err(|_| ThError::InvalidInput("sub_pin row_ptr".to_owned()))?;
            if end - start != 3 {
                return Err(ThError::InvalidInput(
                    "interior subchannel must have 3 bounding pins".to_owned(),
                ));
            }
            let p0 = usize::try_from(self.sub_pin_col_idx[start])
                .map_err(|_| ThError::InvalidInput("pin idx".to_owned()))?;
            let p1 = usize::try_from(self.sub_pin_col_idx[start + 1])
                .map_err(|_| ThError::InvalidInput("pin idx".to_owned()))?;
            let p2 = usize::try_from(self.sub_pin_col_idx[start + 2])
                .map_err(|_| ThError::InvalidInput("pin idx".to_owned()))?;
            push_quad(
                [
                    [self.pin_x_m[p0], self.pin_y_m[p0]],
                    [self.pin_x_m[p1], self.pin_y_m[p1]],
                    [self.pin_x_m[p2], self.pin_y_m[p2]],
                    [self.pin_x_m[p2], self.pin_y_m[p2]],
                ],
                &mut points_cm,
                &mut cell_vertices,
            )?;
        }
        Self::push_perimeter_viz_quads(
            self,
            r_i32,
            &coord_map,
            &push_quad,
            &mut points_cm,
            &mut cell_vertices,
        )?;
        Ok((points_cm, 4, cell_vertices))
    }

    /// Appends edge and corner quad polygons `[cm]` matching [`Self::sub_kind`] ordering.
    fn push_perimeter_viz_quads<F>(
        &self,
        r_i32: i32,
        coord_map: &BTreeMap<(i32, i32), usize>,
        push_quad: &F,
        points_cm: &mut Vec<[f64; 2]>,
        cell_vertices: &mut Vec<u32>,
    ) -> Result<(), ThError>
    where
        F: Fn([[f64; 2]; 4], &mut Vec<[f64; 2]>, &mut Vec<u32>) -> Result<(), ThError>,
    {
        for (side, &c0) in CORNER_DIRS.iter().enumerate() {
            let c1 = CORNER_DIRS[(side + 1) % 6];
            let step = (c1.0 - c0.0, c1.1 - c0.1);
            let n_curr = WALL_NORMALS[side];
            for k in 0..self.outer_ring {
                let k_i32 = i32::try_from(k)
                    .map_err(|_| ThError::InvalidInput("edge viz overflow".to_owned()))?;
                let pa = *coord_map
                    .get(&(c0.0 * r_i32 + k_i32 * step.0, c0.1 * r_i32 + k_i32 * step.1))
                    .ok_or_else(|| {
                        ThError::InvalidInput("missing viz edge pin A".to_owned())
                    })?;
                let pb = *coord_map
                    .get(&(
                        c0.0 * r_i32 + (k_i32 + 1) * step.0,
                        c0.1 * r_i32 + (k_i32 + 1) * step.1,
                    ))
                    .ok_or_else(|| {
                        ThError::InvalidInput("missing viz edge pin B".to_owned())
                    })?;
                let p_a = [self.pin_x_m[pa], self.pin_y_m[pa]];
                let p_b = [self.pin_x_m[pb], self.pin_y_m[pb]];
                let w_b = [
                    p_b[0] + self.pin_wall_dist_m * n_curr[0],
                    p_b[1] + self.pin_wall_dist_m * n_curr[1],
                ];
                let w_a = [
                    p_a[0] + self.pin_wall_dist_m * n_curr[0],
                    p_a[1] + self.pin_wall_dist_m * n_curr[1],
                ];
                push_quad([p_a, p_b, w_b, w_a], points_cm, cell_vertices)?;
            }
        }
        let s_in = self.bundle.d_flat_in_m / 3.0_f64.sqrt();
        for (side, &c0) in CORNER_DIRS.iter().enumerate() {
            let angle = usize_to_f64(side) * std::f64::consts::FRAC_PI_3;
            let corner_v = [s_in * angle.cos(), s_in * angle.sin()];
            let cp = *coord_map
                .get(&(c0.0 * r_i32, c0.1 * r_i32))
                .ok_or_else(|| {
                    ThError::InvalidInput("missing viz corner pin".to_owned())
                })?;
            let p_c = [self.pin_x_m[cp], self.pin_y_m[cp]];
            let n_prev = WALL_NORMALS[(side + 5) % 6];
            let n_curr = WALL_NORMALS[side];
            let w_prev = [
                p_c[0] + self.pin_wall_dist_m * n_prev[0],
                p_c[1] + self.pin_wall_dist_m * n_prev[1],
            ];
            let w_curr = [
                p_c[0] + self.pin_wall_dist_m * n_curr[0],
                p_c[1] + self.pin_wall_dist_m * n_curr[1],
            ];
            push_quad([p_c, w_prev, corner_v, w_curr], points_cm, cell_vertices)?;
        }
        Ok(())
    }
}

/// Intermediate mutable buffers populated while constructing [`SubchannelGraph`].
struct SubchannelBuildRaw {
    sub_kind: Vec<u8>,
    area_m2: Vec<f64>,
    p_heated_m: Vec<f64>,
    p_wetted_m: Vec<f64>,
    d_h_m: Vec<f64>,
    x_m: Vec<f64>,
    y_m: Vec<f64>,
    interior_tri_pins: Vec<[usize; 3]>,
    edge_key_to_perim: BTreeMap<(usize, usize), usize>,
    perim_loop: Vec<usize>,
    pin_links: Vec<Vec<(usize, f64)>>,
}

/// Per-kind `[Interior, Edge, Corner]` subchannel areas `[m^2]`, perimeters `[m]`, and `D_h` `[m]`.
struct SubGeomConsts {
    a: [f64; 3],
    ph: [f64; 3],
    pw: [f64; 3],
    dh: [f64; 3],
    w_m: f64,
}

// - functions section                                                                - //

/// Converts axial hex coordinates `(q, r)` into Cartesian pin center `[x, y]` `[m]`.
fn axial_to_xy_m(q: i32, r: i32, pitch_m: f64) -> [f64; 2] {
    let qf = f64::from(q);
    let rf = f64::from(r);
    [
        pitch_m * (qf + 0.5 * rf),
        pitch_m * (0.5 * 3.0_f64.sqrt()) * rf,
    ]
}

/// Enumerates hexagonal pin coordinates up to `outer_ring` and maps `(q, r)` to flat pin index.
fn build_pin_coords_and_map(outer_ring: usize, pitch_m: f64) -> PinCoordsBuilt {
    let coords = hex_ring_coords(outer_ring);
    let n_pins = coords.len();
    let mut coord_to_idx = BTreeMap::new();
    let mut pin_x = Vec::with_capacity(n_pins);
    let mut pin_y = Vec::with_capacity(n_pins);
    let mut pin_q = Vec::with_capacity(n_pins);
    let mut pin_r = Vec::with_capacity(n_pins);
    let mut pin_ring = Vec::with_capacity(n_pins);
    for (idx, c) in coords.iter().enumerate() {
        coord_to_idx.insert((c.q, c.r), idx);
        let [x, y] = axial_to_xy_m(c.q, c.r, pitch_m);
        pin_x.push(x);
        pin_y.push(y);
        pin_q.push(c.q);
        pin_r.push(c.r);
        let ring_i = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
        pin_ring.push(u16::try_from(ring_i).unwrap_or(u16::MAX));
    }
    (coord_to_idx, pin_x, pin_y, pin_q, pin_r, pin_ring)
}

/// Computes Cheng–Todreas nominal flow areas, heated/wetted perimeters, and `D_h` for types 1/2/3.
fn sub_geom_consts(bundle: &BundleGeometry, w_m: f64) -> Result<SubGeomConsts, ThError> {
    let sqrt3 = 3.0_f64.sqrt();
    let d = bundle.d_pin_m;
    let dw = bundle.d_wire_m;
    let p = bundle.pin_pitch_m;
    let a_pw = std::f64::consts::FRAC_PI_4 * (d * d + dw * dw);
    let a1 = 0.25 * sqrt3 * p * p - 0.5 * a_pw;
    let ph1 = 0.5 * std::f64::consts::PI * d;
    let pw1 = ph1 + 0.5 * std::f64::consts::PI * dw;
    let a2 = p * w_m - 0.5 * a_pw;
    let ph2 = ph1;
    let pw2 = pw1 + p;
    let a3 = (w_m * w_m) / sqrt3 - a_pw / 6.0;
    let ph3 = std::f64::consts::PI * d / 6.0;
    let pw3 = ph3 + std::f64::consts::PI * dw / 6.0 + 2.0 * w_m / sqrt3;
    if a1 <= 0.0 || a2 <= 0.0 || a3 <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "subchannel area <= 0 (A1={a1:.3e}, A2={a2:.3e}, A3={a3:.3e}, W={w_m:.3e})"
        )));
    }
    Ok(SubGeomConsts {
        a: [a1, a2, a3],
        ph: [ph1, ph2, ph3],
        pw: [pw1, pw2, pw3],
        dh: [4.0 * a1 / pw1, 4.0 * a2 / pw2, 4.0 * a3 / pw3],
        w_m,
    })
}

/// Appends one subchannel's precomputed geometry metrics and centroid `[x, y]` `[m]` into `raw`.
fn push_subchannel_entry(
    raw: &mut SubchannelBuildRaw,
    kind: u8,
    gc: &SubGeomConsts,
    xy: [f64; 2],
) {
    let k = usize::from(kind);
    raw.sub_kind.push(kind);
    raw.area_m2.push(gc.a[k]);
    raw.p_heated_m.push(gc.ph[k]);
    raw.p_wetted_m.push(gc.pw[k]);
    raw.d_h_m.push(gc.dh[k]);
    raw.x_m.push(xy[0]);
    raw.y_m.push(xy[1]);
}

/// Returns `(min(a, b), max(a, b))` as a canonical undirected pin-pair key.
fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Enumerates all `6R^2` interior triangular subchannels and links each bounding pin with weight `1/6`.
fn populate_interior_subchannels(
    r_outer: i32,
    coord_map: &BTreeMap<(i32, i32), usize>,
    pin_x: &[f64],
    pin_y: &[f64],
    gc: &SubGeomConsts,
    raw: &mut SubchannelBuildRaw,
) {
    for q in -r_outer..=r_outer {
        for r in -r_outer..=r_outer {
            for tri in [
                [(q, r), (q + 1, r), (q, r + 1)],
                [(q, r), (q - 1, r), (q, r - 1)],
            ] {
                if let (Some(&i0), Some(&i1), Some(&i2)) = (
                    coord_map.get(&tri[0]),
                    coord_map.get(&tri[1]),
                    coord_map.get(&tri[2]),
                ) {
                    let sc = raw.sub_kind.len();
                    let cx = (pin_x[i0] + pin_x[i1] + pin_x[i2]) / 3.0;
                    let cy = (pin_y[i0] + pin_y[i1] + pin_y[i2]) / 3.0;
                    push_subchannel_entry(raw, SUB_KIND_INTERIOR, gc, [cx, cy]);
                    raw.interior_tri_pins.push([i0, i1, i2]);
                    for p_idx in [i0, i1, i2] {
                        raw.pin_links[p_idx].push((sc, 1.0 / 6.0));
                    }
                }
            }
        }
    }
}

/// Enumerates `6R` edge (`weight = 1/4`) and `6` corner (`weight = 1/6`) subchannels plus the `CCW` perimeter loop.
fn populate_perimeter_subchannels(
    outer_ring: usize,
    coord_map: &BTreeMap<(i32, i32), usize>,
    pin_x: &[f64],
    pin_y: &[f64],
    gc: &SubGeomConsts,
    raw: &mut SubchannelBuildRaw,
) -> Result<(), ThError> {
    let r_i32 = i32::try_from(outer_ring)
        .map_err(|_| ThError::InvalidInput("outer_ring exceeds i32::MAX".to_owned()))?;
    let n_edge = 6 * outer_ring;
    let mut edge_xy = Vec::with_capacity(n_edge);
    let mut corner_slots = Vec::with_capacity(6);
    let edge_base = raw.sub_kind.len();
    let corner_base = edge_base + n_edge;

    for (side, &c0) in CORNER_DIRS.iter().enumerate() {
        let c1 = CORNER_DIRS[(side + 1) % 6];
        let step = (c1.0 - c0.0, c1.1 - c0.1);
        let (q_c, r_c) = (c0.0 * r_i32, c0.1 * r_i32);
        let corner_pin = *coord_map.get(&(q_c, r_c)).ok_or_else(|| {
            ThError::InvalidInput("missing perimeter corner pin".to_owned())
        })?;
        let n_prev = WALL_NORMALS[(side + 5) % 6];
        let n_curr = WALL_NORMALS[side];
        corner_slots.push((
            corner_pin,
            [
                pin_x[corner_pin] + 0.5 * gc.w_m * (n_prev[0] + n_curr[0]),
                pin_y[corner_pin] + 0.5 * gc.w_m * (n_prev[1] + n_curr[1]),
            ],
        ));
        raw.perim_loop.push(corner_base + side);

        for k in 0..outer_ring {
            let k_i32 = i32::try_from(k)
                .map_err(|_| ThError::InvalidInput("edge index overflow".to_owned()))?;
            let pa_c = (q_c + k_i32 * step.0, r_c + k_i32 * step.1);
            let pa = *coord_map
                .get(&pa_c)
                .ok_or_else(|| ThError::InvalidInput("missing edge pin A".to_owned()))?;
            let pb = *coord_map
                .get(&(pa_c.0 + step.0, pa_c.1 + step.1))
                .ok_or_else(|| ThError::InvalidInput("missing edge pin B".to_owned()))?;
            let sc = edge_base + edge_xy.len();
            edge_xy.push([
                f64::midpoint(pin_x[pa], pin_x[pb]) + 0.5 * gc.w_m * n_curr[0],
                f64::midpoint(pin_y[pa], pin_y[pb]) + 0.5 * gc.w_m * n_curr[1],
            ]);
            raw.edge_key_to_perim.insert(ordered_pair(pa, pb), sc);
            raw.pin_links[pa].push((sc, 0.25));
            raw.pin_links[pb].push((sc, 0.25));
            raw.perim_loop.push(sc);
        }
    }
    for xy in edge_xy {
        push_subchannel_entry(raw, SUB_KIND_EDGE, gc, xy);
    }
    for (cpin, xy) in corner_slots {
        let sc = raw.sub_kind.len();
        push_subchannel_entry(raw, SUB_KIND_CORNER, gc, xy);
        raw.pin_links[cpin].push((sc, 1.0 / 6.0));
    }
    Ok(())
}

/// Inserts a symmetric adjacency edge `(u, v)` with opposite perimeter swirl signs `(+swirl_uv, -swirl_uv)`.
fn add_adjacency_link(
    adj_rows: &mut [Vec<(usize, f64, f64, i8)>],
    u: usize,
    v: usize,
    gap_w: f64,
    x_m: &[f64],
    y_m: &[f64],
    swirl_uv: i8,
) {
    let dist = (x_m[u] - x_m[v]).hypot(y_m[u] - y_m[v]).max(1.0e-6);
    adj_rows[u].push((v, gap_w, dist, swirl_uv));
    adj_rows[v].push((u, gap_w, dist, -swirl_uv));
}

/// Builds and `C29`-validates the sorted symmetric subchannel adjacency CSR with gap widths,
/// centroid distances `[m]`, and perimeter wire-wrap swirl directions.
#[allow(
    clippy::type_complexity,
    reason = "internal helper packing symmetric adjacency CSR buffers"
)]
fn build_adjacency_csr(
    bundle: &BundleGeometry,
    edge_wall_gap_m: f64,
    swirl_ccw: bool,
    raw: &SubchannelBuildRaw,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>, Vec<i8>), ThError> {
    let n_sub = raw.sub_kind.len();
    let mut adj_rows: Vec<Vec<(usize, f64, f64, i8)>> = vec![Vec::new(); n_sub];
    let pin_gap = bundle.pin_pitch_m - bundle.d_pin_m;
    let mut tri_edge_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (sc, &[i0, i1, i2]) in raw.interior_tri_pins.iter().enumerate() {
        for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
            tri_edge_map.entry(ordered_pair(u, v)).or_default().push(sc);
        }
    }
    for (key, scs) in &tri_edge_map {
        if scs.len() == 2 {
            add_adjacency_link(
                &mut adj_rows,
                scs[0],
                scs[1],
                pin_gap,
                &raw.x_m,
                &raw.y_m,
                0,
            );
        } else if scs.len() == 1
            && let Some(&edge_sc) = raw.edge_key_to_perim.get(key)
        {
            add_adjacency_link(
                &mut adj_rows,
                scs[0],
                edge_sc,
                pin_gap,
                &raw.x_m,
                &raw.y_m,
                0,
            );
        }
    }
    let dir_sign: i8 = if swirl_ccw { 1 } else { -1 };
    let n_perim = raw.perim_loop.len();
    for idx in 0..n_perim {
        let u = raw.perim_loop[idx];
        let v = raw.perim_loop[(idx + 1) % n_perim];
        add_adjacency_link(
            &mut adj_rows,
            u,
            v,
            edge_wall_gap_m,
            &raw.x_m,
            &raw.y_m,
            dir_sign,
        );
    }

    let (mut row_ptr, mut col_idx, mut gap_w, mut c_dist, mut swirl) = (
        Vec::with_capacity(n_sub + 1),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    row_ptr.push(0_i32);
    for row in &mut adj_rows {
        row.sort_by_key(|e| e.0);
        for &(nbr, g, d, sd) in row.iter() {
            col_idx.push(i32::try_from(nbr).map_err(|_| {
                ThError::InvalidInput("neighbor index overflow".to_owned())
            })?);
            gap_w.push(g);
            c_dist.push(d);
            swirl.push(sd);
        }
        row_ptr.push(
            i32::try_from(col_idx.len())
                .map_err(|_| ThError::InvalidInput("CSR nnz overflow".to_owned()))?,
        );
    }
    if !validate_subchannel_csr_symmetric_i32(n_sub, &row_ptr, &col_idx) {
        return Err(ThError::InvalidInput(
            "constructed subchannel CSR failed C29 symmetric validation".to_owned(),
        ));
    }
    Ok((row_ptr, col_idx, gap_w, c_dist, swirl))
}

/// Packs adjacency lists into a column-sorted, `C29`-validated signed `i32` CSR matrix.
fn pack_weighted_csr(
    n_rows: usize,
    n_cols: usize,
    rows: &[Vec<(usize, f64)>],
    require_unit_row_sum: bool,
    label: &str,
) -> Result<WeightedCsr, ThError> {
    let mut row_ptr = Vec::with_capacity(n_rows + 1);
    let mut col_idx = Vec::new();
    let mut weights = Vec::new();
    row_ptr.push(0_i32);
    for (r_idx, links) in rows.iter().enumerate() {
        let mut sorted = links.clone();
        sorted.sort_by_key(|x| x.0);
        if require_unit_row_sum {
            let w_sum: f64 = sorted.iter().map(|x| x.1).sum();
            if (w_sum - 1.0).abs() > 1.0e-12 {
                return Err(ThError::InvalidInput(format!(
                    "{label} row {r_idx} weights sum to {w_sum:.15} != 1.0"
                )));
            }
        }
        for &(c, w) in &sorted {
            col_idx.push(
                i32::try_from(c).map_err(|_| {
                    ThError::InvalidInput(format!("{label} col overflow"))
                })?,
            );
            weights.push(w);
        }
        row_ptr.push(
            i32::try_from(col_idx.len())
                .map_err(|_| ThError::InvalidInput(format!("{label} nnz overflow")))?,
        );
    }
    if !validate_pin_subchannel_map_i32(n_rows, n_cols, &row_ptr, &col_idx) {
        return Err(ThError::InvalidInput(format!(
            "{label} CSR failed C29 validation"
        )));
    }
    Ok((row_ptr, col_idx, weights))
}

/// Builds unit-row-sum forward `pin -> sub` and transpose `sub -> pin` weighted CSR maps.
fn build_pin_sub_csr(
    n_pins: usize,
    n_sub: usize,
    pin_links: &[Vec<(usize, f64)>],
) -> Result<PinSubCsrPair, ThError> {
    let fwd = pack_weighted_csr(n_pins, n_sub, pin_links, true, "pin_sub")?;
    let mut rev_lists: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_sub];
    for (pin, links) in pin_links.iter().enumerate() {
        for &(sc, w) in links {
            rev_lists[sc].push((pin, w));
        }
    }
    let rev = pack_weighted_csr(n_sub, n_pins, &rev_lists, false, "sub_pin")?;
    Ok((fwd, rev))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::SubchannelGraph;

    #[test]
    fn pin_ring_major_index_is_bijective_and_c3_covariant() {
        for g in [
            SubchannelGraph::superphenix_mox_271().expect("mox graph"),
            SubchannelGraph::superphenix_rb_91().expect("rb graph"),
        ] {
            let mut seen = vec![false; g.n_pins];
            let mut qr_to_pin = std::collections::BTreeMap::new();
            for p in 0..g.n_pins {
                qr_to_pin.insert((g.pin_q[p], g.pin_r[p]), p);
                let rm = g.pin_ring_major_index(p);
                assert!(rm < g.n_pins);
                assert!(!seen[rm], "duplicate ring-major index {rm}");
                seen[rm] = true;
            }
            assert!(seen.into_iter().all(|v| v));
            for p in 0..g.n_pins {
                let (q, r) = (g.pin_q[p], g.pin_r[p]);
                let p_rot = qr_to_pin[&(-q - r, q)];
                let rm = g.pin_ring_major_index(p);
                let rm_rot = g.pin_ring_major_index(p_rot);
                let (ring, pos) = atome_kernel::hexgeom::hex_index_to_ring_pos(rm);
                let (ring_rot, pos_rot) =
                    atome_kernel::hexgeom::hex_index_to_ring_pos(rm_rot);
                assert_eq!(ring, ring_rot);
                if ring > 0 {
                    assert_eq!((pos + 2 * ring) % (6 * ring), pos_rot);
                    assert_eq!(pos % ring, pos_rot % ring);
                }
            }
        }
    }
}
