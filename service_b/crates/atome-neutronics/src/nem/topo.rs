// SPDX-License-Identifier: MIT

//! Mesh sparsity slots, directional 1-hop/2-hop collinear topology, and Legendre moment reconstruction.

use atome_data::MacroXsField;
use atome_kernel::bsr::find_bsr_entry;
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_kernel::marshak::b11_f64;
use atome_kernel::nodal::{prism_face_slot, tri_in_hex_neighbor};
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};

use super::dhat::NemStaticsCache;
use crate::NeutronicsError;
use crate::sp3::MeshSparsityPattern;

// === Mesh Sparsity & Directional Topology ===

// - enumerations section                                                             - //

/// Precomputed CSR/BSR block indices touched by a single mesh face during `D_hat` assembly.
#[derive(Clone, Copy, Debug)]
pub(super) enum NemFaceSlots {
    Interior {
        k_ii: usize,
        k_jj: usize,
        k_ij: usize,
        k_ji: usize,
    },
    Boundary {
        k_ii: usize,
    },
}

// - structures section                                                               - //

/// Diagonal and per-face BSR/CSR slot tables derived once from a [`MeshSparsityPattern`].
pub(super) struct NemSparsitySlots {
    pub(super) diag_slots: Vec<usize>,
    pub(super) face_slots: Vec<NemFaceSlots>,
}

impl NemSparsitySlots {
    // constructors
    /// Looks up diagonal and interior/boundary face matrix slots for every face in `faces`.
    pub(super) fn from_pattern(
        pattern: &MeshSparsityPattern,
        faces: &[FaceDescriptor],
    ) -> Result<Self, NeutronicsError> {
        let nc = pattern.n_cells();
        let indptr = pattern.indptr();
        let indices = pattern.indices();
        let mut diag_slot = Vec::with_capacity(nc);
        for i in 0..nc {
            let cu = usize_to_u32(i)?;
            let slot = find_bsr_entry(indptr, indices, i, cu).ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "missing diagonal slot for cell {i}"
                ))
            })?;
            diag_slot.push(slot);
        }
        let mut face_slots = Vec::with_capacity(faces.len());
        for f in faces {
            let slot = match f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let o_u32 = usize_to_u32(f.owner)?;
                    let n_u32 = usize_to_u32(neighbor)?;
                    let k_ij = find_bsr_entry(indptr, indices, f.owner, n_u32)
                        .ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "missing BSR off-diag slot (i,j)".to_string(),
                            )
                        })?;
                    let k_ji = find_bsr_entry(indptr, indices, neighbor, o_u32)
                        .ok_or_else(|| {
                            NeutronicsError::InvalidInput(
                                "missing BSR off-diag slot (j,i)".to_string(),
                            )
                        })?;
                    NemFaceSlots::Interior {
                        k_ii: diag_slot[f.owner],
                        k_jj: diag_slot[neighbor],
                        k_ij,
                        k_ji,
                    }
                }
                FaceKind::Boundary(_) => NemFaceSlots::Boundary {
                    k_ii: diag_slot[f.owner],
                },
            };
            face_slots.push(slot);
        }
        Ok(Self {
            diag_slots: diag_slot,
            face_slots,
        })
    }
}

/// Back-side connectivity descriptor from a cell to a face's opposite side for directional
/// Legendre reconstruction.
#[derive(Clone, Copy, Debug)]
pub(super) struct CellFaceRef {
    pub(super) face_idx: usize,
    pub(super) is_owner: bool,
    pub(super) other_cell: Option<usize>,
    pub(super) d_other: f64,
    pub(super) normal: [f64; 3],
    pub(super) is_axial: bool,
}

// - enumerations section                                                             - //

/// Upstream (`-u`) stencil support behind a node opposite the target face.
#[derive(Clone, Debug)]
pub(super) enum BackSupport {
    CollinearInterior { cell: usize, ratio: f64 },
    CollinearBoundary { kind: BoundarySupport },
    TriangularBack { cells: [usize; 2], count: usize },
    None,
}

/// Classified boundary condition used by one-sided Legendre and transverse-leakage closures.
#[derive(Clone, Copy, Debug)]
pub(super) enum BoundarySupport {
    Reflective,
    DirichletZero,
    Albedo { gamma: f64 },
    General,
}

// - structures section                                                               - //

/// Precomputed directional 1D stencil topology for one side (owner or neighbor) of a face.
/// Width ratios `ratio` are dimensionless (`d_other / d_self`).
#[derive(Clone, Debug)]
pub(super) struct FaceSideTopo {
    pub(super) d_self: f64,
    pub(super) is_axial: bool,
    pub(super) opp_face_idx: Option<usize>,
    pub(super) back: BackSupport,
    pub(super) back2_cell: Option<(usize, f64)>,
    pub(super) fwd_cell: Option<(usize, f64)>,
    pub(super) fwd2_cell: Option<(usize, f64)>,
    pub(super) fwd_boundary: Option<BoundarySupport>,
}

/// Cached per-cell face adjacency and per-face-side directional stencils for a mesh.
pub(super) struct NemMeshTopo {
    pub(super) cell_faces: Vec<Vec<CellFaceRef>>,
    pub(super) owner_side: Vec<FaceSideTopo>,
    pub(super) neighbor_side: Vec<Option<FaceSideTopo>>,
    pub(super) has_axial_faces: bool,
}

// - functions section                                                                - //

/// Unit direction vector from `from` to `to` `[cm]`, defaulting to `+x` if degenerate.
pub(super) fn unit_normal(from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let len = dx.hypot(dy).hypot(dz);
    if len <= 1.0e-30 {
        [1.0, 0.0, 0.0]
    } else {
        [dx / len, dy / len, dz / len]
    }
}

/// Maps a face [`BoundaryCond`] to its [`BoundarySupport`] tag using group 0 albedo to detect
/// exact reflective (`alpha == 1`) vs Robin `gamma = (1 - alpha) / (1 + alpha)` boundaries.
pub(super) fn boundary_support_kind(bc: &BoundaryCond) -> BoundarySupport {
    match bc {
        BoundaryCond::DirichletZero => BoundarySupport::DirichletZero,
        BoundaryCond::Vacuum => BoundarySupport::Albedo { gamma: 1.0 },
        BoundaryCond::Reflective => BoundarySupport::Reflective,
        BoundaryCond::Albedo(a) => {
            let alpha = a.first().copied().unwrap_or(0.0);
            if (alpha - 1.0).abs() < 1.0e-12 {
                BoundarySupport::Reflective
            } else {
                let gamma = (1.0 - alpha) / (1.0 + alpha).max(1.0e-30);
                BoundarySupport::Albedo { gamma }
            }
        }
        BoundaryCond::MmsFlux(_) => BoundarySupport::General,
    }
}

/// Builds the 1-hop directional [`FaceSideTopo`] for one cell-face pair; selects a collinear
/// opposite face when `dot < -0.98`, otherwise collects up to two back-facing triangular neighbors
/// with `dot < -0.15`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal directional topology builder takes cell face descriptor geometry"
)]
pub(super) fn build_side_topo(
    cell: usize,
    d_self: f64,
    n_out: [f64; 3],
    is_axial: bool,
    fwd_cell: Option<(usize, f64)>,
    fwd_boundary: Option<BoundarySupport>,
    c_faces: &[CellFaceRef],
    faces: &[FaceDescriptor],
) -> FaceSideTopo {
    let mut opp_face_idx = None;
    let mut best_dot = -0.98_f64;
    for cf in c_faces {
        let dp =
            cf.normal[0] * n_out[0] + cf.normal[1] * n_out[1] + cf.normal[2] * n_out[2];
        if dp < best_dot {
            best_dot = dp;
            opp_face_idx = Some(cf.face_idx);
        }
    }
    let back = if let Some(opp_idx) = opp_face_idx {
        let opp_cf = c_faces.iter().find(|c| c.face_idx == opp_idx);
        match opp_cf.and_then(|c| c.other_cell.map(|oc| (oc, c.d_other))) {
            Some((oc, d_o)) => BackSupport::CollinearInterior {
                cell: oc,
                ratio: d_o / d_self,
            },
            None => match &faces[opp_idx].kind {
                FaceKind::Boundary(bc) => BackSupport::CollinearBoundary {
                    kind: boundary_support_kind(bc),
                },
                FaceKind::Interior { .. } => BackSupport::None,
            },
        }
    } else {
        let mut back_cells = [0_usize; 2];
        let mut count = 0_usize;
        for cf in c_faces {
            if cf.is_axial != is_axial {
                continue;
            }
            let dp = cf.normal[0] * n_out[0]
                + cf.normal[1] * n_out[1]
                + cf.normal[2] * n_out[2];
            if dp < -0.15
                && let Some(oc) = cf.other_cell
                && count < 2
            {
                back_cells[count] = oc;
                count += 1;
            }
        }
        if count > 0 {
            BackSupport::TriangularBack {
                cells: back_cells,
                count,
            }
        } else {
            BackSupport::None
        }
    };
    let _ = cell;
    FaceSideTopo {
        d_self,
        is_axial,
        opp_face_idx,
        back,
        back2_cell: None,
        fwd_cell,
        fwd2_cell: None,
        fwd_boundary,
    }
}

/// Second pass over face sides populating 2-hop collinear neighbors (`fwd2_cell`, `back2_cell`)
/// and cumulative half-width ratios for one-sided quadratic reconstruction.
pub(super) fn populate_two_hop_collinear(
    faces: &[FaceDescriptor],
    owner_side: &mut [FaceSideTopo],
    neighbor_side: &mut [Option<FaceSideTopo>],
) {
    let nf = faces.len();
    let orig_owner = owner_side.to_vec();
    let orig_neighbor = neighbor_side.to_vec();
    let back_of_cell_on_face = |face_idx: usize, cell: usize| -> Option<(usize, f64)> {
        let side = if faces[face_idx].owner == cell {
            &orig_owner[face_idx]
        } else {
            orig_neighbor[face_idx].as_ref()?
        };
        match side.back {
            BackSupport::CollinearInterior { cell: c2, ratio } => Some((c2, ratio)),
            _ => None,
        }
    };

    for f_idx in 0..nf {
        // owner_side[f_idx]
        if let Some((r_cell, rr)) = orig_owner[f_idx].fwd_cell
            && let Some((r2, r_r2)) = back_of_cell_on_face(f_idx, r_cell)
        {
            owner_side[f_idx].fwd2_cell = Some((r2, rr * r_r2));
        }
        if let BackSupport::CollinearInterior {
            cell: l_cell,
            ratio: rl,
        } = orig_owner[f_idx].back
            && let Some(opp_idx) = orig_owner[f_idx].opp_face_idx
            && let Some((l2, r_l2)) = back_of_cell_on_face(opp_idx, l_cell)
        {
            owner_side[f_idx].back2_cell = Some((l2, rl * r_l2));
        }
        // neighbor_side[f_idx]
        if let Some(ns) = orig_neighbor[f_idx].as_ref() {
            if let Some((o_cell, ro)) = ns.fwd_cell
                && let Some((o2, r_o2)) = back_of_cell_on_face(f_idx, o_cell)
                && let Some(dst) = neighbor_side[f_idx].as_mut()
            {
                dst.fwd2_cell = Some((o2, ro * r_o2));
            }
            if let BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            } = ns.back
                && let Some(opp_idx) = ns.opp_face_idx
                && let Some((l2, r_l2)) = back_of_cell_on_face(opp_idx, l_cell)
                && let Some(dst) = neighbor_side[f_idx].as_mut()
            {
                dst.back2_cell = Some((l2, rl * r_l2));
            }
        }
    }
}

/// Verifies the `C24` `prism_face_slot` and `tri_in_hex_neighbor` lookup invariants on every
/// 5-face triangular-prism cell in `cell_faces`.
pub(super) fn validate_nodal_prism_and_tri_slots(
    cell_faces: &[Vec<CellFaceRef>],
) -> Result<(), NeutronicsError> {
    for (cell, c_faces) in cell_faces.iter().enumerate() {
        if c_faces.len() == 5 {
            if prism_face_slot(cell, 4).is_none() {
                return Err(NeutronicsError::InvalidInput(format!(
                    "C24 prism_face_slot overflow at cell {cell}"
                )));
            }
            let tri = cell % 6;
            let has_both = tri_in_hex_neighbor(tri, 0).is_some()
                && tri_in_hex_neighbor(tri, 1).is_some()
                && tri_in_hex_neighbor(tri, 2).is_none();
            if !has_both {
                return Err(NeutronicsError::InvalidInput(format!(
                    "C24 tri_in_hex_neighbor invariant failed at tri {tri}"
                )));
            }
        }
    }
    Ok(())
}

impl NemMeshTopo {
    // constructors
    /// Constructs [`NemMeshTopo`] from `mesh` geometry, classifying axial faces by
    /// `|n_z| > 0.9` and populating 1-hop and 2-hop directional stencils.
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds NodeStatics slots and precomputed (K_own+K_nei)^-1 tables"
    )]
    pub(super) fn build(mesh: &dyn GeometryEngine) -> Result<Self, NeutronicsError> {
        let nc = mesh.num_cells();
        let centroids = mesh.cell_centroids();
        let faces = mesh.faces();
        let mut cell_faces = vec![Vec::new(); nc];
        let mut has_axial_faces = false;

        for (f_idx, f) in faces.iter().enumerate() {
            if f.area_cm2 == 0.0 {
                continue;
            }
            let n_own = unit_normal(centroids[f.owner], f.center_cm);
            let is_ax = n_own[2].abs() > 0.9;
            has_axial_faces |= is_ax;
            match f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    cell_faces[f.owner].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: true,
                        other_cell: Some(neighbor),
                        d_other: d_neighbor_cm,
                        normal: n_own,
                        is_axial: is_ax,
                    });
                    let n_nei = unit_normal(centroids[neighbor], f.center_cm);
                    cell_faces[neighbor].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: false,
                        other_cell: Some(f.owner),
                        d_other: f.d_owner_cm,
                        normal: n_nei,
                        is_axial: is_ax,
                    });
                }
                FaceKind::Boundary(_) => {
                    cell_faces[f.owner].push(CellFaceRef {
                        face_idx: f_idx,
                        is_owner: true,
                        other_cell: None,
                        d_other: f.d_owner_cm,
                        normal: n_own,
                        is_axial: is_ax,
                    });
                }
            }
        }

        let mut owner_side = Vec::with_capacity(faces.len());
        let mut neighbor_side = Vec::with_capacity(faces.len());
        for f in faces {
            let n_own = unit_normal(centroids[f.owner], f.center_cm);
            let is_ax = n_own[2].abs() > 0.9;
            match &f.kind {
                FaceKind::Interior {
                    neighbor,
                    d_neighbor_cm,
                } => {
                    let os = build_side_topo(
                        f.owner,
                        f.d_owner_cm,
                        n_own,
                        is_ax,
                        Some((*neighbor, d_neighbor_cm / f.d_owner_cm)),
                        None,
                        &cell_faces[f.owner],
                        faces,
                    );
                    let n_nei = unit_normal(centroids[*neighbor], f.center_cm);
                    let ns = build_side_topo(
                        *neighbor,
                        *d_neighbor_cm,
                        n_nei,
                        is_ax,
                        Some((f.owner, f.d_owner_cm / *d_neighbor_cm)),
                        None,
                        &cell_faces[*neighbor],
                        faces,
                    );
                    owner_side.push(os);
                    neighbor_side.push(Some(ns));
                }
                FaceKind::Boundary(bc) => {
                    let os = build_side_topo(
                        f.owner,
                        f.d_owner_cm,
                        n_own,
                        is_ax,
                        None,
                        Some(boundary_support_kind(bc)),
                        &cell_faces[f.owner],
                        faces,
                    );
                    owner_side.push(os);
                    neighbor_side.push(None);
                }
            }
        }

        populate_two_hop_collinear(faces, &mut owner_side, &mut neighbor_side);
        validate_nodal_prism_and_tri_slots(&cell_faces)?;
        Ok(Self {
            cell_faces,
            owner_side,
            neighbor_side,
            has_axial_faces,
        })
    }
}

/// Fits cell-average-preserving quadratic Legendre moments `[c0, c1, c2]` on `[-1, 1]` from
/// `cell` (`yi`) and two collinear one-sided neighbors `(y1, r1)` and `(y2, r2)` oriented by
/// `dir_sign` (`+1.0` or `-1.0`), falling back to linear when the Vandermonde system is singular.
pub(super) fn one_sided_quadratic_moments(
    yi: f64,
    y1: f64,
    r1: f64,
    y2: f64,
    r2: f64,
    dir_sign: f64,
) -> [f64; 3] {
    let u1 = 1.0 + r1;
    let p1 = u1 * (1.0 + 2.0 * r1);
    let a0 = 1.0 + 2.0 * r1;
    let b0 = a0 + 2.0 * r2;
    let u2 = a0 + r2;
    let p2 = 0.5 * (a0.powi(2) + a0 * b0 + b0.powi(2) - 1.0);
    let det = u1 * p2 - u2 * p1;
    if det.abs() <= 1.0e-30 {
        return [yi, dir_sign * (y1 - yi) / u1, 0.0];
    }
    let dy1 = y1 - yi;
    let dy2 = y2 - yi;
    let c2 = (u1 * dy2 - u2 * dy1) / det;
    let c1 = (dy1 - p1 * c2) / u1;
    [yi, dir_sign * c1, c2]
}

/// Reconstructs Legendre moments `[c0, c1, c2]` for group `g` at a collinear boundary using
/// exact `DirichletZero`, `Reflective`, or Marshak `Albedo` Robin constraints (or 2-hop one-sided
/// quadratic when `d0` is smooth within `0.1%`).
#[allow(
    clippy::too_many_arguments,
    reason = "reconstructs boundary Legendre moments along +u or -u from contiguous cell-major arrays"
)]
#[inline]
pub(super) fn reconstruct_collinear_boundary_g(
    cell: usize,
    side: &FaceSideTopo,
    phi0_cell: &[f64],
    xs: &MacroXsField,
    ng: usize,
    g: usize,
    kind: BoundarySupport,
    adj_cell: usize,
    r_adj: f64,
    y_adj: f64,
    dir_sign: f64,
) -> [f64; 3] {
    let yi = phi0_cell[cell * ng + g];
    let hop2 = if dir_sign > 0.0 {
        side.fwd2_cell
    } else {
        side.back2_cell
    };
    let smooth_3 = |c1: usize, c2: usize| -> bool {
        let di = xs.d0(cell, g);
        let d1 = xs.d0(c1, g);
        let d2 = xs.d0(c2, g);
        (di - d1).abs() <= 1.0e-3 * di.max(d1) && (d1 - d2).abs() <= 1.0e-3 * d1.max(d2)
    };

    match kind {
        BoundarySupport::DirichletZero => {
            let c2 = ((y_adj - yi) / (1.0 + r_adj) - yi) / (2.0 + 2.0 * r_adj);
            let c1 = dir_sign * (yi + c2);
            [yi, c1, c2]
        }
        BoundarySupport::Reflective => {
            let c2 = (y_adj - yi) / ((1.0 + r_adj) * (4.0 + 2.0 * r_adj));
            let c1 = dir_sign * 3.0 * c2;
            [yi, c1, c2]
        }
        BoundarySupport::Albedo { gamma } => {
            let di = xs.d0(cell, g).max(1.0e-30);
            let kb = gamma * b11_f64() * side.d_self / di;
            let slope = (y_adj - yi) / (1.0 + r_adj);
            let c2 = ((1.0 + kb) * slope - kb * yi)
                / (4.0 + 2.0 * r_adj + 2.0 * kb * (1.0 + r_adj));
            let c1 = dir_sign * ((kb * yi + (3.0 + kb) * c2) / (1.0 + kb));
            [yi, c1, c2]
        }
        BoundarySupport::General => {
            if let Some((c2_cell, r2)) = hop2
                && smooth_3(adj_cell, c2_cell)
            {
                one_sided_quadratic_moments(
                    yi,
                    y_adj,
                    r_adj,
                    phi0_cell[c2_cell * ng + g],
                    r2,
                    dir_sign,
                )
            } else {
                [yi, dir_sign * (y_adj - yi) / (1.0 + r_adj), 0.0]
            }
        }
    }
}

/// Zhang-Shu positivity-preserving limiter for a Legendre quadratic `p(u) = y0 + c1*u + c2*(3u^2-1)/2`
/// on `u in [-1, 1]` representing a non-negative physical flux `y0 >= 0`.
///
/// Exact identity (`theta = 1.0`, zero modification) whenever `p(u) >= 0` on `[-1, 1]`, preserving
/// full high-order accuracy in smooth regions while preventing unphysical negative source undershoots
/// across steep fast-group exponential decays (e.g. core -> blanket -> sodium plenum in 33G).
#[inline]
pub(super) fn limit_positive_legendre(m: [f64; 3]) -> [f64; 3] {
    let [y0, c1, c2] = m;
    if y0 <= 0.0 {
        return [y0, 0.0, 0.0];
    }
    if y0 >= c1.abs() + c2.abs() {
        return m;
    }
    let mut p_min = (y0 - c1 + c2).min(y0 + c1 + c2);
    if c2 > 0.0 && c1.abs() < 3.0 * c2 {
        let p_vert = y0 - 0.5 * c2 - (c1 * c1) / (6.0 * c2);
        p_min = p_min.min(p_vert);
    }
    if p_min >= 0.0 {
        return m;
    }
    let denom = y0 - p_min;
    if denom <= 1.0e-300 {
        return [y0, 0.0, 0.0];
    }
    let theta = (y0 / denom).clamp(0.0, 1.0);
    [y0, theta * c1, theta * c2]
}

/// Reconstructs positivity-preserving `[c1, c2]` Legendre moments across groups `0..n_eval`
/// for one `(cell, side)` in a single pass (`c0` equals `phi0_cell[cell * ng + g]`), hoisting
/// topology invariants outside the group loop for contiguous `[c1, c2]` output.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "loop-interchanged face-side Legendre moment reconstruction with geometry-specialized fast paths"
)]
pub(super) fn reconstruct_legendre_moments_m12_all_groups(
    cell: usize,
    side: &FaceSideTopo,
    phi0_cell: &[f64],
    xs: &MacroXsField,
    statics: Option<&NemStaticsCache>,
    ng: usize,
    n_eval: usize,
    out: &mut [[f64; 2]],
) {
    let p_i = &phi0_cell[cell * ng..(cell + 1) * ng];
    let d0_of =
        |c: usize| -> &[f64] { statics.map_or_else(|| xs.cell_d0(c), |sc| sc.d0_row(c)) };
    let eff = |yi: f64, di: f64, vo: f64, dj: f64, r: f64| -> f64 {
        if di.to_bits() == dj.to_bits() {
            vo
        } else {
            let weight = (dj * (1.0 + r)) / (dj + r * di);
            yi + weight * (vo - yi)
        }
    };

    match (&side.back, side.fwd_cell, side.fwd_boundary) {
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            Some((r_cell, rr)),
            _,
        ) => {
            let lc = *l_cell;
            let rl = *rl;
            let p_l = &phi0_cell[lc * ng..(lc + 1) * ng];
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_sum = 1.0 / (1.0 + rl + rr);
            let c1_scale = 1.0 + 2.0 * rr;
            if statics
                .is_some_and(|sc| sc.same_mat(cell, lc) && sc.same_mat(cell, r_cell))
            {
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let yl = p_l[g];
                    let yr = p_r[g];
                    let c2 =
                        f64::midpoint((yl - yi) * inv_1pl, (yr - yi) * inv_1pr) * inv_sum;
                    let c1 = (yr - yi) * inv_1pr - c1_scale * c2;
                    let m = limit_positive_legendre([yi, c1, c2]);
                    out[g] = [m[1], m[2]];
                }
            } else {
                let d_i = d0_of(cell);
                let d_l = d0_of(lc);
                let d_r = d0_of(r_cell);
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let di = d_i[g];
                    let yl = eff(yi, di, p_l[g], d_l[g], rl);
                    let yr = eff(yi, di, p_r[g], d_r[g], rr);
                    let c2 =
                        f64::midpoint((yl - yi) * inv_1pl, (yr - yi) * inv_1pr) * inv_sum;
                    let c1 = (yr - yi) * inv_1pr - c1_scale * c2;
                    let m = limit_positive_legendre([yi, c1, c2]);
                    out[g] = [m[1], m[2]];
                }
            }
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_r = d0_of(r_cell);
            for g in 0..n_eval {
                let yr = eff(p_i[g], d_i[g], p_r[g], d_r[g], rr);
                let m = limit_positive_legendre(reconstruct_collinear_boundary_g(
                    cell, side, phi0_cell, xs, ng, g, *kind, r_cell, rr, yr, 1.0,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let p_l = &phi0_cell[*l_cell * ng..(*l_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_l = d0_of(*l_cell);
            for g in 0..n_eval {
                let yl = eff(p_i[g], d_i[g], p_l[g], d_l[g], *rl);
                let m = limit_positive_legendre(reconstruct_collinear_boundary_g(
                    cell, side, phi0_cell, xs, ng, g, b_kind, *l_cell, *rl, yl, -1.0,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (BackSupport::TriangularBack { cells, count }, Some((r_cell, rr)), _)
            if *count == 2 =>
        {
            let c0 = cells[0];
            let c1 = cells[1];
            let p_b0 = &phi0_cell[c0 * ng..(c0 + 1) * ng];
            let p_b1 = &phi0_cell[c1 * ng..(c1 + 1) * ng];
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let u_r = 1.0 + rr;
            let p2_r = 0.5 * (3.0 * u_r * u_r - 1.0);
            let inv_denom = 1.0 / (u_r + p2_r);
            if statics.is_some_and(|sc| {
                sc.same_mat(cell, c0)
                    && sc.same_mat(cell, c1)
                    && sc.same_mat(cell, r_cell)
            }) {
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let yl = f64::midpoint(p_b0[g], p_b1[g]);
                    let yr = p_r[g];
                    let c2 = (u_r * (yl - yi) + (yr - yi)) * inv_denom;
                    let c1_m = c2 - (yl - yi);
                    let m = limit_positive_legendre([yi, c1_m, c2]);
                    out[g] = [m[1], m[2]];
                }
            } else {
                let d_i = d0_of(cell);
                let d_b0 = d0_of(c0);
                let d_b1 = d0_of(c1);
                let d_r = d0_of(r_cell);
                for g in 0..n_eval {
                    let yi = p_i[g];
                    let di = d_i[g];
                    let yl0 = eff(yi, di, p_b0[g], d_b0[g], 1.0);
                    let yl1 = eff(yi, di, p_b1[g], d_b1[g], 1.0);
                    let yl = f64::midpoint(yl0, yl1);
                    let yr = eff(yi, di, p_r[g], d_r[g], rr);
                    let c2 = (u_r * (yl - yi) + (yr - yi)) * inv_denom;
                    let c1_m = c2 - (yl - yi);
                    let m = limit_positive_legendre([yi, c1_m, c2]);
                    out[g] = [m[1], m[2]];
                }
            }
        }
        (BackSupport::TriangularBack { cells, count }, fwd_cell, fwd_boundary) => {
            let inv_cnt = 1.0 / usize_to_f64(*count);
            let d_i = d0_of(cell);
            for g in 0..n_eval {
                let yi = p_i[g];
                let di = d_i[g];
                let mut yl_sum = 0.0_f64;
                for &c in cells.iter().take(*count) {
                    yl_sum += eff(yi, di, phi0_cell[c * ng + g], d0_of(c)[g], 1.0);
                }
                let yl = yl_sum * inv_cnt;
                let fwd = fwd_cell.map(|(r_cell, rr)| {
                    (
                        eff(yi, di, phi0_cell[r_cell * ng + g], d0_of(r_cell)[g], rr),
                        rr,
                    )
                });
                let m = limit_positive_legendre(reconstruct_triangular_moments(
                    yi,
                    yl,
                    fwd,
                    fwd_boundary,
                ));
                out[g] = [m[1], m[2]];
            }
        }
        (_, Some((r_cell, rr)), _) => {
            let p_r = &phi0_cell[r_cell * ng..(r_cell + 1) * ng];
            let d_i = d0_of(cell);
            let d_r = d0_of(r_cell);
            let inv_1pr = 1.0 / (1.0 + rr);
            for g in 0..n_eval {
                let yi = p_i[g];
                let yr = eff(yi, d_i[g], p_r[g], d_r[g], rr);
                let m = limit_positive_legendre([yi, (yr - yi) * inv_1pr, 0.0]);
                out[g] = [m[1], m[2]];
            }
        }
        _ => {
            out[..n_eval].fill([0.0, 0.0]);
        }
    }
}

/// Fits Legendre moments `[c0, c1, c2]` across a triangular node with averaged back value `yl`
/// at `u = -1` and optional forward neighbor `(yr, rr)` or boundary closure at `u = +1`.
pub(super) fn reconstruct_triangular_moments(
    yi: f64,
    yl: f64,
    fwd: Option<(f64, f64)>,
    fwd_boundary: Option<BoundarySupport>,
) -> [f64; 3] {
    if let Some((yr, rr)) = fwd {
        let u_r = 1.0 + rr;
        let p2_r = 0.5 * (3.0 * u_r * u_r - 1.0);
        let denom = u_r + p2_r;
        let c2 = (u_r * (yl - yi) + (yr - yi)) / denom;
        let c1 = c2 - (yl - yi);
        return [yi, c1, c2];
    }
    match fwd_boundary {
        Some(BoundarySupport::DirichletZero) => {
            // yi + c1 + c2 = 0 and yi - c1 + c2 = yl => c1 = -0.5 * yl, c2 = 0.5 * yl - yi
            [yi, -0.5 * yl, 0.5 * yl - yi]
        }
        Some(BoundarySupport::Reflective) => {
            // yi - c1 + c2 = yl and c1 + 3 c2 = 0 => c1 = -3 c2 => 4 c2 = yl - yi
            let c2 = 0.25 * (yl - yi);
            [yi, -3.0 * c2, c2]
        }
        Some(BoundarySupport::General | BoundarySupport::Albedo { .. }) => {
            [yi, yi - yl, 0.0]
        }
        None => [yi, 0.0, 0.0],
    }
}
