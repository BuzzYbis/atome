// SPDX-License-Identifier: MIT

//! Nodal equivalence `D_hat` state, flux-independent statics cache, adaptive face damping,
//! and directional transverse-leakage Legendre reconstruction.

use std::collections::HashMap;

use atome_data::MacroXsField;
use atome_kernel::cast::u32_to_usize;
use atome_kernel::marshak::{marshak_p1_robin_f64, marshak_surface_matrix_f64};
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine};
use rayon::prelude::*;

use super::TransverseLeakageOrder;
use super::operator::{CompactNemBsr, FlatScatter};
use super::topo::{
    BackSupport, BoundarySupport, FaceSideTopo, NemFaceSlots, NemMeshTopo,
    NemSparsitySlots, one_sided_quadratic_moments,
};
use super::two_node::{FastNodeStatics, node_statics};
use crate::NeutronicsError;
use crate::sp3::{TransportMode, WithinGroupOperator};

// === NLI State, D_hat Equivalence & Wielandt Outer Loop ===

// - structures section                                                               - //

/// Per-face adaptive damping metadata (`8 B`, kept separate from the `32 B` `[f64; 4]` coupling
/// values so `refresh_nli_currents_from_fields` and `refresh_nli_j0_only` stream only `32 B/fg`
/// instead of `88 B/fg`).
#[derive(Clone, Copy)]
pub(super) struct FaceDampMeta {
    /// Per-face adaptive relaxation multiplier in `[0.25, 1.85]`, halved on `Delta D_hat` sign flips
    /// and secant/Aitken-accelerated on monotone slowly contracting modes.
    pub(super) omega_f: f32,
    /// Previous step's `Delta D_hat` (preserving sign and contraction ratio in `4 B`).
    pub(super) prev_delta: f32,
}

impl Default for FaceDampMeta {
    // required functions
    #[inline]
    fn default() -> Self {
        Self {
            omega_f: 1.0,
            prev_delta: 0.0,
        }
    }
}

// - functions section                                                                - //

/// Updates a face's adaptive relaxation factor: halves into `[0.25, 1.0]` on sign flips,
/// recovers `1.35x` toward `1.0` on monotone steps, and once global damping has released
/// (`base_omega >= 0.99`) applies damped per-face secant/Aitken over-relaxation up to `1.85`
/// on genuinely slow monotone Picard modes (`0.50 <= r <= 0.92`, M-matrix guarded at caller).
#[inline]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 storage in 8-byte per-face damping metadata"
)]
pub(super) fn adaptive_face_omega(
    meta: &mut FaceDampMeta,
    base_omega: f64,
    delta: f64,
) -> f64 {
    if delta != 0.0 && delta.is_finite() {
        let prev = f64::from(meta.prev_delta);
        if prev != 0.0 && (prev > 0.0) != (delta > 0.0) {
            meta.omega_f = (meta.omega_f.min(1.0) * 0.5).max(0.25);
        } else if prev != 0.0 {
            let w_prev = f64::from(meta.omega_f);
            if w_prev < 1.0 {
                meta.omega_f = (w_prev * 1.35).min(1.0) as f32;
            } else if base_omega >= 0.99 {
                let ad = delta.abs();
                let ap = prev.abs();
                if ad >= 0.50 * ap && ad <= 0.92 * ap {
                    let r = ad / ap;
                    let w_opt = (0.75 * w_prev / (1.0 - r)).clamp(1.0, 1.85);
                    let w_next =
                        (0.5 * w_prev + 0.5 * w_opt).min(w_prev * 1.25).min(1.85);
                    meta.omega_f = w_next as f32;
                } else if ad < 0.25 * ap && w_prev > 1.0 {
                    meta.omega_f = (0.5 * w_prev + 0.5).max(1.0) as f32;
                }
            }
        }
        let stored = if delta.abs() >= 1.0e-35 {
            delta
        } else {
            delta.signum() * 1.0e-35
        };
        meta.prev_delta = stored as f32;
    }
    let cap = if base_omega >= 0.99 { 1.85 } else { 1.0 };
    (base_omega * f64::from(meta.omega_f)).clamp(0.1, cap)
}

// - constants section                                                                - //

/// Face-tile width for cache-tiled parallel `D_hat` updates and packed `asm_packed` assembly
/// (`[tile * n_groups * DHAT_TILE + g * DHAT_TILE + local_f]`).
pub(super) const DHAT_TILE: usize = 48;

// - structures section                                                               - //

/// Mutable nonlinear nodal-equivalence (`D_hat`) coupling state and immutable deduplicated
/// face conductance/statics tables shared across `NLI` outer cycles.
pub(super) struct DhatState {
    pub(super) n_groups: usize,
    pub(super) n_faces: usize,
    /// Face-major `[f_idx * n_groups + g]` compact nodal coupling values (`32 B` each):
    /// - Interior face: `[delta_tau0, d_hat0, d_hat2, d_hat20]`
    /// - Boundary face: `[0.0, dh_bnd0, dh_bnd2, dh_bnd20]`
    pub(super) vals: Vec<[f64; 4]>,
    /// Face-major `[f_idx * n_groups + g]` adaptive damping state (`8 B` each, untouched by refreshes).
    pub(super) meta: Vec<FaceDampMeta>,
    /// Deduplicated immutable `(tau0, tau2)` table slot per face (`u32::MAX` for boundary/zero-area).
    pub(super) tau_slot: Vec<u32>,
    /// `[slot * n_groups + g]` precomputed `[tau0, tau2]` (typically < 100 KB, L2-resident on SPX).
    pub(super) tau_table: Vec<[f64; 2]>,
    /// Cache-tiled `[tile * n_groups * DHAT_TILE + g * DHAT_TILE + local_f]` packed assembly terms
    /// (`[dt0, dh0, 5*dh20, 5*dh2]` for interior; `[area*dh_bnd0, 5*area*dh_bnd20, 5*area*dh_bnd2, 0]`
    /// for boundary) enabling contiguous 2 KB streaming reads per tile during `CompactNemBsr` assembly.
    pub(super) asm_packed: Vec<[f64; 4]>,
    /// Collapsed 1-group net currents per face (`sum_g j0[f, g]`, `2 MB` vs `136 MB` multi-group `face_j0/j2`).
    pub(super) face_j0_1g: Vec<f64>,
    /// Precomputed cell-major `[cell * n_groups + g]` removal cross section `sig_t - sig_s0[g,g]`.
    pub(super) sig_r: Vec<f64>,
    /// Per-cell flag indicating at least one nonzero `nu_sig_f` group (skips fission loops in non-fissile cells).
    pub(super) cell_has_fission: Vec<bool>,
    /// Flux-independent node data and L1-resident material XS tables, built on the first `SP3` update.
    pub(super) statics: Option<NemStaticsCache>,
}

/// Cell-major `[cell * ng + g]` flux moments and leakages (48 B contiguous per cell-group so
/// `update_one_face_all_groups` streams sequentially across `g = 0..ng` instead of taking 6 strided
/// 800 KB cache misses per group).
#[derive(Clone, Copy, Default)]
pub(super) struct CellNodalField {
    pub(super) p0h: f64,
    pub(super) p2: f64,
    pub(super) tot0: f64,
    pub(super) tot2: f64,
    pub(super) lat0: f64,
    pub(super) lat2: f64,
}

/// Per-cell axial interior side cache entry `[q1, q2, l0_1, l0_2, l2_1, l2_2]` (`48 B`).
#[derive(Clone, Copy, Default)]
pub(super) struct AxialSideEntry {
    pub(super) q1: f64,
    pub(super) q2: f64,
    pub(super) l0_1: f64,
    pub(super) l0_2: f64,
    pub(super) l2_1: f64,
    pub(super) l2_2: f64,
}

/// Persistent per-solve scratch buffers for [`perform_dhat_update`] (zero per-update allocation).
pub(super) struct DhatScratch {
    pub(super) phi0_cell: Vec<f64>,
    pub(super) q0_cell: Vec<f64>,
    pub(super) cell_fields: Vec<CellNodalField>,
    pub(super) nli_j0: Vec<f64>,
    pub(super) nli_j2: Vec<f64>,
    /// Canonical interior axial face index (`+z` side) per cell (`u32::MAX` if not axial interior).
    pub(super) axial_canon_face: Vec<u32>,
    /// Cached `[cell * ng + g]` axial `(q1, q2, l0_1, l0_2, l2_1, l2_2)` on the canonical face.
    pub(super) axial_cache: Vec<AxialSideEntry>,
}

impl DhatScratch {
    // constructors
    /// Allocates persistent Pass 1–3 scratch buffers for `nc` cells, `nf` faces, and `ng` groups.
    pub(super) fn new(nc: usize, nf: usize, ng: usize) -> Self {
        Self {
            phi0_cell: vec![0.0_f64; nc * ng],
            q0_cell: vec![0.0_f64; nc * ng],
            cell_fields: vec![CellNodalField::default(); nc * ng],
            nli_j0: vec![0.0_f64; nf * ng],
            nli_j2: vec![0.0_f64; nf * ng],
            axial_canon_face: Vec::new(),
            axial_cache: Vec::new(),
        }
    }
}

/// Compact [`FastNodeStatics`] of every face side, precomputed `(K_own + K_nei)^{-1}` of every
/// unique interior face pair, and material-deduplicated L1-resident XS tables (`~13 KB` vs `130 MB`
/// per-cell XS arrays on SPX).
pub(super) struct NemStaticsCache {
    pub(super) n_groups: usize,
    /// Deduplicated material ID per cell (`nc` entries) matching `(d0, d2, sig_r, sig_t, sig_t2, nu_sig_f, chi, scat)`.
    pub(super) cell_mat: Vec<u32>,
    /// `[mat * n_groups + g]` L1-resident material diffusion and reaction tables.
    pub(super) mat_d0: Vec<f64>,
    pub(super) mat_d2: Vec<f64>,
    pub(super) mat_sig_t: Vec<f64>,
    pub(super) mat_nu_sig_f: Vec<f64>,
    pub(super) mat_chi: Vec<f64>,
    pub(super) mat_has_fission: Vec<bool>,
    /// Slot of each face side: `[2 * f]` owner, `[2 * f + 1]` neighbor (`u32::MAX` = no side).
    pub(super) side_slot: Vec<u32>,
    /// `[slot * n_groups + g]`.
    pub(super) table: Vec<FastNodeStatics>,
    /// Unique `(slot_own, slot_nei)` pair index per face (`u32::MAX` for boundary or singular pair).
    pub(super) pair_slot: Vec<u32>,
    /// `[pair * n_groups + g]` precomputed `(K_own + K_nei)^{-1}` eliminating per-face-group divisions.
    pub(super) pair_k_inv: Vec<[[f64; 2]; 2]>,
}

impl NemStaticsCache {
    // constructors
    /// `None` when any slot fails the nodal domain checks: the uncached path then reports the
    /// error exactly where it did before (only on active faces).
    #[allow(
        clippy::too_many_lines,
        reason = "deduplicates cell materials, builds FastNodeStatics slots, L1 XS tables, and (K_own+K_nei)^-1 tables"
    )]
    pub(super) fn build(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        sig_r: &[f64],
    ) -> Option<Self> {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let faces = mesh.faces();
        let mut cell_mat = vec![0_u32; nc];
        let mut rep_cell: Vec<usize> = Vec::new();
        let mut scat_buckets: Vec<Vec<u32>> = vec![Vec::new(); scat_flat.n_mats.max(1)];

        let cell_xs_eq = |a: usize, b: usize| -> bool {
            let sa = xs.state_of_cell(a);
            let sb = xs.state_of_cell(b);
            if sa == sb {
                return true;
            }
            let ba = sa * ng;
            let bb = sb * ng;
            let ca = a * ng;
            let cb = b * ng;
            let d0_arr = xs.state_d0();
            let d2_arr = xs.state_d2();
            let st_arr = xs.state_sig_t();
            let st2_arr = xs.state_sig_t2();
            let nsf_arr = xs.state_nu_sig_f();
            let chi_arr = xs.state_chi();
            for g in 0..ng {
                if d0_arr[ba + g].to_bits() != d0_arr[bb + g].to_bits()
                    || d2_arr[ba + g].to_bits() != d2_arr[bb + g].to_bits()
                    || sig_r[ca + g].to_bits() != sig_r[cb + g].to_bits()
                    || st_arr[ba + g].to_bits() != st_arr[bb + g].to_bits()
                    || st2_arr[ba + g].to_bits() != st2_arr[bb + g].to_bits()
                    || nsf_arr[ba + g].to_bits() != nsf_arr[bb + g].to_bits()
                    || chi_arr[ba + g].to_bits() != chi_arr[bb + g].to_bits()
                {
                    return false;
                }
            }
            true
        };

        for (cell, cm_out) in cell_mat.iter_mut().enumerate().take(nc) {
            let sm = u32_to_usize(scat_flat.cell_mat[cell]);
            let bucket = &mut scat_buckets[sm];
            let found = bucket
                .iter()
                .copied()
                .find(|&id| cell_xs_eq(cell, rep_cell[u32_to_usize(id)]));
            let id = if let Some(existing) = found {
                existing
            } else {
                let next = u32::try_from(rep_cell.len()).ok()?;
                rep_cell.push(cell);
                bucket.push(next);
                next
            };
            *cm_out = id;
        }

        let n_mats = rep_cell.len();
        let mut mat_d0 = Vec::with_capacity(n_mats * ng);
        let mut mat_d2 = Vec::with_capacity(n_mats * ng);
        let mut mat_sig_t = Vec::with_capacity(n_mats * ng);
        let mut mat_nu_sig_f = Vec::with_capacity(n_mats * ng);
        let mut mat_chi = Vec::with_capacity(n_mats * ng);
        let mut mat_has_fission = Vec::with_capacity(n_mats);
        for &rc in &rep_cell {
            mat_d0.extend_from_slice(xs.cell_d0(rc));
            mat_d2.extend_from_slice(xs.cell_d2(rc));
            mat_sig_t.extend_from_slice(xs.cell_sig_t(rc));
            let nsf_rc = xs.cell_nu_sig_f(rc);
            mat_nu_sig_f.extend_from_slice(nsf_rc);
            mat_chi.extend_from_slice(xs.cell_chi(rc));
            mat_has_fission.push(nsf_rc.iter().any(|&v| v != 0.0));
        }

        let mut slot_of: HashMap<(u32, u64), u32> = HashMap::new();
        let mut side_slot = vec![u32::MAX; 2 * faces.len()];
        let mut table: Vec<FastNodeStatics> = Vec::new();
        let mut pair_of: HashMap<(u32, u32), u32> = HashMap::new();
        let mut pair_slot = vec![u32::MAX; faces.len()];
        let mut pair_k_inv: Vec<[[f64; 2]; 2]> = Vec::new();

        for (f_idx, f) in faces.iter().enumerate() {
            let neighbor = match &f.kind {
                FaceKind::Interior { neighbor, .. } => topo.neighbor_side[f_idx]
                    .as_ref()
                    .map(|side| (*neighbor, side)),
                FaceKind::Boundary(_) => None,
            };
            let sides = [Some((f.owner, &topo.owner_side[f_idx])), neighbor];
            for (k, side) in sides.iter().enumerate() {
                let Some((cell, side)) = side else { continue };
                let mat = cell_mat[*cell];
                let slot_key = (mat, side.d_self.to_bits());
                let slot = if let Some(&slot) = slot_of.get(&slot_key) {
                    slot
                } else {
                    let slot = u32::try_from(slot_of.len()).ok()?;
                    let rc = rep_cell[u32_to_usize(mat)];
                    let s_base = xs.state_of_cell(rc) * ng;
                    for g in 0..ng {
                        let ns = node_statics(
                            xs.state_d0()[s_base + g],
                            xs.state_d2()[s_base + g],
                            sig_r[rc * ng + g],
                            xs.state_sig_t2()[s_base + g],
                            side.d_self,
                        )
                        .ok()?;
                        table.push(FastNodeStatics::from(ns));
                    }
                    slot_of.insert(slot_key, slot);
                    slot
                };
                side_slot[2 * f_idx + k] = slot;
            }
            let so = side_slot[2 * f_idx];
            let sn = side_slot[2 * f_idx + 1];
            if so != u32::MAX && sn != u32::MAX {
                let pid = if let Some(&pid) = pair_of.get(&(so, sn)) {
                    pid
                } else {
                    let s_own =
                        &table[u32_to_usize(so) * ng..(u32_to_usize(so) + 1) * ng];
                    let s_nei =
                        &table[u32_to_usize(sn) * ng..(u32_to_usize(sn) + 1) * ng];
                    let mut invs = Vec::with_capacity(ng);
                    let mut ok = true;
                    for g in 0..ng {
                        let ko = s_own[g].k_mat;
                        let kn = s_nei[g].k_mat;
                        let m00 = ko[0][0] + kn[0][0];
                        let m01 = ko[0][1] + kn[0][1];
                        let m10 = ko[1][0] + kn[1][0];
                        let m11 = ko[1][1] + kn[1][1];
                        let det = m00 * m11 - m01 * m10;
                        if !det.is_finite() || det.abs() <= 1.0e-30 {
                            ok = false;
                            break;
                        }
                        let inv = 1.0 / det;
                        invs.push([[m11 * inv, -m01 * inv], [-m10 * inv, m00 * inv]]);
                    }
                    let pid = if ok {
                        let pid = u32::try_from(pair_k_inv.len() / ng).ok()?;
                        pair_k_inv.extend_from_slice(&invs);
                        pid
                    } else {
                        u32::MAX
                    };
                    pair_of.insert((so, sn), pid);
                    pid
                };
                pair_slot[f_idx] = pid;
            }
        }
        Some(Self {
            n_groups: ng,
            cell_mat,
            mat_d0,
            mat_d2,
            mat_sig_t,
            mat_nu_sig_f,
            mat_chi,
            mat_has_fission,
            side_slot,
            table,
            pair_slot,
            pair_k_inv,
        })
    }

    // functions
    /// Returns the `[0..n_groups]` [`FastNodeStatics`] slice for face `f_idx`'s owner or neighbor side.
    #[inline]
    pub(super) fn side_slice(
        &self,
        f_idx: usize,
        neighbor: bool,
    ) -> Option<&[FastNodeStatics]> {
        let slot = *self.side_slot.get(2 * f_idx + usize::from(neighbor))?;
        if slot == u32::MAX {
            return None;
        }
        let s = u32_to_usize(slot) * self.n_groups;
        self.table.get(s..s + self.n_groups)
    }

    /// Returns the precomputed `(K_own + K_nei)^{-1}` slice across all groups for interior face `f_idx`.
    #[inline]
    pub(super) fn pair_inv_slice(&self, f_idx: usize) -> Option<&[[[f64; 2]; 2]]> {
        let pid = *self.pair_slot.get(f_idx)?;
        if pid == u32::MAX {
            return None;
        }
        let s = u32_to_usize(pid) * self.n_groups;
        self.pair_k_inv.get(s..s + self.n_groups)
    }

    #[inline]
    pub(super) fn d0_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_d0[m..m + self.n_groups]
    }

    #[inline]
    pub(super) fn d2_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_d2[m..m + self.n_groups]
    }

    #[inline]
    pub(super) fn sig_t_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_sig_t[m..m + self.n_groups]
    }

    #[inline]
    pub(super) fn chi_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_chi[m..m + self.n_groups]
    }

    #[inline]
    pub(super) fn nsf_row(&self, cell: usize) -> &[f64] {
        let m = u32_to_usize(self.cell_mat[cell]) * self.n_groups;
        &self.mat_nu_sig_f[m..m + self.n_groups]
    }

    #[inline]
    pub(super) fn has_fission(&self, cell: usize) -> bool {
        self.mat_has_fission[u32_to_usize(self.cell_mat[cell])]
    }

    #[inline]
    pub(super) fn same_mat(&self, a: usize, b: usize) -> bool {
        self.cell_mat[a] == self.cell_mat[b]
    }
}

impl DhatState {
    // constructors
    /// Builds [`DhatState`] with deduplicated `(tau0, tau2)` tables, cell-major removal XS
    /// `sig_r` `[cm^-1]`, fission masks, and zero-initialized `asm_packed` tiles.
    #[allow(
        clippy::too_many_lines,
        reason = "builds compact D_hat arrays and deduplicated L2-resident (tau0, tau2) face tables"
    )]
    pub(super) fn new(
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        scat_flat: &FlatScatter,
    ) -> Self {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let mesh_faces = mesh.faces();
        let nf = mesh_faces.len();

        // Deduplicate per-cell `(d0, d2)` profiles (seeded by `scat_flat.cell_mat` buckets) so
        // `(tau0, tau2)` per face collapses from 137 MB to ~40-100 KB on homogeneous/zoned cores.
        let mut cell_dmat = vec![0_u32; nc];
        let mut rep_cell: Vec<usize> = Vec::new();
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); scat_flat.n_mats.max(1)];
        let d_eq = |a: usize, b: usize| -> bool {
            let sa = xs.state_of_cell(a);
            let sb = xs.state_of_cell(b);
            if sa == sb {
                return true;
            }
            let ba = sa * ng;
            let bb = sb * ng;
            let d0_arr = xs.state_d0();
            let d2_arr = xs.state_d2();
            for g in 0..ng {
                if d0_arr[ba + g].to_bits() != d0_arr[bb + g].to_bits()
                    || d2_arr[ba + g].to_bits() != d2_arr[bb + g].to_bits()
                {
                    return false;
                }
            }
            true
        };
        for (cell, dm_out) in cell_dmat.iter_mut().enumerate().take(nc) {
            let sm = u32_to_usize(scat_flat.cell_mat[cell]);
            let bucket = &mut buckets[sm];
            let found = bucket
                .iter()
                .copied()
                .find(|&id| d_eq(cell, rep_cell[u32_to_usize(id)]));
            let id = if let Some(existing) = found {
                existing
            } else {
                let next = u32::try_from(rep_cell.len()).unwrap_or(u32::MAX);
                rep_cell.push(cell);
                bucket.push(next);
                next
            };
            *dm_out = id;
        }

        let mut tau_map: HashMap<(u32, u32, u64, u64, u64), u32> = HashMap::new();
        let mut tau_slot = vec![u32::MAX; nf];
        let mut tau_table: Vec<[f64; 2]> = Vec::new();
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            if f.area_cm2 == 0.0 {
                continue;
            }
            if let FaceKind::Interior {
                neighbor,
                d_neighbor_cm,
            } = f.kind
            {
                let mo = cell_dmat[f.owner];
                let mn = cell_dmat[neighbor];
                let key = (
                    mo,
                    mn,
                    f.area_cm2.to_bits(),
                    f.d_owner_cm.to_bits(),
                    d_neighbor_cm.to_bits(),
                );
                let slot = if let Some(&s) = tau_map.get(&key) {
                    s
                } else {
                    let s = u32::try_from(tau_table.len() / ng).unwrap_or(u32::MAX);
                    let d0_i = xs.cell_d0(f.owner);
                    let d0_j = xs.cell_d0(neighbor);
                    let d2_i = xs.cell_d2(f.owner);
                    let d2_j = xs.cell_d2(neighbor);
                    for g in 0..ng {
                        let t0 = f.area_cm2
                            / (f.d_owner_cm / d0_i[g] + d_neighbor_cm / d0_j[g]);
                        let t2 = f.area_cm2
                            / (f.d_owner_cm / d2_i[g] + d_neighbor_cm / d2_j[g]);
                        tau_table.push([t0, t2]);
                    }
                    tau_map.insert(key, s);
                    s
                };
                tau_slot[f_idx] = slot;
            }
        }

        let mut sig_r = vec![0.0_f64; nc * ng];
        sig_r
            .par_chunks_mut(ng)
            .enumerate()
            .for_each(|(cell, dst)| {
                let s = xs.state_of_cell(cell);
                let st_s = &xs.state_sig_t()[s * ng..(s + 1) * ng];
                let s0 = &xs.state_sig_s0()[s];
                for (g, out) in dst.iter_mut().enumerate() {
                    *out = st_s[g] - s0.diag_entry(g);
                }
            });
        let cell_has_fission: Vec<bool> = (0..nc)
            .map(|c| xs.cell_nu_sig_f(c).iter().any(|&v| v != 0.0))
            .collect();
        let asm_packed = vec![[0.0_f64; 4]; nf.div_ceil(DHAT_TILE) * ng * DHAT_TILE];
        Self {
            n_groups: ng,
            n_faces: nf,
            vals: vec![[0.0_f64; 4]; nf * ng],
            meta: vec![FaceDampMeta::default(); nf * ng],
            tau_slot,
            tau_table,
            asm_packed,
            face_j0_1g: vec![0.0_f64; nf],
            sig_r,
            cell_has_fission,
            statics: None,
        }
    }

    // functions
    /// Seeds nonlinear `D_hat` coupling terms from a previous converged solve while retaining
    /// freshly computed `tau0`/`tau2` for the updated cross sections.
    pub(super) fn seed_from_warm(
        &mut self,
        mesh: &dyn GeometryEngine,
        prev: &[[f64; 4]],
    ) {
        let ng = self.n_groups;
        let mesh_faces = mesh.faces();
        self.vals.copy_from_slice(prev);
        self.meta.fill(FaceDampMeta::default());
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            let s = f_idx * ng;
            let t_idx = f_idx / DHAT_TILE;
            let lf = f_idx % DHAT_TILE;
            let is_bnd = matches!(f.kind, FaceKind::Boundary(_));
            for g in 0..ng {
                let v = self.vals[s + g];
                self.asm_packed[(t_idx * ng + g) * DHAT_TILE + lf] = if is_bnd {
                    let a = f.area_cm2;
                    [a * v[1], 5.0 * a * v[3], 5.0 * a * v[2], 0.0]
                } else {
                    [v[0], v[1], 5.0 * v[3], 5.0 * v[2]]
                };
            }
        }
    }

    /// Cache-friendly refresh of `nli_j0` and `nli_j2` reading compact `32 B` `vals`, L2-resident
    /// `tau_table`, and contiguous cell-major `cell_fields` in `DHAT_TILE`-face (`48`-face) tiles.
    /// When `active_groups` is `Some(ag)`, only those groups are refreshed.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "parallel tiled NLI current refresh supporting full-group and selective-group updates"
    )]
    pub(super) fn refresh_nli_currents_from_fields(
        &self,
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        cell_fields: &[CellNodalField],
        active_groups: Option<&[usize]>,
        out_j0: &mut [f64],
        out_j2: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let ng = self.n_groups;
        let mesh_faces = mesh.faces();
        let vals_ro = &self.vals;
        let tau_slot = &self.tau_slot;
        let tau_table = &self.tau_table;
        let is_sp3 = mode == TransportMode::TransportSp3;
        let update_one = |f_idx: usize,
                          j0_slice: &mut [f64],
                          j2_slice: &mut [f64]|
         -> Result<(), NeutronicsError> {
            let f = &mesh_faces[f_idx];
            if f.area_cm2 == 0.0 {
                return Ok(());
            }
            let v_slice = &vals_ro[f_idx * ng..(f_idx + 1) * ng];
            let cf_i = &cell_fields[f.owner * ng..(f.owner + 1) * ng];
            let inv_area = 1.0 / f.area_cm2;
            match &f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let cf_j = &cell_fields[*neighbor * ng..(*neighbor + 1) * ng];
                    let ts = u32_to_usize(tau_slot[f_idx]) * ng;
                    let taus = &tau_table[ts..ts + ng];
                    if let Some(ag) = active_groups {
                        if is_sp3 {
                            for &g in ag {
                                let p0_i = cf_i[g].p0h;
                                let p2_i = cf_i[g].p2;
                                let p0_j = cf_j[g].p0h;
                                let p2_j = cf_j[g].p2;
                                let v = v_slice[g];
                                let [t0, t2] = taus[g];
                                let t0e = t0 + v[0];
                                let dh0 = v[1];
                                j0_slice[g] =
                                    ((t0e - dh0) * p0_i - (t0e + dh0) * p0_j) * inv_area;
                                let dh2 = v[2];
                                j2_slice[g] = ((t2 - dh2) * p2_i
                                    - (t2 + dh2) * p2_j
                                    - v[3] * (p0_i + p0_j))
                                    * inv_area;
                            }
                        } else {
                            for &g in ag {
                                let v = v_slice[g];
                                let t0e = taus[g][0] + v[0];
                                let dh0 = v[1];
                                j0_slice[g] = ((t0e - dh0) * cf_i[g].p0h
                                    - (t0e + dh0) * cf_j[g].p0h)
                                    * inv_area;
                                j2_slice[g] = 0.0;
                            }
                        }
                    } else if is_sp3 {
                        for g in 0..ng {
                            let p0_i = cf_i[g].p0h;
                            let p2_i = cf_i[g].p2;
                            let p0_j = cf_j[g].p0h;
                            let p2_j = cf_j[g].p2;
                            let v = v_slice[g];
                            let [t0, t2] = taus[g];
                            let t0e = t0 + v[0];
                            let dh0 = v[1];
                            j0_slice[g] =
                                ((t0e - dh0) * p0_i - (t0e + dh0) * p0_j) * inv_area;
                            let dh2 = v[2];
                            j2_slice[g] = ((t2 - dh2) * p2_i
                                - (t2 + dh2) * p2_j
                                - v[3] * (p0_i + p0_j))
                                * inv_area;
                        }
                    } else {
                        for g in 0..ng {
                            let v = v_slice[g];
                            let t0e = taus[g][0] + v[0];
                            let dh0 = v[1];
                            j0_slice[g] = ((t0e - dh0) * cf_i[g].p0h
                                - (t0e + dh0) * cf_j[g].p0h)
                                * inv_area;
                            j2_slice[g] = 0.0;
                        }
                    }
                }
                FaceKind::Boundary(bc) => {
                    let eval_bnd_g = |g: usize,
                                      j0_out: &mut f64,
                                      j2_out: &mut f64|
                     -> Result<(), NeutronicsError> {
                        let p0_i = cf_i[g].p0h;
                        let p2_i = cf_i[g].p2;
                        let v = v_slice[g];
                        let (jfvm0, jfvm2, _, _) = fvm_boundary_current_and_diag(
                            mode,
                            bc,
                            xs,
                            (g, f.owner),
                            f.d_owner_cm,
                            p0_i,
                            p2_i,
                        )?;
                        *j0_out = jfvm0 + v[1] * p0_i;
                        *j2_out = if is_sp3 {
                            jfvm2 + v[2] * p2_i + v[3] * p0_i
                        } else {
                            0.0
                        };
                        Ok(())
                    };
                    if let Some(ag) = active_groups {
                        for &g in ag {
                            eval_bnd_g(g, &mut j0_slice[g], &mut j2_slice[g])?;
                        }
                    } else {
                        for g in 0..ng {
                            eval_bnd_g(g, &mut j0_slice[g], &mut j2_slice[g])?;
                        }
                    }
                }
            }
            Ok(())
        };
        if self.n_faces >= 512 {
            out_j0
                .par_chunks_mut(DHAT_TILE * ng)
                .zip(out_j2.par_chunks_mut(DHAT_TILE * ng))
                .enumerate()
                .try_for_each(|(t_idx, (j0_t, j2_t))| {
                    let f_base = t_idx * DHAT_TILE;
                    let n_local = j0_t.len() / ng;
                    for lf in 0..n_local {
                        let s = lf * ng;
                        update_one(
                            f_base + lf,
                            &mut j0_t[s..s + ng],
                            &mut j2_t[s..s + ng],
                        )?;
                    }
                    Ok::<(), NeutronicsError>(())
                })?;
        } else {
            for (f_idx, (j0_s, j2_s)) in
                out_j0.chunks_mut(ng).zip(out_j2.chunks_mut(ng)).enumerate()
            {
                update_one(f_idx, j0_s, j2_s)?;
            }
        }
        Ok(())
    }

    /// Fast 1G-collapsed `face_j0_1g` refresh for the 1G CMFD accelerator: reads compact `32 B`
    /// `vals` + L2-resident `tau_table`, sums `j0` across `g = 0..ng` in registers, and writes one
    /// `f64` per face (`2 MB` vs `68 MB`, eliminating 33x multi-group traffic in `cmfd.assemble_matrix`).
    pub(super) fn refresh_nli_j0_only(
        &mut self,
        mode: TransportMode,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        phi: &[f64],
        p0h_cell: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = self.n_groups;
        let dof_g = match mode {
            TransportMode::TransportSp3 => 2 * nc,
            TransportMode::DiffusionP1 => nc,
        };
        let is_sp3 = mode == TransportMode::TransportSp3;
        let tile = 256_usize;
        p0h_cell
            .par_chunks_mut(tile * ng)
            .enumerate()
            .for_each(|(t_idx, p_tile)| {
                let c_base = t_idx * tile;
                let n_local = p_tile.len() / ng;
                for lc in 0..n_local {
                    let cell = c_base + lc;
                    let row = &mut p_tile[lc * ng..(lc + 1) * ng];
                    if is_sp3 {
                        for (g, out) in row.iter_mut().enumerate().take(ng) {
                            *out = phi[g * dof_g + 2 * cell];
                        }
                    } else {
                        for (g, out) in row.iter_mut().enumerate().take(ng) {
                            *out = phi[g * dof_g + cell];
                        }
                    }
                }
            });
        let mesh_faces = mesh.faces();
        let vals_ro = &self.vals;
        let tau_slot = &self.tau_slot;
        let tau_table = &self.tau_table;
        let p0h_ro: &[f64] = p0h_cell;
        let eval_j0_1g = |f_idx: usize| -> Result<f64, NeutronicsError> {
            let f = &mesh_faces[f_idx];
            if f.area_cm2 == 0.0 {
                return Ok(0.0);
            }
            let v_slice = &vals_ro[f_idx * ng..(f_idx + 1) * ng];
            let pi = &p0h_ro[f.owner * ng..(f.owner + 1) * ng];
            match &f.kind {
                FaceKind::Interior { neighbor, .. } => {
                    let pj = &p0h_ro[*neighbor * ng..(*neighbor + 1) * ng];
                    let ts = u32_to_usize(tau_slot[f_idx]) * ng;
                    let taus = &tau_table[ts..ts + ng];
                    let mut sum = 0.0_f64;
                    for g in 0..ng {
                        let v = v_slice[g];
                        let t0e = taus[g][0] + v[0];
                        let dh0 = v[1];
                        sum += (t0e - dh0) * pi[g] - (t0e + dh0) * pj[g];
                    }
                    Ok(sum / f.area_cm2)
                }
                FaceKind::Boundary(bc) => {
                    let mut sum = 0.0_f64;
                    for g in 0..ng {
                        let p0_i = pi[g];
                        let p2_i = if is_sp3 {
                            phi[g * dof_g + 2 * f.owner + 1]
                        } else {
                            0.0
                        };
                        let (jfvm0, _, _, _) = fvm_boundary_current_and_diag(
                            mode,
                            bc,
                            xs,
                            (g, f.owner),
                            f.d_owner_cm,
                            p0_i,
                            p2_i,
                        )?;
                        sum += jfvm0 + v_slice[g][1] * p0_i;
                    }
                    Ok(sum)
                }
            }
        };
        if self.n_faces >= 512 {
            self.face_j0_1g
                .par_chunks_mut(DHAT_TILE)
                .enumerate()
                .try_for_each(|(t_idx, dst_t)| {
                    let f_base = t_idx * DHAT_TILE;
                    for (lf, out) in dst_t.iter_mut().enumerate() {
                        *out = eval_j0_1g(f_base + lf)?;
                    }
                    Ok::<(), NeutronicsError>(())
                })?;
        } else {
            for (f_idx, out) in self.face_j0_1g.iter_mut().enumerate() {
                *out = eval_j0_1g(f_idx)?;
            }
        }
        Ok(())
    }
}

// - functions section                                                                - //

/// Evaluates FVM boundary net currents `(jfvm0, jfvm2)` and diagonal surface conductances
/// `(h00, h22)` `[1/cm]` for `Albedo` (Marshak Robin) or `DirichletZero` boundaries.
pub(super) fn fvm_boundary_current_and_diag(
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
) -> Result<(f64, f64, f64, f64), NeutronicsError> {
    let (group, cell) = cell_grp;
    let d0 = xs.d0(cell, group);
    let d2 = xs.d2(cell, group);
    match (mode, bc) {
        (
            TransportMode::TransportSp3,
            BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_),
        ) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h = marshak_surface_matrix_f64(alpha, d0, d2, d_own)?;
            Ok((
                h[0][0] * p0_i + h[0][1] * p2_i,
                h[1][0] * p0_i + h[1][1] * p2_i,
                h[0][0],
                h[1][1],
            ))
        }
        (
            TransportMode::DiffusionP1,
            BoundaryCond::Vacuum | BoundaryCond::Reflective | BoundaryCond::Albedo(_),
        ) => {
            let alpha = bc.marshak_albedo(group).ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "Albedo vec shorter than n_groups".to_string(),
                )
            })?;
            let h00 = marshak_p1_robin_f64(alpha, d0, d_own)?;
            Ok((h00 * p0_i, 0.0, h00, 0.0))
        }
        (TransportMode::TransportSp3, BoundaryCond::DirichletZero) => {
            let h00 = d0 / d_own;
            let h22 = d2 / d_own;
            Ok((h00 * p0_i, h22 * p2_i, h00, h22))
        }
        (TransportMode::DiffusionP1, BoundaryCond::DirichletZero) => {
            let h00 = d0 / d_own;
            Ok((h00 * p0_i, 0.0, h00, 0.0))
        }
        (_, BoundaryCond::MmsFlux(_)) => Err(NeutronicsError::InvalidInput(
            "TrigonalNemSolver does not accept BoundaryCond::MmsFlux".to_string(),
        )),
    }
}

/// Reassembles within-group nodal operator `dst` from the immutable `fvm_op` base plus `dhat`
/// equivalence corrections for `group`, refreshing `compact_dst` in place when `n_cells >= 2_048`.
pub(super) fn assemble_nem_group_from_fvm_into(
    fvm_op: &WithinGroupOperator,
    mesh: &dyn GeometryEngine,
    slots: &NemSparsitySlots,
    dhat: &DhatState,
    group: usize,
    dst: &mut WithinGroupOperator,
    compact_dst: &mut Option<CompactNemBsr>,
) -> Result<(), NeutronicsError> {
    let ng = dhat.n_groups;
    let faces = mesh.faces();
    match (fvm_op, dst) {
        (WithinGroupOperator::Sp3(fvm_bsr), WithinGroupOperator::Sp3(dst_bsr)) => {
            dst_bsr.blocks.copy_from_slice(&fvm_bsr.blocks);
            let blocks = &mut dst_bsr.blocks;
            for (f_idx, (f, slot)) in
                faces.iter().zip(slots.face_slots.iter()).enumerate()
            {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let v = dhat.vals[f_idx * ng + group];
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dt0 = v[0];
                        let dh0 = v[1];
                        let dh2 = v[2];
                        let dh20 = v[3];
                        blocks[*k_ii][0] += dt0 - dh0;
                        blocks[*k_ij][0] -= dt0 + dh0;
                        blocks[*k_jj][0] += dt0 + dh0;
                        blocks[*k_ji][0] -= dt0 - dh0;

                        blocks[*k_ii][3] -= 5.0 * dh2;
                        blocks[*k_ij][3] -= 5.0 * dh2;
                        blocks[*k_jj][3] += 5.0 * dh2;
                        blocks[*k_ji][3] += 5.0 * dh2;

                        blocks[*k_ii][2] -= 5.0 * dh20;
                        blocks[*k_ij][2] -= 5.0 * dh20;
                        blocks[*k_jj][2] += 5.0 * dh20;
                        blocks[*k_ji][2] += 5.0 * dh20;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        let area = f.area_cm2;
                        blocks[*k_ii][0] += area * v[1];
                        blocks[*k_ii][2] += 5.0 * area * v[3];
                        blocks[*k_ii][3] += 5.0 * area * v[2];
                    }
                }
            }
            if u32_to_usize(dst_bsr.n_cells) >= 2_048 {
                let updated = compact_dst
                    .as_mut()
                    .is_some_and(|c| c.update_values_from_bsr(dst_bsr));
                if !updated {
                    *compact_dst = CompactNemBsr::try_from_bsr(dst_bsr);
                }
            } else {
                *compact_dst = None;
            }
            Ok(())
        }
        (WithinGroupOperator::P1(fvm_csr), WithinGroupOperator::P1(dst_csr)) => {
            dst_csr.values.copy_from_slice(&fvm_csr.values);
            let values = &mut dst_csr.values;
            for (f_idx, (f, slot)) in
                faces.iter().zip(slots.face_slots.iter()).enumerate()
            {
                if f.area_cm2 == 0.0 {
                    continue;
                }
                let v = dhat.vals[f_idx * ng + group];
                match slot {
                    NemFaceSlots::Interior {
                        k_ii,
                        k_jj,
                        k_ij,
                        k_ji,
                    } => {
                        let dt0 = v[0];
                        let dh0 = v[1];
                        values[*k_ii] += dt0 - dh0;
                        values[*k_ij] -= dt0 + dh0;
                        values[*k_jj] += dt0 + dh0;
                        values[*k_ji] -= dt0 - dh0;
                    }
                    NemFaceSlots::Boundary { k_ii } => {
                        values[*k_ii] += f.area_cm2 * v[1];
                    }
                }
            }
            *compact_dst = None;
            Ok(())
        }
        _ => Err(NeutronicsError::InvalidInput(
            "mismatched FVM/NEM within-group operator mode".to_string(),
        )),
    }
}

// - structures section                                                               - //

/// Read-only per-update snapshot shared across parallel face tiles inside `perform_dhat_update`.
pub(super) struct CellNodalContext<'a> {
    pub(super) mode: TransportMode,
    pub(super) mesh: &'a dyn GeometryEngine,
    pub(super) xs: &'a MacroXsField,
    pub(super) topo: &'a NemMeshTopo,
    pub(super) scat_flat: &'a FlatScatter,
    pub(super) tl_order: TransverseLeakageOrder,
    pub(super) keff: f64,
    pub(super) sig_r: &'a [f64],
    pub(super) cell_has_fission: &'a [bool],
    pub(super) phi0_cell: &'a [f64],
    /// Precomputed cell-average total source `q0[cell * ng + g]` (identical across all faces of a cell).
    pub(super) q0_cell: &'a [f64],
    /// Cell-major `[cell * ng + g]` flux moments and leakages (48 B contiguous per cell-group).
    pub(super) cell_fields: &'a [CellNodalField],
    /// Face-major `[f_idx * ng + g]` snapshot of NLI currents from start of update.
    pub(super) face_j0: &'a [f64],
    pub(super) face_j2: &'a [f64],
    /// Deduplicated immutable `(tau0, tau2)` table per interior face.
    pub(super) tau_slot: &'a [u32],
    pub(super) tau_table: &'a [[f64; 2]],
    /// Cached flux-independent node data and L1-resident material XS tables (`SP3`; `None` = uncached).
    pub(super) statics: Option<&'a NemStaticsCache>,
    /// Canonical interior axial face index per cell (`empty` when disabled).
    pub(super) axial_canon_face: &'a [u32],
    /// Precomputed axial side cache `[cell * ng + g]` on `axial_canon_face[cell]` (`empty` when disabled).
    pub(super) axial_cache: &'a [super::dhat::AxialSideEntry],
}

// - functions section                                                                - //

/// Computes `(m1, m2)` Legendre moments of the cell fission source `nu_sig_f / k_eff * phi0`
/// for one `(cell, face_side)` using L1-resident material XS rows when cached.
#[inline]
pub(super) fn compute_side_fission_m12(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    side_m12: &[[f64; 2]],
) -> [f64; 2] {
    let nsf_slice = if let Some(sc) = ctx.statics {
        if !sc.has_fission(cell) {
            return [0.0, 0.0];
        }
        sc.nsf_row(cell)
    } else {
        if !ctx.cell_has_fission[cell] {
            return [0.0, 0.0];
        }
        ctx.xs.cell_nu_sig_f(cell)
    };
    let inv_k = 1.0 / ctx.keff;
    let mut f = [0.0_f64; 2];
    for (&nsf, m) in nsf_slice.iter().zip(side_m12.iter()) {
        let w = nsf * inv_k;
        f[0] += w * m[0];
        f[1] += w * m[1];
    }
    f
}

/// Computes `[q1, q2]` total source Legendre moments for a single `(cell, group)` from fission
/// moments and off-diagonal isotropic scattering.
#[inline]
pub(super) fn build_cell_source_m12(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    side_m12: &[[f64; 2]],
    side_fiss: [f64; 2],
) -> [f64; 2] {
    let ng = ctx.xs.n_groups;
    let chi_g = ctx.xs.chi(cell, group);
    let mut q0 = chi_g * side_fiss[0];
    let mut q1 = chi_g * side_fiss[1];
    // Off-diagonal isotropic scattering contribution into `group` (zeros already stripped at build).
    let (others, vals) = ctx.scat_flat.row(cell, group, ng);
    for (&o, &v) in others.iter().zip(vals) {
        let m = side_m12[u32_to_usize(o)];
        q0 += v * m[0];
        q1 += v * m[1];
    }
    [q0, q1]
}

/// Computes the flat transverse leakage `(l0, l2)` perpendicular to `side` for `(cell, group)`
/// by subtracting the directional face-pair current divergence from total cell leakage.
pub(super) fn cell_transverse_leakages_for_face(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    face_idx: usize,
    side: &FaceSideTopo,
) -> (f64, f64) {
    let ng = ctx.xs.n_groups;
    let cf = ctx.cell_fields[cell * ng + group];
    let tot0 = cf.tot0;
    let tot2 = cf.tot2;

    if let Some(opp_idx) = side.opp_face_idx {
        let faces = ctx.mesh.faces();
        let gf = face_idx * ng + group;
        let sgn_f = if faces[face_idx].owner == cell {
            1.0
        } else {
            -1.0
        };
        let j_f0 = sgn_f * ctx.face_j0[gf];
        let j_f2 = sgn_f * ctx.face_j2[gf];
        let g_opp = opp_idx * ng + group;
        let sgn_o = if faces[opp_idx].owner == cell {
            1.0
        } else {
            -1.0
        };
        let j_o0 = sgn_o * ctx.face_j0[g_opp];
        let j_o2 = sgn_o * ctx.face_j2[g_opp];
        let len = 2.0 * side.d_self;
        let l_dir0 = (j_f0 + j_o0) / len;
        let l_dir2 = (j_f2 + j_o2) / len;
        (tot0 - l_dir0, tot2 - l_dir2)
    } else if ctx.topo.has_axial_faces {
        // Lateral triangular face in 3D Hex-Z: reuse precomputed planar leakage `cf.lat0/2`
        // (`tot = ax + lat`, so `ax + 0.5 * lat = tot - 0.5 * lat`) without re-scanning cell faces.
        (tot0 - 0.5 * cf.lat0, tot2 - 0.5 * cf.lat2)
    } else {
        // Pure 2D triangular face: half of planar divergence plus optional Bz^2 term.
        let bz2 = ctx.mesh.axial_buckling_sq().unwrap_or(0.0);
        let (d0_g, d2_g) = if let Some(sc) = ctx.statics {
            (sc.d0_row(cell)[group], sc.d2_row(cell)[group])
        } else {
            (ctx.xs.d0(cell, group), ctx.xs.d2(cell, group))
        };
        let bz0 = d0_g * bz2 * cf.p0h;
        let bz2_term = d2_g * bz2 * cf.p2;
        let lat0 = tot0 - bz0;
        let lat2 = tot2 - bz2_term;
        (bz0 + 0.5 * lat0, bz2_term + 0.5 * lat2)
    }
}

/// Smooth fourth-order material-similarity weight `1 / (1 + (jump / 0.03)^4)` in `(0, 1]`
/// suppressing transverse-leakage stencil coupling across discontinuous XS interfaces.
pub(super) fn material_similarity_weight(
    xs: &MacroXsField,
    cell_i: usize,
    cell_j: usize,
    group: usize,
) -> f64 {
    let si = xs.state_of_cell(cell_i);
    let sj = xs.state_of_cell(cell_j);
    if si == sj {
        return 1.0;
    }
    let ng = xs.n_groups;
    let ii = si * ng + group;
    let jj = sj * ng + group;
    let d0 = xs.state_d0();
    let st = xs.state_sig_t();
    let nsf = xs.state_nu_sig_f();
    let rel_d0 = (d0[ii] - d0[jj]).abs() / d0[ii].max(d0[jj]).max(1.0e-30);
    let rel_st = (st[ii] - st[jj]).abs() / st[ii].max(st[jj]).max(1.0e-30);
    let max_nsf = nsf[ii].abs().max(nsf[jj].abs());
    let rel_nsf = if max_nsf > 1.0e-12 {
        (nsf[ii] - nsf[jj]).abs() / max_nsf
    } else {
        0.0
    };
    let jump = rel_d0.max(rel_st).max(rel_nsf);
    let x = jump / 0.03;
    1.0 / (1.0 + x * x * x * x)
}

/// Monotone C^inf contractive soft-saturation weight for transverse-leakage reconstruction:
/// `w(r) = (1 + (r/R)^4)^{-1/4}` guarantees `g(r) = r * w(r)` is strictly increasing with
/// `0 < g'(r) <= 1` everywhere (eliminating fold/hysteresis domino waves across steep fast-group
/// reflector gradients while staying `>= 0.999` on smooth core profiles and bounding step jumps
/// smoothly to `<= R`).
#[inline]
pub(super) fn tl_step_jump_weight(yi: f64, y_side: f64, d_opp: f64) -> f64 {
    let yi_abs = yi.abs();
    let d_side = (y_side - yi).abs();
    let ys_abs = y_side.abs();
    let r = if d_opp <= yi_abs {
        d_side.min(ys_abs) / yi_abs.max(1.0e-30)
    } else {
        (d_side / d_opp.max(1.0e-30)).min(ys_abs / yi_abs.max(1.0e-30))
    };
    let x = r * 0.25;
    let x2 = x * x;
    let x4 = x2 * x2;
    if x4 <= 1.0e-16 {
        return 1.0;
    }
    1.0 / (1.0 + x4).sqrt().sqrt()
}

// - structures section                                                               - //

/// Precomputed geometry coefficients for one-sided quadratic Legendre reconstruction (zero
/// divisions inside the group loop).
#[derive(Clone, Copy)]
pub(super) struct OneSidedQuadCoeffs {
    pub(super) inv_u1: f64,
    pub(super) u1: f64,
    pub(super) p1: f64,
    pub(super) u2: f64,
    pub(super) inv_det: f64,
    pub(super) valid_quad: bool,
    pub(super) dir: f64,
}

impl OneSidedQuadCoeffs {
    // constructors
    /// Precomputes Vandermonde coefficients for half-width ratios `(r1, r2)` and axis sign `dir`.
    #[inline]
    pub(super) fn new(r1: f64, r2: f64, dir: f64) -> Self {
        let u1 = 1.0 + r1;
        let p1 = u1 * (1.0 + 2.0 * r1);
        let a0 = 1.0 + 2.0 * r1;
        let b0 = a0 + 2.0 * r2;
        let u2 = a0 + r2;
        let p2 = 0.5 * (a0.powi(2) + a0 * b0 + b0.powi(2) - 1.0);
        let det = u1 * p2 - u2 * p1;
        let valid_quad = det.abs() > 1.0e-30;
        Self {
            inv_u1: 1.0 / u1,
            u1,
            p1,
            u2,
            inv_det: if valid_quad { 1.0 / det } else { 0.0 },
            valid_quad,
            dir,
        }
    }

    // functions
    /// Evaluates blended one-sided quadratic/linear Legendre moments `[yi, c1, c2]` weighted by `w12`.
    #[inline]
    pub(super) fn eval(&self, yi: f64, y1: f64, y2: f64, w12: f64) -> [f64; 3] {
        let dy1 = y1 - yi;
        let lin1 = self.dir * dy1 * self.inv_u1;
        if w12 <= 0.0 || !self.valid_quad {
            return [yi, lin1, 0.0];
        }
        let dy2 = y2 - yi;
        let c2 = (self.u1 * dy2 - self.u2 * dy1) * self.inv_det;
        let c1 = self.dir * (dy1 - self.p1 * c2) * self.inv_u1;
        [yi, w12 * c1 + (1.0 - w12) * lin1, w12 * c2]
    }
}

// - functions section                                                                - //

/// Fast path for [`material_similarity_weight`] returning `1.0` when both cells share a
/// deduplicated material ID or bit-identical `(d0, sig_t, nu_sig_f)`.
#[inline]
pub(super) fn cell_pair_mat_sim(
    ctx: &CellNodalContext<'_>,
    ci: usize,
    cj: usize,
    g: usize,
) -> f64 {
    if let Some(sc) = ctx.statics {
        if sc.same_mat(ci, cj) {
            return 1.0;
        }
        let d0i = sc.d0_row(ci)[g];
        let d0j = sc.d0_row(cj)[g];
        let sti = sc.sig_t_row(ci)[g];
        let stj = sc.sig_t_row(cj)[g];
        let nsfi = sc.nsf_row(ci)[g];
        let nsfj = sc.nsf_row(cj)[g];
        let rel_d0 = (d0i - d0j).abs() / d0i.max(d0j).max(1.0e-30);
        let rel_st = (sti - stj).abs() / sti.max(stj).max(1.0e-30);
        let max_nsf = nsfi.abs().max(nsfj.abs());
        let rel_nsf = if max_nsf > 1.0e-12 {
            (nsfi - nsfj).abs() / max_nsf
        } else {
            0.0
        };
        let x = rel_d0.max(rel_st).max(rel_nsf) / 0.03;
        return 1.0 / (1.0 + x * x * x * x);
    }
    if ctx.xs.state_of_cell(ci) == ctx.xs.state_of_cell(cj)
        || (ctx.scat_flat.cell_mat[ci] == ctx.scat_flat.cell_mat[cj]
            && ctx.xs.d0(ci, g).to_bits() == ctx.xs.d0(cj, g).to_bits()
            && ctx.xs.sig_t(ci, g).to_bits() == ctx.xs.sig_t(cj, g).to_bits()
            && ctx.xs.nu_sig_f(ci, g).to_bits() == ctx.xs.nu_sig_f(cj, g).to_bits())
    {
        1.0
    } else {
        material_similarity_weight(ctx.xs, ci, cj, g)
    }
}

/// Diffusion-coefficient-scaled neighbor transverse leakage `v_other * (d_i / d_other)`,
/// bit-exact pass-through when `d_i` and `d_other` match.
#[inline]
pub(super) fn scale_tl_val(v_other: f64, di: f64, do_val: f64) -> f64 {
    if di.to_bits() == do_val.to_bits() {
        v_other
    } else {
        v_other * (di / do_val.max(1.0e-30))
    }
}

/// Loop-interchanged quadratic transverse-leakage reconstruction for BOTH `l0` and `l2` across
/// ALL groups `0..ng` in a single pass (zero `&dyn Fn` calls, hoisted topology/reciprocals,
/// L1-resident material XS tables, shared `mat_sim` across `l0` and `l2`).
#[allow(
    clippy::too_many_lines,
    reason = "loop-interchanged L0+L2 quadratic transverse-leakage reconstruction hoisting topology and reciprocals"
)]
pub(super) fn reconstruct_tl_l0_l2_all_groups(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    side: &FaceSideTopo,
    groups: Option<&[usize]>,
    l0_out: &mut [[f64; 3]],
    l2_out: &mut [[f64; 3]],
) {
    let ng = ctx.xs.n_groups;
    let is_sp3 = ctx.mode == TransportMode::TransportSp3;
    let cf_i = &ctx.cell_fields[cell * ng..(cell + 1) * ng];
    let d0_of = |c: usize| -> &[f64] {
        ctx.statics
            .map_or_else(|| ctx.xs.cell_d0(c), |sc| sc.d0_row(c))
    };
    let d2_of = |c: usize| -> &[f64] {
        ctx.statics
            .map_or_else(|| ctx.xs.cell_d2(c), |sc| sc.d2_row(c))
    };
    let d0_i = d0_of(cell);
    let d2_i = d2_of(cell);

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
            let cf_l = &ctx.cell_fields[lc * ng..(lc + 1) * ng];
            let cf_r = &ctx.cell_fields[r_cell * ng..(r_cell + 1) * ng];
            let d0_l = d0_of(lc);
            let d0_r = d0_of(r_cell);
            let d2_l = d2_of(lc);
            let d2_r = d2_of(r_cell);
            let same_l = ctx.statics.is_some_and(|sc| sc.same_mat(cell, lc));
            let same_r = ctx.statics.is_some_and(|sc| sc.same_mat(cell, r_cell));
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_sum = 1.0 / (1.0 + rl + rr);
            let c1_scale = 1.0 + 2.0 * rr;
            let lo_q = side
                .back2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rl, r2, -1.0)));
            let ro_q = side
                .fwd2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rr, r2, 1.0)));

            let mut eval_g = |g: usize| {
                let ms_l = if same_l {
                    1.0
                } else {
                    cell_pair_mat_sim(ctx, cell, lc, g)
                };
                let ms_r = if same_r {
                    1.0
                } else {
                    cell_pair_mat_sim(ctx, cell, r_cell, g)
                };
                let ms_l2 = lo_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, lc, c2, g));
                let ms_r2 =
                    ro_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, r_cell, c2, g));

                // L0
                let yi0 = cf_i[g].lat0;
                let di0 = d0_i[g].max(1.0e-30);
                let yl0 = if same_l {
                    cf_l[g].lat0
                } else {
                    scale_tl_val(cf_l[g].lat0, di0, d0_l[g])
                };
                let yr0 = if same_r {
                    cf_r[g].lat0
                } else {
                    scale_tl_val(cf_r[g].lat0, di0, d0_r[g])
                };
                let wl0 = ms_l * tl_step_jump_weight(yi0, yl0, (yr0 - yi0).abs());
                let wr0 = ms_r * tl_step_jump_weight(yi0, yr0, (yl0 - yi0).abs());
                let wc0 = wl0 * wr0;
                let wlo0 = wl0 * (1.0 - wr0);
                let wro0 = (1.0 - wl0) * wr0;
                let mut m1 = 0.0_f64;
                let mut m2 = 0.0_f64;
                if wc0 > 0.0 {
                    let c2_c =
                        f64::midpoint((yl0 - yi0) * inv_1pl, (yr0 - yi0) * inv_1pr)
                            * inv_sum;
                    let c1_c = (yr0 - yi0) * inv_1pr - c1_scale * c2_c;
                    m1 += wc0 * c1_c;
                    m2 += wc0 * c2_c;
                }
                if wlo0 > 0.0 {
                    let m_lo = if let Some((c2, qc)) = lo_q {
                        let y2 = scale_tl_val(
                            ctx.cell_fields[c2 * ng + g].lat0,
                            di0,
                            d0_of(c2)[g],
                        );
                        let w12 = ms_l2 * tl_step_jump_weight(yl0, y2, (yl0 - yi0).abs());
                        qc.eval(yi0, yl0, y2, w12)
                    } else {
                        [yi0, -(yl0 - yi0) * inv_1pl, 0.0]
                    };
                    m1 += wlo0 * m_lo[1];
                    m2 += wlo0 * m_lo[2];
                }
                if wro0 > 0.0 {
                    let m_ro = if let Some((c2, qc)) = ro_q {
                        let y2 = scale_tl_val(
                            ctx.cell_fields[c2 * ng + g].lat0,
                            di0,
                            d0_of(c2)[g],
                        );
                        let w12 = ms_r2 * tl_step_jump_weight(yr0, y2, (yr0 - yi0).abs());
                        qc.eval(yi0, yr0, y2, w12)
                    } else {
                        [yi0, (yr0 - yi0) * inv_1pr, 0.0]
                    };
                    m1 += wro0 * m_ro[1];
                    m2 += wro0 * m_ro[2];
                }
                l0_out[g] = [yi0, m1, m2];

                // L2
                if is_sp3 {
                    let yi2 = cf_i[g].lat2;
                    let di2 = d2_i[g].max(1.0e-30);
                    let yl2 = if same_l {
                        cf_l[g].lat2
                    } else {
                        scale_tl_val(cf_l[g].lat2, di2, d2_l[g])
                    };
                    let yr2 = if same_r {
                        cf_r[g].lat2
                    } else {
                        scale_tl_val(cf_r[g].lat2, di2, d2_r[g])
                    };
                    let wl2 = ms_l * tl_step_jump_weight(yi2, yl2, (yr2 - yi2).abs());
                    let wr2 = ms_r * tl_step_jump_weight(yi2, yr2, (yl2 - yi2).abs());
                    let wc2 = wl2 * wr2;
                    let wlo2 = wl2 * (1.0 - wr2);
                    let wro2 = (1.0 - wl2) * wr2;
                    let mut n1 = 0.0_f64;
                    let mut n2 = 0.0_f64;
                    if wc2 > 0.0 {
                        let c2_c =
                            f64::midpoint((yl2 - yi2) * inv_1pl, (yr2 - yi2) * inv_1pr)
                                * inv_sum;
                        let c1_c = (yr2 - yi2) * inv_1pr - c1_scale * c2_c;
                        n1 += wc2 * c1_c;
                        n2 += wc2 * c2_c;
                    }
                    if wlo2 > 0.0 {
                        let m_lo = if let Some((c2, qc)) = lo_q {
                            let y2 = scale_tl_val(
                                ctx.cell_fields[c2 * ng + g].lat2,
                                di2,
                                d2_of(c2)[g],
                            );
                            let w12 =
                                ms_l2 * tl_step_jump_weight(yl2, y2, (yl2 - yi2).abs());
                            qc.eval(yi2, yl2, y2, w12)
                        } else {
                            [yi2, -(yl2 - yi2) * inv_1pl, 0.0]
                        };
                        n1 += wlo2 * m_lo[1];
                        n2 += wlo2 * m_lo[2];
                    }
                    if wro2 > 0.0 {
                        let m_ro = if let Some((c2, qc)) = ro_q {
                            let y2 = scale_tl_val(
                                ctx.cell_fields[c2 * ng + g].lat2,
                                di2,
                                d2_of(c2)[g],
                            );
                            let w12 =
                                ms_r2 * tl_step_jump_weight(yr2, y2, (yr2 - yi2).abs());
                            qc.eval(yi2, yr2, y2, w12)
                        } else {
                            [yi2, (yr2 - yi2) * inv_1pr, 0.0]
                        };
                        n1 += wro2 * m_ro[1];
                        n2 += wro2 * m_ro[2];
                    }
                    l2_out[g] = [yi2, n1, n2];
                } else {
                    l2_out[g] = [0.0; 3];
                }
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
            }
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let cf_r = &ctx.cell_fields[r_cell * ng..(r_cell + 1) * ng];
            let d0_r = d0_of(r_cell);
            let d2_r = d2_of(r_cell);
            let inv_1pr = 1.0 / (1.0 + rr);
            let inv_dir = 1.0 / (2.0 + 2.0 * rr);
            let inv_ref = 1.0 / ((1.0 + rr) * (4.0 + 2.0 * rr));
            let ro_q = side
                .fwd2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rr, r2, 1.0)));

            let mut eval_g = |g: usize| {
                let ms_r = cell_pair_mat_sim(ctx, cell, r_cell, g);
                let ms_r2 =
                    ro_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, r_cell, c2, g));
                let eval_bnd =
                    |yi: f64, di: f64, vr: f64, dr: f64, is_l2: bool| -> [f64; 3] {
                        let yr = scale_tl_val(vr, di, dr);
                        let wr = ms_r * tl_step_jump_weight(yi, yr, 0.0);
                        if wr <= 0.0 {
                            return [yi, 0.0, 0.0];
                        }
                        let m_b = match kind {
                            BoundarySupport::DirichletZero => {
                                let c2 = ((yr - yi) * inv_1pr - yi) * inv_dir;
                                [yi, yi + c2, c2]
                            }
                            BoundarySupport::Reflective => {
                                let c2 = (yr - yi) * inv_ref;
                                [yi, 3.0 * c2, c2]
                            }
                            BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                                if let Some((c2, qc)) = ro_q {
                                    let (v2, d2v) = if is_l2 {
                                        (ctx.cell_fields[c2 * ng + g].lat2, d2_of(c2)[g])
                                    } else {
                                        (ctx.cell_fields[c2 * ng + g].lat0, d0_of(c2)[g])
                                    };
                                    let y2 = scale_tl_val(v2, di, d2v);
                                    let w12 = ms_r2
                                        * tl_step_jump_weight(yr, y2, (yr - yi).abs());
                                    qc.eval(yi, yr, y2, w12)
                                } else {
                                    [yi, (yr - yi) * inv_1pr, 0.0]
                                }
                            }
                        };
                        [yi, wr * m_b[1], wr * m_b[2]]
                    };
                l0_out[g] = eval_bnd(
                    cf_i[g].lat0,
                    d0_i[g].max(1.0e-30),
                    cf_r[g].lat0,
                    d0_r[g],
                    false,
                );
                l2_out[g] = if is_sp3 {
                    eval_bnd(
                        cf_i[g].lat2,
                        d2_i[g].max(1.0e-30),
                        cf_r[g].lat2,
                        d2_r[g],
                        true,
                    )
                } else {
                    [0.0; 3]
                };
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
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
            let lc = *l_cell;
            let rl = *rl;
            let cf_l = &ctx.cell_fields[lc * ng..(lc + 1) * ng];
            let d0_l = d0_of(lc);
            let d2_l = d2_of(lc);
            let inv_1pl = 1.0 / (1.0 + rl);
            let inv_dir = 1.0 / (2.0 + 2.0 * rl);
            let inv_ref = 1.0 / ((1.0 + rl) * (4.0 + 2.0 * rl));
            let lo_q = side
                .back2_cell
                .map(|(c2, r2)| (c2, OneSidedQuadCoeffs::new(rl, r2, -1.0)));

            let mut eval_g = |g: usize| {
                let ms_l = cell_pair_mat_sim(ctx, cell, lc, g);
                let ms_l2 = lo_q.map_or(0.0, |(c2, _)| cell_pair_mat_sim(ctx, lc, c2, g));
                let eval_bnd =
                    |yi: f64, di: f64, vl: f64, dl: f64, is_l2: bool| -> [f64; 3] {
                        let yl = scale_tl_val(vl, di, dl);
                        let wl = ms_l * tl_step_jump_weight(yi, yl, 0.0);
                        if wl <= 0.0 {
                            return [yi, 0.0, 0.0];
                        }
                        let m_b = match b_kind {
                            BoundarySupport::DirichletZero => {
                                let c2 = ((yl - yi) * inv_1pl - yi) * inv_dir;
                                [yi, -(yi + c2), c2]
                            }
                            BoundarySupport::Reflective => {
                                let c2 = (yl - yi) * inv_ref;
                                [yi, -3.0 * c2, c2]
                            }
                            BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                                if let Some((c2, qc)) = lo_q {
                                    let (v2, d2v) = if is_l2 {
                                        (ctx.cell_fields[c2 * ng + g].lat2, d2_of(c2)[g])
                                    } else {
                                        (ctx.cell_fields[c2 * ng + g].lat0, d0_of(c2)[g])
                                    };
                                    let y2 = scale_tl_val(v2, di, d2v);
                                    let w12 = ms_l2
                                        * tl_step_jump_weight(yl, y2, (yl - yi).abs());
                                    qc.eval(yi, yl, y2, w12)
                                } else {
                                    [yi, -(yl - yi) * inv_1pl, 0.0]
                                }
                            }
                        };
                        [yi, wl * m_b[1], wl * m_b[2]]
                    };
                l0_out[g] = eval_bnd(
                    cf_i[g].lat0,
                    d0_i[g].max(1.0e-30),
                    cf_l[g].lat0,
                    d0_l[g],
                    false,
                );
                l2_out[g] = if is_sp3 {
                    eval_bnd(
                        cf_i[g].lat2,
                        d2_i[g].max(1.0e-30),
                        cf_l[g].lat2,
                        d2_l[g],
                        true,
                    )
                } else {
                    [0.0; 3]
                };
            };
            if let Some(ag) = groups {
                for &g in ag {
                    eval_g(g);
                }
            } else {
                for g in 0..ng {
                    eval_g(g);
                }
            }
        }
        _ => {
            if let Some(ag) = groups {
                for &g in ag {
                    l0_out[g] = [cf_i[g].lat0, 0.0, 0.0];
                    l2_out[g] = if is_sp3 {
                        [cf_i[g].lat2, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    };
                }
            } else {
                for g in 0..ng {
                    l0_out[g] = [cf_i[g].lat0, 0.0, 0.0];
                    l2_out[g] = if is_sp3 {
                        [cf_i[g].lat2, 0.0, 0.0]
                    } else {
                        [0.0; 3]
                    };
                }
            }
        }
    }
}

/// Scalar fallback reconstructing quadratic transverse-leakage moments `[l0, l1, l2]` for one
/// `(cell, group, side)` with material-similarity and monotone step-jump blending.
#[allow(
    clippy::too_many_lines,
    reason = "transverse-leakage Legendre moment reconstruction with equal-material fast paths and WENO step damping"
)]
pub(super) fn reconstruct_tl_moments(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    side: &FaceSideTopo,
    use_d2: bool,
    val_fn: &dyn Fn(usize) -> f64,
) -> [f64; 3] {
    let d_of = |c: usize| -> f64 {
        if use_d2 {
            ctx.xs.d2(c, group)
        } else {
            ctx.xs.d0(c, group)
        }
    };
    let yi = val_fn(cell);
    let di = d_of(cell).max(1.0e-30);
    let cell_mats = &ctx.scat_flat.cell_mat;
    let mat_sim = |ci: usize, cj: usize| -> f64 {
        if ctx.xs.state_of_cell(ci) == ctx.xs.state_of_cell(cj)
            || (cell_mats[ci] == cell_mats[cj]
                && ctx.xs.d0(ci, group).to_bits() == ctx.xs.d0(cj, group).to_bits()
                && ctx.xs.sig_t(ci, group).to_bits() == ctx.xs.sig_t(cj, group).to_bits()
                && ctx.xs.nu_sig_f(ci, group).to_bits()
                    == ctx.xs.nu_sig_f(cj, group).to_bits())
        {
            1.0
        } else {
            material_similarity_weight(ctx.xs, ci, cj, group)
        }
    };
    let scaled_val = |other: usize| -> f64 {
        let do_val = d_of(other).max(1.0e-30);
        if di.to_bits() == do_val.to_bits() {
            val_fn(other)
        } else {
            val_fn(other) * (di / do_val)
        }
    };
    let one_sided_smooth =
        |c1: usize, r1: f64, c2_opt: Option<(usize, f64)>, dir: f64| -> [f64; 3] {
            let y1 = scaled_val(c1);
            let lin = [yi, dir * (y1 - yi) / (1.0 + r1), 0.0];
            if let Some((c2, r2)) = c2_opt {
                let y2 = scaled_val(c2);
                let w12 = mat_sim(c1, c2) * tl_step_jump_weight(y1, y2, (y1 - yi).abs());
                if w12 <= 0.0 {
                    lin
                } else {
                    let quad = one_sided_quadratic_moments(yi, y1, r1, y2, r2, dir);
                    [yi, w12 * quad[1] + (1.0 - w12) * lin[1], w12 * quad[2]]
                }
            } else {
                lin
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
            let yl = scaled_val(*l_cell);
            let yr = scaled_val(r_cell);
            let wl =
                mat_sim(cell, *l_cell) * tl_step_jump_weight(yi, yl, (yr - yi).abs());
            let wr = mat_sim(cell, r_cell) * tl_step_jump_weight(yi, yr, (yl - yi).abs());
            let wc = wl * wr;
            let wlo = wl * (1.0 - wr);
            let wro = (1.0 - wl) * wr;
            let wflat = (1.0 - wl) * (1.0 - wr);
            let mut m0 = wflat * yi;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            if wc > 0.0 {
                let c2_c = f64::midpoint((yl - yi) / (1.0 + rl), (yr - yi) / (1.0 + rr))
                    / (1.0 + rl + rr);
                let c1_c = (yr - yi) / (1.0 + rr) - (1.0 + 2.0 * rr) * c2_c;
                m0 += wc * yi;
                m1 += wc * c1_c;
                m2 += wc * c2_c;
            }
            if wlo > 0.0 {
                let m_lo = one_sided_smooth(*l_cell, *rl, side.back2_cell, -1.0);
                m0 += wlo * m_lo[0];
                m1 += wlo * m_lo[1];
                m2 += wlo * m_lo[2];
            }
            if wro > 0.0 {
                let m_ro = one_sided_smooth(r_cell, rr, side.fwd2_cell, 1.0);
                m0 += wro * m_ro[0];
                m1 += wro * m_ro[1];
                m2 += wro * m_ro[2];
            }
            [m0, m1, m2]
        }
        (BackSupport::CollinearBoundary { kind }, Some((r_cell, rr)), _) => {
            let yr = scaled_val(r_cell);
            let wr = mat_sim(cell, r_cell) * tl_step_jump_weight(yi, yr, 0.0);
            if wr <= 0.0 {
                return [yi, 0.0, 0.0];
            }
            let m_b = match kind {
                BoundarySupport::DirichletZero => {
                    let c2 = ((yr - yi) / (1.0 + rr) - yi) / (2.0 + 2.0 * rr);
                    [yi, yi + c2, c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yr - yi) / ((1.0 + rr) * (4.0 + 2.0 * rr));
                    [yi, 3.0 * c2, c2]
                }
                BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                    one_sided_smooth(r_cell, rr, side.fwd2_cell, 1.0)
                }
            };
            [yi, wr * m_b[1], wr * m_b[2]]
        }
        (
            BackSupport::CollinearInterior {
                cell: l_cell,
                ratio: rl,
            },
            None,
            Some(b_kind),
        ) => {
            let yl = scaled_val(*l_cell);
            let wl = mat_sim(cell, *l_cell) * tl_step_jump_weight(yi, yl, 0.0);
            if wl <= 0.0 {
                return [yi, 0.0, 0.0];
            }
            let m_b = match b_kind {
                BoundarySupport::DirichletZero => {
                    let c2 = ((yl - yi) / (1.0 + rl) - yi) / (2.0 + 2.0 * rl);
                    [yi, -(yi + c2), c2]
                }
                BoundarySupport::Reflective => {
                    let c2 = (yl - yi) / ((1.0 + rl) * (4.0 + 2.0 * rl));
                    [yi, -3.0 * c2, c2]
                }
                BoundarySupport::General | BoundarySupport::Albedo { .. } => {
                    one_sided_smooth(*l_cell, *rl, side.back2_cell, -1.0)
                }
            };
            [yi, wl * m_b[1], wl * m_b[2]]
        }
        _ => [yi, 0.0, 0.0],
    }
}
