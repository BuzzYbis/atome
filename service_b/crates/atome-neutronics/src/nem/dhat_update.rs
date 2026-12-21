// SPDX-License-Identifier: MIT

//! Parallel tiled `D_hat` face equivalence updates, leakage extraction, and M-matrix conditioning.

use atome_data::MacroXsField;
use atome_kernel::cast::u32_to_usize;
use atome_kernel::coupling::consistent_face_coupling_f64;
use atome_mesh::{BoundaryCond, FaceDescriptor, FaceKind, GeometryEngine};
use rayon::prelude::*;

use super::dhat::{
    CellNodalContext, CellNodalField, DHAT_TILE, DhatScratch, DhatState, FaceDampMeta,
    NemStaticsCache, adaptive_face_omega, build_cell_source_m12,
    cell_transverse_leakages_for_face, compute_side_fission_m12,
    fvm_boundary_current_and_diag, reconstruct_tl_l0_l2_all_groups,
    reconstruct_tl_moments,
};
use super::operator::FlatScatter;
use super::topo::{
    FaceSideTopo, NemMeshTopo, reconstruct_legendre_moments_m12_all_groups,
};
use super::two_node::{
    NemNode1d, TwoNodeSp3Current, boundary_from_v, node_v_add_tl_flat,
    node_v_add_tl_quad, node_v_base_from_statics, node_v_flat_from_statics,
    node_v_quad_from_statics, solve_boundary_p1_current, solve_boundary_sp3_current,
    solve_two_node_p1_current, solve_two_node_sp3_current, two_node_from_pair_inv,
};
use super::{NodalAxisMode, TransverseLeakageOrder, TrigonalNemConfig};
use crate::NeutronicsError;
use crate::sp3::TransportMode;

// - functions section                                                                - //

/// Builds a single 1D nodal input [`NemNode1d`] for `cell` and `group` on `side`, negating odd
/// Legendre moments (`q1`, `l1`) when `is_neighbor = true` to align with the owner's `+u` axis.
#[allow(
    clippy::too_many_arguments,
    reason = "builds 1D nodal input for owner (aligned with +u) or neighbor (negating odd P1 moments)"
)]
pub(super) fn build_node_1d(
    ctx: &CellNodalContext<'_>,
    cell: usize,
    group: usize,
    face_idx: usize,
    side: &FaceSideTopo,
    side_m12: &[[f64; 2]],
    side_fiss: [f64; 2],
    is_neighbor: bool,
) -> NemNode1d {
    let ng = ctx.xs.n_groups;
    let idx = cell * ng + group;
    let cf = ctx.cell_fields[idx];
    let sig_r = ctx.sig_r[idx];
    let q12 = build_cell_source_m12(ctx, cell, group, side_m12, side_fiss);
    let mut q0_moments = [ctx.q0_cell[idx], q12[0], q12[1]];

    let (mut l0_moments, mut l2_moments) = match ctx.tl_order {
        TransverseLeakageOrder::Flat => {
            let (l0, l2) =
                cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
            ([l0, 0.0, 0.0], [l2, 0.0, 0.0])
        }
        TransverseLeakageOrder::Quadratic => {
            if side.is_axial {
                let m0 = reconstruct_tl_moments(ctx, cell, group, side, false, &|c| {
                    ctx.cell_fields[c * ng + group].lat0
                });
                let m2 = if ctx.mode == TransportMode::TransportSp3 {
                    reconstruct_tl_moments(ctx, cell, group, side, true, &|c| {
                        ctx.cell_fields[c * ng + group].lat2
                    })
                } else {
                    [0.0; 3]
                };
                (m0, m2)
            } else {
                let (l0, l2) =
                    cell_transverse_leakages_for_face(ctx, cell, group, face_idx, side);
                ([l0, 0.0, 0.0], [l2, 0.0, 0.0])
            }
        }
    };
    if is_neighbor {
        q0_moments[1] = -q0_moments[1];
        l0_moments[1] = -l0_moments[1];
        l2_moments[1] = -l2_moments[1];
    }

    NemNode1d {
        d_cm: side.d_self,
        d0: ctx.xs.d0(cell, group),
        d2: ctx.xs.d2(cell, group),
        sig_r,
        sig_t2: ctx.xs.sig_t2(cell, group),
        phi0_hat: cf.p0h,
        phi2: cf.p2,
        q0_moments,
        l0_moments,
        l2_moments,
    }
}

/// Computes the M-matrix-safe pCMFD/C31 interior face targets `(dt0, dh0, dh2, dh20)`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "computes M-matrix-safe interior face coupling targets with conditioning cap"
)]
pub(super) fn interior_dhat_targets(
    area: f64,
    t0: f64,
    t2: f64,
    phi_ij: (f64, f64, f64, f64),
    j0: f64,
    j2: f64,
    r_max: f64,
    t0_cap: f64,
) -> (f64, f64, f64, f64) {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let s0 = p0_i + p0_j;
    let d0 = p0_i - p0_j;
    let aj0 = area * j0;

    let inv_s0 = if s0.abs() > 1.0e-30 { 1.0 / s0 } else { 0.0 };

    // Pole-free C31 / pCMFD coupling: always preserves M-matrix signs (tau_eff +- dh0 >= 0) with
    // C^0 continuity across |raw| = t0 and bounded conditioning (tau_eff <= t0_cap).
    let (dt0_tgt, dh0_tgt) = if p0_i > 1.0e-30 && p0_j > 1.0e-30 {
        let raw = (t0 * d0 - aj0) * inv_s0;
        let (t_c, dh_c) = consistent_face_coupling_f64(t0, raw, aj0, p0_i, p0_j);
        if t_c <= t0_cap {
            (t_c - t0, dh_c)
        } else {
            let scale = t0_cap / t_c;
            (t0_cap - t0, dh_c * scale)
        }
    } else if p0_i > 1.0e-30 && aj0 >= 0.0 {
        let t_c = (0.5 * (aj0 / p0_i)).clamp(0.0, t0_cap);
        (t_c - t0, -t_c)
    } else if p0_j > 1.0e-30 && aj0 <= 0.0 {
        let t_c = (0.5 * (-aj0 / p0_j)).clamp(0.0, t0_cap);
        (t_c - t0, t_c)
    } else {
        // Unrepresentable uphill current from a non-positive SP3 nodal moment: stay M-matrix FVM.
        (0.0, 0.0)
    };

    let s2 = p2_i + p2_j;
    let d2 = p2_i - p2_j;
    let diff2 = t2 * d2 - area * j2;
    let lim2 = r_max * t2;
    let reg2 = (0.05 * s0) * (0.05 * s0) + 1.0e-60;
    let dh2_tgt = ((s2 * diff2) / (s2 * s2 + reg2)).clamp(-lim2, lim2);
    let dh20_cap = (4.0 * t0).max(2.0 * (t0 + dt0_tgt));
    let dh20_tgt = if inv_s0 == 0.0 {
        0.0
    } else {
        ((diff2 - dh2_tgt * s2) * inv_s0).clamp(-dh20_cap, dh20_cap)
    };
    (dt0_tgt, dh0_tgt, dh2_tgt, dh20_tgt)
}

/// Applies an adaptive damped, M-matrix-guarded `D_hat` update in place on one interior
/// face-group, returning `(err0, err2, |area * j0|)` measured against realizable target currents.
#[allow(
    clippy::too_many_arguments,
    reason = "computes and applies M-matrix-safe pCMFD/C31 damped D_hat update in place for one interior face group"
)]
pub(super) fn update_interior_face_dhat_inplace(
    area: f64,
    tau: [f64; 2],
    phi_ij: (f64, f64, f64, f64),
    j_nem: TwoNodeSp3Current,
    val: &mut [f64; 4],
    meta: &mut FaceDampMeta,
    omega: f64,
    r_max: f64,
) -> (f64, f64, f64) {
    let (p0_i, p0_j, p2_i, p2_j) = phi_ij;
    let [t0, t2] = tau;
    let [dt0_old, dh0_old, dh2_old, dh20_old] = *val;
    let t0_cur = t0 + dt0_old;

    let j0_nli = (t0_cur - dh0_old) * p0_i - (t0_cur + dh0_old) * p0_j;
    let j2_nli = (t2 - dh2_old) * p2_i - (t2 + dh2_old) * p2_j - dh20_old * (p0_i + p0_j);
    // Keep early unconverged sweeps tightly conditioned (11 * t0), then relax to 25 * t0 once
    // global damping has settled so optically thick downhill thermal absorber interfaces (e.g.
    // real JEFF-3.3 B4C groups 24..32) reproduce exact two-node currents without degrading IC(0)
    // / BiCGSTAB conditioning on spurious uphill zero-flux 1D TL overshoots.
    let t0_cap = if omega >= 0.99 { 25.0 * t0 } else { 11.0 * t0 };
    let (dt0_tgt, dh0_tgt, dh2_tgt, dh20_tgt) =
        interior_dhat_targets(area, t0, t2, phi_ij, j_nem.j0, j_nem.j2, r_max, t0_cap);

    // Measure the NLI fixed-point residual against the M-matrix-realizable target currents.
    // On every unclamped face (>99.95% of faces, including all active core faces) j0_tgt == aj0
    // and j2_tgt == aj2 to machine precision; on faces capped by M-matrix conditioning (e.g.
    // uphill 1D TL overshoot out of a ~1e-13 black-absorber thermal cell) this prevents an
    // unachievable residual floor from deadlocking an already converged fixed point.
    let t0_tgt = t0 + dt0_tgt;
    let j0_tgt = (t0_tgt - dh0_tgt) * p0_i - (t0_tgt + dh0_tgt) * p0_j;
    let j2_tgt = (t2 - dh2_tgt) * p2_i - (t2 + dh2_tgt) * p2_j - dh20_tgt * (p0_i + p0_j);
    let err0 = (j0_tgt - j0_nli).abs();
    let err2 = (j2_tgt - j2_nli).abs();

    let delta0 = (dh0_tgt - dh0_old) + (dt0_tgt - dt0_old);
    let mut eff_w = adaptive_face_omega(meta, omega, delta0);
    let mut dt0_new = (1.0 - eff_w) * dt0_old + eff_w * dt0_tgt;
    let mut dh0_new = (1.0 - eff_w) * dh0_old + eff_w * dh0_tgt;
    if eff_w > 1.0 {
        let t_eff = t0 + dt0_new;
        if !(t_eff >= dh0_new.abs() && t_eff <= t0_cap) {
            eff_w = 1.0;
            meta.omega_f = 1.0;
            dt0_new = dt0_tgt;
            dh0_new = dh0_tgt;
        }
    }
    let eff_w2 = eff_w.min(1.35);
    let dh20_cap = (4.0 * t0).max(2.0 * (t0 + dt0_new));
    *val = [
        dt0_new,
        dh0_new,
        ((1.0 - eff_w2) * dh2_old + eff_w2 * dh2_tgt).clamp(-r_max * t2, r_max * t2),
        ((1.0 - eff_w2) * dh20_old + eff_w2 * dh20_tgt).clamp(-dh20_cap, dh20_cap),
    ];
    (err0, err2, (area * j_nem.j0).abs())
}

/// Computes M-matrix-safe boundary targets `(tgt0, tgt2, tgt20, j0_phys)`.
#[allow(
    clippy::too_many_arguments,
    reason = "computes M-matrix-safe boundary nodal targets shared by Pass 4 and inner TL refinement"
)]
pub(super) fn boundary_dhat_targets(
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
    j0: f64,
    j2: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), NeutronicsError> {
    let (jfvm0, jfvm2, h00, h22) =
        fvm_boundary_current_and_diag(mode, bc, xs, cell_grp, d_own, p0_i, p2_i)?;
    // Physical non-reentrant boundary condition: a vacuum/albedo boundary (`h00 > 0`) cannot
    // inject neutrons into a positive-flux cell (`j0 >= 0`), filtering spurious negative currents
    // from 1D transverse-leakage mismatches in outer reflector corners.
    let j0_phys = if h00 > 1.0e-30 && p0_i > 0.0 && j0 < 0.0 {
        0.0
    } else {
        j0
    };
    let (group, cell) = cell_grp;
    let scale0 = (xs.d0(cell, group) / d_own).max(h00).max(1.0e-6);
    let scale2 = (xs.d2(cell, group) / d_own).max(h22).max(1.0e-6);
    let upper0 = 200.0 * scale0;
    let upper2 = 200.0 * scale2;
    let lower0 = if h00 <= 1.0e-30 { 0.0 } else { -h00 };
    let lower2 = if h22 <= 1.0e-30 { 0.0 } else { -h22 };

    let dj0 = j0_phys - jfvm0;
    let dj2 = j2 - jfvm2;
    let tgt0 = if p0_i > 1.0e-30 {
        (dj0 / p0_i).clamp(lower0, upper0)
    } else {
        0.0
    };
    let reg2 = (0.05 * p0_i) * (0.05 * p0_i) + 1.0e-60;
    let w2 = (p2_i * p2_i) / (p2_i * p2_i + reg2);
    let tgt2 = if p2_i.abs() > 1.0e-30 {
        (w2 * dj2 / p2_i).clamp(lower2, upper2)
    } else {
        0.0
    };
    let tgt20 = if p0_i > 1.0e-30 {
        ((dj2 - tgt2 * p2_i) / p0_i).clamp(-upper0, upper0)
    } else {
        0.0
    };
    Ok((tgt0, tgt2, tgt20, j0_phys, jfvm0, jfvm2))
}

/// Applies an adaptive damped, non-reentrant boundary `D_hat` update in place on one boundary
/// face-group, returning `(err0, err2, |area * j0_phys|)`.
#[allow(
    clippy::too_many_arguments,
    reason = "computes and applies M-matrix-safe damped boundary nodal correction in place"
)]
pub(super) fn update_boundary_face_dhat_inplace(
    area: f64,
    mode: TransportMode,
    bc: &BoundaryCond,
    xs: &MacroXsField,
    cell_grp: (usize, usize),
    d_own: f64,
    p0_i: f64,
    p2_i: f64,
    j_nem: TwoNodeSp3Current,
    val: &mut [f64; 4],
    meta: &mut FaceDampMeta,
    omega: f64,
) -> Result<(f64, f64, f64), NeutronicsError> {
    let (tgt0, tgt2, tgt20, j0_phys, jfvm0, jfvm2) = boundary_dhat_targets(
        mode, bc, xs, cell_grp, d_own, p0_i, p2_i, j_nem.j0, j_nem.j2,
    )?;
    let [_, bnd0_old, bnd2_old, bnd20_old] = *val;
    let j0_nli = area * (jfvm0 + bnd0_old * p0_i);
    let j2_nli = area * (jfvm2 + bnd2_old * p2_i + bnd20_old * p0_i);
    let j0_tgt = area * (jfvm0 + tgt0 * p0_i);
    let j2_tgt = area * (jfvm2 + tgt2 * p2_i + tgt20 * p0_i);
    let err0 = (j0_tgt - j0_nli).abs();
    let err2 = (j2_tgt - j2_nli).abs();

    let eff_w = adaptive_face_omega(meta, omega, tgt0 - bnd0_old).min(1.0);
    *val = [
        0.0,
        (1.0 - eff_w) * bnd0_old + eff_w * tgt0,
        (1.0 - eff_w) * bnd2_old + eff_w * tgt2,
        (1.0 - eff_w) * bnd20_old + eff_w * tgt20,
    ];
    Ok((err0, err2, (area * j0_phys).abs()))
}

// - structures section                                                               - //

/// Per-thread scratch buffers reused across all faces in a parallel `D_hat` fold tile.
pub(super) struct DhatThreadScratch {
    pub(super) m_own: Vec<[f64; 2]>,
    pub(super) m_nei: Vec<[f64; 2]>,
    pub(super) q12_own: Vec<[f64; 2]>,
    pub(super) q12_nei: Vec<[f64; 2]>,
    pub(super) l0_own: Vec<[f64; 3]>,
    pub(super) l2_own: Vec<[f64; 3]>,
    pub(super) l0_nei: Vec<[f64; 3]>,
    pub(super) l2_nei: Vec<[f64; 3]>,
    pub(super) group_err: Vec<f64>,
}

impl DhatThreadScratch {
    // constructors
    /// Allocates thread-local moment, source, TL, and per-group error arrays sized to `ng`.
    pub(super) fn new(ng: usize) -> Self {
        Self {
            m_own: vec![[0.0_f64; 2]; ng],
            m_nei: vec![[0.0_f64; 2]; ng],
            q12_own: vec![[0.0_f64; 2]; ng],
            q12_nei: vec![[0.0_f64; 2]; ng],
            l0_own: vec![[0.0_f64; 3]; ng],
            l2_own: vec![[0.0_f64; 3]; ng],
            l0_nei: vec![[0.0_f64; 3]; ng],
            l2_nei: vec![[0.0_f64; 3]; ng],
            group_err: vec![0.0_f64; ng],
        }
    }
}

// - functions section                                                                - //

/// Pass 4 per-face kernel: reconstructs owner/neighbor Legendre & TL moments, solves all
/// requested `groups` of face `f_idx`, updates `val_slice`/`meta_slice`, and writes packed
/// `[tile][group][local_f]` terms into `asm_tile`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "loop-interchanged per-face all-groups or selective-groups D_hat update writing cache-tiled packed assembly entries"
)]
pub(super) fn update_one_face_all_groups(
    cfg: &TrigonalNemConfig,
    ctx: &CellNodalContext<'_>,
    f_idx: usize,
    local_f: usize,
    f: &FaceDescriptor,
    groups: &[usize],
    is_selective: bool,
    val_slice: &mut [[f64; 4]],
    meta_slice: &mut [FaceDampMeta],
    asm_tile: &mut [[f64; 4]],
    ts: &mut DhatThreadScratch,
) -> Result<(f64, f64, WorstFaceDiag), NeutronicsError> {
    let mut worst = WorstFaceDiag::default();
    if f.area_cm2 == 0.0 || groups.is_empty() {
        return Ok((0.0, 0.0, worst));
    }
    let side_o = &ctx.topo.owner_side[f_idx];
    let active = match cfg.axis_mode {
        NodalAxisMode::Full3d => true,
        NodalAxisMode::AxialOnly => side_o.is_axial,
        NodalAxisMode::RadialOnly => !side_o.is_axial,
    };
    if !active {
        return Ok((0.0, 0.0, worst));
    }
    let ng = ctx.xs.n_groups;
    let max_ag = groups.last().copied().unwrap_or(0);
    let need_fiss_own = if !is_selective {
        ctx.statics
            .map_or(ctx.cell_has_fission[f.owner], |sc| sc.has_fission(f.owner))
    } else if let Some(sc) = ctx.statics {
        sc.has_fission(f.owner) && groups.iter().any(|&g| sc.chi_row(f.owner)[g] != 0.0)
    } else {
        ctx.cell_has_fission[f.owner]
    };
    let use_quad_tl =
        ctx.tl_order == TransverseLeakageOrder::Quadratic && side_o.is_axial;
    let opt_groups = is_selective.then_some(groups);
    let ax_sign_own: f64 =
        if !is_selective && use_quad_tl && !ctx.axial_canon_face.is_empty() {
            let canon = u32_to_usize(ctx.axial_canon_face[f.owner]);
            if canon == f_idx {
                1.0
            } else if side_o.opp_face_idx == Some(canon) {
                -1.0
            } else {
                0.0
            }
        } else {
            0.0
        };
    let mut fiss_own = [0.0_f64; 2];
    if ax_sign_own == 0.0 {
        let n_m12_own = if !is_selective || need_fiss_own {
            ng
        } else {
            max_ag + 1
        };
        reconstruct_legendre_moments_m12_all_groups(
            f.owner,
            side_o,
            ctx.phi0_cell,
            ctx.xs,
            ctx.statics,
            ng,
            n_m12_own,
            &mut ts.m_own,
        );
        if need_fiss_own {
            fiss_own = compute_side_fission_m12(ctx, f.owner, &ts.m_own);
        }
        if use_quad_tl {
            reconstruct_tl_l0_l2_all_groups(
                ctx,
                f.owner,
                side_o,
                opt_groups,
                &mut ts.l0_own,
                &mut ts.l2_own,
            );
        }
    }
    let mut local_err = 0.0_f64;
    let mut local_ref = 0.0_f64;

    match &f.kind {
        FaceKind::Interior { neighbor, .. } => {
            let n_side = ctx.topo.neighbor_side[f_idx].as_ref().ok_or_else(|| {
                NeutronicsError::InvalidInput(
                    "missing neighbor side topology".to_string(),
                )
            })?;
            let need_fiss_nei = if !is_selective {
                ctx.statics.map_or(ctx.cell_has_fission[*neighbor], |sc| {
                    sc.has_fission(*neighbor)
                })
            } else if let Some(sc) = ctx.statics {
                sc.has_fission(*neighbor)
                    && groups.iter().any(|&g| sc.chi_row(*neighbor)[g] != 0.0)
            } else {
                ctx.cell_has_fission[*neighbor]
            };
            let n_quad_tl =
                ctx.tl_order == TransverseLeakageOrder::Quadratic && n_side.is_axial;
            let ax_sign_nei: f64 =
                if !is_selective && n_quad_tl && !ctx.axial_canon_face.is_empty() {
                    let canon = u32_to_usize(ctx.axial_canon_face[*neighbor]);
                    if canon == f_idx {
                        1.0
                    } else if n_side.opp_face_idx == Some(canon) {
                        -1.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
            let mut fiss_nei = [0.0_f64; 2];
            if ax_sign_nei == 0.0 {
                let n_m12_nei = if !is_selective || need_fiss_nei {
                    ng
                } else {
                    max_ag + 1
                };
                reconstruct_legendre_moments_m12_all_groups(
                    *neighbor,
                    n_side,
                    ctx.phi0_cell,
                    ctx.xs,
                    ctx.statics,
                    ng,
                    n_m12_nei,
                    &mut ts.m_nei,
                );
                if need_fiss_nei {
                    fiss_nei = compute_side_fission_m12(ctx, *neighbor, &ts.m_nei);
                }
                if n_quad_tl {
                    reconstruct_tl_l0_l2_all_groups(
                        ctx,
                        *neighbor,
                        n_side,
                        opt_groups,
                        &mut ts.l0_nei,
                        &mut ts.l2_nei,
                    );
                }
            }
            let tau_base = u32_to_usize(ctx.tau_slot[f_idx]) * ng;
            let taus = &ctx.tau_table[tau_base..tau_base + ng];
            let fast_sp3 = if cfg.mode == TransportMode::TransportSp3 {
                ctx.statics.and_then(|sc| {
                    Some((
                        sc,
                        sc.side_slice(f_idx, false)?,
                        sc.side_slice(f_idx, true)?,
                        sc.pair_inv_slice(f_idx)?,
                    ))
                })
            } else {
                None
            };
            if let Some((sc, own_st, nei_st, pair_inv)) = fast_sp3 {
                if ax_sign_own == 0.0 {
                    if is_selective {
                        ctx.scat_flat.compute_source_m12_for_groups(
                            f.owner,
                            sc.chi_row(f.owner),
                            fiss_own,
                            &ts.m_own,
                            ng,
                            groups,
                            &mut ts.q12_own,
                        );
                    } else {
                        ctx.scat_flat.compute_source_m12_all_groups(
                            f.owner,
                            sc.chi_row(f.owner),
                            fiss_own,
                            &ts.m_own,
                            ng,
                            &mut ts.q12_own,
                        );
                    }
                }
                if ax_sign_nei == 0.0 {
                    if is_selective {
                        ctx.scat_flat.compute_source_m12_for_groups(
                            *neighbor,
                            sc.chi_row(*neighbor),
                            fiss_nei,
                            &ts.m_nei,
                            ng,
                            groups,
                            &mut ts.q12_nei,
                        );
                    } else {
                        ctx.scat_flat.compute_source_m12_all_groups(
                            *neighbor,
                            sc.chi_row(*neighbor),
                            fiss_nei,
                            &ts.m_nei,
                            ng,
                            &mut ts.q12_nei,
                        );
                    }
                }
                let cf_o = &ctx.cell_fields[f.owner * ng..(f.owner + 1) * ng];
                let cf_n = &ctx.cell_fields[*neighbor * ng..(*neighbor + 1) * ng];
                let q0_o = &ctx.q0_cell[f.owner * ng..(f.owner + 1) * ng];
                let q0_n = &ctx.q0_cell[*neighbor * ng..(*neighbor + 1) * ng];
                let own_lat3d_flat = !use_quad_tl
                    && side_o.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                let nei_lat3d_flat = !n_quad_tl
                    && n_side.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                let area = f.area_cm2;
                let omega = cfg.d_hat_damping;
                let r_max = cfg.d_hat_max_ratio;
                let q12_o = &ts.q12_own[..ng];
                let q12_n = &ts.q12_nei[..ng];
                let l0_o = &ts.l0_own[..ng];
                let l2_o = &ts.l2_own[..ng];
                let l0_n = &ts.l0_nei[..ng];
                let l2_n = &ts.l2_nei[..ng];
                let g_err = &mut ts.group_err[..ng];
                if !is_selective && own_lat3d_flat && nei_lat3d_flat {
                    for g in 0..ng {
                        let [q1_o, q2_o] = q12_o[g];
                        let [q1_n, q2_n] = q12_n[g];
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let v_own = node_v_flat_from_statics(
                            &own_st[g],
                            cfo.p0h,
                            cfo.p2,
                            q0_o[g],
                            q1_o,
                            q2_o,
                            cfo.tot0 - 0.5 * cfo.lat0,
                            cfo.tot2 - 0.5 * cfo.lat2,
                        );
                        let v_nei = node_v_flat_from_statics(
                            &nei_st[g],
                            cfn.p0h,
                            cfn.p2,
                            q0_n[g],
                            q1_n,
                            q2_n,
                            cfn.tot0 - 0.5 * cfn.lat0,
                            cfn.tot2 - 0.5 * cfn.lat2,
                        );
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                } else if !is_selective && use_quad_tl && n_quad_tl {
                    let ax_o = if ax_sign_own == 0.0 {
                        None
                    } else {
                        Some(&ctx.axial_cache[f.owner * ng..(f.owner + 1) * ng])
                    };
                    let ax_n = if ax_sign_nei == 0.0 {
                        None
                    } else {
                        Some(&ctx.axial_cache[*neighbor * ng..(*neighbor + 1) * ng])
                    };
                    for g in 0..ng {
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let (q1_o, q2_o, lo0, lo2) = if let Some(ax) = ax_o {
                            let e = ax[g];
                            (
                                ax_sign_own * e.q1,
                                e.q2,
                                [cfo.lat0, ax_sign_own * e.l0_1, e.l0_2],
                                [cfo.lat2, ax_sign_own * e.l2_1, e.l2_2],
                            )
                        } else {
                            let [q1, q2] = q12_o[g];
                            (q1, q2, l0_o[g], l2_o[g])
                        };
                        let (q1_n, q2_n, ln0, ln2) = if let Some(ax) = ax_n {
                            let e = ax[g];
                            (
                                ax_sign_nei * e.q1,
                                e.q2,
                                [cfn.lat0, ax_sign_nei * e.l0_1, e.l0_2],
                                [cfn.lat2, ax_sign_nei * e.l2_1, e.l2_2],
                            )
                        } else {
                            let [q1, q2] = q12_n[g];
                            (q1, q2, l0_n[g], l2_n[g])
                        };
                        let v_own = node_v_quad_from_statics(
                            &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o, lo0, lo2,
                        );
                        let v_nei = node_v_quad_from_statics(
                            &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n, ln0, ln2,
                        );
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                } else {
                    for &g in groups {
                        let [q1_o, q2_o] = q12_o[g];
                        let [q1_n, q2_n] = q12_n[g];
                        let cfo = cf_o[g];
                        let cfn = cf_n[g];
                        let v_own = if use_quad_tl {
                            node_v_quad_from_statics(
                                &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o,
                                l0_o[g], l2_o[g],
                            )
                        } else if own_lat3d_flat {
                            node_v_flat_from_statics(
                                &own_st[g],
                                cfo.p0h,
                                cfo.p2,
                                q0_o[g],
                                q1_o,
                                q2_o,
                                cfo.tot0 - 0.5 * cfo.lat0,
                                cfo.tot2 - 0.5 * cfo.lat2,
                            )
                        } else {
                            let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                                ctx, f.owner, g, f_idx, side_o,
                            );
                            node_v_flat_from_statics(
                                &own_st[g], cfo.p0h, cfo.p2, q0_o[g], q1_o, q2_o, l0_0,
                                l2_0,
                            )
                        };
                        let v_nei = if n_quad_tl {
                            node_v_quad_from_statics(
                                &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n,
                                l0_n[g], l2_n[g],
                            )
                        } else if nei_lat3d_flat {
                            node_v_flat_from_statics(
                                &nei_st[g],
                                cfn.p0h,
                                cfn.p2,
                                q0_n[g],
                                q1_n,
                                q2_n,
                                cfn.tot0 - 0.5 * cfn.lat0,
                                cfn.tot2 - 0.5 * cfn.lat2,
                            )
                        } else {
                            let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                                ctx, *neighbor, g, f_idx, n_side,
                            );
                            node_v_flat_from_statics(
                                &nei_st[g], cfn.p0h, cfn.p2, q0_n[g], q1_n, q2_n, l0_0,
                                l2_0,
                            )
                        };
                        let j_nem = two_node_from_pair_inv(
                            own_st[g].k_mat,
                            pair_inv[g],
                            v_own,
                            v_nei,
                        );
                        let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                            area,
                            taus[g],
                            (cfo.p0h, cfn.p0h, cfo.p2, cfn.p2),
                            j_nem,
                            &mut val_slice[g],
                            &mut meta_slice[g],
                            omega,
                            r_max,
                        );
                        let v = val_slice[g];
                        asm_tile[g * DHAT_TILE + local_f] =
                            [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                        let e_g = e0_g.max(e2_g);
                        if e_g > g_err[g] {
                            g_err[g] = e_g;
                        }
                        if e_g > local_err {
                            local_err = e_g;
                            worst = WorstFaceDiag {
                                err: e_g,
                                f_idx,
                                g,
                                is_bnd: false,
                                p0_i: cfo.p0h,
                                p0_j: cfn.p0h,
                                aj0: area * j_nem.j0,
                                aj2: area * j_nem.j2,
                                omega_f: meta_slice[g].omega_f,
                            };
                        }
                        local_ref = local_ref.max(r_g);
                    }
                }
            } else {
                for &g in groups {
                    let o_node = build_node_1d(
                        ctx, f.owner, g, f_idx, side_o, &ts.m_own, fiss_own, false,
                    );
                    let n_node = build_node_1d(
                        ctx, *neighbor, g, f_idx, n_side, &ts.m_nei, fiss_nei, true,
                    );
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_two_node_sp3_current(&o_node, &n_node)?
                        }
                        TransportMode::DiffusionP1 => {
                            solve_two_node_p1_current(&o_node, &n_node)
                        }
                    };
                    let (e0_g, e2_g, r_g) = update_interior_face_dhat_inplace(
                        f.area_cm2,
                        taus[g],
                        (o_node.phi0_hat, n_node.phi0_hat, o_node.phi2, n_node.phi2),
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                        cfg.d_hat_max_ratio,
                    );
                    let v = val_slice[g];
                    asm_tile[g * DHAT_TILE + local_f] =
                        [v[0], v[1], 5.0 * v[3], 5.0 * v[2]];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: false,
                            p0_i: o_node.phi0_hat,
                            p0_j: n_node.phi0_hat,
                            aj0: f.area_cm2 * j_nem.j0,
                            aj2: f.area_cm2 * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            }
        }
        FaceKind::Boundary(bc) => {
            let own_st_opt = if cfg.mode == TransportMode::TransportSp3 {
                ctx.statics
                    .and_then(|sc| Some((sc, sc.side_slice(f_idx, false)?)))
            } else {
                None
            };
            if let Some((sc, own_st)) = own_st_opt {
                if ax_sign_own == 0.0 {
                    if is_selective {
                        ctx.scat_flat.compute_source_m12_for_groups(
                            f.owner,
                            sc.chi_row(f.owner),
                            fiss_own,
                            &ts.m_own,
                            ng,
                            groups,
                            &mut ts.q12_own,
                        );
                    } else {
                        ctx.scat_flat.compute_source_m12_all_groups(
                            f.owner,
                            sc.chi_row(f.owner),
                            fiss_own,
                            &ts.m_own,
                            ng,
                            &mut ts.q12_own,
                        );
                    }
                }
                let cf_o = &ctx.cell_fields[f.owner * ng..(f.owner + 1) * ng];
                let q0_o = &ctx.q0_cell[f.owner * ng..(f.owner + 1) * ng];
                let own_lat3d_flat = !use_quad_tl
                    && side_o.opp_face_idx.is_none()
                    && ctx.topo.has_axial_faces;
                let ax_o = if ax_sign_own == 0.0 {
                    None
                } else {
                    Some(&ctx.axial_cache[f.owner * ng..(f.owner + 1) * ng])
                };
                for &g in groups {
                    let cfo = cf_o[g];
                    let p0_o = cfo.p0h;
                    let p2_o = cfo.p2;
                    let (q1_o, q2_o, lo0, lo2) = if let Some(ax) = ax_o {
                        let e = ax[g];
                        (
                            ax_sign_own * e.q1,
                            e.q2,
                            [cfo.lat0, ax_sign_own * e.l0_1, e.l0_2],
                            [cfo.lat2, ax_sign_own * e.l2_1, e.l2_2],
                        )
                    } else {
                        let [q1, q2] = ts.q12_own[g];
                        (q1, q2, ts.l0_own[g], ts.l2_own[g])
                    };
                    let vb_own = node_v_base_from_statics(
                        &own_st[g], p0_o, p2_o, q0_o[g], q1_o, q2_o,
                    );
                    let v_own = if use_quad_tl {
                        node_v_add_tl_quad(&own_st[g], vb_own, lo0, lo2)
                    } else if own_lat3d_flat {
                        node_v_add_tl_flat(
                            &own_st[g],
                            vb_own,
                            cfo.tot0 - 0.5 * cfo.lat0,
                            cfo.tot2 - 0.5 * cfo.lat2,
                        )
                    } else {
                        let (l0_0, l2_0) = cell_transverse_leakages_for_face(
                            ctx, f.owner, g, f_idx, side_o,
                        );
                        node_v_add_tl_flat(&own_st[g], vb_own, l0_0, l2_0)
                    };
                    let j_nem = boundary_from_v(own_st[g].k_mat, v_own, bc, g, ng)?;
                    let (e0_g, e2_g, r_g) = update_boundary_face_dhat_inplace(
                        f.area_cm2,
                        cfg.mode,
                        bc,
                        ctx.xs,
                        (g, f.owner),
                        f.d_owner_cm,
                        p0_o,
                        p2_o,
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                    )?;
                    let v = val_slice[g];
                    let area = f.area_cm2;
                    asm_tile[g * DHAT_TILE + local_f] =
                        [area * v[1], 5.0 * area * v[3], 5.0 * area * v[2], 0.0];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: true,
                            p0_i: p0_o,
                            p0_j: 0.0,
                            aj0: area * j_nem.j0,
                            aj2: area * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            } else {
                for &g in groups {
                    let o_node = build_node_1d(
                        ctx, f.owner, g, f_idx, side_o, &ts.m_own, fiss_own, false,
                    );
                    let j_nem = match cfg.mode {
                        TransportMode::TransportSp3 => {
                            solve_boundary_sp3_current(&o_node, bc, g, ng)?
                        }
                        TransportMode::DiffusionP1 => {
                            solve_boundary_p1_current(&o_node, bc, g)?
                        }
                    };
                    let (e0_g, e2_g, r_g) = update_boundary_face_dhat_inplace(
                        f.area_cm2,
                        cfg.mode,
                        bc,
                        ctx.xs,
                        (g, f.owner),
                        f.d_owner_cm,
                        o_node.phi0_hat,
                        o_node.phi2,
                        j_nem,
                        &mut val_slice[g],
                        &mut meta_slice[g],
                        cfg.d_hat_damping,
                    )?;
                    let v = val_slice[g];
                    let area = f.area_cm2;
                    asm_tile[g * DHAT_TILE + local_f] =
                        [area * v[1], 5.0 * area * v[3], 5.0 * area * v[2], 0.0];
                    let e_g = e0_g.max(e2_g);
                    if e_g > ts.group_err[g] {
                        ts.group_err[g] = e_g;
                    }
                    if e_g > local_err {
                        local_err = e_g;
                        worst = WorstFaceDiag {
                            err: e_g,
                            f_idx,
                            g,
                            is_bnd: true,
                            p0_i: o_node.phi0_hat,
                            p0_j: 0.0,
                            aj0: area * j_nem.j0,
                            aj2: area * j_nem.j2,
                            omega_f: meta_slice[g].omega_f,
                        };
                    }
                    local_ref = local_ref.max(r_g);
                }
            }
        }
    }
    Ok((local_err, local_ref, worst))
}

/// Pass 1 of `perform_dhat_update`: extracts cell-major `phi0_cell`, `(p0h, p2)` into `cell_fields`,
/// and precomputes the cell-average total source `q0_cell[cell * ng + g]` ONCE per cell (eliminating
/// ~5x redundant `m0` fission + scattering accumulations across the 5 faces of every cell).
/// Pass 1 of `perform_dhat_update`: extracts cell-major flux moments `(phi0_cell, cell_fields)`
/// and precomputes cell-average sources `q0_cell` in `256`-cell parallel tiles.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single parallel pass extracting cell-major flux moments and cell-average sources for full or selective groups"
)]
pub(super) fn extract_cell_flux_and_q0_into(
    mode: TransportMode,
    nc: usize,
    xs: &MacroXsField,
    scat_flat: &FlatScatter,
    cell_has_fission: &[bool],
    statics: Option<&NemStaticsCache>,
    phi: &[f64],
    keff: f64,
    active_groups: Option<&[usize]>,
    phi_dirty_groups: Option<&[usize]>,
    phi0_cell: &mut [f64],
    q0_cell: &mut [f64],
    cell_fields: &mut [CellNodalField],
) {
    let ng = xs.n_groups;
    let dof_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    let tile = 256_usize;
    let is_sp3 = mode == TransportMode::TransportSp3;
    let inv_k = 1.0 / keff;

    phi0_cell
        .par_chunks_mut(tile * ng)
        .zip(q0_cell.par_chunks_mut(tile * ng))
        .zip(cell_fields.par_chunks_mut(tile * ng))
        .enumerate()
        .for_each(|(t_idx, ((p0_tile, q0_tile), cf_tile))| {
            let c_base = t_idx * tile;
            let n_local = p0_tile.len() / ng;
            for local_c in 0..n_local {
                let cell = c_base + local_c;
                let s = local_c * ng;
                let p0_row = &mut p0_tile[s..s + ng];
                let q0_row = &mut q0_tile[s..s + ng];
                let cf_row = &mut cf_tile[s..s + ng];
                if let Some(ag) = active_groups {
                    let dirty = phi_dirty_groups.unwrap_or(ag);
                    if is_sp3 {
                        for &g in dirty {
                            let off = g * dof_g + 2 * cell;
                            let h = phi[off];
                            let q2 = phi[off + 1];
                            p0_row[g] = h - 2.0 * q2;
                            cf_row[g].p0h = h;
                            cf_row[g].p2 = q2;
                        }
                    } else {
                        for &g in dirty {
                            let h = phi[g * dof_g + cell];
                            p0_row[g] = h;
                            cf_row[g].p0h = h;
                            cf_row[g].p2 = 0.0;
                        }
                    }
                    for &g in ag {
                        cf_row[g].tot0 = 0.0;
                        cf_row[g].tot2 = 0.0;
                        cf_row[g].lat0 = 0.0;
                        cf_row[g].lat2 = 0.0;
                    }
                    let (has_fiss, nsf_s, chi_s) = if let Some(sc) = statics {
                        (sc.has_fission(cell), sc.nsf_row(cell), sc.chi_row(cell))
                    } else {
                        (
                            cell_has_fission[cell],
                            xs.cell_nu_sig_f(cell),
                            xs.cell_chi(cell),
                        )
                    };
                    let fiss0 = if has_fiss && ag.iter().any(|&g| chi_s[g] != 0.0) {
                        let mut sum = 0.0_f64;
                        for (&nsf, &p0) in nsf_s.iter().zip(p0_row.iter()) {
                            sum += (nsf * inv_k) * p0;
                        }
                        sum
                    } else {
                        0.0
                    };
                    scat_flat.compute_source_m0_for_groups(
                        cell, chi_s, fiss0, p0_row, ng, ag, q0_row,
                    );
                } else {
                    if is_sp3 {
                        for g in 0..ng {
                            let off = g * dof_g + 2 * cell;
                            let h = phi[off];
                            let q2 = phi[off + 1];
                            p0_row[g] = h - 2.0 * q2;
                            cf_row[g] = CellNodalField {
                                p0h: h,
                                p2: q2,
                                tot0: 0.0,
                                tot2: 0.0,
                                lat0: 0.0,
                                lat2: 0.0,
                            };
                        }
                    } else {
                        for g in 0..ng {
                            let h = phi[g * dof_g + cell];
                            p0_row[g] = h;
                            cf_row[g] = CellNodalField {
                                p0h: h,
                                p2: 0.0,
                                tot0: 0.0,
                                tot2: 0.0,
                                lat0: 0.0,
                                lat2: 0.0,
                            };
                        }
                    }
                    let (has_fiss, nsf_s, chi_s) = if let Some(sc) = statics {
                        (sc.has_fission(cell), sc.nsf_row(cell), sc.chi_row(cell))
                    } else {
                        (
                            cell_has_fission[cell],
                            xs.cell_nu_sig_f(cell),
                            xs.cell_chi(cell),
                        )
                    };
                    let fiss0 = if has_fiss {
                        let mut sum = 0.0_f64;
                        for (&nsf, &p0) in nsf_s.iter().zip(p0_row.iter()) {
                            sum += (nsf * inv_k) * p0;
                        }
                        sum
                    } else {
                        0.0
                    };
                    scat_flat.compute_source_m0_all_groups(
                        cell, chi_s, fiss0, p0_row, ng, q0_row,
                    );
                }
            }
        });
}

/// Pass 3 of `perform_dhat_update`: accumulates total and planar leakages into `cell_fields`
/// from the contiguous face-major `face_j0/j2` current snapshot (for all groups or `active_groups`).
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "parallel cell-tile leakage accumulation into contiguous CellNodalField"
)]
pub(super) fn accumulate_cell_leakages_into(
    mode: TransportMode,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    face_j0: &[f64],
    face_j2: &[f64],
    active_groups: Option<&[usize]>,
    cell_fields: &mut [CellNodalField],
) {
    let ng = xs.n_groups;
    let faces = mesh.faces();
    let vols = mesh.cell_volumes();
    let bz2 = mesh.axial_buckling_sq().unwrap_or(0.0);
    let tile = 256_usize;
    let is_sp3 = mode == TransportMode::TransportSp3;

    cell_fields
        .par_chunks_mut(tile * ng)
        .enumerate()
        .for_each(|(t_idx, cf_tile)| {
            let c_base = t_idx * tile;
            let n_local = cf_tile.len() / ng;
            for local_c in 0..n_local {
                let cell = c_base + local_c;
                let inv_vol = 1.0 / vols[cell];
                let s = local_c * ng;
                let cf_row = &mut cf_tile[s..s + ng];
                if let Some(ag) = active_groups {
                    for cf in &topo.cell_faces[cell] {
                        let area_sgn = faces[cf.face_idx].area_cm2
                            * if cf.is_owner { 1.0 } else { -1.0 };
                        let f_off = cf.face_idx * ng;
                        let fj0 = &face_j0[f_off..f_off + ng];
                        let fj2 = &face_j2[f_off..f_off + ng];
                        if cf.is_axial {
                            for &g in ag {
                                cf_row[g].tot0 += area_sgn * fj0[g];
                                cf_row[g].tot2 += area_sgn * fj2[g];
                            }
                        } else {
                            for &g in ag {
                                let a0 = area_sgn * fj0[g];
                                let a2 = area_sgn * fj2[g];
                                cf_row[g].tot0 += a0;
                                cf_row[g].tot2 += a2;
                                cf_row[g].lat0 += a0;
                                cf_row[g].lat2 += a2;
                            }
                        }
                    }
                    let xs_base = xs.state_of_cell(cell) * ng;
                    let d0_arr = xs.state_d0();
                    let d2_arr = xs.state_d2();
                    if bz2 == 0.0 {
                        for &g in ag {
                            let c = &mut cf_row[g];
                            c.tot0 *= inv_vol;
                            c.lat0 *= inv_vol;
                            if is_sp3 {
                                c.tot2 *= inv_vol;
                                c.lat2 *= inv_vol;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    } else {
                        for &g in ag {
                            let c = &mut cf_row[g];
                            let idx = xs_base + g;
                            let bz0 = d0_arr[idx] * bz2 * c.p0h;
                            let bz2_v = d2_arr[idx] * bz2 * c.p2;
                            c.tot0 = c.tot0 * inv_vol + bz0;
                            c.lat0 = c.lat0 * inv_vol + bz0;
                            if is_sp3 {
                                c.tot2 = c.tot2 * inv_vol + bz2_v;
                                c.lat2 = c.lat2 * inv_vol + bz2_v;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    }
                } else {
                    for cf in &topo.cell_faces[cell] {
                        let area_sgn = faces[cf.face_idx].area_cm2
                            * if cf.is_owner { 1.0 } else { -1.0 };
                        let f_off = cf.face_idx * ng;
                        let fj0 = &face_j0[f_off..f_off + ng];
                        let fj2 = &face_j2[f_off..f_off + ng];
                        if cf.is_axial {
                            for g in 0..ng {
                                cf_row[g].tot0 += area_sgn * fj0[g];
                                cf_row[g].tot2 += area_sgn * fj2[g];
                            }
                        } else {
                            for g in 0..ng {
                                let a0 = area_sgn * fj0[g];
                                let a2 = area_sgn * fj2[g];
                                cf_row[g].tot0 += a0;
                                cf_row[g].tot2 += a2;
                                cf_row[g].lat0 += a0;
                                cf_row[g].lat2 += a2;
                            }
                        }
                    }
                    let xs_base = xs.state_of_cell(cell) * ng;
                    let d0_arr = xs.state_d0();
                    let d2_arr = xs.state_d2();
                    if bz2 == 0.0 {
                        for c in cf_row.iter_mut().take(ng) {
                            c.tot0 *= inv_vol;
                            c.lat0 *= inv_vol;
                            if is_sp3 {
                                c.tot2 *= inv_vol;
                                c.lat2 *= inv_vol;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    } else {
                        for (g, c) in cf_row.iter_mut().enumerate().take(ng) {
                            let idx = xs_base + g;
                            let bz0 = d0_arr[idx] * bz2 * c.p0h;
                            let bz2_v = d2_arr[idx] * bz2 * c.p2;
                            c.tot0 = c.tot0 * inv_vol + bz0;
                            c.lat0 = c.lat0 * inv_vol + bz0;
                            if is_sp3 {
                                c.tot2 = c.tot2 * inv_vol + bz2_v;
                                c.lat2 = c.lat2 * inv_vol + bz2_v;
                            } else {
                                c.tot2 = 0.0;
                                c.lat2 = 0.0;
                            }
                        }
                    }
                }
            }
        });
}

// - structures section                                                               - //

/// Diagnostic record capturing the single `(face, group)` with the largest current mismatch
/// during a `D_hat` update for `ATOME_NEM_PROFILE` traces.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WorstFaceDiag {
    pub(super) err: f64,
    pub(super) f_idx: usize,
    pub(super) g: usize,
    pub(super) is_bnd: bool,
    pub(super) p0_i: f64,
    pub(super) p0_j: f64,
    pub(super) aj0: f64,
    pub(super) aj2: f64,
    pub(super) omega_f: f32,
}

impl WorstFaceDiag {
    // functions
    pub(super) fn max_by_err(self, other: Self) -> Self {
        if other.err > self.err { other } else { self }
    }
}

// - types section                                                                    - //

/// Parallel fold accumulator `(max_err, max_ref, worst_diag, thread_scratch)` for Pass 4.
pub(super) type DhatFoldAcc = (f64, f64, WorstFaceDiag, DhatThreadScratch);
/// Output of [`perform_dhat_update`]: `(rel_dhat_res, eff_ref, worst_diag, per_group_rel_err)`.
pub(super) type DhatUpdateOut = (f64, f64, WorstFaceDiag, Vec<f64>);

// - functions section                                                                - //

/// Executes one 4-pass nonlinear nodal-equivalence `D_hat` update (Pass 1: cell moments & `q0`,
/// Pass 2: pre-update `NLI` currents, Pass 3: cell leakages, Pass 4: `DHAT_TILE`-tiled two-node
/// solves and packed assembly updates).
/// Identifies axial interior cells whose opposing `-z` and `+z` faces are both collinear
/// interior faces with identical half-thickness `d_self`, returning the canonical face index
/// per cell (`u32::MAX` otherwise).
fn build_axial_canon_faces(mesh: &dyn GeometryEngine, topo: &NemMeshTopo) -> Vec<u32> {
    let nc = mesh.num_cells();
    let faces = mesh.faces();
    let mut out = vec![u32::MAX; nc];
    let side_of = |f_idx: usize, cell: usize| -> Option<&FaceSideTopo> {
        let f = &faces[f_idx];
        if f.owner == cell {
            Some(&topo.owner_side[f_idx])
        } else if matches!(f.kind, FaceKind::Interior { neighbor, .. } if neighbor == cell)
        {
            topo.neighbor_side[f_idx].as_ref()
        } else {
            None
        }
    };
    for (cell, slot) in out.iter_mut().enumerate().take(nc) {
        let c_faces = &topo.cell_faces[cell];
        let mut ax = [usize::MAX; 2];
        let mut n_ax = 0_usize;
        for cf in c_faces {
            if cf.is_axial {
                if n_ax < 2 {
                    ax[n_ax] = cf.face_idx;
                }
                n_ax += 1;
            }
        }
        if n_ax != 2 {
            continue;
        }
        let (f0, f1) = (ax[0], ax[1]);
        let (Some(s0), Some(s1)) = (side_of(f0, cell), side_of(f1, cell)) else {
            continue;
        };
        if s0.opp_face_idx != Some(f1) || s1.opp_face_idx != Some(f0) {
            continue;
        }
        if s0.d_self.to_bits() != s1.d_self.to_bits() {
            continue;
        }
        let both_collinear_int =
            matches!(s0.back, super::topo::BackSupport::CollinearInterior { .. })
                && s0.fwd_cell.is_some()
                && matches!(s1.back, super::topo::BackSupport::CollinearInterior { .. })
                && s1.fwd_cell.is_some();
        if !both_collinear_int {
            continue;
        }
        if let Ok(canon) = u32::try_from(f0) {
            *slot = canon;
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "performs one loop-interchanged zero-alloc nonlinear nodal-equivalence D_hat update (full or selective)"
)]
pub(super) fn perform_dhat_update(
    cfg: &TrigonalNemConfig,
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    topo: &NemMeshTopo,
    scat_flat: &FlatScatter,
    phi: &[f64],
    keff: f64,
    active_groups: Option<&[usize]>,
    phi_dirty_groups: Option<&[usize]>,
    ref_floor: f64,
    dhat: &mut DhatState,
    scratch: &mut DhatScratch,
    sub_ns: Option<&mut [u64; 4]>,
) -> Result<DhatUpdateOut, NeutronicsError> {
    let ng = xs.n_groups;
    let nc = mesh.num_cells();
    let mesh_faces = mesh.faces();
    let nf = mesh_faces.len();
    if dhat.statics.is_none() && cfg.mode == TransportMode::TransportSp3 {
        dhat.statics = NemStaticsCache::build(mesh, xs, topo, scat_flat, &dhat.sig_r);
    }
    let statics = dhat.statics.take();
    let all_groups_buf: Vec<usize> = if active_groups.is_none() {
        (0..ng).collect()
    } else {
        Vec::new()
    };
    let groups_slice: &[usize] = active_groups.unwrap_or(&all_groups_buf);
    let is_selective = active_groups.is_some();

    let t1 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 1: extract cell-major flux moments and precompute cell-average total sources q0_cell.
    extract_cell_flux_and_q0_into(
        cfg.mode,
        nc,
        xs,
        scat_flat,
        &dhat.cell_has_fission,
        statics.as_ref(),
        phi,
        keff,
        active_groups,
        phi_dirty_groups,
        &mut scratch.phi0_cell,
        &mut scratch.q0_cell,
        &mut scratch.cell_fields,
    );
    let t2 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 2: refresh pre-update NLI currents directly into `scratch.nli_j0/j2` reading contiguous
    // `cell_fields` (zero cross-group strided reads from `phi`, zero extra swap needed).
    dhat.refresh_nli_currents_from_fields(
        cfg.mode,
        mesh,
        xs,
        &scratch.cell_fields,
        active_groups,
        &mut scratch.nli_j0,
        &mut scratch.nli_j2,
    )?;
    let t3 = sub_ns.is_some().then(std::time::Instant::now);
    // Pass 3: accumulate total & planar leakages per cell from `scratch.nli_j0/j2`.
    accumulate_cell_leakages_into(
        cfg.mode,
        mesh,
        xs,
        topo,
        &scratch.nli_j0,
        &scratch.nli_j2,
        active_groups,
        &mut scratch.cell_fields,
    );
    let t4 = sub_ns.is_some().then(std::time::Instant::now);
    let use_axial_cache = !is_selective
        && topo.has_axial_faces
        && cfg.tl_order == TransverseLeakageOrder::Quadratic
        && cfg.mode == TransportMode::TransportSp3
        && statics.is_some();
    if use_axial_cache && let Some(sc) = statics.as_ref() {
        if scratch.axial_canon_face.len() != nc {
            scratch.axial_canon_face = build_axial_canon_faces(mesh, topo);
        }
        if scratch.axial_cache.len() != nc * ng {
            scratch
                .axial_cache
                .resize(nc * ng, super::dhat::AxialSideEntry::default());
        }
        let base_ctx = CellNodalContext {
            mode: cfg.mode,
            mesh,
            xs,
            topo,
            scat_flat,
            tl_order: cfg.tl_order,
            keff,
            sig_r: &dhat.sig_r,
            cell_has_fission: &dhat.cell_has_fission,
            phi0_cell: &scratch.phi0_cell,
            q0_cell: &scratch.q0_cell,
            cell_fields: &scratch.cell_fields,
            face_j0: &scratch.nli_j0,
            face_j2: &scratch.nli_j2,
            tau_slot: &dhat.tau_slot,
            tau_table: &dhat.tau_table,
            statics: statics.as_ref(),
            axial_canon_face: &[],
            axial_cache: &[],
        };
        let canon_ref = &scratch.axial_canon_face;
        scratch
            .axial_cache
            .par_chunks_mut(256 * ng)
            .enumerate()
            .for_each_init(
                || DhatThreadScratch::new(ng),
                |ts, (t_idx, chunk)| {
                    let c_base = t_idx * 256;
                    let n_local = chunk.len() / ng;
                    for lc in 0..n_local {
                        let cell = c_base + lc;
                        let canon_u32 = canon_ref[cell];
                        if canon_u32 == u32::MAX {
                            continue;
                        }
                        let f_idx = u32_to_usize(canon_u32);
                        let f = &mesh_faces[f_idx];
                        let side = if f.owner == cell {
                            &topo.owner_side[f_idx]
                        } else if let Some(ns) = topo.neighbor_side[f_idx].as_ref() {
                            ns
                        } else {
                            continue;
                        };
                        reconstruct_legendre_moments_m12_all_groups(
                            cell,
                            side,
                            base_ctx.phi0_cell,
                            xs,
                            Some(sc),
                            ng,
                            ng,
                            &mut ts.m_own,
                        );
                        let fiss = if sc.has_fission(cell) {
                            compute_side_fission_m12(&base_ctx, cell, &ts.m_own)
                        } else {
                            [0.0, 0.0]
                        };
                        scat_flat.compute_source_m12_all_groups(
                            cell,
                            sc.chi_row(cell),
                            fiss,
                            &ts.m_own,
                            ng,
                            &mut ts.q12_own,
                        );
                        reconstruct_tl_l0_l2_all_groups(
                            &base_ctx,
                            cell,
                            side,
                            None,
                            &mut ts.l0_own,
                            &mut ts.l2_own,
                        );
                        let dst = &mut chunk[lc * ng..(lc + 1) * ng];
                        for (g, out) in dst.iter_mut().enumerate().take(ng) {
                            *out = super::dhat::AxialSideEntry {
                                q1: ts.q12_own[g][0],
                                q2: ts.q12_own[g][1],
                                l0_1: ts.l0_own[g][1],
                                l0_2: ts.l0_own[g][2],
                                l2_1: ts.l2_own[g][1],
                                l2_2: ts.l2_own[g][2],
                            };
                        }
                    }
                },
            );
    }
    let ctx = CellNodalContext {
        mode: cfg.mode,
        mesh,
        xs,
        topo,
        scat_flat,
        tl_order: cfg.tl_order,
        keff,
        sig_r: &dhat.sig_r,
        cell_has_fission: &dhat.cell_has_fission,
        phi0_cell: &scratch.phi0_cell,
        q0_cell: &scratch.q0_cell,
        cell_fields: &scratch.cell_fields,
        face_j0: &scratch.nli_j0,
        face_j2: &scratch.nli_j2,
        tau_slot: &dhat.tau_slot,
        tau_table: &dhat.tau_table,
        statics: statics.as_ref(),
        axial_canon_face: if use_axial_cache {
            &scratch.axial_canon_face
        } else {
            &[]
        },
        axial_cache: if use_axial_cache {
            &scratch.axial_cache
        } else {
            &[]
        },
    };
    let (max_err, max_ref, worst, mut group_err) = if nf >= 256 {
        // Reductions are all `f64::max` (commutative and associative), so parallel tile folding
        // yields bit-exact residuals across Rayon worker schedules while reusing `DhatThreadScratch`.
        dhat.vals
            .par_chunks_mut(DHAT_TILE * ng)
            .zip(dhat.meta.par_chunks_mut(DHAT_TILE * ng))
            .zip(dhat.asm_packed.par_chunks_mut(ng * DHAT_TILE))
            .enumerate()
            .try_fold(
                || {
                    (
                        0.0_f64,
                        1.0e-30_f64,
                        WorstFaceDiag::default(),
                        DhatThreadScratch::new(ng),
                    )
                },
                |(mut e_acc, mut r_acc, mut w_acc, mut ts),
                 (t_idx, ((val_tile, meta_tile), asm_tile))|
                 -> Result<DhatFoldAcc, NeutronicsError> {
                    let f_base = t_idx * DHAT_TILE;
                    let n_local = val_tile.len() / ng;
                    for local_f in 0..n_local {
                        let f_idx = f_base + local_f;
                        let s = local_f * ng;
                        let (e_f, r_f, w_f) = update_one_face_all_groups(
                            cfg,
                            &ctx,
                            f_idx,
                            local_f,
                            &mesh_faces[f_idx],
                            groups_slice,
                            is_selective,
                            &mut val_tile[s..s + ng],
                            &mut meta_tile[s..s + ng],
                            asm_tile,
                            &mut ts,
                        )?;
                        e_acc = e_acc.max(e_f);
                        r_acc = r_acc.max(r_f);
                        w_acc = w_acc.max_by_err(w_f);
                    }
                    Ok((e_acc, r_acc, w_acc, ts))
                },
            )
            .map(|r| r.map(|(e, rf, w, ts)| (e, rf, w, ts.group_err)))
            .try_reduce(
                || {
                    (
                        0.0_f64,
                        1.0e-30_f64,
                        WorstFaceDiag::default(),
                        vec![0.0_f64; ng],
                    )
                },
                |(e1, r1, w1, mut g1), (e2, r2, w2, g2)| {
                    for (a, b) in g1.iter_mut().zip(g2) {
                        *a = a.max(b);
                    }
                    Ok((e1.max(e2), r1.max(r2), w1.max_by_err(w2), g1))
                },
            )?
    } else {
        let mut e_acc = 0.0_f64;
        let mut r_acc = 1.0e-30_f64;
        let mut w_acc = WorstFaceDiag::default();
        let mut ts = DhatThreadScratch::new(ng);
        for (f_idx, f) in mesh_faces.iter().enumerate() {
            let s = f_idx * ng;
            let t_idx = f_idx / DHAT_TILE;
            let local_f = f_idx % DHAT_TILE;
            let asm_base = t_idx * ng * DHAT_TILE;
            let (e_f, r_f, w_f) = update_one_face_all_groups(
                cfg,
                &ctx,
                f_idx,
                local_f,
                f,
                groups_slice,
                is_selective,
                &mut dhat.vals[s..s + ng],
                &mut dhat.meta[s..s + ng],
                &mut dhat.asm_packed[asm_base..asm_base + ng * DHAT_TILE],
                &mut ts,
            )?;
            e_acc = e_acc.max(e_f);
            r_acc = r_acc.max(r_f);
            w_acc = w_acc.max_by_err(w_f);
        }
        (e_acc, r_acc, w_acc, ts.group_err)
    };
    if let (Some(out), Some(t1), Some(t2), Some(t3), Some(t4)) = (sub_ns, t1, t2, t3, t4)
    {
        let now = std::time::Instant::now();
        out[0] = out[0]
            .saturating_add(u64::try_from(t2.duration_since(t1).as_nanos()).unwrap_or(0));
        out[1] = out[1]
            .saturating_add(u64::try_from(t3.duration_since(t2).as_nanos()).unwrap_or(0));
        out[2] = out[2]
            .saturating_add(u64::try_from(t4.duration_since(t3).as_nanos()).unwrap_or(0));
        out[3] = out[3].saturating_add(
            u64::try_from(now.duration_since(t4).as_nanos()).unwrap_or(0),
        );
    }
    dhat.statics = statics;
    let eff_ref = max_ref.max(ref_floor).max(1.0e-30);
    for v in &mut group_err {
        *v /= eff_ref;
    }
    Ok((max_err / eff_ref, eff_ref, worst, group_err))
}
