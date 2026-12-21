// SPDX-License-Identifier: MIT

//! Outer CMFD-accelerated Wielandt cycle driver, adaptive damping, and public solve entrypoints.

use std::time::Instant;

use atome_data::{EigenTol, FluxVec, MacroXsField};
use atome_kernel::damping::{
    damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_kernel::stall::{failed_check_restarts, no_progress, progress_best_cycle};
use atome_mesh::GeometryEngine;
use rayon::prelude::*;

use super::agg;
use super::coarse_op::{
    CoarseOpView, CoarseSolveWorkspace, CoarseWithin, solve_coarse_eigenvalue_ws,
};
use super::collapse::{
    CellCollapseBuffers, assemble_coarse_group_within_into, canonicalize_sign,
    collapse_cell_xs_into, fine_eigen_residual_ws, prolong_multiplicative,
    validate_eigen_tol,
};
use super::mesh_cache::CmfdMeshCache;
use super::{
    CmfdConfig, CmfdEigenSolution, CoarseGroupMap, CpuFineGroupSweeper, Direction,
    FineGroupSweeper, SpatialPartition,
};
use crate::NeutronicsError;
use crate::eigen::{EigenConfig, EigenSolution, FvmNeutronicsSolver, MultiGroupOperator};
use crate::krylov::{dot, eisenstat_walker_tol, elapsed_ns};
use crate::sp3::TransportMode;

// - structures section                                                               - //

/// Reusable host-side workspace buffers owned across all cycles of an `odCMFD` solve.
pub(super) struct CmfdWorkspace {
    phi_work: Vec<f64>,
    q_work: Vec<f64>,
    fine_rhs: Vec<f64>,
    q_buf: Vec<f64>,
    m_buf: Vec<f64>,
    scalar_scratch: Vec<f64>,
    sweep_x: Vec<f64>,
    aj_int: Vec<f64>,
    within_values: Vec<Vec<f64>>,
    cell_bufs: CellCollapseBuffers,
    coarse_ws: CoarseSolveWorkspace,
    /// Spatial aggregation state (`CmfdConfig::spatial_block >= 2`).
    agg: Option<agg::AggState>,
}

impl CmfdWorkspace {
    // constructors
    pub(super) fn new(
        cache: &CmfdMeshCache,
        total_fine_dof: usize,
        gc: usize,
        gmres_restart: usize,
    ) -> Self {
        let nc = cache.n_cells;
        let ng = cache.n_groups;
        let nnz = cache.indices.len();
        Self {
            phi_work: vec![0.0_f64; total_fine_dof],
            q_work: vec![0.0_f64; total_fine_dof],
            fine_rhs: vec![0.0_f64; total_fine_dof],
            q_buf: vec![0.0_f64; total_fine_dof],
            m_buf: vec![0.0_f64; total_fine_dof],
            scalar_scratch: Vec::with_capacity(nc * ng),
            sweep_x: vec![0.0_f64; total_fine_dof],
            aj_int: vec![0.0_f64; cache.interior_faces.len()],
            within_values: vec![vec![0.0_f64; nnz]; gc],
            cell_bufs: CellCollapseBuffers::new(nc, ng, gc, cache.mode),
            coarse_ws: CoarseSolveWorkspace::new(nc, gc, nnz, gmres_restart),
            agg: None,
        }
    }
}

// - functions section                                                                - //

#[allow(
    clippy::too_many_arguments,
    reason = "initializes CMFD flux and fission source with pluggable fine-group sweeper"
)]
pub(super) fn initialize_cmfd_state(
    op: &MultiGroupOperator,
    dir: Direction,
    eigen_cfg: &EigenConfig,
    init_sweeps: usize,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
    fine_sweeps: &mut usize,
    fine_wall_ns: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>, f64), NeutronicsError> {
    let n = op.total_dof();
    let t0 = Instant::now();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        let mut phi = phi0.0.clone();
        let mut q = dir.apply_f(op, &phi)?;
        let q_norm = dot(&q, &q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut phi {
                *v /= q_norm;
            }
            for v in &mut q {
                *v /= q_norm;
            }
            *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
            return Ok((phi, q, k0));
        }
    }

    let mut phi = vec![0.0_f64; n];
    let dof_g = op.dof_per_group();
    for g in 0..op.n_groups {
        let g_off = g * dof_g;
        for i in 0..op.n_cells {
            match op.mode {
                TransportMode::TransportSp3 => phi[g_off + 2 * i] = 1.0,
                TransportMode::DiffusionP1 => phi[g_off + i] = 1.0,
            }
        }
    }
    let mut q = dir.apply_f(op, &phi)?;
    let q0_norm = dot(&q, &q).sqrt();
    if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "initial fission source is zero (non-fissile core)".to_string(),
        ));
    }
    for v in &mut phi {
        *v /= q0_norm;
    }
    for v in &mut q {
        *v /= q0_norm;
    }

    // `init_sweeps` fine power sweeps establish physical face currents before the first CMFD
    // solve; the last one also yields the starting Rayleigh quotient.
    let inner_cfg = (
        eisenstat_walker_tol(1.0, tol.inner_floor),
        eigen_cfg.allow_upscatter,
        eigen_cfg.max_inner,
    );
    let mut sweep_x = vec![0.0_f64; n];
    for _ in 1..init_sweeps.max(1) {
        sweeper.sweep_into(
            op,
            dir.is_adjoint(),
            &q,
            inner_cfg,
            Some(&phi),
            &mut sweep_x,
        )?;
        *fine_sweeps += 1;
        let q_new = dir.apply_f(op, &sweep_x)?;
        let qn = dot(&q_new, &q_new).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source vanished during a CMFD start sweep".to_string(),
            ));
        }
        for (dst, &src) in phi.iter_mut().zip(&sweep_x) {
            *dst = src / qn;
        }
        for (dst, &src) in q.iter_mut().zip(&q_new) {
            *dst = src / qn;
        }
    }
    sweeper.sweep_into(
        op,
        dir.is_adjoint(),
        &q,
        inner_cfg,
        Some(&phi),
        &mut sweep_x,
    )?;
    *fine_sweeps += 1;
    let mut phi_init = sweep_x;
    let mut q_init = dir.apply_f(op, &phi_init)?;
    let qq_t = dot(&q, &q_init);
    let qq = dot(&q, &q);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "initial fine sweep produced non-positive Rayleigh quotient".to_string(),
        ));
    }
    let k0 = qq_t / qq;
    let q1_norm = dot(&q_init, &q_init).sqrt();
    for v in &mut phi_init {
        *v /= q1_norm;
    }
    for v in &mut q_init {
        *v /= q1_norm;
    }
    *fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t0));
    Ok((phi_init, q_init, k0))
}

/// Executes `n_sweeps` fine-group Gauss-Seidel power sweeps with Rayleigh `k_est` updates and
/// fission-source normalization.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation fine-group sweep helper reusing workspace buffers"
)]
pub(super) fn run_fine_sweeps_ws(
    op: &MultiGroupOperator,
    dir: Direction,
    eigen_cfg: &EigenConfig,
    n_sweeps: usize,
    inner_tol: f64,
    sweeper: &mut dyn FineGroupSweeper,
    phi: &mut [f64],
    q: &mut [f64],
    ws: &mut CmfdWorkspace,
    k_est: &mut f64,
) -> Result<(), NeutronicsError> {
    let total = phi.len();
    for _ in 0..n_sweeps.max(1) {
        let inv_k = 1.0 / *k_est;
        for (dst, &qi) in ws.fine_rhs.iter_mut().zip(q.iter()) {
            *dst = inv_k * qi;
        }
        sweeper.sweep_into(
            op,
            dir.is_adjoint(),
            &ws.fine_rhs,
            (inner_tol, eigen_cfg.allow_upscatter, eigen_cfg.max_inner),
            Some(phi),
            &mut ws.sweep_x[..total],
        )?;
        let phi_new = &ws.sweep_x[..total];
        dir.apply_f_into(op, phi_new, &mut ws.scalar_scratch, &mut ws.q_buf)?;
        let qq = dot(q, q);
        let qq_t = dot(q, &ws.q_buf);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fine-group sweep produced non-positive Rayleigh quotient".to_string(),
            ));
        }
        *k_est *= qq_t / qq;
        let qn = dot(&ws.q_buf, &ws.q_buf).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed during CMFD fine sweep".to_string(),
            ));
        }
        let inv_qn = 1.0 / qn;
        for (dst, &src) in phi.iter_mut().zip(phi_new) {
            *dst = src * inv_qn;
        }
        for (dst, &src) in q.iter_mut().zip(&ws.q_buf) {
            *dst = src * inv_qn;
        }
    }
    Ok(())
}

/// Collapses XS, assembles and solves the coarse `CMFD` problem, and applies damped prolongation
/// into `ws.phi_work`; returns `(k_coarse, prolonged)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation coarse CMFD step and multiplicative prolongation helper"
)]
pub(super) fn apply_cmfd_coarse_step_ws(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
    coarse_tol: f64,
    coarse_max_outer: usize,
    omega: f64,
    k: f64,
    phi: &[f64],
    ws: &mut CmfdWorkspace,
) -> (f64, bool) {
    let nc = cache.n_cells;
    let gc = group_map.n_coarse;
    collapse_cell_xs_into(
        cache,
        xs,
        phi,
        group_map,
        cmfd_cfg.flux_floor,
        &mut ws.cell_bufs,
    );
    if let Some(state) = ws.agg.as_mut() {
        ws.phi_work.copy_from_slice(phi);
        return agg::apply_agg_coarse_step(
            state,
            cache,
            &ws.cell_bufs,
            op,
            group_map,
            cmfd_cfg,
            (coarse_tol, coarse_max_outer),
            (omega, k),
            phi,
            &mut ws.phi_work,
        );
    }
    for (c, &gs_ge) in group_map.coarse_bounds.iter().enumerate() {
        assemble_coarse_group_within_into(
            cache,
            &ws.cell_bufs,
            phi,
            c,
            gs_ge,
            gc,
            cmfd_cfg.od_damping,
            None,
            &mut ws.aj_int,
            &mut ws.within_values[c],
            None,
        );
    }

    let Some(ilu_plan) = cache.ilu_plan.as_ref() else {
        return (k, false);
    };
    let view = CoarseOpView {
        n_cells: nc,
        n_coarse: gc,
        indptr: &cache.indptr,
        indices: &cache.indices,
        diag_slots: &cache.diag_slots,
        plan: ilu_plan,
        cell_volumes: &cache.cell_volumes,
        within: CoarseWithin::Slices(&ws.within_values),
        sig_s_offdiag: &ws.cell_bufs.sig_s_offdiag,
        has_upscatter: ws.cell_bufs.has_upscatter,
        nu_sig_f: &ws.cell_bufs.nu_sig_f,
        chi: &ws.cell_bufs.chi,
    };

    ws.phi_work.copy_from_slice(phi);
    if let Ok((k_c, _)) = solve_coarse_eigenvalue_ws(
        &view,
        k,
        &ws.cell_bufs.phi_c_raw,
        coarse_tol,
        coarse_max_outer,
        true,
        cmfd_cfg.coarse_max_inner,
        cmfd_cfg.coarse_gmres_restart,
        &mut ws.coarse_ws,
    ) && prolong_multiplicative(
        op,
        group_map,
        &ws.cell_bufs.phi_c_raw,
        &ws.coarse_ws.c_phi[..gc * nc],
        cmfd_cfg,
        omega,
        &mut ws.phi_work,
    ) {
        return (k_c, true);
    }
    (k, false)
}

/// Falls back to CPU [`FvmNeutronicsSolver`] Wielandt iteration seeded with the best `CMFD` iterate.
pub(super) fn wielandt_fallback_solution(
    op: &MultiGroupOperator,
    (dir, keff_fwd): (Direction, Option<f64>),
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    best_phi: Vec<f64>,
    best_k: f64,
    counts: (usize, usize, u64, u64),
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let (cmfd_cycles, fine_sweeps, cmfd_wall_ns, mut fine_wall_ns) = counts;
    let t_fb = Instant::now();
    let fb_solver = FvmNeutronicsSolver::new(op.mode, *eigen_cfg);
    let guess = Some((&FluxVec(best_phi), best_k));
    let sol = match dir {
        Direction::Forward => fb_solver.solve_eigenvalue_with_guess(op, tol, guess)?,
        Direction::Adjoint => {
            fb_solver.solve_adjoint_with_guess(op, keff_fwd, tol, guess)?
        }
    };
    fine_wall_ns = fine_wall_ns.saturating_add(elapsed_ns(t_fb));
    Ok(CmfdEigenSolution {
        solution: sol,
        cmfd_cycles,
        fine_sweeps,
        cmfd_wall_ns,
        fine_wall_ns,
    })
}

/// Computes relative max-norm flux delta and L2 fission-source delta between consecutive cycles.
pub(super) fn step_deltas(
    phi_new: &[f64],
    phi_old: &[f64],
    q_new: &[f64],
    q_old: &[f64],
) -> (f64, f64) {
    const DELTA_BLK: usize = 16_384;
    let (phi_max_raw, diff_max) = if phi_new.len() >= 65_536 {
        phi_new
            .par_chunks(DELTA_BLK)
            .zip(phi_old.par_chunks(DELTA_BLK))
            .map(|(a, b)| {
                let mut pm = 0.0_f64;
                let mut dm = 0.0_f64;
                for (&x, &y) in a.iter().zip(b) {
                    pm = pm.max(x.abs());
                    dm = dm.max((x - y).abs());
                }
                (pm, dm)
            })
            .reduce(|| (0.0_f64, 0.0_f64), |u, v| (u.0.max(v.0), u.1.max(v.1)))
    } else {
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        for (&x, &y) in phi_new.iter().zip(phi_old) {
            pm = pm.max(x.abs());
            dm = dm.max((x - y).abs());
        }
        (pm, dm)
    };
    let dphi = diff_max / phi_max_raw.max(1.0e-30);
    let dq_sq = if q_new.len() >= 65_536 {
        let partial: Vec<f64> = q_new
            .par_chunks(DELTA_BLK)
            .zip(q_old.par_chunks(DELTA_BLK))
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| {
                        let d = x - y;
                        d * d
                    })
                    .sum::<f64>()
            })
            .collect();
        partial.into_iter().sum::<f64>()
    } else {
        q_new
            .iter()
            .zip(q_old)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
    };
    (dphi, dq_sq.sqrt())
}

/// Validates `tol`, `xs`/`op` dimensions, upscatter consistency, and positive `CMFD` loop limits.
pub(super) fn validate_cmfd_inputs(
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(), NeutronicsError> {
    validate_eigen_tol(tol)?;
    if op.n_cells != xs.n_cells || op.n_groups != xs.n_groups {
        return Err(NeutronicsError::InvalidInput(
            "MultiGroupOperator dimensions do not match MacroXsField".to_string(),
        ));
    }
    if op.has_upscatter && !eigen_cfg.allow_upscatter {
        return Err(NeutronicsError::InvalidInput(
            "nonzero thermal upscatter present while allow_upscatter=false".to_string(),
        ));
    }
    if cmfd_cfg.fine_sweeps_per_cycle == 0 || cmfd_cfg.max_cycles == 0 {
        return Err(NeutronicsError::InvalidInput(
            "CmfdConfig requires fine_sweeps_per_cycle >= 1 and max_cycles >= 1"
                .to_string(),
        ));
    }
    Ok(())
}

// - structures section                                                               - //

/// Mutable outer-cycle state, adaptive damping ladder, best-iterate checkpoint, and wall timers.
pub(super) struct CmfdCycleState {
    phi: Vec<f64>,
    q: Vec<f64>,
    k: f64,
    outer_rel: f64,
    /// Prolongation relaxation `2^-omega_level` (`C28` ladder, `omega_level <= 3`).
    omega: f64,
    omega_level: u8,
    inner_tighten: f64,
    prev_dq: f64,
    stall_count: usize,
    best_k: f64,
    best_phi: Vec<f64>,
    best_dq: f64,
    /// `cmfd_cycles` at the last `best_dq` improvement (no-progress fallback trigger).
    best_cycle: usize,
    /// Lowest residual of a failed convergence check (see `restart_progress_on_failed_check`).
    best_check_res: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    cmfd_wall_ns: u64,
    fine_wall_ns: u64,
}

// - functions section                                                                - //

/// Selects adaptive `(coarse_tol, coarse_max_outer)` from the current fine outer residual.
#[allow(
    clippy::too_many_arguments,
    reason = "internal single CMFD cycle execution helper reusing workspace"
)]
pub(super) fn coarse_adaptive_schedule(
    outer_rel: f64,
    fiss_tol: f64,
    configured_max_outer: usize,
) -> (f64, usize) {
    let min_coarse_tol = (fiss_tol * 0.05).min(1.0e-3);
    if outer_rel > 1.0e-3 {
        let ct = (outer_rel * 0.1).clamp(min_coarse_tol, 1.0e-3);
        let cap = if outer_rel > 1.0e-1 {
            8_usize
        } else if outer_rel > 1.0e-2 {
            10_usize
        } else {
            12_usize
        };
        (ct, cap.min(configured_max_outer.max(1)))
    } else {
        let ct = (outer_rel * 0.05).clamp(min_coarse_tol, 1.0e-4);
        (ct, configured_max_outer.max(1))
    }
}

/// Recomputes and normalizes `q_work = F phi_work` after a prolonged coarse update (reverting to
/// `st.phi`/`st.q` if the fission source norm collapses).
pub(super) fn update_prolonged_fission_source(
    op: &MultiGroupOperator,
    dir: Direction,
    k_est: &mut f64,
    prolonged: bool,
    st: &CmfdCycleState,
    ws: &mut CmfdWorkspace,
) -> Result<(), NeutronicsError> {
    if prolonged {
        dir.apply_f_into(op, &ws.phi_work, &mut ws.scalar_scratch, &mut ws.q_buf)?;
        let qn = dot(&ws.q_buf, &ws.q_buf).sqrt();
        if qn > 1.0e-30 && qn.is_finite() {
            let inv_qn = 1.0 / qn;
            if ws.phi_work.len() >= 65_536 {
                ws.phi_work.par_chunks_mut(16_384).for_each(|c| {
                    for v in c {
                        *v *= inv_qn;
                    }
                });
                ws.q_work
                    .par_chunks_mut(16_384)
                    .zip(ws.q_buf.par_chunks(16_384))
                    .for_each(|(dst_c, src_c)| {
                        for (dst, &src) in dst_c.iter_mut().zip(src_c) {
                            *dst = src * inv_qn;
                        }
                    });
            } else {
                for v in &mut ws.phi_work {
                    *v *= inv_qn;
                }
                for (dst, &src) in ws.q_work.iter_mut().zip(&ws.q_buf) {
                    *dst = src * inv_qn;
                }
            }
            return Ok(());
        }
        *k_est = st.k;
    }
    ws.phi_work.copy_from_slice(&st.phi);
    ws.q_work.copy_from_slice(&st.q);
    Ok(())
}

/// Executes one full `odCMFD` cycle (coarse step, prolongation, fine sweeps, damping update, and
/// convergence gate); returns `Some(solution)` on convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "internal CMFD outer cycle step taking workspace, cycle state, and fine sweeper"
)]
pub(super) fn run_one_cmfd_cycle(
    cache: &CmfdMeshCache,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    group_map: &CoarseGroupMap,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    cycle: usize,
    sweeper: &mut dyn FineGroupSweeper,
    st: &mut CmfdCycleState,
    ws: &mut CmfdWorkspace,
) -> Result<Option<CmfdEigenSolution>, NeutronicsError> {
    let t_cmfd = Instant::now();
    let (coarse_tol, coarse_max_outer) =
        coarse_adaptive_schedule(st.outer_rel, tol.fiss_tol, cmfd_cfg.coarse_max_outer);

    let (mut k_est, prolonged) = apply_cmfd_coarse_step_ws(
        cache,
        xs,
        op,
        group_map,
        cmfd_cfg,
        coarse_tol,
        coarse_max_outer,
        st.omega,
        st.k,
        &st.phi,
        ws,
    );
    st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(elapsed_ns(t_cmfd));
    st.cmfd_cycles += 1;

    let dir = cache.direction();
    let t_fine = Instant::now();
    update_prolonged_fission_source(op, dir, &mut k_est, prolonged, st, ws)?;
    // Never below `1e-13`: the within-group PCG cannot certify a tighter relative residual on large
    // meshes (the Wielandt Eisenstat-Walker forcing uses the same floor in Verification Mode).
    let eff_inner_floor = (tol.inner_floor.min(1.0e-3) * st.inner_tighten).max(1.0e-13);
    let inner_tol = if st.outer_rel > 1.0e-3 {
        (0.05 * st.outer_rel).clamp(eff_inner_floor, 5.0e-3)
    } else {
        (0.02 * st.outer_rel * st.inner_tighten).clamp(eff_inner_floor, 1.0e-3)
    };
    let mut phi_work = std::mem::take(&mut ws.phi_work);
    let mut q_work = std::mem::take(&mut ws.q_work);
    run_fine_sweeps_ws(
        op,
        dir,
        eigen_cfg,
        cmfd_cfg.fine_sweeps_per_cycle,
        inner_tol,
        sweeper,
        &mut phi_work,
        &mut q_work,
        ws,
        &mut k_est,
    )?;
    ws.phi_work = phi_work;
    ws.q_work = q_work;
    st.fine_sweeps += cmfd_cfg.fine_sweeps_per_cycle;

    let dk = (k_est - st.k).abs();
    let (dphi, dq) = step_deltas(&ws.phi_work, &st.phi, &ws.q_work, &st.q);

    st.k = k_est;
    std::mem::swap(&mut st.phi, &mut ws.phi_work);
    std::mem::swap(&mut st.q, &mut ws.q_work);
    st.outer_rel = dq.max(dphi);

    if dq < st.best_dq {
        st.best_dq = dq;
        st.best_k = st.k;
        st.best_phi.copy_from_slice(&st.phi);
        st.best_cycle = progress_best_cycle(st.best_cycle, st.cmfd_cycles, true);
    }

    // Converged only on a cycle that applied the full prolongation (`C28`): right after a damped
    // (`omega < 1`) cycle of an alternating iteration the step is small while the error the next
    // full step exposes is not (`919`-hexagon `Hex1`: flux `L2` error `1.9e-8` vs `5e-9`).
    if damping_accepts_convergence(st.omega_level)
        && dk < tol.k_tol
        && dphi < tol.flux_tol.max(1.0e-12)
        && dq < tol.fiss_tol.max(1.0e-12)
    {
        let res = fine_eigen_residual_ws(
            op,
            dir,
            st.k,
            &st.phi,
            &st.q,
            &mut ws.scalar_scratch,
            &mut ws.m_buf,
        )?;
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
        if res < tol.fiss_tol.max(CMFD_RESIDUAL_FLOOR) {
            canonicalize_sign(op, &mut st.phi);
            return Ok(Some(CmfdEigenSolution {
                solution: EigenSolution {
                    keff: st.k,
                    flux: FluxVec(std::mem::take(&mut st.phi)),
                    outer_iters: st.cmfd_cycles,
                    residual: res,
                },
                cmfd_cycles: st.cmfd_cycles,
                fine_sweeps: st.fine_sweeps,
                cmfd_wall_ns: st.cmfd_wall_ns,
                fine_wall_ns: st.fine_wall_ns,
            }));
        }
        st.inner_tighten = (st.inner_tighten * 0.1).max(1.0e-3);
        st.outer_rel = res.min(st.outer_rel);
        restart_progress_on_failed_check(
            res,
            &mut st.best_check_res,
            &mut st.best_dq,
            &mut st.best_cycle,
            st.cmfd_cycles,
        );
    } else {
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
    }

    // `C28` damping ladder: a spike halves `omega` (floor `1/8`), every other cycle doubles it back
    // (cap `1`). A halving that persisted kept `919`-hexagon `Hex1` 1G-CMFD at `omega = 0.5` for 73
    // of its 82 cycles (contraction `0.83`); restoring alternates `1 / 0.5` there (42 cycles).
    let spike = cycle >= 1 && dq > 2.5 * st.prev_dq && dq > 10.0 * tol.fiss_tol;
    if spike {
        st.stall_count += 1;
    } else {
        st.stall_count = 0;
    }
    st.omega_level = damping_level_next(st.omega_level, spike);
    st.omega = damping_omega(st.omega_level);
    st.prev_dq = dq;
    Ok(None)
}

// - constants section                                                                - //

/// Smallest certifiable fine eigen-residual: the Wielandt acceptance floor
/// (`10 * max(fiss_tol, 1e-12)` at Verification Mode `fiss_tol = 1e-12`), below which the residual
/// of a converged eigenpair is round-off on `O(1e5)`-cell meshes.
pub(super) const CMFD_RESIDUAL_FLOOR: f64 = 1.0e-11;

/// Cycles without a new best fission-source change after which a CMFD solve hands over to the
/// Wielandt fallback (restored prolongation can alternate without ever reaching 3 stalls in a row).
pub(super) const CMFD_NO_PROGRESS_CYCLES: usize = 12;

// - functions section                                                                - //

/// Restarts the no-progress record after a failed convergence check that reached a new lowest
/// residual.
///
/// The deltas that admitted the check measured how far the iterate moved, not how far it is from
/// the solution: the first cycle of a near-converged warm start runs inner solves loose enough to
/// leave the iterate in place (`dq = 2.4e-16` at a residual of `4.5e-7`, `spx-bench` coupled
/// steady state). Kept as the best fission-source change, that round-off would never be beaten by
/// the converging cycles that follow (`dq ~ 1e-12`), and the solve would hand over to the Wielandt
/// fallback after `CMFD_NO_PROGRESS_CYCLES`. A falling check residual is progress in its own right;
/// a residual stuck at a floor above the gate sets no new low, so the record is left alone and the
/// fallback still fires.
pub(super) fn restart_progress_on_failed_check(
    res: f64,
    best_check_res: &mut f64,
    best_dq: &mut f64,
    best_cycle: &mut usize,
    cmfd_cycles: usize,
) {
    if failed_check_restarts(res, *best_check_res) {
        *best_check_res = res;
        *best_dq = f64::INFINITY;
        *best_cycle = progress_best_cycle(*best_cycle, cmfd_cycles, true);
    }
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem using 1-group or 2-group `odCMFD`
/// acceleration alternating with `1..2` fine-group Gauss-Seidel transport sweeps.
///
/// Guarantees exact fixed-point preservation (`||M Phi - (1/k) F Phi||_2 / ||F Phi||_2 <
/// max(tol.fiss_tol, 1e-11)` and `|Delta k| < tol.k_tol`), with under-relaxation and Wielandt
/// fallback if CMFD stalls. With `CmfdConfig::spatial_block >= 2` the coarse problem lives on
/// aggregated nodes (same fixed point, far smaller coarse solves).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, core is non-fissile, or convergence is not achieved.
pub fn solve_eigenvalue_cmfd(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let _span = tracing::debug_span!(
        "solve_eigenvalue_cmfd",
        cells = mesh.num_cells(),
        groups = xs.n_groups
    )
    .entered();
    let mut cpu = CpuFineGroupSweeper::new();
    solve_eigenvalue_cmfd_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, &mut cpu,
    )
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem using 1-group or 2-group `odCMFD`
/// acceleration with a pluggable [`FineGroupSweeper`] (`CpuFineGroupSweeper` or CUDA GPU BSR PCG).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, core is non-fissile, or convergence is not achieved.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd with a pluggable FineGroupSweeper"
)]
pub fn solve_eigenvalue_cmfd_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Forward,
        keff_fwd: None,
    };
    solve_cmfd_impl(&problem, eigen_cfg, cmfd_cfg, tol, guess, None, sweeper)
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem with `1G`/`2G` `odCMFD` over
/// an explicit [`SpatialPartition`] (`C33`, e.g. assembly-level coarse nodes on
/// [`atome_mesh::PinCutoutHexZMesh`]).
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation, partition mismatches `op.n_cells`, or solve
/// does not converge.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd with a C33 SpatialPartition"
)]
pub fn solve_eigenvalue_cmfd_partitioned(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_eigenvalue_cmfd_partitioned_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, guess, partition, &mut cpu,
    )
}

/// Solves the multi-group `SP3` or `P1` forward eigenvalue problem with `odCMFD` over a `C33`
/// [`SpatialPartition`] using a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] if inputs fail validation or convergence is not achieved.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd_with_sweeper with a C33 SpatialPartition"
)]
pub fn solve_eigenvalue_cmfd_partitioned_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Forward,
        keff_fwd: None,
    };
    solve_cmfd_impl(
        &problem,
        eigen_cfg,
        cmfd_cfg,
        tol,
        guess,
        Some(partition),
        sweeper,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` with the same `odCMFD`
/// machinery, run on the transposed problem (adjoint group sweeps, `F^T` sources, coarse tables
/// collapsed from `S_0^T` with `chi` and `nu_sig_f` swapped; see `Direction`).
///
/// The fixed point is the exact discrete adjoint of [`FvmNeutronicsSolver::solve_adjoint_with_guess`]:
/// acceptance needs `||M^T phi* - (1/k) F^T phi*||_2 / ||F^T phi*||_2 < max(fiss_tol, 1e-11)` at the
/// adjoint's tightened tolerances, and `|k* - keff_fwd| < min(10 k_tol, 1e-7)` when `keff_fwd` is
/// given. Operators whose within-group blocks are not self-adjoint (the face currents the coarse
/// problem matches would then differ from the rows of `M^T`) go straight to the Wielandt adjoint.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd plus the forward eigenvalue gate"
)]
pub fn solve_adjoint_cmfd(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_adjoint_cmfd_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, &mut cpu,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` using `odCMFD` acceleration
/// with a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd with a pluggable FineGroupSweeper"
)]
pub fn solve_adjoint_cmfd_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    solve_adjoint_cmfd_inner(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, None, sweeper,
    )
}

/// Solves the discrete algebraic adjoint `M^T phi* = (1/k) F^T phi*` using `odCMFD` over a `C33`
/// [`SpatialPartition`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd with a C33 SpatialPartition"
)]
pub fn solve_adjoint_cmfd_partitioned(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut cpu = CpuFineGroupSweeper::new();
    solve_adjoint_cmfd_partitioned_with_sweeper(
        mesh, xs, op, eigen_cfg, cmfd_cfg, tol, keff_fwd, guess, partition, &mut cpu,
    )
}

/// Solves the discrete algebraic adjoint using `odCMFD` over a `C33` [`SpatialPartition`] with
/// a pluggable [`FineGroupSweeper`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, non-convergence, or an adjoint eigenvalue mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd_with_sweeper with a C33 SpatialPartition"
)]
pub fn solve_adjoint_cmfd_partitioned_with_sweeper(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    solve_adjoint_cmfd_inner(
        mesh,
        xs,
        op,
        eigen_cfg,
        cmfd_cfg,
        tol,
        keff_fwd,
        guess,
        Some(partition),
        sweeper,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared adjoint CMFD driver supporting optional C33 SpatialPartition"
)]
fn solve_adjoint_cmfd_inner(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    validate_eigen_tol(tol)?;
    let eff_tol = EigenTol {
        k_tol: tol.k_tol.min(1.0e-9),
        flux_tol: tol.flux_tol.min(1.0e-8),
        fiss_tol: tol.fiss_tol.min(1.0e-9),
        inner_floor: tol.inner_floor.min(1.0e-11),
    };
    if !op.within_group_self_adjoint()? {
        let t0 = Instant::now();
        let sol = FvmNeutronicsSolver::new(op.mode, *eigen_cfg)
            .solve_adjoint_with_guess(op, keff_fwd, tol, guess)?;
        return Ok(CmfdEigenSolution {
            solution: sol,
            cmfd_cycles: 0,
            fine_sweeps: 0,
            cmfd_wall_ns: 0,
            fine_wall_ns: elapsed_ns(t0),
        });
    }
    let problem = CmfdProblem {
        mesh,
        xs,
        op,
        dir: Direction::Adjoint,
        keff_fwd,
    };
    let sol = solve_cmfd_impl(
        &problem, eigen_cfg, cmfd_cfg, &eff_tol, guess, partition, sweeper,
    )?;
    let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
    if let Some(kf) = keff_fwd
        && (sol.solution.keff - kf).abs() >= k_gate
    {
        return Err(NeutronicsError::NonConverged(format!(
            "CMFD discrete adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
            sol.solution.keff
        )));
    }
    Ok(sol)
}

// - structures section                                                               - //

/// The eigenproblem one CMFD solve works on.
pub(super) struct CmfdProblem<'a> {
    mesh: &'a dyn GeometryEngine,
    xs: &'a MacroXsField,
    op: &'a MultiGroupOperator,
    dir: Direction,
    /// Forward eigenvalue passed on to the adjoint Wielandt fallback's gate.
    keff_fwd: Option<f64>,
}

// - functions section                                                                - //

pub(super) fn solve_cmfd_impl(
    problem: &CmfdProblem<'_>,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    sweeper: &mut dyn FineGroupSweeper,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let &CmfdProblem {
        mesh,
        xs,
        op,
        dir,
        keff_fwd,
    } = problem;
    validate_cmfd_inputs(xs, op, eigen_cfg, cmfd_cfg, tol)?;
    let group_map = CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?;
    let cache =
        CmfdMeshCache::build(mesh, xs, op.mode, &group_map, dir, op.cell_pattern())?;
    let mut ws = CmfdWorkspace::new(
        &cache,
        op.total_dof(),
        group_map.n_coarse,
        cmfd_cfg.coarse_gmres_restart,
    );
    if let Some(part) = partition {
        ws.agg = Some(agg::AggState::build(
            mesh,
            &cache,
            group_map.n_coarse,
            agg::SpatialAgg::from_partition(part.clone(), cache.n_cells)?,
            cmfd_cfg.coarse_gmres_restart,
        )?);
    } else if cmfd_cfg.spatial_block > 1 {
        ws.agg = Some(agg::AggState::build(
            mesh,
            &cache,
            group_map.n_coarse,
            agg::SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block)?,
            cmfd_cfg.coarse_gmres_restart,
        )?);
    }

    let mut fine_sweeps = 0_usize;
    let mut fine_wall_ns = 0_u64;
    let (phi, q, k) = initialize_cmfd_state(
        op,
        dir,
        eigen_cfg,
        cmfd_cfg.init_sweeps,
        tol,
        guess,
        sweeper,
        &mut fine_sweeps,
        &mut fine_wall_ns,
    )?;

    let mut st = CmfdCycleState {
        best_k: k,
        best_phi: phi.clone(),
        phi,
        q,
        k,
        outer_rel: 1.0,
        omega: damping_omega(0),
        omega_level: 0,
        inner_tighten: 1.0,
        prev_dq: f64::INFINITY,
        stall_count: 0,
        best_dq: f64::INFINITY,
        best_cycle: 0,
        best_check_res: f64::INFINITY,
        cmfd_cycles: 0,
        fine_sweeps,
        cmfd_wall_ns: 0,
        fine_wall_ns,
    };

    for cycle in 0..cmfd_cfg.max_cycles {
        if let Some(sol) = run_one_cmfd_cycle(
            &cache, xs, op, &group_map, eigen_cfg, cmfd_cfg, tol, cycle, sweeper,
            &mut st, &mut ws,
        )? {
            return Ok(sol);
        }
        let stalled = no_progress(st.cmfd_cycles, st.best_cycle, CMFD_NO_PROGRESS_CYCLES);
        if cmfd_cfg.allow_wielandt_fallback && (st.stall_count >= 3 || stalled) {
            return wielandt_fallback_solution(
                op,
                (dir, keff_fwd),
                eigen_cfg,
                tol,
                st.best_phi,
                st.best_k,
                (
                    st.cmfd_cycles,
                    st.fine_sweeps,
                    st.cmfd_wall_ns,
                    st.fine_wall_ns,
                ),
            );
        }
    }

    if cmfd_cfg.allow_wielandt_fallback {
        return wielandt_fallback_solution(
            op,
            (dir, keff_fwd),
            eigen_cfg,
            tol,
            st.best_phi,
            st.best_k,
            (
                st.cmfd_cycles,
                st.fine_sweeps,
                st.cmfd_wall_ns,
                st.fine_wall_ns,
            ),
        );
    }

    Err(NeutronicsError::NonConverged(format!(
        "CMFD eigensolver did not converge in {} cycles (last k={})",
        cmfd_cfg.max_cycles, st.k
    )))
}
