//! Batched resident `odCMFD` (M8c Phase 2): `B` replicas of one mesh solved in lockstep.
//!
//! Each replica (lane) is the single-core problem of [`super::solve_eigenvalue_cmfd_resident`]
//! with its own cross sections, operator and warm start; the replicas share the mesh and the node
//! layout. The driver keeps every lane's cycle state, aggregation and CPU node solve, exactly as
//! the single-lane driver does, and asks a [`BatchedResidentBackend`] for the fine-level work of
//! all active lanes at once: one restriction, one prolongation, one sweep, one delta reduction
//! per cycle for the whole batch, with an active-lane mask. A lane leaves the batch when it
//! converges (its flux is downloaded), or stalls (it finishes with the CPU Wielandt fallback).
//!
//! The per-lane decisions are those of the single-lane cycle, operation for operation, so with
//! [`HostBatchedBackend`] (one host resident backend per lane) every lane reproduces its
//! independent single-lane solve bit for bit: that is the parity gate the device batched backend
//! is held to.

use rayon::prelude::*;

use super::{
    AggState, CMFD_NO_PROGRESS_CYCLES, CMFD_RESIDUAL_FLOOR, CmfdConfig, CmfdEigenSolution,
    CmfdMeshCache, CoarseGroupMap, CoarseRestriction, Direction, EigenConfig, EigenSolution,
    EigenTol, FluxVec, GeometryEngine, HostResidentBackend, HostRestrict, Instant, MacroXsField,
    MultiGroupOperator, ResidentBuffers, ResidentCmfdBackend, ResidentProblem, ResidentState,
    ResidentTables, SolverErr, SpatialAgg, build_tables, canonicalize_sign,
    coarse_adaptive_schedule, coarse_solve_state, damping_accepts_convergence, damping_level_next,
    damping_omega, eisenstat_walker_tol, elapsed_ns, no_progress, node_prolong_ratios,
    progress_best_cycle, resident_cmfd_unsupported, restart_progress_on_failed_check,
    validate_cmfd_inputs, wielandt_fallback_solution,
};

/// Inner-solve settings of one lane: relative tolerance, upscatter allowed, inner iteration cap.
pub type InnerCfg = (f64, bool, usize);

/// Fine-level work of a batch of resident CMFD lanes. Every method acts on the lanes whose
/// `mask` entry is `true` and leaves the others untouched; per-lane results of masked-out lanes
/// are unspecified.
pub trait BatchedResidentBackend {
    /// Number of lanes.
    fn lanes(&self) -> usize;

    /// Warm start of `lane` from `phi`; `false` when it cannot be used (flat start instead).
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, SolverErr>;

    /// Flat start of the masked lanes.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), SolverErr>;

    /// One start-up sweep of the masked lanes; returns each lane's Rayleigh `k` when `rayleigh`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, SolverErr>;

    /// Restriction of the masked lanes' work iterates into `outs` (`hosts` are the lanes' host
    /// views, for backends that restrict on the host).
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn restrict(
        &mut self,
        mask: &[bool],
        hosts: &[HostRestrict<'_>],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), SolverErr>;

    /// Prolongation of each masked lane by its node ratios (`None`: copy); returns whether each
    /// lane's fission source could be normalized.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, SolverErr>;

    /// One fine sweep of every masked lane, updating its `k`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), SolverErr>;

    /// `(dphi, dq)` of each masked lane's work iterate against its committed one.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, SolverErr>;

    /// Commits the masked lanes' work iterates.
    fn commit(&mut self, mask: &[bool]);

    /// Saves the masked lanes' committed iterates as their best.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn save_best(&mut self, mask: &[bool]) -> Result<(), SolverErr>;

    /// Fine eigen-residual of each masked lane at its `k`.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn residual(&mut self, mask: &[bool], k: &[f64]) -> Result<Vec<f64>, SolverErr>;

    /// Downloads `lane`'s committed (or best) flux.
    ///
    /// # Errors
    /// Returns [`SolverErr`] on a backend failure.
    fn download(&mut self, lane: usize, best: bool, out: &mut [f64]) -> Result<(), SolverErr>;
}

/// [`BatchedResidentBackend`] over one [`HostResidentBackend`] per lane: the CPU reference of
/// device batched backends (every lane bit for bit its single-lane solve).
pub struct HostBatchedBackend<'a> {
    lanes: Vec<HostResidentBackend<'a>>,
}

impl<'a> HostBatchedBackend<'a> {
    /// One host backend per `(operator, tables)` lane.
    #[must_use]
    pub fn new(ops: &[&'a MultiGroupOperator], tables: &[ResidentTables<'_>]) -> Self {
        Self {
            lanes: ops
                .iter()
                .zip(tables)
                .map(|(op, t)| HostResidentBackend::new(op, t))
                .collect(),
        }
    }
}

impl BatchedResidentBackend for HostBatchedBackend<'_> {
    fn lanes(&self) -> usize {
        self.lanes.len()
    }

    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, SolverErr> {
        self.lanes[lane].init_warm(phi)
    }

    fn init_flat(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        for (b, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            b.init_flat()?;
        }
        Ok(())
    }

    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, SolverErr> {
        let mut k = vec![0.0_f64; self.lanes.len()];
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                k[l] = b.init_sweep(inner[l], rayleigh)?;
            }
        }
        Ok(k)
    }

    fn restrict(
        &mut self,
        mask: &[bool],
        hosts: &[HostRestrict<'_>],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), SolverErr> {
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                b.restrict(&hosts[l], &mut outs[l])?;
            }
        }
        Ok(())
    }

    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, SolverErr> {
        let mut out = vec![false; self.lanes.len()];
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = b.prolong_work(ratios[l])?;
            }
        }
        Ok(out)
    }

    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), SolverErr> {
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                b.sweep_work(&mut k[l], inner[l])?;
            }
        }
        Ok(())
    }

    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, SolverErr> {
        let mut out = vec![(0.0, 0.0); self.lanes.len()];
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = b.deltas()?;
            }
        }
        Ok(out)
    }

    fn commit(&mut self, mask: &[bool]) {
        for (b, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            b.commit();
        }
    }

    fn save_best(&mut self, mask: &[bool]) -> Result<(), SolverErr> {
        for (b, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            b.save_best()?;
        }
        Ok(())
    }

    fn residual(&mut self, mask: &[bool], k: &[f64]) -> Result<Vec<f64>, SolverErr> {
        let mut out = vec![f64::INFINITY; self.lanes.len()];
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = b.residual(k[l])?;
            }
        }
        Ok(out)
    }

    fn download(&mut self, lane: usize, best: bool, out: &mut [f64]) -> Result<(), SolverErr> {
        self.lanes[lane].download(best, out)
    }
}

/// One lane of a batched solve: its cross sections, operator and optional warm start.
#[derive(Clone, Copy)]
pub struct BatchMember<'a> {
    /// Cross sections of the lane.
    pub xs: &'a MacroXsField,
    /// Assembled operator of the lane (same mesh and pattern for every lane).
    pub op: &'a MultiGroupOperator,
    /// Warm start `(flux, k)`.
    pub guess: Option<(&'a FluxVec, f64)>,
}

/// Per-lane bookkeeping of the batched driver.
struct Lane<'a> {
    p: ResidentProblem<'a>,
    agg: AggState,
    bufs: ResidentBuffers,
    st: ResidentState,
}

fn new_state() -> ResidentState {
    ResidentState {
        k: 1.0,
        outer_rel: 1.0,
        omega_level: 0,
        inner_tighten: 1.0,
        prev_dq: f64::INFINITY,
        stall_count: 0,
        best_dq: f64::INFINITY,
        best_k: 1.0,
        best_cycle: 0,
        best_check_res: f64::INFINITY,
        cmfd_cycles: 0,
        fine_sweeps: 0,
        cmfd_wall_ns: 0,
        fine_wall_ns: 0,
    }
}

/// Inner settings of a lane's cycle (the single-lane cycle's Eisenstat–Walker schedule).
fn cycle_inner_cfg(st: &ResidentState, tol: &EigenTol, eigen_cfg: &EigenConfig) -> InnerCfg {
    let eff_inner_floor = (tol.inner_floor.min(1.0e-3) * st.inner_tighten).max(1.0e-13);
    let inner_tol = if st.outer_rel > 1.0e-3 {
        (0.05 * st.outer_rel).clamp(eff_inner_floor, 5.0e-3)
    } else {
        (0.02 * st.outer_rel * st.inner_tighten).clamp(eff_inner_floor, 1.0e-3)
    };
    (inner_tol, eigen_cfg.allow_upscatter, eigen_cfg.max_inner)
}

/// The node half of a lane's cycle after its restriction: CPU node solve and prolongation
/// ratios (`(k_est, prolonged)`, as the single-lane cycle without a device node solver).
fn lane_coarse_half(lane: &mut Lane<'_>, cmfd_cfg: &CmfdConfig, tol: &EigenTol) -> (f64, bool) {
    let Lane { p, agg, bufs, st } = lane;
    let sched = coarse_adaptive_schedule(st.outer_rel, tol.fiss_tol, cmfd_cfg.coarse_max_outer);
    agg.load_restriction(&bufs.restriction);
    let Some(k_c) = coarse_solve_state(agg, p.group_map, cmfd_cfg, sched, st.k) else {
        return (st.k, false);
    };
    let omega = damping_omega(st.omega_level);
    if node_prolong_ratios(
        &p.cache.cell_volumes,
        agg.spatial_agg(),
        agg.node_fluxes(),
        cmfd_cfg,
        omega,
        &mut bufs.ratio,
    ) {
        (k_c, true)
    } else {
        (st.k, false)
    }
}

/// CPU Wielandt fallback of a stalled lane from its best iterate.
fn lane_fallback<B: BatchedResidentBackend>(
    lane: &Lane<'_>,
    l: usize,
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    backend: &mut B,
) -> Result<CmfdEigenSolution, SolverErr> {
    let mut best = vec![0.0_f64; lane.p.op.total_dof()];
    backend.download(l, true, &mut best)?;
    let st = &lane.st;
    wielandt_fallback_solution(
        lane.p.op,
        (lane.p.dir, lane.p.keff_fwd),
        eigen_cfg,
        tol,
        best,
        st.best_k,
        (
            st.cmfd_cycles,
            st.fine_sweeps,
            st.cmfd_wall_ns,
            st.fine_wall_ns,
        ),
    )
}

/// Every lane's mesh cache, aggregation, buffers and cycle state.
fn build_lanes<'a>(
    mesh: &dyn GeometryEngine,
    members: &[BatchMember<'a>],
    caches: &'a [CmfdMeshCache],
    group_map: &'a CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
) -> Result<Vec<Lane<'a>>, SolverErr> {
    let mut lanes = Vec::with_capacity(members.len());
    for (m, cache) in members.iter().zip(caches) {
        let agg = AggState::build(
            mesh,
            cache,
            group_map.n_coarse,
            SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block.max(1))?,
            cmfd_cfg.coarse_gmres_restart,
        )?;
        let bufs = ResidentBuffers {
            restriction: CoarseRestriction::zeros(agg.coarse().n_cells, agg.coarse().n_faces),
            ratio: vec![1.0_f64; agg.coarse().n_cells],
            node_phi: vec![0.0_f64; agg.n_nodes()],
        };
        lanes.push(Lane {
            p: ResidentProblem {
                op: m.op,
                xs: m.xs,
                cache,
                group_map,
                dir: Direction::Forward,
                keff_fwd: None,
            },
            agg,
            bufs,
            st: new_state(),
        });
    }
    Ok(lanes)
}

/// Start-up of the batch: warm lanes upload their guess, the others take the flat start and the
/// start-up sweeps together; then every lane saves its iterate as its best.
fn batched_init<B: BatchedResidentBackend>(
    members: &[BatchMember<'_>],
    lanes: &mut [Lane<'_>],
    backend: &mut B,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(), SolverErr> {
    let t0 = Instant::now();
    let n_lanes = lanes.len();
    let mut cold = vec![false; n_lanes];
    for (l, (m, lane)) in members.iter().zip(lanes.iter_mut()).enumerate() {
        let total = lane.p.op.total_dof();
        let warm = match m.guess {
            Some((phi0, k0))
                if phi0.0.len() == total
                    && phi0.0.iter().all(|v| v.is_finite())
                    && k0.is_finite()
                    && k0 > 0.0 =>
            {
                backend.init_warm(l, &phi0.0)?.then_some(k0)
            }
            _ => None,
        };
        match warm {
            Some(k0) => lane.st.k = k0,
            None => cold[l] = true,
        }
    }
    if cold.iter().any(|&c| c) {
        backend.init_flat(&cold)?;
        let start = (
            eisenstat_walker_tol(1.0, tol.inner_floor),
            eigen_cfg.allow_upscatter,
            eigen_cfg.max_inner,
        );
        let inner = vec![start; n_lanes];
        for _ in 1..cmfd_cfg.init_sweeps.max(1) {
            backend.init_sweep(&cold, &inner, false)?;
            for (lane, _) in lanes.iter_mut().zip(&cold).filter(|(_, c)| **c) {
                lane.st.fine_sweeps += 1;
            }
        }
        let k = backend.init_sweep(&cold, &inner, true)?;
        for ((lane, &c), &kl) in lanes.iter_mut().zip(&cold).zip(&k) {
            if c {
                lane.st.k = kl;
                lane.st.fine_sweeps += 1;
            }
        }
    }
    let init_ns = elapsed_ns(t0);
    for lane in lanes.iter_mut() {
        lane.st.fine_wall_ns = lane.st.fine_wall_ns.saturating_add(init_ns);
        lane.st.best_k = lane.st.k;
    }
    backend.save_best(&vec![true; n_lanes])
}

/// Coarse half of a cycle: one batched restriction, then every active lane's CPU node solve.
/// Returns `(k_est, prolonged)` per lane.
fn batched_coarse_half<B: BatchedResidentBackend>(
    lanes: &mut [Lane<'_>],
    backend: &mut B,
    active: &[bool],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(Vec<f64>, Vec<bool>), SolverErr> {
    let t_cmfd = Instant::now();
    let mut outs: Vec<CoarseRestriction> = lanes
        .iter_mut()
        .map(|lane| std::mem::replace(&mut lane.bufs.restriction, CoarseRestriction::zeros(0, 0)))
        .collect();
    let res = {
        let hosts: Vec<HostRestrict<'_>> = lanes
            .iter()
            .map(|lane| HostRestrict {
                cache: lane.p.cache,
                agg: &lane.agg,
                xs: lane.p.xs,
                group_map: lane.p.group_map,
                flux_floor: cmfd_cfg.flux_floor,
            })
            .collect();
        backend.restrict(active, &hosts, &mut outs)
    };
    for (lane, out) in lanes.iter_mut().zip(outs) {
        lane.bufs.restriction = out;
    }
    res?;
    // The lanes' node solves are independent: they run in parallel on the host.
    let (k_est, prolonged): (Vec<f64>, Vec<bool>) = lanes
        .par_iter_mut()
        .zip(active.par_iter())
        .map(|(lane, &on)| {
            if on {
                lane_coarse_half(lane, cmfd_cfg, tol)
            } else {
                (0.0, false)
            }
        })
        .unzip();
    let cmfd_ns = elapsed_ns(t_cmfd);
    for (lane, _) in lanes.iter_mut().zip(active).filter(|(_, a)| **a) {
        lane.st.cmfd_wall_ns = lane.st.cmfd_wall_ns.saturating_add(cmfd_ns);
        lane.st.cmfd_cycles += 1;
    }
    Ok((k_est, prolonged))
}

/// Fine half of a cycle: prolongation, sweeps, deltas and the convergence checks of every active
/// lane; converged lanes leave `active` with their solution in `results`. Returns each lane's
/// `dq`.
#[allow(
    clippy::too_many_arguments,
    reason = "the fine half threads the lanes, the backend and the cycle bookkeeping"
)]
fn batched_fine_half<B: BatchedResidentBackend>(
    lanes: &mut [Lane<'_>],
    backend: &mut B,
    active: &mut [bool],
    results: &mut [Option<Result<CmfdEigenSolution, SolverErr>>],
    (mut k_est, prolonged): (Vec<f64>, Vec<bool>),
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<Vec<f64>, SolverErr> {
    let t_fine = Instant::now();
    let n_lanes = lanes.len();
    let normalized = {
        let ratios: Vec<Option<&[f64]>> = lanes
            .iter()
            .zip(&prolonged)
            .map(|(lane, &p)| p.then_some(lane.bufs.ratio.as_slice()))
            .collect();
        backend.prolong_work(active, &ratios)?
    };
    let mut inner = vec![(0.0, false, 0); n_lanes];
    for (l, lane) in lanes.iter().enumerate() {
        if active[l] {
            if prolonged[l] && !normalized[l] {
                k_est[l] = lane.st.k;
            }
            inner[l] = cycle_inner_cfg(&lane.st, tol, eigen_cfg);
        }
    }
    for _ in 0..cmfd_cfg.fine_sweeps_per_cycle.max(1) {
        backend.sweep_work(active, &mut k_est, &inner)?;
    }
    let deltas = backend.deltas(active)?;
    backend.commit(active);
    let mut improved = vec![false; n_lanes];
    let mut checked = vec![false; n_lanes];
    let mut dq_all = vec![0.0_f64; n_lanes];
    for (l, lane) in lanes.iter_mut().enumerate() {
        if !active[l] {
            continue;
        }
        let st = &mut lane.st;
        st.fine_sweeps += cmfd_cfg.fine_sweeps_per_cycle;
        let dk = (k_est[l] - st.k).abs();
        let (dphi, dq) = deltas[l];
        dq_all[l] = dq;
        st.k = k_est[l];
        st.outer_rel = dq.max(dphi);
        if dq < st.best_dq {
            st.best_dq = dq;
            st.best_k = st.k;
            improved[l] = true;
            st.best_cycle = progress_best_cycle(st.best_cycle, st.cmfd_cycles, true);
        }
        checked[l] = damping_accepts_convergence(st.omega_level)
            && dk < tol.k_tol
            && dphi < tol.flux_tol.max(1.0e-12)
            && dq < tol.fiss_tol.max(1.0e-12);
    }
    if improved.iter().any(|&i| i) {
        backend.save_best(&improved)?;
    }
    if checked.iter().any(|&c| c) {
        let k_now: Vec<f64> = lanes.iter().map(|lane| lane.st.k).collect();
        let res = backend.residual(&checked, &k_now)?;
        let fine_ns = elapsed_ns(t_fine);
        for (l, lane) in lanes.iter_mut().enumerate() {
            if checked[l] {
                lane.st.fine_wall_ns = lane.st.fine_wall_ns.saturating_add(fine_ns);
                if let Some(sol) = lane_check(lane, l, res[l], tol, backend)? {
                    results[l] = Some(Ok(sol));
                    active[l] = false;
                }
            }
        }
    }
    let fine_ns = elapsed_ns(t_fine);
    for (l, lane) in lanes.iter_mut().enumerate() {
        if active[l] && !checked[l] {
            lane.st.fine_wall_ns = lane.st.fine_wall_ns.saturating_add(fine_ns);
        }
    }
    Ok(dq_all)
}

/// A lane's residual check: its solution when the residual passes, else the failed-check
/// bookkeeping of the single-lane cycle.
fn lane_check<B: BatchedResidentBackend>(
    lane: &mut Lane<'_>,
    l: usize,
    res: f64,
    tol: &EigenTol,
    backend: &mut B,
) -> Result<Option<CmfdEigenSolution>, SolverErr> {
    if res < tol.fiss_tol.max(CMFD_RESIDUAL_FLOOR) {
        let mut phi = vec![0.0_f64; lane.p.op.total_dof()];
        backend.download(l, false, &mut phi)?;
        canonicalize_sign(lane.p.op, &mut phi);
        let st = &lane.st;
        return Ok(Some(CmfdEigenSolution {
            solution: EigenSolution {
                keff: st.k,
                flux: FluxVec(phi),
                outer_iters: st.cmfd_cycles,
                residual: res,
            },
            cmfd_cycles: st.cmfd_cycles,
            fine_sweeps: st.fine_sweeps,
            cmfd_wall_ns: st.cmfd_wall_ns,
            fine_wall_ns: st.fine_wall_ns,
        }));
    }
    let st = &mut lane.st;
    st.inner_tighten = (st.inner_tighten * 0.1).max(1.0e-3);
    st.outer_rel = res.min(st.outer_rel);
    restart_progress_on_failed_check(
        res,
        &mut st.best_check_res,
        &mut st.best_dq,
        &mut st.best_cycle,
        st.cmfd_cycles,
    );
    Ok(None)
}

/// End of a cycle for the lanes still active: the spike and stall bookkeeping, then the fallback
/// of the stalled ones.
#[allow(
    clippy::too_many_arguments,
    reason = "the cycle end threads the lanes, the backend and the cycle bookkeeping"
)]
fn batched_cycle_end<B: BatchedResidentBackend>(
    lanes: &mut [Lane<'_>],
    backend: &mut B,
    active: &mut [bool],
    results: &mut [Option<Result<CmfdEigenSolution, SolverErr>>],
    cycle: usize,
    dq_all: &[f64],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) {
    for (l, lane) in lanes.iter_mut().enumerate() {
        if !active[l] {
            continue;
        }
        let st = &mut lane.st;
        let dq = dq_all[l];
        let spike = cycle >= 1 && dq > 2.5 * st.prev_dq && dq > 10.0 * tol.fiss_tol;
        if spike {
            st.stall_count += 1;
        } else {
            st.stall_count = 0;
        }
        st.omega_level = damping_level_next(st.omega_level, spike);
        st.prev_dq = dq;
        let stalled = no_progress(st.cmfd_cycles, st.best_cycle, CMFD_NO_PROGRESS_CYCLES);
        if cmfd_cfg.allow_wielandt_fallback && (st.stall_count >= 3 || stalled) {
            results[l] = Some(lane_fallback(lane, l, eigen_cfg, tol, backend));
            active[l] = false;
        }
    }
}

/// Forward eigenpairs of a batch of replicas by lockstep resident `odCMFD` (see the module docs).
/// Every lane's result equals its single-lane [`super::solve_eigenvalue_cmfd_resident`] solve
/// with the CPU node solve, operation for operation.
///
/// Returns one result per member, in order: a lane that does not converge (and may not fall back)
/// fails alone.
///
/// # Errors
/// Returns [`SolverErr`] on invalid or unsupported inputs, members of different sizes, a failed
/// backend construction or a backend failure during the lockstep.
pub fn solve_eigenvalue_cmfd_resident_batched<'m, B, F>(
    mesh: &dyn GeometryEngine,
    members: &[BatchMember<'m>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    make_backend: F,
) -> Result<Vec<Result<CmfdEigenSolution, SolverErr>>, SolverErr>
where
    B: BatchedResidentBackend,
    F: FnOnce(&[&'m MultiGroupOperator], &[ResidentTables<'_>]) -> Result<B, SolverErr>,
{
    let n_lanes = members.len();
    let Some(first) = members.first() else {
        return Ok(Vec::new());
    };
    for m in members {
        validate_cmfd_inputs(m.xs, m.op, eigen_cfg, cmfd_cfg, tol)?;
        if let Some(why) = resident_cmfd_unsupported(m.op, cmfd_cfg) {
            return Err(SolverErr::InvalidInput(why.to_string()));
        }
        if m.op.total_dof() != first.op.total_dof() || m.op.n_groups != first.op.n_groups {
            return Err(SolverErr::InvalidInput(
                "batched resident CMFD lanes differ in size".to_string(),
            ));
        }
    }
    let group_map = CoarseGroupMap::build(first.op.n_groups, cmfd_cfg.group_mode)?;
    let caches = members
        .iter()
        .map(|m| {
            CmfdMeshCache::build(
                mesh,
                m.xs,
                m.op.mode,
                &group_map,
                Direction::Forward,
                m.op.cell_pattern(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut lanes = build_lanes(mesh, members, &caches, &group_map, cmfd_cfg)?;
    let mut backend = {
        let tables = lanes
            .iter()
            .map(|lane| build_tables(&lane.p, &lane.agg, cmfd_cfg))
            .collect::<Result<Vec<_>, _>>()?;
        let ops: Vec<&'m MultiGroupOperator> = members.iter().map(|m| m.op).collect();
        make_backend(&ops, &tables)?
    };
    if backend.lanes() != n_lanes {
        return Err(SolverErr::InvalidInput(
            "batched backend lane count differs from the batch".to_string(),
        ));
    }
    batched_init(members, &mut lanes, &mut backend, eigen_cfg, cmfd_cfg, tol)?;
    let mut results: Vec<Option<Result<CmfdEigenSolution, SolverErr>>> =
        (0..n_lanes).map(|_| None).collect();
    let mut active = vec![true; n_lanes];
    for cycle in 0..cmfd_cfg.max_cycles {
        if !active.iter().any(|&a| a) {
            break;
        }
        let coarse = batched_coarse_half(&mut lanes, &mut backend, &active, cmfd_cfg, tol)?;
        let dq = batched_fine_half(
            &mut lanes,
            &mut backend,
            &mut active,
            &mut results,
            coarse,
            eigen_cfg,
            cmfd_cfg,
            tol,
        )?;
        batched_cycle_end(
            &mut lanes,
            &mut backend,
            &mut active,
            &mut results,
            cycle,
            &dq,
            eigen_cfg,
            cmfd_cfg,
            tol,
        );
    }
    Ok(results
        .into_iter()
        .zip(&lanes)
        .enumerate()
        .map(|(l, (r, lane))| match r {
            Some(r) => r,
            None if cmfd_cfg.allow_wielandt_fallback => {
                lane_fallback(lane, l, eigen_cfg, tol, &mut backend)
            }
            None => Err(SolverErr::NonConverged(format!(
                "batched resident CMFD lane {l} did not converge in {} cycles (last k={})",
                cmfd_cfg.max_cycles, lane.st.k
            ))),
        })
        .collect())
}
