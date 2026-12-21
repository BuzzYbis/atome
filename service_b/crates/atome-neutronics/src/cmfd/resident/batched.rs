// SPDX-License-Identifier: MIT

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

use crate::NeutronicsError;
use rayon::prelude::*;

use crate::CmfdGroupMode;
use crate::sp3::TransportMode;

use super::{
    AggPlan, AggState, CMFD_NO_PROGRESS_CYCLES, CMFD_RESIDUAL_FLOOR, CmfdConfig,
    CmfdEigenSolution, CmfdMeshCache, CmfdMeshTopology, CoarseGroupMap,
    CoarseRestriction, Direction, EigenConfig, EigenSolution, EigenTol, FluxVec,
    GeometryEngine, HostResidentBackend, HostRestrict, Instant, MacroXsField,
    MultiGroupOperator, ResidentBuffers, ResidentCmfdBackend, ResidentProblem,
    ResidentState, ResidentTables, SpatialAgg, build_tables, canonicalize_sign_meta,
    coarse_adaptive_schedule, coarse_solve_state, damping_accepts_convergence,
    damping_level_next, damping_omega, eisenstat_walker_tol, elapsed_ns, no_progress,
    node_prolong_ratios, progress_best_cycle, resident_cmfd_unsupported,
    restart_progress_on_failed_check, validate_cmfd_inputs, wielandt_fallback_solution,
};

// - types section                                                                    - //

/// Inner-solve settings of one lane: relative tolerance, upscatter allowed, inner iteration cap.
pub type InnerCfg = (f64, bool, usize);

// - traits section                                                                   - //

/// Fine-level work of a batch of resident CMFD lanes. Every method acts on the lanes whose
/// `mask` entry is `true` and leaves the others untouched; per-lane results of masked-out lanes
/// are unspecified.
pub trait BatchedResidentBackend {
    // required functions
    /// Number of lanes.
    fn lanes(&self) -> usize;

    /// Warm start of `lane` from `phi`; `false` when it cannot be used (flat start instead).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError>;

    /// Flat start of the masked lanes.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;

    /// One start-up sweep of the masked lanes; returns each lane's Rayleigh `k` when `rayleigh`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError>;

    /// Restriction of the masked lanes' work iterates into `outs` (`hosts` are the lanes' host
    /// views, for backends that restrict on the host).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn restrict(
        &mut self,
        mask: &[bool],
        hosts: &[HostRestrict<'_>],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), NeutronicsError>;

    /// Prolongation of each masked lane by its node ratios (`None`: copy); returns whether each
    /// lane's fission source could be normalized.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError>;

    /// One fine sweep of every masked lane, updating its `k`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError>;

    /// `(dphi, dq)` of each masked lane's work iterate against its committed one.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError>;

    /// Commits the masked lanes' work iterates.
    fn commit(&mut self, mask: &[bool]);

    /// Saves the masked lanes' committed iterates as their best.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;

    /// Fine eigen-residual of each masked lane at its `k`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn residual(&mut self, mask: &[bool], k: &[f64])
    -> Result<Vec<f64>, NeutronicsError>;

    /// Downloads `lane`'s committed (or best) flux.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError>;
}

/// Streaming variant of [`BatchedResidentBackend`] whose `restrict_streaming` operates solely
/// on device-resident (or backend-owned) state without borrowing host cross sections or operators.
pub trait StreamingBatchedBackend {
    // required functions
    /// Number of lanes.
    fn lanes(&self) -> usize;

    /// Warm start of `lane` from `phi`; `false` when it cannot be used (flat start instead).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError>;

    /// Flat start of the masked lanes.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;

    /// One start-up sweep of the masked lanes; returns each lane's Rayleigh `k` when `rayleigh`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError>;

    /// Restriction of the masked lanes' work iterates into `outs`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn restrict_streaming(
        &mut self,
        mask: &[bool],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), NeutronicsError>;

    /// Prolongation of each masked lane by its node ratios (`None`: copy); returns whether each
    /// lane's fission source could be normalized.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError>;

    /// One fine sweep of every masked lane, updating its `k`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError>;

    /// `(dphi, dq)` of each masked lane's work iterate against its committed one.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError>;

    /// Commits the masked lanes' work iterates.
    fn commit(&mut self, mask: &[bool]);

    /// Saves the masked lanes' committed iterates as their best.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;

    /// Fine eigen-residual of each masked lane at its `k`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn residual(&mut self, mask: &[bool], k: &[f64])
    -> Result<Vec<f64>, NeutronicsError>;

    /// Downloads `lane`'s committed (or best) flux.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a backend failure.
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError>;
}

// - structures section                                                               - //

/// [`BatchedResidentBackend`] over one [`HostResidentBackend`] per lane: the CPU reference of
/// device batched backends (every lane bit for bit its single-lane solve).
pub struct HostBatchedBackend<'a> {
    lanes: Vec<HostResidentBackend<'a>>,
}

impl<'a> HostBatchedBackend<'a> {
    // constructors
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
    // required functions
    fn lanes(&self) -> usize {
        self.lanes.len()
    }

    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError> {
        self.lanes[lane].init_warm(phi)
    }

    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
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
    ) -> Result<Vec<f64>, NeutronicsError> {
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
    ) -> Result<(), NeutronicsError> {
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
    ) -> Result<Vec<bool>, NeutronicsError> {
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
    ) -> Result<(), NeutronicsError> {
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                b.sweep_work(&mut k[l], inner[l])?;
            }
        }
        Ok(())
    }

    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError> {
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

    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        for (b, _) in self.lanes.iter_mut().zip(mask).filter(|(_, m)| **m) {
            b.save_best()?;
        }
        Ok(())
    }

    fn residual(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        let mut out = vec![f64::INFINITY; self.lanes.len()];
        for (l, b) in self.lanes.iter_mut().enumerate() {
            if mask[l] {
                out[l] = b.residual(k[l])?;
            }
        }
        Ok(out)
    }

    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        self.lanes[lane].download(best, out)
    }
}

/// CPU [`StreamingBatchedBackend`] wrapping [`HostBatchedBackend`] alongside prebuilt
/// restriction views (used by parity tests and CPU fallback runs).
pub struct HostStreamingBackend<'a> {
    inner: HostBatchedBackend<'a>,
    xs: Vec<&'a MacroXsField>,
    caches: Vec<CmfdMeshCache>,
    aggs: Vec<AggState>,
    group_map: CoarseGroupMap,
    flux_floor: f64,
}

impl<'a> HostStreamingBackend<'a> {
    // constructors
    /// Builds a host streaming backend matching `(mesh, xs, ops, cmfd_cfg)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if slice lengths differ or restriction aggregation fails.
    pub fn new(
        mesh: &dyn GeometryEngine,
        xs: &[&'a MacroXsField],
        ops: &[&'a MultiGroupOperator],
        cmfd_cfg: &CmfdConfig,
    ) -> Result<Self, NeutronicsError> {
        let Some(&first) = ops.first() else {
            return Err(NeutronicsError::InvalidInput(
                "HostStreamingBackend requires at least one lane".to_owned(),
            ));
        };
        if xs.len() != ops.len() {
            return Err(NeutronicsError::InvalidInput(
                "HostStreamingBackend xs/ops length mismatch".to_owned(),
            ));
        }
        let group_map = CoarseGroupMap::build(first.n_groups, cmfd_cfg.group_mode)?;
        let mut caches = Vec::with_capacity(ops.len());
        let mut aggs = Vec::with_capacity(ops.len());
        let mut topo: Option<CmfdMeshTopology> = None;
        let mut shared_plan: Option<std::sync::Arc<AggPlan>> = None;
        for (&x, &op) in xs.iter().zip(ops) {
            let cache = if let Some(t) = topo.as_ref()
                && t.matches_pattern(op.n_cells, op.cell_pattern())
            {
                CmfdMeshCache::from_topology(
                    mesh,
                    t,
                    x,
                    op.mode,
                    &group_map,
                    Direction::Forward,
                )?
            } else {
                let t = CmfdMeshTopology::build(mesh, op.cell_pattern(), false)?;
                let c = CmfdMeshCache::from_topology(
                    mesh,
                    &t,
                    x,
                    op.mode,
                    &group_map,
                    Direction::Forward,
                )?;
                if topo.is_none() {
                    topo = Some(t);
                }
                c
            };
            let agg = if let Some(plan) = shared_plan.as_ref() {
                AggState::from_shared_plan(
                    std::sync::Arc::clone(plan),
                    cache.n_cells,
                    group_map.n_coarse,
                    cmfd_cfg.coarse_gmres_restart,
                )
            } else {
                let plan = AggState::build_plan(
                    mesh,
                    &cache,
                    group_map.n_coarse,
                    SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block.max(1))?,
                )?;
                let a = AggState::from_shared_plan(
                    std::sync::Arc::clone(&plan),
                    cache.n_cells,
                    group_map.n_coarse,
                    cmfd_cfg.coarse_gmres_restart,
                );
                shared_plan = Some(plan);
                a
            };
            caches.push(cache);
            aggs.push(agg);
        }
        let inner = {
            let tables = xs
                .iter()
                .zip(ops)
                .zip(&caches)
                .zip(&aggs)
                .map(|(((x, op), cache), agg)| {
                    build_tables(
                        &ResidentProblem {
                            op,
                            xs: x,
                            cache,
                            group_map: &group_map,
                            dir: Direction::Forward,
                            keff_fwd: None,
                        },
                        agg,
                        cmfd_cfg,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            HostBatchedBackend::new(ops, &tables)
        };
        Ok(Self {
            inner,
            xs: xs.to_vec(),
            caches,
            aggs,
            group_map,
            flux_floor: cmfd_cfg.flux_floor,
        })
    }
}

impl StreamingBatchedBackend for HostStreamingBackend<'_> {
    // required functions
    fn lanes(&self) -> usize {
        self.inner.lanes()
    }
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError> {
        BatchedResidentBackend::init_warm(&mut self.inner, lane, phi)
    }
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::init_flat(&mut self.inner, mask)
    }
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError> {
        BatchedResidentBackend::init_sweep(&mut self.inner, mask, inner, rayleigh)
    }
    fn restrict_streaming(
        &mut self,
        mask: &[bool],
        outs: &mut [CoarseRestriction],
    ) -> Result<(), NeutronicsError> {
        let hosts: Vec<HostRestrict<'_>> = self
            .caches
            .iter()
            .zip(&self.aggs)
            .zip(&self.xs)
            .map(|((cache, agg), &xs)| HostRestrict {
                cache,
                agg,
                xs,
                group_map: &self.group_map,
                flux_floor: self.flux_floor,
            })
            .collect();
        BatchedResidentBackend::restrict(&mut self.inner, mask, &hosts, outs)
    }
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError> {
        BatchedResidentBackend::prolong_work(&mut self.inner, mask, ratios)
    }
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::sweep_work(&mut self.inner, mask, k, inner)
    }
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError> {
        BatchedResidentBackend::deltas(&mut self.inner, mask)
    }
    fn commit(&mut self, mask: &[bool]) {
        BatchedResidentBackend::commit(&mut self.inner, mask);
    }
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::save_best(&mut self.inner, mask)
    }
    fn residual(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        BatchedResidentBackend::residual(&mut self.inner, mask, k)
    }
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::download(&mut self.inner, lane, best, out)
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

// - functions section                                                                - //

/// Initializes per-lane cycle bookkeeping state for a cold/warm batched resident `odCMFD` run.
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
fn cycle_inner_cfg(
    st: &ResidentState,
    tol: &EigenTol,
    eigen_cfg: &EigenConfig,
) -> InnerCfg {
    let eff_inner_floor = (tol.inner_floor.min(1.0e-3) * st.inner_tighten).max(1.0e-13);
    let inner_tol = if st.outer_rel > 1.0e-3 {
        (0.05 * st.outer_rel).clamp(eff_inner_floor, 5.0e-3)
    } else {
        (0.02 * st.outer_rel * st.inner_tighten).clamp(eff_inner_floor, 1.0e-3)
    };
    (inner_tol, eigen_cfg.allow_upscatter, eigen_cfg.max_inner)
}

// - traits section                                                                   - //

/// Shared per-lane state interface across resident batched and streaming-batched drivers.
trait CycleLaneState {
    // required functions
    fn dims(&self) -> (usize, usize, usize, TransportMode);
    fn coarse_refs(
        &mut self,
    ) -> (
        &mut AggState,
        &mut ResidentBuffers,
        &mut ResidentState,
        &[f64],
        &CoarseGroupMap,
    );
    fn st(&self) -> &ResidentState;
    fn st_mut(&mut self) -> &mut ResidentState;
    fn ratio_slice(&self) -> &[f64];
    fn take_restriction(&mut self) -> CoarseRestriction;
    fn put_restriction(&mut self, r: CoarseRestriction);
}

impl CycleLaneState for Lane<'_> {
    // required functions
    fn dims(&self) -> (usize, usize, usize, TransportMode) {
        (
            self.p.op.total_dof(),
            self.p.op.n_groups,
            self.p.op.n_cells,
            self.p.op.mode,
        )
    }

    fn coarse_refs(
        &mut self,
    ) -> (
        &mut AggState,
        &mut ResidentBuffers,
        &mut ResidentState,
        &[f64],
        &CoarseGroupMap,
    ) {
        (
            &mut self.agg,
            &mut self.bufs,
            &mut self.st,
            &self.p.cache.cell_volumes,
            self.p.group_map,
        )
    }

    fn st(&self) -> &ResidentState {
        &self.st
    }

    fn st_mut(&mut self) -> &mut ResidentState {
        &mut self.st
    }

    fn ratio_slice(&self) -> &[f64] {
        &self.bufs.ratio
    }

    fn take_restriction(&mut self) -> CoarseRestriction {
        std::mem::replace(&mut self.bufs.restriction, CoarseRestriction::zeros(0, 0))
    }

    fn put_restriction(&mut self, r: CoarseRestriction) {
        self.bufs.restriction = r;
    }
}

// - structures section                                                               - //

/// Metadata kept per streamed lane in host RAM (`~10 MB` instead of `~4.6 GB` for XS + Op + Cache).
struct StreamedLane<'a> {
    agg: AggState,
    bufs: ResidentBuffers,
    st: ResidentState,
    total_dof: usize,
    n_groups: usize,
    n_cells: usize,
    mode: TransportMode,
    cell_volumes: &'a [f64],
    group_map: &'a CoarseGroupMap,
}

impl CycleLaneState for StreamedLane<'_> {
    // required functions
    fn dims(&self) -> (usize, usize, usize, TransportMode) {
        (self.total_dof, self.n_groups, self.n_cells, self.mode)
    }

    fn coarse_refs(
        &mut self,
    ) -> (
        &mut AggState,
        &mut ResidentBuffers,
        &mut ResidentState,
        &[f64],
        &CoarseGroupMap,
    ) {
        (
            &mut self.agg,
            &mut self.bufs,
            &mut self.st,
            self.cell_volumes,
            self.group_map,
        )
    }

    fn st(&self) -> &ResidentState {
        &self.st
    }

    fn st_mut(&mut self) -> &mut ResidentState {
        &mut self.st
    }

    fn ratio_slice(&self) -> &[f64] {
        &self.bufs.ratio
    }

    fn take_restriction(&mut self) -> CoarseRestriction {
        std::mem::replace(&mut self.bufs.restriction, CoarseRestriction::zeros(0, 0))
    }

    fn put_restriction(&mut self, r: CoarseRestriction) {
        self.bufs.restriction = r;
    }
}

// - traits section                                                                   - //

/// Internal backend adapter trait unifying borrowed and streaming batched resident backends.
trait CycleBackendOps {
    // required functions
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError>;
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError>;
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError>;
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError>;
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError>;
    fn commit(&mut self, mask: &[bool]);
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError>;
    fn residual(&mut self, mask: &[bool], k: &[f64])
    -> Result<Vec<f64>, NeutronicsError>;
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError>;
}

impl<B: BatchedResidentBackend> CycleBackendOps for B {
    // required functions
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError> {
        BatchedResidentBackend::init_warm(self, lane, phi)
    }
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::init_flat(self, mask)
    }
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError> {
        BatchedResidentBackend::init_sweep(self, mask, inner, rayleigh)
    }
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError> {
        BatchedResidentBackend::prolong_work(self, mask, ratios)
    }
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::sweep_work(self, mask, k, inner)
    }
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError> {
        BatchedResidentBackend::deltas(self, mask)
    }
    fn commit(&mut self, mask: &[bool]) {
        BatchedResidentBackend::commit(self, mask);
    }
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::save_best(self, mask)
    }
    fn residual(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        BatchedResidentBackend::residual(self, mask, k)
    }
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        BatchedResidentBackend::download(self, lane, best, out)
    }
}

// - structures section                                                               - //

/// Thin wrapper routing [`CycleBackendOps`] through a [`StreamingBatchedBackend`].
struct StreamingAdapter<'a, B>(&'a mut B);

impl<B: StreamingBatchedBackend> CycleBackendOps for StreamingAdapter<'_, B> {
    // required functions
    fn init_warm(&mut self, lane: usize, phi: &[f64]) -> Result<bool, NeutronicsError> {
        self.0.init_warm(lane, phi)
    }
    fn init_flat(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        self.0.init_flat(mask)
    }
    fn init_sweep(
        &mut self,
        mask: &[bool],
        inner: &[InnerCfg],
        rayleigh: bool,
    ) -> Result<Vec<f64>, NeutronicsError> {
        self.0.init_sweep(mask, inner, rayleigh)
    }
    fn prolong_work(
        &mut self,
        mask: &[bool],
        ratios: &[Option<&[f64]>],
    ) -> Result<Vec<bool>, NeutronicsError> {
        self.0.prolong_work(mask, ratios)
    }
    fn sweep_work(
        &mut self,
        mask: &[bool],
        k: &mut [f64],
        inner: &[InnerCfg],
    ) -> Result<(), NeutronicsError> {
        self.0.sweep_work(mask, k, inner)
    }
    fn deltas(&mut self, mask: &[bool]) -> Result<Vec<(f64, f64)>, NeutronicsError> {
        self.0.deltas(mask)
    }
    fn commit(&mut self, mask: &[bool]) {
        self.0.commit(mask);
    }
    fn save_best(&mut self, mask: &[bool]) -> Result<(), NeutronicsError> {
        self.0.save_best(mask)
    }
    fn residual(
        &mut self,
        mask: &[bool],
        k: &[f64],
    ) -> Result<Vec<f64>, NeutronicsError> {
        self.0.residual(mask, k)
    }
    fn download(
        &mut self,
        lane: usize,
        best: bool,
        out: &mut [f64],
    ) -> Result<(), NeutronicsError> {
        self.0.download(lane, best, out)
    }
}

// - functions section                                                                - //

/// The node half of a lane's cycle after its restriction: CPU node solve and prolongation
/// ratios (`(k_est, prolonged)`).
fn lane_coarse_half<L: CycleLaneState>(
    lane: &mut L,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> (f64, bool) {
    let (agg, bufs, st, cell_volumes, group_map) = lane.coarse_refs();
    let sched =
        coarse_adaptive_schedule(st.outer_rel, tol.fiss_tol, cmfd_cfg.coarse_max_outer);
    agg.load_restriction(&bufs.restriction);
    let Some(k_c) = coarse_solve_state(agg, group_map, cmfd_cfg, sched, st.k) else {
        return (st.k, false);
    };
    let omega = damping_omega(st.omega_level);
    if node_prolong_ratios(
        cell_volumes,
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

/// Runs host-side coarse-node aggregation and eigenvalue solves in parallel across all active lanes.
fn finish_coarse_half<L: CycleLaneState + Send>(
    lanes: &mut [L],
    active: &[bool],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    t_cmfd: Instant,
) -> (Vec<f64>, Vec<bool>) {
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
        let st = lane.st_mut();
        st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(cmfd_ns);
        st.cmfd_cycles += 1;
    }
    (k_est, prolonged)
}

/// CPU Wielandt fallback of a stalled lane from its best iterate.
fn lane_fallback_with_op<L: CycleLaneState, B: CycleBackendOps>(
    lane: &L,
    l: usize,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    backend: &mut B,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let st = lane.st();
    let mut best = vec![0.0_f64; op.total_dof()];
    backend.download(l, true, &mut best)?;
    wielandt_fallback_solution(
        op,
        (Direction::Forward, None),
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

/// Every lane's mesh cache, aggregation, buffers and cycle state, sharing lane 0's [`AggPlan`].
fn build_lanes<'a>(
    mesh: &dyn GeometryEngine,
    members: &[BatchMember<'a>],
    caches: &'a [CmfdMeshCache],
    group_map: &'a CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
) -> Result<Vec<Lane<'a>>, NeutronicsError> {
    let mut lanes = Vec::with_capacity(members.len());
    let mut shared_plan: Option<std::sync::Arc<AggPlan>> = None;
    for (m, cache) in members.iter().zip(caches) {
        let agg = if let Some(plan) = shared_plan.as_ref() {
            AggState::from_shared_plan(
                std::sync::Arc::clone(plan),
                cache.n_cells,
                group_map.n_coarse,
                cmfd_cfg.coarse_gmres_restart,
            )
        } else {
            let plan = AggState::build_plan(
                mesh,
                cache,
                group_map.n_coarse,
                SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block.max(1))?,
            )?;
            let a = AggState::from_shared_plan(
                std::sync::Arc::clone(&plan),
                cache.n_cells,
                group_map.n_coarse,
                cmfd_cfg.coarse_gmres_restart,
            );
            shared_plan = Some(plan);
            a
        };
        let bufs = ResidentBuffers {
            restriction: CoarseRestriction::zeros(
                agg.coarse().n_cells,
                agg.coarse().n_faces,
            ),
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
fn cycle_init<L: CycleLaneState, B: CycleBackendOps>(
    guesses: &[Option<(&FluxVec, f64)>],
    lanes: &mut [L],
    backend: &mut B,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(), NeutronicsError> {
    let t0 = Instant::now();
    let n_lanes = lanes.len();
    let mut cold = vec![false; n_lanes];
    for (l, (guess, lane)) in guesses.iter().zip(lanes.iter_mut()).enumerate() {
        let (total, _, _, _) = lane.dims();
        let warm = match *guess {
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
            Some(k0) => lane.st_mut().k = k0,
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
                lane.st_mut().fine_sweeps += 1;
            }
        }
        let k = backend.init_sweep(&cold, &inner, true)?;
        for ((lane, &c), &kl) in lanes.iter_mut().zip(&cold).zip(&k) {
            if c {
                let st = lane.st_mut();
                st.k = kl;
                st.fine_sweeps += 1;
            }
        }
    }
    let init_ns = elapsed_ns(t0);
    for lane in lanes.iter_mut() {
        let st = lane.st_mut();
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(init_ns);
        st.best_k = st.k;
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
) -> Result<(Vec<f64>, Vec<bool>), NeutronicsError> {
    let t_cmfd = Instant::now();
    let mut outs: Vec<CoarseRestriction> = lanes
        .iter_mut()
        .map(CycleLaneState::take_restriction)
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
        lane.put_restriction(out);
    }
    res?;
    Ok(finish_coarse_half(lanes, active, cmfd_cfg, tol, t_cmfd))
}

/// Coarse half of a streaming cycle (restriction runs in backend without host operators).
fn streaming_coarse_half<B: StreamingBatchedBackend>(
    lanes: &mut [StreamedLane<'_>],
    backend: &mut B,
    active: &[bool],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(Vec<f64>, Vec<bool>), NeutronicsError> {
    let t_cmfd = Instant::now();
    let mut outs: Vec<CoarseRestriction> = lanes
        .iter_mut()
        .map(CycleLaneState::take_restriction)
        .collect();
    let res = backend.restrict_streaming(active, &mut outs);
    for (lane, out) in lanes.iter_mut().zip(outs) {
        lane.put_restriction(out);
    }
    res?;
    Ok(finish_coarse_half(lanes, active, cmfd_cfg, tol, t_cmfd))
}

/// Fine half of a cycle: prolongation, sweeps, deltas and the convergence checks of every active
/// lane; converged lanes leave `active` with their solution in `results`. Returns each lane's
/// `dq`.
#[allow(
    clippy::too_many_arguments,
    reason = "the fine half threads the lanes, the backend and the cycle bookkeeping"
)]
fn cycle_fine_half<L: CycleLaneState, B: CycleBackendOps>(
    lanes: &mut [L],
    backend: &mut B,
    active: &mut [bool],
    results: &mut [Option<Result<CmfdEigenSolution, NeutronicsError>>],
    (mut k_est, prolonged): (Vec<f64>, Vec<bool>),
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<Vec<f64>, NeutronicsError> {
    let t_fine = Instant::now();
    let n_lanes = lanes.len();
    let normalized = {
        let ratios: Vec<Option<&[f64]>> = lanes
            .iter()
            .zip(&prolonged)
            .map(|(lane, &p)| p.then_some(lane.ratio_slice()))
            .collect();
        backend.prolong_work(active, &ratios)?
    };
    let mut inner = vec![(0.0, false, 0); n_lanes];
    for (l, lane) in lanes.iter().enumerate() {
        if active[l] {
            if prolonged[l] && !normalized[l] {
                k_est[l] = lane.st().k;
            }
            inner[l] = cycle_inner_cfg(lane.st(), tol, eigen_cfg);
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
        let st = lane.st_mut();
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
        let k_now: Vec<f64> = lanes.iter().map(|lane| lane.st().k).collect();
        let res = backend.residual(&checked, &k_now)?;
        let fine_ns = elapsed_ns(t_fine);
        for (l, lane) in lanes.iter_mut().enumerate() {
            if checked[l] {
                lane.st_mut().fine_wall_ns =
                    lane.st_mut().fine_wall_ns.saturating_add(fine_ns);
                if let Some(sol) = cycle_lane_check(lane, l, res[l], tol, backend)? {
                    results[l] = Some(Ok(sol));
                    active[l] = false;
                }
            }
        }
    }
    let fine_ns = elapsed_ns(t_fine);
    for (l, lane) in lanes.iter_mut().enumerate() {
        if active[l] && !checked[l] {
            lane.st_mut().fine_wall_ns =
                lane.st_mut().fine_wall_ns.saturating_add(fine_ns);
        }
    }
    Ok(dq_all)
}

/// A lane's residual check: its solution when the residual passes, else the failed-check
/// bookkeeping of the single-lane cycle.
fn cycle_lane_check<L: CycleLaneState, B: CycleBackendOps>(
    lane: &mut L,
    l: usize,
    res: f64,
    tol: &EigenTol,
    backend: &mut B,
) -> Result<Option<CmfdEigenSolution>, NeutronicsError> {
    if res < tol.fiss_tol.max(CMFD_RESIDUAL_FLOOR) {
        let (total_dof, n_groups, n_cells, mode) = lane.dims();
        let mut phi = vec![0.0_f64; total_dof];
        backend.download(l, false, &mut phi)?;
        canonicalize_sign_meta(n_groups, n_cells, mode, &mut phi);
        let st = lane.st();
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
    let st = lane.st_mut();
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

/// Updates spike/stall counters after a cycle and returns lane indices that triggered Wielandt
/// fallback.
fn cycle_end_stalled<L: CycleLaneState>(
    lanes: &mut [L],
    active: &mut [bool],
    cycle: usize,
    dq_all: &[f64],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Vec<usize> {
    let mut stalled_lanes = Vec::new();
    for (l, lane) in lanes.iter_mut().enumerate() {
        if !active[l] {
            continue;
        }
        let st = lane.st_mut();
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
            active[l] = false;
            stalled_lanes.push(l);
        }
    }
    stalled_lanes
}

/// Forward eigenpairs of a batch of replicas by lockstep resident `odCMFD` (see the module docs).
/// Every lane's result equals its single-lane [`super::solve_eigenvalue_cmfd_resident`] solve
/// with the CPU node solve, operation for operation.
///
/// Returns one result per member, in order: a lane that does not converge (and may not fall back)
/// fails alone.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, members of different sizes, a failed
/// backend construction or a backend failure during the lockstep.
pub fn solve_eigenvalue_cmfd_resident_batched<'m, B, F>(
    mesh: &dyn GeometryEngine,
    members: &[BatchMember<'m>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    make_backend: F,
) -> Result<Vec<Result<CmfdEigenSolution, NeutronicsError>>, NeutronicsError>
where
    B: BatchedResidentBackend,
    F: FnOnce(
        &[&'m MultiGroupOperator],
        &[ResidentTables<'_>],
    ) -> Result<B, NeutronicsError>,
{
    let n_lanes = members.len();
    let Some(first) = members.first() else {
        return Ok(Vec::new());
    };
    for m in members {
        validate_cmfd_inputs(m.xs, m.op, eigen_cfg, cmfd_cfg, tol)?;
        if let Some(why) = resident_cmfd_unsupported(m.op, cmfd_cfg) {
            return Err(NeutronicsError::InvalidInput(why.to_string()));
        }
        if m.op.total_dof() != first.op.total_dof() || m.op.n_groups != first.op.n_groups
        {
            return Err(NeutronicsError::InvalidInput(
                "batched resident CMFD lanes differ in size".to_string(),
            ));
        }
    }
    let group_map = CoarseGroupMap::build(first.op.n_groups, cmfd_cfg.group_mode)?;
    let mut topo: Option<CmfdMeshTopology> = None;
    let mut caches = Vec::with_capacity(n_lanes);
    for m in members {
        let cache = if let Some(t) = topo.as_ref()
            && t.matches_pattern(m.op.n_cells, m.op.cell_pattern())
        {
            CmfdMeshCache::from_topology(
                mesh,
                t,
                m.xs,
                m.op.mode,
                &group_map,
                Direction::Forward,
            )?
        } else {
            let t = CmfdMeshTopology::build(mesh, m.op.cell_pattern(), false)?;
            let c = CmfdMeshCache::from_topology(
                mesh,
                &t,
                m.xs,
                m.op.mode,
                &group_map,
                Direction::Forward,
            )?;
            if topo.is_none() {
                topo = Some(t);
            }
            c
        };
        caches.push(cache);
    }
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
        return Err(NeutronicsError::InvalidInput(
            "batched backend lane count differs from the batch".to_string(),
        ));
    }
    let guesses: Vec<Option<(&FluxVec, f64)>> = members.iter().map(|m| m.guess).collect();
    cycle_init(&guesses, &mut lanes, &mut backend, eigen_cfg, cmfd_cfg, tol)?;
    let mut results: Vec<Option<Result<CmfdEigenSolution, NeutronicsError>>> =
        (0..n_lanes).map(|_| None).collect();
    let mut active = vec![true; n_lanes];
    for cycle in 0..cmfd_cfg.max_cycles {
        if !active.iter().any(|&a| a) {
            break;
        }
        let coarse =
            batched_coarse_half(&mut lanes, &mut backend, &active, cmfd_cfg, tol)?;
        let dq = cycle_fine_half(
            &mut lanes,
            &mut backend,
            &mut active,
            &mut results,
            coarse,
            eigen_cfg,
            cmfd_cfg,
            tol,
        )?;
        for l in cycle_end_stalled(&mut lanes, &mut active, cycle, &dq, cmfd_cfg, tol) {
            results[l] = Some(lane_fallback_with_op(
                &lanes[l],
                l,
                lanes[l].p.op,
                eigen_cfg,
                tol,
                &mut backend,
            ));
        }
    }
    Ok(results
        .into_iter()
        .zip(&lanes)
        .enumerate()
        .map(|(l, (r, lane))| match r {
            Some(r) => r,
            None if cmfd_cfg.allow_wielandt_fallback => {
                lane_fallback_with_op(lane, l, lane.p.op, eigen_cfg, tol, &mut backend)
            }
            None => Err(NeutronicsError::NonConverged(format!(
                "batched resident CMFD lane {l} did not converge in {} cycles (last k={})",
                cmfd_cfg.max_cycles, lane.st.k
            ))),
        })
        .collect())
}

// - structures section                                                               - //

/// Per-lane host metadata retained after streaming its fine operator directly into backend storage.
struct StagedStreamLane {
    agg: AggState,
    bufs: ResidentBuffers,
    total_dof: usize,
    n_groups: usize,
    n_cells: usize,
    mode: TransportMode,
}

// - functions section                                                                - //

/// Builds, uploads, and drops each lane's host operator one at a time to bound peak host memory.
#[allow(
    clippy::too_many_arguments,
    reason = "streams per-lane operators into backend storage and drops host matrices immediately"
)]
fn stage_streaming_lanes<BL, UL>(
    mesh: &dyn GeometryEngine,
    n_lanes: usize,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    mut build_lane: BL,
    mut upload_lane: UL,
) -> Result<(CoarseGroupMap, Vec<StagedStreamLane>), NeutronicsError>
where
    BL: FnMut(usize) -> Result<(MacroXsField, MultiGroupOperator), NeutronicsError>,
    UL: FnMut(
        usize,
        &MacroXsField,
        &MultiGroupOperator,
        &ResidentTables<'_>,
    ) -> Result<(), NeutronicsError>,
{
    let mut group_map: Option<CoarseGroupMap> = None;
    let mut first_shape: Option<(usize, usize)> = None;
    let mut topo: Option<CmfdMeshTopology> = None;
    let mut shared_plan: Option<std::sync::Arc<AggPlan>> = None;
    let mut staged = Vec::with_capacity(n_lanes);

    for l in 0..n_lanes {
        let (xs, op) = build_lane(l)?;
        validate_cmfd_inputs(&xs, &op, eigen_cfg, cmfd_cfg, tol)?;
        if let Some(why) = resident_cmfd_unsupported(&op, cmfd_cfg) {
            return Err(NeutronicsError::InvalidInput(why.to_string()));
        }
        let shape = (op.total_dof(), op.n_groups);
        if let Some(exp) = first_shape {
            if shape != exp {
                return Err(NeutronicsError::InvalidInput(
                    "batched resident CMFD lanes differ in size".to_string(),
                ));
            }
        } else {
            first_shape = Some(shape);
            group_map = Some(CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?);
        }
        let gm = group_map.as_ref().ok_or_else(|| {
            NeutronicsError::InvalidInput("missing coarse group map".to_owned())
        })?;
        let pattern_matches = topo
            .as_ref()
            .is_some_and(|t| t.matches_pattern(op.n_cells, op.cell_pattern()));
        let cache = if pattern_matches && let Some(t) = topo.as_ref() {
            CmfdMeshCache::from_topology(mesh, t, &xs, op.mode, gm, Direction::Forward)?
        } else {
            let t = CmfdMeshTopology::build(mesh, op.cell_pattern(), false)?;
            let c = CmfdMeshCache::from_topology(
                mesh,
                &t,
                &xs,
                op.mode,
                gm,
                Direction::Forward,
            )?;
            if topo.is_none() {
                topo = Some(t);
            }
            c
        };
        let agg = if pattern_matches && let Some(plan) = shared_plan.as_ref() {
            AggState::from_shared_plan(
                std::sync::Arc::clone(plan),
                cache.n_cells,
                gm.n_coarse,
                cmfd_cfg.coarse_gmres_restart,
            )
        } else {
            let plan = AggState::build_plan(
                mesh,
                &cache,
                gm.n_coarse,
                SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block.max(1))?,
            )?;
            let a = AggState::from_shared_plan(
                std::sync::Arc::clone(&plan),
                cache.n_cells,
                gm.n_coarse,
                cmfd_cfg.coarse_gmres_restart,
            );
            if shared_plan.is_none() {
                shared_plan = Some(plan);
            }
            a
        };
        let p = ResidentProblem {
            op: &op,
            xs: &xs,
            cache: &cache,
            group_map: gm,
            dir: Direction::Forward,
            keff_fwd: None,
        };
        let tables = build_tables(&p, &agg, cmfd_cfg)?;
        upload_lane(l, &xs, &op, &tables)?;
        let bufs = ResidentBuffers {
            restriction: CoarseRestriction::zeros(
                agg.coarse().n_cells,
                agg.coarse().n_faces,
            ),
            ratio: vec![1.0_f64; agg.coarse().n_cells],
            node_phi: vec![0.0_f64; agg.n_nodes()],
        };
        staged.push(StagedStreamLane {
            agg,
            bufs,
            total_dof: op.total_dof(),
            n_groups: op.n_groups,
            n_cells: op.n_cells,
            mode: op.mode,
        });
    }
    let gm = group_map.ok_or_else(|| {
        NeutronicsError::InvalidInput("missing coarse group map".to_owned())
    })?;
    Ok((gm, staged))
}

/// Forward eigenpairs of a batch of replicas streamed one `(MacroXsField, MultiGroupOperator)`
/// pair at a time into backend storage so only one fine-mesh operator resides on the host while
/// preparing `B` lanes (`M8c` 90 GB Blackwell Regime A / B without host RAM exhaustion).
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, mismatched lane sizes, upload/backend
/// errors, or non-convergence without fallback.
#[allow(
    clippy::too_many_arguments,
    reason = "streams per-lane operators into backend storage before running lockstep resident CMFD"
)]
pub fn solve_eigenvalue_cmfd_resident_batched_streaming<B, BL, UL, FB, RF>(
    mesh: &dyn GeometryEngine,
    n_lanes: usize,
    guesses: &[Option<(&FluxVec, f64)>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    build_lane: BL,
    upload_lane: UL,
    finish_backend: FB,
    mut rebuild_fallback_op: RF,
) -> Result<Vec<Result<CmfdEigenSolution, NeutronicsError>>, NeutronicsError>
where
    B: StreamingBatchedBackend,
    BL: FnMut(usize) -> Result<(MacroXsField, MultiGroupOperator), NeutronicsError>,
    UL: FnMut(
        usize,
        &MacroXsField,
        &MultiGroupOperator,
        &ResidentTables<'_>,
    ) -> Result<(), NeutronicsError>,
    FB: FnOnce() -> Result<B, NeutronicsError>,
    RF: FnMut(usize) -> Result<MultiGroupOperator, NeutronicsError>,
{
    if n_lanes == 0 {
        return Ok(Vec::new());
    }
    if guesses.len() != n_lanes {
        return Err(NeutronicsError::InvalidInput(format!(
            "streaming batched CMFD guesses length {} != {n_lanes}",
            guesses.len()
        )));
    }
    if cmfd_cfg.group_mode != CmfdGroupMode::OneGroup {
        return Err(NeutronicsError::InvalidInput(
            "resident CMFD needs 1G coarse groups".to_string(),
        ));
    }
    let cell_volumes = mesh.cell_volumes();
    let (group_map, staged) = stage_streaming_lanes(
        mesh,
        n_lanes,
        eigen_cfg,
        cmfd_cfg,
        tol,
        build_lane,
        upload_lane,
    )?;
    let mut lanes: Vec<StreamedLane<'_>> = staged
        .into_iter()
        .map(|s| StreamedLane {
            agg: s.agg,
            bufs: s.bufs,
            st: new_state(),
            total_dof: s.total_dof,
            n_groups: s.n_groups,
            n_cells: s.n_cells,
            mode: s.mode,
            cell_volumes,
            group_map: &group_map,
        })
        .collect();

    let mut raw_backend = finish_backend()?;
    if raw_backend.lanes() != n_lanes {
        return Err(NeutronicsError::InvalidInput(
            "batched backend lane count differs from the batch".to_string(),
        ));
    }
    let mut results: Vec<Option<Result<CmfdEigenSolution, NeutronicsError>>> =
        (0..n_lanes).map(|_| None).collect();
    let mut active = vec![true; n_lanes];
    {
        let mut backend = StreamingAdapter(&mut raw_backend);
        cycle_init(guesses, &mut lanes, &mut backend, eigen_cfg, cmfd_cfg, tol)?;
    }
    for cycle in 0..cmfd_cfg.max_cycles {
        if !active.iter().any(|&a| a) {
            break;
        }
        let coarse =
            streaming_coarse_half(&mut lanes, &mut raw_backend, &active, cmfd_cfg, tol)?;
        let mut backend = StreamingAdapter(&mut raw_backend);
        let dq = cycle_fine_half(
            &mut lanes,
            &mut backend,
            &mut active,
            &mut results,
            coarse,
            eigen_cfg,
            cmfd_cfg,
            tol,
        )?;
        for l in cycle_end_stalled(&mut lanes, &mut active, cycle, &dq, cmfd_cfg, tol) {
            let op_l = rebuild_fallback_op(l)?;
            results[l] = Some(lane_fallback_with_op(
                &lanes[l],
                l,
                &op_l,
                eigen_cfg,
                tol,
                &mut backend,
            ));
        }
    }
    let mut backend = StreamingAdapter(&mut raw_backend);
    Ok(results
        .into_iter()
        .zip(&lanes)
        .enumerate()
        .map(|(l, (r, lane))| match r {
            Some(r) => r,
            None if cmfd_cfg.allow_wielandt_fallback => {
                let op_l = rebuild_fallback_op(l)?;
                lane_fallback_with_op(lane, l, &op_l, eigen_cfg, tol, &mut backend)
            }
            None => Err(NeutronicsError::NonConverged(format!(
                "streaming batched resident CMFD lane {l} did not converge in {} cycles (last k={})",
                cmfd_cfg.max_cycles, lane.st.k
            ))),
        })
        .collect())
}
