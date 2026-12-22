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
    CmfdEigenSolution, CmfdMeshCache, CmfdMeshTopology, CoarseGroupMap, CoarseOutcome,
    CoarseRequest, CoarseRestriction, CoarseSystem, Direction, EigenConfig,
    EigenSolution, EigenTol, FluxVec, GeometryEngine, HostResidentBackend, HostRestrict,
    Instant, MacroXsField, MultiGroupOperator, ResidentBuffers, ResidentCmfdBackend,
    ResidentProblem, ResidentState, ResidentTables, SpatialAgg, assemble_coarse_state,
    build_tables, canonicalize_sign_meta, coarse_adaptive_schedule, coarse_solve_state,
    damping_accepts_convergence, damping_level_next, damping_omega, eisenstat_walker_tol,
    elapsed_ns, no_progress, node_prolong_ratios, progress_best_cycle,
    resident_cmfd_unsupported, restart_progress_on_failed_check, solve_assembled_state,
    validate_cmfd_inputs, wielandt_fallback_solution,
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

    // functions
    /// Whether [`Self::coarse_eigen_batch`] solves the masked lanes' node problems.
    fn offers_coarse_eigen_batch(&self) -> bool {
        false
    }

    /// Batched device-shaped eigensolve of the masked lanes' assembled node problems.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel or transfer failure.
    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, NeutronicsError> {
        let _ = (systems, reqs, phis);
        Ok(vec![CoarseOutcome::NotOffered; mask.len()])
    }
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

    // functions
    /// Whether [`Self::coarse_eigen_batch`] solves the masked lanes' node problems.
    fn offers_coarse_eigen_batch(&self) -> bool {
        false
    }

    /// Batched device-shaped eigensolve of the masked lanes' assembled node problems.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel or transfer failure.
    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, NeutronicsError> {
        let _ = (systems, reqs, phis);
        Ok(vec![CoarseOutcome::NotOffered; mask.len()])
    }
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
    fn coarse_system(&self) -> CoarseSystem<'_>;
    fn take_node_phi(&mut self) -> Vec<f64>;
    fn put_node_phi(&mut self, phi: Vec<f64>);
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

    fn coarse_system(&self) -> CoarseSystem<'_> {
        self.agg.coarse_system()
    }

    fn take_node_phi(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.bufs.node_phi)
    }

    fn put_node_phi(&mut self, phi: Vec<f64>) {
        self.bufs.node_phi = phi;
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

    fn coarse_system(&self) -> CoarseSystem<'_> {
        self.agg.coarse_system()
    }

    fn take_node_phi(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.bufs.node_phi)
    }

    fn put_node_phi(&mut self, phi: Vec<f64>) {
        self.bufs.node_phi = phi;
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
    fn offers_coarse_eigen_batch(&self) -> bool;
    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, NeutronicsError>;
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
    fn offers_coarse_eigen_batch(&self) -> bool {
        BatchedResidentBackend::offers_coarse_eigen_batch(self)
    }
    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, NeutronicsError> {
        BatchedResidentBackend::coarse_eigen_batch(self, mask, systems, reqs, phis)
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
    fn offers_coarse_eigen_batch(&self) -> bool {
        self.0.offers_coarse_eigen_batch()
    }
    fn coarse_eigen_batch(
        &mut self,
        mask: &[bool],
        systems: &[Option<CoarseSystem<'_>>],
        reqs: &[CoarseRequest],
        phis: &mut [Vec<f64>],
    ) -> Result<Vec<CoarseOutcome>, NeutronicsError> {
        self.0.coarse_eigen_batch(mask, systems, reqs, phis)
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

/// Assembles coarse operators on the host, solves active lanes via `backend.coarse_eigen_batch`,
/// and computes prolongation ratios in parallel.
fn finish_coarse_half_device<L: CycleLaneState + Send, B: CycleBackendOps>(
    lanes: &mut [L],
    backend: &mut B,
    active: &[bool],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
) -> Result<(Vec<f64>, Vec<bool>), NeutronicsError> {
    let preps: Vec<Option<((f64, usize), CoarseRequest)>> = lanes
        .par_iter_mut()
        .zip(active.par_iter())
        .map(|(lane, &on)| {
            if !on {
                return None;
            }
            let (agg, bufs, st, _, group_map) = lane.coarse_refs();
            let sched = coarse_adaptive_schedule(
                st.outer_rel,
                tol.fiss_tol,
                cmfd_cfg.coarse_max_outer,
            );
            agg.load_restriction(&bufs.restriction);
            assemble_coarse_state(agg, group_map, cmfd_cfg);
            agg.prepare_coarse_system();
            Some((
                sched,
                CoarseRequest::new(st.k, sched.0, sched.1, cmfd_cfg.coarse_max_inner),
            ))
        })
        .collect();
    let mut phis: Vec<Vec<f64>> = lanes
        .iter_mut()
        .map(CycleLaneState::take_node_phi)
        .collect();
    let reqs: Vec<CoarseRequest> = preps
        .iter()
        .map(|p| p.map_or_else(|| CoarseRequest::new(1.0, 1.0, 0, 0), |(_, r)| r))
        .collect();
    let outcomes_res = {
        let systems: Vec<Option<CoarseSystem<'_>>> = lanes
            .iter()
            .zip(active)
            .map(|(lane, &on)| on.then(|| lane.coarse_system()))
            .collect();
        backend.coarse_eigen_batch(active, &systems, &reqs, &mut phis)
    };
    for (lane, phi) in lanes.iter_mut().zip(phis) {
        lane.put_node_phi(phi);
    }
    let outcomes = outcomes_res?;
    Ok(lanes
        .par_iter_mut()
        .zip(active.par_iter())
        .zip(preps.par_iter())
        .zip(outcomes.par_iter())
        .map(|(((lane, &on), prep), outcome)| {
            if !on {
                return (0.0, false);
            }
            let Some((sched, _)) = *prep else {
                return (0.0, false);
            };
            let (agg, bufs, st, cell_volumes, group_map) = lane.coarse_refs();
            let solved = match *outcome {
                CoarseOutcome::Solved { k, .. } => {
                    agg.store_coarse_solution(&bufs.node_phi);
                    Some(k)
                }
                CoarseOutcome::Failed => None,
                CoarseOutcome::NotOffered => {
                    solve_assembled_state(agg, group_map, cmfd_cfg, sched, st.k)
                }
            };
            let Some(k_c) = solved else {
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
        })
        .unzip())
}

/// Runs coarse-node aggregation and eigenvalue solves across all active lanes (on device when
/// `backend.offers_coarse_eigen_batch()`, otherwise in parallel on the host).
fn finish_coarse_half<L: CycleLaneState + Send, B: CycleBackendOps>(
    lanes: &mut [L],
    backend: &mut B,
    active: &[bool],
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    t_cmfd: Instant,
) -> Result<(Vec<f64>, Vec<bool>), NeutronicsError> {
    let (k_est, prolonged) = if backend.offers_coarse_eigen_batch() {
        finish_coarse_half_device(lanes, backend, active, cmfd_cfg, tol)?
    } else {
        // The lanes' node solves are independent: they run in parallel on the host.
        lanes
            .par_iter_mut()
            .zip(active.par_iter())
            .map(|(lane, &on)| {
                if on {
                    lane_coarse_half(lane, cmfd_cfg, tol)
                } else {
                    (0.0, false)
                }
            })
            .unzip()
    };
    let cmfd_ns = elapsed_ns(t_cmfd);
    for (lane, _) in lanes.iter_mut().zip(active).filter(|(_, a)| **a) {
        let st = lane.st_mut();
        st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(cmfd_ns);
        st.cmfd_cycles += 1;
    }
    Ok((k_est, prolonged))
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
    finish_coarse_half(lanes, backend, active, cmfd_cfg, tol, t_cmfd)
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
    let mut adapter = StreamingAdapter(backend);
    finish_coarse_half(lanes, &mut adapter, active, cmfd_cfg, tol, t_cmfd)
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
    let topo = CmfdMeshTopology::build(mesh, first.op.cell_pattern(), false)?;
    let caches: Vec<CmfdMeshCache> = members
        .par_iter()
        .map(|m| {
            if topo.matches_pattern(m.op.n_cells, m.op.cell_pattern()) {
                CmfdMeshCache::from_topology(
                    mesh,
                    &topo,
                    m.xs,
                    m.op.mode,
                    &group_map,
                    Direction::Forward,
                )
            } else {
                let t = CmfdMeshTopology::build(mesh, m.op.cell_pattern(), false)?;
                CmfdMeshCache::from_topology(
                    mesh,
                    &t,
                    m.xs,
                    m.op.mode,
                    &group_map,
                    Direction::Forward,
                )
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut lanes = build_lanes(mesh, members, &caches, &group_map, cmfd_cfg)?;
    let mut backend = {
        let tables = lanes
            .par_iter()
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

/// Mesh-invariant index and area tables shared across all streaming lanes on the same mesh.
struct SharedStreamingGeom {
    cif_ptr: Vec<u32>,
    cif_owner: Vec<u32>,
    cif_neighbor: Vec<u32>,
    cif_sign: Vec<f64>,
    cif_area: Vec<f64>,
    bnd_owner: Vec<u32>,
    bnd_area: Vec<f64>,
    node_indptr: Vec<u32>,
    cell_to_node: Vec<u32>,
    cif_fine: Vec<(usize, f64)>,
    node_volumes: Vec<f64>,
    block: usize,
    n_nodes: usize,
}

impl SharedStreamingGeom {
    // constructors
    fn build(
        topo: &CmfdMeshTopology,
        plan: &AggPlan,
        block: usize,
    ) -> Result<Self, NeutronicsError> {
        let to_u32 = |v: usize| {
            u32::try_from(v).map_err(|_| {
                NeutronicsError::InvalidInput(
                    "resident CMFD index exceeds u32".to_owned(),
                )
            })
        };
        let cif_ptr = plan
            .cif_ptr
            .iter()
            .map(|&v| to_u32(v))
            .collect::<Result<Vec<_>, _>>()?;
        let mut cif_owner = Vec::with_capacity(plan.cif_fine.len());
        let mut cif_neighbor = Vec::with_capacity(plan.cif_fine.len());
        let mut cif_sign = Vec::with_capacity(plan.cif_fine.len());
        for &(int_idx, s) in &plan.cif_fine {
            let f = &topo.interior_faces[int_idx];
            cif_owner.push(to_u32(f.owner)?);
            cif_neighbor.push(to_u32(f.neighbor)?);
            cif_sign.push(s);
        }
        let cif_area = plan.coarse.interior_faces.iter().map(|f| f.area).collect();
        let mut bnd_owner = Vec::with_capacity(topo.boundary_faces.len());
        let mut bnd_area = Vec::with_capacity(topo.boundary_faces.len());
        for bf in &topo.boundary_faces {
            bnd_owner.push(to_u32(bf.owner)?);
            bnd_area.push(bf.area);
        }
        let (node_indptr, cell_to_node) = if let Some(part) = plan.agg.partition() {
            let ni = part
                .node_indptr()
                .iter()
                .map(|&v| to_u32(v))
                .collect::<Result<Vec<_>, _>>()?;
            let c2n = part
                .cell_to_node()
                .iter()
                .map(|&v| to_u32(v))
                .collect::<Result<Vec<_>, _>>()?;
            (ni, c2n)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            cif_ptr,
            cif_owner,
            cif_neighbor,
            cif_sign,
            cif_area,
            bnd_owner,
            bnd_area,
            node_indptr,
            cell_to_node,
            cif_fine: plan.cif_fine.clone(),
            node_volumes: plan.coarse.cell_volumes.clone(),
            block,
            n_nodes: plan.coarse.n_cells,
        })
    }
}

/// Per-stage wall-clock timing breakdown `[s]` of [`solve_eigenvalue_cmfd_resident_batched_shared_base`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BatchedStageTimings {
    /// Parallel host build of streaming restriction/fission tables.
    pub tables_s: f64,
    /// Backend construction, shared-base overlay extraction, and H2D upload.
    pub backend_setup_s: f64,
    /// Initial warm/cold setup sweeps and `save_best`.
    pub init_s: f64,
    /// Batched restriction plus parallel host coarse eigensolves.
    pub coarse_s: f64,
    /// Batched prolongation, fine sweeps, deltas, and residual checks.
    pub fine_s: f64,
}

/// Borrowed XS arrays extracted from [`OwnedStreamingTables`] so `cif_tau`/`bnd_h` can move
/// into [`ResidentTables`] without cloning.
struct OwnedStreamingXs {
    sig_t: Vec<f64>,
    d0: Vec<f64>,
    scat_col: Vec<f64>,
    sum_s_unw: Vec<f64>,
    chi_coarse: Vec<f64>,
}

/// Per-lane XS-dependent streaming tables (skips intra-node interior faces and topology clones).
struct OwnedStreamingTables {
    sig_t: Vec<f64>,
    d0: Vec<f64>,
    scat_col: Vec<f64>,
    sum_s_unw: Vec<f64>,
    chi_coarse: Vec<f64>,
    cif_tau: Vec<f64>,
    bnd_h: Vec<[f64; 2]>,
}

impl OwnedStreamingTables {
    // constructors
    fn build(
        mesh: &dyn GeometryEngine,
        topo: &CmfdMeshTopology,
        geom: &SharedStreamingGeom,
        xs: &MacroXsField,
        mode: TransportMode,
        gm: &CoarseGroupMap,
    ) -> Result<Self, NeutronicsError> {
        let faces_desc = mesh.faces();
        let bnd_entries: Vec<(usize, f64, &atome_mesh::BoundaryCond)> = topo
            .bnd_meta
            .iter()
            .map(|&(owner, d_own, f_idx)| match faces_desc.get(f_idx) {
                Some(f) => match &f.kind {
                    atome_mesh::FaceKind::Boundary(bc) => Ok((owner, d_own, bc)),
                    atome_mesh::FaceKind::Interior { .. } => {
                        Err(NeutronicsError::InvalidInput(format!(
                            "CMFD topology face {f_idx} is no longer a boundary"
                        )))
                    }
                },
                None => Err(NeutronicsError::InvalidInput(format!(
                    "CMFD topology face {f_idx} out of bounds"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cif_tau = crate::cmfd::mesh_cache::cif_face_conductances(
            &topo.interior_faces,
            &geom.cif_fine,
            xs,
        )?;
        let bnd_h = CmfdMeshCache::build_boundary_table(&bnd_entries, mode, xs)?;
        let (scat_col, sum_s_unw, chi_coarse) =
            crate::cmfd::mesh_cache::precompute_scatter_and_chi(xs, gm, false);
        let ng = xs.n_groups;
        Ok(Self {
            sig_t: crate::cmfd::mesh_cache::expand_state_array_par(
                xs,
                xs.state_sig_t(),
                ng,
            ),
            d0: crate::cmfd::mesh_cache::expand_state_array_par(xs, xs.state_d0(), ng),
            scat_col,
            sum_s_unw,
            chi_coarse,
            cif_tau,
            bnd_h,
        })
    }

    // functions
    /// Splits this table into borrowed XS arrays and owned face/boundary tables for zero-copy upload.
    fn into_parts(self) -> (OwnedStreamingXs, Vec<f64>, Vec<[f64; 2]>) {
        (
            OwnedStreamingXs {
                sig_t: self.sig_t,
                d0: self.d0,
                scat_col: self.scat_col,
                sum_s_unw: self.sum_s_unw,
                chi_coarse: self.chi_coarse,
            },
            self.cif_tau,
            self.bnd_h,
        )
    }

    /// Borrows `xs` while moving `cif_tau` and `bnd_h` into [`ResidentTables`] without cloning.
    fn take_resident_tables<'a>(
        xs: &'a OwnedStreamingXs,
        (cif_tau, bnd_h): (Vec<f64>, Vec<[f64; 2]>),
        topo: &'a CmfdMeshTopology,
        geom: &'a SharedStreamingGeom,
        (nu_sig_f, chi): (&'a [f64], &'a [f64]),
        n_groups: usize,
        cmfd_cfg: &CmfdConfig,
    ) -> ResidentTables<'a> {
        ResidentTables {
            adjoint: false,
            n_cells: topo.n_cells,
            n_groups,
            block: geom.block,
            n_nodes: geom.n_nodes,
            flux_floor: cmfd_cfg.flux_floor,
            bz2: topo.bz2,
            cell_volumes: &topo.cell_volumes,
            node_volumes: &geom.node_volumes,
            sig_t: &xs.sig_t,
            d0: &xs.d0,
            scat_col: &xs.scat_col,
            prod: nu_sig_f,
            sum_s_unw: &xs.sum_s_unw,
            chi_cell: &xs.chi_coarse,
            nu_sig_f,
            chi,
            cif_ptr: geom.cif_ptr.clone(),
            cif_owner: geom.cif_owner.clone(),
            cif_neighbor: geom.cif_neighbor.clone(),
            cif_sign: geom.cif_sign.clone(),
            cif_tau,
            cif_area: geom.cif_area.clone(),
            bnd_owner: geom.bnd_owner.clone(),
            bnd_area: geom.bnd_area.clone(),
            bnd_h,
            node_indptr: geom.node_indptr.clone(),
            cell_to_node: geom.cell_to_node.clone(),
        }
    }

    fn as_resident_tables<'a>(
        &'a self,
        topo: &'a CmfdMeshTopology,
        geom: &'a SharedStreamingGeom,
        op: &'a MultiGroupOperator,
        cmfd_cfg: &CmfdConfig,
    ) -> ResidentTables<'a> {
        ResidentTables {
            adjoint: false,
            n_cells: topo.n_cells,
            n_groups: op.n_groups,
            block: geom.block,
            n_nodes: geom.n_nodes,
            flux_floor: cmfd_cfg.flux_floor,
            bz2: topo.bz2,
            cell_volumes: &topo.cell_volumes,
            node_volumes: &geom.node_volumes,
            sig_t: &self.sig_t,
            d0: &self.d0,
            scat_col: &self.scat_col,
            prod: &op.nu_sig_f,
            sum_s_unw: &self.sum_s_unw,
            chi_cell: &self.chi_coarse,
            nu_sig_f: &op.nu_sig_f,
            chi: &op.chi,
            cif_ptr: geom.cif_ptr.clone(),
            cif_owner: geom.cif_owner.clone(),
            cif_neighbor: geom.cif_neighbor.clone(),
            cif_sign: geom.cif_sign.clone(),
            cif_tau: self.cif_tau.clone(),
            cif_area: geom.cif_area.clone(),
            bnd_owner: geom.bnd_owner.clone(),
            bnd_area: geom.bnd_area.clone(),
            bnd_h: self.bnd_h.clone(),
            node_indptr: geom.node_indptr.clone(),
            cell_to_node: geom.cell_to_node.clone(),
        }
    }
}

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

/// Builds the lane-0 shared topology, `AggPlan`, and `SharedStreamingGeom` once per batch.
fn init_streaming_shared(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    cmfd_cfg: &CmfdConfig,
) -> Result<
    (
        CoarseGroupMap,
        CmfdMeshTopology,
        std::sync::Arc<AggPlan>,
        SharedStreamingGeom,
    ),
    NeutronicsError,
> {
    let gm = CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?;
    let topo = CmfdMeshTopology::build(mesh, op.cell_pattern(), false)?;
    let shell = CmfdMeshCache::shell_from_topology(
        &topo,
        xs.n_groups,
        op.mode,
        Direction::Forward,
    );
    let block = cmfd_cfg.spatial_block.max(1);
    let plan = AggState::build_plan(
        mesh,
        &shell,
        gm.n_coarse,
        SpatialAgg::uniform(topo.n_cells, block)?,
    )?;
    let geom = SharedStreamingGeom::build(&topo, &plan, block)?;
    Ok((gm, topo, plan, geom))
}

/// Builds a [`StagedStreamLane`] from the shared [`AggPlan`].
fn make_staged_lane(
    plan: &std::sync::Arc<AggPlan>,
    n_cells: usize,
    n_groups: usize,
    total_dof: usize,
    mode: TransportMode,
    gm: &CoarseGroupMap,
    cmfd_cfg: &CmfdConfig,
) -> StagedStreamLane {
    let agg = AggState::from_shared_plan(
        std::sync::Arc::clone(plan),
        n_cells,
        gm.n_coarse,
        cmfd_cfg.coarse_gmres_restart,
    );
    let bufs = ResidentBuffers {
        restriction: CoarseRestriction::zeros(agg.coarse().n_cells, agg.coarse().n_faces),
        ratio: vec![1.0_f64; agg.coarse().n_cells],
        node_phi: vec![0.0_f64; agg.n_nodes()],
    };
    StagedStreamLane {
        agg,
        bufs,
        total_dof,
        n_groups,
        n_cells,
        mode,
    }
}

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
    let (xs0, op0) = build_lane(0)?;
    validate_cmfd_inputs(&xs0, &op0, eigen_cfg, cmfd_cfg, tol)?;
    if let Some(why) = resident_cmfd_unsupported(&op0, cmfd_cfg) {
        return Err(NeutronicsError::InvalidInput(why.to_string()));
    }
    let first_shape = (op0.total_dof(), op0.n_groups);
    let (gm, topo, shared_plan, shared_geom) =
        init_streaming_shared(mesh, &xs0, &op0, cmfd_cfg)?;
    let mut staged = Vec::with_capacity(n_lanes);
    {
        let owned0 =
            OwnedStreamingTables::build(mesh, &topo, &shared_geom, &xs0, op0.mode, &gm)?;
        let tables0 = owned0.as_resident_tables(&topo, &shared_geom, &op0, cmfd_cfg);
        upload_lane(0, &xs0, &op0, &tables0)?;
        staged.push(make_staged_lane(
            &shared_plan,
            op0.n_cells,
            op0.n_groups,
            op0.total_dof(),
            op0.mode,
            &gm,
            cmfd_cfg,
        ));
    }
    drop((xs0, op0));

    for l in 1..n_lanes {
        let (xs, op) = build_lane(l)?;
        validate_cmfd_inputs(&xs, &op, eigen_cfg, cmfd_cfg, tol)?;
        if let Some(why) = resident_cmfd_unsupported(&op, cmfd_cfg) {
            return Err(NeutronicsError::InvalidInput(why.to_string()));
        }
        if (op.total_dof(), op.n_groups) != first_shape {
            return Err(NeutronicsError::InvalidInput(
                "batched resident CMFD lanes differ in size".to_string(),
            ));
        }
        if !topo.matches_pattern(op.n_cells, op.cell_pattern()) {
            return Err(NeutronicsError::InvalidInput(
                "batched resident CMFD lanes differ in mesh sparsity pattern".to_string(),
            ));
        }
        let owned =
            OwnedStreamingTables::build(mesh, &topo, &shared_geom, &xs, op.mode, &gm)?;
        let tables = owned.as_resident_tables(&topo, &shared_geom, &op, cmfd_cfg);
        upload_lane(l, &xs, &op, &tables)?;
        staged.push(make_staged_lane(
            &shared_plan,
            op.n_cells,
            op.n_groups,
            op.total_dof(),
            op.mode,
            &gm,
            cmfd_cfg,
        ));
    }
    Ok((gm, staged))
}

/// Built lane payload transferred from the producer thread to the uploader thread.
type BuiltStreamLane = Result<
    (
        usize,
        MacroXsField,
        MultiGroupOperator,
        OwnedStreamingTables,
    ),
    NeutronicsError,
>;

/// Double-buffered streaming stage: overlaps CPU build of lane `l + 1` with GPU upload of lane `l`
/// using a bounded channel of depth `1` so at most 2 host operators are live at once.
#[allow(
    clippy::too_many_arguments,
    reason = "pipelines CPU lane construction with backend upload while capping host RAM to 2 lanes"
)]
fn stage_streaming_lanes_pipelined<BL, UL>(
    mesh: &dyn GeometryEngine,
    n_lanes: usize,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    build_lane: BL,
    mut upload_lane: UL,
) -> Result<(CoarseGroupMap, Vec<StagedStreamLane>), NeutronicsError>
where
    BL: Fn(usize) -> Result<(MacroXsField, MultiGroupOperator), NeutronicsError> + Sync,
    UL: FnMut(
        usize,
        &MacroXsField,
        &MultiGroupOperator,
        &ResidentTables<'_>,
    ) -> Result<(), NeutronicsError>,
{
    let (xs0, op0) = build_lane(0)?;
    validate_cmfd_inputs(&xs0, &op0, eigen_cfg, cmfd_cfg, tol)?;
    if let Some(why) = resident_cmfd_unsupported(&op0, cmfd_cfg) {
        return Err(NeutronicsError::InvalidInput(why.to_string()));
    }
    let first_shape = (op0.total_dof(), op0.n_groups);
    let (gm, topo, shared_plan, shared_geom) =
        init_streaming_shared(mesh, &xs0, &op0, cmfd_cfg)?;
    let owned0 =
        OwnedStreamingTables::build(mesh, &topo, &shared_geom, &xs0, op0.mode, &gm)?;
    let mut staged = Vec::with_capacity(n_lanes);

    if n_lanes == 1 {
        let tables0 = owned0.as_resident_tables(&topo, &shared_geom, &op0, cmfd_cfg);
        upload_lane(0, &xs0, &op0, &tables0)?;
        staged.push(make_staged_lane(
            &shared_plan,
            op0.n_cells,
            op0.n_groups,
            op0.total_dof(),
            op0.mode,
            &gm,
            cmfd_cfg,
        ));
        return Ok((gm, staged));
    }

    let (tx, rx) = std::sync::mpsc::sync_channel::<BuiltStreamLane>(1);
    let topo_ref = &topo;
    let geom_ref = &shared_geom;
    let gm_ref = &gm;
    let build_ref = &build_lane;

    let upload_res: Result<(), NeutronicsError> = std::thread::scope(|scope| {
        scope.spawn(move || {
            for l in 1..n_lanes {
                let built = (|| {
                    let (xs, op) = build_ref(l)?;
                    validate_cmfd_inputs(&xs, &op, eigen_cfg, cmfd_cfg, tol)?;
                    if let Some(why) = resident_cmfd_unsupported(&op, cmfd_cfg) {
                        return Err(NeutronicsError::InvalidInput(why.to_string()));
                    }
                    if (op.total_dof(), op.n_groups) != first_shape {
                        return Err(NeutronicsError::InvalidInput(
                            "batched resident CMFD lanes differ in size".to_string(),
                        ));
                    }
                    if !topo_ref.matches_pattern(op.n_cells, op.cell_pattern()) {
                        return Err(NeutronicsError::InvalidInput(
                            "batched resident CMFD lanes differ in mesh sparsity pattern"
                                .to_string(),
                        ));
                    }
                    let owned = OwnedStreamingTables::build(
                        mesh, topo_ref, geom_ref, &xs, op.mode, gm_ref,
                    )?;
                    Ok((l, xs, op, owned))
                })();
                let is_err = built.is_err();
                if tx.send(built).is_err() || is_err {
                    break;
                }
            }
        });

        let tables0 = owned0.as_resident_tables(&topo, &shared_geom, &op0, cmfd_cfg);
        if let Err(e) = upload_lane(0, &xs0, &op0, &tables0) {
            drop(rx);
            return Err(e);
        }
        staged.push(make_staged_lane(
            &shared_plan,
            op0.n_cells,
            op0.n_groups,
            op0.total_dof(),
            op0.mode,
            &gm,
            cmfd_cfg,
        ));
        drop((owned0, xs0, op0));

        for _ in 1..n_lanes {
            let Ok(msg) = rx.recv() else {
                return Err(NeutronicsError::NonConverged(
                    "streaming lane producer exited early".to_string(),
                ));
            };
            let (l, xs, op, owned) = match msg {
                Ok(item) => item,
                Err(e) => {
                    drop(rx);
                    return Err(e);
                }
            };
            let tables = owned.as_resident_tables(&topo, &shared_geom, &op, cmfd_cfg);
            if let Err(e) = upload_lane(l, &xs, &op, &tables) {
                drop(rx);
                return Err(e);
            }
            staged.push(make_staged_lane(
                &shared_plan,
                op.n_cells,
                op.n_groups,
                op.total_dof(),
                op.mode,
                &gm,
                cmfd_cfg,
            ));
        }
        Ok(())
    });
    upload_res?;
    Ok((gm, staged))
}

/// Per-lane results and `(init_s, coarse_s, fine_s)` wall times for a staged streaming batch.
type StagedBatchTimedOut = (
    Vec<Result<CmfdEigenSolution, NeutronicsError>>,
    (f64, f64, f64),
);

/// Built streaming XS tables, moved face/boundary tables, and optional per-lane fission tables.
type SharedBaseLaneBuilt = (
    OwnedStreamingXs,
    Vec<f64>,
    Vec<[f64; 2]>,
    Option<(Vec<f64>, Vec<f64>)>,
);

/// Shared lockstep execution loop over already-staged streaming lanes, returning
/// `(results, (init_s, coarse_s, fine_s))`.
#[allow(
    clippy::too_many_arguments,
    reason = "runs lockstep resident CMFD cycles over pre-staged streaming lanes with stage timing"
)]
fn run_staged_streaming_batch_timed<B, FB, RF>(
    mesh: &dyn GeometryEngine,
    group_map: &CoarseGroupMap,
    staged: Vec<StagedStreamLane>,
    guesses: &[Option<(&FluxVec, f64)>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    finish_backend: FB,
    mut rebuild_fallback_op: RF,
) -> Result<StagedBatchTimedOut, NeutronicsError>
where
    B: StreamingBatchedBackend,
    FB: FnOnce() -> Result<B, NeutronicsError>,
    RF: FnMut(usize) -> Result<MultiGroupOperator, NeutronicsError>,
{
    let n_lanes = staged.len();
    let cell_volumes = mesh.cell_volumes();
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
            group_map,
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
    let t_init = Instant::now();
    {
        let mut backend = StreamingAdapter(&mut raw_backend);
        cycle_init(guesses, &mut lanes, &mut backend, eigen_cfg, cmfd_cfg, tol)?;
    }
    let init_s = t_init.elapsed().as_secs_f64();
    let (mut coarse_s, mut fine_s) = (0.0_f64, 0.0_f64);
    for cycle in 0..cmfd_cfg.max_cycles {
        if !active.iter().any(|&a| a) {
            break;
        }
        let t_c = Instant::now();
        let coarse =
            streaming_coarse_half(&mut lanes, &mut raw_backend, &active, cmfd_cfg, tol)?;
        coarse_s += t_c.elapsed().as_secs_f64();
        let t_f = Instant::now();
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
        fine_s += t_f.elapsed().as_secs_f64();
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
    let out = results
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
        .collect();
    Ok((out, (init_s, coarse_s, fine_s)))
}

/// Shared lockstep execution loop over already-staged streaming lanes.
#[allow(
    clippy::too_many_arguments,
    reason = "runs lockstep resident CMFD cycles over pre-staged streaming lanes"
)]
fn run_staged_streaming_batch<B, FB, RF>(
    mesh: &dyn GeometryEngine,
    group_map: &CoarseGroupMap,
    staged: Vec<StagedStreamLane>,
    guesses: &[Option<(&FluxVec, f64)>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    finish_backend: FB,
    rebuild_fallback_op: RF,
) -> Result<Vec<Result<CmfdEigenSolution, NeutronicsError>>, NeutronicsError>
where
    B: StreamingBatchedBackend,
    FB: FnOnce() -> Result<B, NeutronicsError>,
    RF: FnMut(usize) -> Result<MultiGroupOperator, NeutronicsError>,
{
    Ok(run_staged_streaming_batch_timed(
        mesh,
        group_map,
        staged,
        guesses,
        eigen_cfg,
        cmfd_cfg,
        tol,
        finish_backend,
        rebuild_fallback_op,
    )?
    .0)
}

/// Returns `true` when every cell whose state differs from `base_xs` has bitwise-identical
/// `nu_sig_f` and `chi` (allowing zero-copy sharing of `base_op`'s fission tables).
fn fission_tables_match_base(base_xs: &MacroXsField, lane_xs: &MacroXsField) -> bool {
    let ng = base_xs.n_groups;
    if lane_xs.n_cells != base_xs.n_cells || lane_xs.n_groups != ng {
        return false;
    }
    let (bn, bc) = (base_xs.state_nu_sig_f(), base_xs.state_chi());
    let (ln, lc) = (lane_xs.state_nu_sig_f(), lane_xs.state_chi());
    let n_b = base_xs.n_states();
    let n_l = lane_xs.n_states();
    let mut same_pair = vec![false; n_b.saturating_mul(n_l)];
    if same_pair.len() <= 65_536 {
        for sb in 0..n_b {
            for sl in 0..n_l {
                let (ob, ol) = (sb * ng, sl * ng);
                let ok = (0..ng).all(|g| {
                    bn[ob + g].to_bits() == ln[ol + g].to_bits()
                        && bc[ob + g].to_bits() == lc[ol + g].to_bits()
                });
                same_pair[sb * n_l + sl] = ok;
            }
        }
        return (0..base_xs.n_cells).all(|c| {
            let (sb, sl) = (base_xs.state_of_cell(c), lane_xs.state_of_cell(c));
            same_pair[sb * n_l + sl]
        });
    }
    (0..base_xs.n_cells).all(|c| {
        let (sb, sl) = (base_xs.state_of_cell(c), lane_xs.state_of_cell(c));
        let (ob, ol) = (sb * ng, sl * ng);
        (0..ng).all(|g| {
            bn[ob + g].to_bits() == ln[ol + g].to_bits()
                && bc[ob + g].to_bits() == lc[ol + g].to_bits()
        })
    })
}

/// Forward eigenpairs of a shared-base batch constructed directly from one base `(base_xs, base_op)`
/// plus per-lane `lane_xs` (skipping redundant full fine-mesh operator assemblies).
///
/// Returns `(per_lane_results, stage_timings)`.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid inputs, mismatched lane sizes, backend errors, or
/// non-convergence without fallback.
#[allow(
    clippy::too_many_arguments,
    reason = "shared-base batched driver threading base operator, lane XS, guesses, and backend factory"
)]
pub fn solve_eigenvalue_cmfd_resident_batched_shared_base<B, FB, RF>(
    mesh: &dyn GeometryEngine,
    base_xs: &MacroXsField,
    base_op: &MultiGroupOperator,
    lane_xs: &[&MacroXsField],
    guesses: &[Option<(&FluxVec, f64)>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    make_backend: FB,
    rebuild_fallback_op: RF,
) -> Result<
    (
        Vec<Result<CmfdEigenSolution, NeutronicsError>>,
        BatchedStageTimings,
    ),
    NeutronicsError,
>
where
    B: StreamingBatchedBackend,
    FB: FnOnce(&[ResidentTables<'_>]) -> Result<B, NeutronicsError>,
    RF: FnMut(usize) -> Result<MultiGroupOperator, NeutronicsError>,
{
    let n_lanes = lane_xs.len();
    if n_lanes == 0 {
        return Ok((Vec::new(), BatchedStageTimings::default()));
    }
    if guesses.len() != n_lanes {
        return Err(NeutronicsError::InvalidInput(format!(
            "shared-base batched CMFD guesses length {} != {n_lanes}",
            guesses.len()
        )));
    }
    validate_cmfd_inputs(base_xs, base_op, eigen_cfg, cmfd_cfg, tol)?;
    if let Some(why) = resident_cmfd_unsupported(base_op, cmfd_cfg) {
        return Err(NeutronicsError::InvalidInput(why.to_string()));
    }
    let t_tables = Instant::now();
    let (group_map, topo, shared_plan, shared_geom) =
        init_streaming_shared(mesh, base_xs, base_op, cmfd_cfg)?;
    let ng = base_op.n_groups;
    let built: Vec<SharedBaseLaneBuilt> = lane_xs
        .par_iter()
        .map(|&xs| {
            let owned = OwnedStreamingTables::build(
                mesh,
                &topo,
                &shared_geom,
                xs,
                base_op.mode,
                &group_map,
            )?;
            let own_fiss = if fission_tables_match_base(base_xs, xs) {
                None
            } else {
                Some((
                    crate::cmfd::mesh_cache::expand_state_array_par(
                        xs,
                        xs.state_nu_sig_f(),
                        ng,
                    ),
                    crate::cmfd::mesh_cache::expand_state_array_par(
                        xs,
                        xs.state_chi(),
                        ng,
                    ),
                ))
            };
            let (ox, tau, bnd) = owned.into_parts();
            Ok((ox, tau, bnd, own_fiss))
        })
        .collect::<Result<Vec<_>, NeutronicsError>>()?;
    let mut xs_parts = Vec::with_capacity(n_lanes);
    let mut faces = Vec::with_capacity(n_lanes);
    let mut fiss_parts = Vec::with_capacity(n_lanes);
    for (ox, tau, bnd, own_fiss) in built {
        xs_parts.push(ox);
        faces.push((tau, bnd));
        fiss_parts.push(own_fiss);
    }
    let mut tables = Vec::with_capacity(n_lanes);
    for ((ox, (tau, bnd)), own_fiss) in xs_parts.iter().zip(faces).zip(fiss_parts.iter())
    {
        let fiss_pair = match own_fiss {
            Some((nf, ch)) => (nf.as_slice(), ch.as_slice()),
            None => (base_op.nu_sig_f.as_slice(), base_op.chi.as_slice()),
        };
        tables.push(OwnedStreamingTables::take_resident_tables(
            ox,
            (tau, bnd),
            &topo,
            &shared_geom,
            fiss_pair,
            ng,
            cmfd_cfg,
        ));
    }
    let tables_s = t_tables.elapsed().as_secs_f64();
    let t_setup = Instant::now();
    let backend = make_backend(&tables)?;
    let backend_setup_s = t_setup.elapsed().as_secs_f64();
    drop(tables);
    drop((xs_parts, fiss_parts));
    let staged: Vec<StagedStreamLane> = (0..n_lanes)
        .map(|_| {
            make_staged_lane(
                &shared_plan,
                base_op.n_cells,
                base_op.n_groups,
                base_op.total_dof(),
                base_op.mode,
                &group_map,
                cmfd_cfg,
            )
        })
        .collect();
    let (res, (init_s, coarse_s, fine_s)) = run_staged_streaming_batch_timed(
        mesh,
        &group_map,
        staged,
        guesses,
        eigen_cfg,
        cmfd_cfg,
        tol,
        || Ok(backend),
        rebuild_fallback_op,
    )?;
    Ok((
        res,
        BatchedStageTimings {
            tables_s,
            backend_setup_s,
            init_s,
            coarse_s,
            fine_s,
        },
    ))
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
    rebuild_fallback_op: RF,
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
    let (group_map, staged) = stage_streaming_lanes(
        mesh,
        n_lanes,
        eigen_cfg,
        cmfd_cfg,
        tol,
        build_lane,
        upload_lane,
    )?;
    run_staged_streaming_batch(
        mesh,
        &group_map,
        staged,
        guesses,
        eigen_cfg,
        cmfd_cfg,
        tol,
        finish_backend,
        rebuild_fallback_op,
    )
}

/// Pipelined variant of [`solve_eigenvalue_cmfd_resident_batched_streaming`] overlapping CPU build
/// of lane `l + 1` with backend upload of lane `l` while bounding live host operators to `<= 2`.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, mismatched lane sizes, upload/backend
/// errors, or non-convergence without fallback.
#[allow(
    clippy::too_many_arguments,
    reason = "pipelines streaming lane construction with backend upload before lockstep resident CMFD"
)]
pub fn solve_eigenvalue_cmfd_resident_batched_streaming_pipelined<B, BL, UL, FB, RF>(
    mesh: &dyn GeometryEngine,
    n_lanes: usize,
    guesses: &[Option<(&FluxVec, f64)>],
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    build_lane: BL,
    upload_lane: UL,
    finish_backend: FB,
    rebuild_fallback_op: RF,
) -> Result<Vec<Result<CmfdEigenSolution, NeutronicsError>>, NeutronicsError>
where
    B: StreamingBatchedBackend,
    BL: Fn(usize) -> Result<(MacroXsField, MultiGroupOperator), NeutronicsError> + Sync,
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
    let (group_map, staged) = stage_streaming_lanes_pipelined(
        mesh,
        n_lanes,
        eigen_cfg,
        cmfd_cfg,
        tol,
        build_lane,
        upload_lane,
    )?;
    run_staged_streaming_batch(
        mesh,
        &group_map,
        staged,
        guesses,
        eigen_cfg,
        cmfd_cfg,
        tol,
        finish_backend,
        rebuild_fallback_op,
    )
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_data::{CsrMatrixF64, MacroXsArrays};
    use atome_mesh::{BoundaryCond, Hex2dMesh, HexSubdivision, HexZMesh};
    use std::sync::Arc;

    fn test_ring1_coords() -> Vec<atome_mesh::AxialCoord> {
        atome_mesh::hex_ring_coords(1)
    }

    fn synth_tri1_lane(
        mesh: &HexZMesh,
        scale: f64,
    ) -> (MacroXsField, MultiGroupOperator) {
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.10, 0.04 * scale, 0.12],
        });
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            1,
            MacroXsArrays {
                sig_t: vec![0.35; nc * ng],
                sig_tr: vec![0.30; nc * ng],
                sig_t2: vec![0.45; nc * ng],
                d0: (0..nc * ng)
                    .map(|k| {
                        1.1 + 0.01 * scale
                            + 0.001 * f64::from(u16::try_from(k % 7).unwrap_or(0))
                    })
                    .collect(),
                d2: vec![0.5; nc * ng],
                sig_a: vec![0.05; nc * ng],
                nu_sig_f: vec![0.09 * scale; nc * ng],
                kappa_prompt_sig_f: vec![1.2e-12; nc * ng],
                kappa_decay_sig_f: vec![0.5e-13; nc * ng],
                chi: [0.8, 0.2].repeat(nc),
                chi_p: [0.8, 0.2].repeat(nc),
                chi_d: [0.8, 0.2].repeat(nc),
                beta_i: vec![0.0035; nc],
                inv_vel: vec![1.0e-7; nc * ng],
                sig_s0: vec![s0; nc],
            },
        )
        .unwrap();
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            mesh,
            &xs,
            crate::krylov::PrecondKind::BlockJacobi,
        )
        .unwrap();
        (xs, op)
    }

    #[test]
    fn cif_face_conductances_matches_full_gather_bitwise() {
        let coords = test_ring1_coords();
        let regs2d = vec![0_usize; coords.len()];
        let base = Hex2dMesh::new(
            &coords,
            &regs2d,
            17.0,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let mesh = HexZMesh::new(
            base,
            vec![0.0, 10.0, 20.0, 30.0, 40.0],
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let (xs, op) = synth_tri1_lane(&mesh, 1.0);
        let gm = CoarseGroupMap::build(xs.n_groups, CmfdGroupMode::OneGroup).unwrap();
        let topo = CmfdMeshTopology::build(&mesh, op.cell_pattern(), false).unwrap();
        let full_cache = CmfdMeshCache::from_topology(
            &mesh,
            &topo,
            &xs,
            op.mode,
            &gm,
            Direction::Forward,
        )
        .unwrap();
        let plan = AggState::build_plan(
            &mesh,
            &full_cache,
            gm.n_coarse,
            SpatialAgg::uniform(topo.n_cells, 6).unwrap(),
        )
        .unwrap();
        let agg = AggState::from_shared_plan(plan.clone(), topo.n_cells, gm.n_coarse, 10);
        let p = ResidentProblem {
            op: &op,
            xs: &xs,
            cache: &full_cache,
            group_map: &gm,
            dir: Direction::Forward,
            keff_fwd: None,
        };
        let full_tables = build_tables(
            &p,
            &agg,
            &CmfdConfig {
                spatial_block: 6,
                ..CmfdConfig::default()
            },
        )
        .unwrap();
        let geom = SharedStreamingGeom::build(&topo, &plan, 6).unwrap();
        let owned =
            OwnedStreamingTables::build(&mesh, &topo, &geom, &xs, op.mode, &gm).unwrap();
        assert_eq!(owned.cif_tau.len(), full_tables.cif_tau.len());
        assert!(
            owned.cif_tau.len() < full_cache.fine_tau0_fm.len(),
            "expected intra-hex faces to be skipped"
        );
        assert!(
            owned
                .cif_tau
                .iter()
                .zip(&full_tables.cif_tau)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn pipelined_streaming_matches_sequential_bitwise() {
        let coords = test_ring1_coords();
        let regs2d = vec![0_usize; coords.len()];
        let base = Hex2dMesh::new(
            &coords,
            &regs2d,
            17.0,
            HexSubdivision::Tri(1),
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let mesh = HexZMesh::new(
            base,
            vec![0.0, 10.0, 20.0, 30.0],
            None,
            BoundaryCond::Vacuum,
        )
        .unwrap();
        let lanes: Vec<_> = [1.0, 1.02, 0.98, 1.05]
            .into_iter()
            .map(|s| synth_tri1_lane(&mesh, s))
            .collect();
        let xs_refs: Vec<&MacroXsField> = lanes.iter().map(|(x, _)| x).collect();
        let op_refs: Vec<&MultiGroupOperator> = lanes.iter().map(|(_, o)| o).collect();
        let guesses = vec![None; lanes.len()];
        let eigen_cfg = EigenConfig::default();
        let cmfd_cfg = CmfdConfig {
            spatial_block: 6,
            ..CmfdConfig::default()
        };
        let tol = EigenTol {
            k_tol: 1.0e-8,
            flux_tol: 1.0e-7,
            fiss_tol: 1.0e-7,
            inner_floor: 1.0e-10,
        };
        let seq = solve_eigenvalue_cmfd_resident_batched_streaming(
            &mesh,
            lanes.len(),
            &guesses,
            &eigen_cfg,
            &cmfd_cfg,
            &tol,
            |l| Ok(lanes[l].clone()),
            |_, _, _, _| Ok(()),
            || HostStreamingBackend::new(&mesh, &xs_refs, &op_refs, &cmfd_cfg),
            |l| Ok(lanes[l].1.clone()),
        )
        .unwrap();
        let pipe = solve_eigenvalue_cmfd_resident_batched_streaming_pipelined(
            &mesh,
            lanes.len(),
            &guesses,
            &eigen_cfg,
            &cmfd_cfg,
            &tol,
            |l| Ok(lanes[l].clone()),
            |_, _, _, _| Ok(()),
            || HostStreamingBackend::new(&mesh, &xs_refs, &op_refs, &cmfd_cfg),
            |l| Ok(lanes[l].1.clone()),
        )
        .unwrap();
        assert_eq!(seq.len(), pipe.len());
        for (a, b) in seq.into_iter().zip(pipe) {
            let (sa, sb) = (a.unwrap(), b.unwrap());
            assert_eq!(sa.solution.keff.to_bits(), sb.solution.keff.to_bits());
            assert!(
                sa.solution
                    .flux
                    .0
                    .iter()
                    .zip(&sb.solution.flux.0)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }
}
