// SPDX-License-Identifier: MIT

//! Device-resident `odCMFD` driver (`M8b` GPU path, host-emulated for verification).
//!
//! [`solve_eigenvalue_cmfd_resident`] runs the cycle of [`super::solve_eigenvalue_cmfd`] on the
//! aggregated `1G` coarse problem (`CmfdConfig::spatial_block` cells per node, Creusot `C27`), but
//! every operation on fine-mesh vectors goes through a [`ResidentCmfdBackend`] that owns them: on a
//! GPU they never leave the device. Per cycle only the node restriction (`~3 MB` for `Tri(1) × 40`)
//! goes down and one prolongation ratio per node goes up; the node assembly runs on the host, the
//! node eigensolve on the host (CPU code) or on the device ([`ResidentCmfdBackend::coarse_eigen`]).
//! `spatial_block = 1` uses the trivial aggregation (one node per cell).
//!
//! [`HostResidentBackend`] implements the backend with the CPU kernels in the CPU driver's exact
//! arithmetic order, so for `spatial_block >= 2` the resident driver reproduces
//! [`super::solve_eigenvalue_cmfd`] bitwise (`tests/m7b_cmfd.rs`); for `spatial_block = 1` the CPU
//! driver keeps its cell-level path and the two agree to the solve tolerance (same fixed point).
//! Its operations define what a device backend computes:
//! - **restriction** of `phi` (fine `SP3`, group-major `[g][2 cell + m]`): per cell the scalar flux
//!   `p0_g = x0 - 2 x1` and `p0h_g = x0`; the cell collapse of `collapse_cell_1g_item`; then per
//!   node the volume- and flux-weighted sums of `aggregate_cells` (`chi` weighted by the cell
//!   fission rate); per coarse interior face the oriented sum over its fine members of
//!   `sum_g tau0 (p0h_own - p0h_nei)` (4-way partial sums, as `compute_interior_aj`) over the face
//!   area; per fine boundary face `area * sum_g (h00 p0h + h02 x1)` over the area;
//! - **prolongation** `phi_w = phi * ratio[cell / block]` on every group and moment;
//! - **fission** `q = F phi` (`F^T` for the adjoint) as `MultiGroupOperator::apply_f_into`.

use crate::NeutronicsError;
use std::time::Instant;

use atome_data::{EigenTol, FluxVec, MacroXsField};
use atome_kernel::damping::{
    damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_kernel::stall::{no_progress, progress_best_cycle};
use atome_mesh::GeometryEngine;

use super::agg::{
    AggPlan, AggState, SpatialAgg, assemble_coarse_state, coarse_solve_state,
    solve_assembled_state,
};
use super::coarse_iter::{
    CoarseOutcome, CoarseRequest, CoarseSystem, HostCoarseLinAlg, coarse_eigen_iterate,
};
use rayon::prelude::*;

use super::{
    CMFD_NO_PROGRESS_CYCLES, CMFD_RESIDUAL_FLOOR, CellCollapseBuffers, CmfdConfig,
    CmfdEigenSolution, CmfdGroupMode, CmfdMeshCache, CmfdMeshTopology, CoarseGroupMap,
    CpuFineGroupSweeper, Direction, FineGroupSweeper, PRECOMPUTE_PAR_MIN_CELL_GROUPS,
    SpatialPartition, canonicalize_sign, canonicalize_sign_meta,
    coarse_adaptive_schedule, collapse_cell_xs_into, fine_eigen_residual_ws,
    restart_progress_on_failed_check, step_deltas, validate_cmfd_inputs,
    validate_eigen_tol, wielandt_fallback_solution,
};
use crate::eigen::{EigenConfig, EigenSolution, EigenSolverKind, MultiGroupOperator};
use crate::krylov::{dot, eisenstat_walker_tol, elapsed_ns};
use crate::sp3::TransportMode;

mod batched;
pub use batched::{
    BatchMember, BatchedResidentBackend, BatchedStageTimings, HostBatchedBackend,
    HostStreamingBackend, InnerCfg, StreamingBatchedBackend,
    solve_eigenvalue_cmfd_resident_batched,
    solve_eigenvalue_cmfd_resident_batched_shared_base,
    solve_eigenvalue_cmfd_resident_batched_streaming,
    solve_eigenvalue_cmfd_resident_batched_streaming_pipelined,
};

// - structures section                                                               - //

/// `1G` restriction of the fine flux onto the aggregation nodes: node flux and collapsed cross
/// sections (one entry per node) and coarse-face currents `j0` (coarse interior faces, then the
/// fine boundary faces, which the coarse problem keeps one to one).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CoarseRestriction {
    /// Volume-averaged node scalar flux (`phi_c_raw`).
    pub raw: Vec<f64>,
    /// `raw`, floored at `CmfdConfig::flux_floor`.
    pub pos: Vec<f64>,
    /// Flux-weighted removal cross section.
    pub sig_r: Vec<f64>,
    /// Flux-weighted axial-buckling leakage term `D B_z^2`.
    pub sig_bz: Vec<f64>,
    /// Flux-weighted diffusion coefficient.
    pub d: Vec<f64>,
    /// Flux-weighted production cross section.
    pub nsf: Vec<f64>,
    /// Fission-rate-weighted spectrum.
    pub chi: Vec<f64>,
    /// Coarse-face net currents per unit area.
    pub j0: Vec<f64>,
}

impl CoarseRestriction {
    // constructors
    /// Zeroed restriction for `n_nodes` nodes and `n_faces` coarse faces.
    #[must_use]
    pub fn zeros(n_nodes: usize, n_faces: usize) -> Self {
        let z = || vec![0.0_f64; n_nodes];
        Self {
            raw: z(),
            pos: z(),
            sig_r: z(),
            sig_bz: z(),
            d: z(),
            nsf: z(),
            chi: z(),
            j0: vec![0.0_f64; n_faces],
        }
    }
}

/// Static data a backend needs to restrict, prolong and form fission sources on its own storage.
/// Cell-major arrays are indexed `[cell * n_groups + g]`; the `SP3` flux is group-major
/// `[g * 2 n_cells + 2 cell + m]`.
#[derive(Debug)]
pub struct ResidentTables<'a> {
    /// `true` for the transposed problem (`F^T`, `S_0^T`; production `chi`, spectrum `nu_sig_f`).
    pub adjoint: bool,
    /// Fine cells.
    pub n_cells: usize,
    /// Fine energy groups.
    pub n_groups: usize,
    /// Fine cells per node (node `a` holds cells `a b .. a b + b`, Creusot `C27`).
    pub block: usize,
    /// Aggregation nodes.
    pub n_nodes: usize,
    /// Positivity floor of the collapsed scalar flux.
    pub flux_floor: f64,
    /// Axial buckling `B_z^2` (`0` without one).
    pub bz2: f64,
    /// Fine cell volumes.
    pub cell_volumes: &'a [f64],
    /// Node volumes (sum of their cell volumes).
    pub node_volumes: &'a [f64],
    /// Total cross section, cell-major.
    pub sig_t: &'a [f64],
    /// Zeroth-moment diffusion coefficient, cell-major.
    pub d0: &'a [f64],
    /// Scattering out of each group summed over destinations (`S_0^T` columns for the adjoint).
    pub scat_col: &'a [f64],
    /// Production weight of the collapse: `nu_sig_f` (forward) or `chi` (adjoint).
    pub prod: &'a [f64],
    /// Unweighted per-cell `sum_{g, g'} S_0` (flux-floor fallback of the collapse).
    pub sum_s_unw: &'a [f64],
    /// Per-cell summed spectrum of the solved problem.
    pub chi_cell: &'a [f64],
    /// Fission production `nu_sig_f` of the fine operator, cell-major.
    pub nu_sig_f: &'a [f64],
    /// Fission spectrum `chi` of the fine operator, cell-major.
    pub chi: &'a [f64],
    /// CSR offsets of each coarse interior face into its fine members.
    pub cif_ptr: Vec<u32>,
    /// Owner cell of each fine member face.
    pub cif_owner: Vec<u32>,
    /// Neighbour cell of each fine member face.
    pub cif_neighbor: Vec<u32>,
    /// `+1` when the fine owner lies in the coarse owner node, `-1` otherwise.
    pub cif_sign: Vec<f64>,
    /// Fine harmonic transmissibilities `tau0` of the members, `[member * n_groups + g]`.
    pub cif_tau: Vec<f64>,
    /// Coarse interior face areas.
    pub cif_area: Vec<f64>,
    /// Owner cell of each fine boundary face.
    pub bnd_owner: Vec<u32>,
    /// Fine boundary face areas.
    pub bnd_area: Vec<f64>,
    /// Marshak `[h00, h02]` of each boundary face and group, `[face * n_groups + g]`.
    pub bnd_h: Vec<[f64; 2]>,
    /// Variable-partition node CSR offsets (`len == n_nodes + 1`, Creusot `C33`), empty when
    /// using uniform `block` aggregation (`C27`).
    pub node_indptr: Vec<u32>,
    /// Variable-partition inverse `cell_to_node` lookup (`len == n_cells`, Creusot `C33`), empty
    /// when using uniform `block` aggregation (`C27`).
    pub cell_to_node: Vec<u32>,
}

impl ResidentTables<'_> {
    // functions
    /// Coarse faces (interior, then boundary) = length of [`CoarseRestriction::j0`].
    #[must_use]
    pub fn n_coarse_faces(&self) -> usize {
        self.cif_area.len() + self.bnd_area.len()
    }
}

/// Host-side restriction context handed to [`ResidentCmfdBackend::restrict`]; a host backend
/// restricts with [`HostRestrict::restrict_host`], a device backend ignores it.
pub struct HostRestrict<'a> {
    cache: &'a CmfdMeshCache,
    agg: &'a AggState,
    xs: &'a MacroXsField,
    group_map: &'a CoarseGroupMap,
    flux_floor: f64,
}

/// Reusable fine- and node-level collapse buffers of [`HostRestrict::restrict_host`].
pub struct HostRestrictScratch {
    fine: CellCollapseBuffers,
    node: CellCollapseBuffers,
    j0: Vec<f64>,
}

impl HostRestrict<'_> {
    // functions
    /// Scratch sized for this problem.
    #[must_use]
    pub fn new_scratch(&self) -> HostRestrictScratch {
        let gc = self.group_map.n_coarse;
        HostRestrictScratch {
            fine: CellCollapseBuffers::new(
                self.cache.n_cells,
                self.cache.n_groups,
                gc,
                self.cache.mode,
            ),
            node: self.agg.new_node_scratch(gc),
            j0: vec![0.0_f64; self.agg.coarse().n_faces],
        }
    }

    /// CPU restriction of the fine flux `phi` (bitwise the CPU driver's).
    pub fn restrict_host(
        &self,
        phi: &[f64],
        scratch: &mut HostRestrictScratch,
        out: &mut CoarseRestriction,
    ) {
        collapse_cell_xs_into(
            self.cache,
            self.xs,
            phi,
            self.group_map,
            self.flux_floor,
            &mut scratch.fine,
        );
        self.agg.restrict_host(
            self.cache,
            &scratch.fine,
            self.group_map,
            self.flux_floor,
            phi,
            &mut scratch.node,
            &mut scratch.j0,
        );
        let n = out.raw.len();
        let node = &scratch.node;
        out.raw.copy_from_slice(&node.phi_c_raw[..n]);
        out.pos.copy_from_slice(&node.phi_c_pos[..n]);
        out.sig_r.copy_from_slice(&node.sig_r_coarse[..n]);
        out.sig_bz.copy_from_slice(&node.sig_bz_coarse[..n]);
        out.d.copy_from_slice(&node.d_coarse[..n]);
        out.nsf.copy_from_slice(&node.nu_sig_f[..n]);
        out.chi.copy_from_slice(&node.chi[..n]);
        out.j0.copy_from_slice(&scratch.j0);
    }
}

// - traits section                                                                   - //

/// Storage of a resident CMFD solve: the iterate `(phi, q)`, the work pair `(phi_w, q_w)` and the
/// best iterate. `q` is always the (normalized) fission source of `phi`.
pub trait ResidentCmfdBackend {
    // required functions
    /// Warm start: `phi = guess`, `q = F phi`; when `||q||` is finite and above `1e-30` both are
    /// divided by it and `true` is returned (`false` leaves the start to [`Self::init_flat`]).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a storage or kernel failure.
    fn init_warm(&mut self, phi: &[f64]) -> Result<bool, NeutronicsError>;

    /// Cold start: unit leading moment, `q = F phi`, both divided by `||q||`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] for a non-fissile core.
    fn init_flat(&mut self) -> Result<(), NeutronicsError>;

    /// Start sweep `x = M^{-1} q` (warm from `phi`), then `phi = x / ||F x||`, `q = F x / ||F x||`.
    /// With `rayleigh` returns `k0 = (q . F x) / (q . q)` (before the update), else `0`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the sweep fails or the fission source vanishes.
    fn init_sweep(
        &mut self,
        inner_cfg: (f64, bool, usize),
        rayleigh: bool,
    ) -> Result<f64, NeutronicsError>;

    /// Restriction of `phi` onto the nodes and coarse faces (module docs).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a storage or kernel failure.
    fn restrict(
        &mut self,
        host: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), NeutronicsError>;

    /// `phi_w = phi * ratio[cell / block]`, `q_w = F phi_w`, both scaled by `1 / ||q_w||` -> `true`;
    /// with `None` or a vanishing `||q_w||`: `phi_w = phi`, `q_w = q` -> `false`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a storage or kernel failure.
    fn prolong_work(&mut self, ratio: Option<&[f64]>) -> Result<bool, NeutronicsError>;

    /// One fine sweep of the work pair: `x = M^{-1}(q_w / k)` warm from `phi_w`, `qb = F x`,
    /// `k *= (q_w . qb) / (q_w . q_w)`, `phi_w = x / ||qb||`, `q_w = qb / ||qb||`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the sweep fails or the Rayleigh quotient / source degenerates.
    fn sweep_work(
        &mut self,
        k: &mut f64,
        inner_cfg: (f64, bool, usize),
    ) -> Result<(), NeutronicsError>;

    /// `(max |phi_w - phi| / max(max |phi_w|, 1e-30), ||q_w - q||_2)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a storage or kernel failure.
    fn deltas(&mut self) -> Result<(f64, f64), NeutronicsError>;

    /// Swaps the iterate and work pairs.
    fn commit(&mut self);

    /// Copies `phi` into the best-iterate storage.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a storage failure.
    fn save_best(&mut self) -> Result<(), NeutronicsError>;

    /// `||M phi - q / k||_2 / ||q||_2` (`M^T` for the adjoint).
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the fission source vanished or a kernel fails.
    fn residual(&mut self, k: f64) -> Result<f64, NeutronicsError>;

    /// Copies `phi` (or the best iterate) into `out`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a length mismatch or transfer failure.
    fn download(&mut self, best: bool, out: &mut [f64]) -> Result<(), NeutronicsError>;

    // functions
    /// Whether [`Self::coarse_eigen`] solves the node problems (otherwise the driver runs the CPU
    /// coarse solve, which keeps the host backend bit-identical to the CPU CMFD driver).
    fn offers_coarse_eigen(&self) -> bool {
        false
    }

    /// Device-shaped eigensolve of the assembled node problem (`coarse_eigen_iterate`); the node
    /// flux goes to `phi_out`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] on a kernel or transfer failure.
    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, NeutronicsError> {
        let _ = (sys, req, phi_out);
        Ok(CoarseOutcome::NotOffered)
    }

    /// Offers to finish a stalled solve itself: the Wielandt solve of `cfg` (direction of the
    /// backend) from `guess`, which must equal `FvmNeutronicsSolver::solve_eigenvalue_with_guess`
    /// (forward) or `solve_adjoint_with_guess` with `keff_fwd` (adjoint) within the outer
    /// tolerances. `None` (the default) lets the driver run that CPU solve.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] only for failures the CPU solve would report as well; a backend that
    /// cannot run the solve returns `Ok(None)`.
    fn wielandt_fallback(
        &mut self,
        cfg: &EigenConfig,
        tol: &EigenTol,
        guess: (&FluxVec, f64),
        keff_fwd: Option<f64>,
    ) -> Result<Option<EigenSolution>, NeutronicsError> {
        let _ = (cfg, tol, guess, keff_fwd);
        Ok(None)
    }
}

// - structures section                                                               - //

/// CPU [`ResidentCmfdBackend`] in the CPU driver's exact arithmetic (reference for device backends).
pub struct HostResidentBackend<'a> {
    op: &'a MultiGroupOperator,
    dir: Direction,
    block: usize,
    cell_to_node: Vec<usize>,
    sweeper: CpuFineGroupSweeper,
    phi: Vec<f64>,
    q: Vec<f64>,
    phi_w: Vec<f64>,
    q_w: Vec<f64>,
    best: Vec<f64>,
    x: Vec<f64>,
    qb: Vec<f64>,
    rhs: Vec<f64>,
    scalar_scratch: Vec<f64>,
    m_buf: Vec<f64>,
    scratch: Option<HostRestrictScratch>,
    coarse: Option<HostCoarseLinAlg>,
    generic_fallback: Option<&'a std::sync::atomic::AtomicUsize>,
}

impl<'a> HostResidentBackend<'a> {
    // constructors
    /// Host backend for `op` with the tables' direction and node block size.
    #[must_use]
    pub fn new(op: &'a MultiGroupOperator, tables: &ResidentTables<'_>) -> Self {
        let n = op.total_dof();
        let cell_to_node: Vec<usize> = tables
            .cell_to_node
            .iter()
            .map(|&v| atome_kernel::cast::u32_to_usize(v))
            .collect();
        Self {
            op,
            dir: if tables.adjoint {
                Direction::Adjoint
            } else {
                Direction::Forward
            },
            block: tables.block.max(1),
            cell_to_node,
            sweeper: CpuFineGroupSweeper::new(),
            phi: vec![0.0_f64; n],
            q: vec![0.0_f64; n],
            phi_w: vec![0.0_f64; n],
            q_w: vec![0.0_f64; n],
            best: vec![0.0_f64; n],
            x: vec![0.0_f64; n],
            qb: vec![0.0_f64; n],
            rhs: vec![0.0_f64; n],
            scalar_scratch: Vec::with_capacity(op.n_cells * op.n_groups),
            m_buf: vec![0.0_f64; n],
            scratch: None,
            coarse: None,
            generic_fallback: None,
        }
    }

    // functions
    /// Finishes stalled solves with the generic Wielandt solve on [`HostWielandtLinAlg`] (the
    /// algorithm the GPU backend runs on the device; bit for bit the CPU fallback) instead of
    /// letting the driver run it, counting each one in `calls`.
    ///
    /// [`HostWielandtLinAlg`]: crate::HostWielandtLinAlg
    #[must_use]
    pub fn with_generic_wielandt_fallback(
        mut self,
        calls: &'a std::sync::atomic::AtomicUsize,
    ) -> Self {
        self.generic_fallback = Some(calls);
        self
    }

    /// Runs the node eigenproblems with the device algorithm on the host ([`HostCoarseLinAlg`],
    /// the bit-exact reference of the device coarse solver) instead of the CPU coarse solve.
    #[must_use]
    pub fn with_device_coarse(mut self) -> Self {
        self.coarse = Some(HostCoarseLinAlg::new());
        self
    }

    /// `(phi, q, phi_w, q_w)` of the host iterate (lockstep tests of device backends).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_state(&self) -> [&[f64]; 4] {
        [&self.phi, &self.q, &self.phi_w, &self.q_w]
    }
}

impl ResidentCmfdBackend for HostResidentBackend<'_> {
    // required functions
    fn init_warm(&mut self, phi: &[f64]) -> Result<bool, NeutronicsError> {
        if phi.len() != self.phi.len() {
            return Ok(false);
        }
        self.phi.copy_from_slice(phi);
        self.q = self.dir.apply_f(self.op, &self.phi)?;
        let q_norm = dot(&self.q, &self.q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut self.phi {
                *v /= q_norm;
            }
            for v in &mut self.q {
                *v /= q_norm;
            }
            return Ok(true);
        }
        Ok(false)
    }

    fn init_flat(&mut self) -> Result<(), NeutronicsError> {
        self.phi.fill(0.0);
        let dof_g = self.op.dof_per_group();
        for g in 0..self.op.n_groups {
            let g_off = g * dof_g;
            for i in 0..self.op.n_cells {
                match self.op.mode {
                    TransportMode::TransportSp3 => {
                        self.phi[g_off + 2 * i] = 1.0;
                    }
                    TransportMode::DiffusionP1 => self.phi[g_off + i] = 1.0,
                }
            }
        }
        self.q = self.dir.apply_f(self.op, &self.phi)?;
        let q0_norm = dot(&self.q, &self.q).sqrt();
        if q0_norm <= 1.0e-30 || !q0_norm.is_finite() {
            return Err(NeutronicsError::InvalidInput(
                "initial fission source is zero (non-fissile core)".to_string(),
            ));
        }
        for v in &mut self.phi {
            *v /= q0_norm;
        }
        for v in &mut self.q {
            *v /= q0_norm;
        }
        Ok(())
    }

    fn init_sweep(
        &mut self,
        inner_cfg: (f64, bool, usize),
        rayleigh: bool,
    ) -> Result<f64, NeutronicsError> {
        self.sweeper.sweep_into(
            self.op,
            self.dir.is_adjoint(),
            &self.q,
            inner_cfg,
            Some(&self.phi),
            &mut self.x,
        )?;
        let q_new = self.dir.apply_f(self.op, &self.x)?;
        let mut k0 = 0.0_f64;
        if rayleigh {
            let qq_t = dot(&self.q, &q_new);
            let qq = dot(&self.q, &self.q);
            if qq_t <= 0.0 || !qq_t.is_finite() {
                return Err(NeutronicsError::NonConverged(
                    "initial fine sweep produced non-positive Rayleigh quotient"
                        .to_string(),
                ));
            }
            k0 = qq_t / qq;
        }
        let qn = dot(&q_new, &q_new).sqrt();
        if !rayleigh && (qn <= 1.0e-30 || !qn.is_finite()) {
            return Err(NeutronicsError::NonConverged(
                "fission source vanished during a CMFD start sweep".to_string(),
            ));
        }
        for (dst, &src) in self.phi.iter_mut().zip(&self.x) {
            *dst = src / qn;
        }
        for (dst, &src) in self.q.iter_mut().zip(&q_new) {
            *dst = src / qn;
        }
        Ok(k0)
    }

    fn restrict(
        &mut self,
        host: &HostRestrict<'_>,
        out: &mut CoarseRestriction,
    ) -> Result<(), NeutronicsError> {
        let scratch = self.scratch.get_or_insert_with(|| host.new_scratch());
        host.restrict_host(&self.phi, scratch, out);
        Ok(())
    }

    fn prolong_work(&mut self, ratio: Option<&[f64]>) -> Result<bool, NeutronicsError> {
        if let Some(ratio) = ratio {
            let (nc, ng, dof_g) =
                (self.op.n_cells, self.op.n_groups, self.op.dof_per_group());
            self.phi_w.copy_from_slice(&self.phi);
            let use_c2n = self.cell_to_node.len() == nc;
            for i in 0..nc {
                let a = if use_c2n {
                    self.cell_to_node[i]
                } else {
                    i / self.block
                };
                let r = ratio[a];
                for g in 0..ng {
                    let g_off = g * dof_g;
                    match self.op.mode {
                        TransportMode::TransportSp3 => {
                            self.phi_w[g_off + 2 * i] *= r;
                            self.phi_w[g_off + 2 * i + 1] *= r;
                        }
                        TransportMode::DiffusionP1 => {
                            self.phi_w[g_off + i] *= r;
                        }
                    }
                }
            }
            self.dir.apply_f_into(
                self.op,
                &self.phi_w,
                &mut self.scalar_scratch,
                &mut self.qb,
            )?;
            let qn = dot(&self.qb, &self.qb).sqrt();
            if qn > 1.0e-30 && qn.is_finite() {
                let inv_qn = 1.0 / qn;
                for v in &mut self.phi_w {
                    *v *= inv_qn;
                }
                for (dst, &src) in self.q_w.iter_mut().zip(&self.qb) {
                    *dst = src * inv_qn;
                }
                return Ok(true);
            }
        }
        self.phi_w.copy_from_slice(&self.phi);
        self.q_w.copy_from_slice(&self.q);
        Ok(false)
    }

    fn sweep_work(
        &mut self,
        k: &mut f64,
        inner_cfg: (f64, bool, usize),
    ) -> Result<(), NeutronicsError> {
        let inv_k = 1.0 / *k;
        for (dst, &qi) in self.rhs.iter_mut().zip(&self.q_w) {
            *dst = inv_k * qi;
        }
        self.sweeper.sweep_into(
            self.op,
            self.dir.is_adjoint(),
            &self.rhs,
            inner_cfg,
            Some(&self.phi_w),
            &mut self.x,
        )?;
        self.dir.apply_f_into(
            self.op,
            &self.x,
            &mut self.scalar_scratch,
            &mut self.qb,
        )?;
        let qq = dot(&self.q_w, &self.q_w);
        let qq_t = dot(&self.q_w, &self.qb);
        if qq_t <= 0.0 || !qq_t.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fine-group sweep produced non-positive Rayleigh quotient".to_string(),
            ));
        }
        *k *= qq_t / qq;
        let qn = dot(&self.qb, &self.qb).sqrt();
        if qn <= 1.0e-30 || !qn.is_finite() {
            return Err(NeutronicsError::NonConverged(
                "fission source norm collapsed during CMFD fine sweep".to_string(),
            ));
        }
        let inv_qn = 1.0 / qn;
        for (dst, &src) in self.phi_w.iter_mut().zip(&self.x) {
            *dst = src * inv_qn;
        }
        for (dst, &src) in self.q_w.iter_mut().zip(&self.qb) {
            *dst = src * inv_qn;
        }
        Ok(())
    }

    fn deltas(&mut self) -> Result<(f64, f64), NeutronicsError> {
        Ok(step_deltas(&self.phi_w, &self.phi, &self.q_w, &self.q))
    }

    fn commit(&mut self) {
        std::mem::swap(&mut self.phi, &mut self.phi_w);
        std::mem::swap(&mut self.q, &mut self.q_w);
    }

    fn save_best(&mut self) -> Result<(), NeutronicsError> {
        self.best.copy_from_slice(&self.phi);
        Ok(())
    }

    fn residual(&mut self, k: f64) -> Result<f64, NeutronicsError> {
        fine_eigen_residual_ws(
            self.op,
            self.dir,
            k,
            &self.phi,
            &self.q,
            &mut self.scalar_scratch,
            &mut self.m_buf,
        )
    }

    fn download(&mut self, best: bool, out: &mut [f64]) -> Result<(), NeutronicsError> {
        let src = if best { &self.best } else { &self.phi };
        if out.len() != src.len() {
            return Err(NeutronicsError::InvalidInput(
                "resident CMFD download length mismatch".to_string(),
            ));
        }
        out.copy_from_slice(src);
        Ok(())
    }

    fn offers_coarse_eigen(&self) -> bool {
        self.coarse.is_some()
    }

    fn coarse_eigen(
        &mut self,
        sys: &CoarseSystem<'_>,
        req: &CoarseRequest,
        phi_out: &mut [f64],
    ) -> Result<CoarseOutcome, NeutronicsError> {
        match self.coarse.as_mut() {
            Some(la) => coarse_eigen_iterate(la, sys, req, phi_out),
            None => Ok(CoarseOutcome::NotOffered),
        }
    }

    fn wielandt_fallback(
        &mut self,
        cfg: &EigenConfig,
        tol: &EigenTol,
        guess: (&FluxVec, f64),
        keff_fwd: Option<f64>,
    ) -> Result<Option<EigenSolution>, NeutronicsError> {
        let Some(calls) = self.generic_fallback else {
            return Ok(None);
        };
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let adjoint = self.dir.is_adjoint();
        let mut la = crate::HostWielandtLinAlg::new(self.op, adjoint, cfg);
        let (sol, _) =
            crate::wielandt_solve(&mut la, cfg, adjoint, tol, Some(guess), keff_fwd)?;
        Ok(Some(sol))
    }
}

// - functions section                                                                - //

/// Node-level multiplicative prolongation ratios of the `1G` aggregated step: exactly the per-cell
/// ratios of `prolong_multiplicative` on the node fluxes expanded to their `block` cells (same
/// volume-sum order, same sign/scale guards, same clamps). `false` rejects the prolongation.
fn node_prolong_ratios(
    cell_volumes: &[f64],
    agg: &SpatialAgg,
    (old_node, new_node): (&[f64], &[f64]),
    cfg: &CmfdConfig,
    omega: f64,
    ratio: &mut [f64],
) -> bool {
    let nc = cell_volumes.len();
    let mut vol_sum_new = 0.0_f64;
    let mut vol_sum_old = 0.0_f64;
    for (i, &vol) in cell_volumes.iter().enumerate() {
        let Some(a) = agg.node_of(i) else {
            return false;
        };
        vol_sum_new += vol * new_node[a];
        vol_sum_old += vol * old_node[a];
    }
    if !vol_sum_new.is_finite() || vol_sum_new.abs() <= 1.0e-30 {
        return false;
    }
    let sign = if vol_sum_new * vol_sum_old < 0.0 {
        -1.0
    } else {
        1.0
    };
    let scale = sign * (vol_sum_old.abs() / vol_sum_new.abs());
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }
    let mut nonpos_count = 0_usize;
    for (a, &val) in new_node.iter().enumerate() {
        if !(val * sign).is_finite() || (val * sign) <= 0.0 {
            nonpos_count += agg.node_cell_count(a);
        }
    }
    if nonpos_count * 4 > nc {
        return false;
    }
    for (a, r) in ratio.iter_mut().enumerate() {
        let old_v = old_node[a];
        let new_v = new_node[a] * scale;
        *r = if old_v > cfg.flux_floor && new_v > 0.0 && new_v.is_finite() {
            atome_kernel::nodal::cmfd_prolong_damped_f64(
                new_v / old_v,
                omega,
                cfg.min_prolong_ratio,
                cfg.max_prolong_ratio,
            )
            .unwrap_or(1.0)
        } else {
            1.0
        };
    }
    true
}

/// Why a problem cannot take the resident path (`None` = supported): `SP3` and `1G` coarse groups.
/// Upscatter is supported: the sweeps repeat Gauss-Seidel passes exactly as the CPU sweep does.
#[must_use]
pub fn resident_cmfd_unsupported(
    op: &MultiGroupOperator,
    cmfd_cfg: &CmfdConfig,
) -> Option<&'static str> {
    if op.mode != TransportMode::TransportSp3 {
        return Some("resident CMFD needs the SP3 operator");
    }
    if cmfd_cfg.group_mode != CmfdGroupMode::OneGroup {
        return Some("resident CMFD needs 1G coarse groups");
    }
    None
}

// - structures section                                                               - //

/// Per-cycle host buffers of the resident driver.
struct ResidentBuffers {
    restriction: CoarseRestriction,
    ratio: Vec<f64>,
    node_phi: Vec<f64>,
}

/// Mutable cycle state of the resident driver (mirror of `CmfdCycleState` without flux vectors).
struct ResidentState {
    k: f64,
    outer_rel: f64,
    omega_level: u8,
    inner_tighten: f64,
    prev_dq: f64,
    stall_count: usize,
    best_dq: f64,
    best_k: f64,
    best_cycle: usize,
    best_check_res: f64,
    cmfd_cycles: usize,
    fine_sweeps: usize,
    cmfd_wall_ns: u64,
    fine_wall_ns: u64,
}

/// Problem pieces the driver threads through every cycle.
struct ResidentProblem<'a> {
    op: &'a MultiGroupOperator,
    xs: &'a MacroXsField,
    cache: &'a CmfdMeshCache,
    group_map: &'a CoarseGroupMap,
    dir: Direction,
    keff_fwd: Option<f64>,
}

// - functions section                                                                - //

/// Packs host-side aggregation tables, fine/node geometry, cross sections, and face-member CSR
/// indices into [`ResidentTables`] for backend upload.
fn build_tables<'a>(
    p: &ResidentProblem<'a>,
    agg: &'a AggState,
    cmfd_cfg: &CmfdConfig,
) -> Result<ResidentTables<'a>, NeutronicsError> {
    let to_u32 = |v: usize| {
        u32::try_from(v).map_err(|_| {
            NeutronicsError::InvalidInput("resident CMFD index exceeds u32".to_string())
        })
    };
    let (cache, xs, op) = (p.cache, p.xs, p.op);
    let ng = cache.n_groups;
    let (cif_ptr, cif_fine) = agg.coarse_face_members();
    let mut ptr = Vec::with_capacity(cif_ptr.len());
    for &v in cif_ptr {
        ptr.push(to_u32(v)?);
    }
    let mut owner = Vec::with_capacity(cif_fine.len());
    let mut neighbor = Vec::with_capacity(cif_fine.len());
    let mut sign = Vec::with_capacity(cif_fine.len());
    for &(int_idx, s) in cif_fine {
        let f = &cache.interior_faces[int_idx];
        owner.push(to_u32(f.owner)?);
        neighbor.push(to_u32(f.neighbor)?);
        sign.push(s);
    }
    let mut tau = vec![0.0_f64; cif_fine.len() * ng];
    let gather = |(t, &(int_idx, _)): (&mut [f64], &(usize, f64))| {
        t.copy_from_slice(&cache.fine_tau0_fm[int_idx * ng..(int_idx + 1) * ng]);
    };
    if tau.len() >= PRECOMPUTE_PAR_MIN_CELL_GROUPS {
        tau.par_chunks_mut(ng)
            .zip(cif_fine.par_iter())
            .for_each(gather);
    } else {
        tau.chunks_mut(ng).zip(cif_fine).for_each(gather);
    }
    let coarse = agg.coarse();
    let cif_area = coarse.interior_faces.iter().map(|f| f.area).collect();
    let mut bnd_owner = Vec::with_capacity(cache.boundary_faces.len());
    let mut bnd_area = Vec::with_capacity(cache.boundary_faces.len());
    let mut bnd_h = Vec::with_capacity(cache.boundary_faces.len() * ng);
    for bf in &cache.boundary_faces {
        bnd_owner.push(to_u32(bf.owner)?);
        bnd_area.push(bf.area);
        bnd_h.extend_from_slice(
            &cache.fine_bnd_h_fm[bf.bnd_idx * ng..(bf.bnd_idx + 1) * ng],
        );
    }
    let (node_indptr, cell_to_node) = if let Some(part) = agg.spatial_agg().partition() {
        let mut ni = Vec::with_capacity(part.node_indptr().len());
        for &v in part.node_indptr() {
            ni.push(to_u32(v)?);
        }
        let mut c2n = Vec::with_capacity(part.cell_to_node().len());
        for &v in part.cell_to_node() {
            c2n.push(to_u32(v)?);
        }
        (ni, c2n)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(ResidentTables {
        adjoint: p.dir.is_adjoint(),
        n_cells: cache.n_cells,
        n_groups: ng,
        block: agg.block(),
        n_nodes: coarse.n_cells,
        flux_floor: cmfd_cfg.flux_floor,
        bz2: cache.bz2,
        cell_volumes: &cache.cell_volumes,
        node_volumes: &coarse.cell_volumes,
        sig_t: cache.sig_t_flat(xs),
        d0: cache.d0_flat(xs),
        scat_col: &cache.scat_col,
        prod: if p.dir.is_adjoint() {
            &op.chi
        } else {
            &op.nu_sig_f
        },
        sum_s_unw: &cache.sum_s_unw,
        chi_cell: &cache.chi_coarse,
        nu_sig_f: &op.nu_sig_f,
        chi: &op.chi,
        cif_ptr: ptr,
        cif_owner: owner,
        cif_neighbor: neighbor,
        cif_sign: sign,
        cif_tau: tau,
        cif_area,
        bnd_owner,
        bnd_area,
        bnd_h,
        node_indptr,
        cell_to_node,
    })
}

/// Start of the solve: warm start when `guess` is usable, else flat start and `init_sweeps` sweeps.
fn resident_init<B: ResidentCmfdBackend>(
    p: &ResidentProblem<'_>,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    backend: &mut B,
    st: &mut ResidentState,
) -> Result<(), NeutronicsError> {
    let t0 = Instant::now();
    let n = p.op.total_dof();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
        && backend.init_warm(&phi0.0)?
    {
        st.k = k0;
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t0));
        return Ok(());
    }
    backend.init_flat()?;
    let inner_cfg = (
        eisenstat_walker_tol(1.0, tol.inner_floor),
        eigen_cfg.allow_upscatter,
        eigen_cfg.max_inner,
    );
    for _ in 1..cmfd_cfg.init_sweeps.max(1) {
        backend.init_sweep(inner_cfg, false)?;
        st.fine_sweeps += 1;
    }
    st.k = backend.init_sweep(inner_cfg, true)?;
    st.fine_sweeps += 1;
    st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t0));
    Ok(())
}

/// Hands the best iterate to the CPU Wielandt solver (the CPU driver's fallback).
fn resident_fallback<B: ResidentCmfdBackend>(
    p: &ResidentProblem<'_>,
    eigen_cfg: &EigenConfig,
    tol: &EigenTol,
    backend: &mut B,
    st: &ResidentState,
) -> Result<CmfdEigenSolution, NeutronicsError> {
    let mut best = vec![0.0_f64; p.op.total_dof()];
    backend.download(true, &mut best)?;
    if eigen_cfg.solver == EigenSolverKind::Wielandt {
        let t_fb = Instant::now();
        let guess = FluxVec(best);
        if let Some(solution) =
            backend.wielandt_fallback(eigen_cfg, tol, (&guess, st.best_k), p.keff_fwd)?
        {
            return Ok(CmfdEigenSolution {
                solution,
                cmfd_cycles: st.cmfd_cycles,
                fine_sweeps: st.fine_sweeps,
                cmfd_wall_ns: st.cmfd_wall_ns,
                fine_wall_ns: st.fine_wall_ns.saturating_add(elapsed_ns(t_fb)),
            });
        }
        best = guess.0;
    }
    wielandt_fallback_solution(
        p.op,
        (p.dir, p.keff_fwd),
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

/// Coarse half of one cycle: restriction, node solve, node prolongation ratios.
/// Returns `(k_est, prolonged)`; on `prolonged` the ratios are in `ratio`.
#[allow(
    clippy::too_many_arguments,
    reason = "coarse half of the resident cycle threading the node state and buffers"
)]
fn resident_coarse_half<B: ResidentCmfdBackend>(
    p: &ResidentProblem<'_>,
    agg: &mut AggState,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    st: &ResidentState,
    backend: &mut B,
    bufs: &mut ResidentBuffers,
) -> Result<(f64, bool), NeutronicsError> {
    let ResidentBuffers {
        restriction,
        ratio,
        node_phi,
    } = bufs;
    let sched =
        coarse_adaptive_schedule(st.outer_rel, tol.fiss_tol, cmfd_cfg.coarse_max_outer);
    {
        let host = HostRestrict {
            cache: p.cache,
            agg,
            xs: p.xs,
            group_map: p.group_map,
            flux_floor: cmfd_cfg.flux_floor,
        };
        backend.restrict(&host, restriction)?;
    }
    agg.load_restriction(restriction);
    let solved = if backend.offers_coarse_eigen() {
        assemble_coarse_state(agg, p.group_map, cmfd_cfg);
        agg.prepare_coarse_system();
        let req = CoarseRequest::new(st.k, sched.0, sched.1, cmfd_cfg.coarse_max_inner);
        let outcome = backend.coarse_eigen(&agg.coarse_system(), &req, node_phi)?;
        match outcome {
            CoarseOutcome::Solved { k, .. } => {
                agg.store_coarse_solution(node_phi);
                Some(k)
            }
            CoarseOutcome::Failed => None,
            CoarseOutcome::NotOffered => {
                solve_assembled_state(agg, p.group_map, cmfd_cfg, sched, st.k)
            }
        }
    } else {
        coarse_solve_state(agg, p.group_map, cmfd_cfg, sched, st.k)
    };
    let Some(k_c) = solved else {
        return Ok((st.k, false));
    };
    let omega = damping_omega(st.omega_level);
    if node_prolong_ratios(
        &p.cache.cell_volumes,
        agg.spatial_agg(),
        agg.node_fluxes(),
        cmfd_cfg,
        omega,
        ratio,
    ) {
        Ok((k_c, true))
    } else {
        Ok((st.k, false))
    }
}

/// One resident cycle (mirror of `run_one_cmfd_cycle`); `Some` when converged.
#[allow(
    clippy::too_many_arguments,
    reason = "resident CMFD cycle threading the node state, buffers and backend"
)]
fn resident_cycle<B: ResidentCmfdBackend>(
    p: &ResidentProblem<'_>,
    agg: &mut AggState,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    cycle: usize,
    backend: &mut B,
    bufs: &mut ResidentBuffers,
    st: &mut ResidentState,
) -> Result<Option<CmfdEigenSolution>, NeutronicsError> {
    let t_cmfd = Instant::now();
    let (mut k_est, prolonged) =
        resident_coarse_half(p, agg, cmfd_cfg, tol, st, backend, bufs)?;
    let ratio: &[f64] = &bufs.ratio;
    st.cmfd_wall_ns = st.cmfd_wall_ns.saturating_add(elapsed_ns(t_cmfd));
    st.cmfd_cycles += 1;

    let t_fine = Instant::now();
    let normalized = backend.prolong_work(prolonged.then_some(ratio))?;
    if prolonged && !normalized {
        k_est = st.k;
    }
    let eff_inner_floor = (tol.inner_floor.min(1.0e-3) * st.inner_tighten).max(1.0e-13);
    let inner_tol = if st.outer_rel > 1.0e-3 {
        (0.05 * st.outer_rel).clamp(eff_inner_floor, 5.0e-3)
    } else {
        (0.02 * st.outer_rel * st.inner_tighten).clamp(eff_inner_floor, 1.0e-3)
    };
    let inner_cfg = (inner_tol, eigen_cfg.allow_upscatter, eigen_cfg.max_inner);
    for _ in 0..cmfd_cfg.fine_sweeps_per_cycle.max(1) {
        backend.sweep_work(&mut k_est, inner_cfg)?;
    }
    st.fine_sweeps += cmfd_cfg.fine_sweeps_per_cycle;

    let dk = (k_est - st.k).abs();
    let (dphi, dq) = backend.deltas()?;
    st.k = k_est;
    backend.commit();
    st.outer_rel = dq.max(dphi);
    if dq < st.best_dq {
        st.best_dq = dq;
        st.best_k = st.k;
        backend.save_best()?;
        st.best_cycle = progress_best_cycle(st.best_cycle, st.cmfd_cycles, true);
    }

    if damping_accepts_convergence(st.omega_level)
        && dk < tol.k_tol
        && dphi < tol.flux_tol.max(1.0e-12)
        && dq < tol.fiss_tol.max(1.0e-12)
    {
        let res = backend.residual(st.k)?;
        st.fine_wall_ns = st.fine_wall_ns.saturating_add(elapsed_ns(t_fine));
        if res < tol.fiss_tol.max(CMFD_RESIDUAL_FLOOR) {
            let mut phi = vec![0.0_f64; p.op.total_dof()];
            backend.download(false, &mut phi)?;
            canonicalize_sign(p.op, &mut phi);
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

    let spike = cycle >= 1 && dq > 2.5 * st.prev_dq && dq > 10.0 * tol.fiss_tol;
    if spike {
        st.stall_count += 1;
    } else {
        st.stall_count = 0;
    }
    st.omega_level = damping_level_next(st.omega_level, spike);
    st.prev_dq = dq;
    Ok(None)
}

/// Shared driver for forward and discrete-adjoint device-resident `odCMFD` solves.
#[allow(
    clippy::too_many_arguments,
    reason = "resident CMFD solve mirroring solve_cmfd_impl with a backend factory"
)]
fn solve_resident_impl<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    (dir, keff_fwd): (Direction, Option<f64>),
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    validate_cmfd_inputs(xs, op, eigen_cfg, cmfd_cfg, tol)?;
    if let Some(why) = resident_cmfd_unsupported(op, cmfd_cfg) {
        return Err(NeutronicsError::InvalidInput(why.to_string()));
    }
    let group_map = CoarseGroupMap::build(op.n_groups, cmfd_cfg.group_mode)?;
    let cache = CmfdMeshCache::build_without_ilu(
        mesh,
        xs,
        op.mode,
        &group_map,
        dir,
        op.cell_pattern(),
    )?;
    let spatial_agg = match partition {
        Some(part) => SpatialAgg::from_partition(part.clone(), cache.n_cells)?,
        None => SpatialAgg::uniform(cache.n_cells, cmfd_cfg.spatial_block.max(1))?,
    };
    let mut agg = AggState::build(
        mesh,
        &cache,
        group_map.n_coarse,
        spatial_agg,
        cmfd_cfg.coarse_gmres_restart,
    )?;
    let p = ResidentProblem {
        op,
        xs,
        cache: &cache,
        group_map: &group_map,
        dir,
        keff_fwd,
    };
    let mut backend = {
        let tables = build_tables(&p, &agg, cmfd_cfg)?;
        make_backend(&tables)?
    };
    let mut bufs = ResidentBuffers {
        restriction: CoarseRestriction::zeros(agg.coarse().n_cells, agg.coarse().n_faces),
        ratio: vec![1.0_f64; agg.coarse().n_cells],
        node_phi: vec![0.0_f64; agg.n_nodes()],
    };
    let mut st = ResidentState {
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
    };
    resident_init(&p, eigen_cfg, cmfd_cfg, tol, guess, &mut backend, &mut st)?;
    st.best_k = st.k;
    backend.save_best()?;

    for cycle in 0..cmfd_cfg.max_cycles {
        if let Some(sol) = resident_cycle(
            &p,
            &mut agg,
            eigen_cfg,
            cmfd_cfg,
            tol,
            cycle,
            &mut backend,
            &mut bufs,
            &mut st,
        )? {
            return Ok(sol);
        }
        let stalled = no_progress(st.cmfd_cycles, st.best_cycle, CMFD_NO_PROGRESS_CYCLES);
        if cmfd_cfg.allow_wielandt_fallback && (st.stall_count >= 3 || stalled) {
            return resident_fallback(&p, eigen_cfg, tol, &mut backend, &st);
        }
    }
    if cmfd_cfg.allow_wielandt_fallback {
        return resident_fallback(&p, eigen_cfg, tol, &mut backend, &st);
    }
    Err(NeutronicsError::NonConverged(format!(
        "resident CMFD eigensolver did not converge in {} cycles (last k={})",
        cmfd_cfg.max_cycles, st.k
    )))
}

/// Forward eigenpair by resident `odCMFD` (see the module docs): same fixed point and acceptance
/// as [`super::solve_eigenvalue_cmfd`], with the fine vectors owned by the backend `make_backend`
/// builds from the problem's [`ResidentTables`]. Unsupported problems (see
/// [`resident_cmfd_unsupported`]) return [`NeutronicsError::InvalidInput`] so callers can fall back.
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, a backend failure, or non-convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd plus the backend factory"
)]
pub fn solve_eigenvalue_cmfd_resident<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    solve_resident_impl(
        mesh,
        xs,
        op,
        (Direction::Forward, None),
        eigen_cfg,
        cmfd_cfg,
        tol,
        guess,
        None,
        make_backend,
    )
}

/// Forward eigenpair by resident `odCMFD` over a `C33` [`SpatialPartition`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, a backend failure, or non-convergence.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_eigenvalue_cmfd_resident with C33 SpatialPartition"
)]
pub fn solve_eigenvalue_cmfd_resident_partitioned<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    solve_resident_impl(
        mesh,
        xs,
        op,
        (Direction::Forward, None),
        eigen_cfg,
        cmfd_cfg,
        tol,
        guess,
        Some(partition),
        make_backend,
    )
}

/// Discrete adjoint by resident `odCMFD` on the transposed problem, with the tolerance tightening
/// and `|k* - keff_fwd|` gate of [`super::solve_adjoint_cmfd`]. Operators whose within-group
/// blocks are not self-adjoint return [`NeutronicsError::InvalidInput`] (callers fall back).
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, non-convergence, or a `k` mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd plus the backend factory"
)]
pub fn solve_adjoint_cmfd_resident<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    solve_adjoint_resident_inner(
        mesh,
        xs,
        op,
        eigen_cfg,
        cmfd_cfg,
        tol,
        keff_fwd,
        guess,
        None,
        make_backend,
    )
}

/// Discrete adjoint by resident `odCMFD` over a `C33` [`SpatialPartition`].
///
/// # Errors
/// Returns [`NeutronicsError`] on invalid or unsupported inputs, non-convergence, or a `k` mismatch.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors solve_adjoint_cmfd_resident with C33 SpatialPartition"
)]
pub fn solve_adjoint_cmfd_resident_partitioned<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: &SpatialPartition,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    solve_adjoint_resident_inner(
        mesh,
        xs,
        op,
        eigen_cfg,
        cmfd_cfg,
        tol,
        keff_fwd,
        guess,
        Some(partition),
        make_backend,
    )
}

/// Validates tolerances and within-group self-adjointness, then dispatches a resident adjoint
/// `odCMFD` solve (with optional `C33` [`SpatialPartition`]).
#[allow(
    clippy::too_many_arguments,
    reason = "shared resident adjoint driver supporting optional C33 SpatialPartition"
)]
fn solve_adjoint_resident_inner<B, F>(
    mesh: &dyn GeometryEngine,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    eigen_cfg: &EigenConfig,
    cmfd_cfg: &CmfdConfig,
    tol: &EigenTol,
    keff_fwd: Option<f64>,
    guess: Option<(&FluxVec, f64)>,
    partition: Option<&SpatialPartition>,
    make_backend: F,
) -> Result<CmfdEigenSolution, NeutronicsError>
where
    B: ResidentCmfdBackend,
    F: FnOnce(&ResidentTables<'_>) -> Result<B, NeutronicsError>,
{
    validate_eigen_tol(tol)?;
    if !op.within_group_self_adjoint()? {
        return Err(NeutronicsError::InvalidInput(
            "resident adjoint CMFD needs self-adjoint within-group blocks".to_string(),
        ));
    }
    let eff_tol = EigenTol {
        k_tol: tol.k_tol.min(1.0e-9),
        flux_tol: tol.flux_tol.min(1.0e-8),
        fiss_tol: tol.fiss_tol.min(1.0e-9),
        inner_floor: tol.inner_floor.min(1.0e-11),
    };
    let sol = solve_resident_impl(
        mesh,
        xs,
        op,
        (Direction::Adjoint, keff_fwd),
        eigen_cfg,
        cmfd_cfg,
        &eff_tol,
        guess,
        partition,
        make_backend,
    )?;
    let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
    if let Some(kf) = keff_fwd
        && (sol.solution.keff - kf).abs() >= k_gate
    {
        return Err(NeutronicsError::NonConverged(format!(
            "resident CMFD adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
            sol.solution.keff
        )));
    }
    Ok(sol)
}
