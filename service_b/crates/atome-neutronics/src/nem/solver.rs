// SPDX-License-Identifier: MIT

//! Trigonal-Z nodal eigensolver (`TrigonalNemSolver`), warm-start setup, NLI/1G-CMFD outer loop,
//! selective tail refinement, and exact discrete algebraic adjoint.

use std::sync::Arc;

use atome_data::{CsrMatrixF64, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::u32_to_usize;
use atome_kernel::csr::csr_row_range;
use atome_kernel::damping::{
    damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_kernel::wielandt::{wielandt_shift_f64, wielandt_shift_raise_f64};
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine};
use rayon::prelude::*;

use super::TrigonalNemConfig;
use super::cmfd_accel::{Nem1gCmfdAccel, build_nodal_operator, cmfd_adaptive_schedule};
use super::dhat::{DhatScratch, DhatState, assemble_nem_group_from_fvm_into};
use super::dhat_update::{
    WorstFaceDiag, extract_cell_flux_and_q0_into, perform_dhat_update,
};
use super::operator::{
    CompactFaceEntry, CompactNemBsr, FlatScatter, NemPrecond, NemSweepWorkspace,
    NodalEigenSolution, NodalOperator, dhat_update_config, fill_phi0_grp_all, par_dot,
};
use super::topo::{NemMeshTopo, NemSparsitySlots};
use crate::NeutronicsError;
use crate::cmfd::coarse_iter::CoarseEigenSolver;
use crate::eigen::EigenSolution;
use crate::krylov::{dot, eisenstat_walker_tol, gmres_matrix_free};
use crate::sp3::{
    MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_within_group_with_pattern_prevalidated_diag,
    validate_mesh_and_xs_all_groups,
};

// - structures section                                                               - //

/// Geometry-only cached NEM mesh setup (`MeshSparsityPattern`, `NemSparsitySlots`, `NemMeshTopo`),
/// reusable across coupled depletion, thermal-hydraulic, and rod-motion steps on the same mesh.
pub struct NemMeshSetup {
    pub(super) n_cells: usize,
    pub(super) n_faces: usize,
    pub(super) pattern: MeshSparsityPattern,
    pub(super) slots: NemSparsitySlots,
    pub(super) topo: NemMeshTopo,
}

impl NemMeshSetup {
    // constructors
    /// Builds the geometry-only NEM setup for `mesh`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mesh` sparsity or nodal side topology construction fails.
    pub fn build(mesh: &dyn GeometryEngine) -> Result<Self, NeutronicsError> {
        let pattern = MeshSparsityPattern::build(mesh)?;
        let slots = NemSparsitySlots::from_pattern(&pattern, mesh.faces())?;
        let topo = NemMeshTopo::build(mesh)?;
        Ok(Self {
            n_cells: mesh.num_cells(),
            n_faces: mesh.faces().len(),
            pattern,
            slots,
            topo,
        })
    }

    // functions
    /// Number of cells this setup was built for.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }
}

/// Converged NEM warm-start state `(flux, keff, D_hat)` reusable across coupled depletion,
/// thermal-hydraulic, and reactivity perturbation steps so the next solve starts near the
/// converged nonlinear nodal fixed point.
#[derive(Clone)]
pub struct NemWarmState {
    pub(super) flux: FluxVec,
    pub(super) keff: f64,
    pub(super) n_groups: usize,
    pub(super) n_faces: usize,
    pub(super) dhat_vals: Vec<[f64; 4]>,
}

impl NemWarmState {
    // functions
    /// Eigenvalue captured in this warm state.
    #[must_use]
    pub fn keff(&self) -> f64 {
        self.keff
    }

    /// Flux vector captured in this warm state.
    #[must_use]
    pub fn flux(&self) -> &FluxVec {
        &self.flux
    }
}

/// Level 2 Trigonal-Z Nodal SP3 & P1 solver driving Nonlinear Nodal-Equivalence Iteration (NLI)
/// atop `GeometryEngine` (`HexZMesh` / `Hex2dMesh` / `RzMesh`) and `NodalOperator`.
#[derive(Clone, Debug)]
pub struct TrigonalNemSolver {
    pub(super) config: TrigonalNemConfig,
}

impl TrigonalNemSolver {
    // constructors
    /// Creates a new [`TrigonalNemSolver`] with the specified configuration.
    #[must_use]
    pub fn new(config: TrigonalNemConfig) -> Self {
        Self { config }
    }

    // functions
    /// Returns a copy of the solver configuration.
    #[must_use]
    pub fn config(&self) -> TrigonalNemConfig {
        self.config
    }

    /// Solves the nonlinear nodal-equivalence (NLI) multi-group eigenvalue problem on `mesh` and `xs`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if `mesh`, `xs`, `config`, or `tol` fail validation or iterations fail to converge.
    pub fn solve_eigenvalue(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let _span = tracing::debug_span!(
            "nem_solve_eigenvalue",
            cells = mesh.num_cells(),
            groups = xs.n_groups
        )
        .entered();
        self.solve_eigenvalue_with_guess(mesh, xs, tol, None)
    }

    /// Solves the nonlinear nodal-equivalence (NLI) eigenvalue problem starting from an optional
    /// warm-start `(flux, keff)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_with_guess(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        self.solve_eigenvalue_offload(mesh, xs, tol, guess, None)
    }

    /// [`Self::solve_eigenvalue_with_guess`] with the cell-level 1G CMFD eigensolves of the NLI
    /// cycles offered to `offload` (a device coarse solver: the coarse algorithm with Jacobi
    /// `BiCGSTAB`); a declined, failed or broken-down offloaded solve falls back to the CPU
    /// `ILU(0)` solve of that cycle. The accelerator only steers the NLI iteration: the converged
    /// nodal eigenpair is the CPU one within the outer tolerances.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails or NLI / Wielandt iterations do not converge.
    pub fn solve_eigenvalue_offload(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        guess: Option<(&FluxVec, f64)>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (sol, _) =
            self.solve_eigenvalue_internal(mesh, xs, tol, None, guess, None, offload)?;
        Ok(sol)
    }

    /// Solves the NLI eigenvalue problem reusing an optional geometry-only [`NemMeshSetup`] and
    /// optional converged [`NemWarmState`] (`flux`, `keff`, and `D_hat` nodal coupling), returning
    /// both the converged solution and a refreshed [`NemWarmState`] for the next coupled step.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if validation fails, `setup` dimensions mismatch `mesh`, or NLI fails to converge.
    pub fn solve_eigenvalue_warm(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        setup: Option<&NemMeshSetup>,
        warm: Option<&NemWarmState>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<(NodalEigenSolution, NemWarmState), NeutronicsError> {
        let guess = warm.map(|w| (&w.flux, w.keff));
        self.solve_eigenvalue_internal(mesh, xs, tol, setup, guess, warm, offload)
    }

    /// Unified `NLI` eigenvalue driver supporting cold starts, cached `NemMeshSetup`, `D_hat`
    /// warm-start seeding, and optional offloaded 1G `CMFD` coarse eigensolves.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "unified NLI eigenvalue driver supporting cold start, cached NemMeshSetup, and D_hat warm starts"
    )]
    pub(super) fn solve_eigenvalue_internal(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        setup: Option<&NemMeshSetup>,
        guess: Option<(&FluxVec, f64)>,
        warm: Option<&NemWarmState>,
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<(NodalEigenSolution, NemWarmState), NeutronicsError> {
        self.validate_inputs(mesh, xs, tol)?;
        // The inner within-group solves must resolve the flux an order below the D_hat gate:
        // otherwise the NLI fixed point stalls on Krylov noise (warm JEFF Tri(1) depletion solves
        // with inner_floor 1e-7 against d_hat_tol 1e-8 limit-cycled at d_hat_res ~5e-7 with the
        // flux change pinned at ~2e-7 until the 80-update cap). Only ever tightens the caller's floor.
        let tol_eff = EigenTol {
            inner_floor: tol.inner_floor.min(0.1 * self.config.d_hat_tol),
            ..*tol
        };
        let tol = &tol_eff;
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        let nf = mesh.faces().len();
        let prof_setup = NemCycleTimings::from_env().is_some();
        let ts0 = prof_setup.then(std::time::Instant::now);
        let owned_setup = if let Some(s) = setup {
            if s.n_cells != nc || s.n_faces != nf {
                return Err(NeutronicsError::InvalidInput(format!(
                    "NemMeshSetup mismatch: expected ({}, {}), got ({nc}, {nf})",
                    s.n_cells, s.n_faces
                )));
            }
            None
        } else {
            Some(NemMeshSetup::build(mesh)?)
        };
        let ts1 = prof_setup.then(std::time::Instant::now);
        let s_ref = setup.or(owned_setup.as_ref()).ok_or_else(|| {
            NeutronicsError::InvalidInput("missing NemMeshSetup".to_string())
        })?;
        let pattern = &s_ref.pattern;
        let slots = &s_ref.slots;
        let topo = &s_ref.topo;

        let (sig_s0_diag, has_upscatter) =
            validate_mesh_and_xs_all_groups(mesh, xs, pattern)?;
        let built_groups: Vec<(WithinGroupOperator, NemPrecond)> = (0..ng)
            .into_par_iter()
            .map(
                |g| -> Result<(WithinGroupOperator, NemPrecond), NeutronicsError> {
                    let wg = assemble_within_group_with_pattern_prevalidated_diag(
                        self.config.mode,
                        mesh,
                        xs,
                        &sig_s0_diag,
                        g,
                        pattern,
                    )?;
                    let prec = NemPrecond::build(&wg, self.config.precond)?;
                    Ok((wg, prec))
                },
            )
            .collect::<Result<Vec<_>, NeutronicsError>>()?;
        let ts2 = prof_setup.then(std::time::Instant::now);
        let mut fvm_within = Vec::with_capacity(ng);
        let mut preconds = Vec::with_capacity(ng);
        for (wg, prec) in built_groups {
            fvm_within.push(wg);
            preconds.push(prec);
        }
        if !self.config.allow_upscatter && has_upscatter {
            return Err(NeutronicsError::InvalidInput(
                "nonzero thermal upscatter present while allow_upscatter=false"
                    .to_string(),
            ));
        }
        let first_upscatter_group = if has_upscatter {
            find_first_upscatter_group(xs)
        } else {
            ng
        };
        let scat_flat = FlatScatter::build(xs)?;

        let mut dhat = DhatState::new(mesh, xs, &scat_flat);
        let ts3 = prof_setup.then(std::time::Instant::now);
        let is_warm_dhat = warm.is_some_and(|w| {
            w.n_groups == ng && w.n_faces == nf && w.dhat_vals.len() == dhat.vals.len()
        });
        if let Some(w) = warm
            && is_warm_dhat
        {
            dhat.seed_from_warm(mesh, &w.dhat_vals);
        }
        let skip_fvm_clone = self.config.use_cmfd_accel
            && self.config.mode == TransportMode::TransportSp3
            && nc >= 2_048;
        let (fvm_backup, nem_init_within) = if skip_fvm_clone {
            (Vec::new(), fvm_within)
        } else {
            let copy = fvm_within.clone();
            (fvm_within, copy)
        };
        let mut nem_op = build_nodal_operator(
            self.config,
            nc,
            ng,
            mesh.cell_volumes().to_vec(),
            nem_init_within,
            preconds,
            scat_flat.clone(),
            has_upscatter,
            first_upscatter_group,
            xs,
        );
        let ts4 = prof_setup.then(std::time::Instant::now);

        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(&nem_op, false, guess)?;

        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());
        let mut dhat_scratch = DhatScratch::new(nc, nf, ng);
        let mut total_outer = 0_usize;
        if guess.is_none() {
            let init_warm = if self.config.use_cmfd_accel {
                1_usize
            } else {
                self.config.wielandt_warm.clamp(2, 4)
            };
            self.run_fvm_warmup(
                &nem_op,
                tol,
                init_warm,
                &mut sweep_ws,
                &mut phi,
                &mut q,
                &mut k,
                &mut k_prev,
                &mut outer_rel,
                &mut total_outer,
            )?;
        }
        let ts5 = prof_setup.then(std::time::Instant::now);

        let state = (
            &mut phi,
            &mut q,
            &mut k,
            &mut k_prev,
            &mut outer_rel,
            &mut total_outer,
        );
        let sol = if self.config.use_cmfd_accel {
            let mut cmfd_accel =
                Nem1gCmfdAccel::new(mesh, xs, pattern, slots, &scat_flat, &dhat.sig_r);
            if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4), Some(t5)) =
                (ts0, ts1, ts2, ts3, ts4, ts5)
            {
                let t6 = std::time::Instant::now();
                tracing::debug!(
                    total_ms = t6.duration_since(t0).as_secs_f64() * 1e3,
                    mesh_setup_ms = t1.duration_since(t0).as_secs_f64() * 1e3,
                    fvm_ic0_ms = t2.duration_since(t1).as_secs_f64() * 1e3,
                    scat_dhat_ms = t3.duration_since(t2).as_secs_f64() * 1e3,
                    nodal_op_ms = t4.duration_since(t3).as_secs_f64() * 1e3,
                    warmup_ms = t5.duration_since(t4).as_secs_f64() * 1e3,
                    cmfd_new_ms = t6.duration_since(t5).as_secs_f64() * 1e3,
                    cells = mesh.num_cells(),
                    scat_mats = scat_flat.n_mats,
                    tau_slots = dhat.tau_table.len() / dhat.n_groups.max(1),
                    warm = warm.is_some(),
                    "nem-setup"
                );
            }
            self.run_nli_cmfd_loop(
                mesh,
                xs,
                tol,
                slots,
                topo,
                &scat_flat,
                &fvm_backup,
                &mut dhat,
                &mut nem_op,
                &mut cmfd_accel,
                &mut sweep_ws,
                &mut dhat_scratch,
                is_warm_dhat,
                state,
                offload,
            )?
        } else {
            self.run_nli_wielandt_loop(
                mesh,
                xs,
                tol,
                slots,
                topo,
                &scat_flat,
                &fvm_backup,
                &mut dhat,
                &mut nem_op,
                &mut sweep_ws,
                &mut dhat_scratch,
                state,
            )?
        };
        let warm_out = NemWarmState {
            flux: sol.flux.clone(),
            keff: sol.keff,
            n_groups: ng,
            n_faces: nf,
            dhat_vals: dhat.vals,
        };
        Ok((sol, warm_out))
    }

    /// Performs `init_warm` initial `FVM` power (or Wielandt-shifted) iterations to build a smooth
    /// starting flux before the first nonlinear `D_hat` update.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal FVM warmup helper mutating the NLI outer iteration state"
    )]
    pub(super) fn run_fvm_warmup(
        &self,
        nem_op: &NodalOperator,
        tol: &EigenTol,
        init_warm: usize,
        sweep_ws: &mut NemSweepWorkspace,
        phi: &mut Vec<f64>,
        q: &mut Vec<f64>,
        k: &mut f64,
        k_prev: &mut f64,
        outer_rel: &mut f64,
        total_outer: &mut usize,
    ) -> Result<(), NeutronicsError> {
        for step in 0..init_warm {
            let inner_tol = if self.config.use_cmfd_accel {
                1.0e-2
            } else {
                eisenstat_walker_tol(*outer_rel, tol.inner_floor)
            };
            let (k_next, phi_t, q_t) = if step < 2 || self.config.use_cmfd_accel {
                unshifted_step_ws(nem_op, false, phi, q, inner_tol, sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    false,
                    (*k, *k_prev, inner_tol),
                    (phi, q),
                    sweep_ws,
                )?
            };
            let (pn, qn, _, dphi, dq) =
                normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
            *outer_rel = dq.max(dphi);
            *k_prev = *k;
            *k = k_next;
            *phi = pn;
            *q = qn;
            *total_outer += 1;
        }
        Ok(())
    }
}

/// Per-phase wall-clock breakdown of the NEM NLI/CMFD outer loop (`ATOME_NEM_PROFILE=1` summary, `=2` per-cycle trace).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NemCycleTimings {
    pub(super) trace: bool,
    pub(super) dhat_ns: u64,
    pub(super) assemble_ns: u64,
    pub(super) sweep_ns: u64,
    pub(super) refresh_ns: u64,
    pub(super) cmfd_ns: u64,
    pub(super) fission_norm_ns: u64,
    pub(super) dhat_p1_ns: u64,
    pub(super) dhat_p2_ns: u64,
    pub(super) dhat_p3_ns: u64,
    pub(super) dhat_p4_ns: u64,
    pub(super) sweep_krylov_iters: usize,
    pub(super) cycles: usize,
    pub(super) nodal_updates: usize,
    pub(super) last_worst: WorstFaceDiag,
}

impl NemCycleTimings {
    // constructors
    /// Enables timing capture when `ATOME_NEM_PROFILE` is set to a non-zero value (`"2"` adds per-cycle traces).
    pub(super) fn from_env() -> Option<Self> {
        let v = std::env::var("ATOME_NEM_PROFILE").ok()?;
        let t = v.trim();
        if t.is_empty() || t == "0" {
            None
        } else {
            Some(Self {
                trace: t == "2",
                ..Self::default()
            })
        }
    }

    // functions
    pub(super) fn elapsed_ns(t0: std::time::Instant) -> u64 {
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Emits the accumulated per-phase timing breakdown and worst-face diagnostic via `tracing`.
    pub(super) fn report(&self, label: &str, k: f64, dhat_res: f64) {
        let total = self
            .dhat_ns
            .saturating_add(self.assemble_ns)
            .saturating_add(self.sweep_ns)
            .saturating_add(self.refresh_ns)
            .saturating_add(self.cmfd_ns)
            .saturating_add(self.fission_norm_ns);
        let ms = |ns: u64| atome_kernel::cast::u64_to_f64(ns) * 1.0e-6;
        let pct = |ns: u64| {
            if total == 0 {
                0.0
            } else {
                100.0 * atome_kernel::cast::u64_to_f64(ns)
                    / atome_kernel::cast::u64_to_f64(total)
            }
        };
        tracing::debug!(
            label,
            cycles = self.cycles,
            nodal_upd = self.nodal_updates,
            k,
            dhat_res,
            total_ms = ms(total),
            dhat_ms = ms(self.dhat_ns),
            dhat_pct = pct(self.dhat_ns),
            dhat_p1_ms = ms(self.dhat_p1_ns),
            dhat_p2_ms = ms(self.dhat_p2_ns),
            dhat_p3_ms = ms(self.dhat_p3_ns),
            dhat_p4_ms = ms(self.dhat_p4_ns),
            asm_ms = ms(self.assemble_ns),
            asm_pct = pct(self.assemble_ns),
            sweep_ms = ms(self.sweep_ns),
            sweep_pct = pct(self.sweep_ns),
            sweep_iters = self.sweep_krylov_iters,
            refresh_ms = ms(self.refresh_ns),
            refresh_pct = pct(self.refresh_ns),
            cmfd_ms = ms(self.cmfd_ns),
            cmfd_pct = pct(self.cmfd_ns),
            fiss_ms = ms(self.fission_norm_ns),
            fiss_pct = pct(self.fission_norm_ns),
            "nem-profile"
        );
        let w = self.last_worst;
        if w.err > 0.0 {
            tracing::debug!(
                face = w.f_idx,
                g = w.g,
                bnd = w.is_bnd,
                err = w.err,
                p0_i = w.p0_i,
                p0_j = w.p0_j,
                aj0 = w.aj0,
                aj2 = w.aj2,
                wf = w.omega_f,
                "nem-profile worst face"
            );
        }
    }
}

// - types section                                                                    - //

/// Immutable compact `SP3` FVM base matrices paired with packed face off-diagonal slot indices.
pub(super) type CompactAsmCtx<'a> = (&'a [Option<CompactNemBsr>], &'a [CompactFaceEntry]);

// - functions section                                                                - //

/// Computes `rhs_work = inv_k * q`, parallelized when `len >= 65_536`.
pub(super) fn scale_rhs_inv_k(q: &[f64], inv_k: f64, rhs_work: &mut [f64]) {
    if rhs_work.len() >= 65_536 {
        let chunk = rhs_work
            .len()
            .div_ceil(rayon::current_num_threads().max(1))
            .max(4_096);
        rhs_work
            .par_chunks_mut(chunk)
            .zip(q.par_chunks(chunk))
            .for_each(|(dst_c, q_c)| {
                for (dst, &qi) in dst_c.iter_mut().zip(q_c) {
                    *dst = inv_k * qi;
                }
            });
    } else {
        for (dst, &qi) in rhs_work.iter_mut().zip(q.iter()) {
            *dst = inv_k * qi;
        }
    }
}

impl TrigonalNemSolver {
    // functions
    /// Iteratively refines only the lagging `active_groups` (up to `max_burst` inner `D_hat` +
    /// subset sweep steps) once the global flux shape has settled in fast down-scatter cores.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "selective inner D_hat+within-group refinement burst on lagging groups before full-33G verification"
    )]
    pub(super) fn run_selective_dhat_burst(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        compact_asm: Option<CompactAsmCtx<'_>>,
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        rhs_work: &mut [f64],
        phi: &mut [f64],
        q: &[f64],
        k: f64,
        sel_thresh: f64,
        max_burst: usize,
        ref_floor: f64,
        dhat_res_prev: f64,
        last_group_err: &mut [f64],
        active_groups: &mut Vec<usize>,
        nodal_updates: &mut usize,
        mut timings: Option<&mut NemCycleTimings>,
    ) -> Result<bool, NeutronicsError> {
        let ng = xs.n_groups;
        let nc = mesh.num_cells();
        // Sync scratch buffers once with the freshly updated (phi, q, k) from the full cycle.
        scale_rhs_inv_k(q, 1.0 / k, rhs_work);
        sweep_ws.ensure_phi0_cell(nc * ng);
        fill_phi0_grp_all(self.config.mode, nc, ng, phi, &mut sweep_ws.phi0_cell);
        extract_cell_flux_and_q0_into(
            self.config.mode,
            nc,
            xs,
            scat_flat,
            &dhat.cell_has_fission,
            dhat.statics.as_ref(),
            phi,
            k,
            None,
            None,
            &mut dhat_scratch.phi0_cell,
            &mut dhat_scratch.q0_cell,
            &mut dhat_scratch.cell_fields,
        );

        let mut phi_dirty: Vec<usize> = Vec::new();
        let mut sub_res_prev = dhat_res_prev;
        let mut active_mask = vec![false; ng];
        let mut did_any = false;
        let mut sub_steps = 0_usize;

        for _step in 0..max_burst {
            if active_groups.is_empty()
                || *nodal_updates + 2 >= self.config.max_nodal_iters
            {
                break;
            }
            let t_dhat = timings.is_some().then(std::time::Instant::now);
            let mut sub_ns = [0_u64; 4];
            let (sub_res, _, sub_worst, sub_g_err) = perform_dhat_update(
                &dhat_update_config(&self.config, sub_res_prev),
                mesh,
                xs,
                topo,
                scat_flat,
                phi,
                k,
                Some(active_groups.as_slice()),
                Some(phi_dirty.as_slice()),
                ref_floor,
                dhat,
                dhat_scratch,
                timings.is_some().then_some(&mut sub_ns),
            )?;
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_dhat) {
                p.dhat_ns = p.dhat_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.dhat_p1_ns = p.dhat_p1_ns.saturating_add(sub_ns[0]);
                p.dhat_p2_ns = p.dhat_p2_ns.saturating_add(sub_ns[1]);
                p.dhat_p3_ns = p.dhat_p3_ns.saturating_add(sub_ns[2]);
                p.dhat_p4_ns = p.dhat_p4_ns.saturating_add(sub_ns[3]);
                p.nodal_updates += 1;
                p.last_worst = sub_worst;
            }
            *nodal_updates += 1;
            sub_steps += 1;
            did_any = true;
            sub_res_prev = sub_res;

            active_mask.fill(false);
            for &g in active_groups.iter() {
                last_group_err[g] = sub_g_err[g];
                active_mask[g] = true;
            }

            let t_asm = timings.is_some().then(std::time::Instant::now);
            let dhat_ro: &DhatState = dhat;
            if let Some((fvm_compact, off_slots)) = compact_asm {
                let asm_packed = &dhat_ro.asm_packed;
                nem_op.compact_within[..ng]
                    .par_iter_mut()
                    .zip(fvm_compact[..ng].par_iter())
                    .enumerate()
                    .for_each(|(g, (dst_opt, src_opt))| {
                        if active_mask[g]
                            && let (Some(dst_c), Some(src_c)) =
                                (dst_opt.as_mut(), src_opt.as_ref())
                        {
                            CompactNemBsr::assemble_from_fvm_tiled_into(
                                src_c, off_slots, asm_packed, ng, g, dst_c,
                            );
                        }
                    });
            } else {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        if active_mask[g] {
                            assemble_nem_group_from_fvm_into(
                                fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                            )
                        } else {
                            Ok(())
                        }
                    })?;
            }
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_asm) {
                p.assemble_ns = p
                    .assemble_ns
                    .saturating_add(NemCycleTimings::elapsed_ns(t0));
            }

            let sub_tol = (1.0e-2 * sub_res).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6);
            let t_sweep = timings.is_some().then(std::time::Instant::now);
            let sweep_iters = nem_op.solve_group_subset_into(
                active_groups,
                rhs_work,
                sub_tol,
                sweep_ws,
                phi,
            )?;
            if let (Some(p), Some(t0)) = (timings.as_deref_mut(), t_sweep) {
                p.sweep_ns = p.sweep_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.sweep_krylov_iters = p.sweep_krylov_iters.saturating_add(sweep_iters);
            }

            let next_active: Vec<usize> = active_groups
                .iter()
                .copied()
                .filter(|&g| sub_g_err[g] > sel_thresh)
                .collect();
            if let Some(p) = timings.as_ref()
                && p.trace
            {
                tracing::debug!(
                    step = sub_steps,
                    ng_act_prev = active_groups.len(),
                    ng_act_next = next_active.len(),
                    sub_dh = sub_res,
                    w_f = sub_worst.f_idx,
                    g = sub_worst.g,
                    wf = sub_worst.omega_f,
                    "nem-burst"
                );
            }
            phi_dirty.clear();
            phi_dirty.extend_from_slice(active_groups);
            *active_groups = next_active;
        }
        Ok(did_any)
    }

    /// Runs one interleaved 1G-`CMFD` `NLI` cycle: optional `D_hat` update + assembly, within-group
    /// multi-group sweep, 1G `j0` refresh, coarse `CMFD` solve/prolongation, and outer normalization.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single 1G-CMFD NLI cycle helper decomposed from run_nli_cmfd_loop"
    )]
    pub(super) fn run_one_cmfd_nli_cycle(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        compact_asm: Option<CompactAsmCtx<'_>>,
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        cmfd: &mut Nem1gCmfdAccel,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        work_vecs: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
        ctrl: (usize, bool, bool, f64, &mut f64, &mut usize),
        dhat_diag: (&mut f64, &mut Vec<f64>),
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
        timings: Option<&mut NemCycleTimings>,
    ) -> Result<(f64, f64, f64), NeutronicsError> {
        let (rhs_work, phi_work, q_work, fiss_rate) = work_vecs;
        let (
            cycle,
            dhat_frozen,
            is_warm_dhat,
            cmfd_omega,
            max_d_hat_residual,
            nodal_updates,
        ) = ctrl;
        let (last_max_ref, last_group_err) = dhat_diag;
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        let mut prof = timings;
        if !dhat_frozen {
            let t_dhat = prof.is_some().then(std::time::Instant::now);
            let mut sub_ns = [0_u64; 4];
            let dhat_prev_res = if cycle == 0 && is_warm_dhat {
                0.0
            } else {
                *max_d_hat_residual
            };
            let (dh_res, eff_ref, worst, g_err) = perform_dhat_update(
                &dhat_update_config(&self.config, dhat_prev_res),
                mesh,
                xs,
                topo,
                scat_flat,
                phi,
                *k,
                None,
                None,
                0.0,
                dhat,
                dhat_scratch,
                prof.is_some().then_some(&mut sub_ns),
            )?;
            *max_d_hat_residual = dh_res;
            *last_max_ref = eff_ref;
            *last_group_err = g_err;
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_dhat) {
                p.dhat_ns = p.dhat_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
                p.dhat_p1_ns = p.dhat_p1_ns.saturating_add(sub_ns[0]);
                p.dhat_p2_ns = p.dhat_p2_ns.saturating_add(sub_ns[1]);
                p.dhat_p3_ns = p.dhat_p3_ns.saturating_add(sub_ns[2]);
                p.dhat_p4_ns = p.dhat_p4_ns.saturating_add(sub_ns[3]);
                p.nodal_updates += 1;
                p.last_worst = worst;
            }
            *nodal_updates += 1;
            let t_asm = prof.is_some().then(std::time::Instant::now);
            let dhat_ro: &DhatState = dhat;
            if let Some((fvm_compact, off_slots)) = compact_asm {
                let asm_packed = &dhat_ro.asm_packed;
                nem_op.compact_within[..ng]
                    .par_iter_mut()
                    .zip(fvm_compact[..ng].par_iter())
                    .enumerate()
                    .for_each(|(g, (dst_opt, src_opt))| {
                        if let (Some(dst_c), Some(src_c)) =
                            (dst_opt.as_mut(), src_opt.as_ref())
                        {
                            CompactNemBsr::assemble_from_fvm_tiled_into(
                                src_c, off_slots, asm_packed, ng, g, dst_c,
                            );
                        }
                    });
            } else {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        assemble_nem_group_from_fvm_into(
                            fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                        )
                    })?;
            }
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_asm) {
                p.assemble_ns = p
                    .assemble_ns
                    .saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
        }
        scale_rhs_inv_k(q, 1.0 / *k, rhs_work);
        let inner_tol = if *outer_rel > 1.0e-3 {
            (1.0e-3 * *outer_rel).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6)
        } else {
            (1.0e-2 * *outer_rel).clamp(tol.inner_floor.min(1.0e-6), 1.0e-6)
        };
        let t_sweep = prof.is_some().then(std::time::Instant::now);
        let sweep_iters = nem_op.solve_group_sweep_into(
            false,
            rhs_work,
            inner_tol,
            Some(phi),
            sweep_ws,
            phi_work,
        )?;
        if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_sweep) {
            p.sweep_ns = p.sweep_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            p.sweep_krylov_iters = p.sweep_krylov_iters.saturating_add(sweep_iters);
        }
        let skip_cmfd = *outer_rel <= 2.0e-8
            && (*max_d_hat_residual <= self.config.d_hat_tol.max(5.0e-7) || dhat_frozen);
        let (k_cmfd, prolonged) = if skip_cmfd {
            (*k, false)
        } else {
            let t_ref = prof.is_some().then(std::time::Instant::now);
            dhat.refresh_nli_j0_only(
                self.config.mode,
                mesh,
                xs,
                phi_work,
                &mut dhat_scratch.phi0_cell,
            )?;
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_ref) {
                p.refresh_ns =
                    p.refresh_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
            let t_cmfd = prof.is_some().then(std::time::Instant::now);
            let (coarse_tol, coarse_max_outer) =
                cmfd_adaptive_schedule(*outer_rel, tol.k_tol, tol.fiss_tol);
            let (od_damping, eff_cmfd_omega) = if *outer_rel > 2.0e-4 {
                (0.02, cmfd_omega)
            } else {
                (0.10, cmfd_omega)
            };
            let res_cmfd = cmfd.step(
                xs,
                self.config.mode,
                phi_work,
                *k,
                &dhat.face_j0_1g,
                coarse_tol,
                coarse_max_outer,
                eff_cmfd_omega,
                od_damping,
                self.config.max_inner,
                self.config.gmres_restart,
                offload,
            );
            if let (Some(p), Some(t0)) = (prof.as_deref_mut(), t_cmfd) {
                p.cmfd_ns = p.cmfd_ns.saturating_add(NemCycleTimings::elapsed_ns(t0));
            }
            res_cmfd
        };
        let t_fiss = prof.is_some().then(std::time::Instant::now);
        nem_op.apply_f_into(phi_work, fiss_rate, q_work)?;
        let k_next = if prolonged {
            k_cmfd
        } else {
            let qq = par_dot(q, q);
            let qq_t = par_dot(q, q_work);
            if qq_t > 0.0 && qq_t.is_finite() {
                *k * (qq_t / qq)
            } else {
                *k
            }
        };
        let (dk, dphi, dq) =
            normalize_outer_step_inplace(phi, q, phi_work, q_work, *k, k_next)?;
        if let (Some(p), Some(t0)) = (prof, t_fiss) {
            p.fission_norm_ns = p
                .fission_norm_ns
                .saturating_add(NemCycleTimings::elapsed_ns(t0));
            p.cycles += 1;
        }
        *outer_rel = dq.max(dphi);
        *k_prev = *k;
        *k = k_next;
        *total_outer += 1;
        let _ = cycle;
        Ok((dk, dphi, dq))
    }

    /// Drives the 1G-`CMFD`-accelerated `NLI` outer loop with adaptive `D_hat` cadence, `C28`
    /// damping ladder, selective active-group tail refinement bursts, and fail-fast freeze checks.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "1G-CMFD accelerated NLI outer loop interleaved with D_hat updates"
    )]
    pub(super) fn run_nli_cmfd_loop(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        cmfd: &mut Nem1gCmfdAccel,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        is_warm_dhat: bool,
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
        mut offload: Option<&mut (dyn CoarseEigenSolver + '_)>,
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;
        let mut damp_level = 0_u8;
        let mut prev_dq = f64::INFINITY;
        let max_cycles = self.config.max_outer.saturating_sub(*total_outer).max(1);
        let total = nem_op.total_dof();
        let mut rhs_work = vec![0.0_f64; total];
        let mut phi_work = vec![0.0_f64; total];
        let mut q_work = vec![0.0_f64; total];
        let mut fiss_rate = vec![0.0_f64; mesh.num_cells()];
        let mut timings = NemCycleTimings::from_env();
        let ng = xs.n_groups;
        let all_compact = nem_op.compact_within.len() == ng
            && nem_op.compact_within.iter().all(Option::is_some);
        let fvm_compact: Vec<Option<CompactNemBsr>> = if all_compact {
            nem_op.compact_within.clone()
        } else {
            Vec::new()
        };
        let compact_off_slots = if all_compact {
            fvm_compact
                .first()
                .and_then(Option::as_ref)
                .and_then(|c| c.build_face_off_slots(mesh.faces()))
        } else {
            None
        };
        let sync_full_within = |nem_op: &mut NodalOperator| {
            if compact_off_slots.is_some() {
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter())
                    .for_each(|(dst_g, cmp_opt)| {
                        if let (WithinGroupOperator::Sp3(bsr), Some(cmp)) =
                            (dst_g, cmp_opt.as_ref())
                        {
                            cmp.write_back_to_bsr(bsr);
                        }
                    });
            }
        };

        let mut last_max_ref = 1.0e-30_f64;
        let mut last_group_err = vec![f64::INFINITY; ng];
        let mut ran_burst = false;

        for cycle in 0..max_cycles {
            let cmfd_omega = damping_omega(damp_level);
            let compact_asm = compact_off_slots
                .as_deref()
                .map(|off| (&fvm_compact[..], off));
            // Adaptive D_hat cadence: once initial shape settles (cycle >= 4) and D_hat residual is
            // already well ahead of the outer flux residual, alternate cheap sweep+CMFD cycles with
            // D_hat updates to cut D_hat+assembly work without slowing flux convergence.
            let skip_dhat = dhat_frozen
                || (!ran_burst
                    && cycle >= 3
                    && cycle % 2 == 1
                    && *outer_rel > 10.0 * tol.flux_tol
                    && max_d_hat_residual <= 0.5 * *outer_rel
                    && max_d_hat_residual > dhat_gate);
            ran_burst = false;
            let (dk, dphi, dq) = self.run_one_cmfd_nli_cycle(
                mesh,
                xs,
                tol,
                slots,
                topo,
                scat_flat,
                fvm_within,
                compact_asm,
                dhat,
                nem_op,
                cmfd,
                sweep_ws,
                dhat_scratch,
                (&mut rhs_work, &mut phi_work, &mut q_work, &mut fiss_rate),
                (
                    cycle,
                    skip_dhat,
                    is_warm_dhat,
                    cmfd_omega,
                    &mut max_d_hat_residual,
                    &mut nodal_updates,
                ),
                (&mut last_max_ref, &mut last_group_err),
                (phi, q, k, k_prev, outer_rel, total_outer),
                offload.as_deref_mut(),
                timings.as_mut(),
            )?;
            if let Some(p) = timings.as_ref()
                && p.trace
            {
                let w = p.last_worst;
                let n_dirty = last_group_err
                    .iter()
                    .filter(|&&e| e > 0.25 * dhat_gate)
                    .count();
                let t_cum_ns = p.dhat_ns
                    + p.assemble_ns
                    + p.sweep_ns
                    + p.refresh_ns
                    + p.cmfd_ns
                    + p.fission_norm_ns;
                tracing::debug!(
                    cyc = cycle,
                    upd = nodal_updates,
                    skip = usize::from(skip_dhat),
                    k = *k,
                    dk,
                    dphi,
                    dq,
                    dh = max_d_hat_residual,
                    dirty_g = n_dirty,
                    damp = damp_level,
                    w_f = w.f_idx,
                    g = w.g,
                    wf = w.omega_f,
                    t_cum_ms =
                        std::time::Duration::from_nanos(t_cum_ns).as_secs_f64() * 1e3,
                    dhat_cum_ms =
                        std::time::Duration::from_nanos(p.dhat_ns).as_secs_f64() * 1e3,
                    sweep_cum_ms =
                        std::time::Duration::from_nanos(p.sweep_ns).as_secs_f64() * 1e3,
                    "nem-trace"
                );
            }
            // C28 damping ladder: step deeper on a genuine spike (normalized by cmfd_omega so
            // recovering from a damped step cannot self-trigger a 2-cycle ping-pong).
            let dq_eff = dq / cmfd_omega.max(0.1);
            let spiked = cycle >= 1 && dq_eff > 2.5 * prev_dq;
            damp_level = damping_level_next(damp_level, spiked);
            prev_dq = dq_eff;

            let eff_dhat_gate = if dhat_frozen {
                dhat_gate.max(1.0e-6)
            } else {
                dhat_gate
            };
            if (!skip_dhat || dhat_frozen)
                && damping_accepts_convergence(damp_level)
                && max_d_hat_residual <= eff_dhat_gate
                && dk < tol.k_tol
                && dphi < tol.flux_tol
                && dq < tol.fiss_tol
            {
                let res = eigen_residual(nem_op, false, *k, phi)?;
                if res <= tol.fiss_tol.min(tol.k_tol).max(1.0e-12) {
                    sync_full_within(nem_op);
                    if let Some(p) = timings {
                        p.report("converged", *k, max_d_hat_residual);
                    }
                    return Ok(finalize_nodal_solution(
                        nem_op,
                        phi,
                        q,
                        (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                    ));
                }
            }
            // Active-group selective tail refinement: once the global flux shape has settled in a
            // fast down-scatter core and only a small subset of groups lag behind `dhat_gate`,
            // refine those groups cheaply in an inner burst before the next mandatory full-33G cycle.
            if !dhat_frozen
                && !skip_dhat
                && !nem_op.has_upscatter
                && ng >= 8
                && damping_accepts_convergence(damp_level)
                && max_d_hat_residual > dhat_gate
                && *outer_rel <= 5.0e-6
                && nodal_updates + 2 < self.config.max_nodal_iters
            {
                let sel_thresh = 0.25 * dhat_gate;
                let mut active_groups: Vec<usize> = (0..ng)
                    .filter(|&g| last_group_err[g] > sel_thresh)
                    .collect();
                if !active_groups.is_empty() && active_groups.len() <= (ng * 3) / 4 {
                    ran_burst = self.run_selective_dhat_burst(
                        mesh,
                        xs,
                        tol,
                        slots,
                        topo,
                        scat_flat,
                        fvm_within,
                        compact_asm,
                        dhat,
                        nem_op,
                        sweep_ws,
                        dhat_scratch,
                        &mut rhs_work,
                        phi,
                        q,
                        *k,
                        sel_thresh,
                        16,
                        last_max_ref,
                        max_d_hat_residual,
                        &mut last_group_err,
                        &mut active_groups,
                        &mut nodal_updates,
                        timings.as_mut(),
                    )?;
                }
            }
            if (max_d_hat_residual <= dhat_gate && *outer_rel <= dhat_gate.max(1.0e-6))
                || nodal_updates >= self.config.max_nodal_iters
            {
                dhat_frozen = true;
            }
            // Fail fast: once D_hat is frozen above the exit gate, no further cycle can pass it.
            if dhat_frozen && max_d_hat_residual > dhat_gate.max(1.0e-6) {
                break;
            }
            if *total_outer >= self.config.max_outer {
                break;
            }
        }

        let res = eigen_residual(nem_op, false, *k, phi)?;
        if max_d_hat_residual <= dhat_gate.max(1.0e-6)
            && res <= tol.fiss_tol.max(1.0e-11) * 20.0
        {
            sync_full_within(nem_op);
            if let Some(p) = timings {
                p.report("converged_tail", *k, max_d_hat_residual);
            }
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        if let Some(p) = timings {
            p.report("non_converged", *k, max_d_hat_residual);
        }

        Err(NeutronicsError::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

    /// Executes up to `step_budget` unshifted or Wielandt-shifted outer eigenvalue substeps on the
    /// frozen `nem_op`, returning `Some(solution)` if all convergence gates pass.
    #[allow(
        clippy::too_many_arguments,
        reason = "runs Wielandt outer substeps between NLI D_hat updates"
    )]
    pub(super) fn run_wielandt_substeps(
        &self,
        nem_op: &NodalOperator,
        tol: &EigenTol,
        sweep_ws: &mut NemSweepWorkspace,
        step_budget: usize,
        dhat_stats: (usize, f64),
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
    ) -> Result<Option<NodalEigenSolution>, NeutronicsError> {
        let (nodal_updates, max_d_hat_residual) = dhat_stats;
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let dhat_gate = self.config.d_hat_tol;
        for _sub in 0..step_budget {
            if *total_outer >= self.config.max_outer {
                break;
            }
            let inner_tol = eisenstat_walker_tol(*outer_rel, tol.inner_floor);
            let (k_next, phi_t, q_t) = if *total_outer < self.config.wielandt_warm {
                unshifted_step_ws(nem_op, false, phi, q, inner_tol, sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    false,
                    (*k, *k_prev, inner_tol),
                    (phi, q),
                    sweep_ws,
                )?
            };
            let (pn, qn, dk, dphi, dq) =
                normalize_outer_step(phi, q, &phi_t, &q_t, *k, k_next)?;
            *outer_rel = dq.max(dphi);
            *k_prev = *k;
            *k = k_next;
            *phi = pn;
            *q = qn;
            *total_outer += 1;

            if max_d_hat_residual <= dhat_gate
                && dk < tol.k_tol
                && dphi < tol.flux_tol
                && dq < tol.fiss_tol
            {
                let res = eigen_residual(nem_op, false, *k, phi)?;
                if res <= tol.fiss_tol.max(1.0e-12) * 10.0 {
                    return Ok(Some(finalize_nodal_solution(
                        nem_op,
                        phi,
                        q,
                        (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
                    )));
                }
            }
        }
        Ok(None)
    }

    /// Drives the unaccelerated Wielandt `NLI` outer loop alternating full `D_hat` updates with
    /// `nodal_update_every` outer eigenvalue substeps until convergence or freeze.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal NLI fixed-point loop mutating D_hat, within-group operators, and outer state"
    )]
    pub(super) fn run_nli_wielandt_loop(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
        slots: &NemSparsitySlots,
        topo: &NemMeshTopo,
        scat_flat: &FlatScatter,
        fvm_within: &[WithinGroupOperator],
        dhat: &mut DhatState,
        nem_op: &mut NodalOperator,
        sweep_ws: &mut NemSweepWorkspace,
        dhat_scratch: &mut DhatScratch,
        state: (
            &mut Vec<f64>,
            &mut Vec<f64>,
            &mut f64,
            &mut f64,
            &mut f64,
            &mut usize,
        ),
    ) -> Result<NodalEigenSolution, NeutronicsError> {
        let (phi, q, k, k_prev, outer_rel, total_outer) = state;
        let ng = xs.n_groups;
        let mut nodal_updates = 0_usize;
        let mut max_d_hat_residual = f64::INFINITY;
        let dhat_gate = self.config.d_hat_tol;
        let mut dhat_frozen = false;

        for _nodal_iter in 0..self.config.max_nodal_iters {
            if !dhat_frozen {
                let (dh_res, _, _, _) = perform_dhat_update(
                    &dhat_update_config(&self.config, max_d_hat_residual),
                    mesh,
                    xs,
                    topo,
                    scat_flat,
                    phi,
                    *k,
                    None,
                    None,
                    0.0,
                    dhat,
                    dhat_scratch,
                    None,
                )?;
                max_d_hat_residual = dh_res;
                nodal_updates += 1;
                let dhat_ro: &DhatState = dhat;
                nem_op.within_group[..ng]
                    .par_iter_mut()
                    .zip(nem_op.compact_within[..ng].par_iter_mut())
                    .zip(fvm_within[..ng].par_iter())
                    .enumerate()
                    .try_for_each(|(g, ((dst_g, cmp_g), fvm_g))| {
                        assemble_nem_group_from_fvm_into(
                            fvm_g, mesh, slots, dhat_ro, g, dst_g, cmp_g,
                        )
                    })?;
            }

            let step_budget = if dhat_frozen {
                self.config.max_outer.saturating_sub(*total_outer)
            } else {
                self.config.nodal_update_every.max(1)
            };
            if let Some(sol) = self.run_wielandt_substeps(
                nem_op,
                tol,
                sweep_ws,
                step_budget,
                (nodal_updates, max_d_hat_residual),
                (phi, q, k, k_prev, outer_rel, total_outer),
            )? {
                return Ok(sol);
            }
            if max_d_hat_residual <= dhat_gate && *outer_rel <= dhat_gate.max(1.0e-6) {
                dhat_frozen = true;
            }
            if *total_outer >= self.config.max_outer {
                break;
            }
        }

        let res = eigen_residual(nem_op, false, *k, phi)?;
        if max_d_hat_residual <= dhat_gate.max(1.0e-6)
            && res <= tol.fiss_tol.max(1.0e-11) * 20.0
        {
            return Ok(finalize_nodal_solution(
                nem_op,
                phi,
                q,
                (*k, *total_outer, nodal_updates, max_d_hat_residual, res),
            ));
        }

        Err(NeutronicsError::NonConverged(format!(
            "TrigonalNemSolver did not converge in {} outer / {nodal_updates} nodal updates (k={:.8}, res={res:.3e}, d_hat_res={max_d_hat_residual:.3e})",
            *total_outer, *k
        )))
    }

    /// Solves the exact algebraic discrete adjoint eigenvalue problem `(M^{NEM})^T Phi^dagger = (1/k^dagger) F^T Phi^dagger`
    /// using the converged `D_hat` coupling stored inside `nem_op`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if adjoint iterations fail to converge or `k_adj` mismatches `keff_fwd`.
    pub fn solve_adjoint(
        &self,
        nem_op: &NodalOperator,
        keff_fwd: Option<f64>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        let sol = self.solve_frozen_eigen(nem_op, true, None, tol)?;
        let k_gate = (tol.k_tol * 10.0).min(1.0e-7);
        if let Some(kf) = keff_fwd
            && (sol.keff - kf).abs() >= k_gate
        {
            return Err(NeutronicsError::NonConverged(format!(
                "nodal adjoint eigenvalue mismatch: k_adj={} vs k_fwd={kf} (gate={k_gate})",
                sol.keff
            )));
        }
        Ok(sol)
    }

    /// Converges the forward eigenpair `M^{NEM} Phi = (1/k) F Phi` of the frozen operator `nem_op`
    /// (no further `D_hat` updates) to the same tight tolerances as [`Self::solve_adjoint`],
    /// starting from `guess` (typically the NLI solution). The NLI loop stops at the caller's
    /// `k_tol`, so comparing its `k` with the adjoint `k` below that tolerance measures the NLI
    /// stopping point, not the adjoint: compare the adjoint against this instead.
    ///
    /// # Errors
    /// Returns [`NeutronicsError`] if the iterations fail to converge.
    pub fn solve_frozen_forward(
        &self,
        nem_op: &NodalOperator,
        guess: Option<(&FluxVec, f64)>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        self.solve_frozen_eigen(nem_op, false, guess, tol)
    }

    /// Forward or adjoint Wielandt power iteration on a frozen nodal operator at
    /// `k_tol <= 1e-12`, `fiss_tol <= 1e-11`.
    pub(super) fn solve_frozen_eigen(
        &self,
        nem_op: &NodalOperator,
        adjoint: bool,
        guess: Option<(&FluxVec, f64)>,
        tol: &EigenTol,
    ) -> Result<EigenSolution, NeutronicsError> {
        validate_eigen_tol(tol)?;
        let eff_tol = EigenTol {
            k_tol: tol.k_tol.min(1.0e-12),
            flux_tol: tol.flux_tol.min(1.0e-10),
            fiss_tol: tol.fiss_tol.min(1.0e-11),
            inner_floor: tol.inner_floor.min(1.0e-13),
        };
        let (mut phi, mut q, mut k, mut k_prev, mut outer_rel) =
            init_nodal_state(nem_op, adjoint, guess)?;
        let mut sweep_ws = NemSweepWorkspace::new(nem_op.dof_per_group());

        for iter in 0..self.config.max_outer {
            let inner_tol = eisenstat_walker_tol(outer_rel, eff_tol.inner_floor);
            let (k_next, phi_t, q_t) = if iter < self.config.wielandt_warm {
                unshifted_step_ws(nem_op, adjoint, &phi, &q, inner_tol, &mut sweep_ws)?
            } else {
                self.wielandt_shifted_step(
                    nem_op,
                    adjoint,
                    (k, k_prev, inner_tol),
                    (&phi, &q),
                    &mut sweep_ws,
                )?
            };
            let (pn, qn, dk, dphi, dq) =
                normalize_outer_step(&phi, &q, &phi_t, &q_t, k, k_next)?;
            outer_rel = dq.max(dphi);
            k_prev = k;
            k = k_next;
            phi = pn;
            q = qn;

            if dk < eff_tol.k_tol && dphi < eff_tol.flux_tol && dq < eff_tol.fiss_tol {
                let res = eigen_residual(nem_op, adjoint, k, &phi)?;
                if res <= eff_tol.fiss_tol.max(1.0e-12) * 10.0 {
                    canonicalize_sign(nem_op, &mut phi, &mut q);
                    return Ok(EigenSolution {
                        keff: k,
                        flux: FluxVec(phi),
                        outer_iters: iter + 1,
                        residual: res,
                    });
                }
            }
        }
        let which = if adjoint { "adjoint" } else { "frozen forward" };
        Err(NeutronicsError::NonConverged(format!(
            "nodal {which} solver did not converge in {} outer iterations (last k={k})",
            self.config.max_outer
        )))
    }

    /// Validates solver config bounds, `EigenTol`, `MacroXsField` dimensions, and rejects
    /// unsupported `BoundaryCond::MmsFlux` boundary faces.
    pub(super) fn validate_inputs(
        &self,
        mesh: &dyn GeometryEngine,
        xs: &MacroXsField,
        tol: &EigenTol,
    ) -> Result<(), NeutronicsError> {
        validate_eigen_tol(tol)?;
        if !self.config.d_hat_damping.is_finite()
            || self.config.d_hat_damping <= 0.0
            || self.config.d_hat_damping > 1.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_damping {} (must be in (0, 1])",
                self.config.d_hat_damping
            )));
        }
        if !self.config.d_hat_max_ratio.is_finite() || self.config.d_hat_max_ratio <= 0.0
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_max_ratio {}",
                self.config.d_hat_max_ratio
            )));
        }
        if !self.config.d_hat_tol.is_finite() || self.config.d_hat_tol <= 0.0 {
            return Err(NeutronicsError::InvalidInput(format!(
                "invalid d_hat_tol {}",
                self.config.d_hat_tol
            )));
        }
        if self.config.max_nodal_iters == 0 {
            return Err(NeutronicsError::InvalidInput(
                "max_nodal_iters must be >= 1".to_string(),
            ));
        }
        if mesh.num_cells() == 0 || xs.n_groups == 0 || xs.n_cells != mesh.num_cells() {
            return Err(NeutronicsError::InvalidInput(
                "mesh and MacroXsField cell/group count mismatch".to_string(),
            ));
        }
        if mesh
            .faces()
            .iter()
            .any(|f| matches!(f.kind, FaceKind::Boundary(BoundaryCond::MmsFlux(_))))
        {
            return Err(NeutronicsError::InvalidInput(
                "TrigonalNemSolver does not accept BoundaryCond::MmsFlux faces"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Performs one matrix-free Wielandt-shifted inverse iteration solving
    /// `(M - (1/k_s) F) phi_t = (1/k - 1/k_s) F phi` via restarted `GMRES(m)`, falling back to an
    /// unshifted step if the shift fails to converge.
    pub(super) fn wielandt_shifted_step(
        &self,
        op: &NodalOperator,
        adjoint: bool,
        k_cfg: (f64, f64, f64),
        pq: (&[f64], &[f64]),
        sweep_ws: &mut NemSweepWorkspace,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), NeutronicsError> {
        let (k, k_prev, inner_tol) = k_cfg;
        let (phi, q) = pq;
        let n = op.total_dof();
        let mut k_s = wielandt_shift_f64(
            k,
            k_prev,
            self.config.wielandt_delta_min,
            self.config.wielandt_cs,
        )?;
        for attempt in 0..8 {
            let inv_k = 1.0 / k;
            let inv_ks = 1.0 / k_s;
            let rhs: Vec<f64> = q.iter().map(|&qi| (inv_k - inv_ks) * qi).collect();
            let apply_shifted = |v: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
                let mut mv = if adjoint {
                    op.apply_m_transpose(v)?
                } else {
                    op.apply_m(v)?
                };
                let fv = if adjoint {
                    op.apply_f_transpose(v)?
                } else {
                    op.apply_f(v)?
                };
                for (o, &f) in mv.iter_mut().zip(&fv) {
                    *o -= inv_ks * f;
                }
                Ok(mv)
            };
            let apply_prec = |r: &[f64]| -> Result<Vec<f64>, NeutronicsError> {
                let inner_p = if attempt == 0 {
                    (0.5 * inner_tol.sqrt()).clamp(1.0e-3, 1.0e-2)
                } else {
                    (inner_tol * 0.1).clamp(1.0e-13, 1.0e-5)
                };
                let mut out = vec![0.0_f64; n];
                op.solve_group_sweep_into(adjoint, r, inner_p, None, sweep_ws, &mut out)?;
                Ok(out)
            };
            match gmres_matrix_free(
                n,
                apply_shifted,
                apply_prec,
                &rhs,
                Some(phi),
                self.config.gmres_restart,
                inner_tol,
                8,
            ) {
                Ok((phi_t, _)) => {
                    let q_t = if adjoint {
                        op.apply_f_transpose(&phi_t)?
                    } else {
                        op.apply_f(&phi_t)?
                    };
                    let qq = dot(q, q);
                    let qq_t = dot(q, &q_t);
                    if qq_t > 0.0 && qq_t.is_finite() {
                        let inv_k_new = inv_ks + (inv_k - inv_ks) * (qq / qq_t);
                        if inv_k_new > 0.0 && inv_k_new.is_finite() {
                            return Ok((1.0 / inv_k_new, phi_t, q_t));
                        }
                    }
                }
                Err(NeutronicsError::NonConverged(_)) => {}
                Err(e) => return Err(e),
            }
            k_s = wielandt_shift_raise_f64(k_s, k, self.config.wielandt_delta_min)?;
        }
        unshifted_step_ws(op, adjoint, phi, q, inner_tol, sweep_ws)
    }
}

/// Validates that every tolerance in `EigenTol` is strictly positive and finite.
pub(super) fn validate_eigen_tol(tol: &EigenTol) -> Result<(), NeutronicsError> {
    if !tol.k_tol.is_finite()
        || tol.k_tol <= 0.0
        || !tol.flux_tol.is_finite()
        || tol.flux_tol <= 0.0
        || !tol.fiss_tol.is_finite()
        || tol.fiss_tol <= 0.0
        || !tol.inner_floor.is_finite()
        || tol.inner_floor <= 0.0
    {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid EigenTol: {tol:?}"
        )));
    }
    Ok(())
}

/// Finds the lowest destination group receiving nonzero thermal upscatter (`src > dst`).
/// Called only after `validate_mesh_and_xs_all_groups` reports `has_upscatter == true`.
pub(super) fn find_first_upscatter_group(xs: &MacroXsField) -> usize {
    let ng = xs.n_groups;
    let mut first_g = ng;
    let mut prev: Option<&Arc<CsrMatrixF64>> = None;
    for s0 in xs.state_sig_s0() {
        if let Some(p) = prev
            && Arc::ptr_eq(p, s0)
        {
            continue;
        }
        prev = Some(s0);
        for dst in 0..first_g {
            let (rs, re) = csr_row_range(&s0.indptr, dst);
            for k in rs..re {
                if u32_to_usize(s0.indices[k]) > dst && s0.values[k] != 0.0 {
                    first_g = dst;
                    break;
                }
            }
        }
        if first_g == 0 {
            return 0;
        }
    }
    first_g
}

// - types section                                                                    - //

/// Outer iteration state `(phi, q, k, k_prev, outer_rel)` (or `(phi_next, q_next, dk, dphi, dq)`
/// after normalization).
pub(super) type OuterStateTuple = (Vec<f64>, Vec<f64>, f64, f64, f64);

// - functions section                                                                - //

/// Initializes normalized `(phi, q, k, k_prev, outer_rel)` from an optional finite `guess` or a
/// uniform flat flux, rejecting non-fissile cores with zero fission source.
pub(super) fn init_nodal_state(
    op: &NodalOperator,
    adjoint: bool,
    guess: Option<(&FluxVec, f64)>,
) -> Result<OuterStateTuple, NeutronicsError> {
    let n = op.total_dof();
    if let Some((phi0, k0)) = guess
        && phi0.0.len() == n
        && phi0.0.iter().all(|v| v.is_finite())
        && k0.is_finite()
        && k0 > 0.0
    {
        let mut phi = phi0.0.clone();
        let mut q = if adjoint {
            op.apply_f_transpose(&phi)?
        } else {
            op.apply_f(&phi)?
        };
        let q_norm = dot(&q, &q).sqrt();
        if q_norm > 1.0e-30 && q_norm.is_finite() {
            for v in &mut phi {
                *v /= q_norm;
            }
            for v in &mut q {
                *v /= q_norm;
            }
            return Ok((phi, q, k0, k0, 1.0e-2));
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
    let mut q = if adjoint {
        op.apply_f_transpose(&phi)?
    } else {
        op.apply_f(&phi)?
    };
    let q_norm = dot(&q, &q).sqrt();
    if q_norm <= 1.0e-30 || !q_norm.is_finite() {
        return Err(NeutronicsError::InvalidInput(
            "initial fission source is zero (non-fissile core)".to_string(),
        ));
    }
    for v in &mut phi {
        *v /= q_norm;
    }
    for v in &mut q {
        *v /= q_norm;
    }
    Ok((phi, q, 1.0, 1.0, 1.0))
}

/// Performs one unshifted power iteration `M phi_t = q` (or transpose) and returns the Rayleigh
/// quotient eigenvalue estimate `(k_next, phi_t, q_t)`.
pub(super) fn unshifted_step_ws(
    op: &NodalOperator,
    adjoint: bool,
    phi: &[f64],
    q: &[f64],
    inner_tol: f64,
    sweep_ws: &mut NemSweepWorkspace,
) -> Result<(f64, Vec<f64>, Vec<f64>), NeutronicsError> {
    let mut phi_t = vec![0.0_f64; op.total_dof()];
    op.solve_group_sweep_into(adjoint, q, inner_tol, Some(phi), sweep_ws, &mut phi_t)?;
    let q_t = if adjoint {
        op.apply_f_transpose(&phi_t)?
    } else {
        op.apply_f(&phi_t)?
    };
    let qq = dot(q, q);
    let qq_t = dot(q, &q_t);
    if qq_t <= 0.0 || !qq_t.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "non-positive Rayleigh inner product in nodal unshifted step".to_string(),
        ));
    }
    Ok((qq_t / qq, phi_t, q_t))
}

/// Zero-allocation parallel in-place outer normalization (`phi <- phi_t / ||q_t||_2`,
/// `q <- q_t / ||q_t||_2`) with deterministic 4-slab reductions.
pub(super) fn normalize_outer_step_inplace(
    phi: &mut [f64],
    q: &mut [f64],
    phi_t: &[f64],
    q_t: &[f64],
    k: f64,
    k_next: f64,
) -> Result<(f64, f64, f64), NeutronicsError> {
    let qt_norm = par_dot(q_t, q_t).sqrt();
    if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source norm collapsed in nodal iteration".to_string(),
        ));
    }
    let inv_norm = 1.0 / qt_norm;
    let n = phi.len();
    let (phi_max, dphi_max, dq_sq) = if n < 65_536 {
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut dqs = 0.0_f64;
        for i in 0..n {
            let pn = phi_t[i] * inv_norm;
            let qn = q_t[i] * inv_norm;
            pm = pm.max(pn.abs());
            dm = dm.max((pn - phi[i]).abs());
            let dq = qn - q[i];
            dqs += dq * dq;
            phi[i] = pn;
            q[i] = qn;
        }
        (pm, dm, dqs)
    } else {
        const SLABS: usize = 4;
        let chunk = n.div_ceil(SLABS);
        let n_slabs = n.div_ceil(chunk);
        let mut part = [(0.0_f64, 0.0_f64, 0.0_f64); SLABS];
        part[..n_slabs]
            .par_iter_mut()
            .zip(phi.par_chunks_mut(chunk))
            .zip(q.par_chunks_mut(chunk))
            .zip(phi_t.par_chunks(chunk))
            .zip(q_t.par_chunks(chunk))
            .for_each(|((((out, p_c), q_c), pt_c), qt_c)| {
                let mut pm = 0.0_f64;
                let mut dm = 0.0_f64;
                let mut dqs = 0.0_f64;
                for i in 0..p_c.len() {
                    let pn = pt_c[i] * inv_norm;
                    let qn = qt_c[i] * inv_norm;
                    pm = pm.max(pn.abs());
                    dm = dm.max((pn - p_c[i]).abs());
                    let dq = qn - q_c[i];
                    dqs += dq * dq;
                    p_c[i] = pn;
                    q_c[i] = qn;
                }
                *out = (pm, dm, dqs);
            });
        let mut pm = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut dqs = 0.0_f64;
        for &(lpm, ldm, ldqs) in &part[..n_slabs] {
            pm = pm.max(lpm);
            dm = dm.max(ldm);
            dqs += ldqs;
        }
        (pm, dm, dqs)
    };
    let dk = (k_next - k).abs();
    Ok((dk, dphi_max / phi_max.max(1.0e-30), dq_sq.sqrt()))
}

/// Allocating variant of `normalize_outer_step_inplace` returning `(phi_next, q_next, dk, dphi, dq)`.
pub(super) fn normalize_outer_step(
    phi: &[f64],
    q: &[f64],
    phi_t: &[f64],
    q_t: &[f64],
    k: f64,
    k_next: f64,
) -> Result<OuterStateTuple, NeutronicsError> {
    let qt_norm = par_dot(q_t, q_t).sqrt();
    if qt_norm <= 1.0e-30 || !qt_norm.is_finite() {
        return Err(NeutronicsError::NonConverged(
            "fission source norm collapsed in nodal iteration".to_string(),
        ));
    }
    let phi_next: Vec<f64> = phi_t.iter().map(|&v| v / qt_norm).collect();
    let q_next: Vec<f64> = q_t.iter().map(|&v| v / qt_norm).collect();
    let dk = (k_next - k).abs();
    let phi_max = phi_next
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let dphi = phi_next
        .iter()
        .zip(phi)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / phi_max;
    let dq = q_next
        .iter()
        .zip(q)
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    Ok((phi_next, q_next, dk, dphi, dq))
}

/// Computes the normalized eigenvalue residual `||M Phi - (1/k) F Phi||_2 / ||F Phi||_2`
/// (or its discrete transpose when `adjoint = true`).
pub(super) fn eigen_residual(
    op: &NodalOperator,
    adjoint: bool,
    keff: f64,
    phi: &[f64],
) -> Result<f64, NeutronicsError> {
    let m_phi = if adjoint {
        op.apply_m_transpose(phi)?
    } else {
        op.apply_m(phi)?
    };
    let f_phi = if adjoint {
        op.apply_f_transpose(phi)?
    } else {
        op.apply_f(phi)?
    };
    let f_norm = dot(&f_phi, &f_phi).sqrt();
    if f_norm <= 1.0e-30 {
        return Err(NeutronicsError::NonConverged(
            "nodal fission source vanished".to_string(),
        ));
    }
    let inv_k = 1.0 / keff;
    let res_sq: f64 = m_phi
        .iter()
        .zip(&f_phi)
        .map(|(mi, fi)| (mi - inv_k * fi).powi(2))
        .sum();
    Ok(res_sq.sqrt() / f_norm)
}

/// Canonicalizes eigenvector sign and packages the converged fields into [`NodalEigenSolution`].
pub(super) fn finalize_nodal_solution(
    nem_op: &NodalOperator,
    phi: &mut [f64],
    q: &mut [f64],
    stats: (f64, usize, usize, f64, f64),
) -> NodalEigenSolution {
    let (keff, outer_iters, nodal_updates, max_d_hat_residual, residual) = stats;
    canonicalize_sign(nem_op, phi, q);
    NodalEigenSolution {
        keff,
        flux: FluxVec(phi.to_vec()),
        outer_iters,
        nodal_updates,
        max_d_hat_residual,
        residual,
        nem_operator: nem_op.clone(),
    }
}

/// Flips `(phi, q)` together if the largest-magnitude physical scalar flux `phi_0` is negative.
pub(super) fn canonicalize_sign(op: &NodalOperator, phi: &mut [f64], q: &mut [f64]) {
    let mut best_abs = 0.0_f64;
    let mut best_val = 1.0_f64;
    for g in 0..op.n_groups {
        for i in 0..op.n_cells {
            let s = op.scalar_flux_at(phi, g, i);
            if s.abs() > best_abs {
                best_abs = s.abs();
                best_val = s;
            }
        }
    }
    if best_val < 0.0 {
        for v in phi.iter_mut() {
            *v = -*v;
        }
        for v in q.iter_mut() {
            *v = -*v;
        }
    }
}
