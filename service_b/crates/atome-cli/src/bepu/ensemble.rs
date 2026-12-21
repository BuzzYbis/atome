// SPDX-License-Identifier: MIT

//! Uncertainty ensembles (`docs/BEPU_DESIGN.md`): `atome-cli uq-ensemble`.
//!
//! The engine (seeded sampling `C19`, correlated covariance factors, Wilks bounds `C20`, Brent
//! searches) is `atome-uq`. This module holds the physics of the synthetic ECCO-33 core and the
//! replica backends:
//! - **the problem**: a `Hex1` ECCO-33 core with a six-assembly control bank. Sampled multipliers
//!   scale region cross sections; the bank's rodded planes mix the base cross sections with an
//!   absorber by their rodded fraction;
//! - **the point backends** ([`PointBackend`]): independent CPU solves in parallel, or one GPU
//!   device session solving the replicas in turn (Phase 1), or the warp-batched device engine
//!   (Phase 2);
//! - **three modes**: fixed configuration (`k`, power peaking), operational critical search (each
//!   replica trims its bank to `k = 1`, all replicas advancing one Brent step per batched round)
//!   and a parametric sweep (an S-curve of the bank solved as one batch).
//!
//! The cross sections are the synthetic ECCO-33 tables until the `JEFF-3.3` covariances exist.

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use atome_data::{FluxVec, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords,
};
use atome_neutronics::{
    BatchMember, CmfdConfig, CmfdEigenSolution, EigenConfig, EigenSolverKind,
    FvmNeutronicsSolver, HostBatchedBackend, MultiGroupOperator, NeutronicsOperator,
    PrecondKind, TransportMode, solve_eigenvalue_cmfd_resident_batched,
};
use atome_uq::{
    BatchSolver, BrentSearch, CovarianceFactor, Design, EnsembleRun, Parameter, Scheme,
    UqError, run_ensemble,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::backend::ComputeBackend;
use crate::benchmarks::nem_cmfd::{
    Ecco33RegionData, build_ecco33_region_data, build_hexz_core_regions,
    pack_ecco33_from_table,
};
use crate::precision::{SimPrecision, parse_precision_flag};

// - constants section                                                                - //

/// Rods-out `k` of the unperturbed core in the control modes (the fuel production is scaled to
/// it): the bank then holds down some 7,400 pcm of excess.
const K_OUT: f64 = 1.08;
/// Brent tolerance on rod insertion fraction.
const SEARCH_TOL_X: f64 = 1.0e-7;
/// Brent tolerance on `k_eff - 1.0`.
const SEARCH_TOL_K: f64 = 1.0e-7;
/// Brent evaluation budget per replica.
const SEARCH_MAX_EVALS: usize = 60;

// - enumerations section                                                             - //

/// Which cross section of a region a sampled multiplier scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UqKind {
    /// `nu Sigma_f` (fission production).
    Production,
    /// `Sigma_a`, with `Sigma_t` shifted by the same amount (scattering unchanged).
    Absorption,
}

// - structures section                                                               - //

/// One uncertain parameter: a relative standard deviation on one cross section of one region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UqParam {
    pub(crate) region: usize,
    pub(crate) kind: UqKind,
    pub(crate) rel_std: f64,
}

impl UqParam {
    // functions

    fn label(&self) -> String {
        let kind = match self.kind {
            UqKind::Production => "nusf",
            UqKind::Absorption => "sa",
        };
        let region = match self.region {
            0 => "fuel",
            1 => "blanket",
            2 => "reflector",
            _ => "region",
        };
        format!("{region}_{kind}")
    }
}

// - enumerations section                                                             - //

/// What an ensemble computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UqMode {
    /// Fixed configuration (rods out): `k`, power peaking.
    Fixed,
    /// Operational critical search: each replica trims its bank to `k = 1`.
    Critical,
    /// Parametric sweep of the bank insertion (an S-curve), `points` deterministic replicas.
    Sweep {
        /// Insertion points from `0` (out) to `1` (in).
        points: usize,
    },
}

// - structures section                                                               - //

/// An ensemble on the ECCO-33 `Hex1` core of `rings` hexagon rings and `nz` planes.
#[derive(Clone, Debug)]
pub(crate) struct UqEnsembleConfig {
    pub(crate) n_replicas: usize,
    pub(crate) seed: u64,
    pub(crate) rings: usize,
    pub(crate) nz: usize,
    pub(crate) params: Vec<UqParam>,
    pub(crate) scheme: Scheme,
    pub(crate) mode: UqMode,
    pub(crate) covariance: Option<CovarianceFactor>,
}

impl UqEnsembleConfig {
    // constructors

    /// The default 59-replica (first-order Wilks) fixed-configuration ensemble on the 546-cell
    /// ECCO-33 core, with synthetic uncertainties on the fuel, blanket and reflector cross sections.
    pub(crate) fn default_ecco33() -> Self {
        let p = |region, kind, rel_std| UqParam {
            region,
            kind,
            rel_std,
        };
        Self {
            n_replicas: 59,
            seed: 0x5EED_0812,
            rings: 5,
            nz: 6,
            params: vec![
                p(0, UqKind::Production, 0.015),
                p(0, UqKind::Absorption, 0.02),
                p(1, UqKind::Production, 0.03),
                p(1, UqKind::Absorption, 0.03),
                p(2, UqKind::Absorption, 0.05),
            ],
            scheme: Scheme::Random,
            mode: UqMode::Fixed,
            covariance: None,
        }
    }

    /// The sampling design of the uncertain parameters.
    pub(crate) fn design(&self) -> Design {
        let params = self
            .params
            .iter()
            .map(|p| Parameter::new(&p.label(), p.rel_std))
            .collect();
        let d = Design::new(self.seed, self.n_replicas, params, self.scheme);
        match &self.covariance {
            Some(f) => d.with_correlation(f.clone()),
            None => d,
        }
    }

    fn normalized(&self) -> bool {
        self.mode != UqMode::Fixed
    }
}

// - functions section                                                                - //

/// ECCO-33 region tables with replica multipliers applied.
fn perturbed_tables(
    base: &[Ecco33RegionData],
    params: &[UqParam],
    mult: &[f64],
) -> Vec<Ecco33RegionData> {
    let mut t = base.to_vec();
    for (param, &m) in params.iter().zip(mult) {
        let Some((st, sa, nsf, _, _)) = t.get_mut(param.region) else {
            continue;
        };
        match param.kind {
            UqKind::Production => nsf.iter_mut().for_each(|v| *v *= m),
            UqKind::Absorption => {
                for (t_g, a_g) in st.iter_mut().zip(sa.iter_mut()) {
                    let d = *a_g * (m - 1.0);
                    *a_g += d;
                    *t_g += d;
                }
            }
        }
    }
    t
}

/// The bank absorber (a synthetic `B4C`, absorption rising towards low energies) over `base`.
fn absorber(base: &Ecco33RegionData) -> Ecco33RegionData {
    let (st, sa, nsf, chi, s0) = base;
    let n = st.len().max(2);
    let delta: Vec<f64> = (0..st.len())
        .map(|g| {
            let x = usize_to_f64(g) / usize_to_f64(n - 1);
            0.01 + 0.04 * x * x
        })
        .collect();
    (
        st.iter().zip(&delta).map(|(a, d)| a + d).collect(),
        sa.iter().zip(&delta).map(|(a, d)| a + d).collect(),
        vec![0.0; nsf.len()],
        chi.clone(),
        s0.clone(),
    )
}

/// `(1 - x) a + x b` (spectrum and scattering of `a`).
fn mix(a: &Ecco33RegionData, b: &Ecco33RegionData, x: f64) -> Ecco33RegionData {
    let lerp = |u: &[f64], v: &[f64]| -> Vec<f64> {
        u.iter()
            .zip(v)
            .map(|(p, q)| (1.0 - x) * p + x * q)
            .collect()
    };
    (
        lerp(&a.0, &b.0),
        lerp(&a.1, &b.1),
        lerp(&a.2, &b.2),
        a.3.clone(),
        a.4.clone(),
    )
}

/// Rodded fraction of active plane `j` (`0` at the bottom of the `n` fissile planes) for a bank
/// inserted from the top of the fissile height by the fraction `insertion` of it.
fn rodded_fraction(insertion: f64, j: usize, n: usize) -> f64 {
    let depth = insertion.clamp(0.0, 1.0) * usize_to_f64(n);
    (depth - usize_to_f64(n - 1 - j)).clamp(0.0, 1.0)
}

// - structures section                                                               - //

/// The ensemble's shared problem: mesh, regions, unperturbed ECCO-33 tables and control bank.
pub(crate) struct UqProblem {
    mesh: HexZMesh,
    regions: Vec<usize>,
    base: Vec<Ecco33RegionData>,
    params: Vec<UqParam>,
    /// Bank cells `(cell, active plane, active planes of its column)`: the fissile planes of the
    /// bank assemblies (the rods travel over the fissile height).
    control: Vec<(usize, usize, usize)>,
    /// Scale of every `nu Sigma_f` (`1` in the fixed mode, `K_OUT / k` in the control modes).
    fuel_scale: f64,
}

/// One replica state to solve: multipliers, bank insertion and optional warm start.
pub(crate) struct PointJob<'a> {
    pub(crate) mult: &'a [f64],
    pub(crate) insertion: f64,
    pub(crate) guess: Option<(&'a FluxVec, f64)>,
}

/// A solved replica state.
#[derive(Clone, Debug)]
pub(crate) struct PointState {
    pub(crate) k: f64,
    pub(crate) flux: FluxVec,
    pub(crate) cycles: usize,
    pub(crate) peak: f64,
}

// - traits section                                                                   - //

/// A core whose replica states the point backends solve: the shared mesh, the cross sections
/// and operator of one set of multipliers and bank insertion, and the power peaking of a
/// solution. The synthetic ECCO-33 core ([`UqProblem`]) and the Superphénix core of the M8c
/// showcases implement it.
pub(crate) trait PointProblem: Sync {
    // required functions

    /// The mesh shared by every replica.
    fn mesh(&self) -> &dyn GeometryEngine;
    /// Number of sampled multipliers.
    fn n_params(&self) -> usize;
    /// Cross sections and assembled operator of one replica state.
    ///
    /// # Errors
    /// Returns an error if the cross sections or the operator cannot be built.
    fn assemble(
        &self,
        mult: &[f64],
        insertion: f64,
    ) -> Result<(MacroXsField, MultiGroupOperator), String>;
    /// Power peaking of a solved state.
    ///
    /// # Errors
    /// Returns an error if the fission rates cannot be evaluated.
    fn peaking(&self, op: &MultiGroupOperator, flux: &FluxVec) -> Result<f64, String>;
    /// Eigen configuration of the replica solves.
    fn eigen_config(&self) -> EigenConfig;
    /// CMFD configuration of the replica solves.
    fn cmfd_config(&self) -> CmfdConfig {
        CmfdConfig::default()
    }
    /// Device bytes of one batched lane (the memory plan of `gpu-batched`).
    #[cfg(feature = "cuda")]
    fn lane_bytes(&self) -> f64;
    /// Host bytes of one replica state held at once (cross sections and operator), `0` when
    /// negligible: the batched and parallel passes keep at most half the host memory in flight.
    fn host_lane_bytes(&self) -> f64 {
        0.0
    }
}

// - functions section                                                                - //

/// Replica states of `problem` that fit at once in half the host memory (at least one).
fn host_lane_cap(problem: &dyn PointProblem) -> usize {
    let per = problem.host_lane_bytes();
    if per <= 0.0 {
        return usize::MAX;
    }
    let ram = crate::detect_host_hardware().ram_gib * 1_073_741_824.0;
    if ram <= 0.0 {
        return usize::MAX;
    }
    atome_kernel::cast::f64_to_usize_trunc(0.5 * ram / per)
        .unwrap_or(1)
        .max(1)
}

/// CPU solve of one replica state of `problem` (`1G-odCMFD`, cold or warm).
///
/// # Errors
/// Returns an error if the assembly or the eigen solve fails.
pub(crate) fn solve_point_cpu(
    problem: &dyn PointProblem,
    mult: &[f64],
    insertion: f64,
    guess: Option<(&FluxVec, f64)>,
    prec: &SimPrecision,
) -> Result<PointState, String> {
    let (xs, op) = problem.assemble(mult, insertion)?;
    let sol = atome_neutronics::solve_eigenvalue_cmfd(
        problem.mesh(),
        &xs,
        &op,
        &problem.eigen_config(),
        &problem.cmfd_config(),
        &prec.eigen_tol,
        guess,
    )
    .map_err(|e| format!("replica solve: {e:?}"))?;
    let peak = problem.peaking(&op, &sol.solution.flux)?;
    Ok(PointState {
        k: sol.solution.keff,
        flux: sol.solution.flux,
        cycles: sol.cmfd_cycles,
        peak,
    })
}

// - structures section                                                               - //

impl UqProblem {
    // constructors

    pub(crate) fn new(
        cfg: &UqEnsembleConfig,
        prec: &SimPrecision,
    ) -> Result<Self, String> {
        let coords = hex_ring_coords(cfg.rings);
        let ring_max = u32::try_from(cfg.rings).map_err(|e| format!("rings: {e}"))?;
        let core_ring = ring_max.saturating_sub(2);
        let regions = build_hexz_core_regions(
            &coords,
            cfg.nz,
            core_ring,
            ring_max.saturating_sub(1),
        );
        let base_mesh = Hex2dMesh::new(
            &coords,
            &regions[..coords.len()],
            21.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Vacuum,
        )
        .map_err(|e| format!("mesh: {e:?}"))?;
        let z_edges: Vec<f64> = (0..=cfg.nz)
            .map(|i| 160.0 * usize_to_f64(i) / usize_to_f64(cfg.nz))
            .collect();
        let mesh = HexZMesh::new(
            base_mesh,
            z_edges,
            Some(regions.clone()),
            BoundaryCond::Vacuum,
        )
        .map_err(|e| format!("mesh: {e:?}"))?;
        let base = (0..3)
            .map(build_ecco33_region_data)
            .collect::<Result<_, _>>()?;
        // The bank: every assembly of the ring inside the outermost fuel ring.
        let bank_ring = i32::try_from(core_ring.saturating_sub(1).max(1))
            .map_err(|e| format!("bank ring: {e}"))?;
        let n2d = coords.len();
        let mut control = Vec::new();
        for (h, c) in coords.iter().enumerate() {
            if c.q.abs().max(c.r.abs()).max((c.q + c.r).abs()) != bank_ring {
                continue;
            }
            let active: Vec<usize> = (0..cfg.nz)
                .map(|iz| iz * n2d + h)
                .filter(|&cell| regions[cell] == 0)
                .collect();
            for (j, &cell) in active.iter().enumerate() {
                control.push((cell, j, active.len()));
            }
        }
        let mut problem = Self {
            mesh,
            regions,
            base,
            params: cfg.params.clone(),
            control,
            fuel_scale: 1.0,
        };
        if cfg.normalized() {
            // `k` is the eigenvalue of `M^-1 F`: scaling every production scales it exactly.
            let ones = vec![1.0_f64; problem.params.len()];
            let k0 = problem.solve_cpu(&ones, 0.0, None, prec)?.k;
            problem.fuel_scale = K_OUT / k0;
        }
        Ok(problem)
    }

    /// CPU solve of one replica state (`1G-odCMFD`, cold or warm).
    pub(crate) fn solve_cpu(
        &self,
        mult: &[f64],
        insertion: f64,
        guess: Option<(&FluxVec, f64)>,
        prec: &SimPrecision,
    ) -> Result<PointState, String> {
        solve_point_cpu(self, mult, insertion, guess, prec)
    }

    /// First-order sensitivities `S_p = (dk / k) / dm_p` of the unperturbed core from the exact
    /// discrete adjoint `phi+` (`M^T phi+ = F^T phi+ / k`):
    /// `S_p = <phi+, (dF/dm_p - k dM/dm_p) phi> / <phi+, F phi>`, with the operator derivatives by
    /// central differences (exact for the production multipliers, on which `F` is linear).
    /// Returns `k`, the sensitivities and the relative eigen-residuals of the forward and adjoint
    /// pairs.
    pub(crate) fn adjoint_sensitivities(
        &self,
        prec: &SimPrecision,
    ) -> Result<(f64, Vec<f64>, [f64; 2]), String> {
        let ones = vec![1.0_f64; self.params.len()];
        let (xs, op) = self.assemble(&ones, 0.0)?;
        let (cfg, cmfd, tol) = (eigen_config(), CmfdConfig::default(), &prec.eigen_tol);
        let fwd = atome_neutronics::solve_eigenvalue_cmfd(
            &self.mesh, &xs, &op, &cfg, &cmfd, tol, None,
        )
        .map_err(|e| format!("forward solve: {e:?}"))?;
        let k = fwd.solution.keff;
        let phi = &fwd.solution.flux;
        let adj = atome_neutronics::solve_adjoint_cmfd(
            &self.mesh,
            &xs,
            &op,
            &cfg,
            &cmfd,
            tol,
            Some(k),
            Some((phi, k)),
        )
        .map_err(|e| format!("adjoint solve: {e:?}"))?;
        let phi_adj = &adj.solution.flux.0;
        let err = |e: atome_neutronics::NeutronicsError| format!("operator: {e:?}");
        let f_phi = op.apply_f(&phi.0).map_err(err)?;
        let m_phi = op.apply_m(&phi.0).map_err(err)?;
        let ft_adj = op.apply_f_transpose(phi_adj).map_err(err)?;
        let mt_adj = op.apply_m_transpose(phi_adj).map_err(err)?;
        let residual = |a: &[f64], b: &[f64]| {
            let num = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y / k).powi(2))
                .sum::<f64>();
            let den = b.iter().map(|y| (y / k).powi(2)).sum::<f64>();
            (num / den.max(f64::MIN_POSITIVE)).sqrt()
        };
        let residuals = [residual(&m_phi, &f_phi), residual(&mt_adj, &ft_adj)];
        let norm = dot(phi_adj, &f_phi);
        let eps = 1.0e-4;
        let mut sens = Vec::with_capacity(self.params.len());
        for p in 0..self.params.len() {
            let (mut up, mut down) = (ones.clone(), ones.clone());
            up[p] += eps;
            down[p] -= eps;
            let (_, op_up) = self.assemble(&up, 0.0)?;
            let (_, op_down) = self.assemble(&down, 0.0)?;
            let diff = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y) / (2.0 * eps))
                    .collect()
            };
            let d_f = diff(
                op_up.apply_f(&phi.0).map_err(err)?,
                op_down.apply_f(&phi.0).map_err(err)?,
            );
            let d_m = diff(
                op_up.apply_m(&phi.0).map_err(err)?,
                op_down.apply_m(&phi.0).map_err(err)?,
            );
            let num: f64 = phi_adj
                .iter()
                .zip(d_f.iter().zip(&d_m))
                .map(|(w, (df, dm))| w * (df - k * dm))
                .sum();
            sens.push(num / norm);
        }
        Ok((k, sens, residuals))
    }
}

impl PointProblem for UqProblem {
    // functions

    fn mesh(&self) -> &dyn GeometryEngine {
        &self.mesh
    }

    fn n_params(&self) -> usize {
        self.params.len()
    }

    /// Cross sections and assembled operator of one set of multipliers and bank insertion.
    fn assemble(
        &self,
        mult: &[f64],
        insertion: f64,
    ) -> Result<(MacroXsField, MultiGroupOperator), String> {
        let mut tables = perturbed_tables(&self.base, &self.params, mult);
        if (self.fuel_scale - 1.0).abs() > 0.0 {
            for t in &mut tables {
                t.2.iter_mut().for_each(|v| *v *= self.fuel_scale);
            }
        }
        let mut regions = self.regions.clone();
        for &(cell, j, n_active) in &self.control {
            let x = rodded_fraction(insertion, j, n_active);
            if x > 0.0 {
                let mixed = mix(&tables[0], &absorber(&tables[0]), x);
                regions[cell] = tables.len();
                tables.push(mixed);
            }
        }
        let xs = pack_ecco33_from_table(&regions, &tables, 2);
        let op = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_config())
            .assemble_system(&self.mesh, &xs)
            .map_err(|e| format!("assemble: {e:?}"))?;
        Ok((xs, op))
    }

    /// Fission-density peaking factor: largest cell density over the volume-weighted mean of the
    /// fissile cells.
    fn peaking(&self, op: &MultiGroupOperator, flux: &FluxVec) -> Result<f64, String> {
        let rate = op
            .cell_fission_source_rate(&flux.0)
            .map_err(|e| format!("fission rate: {e:?}"))?;
        let vol = self.mesh.cell_volumes();
        let (mut num, mut den, mut peak) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (r, v) in rate.iter().zip(vol) {
            if *r > 0.0 {
                num += r * v;
                den += v;
                peak = peak.max(*r);
            }
        }
        Ok(if num > 0.0 { peak / (num / den) } else { 0.0 })
    }

    fn eigen_config(&self) -> EigenConfig {
        eigen_config()
    }

    /// Device bytes of one batched lane of `problem`: the resident and sweep vectors (about 24
    /// per unknown), the PCG workspace of a group, and every group's `2x2` BSR values (`f64`) and
    /// diagonal inverse (`f32`) on a `Hex1` stencil of at most nine blocks per row, with a 1.5
    /// margin for the restriction tables and the scatter.
    #[cfg(feature = "cuda")]
    fn lane_bytes(&self) -> f64 {
        lane_bytes_estimate(self.mesh.num_cells(), 33, 9)
    }
}

/// Default `IC(0)`-preconditioned Wielandt configuration used by `UQ` point problems.
fn eigen_config() -> EigenConfig {
    EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..EigenConfig::default()
    }
}

/// Computes the Euclidean dot product of two equal-length slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// - traits section                                                                   - //

/// Solves batches of replica states.
pub(crate) trait PointBackend {
    // required functions

    /// Largest batch one call accepts.
    fn max_batch(&self) -> usize;
    /// Solves every job, in order.
    fn solve_many(
        &mut self,
        problem: &dyn PointProblem,
        prec: &SimPrecision,
        jobs: &[PointJob<'_>],
    ) -> Result<Vec<PointState>, String>;
    /// Lanes of the last batched call (`0` for the independent backends).
    fn last_lanes(&self) -> usize {
        0
    }
}

// - structures section                                                               - //

/// Independent CPU solves, in parallel or one by one (identical results).
pub(crate) struct CpuPoints {
    pub(crate) parallel: bool,
}

impl PointBackend for CpuPoints {
    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_many(
        &mut self,
        problem: &dyn PointProblem,
        prec: &SimPrecision,
        jobs: &[PointJob<'_>],
    ) -> Result<Vec<PointState>, String> {
        let one = |j: &PointJob<'_>| {
            solve_point_cpu(problem, j.mult, j.insertion, j.guess, prec)
        };
        if self.parallel {
            let mut out = Vec::with_capacity(jobs.len());
            for chunk in jobs.chunks(host_lane_cap(problem)) {
                out.extend(chunk.par_iter().map(one).collect::<Result<Vec<_>, _>>()?);
            }
            Ok(out)
        } else {
            jobs.iter().map(one).collect()
        }
    }
}

/// Phase 1 on the GPU: one device session solving the replica states in turn (resident
/// `1G-odCMFD`; the session cache keeps the shared pattern, each replica uploads its values).
#[cfg(feature = "cuda")]
pub(crate) struct GpuPoints<'b> {
    pub(crate) backend: &'b mut ComputeBackend,
}

#[cfg(feature = "cuda")]
impl PointBackend for GpuPoints<'_> {
    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_many(
        &mut self,
        problem: &dyn PointProblem,
        prec: &SimPrecision,
        jobs: &[PointJob<'_>],
    ) -> Result<Vec<PointState>, String> {
        jobs.iter()
            .map(|j| {
                let (xs, op) = problem.assemble(j.mult, j.insertion)?;
                let sol = self.backend.solve_eigen_cmfd(
                    problem.mesh(),
                    &xs,
                    &op,
                    &problem.eigen_config(),
                    &problem.cmfd_config(),
                    &prec.eigen_tol,
                    j.guess,
                )?;
                let peak = problem.peaking(&op, &sol.solution.flux)?;
                Ok(PointState {
                    k: sol.solution.keff,
                    flux: sol.solution.flux,
                    cycles: sol.cmfd_cycles,
                    peak,
                })
            })
            .collect()
    }
}

// - functions section                                                                - //

/// Solves `jobs` in batches of at most `lanes` through the lockstep batched resident driver:
/// every batch's operators are assembled in parallel on the CPU, then `solve_chunk` runs them.
fn solve_jobs_batched<F>(
    problem: &dyn PointProblem,
    jobs: &[PointJob<'_>],
    lanes: usize,
    mut solve_chunk: F,
) -> Result<Vec<PointState>, String>
where
    F: for<'m> FnMut(
        &[BatchMember<'m>],
    ) -> Result<
        Vec<Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>>,
        atome_neutronics::NeutronicsError,
    >,
{
    let mut out = Vec::with_capacity(jobs.len());
    for chunk in jobs.chunks(lanes.max(1)) {
        let assembled = chunk
            .par_iter()
            .map(|j| problem.assemble(j.mult, j.insertion))
            .collect::<Result<Vec<_>, _>>()?;
        let members: Vec<BatchMember<'_>> = chunk
            .iter()
            .zip(&assembled)
            .map(|(j, (xs, op))| BatchMember {
                xs,
                op,
                guess: j.guess,
            })
            .collect();
        let sols = solve_chunk(&members).map_err(|e| format!("batched solve: {e:?}"))?;
        for (sol, (_, op)) in sols.into_iter().zip(&assembled) {
            let sol = sol.map_err(|e| format!("batched lane: {e:?}"))?;
            let peak = problem.peaking(op, &sol.solution.flux)?;
            out.push(PointState {
                k: sol.solution.keff,
                flux: sol.solution.flux,
                cycles: sol.cmfd_cycles,
                peak,
            });
        }
    }
    Ok(out)
}

// - structures section                                                               - //

/// M8c Phase 2 on the CPU: the lockstep batched driver over host lanes (the reference of the
/// device batched engine; every lane equals its independent CPU solve bit for bit).
pub(crate) struct CpuBatchedPoints {
    pub(crate) lanes: usize,
    pub(crate) last_lanes: usize,
}

impl PointBackend for CpuBatchedPoints {
    fn max_batch(&self) -> usize {
        self.lanes.max(1)
    }

    fn solve_many(
        &mut self,
        problem: &dyn PointProblem,
        prec: &SimPrecision,
        jobs: &[PointJob<'_>],
    ) -> Result<Vec<PointState>, String> {
        let lanes = self.lanes.max(1).min(host_lane_cap(problem));
        self.last_lanes = lanes.min(jobs.len());
        solve_jobs_batched(problem, jobs, lanes, |members| {
            solve_eigenvalue_cmfd_resident_batched(
                problem.mesh(),
                members,
                &problem.eigen_config(),
                &problem.cmfd_config(),
                &prec.eigen_tol,
                |o, t| Ok(HostBatchedBackend::new(o, t)),
            )
        })
    }

    fn last_lanes(&self) -> usize {
        self.last_lanes
    }
}

/// M8c Phase 2 on the GPU: the lockstep batched driver over device lanes, the within-group PCG
/// of all lanes batched (`GpuBatchedResidentCmfd`).
#[cfg(feature = "cuda")]
pub(crate) struct GpuBatchedPoints<'c> {
    pub(crate) ctx: &'c crate::backend::CudaBackendCtx,
    pub(crate) lanes: usize,
    pub(crate) last_lanes: usize,
    /// Largest device memory in use seen at the end of a batch, lanes allocated `[bytes]`.
    pub(crate) peak_used_bytes: usize,
}

// - functions section                                                                - //

/// Device bytes of one batched lane on `n_cells` cells, `n_groups` groups and at most
/// `blocks_per_row` `2x2` BSR blocks per row: 5 resident + 2 sweep flux vectors (`7 * 2 * nc * ng`),
/// `d_phi0_cell`, `DevTables` (reusing `prod` for `f_prod` in forward mode), single-group PCG
/// workspace, and every group's BSR (or compact `SP3` when `ATOME_GPU_COMPACT_SP3 != "0"`) values
/// (`f64`) and diagonal inverse (`f32`), with an `8 %` margin for restriction/scatter/batch
/// pointer tables.
#[cfg(feature = "cuda")]
pub(crate) fn lane_bytes_estimate(
    n_cells: usize,
    n_groups: usize,
    blocks_per_row: usize,
) -> f64 {
    let (nc, ng) = (usize_to_f64(n_cells), usize_to_f64(n_groups));
    let dof = 2.0 * nc * ng;
    let vectors = 7.0 * 8.0 * dof + 8.0 * nc * ng;
    let tables = 5.0 * 8.0 * nc * ng + 2.0 * 8.0 * nc;
    let pcg = 8.0 * 6.0 * 2.0 * nc;
    let compact =
        std::env::var("ATOME_GPU_COMPACT_SP3").map_or(true, |v| v.trim() != "0");
    let mat_per_group = if compact {
        let off_blocks = usize_to_f64(blocks_per_row.saturating_sub(1));
        nc * 32.0 + off_blocks * nc * 16.0
    } else {
        usize_to_f64(blocks_per_row) * nc * 32.0
    };
    let bsr = ng * (mat_per_group + nc * 16.0);
    1.08 * (vectors + tables + pcg + bsr)
}

// - structures section                                                               - //

#[cfg(feature = "cuda")]
impl PointBackend for GpuBatchedPoints<'_> {
    // functions

    fn max_batch(&self) -> usize {
        self.lanes.max(1)
    }

    fn solve_many(
        &mut self,
        problem: &dyn PointProblem,
        prec: &SimPrecision,
        jobs: &[PointJob<'_>],
    ) -> Result<Vec<PointState>, String> {
        let (rt, lib) = (&self.ctx.rt, &self.ctx.lib);
        // The memory plan (M8c): as many lanes as fit in 80 % of the free device memory.
        let (free, _) = rt
            .context()
            .mem_get_info()
            .map_err(|e| format!("device memory query: {e:?}"))?;
        let fit = atome_kernel::cast::f64_to_usize_trunc(
            0.8 * atome_kernel::cast::u64_to_f64(u64::try_from(free).unwrap_or(u64::MAX))
                / problem.lane_bytes(),
        )
        .unwrap_or(0);
        if fit == 0 {
            return Err(format!(
                "one batched lane needs about {:.0} MiB, the device has {} MiB free",
                problem.lane_bytes() / 1_048_576.0,
                free / 1_048_576
            ));
        }
        let mut lanes = self
            .lanes
            .min(fit)
            .min(host_lane_cap(problem))
            .min(jobs.len())
            .max(1);
        let mut peak = 0_usize;
        loop {
            self.last_lanes = lanes;
            let run = solve_jobs_batched(problem, jobs, lanes, |members| {
                let mut caches: Vec<atome_cuda::GpuSp3SessionCache> = (0..members.len())
                    .map(|_| atome_cuda::GpuSp3SessionCache::new())
                    .collect();
                let mut stats =
                    vec![atome_cuda::ResidentGpuStats::default(); members.len()];
                let out = solve_eigenvalue_cmfd_resident_batched(
                    problem.mesh(),
                    members,
                    &problem.eigen_config(),
                    &problem.cmfd_config(),
                    &prec.eigen_tol,
                    |o, t| {
                        atome_cuda::GpuBatchedResidentCmfd::new(
                            rt,
                            lib,
                            &mut caches,
                            &mut stats,
                            o,
                            t,
                        )
                        .map_err(Into::into)
                    },
                );
                // The lane sessions are still allocated here: sample the device memory in use.
                if let Ok((free, total)) = rt.context().mem_get_info() {
                    peak = peak.max(total.saturating_sub(free));
                }
                out
            });
            match run {
                // The plan is an estimate: when the device runs out of memory, halve the lanes.
                Err(e) if lanes > 1 && e.contains("OUT_OF_MEMORY") => {
                    eprintln!(
                        "[gpu-batched] {lanes} lanes ran out of device memory; retrying with {}",
                        lanes / 2
                    );
                    lanes /= 2;
                }
                other => {
                    self.peak_used_bytes = self.peak_used_bytes.max(peak);
                    return other;
                }
            }
        }
    }

    fn last_lanes(&self) -> usize {
        self.last_lanes
    }
}

/// The ensemble's [`BatchSolver`]: one mode on one point backend.
pub(crate) struct ModeSolver<'p, 'b> {
    pub(crate) problem: &'p dyn PointProblem,
    pub(crate) prec: &'p SimPrecision,
    pub(crate) points: &'b mut dyn PointBackend,
    pub(crate) mode: UqMode,
}

// - functions section                                                                - //

/// Wraps a formatted solver error string into `UqError::Solver`.
fn uq_err(e: String) -> UqError {
    UqError::Solver(e)
}

// - structures section                                                               - //

impl ModeSolver<'_, '_> {
    // functions

    /// One lockstep Brent search per replica: every round solves the pending replicas' next
    /// points as one batch (warm-started from their previous point), then the roots once more.
    fn critical(&mut self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UqError> {
        let n = inputs.len();
        let mut searches = (0..n)
            .map(|_| {
                BrentSearch::new(0.0, 1.0, SEARCH_TOL_X, SEARCH_TOL_K, SEARCH_MAX_EVALS)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut last: Vec<Option<PointState>> = vec![None; n];
        let mut cycles = vec![0_usize; n];
        loop {
            let pending: Vec<usize> =
                (0..n).filter(|&i| !searches[i].is_done()).collect();
            if pending.is_empty() {
                break;
            }
            let states = {
                let jobs: Vec<PointJob<'_>> = pending
                    .iter()
                    .map(|&i| PointJob {
                        mult: &inputs[i],
                        insertion: searches[i].next_point().unwrap_or(0.0),
                        guess: last[i].as_ref().map(|s| (&s.flux, s.k)),
                    })
                    .collect();
                self.points
                    .solve_many(self.problem, self.prec, &jobs)
                    .map_err(uq_err)?
            };
            for (&i, st) in pending.iter().zip(states) {
                cycles[i] += st.cycles;
                searches[i].observe(st.k - 1.0)?;
                last[i] = Some(st);
            }
        }
        let roots: Vec<f64> = searches
            .iter()
            .map(|s| s.result().map_or(f64::NAN, |r| r.position))
            .collect();
        let finals = {
            let jobs: Vec<PointJob<'_>> = (0..n)
                .map(|i| PointJob {
                    mult: &inputs[i],
                    insertion: roots[i],
                    guess: last[i].as_ref().map(|s| (&s.flux, s.k)),
                })
                .collect();
            self.points
                .solve_many(self.problem, self.prec, &jobs)
                .map_err(uq_err)?
        };
        Ok(finals
            .into_iter()
            .enumerate()
            .map(|(i, st)| {
                let evals = searches[i].result().map_or(0, |r| r.evaluations) + 1;
                vec![
                    roots[i],
                    st.k,
                    st.peak,
                    usize_to_f64(evals),
                    usize_to_f64(cycles[i] + st.cycles),
                ]
            })
            .collect())
    }
}

impl BatchSolver for ModeSolver<'_, '_> {
    // functions

    fn output_names(&self) -> Vec<String> {
        let names: &[&str] = match self.mode {
            UqMode::Fixed => &["k_eff", "peak_power", "cmfd_cycles"],
            UqMode::Critical => &[
                "rod_insertion",
                "k_eff",
                "peak_power",
                "solves",
                "cmfd_cycles",
            ],
            UqMode::Sweep { .. } => &["k_eff", "rho_pcm", "peak_power", "cmfd_cycles"],
        };
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    fn max_batch(&self) -> usize {
        self.points.max_batch()
    }

    fn solve_batch(
        &mut self,
        _first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError> {
        match self.mode {
            UqMode::Fixed => {
                let jobs: Vec<PointJob<'_>> = inputs
                    .iter()
                    .map(|m| PointJob {
                        mult: m,
                        insertion: 0.0,
                        guess: None,
                    })
                    .collect();
                let states = self
                    .points
                    .solve_many(self.problem, self.prec, &jobs)
                    .map_err(uq_err)?;
                Ok(states
                    .into_iter()
                    .map(|s| vec![s.k, s.peak, usize_to_f64(s.cycles)])
                    .collect())
            }
            UqMode::Critical => self.critical(inputs),
            UqMode::Sweep { .. } => {
                let ones = vec![1.0_f64; self.problem.n_params()];
                let jobs: Vec<PointJob<'_>> = inputs
                    .iter()
                    .map(|x| PointJob {
                        mult: &ones,
                        insertion: x.first().copied().unwrap_or(0.0),
                        guess: None,
                    })
                    .collect();
                let states = self
                    .points
                    .solve_many(self.problem, self.prec, &jobs)
                    .map_err(uq_err)?;
                Ok(states
                    .into_iter()
                    .map(|s| {
                        vec![
                            s.k,
                            (1.0 - 1.0 / s.k) * 1.0e5,
                            s.peak,
                            usize_to_f64(s.cycles),
                        ]
                    })
                    .collect())
            }
        }
    }
}

/// Nonlinear ensemble against its adjoint linearization on the same samples.
#[derive(Clone, Debug)]
pub(crate) struct UqLinearCheck {
    /// Unperturbed `k`.
    pub(crate) k0: f64,
    /// Adjoint sensitivities `S_p`.
    pub(crate) sensitivities: Vec<f64>,
    /// Sample variance of `dk / k` from the replica solves.
    pub(crate) var_nonlinear: f64,
    /// Sample variance of the first-order prediction `sum_p S_p (m_p - 1)`.
    pub(crate) var_linear: f64,
    /// Largest replica deviation `|dk/k_solve - dk/k_linear|` over the linear standard deviation.
    pub(crate) max_dev_over_std: f64,
    /// Relative eigen-residuals of the forward and adjoint pairs.
    pub(crate) residuals: [f64; 2],
}

// - functions section                                                                - //

/// Runs the fixed ensemble with every standard deviation scaled by `scale` and compares each
/// replica's `dk / k` with the first-order adjoint prediction (M8c: in the small-perturbation
/// limit the ensemble variance must reproduce the sandwich `S^T C S` within 1 %).
pub(crate) fn linear_cross_check(
    cfg: &UqEnsembleConfig,
    prec: &SimPrecision,
    scale: f64,
) -> Result<UqLinearCheck, String> {
    let mut small = cfg.clone();
    small.mode = UqMode::Fixed;
    for p in &mut small.params {
        p.rel_std *= scale;
    }
    if let Some(f) = &small.covariance {
        let c: Vec<f64> = f.covariance().iter().map(|v| v * scale * scale).collect();
        small.covariance = Some(
            CovarianceFactor::from_relative_covariance(f.names(), &c)
                .map_err(|e| e.to_string())?,
        );
    }
    let problem = UqProblem::new(&small, prec)?;
    let (k0, sens, residuals) = problem.adjoint_sensitivities(prec)?;
    let mult = small.design().multipliers().map_err(|e| e.to_string())?;
    let mut cpu = CpuPoints { parallel: true };
    let jobs: Vec<PointJob<'_>> = mult
        .iter()
        .map(|m| PointJob {
            mult: m,
            insertion: 0.0,
            guess: None,
        })
        .collect();
    let states = cpu.solve_many(&problem, prec, &jobs)?;
    let nonlinear: Vec<f64> = states.iter().map(|s| s.k / k0 - 1.0).collect();
    let linear: Vec<f64> = mult
        .iter()
        .map(|m| sens.iter().zip(m).map(|(s, x)| s * (x - 1.0)).sum::<f64>())
        .collect();
    let var = |v: &[f64]| {
        let n = usize_to_f64(v.len());
        let mean = v.iter().sum::<f64>() / n;
        v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    };
    let (var_nonlinear, var_linear) = (var(&nonlinear), var(&linear));
    let max_dev = nonlinear
        .iter()
        .zip(&linear)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    Ok(UqLinearCheck {
        k0,
        sensitivities: sens,
        var_nonlinear,
        var_linear,
        max_dev_over_std: max_dev / var_linear.sqrt().max(f64::MIN_POSITIVE),
        residuals,
    })
}

/// The replica inputs of `cfg`: sampled multipliers, or the sweep's insertion points.
pub(crate) fn ensemble_inputs(
    cfg: &UqEnsembleConfig,
) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    match cfg.mode {
        UqMode::Sweep { points } => {
            let n = points.max(2);
            Ok((
                vec!["rod_insertion".to_owned()],
                (0..n)
                    .map(|i| vec![usize_to_f64(i) / usize_to_f64(n - 1)])
                    .collect(),
            ))
        }
        UqMode::Fixed | UqMode::Critical => {
            let d = cfg.design();
            Ok((d.names(), d.multipliers().map_err(|e| e.to_string())?))
        }
    }
}

/// Runs the ensemble of `cfg` on `points`.
pub(crate) fn run_uq_ensemble(
    cfg: &UqEnsembleConfig,
    prec: &SimPrecision,
    points: &mut dyn PointBackend,
) -> Result<EnsembleRun, String> {
    let problem = UqProblem::new(cfg, prec)?;
    let (names, inputs) = ensemble_inputs(cfg)?;
    let mut solver = ModeSolver {
        problem: &problem,
        prec,
        points,
        mode: cfg.mode,
    };
    run_ensemble(&names, inputs, &mut solver).map_err(|e| e.to_string())
}

/// Writes `uq_replicas.csv`, `uq_summary.csv`, optional `uq_covariance_factor.csv`, and sweep S-curve SVG.
fn write_outputs(
    out_dir: &Path,
    cfg: &UqEnsembleConfig,
    run: &EnsembleRun,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let w = |name: &str, text: String| {
        fs::write(out_dir.join(name), text).map_err(|e| format!("write {name}: {e}"))
    };
    w("uq_replicas.csv", run.replicas_csv(cfg.seed))?;
    w("uq_summary.csv", run.summary_csv(cfg.seed))?;
    if let Some(f) = &cfg.covariance {
        w("uq_covariance_factor.csv", f.to_csv())?;
    }
    if let (UqMode::Sweep { .. }, Some(rho)) = (cfg.mode, run.output("rho_pcm")) {
        let pts: Vec<(f64, f64)> = run
            .inputs
            .iter()
            .zip(&rho)
            .map(|(x, r)| (x.first().copied().unwrap_or(0.0), *r))
            .collect();
        write_multi_line_chart_svg(
            &out_dir.join("uq_scurve.svg"),
            "Control-bank S-curve (one batch)",
            "Bank insertion (fraction of height)",
            "Reactivity [pcm]",
            &[LineSeriesSpec {
                label: "rho(insertion)",
                color: SERIES_COLORS[0],
                points: &pts,
            }],
        )
        .map_err(|e| format!("S-curve svg: {e:?}"))?;
    }
    Ok(())
}

/// Writes `uq_linear_check.csv` comparing nonlinear ensemble variance against adjoint first-order prediction.
fn write_linear_check(
    out_dir: &Path,
    scale: f64,
    chk: &UqLinearCheck,
) -> Result<(), String> {
    use std::fmt::Write as _;
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let mut csv = String::from(
        "scale,k0,var_nonlinear,var_linear,variance_ratio,max_dev_over_std,fwd_residual,adj_residual",
    );
    for p in 0..chk.sensitivities.len() {
        let _ = write!(csv, ",sens_m{p}");
    }
    let _ = write!(
        csv,
        "\n{scale:e},{:.12},{:.6e},{:.6e},{:.8},{:.3e},{:.2e},{:.2e}",
        chk.k0,
        chk.var_nonlinear,
        chk.var_linear,
        chk.var_nonlinear / chk.var_linear,
        chk.max_dev_over_std,
        chk.residuals[0],
        chk.residuals[1]
    );
    for s in &chk.sensitivities {
        let _ = write!(csv, ",{s:.8e}");
    }
    csv.push('\n');
    fs::write(out_dir.join("uq_linear_check.csv"), csv).map_err(|e| format!("write: {e}"))
}

// - structures section                                                               - //

/// Parsed `uq-ensemble` options.
struct UqOpts {
    dir: String,
    prec: SimPrecision,
    cfg: UqEnsembleConfig,
    linear_scale: Option<f64>,
    backend: String,
    lanes: usize,
}

// - constants section                                                                - //

/// Usage string printed by `atome-cli uq-ensemble` on argument errors.
const USAGE: &str = "usage: atome-cli uq-ensemble <out_dir> [--precision fast|standard|fine|ultra|extreme] [--replicas N] [--seed S] [--sampling srs|lhs] [--covariance <csv>] [--mode fixed|critical|sweep] [--points N] [--rings R] [--nz NZ] [--backend cpu|cpu-serial|cpu-batched|gpu|gpu-batched] [--lanes 1..64] [--linear-check <scale>]";

// - functions section                                                                - //

/// Parses CLI value `v` into `T` with a flag-tagged error message.
fn parse_value<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse::<T>()
        .map_err(|_| format!("bad value '{v}' for {flag}"))
}

/// Parses `atome-cli uq-ensemble` flags and validates replica/ring/plane bounds.
fn parse_uq_args(args: &[String]) -> Result<UqOpts, String> {
    let dir = args.get(2).ok_or_else(|| USAGE.to_owned())?.clone();
    let mut o = UqOpts {
        dir,
        prec: SimPrecision::standard(),
        cfg: UqEnsembleConfig::default_ecco33(),
        linear_scale: None,
        backend: "cpu".to_owned(),
        lanes: 32,
    };
    let mut points = 21_usize;
    let mut mode = "fixed".to_owned();
    let mut i = 3_usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let takes_value = matches!(
            flag,
            "--replicas"
                | "--seed"
                | "--sampling"
                | "--covariance"
                | "--mode"
                | "--points"
                | "--rings"
                | "--nz"
                | "--backend"
                | "--lanes"
                | "--linear-check"
        );
        if takes_value {
            let v = args
                .get(i + 1)
                .ok_or_else(|| format!("{flag} needs a value"))?;
            match flag {
                "--replicas" => o.cfg.n_replicas = parse_value(flag, v)?,
                "--seed" => o.cfg.seed = parse_value(flag, v)?,
                "--sampling" => {
                    o.cfg.scheme = Scheme::parse(v).map_err(|e| e.to_string())?;
                }
                "--covariance" => {
                    let text = fs::read_to_string(v).map_err(|e| format!("{v}: {e}"))?;
                    let f =
                        CovarianceFactor::from_csv(&text).map_err(|e| e.to_string())?;
                    if f.len() != o.cfg.params.len() {
                        return Err(format!(
                            "covariance of {} parameters, the ensemble has {}",
                            f.len(),
                            o.cfg.params.len()
                        ));
                    }
                    o.cfg.covariance = Some(f);
                }
                "--mode" => v.clone_into(&mut mode),
                "--points" => points = parse_value(flag, v)?,
                "--rings" => o.cfg.rings = parse_value(flag, v)?,
                "--nz" => o.cfg.nz = parse_value(flag, v)?,
                "--backend" => v.clone_into(&mut o.backend),
                "--lanes" => {
                    o.lanes = parse_value(flag, v)?;
                    if !(1..=64).contains(&o.lanes) {
                        return Err(format!(
                            "--lanes must be in 1..=64, got {}",
                            o.lanes
                        ));
                    }
                }
                _ => {
                    let s: f64 = parse_value(flag, v)?;
                    if s <= 0.0 || !s.is_finite() {
                        return Err(format!(
                            "--linear-check needs a positive scale, got {s}"
                        ));
                    }
                    o.linear_scale = Some(s);
                }
            }
            i += 2;
            continue;
        }
        match parse_precision_flag(args, &mut i, &mut o.prec) {
            Ok(true) => {}
            Ok(false) => return Err(format!("unknown flag '{flag}'\n{USAGE}")),
            Err(msg) => return Err(msg),
        }
    }
    o.cfg.mode = match mode.as_str() {
        "fixed" => UqMode::Fixed,
        "critical" => UqMode::Critical,
        "sweep" => UqMode::Sweep { points },
        other => {
            return Err(format!("unknown mode '{other}' (fixed, critical or sweep)"));
        }
    };
    if o.cfg.n_replicas < 2 || o.cfg.rings < 3 || o.cfg.nz < 2 {
        return Err("need at least 2 replicas, 3 rings and 2 planes".to_owned());
    }
    Ok(o)
}

/// Dispatches `run_uq_ensemble` onto the selected backend (`cpu`, `cpu-serial`, `cpu-batched`, `gpu`, `gpu-batched`).
fn run_on_backend(o: &UqOpts) -> Result<EnsembleRun, String> {
    match o.backend.as_str() {
        "cpu" | "cpu-serial" => {
            let mut cpu = CpuPoints {
                parallel: o.backend == "cpu",
            };
            run_uq_ensemble(&o.cfg, &o.prec, &mut cpu)
        }
        "cpu-batched" => {
            let mut cpu = CpuBatchedPoints {
                lanes: o.lanes,
                last_lanes: 0,
            };
            run_uq_ensemble(&o.cfg, &o.prec, &mut cpu)
        }
        #[cfg(feature = "cuda")]
        "gpu" => {
            let mut backend = ComputeBackend::Cuda(crate::backend::CudaBackendCtx::init(
                0,
                &crate::gpu::bench::ptx_cache_dir_from_opt(None),
            )?);
            let mut gpu = GpuPoints {
                backend: &mut backend,
            };
            run_uq_ensemble(&o.cfg, &o.prec, &mut gpu)
        }
        #[cfg(feature = "cuda")]
        "gpu-batched" => {
            let ctx = crate::backend::CudaBackendCtx::init(
                0,
                &crate::gpu::bench::ptx_cache_dir_from_opt(None),
            )?;
            let mut gpu = GpuBatchedPoints {
                ctx: &ctx,
                lanes: o.lanes,
                last_lanes: 0,
                peak_used_bytes: 0,
            };
            run_uq_ensemble(&o.cfg, &o.prec, &mut gpu)
        }
        other => Err(format!(
            "backend '{other}' is not available in this build (cpu, cpu-serial, cpu-batched{})",
            if cfg!(feature = "cuda") {
                ", gpu, gpu-batched"
            } else {
                "; rebuild with --features cuda for gpu"
            }
        )),
    }
}

/// `atome-cli uq-ensemble <out_dir> [options]` (see [`USAGE`]).
pub(crate) fn dispatch_uq_ensemble(args: &[String]) -> ExitCode {
    let o = match parse_uq_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("uq-ensemble: {e}");
            return ExitCode::from(2);
        }
    };
    let dir = o.dir.as_str();
    if let Some(scale) = o.linear_scale {
        let chk = linear_cross_check(&o.cfg, &o.prec, scale)
            .and_then(|c| write_linear_check(Path::new(dir), scale, &c).map(|()| c));
        return match chk {
            Ok(c) => {
                println!(
                    "uq-ensemble linear check ok: k0 {:.9}, sigma x {scale:e}: variance ratio {:.6} (nonlinear / adjoint), max replica deviation {:.2e} std, residuals {:.1e}/{:.1e} -> {dir}",
                    c.k0,
                    c.var_nonlinear / c.var_linear,
                    c.max_dev_over_std,
                    c.residuals[0],
                    c.residuals[1]
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("uq-ensemble linear check error: {e}");
                ExitCode::from(1)
            }
        };
    }
    let run = run_on_backend(&o)
        .and_then(|r| write_outputs(Path::new(dir), &o.cfg, &r).map(|()| r));
    match run {
        Ok(r) => {
            let bound = |b: Option<f64>| {
                b.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"))
            };
            let head = r.summaries.first();
            println!(
                "uq-ensemble ok: mode {:?}, backend {}, sampling {}, {} replicas in {} batch(es), {}: mean {:.6} std {:.3e}, Wilks 95/95 (order {}) [{}, {}] ({:.2}s) -> {dir}",
                o.cfg.mode,
                o.backend,
                o.cfg.scheme.name(),
                r.inputs.len(),
                r.batches,
                head.map_or("-", |s| s.name.as_str()),
                head.map_or(f64::NAN, |s| s.moments.mean),
                head.map_or(f64::NAN, |s| s.moments.std),
                head.map_or(0, |s| s.wilks.order),
                bound(head.and_then(|s| s.wilks.lower)),
                bound(head.and_then(|s| s.wilks.upper)),
                r.wall_s
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("uq-ensemble error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn small(mode: UqMode) -> UqEnsembleConfig {
        UqEnsembleConfig {
            rings: 3,
            nz: 4,
            mode,
            ..UqEnsembleConfig::default_ecco33()
        }
    }

    #[test]
    fn small_perturbation_ensemble_reproduces_the_adjoint_sandwich() {
        let cfg = small(UqMode::Fixed);
        let chk = linear_cross_check(&cfg, &SimPrecision::standard(), 1.0e-3).unwrap();
        let ratio = chk.var_nonlinear / chk.var_linear;
        assert!(
            chk.residuals[0] < 1.0e-9 && chk.residuals[1] < 1.0e-9,
            "{chk:?}"
        );
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "variance ratio {ratio}: {chk:?}"
        );
        assert!(chk.max_dev_over_std < 0.01, "{chk:?}");
        assert!(
            chk.sensitivities[0] > 0.0 && chk.sensitivities[1] < 0.0,
            "{chk:?}"
        );
    }

    #[test]
    fn small_ensemble_solves_and_bounds_k() {
        let cfg = small(UqMode::Fixed);
        let prec = SimPrecision::standard();
        let run =
            run_uq_ensemble(&cfg, &prec, &mut CpuPoints { parallel: true }).unwrap();
        assert_eq!(run.outputs.len(), 59);
        let k = run.output("k_eff").unwrap();
        let s = run.summary("k_eff").unwrap();
        assert_eq!(s.wilks.order, 1);
        let k_min = k.iter().copied().fold(f64::INFINITY, f64::min);
        let k_max = k.iter().copied().fold(0.0, f64::max);
        assert_eq!(s.wilks.upper, Some(k_max));
        assert_eq!(s.wilks.lower, Some(k_min));
        assert!(s.moments.std > 0.0);
        // Fuel production drives k up, fuel absorption down.
        assert!(s.spearman[0] > 0.0, "spearman {:?}", s.spearman);
        assert!(s.spearman[1] < 0.0, "spearman {:?}", s.spearman);
        assert!(run.summary("peak_power").unwrap().moments.mean > 1.0);
        // A replica replays alone, bit for bit, and the serial loop equals the parallel one.
        let mult = cfg.design().multipliers().unwrap();
        let problem = UqProblem::new(&cfg, &prec).unwrap();
        let alone = problem.solve_cpu(&mult[17], 0.0, None, &prec).unwrap();
        assert_eq!(alone.k.to_bits(), k[17].to_bits());
        let serial =
            run_uq_ensemble(&cfg, &prec, &mut CpuPoints { parallel: false }).unwrap();
        assert_eq!(serial.outputs, run.outputs);
    }

    #[test]
    fn critical_search_trims_every_replica_to_k_one() {
        let mut cfg = small(UqMode::Critical);
        cfg.n_replicas = 12;
        let prec = SimPrecision::standard();
        let run =
            run_uq_ensemble(&cfg, &prec, &mut CpuPoints { parallel: true }).unwrap();
        let z = run.output("rod_insertion").unwrap();
        for (r, row) in run.outputs.iter().enumerate() {
            assert!(
                (row[1] - 1.0).abs() <= 2.0 * SEARCH_TOL_K,
                "replica {r}: k {}",
                row[1]
            );
            assert!(z[r] > 0.0 && z[r] < 1.0, "replica {r}: insertion {}", z[r]);
        }
        // More fuel production needs a deeper bank.
        let s = run.summary("rod_insertion").unwrap();
        assert!(s.spearman[0] > 0.5, "spearman {:?}", s.spearman);
    }

    #[test]
    fn sweep_is_a_monotone_s_curve() {
        let cfg = small(UqMode::Sweep { points: 9 });
        let prec = SimPrecision::standard();
        let run =
            run_uq_ensemble(&cfg, &prec, &mut CpuPoints { parallel: true }).unwrap();
        let rho = run.output("rho_pcm").unwrap();
        assert_eq!(rho.len(), 9);
        // The rods-out core is normalized to K_OUT.
        assert!(
            ((1.0 / (1.0 - rho[0] * 1.0e-5)) - K_OUT).abs() < 1.0e-9,
            "{rho:?}"
        );
        for w in rho.windows(2) {
            assert!(w[1] < w[0], "rho must fall with insertion: {rho:?}");
        }
        assert!(
            rho[8] < 0.0,
            "a fully inserted bank must hold the core subcritical: {rho:?}"
        );
    }

    #[test]
    fn batched_backend_reproduces_the_replica_loop() {
        let mut cfg = small(UqMode::Fixed);
        cfg.n_replicas = 9;
        let prec = SimPrecision::standard();
        let loop_run =
            run_uq_ensemble(&cfg, &prec, &mut CpuPoints { parallel: true }).unwrap();
        let batched = run_uq_ensemble(
            &cfg,
            &prec,
            &mut CpuBatchedPoints {
                lanes: 4,
                last_lanes: 0,
            },
        )
        .unwrap();
        assert_eq!(batched.batches, 3);
        // The batched lanes are the resident driver's solves bit for bit (`m8c_batched`); the CPU
        // CMFD loop rounds differently on this cell-level core, within 1e-12.
        let close = |a: &[Vec<f64>], b: &[Vec<f64>], col: usize, tol: f64| {
            a.iter()
                .zip(b)
                .all(|(x, y)| (x[col] - y[col]).abs() <= tol * x[col].abs().max(1.0))
        };
        assert!(close(&batched.outputs, &loop_run.outputs, 0, 1.0e-12));
        assert!(close(&batched.outputs, &loop_run.outputs, 1, 1.0e-10));
        // The critical search drives warm lanes through the batched driver too.
        let mut crit = small(UqMode::Critical);
        crit.n_replicas = 5;
        let a = run_uq_ensemble(&crit, &prec, &mut CpuPoints { parallel: true }).unwrap();
        let b = run_uq_ensemble(
            &crit,
            &prec,
            &mut CpuBatchedPoints {
                lanes: 5,
                last_lanes: 0,
            },
        )
        .unwrap();
        assert!(
            close(&a.outputs, &b.outputs, 0, 1.0e-6),
            "{:?} vs {:?}",
            a.outputs,
            b.outputs
        );
        assert!(close(&a.outputs, &b.outputs, 1, 2.0e-7));
    }

    #[test]
    fn rodded_fractions_fill_from_the_top() {
        assert_eq!(rodded_fraction(0.0, 3, 4).to_bits(), 0.0_f64.to_bits());
        assert_eq!(rodded_fraction(1.0, 0, 4).to_bits(), 1.0_f64.to_bits());
        assert!((rodded_fraction(0.375, 3, 4) - 1.0).abs() < 1.0e-15);
        assert!((rodded_fraction(0.375, 2, 4) - 0.5).abs() < 1.0e-15);
        assert!(rodded_fraction(0.375, 1, 4).abs() < 1.0e-15);
    }
}
