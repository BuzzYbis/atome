// SPDX-License-Identifier: MIT

//! `BEPU` showcases (`docs/BEPU_DESIGN.md` §1): `atome-cli bepu-bench`.
//!
//! The simulations run on the Superphénix 919-assembly core of the `M8b` flagship (the
//! `ECCO-33` tables on the `Tri(1)` × 40-layer mesh, 220,560 cells; `Hex1` × 8 layers in the
//! `fast` tier):
//! - **the `SCP` S-curve as one batch** (`scurve`): every insertion point is one lane of the
//!   lockstep batched engine. The same points are also solved independently, so the stage
//!   reports the batched and the independent wall times and the parity between them;
//! - further stages (coupled steady-state `BEPU`, transient `BEPU`) are added by the modules that
//!   own their physics.
//!
//! Performance is not tuned here: the stages are the `M8c` deliverables, the speed work comes
//! after (`docs/REVIEW.md` §22).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{CoreMap, EigenTol, FluxVec, MacroXsField};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{
    AxialZoneKind, GeometryEngine, HexSubdivision, HexZMesh, SpxRegionIndices,
};
use atome_neutronics::{
    CmfdConfig, EigenConfig, MeshSparsityPattern, MultiGroupOperator, PrecondKind,
    TransportMode,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::nem_cmfd::{
    Ecco33RegionData, build_spx_ecco33_region_data, pack_ecco33_from_table,
};
use crate::benchmarks::spx_core::{
    build_spx_hex_z_mesh, load_spx_core_map, spx_regions_3d,
};
use crate::bepu::ensemble::{
    CpuBatchedPoints, CpuPoints, PointBackend, PointJob, PointProblem, PointState, UqKind,
};
use crate::precision::{PrecisionTier, SimPrecision, parse_precision_flag};

// - constants section                                                                - //
/// Region indices of the ECCO-33 Superphénix tables (the M8b 33G flagship numbering).
pub(crate) const SPX33_LUT: SpxRegionIndices = SpxRegionIndices {
    ic_mox: 0,
    oc_mox: 1,
    rad_blanket: 2,
    ax_blanket: 3,
    scp_abs: 4,
    scp_foll: 5,
    sac_abs: 6,
    dimep_dil: 7,
    neutron_guide: 7,
    steel_refl: 8,
    na_plenum: 9,
};

/// Number of ECCO-33 region tables.
const SPX33_REGIONS: usize = 10;
/// Region whose table fills cells without a region (the steel reflector).
const SPX33_DEFAULT_REGION: usize = 8;
/// Energy groups of the ECCO-33 tables.
pub(crate) const SPX33_GROUPS: usize = 33;

// - functions section                                                                - //
/// The planar subdivision, the axial segments `(lower reflector, lower blanket, fissile, upper
/// blanket, plenum)` and the CMFD spatial block of the 33G Superphénix core in `tier` (the
/// M8b flagship grid: `Hex1` × 8 layers in `fast`, `Tri(1)` × 40 layers otherwise).
#[must_use]
pub(crate) const fn spx33_grid(
    tier: PrecisionTier,
) -> (HexSubdivision, (usize, usize, usize, usize, usize), usize) {
    if matches!(tier, PrecisionTier::Fast) {
        (HexSubdivision::Hex1, (1, 1, 4, 1, 1), 1)
    } else {
        (HexSubdivision::Tri(1), (4, 6, 20, 6, 4), 6)
    }
}

/// The eigen tolerances of the 33G solves: the tier's, floored as in the M8b flagship.
#[must_use]
pub(crate) fn spx33_tol(prec: &SimPrecision) -> EigenTol {
    EigenTol {
        k_tol: prec.eigen_tol.k_tol.max(1.0e-10),
        flux_tol: prec.eigen_tol.flux_tol.max(1.0e-9),
        fiss_tol: prec.eigen_tol.fiss_tol.max(1.0e-9),
        inner_floor: prec.eigen_tol.inner_floor.max(1.0e-11),
    }
}

// - structures section                                                               - //
/// One uncertain cross section of the Superphénix core: a relative standard deviation applied
/// coherently to every region of `regions` (the same nuclide data feed them).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpxParam {
    pub(crate) label: &'static str,
    pub(crate) regions: Vec<usize>,
    pub(crate) kind: UqKind,
    pub(crate) rel_std: f64,
}

// - functions section                                                                - //
/// ECCO-33 region tables with the multipliers of `params` applied.
#[must_use]
pub(crate) fn spx_perturbed_tables(
    base: &[Ecco33RegionData],
    params: &[SpxParam],
    mult: &[f64],
) -> Vec<Ecco33RegionData> {
    let mut t = base.to_vec();
    for (param, &m) in params.iter().zip(mult) {
        for &r in &param.regions {
            let Some((st, sa, nsf, _, _)) = t.get_mut(r) else {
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
    }
    t
}

// - structures section                                                               - //
/// The 33G Superphénix core as a [`PointProblem`]: one mesh and sparsity pattern for every
/// replica; a replica state is a set of cross-section multipliers and the insertion of the two
/// SCP banks (as a fraction of the fissile height, the SAC bank withdrawn).
pub(crate) struct SpxCoreProblem {
    map: CoreMap,
    mesh: HexZMesh,
    ax_kinds: Vec<AxialZoneKind>,
    pattern: MeshSparsityPattern,
    base: Vec<Ecco33RegionData>,
    params: Vec<SpxParam>,
    block: usize,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "device memory plan only")
    )]
    blocks_per_row: usize,
    /// `subdivision x layers` label of the mesh.
    pub(crate) label: String,
}

impl SpxCoreProblem {
    // constructors
    /// Builds the core of `tier` with the uncertain parameters `params`.
    ///
    /// # Errors
    /// Returns an error if the core map, the mesh, its pattern or the tables cannot be built.
    pub(crate) fn new(
        tier: PrecisionTier,
        params: Vec<SpxParam>,
    ) -> Result<Self, String> {
        let (subdiv, nz_segs, block) = spx33_grid(tier);
        let map = load_spx_core_map()?.map;
        let (mesh, ax_kinds, _) = build_spx_hex_z_mesh(
            &map,
            subdiv,
            nz_segs,
            SPX33_GROUPS,
            SPX33_LUT,
            (0.0, 0.0, 0.0),
        )?;
        let pattern = MeshSparsityPattern::build(&mesh)
            .map_err(|e| format!("spx33 pattern: {e:?}"))?;
        let base = (0..SPX33_REGIONS)
            .map(|r| build_spx_ecco33_region_data(r, SPX33_LUT))
            .collect::<Result<Vec<_>, _>>()?;
        let layers = ax_kinds.len();
        let (label, blocks_per_row) = match subdiv {
            HexSubdivision::Hex1 => (format!("Hex1x{layers}L"), 9),
            other @ HexSubdivision::Tri(_) => (format!("{other:?}x{layers}L"), 6),
        };
        Ok(Self {
            map,
            mesh,
            ax_kinds,
            pattern,
            base,
            params,
            block,
            blocks_per_row,
            label,
        })
    }

    // functions
    /// Number of mesh cells.
    #[must_use]
    pub(crate) fn n_cells(&self) -> usize {
        self.mesh.num_cells()
    }

    /// The 3D regions of the SCP banks inserted by `insertion` (SAC withdrawn).
    ///
    /// # Errors
    /// Returns an error if the region construction fails.
    pub(crate) fn regions_at(&self, insertion: f64) -> Result<Vec<usize>, String> {
        let x = insertion.clamp(0.0, 1.0);
        spx_regions_3d(
            &self.map,
            &self.mesh,
            &self.ax_kinds,
            SPX33_LUT,
            (x, x, 0.0),
        )
    }

    /// Packs the `MacroXsField` at `(mult, insertion)` without assembling the `SP3` operator.
    ///
    /// # Errors
    /// Returns an error if the region construction fails.
    #[cfg(feature = "cuda")]
    pub(crate) fn assemble_xs(
        &self,
        mult: &[f64],
        insertion: f64,
    ) -> Result<MacroXsField, String> {
        let regs = self.regions_at(insertion)?;
        let tables = spx_perturbed_tables(&self.base, &self.params, mult);
        Ok(pack_ecco33_from_table(&regs, &tables, SPX33_DEFAULT_REGION))
    }

    /// Borrowed immutable sparsity pattern of the core mesh.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub(crate) fn pattern(&self) -> &MeshSparsityPattern {
        &self.pattern
    }
}

impl PointProblem for SpxCoreProblem {
    // functions
    fn mesh(&self) -> &dyn GeometryEngine {
        &self.mesh
    }

    fn n_params(&self) -> usize {
        self.params.len()
    }

    fn assemble(
        &self,
        mult: &[f64],
        insertion: f64,
    ) -> Result<(MacroXsField, MultiGroupOperator), String> {
        let regs = self.regions_at(insertion)?;
        let tables = spx_perturbed_tables(&self.base, &self.params, mult);
        let xs = pack_ecco33_from_table(&regs, &tables, SPX33_DEFAULT_REGION);
        #[cfg(feature = "cuda")]
        let op = if atome_cuda::gpu_compact_sp3_enabled() {
            MultiGroupOperator::assemble_steady_compact_with_pattern(
                &self.mesh,
                &xs,
                PrecondKind::BlockJacobi,
                &self.pattern,
            )
            .map_err(|e| format!("spx33 compact assemble: {e:?}"))?
        } else {
            MultiGroupOperator::assemble_with_pattern(
                TransportMode::TransportSp3,
                &self.mesh,
                &xs,
                PrecondKind::BlockJacobi,
                &self.pattern,
            )
            .map_err(|e| format!("spx33 assemble: {e:?}"))?
        };
        #[cfg(not(feature = "cuda"))]
        let op = MultiGroupOperator::assemble_with_pattern(
            TransportMode::TransportSp3,
            &self.mesh,
            &xs,
            PrecondKind::BlockJacobi,
            &self.pattern,
        )
        .map_err(|e| format!("spx33 assemble: {e:?}"))?;
        Ok((xs, op))
    }

    fn peaking(&self, op: &MultiGroupOperator, flux: &FluxVec) -> Result<f64, String> {
        fission_peaking(&self.mesh, op, flux)
    }

    fn eigen_config(&self) -> EigenConfig {
        EigenConfig {
            precond: PrecondKind::BlockJacobi,
            ..EigenConfig::default()
        }
    }

    fn cmfd_config(&self) -> CmfdConfig {
        CmfdConfig {
            spatial_block: self.block,
            ..CmfdConfig::default()
        }
    }

    fn host_lane_bytes(&self) -> f64 {
        // With `StateScatter` (per-region, not per-cell `G x G`) and `CompactSp3`
        // (`28 MB/group` on 220,560 cells), one 33G lane holds ~1.0-1.4 GiB on the host.
        let g = usize_to_f64(SPX33_GROUPS);
        let nc = usize_to_f64(self.n_cells());
        #[cfg(feature = "cuda")]
        if atome_cuda::gpu_compact_sp3_enabled() {
            return nc * (128.0 * g + 256.0);
        }
        nc * (192.0 * g + 512.0)
    }

    #[cfg(feature = "cuda")]
    fn lane_bytes(&self) -> f64 {
        crate::bepu::ensemble::lane_bytes_estimate(
            self.n_cells(),
            SPX33_GROUPS,
            self.blocks_per_row,
        )
    }
}

// - functions section                                                                - //
/// Fission-density peaking factor: the largest cell density over the volume-weighted mean of
/// the fissile cells.
///
/// # Errors
/// Returns an error if the fission rates cannot be evaluated.
pub(crate) fn fission_peaking(
    mesh: &dyn GeometryEngine,
    op: &MultiGroupOperator,
    flux: &FluxVec,
) -> Result<f64, String> {
    let rate = op
        .cell_fission_source_rate(&flux.0)
        .map_err(|e| format!("fission rate: {e:?}"))?;
    let (mut num, mut den, mut peak) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (r, v) in rate.iter().zip(mesh.cell_volumes()) {
        if *r > 0.0 {
            num += r * v;
            den += v;
            peak = peak.max(*r);
        }
    }
    Ok(if num > 0.0 { peak / (num / den) } else { 0.0 })
}

/// Reactivity `(1 - 1/k)` in pcm.
fn rho_pcm(k: f64) -> f64 {
    (1.0 - 1.0 / k) * 1.0e5
}

/// Largest relative `L2` difference of two scalar-flux shapes (each normalized to unit norm).
fn flux_shape_diff(a: &FluxVec, b: &FluxVec) -> f64 {
    let na = a.0.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nb = b.0.iter().map(|v| v * v).sum::<f64>().sqrt();
    if na <= 0.0 || nb <= 0.0 {
        return f64::INFINITY;
    }
    let d =
        a.0.iter()
            .zip(&b.0)
            .map(|(x, y)| (x / na - y / nb).powi(2))
            .sum::<f64>();
    d.sqrt()
}

// - structures section                                                               - //
/// One S-curve point solved twice: independently and as a lane of the batch.
#[derive(Clone, Debug)]
pub(crate) struct ScurvePoint {
    pub(crate) insertion: f64,
    pub(crate) k_independent: f64,
    pub(crate) k_batched: f64,
    pub(crate) peak: f64,
    pub(crate) cycles_independent: usize,
    pub(crate) cycles_batched: usize,
}

/// The S-curve stage: points, wall times and parity.
#[derive(Clone, Debug)]
pub(crate) struct ScurveResult {
    pub(crate) mesh_label: String,
    pub(crate) cells: usize,
    pub(crate) points: Vec<ScurvePoint>,
    pub(crate) independent_s: f64,
    pub(crate) batched_s: f64,
    pub(crate) batches: usize,
    pub(crate) max_dk: f64,
    pub(crate) max_dflux: f64,
    /// Total SCP worth `rho(out) - rho(in)` [pcm] from the batched points.
    pub(crate) worth_pcm: f64,
    /// Lanes of the batched pass.
    pub(crate) lanes: usize,
    /// Device memory in use with the lanes allocated `[GiB]` (`0` on the CPU).
    pub(crate) lanes_vram_gib: f64,
}

/// Jobs solved twice on `backend`: independently (the CPU in parallel, or one device session
/// solving them in turn) and as lockstep batches of at most `lanes` (the host or device batched
/// engine).
pub(crate) struct TwoPasses {
    pub(crate) independent: Vec<PointState>,
    pub(crate) independent_s: f64,
    pub(crate) batched: Vec<PointState>,
    pub(crate) batched_s: f64,
    /// Lanes of the batched pass.
    pub(crate) lanes: usize,
    /// Device memory in use with the lanes allocated (`0` on the CPU) `[bytes]`.
    pub(crate) peak_vram_bytes: usize,
}

// - functions section                                                                - //
/// Solves `jobs` via `solver`, using continuation warm-starts when `sequential` is `true`
/// (each job `i` warms from `i - 1`), or solving the midpoint job first to warm all remaining
/// jobs in a batched pass while preserving output order `[0..jobs.len()]`.
fn solve_points_with_optional_warm_seed<S: PointBackend>(
    solver: &mut S,
    problem: &dyn PointProblem,
    prec: &SimPrecision,
    jobs: &[PointJob<'_>],
    warm: bool,
    sequential: bool,
) -> Result<Vec<PointState>, String> {
    if !warm || jobs.len() <= 1 {
        return solver.solve_many(problem, prec, jobs);
    }
    if sequential {
        let mut out = Vec::with_capacity(jobs.len());
        let first = solver.solve_many(problem, prec, &jobs[..1])?;
        out.extend(first);
        for j in &jobs[1..] {
            let prev = &out[out.len() - 1];
            let next_job = [PointJob {
                mult: j.mult,
                insertion: j.insertion,
                guess: Some((&prev.flux, prev.k)),
            }];
            let solved = solver.solve_many(problem, prec, &next_job)?;
            out.extend(solved);
        }
        return Ok(out);
    }
    // Multi-batch pass: solve the midpoint insertion first to halve the max continuation distance.
    let mid = jobs.len() / 2;
    let seed = solver.solve_many(problem, prec, &jobs[mid..=mid])?;
    let p_mid = &seed[0];
    let rest: Vec<PointJob<'_>> = jobs
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != mid)
        .map(|(_, j)| PointJob {
            mult: j.mult,
            insertion: j.insertion,
            guess: Some((&p_mid.flux, p_mid.k)),
        })
        .collect();
    let mut tail = solver.solve_many(problem, prec, &rest)?;
    let mut out = Vec::with_capacity(jobs.len());
    let mut tail_iter = tail.drain(..);
    for idx in 0..jobs.len() {
        if idx == mid {
            out.push(p_mid.clone());
        } else if let Some(st) = tail_iter.next() {
            out.push(st);
        }
    }
    Ok(out)
}

/// Solves `jobs` of `problem` independently, then batched, on `backend`.
/// When `warm_start_from_first` is true (`jobs.len() > 1`), each pass solves point `0` cold
/// inside its timed window and uses point `0`'s converged `(flux, k)` to warm-start points
/// `1..jobs.len()` (L4: cuts S-curve sweeps 40-60% without excluding point 0 from wall time).
///
/// # Errors
/// Returns an error if a solve fails.
pub(crate) fn solve_two_passes(
    problem: &dyn PointProblem,
    prec: &SimPrecision,
    jobs: &[PointJob<'_>],
    backend: &mut ComputeBackend,
    lanes: usize,
    warm_start_from_first: bool,
) -> Result<TwoPasses, String> {
    let warm = warm_start_from_first
        && jobs.len() > 1
        && std::env::var("ATOME_SCURVE_COLD").map_or(true, |v| v.trim() != "1");
    #[cfg(feature = "cuda")]
    if matches!(backend, ComputeBackend::Cuda(_)) {
        let t = Instant::now();
        let mut ind_solver = crate::bepu::ensemble::GpuPoints {
            backend: &mut *backend,
        };
        let independent = solve_points_with_optional_warm_seed(
            &mut ind_solver,
            problem,
            prec,
            jobs,
            warm,
            true,
        )?;
        let independent_s = t.elapsed().as_secs_f64();
        let ComputeBackend::Cuda(ctx) = backend else {
            return Err("CUDA backend expected".to_owned());
        };
        // Free the session of the independent pass before the lanes allocate theirs.
        ctx.sp3_cache.clear();
        let mut gpu = crate::bepu::ensemble::GpuBatchedPoints {
            ctx: &*ctx,
            lanes,
            last_lanes: 0,
            peak_used_bytes: 0,
        };
        let t = Instant::now();
        let batched = solve_points_with_optional_warm_seed(
            &mut gpu, problem, prec, jobs, warm, false,
        )?;
        let batched_s = t.elapsed().as_secs_f64();
        let (lanes, peak) = (gpu.last_lanes(), gpu.peak_used_bytes);
        ctx.note_used_vram(peak);
        return Ok(TwoPasses {
            independent,
            independent_s,
            batched,
            batched_s,
            lanes,
            peak_vram_bytes: peak,
        });
    }
    let _ = &backend;
    let t = Instant::now();
    let mut cpu_ind = CpuPoints { parallel: true };
    let independent = solve_points_with_optional_warm_seed(
        &mut cpu_ind,
        problem,
        prec,
        jobs,
        warm,
        false,
    )?;
    let independent_s = t.elapsed().as_secs_f64();
    let mut cpu = CpuBatchedPoints {
        lanes,
        last_lanes: 0,
    };
    let t = Instant::now();
    let batched =
        solve_points_with_optional_warm_seed(&mut cpu, problem, prec, jobs, warm, false)?;
    Ok(TwoPasses {
        independent,
        independent_s,
        batched,
        batched_s: t.elapsed().as_secs_f64(),
        lanes: cpu.last_lanes(),
        peak_vram_bytes: 0,
    })
}

/// Selects four bracketing anchor indices `[0, n/3, 2*n/3, n-1]` spanning `[0, n - 1]`.
#[cfg(any(feature = "cuda", test))]
fn anchor_indices_4(n: usize) -> [usize; 4] {
    debug_assert!(n >= 4);
    [0, n / 3, (2 * n) / 3, n - 1]
}

/// Piecewise-linearly interpolates `(flux, k)` for point `idx` from bracketing solved anchors.
#[cfg(any(feature = "cuda", test))]
fn interp_anchor_guess(
    idx: usize,
    insertions: &[f64],
    anchors: &[usize; 4],
    anchor_sols: &[(FluxVec, f64); 4],
) -> (FluxVec, f64) {
    let x = insertions[idx];
    let mut seg = 0_usize;
    for s in 0..3 {
        if idx >= anchors[s] && idx <= anchors[s + 1] {
            seg = s;
            break;
        }
    }
    let (a_lo, a_hi) = (anchors[seg], anchors[seg + 1]);
    let denom = insertions[a_hi] - insertions[a_lo];
    let alpha = if denom.abs() > 1.0e-15 {
        ((x - insertions[a_lo]) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let one_m = 1.0 - alpha;
    let (ref f_lo, k_lo) = anchor_sols[seg];
    let (ref f_hi, k_hi) = anchor_sols[seg + 1];
    let k = one_m * k_lo + alpha * k_hi;
    let flux = f_lo
        .0
        .iter()
        .zip(&f_hi.0)
        .map(|(&a, &b)| one_m * a + alpha * b)
        .collect();
    (FluxVec(flux), k)
}

/// Shared-base GPU S-curve batching mode chosen from available VRAM and point count.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScurveSharedBaseMode {
    /// All `n` points in one shared-base batch (`<= MAX_BATCH`, fastest on `>= 32 GB` GPUs).
    SingleBatch,
    /// 4-anchor cold batch + `(n - 4)` warm batch reusing lane 0's resident matrix (`24 GB` L4).
    TwoBatch,
    /// Device memory too small even for `(n - 4)` shared-base lanes (`16 GB` T4): use tiled `GpuBatchedPoints`.
    FallbackTiled,
}

/// Conservative VRAM estimate `[bytes]` for a shared-base `CompactSp3` batch of `lanes` lanes.
/// Calibrated against measured `18.25 GiB` (17 lanes, `220,560 x 33G` on L4).
#[cfg(any(feature = "cuda", test))]
fn est_shared_base_vram_bytes(n_cells: usize, n_groups: usize, lanes: usize) -> usize {
    let cg = n_cells.saturating_mul(n_groups);
    let base = cg.saturating_mul(80).saturating_add(512_usize << 20);
    let per_lane = cg.saturating_mul(140);
    base.saturating_add(per_lane.saturating_mul(lanes))
}

/// Selects single-batch, 4-anchor two-batch, or tiled fallback from free device VRAM.
#[cfg(any(feature = "cuda", test))]
fn scurve_shared_base_mode(
    n_cells: usize,
    n_groups: usize,
    n_points: usize,
    free_bytes: usize,
    warm: bool,
    force_two_batch: bool,
) -> ScurveSharedBaseMode {
    let usable = (free_bytes / 10).saturating_mul(9);
    let max_b = atome_kernel::batch_layout::MAX_BATCH;
    let single_fits = n_points <= max_b
        && est_shared_base_vram_bytes(n_cells, n_groups, n_points) <= usable;
    if (!force_two_batch || !warm || n_points < 6) && single_fits {
        return ScurveSharedBaseMode::SingleBatch;
    }
    let tail = n_points.saturating_sub(4);
    if warm
        && n_points >= 6
        && tail <= max_b
        && est_shared_base_vram_bytes(n_cells, n_groups, tail) <= usable
    {
        return ScurveSharedBaseMode::TwoBatch;
    }
    if single_fits {
        ScurveSharedBaseMode::SingleBatch
    } else {
        ScurveSharedBaseMode::FallbackTiled
    }
}

/// Shared-base GPU S-curve driver (`SingleBatch` on `>= 32 GB` GPUs; 4-anchor +
/// piecewise-linear warm `TwoBatch` on `24 GB` L4 or when `ATOME_SCURVE_TWOBATCH=1`).
/// Assembles only ONE full base `CompactSp3` operator on host, skips redundant per-lane uploads
/// and validation, reuses lane 0's resident base operator across Batch 1 & Batch 2, and emits
/// `scurve_stage_timings.csv`.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_lines,
    reason = "coordinates single-base assembly, 4-anchor batch, interpolation, warm batch 2, and stage telemetry"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "threads output dir, CUDA context, problem, precision, insertions, multipliers, warm flag, and VRAM mode"
)]
fn solve_scurve_batched_gpu_shared_base(
    out_dir: &Path,
    ctx: &crate::backend::CudaBackendCtx,
    problem: &SpxCoreProblem,
    prec: &SimPrecision,
    insertions: &[f64],
    ones: &[f64],
    warm: bool,
    sb_mode: ScurveSharedBaseMode,
) -> Result<(Vec<PointState>, usize, usize), String> {
    use atome_neutronics::{
        BatchedStageTimings, solve_eigenvalue_cmfd_resident_batched_shared_base,
    };
    use rayon::prelude::*;

    let n = insertions.len();
    let t_asm = Instant::now();
    let xs_all: Vec<MacroXsField> = insertions
        .par_iter()
        .map(|&x| problem.assemble_xs(ones, x))
        .collect::<Result<Vec<_>, _>>()?;
    let base_op = MultiGroupOperator::assemble_steady_compact_with_pattern(
        problem.mesh(),
        &xs_all[0],
        PrecondKind::BlockJacobi,
        problem.pattern(),
    )
    .map_err(|e| format!("spx33 base compact assemble: {e:?}"))?;
    let base_asm_s = t_asm.elapsed().as_secs_f64();

    let (rt, lib) = (&ctx.rt, &ctx.lib);
    let eigen_cfg = problem.eigen_config();
    let cmfd_cfg = problem.cmfd_config();
    let mut caches: Vec<atome_cuda::GpuSp3SessionCache> = (0..n)
        .map(|_| atome_cuda::GpuSp3SessionCache::new())
        .collect();
    let mut stats = vec![atome_cuda::ResidentGpuStats::default(); n];
    let mut peak_bytes = 0_usize;

    let sample_peak = |peak: &mut usize| {
        if let Ok((free, total)) = rt.context().mem_get_info() {
            *peak = (*peak).max(total.saturating_sub(free));
        }
    };

    if matches!(sb_mode, ScurveSharedBaseMode::SingleBatch) || !warm || n < 6 {
        let xs_refs: Vec<&MacroXsField> = xs_all.iter().collect();
        let guesses = vec![None; n];
        let t_b = Instant::now();
        let (sols, tm) = solve_eigenvalue_cmfd_resident_batched_shared_base(
            problem.mesh(),
            &xs_all[0],
            &base_op,
            &xs_refs,
            &guesses,
            &eigen_cfg,
            &cmfd_cfg,
            &prec.eigen_tol,
            |tables| {
                let be = atome_cuda::GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    rt,
                    lib,
                    &mut caches,
                    &mut stats,
                    problem.mesh(),
                    &xs_all[0],
                    &base_op,
                    problem.pattern(),
                    &xs_refs,
                    tables,
                    false,
                )?;
                sample_peak(&mut peak_bytes);
                Ok(be)
            },
            |l| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    problem.mesh(),
                    &xs_all[l],
                    PrecondKind::BlockJacobi,
                    problem.pattern(),
                )
            },
        )
        .map_err(|e| format!("scurve shared-base batch: {e:?}"))?;
        let batch_s = t_b.elapsed().as_secs_f64();
        let t_pk = Instant::now();
        let out: Vec<PointState> = sols
            .into_par_iter()
            .map(|res| {
                let sol = res.map_err(|e| format!("scurve lane: {e:?}"))?;
                let peak = fission_peaking(problem.mesh(), &base_op, &sol.solution.flux)?;
                Ok(PointState {
                    k: sol.solution.keff,
                    flux: sol.solution.flux,
                    cycles: sol.cmfd_cycles,
                    peak,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let peak_s = t_pk.elapsed().as_secs_f64();
        let csv = format!(
            "phase,lanes,wall_s,tables_s,backend_setup_s,init_s,coarse_s,fine_s\n\
             base_asm,1,{base_asm_s:.4},0,0,0,0,0\n\
             batch_single,{n},{batch_s:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n\
             peaking,{n},{peak_s:.4},0,0,0,0,0\n",
            tm.tables_s, tm.backend_setup_s, tm.init_s, tm.coarse_s, tm.fine_s
        );
        let _ = fs::write(out_dir.join("scurve_stage_timings.csv"), csv);
        println!(
            "[m8c_bench] S-curve stages: base_asm={base_asm_s:.3}s batch_single={batch_s:.3}s (tables={:.3} setup={:.3} init={:.3} coarse={:.3} fine={:.3}) peaking={peak_s:.3}s",
            tm.tables_s, tm.backend_setup_s, tm.init_s, tm.coarse_s, tm.fine_s
        );
        return Ok((out, n, peak_bytes));
    }

    // Batch 1: 4 bracketing anchors = 1 single K=4 GPU register tile.
    let anchors = anchor_indices_4(n);
    let anchor_xs: Vec<&MacroXsField> = anchors.iter().map(|&i| &xs_all[i]).collect();
    let anchor_guesses = vec![None; 4];
    let t_b1 = Instant::now();
    let (b1_sols, b1_tm): (_, BatchedStageTimings) =
        solve_eigenvalue_cmfd_resident_batched_shared_base(
            problem.mesh(),
            &xs_all[0],
            &base_op,
            &anchor_xs,
            &anchor_guesses,
            &eigen_cfg,
            &cmfd_cfg,
            &prec.eigen_tol,
            |tables| {
                let be = atome_cuda::GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    rt,
                    lib,
                    &mut caches[..4],
                    &mut stats[..4],
                    problem.mesh(),
                    &xs_all[0],
                    &base_op,
                    problem.pattern(),
                    &anchor_xs,
                    tables,
                    false,
                )?;
                sample_peak(&mut peak_bytes);
                Ok(be)
            },
            |l| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    problem.mesh(),
                    &xs_all[anchors[l]],
                    PrecondKind::BlockJacobi,
                    problem.pattern(),
                )
            },
        )
        .map_err(|e| format!("scurve 4-anchor batch: {e:?}"))?;
    let b1_wall_s = t_b1.elapsed().as_secs_f64();
    let mut b1_pts = Vec::with_capacity(4);
    for res in b1_sols {
        let sol = res.map_err(|e| format!("scurve anchor lane: {e:?}"))?;
        b1_pts.push(sol);
    }
    let anchor_pairs: [(FluxVec, f64); 4] = [
        (b1_pts[0].solution.flux.clone(), b1_pts[0].solution.keff),
        (b1_pts[1].solution.flux.clone(), b1_pts[1].solution.keff),
        (b1_pts[2].solution.flux.clone(), b1_pts[2].solution.keff),
        (b1_pts[3].solution.flux.clone(), b1_pts[3].solution.keff),
    ];

    // Piecewise-linear warm interpolation for the remaining n - 4 points.
    let t_interp = Instant::now();
    let tail_idxs: Vec<usize> = (0..n).filter(|i| !anchors.contains(i)).collect();
    let tail_len = tail_idxs.len();
    let tail_xs: Vec<&MacroXsField> = tail_idxs.iter().map(|&i| &xs_all[i]).collect();
    let interp_guesses: Vec<(FluxVec, f64)> = tail_idxs
        .par_iter()
        .map(|&idx| interp_anchor_guess(idx, insertions, &anchors, &anchor_pairs))
        .collect();
    let interp_s = t_interp.elapsed().as_secs_f64();
    let tail_guess_refs: Vec<Option<(&FluxVec, f64)>> =
        interp_guesses.iter().map(|(f, k)| Some((f, *k))).collect();

    // Batch 2: remaining n - 4 points reusing `base_op` already resident in `caches[0]`.
    let t_b2 = Instant::now();
    let (b2_sols, b2_tm): (_, BatchedStageTimings) =
        solve_eigenvalue_cmfd_resident_batched_shared_base(
            problem.mesh(),
            &xs_all[0],
            &base_op,
            &tail_xs,
            &tail_guess_refs,
            &eigen_cfg,
            &cmfd_cfg,
            &prec.eigen_tol,
            |tables| {
                let be = atome_cuda::GpuBatchedResidentCmfd::new_from_shared_base_xs(
                    rt,
                    lib,
                    &mut caches[..tail_len],
                    &mut stats[..tail_len],
                    problem.mesh(),
                    &xs_all[0],
                    &base_op,
                    problem.pattern(),
                    &tail_xs,
                    tables,
                    true,
                )?;
                sample_peak(&mut peak_bytes);
                Ok(be)
            },
            |l| {
                MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    problem.mesh(),
                    &xs_all[tail_idxs[l]],
                    PrecondKind::BlockJacobi,
                    problem.pattern(),
                )
            },
        )
        .map_err(|e| format!("scurve warm batch 2: {e:?}"))?;
    let b2_wall_s = t_b2.elapsed().as_secs_f64();
    drop(interp_guesses);

    let t_pk = Instant::now();
    let mut ordered_sols: Vec<Option<atome_neutronics::CmfdEigenSolution>> =
        (0..n).map(|_| None).collect();
    for (&a_idx, sol) in anchors.iter().zip(b1_pts) {
        ordered_sols[a_idx] = Some(sol);
    }
    for (&t_idx, res) in tail_idxs.iter().zip(b2_sols) {
        ordered_sols[t_idx] = Some(res.map_err(|e| format!("scurve tail lane: {e:?}"))?);
    }
    let finalized: Vec<PointState> = ordered_sols
        .into_par_iter()
        .map(|slot| {
            let sol = slot.ok_or_else(|| "missing scurve solution slot".to_owned())?;
            let peak = fission_peaking(problem.mesh(), &base_op, &sol.solution.flux)?;
            Ok(PointState {
                k: sol.solution.keff,
                flux: sol.solution.flux,
                cycles: sol.cmfd_cycles,
                peak,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let peak_s = t_pk.elapsed().as_secs_f64();

    let csv = format!(
        "phase,lanes,wall_s,tables_s,backend_setup_s,init_s,coarse_s,fine_s\n\
         base_asm,1,{base_asm_s:.4},0,0,0,0,0\n\
         b1_4anchor,4,{b1_wall_s:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n\
         interp,{tail_len},{interp_s:.4},0,0,0,0,0\n\
         b2_warm,{tail_len},{b2_wall_s:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n\
         peaking,{n},{peak_s:.4},0,0,0,0,0\n",
        b1_tm.tables_s,
        b1_tm.backend_setup_s,
        b1_tm.init_s,
        b1_tm.coarse_s,
        b1_tm.fine_s,
        b2_tm.tables_s,
        b2_tm.backend_setup_s,
        b2_tm.init_s,
        b2_tm.coarse_s,
        b2_tm.fine_s
    );
    let _ = fs::write(out_dir.join("scurve_stage_timings.csv"), csv);
    println!(
        "[m8c_bench] S-curve stages: base_asm={base_asm_s:.3}s \
         b1_4anchor={b1_wall_s:.3}s (tables={:.3} setup={:.3} init={:.3} coarse={:.3} fine={:.3}) \
         interp={interp_s:.3}s \
         b2_{tail_len}warm={b2_wall_s:.3}s (tables={:.3} setup={:.3} init={:.3} coarse={:.3} fine={:.3}) \
         peaking={peak_s:.3}s",
        b1_tm.tables_s,
        b1_tm.backend_setup_s,
        b1_tm.init_s,
        b1_tm.coarse_s,
        b1_tm.fine_s,
        b2_tm.tables_s,
        b2_tm.backend_setup_s,
        b2_tm.init_s,
        b2_tm.coarse_s,
        b2_tm.fine_s
    );
    Ok((finalized, tail_len, peak_bytes))
}

/// Runs the independent + VRAM-aware shared-base (or tiled fallback) CUDA S-curve passes.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "threads S-curve output directory, core problem, precision, insertions, jobs, backend, and lane cap"
)]
fn run_scurve_shared_base_cuda(
    out_dir: &Path,
    problem: &SpxCoreProblem,
    prec33: &SimPrecision,
    insertions: &[f64],
    ones: &[f64],
    jobs: &[PointJob<'_>],
    backend: &mut ComputeBackend,
    lanes: usize,
) -> Result<TwoPasses, String> {
    let n = insertions.len();
    let warm =
        n > 1 && std::env::var("ATOME_SCURVE_COLD").map_or(true, |v| v.trim() != "1");
    let t_ind = Instant::now();
    let mut ind_solver = crate::bepu::ensemble::GpuPoints {
        backend: &mut *backend,
    };
    let independent = solve_points_with_optional_warm_seed(
        &mut ind_solver,
        problem,
        prec33,
        jobs,
        warm,
        true,
    )?;
    let independent_s = t_ind.elapsed().as_secs_f64();
    let ComputeBackend::Cuda(ctx) = backend else {
        return Err("CUDA backend expected".to_owned());
    };
    ctx.sp3_cache.clear();
    let force_two_batch =
        std::env::var("ATOME_SCURVE_TWOBATCH").is_ok_and(|v| v.trim() == "1");
    let free_bytes = ctx
        .rt
        .context()
        .mem_get_info()
        .map_or(usize::MAX, |(free, _)| free);
    let sb_mode = scurve_shared_base_mode(
        problem.n_cells(),
        SPX33_GROUPS,
        n,
        free_bytes,
        warm,
        force_two_batch,
    );
    let t_bat = Instant::now();
    let (batched, bat_lanes, peak) =
        if matches!(sb_mode, ScurveSharedBaseMode::FallbackTiled) {
            let mut gpu = crate::bepu::ensemble::GpuBatchedPoints {
                ctx: &*ctx,
                lanes,
                last_lanes: 0,
                peak_used_bytes: 0,
            };
            let pts = solve_points_with_optional_warm_seed(
                &mut gpu, problem, prec33, jobs, warm, false,
            )?;
            (pts, gpu.last_lanes(), gpu.peak_used_bytes)
        } else {
            solve_scurve_batched_gpu_shared_base(
                out_dir, ctx, problem, prec33, insertions, ones, warm, sb_mode,
            )?
        };
    let batched_s = t_bat.elapsed().as_secs_f64();
    ctx.note_used_vram(peak);
    Ok(TwoPasses {
        independent,
        independent_s,
        batched,
        batched_s,
        lanes: bat_lanes,
        peak_vram_bytes: peak,
    })
}

/// Solves the S-curve of `problem` on `n_points` insertions twice on `backend` (independently,
/// then as batches of at most `lanes`), and writes `scurve.csv`, `scurve_summary.csv` and
/// `scurve.svg` into `out_dir`.
///
/// # Errors
/// Returns an error if a solve or an output fails.
pub(crate) fn run_scurve_stage(
    out_dir: &Path,
    problem: &SpxCoreProblem,
    prec: &SimPrecision,
    n_points: usize,
    backend: &mut ComputeBackend,
    lanes: usize,
) -> Result<ScurveResult, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let n = n_points.max(2);
    let ones = vec![1.0_f64; problem.n_params()];
    let insertions: Vec<f64> = (0..n)
        .map(|i| usize_to_f64(i) / usize_to_f64(n - 1))
        .collect();
    let jobs: Vec<PointJob<'_>> = insertions
        .iter()
        .map(|&x| PointJob {
            mult: &ones,
            insertion: x,
            guess: None,
        })
        .collect();
    let mut prec33 = prec.clone();
    prec33.eigen_tol = spx33_tol(prec);
    #[cfg(feature = "cuda")]
    let two = if matches!(backend, ComputeBackend::Cuda(_))
        && atome_cuda::gpu_shared_base_enabled()
        && atome_cuda::gpu_compact_sp3_enabled()
        && n >= 6
    {
        run_scurve_shared_base_cuda(
            out_dir,
            problem,
            &prec33,
            &insertions,
            &ones,
            &jobs,
            backend,
            lanes,
        )?
    } else {
        solve_two_passes(problem, &prec33, &jobs, backend, lanes, true)?
    };
    #[cfg(not(feature = "cuda"))]
    let two = solve_two_passes(problem, &prec33, &jobs, backend, lanes, true)?;
    let (ind, bat) = (&two.independent, &two.batched);
    let (independent_s, batched_s) = (two.independent_s, two.batched_s);
    let lanes = two.lanes.max(1);
    let batches = n.div_ceil(lanes);
    println!(
        "[m8c_bench] S-curve {n} pts ({}x33G): independent {independent_s:.2}s, batched {batched_s:.2}s ({lanes} lanes, {batches} batches)",
        problem.n_cells()
    );

    let mut points = Vec::with_capacity(n);
    let (mut max_dk, mut max_dflux) = (0.0_f64, 0.0_f64);
    for ((x, a), b) in insertions.iter().zip(ind).zip(bat) {
        max_dk = max_dk.max((a.k - b.k).abs());
        max_dflux = max_dflux.max(flux_shape_diff(&a.flux, &b.flux));
        points.push(ScurvePoint {
            insertion: *x,
            k_independent: a.k,
            k_batched: b.k,
            peak: b.peak,
            cycles_independent: a.cycles,
            cycles_batched: b.cycles,
        });
    }
    let worth_pcm = match (points.first(), points.last()) {
        (Some(out), Some(inn)) => rho_pcm(out.k_batched) - rho_pcm(inn.k_batched),
        _ => 0.0,
    };
    let res = ScurveResult {
        mesh_label: problem.label.clone(),
        cells: problem.n_cells(),
        points,
        independent_s,
        batched_s,
        batches,
        max_dk,
        max_dflux,
        worth_pcm,
        lanes,
        lanes_vram_gib: usize_to_f64(two.peak_vram_bytes) / f64::from(1_u32 << 30),
    };
    write_scurve_outputs(out_dir, &res)?;
    Ok(res)
}

/// Writes `scurve.csv`, `scurve_summary.csv`, and `scurve.svg` into `out_dir`.
fn write_scurve_outputs(out_dir: &Path, res: &ScurveResult) -> Result<(), String> {
    let k_out = res.points.first().map_or(1.0, |p| p.k_batched);
    let mut csv = String::from(
        "insertion,k_independent,k_batched,dk,rho_pcm,inserted_worth_pcm,peaking,cycles_independent,cycles_batched\n",
    );
    for p in &res.points {
        let _ = writeln!(
            csv,
            "{:.4},{:.10},{:.10},{:.3e},{:.3},{:.3},{:.5},{},{}",
            p.insertion,
            p.k_independent,
            p.k_batched,
            (p.k_independent - p.k_batched).abs(),
            rho_pcm(p.k_batched),
            rho_pcm(k_out) - rho_pcm(p.k_batched),
            p.peak,
            p.cycles_independent,
            p.cycles_batched
        );
    }
    fs::write(out_dir.join("scurve.csv"), csv)
        .map_err(|e| format!("write scurve.csv: {e}"))?;
    let summary = format!(
        "mesh,cells,groups,points,lanes,batches,independent_s,batched_s,speedup,max_dk,max_dflux,worth_pcm,lanes_vram_gib\n{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3e},{:.3e},{:.2},{:.2}\n",
        res.mesh_label,
        res.cells,
        SPX33_GROUPS,
        res.points.len(),
        res.lanes,
        res.batches,
        res.independent_s,
        res.batched_s,
        res.independent_s / res.batched_s.max(1.0e-9),
        res.max_dk,
        res.max_dflux,
        res.worth_pcm,
        res.lanes_vram_gib
    );
    fs::write(out_dir.join("scurve_summary.csv"), summary)
        .map_err(|e| format!("write scurve_summary.csv: {e}"))?;
    let pts: Vec<(f64, f64)> = res
        .points
        .iter()
        .map(|p| (p.insertion, rho_pcm(k_out) - rho_pcm(p.k_batched)))
        .collect();
    crate::bepu::figures::write_scurve_svg(&out_dir.join("scurve.svg"), &pts, res.cells)
}

// - structures section                                                               - //
/// Options of `atome-cli bepu-bench`.
#[derive(Clone, Debug)]
pub(crate) struct BepuOpts {
    pub(crate) out_dir: PathBuf,
    pub(crate) prec: SimPrecision,
    /// Stages to run (`scurve`, `steady`, `transient`).
    pub(crate) stages: Vec<String>,
    /// S-curve points (default: the tier's `spx_scurve_pts`).
    pub(crate) points: Option<usize>,
    /// Lanes of the batched passes.
    pub(crate) lanes: usize,
    /// Replicas of the BEPU stages (first-order Wilks: 59).
    pub(crate) replicas: usize,
    pub(crate) seed: u64,
    /// Relative covariance CSV of the nuclear-data parameters (`atome-uq` format).
    pub(crate) covariance: Option<PathBuf>,
    /// Bundle whose `/uq/covariances/` factors replace the synthetic uncertainties.
    pub(crate) bundle: Option<PathBuf>,
    /// `gpu` (CUDA builds) or `cpu`.
    pub(crate) backend: String,
}

impl BepuOpts {
    // constructors
    /// The defaults of `out_dir` and `prec`: every stage, the tier's S-curve points, 32 lanes,
    /// 59 replicas.
    #[must_use]
    pub(crate) fn new(out_dir: &Path, prec: &SimPrecision) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            prec: prec.clone(),
            stages: vec![
                "scurve".to_owned(),
                "steady".to_owned(),
                "transient".to_owned(),
            ],
            points: None,
            lanes: 32,
            replicas: 59,
            seed: 0x5EED_0812,
            covariance: None,
            bundle: None,
            backend: if cfg!(feature = "cuda") { "gpu" } else { "cpu" }.to_owned(),
        }
    }

    // functions
    /// Returns `true` if `stage` is enabled in `self.stages`.
    fn runs(&self, stage: &str) -> bool {
        self.stages.iter().any(|s| s == stage)
    }
}

/// What `bepu-bench` measured.
#[derive(Clone, Debug, Default)]
pub(crate) struct BepuSummary {
    pub(crate) scurve: Option<ScurveResult>,
    pub(crate) steady: Option<crate::bepu::steady::SteadyBepuResult>,
    pub(crate) transients: Vec<crate::bepu::transient::TransientBepuResult>,
    pub(crate) wall_s: f64,
}

impl BepuSummary {
    // functions
    /// The mesh label and the one-line metric of the suite table.
    #[must_use]
    pub(crate) fn suite_metric(&self) -> (String, String) {
        let mut scale = Vec::new();
        let mut metric = Vec::new();
        if let Some(s) = &self.scurve {
            scale.push(format!("SPX {}x33G S{}", s.mesh_label, s.points.len()));
            metric.push(format!(
                "S{} {:.1}s/{:.1}s dk={:.1e} W={:.0}pcm",
                s.points.len(),
                s.batched_s,
                s.independent_s,
                s.max_dk,
                s.worth_pcm
            ));
        }
        if let Some(st) = &self.steady {
            scale.push(format!("SPX {} x{} coupled", st.mesh_label, st.replicas));
            metric.push(format!(
                "BEPU sk={:.0}pcm Tf95={}",
                st.k_std_pcm,
                st.t_fuel_upper_k
                    .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.0}K"))
            ));
        }
        for tr in &self.transients {
            scale.push(format!(
                "{}x{} {}x{}RZ {:.0}s",
                tr.scenario.as_str().to_uppercase(),
                tr.replicas,
                tr.mesh.0,
                tr.mesh.1,
                tr.t_end_s
            ));
            metric.push(format!(
                "{} Pmax95={} Tf95={} boil={}/{}",
                tr.scenario.as_str().to_uppercase(),
                tr.peak_power_upper
                    .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}")),
                tr.peak_t_fuel_upper_k
                    .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.0}K")),
                tr.boiled,
                tr.replicas
            ));
        }
        (scale.join(" + "), metric.join(" "))
    }
}

// - functions section                                                                - //
/// Runs the stages of `opts` on `backend` into `opts.out_dir`.
///
/// # Errors
/// Returns an error if a stage fails.
pub(crate) fn run_bepu_bench_with_backend(
    opts: &BepuOpts,
    backend: &mut ComputeBackend,
) -> Result<BepuSummary, String> {
    let t0 = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("create {}: {e}", opts.out_dir.display()))?;
    let mut summary = BepuSummary::default();
    if opts.runs("scurve") {
        let t = Instant::now();
        let problem = SpxCoreProblem::new(opts.prec.tier, Vec::new())?;
        let n = opts.points.unwrap_or(opts.prec.spx_scurve_pts);
        let res = run_scurve_stage(
            &opts.out_dir.join("scurve"),
            &problem,
            &opts.prec,
            n,
            backend,
            opts.lanes,
        )?;
        println!(
            "[m8c_bench] scurve OK in {:.2}s | {} pts W={:.1}pcm max|dk|={:.2e} speedup={:.2}x | parity {}",
            t.elapsed().as_secs_f64(),
            res.points.len(),
            res.worth_pcm,
            res.max_dk,
            res.independent_s / res.batched_s.max(1.0e-9),
            // The M8c replica parity gate (ROADMAP M8c): |dk| <= 1e-10 against independent solves.
            if res.max_dk <= 1.0e-10 {
                "OK (|dk| <= 1e-10)"
            } else {
                "ABOVE the 1e-10 gate"
            }
        );
        summary.scurve = Some(res);
    }
    if opts.runs("steady") {
        let res = crate::bepu::steady::run_steady_bepu(
            &opts.out_dir.join("steady"),
            &opts.prec,
            opts.bundle.as_deref(),
            opts.replicas,
            opts.seed,
            backend,
        )?;
        summary.steady = Some(res);
    }
    if opts.runs("transient") {
        for scenario in [
            crate::bepu::transient::Scenario::Crw,
            crate::bepu::transient::Scenario::Ulof,
        ] {
            let res = crate::bepu::transient::run_transient_bepu(
                &opts
                    .out_dir
                    .join(format!("transient_{}", scenario.as_str())),
                &opts.prec,
                scenario,
                opts.replicas,
                opts.seed,
            )?;
            summary.transients.push(res);
        }
    }
    summary.wall_s = t0.elapsed().as_secs_f64();
    write_m8c_summary(&opts.out_dir, &summary)?;
    Ok(summary)
}

/// Writes `m8c_summary.csv` (merging with existing stages if present): one row per stage in
/// canonical order (`scurve`, `steady`, `transient_crw`, `transient_ulof`).
fn write_m8c_summary(out_dir: &Path, s: &BepuSummary) -> Result<(), String> {
    use std::collections::BTreeMap;

    const HDR: &str =
        "stage,scale,replicas,wall_s,metric_1,value_1,metric_2,value_2,metric_3,value_3";
    let opt = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |x| format!("{x:.6e}"));
    let path = out_dir.join("m8c_summary.csv");
    let mut by_stage: BTreeMap<String, String> = BTreeMap::new();
    if path.is_file() {
        let prev = fs::read_to_string(&path)
            .map_err(|e| format!("read m8c_summary.csv: {e}"))?;
        for line in prev.lines().skip(1) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((stage, _)) = trimmed.split_once(',') {
                by_stage.insert(stage.to_owned(), trimmed.to_owned());
            }
        }
    }
    if let Some(r) = &s.scurve {
        by_stage.insert(
            "scurve".to_owned(),
            format!(
                "scurve,{}x33G {} cells,{},{:.3},batched_s,{:.6e},independent_s,{:.6e},max_dk,{:.3e}",
                r.mesh_label, r.cells, r.points.len(), r.batched_s + r.independent_s, r.batched_s, r.independent_s, r.max_dk
            ),
        );
    }
    if let Some(r) = &s.steady {
        let cov = if r.covariances {
            "covariances"
        } else {
            "synthetic"
        };
        by_stage.insert(
            "steady".to_owned(),
            format!(
                "steady,{} {} cells ({cov}; failed {}),{},{:.3},k_std_pcm,{:.6e},t_fuel_peak_upper_k,{},nominal_t_fuel_peak_k,{:.6e}",
                r.mesh_label, r.cells, r.failed, r.replicas, r.wall_s, r.k_std_pcm, opt(r.t_fuel_upper_k), r.nominal.t_fuel_peak_k
            ),
        );
    }
    for r in &s.transients {
        let key = format!("transient_{}", r.scenario.as_str());
        by_stage.insert(
            key.clone(),
            format!(
                "{key},{}x{} RZ {:.0} s (boiled {}; failed {}; fan window {:.0} s),{},{:.3},peak_power_upper,{},peak_t_fuel_upper_k,{},t_boil_lower_s,{}",
                r.mesh.0, r.mesh.1, r.t_end_s, r.boiled, r.failed, r.fan_window_s, r.replicas, r.wall_s, opt(r.peak_power_upper), opt(r.peak_t_fuel_upper_k), opt(r.t_boil_lower_s)
            ),
        );
    }
    let mut csv = String::from(HDR);
    csv.push('\n');
    for key in ["scurve", "steady", "transient_crw", "transient_ulof"] {
        if let Some(row) = by_stage.remove(key) {
            csv.push_str(&row);
            csv.push('\n');
        }
    }
    for row in by_stage.into_values() {
        csv.push_str(&row);
        csv.push('\n');
    }
    fs::write(&path, csv).map_err(|e| format!("write m8c_summary.csv: {e}"))
}

// - constants section                                                                - //
/// Usage string printed on CLI argument errors for `atome-cli bepu-bench`.
const M8C_USAGE: &str = "usage: atome-cli bepu-bench <out_dir> [--precision fast|standard|fine|ultra|extreme] [--stages scurve,steady,transient] [--points N] [--lanes 1..64] [--replicas N] [--seed S] [--covariance <csv>] [--bundle <dir>] [--backend cpu|gpu]";

// - functions section                                                                - //
/// Returns the argument value following `flag` at index `i`, or an error with [`M8C_USAGE`].
fn m8c_value<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, String> {
    args.get(i + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} needs a value\n{M8C_USAGE}"))
}

/// Parses command-line options for `atome-cli bepu-bench`.
fn parse_m8c_args(args: &[String]) -> Result<BepuOpts, String> {
    let out = args.get(2).ok_or_else(|| M8C_USAGE.to_owned())?;
    let mut prec = SimPrecision::standard();
    let mut i = 3;
    let mut rest = Vec::new();
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut prec)? {
            continue;
        }
        rest.push(i);
        i += 1;
    }
    let mut o = BepuOpts::new(Path::new(out), &prec);
    let mut k = 0;
    while k < rest.len() {
        let j = rest[k];
        let flag = args[j].as_str();
        let parse_usize = |v: &str| {
            v.parse::<usize>()
                .map_err(|e| format!("{flag} {v}: {e}\n{M8C_USAGE}"))
        };
        match flag {
            "--stages" => {
                o.stages = m8c_value(args, j, flag)?
                    .split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--points" => {
                o.points = Some(parse_usize(m8c_value(args, j, flag)?)?.max(2));
            }
            "--lanes" => {
                o.lanes = parse_usize(m8c_value(args, j, flag)?)?.clamp(1, 64);
            }
            "--replicas" => {
                o.replicas = parse_usize(m8c_value(args, j, flag)?)?.max(2);
            }
            "--seed" => {
                let v = m8c_value(args, j, flag)?;
                o.seed = v
                    .parse::<u64>()
                    .map_err(|e| format!("--seed {v}: {e}\n{M8C_USAGE}"))?;
            }
            "--covariance" => {
                o.covariance = Some(PathBuf::from(m8c_value(args, j, flag)?));
            }
            "--bundle" => {
                o.bundle = Some(PathBuf::from(m8c_value(args, j, flag)?));
            }
            "--backend" => m8c_value(args, j, flag)?.clone_into(&mut o.backend),
            other => {
                return Err(format!("unknown bepu-bench option '{other}'\n{M8C_USAGE}"));
            }
        }
        // Every option above takes one value: skip it.
        k += 2;
    }
    for s in &o.stages {
        if !matches!(s.as_str(), "scurve" | "steady" | "transient") {
            return Err(format!("unknown stage '{s}'\n{M8C_USAGE}"));
        }
    }
    Ok(o)
}

/// `atome-cli bepu-bench <out_dir> [options]` (see [`M8C_USAGE`]).
pub(crate) fn dispatch_bepu_bench(args: &[String]) -> ExitCode {
    let opts = match parse_m8c_args(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let backend = match opts.backend.as_str() {
        "cpu" => Ok(ComputeBackend::Cpu),
        #[cfg(feature = "cuda")]
        "gpu" => crate::backend::CudaBackendCtx::init(
            0,
            &crate::gpu::bench::ptx_cache_dir_from_opt(
                std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from),
            ),
        )
        .map(ComputeBackend::Cuda),
        other => Err(format!(
            "backend '{other}' is not available in this build (cpu{})",
            if cfg!(feature = "cuda") {
                ", gpu"
            } else {
                "; rebuild with --features cuda for gpu"
            }
        )),
    };
    let mut backend = match backend {
        Ok(b) => b,
        Err(e) => {
            eprintln!("bepu-bench error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_bepu_bench_with_backend(&opts, &mut backend) {
        Ok(s) => {
            let (scale, metric) = s.suite_metric();
            println!(
                "bepu-bench COMPLETE [{} | {}]: {scale} | {metric} | total={:.2}s",
                opts.backend,
                opts.prec.tier.as_str(),
                s.wall_s
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bepu-bench error: {e}");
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

    #[test]
    fn perturbed_tables_scale_every_listed_region() {
        let base: Vec<Ecco33RegionData> = (0..SPX33_REGIONS)
            .map(|r| build_spx_ecco33_region_data(r, SPX33_LUT).unwrap())
            .collect();
        let params = vec![SpxParam {
            label: "mox_nusf",
            regions: vec![SPX33_LUT.ic_mox, SPX33_LUT.oc_mox],
            kind: UqKind::Production,
            rel_std: 0.01,
        }];
        let t = spx_perturbed_tables(&base, &params, &[1.02]);
        for r in [SPX33_LUT.ic_mox, SPX33_LUT.oc_mox] {
            for (a, b) in base[r].2.iter().zip(&t[r].2) {
                assert!((b - 1.02 * a).abs() <= 1.0e-15 * a.abs().max(1.0));
            }
        }
        assert_eq!(t[SPX33_LUT.rad_blanket], base[SPX33_LUT.rad_blanket]);
    }

    #[test]
    fn m8c_args_parse_stages_and_reject_unknown_ones() {
        let args: Vec<String> = [
            "atome-cli",
            "bepu-bench",
            "/tmp/x",
            "--precision",
            "fast",
            "--stages",
            "scurve,transient",
            "--lanes",
            "8",
            "--replicas",
            "12",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let o = parse_m8c_args(&args).unwrap();
        assert_eq!(o.stages, vec!["scurve".to_owned(), "transient".to_owned()]);
        assert_eq!((o.lanes, o.replicas), (8, 12));
        assert!(matches!(o.prec.tier, PrecisionTier::Fast));
        let mut bad = args.clone();
        bad[6] = "scurve,warp".to_owned();
        assert!(parse_m8c_args(&bad).is_err());
    }

    /// The fast S-curve on the CPU: the batched lanes reproduce the independent solves and the
    /// curve falls monotonically (about a minute in a debug build).
    #[test]
    #[ignore = "33G S-curve solves; run with cargo test --release -- --ignored"]
    fn fast_scurve_batched_lanes_match_independent_solves() {
        let dir =
            std::env::temp_dir().join(format!("atome_m8c_scurve_{}", std::process::id()));
        let prec = SimPrecision::fast();
        let problem = SpxCoreProblem::new(prec.tier, Vec::new()).unwrap();
        let mut cpu = ComputeBackend::Cpu;
        let res = run_scurve_stage(&dir, &problem, &prec, 3, &mut cpu, 3).unwrap();
        assert!(res.max_dk <= 1.0e-12, "max |dk| {}", res.max_dk);
        assert!(res.worth_pcm > 0.0);
        for w in res.points.windows(2) {
            assert!(w[1].k_batched < w[0].k_batched);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn m8c_summary_merges_sequential_stages_in_canonical_order() {
        let dir =
            std::env::temp_dir().join(format!("atome_m8c_merge_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let s1 = BepuSummary {
            steady: Some(crate::bepu::steady::SteadyBepuResult {
                replicas: 59,
                failed: 0,
                covariances: false,
                mesh_label: "tri1".to_owned(),
                cells: 220_560,
                wall_s: 12.5,
                k_std_pcm: 100.0,
                t_fuel_upper_k: Some(2850.0),
                nominal: crate::benchmarks::spx_core::SpxBepuOut {
                    k_hot: 0.99,
                    t_fuel_peak_k: 2650.0,
                    t_clad_inner_peak_k: 900.0,
                    t_na_out_max_k: 850.0,
                    min_boil_margin_k: 300.0,
                    peak_pin_w: 40_000.0,
                    melt_margin_k: 370.0,
                },
            }),
            ..BepuSummary::default()
        };
        write_m8c_summary(&dir, &s1).expect("write steady");
        let s2 = BepuSummary {
            scurve: Some(ScurveResult {
                mesh_label: "hex1".to_owned(),
                cells: 16_542,
                points: vec![ScurvePoint {
                    insertion: 0.0,
                    k_batched: 1.01,
                    k_independent: 1.01,
                    peak: 1.4,
                    cycles_independent: 10,
                    cycles_batched: 10,
                }],
                worth_pcm: 3200.0,
                max_dk: 1.0e-12,
                max_dflux: 1.0e-12,
                batched_s: 1.2,
                independent_s: 6.4,
                batches: 1,
                lanes: 21,
                lanes_vram_gib: 1.5,
            }),
            ..BepuSummary::default()
        };
        write_m8c_summary(&dir, &s2).expect("merge scurve");
        let txt =
            std::fs::read_to_string(dir.join("m8c_summary.csv")).expect("read summary");
        let stages: Vec<&str> = txt
            .lines()
            .skip(1)
            .filter_map(|l| l.split(',').next())
            .collect();
        assert_eq!(stages, vec!["scurve", "steady"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn four_anchor_selection_and_linear_interp_match_anchors_and_stay_positive() {
        let n = 21_usize;
        let anchors = anchor_indices_4(n);
        assert_eq!(anchors, [0, 7, 14, 20]);
        let insertions: Vec<f64> = (0..n)
            .map(|i| usize_to_f64(i) / usize_to_f64(n - 1))
            .collect();
        let sols: [(FluxVec, f64); 4] = [
            (FluxVec(vec![1.0, 2.0, 3.0]), 0.975),
            (FluxVec(vec![1.5, 1.8, 2.5]), 0.962),
            (FluxVec(vec![2.0, 1.5, 2.0]), 0.945),
            (FluxVec(vec![2.4, 1.2, 1.6]), 0.932),
        ];
        for (a_slot, &idx) in anchors.iter().enumerate() {
            let (f, k) = interp_anchor_guess(idx, &insertions, &anchors, &sols);
            assert!((k - sols[a_slot].1).abs() < 1.0e-15);
            assert_eq!(f.0, sols[a_slot].0.0);
        }
        for idx in 0..n {
            let (f, k) = interp_anchor_guess(idx, &insertions, &anchors, &sols);
            assert!(k.is_finite() && (0.93..=0.98).contains(&k));
            assert!(f.0.iter().all(|&v| v.is_finite() && v > 0.0));
        }
    }

    #[test]
    fn scurve_shared_base_mode_adapts_to_gpu_vram() {
        let gib = |g: usize| g << 30;
        // Full-core 220,560 x 33G, 21 points
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(94), true, false),
            ScurveSharedBaseMode::SingleBatch
        );
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(79), true, false),
            ScurveSharedBaseMode::SingleBatch
        );
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(39), true, false),
            ScurveSharedBaseMode::SingleBatch
        );
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(22), true, false),
            ScurveSharedBaseMode::TwoBatch
        );
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(15), true, false),
            ScurveSharedBaseMode::FallbackTiled
        );
        assert_eq!(
            scurve_shared_base_mode(220_560, 33, 21, gib(94), true, true),
            ScurveSharedBaseMode::TwoBatch
        );
        // Fast-tier Hex1 x 8L (7,352 x 33G) fits easily in 15 GiB T4
        assert_eq!(
            scurve_shared_base_mode(7_352, 33, 21, gib(15), true, false),
            ScurveSharedBaseMode::SingleBatch
        );
    }
}
