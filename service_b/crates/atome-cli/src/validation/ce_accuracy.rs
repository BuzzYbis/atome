// SPDX-License-Identifier: MIT

//! Trigonal-Z `NEM` / `S_N` accuracy pass (`accuracy-pass`) against `OpenMC` CE `hom` decks.
//!
//! Splits total reactivity error into cross-section data error (`rho(k_bundle) - rho(k_ce)`)
//! and solver error (`rho(k_ce) - rho(k_openmc)`), runs telescoping reaction/region attributions,
//! evaluates `CMP` reactivity effects, and drives whole-core `Tri(1)` mesh-SPH calibration.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreMap, FluxVec, Kelvin, MacroXsField, NuclearDataBundle, Pascal,
    SpxCorePreset,
};
use atome_io::{OpenMcTally, load_openmc_core_statepoint, load_openmc_tally};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::hexgeom::prism_cell_index;
use atome_kernel::hexsym::hex_rotate120;
use atome_mesh::{GeometryEngine, HexSubdivision, HexZMesh, SpxRegionIndices};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern, MeshSphConfig, MeshSphResult,
    NemMeshSetup, NemWarmState, NodalEigenSolution, PrecondKind, SnAnisoScatter,
    SnConfig, SnPrismSolver, SnQuadrature, SnScatterOrder, TransportMode,
    TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver,
    apply_region_sph_to_macro_xs, calibrate_tri1_mesh_sph,
    coarsen_macro_xs_tri_k_to_tri1,
};
use atome_th::{CoolantEos, SodiumFinkLeibowitz};

use super::ce_condense::{
    AnisoPart, RegionCeXs, RegionSigT1, SigT1Mode, XsClasses, apply_sig_t1_ce,
    build_bundle_aniso_scatter, build_ce_aniso_scatter, ce_group_ok, condense_region_xs,
    current_weighted_sig_t1, drho_pcm, format_sig_t1_report, lut_index_by_name,
    scatter_entry, substitute_ce_xs, with_consistent_sig_tr,
};
use super::ce_diagnostics::{
    DiagCtx, diag_d3_region_balance, format_power_and_rings, run_solver_diagnostics,
    solve_fvm_mode,
};
use super::ce_scorecard::{
    compare_mox_sa_powers, resolve_preset_statepoint, write_power_comparison_outputs,
};
use super::openmc_decks::{
    ACC_TALLY_CHI, ACC_TALLY_CURRENT, ACC_TALLY_NUSCATTER, ACC_TALLY_RATES,
    HOM_MATERIAL_REGIONS, parse_presets_arg,
};
use crate::benchmarks::cpu_drivers::SolverTolTier;
use crate::benchmarks::spx_core::{
    SpxSolveCtx, build_builtin_spx_v15_bundle, build_spx_hex_z_mesh,
    load_spx_core_map_for_preset, pack_spx_macro_xs_opts, resolve_spx_region_indices,
    spx_regions_3d,
};

// - constants section                                                                - //
/// Feat 1 gate: critical k against the CE reference `[pcm]` (APOLLO3 / Faure 2019 nominal).
const GATE_K_PCM: f64 = 32.0;
/// Feat 1 gate: mean absolute fissile assembly power deviation `[%]`.
const GATE_POWER_MEAN_PCT: f64 = 0.6;
/// Feat 1 gate: RMS fissile assembly power deviation `[%]`.
const GATE_POWER_RMS_PCT: f64 = 1.0;
/// Feat 1 gate: maximum fissile assembly power deviation `[%]` (APOLLO3 / Faure 2019 Table 5.5).
const GATE_POWER_MAX_PCT: f64 = 2.1;
/// Feat 1 gate: `21-SCP` rod worth relative error (APOLLO3 / Faure 2019: `1.8 %`).
const GATE_ROD_REL: f64 = 0.018;
/// Feat 1 gate: sodium void worth absolute error `[pcm]` (APOLLO3 / Faure 2019: `47 pcm`).
const GATE_VOID_PCM: f64 = 47.0;
/// Feat 1 gate: sodium void worth relative error.
const GATE_VOID_REL: f64 = 0.026;
/// Feat 1 gate: Doppler constant `K_D` relative error (fissile core).
const GATE_KD_REL: f64 = 0.03;
/// Doppler state pair `[K]`: exact temperature points of both the `OpenMC` JEFF-3.3 library
/// and the bundle grid (no interpolation on either side); `ln(2500/600) = 1.43` doubles the
/// worth of a `900 -> 1800 K` swing, so each state needs only `sigma_k <= ~6.5 pcm`.
const DOPPLER_T_K: (f64, f64) = (600.0, 2500.0);
/// Feat 1 reference spec: `OpenMC` k uncertainty `[pcm]`.
const REF_MAX_SIGMA_K_PCM: f64 = 10.0;
/// Feat 1 reference spec: minimum active batches.
const REF_MIN_ACTIVE_BATCHES: u64 = 600;
/// Energy released per fission used when a region gains fission it had no `kappa` for `[J]`.
pub(super) const KAPPA_FALLBACK_J: f64 = 3.204e-11;
// - enumerations section                                                             - //
/// Solver backend selected for [`run_accuracy_pass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccuracySolverKind {
    /// Trigonal-Z SP3 Nodal Expansion Method.
    Nem,
    /// 3D DGFEM-P1 Discrete Ordinates (`S_N`) transport.
    Sn,
    /// Cell-centered SP3 Finite Volume Method.
    Fvm,
}

/// What one `--swap-regions` solve takes from the CE data (diagnostic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwapMode {
    /// Every cross-section class.
    All,
    /// Transport terms only (`Sigma_tr`, `Sigma_t2`, `D0`, `D2`), every well-sampled group.
    Transport,
    /// Transport terms only, in the groups whose current-weighted `Sigma_t1` is resolved (the
    /// reference there is current-weighted).
    TransportResolved,
    /// Transport terms only, in the groups without a resolved current (the reference there falls
    /// back to the flux-weighted `Sigma_t`).
    TransportUnresolved,
    /// Transport terms only, with `Sigma_t1` from the axial current component alone
    /// ([`RegionSigT1::sig_t1_axial`]) in the resolved groups.
    TransportAxial,
}

impl SwapMode {
    // functions
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Transport => "transport",
            Self::TransportResolved => "transport-resolved",
            Self::TransportUnresolved => "transport-unresolved",
            Self::TransportAxial => "transport-axial",
        }
    }

    fn parse(v: &str) -> Result<Self, String> {
        match v {
            "all" => Ok(Self::All),
            "transport" => Ok(Self::Transport),
            "transport-resolved" => Ok(Self::TransportResolved),
            "transport-unresolved" => Ok(Self::TransportUnresolved),
            "transport-axial" => Ok(Self::TransportAxial),
            _ => Err(format!(
                "--swap-modes: unknown mode '{v}' \
                 (all|transport|transport-resolved|transport-unresolved|transport-axial)"
            )),
        }
    }
}

// - structures section                                                               - //
/// Options for [`run_accuracy_pass`].
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent accuracy-pass CLI switches"
)]
pub(crate) struct AccuracyPassOpts {
    /// Presets to evaluate.
    pub presets: Vec<SpxCorePreset>,
    /// Bundle directory (`None` = built-in synthetic v1.5).
    pub bundle_dir: Option<PathBuf>,
    /// Directory holding `<preset>/statepoint.*.h5` from the `hom` decks.
    pub openmc_dir: PathBuf,
    /// Isothermal fuel temperature `[K]` (must match the decks).
    pub t_fuel_k: f64,
    /// Isothermal sodium / structure temperature `[K]` (must match the decks).
    pub t_na_k: f64,
    /// Radial subdivision of the Atome mesh (`Tri(2)` = the M10 accuracy model since
    /// 2026-12-18: `Tri(1)` cannot resolve the flux dip of the absorber assemblies, rod worth
    /// `-4.2 %` vs `-1.6 %` on CE data, and hides `+43 pcm` of ARO k mesh error).
    pub subdivision: HexSubdivision,
    /// Axial planes.
    pub nz: usize,
    /// NEM convergence tier.
    pub tol: SolverTolTier,
    /// Run the telescoping attributions of the data error.
    pub attribution: bool,
    /// Run detailed solver and `ic_mox` slowing-down diagnostics (Track B + Track A).
    pub solver_diag: bool,
    /// Skip solving `xs_bundle` and reuse CE results for Track B solver benchmarking.
    pub ce_only: bool,
    /// Solver backend (`Nem` by default, or `Sn`).
    pub solver_kind: AccuracySolverKind,
    /// Quadrature used when `solver_kind == AccuracySolverKind::Sn`.
    pub sn_quad: SnQuadrature,
    /// Scattering order used when `solver_kind == AccuracySolverKind::Sn`.
    pub sn_scatter: SnScatterOrder,
    /// Make every CE `(g_in, g_out)` Legendre series non-negative on `mu in [-1, 1]` before the
    /// `S_N` solve for diagnostic `OpenMC` multigroup angular-sampling parity.
    pub legendre_fixup: bool,
    /// Keep only part of the CE `l >= 1` moments in the `S_N` run, with `Sigma_tr = Sigma_t - s1_out`
    /// recomputed from the kept moments so no `Sigma_t1` correction is applied (diagnostic).
    pub aniso_part: AnisoPart,
    /// `Sigma_t1` of the CE-data solves (`Flux` by default; `Current` needs [`ACC_TALLY_CURRENT`]).
    pub sig_t1: SigT1Mode,
    /// Also compare `CMP` reactivity effects (rod, void and Doppler worths) against the
    /// `cmp_ari` / `cmp_void` / `cmp_dop600` / `cmp_dop2500` statepoints (see [`run_effects`]).
    pub effects: bool,
    /// Regions (`--swap-regions a,b`) whose bundle cross sections are replaced by the CE data in
    /// one extra solve per preset: the k change locates a data error without the full
    /// attribution.
    pub swap_regions: Vec<String>,
    /// One extra solve per mode for the `--swap-regions` (`--swap-modes`, default `all`).
    pub swap_modes: Vec<SwapMode>,
    /// Calibrate `Tri(1)` whole-core mesh-SPH equivalence factors against the `Tri(k)` reference.
    pub mesh_sph: bool,
    /// Optional path where calibrated mesh-SPH factors (`mu_{r,g}`) are saved as CSV.
    pub mesh_sph_save: Option<PathBuf>,
    /// Optional path to pre-calibrated mesh-SPH factors CSV applied directly on `Tri(1)`.
    pub mesh_sph_from: Option<PathBuf>,
}

impl Default for AccuracyPassOpts {
    // constructors
    fn default() -> Self {
        Self {
            presets: vec![
                SpxCorePreset::Cmp,
                SpxCorePreset::C1d,
                SpxCorePreset::Nominal,
            ],
            bundle_dir: None,
            openmc_dir: PathBuf::new(),
            t_fuel_k: 900.0,
            t_na_k: 720.0,
            subdivision: HexSubdivision::Tri(2),
            nz: 18,
            tol: SolverTolTier::Precision,
            attribution: true,
            solver_diag: false,
            ce_only: false,
            solver_kind: AccuracySolverKind::Nem,
            sn_quad: SnQuadrature::ChebyshevLegendre {
                n_polar_half: 2,
                n_azim: 12,
            },
            sn_scatter: SnScatterOrder::P3,
            legendre_fixup: false,
            aniso_part: AnisoPart::All,
            sig_t1: SigT1Mode::Flux,
            effects: false,
            swap_regions: Vec::new(),
            swap_modes: vec![SwapMode::All],
            mesh_sph: false,
            mesh_sph_save: None,
            mesh_sph_from: None,
        }
    }
}

// - structures section                                                               - //
/// Result of a single nodal (`NEM`) or discrete-ordinates (`S_N`) eigenvalue solve.
pub(super) struct NemRun {
    pub(super) keff: f64,
    pub(super) flux: FluxVec,
    pub(super) sa_power: Vec<f64>,
    pub(super) updates: usize,
    pub(super) secs: f64,
}

// - constants section                                                                - //
/// Nodal `D_hat` update cap of the accuracy-pass NEM solves (the solver default is 80).
const ACC_MAX_NODAL_ITERS: usize = 240;

// - functions section                                                                - //
/// Cold-start Trigonal-Z `NEM` eigenvalue solve returning `(NemRun, cell_g_phi0)` (`[cell * ng + g]`).
pub(super) fn solve_nem_mode(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    mode: TransportMode,
    tier: SolverTolTier,
    n_hex: usize,
    guess: Option<(&FluxVec, f64)>,
) -> Result<(NemRun, Vec<f64>), String> {
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode,
        tl_order: TransverseLeakageOrder::Quadratic,
        precond: PrecondKind::Ic0,
        d_hat_tol: tier.d_hat_tol(),
        allow_upscatter: true,
        // `Tri(2)` has 4x the nodes of `Tri(1)` and its `D_hat` fixed point needs more nodal
        // updates than the default 80 to reach the `precision` tolerance (rodded states).
        max_nodal_iters: ACC_MAX_NODAL_ITERS,
        ..Default::default()
    });
    let t0 = Instant::now();
    let sol: NodalEigenSolution = nem
        .solve_eigenvalue_with_guess(mesh, xs, &tier.eigen_tol(), guess)
        .map_err(|e| format!("accuracy-pass NEM: {e:?}"))?;
    let secs = t0.elapsed().as_secs_f64();
    let op = &sol.nem_operator;
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let (nz, cph) = (mesh.nz(), mesh.base_2d().cells_per_hex());
    let mut sa = vec![0.0_f64; n_hex];
    let mut cell_g_phi0 = vec![0.0_f64; vols.len() * ng];
    for iz in 0..nz {
        for (sa_idx, slot) in sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "accuracy-pass cell index overflow".to_string())?;
                let mut p = 0.0_f64;
                for g in 0..ng {
                    let phi = op.scalar_flux_at(&sol.flux.0, g, c);
                    cell_g_phi0[c * ng + g] = phi;
                    p += (xs.kappa_prompt_sig_f(c, g) + xs.kappa_decay_sig_f(c, g)) * phi;
                }
                *slot += p * vols[c];
            }
        }
    }
    Ok((
        NemRun {
            keff: sol.keff,
            flux: sol.flux,
            sa_power: sa,
            updates: sol.nodal_updates,
            secs,
        },
        cell_g_phi0,
    ))
}

/// Convenience wrapper running `solve_nem_mode` in `TransportMode::TransportSp3`.
fn solve_nem(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    tier: SolverTolTier,
    n_hex: usize,
    guess: Option<(&FluxVec, f64)>,
) -> Result<NemRun, String> {
    Ok(solve_nem_mode(mesh, xs, TransportMode::TransportSp3, tier, n_hex, guess)?.0)
}

/// Warm-started Trigonal-Z `NEM` solve reusing prebuilt `NemMeshSetup` and prior `NemWarmState` (`D_hat` couplings).
/// Returns `(NemRun, cell_g_phi0, next_warm_state)` for fast telescoping/perturbation sweeps.
fn solve_nem_mode_warm(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    mode: TransportMode,
    tier: SolverTolTier,
    n_hex: usize,
    setup: Option<&NemMeshSetup>,
    warm: Option<&NemWarmState>,
) -> Result<(NemRun, Vec<f64>, NemWarmState), String> {
    let nem = TrigonalNemSolver::new(TrigonalNemConfig {
        mode,
        tl_order: TransverseLeakageOrder::Quadratic,
        precond: PrecondKind::Ic0,
        d_hat_tol: tier.d_hat_tol(),
        allow_upscatter: true,
        // `Tri(2)` has 4x the nodes of `Tri(1)` and its `D_hat` fixed point needs more nodal
        // updates than the default 80 to reach the `precision` tolerance (rodded states).
        max_nodal_iters: ACC_MAX_NODAL_ITERS,
        ..Default::default()
    });
    let t0 = Instant::now();
    let (sol, warm_out): (NodalEigenSolution, NemWarmState) = nem
        .solve_eigenvalue_warm(mesh, xs, &tier.eigen_tol(), setup, warm, None)
        .map_err(|e| format!("accuracy-pass NEM: {e:?}"))?;
    let secs = t0.elapsed().as_secs_f64();
    let op = &sol.nem_operator;
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let (nz, cph) = (mesh.nz(), mesh.base_2d().cells_per_hex());
    let mut sa = vec![0.0_f64; n_hex];
    let mut cell_g_phi0 = vec![0.0_f64; vols.len() * ng];
    for iz in 0..nz {
        for (sa_idx, slot) in sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "accuracy-pass cell index overflow".to_string())?;
                let mut p = 0.0_f64;
                for g in 0..ng {
                    let phi = op.scalar_flux_at(&sol.flux.0, g, c);
                    cell_g_phi0[c * ng + g] = phi;
                    p += (xs.kappa_prompt_sig_f(c, g) + xs.kappa_decay_sig_f(c, g)) * phi;
                }
                *slot += p * vols[c];
            }
        }
    }
    Ok((
        NemRun {
            keff: sol.keff,
            flux: sol.flux,
            sa_power: sa,
            updates: sol.nodal_updates,
            secs,
        },
        cell_g_phi0,
        warm_out,
    ))
}

/// Runs a `CMFD`-accelerated `SnPrismSolver` eigenvalue solve, warm-starting from a `Basic`-tier
/// `SP3` `NEM` solution when `init_guess` is `None`. Returns `(NemRun, cell_g_phi0)`.
fn solve_sn_mode(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    aniso: Option<&SnAnisoScatter>,
    opts: &AccuracyPassOpts,
    n_hex: usize,
    init_guess: Option<(&[f64], f64)>,
) -> Result<(NemRun, Vec<f64>), String> {
    let nem_warm;
    let effective_guess = if let Some(g) = init_guess {
        Some(g)
    } else {
        let (rn, pn) = solve_nem_mode(
            mesh,
            xs,
            TransportMode::TransportSp3,
            SolverTolTier::Basic,
            n_hex,
            None,
        )?;
        nem_warm = (pn, rn.keff);
        Some((nem_warm.0.as_slice(), nem_warm.1))
    };
    let solver = SnPrismSolver::new(SnConfig {
        quadrature: opts.sn_quad,
        scatter_order: opts.sn_scatter,
        use_cmfd: true,
        sweeps_per_outer: 1,
        max_outer: 80,
        d_hat_damping: 0.9,
        od_cmfd_theta: 0.14,
        verbose: true,
    });
    let t0 = Instant::now();
    let (sol, psi_atg) = solver
        .solve_eigenvalue_compressed(
            mesh,
            xs,
            aniso,
            &opts.tol.eigen_tol(),
            effective_guess,
            1.0e-5,
            true,
        )
        .map_err(|e| format!("accuracy-pass SN: {e:?}"))?;
    let m_atg = psi_atg.manifest();
    tracing::info!(
        accepted = m_atg.accepted,
        ratio = m_atg.compression_ratio,
        phi0_rel_err = m_atg.phi0_rel_l2_err,
        delta_keff_pcm = m_atg.delta_keff_pcm,
        proj_dense_gib = m_atg.proj_220k_96ang_33g_dense_gib,
        proj_tt_gib = m_atg.proj_220k_96ang_33g_tt_gib,
        "S_N angular flux ATG-TT compression summary"
    );
    let secs = t0.elapsed().as_secs_f64();
    if !sol.converged {
        return Err(format!(
            "accuracy-pass SN did not converge after {} sweeps",
            sol.total_sweeps
        ));
    }
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let (nz, cph) = (mesh.nz(), mesh.base_2d().cells_per_hex());
    let mut sa = vec![0.0_f64; n_hex];
    for iz in 0..nz {
        for (sa_idx, slot) in sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "accuracy-pass SN cell index overflow".to_string())?;
                let mut p = 0.0_f64;
                for g in 0..ng {
                    p += (xs.kappa_prompt_sig_f(c, g) + xs.kappa_decay_sig_f(c, g))
                        * sol.phi0[c * ng + g];
                }
                *slot += p * vols[c];
            }
        }
    }
    Ok((
        NemRun {
            keff: sol.keff,
            flux: FluxVec(Vec::new()),
            sa_power: sa,
            updates: sol.total_sweeps,
            secs,
        },
        sol.phi0,
    ))
}

// - structures section                                                               - //
/// Power-map metrics of one Atome run against `OpenMC`.
#[derive(Clone, Copy, Debug)]
struct PowerMetrics {
    /// Mean absolute fissile assembly deviation `[%]`.
    mean: f64,
    /// RMS fissile assembly deviation `[%]`.
    rms: f64,
    /// Maximum fissile assembly deviation `[%]`.
    max: f64,
    /// `(mean, RMS, max)` `[%]` against the `C3`-folded `OpenMC` reference (each assembly's
    /// `OpenMC` power averaged with its two 120-degree images), when the core map is `C3`-symmetric
    /// and Atome's own powers are (so the folding only removes reference source tilt and noise).
    c3: Option<(f64, f64, f64)>,
    /// `OpenMC`'s own RMS deviation from its 120-degree orbit means `[%]` (source tilt indicator).
    openmc_c3_asym_rms: f64,
}

// - constants section                                                                - //
/// Largest Atome `C3` asymmetry RMS `[%]` for which the model counts as `C3`-symmetric.
const C3_ATOME_ASYM_MAX_PCT: f64 = 0.05;

// - functions section                                                                - //
/// The two 120-degree images of every assembly when the core map is `C3`-symmetric (every
/// image exists with the same zone), else `None`.
fn c3_orbits(map: &CoreMap) -> Option<Vec<[usize; 2]>> {
    let at: std::collections::HashMap<(i32, i32), usize> = map
        .assemblies
        .iter()
        .enumerate()
        .map(|(i, sa)| ((sa.q, sa.r), i))
        .collect();
    let image = |q: i32, r: i32| {
        hex_rotate120(q, r).and_then(|c| at.get(&c).copied().map(|i| (c, i)))
    };
    map.assemblies
        .iter()
        .map(|sa| {
            let ((q1, r1), i1) = image(sa.q, sa.r)?;
            let (_, i2) = image(q1, r1)?;
            (map.assemblies[i1].zone == sa.zone && map.assemblies[i2].zone == sa.zone)
                .then_some([i1, i2])
        })
        .collect()
}

/// Compares normalized Atome vs. `OpenMC` fissile assembly powers, writing comparison artifacts
/// and computing `C3`-folded orbit metrics when both the core map and Atome powers are `C3`-symmetric.
fn power_metrics(
    out_dir: &Path,
    preset: SpxCorePreset,
    map: &CoreMap,
    atome: &[f64],
    openmc: &[f64],
) -> Result<PowerMetrics, String> {
    let cmp = compare_mox_sa_powers(map, atome, openmc)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir '{}': {e}", out_dir.display()))?;
    write_power_comparison_outputs(out_dir, preset, map, &cmp)?;
    let (mut sum, mut n) = (0.0_f64, 0_usize);
    for (i, sa) in map.assemblies.iter().enumerate() {
        if matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) && cmp.diff_pct[i].is_finite()
        {
            sum += cmp.diff_pct[i].abs();
            n += 1;
        }
    }
    // Average each assembly's OpenMC power over its 120-degree C3 orbit to cancel Monte Carlo source tilt.
    let c3 = c3_orbits(map)
        .filter(|_| cmp.atome_c3_asym_rms_pct <= C3_ATOME_ASYM_MAX_PCT)
        .and_then(|orbits| {
            let (mut s_abs, mut s_sq, mut mx, mut k) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
            for (i, sa) in map.assemblies.iter().enumerate() {
                let [i1, i2] = orbits[i];
                let e = (cmp.openmc_norm[i] + cmp.openmc_norm[i1] + cmp.openmc_norm[i2])
                    / 3.0;
                if !matches!(
                    sa.zone,
                    AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
                ) || e <= 0.0
                    || !cmp.atome_norm[i].is_finite()
                {
                    continue;
                }
                let d = 100.0 * (cmp.atome_norm[i] - e) / e;
                s_abs += d.abs();
                s_sq += d * d;
                mx = mx.max(d.abs());
                k += 1;
            }
            (k > 0).then(|| {
                let inv = 1.0 / usize_to_f64(k);
                (s_abs * inv, (s_sq * inv).sqrt(), mx)
            })
        });
    Ok(PowerMetrics {
        mean: if n > 0 {
            sum / usize_to_f64(n)
        } else {
            f64::NAN
        },
        rms: cmp.mox_rms_pct,
        max: cmp.mox_max_pct,
        c3,
        openmc_c3_asym_rms: cmp.openmc_c3_asym_rms_pct,
    })
}

// - structures section                                                               - //
/// One telescoping step of the data-error attribution.
#[derive(Clone, Debug)]
struct AttributionStep {
    kind: &'static str,
    label: String,
    drho_pcm: f64,
}

/// Accuracy-pass record of one preset.
#[derive(Clone, Debug)]
pub(crate) struct PresetAccuracy {
    pub preset: String,
    pub k_openmc: f64,
    pub sigma_k_pcm: f64,
    pub n_active: u64,
    pub openmc_power_rel_std_max_pct: f64,
    pub reference_ok: bool,
    pub k_bundle: f64,
    pub k_ce: f64,
    pub dk_total_pcm: f64,
    pub drho_total_pcm: f64,
    pub drho_data_pcm: f64,
    pub drho_solver_pcm: f64,
    pub power_bundle: (f64, f64, f64),
    pub power_ce: (f64, f64, f64),
    /// Bundle power `(mean, RMS, max)` against the `C3`-folded reference (the gate basis when set).
    pub power_bundle_c3: Option<(f64, f64, f64)>,
    /// CE-data power `(mean, RMS, max)` against the `C3`-folded reference.
    pub power_ce_c3: Option<(f64, f64, f64)>,
    /// `OpenMC`'s own `C3` asymmetry RMS `[%]` (fission-source tilt of the reference).
    pub openmc_c3_asym_rms_pct: f64,
    pub gate_k: bool,
    pub gate_power: bool,
    pub updates_bundle: usize,
    pub secs_bundle: f64,
}

impl PresetAccuracy {
    // functions
    fn passes(&self) -> bool {
        self.gate_k && self.gate_power
    }
}

/// Full output of [`run_accuracy_pass`].
#[derive(Clone, Debug)]
pub(crate) struct AccuracySummary {
    pub presets: Vec<PresetAccuracy>,
    /// Reactivity-effect comparisons (`--effects`), empty otherwise.
    pub effects: Vec<EffectResult>,
    pub errors: Vec<String>,
    pub wall_time_s: f64,
}

impl AccuracySummary {
    // functions
    /// Whether every preset ran without error and passed every Feat 1 gate measured here.
    pub(crate) fn passes(&self) -> bool {
        self.errors.is_empty()
            && !self.presets.is_empty()
            && self.presets.iter().all(PresetAccuracy::passes)
            && self.effects.iter().all(|e| e.pass)
    }
}

// - functions section                                                                - //
/// Verifies `deck_meta.json` alongside statepoint `sp` declares `"mode": "hom"`.
fn check_deck_mode(sp: &Path) -> Result<(), String> {
    let Some(dir) = sp.parent() else {
        return Ok(());
    };
    let meta = dir.join("deck_meta.json");
    if let Ok(text) = fs::read_to_string(&meta)
        && !text.replace(' ', "").contains("\"mode\":\"hom\"")
    {
        return Err(format!(
            "'{}' is not a hom deck: the accuracy pass condenses per-material tallies of the \
             homogenized decks (emit-openmc-core --mode hom)",
            meta.display()
        ));
    }
    Ok(())
}

/// Writes calibrated per-`(region, group)` mesh-SPH equivalence factors to a CSV file.
fn save_mesh_sph_csv(path: &Path, res: &MeshSphResult) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
    }
    let mut text = format!(
        "# n_regions={},n_groups={}\nregion,group,mu\n",
        res.n_regions, res.n_groups
    );
    for r in 0..res.n_regions {
        for g in 0..res.n_groups {
            let mu = res.mu_rg[r * res.n_groups + g];
            let _ = writeln!(text, "{r},{g},{mu:.12e}");
        }
    }
    fs::write(path, text).map_err(|e| format!("write '{}': {e}", path.display()))
}

/// Loads per-`(region, group)` mesh-SPH factors from a CSV written by [`save_mesh_sph_csv`].
fn load_mesh_sph_csv(path: &Path) -> Result<(usize, usize, Vec<f64>), String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("read '{}': {e}", path.display()))?;
    let mut dims: Option<(usize, usize)> = None;
    let mut mu_rg = Vec::new();
    let mut seen = Vec::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let mut nr: Option<usize> = None;
            let mut ng: Option<usize> = None;
            for part in rest.split(',') {
                let kv = part.trim();
                if let Some(v) = kv.strip_prefix("n_regions=") {
                    nr = Some(v.trim().parse::<usize>().map_err(|e| {
                        format!("{}:{}: bad n_regions: {e}", path.display(), lineno + 1)
                    })?);
                } else if let Some(v) = kv.strip_prefix("n_groups=") {
                    ng = Some(v.trim().parse::<usize>().map_err(|e| {
                        format!("{}:{}: bad n_groups: {e}", path.display(), lineno + 1)
                    })?);
                }
            }
            if let (Some(r), Some(g)) = (nr, ng) {
                if r == 0 || g == 0 {
                    return Err(format!(
                        "{}: n_regions and n_groups must be > 0",
                        path.display()
                    ));
                }
                dims = Some((r, g));
                mu_rg = vec![1.0_f64; r * g];
                seen = vec![false; r * g];
            }
            continue;
        }
        if line.starts_with("region,") {
            continue;
        }
        let (n_regions, n_groups) = dims.ok_or_else(|| {
            format!("{}: missing # n_regions,n_groups header", path.display())
        })?;
        let mut cols = line.split(',');
        let r: usize = cols
            .next()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| format!("{}:{}: bad region", path.display(), lineno + 1))?;
        let g: usize = cols
            .next()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| format!("{}:{}: bad group", path.display(), lineno + 1))?;
        let mu: f64 = cols
            .next()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| format!("{}:{}: bad mu", path.display(), lineno + 1))?;
        if cols.next().is_some()
            || r >= n_regions
            || g >= n_groups
            || !mu.is_finite()
            || mu <= 0.0
        {
            return Err(format!(
                "{}:{}: invalid row '{line}'",
                path.display(),
                lineno + 1
            ));
        }
        let idx = r * n_groups + g;
        if seen[idx] {
            return Err(format!(
                "{}:{}: duplicate entry for region={r}, group={g}",
                path.display(),
                lineno + 1
            ));
        }
        seen[idx] = true;
        mu_rg[idx] = mu;
    }
    let (n_regions, n_groups) = dims.ok_or_else(|| {
        format!("{}: missing # n_regions,n_groups header", path.display())
    })?;
    if !seen.iter().all(|&x| x) {
        return Err(format!(
            "{}: expected {} entries, missing rows",
            path.display(),
            n_regions * n_groups
        ));
    }
    Ok((n_regions, n_groups, mu_rg))
}

/// Computes RMS relative deviation `[%]` between two MOX assembly power vectors normalized to
/// unit mean over `InnerCoreMox | OuterCoreMox` assemblies.
fn mox_sa_power_rms_pct(map: &CoreMap, sa_a: &[f64], sa_b: &[f64]) -> f64 {
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut n = 0_usize;
    for (i, a) in map.assemblies.iter().enumerate() {
        if matches!(
            a.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) {
            sum_a += sa_a[i];
            sum_b += sa_b[i];
            n += 1;
        }
    }
    if n == 0 || sum_a <= 0.0 || sum_b <= 0.0 {
        return f64::NAN;
    }
    let inv_a = usize_to_f64(n) / sum_a;
    let inv_b = usize_to_f64(n) / sum_b;
    let mut sq = 0.0_f64;
    for (i, a) in map.assemblies.iter().enumerate() {
        if matches!(
            a.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) {
            let pa = sa_a[i] * inv_a;
            let pb = sa_b[i] * inv_b;
            let rel = if pa > 0.0 {
                100.0 * (pb / pa - 1.0)
            } else {
                0.0
            };
            sq += rel * rel;
        }
    }
    (sq / usize_to_f64(n)).sqrt()
}

// - structures section                                                               - //
/// Mesh, cross sections, and `OpenMC` reference tallies prepared for one preset in [`run_preset`].
struct PresetSetup {
    map: CoreMap,
    mesh: HexZMesh,
    regs: Vec<usize>,
    nz_segs: (usize, usize, usize, usize, usize),
    xs_bundle: MacroXsField,
    xs_ce: MacroXsField,
    sp_sa: atome_io::OpenMcCoreStatepoint,
    ce: BTreeMap<usize, RegionCeXs>,
    sig_t1: Option<BTreeMap<usize, RegionSigT1>>,
}

/// Bundle and CE solver outputs produced for one preset in [`run_preset`].
struct PresetSolveOut {
    run_b: NemRun,
    run_c: NemRun,
    phi0_c: Vec<f64>,
    nem_setup_attr: Option<NemMeshSetup>,
    nem_warm_attr: Option<NemWarmState>,
}

// - functions section                                                                - //
/// Builds the preset mesh, packs bundle cross sections, loads `OpenMC` reference tallies, and
/// condenses the CE-substituted cross-section field.
fn build_preset_setup(
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
    sp: &Path,
) -> Result<PresetSetup, String> {
    check_deck_mode(sp)?;
    let map = load_spx_core_map_for_preset(Some(preset))?.map;
    let n_hex = map.assemblies.len();
    let ng = bundle.manifest().num_groups;
    let nz_segs = atome_kernel::axial::axial_zone_layers(opts.nz)
        .ok_or_else(|| format!("invalid nz {}", opts.nz))?;
    let (mesh, ax_kinds, _) =
        build_spx_hex_z_mesh(&map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let regs = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (0.0, 0.0, 0.0))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = opts.tol.eigen_tol();
    let ctx = SpxSolveCtx {
        bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd: None,
    };
    let n_cols = n_hex * mesh.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let xs_bundle = pack_spx_macro_xs_opts(
        &ctx,
        &regs,
        &vec![opts.t_fuel_k; n_cols],
        &vec![opts.t_na_k; n_cols],
        &vec![rho_na; n_cols],
        true,
    )?;

    let sp_sa = load_openmc_core_statepoint(sp, 1)
        .map_err(|e| format!("load '{}': {e:?}", sp.display()))?;
    let load = |id: u32| -> Result<OpenMcTally, String> {
        load_openmc_tally(sp, id)
            .map_err(|e| format!("load tally {id} of '{}': {e:?}", sp.display()))?
            .2
            .ok_or_else(|| {
                format!(
                    "'{}' has no tally {id}: rerun OpenMC on decks from this emit-openmc-core",
                    sp.display()
                )
            })
    };
    let (t_rates, t_scat, t_chi) = (
        load(ACC_TALLY_RATES)?,
        load(ACC_TALLY_NUSCATTER)?,
        load(ACC_TALLY_CHI)?,
    );
    let ce = condense_region_xs(&t_rates, &t_scat, &t_chi, ng, lut)?;
    let sig_t1 = match opts.sig_t1 {
        SigT1Mode::Flux => None,
        SigT1Mode::Current | SigT1Mode::CurrentL1 | SigT1Mode::CurrentS1 => {
            let t1 = current_weighted_sig_t1(&load(ACC_TALLY_CURRENT)?, ng, lut)?;
            println!("{}", format_sig_t1_report(lut, &t1, &ce));
            Some(t1)
        }
    };
    let xs_ce = substitute_ce_xs(&xs_bundle, &regs, &ce, XsClasses::ALL, None)?;
    // Current-weighted `Sigma_t1` (extended transport correction) in the CE data of every solve.
    let xs_ce = match &sig_t1 {
        Some(t1) => apply_sig_t1_ce(&xs_ce, &regs, &ce, t1, opts.sig_t1),
        None => xs_ce,
    };

    Ok(PresetSetup {
        map,
        mesh,
        regs,
        nz_segs,
        xs_bundle,
        xs_ce,
        sp_sa,
        ce,
        sig_t1,
    })
}

/// Calibrates or validates `Tri(1)` mesh-SPH equivalence factors against a finer `Tri(k)` solve.
fn run_tri1_mesh_sph_check(
    setup: &PresetSetup,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
    n_regions: usize,
    rb: &NemRun,
    pb: &[f64],
) -> Result<(), String> {
    let ng = setup.xs_bundle.n_groups;
    let n_hex = setup.map.assemblies.len();
    let (mesh_1, ax_1, _) = build_spx_hex_z_mesh(
        &setup.map,
        HexSubdivision::Tri(1),
        setup.nz_segs,
        ng,
        lut,
        (0.0, 0.0, 0.0),
    )?;
    let regs_1 = spx_regions_3d(&setup.map, &mesh_1, &ax_1, lut, (0.0, 0.0, 0.0))?;
    let xs_1 = coarsen_macro_xs_tri_k_to_tri1(&setup.mesh, &mesh_1, &setup.xs_bundle)
        .map_err(|e| format!("mesh-sph coarsen: {e}"))?;
    if opts.mesh_sph {
        let nem_sph = TrigonalNemSolver::new(TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Quadratic,
            precond: PrecondKind::Ic0,
            d_hat_tol: opts.tol.d_hat_tol(),
            allow_upscatter: true,
            max_nodal_iters: ACC_MAX_NODAL_ITERS,
            ..Default::default()
        });
        let t_cal = Instant::now();
        let sph_cfg = MeshSphConfig {
            frozen_regions: vec![lut.steel_refl],
            ..MeshSphConfig::default()
        };
        let sph_res = calibrate_tri1_mesh_sph(
            &setup.mesh,
            &setup.xs_bundle,
            &setup.regs,
            rb.keff,
            pb,
            &mesh_1,
            &xs_1,
            &regs_1,
            n_regions,
            &nem_sph,
            &opts.tol.eigen_tol(),
            &sph_cfg,
        )
        .map_err(|e| format!("mesh-sph calibrate: {e}"))?;
        let cal_s = t_cal.elapsed().as_secs_f64();
        if let Some(save_path) = &opts.mesh_sph_save {
            save_mesh_sph_csv(save_path, &sph_res)?;
            println!(
                "  [mesh-sph] saved '{}' ({}x{})",
                save_path.display(),
                sph_res.n_regions,
                sph_res.n_groups
            );
        }
        let xs_1_sph = apply_region_sph_to_macro_xs(&xs_1, &regs_1, &sph_res.mu_rg)
            .map_err(|e| format!("mesh-sph apply tri1: {e}"))?;
        let (run_t1, _, _) = solve_nem_mode_warm(
            &mesh_1,
            &xs_1_sph,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            None,
            None,
        )?;
        let dk_vs_tri2 = drho_pcm(rb.keff, run_t1.keff);
        let sa_rms = mox_sa_power_rms_pct(&setup.map, &rb.sa_power, &run_t1.sa_power);
        println!(
            "  [mesh-sph] calibrated: iters={} dk_pcm={:+.2} max_rel_flux_err={:.3e} max_mu_delta={:.3e} cal_s={:.1}s | cold Tri(1)+SPH: k={:.6} ({} upd, {:.1}s) dk_vs_tri2={:+.2} pcm MOX_SA_RMS={:.3}%",
            sph_res.iters,
            sph_res.dk_pcm,
            sph_res.max_rel_flux_err,
            sph_res.max_mu_delta,
            cal_s,
            run_t1.keff,
            run_t1.updates,
            run_t1.secs,
            dk_vs_tri2,
            sa_rms,
        );
    } else if let Some(from_path) = &opts.mesh_sph_from {
        let (n_r, n_g, mu_rg) = load_mesh_sph_csv(from_path)?;
        if n_r != n_regions || n_g != ng {
            return Err(format!(
                "mesh-sph shape mismatch: file has {n_r}x{n_g}, expected {n_regions}x{ng}"
            ));
        }
        let xs_1_sph = apply_region_sph_to_macro_xs(&xs_1, &regs_1, &mu_rg)
            .map_err(|e| format!("mesh-sph apply tri1: {e}"))?;
        let (run_t1, _, _) = solve_nem_mode_warm(
            &mesh_1,
            &xs_1_sph,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            None,
            None,
        )?;
        let dk_vs_trik = drho_pcm(rb.keff, run_t1.keff);
        let sa_rms = mox_sa_power_rms_pct(&setup.map, &rb.sa_power, &run_t1.sa_power);
        println!(
            "  [mesh-sph] loaded '{}': cold Tri(1)+SPH k={:.6} ({} upd, {:.1}s) dk_vs_trik={:+.2} pcm MOX_SA_RMS={:.3}%",
            from_path.display(),
            run_t1.keff,
            run_t1.updates,
            run_t1.secs,
            dk_vs_trik,
            sa_rms,
        );
    }
    Ok(())
}

/// Runs bundle + CE `NEM` solves for one preset, applying optional `Tri(1)` mesh-SPH factors.
fn solve_preset_nem(
    setup: &PresetSetup,
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
) -> Result<PresetSolveOut, String> {
    let n_regions = bundle.manifest().region_ids.len();
    let ng = setup.xs_bundle.n_groups;
    let n_hex = setup.map.assemblies.len();
    let nem_setup = NemMeshSetup::build(&setup.mesh)
        .map_err(|e| format!("accuracy-pass nem setup: {e:?}"))?;

    let (rb, pb, rc, pc, warm_b) = if opts.subdivision == HexSubdivision::Tri(1)
        && let Some(from_path) = &opts.mesh_sph_from
    {
        let (n_r, n_g, mu_rg) = load_mesh_sph_csv(from_path)?;
        if n_r != n_regions || n_g != ng {
            return Err(format!(
                "mesh-sph shape mismatch: file has {n_r}x{n_g}, expected {n_regions}x{ng}"
            ));
        }
        let xs_bundle_sph =
            apply_region_sph_to_macro_xs(&setup.xs_bundle, &setup.regs, &mu_rg)
                .map_err(|e| format!("mesh-sph apply bundle: {e}"))?;
        let xs_ce_sph = apply_region_sph_to_macro_xs(&setup.xs_ce, &setup.regs, &mu_rg)
            .map_err(|e| format!("mesh-sph apply ce: {e}"))?;
        println!(
            "  [mesh-sph] loaded '{}' ({n_r} regions x {n_g} groups) for Tri(1)",
            from_path.display()
        );
        let (rb, pb, warm_b) = solve_nem_mode_warm(
            &setup.mesh,
            &xs_bundle_sph,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            Some(&nem_setup),
            None,
        )?;
        let (rc, pc, _) = solve_nem_mode_warm(
            &setup.mesh,
            &xs_ce_sph,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            Some(&nem_setup),
            Some(&warm_b),
        )?;
        (rb, pb, rc, pc, warm_b)
    } else {
        let (rb, pb, warm_b) = solve_nem_mode_warm(
            &setup.mesh,
            &setup.xs_bundle,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            Some(&nem_setup),
            None,
        )?;
        let (rc, pc, _) = solve_nem_mode_warm(
            &setup.mesh,
            &setup.xs_ce,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            Some(&nem_setup),
            Some(&warm_b),
        )?;
        (rb, pb, rc, pc, warm_b)
    };

    println!(
        "  [nem] {}: bundle {} updates ({:.1}s) | ce {} updates ({:.1}s, warm D_hat)",
        preset.as_str(),
        rb.updates,
        rb.secs,
        rc.updates,
        rc.secs,
    );
    if opts.subdivision != HexSubdivision::Tri(1)
        && (opts.mesh_sph || opts.mesh_sph_from.is_some())
    {
        run_tri1_mesh_sph_check(setup, lut, opts, n_regions, &rb, &pb)?;
    }
    let (nem_setup_attr, nem_warm_attr) = if opts.attribution {
        (Some(nem_setup), Some(warm_b))
    } else {
        (None, None)
    };
    Ok(PresetSolveOut {
        run_b: rb,
        run_c: rc,
        phi0_c: pc,
        nem_setup_attr,
        nem_warm_attr,
    })
}

/// Runs bundle + CE discrete-ordinates (`S_N`) solves and prints the balance/power report.
fn solve_preset_sn(
    out_dir: &Path,
    setup: &PresetSetup,
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
) -> Result<PresetSolveOut, String> {
    let n_hex = setup.map.assemblies.len();
    let l_max = opts.sn_scatter.max_l();
    let aniso_bundle = build_bundle_aniso_scatter(
        bundle,
        lut,
        &setup.regs,
        &setup.xs_bundle,
        opts.t_na_k,
        l_max,
    )?;
    let aniso_ce = build_ce_aniso_scatter(
        &setup.regs,
        &setup.xs_ce,
        &setup.ce,
        &aniso_bundle,
        l_max,
        opts.legendre_fixup,
        opts.aniso_part,
        setup.sig_t1.as_ref(),
        opts.sig_t1,
    )?;
    let xs_ce_part;
    // `Sigma_tr` must follow the tables actually used (fixed-up or partial moments): otherwise
    // `S_N`'s consistent-`Sigma_t1` term `Sigma_t - (Sigma_tr + s1_out)` silently re-adds the
    // anisotropy the fixup / decomposition removed.
    let xs_ce_sn = if l_max == 0
        || (opts.aniso_part == AnisoPart::All
            && !opts.legendre_fixup
            && setup.sig_t1.is_none())
    {
        &setup.xs_ce
    } else {
        xs_ce_part = with_consistent_sig_tr(
            &setup.xs_ce,
            &aniso_ce,
            setup
                .sig_t1
                .as_ref()
                .filter(|_| {
                    matches!(opts.sig_t1, SigT1Mode::Current | SigT1Mode::CurrentS1)
                })
                .map(|t| (setup.regs.as_slice(), t)),
        );
        &xs_ce_part
    };
    let (rb, rc, pc) = if opts.ce_only {
        let (rc, pc) =
            solve_sn_mode(&setup.mesh, xs_ce_sn, Some(&aniso_ce), opts, n_hex, None)?;
        println!("  [ce-only: bundle solve skipped]");
        (
            NemRun {
                keff: rc.keff,
                flux: FluxVec(Vec::new()),
                sa_power: rc.sa_power.clone(),
                updates: rc.updates,
                secs: rc.secs,
            },
            rc,
            pc,
        )
    } else {
        let (rb, pb) = solve_sn_mode(
            &setup.mesh,
            &setup.xs_bundle,
            Some(&aniso_bundle),
            opts,
            n_hex,
            None,
        )?;
        let (rc, pc) = solve_sn_mode(
            &setup.mesh,
            xs_ce_sn,
            Some(&aniso_ce),
            opts,
            n_hex,
            Some((&pb, rb.keff)),
        )?;
        (rb, rc, pc)
    };
    let mut sn_rep = format!(
        "\n=== SN ({:?}, {:?}, {:?}) Balance & Power Report ===\n",
        opts.subdivision, opts.sn_quad, opts.sn_scatter
    );
    format_power_and_rings(
        &mut sn_rep,
        "SN CE XS",
        &setup.map,
        &rc.sa_power,
        &setup.sp_sa.bin_means,
    )?;
    let dctx_sn = DiagCtx {
        out_dir,
        preset,
        bundle,
        lut,
        opts,
        map: &setup.map,
        mesh: &setup.mesh,
        regs: &setup.regs,
        xs_ce: &setup.xs_ce,
        ce: &setup.ce,
        sp_sa: &setup.sp_sa,
        sig_t1: setup.sig_t1.as_ref(),
        run_b: &rb,
        run_c: &rc,
        phi0_c: &pc,
    };
    diag_d3_region_balance(&dctx_sn, &mut sn_rep);
    println!("{sn_rep}");
    Ok(PresetSolveOut {
        run_b: rb,
        run_c: rc,
        phi0_c: pc,
        nem_setup_attr: None,
        nem_warm_attr: None,
    })
}

/// Runs bundle + CE `FVM` `SP3` solves and prints the balance/power report.
fn solve_preset_fvm(
    out_dir: &Path,
    setup: &PresetSetup,
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
) -> Result<PresetSolveOut, String> {
    let n_hex = setup.map.assemblies.len();
    let (kc, sa_c, secs_c, phi0_c) = solve_fvm_mode(
        &setup.mesh,
        &setup.xs_ce,
        TransportMode::TransportSp3,
        opts.tol,
        n_hex,
        None,
    )?;
    let rc = NemRun {
        keff: kc,
        flux: FluxVec(Vec::new()),
        sa_power: sa_c,
        updates: 0,
        secs: secs_c,
    };
    let rb = if opts.ce_only {
        println!("  [fvm ce-only: bundle solve skipped]");
        NemRun {
            keff: rc.keff,
            flux: FluxVec(Vec::new()),
            sa_power: rc.sa_power.clone(),
            updates: 0,
            secs: rc.secs,
        }
    } else {
        let (kb, sa_b, secs_b, _) = solve_fvm_mode(
            &setup.mesh,
            &setup.xs_bundle,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            None,
        )?;
        NemRun {
            keff: kb,
            flux: FluxVec(Vec::new()),
            sa_power: sa_b,
            updates: 0,
            secs: secs_b,
        }
    };
    let mut fvm_rep = format!(
        "\n=== FVM SP3 ({:?}) Balance & Power Report ===\n",
        opts.subdivision
    );
    format_power_and_rings(
        &mut fvm_rep,
        "FVM CE XS",
        &setup.map,
        &rc.sa_power,
        &setup.sp_sa.bin_means,
    )?;
    let dctx_fvm = DiagCtx {
        out_dir,
        preset,
        bundle,
        lut,
        opts,
        map: &setup.map,
        mesh: &setup.mesh,
        regs: &setup.regs,
        xs_ce: &setup.xs_ce,
        ce: &setup.ce,
        sp_sa: &setup.sp_sa,
        sig_t1: setup.sig_t1.as_ref(),
        run_b: &rb,
        run_c: &rc,
        phi0_c: &phi0_c,
    };
    diag_d3_region_balance(&dctx_fvm, &mut fvm_rep);
    println!("{fvm_rep}");
    Ok(PresetSolveOut {
        run_b: rb,
        run_c: rc,
        phi0_c,
        nem_setup_attr: None,
        nem_warm_attr: None,
    })
}

/// Appends per-region 1-group collapsed and per-group bundle-vs-CE cross-section difference rows.
fn append_preset_xs_diff_rows(
    setup: &PresetSetup,
    preset: SpxCorePreset,
    lut: SpxRegionIndices,
    rows: &mut Rows,
) {
    let ng = setup.xs_bundle.n_groups;
    for (&r, rx) in &setup.ce {
        let Some(c0) = setup.regs.iter().position(|&x| x == r) else {
            continue;
        };
        let name = HOM_MATERIAL_REGIONS
            .iter()
            .find(|n| lut_index_by_name(lut, n) == Some(r))
            .copied()
            .unwrap_or("?");
        let fsum: f64 = rx.flux.iter().sum();
        let s_out_b: Vec<f64> = (0..ng)
            .map(|g| {
                (0..ng)
                    .filter(|&d| d != g)
                    .map(|d| scatter_entry(setup.xs_bundle.sig_s0_cell(c0), d, g))
                    .sum()
            })
            .collect();
        let s_out_c: Vec<f64> = (0..ng)
            .map(|g| (0..ng).filter(|&d| d != g).map(|d| rx.s0[d * ng + g]).sum())
            .collect();
        let quantities: [(&str, Vec<f64>, Vec<f64>); 6] = [
            (
                "sig_t",
                setup.xs_bundle.cell_sig_t(c0).to_vec(),
                rx.sig_t.clone(),
            ),
            (
                "sig_a",
                setup.xs_bundle.cell_sig_a(c0).to_vec(),
                rx.sig_a.clone(),
            ),
            (
                "nu_sig_f",
                setup.xs_bundle.cell_nu_sig_f(c0).to_vec(),
                rx.nu_sig_f.clone(),
            ),
            (
                "sig_tr",
                setup.xs_bundle.cell_sig_tr(c0).to_vec(),
                setup.xs_ce.cell_sig_tr(c0).to_vec(),
            ),
            ("sig_s_out", s_out_b, s_out_c),
            (
                "chi",
                setup.xs_bundle.cell_chi(c0).to_vec(),
                setup.xs_ce.cell_chi(c0).to_vec(),
            ),
        ];
        for (q, vb, vc) in &quantities {
            let col = |v: &[f64]| -> f64 {
                v.iter().zip(&rx.flux).map(|(x, f)| x * f).sum::<f64>() / fsum
            };
            let (cb, cc) = (col(vb), col(vc));
            let rel = if cc.abs() > 0.0 {
                100.0 * (cb / cc - 1.0)
            } else {
                f64::NAN
            };
            let _ = writeln!(
                rows.xs_1g,
                "{},{name},{q},{cb:.8e},{cc:.8e},{rel:.4}",
                preset.as_str()
            );
            for g in 0..ng {
                let relg = if vc[g].abs() > 0.0 {
                    100.0 * (vb[g] / vc[g] - 1.0)
                } else {
                    f64::NAN
                };
                let _ = writeln!(
                    rows.xs_groups,
                    "{},{name},{q},{g},{:.8e},{:.8e},{relg:.4},{:.3e}",
                    preset.as_str(),
                    vb[g],
                    vc[g],
                    rx.flux_rel_std[g]
                );
            }
        }
    }
}

/// Runs exact telescoping reaction-class and region attributions of `rho(k_bundle) -> rho(k_ce)`.
fn append_preset_attribution_rows(
    setup: &PresetSetup,
    solve_out: &PresetSolveOut,
    preset: SpxCorePreset,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
    rows: &mut Rows,
) -> Result<(), String> {
    let n_hex = setup.map.assemblies.len();
    let with_t1 = |xs: MacroXsField, only: Option<&[usize]>| -> MacroXsField {
        match &setup.sig_t1 {
            None => xs,
            Some(t1) => {
                let sub: BTreeMap<usize, RegionSigT1> = t1
                    .iter()
                    .filter(|(r, _)| only.is_none_or(|o| o.contains(r)))
                    .map(|(r, v)| (*r, v.clone()))
                    .collect();
                apply_sig_t1_ce(&xs, &setup.regs, &setup.ce, &sub, opts.sig_t1)
            }
        }
    };
    let mut steps: Vec<AttributionStep> = Vec::new();
    let class_seq: [(&str, XsClasses); 4] = [
        (
            "fission (nu_sig_f, chi)",
            XsClasses {
                fission: true,
                ..XsClasses::NONE
            },
        ),
        (
            "+ scatter (P0 matrix)",
            XsClasses {
                fission: true,
                scatter: true,
                ..XsClasses::NONE
            },
        ),
        (
            "+ total/absorption",
            XsClasses {
                transport: false,
                ..XsClasses::ALL
            },
        ),
        ("+ transport (D0, D2, sig_tr, sig_t2)", XsClasses::ALL),
    ];
    let mut k_prev = solve_out.run_b.keff;
    let mut warm_prev = solve_out.nem_warm_attr.clone();
    for (label, cls) in class_seq {
        let xs_s = substitute_ce_xs(&setup.xs_bundle, &setup.regs, &setup.ce, cls, None)?;
        let xs_s = if cls.transport {
            with_t1(xs_s, None)
        } else {
            xs_s
        };
        let (run, _, warm_next) = solve_nem_mode_warm(
            &setup.mesh,
            &xs_s,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            solve_out.nem_setup_attr.as_ref(),
            warm_prev.as_ref(),
        )?;
        steps.push(AttributionStep {
            kind: "reaction",
            label: label.to_string(),
            drho_pcm: drho_pcm(k_prev, run.keff),
        });
        k_prev = run.keff;
        warm_prev = Some(warm_next);
    }
    drop(warm_prev);
    let mut k_prev = solve_out.run_b.keff;
    let mut warm_prev = solve_out.nem_warm_attr.clone();
    let mut done: Vec<usize> = Vec::new();
    for &r in setup.ce.keys() {
        done.push(r);
        let xs_s = with_t1(
            substitute_ce_xs(
                &setup.xs_bundle,
                &setup.regs,
                &setup.ce,
                XsClasses::ALL,
                Some(&done),
            )?,
            Some(&done),
        );
        let (run, _, warm_next) = solve_nem_mode_warm(
            &setup.mesh,
            &xs_s,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            solve_out.nem_setup_attr.as_ref(),
            warm_prev.as_ref(),
        )?;
        let name = HOM_MATERIAL_REGIONS
            .iter()
            .filter(|n| lut_index_by_name(lut, n) == Some(r))
            .copied()
            .collect::<Vec<_>>()
            .join("+");
        steps.push(AttributionStep {
            kind: "region",
            label: format!("+ {name}"),
            drho_pcm: drho_pcm(k_prev, run.keff),
        });
        k_prev = run.keff;
        warm_prev = Some(warm_next);
    }
    drop(warm_prev);
    for s in &steps {
        let _ = writeln!(
            rows.attribution,
            "{},{},\"{}\",{:.3}",
            preset.as_str(),
            s.kind,
            s.label,
            s.drho_pcm
        );
    }
    Ok(())
}

/// Runs the full accuracy-pass decomposition for one preset (`CMP`, `C1D`, or `Nominal`):
/// builds the mesh, condenses CE cross sections, runs bundle and CE solves, optional `S_N`/`FVM`
/// diagnostics, power comparison, and telescoping attributions.
fn run_preset(
    out_dir: &Path,
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
    sp: &Path,
    rows: &mut Rows,
) -> Result<PresetAccuracy, String> {
    let setup = build_preset_setup(preset, bundle, lut, opts, sp)?;
    let n_hex = setup.map.assemblies.len();
    let solve_out = match opts.solver_kind {
        AccuracySolverKind::Nem => solve_preset_nem(&setup, preset, bundle, lut, opts)?,
        AccuracySolverKind::Sn => {
            solve_preset_sn(out_dir, &setup, preset, bundle, lut, opts)?
        }
        AccuracySolverKind::Fvm => {
            solve_preset_fvm(out_dir, &setup, preset, bundle, lut, opts)?
        }
    };
    if opts.solver_diag && opts.solver_kind == AccuracySolverKind::Nem {
        let dctx = DiagCtx {
            out_dir,
            preset,
            bundle,
            lut,
            opts,
            map: &setup.map,
            mesh: &setup.mesh,
            regs: &setup.regs,
            xs_ce: &setup.xs_ce,
            ce: &setup.ce,
            sp_sa: &setup.sp_sa,
            sig_t1: setup.sig_t1.as_ref(),
            run_b: &solve_out.run_b,
            run_c: &solve_out.run_c,
            phi0_c: &solve_out.phi0_c,
        };
        run_solver_diagnostics(&dctx)?;
    }

    let pdir = out_dir.join(preset.as_str());
    let p_b = power_metrics(
        &pdir.join("bundle_xs"),
        preset,
        &setup.map,
        &solve_out.run_b.sa_power,
        &setup.sp_sa.bin_means,
    )?;
    let p_c = power_metrics(
        &pdir.join("ce_xs"),
        preset,
        &setup.map,
        &solve_out.run_c.sa_power,
        &setup.sp_sa.bin_means,
    )?;
    let rel_std_max = setup
        .sp_sa
        .bin_means
        .iter()
        .zip(&setup.sp_sa.bin_stds)
        .zip(&setup.map.assemblies)
        .filter(|(_, a)| {
            matches!(
                a.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            )
        })
        .map(|((m, s), _)| if *m > 0.0 { 100.0 * s / m } else { 0.0 })
        .fold(0.0_f64, f64::max);
    let sigma_k_pcm = setup.sp_sa.k_std * 1.0e5;

    append_preset_xs_diff_rows(&setup, preset, lut, rows);
    if !opts.swap_regions.is_empty() && opts.solver_kind == AccuracySolverKind::Nem {
        run_region_swaps(
            opts,
            preset,
            lut,
            (&setup.mesh, n_hex, &setup.regs),
            (&setup.xs_bundle, &setup.ce, setup.sig_t1.as_ref()),
            (&solve_out.run_b, setup.sp_sa.k_combined),
        )?;
    }
    if opts.attribution {
        append_preset_attribution_rows(&setup, &solve_out, preset, lut, opts, rows)?;
    }

    let dk_total_pcm = (solve_out.run_b.keff - setup.sp_sa.k_combined) * 1.0e5;
    let gate_k = dk_total_pcm.abs() <= GATE_K_PCM;
    let (pm, pr, px) = p_b.c3.unwrap_or((p_b.mean, p_b.rms, p_b.max));
    let gate_power =
        pm <= GATE_POWER_MEAN_PCT && pr <= GATE_POWER_RMS_PCT && px <= GATE_POWER_MAX_PCT;
    Ok(PresetAccuracy {
        preset: preset.as_str().to_string(),
        k_openmc: setup.sp_sa.k_combined,
        sigma_k_pcm,
        n_active: setup.sp_sa.n_realizations,
        openmc_power_rel_std_max_pct: rel_std_max,
        reference_ok: sigma_k_pcm <= REF_MAX_SIGMA_K_PCM
            && setup.sp_sa.n_realizations >= REF_MIN_ACTIVE_BATCHES,
        k_bundle: solve_out.run_b.keff,
        k_ce: solve_out.run_c.keff,
        dk_total_pcm,
        drho_total_pcm: drho_pcm(setup.sp_sa.k_combined, solve_out.run_b.keff),
        drho_data_pcm: drho_pcm(solve_out.run_c.keff, solve_out.run_b.keff),
        drho_solver_pcm: drho_pcm(setup.sp_sa.k_combined, solve_out.run_c.keff),
        power_bundle: (p_b.mean, p_b.rms, p_b.max),
        power_ce: (p_c.mean, p_c.rms, p_c.max),
        power_bundle_c3: p_b.c3,
        power_ce_c3: p_c.c3,
        openmc_c3_asym_rms_pct: p_b.openmc_c3_asym_rms,
        gate_k,
        gate_power,
        updates_bundle: solve_out.run_b.updates,
        secs_bundle: solve_out.run_b.secs,
    })
}

// - structures section                                                               - //
/// CSV accumulators written by [`run_accuracy_pass`].
struct Rows {
    xs_1g: String,
    xs_groups: String,
    attribution: String,
}

/// One reactivity-effect comparison of [`run_effects`] (`CMP` deck, bundle cross sections).
#[derive(Clone, Debug)]
pub(crate) struct EffectResult {
    /// `rod_21scp`, `na_void_core` or `doppler_kd`.
    pub name: &'static str,
    /// Atome value `[pcm]` (worth, or `K_D` for Doppler).
    pub atome: f64,
    /// Same value from NEM solves on each state's CE-condensed cross sections `[pcm]` (`None`
    /// without the tallies): `ce_data - openmc` is the solver error, `atome - ce_data` the
    /// data error.
    pub ce_data: Option<f64>,
    /// `OpenMC` CE value `[pcm]`.
    pub openmc: f64,
    /// 1-sigma of [`Self::openmc`] from the two statepoints `[pcm]`.
    pub openmc_sigma: f64,
    /// `atome - openmc` `[pcm]`.
    pub abs_err: f64,
    /// `atome / openmc - 1`.
    pub rel_err: f64,
    /// Every gate of this effect met.
    pub pass: bool,
    /// Reference noise small enough to decide the gate (`sigma <= gate / 4`).
    pub reference_ok: bool,
}

// - functions section                                                                - //
/// CE-condensed region cross sections of the newest statepoint in `<openmc_dir>/<sub>`, and
/// the current-weighted `Sigma_t1` under `--sig-t1 current*`. `None` if the state has no
/// statepoint.
///
/// # Errors
/// Returns `Err` if a tally is missing or unreadable, or the condensation fails.
#[allow(
    clippy::type_complexity,
    reason = "the CE region data and its optional Sigma_t1, as run_preset builds them"
)]
fn ce_state_data(
    opts: &AccuracyPassOpts,
    sub: &str,
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<
    Option<(
        BTreeMap<usize, RegionCeXs>,
        Option<BTreeMap<usize, RegionSigT1>>,
    )>,
    String,
> {
    let dir = opts.openmc_dir.join(sub);
    let Some(sp) = resolve_preset_statepoint(Some(&dir), SpxCorePreset::Cmp, true) else {
        return Ok(None);
    };
    let load = |id: u32| -> Result<OpenMcTally, String> {
        load_openmc_tally(&sp, id)
            .map_err(|e| format!("load tally {id} of '{}': {e:?}", sp.display()))?
            .2
            .ok_or_else(|| format!("'{}' has no tally {id}", sp.display()))
    };
    let ce = condense_region_xs(
        &load(ACC_TALLY_RATES)?,
        &load(ACC_TALLY_NUSCATTER)?,
        &load(ACC_TALLY_CHI)?,
        ng,
        lut,
    )?;
    let t1 = match opts.sig_t1 {
        SigT1Mode::Flux => None,
        SigT1Mode::Current | SigT1Mode::CurrentL1 | SigT1Mode::CurrentS1 => {
            Some(current_weighted_sig_t1(&load(ACC_TALLY_CURRENT)?, ng, lut)?)
        }
    };
    Ok(Some((ce, t1)))
}

/// `xs` with the `classes` of the regions in `only` (all CE regions if `None`) replaced by
/// the CE data `ce`, plus their current-weighted `Sigma_t1` when `t1` is given and the
/// transport class is substituted (the [`run_preset`] split and attribution steps).
///
/// # Errors
/// Returns `Err` if the substitution fails.
fn substitute_ce_state(
    opts: &AccuracyPassOpts,
    xs: &MacroXsField,
    regs: &[usize],
    (ce, t1): (
        &BTreeMap<usize, RegionCeXs>,
        Option<&BTreeMap<usize, RegionSigT1>>,
    ),
    classes: XsClasses,
    only: Option<&[usize]>,
) -> Result<MacroXsField, String> {
    let xs_ce = substitute_ce_xs(xs, regs, ce, classes, only)?;
    Ok(match t1.filter(|_| classes.transport) {
        None => xs_ce,
        Some(t1) => {
            let sub: BTreeMap<usize, RegionSigT1> = t1
                .iter()
                .filter(|(r, _)| only.is_none_or(|o| o.contains(r)))
                .map(|(r, v)| (*r, v.clone()))
                .collect();
            apply_sig_t1_ce(&xs_ce, regs, ce, &sub, opts.sig_t1)
        }
    })
}

/// `--swap-regions`: one NEM solve per `--swap-modes` entry with CE data in the named regions only
/// (all classes, or the transport terms in all / resolved / unresolved groups), printing the k
/// change from the bundle run `run_b` and the remaining gap to the reference `k_ref`.
///
/// # Errors
/// Returns `Err` on an unknown region name, on a `transport-(un)resolved` mode without
/// `--sig-t1 current`, or if a substitution or solve fails.
fn run_region_swaps(
    opts: &AccuracyPassOpts,
    preset: SpxCorePreset,
    lut: SpxRegionIndices,
    (mesh, n_hex, regs): (&HexZMesh, usize, &[usize]),
    (xs_bundle, ce, t1): (
        &MacroXsField,
        &BTreeMap<usize, RegionCeXs>,
        Option<&BTreeMap<usize, RegionSigT1>>,
    ),
    (run_b, k_ref): (&NemRun, f64),
) -> Result<(), String> {
    let idx = opts
        .swap_regions
        .iter()
        .map(|n| lut_index_by_name(lut, n).ok_or_else(|| format!("unknown region '{n}'")))
        .collect::<Result<Vec<usize>, String>>()?;
    // `transport-axial`: the same reference with `Sigma_t1` from the axial current alone.
    let t1_axial: Option<BTreeMap<usize, RegionSigT1>> = t1.map(|m| {
        m.iter()
            .map(|(r, v)| {
                let axial = RegionSigT1 {
                    sig_t1: v.sig_t1_axial.clone(),
                    ..v.clone()
                };
                (*r, axial)
            })
            .collect()
    });
    for &mode in &opts.swap_modes {
        let classes = if mode == SwapMode::All {
            XsClasses::ALL
        } else {
            XsClasses {
                transport: true,
                ..XsClasses::NONE
            }
        };
        let t1_used = if mode == SwapMode::TransportAxial {
            Some(
                t1_axial
                    .as_ref()
                    .ok_or("--swap-modes transport-axial needs --sig-t1 current")?,
            )
        } else {
            t1
        };
        let mut xs_s = substitute_ce_state(
            opts,
            xs_bundle,
            regs,
            (ce, t1_used),
            classes,
            Some(&idx),
        )?;
        // The axial swap keeps the bundle where the full reference is unresolved, as
        // `transport-resolved` does, so the two differ only by the radial current.
        let keep_resolved = match mode {
            SwapMode::TransportResolved | SwapMode::TransportAxial => Some(true),
            SwapMode::TransportUnresolved => Some(false),
            SwapMode::All | SwapMode::Transport => None,
        };
        if let Some(keep_resolved) = keep_resolved {
            let t1 = t1.ok_or(
                "--swap-modes transport-(un)resolved|axial needs --sig-t1 current",
            )?;
            restore_bundle_transport(
                &mut xs_s,
                xs_bundle,
                regs,
                &idx,
                (ce, t1),
                keep_resolved,
            );
        }
        let run = solve_nem(
            mesh,
            &xs_s,
            opts.tol,
            n_hex,
            Some((&run_b.flux, run_b.keff)),
        )?;
        println!(
            "  [swap {} {}] {}: k = {:.6} -> {:.6} (drho {:+.1} pcm; Atome - OpenMC {:+.1} pcm)",
            preset.as_str(),
            mode.as_str(),
            opts.swap_regions.join("+"),
            run_b.keff,
            run.keff,
            drho_pcm(run_b.keff, run.keff),
            drho_pcm(k_ref, run.keff)
        );
    }
    Ok(())
}

/// Puts the bundle's transport terms (`Sigma_tr`, `Sigma_t2`, `D0`, `D2`) back into `xs` in the
/// cells of the `only` regions, in the groups whose current-weighted `Sigma_t1` is resolved
/// (`keep_resolved = false`) or not resolved (`keep_resolved = true`): the CE transport data
/// then stays only where the reference is (resp. is not) current-weighted.
fn restore_bundle_transport(
    xs: &mut MacroXsField,
    bundle: &MacroXsField,
    regs: &[usize],
    only: &[usize],
    (ce, t1): (&BTreeMap<usize, RegionCeXs>, &BTreeMap<usize, RegionSigT1>),
    keep_resolved: bool,
) {
    let ng = xs.n_groups;
    let mut out =
        MacroXsField::with_capacity(xs.n_states(), xs.n_cells, ng, xs.delayed_groups);
    let mut state_map: BTreeMap<(usize, Option<(usize, usize)>), u32> = BTreeMap::new();
    for (c, &r) in regs.iter().enumerate() {
        let xs_s = xs.state_of_cell(c);
        let apply = only.contains(&r);
        let key = (xs_s, apply.then(|| (bundle.state_of_cell(c), r)));
        if let Some(&new_s) = state_map.get(&key) {
            let _ = out.push_cell_state(new_s);
            continue;
        }
        let mut st = xs.extract_state(xs_s);
        if apply {
            for g in 0..ng {
                let resolved = t1
                    .get(&r)
                    .and_then(|t| t.usable(g))
                    .is_some_and(|_| ce.get(&r).is_some_and(|rx| ce_group_ok(rx, g)));
                if resolved != keep_resolved {
                    st.sig_tr[g] = bundle.sig_tr(c, g);
                    st.sig_t2[g] = bundle.sig_t2(c, g);
                    st.d0[g] = bundle.d0(c, g);
                    st.d2[g] = bundle.d2(c, g);
                }
            }
        }
        if let Ok(new_s) = out.push_state_and_cell(&st) {
            state_map.insert(key, new_s);
        }
    }
    *xs = out;
}

/// `xs` with every region's data replaced by the CE-condensed cross sections of the newest
/// statepoint in `<openmc_dir>/<sub>` (see [`ce_state_data`]). `None` if the state has no
/// statepoint.
///
/// # Errors
/// Returns `Err` if a tally is missing or unreadable, or the condensation fails.
fn ce_state_xs(
    opts: &AccuracyPassOpts,
    sub: &str,
    xs: &MacroXsField,
    regs: &[usize],
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<Option<MacroXsField>, String> {
    let Some((ce, t1)) = ce_state_data(opts, sub, ng, lut)? else {
        return Ok(None);
    };
    substitute_ce_state(opts, xs, regs, (&ce, t1.as_ref()), XsClasses::ALL, None)
        .map(Some)
}

/// One-at-a-time data attribution of one effect state: `rho` change when only one cross-section
/// class (all regions), or only one fuel-zone region (all classes), takes the state's CE data.
/// Comparing two states (e.g. the Doppler pair) locates the data error of the effect.
///
/// # Errors
/// Returns `Err` if the CE data, a substitution or a solve fails.
#[allow(
    clippy::too_many_arguments,
    reason = "one state: its bundle data, mesh and solve, and the CE reference to substitute"
)]
fn effect_state_attribution(
    opts: &AccuracyPassOpts,
    sub: &str,
    xs: &MacroXsField,
    regs: &[usize],
    ng: usize,
    lut: SpxRegionIndices,
    mesh: &HexZMesh,
    n_hex: usize,
    base: &NemRun,
) -> Result<Vec<(String, f64)>, String> {
    let Some((ce, t1)) = ce_state_data(opts, sub, ng, lut)? else {
        return Ok(Vec::new());
    };
    let data = (&ce, t1.as_ref());
    let one = |cls: XsClasses, only: Option<&[usize]>| -> Result<f64, String> {
        let x = substitute_ce_state(opts, xs, regs, data, cls, only)?;
        let run = solve_nem(mesh, &x, opts.tol, n_hex, Some((&base.flux, base.keff)))?;
        Ok(drho_pcm(base.keff, run.keff))
    };
    let mut out = Vec::new();
    for (name, cls) in [
        (
            "fission",
            XsClasses {
                fission: true,
                ..XsClasses::NONE
            },
        ),
        (
            "scatter",
            XsClasses {
                scatter: true,
                ..XsClasses::NONE
            },
        ),
        (
            "total/absorption",
            XsClasses {
                total: true,
                ..XsClasses::NONE
            },
        ),
        (
            "transport",
            XsClasses {
                transport: true,
                ..XsClasses::NONE
            },
        ),
    ] {
        out.push((format!("class {name}"), one(cls, None)?));
    }
    for (name, r) in [
        ("ic_mox", lut.ic_mox),
        ("oc_mox", lut.oc_mox),
        ("rad_blanket", lut.rad_blanket),
        ("ax_blanket", lut.ax_blanket),
    ] {
        out.push((format!("region {name}"), one(XsClasses::ALL, Some(&[r]))?));
    }
    Ok(out)
}

/// `OpenMC` k and 1-sigma of the newest statepoint in `<openmc_dir>/<sub>` (`None` if absent).
fn effect_reference(
    opts: &AccuracyPassOpts,
    sub: &str,
) -> Result<Option<(f64, f64)>, String> {
    let dir = opts.openmc_dir.join(sub);
    let Some(sp) = resolve_preset_statepoint(Some(&dir), SpxCorePreset::Cmp, true) else {
        return Ok(None);
    };
    check_deck_mode(&sp)?;
    let (k, s, _) = load_openmc_tally(&sp, 1)
        .map_err(|e| format!("load '{}': {e:?}", sp.display()))?;
    Ok(Some((k, s * 1.0e5)))
}

/// Reactivity worth `rho(k_to) - rho(k_from)` `[pcm]` and its 1-sigma from the k sigmas `[pcm]`.
fn worth_and_sigma((k1, s1): (f64, f64), (k2, s2): (f64, f64)) -> (f64, f64) {
    (drho_pcm(k1, k2), (s1 / (k1 * k1)).hypot(s2 / (k2 * k2)))
}

/// Compares Atome's `CMP` reactivity effects (Trigonal-Z NEM, bundle cross sections, the M10
/// model) with `OpenMC` CE statepoints, one sub-directory of `--openmc-dir` per state:
///
/// - **rod worth**: `cmp` (all rods out) -> `cmp_ari` (`emit-openmc-core --scp-ins 1`, the 21
///   `SCP`), gate `|rel| <= 1.8 %`;
/// - **sodium void**: `cmp` -> `cmp_void` (`--na-void core`: no sodium in the MOX active core,
///   Atome `rho_na = 0` in the `ic_mox` / `oc_mox` columns), gates `|abs| <= 47 pcm` and
///   `|rel| <= 2.6 %`;
/// - **Doppler**: `cmp_dop600` -> `cmp_dop2500` (`--t-fuel`), `K_D = drho / ln(2500 / 600)`,
///   gate `|rel| <= 3 %`. The `hom` deck heats whole fuel-zone mixtures (structure and sodium
///   included, sodium density kept at `--t-na`), so Atome heats `t_na` in the `ic_mox` /
///   `oc_mox` / blanket columns too: both codes then broaden the same nuclides.
///
/// Missing statepoints are reported as failed effects. Writes `effects.csv`.
///
/// # Errors
/// Returns `Err` if the mesh, cross sections, a solve or a present statepoint fails.
#[allow(
    clippy::too_many_lines,
    reason = "five core states solved and three effects compared in one flat sequence"
)]
fn run_effects(
    out_dir: &Path,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
) -> Result<Vec<EffectResult>, String> {
    let map = load_spx_core_map_for_preset(Some(SpxCorePreset::Cmp))?.map;
    let n_hex = map.assemblies.len();
    let ng = bundle.manifest().num_groups;
    let nz_segs = atome_kernel::axial::axial_zone_layers(opts.nz)
        .ok_or_else(|| format!("invalid nz {}", opts.nz))?;
    let (mesh, ax_kinds, _) =
        build_spx_hex_z_mesh(&map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let regs_aro = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (0.0, 0.0, 0.0))?;
    let regs_ari = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (1.0, 1.0, 0.0))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = opts.tol.eigen_tol();
    let ctx = SpxSolveCtx {
        bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd: None,
    };
    let nz = mesh.nz();
    let cph = mesh.base_2d().cells_per_hex();
    let n_cols = n_hex * nz;
    // Region of every column (index `sa * nz + iz`), as `pack_spx_macro_xs_opts` resolves it.
    let col_reg = (0..n_cols)
        .map(|idx| {
            prism_cell_index(idx % nz, idx / nz, 0, n_hex, cph).map(|c| regs_aro[c])
        })
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| "prism cell overflow".to_string())?;
    let is_mox = |r: usize| r == lut.ic_mox || r == lut.oc_mox;
    let is_fuel_zone =
        |r: usize| is_mox(r) || r == lut.rad_blanket || r == lut.ax_blanket;
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let t_fuel = vec![opts.t_fuel_k; n_cols];
    let t_na = vec![opts.t_na_k; n_cols];
    let rho = vec![rho_na; n_cols];
    let rho_void: Vec<f64> = col_reg
        .iter()
        .map(|&r| if is_mox(r) { 0.0 } else { rho_na })
        .collect();
    let t_na_fuel_zone = |t: f64| -> Vec<f64> {
        col_reg
            .iter()
            .map(|&r| if is_fuel_zone(r) { t } else { opts.t_na_k })
            .collect()
    };
    // Bundle solve of one state and, when `<openmc_dir>/<sub>` holds a statepoint, the same NEM
    // solve on that state's CE-condensed cross sections. The CE-data k splits the state's k
    // error (and every worth error) into a data part (bundle vs CE data) and a solver part (CE
    // data vs `OpenMC`), as `run_preset` does for the all-rods-out core.
    let nem_setup = NemMeshSetup::build(&mesh)
        .map_err(|e| format!("accuracy-pass effects nem setup: {e:?}"))?;
    let solve = |label: &str,
                 sub: &str,
                 regs: &[usize],
                 te: &[f64],
                 tn: &[f64],
                 rh: &[f64],
                 warm_in: Option<&NemWarmState>|
     -> Result<(NemRun, Option<f64>, NemWarmState), String> {
        let xs = pack_spx_macro_xs_opts(&ctx, regs, te, tn, rh, true)?;
        let (run, _, warm_b) = solve_nem_mode_warm(
            &mesh,
            &xs,
            TransportMode::TransportSp3,
            opts.tol,
            n_hex,
            Some(&nem_setup),
            warm_in,
        )?;
        // The CE-data solve doubles the cost of every state: `--no-attribution` skips it.
        let ce_xs = if opts.attribution {
            ce_state_xs(opts, sub, &xs, regs, ng, lut)?
        } else {
            None
        };
        let k_ce = match ce_xs {
            Some(xs_ce) => {
                let (rc, _, warm_c) = solve_nem_mode_warm(
                    &mesh,
                    &xs_ce,
                    TransportMode::TransportSp3,
                    opts.tol,
                    n_hex,
                    Some(&nem_setup),
                    Some(&warm_b),
                )?;
                drop(warm_c);
                Some(rc.keff)
            }
            None => None,
        };
        match (k_ce, effect_reference(opts, sub)?) {
            (Some(kc), Some((ko, _))) => println!(
                "  [effects] Atome {label}: k = {:.6} | CE-data k = {kc:.6} | dk {:+.1} pcm = data {:+.1} + solver {:+.1}",
                run.keff,
                drho_pcm(ko, run.keff),
                drho_pcm(kc, run.keff),
                drho_pcm(ko, kc)
            ),
            _ => println!("  [effects] Atome {label}: k = {:.6}", run.keff),
        }
        Ok((run, k_ce, warm_b))
    };
    // Worth between two CE-data solves, when both states have one.
    let ce_worth =
        |a: Option<f64>, b: Option<f64>| a.zip(b).map(|(ka, kb)| drho_pcm(ka, kb));

    let (aro, aro_ce, aro_warm) = solve(
        "ARO",
        SpxCorePreset::Cmp.as_str(),
        &regs_aro,
        &t_fuel,
        &t_na,
        &rho,
        None,
    )?;
    let mut aro_warm = Some(aro_warm);
    let mut out = Vec::new();
    let mut missing = Vec::new();
    let r_aro = effect_reference(opts, SpxCorePreset::Cmp.as_str())?;

    // Rod worth (21 SCP fully inserted).
    match (r_aro, effect_reference(opts, "cmp_ari")?) {
        (Some(e0), Some(e1)) => {
            let (ari, ari_ce, ari_warm) =
                solve("ARI", "cmp_ari", &regs_ari, &t_fuel, &t_na, &rho, None)?;
            drop(ari_warm);
            let wa = drho_pcm(aro.keff, ari.keff);
            let (wo, so) = worth_and_sigma(e0, e1);
            let rel = wa / wo - 1.0;
            out.push(EffectResult {
                name: "rod_21scp",
                atome: wa,
                ce_data: ce_worth(aro_ce, ari_ce),
                openmc: wo,
                openmc_sigma: so,
                abs_err: wa - wo,
                rel_err: rel,
                pass: rel.abs() <= GATE_ROD_REL,
                reference_ok: so <= 0.25 * GATE_ROD_REL * wo.abs(),
            });
        }
        _ => missing.push("rod_21scp (cmp, cmp_ari)"),
    }

    // Sodium void of the MOX active core.
    match (r_aro, effect_reference(opts, "cmp_void")?) {
        (Some(e0), Some(e1)) => {
            let (void, void_ce, void_warm) = solve(
                "void",
                "cmp_void",
                &regs_aro,
                &t_fuel,
                &t_na,
                &rho_void,
                aro_warm.as_ref(),
            )?;
            drop(void_warm);
            let wa = drho_pcm(aro.keff, void.keff);
            let (wo, so) = worth_and_sigma(e0, e1);
            let rel = wa / wo - 1.0;
            let gate_abs = GATE_VOID_PCM.min(GATE_VOID_REL * wo.abs());
            out.push(EffectResult {
                name: "na_void_core",
                atome: wa,
                ce_data: ce_worth(aro_ce, void_ce),
                openmc: wo,
                openmc_sigma: so,
                abs_err: wa - wo,
                rel_err: rel,
                pass: (wa - wo).abs() <= GATE_VOID_PCM && rel.abs() <= GATE_VOID_REL,
                reference_ok: so <= 0.25 * gate_abs,
            });
        }
        _ => missing.push("na_void_core (cmp, cmp_void)"),
    }

    // Doppler constant over the 600 -> 2500 K fuel swing.
    match (
        effect_reference(opts, "cmp_dop600")?,
        effect_reference(opts, "cmp_dop2500")?,
    ) {
        (Some(e0), Some(e1)) => {
            let (t_lo, t_hi) = DOPPLER_T_K;
            let ln_t = (t_hi / t_lo).ln();
            let (lo, lo_ce, lo_warm) = solve(
                "Doppler 600 K",
                "cmp_dop600",
                &regs_aro,
                &vec![t_lo; n_cols],
                &t_na_fuel_zone(t_lo),
                &rho,
                aro_warm.as_ref(),
            )?;
            drop(aro_warm.take());
            let (hi, hi_ce, hi_warm) = solve(
                "Doppler 2500 K",
                "cmp_dop2500",
                &regs_aro,
                &vec![t_hi; n_cols],
                &t_na_fuel_zone(t_hi),
                &rho,
                Some(&lo_warm),
            )?;
            drop(hi_warm);
            drop(lo_warm);
            if opts.attribution {
                let mut csv = String::from("state,step,drho_pcm\n");
                let mut xs_csv = String::from(
                    "state,region,quantity,group,bundle,ce,rel_diff_pct,flux_frac\n",
                );
                let mut rows: Vec<Vec<(String, f64)>> = Vec::new();
                for (label, sub, t, run) in [
                    ("600K", "cmp_dop600", t_lo, &lo),
                    ("2500K", "cmp_dop2500", t_hi, &hi),
                ] {
                    let xs = pack_spx_macro_xs_opts(
                        &ctx,
                        &regs_aro,
                        &vec![t; n_cols],
                        &t_na_fuel_zone(t),
                        &rho,
                        true,
                    )?;
                    if let Some((ce, _)) = ce_state_data(opts, sub, ng, lut)? {
                        for (name, r) in [("ic_mox", lut.ic_mox), ("oc_mox", lut.oc_mox)]
                        {
                            let (Some(c), Some(rx)) =
                                (regs_aro.iter().position(|&q| q == r), ce.get(&r))
                            else {
                                continue;
                            };
                            let fsum: f64 = rx.flux.iter().sum();
                            for (q, vb, vc) in [
                                ("sig_t", xs.cell_sig_t(c), &rx.sig_t[..]),
                                ("sig_a", xs.cell_sig_a(c), &rx.sig_a[..]),
                                ("nu_sig_f", xs.cell_nu_sig_f(c), &rx.nu_sig_f[..]),
                            ] {
                                for g in 0..ng {
                                    let rel = if vc[g].abs() > 0.0 {
                                        100.0 * (vb[g] / vc[g] - 1.0)
                                    } else {
                                        f64::NAN
                                    };
                                    let _ = writeln!(
                                        xs_csv,
                                        "{label},{name},{q},{g},{:.8e},{:.8e},{rel:.4},{:.4e}",
                                        vb[g],
                                        vc[g],
                                        rx.flux[g] / fsum
                                    );
                                }
                            }
                        }
                    }
                    let steps = effect_state_attribution(
                        opts, sub, &xs, &regs_aro, ng, lut, &mesh, n_hex, run,
                    )?;
                    for (step, d) in &steps {
                        let _ = writeln!(csv, "{label},{step},{d:.3}");
                    }
                    rows.push(steps);
                }
                println!(
                    "  [effects] Doppler data attribution (one at a time, pcm: 600 K | 2500 K | K_D share):"
                );
                if let [a, b] = rows.as_slice() {
                    for ((step, d0), (_, d1)) in a.iter().zip(b) {
                        println!(
                            "    {step:24} {d0:+8.1} | {d1:+8.1} | {:+7.1}",
                            (d1 - d0) / ln_t
                        );
                    }
                }
                fs::write(out_dir.join("doppler_attribution.csv"), csv)
                    .map_err(|e| format!("write doppler_attribution.csv: {e}"))?;
                fs::write(out_dir.join("doppler_xs_groups.csv"), xs_csv)
                    .map_err(|e| format!("write doppler_xs_groups.csv: {e}"))?;
            }
            let kd_a = drho_pcm(lo.keff, hi.keff) / ln_t;
            let (wo, so) = worth_and_sigma(e0, e1);
            let (kd_o, kd_s) = (wo / ln_t, so / ln_t);
            let rel = kd_a / kd_o - 1.0;
            out.push(EffectResult {
                name: "doppler_kd",
                atome: kd_a,
                ce_data: ce_worth(lo_ce, hi_ce).map(|w| w / ln_t),
                openmc: kd_o,
                openmc_sigma: kd_s,
                abs_err: kd_a - kd_o,
                rel_err: rel,
                pass: rel.abs() <= GATE_KD_REL,
                reference_ok: kd_s <= 0.25 * GATE_KD_REL * kd_o.abs(),
            });
        }
        _ => missing.push("doppler_kd (cmp_dop600, cmp_dop2500)"),
    }

    let mut csv = String::from(
        "effect,atome_pcm,openmc_pcm,openmc_sigma_pcm,abs_err_pcm,rel_err_pct,pass,reference_ok,\
         ce_data_pcm,solver_err_pcm,data_err_pcm\n",
    );
    println!("\n=== CMP reactivity effects: Atome NEM (bundle) vs OpenMC CE ===");
    for e in &out {
        let split = e.ce_data.map_or_else(
            || ",,".to_string(),
            |c| format!("{c:.3},{:.3},{:.3}", c - e.openmc, e.atome - c),
        );
        let _ = writeln!(
            csv,
            "{},{:.3},{:.3},{:.3},{:.3},{:.4},{},{},{split}",
            e.name,
            e.atome,
            e.openmc,
            e.openmc_sigma,
            e.abs_err,
            100.0 * e.rel_err,
            e.pass,
            e.reference_ok
        );
        println!(
            "  {:13} Atome {:+10.1} | OpenMC {:+10.1} +/- {:5.1} pcm | err {:+7.1} pcm ({:+.2} %) -> {}{}",
            e.name,
            e.atome,
            e.openmc,
            e.openmc_sigma,
            e.abs_err,
            100.0 * e.rel_err,
            verdict(e.pass),
            if e.reference_ok {
                ""
            } else {
                "  [reference too noisy to decide the gate]"
            }
        );
        if let Some(c) = e.ce_data {
            println!(
                "  {:13} CE data {:+8.1} pcm -> solver err {:+7.1} pcm ({:+.2} %), data err {:+7.1} pcm",
                "",
                c,
                c - e.openmc,
                100.0 * (c / e.openmc - 1.0),
                e.atome - c
            );
        }
    }
    for m in &missing {
        println!("  {m}: no OpenMC statepoint, effect not evaluated");
    }
    fs::write(out_dir.join("effects.csv"), csv)
        .map_err(|e| format!("write effects.csv: {e}"))?;
    if !missing.is_empty() {
        return Err(format!("missing reference states: {}", missing.join("; ")));
    }
    Ok(out)
}

/// Runs the accuracy pass over `opts.presets` and writes `accuracy_summary.csv`,
/// `accuracy_report.txt`, `xs_diff_1g.csv`, `xs_diff_groups.csv`, `attribution.csv` and the
/// per-preset power maps under `out_dir`.
///
/// # Errors
/// Returns `Err` if the bundle, a statepoint or its tallies are missing or a solve fails.
pub(crate) fn run_accuracy_pass(
    out_dir: &Path,
    opts: &AccuracyPassOpts,
) -> Result<AccuracySummary, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir '{}': {e}", out_dir.display()))?;
    let bundle = match &opts.bundle_dir {
        Some(dir) => {
            atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?
        }
        None => build_builtin_spx_v15_bundle()?,
    };
    let lut = resolve_spx_region_indices(&bundle)?;
    let single = opts.presets.len() == 1;
    let mut rows = Rows {
        xs_1g: String::from("preset,region,quantity,bundle_1g,ce_1g,rel_diff_pct\n"),
        xs_groups: String::from(
            "preset,region,quantity,group,bundle,ce,rel_diff_pct,ce_flux_rel_std\n",
        ),
        attribution: String::from("preset,kind,step,drho_pcm\n"),
    };
    let mut failed_steps: Vec<String> = Vec::new();
    let mut presets = Vec::with_capacity(opts.presets.len());
    for &preset in &opts.presets {
        let Some(sp) = resolve_preset_statepoint(Some(&opts.openmc_dir), preset, single)
        else {
            let msg = format!(
                "no statepoint for preset '{}' under '{}'",
                preset.as_str(),
                opts.openmc_dir.display()
            );
            eprintln!("accuracy-pass [{}] FAIL (error): {msg}", preset.as_str());
            failed_steps.push(format!("{}: {msg}", preset.as_str()));
            continue;
        };
        match run_preset(out_dir, preset, &bundle, lut, opts, &sp, &mut rows) {
            Ok(p) => presets.push(p),
            Err(msg) => {
                eprintln!("accuracy-pass [{}] FAIL (error): {msg}", preset.as_str());
                failed_steps.push(format!("{}: {msg}", preset.as_str()));
            }
        }
    }
    let effects = if opts.effects {
        match run_effects(out_dir, &bundle, lut, opts) {
            Ok(e) => e,
            Err(msg) => {
                eprintln!("accuracy-pass [effects] FAIL (error): {msg}");
                failed_steps.push(format!("effects: {msg}"));
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    let summary = AccuracySummary {
        presets,
        effects,
        errors: failed_steps,
        wall_time_s: t0.elapsed().as_secs_f64(),
    };
    write_outputs(
        out_dir,
        opts,
        bundle.manifest().library_id.as_str(),
        &summary,
        &rows,
    )?;
    Ok(summary)
}

/// Formats a boolean gate outcome as `"PASS"` or `"FAIL"`.
fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

/// Writes `accuracy_pass.csv`, `accuracy_report.txt`, and per-preset attribution CSVs into `out_dir`.
fn write_outputs(
    out_dir: &Path,
    opts: &AccuracyPassOpts,
    library_id: &str,
    s: &AccuracySummary,
    rows: &Rows,
) -> Result<(), String> {
    let mut csv = String::from(
        "preset,k_openmc,sigma_k_pcm,n_active,openmc_power_rel_std_max_pct,reference_ok,k_bundle,k_ce,dk_total_pcm,drho_total_pcm,drho_data_pcm,drho_solver_pcm,power_mean_pct,power_rms_pct,power_max_pct,ce_power_mean_pct,ce_power_rms_pct,ce_power_max_pct,gate_k,gate_power,nem_updates,nem_secs,c3_power_mean_pct,c3_power_rms_pct,c3_power_max_pct,openmc_c3_asym_rms_pct\n",
    );
    let mut rep = format!(
        "ATOME M10 Feat 1 accuracy pass: Trigonal-Z NEM vs OpenMC CE (hom decks)\n\
         =======================================================================\n\
         Library : {library_id}\n\
         Mesh    : {:?} x {} planes | NEM tier {} (k <= {:e}, D_hat <= {:e})\n\
         Gates   : |dk| <= {GATE_K_PCM} pcm; fissile assembly power mean <= {GATE_POWER_MEAN_PCT}%, RMS <= {GATE_POWER_RMS_PCT}%, max <= {GATE_POWER_MAX_PCT}%\n\
         \x20         power against the C3-folded OpenMC reference when the core map and Atome's powers are C3-symmetric\n\
         Reference spec: sigma_k <= {REF_MAX_SIGMA_K_PCM} pcm and >= {REF_MIN_ACTIVE_BATCHES} active batches\n\
         Data error   = rho(k_bundle) - rho(k_ce): bundle 33G cross sections vs OpenMC-condensed ones\n\
         Solver error = rho(k_ce) - rho(k_openmc): SP3 NEM with OpenMC's own 33G cross sections\n\n",
        opts.subdivision,
        opts.nz,
        opts.tol.as_str(),
        opts.tol.eigen_tol().k_tol,
        opts.tol.d_hat_tol()
    );
    for p in &s.presets {
        let _ = writeln!(
            csv,
            "{},{:.8},{:.2},{},{:.3},{},{:.8},{:.8},{:.2},{:.2},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{:.2},{:.4},{:.4},{:.4},{:.4}",
            p.preset,
            p.k_openmc,
            p.sigma_k_pcm,
            p.n_active,
            p.openmc_power_rel_std_max_pct,
            p.reference_ok,
            p.k_bundle,
            p.k_ce,
            p.dk_total_pcm,
            p.drho_total_pcm,
            p.drho_data_pcm,
            p.drho_solver_pcm,
            p.power_bundle.0,
            p.power_bundle.1,
            p.power_bundle.2,
            p.power_ce.0,
            p.power_ce.1,
            p.power_ce.2,
            p.gate_k,
            p.gate_power,
            p.updates_bundle,
            p.secs_bundle,
            p.power_bundle_c3.map_or(f64::NAN, |c| c.0),
            p.power_bundle_c3.map_or(f64::NAN, |c| c.1),
            p.power_bundle_c3.map_or(f64::NAN, |c| c.2),
            p.openmc_c3_asym_rms_pct
        );
        let _ = write!(
            rep,
            "[{}] reference k={:.6} +/- {:.1} pcm ({} active, max MOX power sigma {:.2}%){}\n\
             \x20 Atome bundle XS : k={:.6} dk={:+.1} pcm  power mean/RMS/max {:.2}/{:.2}/{:.2}%  -> k {} | power {}\n\
             \x20 Atome CE XS     : k={:.6}               power mean/RMS/max {:.2}/{:.2}/{:.2}%\n\
             \x20 drho total {:+.1} pcm = data {:+.1} + solver {:+.1}\n{}",
            p.preset,
            p.k_openmc,
            p.sigma_k_pcm,
            p.n_active,
            p.openmc_power_rel_std_max_pct,
            if p.reference_ok {
                ""
            } else {
                "  [reference below Feat 1 spec: provisional]"
            },
            p.k_bundle,
            p.dk_total_pcm,
            p.power_bundle.0,
            p.power_bundle.1,
            p.power_bundle.2,
            verdict(p.gate_k),
            verdict(p.gate_power),
            p.k_ce,
            p.power_ce.0,
            p.power_ce.1,
            p.power_ce.2,
            p.drho_total_pcm,
            p.drho_data_pcm,
            p.drho_solver_pcm,
            match (p.power_bundle_c3, p.power_ce_c3) {
                (Some(b), Some(c)) => format!(
                    "  C3-folded power (gate basis): bundle {:.2}/{:.2}/{:.2}% | CE XS {:.2}/{:.2}/{:.2}% | OpenMC C3 tilt RMS {:.2}%\n",
                    b.0, b.1, b.2, c.0, c.1, c.2, p.openmc_c3_asym_rms_pct
                ),
                _ =>
                    String::from("  (core not C3-symmetric: power gate on raw values)\n"),
            }
        );
    }
    for err in &s.errors {
        let _ = writeln!(rep, "[ERROR] {err}");
    }
    let _ = writeln!(
        rep,
        "\nOverall: {} ({:.1} s). Attribution: attribution.csv; cross sections: xs_diff_1g.csv, xs_diff_groups.csv.",
        verdict(s.passes()),
        s.wall_time_s
    );
    for (name, body) in [
        ("accuracy_summary.csv", csv.as_str()),
        ("accuracy_report.txt", rep.as_str()),
        ("xs_diff_1g.csv", rows.xs_1g.as_str()),
        ("xs_diff_groups.csv", rows.xs_groups.as_str()),
        ("attribution.csv", rows.attribution.as_str()),
    ] {
        fs::write(out_dir.join(name), body).map_err(|e| format!("write {name}: {e}"))?;
    }
    Ok(())
}

// - constants section                                                                - //
/// Usage string printed by `atome-cli accuracy-pass` on missing or invalid arguments.
const ACCURACY_USAGE: &str = "usage: atome-cli accuracy-pass <out_dir> --openmc-dir <dir> [--presets cmp,c1d,nominal|all] [--bundle <dir>] [--t-fuel <K>] [--t-na <K>] [--subdivision hex1|tri1|tri2 (default tri2)] [--nz N] [--tol precision|basic] [--no-attribution] [--solver-diag] [--ce-only] [--solver nem|sn] [--sn-quad s4|s6|s8|cl2x12|cl3x12|cl4x12] [--sn-scatter p0|p1|p3] [--legendre-fixup] [--aniso-part all|diag|offdiag] [--sig-t1 flux|current|current-l1] [--effects] [--swap-regions r1,r2] [--swap-modes all|transport|transport-resolved|transport-unresolved|transport-axial,...] [--mesh-sph] [--mesh-sph-save <path>] [--mesh-sph-from <path>]";

// - functions section                                                                - //
/// Parses `atome-cli accuracy-pass` CLI flags into `(out_dir, AccuracyPassOpts)`.
#[allow(
    clippy::too_many_lines,
    reason = "flat CLI flag match, one arm per accuracy-pass option"
)]
fn parse_accuracy_args(args: &[String]) -> Result<(PathBuf, AccuracyPassOpts), String> {
    let out = PathBuf::from(args.get(2).ok_or(ACCURACY_USAGE)?);
    let mut o = AccuracyPassOpts::default();
    let mut openmc_set = false;
    let mut i = 3_usize;
    let val = |i: usize, flag: &str| -> Result<&String, String> {
        args.get(i + 1)
            .ok_or_else(|| format!("{flag} requires a value\n{ACCURACY_USAGE}"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--openmc-dir" => {
                o.openmc_dir = PathBuf::from(val(i, "--openmc-dir")?);
                openmc_set = true;
            }
            "--bundle" => {
                o.bundle_dir = Some(PathBuf::from(val(i, "--bundle")?));
            }
            "--presets" | "--preset" => {
                o.presets = parse_presets_arg(val(i, "--presets")?)?;
            }
            "--t-fuel" => {
                o.t_fuel_k = val(i, "--t-fuel")?
                    .parse()
                    .map_err(|_| "invalid --t-fuel".to_string())?;
            }
            "--t-na" => {
                o.t_na_k = val(i, "--t-na")?
                    .parse()
                    .map_err(|_| "invalid --t-na".to_string())?;
            }
            "--subdivision" => {
                o.subdivision = match val(i, "--subdivision")?.as_str() {
                    "hex1" => HexSubdivision::Hex1,
                    "tri1" => HexSubdivision::Tri(1),
                    "tri2" => HexSubdivision::Tri(2),
                    other => {
                        return Err(format!(
                            "unknown --subdivision '{other}' (hex1 | tri1 | tri2)"
                        ));
                    }
                };
            }
            "--nz" => {
                o.nz = val(i, "--nz")?
                    .parse()
                    .map_err(|_| "invalid --nz".to_string())?;
            }
            "--tol" => o.tol = SolverTolTier::parse(val(i, "--tol")?)?,
            "--no-attribution" => {
                o.attribution = false;
                i += 1;
                continue;
            }
            "--solver-diag" => {
                o.solver_diag = true;
                i += 1;
                continue;
            }
            "--ce-only" => {
                o.ce_only = true;
                i += 1;
                continue;
            }
            "--legendre-fixup" => {
                o.legendre_fixup = true;
                i += 1;
                continue;
            }
            "--effects" => {
                o.effects = true;
                i += 1;
                continue;
            }
            "--swap-regions" => {
                o.swap_regions = val(i, "--swap-regions")?
                    .split(',')
                    .map(|r| r.trim().to_string())
                    .filter(|r| !r.is_empty())
                    .collect();
            }
            "--swap-modes" => {
                o.swap_modes = val(i, "--swap-modes")?
                    .split(',')
                    .map(|m| SwapMode::parse(m.trim()))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--sig-t1" => {
                o.sig_t1 = match val(i, "--sig-t1")?.as_str() {
                    "flux" => SigT1Mode::Flux,
                    "current" => SigT1Mode::Current,
                    "current-l1" => SigT1Mode::CurrentL1,
                    "current-s1" => SigT1Mode::CurrentS1,
                    other => {
                        return Err(format!(
                            "unknown --sig-t1 '{other}' (flux | current | current-l1 | current-s1)"
                        ));
                    }
                };
            }
            "--aniso-part" => {
                o.aniso_part = match val(i, "--aniso-part")?.as_str() {
                    "all" => AnisoPart::All,
                    "diag" => AnisoPart::Diag,
                    "offdiag" => AnisoPart::OffDiag,
                    other => {
                        return Err(format!(
                            "unknown --aniso-part '{other}' (all | diag | offdiag)"
                        ));
                    }
                };
            }
            "--solver" => {
                o.solver_kind = match val(i, "--solver")?.as_str() {
                    "nem" => AccuracySolverKind::Nem,
                    "sn" => AccuracySolverKind::Sn,
                    "fvm" => AccuracySolverKind::Fvm,
                    other => {
                        return Err(format!(
                            "unknown --solver '{other}' (nem | sn | fvm)"
                        ));
                    }
                };
            }
            "--sn-quad" => {
                o.sn_quad = match val(i, "--sn-quad")?.as_str() {
                    "s4" => SnQuadrature::LevelSymmetric(4),
                    "s6" => SnQuadrature::LevelSymmetric(6),
                    "s8" => SnQuadrature::LevelSymmetric(8),
                    "cl2x12" => SnQuadrature::ChebyshevLegendre {
                        n_polar_half: 2,
                        n_azim: 12,
                    },
                    "cl3x12" => SnQuadrature::ChebyshevLegendre {
                        n_polar_half: 3,
                        n_azim: 12,
                    },
                    "cl4x12" => SnQuadrature::ChebyshevLegendre {
                        n_polar_half: 4,
                        n_azim: 12,
                    },
                    other => {
                        return Err(format!(
                            "unknown --sn-quad '{other}' (s4|s6|s8|cl2x12|cl3x12|cl4x12)"
                        ));
                    }
                };
            }
            "--sn-scatter" => {
                o.sn_scatter = match val(i, "--sn-scatter")?.as_str() {
                    "p0" => SnScatterOrder::P0Transport,
                    "p1" => SnScatterOrder::P1,
                    "p3" => SnScatterOrder::P3,
                    other => {
                        return Err(format!("unknown --sn-scatter '{other}' (p0|p1|p3)"));
                    }
                };
            }
            "--mesh-sph" => {
                o.mesh_sph = true;
                i += 1;
                continue;
            }
            "--mesh-sph-save" => {
                o.mesh_sph_save = Some(PathBuf::from(val(i, "--mesh-sph-save")?));
            }
            "--mesh-sph-from" => {
                o.mesh_sph_from = Some(PathBuf::from(val(i, "--mesh-sph-from")?));
            }
            other => {
                return Err(format!(
                    "unknown accuracy-pass flag '{other}'\n{ACCURACY_USAGE}"
                ));
            }
        }
        i += 2;
    }
    if !openmc_set {
        return Err(format!("--openmc-dir is required\n{ACCURACY_USAGE}"));
    }
    if o.presets.is_empty() {
        return Err("at least one preset is required".to_string());
    }
    Ok((out, o))
}

/// CLI entry point of `accuracy-pass`: exits `0` when every Feat 1 gate measured passes, `3` when
/// the run completed but a gate failed, `1` on error and `2` on bad arguments.
pub(crate) fn dispatch_accuracy_pass(args: &[String]) -> ExitCode {
    let (out, opts) = match parse_accuracy_args(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("accuracy-pass argument error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_accuracy_pass(&out, &opts) {
        Ok(s) => {
            for p in &s.presets {
                println!(
                    "accuracy-pass [{}] {}: OpenMC k={:.6}+/-{:.1}pcm | Atome k={:.6} dk={:+.1}pcm (data {:+.1}, solver {:+.1}) | power mean/RMS/max {:.2}/{:.2}/{:.2}%{}{}",
                    p.preset,
                    verdict(p.passes()),
                    p.k_openmc,
                    p.sigma_k_pcm,
                    p.k_bundle,
                    p.dk_total_pcm,
                    p.drho_data_pcm,
                    p.drho_solver_pcm,
                    p.power_bundle.0,
                    p.power_bundle.1,
                    p.power_bundle.2,
                    p.power_bundle_c3.map_or(String::new(), |c| format!(
                        " (C3-folded {:.2}/{:.2}/{:.2}%)",
                        c.0, c.1, c.2
                    )),
                    if p.reference_ok {
                        ""
                    } else {
                        " [provisional reference]"
                    }
                );
            }
            for err in &s.errors {
                eprintln!("accuracy-pass ERROR: {err}");
            }
            println!(
                "accuracy-pass report -> {}",
                out.join("accuracy_report.txt").display()
            );
            if s.passes() {
                ExitCode::SUCCESS
            } else if !s.errors.is_empty() {
                ExitCode::from(1)
            } else {
                ExitCode::from(3)
            }
        }
        Err(e) => {
            eprintln!("accuracy-pass error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use atome_data::CsrMatrixF64;

    use super::*;
    use crate::validation::ce_condense::{
        N_LEGENDRE, dense_to_csr, fix_legendre_nonnegative,
    };
    use crate::validation::openmc_decks::ACC_SH_BINS;

    #[test]
    fn legendre_fixup_caps_p1_and_keeps_positive_series() {
        // ng = 2, P1 only: [l][dst * ng + src]. Entry (0,0): mild (c1 = 0.2), entry (1,0):
        // forward-peaked (c1 = 0.6 > 1/3), entry (0,1): a0 = 0 with a stray P1 moment.
        let mut t = vec![vec![1.0, 0.0, 2.0, 0.5], vec![0.2, 0.1, 1.2, 0.05]];
        let (n, w) = fix_legendre_nonnegative(&mut t, 2);
        assert_eq!(n, 2);
        assert!((t[1][0] - 0.2).abs() < 1e-15, "mild entry untouched");
        assert!(
            (t[1][2] / 2.0 - 1.0 / 3.0).abs() < 1e-12,
            "P1 capped at a1/a0 = 1/3"
        );
        assert!(t[1][1].abs() < 1e-300, "a0 = 0 entry loses its P1 moment");
        assert!((t[1][3] - 0.05).abs() < 1e-15);
        assert!((w - 2.0 / 3.5).abs() < 1e-12);
    }

    #[test]
    fn current_weighted_sig_t1_recovers_ratio_of_sums_and_skips_current_nulls() {
        // 2 mesh bins, 2 groups; only material 0 (ic_mox) carries flux. Energy bin e -> Atome
        // group 1 - e. True Sigma_t1 = 0.8 / 0.6 (groups 0 / 1), Sigma_t0 = 1.0 / 0.7.
        let ng = 2;
        let n_mat = HOM_MATERIAL_REGIONS.len();
        let n_mesh = 2;
        let t1_true = [0.8, 0.6];
        let t0_true = [1.0, 0.7];
        // J per (mesh bin, Y_1m), same in both groups: opposite signs across bins; (bin 1, m = 3)
        // is an unresolved current null (|J_tot| = 0.02 < 3 sigma_tot), skipped.
        let j = |cell: usize, sh: usize| match (cell, sh) {
            (0, 1) => 2.0,
            (0, 2) => -1.0,
            (0, 3) => 0.5,
            (1, 1) => -3.0,
            (1, 2) => 1.5,
            _ => 0.01,
        };
        let n_bins = n_mat * n_mesh * ng * ACC_SH_BINS;
        let mut cur = tally(n_bins, 2, |b, sc| {
            let sh = b % ACC_SH_BINS;
            let e = (b / ACC_SH_BINS) % ng;
            let cell = (b / (ACC_SH_BINS * ng)) % n_mesh;
            let m = b / (ACC_SH_BINS * ng * n_mesh);
            if m != 0 {
                return 0.0;
            }
            let g = ng - 1 - e;
            let (flux, sig) = if sh == 0 {
                (10.0, t0_true[g])
            } else if (cell, sh) == (1, 3) {
                // Current null: wrong ratio, must be skipped by the 3-sigma cut on J_tot.
                (j(cell, sh), 5.0)
            } else {
                (j(cell, sh), t1_true[g])
            };
            if sc == 0 { flux } else { flux * sig }
        });
        for b in 0..n_bins {
            if b % ACC_SH_BINS == 3 && (b / (ACC_SH_BINS * ng)) % n_mesh == 1 {
                cur.stds[b * 2] = 0.1; // |J| = 0.01 < 3 sigma
            }
        }
        let out = current_weighted_sig_t1(&cur, ng, lut()).unwrap();
        let ic = &out[&0];
        for (g, &t1) in t1_true.iter().enumerate() {
            assert!((ic.sig_t1[g] - t1).abs() < 1e-12, "g{g}: {}", ic.sig_t1[g]);
            assert!((ic.coherence[g] - 1.0).abs() < 1e-12);
            assert!((ic.usable(g).unwrap() - t1 / ic.sig_t0[g]).abs() < 1e-12);
            // Axial = Y10 (bin 2) alone, radial = bins 1 and 3; both carry t1 here. Radial share
            // of sum s J: (2 + 3 + 0.5) / (2 + 1 + 0.5 + 3 + 1.5).
            assert!((ic.sig_t1_axial[g] - t1).abs() < 1e-12);
            assert!((ic.sig_t1_radial[g] - t1).abs() < 1e-12);
            assert!((ic.radial_share[g] - 5.5 / 8.0).abs() < 1e-12);
        }
        // Y00: flux 10 per mesh bin, total 10 * Sigma_t0 -> ratio Sigma_t0.
        assert!((ic.sig_t0[0] - 1.0).abs() < 1e-12 && (ic.sig_t0[1] - 0.7).abs() < 1e-12);
        // A region with no flux has no usable group.
        assert!(out[&1].usable(0).is_none());
        // Wrong bin count is rejected.
        assert!(
            current_weighted_sig_t1(&tally(n_bins + 1, 2, |_, _| 0.0), ng, lut())
                .is_err()
        );
    }

    #[test]
    fn c3_folded_power_cancels_a_reference_tilt_on_the_cmp_map() {
        let map = load_spx_core_map_for_preset(Some(SpxCorePreset::Cmp))
            .unwrap()
            .map;
        let orbits = c3_orbits(&map).expect("CMP core map is C3-symmetric");
        let is_mox = |z: AssemblyZone| {
            matches!(z, AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox)
        };
        let atome: Vec<f64> = map
            .assemblies
            .iter()
            .map(|sa| if is_mox(sa.zone) { 1.0 } else { 0.0 })
            .collect();
        // Reference tilt with zero sum over every 120-degree orbit: folding must remove it.
        let w = |i: usize| usize_to_f64(i % 7);
        let openmc: Vec<f64> = (0..map.assemblies.len())
            .map(|i| {
                let [i1, i2] = orbits[i];
                atome[i] * (1.0 + 0.01 * (w(i) - (w(i) + w(i1) + w(i2)) / 3.0))
            })
            .collect();
        let dir = std::env::temp_dir().join("atome_acc_c3_fold_test");
        let pm = power_metrics(&dir, SpxCorePreset::Cmp, &map, &atome, &openmc).unwrap();
        let (mean, rms, max) = pm.c3.expect("folded metrics on a symmetric core");
        assert!(pm.max > 1.0, "raw comparison sees the tilt: {}", pm.max);
        assert!(
            mean < 1e-9 && rms < 1e-9 && max < 1e-9,
            "{mean} {rms} {max}"
        );
        assert!(pm.openmc_c3_asym_rms > 0.5);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn worth_and_sigma_is_reactivity_difference_with_quadrature_sigma() {
        // ARO 1.04 +/- 10 pcm -> ARI 0.96 +/- 20 pcm.
        let (w, s) = worth_and_sigma((1.04, 10.0), (0.96, 20.0));
        let expected_w = (1.0 / 1.04 - 1.0 / 0.96) * 1.0e5;
        assert!((w - expected_w).abs() < 1e-9 && w < 0.0, "{w}");
        let expected_s = (10.0 / (1.04_f64 * 1.04)).hypot(20.0 / (0.96_f64 * 0.96));
        assert!((s - expected_s).abs() < 1e-12, "{s}");
        assert!(
            GATE_ROD_REL > 0.0 && GATE_VOID_PCM > 0.0 && DOPPLER_T_K.1 > DOPPLER_T_K.0
        );
    }

    fn lut() -> SpxRegionIndices {
        SpxRegionIndices {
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
        }
    }

    fn tally(
        n_bins: usize,
        n_scores: usize,
        f: impl Fn(usize, usize) -> f64,
    ) -> OpenMcTally {
        let mut means = Vec::with_capacity(n_bins * n_scores);
        for b in 0..n_bins {
            for s in 0..n_scores {
                means.push(f(b, s));
            }
        }
        OpenMcTally {
            n_realizations: 600,
            n_bins,
            n_scores,
            stds: vec![0.0; means.len()],
            means,
        }
    }

    #[test]
    fn condense_reverses_energy_order_merges_shared_regions_and_normalizes_chi() {
        let ng = 3;
        let n_mat = HOM_MATERIAL_REGIONS.len();
        // flux 1 + material id in every bin; rates proportional to (energy bin + 1).
        let rates = tally(n_mat * ng, 6, |b, s| {
            let (m, e) = (b / ng, b % ng);
            if s == 0 {
                1.0 + usize_to_f64(m)
            } else {
                (1.0 + usize_to_f64(m)) * usize_to_f64(e + 1) * usize_to_f64(s)
            }
        });
        // Only in-group P0 scatter, value 0.1 * flux.
        let scat = tally(n_mat * ng * ng * N_LEGENDRE, 1, |b, _| {
            let l = b % N_LEGENDRE;
            let eo = (b / N_LEGENDRE) % ng;
            let e = (b / (N_LEGENDRE * ng)) % ng;
            let m = b / (N_LEGENDRE * ng * ng);
            if l == 0 && eo == e {
                0.1 * (1.0 + usize_to_f64(m))
            } else {
                0.0
            }
        });
        // Fission emission only in the highest-energy bin (Atome group 0).
        let chi = tally(
            n_mat * ng,
            1,
            |b, _| if b % ng == ng - 1 { 2.0 } else { 0.0 },
        );
        let ce = condense_region_xs(&rates, &scat, &chi, ng, lut()).unwrap();
        // 11 materials map to 10 regions (dimep_dil + neutron_guide share region 7).
        assert_eq!(ce.len(), 10);
        let r0 = &ce[&0];
        // Energy bin e -> Atome group ng-1-e; sig_t = rate(score 1)/flux = (e+1).
        assert!((r0.sig_t[0] - 3.0).abs() < 1e-12);
        assert!((r0.sig_t[2] - 1.0).abs() < 1e-12);
        assert!((r0.s0[0] - 0.1).abs() < 1e-12);
        assert!((r0.chi[0] - 1.0).abs() < 1e-12 && r0.chi[1].abs() < 1e-15);
        // Region 7 combines materials 8 and 9 (flux 8 + 9): ratios stay (e+1).
        let r7 = &ce[&7];
        assert!((r7.flux[0] - 17.0).abs() < 1e-12);
        assert!((r7.sig_a[1] - 2.0 * 2.0).abs() < 1e-12);
    }

    #[test]
    fn substitute_identity_and_class_selection() {
        let ng = 2;
        let nc = 2;
        let s0 = dense_to_csr(&[0.5, 0.0, 0.2, 0.6], ng).unwrap();
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![1.0; nc * ng],
                sig_tr: vec![0.9; nc * ng],
                sig_t2: vec![1.0; nc * ng],
                d0: vec![0.37; nc * ng],
                d2: vec![0.25; nc * ng],
                sig_a: vec![0.1; nc * ng],
                nu_sig_f: vec![0.2; nc * ng],
                kappa_prompt_sig_f: vec![1.0e-11; nc * ng],
                kappa_decay_sig_f: vec![0.0; nc * ng],
                chi: vec![1.0, 0.0, 1.0, 0.0],
                chi_p: vec![1.0, 0.0, 1.0, 0.0],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1.0e-9; nc * ng],
                sig_s0: {
                    let s0 = std::sync::Arc::new(s0);
                    vec![s0.clone(), s0]
                },
            },
        )
        .unwrap();
        let rx = RegionCeXs {
            flux: vec![1.0; ng],
            flux_rel_std: vec![0.0; ng],
            sig_t: vec![2.0; ng],
            sig_a: vec![0.3; ng],
            sig_f: vec![0.1; ng],
            nu_sig_f: vec![0.4; ng],
            inv_vel: vec![2.0e-9; ng],
            s0: vec![1.0, 0.0, 0.5, 1.2],
            s1: vec![0.0; ng * ng],
            s2: vec![0.0; ng * ng],
            s3: vec![0.0; ng * ng],
            s1_out: vec![0.5; ng],
            s2_diag: vec![0.1; ng],
            s3_diag: vec![0.05; ng],
            chi: vec![0.9, 0.1],
            tot_flux: 0.0,
            tot_abs: 0.0,
            tot_nufiss: 0.0,
            tot_net_mult: 0.0,
        };
        let ce: BTreeMap<usize, RegionCeXs> = [(1_usize, rx)].into_iter().collect();
        let regs = vec![0_usize, 1];
        let none = substitute_ce_xs(&xs, &regs, &ce, XsClasses::NONE, None).unwrap();
        assert_eq!(
            none.expand_state_array(none.state_sig_t(), ng),
            xs.expand_state_array(xs.state_sig_t(), ng)
        );
        let fis = substitute_ce_xs(
            &xs,
            &regs,
            &ce,
            XsClasses {
                fission: true,
                ..XsClasses::NONE
            },
            None,
        )
        .unwrap();
        // Cell 0 is region 0 (absent from `ce`): untouched; cell 1 gets nu_sig_f, chi, kappa x2.
        assert!(
            (fis.nu_sig_f(0, 0) - 0.2).abs() < 1e-15
                && (fis.nu_sig_f(1, 0) - 0.4).abs() < 1e-15
        );
        assert!((fis.kappa_prompt_sig_f(1, 0) - 2.0e-11).abs() < 1e-24);
        assert!((fis.chi(1, 0) - 0.9).abs() < 1e-15);
        assert_eq!(
            fis.expand_state_array(fis.state_sig_t(), ng),
            xs.expand_state_array(xs.state_sig_t(), ng)
        );
        let all = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, None).unwrap();
        assert!((all.sig_tr(1, 0) - 1.5).abs() < 1e-15);
        assert!((all.d0(1, 0) - 1.0 / 4.5).abs() < 1e-15);
        assert!((all.sig_t2(1, 0) - 1.9).abs() < 1e-15);
        assert!((all.d2(1, 0) - 9.0 / (35.0 * 1.95)).abs() < 1e-15);
        assert!((scatter_entry(all.sig_s0_cell(1), 1, 0) - 0.5).abs() < 1e-15);
        assert!((scatter_entry(all.sig_s0_cell(0), 1, 0) - 0.2).abs() < 1e-15);
        // Region filter: nothing substituted when the region list excludes region 1.
        let filt = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, Some(&[0])).unwrap();
        assert_eq!(
            filt.expand_state_array(filt.state_sig_t(), ng),
            xs.expand_state_array(xs.state_sig_t(), ng)
        );
    }

    /// Encodes the bundle's own region cross sections as `hom` accuracy tallies (arbitrary
    /// per-material fluxes), condenses and substitutes them back: every SP3 input must come back
    /// unchanged, so `k_ce == k_bundle` and the data error of a perfect library is exactly zero.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "builds three synthetic tallies from a full-core XS field"
    )]
    fn bundle_xs_round_trip_through_hom_tallies_is_identity() {
        let bundle =
            crate::benchmarks::spx_core::build_builtin_spx_ecco33_bundle().unwrap();
        let lut = resolve_spx_region_indices(&bundle).unwrap();
        let ng = bundle.manifest().num_groups;
        let map = load_spx_core_map_for_preset(Some(SpxCorePreset::Cmp))
            .unwrap()
            .map;
        let nz_segs = atome_kernel::axial::axial_zone_layers(18).unwrap();
        let (mesh, ax_kinds, _) = build_spx_hex_z_mesh(
            &map,
            HexSubdivision::Hex1,
            nz_segs,
            ng,
            lut,
            (0.0, 0.0, 0.0),
        )
        .unwrap();
        let regs = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (0.0, 0.0, 0.0)).unwrap();
        let pattern = MeshSparsityPattern::build(&mesh).unwrap();
        let neut =
            FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
        let tol = SolverTolTier::Precision.eigen_tol();
        let ctx = SpxSolveCtx {
            bundle: &bundle,
            lut,
            mesh: &mesh,
            pattern: &pattern,
            neut: &neut,
            tol: &tol,
            cmfd: None,
        };
        let n_cols = map.assemblies.len() * mesh.nz();
        let xs = pack_spx_macro_xs_opts(
            &ctx,
            &regs,
            &vec![900.0; n_cols],
            &vec![720.0; n_cols],
            &vec![850.0; n_cols],
            true,
        )
        .unwrap();

        let n_mat = HOM_MATERIAL_REGIONS.len();
        let rep: Vec<Option<usize>> = HOM_MATERIAL_REGIONS
            .iter()
            .map(|n| {
                let r = lut_index_by_name(lut, n).unwrap();
                regs.iter().position(|&x| x == r)
            })
            .collect();
        let flux = |m: usize, e: usize| -> f64 {
            if rep[m].is_some() {
                (1.0 + usize_to_f64(m)) * (1.0 + 0.1 * usize_to_f64(e))
            } else {
                0.0
            }
        };
        let grp = |e: usize| ng - 1 - e;
        let rates = tally(n_mat * ng, 6, |b, sc| {
            let (m, e) = (b / ng, b % ng);
            let Some(c) = rep[m] else { return 0.0 };
            let (g, f) = (grp(e), flux(m, e));
            f * match sc {
                0 => 1.0,
                1 => xs.sig_t(c, g),
                2 => xs.sig_a(c, g),
                3 => xs.nu_sig_f(c, g) / 2.5,
                4 => xs.nu_sig_f(c, g),
                _ => xs.inv_vel(c, g),
            }
        });
        let scat = tally(n_mat * ng * ng * N_LEGENDRE, 1, |b, _| {
            let l = b % N_LEGENDRE;
            let eo = (b / N_LEGENDRE) % ng;
            let e = (b / (N_LEGENDRE * ng)) % ng;
            let m = b / (N_LEGENDRE * ng * ng);
            let Some(c) = rep[m] else { return 0.0 };
            let (g, go) = (grp(e), grp(eo));
            let st = xs.sig_t(c, g);
            let v = match l {
                0 => scatter_entry(xs.sig_s0_cell(c), go, g),
                1 if go == g => st - xs.sig_tr(c, g),
                2 if go == g => st - xs.sig_t2(c, g),
                3 if go == g => st - 9.0 / (35.0 * xs.d2(c, g)),
                _ => 0.0,
            };
            v * flux(m, e)
        });
        let chi = tally(n_mat * ng, 1, |b, _| {
            let (m, eo) = (b / ng, b % ng);
            rep[m].map_or(0.0, |c| 7.0 * xs.chi(c, grp(eo)))
        });
        let ce = condense_region_xs(&rates, &scat, &chi, ng, lut).unwrap();
        assert!(!ce.is_empty());
        let back = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, None).unwrap();
        let close =
            |a: f64, b: f64| (a - b).abs() <= 1.0e-11 * a.abs().max(b.abs()).max(1.0e-30);
        let mut checked = 0_usize;
        for (c, r) in regs.iter().enumerate() {
            if !ce.contains_key(r) {
                continue;
            }
            let fissile = (0..ng).any(|g| xs.nu_sig_f(c, g) > 0.0);
            for g in 0..ng {
                assert!(close(back.sig_t(c, g), xs.sig_t(c, g)), "sig_t c{c} g{g}");
                assert!(close(back.sig_a(c, g), xs.sig_a(c, g)), "sig_a c{c} g{g}");
                assert!(
                    close(back.nu_sig_f(c, g), xs.nu_sig_f(c, g)),
                    "nu_sig_f c{c} g{g}"
                );
                assert!(
                    close(back.sig_t2(c, g), xs.sig_t2(c, g)),
                    "sig_t2 c{c} g{g}"
                );
                assert!(close(back.d2(c, g), xs.d2(c, g)), "d2 c{c} g{g}");
                if xs.sig_t(c, g) > xs.sig_tr(c, g) {
                    assert!(
                        close(back.sig_tr(c, g), xs.sig_tr(c, g)),
                        "sig_tr c{c} g{g}"
                    );
                    assert!(close(back.d0(c, g), xs.d0(c, g)), "d0 c{c} g{g}");
                }
                if fissile {
                    assert!(close(back.chi(c, g), xs.chi(c, g)), "chi c{c} g{g}");
                }
                for d in 0..ng {
                    let (a, b) = (
                        scatter_entry(back.sig_s0_cell(c), d, g),
                        scatter_entry(xs.sig_s0_cell(c), d, g),
                    );
                    assert!(close(a, b), "s0 c{c} {g}->{d}: {a} vs {b}");
                }
            }
            checked += 1;
        }
        assert_eq!(ng, 33);
        assert_eq!(checked, regs.len(), "every cell's region must be tallied");
    }

    #[test]
    fn parse_requires_openmc_dir_and_accepts_tiers() {
        let a =
            |v: &[&str]| -> Vec<String> { v.iter().map(|s| (*s).to_string()).collect() };
        assert!(parse_accuracy_args(&a(&["atome-cli", "accuracy-pass", "/o"])).is_err());
        let (_, o) = parse_accuracy_args(&a(&[
            "atome-cli",
            "accuracy-pass",
            "/o",
            "--openmc-dir",
            "/m",
            "--tol",
            "basic",
            "--subdivision",
            "hex1",
            "--presets",
            "cmp",
            "--no-attribution",
        ]))
        .unwrap();
        assert_eq!(o.tol, SolverTolTier::Basic);
        assert_eq!(o.subdivision, HexSubdivision::Hex1);
        assert_eq!(o.presets, vec![SpxCorePreset::Cmp]);
        assert!(!o.attribution);
    }

    #[test]
    fn current_s1_scales_ce_p1_scatter_and_preserves_sig_tr() {
        let ng = 2;
        let regs = vec![0_usize];
        let mut xs = MacroXsField::from_cell_arrays(
            1,
            ng,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![2.0, 3.0],
                sig_a: vec![0.2, 0.3],
                nu_sig_f: vec![0.0, 0.0],
                kappa_prompt_sig_f: vec![0.0, 0.0],
                kappa_decay_sig_f: vec![0.0, 0.0],
                chi: vec![0.0, 0.0],
                chi_p: vec![0.0, 0.0],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                sig_tr: vec![1.6, 2.5],
                sig_t2: vec![2.0, 3.0],
                d0: vec![1.0 / 4.8, 1.0 / 7.5],
                d2: vec![9.0 / 70.0, 9.0 / 105.0],
                inv_vel: vec![1.0e-7, 1.0e-7],
                sig_s0: vec![std::sync::Arc::new(CsrMatrixF64 {
                    n_rows: 2,
                    n_cols: 2,
                    indptr: vec![0, 1, 3],
                    indices: vec![0, 0, 1],
                    values: vec![1.4, 0.4, 2.7],
                })],
            },
        )
        .unwrap();
        let s1 = vec![0.3, 0.0, 0.1, 0.5]; // dst-major: col 0 = [0.3, 0.1] (sum 0.4), col 1 = [0.0, 0.5]
        let rx = RegionCeXs {
            flux: vec![1.0, 1.0],
            flux_rel_std: vec![0.001, 0.001],
            sig_t: vec![2.0, 3.0],
            sig_a: vec![0.2, 0.3],
            sig_f: vec![0.0, 0.0],
            nu_sig_f: vec![0.0, 0.0],
            inv_vel: vec![1.0e-7, 1.0e-7],
            chi: vec![0.0, 0.0],
            s0: vec![1.4, 0.0, 0.4, 2.7],
            s1: s1.clone(),
            s2: vec![0.0; 4],
            s3: vec![0.0; 4],
            s1_out: vec![0.4, 0.5],
            s2_diag: vec![0.0, 0.0],
            s3_diag: vec![0.0, 0.0],
            tot_flux: 2.0,
            tot_abs: 0.5,
            tot_nufiss: 0.0,
            tot_net_mult: 0.0,
        };
        xs.state_sig_tr_mut()
            .copy_from_slice(&[rx.sig_t[0] - rx.s1_out[0], rx.sig_t[1] - rx.s1_out[1]]);
        let mut ce = BTreeMap::new();
        ce.insert(0_usize, rx);

        let q = [0.9_f64, 0.8_f64];
        let mut t1_map = BTreeMap::new();
        t1_map.insert(
            0_usize,
            RegionSigT1 {
                sig_t1: vec![2.0 * q[0], 3.0 * q[1]],
                sig_t0: vec![2.0, 3.0],
                coherence: vec![0.5, 0.5],
                sig_t1_axial: vec![f64::NAN, f64::NAN],
                sig_t1_radial: vec![f64::NAN, f64::NAN],
                radial_share: vec![f64::NAN, f64::NAN],
            },
        );
        let mut dummy_tbl = BTreeMap::new();
        dummy_tbl.insert(0_usize, vec![vec![0.0; 4], vec![0.0; 4]]);
        let bundle_aniso =
            SnAnisoScatter::from_region_tables(&regs, &dummy_tbl, ng, 1).unwrap();

        let aniso_ce = build_ce_aniso_scatter(
            &regs,
            &xs,
            &ce,
            &bundle_aniso,
            1,
            false,
            AnisoPart::All,
            Some(&t1_map),
            SigT1Mode::CurrentS1,
        )
        .unwrap();
        let p1 = &aniso_ce.mats[0][1];
        for dst in 0..ng {
            for src in 0..ng {
                let expected = q[src] * s1[dst * ng + src];
                assert!(
                    (p1[dst * ng + src] - expected).abs() < 1.0e-12,
                    "p1[{dst},{src}] = {}, expected {expected}",
                    p1[dst * ng + src]
                );
            }
        }
        let xs_sn =
            with_consistent_sig_tr(&xs, &aniso_ce, Some((regs.as_slice(), &t1_map)));
        for (g, &qg) in q.iter().enumerate() {
            let s1_out_scaled: f64 = (0..ng).map(|dst| p1[dst * ng + g]).sum();
            let expected_tr = qg * (xs.sig_t(0, g) - ce[&0].s1_out[g]);
            assert!(
                (xs_sn.sig_tr(0, g) - expected_tr).abs() < 1.0e-12,
                "sig_tr[{g}] = {}, expected {expected_tr}",
                xs_sn.sig_tr(0, g)
            );
            let ext_corr = xs_sn.sig_t(0, g) - (xs_sn.sig_tr(0, g) + s1_out_scaled);
            let expected_corr = xs_sn.sig_t(0, g) * (1.0 - qg);
            assert!(
                (ext_corr - expected_corr).abs() < 1.0e-12,
                "ext_corr[{g}] = {ext_corr}, expected {expected_corr}"
            );
        }
    }

    #[test]
    fn drho_is_antisymmetric_and_zero_on_equal_k() {
        assert!(drho_pcm(1.0, 1.0).abs() < 1e-12);
        assert!((drho_pcm(1.0, 1.01) + drho_pcm(1.01, 1.0)).abs() < 1e-9);
        assert!(drho_pcm(1.0, 1.01) > 0.0);
    }

    #[test]
    fn mesh_sph_csv_round_trip() {
        let path = std::env::temp_dir().join("atome_mesh_sph_round_trip_test.csv");
        let res = MeshSphResult {
            mu_rg: vec![1.0, 1.02, 0.98, 1.05, 0.95, 1.01],
            n_regions: 2,
            n_groups: 3,
            k_ref: 1.05,
            k_tri1: 1.050_001,
            dk_pcm: 0.09,
            iters: 4,
            max_rel_flux_err: 1.2e-4,
            max_mu_delta: 5.0e-5,
        };
        save_mesh_sph_csv(&path, &res).expect("save mesh sph csv");
        let (nr, ng, loaded) = load_mesh_sph_csv(&path).expect("load mesh sph csv");
        let _ = fs::remove_file(&path);
        assert_eq!(nr, res.n_regions);
        assert_eq!(ng, res.n_groups);
        assert_eq!(loaded.len(), res.mu_rg.len());
        for (a, b) in res.mu_rg.iter().zip(&loaded) {
            assert!((a - b).abs() < 1.0e-11);
        }
    }
}
