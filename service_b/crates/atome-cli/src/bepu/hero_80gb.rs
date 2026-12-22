// SPDX-License-Identifier: MIT

//! Flagship `G4` (`> 80 GiB` VRAM) `M8c` steady-state `BEPU` coupled driver (`atome-cli bepu-hero`).
//!
//! Runs 3D full-core `919`-SA `33`-group `SP3` streaming batched `1G-odCMFD` coupled to
//! full-core Tier 2b GPU subchannel + pin `TDMA` (`RegimeA`: `Tri(1) x 40L`, `220,560` cells,
//! `32` lanes -> `2` batches for `59` Wilks `95/95` replicas) or single-pass `59`-lane
//! `1G-odCMFD` + Tier 1 parallel `TH` (`RegimeB`: `Tri(1) x 20L`, `110,280` cells, `59` lanes).

use std::cell::RefCell;
#[cfg(feature = "cuda")]
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreBoundaryInputs, CoreMap, EigenTol, FluxVec, Kelvin, KgPerS,
    MacroXsField, NuclearDataBundle, Pascal, ThField, reconstruct_core_pin_powers,
};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::hexgeom::prism_cell_index;
use atome_mesh::{GeometryEngine, HexSubdivision, HexZMesh, SpxRegionIndices};
use atome_neutronics::atg::compress_flux_trajectory_atg;
#[cfg(feature = "cuda")]
use atome_neutronics::solve_eigenvalue_cmfd_resident_batched_streaming_pipelined;
use atome_neutronics::{
    BondarenkoXsProvider, CmfdConfig, CmfdEigenSolution, EigenConfig,
    FvmNeutronicsSolver, HostResidentBackend, HostStreamingBackend, MeshSparsityPattern,
    MultiGroupOperator, PrecondKind, TransportMode, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_batched_streaming,
};
use atome_th::{
    ClosureScales, CoolantEos, MultiChannelThModel, SodiumFinkLeibowitz, ThModelConfig,
    ThSpatialMapper, build_spx_core_channels, solve_paired_peak_pins,
    steady_energy_balance_rel_error,
};
use atome_uq::{BatchSolver, Design, Parameter, Scheme, UqError, run_ensemble};
use rayon::prelude::*;

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    CoupledStart, SpxBepuOut, SpxCoupledOut, SpxNzSegs, SpxSolveCtx, bepu_out,
    build_builtin_spx_ecco33_bundle, build_spx_hex_z_mesh, load_spx_core_map,
    pack_spx_macro_xs, pack_spx_macro_xs_with_provider, resolve_spx_region_indices,
    run_spx_coupled_th_full, solve_spx_eig_state,
};
use crate::bepu::steady::{
    NdEdit, NdModel, OUTPUTS, SYNTHETIC_ND, closure_params, nd_inputs, nd_model, out_row,
    perturbed_bundle, write_bepu_inputs_spec_csv, write_steady_outputs,
};
use crate::precision::{PrecisionTier, SimPrecision, parse_precision_flag};

#[cfg(feature = "cuda")]
use crate::precision::clamp_gpu_shells;
#[cfg(feature = "cuda")]
use atome_cuda::{
    GpuBatchedResidentCmfd, GpuResidentCmfd, GpuSp3SessionCache, GpuSubchannelEngine,
    ResidentGpuStats, SharedResidentGeom, estimate_tier2b_th_vram_bytes,
    gpu_compact_sp3_enabled,
};
#[cfg(feature = "cuda")]
use atome_th::{
    Clad316TiSpec, GapModel, MoxFuelSpec, NusseltModel, PinGeometry, RadialMesh,
    SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph,
};

// - constants section                                                                - //
/// Usage string printed on CLI argument errors for `atome-cli bepu-hero`.
const HERO_USAGE: &str = "usage: atome-cli bepu-hero <out_dir> [--regime a|b|both] [--precision fast|standard|fine|ultra|extreme] [--replicas N] [--lanes B] [--seed S] [--bundle <dir>] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>] [--no-parity] [--strict-g4] [--atg-screen] [--atg-pilot N] [--atg-verify-margin K]";

/// Bytes per gibibyte (`2^30`).
const GIB_F64: f64 = 1_073_741_824.0;
/// Superphénix nominal full-core thermal power `[W]`.
const P_TH_CORE_W: f64 = 3.0e9;

// - enumerations section                                                             - //
/// Execution regime for the G4 flagship M8c simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum G4HeroRegime {
    /// `Tri(1) x 40L` (`220,560` cells) x `33G`, `32` lanes (`2` batches), full-core Tier 2b TH.
    RegimeA,
    /// `Tri(1) x 20L` (`110,280` cells) x `33G`, `59` lanes (`1` batch), Tier 1 TH + peak pins.
    RegimeB,
}

impl G4HeroRegime {
    // functions
    /// Returns the canonical snake-case regime label (`regime_a` or `regime_b`).
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::RegimeA => "regime_a",
            Self::RegimeB => "regime_b",
        }
    }

    /// Returns the default streaming batch width (`32` for `RegimeA`, `59` for `RegimeB`).
    #[must_use]
    pub(crate) const fn default_lanes(self) -> usize {
        match self {
            Self::RegimeA => 32,
            Self::RegimeB => 59,
        }
    }
}

// - structures section                                                               - //
/// Parsed CLI options for `atome-cli bepu-hero`.
#[derive(Clone, Debug)]
pub(crate) struct G4HeroOpts {
    pub(crate) out_dir: PathBuf,
    pub(crate) regimes: Vec<G4HeroRegime>,
    pub(crate) prec: SimPrecision,
    pub(crate) replicas: usize,
    pub(crate) lanes: Option<usize>,
    pub(crate) seed: u64,
    pub(crate) bundle: Option<PathBuf>,
    pub(crate) backend: String,
    pub(crate) device: usize,
    pub(crate) ptx_cache: Option<PathBuf>,
    pub(crate) parity: bool,
    pub(crate) strict_g4: bool,
    pub(crate) atg_screen: bool,
    pub(crate) atg_pilot: Option<usize>,
    pub(crate) atg_verify_margin: usize,
}

impl G4HeroOpts {
    // constructors
    /// Default options for `out_dir` and `prec`.
    #[must_use]
    pub(crate) fn new(out_dir: &Path, prec: &SimPrecision) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            regimes: vec![G4HeroRegime::RegimeA],
            prec: prec.clone(),
            replicas: 59,
            lanes: None,
            seed: 0x5EED_0812,
            bundle: None,
            backend: if cfg!(feature = "cuda") { "gpu" } else { "cpu" }.to_owned(),
            device: 0,
            ptx_cache: None,
            parity: true,
            strict_g4: false,
            atg_screen: false,
            atg_pilot: None,
            atg_verify_margin: 12,
        }
    }
}

/// Measured summary and VRAM telemetry for one executed [`G4HeroRegime`].
#[derive(Clone, Debug)]
pub(crate) struct G4HeroRegimeSummary {
    pub(crate) regime: G4HeroRegime,
    pub(crate) mesh_label: String,
    pub(crate) cells: usize,
    pub(crate) groups: usize,
    pub(crate) replicas: usize,
    pub(crate) failed: usize,
    pub(crate) lanes: usize,
    pub(crate) batches: usize,
    pub(crate) th_tier: String,
    pub(crate) total_vram_gib: f64,
    pub(crate) vram_before_gib: f64,
    pub(crate) vram_during_gib: f64,
    pub(crate) vram_after_gib: f64,
    pub(crate) peak_vram_gib: f64,
    pub(crate) peak_vram_gb: f64,
    pub(crate) th_chunk_cores: usize,
    pub(crate) picard_iters_total: usize,
    pub(crate) wall_s: f64,
    pub(crate) neutronics_s: f64,
    pub(crate) th_s: f64,
    pub(crate) parity_abs_dk: Option<f64>,
    pub(crate) k_std_pcm: f64,
    pub(crate) t_fuel_upper_k: Option<f64>,
    pub(crate) t_fuel_two_sided_95_95: Option<(f64, f64)>,
    pub(crate) nominal: SpxBepuOut,
}

// - functions section                                                                - //
/// Consumes the argument following `flag` and advances `i` by two.
fn next_arg<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    let val = args
        .get(*i + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} needs a value\n{HERO_USAGE}"))?;
    *i += 2;
    Ok(val)
}

/// Parses a `--regime` token (`a`/`regime_a`, `b`/`regime_b`, or `both`).
fn parse_regimes(val: &str) -> Result<Vec<G4HeroRegime>, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "a" | "regime_a" => Ok(vec![G4HeroRegime::RegimeA]),
        "b" | "regime_b" => Ok(vec![G4HeroRegime::RegimeB]),
        "both" => Ok(vec![G4HeroRegime::RegimeA, G4HeroRegime::RegimeB]),
        other => Err(format!(
            "unknown --regime '{other}' (expected a | b | both)\n{HERO_USAGE}"
        )),
    }
}

/// Parses `atome-cli bepu-hero` command-line arguments.
///
/// # Errors
/// Returns an explanatory usage error on missing `<out_dir>`, unknown flags, or invalid values.
pub(crate) fn parse_g4_hero_args(args: &[String]) -> Result<G4HeroOpts, String> {
    let out = args.get(2).ok_or_else(|| HERO_USAGE.to_owned())?;
    let mut opts = G4HeroOpts::new(Path::new(out), &SimPrecision::standard());
    let mut i = 3_usize;
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut opts.prec)? {
            continue;
        }
        let flag = args[i].as_str();
        match flag {
            "--regime" => {
                opts.regimes = parse_regimes(next_arg(args, &mut i, flag)?)?;
            }
            "--replicas" => {
                let v = next_arg(args, &mut i, flag)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
                if n < 2 {
                    return Err(format!(
                        "--replicas must be >= 2, got {n}\n{HERO_USAGE}"
                    ));
                }
                opts.replicas = n;
            }
            "--lanes" => {
                let v = next_arg(args, &mut i, flag)?;
                let b = v
                    .parse::<usize>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
                if !(1..=64).contains(&b) {
                    return Err(format!(
                        "--lanes must be in 1..=64, got {b}\n{HERO_USAGE}"
                    ));
                }
                opts.lanes = Some(b);
            }
            "--seed" => {
                let v = next_arg(args, &mut i, flag)?;
                opts.seed = v
                    .parse::<u64>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
            }
            "--bundle" => {
                opts.bundle = Some(PathBuf::from(next_arg(args, &mut i, flag)?));
            }
            "--backend" => {
                let v = next_arg(args, &mut i, flag)?.to_ascii_lowercase();
                if !matches!(v.as_str(), "cpu" | "gpu") {
                    return Err(format!(
                        "--backend must be cpu|gpu, got '{v}'\n{HERO_USAGE}"
                    ));
                }
                opts.backend = v;
            }
            "--device" => {
                let v = next_arg(args, &mut i, flag)?;
                opts.device = v
                    .parse::<usize>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
            }
            "--ptx-cache" => {
                opts.ptx_cache = Some(PathBuf::from(next_arg(args, &mut i, flag)?));
            }
            "--no-parity" => {
                opts.parity = false;
                i += 1;
            }
            "--strict-g4" => {
                opts.strict_g4 = true;
                i += 1;
            }
            "--atg-screen" => {
                opts.atg_screen = true;
                i += 1;
            }
            "--atg-pilot" => {
                let v = next_arg(args, &mut i, flag)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
                if n < 4 {
                    return Err(format!(
                        "--atg-pilot must be >= 4, got {n}\n{HERO_USAGE}"
                    ));
                }
                opts.atg_pilot = Some(n);
            }
            "--atg-verify-margin" => {
                let v = next_arg(args, &mut i, flag)?;
                let k = v
                    .parse::<usize>()
                    .map_err(|e| format!("{flag} {v}: {e}\n{HERO_USAGE}"))?;
                opts.atg_verify_margin = k;
            }
            other => {
                return Err(format!("unknown bepu-hero option '{other}'\n{HERO_USAGE}"));
            }
        }
    }
    Ok(opts)
}

/// Maps `(regime, tier)` to `(hex_subdivision, axial_zone_segs, pin_radial_shells, label)`.
fn regime_grid(
    regime: G4HeroRegime,
    tier: PrecisionTier,
) -> (HexSubdivision, SpxNzSegs, usize, String) {
    match (regime, tier) {
        (G4HeroRegime::RegimeA, PrecisionTier::Fast) => (
            HexSubdivision::Hex1,
            (1, 1, 4, 1, 1),
            1,
            "Hex1x8L".to_owned(),
        ),
        (G4HeroRegime::RegimeA, _) => (
            HexSubdivision::Tri(1),
            (4, 6, 20, 6, 4),
            6,
            "Tri(1)x40L".to_owned(),
        ),
        (G4HeroRegime::RegimeB, PrecisionTier::Fast) => (
            HexSubdivision::Hex1,
            (1, 1, 2, 1, 1),
            1,
            "Hex1x6L".to_owned(),
        ),
        (G4HeroRegime::RegimeB, _) => (
            HexSubdivision::Tri(1),
            (2, 3, 10, 3, 2),
            6,
            "Tri(1)x20L".to_owned(),
        ),
    }
}

// - structures section                                                               - //
/// Shared geometry, baseline `TH` model, solver config, and nominal state reused by all replicas
/// within one [`G4HeroRegime`].
pub(super) struct G4HeroCore {
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "dispatches Tier 2b GPU TH under --features cuda")
    )]
    regime: G4HeroRegime,
    pub(super) mesh_label: String,
    pub(super) bundle: NuclearDataBundle,
    lut: SpxRegionIndices,
    pub(super) map: CoreMap,
    pub(super) mesh: HexZMesh,
    pattern: MeshSparsityPattern,
    regs_conf1: Vec<usize>,
    mapper: ThSpatialMapper,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "used by Tier 2b GPU TH under --features cuda")
    )]
    dz_m: Vec<f64>,
    bc: CoreBoundaryInputs,
    th_model_base: MultiChannelThModel,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "used by Tier 2b GPU TH under --features cuda")
    )]
    pin_shells: (usize, usize),
    replica_tol: EigenTol,
    cmfd_cfg: CmfdConfig,
    eigen_cfg: EigenConfig,
    nominal_th: ThField,
    nominal_flux: FluxVec,
    nominal_k: f64,
    pub(super) nominal_out: SpxBepuOut,
}

impl G4HeroCore {
    // functions
    /// Integrates volume-weighted nominal scalar flux `phi_0 = u_0 - 2 u_2` per energy group.
    fn core_group_flux(&self) -> Vec<f64> {
        let ng = self.bundle.manifest().num_groups;
        let n_cells = self.mesh.num_cells();
        let vols = self.mesh.cell_volumes();
        let flux = &self.nominal_flux.0;
        (0..ng)
            .map(|g| {
                (0..n_cells)
                    .map(|c| {
                        let row = (g * n_cells + c) * 2;
                        let phi0 = (flux[row] - 2.0 * flux[row + 1]).max(0.0);
                        vols[c] * phi0
                    })
                    .sum()
            })
            .collect()
    }
}

// - functions section                                                                - //
/// Loads the nuclear-data bundle, builds the regime mesh and `TH` model, and solves the cold
/// nominal coupled state for `regime`.
pub(super) fn build_g4_hero_core(
    opts: &G4HeroOpts,
    regime: G4HeroRegime,
    backend: &mut ComputeBackend,
) -> Result<G4HeroCore, String> {
    let bundle = match &opts.bundle {
        Some(dir) => {
            atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?
        }
        None => build_builtin_spx_ecco33_bundle()?,
    };
    let lut = resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let map = load_spx_core_map()?.map;
    let (subdiv, nz_segs, spatial_block, mesh_label) =
        regime_grid(regime, opts.prec.tier);
    let (mesh, _, regs_conf1) =
        build_spx_hex_z_mesh(&map, subdiv, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("g4 hero pattern: {e:?}"))?;
    let n_hex = map.assemblies.len();
    let cph = mesh.base_2d().cells_per_hex();
    let nz = mesh.nz();
    let mapper = ThSpatialMapper::from_hex_z_mesh(n_hex, cph, nz)
        .map_err(|e| format!("g4 hero mapper: {e:?}"))?;
    let dz_m: Vec<f64> = mesh
        .z_edges()
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_hex],
        mdot_core: KgPerS::new(16_400.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0; 2],
    };
    let pin_shells = opts.prec.spx_pin_shells;
    let th_model_base = build_spx_core_channels(
        &map,
        &dz_m,
        pin_shells.0.max(2),
        pin_shells.1.max(1),
        10.0,
        ThModelConfig::default(),
    )
    .map_err(|e| format!("g4 hero th_model: {e:?}"))?;

    let eigen_cfg = EigenConfig {
        precond: backend.precond_kind(),
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block,
        ..CmfdConfig::default()
    };
    let neut = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_cfg);
    let n_nodes = n_hex * nz;
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na density: {e:?}"))?;
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &opts.prec.eigen_tol,
        cmfd: Some(cmfd_cfg),
    };
    let (op_iso, phi_iso, k_iso) = solve_spx_eig_state(
        &ctx,
        &regs_conf1,
        &vec![900.0_f64; n_nodes],
        &vec![720.0_f64; n_nodes],
        &vec![rho_na_nom; n_nodes],
        None,
        backend,
    )?;
    let nom = run_spx_coupled_th_full(
        &ctx,
        &map,
        &regs_conf1,
        CoupledStart::Cold {
            op: &op_iso,
            phi: &phi_iso,
            k: k_iso,
        },
        pin_shells,
        opts.prec.th_tol,
        matches!(opts.prec.tier, PrecisionTier::Fast),
        ClosureScales::NOMINAL,
        backend,
    )?;
    let nominal_out = bepu_out(&nom.out)?;
    backend.release_sp3_cache();

    let replica_tol = EigenTol {
        k_tol: opts.prec.eigen_tol.k_tol.max(1.0e-9),
        flux_tol: opts.prec.eigen_tol.flux_tol.max(1.0e-8),
        fiss_tol: opts.prec.eigen_tol.fiss_tol.max(1.0e-8),
        inner_floor: opts.prec.eigen_tol.inner_floor.max(1.0e-10),
    };
    Ok(G4HeroCore {
        regime,
        mesh_label,
        bundle,
        lut,
        map,
        mesh,
        pattern,
        regs_conf1,
        mapper,
        dz_m,
        bc,
        th_model_base,
        pin_shells,
        replica_tol,
        cmfd_cfg,
        eigen_cfg,
        nominal_th: nom.out.th,
        nominal_flux: nom.eig.0,
        nominal_k: nom.eig.1,
        nominal_out,
    })
}

/// Extracts compact `(kappa_prompt + kappa_decay) * Sigma_f` `[J/cm]` per `(sa, iz, g)` node
/// from cell 0 of each hex prism (`[(sa * nz + iz) * ng + g]`).
fn extract_ksf_node_g(
    xs: &MacroXsField,
    n_hex: usize,
    nz: usize,
    cph: usize,
) -> Result<Vec<f64>, String> {
    let ng = xs.n_groups;
    let mut ksf_node_g = vec![0.0_f64; n_hex * nz * ng];
    for sa in 0..n_hex {
        for iz in 0..nz {
            let c0 = prism_cell_index(iz, sa, 0, n_hex, cph)
                .ok_or_else(|| "prism_cell_index overflow".to_owned())?;
            let dst_base = (sa * nz + iz) * ng;
            let kp = xs.cell_kappa_prompt_sig_f(c0);
            let kd = xs.cell_kappa_decay_sig_f(c0);
            for g in 0..ng {
                ksf_node_g[dst_base + g] = kp[g] + kd[g];
            }
        }
    }
    Ok(ksf_node_g)
}

// - structures section                                                               - //
/// Core-power normalization result: cell power densities `[W/cm^3]`, nodal powers `[W]`, and
/// radially integrated assembly powers `[W]`.
struct NormalizedPower {
    q_cells: Vec<f64>,
    p_nodes_w: Vec<f64>,
    sa_power_w: Vec<f64>,
}

// - functions section                                                                - //
/// Normalizes an `SP3` flux vector to [`P_TH_CORE_W`] using compact nodal `ksf_node_g` and
/// projects cell power densities onto the `TH` nodal grid.
#[allow(
    clippy::too_many_arguments,
    reason = "normalizes SP3 flux to 3.0 GW_th using compact nodal ksf_node_g matching normalize_power bit-for-bit"
)]
fn normalize_and_project_power(
    flux: &FluxVec,
    cell_volumes: &[f64],
    ksf_node_g: &[f64],
    mapper: &ThSpatialMapper,
    n_hex: usize,
    nz: usize,
    cph: usize,
    ng: usize,
) -> Result<NormalizedPower, String> {
    let n_cells = cell_volumes.len();
    let expected_dof = 2 * n_cells * ng;
    if flux.0.len() != expected_dof {
        return Err(format!(
            "flux len {} != expected SP3 dof {expected_dof}",
            flux.0.len()
        ));
    }
    let mut raw_power = 0.0_f64;
    let mut raw_q = vec![0.0_f64; n_cells];
    for (c, &vol) in cell_volumes.iter().enumerate() {
        let col = c / cph;
        let iz = col / n_hex;
        let sa = col % n_hex;
        let node_base = (sa * nz + iz) * ng;
        let mut q_cell = 0.0_f64;
        for g in 0..ng {
            let g_off = g * 2 * n_cells;
            // SP3 scalar flux recovery from the even-parity moment pair (u_0, u_2).
            let phi0 = flux.0[g_off + 2 * c] - 2.0 * flux.0[g_off + 2 * c + 1];
            let term = ksf_node_g[node_base + g] * phi0;
            raw_power += vol * term;
            q_cell += term;
        }
        raw_q[c] = q_cell;
    }
    if !raw_power.is_finite() || raw_power <= 0.0 {
        return Err("integrated fission power is non-positive".to_owned());
    }
    let scale = P_TH_CORE_W / raw_power;
    for q in &mut raw_q {
        *q *= scale;
    }
    let p_nodes_w = mapper
        .neutronics_power_to_th(&raw_q, cell_volumes)
        .map_err(|e| format!("neutronics_power_to_th: {e:?}"))?;
    let sa_power_w: Vec<f64> = (0..n_hex)
        .map(|sa| p_nodes_w[sa * nz..(sa + 1) * nz].iter().sum())
        .collect();
    Ok(NormalizedPower {
        q_cells: raw_q,
        p_nodes_w,
        sa_power_w,
    })
}

/// Packs temperature-dependent Bondarenko macroscopic XS using a prebuilt
/// [`BondarenkoXsProvider`] and assembles the `SP3` operator (optionally directly into
/// steady-compact `CompactSp3` form without allocating full `2x2` BSR blocks).
#[allow(
    clippy::too_many_arguments,
    reason = "reuses a batch-level BondarenkoXsProvider across Picard iterations"
)]
fn build_lane_xs_op_with_provider(
    core: &G4HeroCore,
    bundle: &NuclearDataBundle,
    provider: &BondarenkoXsProvider<'_>,
    t_eff: &[f64],
    t_na: &[f64],
    rho_na: &[f64],
    precond: PrecondKind,
    compact_steady: bool,
) -> Result<(MacroXsField, MultiGroupOperator), String> {
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond,
            ..core.eigen_cfg
        },
    );
    let ctx = SpxSolveCtx {
        bundle,
        lut: core.lut,
        mesh: &core.mesh,
        pattern: &core.pattern,
        neut: &neut,
        tol: &core.replica_tol,
        cmfd: Some(core.cmfd_cfg),
    };
    let xs = pack_spx_macro_xs_with_provider(
        &ctx,
        provider,
        &core.regs_conf1,
        t_eff,
        t_na,
        rho_na,
        false,
    )?;
    let op = if compact_steady {
        MultiGroupOperator::assemble_steady_compact_with_pattern(
            &core.mesh,
            &xs,
            precond,
            &core.pattern,
        )
    } else {
        MultiGroupOperator::assemble_with_pattern(
            TransportMode::TransportSp3,
            &core.mesh,
            &xs,
            precond,
            &core.pattern,
        )
    }
    .map_err(|e| format!("g4 hero assemble: {e:?}"))?;
    Ok((xs, op))
}

/// Packs temperature-dependent Bondarenko macroscopic XS and assembles the `SP3` operator for
/// one replica lane.
fn build_lane_xs_op(
    core: &G4HeroCore,
    bundle: &NuclearDataBundle,
    t_eff: &[f64],
    t_na: &[f64],
    rho_na: &[f64],
    precond: PrecondKind,
) -> Result<(MacroXsField, MultiGroupOperator), String> {
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond,
            ..core.eigen_cfg
        },
    );
    let ctx = SpxSolveCtx {
        bundle,
        lut: core.lut,
        mesh: &core.mesh,
        pattern: &core.pattern,
        neut: &neut,
        tol: &core.replica_tol,
        cmfd: Some(core.cmfd_cfg),
    };
    let xs = pack_spx_macro_xs(&ctx, &core.regs_conf1, t_eff, t_na, rho_na)?;
    let op = MultiGroupOperator::assemble_with_pattern(
        TransportMode::TransportSp3,
        &core.mesh,
        &xs,
        precond,
        &core.pattern,
    )
    .map_err(|e| format!("g4 hero assemble: {e:?}"))?;
    Ok((xs, op))
}

// - structures section                                                               - //
/// Borrowed per-lane nuclear-data bundles, prebuilt XS providers, and nodal `TH` feedback
/// vectors for one batch.
struct LaneStateVec<'a> {
    bundles: &'a [NuclearDataBundle],
    providers: &'a [BondarenkoXsProvider<'a>],
    t_eff: &'a [Vec<f64>],
    t_na: &'a [Vec<f64>],
    rho_na: &'a [Vec<f64>],
}

/// Tracks GPU VRAM high-water marks `[bytes]` across batch setup, active solve, and teardown.
#[derive(Default)]
pub(super) struct VramTracker {
    pub(super) total: usize,
    pub(super) before: usize,
    pub(super) during: usize,
    pub(super) after: usize,
    pub(super) peak: usize,
}

impl VramTracker {
    // functions
    #[cfg(feature = "cuda")]
    fn sample_used(&mut self, free: usize, total: usize) -> usize {
        self.total = self.total.max(total);
        let used = total.saturating_sub(free);
        self.peak = self.peak.max(used);
        used
    }

    pub(super) fn total_gib(&self) -> f64 {
        usize_to_f64(self.total) / GIB_F64
    }

    pub(super) fn peak_gib(&self) -> f64 {
        usize_to_f64(self.peak) / GIB_F64
    }

    pub(super) fn peak_gb(&self) -> f64 {
        usize_to_f64(self.peak) / 1.0e9
    }
}

// - functions section                                                                - //
/// Runs CPU streaming batched `1G-odCMFD` over `HostStreamingBackend` and populates per-lane
/// compact `ksf_nodes_g` tables.
#[allow(
    clippy::too_many_arguments,
    reason = "runs CPU streaming batched CMFD over HostStreamingBackend with compact ksf extraction"
)]
fn solve_cmfd_batch_cpu(
    core: &G4HeroCore,
    lanes: &LaneStateVec<'_>,
    active_lanes: &[usize],
    guesses: &[Option<(&FluxVec, f64)>],
    ksf_nodes_g: &RefCell<Vec<Vec<f64>>>,
) -> Result<Vec<Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>>, String> {
    let n_active = active_lanes.len();
    let n_hex = core.map.assemblies.len();
    let nz = core.mesh.nz();
    let cph = core.mesh.base_2d().cells_per_hex();
    let mut cpu_lanes = Vec::with_capacity(n_active);
    for (local_l, &orig_l) in active_lanes.iter().enumerate() {
        let (xs, op) = build_lane_xs_op_with_provider(
            core,
            &lanes.bundles[orig_l],
            &lanes.providers[orig_l],
            &lanes.t_eff[orig_l],
            &lanes.t_na[orig_l],
            &lanes.rho_na[orig_l],
            PrecondKind::Ic0,
            false,
        )?;
        let ksf = extract_ksf_node_g(&xs, n_hex, nz, cph)?;
        ksf_nodes_g.borrow_mut()[local_l] = ksf;
        cpu_lanes.push((xs, op));
    }
    let xs_refs: Vec<&MacroXsField> = cpu_lanes.iter().map(|(x, _)| x).collect();
    let op_refs: Vec<&MultiGroupOperator> = cpu_lanes.iter().map(|(_, o)| o).collect();
    solve_eigenvalue_cmfd_resident_batched_streaming(
        &core.mesh,
        n_active,
        guesses,
        &core.eigen_cfg,
        &core.cmfd_cfg,
        &core.replica_tol,
        |l| Ok((cpu_lanes[l].0.clone(), cpu_lanes[l].1.clone())),
        |_l, _xs, _op, _tables| Ok(()),
        || HostStreamingBackend::new(&core.mesh, &xs_refs, &op_refs, &core.cmfd_cfg),
        |l| Ok(cpu_lanes[l].1.clone()),
    )
    .map_err(|e| format!("cpu streaming cmfd: {e:?}"))
}

/// Streams per-lane `SP3` operators into persistent GPU session caches and runs
/// `GpuBatchedResidentCmfd`, updating `vram` telemetry and `ksf_nodes_g`.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "streams per-lane operators into persistent GpuSp3SessionCache slots and runs GpuBatchedResidentCmfd"
)]
fn solve_cmfd_batch_cuda(
    ctx: &mut crate::backend::CudaBackendCtx,
    core: &G4HeroCore,
    lanes: &LaneStateVec<'_>,
    active_lanes: &[usize],
    guesses: &[Option<(&FluxVec, f64)>],
    caches: &mut [GpuSp3SessionCache],
    stats: &mut [ResidentGpuStats],
    ksf_nodes_g: &RefCell<Vec<Vec<f64>>>,
    vram: &mut VramTracker,
) -> Result<Vec<Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>>, String> {
    let n_active = active_lanes.len();
    let n_hex = core.map.assemblies.len();
    let nz = core.mesh.nz();
    let cph = core.mesh.base_2d().cells_per_hex();
    let rt = &ctx.rt;
    let lib = &ctx.lib;
    let use_compact = gpu_compact_sp3_enabled();
    if let Ok((free, total)) = rt.context().mem_get_info() {
        let used = vram.sample_used(free, total);
        if vram.before == 0 {
            vram.before = used;
        }
    }
    let ksf_locks: Vec<std::sync::Mutex<Vec<f64>>> = (0..n_active)
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();
    let during_cell = std::cell::Cell::new(0_usize);
    let sols = {
        let mut slot_iter = caches.iter_mut().zip(stats.iter_mut()).enumerate();
        let mut shared_geom: Option<std::sync::Arc<SharedResidentGeom>> = None;
        let prepared_lanes: RefCell<Vec<GpuResidentCmfd<'_>>> =
            RefCell::new(Vec::with_capacity(n_active));
        solve_eigenvalue_cmfd_resident_batched_streaming_pipelined(
            &core.mesh,
            n_active,
            guesses,
            &core.eigen_cfg,
            &core.cmfd_cfg,
            &core.replica_tol,
            |local_l| {
                let orig_l = active_lanes[local_l];
                let (xs, op) = build_lane_xs_op_with_provider(
                    core,
                    &lanes.bundles[orig_l],
                    &lanes.providers[orig_l],
                    &lanes.t_eff[orig_l],
                    &lanes.t_na[orig_l],
                    &lanes.rho_na[orig_l],
                    PrecondKind::BlockJacobi,
                    use_compact,
                )
                .map_err(atome_neutronics::NeutronicsError::InvalidInput)?;
                let ksf = extract_ksf_node_g(&xs, n_hex, nz, cph)
                    .map_err(atome_neutronics::NeutronicsError::InvalidInput)?;
                if let Ok(mut guard) = ksf_locks[local_l].lock() {
                    *guard = ksf;
                }
                Ok((xs, op))
            },
            |l, _xs, op, tables| {
                let (slot_idx, (cache, stat)) = slot_iter.next().ok_or_else(|| {
                    atome_neutronics::NeutronicsError::InvalidInput(
                        "streaming lane cache exhausted".to_owned(),
                    )
                })?;
                if slot_idx != l {
                    return Err(atome_neutronics::NeutronicsError::InvalidInput(
                        format!("streaming lane slot mismatch {slot_idx} != {l}"),
                    ));
                }
                let lane = GpuResidentCmfd::new_streaming_with_shared_geom(
                    rt,
                    lib,
                    cache,
                    op,
                    tables,
                    &mut shared_geom,
                    stat,
                )?;
                prepared_lanes
                    .borrow_mut()
                    .push(lane.with_device_coarse(false));
                Ok(())
            },
            || {
                let prep = std::mem::take(&mut *prepared_lanes.borrow_mut());
                let backend = GpuBatchedResidentCmfd::from_prepared_lanes(rt, lib, prep)?;
                if let Ok((free, total)) = rt.context().mem_get_info() {
                    during_cell.set(total.saturating_sub(free));
                }
                Ok(backend)
            },
            |local_l| {
                let orig_l = active_lanes[local_l];
                build_lane_xs_op_with_provider(
                    core,
                    &lanes.bundles[orig_l],
                    &lanes.providers[orig_l],
                    &lanes.t_eff[orig_l],
                    &lanes.t_na[orig_l],
                    &lanes.rho_na[orig_l],
                    PrecondKind::BlockJacobi,
                    false,
                )
                .map(|(_, op)| op)
                .map_err(atome_neutronics::NeutronicsError::InvalidInput)
            },
        )
        .map_err(|e| format!("gpu streaming cmfd: {e:?}"))?
    };
    {
        let mut dst = ksf_nodes_g.borrow_mut();
        for (slot, m) in dst.iter_mut().zip(ksf_locks) {
            if let Ok(v) = m.into_inner() {
                *slot = v;
            }
        }
    }
    let during = during_cell.get();
    let after_info = rt.context().mem_get_info();
    if during > 0 {
        vram.during = vram.during.max(during);
        vram.peak = vram.peak.max(during);
        ctx.note_used_vram(during);
    }
    if let Ok((free, total)) = after_info {
        let after = vram.sample_used(free, total);
        vram.after = after;
        ctx.note_used_vram(after);
    }
    Ok(sols)
}

/// Solves one replica's Tier 1 multi-channel `TH`, reconstructs `117,493` pin powers, and
/// evaluates paired peak-pin temperatures for `RegimeB` (or CPU fallback).
fn solve_lane_th_tier1(
    core: &G4HeroCore,
    th_model: &MultiChannelThModel,
    prev_th: &ThField,
    bundle: &NuclearDataBundle,
    power: &NormalizedPower,
    k_hot: f64,
) -> Result<(ThField, SpxBepuOut), String> {
    let th = th_model
        .solve_steady_with_guess(&power.p_nodes_w, &core.bc, Some(prev_th))
        .map_err(|e| format!("tier1 th: {e:?}"))?;
    let th_energy_bal_rel_err = steady_energy_balance_rel_error(&th, &power.p_nodes_w)
        .map_err(|e| format!("tier1 energy bal: {e:?}"))?;
    let n_hex = core.map.assemblies.len();
    let nz = core.mesh.nz();
    let sa_tilt: Vec<f64> = core
        .map
        .assemblies
        .iter()
        .map(|sa| 0.05 * (usize_to_f64(sa.ring) / usize_to_f64(core.map.outer_ring)))
        .collect();
    let recon =
        reconstruct_core_pin_powers(&core.map, &power.sa_power_w, Some(&sa_tilt), bundle)
            .map_err(|e| format!("pin recon: {e:?}"))?;
    let mask_mox: Vec<bool> = core
        .map
        .assemblies
        .iter()
        .map(|sa| {
            matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            )
        })
        .collect();
    let pk = solve_paired_peak_pins(
        th_model,
        &th,
        &power.p_nodes_w,
        &recon.fq_per_sa,
        &mask_mox,
    )
    .map_err(|e| format!("paired peak pins: {e:?}"))?;
    let mdot_tot: f64 = th.mdot_ch.iter().map(|m| m.get()).sum();
    let mdot_rb: f64 = core
        .map
        .assemblies
        .iter()
        .enumerate()
        .filter(|&(_, sa)| sa.zone == AssemblyZone::RadialBlanket)
        .map(|(c, _)| th.mdot_ch[c].get())
        .sum();
    let t_na_out_max_k = (0..n_hex)
        .map(|c| th.t_na[c * nz + nz - 1].get())
        .fold(0.0_f64, f64::max);
    let out = bepu_out(&SpxCoupledOut {
        k_hot,
        q_w_cm3: power.q_cells.clone(),
        sa_power_w: power.sa_power_w.clone(),
        th: th.clone(),
        th_energy_bal_rel_err,
        rb_flow_frac_pct: 100.0 * mdot_rb / mdot_tot,
        t_na_out_max_k,
        recon,
        pk,
    })?;
    Ok((th, out))
}

// - structures section                                                               - //
/// Homogeneous Tier 2b subchannel specification paired with its core assembly indices.
#[cfg(feature = "cuda")]
struct Tier2bGroupMeta {
    spec: SubchannelAssemblySpec,
    sa_indices: Vec<usize>,
}

// - functions section                                                                - //
/// Builds the homogeneous `MOX` (271-pin) and radial blanket (91-pin) Tier 2b subchannel specs
/// and core assembly index lists.
#[cfg(feature = "cuda")]
fn build_tier2b_specs(
    core: &G4HeroCore,
) -> Result<(Tier2bGroupMeta, Tier2bGroupMeta), String> {
    let (nf, nc) = clamp_gpu_shells(core.pin_shells);
    let (nf, nc) = (nf.max(2), nc.max(1));
    let mox_graph = SubchannelGraph::superphenix_mox_271()
        .map_err(|e| format!("mox graph: {e:?}"))?;
    let rb_graph =
        SubchannelGraph::superphenix_rb_91().map_err(|e| format!("rb graph: {e:?}"))?;
    let mox_spec = SubchannelAssemblySpec {
        graph: mox_graph,
        dz_m: core.dz_m.clone(),
        k_orif_inlet: 16.5,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_mox(nf, nc))
            .map_err(|e| format!("mox pin mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    };
    let rb_spec = SubchannelAssemblySpec {
        graph: rb_graph,
        dz_m: core.dz_m.clone(),
        k_orif_inlet: 260.0,
        boiling_margin_k: 10.0,
        pin_mesh: RadialMesh::try_new(PinGeometry::superphenix_blanket(nf, nc))
            .map_err(|e| format!("rb pin mesh: {e:?}"))?,
        fuel: MoxFuelSpec::superphenix_blanket(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::ConstantH(8.5e4),
    };
    let mox_indices: Vec<usize> = core
        .map
        .assemblies
        .iter()
        .enumerate()
        .filter(|(_, sa)| {
            matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            )
        })
        .map(|(i, _)| i)
        .collect();
    let rb_indices: Vec<usize> = core
        .map
        .assemblies
        .iter()
        .enumerate()
        .filter(|(_, sa)| sa.zone == AssemblyZone::RadialBlanket)
        .map(|(i, _)| i)
        .collect();
    Ok((
        Tier2bGroupMeta {
            spec: mox_spec,
            sa_indices: mox_indices,
        },
        Tier2bGroupMeta {
            spec: rb_spec,
            sa_indices: rb_indices,
        },
    ))
}

/// Computes the largest replica chunk size in `1..=b_len` whose sequential MOX/RB Tier 2b peak
/// footprint (`max(mox_core, rb_core) * 1.25` per core plus fixed GPU-wide `tdma_local` scratch)
/// fits within `75 %` of currently free VRAM.
#[cfg(any(feature = "cuda", test))]
fn compute_th_chunk_cores_from_bytes(
    free_bytes: usize,
    mox_core_bytes: usize,
    rb_core_bytes: usize,
    tdma_local_bytes: usize,
    b_len: usize,
) -> usize {
    let per_core_bytes = usize_to_f64(mox_core_bytes.max(rb_core_bytes)) * 1.25;
    let usable_free =
        (0.75 * usize_to_f64(free_bytes) - usize_to_f64(tdma_local_bytes)).max(0.0);
    let fit =
        atome_kernel::cast::f64_to_usize_trunc(usable_free / per_core_bytes.max(1.0))
            .unwrap_or(1);
    fit.clamp(1, b_len.max(1))
}

/// Picks the largest replica chunk size in `1..=b_len` whose sequential Tier 2b GPU footprint
/// (MOX and RB run sequentially, sharing the GPU-wide `TDMA` scratch) fits within `75 %` of
/// currently free VRAM.
#[cfg(feature = "cuda")]
fn auto_size_th_chunk_cores(
    ctx: &crate::backend::CudaBackendCtx,
    n_mox: usize,
    n_rb: usize,
    nz: usize,
    pin_shells: (usize, usize),
    b_len: usize,
) -> Result<usize, String> {
    let (nf, nc) = clamp_gpu_shells(pin_shells);
    let nr = (nf + nc).clamp(1, 64);
    let local_slots = if nr <= 32 { 32_usize } else { 64_usize };
    let tdma_local = 32_768_usize.saturating_mul(3 * local_slots * 8);
    let mox_core = estimate_tier2b_th_vram_bytes(n_mox, 0, nz, nr)
        .map_err(|e| format!("tier2b mox vram est: {e:?}"))?
        .saturating_sub(tdma_local);
    let rb_core = estimate_tier2b_th_vram_bytes(0, n_rb, nz, nr)
        .map_err(|e| format!("tier2b rb vram est: {e:?}"))?
        .saturating_sub(tdma_local);
    let (free, _) = ctx
        .rt
        .context()
        .mem_get_info()
        .map_err(|e| format!("tier2b mem_get_info: {e:?}"))?;
    Ok(compute_th_chunk_cores_from_bytes(
        free, mox_core, rb_core, tdma_local, b_len,
    ))
}

// - structures section                                                               - //
/// Packed host buffers for one replica chunk of a homogeneous Tier 2b GPU subchannel solve.
#[cfg(feature = "cuda")]
struct Tier2bChunkInputs {
    pwr: Vec<f64>,
    mdot: Vec<f64>,
    t_in: Vec<f64>,
    cl_sa: Vec<ClosureScales>,
    peak_pin_core: Vec<f64>,
}

// - functions section                                                                - //
/// Packs per-pin axial powers `[W]` directly in coalesced `[sa_slot][iz][pin]` device layout,
/// assembly flows `[kg/s]`, inlet temperatures `[K]`, and closure scales for replicas `range`
/// of one homogeneous SA group in parallel across assemblies.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "packs per-core Tier 2b pin powers, mdot, and per-SA closure vectors for a GPU chunk"
)]
fn pack_tier2b_chunk_inputs(
    core: &G4HeroCore,
    meta: &Tier2bGroupMeta,
    bundles: &[NuclearDataBundle],
    powers: &[NormalizedPower],
    th_fields: &[ThField],
    closures: &[ClosureScales],
    active_lanes: &[usize],
    qr_map: &HashMap<(i32, i32), usize>,
    range: std::ops::Range<usize>,
) -> Tier2bChunkInputs {
    let nz = core.mesh.nz();
    let n_pins = meta.spec.graph.n_pins;
    let inv_pins = 1.0_f64 / usize_to_f64(n_pins);
    let n_chunk = range.len();
    let n_sa_core = meta.sa_indices.len();
    let n_sa_tot = n_chunk * n_sa_core;
    let sa_stride = nz * n_pins;
    let mut pwr = vec![0.0_f64; n_sa_tot * sa_stride];
    let mut mdot = vec![0.0_f64; n_sa_tot];
    let t_in = vec![668.15_f64; n_sa_tot];
    let mut cl_sa = vec![ClosureScales::default(); n_sa_tot];
    let mut sa_pk_pins = vec![0.0_f64; n_sa_tot];
    let start_k = range.start;

    pwr.par_chunks_mut(sa_stride)
        .zip(mdot.par_iter_mut())
        .zip(cl_sa.par_iter_mut())
        .zip(sa_pk_pins.par_iter_mut())
        .enumerate()
        .for_each(|(sa_slot, (((pwr_sa, m_slot), c_slot), pk_slot))| {
            let local_k = sa_slot / n_sa_core;
            let local_sa_idx = sa_slot % n_sa_core;
            let k = start_k + local_k;
            let orig_l = active_lanes[k];
            let sa_idx = meta.sa_indices[local_sa_idx];
            let factors = crate::pin_tilt::build_sa_pin_factors_from_bundle(
                &core.map,
                &bundles[orig_l],
                &powers[k].sa_power_w,
                sa_idx,
                &meta.spec.graph,
                qr_map,
            );
            let sa_ax = &powers[k].p_nodes_w[sa_idx * nz..(sa_idx + 1) * nz];
            let mut pin_tots = vec![0.0_f64; n_pins];
            for (iz, &pn) in sa_ax.iter().enumerate() {
                let scale_iz = inv_pins * pn;
                let row = &mut pwr_sa[iz * n_pins..(iz + 1) * n_pins];
                for ((dst, &pf), ptot) in row.iter_mut().zip(&factors).zip(&mut pin_tots)
                {
                    let q = pf * scale_iz;
                    *dst = q;
                    *ptot += q;
                }
            }
            *pk_slot = pin_tots.into_iter().fold(0.0_f64, f64::max);
            *m_slot = th_fields[k].mdot_ch[sa_idx].get();
            *c_slot = closures[orig_l];
        });

    let peak_pin_core: Vec<f64> = (0..n_chunk)
        .map(|local_k| {
            sa_pk_pins[local_k * n_sa_core..(local_k + 1) * n_sa_core]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .collect();
    Tier2bChunkInputs {
        pwr,
        mdot,
        t_in,
        cl_sa,
        peak_pin_core,
    }
}

/// Copies one homogeneous SA group's Tier 2b GPU summary back into `th` and returns
/// `(t_fuel_peak, t_clad_in_peak, t_na_out_max, min_boil_margin)` `[K]`.
#[cfg(feature = "cuda")]
fn apply_tier2b_group_feedback(
    meta: &Tier2bGroupMeta,
    out: &atome_cuda::GpuSubchannelBatchSummaryOut,
    th: &mut ThField,
    local_core_offset: usize,
    nz: usize,
) -> Result<(f64, f64, f64, f64), String> {
    let eos = SodiumFinkLeibowitz;
    let n_sa_core = meta.sa_indices.len();
    let mut tf_peak = 0.0_f64;
    let mut tci_peak = 0.0_f64;
    let mut tna_out_max = 0.0_f64;
    let mut min_boil_margin = f64::INFINITY;

    for (local_sa_idx, &sa_idx) in meta.sa_indices.iter().enumerate() {
        let sa_slot = local_core_offset * n_sa_core + local_sa_idx;
        let base = sa_slot * nz;
        for iz in 0..nz {
            let slot = base + iz;
            let t_na_avg = out.t_na_avg_k[slot];
            let t_na_max = out.t_na_max_k[slot];
            let t_sat = eos
                .saturation_temp(th.p_na[sa_idx * nz + iz])
                .map_err(|e| format!("t_sat: {e:?}"))?
                .get();
            min_boil_margin = min_boil_margin.min(t_sat - t_na_max);
            if iz + 1 == nz {
                tna_out_max = tna_out_max.max(t_na_max);
            }
            let rho_na_avg = eos
                .density(Kelvin::new(t_na_avg), th.p_na[sa_idx * nz + iz])
                .map_err(|e| format!("rho_na tier2b: {e:?}"))?;
            tf_peak = tf_peak.max(out.t_fuel_max_k[slot]);
            tci_peak = tci_peak.max(out.t_clad_in_max_k[slot]);
            let node = sa_idx * nz + iz;
            th.t_na[node] = Kelvin::new(t_na_avg);
            th.rho_na[node] = rho_na_avg;
            th.t_eff[node] = Kelvin::new(out.t_fuel_avg_k[slot]);
        }
    }
    Ok((tf_peak, tci_peak, tna_out_max, min_boil_margin))
}

/// Merges `MOX` and radial blanket Tier 2b GPU summaries with bypass coolant outlet temperatures
/// to update `th_next` and append [`SpxBepuOut`] rows for the chunk.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "merges MOX and RB Tier 2b GPU subchannel summaries into ThField and SpxBepuOut"
)]
fn merge_tier2b_chunk_outputs(
    core: &G4HeroCore,
    mox_meta: &Tier2bGroupMeta,
    rb_meta: &Tier2bGroupMeta,
    mox_out: &atome_cuda::GpuSubchannelBatchSummaryOut,
    rb_out: &atome_cuda::GpuSubchannelBatchSummaryOut,
    mox_pk_pin: &[f64],
    rb_pk_pin: &[f64],
    th_next: &mut [ThField],
    k_hots: &[f64],
    solidus: f64,
    chunk_start: usize,
    outs: &mut Vec<SpxBepuOut>,
) -> Result<(), String> {
    let nz = core.mesh.nz();
    for local_k in 0..mox_pk_pin.len() {
        let k = chunk_start + local_k;
        let (mox_tf, mox_tci, mox_tna, mox_boil) =
            apply_tier2b_group_feedback(mox_meta, mox_out, &mut th_next[k], local_k, nz)?;
        let (rb_tf, rb_tci, rb_tna, rb_boil) =
            apply_tier2b_group_feedback(rb_meta, rb_out, &mut th_next[k], local_k, nz)?;
        let bypass_tna_out = core
            .map
            .assemblies
            .iter()
            .enumerate()
            .filter(|(_, sa)| {
                !matches!(
                    sa.zone,
                    AssemblyZone::InnerCoreMox
                        | AssemblyZone::OuterCoreMox
                        | AssemblyZone::RadialBlanket
                )
            })
            .map(|(c, _)| th_next[k].t_na[c * nz + nz - 1].get())
            .fold(0.0_f64, f64::max);
        let t_fuel_peak_k = mox_tf.max(rb_tf);
        let t_clad_inner_peak_k = mox_tci.max(rb_tci);
        let t_na_out_max_k = mox_tna.max(rb_tna).max(bypass_tna_out);
        let min_boil_margin_k = mox_boil.min(rb_boil);
        let peak_pin_w = mox_pk_pin[local_k].max(rb_pk_pin[local_k]);
        outs.push(SpxBepuOut {
            k_hot: k_hots[k],
            t_fuel_peak_k,
            t_clad_inner_peak_k,
            t_na_out_max_k,
            min_boil_margin_k,
            peak_pin_w,
            melt_margin_k: solidus - t_fuel_peak_k,
        });
    }
    Ok(())
}

/// Solves fluid-only Tier 1 flow splits in parallel on CPU followed by VRAM-chunked Tier 2b GPU
/// subchannel + radial pin `TDMA` for `RegimeA`, returning updated `TH` fields, outputs, and chunk
/// size.
#[cfg(feature = "cuda")]
#[allow(
    clippy::too_many_arguments,
    reason = "solves Tier 1 flow-split + Tier 2b GPU scaled subchannel TH chunked to preserve VRAM"
)]
fn solve_batch_th_tier2b_gpu(
    ctx: &mut crate::backend::CudaBackendCtx,
    core: &G4HeroCore,
    bundles: &[NuclearDataBundle],
    th_models: &[MultiChannelThModel],
    prev_th: &[ThField],
    active_lanes: &[usize],
    powers: &[NormalizedPower],
    k_hots: &[f64],
    closures: &[ClosureScales],
    vram: &mut VramTracker,
) -> Result<(Vec<ThField>, Vec<SpxBepuOut>, usize), String> {
    let n_active = active_lanes.len();
    let nz = core.mesh.nz();
    // Fluid-only Tier 1 solves flow split, channel pressures, and bypass coolant temperatures
    // without running redundant Tier 1 radial fuel-pin TDMAs on MOX/RB assemblies; parallelized
    // across active replicas for Regime A throughput.
    let mut th_next: Vec<ThField> = active_lanes
        .par_iter()
        .enumerate()
        .map(|(local_l, &orig_l)| {
            th_models[orig_l]
                .solve_steady_fluid_only_with_guess(
                    &powers[local_l].p_nodes_w,
                    &core.bc,
                    Some(&prev_th[orig_l]),
                )
                .map_err(|e| format!("tier1 mdot solve: {e:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (mox_meta, rb_meta) = build_tier2b_specs(core)?;
    let th_chunk_cores = auto_size_th_chunk_cores(
        ctx,
        mox_meta.sa_indices.len(),
        rb_meta.sa_indices.len(),
        nz,
        core.pin_shells,
        n_active,
    )?;
    let qr_map = crate::pin_tilt::build_qr_map(&core.map);
    let solidus = MoxFuelSpec::superphenix_ic()
        .solidus_temp()
        .map_err(|e| format!("MOX solidus: {e:?}"))?
        .get();
    let sub_cfg = SubchannelConfig {
        pin_cfg: core.th_model_base.cfg.pin_cfg,
        ..SubchannelConfig::default()
    };
    let sub = GpuSubchannelEngine::new(&ctx.rt, &ctx.lib);
    let mut outs = Vec::with_capacity(n_active);

    for chunk_start in (0..n_active).step_by(th_chunk_cores) {
        let chunk_end = (chunk_start + th_chunk_cores).min(n_active);
        let mox_in = pack_tier2b_chunk_inputs(
            core,
            &mox_meta,
            bundles,
            powers,
            &th_next,
            closures,
            active_lanes,
            &qr_map,
            chunk_start..chunk_end,
        );
        let mox_out = sub
            .solve_homogeneous_batch_steady_scaled_summary_dev_layout(
                &mox_meta.spec,
                &mox_in.pwr,
                &mox_in.mdot,
                &mox_in.t_in,
                core.bc.p_out.get(),
                &sub_cfg,
                &mox_in.cl_sa,
                true,
            )
            .map_err(|e| format!("gpu tier2b mox: {e:?}"))?;

        let rb_in = pack_tier2b_chunk_inputs(
            core,
            &rb_meta,
            bundles,
            powers,
            &th_next,
            closures,
            active_lanes,
            &qr_map,
            chunk_start..chunk_end,
        );
        let rb_out = sub
            .solve_homogeneous_batch_steady_scaled_summary_dev_layout(
                &rb_meta.spec,
                &rb_in.pwr,
                &rb_in.mdot,
                &rb_in.t_in,
                core.bc.p_out.get(),
                &sub_cfg,
                &rb_in.cl_sa,
                true,
            )
            .map_err(|e| format!("gpu tier2b rb: {e:?}"))?;

        if let Ok((free, total)) = ctx.rt.context().mem_get_info() {
            let _ = vram.sample_used(free, total);
        }
        merge_tier2b_chunk_outputs(
            core,
            &mox_meta,
            &rb_meta,
            &mox_out,
            &rb_out,
            &mox_in.peak_pin_core,
            &rb_in.peak_pin_core,
            &mut th_next,
            k_hots,
            solidus,
            chunk_start,
            &mut outs,
        )?;
    }
    ctx.note_used_vram(vram.peak);
    Ok((th_next, outs, th_chunk_cores))
}

/// Maximum element-wise absolute difference between equal-length slices `a` and `b`.
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// Relative `L2` difference `||a - b||_2 / ||b||_2` (returns `0.0` when `||b||_2 == 0`).
fn rel_l2_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    if den > 0.0 { (num / den).sqrt() } else { 0.0 }
}

/// Re-solves replica `0` with the single-lane resident `1G-odCMFD` solver and returns
/// `|k_batched - k_resident|`.
fn run_replica0_parity(
    core: &G4HeroCore,
    bundle0: &NuclearDataBundle,
    node_th: (&[f64], &[f64], &[f64]),
    guess0: (&FluxVec, f64),
    k_batched: f64,
    backend: &mut ComputeBackend,
) -> Result<f64, String> {
    let (t_eff0, t_na0, rho_na0) = node_th;
    let precond = backend.precond_kind();
    let (xs0, op0) = build_lane_xs_op(core, bundle0, t_eff0, t_na0, rho_na0, precond)?;
    let sol = match backend {
        ComputeBackend::Cpu => solve_eigenvalue_cmfd_resident(
            &core.mesh,
            &xs0,
            &op0,
            &core.eigen_cfg,
            &core.cmfd_cfg,
            &core.replica_tol,
            Some(guess0),
            |t| Ok(HostResidentBackend::new(&op0, t)),
        ),
        #[cfg(feature = "cuda")]
        ComputeBackend::Cuda(ctx) => {
            let mut cache = GpuSp3SessionCache::new();
            let mut st = ResidentGpuStats::default();
            solve_eigenvalue_cmfd_resident(
                &core.mesh,
                &xs0,
                &op0,
                &core.eigen_cfg,
                &core.cmfd_cfg,
                &core.replica_tol,
                Some(guess0),
                |t| {
                    GpuResidentCmfd::new(&ctx.rt, &ctx.lib, &mut cache, &op0, t, &mut st)
                        .map(|b| b.with_device_coarse(false))
                        .map_err(Into::into)
                },
            )
        }
    }
    .map_err(|e| format!("replica-0 parity solve: {e:?}"))?;
    Ok((k_batched - sol.solution.keff).abs())
}

// - structures section                                                               - //
/// `BatchSolver` adapter executing Picard-coupled batched `1G-odCMFD` and `TH` across replica
/// lanes while tracking VRAM and timing totals.
pub(super) struct G4HeroBatchSolver<'a> {
    pub(super) core: &'a G4HeroCore,
    pub(super) backend: &'a mut ComputeBackend,
    pub(super) edits: Vec<Vec<NdEdit>>,
    pub(super) closures: Vec<ClosureScales>,
    pub(super) lanes: usize,
    pub(super) parity: bool,
    pub(super) failed: Vec<(usize, String)>,
    pub(super) vram: VramTracker,
    pub(super) th_chunk_cores: usize,
    pub(super) picard_iters_total: usize,
    pub(super) neutronics_s: f64,
    pub(super) th_s: f64,
    pub(super) parity_abs_dk: Option<(f64, f64, f64)>,
    pub(super) capture_nodal_powers: Option<Vec<Vec<f64>>>,
}

/// Per-replica perturbed nuclear-data bundles, `TH` models, and closure scales for one batch.
struct BatchPrep {
    bundles: Vec<NuclearDataBundle>,
    th_models: Vec<MultiChannelThModel>,
    #[cfg_attr(
        not(feature = "cuda"),
        allow(dead_code, reason = "passed to Tier 2b GPU TH under --features cuda")
    )]
    closures: Vec<ClosureScales>,
}

/// Per-lane Picard iteration state, previous iterates, and convergence flags for one batch.
struct BatchPicardState {
    t_eff: Vec<Vec<f64>>,
    t_na: Vec<Vec<f64>>,
    rho_na: Vec<Vec<f64>>,
    th_fields: Vec<ThField>,
    prev_fluxes: Vec<FluxVec>,
    prev_ks: Vec<f64>,
    prev_p_nodes: Vec<Vec<f64>>,
    final_outs: Vec<Option<SpxBepuOut>>,
    converged: Vec<bool>,
    r0_last_guess: Option<(FluxVec, f64)>,
}

impl BatchPicardState {
    // constructors
    /// Initializes all `b_len` lanes from `core`'s nominal coupled state.
    fn new(core: &G4HeroCore, b_len: usize) -> Self {
        let n_nodes = core.map.assemblies.len() * core.mesh.nz();
        let nom_te: Vec<f64> = core.nominal_th.t_eff.iter().map(|v| v.get()).collect();
        let nom_tn: Vec<f64> = core.nominal_th.t_na.iter().map(|v| v.get()).collect();
        Self {
            t_eff: vec![nom_te; b_len],
            t_na: vec![nom_tn; b_len],
            rho_na: vec![core.nominal_th.rho_na.clone(); b_len],
            th_fields: vec![core.nominal_th.clone(); b_len],
            prev_fluxes: vec![core.nominal_flux.clone(); b_len],
            prev_ks: vec![core.nominal_k; b_len],
            prev_p_nodes: vec![vec![0.0_f64; n_nodes]; b_len],
            final_outs: vec![None; b_len],
            converged: vec![false; b_len],
            r0_last_guess: None,
        }
    }

    /// Updates active lane states with new iterates and returns `true` when every lane satisfies
    /// `dk < 1e-6`, `dT_eff < 0.2 K`, `dT_na < 0.1 K`, and relative nodal power change `< 1e-4`.
    fn update_and_check_active(
        &mut self,
        iter: usize,
        active_lanes: &[usize],
        proj: ProjectedBatch,
        th_next: Vec<ThField>,
        outs: &[SpxBepuOut],
    ) -> bool {
        for (local_l, (flux_l, th_l)) in proj.fluxes.into_iter().zip(th_next).enumerate()
        {
            let orig_l = active_lanes[local_l];
            let te_new: Vec<f64> = th_l.t_eff.iter().map(|v| v.get()).collect();
            let tn_new: Vec<f64> = th_l.t_na.iter().map(|v| v.get()).collect();
            let dk = (proj.k_hots[local_l] - self.prev_ks[orig_l]).abs();
            let dt_eff = max_abs_diff(&te_new, &self.t_eff[orig_l]);
            let dt_na = max_abs_diff(&tn_new, &self.t_na[orig_l]);
            let dp_rel = if iter == 0 {
                1.0
            } else {
                rel_l2_diff(&proj.powers[local_l].p_nodes_w, &self.prev_p_nodes[orig_l])
            };
            self.converged[orig_l] =
                dk < 1.0e-6 && dt_eff < 0.2 && dt_na < 0.1 && dp_rel < 1.0e-4;
            self.t_eff[orig_l] = te_new;
            self.t_na[orig_l] = tn_new;
            self.rho_na[orig_l].clone_from(&th_l.rho_na);
            self.th_fields[orig_l] = th_l;
            self.prev_fluxes[orig_l] = flux_l;
            self.prev_ks[orig_l] = proj.k_hots[local_l];
            self.prev_p_nodes[orig_l].clone_from(&proj.powers[local_l].p_nodes_w);
            self.final_outs[orig_l] = Some(outs[local_l]);
        }
        self.converged.iter().all(|&c| c)
    }
}

/// Power-normalized `CMFD` outputs (nodal/cell powers, `k_hot`, fluxes) for one batch iteration.
struct ProjectedBatch {
    powers: Vec<NormalizedPower>,
    k_hots: Vec<f64>,
    fluxes: Vec<FluxVec>,
}

impl G4HeroBatchSolver<'_> {
    // functions
    /// Builds perturbed bundles and closure-scaled `TH` models for replicas `first..first + b_len`.
    fn build_batch_th_models(
        &self,
        first: usize,
        b_len: usize,
    ) -> Result<BatchPrep, String> {
        let mut bundles = Vec::with_capacity(b_len);
        let mut th_models = Vec::with_capacity(b_len);
        let mut closures = Vec::with_capacity(b_len);
        for i in 0..b_len {
            let r = first + i;
            bundles.push(perturbed_bundle(&self.core.bundle, &self.edits[r])?);
            let cl = self.closures[r];
            let mut m = self
                .core
                .th_model_base
                .clone()
                .with_closure_scales(cl)
                .map_err(|e| format!("replica {r} closures: {e:?}"))?;
            m.cfg.pin_cfg.check_melt = false;
            th_models.push(m);
            closures.push(cl);
        }
        Ok(BatchPrep {
            bundles,
            th_models,
            closures,
        })
    }

    /// Dispatches one batched `1G-odCMFD` solve to the active CPU or CUDA backend.
    fn solve_cmfd_dispatch(
        &mut self,
        lanes: &LaneStateVec<'_>,
        active_lanes: &[usize],
        guesses: &[Option<(&FluxVec, f64)>],
        #[cfg(feature = "cuda")] caches: &mut [GpuSp3SessionCache],
        #[cfg(feature = "cuda")] stats: &mut [ResidentGpuStats],
        ksf_nodes_g: &RefCell<Vec<Vec<f64>>>,
    ) -> Result<Vec<Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>>, String>
    {
        match self.backend {
            ComputeBackend::Cpu => {
                solve_cmfd_batch_cpu(self.core, lanes, active_lanes, guesses, ksf_nodes_g)
            }
            #[cfg(feature = "cuda")]
            ComputeBackend::Cuda(ctx) => solve_cmfd_batch_cuda(
                ctx,
                self.core,
                lanes,
                active_lanes,
                guesses,
                caches,
                stats,
                ksf_nodes_g,
                &mut self.vram,
            ),
        }
    }

    /// Dispatches `TH` solves to Tier 2b GPU for `RegimeA` under CUDA or Tier 1 CPU otherwise.
    fn solve_th_dispatch(
        &mut self,
        prep: &BatchPrep,
        prev_th: &[ThField],
        active_lanes: &[usize],
        powers: &[NormalizedPower],
        k_hots: &[f64],
    ) -> Result<(Vec<ThField>, Vec<SpxBepuOut>), String> {
        #[cfg(feature = "cuda")]
        if self.core.regime == G4HeroRegime::RegimeA
            && let ComputeBackend::Cuda(ctx) = self.backend
        {
            let (th_next, outs, chunk_cores) = solve_batch_th_tier2b_gpu(
                ctx,
                self.core,
                &prep.bundles,
                &prep.th_models,
                prev_th,
                active_lanes,
                powers,
                k_hots,
                &prep.closures,
                &mut self.vram,
            )?;
            self.th_chunk_cores = self.th_chunk_cores.max(chunk_cores);
            return Ok((th_next, outs));
        }
        let res: Vec<(ThField, SpxBepuOut)> = active_lanes
            .par_iter()
            .enumerate()
            .map(|(local_l, &orig_l)| {
                solve_lane_th_tier1(
                    self.core,
                    &prep.th_models[orig_l],
                    &prev_th[orig_l],
                    &prep.bundles[orig_l],
                    &powers[local_l],
                    k_hots[local_l],
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (th_next, outs) = res.into_iter().unzip();
        Ok((th_next, outs))
    }

    /// Unwraps batched `CMFD` results, normalizes each flux to [`P_TH_CORE_W`], and projects power
    /// onto the `TH` nodal grid in parallel across replica lanes.
    fn project_cmfd_solutions(
        &self,
        first: usize,
        sols: Vec<Result<CmfdEigenSolution, atome_neutronics::NeutronicsError>>,
        ksf_nodes_g: &[Vec<f64>],
    ) -> Result<ProjectedBatch, String> {
        let n_hex = self.core.map.assemblies.len();
        let nz = self.core.mesh.nz();
        let cph = self.core.mesh.base_2d().cells_per_hex();
        let ng = self.core.bundle.manifest().num_groups;
        let vols = self.core.mesh.cell_volumes();
        let mapper = &self.core.mapper;
        let rows: Vec<(NormalizedPower, f64, FluxVec)> = sols
            .into_par_iter()
            .zip(ksf_nodes_g.par_iter())
            .enumerate()
            .map(|(l, (sol_res, ksf))| {
                let sol =
                    sol_res.map_err(|e| format!("replica {} CMFD: {e:?}", first + l))?;
                let pw = normalize_and_project_power(
                    &sol.solution.flux,
                    vols,
                    ksf,
                    mapper,
                    n_hex,
                    nz,
                    cph,
                    ng,
                )?;
                Ok((pw, sol.solution.keff, sol.solution.flux))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut powers = Vec::with_capacity(rows.len());
        let mut k_hots = Vec::with_capacity(rows.len());
        let mut fluxes = Vec::with_capacity(rows.len());
        for (pw, k_hot, flux) in rows {
            powers.push(pw);
            k_hots.push(k_hot);
            fluxes.push(flux);
        }
        Ok(ProjectedBatch {
            powers,
            k_hots,
            fluxes,
        })
    }

    /// Runs the coupled Picard fixed-point loop for replicas `first..first + b_len` and returns
    /// their [`OUTPUTS`] rows.
    #[allow(
        clippy::too_many_lines,
        reason = "drives batch Picard fixed-point loop with optional parity and nodal-power capture"
    )]
    fn solve_batch_impl(
        &mut self,
        first: usize,
        b_len: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let prep = self.build_batch_th_models(first, b_len)?;
        let providers: Vec<BondarenkoXsProvider<'_>> = prep
            .bundles
            .par_iter()
            .map(|b| {
                BondarenkoXsProvider::new(b)
                    .with_0d_fission_spectrum()
                    .without_sigma0_cache()
            })
            .collect();
        let mut st = BatchPicardState::new(self.core, b_len);
        #[cfg(feature = "cuda")]
        let mut caches: Vec<Option<GpuSp3SessionCache>> = (0..b_len)
            .map(|_| Some(GpuSp3SessionCache::new()))
            .collect();
        #[cfg(feature = "cuda")]
        let mut stats = vec![ResidentGpuStats::default(); b_len];

        for iter in 0..20_usize {
            let active_lanes: Vec<usize> =
                (0..b_len).filter(|&l| !st.converged[l]).collect();
            if active_lanes.is_empty() {
                break;
            }
            self.picard_iters_total += 1;
            if self.parity && first == 0 && !st.converged[0] {
                st.r0_last_guess = Some((st.prev_fluxes[0].clone(), st.prev_ks[0]));
            }
            let n_active = active_lanes.len();
            let ksf_nodes_g: RefCell<Vec<Vec<f64>>> =
                RefCell::new(vec![Vec::new(); n_active]);
            #[cfg(feature = "cuda")]
            let mut active_caches: Vec<GpuSp3SessionCache> = active_lanes
                .iter()
                .map(|&orig_l| caches[orig_l].take().unwrap_or_default())
                .collect();
            #[cfg(feature = "cuda")]
            let mut active_stats: Vec<ResidentGpuStats> =
                active_lanes.iter().map(|&orig_l| stats[orig_l]).collect();
            let t_neut = Instant::now();
            let sols = {
                let guesses: Vec<Option<(&FluxVec, f64)>> = active_lanes
                    .iter()
                    .map(|&orig_l| Some((&st.prev_fluxes[orig_l], st.prev_ks[orig_l])))
                    .collect();
                let lane_vecs = LaneStateVec {
                    bundles: &prep.bundles,
                    providers: &providers,
                    t_eff: &st.t_eff,
                    t_na: &st.t_na,
                    rho_na: &st.rho_na,
                };
                self.solve_cmfd_dispatch(
                    &lane_vecs,
                    &active_lanes,
                    &guesses,
                    #[cfg(feature = "cuda")]
                    &mut active_caches,
                    #[cfg(feature = "cuda")]
                    &mut active_stats,
                    &ksf_nodes_g,
                )?
            };
            self.neutronics_s += t_neut.elapsed().as_secs_f64();
            #[cfg(feature = "cuda")]
            for ((&orig_l, cache), st_l) in
                active_lanes.iter().zip(active_caches).zip(active_stats)
            {
                caches[orig_l] = Some(cache);
                stats[orig_l] = st_l;
            }

            let proj = self.project_cmfd_solutions(first, sols, &ksf_nodes_g.borrow())?;
            let t_th = Instant::now();
            let (th_next, outs) = self.solve_th_dispatch(
                &prep,
                &st.th_fields,
                &active_lanes,
                &proj.powers,
                &proj.k_hots,
            )?;
            self.th_s += t_th.elapsed().as_secs_f64();

            if let Some(ref mut cap) = self.capture_nodal_powers {
                for (local_l, &orig_l) in active_lanes.iter().enumerate() {
                    if first + orig_l < cap.len() {
                        cap[first + orig_l].clone_from(&proj.powers[local_l].p_nodes_w);
                    }
                }
            }

            let all_done =
                st.update_and_check_active(iter, &active_lanes, proj, th_next, &outs);
            #[cfg(feature = "cuda")]
            for &orig_l in &active_lanes {
                if st.converged[orig_l] {
                    caches[orig_l] = None;
                }
            }
            if all_done {
                break;
            }
        }

        #[cfg(feature = "cuda")]
        drop(caches);

        if self.parity
            && first == 0
            && let Some((ref g_phi, g_k)) = st.r0_last_guess
        {
            let abs_dk = run_replica0_parity(
                self.core,
                &prep.bundles[0],
                (&st.t_eff[0], &st.t_na[0], &st.rho_na[0]),
                (g_phi, g_k),
                st.prev_ks[0],
                self.backend,
            )?;
            self.parity_abs_dk = Some((st.prev_ks[0], st.prev_ks[0] - abs_dk, abs_dk));
            self.backend.release_sp3_cache();
        }

        let mut rows = Vec::with_capacity(b_len);
        for (l, opt) in st.final_outs.into_iter().enumerate() {
            if let Some(o) = opt {
                rows.push(out_row(&o));
            } else {
                self.failed
                    .push((first + l, "no converged output".to_owned()));
                rows.push(vec![f64::NAN; OUTPUTS.len()]);
            }
        }
        Ok(rows)
    }
}

impl BatchSolver for G4HeroBatchSolver<'_> {
    // functions
    fn output_names(&self) -> Vec<String> {
        OUTPUTS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn max_batch(&self) -> usize {
        self.lanes.max(1)
    }

    fn solve_batch(
        &mut self,
        first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError> {
        self.solve_batch_impl(first, inputs.len())
            .map_err(UqError::Solver)
    }
}

/// Seeded nuclear-data and `TH`-closure perturbation design shared across batches of a regime.
pub(super) struct EnsembleDesign {
    pub(super) model: NdModel,
    pub(super) names: Vec<String>,
    pub(super) inputs: Vec<Vec<f64>>,
    pub(super) edits: Vec<Vec<NdEdit>>,
    pub(super) closures: Vec<ClosureScales>,
}

// - functions section                                                                - //
/// Samples nuclear-data edits (covariance or synthetic) and `TH` closure multipliers for
/// `replicas` using `seed`.
pub(super) fn prepare_ensemble_design(
    core: &G4HeroCore,
    replicas: usize,
    seed: u64,
) -> Result<EnsembleDesign, String> {
    let g = core.bundle.manifest().num_groups;
    let model = nd_model(&core.bundle, replicas, seed)?;
    let n_synth = match &model {
        NdModel::Synthetic(list) => list.len(),
        NdModel::Covariance(_) => 0,
    };
    let mut params: Vec<Parameter> = match &model {
        NdModel::Synthetic(list) => list
            .iter()
            .map(|(l, z, mt)| {
                let sigma = SYNTHETIC_ND
                    .iter()
                    .find(|(_, zz, mm, _)| zz == z && mm == mt)
                    .map_or(0.0, |x| x.3);
                Parameter::new(l, sigma)
            })
            .collect(),
        NdModel::Covariance(_) => Vec::new(),
    };
    let n_cl = closure_params().len();
    params.extend(closure_params());
    let design = Design::new(seed, replicas, params, Scheme::Random);
    let sampled = design.multipliers().map_err(|e| e.to_string())?;
    let phi_g = core.core_group_flux();
    let (mut names, mut inputs, edits) =
        nd_inputs(&core.bundle, &model, g, &phi_g, &sampled);
    let closures: Vec<ClosureScales> = sampled
        .iter()
        .map(|m| {
            let c = &m[n_synth..n_synth + n_cl];
            ClosureScales {
                k_fuel: c[0],
                h_gap: c[1],
                h_conv: c[2],
                friction: c[3],
            }
        })
        .collect();
    names.extend(closure_params().iter().map(|p| p.name.clone()));
    for (row, m) in inputs.iter_mut().zip(&sampled) {
        row.extend_from_slice(&m[n_synth..n_synth + n_cl]);
    }
    Ok(EnsembleDesign {
        model,
        names,
        inputs,
        edits,
        closures,
    })
}

/// Writes `parity_check.csv` comparing batched vs single-lane resident `k_eff` on replica `0`.
fn write_parity_csv(
    out_dir: &Path,
    regime: G4HeroRegime,
    k_batched: f64,
    k_resident: f64,
    abs_dk: f64,
) -> Result<(), String> {
    let passed = abs_dk <= 1.0e-7;
    let dk_pcm = abs_dk * 1.0e5;
    let csv = format!(
        "regime,replica,k_batched,k_resident,abs_dk,dk_pcm,passed\n{},0,{k_batched:.12},{k_resident:.12},{abs_dk:.6e},{dk_pcm:.6e},{passed}\n",
        regime.as_str()
    );
    fs::write(out_dir.join("parity_check.csv"), csv)
        .map_err(|e| format!("write parity_check.csv: {e}"))
}

/// Writes `g4_hero_telemetry.csv` and human-readable `g4_hero_report.txt` for one regime.
pub(super) fn write_g4_hero_outputs(
    out_dir: &Path,
    s: &G4HeroRegimeSummary,
    backend_name: &str,
    strict_g4: bool,
) -> Result<(), String> {
    let parity_str = s
        .parity_abs_dk
        .map_or_else(|| "NA".to_owned(), |v| format!("{v:.6e}"));
    let telem = format!(
        "regime,mesh_label,cells,groups,replicas,failed,lanes,batches,backend,th_tier,total_vram_gib,vram_before_gib,vram_during_gib,vram_after_gib,peak_vram_gib,peak_vram_gb,th_chunk_cores,picard_iters_total,wall_s,neutronics_s,th_s,parity_abs_dk,strict_g4\n{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{:.3},{:.3},{:.3},{},{}\n",
        s.regime.as_str(),
        s.mesh_label,
        s.cells,
        s.groups,
        s.replicas,
        s.failed,
        s.lanes,
        s.batches,
        backend_name,
        s.th_tier,
        s.total_vram_gib,
        s.vram_before_gib,
        s.vram_during_gib,
        s.vram_after_gib,
        s.peak_vram_gib,
        s.peak_vram_gb,
        s.th_chunk_cores,
        s.picard_iters_total,
        s.wall_s,
        s.neutronics_s,
        s.th_s,
        parity_str,
        strict_g4
    );
    fs::write(out_dir.join("g4_hero_telemetry.csv"), telem)
        .map_err(|e| format!("write g4_hero_telemetry.csv: {e}"))?;

    let mut rep = String::new();
    let _ = writeln!(rep, "Atome M8c G4-Hero Simulation Report");
    let _ = writeln!(rep, "regime: {}", s.regime.as_str());
    let _ = writeln!(
        rep,
        "mesh: {} ({} cells x {} groups)",
        s.mesh_label, s.cells, s.groups
    );
    let _ = writeln!(rep, "backend: {backend_name} | th_tier: {}", s.th_tier);
    let _ = writeln!(
        rep,
        "replicas: {} (failed: {}) | lanes: {} | batches: {}",
        s.replicas, s.failed, s.lanes, s.batches
    );
    let _ = writeln!(
        rep,
        "vram: total={:.2} GiB | before={:.2} GiB | during={:.2} GiB | after={:.2} GiB | peak={:.2} GiB ({:.2} GB) | th_chunk_cores={}",
        s.total_vram_gib,
        s.vram_before_gib,
        s.vram_during_gib,
        s.vram_after_gib,
        s.peak_vram_gib,
        s.peak_vram_gb,
        s.th_chunk_cores
    );
    let _ = writeln!(
        rep,
        "physics: nominal k_hot={:.6} (k_std={:.1} pcm) | nominal T_fuel,peak={:.1} K | T_f95={} | T_f95_two_sided={}",
        s.nominal.k_hot,
        s.k_std_pcm,
        s.nominal.t_fuel_peak_k,
        s.t_fuel_upper_k
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1} K")),
        s.t_fuel_two_sided_95_95.map_or_else(
            || "n/a (requires N>=93)".to_owned(),
            |(lo, hi)| format!("[{lo:.1}, {hi:.1}] K")
        )
    );
    let _ = writeln!(
        rep,
        "timing: wall={:.2} s (neutronics={:.2} s, th={:.2} s) | picard_iters_total={} | parity_abs_dk={parity_str} | strict_g4={strict_g4}",
        s.wall_s, s.neutronics_s, s.th_s, s.picard_iters_total
    );
    fs::write(out_dir.join("g4_hero_report.txt"), rep)
        .map_err(|e| format!("write g4_hero_report.txt: {e}"))
}

/// Queries total GPU VRAM `[GiB]` and rejects non-CUDA or `< 85 GiB` devices when `--strict-g4`
/// is set.
pub(super) fn check_strict_g4_pre(
    opts: &G4HeroOpts,
    backend: &ComputeBackend,
) -> Result<f64, String> {
    #[cfg(feature = "cuda")]
    if let ComputeBackend::Cuda(ctx) = backend {
        let (_, total) = ctx
            .rt
            .context()
            .mem_get_info()
            .map_err(|e| format!("mem_get_info: {e:?}"))?;
        let total_gib = usize_to_f64(total) / GIB_F64;
        if opts.strict_g4 && total_gib < 85.0 {
            return Err(format!(
                "--strict-g4 failed: GPU total VRAM {total_gib:.2} GiB < 85.0 GiB"
            ));
        }
        return Ok(total_gib);
    }
    let _ = backend;
    if opts.strict_g4 {
        return Err("--strict-g4 requires CUDA GPU backend (--backend gpu)".to_owned());
    }
    Ok(0.0)
}

/// Solves a 1-lane coupled Tier 2b GPU nominal for Regime A (fixes Catch #3 nominal mismatch
/// and directly benchmarks Feat 4 row 2: full-core coupled Tier 2b steady-state solve).
pub(super) fn solve_regime_a_tier2b_nominal(
    core: &G4HeroCore,
    backend: &mut ComputeBackend,
) -> Result<SpxBepuOut, String> {
    let t_nom2b = Instant::now();
    let mut nom_solver = G4HeroBatchSolver {
        core,
        backend,
        edits: vec![Vec::new()],
        closures: vec![ClosureScales::default()],
        lanes: 1,
        parity: false,
        failed: Vec::new(),
        vram: VramTracker::default(),
        th_chunk_cores: 1,
        picard_iters_total: 0,
        neutronics_s: 0.0,
        th_s: 0.0,
        parity_abs_dk: None,
        capture_nodal_powers: None,
    };
    let nom_rows = nom_solver.solve_batch_impl(0, 1)?;
    let nom_wall = t_nom2b.elapsed().as_secs_f64();
    let r = &nom_rows[0];
    let nom2b = SpxBepuOut {
        k_hot: r[0],
        t_fuel_peak_k: r[1],
        t_clad_inner_peak_k: r[2],
        t_na_out_max_k: r[3],
        min_boil_margin_k: r[4],
        peak_pin_w: r[5],
        melt_margin_k: r[6],
    };
    println!(
        "[m8c_g4_hero] Regime A coupled Tier 2b nominal (Feat 4 row 2): k_hot={:.6} T_fuel,peak={:.1} K wall={:.2}s (neut={:.2}s, th={:.2}s, peak_vram={:.2} GiB)",
        nom2b.k_hot,
        nom2b.t_fuel_peak_k,
        nom_wall,
        nom_solver.neutronics_s,
        nom_solver.th_s,
        nom_solver.vram.peak_gib(),
    );
    Ok(nom2b)
}

/// Executes a full ensemble run for one [`G4HeroRegime`], writes CSV/report/CDF artifacts, and
/// returns its summary telemetry.
#[allow(
    clippy::too_many_lines,
    reason = "dispatches opt-in ATG screening or standard Wave 4 coupled ensemble run"
)]
fn run_single_regime(
    out_dir: &Path,
    opts: &G4HeroOpts,
    regime: G4HeroRegime,
    total_vram_gib_pre: f64,
    backend: &mut ComputeBackend,
) -> Result<G4HeroRegimeSummary, String> {
    if opts.atg_screen {
        return crate::bepu::atg_screen::run_single_regime_atg_screened(
            out_dir,
            opts,
            regime,
            total_vram_gib_pre,
            backend,
        );
    }
    let t0 = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let core = build_g4_hero_core(opts, regime, backend)?;
    let design = prepare_ensemble_design(&core, opts.replicas, opts.seed)?;
    let lanes = opts
        .lanes
        .unwrap_or_else(|| regime.default_lanes())
        .clamp(1, 64)
        .min(opts.replicas);
    let th_tier = match (regime, backend.is_cuda()) {
        (G4HeroRegime::RegimeA, true) => "tier2b_gpu_scaled",
        (G4HeroRegime::RegimeA, false) => "tier1_cpu_fallback",
        (G4HeroRegime::RegimeB, _) => "tier1_parallel",
    };

    let (
        run,
        failed,
        failed_list,
        vram,
        th_chunk_cores,
        picard_iters_total,
        neutronics_s,
        th_s,
        parity,
        captured_powers,
    ) = {
        let mut solver = G4HeroBatchSolver {
            core: &core,
            backend,
            edits: design.edits,
            closures: design.closures,
            lanes,
            parity: opts.parity,
            failed: Vec::new(),
            vram: VramTracker::default(),
            th_chunk_cores: usize::from(
                regime == G4HeroRegime::RegimeA && opts.backend == "gpu",
            ),
            picard_iters_total: 0,
            neutronics_s: 0.0,
            th_s: 0.0,
            parity_abs_dk: None,
            capture_nodal_powers: Some(vec![Vec::new(); opts.replicas]),
        };
        let mut run = run_ensemble(&design.names, design.inputs, &mut solver)
            .map_err(|e| e.to_string())?;
        let failed = run.summarize_finite();
        let captured_powers = solver.capture_nodal_powers.unwrap_or_default();
        (
            run,
            failed,
            solver.failed,
            solver.vram,
            solver.th_chunk_cores,
            solver.picard_iters_total,
            solver.neutronics_s,
            solver.th_s,
            solver.parity_abs_dk,
            captured_powers,
        )
    };
    let nominal_out = if regime == G4HeroRegime::RegimeA && backend.is_cuda() {
        solve_regime_a_tier2b_nominal(&core, backend)?
    } else {
        core.nominal_out
    };
    write_bepu_inputs_spec_csv(out_dir, &design.model, opts.replicas, opts.seed)?;
    write_steady_outputs(out_dir, opts.seed, &run, &nominal_out, &failed_list)?;
    // Insight 5: Archive pooled ensemble nodal power tensor in binary .atgtt format.
    if captured_powers.len() >= 2 && captured_powers.iter().any(|p| !p.is_empty()) {
        let n_hex = core.map.assemblies.len();
        let nz = core.mesh.nz();
        let n_r = captured_powers.len();
        if n_hex > 0 && nz > 0 {
            let n_bins = 16_usize.min(n_hex);
            let bin_sz = n_hex.div_ceil(n_bins);
            let mut tensor = vec![0.0_f64; n_bins * nz * n_r];
            for (s, p_vec) in captured_powers.iter().enumerate() {
                for sa in 0..n_hex {
                    let b = (sa / bin_sz).min(n_bins - 1);
                    for iz in 0..nz {
                        let src = sa * nz + iz;
                        if src < p_vec.len() {
                            tensor[(b * nz + iz) * n_r + s] += p_vec[src];
                        }
                    }
                }
            }
            if let Ok(comp) = compress_flux_trajectory_atg(
                &tensor,
                &[n_bins, nz, n_r],
                1.0e-4,
                Some(23),
            ) {
                fs::write(out_dir.join("nodal_power.atgtt"), comp.to_bytes())
                    .map_err(|e| format!("write nodal_power.atgtt: {e}"))?;
                fs::write(
                    out_dir.join("nodal_power_atg_manifest.csv"),
                    comp.format_manifest_csv(),
                )
                .map_err(|e| format!("write nodal_power_atg_manifest.csv: {e}"))?;
            }
        }
    }
    if let Some((kb, kr, dk)) = parity {
        write_parity_csv(out_dir, regime, kb, kr, dk)?;
    }

    let total_vram_gib = if vram.total > 0 {
        vram.total_gib()
    } else {
        total_vram_gib_pre
    };
    let peak_vram_gb = vram.peak_gb();
    if opts.strict_g4 && peak_vram_gb < 80.0 {
        return Err(format!(
            "--strict-g4 failed: peak VRAM {peak_vram_gb:.2} GB < 80.0 GB"
        ));
    }

    let summary = G4HeroRegimeSummary {
        regime,
        mesh_label: core.mesh_label.clone(),
        cells: core.mesh.num_cells(),
        groups: core.bundle.manifest().num_groups,
        replicas: opts.replicas,
        failed,
        lanes,
        batches: run.batches,
        th_tier: th_tier.to_owned(),
        total_vram_gib,
        vram_before_gib: usize_to_f64(vram.before) / GIB_F64,
        vram_during_gib: usize_to_f64(vram.during) / GIB_F64,
        vram_after_gib: usize_to_f64(vram.after) / GIB_F64,
        peak_vram_gib: vram.peak_gib(),
        peak_vram_gb,
        th_chunk_cores,
        picard_iters_total,
        wall_s: t0.elapsed().as_secs_f64(),
        neutronics_s,
        th_s,
        parity_abs_dk: parity.map(|p| p.2),
        k_std_pcm: run
            .summary("k_hot")
            .map_or(f64::NAN, |s| s.moments.std * 1.0e5),
        t_fuel_upper_k: run.summary("t_fuel_peak_k").and_then(|s| s.wilks.upper),
        t_fuel_two_sided_95_95: run
            .summary("t_fuel_peak_k")
            .and_then(|s| Some((s.wilks_two_sided.lower?, s.wilks_two_sided.upper?))),
        nominal: nominal_out,
    };
    write_g4_hero_outputs(out_dir, &summary, &opts.backend, opts.strict_g4)?;
    Ok(summary)
}

/// Runs the G4 flagship M8c steady-state BEPU simulation on `backend` into `opts.out_dir`.
///
/// # Errors
/// Returns an error if strict G4 hardware checks fail, setup fails, or solving fails.
pub(crate) fn run_bepu_hero_with_backend(
    opts: &G4HeroOpts,
    backend: &mut ComputeBackend,
) -> Result<Vec<G4HeroRegimeSummary>, String> {
    let total_vram_gib = check_strict_g4_pre(opts, backend)?;
    let multi = opts.regimes.len() > 1;
    let mut summaries = Vec::with_capacity(opts.regimes.len());
    for &regime in &opts.regimes {
        let dir = if multi {
            opts.out_dir.join(regime.as_str())
        } else {
            opts.out_dir.clone()
        };
        let s = run_single_regime(&dir, opts, regime, total_vram_gib, backend)?;
        summaries.push(s);
    }
    if multi {
        let mut combined = String::new();
        for s in &summaries {
            let sub = opts
                .out_dir
                .join(s.regime.as_str())
                .join("g4_hero_report.txt");
            if let Ok(txt) = fs::read_to_string(sub) {
                combined.push_str(&txt);
                combined.push('\n');
            }
        }
        fs::write(opts.out_dir.join("g4_hero_report.txt"), combined)
            .map_err(|e| format!("write combined g4_hero_report.txt: {e}"))?;
    }
    Ok(summaries)
}

/// CLI entrypoint for `atome-cli bepu-hero <out_dir> [options]`.
pub(crate) fn dispatch_bepu_hero(args: &[String]) -> ExitCode {
    let opts = match parse_g4_hero_args(args) {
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
            opts.device,
            &crate::gpu::bench::ptx_cache_dir_from_opt(opts.ptx_cache.clone()),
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
            eprintln!("bepu-hero error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_bepu_hero_with_backend(&opts, &mut backend) {
        Ok(summaries) => {
            for s in &summaries {
                println!(
                    "bepu-hero COMPLETE [{} | {} | {}]: {} {} cells x {}G | {} replicas ({} lanes, {} batches) | peak_vram={:.2} GiB ({:.2} GB) | k_std={:.1} pcm | wall={:.2}s",
                    s.regime.as_str(),
                    opts.backend,
                    s.th_tier,
                    s.mesh_label,
                    s.cells,
                    s.groups,
                    s.replicas,
                    s.lanes,
                    s.batches,
                    s.peak_vram_gib,
                    s.peak_vram_gb,
                    s.k_std_pcm,
                    s.wall_s
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bepu-hero error: {e}");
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
    use atome_data::CsrMatrixF64;
    use atome_neutronics::{BondarenkoXsProvider, two_group_kinf};

    fn args_vec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn g4_hero_cli_arg_parsing_covers_defaults_regimes_flags_and_errors() {
        let base = parse_g4_hero_args(&args_vec(&["atome-cli", "bepu-hero", "/tmp/h1"]))
            .unwrap();
        assert_eq!(base.regimes, vec![G4HeroRegime::RegimeA]);
        assert_eq!(base.replicas, 59);
        assert_eq!(base.lanes, None);
        assert!(base.parity);
        assert!(!base.strict_g4);

        let full = parse_g4_hero_args(&args_vec(&[
            "atome-cli",
            "bepu-hero",
            "/tmp/h2",
            "--regime",
            "both",
            "--precision",
            "ultra",
            "--replicas",
            "12",
            "--lanes",
            "8",
            "--seed",
            "42",
            "--backend",
            "cpu",
            "--device",
            "1",
            "--ptx-cache",
            "/tmp/ptx",
            "--no-parity",
            "--strict-g4",
        ]))
        .unwrap();
        assert_eq!(
            full.regimes,
            vec![G4HeroRegime::RegimeA, G4HeroRegime::RegimeB]
        );
        assert_eq!(full.prec.tier, PrecisionTier::Ultra);
        assert_eq!((full.replicas, full.lanes, full.seed), (12, Some(8), 42));
        assert_eq!(full.backend, "cpu");
        assert_eq!(full.device, 1);
        assert_eq!(full.ptx_cache, Some(PathBuf::from("/tmp/ptx")));
        assert!(!full.parity);
        assert!(full.strict_g4);

        assert!(parse_g4_hero_args(&args_vec(&["atome-cli", "bepu-hero"])).is_err());
        assert!(
            parse_g4_hero_args(&args_vec(&[
                "atome-cli",
                "bepu-hero",
                "/tmp/h",
                "--regime",
                "c"
            ]))
            .is_err()
        );
        assert!(
            parse_g4_hero_args(&args_vec(&[
                "atome-cli",
                "bepu-hero",
                "/tmp/h",
                "--lanes",
                "65"
            ]))
            .is_err()
        );
        assert!(
            parse_g4_hero_args(&args_vec(&[
                "atome-cli",
                "bepu-hero",
                "/tmp/h",
                "--replicas",
                "1"
            ]))
            .is_err()
        );
        assert!(
            parse_g4_hero_args(&args_vec(&[
                "atome-cli",
                "bepu-hero",
                "/tmp/h",
                "--bogus"
            ]))
            .is_err()
        );
    }

    #[test]
    fn builtin_spx_ecco33_bundle_validates_and_evaluates_physical_kinf() {
        let bundle = build_builtin_spx_ecco33_bundle().expect("33G bundle");
        assert_eq!(bundle.manifest().num_groups, 33);
        assert_eq!(bundle.manifest().region_ids.len(), 11);
        assert!(bundle.has_pin_form_factors());
        let provider = BondarenkoXsProvider::new(&bundle);
        let zais = &bundle.manifest().nuclide_zais;
        let lut = resolve_spx_region_indices(&bundle).unwrap();
        let n_na = SodiumFinkLeibowitz::atom_density_b_cm(865.0).unwrap();
        let dens: Vec<f64> = zais
            .iter()
            .map(|&z| {
                crate::benchmarks::spx_core::density_for_spx_region_in_bundle(
                    lut.ic_mox, lut, z, zais, n_na, 1.0,
                )
            })
            .collect();
        let temps: Vec<f64> = zais
            .iter()
            .map(|&z| if z >= 900_000 { 900.0 } else { 720.0 })
            .collect();
        let xs = provider
            .evaluate_cell_macro_xs(lut.ic_mox, zais, &dens, &temps, None)
            .expect("33G Bondarenko XS");
        assert_eq!(xs.n_groups, 33);

        // Solve 33G infinite-medium spectrum phi = (Sigma_rem - S_down)^-1 chi_p.
        let s0 = xs.sig_s0_cell(0);
        let mut phi33 = vec![0.0_f64; 33];
        for g in 0..33 {
            let mut src = xs.chi_p(0, g);
            let start = usize::try_from(s0.indptr[g]).unwrap();
            let end = usize::try_from(s0.indptr[g + 1]).unwrap();
            for idx in start..end {
                let c = usize::try_from(s0.indices[idx]).unwrap();
                if c < g {
                    src += s0.values[idx] * phi33[c];
                }
            }
            let rem = xs.sig_t(0, g) - s0.diag_entry(g);
            assert!(rem > 0.0);
            phi33[g] = src / rem;
        }
        let kinf_33: f64 = (0..33).map(|g| xs.nu_sig_f(0, g) * phi33[g]).sum();
        assert!(
            kinf_33 > 1.0 && kinf_33 < 2.0,
            "unexpected 33G IC-MOX k_inf={kinf_33}"
        );

        // Collapse 33G -> 2G (0..11 fast, 11..33 resonance) and verify exact
        // collapsed k_inf as well as two_group_kinf (which assumes chi=[1,0]).
        let mut phi_c = [0.0_f64; 2];
        let mut chi_c = [0.0_f64; 2];
        let mut sig_a_c = [0.0_f64; 2];
        let mut nsf_c = [0.0_f64; 2];
        let mut s_01 = 0.0_f64;
        for (g, &p33) in phi33.iter().enumerate() {
            let c = usize::from(g >= 11);
            phi_c[c] += p33;
            chi_c[c] += xs.chi_p(0, g);
            sig_a_c[c] += xs.sig_a(0, g) * p33;
            nsf_c[c] += xs.nu_sig_f(0, g) * p33;
        }
        for dst in 11..33 {
            let start = usize::try_from(s0.indptr[dst]).unwrap();
            let end = usize::try_from(s0.indptr[dst + 1]).unwrap();
            for idx in start..end {
                let src = usize::try_from(s0.indices[idx]).unwrap();
                if src < 11 {
                    s_01 += s0.values[idx] * phi33[src];
                }
            }
        }
        s_01 /= phi_c[0];
        let sa0 = sig_a_c[0] / phi_c[0];
        let sa1 = sig_a_c[1] / phi_c[1];
        let nsf0 = nsf_c[0] / phi_c[0];
        let nsf1 = nsf_c[1] / phi_c[1];
        let phi2_0 = chi_c[0] / (sa0 + s_01);
        let phi2_1 = (chi_c[1] + s_01 * phi2_0) / sa1;
        let kinf_2g_exact = nsf0 * phi2_0 + nsf1 * phi2_1;
        assert!(
            (kinf_2g_exact - kinf_33).abs() < 1.0e-10,
            "exact 2G collapsed k_inf={kinf_2g_exact} vs 33G={kinf_33}"
        );
        let xs_2g = MacroXsField::from_cell_arrays(
            1,
            2,
            0,
            atome_data::MacroXsArrays {
                sig_t: vec![sa0 + s_01 + 1.0, sa1 + 1.0],
                sig_tr: vec![sa0 + s_01 + 1.0, sa1 + 1.0],
                sig_t2: vec![sa0 + s_01 + 1.0, sa1 + 1.0],
                d0: vec![1.0, 1.0],
                d2: vec![1.0, 1.0],
                sig_a: vec![sa0, sa1],
                nu_sig_f: vec![nsf0, nsf1],
                kappa_prompt_sig_f: vec![0.0, 0.0],
                kappa_decay_sig_f: vec![0.0, 0.0],
                chi: vec![1.0, 0.0],
                chi_p: vec![1.0, 0.0],
                chi_d: Vec::new(),
                beta_i: Vec::new(),
                inv_vel: vec![1e-9, 1e-8],
                sig_s0: vec![std::sync::Arc::new(CsrMatrixF64 {
                    n_rows: 2,
                    n_cols: 2,
                    indptr: vec![0, 1, 3],
                    indices: vec![0, 0, 1],
                    values: vec![1.0, s_01, 1.0],
                })],
            },
        )
        .expect("2g macro xs");
        let kinf_2g = two_group_kinf(&xs_2g, 0).expect("two_group_kinf");
        assert!(
            (kinf_2g - kinf_33).abs() < 0.01 && kinf_2g > 1.0 && kinf_2g < 2.0,
            "two_group_kinf={kinf_2g} vs 33G={kinf_33}"
        );
    }

    #[test]
    fn th_chunk_sizing_accounts_for_sequential_mox_rb_and_fixed_scratch() {
        let mox_core = 285_000_000_usize;
        let rb_core = 70_000_000_usize;
        let tdma_local = 32_768_usize * 3 * 64 * 8;
        // 29.9 GiB free (G4 Regime A post-Wave-2): fits all 32 lanes in one launch.
        let free_29g = 32_104_000_000_usize;
        assert_eq!(
            compute_th_chunk_cores_from_bytes(
                free_29g, mox_core, rb_core, tdma_local, 32
            ),
            32
        );
        // 14.6 GiB free: still fits 30 lanes (<= 32).
        let free_14g = 15_676_000_000_usize;
        let fit_14g = compute_th_chunk_cores_from_bytes(
            free_14g, mox_core, rb_core, tdma_local, 32,
        );
        assert!((28..=32).contains(&fit_14g), "fit_14g={fit_14g}");
        // 4.0 GiB free: chunks safely well below 32.
        let free_4g = 4_294_967_296_usize;
        let fit_4g =
            compute_th_chunk_cores_from_bytes(free_4g, mox_core, rb_core, tdma_local, 32);
        assert!((5..=12).contains(&fit_4g), "fit_4g={fit_4g}");
        // Zero free still clamps to 1.
        assert_eq!(
            compute_th_chunk_cores_from_bytes(0, mox_core, rb_core, tdma_local, 32),
            1
        );
    }

    #[test]
    fn fast_cpu_regime_a_and_b_end_to_end_with_parity() {
        let dir = std::env::temp_dir()
            .join(format!("atome_g4_hero_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let opts = G4HeroOpts {
            out_dir: dir.clone(),
            regimes: vec![G4HeroRegime::RegimeA, G4HeroRegime::RegimeB],
            prec: SimPrecision::fast(),
            replicas: 2,
            lanes: Some(2),
            seed: 17,
            bundle: None,
            backend: "cpu".to_owned(),
            device: 0,
            ptx_cache: None,
            parity: true,
            strict_g4: false,
            atg_screen: false,
            atg_pilot: None,
            atg_verify_margin: 12,
        };
        let mut cpu = ComputeBackend::Cpu;
        let summaries =
            run_bepu_hero_with_backend(&opts, &mut cpu).expect("g4 hero fast cpu");
        assert_eq!(summaries.len(), 2);
        for (sub, s) in [("regime_a", &summaries[0]), ("regime_b", &summaries[1])] {
            assert_eq!(s.replicas, 2);
            assert_eq!(s.lanes, 2);
            assert_eq!(s.failed, 0);
            let sub_dir = dir.join(sub);
            for fname in [
                "parity_check.csv",
                "g4_hero_telemetry.csv",
                "g4_hero_report.txt",
                "inputs.csv",
                "replicas.csv",
                "summary.csv",
            ] {
                assert!(sub_dir.join(fname).is_file(), "{sub}/{fname} missing");
            }
            let summary_csv = fs::read_to_string(sub_dir.join("summary.csv")).unwrap();
            assert!(summary_csv.lines().next().unwrap().contains(
                "two_sided_wilks_order,two_sided_lower_95_95,two_sided_upper_95_95"
            ));
            let inputs_csv = fs::read_to_string(sub_dir.join("inputs.csv")).unwrap();
            assert!(inputs_csv.contains("fuel_conductivity,thermal_hydraulics"));
            let parity_csv =
                fs::read_to_string(sub_dir.join("parity_check.csv")).unwrap();
            let row = parity_csv.lines().nth(1).unwrap();
            let cols: Vec<&str> = row.split(',').collect();
            let abs_dk: f64 = cols[4].parse().unwrap();
            assert!(abs_dk <= 1.0e-7, "{sub} parity abs_dk={abs_dk}");
            assert_eq!(cols[6], "true");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
