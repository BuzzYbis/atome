// SPDX-License-Identifier: MIT

//! M10 Feat 2 full-scale 3D 33-group Superphénix CPU benchmark drivers:
//!
//! - `deplete-3d-bench`: 919-SA full-core 3D 33-group coupled `SP3` (FVM + 1G-CMFD or Trigonal-Z
//!   NEM) + 919-channel `MultiChannelThModel` + `CE/LI` predictor-corrector `CRAM-16` depletion
//!   (`150..=300` nuclides per active assembly, shared AMD symbolic ordering, never skipping
//!   predictor flux).
//! - `transient-3d-bench`: 919-SA full-core 3D 33-group 100 s coupled `CRW` (unprotected rod
//!   withdrawal) and `ULOF` (unprotected loss of flow) via `FvmTransientSolver::step_pcqm` with
//!   exact 1G Galerkin Space-Time CMFD preconditioning, 919-channel implicit TH, and coupled
//!   axial/radial/CRDL thermal expansion.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use atome_data::{
    AssemblyZone, CoreBoundaryInputs, CoreMap, CsrMatrixF64, DecayHeatMetadata, EigenTol,
    FluxVec, Kelvin, KgPerS, MacroXsField, NuclearDataBundle, Pascal, SolverErr,
    SpxCorePreset, ThField, ThermalHydraulicsModel,
};
use atome_depletion::{
    BARN_TO_CM2, CramConfig, CramForm, CramOrder, SymbolicOrdering,
    canonicalize_bateman_csr, deplete_zones_parallel,
};
use atome_kernel::cast::{u32_to_usize, u64_to_f64, usize_to_f64, usize_to_u32};
use atome_kernel::hexgeom::{prism_cell_decode, prism_cell_index};
use atome_kernel::perm::validate_index_map;
use atome_mesh::{
    AxialZoneKind, GeometryEngine, HexSubdivision, HexZMesh, SpxRegionIndices,
    hex::build_core_rod_weights_3d,
};
use atome_neutronics::atg::compress_flux_trajectory_atg;
use atome_neutronics::{
    BondarenkoXsProvider, CmfdConfig, CrossSectionProvider, EigenConfig,
    FvmNeutronicsSolver, FvmTransientSolver, IrradiationHistory, MeshSparsityPattern,
    MultiGroupOperator, NemMeshSetup, NemWarmState, TransientConfig,
    TransientExpansionConfig, TransientSolver, TransientState, TransportMode,
    TrigonalNemConfig, TrigonalNemSolver, compute_kinetics_params, normalize_power,
    take_transient_phase_secs,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, CoolantEos, MultiChannelThModel,
    SodiumFinkLeibowitz, ThModelConfig, ThSpatialMapper, build_spx_core_channels,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    build_builtin_spx_ecco33_bundle, build_spx_hex_z_mesh,
    density_for_spx_region_in_bundle, load_spx_core_map_for_preset,
    pack_hexz_column_states, resolve_spx_region_indices, spx_driver_normalized_sph,
    spx_region_escape_vol_frac, spx_regions_3d,
};

// - constants section                                                                - //
/// Seconds per effective full-power day.
const SEC_PER_DAY: f64 = 86_400.0;
/// Avogadro's number `[atom/mol]` times `1e-24 cm^2/b` (`0.602214076`).
const AVOGADRO_BARN_CM: f64 = 0.602_214_076;
/// Active core height of Superphénix 1 `[cm]`.
const SPX_H0_ACTIVE_CM: f64 = 100.0;
/// Nominal Superphénix 1 full-core thermal power `[W]`.
const SPX_POWER_W: f64 = 3.0e9;
/// Nominal Superphénix 1 primary sodium mass flow rate `[kg/s]`.
const SPX_MDOT_KG_S: f64 = 16_400.0;
/// Nominal Superphénix 1 core inlet sodium temperature `[K]` (395 °C).
const SPX_T_IN_K: f64 = 668.15;
/// Nominal Superphénix 1 outlet plenum pressure `[Pa]`.
const SPX_P_OUT_PA: f64 = 2.0e5;

/// Tracked heavy-metal actinides fed back into neutronics when present in the bundle.
const ACTINIDE_ZAIS: [u32; 8] = [
    922_350, 922_380, 942_380, 942_390, 942_400, 942_410, 942_420, 952_410,
];
/// Atomic masses `[g/mol]` for [`ACTINIDE_ZAIS`].
const ACTINIDE_MASSES_G_MOL: [f64; 8] = [
    235.044, 238.051, 238.050, 239.052, 240.054, 241.057, 242.059, 241.057,
];

/// Indices inside the stiff `n_nuclides` Bateman state vector.
const IDX_U235: usize = 0;
const IDX_U236: usize = 1;
const IDX_U237: usize = 2;
const IDX_U238: usize = 3;
const IDX_U239: usize = 4;
const IDX_NP239: usize = 5;
const IDX_NP237: usize = 6;
const IDX_PU238: usize = 7;
const IDX_PU239: usize = 8;
const IDX_PU240: usize = 9;
const IDX_PU241: usize = 10;
const IDX_PU242: usize = 11;
const IDX_AM241: usize = 12;
const IDX_AM242M: usize = 13;
const IDX_AM243: usize = 14;
const IDX_CM242: usize = 15;
const IDX_CM244: usize = 16;
const IDX_ACT_SINK: usize = 17;
const IDX_TE135: usize = 18;
const IDX_I135: usize = 19;
const IDX_XE135: usize = 20;
const IDX_CS135: usize = 21;
const IDX_ND149: usize = 22;
const IDX_PM149: usize = 23;
const IDX_SM149: usize = 24;
const IDX_SM150: usize = 25;
const IDX_FP_START: usize = 26;
/// Minimum supported nuclide count in the stiff Bateman chain (actinides + `Xe`/`Sm` + 4 lumped FP slots).
const MIN_DEPLETION_NUCLIDES: usize = 30;

/// Mapping from each of the 8 [`ACTINIDE_ZAIS`] entries to its Bateman state index.
const ACTINIDE_STATE_SLOTS: [usize; 8] = [
    IDX_U235, IDX_U238, IDX_PU238, IDX_PU239, IDX_PU240, IDX_PU241, IDX_PU242, IDX_AM241,
];

/// Fallback fast-spectrum effective 1-group `(capture, fission, n2n)` cross-sections `[b]`
/// for actinides absent from a reduced starter bundle.
const ACTINIDE_FALLBACK_XS_B: [(f64, f64, f64); 8] = [
    (0.55, 1.92, 0.002),  // U-235
    (0.28, 0.042, 0.004), // U-238
    (0.50, 1.15, 0.001),  // Pu-238
    (0.49, 1.84, 0.001),  // Pu-239
    (0.54, 0.36, 0.001),  // Pu-240
    (0.46, 2.55, 0.002),  // Pu-241
    (0.44, 0.25, 0.001),  // Pu-242
    (1.85, 0.27, 0.001),  // Am-241
];

// - enumerations section                                                             - //
/// Neutronics solver choice for `deplete-3d-bench`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Deplete3dSolver {
    /// FVM SP3 accelerated by 1-group odCMFD.
    Fvm,
    /// Level 2 Trigonal-Z NEM SP3 with warm-started `D_hat` coupling.
    Nem,
}

impl Deplete3dSolver {
    // functions
    fn as_str(self) -> &'static str {
        match self {
            Self::Fvm => "fvm",
            Self::Nem => "nem",
        }
    }
}

/// M10 Feat 2 Trigonal-Z NEM convergence tier (`--tol precision|basic`, `NEM_TOL=` in `make`).
///
/// Measured on the synthetic SPX `Tri(1)` x 18 steady state against a `1e-10` reference
/// (2026-12-16): `Precision` reproduces k to all 9 printed digits and every cell power to
/// `2.5e-7` relative (13.6 s); `Basic` moves k by `0.007` pcm and cell powers by up to `3e-5`
/// (11.6 s). `Basic` is APOLLO3's published SFR core practice, never looser: MINARET k `1e-5`
/// and flux `1e-3` (Table 3.9 of the 2019 ASTRID calculation-scheme thesis,
/// theses.fr/2019AIXM0289) with the `1e-4` fission-source criterion used in APOLLO3 solver
/// validation (GRIN 370187). `Precision` is 100x tighter on k and flux.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SolverTolTier {
    /// `D_hat` residual and k `<= 1e-7`, fission source `<= 1e-6`, flux `<= 1e-5`.
    #[default]
    Precision,
    /// APOLLO3 parity: `D_hat` residual and k `<= 1e-5`, fission source `<= 1e-4`, flux `<= 1e-3`.
    Basic,
}

impl SolverTolTier {
    // functions
    /// Parses `precision` or `basic`.
    pub(crate) fn parse(v: &str) -> Result<Self, String> {
        match v.trim().to_ascii_lowercase().as_str() {
            "precision" => Ok(Self::Precision),
            "basic" => Ok(Self::Basic),
            _ => Err(format!(
                "unknown tolerance tier '{v}' (expected precision | basic)"
            )),
        }
    }

    /// Tier name as accepted by [`Self::parse`].
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Precision => "precision",
            Self::Basic => "basic",
        }
    }

    /// NEM `D_hat` nodal-equivalence residual gate.
    pub(crate) fn d_hat_tol(self) -> f64 {
        match self {
            Self::Precision => 1.0e-7,
            Self::Basic => 1.0e-5,
        }
    }

    /// Eigenvalue stopping tolerances paired with [`Self::d_hat_tol`].
    pub(crate) fn eigen_tol(self) -> EigenTol {
        match self {
            Self::Precision => EigenTol {
                k_tol: 1.0e-7,
                flux_tol: 1.0e-5,
                fiss_tol: 1.0e-6,
                inner_floor: 1.0e-8,
            },
            Self::Basic => EigenTol {
                k_tol: 1.0e-5,
                flux_tol: 1.0e-3,
                fiss_tol: 1.0e-4,
                inner_floor: 1.0e-6,
            },
        }
    }
}

// - structures section                                                               - //
/// Runtime options for `deplete-3d-bench`.
#[derive(Clone, Debug)]
pub(crate) struct Deplete3dOpts {
    /// Optional external `NuclearDataBundle` directory (`None` uses built-in 33G ECCO33 bundle).
    pub bundle_dir: Option<PathBuf>,
    /// Superphénix core loading preset (`cmp`, `c1d`, or `nominal`).
    pub preset: SpxCorePreset,
    /// Lateral hex subdivision (`hex1` or `tri1`).
    pub subdivision: HexSubdivision,
    /// Total axial layers (`18` canonical Superphénix default).
    pub nz: usize,
    /// Number of CE/LI predictor-corrector burnup steps (`20..=40`, default `20`).
    pub n_steps: usize,
    /// Total cycle irradiation length `[EFPD]` (default `300.0`).
    pub total_efpd: f64,
    /// Explicit nuclide count in the stiff CRAM-16 Bateman chain (`150..=300`, default `200`).
    pub n_nuclides: usize,
    /// Neutronics solver backend (`fvm` or `nem`).
    pub solver: Deplete3dSolver,
    /// Fuel and clad radial pin shells `(n_fuel, n_clad)`.
    pub pin_shells: (usize, usize),
    /// Fast smoke mode flag (smaller mesh/steps when not overridden).
    pub fast: bool,
    /// NEM convergence tier (`--tol precision|basic`; the FVM solver keeps its own tolerances).
    pub tol: SolverTolTier,
    /// Use CUDA GPU backend (`--backend gpu`; requires `--features cuda`).
    pub use_gpu: bool,
    /// CUDA device ordinal (`--device N`, default `0`).
    pub device: usize,
    /// NVRTC PTX disk cache directory (`--ptx-cache <dir>`).
    pub ptx_cache: PathBuf,
}

impl Default for Deplete3dOpts {
    // constructors
    fn default() -> Self {
        Self {
            bundle_dir: None,
            preset: SpxCorePreset::Cmp,
            subdivision: HexSubdivision::Hex1,
            nz: 18,
            n_steps: 20,
            total_efpd: 300.0,
            n_nuclides: 200,
            solver: Deplete3dSolver::Fvm,
            pin_shells: (12, 4),
            fast: false,
            tol: SolverTolTier::Precision,
            use_gpu: false,
            device: 0,
            ptx_cache: default_ptx_cache_dir(),
        }
    }
}

/// Summary metrics emitted by `deplete-3d-bench`.
#[derive(Clone, Debug)]
pub(crate) struct Deplete3dSummary {
    /// Library identifier from bundle manifest.
    pub library_id: String,
    /// Number of energy groups.
    pub n_groups: usize,
    /// Total 3D neutronics cells.
    pub n_cells: usize,
    /// Number of independently depleted fuel/blanket assembly zones.
    pub n_zones: usize,
    /// Number of nuclides per Bateman zone.
    pub n_nuclides: usize,
    /// Number of CE/LI burnup steps completed.
    pub n_steps: usize,
    /// Total 3D neutronics flux solves executed (`1 + 2 * n_steps`).
    pub n_flux_solves: usize,
    /// BOC effective multiplication factor.
    pub k_boc: f64,
    /// EOC effective multiplication factor.
    pub k_eoc: f64,
    /// Reactivity swing `(1/k_boc - 1/k_eoc) * 1e5` `[pcm]`.
    pub drho_swing_pcm: f64,
    /// Core-average final discharge burnup `[GWd/tHM]`.
    pub burnup_eoc_gwd_thm: f64,
    /// Final breeding ratio (`Pu-239 + Pu-241` production / destruction).
    pub br_eoc: f64,
    /// BOC fissile plutonium inventory (`Pu-239 + Pu-241`) `[kg]`.
    pub fissile_pu_boc_kg: f64,
    /// EOC fissile plutonium inventory (`Pu-239 + Pu-241`) `[kg]`.
    pub fissile_pu_eoc_kg: f64,
    /// Peak fuel centerline temperature at EOC `[K]`.
    pub t_fuel_max_eoc_k: f64,
    /// Peak cladding temperature at EOC `[K]`.
    pub t_clad_max_eoc_k: f64,
    /// Peak sodium outlet temperature at EOC `[K]`.
    pub t_na_out_max_eoc_k: f64,
    /// Maximum relative heavy+FP atom-conservation error across all steps.
    pub max_atom_bal_err: f64,
    /// Total end-to-end depletion wall time `[s]`.
    pub wall_time_s: f64,
    /// Cumulative XS packing wall time `[s]`.
    pub xs_time_s: f64,
    /// Cumulative 3D neutronics assembly + eigensolve wall time `[s]`.
    pub neut_time_s: f64,
    /// Cumulative 919-channel TH wall time `[s]`.
    pub th_time_s: f64,
    /// Cumulative shielded micro-XS + Bateman + CRAM-16 wall time `[s]`.
    pub cram_time_s: f64,
    /// Feat 2 depletion speed gate (`wall_time_s <= 300 s`).
    pub pass_gate: bool,
    /// Convergence tier label (see [`convergence_label`]).
    pub convergence: String,
}

// - enumerations section                                                             - //
/// Transient scenario selection for `transient-3d-bench`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transient3dScenario {
    /// Unprotected control-rod withdrawal (100 s).
    Crw,
    /// Unprotected loss of primary flow (100 s).
    Ulof,
    /// Run both `CRW` and `ULOF` sequentially, reusing the converged HFP steady state.
    Both,
}

// - structures section                                                               - //
/// Runtime options for `transient-3d-bench`.
#[derive(Clone, Debug)]
pub(crate) struct Transient3dOpts {
    /// Optional external `NuclearDataBundle` directory (`None` uses built-in 33G ECCO33 bundle).
    pub bundle_dir: Option<PathBuf>,
    /// Superphénix core loading preset (`cmp`, `c1d`, or `nominal`).
    pub preset: SpxCorePreset,
    /// Lateral hex subdivision (`hex1` or `tri1`).
    pub subdivision: HexSubdivision,
    /// Total axial layers (`18` canonical Superphénix default).
    pub nz: usize,
    /// Scenario selection (`crw`, `ulof`, or `both`).
    pub scenario: Transient3dScenario,
    /// Physical transient duration `[s]` (default `100.0`).
    pub t_end_s: f64,
    /// Fuel and clad radial pin shells `(n_fuel, n_clad)`.
    pub pin_shells: (usize, usize),
    /// Fast smoke mode flag.
    pub fast: bool,
    /// Use CUDA GPU backend (`--backend gpu`; requires `--features cuda`).
    pub use_gpu: bool,
    /// CUDA device ordinal (`--device N`, default `0`).
    pub device: usize,
    /// NVRTC PTX disk cache directory (`--ptx-cache <dir>`).
    pub ptx_cache: PathBuf,
}

impl Default for Transient3dOpts {
    // constructors
    fn default() -> Self {
        Self {
            bundle_dir: None,
            preset: SpxCorePreset::Cmp,
            subdivision: HexSubdivision::Hex1,
            nz: 18,
            scenario: Transient3dScenario::Both,
            t_end_s: 100.0,
            pin_shells: (12, 4),
            fast: false,
            use_gpu: false,
            device: 0,
            ptx_cache: default_ptx_cache_dir(),
        }
    }
}

/// Summary metrics for one 3D 33G transient scenario (`CRW` or `ULOF`).
#[derive(Clone, Debug)]
pub(crate) struct Transient3dScenarioSummary {
    /// Scenario label (`crw` or `ulof`).
    pub scenario: String,
    /// Physical simulated duration `[s]`.
    pub t_end_s: f64,
    /// PCQM transient leg wall time `[s]` (excluding steady-state HFP initialization).
    pub pcqm_wall_s: f64,
    /// Real-time factor `t_end_s / pcqm_wall_s` (`> 1.0` means faster than real time).
    pub realtime_factor: f64,
    /// Cumulative XS evaluation time inside the PCQM leg `[s]`.
    pub xs_time_s: f64,
    /// Number of XS field evaluations inside the PCQM leg.
    pub xs_calls: u64,
    /// Accepted PCQM macro-steps.
    pub n_steps: usize,
    /// Rejected PCQM macro-steps.
    pub n_rejections: usize,
    /// Total inner TH-neutronics Picard iterations.
    pub total_picard_iters: usize,
    /// Total space-time GMRES/BiCGSTAB linear iterations.
    pub total_krylov_iters: usize,
    /// Peak relative thermal power `max(P(t) / P_0)`.
    pub peak_power_rel: f64,
    /// Final relative thermal power `P(t_end) / P_0`.
    pub final_power_rel: f64,
    /// Peak reactivity inserted `[pcm]`.
    pub peak_rho_pcm: f64,
    /// Final reactivity `[pcm]`.
    pub final_rho_pcm: f64,
    /// Peak fuel centerline temperature `[K]`.
    pub peak_t_fuel_k: f64,
    /// Peak cladding outer temperature `[K]`.
    pub peak_t_clad_k: f64,
    /// Peak sodium outlet temperature `[K]`.
    pub peak_t_na_out_k: f64,
    /// Minimum sodium boiling margin across all channels and steps `[K]`.
    pub min_boil_margin_k: f64,
    /// Effective delayed neutron fraction `beta_eff` `[pcm]` at HFP steady state.
    pub beta_eff_pcm: f64,
    /// Prompt neutron generation time `Lambda` `[us]` at HFP steady state.
    pub lambda_gen_us: f64,
    /// Solver phase breakdown `[xs, asm, prec_build, cmfd_build, gmres_a, gmres_m, gmres_cmfd, prk, th]` `[s]`.
    pub phase_secs: [f64; 9],
}

/// Overall output of `transient-3d-bench`.
#[derive(Clone, Debug)]
pub(crate) struct Transient3dBenchSummary {
    /// Library identifier from bundle manifest.
    pub library_id: String,
    /// Number of energy groups.
    pub n_groups: usize,
    /// Total 3D neutronics cells.
    pub n_cells: usize,
    /// Steady HFP + adjoint initialization wall time `[s]`.
    pub init_wall_s: f64,
    /// Initial HFP critical-reference eigenvalue `k_0`.
    pub k0_hfp: f64,
    /// Per-scenario transient summaries.
    pub scenarios: Vec<Transient3dScenarioSummary>,
}

// ---------------------------------------------------------------------------
// Shared Superphénix 3D Helpers
// ---------------------------------------------------------------------------

// - functions section                                                                - //
/// Parses `--subdivision` labels (`hex1`, `tri1`, `tri2`) into `HexSubdivision`.
/// Resolves the default NVRTC PTX disk cache directory (`ATOME_PTX_CACHE_DIR` or `export/ptx_cache`).
fn default_ptx_cache_dir() -> PathBuf {
    std::env::var_os("ATOME_PTX_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from("export/ptx_cache"), PathBuf::from)
}

/// Initializes CPU or CUDA [`ComputeBackend`] from CLI options.
fn init_driver_backend(
    use_gpu: bool,
    device: usize,
    ptx_cache: &Path,
) -> Result<ComputeBackend, String> {
    if !use_gpu {
        return Ok(ComputeBackend::Cpu);
    }
    #[cfg(feature = "cuda")]
    {
        let mut be = ComputeBackend::Cuda(crate::backend::CudaBackendCtx::init(
            device, ptx_cache,
        )?);
        be.begin_stage();
        Ok(be)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (device, ptx_cache);
        Err("GPU backend requested (--backend gpu) in a non-CUDA build; rebuild with --no-default-features --features cuda".to_owned())
    }
}

/// Advances all depletion zones by `dt_s`: uses GPU batched `CRAM-16` when running on CUDA with
/// compact chains (`n_nuclides <= 64`) and CPU sparse AMD `CRAM-16` otherwise.
fn deplete_zones_backend(
    mats: &[CsrMatrixF64],
    zone_states: &[Vec<f64>],
    dt_s: f64,
    cram_cfg: CramConfig,
    ordering: &SymbolicOrdering,
    n_nuclides: usize,
    backend: &mut ComputeBackend,
) -> Result<Vec<Vec<f64>>, String> {
    #[cfg(feature = "cuda")]
    if let ComputeBackend::Cuda(ctx) = backend
        && n_nuclides <= 64
        && let Some(m0) = mats.first()
    {
        let row_ptr: Vec<i32> = m0
            .indptr
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "CRAM row_ptr i32 overflow".to_owned())?;
        let col_idx: Vec<i32> = m0
            .indices
            .iter()
            .map(|&v| i32::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "CRAM col_idx i32 overflow".to_owned())?;
        let zone_vals: Vec<&[f64]> = mats.iter().map(|m| m.values.as_slice()).collect();
        let init_refs: Vec<&[f64]> = zone_states.iter().map(Vec::as_slice).collect();
        let dts = vec![dt_s; mats.len()];
        let eng = atome_cuda::GpuCram16Engine::new(&ctx.rt, &ctx.lib);
        let res = eng
            .deplete_batched_shared_csr(
                n_nuclides,
                &row_ptr,
                &col_idx,
                &zone_vals,
                &dts,
                &init_refs,
                cram_cfg.m_sub,
                cram_cfg.clamp_negative,
            )
            .map_err(|e| format!("GPU batched CRAM-16: {e:?}"))?;
        ctx.record_bytes(res.bytes_moved);
        return Ok(res.n_final_zones);
    }
    let _ = (n_nuclides, backend);
    let res = deplete_zones_parallel(mats, zone_states, dt_s, cram_cfg, Some(ordering))
        .map_err(|e| format!("CPU CRAM-16: {e:?}"))?;
    Ok(res.into_iter().map(|(n, _)| n).collect())
}

fn parse_subdivision(label: &str) -> Result<HexSubdivision, String> {
    match label.to_ascii_lowercase().as_str() {
        "hex1" => Ok(HexSubdivision::Hex1),
        "tri1" => Ok(HexSubdivision::Tri(1)),
        "tri2" => Ok(HexSubdivision::Tri(2)),
        other => Err(format!(
            "unknown --subdivision '{other}' (expected: hex1 | tri1 | tri2)"
        )),
    }
}

/// Parses Superphénix core preset names (`cmp`, `c1d`, `nominal`).
fn parse_preset(label: &str) -> Result<SpxCorePreset, String> {
    match label.to_ascii_lowercase().as_str() {
        "cmp" => Ok(SpxCorePreset::Cmp),
        "c1d" => Ok(SpxCorePreset::C1d),
        "nominal" => Ok(SpxCorePreset::Nominal),
        other => Err(format!(
            "unknown preset '{other}' (expected: cmp | c1d | nominal)"
        )),
    }
}

/// Parses `--pin-shells NF,NC` requiring `NF >= 2` fuel shells and `NC >= 1` clad shells.
fn parse_pin_shells(spec: &str) -> Result<(usize, usize), String> {
    let mut parts = spec.split(',');
    let nf = parts
        .next()
        .ok_or_else(|| format!("invalid --pin-shells '{spec}' (expected NF,NC)"))?
        .parse::<usize>()
        .map_err(|_| format!("invalid fuel shells in '{spec}'"))?;
    let nc = parts
        .next()
        .ok_or_else(|| format!("invalid --pin-shells '{spec}' (expected NF,NC)"))?
        .parse::<usize>()
        .map_err(|_| format!("invalid clad shells in '{spec}'"))?;
    if parts.next().is_some() || nf < 2 || nc < 1 {
        return Err(format!("invalid --pin-shells '{spec}' (need NF>=2, NC>=1)"));
    }
    Ok((nf, nc))
}

/// Splits total axial planes `nz_total >= 5` into `(lower_plenum, lower_blanket, active, upper_blanket, upper_plenum)`.
fn spx_nz_segs(nz_total: usize) -> Result<(usize, usize, usize, usize, usize), String> {
    if nz_total < 5 {
        return Err(format!("--nz must be >= 5 (got {nz_total})"));
    }
    if nz_total == 18 {
        return Ok((2, 2, 10, 2, 2));
    }
    if nz_total == 10 {
        return Ok((1, 1, 6, 1, 1));
    }
    let side = (nz_total / 9).max(1);
    let act = nz_total
        .checked_sub(4 * side)
        .filter(|&a| a >= 1)
        .ok_or_else(|| format!("cannot split nz={nz_total} into 5 axial segments"))?;
    Ok((side, side, act, side, side))
}

/// Loads the nuclear data bundle from `bundle_dir`, falling back to the built-in `SPX` `ECCO-33` bundle.
fn load_3d_bundle(bundle_dir: Option<&Path>) -> Result<NuclearDataBundle, String> {
    match bundle_dir {
        Some(dir) => atome_io::load_bundle(dir)
            .map_err(|e| format!("load bundle '{}': {e:?}", dir.display())),
        None => build_builtin_spx_ecco33_bundle(),
    }
}

/// Evaluates Bondarenko-shielded multigroup macro XS for one `(region, t_eff, t_na, rho_na)` state
/// with optional thermal expansion factor and depleted actinide number-density override `[at/b-cm]`.
fn eval_spx_column_xs_general(
    bundle: &NuclearDataBundle,
    provider: &BondarenkoXsProvider<'_>,
    lut: SpxRegionIndices,
    reg: usize,
    (t_eff, t_na, rho_na): (f64, f64, f64),
    fuel_exp_factor: f64,
    actinide_override: Option<&[f64; 8]>,
) -> Result<MacroXsField, String> {
    let m = bundle.manifest();
    let zais = &m.nuclide_zais;
    let ng = m.num_groups;
    let n_na_pure = if rho_na <= 0.0 {
        0.0
    } else {
        SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
            .map_err(|e| format!("na density: {e:?}"))?
    };

    let mut zais_nz = Vec::with_capacity(zais.len());
    let mut dens = Vec::with_capacity(zais.len());
    let mut temps = Vec::with_capacity(zais.len());
    for &z in zais {
        let d = if let Some(act) = actinide_override {
            if let Some(pos) = ACTINIDE_ZAIS.iter().position(|&az| az == z) {
                act[pos] * fuel_exp_factor
            } else if z == 80_160 {
                // Conserve MOX/UO2 O/M stoichiometry against live heavy-metal sum.
                let hm_tot: f64 = act.iter().sum();
                let om = if reg == lut.ic_mox || reg == lut.oc_mox {
                    1.98
                } else {
                    2.00
                };
                om * hm_tot * fuel_exp_factor
            } else {
                density_for_spx_region_in_bundle(
                    reg,
                    lut,
                    z,
                    zais,
                    n_na_pure,
                    fuel_exp_factor,
                )
            }
        } else {
            density_for_spx_region_in_bundle(
                reg,
                lut,
                z,
                zais,
                n_na_pure,
                fuel_exp_factor,
            )
        };
        if d <= 0.0 {
            continue;
        }
        zais_nz.push(z);
        dens.push(d);
        let t = if z >= 900_000 || z == 80_160 {
            t_eff
        } else {
            t_na
        };
        temps.push(t);
    }
    if zais_nz.is_empty() {
        zais_nz.push(zais[0]);
        dens.push(0.0);
        temps.push(t_na);
    }

    let norm_sph = spx_driver_normalized_sph(bundle, reg, lut);
    let f_vol = spx_region_escape_vol_frac(reg, lut);
    if (f_vol - 1.0).abs() > 1.0e-12 {
        let esc = bundle.escape_xs();
        let scaled_esc: Vec<f64> = (0..ng)
            .map(|g| esc.sigma_e_cm_inv[reg * ng + g] * f_vol)
            .collect();
        provider
            .evaluate_cell_macro_xs_with_escape(
                reg,
                &zais_nz,
                &dens,
                &temps,
                norm_sph.as_deref(),
                Some(&scaled_esc),
            )
            .map_err(|e| format!("eval macro xs (scaled escape): {e:?}"))
    } else {
        provider
            .evaluate_cell_macro_xs(reg, &zais_nz, &dens, &temps, norm_sph.as_deref())
            .map_err(|e| format!("eval macro xs: {e:?}"))
    }
}

/// Evaluates volumetric power `[W/cm^3]` from `(xs, flux)` and normalizes `flux` to `p_th_w`.
fn normalize_flux_and_cell_power(
    xs: &MacroXsField,
    cell_volumes: &[f64],
    flux: &FluxVec,
    mode: TransportMode,
    p_th_w: f64,
) -> Result<(FluxVec, Vec<f64>), String> {
    let nc = xs.n_cells;
    let ng = xs.n_groups;
    let dof_per_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };
    if flux.0.len() != ng * dof_per_g || cell_volumes.len() != nc {
        return Err("normalize_flux_and_cell_power dimension mismatch".to_string());
    }
    let mut q_raw = vec![0.0_f64; nc];
    let mut raw_power = 0.0_f64;
    for (c, (&vol, q_slot)) in cell_volumes.iter().zip(q_raw.iter_mut()).enumerate() {
        let kp_c = xs.cell_kappa_prompt_sig_f(c);
        let kd_c = xs.cell_kappa_decay_sig_f(c);
        let mut q = 0.0_f64;
        for g in 0..ng {
            let g_off = g * dof_per_g;
            let p0 = match mode {
                TransportMode::TransportSp3 => {
                    flux.0[g_off + 2 * c] - 2.0 * flux.0[g_off + 2 * c + 1]
                }
                TransportMode::DiffusionP1 => flux.0[g_off + c],
            };
            let ksf = kp_c[g] + kd_c[g];
            q += ksf * p0;
        }
        *q_slot = q;
        raw_power += vol * q;
    }
    if !raw_power.is_finite() || raw_power <= 0.0 {
        return Err(format!("non-positive integrated fission power {raw_power}"));
    }
    let scale = p_th_w / raw_power;
    let phi_norm = FluxVec(flux.0.iter().map(|&v| v * scale).collect());
    for q in &mut q_raw {
        *q *= scale;
    }
    Ok((phi_norm, q_raw))
}

/// Seeds uniform power `[W]` across active `MOX` assembly nodes summing to `SPX_POWER_W`.
fn initial_mox_th_power(map: &CoreMap, ax_kinds: &[AxialZoneKind]) -> Vec<f64> {
    let n_hex = map.assemblies.len();
    let nz = ax_kinds.len();
    let mut p_nodes = vec![0.0_f64; n_hex * nz];
    let mut n_active_mox_nodes = 0_usize;
    for sa in &map.assemblies {
        if matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) {
            for &ak in ax_kinds {
                if matches!(ak, AxialZoneKind::ActiveCore) {
                    n_active_mox_nodes += 1;
                }
            }
        }
    }
    let per_node = SPX_POWER_W / usize_to_f64(n_active_mox_nodes.max(1));
    for (sa_idx, sa) in map.assemblies.iter().enumerate() {
        if matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) {
            for (iz, &ak) in ax_kinds.iter().enumerate() {
                if matches!(ak, AxialZoneKind::ActiveCore) {
                    p_nodes[sa_idx * nz + iz] = per_node;
                }
            }
        }
    }
    p_nodes
}

/// Returns `(t_fuel_max_k, t_clad_outer_max_k, t_na_out_max_k, min_boiling_margin_k)` across `th`.
fn max_th_metrics(th: &ThField) -> (f64, f64, f64, f64) {
    let t_f_max = th
        .t_fuel_max
        .iter()
        .map(|v| v.get())
        .fold(0.0_f64, f64::max);
    let t_c_max = th
        .t_clad_outer
        .iter()
        .map(|v| v.get())
        .fold(0.0_f64, f64::max);
    let nz = th.n_axial.max(1);
    let mut t_na_out_max = 0.0_f64;
    for ch in 0..th.n_channels {
        let out_idx = ch * nz + (nz - 1);
        if let Some(t) = th.t_na.get(out_idx) {
            t_na_out_max = t_na_out_max.max(t.get());
        }
    }
    let min_bm = th
        .boiling_margin
        .iter()
        .map(|v| v.get())
        .fold(f64::INFINITY, f64::min);
    (t_f_max, t_c_max, t_na_out_max, min_bm)
}

/// Returns the maximum absolute effective fuel-temperature difference `[K]` between two `ThField` snapshots.
fn max_teff_diff_k(a: &ThField, b: &ThField) -> f64 {
    a.t_eff
        .iter()
        .zip(b.t_eff.iter())
        .map(|(&va, &vb)| (va.get() - vb.get()).abs())
        .fold(0.0_f64, f64::max)
}

// ---------------------------------------------------------------------------
// Driver 1: Full-Core 3D 33G Coupled Depletion (`deplete-3d-bench`)
// ---------------------------------------------------------------------------

// - structures section                                                               - //
/// Precomputed sparsity and decay constants for a stiff `n_nuclides` fast-spectrum Bateman chain.
struct BatemanChainSpec {
    n_nuclides: usize,
    /// Shared AMD symbolic ordering reused across all 591 zones and all burnup steps.
    ordering: SymbolicOrdering,
    /// Per-FP-chain `(lambda_s_inv, sig_c_barn, yield_per_fission)` for `idx >= IDX_FP_START`.
    fp_params: Vec<(f64, f64, f64)>,
}

/// One independently depleted fuel or radial-blanket assembly zone.
struct DepletionZone {
    reg_idx: usize,
    is_mox: bool,
    /// Neutronics cells belonging to this depletion zone.
    cells: Vec<usize>,
    /// TH nodes `(sa * nz + iz)` belonging to this depletion zone.
    th_nodes: Vec<usize>,
    /// Total fuel/blanket volume of this zone `[cm^3]`.
    volume_cm3: f64,
    /// Live isotopic number densities `[at/b-cm]`, length `n_nuclides`.
    n_state: Vec<f64>,
}

/// Effective 1-group actinide reaction rates `[s^-1]` for one depletion zone.
#[derive(Clone, Copy)]
struct ZoneActinideRates {
    /// `(capture_rate, fission_rate, n2n_rate)` `[s^-1]` for each of [`ACTINIDE_ZAIS`].
    rates: [(f64, f64, f64); 8],
    /// Total scalar flux `sum_g phi_g` `[n/(cm^2*s)]`.
    phi_tot: f64,
}

// - functions section                                                                - //
/// Constructs the `n_nuclides`-species Bateman chain specification and computes its shared AMD ordering.
fn build_bateman_chain_spec(n_nuclides: usize) -> Result<BatemanChainSpec, String> {
    if n_nuclides < MIN_DEPLETION_NUCLIDES {
        return Err(format!(
            "--nuclides must be >= {MIN_DEPLETION_NUCLIDES} (got {n_nuclides})"
        ));
    }
    let n_fp = n_nuclides - IDX_FP_START;
    let n_chains = (n_fp / 4).max(1);
    let mut fp_params = Vec::with_capacity(n_fp);
    // Reserve yield for explicit Xe-135 (0.064) and Sm-149 (0.013) chains; distribute remaining
    // 1.923 FP atoms/fission across the structured multi-step fast fission-product chains so
    // total FP yield sums cleanly to 2.000 atoms per fission.
    let explicit_fp_yield = 0.064 + 0.013;
    let chain_yield = (2.0 - explicit_fp_yield) / usize_to_f64(n_chains);
    for k in 0..n_fp {
        let stage = k % 4;
        let chain = k / 4;
        let frac = usize_to_f64(chain) / usize_to_f64(n_chains.max(1));
        let (half_life_s, sig_c_b, y_fiss) = match stage {
            // Short-lived beta- precursor: t_1/2 in [20 s, 600 s] (stiff fast decay)
            0 => (
                20.0 * 30.0_f64.powf(frac),
                0.15,
                if chain < n_chains { chain_yield } else { 0.0 },
            ),
            // Intermediate beta- daughter: t_1/2 in [1 h, 30 d]
            1 => (3_600.0 * 720.0_f64.powf(frac), 0.35 + 0.4 * frac, 0.0),
            // Long-lived fission product: t_1/2 in [1 y, 1e6 y]
            2 => (3.155_76e7 * 1.0e6_f64.powf(frac), 0.25 + 0.8 * frac, 0.0),
            // Stable/sink end-of-isobar fast FP absorber
            _ => (0.0, 0.0, 0.0),
        };
        let lambda = if half_life_s > 0.0 {
            std::f64::consts::LN_2 / half_life_s
        } else {
            0.0
        };
        fp_params.push((lambda, sig_c_b, y_fiss));
    }

    // Build prototype Bateman matrix with unit flux so all structurally nonzero edges exist,
    // canonicalize, and compute ONE shared AMD symbolic ordering.
    let proto_rates = ZoneActinideRates {
        rates: [(1.0e-8, 1.0e-8, 1.0e-10); 8],
        phi_tot: 1.0e15,
    };
    let proto_csr = build_zone_bateman_csr_raw(n_nuclides, &fp_params, &proto_rates)?;
    let canon = canonicalize_bateman_csr(&proto_csr)
        .map_err(|e| format!("canonicalize proto Bateman CSR: {e:?}"))?;
    let ordering = SymbolicOrdering::compute_min_degree(
        u32_to_usize(canon.n_rows),
        &canon.indptr,
        &canon.indices,
    )
    .map_err(|e| format!("Bateman AMD ordering: {e:?}"))?;

    Ok(BatemanChainSpec {
        n_nuclides,
        ordering,
        fp_params,
    })
}

fn push_transition(rows: &mut [Vec<(usize, f64)>], src: usize, dst: usize, rate: f64) {
    if rate <= 0.0 {
        return;
    }
    rows[src].push((src, -rate));
    rows[dst].push((src, rate));
}

#[allow(
    clippy::too_many_lines,
    reason = "enumerates explicit U/Np/Pu/Am/Cm, Xe-135/Sm-149, and multi-step FP Bateman transitions"
)]
fn build_zone_bateman_csr_raw(
    n_nuclides: usize,
    fp_params: &[(f64, f64, f64)],
    zr: &ZoneActinideRates,
) -> Result<CsrMatrixF64, String> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(6); n_nuclides];
    let ln2 = std::f64::consts::LN_2;
    let phi_b = zr.phi_tot * BARN_TO_CM2;

    // Helper for fission -> explicit Xe/Sm precursors + structured FP chains (conserves 2 FPs/fission
    // while removing 1 actinide atom).
    let add_fission = |rows: &mut [Vec<(usize, f64)>], src: usize, rf: f64| {
        if rf <= 0.0 {
            return;
        }
        rows[src].push((src, -rf));
        rows[IDX_TE135].push((src, 0.032 * rf));
        rows[IDX_I135].push((src, 0.032 * rf));
        rows[IDX_ND149].push((src, 0.013 * rf));
        for (k, &(_, _, y)) in fp_params.iter().enumerate() {
            if y > 0.0 {
                rows[IDX_FP_START + k].push((src, y * rf));
            }
        }
    };

    let (c_u235, f_u235, _) = zr.rates[0];
    let (c_u238, f_u238, n2n_u238) = zr.rates[1];
    let (c_pu238, f_pu238, _) = zr.rates[2];
    let (c_pu239, f_pu239, n2n_pu239) = zr.rates[3];
    let (c_pu240, f_pu240, n2n_pu240) = zr.rates[4];
    let (c_pu241, f_pu241, _) = zr.rates[5];
    let (c_pu242, f_pu242, _) = zr.rates[6];
    let (c_am241, f_am241, _) = zr.rates[7];

    // Uranium + Neptunium chains
    push_transition(&mut rows, IDX_U235, IDX_U236, c_u235);
    add_fission(&mut rows, IDX_U235, f_u235);
    push_transition(&mut rows, IDX_U236, IDX_U237, 0.45 * phi_b);
    add_fission(&mut rows, IDX_U236, 0.09 * phi_b);
    push_transition(&mut rows, IDX_U237, IDX_NP237, ln2 / (6.75 * SEC_PER_DAY));

    push_transition(&mut rows, IDX_U238, IDX_U239, c_u238);
    push_transition(&mut rows, IDX_U238, IDX_U237, n2n_u238);
    add_fission(&mut rows, IDX_U238, f_u238);
    push_transition(&mut rows, IDX_U239, IDX_NP239, ln2 / (23.45 * 60.0));
    push_transition(&mut rows, IDX_NP239, IDX_PU239, ln2 / (2.356 * SEC_PER_DAY));
    push_transition(&mut rows, IDX_NP239, IDX_PU240, 1.2 * phi_b);
    push_transition(&mut rows, IDX_NP237, IDX_PU238, 1.5 * phi_b);
    add_fission(&mut rows, IDX_NP237, 0.30 * phi_b);

    // Plutonium chains
    push_transition(&mut rows, IDX_PU238, IDX_PU239, c_pu238);
    push_transition(
        &mut rows,
        IDX_PU238,
        IDX_ACT_SINK,
        ln2 / (87.7 * 365.25 * SEC_PER_DAY),
    );
    add_fission(&mut rows, IDX_PU238, f_pu238);

    push_transition(&mut rows, IDX_PU239, IDX_PU240, c_pu239);
    push_transition(&mut rows, IDX_PU239, IDX_PU238, n2n_pu239);
    add_fission(&mut rows, IDX_PU239, f_pu239);

    push_transition(&mut rows, IDX_PU240, IDX_PU241, c_pu240);
    push_transition(&mut rows, IDX_PU240, IDX_PU239, n2n_pu240);
    add_fission(&mut rows, IDX_PU240, f_pu240);

    push_transition(&mut rows, IDX_PU241, IDX_PU242, c_pu241);
    push_transition(
        &mut rows,
        IDX_PU241,
        IDX_AM241,
        ln2 / (14.35 * 365.25 * SEC_PER_DAY),
    );
    add_fission(&mut rows, IDX_PU241, f_pu241);

    push_transition(&mut rows, IDX_PU242, IDX_AM243, c_pu242);
    add_fission(&mut rows, IDX_PU242, f_pu242);

    // Minor actinides (Am-241, Am-242m, Am-243, Cm-242, Cm-244)
    push_transition(&mut rows, IDX_AM241, IDX_CM242, 0.85 * c_am241);
    push_transition(&mut rows, IDX_AM241, IDX_AM242M, 0.15 * c_am241);
    push_transition(
        &mut rows,
        IDX_AM241,
        IDX_NP237,
        ln2 / (432.2 * 365.25 * SEC_PER_DAY),
    );
    add_fission(&mut rows, IDX_AM241, f_am241);

    push_transition(&mut rows, IDX_AM242M, IDX_AM243, 0.60 * phi_b);
    push_transition(
        &mut rows,
        IDX_AM242M,
        IDX_CM242,
        ln2 / (141.0 * 365.25 * SEC_PER_DAY),
    );
    add_fission(&mut rows, IDX_AM242M, 3.2 * phi_b);

    push_transition(&mut rows, IDX_AM243, IDX_CM244, 1.5 * phi_b);
    add_fission(&mut rows, IDX_AM243, 0.20 * phi_b);

    push_transition(&mut rows, IDX_CM242, IDX_PU238, ln2 / (162.8 * SEC_PER_DAY));
    add_fission(&mut rows, IDX_CM242, 0.55 * phi_b);

    push_transition(
        &mut rows,
        IDX_CM244,
        IDX_PU240,
        ln2 / (18.1 * 365.25 * SEC_PER_DAY),
    );
    push_transition(&mut rows, IDX_CM244, IDX_ACT_SINK, 0.70 * phi_b);
    add_fission(&mut rows, IDX_CM244, 0.40 * phi_b);

    // Explicit Xe-135 & Sm-149 fission-product poison chains
    push_transition(&mut rows, IDX_TE135, IDX_I135, ln2 / 19.0);
    push_transition(&mut rows, IDX_I135, IDX_XE135, ln2 / (6.57 * 3_600.0));
    push_transition(
        &mut rows,
        IDX_XE135,
        IDX_CS135,
        ln2 / (9.14 * 3_600.0) + 1.5 * phi_b,
    );
    push_transition(&mut rows, IDX_ND149, IDX_PM149, ln2 / (1.73 * 3_600.0));
    push_transition(&mut rows, IDX_PM149, IDX_SM149, ln2 / (53.08 * 3_600.0));
    push_transition(&mut rows, IDX_SM149, IDX_SM150, 2.2 * phi_b);

    // Multi-step fast fission-product isobar chains (4 stages per chain)
    for (k, &(lam, sig_c, _)) in fp_params.iter().enumerate() {
        let idx = IDX_FP_START + k;
        let stage = k % 4;
        if stage < 3 && idx + 1 < n_nuclides {
            push_transition(&mut rows, idx, idx + 1, lam + sig_c * phi_b);
        }
    }

    // Build canonical strictly-ascending CSR with explicit diagonal slot in every row.
    let mut indptr = Vec::with_capacity(n_nuclides + 1);
    let mut indices = Vec::with_capacity(n_nuclides * 5);
    let mut values = Vec::with_capacity(n_nuclides * 5);
    for (r, row) in rows.iter_mut().enumerate() {
        let row_start = indices.len();
        indptr.push(usize_to_u32(row_start).map_err(|e| format!("csr indptr: {e:?}"))?);
        row.push((r, 0.0));
        row.sort_unstable_by_key(|&(col, _)| col);
        for &(col, val) in row.iter() {
            let col_u32 = usize_to_u32(col).map_err(|e| format!("csr col: {e:?}"))?;
            if indices.len() > row_start && indices.last().copied() == Some(col_u32) {
                if let Some(last) = values.last_mut() {
                    *last += val;
                }
            } else {
                indices.push(col_u32);
                values.push(val);
            }
        }
    }
    indptr.push(usize_to_u32(indices.len()).map_err(|e| format!("csr end: {e:?}"))?);
    let n_u32 = usize_to_u32(n_nuclides).map_err(|e| format!("csr n: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

fn average_bateman_csrs(
    a: &[CsrMatrixF64],
    b: &[CsrMatrixF64],
) -> Result<Vec<CsrMatrixF64>, String> {
    if a.len() != b.len() {
        return Err("average_bateman_csrs length mismatch".to_string());
    }
    a.par_iter()
        .zip(b.par_iter())
        .map(|(ma, mb)| {
            if ma.indptr != mb.indptr || ma.indices != mb.indices {
                return Err(
                    "Bateman CSR sparsity mismatch between predictor and corrector"
                        .to_string(),
                );
            }
            let values: Vec<f64> = ma
                .values
                .iter()
                .zip(mb.values.iter())
                .map(|(&va, &vb)| f64::midpoint(va, vb))
                .collect();
            Ok(CsrMatrixF64 {
                n_rows: ma.n_rows,
                n_cols: ma.n_cols,
                indptr: ma.indptr.clone(),
                indices: ma.indices.clone(),
                values,
            })
        })
        .collect()
}

fn init_depletion_zones(
    map: &CoreMap,
    mesh: &HexZMesh,
    ax_kinds: &[AxialZoneKind],
    lut: SpxRegionIndices,
    bundle: &NuclearDataBundle,
    n_nuclides: usize,
) -> Result<(Vec<DepletionZone>, Vec<Option<usize>>), String> {
    let nz = mesh.nz();
    let cph = mesh.base_2d().cells_per_hex();
    let n_hex = map.assemblies.len();
    let vols = mesh.cell_volumes();
    let zais = &bundle.manifest().nuclide_zais;
    let mut cell_to_zone: Vec<Option<usize>> = vec![None; mesh.num_cells()];
    let mut zones = Vec::new();

    for (sa_idx, sa) in map.assemblies.iter().enumerate() {
        let (reg_idx, is_mox) = match sa.zone {
            AssemblyZone::InnerCoreMox => (lut.ic_mox, true),
            AssemblyZone::OuterCoreMox => (lut.oc_mox, true),
            AssemblyZone::RadialBlanket => (lut.rad_blanket, false),
            _ => continue,
        };
        let z_idx = zones.len();
        let mut cells = Vec::new();
        let mut th_nodes = Vec::new();
        let mut vol_sum = 0.0_f64;
        for (iz, &ak) in ax_kinds.iter().enumerate() {
            let include_layer = if is_mox {
                matches!(ak, AxialZoneKind::ActiveCore)
            } else {
                matches!(
                    ak,
                    AxialZoneKind::LowerBlanket
                        | AxialZoneKind::ActiveCore
                        | AxialZoneKind::UpperBlanket
                )
            };
            if !include_layer {
                continue;
            }
            th_nodes.push(sa_idx * nz + iz);
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "depletion zone cell overflow".to_string())?;
                cell_to_zone[c] = Some(z_idx);
                cells.push(c);
                vol_sum += vols[c];
            }
        }
        let mut n_state = vec![0.0_f64; n_nuclides];
        for (k, &zai) in ACTINIDE_ZAIS.iter().enumerate() {
            // Initialize every tracked actinide using the canonical Superphénix composition
            // (using full ACTINIDE_ZAIS slice so all 8 actinides get their true BOL density,
            // even on reduced starter bundles where e.g. Pu-242/Am-241 are not in the XS library).
            let d = density_for_spx_region_in_bundle(
                reg_idx,
                lut,
                zai,
                &ACTINIDE_ZAIS,
                0.0,
                1.0,
            );
            n_state[ACTINIDE_STATE_SLOTS[k]] = d;
        }
        let _ = zais;
        zones.push(DepletionZone {
            reg_idx,
            is_mox,
            cells,
            th_nodes,
            volume_cm3: vol_sum,
            n_state,
        });
    }
    Ok((zones, cell_to_zone))
}

/// Copies the 8 tracked actinide densities `[at/b-cm]` (clamped `>= 0.0`) from a zone Bateman state.
fn extract_zone_actinides(n_state: &[f64]) -> [f64; 8] {
    std::array::from_fn(|k| n_state[ACTINIDE_STATE_SLOTS[k]].max(0.0))
}

// - types section                                                                    - //
/// Memoization key `(zone, region, t_eff_bits, t_na_bits, rho_na_bits)` for depleted column XS.
type DepKey = (usize, usize, u64, u64, u64);
/// Per-column state `(opt_zone, region, (t_eff_k, t_na_k, rho_na))`.
type DepColState = (Option<usize>, usize, (f64, f64, f64));
/// Output `(k_eff, flux, (t_fuel_max_k, t_clad_max_k, t_na_out_max_k))` of a coupled depletion step.
type CoupledSolveStepOut = (f64, FluxVec, (f64, f64, f64));
/// Memoization key `(region, t_eff_bits, t_na_bits, rho_na_bits)` for non-depleted structural columns.
type PureColKey = (usize, u64, u64, u64);

// - functions section                                                                - //
#[allow(
    clippy::too_many_arguments,
    reason = "packs 3D 33G MacroXsField from live depleted assembly inventories and live 919-channel TH state"
)]
fn pack_depleted_macro_xs(
    bundle: &NuclearDataBundle,
    provider: &BondarenkoXsProvider<'_>,
    lut: SpxRegionIndices,
    mesh: &HexZMesh,
    cell_regions: &[usize],
    zones: &[DepletionZone],
    zone_states: &[Vec<f64>],
    cell_to_zone: &[Option<usize>],
    th: &ThField,
) -> Result<MacroXsField, String> {
    let m = bundle.manifest();
    let (ng, idel) = (m.num_groups, m.delayed_group_count);
    let cph = mesh.base_2d().cells_per_hex();
    let n_hex = mesh.base_2d().num_cells() / cph;
    let nz = mesh.nz();
    let n_cols = n_hex * nz;
    let n_cells = mesh.num_cells();

    // Deduplicate bit-identical `(zone_opt, reg, t_eff, t_na, rho_na)` column states so non-fissile
    // reflectors/plenums/rods collapse to ~10 states while active fuel columns run in parallel.
    let mut slot_of: HashMap<DepKey, usize> = HashMap::new();
    let mut states: Vec<DepColState> = Vec::new();
    let mut col_state = Vec::with_capacity(n_cols);

    for sa in 0..n_hex {
        for iz in 0..nz {
            let c0 = prism_cell_index(iz, sa, 0, n_hex, cph)
                .ok_or_else(|| "dep xs prism overflow".to_string())?;
            let reg = cell_regions[c0];
            let z_opt = cell_to_zone[c0];
            let node = sa * nz + iz;
            let is_fuel_reg = reg == lut.ic_mox
                || reg == lut.oc_mox
                || reg == lut.rad_blanket
                || reg == lut.ax_blanket;
            let t_eff_v = if is_fuel_reg {
                th.t_eff[node].get()
            } else {
                th.t_na[node].get()
            };
            let state = (t_eff_v, th.t_na[node].get(), th.rho_na[node]);
            let z_tag = z_opt.unwrap_or(usize::MAX);
            let key: DepKey = (
                z_tag,
                reg,
                state.0.to_bits(),
                state.1.to_bits(),
                state.2.to_bits(),
            );
            let next = states.len();
            let slot = *slot_of.entry(key).or_insert_with(|| {
                states.push((z_opt, reg, state));
                next
            });
            col_state.push(slot);
        }
    }
    if !validate_index_map(&col_state, n_cols, states.len()) {
        return Err("depleted column-to-state map failed C15 index check".to_string());
    }

    let state_xs_res: Vec<Result<MacroXsField, String>> = states
        .par_iter()
        .map(|&(z_opt, reg, th_state)| {
            let act_opt = z_opt.map(|zi| extract_zone_actinides(&zone_states[zi]));
            let _ = zones;
            eval_spx_column_xs_general(
                bundle,
                provider,
                lut,
                reg,
                th_state,
                1.0,
                act_opt.as_ref(),
            )
        })
        .collect();
    let mut state_xs = Vec::with_capacity(states.len());
    for r in state_xs_res {
        state_xs.push(r?);
    }

    let _ = (n_cells, ng, idel);
    pack_hexz_column_states(nz, n_hex, cph, &col_state, &state_xs)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes shielded 33G actinide reaction rates and Bateman CSR matrices in parallel across all 591 zones"
)]
fn build_all_zone_bateman_matrices(
    bundle: &NuclearDataBundle,
    provider: &BondarenkoXsProvider<'_>,
    lut: SpxRegionIndices,
    chain: &BatemanChainSpec,
    zones: &[DepletionZone],
    zone_states: &[Vec<f64>],
    mesh: &HexZMesh,
    flux: &FluxVec,
    mode: TransportMode,
    th: &ThField,
) -> Result<(Vec<CsrMatrixF64>, Vec<ZoneActinideRates>), String> {
    let m = bundle.manifest();
    let ng = m.num_groups;
    let zais = &m.nuclide_zais;
    let nc = mesh.num_cells();
    let vols = mesh.cell_volumes();
    let dof_per_g = match mode {
        TransportMode::TransportSp3 => 2 * nc,
        TransportMode::DiffusionP1 => nc,
    };

    let per_zone: Vec<Result<(CsrMatrixF64, ZoneActinideRates), String>> = zones
        .par_iter()
        .enumerate()
        .map(|(zi, zone)| {
            // Volume-averaged 33-group scalar flux over this zone's fuel/blanket cells.
            let mut phi_g = vec![0.0_f64; ng];
            for &c in &zone.cells {
                let v = vols[c];
                for (g, slot) in phi_g.iter_mut().enumerate().take(ng) {
                    let g_off = g * dof_per_g;
                    let p0 = match mode {
                        TransportMode::TransportSp3 => {
                            flux.0[g_off + 2 * c] - 2.0 * flux.0[g_off + 2 * c + 1]
                        }
                        TransportMode::DiffusionP1 => flux.0[g_off + c],
                    };
                    *slot += v * p0.max(0.0);
                }
            }
            let inv_v = 1.0 / zone.volume_cm3.max(1.0e-12);
            let mut phi_tot = 0.0_f64;
            for pg in &mut phi_g {
                *pg *= inv_v;
                phi_tot += *pg;
            }

            // Mean fuel temperature and sodium temperature/density for self-shielded micro-XS.
            let n_nodes = usize_to_f64(zone.th_nodes.len().max(1));
            let t_eff = zone
                .th_nodes
                .iter()
                .map(|&n| th.t_eff[n].get())
                .sum::<f64>()
                / n_nodes;
            let t_na =
                zone.th_nodes.iter().map(|&n| th.t_na[n].get()).sum::<f64>() / n_nodes;
            let rho_na =
                zone.th_nodes.iter().map(|&n| th.rho_na[n]).sum::<f64>() / n_nodes;
            let n_na_pure = SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
                .map_err(|e| format!("zone na dens: {e:?}"))?;

            let act = extract_zone_actinides(&zone_states[zi]);
            let mut dens = Vec::with_capacity(zais.len());
            let mut temps = Vec::with_capacity(zais.len());
            for &z in zais {
                let d = if let Some(pos) = ACTINIDE_ZAIS.iter().position(|&az| az == z) {
                    act[pos]
                } else if z == 80_160 {
                    let om = if zone.is_mox { 1.98 } else { 2.00 };
                    om * act.iter().sum::<f64>()
                } else {
                    density_for_spx_region_in_bundle(
                        zone.reg_idx,
                        lut,
                        z,
                        zais,
                        n_na_pure,
                        1.0,
                    )
                };
                dens.push(d.max(0.0));
                temps.push(if z >= 900_000 || z == 80_160 {
                    t_eff
                } else {
                    t_na
                });
            }

            let micro = provider
                .evaluate_cell_shielded_micro_xs(zone.reg_idx, zais, &dens, &temps, None)
                .map_err(|e| format!("zone {zi} micro xs: {e:?}"))?;

            let mut rates = [(0.0_f64, 0.0_f64, 0.0_f64); 8];
            for (k, &az) in ACTINIDE_ZAIS.iter().enumerate() {
                if let Some(pos) = zais.iter().position(|&z| z == az) {
                    let base = pos * ng;
                    let (mut rc, mut rf, mut rn2n) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for (g, &pg) in phi_g.iter().enumerate().take(ng) {
                        let pf = pg * BARN_TO_CM2;
                        rc += micro.sigma_capture[base + g] * pf;
                        rf += micro.sigma_fission[base + g] * pf;
                        rn2n += micro.sigma_n2n[base + g] * pf;
                    }
                    rates[k] = (rc, rf, rn2n);
                } else {
                    let (sc, sf, sn2n) = ACTINIDE_FALLBACK_XS_B[k];
                    let pf = phi_tot * BARN_TO_CM2;
                    rates[k] = (sc * pf, sf * pf, sn2n * pf);
                }
            }

            let zr = ZoneActinideRates { rates, phi_tot };
            let csr =
                build_zone_bateman_csr_raw(chain.n_nuclides, &chain.fp_params, &zr)?;
            Ok((csr, zr))
        })
        .collect();

    let mut mats = Vec::with_capacity(zones.len());
    let mut all_rates = Vec::with_capacity(zones.len());
    for item in per_zone {
        let (m_csr, r) = item?;
        mats.push(m_csr);
        all_rates.push(r);
    }
    Ok((mats, all_rates))
}

/// Computes `(hm_mass_thm, fissile_pu_kg, br, total_atoms_weighted)` across all zones.
fn compute_depletion_inventory_metrics(
    zones: &[DepletionZone],
    zone_states: &[Vec<f64>],
    rates: &[ZoneActinideRates],
) -> (f64, f64, f64, f64) {
    let mut hm_mass_g = 0.0_f64;
    let mut fissile_pu_g = 0.0_f64;
    let mut fissile_prod = 0.0_f64;
    let mut fissile_dest = 0.0_f64;
    let mut total_atom_equiv = 0.0_f64;

    for (zi, zone) in zones.iter().enumerate() {
        let n = &zone_states[zi];
        let v = zone.volume_cm3;
        for (k, &slot) in ACTINIDE_STATE_SLOTS.iter().enumerate() {
            let moles = n[slot] * v / AVOGADRO_BARN_CM;
            hm_mass_g += moles * ACTINIDE_MASSES_G_MOL[k];
            if slot == IDX_PU239 || slot == IDX_PU241 {
                fissile_pu_g += moles * ACTINIDE_MASSES_G_MOL[k];
            }
        }
        // Instantaneous fissile breeding ratio: (U-238 capture + Pu-240 capture) /
        // (Pu-239 abs + Pu-241 abs + U-235 abs).
        let zr = &rates[zi];
        fissile_prod += v * (n[IDX_U238] * zr.rates[1].0 + n[IDX_PU240] * zr.rates[4].0);
        fissile_dest += v
            * (n[IDX_U235] * (zr.rates[0].0 + zr.rates[0].1)
                + n[IDX_PU239] * (zr.rates[3].0 + zr.rates[3].1)
                + n[IDX_PU241] * (zr.rates[5].0 + zr.rates[5].1));

        // Exact atom conservation invariant: 1 actinide fission -> 2 FP atoms, so
        // sum(actinides) + 0.5 * sum(FPs) is strictly conserved across closed chains!
        let act_sum: f64 = n[0..IDX_TE135].iter().sum();
        let fp_sum: f64 = n[IDX_TE135..].iter().sum();
        total_atom_equiv += v * (act_sum + 0.5 * fp_sum);
    }

    let hm_mass_thm = hm_mass_g * 1.0e-6;
    let fissile_pu_kg = fissile_pu_g * 1.0e-3;
    let br = if fissile_dest > 0.0 {
        fissile_prod / fissile_dest
    } else {
        0.0
    };
    (hm_mass_thm, fissile_pu_kg, br, total_atom_equiv)
}

// - structures section                                                               - //
/// Neutronics + TH warm-start cache held across burnup steps.
struct Deplete3dSolveCache {
    pattern: MeshSparsityPattern,
    nem_setup: Option<NemMeshSetup>,
    fvm_warm: Option<(FluxVec, f64)>,
    nem_warm: Option<NemWarmState>,
    th_cur: ThField,
}

// - functions section                                                                - //
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "solves one coupled 3D 33G neutronics + 919-SA TH state for depletion predictor or corrector with adaptive Eisenstat-Walker tolerances"
)]
fn solve_deplete_3d_coupled_state(
    opts: &Deplete3dOpts,
    bundle: &NuclearDataBundle,
    provider: &BondarenkoXsProvider<'_>,
    lut: SpxRegionIndices,
    mesh: &HexZMesh,
    cell_regions: &[usize],
    zones: &[DepletionZone],
    zone_states: &[Vec<f64>],
    cell_to_zone: &[Option<usize>],
    th_model: &MultiChannelThModel,
    mapper: &ThSpatialMapper,
    bc: &CoreBoundaryInputs,
    cache: &mut Deplete3dSolveCache,
    max_coupler_iters: usize,
    backend: &mut ComputeBackend,
) -> Result<CoupledSolveStepOut, String> {
    let mut xs_s = 0.0_f64;
    let mut neut_s = 0.0_f64;
    let mut th_s = 0.0_f64;
    let final_tol = if opts.fast {
        EigenTol {
            k_tol: 1.0e-5,
            flux_tol: 1.0e-4,
            fiss_tol: 1.0e-5,
            inner_floor: 1.0e-6,
        }
    } else if opts.solver == Deplete3dSolver::Nem {
        opts.tol.eigen_tol()
    } else {
        EigenTol {
            k_tol: 1.0e-6,
            flux_tol: 1.0e-5,
            fiss_tol: 1.0e-6,
            inner_floor: 1.0e-7,
        }
    };
    let final_dhat_tol = if opts.fast {
        TrigonalNemConfig::default().d_hat_tol
    } else {
        opts.tol.d_hat_tol()
    };
    let eigen_cfg = EigenConfig {
        max_outer: 120,
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };

    let mut keff = 1.0_f64;
    let mut phi_norm = FluxVec(Vec::new());
    let mut last_dt_eff = f64::INFINITY;
    let max_iters = max_coupler_iters.max(1);

    for iter in 0..max_iters {
        // Eisenstat-Walker-style loose inner coupling tolerances on early Picard trials;
        // the final accepted state is always solved strictly at `(final_tol, final_dhat_tol)`.
        let use_final_tol = iter + 1 == max_iters || (iter > 0 && last_dt_eff < 2.0);
        let scale = if use_final_tol {
            1.0
        } else if iter == 0 {
            100.0
        } else {
            (last_dt_eff * 1.0e-5).clamp(1.0, 100.0)
        };
        let iter_tol = if use_final_tol {
            final_tol
        } else {
            EigenTol {
                k_tol: (final_tol.k_tol * scale).min(1.0e-4),
                flux_tol: (final_tol.flux_tol * scale).min(1.0e-3),
                fiss_tol: (final_tol.fiss_tol * scale).min(1.0e-4),
                inner_floor: (final_tol.inner_floor * scale).min(1.0e-5),
            }
        };
        let iter_dhat_tol = if use_final_tol {
            final_dhat_tol
        } else {
            (final_dhat_tol * scale).min(1.0e-4)
        };
        let nem_solver = TrigonalNemSolver::new(TrigonalNemConfig {
            d_hat_tol: iter_dhat_tol,
            ..TrigonalNemConfig::default()
        });

        let t0 = Instant::now();
        let xs = pack_depleted_macro_xs(
            bundle,
            provider,
            lut,
            mesh,
            cell_regions,
            zones,
            zone_states,
            cell_to_zone,
            &cache.th_cur,
        )?;
        xs_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let (k_sol, flux_raw) = match opts.solver {
            Deplete3dSolver::Fvm => {
                #[cfg(feature = "cuda")]
                let op = if matches!(backend, ComputeBackend::Cuda(_))
                    && atome_cuda::gpu_compact_sp3_enabled()
                {
                    MultiGroupOperator::assemble_steady_compact_with_pattern(
                        mesh,
                        &xs,
                        eigen_cfg.precond,
                        &cache.pattern,
                    )
                    .map_err(|e| format!("deplete3d compact assemble: {e:?}"))?
                } else {
                    MultiGroupOperator::assemble_with_pattern(
                        TransportMode::TransportSp3,
                        mesh,
                        &xs,
                        eigen_cfg.precond,
                        &cache.pattern,
                    )
                    .map_err(|e| format!("deplete3d assemble: {e:?}"))?
                };
                #[cfg(not(feature = "cuda"))]
                let op = MultiGroupOperator::assemble_with_pattern(
                    TransportMode::TransportSp3,
                    mesh,
                    &xs,
                    eigen_cfg.precond,
                    &cache.pattern,
                )
                .map_err(|e| format!("deplete3d assemble: {e:?}"))?;
                let guess = cache.fvm_warm.as_ref().map(|(f, k)| (f, *k));
                let sol = backend.solve_eigen_cmfd(
                    mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &iter_tol, guess,
                )?;
                cache.fvm_warm = Some((sol.solution.flux.clone(), sol.solution.keff));
                (sol.solution.keff, sol.solution.flux)
            }
            Deplete3dSolver::Nem => {
                #[cfg(feature = "cuda")]
                let (sol, warm) = if let ComputeBackend::Cuda(ctx) = backend
                    && mesh.num_cells() >= 32_768
                    && atome_cuda::gpu_device_coarse_enabled()
                {
                    let mut dev = atome_cuda::GpuCoarseEigen::new(&ctx.rt, &ctx.lib);
                    let res = nem_solver
                        .solve_eigenvalue_warm(
                            mesh,
                            &xs,
                            &iter_tol,
                            cache.nem_setup.as_ref(),
                            cache.nem_warm.as_ref(),
                            Some(&mut dev),
                        )
                        .map_err(|e| format!("deplete3d nem (gpu coarse): {e:?}"))?;
                    ctx.record_bytes(dev.stats.bytes_moved);
                    res
                } else {
                    nem_solver
                        .solve_eigenvalue_warm(
                            mesh,
                            &xs,
                            &iter_tol,
                            cache.nem_setup.as_ref(),
                            cache.nem_warm.as_ref(),
                            None,
                        )
                        .map_err(|e| format!("deplete3d nem: {e:?}"))?
                };
                #[cfg(not(feature = "cuda"))]
                let (sol, warm) = nem_solver
                    .solve_eigenvalue_warm(
                        mesh,
                        &xs,
                        &iter_tol,
                        cache.nem_setup.as_ref(),
                        cache.nem_warm.as_ref(),
                        None,
                    )
                    .map_err(|e| format!("deplete3d nem: {e:?}"))?;
                cache.nem_warm = Some(warm);
                (sol.keff, sol.flux)
            }
        };
        neut_s += t1.elapsed().as_secs_f64();

        let (p_norm, q_cells) = normalize_flux_and_cell_power(
            &xs,
            mesh.cell_volumes(),
            &flux_raw,
            TransportMode::TransportSp3,
            SPX_POWER_W,
        )?;
        keff = k_sol;
        phi_norm = p_norm;

        let t2 = Instant::now();
        let p_nodes = mapper
            .neutronics_power_to_th(&q_cells, mesh.cell_volumes())
            .map_err(|e| format!("deplete3d power map: {e:?}"))?;
        let th_next = th_model
            .solve_steady_with_guess(&p_nodes, bc, Some(&cache.th_cur))
            .map_err(|e| format!("deplete3d TH steady: {e:?}"))?;
        th_s += t2.elapsed().as_secs_f64();

        let dt_eff = max_teff_diff_k(&th_next, &cache.th_cur);
        last_dt_eff = dt_eff;
        cache.th_cur = th_next;
        if dt_eff < 0.5 && use_final_tol {
            break;
        }
    }

    Ok((keff, phi_norm, (xs_s, neut_s, th_s)))
}

/// Runs the full-core 919-SA 3D 33-group coupled `CE/LI` `CRAM-16` depletion benchmark.
///
/// # Errors
/// Returns `Err(String)` if bundle loading, mesh/TH construction, eigensolves, CRAM-16, or I/O fail.
#[allow(
    clippy::too_many_lines,
    reason = "orchestrates full 3D 33G coupled depletion loop, phase timings, and CSV/report export"
)]
pub(crate) fn run_deplete_3d_bench(
    out_dir: &Path,
    opts: &Deplete3dOpts,
) -> Result<Deplete3dSummary, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let t_total = Instant::now();

    let bundle = load_3d_bundle(opts.bundle_dir.as_deref())?;
    let ng = bundle.manifest().num_groups;
    let library_id = bundle.manifest().library_id.clone();
    let lut = resolve_spx_region_indices(&bundle)?;
    let map_src = load_spx_core_map_for_preset(Some(opts.preset))?;
    let map = &map_src.map;
    let n_hex = map.assemblies.len();

    let nz_segs = spx_nz_segs(opts.nz)?;
    let (mesh, ax_kinds, cell_regions) =
        build_spx_hex_z_mesh(map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let nz = mesh.nz();
    let cph = mesh.base_2d().cells_per_hex();
    let dz_m: Vec<f64> = mesh
        .z_edges()
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();

    let mut th_cfg = ThModelConfig::default();
    th_cfg.pin_cfg.check_melt = false;
    let th_model = build_spx_core_channels(
        map,
        &dz_m,
        opts.pin_shells.0,
        opts.pin_shells.1,
        10.0,
        th_cfg,
    )
    .map_err(|e| format!("deplete3d th_model: {e:?}"))?;
    let mapper = ThSpatialMapper::from_hex_z_mesh(n_hex, cph, nz)
        .map_err(|e| format!("deplete3d mapper: {e:?}"))?;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(SPX_T_IN_K); n_hex],
        mdot_core: KgPerS::new(SPX_MDOT_KG_S),
        p_out: Pascal::new(SPX_P_OUT_PA),
        z_cr: vec![0.0; 3],
    };

    // Initial HFP-like TH guess with 3.0 GWth distributed over active MOX nodes only.
    let p_init = initial_mox_th_power(map, &ax_kinds);
    let th_init = th_model
        .solve_steady(&p_init, &bc)
        .map_err(|e| format!("deplete3d init TH: {e:?}"))?;

    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("deplete3d pattern: {e:?}"))?;
    let nem_setup = match opts.solver {
        Deplete3dSolver::Fvm => None,
        Deplete3dSolver::Nem => Some(
            NemMeshSetup::build(&mesh)
                .map_err(|e| format!("deplete3d nem setup: {e:?}"))?,
        ),
    };
    let mut cache = Deplete3dSolveCache {
        pattern,
        nem_setup,
        fvm_warm: None,
        nem_warm: None,
        th_cur: th_init,
    };

    let chain = build_bateman_chain_spec(opts.n_nuclides)?;
    let (zones, cell_to_zone) =
        init_depletion_zones(map, &mesh, &ax_kinds, lut, &bundle, opts.n_nuclides)?;
    let mut zone_states: Vec<Vec<f64>> =
        zones.iter().map(|z| z.n_state.clone()).collect();
    let provider = BondarenkoXsProvider::new(&bundle)
        .without_sigma0_cache()
        .with_0d_fission_spectrum();
    let cram_cfg = CramConfig {
        order: CramOrder::Cram16,
        form: CramForm::Ipf,
        m_sub: 1,
        clamp_negative: true,
    };
    let mut backend = init_driver_backend(opts.use_gpu, opts.device, &opts.ptx_cache)?;

    let mut xs_total = 0.0_f64;
    let mut neut_total = 0.0_f64;
    let mut th_total = 0.0_f64;
    let mut cram_total = 0.0_f64;

    // BOC coupled equilibrium (step 0).
    let t_boc = Instant::now();
    let (k_boc, phi_bos, (xs0, neut0, th0)) = solve_deplete_3d_coupled_state(
        opts,
        &bundle,
        &provider,
        lut,
        &mesh,
        &cell_regions,
        &zones,
        &zone_states,
        &cell_to_zone,
        &th_model,
        &mapper,
        &bc,
        &mut cache,
        4,
        &mut backend,
    )?;
    xs_total += xs0;
    neut_total += neut0;
    th_total += th0;

    let t_r0 = Instant::now();
    let (mut mats_bos, mut rates_bos) = build_all_zone_bateman_matrices(
        &bundle,
        &provider,
        lut,
        &chain,
        &zones,
        &zone_states,
        &mesh,
        &phi_bos,
        TransportMode::TransportSp3,
        &cache.th_cur,
    )?;
    cram_total += t_r0.elapsed().as_secs_f64();

    let (hm_boc_thm, fissile_pu_boc_kg, br_boc, atoms_boc) =
        compute_depletion_inventory_metrics(&zones, &zone_states, &rates_bos);
    let (tf0, tc0, tna0, bm0) = max_th_metrics(&cache.th_cur);
    let mut hist_csv = String::from(
        "step,efpd,burnup_gwd_thm,keff,dk_boc_pcm,br,fissile_pu_kg,hm_mass_thm,t_fuel_max_k,t_clad_max_k,t_na_out_max_k,min_boil_margin_k,step_wall_s,xs_s,neut_s,th_s,cram_s,atom_bal_err\n",
    );
    let _ = writeln!(
        hist_csv,
        "0,0.000,0.000000,{k_boc:.8},0.000,{br_boc:.6},{fissile_pu_boc_kg:.3},{hm_boc_thm:.4},{tf0:.2},{tc0:.2},{tna0:.2},{bm0:.2},{:.4},{xs0:.4},{neut0:.4},{th0:.4},0.0000,0.000e0",
        t_boc.elapsed().as_secs_f64()
    );

    let dt_efpd = opts.total_efpd / usize_to_f64(opts.n_steps);
    let dt_s = dt_efpd * SEC_PER_DAY;
    let power_gw = SPX_POWER_W * 1.0e-9;
    let mut k_last = k_boc;
    let mut br_last = br_boc;
    let mut fissile_pu_last = fissile_pu_boc_kg;
    let mut max_atom_bal_err = 0.0_f64;
    let n_bins = 16_usize.min(n_hex.max(1));
    let bin_sz = n_hex.max(1).div_ceil(n_bins);
    let nc = mesh.num_cells();
    let n_steps_tot = opts.n_steps + 1;
    let mut flux_traj = vec![0.0_f64; n_bins * nz * ng * n_steps_tot];
    let record_flux_step = |traj: &mut [f64], step_idx: usize, flux: &FluxVec| {
        let dof_per_g = 2 * nc;
        for iz in 0..nz {
            for sa in 0..n_hex {
                let b = (sa / bin_sz).min(n_bins - 1);
                let cell =
                    prism_cell_index(iz, sa, 0, n_hex, mesh.base_2d().cells_per_hex());
                if let Some(c) = cell {
                    for g in 0..ng {
                        let g_off = g * dof_per_g;
                        let p0 = if g_off + 2 * c + 1 < flux.0.len() {
                            flux.0[g_off + 2 * c] - 2.0 * flux.0[g_off + 2 * c + 1]
                        } else {
                            0.0
                        };
                        traj[((b * nz + iz) * ng + g) * n_steps_tot + step_idx] += p0;
                    }
                }
            }
        }
    };
    record_flux_step(&mut flux_traj, 0, &phi_bos);

    for step in 1..=opts.n_steps {
        let t_step = Instant::now();
        let mut step_xs = 0.0_f64;
        let mut step_neut = 0.0_f64;
        let mut step_th = 0.0_f64;
        let mut step_cram = 0.0_f64;

        // 1. CE/LI Predictor CRAM-16 step using BOS Bateman matrices.
        let t_c1 = Instant::now();
        let pred_states = deplete_zones_backend(
            &mats_bos,
            &zone_states,
            dt_s,
            cram_cfg,
            &chain.ordering,
            opts.n_nuclides,
            &mut backend,
        )
        .map_err(|e| format!("step {step} predictor: {e}"))?;
        step_cram += t_c1.elapsed().as_secs_f64();

        // 2. Predictor-end coupled 3D 33G flux + 919-SA TH solve (NEVER skipped — Decision #3).
        let (_, phi_pred, (xs_p, neut_p, th_p)) = solve_deplete_3d_coupled_state(
            opts,
            &bundle,
            &provider,
            lut,
            &mesh,
            &cell_regions,
            &zones,
            &pred_states,
            &cell_to_zone,
            &th_model,
            &mapper,
            &bc,
            &mut cache,
            2,
            &mut backend,
        )?;
        step_xs += xs_p;
        step_neut += neut_p;
        step_th += th_p;

        // 3. CE/LI Corrector: midpoint matrix 0.5 * (A_BOS + A_pred) -> CRAM-16 from N_BOS.
        let t_c2 = Instant::now();
        let (mats_pred, _) = build_all_zone_bateman_matrices(
            &bundle,
            &provider,
            lut,
            &chain,
            &zones,
            &pred_states,
            &mesh,
            &phi_pred,
            TransportMode::TransportSp3,
            &cache.th_cur,
        )?;
        let mats_mid = average_bateman_csrs(&mats_bos, &mats_pred)?;
        zone_states = deplete_zones_backend(
            &mats_mid,
            &zone_states,
            dt_s,
            cram_cfg,
            &chain.ordering,
            opts.n_nuclides,
            &mut backend,
        )
        .map_err(|e| format!("step {step} corrector: {e}"))?;
        step_cram += t_c2.elapsed().as_secs_f64();

        // 4. EOC coupled 3D 33G flux + 919-SA TH solve (becomes BOS of next step).
        let (k_eoc, phi_eoc, (xs_c, neut_c, th_c)) = solve_deplete_3d_coupled_state(
            opts,
            &bundle,
            &provider,
            lut,
            &mesh,
            &cell_regions,
            &zones,
            &zone_states,
            &cell_to_zone,
            &th_model,
            &mapper,
            &bc,
            &mut cache,
            2,
            &mut backend,
        )?;
        step_xs += xs_c;
        step_neut += neut_c;
        step_th += th_c;

        let t_c3 = Instant::now();
        let (mats_next, rates_next) = build_all_zone_bateman_matrices(
            &bundle,
            &provider,
            lut,
            &chain,
            &zones,
            &zone_states,
            &mesh,
            &phi_eoc,
            TransportMode::TransportSp3,
            &cache.th_cur,
        )?;
        step_cram += t_c3.elapsed().as_secs_f64();

        xs_total += step_xs;
        neut_total += step_neut;
        th_total += step_th;
        cram_total += step_cram;

        mats_bos = mats_next;
        rates_bos = rates_next;
        k_last = k_eoc;
        record_flux_step(&mut flux_traj, step, &phi_eoc);

        let efpd = usize_to_f64(step) * dt_efpd;
        let bu_gwd_thm = power_gw * efpd / hm_boc_thm.max(1.0e-12);
        let (hm_thm, fpu_kg, br, atoms_now) =
            compute_depletion_inventory_metrics(&zones, &zone_states, &rates_bos);
        br_last = br;
        fissile_pu_last = fpu_kg;
        let atom_err = (atoms_now - atoms_boc).abs() / atoms_boc.max(1.0e-30);
        max_atom_bal_err = max_atom_bal_err.max(atom_err);
        let dk_pcm = (k_eoc - k_boc) * 1.0e5;
        let (tf, tc, tna, bm) = max_th_metrics(&cache.th_cur);

        let _ = writeln!(
            hist_csv,
            "{step},{efpd:.3},{bu_gwd_thm:.6},{k_eoc:.8},{dk_pcm:.3},{br:.6},{fpu_kg:.3},{hm_thm:.4},{tf:.2},{tc:.2},{tna:.2},{bm:.2},{:.4},{step_xs:.4},{step_neut:.4},{step_th:.4},{step_cram:.4},{atom_err:.3e}",
            t_step.elapsed().as_secs_f64()
        );
    }

    let wall_dur = t_total.elapsed();
    let wall_time_s = wall_dur.as_secs_f64();
    let (t_fuel_max_eoc_k, t_clad_max_eoc_k, t_na_out_max_eoc_k, _) =
        max_th_metrics(&cache.th_cur);
    let drho_swing_pcm = (1.0 / k_boc - 1.0 / k_last) * 1.0e5;
    let burnup_eoc_gwd_thm = power_gw * opts.total_efpd / hm_boc_thm.max(1.0e-12);
    let n_flux_solves = 1 + 2 * opts.n_steps;
    let gate_s = if opts.use_gpu { 120.0 } else { 300.0 };
    let pass_gate = wall_time_s <= gate_s;

    let mut sum_csv = String::from(
        "library_id,preset,solver,n_groups,n_cells,n_zones,n_nuclides,n_steps,n_flux_solves,total_efpd,k_boc,k_eoc,drho_swing_pcm,burnup_eoc_gwd_thm,br_eoc,fissile_pu_boc_kg,fissile_pu_eoc_kg,t_fuel_max_eoc_k,t_clad_max_eoc_k,t_na_out_max_eoc_k,max_atom_bal_err,wall_time_s,xs_time_s,neut_time_s,th_time_s,cram_time_s,gate_le_300s\n",
    );
    let _ = writeln!(
        sum_csv,
        "{library_id},{},{},{ng},{},{},{},{},{n_flux_solves},{:.3},{k_boc:.8},{k_last:.8},{drho_swing_pcm:.3},{burnup_eoc_gwd_thm:.6},{br_last:.6},{fissile_pu_boc_kg:.3},{fissile_pu_last:.3},{t_fuel_max_eoc_k:.2},{t_clad_max_eoc_k:.2},{t_na_out_max_eoc_k:.2},{max_atom_bal_err:.3e},{wall_time_s:.3},{xs_total:.3},{neut_total:.3},{th_total:.3},{cram_total:.3},{pass_gate}",
        opts.preset.as_str(),
        opts.solver.as_str(),
        mesh.num_cells(),
        zones.len(),
        opts.n_nuclides,
        opts.n_steps,
        opts.total_efpd
    );

    let conv_tier = convergence_label(opts);
    let mut report = format!(
        "ATOME M10 Feat 2: 3D 33-Group Coupled Superphénix Depletion Benchmark\n\
         ======================================================================\n\
         Library        : {library_id} ({ng}G)\n\
         Mesh / Zones   : {} cells ({n_hex} SA x {nz}L, {:?}), {} depleting zones, {} nuclides/zone (CRAM-16 CE/LI)\n\
         Solver / Steps : {} | {} steps ({n_flux_solves} full 3D flux+TH solves, 0 skipped) over {:.1} EFPD\n\
         Convergence    : {conv_tier}\n\
         Reactivity     : k_BOC = {k_boc:.6}, k_EOC = {k_last:.6}, Δρ = {drho_swing_pcm:+.1} pcm\n\
         Burnup / Breed : BU_EOC = {burnup_eoc_gwd_thm:.3} GWd/tHM | BR_EOC = {br_last:.4} | Pu_fiss: {fissile_pu_boc_kg:.1} -> {fissile_pu_last:.1} kg\n\
         EOC TH Peaks   : T_fuel_max = {t_fuel_max_eoc_k:.1} K, T_clad_max = {t_clad_max_eoc_k:.1} K, T_Na_out_max = {t_na_out_max_eoc_k:.1} K\n\
         Atom Balance   : max rel err = {max_atom_bal_err:.3e}\n\
         Wall Time      : {wall_time_s:.2} s (XS={xs_total:.2}s, Neut={neut_total:.2}s, TH={th_total:.2}s, CRAM={cram_total:.2}s)\n\
         Feat 2 Gate    : {} (target <= {gate_s:.1} s)\n",
        mesh.num_cells(),
        opts.subdivision,
        zones.len(),
        opts.n_nuclides,
        opts.solver.as_str(),
        opts.n_steps,
        opts.total_efpd,
        if pass_gate { "PASS" } else { "FAIL" }
    );

    fs::write(out_dir.join("deplete_3d_history.csv"), hist_csv)
        .map_err(|e| format!("write deplete_3d_history.csv: {e}"))?;
    fs::write(out_dir.join("deplete_3d_summary.csv"), sum_csv)
        .map_err(|e| format!("write deplete_3d_summary.csv: {e}"))?;
    // Insight 5: Archive pooled multigroup burnup flux trajectory in binary .atgtt format.
    if n_steps_tot >= 2
        && let Ok(comp) = compress_flux_trajectory_atg(
            &flux_traj,
            &[n_bins, nz, ng, n_steps_tot],
            1.0e-6,
            Some(23),
        )
    {
        let m = comp.manifest();
        fs::write(out_dir.join("flux_trajectory.atgtt"), comp.to_bytes())
            .map_err(|e| format!("write flux_trajectory.atgtt: {e}"))?;
        fs::write(
            out_dir.join("flux_trajectory_atg_manifest.csv"),
            comp.format_manifest_csv(),
        )
        .map_err(|e| format!("write flux_trajectory_atg_manifest.csv: {e}"))?;
        let _ = writeln!(
            report,
            "ATG Trajectory : accepted_tt={} ratio={:.2}x flux_rel_err={:.3e} ({} -> {} B)",
            m.accepted_tt,
            m.compression_ratio,
            m.flux_rel_l2_err,
            m.dense_bytes,
            m.compressed_bytes
        );
    }
    fs::write(out_dir.join("deplete_3d_report.txt"), report)
        .map_err(|e| format!("write deplete_3d_report.txt: {e}"))?;
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "deplete_3d_bench",
        wall_dur,
        None,
        None,
    )?;

    Ok(Deplete3dSummary {
        library_id,
        n_groups: ng,
        n_cells: mesh.num_cells(),
        n_zones: zones.len(),
        n_nuclides: opts.n_nuclides,
        n_steps: opts.n_steps,
        n_flux_solves,
        k_boc,
        k_eoc: k_last,
        drho_swing_pcm,
        burnup_eoc_gwd_thm,
        br_eoc: br_last,
        fissile_pu_boc_kg,
        fissile_pu_eoc_kg: fissile_pu_last,
        t_fuel_max_eoc_k,
        t_clad_max_eoc_k,
        t_na_out_max_eoc_k,
        max_atom_bal_err,
        wall_time_s,
        xs_time_s: xs_total,
        neut_time_s: neut_total,
        th_time_s: th_total,
        cram_time_s: cram_total,
        pass_gate,
        convergence: conv_tier,
    })
}

// ---------------------------------------------------------------------------
// Driver 2: Full-Core 3D 33G 100 s Coupled CRW & ULOF (`transient-3d-bench`)
// ---------------------------------------------------------------------------

/// Linearly blends two 1-cell `MacroXsField`s (`(1 - eta) * a + eta * b`) for partial rod layers.
fn blend_one_cell_xs(a: &MacroXsField, b: &MacroXsField, eta: f64) -> MacroXsField {
    let w0 = 1.0 - eta;
    let w1 = eta;
    let mix = |va: &[f64], vb: &[f64]| -> Vec<f64> {
        va.iter()
            .zip(vb.iter())
            .map(|(&x, &y)| w0 * x + w1 * y)
            .collect()
    };
    let sig_s0_a = a.sig_s0_cell(0);
    let sig_s0_b = b.sig_s0_cell(0);
    let ng = a.n_groups;
    let s0 = if sig_s0_a.indptr == sig_s0_b.indptr && sig_s0_a.indices == sig_s0_b.indices
    {
        CsrMatrixF64 {
            n_rows: sig_s0_a.n_rows,
            n_cols: sig_s0_a.n_cols,
            indptr: sig_s0_a.indptr.clone(),
            indices: sig_s0_a.indices.clone(),
            values: mix(&sig_s0_a.values, &sig_s0_b.values),
        }
    } else {
        // Union CSR rows for differing sparsity patterns.
        let mut indptr = Vec::with_capacity(ng + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        let mut row_map = vec![0.0_f64; ng];
        for r in 0..ng {
            indptr.push(u32::try_from(indices.len()).unwrap_or(u32::MAX));
            row_map.fill(0.0);
            let sa0 = u32_to_usize(sig_s0_a.indptr[r]);
            let ea0 = u32_to_usize(sig_s0_a.indptr[r + 1]);
            for k in sa0..ea0 {
                row_map[u32_to_usize(sig_s0_a.indices[k])] += w0 * sig_s0_a.values[k];
            }
            let sb0 = u32_to_usize(sig_s0_b.indptr[r]);
            let eb0 = u32_to_usize(sig_s0_b.indptr[r + 1]);
            for k in sb0..eb0 {
                row_map[u32_to_usize(sig_s0_b.indices[k])] += w1 * sig_s0_b.values[k];
            }
            for (c, &v) in row_map.iter().enumerate() {
                if v != 0.0 || c == r {
                    indices.push(u32::try_from(c).unwrap_or(u32::MAX));
                    values.push(v);
                }
            }
        }
        indptr.push(u32::try_from(indices.len()).unwrap_or(u32::MAX));
        CsrMatrixF64 {
            n_rows: sig_s0_a.n_rows,
            n_cols: sig_s0_a.n_cols,
            indptr,
            indices,
            values,
        }
    };
    let d0_inv = |st: f64| 1.0 / (3.0 * st.max(1.0e-12));
    let sig_tr = mix(a.state_sig_tr(), b.state_sig_tr());
    let sig_t2 = mix(a.state_sig_t2(), b.state_sig_t2());
    let d0: Vec<f64> = sig_tr.iter().map(|&s| d0_inv(s)).collect();
    let d2: Vec<f64> = sig_t2
        .iter()
        .map(|&s| 9.0 / (35.0 * s.max(1.0e-12)))
        .collect();
    MacroXsField::from_single_state(
        1,
        ng,
        a.delayed_groups,
        atome_data::MacroXsState {
            sig_t: mix(a.state_sig_t(), b.state_sig_t()),
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a: mix(a.state_sig_a(), b.state_sig_a()),
            nu_sig_f: mix(a.state_nu_sig_f(), b.state_nu_sig_f()),
            kappa_prompt_sig_f: mix(
                a.state_kappa_prompt_sig_f(),
                b.state_kappa_prompt_sig_f(),
            ),
            kappa_decay_sig_f: mix(
                a.state_kappa_decay_sig_f(),
                b.state_kappa_decay_sig_f(),
            ),
            chi: mix(a.state_chi(), b.state_chi()),
            chi_p: mix(a.state_chi_p(), b.state_chi_p()),
            chi_d: mix(a.state_chi_d(), b.state_chi_d()),
            beta_i: mix(a.state_beta_i(), b.state_beta_i()),
            inv_vel: mix(a.state_inv_vel(), b.state_inv_vel()),
            sig_s0: std::sync::Arc::new(s0),
        },
    )
    .unwrap_or_else(|_| MacroXsField::with_capacity(0, 0, ng, a.delayed_groups))
}

/// Cache key `(reg, t_eff_bits, t_na_bits, rho_na_bits, fuel_exp_bits)` for transient XS.
type TransientXsCacheKey = (usize, u64, u64, u64, u64);

// - structures section                                                               - //
/// Live 3D 33-group Superphénix cross-section provider with smooth partial-rod blending,
/// Doppler & sodium-density feedback, and 3D thermal-expansion dilution.
struct Spx3dTransientXs<'a> {
    bundle: &'a NuclearDataBundle,
    provider: BondarenkoXsProvider<'a>,
    map: CoreMap,
    ax_kinds: Vec<AxialZoneKind>,
    lut: SpxRegionIndices,
    regs_aro: Vec<usize>,
    nz: usize,
    n_hex: usize,
    cph: usize,
    xs_ns: AtomicU64,
    xs_calls: AtomicU64,
    xs_cache: std::sync::Mutex<HashMap<TransientXsCacheKey, MacroXsField>>,
}

impl Spx3dTransientXs<'_> {
    // functions
    fn reset_counters(&self) {
        self.xs_ns.store(0, Ordering::Relaxed);
        self.xs_calls.store(0, Ordering::Relaxed);
    }

    fn take_counters(&self) -> (f64, u64) {
        let ns = self.xs_ns.load(Ordering::Relaxed);
        let calls = self.xs_calls.load(Ordering::Relaxed);
        (u64_to_f64(ns) * 1.0e-9, calls)
    }
}

impl CrossSectionProvider for Spx3dTransientXs<'_> {
    // functions
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        n_dens: &[f64],
        z_cr_eff: &[f64],
    ) -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
        self.evaluate_macro_xs_with_strains(mesh, th, n_dens, z_cr_eff, 0.0, 0.0)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "macro XS evaluation with thermal-mechanical strains slightly exceeds 120 lines after 80-col wrapping"
    )]
    fn evaluate_macro_xs_with_strains(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        _n_dens: &[f64],
        z_cr_eff: &[f64],
        eps_r: f64,
        eps_z: f64,
    ) -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
        let t0 = Instant::now();
        let m = self.bundle.manifest();
        let (ng, idel) = (m.num_groups, m.delayed_group_count);
        let n_cells = mesh.num_cells();
        let n_cols = self.n_hex * self.nz;
        let exp_denom = (1.0 + eps_r).powi(2) * (1.0 + eps_z);
        if !exp_denom.is_finite() || exp_denom <= 0.0 {
            return Err(atome_neutronics::NeutronicsError::InvalidInput(format!(
                "invalid thermal expansion factor {exp_denom}"
            )));
        }
        let fuel_exp_factor = 1.0 / exp_denom;

        let ins_in =
            (z_cr_eff.first().copied().unwrap_or(0.0) / SPX_H0_ACTIVE_CM).clamp(0.0, 1.0);
        let ins_out = (z_cr_eff
            .get(1)
            .copied()
            .unwrap_or(ins_in * SPX_H0_ACTIVE_CM)
            / SPX_H0_ACTIVE_CM)
            .clamp(0.0, 1.0);
        let ins_sac =
            (z_cr_eff.get(2).copied().unwrap_or(0.0) / SPX_H0_ACTIVE_CM).clamp(0.0, 1.0);
        let weights = build_core_rod_weights_3d(
            &self.map,
            &self.ax_kinds,
            self.cph,
            ins_in,
            ins_out,
            ins_sac,
        )?;

        // Map each column to either a single pure state or a partial-rod blend of two states.
        let mut slot_of: HashMap<PureColKey, usize> = HashMap::new();
        let mut pure_states: Vec<(usize, (f64, f64, f64))> = Vec::new();
        let mut col_plan: Vec<(usize, Option<(usize, f64)>)> = Vec::with_capacity(n_cols);

        let is_fuel_reg = |reg: usize| -> bool {
            reg == self.lut.ic_mox
                || reg == self.lut.oc_mox
                || reg == self.lut.rad_blanket
                || reg == self.lut.ax_blanket
        };
        let mut intern = |reg: usize, th_st: (f64, f64, f64)| -> usize {
            // Non-fuel regions have zero actinide/oxygen density so `t_eff` is unused;
            // collapsing `t_eff` deduplicates sodium plenums, reflectors, and rods bit-exactly.
            let t_eff_key = if is_fuel_reg(reg) { th_st.0 } else { th_st.1 };
            let st = (t_eff_key, th_st.1, th_st.2);
            let key = (reg, st.0.to_bits(), st.1.to_bits(), st.2.to_bits());
            let next = pure_states.len();
            *slot_of.entry(key).or_insert_with(|| {
                pure_states.push((reg, st));
                next
            })
        };

        for sa in 0..self.n_hex {
            let rod_reg = match self.map.assemblies[sa].zone {
                AssemblyZone::MainControlRod => Some(self.lut.scp_abs),
                AssemblyZone::BackupShutdown => Some(self.lut.sac_abs),
                _ => None,
            };
            for iz in 0..self.nz {
                let c0 = prism_cell_index(iz, sa, 0, self.n_hex, self.cph).ok_or_else(
                    || SolverErr::InvalidInput("transient xs prism overflow".to_string()),
                )?;
                let node = sa * self.nz + iz;
                let th_st = (th.t_eff[node].get(), th.t_na[node].get(), th.rho_na[node]);
                let base_reg = self.regs_aro[c0];
                let eta = weights.cell_rodded_frac[c0];
                match (rod_reg, eta) {
                    (Some(r_abs), e) if e >= 1.0 - 1.0e-12 => {
                        let s = intern(r_abs, th_st);
                        col_plan.push((s, None));
                    }
                    (Some(r_abs), e) if e > 1.0e-12 => {
                        let s0 = intern(base_reg, th_st);
                        let s1 = intern(r_abs, th_st);
                        col_plan.push((s0, Some((s1, e))));
                    }
                    _ => {
                        let s = intern(base_reg, th_st);
                        col_plan.push((s, None));
                    }
                }
            }
        }

        let exp_key = fuel_exp_factor.to_bits();
        let cache_guard = self
            .xs_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut missing_idx: Vec<usize> = Vec::new();
        let mut state_xs_opts: Vec<Option<MacroXsField>> =
            Vec::with_capacity(pure_states.len());
        for (idx, &(reg, th_st)) in pure_states.iter().enumerate() {
            let ck = (
                reg,
                th_st.0.to_bits(),
                th_st.1.to_bits(),
                th_st.2.to_bits(),
                exp_key,
            );
            if let Some(hit) = cache_guard.get(&ck) {
                state_xs_opts.push(Some(hit.clone()));
            } else {
                state_xs_opts.push(None);
                missing_idx.push(idx);
            }
        }
        drop(cache_guard);

        let computed: Vec<Result<MacroXsField, String>> = missing_idx
            .par_iter()
            .map(|&idx| {
                let (reg, th_st) = pure_states[idx];
                eval_spx_column_xs_general(
                    self.bundle,
                    &self.provider,
                    self.lut,
                    reg,
                    th_st,
                    fuel_exp_factor,
                    None,
                )
            })
            .collect();
        let mut cache_guard = self
            .xs_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (&idx, r) in missing_idx.iter().zip(computed) {
            let val = r.map_err(SolverErr::InvalidInput)?;
            if cache_guard.len() < 65_536 {
                let (reg, th_st) = pure_states[idx];
                cache_guard.insert(
                    (
                        reg,
                        th_st.0.to_bits(),
                        th_st.1.to_bits(),
                        th_st.2.to_bits(),
                        exp_key,
                    ),
                    val.clone(),
                );
            }
            state_xs_opts[idx] = Some(val);
        }
        drop(cache_guard);
        let mut state_xs = Vec::with_capacity(pure_states.len());
        for opt in state_xs_opts {
            state_xs.push(
                opt.ok_or_else(|| SolverErr::InvalidInput("missing XS entry".into()))?,
            );
        }

        let _ = (ng, idel);
        let mut blend_map: HashMap<(usize, usize, u64), usize> = HashMap::new();
        let mut cell_to_state = Vec::with_capacity(n_cells);
        for iz in 0..self.nz {
            for sa in 0..self.n_hex {
                let (s0, blend_opt) = col_plan[sa * self.nz + iz];
                let slot = if let Some((s1, eta)) = blend_opt {
                    let key = (s0, s1, eta.to_bits());
                    if let Some(&existing) = blend_map.get(&key) {
                        existing
                    } else {
                        let blended =
                            blend_one_cell_xs(&state_xs[s0], &state_xs[s1], eta);
                        let id = state_xs.len();
                        state_xs.push(blended);
                        blend_map.insert(key, id);
                        id
                    }
                } else {
                    s0
                };
                let s_u32 = u32::try_from(slot)
                    .map_err(|_| SolverErr::InvalidInput("state index > u32".into()))?;
                cell_to_state.extend(std::iter::repeat_n(s_u32, self.cph));
            }
        }
        let xs = MacroXsField::from_one_cell_fields(cell_to_state, &state_xs)
            .map_err(|e| SolverErr::InvalidInput(e.to_string()))?;

        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.xs_ns.fetch_add(ns, Ordering::Relaxed);
        self.xs_calls.fetch_add(1, Ordering::Relaxed);
        Ok(xs)
    }
}

/// Converged HFP steady-state operating point reused across `CRW` and `ULOF`.
struct SpxTransientSteadyInit {
    op0: MultiGroupOperator,
    phi0: FluxVec,
    phi_adj0: FluxVec,
    k0: f64,
    th0: ThField,
    bc0: CoreBoundaryInputs,
    exp_cfg: TransientExpansionConfig,
    beta_eff_pcm: f64,
    lambda_gen_us: f64,
}

// - functions section                                                                - //
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "computes coupled HFP steady state, discrete adjoint, and reference expansion temperatures"
)]
fn solve_spx_transient_steady_init(
    mesh: &HexZMesh,
    pattern: &MeshSparsityPattern,
    xs_prov: &Spx3dTransientXs<'_>,
    th_model: &MultiChannelThModel,
    mapper: &ThSpatialMapper,
    z_cr0_cm: &[f64],
    fast: bool,
    backend: &mut ComputeBackend,
) -> Result<SpxTransientSteadyInit, String> {
    let n_hex = xs_prov.n_hex;
    let nz = xs_prov.nz;
    let n_nodes = n_hex * nz;
    let bc0 = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(SPX_T_IN_K); n_hex],
        mdot_core: KgPerS::new(SPX_MDOT_KG_S),
        p_out: Pascal::new(SPX_P_OUT_PA),
        z_cr: z_cr0_cm.to_vec(),
    };
    let p_init = initial_mox_th_power(&xs_prov.map, &xs_prov.ax_kinds);
    let th_init = th_model
        .solve_steady(&p_init, &bc0)
        .map_err(|e| format!("transient steady init TH: {e:?}"))?;
    let t_eff_init: Vec<f64> = th_init.t_eff.iter().map(|v| v.get()).collect();
    let t_na_init: Vec<f64> = th_init.t_na.iter().map(|v| v.get()).collect();

    let eigen_cfg = EigenConfig {
        max_outer: 150,
        ..EigenConfig::default()
    };
    let cmfd_cfg = CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    };
    let tol = if fast {
        EigenTol {
            k_tol: 1.0e-7,
            flux_tol: 1.0e-6,
            fiss_tol: 1.0e-7,
            inner_floor: 1.0e-8,
        }
    } else {
        EigenTol {
            k_tol: 1.0e-9,
            flux_tol: 1.0e-8,
            fiss_tol: 1.0e-9,
            inner_floor: 1.0e-10,
        }
    };
    let aa = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa: 3,
        max_iters: if fast { 12 } else { 20 },
        k_tol: if fast { 1.0e-6 } else { 1.0e-8 },
        power_rel_tol: if fast { 1.0e-4 } else { 1.0e-6 },
        t_eff_tol_k: if fast { 0.2 } else { 1.0e-2 },
        t_na_tol_k: if fast { 0.1 } else { 5.0e-3 },
        ..AndersonPicardConfig::default()
    });

    let mut coupler_th = th_init;
    let mut last_eig: Option<(FluxVec, f64)> = None;
    let dummy_dens: Vec<f64> = Vec::new();
    let coupled = aa
        .solve(&t_eff_init, &t_na_init, |t_e, t_n| {
            let mut trial_th = coupler_th.clone();
            for i in 0..n_nodes {
                trial_th.t_eff[i] = Kelvin::new(t_e[i]);
                trial_th.t_na[i] = Kelvin::new(t_n[i]);
                trial_th.rho_na[i] = SodiumFinkLeibowitz
                    .density(Kelvin::new(t_n[i]), bc0.p_out)
                    .unwrap_or(865.0);
            }
            let xs = xs_prov
                .evaluate_macro_xs(mesh, &trial_th, &dummy_dens, &bc0.z_cr)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let op = MultiGroupOperator::assemble_with_pattern(
                TransportMode::TransportSp3,
                mesh,
                &xs,
                eigen_cfg.precond,
                pattern,
            )
            .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
            let sol = backend
                .solve_eigen_cmfd(mesh, &xs, &op, &eigen_cfg, &cmfd_cfg, &tol, guess)
                .map_err(atome_th::ThError::NonConverged)?;
            last_eig = Some((sol.solution.flux.clone(), sol.solution.keff));
            let phi_p = normalize_power(&op, &sol.solution.flux, SPX_POWER_W)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let (qp, qd) = op
                .cell_prompt_and_decay_power(&phi_p.0)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let qc: Vec<f64> = qp.iter().zip(&qd).map(|(&a, &b)| a + b).collect();
            let pn = mapper.neutronics_power_to_th(&qc, mesh.cell_volumes())?;
            let th_next =
                th_model.solve_steady_with_guess(&pn, &bc0, Some(&coupler_th))?;
            coupler_th = th_next.clone();
            Ok((sol.solution.keff, qc, th_next))
        })
        .map_err(|e| format!("transient steady Anderson-Picard: {e:?}"))?;

    // Final exact forward + discrete adjoint at converged HFP TH state.
    let xs0 = xs_prov
        .evaluate_macro_xs(mesh, &coupled.th, &dummy_dens, &bc0.z_cr)
        .map_err(|e| format!("final steady xs: {e:?}"))?;
    let op0 = MultiGroupOperator::assemble_with_pattern(
        TransportMode::TransportSp3,
        mesh,
        &xs0,
        eigen_cfg.precond,
        pattern,
    )
    .map_err(|e| format!("final steady op: {e:?}"))?;
    let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
    let fwd =
        backend.solve_eigen_cmfd(mesh, &xs0, &op0, &eigen_cfg, &cmfd_cfg, &tol, guess)?;
    let adj = backend.solve_adjoint_cmfd(
        mesh,
        &xs0,
        &op0,
        &eigen_cfg,
        &cmfd_cfg,
        &tol,
        Some(fwd.solution.keff),
        None,
    )?;
    let phi0 = normalize_power(&op0, &fwd.solution.flux, SPX_POWER_W)
        .map_err(|e| format!("normalize HFP flux: {e:?}"))?;
    let kin = compute_kinetics_params(&op0, &phi0, &adj.solution.flux)
        .map_err(|e| format!("kinetics params: {e:?}"))?;

    // Initialize reference expansion temperatures to exact HFP steady-state means so
    // eps_z(0) == 0, eps_r(0) == 0, delta_z_cr_struct(0) == 0 (exact null-transient balance).
    let n_f = usize_to_f64(n_nodes);
    let t_fuel_ref_k = coupled.th.t_eff.iter().map(|t| t.get()).sum::<f64>() / n_f;
    let t_clad_ref_k = coupled.th.t_clad_outer.iter().map(|t| t.get()).sum::<f64>() / n_f;
    let mdot_sum: f64 = coupled.th.mdot_ch.iter().map(|m| m.get()).sum();
    let t_in_ref_k = (0..n_hex)
        .map(|c| coupled.th.mdot_ch[c].get() * coupled.th.t_na[c * nz].get())
        .sum::<f64>()
        / mdot_sum.max(1.0e-12);
    let t_out_ref_k = (0..n_hex)
        .map(|c| coupled.th.mdot_ch[c].get() * coupled.th.t_na[c * nz + nz - 1].get())
        .sum::<f64>()
        / mdot_sum.max(1.0e-12);

    let exp_cfg = TransientExpansionConfig {
        h0_active_cm: SPX_H0_ACTIVE_CM,
        alpha_fuel_k_inv: 1.1e-5,
        clad_locked: false,
        t_fuel_ref_k,
        t_clad_ref_k,
        t_in_ref_k,
        t_out_ref_k,
        w_pad: 0.5,
        l_dl_cm: 600.0,
        l_vessel_cm: 900.0,
        tau_diagrid_s: 12.0,
        tau_dl_s: 20.0,
        tau_vessel_s: 90.0,
        n_axial_mesh: nz,
    };

    Ok(SpxTransientSteadyInit {
        op0,
        phi0,
        phi_adj0: adj.solution.flux,
        k0: fwd.solution.keff,
        th0: coupled.th,
        bc0,
        exp_cfg,
        beta_eff_pcm: kin.beta_eff * 1.0e5,
        lambda_gen_us: kin.lambda_gen_s * 1.0e6,
    })
}

/// Evaluates boundary conditions at time `t_s` `[s]` for `crw` rod withdrawal or `ulof` pump coastdown.
fn scenario_bc_at(
    scenario: &str,
    bc0: &CoreBoundaryInputs,
    t_s: f64,
) -> CoreBoundaryInputs {
    let mut bc = bc0.clone();
    if scenario == "crw" {
        // Withdraw outer 15-SCP bank smoothly by 3.5 cm (30.0 -> 26.5 cm) over 0..15 s (~+$0.50).
        let ramp = (t_s / 15.0).clamp(0.0, 1.0);
        if bc.z_cr.len() >= 2 {
            bc.z_cr[1] = bc0.z_cr[1] - 3.5 * ramp;
        }
    } else {
        // ULOF primary sodium pump halving-time coastdown (tau = 8 s, 8% natural-circulation floor).
        let flow_frac = 0.08 + 0.92 / (1.0 + (t_s.max(0.0) / 8.0));
        bc.mdot_core = KgPerS::new(bc0.mdot_core.get() * flow_frac);
    }
    bc
}

/// Runs one 3D 33-group `PCQM` transient scenario (`crw` or `ulof`) with adaptive stepping and CSV export.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "runs one full 100 s 3D 33G PCQM scenario with adaptive stepping and CSV telemetry export"
)]
fn run_transient_3d_scenario(
    out_dir: &Path,
    scenario: &str,
    t_end_s: f64,
    fast: bool,
    bundle: &NuclearDataBundle,
    mesh_base: &HexZMesh,
    pattern: &MeshSparsityPattern,
    xs_prov: &Spx3dTransientXs<'_>,
    th_model: &MultiChannelThModel,
    cell_to_th_node: &[usize],
    steady: &SpxTransientSteadyInit,
    backend: &mut ComputeBackend,
) -> Result<Transient3dScenarioSummary, String> {
    let mut mesh = mesh_base.clone();
    let delayed_lambda = bundle.manifest().delayed_lambda_s_inv.clone();
    let mut state = TransientState::from_steady(
        &steady.op0,
        &mesh,
        steady.k0,
        &steady.phi0,
        &steady.phi_adj0,
        delayed_lambda,
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        steady.th0.clone(),
        Vec::new(),
        true,
    )
    .map_err(|e| format!("{scenario} TransientState::from_steady: {e:?}"))?;
    state.t_diagrid_k = steady.exp_cfg.t_in_ref_k;
    state.t_dl_k = steady.exp_cfg.t_out_ref_k;
    state.t_vessel_k = steady.exp_cfg.t_in_ref_k;

    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let cfg = TransientConfig {
        eta_tol: 1.0e-2,
        dt_min_s: 1.0e-5,
        dt_max_s: if fast { 1.0 } else { 10.0 },
        dt_pk_max_s: 5.0e-4,
        max_th_picard: if fast { 3 } else { 4 },
        th_picard_tol_k: 0.1,
        linear_tol: 1.0e-8,
        gmres_restart: 25,
        max_gmres_restarts: 4,
        allow_upscatter: false,
        include_phi2_time_deriv: true,
        couple_th: true,
        expansion: Some(steady.exp_cfg),
        cell_to_th_node: Some(cell_to_th_node.to_vec()),
    };
    let solver = FvmTransientSolver::new(cfg).with_pattern(pattern.clone());

    let (tf0, tc0, tna0, bm0) = max_th_metrics(&state.th_field);
    let mut hist_csv = String::from(
        "step,t_s,dt_s,power_rel,rho_pcm,rho_dollars,t_fuel_max_k,t_clad_max_k,t_na_out_max_k,min_boil_margin_k,eps_z_pcm_str,eps_r_pcm_str,dz_cr_cm,picard_iters,krylov_iters,rejections,shape_err\n",
    );
    let _ = writeln!(
        hist_csv,
        "0,0.0000,0.0000,1.000000,0.000,0.0000,{tf0:.2},{tc0:.2},{tna0:.2},{bm0:.2},0.000,0.000,0.0000,0,0,0,0.000e0"
    );

    let mut peak_power_rel = 1.0_f64;
    let mut peak_rho_pcm = 0.0_f64;
    let mut peak_t_fuel_k = tf0;
    let mut peak_t_clad_k = tc0;
    let mut peak_t_na_out_k = tna0;
    let mut min_boil_margin_k = bm0;
    let mut n_steps = 0_usize;
    let mut n_rejections = 0_usize;
    let mut total_picard_iters = 0_usize;
    let mut total_krylov_iters = 0_usize;

    let mut dt_trial: f64 = 0.5;
    xs_prov.reset_counters();
    let _ = take_transient_phase_secs();
    let t_pcqm = Instant::now();

    while state.t_s + 1.0e-9 < t_end_s {
        let mut dt = dt_trial.min(t_end_s - state.t_s);
        // Hit the CRW ramp end at t = 15.0 s cleanly so the slope kink is resolved.
        if scenario == "crw" && state.t_s < 15.0 - 1.0e-9 && state.t_s + dt > 15.0 {
            dt = 15.0 - state.t_s;
        }
        let bc_next = scenario_bc_at(scenario, &steady.bc0, state.t_s + dt);
        #[cfg(feature = "cuda")]
        let stats = if let ComputeBackend::Cuda(ctx) = backend {
            let mut gpu_st = atome_cuda::GpuSpaceTimeLinear::new(
                &ctx.rt,
                &ctx.lib,
                &mut ctx.sp3_cache,
            );
            let res = solver
                .step_pcqm_with_backend(
                    &neut,
                    &mut mesh,
                    xs_prov,
                    th_model,
                    &bc_next,
                    &mut state,
                    dt,
                    None,
                    Some(&mut gpu_st),
                )
                .map_err(|e| {
                    format!("{scenario} PCQM step at t={:.3}s (gpu): {e:?}", state.t_s)
                })?;
            let bytes = gpu_st.bytes_moved;
            ctx.record_bytes(bytes);
            res
        } else {
            solver
                .step_pcqm(
                    &neut, &mut mesh, xs_prov, th_model, &bc_next, &mut state, dt,
                )
                .map_err(|e| {
                    format!("{scenario} PCQM step at t={:.3}s: {e:?}", state.t_s)
                })?
        };
        #[cfg(not(feature = "cuda"))]
        let stats = {
            let _ = &backend;
            solver
                .step_pcqm(
                    &neut, &mut mesh, xs_prov, th_model, &bc_next, &mut state, dt,
                )
                .map_err(|e| {
                    format!("{scenario} PCQM step at t={:.3}s: {e:?}", state.t_s)
                })?
        };

        n_steps += 1;
        n_rejections += stats.rejections;
        total_picard_iters += stats.picard_iters;
        total_krylov_iters += stats.krylov_iters;
        dt_trial = stats.dt_next;

        let p_rel = state.power_w / state.power_w_0;
        let rho_pcm = state.prk_prev.rho * 1.0e5;
        let rho_dol = rho_pcm / steady.beta_eff_pcm.max(1.0e-12);
        let (tf, tc, tna, bm) = max_th_metrics(&state.th_field);
        peak_power_rel = peak_power_rel.max(p_rel);
        if rho_pcm.abs() > peak_rho_pcm.abs() {
            peak_rho_pcm = rho_pcm;
        }
        peak_t_fuel_k = peak_t_fuel_k.max(tf);
        peak_t_clad_k = peak_t_clad_k.max(tc);
        peak_t_na_out_k = peak_t_na_out_k.max(tna);
        min_boil_margin_k = min_boil_margin_k.min(bm);

        let _ = writeln!(
            hist_csv,
            "{n_steps},{:.4},{:.4},{p_rel:.6},{rho_pcm:.3},{rho_dol:.4},{tf:.2},{tc:.2},{tna:.2},{bm:.2},{:.3},{:.3},{:.4},{},{},{},{:.3e}",
            state.t_s,
            stats.dt_used,
            state.eps_z * 1.0e5,
            state.eps_r * 1.0e5,
            state.delta_z_cr_struct_cm,
            stats.picard_iters,
            stats.krylov_iters,
            stats.rejections,
            stats.shape_err
        );
    }

    let pcqm_wall_s = t_pcqm.elapsed().as_secs_f64();
    let phase_secs = take_transient_phase_secs();
    let (xs_time_s, xs_calls) = xs_prov.take_counters();
    let realtime_factor = t_end_s / pcqm_wall_s.max(1.0e-9);
    let final_power_rel = state.power_w / state.power_w_0;
    let final_rho_pcm = state.prk_prev.rho * 1.0e5;

    fs::write(
        out_dir.join(format!("transient_3d_{scenario}_history.csv")),
        hist_csv,
    )
    .map_err(|e| format!("write transient_3d_{scenario}_history.csv: {e}"))?;

    Ok(Transient3dScenarioSummary {
        scenario: scenario.to_string(),
        t_end_s,
        pcqm_wall_s,
        realtime_factor,
        xs_time_s,
        xs_calls,
        n_steps,
        n_rejections,
        total_picard_iters,
        total_krylov_iters,
        peak_power_rel,
        final_power_rel,
        peak_rho_pcm,
        final_rho_pcm,
        peak_t_fuel_k,
        peak_t_clad_k,
        peak_t_na_out_k,
        min_boil_margin_k,
        beta_eff_pcm: steady.beta_eff_pcm,
        lambda_gen_us: steady.lambda_gen_us,
        phase_secs,
    })
}

/// Runs the full-core 919-SA 3D 33-group 100 s coupled `CRW` / `ULOF` PCQM transient benchmark.
///
/// # Errors
/// Returns `Err(String)` if bundle loading, HFP steady init, PCQM integration, or I/O fail.
#[allow(
    clippy::too_many_lines,
    reason = "orchestrates HFP steady init, CRW/ULOF PCQM runs, and CSV/report export"
)]
pub(crate) fn run_transient_3d_bench(
    out_dir: &Path,
    opts: &Transient3dOpts,
) -> Result<Transient3dBenchSummary, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let t_total = Instant::now();

    let bundle = load_3d_bundle(opts.bundle_dir.as_deref())?;
    let ng = bundle.manifest().num_groups;
    let library_id = bundle.manifest().library_id.clone();
    let lut = resolve_spx_region_indices(&bundle)?;
    let map_src = load_spx_core_map_for_preset(Some(opts.preset))?;
    let map = map_src.map;
    let n_hex = map.assemblies.len();

    let nz_segs = spx_nz_segs(opts.nz)?;
    let (mesh, ax_kinds, regs_aro) =
        build_spx_hex_z_mesh(&map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let nz = mesh.nz();
    let cph = mesh.base_2d().cells_per_hex();
    let n_cells = mesh.num_cells();
    let dz_m: Vec<f64> = mesh
        .z_edges()
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();

    // Disable hard boiling/melt aborts so full 100 s unprotected transients integrate cleanly and
    // report exact margins in telemetry.
    let mut th_cfg = ThModelConfig {
        check_boiling: false,
        ..ThModelConfig::default()
    };
    th_cfg.pin_cfg.check_melt = false;
    let th_model = build_spx_core_channels(
        &map,
        &dz_m,
        opts.pin_shells.0,
        opts.pin_shells.1,
        10.0,
        th_cfg,
    )
    .map_err(|e| format!("transient3d th_model: {e:?}"))?;
    let mapper = ThSpatialMapper::from_hex_z_mesh(n_hex, cph, nz)
        .map_err(|e| format!("transient3d mapper: {e:?}"))?;
    let cell_to_th_node: Vec<usize> = (0..n_cells)
        .map(|c| {
            let (iz, sa, _sub) = prism_cell_decode(c, n_hex, cph);
            sa * nz + iz
        })
        .collect();
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("transient3d pattern: {e:?}"))?;

    let xs_prov = Spx3dTransientXs {
        bundle: &bundle,
        provider: BondarenkoXsProvider::new(&bundle).with_0d_fission_spectrum(),
        map,
        ax_kinds,
        lut,
        regs_aro,
        nz,
        n_hex,
        cph,
        xs_ns: AtomicU64::new(0),
        xs_calls: AtomicU64::new(0),
        xs_cache: std::sync::Mutex::new(HashMap::new()),
    };

    // Initial HFP critical operating state (30% SCP bank insertion, SAC ARO).
    let z_cr0 = [30.0_f64, 30.0, 0.0];
    let mut backend = init_driver_backend(opts.use_gpu, opts.device, &opts.ptx_cache)?;
    let t_init = Instant::now();
    let steady = solve_spx_transient_steady_init(
        &mesh,
        &pattern,
        &xs_prov,
        &th_model,
        &mapper,
        &z_cr0,
        opts.fast,
        &mut backend,
    )?;
    let init_wall_s = t_init.elapsed().as_secs_f64();

    let scenario_list: Vec<&str> = match opts.scenario {
        Transient3dScenario::Crw => vec!["crw"],
        Transient3dScenario::Ulof => vec!["ulof"],
        Transient3dScenario::Both => vec!["crw", "ulof"],
    };
    let mut scenarios = Vec::with_capacity(scenario_list.len());
    for sc in scenario_list {
        let sum = run_transient_3d_scenario(
            out_dir,
            sc,
            opts.t_end_s,
            opts.fast,
            &bundle,
            &mesh,
            &pattern,
            &xs_prov,
            &th_model,
            &cell_to_th_node,
            &steady,
            &mut backend,
        )?;
        scenarios.push(sum);
    }

    let mut sum_csv = String::from(
        "library_id,preset,n_groups,n_cells,init_wall_s,k0_hfp,scenario,t_end_s,pcqm_wall_s,realtime_factor,xs_time_s,xs_calls,n_steps,n_rejections,total_picard_iters,total_krylov_iters,peak_power_rel,final_power_rel,peak_rho_pcm,final_rho_pcm,peak_t_fuel_k,peak_t_clad_k,peak_t_na_out_k,min_boil_margin_k,beta_eff_pcm,lambda_gen_us,gate_lt_realtime\n",
    );
    let mut report = format!(
        "ATOME M10 Feat 2: 3D 33-Group Coupled Superphénix Transient Benchmark (PCQM + 1G-CMFD)\n\
         ======================================================================================\n\
         Library   : {library_id} ({ng}G)\n\
         Mesh      : {n_cells} cells ({n_hex} SA x {nz}L, {:?})\n\
         HFP Init  : k0 = {:.6}, beta_eff = {:.1} pcm, Lambda = {:.3} us ({init_wall_s:.2} s)\n",
        opts.subdivision, steady.k0, steady.beta_eff_pcm, steady.lambda_gen_us
    );
    for s in &scenarios {
        let pass_rt = s.pcqm_wall_s < s.t_end_s;
        let _ = writeln!(
            sum_csv,
            "{library_id},{},{ng},{n_cells},{init_wall_s:.3},{:.8},{},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{:.6},{:.6},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4},{pass_rt}",
            opts.preset.as_str(),
            steady.k0,
            s.scenario,
            s.t_end_s,
            s.pcqm_wall_s,
            s.realtime_factor,
            s.xs_time_s,
            s.xs_calls,
            s.n_steps,
            s.n_rejections,
            s.total_picard_iters,
            s.total_krylov_iters,
            s.peak_power_rel,
            s.final_power_rel,
            s.peak_rho_pcm,
            s.final_rho_pcm,
            s.peak_t_fuel_k,
            s.peak_t_clad_k,
            s.peak_t_na_out_k,
            s.min_boil_margin_k,
            s.beta_eff_pcm,
            s.lambda_gen_us
        );
        let p = s.phase_secs;
        let _ = writeln!(
            report,
            "  [{:4}] t_end={:.1}s | PCQM={:.2}s ({:.2}x RT, {}) | XS={:.2}s ({} calls) | steps={} (rej={}) picard={} krylov={} | P_peak={:.3} P_end={:.3} | rho_peak={:+.1}pcm | T_f={:.1}K T_c={:.1}K T_na={:.1}K BM_min={:.1}K\n         phases: xs={:.2}s asm={:.2}s prec_b={:.2}s cmfd_b={:.2}s gmres_a={:.2}s gmres_m={:.2}s gmres_cmfd={:.2}s prk={:.2}s th={:.2}s",
            s.scenario.to_ascii_uppercase(),
            s.t_end_s,
            s.pcqm_wall_s,
            s.realtime_factor,
            if pass_rt { "PASS < RT" } else { "FAIL >= RT" },
            s.xs_time_s,
            s.xs_calls,
            s.n_steps,
            s.n_rejections,
            s.total_picard_iters,
            s.total_krylov_iters,
            s.peak_power_rel,
            s.final_power_rel,
            s.peak_rho_pcm,
            s.peak_t_fuel_k,
            s.peak_t_clad_k,
            s.peak_t_na_out_k,
            s.min_boil_margin_k,
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            p[8]
        );
    }

    fs::write(out_dir.join("transient_3d_summary.csv"), sum_csv)
        .map_err(|e| format!("write transient_3d_summary.csv: {e}"))?;
    fs::write(out_dir.join("transient_3d_report.txt"), report)
        .map_err(|e| format!("write transient_3d_report.txt: {e}"))?;
    let total_dur: Duration = t_total.elapsed();
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "transient_3d_bench",
        total_dur,
        None,
        None,
    )?;

    let _ = spx_regions_3d; // keep import parity if extended later
    Ok(Transient3dBenchSummary {
        library_id,
        n_groups: ng,
        n_cells,
        init_wall_s,
        k0_hfp: steady.k0,
        scenarios,
    })
}

// ---------------------------------------------------------------------------
// CLI Dispatchers
// ---------------------------------------------------------------------------

fn parse_backend_flag(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "cpu" => Ok(false),
        "gpu" | "cuda" => Ok(true),
        other => Err(format!("unknown --backend '{other}' (expected cpu|gpu)")),
    }
}

fn parse_device_flag(v: &str) -> Result<usize, String> {
    v.parse().map_err(|_| format!("invalid --device '{v}'"))
}

#[allow(
    clippy::too_many_lines,
    reason = "parses all CLI flags for deplete-3d-bench including backend and solver options"
)]
fn parse_deplete_3d_args(args: &[String]) -> Result<(PathBuf, Deplete3dOpts), String> {
    let out_dir = PathBuf::from(args.get(2).ok_or_else(|| {
        "usage: atome-cli deplete-3d-bench <out_dir> [--bundle <dir>] [--preset cmp|c1d|nominal] [--subdivision hex1|tri1] [--nz N] [--steps N] [--efpd F] [--nuclides N] [--solver fvm|nem] [--tol precision|basic] [--pin-shells NF,NC] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>] [--fast]".to_string()
    })?);
    let mut opts = Deplete3dOpts::default();
    let (mut nz_set, mut steps_set, mut efpd_set, mut nuc_set, mut shells_set) =
        (false, false, false, false, false);
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                let v = args.get(i + 1).ok_or("--bundle requires a path")?;
                opts.bundle_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--preset" => {
                let v = args.get(i + 1).ok_or("--preset requires cmp|c1d|nominal")?;
                opts.preset = parse_preset(v)?;
                i += 2;
            }
            "--subdivision" => {
                let v = args.get(i + 1).ok_or("--subdivision requires hex1|tri1")?;
                opts.subdivision = parse_subdivision(v)?;
                i += 2;
            }
            "--nz" => {
                let v = args.get(i + 1).ok_or("--nz requires an integer")?;
                opts.nz = v.parse().map_err(|_| format!("invalid --nz '{v}'"))?;
                nz_set = true;
                i += 2;
            }
            "--steps" => {
                let v = args.get(i + 1).ok_or("--steps requires an integer")?;
                opts.n_steps = v.parse().map_err(|_| format!("invalid --steps '{v}'"))?;
                if opts.n_steps == 0 {
                    return Err("--steps must be >= 1".to_string());
                }
                steps_set = true;
                i += 2;
            }
            "--efpd" => {
                let v = args.get(i + 1).ok_or("--efpd requires a float")?;
                opts.total_efpd =
                    v.parse().map_err(|_| format!("invalid --efpd '{v}'"))?;
                if !opts.total_efpd.is_finite() || opts.total_efpd <= 0.0 {
                    return Err("--efpd must be > 0".to_string());
                }
                efpd_set = true;
                i += 2;
            }
            "--nuclides" => {
                let v = args.get(i + 1).ok_or("--nuclides requires an integer")?;
                opts.n_nuclides =
                    v.parse().map_err(|_| format!("invalid --nuclides '{v}'"))?;
                nuc_set = true;
                i += 2;
            }
            "--solver" => {
                let v = args.get(i + 1).ok_or("--solver requires fvm|nem")?;
                opts.solver = match v.to_ascii_lowercase().as_str() {
                    "fvm" => Deplete3dSolver::Fvm,
                    "nem" => Deplete3dSolver::Nem,
                    _ => {
                        return Err(format!(
                            "unknown --solver '{v}' (expected fvm | nem)"
                        ));
                    }
                };
                i += 2;
            }
            "--pin-shells" => {
                let v = args.get(i + 1).ok_or("--pin-shells requires NF,NC")?;
                opts.pin_shells = parse_pin_shells(v)?;
                shells_set = true;
                i += 2;
            }
            "--tol" => {
                let v = args.get(i + 1).ok_or("--tol requires precision|basic")?;
                opts.tol = SolverTolTier::parse(v)?;
                i += 2;
            }
            "--backend" => {
                let v = args.get(i + 1).ok_or("--backend requires cpu|gpu")?;
                opts.use_gpu = parse_backend_flag(v)?;
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                opts.device = parse_device_flag(v)?;
                i += 2;
            }
            "--ptx-cache" => {
                let v = args.get(i + 1).ok_or("--ptx-cache requires a path")?;
                opts.ptx_cache = PathBuf::from(v);
                i += 2;
            }
            "--fast" => {
                opts.fast = true;
                i += 1;
            }
            other => {
                return Err(format!("unknown deplete-3d-bench flag '{other}'"));
            }
        }
    }
    if opts.fast {
        if !nz_set {
            opts.nz = 10;
        }
        if !steps_set {
            opts.n_steps = 2;
        }
        if !efpd_set {
            opts.total_efpd = 30.0;
        }
        if !nuc_set {
            opts.n_nuclides = 150;
        }
        if !shells_set {
            opts.pin_shells = (4, 2);
        }
    }
    Ok((out_dir, opts))
}

/// Convergence tier of a depletion run as reported: the NEM tier with its `k` and `D_hat` gates,
/// or the fixed FVM / `--fast` tolerances.
fn convergence_label(opts: &Deplete3dOpts) -> String {
    if opts.fast {
        "fast smoke tolerances".to_string()
    } else if opts.solver == Deplete3dSolver::Nem {
        let t = opts.tol;
        format!(
            "{} (k <= {:e}, D_hat <= {:e})",
            t.as_str(),
            t.eigen_tol().k_tol,
            t.d_hat_tol()
        )
    } else {
        "fvm (k <= 1e-6)".to_string()
    }
}

/// Summary-line verdict of a Feat 2 speed gate.
fn gate_label(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

/// Exit status of a completed bench: success only when its Feat 2 speed gate passes, `3` when
/// the run completed but missed the gate (so scripts cannot mistake a slow run for a pass).
fn gate_exit_code(pass: bool) -> ExitCode {
    if pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    }
}

/// CLI entrypoint for `atome-cli deplete-3d-bench <out_dir> [options]`.
pub(crate) fn dispatch_deplete_3d_bench(args: &[String]) -> ExitCode {
    let (out_dir, opts) = match parse_deplete_3d_args(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("deplete-3d-bench argument error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_deplete_3d_bench(&out_dir, &opts) {
        Ok(s) => {
            println!(
                "deplete-3d-bench {} [{} | {}G | {} cells | {} zones x {} nuc | {} steps ({} solves) | {}]: k={:.6}->{:.6} (drho={:+.1}pcm) BU={:.2}GWd/tHM BR={:.4} Pu={:.1}->{:.1}kg Tf={:.1}K Tc={:.1}K Tna={:.1}K bal={:.1e} | total={:.2}s (xs={:.2}s neut={:.2}s th={:.2}s cram={:.2}s) -> {}",
                gate_label(s.pass_gate),
                s.library_id,
                s.n_groups,
                s.n_cells,
                s.n_zones,
                s.n_nuclides,
                s.n_steps,
                s.n_flux_solves,
                s.convergence,
                s.k_boc,
                s.k_eoc,
                s.drho_swing_pcm,
                s.burnup_eoc_gwd_thm,
                s.br_eoc,
                s.fissile_pu_boc_kg,
                s.fissile_pu_eoc_kg,
                s.t_fuel_max_eoc_k,
                s.t_clad_max_eoc_k,
                s.t_na_out_max_eoc_k,
                s.max_atom_bal_err,
                s.wall_time_s,
                s.xs_time_s,
                s.neut_time_s,
                s.th_time_s,
                s.cram_time_s,
                out_dir.display()
            );
            gate_exit_code(s.pass_gate)
        }
        Err(e) => {
            eprintln!("deplete-3d-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

/// Parses CLI arguments for `transient-3d-bench` into `(out_dir, Transient3dOpts)`.
fn parse_transient_3d_args(
    args: &[String],
) -> Result<(PathBuf, Transient3dOpts), String> {
    let out_dir = PathBuf::from(args.get(2).ok_or_else(|| {
        "usage: atome-cli transient-3d-bench <out_dir> [--bundle <dir>] [--preset cmp|c1d|nominal] [--subdivision hex1|tri1] [--nz N] [--scenario crw|ulof|both] [--t-end S] [--pin-shells NF,NC] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>] [--fast]".to_string()
    })?);
    let mut opts = Transient3dOpts::default();
    let (mut nz_set, mut tend_set, mut shells_set) = (false, false, false);
    let mut i = 3_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                let v = args.get(i + 1).ok_or("--bundle requires a path")?;
                opts.bundle_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--preset" => {
                let v = args.get(i + 1).ok_or("--preset requires cmp|c1d|nominal")?;
                opts.preset = parse_preset(v)?;
                i += 2;
            }
            "--subdivision" => {
                let v = args.get(i + 1).ok_or("--subdivision requires hex1|tri1")?;
                opts.subdivision = parse_subdivision(v)?;
                i += 2;
            }
            "--nz" => {
                let v = args.get(i + 1).ok_or("--nz requires an integer")?;
                opts.nz = v.parse().map_err(|_| format!("invalid --nz '{v}'"))?;
                nz_set = true;
                i += 2;
            }
            "--scenario" => {
                let v = args.get(i + 1).ok_or("--scenario requires crw|ulof|both")?;
                opts.scenario = match v.to_ascii_lowercase().as_str() {
                    "crw" => Transient3dScenario::Crw,
                    "ulof" => Transient3dScenario::Ulof,
                    "both" => Transient3dScenario::Both,
                    _ => {
                        return Err(format!(
                            "unknown --scenario '{v}' (expected crw|ulof|both)"
                        ));
                    }
                };
                i += 2;
            }
            "--t-end" => {
                let v = args.get(i + 1).ok_or("--t-end requires seconds > 0")?;
                opts.t_end_s = v.parse().map_err(|_| format!("invalid --t-end '{v}'"))?;
                if !opts.t_end_s.is_finite() || opts.t_end_s <= 0.0 {
                    return Err("--t-end must be > 0".to_string());
                }
                tend_set = true;
                i += 2;
            }
            "--pin-shells" => {
                let v = args.get(i + 1).ok_or("--pin-shells requires NF,NC")?;
                opts.pin_shells = parse_pin_shells(v)?;
                shells_set = true;
                i += 2;
            }
            "--backend" => {
                let v = args.get(i + 1).ok_or("--backend requires cpu|gpu")?;
                opts.use_gpu = parse_backend_flag(v)?;
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                opts.device = parse_device_flag(v)?;
                i += 2;
            }
            "--ptx-cache" => {
                let v = args.get(i + 1).ok_or("--ptx-cache requires a path")?;
                opts.ptx_cache = PathBuf::from(v);
                i += 2;
            }
            "--fast" => {
                opts.fast = true;
                i += 1;
            }
            other => {
                return Err(format!("unknown transient-3d-bench flag '{other}'"));
            }
        }
    }
    if opts.fast {
        if !nz_set {
            opts.nz = 10;
        }
        if !tend_set {
            opts.t_end_s = 2.0;
        }
        if !shells_set {
            opts.pin_shells = (4, 2);
        }
    }
    Ok((out_dir, opts))
}

pub(crate) fn dispatch_transient_3d_bench(args: &[String]) -> ExitCode {
    let (out_dir, opts) = match parse_transient_3d_args(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("transient-3d-bench argument error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_transient_3d_bench(&out_dir, &opts) {
        Ok(s) => {
            let sc_str: Vec<String> = s
                .scenarios
                .iter()
                .map(|r| {
                    format!(
                        "{}: {:.2}s/{:.0}s ({:.2}xRT, steps={}, krylov={}, P={:.3}->{:.3}, Tna={:.0}K)",
                        r.scenario,
                        r.pcqm_wall_s,
                        r.t_end_s,
                        r.realtime_factor,
                        r.n_steps,
                        r.total_krylov_iters,
                        r.peak_power_rel,
                        r.final_power_rel,
                        r.peak_t_na_out_k
                    )
                })
                .collect();
            let pass = s.scenarios.iter().all(|r| r.pcqm_wall_s < r.t_end_s);
            println!(
                "transient-3d-bench {} [{} | {}G | {} cells | init={:.2}s k0={:.6}]: {} -> {}",
                gate_label(pass),
                s.library_id,
                s.n_groups,
                s.n_cells,
                s.init_wall_s,
                s.k0_hfp,
                sc_str.join(" | "),
                out_dir.display()
            );
            gate_exit_code(pass)
        }
        Err(e) => {
            eprintln!("transient-3d-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn deplete_3d_bench_fast_smoke_runs_coupled_cram16_150_nuclides() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_deplete_3d_smoke_{}_{}",
            std::process::id(),
            nanos
        ));
        let opts = Deplete3dOpts {
            nz: 5,
            n_steps: 2,
            total_efpd: 30.0,
            n_nuclides: 150,
            pin_shells: (3, 1),
            fast: true,
            ..Deplete3dOpts::default()
        };
        let sum = run_deplete_3d_bench(&dir, &opts).expect("deplete-3d-bench fast smoke");
        assert_eq!(sum.n_groups, 33);
        assert_eq!(sum.n_steps, 2);
        assert_eq!(sum.n_flux_solves, 5);
        assert_eq!(sum.n_nuclides, 150);
        assert!(
            sum.n_zones >= 500,
            "expected full SPX depleting zones, got {}",
            sum.n_zones
        );
        assert!(sum.k_boc > 0.8 && sum.k_boc < 1.3, "k_boc={}", sum.k_boc);
        assert!(sum.k_eoc > 0.8 && sum.k_eoc < 1.3, "k_eoc={}", sum.k_eoc);
        assert!(
            sum.br_eoc > 0.5 && sum.br_eoc < 2.0,
            "br_eoc={}",
            sum.br_eoc
        );
        assert!(
            sum.max_atom_bal_err < 1.0e-10,
            "atom conservation err={:.3e}",
            sum.max_atom_bal_err
        );
        assert!(dir.join("deplete_3d_history.csv").exists());
        assert!(dir.join("deplete_3d_summary.csv").exists());
        assert!(dir.join("deplete_3d_report.txt").exists());
        assert!(dir.join("flux_trajectory.atgtt").exists());
        assert!(dir.join("flux_trajectory_atg_manifest.csv").exists());
        assert!(dir.join("run_meta.csv").exists());
        fs::remove_dir_all(&dir).expect("cleanup deplete-3d smoke dir");
    }

    #[test]
    fn transient_3d_bench_fast_smoke_runs_crw_and_ulof() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_transient_3d_smoke_{}_{}",
            std::process::id(),
            nanos
        ));
        let opts = Transient3dOpts {
            nz: 5,
            scenario: Transient3dScenario::Both,
            t_end_s: 1.0,
            pin_shells: (3, 1),
            fast: true,
            ..Transient3dOpts::default()
        };
        let sum =
            run_transient_3d_bench(&dir, &opts).expect("transient-3d-bench fast smoke");
        assert_eq!(sum.n_groups, 33);
        assert_eq!(sum.scenarios.len(), 2);
        let crw = &sum.scenarios[0];
        let ulof = &sum.scenarios[1];
        assert_eq!(crw.scenario, "crw");
        assert_eq!(ulof.scenario, "ulof");
        assert!(
            crw.peak_power_rel > 1.01,
            "CRW should insert positive reactivity and raise power: peak={}",
            crw.peak_power_rel
        );
        assert!(
            ulof.final_power_rel > 0.2 && ulof.final_power_rel < 1.2,
            "ULOF 1s power should remain physically bounded: final={}",
            ulof.final_power_rel
        );
        assert!(
            ulof.peak_t_na_out_k > 800.0,
            "ULOF should heat sodium outlet: peak={}",
            ulof.peak_t_na_out_k
        );
        assert!(dir.join("transient_3d_crw_history.csv").exists());
        assert!(dir.join("transient_3d_ulof_history.csv").exists());
        assert!(dir.join("transient_3d_summary.csv").exists());
        assert!(dir.join("transient_3d_report.txt").exists());
        assert!(dir.join("run_meta.csv").exists());
        fs::remove_dir_all(&dir).expect("cleanup transient-3d smoke dir");
    }

    #[test]
    fn deplete_and_transient_3d_parse_backend_flags() {
        let s = |xs: &[&str]| xs.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        let (_, d) = parse_deplete_3d_args(&s(&[
            "atome-cli",
            "deplete-3d-bench",
            "/tmp/d",
            "--backend",
            "gpu",
            "--device",
            "1",
            "--ptx-cache",
            "/tmp/ptx",
        ]))
        .expect("parse deplete gpu");
        assert!(d.use_gpu);
        assert_eq!(d.device, 1);
        assert_eq!(d.ptx_cache, PathBuf::from("/tmp/ptx"));

        let (_, t) = parse_transient_3d_args(&s(&[
            "atome-cli",
            "transient-3d-bench",
            "/tmp/t",
            "--backend",
            "gpu",
            "--device",
            "2",
            "--ptx-cache",
            "/tmp/ptx2",
        ]))
        .expect("parse transient gpu");
        assert!(t.use_gpu);
        assert_eq!(t.device, 2);
        assert_eq!(t.ptx_cache, PathBuf::from("/tmp/ptx2"));

        assert!(
            parse_deplete_3d_args(&s(&[
                "atome-cli",
                "deplete-3d-bench",
                "/tmp/d",
                "--backend",
                "tpu",
            ]))
            .is_err()
        );
    }
}
