//! M10 Feat 1 accuracy pass (`accuracy-pass`): Atome's Trigonal-Z NEM against `OpenMC` CE on the
//! Superphénix `hom` decks, with the k error split into a cross-section (data) part and a
//! solver part.
//!
//! One `OpenMC` CE run per preset (decks from `emit-openmc-core --mode hom`, which tally every
//! material's 33-group reaction rates, `P0`-`P3` nu-scatter matrix and fission spectrum) gives:
//!
//! - `k_openmc`: the continuous-energy reference;
//! - `k_bundle`: Atome with the bundle's 33-group cross sections (the production chain);
//! - `k_ce`: Atome with the same 33-group cross sections condensed from `OpenMC`'s own CE flux in
//!   each region.
//!
//! `rho(k_bundle) - rho(k_ce)` is the data error (multigroup library, self-shielding, condensation
//! weighting); `rho(k_ce) - rho(k_openmc)` is the solver error (`SP3` angular approximation, nodal
//! spatial error, region-averaged spectra, transport correction). Two exact telescoping sequences
//! of eigen solves attribute the data error to reaction classes and to regions.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreMap, CsrMatrixF64, FluxVec, Kelvin, MacroXsField, NuclearDataBundle, Pascal,
    SpxCorePreset,
};
use atome_io::{OpenMcCoreStatepoint, OpenMcTally, load_openmc_core_statepoint, load_openmc_tally};
use atome_kernel::cast::{u32_to_usize, usize_to_f64, usize_to_u32};
use atome_kernel::hexgeom::prism_cell_index;
use atome_kernel::hexsym::hex_rotate120;
use atome_mesh::{
    AxialCoord, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
    SpxRegionIndices, build_superphenix_axial_z_edges,
};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern, MultiGroupOperator, NodalEigenSolution,
    PrecondKind, SnAnisoScatter, SnConfig, SnPrismSolver, SnQuadrature, SnScatterOrder,
    TransportMode, TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver,
};
use atome_th::{CoolantEos, SodiumFinkLeibowitz};

use crate::m10_cpu_drivers::M10Tol;
use crate::openmc_core::{
    ACC_SH_AXIAL, ACC_SH_BINS, ACC_TALLY_CHI, ACC_TALLY_CURRENT, ACC_TALLY_NUSCATTER,
    ACC_TALLY_RATES, HOM_MATERIAL_REGIONS, parse_presets_arg,
};
use crate::sfr_bench::{
    SpxSolveCtx, build_builtin_spx_v15_bundle, build_spx_hex_z_mesh,
    density_for_spx_region_in_bundle, load_spx_core_map_for_preset, pack_spx_macro_xs_opts,
    resolve_spx_region_indices, spx_regions_3d,
};
use crate::sfr_bench_ce::{
    compare_mox_sa_powers, resolve_preset_statepoint, write_power_comparison_outputs,
};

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
const KAPPA_FALLBACK_J: f64 = 3.204e-11;
/// Number of `P_l` moments in [`ACC_TALLY_NUSCATTER`] (`legendre` order 3).
const N_LEGENDRE: usize = 4;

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

/// Which `l >= 1` scattering moments the `S_N` CE run keeps (diagnostic decomposition).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnisoPart {
    /// Full `P_N` matrices.
    All,
    /// Within-group (`g -> g`) moments only.
    Diag,
    /// Cross-group (`g -> g'`, `g' != g`) moments only.
    OffDiag,
}

/// Total cross section `Sigma_t1` seen by the `l >= 1` flux moments in the CE-data solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SigT1Mode {
    /// Flux-weighted: `Sigma_t1 = Sigma_t0` (only the out-scatter `P1` transport correction).
    Flux,
    /// Current-weighted `Sigma_t1` from [`ACC_TALLY_CURRENT`], applied as an extended transport
    /// correction (`S_N` and `NEM` `SP3` use `Sigma_t1` in every `l >= 1` moment).
    Current,
    /// Current-weighted `Sigma_t1` in the `l = 1` moment only (consistent `P1`): `S_N` gets
    /// `Sigma_t0 - Sigma_t1` added to its within-group `P1` table, `NEM` only `Sigma_tr` / `D0`;
    /// the `l >= 2` moments keep `Sigma_t0`.
    CurrentL1,
    /// Current-weighted `Sigma_t1` with `s1_out` also scaled by `q = Sigma_t1 / Sigma_t0`
    /// (`Sigma_tr = Sigma_t1 - q * s1_out`), isolating the flux-weighted `s1_out` bias.
    CurrentS1,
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
    pub tol: M10Tol,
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
    /// `S_N` solve, exactly as `scripts/openmc_mg_reference.py` must for `OpenMC` MG sampling
    /// (diagnostic: puts Atome `S_N` on the same angular data as the MG Monte Carlo reference).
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
}

impl Default for AccuracyPassOpts {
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
            tol: M10Tol::Precision,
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
        }
    }
}

/// `OpenMC` CE-condensed 33-group cross sections of one Atome region (Atome group order:
/// group 0 = highest energy).
#[derive(Clone, Debug)]
pub(crate) struct RegionCeXs {
    /// Tallied flux per group (per source particle, summed over the region's materials).
    pub flux: Vec<f64>,
    /// Relative 1-sigma uncertainty of the tallied flux per group.
    pub flux_rel_std: Vec<f64>,
    pub sig_t: Vec<f64>,
    pub sig_a: Vec<f64>,
    pub sig_f: Vec<f64>,
    pub nu_sig_f: Vec<f64>,
    pub inv_vel: Vec<f64>,
    /// `P0` nu-scatter matrix, dense `[dst * ng + src]`.
    pub s0: Vec<f64>,
    /// Full `P1` scatter matrix, dense `[dst * ng + src]`.
    pub s1: Vec<f64>,
    /// Full `P2` scatter matrix, dense `[dst * ng + src]`.
    pub s2: Vec<f64>,
    /// Full `P3` scatter matrix, dense `[dst * ng + src]`.
    pub s3: Vec<f64>,
    /// `P1` out-scatter per source group (transport correction).
    pub s1_out: Vec<f64>,
    /// `P2` within-group scatter.
    pub s2_diag: Vec<f64>,
    /// `P3` within-group scatter.
    pub s3_diag: Vec<f64>,
    /// Fission emission spectrum, normalized to 1 (all zero without fission).
    pub chi: Vec<f64>,
    /// Raw integrated Tally 5 flux over all groups (per source particle).
    pub tot_flux: f64,
    /// Raw integrated Tally 5 absorption rate over all groups (per source particle).
    pub tot_abs: f64,
    /// Raw integrated Tally 5 nu-fission production over all groups (per source particle).
    pub tot_nufiss: f64,
    /// Raw integrated `(n,2n) + 2*(n,3n)` net production (`sum s0 - (sig_t - sig_a)*flux`).
    pub tot_net_mult: f64,
}

/// Region index of an Atome region name in `lut`.
fn lut_index_by_name(lut: SpxRegionIndices, name: &str) -> Option<usize> {
    Some(match name {
        "ic_mox" => lut.ic_mox,
        "oc_mox" => lut.oc_mox,
        "rad_blanket" => lut.rad_blanket,
        "ax_blanket" => lut.ax_blanket,
        "scp_abs" => lut.scp_abs,
        "scp_foll" => lut.scp_foll,
        "sac_abs" => lut.sac_abs,
        "dimep_dil" => lut.dimep_dil,
        "neutron_guide" => lut.neutron_guide,
        "steel_refl" => lut.steel_refl,
        "na_plenum" => lut.na_plenum,
        _ => return None,
    })
}

/// Accumulated rates of one region before division by the flux.
#[derive(Clone)]
struct RegionRates {
    flux: Vec<f64>,
    flux_var: Vec<f64>,
    total: Vec<f64>,
    absorption: Vec<f64>,
    fission: Vec<f64>,
    nu_fission: Vec<f64>,
    inv_vel: Vec<f64>,
    s: Vec<f64>,
    chi: Vec<f64>,
}

impl RegionRates {
    fn new(ng: usize) -> Self {
        Self {
            flux: vec![0.0; ng],
            flux_var: vec![0.0; ng],
            total: vec![0.0; ng],
            absorption: vec![0.0; ng],
            fission: vec![0.0; ng],
            nu_fission: vec![0.0; ng],
            inv_vel: vec![0.0; ng],
            s: vec![0.0; ng * ng * N_LEGENDRE],
            chi: vec![0.0; ng],
        }
    }
}

/// Condenses the accuracy-pass tallies of a `hom` statepoint into per-region 33-group cross
/// sections keyed by Atome region index. Materials that map to the same region (`dimep_dil` and
/// `neutron_guide` share one) are combined by summing their reaction rates and fluxes.
///
/// # Errors
/// Returns `Err` if a tally is missing or its bin count does not match 11 materials x `ng`.
#[allow(
    clippy::too_many_lines,
    reason = "condenses Tally 5/6/7 rates, full P1 scatter matrix, and integrated region balance"
)]
pub(crate) fn condense_region_xs(
    rates: &OpenMcTally,
    nuscatter: &OpenMcTally,
    chi: &OpenMcTally,
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<BTreeMap<usize, RegionCeXs>, String> {
    let n_mat = HOM_MATERIAL_REGIONS.len();
    if rates.n_bins != n_mat * ng || rates.n_scores != 6 {
        return Err(format!(
            "tally {ACC_TALLY_RATES}: {} bins x {} scores, expected {} x 6 (hom deck, {ng} groups)",
            rates.n_bins,
            rates.n_scores,
            n_mat * ng
        ));
    }
    if nuscatter.n_bins != n_mat * ng * ng * N_LEGENDRE || nuscatter.n_scores != 1 {
        return Err(format!(
            "tally {ACC_TALLY_NUSCATTER}: {} bins, expected {}",
            nuscatter.n_bins,
            n_mat * ng * ng * N_LEGENDRE
        ));
    }
    if chi.n_bins != n_mat * ng || chi.n_scores != 1 {
        return Err(format!(
            "tally {ACC_TALLY_CHI}: {} bins, expected {}",
            chi.n_bins,
            n_mat * ng
        ));
    }
    // OpenMC energy bins ascend; Atome group 0 is the highest energy.
    let grp = |e: usize| ng - 1 - e;
    let mut acc: BTreeMap<usize, RegionRates> = BTreeMap::new();
    for (m, name) in HOM_MATERIAL_REGIONS.iter().enumerate() {
        let r = lut_index_by_name(lut, name)
            .ok_or_else(|| format!("no Atome region for material '{name}'"))?;
        let a = acc.entry(r).or_insert_with(|| RegionRates::new(ng));
        for e in 0..ng {
            let g = grp(e);
            let b = m * ng + e;
            a.flux[g] += rates.mean(b, 0);
            a.flux_var[g] += rates.std(b, 0).powi(2);
            a.total[g] += rates.mean(b, 1);
            a.absorption[g] += rates.mean(b, 2);
            a.fission[g] += rates.mean(b, 3);
            a.nu_fission[g] += rates.mean(b, 4);
            a.inv_vel[g] += rates.mean(b, 5);
            a.chi[g] += chi.mean(m * ng + e, 0);
            for eo in 0..ng {
                let go = grp(eo);
                for l in 0..N_LEGENDRE {
                    let bin = ((m * ng + e) * ng + eo) * N_LEGENDRE + l;
                    a.s[(l * ng + go) * ng + g] += nuscatter.mean(bin, 0);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (r, a) in acc {
        let f_total: f64 = a.flux.iter().sum();
        if f_total <= 0.0 || !a.flux.iter().all(|f| f.is_finite()) {
            // Region absent from this preset: keep the bundle data.
            continue;
        }
        let per_flux = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&a.flux)
                .map(|(x, f)| if *f > 0.0 { x / f } else { 0.0 })
                .collect()
        };
        let mut s0 = vec![0.0; ng * ng];
        let mut s1 = vec![0.0; ng * ng];
        let mut s2 = vec![0.0; ng * ng];
        let mut s3 = vec![0.0; ng * ng];
        let mut s1_out = vec![0.0; ng];
        let mut s2_diag = vec![0.0; ng];
        let mut s3_diag = vec![0.0; ng];
        let sig_t = per_flux(&a.total);
        let sig_a = per_flux(&a.absorption);
        for src in 0..ng {
            let f = a.flux[src];
            if f <= 0.0 {
                continue;
            }
            for dst in 0..ng {
                s0[dst * ng + src] = a.s[dst * ng + src] / f;
                let v1 = a.s[(ng + dst) * ng + src] / f;
                s1[dst * ng + src] = v1;
                s1_out[src] += v1;
                s2[dst * ng + src] = a.s[(2 * ng + dst) * ng + src] / f;
                s3[dst * ng + src] = a.s[(3 * ng + dst) * ng + src] / f;
            }
            // Below the `(n,2n)` threshold (`src >= 3`, `E_upper <= 3.6788 MeV`), remove
            // analog `nu-scatter` vs track-length `(total - absorption)` MC noise.
            let st = sig_t[src];
            if src >= 3 && st > 0.0 {
                let target_col_sum = (st - sig_a[src]).max(0.0);
                let mut off_diag = 0.0_f64;
                for dst in 0..ng {
                    if dst != src {
                        off_diag += s0[dst * ng + src];
                    }
                }
                s0[src * ng + src] = (target_col_sum - off_diag).max(0.0);
            }
            // Analog `nu-scatter` vs track-length `total` can fluctuate past `sig_t` in
            // statistically empty thermal bins of a fast reactor; keep `sig_r = sig_t - s0[g,g] > 0`.
            if st > 0.0 && s0[src * ng + src] >= st * (1.0 - 1.0e-6) {
                let min_rem = sig_a[src].clamp(1.0e-6 * st, 0.5 * st);
                s0[src * ng + src] = (st - min_rem).max(0.0);
            }
            s2_diag[src] = s2[src * ng + src];
            s3_diag[src] = s3[src * ng + src];
        }
        let tot_flux = f_total;
        let tot_abs: f64 = a.absorption.iter().sum();
        let tot_nufiss: f64 = a.nu_fission.iter().sum();
        let tot_total: f64 = a.total.iter().sum();
        let tot_s0: f64 = (0..ng)
            .map(|src| {
                let col_sum: f64 = (0..ng).map(|dst| s0[dst * ng + src]).sum();
                col_sum * a.flux[src]
            })
            .sum();
        let tot_net_mult = tot_s0 - (tot_total - tot_abs);
        let chi_sum: f64 = a.chi.iter().sum();
        let chi_n = if chi_sum > 0.0 {
            a.chi.iter().map(|c| c / chi_sum).collect()
        } else {
            vec![0.0; ng]
        };
        out.insert(
            r,
            RegionCeXs {
                flux_rel_std: a
                    .flux_var
                    .iter()
                    .zip(&a.flux)
                    .map(|(v, f)| {
                        if *f > 0.0 {
                            v.sqrt() / f
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect(),
                sig_t,
                sig_a,
                sig_f: per_flux(&a.fission),
                nu_sig_f: per_flux(&a.nu_fission),
                inv_vel: per_flux(&a.inv_vel),
                flux: a.flux,
                s0,
                s1,
                s2,
                s3,
                s1_out,
                s2_diag,
                s3_diag,
                chi: chi_n,
                tot_flux,
                tot_abs,
                tot_nufiss,
                tot_net_mult,
            },
        );
    }
    Ok(out)
}

/// Which parts of the cross sections [`substitute_ce_xs`] replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent cross-section class switches composed by the telescoping attribution"
)]
pub(crate) struct XsClasses {
    /// `nu Sigma_f`, `chi`, `kappa Sigma_f`.
    pub fission: bool,
    /// `P0` scattering matrix.
    pub scatter: bool,
    /// `Sigma_t`, `Sigma_a`, `1/v`.
    pub total: bool,
    /// Transport terms of `SP3`: `Sigma_tr`, `Sigma_t2`, `D0`, `D2`.
    pub transport: bool,
}

impl XsClasses {
    pub(crate) const NONE: Self = Self {
        fission: false,
        scatter: false,
        total: false,
        transport: false,
    };
    pub(crate) const ALL: Self = Self {
        fission: true,
        scatter: true,
        total: true,
        transport: true,
    };
}

fn dense_to_csr(dense: &[f64], ng: usize) -> Result<CsrMatrixF64, String> {
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row in 0..ng {
        for col in 0..ng {
            let v = dense[row * ng + col];
            if v != 0.0 || row == col {
                indices.push(usize_to_u32(col).map_err(|e| format!("csr col: {e:?}"))?);
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).map_err(|e| format!("csr ptr: {e:?}"))?);
    }
    let n = usize_to_u32(ng).map_err(|e| format!("csr n: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: n,
        n_cols: n,
        indptr,
        indices,
        values,
    })
}

/// Maximum relative 1-sigma flux uncertainty for substituting a group's `OpenMC` CE-condensed XS.
/// Groups below ~4 eV in a fast reactor carry `< 1e-6` of the flux and can have 0 or 1 MC hits;
/// keeping the bundle's clean XS in those empty tail groups avoids noisy negative removal / huge `D0`.
const MAX_CE_FLUX_REL_STD: f64 = 0.25;

/// Whether group `g` of `rx` is sampled well enough to replace the bundle's cross sections.
fn ce_group_ok(rx: &RegionCeXs, g: usize) -> bool {
    rx.flux[g] > 0.0 && rx.flux_rel_std[g].is_finite() && rx.flux_rel_std[g] <= MAX_CE_FLUX_REL_STD
}

/// The bundle's `P0` matrix `orig` with every well-sampled source column replaced by `rx`'s, and
/// the self-scatter diagonal capped so the removal `sig_t - s0[g,g]` stays positive against the
/// cell's current `sig_t` / `sig_a` (statistically empty thermal tail groups stay well-conditioned).
fn merged_scatter_csr(
    orig: &CsrMatrixF64,
    rx: &RegionCeXs,
    sig_t: &[f64],
    sig_a: &[f64],
    ng: usize,
) -> Result<CsrMatrixF64, String> {
    let mut s0 = vec![0.0; ng * ng];
    for row in 0..ng {
        let (start, end) = (
            u32_to_usize(orig.indptr[row]),
            u32_to_usize(orig.indptr[row + 1]),
        );
        for k in start..end {
            s0[row * ng + u32_to_usize(orig.indices[k])] = orig.values[k];
        }
    }
    for src in (0..ng).filter(|&src| ce_group_ok(rx, src)) {
        for dst in 0..ng {
            s0[dst * ng + src] = rx.s0[dst * ng + src];
        }
    }
    for g in 0..ng {
        let st = sig_t[g];
        if st > 0.0 && s0[g * ng + g] >= st * (1.0 - 1.0e-6) {
            let min_rem = sig_a[g].clamp(1.0e-6 * st, 0.5 * st);
            s0[g * ng + g] = (st - min_rem).max(0.0);
        }
    }
    dense_to_csr(&s0, ng)
}

/// Copy of `xs` with the `classes` parts replaced by the CE-condensed data of each cell's region
/// in `ce` and only for regions in `regions` (`None` = every region present in `ce`).
///
/// # Errors
/// Returns `Err` on a length mismatch or CSR index overflow.
pub(crate) fn substitute_ce_xs(
    xs: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    classes: XsClasses,
    regions: Option<&[usize]>,
) -> Result<MacroXsField, String> {
    let (nc, ng) = (xs.n_cells, xs.n_groups);
    if cell_regions.len() != nc {
        return Err(format!(
            "cell_regions has {} entries for {nc} cells",
            cell_regions.len()
        ));
    }
    let mut out = xs.clone();
    let mut csr_cache: BTreeMap<usize, CsrMatrixF64> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        if regions.is_some_and(|rs| !rs.contains(&r)) {
            continue;
        }
        let Some(rx) = ce.get(&r) else { continue };
        let base = c * ng;
        let group_ok = |g: usize| ce_group_ok(rx, g);
        if classes.fission {
            for g in 0..ng {
                if !group_ok(g) {
                    continue;
                }
                let old = xs.nu_sig_f[base + g];
                let new = rx.nu_sig_f[g];
                let (kp, kd) = if old > 0.0 {
                    let ratio = new / old;
                    (
                        xs.kappa_prompt_sig_f[base + g] * ratio,
                        xs.kappa_decay_sig_f[base + g] * ratio,
                    )
                } else {
                    (KAPPA_FALLBACK_J * rx.sig_f[g], 0.0)
                };
                out.nu_sig_f[base + g] = new;
                out.kappa_prompt_sig_f[base + g] = kp;
                out.kappa_decay_sig_f[base + g] = kd;
            }
            if rx.chi.iter().any(|&v| v > 0.0) {
                out.chi[base..base + ng].copy_from_slice(&rx.chi);
            }
        }
        if classes.total {
            for g in 0..ng {
                if !group_ok(g) {
                    continue;
                }
                out.sig_t[base + g] = rx.sig_t[g];
                out.sig_a[base + g] = rx.sig_a[g];
                out.inv_vel[base + g] = rx.inv_vel[g];
            }
        }
        if classes.scatter {
            if let std::collections::btree_map::Entry::Vacant(v) = csr_cache.entry(r) {
                // Start from the bundle's clean P0 matrix and overwrite only well-sampled source
                // columns so statistically empty thermal tail groups stay well-conditioned.
                v.insert(merged_scatter_csr(
                    &xs.sig_s0_cells[c],
                    rx,
                    &out.sig_t[base..base + ng],
                    &out.sig_a[base..base + ng],
                    ng,
                )?);
            }
            if let Some(m) = csr_cache.get(&r) {
                out.sig_s0_cells[c] = m.clone();
            }
        }
        if classes.transport {
            for g in 0..ng {
                if !group_ok(g) {
                    continue;
                }
                let st = rx.sig_t[g];
                if st <= 0.0 {
                    continue;
                }
                let min_tr = 0.05 * st;
                let pos_or = |v: f64| if v >= min_tr { v } else { st };
                let tr = pos_or(st - rx.s1_out[g]);
                let t2 = pos_or(st - rx.s2_diag[g]);
                let t3 = pos_or(st - rx.s3_diag[g]);
                out.sig_tr[base + g] = tr;
                out.sig_t2[base + g] = t2;
                out.d0[base + g] = 1.0 / (3.0 * tr);
                out.d2[base + g] = 9.0 / (35.0 * t3);
            }
        }
    }
    Ok(out)
}

/// Reactivity difference `rho(k_to) - rho(k_from)` `[pcm]`.
fn drho_pcm(k_from: f64, k_to: f64) -> f64 {
    (1.0 / k_from - 1.0 / k_to) * 1.0e5
}

struct NemRun {
    keff: f64,
    flux: FluxVec,
    sa_power: Vec<f64>,
    updates: usize,
    secs: f64,
}

/// Nodal `D_hat` update cap of the accuracy-pass NEM solves (the solver default is 80).
const ACC_MAX_NODAL_ITERS: usize = 240;

fn solve_nem_mode(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    mode: TransportMode,
    tier: M10Tol,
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
                    p += (xs.kappa_prompt_sig_f[c * ng + g] + xs.kappa_decay_sig_f[c * ng + g])
                        * phi;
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

fn solve_nem(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    tier: M10Tol,
    n_hex: usize,
    guess: Option<(&FluxVec, f64)>,
) -> Result<NemRun, String> {
    Ok(solve_nem_mode(mesh, xs, TransportMode::TransportSp3, tier, n_hex, guess)?.0)
}

fn csr_to_dense(m: &CsrMatrixF64, ng: usize) -> Vec<f64> {
    let mut dense = vec![0.0_f64; ng * ng];
    for row in 0..ng.min(usize::try_from(m.n_rows).unwrap_or(ng)) {
        let s = usize::try_from(m.indptr[row]).unwrap_or(0);
        let e = usize::try_from(m.indptr[row + 1]).unwrap_or(0);
        for (&col, &val) in m.indices[s..e].iter().zip(&m.values[s..e]) {
            let cu = usize::try_from(col).unwrap_or(ng);
            if cu < ng {
                dense[row * ng + cu] = val;
            }
        }
    }
    dense
}

fn build_bundle_aniso_scatter(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    cell_regions: &[usize],
    xs_bundle: &MacroXsField,
    t_na_k: f64,
    l_max: usize,
) -> Result<SnAnisoScatter, String> {
    let ng = bundle.manifest().num_groups;
    let zais = &bundle.manifest().nuclide_zais;
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let n_na_pure = SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
        .map_err(|e| format!("Na atom density: {e:?}"))?;

    let mut reg_map: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        if reg_map.contains_key(&r) {
            continue;
        }
        let s0 = csr_to_dense(&xs_bundle.sig_s0_cells[c], ng);
        let mut tables = vec![s0];
        for l in 1..=l_max {
            let mut acc = vec![0.0_f64; ng * ng];
            for nuc in bundle.nuclides_for_region(r) {
                if l >= nuc.scatter_l.len() {
                    continue;
                }
                let nk = density_for_spx_region_in_bundle(r, lut, nuc.zai, zais, n_na_pure, 1.0);
                if nk <= 0.0 {
                    continue;
                }
                let sl = &nuc.scatter_l[l];
                for dst in 0..ng.min(usize::try_from(sl.n_rows).unwrap_or(ng)) {
                    let s = usize::try_from(sl.indptr[dst]).unwrap_or(0);
                    let e = usize::try_from(sl.indptr[dst + 1]).unwrap_or(0);
                    for (&src_u, &v) in sl.indices[s..e].iter().zip(&sl.values[s..e]) {
                        let src = usize::try_from(src_u).unwrap_or(ng);
                        if src < ng {
                            acc[dst * ng + src] += nk * v;
                        }
                    }
                }
            }
            tables.push(acc);
        }
        reg_map.insert(r, tables);
    }
    SnAnisoScatter::from_region_tables(cell_regions, &reg_map, ng, l_max)
        .map_err(|e| format!("bundle SnAnisoScatter: {e:?}"))
}

/// Minimum `|J_tot| / sigma(J_tot)` of a bin's energy-integrated current for the bin to enter
/// `Sigma_t1` (its sign, the bin's weight, is then certain).
const SIG_T1_MIN_J_SIGMAS: f64 = 3.0;
/// Minimum coherence `sum s J / sum |J|` of a group for its `Sigma_t1` to be used (below it the
/// group's current is noise-dominated or not aligned with the total current).
const SIG_T1_MIN_COHERENCE: f64 = 0.5;
/// Accepted `Sigma_t1 / Sigma_t0` range; outside it the group keeps `Sigma_t0` (tally noise).
const SIG_T1_RATIO_RANGE: (f64, f64) = (0.5, 1.5);

/// Current-weighted `Sigma_t1` of one Atome region (Atome group order).
#[derive(Clone, Debug)]
pub(crate) struct RegionSigT1 {
    /// `sum_b s_b T_1m,b / sum_b s_b J_1m,b` `[1/cm]`, `s_b` the sign of bin `b`'s energy-integrated
    /// current (`NaN` where `sum s J <= 0`).
    pub sig_t1: Vec<f64>,
    /// `Y00` total / flux over the same mesh: equals the flux-weighted `Sigma_t` of tally 5
    /// (self-check of the bin layout).
    pub sig_t0: Vec<f64>,
    /// Coherence `sum_b s_b J_1m,b / sum_b |J_1m,b|` (1 = every bin's group current along `s_b`).
    pub coherence: Vec<f64>,
    /// `sig_t1` from the axial component ([`ACC_SH_AXIAL`]) alone. Diagnostic only; the transport
    /// data use [`Self::sig_t1`].
    pub sig_t1_axial: Vec<f64>,
    /// `sig_t1` from the two radial components alone (diagnostic).
    pub sig_t1_radial: Vec<f64>,
    /// Radial part of `sum s J`: `sum_radial s J / sum_all s J` (diagnostic; can leave `[0, 1]`
    /// where a radial group current runs against its bin's energy-integrated current).
    pub radial_share: Vec<f64>,
}

impl RegionSigT1 {
    /// `Sigma_t1 / Sigma_t0` of group `g` when its current is resolved (coherence at least
    /// [`SIG_T1_MIN_COHERENCE`]) and the ratio is inside [`SIG_T1_RATIO_RANGE`]. Callers scale the
    /// cell's own `Sigma_t` by it, so a group that kept bundle data stays self-consistent.
    fn usable(&self, g: usize) -> Option<f64> {
        let (t1, t0, coh) = (self.sig_t1[g], self.sig_t0[g], self.coherence[g]);
        let q = t1 / t0;
        let ok = t1.is_finite()
            && t0 > 0.0
            && coh >= SIG_T1_MIN_COHERENCE
            && (SIG_T1_RATIO_RANGE.0..=SIG_T1_RATIO_RANGE.1).contains(&q);
        ok.then_some(q)
    }
}

/// Current-weighted `Sigma_t1` per Atome region from [`ACC_TALLY_CURRENT`] (material x
/// cylindrical mesh x energy x `Y_lm`, `l <= 1`, scores `flux total`, track-length). Each mesh bin
/// and `l = 1` component gives `J = int psi Y_1m` and `T = int Sigma_t psi Y_1m` per group. The bin's
/// weight is the sign `s` of its energy-integrated current `J_tot` (bins with `|J_tot| <= 3 sigma`,
/// current nulls, are skipped), fixed before any per-group value is looked at, so
/// `Sigma_t1 = sum s T / sum s J` is a ratio of linear sums: no `J^2` noise bias and no selection
/// on noisy per-group bins (in multigroup data `T = Sigma_t J` track by track and the ratio is
/// exactly `Sigma_t`). Materials sharing a region are merged.
///
/// # Errors
/// Returns `Err` if the tally does not have 11 materials x mesh x `ng` x 4 bins and 2 scores.
pub(crate) fn current_weighted_sig_t1(
    cur: &OpenMcTally,
    ng: usize,
    lut: SpxRegionIndices,
) -> Result<BTreeMap<usize, RegionSigT1>, String> {
    let n_mat = HOM_MATERIAL_REGIONS.len();
    let per_mesh_bin = n_mat * ng * ACC_SH_BINS;
    if cur.n_scores != 2 || cur.n_bins == 0 || !cur.n_bins.is_multiple_of(per_mesh_bin) {
        return Err(format!(
            "tally {ACC_TALLY_CURRENT}: {} bins x {} scores, expected a multiple of {per_mesh_bin} x 2 \
             ({n_mat} materials x mesh x {ng} groups x {ACC_SH_BINS} Y_lm; scores flux total)",
            cur.n_bins, cur.n_scores
        ));
    }
    let n_mesh = cur.n_bins / per_mesh_bin;
    let bin = |m: usize, cell: usize, e: usize, sh: usize| {
        ((m * n_mesh + cell) * ng + e) * ACC_SH_BINS + sh
    };
    // [region] -> (sum s T, sum s J, sum |J|, Y00 total, Y00 flux, axial sum s T, axial sum s J)
    // per Atome group.
    let mut acc: BTreeMap<usize, [Vec<f64>; 7]> = BTreeMap::new();
    for (m, name) in HOM_MATERIAL_REGIONS.iter().enumerate() {
        let r = lut_index_by_name(lut, name)
            .ok_or_else(|| format!("no Atome region for material '{name}'"))?;
        let a = acc
            .entry(r)
            .or_insert_with(|| std::array::from_fn(|_| vec![0.0; ng]));
        for cell in 0..n_mesh {
            for e in 0..ng {
                a[4][ng - 1 - e] += cur.mean(bin(m, cell, e, 0), 0);
                a[3][ng - 1 - e] += cur.mean(bin(m, cell, e, 0), 1);
            }
            for sh in 1..ACC_SH_BINS {
                let j_tot: f64 = (0..ng).map(|e| cur.mean(bin(m, cell, e, sh), 0)).sum();
                let var_tot: f64 = (0..ng)
                    .map(|e| cur.std(bin(m, cell, e, sh), 0).powi(2))
                    .sum();
                if j_tot == 0.0 || j_tot.abs() <= SIG_T1_MIN_J_SIGMAS * var_tot.sqrt() {
                    continue;
                }
                let s = j_tot.signum();
                for e in 0..ng {
                    let (g, b) = (ng - 1 - e, bin(m, cell, e, sh));
                    let (j, t) = (cur.mean(b, 0), cur.mean(b, 1));
                    a[0][g] += s * t;
                    a[1][g] += s * j;
                    a[2][g] += j.abs();
                    if sh == ACC_SH_AXIAL {
                        a[5][g] += s * t;
                        a[6][g] += s * j;
                    }
                }
            }
        }
    }
    let ratio = |num: f64, den: f64| if den > 0.0 { num / den } else { f64::NAN };
    Ok(acc
        .into_iter()
        .map(|(r, [st, sj, jall, t00, f00, st_ax, sj_ax])| {
            let v = RegionSigT1 {
                sig_t1: (0..ng).map(|g| ratio(st[g], sj[g])).collect(),
                sig_t0: (0..ng).map(|g| ratio(t00[g], f00[g])).collect(),
                coherence: (0..ng)
                    .map(|g| if jall[g] > 0.0 { sj[g] / jall[g] } else { 0.0 })
                    .collect(),
                sig_t1_axial: (0..ng).map(|g| ratio(st_ax[g], sj_ax[g])).collect(),
                sig_t1_radial: (0..ng)
                    .map(|g| ratio(st[g] - st_ax[g], sj[g] - sj_ax[g]))
                    .collect(),
                radial_share: (0..ng)
                    .map(|g| {
                        if sj[g] > 0.0 {
                            (sj[g] - sj_ax[g]) / sj[g]
                        } else {
                            f64::NAN
                        }
                    })
                    .collect(),
            };
            (r, v)
        })
        .collect())
}

/// Copy of `xs` (CE-substituted) with the current-weighted `Sigma_t1` in the transport data of
/// every cell of a CE region: `Sigma_tr = Sigma_t1 - s1_out`, `Sigma_t2 = Sigma_t1 - s2_gg`,
/// `D2 = 9 / (35 (Sigma_t1 - s3_gg))` (extended transport: `Sigma_t1` in every `l >= 1` moment;
/// same `5 %` floor as [`substitute_ce_xs`]). Used by `NEM` `SP3` and the `P0` `S_N` run.
/// `CurrentL1` keeps `Sigma_t0` in `Sigma_t2` / `D2` (consistent `P1`: only `Sigma_tr` / `D0`
/// change). `CurrentS1` also scales `s1_out` by `q = Sigma_t1 / Sigma_t0`.
fn apply_sig_t1_ce(
    xs: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    sig_t1: &BTreeMap<usize, RegionSigT1>,
    mode: SigT1Mode,
) -> MacroXsField {
    let ng = xs.n_groups;
    let l1_only = mode == SigT1Mode::CurrentL1;
    let scale_s1 = mode == SigT1Mode::CurrentS1;
    let mut out = xs.clone();
    for (c, r) in cell_regions.iter().enumerate() {
        let (Some(rx), Some(t1)) = (ce.get(r), sig_t1.get(r)) else {
            continue;
        };
        for g in 0..ng {
            let Some(q) = t1.usable(g).filter(|_| ce_group_ok(rx, g)) else {
                continue;
            };
            let st1 = xs.sig_t[c * ng + g] * q;
            let min_tr = 0.05 * st1;
            let pos_or = |v: f64| if v >= min_tr { v } else { st1 };
            let s1 = if scale_s1 {
                rx.s1_out[g] * q
            } else {
                rx.s1_out[g]
            };
            let tr = pos_or(st1 - s1);
            let i = c * ng + g;
            out.sig_tr[i] = tr;
            out.d0[i] = 1.0 / (3.0 * tr);
            if !l1_only {
                let t3 = pos_or(st1 - rx.s3_diag[g]);
                out.sig_t2[i] = pos_or(st1 - rx.s2_diag[g]);
                out.d2[i] = 9.0 / (35.0 * t3);
            }
        }
    }
    out
}

/// Per-region `Sigma_t1 / Sigma_t0` table of [`current_weighted_sig_t1`]: the `Y00` self-check
/// against tally 5's `Sigma_t`, the flux-weighted mean change and every group's ratio
/// (`--` = unresolved, keeps `Sigma_t0`).
fn format_sig_t1_report(
    lut: SpxRegionIndices,
    t1: &BTreeMap<usize, RegionSigT1>,
    ce: &BTreeMap<usize, RegionCeXs>,
) -> String {
    let mut s = String::from(
        "\n=== Sigma_t1 (current-weighted, tally 9) / Sigma_t0 (flux-weighted) per region ===\n",
    );
    for (r, t) in t1 {
        let Some(rx) = ce.get(r) else { continue };
        let ng = rx.sig_t.len();
        let mut worst_y00 = 0.0_f64;
        let (mut num, mut den, mut used) = (0.0, 0.0, 0_usize);
        let mut row = String::new();
        for g in 0..ng {
            if rx.sig_t[g] > 0.0 && t.sig_t0[g].is_finite() && ce_group_ok(rx, g) {
                worst_y00 = worst_y00.max((t.sig_t0[g] / rx.sig_t[g] - 1.0).abs());
            }
            match t.usable(g) {
                Some(q) => {
                    num += rx.flux[g] * (q - 1.0);
                    den += rx.flux[g];
                    used += 1;
                    let _ = write!(row, " {q:.3}");
                }
                None => row.push_str("    --"),
            }
        }
        let mean = if den > 0.0 { 100.0 * num / den } else { 0.0 };
        let _ = writeln!(
            s,
            "  {:14} Y00 vs tally-5 Sigma_t max |rel diff| {worst_y00:.1e} | {used}/{ng} groups | \
             flux-weighted (Sigma_t1/Sigma_t0 - 1) {mean:+.2} %\n    {row}",
            region_display_name(lut, *r)
        );
        let _ = write!(s, "{}", format_sig_t1_split(t, rx));
    }
    s
}

/// Axial / radial split of one region's [`RegionSigT1`] over its resolved groups: the flux-weighted
/// `Sigma_t1 / Sigma_t0 - 1` of each component alone, the flux-weighted radial share of `sum s J`,
/// and each group's axial and radial ratio (`--` = unresolved or no current of that component).
/// A component whose ratio moves between core loadings while the other stays put localizes a
/// loading-dependent current spectrum.
fn format_sig_t1_split(t: &RegionSigT1, rx: &RegionCeXs) -> String {
    let ng = rx.sig_t.len();
    let (mut ax, mut rad, mut share) = ([0.0_f64; 2], [0.0_f64; 2], [0.0_f64; 2]);
    let (mut ax_row, mut rad_row) = (String::new(), String::new());
    let add = |acc: &mut [f64; 2], row: &mut String, q: f64, w: f64| {
        if q.is_finite() {
            acc[0] += w * (q - 1.0);
            acc[1] += w;
            let _ = write!(row, " {q:.3}");
        } else {
            row.push_str("    --");
        }
    };
    for g in 0..ng {
        if t.usable(g).is_none() {
            ax_row.push_str("    --");
            rad_row.push_str("    --");
            continue;
        }
        let w = rx.flux[g];
        add(&mut ax, &mut ax_row, t.sig_t1_axial[g] / t.sig_t0[g], w);
        add(&mut rad, &mut rad_row, t.sig_t1_radial[g] / t.sig_t0[g], w);
        if t.radial_share[g].is_finite() {
            share[0] += w * t.radial_share[g];
            share[1] += w;
        }
    }
    let pct = |a: [f64; 2]| {
        if a[1] > 0.0 {
            100.0 * a[0] / a[1]
        } else {
            f64::NAN
        }
    };
    let frac = |a: [f64; 2]| if a[1] > 0.0 { a[0] / a[1] } else { f64::NAN };
    format!(
        "    axial-only {:+.2} % | radial-only {:+.2} % | radial share of sum s J {:.3}\n  ax{ax_row}\n rad{rad_row}\n",
        pct(ax),
        pct(rad),
        frac(share)
    )
}

/// Copy of `xs` with `Sigma_tr = Sigma_t1 - s1_out` (and `D0`) recomputed from `aniso`'s `P1`
/// tables, so the `S_N` consistent-`Sigma_t1` term `Sigma_t - (Sigma_tr + s1_out)` is exactly
/// `Sigma_t - Sigma_t1`: zero with `sig_t1 = None` (flux-weighted), the current-weighted correction
/// otherwise (`sig_t1 = (cell regions, per-region Sigma_t1)`; unresolved groups keep `Sigma_t`).
fn with_consistent_sig_tr(
    xs: &MacroXsField,
    aniso: &SnAnisoScatter,
    sig_t1: Option<(&[usize], &BTreeMap<usize, RegionSigT1>)>,
) -> MacroXsField {
    let ng = xs.n_groups;
    let mut out = xs.clone();
    for (c, &mid) in aniso.cell_mat.iter().enumerate() {
        let tabs = &aniso.mats[u32_to_usize(mid)];
        let Some(s1) = tabs.get(1) else { continue };
        let t1 = sig_t1.and_then(|(regs, m)| regs.get(c).and_then(|r| m.get(r)));
        for g in 0..ng {
            let s1_out: f64 = (0..ng).map(|dst| s1[dst * ng + g]).sum();
            let st1 = xs.sig_t[c * ng + g] * t1.and_then(|t| t.usable(g)).unwrap_or(1.0);
            let tr = st1 - s1_out;
            if tr > 0.0 {
                out.sig_tr[c * ng + g] = tr;
                out.d0[c * ng + g] = 1.0 / (3.0 * tr);
            }
        }
    }
    out
}

/// Scales the `l >= 1` moments of every `(g_in, g_out)` entry of `tables` (`[l][dst * ng + src]`)
/// by the largest `alpha in [0, 1]` keeping `f(mu) = 1/2 + alpha * sum_{l>=1} (2l+1)/2 (a_l/a_0) P_l(mu)`
/// non-negative on a 401-point `mu` grid (entries with `a_0 <= 0` lose their higher moments): the
/// fixup `OpenMC` MG needs to sample Legendre scattering. `f` is affine in `alpha`, so
/// `alpha = min(1, 1/2 / -min_mu g(mu))` in closed form. Returns `(entries changed, P0 weight fraction)`.
fn fix_legendre_nonnegative(tables: &mut [Vec<f64>], ng: usize) -> (usize, f64) {
    const N_MU: usize = 401;
    let l_max = tables.len().saturating_sub(1);
    if l_max == 0 {
        return (0, 0.0);
    }
    let mus: Vec<f64> = (0..N_MU)
        .map(|k| -1.0 + 2.0 * usize_to_f64(k) / usize_to_f64(N_MU - 1))
        .collect();
    let mut p: Vec<Vec<f64>> = vec![vec![1.0; N_MU], mus.clone()];
    for l in 2..=l_max {
        let lf = usize_to_f64(l);
        let next = mus
            .iter()
            .zip(&p[l - 1])
            .zip(&p[l - 2])
            .map(|((&mu, &p1), &p2)| ((2.0 * lf - 1.0) * mu * p1 - (lf - 1.0) * p2) / lf)
            .collect();
        p.push(next);
    }
    let (mut n_fixed, mut w_fixed, mut w_total) = (0_usize, 0.0_f64, 0.0_f64);
    for idx in 0..ng * ng {
        let a0 = tables[0][idx];
        if a0 <= 0.0 {
            if (1..=l_max).any(|l| tables[l][idx] != 0.0) {
                n_fixed += 1;
            }
            for t in tables.iter_mut().skip(1) {
                t[idx] = 0.0;
            }
            continue;
        }
        w_total += a0;
        let w: Vec<f64> = (1..=l_max)
            .map(|l| 0.5 * usize_to_f64(2 * l + 1) * tables[l][idx] / a0)
            .collect();
        let g_min = (0..N_MU)
            .map(|k| {
                w.iter()
                    .zip(&p[1..])
                    .map(|(wl, pl)| wl * pl[k])
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        if 0.5 + g_min < 0.0 {
            let alpha = (0.5 / -g_min).min(1.0);
            for t in tables.iter_mut().skip(1) {
                t[idx] *= alpha;
            }
            n_fixed += 1;
            w_fixed += a0;
        }
    }
    (
        n_fixed,
        if w_total > 0.0 {
            w_fixed / w_total
        } else {
            0.0
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "CE table assembly: geometry, data, bundle fallback and three independent diagnostic switches"
)]
fn build_ce_aniso_scatter(
    cell_regions: &[usize],
    xs_ce: &MacroXsField,
    ce: &BTreeMap<usize, RegionCeXs>,
    bundle_aniso: &SnAnisoScatter,
    l_max: usize,
    legendre_fixup: bool,
    aniso_part: AnisoPart,
    sig_t1: Option<&BTreeMap<usize, RegionSigT1>>,
    sig_t1_mode: SigT1Mode,
) -> Result<SnAnisoScatter, String> {
    let ng = xs_ce.n_groups;
    let mut reg_map: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    for (c, &r) in cell_regions.iter().enumerate() {
        if reg_map.contains_key(&r) {
            continue;
        }
        let s0 = csr_to_dense(&xs_ce.sig_s0_cells[c], ng);
        let mut tables = vec![s0];
        let mat_id = usize::try_from(bundle_aniso.cell_mat[c]).unwrap_or(0);
        for (l, b_mat) in bundle_aniso.mats[mat_id]
            .iter()
            .enumerate()
            .take(l_max + 1)
            .skip(1)
        {
            let mut tbl = if let Some(rx) = ce.get(&r) {
                match l {
                    1 => rx.s1.clone(),
                    2 => rx.s2.clone(),
                    3 => rx.s3.clone(),
                    _ => vec![0.0_f64; ng * ng],
                }
            } else {
                b_mat.clone()
            };
            if let Some(rx) = ce.get(&r) {
                for src in 0..ng {
                    if !ce_group_ok(rx, src) {
                        for dst in 0..ng {
                            tbl[dst * ng + src] = b_mat[dst * ng + src];
                        }
                    }
                }
            }
            tables.push(tbl);
        }
        if aniso_part != AnisoPart::All {
            for t in tables.iter_mut().skip(1) {
                for dst in 0..ng {
                    for src in 0..ng {
                        if (dst == src) != (aniso_part == AnisoPart::Diag) {
                            t[dst * ng + src] = 0.0;
                        }
                    }
                }
            }
        }
        if sig_t1_mode == SigT1Mode::CurrentS1
            && let (Some(t1map), Some(rx), Some(p1)) = (sig_t1, ce.get(&r), tables.get_mut(1))
            && let Some(t1) = t1map.get(&r)
        {
            for src in 0..ng {
                if let Some(q) = t1.usable(src).filter(|_| ce_group_ok(rx, src)) {
                    for dst in 0..ng {
                        p1[dst * ng + src] *= q;
                    }
                }
            }
        }
        if legendre_fixup {
            let (n_fixed, w_frac) = fix_legendre_nonnegative(&mut tables, ng);
            println!(
                "  [legendre-fixup] region {r}: {n_fixed} (g_in, g_out) entries scaled (P0 weight {w_frac:.2e})"
            );
        }
        // Consistent-P1 current-weighted Sigma_t1: (Sigma_t0 - Sigma_t1) added to the within-group
        // P1 entry turns the l = 1 removal Sigma_t0 - s1_gg into Sigma_t1 - s1_gg and leaves l != 1
        // untouched (applied after any fixup: it is a removal term, not an angular distribution).
        if sig_t1_mode == SigT1Mode::CurrentL1
            && let (Some(t1map), Some(rx), Some(p1)) = (sig_t1, ce.get(&r), tables.get_mut(1))
            && let Some(t1) = t1map.get(&r)
        {
            for g in 0..ng {
                if let Some(q) = t1.usable(g).filter(|_| ce_group_ok(rx, g)) {
                    p1[g * ng + g] += xs_ce.sig_t[c * ng + g] * (1.0 - q);
                }
            }
        }
        reg_map.insert(r, tables);
    }
    SnAnisoScatter::from_region_tables(cell_regions, &reg_map, ng, l_max)
        .map_err(|e| format!("CE SnAnisoScatter: {e:?}"))
}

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
            M10Tol::Basic,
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
    let sol = solver
        .solve_eigenvalue_with_guess(mesh, xs, aniso, &opts.tol.eigen_tol(), effective_guess)
        .map_err(|e| format!("accuracy-pass SN: {e:?}"))?;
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
                    p += (xs.kappa_prompt_sig_f[c * ng + g] + xs.kappa_decay_sig_f[c * ng + g])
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

/// Largest Atome `C3` asymmetry RMS `[%]` for which the model counts as `C3`-symmetric.
const C3_ATOME_ASYM_MAX_PCT: f64 = 0.05;

/// The two 120-degree images of every assembly when the core map is `C3`-symmetric (every
/// image exists with the same zone), else `None`.
fn c3_orbits(map: &CoreMap) -> Option<Vec<[usize; 2]>> {
    let at: std::collections::HashMap<(i32, i32), usize> = map
        .assemblies
        .iter()
        .enumerate()
        .map(|(i, sa)| ((sa.q, sa.r), i))
        .collect();
    let image =
        |q: i32, r: i32| hex_rotate120(q, r).and_then(|c| at.get(&c).copied().map(|i| (c, i)));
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

fn power_metrics(
    out_dir: &Path,
    preset: SpxCorePreset,
    map: &CoreMap,
    atome: &[f64],
    openmc: &[f64],
) -> Result<PowerMetrics, String> {
    let cmp = compare_mox_sa_powers(map, atome, openmc)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir '{}': {e}", out_dir.display()))?;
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
    let c3 = c3_orbits(map)
        .filter(|_| cmp.atome_c3_asym_rms_pct <= C3_ATOME_ASYM_MAX_PCT)
        .and_then(|orbits| {
            let (mut s_abs, mut s_sq, mut mx, mut k) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
            for (i, sa) in map.assemblies.iter().enumerate() {
                let [i1, i2] = orbits[i];
                let e = (cmp.openmc_norm[i] + cmp.openmc_norm[i1] + cmp.openmc_norm[i2]) / 3.0;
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
    /// Whether every preset ran without error and passed every Feat 1 gate measured here.
    pub(crate) fn passes(&self) -> bool {
        self.errors.is_empty()
            && !self.presets.is_empty()
            && self.presets.iter().all(PresetAccuracy::passes)
            && self.effects.iter().all(|e| e.pass)
    }
}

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

#[allow(
    clippy::too_many_lines,
    reason = "one preset: mesh, two cross-section sets, reference, decomposition and attributions"
)]
fn run_preset(
    out_dir: &Path,
    preset: SpxCorePreset,
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &AccuracyPassOpts,
    sp: &Path,
    rows: &mut Rows,
) -> Result<PresetAccuracy, String> {
    check_deck_mode(sp)?;
    let map = load_spx_core_map_for_preset(Some(preset))?.map;
    let n_hex = map.assemblies.len();
    let ng = bundle.manifest().num_groups;
    let nz_segs = atome_kernel::axial::axial_zone_layers(opts.nz)
        .ok_or_else(|| format!("invalid nz {}", opts.nz))?;
    let (mesh, ax_kinds, _) =
        build_spx_hex_z_mesh(&map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let regs = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (0.0, 0.0, 0.0))?;
    let pattern = MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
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

    // Reference and CE-condensed cross sections.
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

    let (run_b, run_c, phi0_c) = match opts.solver_kind {
        AccuracySolverKind::Nem => {
            let rb = solve_nem(&mesh, &xs_bundle, opts.tol, n_hex, None)?;
            let (rc, pc) = solve_nem_mode(
                &mesh,
                &xs_ce,
                TransportMode::TransportSp3,
                opts.tol,
                n_hex,
                Some((&rb.flux, rb.keff)),
            )?;
            (rb, rc, pc)
        }
        AccuracySolverKind::Sn => {
            let l_max = opts.sn_scatter.max_l();
            let aniso_bundle =
                build_bundle_aniso_scatter(bundle, lut, &regs, &xs_bundle, opts.t_na_k, l_max)?;
            let aniso_ce = build_ce_aniso_scatter(
                &regs,
                &xs_ce,
                &ce,
                &aniso_bundle,
                l_max,
                opts.legendre_fixup,
                opts.aniso_part,
                sig_t1.as_ref(),
                opts.sig_t1,
            )?;
            let xs_ce_part;
            // `Sigma_tr` must follow the tables actually used (fixed-up or partial moments): otherwise
            // `S_N`'s consistent-`Sigma_t1` term `Sigma_t - (Sigma_tr + s1_out)` silently re-adds the
            // anisotropy the fixup / decomposition removed.
            let xs_ce_sn = if l_max == 0
                || (opts.aniso_part == AnisoPart::All && !opts.legendre_fixup && sig_t1.is_none())
            {
                &xs_ce
            } else {
                // `CurrentL1` carries `Sigma_t1` in the P1 tables, so `Sigma_tr` follows the tables
                // with no extra `Sigma_t1` (the solver's extended correction is then zero).
                // `CurrentS1` scales every CE P1 column by `q = Sigma_t1 / Sigma_t0`, so
                // `with_consistent_sig_tr` yields `q * (Sigma_t0 - s1_out_flux)` identically to
                // `NEM` / `FVM` `CurrentS1` and Service A's current-weighted `s1`.
                xs_ce_part = with_consistent_sig_tr(
                    &xs_ce,
                    &aniso_ce,
                    sig_t1
                        .as_ref()
                        .filter(|_| matches!(opts.sig_t1, SigT1Mode::Current | SigT1Mode::CurrentS1))
                        .map(|t| (regs.as_slice(), t)),
                );
                &xs_ce_part
            };
            let (rb, rc, pc) = if opts.ce_only {
                let (rc, pc) = solve_sn_mode(&mesh, xs_ce_sn, Some(&aniso_ce), opts, n_hex, None)?;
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
                let (rb, pb) =
                    solve_sn_mode(&mesh, &xs_bundle, Some(&aniso_bundle), opts, n_hex, None)?;
                let (rc, pc) = solve_sn_mode(
                    &mesh,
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
                &map,
                &rc.sa_power,
                &sp_sa.bin_means,
            )?;
            let dctx_sn = DiagCtx {
                out_dir,
                preset,
                bundle,
                lut,
                opts,
                map: &map,
                mesh: &mesh,
                regs: &regs,
                xs_ce: &xs_ce,
                ce: &ce,
                sp_sa: &sp_sa,
                sig_t1: sig_t1.as_ref(),
                run_b: &rb,
                run_c: &rc,
                phi0_c: &pc,
            };
            diag_d3_region_balance(&dctx_sn, &mut sn_rep);
            println!("{sn_rep}");
            (rb, rc, pc)
        }
        AccuracySolverKind::Fvm => {
            let (kc, sa_c, secs_c, phi0_c) = solve_fvm_mode(
                &mesh,
                &xs_ce,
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
                    &mesh,
                    &xs_bundle,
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
                &map,
                &rc.sa_power,
                &sp_sa.bin_means,
            )?;
            let dctx_fvm = DiagCtx {
                out_dir,
                preset,
                bundle,
                lut,
                opts,
                map: &map,
                mesh: &mesh,
                regs: &regs,
                xs_ce: &xs_ce,
                ce: &ce,
                sp_sa: &sp_sa,
                sig_t1: sig_t1.as_ref(),
                run_b: &rb,
                run_c: &rc,
                phi0_c: &phi0_c,
            };
            diag_d3_region_balance(&dctx_fvm, &mut fvm_rep);
            println!("{fvm_rep}");
            (rb, rc, phi0_c)
        }
    };
    if opts.solver_diag && opts.solver_kind == AccuracySolverKind::Nem {
        let dctx = DiagCtx {
            out_dir,
            preset,
            bundle,
            lut,
            opts,
            map: &map,
            mesh: &mesh,
            regs: &regs,
            xs_ce: &xs_ce,
            ce: &ce,
            sp_sa: &sp_sa,
            sig_t1: sig_t1.as_ref(),
            run_b: &run_b,
            run_c: &run_c,
            phi0_c: &phi0_c,
        };
        run_solver_diagnostics(&dctx)?;
    }
    let pdir = out_dir.join(preset.as_str());
    let p_b = power_metrics(
        &pdir.join("bundle_xs"),
        preset,
        &map,
        &run_b.sa_power,
        &sp_sa.bin_means,
    )?;
    let p_c = power_metrics(
        &pdir.join("ce_xs"),
        preset,
        &map,
        &run_c.sa_power,
        &sp_sa.bin_means,
    )?;

    let rel_std_max = sp_sa
        .bin_means
        .iter()
        .zip(&sp_sa.bin_stds)
        .zip(&map.assemblies)
        .filter(|(_, a)| {
            matches!(
                a.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            )
        })
        .map(|((m, s), _)| if *m > 0.0 { 100.0 * s / m } else { 0.0 })
        .fold(0.0_f64, f64::max);
    let sigma_k_pcm = sp_sa.k_std * 1.0e5;

    // Cross-section differences per region (1-group collapsed with the CE flux) and per group.
    for (&r, rx) in &ce {
        let Some(c0) = regs.iter().position(|&x| x == r) else {
            continue;
        };
        let name = HOM_MATERIAL_REGIONS
            .iter()
            .find(|n| lut_index_by_name(lut, n) == Some(r))
            .copied()
            .unwrap_or("?");
        let fsum: f64 = rx.flux.iter().sum();
        let b = c0 * ng;
        let s_out_b: Vec<f64> = (0..ng)
            .map(|g| {
                let row_sum: f64 = (0..ng)
                    .filter(|&d| d != g)
                    .map(|d| scatter_entry(&xs_bundle.sig_s0_cells[c0], d, g))
                    .sum();
                row_sum
            })
            .collect();
        let s_out_c: Vec<f64> = (0..ng)
            .map(|g| (0..ng).filter(|&d| d != g).map(|d| rx.s0[d * ng + g]).sum())
            .collect();
        let quantities: [(&str, Vec<f64>, Vec<f64>); 6] = [
            (
                "sig_t",
                xs_bundle.sig_t[b..b + ng].to_vec(),
                rx.sig_t.clone(),
            ),
            (
                "sig_a",
                xs_bundle.sig_a[b..b + ng].to_vec(),
                rx.sig_a.clone(),
            ),
            (
                "nu_sig_f",
                xs_bundle.nu_sig_f[b..b + ng].to_vec(),
                rx.nu_sig_f.clone(),
            ),
            (
                "sig_tr",
                xs_bundle.sig_tr[b..b + ng].to_vec(),
                xs_ce.sig_tr[b..b + ng].to_vec(),
            ),
            ("sig_s_out", s_out_b, s_out_c),
            (
                "chi",
                xs_bundle.chi[b..b + ng].to_vec(),
                xs_ce.chi[b..b + ng].to_vec(),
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

    // CE data in the `--swap-regions` only.
    if !opts.swap_regions.is_empty() && opts.solver_kind == AccuracySolverKind::Nem {
        run_region_swaps(
            opts,
            preset,
            lut,
            (&mesh, n_hex, &regs),
            (&xs_bundle, &ce, sig_t1.as_ref()),
            (&run_b, sp_sa.k_combined),
        )?;
    }

    // Exact telescoping attributions of the data error rho(k_bundle) -> rho(k_ce).
    if opts.attribution {
        // With `--sig-t1 current*` the CE side of every step carries the current-weighted
        // `Sigma_t1` of the regions substituted so far, so the steps telescope to the
        // reported data error (`xs_ce` is the Sigma_t1-corrected field).
        let with_t1 = |xs: MacroXsField, only: Option<&[usize]>| -> MacroXsField {
            match &sig_t1 {
                None => xs,
                Some(t1) => {
                    let sub: BTreeMap<usize, RegionSigT1> = t1
                        .iter()
                        .filter(|(r, _)| only.is_none_or(|o| o.contains(r)))
                        .map(|(r, v)| (*r, v.clone()))
                        .collect();
                    apply_sig_t1_ce(&xs, &regs, &ce, &sub, opts.sig_t1)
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
        let mut k_prev = run_b.keff;
        let mut guess = run_b.flux.clone();
        for (label, cls) in class_seq {
            let xs_s = substitute_ce_xs(&xs_bundle, &regs, &ce, cls, None)?;
            let xs_s = if cls.transport {
                with_t1(xs_s, None)
            } else {
                xs_s
            };
            let run = solve_nem(&mesh, &xs_s, opts.tol, n_hex, Some((&guess, k_prev)))?;
            steps.push(AttributionStep {
                kind: "reaction",
                label: label.to_string(),
                drho_pcm: drho_pcm(k_prev, run.keff),
            });
            k_prev = run.keff;
            guess = run.flux;
        }
        let mut k_prev = run_b.keff;
        let mut guess = run_b.flux.clone();
        let mut done: Vec<usize> = Vec::new();
        for &r in ce.keys() {
            done.push(r);
            let xs_s = with_t1(
                substitute_ce_xs(&xs_bundle, &regs, &ce, XsClasses::ALL, Some(&done))?,
                Some(&done),
            );
            let run = solve_nem(&mesh, &xs_s, opts.tol, n_hex, Some((&guess, k_prev)))?;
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
            guess = run.flux;
        }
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
    }

    let dk_total_pcm = (run_b.keff - sp_sa.k_combined) * 1.0e5;
    let gate_k = dk_total_pcm.abs() <= GATE_K_PCM;
    // The power gate uses the C3-folded reference when the core is C3-symmetric: folding cancels
    // the reference's slowly converging azimuthal source modes (tilt) and does not touch the gates.
    let (pm, pr, px) = p_b.c3.unwrap_or((p_b.mean, p_b.rms, p_b.max));
    let gate_power =
        pm <= GATE_POWER_MEAN_PCT && pr <= GATE_POWER_RMS_PCT && px <= GATE_POWER_MAX_PCT;
    Ok(PresetAccuracy {
        preset: preset.as_str().to_string(),
        k_openmc: sp_sa.k_combined,
        sigma_k_pcm,
        n_active: sp_sa.n_realizations,
        openmc_power_rel_std_max_pct: rel_std_max,
        reference_ok: sigma_k_pcm <= REF_MAX_SIGMA_K_PCM
            && sp_sa.n_realizations >= REF_MIN_ACTIVE_BATCHES,
        k_bundle: run_b.keff,
        k_ce: run_c.keff,
        dk_total_pcm,
        drho_total_pcm: drho_pcm(sp_sa.k_combined, run_b.keff),
        drho_data_pcm: drho_pcm(run_c.keff, run_b.keff),
        drho_solver_pcm: drho_pcm(sp_sa.k_combined, run_c.keff),
        power_bundle: (p_b.mean, p_b.rms, p_b.max),
        power_ce: (p_c.mean, p_c.rms, p_c.max),
        power_bundle_c3: p_b.c3,
        power_ce_c3: p_c.c3,
        openmc_c3_asym_rms_pct: p_b.openmc_c3_asym_rms,
        gate_k,
        gate_power,
        updates_bundle: run_b.updates,
        secs_bundle: run_b.secs,
    })
}

/// `P0` scattering entry `src -> dst` of a per-cell CSR (rows = destination groups).
fn scatter_entry(m: &CsrMatrixF64, dst: usize, src: usize) -> f64 {
    let (Some(&s), Some(&e)) = (m.indptr.get(dst), m.indptr.get(dst + 1)) else {
        return 0.0;
    };
    let (s, e) = (
        usize::try_from(s).unwrap_or(0),
        usize::try_from(e).unwrap_or(0),
    );
    m.indices[s..e]
        .iter()
        .zip(&m.values[s..e])
        .find(|&(&c, _)| usize::try_from(c).is_ok_and(|c| c == src))
        .map_or(0.0, |(_, &v)| v)
}

struct DiagCtx<'a> {
    out_dir: &'a Path,
    preset: SpxCorePreset,
    bundle: &'a NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &'a AccuracyPassOpts,
    map: &'a CoreMap,
    mesh: &'a HexZMesh,
    regs: &'a [usize],
    xs_ce: &'a MacroXsField,
    ce: &'a BTreeMap<usize, RegionCeXs>,
    sp_sa: &'a OpenMcCoreStatepoint,
    sig_t1: Option<&'a BTreeMap<usize, RegionSigT1>>,
    run_b: &'a NemRun,
    run_c: &'a NemRun,
    phi0_c: &'a [f64],
}

fn region_display_name(lut: SpxRegionIndices, r: usize) -> String {
    let joined = HOM_MATERIAL_REGIONS
        .iter()
        .filter(|n| lut_index_by_name(lut, n) == Some(r))
        .copied()
        .collect::<Vec<_>>()
        .join("+");
    if joined.is_empty() {
        format!("reg_{r}")
    } else {
        joined
    }
}

fn compute_inscatter_sig_tr(rx: &RegionCeXs, phi_src: &[f64], ng: usize) -> Vec<f64> {
    let mut cur = vec![0.0_f64; ng];
    for _ in 0..16 {
        for g in 0..ng {
            let diag = (rx.sig_t[g] - rx.s1[g * ng + g]).max(0.05 * rx.sig_t[g].max(1.0e-12));
            let mut rhs = phi_src[g] / 3.0;
            for (gp, &cur_gp) in cur.iter().enumerate().take(ng) {
                if gp != g {
                    rhs += rx.s1[g * ng + gp] * cur_gp;
                }
            }
            cur[g] = rhs / diag;
        }
    }
    let mut sig_tr_in = vec![0.0_f64; ng];
    for g in 0..ng {
        let st = rx.sig_t[g];
        let min_tr = 0.05 * st;
        let out_tr = if st - rx.s1_out[g] >= min_tr {
            st - rx.s1_out[g]
        } else {
            st
        };
        if !ce_group_ok(rx, g) || cur[g].abs() <= 1.0e-30 || st <= 0.0 {
            sig_tr_in[g] = out_tr;
        } else {
            let s1_in: f64 = (0..ng).map(|gp| rx.s1[g * ng + gp] * cur[gp]).sum::<f64>() / cur[g];
            sig_tr_in[g] = if st - s1_in >= min_tr { st - s1_in } else { st };
        }
    }
    sig_tr_in
}

fn apply_sig_tr_map(
    base: &MacroXsField,
    cell_regions: &[usize],
    ce: &BTreeMap<usize, RegionCeXs>,
    tr_map: &BTreeMap<usize, Vec<f64>>,
) -> MacroXsField {
    let mut out = base.clone();
    let ng = out.n_groups;
    for (c, &r) in cell_regions.iter().enumerate() {
        let (Some(rx), Some(tr_vec)) = (ce.get(&r), tr_map.get(&r)) else {
            continue;
        };
        let base_idx = c * ng;
        for (g, &tr_g) in tr_vec.iter().enumerate().take(ng) {
            if ce_group_ok(rx, g) && tr_g > 0.0 {
                out.sig_tr[base_idx + g] = tr_g;
                out.d0[base_idx + g] = 1.0 / (3.0 * tr_g);
            }
        }
    }
    out
}

fn apply_p0_higher_moments(base: &MacroXsField) -> MacroXsField {
    let mut out = base.clone();
    let ng = out.n_groups;
    for i in 0..out.n_cells * ng {
        let st = out.sig_t[i].max(1.0e-12);
        out.sig_t2[i] = st;
        out.d2[i] = 9.0 / (35.0 * st);
    }
    out
}

fn solve_fvm_mode(
    mesh: &HexZMesh,
    xs: &MacroXsField,
    mode: TransportMode,
    tier: M10Tol,
    n_hex: usize,
    guess: Option<(&FluxVec, f64)>,
) -> Result<(f64, Vec<f64>, f64, Vec<f64>), String> {
    let pattern = MeshSparsityPattern::build(mesh).map_err(|e| format!("fvm pattern: {e:?}"))?;
    let op = MultiGroupOperator::assemble_with_pattern(mode, mesh, xs, PrecondKind::Ic0, &pattern)
        .map_err(|e| format!("fvm assemble: {e:?}"))?;
    let cfg = EigenConfig {
        allow_upscatter: true,
        ..Default::default()
    };
    let neut = FvmNeutronicsSolver::new(mode, cfg);
    let valid_guess = guess.filter(|(f, _)| f.0.len() == op.total_dof());
    let t0 = Instant::now();
    let sol = neut
        .solve_eigenvalue_with_guess(&op, &tier.eigen_tol(), valid_guess)
        .map_err(|e| format!("fvm solve: {e:?}"))?;
    let secs = t0.elapsed().as_secs_f64();
    let ng = xs.n_groups;
    let vols = mesh.cell_volumes();
    let (nz, cph) = (mesh.nz(), mesh.base_2d().cells_per_hex());
    let mut cell_g_phi0 = vec![0.0_f64; mesh.num_cells() * ng];
    let mut sa = vec![0.0_f64; n_hex];
    for iz in 0..nz {
        for (sa_idx, slot) in sa.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "fvm cell overflow".to_string())?;
                let p: f64 = (0..ng)
                    .map(|g| {
                        let phi = op.scalar_flux_at(&sol.flux.0, g, c);
                        cell_g_phi0[c * ng + g] = phi;
                        (xs.kappa_prompt_sig_f[c * ng + g] + xs.kappa_decay_sig_f[c * ng + g])
                            * phi
                    })
                    .sum();
                *slot += p * vols[c];
            }
        }
    }
    Ok((sol.keff, sa, secs, cell_g_phi0))
}

fn format_power_and_rings(
    rep: &mut String,
    label: &str,
    map: &CoreMap,
    atome_sa: &[f64],
    openmc_sa: &[f64],
) -> Result<(), String> {
    let cmp = compare_mox_sa_powers(map, atome_sa, openmc_sa)?;
    let (mut sum, mut n) = (0.0_f64, 0_usize);
    let mut ring_sum = [0.0_f64; 16];
    let mut ring_cnt = [0_usize; 16];
    for (i, sa) in map.assemblies.iter().enumerate() {
        if matches!(
            sa.zone,
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
        ) && cmp.diff_pct[i].is_finite()
        {
            sum += cmp.diff_pct[i].abs();
            n += 1;
            if sa.ring < ring_sum.len() {
                ring_sum[sa.ring] += cmp.diff_pct[i];
                ring_cnt[sa.ring] += 1;
            }
        }
    }
    let mean = if n > 0 {
        sum / usize_to_f64(n)
    } else {
        f64::NAN
    };
    let _ = writeln!(
        rep,
        "  [{label}] power raw mean/RMS/max = {:.3}/{:.3}/{:.3}% | C3-folded RMS/max = {:.3}/{:.3}%",
        mean,
        cmp.mox_rms_pct,
        cmp.mox_max_pct,
        cmp.c3_folded_mox_rms_pct,
        cmp.c3_folded_mox_max_pct
    );
    let mut ring_str = String::from("    ring mean signed diff(%):");
    for (r, (&rs, &rc)) in ring_sum.iter().zip(&ring_cnt).enumerate() {
        if rc > 0 {
            let _ = write!(ring_str, " r{r}={:+.2}", rs / usize_to_f64(rc));
        }
    }
    let _ = writeln!(rep, "{ring_str}");
    Ok(())
}

fn diag_d1_p1_legendre(ctx: &DiagCtx<'_>, rep: &mut String) {
    let ng = ctx.bundle.manifest().num_groups;
    let r_ic = ctx.lut.ic_mox;
    let phi_core = &ctx.ce[&r_ic].flux;
    let check_regs = [
        ("ic_mox", ctx.lut.ic_mox),
        ("oc_mox", ctx.lut.oc_mox),
        ("rad_blanket", ctx.lut.rad_blanket),
        ("scp_foll", ctx.lut.scp_foll),
        ("dimep_dil", ctx.lut.dimep_dil),
    ];
    let check_groups = [0, 2, 4, 6, 8, 10, 12, 16, 17, 19, 22];
    let _ = writeln!(
        rep,
        "\n=== D1: OpenMC Tally 6 Legendre moments & in-scatter sig_tr vs out-scatter sig_tr ==="
    );
    for (rname, r) in check_regs {
        let Some(rx) = ctx.ce.get(&r) else {
            continue;
        };
        let tr_self = compute_inscatter_sig_tr(rx, &rx.flux, ng);
        let tr_core = compute_inscatter_sig_tr(rx, phi_core, ng);
        let _ = writeln!(rep, "\nRegion {rname} (r={r}):");
        let _ = writeln!(
            rep,
            "   g |   sig_t   |  mu_bar | s2d/st  | s3d/st  |  n2n_ex  | sig_tr_out | sig_tr_in_self (diff%) | sig_tr_in_core (diff%)"
        );
        for &g in &check_groups {
            if g >= ng {
                continue;
            }
            let st = rx.sig_t[g];
            let s0_col: f64 = (0..ng).map(|d| rx.s0[d * ng + g]).sum();
            let n2n_ex = s0_col - (st - rx.sig_a[g]);
            let mu_bar = if st > 0.0 { rx.s1_out[g] / st } else { 0.0 };
            let s2r = if st > 0.0 { rx.s2_diag[g] / st } else { 0.0 };
            let s3r = if st > 0.0 { rx.s3_diag[g] / st } else { 0.0 };
            let tr_out = (st - rx.s1_out[g]).max(0.05 * st);
            let d_self = 100.0 * (tr_self[g] / tr_out - 1.0);
            let d_core = 100.0 * (tr_core[g] / tr_out - 1.0);
            let _ = writeln!(
                rep,
                "  {g:2} | {:9.5} | {:+7.4} | {:+7.4} | {:+7.4} | {:+8.5} |  {:9.5} | {:9.5} ({:+6.2}%)     | {:9.5} ({:+6.2}%)",
                st, mu_bar, s2r, s3r, n2n_ex, tr_out, tr_self[g], d_self, tr_core[g], d_core
            );
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "runs the 7-case D2 solver mode and mesh comparison sweep"
)]
fn diag_d2_solver_matrix(ctx: &DiagCtx<'_>, rep: &mut String) -> Result<(), String> {
    let ng = ctx.bundle.manifest().num_groups;
    let n_hex = ctx.map.assemblies.len();
    let k_omc = ctx.sp_sa.k_combined;
    let k_base = ctx.run_c.keff;

    let mut tr_in_self_map = BTreeMap::new();
    let mut tr_in_core_map = BTreeMap::new();
    let phi_core = &ctx.ce[&ctx.lut.ic_mox].flux;
    for (&r, rx) in ctx.ce {
        tr_in_self_map.insert(r, compute_inscatter_sig_tr(rx, &rx.flux, ng));
        tr_in_core_map.insert(r, compute_inscatter_sig_tr(rx, phi_core, ng));
    }

    let _ = writeln!(
        rep,
        "\n=== D2: Track B Solver & Spatial Matrix on CE 33G XS (k_openmc = {k_omc:.6}) ==="
    );
    let _ = writeln!(
        rep,
        "  case                                        |     k     | drho_omc(pcm) | drho_base(pcm) |  secs"
    );
    let log_row = |rep: &mut String, name: &str, k: f64, secs: f64| {
        let _ = writeln!(
            rep,
            "  {name:<43} | {k:.6} | {:+13.1} | {:+14.1} | {:5.1}",
            drho_pcm(k_omc, k),
            drho_pcm(k_base, k),
            secs
        );
    };
    log_row(
        rep,
        "1. NEM SP3 Tri(1)x18L (sig_tr_out, base)",
        k_base,
        ctx.run_c.secs,
    );

    // 2. NEM P1 Tri(1)
    let (run_p1_t1, _) = solve_nem_mode(
        ctx.mesh,
        ctx.xs_ce,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "2. NEM P1  Tri(1)x18L (sig_tr_out)",
        run_p1_t1.keff,
        run_p1_t1.secs,
    );

    // 3. NEM SP3 Tri(1) with in-scatter sig_tr_in (self & core spectrum)
    let xs_tr_self = apply_sig_tr_map(ctx.xs_ce, ctx.regs, ctx.ce, &tr_in_self_map);
    let (run_sp3_trin, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_self,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "3a. NEM SP3 Tri(1)x18L (sig_tr_in self)",
        run_sp3_trin.keff,
        run_sp3_trin.secs,
    );

    let xs_tr_core = apply_sig_tr_map(ctx.xs_ce, ctx.regs, ctx.ce, &tr_in_core_map);
    let (run_sp3_trcore, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_core,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_sp3_trin.flux, run_sp3_trin.keff)),
    )?;
    log_row(
        rep,
        "3b. NEM SP3 Tri(1)x18L (sig_tr_in ic_mox)",
        run_sp3_trcore.keff,
        run_sp3_trcore.secs,
    );

    // 4. NEM P1 Tri(1) with in-scatter sig_tr_in
    let (run_p1_trin, _) = solve_nem_mode(
        ctx.mesh,
        &xs_tr_self,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        Some((&run_p1_t1.flux, run_p1_t1.keff)),
    )?;
    log_row(
        rep,
        "4. NEM P1  Tri(1)x18L (sig_tr_in self)",
        run_p1_trin.keff,
        run_p1_trin.secs,
    );

    // 5. NEM SP3 Tri(1) with P0/P1-only higher moments (sig_t2 = sig_t, d2 = 9/(35*sig_t))
    let xs_t2t = apply_p0_higher_moments(ctx.xs_ce);
    let (run_t2t, _) = solve_nem_mode(
        ctx.mesh,
        &xs_t2t,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "5. NEM SP3 Tri(1)x18L (sig_t2=t3=sig_t)",
        run_t2t.keff,
        run_t2t.secs,
    );

    // 6. NEM SP3 Tri(1) with DirichletZero external BCs
    if !ctx.map.sector_120 {
        let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
            .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
        let coords: Vec<AxialCoord> = ctx
            .map
            .assemblies
            .iter()
            .map(|a| AxialCoord { q: a.q, r: a.r })
            .collect();
        let regs_2d: Vec<usize> = ctx
            .map
            .assemblies
            .iter()
            .map(|a| match a.zone {
                AssemblyZone::InnerCoreMox => ctx.lut.ic_mox,
                AssemblyZone::OuterCoreMox => ctx.lut.oc_mox,
                AssemblyZone::RadialBlanket => ctx.lut.rad_blanket,
                AssemblyZone::MainControlRod => ctx.lut.scp_abs,
                AssemblyZone::BackupShutdown => ctx.lut.sac_abs,
                AssemblyZone::SteelDiluent => ctx.lut.dimep_dil,
                AssemblyZone::NeutronGuide => ctx.lut.neutron_guide,
                AssemblyZone::SteelReflector => ctx.lut.steel_refl,
            })
            .collect();
        let base_2d = Hex2dMesh::new(
            &coords,
            &regs_2d,
            ctx.map.pitch_cold_cm,
            ctx.opts.subdivision,
            None,
            BoundaryCond::DirichletZero,
        )
        .map_err(|e| format!("dz Hex2dMesh: {e:?}"))?;
        let (z_edges, _) =
            build_superphenix_axial_z_edges(nz_segs.0, nz_segs.1, nz_segs.2, nz_segs.3, nz_segs.4);
        let mesh_dz = HexZMesh::new(
            base_2d,
            z_edges,
            Some(ctx.regs.to_vec()),
            BoundaryCond::DirichletZero,
        )
        .map_err(|e| format!("dz HexZMesh: {e:?}"))?;
        let (run_dz, _) = solve_nem_mode(
            &mesh_dz,
            ctx.xs_ce,
            TransportMode::TransportSp3,
            ctx.opts.tol,
            n_hex,
            Some((&ctx.run_c.flux, k_base)),
        )?;
        log_row(
            rep,
            "6. NEM SP3 Tri(1)x18L (DirichletZero BC)",
            run_dz.keff,
            run_dz.secs,
        );
    }

    // 7a. FVM SP3 Tri(1) x 18L (warm-started from NEM SP3 Tri(1))
    let (k_fvm_t1, sa_fvm_t1, s_fvm_t1, _) = solve_fvm_mode(
        ctx.mesh,
        ctx.xs_ce,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&ctx.run_c.flux, k_base)),
    )?;
    log_row(
        rep,
        "7a. FVM SP3 Tri(1)x18L (sig_tr_out)",
        k_fvm_t1,
        s_fvm_t1,
    );

    // 7b. Hex1 x 18L suite (NEM SP3/P1 + FVM SP3/P1)
    let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
        .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
    let (mesh_h1, ax_h1, _) = build_spx_hex_z_mesh(
        ctx.map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        ctx.lut,
        (0.0, 0.0, 0.0),
    )?;
    let regs_h1 = spx_regions_3d(ctx.map, &mesh_h1, &ax_h1, ctx.lut, (0.0, 0.0, 0.0))?;
    let pat_h1 = MeshSparsityPattern::build(&mesh_h1).map_err(|e| format!("h1 pat: {e:?}"))?;
    let neut_h1 = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol_h1 = ctx.opts.tol.eigen_tol();
    let sctx_h1 = SpxSolveCtx {
        bundle: ctx.bundle,
        lut: ctx.lut,
        mesh: &mesh_h1,
        pattern: &pat_h1,
        neut: &neut_h1,
        tol: &tol_h1,
        cmfd: None,
    };
    let n_cols_h1 = n_hex * mesh_h1.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(ctx.opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let xs_bundle_h1 = pack_spx_macro_xs_opts(
        &sctx_h1,
        &regs_h1,
        &vec![ctx.opts.t_fuel_k; n_cols_h1],
        &vec![ctx.opts.t_na_k; n_cols_h1],
        &vec![rho_na; n_cols_h1],
        true,
    )?;
    let xs_ce_h1 = substitute_ce_xs(&xs_bundle_h1, &regs_h1, ctx.ce, XsClasses::ALL, None)?;
    let xs_ce_h1 = match ctx.sig_t1 {
        Some(t1) => apply_sig_t1_ce(&xs_ce_h1, &regs_h1, ctx.ce, t1, ctx.opts.sig_t1),
        None => xs_ce_h1,
    };
    let (run_nem_sp3_h1, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "7b. NEM SP3 Hex1  x18L (sig_tr_out)",
        run_nem_sp3_h1.keff,
        run_nem_sp3_h1.secs,
    );

    let (run_nem_p1_h1, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    log_row(
        rep,
        "7c. NEM P1  Hex1  x18L (sig_tr_out)",
        run_nem_p1_h1.keff,
        run_nem_p1_h1.secs,
    );

    let (k_fvm_sp3_h1, _, s_fvm_sp3_h1, _) = solve_fvm_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_nem_sp3_h1.flux, run_nem_sp3_h1.keff)),
    )?;
    log_row(
        rep,
        "7d. FVM SP3 Hex1  x18L (sig_tr_out)",
        k_fvm_sp3_h1,
        s_fvm_sp3_h1,
    );

    let (k_fvm_p1_h1, _, s_fvm_p1_h1, _) = solve_fvm_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::DiffusionP1,
        ctx.opts.tol,
        n_hex,
        Some((&run_nem_p1_h1.flux, run_nem_p1_h1.keff)),
    )?;
    log_row(
        rep,
        "7e. FVM P1  Hex1  x18L (sig_tr_out)",
        k_fvm_p1_h1,
        s_fvm_p1_h1,
    );

    let _ = writeln!(rep, "\n--- D2 Power & Radial Tilt Comparisons ---");
    format_power_and_rings(
        rep,
        "NEM SP3 Tri(1) base",
        ctx.map,
        &ctx.run_c.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "NEM P1  Tri(1) base",
        ctx.map,
        &run_p1_t1.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "NEM SP3 Tri(1) sig_tr_in_self",
        ctx.map,
        &run_sp3_trin.sa_power,
        &ctx.sp_sa.bin_means,
    )?;
    format_power_and_rings(
        rep,
        "FVM SP3 Tri(1) base",
        ctx.map,
        &sa_fvm_t1,
        &ctx.sp_sa.bin_means,
    )?;
    Ok(())
}

fn diag_d3_region_balance(ctx: &DiagCtx<'_>, rep: &mut String) {
    let ng = ctx.xs_ce.n_groups;
    let vols = ctx.mesh.cell_volumes();
    let mut rep_cell: BTreeMap<usize, usize> = BTreeMap::new();
    for (c, &r) in ctx.regs.iter().enumerate() {
        rep_cell.entry(r).or_insert(c);
    }
    let mut s0_col_sum_by_r: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (&r, &c0) in &rep_cell {
        let mut sums = vec![0.0_f64; ng];
        let s0 = &ctx.xs_ce.sig_s0_cells[c0];
        for (g, slot) in sums.iter_mut().enumerate() {
            *slot = s0.diag_entry(g) + s0.off_diag_column_sum(g);
        }
        s0_col_sum_by_r.insert(r, sums);
    }
    let mut at_flux_g: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut at_abs: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_nufiss: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_mult: BTreeMap<usize, f64> = BTreeMap::new();
    let mut at_flux: BTreeMap<usize, f64> = BTreeMap::new();
    for (c, (&r, &vol)) in ctx.regs.iter().zip(vols).enumerate() {
        let s0_col = &s0_col_sum_by_r[&r];
        let fg = at_flux_g.entry(r).or_insert_with(|| vec![0.0_f64; ng]);
        let a_acc = at_abs.entry(r).or_insert(0.0);
        let p_acc = at_nufiss.entry(r).or_insert(0.0);
        let m_acc = at_mult.entry(r).or_insert(0.0);
        let f_acc = at_flux.entry(r).or_insert(0.0);
        let base = c * ng;
        for g in 0..ng {
            let pvg = ctx.phi0_c[base + g] * vol;
            fg[g] += pvg;
            *f_acc += pvg;
            let st = ctx.xs_ce.sig_t[base + g];
            let sa = ctx.xs_ce.sig_a[base + g];
            *a_acc += sa * pvg;
            *p_acc += ctx.xs_ce.nu_sig_f[base + g] * pvg;
            *m_acc += (s0_col[g] - (st - sa)) * pvg;
        }
    }
    let tot_p_omc: f64 = ctx.ce.values().map(|rx| rx.tot_nufiss).sum();
    let tot_p_at: f64 = at_nufiss.values().sum();
    let k_omc = ctx.sp_sa.k_combined;
    let k_at = ctx.run_c.keff;

    let _ = writeln!(
        rep,
        "\n=== D3: Exact Per-Region Neutron Balance (Normalized to Total nu_fiss = 1.0) ==="
    );
    let _ = writeln!(
        rep,
        "  region                  |  P_omc   | P_atome  |  A_omc   | A_atome  | dA_pcm  | dA_net_pcm | Phi_At/OMC"
    );
    let (mut a_tot_omc, mut a_tot_at) = (0.0_f64, 0.0_f64);
    let (mut m_tot_omc, mut m_tot_at) = (0.0_f64, 0.0_f64);
    for (&r, rx) in ctx.ce {
        let name = region_display_name(ctx.lut, r);
        let p_omc = rx.tot_nufiss / tot_p_omc;
        let a_omc = rx.tot_abs / tot_p_omc;
        let m_omc = rx.tot_net_mult / tot_p_omc;
        let phi_omc = rx.tot_flux / tot_p_omc;
        let p_at = at_nufiss.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let a_at = at_abs.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let m_at = at_mult.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        let phi_at = at_flux.get(&r).copied().unwrap_or(0.0) / tot_p_at;
        a_tot_omc += a_omc;
        a_tot_at += a_at;
        m_tot_omc += m_omc;
        m_tot_at += m_at;
        let da_pcm = (a_omc - a_at) * 1.0e5;
        let da_net_pcm = ((a_omc - m_omc) - (a_at - m_at)) * 1.0e5;
        let ratio = if phi_omc > 0.0 {
            phi_at / phi_omc
        } else {
            f64::NAN
        };
        let _ = writeln!(
            rep,
            "  {name:<23} | {p_omc:8.5} | {p_at:8.5} | {a_omc:8.5} | {a_at:8.5} | {da_pcm:+7.2} | {da_net_pcm:+10.2} | {ratio:10.5}"
        );
    }
    let l_omc = (1.0 / k_omc) - (a_tot_omc - m_tot_omc);
    let l_at = (1.0 / k_at) - (a_tot_at - m_tot_at);
    let dl_pcm = (l_omc - l_at) * 1.0e5;
    let sum_da_pcm = (a_tot_omc - a_tot_at) * 1.0e5;
    let sum_da_net_pcm = ((a_tot_omc - m_tot_omc) - (a_tot_at - m_tot_at)) * 1.0e5;
    let _ = writeln!(
        rep,
        "  TOTAL_ABS               | {tot_p_omc:8.5} | {tot_p_at:8.5} | {a_tot_omc:8.5} | {a_tot_at:8.5} | {sum_da_pcm:+7.2} | {sum_da_net_pcm:+10.2} |"
    );
    let _ = writeln!(
        rep,
        "  LEAKAGE (1/k - A + M)   | M_omc={m_tot_omc:.5} M_at={m_tot_at:.5} | L_omc={l_omc:.5} L_at={l_at:.5} | dL_pcm={dl_pcm:+.2} | sum(dA_net)+dL={:+.2} vs drho_solver={:+.2}",
        sum_da_net_pcm + dl_pcm,
        drho_pcm(k_omc, k_at)
    );

    write_d3_flux_ratios(ctx, &at_flux_g, tot_p_omc, tot_p_at, rep);
}

fn write_d3_flux_ratios(
    ctx: &DiagCtx<'_>,
    at_flux_g: &BTreeMap<usize, Vec<f64>>,
    tot_p_omc: f64,
    tot_p_at: f64,
    rep: &mut String,
) {
    let ng = ctx.xs_ce.n_groups;
    let _ = writeln!(
        rep,
        "\n--- D3: Normalized Scalar Flux Ratio Phi_Atome(g) / Phi_OpenMC(g) ---"
    );
    let _ = writeln!(
        rep,
        "   g |   ic_mox  |   oc_mox  |  ax_blnk  | rad_blnk  | scp_foll  | dimep_dil"
    );
    let spec_regs = [
        ctx.lut.ic_mox,
        ctx.lut.oc_mox,
        ctx.lut.ax_blanket,
        ctx.lut.rad_blanket,
        ctx.lut.scp_foll,
        ctx.lut.dimep_dil,
    ];
    for g in 0..ng.min(29) {
        let mut vals = [f64::NAN; 6];
        for (idx, &r) in spec_regs.iter().enumerate() {
            if let (Some(rx), Some(fg)) = (ctx.ce.get(&r), at_flux_g.get(&r)) {
                let fo = rx.flux[g] / tot_p_omc;
                let fa = fg[g] / tot_p_at;
                if fo > 0.0 {
                    vals[idx] = fa / fo;
                }
            }
        }
        let _ = writeln!(
            rep,
            "  {g:2} | {:9.5} | {:9.5} | {:9.5} | {:9.5} | {:9.5} | {:9.5}",
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
        );
    }
}

fn overwrite_region_groups(
    dst: &mut MacroXsField,
    src: &MacroXsField,
    cell_regions: &[usize],
    target_r: usize,
    g_range: std::ops::Range<usize>,
    copy_chi: bool,
) -> Result<(), String> {
    let ng = dst.n_groups;
    let mut cached_csr: Option<CsrMatrixF64> = None;
    for (c, &r) in cell_regions.iter().enumerate() {
        if r != target_r {
            continue;
        }
        let base = c * ng;
        if copy_chi {
            dst.chi[base..base + ng].copy_from_slice(&src.chi[base..base + ng]);
        }
        for g in g_range.clone() {
            dst.sig_t[base + g] = src.sig_t[base + g];
            dst.sig_a[base + g] = src.sig_a[base + g];
            dst.nu_sig_f[base + g] = src.nu_sig_f[base + g];
            dst.kappa_prompt_sig_f[base + g] = src.kappa_prompt_sig_f[base + g];
            dst.kappa_decay_sig_f[base + g] = src.kappa_decay_sig_f[base + g];
            dst.inv_vel[base + g] = src.inv_vel[base + g];
            dst.sig_tr[base + g] = src.sig_tr[base + g];
            dst.sig_t2[base + g] = src.sig_t2[base + g];
            dst.d0[base + g] = src.d0[base + g];
            dst.d2[base + g] = src.d2[base + g];
        }
        if let Some(m) = &cached_csr {
            dst.sig_s0_cells[c] = m.clone();
        } else {
            let mut s0_dense = vec![0.0_f64; ng * ng];
            for row in 0..ng {
                for col in 0..ng {
                    s0_dense[row * ng + col] = if g_range.contains(&col) {
                        scatter_entry(&src.sig_s0_cells[c], row, col)
                    } else {
                        scatter_entry(&dst.sig_s0_cells[c], row, col)
                    };
                }
            }
            let m = dense_to_csr(&s0_dense, ng)?;
            dst.sig_s0_cells[c] = m.clone();
            cached_csr = Some(m);
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "computes ic_mox group-band attribution and 0D vs 3D CE spectrum comparison"
)]
fn diag_d4_ic_mox_spectrum(ctx: &DiagCtx<'_>, rep: &mut String) -> Result<(), String> {
    let ng = ctx.bundle.manifest().num_groups;
    let n_hex = ctx.map.assemblies.len();
    let nz_segs = atome_kernel::axial::axial_zone_layers(ctx.opts.nz)
        .ok_or_else(|| format!("invalid nz {}", ctx.opts.nz))?;
    let (mesh_h1, ax_h1, _) = build_spx_hex_z_mesh(
        ctx.map,
        HexSubdivision::Hex1,
        nz_segs,
        ng,
        ctx.lut,
        (0.0, 0.0, 0.0),
    )?;
    let regs_h1 = spx_regions_3d(ctx.map, &mesh_h1, &ax_h1, ctx.lut, (0.0, 0.0, 0.0))?;
    let pat_h1 = MeshSparsityPattern::build(&mesh_h1).map_err(|e| format!("h1 pat: {e:?}"))?;
    let neut_h1 = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol_h1 = ctx.opts.tol.eigen_tol();
    let sctx_h1 = SpxSolveCtx {
        bundle: ctx.bundle,
        lut: ctx.lut,
        mesh: &mesh_h1,
        pattern: &pat_h1,
        neut: &neut_h1,
        tol: &tol_h1,
        cmfd: None,
    };
    let n_cols_h1 = n_hex * mesh_h1.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(ctx.opts.t_na_k), Pascal::new(2.0e5))
        .map_err(|e| format!("Na density: {e:?}"))?;
    let xs_bundle_h1 = pack_spx_macro_xs_opts(
        &sctx_h1,
        &regs_h1,
        &vec![ctx.opts.t_fuel_k; n_cols_h1],
        &vec![ctx.opts.t_na_k; n_cols_h1],
        &vec![rho_na; n_cols_h1],
        true,
    )?;
    let xs_ce_h1 = substitute_ce_xs(&xs_bundle_h1, &regs_h1, ctx.ce, XsClasses::ALL, None)?;
    let xs_ce_h1 = match ctx.sig_t1 {
        Some(t1) => apply_sig_t1_ce(&xs_ce_h1, &regs_h1, ctx.ce, t1, ctx.opts.sig_t1),
        None => xs_ce_h1,
    };

    let r_ic = ctx.lut.ic_mox;
    let mut xs_cur = xs_ce_h1.clone();
    // Start with ONLY ic_mox reverted to bundle XS, rest CE.
    overwrite_region_groups(&mut xs_cur, &xs_bundle_h1, &regs_h1, r_ic, 0..ng, true)?;
    let (mut run_prev, _) = solve_nem_mode(
        &mesh_h1,
        &xs_cur,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        None,
    )?;
    let (run_all_ce, _) = solve_nem_mode(
        &mesh_h1,
        &xs_ce_h1,
        TransportMode::TransportSp3,
        ctx.opts.tol,
        n_hex,
        Some((&run_prev.flux, run_prev.keff)),
    )?;

    let _ = writeln!(
        rep,
        "\n=== D4a: Track A ic_mox Group-Band Attribution on Hex1 x 18L (total ic_mox drho = {:+.2} pcm) ===",
        drho_pcm(run_prev.keff, run_all_ce.keff)
    );
    let _ = writeln!(
        rep,
        "  step                        |     k     |  drho_step(pcm) | cum_drho(pcm)"
    );
    let _ = writeln!(
        rep,
        "  ic_mox=bundle (rest CE)     | {:.6} |           +0.00 |         +0.00",
        run_prev.keff
    );
    let k_start = run_prev.keff;
    let steps: [(&str, std::ops::Range<usize>, bool); 5] = [
        ("+ ic_mox chi -> CE", 0..0, true),
        ("+ ic_mox g=0..12  -> CE", 0..12, false),
        ("+ ic_mox g=12..19 -> CE", 12..19, false),
        ("+ ic_mox g=19..25 -> CE", 19..25, false),
        ("+ ic_mox g=25..33 -> CE", 25..33, false),
    ];
    for (label, gr, copy_chi) in steps {
        overwrite_region_groups(&mut xs_cur, &xs_ce_h1, &regs_h1, r_ic, gr, copy_chi)?;
        let (run_next, _) = solve_nem_mode(
            &mesh_h1,
            &xs_cur,
            TransportMode::TransportSp3,
            ctx.opts.tol,
            n_hex,
            Some((&run_prev.flux, run_prev.keff)),
        )?;
        let _ = writeln!(
            rep,
            "  {label:<27} | {:.6} | {:+15.2} | {:+13.2}",
            run_next.keff,
            drho_pcm(run_prev.keff, run_next.keff),
            drho_pcm(k_start, run_next.keff)
        );
        run_prev = run_next;
    }

    // D4b: 0D CE inf & critical-B2 33-group slowing-down vs 3D OpenMC CE flux in ic_mox
    let c0_ic = regs_h1
        .iter()
        .position(|&r| r == r_ic)
        .ok_or_else(|| "no ic_mox cell in Hex1".to_string())?;
    let b0 = c0_ic * ng;
    let rx = &ctx.ce[&r_ic];
    let sig_t = &xs_ce_h1.sig_t[b0..b0 + ng];
    let d0 = &xs_ce_h1.d0[b0..b0 + ng];
    let chi = &xs_ce_h1.chi[b0..b0 + ng];
    let nuf = &xs_ce_h1.nu_sig_f[b0..b0 + ng];
    let s0_mat = &xs_ce_h1.sig_s0_cells[c0_ic];

    let solve_0d = |b2: f64| -> (Vec<f64>, f64) {
        let mut phi = vec![0.0_f64; ng];
        for _ in 0..16 {
            for g in 0..ng {
                let s_gg = scatter_entry(s0_mat, g, g);
                let mut rhs = chi[g];
                for (s, &p_s) in phi.iter().enumerate().take(ng) {
                    if s != g {
                        rhs += scatter_entry(s0_mat, g, s) * p_s;
                    }
                }
                let rem = (sig_t[g] + d0[g] * b2 - s_gg).max(1.0e-12);
                phi[g] = (rhs / rem).max(0.0);
            }
        }
        let k: f64 = (0..ng).map(|g| nuf[g] * phi[g]).sum();
        (phi, k)
    };
    let (phi_0d_inf, k_inf) = solve_0d(0.0);
    let mut b2_lo = 0.0_f64;
    let mut b2_hi = 1.0e-4_f64;
    while solve_0d(b2_hi).1 > 1.0 && b2_hi < 1.0 {
        b2_hi *= 2.0;
    }
    for _ in 0..40 {
        let mid = f64::midpoint(b2_lo, b2_hi);
        if solve_0d(mid).1 > 1.0 {
            b2_lo = mid;
        } else {
            b2_hi = mid;
        }
    }
    let b2_crit = f64::midpoint(b2_lo, b2_hi);
    let (phi_0d_crit, k_crit) = solve_0d(b2_crit);

    let g_ref = 10_usize.min(ng - 1);
    let s3d = rx.flux[g_ref];
    let sinf = phi_0d_inf[g_ref];
    let scrit = phi_0d_crit[g_ref];
    let _ = writeln!(
        rep,
        "\n=== D4b: ic_mox CE 0D (k_inf={k_inf:.5}, B2_crit={b2_crit:.6e}, k_crit={k_crit:.5}) vs 3D OpenMC CE ==="
    );
    let _ = writeln!(
        rep,
        "   g |  phi_3d_omc | phi_0d_inf (0d/3d) | phi_0d_crit (crit/3d) | out_leak_frac"
    );
    for g in 0..ng.min(29) {
        let p3 = rx.flux[g] / s3d;
        let pinf = phi_0d_inf[g] / sinf;
        let pcrit = phi_0d_crit[g] / scrit;
        let r_inf = if p3 > 0.0 { pinf / p3 } else { f64::NAN };
        let r_crit = if p3 > 0.0 { pcrit / p3 } else { f64::NAN };
        let local_src = rx.tot_nufiss * rx.chi[g]
            + (0..ng)
                .map(|s| scatter_entry(s0_mat, g, s) * rx.flux[s])
                .sum::<f64>();
        let loss = sig_t[g] * rx.flux[g];
        let out_leak_frac = if loss > 0.0 {
            (local_src - loss) / loss
        } else {
            f64::NAN
        };
        let _ = writeln!(
            rep,
            "  {g:2} | {p3:11.5e} | {pinf:9.4e} ({r_inf:5.3}) | {pcrit:10.4e} ({r_crit:5.3}) | {out_leak_frac:+12.4}"
        );
    }
    Ok(())
}

fn run_solver_diagnostics(ctx: &DiagCtx<'_>) -> Result<(), String> {
    let mut rep = format!(
        "ATOME M10 Solver & Data Diagnostics [preset={}] (OpenMC k={:.6}+/-{:.1}pcm, bundle k={:.6}, CE NEM k={:.6})\n",
        ctx.preset.as_str(),
        ctx.sp_sa.k_combined,
        ctx.sp_sa.k_std * 1.0e5,
        ctx.run_b.keff,
        ctx.run_c.keff
    );
    diag_d1_p1_legendre(ctx, &mut rep);
    diag_d2_solver_matrix(ctx, &mut rep)?;
    diag_d3_region_balance(ctx, &mut rep);
    diag_d4_ic_mox_spectrum(ctx, &mut rep)?;

    fs::create_dir_all(ctx.out_dir)
        .map_err(|e| format!("mkdir '{}': {e}", ctx.out_dir.display()))?;
    let diag_path = ctx
        .out_dir
        .join(format!("solver_diag_{}.txt", ctx.preset.as_str()));
    fs::write(&diag_path, &rep).map_err(|e| format!("write '{}': {e}", diag_path.display()))?;
    println!("{rep}");
    println!("solver diagnostics -> {}", diag_path.display());
    Ok(())
}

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
        let mut xs_s =
            substitute_ce_state(opts, xs_bundle, regs, (ce, t1_used), classes, Some(&idx))?;
        // The axial swap keeps the bundle where the full reference is unresolved, as
        // `transport-resolved` does, so the two differ only by the radial current.
        let keep_resolved = match mode {
            SwapMode::TransportResolved | SwapMode::TransportAxial => Some(true),
            SwapMode::TransportUnresolved => Some(false),
            SwapMode::All | SwapMode::Transport => None,
        };
        if let Some(keep_resolved) = keep_resolved {
            let t1 =
                t1.ok_or("--swap-modes transport-(un)resolved|axial needs --sig-t1 current")?;
            restore_bundle_transport(&mut xs_s, xs_bundle, regs, &idx, (ce, t1), keep_resolved);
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
    for (c, r) in regs.iter().enumerate() {
        if !only.contains(r) {
            continue;
        }
        for g in 0..ng {
            let resolved = t1
                .get(r)
                .and_then(|t| t.usable(g))
                .is_some_and(|_| ce.get(r).is_some_and(|rx| ce_group_ok(rx, g)));
            if resolved != keep_resolved {
                let i = c * ng + g;
                xs.sig_tr[i] = bundle.sig_tr[i];
                xs.sig_t2[i] = bundle.sig_t2[i];
                xs.d0[i] = bundle.d0[i];
                xs.d2[i] = bundle.d2[i];
            }
        }
    }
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
    substitute_ce_state(opts, xs, regs, (&ce, t1.as_ref()), XsClasses::ALL, None).map(Some)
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
fn effect_reference(opts: &AccuracyPassOpts, sub: &str) -> Result<Option<(f64, f64)>, String> {
    let dir = opts.openmc_dir.join(sub);
    let Some(sp) = resolve_preset_statepoint(Some(&dir), SpxCorePreset::Cmp, true) else {
        return Ok(None);
    };
    check_deck_mode(&sp)?;
    let (k, s, _) =
        load_openmc_tally(&sp, 1).map_err(|e| format!("load '{}': {e:?}", sp.display()))?;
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
    let pattern = MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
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
        .map(|idx| prism_cell_index(idx % nz, idx / nz, 0, n_hex, cph).map(|c| regs_aro[c]))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| "prism cell overflow".to_string())?;
    let is_mox = |r: usize| r == lut.ic_mox || r == lut.oc_mox;
    let is_fuel_zone = |r: usize| is_mox(r) || r == lut.rad_blanket || r == lut.ax_blanket;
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
    let solve = |label: &str,
                 sub: &str,
                 regs: &[usize],
                 te: &[f64],
                 tn: &[f64],
                 rh: &[f64],
                 guess: Option<(&FluxVec, f64)>|
     -> Result<(NemRun, Option<f64>), String> {
        let xs = pack_spx_macro_xs_opts(&ctx, regs, te, tn, rh, true)?;
        let run = solve_nem(&mesh, &xs, opts.tol, n_hex, guess)?;
        // The CE-data solve doubles the cost of every state: `--no-attribution` skips it.
        let ce_xs = if opts.attribution {
            ce_state_xs(opts, sub, &xs, regs, ng, lut)?
        } else {
            None
        };
        let k_ce = match ce_xs {
            Some(xs_ce) => {
                let own = Some((&run.flux, run.keff));
                Some(solve_nem(&mesh, &xs_ce, opts.tol, n_hex, own)?.keff)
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
        Ok((run, k_ce))
    };
    // Worth between two CE-data solves, when both states have one.
    let ce_worth = |a: Option<f64>, b: Option<f64>| a.zip(b).map(|(ka, kb)| drho_pcm(ka, kb));

    let (aro, aro_ce) = solve(
        "ARO",
        SpxCorePreset::Cmp.as_str(),
        &regs_aro,
        &t_fuel,
        &t_na,
        &rho,
        None,
    )?;
    let guess = Some((&aro.flux, aro.keff));
    let mut out = Vec::new();
    let mut missing = Vec::new();
    let r_aro = effect_reference(opts, SpxCorePreset::Cmp.as_str())?;

    // Rod worth (21 SCP fully inserted).
    match (r_aro, effect_reference(opts, "cmp_ari")?) {
        (Some(e0), Some(e1)) => {
            let (ari, ari_ce) = solve("ARI", "cmp_ari", &regs_ari, &t_fuel, &t_na, &rho, guess)?;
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
            let (void, void_ce) = solve(
                "void", "cmp_void", &regs_aro, &t_fuel, &t_na, &rho_void, guess,
            )?;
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
            let (lo, lo_ce) = solve(
                "Doppler 600 K",
                "cmp_dop600",
                &regs_aro,
                &vec![t_lo; n_cols],
                &t_na_fuel_zone(t_lo),
                &rho,
                guess,
            )?;
            let (hi, hi_ce) = solve(
                "Doppler 2500 K",
                "cmp_dop2500",
                &regs_aro,
                &vec![t_hi; n_cols],
                &t_na_fuel_zone(t_hi),
                &rho,
                Some((&lo.flux, lo.keff)),
            )?;
            if opts.attribution {
                let mut csv = String::from("state,step,drho_pcm\n");
                let mut xs_csv =
                    String::from("state,region,quantity,group,bundle,ce,rel_diff_pct,flux_frac\n");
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
                        for (name, r) in [("ic_mox", lut.ic_mox), ("oc_mox", lut.oc_mox)] {
                            let (Some(c), Some(rx)) =
                                (regs_aro.iter().position(|&q| q == r), ce.get(&r))
                            else {
                                continue;
                            };
                            let fsum: f64 = rx.flux.iter().sum();
                            let b = c * ng;
                            for (q, vb, vc) in [
                                ("sig_t", &xs.sig_t[b..b + ng], &rx.sig_t[..]),
                                ("sig_a", &xs.sig_a[b..b + ng], &rx.sig_a[..]),
                                ("nu_sig_f", &xs.nu_sig_f[b..b + ng], &rx.nu_sig_f[..]),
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
    fs::write(out_dir.join("effects.csv"), csv).map_err(|e| format!("write effects.csv: {e}"))?;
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
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir '{}': {e}", out_dir.display()))?;
    let bundle = match &opts.bundle_dir {
        Some(dir) => atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?,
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
        let Some(sp) = resolve_preset_statepoint(Some(&opts.openmc_dir), preset, single) else {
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

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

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
                _ => String::from("  (core not C3-symmetric: power gate on raw values)\n"),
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

const ACCURACY_USAGE: &str = "usage: atome-cli accuracy-pass <out_dir> --openmc-dir <dir> [--presets cmp,c1d,nominal|all] [--bundle <dir>] [--t-fuel <K>] [--t-na <K>] [--subdivision hex1|tri1|tri2 (default tri2)] [--nz N] [--tol precision|basic] [--no-attribution] [--solver-diag] [--ce-only] [--solver nem|sn] [--sn-quad s4|s6|s8|cl2x12|cl3x12|cl4x12] [--sn-scatter p0|p1|p3] [--legendre-fixup] [--aniso-part all|diag|offdiag] [--sig-t1 flux|current|current-l1] [--effects] [--swap-regions r1,r2] [--swap-modes all|transport|transport-resolved|transport-unresolved|transport-axial,...]";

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
            "--bundle" => o.bundle_dir = Some(PathBuf::from(val(i, "--bundle")?)),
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
            "--tol" => o.tol = M10Tol::parse(val(i, "--tol")?)?,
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
                        return Err(format!("unknown --solver '{other}' (nem | sn | fvm)"));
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

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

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
        assert!(current_weighted_sig_t1(&tally(n_bins + 1, 2, |_, _| 0.0), ng, lut()).is_err());
    }

    #[test]
    fn c3_folded_power_cancels_a_reference_tilt_on_the_cmp_map() {
        let map = load_spx_core_map_for_preset(Some(SpxCorePreset::Cmp))
            .unwrap()
            .map;
        let orbits = c3_orbits(&map).expect("CMP core map is C3-symmetric");
        let is_mox =
            |z: AssemblyZone| matches!(z, AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox);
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
        assert!(GATE_ROD_REL > 0.0 && GATE_VOID_PCM > 0.0 && DOPPLER_T_K.1 > DOPPLER_T_K.0);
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

    fn tally(n_bins: usize, n_scores: usize, f: impl Fn(usize, usize) -> f64) -> OpenMcTally {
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
        let xs = MacroXsField {
            n_cells: nc,
            n_groups: ng,
            delayed_groups: 0,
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
            sig_s0_cells: vec![s0.clone(), s0],
        };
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
        assert_eq!(none.sig_t, xs.sig_t);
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
        assert!((fis.nu_sig_f[0] - 0.2).abs() < 1e-15 && (fis.nu_sig_f[2] - 0.4).abs() < 1e-15);
        assert!((fis.kappa_prompt_sig_f[2] - 2.0e-11).abs() < 1e-24);
        assert!((fis.chi[2] - 0.9).abs() < 1e-15);
        assert_eq!(fis.sig_t, xs.sig_t);
        let all = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, None).unwrap();
        assert!((all.sig_tr[2] - 1.5).abs() < 1e-15);
        assert!((all.d0[2] - 1.0 / 4.5).abs() < 1e-15);
        assert!((all.sig_t2[2] - 1.9).abs() < 1e-15);
        assert!((all.d2[2] - 9.0 / (35.0 * 1.95)).abs() < 1e-15);
        assert!((scatter_entry(&all.sig_s0_cells[1], 1, 0) - 0.5).abs() < 1e-15);
        assert!((scatter_entry(&all.sig_s0_cells[0], 1, 0) - 0.2).abs() < 1e-15);
        // Region filter: nothing substituted when the region list excludes region 1.
        let filt = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, Some(&[0])).unwrap();
        assert_eq!(filt.sig_t, xs.sig_t);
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
        let bundle = crate::sfr_bench::build_builtin_spx_ecco33_bundle().unwrap();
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
        let neut = FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
        let tol = M10Tol::Precision.eigen_tol();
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
            let (i, f) = (c * ng + grp(e), flux(m, e));
            f * match sc {
                0 => 1.0,
                1 => xs.sig_t[i],
                2 => xs.sig_a[i],
                3 => xs.nu_sig_f[i] / 2.5,
                4 => xs.nu_sig_f[i],
                _ => xs.inv_vel[i],
            }
        });
        let scat = tally(n_mat * ng * ng * N_LEGENDRE, 1, |b, _| {
            let l = b % N_LEGENDRE;
            let eo = (b / N_LEGENDRE) % ng;
            let e = (b / (N_LEGENDRE * ng)) % ng;
            let m = b / (N_LEGENDRE * ng * ng);
            let Some(c) = rep[m] else { return 0.0 };
            let (g, go) = (grp(e), grp(eo));
            let i = c * ng + g;
            let st = xs.sig_t[i];
            let v = match l {
                0 => scatter_entry(&xs.sig_s0_cells[c], go, g),
                1 if go == g => st - xs.sig_tr[i],
                2 if go == g => st - xs.sig_t2[i],
                3 if go == g => st - 9.0 / (35.0 * xs.d2[i]),
                _ => 0.0,
            };
            v * flux(m, e)
        });
        let chi = tally(n_mat * ng, 1, |b, _| {
            let (m, eo) = (b / ng, b % ng);
            rep[m].map_or(0.0, |c| 7.0 * xs.chi[c * ng + grp(eo)])
        });
        let ce = condense_region_xs(&rates, &scat, &chi, ng, lut).unwrap();
        assert!(!ce.is_empty());
        let back = substitute_ce_xs(&xs, &regs, &ce, XsClasses::ALL, None).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-11 * a.abs().max(b.abs()).max(1.0e-30);
        let mut checked = 0_usize;
        for (c, r) in regs.iter().enumerate() {
            if !ce.contains_key(r) {
                continue;
            }
            let fissile = (0..ng).any(|g| xs.nu_sig_f[c * ng + g] > 0.0);
            for g in 0..ng {
                let i = c * ng + g;
                assert!(close(back.sig_t[i], xs.sig_t[i]), "sig_t c{c} g{g}");
                assert!(close(back.sig_a[i], xs.sig_a[i]), "sig_a c{c} g{g}");
                assert!(
                    close(back.nu_sig_f[i], xs.nu_sig_f[i]),
                    "nu_sig_f c{c} g{g}"
                );
                assert!(close(back.sig_t2[i], xs.sig_t2[i]), "sig_t2 c{c} g{g}");
                assert!(close(back.d2[i], xs.d2[i]), "d2 c{c} g{g}");
                if xs.sig_t[i] > xs.sig_tr[i] {
                    assert!(close(back.sig_tr[i], xs.sig_tr[i]), "sig_tr c{c} g{g}");
                    assert!(close(back.d0[i], xs.d0[i]), "d0 c{c} g{g}");
                }
                if fissile {
                    assert!(close(back.chi[i], xs.chi[i]), "chi c{c} g{g}");
                }
                for d in 0..ng {
                    let (a, b) = (
                        scatter_entry(&back.sig_s0_cells[c], d, g),
                        scatter_entry(&xs.sig_s0_cells[c], d, g),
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
        let a = |v: &[&str]| -> Vec<String> { v.iter().map(|s| (*s).to_string()).collect() };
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
        assert_eq!(o.tol, M10Tol::Basic);
        assert_eq!(o.subdivision, HexSubdivision::Hex1);
        assert_eq!(o.presets, vec![SpxCorePreset::Cmp]);
        assert!(!o.attribution);
    }

    #[test]
    fn current_s1_scales_ce_p1_scatter_and_preserves_sig_tr() {
        let ng = 2;
        let regs = vec![0_usize];
        let mut xs = MacroXsField {
            n_cells: 1,
            n_groups: ng,
            delayed_groups: 0,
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
            sig_s0_cells: vec![CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 1, 3],
                indices: vec![0, 0, 1],
                values: vec![1.4, 0.4, 2.7],
            }],
        };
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
        xs.sig_tr = vec![rx.sig_t[0] - rx.s1_out[0], rx.sig_t[1] - rx.s1_out[1]];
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
        let bundle_aniso = SnAnisoScatter::from_region_tables(&regs, &dummy_tbl, ng, 1).unwrap();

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
        let xs_sn = with_consistent_sig_tr(&xs, &aniso_ce, Some((regs.as_slice(), &t1_map)));
        for (g, &qg) in q.iter().enumerate() {
            let s1_out_scaled: f64 = (0..ng).map(|dst| p1[dst * ng + g]).sum();
            let expected_tr = qg * (xs.sig_t[g] - ce[&0].s1_out[g]);
            assert!(
                (xs_sn.sig_tr[g] - expected_tr).abs() < 1.0e-12,
                "sig_tr[{g}] = {}, expected {expected_tr}",
                xs_sn.sig_tr[g]
            );
            let ext_corr = xs_sn.sig_t[g] - (xs_sn.sig_tr[g] + s1_out_scaled);
            let expected_corr = xs_sn.sig_t[g] * (1.0 - qg);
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
}
