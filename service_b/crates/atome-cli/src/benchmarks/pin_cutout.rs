// SPDX-License-Identifier: MIT

//! Milestone M9 — Tier 3: Local Explicit Pin-Mesh Neutronics Cutout (`PinCutoutHexZMesh`),
//! atom-conserving pin-local Bondarenko XS, variable-partition `1G-odCMFD`, and direct
//! pin-by-pin `SubchannelThModel` Picard coupling (`pin-cutout-bench`).

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreMap, EigenTol, FluxVec, Kelvin, KgPerS, MacroXsField,
    NuclearDataBundle, Pascal, ThermalHydraulicsModel,
};
use atome_kernel::axial::AXIAL_MAX_LAYERS;
use atome_kernel::cast::usize_to_f64;
use atome_kernel::perm::validate_index_map;
use atome_mesh::{
    AxialCoord, AxialZoneKind, BoundaryCond, CutoutCellRole, CutoutClusterPreset,
    CutoutKind, CutoutSaInfo, GeometryEngine, HexSubdivision, PinCutoutHex2dMesh,
    PinCutoutHexZMesh, SpxRegionIndices, build_cutout_regions_3d,
    build_spx_cutout_cluster, build_superphenix_axial_z_edges,
};
use atome_neutronics::{
    BondarenkoXsProvider, CmfdConfig, EigenConfig, FvmNeutronicsSolver,
    MeshSparsityPattern, MultiGroupOperator, SpatialPartition, TransportMode,
    normalize_power,
};
use atome_th::{
    Clad316TiSpec, CoolantEos, GapModel, MoxFuelSpec, MultiChannelThModel, NusseltModel,
    PinGeometry, RadialMesh, SodiumFinkLeibowitz, SubchannelAssemblySolution,
    SubchannelAssemblySpec, SubchannelConfig, SubchannelGraph, ThModelConfig,
    build_spx_core_channels, solve_subchannel_assembly_steady, spx_orifice_loss_k,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{LineSeriesSpec, write_multi_line_chart_svg};
use atome_viz::heatmap::{
    ColorMap, HeatmapSpec, MixedPolygonMesh2d, PolygonLabel, quantile_lower_range,
    write_mixed_polygon_heatmap_svg, write_mixed_polygon_heatmap_svg_annotated,
};
use rayon::prelude::*;

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    SpxBenchOpts, SpxSetup, append_cell_slice, build_spx_hex_z_mesh,
    density_for_spx_region_in_bundle, empty_macro_xs_g, load_spx_bundle_and_map,
    resolve_spx_region_indices,
};
use crate::precision::{PrecisionTier, SimPrecision, parse_precision_flag};

// - enumerations section                                                             - //

/// Selectable canonical 7-SA Superphénix CMP cutout clusters (`Tier 3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutClusterSel {
    /// Cluster A: Inner Ring-4 SCP `(2, 2)` (`Scp31`) + 6 `IC_MOX` neighbors.
    Ring4Scp7Sa,
    /// Cluster B: Outer IC/OC SCP `(-9, 4)` (`Scp31`) + DIMEP `(-8, 3)` + 5 MOX neighbors.
    OuterScpDimep7Sa,
    /// Run both canonical 7-SA clusters (`Cluster A` and `Cluster B`).
    Both,
}

impl CutoutClusterSel {
    // functions

    /// Parses `--cluster` argument (`ring4-scp-7sa | outer-scp-dimep-7sa | both`).
    ///
    /// # Errors
    /// Returns an explanatory error on an unrecognized cluster name.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ring4-scp-7sa" | "ring4" | "cluster-a" => Ok(Self::Ring4Scp7Sa),
            "outer-scp-dimep-7sa" | "outer" | "cluster-b" => Ok(Self::OuterScpDimep7Sa),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "invalid --cluster '{other}' (expected ring4-scp-7sa | outer-scp-dimep-7sa | both)"
            )),
        }
    }

    /// Expands this CLI selector into `(preset, cluster_id, plot_label)` tuples.
    fn presets(self) -> Vec<(CutoutClusterPreset, &'static str, &'static str)> {
        match self {
            Self::Ring4Scp7Sa => vec![(
                CutoutClusterPreset::Ring4Scp7Sa,
                "ring4_scp_7sa",
                "Cluster A: Ring-4 SCP (2,2) + 6 IC MOX",
            )],
            Self::OuterScpDimep7Sa => vec![(
                CutoutClusterPreset::OuterScpDimep7Sa,
                "outer_scp_dimep_7sa",
                "Cluster B: Outer SCP (-9,4) + DIMEP (-8,3) + 5 MOX",
            )],
            Self::Both => vec![
                (
                    CutoutClusterPreset::Ring4Scp7Sa,
                    "ring4_scp_7sa",
                    "Cluster A: Ring-4 SCP (2,2) + 6 IC MOX",
                ),
                (
                    CutoutClusterPreset::OuterScpDimep7Sa,
                    "outer_scp_dimep_7sa",
                    "Cluster B: Outer SCP (-9,4) + DIMEP (-8,3) + 5 MOX",
                ),
            ],
        }
    }
}

// - structures section                                                               - //

/// Configuration options for Milestone M9 (`pin-cutout-bench`).
#[derive(Clone, Debug)]
pub struct PinCutoutOpts {
    /// Which canonical 7-SA cluster(s) to evaluate.
    pub cluster: CutoutClusterSel,
    /// Base simulation precision configuration.
    pub precision: SimPrecision,
    /// Optional explicit total axial layer count (`5..=AXIAL_MAX_LAYERS`).
    pub nz_override: Option<usize>,
    /// Optional explicit background assembly subdivision (`Hex1` or `Tri(1)`).
    pub bg_subdiv_override: Option<HexSubdivision>,
    /// 21-SCP bank insertion fraction in `[0.0, 1.0]` (default `0.50`).
    pub scp_ins: f64,
    /// Optional external Schema v1.5/v2.0 bundle directory (e.g., `JEFF-3.3` ECCO-33).
    pub bundle_dir: Option<PathBuf>,
    /// Skip heterogeneous pin-XS + Picard coupling (spatial homogenization ablation only).
    pub homogenized_cutout_xs: bool,
}

impl PinCutoutOpts {
    // constructors

    /// Builds default [`PinCutoutOpts`] for a given [`SimPrecision`].
    #[must_use]
    pub fn from_precision(precision: SimPrecision) -> Self {
        Self {
            cluster: CutoutClusterSel::Both,
            precision,
            nz_override: None,
            bg_subdiv_override: None,
            scp_ins: 0.50,
            bundle_dir: None,
            homogenized_cutout_xs: false,
        }
    }
}

/// Per-cluster quantitative summary for Milestone M9.
#[derive(Clone, Debug)]
pub struct CutoutClusterSummary {
    /// Short identifier (`ring4_scp_7sa` or `outer_scp_dimep_7sa`).
    pub cluster_id: String,
    /// Human-readable cluster description.
    pub cluster_label: String,
    /// Number of 2D background + cutout cells in `PinCutoutHex2dMesh`.
    pub n_cells_2d: usize,
    /// Number of 3D hybrid cells in `PinCutoutHexZMesh`.
    pub n_cells_3d: usize,
    /// Explicit pins modeled in the 7-SA cutout (`1,657` or `1,471`).
    pub explicit_cutout_pins: usize,
    /// Axial layer count.
    pub nz: usize,
    /// Energy group count (`2` built-in or `33` ECCO-33).
    pub n_groups: usize,
    /// Reference Tier 1 `Tri(1)` isothermal criticality.
    pub k_tier1_iso: f64,
    /// Tier 3 spatial-refinement (homogenized XS) criticality.
    pub k_tier3_hom_iso: f64,
    /// Pure spatial discretization shift `(k_tier3_hom_iso - k_tier1_iso) * 1e5` `[pcm]`.
    pub dk_spatial_pcm: f64,
    /// Tier 3 heterogeneous pin-XS isothermal criticality.
    pub k_tier3_het_iso: f64,
    /// Heterogeneity self-shielding + pin-escape shift `(k_tier3_het_iso - k_tier3_hom_iso) * 1e5` `[pcm]`.
    pub dk_het_iso_pcm: f64,
    /// Tier 3 coupled direct pin-by-pin HFP equilibrium criticality.
    pub k_tier3_coupled: f64,
    /// Exact discrete adjoint discrepancy on Tier 3 heterogeneous operator `[pcm]`.
    pub adjoint_mismatch_pcm: f64,
    /// Number of direct Tier 3 ↔ `SubchannelThModel` Picard iterations.
    pub picard_iters: usize,
    /// Pin-power RMS difference: Tier 3 het vs Tier 1 reconstructed `[%]`.
    pub pin_rms_diff_pct: f64,
    /// Peak per-pin power difference: Tier 3 het vs Tier 1 reconstructed `[%]`.
    pub pin_max_diff_pct: f64,
    /// Tier 2a peak MOX centerline fuel temperature in cluster `[K]`.
    pub tier2a_t_fuel_max_k: f64,
    /// Tier 3 direct coupled peak MOX centerline fuel temperature in cluster `[K]`.
    pub tier3_t_fuel_max_k: f64,
    /// Tier 2a peak inner cladding temperature in cluster `[K]`.
    pub tier2a_t_clad_in_max_k: f64,
    /// Tier 3 direct coupled peak inner cladding temperature in cluster `[K]`.
    pub tier3_t_clad_in_max_k: f64,
    /// Tier 2a peak sodium outlet temperature in cluster `[K]`.
    pub tier2a_t_na_out_max_k: f64,
    /// Tier 3 direct coupled peak sodium outlet temperature in cluster `[K]`.
    pub tier3_t_na_out_max_k: f64,
    /// Maximum relative atom-conservation error across pin/rim material splits.
    pub max_atom_cons_err: f64,
    /// Maximum active SA pin-power sum error between 3D FVM cells and TH pins.
    pub max_pin_power_cons_err: f64,
    /// Maximum subchannel enthalpy balance relative error across cutout MOX SAs.
    pub max_th_energy_bal_err: f64,
    /// Cluster wall-clock duration `[s]`.
    pub wall_time_s: f64,
}

/// Overall Milestone M9 benchmark summary across executed clusters.
#[derive(Clone, Debug)]
pub struct PinCutoutSummary {
    /// Per-cluster quantitative results.
    pub clusters: Vec<CutoutClusterSummary>,
    /// Total end-to-end wall-clock runtime `[s]`.
    pub wall_time_s: f64,
}

/// Resolved axial layers, background subdivision, pin shells, and Picard tolerances for an `M9` run.
#[derive(Clone, Copy)]
struct M9RunParams {
    nz: usize,
    bg_subdiv: HexSubdivision,
    pin_shells: (usize, usize),
    tol: EigenTol,
    max_picard: usize,
    t_conv_tol_k: f64,
}

// - functions section                                                                - //

/// Resolves tier defaults and CLI overrides (`--nz`, `--bg-subdiv`, pin shells) into [`M9RunParams`].
fn resolve_m9_run_params(opts: &PinCutoutOpts) -> M9RunParams {
    let prec = &opts.precision;
    let base = SimPrecision::from_tier(prec.tier);
    let (def_nz, def_bg, def_shells, def_tol, def_max_p, def_ttol) = match prec.tier {
        PrecisionTier::Fast => (
            10,
            HexSubdivision::Hex1,
            (8, 2),
            EigenTol {
                k_tol: 1.0e-8,
                flux_tol: 1.0e-7,
                fiss_tol: 1.0e-8,
                inner_floor: 1.0e-9,
            },
            4,
            0.5,
        ),
        PrecisionTier::Standard => (
            18,
            HexSubdivision::Hex1,
            (12, 4),
            EigenTol {
                k_tol: 1.0e-10,
                flux_tol: 1.0e-9,
                fiss_tol: 1.0e-10,
                inner_floor: 1.0e-11,
            },
            6,
            0.05,
        ),
        PrecisionTier::Fine => {
            (24, HexSubdivision::Hex1, (16, 4), prec.eigen_tol, 6, 0.02)
        }
        PrecisionTier::Ultra => {
            (30, HexSubdivision::Tri(1), (20, 4), prec.eigen_tol, 6, 0.01)
        }
        PrecisionTier::Extreme => {
            (40, HexSubdivision::Tri(1), (24, 6), prec.eigen_tol, 6, 0.01)
        }
    };
    let cli_nz = (prec.spx_nz != base.spx_nz).then_some(prec.spx_nz);
    let cli_shells =
        (prec.spx_pin_shells != base.spx_pin_shells).then_some(prec.spx_pin_shells);
    M9RunParams {
        nz: opts
            .nz_override
            .or(cli_nz)
            .unwrap_or(def_nz)
            .clamp(5, AXIAL_MAX_LAYERS),
        bg_subdiv: opts.bg_subdiv_override.unwrap_or(def_bg),
        pin_shells: cli_shells.unwrap_or(def_shells),
        tol: def_tol,
        max_picard: def_max_p,
        t_conv_tol_k: def_ttol,
    }
}

// - enumerations section                                                             - //

/// Material-heterogeneity classification of a `PinCutoutHexZMesh` cell (pin interior, surrounding
/// rim/coolant annulus, or homogenized background).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum HetCellTag {
    Homog,
    MoxPin,
    MoxRim,
    AxBlPin,
    AxBlRim,
    RbPin,
    RbRim,
    ScpAbsPin,
    ScpAbsRim,
    DimepPin,
    DimepRim,
}

impl HetCellTag {
    // constructors

    /// Classifies a cutout cell from its geometric [`CutoutCellRole`] and 3D Superphénix region id.
    fn from_cell(role: CutoutCellRole, reg: usize, lut: SpxRegionIndices) -> Self {
        match role {
            CutoutCellRole::BackgroundHomog => Self::Homog,
            CutoutCellRole::Pin { kind, .. } => match kind {
                CutoutKind::Mox271 => {
                    if reg == lut.ic_mox || reg == lut.oc_mox {
                        Self::MoxPin
                    } else if reg == lut.ax_blanket {
                        Self::AxBlPin
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Blanket91 => {
                    if reg == lut.rad_blanket {
                        Self::RbPin
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Scp31 => {
                    if reg == lut.scp_abs || reg == lut.sac_abs {
                        Self::ScpAbsPin
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Dimep85 => {
                    if reg == lut.dimep_dil {
                        Self::DimepPin
                    } else {
                        Self::Homog
                    }
                }
            },
            CutoutCellRole::Rim { kind, .. } => match kind {
                CutoutKind::Mox271 => {
                    if reg == lut.ic_mox || reg == lut.oc_mox {
                        Self::MoxRim
                    } else if reg == lut.ax_blanket {
                        Self::AxBlRim
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Blanket91 => {
                    if reg == lut.rad_blanket {
                        Self::RbRim
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Scp31 => {
                    if reg == lut.scp_abs || reg == lut.sac_abs {
                        Self::ScpAbsRim
                    } else {
                        Self::Homog
                    }
                }
                CutoutKind::Dimep85 => {
                    if reg == lut.dimep_dil {
                        Self::DimepRim
                    } else {
                        Self::Homog
                    }
                }
            },
        }
    }

    /// Returns `true` for any explicitly resolved pin or rim cell (excluding `Homog`).
    const fn is_heterog(self) -> bool {
        !matches!(self, Self::Homog)
    }

    /// Returns `true` for pin-interior cells (excluding rims and `Homog`).
    const fn is_pin(self) -> bool {
        matches!(
            self,
            Self::MoxPin | Self::AxBlPin | Self::RbPin | Self::ScpAbsPin | Self::DimepPin
        )
    }

    /// Returns the mean chord length `l_bar` `[cm]` used in the Bell–Wigner escape cross section,
    /// or `None` for non-pin cells.
    fn chord_cm(self) -> Option<f64> {
        match self {
            // Annular MOX pellet mean chord length: 4V/S = 2*(r_out^2 - r_in^2) / r_out [cm].
            Self::MoxPin => {
                Some(2.0 * (0.357_f64 * 0.357_f64 - 0.100_f64 * 0.100_f64) / 0.357_f64)
            }
            Self::AxBlPin => Some(0.707),
            Self::RbPin => Some(1.436),
            Self::ScpAbsPin => Some(2.10),
            Self::DimepPin => Some(1.40),
            _ => None,
        }
    }
}

// - functions section                                                                - //

/// Returns the fraction of assembly-averaged atoms of `zai` assigned to a pin or rim cell so
/// `f_p * n_pin + f_r * n_rim == n_hom` holds identically.
fn pin_atom_fraction(zai: u32, tag: HetCellTag, f_p: f64) -> f64 {
    let z =
        atome_kernel::zai::zai_decode_checked(zai).map_or(zai / 10_000, |(z, _, _)| z);
    let is_actinide_or_ox = z >= 89 || z == 8 || z == 99 || (30..=71).contains(&z);
    let is_steel = (22..=28).contains(&z) || z == 42 || z == 14;
    let is_boron_or_c = z == 5 || z == 6;
    let pin_frac = |fp: f64, is_pin: bool| if is_pin { fp } else { 1.0 - fp };
    match tag {
        HetCellTag::Homog => {
            if tag.is_pin() {
                f_p
            } else {
                1.0 - f_p
            }
        }
        HetCellTag::MoxPin
        | HetCellTag::MoxRim
        | HetCellTag::AxBlPin
        | HetCellTag::AxBlRim
        | HetCellTag::RbPin
        | HetCellTag::RbRim => {
            let p = tag.is_pin();
            if is_actinide_or_ox {
                pin_frac(1.0, p)
            } else if is_steel {
                pin_frac(0.57, p)
            } else if z == 11 {
                pin_frac(0.768, p)
            } else {
                pin_frac(f_p, p)
            }
        }
        HetCellTag::ScpAbsPin | HetCellTag::ScpAbsRim => {
            let p = tag.is_pin();
            if is_boron_or_c {
                pin_frac(1.0, p)
            } else if is_steel {
                pin_frac(0.35, p)
            } else if z == 11 {
                pin_frac(0.22, p)
            } else {
                pin_frac(f_p, p)
            }
        }
        HetCellTag::DimepPin | HetCellTag::DimepRim => {
            let p = tag.is_pin();
            if is_steel {
                pin_frac(0.82, p)
            } else if z == 11 {
                pin_frac(0.60, p)
            } else {
                pin_frac(f_p, p)
            }
        }
    }
}

/// Returns `(pin_area_frac, rim_area_frac)` for cutout assembly `kind`.
fn cutout_kind_area_fractions(
    kind: CutoutKind,
    infos: &[CutoutSaInfo],
) -> Result<(f64, f64), String> {
    let info = infos
        .iter()
        .find(|i| i.kind == kind)
        .ok_or_else(|| format!("missing CutoutSaInfo for {kind:?}"))?;
    let p_area = usize_to_f64(info.n_pins) * info.pin_area_cm2;
    let r_area = info.rim_total_area_cm2;
    let tot = p_area + r_area;
    Ok((p_area / tot, r_area / tot))
}

/// Maps a heterogeneous pin/rim tag to its owning [`CutoutKind`], or `None` for `Homog`.
fn cutout_kind_for_tag(tag: HetCellTag) -> Option<CutoutKind> {
    match tag {
        HetCellTag::MoxPin
        | HetCellTag::MoxRim
        | HetCellTag::AxBlPin
        | HetCellTag::AxBlRim => Some(CutoutKind::Mox271),
        HetCellTag::RbPin | HetCellTag::RbRim => Some(CutoutKind::Blanket91),
        HetCellTag::ScpAbsPin | HetCellTag::ScpAbsRim => Some(CutoutKind::Scp31),
        HetCellTag::DimepPin | HetCellTag::DimepRim => Some(CutoutKind::Dimep85),
        HetCellTag::Homog => None,
    }
}

/// Checks that area-weighted pin + rim nuclide densities match the homogenized assembly density
/// to `< 1e-13` relative error for every nuclide in `bundle`.
fn verify_atom_conservation_for_kind(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    infos: &[CutoutSaInfo],
    reg: usize,
    (pin_tag, rim_tag): (HetCellTag, HetCellTag),
) -> Result<f64, String> {
    let Some(info) = infos
        .iter()
        .find(|i| Some(i.kind) == cutout_kind_for_tag(pin_tag))
    else {
        return Ok(0.0);
    };
    let a_pins = usize_to_f64(info.n_pins) * info.pin_area_cm2;
    let a_rim = info.rim_total_area_cm2;
    let a_sa = a_pins + a_rim;
    let f_p = a_pins / a_sa;
    let f_r = a_rim / a_sa;
    let n_na = SodiumFinkLeibowitz::atom_density_b_cm(865.0)
        .map_err(|e| format!("na atom density: {e:?}"))?;
    let mut max_err = 0.0_f64;
    for &zai in &bundle.manifest().nuclide_zais {
        let n_hom = density_for_spx_region_in_bundle(
            reg,
            lut,
            zai,
            &bundle.manifest().nuclide_zais,
            n_na,
            1.0,
        );
        if n_hom <= 0.0 {
            continue;
        }
        let ap = pin_atom_fraction(zai, pin_tag, f_p);
        let ar = pin_atom_fraction(zai, rim_tag, f_p);
        let n_pin = (ap / f_p) * n_hom;
        let n_rim = (ar / f_r) * n_hom;
        let err =
            ((a_pins * n_pin + a_rim * n_rim) - a_sa * n_hom).abs() / (a_sa * n_hom);
        max_err = max_err.max(err);
    }
    if max_err >= 1.0e-13 {
        return Err(format!(
            "pin/rim atom conservation error {max_err:.3e} >= 1e-13"
        ));
    }
    Ok(max_err)
}

/// Verifies atom conservation across all heterogeneous assembly kinds (`IC`/`OC` `MOX`, axial/radial
/// blanket, `SCP` absorber, and `DIMEP` diluent).
fn verify_all_atom_conservation(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    infos: &[CutoutSaInfo],
) -> Result<f64, String> {
    let pairs = [
        (lut.ic_mox, HetCellTag::MoxPin, HetCellTag::MoxRim),
        (lut.oc_mox, HetCellTag::MoxPin, HetCellTag::MoxRim),
        (lut.ax_blanket, HetCellTag::AxBlPin, HetCellTag::AxBlRim),
        (lut.rad_blanket, HetCellTag::RbPin, HetCellTag::RbRim),
        (lut.scp_abs, HetCellTag::ScpAbsPin, HetCellTag::ScpAbsRim),
        (lut.dimep_dil, HetCellTag::DimepPin, HetCellTag::DimepRim),
    ];
    let mut max_err = 0.0_f64;
    for (reg, pt, rt) in pairs {
        max_err = max_err.max(verify_atom_conservation_for_kind(
            bundle,
            lut,
            infos,
            reg,
            (pt, rt),
        )?);
    }
    Ok(max_err)
}

/// Computes atom-conserving nuclide number densities `[atom/(b·cm)]` for a pin, rim, or `Homog`
/// cell at sodium density `rho_na` `[kg/m^3]`.
fn build_pin_rim_densities(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    infos: &[CutoutSaInfo],
    reg: usize,
    tag: HetCellTag,
    rho_na: f64,
) -> Result<Vec<f64>, String> {
    let zais = &bundle.manifest().nuclide_zais;
    let n_na_pure = if rho_na <= 0.0 {
        0.0
    } else {
        SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
            .map_err(|e| format!("na density: {e:?}"))?
    };
    let (f_p, f_r) = match cutout_kind_for_tag(tag) {
        Some(k) => cutout_kind_area_fractions(k, infos)?,
        None => (1.0, 1.0),
    };
    let denom = if tag == HetCellTag::Homog {
        1.0
    } else if tag.is_pin() {
        f_p
    } else {
        f_r
    };
    let mut dens = Vec::with_capacity(zais.len());
    for &zai in zais {
        let n_hom = density_for_spx_region_in_bundle(reg, lut, zai, zais, n_na_pure, 1.0);
        let frac = if tag == HetCellTag::Homog {
            1.0
        } else {
            pin_atom_fraction(zai, tag, f_p)
        };
        dens.push((frac / denom) * n_hom);
    }
    Ok(dens)
}

/// Evaluates Bondarenko macroscopic cross sections for one `(reg, tag, T_eff, T_na, rho_na)` state,
/// applying the Bell–Wigner Dancoff escape cross section on pin cells when `tag` has a chord length.
fn eval_m9_cell_state_xs(
    provider: &BondarenkoXsProvider<'_>,
    lut: SpxRegionIndices,
    infos: &[CutoutSaInfo],
    reg: usize,
    tag: HetCellTag,
    (t_eff, t_na, rho_na): (f64, f64, f64),
) -> Result<MacroXsField, String> {
    let bundle = provider.bundle();
    let m = bundle.manifest();
    let ng = m.num_groups;
    let zais = &m.nuclide_zais;
    let dens = build_pin_rim_densities(bundle, lut, infos, reg, tag, rho_na)?;
    let mut temps = Vec::with_capacity(zais.len());
    for &z in zais {
        let t = if z >= 900_000 || z == 80_160 {
            t_eff
        } else {
            t_na
        };
        temps.push(t);
    }
    let ones = vec![1.0_f64; ng];
    let sph = if tag.is_heterog() {
        Some(ones.as_slice())
    } else {
        None
    };
    let escape_vec = tag.chord_cm().map(|chord| {
        let esc = bundle.escape_xs();
        (0..ng)
            .map(|g| {
                let dancoff = esc.dancoff.get(reg * ng + g).copied().unwrap_or(0.30);
                esc.bell_factor * (1.0 - dancoff).clamp(0.05, 1.0) / chord
            })
            .collect::<Vec<f64>>()
    });
    provider
        .evaluate_cell_macro_xs_with_escape(
            reg,
            zais,
            &dens,
            &temps,
            sph,
            escape_vec.as_deref(),
        )
        .map_err(|e| format!("eval m9 cell xs: {e:?}"))
}

// - structures section                                                               - //

/// Deduplication key caching unique `(region, tag, T_eff, T_na, rho_na)` XS evaluations via
/// exact IEEE-754 bit patterns.
#[derive(PartialEq, Eq, Hash)]
struct CutoutXsKey {
    reg: usize,
    tag: HetCellTag,
    t_eff_bits: u64,
    t_na_bits: u64,
    rho_na_bits: u64,
}

// - functions section                                                                - //

/// Packs per-cell [`MacroXsField`] across the full `PinCutoutHexZMesh` by deduplicating unique
/// material/temperature states and evaluating them in parallel.
fn pack_cutout_macro_xs(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    mesh: &PinCutoutHexZMesh,
    regions_3d: &[usize],
    heterog: bool,
    (t_eff_cells, t_na_cells, rho_na_cells): (&[f64], &[f64], &[f64]),
) -> Result<MacroXsField, String> {
    let provider = BondarenkoXsProvider::new(bundle);
    let m = bundle.manifest();
    let (ng, idel) = (m.num_groups, m.delayed_group_count);
    let n2d = mesh.base_2d().num_cells();
    let n_cells = mesh.num_cells();
    let roles = mesh.base_2d().cell_roles();
    let infos = mesh.base_2d().cutout_infos();
    if regions_3d.len() != n_cells
        || t_eff_cells.len() != n_cells
        || t_na_cells.len() != n_cells
        || rho_na_cells.len() != n_cells
    {
        return Err("m9 XS cell field length mismatch".to_string());
    }
    let mut slot_of: HashMap<CutoutXsKey, usize> = HashMap::new();
    let mut states: Vec<(usize, HetCellTag, (f64, f64, f64))> = Vec::new();
    let mut cell_state = Vec::with_capacity(n_cells);
    for c in 0..n_cells {
        let reg = regions_3d[c];
        let tag = if heterog {
            HetCellTag::from_cell(roles[c % n2d], reg, lut)
        } else {
            HetCellTag::Homog
        };
        let st = (t_eff_cells[c], t_na_cells[c], rho_na_cells[c]);
        let key = CutoutXsKey {
            reg,
            tag,
            t_eff_bits: st.0.to_bits(),
            t_na_bits: st.1.to_bits(),
            rho_na_bits: st.2.to_bits(),
        };
        let next = states.len();
        let slot = *slot_of.entry(key).or_insert_with(|| {
            states.push((reg, tag, st));
            next
        });
        cell_state.push(slot);
    }
    if !validate_index_map(&cell_state, n_cells, states.len()) {
        return Err("m9 cell-to-state map failed C15 total index validation".to_string());
    }
    let state_xs_res: Vec<Result<MacroXsField, String>> = states
        .par_iter()
        .map(|&(reg, tag, st)| eval_m9_cell_state_xs(&provider, lut, infos, reg, tag, st))
        .collect();
    let mut state_xs = Vec::with_capacity(states.len());
    for r in state_xs_res {
        state_xs.push(r?);
    }
    let mut xs = empty_macro_xs_g(n_cells, ng, idel);
    for slot in cell_state {
        append_cell_slice(&mut xs, &state_xs[slot], ng, idel);
    }
    Ok(xs)
}

/// Broadcasts assembly-layer temperatures `[K]` and sodium density `[kg/m^3]` (`[sa * nz + iz]`)
/// onto every 3D cell of `mesh`.
fn fill_sa_cell_temps(
    mesh: &PinCutoutHexZMesh,
    t_eff_sa: &[f64],
    t_na_sa: &[f64],
    rho_na_sa: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = mesh.nz();
    let n_sa = mesh.base_2d().n_assemblies();
    let n2d = mesh.base_2d().num_cells();
    let sa_2d = mesh.base_2d().sa_2d_indptr();
    let n_cells = mesh.num_cells();
    let mut te = vec![0.0_f64; n_cells];
    let mut tn = vec![0.0_f64; n_cells];
    let mut rn = vec![0.0_f64; n_cells];
    for iz in 0..nz {
        let base = iz * n2d;
        for sa in 0..n_sa {
            let node = sa * nz + iz;
            let (f, na, r) = (t_eff_sa[node], t_na_sa[node], rho_na_sa[node]);
            for c2 in sa_2d[sa]..sa_2d[sa + 1] {
                let c3 = base + c2;
                te[c3] = f;
                tn[c3] = na;
                rn[c3] = r;
            }
        }
    }
    (te, tn, rn)
}

/// Sums 3D cutout cell powers `[W]` into assembly-layer nodal powers (`[sa * nz + iz]`).
fn aggregate_sa_layer_powers(
    mesh: &PinCutoutHexZMesh,
    cell_powers_w: &[f64],
) -> Vec<f64> {
    let nz = mesh.nz();
    let n_sa = mesh.base_2d().n_assemblies();
    let n2d = mesh.base_2d().num_cells();
    let sa_2d = mesh.base_2d().sa_2d_indptr();
    let mut p_nodes = vec![0.0_f64; n_sa * nz];
    for iz in 0..nz {
        let base = iz * n2d;
        for sa in 0..n_sa {
            let mut sum = 0.0_f64;
            for c2 in sa_2d[sa]..sa_2d[sa + 1] {
                sum += cell_powers_w[base + c2];
            }
            p_nodes[sa * nz + iz] = sum;
        }
    }
    p_nodes
}

/// Sums Tier 1 uniform-`cph` hex-prism cell powers `[W]` into nodal powers (`[sa * nz + iz]`).
fn aggregate_tier1_sa_layer_powers(
    n_sa: usize,
    cph: usize,
    nz: usize,
    cell_powers_w: &[f64],
) -> Vec<f64> {
    let mut p_nodes = vec![0.0_f64; n_sa * nz];
    for iz in 0..nz {
        for sa in 0..n_sa {
            let start = (iz * n_sa + sa) * cph;
            p_nodes[sa * nz + iz] = cell_powers_w[start..start + cph].iter().sum();
        }
    }
    p_nodes
}

/// Normalizes `phi` to `total_power_w` `[W]` and returns prompt + decay cell powers `[W]`.
fn cell_powers_from_flux(
    op: &MultiGroupOperator,
    phi: &FluxVec,
    vols: &[f64],
    total_power_w: f64,
) -> Result<Vec<f64>, String> {
    let phi_p = normalize_power(op, phi, total_power_w)
        .map_err(|e| format!("norm pwr: {e:?}"))?;
    let (qp, qd) = op
        .cell_prompt_and_decay_power(&phi_p.0)
        .map_err(|e| format!("q power: {e:?}"))?;
    Ok(qp
        .iter()
        .zip(&qd)
        .zip(vols)
        .map(|((&p, &d), &v)| (p + d) * v)
        .collect())
}

/// Computes normalized per-pin power factors for `sa_idx` by combining bundle ring form factors
/// with a clamped hex-neighbor power-gradient tilt (`[0.65, 1.35]`).
fn build_cluster_pin_factors(
    map: &CoreMap,
    bundle: &NuclearDataBundle,
    sa_power_w: &[f64],
    sa_idx: usize,
    graph: &SubchannelGraph,
    qr_map: &HashMap<(i32, i32), usize>,
) -> Vec<f64> {
    let sa = &map.assemblies[sa_idx];
    let p_sa = sa_power_w[sa_idx].max(1.0);
    let dirs = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];
    let sqrt3_half = 0.5 * 3.0_f64.sqrt();
    let (mut gx, mut gy) = (0.0_f64, 0.0_f64);
    for (dq, dr) in dirs {
        if let Some(&nbr) = qr_map.get(&(sa.q + dq, sa.r + dr)) {
            let ux = f64::from(dq) + 0.5 * f64::from(dr);
            let uy = sqrt3_half * f64::from(dr);
            let rel = ((sa_power_w[nbr] - p_sa) / p_sa).clamp(-0.6, 0.6);
            gx += rel * ux / 3.0;
            gy += rel * uy / 3.0;
        }
    }
    let reg_idx = bundle
        .manifest()
        .region_ids
        .iter()
        .position(|r| r == &sa.region_id);
    let form_opt = reg_idx.and_then(|ri| bundle.pin_form_factors(ri));
    let half_flat = 0.5 * graph.bundle.d_flat_in_m;
    let mut factors: Vec<f64> = (0..graph.n_pins)
        .map(|p| {
            let base_f = form_opt
                .and_then(|ff| ff.get(graph.pin_ring_major_index(p)).copied())
                .unwrap_or(1.0);
            let xr = graph.pin_x_m[p] / half_flat;
            let yr = graph.pin_y_m[p] / half_flat;
            base_f * (1.0 + 0.25 * (gx * xr + gy * yr)).clamp(0.65, 1.35)
        })
        .collect();
    let f_mean = factors.iter().sum::<f64>() / usize_to_f64(graph.n_pins);
    for v in &mut factors {
        *v /= f_mean;
    }
    factors
}

/// Builds a 271-pin `MOX` [`SubchannelAssemblySpec`] for `IC` or `OC` enrichment and orifice zone.
fn build_mox_subchannel_spec(
    zone: AssemblyZone,
    orifice_zone: usize,
    graph: SubchannelGraph,
    dz_m: Vec<f64>,
    pin_mesh: RadialMesh,
) -> SubchannelAssemblySpec {
    let fuel = if zone == AssemblyZone::InnerCoreMox {
        MoxFuelSpec::superphenix_ic()
    } else {
        MoxFuelSpec {
            pu_frac_y: 0.19,
            ..MoxFuelSpec::superphenix_ic()
        }
    };
    SubchannelAssemblySpec {
        graph,
        dz_m,
        k_orif_inlet: spx_orifice_loss_k(orifice_zone),
        boiling_margin_k: 10.0,
        pin_mesh,
        fuel,
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        nusselt: NusseltModel::SchadModified,
    }
}

// - structures section                                                               - //

/// Reference Tier 1 isothermal `k_eff`, nodal powers/temperatures, reconstructed pin powers, and
/// Tier 2a subchannel solutions for cluster parity comparisons.
struct Tier1ClusterRef {
    k_tier1_iso: f64,
    p_sa_layers_w: Vec<f64>,
    t_eff_sa: Vec<f64>,
    t_na_sa: Vec<f64>,
    rho_na_sa: Vec<f64>,
    t1_pin_pwrs: HashMap<usize, Vec<f64>>,
    t2a_sols: HashMap<usize, SubchannelAssemblySolution>,
}

/// Shared bundle, geometry, `TH` model, and cluster metadata passed into Tier 1 reference builds.
struct Tier1BuildCtx<'a> {
    bundle: &'a NuclearDataBundle,
    map: &'a CoreMap,
    lut: SpxRegionIndices,
    params: M9RunParams,
    scp_ins: f64,
    dz_m: &'a [f64],
    th_model: &'a MultiChannelThModel,
    mox_graph: &'a SubchannelGraph,
    pin_mesh: &'a RadialMesh,
    cluster_sas: &'a [(usize, CutoutKind)],
}

// - functions section                                                                - //

/// Solves the isothermal (`900 K` fuel / `720 K` sodium) Tier 1 `Tri(1)` reference eigenvalue
/// problem and returns `(k_eff, sa_layer_powers_w)`.
fn solve_tier1_isothermal_power(
    tctx: &Tier1BuildCtx<'_>,
    h_mesh: &atome_mesh::HexZMesh,
    h_regs: &[usize],
    backend: &mut ComputeBackend,
) -> Result<(f64, Vec<f64>), String> {
    let ng = tctx.bundle.manifest().num_groups;
    let idel = tctx.bundle.manifest().delayed_group_count;
    let pattern =
        MeshSparsityPattern::build(h_mesh).map_err(|e| format!("t1 pat: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let n_hex = tctx.map.assemblies.len();
    let nz = h_mesh.nz();
    let n_nodes = n_hex * nz;
    let rho_iso = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na rho: {e:?}"))?;
    let provider = BondarenkoXsProvider::new(tctx.bundle);
    let cph = h_mesh.base_2d().cells_per_hex();
    let mut states: Vec<(usize, (f64, f64, f64))> = Vec::new();
    let mut slot_of: HashMap<(usize, u64, u64, u64), usize> = HashMap::new();
    let mut col_state = Vec::with_capacity(n_nodes);
    for sa in 0..n_hex {
        for iz in 0..nz {
            let reg = h_regs[(iz * n_hex + sa) * cph];
            let st = (900.0_f64, 720.0_f64, rho_iso);
            let key = (reg, st.0.to_bits(), st.1.to_bits(), st.2.to_bits());
            let next = states.len();
            let s = *slot_of.entry(key).or_insert_with(|| {
                states.push((reg, st));
                next
            });
            col_state.push(s);
        }
    }
    let state_xs: Vec<MacroXsField> = states
        .par_iter()
        .map(|&(reg, st)| {
            eval_m9_cell_state_xs(&provider, tctx.lut, &[], reg, HetCellTag::Homog, st)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut xs = empty_macro_xs_g(h_mesh.num_cells(), ng, idel);
    for iz in 0..nz {
        for sa in 0..n_hex {
            let src = &state_xs[col_state[sa * nz + iz]];
            for _ in 0..cph {
                append_cell_slice(&mut xs, src, ng, idel);
            }
        }
    }
    let op = MultiGroupOperator::assemble_with_pattern(
        neut.mode,
        h_mesh,
        &xs,
        neut.config.precond,
        &pattern,
    )
    .map_err(|e| format!("t1 op: {e:?}"))?;
    let cmfd_cfg = CmfdConfig {
        spatial_block: cph,
        ..CmfdConfig::default()
    };
    let eig = backend.solve_eigen_cmfd(
        h_mesh,
        &xs,
        &op,
        &neut.config,
        &cmfd_cfg,
        &tctx.params.tol,
        None,
    )?;
    let cell_pwr =
        cell_powers_from_flux(&op, &eig.solution.flux, h_mesh.cell_volumes(), 3.0e9)?;
    Ok((
        eig.solution.keff,
        aggregate_tier1_sa_layer_powers(n_hex, cph, nz, &cell_pwr),
    ))
}

/// Solves the full Tier 1 coupled baseline and Tier 2a subchannel reference on the cluster `MOX`
/// assemblies for parity comparison against Tier 3.
fn solve_tier1_cluster_reference(
    tctx: &Tier1BuildCtx<'_>,
    backend: &mut ComputeBackend,
) -> Result<Tier1ClusterRef, String> {
    let ng = tctx.bundle.manifest().num_groups;
    let nz_segs = atome_kernel::axial::axial_zone_layers(tctx.params.nz)
        .ok_or_else(|| format!("invalid nz={}", tctx.params.nz))?;
    let (h_mesh, _, h_regs) = build_spx_hex_z_mesh(
        tctx.map,
        HexSubdivision::Tri(1),
        nz_segs,
        ng,
        tctx.lut,
        (tctx.scp_ins, tctx.scp_ins, 0.0),
    )?;
    let (k_tier1_iso, p_nodes) =
        solve_tier1_isothermal_power(tctx, &h_mesh, &h_regs, backend)?;
    let n_hex = tctx.map.assemblies.len();
    let nz = h_mesh.nz();
    let bc = atome_data::CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_hex],
        mdot_core: KgPerS::new(16_400.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0; 2],
    };
    let th = tctx
        .th_model
        .solve_steady(&p_nodes, &bc)
        .map_err(|e| format!("t1 th: {e:?}"))?;
    let sa_power_w: Vec<f64> = (0..n_hex)
        .map(|sa| p_nodes[sa * nz..(sa + 1) * nz].iter().sum())
        .collect();
    let mut qr_map = HashMap::with_capacity(n_hex);
    for (idx, a) in tctx.map.assemblies.iter().enumerate() {
        qr_map.insert((a.q, a.r), idx);
    }
    let mut sub_cfg = SubchannelConfig::default();
    sub_cfg.pin_cfg.check_melt = false;
    let mut t1_pin_pwrs = HashMap::new();
    let mut t2a_sols = HashMap::new();
    for &(sa_idx, kind) in tctx.cluster_sas {
        if kind != CutoutKind::Mox271 {
            continue;
        }
        let factors = build_cluster_pin_factors(
            tctx.map,
            tctx.bundle,
            &sa_power_w,
            sa_idx,
            tctx.mox_graph,
            &qr_map,
        );
        let n_pins = tctx.mox_graph.n_pins;
        let mut p_flat = vec![0.0_f64; n_pins * nz];
        for p in 0..n_pins {
            for iz in 0..nz {
                p_flat[p * nz + iz] =
                    (p_nodes[sa_idx * nz + iz] / usize_to_f64(n_pins)) * factors[p];
            }
        }
        let sa = &tctx.map.assemblies[sa_idx];
        let spec = build_mox_subchannel_spec(
            sa.zone,
            sa.orifice_zone,
            tctx.mox_graph.clone(),
            tctx.dz_m.to_vec(),
            tctx.pin_mesh.clone(),
        );
        let sol = solve_subchannel_assembly_steady(
            &spec,
            &p_flat,
            th.mdot_ch[sa_idx].get(),
            668.15,
            2.0e5,
            &sub_cfg,
        )
        .map_err(|e| format!("t2a subchannel SA {sa_idx}: {e:?}"))?;
        if sol.energy_balance_rel_err >= 1.0e-12 {
            return Err(format!(
                "Tier 2a enthalpy balance error {:.3e} >= 1e-12",
                sol.energy_balance_rel_err
            ));
        }
        t1_pin_pwrs.insert(sa_idx, p_flat);
        t2a_sols.insert(sa_idx, sol);
    }
    Ok(Tier1ClusterRef {
        k_tier1_iso,
        p_sa_layers_w: p_nodes,
        t_eff_sa: th.t_eff.iter().map(|t| t.get()).collect(),
        t_na_sa: th.t_na.iter().map(|t| t.get()).collect(),
        rho_na_sa: th
            .t_na
            .iter()
            .map(|t| SodiumFinkLeibowitz.density(*t, bc.p_out).unwrap_or(865.0))
            .collect(),
        t1_pin_pwrs,
        t2a_sols,
    })
}

/// Verifies every explicit `Mox271` cutout pin centroid matches its `SubchannelGraph` pin position
/// within `1e-3 cm` (`10 µm`).
fn check_pin_coord_alignment(
    mesh: &PinCutoutHexZMesh,
    map: &CoreMap,
    mox_graph: &SubchannelGraph,
) -> Result<(), String> {
    let base = mesh.base_2d();
    for info in base.cutout_infos() {
        if info.kind != CutoutKind::Mox271 {
            continue;
        }
        let pitch_cm = map.pitch_cold_cm;
        let side = pitch_cm / 3.0_f64.sqrt();
        let sa_cx = 1.5 * side * f64::from(info.coord.q);
        let sa_cy = pitch_cm * (f64::from(info.coord.r) + 0.5 * f64::from(info.coord.q));
        for p in 0..info.n_pins {
            let cen = base.cell_centroids()[info.cell_2d_start + p];
            let gx = sa_cx + mox_graph.pin_x_m[p] * 100.0;
            let gy = sa_cy + mox_graph.pin_y_m[p] * 100.0;
            if (cen[0] - gx).hypot(cen[1] - gy) > 1.0e-3 {
                return Err(format!(
                    "pin {p} coordinate mismatch in SA {} ({},{})",
                    info.sa_idx, info.coord.q, info.coord.r
                ));
            }
        }
    }
    Ok(())
}

/// Extracts explicit `Mox271` pin powers `[W]` in `[p * nz + iz]` order for `sa_idx` and enforces
/// `< 1e-13` relative pin-to-SA power conservation.
fn extract_cutout_mox_pin_powers(
    mesh: &PinCutoutHexZMesh,
    sa_idx: usize,
    n_pins: usize,
    cell_powers_w: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let nz = mesh.nz();
    let mut p_flat = vec![0.0_f64; n_pins * nz];
    let mut sum_pins = 0.0_f64;
    let mut sum_sa = 0.0_f64;
    for iz in 0..nz {
        let (s, e) = mesh
            .sa_cell_range_3d(iz, sa_idx)
            .map_err(|er| format!("sa_cell_range_3d: {er:?}"))?;
        sum_sa += cell_powers_w[s..e].iter().sum::<f64>();
        for p in 0..n_pins {
            let c3 = mesh
                .pin_cell_3d(iz, sa_idx, p)
                .map_err(|er| format!("pin_cell_3d: {er:?}"))?;
            let pw = cell_powers_w[c3];
            p_flat[p * nz + iz] = pw;
            sum_pins += pw;
        }
    }
    let rel_err = if sum_sa > 1.0 {
        (sum_pins - sum_sa).abs() / sum_sa
    } else {
        (sum_pins - sum_sa).abs()
    };
    if rel_err >= 1.0e-13 {
        return Err(format!(
            "SA {sa_idx} pin-power conservation error {rel_err:.3e} >= 1e-13"
        ));
    }
    Ok((p_flat, rel_err))
}

/// Under-relaxes pin fuel/sodium temperatures and perimeter-averaged rim sodium temperatures
/// `[K]` from a `SubchannelAssemblySolution` back into 3D cutout arrays with factor `omega`,
/// returning `(max_dt_fuel, max_dt_na)` `[K]`.
fn apply_cutout_subchannel_feedback(
    mesh: &PinCutoutHexZMesh,
    sa_idx: usize,
    sol: &SubchannelAssemblySolution,
    mox_graph: &SubchannelGraph,
    omega: f64,
    (te, tn, rn): (&mut [f64], &mut [f64], &mut [f64]),
) -> Result<(f64, f64), String> {
    let nz = mesh.nz();
    let n2d = mesh.base_2d().num_cells();
    let n_pins = mox_graph.n_pins;
    let p_out = Pascal::new(2.0e5);
    let mut max_dtf = 0.0_f64;
    let mut max_dtna = 0.0_f64;
    for p in 0..n_pins {
        for iz in 0..nz {
            let c3 = mesh
                .pin_cell_3d(iz, sa_idx, p)
                .map_err(|e| format!("fb pin_cell_3d: {e:?}"))?;
            let idx = p * nz + iz;
            let tf_new = sol.t_fuel_avg_pin_k[idx];
            let tn_new = sol.t_na_pin_k[idx];
            let tf_upd = omega * tf_new + (1.0 - omega) * te[c3];
            let tn_upd = omega * tn_new + (1.0 - omega) * tn[c3];
            max_dtf = max_dtf.max((tf_new - te[c3]).abs());
            max_dtna = max_dtna.max((tn_new - tn[c3]).abs());
            te[c3] = tf_upd;
            tn[c3] = tn_upd;
            rn[c3] = SodiumFinkLeibowitz
                .density(Kelvin::new(tn_upd), p_out)
                .map_err(|e| format!("fb na density: {e:?}"))?;
        }
    }
    let info = mesh
        .base_2d()
        .cutout_for_sa(sa_idx)
        .ok_or_else(|| format!("missing cutout info for SA {sa_idx}"))?;
    let rim_start = info.cell_2d_start + info.n_pins;
    let rim_end = rim_start + info.n_rim;
    let n_perim = usize_to_f64((mox_graph.n_sub - mox_graph.n_interior).max(1));
    for iz in 0..nz {
        let mut t_perim = 0.0_f64;
        for sc in mox_graph.n_interior..mox_graph.n_sub {
            t_perim += sol.t_na_sub_k[sc * nz + iz];
        }
        t_perim /= n_perim;
        let base = iz * n2d;
        for c2 in rim_start..rim_end {
            let c3 = base + c2;
            let tn_upd = omega * t_perim + (1.0 - omega) * tn[c3];
            tn[c3] = tn_upd;
            rn[c3] = SodiumFinkLeibowitz
                .density(Kelvin::new(tn_upd), p_out)
                .map_err(|e| format!("rim na density: {e:?}"))?;
        }
    }
    Ok((max_dtf, max_dtna))
}

// - structures section                                                               - //

/// Shared data passed when exporting per-cluster `M9` parity CSVs and publication SVGs.
struct M9SvgsCtx<'a> {
    out_dir: &'a Path,
    cid: &'a str,
    clabel: &'a str,
    mesh: &'a PinCutoutHexZMesh,
    map: &'a CoreMap,
    iz_plot: usize,
    t1_ref: &'a Tier1ClusterRef,
    t3_hom_pwr: &'a [f64],
    t3_het_flux: &'a FluxVec,
    t3_het_pwr: &'a [f64],
    ng: usize,
}

// - functions section                                                                - //

/// Sums non-negative `SP3` scalar flux `phi_0 = u_0 - 2 u_2` over all energy groups for cell `c3`.
fn cell_total_scalar_flux(flux: &FluxVec, n_cells: usize, ng: usize, c3: usize) -> f64 {
    (0..ng)
        .map(|g| {
            let row = (g * n_cells + c3) * 2;
            (flux.0[row] - 2.0 * flux.0[row + 1]).max(0.0)
        })
        .sum()
}

// - structures section                                                               - //

/// Extracted 2D mid-plane field arrays, radial transect bins, and pin-power parity metrics for one
/// `M9` cutout cluster.
struct ClusterParityFields {
    reg_outline: Vec<usize>,
    flux_vals: Vec<f64>,
    pin_pwr_vals: Vec<f64>,
    pin_res_vals: Vec<f64>,
    bin_sum: Vec<[f64; 3]>,
    bin_cnt: Vec<usize>,
    rms_pct: f64,
    max_diff_pct: f64,
}

// - constants section                                                                - //

/// Number of radial bins in the `M9` cluster transect plot.
const TRANSECT_BINS: usize = 28;
/// Outer radial cutoff `[cm]` measured from the central `SCP` assembly for the transect plot.
const TRANSECT_R_MAX_CM: f64 = 30.0;
/// Area ratio converting homogenized `MOX-271` cell power to equivalent pin linear power.
const MOX271_HOMOG_AREA_SCALE: f64 = (17.90 * 17.90) / (271.0 * 0.980 * 0.980);

// - functions section                                                                - //

/// Accumulate `[tier1, tier3_homog, tier3_het]` pin linear powers (`W/cm`) into a radial bin.
fn accumulate_transect_bin(
    bin_sum: &mut [[f64; 3]],
    bin_cnt: &mut [usize],
    dist_cm: f64,
    lin_t1: f64,
    lin_hom: f64,
    lin_het: f64,
) {
    let n_bins = bin_cnt.len();
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "non-negative radial bin fraction floor clamped by if bi < n_bins"
    )]
    let bi = ((dist_cm / TRANSECT_R_MAX_CM) * usize_to_f64(n_bins)).floor() as usize;
    if bi < n_bins {
        bin_sum[bi][0] += lin_t1;
        bin_sum[bi][1] += lin_hom;
        bin_sum[bi][2] += lin_het;
        bin_cnt[bi] += 1;
    }
}

/// Per-SA multiplier folding homogenized MOX rim power (`60` non-pin cells) onto `271` pins so SA power is conserved.
fn compute_hom_sa_pin_scale(
    base: &PinCutoutHex2dMesh,
    orig_cells: &[usize],
    t3_hom_pwr: &[f64],
    iz_plot: usize,
) -> HashMap<usize, f64> {
    let n2d = base.num_cells();
    let mut totals: HashMap<usize, (f64, f64)> = HashMap::new();
    for &c2 in orig_cells {
        let c3 = iz_plot * n2d + c2;
        match base.cell_roles()[c2] {
            CutoutCellRole::Pin {
                sa_idx,
                kind: CutoutKind::Mox271,
                ..
            } => {
                let entry = totals.entry(sa_idx).or_insert((0.0, 0.0));
                entry.0 += t3_hom_pwr[c3];
                entry.1 += t3_hom_pwr[c3];
            }
            CutoutCellRole::Rim { sa_idx, .. } => {
                let entry = totals.entry(sa_idx).or_insert((0.0, 0.0));
                entry.1 += t3_hom_pwr[c3];
            }
            CutoutCellRole::Pin { .. } | CutoutCellRole::BackgroundHomog => {}
        }
    }
    totals
        .into_iter()
        .filter_map(|(sa_idx, (pin_sum, sa_sum))| {
            (pin_sum > 0.0).then_some((sa_idx, sa_sum / pin_sum))
        })
        .collect()
}

/// Write `m9_<cid>_radial_transect.svg` from binned azimuthal-mean pin linear power curves.
fn write_radial_transect_svg(
    out_path: &Path,
    bin_sum: &[[f64; 3]],
    bin_cnt: &[usize],
) -> Result<(), String> {
    let n_bins = bin_cnt.len();
    let mut s_t1 = Vec::with_capacity(n_bins);
    let mut s_hom = Vec::with_capacity(n_bins);
    let mut s_het = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        if bin_cnt[b] == 0 {
            continue;
        }
        let r = (usize_to_f64(b) + 0.5) * (TRANSECT_R_MAX_CM / usize_to_f64(n_bins));
        let cnt = usize_to_f64(bin_cnt[b]);
        s_t1.push((r, bin_sum[b][0] / cnt));
        s_hom.push((r, bin_sum[b][1] / cnt));
        s_het.push((r, bin_sum[b][2] / cnt));
    }
    write_multi_line_chart_svg(
        out_path,
        "Azimuthal-Mean MOX Pin Linear Power vs. Distance from SCP Axis",
        "Radial Distance from Central SCP Axis r [cm]",
        "Mean Pin Linear Power q' [W/cm]",
        &[
            LineSeriesSpec {
                label: "Tier 1 Reconstructed",
                color: SERIES_COLORS[2],
                points: &s_t1,
            },
            LineSeriesSpec {
                label: "Tier 3 Homog. XS",
                color: SERIES_COLORS[1],
                points: &s_hom,
            },
            LineSeriesSpec {
                label: "Tier 3 Het. + Direct TH",
                color: SERIES_COLORS[0],
                points: &s_het,
            },
        ],
    )
    .map_err(|e| format!("svg transect: {e}"))
}

/// Writes `m9_<cid>_pin_parity.csv` and collects 2D plot fields, radial transect bins, and
/// `(rms_pct, max_diff_pct)` pin-power parity statistics on plane `sctx.iz_plot`.
#[allow(
    clippy::too_many_lines,
    reason = "cluster parity field collector slightly exceeds 120 lines after 80-col wrapping"
)]
fn collect_cluster_parity_fields(
    sctx: &M9SvgsCtx<'_>,
    orig_cells: &[usize],
) -> Result<ClusterParityFields, String> {
    let base = sctx.mesh.base_2d();
    let n2d = base.num_cells();
    let nz = sctx.mesh.nz();
    let dz_plot_cm =
        sctx.mesh.z_edges()[sctx.iz_plot + 1] - sctx.mesh.z_edges()[sctx.iz_plot];
    let n_sub = orig_cells.len();
    let hom_sa_scale =
        compute_hom_sa_pin_scale(base, orig_cells, sctx.t3_hom_pwr, sctx.iz_plot);
    let (mut reg_outline, mut flux_vals, mut pin_pwr_vals, mut pin_res_vals) = (
        Vec::with_capacity(n_sub),
        Vec::with_capacity(n_sub),
        Vec::with_capacity(n_sub),
        Vec::with_capacity(n_sub),
    );
    let center_sa = base
        .cutout_infos()
        .iter()
        .find(|i| i.kind == CutoutKind::Scp31)
        .map_or(AxialCoord { q: 0, r: 0 }, |i| i.coord);
    let side = sctx.map.pitch_cold_cm / 3.0_f64.sqrt();
    let cx0 = 1.5 * side * f64::from(center_sa.q);
    let cy0 =
        sctx.map.pitch_cold_cm * (f64::from(center_sa.r) + 0.5 * f64::from(center_sa.q));
    let mut bin_sum = vec![[0.0_f64; 3]; TRANSECT_BINS];
    let mut bin_cnt = vec![0_usize; TRANSECT_BINS];
    let (mut sq_diff_sum, mut max_diff_pct, mut n_cmp_pins) = (0.0_f64, 0.0_f64, 0_usize);
    let mut f_parity =
        fs::File::create(sctx.out_dir.join(format!("m9_{}_pin_parity.csv", sctx.cid)))
            .map_err(|e| format!("create pin_parity: {e}"))?;
    writeln!(
        f_parity,
        "sa_index,pin_idx,iz,r_from_scp_cm,t1_recon_w,t3_homog_w,t3_het_w,diff_het_vs_t1_pct"
    )
    .map_err(|e| format!("hdr pin_parity: {e}"))?;

    for &c2 in orig_cells {
        let c3 = sctx.iz_plot * n2d + c2;
        flux_vals.push(cell_total_scalar_flux(
            sctx.t3_het_flux,
            sctx.mesh.num_cells(),
            sctx.ng,
            c3,
        ));
        match base.cell_roles()[c2] {
            CutoutCellRole::Pin {
                sa_idx,
                pin_idx,
                kind,
            } => {
                reg_outline.push(sa_idx);
                if kind == CutoutKind::Mox271 {
                    let p_t3 = sctx.t3_het_pwr[c3];
                    let p_hom = sctx.t3_hom_pwr[c3]
                        * hom_sa_scale.get(&sa_idx).copied().unwrap_or(1.0);
                    let p_t1 = sctx
                        .t1_ref
                        .t1_pin_pwrs
                        .get(&sa_idx)
                        .map_or(p_t3, |v| v[pin_idx * nz + sctx.iz_plot]);
                    let lin_w_cm = p_t3 / dz_plot_cm;
                    let diff_pct = if p_t1 > 1.0e-6 {
                        (p_t3 - p_t1) / p_t1 * 100.0
                    } else {
                        0.0
                    };
                    pin_pwr_vals.push(lin_w_cm);
                    pin_res_vals.push(diff_pct);
                    sq_diff_sum += diff_pct * diff_pct;
                    max_diff_pct = max_diff_pct.max(diff_pct.abs());
                    n_cmp_pins += 1;

                    let cen = base.cell_centroids()[c2];
                    let dist = (cen[0] - cx0).hypot(cen[1] - cy0);
                    accumulate_transect_bin(
                        &mut bin_sum,
                        &mut bin_cnt,
                        dist,
                        p_t1 / dz_plot_cm,
                        p_hom / dz_plot_cm,
                        lin_w_cm,
                    );
                    writeln!(
                        f_parity,
                        "{sa_idx},{pin_idx},{},{dist:.4},{p_t1:.6},{p_hom:.6},{p_t3:.6},{diff_pct:.5}",
                        sctx.iz_plot
                    )
                    .map_err(|e| format!("row pin_parity: {e}"))?;
                } else {
                    pin_pwr_vals.push(f64::NAN);
                    pin_res_vals.push(f64::NAN);
                }
            }
            CutoutCellRole::Rim { sa_idx, .. } => {
                reg_outline.push(sa_idx);
                pin_pwr_vals.push(f64::NAN);
                pin_res_vals.push(f64::NAN);
            }
            CutoutCellRole::BackgroundHomog => {
                reg_outline.push(usize::MAX);
                pin_pwr_vals.push(f64::NAN);
                pin_res_vals.push(f64::NAN);
            }
        }
    }
    let rms_pct = if n_cmp_pins > 0 {
        (sq_diff_sum / usize_to_f64(n_cmp_pins)).sqrt()
    } else {
        0.0
    };
    Ok(ClusterParityFields {
        reg_outline,
        flux_vals,
        pin_pwr_vals,
        pin_res_vals,
        bin_sum,
        bin_cnt,
        rms_pct,
        max_diff_pct,
    })
}

/// Extracts the 7-SA cluster polygon subset, writes `m9_<cid>_pin_parity.csv` and all 4 cluster
/// SVGs, and returns `(pin_rms_diff_pct, pin_max_diff_pct)`.
fn export_cluster_pin_parity_and_svgs(
    sctx: &M9SvgsCtx<'_>,
) -> Result<(f64, f64), String> {
    let base = sctx.mesh.base_2d();
    let cluster_set: std::collections::HashSet<usize> =
        base.cutout_infos().iter().map(|i| i.sa_idx).collect();
    let (pts, offsets, verts, orig_cells) = base
        .extract_cell_subset_polygons(|c| match base.cell_roles()[c] {
            CutoutCellRole::Pin { sa_idx, .. } | CutoutCellRole::Rim { sa_idx, .. } => {
                cluster_set.contains(&sa_idx)
            }
            CutoutCellRole::BackgroundHomog => false,
        })
        .map_err(|e| format!("extract subset: {e:?}"))?;
    let pf = collect_cluster_parity_fields(sctx, &orig_cells)?;
    let poly_mesh = MixedPolygonMesh2d {
        points_2d: &pts,
        cell_vert_offsets: &offsets,
        cell_vertices: &verts,
    };
    write_cluster_svgs(
        sctx,
        sctx.mesh.nz(),
        &poly_mesh,
        &pf.reg_outline,
        &pf.flux_vals,
        &pf.pin_pwr_vals,
        &pf.pin_res_vals,
        (&pf.bin_sum, &pf.bin_cnt),
    )?;
    Ok((pf.rms_pct, pf.max_diff_pct))
}

/// Builds centered `SCP` and `DIMEP` overlay labels for non-fuel assemblies in the cutout cluster.
fn build_nonfuel_cutout_labels(sctx: &M9SvgsCtx<'_>) -> Vec<PolygonLabel<'static>> {
    let side = sctx.map.pitch_cold_cm / 3.0_f64.sqrt();
    sctx.mesh
        .base_2d()
        .cutout_infos()
        .iter()
        .filter_map(|info| {
            let text = match info.kind {
                CutoutKind::Scp31 => "SCP",
                CutoutKind::Dimep85 => "DIMEP",
                _ => return None,
            };
            let cx = 1.5 * side * f64::from(info.coord.q);
            let cy = sctx.map.pitch_cold_cm
                * (f64::from(info.coord.r) + 0.5 * f64::from(info.coord.q));
            Some(PolygonLabel { x: cx, y: cy, text })
        })
        .collect()
}

/// Writes the four publication SVGs (flux map, pin power, residual, radial transect) for one
/// `M9` cluster.
#[allow(
    clippy::too_many_arguments,
    reason = "exports the 4 publication SVGs for one M9 cutout cluster"
)]
fn write_cluster_svgs(
    sctx: &M9SvgsCtx<'_>,
    nz: usize,
    poly_mesh: &MixedPolygonMesh2d<'_>,
    reg_outline: &[usize],
    flux_vals: &[f64],
    pin_pwr_vals: &[f64],
    pin_res_vals: &[f64],
    (bin_sum, bin_cnt): (&[[f64; 3]], &[usize]),
) -> Result<(), String> {
    let finite_pwrs: Vec<f64> = pin_pwr_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let pwr_range = quantile_lower_range(&finite_pwrs, 0.05).ok();
    let sub_flux = format!(
        "{} · Plane z={}/{} ({}G)",
        sctx.clabel,
        sctx.iz_plot + 1,
        nz,
        sctx.ng
    );
    write_mixed_polygon_heatmap_svg(
        &sctx.out_dir.join(format!("m9_{}_flux_map.svg", sctx.cid)),
        poly_mesh,
        flux_vals,
        Some(reg_outline),
        &HeatmapSpec {
            title: "Tier 3 Explicit Pin Total Scalar Flux",
            subtitle: &sub_flux,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "φ_{0} [a.u.]",
            colormap: ColorMap::Viridis,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("svg flux: {e}"))?;

    let nonfuel_labels = build_nonfuel_cutout_labels(sctx);

    write_mixed_polygon_heatmap_svg_annotated(
        &sctx
            .out_dir
            .join(format!("m9_{}_pin_power_map.svg", sctx.cid)),
        poly_mesh,
        pin_pwr_vals,
        Some(reg_outline),
        pwr_range,
        &nonfuel_labels,
        &HeatmapSpec {
            title: "Tier 3 Coupled MOX Pin Linear Power",
            subtitle: &sub_flux,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "q' [W/cm]",
            colormap: ColorMap::Inferno,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("svg pin_power: {e}"))?;

    let res_abs_max = pin_res_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
        .max(1.0);
    write_mixed_polygon_heatmap_svg_annotated(
        &sctx
            .out_dir
            .join(format!("m9_{}_pin_residual_map.svg", sctx.cid)),
        poly_mesh,
        pin_res_vals,
        Some(reg_outline),
        Some((-res_abs_max, res_abs_max)),
        &nonfuel_labels,
        &HeatmapSpec {
            title: "Tier 3 Heterog. vs. Tier 1 Recon Pin Difference",
            subtitle: &sub_flux,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "ΔP/P_{T1} [%]",
            colormap: ColorMap::RdBu,
            show_cell_edges: false,
        },
    )
    .map_err(|e| format!("svg pin_res: {e}"))?;

    write_radial_transect_svg(
        &sctx
            .out_dir
            .join(format!("m9_{}_radial_transect.svg", sctx.cid)),
        bin_sum,
        bin_cnt,
    )
}

/// Runs the full `Tier 1 -> Tier 3 Homog -> Tier 3 Het + Direct TH` Picard pipeline for one 7-SA
/// cutout cluster and exports its pin-parity CSV and four publication SVGs.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "sequential Tier 1 -> Tier 3 Homog -> Tier 3 Het + Direct TH Picard pipeline per cluster"
)]
fn run_m9_cluster(
    preset: CutoutClusterPreset,
    (cid, clabel): (&str, &str),
    opts: &PinCutoutOpts,
    setup: &SpxSetup,
    lut: SpxRegionIndices,
    params: M9RunParams,
    out_dir: &Path,
    backend: &mut ComputeBackend,
) -> Result<CutoutClusterSummary, String> {
    let t_cl = Instant::now();
    let ng = setup.bundle.manifest().num_groups;
    let cluster_sas = build_spx_cutout_cluster(&setup.map, preset)
        .map_err(|e| format!("cluster {cid}: {e:?}"))?;
    let nz_segs = atome_kernel::axial::axial_zone_layers(params.nz)
        .ok_or_else(|| format!("invalid nz={}", params.nz))?;
    let (z_edges, ax_kinds) = build_superphenix_axial_z_edges(
        nz_segs.0, nz_segs.1, nz_segs.2, nz_segs.3, nz_segs.4,
    );
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();

    let mut th_cfg = ThModelConfig::default();
    th_cfg.pin_cfg.check_melt = false;
    let th_model = build_spx_core_channels(
        &setup.map,
        &dz_m,
        params.pin_shells.0,
        params.pin_shells.1,
        10.0,
        th_cfg,
    )
    .map_err(|e| format!("m9 core th_model: {e:?}"))?;
    let mox_graph = SubchannelGraph::superphenix_mox_271()
        .map_err(|e| format!("mox graph: {e:?}"))?;
    let pin_mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(
        params.pin_shells.0,
        params.pin_shells.1,
    ))
    .map_err(|e| format!("mox pin mesh: {e:?}"))?;

    // Stage 1: Tier 1 / Tier 2a Reference
    let t1_ctx = Tier1BuildCtx {
        bundle: &setup.bundle,
        map: &setup.map,
        lut,
        params,
        scp_ins: opts.scp_ins,
        dz_m: &dz_m,
        th_model: &th_model,
        mox_graph: &mox_graph,
        pin_mesh: &pin_mesh,
        cluster_sas: &cluster_sas,
    };
    let t1_ref = solve_tier1_cluster_reference(&t1_ctx, backend)?;

    // Build Tier 3 PinCutoutHex2dMesh + PinCutoutHexZMesh
    let coords: Vec<AxialCoord> = setup
        .map
        .assemblies
        .iter()
        .map(|a| AxialCoord { q: a.q, r: a.r })
        .collect();
    let regs_2d: Vec<usize> = setup
        .map
        .assemblies
        .iter()
        .map(|a| match a.zone {
            AssemblyZone::InnerCoreMox => lut.ic_mox,
            AssemblyZone::OuterCoreMox => lut.oc_mox,
            AssemblyZone::RadialBlanket => lut.rad_blanket,
            AssemblyZone::MainControlRod => lut.scp_abs,
            AssemblyZone::BackupShutdown => lut.sac_abs,
            AssemblyZone::SteelDiluent => lut.dimep_dil,
            AssemblyZone::NeutronGuide => lut.neutron_guide,
            AssemblyZone::SteelReflector => lut.steel_refl,
        })
        .collect();
    let base_2d = PinCutoutHex2dMesh::new(
        &coords,
        &regs_2d,
        setup.map.pitch_cold_cm,
        params.bg_subdiv,
        &cluster_sas,
        None,
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .map_err(|e| format!("PinCutoutHex2dMesh: {e:?}"))?;
    let max_atom_cons_err =
        verify_all_atom_conservation(&setup.bundle, lut, base_2d.cutout_infos())?;

    let tmp_3d = PinCutoutHexZMesh::new(
        base_2d,
        z_edges.clone(),
        None,
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .map_err(|e| format!("tmp PinCutoutHexZMesh: {e:?}"))?;
    let regs_3d = build_cutout_regions_3d(
        &tmp_3d,
        &setup.map,
        &ax_kinds,
        opts.scp_ins,
        opts.scp_ins,
        0.0,
        lut,
        None,
    )
    .map_err(|e| format!("build_cutout_regions_3d: {e:?}"))?;
    let mesh = PinCutoutHexZMesh::new(
        tmp_3d.base_2d().clone(),
        z_edges,
        Some(regs_3d.clone()),
        BoundaryCond::Albedo(vec![0.0; ng]),
    )
    .map_err(|e| format!("final PinCutoutHexZMesh: {e:?}"))?;
    check_pin_coord_alignment(&mesh, &setup.map, &mox_graph)?;
    let (_, indptr) = mesh
        .sa_assembly_partition_3d()
        .map_err(|e| format!("sa_assembly_partition_3d: {e:?}"))?;
    let partition = SpatialPartition::try_new(mesh.num_cells(), indptr)
        .map_err(|e| format!("SpatialPartition: {e:?}"))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("m9 pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let cmfd_cfg = CmfdConfig::default();

    // Stage 2: Tier 3 Homogenized-XS Ablation (isothermal)
    let n_nodes = setup.map.assemblies.len() * mesh.nz();
    let rho_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na nom: {e:?}"))?;
    let (te_iso, tn_iso, rn_iso) = fill_sa_cell_temps(
        &mesh,
        &vec![900.0_f64; n_nodes],
        &vec![720.0_f64; n_nodes],
        &vec![rho_nom; n_nodes],
    );
    let xs_hom = pack_cutout_macro_xs(
        &setup.bundle,
        lut,
        &mesh,
        &regs_3d,
        false,
        (&te_iso, &tn_iso, &rn_iso),
    )?;
    let op_hom = MultiGroupOperator::assemble_with_pattern(
        neut.mode,
        &mesh,
        &xs_hom,
        neut.config.precond,
        &pattern,
    )
    .map_err(|e| format!("m9 hom op: {e:?}"))?;
    let eig_hom = backend.solve_eigen_cmfd_partitioned(
        &mesh,
        &xs_hom,
        &op_hom,
        &neut.config,
        &cmfd_cfg,
        &params.tol,
        None,
        &partition,
    )?;
    let t3_hom_pwr = cell_powers_from_flux(
        &op_hom,
        &eig_hom.solution.flux,
        mesh.cell_volumes(),
        3.0e9,
    )?;
    drop(op_hom);
    drop(xs_hom);

    let mut k_tier3_het_iso = eig_hom.solution.keff;
    let mut k_tier3_coupled = eig_hom.solution.keff;
    let mut adj_mismatch_pcm = 0.0_f64;
    let mut picard_iters = 0_usize;
    let mut max_pin_power_cons_err = 0.0_f64;
    let mut max_th_energy_bal_err = t1_ref
        .t2a_sols
        .values()
        .map(|s| s.energy_balance_rel_err)
        .fold(0.0_f64, f64::max);
    let mut t3_final_flux = eig_hom.solution.flux.clone();
    let mut t3_final_pwr = t3_hom_pwr.clone();
    let mut t3_mox_sols = t1_ref.t2a_sols.clone();

    if !opts.homogenized_cutout_xs {
        // Stage 3a: Heterogeneous Isothermal + Discrete Adjoint Parity
        let xs_het_iso = pack_cutout_macro_xs(
            &setup.bundle,
            lut,
            &mesh,
            &regs_3d,
            true,
            (&te_iso, &tn_iso, &rn_iso),
        )?;
        let op_het_iso = MultiGroupOperator::assemble_with_pattern(
            neut.mode,
            &mesh,
            &xs_het_iso,
            neut.config.precond,
            &pattern,
        )
        .map_err(|e| format!("m9 het iso op: {e:?}"))?;
        // Stage 3a verifies discrete adjoint parity `< 1e-5 pcm` (`1e-10` in k): enforce a matching
        // solve tolerance even in `PrecisionTier::Fast` (`k_tol = 1e-8`) so both forward and
        // adjoint converge well below the parity gate under strong 90%-enriched B4C SCP rods.
        let adj_check_tol = EigenTol {
            k_tol: params.tol.k_tol.min(1.0e-11),
            flux_tol: params.tol.flux_tol.min(1.0e-9),
            fiss_tol: params.tol.fiss_tol.min(1.0e-11),
            inner_floor: params.tol.inner_floor.min(1.0e-12),
        };
        let eig_het_iso = backend.solve_eigen_cmfd_partitioned(
            &mesh,
            &xs_het_iso,
            &op_het_iso,
            &neut.config,
            &cmfd_cfg,
            &adj_check_tol,
            Some((&eig_hom.solution.flux, eig_hom.solution.keff)),
            &partition,
        )?;
        k_tier3_het_iso = eig_het_iso.solution.keff;
        let adj_het = backend.solve_adjoint_cmfd_partitioned(
            &mesh,
            &xs_het_iso,
            &op_het_iso,
            &neut.config,
            &cmfd_cfg,
            &adj_check_tol,
            Some(k_tier3_het_iso),
            None,
            &partition,
        )?;
        adj_mismatch_pcm = (adj_het.solution.keff - k_tier3_het_iso).abs() * 1.0e5;
        if adj_mismatch_pcm >= 1.0e-5 {
            return Err(format!(
                "cluster {cid} adjoint parity mismatch {adj_mismatch_pcm:.3e} pcm >= 1e-5 pcm"
            ));
        }

        // Stage 3b: Direct Pin-by-Pin Subchannel TH Picard Loop
        let (mut te_cur, mut tn_cur, mut rn_cur) = fill_sa_cell_temps(
            &mesh,
            &t1_ref.t_eff_sa,
            &t1_ref.t_na_sa,
            &t1_ref.rho_na_sa,
        );
        let mut prev_eig = (eig_het_iso.solution.flux, k_tier3_het_iso);
        let mut last_pwr =
            cell_powers_from_flux(&op_het_iso, &prev_eig.0, mesh.cell_volumes(), 3.0e9)?;
        let bc = atome_data::CoreBoundaryInputs {
            t_in: vec![Kelvin::new(668.15); setup.map.assemblies.len()],
            mdot_core: KgPerS::new(16_400.0),
            p_out: Pascal::new(2.0e5),
            z_cr: vec![0.0; 2],
        };
        let mut sub_cfg = SubchannelConfig::default();
        sub_cfg.pin_cfg.check_melt = false;

        for iter in 0..params.max_picard {
            picard_iters = iter + 1;
            let omega = if iter == 0 { 1.0 } else { 0.65 };
            let xs_p = pack_cutout_macro_xs(
                &setup.bundle,
                lut,
                &mesh,
                &regs_3d,
                true,
                (&te_cur, &tn_cur, &rn_cur),
            )?;
            let op_p = MultiGroupOperator::assemble_with_pattern(
                neut.mode,
                &mesh,
                &xs_p,
                neut.config.precond,
                &pattern,
            )
            .map_err(|e| format!("m9 picard op: {e:?}"))?;
            let eig_p = backend.solve_eigen_cmfd_partitioned(
                &mesh,
                &xs_p,
                &op_p,
                &neut.config,
                &cmfd_cfg,
                &params.tol,
                Some((&prev_eig.0, prev_eig.1)),
                &partition,
            )?;
            let dk = (eig_p.solution.keff - prev_eig.1).abs();
            k_tier3_coupled = eig_p.solution.keff;
            prev_eig = (eig_p.solution.flux.clone(), eig_p.solution.keff);
            t3_final_flux = eig_p.solution.flux;
            last_pwr =
                cell_powers_from_flux(&op_p, &t3_final_flux, mesh.cell_volumes(), 3.0e9)?;

            let p_nodes = aggregate_sa_layer_powers(&mesh, &last_pwr);
            let core_th = th_model
                .solve_steady(&p_nodes, &bc)
                .map_err(|e| format!("m9 picard core th: {e:?}"))?;
            let bg_te: Vec<f64> = core_th.t_eff.iter().map(|t| t.get()).collect();
            let bg_tn: Vec<f64> = core_th.t_na.iter().map(|t| t.get()).collect();
            let bg_rn: Vec<f64> = core_th
                .t_na
                .iter()
                .map(|t| SodiumFinkLeibowitz.density(*t, bc.p_out).unwrap_or(865.0))
                .collect();
            let (te_next, tn_next, _) = fill_sa_cell_temps(&mesh, &bg_te, &bg_tn, &bg_rn);
            for c3 in 0..mesh.num_cells() {
                te_cur[c3] = omega * te_next[c3] + (1.0 - omega) * te_cur[c3];
                tn_cur[c3] = omega * tn_next[c3] + (1.0 - omega) * tn_cur[c3];
                rn_cur[c3] = SodiumFinkLeibowitz
                    .density(Kelvin::new(tn_cur[c3]), bc.p_out)
                    .map_err(|e| format!("bg na rho: {e:?}"))?;
            }

            let mut max_dtf = 0.0_f64;
            let mut max_dtna = 0.0_f64;
            for &(sa_idx, kind) in &cluster_sas {
                if kind != CutoutKind::Mox271 {
                    continue;
                }
                let (pin_pwrs, perr) = extract_cutout_mox_pin_powers(
                    &mesh,
                    sa_idx,
                    mox_graph.n_pins,
                    &last_pwr,
                )?;
                max_pin_power_cons_err = max_pin_power_cons_err.max(perr);
                let sa = &setup.map.assemblies[sa_idx];
                let spec = build_mox_subchannel_spec(
                    sa.zone,
                    sa.orifice_zone,
                    mox_graph.clone(),
                    dz_m.clone(),
                    pin_mesh.clone(),
                );
                let sol = solve_subchannel_assembly_steady(
                    &spec,
                    &pin_pwrs,
                    core_th.mdot_ch[sa_idx].get(),
                    668.15,
                    2.0e5,
                    &sub_cfg,
                )
                .map_err(|e| format!("m9 picard subchannel SA {sa_idx}: {e:?}"))?;
                if sol.energy_balance_rel_err >= 1.0e-12 {
                    return Err(format!(
                        "Tier 3 enthalpy balance error {:.3e} >= 1e-12",
                        sol.energy_balance_rel_err
                    ));
                }
                max_th_energy_bal_err =
                    max_th_energy_bal_err.max(sol.energy_balance_rel_err);
                let (df, dna) = apply_cutout_subchannel_feedback(
                    &mesh,
                    sa_idx,
                    &sol,
                    &mox_graph,
                    omega,
                    (&mut te_cur, &mut tn_cur, &mut rn_cur),
                )?;
                max_dtf = max_dtf.max(df);
                max_dtna = max_dtna.max(dna);
                t3_mox_sols.insert(sa_idx, sol);
            }
            if iter > 0
                && max_dtf < params.t_conv_tol_k
                && max_dtna < 0.5 * params.t_conv_tol_k
                && dk < 1.0e-7
            {
                break;
            }
        }
        t3_final_pwr = last_pwr;
    }

    let active_layers: Vec<usize> = ax_kinds
        .iter()
        .enumerate()
        .filter_map(|(iz, k)| matches!(k, AxialZoneKind::ActiveCore).then_some(iz))
        .collect();
    let iz_plot = active_layers
        .get((3 * active_layers.len()) / 4)
        .copied()
        .unwrap_or(params.nz / 2);

    let svgs_ctx = M9SvgsCtx {
        out_dir,
        cid,
        clabel,
        mesh: &mesh,
        map: &setup.map,
        iz_plot,
        t1_ref: &t1_ref,
        t3_hom_pwr: &t3_hom_pwr,
        t3_het_flux: &t3_final_flux,
        t3_het_pwr: &t3_final_pwr,
        ng,
    };
    let (pin_rms_diff_pct, pin_max_diff_pct) =
        export_cluster_pin_parity_and_svgs(&svgs_ctx)?;

    // Write per-SA comparison CSV
    let mut f_sa = fs::File::create(out_dir.join(format!("m9_{cid}_sa_comparison.csv")))
        .map_err(|e| format!("create sa_comparison: {e}"))?;
    writeln!(
        f_sa,
        "sa_index,q,r,zone,t1_power_mw,t3_het_power_mw,t2a_t_fuel_max_k,t3_t_fuel_max_k,t2a_t_clad_in_max_k,t3_t_clad_in_max_k,t2a_t_na_out_max_k,t3_t_na_out_max_k,t3_th_bal_err"
    )
    .map_err(|e| format!("hdr sa_comparison: {e}"))?;
    let t3_sa_nodes = aggregate_sa_layer_powers(&mesh, &t3_final_pwr);
    let nz = mesh.nz();
    let (mut t2a_tf, mut t3_tf) = (0.0_f64, 0.0_f64);
    let (mut t2a_tc, mut t3_tc) = (0.0_f64, 0.0_f64);
    let (mut t2a_tn, mut t3_tn) = (0.0_f64, 0.0_f64);
    for &(sa_idx, kind) in &cluster_sas {
        let sa = &setup.map.assemblies[sa_idx];
        let p_t1_mw: f64 = t1_ref.p_sa_layers_w[sa_idx * nz..(sa_idx + 1) * nz]
            .iter()
            .sum::<f64>()
            * 1.0e-6;
        let p_t3_mw: f64 = t3_sa_nodes[sa_idx * nz..(sa_idx + 1) * nz]
            .iter()
            .sum::<f64>()
            * 1.0e-6;
        if kind == CutoutKind::Mox271 {
            let s2 = &t1_ref.t2a_sols[&sa_idx];
            let s3 = &t3_mox_sols[&sa_idx];
            t2a_tf = t2a_tf.max(s2.t_fuel_peak_k);
            t3_tf = t3_tf.max(s3.t_fuel_peak_k);
            t2a_tc = t2a_tc.max(s2.t_clad_in_peak_k);
            t3_tc = t3_tc.max(s3.t_clad_in_peak_k);
            t2a_tn = t2a_tn.max(s2.t_na_out_max_k);
            t3_tn = t3_tn.max(s3.t_na_out_max_k);
            writeln!(
                f_sa,
                "{sa_idx},{},{},{:?},{p_t1_mw:.4},{p_t3_mw:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3e}",
                sa.q, sa.r, sa.zone, s2.t_fuel_peak_k, s3.t_fuel_peak_k, s2.t_clad_in_peak_k, s3.t_clad_in_peak_k, s2.t_na_out_max_k, s3.t_na_out_max_k, s3.energy_balance_rel_err
            )
            .map_err(|e| format!("row sa_comparison: {e}"))?;
        } else {
            writeln!(
                f_sa,
                "{sa_idx},{},{},{:?},{p_t1_mw:.4},{p_t3_mw:.4},N/A,N/A,N/A,N/A,N/A,N/A,0.0",
                sa.q, sa.r, sa.zone
            )
            .map_err(|e| format!("row nonfuel sa_comparison: {e}"))?;
        }
    }

    let explicit_cutout_pins: usize = cluster_sas.iter().map(|(_, k)| k.n_pins()).sum();
    Ok(CutoutClusterSummary {
        cluster_id: cid.to_owned(),
        cluster_label: clabel.to_owned(),
        n_cells_2d: mesh.base_2d().num_cells(),
        n_cells_3d: mesh.num_cells(),
        explicit_cutout_pins,
        nz,
        n_groups: ng,
        k_tier1_iso: t1_ref.k_tier1_iso,
        k_tier3_hom_iso: eig_hom.solution.keff,
        dk_spatial_pcm: (eig_hom.solution.keff - t1_ref.k_tier1_iso) * 1.0e5,
        k_tier3_het_iso,
        dk_het_iso_pcm: (k_tier3_het_iso - eig_hom.solution.keff) * 1.0e5,
        k_tier3_coupled,
        adjoint_mismatch_pcm: adj_mismatch_pcm,
        picard_iters,
        pin_rms_diff_pct,
        pin_max_diff_pct,
        tier2a_t_fuel_max_k: t2a_tf,
        tier3_t_fuel_max_k: t3_tf,
        tier2a_t_clad_in_max_k: t2a_tc,
        tier3_t_clad_in_max_k: t3_tc,
        tier2a_t_na_out_max_k: t2a_tn,
        tier3_t_na_out_max_k: t3_tn,
        max_atom_cons_err,
        max_pin_power_cons_err,
        max_th_energy_bal_err,
        wall_time_s: t_cl.elapsed().as_secs_f64(),
    })
}

/// Writes `m9_summary.csv` containing eigenvalues, parity diffs, conservation errors, and timing
/// for every evaluated cluster.
fn write_m9_summary_csv(
    out_dir: &Path,
    summary: &PinCutoutSummary,
) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("m9_summary.csv"))
        .map_err(|e| format!("create m9_summary: {e}"))?;
    writeln!(
        f,
        "cluster_id,cluster_label,n_cells_2d,n_cells_3d,explicit_cutout_pins,nz,n_groups,k_tier1_iso,k_tier3_hom_iso,dk_spatial_pcm,k_tier3_het_iso,dk_het_iso_pcm,k_tier3_coupled,adjoint_mismatch_pcm,picard_iters,pin_rms_diff_pct,pin_max_diff_pct,tier2a_t_fuel_max_k,tier3_t_fuel_max_k,tier2a_t_clad_in_max_k,tier3_t_clad_in_max_k,tier2a_t_na_out_max_k,tier3_t_na_out_max_k,max_atom_cons_err,max_pin_power_cons_err,max_th_energy_bal_err,wall_time_s"
    )
    .map_err(|e| format!("hdr m9_summary: {e}"))?;
    for c in &summary.clusters {
        writeln!(
            f,
            "{},\"{}\",{},{},{},{},{},{:.7},{:.7},{:.3},{:.7},{:.3},{:.7},{:.3e},{},{:.4},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3e},{:.3e},{:.3e},{:.3}",
            c.cluster_id,
            c.cluster_label,
            c.n_cells_2d,
            c.n_cells_3d,
            c.explicit_cutout_pins,
            c.nz,
            c.n_groups,
            c.k_tier1_iso,
            c.k_tier3_hom_iso,
            c.dk_spatial_pcm,
            c.k_tier3_het_iso,
            c.dk_het_iso_pcm,
            c.k_tier3_coupled,
            c.adjoint_mismatch_pcm,
            c.picard_iters,
            c.pin_rms_diff_pct,
            c.pin_max_diff_pct,
            c.tier2a_t_fuel_max_k,
            c.tier3_t_fuel_max_k,
            c.tier2a_t_clad_in_max_k,
            c.tier3_t_clad_in_max_k,
            c.tier2a_t_na_out_max_k,
            c.tier3_t_na_out_max_k,
            c.max_atom_cons_err,
            c.max_pin_power_cons_err,
            c.max_th_energy_bal_err,
            c.wall_time_s
        )
        .map_err(|e| format!("row m9_summary: {e}"))?;
    }
    Ok(())
}

/// Executes Milestone M9 (`Tier 3` local explicit pin-mesh cutout benchmark) with explicit
/// [`PinCutoutOpts`] and [`ComputeBackend`].
///
/// # Errors
/// Returns `Err(String)` if bundle/map load, conservation gates, eigensolve, or export fails.
pub(crate) fn run_pin_cutout_bench_with_backend(
    opts: &PinCutoutOpts,
    out_dir: &Path,
    backend: &mut ComputeBackend,
) -> Result<PinCutoutSummary, String> {
    let t_total = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir m9 out: {e}"))?;
    let params = resolve_m9_run_params(opts);
    let spx_opts = SpxBenchOpts {
        bundle_dir: opts.bundle_dir.clone(),
        subdivision: params.bg_subdiv,
        nz_override: Some(params.nz),
        fast: matches!(opts.precision.tier, PrecisionTier::Fast),
        precision: None,
        sector_120: false,
        preset: None,
    };
    let setup = load_spx_bundle_and_map(&spx_opts)?;
    let lut = resolve_spx_region_indices(&setup.bundle)?;
    let mut clusters = Vec::new();
    for (preset, cid, clabel) in opts.cluster.presets() {
        let c = run_m9_cluster(
            preset,
            (cid, clabel),
            opts,
            &setup,
            lut,
            params,
            out_dir,
            backend,
        )?;
        clusters.push(c);
    }
    let summary = PinCutoutSummary {
        clusters,
        wall_time_s: t_total.elapsed().as_secs_f64(),
    };
    write_m9_summary_csv(out_dir, &summary)?;
    let dk_first = summary.clusters.first().map(|c| c.adjoint_mismatch_pcm);
    let perr_first = summary.clusters.first().map(|c| c.max_pin_power_cons_err);
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "m9_bench",
        t_total.elapsed(),
        dk_first,
        perr_first,
    )?;
    Ok(summary)
}

/// Runs Milestone M9 (`pin-cutout-bench`) on CPU across both canonical 7-SA cutout clusters.
///
/// # Errors
/// Returns `Err(String)` if any cluster solve or validation fails.
pub fn run_pin_cutout_bench(
    out_dir: &Path,
    fast: bool,
) -> Result<PinCutoutSummary, String> {
    let prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    let opts = PinCutoutOpts::from_precision(prec);
    run_pin_cutout_bench_with_backend(&opts, out_dir, &mut ComputeBackend::Cpu)
}

// - constants section                                                                - //

/// Usage string printed on CLI argument errors for `atome-cli pin-cutout-bench`.
const M9_USAGE: &str = "usage: atome-cli pin-cutout-bench <out_dir> [--cluster ring4-scp-7sa|outer-scp-dimep-7sa|both] [--precision fast|standard|fine|ultra|extreme] [--nz N] [--bg-subdiv hex1|tri1] [--scp-ins F] [--bundle <dir>] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>] [--homogenized-cutout-xs]";

// - functions section                                                                - //

/// Parses CLI options for `atome-cli pin-cutout-bench`, returning
/// `(out_dir, opts, backend_name, device_ordinal, ptx_cache_dir)`.
fn parse_m9_args(
    args: &[String],
) -> Result<(PathBuf, PinCutoutOpts, String, usize, Option<PathBuf>), String> {
    let dir = args.get(2).ok_or_else(|| M9_USAGE.to_owned())?;
    let mut prec = SimPrecision::standard();
    let mut i = 3_usize;
    let mut rest = Vec::new();
    while i < args.len() {
        if parse_precision_flag(args, &mut i, &mut prec)? {
            continue;
        }
        rest.push(i);
        i += 1;
    }
    let mut opts = PinCutoutOpts::from_precision(prec);
    let mut backend_str = "cpu".to_owned();
    let mut device = 0_usize;
    let mut ptx_cache_opt = std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from);
    let mut k = 0_usize;
    while k < rest.len() {
        let j = rest[k];
        let val = |flag: &str| -> Result<&str, String> {
            args.get(j + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{flag} requires an argument"))
        };
        match args[j].as_str() {
            "--cluster" => {
                opts.cluster = CutoutClusterSel::parse(val("--cluster")?)?;
            }
            "--bg-subdiv" => match val("--bg-subdiv")? {
                "hex1" => opts.bg_subdiv_override = Some(HexSubdivision::Hex1),
                "tri1" | "tri(1)" => {
                    opts.bg_subdiv_override = Some(HexSubdivision::Tri(1));
                }
                other => {
                    return Err(format!(
                        "pin-cutout-bench: unsupported --bg-subdiv '{other}' (expected hex1 | tri1)"
                    ));
                }
            },
            "--scp-ins" => {
                let raw = val("--scp-ins")?;
                let f = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --scp-ins '{raw}'"))?;
                if !(0.0..=1.0).contains(&f) {
                    return Err(format!("pin-cutout-bench: --scp-ins {f} out of [0, 1]"));
                }
                opts.scp_ins = f;
            }
            "--bundle" => {
                opts.bundle_dir = Some(PathBuf::from(val("--bundle")?));
            }
            "--backend" => val("--backend")?.clone_into(&mut backend_str),
            "--device" => {
                let raw = val("--device")?;
                device = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --device '{raw}'"))?;
            }
            "--ptx-cache" => {
                ptx_cache_opt = Some(PathBuf::from(val("--ptx-cache")?));
            }
            "--homogenized-cutout-xs" => {
                opts.homogenized_cutout_xs = true;
                k += 1;
                continue;
            }
            other => {
                return Err(format!(
                    "pin-cutout-bench: unknown flag '{other}'\n{M9_USAGE}"
                ));
            }
        }
        k += 2;
    }
    Ok((PathBuf::from(dir), opts, backend_str, device, ptx_cache_opt))
}

/// CLI entry point for `atome-cli pin-cutout-bench`.
pub(crate) fn dispatch_pin_cutout_bench(args: &[String]) -> ExitCode {
    let (dir, opts, backend_str, device, ptx_cache_opt) = match parse_m9_args(args) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let _ = device;
    let _ = ptx_cache_opt;
    let backend_res = match backend_str.as_str() {
        "cpu" => Ok(ComputeBackend::Cpu),
        #[cfg(feature = "cuda")]
        "gpu" => crate::backend::CudaBackendCtx::init(
            device,
            &crate::gpu::bench::ptx_cache_dir_from_opt(ptx_cache_opt),
        )
        .map(ComputeBackend::Cuda),
        other => Err(format!(
            "backend '{other}' unavailable (cpu{})",
            if cfg!(feature = "cuda") {
                ", gpu"
            } else {
                "; rebuild with --features cuda"
            }
        )),
    };
    let mut backend = match backend_res {
        Ok(b) => b,
        Err(e) => {
            eprintln!("pin-cutout-bench backend error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_pin_cutout_bench_with_backend(&opts, &dir, &mut backend) {
        Ok(s) => {
            for c in &s.clusters {
                println!(
                    "pin-cutout-bench [{}]: cells={} pins={} k_t1={:.6} k_t3_hom={:.6} ({:+.1}pcm) k_t3_het={:.6} ({:+.1}pcm) k_hot={:.6} adj={:.2e}pcm picard={} pin_rms={:.2}% Tf_t2a={:.1}K Tf_t3={:.1}K ({:.2}s)",
                    c.cluster_id,
                    c.n_cells_3d,
                    c.explicit_cutout_pins,
                    c.k_tier1_iso,
                    c.k_tier3_hom_iso,
                    c.dk_spatial_pcm,
                    c.k_tier3_het_iso,
                    c.dk_het_iso_pcm,
                    c.k_tier3_coupled,
                    c.adjoint_mismatch_pcm,
                    c.picard_iters,
                    c.pin_rms_diff_pct,
                    c.tier2a_t_fuel_max_k,
                    c.tier3_t_fuel_max_k,
                    c.wall_time_s
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("pin-cutout-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

/// Redraws `m9_<cid>_radial_transect.svg` in `dir` directly from `m9_<cid>_pin_parity.csv` and
/// the Superphénix axial grid for `nz`.
fn replot_cluster_transect(dir: &Path, cid: &str, nz: usize) -> Result<(), String> {
    let nz_segs = atome_kernel::axial::axial_zone_layers(nz)
        .ok_or_else(|| format!("invalid nz={nz} for cluster '{cid}'"))?;
    let (z_edges, _) = build_superphenix_axial_z_edges(
        nz_segs.0, nz_segs.1, nz_segs.2, nz_segs.3, nz_segs.4,
    );
    let parity_path = dir.join(format!("m9_{cid}_pin_parity.csv"));
    let text = fs::read_to_string(&parity_path)
        .map_err(|e| format!("read {}: {e}", parity_path.display()))?;
    let mut rows: Vec<(usize, f64, f64, f64, f64)> = Vec::new();
    let (mut sum_hom, mut sum_het) = (0.0_f64, 0.0_f64);
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 7 {
            return Err(format!(
                "{}:{}: expected >= 7 cols",
                parity_path.display(),
                idx + 1
            ));
        }
        let iz: usize = cols[2]
            .trim()
            .parse()
            .map_err(|e| format!("iz parse: {e}"))?;
        let dist: f64 = cols[3]
            .trim()
            .parse()
            .map_err(|e| format!("dist parse: {e}"))?;
        let p_t1: f64 = cols[4]
            .trim()
            .parse()
            .map_err(|e| format!("t1 parse: {e}"))?;
        let p_hom: f64 = cols[5]
            .trim()
            .parse()
            .map_err(|e| format!("hom parse: {e}"))?;
        let p_het: f64 = cols[6]
            .trim()
            .parse()
            .map_err(|e| format!("het parse: {e}"))?;
        sum_hom += p_hom;
        sum_het += p_het;
        rows.push((iz, dist, p_t1, p_hom, p_het));
    }
    let hom_scale = if sum_hom > 0.0 && sum_het > 0.0 && (sum_hom / sum_het) < 0.90 {
        MOX271_HOMOG_AREA_SCALE
    } else {
        1.0
    };
    let mut bin_sum = vec![[0.0_f64; 3]; TRANSECT_BINS];
    let mut bin_cnt = vec![0_usize; TRANSECT_BINS];
    for (iz, dist, p_t1, p_hom, p_het) in rows {
        let dz_cm = z_edges
            .get(iz + 1)
            .and_then(|&top| z_edges.get(iz).map(|&bot| top - bot))
            .ok_or_else(|| format!("iz={iz} out of bounds for nz={nz}"))?;
        accumulate_transect_bin(
            &mut bin_sum,
            &mut bin_cnt,
            dist,
            p_t1 / dz_cm,
            (p_hom * hom_scale) / dz_cm,
            p_het / dz_cm,
        );
    }
    write_radial_transect_svg(
        &dir.join(format!("m9_{cid}_radial_transect.svg")),
        &bin_sum,
        &bin_cnt,
    )
}

/// Redraws radial transect SVGs for every cluster listed in `<dir>/m9_summary.csv`.
fn replot_m9_dir(dir: &Path) -> Result<usize, String> {
    let summary_path = dir.join("m9_summary.csv");
    let text = fs::read_to_string(&summary_path)
        .map_err(|e| format!("read {}: {e}", summary_path.display()))?;
    let mut count = 0_usize;
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cid = line
            .split(',')
            .next()
            .ok_or_else(|| format!("missing cluster_id on line {}", idx + 1))?
            .trim();
        let after_quote = line
            .rsplit_once('"')
            .map_or(line, |(_, tail)| tail.trim_start_matches(','));
        let tail_cols: Vec<&str> = after_quote.split(',').collect();
        let nz_str = tail_cols
            .get(3)
            .ok_or_else(|| format!("missing nz col on line {}", idx + 1))?
            .trim();
        let nz: usize = nz_str
            .parse()
            .map_err(|e| format!("nz parse '{nz_str}': {e}"))?;
        replot_cluster_transect(dir, cid, nz)?;
        count += 1;
    }
    Ok(count)
}

/// Regenerate `m9_<cid>_radial_transect.svg` from existing `m9_summary.csv` and `m9_<cid>_pin_parity.csv`.
pub(crate) fn dispatch_pin_cutout_replot(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!(
            "Usage: atome-cli pin-cutout-replot <pin-cutout-bench-dir> [<pin-cutout-bench-dir> ...]"
        );
        return ExitCode::from(2);
    }
    for dir in args {
        let p = Path::new(dir);
        match replot_m9_dir(p) {
            Ok(n) => {
                println!(
                    "[pin-cutout-replot] replotted {n} transect SVGs in {}",
                    p.display()
                );
            }
            Err(e) => {
                eprintln!("[pin-cutout-replot] {} error: {e}", p.display());
                return ExitCode::from(1);
            }
        }
    }
    ExitCode::SUCCESS
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn m9_bench_fast_runs_both_clusters_and_exports_artifacts() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "atome_m9_fast_{}_{}",
            std::process::id(),
            nanos
        ));
        let summary =
            run_pin_cutout_bench(&dir, true).expect("pin-cutout-bench fast succeeds");
        assert_eq!(summary.clusters.len(), 2);
        for c in &summary.clusters {
            assert!(c.k_tier1_iso.is_finite() && c.k_tier1_iso > 0.5);
            assert!(c.k_tier3_coupled.is_finite() && c.k_tier3_coupled > 0.5);
            assert!(c.adjoint_mismatch_pcm < 1.0e-5);
            assert!(c.max_atom_cons_err < 1.0e-13);
            assert!(c.max_pin_power_cons_err < 1.0e-13);
            assert!(c.max_th_energy_bal_err < 1.0e-12);
            assert!(c.picard_iters >= 1);
            for suffix in [
                "sa_comparison.csv",
                "pin_parity.csv",
                "flux_map.svg",
                "pin_power_map.svg",
                "pin_residual_map.svg",
                "radial_transect.svg",
            ] {
                let p = dir.join(format!("m9_{}_{suffix}", c.cluster_id));
                assert!(p.is_file(), "missing {}", p.display());
            }
        }
        assert!(dir.join("m9_summary.csv").is_file());
        assert!(dir.join("run_meta.csv").is_file());
        let sum_csv =
            fs::read_to_string(dir.join("m9_summary.csv")).expect("read m9_summary");
        assert!(sum_csv.starts_with("cluster_id,cluster_label,"));
        fs::remove_dir_all(&dir).expect("cleanup m9_fast dir");
    }
}
