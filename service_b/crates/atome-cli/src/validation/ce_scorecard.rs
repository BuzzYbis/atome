// SPDX-License-Identifier: MIT

//! Multi-preset (`CMP`, `C1D`, `Nominal`) Superphénix start-up and continuous-energy (`CE`)
//! `OpenMC` `C - E` validation driver (`spx-ce-bench`).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use atome_data::{
    AssemblyZone, CoreMap, FluxVec, Kelvin, MacroXsField, Pascal, SpxCorePreset,
};
use atome_io::{OpenMcCoreStatepoint, load_openmc_core_statepoint};
use atome_kernel::cast::usize_to_f64;
use atome_kernel::hexgeom::prism_cell_index;
use atome_kernel::hexsym::hex_rotate120;
use atome_mesh::{
    AxialCoord, AxialZoneKind, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision,
    HexZMesh, SpxRegionIndices, hex::build_core_rod_weights_3d,
};
use atome_neutronics::{
    CmfdConfig, EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
    blend_partial_rod_macro_xs,
};
use atome_th::{CoolantEos, SodiumFinkLeibowitz};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_polygon_heatmap_svg};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{
    SpxSolveCtx, build_builtin_spx_v15_bundle, build_spx_hex_z_mesh,
    load_spx_core_map_for_preset, resolve_spx_region_indices,
    solve_spx_eig_state_xs_with_mode, spx_regions_3d,
};
use crate::precision::{SimPrecision, parse_precision_flag};

// - structures section                                                               - //

/// Options for running [`run_spx_ce_bench_with_backend`].
#[derive(Clone, Debug)]
pub(crate) struct SpxCeBenchOpts {
    /// Superphénix commissioning presets to evaluate (`cmp`, `c1d`, `nominal`).
    pub presets: Vec<SpxCorePreset>,
    /// Optional external `NuclearDataBundle` directory (`None` uses built-in synthetic v1.5).
    pub bundle_dir: Option<PathBuf>,
    /// Precision configuration (`fast | standard | fine | ultra | extreme`).
    pub precision: SimPrecision,
    /// Isothermal fuel and blanket temperature `[K]`.
    pub t_fuel_k: f64,
    /// Isothermal sodium and structure temperature `[K]`.
    pub t_na_k: f64,
    /// Optional root directory containing `<preset>/statepoint.*.h5` (or direct `statepoint.*.h5`).
    pub openmc_dir: Option<PathBuf>,
    /// Whether to perform continuous partial-rod critical `SCP` insertion search per preset.
    pub critical_search: bool,
    /// Force homogeneous zero escape XS (`sigma_e = 0`) and unit `SPH = 1.0` (for `--mode hom` CE).
    pub hom_ce: bool,
}

impl Default for SpxCeBenchOpts {
    fn default() -> Self {
        Self {
            presets: vec![
                SpxCorePreset::Cmp,
                SpxCorePreset::C1d,
                SpxCorePreset::Nominal,
            ],
            bundle_dir: None,
            precision: SimPrecision::standard(),
            t_fuel_k: 900.0,
            t_na_k: 720.0,
            openmc_dir: None,
            critical_search: true,
            hom_ce: false,
        }
    }
}

/// Summary metrics for one Superphénix preset (`CMP`, `C1D`, or `Nominal`).
#[derive(Clone, Debug)]
pub(crate) struct PresetCeSummary {
    /// Preset tag (`cmp`, `c1d`, `nominal`).
    pub preset: String,
    /// Active MOX subassembly count (`358`, `325`, or `376`).
    pub n_mox_sas: usize,
    /// `DIMEP` diluent subassembly count (`18`, `51`, or `0`).
    pub n_dimep_sas: usize,
    /// Physical MOX fuel pin count.
    pub n_mox_pins: usize,
    /// Physical radial blanket UO2 pin count.
    pub n_rb_pins: usize,
    /// Unrodded all-rods-out `k_eff`.
    pub k_aro: f64,
    /// Full `21-SCP` all-rods-in `k_eff`.
    pub k_ari: f64,
    /// Full `21-SCP` reactivity insertion `(k_ari - k_aro) / (k_aro * k_ari) * 1e5` `[pcm]`.
    pub drho_21scp_pcm: f64,
    /// Inner 6-rod `SCP` curtain reactivity insertion `[pcm]`.
    pub drho_scp_inner6_pcm: f64,
    /// Outer 15-rod `SCP` curtain reactivity insertion `[pcm]`.
    pub drho_scp_outer15_pcm: f64,
    /// Backup 3-rod `SAC` curtain reactivity insertion `[pcm]`.
    pub drho_sac3_pcm: f64,
    /// Control-rod shadowing/interaction `drho_21scp - (drho_in6 + drho_out15)` `[pcm]`.
    pub scp_shadowing_pcm: f64,
    /// Criticality search classification (`CRITICAL`, `SUBCRITICAL_ARO`, `SUPERCRITICAL_ARI`, `SKIPPED`).
    pub crit_status: String,
    /// Critical `21-SCP` fractional insertion (`0.0..=1.0`).
    pub crit_scp_ins_frac: f64,
    /// Critical `21-SCP` withdrawn height above bottom of active core `[cm]`.
    pub crit_scp_height_cm: f64,
    /// `k_eff` achieved at critical search stop.
    pub k_at_crit: f64,
    /// Matched `OpenMC` statepoint path (`N/A` if absent).
    pub openmc_statepoint: String,
    /// `OpenMC` `k_combined` (`NaN` if absent).
    pub openmc_k_eff: f64,
    /// `OpenMC` 1-sigma `k_eff` uncertainty `[pcm]` (`NaN` if absent).
    pub openmc_k_std_pcm: f64,
    /// `(k_atome_aro - k_openmc) * 1e5` `[pcm]` (`NaN` if absent).
    pub ce_dk_pcm: f64,
    /// `(1/k_openmc - 1/k_atome_aro) * 1e5` `[pcm]` (`NaN` if absent).
    pub ce_drho_pcm: f64,
    /// Normalized MOX subassembly fission power RMS difference `[%]` (`NaN` if absent).
    pub mox_power_rms_pct: f64,
    /// Normalized MOX subassembly fission power max `|diff|` `[%]` (`NaN` if absent).
    pub mox_power_max_pct: f64,
    /// Inner-core MOX subassembly power RMS difference `[%]` (`NaN` if absent).
    pub ic_power_rms_pct: f64,
    /// Outer-core MOX subassembly power RMS difference `[%]` (`NaN` if absent).
    pub oc_power_rms_pct: f64,
    /// Internal `C3` 120-degree sector asymmetry RMS `[%]` on Atome MOX powers (`NaN` if absent).
    pub atome_c3_asym_rms_pct: f64,
    /// Internal `C3` 120-degree sector asymmetry RMS `[%]` on `OpenMC` MOX powers (`NaN` if absent).
    pub openmc_c3_asym_rms_pct: f64,
    /// Maximum internal `C3` 120-degree sector asymmetry `[%]` on `OpenMC` MOX powers (`NaN` if absent).
    pub openmc_c3_asym_max_pct: f64,
    /// `C3`-folded MOX subassembly power `C - E` RMS `[%]` after averaging 120-degree `OpenMC` sectors (`NaN` if absent).
    pub c3_folded_mox_rms_pct: f64,
    /// Maximum `C3`-folded MOX subassembly power `C - E` difference `[%]` (`NaN` if absent).
    pub c3_folded_mox_max_pct: f64,
    /// Preset wall time `[s]`.
    pub wall_time_s: f64,
}

/// `C3` rotational symmetry folding diagnostics (`[%]`) over active MOX assemblies.
#[derive(Clone, Copy, Debug)]
struct C3FoldingMetrics {
    atome_asym_rms: f64,
    openmc_asym_rms: f64,
    openmc_asym_max: f64,
    folded_mox_rms: f64,
    folded_mox_max: f64,
}

/// Relative assembly power comparison metrics between Atome and `OpenMC`.
#[derive(Clone, Debug)]
pub(crate) struct SaPowerComparison {
    pub mox_rms_pct: f64,
    pub mox_max_pct: f64,
    pub ic_rms_pct: f64,
    pub oc_rms_pct: f64,
    pub atome_c3_asym_rms_pct: f64,
    pub openmc_c3_asym_rms_pct: f64,
    pub openmc_c3_asym_max_pct: f64,
    pub c3_folded_mox_rms_pct: f64,
    pub c3_folded_mox_max_pct: f64,
    pub atome_norm: Vec<f64>,
    pub openmc_norm: Vec<f64>,
    pub diff_pct: Vec<f64>,
}

/// Full output returned by [`run_spx_ce_bench_with_backend`].
#[derive(Clone, Debug)]
pub(crate) struct SpxCeBenchSummary {
    /// Per-preset evaluation records.
    pub presets: Vec<PresetCeSummary>,
    /// `C1D -> CMP` reactivity swing `[pcm]` if both presets ran (`NaN` otherwise).
    pub drho_c1d_to_cmp_pcm: f64,
    /// `CMP -> Nominal` reactivity swing `[pcm]` if both presets ran (`NaN` otherwise).
    pub drho_cmp_to_nominal_pcm: f64,
    /// Active XS evaluation mode label (`hom_ce` or `bundle_het`).
    pub xs_mode: String,
    /// Total wall time `[s]`.
    pub wall_time_s: f64,
}

// - functions section                                                                - //

/// Computes reactivity change `rho(k_after) - rho(k_before)` `[pcm]`.
fn reactivity_diff_pcm(k_before: f64, k_after: f64) -> f64 {
    ((k_after - k_before) / (k_before * k_after)) * 1.0e5
}

/// Integrates prompt + decay fission power `[arbitrary unit]` per assembly for ARO state.
fn compute_sa_fission_power(
    op: &MultiGroupOperator,
    phi: &FluxVec,
    mesh: &HexZMesh,
    n_hex: usize,
) -> Result<Vec<f64>, String> {
    let (qp, qd) = op
        .cell_prompt_and_decay_power(&phi.0)
        .map_err(|e| format!("sa power: {e:?}"))?;
    let vols = mesh.cell_volumes();
    let nz = mesh.nz();
    let cph = mesh.base_2d().cells_per_hex();
    let mut sa_w = vec![0.0_f64; n_hex];
    for iz in 0..nz {
        for (sa_idx, slot) in sa_w.iter_mut().enumerate() {
            for sub in 0..cph {
                let c = prism_cell_index(iz, sa_idx, sub, n_hex, cph)
                    .ok_or_else(|| "sa power cell index overflow".to_string())?;
                *slot += (qp[c] + qd[c]) * vols[c];
            }
        }
    }
    Ok(sa_w)
}

/// Normalizes Atome and `OpenMC` fission tallies over active `IC_MOX` / `OC_MOX` assemblies
/// (`mean = 1.0` per MOX assembly) and computes RMS and max relative differences `[%]`.
///
/// # Errors
/// Returns `Err(String)` if tally length disagrees with `map.assemblies.len()` or total MOX power is non-positive.
pub(crate) fn compare_mox_sa_powers(
    map: &CoreMap,
    atome_w: &[f64],
    openmc_bins: &[f64],
) -> Result<SaPowerComparison, String> {
    let n_sa = map.assemblies.len();
    if atome_w.len() != n_sa || openmc_bins.len() != n_sa {
        return Err(format!(
            "SA power length mismatch: map={n_sa}, atome={}, openmc={}",
            atome_w.len(),
            openmc_bins.len()
        ));
    }
    let is_mox = |z: AssemblyZone| {
        matches!(z, AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox)
    };
    let n_mox = map.assemblies.iter().filter(|a| is_mox(a.zone)).count();
    let sum_a: f64 = map
        .assemblies
        .iter()
        .enumerate()
        .filter(|(_, a)| is_mox(a.zone))
        .map(|(i, _)| atome_w[i].max(0.0))
        .sum();
    let sum_e: f64 = map
        .assemblies
        .iter()
        .enumerate()
        .filter(|(_, a)| is_mox(a.zone))
        .map(|(i, _)| openmc_bins[i].max(0.0))
        .sum();
    if sum_a <= 0.0 || sum_e <= 0.0 || n_mox == 0 {
        return Err("non-positive MOX power sum in compare_mox_sa_powers".to_string());
    }
    let norm_a = usize_to_f64(n_mox) / sum_a;
    let norm_e = usize_to_f64(n_mox) / sum_e;

    let mut atome_norm = vec![0.0_f64; n_sa];
    let mut openmc_norm = vec![0.0_f64; n_sa];
    let mut diff_pct = vec![f64::NAN; n_sa];
    let (mut sq_all, mut sq_ic, mut sq_oc, mut n_ic, mut n_oc, mut max_pct) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0_usize, 0_usize, 0.0_f64);

    for (i, sa) in map.assemblies.iter().enumerate() {
        atome_norm[i] = atome_w[i] * norm_a;
        openmc_norm[i] = openmc_bins[i] * norm_e;
        if is_mox(sa.zone) && openmc_norm[i] > 0.0 {
            let pct = 100.0 * (atome_norm[i] - openmc_norm[i]) / openmc_norm[i];
            diff_pct[i] = pct;
            sq_all += pct.powi(2);
            max_pct = max_pct.max(pct.abs());
            if sa.zone == AssemblyZone::InnerCoreMox {
                sq_ic += pct.powi(2);
                n_ic += 1;
            } else {
                sq_oc += pct.powi(2);
                n_oc += 1;
            }
        }
    }
    let mox_rms_pct = (sq_all / usize_to_f64(n_mox)).sqrt();
    let ic_rms_pct = if n_ic > 0 {
        (sq_ic / usize_to_f64(n_ic)).sqrt()
    } else {
        0.0
    };
    let oc_rms_pct = if n_oc > 0 {
        (sq_oc / usize_to_f64(n_oc)).sqrt()
    } else {
        0.0
    };
    let c3 = compute_c3_folding_metrics(map, &atome_norm, &openmc_norm);
    Ok(SaPowerComparison {
        mox_rms_pct,
        mox_max_pct: max_pct,
        ic_rms_pct,
        oc_rms_pct,
        atome_c3_asym_rms_pct: c3.atome_asym_rms,
        openmc_c3_asym_rms_pct: c3.openmc_asym_rms,
        openmc_c3_asym_max_pct: c3.openmc_asym_max,
        c3_folded_mox_rms_pct: c3.folded_mox_rms,
        c3_folded_mox_max_pct: c3.folded_mox_max,
        atome_norm,
        openmc_norm,
        diff_pct,
    })
}

/// Evaluates `C3` (120°) rotational asymmetry RMS/max `[%]` across `MOX` assemblies and compares
/// Atome's assembly powers against the `C3`-folded `OpenMC` reference.
fn compute_c3_folding_metrics(
    map: &CoreMap,
    atome_norm: &[f64],
    openmc_norm: &[f64],
) -> C3FoldingMetrics {
    let is_mox = |z: AssemblyZone| {
        matches!(z, AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox)
    };
    let qr_map: HashMap<(i32, i32), usize> = map
        .assemblies
        .iter()
        .map(|sa| ((sa.q, sa.r), sa.index))
        .collect();
    let (mut sq_a, mut sq_e, mut sq_fold) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut max_e, mut max_fold, mut count_mox) = (0.0_f64, 0.0_f64, 0_usize);

    for (i, sa) in map.assemblies.iter().enumerate() {
        if !is_mox(sa.zone) || openmc_norm[i] <= 0.0 {
            continue;
        }
        let rot1 = hex_rotate120(sa.q, sa.r).and_then(|c| qr_map.get(&c).copied());
        let rot2 = hex_rotate120(sa.q, sa.r)
            .and_then(|(q1, r1)| hex_rotate120(q1, r1))
            .and_then(|c| qr_map.get(&c).copied());
        let (a_avg, e_avg) = match (rot1, rot2) {
            (Some(i1), Some(i2))
                if is_mox(map.assemblies[i1].zone) && is_mox(map.assemblies[i2].zone) =>
            {
                (
                    (atome_norm[i] + atome_norm[i1] + atome_norm[i2]) / 3.0,
                    (openmc_norm[i] + openmc_norm[i1] + openmc_norm[i2]) / 3.0,
                )
            }
            _ => (atome_norm[i], openmc_norm[i]),
        };
        if a_avg > 0.0 {
            sq_a += (100.0 * (atome_norm[i] - a_avg) / a_avg).powi(2);
        }
        if e_avg > 0.0 {
            let e_pct = 100.0 * (openmc_norm[i] - e_avg) / e_avg;
            let f_pct = 100.0 * (atome_norm[i] - e_avg) / e_avg;
            sq_e += e_pct.powi(2);
            sq_fold += f_pct.powi(2);
            max_e = max_e.max(e_pct.abs());
            max_fold = max_fold.max(f_pct.abs());
            count_mox += 1;
        }
    }
    if count_mox == 0 {
        return C3FoldingMetrics {
            atome_asym_rms: 0.0,
            openmc_asym_rms: 0.0,
            openmc_asym_max: 0.0,
            folded_mox_rms: 0.0,
            folded_mox_max: 0.0,
        };
    }
    let inv_n = 1.0 / usize_to_f64(count_mox);
    C3FoldingMetrics {
        atome_asym_rms: (sq_a * inv_n).sqrt(),
        openmc_asym_rms: (sq_e * inv_n).sqrt(),
        openmc_asym_max: max_e,
        folded_mox_rms: (sq_fold * inv_n).sqrt(),
        folded_mox_max: max_fold,
    }
}

/// Returns the highest-batch `statepoint.<N>.h5` file directly inside `dir`, if any.
fn find_statepoint_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(rest) = fname.strip_prefix("statepoint.")
            && let Some(num_s) = rest.strip_suffix(".h5")
            && let Ok(batch) = num_s.parse::<u64>()
            && best.as_ref().is_none_or(|(b, _)| batch > *b)
        {
            best = Some((batch, p));
        }
    }
    best.map(|(_, p)| p)
}

/// Resolves an `OpenMC` statepoint file for `preset` from either a direct file path,
/// `<openmc_dir>/<preset>/`, or `<openmc_dir>/` when `single_preset` is `true`.
pub(crate) fn resolve_preset_statepoint(
    openmc_dir: Option<&Path>,
    preset: SpxCorePreset,
    single_preset: bool,
) -> Option<PathBuf> {
    let base = openmc_dir?;
    if base.is_file() {
        return Some(base.to_path_buf());
    }
    let sub = base.join(preset.as_str());
    if sub.is_dir()
        && let Some(sp) = find_statepoint_in_dir(&sub)
    {
        return Some(sp);
    }
    if single_preset {
        return find_statepoint_in_dir(base);
    }
    None
}

/// Brackets and bisects the critical `SCP` insertion fraction in `[0, 1]` between `ARO` and `ARI`,
/// returning `(status, insertion_frac, k_eff)` (or `SUBCRITICAL_ARO` / `SUPERCRITICAL_ARI`).
#[allow(
    clippy::too_many_arguments,
    reason = "critical insertion search shares ARO/ARI cross sections and warm flux"
)]
fn search_critical_scp_ins(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    ax_kinds: &[AxialZoneKind],
    xs_aro: &MacroXsField,
    xs_ari: &MacroXsField,
    (k_aro, k_ari): (f64, f64),
    phi_aro: &FluxVec,
    backend: &mut ComputeBackend,
) -> Result<(String, f64, f64), String> {
    if k_aro < 1.0 {
        return Ok(("SUBCRITICAL_ARO".to_string(), 0.0, k_aro));
    }
    if k_ari > 1.0 {
        return Ok(("SUPERCRITICAL_ARI".to_string(), 1.0, k_ari));
    }
    let cph = ctx.mesh.base_2d().cells_per_hex();
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    let (mut k_lo, mut k_hi) = (k_aro, k_ari);
    let mut prev = (phi_aro.clone(), k_aro);
    let mut best = (0.5_f64, f64::midpoint(k_aro, k_ari));

    for _iter in 0..12 {
        let f_lo = 1.0 - 1.0 / k_lo;
        let f_hi = 1.0 - 1.0 / k_hi;
        let denom = f_hi - f_lo;
        let secant = if denom.abs() > 1.0e-12 {
            lo + (hi - lo) * (-f_lo / denom)
        } else {
            f64::midpoint(lo, hi)
        };
        let span = hi - lo;
        let ins = secant.clamp(lo + 0.1 * span, hi - 0.1 * span);
        let weights = build_core_rod_weights_3d(map, ax_kinds, cph, ins, ins, 0.0)
            .map_err(|e| format!("crit weights: {e:?}"))?;
        let xs_blend = blend_partial_rod_macro_xs(
            xs_aro,
            xs_ari,
            &weights.cell_rodded_frac,
            None,
            Some(ctx.mesh),
        )
        .map_err(|e| format!("crit blend: {e:?}"))?;
        let op = MultiGroupOperator::assemble_with_pattern(
            ctx.neut.mode,
            ctx.mesh,
            &xs_blend,
            ctx.neut.config.precond,
            ctx.pattern,
        )
        .map_err(|e| format!("crit assemble: {e:?}"))?;
        let (flux, k_cur) = if let Some(cfg) = ctx.cmfd {
            let sol = backend
                .solve_eigen_cmfd(
                    ctx.mesh,
                    &xs_blend,
                    &op,
                    &ctx.neut.config,
                    &cfg,
                    ctx.tol,
                    Some((&prev.0, prev.1)),
                )?
                .solution;
            (sol.flux, sol.keff)
        } else {
            let (k_w, f_w, _) = backend.solve_eigen_op(
                &op,
                ctx.neut,
                ctx.tol,
                Some((&prev.0, prev.1)),
            )?;
            (f_w, k_w)
        };
        prev = (flux, k_cur);
        best = (ins, k_cur);
        if (k_cur - 1.0).abs() <= 1.0e-5 || (hi - lo) <= 1.0e-5 {
            break;
        }
        if k_cur > 1.0 {
            lo = ins;
            k_lo = k_cur;
        } else {
            hi = ins;
            k_hi = k_cur;
        }
    }
    Ok(("CRITICAL".to_string(), best.0, best.1))
}

/// Writes per-assembly `C - E` CSV (`spx_ce_power_<preset>.csv`) and `RdBu` hex heatmap SVG
/// (`spx_ce_power_diff_<preset>.svg`) comparing Atome vs `OpenMC` `CE` `MOX` powers.
pub(crate) fn write_power_comparison_outputs(
    out_dir: &Path,
    preset: SpxCorePreset,
    map: &CoreMap,
    cmp: &SaPowerComparison,
) -> Result<(), String> {
    let mut csv = String::from("sa_idx,q,r,ring,zone,atome_norm,openmc_norm,diff_pct\n");
    let mut coords = Vec::with_capacity(map.assemblies.len());
    let mut regs = Vec::with_capacity(map.assemblies.len());
    let mut zone_ids = Vec::with_capacity(map.assemblies.len());
    for sa in &map.assemblies {
        let i = sa.index;
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{:.8e},{:.8e},{:.6}",
            sa.index,
            sa.q,
            sa.r,
            sa.ring,
            sa.zone.as_str(),
            cmp.atome_norm[i],
            cmp.openmc_norm[i],
            cmp.diff_pct[i]
        );
        coords.push(AxialCoord { q: sa.q, r: sa.r });
        regs.push(sa.zone.category_id());
        zone_ids.push(sa.zone.category_id());
    }
    let csv_path = out_dir.join(format!("spx_ce_power_{}.csv", preset.as_str()));
    fs::write(&csv_path, csv)
        .map_err(|e| format!("write '{}': {e}", csv_path.display()))?;

    let hex_2d = Hex2dMesh::new(
        &coords,
        &regs,
        map.pitch_cold_cm,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Albedo(vec![0.0; 1]),
    )
    .map_err(|e| format!("ce power plot 2d mesh: {e:?}"))?;
    let title = format!(
        "Superphenix ({}) MOX Power C - E vs OpenMC CE",
        preset.as_str().to_uppercase()
    );
    let subtitle = format!(
        "RMS = {:.3}% (IC {:.3}%, OC {:.3}%), Max |Diff| = {:.3}%",
        cmp.mox_rms_pct, cmp.ic_rms_pct, cmp.oc_rms_pct, cmp.mox_max_pct
    );
    let svg_path = out_dir.join(format!("spx_ce_power_diff_{}.svg", preset.as_str()));
    write_polygon_heatmap_svg(
        &svg_path,
        hex_2d.points_2d(),
        hex_2d.verts_per_cell(),
        hex_2d.cell_vertices(),
        &cmp.diff_pct,
        Some(&zone_ids),
        &HeatmapSpec {
            title: &title,
            subtitle: &subtitle,
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "(P_Atome - P_OpenMC) / P_OpenMC [%]",
            colormap: ColorMap::RdBu,
            show_cell_edges: true,
        },
    )
    .map_err(|e| format!("write svg '{}': {e}", svg_path.display()))
}

// - structures section                                                               - //

/// `OpenMC` `CE` comparison metrics (`k_eff`, `C - E` reactivity `[pcm]`, `MOX` power diffs and
/// `C3` folding asymmetry `[%]`), filled with `NaN` when no statepoint is supplied.
struct OpenMcEvalMetrics {
    sp_label: String,
    k_eff: f64,
    k_std_pcm: f64,
    dk_pcm: f64,
    drho_pcm: f64,
    mox_rms_pct: f64,
    mox_max_pct: f64,
    ic_rms_pct: f64,
    oc_rms_pct: f64,
    atome_c3_asym_rms_pct: f64,
    openmc_c3_asym_rms_pct: f64,
    openmc_c3_asym_max_pct: f64,
    c3_folded_mox_rms_pct: f64,
    c3_folded_mox_max_pct: f64,
}

impl OpenMcEvalMetrics {
    // constructors

    /// Returns a placeholder populated with `"N/A"` and `NaN` metrics when no statepoint exists.
    fn absent() -> Self {
        Self {
            sp_label: "N/A".to_string(),
            k_eff: f64::NAN,
            k_std_pcm: f64::NAN,
            dk_pcm: f64::NAN,
            drho_pcm: f64::NAN,
            mox_rms_pct: f64::NAN,
            mox_max_pct: f64::NAN,
            ic_rms_pct: f64::NAN,
            oc_rms_pct: f64::NAN,
            atome_c3_asym_rms_pct: f64::NAN,
            openmc_c3_asym_rms_pct: f64::NAN,
            openmc_c3_asym_max_pct: f64::NAN,
            c3_folded_mox_rms_pct: f64::NAN,
            c3_folded_mox_max_pct: f64::NAN,
        }
    }
}

// - functions section                                                                - //

/// Loads the optional `OpenMC` statepoint, computes `k_eff` reactivity and `MOX` power `C - E`
/// metrics, and exports per-preset power comparison artifacts when tallies match `map`.
fn evaluate_openmc_comparison(
    sp_opt: Option<PathBuf>,
    out_dir: &Path,
    preset: SpxCorePreset,
    map: &CoreMap,
    k_aro: f64,
    sa_w: &[f64],
) -> Result<OpenMcEvalMetrics, String> {
    let Some(sp_path) = sp_opt else {
        return Ok(OpenMcEvalMetrics::absent());
    };
    let sp: OpenMcCoreStatepoint = load_openmc_core_statepoint(&sp_path, 1)
        .map_err(|e| format!("load OpenMC '{}': {e:?}", sp_path.display()))?;
    let mut metrics = OpenMcEvalMetrics {
        sp_label: sp_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("statepoint.h5")
            .to_string(),
        k_eff: sp.k_combined,
        k_std_pcm: sp.k_std * 1.0e5,
        dk_pcm: (k_aro - sp.k_combined) * 1.0e5,
        drho_pcm: reactivity_diff_pcm(sp.k_combined, k_aro),
        ..OpenMcEvalMetrics::absent()
    };
    if sp.bin_means.len() == map.assemblies.len() {
        let p_cmp = compare_mox_sa_powers(map, sa_w, &sp.bin_means)?;
        write_power_comparison_outputs(out_dir, preset, map, &p_cmp)?;
        metrics.mox_rms_pct = p_cmp.mox_rms_pct;
        metrics.mox_max_pct = p_cmp.mox_max_pct;
        metrics.ic_rms_pct = p_cmp.ic_rms_pct;
        metrics.oc_rms_pct = p_cmp.oc_rms_pct;
        metrics.atome_c3_asym_rms_pct = p_cmp.atome_c3_asym_rms_pct;
        metrics.openmc_c3_asym_rms_pct = p_cmp.openmc_c3_asym_rms_pct;
        metrics.openmc_c3_asym_max_pct = p_cmp.openmc_c3_asym_max_pct;
        metrics.c3_folded_mox_rms_pct = p_cmp.c3_folded_mox_rms_pct;
        metrics.c3_folded_mox_max_pct = p_cmp.c3_folded_mox_max_pct;
    }
    Ok(metrics)
}

// - structures section                                                               - //

/// Solved `ARO`, `ARI`, inner-6, outer-15, `SAC-3`, and optional critical-`SCP` states for one
/// preset.
struct RodStatesOut {
    k_aro: f64,
    k_ari: f64,
    k_in6: f64,
    k_out15: f64,
    k_sac3: f64,
    sa_w: Vec<f64>,
    crit_status: String,
    crit_ins: f64,
    k_crit: f64,
}

// - functions section                                                                - //

/// Solves `ARO`, `ARI`, inner-6, outer-15, `SAC-3`, and optional critical `SCP` insertion states
/// for a single Superphénix preset.
#[allow(
    clippy::too_many_arguments,
    reason = "solves ARO, ARI, inner-6, outer-15, SAC-3, and critical SCP insertion for one preset"
)]
fn solve_preset_rods_and_crit(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    ax_kinds: &[AxialZoneKind],
    lut: SpxRegionIndices,
    opts: &SpxCeBenchOpts,
    backend: &mut ComputeBackend,
) -> Result<RodStatesOut, String> {
    let regs_aro = spx_regions_3d(map, ctx.mesh, ax_kinds, lut, (0.0, 0.0, 0.0))?;
    let regs_ari = spx_regions_3d(map, ctx.mesh, ax_kinds, lut, (1.0, 1.0, 0.0))?;
    let regs_in6 = spx_regions_3d(map, ctx.mesh, ax_kinds, lut, (1.0, 0.0, 0.0))?;
    let regs_out15 = spx_regions_3d(map, ctx.mesh, ax_kinds, lut, (0.0, 1.0, 0.0))?;
    let regs_sac3 = spx_regions_3d(map, ctx.mesh, ax_kinds, lut, (0.0, 0.0, 1.0))?;

    let n_cols = map.assemblies.len() * ctx.mesh.nz();
    let rho_na = SodiumFinkLeibowitz
        .density(Kelvin::new(opts.t_na_k), Pascal::new(2.0e5))
        .unwrap_or(865.0);
    let t_f_vec = vec![opts.t_fuel_k; n_cols];
    let t_n_vec = vec![opts.t_na_k; n_cols];
    let rho_vec = vec![rho_na; n_cols];

    let (op_aro, phi_aro, k_aro, xs_aro) = solve_spx_eig_state_xs_with_mode(
        ctx,
        &regs_aro,
        (&t_f_vec, &t_n_vec, &rho_vec),
        None,
        opts.hom_ce,
        backend,
    )?;
    let sa_w =
        compute_sa_fission_power(&op_aro, &phi_aro, ctx.mesh, map.assemblies.len())?;

    let (_, phi_ari, k_ari, xs_ari) = solve_spx_eig_state_xs_with_mode(
        ctx,
        &regs_ari,
        (&t_f_vec, &t_n_vec, &rho_vec),
        Some((&phi_aro, k_aro)),
        opts.hom_ce,
        backend,
    )?;
    let (_, _, k_in6, _) = solve_spx_eig_state_xs_with_mode(
        ctx,
        &regs_in6,
        (&t_f_vec, &t_n_vec, &rho_vec),
        Some((&phi_aro, k_aro)),
        opts.hom_ce,
        backend,
    )?;
    let (_, _, k_out15, _) = solve_spx_eig_state_xs_with_mode(
        ctx,
        &regs_out15,
        (&t_f_vec, &t_n_vec, &rho_vec),
        Some((&phi_ari, k_ari)),
        opts.hom_ce,
        backend,
    )?;
    let (_, _, k_sac3, _) = solve_spx_eig_state_xs_with_mode(
        ctx,
        &regs_sac3,
        (&t_f_vec, &t_n_vec, &rho_vec),
        Some((&phi_aro, k_aro)),
        opts.hom_ce,
        backend,
    )?;

    let (crit_status, crit_ins, k_crit) = if opts.critical_search {
        search_critical_scp_ins(
            ctx,
            map,
            ax_kinds,
            &xs_aro,
            &xs_ari,
            (k_aro, k_ari),
            &phi_aro,
            backend,
        )?
    } else {
        ("SKIPPED".to_string(), 0.0, k_aro)
    };

    Ok(RodStatesOut {
        k_aro,
        k_ari,
        k_in6,
        k_out15,
        k_sac3,
        sa_w,
        crit_status,
        crit_ins,
        k_crit,
    })
}

/// Builds the preset core mesh, solves all control-bank configurations, evaluates optional `OpenMC`
/// `CE` comparisons, and computes bank worths and rod shadowing `[pcm]`.
#[allow(
    clippy::too_many_arguments,
    reason = "evaluates one Superphénix preset against ARO/ARI/critical banks and optional OpenMC statepoint"
)]
fn run_preset_ce_eval(
    out_dir: &Path,
    preset: SpxCorePreset,
    bundle: &atome_data::NuclearDataBundle,
    lut: SpxRegionIndices,
    opts: &SpxCeBenchOpts,
    sp_opt: Option<PathBuf>,
    backend: &mut ComputeBackend,
) -> Result<PresetCeSummary, String> {
    let t0 = Instant::now();
    let map = load_spx_core_map_for_preset(Some(preset))?.map;
    let inv = map.validate().map_err(|e| format!("preset map: {e:?}"))?;
    let ng = bundle.manifest().num_groups;
    let (subdiv, nz) = opts.precision.effective_spx_grid(ng);
    let nz_segs = atome_kernel::axial::axial_zone_layers(nz)
        .ok_or_else(|| format!("invalid nz {nz}"))?;
    let (mesh, ax_kinds, _regs_aro) =
        build_spx_hex_z_mesh(&map, subdiv, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;

    let pattern = atome_neutronics::MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let ctx = SpxSolveCtx {
        bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &opts.precision.eigen_tol,
        cmfd: Some(CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        }),
    };

    let rods = solve_preset_rods_and_crit(&ctx, &map, &ax_kinds, lut, opts, backend)?;
    let ce = evaluate_openmc_comparison(
        sp_opt, out_dir, preset, &map, rods.k_aro, &rods.sa_w,
    )?;
    let drho_21 = reactivity_diff_pcm(rods.k_aro, rods.k_ari);
    let drho_in6 = reactivity_diff_pcm(rods.k_aro, rods.k_in6);
    let drho_out15 = reactivity_diff_pcm(rods.k_aro, rods.k_out15);
    let drho_sac3 = reactivity_diff_pcm(rods.k_aro, rods.k_sac3);

    Ok(PresetCeSummary {
        preset: preset.as_str().to_string(),
        n_mox_sas: inv.n_ic_mox + inv.n_oc_mox,
        n_dimep_sas: inv.n_dimep,
        n_mox_pins: inv.total_mox_pins,
        n_rb_pins: inv.total_rb_pins,
        k_aro: rods.k_aro,
        k_ari: rods.k_ari,
        drho_21scp_pcm: drho_21,
        drho_scp_inner6_pcm: drho_in6,
        drho_scp_outer15_pcm: drho_out15,
        drho_sac3_pcm: drho_sac3,
        scp_shadowing_pcm: drho_21 - (drho_in6 + drho_out15),
        crit_status: rods.crit_status,
        crit_scp_ins_frac: rods.crit_ins,
        crit_scp_height_cm: (1.0 - rods.crit_ins) * 100.0,
        k_at_crit: rods.k_crit,
        openmc_statepoint: ce.sp_label,
        openmc_k_eff: ce.k_eff,
        openmc_k_std_pcm: ce.k_std_pcm,
        ce_dk_pcm: ce.dk_pcm,
        ce_drho_pcm: ce.drho_pcm,
        mox_power_rms_pct: ce.mox_rms_pct,
        mox_power_max_pct: ce.mox_max_pct,
        ic_power_rms_pct: ce.ic_rms_pct,
        oc_power_rms_pct: ce.oc_rms_pct,
        atome_c3_asym_rms_pct: ce.atome_c3_asym_rms_pct,
        openmc_c3_asym_rms_pct: ce.openmc_c3_asym_rms_pct,
        openmc_c3_asym_max_pct: ce.openmc_c3_asym_max_pct,
        c3_folded_mox_rms_pct: ce.c3_folded_mox_rms_pct,
        c3_folded_mox_max_pct: ce.c3_folded_mox_max_pct,
        wall_time_s: t0.elapsed().as_secs_f64(),
    })
}

/// Writes the multi-preset CSV and human-readable `C - E` summary report into `out_dir`.
fn write_ce_summary_files(
    out_dir: &Path,
    summary: &SpxCeBenchSummary,
) -> Result<(), String> {
    let mut csv = String::from(
        "preset,n_mox_sas,n_dimep_sas,n_mox_pins,n_rb_pins,k_aro,k_ari,drho_21scp_pcm,drho_scp_inner6_pcm,drho_scp_outer15_pcm,drho_sac3_pcm,scp_shadowing_pcm,crit_status,crit_scp_ins_frac,crit_scp_height_cm,k_at_crit,openmc_statepoint,openmc_k_eff,openmc_k_std_pcm,ce_dk_pcm,ce_drho_pcm,mox_power_rms_pct,mox_power_max_pct,ic_power_rms_pct,oc_power_rms_pct,wall_time_s\n",
    );
    let mut report = String::from(
        "Superphenix Multi-Preset & OpenMC CE C - E Summary\n==================================================\n",
    );
    for p in &summary.presets {
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{:.8},{:.8},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.6},{:.2},{:.7},{},{:.8},{:.2},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.3}",
            p.preset,
            p.n_mox_sas,
            p.n_dimep_sas,
            p.n_mox_pins,
            p.n_rb_pins,
            p.k_aro,
            p.k_ari,
            p.drho_21scp_pcm,
            p.drho_scp_inner6_pcm,
            p.drho_scp_outer15_pcm,
            p.drho_sac3_pcm,
            p.scp_shadowing_pcm,
            p.crit_status,
            p.crit_scp_ins_frac,
            p.crit_scp_height_cm,
            p.k_at_crit,
            p.openmc_statepoint,
            p.openmc_k_eff,
            p.openmc_k_std_pcm,
            p.ce_dk_pcm,
            p.ce_drho_pcm,
            p.mox_power_rms_pct,
            p.mox_power_max_pct,
            p.ic_power_rms_pct,
            p.oc_power_rms_pct,
            p.wall_time_s
        );
        let _ = writeln!(
            report,
            "[{}] MOX={} DIMEP={} k_ARO={:.6} k_ARI={:.6} 21-SCP={:+.1}pcm (in6={:+.1}, out15={:+.1}, shadow={:+.1}) SAC3={:+.1}pcm | {} ins={:.4} (H={:.1}cm, k={:.6}) | OpenMC={} dk={:+.1}pcm RMS={:.3}% C3-asym(A={:.4}%, E={:.3}%/max={:.3}%) C3-fold={:.3}% (max={:.3}%) ({:.1}s)",
            p.preset,
            p.n_mox_sas,
            p.n_dimep_sas,
            p.k_aro,
            p.k_ari,
            p.drho_21scp_pcm,
            p.drho_scp_inner6_pcm,
            p.drho_scp_outer15_pcm,
            p.scp_shadowing_pcm,
            p.drho_sac3_pcm,
            p.crit_status,
            p.crit_scp_ins_frac,
            p.crit_scp_height_cm,
            p.k_at_crit,
            p.openmc_statepoint,
            p.ce_dk_pcm,
            p.mox_power_rms_pct,
            p.atome_c3_asym_rms_pct,
            p.openmc_c3_asym_rms_pct,
            p.openmc_c3_asym_max_pct,
            p.c3_folded_mox_rms_pct,
            p.c3_folded_mox_max_pct,
            p.wall_time_s
        );
    }
    fs::write(out_dir.join("spx_ce_summary.csv"), csv)
        .map_err(|e| format!("write spx_ce_summary.csv: {e}"))?;

    let mut cross =
        String::from("transition,atome_drho_pcm,openmc_drho_pcm,ce_drho_diff_pcm\n");
    let find_p = |tag: &str| summary.presets.iter().find(|p| p.preset == tag);
    let write_trans =
        |buf: &mut String, label: &str, a: &PresetCeSummary, b: &PresetCeSummary| {
            let da = reactivity_diff_pcm(a.k_aro, b.k_aro);
            let (de, diff) = if a.openmc_k_eff.is_finite() && b.openmc_k_eff.is_finite() {
                let e = reactivity_diff_pcm(a.openmc_k_eff, b.openmc_k_eff);
                (e, da - e)
            } else {
                (f64::NAN, f64::NAN)
            };
            let _ = writeln!(buf, "{label},{da:.2},{de:.2},{diff:.2}");
        };
    if let (Some(c1d), Some(cmp)) = (find_p("c1d"), find_p("cmp")) {
        write_trans(&mut cross, "c1d_to_cmp_33_dummies", c1d, cmp);
    }
    if let (Some(cmp), Some(nom)) = (find_p("cmp"), find_p("nominal")) {
        write_trans(&mut cross, "cmp_to_nominal_18_dimep", cmp, nom);
    }
    fs::write(out_dir.join("spx_ce_cross_presets.csv"), cross)
        .map_err(|e| format!("write spx_ce_cross_presets.csv: {e}"))?;
    let _ = writeln!(
        report,
        "Cross-preset: C1D->CMP={:.1} pcm | CMP->Nominal={:.1} pcm | xs_mode={} | total={:.1}s",
        summary.drho_c1d_to_cmp_pcm,
        summary.drho_cmp_to_nominal_pcm,
        summary.xs_mode,
        summary.wall_time_s
    );
    fs::write(out_dir.join("spx_ce_report.txt"), report)
        .map_err(|e| format!("write spx_ce_report.txt: {e}"))?;
    Ok(())
}

/// Runs the multi-preset Superphénix (`CMP` / `C1D` / `Nominal`) and optional `OpenMC` CE
/// `C - E` validation suite using CPU or CUDA backend.
///
/// # Errors
/// Returns `Err(String)` if bundle loading, neutronics solves, `OpenMC` statepoint loading,
/// or output file writing fails.
pub(crate) fn run_spx_ce_bench_with_backend(
    out_dir: &Path,
    opts: &SpxCeBenchOpts,
    backend: &mut ComputeBackend,
) -> Result<SpxCeBenchSummary, String> {
    if opts.presets.is_empty() {
        return Err("spx-ce-bench requires at least one preset".to_string());
    }
    let t_total = Instant::now();
    backend.begin_stage();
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
    let mut results = Vec::with_capacity(opts.presets.len());

    for &preset in &opts.presets {
        let sp_opt =
            resolve_preset_statepoint(opts.openmc_dir.as_deref(), preset, single);
        results.push(run_preset_ce_eval(
            out_dir, preset, &bundle, lut, opts, sp_opt, backend,
        )?);
    }

    let find_k = |tag: &str| results.iter().find(|r| r.preset == tag).map(|r| r.k_aro);
    let drho_c1d_to_cmp_pcm = match (find_k("c1d"), find_k("cmp")) {
        (Some(k1), Some(k2)) => reactivity_diff_pcm(k1, k2),
        _ => f64::NAN,
    };
    let drho_cmp_to_nominal_pcm = match (find_k("cmp"), find_k("nominal")) {
        (Some(k1), Some(k2)) => reactivity_diff_pcm(k1, k2),
        _ => f64::NAN,
    };
    let summary = SpxCeBenchSummary {
        presets: results,
        drho_c1d_to_cmp_pcm,
        drho_cmp_to_nominal_pcm,
        xs_mode: if opts.hom_ce {
            "hom_ce".to_string()
        } else {
            "bundle_het".to_string()
        },
        wall_time_s: t_total.elapsed().as_secs_f64(),
    };
    write_ce_summary_files(out_dir, &summary)?;
    Ok(summary)
}

// - constants section                                                                - //

/// Usage string printed on CLI argument errors for `atome-cli spx-ce-bench`.
const SPX_CE_USAGE: &str = "usage: atome-cli spx-ce-bench <out_dir> [--presets cmp,c1d,nominal|all] [--bundle <dir>] [--openmc-dir <dir>] [--precision fast|standard|fine|ultra|extreme] [--t-fuel <K>] [--t-na <K>] [--hom-ce] [--no-crit] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>]";

// - functions section                                                                - //

/// Parses CLI options for `atome-cli spx-ce-bench`, returning
/// `(out_dir, opts, backend_name, device_ordinal, ptx_cache_dir)`.
fn parse_spx_ce_args(
    args: &[String],
) -> Result<(PathBuf, SpxCeBenchOpts, String, usize, Option<PathBuf>), String> {
    let dir = args.get(2).ok_or_else(|| SPX_CE_USAGE.to_owned())?;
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
    let mut opts = SpxCeBenchOpts {
        precision: prec,
        ..SpxCeBenchOpts::default()
    };
    let mut backend_str = "cpu".to_owned();
    let mut device = 0_usize;
    let mut ptx_cache_opt = std::env::var_os("ATOME_PTX_CACHE_DIR").map(PathBuf::from);
    let mut k = 0_usize;
    while k < rest.len() {
        let j = rest[k];
        let flag = args[j].as_str();
        if flag == "--no-crit" {
            opts.critical_search = false;
            k += 1;
            continue;
        }
        if flag == "--hom-ce" {
            opts.hom_ce = true;
            k += 1;
            continue;
        }
        let val = args
            .get(j + 1)
            .ok_or_else(|| format!("missing value after {flag}\n{SPX_CE_USAGE}"))?
            .as_str();
        match flag {
            "--presets" | "--preset" => {
                if val.eq_ignore_ascii_case("all") {
                    opts.presets = vec![
                        SpxCorePreset::Cmp,
                        SpxCorePreset::C1d,
                        SpxCorePreset::Nominal,
                    ];
                } else {
                    opts.presets = val
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            SpxCorePreset::parse(s)
                                .map_err(|e| format!("preset '{s}': {e:?}"))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                }
            }
            "--bundle" => opts.bundle_dir = Some(PathBuf::from(val)),
            "--openmc-dir" => opts.openmc_dir = Some(PathBuf::from(val)),
            "--t-fuel" => {
                opts.t_fuel_k = val
                    .parse()
                    .map_err(|_| format!("invalid --t-fuel '{val}'"))?;
            }
            "--t-na" => {
                opts.t_na_k =
                    val.parse().map_err(|_| format!("invalid --t-na '{val}'"))?;
            }
            "--backend" => val.clone_into(&mut backend_str),
            "--device" => {
                device = val
                    .parse()
                    .map_err(|_| format!("invalid --device '{val}'"))?;
            }
            "--ptx-cache" => ptx_cache_opt = Some(PathBuf::from(val)),
            other => {
                return Err(format!(
                    "spx-ce-bench: unknown flag '{other}'\n{SPX_CE_USAGE}"
                ));
            }
        }
        k += 2;
    }
    Ok((PathBuf::from(dir), opts, backend_str, device, ptx_cache_opt))
}

/// CLI entry point for `atome-cli spx-ce-bench`.
#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI dispatch prints multi-preset C - E results and usage"
)]
pub(crate) fn dispatch_spx_ce_bench(args: &[String]) -> ExitCode {
    let (dir, opts, backend_str, device, ptx_cache_opt) = match parse_spx_ce_args(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let _ = (device, &ptx_cache_opt);
    let backend_res = match backend_str.as_str() {
        "cpu" => Ok(ComputeBackend::Cpu),
        #[cfg(feature = "cuda")]
        "gpu" => crate::backend::CudaBackendCtx::init(
            device,
            &crate::gpu::bench::ptx_cache_dir_from_opt(ptx_cache_opt),
        )
        .map(ComputeBackend::Cuda),
        other => Err(format!("backend '{other}' unavailable")),
    };
    let mut backend = match backend_res {
        Ok(b) => b,
        Err(e) => {
            eprintln!("spx-ce-bench backend error: {e}");
            return ExitCode::from(2);
        }
    };
    match run_spx_ce_bench_with_backend(&dir, &opts, &mut backend) {
        Ok(s) => {
            for p in &s.presets {
                println!(
                    "spx-ce-bench [{}]: k_ARO={:.6} 21-SCP={:+.1}pcm crit={}@{:.4} OpenMC={} dk={:+.1}pcm RMS={:.3}% ({:.2}s)",
                    p.preset,
                    p.k_aro,
                    p.drho_21scp_pcm,
                    p.crit_status,
                    p.crit_scp_ins_frac,
                    p.openmc_statepoint,
                    p.ce_dk_pcm,
                    p.mox_power_rms_pct,
                    p.wall_time_s
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("spx-ce-bench error: {e}");
            ExitCode::from(1)
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests unwrap validated temporary spx-ce-bench outputs"
)]
mod tests {
    use super::*;

    #[test]
    fn compare_mox_sa_powers_is_exact_on_identity_and_detects_tilt() {
        let map = CoreMap::superphenix_919().unwrap();
        let mut p_a = vec![0.0_f64; 919];
        let mut p_e = vec![0.0_f64; 919];
        for (i, sa) in map.assemblies.iter().enumerate() {
            if matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            ) {
                p_a[i] = 10.0;
                p_e[i] = 2.5;
            }
        }
        let id = compare_mox_sa_powers(&map, &p_a, &p_e).unwrap();
        assert!(id.mox_rms_pct < 1.0e-12);
        assert!(id.mox_max_pct < 1.0e-12);

        let first_mox = map
            .assemblies
            .iter()
            .position(|a| a.zone == AssemblyZone::InnerCoreMox)
            .unwrap();
        p_a[first_mox] *= 1.02;
        let tilted = compare_mox_sa_powers(&map, &p_a, &p_e).unwrap();
        assert!(tilted.mox_max_pct > 1.5);
        assert!(tilted.ic_rms_pct > 0.0);
    }

    #[test]
    fn compare_mox_sa_powers_c3_folding_cancels_azimuthal_dipole() {
        let map = CoreMap::superphenix_919().unwrap();
        let mut p_a = vec![0.0_f64; 919];
        let mut p_e = vec![0.0_f64; 919];
        let r_max = usize_to_f64(map.outer_ring.max(1));
        for (i, sa) in map.assemblies.iter().enumerate() {
            if matches!(
                sa.zone,
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox
            ) {
                let radial = 1.0 - 0.15 * (usize_to_f64(sa.ring) / r_max);
                let x_norm = (f64::from(sa.q) + 0.5 * f64::from(sa.r)) / r_max;
                p_a[i] = radial;
                p_e[i] = radial * (1.0 + 0.10 * x_norm);
            }
        }
        let cmp = compare_mox_sa_powers(&map, &p_a, &p_e).unwrap();
        assert!(cmp.atome_c3_asym_rms_pct < 1.0e-12);
        assert!(cmp.openmc_c3_asym_rms_pct > 2.0);
        assert!(cmp.mox_rms_pct > 2.0);
        assert!(cmp.c3_folded_mox_rms_pct < 1.0e-12);
        assert!(cmp.c3_folded_mox_max_pct < 1.0e-12);
    }

    #[test]
    fn spx_ce_bench_fast_runs_cmp_c1d_nominal_and_orders_reactivities() {
        let dir = std::env::temp_dir().join("atome_cli_spx_ce_fast_test");
        let _ = fs::remove_dir_all(&dir);
        let opts = SpxCeBenchOpts {
            precision: SimPrecision::fast(),
            ..SpxCeBenchOpts::default()
        };
        let mut backend = ComputeBackend::Cpu;
        let summary = run_spx_ce_bench_with_backend(&dir, &opts, &mut backend).unwrap();
        assert_eq!(summary.presets.len(), 3);
        let c1d = &summary.presets[1];
        let cmp = &summary.presets[0];
        let nom = &summary.presets[2];
        assert!(c1d.k_aro < cmp.k_aro && cmp.k_aro < nom.k_aro);
        assert!(cmp.drho_21scp_pcm < 0.0);
        assert!(summary.drho_c1d_to_cmp_pcm > 0.0);
        assert!(summary.drho_cmp_to_nominal_pcm > 0.0);
        assert!(dir.join("spx_ce_summary.csv").is_file());
        assert!(dir.join("spx_ce_cross_presets.csv").is_file());
        assert!(dir.join("spx_ce_report.txt").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_spx_ce_args_accepts_hom_ce_flag() {
        let base_args: Vec<String> = ["atome-cli", "spx-ce-bench", "out_dir"]
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();
        let (_, opts_default, _, _, _) = parse_spx_ce_args(&base_args).unwrap();
        assert!(!opts_default.hom_ce);

        let hom_args: Vec<String> = [
            "atome-cli",
            "spx-ce-bench",
            "out_dir",
            "--presets",
            "cmp",
            "--hom-ce",
        ]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
        let (_, opts_hom, _, _, _) = parse_spx_ce_args(&hom_args).unwrap();
        assert!(opts_hom.hom_ce);
    }

    #[test]
    fn spx_ce_bench_hom_ce_zeroes_escape_xs_and_runs_cleanly() {
        let dir = std::env::temp_dir().join("atome_cli_spx_ce_hom_flag_test");
        let _ = fs::remove_dir_all(&dir);
        let mut backend = ComputeBackend::Cpu;
        let opts_het = SpxCeBenchOpts {
            presets: vec![SpxCorePreset::Cmp],
            precision: SimPrecision::fast(),
            hom_ce: false,
            ..SpxCeBenchOpts::default()
        };
        let opts_hom = SpxCeBenchOpts {
            presets: vec![SpxCorePreset::Cmp],
            precision: SimPrecision::fast(),
            hom_ce: true,
            ..SpxCeBenchOpts::default()
        };
        let s_het =
            run_spx_ce_bench_with_backend(&dir.join("het"), &opts_het, &mut backend)
                .unwrap();
        let s_hom =
            run_spx_ce_bench_with_backend(&dir.join("hom"), &opts_hom, &mut backend)
                .unwrap();
        assert!(s_het.presets[0].k_aro.is_finite() && s_het.presets[0].k_aro > 0.0);
        assert!(s_hom.presets[0].k_aro.is_finite() && s_hom.presets[0].k_aro > 0.0);
        let rep = fs::read_to_string(dir.join("hom").join("spx_ce_report.txt")).unwrap();
        assert!(rep.contains("xs_mode=hom_ce"));
        let _ = fs::remove_dir_all(&dir);
    }
}
