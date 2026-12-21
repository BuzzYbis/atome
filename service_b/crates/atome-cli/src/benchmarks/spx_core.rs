// SPDX-License-Identifier: MIT

//! Milestone 7a Superphénix Start-Up Part I (`919`-hex full core / `307`-hex sector,
//! `117,493` reconstructed pin powers, `941` explicit TDMA pins, Doppler, Na-void, discrete
//! adjoint kinetics, and CSD S-curve) benchmark driver.

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use atome_data::{
    AssemblyZone, CoreBoundaryInputs, CoreMap, CsrMatrixF64, DecayHeatMetadata,
    EV_TO_JOULE, EigenTol, EscapeXsMetadata, FluxVec, Kelvin, KgPerS, MacroXsField,
    Manifest, NuclearDataBundle, NuclideData, Pascal, PinReconResult, SpxCorePreset,
    SpxStartupResult, ThField, ThermalHydraulicsModel,
    encode_strictly_ascending_f64_keys, reconstruct_core_pin_powers,
};
use atome_kernel::axial::{AXIAL_MAX_LAYERS, axial_zone_layers};
use atome_kernel::cast::{u32_to_usize, u64_to_f64, usize_to_f64, usize_to_u32};
use atome_kernel::hexgeom::prism_cell_index;
use atome_kernel::perm::validate_index_map;
use atome_mesh::{
    AxialCoord, AxialZoneKind, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision,
    HexZMesh, SpxRegionIndices, build_core_regions_3d, build_superphenix_axial_z_edges,
};
use atome_neutronics::{
    BondarenkoXsProvider, CmfdConfig, EigenConfig, FvmNeutronicsSolver, KineticsParams,
    MeshSparsityPattern, MultiGroupOperator, NeutronicsOperator, PrecondKind,
    TransportMode, compute_kinetics_params, normalize_power,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, ClosureScales, CoolantEos,
    CoupledSteadySolution, MultiChannelThModel, PeakPinSummary, SodiumFinkLeibowitz,
    ThModelConfig, ThSpatialMapper, build_spx_core_channels, solve_paired_peak_pins,
    steady_energy_balance_rel_error,
};
use atome_viz::charts::write_line_chart_svg;
use atome_viz::heatmap::{
    CategoricalMapSpec, ColorMap, HeatmapSpec, write_categorical_polygon_map_svg,
    write_polygon_heatmap_svg,
};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter};

use crate::backend::ComputeBackend;
use crate::demos::transient::{
    TransientNucSpec, jeff8_lambdas, make_transient_2g_nuclide,
};
use crate::precision::{PrecisionTier, SimPrecision};
use crate::write_vtk_mesh;

// - structures section                                                               - //

/// Execution options for Superphénix Start-Up (`spx-bench`) and `spx-scorecard`.
#[derive(Clone, Debug)]
pub struct SpxBenchOpts {
    /// Optional external Schema v1.0/v1.5 bundle directory (e.g., Colab `JEFF-3.3` ECCO-33).
    pub bundle_dir: Option<PathBuf>,
    /// Simulate the connected `120°` (`307`-hex) rotational symmetry sector instead of `919`-hex
    /// (exact quotient of the full core with `Hex1` only; rejected with `Tri(k)`).
    pub sector_120: bool,
    /// Planar assembly tessellation (`Hex1` = 1 cell/hex or `Tri(1)` = 6 wedges/hex).
    pub subdivision: HexSubdivision,
    /// Optional override for total axial layers, split exactly over the five axial zones by the
    /// Creusot-proved `C25` allocation (defaults to `18`, or `8` when `fast == true`).
    pub nz_override: Option<usize>,
    /// Fast smoke configuration (`8` axial layers, compact CSD curve) for unit tests.
    pub fast: bool,
    /// Optional unified precision configuration (`fast | standard | fine | ultra | extreme`).
    pub precision: Option<SimPrecision>,
    /// Optional Superphénix commissioning core preset (`cmp | nominal | c1d`).
    pub preset: Option<SpxCorePreset>,
}

impl Default for SpxBenchOpts {
    fn default() -> Self {
        Self {
            bundle_dir: None,
            sector_120: false,
            subdivision: HexSubdivision::Hex1,
            nz_override: None,
            fast: false,
            precision: None,
            preset: None,
        }
    }
}

impl SpxBenchOpts {
    // constructors

    /// Builds [`SpxBenchOpts`] driven by a unified [`SimPrecision`] configuration.
    #[must_use]
    pub fn from_precision(prec: SimPrecision) -> Self {
        Self {
            bundle_dir: None,
            sector_120: false,
            subdivision: prec.spx_subdiv,
            nz_override: Some(prec.spx_nz),
            fast: matches!(prec.tier, PrecisionTier::Fast),
            precision: Some(prec),
            preset: None,
        }
    }
}

// - functions section                                                                - //

/// Generates normalized ring-major intra-assembly pin form factors for `outer_ring` hex rings with
/// quadratic radial tilt `slope` and slight corner-pin peaking (`1.008` vs `0.998`).
pub(crate) fn make_ring_form_factors(outer_ring: usize, slope: f64) -> Vec<f64> {
    let n_pin = 3 * outer_ring * (outer_ring + 1) + 1;
    let mut raw = vec![1.0_f64; n_pin];
    let mut idx = 1_usize;
    for ring in 1..=outer_ring {
        let len = 6 * ring;
        let rf = usize_to_f64(ring) / usize_to_f64(outer_ring);
        let val_r = 1.0 + slope * (rf * rf - 0.45);
        for pos in 0..len {
            let corner_mod = if pos % ring == 0 { 1.008 } else { 0.998 };
            raw[idx] = val_r * corner_mod;
            idx += 1;
        }
    }
    let mean = raw.iter().sum::<f64>() / usize_to_f64(n_pin);
    raw.into_iter().map(|v| v / mean).collect()
}

/// Builds the 10 starter synthetic 2-group nuclide tables for the builtin Superphénix `v1.5` bundle.
fn builtin_spx_nuclides() -> Vec<NuclideData> {
    vec![
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 922_350,
            mass: 235.0439,
            sig_c: [0.06, 0.45],
            sig_f: [1.55, 1.95],
            nu: [2.62, 2.48],
            s0_col0: [4.6, 0.25],
            s0_col1: [0.0, 6.2],
            kappa_tot_j: 3.23e-11,
            capt_f_grid: [1.00, 1.01, 1.10, 1.08],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 922_380,
            mass: 238.0508,
            sig_c: [0.065, 0.31],
            sig_f: [0.11, 0.0],
            nu: [2.75, 0.0],
            s0_col0: [4.8, 0.36],
            s0_col1: [0.0, 6.4],
            kappa_tot_j: 3.25e-11,
            capt_f_grid: [1.00, 1.02, 1.32, 1.26],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 942_390,
            mass: 239.0522,
            sig_c: [0.055, 0.42],
            sig_f: [1.90, 1.95],
            nu: [2.98, 2.88],
            s0_col0: [4.4, 0.22],
            s0_col1: [0.0, 6.1],
            kappa_tot_j: 3.32e-11,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 942_400,
            mass: 240.0538,
            sig_c: [0.08, 0.56],
            sig_f: [0.42, 0.04],
            nu: [2.95, 2.85],
            s0_col0: [4.5, 0.20],
            s0_col1: [0.0, 6.0],
            kappa_tot_j: 3.30e-11,
            capt_f_grid: [1.0, 1.0, 1.08, 1.06],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 942_410,
            mass: 241.0568,
            sig_c: [0.06, 0.48],
            sig_f: [1.95, 2.15],
            nu: [3.02, 2.94],
            s0_col0: [4.5, 0.21],
            s0_col1: [0.0, 6.0],
            kappa_tot_j: 3.34e-11,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 110_230,
            mass: 22.9898,
            sig_c: [0.0005, 0.0022],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.3, 0.42],
            s0_col1: [0.0, 3.8],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 260_560,
            mass: 55.9349,
            sig_c: [0.004, 0.014],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.9, 0.24],
            s0_col1: [0.0, 4.4],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.00, 1.01, 1.12, 1.09],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 240_520,
            mass: 51.9405,
            sig_c: [0.003, 0.011],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.8, 0.22],
            s0_col1: [0.0, 4.1],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.00, 1.01, 1.10, 1.07],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 280_580,
            mass: 57.9353,
            sig_c: [0.006, 0.018],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [3.1, 0.20],
            s0_col1: [0.0, 4.6],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.00, 1.01, 1.10, 1.07],
        }),
        make_transient_2g_nuclide(TransientNucSpec {
            zai: 50_100,
            mass: 10.0129,
            sig_c: [0.42, 3.10],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.1, 0.05],
            s0_col1: [0.0, 2.5],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
    ]
}

/// Builds the builtin 11-region, 2-group, schema `1.5.0` Superphénix [`NuclearDataBundle`].
pub(crate) fn build_builtin_spx_v15_bundle() -> Result<NuclearDataBundle, String> {
    let temps = vec![300.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("spx sqrt_t: {e:?}"))?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("spx ln_s0: {e:?}"))?;
    let region_ids = vec![
        "ic_mox".to_string(),
        "oc_mox".to_string(),
        "rad_blanket".to_string(),
        "ax_blanket".to_string(),
        "scp_abs".to_string(),
        "scp_foll".to_string(),
        "sac_abs".to_string(),
        "dimep_dil".to_string(),
        "steel_refl".to_string(),
        "na_plenum".to_string(),
        "neutron_guide".to_string(),
    ];
    let n_reg = region_ids.len();
    let nuclides = builtin_spx_nuclides();
    let zais: Vec<u32> = nuclides.iter().map(|n| n.zai).collect();
    let delayed_lambda_s_inv = jeff8_lambdas();
    let manifest = Manifest {
        schema_version: "1.5.0".to_string(),
        library_id: "BUILTIN-SPX-V15-2G".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "builtin-spx-v15-2g".to_string(),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: vec![2.0e7, 5.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: delayed_lambda_s_inv.len(),
        delayed_lambda_s_inv,
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_grid.clone(),
        sigma0_grid_b_asc: s0_grid,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids,
        rx_names: vec![
            "total".into(),
            "absorption".into(),
            "capture".into(),
            "fission".into(),
            "n2n".into(),
            "np".into(),
            "nalpha".into(),
            "nu_fission".into(),
            "dest".into(),
        ],
        rx_ss_names: vec![
            "total".into(),
            "capture".into(),
            "fission".into(),
            "elastic".into(),
            "p1_transport".into(),
        ],
        nuclide_zais: zais,
    };
    let mut sph = vec![1.0_f64; n_reg * 2];
    sph[4 * 2] = 0.94;
    sph[4 * 2 + 1] = 0.86;
    sph[6 * 2] = 0.95;
    sph[6 * 2 + 1] = 0.88;
    let mut pin_recon = vec![None; n_reg];
    pin_recon[0] = Some(make_ring_form_factors(9, 0.06));
    pin_recon[1] = Some(make_ring_form_factors(9, 0.10));
    pin_recon[2] = Some(make_ring_form_factors(5, -0.22));
    NuclearDataBundle::try_new_with_pin_recon(
        manifest,
        vec![1.2e-9, 1.2e-8]
            .into_iter()
            .cycle()
            .take(n_reg * 2)
            .collect(),
        EscapeXsMetadata {
            bell_factor: 1.20,
            mean_chord_cm: vec![0.60; n_reg],
            dancoff: vec![0.30; n_reg * 2],
            sigma_e_cm_inv: vec![1.15; n_reg * 2],
        },
        DecayHeatMetadata::ans51_default_23(),
        Some(sph),
        Some(pin_recon),
        nuclides,
    )
    .map_err(|e| format!("builtin spx v15 bundle: {e:?}"))
}

/// Converts a dense row-major `33 × 33` matrix into a `CSR` matrix, retaining non-zeros and the
/// diagonal.
fn dense_to_csr_33(dense: &[f64]) -> Result<CsrMatrixF64, String> {
    let ng = 33_usize;
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row in 0..ng {
        for col in 0..ng {
            let v = dense[row * ng + col];
            if v > 0.0 || row == col {
                indices.push(usize_to_u32(col).map_err(|e| format!("csr col: {e:?}"))?);
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).map_err(|e| format!("csr ptr: {e:?}"))?);
    }
    let n_u32 = usize_to_u32(ng).map_err(|e| format!("csr dim: {e:?}"))?;
    Ok(CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    })
}

/// Evaluates normalized 33-group `ECCO-33` prompt (Watt) and `idel` delayed (Maxwellian) fission
/// spectra `(chi_p, chi_d)` (`chi_d` layout `[d * 33 + g]`).
fn ecco33_fission_spectra(idel: usize) -> (Vec<f64>, Vec<f64>) {
    let bounds = crate::validation::openmc_decks::ECCO33_BOUNDS_EV;
    let ng = 33_usize;
    let mut chi_p = Vec::with_capacity(ng);
    for g in 0..ng {
        let e_hi = bounds[g] * 1.0e-6;
        let e_lo = bounds[g + 1] * 1.0e-6;
        let e_mid = (e_hi * e_lo).sqrt();
        let de = (e_hi - e_lo).max(1.0e-12);
        let watt = (-e_mid / 0.988).exp() * (2.249 * e_mid).sqrt().sinh();
        chi_p.push((de * watt).max(1.0e-30));
    }
    let sum_p: f64 = chi_p.iter().sum();
    for v in &mut chi_p {
        *v /= sum_p;
    }
    let mut chi_d = Vec::with_capacity(idel * ng);
    for d in 0..idel {
        let t_mev = 0.40 + 0.02 * usize_to_f64(d);
        let mut row = Vec::with_capacity(ng);
        for g in 0..ng {
            let e_hi = bounds[g] * 1.0e-6;
            let e_lo = bounds[g + 1] * 1.0e-6;
            let e_mid = (e_hi * e_lo).sqrt();
            let de = (e_hi - e_lo).max(1.0e-12);
            let spec = (e_mid / t_mev).sqrt() * (-e_mid / t_mev).exp();
            row.push((de * spec).max(1.0e-30));
        }
        let sum_d: f64 = row.iter().sum();
        for v in &mut row {
            *v /= sum_d;
        }
        chi_d.extend(row);
    }
    (chi_p, chi_d)
}

/// Populates source column `src` of a dense `33 × 33` `P0` scattering matrix (`[dst * 33 + src]`)
/// conserving the lifted 2-group transfers `(s0_00, s0_01, s0_11)`.
fn fill_ecco33_scatter_col(
    s0_dense: &mut [f64],
    src: usize,
    s0_00: f64,
    s0_01: f64,
    s0_11: f64,
) {
    let ng = 33_usize;
    if src < 11 {
        let mut w_fast = Vec::with_capacity(11 - src);
        for dst in src..11 {
            let off = dst - src;
            w_fast.push(if off == 0 {
                3.5
            } else {
                (-0.55 * usize_to_f64(off)).exp()
            });
        }
        let sum_f: f64 = w_fast.iter().sum();
        for (off, &w) in w_fast.iter().enumerate() {
            s0_dense[(src + off) * ng + src] = s0_00 * (w / sum_f);
        }
        let slow_end = (src + 15).min(ng);
        let mut w_slow = Vec::with_capacity(slow_end - 11);
        for dst in 11..slow_end {
            w_slow.push((-0.45 * usize_to_f64(dst - 11)).exp());
        }
        let sum_s: f64 = w_slow.iter().sum();
        for (k, &w) in w_slow.iter().enumerate() {
            s0_dense[(11 + k) * ng + src] = s0_01 * (w / sum_s);
        }
    } else if src + 1 == ng {
        s0_dense[src * ng + src] = s0_11;
    } else {
        let end = (src + 8).min(ng);
        let mut w_res = Vec::with_capacity(end - src);
        for dst in src..end {
            let off = dst - src;
            w_res.push(if off == 0 {
                3.5
            } else {
                (-0.60 * usize_to_f64(off)).exp()
            });
        }
        let sum_r: f64 = w_res.iter().sum();
        for (off, &w) in w_res.iter().enumerate() {
            s0_dense[(src + off) * ng + src] = s0_11 * (w / sum_r);
        }
    }
}

/// Lifts one 2-group [`NuclideData`] entry into the 33-group `ECCO-33` structure using
/// energy-group mapping `0..11` (fast) and `11..33` (epithermal/resonance).
fn lift_spx_2g_nuclide_to_ecco33(
    nd2: &NuclideData,
    chi_p: &[f64],
    chi_d: &[f64],
) -> Result<NuclideData, String> {
    let (n_rx, n_ss, ng, idel) = (9_usize, 5_usize, 33_usize, 8_usize);
    let mut f_factors = Vec::with_capacity(n_ss * 2 * 2 * ng);
    for rx in 0..n_ss {
        for t in 0..2 {
            for s in 0..2 {
                let f0 = nd2.f_factors[((rx * 2 + t) * 2 + s) * 2];
                let f1 = nd2.f_factors[((rx * 2 + t) * 2 + s) * 2 + 1];
                for grp in 0..ng {
                    f_factors.push(if grp < 11 { f0 } else { f1 });
                }
            }
        }
    }
    let s0_00 = nd2.scatter_l[0].diag_entry(0);
    let s0_11 = nd2.scatter_l[0].diag_entry(1);
    let s0_01 = nd2.scatter_l[0].off_diag_column_sum(0);
    let mut s0_dense = vec![0.0_f64; ng * ng];
    let mut s1_dense = vec![0.0_f64; ng * ng];
    for src in 0..ng {
        fill_ecco33_scatter_col(&mut s0_dense, src, s0_00, s0_01, s0_11);
        let p1_scale = if src < 11 { 0.15 } else { 0.10 };
        s1_dense[src * ng + src] = p1_scale * s0_dense[src * ng + src];
    }
    let mut sigma_inf = vec![0.0_f64; n_rx * ng];
    let mut nu_prompt = Vec::with_capacity(ng);
    let mut nu_delayed = vec![0.0_f64; idel * ng];
    for grp in 0..ng {
        let c = usize::from(grp >= 11);
        let sc = nd2.sigma_inf[2 * 2 + c];
        let sf = nd2.sigma_inf[3 * 2 + c];
        let sa = sc + sf;
        let nup = nd2.nu_prompt[c];
        nu_prompt.push(nup);
        let mut nud_sum = 0.0_f64;
        for d in 0..idel {
            let nud = nd2.nu_delayed[d * 2 + c];
            nu_delayed[d * ng + grp] = nud;
            nud_sum += nud;
        }
        let col_sum_0: f64 = (0..ng).map(|dst| s0_dense[dst * ng + grp]).sum();
        sigma_inf[grp] = sa + col_sum_0;
        sigma_inf[ng + grp] = sa;
        sigma_inf[2 * ng + grp] = sc;
        sigma_inf[3 * ng + grp] = sf;
        sigma_inf[7 * ng + grp] = (nup + nud_sum) * sf;
        sigma_inf[8 * ng + grp] = sa;
    }
    let s0 = dense_to_csr_33(&s0_dense)?;
    let s1 = dense_to_csr_33(&s1_dense)?;
    Ok(NuclideData {
        zai: nd2.zai,
        atomic_mass_amu: nd2.atomic_mass_amu,
        decay_lambda_s_inv: nd2.decay_lambda_s_inv,
        lambda_sf_s_inv: nd2.lambda_sf_s_inv,
        kappa_prompt_j: nd2.kappa_prompt_j,
        kappa_decay_j: nd2.kappa_decay_j,
        kappa_capture_j: nd2.kappa_capture_j,
        sigma_inf,
        f_factors: f_factors.into(),
        scatter_l: vec![s0, s1],
        chi_prompt: chi_p.to_vec(),
        chi_delayed: chi_d.to_vec(),
        nu_prompt,
        nu_delayed,
        decay_branching: nd2.decay_branching.clone(),
        transmutation_branching: nd2.transmutation_branching.clone(),
        fission_yields: nd2.fission_yields.clone(),
    })
}

/// Builds the built-in 10-nuclide Superphénix Schema v1.5 bundle lifted onto the `33`-group
/// `ECCO-33` energy grid (`groups 0..11` fast, `11..33` resonance/slowing-down) with smooth
/// `chi_prompt`, `8x33` `chi_delayed`, `5x2x2x33` `f_factors`, `P0`/`P1` scattering conserving
/// `sig_t = sig_a + col_sum_0`, `11x33` `sph` (`scp_abs`/`sac_abs`) & `inv_velocity`, and
/// `pin_recon` (`ic_mox`, `oc_mox`, `rad_blanket`).
///
/// # Errors
/// Returns `Err(String)` if axis encoding, nuclide lifting, or bundle validation fails.
pub(crate) fn build_builtin_spx_ecco33_bundle() -> Result<NuclearDataBundle, String> {
    let ng = 33_usize;
    let temps = vec![300.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("spx33 sqrt_t: {e:?}"))?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("spx33 ln_s0: {e:?}"))?;
    let region_ids: Vec<String> = [
        "ic_mox",
        "oc_mox",
        "rad_blanket",
        "ax_blanket",
        "scp_abs",
        "scp_foll",
        "sac_abs",
        "dimep_dil",
        "steel_refl",
        "na_plenum",
        "neutron_guide",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let n_reg = region_ids.len();
    let delayed_lambda_s_inv = jeff8_lambdas();
    let (chi_p, chi_d) = ecco33_fission_spectra(delayed_lambda_s_inv.len());
    let nuclides: Vec<NuclideData> = builtin_spx_nuclides()
        .iter()
        .map(|nd2| lift_spx_2g_nuclide_to_ecco33(nd2, &chi_p, &chi_d))
        .collect::<Result<Vec<_>, _>>()?;
    let zais: Vec<u32> = nuclides.iter().map(|n| n.zai).collect();
    let bounds = crate::validation::openmc_decks::ECCO33_BOUNDS_EV;
    let manifest = Manifest {
        schema_version: "1.5.0".to_string(),
        library_id: "BUILTIN-SPX-ECCO33-V15".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "builtin-spx-ecco33-v15".to_string(),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: bounds.to_vec(),
        num_groups: ng,
        delayed_group_count: delayed_lambda_s_inv.len(),
        delayed_lambda_s_inv,
        legendre_order_max: 1,
        allow_upscatter: false,
        temperature_grid_k: temps,
        sqrt_t_grid: sqrt_t,
        sqrt_t_keys,
        sigma0_grid_b_raw: s0_grid.clone(),
        sigma0_grid_b_asc: s0_grid,
        ln_sigma0_grid_asc: ln_s0,
        ln_sigma0_keys: ln_s0_keys,
        sigma0_was_reversed: false,
        region_ids,
        rx_names: vec![
            "total".into(),
            "absorption".into(),
            "capture".into(),
            "fission".into(),
            "n2n".into(),
            "np".into(),
            "nalpha".into(),
            "nu_fission".into(),
            "dest".into(),
        ],
        rx_ss_names: vec![
            "total".into(),
            "capture".into(),
            "fission".into(),
            "elastic".into(),
            "p1_transport".into(),
        ],
        nuclide_zais: zais,
    };
    let m_n_kg = 1.674_927_498_04e-27_f64;
    let inv_v_row: Vec<f64> = (0..ng)
        .map(|g| {
            let e_mid = (bounds[g] * bounds[g + 1]).sqrt();
            let v_cm_s = (2.0 * e_mid * EV_TO_JOULE / m_n_kg).sqrt() * 100.0;
            1.0 / v_cm_s
        })
        .collect();
    let inv_vel: Vec<f64> = (0..n_reg).flat_map(|_| inv_v_row.iter().copied()).collect();
    let mut sph = vec![1.0_f64; n_reg * ng];
    for g in 0..ng {
        let (scp_v, sac_v) = if g < 11 { (0.94, 0.95) } else { (0.86, 0.88) };
        sph[4 * ng + g] = scp_v;
        sph[6 * ng + g] = sac_v;
    }
    let mut pin_recon = vec![None; n_reg];
    pin_recon[0] = Some(make_ring_form_factors(9, 0.06));
    pin_recon[1] = Some(make_ring_form_factors(9, 0.10));
    pin_recon[2] = Some(make_ring_form_factors(5, -0.22));
    NuclearDataBundle::try_new_with_pin_recon(
        manifest,
        inv_vel,
        EscapeXsMetadata {
            bell_factor: 1.20,
            mean_chord_cm: vec![0.60; n_reg],
            dancoff: vec![0.30; n_reg * ng],
            sigma_e_cm_inv: vec![1.15; n_reg * ng],
        },
        DecayHeatMetadata::ans51_default_23(),
        Some(sph),
        Some(pin_recon),
        nuclides,
    )
    .map_err(|e| format!("builtin spx ecco33 bundle: {e:?}"))
}

// - constants section                                                                - //

/// Region IDs the Superphénix model needs from a bundle.
const SPX_REGION_IDS: [&str; 10] = [
    "ic_mox",
    "oc_mox",
    "rad_blanket",
    "ax_blanket",
    "scp_abs",
    "scp_foll",
    "sac_abs",
    "dimep_dil",
    "steel_refl",
    "na_plenum",
];

// - functions section                                                                - //

/// Indices of the Superphénix regions in `bundle`, failing closed when any is missing: a
/// silent fallback would give control rods, reflectors or plena a fuel composition.
///
/// # Errors
/// Returns `Err(String)` listing every missing region ID.
pub(crate) fn resolve_spx_region_indices(
    bundle: &NuclearDataBundle,
) -> Result<SpxRegionIndices, String> {
    let regs = &bundle.manifest().region_ids;
    let mut idx = [0_usize; SPX_REGION_IDS.len()];
    let mut missing = Vec::new();
    for (slot, name) in idx.iter_mut().zip(SPX_REGION_IDS) {
        match regs.iter().position(|r| r == name) {
            Some(i) => *slot = i,
            None => missing.push(name),
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "bundle lacks the Superphenix region IDs {missing:?} (bundle regions: {regs:?})"
        ));
    }
    let [
        ic_mox,
        oc_mox,
        rad_blanket,
        ax_blanket,
        scp_abs,
        scp_foll,
        sac_abs,
        dimep_dil,
        steel_refl,
        na_plenum,
    ] = idx;
    let neutron_guide = regs
        .iter()
        .position(|r| r == "neutron_guide")
        .unwrap_or(dimep_dil);
    Ok(SpxRegionIndices {
        ic_mox,
        oc_mox,
        rad_blanket,
        ax_blanket,
        scp_abs,
        scp_foll,
        sac_abs,
        dimep_dil,
        neutron_guide,
        steel_refl,
        na_plenum,
    })
}

// - constants section                                                                - //

/// Legacy 10-nuclide starter `ZAI` list matching the builtin Superphénix `v1.5` bundle.
pub(crate) const STARTER_SPX_ZAIS: [u32; 10] = [
    922_350, 922_380, 942_390, 942_400, 942_410, 110_230, 260_560, 240_520, 280_580,
    50_100,
];

/// Canonical 23-nuclide `JEFF-3.3` Superphénix inventory matching `scripts/colab_jeff33_pipeline.sh`.
pub(crate) const FULL_23_SPX_ZAIS: [u32; 23] = [
    922_350, 922_380, 942_380, 942_390, 942_400, 942_410, 942_420, 952_410, 80_160,
    110_230, 260_540, 260_560, 260_570, 240_520, 240_530, 250_550, 280_580, 280_600,
    420_950, 420_980, 50_100, 50_110, 60_000,
];

// - functions section                                                                - //

/// Returns the normalized isotopic fraction of `zai` within `weights`, renormalized over only the
/// isotopes present in `bundle_zais`.
fn isotopic_split(zai: u32, bundle_zais: &[u32], weights: &[(u32, f64)]) -> f64 {
    let Some((_, w)) = weights.iter().find(|&&(z, _)| z == zai) else {
        return 0.0;
    };
    let present_sum: f64 = weights
        .iter()
        .filter(|&&(z, _)| bundle_zais.contains(&z))
        .map(|&(_, weight)| weight)
        .sum();
    if present_sum > 0.0 {
        w / present_sum
    } else {
        0.0
    }
}

/// Region atom density `[at/b-cm]` for `zai`, conserving total elemental Fe/Cr/Ni/Mo and MOX/blanket
/// O/M stoichiometry across whichever isotopes `bundle_zais` contains.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "isotope density table for SPX regions slightly exceeds 120 lines after 80-col wrapping"
)]
pub(crate) fn density_for_spx_region_in_bundle(
    reg_idx: usize,
    lut: SpxRegionIndices,
    zai: u32,
    bundle_zais: &[u32],
    n_na_pure: f64,
    fuel_exp_factor: f64,
) -> f64 {
    if !bundle_zais.contains(&zai) {
        return 0.0;
    }
    // Superphénix 1 start-up core atom densities (Garcia et al. 2019 Tables I-II; ASME / IAEA /
    // GEN-IV SPX start-up specs: pitch 17.90 cm, 271 annular MOX pins r_in=1.00 mm / r_fo=3.57 mm
    // -> f_fuel=0.3604, f_steel=0.2450, f_na=0.3384; 95.5% TD MOX -> N_HM,hom = 0.00840 at/b-cm;
    // IC 15.70% Pu+Am, OC 19.70% Pu+Am -> 5,784 kg total Pu in CMP (spec 5,780 kg); reactor-grade
    // Pu vector 0.20/70.20/22.50/4.80/1.50/0.80% (Pu238..Am241); BOL depleted UO2 blankets;
    // 31-pin 90%-enriched B4C SCP/SAC).
    let (
        u235,
        u238,
        pu238,
        pu239,
        pu240,
        pu241,
        pu242,
        am241,
        na_f,
        steel_f,
        b10,
        om_ratio,
    ) = if reg_idx == lut.ic_mox {
        (
            0.000_017_7,
            0.007_063_5,
            0.000_002_6,
            0.000_925_8,
            0.000_296_7,
            0.000_063_3,
            0.000_019_8,
            0.000_010_6,
            0.3384,
            0.2450,
            0.0,
            1.98,
        )
    } else if reg_idx == lut.oc_mox {
        (
            0.000_016_9,
            0.006_728_3,
            0.000_003_3,
            0.001_161_7,
            0.000_372_3,
            0.000_079_4,
            0.000_024_8,
            0.000_013_3,
            0.3384,
            0.2450,
            0.0,
            1.98,
        )
    } else if reg_idx == lut.rad_blanket || reg_idx == lut.ax_blanket {
        (
            0.000_027_0,
            0.010_773_0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.34,
            0.20,
            0.0,
            2.00,
        )
    } else if reg_idx == lut.scp_abs || reg_idx == lut.sac_abs {
        (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.38, 0.26, 0.0200, 0.0,
        )
    } else if reg_idx == lut.dimep_dil {
        // Check `dimep_dil` BEFORE `neutron_guide`: on 10-region bundles without a distinct
        // `neutron_guide`, `lut.neutron_guide` aliases `lut.dimep_dil` (Part V #1).
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.28, 0.72, 0.0, 0.0)
    } else if reg_idx == lut.neutron_guide {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.45, 0.0, 0.0)
    } else if reg_idx == lut.steel_refl {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.16, 0.84, 0.0, 0.0)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.82, 0.18, 0.0, 0.0)
    };
    let s = fuel_exp_factor;
    let hm_for = |z: u32| -> f64 {
        match z {
            922_350 => u235,
            922_380 => u238,
            942_380 => pu238,
            942_390 => pu239,
            942_400 => pu240,
            942_410 => pu241,
            942_420 => pu242,
            952_410 => am241,
            _ => 0.0,
        }
    };
    match zai {
        922_350 | 922_380 | 942_380 | 942_390 | 942_400 | 942_410 | 942_420 | 952_410 => {
            hm_for(zai) * s
        }
        80_160 => {
            let hm_tot: f64 = bundle_zais.iter().map(|&z| hm_for(z)).sum();
            om_ratio * hm_tot * s
        }
        110_230 => na_f * n_na_pure,
        260_540 | 260_560 | 260_570 => {
            steel_f
                * 0.052
                * isotopic_split(
                    zai,
                    bundle_zais,
                    &[(260_540, 0.0585), (260_560, 0.9175), (260_570, 0.0240)],
                )
        }
        240_520 | 240_530 => {
            steel_f
                * 0.015
                * isotopic_split(zai, bundle_zais, &[(240_520, 0.880), (240_530, 0.120)])
        }
        280_580 | 280_600 => {
            steel_f
                * 0.009
                * isotopic_split(zai, bundle_zais, &[(280_580, 0.722), (280_600, 0.278)])
        }
        250_550 => steel_f * 0.0015,
        420_950 => {
            // Keep natural-Mo odd-A capture-equivalent fraction (40%) even when even-A Mo-98 is
            // absent from the bundle, avoiding a 2.5x inflation of 316Ti Mo capture core-wide.
            steel_f * 0.0012 * 0.40
        }
        420_980 => steel_f * 0.0012 * 0.60,
        50_100 => b10,
        50_110 => b10 * (1.0 / 9.0),
        60_120 | 60_000 => (b10 / 0.90) * 0.25,
        _ => 0.0,
    }
}

/// Test convenience wrapper around [`density_for_spx_region_in_bundle`] using
/// [`STARTER_SPX_ZAIS`].
#[cfg(test)]
pub(crate) fn density_for_spx_region(
    reg_idx: usize,
    lut: SpxRegionIndices,
    zai: u32,
    n_na_pure: f64,
    fuel_exp_factor: f64,
) -> f64 {
    density_for_spx_region_in_bundle(
        reg_idx,
        lut,
        zai,
        &STARTER_SPX_ZAIS,
        n_na_pure,
        fuel_exp_factor,
    )
}

/// Packs `(iz, sa, sub)` hexagonal prism cells from per-column state indices (`[sa * nz + iz]`)
/// into a compact state-indexed [`MacroXsField`] without duplicating per-subcell data.
pub(crate) fn pack_hexz_column_states(
    nz: usize,
    n_hex: usize,
    cph: usize,
    col_state: &[usize],
    state_xs: &[MacroXsField],
) -> Result<MacroXsField, String> {
    let n_cells = nz * n_hex * cph;
    let mut cell_to_state = Vec::with_capacity(n_cells);
    for iz in 0..nz {
        for sa in 0..n_hex {
            let s_u32 = usize_to_u32(col_state[sa * nz + iz])
                .map_err(|e| format!("state index overflow: {e:?}"))?;
            cell_to_state.extend(std::iter::repeat_n(s_u32, cph));
        }
    }
    MacroXsField::from_one_cell_fields(cell_to_state, state_xs)
        .map_err(|e| format!("pack state-indexed MacroXsField: {e}"))
}

// - structures section                                                               - //

/// Shared nuclear-data bundle, region LUT, mesh, sparsity pattern, solver settings, and optional
/// `1G-odCMFD` config passed to Superphénix eigenvalue drivers.
pub(crate) struct SpxSolveCtx<'a> {
    pub(crate) bundle: &'a NuclearDataBundle,
    pub(crate) lut: SpxRegionIndices,
    pub(crate) mesh: &'a HexZMesh,
    pub(crate) pattern: &'a MeshSparsityPattern,
    pub(crate) neut: &'a FvmNeutronicsSolver,
    pub(crate) tol: &'a EigenTol,
    /// `Some` = forward solves by 1G odCMFD (same fixed point, Wielandt fallback built in);
    /// `None` = adaptive Wielandt (CPU-oracle fixtures keep their sealed solver path).
    pub(crate) cmfd: Option<CmfdConfig>,
}

// - types section                                                                    - //

/// Bit-exact cross-section state of one `(assembly, layer)` column: region index and the `f64`
/// bit patterns of its fuel temperature, sodium temperature and sodium density.
type SpxXsKey = (usize, u64, u64, u64);

// - functions section                                                                - //

/// Pellet/absorber volume fraction inside each Superphénix homogenized assembly (`toward-m10.md`
/// Part V #3): scales pellet-referred `Sigma_e` onto homogenized assembly atom densities so
/// `Sigma_e_hom / N_hom = (f_pellet * Sigma_e_pellet) / (f_pellet * N_pellet) = Sigma_e_pellet / N_pellet`.
#[must_use]
pub(crate) fn spx_region_escape_vol_frac(reg_idx: usize, lut: SpxRegionIndices) -> f64 {
    if reg_idx == lut.ic_mox || reg_idx == lut.oc_mox || reg_idx == lut.ax_blanket {
        // 271 annular MOX pins (r_in=0.100 cm, r_fo=0.357 cm) / hex_area(17.90 cm)
        0.360_358
    } else if reg_idx == lut.rad_blanket {
        // 91 solid UO2 blanket pins (r_fo=0.718 cm) / hex_area(17.90 cm)
        0.531_344
    } else if reg_idx == lut.scp_abs || reg_idx == lut.sac_abs {
        // 31 B4C absorber pins (r_fo=0.950 cm) / hex_area(17.90 cm)
        0.316_754
    } else {
        1.0
    }
}

/// Normalizes colorset SPH factors relative to the homogeneous `ic_mox` driver medium when a
/// bundle carries `ic_mox` SPH from a 7-hex absorber colorset while `oc_mox` has none.
///
/// In the `1 SCP + 5 IC_MOX + 1 DIMEP` colorset, `ic_mox` is homogenized in both decks; global
/// flux normalization shifts `mu(ic_mox)` to `~0.97-0.995` (and `0.59` in thermal group 32).
/// Applying that normalization artifact to all 190 `IC_MOX` assemblies while `OC_MOX` stays at
/// `1.0` creates a spurious IC/OC boundary jump and depresses ARO `k_eff`. Dividing every
/// colorset SPH entry by `mu(ic_mox)` sets `mu(ic_mox) = 1.0` while preserving the exact relative
/// Selengut equivalence `mu(scp_abs / sac_abs / dimep_dil) / mu(ic_mox)`.
#[must_use]
pub(crate) fn spx_driver_normalized_sph(
    bundle: &NuclearDataBundle,
    reg_idx: usize,
    lut: SpxRegionIndices,
) -> Option<Vec<f64>> {
    let ic_mu = bundle.region_sph(lut.ic_mox)?;
    if bundle.region_sph(lut.oc_mox).is_some() {
        return None;
    }
    let ng = bundle.manifest().num_groups;
    if reg_idx == lut.ic_mox {
        return Some(vec![1.0_f64; ng]);
    }
    let reg_mu = bundle.region_sph(reg_idx)?;
    Some(
        (0..ng)
            .map(|g| {
                let d = ic_mu[g];
                if d.is_finite() && d > 0.0 {
                    reg_mu[g] / d
                } else {
                    reg_mu[g]
                }
            })
            .collect(),
    )
}

/// Precomputed per-region SPH normalization and optional scaled escape vectors reused across
/// all deduplicated column evaluations in a single [`pack_spx_macro_xs_with_provider`] call.
struct RegionEvalPrecomp {
    norm_sph: Option<Vec<f64>>,
    scaled_esc_by_xs_reg: Vec<Option<Vec<f64>>>,
}

/// Evaluates the homogenized macroscopic cross-section state of one column state into caller-owned
/// scratch buffers `(dens, temps)`.
///
/// When `hom_ce` is `true`, zeroes escape cross sections (`sigma_e = 0`) and forces unit
/// `SPH = 1.0` so results match an idealized assembly-homogenized `OpenMC` model without
/// pin-scale Bell--Wigner--Dancoff Dancoff/SPH bias.
///
/// `reg` sets the composition, escape volume fraction and SPH normalization; `xs_reg` is the
/// bundle region whose nuclide data and escape cross sections are used (`reg` itself, or one
/// of its core-state branches, see [`spx_state_branches`]).
#[allow(
    clippy::too_many_arguments,
    reason = "reuses precomputed per-region SPH/escape tables and caller scratch vectors"
)]
fn eval_spx_region_state(
    ctx: &SpxSolveCtx<'_>,
    provider: &BondarenkoXsProvider<'_>,
    reg_precomp: &[RegionEvalPrecomp],
    hom_ones_zeros: (&[f64], &[f64]),
    reg: usize,
    xs_reg: usize,
    (t_eff, t_na, rho_na): (f64, f64, f64),
    hom_ce: bool,
    dens: &mut Vec<f64>,
    temps: &mut Vec<f64>,
) -> Result<atome_data::MacroXsState, String> {
    let zais = &ctx.bundle.manifest().nuclide_zais;
    let n_na_pure = if rho_na <= 0.0 {
        0.0
    } else {
        SodiumFinkLeibowitz::atom_density_b_cm(rho_na)
            .map_err(|e| format!("na density: {e:?}"))?
    };
    dens.clear();
    temps.clear();
    dens.reserve(zais.len());
    temps.reserve(zais.len());
    for &z in zais {
        dens.push(density_for_spx_region_in_bundle(
            reg, ctx.lut, z, zais, n_na_pure, 1.0,
        ));
        let t = if z >= 900_000 || z == 80_160 {
            t_eff
        } else {
            t_na
        };
        temps.push(t);
    }
    if hom_ce {
        let (ones, zeros) = hom_ones_zeros;
        provider
            .evaluate_state_macro_xs_with_escape(
                xs_reg,
                zais,
                dens,
                temps,
                Some(ones),
                Some(zeros),
            )
            .map_err(|e| format!("eval macro xs (hom_ce): {e:?}"))
    } else {
        let pre = &reg_precomp[reg];
        let esc_ov = pre
            .scaled_esc_by_xs_reg
            .get(xs_reg)
            .and_then(Option::as_deref);
        provider
            .evaluate_state_macro_xs_with_escape(
                xs_reg,
                zais,
                dens,
                temps,
                pre.norm_sph.as_deref(),
                esc_ov,
            )
            .map_err(|e| {
                if esc_ov.is_some() {
                    format!("eval macro xs (scaled escape): {e:?}")
                } else {
                    format!("eval macro xs: {e:?}")
                }
            })
    }
}

// - constants section                                                                - //

/// Fuel temperature `[K]` of the unbranched fuel-zone data: Service A collapses the nominal
/// regions with fuel at 900 K (`Collapse.default_spx_region_mixtures`).
const SPX_BRANCH_NOMINAL_FUEL_K: f64 = 900.0;
/// Sodium state of the unbranched data: 720 K at the core pressure (Service A
/// `spx_n_na_pure_720k`, the density the accuracy decks use).
const SPX_BRANCH_NOMINAL_NA: (f64, f64) = (720.0, 2.0e5);
/// Lowest void-branch weight: sodium denser than nominal extrapolates the void branch at most
/// 25 % the other way.
const SPX_BRANCH_MIN_VOID_W: f64 = -0.25;

// - structures section                                                               - //

/// Core-state branch regions of one bundle region (Service A `<region>@void` and
/// `<region>@<T>k`, see `Collapse.default_spx_state_branches`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SpxBranchSet {
    /// Region collapsed with the MOX sodium removed.
    void: Option<usize>,
    /// `(fuel temperature [K], region)` ascending, the nominal `(900 K, region)` included;
    /// empty without temperature branches.
    temps: Vec<(f64, usize)>,
}

// - functions section                                                                - //

/// Branch sets indexed by bundle region (empty sets for regions without branches, and for
/// bundles written before branches existed).
pub(crate) fn spx_state_branches(ids: &[String]) -> Vec<SpxBranchSet> {
    let mut sets = vec![SpxBranchSet::default(); ids.len()];
    for (i, id) in ids.iter().enumerate() {
        let Some((base, tag)) = id.split_once('@') else {
            continue;
        };
        let Some(b) = ids.iter().position(|r| r == base) else {
            continue;
        };
        if tag == "void" {
            sets[b].void = Some(i);
        } else if let Some(t) = tag
            .strip_suffix('k')
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|t| t.is_finite() && *t > 0.0)
        {
            sets[b].temps.push((t, i));
        }
    }
    for (b, set) in sets.iter_mut().enumerate() {
        if !set.temps.is_empty() {
            set.temps.push((SPX_BRANCH_NOMINAL_FUEL_K, b));
            set.temps.sort_by(|x, y| x.0.total_cmp(&y.0));
        }
    }
    sets
}

/// `(coefficient, bundle region)` terms of one column's cross sections (coefficients sum to
/// one). Temperature: linear in `ln T` between the two neighbouring points, clamped to the
/// branch range. Void: `w (void - nominal)` with `w = 1 - n_Na / n_Na,nominal`. The nominal
/// state gives the single term `(1, reg)`, so unbranched results are unchanged.
fn spx_branch_terms(
    set: &SpxBranchSet,
    reg: usize,
    t_fuel: f64,
    w_void: f64,
) -> Vec<(f64, usize)> {
    let mut terms: Vec<(f64, usize)> = Vec::with_capacity(4);
    let mut add = |c: f64, r: usize| {
        if c == 0.0 {
            return;
        }
        match terms.iter_mut().find(|(_, q)| *q == r) {
            Some(t) => t.0 += c,
            None => terms.push((c, r)),
        }
    };
    match set.temps.as_slice() {
        [] | [_] => add(1.0, reg),
        pts => {
            let (lo_t, hi_t) = (pts[0].0, pts[pts.len() - 1].0);
            let t = t_fuel.clamp(lo_t, hi_t);
            let k = pts
                .windows(2)
                .position(|w| t < w[1].0)
                .unwrap_or(pts.len() - 2);
            let ((t0, r0), (t1, r1)) = (pts[k], pts[k + 1]);
            let a = ((t / t0).ln() / (t1 / t0).ln()).clamp(0.0, 1.0);
            add(1.0 - a, r0);
            add(a, r1);
        }
    }
    if let Some(v) = set.void {
        add(w_void, v);
        add(-w_void, reg);
    }
    terms.retain(|(c, _)| *c != 0.0);
    terms
}

/// `sum_i c_i state_i` over single-state cross-section structs (`sum c_i = 1`). Cross sections,
/// spectra, delayed fractions and `1 / v` blend linearly; `D0 = 1 / (3 Sigma_tr)` follows the
/// blended `Sigma_tr` and `1 / D2` blends linearly, as [`BondarenkoXsProvider`] builds them; the
/// `P0` scattering matrices blend on the union of their patterns (diagonal always kept).
///
/// # Errors
/// Returns `Err` if a scattering index does not fit `u32`.
fn combine_cell_states(
    parts: &[(f64, atome_data::MacroXsState)],
    ng: usize,
    dense: &mut [f64],
) -> Result<atome_data::MacroXsState, String> {
    let first = &parts[0].1;
    let lin = |f: fn(&atome_data::MacroXsState) -> &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; f(first).len()];
        for (c, x) in parts {
            for (o, v) in out.iter_mut().zip(f(x)) {
                *o += c * v;
            }
        }
        out
    };
    let sig_tr = lin(|s| &s.sig_tr);
    let d0 = sig_tr
        .iter()
        .map(|&s| 1.0 / (3.0 * s.max(1.0e-12)))
        .collect();
    let mut inv_d2 = vec![0.0_f64; ng];
    for (c, x) in parts {
        for (o, d) in inv_d2.iter_mut().zip(&x.d2) {
            *o += c / d.max(1.0e-300);
        }
    }
    let d2 = inv_d2.iter().map(|&v| 1.0 / v.max(1.0e-12)).collect();
    let dense_len = ng * ng;
    dense[..dense_len].fill(0.0);
    for (c, x) in parts {
        let m = &*x.sig_s0;
        for row in 0..ng.min(m.indptr.len().saturating_sub(1)) {
            let (s, e) = (u32_to_usize(m.indptr[row]), u32_to_usize(m.indptr[row + 1]));
            for (&col, &v) in m.indices[s..e].iter().zip(&m.values[s..e]) {
                if let Some(slot) = dense.get_mut(row * ng + u32_to_usize(col)) {
                    *slot += c * v;
                }
            }
        }
    }
    let nnz_hint = first.sig_s0.indices.len();
    let mut indptr = Vec::with_capacity(ng + 1);
    let mut indices = Vec::with_capacity(nnz_hint);
    let mut values = Vec::with_capacity(nnz_hint);
    indptr.push(0_u32);
    for row in 0..ng {
        for col in 0..ng {
            let v = dense[row * ng + col];
            if v != 0.0 || col == row {
                indices.push(
                    usize_to_u32(col).map_err(|e| format!("scatter column: {e:?}"))?,
                );
                values.push(v);
            }
        }
        indptr.push(
            usize_to_u32(indices.len()).map_err(|e| format!("scatter nnz: {e:?}"))?,
        );
    }
    Ok(atome_data::MacroXsState {
        sig_t: lin(|s| &s.sig_t),
        sig_tr,
        sig_t2: lin(|s| &s.sig_t2),
        d0,
        d2,
        sig_a: lin(|s| &s.sig_a),
        nu_sig_f: lin(|s| &s.nu_sig_f),
        kappa_prompt_sig_f: lin(|s| &s.kappa_prompt_sig_f),
        kappa_decay_sig_f: lin(|s| &s.kappa_decay_sig_f),
        chi: lin(|s| &s.chi),
        chi_p: lin(|s| &s.chi_p),
        chi_d: lin(|s| &s.chi_d),
        beta_i: lin(|s| &s.beta_i),
        inv_vel: lin(|s| &s.inv_vel),
        sig_s0: std::sync::Arc::new(CsrMatrixF64 {
            n_rows: first.sig_s0.n_rows,
            n_cols: first.sig_s0.n_cols,
            indptr,
            indices,
            values,
        }),
    })
}

/// Cross sections of one column state: the region's own data at the nominal state, else the
/// blend of its core-state branches ([`spx_branch_terms`]).
#[allow(
    clippy::too_many_arguments,
    reason = "evaluates one deduplicated column state reusing precomputed tables and scratch vectors"
)]
fn eval_spx_column_state_opts(
    ctx: &SpxSolveCtx<'_>,
    provider: &BondarenkoXsProvider<'_>,
    reg_precomp: &[RegionEvalPrecomp],
    hom_ones_zeros: (&[f64], &[f64]),
    branches: &[SpxBranchSet],
    n_na_nominal: f64,
    reg: usize,
    state: (f64, f64, f64),
    hom_ce: bool,
    dens: &mut Vec<f64>,
    temps: &mut Vec<f64>,
    dense_s0: &mut [f64],
) -> Result<atome_data::MacroXsState, String> {
    let Some(set) = branches
        .get(reg)
        .filter(|b| b.void.is_some() || !b.temps.is_empty())
    else {
        return eval_spx_region_state(
            ctx,
            provider,
            reg_precomp,
            hom_ones_zeros,
            reg,
            reg,
            state,
            hom_ce,
            dens,
            temps,
        );
    };
    let n_na = if state.2 <= 0.0 {
        0.0
    } else {
        SodiumFinkLeibowitz::atom_density_b_cm(state.2)
            .map_err(|e| format!("na density: {e:?}"))?
    };
    let w_void = if n_na_nominal > 0.0 {
        (1.0 - n_na / n_na_nominal).clamp(SPX_BRANCH_MIN_VOID_W, 1.0)
    } else {
        0.0
    };
    let terms = spx_branch_terms(set, reg, state.0, w_void);
    // One term carries the whole weight (the coefficients sum to one): no blend.
    if let [(_, r)] = terms.as_slice() {
        return eval_spx_region_state(
            ctx,
            provider,
            reg_precomp,
            hom_ones_zeros,
            reg,
            *r,
            state,
            hom_ce,
            dens,
            temps,
        );
    }
    let parts = terms
        .iter()
        .map(|&(c, r)| {
            Ok((
                c,
                eval_spx_region_state(
                    ctx,
                    provider,
                    reg_precomp,
                    hom_ones_zeros,
                    reg,
                    r,
                    state,
                    hom_ce,
                    dens,
                    temps,
                )?,
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    combine_cell_states(&parts, ctx.bundle.manifest().num_groups, dense_s0)
}

/// Precomputes normalized SPH factors and scaled escape-XS vectors for every region/branch pair.
fn build_region_eval_precomp(
    bundle: &NuclearDataBundle,
    lut: SpxRegionIndices,
    branches: &[SpxBranchSet],
    hom_ce: bool,
) -> Vec<RegionEvalPrecomp> {
    let m = bundle.manifest();
    let n_reg = m.region_ids.len();
    let ng = m.num_groups;
    let esc = bundle.escape_xs();
    (0..n_reg)
        .map(|reg| {
            if hom_ce {
                return RegionEvalPrecomp {
                    norm_sph: None,
                    scaled_esc_by_xs_reg: Vec::new(),
                };
            }
            let norm_sph = spx_driver_normalized_sph(bundle, reg, lut);
            let f_vol = spx_region_escape_vol_frac(reg, lut);
            let mut scaled_esc_by_xs_reg = vec![None; n_reg];
            if (f_vol - 1.0).abs() > 1.0e-12 {
                let mut fill_xs = |xs_reg: usize| {
                    if xs_reg < n_reg && scaled_esc_by_xs_reg[xs_reg].is_none() {
                        scaled_esc_by_xs_reg[xs_reg] = Some(
                            (0..ng)
                                .map(|g| esc.sigma_e_cm_inv[xs_reg * ng + g] * f_vol)
                                .collect(),
                        );
                    }
                };
                fill_xs(reg);
                if let Some(set) = branches.get(reg) {
                    if let Some(v) = set.void {
                        fill_xs(v);
                    }
                    for &(_, tr) in &set.temps {
                        fill_xs(tr);
                    }
                }
            }
            RegionEvalPrecomp {
                norm_sph,
                scaled_esc_by_xs_reg,
            }
        })
        .collect()
}

/// Packs per-cell macroscopic cross sections using a caller-supplied [`BondarenkoXsProvider`]
/// (reused across Picard iterations in `bepu-hero`), optionally forcing homogeneous dilution.
pub(crate) fn pack_spx_macro_xs_with_provider(
    ctx: &SpxSolveCtx<'_>,
    provider: &BondarenkoXsProvider<'_>,
    cell_regions: &[usize],
    t_eff_node: &[f64],
    t_na_node: &[f64],
    rho_na_node: &[f64],
    hom_ce: bool,
) -> Result<MacroXsField, String> {
    let m = ctx.bundle.manifest();
    let (ng, idel) = (m.num_groups, m.delayed_group_count);
    let n_nuc = m.nuclide_zais.len();
    let cph = ctx.mesh.base_2d().cells_per_hex();
    let n_hex = ctx.mesh.base_2d().num_cells() / cph;
    let nz = ctx.mesh.nz();
    let n_cols = n_hex * nz;
    let n_cells = nz * n_hex * cph;
    if cell_regions.len() != n_cells
        || t_eff_node.len() != n_cols
        || t_na_node.len() != n_cols
        || rho_na_node.len() != n_cols
    {
        return Err(format!(
            "spx state lengths (regions {}, t_eff {}, t_na {}, rho_na {}) != cells {n_cells} / columns {n_cols}",
            cell_regions.len(),
            t_eff_node.len(),
            t_na_node.len(),
            rho_na_node.len()
        ));
    }

    let mut slot_of: HashMap<SpxXsKey, usize> = HashMap::new();
    let mut states: Vec<(usize, (f64, f64, f64))> = Vec::new();
    let mut col_state = Vec::with_capacity(n_cols);
    for idx in 0..n_cols {
        let c0 = prism_cell_index(idx % nz, idx / nz, 0, n_hex, cph)
            .ok_or_else(|| "prism cell overflow".to_string())?;
        let reg = cell_regions[c0];
        let state = (t_eff_node[idx], t_na_node[idx], rho_na_node[idx]);
        let key = (reg, state.0.to_bits(), state.1.to_bits(), state.2.to_bits());
        let next = states.len();
        let slot = *slot_of.entry(key).or_insert_with(|| {
            states.push((reg, state));
            next
        });
        col_state.push(slot);
    }
    if !validate_index_map(&col_state, n_cols, states.len()) {
        return Err("spx column-to-state map is not a total index map (C15)".to_string());
    }

    let branches = spx_state_branches(&m.region_ids);
    let reg_precomp = build_region_eval_precomp(ctx.bundle, ctx.lut, &branches, hom_ce);
    let hom_ones = if hom_ce {
        vec![1.0_f64; ng]
    } else {
        Vec::new()
    };
    let hom_zeros = if hom_ce {
        vec![0.0_f64; ng]
    } else {
        Vec::new()
    };
    let (t_na0, p_na0) = SPX_BRANCH_NOMINAL_NA;
    let n_na_nominal = SodiumFinkLeibowitz
        .density(Kelvin::new(t_na0), Pascal::new(p_na0))
        .and_then(SodiumFinkLeibowitz::atom_density_b_cm)
        .map_err(|e| format!("nominal Na density: {e:?}"))?;
    let state_xs_res: Vec<Result<atome_data::MacroXsState, String>> = states
        .par_iter()
        .map_init(
            || {
                (
                    Vec::with_capacity(n_nuc),
                    Vec::with_capacity(n_nuc),
                    vec![0.0_f64; ng * ng],
                )
            },
            |(dens, temps, dense_s0), &(reg, state)| {
                eval_spx_column_state_opts(
                    ctx,
                    provider,
                    &reg_precomp,
                    (&hom_ones, &hom_zeros),
                    &branches,
                    n_na_nominal,
                    reg,
                    state,
                    hom_ce,
                    dens,
                    temps,
                    dense_s0,
                )
            },
        )
        .collect();
    let mut state_xs = Vec::with_capacity(states.len());
    for r in state_xs_res {
        state_xs.push(r?);
    }
    let mut cell_to_state = Vec::with_capacity(n_cells);
    for iz in 0..nz {
        for sa in 0..n_hex {
            let s_u32 = usize_to_u32(col_state[sa * nz + iz])
                .map_err(|e| format!("state index overflow: {e:?}"))?;
            cell_to_state.extend(std::iter::repeat_n(s_u32, cph));
        }
    }
    MacroXsField::from_states(cell_to_state, ng, idel, &state_xs)
        .map_err(|e| format!("pack state-indexed MacroXsField: {e}"))
}

/// Packs the per-cell macroscopic cross sections of one core state, optionally forcing pure
/// homogeneous dilution (`hom_ce = true`: `sigma_e = 0`, `SPH = 1.0`).
pub(crate) fn pack_spx_macro_xs_opts(
    ctx: &SpxSolveCtx<'_>,
    cell_regions: &[usize],
    t_eff_node: &[f64],
    t_na_node: &[f64],
    rho_na_node: &[f64],
    hom_ce: bool,
) -> Result<MacroXsField, String> {
    let provider = BondarenkoXsProvider::new(ctx.bundle)
        .with_0d_fission_spectrum()
        .without_sigma0_cache();
    pack_spx_macro_xs_with_provider(
        ctx,
        &provider,
        cell_regions,
        t_eff_node,
        t_na_node,
        rho_na_node,
        hom_ce,
    )
}

/// Packs the per-cell macroscopic cross sections of one core state.
///
/// Columns whose state is bit-identical receive bit-identical cross sections, so each distinct
/// state is evaluated once: the isothermal solves (configurations, Doppler, Na void, S-curve)
/// collapse the `14,704` full-core columns to a handful of states. The column-to-state map is
/// checked against the Creusot-proved `C15` total index map before it is used.
pub(crate) fn pack_spx_macro_xs(
    ctx: &SpxSolveCtx<'_>,
    cell_regions: &[usize],
    t_eff_node: &[f64],
    t_na_node: &[f64],
    rho_na_node: &[f64],
) -> Result<MacroXsField, String> {
    pack_spx_macro_xs_opts(ctx, cell_regions, t_eff_node, t_na_node, rho_na_node, false)
}

// - constants section                                                                - //

/// Phases of the spx-bench solves timed per stage (cross-section packing, operator assembly,
/// eigensolve, steady TH solve): on CUDA the host phases are what the device does not hide.
const SPX_PHASES: [&str; 4] = ["xs", "assembly", "eigensolve", "TH"];

// - statics section                                                                  - //

/// Cumulative wall time `[ns]` of each [`SPX_PHASES`] entry since the last stage line.
static SPX_PHASE_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Eigen-state solves since the last stage line.
static SPX_EIG_STATES: AtomicU64 = AtomicU64::new(0);

// - functions section                                                                - //

/// Accumulates elapsed wall time since `t0` `[ns]` into [`SPX_PHASE_NS`]`[phase]`.
fn spx_phase_add(phase: usize, t0: Instant) {
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    SPX_PHASE_NS[phase].fetch_add(ns, Ordering::Relaxed);
}

/// Takes (and resets) the phase times `[s]` and eigen-state count accumulated so far.
fn take_spx_phases() -> ([f64; 4], u64) {
    let secs = std::array::from_fn(|i| {
        u64_to_f64(SPX_PHASE_NS[i].swap(0, Ordering::Relaxed)) * 1.0e-9
    });
    (secs, SPX_EIG_STATES.swap(0, Ordering::Relaxed))
}

/// Packs temperature/density-dependent Bondarenko XS, assembles the `SP3` operator, and solves the
/// forward eigenvalue problem with optional warm start `guess`.
pub(crate) fn solve_spx_eig_state(
    ctx: &SpxSolveCtx<'_>,
    regions_3d: &[usize],
    t_eff_node: &[f64],
    t_na_node: &[f64],
    rho_na_node: &[f64],
    guess: Option<(&FluxVec, f64)>,
    backend: &mut ComputeBackend,
) -> Result<(MultiGroupOperator, FluxVec, f64), String> {
    solve_spx_eig_state_xs(
        ctx,
        regions_3d,
        (t_eff_node, t_na_node, rho_na_node),
        guess,
        backend,
    )
    .map(|(op, flux, k, _)| (op, flux, k))
}

/// [`solve_spx_eig_state`] that also returns the packed cross sections (needed by the CMFD
/// adjoint, whose coarse tables are collapsed from them).
pub(crate) fn solve_spx_eig_state_xs(
    ctx: &SpxSolveCtx<'_>,
    regions_3d: &[usize],
    (t_eff_node, t_na_node, rho_na_node): (&[f64], &[f64], &[f64]),
    guess: Option<(&FluxVec, f64)>,
    backend: &mut ComputeBackend,
) -> Result<(MultiGroupOperator, FluxVec, f64, MacroXsField), String> {
    solve_spx_eig_state_xs_with_mode(
        ctx,
        regions_3d,
        (t_eff_node, t_na_node, rho_na_node),
        guess,
        false,
        backend,
    )
}

/// [`solve_spx_eig_state_xs`] with optional pure homogeneous dilution (`hom_ce = true`).
pub(crate) fn solve_spx_eig_state_xs_with_mode(
    ctx: &SpxSolveCtx<'_>,
    regions_3d: &[usize],
    (t_eff_node, t_na_node, rho_na_node): (&[f64], &[f64], &[f64]),
    guess: Option<(&FluxVec, f64)>,
    hom_ce: bool,
    backend: &mut ComputeBackend,
) -> Result<(MultiGroupOperator, FluxVec, f64, MacroXsField), String> {
    SPX_EIG_STATES.fetch_add(1, Ordering::Relaxed);
    let t_xs = Instant::now();
    let xs = pack_spx_macro_xs_opts(
        ctx,
        regions_3d,
        t_eff_node,
        t_na_node,
        rho_na_node,
        hom_ce,
    )?;
    spx_phase_add(0, t_xs);
    let t_asm = Instant::now();
    let op = MultiGroupOperator::assemble_with_pattern(
        ctx.neut.mode,
        ctx.mesh,
        &xs,
        ctx.neut.config.precond,
        ctx.pattern,
    )
    .map_err(|e| format!("spx assemble: {e:?}"))?;
    spx_phase_add(1, t_asm);
    let t_solve = Instant::now();
    let (flux, keff) = if let Some(cfg) = ctx.cmfd {
        let sol = backend
            .solve_eigen_cmfd(ctx.mesh, &xs, &op, &ctx.neut.config, &cfg, ctx.tol, guess)?
            .solution;
        (sol.flux, sol.keff)
    } else {
        let (k, f, _) = backend.solve_eigen_op(&op, ctx.neut, ctx.tol, guess)?;
        (f, k)
    };
    spx_phase_add(2, t_solve);
    Ok((op, flux, keff, xs))
}

/// Builds a 3D Superphénix [`HexZMesh`], axial zone sequence, and 3D region vector from `map`.
///
/// # Errors
/// Returns `Err(String)` if mesh or 3D region construction fails.
pub(crate) fn build_spx_hex_z_mesh(
    map: &CoreMap,
    subdivision: HexSubdivision,
    nz_segs: (usize, usize, usize, usize, usize),
    ng: usize,
    lut: SpxRegionIndices,
    ins: (f64, f64, f64),
) -> Result<(HexZMesh, Vec<AxialZoneKind>, Vec<usize>), String> {
    let coords: Vec<AxialCoord> = map
        .assemblies
        .iter()
        .map(|a| AxialCoord { q: a.q, r: a.r })
        .collect();
    let regs_2d: Vec<usize> = map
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
    let mut base_2d = Hex2dMesh::new(
        &coords,
        &regs_2d,
        map.pitch_cold_cm,
        subdivision,
        None,
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("spx Hex2dMesh: {e:?}"))?;
    if map.sector_120 {
        base_2d
            .apply_sector120_symmetry_bcs(map.outer_ring, ng)
            .map_err(|e| format!("spx sector120 BCs: {e:?}"))?;
    }
    let (z_edges, ax_kinds) = build_superphenix_axial_z_edges(
        nz_segs.0, nz_segs.1, nz_segs.2, nz_segs.3, nz_segs.4,
    );
    let regs_3d = build_core_regions_3d(
        map,
        &ax_kinds,
        base_2d.cells_per_hex(),
        ins.0,
        ins.1,
        ins.2,
        lut,
    )
    .map_err(|e| format!("spx regions_3d: {e:?}"))?;
    let hz = HexZMesh::new(
        base_2d,
        z_edges,
        Some(regs_3d.clone()),
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("spx HexZMesh: {e:?}"))?;
    Ok((hz, ax_kinds, regs_3d))
}

/// Rebuilds only the 3D region vector of the Superphénix Hex-Z model for control-rod insertion
/// fractions `ins` on the axial zone sequence `ax_kinds` of `mesh` (bitwise identical to the
/// regions [`build_spx_hex_z_mesh`] returns, without rebuilding the mesh geometry).
///
/// # Errors
/// Returns `Err(String)` if the 3D region construction fails.
pub(crate) fn spx_regions_3d(
    map: &CoreMap,
    mesh: &HexZMesh,
    ax_kinds: &[AxialZoneKind],
    lut: SpxRegionIndices,
    ins: (f64, f64, f64),
) -> Result<Vec<usize>, String> {
    build_core_regions_3d(
        map,
        ax_kinds,
        mesh.base_2d().cells_per_hex(),
        ins.0,
        ins.1,
        ins.2,
        lut,
    )
    .map_err(|e| format!("spx regions_3d: {e:?}"))
}

/// Evaluates Conf-1 isothermal Doppler constant `K_d` `[pcm]` (`600` to `1500 K`) and active-core
/// sodium-void reactivities `(K_d, na_void_total, na_void_ic)` `[pcm]`.
/// Shared isothermal reference state (`Conf-1` flux, eigenvalue, and nominal sodium conditions)
/// passed to Doppler/void reactivity and `21-SCP` S-curve stage evaluators.
struct SpxIsoRef<'a> {
    map: &'a CoreMap,
    ax_kinds: &'a [AxialZoneKind],
    t_na_iso: &'a [f64],
    rho_na_iso: &'a [f64],
    phi_conf1: &'a FluxVec,
    keff_conf1: f64,
}

/// Evaluates Doppler `K_D` and sodium-void reactivities `[pcm]` relative to `Conf-1`.
fn eval_spx_reactivity_coeffs(
    ctx: &SpxSolveCtx<'_>,
    iso: &SpxIsoRef<'_>,
    regs_conf1: &[usize],
    backend: &mut ComputeBackend,
) -> Result<(f64, f64, f64), String> {
    let (map, ax_kinds, t_na_iso, rho_na_iso, phi_conf1, keff_conf1) = (
        iso.map,
        iso.ax_kinds,
        iso.t_na_iso,
        iso.rho_na_iso,
        iso.phi_conf1,
        iso.keff_conf1,
    );
    let n_nodes = t_na_iso.len();
    let nz = ctx.mesh.nz();
    let t_dopp_lo = vec![600.0_f64; n_nodes];
    let t_dopp_hi = vec![1500.0_f64; n_nodes];
    let (_, phi_d1, k_d1) = solve_spx_eig_state(
        ctx,
        regs_conf1,
        &t_dopp_lo,
        t_na_iso,
        rho_na_iso,
        Some((phi_conf1, keff_conf1)),
        backend,
    )?;
    let (_, _, k_d2) = solve_spx_eig_state(
        ctx,
        regs_conf1,
        &t_dopp_hi,
        t_na_iso,
        rho_na_iso,
        Some((&phi_d1, k_d1)),
        backend,
    )?;
    let doppler_kd_pcm =
        ((k_d2 - k_d1) / (k_d1 * k_d2)) / (1500.0_f64 / 600.0_f64).ln() * 1.0e5;

    let t_eff_iso = vec![900.0_f64; n_nodes];
    let mut rho_void_ic = rho_na_iso.to_vec();
    let mut rho_void_tot = rho_na_iso.to_vec();
    for (c, sa) in map.assemblies.iter().enumerate() {
        for (iz, &ax) in ax_kinds.iter().enumerate() {
            if matches!(ax, AxialZoneKind::ActiveCore) {
                match sa.zone {
                    AssemblyZone::InnerCoreMox => {
                        rho_void_ic[c * nz + iz] = 0.0;
                        rho_void_tot[c * nz + iz] = 0.0;
                    }
                    AssemblyZone::OuterCoreMox => {
                        rho_void_tot[c * nz + iz] = 0.0;
                    }
                    _ => {}
                }
            }
        }
    }
    let (_, _, k_void_ic) = solve_spx_eig_state(
        ctx,
        regs_conf1,
        &t_eff_iso,
        t_na_iso,
        &rho_void_ic,
        Some((phi_conf1, keff_conf1)),
        backend,
    )?;
    let (_, _, k_void_tot) = solve_spx_eig_state(
        ctx,
        regs_conf1,
        &t_eff_iso,
        t_na_iso,
        &rho_void_tot,
        Some((phi_conf1, keff_conf1)),
        backend,
    )?;
    let na_void_ic_pcm = ((k_void_ic - keff_conf1) / (k_void_ic * keff_conf1)) * 1.0e5;
    let na_void_total_pcm =
        ((k_void_tot - keff_conf1) / (k_void_tot * keff_conf1)) * 1.0e5;
    Ok((doppler_kd_pcm, na_void_total_pcm, na_void_ic_pcm))
}

/// Evaluates the warm-started 21-`SCP` integral bank S-curve over `n_pts` uniform insertion
/// fractions in `[0, 1]`, returning `(insertion, k_eff, rho_pcm)`.
fn eval_spx_csd_scurve(
    ctx: &SpxSolveCtx<'_>,
    iso: &SpxIsoRef<'_>,
    n_pts: usize,
    backend: &mut ComputeBackend,
) -> Result<Vec<(f64, f64, f64)>, String> {
    let (map, ax_kinds, t_na_iso, rho_na_iso, phi_conf1, keff_conf1) = (
        iso.map,
        iso.ax_kinds,
        iso.t_na_iso,
        iso.rho_na_iso,
        iso.phi_conf1,
        iso.keff_conf1,
    );
    let t_eff_iso = vec![900.0_f64; t_na_iso.len()];
    let n = n_pts.max(2);
    let ins_levels: Vec<f64> = (0..n)
        .map(|k| usize_to_f64(k) / usize_to_f64(n - 1))
        .collect();
    let mut csd_pts = Vec::with_capacity(ins_levels.len());
    let mut prev_phi = phi_conf1.clone();
    let mut prev_k = keff_conf1;
    for &ins in &ins_levels {
        let regs_s = spx_regions_3d(map, ctx.mesh, ax_kinds, ctx.lut, (ins, ins, 0.0))?;
        let (_, ph, k_s) = solve_spx_eig_state(
            ctx,
            &regs_s,
            &t_eff_iso,
            t_na_iso,
            rho_na_iso,
            Some((&prev_phi, prev_k)),
            backend,
        )?;
        let rho_pcm = ((k_s - keff_conf1) / (k_s * keff_conf1)) * 1.0e5;
        csd_pts.push((ins, k_s, rho_pcm));
        prev_phi = ph;
        prev_k = k_s;
    }
    Ok(csd_pts)
}

// - structures section                                                               - //

/// Converged coupled hot-full-power neutronics, `TH`, pin-reconstruction, and peak-pin results.
pub(crate) struct SpxCoupledOut {
    pub(crate) k_hot: f64,
    pub(crate) q_w_cm3: Vec<f64>,
    pub(crate) sa_power_w: Vec<f64>,
    pub(crate) th: ThField,
    pub(crate) th_energy_bal_rel_err: f64,
    pub(crate) rb_flow_frac_pct: f64,
    pub(crate) t_na_out_max_k: f64,
    pub(crate) recon: PinReconResult,
    pub(crate) pk: PeakPinSummary,
}

/// [`SpxCoupledOut`] bundled with the `TH` model, boundary inputs, nodal powers `[W]`, and last
/// eigen solution for downstream `M8c` replica warm-starting.
pub(crate) struct SpxCoupledBundle {
    pub(crate) out: SpxCoupledOut,
    pub(crate) dz_m: Vec<f64>,
    pub(crate) th_model: MultiChannelThModel,
    pub(crate) bc: CoreBoundaryInputs,
    pub(crate) p_nodes_w: Vec<f64>,
    /// Flux and `k` of the last eigen solve of the coupled loop.
    pub(crate) eig: (FluxVec, f64),
}

// - enumerations section                                                             - //

/// Where the coupled hot-full-power loop starts.
#[derive(Clone, Copy)]
pub(crate) enum CoupledStart<'a> {
    /// From an isothermal eigen state: its power seeds the first TH solve.
    Cold {
        op: &'a MultiGroupOperator,
        phi: &'a FluxVec,
        k: f64,
    },
    /// From a converged coupled state (M8c replicas): its TH field and flux seed the loop.
    Warm {
        th: &'a ThField,
        phi: &'a FluxVec,
        k: f64,
    },
}

// - functions section                                                                - //

/// Convenience wrapper calling [`run_spx_coupled_th_full`] from a cold isothermal eigen state
/// with nominal `TH` closure scales.
#[allow(
    clippy::too_many_arguments,
    reason = "passes coupled TH shell counts, backend, and convergence tolerances into equilibrium loop"
)]
fn run_spx_coupled_th(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    regs_conf2: &[usize],
    op_conf2: &MultiGroupOperator,
    phi_conf2_eig: &FluxVec,
    keff_conf2: f64,
    pin_shells: (usize, usize),
    th_tol: f64,
    fast: bool,
    backend: &mut ComputeBackend,
) -> Result<SpxCoupledOut, String> {
    run_spx_coupled_th_full(
        ctx,
        map,
        regs_conf2,
        CoupledStart::Cold {
            op: op_conf2,
            phi: phi_conf2_eig,
            k: keff_conf2,
        },
        pin_shells,
        th_tol,
        fast,
        ClosureScales::NOMINAL,
        backend,
    )
    .map(|b| b.out)
}

/// Solves the Anderson–Picard coupled hot-full-power Superphénix equilibrium from either a cold or
/// warm [`CoupledStart`] using `closures`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "builds coupled Anderson-Picard equilibrium over full 3D core with backend routing and the M8c closure multipliers"
)]
pub(crate) fn run_spx_coupled_th_full(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    regs_conf2: &[usize],
    start: CoupledStart<'_>,
    (pin_fuel_shells, pin_clad_shells): (usize, usize),
    th_tol: f64,
    fast: bool,
    closures: ClosureScales,
    backend: &mut ComputeBackend,
) -> Result<SpxCoupledBundle, String> {
    let n_hex = map.assemblies.len();
    let nz = ctx.mesh.nz();
    let p_th_core = if map.sector_120 { 1.0e9_f64 } else { 3.0e9_f64 };
    let mdot_core = if map.sector_120 {
        5_466.666_7_f64
    } else {
        16_400.0_f64
    };
    let dz_m: Vec<f64> = ctx
        .mesh
        .z_edges()
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();
    let th_cfg = if fast {
        ThModelConfig::default()
    } else {
        let mut cfg = ThModelConfig::verification();
        cfg.channel_tol_rel = cfg.channel_tol_rel.min(th_tol * 1.0e-6).max(1.0e-14);
        cfg.outer_temp_tol_k = cfg.outer_temp_tol_k.min(th_tol).max(1.0e-11);
        cfg
    };
    let th_model = build_spx_core_channels(
        map,
        &dz_m,
        pin_fuel_shells.max(2),
        pin_clad_shells.max(1),
        10.0,
        th_cfg,
    )
    .map_err(|e| format!("spx th_model: {e:?}"))?;
    let th_model = if closures == ClosureScales::NOMINAL {
        th_model
    } else {
        // M8c replicas: perturbed closures, and temperatures computed past the solidus (the
        // melt margin is a BEPU output) instead of a hard stop.
        let mut m = th_model
            .with_closure_scales(closures)
            .map_err(|e| format!("spx th closures: {e:?}"))?;
        m.cfg.pin_cfg.check_melt = false;
        m
    };
    let mapper =
        ThSpatialMapper::from_hex_z_mesh(n_hex, ctx.mesh.base_2d().cells_per_hex(), nz)
            .map_err(|e| format!("spx mapper: {e:?}"))?;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_hex],
        mdot_core: KgPerS::new(mdot_core),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0; 2],
    };

    let (th_init, start_eig) = match start {
        CoupledStart::Cold { op, phi, k } => {
            let phi_init = normalize_power(op, phi, p_th_core)
                .map_err(|e| format!("norm0: {e:?}"))?;
            let (qp0, qd0) = op
                .cell_prompt_and_decay_power(&phi_init.0)
                .map_err(|e| format!("q0: {e:?}"))?;
            let q0_cells: Vec<f64> = qp0.iter().zip(&qd0).map(|(&a, &b)| a + b).collect();
            let p0_nodes = mapper
                .neutronics_power_to_th(&q0_cells, ctx.mesh.cell_volumes())
                .map_err(|e| format!("p0: {e:?}"))?;
            let th_init = th_model
                .solve_steady(&p0_nodes, &bc)
                .map_err(|e| format!("th0: {e:?}"))?;
            (th_init, (phi.clone(), k))
        }
        CoupledStart::Warm { th, phi, k } => (th.clone(), (phi.clone(), k)),
    };
    let t_eff_init: Vec<f64> = th_init.t_eff.iter().map(|v| v.get()).collect();
    let t_na_init: Vec<f64> = th_init.t_na.iter().map(|v| v.get()).collect();
    let mut coupler_th = th_init;
    let aa = AndersonPicardCoupler::new(if fast {
        AndersonPicardConfig {
            m_aa: 3,
            max_iters: 20,
            k_tol: 1.0e-6,
            power_rel_tol: 1.0e-4,
            t_eff_tol_k: 0.2,
            t_na_tol_k: 0.1,
            ..AndersonPicardConfig::default()
        }
    } else {
        AndersonPicardConfig {
            m_aa: 4,
            max_iters: 25,
            k_tol: ctx.tol.k_tol.clamp(1.0e-10, 1.0e-8),
            power_rel_tol: (th_tol * 1.0e-3).clamp(1.0e-8, 1.0e-6),
            t_eff_tol_k: th_tol.clamp(1.0e-5, 1.0e-3),
            t_na_tol_k: (0.5 * th_tol).clamp(5.0e-6, 5.0e-4),
            ..AndersonPicardConfig::default()
        }
    });
    let mut last_eig = start_eig;
    let aa_sol = aa
        .solve(&t_eff_init, &t_na_init, |t_e, t_n| {
            let rho_n: Vec<f64> = t_n
                .iter()
                .map(|&t| {
                    SodiumFinkLeibowitz
                        .density(Kelvin::new(t), bc.p_out)
                        .unwrap_or(865.0)
                })
                .collect();
            let (op, eig_f, ke) = solve_spx_eig_state(
                ctx,
                regs_conf2,
                t_e,
                t_n,
                &rho_n,
                Some((&last_eig.0, last_eig.1)),
                backend,
            )
            .map_err(atome_th::ThError::InvalidInput)?;
            last_eig = (eig_f.clone(), ke);
            let phi_p = normalize_power(&op, &eig_f, p_th_core)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let (qp, qd) = op
                .cell_prompt_and_decay_power(&phi_p.0)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let qc: Vec<f64> = qp.iter().zip(&qd).map(|(&a, &b)| a + b).collect();
            let pn = mapper.neutronics_power_to_th(&qc, ctx.mesh.cell_volumes())?;
            let t_th = Instant::now();
            let th_next =
                th_model.solve_steady_with_guess(&pn, &bc, Some(&coupler_th))?;
            spx_phase_add(3, t_th);
            coupler_th = th_next.clone();
            Ok((ke, qc, th_next))
        })
        .map_err(|e| format!("spx anderson: {e:?}"))?;

    let (out, p_nodes_w) =
        finalize_spx_coupled_th(ctx, map, &th_model, &mapper, aa_sol, backend)?;
    Ok(SpxCoupledBundle {
        out,
        dz_m,
        th_model,
        bc,
        p_nodes_w,
        eig: last_eig,
    })
}

/// Post-processes a converged coupled solution: projects nodal powers `[W]`, reconstructs
/// `117,493` pin powers (scaling the center hex by `3x` in `sector_120`), and runs paired peak-pin
/// `TDMA` solves.
pub(crate) fn finalize_spx_coupled_th(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    th_model: &MultiChannelThModel,
    mapper: &ThSpatialMapper,
    aa_sol: CoupledSteadySolution,
    backend: &mut ComputeBackend,
) -> Result<(SpxCoupledOut, Vec<f64>), String> {
    let n_hex = map.assemblies.len();
    let nz = ctx.mesh.nz();
    let p_final_nodes = mapper
        .neutronics_power_to_th(&aa_sol.q_w_cm3, ctx.mesh.cell_volumes())
        .map_err(|e| format!("p_final: {e:?}"))?;
    let th_energy_bal_rel_err =
        steady_energy_balance_rel_error(&aa_sol.th, &p_final_nodes)
            .map_err(|e| format!("bal err: {e:?}"))?;
    let sa_power_w: Vec<f64> = (0..n_hex)
        .map(|c| p_final_nodes[c * nz..(c + 1) * nz].iter().sum())
        .collect();
    let sa_tilt: Vec<f64> = map
        .assemblies
        .iter()
        .map(|sa| 0.05 * (usize_to_f64(sa.ring) / usize_to_f64(map.outer_ring)))
        .collect();
    // In a 120-degree sector the centre assembly carries one third of its physical power (the
    // mesh keeps one third of its volume); pins are physical, so reconstruct them from the full
    // centre power.
    let recon_power: Vec<f64> = map
        .assemblies
        .iter()
        .zip(&sa_power_w)
        .map(|(sa, &p)| {
            if map.sector_120 && sa.q == 0 && sa.r == 0 {
                3.0 * p
            } else {
                p
            }
        })
        .collect();
    let mut recon =
        reconstruct_core_pin_powers(map, &recon_power, Some(&sa_tilt), ctx.bundle)
            .map_err(|e| format!("pin recon: {e:?}"))?;
    if backend.is_cuda() {
        let unit_sa_powers: Vec<f64> = map
            .assemblies
            .iter()
            .map(|sa| match sa.zone {
                AssemblyZone::InnerCoreMox
                | AssemblyZone::OuterCoreMox
                | AssemblyZone::RadialBlanket => usize_to_f64(sa.n_pins),
                _ => 0.0,
            })
            .collect();
        let unit =
            reconstruct_core_pin_powers(map, &unit_sa_powers, Some(&sa_tilt), ctx.bundle)
                .map_err(|e| format!("pin recon unit: {e:?}"))?;
        recon.pin_powers_w = backend.reconstruct_pins(
            &unit.sa_pin_offsets,
            &recon_power,
            &unit.pin_powers_w,
        )?;
    }
    let mask_mox: Vec<bool> = map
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
        &aa_sol.th,
        &p_final_nodes,
        &recon.fq_per_sa,
        &mask_mox,
    )
    .map_err(|e| format!("paired peak pins: {e:?}"))?;

    let mdot_tot: f64 = aa_sol.th.mdot_ch.iter().map(|m| m.get()).sum();
    let mdot_rb: f64 = map
        .assemblies
        .iter()
        .enumerate()
        .filter(|&(_, sa)| sa.zone == AssemblyZone::RadialBlanket)
        .map(|(c, _)| aa_sol.th.mdot_ch[c].get())
        .sum();
    let t_na_out_max_k = (0..n_hex)
        .map(|c| aa_sol.th.t_na[c * nz + nz - 1].get())
        .fold(0.0_f64, f64::max);

    Ok((
        SpxCoupledOut {
            k_hot: aa_sol.k_eff,
            q_w_cm3: aa_sol.q_w_cm3,
            sa_power_w,
            th: aa_sol.th,
            th_energy_bal_rel_err,
            rb_flow_frac_pct: 100.0 * mdot_rb / mdot_tot,
            t_na_out_max_k,
            recon,
            pk,
        },
        p_final_nodes,
    ))
}

/// Builds a `Hex1` 2D plot mesh with zone category IDs for Superphénix SVG map export.
fn build_spx_plot_hex1_mesh(map: &CoreMap) -> Result<Hex2dMesh, String> {
    let coords: Vec<AxialCoord> = map
        .assemblies
        .iter()
        .map(|a| AxialCoord { q: a.q, r: a.r })
        .collect();
    let regs_2d: Vec<usize> = map
        .assemblies
        .iter()
        .map(|sa| sa.zone.category_id())
        .collect();
    Hex2dMesh::new(
        &coords,
        &regs_2d,
        map.pitch_cold_cm,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("plot Hex2dMesh: {e:?}"))
}

/// Writes the categorical 8-zone Superphénix core map SVG (`spx_core_zones.svg`).
fn write_spx_zone_map_svg(
    out_dir: &Path,
    plot_2d: &Hex2dMesh,
    cell_zone_ids: &[usize],
    show_edges: bool,
) -> Result<(), String> {
    let cat_legend: [([u8; 3], &str); 8] = [
        ([185, 28, 28], "IC MOX (190)"),
        ([245, 158, 11], "OC MOX (168)"),
        ([101, 163, 13], "RB UO_{2} (225)"),
        ([30, 41, 59], "SCP (21)"),
        ([124, 58, 237], "SAC (3)"),
        ([253, 230, 138], "DIMEP (18)"),
        ([6, 182, 212], "NG (3)"),
        ([203, 213, 225], "Refl (291)"),
    ];
    let cat_spec = CategoricalMapSpec {
        heatmap: HeatmapSpec {
            title: "Superphénix CMP Core Zone Map (919 SAs)",
            subtitle: "IC/OC MOX (271-pin), RB UO_{2} (91-pin), SCP (6+15), SAC (3), DIMEP (18), NG (3) & Refl",
            x_label: "x [cm]",
            y_label: "y [cm]",
            colorbar_label: "Core Zone",
            colormap: ColorMap::Categorical,
            show_cell_edges: show_edges,
        },
        legend: &cat_legend,
        region_ids: Some(cell_zone_ids),
    };
    write_categorical_polygon_map_svg(
        &out_dir.join("spx_core_zones.svg"),
        plot_2d.points_2d(),
        plot_2d.verts_per_cell(),
        plot_2d.cell_vertices(),
        cell_zone_ids,
        &cat_spec,
    )
    .map_err(|e| format!("svg spx_core_zones.svg: {e}"))
}

/// Writes the five `M7a` Superphénix SVG figures (zone map, assembly power, `F_q`, sodium outlet
/// temperature, and 21-`SCP` S-curve) into `out_dir`.
fn export_spx_svgs(
    out_dir: &Path,
    map: &CoreMap,
    mesh: &HexZMesh,
    sa_power_w: &[f64],
    recon: &PinReconResult,
    th: &ThField,
    csd_pts: &[(f64, f64, f64)],
) -> Result<(), String> {
    let cph = mesh.base_2d().cells_per_hex();
    let n_hex = map.assemblies.len();
    let nz = mesh.nz();
    let show_edges = !map.sector_120;

    let owned_hex1: Option<Hex2dMesh> = if cph == 1 {
        None
    } else {
        Some(build_spx_plot_hex1_mesh(map)?)
    };
    let plot_2d = owned_hex1.as_ref().unwrap_or_else(|| mesh.base_2d());

    let mut cell_zone_ids = Vec::with_capacity(n_hex);
    let mut p_mw_vals = Vec::with_capacity(n_hex);
    let mut fq_vals = Vec::with_capacity(n_hex);
    let mut t_na_out_vals = Vec::with_capacity(n_hex);
    for (c, sa) in map.assemblies.iter().enumerate() {
        cell_zone_ids.push(sa.zone.category_id());
        // Assemblies without fission power (reflectors, absorbers, diluents) are drawn as
        // no-data grey, so the colour scale spans the fuelled assemblies only.
        let fuelled = sa_power_w[c] > 0.0;
        p_mw_vals.push(if fuelled {
            sa_power_w[c] * 1.0e-6
        } else {
            f64::NAN
        });
        fq_vals.push(if fuelled {
            recon.fq_per_sa[c]
        } else {
            f64::NAN
        });
        t_na_out_vals.push(th.t_na[c * nz + nz - 1].get());
    }

    let pts = plot_2d.points_2d();
    let vpc = plot_2d.verts_per_cell();
    let cv = plot_2d.cell_vertices();
    let mesh_lbl = match cph {
        1 => "Hex1",
        6 => "Tri(1)",
        24 => "Tri(2)",
        _ => "Tri(k)",
    };
    let power_subtitle =
        format!("Coupled 3D {mesh_lbl} × {nz}L SP_{{3}} + Anderson-TH Equilibrium");
    write_spx_zone_map_svg(out_dir, plot_2d, &cell_zone_ids, show_edges)?;

    let specs: &[(&str, &[f64], HeatmapSpec<'_>)] = &[
        (
            "spx_assembly_power.svg",
            &p_mw_vals,
            HeatmapSpec {
                title: "Superphénix Assembly Thermal Power",
                subtitle: &power_subtitle,
                x_label: "x [cm]",
                y_label: "y [cm]",
                colorbar_label: "P_{SA} [MW]",
                colormap: ColorMap::Inferno,
                show_cell_edges: show_edges,
            },
        ),
        (
            "spx_peak_pin_fq.svg",
            &fq_vals,
            HeatmapSpec {
                title: "Tier 1 Reconstructed Intra-SA Pin Peaking F_{q}",
                subtitle: "117,493 Fuel/Blanket Pins via Schema v1.5 /pin_recon",
                x_label: "x [cm]",
                y_label: "y [cm]",
                colorbar_label: "F_{q} [-]",
                colormap: ColorMap::Viridis,
                show_cell_edges: show_edges,
            },
        ),
        (
            "spx_t_na_outlet.svg",
            &t_na_out_vals,
            HeatmapSpec {
                title: "Subassembly Sodium Outlet Temperature",
                subtitle: "4-Zone MOX + 3-Zone RB Graded Orificing (919 Channels)",
                x_label: "x [cm]",
                y_label: "y [cm]",
                colorbar_label: "T_{Na,out} [K]",
                colormap: ColorMap::Inferno,
                show_cell_edges: show_edges,
            },
        ),
    ];
    for (fname, vals, spec) in specs {
        write_polygon_heatmap_svg(
            &out_dir.join(fname),
            pts,
            vpc,
            cv,
            vals,
            Some(&cell_zone_ids),
            spec,
        )
        .map_err(|e| format!("svg {fname}: {e}"))?;
    }

    let csd_curve: Vec<(f64, f64)> = csd_pts
        .iter()
        .map(|&(ins, _, rho)| (ins * 100.0, rho))
        .collect();
    write_line_chart_svg(
        &out_dir.join("spx_csd_scurve.svg"),
        "21-SCP Control Rod Bank Integral Reactivity Worth",
        "Bank Insertion [%]",
        "Δρ [pcm]",
        &csd_curve,
    )
    .map_err(|e| format!("svg csd: {e}"))
}

/// Writes per-zone reconstructed pin-power peaking and conservation summary CSV
/// (`spx_pin_recon_summary.csv`).
fn write_spx_pin_recon_summary_csv(
    out_dir: &Path,
    map: &CoreMap,
    sa_power_w: &[f64],
    recon: &PinReconResult,
) -> Result<(), String> {
    let mut f = fs::File::create(out_dir.join("spx_pin_recon_summary.csv"))
        .map_err(|e| format!("pin recon csv: {e}"))?;
    writeln!(
        f,
        "zone,n_sas,n_pins,max_fq,peak_pin_kw,total_zone_mw,max_conservation_rel_err"
    )
    .map_err(|e| format!("{e}"))?;
    for (zone, label) in [
        (AssemblyZone::InnerCoreMox, "IC_MOX"),
        (AssemblyZone::OuterCoreMox, "OC_MOX"),
        (AssemblyZone::RadialBlanket, "RB_UO2"),
    ] {
        let mut n_sas = 0_usize;
        let mut n_pins = 0_usize;
        let mut max_fq = 0.0_f64;
        let mut pk_w = 0.0_f64;
        let mut tot_w = 0.0_f64;
        for (c, sa) in map.assemblies.iter().enumerate() {
            if sa.zone == zone {
                n_sas += 1;
                n_pins += sa.n_pins;
                max_fq = max_fq.max(recon.fq_per_sa[c]);
                pk_w = pk_w.max(recon.peak_pin_power_w_per_sa[c]);
                tot_w += sa_power_w[c];
            }
        }
        writeln!(
            f,
            "{label},{n_sas},{n_pins},{max_fq:.6},{:.4},{:.4},{:.4e}",
            pk_w * 1.0e-3,
            tot_w * 1.0e-6,
            recon.max_conservation_rel_err
        )
        .map_err(|e| format!("{e}"))?;
    }
    Ok(())
}

/// Writes optional 3D `VTU`/`PVD` snapshots, `M7a` CSV summaries, and backend `run_meta.csv`
/// telemetry into `out_dir`.
#[allow(
    clippy::too_many_lines,
    reason = "writes optional 3D VTU snapshot, M7a Superphénix CSV summaries, and backend telemetry"
)]
fn export_spx_vtk_and_csvs(
    out_dir: &Path,
    map: &CoreMap,
    mesh: &HexZMesh,
    stages: &SpxStagesOutput,
    solve_dur: Duration,
    skip_vtk: bool,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    let op_ref = &stages.op_conf1;
    let phi_ref = &stages.phi_conf1;
    let coupled = &stages.coupled;
    let csd_pts = stages.csd_pts.as_slice();
    let res = &stages.res;
    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "spx_bench",
        solve_dur,
        None,
        None,
    )?;

    if !skip_vtk {
        let mut pvd = PvdSeriesWriter::new(out_dir.join("spx_3d"), "core")
            .map_err(|e| format!("spx pvd: {e}"))?;
        let vtk = mesh.export_vtk_geometry();
        let phi0_g0: Vec<f64> = (0..mesh.num_cells())
            .map(|c| op_ref.scalar_flux_at(&phi_ref.0, 0, c))
            .collect();
        let reg_f: Vec<f64> = mesh
            .cell_regions()
            .iter()
            .map(|&r| usize_to_f64(r))
            .collect();
        write_vtk_mesh(
            &mut pvd,
            0.0,
            &vtk,
            &[
                CellFieldView {
                    name: "power_w_cm3",
                    values: &coupled.q_w_cm3,
                },
                CellFieldView {
                    name: "phi0_g1",
                    values: &phi0_g0,
                },
                CellFieldView {
                    name: "region_id",
                    values: &reg_f,
                },
            ],
        )?;
    }

    let mut f_csd = fs::File::create(out_dir.join("spx_csd_scurve.csv"))
        .map_err(|e| format!("csd csv: {e}"))?;
    writeln!(f_csd, "insertion_pct,k_eff,rho_pcm").map_err(|e| format!("{e}"))?;
    for &(ins, k, rho) in csd_pts {
        writeln!(f_csd, "{:.2},{k:.8},{rho:.2}", ins * 100.0)
            .map_err(|e| format!("{e}"))?;
    }

    let nz = mesh.nz();
    let mut f_sa = BufWriter::new(
        fs::File::create(out_dir.join("spx_assembly_summary.csv"))
            .map_err(|e| format!("sa csv: {e}"))?,
    );
    writeln!(
        f_sa,
        "sa_idx,q,r,ring,zone,orifice_zone,p_sa_mw,fq_pin,p_pin_max_kw,t_na_out_k,t_fuel_avg_k,t_fuel_peak_k,t_clad_inner_peak_k,mdot_kg_s"
    )
    .map_err(|e| format!("{e}"))?;
    for (c, sa) in map.assemblies.iter().enumerate() {
        writeln!(
            f_sa,
            "{c},{},{},{},{},{},{:.4},{:.5},{:.4},{:.2},{:.2},{:.2},{:.2},{:.4}",
            sa.q,
            sa.r,
            sa.ring,
            sa.zone.as_str(),
            sa.orifice_zone,
            coupled.sa_power_w[c] * 1.0e-6,
            coupled.recon.fq_per_sa[c],
            coupled.recon.peak_pin_power_w_per_sa[c] * 1.0e-3,
            coupled.th.t_na[c * nz + nz - 1].get(),
            coupled.pk.t_fuel_avg_max_k[c],
            coupled.pk.t_fuel_peak_max_k[c],
            coupled.pk.t_clad_inner_peak_max_k[c],
            coupled.th.mdot_ch[c].get(),
        )
        .map_err(|e| format!("{e}"))?;
    }
    f_sa.flush().map_err(|e| format!("sa csv flush: {e}"))?;

    write_spx_pin_recon_summary_csv(out_dir, map, &coupled.sa_power_w, &coupled.recon)?;

    let mut f_sum = fs::File::create(out_dir.join("spx_startup_summary.csv"))
        .map_err(|e| format!("startup csv: {e}"))?;
    writeln!(
        f_sum,
        "n_assemblies,n_cells_3d,n_axial,n_reconstructed_pins,n_explicit_tdma_pins,keff_conf1,keff_conf2,adjoint_mismatch_pcm,beta_eff_pcm,lambda_gen_s,doppler_kd_pcm,na_void_total_pcm,na_void_ic_pcm,csd_total_worth_pcm,th_energy_bal_rel_err,rb_flow_frac_pct,t_fuel_avg_max_k,t_fuel_peak_max_k,t_clad_inner_peak_k,t_na_out_max_k,pin_recon_cons_err,wall_time_s,sector120_mismatch_pcm,mesh_subdivision,cells_per_hex,n_groups,core_map_sha256"
    )
    .and_then(|()| {
        writeln!(
            f_sum,
            "{},{},{},{},{},{:.8},{:.8},{:.4e},{:.3},{:.5e},{:.2},{:.2},{:.2},{:.2},{:.4e},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4e},{:.3},{:.4e},{},{},{},{}",
            res.n_assemblies,
            res.n_cells_3d,
            res.n_axial,
            res.n_reconstructed_pins,
            res.n_explicit_tdma_pins,
            res.keff_conf1,
            res.keff_conf2,
            res.adjoint_mismatch_pcm,
            res.beta_eff_pcm,
            res.lambda_gen_s,
            res.doppler_kd_pcm,
            res.na_void_total_pcm,
            res.na_void_ic_pcm,
            res.csd_total_worth_pcm,
            res.th_energy_bal_rel_err,
            res.rb_flow_frac_pct,
            res.t_fuel_avg_max_k,
            res.t_fuel_peak_max_k,
            res.t_clad_inner_peak_k,
            res.t_na_out_max_k,
            res.pin_recon_cons_err,
            res.wall_time_s,
            res.sector120_mismatch_pcm,
            res.mesh_subdivision,
            res.cells_per_hex,
            res.n_groups,
            res.core_map_sha256,
        )
    })
    .map_err(|e| format!("startup row: {e}"))
}

// - types section                                                                    - //

/// Executes Milestone 7a **Superphénix Start-Up Part I** (`Conf1`/`Conf2`, full-core `919`-SA
/// or `307`-SA 120° sector 3D Hex-Z `TransportSp3`, Anderson-TH + `117,493`-pin reconstruction +
/// `941` explicit TDMA pins, Doppler, Na-void, discrete adjoint kinetics, and CSD S-curve).
///
pub(crate) type SpxNzSegs = (usize, usize, usize, usize, usize);

// - constants section                                                                - //

/// Repository-relative path of the canonical Superphénix core map.
const SPX_CORE_MAP_REL: &str = "data/core_maps/superphenix_919.json";

// - structures section                                                               - //

/// The Superphénix core map a bench runs on, with its provenance.
pub(crate) struct SpxCoreMapSource {
    pub(crate) map: CoreMap,
    /// `env:<path>` (from `ATOME_CORE_MAP`), `file:data/core_maps/superphenix_919.json`
    /// (found from the working directory or one of its ancestors) or `builtin:superphenix_919`.
    pub(crate) source: String,
    /// SHA-256 of the map's canonical JSON.
    pub(crate) sha256: String,
}

// - functions section                                                                - //

/// Loads the core map for an optional [`SpxCorePreset`] (if `None`, follows `ATOME_CORE_MAP`,
/// then `data/core_maps/superphenix_919.json`, then the built-in `CMP` map).
///
/// # Errors
/// Returns `Err(String)` if a map file fails to load or validate.
pub(crate) fn load_spx_core_map_for_preset(
    preset: Option<SpxCorePreset>,
) -> Result<SpxCoreMapSource, String> {
    if let Some(p) = preset {
        let rel = match p {
            SpxCorePreset::Cmp => SPX_CORE_MAP_REL,
            SpxCorePreset::Nominal => "data/core_maps/superphenix_919_nominal.json",
            SpxCorePreset::C1d => "data/core_maps/superphenix_919_c1d.json",
        };
        let found = std::env::current_dir().ok().and_then(|cwd| {
            cwd.ancestors()
                .map(|d| d.join(rel))
                .find(|path| path.is_file())
                .map(|path| (path, format!("file:{rel}")))
        });
        let (map, source) = match found {
            Some((path, label)) => (
                atome_io::load_core_map(&path)
                    .map_err(|e| format!("load core map '{}': {e:?}", path.display()))?,
                label,
            ),
            None => (
                CoreMap::superphenix_919_preset(p)
                    .map_err(|e| format!("preset core map '{}': {e:?}", p.as_str()))?,
                format!("builtin:superphenix_919_{}", p.as_str()),
            ),
        };
        let json = atome_io::core_map_json_string(&map)
            .map_err(|e| format!("core map digest: {e:?}"))?;
        let sha256 = atome_io::oracle::sha256_hex_bytes(json.as_bytes());
        return Ok(SpxCoreMapSource {
            map,
            source,
            sha256,
        });
    }
    load_spx_core_map()
}

/// Loads the core map: `ATOME_CORE_MAP` names a file explicitly (an error if it does not load);
/// otherwise the canonical JSON is searched in the working directory and its ancestors, so the
/// Makefile targets that run from `service_b/` use the committed map; otherwise the builtin
/// canonical map is used. The digest covers the canonical JSON of the map actually used.
///
/// # Errors
/// Returns `Err(String)` if a map file fails to load or validate.
pub(crate) fn load_spx_core_map() -> Result<SpxCoreMapSource, String> {
    let explicit = std::env::var_os("ATOME_CORE_MAP").map(PathBuf::from);
    let found = match explicit {
        Some(p) => Some((p.clone(), format!("env:{}", p.display()))),
        None => std::env::current_dir().ok().and_then(|cwd| {
            cwd.ancestors()
                .map(|d| d.join(SPX_CORE_MAP_REL))
                .find(|p| p.is_file())
                .map(|p| (p, format!("file:{SPX_CORE_MAP_REL}")))
        }),
    };
    let (map, source) = match found {
        Some((path, label)) => (
            atome_io::load_core_map(&path)
                .map_err(|e| format!("load core map '{}': {e:?}", path.display()))?,
            label,
        ),
        None => (
            CoreMap::superphenix_919()
                .map_err(|e| format!("canonical core map: {e:?}"))?,
            "builtin:superphenix_919".to_string(),
        ),
    };
    let json = atome_io::core_map_json_string(&map)
        .map_err(|e| format!("core map digest: {e:?}"))?;
    let sha256 = atome_io::oracle::sha256_hex_bytes(json.as_bytes());
    Ok(SpxCoreMapSource {
        map,
        source,
        sha256,
    })
}

// - structures section                                                               - //

/// Bundle, core map (with provenance), subdivision, and axial layer split of one Superphénix run.
pub(crate) struct SpxSetup {
    pub(crate) bundle: NuclearDataBundle,
    pub(crate) map: CoreMap,
    pub(crate) subdivision: HexSubdivision,
    pub(crate) nz_segs: SpxNzSegs,
    pub(crate) core_map_source: String,
    pub(crate) core_map_sha256: String,
}

// - functions section                                                                - //

/// Loads the bundle and core map of a Superphénix run and splits the axial layers.
///
/// # Errors
/// Returns `Err(String)` for `--sector120` with a `Tri(k)` mesh, a layer count outside
/// `5..=AXIAL_MAX_LAYERS`, or a bundle/core map that fails to load.
pub(crate) fn load_spx_bundle_and_map(opts: &SpxBenchOpts) -> Result<SpxSetup, String> {
    let bundle = match &opts.bundle_dir {
        Some(dir) => {
            atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e:?}"))?
        }
        None => build_builtin_spx_v15_bundle()?,
    };
    let ng = bundle.manifest().num_groups;
    let (subdivision, n_layers) = match &opts.precision {
        Some(prec) => prec.effective_spx_grid(ng),
        None => (
            opts.subdivision,
            match opts.nz_override {
                Some(n) => n,
                None if opts.fast => 8,
                None => 18,
            },
        ),
    };
    let n_layers = opts.nz_override.map_or(n_layers, |n| {
        if opts.precision.is_some()
            && ng >= 16
            && matches!(opts.subdivision, HexSubdivision::Tri(k) if k >= 2)
        {
            n_layers
        } else {
            n
        }
    });
    if opts.sector_120 && subdivision != HexSubdivision::Hex1 {
        return Err(
            "--sector120 requires --subdivision hex1 for coupled full-core TH: while Tri(k) \
             sector120 is an exact FVM neutronics quotient, coupled TH assumes Hex1 center-channel scaling"
                .to_string(),
        );
    }
    let SpxCoreMapSource {
        map: full_map,
        source,
        sha256,
    } = load_spx_core_map_for_preset(opts.preset)?;
    let map = if opts.sector_120 {
        full_map
            .to_sector_120()
            .map_err(|e| format!("sector120 core_map: {e:?}"))?
    } else {
        full_map
    };
    // C25: the five axial zones always receive exactly `n_layers` layers in total.
    let nz_segs = axial_zone_layers(n_layers).ok_or_else(|| {
        format!(
            "--nz {n_layers} must be in 5..={AXIAL_MAX_LAYERS} (one layer per axial zone)"
        )
    })?;
    Ok(SpxSetup {
        bundle,
        map,
        subdivision,
        nz_segs,
        core_map_source: source,
        core_map_sha256: sha256,
    })
}

/// Solves the isothermal (`900 K` fuel / `720 K` sodium) Conf-1 `k_eff` on `map`.
fn solve_map_conf1_k(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    subdivision: HexSubdivision,
    nz_segs: SpxNzSegs,
    ng: usize,
    rho_na_nom: f64,
    backend: &mut ComputeBackend,
) -> Result<f64, String> {
    let (h_mesh, _, h_regs) =
        build_spx_hex_z_mesh(map, subdivision, nz_segs, ng, ctx.lut, (0.0, 0.0, 0.0))?;
    let h_pat = MeshSparsityPattern::build(&h_mesh)
        .map_err(|e| format!("parity pattern: {e:?}"))?;
    let h_ctx = SpxSolveCtx {
        bundle: ctx.bundle,
        lut: ctx.lut,
        mesh: &h_mesh,
        pattern: &h_pat,
        neut: ctx.neut,
        tol: ctx.tol,
        cmfd: ctx.cmfd,
    };
    let n_nodes = map.assemblies.len() * h_mesh.nz();
    let te = vec![900.0_f64; n_nodes];
    let tn = vec![720.0_f64; n_nodes];
    let rn = vec![rho_na_nom; n_nodes];
    let (_, _, k) = solve_spx_eig_state(&h_ctx, &h_regs, &te, &tn, &rn, None, backend)?;
    Ok(k)
}

/// Evaluates `|k_sector120 - k_full| * 1e5` `[pcm]` on Conf-1, returning `NaN` when `map` is
/// already a `120°` sector.
fn eval_sector120_parity_pcm(
    ctx: &SpxSolveCtx<'_>,
    map: &CoreMap,
    (subdivision, nz_segs, ng): (HexSubdivision, SpxNzSegs, usize),
    (rho_na_nom, keff_conf1): (f64, f64),
    backend: &mut ComputeBackend,
) -> Result<f64, String> {
    // Not evaluated (NaN, never a passing 0.0): sector runs have no full core to compare with.
    if map.sector_120 {
        return Ok(f64::NAN);
    }
    let sec_map = map
        .to_sector_120()
        .map_err(|e| format!("parity sector120: {e:?}"))?;
    let k_sec =
        solve_map_conf1_k(ctx, &sec_map, subdivision, nz_segs, ng, rho_na_nom, backend)?;
    Ok((k_sec - keff_conf1).abs() * 1.0e5)
}

/// Evaluates `|k_eff(307-SA sector) - k_eff(919-SA full core)| * 1e5` `[pcm]` on the canonical
/// CMP core map at arbitrary `subdivision` (`Tri(1)`, `Tri(2)`, etc.) and `nz_segs`.
///
/// # Errors
/// Returns `Err(String)` if mesh assembly, eigensolve, or sector extraction fails.
#[cfg(test)]
pub(crate) fn eval_spx_sector120_parity_pcm(
    subdivision: HexSubdivision,
    nz_segs: (usize, usize, usize, usize, usize),
) -> Result<f64, String> {
    let bundle = build_builtin_spx_v15_bundle()?;
    let lut = resolve_spx_region_indices(&bundle)?;
    let full_map = load_spx_core_map()?.map;
    let ng = bundle.manifest().num_groups;
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na density: {e:?}"))?;
    let (mesh, _, _) =
        build_spx_hex_z_mesh(&full_map, subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("pattern: {e:?}"))?;
    let mut backend = ComputeBackend::Cpu;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let tol = EigenTol {
        k_tol: 1.0e-10,
        flux_tol: 1.0e-9,
        fiss_tol: 1.0e-9,
        inner_floor: 1.0e-11,
    };
    let cmfd = Some(CmfdConfig {
        spatial_block: mesh.base_2d().cells_per_hex(),
        ..CmfdConfig::default()
    });
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd,
    };
    let k_full = solve_map_conf1_k(
        &ctx,
        &full_map,
        subdivision,
        nz_segs,
        ng,
        rho_na_nom,
        &mut backend,
    )?;
    eval_sector120_parity_pcm(
        &ctx,
        &full_map,
        (subdivision, nz_segs, ng),
        (rho_na_nom, k_full),
        &mut backend,
    )
}

// - structures section                                                               - //

/// Collected Conf-1/Conf-2 eigenvalues, mismatches `[pcm]`, kinetics, reactivity coefficients,
/// S-curve worth `[pcm]`, and solve duration for [`assemble_spx_startup_result`].
struct SpxDiagSummary<'a> {
    keff_conf1: f64,
    keff_conf2: f64,
    adjoint_mismatch_pcm: f64,
    sector120_mismatch_pcm: f64,
    kin: &'a KineticsParams,
    coeffs: (f64, f64, f64),
    csd_total_worth_pcm: f64,
    solve_dur: Duration,
}

// - functions section                                                                - //

/// CLI-style label of a radial subdivision (`hex1`, `tri1`, ...).
fn subdivision_label(s: HexSubdivision) -> String {
    match s {
        HexSubdivision::Hex1 => "hex1".to_string(),
        HexSubdivision::Tri(k) => format!("tri{k}"),
    }
}

// - structures section                                                               - //

/// Mesh, data and core-map descriptors recorded with a Superphénix result.
struct SpxRunDescriptors {
    mesh_subdivision: String,
    cells_per_hex: usize,
    n_groups: usize,
    core_map_source: String,
    core_map_sha256: String,
}

impl SpxRunDescriptors {
    // constructors

    /// Constructs descriptors for `subdivision` and `mesh` together with core-map provenance.
    fn new(
        subdivision: HexSubdivision,
        mesh: &HexZMesh,
        n_groups: usize,
        core_map_source: String,
        core_map_sha256: String,
    ) -> Self {
        Self {
            mesh_subdivision: subdivision_label(subdivision),
            cells_per_hex: mesh.base_2d().cells_per_hex(),
            n_groups,
            core_map_source,
            core_map_sha256,
        }
    }
}

// - functions section                                                                - //

/// Assembles the serialized [`SpxStartupResult`] record from solve diagnostics and coupled outputs.
fn assemble_spx_startup_result(
    map: &CoreMap,
    mesh: &HexZMesh,
    diag: &SpxDiagSummary<'_>,
    coupled: &SpxCoupledOut,
    desc: SpxRunDescriptors,
) -> SpxStartupResult {
    SpxStartupResult {
        n_assemblies: map.assemblies.len(),
        n_cells_3d: mesh.num_cells(),
        n_axial: mesh.nz(),
        n_reconstructed_pins: coupled.recon.pin_powers_w.len(),
        n_explicit_tdma_pins: coupled.pk.total_tdma_pins_solved,
        keff_conf1: diag.keff_conf1,
        keff_conf2: diag.keff_conf2,
        adjoint_mismatch_pcm: diag.adjoint_mismatch_pcm,
        sector120_mismatch_pcm: diag.sector120_mismatch_pcm,
        beta_eff_pcm: diag.kin.beta_eff * 1.0e5,
        lambda_gen_s: diag.kin.lambda_gen_s,
        doppler_kd_pcm: diag.coeffs.0,
        na_void_total_pcm: diag.coeffs.1,
        na_void_ic_pcm: diag.coeffs.2,
        csd_total_worth_pcm: diag.csd_total_worth_pcm,
        th_energy_bal_rel_err: coupled.th_energy_bal_rel_err,
        rb_flow_frac_pct: coupled.rb_flow_frac_pct,
        t_fuel_avg_max_k: coupled.pk.global_t_fuel_avg_k,
        t_fuel_peak_max_k: coupled.pk.global_t_fuel_peak_k,
        t_clad_inner_peak_k: coupled.pk.global_t_clad_inner_peak_k,
        t_na_out_max_k: coupled.t_na_out_max_k,
        pin_recon_cons_err: coupled.recon.max_conservation_rel_err,
        wall_time_s: diag.solve_dur.as_secs_f64(),
        mesh_subdivision: desc.mesh_subdivision,
        cells_per_hex: desc.cells_per_hex,
        n_groups: desc.n_groups,
        core_map_source: desc.core_map_source,
        core_map_sha256: desc.core_map_sha256,
    }
}

// - structures section                                                               - //

/// Deterministic steady-state 919-SA Superphénix snapshot used by CPU-vs-GPU oracle exports.
pub(crate) struct SpxOracleSnapshot {
    pub(crate) n_assemblies: usize,
    pub(crate) n_pins: usize,
    pub(crate) k_eff_conf1: f64,
    pub(crate) k_adj_conf1: f64,
    pub(crate) adjoint_mismatch_pcm: f64,
    pub(crate) beta_eff_pcm: f64,
    pub(crate) lambda_gen_s: f64,
    pub(crate) sa_powers_w: Vec<f64>,
    pub(crate) pin_powers_w: Vec<f64>,
    pub(crate) pin_recon_cons_err: f64,
    pub(crate) mesh_subdivision: String,
    pub(crate) cells_per_hex: usize,
    pub(crate) n_axial: usize,
    pub(crate) n_cells: usize,
    pub(crate) n_groups: usize,
    pub(crate) library_id: String,
    pub(crate) core_map_sha256: String,
}

// - functions section                                                                - //

/// Solves full 919-SA Superphénix `Conf1` criticality, exact discrete adjoint, kinetics,
/// and coupled `941`-pin TH + `117,493`-pin reconstruction without writing report SVGs.
pub(crate) fn solve_spx_oracle_snapshot(fast: bool) -> Result<SpxOracleSnapshot, String> {
    let opts = SpxBenchOpts {
        fast,
        ..SpxBenchOpts::default()
    };
    let SpxSetup {
        bundle,
        map,
        nz_segs,
        core_map_sha256,
        ..
    } = load_spx_bundle_and_map(&opts)?;
    let lut = resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let (mesh, _, regs_conf1) =
        build_spx_hex_z_mesh(&map, opts.subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("oracle pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: PrecondKind::Ic0,
            ..EigenConfig::default()
        },
    );
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-12,
        inner_floor: 1.0e-13,
    };
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd: None,
    };
    let n_nodes = map.assemblies.len() * mesh.nz();
    let t_eff_iso = vec![900.0_f64; n_nodes];
    let t_na_iso = vec![720.0_f64; n_nodes];
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("oracle na density: {e:?}"))?;
    let rho_na_iso = vec![rho_na_nom; n_nodes];
    let (op_conf1, phi_conf1, keff_conf1) = solve_spx_eig_state(
        &ctx,
        &regs_conf1,
        &t_eff_iso,
        &t_na_iso,
        &rho_na_iso,
        None,
        &mut ComputeBackend::Cpu,
    )?;
    let adj_conf1 = neut
        .solve_adjoint(&op_conf1, Some(keff_conf1), &tol)
        .map_err(|e| format!("oracle adjoint: {e:?}"))?;
    let kin = compute_kinetics_params(&op_conf1, &phi_conf1, &adj_conf1.flux)
        .map_err(|e| format!("oracle kinetics: {e:?}"))?;
    let pin_shells = if fast { (10, 3) } else { (24, 8) };
    let coupled = run_spx_coupled_th(
        &ctx,
        &map,
        &regs_conf1,
        &op_conf1,
        &phi_conf1,
        keff_conf1,
        pin_shells,
        1.0e-3,
        fast,
        &mut ComputeBackend::Cpu,
    )?;
    Ok(SpxOracleSnapshot {
        n_assemblies: map.assemblies.len(),
        n_pins: coupled.recon.pin_powers_w.len(),
        k_eff_conf1: keff_conf1,
        k_adj_conf1: adj_conf1.keff,
        adjoint_mismatch_pcm: (adj_conf1.keff - keff_conf1).abs() * 1.0e5,
        beta_eff_pcm: kin.beta_eff * 1.0e5,
        lambda_gen_s: kin.lambda_gen_s,
        sa_powers_w: coupled.sa_power_w,
        pin_powers_w: coupled.recon.pin_powers_w,
        pin_recon_cons_err: coupled.recon.max_conservation_rel_err,
        mesh_subdivision: subdivision_label(opts.subdivision),
        cells_per_hex: mesh.base_2d().cells_per_hex(),
        n_axial: mesh.nz(),
        n_cells: mesh.num_cells(),
        n_groups: ng,
        library_id: bundle.manifest().library_id.clone(),
        core_map_sha256,
    })
}

// - structures section                                                               - //

/// Converged 919-SA Superphénix Tier 1 baseline passed directly into M8a `SubchannelThModel`.
pub(crate) struct SpxSubchannelBaseState {
    pub(crate) bundle: NuclearDataBundle,
    pub(crate) map: CoreMap,
    pub(crate) dz_m: Vec<f64>,
    pub(crate) th_model: MultiChannelThModel,
    pub(crate) bc: CoreBoundaryInputs,
    pub(crate) p_nodes_w: Vec<f64>,
    pub(crate) sa_power_w: Vec<f64>,
    pub(crate) recon: PinReconResult,
    pub(crate) pk: PeakPinSummary,
    pub(crate) th: ThField,
}

// - functions section                                                                - //

/// Solves full 919-SA Superphénix `Conf1` coupled equilibrium for Tier 2a hot-assembly
/// 546-subchannel zooming (`subchannel-bench`), parameterized by precision and compute backend.
pub(crate) fn solve_spx_subchannel_base_state_with_config(
    nz: usize,
    pin_shells: (usize, usize),
    eigen_tol: &EigenTol,
    th_tol: f64,
    fast: bool,
    backend: &mut ComputeBackend,
) -> Result<SpxSubchannelBaseState, String> {
    let opts = SpxBenchOpts {
        nz_override: Some(nz.max(5)),
        fast,
        ..SpxBenchOpts::default()
    };
    let SpxSetup {
        bundle,
        map,
        subdivision,
        nz_segs,
        ..
    } = load_spx_bundle_and_map(&opts)?;
    let lut = resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let (mesh, _, regs_conf1) =
        build_spx_hex_z_mesh(&map, subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("m8a pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: eigen_tol,
        cmfd: Some(CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        }),
    };
    let n_nodes = map.assemblies.len() * mesh.nz();
    let t_eff_iso = vec![900.0_f64; n_nodes];
    let t_na_iso = vec![720.0_f64; n_nodes];
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("m8a na density: {e:?}"))?;
    let rho_na_iso = vec![rho_na_nom; n_nodes];
    let (op_conf1, phi_conf1, keff_conf1) = solve_spx_eig_state(
        &ctx,
        &regs_conf1,
        &t_eff_iso,
        &t_na_iso,
        &rho_na_iso,
        None,
        backend,
    )?;
    let coupled = run_spx_coupled_th_full(
        &ctx,
        &map,
        &regs_conf1,
        CoupledStart::Cold {
            op: &op_conf1,
            phi: &phi_conf1,
            k: keff_conf1,
        },
        pin_shells,
        th_tol,
        fast,
        ClosureScales::NOMINAL,
        backend,
    )?;
    Ok(SpxSubchannelBaseState {
        bundle,
        map,
        dz_m: coupled.dz_m,
        th_model: coupled.th_model,
        bc: coupled.bc,
        p_nodes_w: coupled.p_nodes_w,
        sa_power_w: coupled.out.sa_power_w,
        recon: coupled.out.recon,
        pk: coupled.out.pk,
        th: coupled.out.th,
    })
}

// - structures section                                                               - //

/// Deterministic `Conf1` operator + `117,493`-pin form-factor bundle consumed by M8b `--features cuda`
/// verification (`cuda-verify-oracle` and `gpu-kernels-bench`).
#[cfg(feature = "cuda")]
pub(crate) struct SpxCudaConf1Setup {
    pub(crate) map: CoreMap,
    pub(crate) mesh: HexZMesh,
    pub(crate) xs: MacroXsField,
    pub(crate) op: MultiGroupOperator,
    pub(crate) sa_pin_offsets: Vec<u32>,
    pub(crate) pin_form_factors: Vec<f64>,
    pub(crate) n_groups: usize,
    pub(crate) n_cells: usize,
    pub(crate) library_id: String,
}

// - functions section                                                                - //

/// Parses a CLI hex subdivision string (`hex1`, `tri1`/`tri(1)`, `tri2`/`tri(2)`).
#[cfg(feature = "cuda")]
pub(crate) fn parse_spx_subdivision(label: &str) -> Result<HexSubdivision, String> {
    match label.trim().to_ascii_lowercase().as_str() {
        "hex1" => Ok(HexSubdivision::Hex1),
        "tri1" | "tri(1)" => Ok(HexSubdivision::Tri(1)),
        "tri2" | "tri(2)" => Ok(HexSubdivision::Tri(2)),
        other => Err(format!(
            "unsupported SPX subdivision '{other}' (expected hex1 | tri1 | tri(1) | tri2 | tri(2))"
        )),
    }
}

/// Assembles the exact Superphénix `Conf1` isothermal (`900 K` fuel, `720 K` Na) `SP3` operator,
/// mesh, packed XS, and `117,493`-pin form-factor table for arbitrary `nz` and `precond`.
#[cfg(feature = "cuda")]
pub(crate) fn build_spx_conf1_op_with_nz(
    subdivision_label: &str,
    nz: usize,
    precond: PrecondKind,
    bundle_dir: Option<&Path>,
) -> Result<SpxCudaConf1Setup, String> {
    let opts = SpxBenchOpts {
        bundle_dir: bundle_dir.map(Path::to_path_buf),
        subdivision: parse_spx_subdivision(subdivision_label)?,
        nz_override: Some(nz.clamp(5, AXIAL_MAX_LAYERS)),
        fast: false,
        precision: None,
        sector_120: false,
        preset: None,
    };
    let SpxSetup {
        bundle,
        map,
        subdivision,
        nz_segs,
        ..
    } = load_spx_bundle_and_map(&opts)?;
    let lut = resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;
    let (mesh, _, regs_conf1) =
        build_spx_hex_z_mesh(&map, subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let pattern = MeshSparsityPattern::build(&mesh)
        .map_err(|e| format!("cuda spx pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond,
            ..EigenConfig::default()
        },
    );
    let tol = EigenTol::verification();
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd: None,
    };
    let n_nodes = map.assemblies.len() * mesh.nz();
    let t_eff_iso = vec![900.0_f64; n_nodes];
    let t_na_iso = vec![720.0_f64; n_nodes];
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("cuda spx na density: {e:?}"))?;
    let rho_na_iso = vec![rho_na_nom; n_nodes];
    let xs = pack_spx_macro_xs(&ctx, &regs_conf1, &t_eff_iso, &t_na_iso, &rho_na_iso)?;
    let op = MultiGroupOperator::assemble_with_pattern(
        neut.mode, &mesh, &xs, precond, &pattern,
    )
    .map_err(|e| format!("cuda spx assemble: {e:?}"))?;

    let unit_sa_powers: Vec<f64> = map
        .assemblies
        .iter()
        .map(|sa| match sa.zone {
            AssemblyZone::InnerCoreMox
            | AssemblyZone::OuterCoreMox
            | AssemblyZone::RadialBlanket => usize_to_f64(sa.n_pins),
            _ => 0.0,
        })
        .collect();
    let recon = reconstruct_core_pin_powers(&map, &unit_sa_powers, None, &bundle)
        .map_err(|e| format!("cuda spx pin form factors: {e:?}"))?;

    Ok(SpxCudaConf1Setup {
        library_id: bundle.manifest().library_id.clone(),
        n_groups: ng,
        n_cells: mesh.num_cells(),
        map,
        mesh,
        xs,
        op,
        sa_pin_offsets: recon.sa_pin_offsets,
        pin_form_factors: recon.pin_powers_w,
    })
}

/// Assembles the exact Superphénix `Conf1` operator matching `solve_spx_oracle_snapshot` (`BlockJacobi`
/// avoids wasted CPU `IC(0)` factorization prior to GPU upload).
#[cfg(feature = "cuda")]
pub(crate) fn build_spx_oracle_conf1_op(
    subdivision_label: &str,
    fast: bool,
    bundle_dir: Option<&Path>,
) -> Result<SpxCudaConf1Setup, String> {
    let nz = if fast { 8 } else { 18 };
    build_spx_conf1_op_with_nz(
        subdivision_label,
        nz,
        PrecondKind::BlockJacobi,
        bundle_dir,
    )
}

/// Returns the default Superphénix [`EigenTol`] (`fast` vs production verification tolerances).
pub(crate) fn spx_solve_tol(fast: bool) -> EigenTol {
    if fast {
        EigenTol {
            k_tol: 1.0e-8,
            flux_tol: 1.0e-7,
            fiss_tol: 1.0e-8,
            inner_floor: 1.0e-9,
        }
    } else {
        EigenTol {
            k_tol: 1.0e-10,
            flux_tol: 1.0e-9,
            fiss_tol: 1.0e-10,
            inner_floor: 1.0e-11,
        }
    }
}

/// Discrete adjoint of `op` seeded with the forward eigenvector (`M^T`, `F^T` share its
/// eigenvalue) and the kinetics parameters; returns `(|k_adj - k_fwd|` in pcm`, kinetics)`.
fn solve_spx_adjoint_kinetics(
    ctx: &SpxSolveCtx<'_>,
    xs: &MacroXsField,
    op: &MultiGroupOperator,
    phi_fwd: &FluxVec,
    keff: f64,
    backend: &mut ComputeBackend,
) -> Result<(f64, KineticsParams), String> {
    let guess = Some((phi_fwd, keff));
    let (adj_keff, adj_flux) = if let Some(cfg) = ctx.cmfd {
        let sol = backend
            .solve_adjoint_cmfd(
                ctx.mesh,
                xs,
                op,
                &ctx.neut.config,
                &cfg,
                ctx.tol,
                Some(keff),
                guess,
            )?
            .solution;
        (sol.keff, sol.flux)
    } else {
        let (k, f, _) = backend.solve_adjoint_op(op, ctx.neut, Some(keff), ctx.tol)?;
        (k, f)
    };
    let kin = compute_kinetics_params(op, phi_fwd, &adj_flux)
        .map_err(|e| format!("spx kinetics: {e:?}"))?;
    Ok(((adj_keff - keff).abs() * 1.0e5, kin))
}

/// Runs Milestone 7a **Superphénix Start-Up Part I** using explicit `opts` and `backend`.
///
/// # Errors
/// Returns `Err(String)` if bundle loading, core geometry, neutronics/TH coupling, or I/O fails.
pub(crate) fn run_spx_bench_with_backend(
    out_dir: &Path,
    opts: &SpxBenchOpts,
    backend: &mut ComputeBackend,
) -> Result<(SpxStartupResult, NuclearDataBundle), String> {
    let t_start = Instant::now();
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir spx out: {e}"))?;
    let SpxSetup {
        bundle,
        map,
        subdivision,
        nz_segs,
        core_map_source,
        core_map_sha256,
    } = load_spx_bundle_and_map(opts)?;
    let lut = resolve_spx_region_indices(&bundle)?;
    let ng = bundle.manifest().num_groups;

    let (mesh, ax_kinds, regs_conf1) =
        build_spx_hex_z_mesh(&map, subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
    let regs_conf2 = spx_regions_3d(&map, &mesh, &ax_kinds, lut, (0.40, 0.40, 0.0))?;
    let pattern =
        MeshSparsityPattern::build(&mesh).map_err(|e| format!("spx pattern: {e:?}"))?;
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_kind(),
            ..EigenConfig::default()
        },
    );
    let tol = opts
        .precision
        .as_ref()
        .map_or_else(|| spx_solve_tol(opts.fast), |p| p.eigen_tol);
    let ctx = SpxSolveCtx {
        bundle: &bundle,
        lut,
        mesh: &mesh,
        pattern: &pattern,
        neut: &neut,
        tol: &tol,
        cmfd: Some(CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        }),
    };

    let stage_cfg = SpxStageInputs {
        map: &map,
        subdivision,
        nz_segs,
        ax_kinds: &ax_kinds,
        regs_conf1: &regs_conf1,
        regs_conf2: &regs_conf2,
        ng,
        opts,
        core_map_source: &core_map_source,
        core_map_sha256: &core_map_sha256,
        t_start,
    };
    let stages = execute_spx_bench_stages(&ctx, &stage_cfg, backend)?;
    let skip_vtk = opts.precision.as_ref().is_some_and(|p| p.skip_vtk);
    let solve_dur = Duration::from_secs_f64(stages.res.wall_time_s);
    export_spx_all_artifacts(
        out_dir, &map, &mesh, &stages, solve_dur, skip_vtk, backend,
    )?;
    Ok((stages.res, bundle))
}

// - structures section                                                               - //

/// Geometry, region maps, and provenance metadata shared by [`execute_spx_bench_stages`].
struct SpxStageInputs<'a> {
    map: &'a CoreMap,
    subdivision: HexSubdivision,
    nz_segs: SpxNzSegs,
    ax_kinds: &'a [AxialZoneKind],
    regs_conf1: &'a [usize],
    regs_conf2: &'a [usize],
    ng: usize,
    opts: &'a SpxBenchOpts,
    core_map_source: &'a str,
    core_map_sha256: &'a str,
    t_start: Instant,
}

/// Combined outputs returned by [`execute_spx_bench_stages`] for artifact export.
struct SpxStagesOutput {
    res: SpxStartupResult,
    csd_pts: Vec<(f64, f64, f64)>,
    op_conf1: MultiGroupOperator,
    phi_conf1: FluxVec,
    coupled: SpxCoupledOut,
}

// - functions section                                                                - //

/// Prints stage progress along with reset host-phase timings and GPU `CMFD` counters.
fn log_spx_stage(msg: &str, t_start: Instant) {
    println!(
        "[spx_bench] {msg} elapsed={:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    let (secs, states) = take_spx_phases();
    if states > 0 || secs[3] > 0.0 {
        let phases: Vec<String> = SPX_PHASES
            .iter()
            .zip(secs)
            .map(|(name, t)| format!("{name} {t:.2}s"))
            .collect();
        println!("[spx_bench]   {states} eigen states: {}", phases.join(" "));
    }
    let g = crate::backend::take_gpu_eigen_stats();
    if g.solves > 0 {
        println!(
            "[spx_bench]   gpu: {} CMFD solves ({} resident), {} cycles, {} sweeps, {} coarse breakdowns, {} device Wielandt fallbacks | setup {:.2}s restrict {:.2}s sweeps {:.2}s coarse {:.2}s fallback {:.2}s other {:.2}s",
            g.solves,
            g.resident,
            g.cycles,
            g.sweeps,
            g.coarse_failed,
            g.fallbacks,
            g.setup_s,
            g.restrict_s,
            g.sweep_s,
            g.coarse_s,
            g.fallback_s,
            g.other_s()
        );
    }
    let _ = std::io::stdout().flush();
}

/// Executes all `M7a` Superphénix benchmark stages (Conf-1, Conf-2+adjoint, Doppler/void, S-curve,
/// coupled `HFP` `TH`, and `120°` sector parity) and packages [`SpxStagesOutput`].
fn execute_spx_bench_stages(
    ctx: &SpxSolveCtx<'_>,
    inp: &SpxStageInputs<'_>,
    backend: &mut ComputeBackend,
) -> Result<SpxStagesOutput, String> {
    let map = inp.map;
    let t_start = inp.t_start;
    let n_nodes = map.assemblies.len() * ctx.mesh.nz();
    let t_eff_iso = vec![900.0_f64; n_nodes];
    let t_na_iso = vec![720.0_f64; n_nodes];
    let rho_na_nom = SodiumFinkLeibowitz
        .density(Kelvin::new(720.0), Pascal::new(2.0e5))
        .map_err(|e| format!("na density: {e:?}"))?;
    let rho_na_iso = vec![rho_na_nom; n_nodes];
    let _ = take_spx_phases();
    let _ = crate::backend::take_gpu_eigen_stats();

    let (op_conf1, phi_conf1, keff_conf1) = solve_spx_eig_state(
        ctx,
        inp.regs_conf1,
        &t_eff_iso,
        &t_na_iso,
        &rho_na_iso,
        None,
        backend,
    )?;
    log_spx_stage(&format!("Conf1 OK k={keff_conf1:.7}"), t_start);
    let (op_conf2, phi_conf2_eig, keff_conf2, xs_conf2) = solve_spx_eig_state_xs(
        ctx,
        inp.regs_conf2,
        (&t_eff_iso, &t_na_iso, &rho_na_iso),
        Some((&phi_conf1, keff_conf1)),
        backend,
    )?;
    let (adjoint_mismatch_pcm, kin) = solve_spx_adjoint_kinetics(
        ctx,
        &xs_conf2,
        &op_conf2,
        &phi_conf2_eig,
        keff_conf2,
        backend,
    )?;
    drop(xs_conf2);
    log_spx_stage(
        &format!("Conf2+Adjoint OK k={keff_conf2:.7} adj_pcm={adjoint_mismatch_pcm:.2e}"),
        t_start,
    );

    let iso = SpxIsoRef {
        map,
        ax_kinds: inp.ax_kinds,
        t_na_iso: &t_na_iso,
        rho_na_iso: &rho_na_iso,
        phi_conf1: &phi_conf1,
        keff_conf1,
    };
    let coeffs = eval_spx_reactivity_coeffs(ctx, &iso, inp.regs_conf1, backend)?;
    let n_scurve = inp
        .opts
        .precision
        .as_ref()
        .map_or(if inp.opts.fast { 3 } else { 11 }, |p| p.spx_scurve_pts);
    let csd_pts = eval_spx_csd_scurve(ctx, &iso, n_scurve, backend)?;
    log_spx_stage(
        &format!("S-curve ({n_scurve} pts) + Doppler/void OK"),
        t_start,
    );
    let (pin_shells, th_tol) = match &inp.opts.precision {
        Some(p) => (p.spx_pin_shells, p.th_tol),
        None if inp.opts.fast => ((10, 3), 0.2),
        None => ((24, 8), 1.0e-3),
    };
    let coupled = run_spx_coupled_th(
        ctx,
        map,
        inp.regs_conf1,
        &op_conf1,
        &phi_conf1,
        keff_conf1,
        pin_shells,
        th_tol,
        inp.opts.fast,
        backend,
    )?;
    if !coupled.k_hot.is_finite() || coupled.k_hot <= 0.0 {
        return Err("invalid coupled HFP k_eff".to_string());
    }
    log_spx_stage(
        &format!("Coupled HFP TH OK k_hot={:.7}", coupled.k_hot),
        t_start,
    );
    let sector120_mismatch_pcm = eval_sector120_parity_pcm(
        ctx,
        map,
        (inp.subdivision, inp.nz_segs, inp.ng),
        (rho_na_nom, keff_conf1),
        backend,
    )?;
    log_spx_stage(
        &format!("Sector120 parity OK dk_pcm={sector120_mismatch_pcm:.2e}"),
        t_start,
    );
    let diag = SpxDiagSummary {
        keff_conf1,
        keff_conf2,
        adjoint_mismatch_pcm,
        sector120_mismatch_pcm,
        kin: &kin,
        coeffs,
        csd_total_worth_pcm: csd_pts.last().map_or(0.0, |p| p.2),
        solve_dur: t_start.elapsed(),
    };
    let desc = SpxRunDescriptors::new(
        inp.subdivision,
        ctx.mesh,
        inp.ng,
        inp.core_map_source.to_owned(),
        inp.core_map_sha256.to_owned(),
    );
    let res = assemble_spx_startup_result(map, ctx.mesh, &diag, &coupled, desc);
    Ok(SpxStagesOutput {
        res,
        csd_pts,
        op_conf1,
        phi_conf1,
        coupled,
    })
}

/// Exports all `spx-bench` SVG plots, CSV summaries, optional `VTU`/`PVD` snapshots, and telemetry.
fn export_spx_all_artifacts(
    out_dir: &Path,
    map: &CoreMap,
    mesh: &HexZMesh,
    stages: &SpxStagesOutput,
    solve_dur: Duration,
    skip_vtk: bool,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    export_spx_svgs(
        out_dir,
        map,
        mesh,
        &stages.coupled.sa_power_w,
        &stages.coupled.recon,
        &stages.coupled.th,
        &stages.csd_pts,
    )?;
    export_spx_vtk_and_csvs(out_dir, map, mesh, stages, solve_dur, skip_vtk, backend)
}

/// # Errors
/// Returns `Err(String)` if bundle loading, core geometry, neutronics/TH coupling, or I/O fails.
pub fn run_spx_bench(
    out_dir: &Path,
    opts: &SpxBenchOpts,
) -> Result<(SpxStartupResult, NuclearDataBundle), String> {
    run_spx_bench_with_backend(out_dir, opts, &mut ComputeBackend::Cpu)
}

// - structures section                                                               - //

/// Outputs of one M8c steady-state BEPU replica (the coupled hot-full-power state).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SpxBepuOut {
    pub(crate) k_hot: f64,
    pub(crate) t_fuel_peak_k: f64,
    pub(crate) t_clad_inner_peak_k: f64,
    pub(crate) t_na_out_max_k: f64,
    pub(crate) min_boil_margin_k: f64,
    pub(crate) peak_pin_w: f64,
    /// Fuel solidus minus the peak fuel temperature `[K]` (negative: the hot pin melts).
    pub(crate) melt_margin_k: f64,
}

/// The shared state of the M8c steady-state BEPU replicas: the spx-bench core of the tier
/// (mesh, pattern, map, solver settings, nominal bundle) and the nominal isothermal `Conf1`
/// solution every replica starts from. A replica is the M7a coupled hot-full-power state
/// (Anderson–Picard between the `SP3` core and the Tier-1 TH, then the pin reconstruction and the
/// paired peak pins) with its own perturbed bundle and closure multipliers.
pub(crate) struct SpxBepuSetup {
    pub(crate) bundle: NuclearDataBundle,
    map: CoreMap,
    mesh: HexZMesh,
    pattern: MeshSparsityPattern,
    lut: SpxRegionIndices,
    regs_conf1: Vec<usize>,
    neut: FvmNeutronicsSolver,
    /// Eigen tolerances of the replicas (statistics grade: `k` 1e-9, flux 1e-8; the outputs
    /// spread by percents), looser than the nominal state's.
    replica_tol: EigenTol,
    cmfd: CmfdConfig,
    pin_shells: (usize, usize),
    th_tol: f64,
    /// The nominal coupled state every replica starts from: TH field, flux and `k`.
    hot: (ThField, FluxVec, f64),
    /// Outputs of the nominal coupled state.
    pub(crate) nominal: SpxBepuOut,
    /// `subdivision x layers` and group count of the core.
    pub(crate) label: String,
}

impl SpxBepuSetup {
    // constructors

    /// Builds the core of `prec` with the bundle of `bundle_dir` (the builtin two-group
    /// Superphénix bundle when `None`) and solves the nominal isothermal `Conf1` state.
    ///
    /// Above the `standard` tier the replicas keep the `standard` mesh and pin shells (with the
    /// tier's tolerances): the ensemble propagates uncertainties, the deterministic M7a runs
    /// carry the mesh convergence, and 59 replicas on the `extreme` mesh would take some 20
    /// minutes until the coupled replicas are batched.
    ///
    /// # Errors
    /// Returns an error if the bundle, the map, the mesh or the nominal solve fails.
    pub(crate) fn new(
        prec: &SimPrecision,
        bundle_dir: Option<&Path>,
        backend: &mut ComputeBackend,
    ) -> Result<Self, String> {
        let mut mesh_prec = prec.clone();
        if !matches!(prec.tier, PrecisionTier::Fast | PrecisionTier::Standard) {
            let std = SimPrecision::standard();
            mesh_prec.spx_subdiv = std.spx_subdiv;
            mesh_prec.spx_nz = std.spx_nz;
            mesh_prec.spx_pin_shells = std.spx_pin_shells;
        }
        let prec = &mesh_prec;
        let mut opts = SpxBenchOpts::from_precision(prec.clone());
        opts.bundle_dir = bundle_dir.map(Path::to_path_buf);
        let SpxSetup {
            bundle,
            map,
            subdivision,
            nz_segs,
            ..
        } = load_spx_bundle_and_map(&opts)?;
        let lut = resolve_spx_region_indices(&bundle)?;
        let ng = bundle.manifest().num_groups;
        let (mesh, _, regs_conf1) =
            build_spx_hex_z_mesh(&map, subdivision, nz_segs, ng, lut, (0.0, 0.0, 0.0))?;
        let pattern = MeshSparsityPattern::build(&mesh)
            .map_err(|e| format!("spx pattern: {e:?}"))?;
        let neut = FvmNeutronicsSolver::new(
            TransportMode::TransportSp3,
            EigenConfig {
                precond: backend.precond_kind(),
                ..EigenConfig::default()
            },
        );
        let cmfd = CmfdConfig {
            spatial_block: mesh.base_2d().cells_per_hex(),
            ..CmfdConfig::default()
        };
        let n_nodes = map.assemblies.len() * mesh.nz();
        let rho_na_nom = SodiumFinkLeibowitz
            .density(Kelvin::new(720.0), Pascal::new(2.0e5))
            .map_err(|e| format!("na density: {e:?}"))?;
        // The isothermal state seeds the nominal coupled solve only.
        let iso = (
            vec![900.0_f64; n_nodes],
            vec![720.0_f64; n_nodes],
            vec![rho_na_nom; n_nodes],
        );
        let label = format!(
            "{}x{}L {}G",
            crate::precision::subdiv_label(subdivision),
            mesh.nz(),
            ng
        );
        let regs_conf1_for_ctx = regs_conf1.clone();
        let (hot, nominal) = {
            let ctx = SpxSolveCtx {
                bundle: &bundle,
                lut,
                mesh: &mesh,
                pattern: &pattern,
                neut: &neut,
                tol: &prec.eigen_tol,
                cmfd: Some(cmfd),
            };
            let (op1, phi1, k1) = solve_spx_eig_state(
                &ctx,
                &regs_conf1_for_ctx,
                &iso.0,
                &iso.1,
                &iso.2,
                None,
                backend,
            )?;
            let coupled = run_spx_coupled_th_full(
                &ctx,
                &map,
                &regs_conf1_for_ctx,
                CoupledStart::Cold {
                    op: &op1,
                    phi: &phi1,
                    k: k1,
                },
                prec.spx_pin_shells,
                prec.th_tol,
                matches!(prec.tier, PrecisionTier::Fast),
                ClosureScales::NOMINAL,
                backend,
            )?;
            let nominal = bepu_out(&coupled.out)?;
            ((coupled.out.th, coupled.eig.0, coupled.eig.1), nominal)
        };
        Ok(Self {
            bundle,
            map,
            mesh,
            pattern,
            lut,
            regs_conf1,
            neut,
            replica_tol: EigenTol {
                k_tol: prec.eigen_tol.k_tol.max(1.0e-9),
                flux_tol: prec.eigen_tol.flux_tol.max(1.0e-8),
                fiss_tol: prec.eigen_tol.fiss_tol.max(1.0e-8),
                inner_floor: prec.eigen_tol.inner_floor.max(1.0e-10),
            },
            cmfd,
            pin_shells: prec.spx_pin_shells,
            th_tol: prec.th_tol,
            hot,
            nominal,
            label,
        })
    }

    // functions

    fn ctx<'a>(&'a self, bundle: &'a NuclearDataBundle) -> SpxSolveCtx<'a> {
        SpxSolveCtx {
            bundle,
            lut: self.lut,
            mesh: &self.mesh,
            pattern: &self.pattern,
            neut: &self.neut,
            tol: &self.replica_tol,
            cmfd: Some(self.cmfd),
        }
    }

    /// Number of mesh cells.
    #[must_use]
    pub(crate) fn n_cells(&self) -> usize {
        self.mesh.num_cells()
    }

    /// Core-volume-integrated nominal scalar flux spectrum `Phi_g` (`g = 0..G`).
    #[must_use]
    pub(crate) fn core_group_flux(&self) -> Vec<f64> {
        let ng = self.bundle.manifest().num_groups;
        let n_cells = self.mesh.num_cells();
        let vols = self.mesh.cell_volumes();
        let flux = &self.hot.1.0;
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

    /// One replica: the coupled hot-full-power state with the nuclide data of `bundle` (a
    /// perturbed copy of [`Self::bundle`]) and the closure multipliers `closures`.
    ///
    /// # Errors
    /// Returns an error if a solve fails.
    pub(crate) fn solve_replica(
        &self,
        bundle: &NuclearDataBundle,
        closures: ClosureScales,
        backend: &mut ComputeBackend,
    ) -> Result<SpxBepuOut, String> {
        let ctx = self.ctx(bundle);
        let (th, phi, k) = &self.hot;
        let t0 = Instant::now();
        let _ = take_spx_phases();
        let coupled = run_spx_coupled_th_full(
            &ctx,
            &self.map,
            &self.regs_conf1,
            CoupledStart::Warm { th, phi, k: *k },
            self.pin_shells,
            self.th_tol,
            // Statistics-grade coupling: k 1e-6, power 1e-4, 0.2 K fuel and 0.1 K sodium.
            true,
            closures,
            backend,
        )?
        .out;
        let (secs, states) = take_spx_phases();
        let total = t0.elapsed().as_secs_f64();
        println!(
            "[m8c_bench]   replica phases: {states} eigen states, xs {:.2}s assembly {:.2}s eigensolve {:.2}s TH {:.2}s, rest (pins, peak pins) {:.2}s of {total:.2}s",
            secs[0],
            secs[1],
            secs[2],
            secs[3],
            total - secs.iter().sum::<f64>()
        );
        bepu_out(&coupled)
    }
}

// - functions section                                                                - //

/// The BEPU outputs of a coupled state.
pub(crate) fn bepu_out(coupled: &SpxCoupledOut) -> Result<SpxBepuOut, String> {
    let min_boil_margin_k = coupled
        .th
        .boiling_margin
        .iter()
        .map(|v| v.get())
        .fold(f64::INFINITY, f64::min);
    let peak_pin_w = coupled
        .recon
        .pin_powers_w
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let solidus = atome_th::MoxFuelSpec::superphenix_ic()
        .solidus_temp()
        .map_err(|e| format!("MOX solidus: {e:?}"))?
        .get();
    Ok(SpxBepuOut {
        melt_margin_k: solidus - coupled.pk.global_t_fuel_peak_k,
        k_hot: coupled.k_hot,
        t_fuel_peak_k: coupled.pk.global_t_fuel_peak_k,
        t_clad_inner_peak_k: coupled.pk.global_t_clad_inner_peak_k,
        t_na_out_max_k: coupled.t_na_out_max_k,
        min_boil_margin_k,
        peak_pin_w,
    })
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_branches_parse_and_weights() {
        let ids: Vec<String> = [
            "ic_mox",
            "oc_mox",
            "rad_blanket",
            "ic_mox@void",
            "ic_mox@600k",
            "ic_mox@2500k",
            "ic_mox@1500k",
            "rad_blanket@600k",
            "oc_mox@bogus",
        ]
        .iter()
        .map(ToString::to_string)
        .collect();
        let sets = spx_state_branches(&ids);
        assert_eq!(sets[0].void, Some(3));
        assert_eq!(
            sets[0].temps,
            vec![(600.0, 4), (900.0, 0), (1500.0, 6), (2500.0, 5)]
        );
        assert_eq!(sets[1], SpxBranchSet::default(), "unknown tags are ignored");
        assert_eq!(sets[2].temps, vec![(600.0, 7), (900.0, 2)]);
        assert!(sets[3].temps.is_empty() && sets[3].void.is_none());

        // Nominal state: the region's own data only.
        assert_eq!(spx_branch_terms(&sets[0], 0, 900.0, 0.0), vec![(1.0, 0)]);
        // Grid points select one branch.
        assert_eq!(spx_branch_terms(&sets[0], 0, 600.0, 0.0), vec![(1.0, 4)]);
        assert_eq!(spx_branch_terms(&sets[0], 0, 2500.0, 0.0), vec![(1.0, 5)]);
        // Clamped beyond the range.
        assert_eq!(spx_branch_terms(&sets[0], 0, 300.0, 0.0), vec![(1.0, 4)]);
        assert_eq!(spx_branch_terms(&sets[0], 0, 3000.0, 0.0), vec![(1.0, 5)]);
        // ln T interpolation between neighbours.
        let t = (900.0_f64 * 1500.0).sqrt();
        let terms = spx_branch_terms(&sets[0], 0, t, 0.0);
        assert_eq!(terms.len(), 2);
        assert!((terms[0].0 - 0.5).abs() < 1e-12 && terms[0].1 == 0);
        assert!((terms[1].0 - 0.5).abs() < 1e-12 && terms[1].1 == 6);
        // Full void at nominal temperature: the void branch only.
        assert_eq!(spx_branch_terms(&sets[0], 0, 900.0, 1.0), vec![(1.0, 3)]);
        // Partial void on a hot column: temperature blend plus the void delta.
        let terms = spx_branch_terms(&sets[0], 0, 2500.0, 0.25);
        let sum: f64 = terms.iter().map(|(c, _)| c).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(terms.contains(&(1.0, 5)) && terms.contains(&(0.25, 3)));
        assert!(terms.contains(&(-0.25, 0)));
        // A region without branches is untouched by any state.
        assert_eq!(spx_branch_terms(&sets[1], 1, 2500.0, 1.0), vec![(1.0, 1)]);
    }

    #[test]
    fn combine_cell_states_is_linear() {
        let cell = |v: f64| atome_data::MacroXsState {
            sig_t: vec![v, 2.0 * v],
            sig_tr: vec![v, v],
            sig_t2: vec![v, v],
            d0: vec![1.0 / (3.0 * v); 2],
            d2: vec![1.0 / v; 2],
            sig_a: vec![0.1 * v; 2],
            nu_sig_f: vec![0.2 * v; 2],
            kappa_prompt_sig_f: vec![0.3 * v; 2],
            kappa_decay_sig_f: vec![0.0; 2],
            chi: vec![1.0, 0.0],
            chi_p: vec![1.0, 0.0],
            chi_d: vec![1.0, 0.0],
            beta_i: vec![0.003],
            inv_vel: vec![v; 2],
            sig_s0: std::sync::Arc::new(CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 1, 3],
                indices: vec![0, 0, 1],
                values: vec![0.5 * v, 0.1 * v, 0.6 * v],
            }),
        };
        let mut dense = [0.0_f64; 4];
        let one = combine_cell_states(&[(1.0, cell(2.0))], 2, &mut dense)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(one.sig_t, cell(2.0).sig_t);
        let mix =
            combine_cell_states(&[(0.25, cell(2.0)), (0.75, cell(4.0))], 2, &mut dense)
                .unwrap_or_else(|e| panic!("{e}"));
        assert!((mix.sig_t[1] - 7.0).abs() < 1e-12);
        assert!((mix.d0[0] - 1.0 / (3.0 * 3.5)).abs() < 1e-12);
        assert!((mix.d2[0] - 1.0 / 3.5).abs() < 1e-12);
        let s = &mix.sig_s0;
        assert_eq!(
            (s.indptr.clone(), s.indices.clone()),
            (vec![0, 1, 3], vec![0, 0, 1])
        );
        assert!((s.values[0] - 1.75).abs() < 1e-12);
        assert!((s.values[1] - 0.35).abs() < 1e-12 && (s.values[2] - 2.1).abs() < 1e-12);
    }

    fn test_lut() -> SpxRegionIndices {
        SpxRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 8,
            steel_refl: 9,
            na_plenum: 10,
        }
    }

    #[test]
    fn spx_density_starter_zais_match_legacy_exact() {
        let lut = test_lut();
        let n_na = 0.022_f64;
        for reg in 0..=10 {
            let mut sum_fe = 0.0;
            for &z in &STARTER_SPX_ZAIS {
                let d_wrap = density_for_spx_region(reg, lut, z, n_na, 1.0);
                let d_in = density_for_spx_region_in_bundle(
                    reg,
                    lut,
                    z,
                    &STARTER_SPX_ZAIS,
                    n_na,
                    1.0,
                );
                assert!((d_wrap - d_in).abs() < 1.0e-15);
                if z == 260_560 {
                    sum_fe = d_in;
                }
            }
            assert!(
                (density_for_spx_region(reg, lut, 80_160, n_na, 1.0)).abs() < 1.0e-15
            );
            assert!(sum_fe > 0.0);
        }
    }

    #[test]
    fn spx_density_full_23_zais_conserves_elements_and_stoichiometry() {
        let full_zais: [u32; 23] = [
            922_350, 922_380, 942_380, 942_390, 942_400, 942_410, 942_420, 952_410,
            80_160, 110_230, 260_540, 260_560, 260_570, 240_520, 240_530, 280_580,
            280_600, 250_550, 420_950, 420_980, 50_100, 50_110, 60_000,
        ];
        let lut = test_lut();
        let n_na = 0.022_f64;
        // Elemental Fe/Cr/Ni conservation in IC MOX and DIMEP
        for reg in [lut.ic_mox, lut.dimep_dil] {
            let fe_starter = density_for_spx_region(reg, lut, 260_560, n_na, 1.0);
            let fe_full: f64 = [260_540, 260_560, 260_570]
                .into_iter()
                .map(|z| {
                    density_for_spx_region_in_bundle(reg, lut, z, &full_zais, n_na, 1.0)
                })
                .sum();
            assert!((fe_full - fe_starter).abs() < 1.0e-14);
            let cr_starter = density_for_spx_region(reg, lut, 240_520, n_na, 1.0);
            let cr_full: f64 = [240_520, 240_530]
                .into_iter()
                .map(|z| {
                    density_for_spx_region_in_bundle(reg, lut, z, &full_zais, n_na, 1.0)
                })
                .sum();
            assert!((cr_full - cr_starter).abs() < 1.0e-14);
            let ni_starter = density_for_spx_region(reg, lut, 280_580, n_na, 1.0);
            let ni_full: f64 = [280_580, 280_600]
                .into_iter()
                .map(|z| {
                    density_for_spx_region_in_bundle(reg, lut, z, &full_zais, n_na, 1.0)
                })
                .sum();
            assert!((ni_full - ni_starter).abs() < 1.0e-14);
        }
        // MOX O/M = 1.98 and RB O/M = 2.00
        let hm_ic: f64 = [
            922_350, 922_380, 942_380, 942_390, 942_400, 942_410, 942_420, 952_410,
        ]
        .into_iter()
        .map(|z| {
            density_for_spx_region_in_bundle(lut.ic_mox, lut, z, &full_zais, n_na, 1.0)
        })
        .sum();
        let o16_ic = density_for_spx_region_in_bundle(
            lut.ic_mox, lut, 80_160, &full_zais, n_na, 1.0,
        );
        assert!((o16_ic / hm_ic - 1.98).abs() < 1.0e-14);
        let hm_rb: f64 = [922_350, 922_380, 942_390, 942_400]
            .into_iter()
            .map(|z| {
                density_for_spx_region_in_bundle(
                    lut.rad_blanket,
                    lut,
                    z,
                    &full_zais,
                    n_na,
                    1.0,
                )
            })
            .sum();
        let o16_rb = density_for_spx_region_in_bundle(
            lut.rad_blanket,
            lut,
            80_160,
            &full_zais,
            n_na,
            1.0,
        );
        assert!((o16_rb / hm_rb - 2.00).abs() < 1.0e-14);
        // 90% enriched B10 -> B11 = b10 / 9
        let b10 = density_for_spx_region_in_bundle(
            lut.scp_abs,
            lut,
            50_100,
            &full_zais,
            n_na,
            1.0,
        );
        let b11 = density_for_spx_region_in_bundle(
            lut.scp_abs,
            lut,
            50_110,
            &full_zais,
            n_na,
            1.0,
        );
        assert!((b11 * 9.0 - b10).abs() < 1.0e-15);
    }

    #[test]
    fn spx_density_dimep_wins_when_neutron_guide_aliases_dimep() {
        let mut lut = test_lut();
        // 10-region JEFF-3.3 bundle fallback: `neutron_guide` aliases `dimep_dil`.
        lut.neutron_guide = lut.dimep_dil;
        let n_na = 0.022_f64;
        let na_dimep = density_for_spx_region_in_bundle(
            lut.dimep_dil,
            lut,
            110_230,
            &STARTER_SPX_ZAIS,
            n_na,
            1.0,
        );
        assert!(
            (na_dimep - 0.28 * n_na).abs() < 1.0e-15,
            "DIMEP Na must be 28% (got {})",
            na_dimep / n_na
        );
    }

    #[test]
    fn spx_mo95_density_does_not_inflate_when_mo98_absent() {
        let lut = test_lut();
        let with_mo98 = [420_950_u32, 420_980];
        let without_mo98 = [420_950_u32];
        let d_with = density_for_spx_region_in_bundle(
            lut.ic_mox, lut, 420_950, &with_mo98, 0.022, 1.0,
        );
        let d_without = density_for_spx_region_in_bundle(
            lut.ic_mox,
            lut,
            420_950,
            &without_mo98,
            0.022,
            1.0,
        );
        assert!((d_with - d_without).abs() < 1.0e-15);
    }
}
