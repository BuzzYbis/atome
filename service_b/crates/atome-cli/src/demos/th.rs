// SPDX-License-Identifier: MIT

//! Coupled 2D `RZ` `SP3` + multi-channel liquid-sodium thermal-hydraulics demo.

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayBranching, DecayHeatMetadata, EigenTol,
    EscapeXsMetadata, FissionYields, FluxVec, Kelvin, KgPerS, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, Pascal, TransmutationBranching,
    encode_strictly_ascending_f64_keys,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, EigenConfig, FvmNeutronicsSolver, MeshSparsityPattern,
    MultiGroupOperator, TransportMode, normalize_power,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, AxialExpansionMode, BundleGeometry,
    ChannelSpec, Clad316TiSpec, CoolantEos, CoupledSteadySolution, ExpansionStrains,
    GapModel, MoxFuelSpec, MultiChannelThModel, NusseltModel, PinGeometry, RadialMesh,
    SodiumFinkLeibowitz, StructuralLagState, ThModelConfig, ThSpatialMapper,
    ThermalExpansionParams, diluted_fuel_density, diluted_solid_density,
    homogenized_sodium_density, steady_energy_balance_rel_error,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_svg, write_multi_line_chart_svg,
};
use atome_viz::heatmap::{ColorMap, HeatmapSpec, write_rz_heatmap_svg};
use atome_viz::telemetry::{TelemetryRow, TelemetryWriter};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter};
use rayon::prelude::*;

use super::{DemoScale, uniform_edges, write_vtk_mesh};
use crate::backend::ComputeBackend;
use crate::precision::{PrecisionTier, SimPrecision};

// - structures section                                                               - //
#[derive(Clone, Copy)]
struct DemoThNucSpec {
    zai: u32,
    mass: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    nu: [f64; 2],
    s0_col0: [f64; 2],
    s0_col1: [f64; 2],
    kappa_f: f64,
    capt_grid: [f64; 4],
}

// - functions section                                                                - //
fn demo_th_rx_names() -> (Vec<String>, Vec<String>) {
    let rx_names = vec![
        "total".to_string(),
        "absorption".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "n2n".to_string(),
        "np".to_string(),
        "nalpha".to_string(),
        "nu_fission".to_string(),
        "dest".to_string(),
    ];
    let rx_ss_names = vec![
        "total".to_string(),
        "capture".to_string(),
        "fission".to_string(),
        "elastic".to_string(),
        "p1_transport".to_string(),
    ];
    (rx_names, rx_ss_names)
}

fn make_demo_th_flat_f(n_rx_ss: usize, capt_grid: [f64; 4]) -> Vec<f64> {
    let g = 2_usize;
    let mut out = Vec::with_capacity(n_rx_ss * 2 * 2 * g);
    for rx in 0..n_rx_ss {
        for t in 0..2 {
            for s in 0..2 {
                for grp in 0..g {
                    let val = if rx == 1 && grp == 1 {
                        capt_grid[t * 2 + s]
                    } else {
                        1.0
                    };
                    out.push(val);
                }
            }
        }
    }
    out
}

fn make_demo_th_nuclide(n_rx: usize, n_rx_ss: usize, spec: DemoThNucSpec) -> NuclideData {
    let g = 2_usize;
    let sig_a = [spec.sig_c[0] + spec.sig_f[0], spec.sig_c[1] + spec.sig_f[1]];
    let s0_diag = [spec.s0_col0[0], spec.s0_col1[1]];
    let sig_t = [
        sig_a[0] + spec.s0_col0[0] + spec.s0_col0[1],
        sig_a[1] + s0_diag[1],
    ];
    let mut sigma_inf = vec![0.0_f64; n_rx * g];
    for grp in 0..g {
        sigma_inf[grp] = sig_t[grp];
        sigma_inf[g + grp] = sig_a[grp];
        sigma_inf[2 * g + grp] = spec.sig_c[grp];
        sigma_inf[3 * g + grp] = spec.sig_f[grp];
        sigma_inf[7 * g + grp] = spec.nu[grp] * spec.sig_f[grp];
        sigma_inf[8 * g + grp] = sig_a[grp];
    }
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![s0_diag[0], spec.s0_col0[1], spec.s0_col1[1]],
    };
    let s1 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![0.15 * s0_diag[0], 0.10 * spec.s0_col1[1]],
    };
    NuclideData {
        zai: spec.zai,
        atomic_mass_amu: spec.mass,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: spec.kappa_f,
        kappa_decay_j: 0.0,
        kappa_capture_j: 0.0,
        sigma_inf,
        f_factors: make_demo_th_flat_f(n_rx_ss, spec.capt_grid),
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.75, 0.25],
        chi_delayed: vec![0.65, 0.35],
        nu_prompt: vec![0.9965 * spec.nu[0], 0.9965 * spec.nu[1]],
        nu_delayed: vec![0.0035 * spec.nu[0], 0.0035 * spec.nu[1]],
        decay_branching: DecayBranching {
            mode_id: vec![],
            target_zais: vec![],
            branching_ratios: vec![],
        },
        transmutation_branching: TransmutationBranching {
            rx_id: vec![],
            target_zais: vec![],
            isomeric_ratios: vec![],
        },
        fission_yields: FissionYields {
            incident_energies_ev: vec![],
            product_zais: vec![],
            indep_yields: vec![],
            cum_yields: vec![],
            sf_product_zais: vec![],
            sf_yields: vec![],
        },
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "synthetic TH demo bundle builder slightly exceeds 120 lines after 80-col wrapping"
)]
/// Builds the synthetic 2-group `M3` thermal-hydraulics `NuclearDataBundle` and ordered `ZAI` list.
pub(crate) fn demo_th_bundle() -> Result<(NuclearDataBundle, Vec<u32>), String> {
    let temps = vec![600.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("th bundle sqrt_t: {e:?}"))?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("th bundle ln_s0: {e:?}"))?;

    let (rx_names, rx_ss_names) = demo_th_rx_names();
    let n_rx = rx_names.len();
    let n_rx_ss = rx_ss_names.len();
    let make_nuc = |zai, mass, sig_c, sig_f, nu, s0_col0, s0_col1, kappa_f, capt_grid| {
        make_demo_th_nuclide(
            n_rx,
            n_rx_ss,
            DemoThNucSpec {
                zai,
                mass,
                sig_c,
                sig_f,
                nu,
                s0_col0,
                s0_col1,
                kappa_f,
                capt_grid,
            },
        )
    };

    let u238 = make_nuc(
        922_380,
        238.05,
        [0.05, 0.36],
        [0.42, 0.0],
        [2.75, 0.0],
        [4.8, 0.38],
        [0.0, 6.2],
        3.25e-11,
        [1.00, 1.02, 1.22, 1.18],
    );
    let pu239 = make_nuc(
        942_390,
        239.05,
        [0.04, 0.38],
        [1.92, 1.80],
        [3.12, 2.94],
        [4.4, 0.24],
        [0.0, 6.1],
        3.32e-11,
        [1.0, 1.0, 1.0, 1.0],
    );
    let na23 = make_nuc(
        110_230,
        22.99,
        [0.0005, 0.0018],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.4, 0.28],
        [0.0, 3.8],
        0.0,
        [1.0, 1.0, 1.0, 1.0],
    );
    let fe56 = make_nuc(
        260_560,
        55.93,
        [0.004, 0.012],
        [0.0, 0.0],
        [0.0, 0.0],
        [2.9, 0.22],
        [0.0, 4.3],
        0.0,
        [1.00, 1.01, 1.08, 1.06],
    );

    let zais = vec![922_380, 942_390, 110_230, 260_560];
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "DEMO-TH-M5".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "1".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: vec![1.0e7, 5.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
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
        region_ids: vec!["ic".to_string(), "oc".to_string(), "blanket".to_string()],
        rx_names,
        rx_ss_names,
        nuclide_zais: zais.clone(),
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        vec![2.0e-9, 1.5e-8, 2.0e-9, 1.5e-8, 2.0e-9, 1.5e-8],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6, 0.6, 0.9],
            dancoff: vec![0.3; 6],
            sigma_e_cm_inv: vec![1.2, 1.2, 1.2, 1.2, 0.8, 0.8],
        },
        DecayHeatMetadata {
            alpha_h: vec![1.0],
            lambda_h_s_inv: vec![0.01],
        },
        None,
        vec![u238, pu239, na23, fe56],
    )
    .map_err(|e| format!("demo_th_bundle: {e:?}"))?;
    Ok((bundle, zais))
}

/// Evaluates cell-wise Bondarenko-shielded macroscopic XS from per-cell densities `[at/b-cm]` and temperatures `[K]`.
pub(crate) fn pack_th_cell_macro_xs(
    provider: &BondarenkoXsProvider<'_>,
    mesh: &RzMesh,
    zais: &[u32],
    cell_dens: &[Vec<f64>],
    cell_temps: &[Vec<f64>],
) -> Result<MacroXsField, String> {
    let nc = mesh.num_cells();
    let g = 2_usize;
    let mut sig_t = Vec::with_capacity(nc * g);
    let mut sig_tr = Vec::with_capacity(nc * g);
    let mut sig_t2 = Vec::with_capacity(nc * g);
    let mut d0 = Vec::with_capacity(nc * g);
    let mut d2 = Vec::with_capacity(nc * g);
    let mut sig_a = Vec::with_capacity(nc * g);
    let mut nu_sig_f = Vec::with_capacity(nc * g);
    let mut kappa_prompt_sig_f = Vec::with_capacity(nc * g);
    let mut kappa_decay_sig_f = Vec::with_capacity(nc * g);
    let mut chi = Vec::with_capacity(nc * g);
    let mut chi_p = Vec::with_capacity(nc * g);
    let mut chi_d = Vec::with_capacity(nc * g);
    let mut beta_i = Vec::with_capacity(nc);
    let mut inv_vel = Vec::with_capacity(nc * g);
    let mut sig_s0_cells = Vec::with_capacity(nc);

    let cell_xs = (0..nc)
        .into_par_iter()
        .map(|c| {
            let reg = mesh.cell_regions()[c];
            provider
                .evaluate_cell_macro_xs(reg, zais, &cell_dens[c], &cell_temps[c], None)
                .map_err(|e| format!("evaluate_cell_macro_xs cell {c}: {e:?}"))
        })
        .collect::<Result<Vec<_>, String>>()?;

    for cx in cell_xs {
        sig_t.extend_from_slice(&cx.sig_t);
        sig_tr.extend_from_slice(&cx.sig_tr);
        sig_t2.extend_from_slice(&cx.sig_t2);
        d0.extend_from_slice(&cx.d0);
        d2.extend_from_slice(&cx.d2);
        sig_a.extend_from_slice(&cx.sig_a);
        nu_sig_f.extend_from_slice(&cx.nu_sig_f);
        kappa_prompt_sig_f.extend_from_slice(&cx.kappa_prompt_sig_f);
        kappa_decay_sig_f.extend_from_slice(&cx.kappa_decay_sig_f);
        chi.extend_from_slice(&cx.chi);
        chi_p.extend_from_slice(&cx.chi_p);
        chi_d.extend_from_slice(&cx.chi_d);
        beta_i.extend_from_slice(&cx.beta_i);
        inv_vel.extend_from_slice(&cx.inv_vel);
        sig_s0_cells.push(cx.sig_s0_cells[0].clone());
    }

    Ok(MacroXsField {
        n_cells: nc,
        n_groups: g,
        delayed_groups: 1,
        sig_t,
        sig_tr,
        sig_t2,
        d0,
        d2,
        sig_a,
        nu_sig_f,
        kappa_prompt_sig_f,
        kappa_decay_sig_f,
        chi,
        chi_p,
        chi_d,
        beta_i,
        inv_vel,
        sig_s0_cells,
    })
}

// - types section                                                                    - //
/// Per-cell nuclide number-density and temperature tables `(dens_at_b_cm, temps_k)`.
type CellStateVecs = (Vec<Vec<f64>>, Vec<Vec<f64>>);
/// Iteration snapshot `(k_eff, t_fuel_max_k, t_clad_max_k, t_na_out_k, rel_err)`.
type IterSnap = (f64, f64, f64, f64, f64);

// - structures section                                                               - //
/// Shared mesh, EOS, XS, `TH`, mapper, expansion, and solver context for Anderson-Picard `TH` coupling.
struct ThCouplerCtx<'a, 'b> {
    base_mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    regions: &'a [usize],
    eos: &'a SodiumFinkLeibowitz,
    provider: &'a BondarenkoXsProvider<'a>,
    zais: &'a [u32],
    th_model: &'a MultiChannelThModel,
    mapper: &'a ThSpatialMapper,
    exp_params: &'a ThermalExpansionParams,
    bc: &'a CoreBoundaryInputs,
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
    th_tol: f64,
    t_in_k: f64,
    p_out: Pascal,
    f_na_cold: f64,
    p_th_w: f64,
    n_r: usize,
    n_z: usize,
    backend: &'a RefCell<&'b mut ComputeBackend>,
}

/// Decomposed reactivity feedback components `[pcm]` relative to the cold reference state.
#[derive(Clone, Copy)]
struct ThFeedbackDecomp {
    doppler: f64,
    sodium: f64,
    sodium_ic: f64,
    expansion: f64,
}

/// Summary metrics returned by the steady-state coupled `TH` demo.
struct ThRunSummary {
    k_cold: f64,
    k_hot: f64,
    aa_iters: usize,
    picard_iters: usize,
    energy_bal_rel: f64,
    strains: ExpansionStrains,
    feedbacks: ThFeedbackDecomp,
    solve_dur: Duration,
}

/// Radial ring counts, axial planes, and pin-shell counts defining a `TH` demo discretization.
#[derive(Clone, Copy)]
pub(crate) struct ThScaleSpec {
    pub(crate) n_ic: usize,
    pub(crate) n_oc: usize,
    pub(crate) n_rb: usize,
    pub(crate) n_z: usize,
    pub(crate) n_fuel_shells: usize,
    pub(crate) n_clad_shells: usize,
    pub(crate) show_cell_edges: bool,
}

// - functions section                                                                - //
/// Extracts `ThScaleSpec` directly from a `SimPrecision` tier configuration.
fn th_scale_spec_from_prec(prec: &SimPrecision) -> ThScaleSpec {
    ThScaleSpec {
        n_ic: prec.th_rings.0,
        n_oc: prec.th_rings.1,
        n_rb: prec.th_rings.2,
        n_z: prec.th_nz,
        n_fuel_shells: prec.th_pin_shells.0,
        n_clad_shells: prec.th_pin_shells.1,
        show_cell_edges: prec.tier == PrecisionTier::Fast,
    }
}

#[allow(
    dead_code,
    reason = "retained for unit tests verifying Standard/Fast specs"
)]
pub(crate) fn th_demo_scale_spec(scale: DemoScale) -> ThScaleSpec {
    match scale {
        DemoScale::Fast => th_scale_spec_from_prec(&SimPrecision::fast()),
        DemoScale::Fine => th_scale_spec_from_prec(&SimPrecision::standard()),
    }
}

/// 3-zone graded radial blanket inlet orifice loss coefficients (`K_orif`)
/// matching Superphenix's inner-to-outer blanket flow grading
/// (`9.2 -> 7.1 -> 2.9 kg/s/SA`, Garcia-Cervantes Table 8.1), smoothly generalized for `n_rb >= 3`.
pub(crate) fn rb_orifice_loss_k(rb_idx: usize, n_rb: usize) -> f64 {
    if n_rb <= 2 {
        if rb_idx == 0 { 280.0 } else { 1400.0 }
    } else {
        match (rb_idx * 5) / n_rb {
            0 => 280.0,
            1 => 475.0,
            _ => 2850.0,
        }
    }
}

pub(crate) fn build_th_demo_channels_with_spec(
    r_edges: &[f64],
    ring_regs: &[usize],
    dz_m: &[f64],
    spec: ThScaleSpec,
) -> Result<(Vec<ChannelSpec>, Vec<&'static str>), String> {
    let n_r = r_edges.len() - 1;
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();
    let sa_area_cm2 = 0.5 * 3.0_f64.sqrt() * 17.99_f64 * 17.99_f64;
    let mut ch_specs = Vec::with_capacity(n_r);
    let mut ch_zone_names = Vec::with_capacity(n_r);
    for ir in 0..n_r {
        let ring_area_cm2 =
            std::f64::consts::PI * (r_edges[ir + 1].powi(2) - r_edges[ir].powi(2));
        let n_eq_sa = ring_area_cm2 / sa_area_cm2;
        let reg = ring_regs[ir];
        if reg < 2 {
            let is_oc = reg == 1;
            let k_in = if is_oc {
                18.0
            } else if spec.show_cell_edges {
                14.0 + 1.5 * usize_to_f64(ir)
            } else {
                let r_mid = f64::midpoint(r_edges[ir], r_edges[ir + 1]);
                14.0 + 4.5 * (r_mid / 88.0)
            };
            ch_zone_names.push(if is_oc { "OC MOX" } else { "IC MOX" });
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    fissile,
                    dz_m.to_vec(),
                    k_in,
                    None,
                    10.0,
                    PinGeometry::superphenix_mox(spec.n_fuel_shells, spec.n_clad_shells),
                    MoxFuelSpec {
                        pu_frac_y: if is_oc { 0.20 } else { 0.15 },
                        ..MoxFuelSpec::superphenix_ic()
                    },
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::SchadModified,
                    n_eq_sa,
                    1.0,
                )
                .map_err(|e| format!("ChannelSpec {ir}: {e:?}"))?,
            );
        } else {
            let rb_idx = ir.saturating_sub(spec.n_ic + spec.n_oc);
            let k_orif = rb_orifice_loss_k(rb_idx, spec.n_rb);
            ch_zone_names.push("RB UO2");
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    blanket,
                    dz_m.to_vec(),
                    k_orif,
                    None,
                    10.0,
                    PinGeometry::superphenix_blanket(
                        spec.n_fuel_shells,
                        spec.n_clad_shells,
                    ),
                    MoxFuelSpec::superphenix_blanket(),
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::ConstantH(8.5e4),
                    n_eq_sa,
                    1.0,
                )
                .map_err(|e| format!("Blanket ChannelSpec {ir}: {e:?}"))?,
            );
        }
    }
    Ok((ch_specs, ch_zone_names))
}

pub(crate) fn build_th_demo_channels(
    r_edges: &[f64],
    ring_regs: &[usize],
    dz_m: &[f64],
    scale: DemoScale,
) -> Result<(Vec<ChannelSpec>, Vec<&'static str>), String> {
    build_th_demo_channels_with_spec(r_edges, ring_regs, dz_m, th_demo_scale_spec(scale))
}

pub(crate) fn build_th_cell_state(
    cell_reg: &[usize],
    t_eff_cells: &[f64],
    t_na_cells: &[f64],
    rho_na_cells: &[f64],
    f_na_cold: f64,
    strains: (f64, f64),
) -> Result<CellStateVecs, atome_data::SolverErr> {
    let (eps_z, eps_r) = strains;
    let mut dens = Vec::with_capacity(cell_reg.len());
    let mut temps = Vec::with_capacity(cell_reg.len());
    for cell in 0..cell_reg.len() {
        let (n_u, n_pu) = match cell_reg[cell] {
            0 => (0.0080, 0.00155),
            1 => (0.0075, 0.00205),
            _ => (0.0102, 0.00018),
        };
        let n_na_loc = SodiumFinkLeibowitz::atom_density_b_cm(rho_na_cells[cell])
            .map_err(|e| atome_data::SolverErr::InvalidInput(e.to_string()))?;
        dens.push(vec![
            diluted_fuel_density(n_u, eps_z, eps_r),
            diluted_fuel_density(n_pu, eps_z, eps_r),
            homogenized_sodium_density(n_na_loc, f_na_cold, eps_r),
            diluted_solid_density(0.0145, eps_r),
        ]);
        temps.push(vec![
            t_eff_cells[cell],
            t_eff_cells[cell],
            t_na_cells[cell],
            t_na_cells[cell],
        ]);
    }
    Ok((dens, temps))
}

/// Builds per-cell volumetric fission power `[W]` from a normalized multigroup flux vector.
pub(crate) fn extract_th_q_cells(
    op: &atome_neutronics::MultiGroupOperator,
    phi: &[f64],
) -> Vec<f64> {
    let mut q = Vec::with_capacity(op.n_cells);
    for c in 0..op.n_cells {
        let mut p_c = 0.0_f64;
        for g in 0..op.n_groups {
            let base = c * op.n_groups + g;
            p_c += (op.kappa_prompt_sig_f[base] + op.kappa_decay_sig_f[base])
                * op.scalar_flux_at(phi, g, c);
        }
        q.push(p_c);
    }
    q
}

#[allow(
    clippy::too_many_lines,
    reason = "TH coupler driver slightly exceeds 120 lines after 80-col wrapping"
)]
fn run_th_coupler(
    ctx: &ThCouplerCtx<'_, '_>,
    m_aa: usize,
) -> Result<(atome_th::CoupledSteadySolution, Vec<IterSnap>), String> {
    let mut work_mesh = ctx.base_mesh.clone();
    let mut iter_snaps: Vec<IterSnap> = Vec::new();
    let fine_th = ctx.n_z >= 20;
    let temp_tol = if fine_th {
        (ctx.th_tol * 100.0).clamp(1.0e-6, 1.0e-4)
    } else {
        1.0e-4
    };
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa,
        beta_aa: 1.0,
        max_iters: 40,
        k_tol: ctx
            .tol
            .k_tol
            .clamp(1.0e-12, if fine_th { 1.0e-10 } else { 1.0e-9 }),
        power_rel_tol: if fine_th { 1.0e-9 } else { 1.0e-8 },
        t_eff_tol_k: temp_tol,
        t_na_tol_k: temp_tol,
        t_eff_ref_k: 1200.0,
        t_na_ref_k: 750.0,
    });
    let init_t = vec![ctx.t_in_k; ctx.n_r * ctx.n_z];
    let mut last_eig: Option<(FluxVec, f64)> = None;
    let mut last_th: Option<atome_data::ThField> = None;
    let sol = coupler
        .solve(&init_t, &init_t, |t_eff_th, t_na_th| {
            let mut rho_na_th = Vec::with_capacity(t_na_th.len());
            for &tn in t_na_th {
                rho_na_th.push(ctx.eos.density(Kelvin::new(tn), ctx.p_out)?);
            }
            let dummy_th = atome_data::ThField::from_bulk(
                t_eff_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                rho_na_th,
                vec![ctx.p_out; t_na_th.len()],
                vec![
                    KgPerS::new(ctx.bc.mdot_core.get() / usize_to_f64(ctx.n_r));
                    ctx.n_r
                ],
                vec![Kelvin::new(400.0); t_na_th.len()],
            );
            let (t_eff_cells, t_na_cells, rho_na_cells) =
                ctx.mapper.th_to_neutronics_cells(&dummy_th)?;

            let t_fuel_bar =
                t_eff_th.iter().copied().sum::<f64>() / usize_to_f64(t_eff_th.len());
            let t_out_bar = (0..ctx.n_r)
                .map(|c| t_na_th[c * ctx.n_z + ctx.n_z - 1])
                .sum::<f64>()
                / usize_to_f64(ctx.n_r);
            let lag = StructuralLagState::steady_equilibrium(ctx.t_in_k, t_out_bar);
            let strains = ExpansionStrains::evaluate(
                t_fuel_bar,
                t_out_bar,
                t_out_bar,
                &lag,
                ctx.exp_params,
            )?;

            work_mesh.clone_from(ctx.base_mesh);
            work_mesh.apply_expansion(strains.eps_r, &vec![strains.eps_z; ctx.n_z])?;

            let (dens, temps) = build_th_cell_state(
                ctx.regions,
                &t_eff_cells,
                &t_na_cells,
                &rho_na_cells,
                ctx.f_na_cold,
                (strains.eps_z, strains.eps_r),
            )?;
            let xs =
                pack_th_cell_macro_xs(ctx.provider, &work_mesh, ctx.zais, &dens, &temps)
                    .map_err(atome_data::SolverErr::InvalidInput)?;
            let precond = ctx.backend.borrow().precond_for_rz();
            let op = MultiGroupOperator::assemble_with_pattern(
                ctx.neut.mode,
                &work_mesh,
                &xs,
                precond,
                ctx.pattern,
            )
            .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
            let (keff, flux, _) = ctx
                .backend
                .borrow_mut()
                .solve_eigen_rz_op(&op, ctx.neut, ctx.tol, guess)
                .map_err(atome_th::ThError::NonConverged)?;
            last_eig = Some((flux.clone(), keff));
            let phi = normalize_power(&op, &flux, ctx.p_th_w)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let q_cells = extract_th_q_cells(&op, &phi.0);
            let p_nodes = ctx
                .mapper
                .neutronics_power_to_th(&q_cells, work_mesh.cell_volumes())?;
            let th = ctx.th_model.solve_steady_with_guess(
                &p_nodes,
                ctx.bc,
                last_th.as_ref(),
            )?;
            last_th = Some(th.clone());
            iter_snaps.push((
                th.t_fuel_max.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.t_clad_outer.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.t_na.iter().map(|v| v.get()).fold(0.0, f64::max),
                th.boiling_margin
                    .iter()
                    .map(|v| v.get())
                    .fold(f64::INFINITY, f64::min),
                strains.delta_z_cr_cm,
            ));
            Ok((keff, q_cells, th))
        })
        .map_err(|e| format!("coupler m_aa={m_aa}: {e:?}"))?;
    Ok((sol, iter_snaps))
}

fn export_th_telemetry_and_charts(
    out_dir: &Path,
    sol_aa: &atome_th::CoupledSteadySolution,
    sol_picard: &atome_th::CoupledSteadySolution,
    aa_snaps: &[IterSnap],
    th_final: &atome_data::ThField,
    spec: ThScaleSpec,
) -> Result<(), String> {
    let n_z = spec.n_z;
    let mut ts = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("timeseries create: {e}"))?;
    let mut aa_conv_pts = Vec::with_capacity(sol_aa.history.len());
    for (idx, rec) in sol_aa.history.iter().enumerate() {
        let dt_max = rec.max_dt_eff_k.max(rec.max_dt_na_k).max(1.0e-12);
        aa_conv_pts.push((usize_to_f64(rec.iter), dt_max.log10()));
        let (tf_m, tc_m, tn_m, bm_m, z_cr) = aa_snaps[idx];
        ts.write_row(&TelemetryRow {
            t_s: usize_to_f64(rec.iter),
            k_eff: rec.k_eff,
            rho_pcm: (rec.k_eff - 1.0) / rec.k_eff * 1.0e5,
            power_rel: 1.0,
            t_fuel_max_k: Some(tf_m),
            t_clad_max_k: Some(tc_m),
            t_na_max_k: Some(tn_m),
            min_boil_margin_k: Some(bm_m),
            z_cr_cm: Some(z_cr),
        })
        .map_err(|e| format!("timeseries write: {e}"))?;
    }
    ts.flush().map_err(|e| format!("timeseries flush: {e}"))?;

    let mut picard_conv_pts = Vec::with_capacity(sol_picard.history.len());
    for rec in &sol_picard.history {
        let dt_max = rec.max_dt_eff_k.max(rec.max_dt_na_k).max(1.0e-12);
        picard_conv_pts.push((usize_to_f64(rec.iter), dt_max.log10()));
    }

    write_multi_line_chart_svg(
        &out_dir.join("picard_convergence.svg"),
        "Multiphysics Steady Convergence (Anderson vs. Picard)",
        "Outer Iteration k",
        "log_{10}(max |ΔT| [K])",
        &[
            LineSeriesSpec {
                label: "Anderson AA (m_{AA} = 4)",
                color: SERIES_COLORS[0],
                points: &aa_conv_pts,
            },
            LineSeriesSpec {
                label: "Plain Picard (m_{AA} = 0)",
                color: SERIES_COLORS[1],
                points: &picard_conv_pts,
            },
        ],
    )
    .map_err(|e| format!("picard_convergence SVG error: {e}"))?;

    let (peak_node, _) = th_final
        .t_fuel_max
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.get().total_cmp(&b.1.get()))
        .ok_or_else(|| "empty t_fuel_max".to_string())?;
    let peak_ch = peak_node / n_z;
    let nr = th_final.n_radial;
    let peak_rad_mesh = RadialMesh::try_new(PinGeometry::superphenix_mox(
        spec.n_fuel_shells,
        spec.n_clad_shells,
    ))
    .map_err(|e| format!("peak_rad_mesh: {e:?}"))?;
    let mut pin_pts = Vec::with_capacity(nr + 1);
    for k in 0..nr {
        pin_pts.push((
            peak_rad_mesh.r_mid[k] * 1.0e3,
            th_final.t_pin[peak_node * nr + k].get(),
        ));
    }
    pin_pts.push((
        peak_rad_mesh.geom.r_co_m * 1.0e3,
        th_final.t_clad_outer[peak_node].get(),
    ));
    write_line_chart_svg(
        &out_dir.join("pin_radial_temp.svg"),
        &format!("Peak-Node Radial Pin Profile (Ch {peak_ch}, {nr} Shells)"),
        "Radial coordinate r [mm]",
        "Temperature T [K]",
        &pin_pts,
    )
    .map_err(|e| format!("pin_radial_temp SVG error: {e}"))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal TH heatmap + optional VTU export helper"
)]
fn export_th_heatmaps_and_vtk(
    out_dir: &Path,
    final_mesh: &RzMesh,
    mapper: &ThSpatialMapper,
    th_final: &atome_data::ThField,
    q_w_cm3: &[f64],
    dims: (usize, usize),
    spec: ThScaleSpec,
    skip_vtk: bool,
) -> Result<(), String> {
    let (n_r, n_z) = dims;
    let (t_eff_rz, t_na_rz, rho_na_rz) = mapper
        .th_to_neutronics_cells(th_final)
        .map_err(|e| format!("th_to_neutronics_cells: {e:?}"))?;
    let mut t_clad_rz = Vec::with_capacity(n_r * n_z);
    for iz in 0..n_z {
        for ir in 0..n_r {
            t_clad_rz.push(th_final.t_clad[ir * n_z + iz].get());
        }
    }

    let dz_cm = 100.0 / usize_to_f64(n_z);
    let total_shells = spec.n_fuel_shells + spec.n_clad_shells;
    let sub_fuel = format!(
        "{n_r} × {n_z} RZ (Δz = {dz_cm:.3} cm), 1.0 GW_{{th}} SP_{{3}} + {total_shells}-shell TDMA"
    );
    let sub_na =
        format!("{n_r} rings × {n_z} axial (Δz = {dz_cm:.3} cm, T_{{in}} = 668.15 K)");
    write_rz_heatmap_svg(
        &out_dir.join("rz_t_fuel_heatmap.svg"),
        final_mesh.r_edges(),
        final_mesh.z_edges(),
        &t_eff_rz,
        &HeatmapSpec {
            title: "RZ Effective Fuel Temperature T_{eff}(r, z)",
            subtitle: &sub_fuel,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "T_{eff} [K]",
            colormap: ColorMap::Inferno,
            show_cell_edges: spec.show_cell_edges,
        },
    )
    .map_err(|e| format!("rz_t_fuel_heatmap SVG error: {e}"))?;

    write_rz_heatmap_svg(
        &out_dir.join("rz_t_na_heatmap.svg"),
        final_mesh.r_edges(),
        final_mesh.z_edges(),
        &t_na_rz,
        &HeatmapSpec {
            title: "RZ Liquid-Sodium Temperature T_{Na}(r, z)",
            subtitle: &sub_na,
            x_label: "r [cm]",
            y_label: "z [cm]",
            colorbar_label: "T_{Na} [K]",
            colormap: ColorMap::Viridis,
            show_cell_edges: spec.show_cell_edges,
        },
    )
    .map_err(|e| format!("rz_t_na_heatmap SVG error: {e}"))?;

    if !skip_vtk {
        let mut pvd = PvdSeriesWriter::new(out_dir.join("rz"), "th")
            .map_err(|e| format!("pvd create: {e}"))?;
        let geom = final_mesh.export_vtk_geometry();
        write_vtk_mesh(
            &mut pvd,
            0.0,
            &geom,
            &[
                CellFieldView {
                    name: "t_eff_k",
                    values: &t_eff_rz,
                },
                CellFieldView {
                    name: "t_clad_k",
                    values: &t_clad_rz,
                },
                CellFieldView {
                    name: "t_na_k",
                    values: &t_na_rz,
                },
                CellFieldView {
                    name: "rho_na_kg_m3",
                    values: &rho_na_rz,
                },
                CellFieldView {
                    name: "power_density_w_cm3",
                    values: q_w_cm3,
                },
            ],
        )?;
    }
    Ok(())
}

fn write_th_channels_csv(
    out_dir: &Path,
    ch_zone_names: &[&str],
    p_final_nodes: &[f64],
    th_final: &atome_data::ThField,
) -> Result<(), String> {
    let n_z = th_final.n_axial;
    let mut ch_f = fs::File::create(out_dir.join("channels.csv"))
        .map_err(|e| format!("create channels.csv: {e}"))?;
    writeln!(
        ch_f,
        "channel,zone,mdot_kg_s,power_mw,t_na_out_k,t_eff_max_k,t_fuel_max_k,t_clad_max_k,min_boil_margin_k"
    )
    .map_err(|e| format!("write channels header: {e}"))?;
    for (c, &zone_name) in ch_zone_names.iter().enumerate() {
        let sl = c * n_z..(c + 1) * n_z;
        let p_mw: f64 = p_final_nodes[sl.clone()].iter().sum::<f64>() * 1.0e-6;
        let t_out_c = th_final.t_na[c * n_z + n_z - 1].get();
        let te_max = th_final.t_eff[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let tf_max = th_final.t_fuel_max[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let tc_max = th_final.t_clad_outer[sl.clone()]
            .iter()
            .map(|v| v.get())
            .fold(0.0, f64::max);
        let mb = th_final.boiling_margin[sl]
            .iter()
            .map(|v| v.get())
            .fold(f64::INFINITY, f64::min);
        writeln!(
            ch_f,
            "{c},{zone_name},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            th_final.mdot_ch[c].get(),
            p_mw,
            t_out_c,
            te_max,
            tf_max,
            tc_max,
            mb,
        )
        .map_err(|e| format!("write channels row {c}: {e}"))?;
    }
    Ok(())
}

fn export_th_summary_and_channels(
    out_dir: &Path,
    ch_zone_names: &[&str],
    p_final_nodes: &[f64],
    th_final: &atome_data::ThField,
    summary: &ThRunSummary,
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    let n_r = ch_zone_names.len();
    let n_z = th_final.n_axial;
    let t_fuel_max = th_final
        .t_fuel_max
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_clad_max = th_final
        .t_clad_outer
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_clad_inner_max = th_final
        .t_clad_inner
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_na_max = th_final.t_na.iter().map(|v| v.get()).fold(0.0, f64::max);
    let min_boil = th_final
        .boiling_margin
        .iter()
        .map(|v| v.get())
        .fold(f64::INFINITY, f64::min);
    let total_mdot: f64 = th_final.mdot_ch.iter().map(|m| m.get()).sum();
    let rb_mdot: f64 = ch_zone_names
        .iter()
        .enumerate()
        .filter(|&(_, &z)| z == "RB UO2")
        .map(|(c, _)| th_final.mdot_ch[c].get())
        .sum();
    let rb_flow_frac_pct = 100.0 * rb_mdot / total_mdot;
    let t_na_out_mean = (0..n_r)
        .map(|c| th_final.mdot_ch[c].get() * th_final.t_na[c * n_z + n_z - 1].get())
        .sum::<f64>()
        / total_mdot;
    let delta_rho_pcm =
        ((summary.k_hot - summary.k_cold) / (summary.k_hot * summary.k_cold)) * 1.0e5;

    let mut sum_f = fs::File::create(out_dir.join("th_summary.csv"))
        .map_err(|e| format!("create th_summary.csv: {e}"))?;
    writeln!(
        sum_f,
        "k_cold,k_hot,delta_rho_pcm,aa_iters,picard_iters,energy_bal_rel_err,t_fuel_max_k,t_clad_max_k,t_na_out_mean_k,t_na_max_k,min_boil_margin_k,delta_p_core_kpa,eps_z_pct,eps_r_pct,delta_z_cr_cm,t_clad_inner_max_k,rb_flow_frac_pct,delta_rho_dopp_pcm,delta_rho_na_pcm,delta_rho_na_ic_pcm,delta_rho_exp_pcm"
    )
    .and_then(|()| {
        writeln!(
            sum_f,
            "{:.8},{:.8},{:.2},{},{},{:.3e},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            summary.k_cold,
            summary.k_hot,
            delta_rho_pcm,
            summary.aa_iters,
            summary.picard_iters,
            summary.energy_bal_rel,
            t_fuel_max,
            t_clad_max,
            t_na_out_mean,
            t_na_max,
            min_boil,
            th_final.delta_p_core.get() * 1.0e-3,
            summary.strains.eps_z * 100.0,
            summary.strains.eps_r * 100.0,
            summary.strains.delta_z_cr_cm,
            t_clad_inner_max,
            rb_flow_frac_pct,
            summary.feedbacks.doppler,
            summary.feedbacks.sodium,
            summary.feedbacks.sodium_ic,
            summary.feedbacks.expansion,
        )
    })
    .map_err(|e| format!("write th_summary.csv: {e}"))?;

    write_th_channels_csv(out_dir, ch_zone_names, p_final_nodes, th_final)?;

    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "th_demo",
        summary.solve_dur,
        None,
        None,
    )
}

// - structures section                                                               - //
/// Cold `RZ` mesh plus its radial/axial edge arrays and region maps for the `TH` demo.
pub(crate) struct ThDemoMesh {
    pub(crate) mesh: RzMesh,
    pub(crate) regions: Vec<usize>,
    pub(crate) ring_regs: Vec<usize>,
    pub(crate) r_edges: Vec<f64>,
    pub(crate) z_edges: Vec<f64>,
}

// - functions section                                                                - //
pub(crate) fn build_th_demo_mesh_with_spec(
    spec: ThScaleSpec,
) -> Result<ThDemoMesh, String> {
    let (r_edges, ring_regs) = if spec.n_ic == 4 && spec.n_oc == 2 && spec.n_rb == 2 {
        (
            vec![0.0, 22.0, 44.0, 66.0, 88.0, 108.0, 128.0, 152.0, 178.0],
            vec![0, 0, 0, 0, 1, 1, 2, 2],
        )
    } else {
        let mut edges = vec![0.0_f64];
        let mut regs = Vec::with_capacity(spec.n_ic + spec.n_oc + spec.n_rb);
        for i in 1..=spec.n_ic {
            edges.push(88.0 * usize_to_f64(i) / usize_to_f64(spec.n_ic));
            regs.push(0);
        }
        for i in 1..=spec.n_oc {
            edges.push(88.0 + 40.0 * usize_to_f64(i) / usize_to_f64(spec.n_oc));
            regs.push(1);
        }
        for i in 1..=spec.n_rb {
            edges.push(128.0 + 50.0 * usize_to_f64(i) / usize_to_f64(spec.n_rb));
            regs.push(2);
        }
        (edges, regs)
    };
    let z_edges = uniform_edges(100.0, spec.n_z);
    let (n_r, n_z) = (r_edges.len() - 1, z_edges.len() - 1);
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        regions.extend_from_slice(&ring_regs);
    }
    let mesh = RzMesh::new(
        r_edges.clone(),
        z_edges.clone(),
        regions.clone(),
        BoundaryCond::Albedo(vec![0.0; 2]),
    )
    .map_err(|e| format!("RzMesh: {e:?}"))?;
    Ok(ThDemoMesh {
        mesh,
        regions,
        ring_regs,
        r_edges,
        z_edges,
    })
}

pub(crate) fn build_th_demo_mesh(scale: DemoScale) -> Result<ThDemoMesh, String> {
    build_th_demo_mesh_with_spec(th_demo_scale_spec(scale))
}

fn eval_th_state_keff(
    ctx: &ThCouplerCtx<'_, '_>,
    mesh: &RzMesh,
    t_eff: &[f64],
    t_na: &[f64],
    rho_na: &[f64],
    strains: (f64, f64),
) -> Result<f64, String> {
    let (dens, temps) =
        build_th_cell_state(ctx.regions, t_eff, t_na, rho_na, ctx.f_na_cold, strains)
            .map_err(|e| format!("th state cell build: {e:?}"))?;
    let xs = pack_th_cell_macro_xs(ctx.provider, mesh, ctx.zais, &dens, &temps)?;
    let precond = ctx.backend.borrow().precond_for_rz();
    let op = MultiGroupOperator::assemble_with_pattern(
        ctx.neut.mode,
        mesh,
        &xs,
        precond,
        ctx.pattern,
    )
    .map_err(|e| format!("th state assemble: {e:?}"))?;
    let (keff, _, _) = ctx
        .backend
        .borrow_mut()
        .solve_eigen_rz_op(&op, ctx.neut, ctx.tol, None)?;
    Ok(keff)
}

fn solve_th_cold_eig(
    ctx: &ThCouplerCtx<'_, '_>,
    rho_na_cold: f64,
) -> Result<f64, String> {
    let n_cells = ctx.n_r * ctx.n_z;
    let t_cold = vec![ctx.t_in_k; n_cells];
    let rho_cold = vec![rho_na_cold; n_cells];
    eval_th_state_keff(ctx, ctx.base_mesh, &t_cold, &t_cold, &rho_cold, (0.0, 0.0))
}

fn decompose_th_feedbacks(
    ctx: &ThCouplerCtx<'_, '_>,
    final_mesh: &RzMesh,
    th_final: &atome_data::ThField,
    k_cold: f64,
    rho_na_cold: f64,
    strains: ExpansionStrains,
) -> Result<ThFeedbackDecomp, String> {
    let n_cells = ctx.n_r * ctx.n_z;
    let t_cold = vec![ctx.t_in_k; n_cells];
    let rho_cold = vec![rho_na_cold; n_cells];
    let (t_eff_hot, t_na_hot, rho_na_hot) =
        ctx.mapper
            .th_to_neutronics_cells(th_final)
            .map_err(|e| format!("feedback map: {e:?}"))?;
    let k_dopp = eval_th_state_keff(
        ctx,
        ctx.base_mesh,
        &t_eff_hot,
        &t_na_hot,
        &rho_cold,
        (0.0, 0.0),
    )?;
    let k_na = eval_th_state_keff(
        ctx,
        ctx.base_mesh,
        &t_cold,
        &t_cold,
        &rho_na_hot,
        (0.0, 0.0),
    )?;
    let rho_na_ic: Vec<f64> = ctx
        .regions
        .iter()
        .enumerate()
        .map(|(c, &reg)| if reg == 0 { rho_na_hot[c] } else { rho_na_cold })
        .collect();
    let k_na_ic =
        eval_th_state_keff(ctx, ctx.base_mesh, &t_cold, &t_cold, &rho_na_ic, (0.0, 0.0))?;
    let k_exp = eval_th_state_keff(
        ctx,
        final_mesh,
        &t_cold,
        &t_cold,
        &rho_cold,
        (strains.eps_z, strains.eps_r),
    )?;
    let rho_pcm = |k_new: f64| ((k_new - k_cold) / (k_new * k_cold)) * 1.0e5;
    Ok(ThFeedbackDecomp {
        doppler: rho_pcm(k_dopp),
        sodium: rho_pcm(k_na),
        sodium_ic: rho_pcm(k_na_ic),
        expansion: rho_pcm(k_exp),
    })
}

// - structures section                                                               - //
struct ThFinalState {
    final_mesh: RzMesh,
    p_final_nodes: Vec<f64>,
    th_final: atome_data::ThField,
    energy_bal_rel: f64,
    strains: ExpansionStrains,
    feedbacks: ThFeedbackDecomp,
}

// - functions section                                                                - //
fn finalize_th_demo_state(
    ctx: &ThCouplerCtx<'_, '_>,
    sol_aa: &atome_th::CoupledSteadySolution,
    k_cold: f64,
    rho_na_cold: f64,
) -> Result<ThFinalState, String> {
    let t_fuel_bar =
        sol_aa.t_eff_k.iter().sum::<f64>() / usize_to_f64(sol_aa.t_eff_k.len());
    let t_out_bar = (0..ctx.n_r)
        .map(|c| sol_aa.t_na_k[c * ctx.n_z + ctx.n_z - 1])
        .sum::<f64>()
        / usize_to_f64(ctx.n_r);
    let lag = StructuralLagState::steady_equilibrium(ctx.t_in_k, t_out_bar);
    let strains = ExpansionStrains::evaluate(
        t_fuel_bar,
        t_out_bar,
        t_out_bar,
        &lag,
        ctx.exp_params,
    )
    .map_err(|e| format!("strains: {e:?}"))?;
    let mut final_mesh = ctx.base_mesh.clone();
    final_mesh
        .apply_expansion(strains.eps_r, &vec![strains.eps_z; ctx.n_z])
        .map_err(|e| format!("final expand: {e:?}"))?;
    let p_final_nodes = ctx
        .mapper
        .neutronics_power_to_th(&sol_aa.q_w_cm3, final_mesh.cell_volumes())
        .map_err(|e| format!("p_final_nodes: {e:?}"))?;
    let th_final = ctx
        .th_model
        .solve_steady_with_guess(&p_final_nodes, ctx.bc, Some(&sol_aa.th))
        .map_err(|e| format!("final th: {e:?}"))?;
    let energy_bal_rel = steady_energy_balance_rel_error(&th_final, &p_final_nodes)
        .map_err(|e| format!("energy balance: {e:?}"))?;
    let feedbacks = decompose_th_feedbacks(
        ctx,
        &final_mesh,
        &th_final,
        k_cold,
        rho_na_cold,
        strains,
    )?;
    Ok(ThFinalState {
        final_mesh,
        p_final_nodes,
        th_final,
        energy_bal_rel,
        strains,
        feedbacks,
    })
}

pub(crate) fn run_th_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, usize, f64), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let spec = th_scale_spec_from_prec(prec);
    let ThDemoMesh {
        mesh: base_mesh,
        regions,
        ring_regs,
        r_edges,
        z_edges,
    } = build_th_demo_mesh_with_spec(spec)?;
    let (n_r, n_z) = (r_edges.len() - 1, z_edges.len() - 1);

    let t_in_k = 668.15_f64;
    let p_out = Pascal::new(2.0e5);
    let eos = SodiumFinkLeibowitz;
    let rho_na_cold = eos
        .density(Kelvin::new(t_in_k), p_out)
        .map_err(|e| format!("eos density: {e:?}"))?;
    let (bundle, zais) = demo_th_bundle()?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();
    let (ch_specs, ch_zone_names) =
        build_th_demo_channels_with_spec(&r_edges, &ring_regs, &dz_m, spec)?;
    let th_model =
        MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::verification())
            .map_err(|e| format!("MultiChannelThModel: {e:?}"))?;
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z)
        .map_err(|e| format!("ThSpatialMapper: {e:?}"))?;
    let exp_params = ThermalExpansionParams {
        axial_mode: AxialExpansionMode::FreePellet,
        t_fuel_ref_k: t_in_k,
        t_clad_ref_k: t_in_k,
        t_in_ref_k: t_in_k,
        t_out_ref_k: t_in_k,
        h0_active_cm: 100.0,
        ..ThermalExpansionParams::default()
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(t_in_k); n_r],
        mdot_core: KgPerS::new(5_300.0),
        p_out,
        z_cr: vec![0.0],
    };
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_for_rz(),
            ..EigenConfig::default()
        },
    );
    let tol = prec.eigen_tol;
    let pattern = MeshSparsityPattern::build(&base_mesh)
        .map_err(|e| format!("th pattern: {e:?}"))?;

    let backend_cell = RefCell::new(backend);
    let (k_cold, sol_aa, aa_snaps, sol_picard, final_state, solve_dur) = {
        let ctx = ThCouplerCtx {
            base_mesh: &base_mesh,
            pattern: &pattern,
            regions: &regions,
            eos: &eos,
            provider: &provider,
            zais: &zais,
            th_model: &th_model,
            mapper: &mapper,
            exp_params: &exp_params,
            bc: &bc,
            neut: &neut,
            tol: &tol,
            th_tol: prec.th_tol,
            t_in_k,
            p_out,
            f_na_cold: 0.36_f64,
            p_th_w: 1.0e9_f64,
            n_r,
            n_z,
            backend: &backend_cell,
        };
        let k_cold = solve_th_cold_eig(&ctx, rho_na_cold)?;
        let t_solve = Instant::now();
        let (sol_aa, aa_snaps) = run_th_coupler(&ctx, 4)?;
        let solve_dur = t_solve.elapsed();
        let (sol_picard, _) = run_th_coupler(&ctx, 0)?;
        if !sol_aa.converged || !sol_picard.converged {
            return Err("th-demo coupled solver did not converge".to_string());
        }
        let final_state = finalize_th_demo_state(&ctx, &sol_aa, k_cold, rho_na_cold)?;
        (k_cold, sol_aa, aa_snaps, sol_picard, final_state, solve_dur)
    };
    let backend_ref = backend_cell.into_inner();

    export_th_all_outputs(
        out_dir,
        (&final_state, &mapper, (n_r, n_z), spec, prec.skip_vtk),
        (
            &ch_zone_names,
            &sol_aa,
            &sol_picard,
            &aa_snaps,
            k_cold,
            solve_dur,
        ),
        backend_ref,
    )?;
    Ok((
        sol_aa.k_eff,
        sol_aa.history.len(),
        final_state.energy_bal_rel,
    ))
}

fn export_th_all_outputs(
    out_dir: &Path,
    (final_state, mapper, dims, spec, skip_vtk): (
        &ThFinalState,
        &ThSpatialMapper,
        (usize, usize),
        ThScaleSpec,
        bool,
    ),
    (ch_zone_names, sol_aa, sol_picard, aa_snaps, k_cold, solve_dur): (
        &[&str],
        &CoupledSteadySolution,
        &CoupledSteadySolution,
        &[IterSnap],
        f64,
        Duration,
    ),
    backend: &mut ComputeBackend,
) -> Result<(), String> {
    export_th_telemetry_and_charts(
        out_dir,
        sol_aa,
        sol_picard,
        aa_snaps,
        &final_state.th_final,
        spec,
    )?;
    export_th_heatmaps_and_vtk(
        out_dir,
        &final_state.final_mesh,
        mapper,
        &final_state.th_final,
        &sol_aa.q_w_cm3,
        dims,
        spec,
        skip_vtk,
    )?;
    export_th_summary_and_channels(
        out_dir,
        ch_zone_names,
        &final_state.p_final_nodes,
        &final_state.th_final,
        &ThRunSummary {
            k_cold,
            k_hot: sol_aa.k_eff,
            aa_iters: sol_aa.history.len(),
            picard_iters: sol_picard.history.len(),
            energy_bal_rel: final_state.energy_bal_rel,
            strains: final_state.strains,
            feedbacks: final_state.feedbacks,
            solve_dur,
        },
        backend,
    )
}

pub(crate) fn run_th_demo_with_scale(
    out_dir: &Path,
    scale: DemoScale,
) -> Result<(f64, usize, f64), String> {
    let mut prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    if scale == DemoScale::Fast {
        prec.eigen_tol = EigenTol::production();
    }
    let mut backend = ComputeBackend::Cpu;
    run_th_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs a coupled RZ multi-channel liquid-sodium TH + `TransportSp3` multiphysics steady-state
/// solve (`Anderson` `m_AA = 4` vs plain Picard `m_AA = 0`) and exports SVGs, CSVs, VTU, and `run_meta.csv`.
/// Returns `(k_eff_hot, aa_iters, energy_bal_rel_err)`.
///
/// # Errors
/// Returns an error if bundle loading, TH/neutronics setup, coupled convergence, or output writing fails.
pub fn run_th_demo(out_dir: &Path) -> Result<(f64, usize, f64), String> {
    run_th_demo_with_scale(out_dir, DemoScale::Fine)
}
