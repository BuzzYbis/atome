// SPDX-License-Identifier: MIT

//! Milestone 6 CLI drivers (`transient-demo` and `kgh-bench`) wiring `atome-neutronics`
//! and `atome-th` to `atome-viz` telemetry, charts, and `ParaView` VTU/PVD outputs.
//!
//! Includes the synthetic 2-group, 8-delayed-group `M6` bundle builder, rod-ejection `PCQM` vs.
//! Direct `BDF-2` comparison, null-transient drift gate, and the `KGH` feedback-coefficient solver.

use std::cell::RefCell;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayBranching, DecayHeatMetadata, EigenTol,
    EscapeXsMetadata, FissionYields, FluxVec, Kelvin, KgPerS, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, Pascal, SolverErr, ThField, ThermalHydraulicsModel,
    TransmutationBranching, encode_strictly_ascending_f64_keys,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, CrossSectionProvider, EigenConfig, FvmNeutronicsSolver,
    FvmTransientSolver, IrradiationHistory, MeshSparsityPattern, MultiGroupOperator,
    NeutronicsOperator, TransientConfig, TransientSolver, TransientState, TransportMode,
    compute_kinetics_params, normalize_power,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, BundleGeometry, ChannelSpec,
    Clad316TiSpec, CoolantEos, ExpansionStrains, GapModel, MoxFuelSpec,
    MultiChannelThModel, NusseltModel, PinGeometry, SodiumFinkLeibowitz,
    StructuralLagState, ThModelConfig, ThSpatialMapper, ThermalExpansionParams,
};
use atome_viz::SERIES_COLORS;
use atome_viz::charts::{
    LineSeriesSpec, write_line_chart_png, write_multi_line_chart_styled_svg,
};
use atome_viz::telemetry::{TelemetryRow, TelemetryWriter};
use atome_viz::vtk::{CellFieldView, PvdSeriesWriter};

use crate::backend::ComputeBackend;
use crate::precision::{PrecisionTier, SimPrecision};
use crate::{
    DemoScale, ThScaleSpec, build_th_cell_state, build_th_demo_channels_with_spec,
    build_th_demo_mesh_with_spec, extract_th_q_cells, pack_th_cell_macro_xs,
    uniform_edges, write_vtk_mesh,
};

// - functions section                                                                - //

/// Returns the `JEFF` 8-group delayed-neutron precursor decay constants `[s^-1]`.
pub(crate) fn jeff8_lambdas() -> Vec<f64> {
    vec![
        0.01246, 0.02829, 0.04252, 0.13304, 0.29247, 0.66649, 1.63478, 3.55460,
    ]
}

// - structures section                                                               - //

/// Microscopic 2-group cross-section specification for a synthetic `M6` nuclide (`[b]`, `[J]`).
#[derive(Clone, Copy)]
pub(crate) struct TransientNucSpec {
    pub(crate) zai: u32,
    pub(crate) mass: f64,
    pub(crate) sig_c: [f64; 2],
    pub(crate) sig_f: [f64; 2],
    pub(crate) nu: [f64; 2],
    pub(crate) s0_col0: [f64; 2],
    pub(crate) s0_col1: [f64; 2],
    pub(crate) kappa_tot_j: f64,
    pub(crate) capt_f_grid: [f64; 4],
}

// - functions section                                                                - //

/// Constructs a 2-group `M6` `NuclideData` entry with nominal delayed-neutron fraction (`beta_scale = 1.0`).
pub(crate) fn make_transient_2g_nuclide(spec: TransientNucSpec) -> NuclideData {
    make_m6_2g_nuclide_scaled(spec, 1.0)
}

// - structures section                                                               - //

/// Multipliers of the M6 two-group data (the M8c transient BEPU; all `1.0` nominal, which
/// reproduces [`build_transient_bundle`] bit for bit): the delayed-neutron fraction, the Doppler
/// broadening (the departure of the resonance self-shielding factors from one) and the inverse
/// neutron speeds (the prompt generation time).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransientScales {
    pub(crate) beta: f64,
    pub(crate) doppler: f64,
    pub(crate) inv_vel: f64,
}

impl TransientScales {
    // constants

    /// Nominal all-unity scaling factors reproducing `build_transient_bundle` bit for bit.
    pub(crate) const NOMINAL: Self = Self {
        beta: 1.0,
        doppler: 1.0,
        inv_vel: 1.0,
    };
}

// - functions section                                                                - //

/// Builds a 2-group `M6` `NuclideData` entry with delayed fractions scaled by `beta_scale`.
fn make_m6_2g_nuclide_scaled(spec: TransientNucSpec, beta_scale: f64) -> NuclideData {
    let (n_rx, n_ss, g, idel) = (9_usize, 5_usize, 2_usize, 8_usize);
    let mut f_factors = Vec::with_capacity(n_ss * 2 * 2 * g);
    for _rx in 0..n_ss {
        for t in 0..2 {
            for s in 0..2 {
                for grp in 0..g {
                    f_factors.push(if grp == 1 {
                        spec.capt_f_grid[t * 2 + s]
                    } else {
                        1.0
                    });
                }
            }
        }
    }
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
        values: vec![0.15 * s0_diag[0], 0.10 * s0_diag[1]],
    };
    let beta_tot = 0.003_707_f64 * beta_scale;
    let beta_weights = [0.032, 0.166, 0.161, 0.219, 0.180, 0.130, 0.082, 0.030];
    let mut chi_delayed = Vec::with_capacity(idel * g);
    let mut nu_delayed = Vec::with_capacity(idel * g);
    for &bw in &beta_weights {
        chi_delayed.extend_from_slice(&[0.68, 0.32]);
        nu_delayed
            .extend_from_slice(&[beta_tot * bw * spec.nu[0], beta_tot * bw * spec.nu[1]]);
    }
    NuclideData {
        zai: spec.zai,
        atomic_mass_amu: spec.mass,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: 0.935 * spec.kappa_tot_j,
        kappa_decay_j: 0.065 * spec.kappa_tot_j,
        kappa_capture_j: 1.0e-12,
        sigma_inf,
        f_factors,
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.82, 0.18],
        chi_delayed,
        nu_prompt: vec![(1.0 - beta_tot) * spec.nu[0], (1.0 - beta_tot) * spec.nu[1]],
        nu_delayed,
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

/// Builds the 5-nuclide (`U238`, `Pu239`, `Na23`, `Fe56`, `B10`) synthetic `M6` library with `scales`.
fn build_m6_nuclides(scales: TransientScales) -> Vec<NuclideData> {
    // The Doppler multiplier scales the departure of every self-shielding factor from one
    // (exactly the nominal grid when it is one).
    let dop = |f: [f64; 4]| -> [f64; 4] {
        if (scales.doppler - 1.0).abs() > 0.0 {
            f.map(|v| 1.0 + scales.doppler * (v - 1.0))
        } else {
            f
        }
    };
    let make = |spec: TransientNucSpec| {
        make_m6_2g_nuclide_scaled(
            TransientNucSpec {
                capt_f_grid: dop(spec.capt_f_grid),
                ..spec
            },
            scales.beta,
        )
    };
    vec![
        make(TransientNucSpec {
            zai: 922_380,
            mass: 238.05,
            sig_c: [0.05, 0.36],
            sig_f: [0.42, 0.0],
            nu: [2.75, 0.0],
            s0_col0: [4.8, 0.38],
            s0_col1: [0.0, 6.2],
            kappa_tot_j: 3.25e-11,
            capt_f_grid: [1.00, 1.02, 1.32, 1.26],
        }),
        make(TransientNucSpec {
            zai: 942_390,
            mass: 239.05,
            sig_c: [0.04, 0.38],
            sig_f: [1.92, 1.80],
            nu: [3.12, 2.94],
            s0_col0: [4.4, 0.24],
            s0_col1: [0.0, 6.1],
            kappa_tot_j: 3.32e-11,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
        make(TransientNucSpec {
            zai: 110_230,
            mass: 22.99,
            sig_c: [0.0005, 0.0018],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.4, 0.28],
            s0_col1: [0.0, 3.8],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
        make(TransientNucSpec {
            zai: 260_560,
            mass: 55.93,
            sig_c: [0.004, 0.012],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.9, 0.22],
            s0_col1: [0.0, 4.3],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.00, 1.01, 1.08, 1.06],
        }),
        make(TransientNucSpec {
            zai: 50_100,
            mass: 10.01,
            sig_c: [0.40, 2.80],
            sig_f: [0.0, 0.0],
            nu: [0.0, 0.0],
            s0_col0: [2.1, 0.05],
            s0_col1: [0.0, 2.5],
            kappa_tot_j: 0.0,
            capt_f_grid: [1.0, 1.0, 1.0, 1.0],
        }),
    ]
}

/// Builds the nominal synthetic 2-group `M6` `NuclearDataBundle` and its ordered `ZAI` list.
pub(crate) fn build_transient_bundle(
    lib_id: &str,
) -> Result<(NuclearDataBundle, Vec<u32>), String> {
    build_transient_bundle_scaled(lib_id, TransientScales::NOMINAL)
}

/// [`build_transient_bundle`] with the kinetics and Doppler data scaled by `scales` (M8c replicas).
///
/// # Errors
/// Returns an error if the bundle fails validation.
pub(crate) fn build_transient_bundle_scaled(
    lib_id: &str,
    scales: TransientScales,
) -> Result<(NuclearDataBundle, Vec<u32>), String> {
    let temps = vec![600.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")
        .map_err(|e| format!("m6 sqrt_t: {e:?}"))?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")
        .map_err(|e| format!("m6 ln_s0: {e:?}"))?;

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
    let nuclides = build_m6_nuclides(scales);
    let zais = vec![922_380, 942_390, 110_230, 260_560, 50_100];
    let delayed_lambda_s_inv = jeff8_lambdas();
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: lib_id.to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "1".repeat(64),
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
        region_ids: vec!["ic".to_string(), "oc".to_string(), "blanket".to_string()],
        rx_names,
        rx_ss_names,
        nuclide_zais: zais.clone(),
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        [1.2e-9, 1.2e-8, 1.2e-9, 1.2e-8, 1.2e-9, 1.2e-8]
            .iter()
            .map(|v| v * scales.inv_vel)
            .collect(),
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6, 0.6, 0.9],
            dancoff: vec![0.3; 6],
            sigma_e_cm_inv: vec![1.2, 1.2, 1.2, 1.2, 0.8, 0.8],
        },
        DecayHeatMetadata::ans51_default_23(),
        None,
        nuclides,
    )
    .map_err(|e| format!("m6 bundle: {e:?}"))?;
    Ok((bundle, zais))
}

// - structures section                                                               - //

/// `CrossSectionProvider` evaluating Bondarenko-shielded 2-group XS with optional `B10` rod insertion.
pub(crate) struct TransientXsProv<'a> {
    pub(crate) provider: BondarenkoXsProvider<'a>,
    pub(crate) mapper: ThSpatialMapper,
    pub(crate) zais: Vec<u32>,
    pub(crate) n_r: usize,
    pub(crate) rod_b10_density: f64,
    pub(crate) rod_stroke_cm: f64,
}

impl CrossSectionProvider for TransientXsProv<'_> {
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

    fn evaluate_macro_xs_with_strains(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        n_dens: &[f64],
        z_cr_eff: &[f64],
        eps_r: f64,
        eps_z: f64,
    ) -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
        let nc = mesh.num_cells();
        let (ng, idel, n_nuc) = (2_usize, 8_usize, self.zais.len());
        let (t_eff_cells, t_na_cells, rho_na_cells) =
            self.mapper.th_to_neutronics_cells(th).map_err(|e| {
                atome_neutronics::NeutronicsError::InvalidInput(e.to_string())
            })?;
        let stroke = self.rod_stroke_cm.max(1.0e-12);
        let rod_frac =
            (z_cr_eff.first().copied().unwrap_or(0.0) / stroke).clamp(0.0, 2.0);
        let rod_rings = (self.n_r / 4).max(1);
        let regions = mesh.cell_regions();
        let pack = |cells: std::ops::Range<usize>| -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
            let mut xs = empty_macro_xs(cells.len(), ng, idel);
            let mut dens_c = [0.0_f64; 5];
            let mut temps_c = [0.0_f64; 5];
            for c in cells {
                let ir = c % self.n_r;
                let base = c * n_nuc;
                let n_na = SodiumFinkLeibowitz::atom_density_b_cm(rho_na_cells[c])
                    .map_err(|e| {
                        atome_neutronics::NeutronicsError::InvalidInput(e.to_string())
                    })?;
                dens_c[0] = atome_th::diluted_fuel_density(n_dens[base], eps_z, eps_r);
                dens_c[1] =
                    atome_th::diluted_fuel_density(n_dens[base + 1], eps_z, eps_r);
                dens_c[2] = atome_th::homogenized_sodium_density(n_na, 0.36, eps_r);
                dens_c[3] = atome_th::diluted_solid_density(n_dens[base + 3], eps_r);
                dens_c[4] = if ir < rod_rings {
                    atome_th::diluted_solid_density(
                        rod_frac * self.rod_b10_density,
                        eps_r,
                    )
                } else {
                    0.0
                };
                temps_c[0] = t_eff_cells[c];
                temps_c[1] = t_eff_cells[c];
                temps_c[2] = t_na_cells[c];
                temps_c[3] = t_na_cells[c];
                temps_c[4] = t_na_cells[c];
                self.provider.append_cell_macro_xs(
                    regions[c], &self.zais, &dens_c, &temps_c, None, None, &mut xs,
                )?;
            }
            Ok(xs)
        };
        // Every cell is evaluated alone, so contiguous chunks packed in parallel and appended in
        // cell order are the serial field bit for bit (and report the serial path's first error).
        if nc <= XS_PACK_CHUNK_CELLS {
            let mut xs = pack(0..nc)?;
            xs.n_cells = nc;
            return Ok(xs);
        }
        let parts: Vec<Result<MacroXsField, atome_neutronics::NeutronicsError>> = (0..nc
            .div_ceil(XS_PACK_CHUNK_CELLS))
            .into_par_iter()
            .map(|i| {
                pack(i * XS_PACK_CHUNK_CELLS..((i + 1) * XS_PACK_CHUNK_CELLS).min(nc))
            })
            .collect();
        let mut xs = empty_macro_xs(nc, ng, idel);
        for part in parts {
            append_macro_xs_cells(&mut xs, part?);
        }
        Ok(xs)
    }
}

// - constants section                                                                - //

/// Cells per parallel task when packing transient cross sections.
const XS_PACK_CHUNK_CELLS: usize = 16;

// - functions section                                                                - //

/// Appends the per-cell entries of `src` (cells packed after those already in `dst`). The
/// exhaustive destructuring makes a field added to `MacroXsField` a compile error here.
fn append_macro_xs_cells(dst: &mut MacroXsField, src: MacroXsField) {
    let MacroXsField {
        n_cells: _,
        n_groups: _,
        delayed_groups: _,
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
    } = src;
    dst.sig_t.extend(sig_t);
    dst.sig_tr.extend(sig_tr);
    dst.sig_t2.extend(sig_t2);
    dst.d0.extend(d0);
    dst.d2.extend(d2);
    dst.sig_a.extend(sig_a);
    dst.nu_sig_f.extend(nu_sig_f);
    dst.kappa_prompt_sig_f.extend(kappa_prompt_sig_f);
    dst.kappa_decay_sig_f.extend(kappa_decay_sig_f);
    dst.chi.extend(chi);
    dst.chi_p.extend(chi_p);
    dst.chi_d.extend(chi_d);
    dst.beta_i.extend(beta_i);
    dst.inv_vel.extend(inv_vel);
    dst.sig_s0_cells.extend(sig_s0_cells);
}

/// Allocates an empty `MacroXsField` with capacities sized for `nc` cells, `ng` groups, and `idel` delayed groups.
fn empty_macro_xs(nc: usize, ng: usize, idel: usize) -> MacroXsField {
    MacroXsField {
        n_cells: nc,
        n_groups: ng,
        delayed_groups: idel,
        sig_t: Vec::with_capacity(nc * ng),
        sig_tr: Vec::with_capacity(nc * ng),
        sig_t2: Vec::with_capacity(nc * ng),
        d0: Vec::with_capacity(nc * ng),
        d2: Vec::with_capacity(nc * ng),
        sig_a: Vec::with_capacity(nc * ng),
        nu_sig_f: Vec::with_capacity(nc * ng),
        kappa_prompt_sig_f: Vec::with_capacity(nc * ng),
        kappa_decay_sig_f: Vec::with_capacity(nc * ng),
        chi: Vec::with_capacity(nc * ng),
        chi_p: Vec::with_capacity(nc * ng),
        chi_d: Vec::with_capacity(nc * idel * ng),
        beta_i: Vec::with_capacity(nc * idel),
        inv_vel: Vec::with_capacity(nc * ng),
        sig_s0_cells: Vec::with_capacity(nc),
    }
}

/// Maps row-major `RZ` cell index `iz * n_r + ir` to channel-major `TH` node index `ir * n_z + iz`.
pub(crate) fn rz_cell_to_th_map(n_r: usize, n_z: usize) -> Vec<usize> {
    (0..n_r * n_z)
        .map(|c| (c % n_r) * n_z + (c / n_r))
        .collect()
}

/// Builds the coupled `RZ` mesh, `MultiChannelThModel`, boundary inputs, cold atom densities, and mapper.
pub(crate) fn build_transient_fixture_with_shells(
    n_r: usize,
    n_z: usize,
    pin_shells: (usize, usize),
    th_cfg: ThModelConfig,
) -> Result<
    (
        RzMesh,
        MultiChannelThModel,
        CoreBoundaryInputs,
        Vec<f64>,
        ThSpatialMapper,
    ),
    String,
> {
    build_transient_fixture_scaled(n_r, n_z, pin_shells, th_cfg, None)
}

/// [`build_transient_fixture_with_shells`] whose channels carry the closure multipliers
/// `scales` (M8c replicas; `None` builds the nominal channels).
///
/// # Errors
/// Returns an error if the mesh, a channel or the TH model cannot be built.
pub(crate) fn build_transient_fixture_scaled(
    n_r: usize,
    n_z: usize,
    pin_shells: (usize, usize),
    th_cfg: ThModelConfig,
    scales: Option<atome_th::ClosureScales>,
) -> Result<
    (
        RzMesh,
        MultiChannelThModel,
        CoreBoundaryInputs,
        Vec<f64>,
        ThSpatialMapper,
    ),
    String,
> {
    let r_edges = uniform_edges(88.0, n_r);
    let z_edges = uniform_edges(100.0, n_z);
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();
    let blanket_start = ((3 * n_r) / 4).max(1).min(n_r.saturating_sub(1));
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        for ir in 0..n_r {
            regions.push(usize::from(ir >= blanket_start));
        }
    }
    let mesh = RzMesh::new(
        r_edges.clone(),
        z_edges,
        regions,
        BoundaryCond::DirichletZero,
    )
    .map_err(|e| format!("transient RzMesh: {e:?}"))?;
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();
    let sa_area_cm2 = 0.5 * 3.0_f64.sqrt() * 17.99 * 17.99;
    let mut ch_specs = Vec::with_capacity(n_r);
    for ir in 0..n_r {
        let ring_area =
            std::f64::consts::PI * (r_edges[ir + 1].powi(2) - r_edges[ir].powi(2));
        let n_eq_sa = (ring_area / sa_area_cm2).max(1.0);
        let spec = if ir < blanket_start {
            ChannelSpec::try_fuel_pin(
                fissile,
                dz_m.clone(),
                16.0,
                None,
                10.0,
                PinGeometry::superphenix_mox(pin_shells.0, pin_shells.1),
                MoxFuelSpec::superphenix_ic(),
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::SchadModified,
                n_eq_sa,
                1.0,
            )
        } else {
            ChannelSpec::try_fuel_pin(
                blanket,
                dz_m.clone(),
                280.0,
                None,
                10.0,
                PinGeometry::superphenix_blanket(pin_shells.0, pin_shells.1),
                MoxFuelSpec::superphenix_blanket(),
                Clad316TiSpec::default(),
                GapModel::default(),
                NusseltModel::ConstantH(8.5e4),
                n_eq_sa,
                1.0,
            )
        }
        .map_err(|e| format!("transient ch {ir}: {e:?}"))?;
        let spec = match scales {
            Some(s) => spec
                .with_closure_scales(s)
                .map_err(|e| format!("transient ch {ir} closures: {e:?}"))?,
            None => spec,
        };
        ch_specs.push(spec);
    }
    // M8c replicas (closure multipliers given) compute temperatures past the solidus instead of
    // stopping on the melt alarm; the nominal fixtures keep the alarm.
    let mut th_cfg = th_cfg;
    if scales.is_some() {
        th_cfg.pin_cfg.check_melt = false;
    }
    let th_model = MultiChannelThModel::try_new(ch_specs, vec![], th_cfg)
        .map_err(|e| format!("transient TH model: {e:?}"))?;
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_r],
        mdot_core: KgPerS::new(1_400.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![1.0],
    };
    let mut cold_dens = Vec::with_capacity(n_r * n_z * 5);
    for c in 0..(n_r * n_z) {
        if (c % n_r) < blanket_start {
            cold_dens.extend_from_slice(&[0.0155, 0.0052, 0.008, 0.012, 0.0]);
        } else {
            cold_dens.extend_from_slice(&[0.0205, 0.0005, 0.008, 0.012, 0.0]);
        }
    }
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z)
        .map_err(|e| format!("transient mapper: {e:?}"))?;
    Ok((mesh, th_model, bc, cold_dens, mapper))
}

/// Distributes total thermal power `p_th_w` `[W]` uniformly by cell volume and maps it onto `TH` nodes.
pub(crate) fn volume_uniform_th_power(
    mesh: &RzMesh,
    mapper: &ThSpatialMapper,
    p_th_w: f64,
) -> Result<Vec<f64>, String> {
    let vols = mesh.cell_volumes();
    let v_tot: f64 = vols.iter().sum();
    let q_uniform = vec![p_th_w / v_tot.max(1.0e-12); vols.len()];
    mapper
        .neutronics_power_to_th(&q_uniform, vols)
        .map_err(|e| format!("uniform th power: {e:?}"))
}

/// Solves the coupled Anderson-Picard steady state (forward, adjoint, and `TH`) using `backend`.
/// Returns `(op, phi_normalized, adj_flux, k_eff, th_field)`.
#[allow(
    clippy::too_many_arguments,
    reason = "coupled steady-state helper takes mesh, TH model, BCs, densities, mapper, XS provider, power, tol, and backend"
)]
pub(crate) fn solve_coupled_steady_with_backend(
    mesh: &RzMesh,
    th_model: &MultiChannelThModel,
    bc: &CoreBoundaryInputs,
    cold_dens: &[f64],
    mapper: &ThSpatialMapper,
    xs_prov: &dyn CrossSectionProvider,
    p_th_w: f64,
    tol: &EigenTol,
    backend: &mut ComputeBackend,
) -> Result<(MultiGroupOperator, FluxVec, FluxVec, f64, ThField), String> {
    let precond = backend.precond_for_rz();
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond,
            ..EigenConfig::default()
        },
    );
    let n_nodes = mapper.n_channels * mapper.n_axial;
    let p_guess = volume_uniform_th_power(mesh, mapper, p_th_w)?;
    let th_init = th_model
        .solve_steady(&p_guess, bc)
        .map_err(|e| format!("init TH steady: {e:?}"))?;
    let t_eff_init: Vec<f64> = th_init.t_eff.iter().map(|v| v.get()).collect();
    let t_na_init: Vec<f64> = th_init.t_na.iter().map(|v| v.get()).collect();
    let aa = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa: 4,
        max_iters: 35,
        k_tol: 1.0e-12,
        t_eff_tol_k: 1.0e-8,
        t_na_tol_k: 1.0e-8,
        ..AndersonPicardConfig::default()
    });
    let steady_tol = EigenTol {
        k_tol: tol.k_tol.min(1.0e-12),
        flux_tol: tol.flux_tol.min(1.0e-11),
        fiss_tol: tol.fiss_tol.min(1.0e-11),
        inner_floor: tol.inner_floor.min(1.0e-13),
    };
    let mut coupler_th = th_init;
    let mut last_eig: Option<(FluxVec, f64)> = None;
    let backend_cell = RefCell::new(backend);
    let coupled = aa
        .solve(&t_eff_init, &t_na_init, |t_eff_th, t_na_th| {
            let mut dummy_th = coupler_th.clone();
            for i in 0..n_nodes {
                dummy_th.t_eff[i] = Kelvin::new(t_eff_th[i]);
                dummy_th.t_na[i] = Kelvin::new(t_na_th[i]);
            }
            let xs = xs_prov
                .evaluate_macro_xs(mesh, &dummy_th, cold_dens, &bc.z_cr)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let op = MultiGroupOperator::assemble(neut.mode, mesh, &xs, precond)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
            let (keff, flux, _) = backend_cell
                .borrow_mut()
                .solve_eigen_rz_op(&op, &neut, &steady_tol, guess)
                .map_err(atome_th::ThError::NonConverged)?;
            last_eig = Some((flux.clone(), keff));
            let phi = normalize_power(&op, &flux, p_th_w)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let (q_p, q_d) = op
                .cell_prompt_and_decay_power(&phi.0)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let q_cells: Vec<f64> = q_p.iter().zip(&q_d).map(|(&a, &b)| a + b).collect();
            let p_nodes = mapper.neutronics_power_to_th(&q_cells, mesh.cell_volumes())?;
            let th_next =
                th_model.solve_steady_with_guess(&p_nodes, bc, Some(&coupler_th))?;
            coupler_th = th_next.clone();
            Ok((keff, q_cells, th_next))
        })
        .map_err(|e| format!("coupled steady: {e:?}"))?;
    if !coupled.converged {
        return Err("coupled steady solver did not converge".to_string());
    }
    let backend_ref = backend_cell.into_inner();
    let xs = xs_prov
        .evaluate_macro_xs(mesh, &coupled.th, cold_dens, &bc.z_cr)
        .map_err(|e| format!("final xs: {e:?}"))?;
    let op0 =
        MultiGroupOperator::assemble(neut.mode, mesh, &xs, backend_ref.precond_for_rz())
            .map_err(|e| format!("final op: {e:?}"))?;
    let (k_fwd, flux_fwd, _) =
        backend_ref.solve_eigen_rz_op(&op0, &neut, &steady_tol, None)?;
    let (_, adj_flux, _) =
        backend_ref.solve_adjoint_rz_op(&op0, &neut, Some(k_fwd), &steady_tol)?;
    let phi0 =
        normalize_power(&op0, &flux_fwd, p_th_w).map_err(|e| format!("norm: {e:?}"))?;
    Ok((op0, phi0, adj_flux, k_fwd, coupled.th))
}

/// CPU convenience wrapper around `solve_coupled_steady_with_backend`.
#[allow(
    clippy::too_many_arguments,
    reason = "coupled steady-state helper takes mesh, TH model, BCs, densities, mapper, XS provider, power, and tol"
)]
pub(crate) fn solve_coupled_steady(
    mesh: &RzMesh,
    th_model: &MultiChannelThModel,
    bc: &CoreBoundaryInputs,
    cold_dens: &[f64],
    mapper: &ThSpatialMapper,
    xs_prov: &dyn CrossSectionProvider,
    p_th_w: f64,
    tol: &EigenTol,
) -> Result<(MultiGroupOperator, FluxVec, FluxVec, f64, ThField), String> {
    let mut cpu = ComputeBackend::Cpu;
    solve_coupled_steady_with_backend(
        mesh, th_model, bc, cold_dens, mapper, xs_prov, p_th_w, tol, &mut cpu,
    )
}

/// Bisects the control-rod `B10` density `[atom/b-cm]` to match `target_dollars` `[$]`.
/// Returns `(calibrated_b10_density, achieved_dollars)`.
pub(crate) fn calibrate_b10_for_dollars(
    mesh: &RzMesh,
    mapper: &ThSpatialMapper,
    cold_dens: &[f64],
    th_ref: &ThField,
    bundle: &NuclearDataBundle,
    zais: &[u32],
    target_dollars: f64,
) -> Result<(f64, f64), String> {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol::production();
    let eval_dollars = |b10_d: f64| -> Result<f64, String> {
        let xp = TransientXsProv {
            provider: BondarenkoXsProvider::new(bundle),
            mapper: mapper.clone(),
            zais: zais.to_vec(),
            n_r: mapper.n_channels,
            rod_b10_density: b10_d,
            rod_stroke_cm: 1.0,
        };
        let xs_in = xp
            .evaluate_macro_xs(mesh, th_ref, cold_dens, &[1.0])
            .map_err(|e| format!("xs_in: {e:?}"))?;
        let op_in = neut
            .assemble_system(mesh, &xs_in)
            .map_err(|e| format!("op_in: {e:?}"))?;
        let fwd_in = neut
            .solve_eigenvalue(&op_in, &tol)
            .map_err(|e| format!("fwd_in: {e:?}"))?;
        let adj_in = neut
            .solve_adjoint(&op_in, Some(fwd_in.keff), &tol)
            .map_err(|e| format!("adj_in: {e:?}"))?;
        let kin = compute_kinetics_params(&op_in, &fwd_in.flux, &adj_in.flux)
            .map_err(|e| format!("kinetics: {e:?}"))?;
        let xs_out = xp
            .evaluate_macro_xs(mesh, th_ref, cold_dens, &[0.0])
            .map_err(|e| format!("xs_out: {e:?}"))?;
        let op_out = neut
            .assemble_system(mesh, &xs_out)
            .map_err(|e| format!("op_out: {e:?}"))?;
        let fwd_out = neut
            .solve_eigenvalue(&op_out, &tol)
            .map_err(|e| format!("fwd_out: {e:?}"))?;
        let rho = 1.0 - fwd_in.keff / fwd_out.keff;
        Ok(rho / kin.beta_eff)
    };
    let (mut lo, mut hi) = (1.0e-5_f64, 5.0e-3_f64);
    for _ in 0..24 {
        let mid = f64::midpoint(lo, hi);
        if eval_dollars(mid)? < target_dollars {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = f64::midpoint(lo, hi);
    let achieved = eval_dollars(mid)?;
    Ok((mid, achieved))
}

/// Extracts a `TelemetryRow` snapshot (`k_eff`, `rho_pcm`, peak temperatures `[K]`, boiling margin `[K]`).
fn telemetry_row_from_state(st: &TransientState, z_cr_frac: f64) -> TelemetryRow {
    let t_f_max = st
        .th_field
        .t_fuel_max
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_c_max = st
        .th_field
        .t_clad_outer
        .iter()
        .map(|v| v.get())
        .fold(0.0, f64::max);
    let t_na_max = st.th_field.t_na.iter().map(|v| v.get()).fold(0.0, f64::max);
    let min_bm = st
        .th_field
        .boiling_margin
        .iter()
        .map(|v| v.get())
        .fold(f64::INFINITY, f64::min);
    let rho = st.prk_prev.rho;
    TelemetryRow {
        t_s: st.t_s,
        k_eff: 1.0 / (1.0 - rho),
        rho_pcm: rho * 1.0e5,
        power_rel: st.power_w / st.power_w_0,
        t_fuel_max_k: Some(t_f_max),
        t_clad_max_k: Some(t_c_max),
        t_na_max_k: Some(t_na_max),
        min_boil_margin_k: Some(min_bm),
        z_cr_cm: Some(z_cr_frac * 100.0),
    }
}

/// Advances 100 zero-perturbation steps with `PCQM` and Direct `BDF-2`, asserting power drift `< 1e-10`.
fn run_null_transient_gate(
    n_r: usize,
    n_z: usize,
    pin_shells: (usize, usize),
    bundle: &NuclearDataBundle,
    zais: &[u32],
) -> Result<(f64, f64), String> {
    let (mut mesh, th_model, mut bc, cold_dens, mapper) =
        build_transient_fixture_with_shells(
            n_r,
            n_z,
            pin_shells,
            ThModelConfig::verification(),
        )?;
    bc.z_cr[0] = 0.0;
    let xp = TransientXsProv {
        provider: BondarenkoXsProvider::new(bundle),
        mapper: mapper.clone(),
        zais: zais.to_vec(),
        n_r,
        rod_b10_density: 0.0,
        rod_stroke_cm: 1.0,
    };
    let (op0, phi0, adj0, k0, th0) = solve_coupled_steady(
        &mesh,
        &th_model,
        &bc,
        &cold_dens,
        &mapper,
        &xp,
        1.5e8,
        &EigenTol::verification(),
    )?;
    let state0 = TransientState::from_steady(
        &op0,
        &mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        cold_dens,
        true,
    )
    .map_err(|e| format!("null from_steady: {e:?}"))?;
    let mut cfg = TransientConfig::verification();
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(n_r, n_z));
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let (mut s_p, mut max_p) = (state0.clone(), 0.0_f64);
    let (mut s_b, mut max_b) = (state0, 0.0_f64);
    for _ in 0..100 {
        solver
            .step_pcqm(&neut, &mut mesh, &xp, &th_model, &bc, &mut s_p, 0.05)
            .map_err(|e| format!("null pcqm: {e:?}"))?;
        solver
            .step_direct_bdf(&neut, &mut mesh, &xp, &th_model, &bc, &mut s_b, 0.05, 2)
            .map_err(|e| format!("null bdf2: {e:?}"))?;
        max_p = max_p.max((s_p.p_amp - 1.0).abs());
        max_b = max_b.max((s_b.power_w / s_b.power_w_0 - 1.0).abs());
    }
    if max_p >= 1.0e-10 || max_b >= 1.0e-10 {
        return Err(format!(
            "null transient drift exceeded 1e-10 (pcqm={max_p:.3e}, bdf2={max_b:.3e})"
        ));
    }
    Ok((max_p, max_b))
}

// - structures section                                                               - //

/// Collected peak metrics and time-series curves from the `PCQM` vs. `BDF-2` rod-ejection comparison.
struct TransientRunCurves {
    peak_p_pcqm: f64,
    peak_p_bdf2: f64,
    energy_pcqm_j: f64,
    energy_bdf2_j: f64,
    pcqm_steps: usize,
    pcqm_rejects: usize,
    bdf2_steps: usize,
    t_fuel_max_k: f64,
    t_clad_max_k: f64,
    t_na_max_k: f64,
    min_boil_k: f64,
    beta_eff_pcm: f64,
    pcqm_pts: Vec<(f64, f64)>,
    bdf2_pts: Vec<(f64, f64)>,
    rho_pts: Vec<(f64, f64)>,
    tf_pts: Vec<(f64, f64)>,
    tc_pts: Vec<(f64, f64)>,
    tna_pts: Vec<(f64, f64)>,
}

// - functions section                                                                - //

/// Exports total power density `[W/cm^3]`, `t_fuel_eff_k`, and `t_na_k` `[K]` to the `PVD` time series.
fn export_rz_vtu_snap(
    pvd: &mut PvdSeriesWriter,
    mesh: &RzMesh,
    mapper: &ThSpatialMapper,
    xs_prov: &dyn CrossSectionProvider,
    st: &TransientState,
    z_cr: &[f64],
) -> Result<(), String> {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let xs = xs_prov
        .evaluate_macro_xs(mesh, &st.th_field, &st.n_dens, z_cr)
        .map_err(|e| format!("snap xs: {e:?}"))?;
    let op = neut
        .assemble_system(mesh, &xs)
        .map_err(|e| format!("snap op: {e:?}"))?;
    let (q_p, _) = op
        .cell_prompt_and_decay_power(&st.flux.0)
        .map_err(|e| format!("snap power: {e:?}"))?;
    let q_tot_w_cm3: Vec<f64> = q_p
        .iter()
        .zip(st.decay_power_src.iter())
        .zip(mesh.cell_volumes().iter())
        .map(|((&qp, &qd), &vol)| (qp + qd) / vol)
        .collect();
    let (t_eff_rz, t_na_rz, _) = mapper
        .th_to_neutronics_cells(&st.th_field)
        .map_err(|e| format!("snap map: {e:?}"))?;
    let geom = mesh.export_vtk_geometry();
    write_vtk_mesh(
        pvd,
        st.t_s,
        &geom,
        &[
            CellFieldView {
                name: "power_density_w_cm3",
                values: &q_tot_w_cm3,
            },
            CellFieldView {
                name: "t_fuel_eff_k",
                values: &t_eff_rz,
            },
            CellFieldView {
                name: "t_na_k",
                values: &t_na_rz,
            },
        ],
    )?;
    Ok(())
}

// - types section                                                                    - //

/// Result tuple `(peak_power_w, integrated_energy_j, time_ms_vs_rel_power)` for the Direct `BDF-2` leg.
type Bdf2LegResult = (f64, f64, Vec<(f64, f64)>);

// - functions section                                                                - //

/// Runs the fixed-step Direct `BDF-2` rod-ejection reference leg and writes `timeseries_bdf2.csv`.
#[allow(
    clippy::too_many_arguments,
    reason = "runs Direct BDF-2 reference leg and streams timeseries_bdf2.csv"
)]
fn run_bdf2_ejection_leg(
    out_dir: &Path,
    neut: &FvmNeutronicsSolver,
    solver: &FvmTransientSolver,
    mesh: &mut RzMesh,
    th_model: &MultiChannelThModel,
    bc_init: &CoreBoundaryInputs,
    xs_prov: &TransientXsProv<'_>,
    state0: &TransientState,
    t_ramp: f64,
    t_end: f64,
    bdf_steps: usize,
) -> Result<Bdf2LegResult, String> {
    let mut bdf_writer = TelemetryWriter::create(out_dir.join("timeseries_bdf2.csv"))
        .map_err(|e| format!("bdf2 csv: {e}"))?;
    let mut st_b = state0.clone();
    let mut bc_b = bc_init.clone();
    let dt_b = t_end / usize_to_f64(bdf_steps);
    let (mut peak_b, mut energy_b) = (st_b.power_w, 0.0_f64);
    let mut bdf2_pts = vec![(0.0, 1.0)];
    bdf_writer
        .write_row(&telemetry_row_from_state(&st_b, bc_b.z_cr[0]))
        .map_err(|e| format!("bdf2 row0: {e}"))?;
    for _ in 0..bdf_steps {
        bc_b.z_cr[0] = (1.0 - (st_b.t_s + dt_b) / t_ramp).clamp(0.0, 1.0);
        let p_prev = st_b.power_w;
        solver
            .step_direct_bdf(neut, mesh, xs_prov, th_model, &bc_b, &mut st_b, dt_b, 2)
            .map_err(|e| format!("ejection bdf2: {e:?}"))?;
        peak_b = peak_b.max(st_b.power_w);
        energy_b += f64::midpoint(p_prev, st_b.power_w) * dt_b;
        let row = telemetry_row_from_state(&st_b, bc_b.z_cr[0]);
        bdf_writer
            .write_row(&row)
            .map_err(|e| format!("bdf2 row: {e}"))?;
        bdf2_pts.push((st_b.t_s * 1.0e3, row.power_rel));
    }
    Ok((peak_b, energy_b, bdf2_pts))
}

/// Executes the adaptive `PCQM` and reference Direct `BDF-2` rod-ejection transients and collects curves.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "runs and compares PCQM vs Direct BDF-2 rod-ejection curves cleanly"
)]
fn run_rod_ejection_comparison(
    out_dir: &Path,
    mesh: &mut RzMesh,
    th_model: &MultiChannelThModel,
    bc_init: &CoreBoundaryInputs,
    mapper: &ThSpatialMapper,
    xs_prov: &TransientXsProv<'_>,
    state0: &TransientState,
    bdf_steps: usize,
    fast: bool,
    skip_vtk: bool,
) -> Result<TransientRunCurves, String> {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let mut cfg = TransientConfig::production();
    if fast {
        cfg.linear_tol = 1.0e-11;
        cfg.th_picard_tol_k = 1.0e-4;
        cfg.eta_tol = 5.0e-4;
        cfg.dt_pk_max_s = 5.0e-6;
    } else {
        cfg.linear_tol = 1.0e-12;
        cfg.th_picard_tol_k = 1.0e-6;
        cfg.eta_tol = 1.0e-4;
        cfg.dt_pk_max_s = 2.0e-6;
    }
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(mapper.n_channels, mapper.n_axial));
    let solver = FvmTransientSolver::new(cfg);

    let (t_ramp, t_end) = (1.0e-3_f64, 1.2e-2_f64);
    let (peak_b, energy_b, bdf2_pts) = run_bdf2_ejection_leg(
        out_dir, &neut, &solver, mesh, th_model, bc_init, xs_prov, state0, t_ramp, t_end,
        bdf_steps,
    )?;

    let mut pcqm_writer = TelemetryWriter::create(out_dir.join("timeseries.csv"))
        .map_err(|e| format!("pcqm csv: {e}"))?;
    let mut pvd = if skip_vtk {
        None
    } else {
        Some(
            PvdSeriesWriter::new(out_dir.join("rz"), "transient")
                .map_err(|e| format!("pvd: {e}"))?,
        )
    };
    let mut st_p = state0.clone();
    let mut bc_p = bc_init.clone();
    let row0 = telemetry_row_from_state(&st_p, bc_p.z_cr[0]);
    pcqm_writer
        .write_row(&row0)
        .map_err(|e| format!("pcqm row0: {e}"))?;
    if let Some(pvd_w) = pvd.as_mut() {
        export_rz_vtu_snap(pvd_w, mesh, mapper, xs_prov, &st_p, &bc_p.z_cr)?;
    }

    let (mut peak_p, mut energy_p) = (st_p.power_w, 0.0_f64);
    let (mut pcqm_steps, mut pcqm_rejects) = (0_usize, 0_usize);
    let (mut tf_max, mut tc_max, mut tna_max, mut min_bm) = (
        row0.t_fuel_max_k.unwrap_or(0.0),
        row0.t_clad_max_k.unwrap_or(0.0),
        row0.t_na_max_k.unwrap_or(0.0),
        row0.min_boil_margin_k.unwrap_or(f64::INFINITY),
    );
    let mut pcqm_pts = vec![(0.0, 1.0)];
    let mut rho_pts = vec![(0.0, row0.rho_pcm)];
    let mut tf_pts = vec![(0.0, tf_max)];
    let mut tc_pts = vec![(0.0, tc_max)];
    let mut tna_pts = vec![(0.0, tna_max)];

    let pcqm_dt_cap = if fast { 1.5e-5_f64 } else { 1.0e-5_f64 };
    let mut dt_next = pcqm_dt_cap;
    let mut next_snap_t = 1.0e-3_f64;
    while st_p.t_s < t_end - 1.0e-12 {
        let dt = dt_next.min(t_end - st_p.t_s).min(pcqm_dt_cap);
        bc_p.z_cr[0] = (1.0 - (st_p.t_s + dt) / t_ramp).clamp(0.0, 1.0);
        let p_prev = st_p.power_w;
        let stats = solver
            .step_pcqm(&neut, mesh, xs_prov, th_model, &bc_p, &mut st_p, dt)
            .map_err(|e| format!("ejection pcqm: {e:?}"))?;
        dt_next = stats.dt_next;
        pcqm_steps += 1;
        pcqm_rejects += stats.rejections;
        peak_p = peak_p.max(st_p.power_w);
        energy_p += f64::midpoint(p_prev, st_p.power_w) * stats.dt_used;

        let row = telemetry_row_from_state(&st_p, bc_p.z_cr[0]);
        pcqm_writer
            .write_row(&row)
            .map_err(|e| format!("pcqm row: {e}"))?;
        let t_ms = st_p.t_s * 1.0e3;
        pcqm_pts.push((t_ms, row.power_rel));
        rho_pts.push((t_ms, row.rho_pcm));
        let (tf, tc, tna, bm) = (
            row.t_fuel_max_k.unwrap_or(0.0),
            row.t_clad_max_k.unwrap_or(0.0),
            row.t_na_max_k.unwrap_or(0.0),
            row.min_boil_margin_k.unwrap_or(f64::INFINITY),
        );
        tf_max = tf_max.max(tf);
        tc_max = tc_max.max(tc);
        tna_max = tna_max.max(tna);
        min_bm = min_bm.min(bm);
        tf_pts.push((t_ms, tf));
        tc_pts.push((t_ms, tc));
        tna_pts.push((t_ms, tna));

        if st_p.t_s >= next_snap_t || st_p.t_s >= t_end - 1.0e-12 {
            if let Some(pvd_w) = pvd.as_mut() {
                export_rz_vtu_snap(pvd_w, mesh, mapper, xs_prov, &st_p, &bc_p.z_cr)?;
            }
            next_snap_t += 1.0e-3;
        }
    }

    Ok(TransientRunCurves {
        peak_p_pcqm: peak_p,
        peak_p_bdf2: peak_b,
        energy_pcqm_j: energy_p,
        energy_bdf2_j: energy_b,
        pcqm_steps,
        pcqm_rejects,
        bdf2_steps: bdf_steps,
        t_fuel_max_k: tf_max,
        t_clad_max_k: tc_max,
        t_na_max_k: tna_max,
        min_boil_k: min_bm,
        beta_eff_pcm: state0.prk_prev.beta_eff * 1.0e5,
        pcqm_pts,
        bdf2_pts,
        rho_pts,
        tf_pts,
        tc_pts,
        tna_pts,
    })
}

fn export_transient_charts(
    out_dir: &Path,
    c: &TransientRunCurves,
    skip_png: bool,
) -> Result<(), String> {
    write_multi_line_chart_styled_svg(
        &out_dir.join("power_pcqm_vs_bdf2.svg"),
        "Rod Ejection (+1.15 β_{eff}): PCQM vs Direct BDF-2",
        "Time [ms]",
        "Relative Power P(t) / P_{0} [-]",
        &[
            LineSeriesSpec {
                label: "PCQM (Radau IIA)",
                color: SERIES_COLORS[0],
                points: &c.pcqm_pts,
            },
            LineSeriesSpec {
                label: "Direct BDF-2",
                color: SERIES_COLORS[1],
                points: &c.bdf2_pts,
            },
        ],
        &[false, true],
    )
    .map_err(|e| format!("power_pcqm_vs_bdf2.svg: {e}"))?;

    let pcqm_log_pts: Vec<(f64, f64)> = c
        .pcqm_pts
        .iter()
        .map(|&(t, p)| (t, p.max(1.0e-12).log10()))
        .collect();
    let bdf2_log_pts: Vec<(f64, f64)> = c
        .bdf2_pts
        .iter()
        .map(|&(t, p)| (t, p.max(1.0e-12).log10()))
        .collect();
    write_multi_line_chart_styled_svg(
        &out_dir.join("power_log_pcqm_vs_bdf2.svg"),
        "Rod Ejection (+1.15 β_{eff}, Log Scale): PCQM vs BDF-2",
        "Time [ms]",
        "log_{10}(P(t) / P_{0}) [-]",
        &[
            LineSeriesSpec {
                label: "PCQM (Radau IIA)",
                color: SERIES_COLORS[0],
                points: &pcqm_log_pts,
            },
            LineSeriesSpec {
                label: "Direct BDF-2",
                color: SERIES_COLORS[1],
                points: &bdf2_log_pts,
            },
        ],
        &[false, true],
    )
    .map_err(|e| format!("power_log_pcqm_vs_bdf2.svg: {e}"))?;

    if !skip_png {
        write_line_chart_png(
            &out_dir.join("power_pcqm.png"),
            "Rod Ejection (+1.15 beta_eff) Power Excursion (PCQM)",
            "Time [ms]",
            "P(t) / P_{0} [-]",
            &c.pcqm_pts,
        )
        .map_err(|e| format!("power_pcqm.png: {e}"))?;
    }

    let t_end_ms = c.rho_pts.last().map_or(12.0, |&(t, _)| t);
    let beta_ref_pts = [(0.0, c.beta_eff_pcm), (t_end_ms, c.beta_eff_pcm)];
    write_multi_line_chart_styled_svg(
        &out_dir.join("reactivity_pcm.svg"),
        "Dynamic Reactivity ρ(t) (+1.15 β_{eff} Ejection)",
        "Time [ms]",
        "ρ(t) [pcm]",
        &[
            LineSeriesSpec {
                label: "ρ(t)",
                color: SERIES_COLORS[0],
                points: &c.rho_pts,
            },
            LineSeriesSpec {
                label: "1.00 β_{eff} (prompt critical)",
                color: SERIES_COLORS[1],
                points: &beta_ref_pts,
            },
        ],
        &[false, true],
    )
    .map_err(|e| format!("reactivity_pcm.svg: {e}"))?;

    write_multi_line_chart_styled_svg(
        &out_dir.join("peak_temps_k.svg"),
        "Peak Thermal Response (+1.15 β_{eff} Ejection)",
        "Time [ms]",
        "Peak Temperature [K]",
        &[
            LineSeriesSpec {
                label: "T_{fuel,max}",
                color: SERIES_COLORS[1],
                points: &c.tf_pts,
            },
            LineSeriesSpec {
                label: "T_{clad,max}",
                color: SERIES_COLORS[2],
                points: &c.tc_pts,
            },
            LineSeriesSpec {
                label: "T_{Na,max}",
                color: SERIES_COLORS[0],
                points: &c.tna_pts,
            },
        ],
        &[false, false, true],
    )
    .map_err(|e| format!("peak_temps_k.svg: {e}"))
}

#[allow(
    clippy::too_many_arguments,
    reason = "exports transient summary CSV, SVG/PNG charts, and CPU/GPU run_meta.csv"
)]
fn export_transient_charts_and_summary(
    out_dir: &Path,
    null_pcqm: f64,
    null_bdf2: f64,
    worth_dollars: f64,
    c: &TransientRunCurves,
    wall_dur: Duration,
    skip_png: bool,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64), String> {
    let peak_rel_err_pct = 100.0 * (c.peak_p_pcqm - c.peak_p_bdf2).abs() / c.peak_p_bdf2;
    let energy_rel_err_pct =
        100.0 * (c.energy_pcqm_j - c.energy_bdf2_j).abs() / c.energy_bdf2_j;
    let rho_peak_pcm = c
        .rho_pts
        .iter()
        .map(|&(_, r)| r)
        .fold(f64::NEG_INFINITY, f64::max);
    let rho_end_pcm = c.rho_pts.last().map_or(0.0, |&(_, r)| r);

    export_transient_charts(out_dir, c, skip_png)?;

    let mut f = fs::File::create(out_dir.join("transient_summary.csv"))
        .map_err(|e| format!("create transient_summary.csv: {e}"))?;
    writeln!(
        f,
        "null_max_p_drift_pcqm,null_max_p_drift_bdf2,rod_worth_dollars,peak_power_pcqm_w,peak_power_bdf2_w,peak_power_rel_err_pct,energy_pcqm_mj,energy_bdf2_mj,energy_rel_err_pct,pcqm_steps,pcqm_rejections,bdf2_steps,t_fuel_max_k,t_clad_max_k,t_na_max_k,min_boil_margin_k,wall_time_s,beta_eff_pcm,rho_peak_pcm,rho_end_pcm"
    )
    .and_then(|()| {
        writeln!(
            f,
            "{:.3e},{:.3e},{:.4},{:.6e},{:.6e},{:.4},{:.6e},{:.6e},{:.4},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{:.2},{:.2}",
            null_pcqm,
            null_bdf2,
            worth_dollars,
            c.peak_p_pcqm,
            c.peak_p_bdf2,
            peak_rel_err_pct,
            c.energy_pcqm_j * 1.0e-6,
            c.energy_bdf2_j * 1.0e-6,
            energy_rel_err_pct,
            c.pcqm_steps,
            c.pcqm_rejects,
            c.bdf2_steps,
            c.t_fuel_max_k,
            c.t_clad_max_k,
            c.t_na_max_k,
            c.min_boil_k,
            wall_dur.as_secs_f64(),
            c.beta_eff_pcm,
            rho_peak_pcm,
            rho_end_pcm,
        )
    })
    .map_err(|e| format!("write transient_summary.csv: {e}"))?;

    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "transient_demo",
        wall_dur,
        None,
        None,
    )?;

    Ok((peak_rel_err_pct, energy_rel_err_pct))
}

pub(crate) fn run_transient_demo_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64, f64), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create transient out_dir: {e}"))?;
    let t0 = Instant::now();
    let fast = prec.tier == PrecisionTier::Fast;
    let (bundle, zais) = build_transient_bundle("DEMO-M6-TRANSIENT")?;
    let (n_r, n_z) = (prec.trans_nr, prec.trans_nz);
    let pin_shells = prec.trans_pin_shells;
    let th_cfg = if fast {
        ThModelConfig::default()
    } else {
        ThModelConfig::verification()
    };

    let (null_pcqm, null_bdf2) =
        run_null_transient_gate(n_r, n_z, pin_shells, &bundle, &zais)?;

    let p_th_w = 4.0e7_f64;
    let (mut mesh, th_model, bc, cold_dens, mapper) =
        build_transient_fixture_with_shells(n_r, n_z, pin_shells, th_cfg)?;
    let p_ref = volume_uniform_th_power(&mesh, &mapper, p_th_w)?;
    let th_ref = th_model
        .solve_steady(&p_ref, &bc)
        .map_err(|e| format!("th_ref steady: {e:?}"))?;
    let (b10_cal, worth_dollars) = calibrate_b10_for_dollars(
        &mesh, &mapper, &cold_dens, &th_ref, &bundle, &zais, 1.15,
    )?;
    let xp = TransientXsProv {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper: mapper.clone(),
        zais,
        n_r,
        rod_b10_density: b10_cal,
        rod_stroke_cm: 1.0,
    };
    let (op0, phi0, adj0, k0, th0) = solve_coupled_steady_with_backend(
        &mesh,
        &th_model,
        &bc,
        &cold_dens,
        &mapper,
        &xp,
        p_th_w,
        &prec.eigen_tol,
        backend,
    )?;
    let state0 = TransientState::from_steady(
        &op0,
        &mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        cold_dens,
        true,
    )
    .map_err(|e| format!("ejection from_steady: {e:?}"))?;

    let bdf_steps = prec.trans_bdf2_steps;
    let curves = run_rod_ejection_comparison(
        out_dir,
        &mut mesh,
        &th_model,
        &bc,
        &mapper,
        &xp,
        &state0,
        bdf_steps,
        fast,
        prec.skip_vtk,
    )?;
    let wall_dur = t0.elapsed();
    let (peak_err_pct, energy_err_pct) = export_transient_charts_and_summary(
        out_dir,
        null_pcqm,
        null_bdf2,
        worth_dollars,
        &curves,
        wall_dur,
        prec.skip_vtk,
        backend,
    )?;
    if peak_err_pct >= 0.5 || energy_err_pct >= 0.2 {
        return Err(format!(
            "PCQM vs Direct BDF-2 mismatch: peak={peak_err_pct:.4}%, energy={energy_err_pct:.4}%"
        ));
    }
    Ok((peak_err_pct, energy_err_pct, null_pcqm))
}

pub(crate) fn run_transient_demo_with_scale(
    out_dir: &Path,
    fast: bool,
) -> Result<(f64, f64, f64), String> {
    let mut prec = if fast {
        SimPrecision::fast()
    } else {
        SimPrecision::standard()
    };
    if !fast {
        prec.eigen_tol = EigenTol::verification();
    }
    let mut backend = ComputeBackend::Cpu;
    run_transient_demo_with_config(out_dir, &prec, &mut backend)
}

/// Runs Milestone 6 coupled transient verification (`null-transient` + calibrated `$1.15`
/// rod-ejection PCQM vs Direct BDF-2) and exports CSVs, SVGs, PNG, and `ParaView` VTU/PVD files.
/// Returns `(peak_power_rel_err_pct, energy_rel_err_pct, null_max_p_drift_pcqm)`.
///
/// # Errors
/// Returns an error if solver convergence, verification tolerances, or file I/O fail.
pub fn run_transient_demo(out_dir: &Path) -> Result<(f64, f64, f64), String> {
    run_transient_demo_with_scale(out_dir, false)
}

// - structures section                                                               - //

/// Converged steady-state point `(keff, t_in_k, dt_core_k, power_w)` used to fit `KGH` coefficients.
#[derive(Clone, Copy)]
struct KghStatePoint {
    keff: f64,
    t_in_k: f64,
    dt_core_k: f64,
    power_w: f64,
}

/// Shared mesh, XS, `TH`, expansion, and solver context across `KGH` perturbation state points.
struct KghCtx<'a> {
    base_mesh: &'a RzMesh,
    pattern: &'a MeshSparsityPattern,
    regions: &'a [usize],
    z_edges_cold_cm: &'a [f64],
    n_r: usize,
    n_z: usize,
    rod_ring: usize,
    rod_b10_dens: f64,
    z_cr_0_cm: f64,
    f_na_cold: f64,
    eos: &'a SodiumFinkLeibowitz,
    provider: &'a BondarenkoXsProvider<'a>,
    zais: &'a [u32],
    th_model: &'a MultiChannelThModel,
    mapper: &'a ThSpatialMapper,
    exp_params: &'a ThermalExpansionParams,
    neut: &'a FvmNeutronicsSolver,
    tol: &'a EigenTol,
    th_tol: f64,
}

// - functions section                                                                - //

/// Computes the axial overlap fraction `[0, 1]` between cell `[z0_cm, z1_cm]` and an inserted control rod.
fn rod_axial_overlap_frac(
    z0_cm: f64,
    z1_cm: f64,
    z_cr_eff_cm: f64,
    h_tot_cm: f64,
) -> f64 {
    let dz = (z1_cm - z0_cm).max(1.0e-12);
    let rod_tip = h_tot_cm - z_cr_eff_cm.clamp(0.0, h_tot_cm);
    let hi = z1_cm.min(h_tot_cm);
    let lo = z0_cm.max(rod_tip);
    ((hi - lo) / dz).clamp(0.0, 1.0)
}

/// Packs Bondarenko-shielded cell macroscopic XS including axially expanded `B10` rod overlap.
fn pack_kgh_cell_macro_xs(
    ctx: &KghCtx<'_>,
    mesh: &RzMesh,
    t_eff_cells: &[f64],
    t_na_cells: &[f64],
    rho_na_cells: &[f64],
    strains: ExpansionStrains,
) -> Result<MacroXsField, SolverErr> {
    let (mut dens, mut temps) = build_th_cell_state(
        ctx.regions,
        t_eff_cells,
        t_na_cells,
        rho_na_cells,
        ctx.f_na_cold,
        (strains.eps_z, strains.eps_r),
    )?;
    let z_scale = 1.0 + strains.eps_z;
    let h_tot = *ctx.z_edges_cold_cm.last().unwrap_or(&100.0) * z_scale;
    let z_cr_eff = (ctx.z_cr_0_cm + strains.delta_z_cr_cm).clamp(0.0, h_tot);
    for (c, d) in dens.iter_mut().enumerate() {
        let ir = c % ctx.n_r;
        let iz = c / ctx.n_r;
        let overlap = if ir == ctx.rod_ring {
            rod_axial_overlap_frac(
                ctx.z_edges_cold_cm[iz] * z_scale,
                ctx.z_edges_cold_cm[iz + 1] * z_scale,
                z_cr_eff,
                h_tot,
            )
        } else {
            0.0
        };
        d.push(overlap * ctx.rod_b10_dens / ((1.0 + strains.eps_r).powi(2)));
        temps[c].push(t_na_cells[c]);
    }
    let mut xs = pack_th_cell_macro_xs(ctx.provider, mesh, ctx.zais, &dens, &temps)
        .map_err(SolverErr::InvalidInput)?;
    xs.delayed_groups = 8;
    Ok(xs)
}

/// Solves one coupled `TH`-neutronics steady-state point at `(t_in_k, mdot_kg_s, p_th_w)`.
fn run_kgh_point(
    ctx: &KghCtx<'_>,
    backend: Option<&RefCell<&mut ComputeBackend>>,
    t_in_k: f64,
    mdot_kg_s: f64,
    p_th_w: f64,
) -> Result<KghStatePoint, String> {
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(t_in_k); ctx.n_r],
        mdot_core: KgPerS::new(mdot_kg_s),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![ctx.z_cr_0_cm / 100.0],
    };
    let mut work_mesh = ctx.base_mesh.clone();
    let t_tol = (ctx.th_tol * 100.0).clamp(1.0e-6, 1.0e-4);
    let coupler = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa: 4,
        beta_aa: 1.0,
        max_iters: 40,
        k_tol: ctx.tol.k_tol.clamp(1.0e-12, 1.0e-10),
        power_rel_tol: 1.0e-9,
        t_eff_tol_k: t_tol,
        t_na_tol_k: t_tol,
        t_eff_ref_k: 1200.0,
        t_na_ref_k: 750.0,
    });
    let init_t = vec![t_in_k; ctx.n_r * ctx.n_z];
    let mut last_eig: Option<(FluxVec, f64)> = None;
    let mut last_th: Option<ThField> = None;
    let sol = coupler
        .solve(&init_t, &init_t, |t_eff_th, t_na_th| {
            let mut rho_na_th = Vec::with_capacity(t_na_th.len());
            for &tn in t_na_th {
                rho_na_th.push(ctx.eos.density(Kelvin::new(tn), bc.p_out)?);
            }
            let dummy_th = ThField::from_bulk(
                t_eff_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                t_na_th.iter().copied().map(Kelvin::new).collect(),
                rho_na_th,
                vec![bc.p_out; t_na_th.len()],
                vec![KgPerS::new(mdot_kg_s / usize_to_f64(ctx.n_r)); ctx.n_r],
                vec![Kelvin::new(400.0); t_na_th.len()],
            );
            let (t_eff_c, t_na_c, rho_na_c) =
                ctx.mapper.th_to_neutronics_cells(&dummy_th)?;
            let t_fuel_bar =
                t_eff_th.iter().copied().sum::<f64>() / usize_to_f64(t_eff_th.len());
            let t_out_bar = (0..ctx.n_r)
                .map(|c| t_na_th[c * ctx.n_z + ctx.n_z - 1])
                .sum::<f64>()
                / usize_to_f64(ctx.n_r);
            let lag = StructuralLagState::steady_equilibrium(t_in_k, t_out_bar);
            let strains = ExpansionStrains::evaluate(
                t_fuel_bar,
                t_out_bar,
                t_out_bar,
                &lag,
                ctx.exp_params,
            )?;

            work_mesh.clone_from(ctx.base_mesh);
            work_mesh.apply_expansion(strains.eps_r, &vec![strains.eps_z; ctx.n_z])?;
            let xs = pack_kgh_cell_macro_xs(
                ctx, &work_mesh, &t_eff_c, &t_na_c, &rho_na_c, strains,
            )?;
            let op = MultiGroupOperator::assemble_with_pattern(
                ctx.neut.mode,
                &work_mesh,
                &xs,
                ctx.neut.config.precond,
                ctx.pattern,
            )
            .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let guess = last_eig.as_ref().map(|(f, k)| (f, *k));
            let (keff, flux) = if let Some(b) = backend {
                let (k, f, _) = b
                    .borrow_mut()
                    .solve_eigen_rz_op(&op, ctx.neut, ctx.tol, guess)
                    .map_err(atome_th::ThError::NonConverged)?;
                (k, f)
            } else {
                let eig = ctx
                    .neut
                    .solve_eigenvalue_with_guess(&op, ctx.tol, guess)
                    .map_err(|e| atome_th::ThError::NonConverged(e.to_string()))?;
                (eig.keff, eig.flux)
            };
            last_eig = Some((flux.clone(), keff));
            let phi = normalize_power(&op, &flux, p_th_w)
                .map_err(|e| atome_th::ThError::InvalidInput(e.to_string()))?;
            let q_cells = extract_th_q_cells(&op, &phi.0);
            let p_nodes = ctx
                .mapper
                .neutronics_power_to_th(&q_cells, work_mesh.cell_volumes())?;
            let th =
                ctx.th_model
                    .solve_steady_with_guess(&p_nodes, &bc, last_th.as_ref())?;
            last_th = Some(th.clone());
            Ok((keff, q_cells, th))
        })
        .map_err(|e| format!("kgh point steady: {e:?}"))?;
    if !sol.converged {
        return Err("kgh point failed to converge".to_string());
    }
    let tot_m: f64 = sol.th.mdot_ch.iter().map(|m| m.get()).sum();
    let t_out_w = (0..ctx.n_r)
        .map(|c| sol.th.mdot_ch[c].get() * sol.th.t_na[c * ctx.n_z + ctx.n_z - 1].get())
        .sum::<f64>()
        / tot_m;
    Ok(KghStatePoint {
        keff: sol.k_eff,
        t_in_k,
        dt_core_k: t_out_w - t_in_k,
        power_w: p_th_w,
    })
}

/// Solves a 3x3 linear system using Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], String> {
    for col in 0..3 {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > piv_val {
                piv_val = row[col].abs();
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1.0e-18 {
            return Err(format!("singular 3x3 KGH matrix at col {col}: {piv_val}"));
        }
        a.swap(col, piv_row);
        b.swap(col, piv_row);
        let diag = a[col][col];
        let (piv_row_vals, b_piv) = (a[col], b[col]);
        for (row, rhs_r) in a.iter_mut().zip(b.iter_mut()).skip(col + 1) {
            let f = row[col] / diag;
            row[col] = 0.0;
            for (dst, &src) in row.iter_mut().zip(piv_row_vals.iter()).skip(col + 1) {
                *dst -= f * src;
            }
            *rhs_r -= f * b_piv;
        }
    }
    let mut x = [0.0_f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for c in (r + 1)..3 {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Ok(x)
}

#[allow(
    clippy::too_many_lines,
    reason = "KGH benchmark driver slightly exceeds 120 lines after 80-col wrapping"
)]
pub(crate) fn run_kgh_bench_with_config(
    out_dir: &Path,
    prec: &SimPrecision,
    backend: &mut ComputeBackend,
) -> Result<(f64, f64, f64), String> {
    backend.begin_stage();
    fs::create_dir_all(out_dir).map_err(|e| format!("create kgh out_dir: {e}"))?;
    let t0 = Instant::now();
    let spec = ThScaleSpec {
        n_ic: prec.th_rings.0,
        n_oc: prec.th_rings.1,
        n_rb: prec.th_rings.2,
        n_z: prec.th_nz,
        n_fuel_shells: prec.th_pin_shells.0,
        n_clad_shells: prec.th_pin_shells.1,
        show_cell_edges: prec.tier == PrecisionTier::Fast,
    };
    let th_mesh = build_th_demo_mesh_with_spec(spec)?;
    let (n_r, n_z) = (th_mesh.r_edges.len() - 1, th_mesh.z_edges.len() - 1);
    let dz_m: Vec<f64> = th_mesh
        .z_edges
        .windows(2)
        .map(|w| (w[1] - w[0]) * 1.0e-2)
        .collect();
    let (ch_specs, _) = build_th_demo_channels_with_spec(
        &th_mesh.r_edges,
        &th_mesh.ring_regs,
        &dz_m,
        spec,
    )?;
    let th_model =
        MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::verification())
            .map_err(|e| format!("kgh th_model: {e:?}"))?;
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z)
        .map_err(|e| format!("kgh mapper: {e:?}"))?;
    let (bundle, zais) = build_transient_bundle("KGH-BENCH-M6")?;
    let provider = BondarenkoXsProvider::new(&bundle);
    let neut = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            precond: backend.precond_for_rz(),
            ..EigenConfig::default()
        },
    );
    let pattern = MeshSparsityPattern::build(&th_mesh.mesh)
        .map_err(|e| format!("kgh pattern: {e:?}"))?;
    let exp_params = ThermalExpansionParams::superphenix();
    let ctx = KghCtx {
        base_mesh: &th_mesh.mesh,
        pattern: &pattern,
        regions: &th_mesh.regions,
        z_edges_cold_cm: &th_mesh.z_edges,
        n_r,
        n_z,
        rod_ring: 1,
        rod_b10_dens: 1.5e-5,
        z_cr_0_cm: 50.0,
        f_na_cold: 0.36,
        eos: &SodiumFinkLeibowitz,
        provider: &provider,
        zais: &zais,
        th_model: &th_model,
        mapper: &mapper,
        exp_params: &exp_params,
        neut: &neut,
        tol: &prec.eigen_tol,
        th_tol: prec.th_tol,
    };

    let (t_in0, mdot0, p0) = (668.15_f64, 5_300.0_f64, 1.0e9_f64);
    let specs = [
        (t_in0, mdot0, p0),
        (t_in0 + 10.0, mdot0, p0),
        (t_in0, mdot0 * 0.90, p0),
        (t_in0, mdot0 * 1.05, p0 * 1.05),
    ];
    let solved: Vec<KghStatePoint> = if backend.is_cuda() {
        let cell = RefCell::new(&mut *backend);
        let mut pts = Vec::with_capacity(4);
        for &(t_in, mdot, p) in &specs {
            pts.push(run_kgh_point(&ctx, Some(&cell), t_in, mdot, p)?);
        }
        pts
    } else {
        specs
            .par_iter()
            .map(|&(t_in, mdot, p)| run_kgh_point(&ctx, None, t_in, mdot, p))
            .collect::<Result<_, String>>()?
    };
    let [pt0, pts @ ..]: [KghStatePoint; 4] = solved
        .try_into()
        .map_err(|_| "kgh: expected four solved states".to_string())?;
    let mut mat = [[0.0_f64; 3]; 3];
    let mut rhs = [0.0_f64; 3];
    for i in 0..3 {
        mat[i][0] = pts[i].t_in_k - pt0.t_in_k;
        mat[i][1] = pts[i].dt_core_k - pt0.dt_core_k;
        mat[i][2] = 100.0 * (pts[i].power_w - pt0.power_w) / pt0.power_w;
        rhs[i] = 1.0e5 * (1.0 / pt0.keff - 1.0 / pts[i].keff);
    }
    let coeffs = solve_3x3(mat, rhs)?;
    let (k_c, g_c, h_c) = (coeffs[0], coeffs[1], coeffs[2]);
    let dur = t0.elapsed();

    let mut f = fs::File::create(out_dir.join("kgh_summary.csv"))
        .map_err(|e| format!("create kgh_summary.csv: {e}"))?;
    writeln!(
        f,
        "k_pcm_per_k,g_pcm_per_k,h_pcm_per_pct,spx_ref_k_pcm_per_k,spx_ref_g_pcm_per_k,spx_ref_h_pcm_per_pct,k0_nominal,dt_core_nominal_k,p_nominal_mw,drho_tin_pcm,drho_dt_pcm,drho_p_pcm,wall_time_s"
    )
    .and_then(|()| {
        writeln!(
            f,
            "{:.4},{:.4},{:.4},-1.4100,-1.2000,-3.1000,{:.8},{:.3},{:.2},{:.3},{:.3},{:.3},{:.3}",
            k_c,
            g_c,
            h_c,
            pt0.keff,
            pt0.dt_core_k,
            pt0.power_w * 1.0e-6,
            rhs[0],
            rhs[1],
            rhs[2],
            dur.as_secs_f64(),
        )
    })
    .map_err(|e| format!("write kgh_summary.csv: {e}"))?;

    backend.write_stage_run_meta(
        &out_dir.join("run_meta.csv"),
        "kgh_bench",
        dur,
        None,
        None,
    )?;

    Ok((k_c, g_c, h_c))
}

pub(crate) fn run_kgh_bench_with_scale(
    out_dir: &Path,
    scale: DemoScale,
) -> Result<(f64, f64, f64), String> {
    let mut prec = match scale {
        DemoScale::Fast => SimPrecision::fast(),
        DemoScale::Fine => SimPrecision::standard(),
    };
    if scale == DemoScale::Fast {
        prec.eigen_tol = EigenTol::production();
    }
    let mut backend = ComputeBackend::Cpu;
    run_kgh_bench_with_config(out_dir, &prec, &mut backend)
}

/// Runs the 3-perturbation KGH stationary feedback verification (`dT_in`, `d(Delta T_c)`, `dP`)
/// and exports `kgh_summary.csv` and `run_meta.csv` against Superphénix reference `(-1.41, -1.2, -3.1)`.
/// Returns `(k_pcm_per_k, g_pcm_per_k, h_pcm_per_pct)`.
///
/// # Errors
/// Returns an error if steady coupled convergence, linear solve, or CSV writing fails.
pub fn run_kgh_bench(out_dir: &Path) -> Result<(f64, f64, f64), String> {
    run_kgh_bench_with_scale(out_dir, DemoScale::Fine)
}
