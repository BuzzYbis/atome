#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test assertions unwrap validated test fixtures"
)]

//! Milestone 6 Coupled Neutronics-TH Transient Verification Tests (`ATOME-SPEC-02` Ch. 3 & Ch. 7):
//! - Coupled Verification-mode null-transient conservation (`< 1e-10` over 100 steps) with PCQM
//!   and Direct BDF-2 + `MultiChannelThModel` + `BondarenkoXsProvider` + 23-group ANS-5.1 decay heat;
//! - Calibrated `$1.15` super-prompt-critical rod-ejection cross-check (`< 0.5%` peak power,
//!   `< 0.2%` integrated energy between PCQM and Direct BDF-2);
//! - Coupled space-time MMS convergence: `O(h^2, dt^2)` in the conduction-dominated / zero-flow
//!   Crank-Nicolson pin + Direct BDF-2 limit, and `O(h, dt)` with flowing upwind Backward Euler Na.

use atome_th::ThError;
use std::f64::consts::PI;

use atome_data::{
    CoreBoundaryInputs, CsrMatrixF64, DecayBranching, DecayHeatMetadata, EigenTol,
    EscapeXsMetadata, FissionYields, FluxVec, Kelvin, KgPerS, MacroXsField, Manifest,
    NuclearDataBundle, NuclideData, Pascal, ThField, ThermalHydraulicsModel,
    TransmutationBranching, encode_strictly_ascending_f64_keys,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
use atome_neutronics::{
    BondarenkoXsProvider, CrossSectionProvider, EigenConfig, FvmNeutronicsSolver,
    FvmTransientSolver, IrradiationHistory, NeutronicsOperator, TransientConfig,
    TransientSolver, TransientState, TransportMode, normalize_power,
};
use atome_th::{
    AndersonPicardConfig, AndersonPicardCoupler, BundleGeometry, ChannelSpec,
    Clad316TiSpec, GapModel, MoxFuelSpec, MultiChannelThModel, NusseltModel, PinGeometry,
    PinSolverConfig, RadialMesh, SodiumFinkLeibowitz, ThModelConfig, ThSpatialMapper,
    solve_pin_steady, solve_pin_step,
};

fn uniform_edges(max_cm: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| usize_to_f64(i) * max_cm / usize_to_f64(n))
        .collect()
}

fn jeff8_lambdas() -> Vec<f64> {
    vec![
        0.01246, 0.02829, 0.04252, 0.13304, 0.29247, 0.66649, 1.63478, 3.55460,
    ]
}

fn make_2g_sfr_nuclide(
    zai: u32,
    mass: f64,
    sig_c: [f64; 2],
    sig_f: [f64; 2],
    nu: [f64; 2],
    scatter_cols: ([f64; 2], [f64; 2]),
    kappa_capt_grid: (f64, [f64; 4]),
) -> NuclideData {
    let (s0_col0, s0_col1) = scatter_cols;
    let (kappa_tot_j, capt_f_grid) = kappa_capt_grid;
    let (n_rx, n_ss, g, idel) = (9_usize, 5_usize, 2_usize, 8_usize);
    let mut f_factors = Vec::with_capacity(n_ss * 2 * 2 * g);
    for _rx in 0..n_ss {
        for t in 0..2 {
            for s in 0..2 {
                for grp in 0..g {
                    f_factors.push(if grp == 1 {
                        capt_f_grid[t * 2 + s]
                    } else {
                        1.0
                    });
                }
            }
        }
    }
    let sig_a = [sig_c[0] + sig_f[0], sig_c[1] + sig_f[1]];
    let s0_diag = [s0_col0[0], s0_col1[1]];
    let sig_t = [sig_a[0] + s0_col0[0] + s0_col0[1], sig_a[1] + s0_diag[1]];
    let mut sigma_inf = vec![0.0_f64; n_rx * g];
    for grp in 0..g {
        sigma_inf[grp] = sig_t[grp];
        sigma_inf[g + grp] = sig_a[grp];
        sigma_inf[2 * g + grp] = sig_c[grp];
        sigma_inf[3 * g + grp] = sig_f[grp];
        sigma_inf[7 * g + grp] = nu[grp] * sig_f[grp];
        sigma_inf[8 * g + grp] = sig_a[grp];
    }
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![s0_diag[0], s0_col0[1], s0_col1[1]],
    };
    let s1 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 2],
        indices: vec![0, 1],
        values: vec![0.15 * s0_diag[0], 0.10 * s0_diag[1]],
    };
    let beta_tot = 0.003_707_f64;
    let beta_weights = [0.032, 0.166, 0.161, 0.219, 0.180, 0.130, 0.082, 0.030];
    let mut chi_delayed = Vec::with_capacity(idel * g);
    let mut nu_delayed = Vec::with_capacity(idel * g);
    for &bw in &beta_weights {
        chi_delayed.extend_from_slice(&[0.68, 0.32]);
        nu_delayed.extend_from_slice(&[beta_tot * bw * nu[0], beta_tot * bw * nu[1]]);
    }
    NuclideData {
        zai,
        atomic_mass_amu: mass,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: 0.935 * kappa_tot_j,
        kappa_decay_j: 0.065 * kappa_tot_j,
        kappa_capture_j: 1.0e-12,
        sigma_inf,
        f_factors,
        scatter_l: vec![s0, s1],
        chi_prompt: vec![0.82, 0.18],
        chi_delayed,
        nu_prompt: vec![(1.0 - beta_tot) * nu[0], (1.0 - beta_tot) * nu[1]],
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

fn m6_sfr_nuclides() -> Vec<NuclideData> {
    let u238 = make_2g_sfr_nuclide(
        922_380,
        238.05,
        [0.05, 0.36],
        [0.42, 0.0],
        [2.75, 0.0],
        ([4.8, 0.38], [0.0, 6.2]),
        (3.25e-11, [1.00, 1.02, 1.32, 1.26]),
    );
    let pu239 = make_2g_sfr_nuclide(
        942_390,
        239.05,
        [0.04, 0.38],
        [1.92, 1.80],
        [3.12, 2.94],
        ([4.4, 0.24], [0.0, 6.1]),
        (3.32e-11, [1.0, 1.0, 1.0, 1.0]),
    );
    let na23 = make_2g_sfr_nuclide(
        110_230,
        22.99,
        [0.0005, 0.0018],
        [0.0, 0.0],
        [0.0, 0.0],
        ([2.4, 0.28], [0.0, 3.8]),
        (0.0, [1.0, 1.0, 1.0, 1.0]),
    );
    let fe56 = make_2g_sfr_nuclide(
        260_560,
        55.93,
        [0.004, 0.012],
        [0.0, 0.0],
        [0.0, 0.0],
        ([2.9, 0.22], [0.0, 4.3]),
        (0.0, [1.0, 1.0, 1.0, 1.0]),
    );
    let b10 = make_2g_sfr_nuclide(
        50_100,
        10.01,
        [0.40, 2.80],
        [0.0, 0.0],
        [0.0, 0.0],
        ([2.1, 0.05], [0.0, 2.5]),
        (0.0, [1.0, 1.0, 1.0, 1.0]),
    );
    vec![u238, pu239, na23, fe56, b10]
}

fn build_m6_coupled_bundle(
    inv_vel_pair: [f64; 2],
) -> Result<(NuclearDataBundle, Vec<u32>), ThError> {
    let temps = vec![600.0_f64, 1500.0];
    let sqrt_t: Vec<f64> = temps.iter().map(|t| t.sqrt()).collect();
    let sqrt_t_keys = encode_strictly_ascending_f64_keys(&sqrt_t, "sqrt_t")?;
    let s0_grid = vec![10.0_f64, 1000.0];
    let ln_s0: Vec<f64> = s0_grid.iter().map(|s| s.ln()).collect();
    let ln_s0_keys = encode_strictly_ascending_f64_keys(&ln_s0, "ln_s0")?;

    let rx_names = [
        "total",
        "absorption",
        "capture",
        "fission",
        "n2n",
        "np",
        "nalpha",
        "nu_fission",
        "dest",
    ]
    .iter()
    .map(ToString::to_string)
    .collect();
    let rx_ss_names = ["total", "capture", "fission", "elastic", "p1_transport"]
        .iter()
        .map(ToString::to_string)
        .collect();

    let zais = vec![922_380, 942_390, 110_230, 260_560, 50_100];
    let manifest = Manifest {
        schema_version: "1.0.0".to_string(),
        library_id: "M6-COUPLED".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "0".repeat(64),
        njoy_version: "2016.78".to_string(),
        openmc_version: "0.15.0".to_string(),
        hdf5_version: "2.3.0".to_string(),
        energy_bounds_ev: vec![1.0e7, 5.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 8,
        delayed_lambda_s_inv: jeff8_lambdas(),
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
        region_ids: vec!["core".to_string(), "blanket".to_string()],
        rx_names,
        rx_ss_names,
        nuclide_zais: zais.clone(),
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        vec![
            inv_vel_pair[0],
            inv_vel_pair[1],
            inv_vel_pair[0],
            inv_vel_pair[1],
        ],
        EscapeXsMetadata {
            bell_factor: 1.2,
            mean_chord_cm: vec![0.6, 0.9],
            dancoff: vec![0.3, 0.3, 0.2, 0.2],
            sigma_e_cm_inv: vec![1.2, 1.2, 0.8, 0.8],
        },
        DecayHeatMetadata::ans51_default_23(),
        None,
        m6_sfr_nuclides(),
    )?;
    Ok((bundle, zais))
}

struct BundleCoupledXsProvider<'a> {
    provider: BondarenkoXsProvider<'a>,
    mapper: ThSpatialMapper,
    zais: Vec<u32>,
    n_r: usize,
    rod_b10_density: f64,
    rod_ring_count: usize,
}

impl CrossSectionProvider for BundleCoupledXsProvider<'_> {
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        n_dens: &[f64],
        z_cr_eff: &[f64],
    ) -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let idel = 8_usize;
        let n_nuc = self.zais.len();
        let (t_eff_cells, t_na_cells, rho_na_cells) =
            self.mapper.th_to_neutronics_cells(th).map_err(|e| {
                atome_neutronics::NeutronicsError::InvalidInput(e.to_string())
            })?;
        let rod_frac = z_cr_eff.first().copied().unwrap_or(0.0).clamp(0.0, 2.0);

        let mut sig_t = Vec::with_capacity(nc * ng);
        let mut sig_tr = Vec::with_capacity(nc * ng);
        let mut sig_t2 = Vec::with_capacity(nc * ng);
        let mut d0 = Vec::with_capacity(nc * ng);
        let mut d2 = Vec::with_capacity(nc * ng);
        let mut sig_a = Vec::with_capacity(nc * ng);
        let mut nu_sig_f = Vec::with_capacity(nc * ng);
        let mut kappa_prompt_sig_f = Vec::with_capacity(nc * ng);
        let mut kappa_decay_sig_f = Vec::with_capacity(nc * ng);
        let mut chi = Vec::with_capacity(nc * ng);
        let mut chi_p = Vec::with_capacity(nc * ng);
        let mut chi_d = Vec::with_capacity(nc * idel * ng);
        let mut beta_i = Vec::with_capacity(nc * idel);
        let mut inv_vel = Vec::with_capacity(nc * ng);
        let mut sig_s0_cells = Vec::with_capacity(nc);

        let mut dens_c = [0.0_f64; 5];
        let mut temps_c = [0.0_f64; 5];
        for c in 0..nc {
            let ir = c % self.n_r;
            let reg = mesh.cell_regions()[c];
            let base = c * n_nuc;
            let n_na =
                SodiumFinkLeibowitz::atom_density_b_cm(rho_na_cells[c]).map_err(|e| {
                    atome_neutronics::NeutronicsError::InvalidInput(e.to_string())
                })? * 0.36;
            dens_c[0] = n_dens[base];
            dens_c[1] = n_dens[base + 1];
            dens_c[2] = n_na;
            dens_c[3] = n_dens[base + 3];
            dens_c[4] = if ir < self.rod_ring_count {
                rod_frac * self.rod_b10_density
            } else {
                0.0
            };
            temps_c[0] = t_eff_cells[c];
            temps_c[1] = t_eff_cells[c];
            temps_c[2] = t_na_cells[c];
            temps_c[3] = t_na_cells[c];
            temps_c[4] = t_na_cells[c];

            let cx = self
                .provider
                .evaluate_cell_macro_xs(reg, &self.zais, &dens_c, &temps_c, None)?;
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
            n_groups: ng,
            delayed_groups: idel,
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
}

fn rz_cell_to_th_map(n_r: usize, n_z: usize) -> Vec<usize> {
    (0..n_r * n_z)
        .map(|c| {
            let ir = c % n_r;
            let iz = c / n_r;
            ir * n_z + iz
        })
        .collect()
}

fn build_rz_mox_channels(r_edges: &[f64], dz_m: &[f64]) -> Vec<ChannelSpec> {
    let n_r = r_edges.len() - 1;
    let fissile = BundleGeometry::superphenix_fissile();
    let blanket = BundleGeometry::superphenix_blanket();
    let sa_area_cm2 = 0.5 * 3.0_f64.sqrt() * 17.99 * 17.99;
    let mut ch_specs = Vec::with_capacity(n_r);
    for ir in 0..n_r {
        let ring_area = PI * (r_edges[ir + 1].powi(2) - r_edges[ir].powi(2));
        let n_eq_sa = (ring_area / sa_area_cm2).max(1.0);
        if ir + 1 < n_r {
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    fissile,
                    dz_m.to_vec(),
                    16.0,
                    None,
                    10.0,
                    PinGeometry::superphenix_mox(12, 4),
                    MoxFuelSpec::superphenix_ic(),
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::SchadModified,
                    n_eq_sa,
                    1.0,
                )
                .unwrap(),
            );
        } else {
            ch_specs.push(
                ChannelSpec::try_fuel_pin(
                    blanket,
                    dz_m.to_vec(),
                    280.0,
                    None,
                    10.0,
                    PinGeometry::superphenix_blanket(12, 4),
                    MoxFuelSpec::superphenix_blanket(),
                    Clad316TiSpec::default(),
                    GapModel::default(),
                    NusseltModel::ConstantH(8.5e4),
                    n_eq_sa,
                    1.0,
                )
                .unwrap(),
            );
        }
    }
    ch_specs
}

fn build_cold_cell_dens(mesh: &RzMesh, n_r: usize) -> Vec<f64> {
    let nc = mesh.num_cells();
    let mut dens = Vec::with_capacity(nc * 5);
    for c in 0..nc {
        let ir = c % n_r;
        if ir + 1 < n_r {
            dens.extend_from_slice(&[0.0155, 0.0052, 0.008, 0.012, 0.0]);
        } else {
            dens.extend_from_slice(&[0.0205, 0.0005, 0.008, 0.012, 0.0]);
        }
    }
    dens
}

struct CoupledCoreFixture {
    mesh: RzMesh,
    th_model: MultiChannelThModel,
    bc: CoreBoundaryInputs,
    cold_dens: Vec<f64>,
    mapper: ThSpatialMapper,
    n_r: usize,
    n_z: usize,
}

fn setup_coupled_rz_fixture(
    p_th_w: f64,
    b10_dens: f64,
    z_cr_init: f64,
    th_cfg: ThModelConfig,
) -> (CoupledCoreFixture, NuclearDataBundle, Vec<u32>) {
    let n_r = 4_usize;
    let n_z = 6_usize;
    let r_edges = vec![0.0_f64, 22.0, 44.0, 66.0, 88.0];
    let z_edges = uniform_edges(100.0, n_z);
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        for ir in 0..n_r {
            regions.push(usize::from(ir + 1 == n_r));
        }
    }
    let mesh = RzMesh::new(
        r_edges.clone(),
        z_edges,
        regions,
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let ch_specs = build_rz_mox_channels(&r_edges, &dz_m);
    let th_model = MultiChannelThModel::try_new(ch_specs, vec![], th_cfg).unwrap();
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_r],
        mdot_core: KgPerS::new(1_400.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![z_cr_init],
    };
    let cold_dens = build_cold_cell_dens(&mesh, n_r);
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z).unwrap();
    let (bundle, zais) = build_m6_coupled_bundle([1.2e-9, 1.2e-8]).unwrap();
    let _ = (p_th_w, b10_dens);
    (
        CoupledCoreFixture {
            mesh,
            th_model,
            bc,
            cold_dens,
            mapper,
            n_r,
            n_z,
        },
        bundle,
        zais,
    )
}

fn solve_coupled_steady_state(
    fix: &CoupledCoreFixture,
    xs_prov: &BundleCoupledXsProvider<'_>,
    p_th_w: f64,
    tol: &EigenTol,
) -> (
    atome_neutronics::MultiGroupOperator,
    FluxVec,
    FluxVec,
    f64,
    ThField,
) {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let n_nodes = fix.n_r * fix.n_z;
    let p_guess = vec![p_th_w / usize_to_f64(n_nodes); n_nodes];
    let mut th_cur = fix.th_model.solve_steady(&p_guess, &fix.bc).unwrap();
    let t_eff_init: Vec<f64> = th_cur.t_eff.iter().map(|v| v.get()).collect();
    let t_na_init: Vec<f64> = th_cur.t_na.iter().map(|v| v.get()).collect();
    let aa = AndersonPicardCoupler::new(AndersonPicardConfig {
        m_aa: 4,
        max_iters: 30,
        k_tol: 1.0e-12,
        t_eff_tol_k: 1.0e-8,
        t_na_tol_k: 1.0e-8,
        ..AndersonPicardConfig::default()
    });
    let mut coupler_th = th_cur.clone();
    let coupled = aa
        .solve(&t_eff_init, &t_na_init, |t_eff_th, t_na_th| {
            let mut dummy_th = coupler_th.clone();
            for i in 0..n_nodes {
                dummy_th.t_eff[i] = Kelvin::new(t_eff_th[i]);
                dummy_th.t_na[i] = Kelvin::new(t_na_th[i]);
            }
            let xs = xs_prov
                .evaluate_macro_xs(&fix.mesh, &dummy_th, &fix.cold_dens, &fix.bc.z_cr)
                .map_err(|e| ThError::InvalidInput(e.to_string()))?;
            let op = neut
                .assemble_system(&fix.mesh, &xs)
                .map_err(|e| ThError::InvalidInput(e.to_string()))?;
            let eig = neut
                .solve_eigenvalue(&op, tol)
                .map_err(|e| ThError::NonConverged(e.to_string()))?;
            let phi = normalize_power(&op, &eig.flux, p_th_w)
                .map_err(|e| ThError::InvalidInput(e.to_string()))?;
            let (q_p, q_d) = op
                .cell_prompt_and_decay_power(&phi.0)
                .map_err(|e| ThError::InvalidInput(e.to_string()))?;
            let mut q_cells = Vec::with_capacity(fix.mesh.num_cells());
            for (i, (&qp, &qd)) in q_p.iter().zip(&q_d).enumerate() {
                let _ = i;
                q_cells.push(qp + qd);
            }
            let p_nodes = fix
                .mapper
                .neutronics_power_to_th(&q_cells, fix.mesh.cell_volumes())?;
            let th_next = fix.th_model.solve_steady_with_guess(
                &p_nodes,
                &fix.bc,
                Some(&coupler_th),
            )?;
            coupler_th = th_next.clone();
            Ok((eig.keff, q_cells, th_next))
        })
        .unwrap();
    assert!(coupled.converged, "steady coupled solve failed to converge");
    th_cur = coupled.th;
    let xs = xs_prov
        .evaluate_macro_xs(&fix.mesh, &th_cur, &fix.cold_dens, &fix.bc.z_cr)
        .unwrap();
    let op0 = neut.assemble_system(&fix.mesh, &xs).unwrap();
    let fwd = neut.solve_eigenvalue(&op0, tol).unwrap();
    let adj = neut.solve_adjoint(&op0, Some(fwd.keff), tol).unwrap();
    let phi0 = normalize_power(&op0, &fwd.flux, p_th_w).unwrap();
    (op0, phi0, adj.flux, fwd.keff, th_cur)
}

#[test]
fn coupled_null_transient_conservation_100_steps() {
    let p_th_w = 2.5e8_f64;
    let (mut fix, bundle, zais) =
        setup_coupled_rz_fixture(p_th_w, 0.0, 0.0, ThModelConfig::verification());
    let xs_prov = BundleCoupledXsProvider {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper: fix.mapper.clone(),
        zais,
        n_r: fix.n_r,
        rod_b10_density: 0.0,
        rod_ring_count: 1,
    };
    let (op0, phi0, adj0, k0, th0) =
        solve_coupled_steady_state(&fix, &xs_prov, p_th_w, &EigenTol::verification());

    let state0 = TransientState::from_steady(
        &op0,
        &fix.mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        fix.cold_dens.clone(),
        true,
    )
    .unwrap();

    let mut cfg = TransientConfig::verification();
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(fix.n_r, fix.n_z));
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let mut s_pcqm = state0.clone();
    let mut max_p_pcqm = 0.0_f64;
    let mut max_pw_pcqm = 0.0_f64;
    for _ in 0..100 {
        let st = solver
            .step_pcqm(
                &neut,
                &mut fix.mesh,
                &xs_prov,
                &fix.th_model,
                &fix.bc,
                &mut s_pcqm,
                0.05,
            )
            .unwrap();
        assert_eq!(st.rejections, 0);
        max_p_pcqm = max_p_pcqm.max((s_pcqm.p_amp - 1.0).abs());
        max_pw_pcqm = max_pw_pcqm.max((s_pcqm.power_w / s_pcqm.power_w_0 - 1.0).abs());
    }
    assert!(
        max_p_pcqm < 1.0e-10 && max_pw_pcqm < 1.0e-10,
        "coupled PCQM null drift: p={max_p_pcqm:.3e}, P={max_pw_pcqm:.3e}"
    );

    let mut s_bdf = state0;
    let mut max_p_bdf = 0.0_f64;
    let mut max_pw_bdf = 0.0_f64;
    for _ in 0..100 {
        solver
            .step_direct_bdf(
                &neut,
                &mut fix.mesh,
                &xs_prov,
                &fix.th_model,
                &fix.bc,
                &mut s_bdf,
                0.05,
                2,
            )
            .unwrap();
        max_p_bdf = max_p_bdf.max((s_bdf.p_amp - 1.0).abs());
        max_pw_bdf = max_pw_bdf.max((s_bdf.power_w / s_bdf.power_w_0 - 1.0).abs());
    }
    assert!(
        max_p_bdf < 1.0e-10 && max_pw_bdf < 1.0e-10,
        "coupled BDF-2 null drift: p={max_p_bdf:.3e}, P={max_pw_bdf:.3e}"
    );
}

fn calibrate_b10_for_dollars(
    fix: &CoupledCoreFixture,
    bundle: &NuclearDataBundle,
    zais: &[u32],
    th_ref: &ThField,
    target_dollars: f64,
) -> f64 {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol::production();
    let eval_dollars = |b10_d: f64| -> f64 {
        let xp = BundleCoupledXsProvider {
            provider: BondarenkoXsProvider::new(bundle),
            mapper: fix.mapper.clone(),
            zais: zais.to_vec(),
            n_r: fix.n_r,
            rod_b10_density: b10_d,
            rod_ring_count: 1,
        };
        let xs_in = xp
            .evaluate_macro_xs(&fix.mesh, th_ref, &fix.cold_dens, &[1.0])
            .unwrap();
        let op_in = neut.assemble_system(&fix.mesh, &xs_in).unwrap();
        let fwd_in = neut.solve_eigenvalue(&op_in, &tol).unwrap();
        let adj_in = neut.solve_adjoint(&op_in, Some(fwd_in.keff), &tol).unwrap();
        let kin =
            atome_neutronics::compute_kinetics_params(&op_in, &fwd_in.flux, &adj_in.flux)
                .unwrap();

        let xs_out = xp
            .evaluate_macro_xs(&fix.mesh, th_ref, &fix.cold_dens, &[0.0])
            .unwrap();
        let op_out = neut.assemble_system(&fix.mesh, &xs_out).unwrap();
        let fwd_out = neut.solve_eigenvalue(&op_out, &tol).unwrap();
        let rho = 1.0 / fwd_in.keff - 1.0 / fwd_out.keff;
        rho / kin.beta_eff
    };

    let (mut lo, mut hi) = (1.0e-5_f64, 5.0e-3_f64);
    for _ in 0..24 {
        let mid = f64::midpoint(lo, hi);
        if eval_dollars(mid) < target_dollars {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "rod-ejection PCQM vs BDF2 integration test slightly exceeds 120 lines after 80-col wrapping"
)]
fn super_prompt_critical_1_15_dollar_rod_ejection_pcqm_vs_bdf2() {
    let p_th_w = 4.0e7_f64;
    let (mut fix, bundle, zais) =
        setup_coupled_rz_fixture(p_th_w, 0.0, 1.0, ThModelConfig::default());
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let n_nodes = fix.n_r * fix.n_z;
    let th_ref = fix
        .th_model
        .solve_steady(&vec![p_th_w / usize_to_f64(n_nodes); n_nodes], &fix.bc)
        .unwrap();
    let b10_calibrated = calibrate_b10_for_dollars(&fix, &bundle, &zais, &th_ref, 1.15);
    let xs_prov = BundleCoupledXsProvider {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper: fix.mapper.clone(),
        zais,
        n_r: fix.n_r,
        rod_b10_density: b10_calibrated,
        rod_ring_count: 1,
    };
    let (op0, phi0, adj0, k0, th0) =
        solve_coupled_steady_state(&fix, &xs_prov, p_th_w, &EigenTol::verification());

    let state0 = TransientState::from_steady(
        &op0,
        &fix.mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        fix.cold_dens.clone(),
        true,
    )
    .unwrap();

    let t_ramp = 1.0e-3_f64;
    let t_end = 1.2e-2_f64;
    let mut cfg = TransientConfig::production();
    cfg.linear_tol = 1.0e-11;
    cfg.th_picard_tol_k = 1.0e-4;
    cfg.eta_tol = 1.0e-3;
    cfg.dt_pk_max_s = 5.0e-6;
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(fix.n_r, fix.n_z));
    let solver = FvmTransientSolver::new(cfg);

    let (peak_bdf, e_bdf, end_bdf) = {
        let mut st = state0.clone();
        let mut bc = fix.bc.clone();
        let dt = 1.5e-5_f64;
        let n_steps = 800_usize;
        let mut peak_p = st.power_w;
        let mut energy = 0.0_f64;
        for _ in 0..n_steps {
            let t_next = st.t_s + dt;
            bc.z_cr[0] = (1.0 - t_next / t_ramp).clamp(0.0, 1.0);
            let p_prev = st.power_w;
            solver
                .step_direct_bdf(
                    &neut,
                    &mut fix.mesh,
                    &xs_prov,
                    &fix.th_model,
                    &bc,
                    &mut st,
                    dt,
                    2,
                )
                .unwrap();
            peak_p = peak_p.max(st.power_w);
            energy += f64::midpoint(p_prev, st.power_w) * dt;
        }
        (peak_p, energy, st.power_w)
    };

    let (peak_pcqm, e_pcqm, end_pcqm) = {
        let mut st = state0;
        let mut bc = fix.bc.clone();
        let mut peak_p = st.power_w;
        let mut energy = 0.0_f64;
        let mut dt_next = 2.5e-5_f64;
        while st.t_s < t_end - 1.0e-12 {
            let dt = dt_next.min(t_end - st.t_s).min(2.5e-5);
            let t_next = st.t_s + dt;
            bc.z_cr[0] = (1.0 - t_next / t_ramp).clamp(0.0, 1.0);
            let p_prev = st.power_w;
            let stats = solver
                .step_pcqm(
                    &neut,
                    &mut fix.mesh,
                    &xs_prov,
                    &fix.th_model,
                    &bc,
                    &mut st,
                    dt,
                )
                .unwrap();
            dt_next = stats.dt_next;
            peak_p = peak_p.max(st.power_w);
            energy += f64::midpoint(p_prev, st.power_w) * stats.dt_used;
        }
        (peak_p, energy, st.power_w)
    };

    assert!(
        peak_bdf > 5.0 * p_th_w,
        "expected >5x burst, got {peak_bdf:.3e}"
    );
    assert!(
        end_bdf < 0.75 * peak_bdf && end_pcqm < 0.75 * peak_pcqm,
        "expected Doppler turnaround: peak={peak_bdf:.3e}, end={end_bdf:.3e}"
    );

    let peak_rel_err = (peak_pcqm - peak_bdf).abs() / peak_bdf;
    let energy_rel_err = (e_pcqm - e_bdf).abs() / e_bdf;
    assert!(
        peak_rel_err < 0.005,
        "1.15$ peak power mismatch {peak_rel_err:.4} >= 0.5% (pcqm={peak_pcqm:.4e}, bdf2={peak_bdf:.4e})"
    );
    assert!(
        energy_rel_err < 0.002,
        "1.15$ energy mismatch {energy_rel_err:.4} >= 0.2% (pcqm={e_pcqm:.4e}, bdf2={e_bdf:.4e})"
    );
}

struct ZeroFlowPinThModel {
    pin_mesh: RadialMesh,
    fuel: MoxFuelSpec,
    clad: Clad316TiSpec,
    gap: GapModel,
    t_na_fixed_k: f64,
    vol_fuel_m3: f64,
    n_pins_per_node: f64,
}

impl ThermalHydraulicsModel for ZeroFlowPinThModel {
    fn solve_steady(
        &self,
        power: &[f64],
        bc: &CoreBoundaryInputs,
    ) -> Result<ThField, atome_data::DataError> {
        let n_nodes = power.len();
        let nr = self.pin_mesh.geom.n_radial();
        let mut t_eff = Vec::with_capacity(n_nodes);
        let mut t_clad = Vec::with_capacity(n_nodes);
        let mut t_pin = Vec::with_capacity(n_nodes * nr);
        for &p_w in power {
            let q_vol = p_w / (self.n_pins_per_node * self.vol_fuel_m3);
            let sol = solve_pin_steady(
                &self.pin_mesh,
                q_vol,
                self.t_na_fixed_k,
                2.0e5,
                None,
                &self.fuel,
                &self.clad,
                &self.gap,
                &PinSolverConfig::verification(),
            )?;
            t_eff.push(Kelvin::new(sol.t_eff_k));
            t_clad.push(Kelvin::new(sol.t_clad_avg_k));
            for &ts in &sol.t_shells {
                t_pin.push(Kelvin::new(ts));
            }
        }
        let mut out = ThField::from_bulk(
            t_eff,
            t_clad,
            vec![Kelvin::new(self.t_na_fixed_k); n_nodes],
            vec![860.0; n_nodes],
            vec![bc.p_out; n_nodes],
            vec![KgPerS::new(0.0); 1],
            vec![Kelvin::new(400.0); n_nodes],
        );
        out.n_channels = n_nodes;
        out.n_axial = 1;
        out.n_radial = nr;
        out.t_pin = t_pin;
        out.q_node_w = power.to_vec();
        Ok(out)
    }

    fn step_implicit(
        &self,
        prev: &ThField,
        power: &[f64],
        bc: &CoreBoundaryInputs,
        dt: f64,
    ) -> Result<ThField, atome_data::DataError> {
        let n_nodes = power.len();
        let nr = self.pin_mesh.geom.n_radial();
        let mut t_eff = Vec::with_capacity(n_nodes);
        let mut t_clad = Vec::with_capacity(n_nodes);
        let mut t_pin = Vec::with_capacity(n_nodes * nr);
        for (i, &p_next) in power.iter().enumerate() {
            let p_prev = prev.q_node_w[i];
            let q_prev = p_prev / (self.n_pins_per_node * self.vol_fuel_m3);
            let q_next = p_next / (self.n_pins_per_node * self.vol_fuel_m3);
            let prev_shells: Vec<f64> = prev.t_pin[i * nr..(i + 1) * nr]
                .iter()
                .map(|k| k.get())
                .collect();
            let sol = solve_pin_step(
                &self.pin_mesh,
                &prev_shells,
                q_prev,
                q_next,
                self.t_na_fixed_k,
                self.t_na_fixed_k,
                2.0e5,
                2.0e5,
                dt,
                &self.fuel,
                &self.clad,
                &self.gap,
                &PinSolverConfig::verification(),
            )?;
            t_eff.push(Kelvin::new(sol.t_eff_k));
            t_clad.push(Kelvin::new(sol.t_clad_avg_k));
            for &ts in &sol.t_shells {
                t_pin.push(Kelvin::new(ts));
            }
        }
        let mut out = ThField::from_bulk(
            t_eff,
            t_clad,
            vec![Kelvin::new(self.t_na_fixed_k); n_nodes],
            vec![860.0; n_nodes],
            vec![bc.p_out; n_nodes],
            vec![KgPerS::new(0.0); 1],
            vec![Kelvin::new(400.0); n_nodes],
        );
        out.n_channels = n_nodes;
        out.n_axial = 1;
        out.n_radial = nr;
        out.t_pin = t_pin;
        out.q_node_w = power.to_vec();
        Ok(out)
    }
}

struct CoupledDopplerProvider<'a> {
    provider: BondarenkoXsProvider<'a>,
    zais: Vec<u32>,
}

impl CrossSectionProvider for CoupledDopplerProvider<'_> {
    fn evaluate_macro_xs(
        &self,
        mesh: &dyn GeometryEngine,
        th: &ThField,
        _n_dens: &[f64],
        _z_cr_eff: &[f64],
    ) -> Result<MacroXsField, atome_neutronics::NeutronicsError> {
        let nc = mesh.num_cells();
        let ng = 2_usize;
        let idel = 8_usize;
        let dens = [0.0155, 0.0052, 0.008, 0.012, 0.0];
        let mut sig_t = Vec::with_capacity(nc * ng);
        let mut sig_tr = Vec::with_capacity(nc * ng);
        let mut sig_t2 = Vec::with_capacity(nc * ng);
        let mut d0 = Vec::with_capacity(nc * ng);
        let mut d2 = Vec::with_capacity(nc * ng);
        let mut sig_a = Vec::with_capacity(nc * ng);
        let mut nu_sig_f = Vec::with_capacity(nc * ng);
        let mut kappa_prompt_sig_f = Vec::with_capacity(nc * ng);
        let mut kappa_decay_sig_f = Vec::with_capacity(nc * ng);
        let mut chi = Vec::with_capacity(nc * ng);
        let mut chi_p = Vec::with_capacity(nc * ng);
        let mut chi_d = Vec::with_capacity(nc * idel * ng);
        let mut beta_i = Vec::with_capacity(nc * idel);
        let mut inv_vel = Vec::with_capacity(nc * ng);
        let mut sig_s0_cells = Vec::with_capacity(nc);

        for c in 0..nc {
            let teff = th.t_eff[c].get();
            let tna = th.t_na[c].get();
            let temps = [teff, teff, tna, tna, tna];
            let cx = self
                .provider
                .evaluate_cell_macro_xs(0, &self.zais, &dens, &temps, None)?;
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
            n_groups: ng,
            delayed_groups: idel,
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
}

fn run_coupled_conduction_o2_level(
    n_r: usize,
    n_z: usize,
    n_pin: usize,
    n_steps: usize,
) -> (f64, f64) {
    let (bundle, zais) = build_m6_coupled_bundle([0.02, 0.05]).unwrap();
    let xp = CoupledDopplerProvider {
        provider: BondarenkoXsProvider::new(&bundle),
        zais,
    };
    let r_max = 40.0_f64;
    let h_max = 60.0_f64;
    let mut mesh = RzMesh::new(
        uniform_edges(r_max, n_r),
        uniform_edges(h_max, n_z),
        vec![0; n_r * n_z],
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let nc = mesh.num_cells();
    let pin_mesh =
        RadialMesh::try_new(PinGeometry::superphenix_mox(n_pin, 4.max(n_pin / 3)))
            .unwrap();
    let th_model = ZeroFlowPinThModel {
        pin_mesh,
        fuel: MoxFuelSpec::superphenix_ic(),
        clad: Clad316TiSpec::default(),
        gap: GapModel::default(),
        t_na_fixed_k: 668.15,
        vol_fuel_m3: 3.5e-5,
        n_pins_per_node: 50.0,
    };
    let bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); nc],
        mdot_core: KgPerS::new(0.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let th0 = th_model.solve_steady(&vec![5.0e5; nc], &bc).unwrap();
    let xs0 = xp.evaluate_macro_xs(&mesh, &th0, &[], &bc.z_cr).unwrap();
    let op0 = neut.assemble_system(&mesh, &xs0).unwrap();
    let centroids = mesh.cell_centroids().to_vec();
    let volumes = mesh.cell_volumes().to_vec();

    // Prescribe constant volumetric external source driving smooth heating excursion
    let mut q_ext = vec![0.0_f64; op0.total_dof()];
    for (cell, c) in centroids.iter().enumerate() {
        let vol = volumes[cell];
        let shape_rz = (PI * c[0] / (2.0 * r_max)).cos() * (PI * c[2] / h_max).sin();
        q_ext[2 * cell] = vol * 1.5e13 * shape_rz;
        q_ext[2 * cell + 1] = -2.0 * vol * 1.5e13 * shape_rz;
    }

    let phi0 = FluxVec([1.0e12, 0.0].repeat(op0.total_dof() / 2));
    let adj0 = FluxVec([1.0, 0.0].repeat(op0.total_dof() / 2));
    let mut state = TransientState::from_steady(
        &op0,
        &mesh,
        1.0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Fresh,
        th0,
        vec![],
        true,
    )
    .unwrap();
    let mut cfg = TransientConfig::verification();
    cfg.couple_th = true;
    let solver = FvmTransientSolver::new(cfg);

    let dt = 0.08_f64 / usize_to_f64(n_steps);
    for _ in 0..n_steps {
        solver
            .step_direct_bdf_with_source(
                &neut,
                &mut mesh,
                &xp,
                &th_model,
                &bc,
                &mut state,
                dt,
                2,
                Some(&q_ext),
            )
            .unwrap();
    }
    let t_eff_mean = state.th_field.t_eff.iter().map(|t| t.get()).sum::<f64>()
        / usize_to_f64(state.th_field.t_eff.len());
    (state.power_w, t_eff_mean)
}

fn run_coupled_advection_o1_level(n_z: usize, n_steps: usize) -> f64 {
    let p_th_w = 4.0e7_f64;
    let n_r = 2_usize;
    let r_edges = vec![0.0_f64, 44.0, 88.0];
    let z_edges = uniform_edges(100.0, n_z);
    let dz_m: Vec<f64> = z_edges.windows(2).map(|w| (w[1] - w[0]) * 1.0e-2).collect();
    let mut regions = Vec::with_capacity(n_r * n_z);
    for _iz in 0..n_z {
        for ir in 0..n_r {
            regions.push(usize::from(ir + 1 == n_r));
        }
    }
    let mut mesh = RzMesh::new(
        r_edges.clone(),
        z_edges,
        regions,
        BoundaryCond::DirichletZero,
    )
    .unwrap();
    let ch_specs = build_rz_mox_channels(&r_edges, &dz_m);
    let th_model =
        MultiChannelThModel::try_new(ch_specs, vec![], ThModelConfig::default()).unwrap();
    let mut bc = CoreBoundaryInputs {
        t_in: vec![Kelvin::new(668.15); n_r],
        mdot_core: KgPerS::new(1200.0),
        p_out: Pascal::new(2.0e5),
        z_cr: vec![0.0],
    };
    let cold_dens = build_cold_cell_dens(&mesh, n_r);
    let mapper = ThSpatialMapper::from_rz_mesh(n_r, n_z).unwrap();
    let (bundle, zais) = build_m6_coupled_bundle([5.0e-9, 5.0e-8]).unwrap();
    let xp = BundleCoupledXsProvider {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper: mapper.clone(),
        zais,
        n_r,
        rod_b10_density: 0.0,
        rod_ring_count: 1,
    };
    let fix = CoupledCoreFixture {
        mesh: mesh.clone(),
        th_model: th_model.clone(),
        bc: bc.clone(),
        cold_dens: cold_dens.clone(),
        mapper,
        n_r,
        n_z,
    };
    let (op0, phi0, adj0, k0, th0) =
        solve_coupled_steady_state(&fix, &xp, p_th_w, &EigenTol::verification());
    let mut state = TransientState::from_steady(
        &op0,
        &fix.mesh,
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
    .unwrap();
    let mut cfg = TransientConfig::verification();
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(n_r, n_z));
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let t_end = 0.12_f64;
    let dt = t_end / usize_to_f64(n_steps);
    for step in 0..n_steps {
        let t_next = usize_to_f64(step + 1) * dt;
        let t_in_next = 668.15 - 15.0 * (t_next / t_end);
        bc.t_in.fill(Kelvin::new(t_in_next));
        solver
            .step_direct_bdf(&neut, &mut mesh, &xp, &th_model, &bc, &mut state, dt, 1)
            .unwrap();
    }
    let mdot_sum: f64 = state.th_field.mdot_ch.iter().map(|m| m.get()).sum();
    (0..n_r)
        .map(|c| {
            state.th_field.mdot_ch[c].get() * state.th_field.t_na[c * n_z + n_z - 1].get()
        })
        .sum::<f64>()
        / mdot_sum
}

#[test]
fn coupled_spacetime_mms_conduction_o2_and_advection_o1() {
    // 1. Conduction-dominated / zero-flow Crank-Nicolson pin + Direct BDF-2 -> O(h^2, dt^2)
    let cond_levels = [
        (4_usize, 4_usize, 6_usize, 4_usize),
        (8, 8, 12, 8),
        (16, 16, 24, 16),
    ];
    let (_, t_ref) = run_coupled_conduction_o2_level(32, 32, 48, 32);
    let errs_c: Vec<f64> = cond_levels
        .iter()
        .map(|&(nr, nz, np, nt)| {
            (run_coupled_conduction_o2_level(nr, nz, np, nt).1 - t_ref).abs()
        })
        .collect();
    for w in errs_c.windows(2) {
        let p_obs = (w[0] / w[1]).log2();
        assert!(
            p_obs >= 1.85,
            "conduction O(h^2, dt^2) order {p_obs:.3} < 1.85 (errs={errs_c:?})"
        );
    }

    // 2. Flowing-sodium upwind + Backward Euler coupled transient -> O(h, dt)
    let adv_levels = [(4_usize, 4_usize), (8, 8), (16, 16)];
    let t_out_ref = run_coupled_advection_o1_level(64, 64);
    let errs_a: Vec<f64> = adv_levels
        .iter()
        .map(|&(nz, nt)| (run_coupled_advection_o1_level(nz, nt) - t_out_ref).abs())
        .collect();
    for w in errs_a.windows(2) {
        let p_obs = (w[0] / w[1]).log2();
        assert!(
            p_obs >= 0.85,
            "advection O(h, dt) order {p_obs:.3} < 0.85 (errs={errs_a:?})"
        );
    }
}

fn calibrate_b10_for_pcm(
    fix: &CoupledCoreFixture,
    bundle: &NuclearDataBundle,
    zais: &[u32],
    th_ref: &ThField,
    target_pcm: f64,
) -> f64 {
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol::production();
    let xp_out = BundleCoupledXsProvider {
        provider: BondarenkoXsProvider::new(bundle),
        mapper: fix.mapper.clone(),
        zais: zais.to_vec(),
        n_r: fix.n_r,
        rod_b10_density: 0.0,
        rod_ring_count: 1,
    };
    let xs_out = xp_out
        .evaluate_macro_xs(&fix.mesh, th_ref, &fix.cold_dens, &[0.0])
        .unwrap();
    let op_out = neut.assemble_system(&fix.mesh, &xs_out).unwrap();
    let k_out = neut.solve_eigenvalue(&op_out, &tol).unwrap().keff;

    let mut lo = 1.0e-8_f64;
    let mut hi = 1.0e-3_f64;
    for _ in 0..24 {
        let mid = f64::midpoint(lo, hi);
        let xp_in = BundleCoupledXsProvider {
            provider: BondarenkoXsProvider::new(bundle),
            mapper: fix.mapper.clone(),
            zais: zais.to_vec(),
            n_r: fix.n_r,
            rod_b10_density: mid,
            rod_ring_count: 1,
        };
        let xs_in = xp_in
            .evaluate_macro_xs(&fix.mesh, th_ref, &fix.cold_dens, &[1.0])
            .unwrap();
        let op_in = neut.assemble_system(&fix.mesh, &xs_in).unwrap();
        let k_in = neut.solve_eigenvalue(&op_in, &tol).unwrap().keff;
        let worth_pcm = 1.0e5 * (1.0 / k_in - 1.0 / k_out);
        if worth_pcm < target_pcm {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[test]
fn slow_nri_minus_25_pcm_pcqm_macro_step_relaxation() {
    let p_th_w = 1.0e8_f64;
    let (mut fix, bundle, zais) =
        setup_coupled_rz_fixture(p_th_w, 0.0, 0.0, ThModelConfig::default());
    let n_nodes = fix.n_r * fix.n_z;
    let th_ref = fix
        .th_model
        .solve_steady(&vec![p_th_w / usize_to_f64(n_nodes); n_nodes], &fix.bc)
        .unwrap();
    let b10_25pcm = calibrate_b10_for_pcm(&fix, &bundle, &zais, &th_ref, 25.0);
    let xs_prov = BundleCoupledXsProvider {
        provider: BondarenkoXsProvider::new(&bundle),
        mapper: fix.mapper.clone(),
        zais,
        n_r: fix.n_r,
        rod_b10_density: b10_25pcm,
        rod_ring_count: 1,
    };
    let (op0, phi0, adj0, k0, th0) =
        solve_coupled_steady_state(&fix, &xs_prov, p_th_w, &EigenTol::verification());
    let mut st = TransientState::from_steady(
        &op0,
        &fix.mesh,
        k0,
        &phi0,
        &adj0,
        jeff8_lambdas(),
        DecayHeatMetadata::ans51_default_23(),
        IrradiationHistory::Equilibrium,
        th0,
        fix.cold_dens.clone(),
        true,
    )
    .unwrap();

    let mut cfg = TransientConfig::production();
    cfg.dt_min_s = 1.0e-5;
    cfg.dt_max_s = 0.5;
    cfg.dt_pk_max_s = 1.0e-3;
    cfg.eta_tol = 1.0e-2;
    cfg.th_picard_tol_k = 1.0e-2;
    cfg.linear_tol = 1.0e-10;
    cfg.cell_to_th_node = Some(rz_cell_to_th_map(fix.n_r, fix.n_z));
    let solver = FvmTransientSolver::new(cfg);
    let neut =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());

    let mut bc = fix.bc.clone();
    bc.z_cr[0] = 1.0;
    let t_end = 20.0_f64;
    let mut dt_next = 1.0e-3_f64;
    let (mut steps, mut max_dt_used, mut p_after_first) = (0_usize, 0.0_f64, 1.0_f64);
    while st.t_s < t_end - 1.0e-12 {
        let dt = dt_next.min(t_end - st.t_s);
        let stats = solver
            .step_pcqm(
                &neut,
                &mut fix.mesh,
                &xs_prov,
                &fix.th_model,
                &bc,
                &mut st,
                dt,
            )
            .unwrap();
        if steps == 0 {
            p_after_first = st.p_amp;
        }
        max_dt_used = max_dt_used.max(stats.dt_used);
        dt_next = stats.dt_next;
        steps += 1;
    }

    assert!(
        p_after_first > 0.5 && p_after_first < 0.98,
        "expected prompt drop after -25 pcm NRI, got p={p_after_first}"
    );
    assert!(
        (0.25..=0.5 + 1.0e-12).contains(&max_dt_used),
        "expected pcqm_ctrl relaxation up to 250-500 ms, got {max_dt_used:.4} s"
    );
    assert!(
        steps < 120,
        "expected relaxed macro stepping (< 120 steps over 20 s), took {steps}"
    );
    assert!((st.t_s - t_end).abs() < 1.0e-9);
    assert!(st.power_w > 0.0 && st.power_w < 0.95 * p_th_w && st.p_amp.is_finite());
}
