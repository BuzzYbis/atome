// SPDX-License-Identifier: MIT

//! Cross-language `OxCaml` (`service_a`) -> HDF5/JSON -> Rust (`service_b`) integration tests.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test helpers fail closed via assertions, unwrap, expect, and panic"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use atome_data::{AssemblyZone, CoreMap, reconstruct_core_pin_powers};
use atome_io::load_bundle;
use atome_kernel::csr::csr_row_range;
use atome_neutronics::{BondarenkoXsProvider, two_group_kinf};

static DUNE_LOCK: Mutex<()> = Mutex::new(());

fn service_a_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("service_b dir")
        .parent()
        .expect("repo root")
        .join("service_a")
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "atome_xlang_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_service_a(args: &[&str]) {
    if let Some(bin) = std::env::var_os("ATOME_SERVICE_A_BIN") {
        let output = Command::new(&bin).args(args).output().unwrap_or_else(|e| {
            panic!(
                "spawn ATOME_SERVICE_A_BIN {}: {e}",
                Path::new(&bin).display()
            )
        });
        assert!(
            output.status.success(),
            "Service A `{args:?}` failed (status={}):\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let _guard = DUNE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sa_dir = service_a_dir();

    let output = if sa_dir.join("_opam").exists() {
        Command::new("opam")
            .arg("exec")
            .arg(format!("--switch={}", sa_dir.display()))
            .arg("--")
            .arg("dune")
            .arg("exec")
            .arg("atome_service_a")
            .arg("--")
            .args(args)
            .current_dir(&sa_dir)
            .output()
            .expect("spawn opam exec dune")
    } else {
        Command::new("dune")
            .arg("exec")
            .arg("atome_service_a")
            .arg("--")
            .args(args)
            .current_dir(&sa_dir)
            .output()
            .expect("spawn dune exec")
    };

    assert!(
        output.status.success(),
        "Service A `{args:?}` failed (status={}):\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn run_service_a_emitter(subcmd: &str, out_dir: &Path) {
    let out_str = out_dir.to_str().expect("UTF-8 temp dir");
    run_service_a(&[subcmd, out_str]);
}

fn verify_2g_bundle_and_integrity() {
    // 1. emit-synthetic-2g: roundtrip, sqrt(T)/ln(sigma0) interpolation, two_group_kinf, and 1-byte flip
    let dir_2g = unique_temp_dir("2g");
    run_service_a_emitter("emit-synthetic-2g", &dir_2g);

    let bundle_2g = load_bundle(&dir_2g).expect("load synthetic-2g bundle");
    let m2 = bundle_2g.manifest();
    assert_eq!(m2.num_groups, 2);
    assert!(
        m2.sigma0_was_reversed,
        "Service A writes descending sigma0 grid"
    );
    assert_eq!(m2.sigma0_grid_b_asc, vec![10.0, 100.0, 1000.0, 10000.0]);

    let prov_2g = BondarenkoXsProvider::new(&bundle_2g);
    let u235 = bundle_2g.nuclide_by_zai(922_350).expect("U-235 present");
    // Analytic f_factor from service_a/lib/atome_bundle/synthetic.ml for capture (rx_ss=1)
    let t_q = 742.5_f64;
    let s0_q = 315.0_f64;
    let expected_f = 0.80 + 0.003 * (t_q.sqrt() - 293.6_f64.sqrt()) + 0.015 * s0_q.ln();
    let got_f = prov_2g.interp_f_factor(u235, 1, 0, t_q, s0_q).unwrap();
    assert!(
        (got_f - expected_f).abs() < 1e-15,
        "2G sqrt(T)/ln(sigma0) interp mismatch: got={got_f} expected={expected_f}"
    );

    let zais_2g = [922_350_u32, 110_230_u32];
    let dens_2g = [0.005_f64, 0.02_f64];
    let temps_2g = [750.0_f64, 700.0_f64];
    let xs_2g = prov_2g
        .evaluate_cell_macro_xs(0, &zais_2g, &dens_2g, &temps_2g, None)
        .expect("evaluate 2G macro XS");
    let kinf = two_group_kinf(&xs_2g, 0).expect("two_group_kinf");
    assert!(kinf > 1.0 && kinf < 2.5, "unexpected kinf={kinf}");

    // Independent verification computed directly from raw NuclearDataBundle nuclide tables
    let idx_c = m2.rx_index("capture").unwrap();
    let idx_f = m2.rx_index("fission").unwrap();
    let idx_np = m2.rx_index("np").unwrap();
    let idx_na = m2.rx_index("nalpha").unwrap();
    let idx_n2n = m2.rx_index("n2n").unwrap();
    let idx_n3n = m2.rx_index("n3n");
    let idx_a = m2.rx_index("absorption").unwrap();
    let idx_ss_c = m2.rx_ss_index("capture").unwrap();
    let idx_ss_f = m2.rx_ss_index("fission").unwrap();
    let idx_ss_el = m2.rx_ss_index("elastic").unwrap();

    let mut sa_raw = [0.0_f64; 2];
    let mut nsf_raw = [0.0_f64; 2];
    let mut sn2n_raw = [0.0_f64; 2];
    let mut sn3n_raw = [0.0_f64; 2];
    let mut s12_raw = 0.0_f64;
    for g in 0..2 {
        let s0_g = prov_2g
            .solve_cell_sigma0(0, &zais_2g, &dens_2g, &temps_2g, g)
            .unwrap();
        for k_i in 0..2 {
            let nuc = bundle_2g.nuclide_by_zai(zais_2g[k_i]).unwrap();
            let fc = prov_2g
                .interp_f_factor(nuc, idx_ss_c, g, temps_2g[k_i], s0_g[k_i])
                .unwrap();
            let ff = prov_2g
                .interp_f_factor(nuc, idx_ss_f, g, temps_2g[k_i], s0_g[k_i])
                .unwrap();
            let fel = prov_2g
                .interp_f_factor(nuc, idx_ss_el, g, temps_2g[k_i], s0_g[k_i])
                .unwrap();
            let nk = dens_2g[k_i];
            let sc_inf = nuc.sigma_inf[idx_c * 2 + g];
            let sf_inf = nuc.sigma_inf[idx_f * 2 + g];
            let snp_inf = nuc.sigma_inf[idx_np * 2 + g];
            let sna_inf = nuc.sigma_inf[idx_na * 2 + g];
            let other_abs = (nuc.sigma_inf[idx_a * 2 + g]
                - (sc_inf + sf_inf + snp_inf + sna_inf))
                .max(0.0);
            let sf = ff * sf_inf;
            sa_raw[g] += nk * (fc * sc_inf + sf + snp_inf + sna_inf + other_abs);
            let i_del = m2.delayed_group_count;
            let nu_tot = nuc.nu_prompt[g]
                + (0..i_del).map(|d| nuc.nu_delayed[d * 2 + g]).sum::<f64>();
            nsf_raw[g] += nk * nu_tot * sf;
            sn2n_raw[g] += nk * nuc.sigma_inf[idx_n2n * 2 + g];
            sn3n_raw[g] += nk * idx_n3n.map_or(0.0, |i| nuc.sigma_inf[i * 2 + g]);
            if g == 0 {
                let s0m = &nuc.scatter_l[0];
                let (st, en) = csr_row_range(&s0m.indptr, 1);
                if let Some(pos) = (st..en).find(|&idx| s0m.indices[idx] == 0) {
                    s12_raw += nk * fel * s0m.values[pos];
                }
            }
        }
    }
    let rem1 = sa_raw[0] + s12_raw - sn2n_raw[0] - 2.0 * sn3n_raw[0];
    let rem2 = sa_raw[1] - sn2n_raw[1] - 2.0 * sn3n_raw[1];
    let k_formula = nsf_raw[0] / rem1 + (s12_raw / rem1) * (nsf_raw[1] / rem2);
    assert!((kinf - k_formula).abs() < 1e-12);

    // Flip 1 byte in bundle.h5 -> must fail with IoError::Integrity
    let h5_path_2g = dir_2g.join("bundle.h5");
    let mut bytes = fs::read(&h5_path_2g).expect("read bundle.h5");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(&h5_path_2g, &bytes).expect("write corrupted bundle.h5");
    let corrupt_err = load_bundle(&dir_2g).expect_err("corrupted bundle.h5 must fail");
    assert!(
        matches!(corrupt_err, atome_io::IoError::Integrity(_)),
        "expected IoError::Integrity, got {corrupt_err:?}"
    );
    let _ = fs::remove_dir_all(&dir_2g);
}

fn verify_ecco33_bundle() {
    // 2. emit-synthetic-ecco33: 33-group roundtrip + multi-region XS condensation
    let dir_ecco = unique_temp_dir("ecco33");
    run_service_a_emitter("emit-synthetic-ecco33", &dir_ecco);
    let bundle_ecco = load_bundle(&dir_ecco).expect("load synthetic-ecco33 bundle");
    assert_eq!(bundle_ecco.manifest().num_groups, 33);
    assert_eq!(bundle_ecco.manifest().region_ids.len(), 3);
    let prov_ecco = BondarenkoXsProvider::new(&bundle_ecco);
    let xs_ecco = prov_ecco
        .evaluate_cell_macro_xs(
            0,
            &[922_350, 942_390, 110_230, 260_560, 240_520, 280_580],
            &[0.001, 0.002, 0.01, 0.014, 0.0038, 0.0022],
            &[900.0, 900.0, 700.0, 750.0, 750.0, 750.0],
            None,
        )
        .expect("evaluate ECCO-33 macro XS");
    assert_eq!(xs_ecco.n_groups, 33);
    assert!(
        xs_ecco
            .cell_sig_t(0)
            .iter()
            .all(|&v| v.is_finite() && v > 0.0)
    );
    assert!(xs_ecco.cell_d0(0).iter().all(|&v| v.is_finite() && v > 0.0));

    // Verify structural steel (Fe-56, Cr-52, Ni-58) Doppler capture broadening in groups 8..=25.
    let steel_cold = prov_ecco
        .evaluate_cell_macro_xs(
            0,
            &[260_560, 240_520, 280_580],
            &[0.014, 0.0038, 0.0022],
            &[600.0, 600.0, 600.0],
            None,
        )
        .expect("evaluate cold steel macro XS");
    let steel_hot = prov_ecco
        .evaluate_cell_macro_xs(
            0,
            &[260_560, 240_520, 280_580],
            &[0.014, 0.0038, 0.0022],
            &[1200.0, 1200.0, 1200.0],
            None,
        )
        .expect("evaluate hot steel macro XS");
    for grp in 8..=25 {
        assert!(
            steel_hot.sig_a(0, grp) > steel_cold.sig_a(0, grp),
            "expected positive steel Doppler capture broadening in group {grp}"
        );
    }
    let _ = fs::remove_dir_all(&dir_ecco);
}

fn verify_b10_bundle() {
    // 3. emit-synthetic-b10: CR-X01 cross-language verification (capture = MT102 only, nalpha counted once)
    let dir_b10 = unique_temp_dir("b10");
    run_service_a_emitter("emit-synthetic-b10", &dir_b10);
    let bundle_b10 = load_bundle(&dir_b10).expect("load synthetic-b10 bundle");
    let mb = bundle_b10.manifest();
    let ng = mb.num_groups;
    let b10 = bundle_b10
        .nuclide_by_zai(50_100)
        .expect("B-10 (ZAI 50100) present");

    let idx_c = mb.rx_index("capture").expect("capture slot");
    let idx_a = mb.rx_index("absorption").expect("absorption slot");
    let idx_f = mb.rx_index("fission").expect("fission slot");
    let idx_np = mb.rx_index("np").expect("np slot");
    let idx_na = mb.rx_index("nalpha").expect("nalpha slot");
    let idx_ss_c = mb.rx_ss_index("capture").expect("ss capture slot");

    let prov_b10 = BondarenkoXsProvider::new(&bundle_b10);
    let dens = 0.01_f64;
    let temp = 600.0_f64;
    let xs_b10 = prov_b10
        .evaluate_cell_macro_xs(0, &[50_100], &[dens], &[temp], None)
        .expect("evaluate B-10 macro XS");
    let s0_b10_g = (0..ng)
        .map(|g| {
            prov_b10
                .solve_cell_sigma0(0, &[50_100], &[dens], &[temp], g)
                .unwrap()[0]
        })
        .collect::<Vec<_>>();

    for (g, &s0_val) in s0_b10_g.iter().enumerate().take(ng) {
        let sig_c = b10.sigma_inf[idx_c * ng + g];
        let sig_a = b10.sigma_inf[idx_a * ng + g];
        let sig_f = b10.sigma_inf[idx_f * ng + g];
        let sig_np = b10.sigma_inf[idx_np * ng + g];
        let sig_na = b10.sigma_inf[idx_na * ng + g];
        assert!(
            sig_na > sig_c,
            "expected B-10 (n,alpha) > (n,gamma) capture in group {g}: na={sig_na}, c={sig_c}"
        );
        assert!(
            (sig_a - (sig_c + sig_f + sig_np + sig_na)).abs() < 1e-12,
            "Service A absorption slot mismatch at group {g}"
        );
        let fc = prov_b10
            .interp_f_factor(b10, idx_ss_c, g, temp, s0_val)
            .unwrap();
        let expected_sa = dens * (fc * sig_c + sig_f + sig_np + sig_na);
        assert!(
            (xs_b10.sig_a(0, g) - expected_sa).abs() < 1e-12,
            "CR-X01 B-10 absorption mismatch at group {g}: got={} expected={expected_sa}",
            xs_b10.sig_a(0, g)
        );
        let out_s = xs_b10.sig_s0_cell(0).off_diag_column_sum(g);
        let rem = xs_b10.sig_t(0, g) - xs_b10.sig_s0_cell(0).diag_entry(g);
        assert!(
            (rem - (xs_b10.sig_a(0, g) + out_s)).abs() < 1e-12,
            "B-10 removal closure mismatch at group {g}"
        );
    }
    let _ = fs::remove_dir_all(&dir_b10);
}

#[test]
fn cross_language_roundtrip_2g_ecco33_b10_and_integrity_error() {
    verify_2g_bundle_and_integrity();
    verify_ecco33_bundle();
    verify_b10_bundle();
}

#[test]
fn cross_language_build_from_endf_roundtrip() {
    let dir_endf = unique_temp_dir("endf");
    let cfg_path = service_a_dir().join("test/fixtures/build_config.json");
    let cfg_str = cfg_path.to_str().expect("UTF-8 config path");
    let out_str = dir_endf.to_str().expect("UTF-8 out dir");
    run_service_a(&["build-from-endf", cfg_str, out_str]);

    let bundle = load_bundle(&dir_endf).expect("load ENDF-built NuclearDataBundle");
    let m = bundle.manifest();
    assert_eq!(m.num_groups, 2);
    assert_eq!(m.region_ids, vec!["ic_mox", "csd_rod"]);
    assert!(
        m.rx_index("n3n").is_some(),
        "expected 'n3n' in Service A rx_names"
    );
    assert!(
        bundle.sph_factors().is_some(),
        "expected SPH factors loaded"
    );

    // AWR -> AMU conversion check for U-235 (~235.0439 amu, not AWR ~233.025)
    let u235 = bundle
        .nuclide_by_zai(922_350)
        .expect("U-235 in ENDF bundle");
    assert!(
        u235.atomic_mass_amu > 234.5,
        "AWR->AMU conversion missing: {}",
        u235.atomic_mass_amu
    );

    let prov = BondarenkoXsProvider::new(&bundle);
    let xs = prov
        .evaluate_cell_macro_xs(
            0,
            &[922_350, 110_230, 50_100],
            &[0.004, 0.015, 0.0005],
            &[900.0, 700.0, 800.0],
            None,
        )
        .expect("evaluate XS from ENDF-built bundle");
    assert!(xs.cell_sig_t(0).iter().all(|&v| v.is_finite() && v > 0.0));
    assert!(xs.cell_d0(0).iter().all(|&v| v.is_finite() && v > 0.0));

    let _ = fs::remove_dir_all(&dir_endf);
}

#[test]
fn cross_language_schema_v15_spx_and_117k_pin_recon() {
    let dir_v15 = unique_temp_dir("spx_v15");
    run_service_a_emitter("emit-synthetic-spx-v15", &dir_v15);

    let bundle = load_bundle(&dir_v15).expect("load SPX v1.5 bundle");
    let m = bundle.manifest();
    assert_eq!(m.schema_version, "1.5.0");
    assert_eq!(m.num_groups, 33);
    assert!(bundle.has_pin_form_factors());
    assert!(bundle.sph_factors().is_some());

    let ic_idx = m.region_ids.iter().position(|r| r == "ic_mox").unwrap();
    let oc_idx = m.region_ids.iter().position(|r| r == "oc_mox").unwrap();
    let rb_idx = m
        .region_ids
        .iter()
        .position(|r| r == "rad_blanket")
        .unwrap();
    let ic_ff = bundle
        .pin_form_factors(ic_idx)
        .expect("271 IC form factors");
    let oc_ff = bundle
        .pin_form_factors(oc_idx)
        .expect("271 OC form factors");
    let rb_ff = bundle.pin_form_factors(rb_idx).expect("91 RB form factors");
    assert_eq!(ic_ff.len(), 271);
    assert_eq!(oc_ff.len(), 271);
    assert_eq!(rb_ff.len(), 91);

    let map = CoreMap::superphenix_919().expect("919-hex core map");
    let sa_power_w: Vec<f64> = map
        .assemblies
        .iter()
        .map(|sa| match sa.zone {
            AssemblyZone::InnerCoreMox => 8.5e6,
            AssemblyZone::OuterCoreMox => 7.2e6,
            AssemblyZone::RadialBlanket => 0.35e6,
            _ => 0.0,
        })
        .collect();
    let tilt: Vec<f64> = map
        .assemblies
        .iter()
        .map(|sa| 0.04 * (atome_kernel::cast::usize_to_f64(sa.ring) / 17.0))
        .collect();

    let recon = reconstruct_core_pin_powers(&map, &sa_power_w, Some(&tilt), &bundle)
        .expect("reconstruct 117,493 pin powers");
    assert_eq!(recon.pin_powers_w.len(), 117_493);
    assert_eq!(recon.sa_pin_offsets.len(), 920);
    assert!(
        recon.max_conservation_rel_err < 1.0e-13,
        "pin power conservation error too large: {}",
        recon.max_conservation_rel_err
    );
    assert!(recon.global_peak_pin.2 > 0.0);

    let _ = fs::remove_dir_all(&dir_v15);
}

/// Schema `2.0.0`: Service A builds a bundle with `/uq/covariances/` from an `ERRORR` fixture,
/// and Service B reads the covariances back: the factor reproduces the clipped matrix and every
/// covariance belongs to a nuclide of the bundle.
#[test]
fn cross_language_schema_v20_covariances_roundtrip() {
    let dir = unique_temp_dir("cov_v20");
    let cfg_path = service_a_dir().join("test/fixtures/build_config_cov.json");
    let cfg_str = cfg_path.to_str().expect("UTF-8 config path");
    let out_str = dir.to_str().expect("UTF-8 out dir");
    run_service_a(&["build-from-endf", cfg_str, out_str]);

    let bundle = load_bundle(&dir).expect("load schema 2.0.0 bundle");
    let m = bundle.manifest();
    assert_eq!(m.schema_version, "2.0.0");
    let covs = bundle.covariances();
    assert!(!covs.is_empty(), "expected /uq/covariances/ entries");
    for c in covs {
        assert!(bundle.nuclide_by_zai(c.zai).is_some());
        assert_eq!(c.n_groups, m.num_groups);
        let n = c.dim();
        let mut worst = 0.0_f64;
        let scale = c
            .rel_cov
            .iter()
            .fold(0.0_f64, |a, v| a.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        for i in 0..n {
            for j in 0..n {
                let llt: f64 = (0..n)
                    .map(|k| c.factor[i * n + k] * c.factor[j * n + k])
                    .sum();
                worst = worst.max((llt - c.rel_cov[i * n + j]).abs() / scale);
            }
            for k in (i + 1)..n {
                assert!(
                    c.factor[i * n + k].abs() <= 0.0,
                    "factor not lower-triangular"
                );
            }
        }
        assert!(worst < 1.0e-9, "L L^T differs from rel_cov by {worst:e}");
        assert!(c.clip_frobenius_rel >= 0.0);
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Multi-region `auto_slowing_down` collapse in Service A writes `/region_nuclides/` and Service B
/// loads it cleanly while keeping backward-compatible loading when `/region_nuclides/` is absent.
#[test]
fn cross_language_multiregion_region_nuclides_and_backward_compat() {
    let dir_compat = unique_temp_dir("compat_no_reg_nucs");
    run_service_a(&[
        "emit-synthetic-2g",
        dir_compat.to_str().expect("UTF-8 compat dir"),
    ]);
    let compat_bundle =
        load_bundle(&dir_compat).expect("load synthetic-2g without region_nuclides");
    assert!(!compat_bundle.has_region_nuclides());
    assert_eq!(
        compat_bundle.nuclides_for_region(0),
        compat_bundle.nuclides()
    );
    let _ = fs::remove_dir_all(&dir_compat);

    let dir_mr = unique_temp_dir("multireg_collapse");
    let fixtures = service_a_dir().join("test/fixtures");
    let cfg_path = dir_mr.join("build_config_mr.json");
    let cfg = format!(
        r#"{{
  "library_id": "JEFF-3.3-MINI-MR-2G",
  "njoy_version": "2016.78",
  "openmc_version": "0.15.0",
  "allow_upscatter": false,
  "region_ids": ["ic_mox", "steel_refl"],
  "gendf_files": ["{gendf}"],
  "mf1_mt458_files": ["{mt458}"],
  "mf8_mt457_files": ["{mt457}"],
  "mf8_mt454_files": ["{mt454}"],
  "mf8_mt459_files": ["{mt459}"],
  "target_bounds_ev": [1.0e7, 1.0e5, 1.0e-5],
  "auto_slowing_down": true,
  "state_branches": false,
  "bell_factor": 1.20,
  "mean_chord_cm": [0.60, 0.80],
  "dancoff": [0.35, 0.35, 0.35, 0.35, 0.15, 0.15, 0.15, 0.15]
}}"#,
        gendf = fixtures.join("mini_4g.gendf").display(),
        mt458 = fixtures.join("u235_mf1_458.endf").display(),
        mt457 = fixtures.join("pu239_mf8_457.endf").display(),
        mt454 = fixtures.join("u235_mf8_454_459.endf").display(),
        mt459 = fixtures.join("u235_mf8_454_459.endf").display(),
    );
    fs::write(&cfg_path, cfg).expect("write multireg config");
    let out_dir = dir_mr.join("bundle");
    run_service_a(&[
        "build-from-endf",
        cfg_path.to_str().expect("UTF-8 cfg"),
        out_dir.to_str().expect("UTF-8 out"),
    ]);

    let bundle = load_bundle(&out_dir).expect("load multi-region collapsed bundle");
    assert!(bundle.has_region_nuclides(), "expected /region_nuclides/");
    let r0 = bundle.nuclides_for_region(0);
    let r1 = bundle.nuclides_for_region(1);
    assert_eq!(r0.len(), bundle.nuclides().len());
    assert_eq!(r1.len(), bundle.nuclides().len());
    assert_eq!(r0, bundle.nuclides(), "driver region 0 matches /nuclides/");
    let max_diff = r0[0]
        .sigma_inf
        .iter()
        .zip(&r1[0].sigma_inf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1.0e-6,
        "expected distinct regional sigma_inf for ic_mox vs steel_refl, got max_diff={max_diff:e}"
    );
    let _ = fs::remove_dir_all(&dir_mr);
}
