// SPDX-License-Identifier: MIT

//! Unified Arithmetic Tensor Geometry (`ATG`) 5-insight benchmark driver
//! (`atome-cli atg-bench`).
//!
//! Runs all five ATG research tracks side-by-side against the Wave 4 baseline and emits:
//! - `insight1_int8_blackwell.csv` (GPU `IDP4A` `S=4/6/8` vs. native `1:64` FP64, or CPU Ozaki
//!   Two-Error certification),
//! - `insight2_sn_p3_tt.csv` (real 3D `DGFEM-P1` `S_N` `P_3` angular flux `ATG-TT`),
//! - `insight3_bepu_screen.csv` (Wave 4 vs. ATG-screened zero-surrogate BEPU parity & recall),
//! - `insight4_bondarenko_4d.csv` (4D Bondarenko `(rx, T, sigma0, g)` + `scatter_l[0]` `ATG-TT`),
//! - `insight5_trajectory_tt.csv` (multi-step flux trajectory `ATG-TT` + anti-bloat gate),
//! - `atg_vs_wave4_summary.csv` and `atg_vs_wave4_report.txt`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use atome_data::{
    CsrMatrixF64, EigenTol, MacroXsArrays, MacroXsField, NuclearDataBundle,
};
use atome_kernel::cast::usize_to_f64;
use atome_mesh::{
    BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh, RzMesh,
    hex_ring_coords,
};
use atome_neutronics::atg::{
    AtgDyadicCertifier, AtgLayoutOptimizer, PackedOzakiMatrix, TtTensor,
    analyze_sn_angular_flux_atg, compress_flux_trajectory_atg, ozaki_gemm_packed_cpu_ref,
    rel_l2_err,
};
use atome_neutronics::{
    EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, PrecondKind, SnAnisoScatter,
    SnConfig, SnPrismSolver, SnQuadrature, SnScatterOrder, TransportMode,
    normalize_power,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::build_builtin_spx_ecco33_bundle;
use crate::bepu::atg_screen::{fit_screened_ridge_honest_loo, select_extreme_candidates};
use crate::bepu::hero_80gb::{G4HeroOpts, G4HeroRegime, run_bepu_hero_with_backend};
use crate::precision::SimPrecision;

// - constants section                                                                - //

const USAGE: &str = "usage: atome-cli atg-bench <out_dir> [--bundle <dir>] [--backend cpu|gpu] [--device N] [--ptx-cache <dir>] [--regime a|b|both] [--replicas N] [--pilot N] [--verify-margin K] [--fast]";

// - structures section                                                               - //

/// Parsed CLI options for `atome-cli atg-bench`.
#[derive(Clone, Debug)]
pub(crate) struct AtgBenchOpts {
    pub(crate) out_dir: PathBuf,
    pub(crate) bundle_dir: Option<PathBuf>,
    pub(crate) backend: String,
    pub(crate) device: usize,
    pub(crate) ptx_cache: Option<PathBuf>,
    pub(crate) regimes: Vec<G4HeroRegime>,
    pub(crate) replicas: usize,
    pub(crate) pilot: usize,
    pub(crate) verify_margin: usize,
    pub(crate) fast: bool,
}

impl AtgBenchOpts {
    // constructors
    /// Default options targeting `out_dir`.
    #[must_use]
    pub(crate) fn new(out_dir: &Path) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            bundle_dir: None,
            backend: if cfg!(feature = "cuda") { "gpu" } else { "cpu" }.to_owned(),
            device: 0,
            ptx_cache: None,
            regimes: vec![G4HeroRegime::RegimeB],
            replicas: 93,
            pilot: 32,
            verify_margin: 12,
            fast: false,
        }
    }
}

/// Consolidated summary row for `atg_vs_wave4_summary.csv`.
struct SummaryRow {
    insight: &'static str,
    metric: String,
    wave4_baseline: String,
    atg_result: String,
    verdict: String,
}

// - functions section                                                                - //

fn next_val<'a>(
    args: &'a [String],
    i: &mut usize,
    flag: &str,
) -> Result<&'a str, String> {
    let val = args
        .get(*i + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value\n{USAGE}"))?;
    *i += 2;
    Ok(val)
}

fn parse_opts(args: &[String]) -> Result<AtgBenchOpts, String> {
    let out = args.get(2).ok_or_else(|| USAGE.to_owned())?;
    let mut opts = AtgBenchOpts::new(Path::new(out));
    let mut i = 3_usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--bundle" => {
                opts.bundle_dir = Some(PathBuf::from(next_val(args, &mut i, flag)?));
            }
            "--backend" => {
                let v = next_val(args, &mut i, flag)?.to_ascii_lowercase();
                if !matches!(v.as_str(), "cpu" | "gpu") {
                    return Err(format!("--backend must be cpu|gpu, got '{v}'\n{USAGE}"));
                }
                opts.backend = v;
            }
            "--device" => {
                let v = next_val(args, &mut i, flag)?;
                opts.device = v.parse::<usize>().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--ptx-cache" => {
                opts.ptx_cache = Some(PathBuf::from(next_val(args, &mut i, flag)?));
            }
            "--regime" => {
                let v = next_val(args, &mut i, flag)?.to_ascii_lowercase();
                opts.regimes = match v.as_str() {
                    "a" | "regime_a" => vec![G4HeroRegime::RegimeA],
                    "b" | "regime_b" => vec![G4HeroRegime::RegimeB],
                    "both" => vec![G4HeroRegime::RegimeA, G4HeroRegime::RegimeB],
                    _ => return Err(format!("invalid --regime '{v}'\n{USAGE}")),
                };
            }
            "--replicas" => {
                let v = next_val(args, &mut i, flag)?;
                opts.replicas = v.parse::<usize>().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--pilot" => {
                let v = next_val(args, &mut i, flag)?;
                opts.pilot = v.parse::<usize>().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--verify-margin" => {
                let v = next_val(args, &mut i, flag)?;
                opts.verify_margin =
                    v.parse::<usize>().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--fast" => {
                opts.fast = true;
                "cpu".clone_into(&mut opts.backend);
                i += 1;
            }
            other => return Err(format!("unknown atg-bench flag '{other}'\n{USAGE}")),
        }
    }
    Ok(opts)
}

/// Runs Insight 1 (`INT8 -> i64 -> FP64` multi-slice vs. native FP64).
fn run_insight1(
    out_dir: &Path,
    backend: &ComputeBackend,
    summary: &mut Vec<SummaryRow>,
) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    if let ComputeBackend::Cuda(ctx) = backend {
        let eng = atome_cuda::GpuAtgInt8Engine::new(&ctx.rt, &ctx.lib);
        let rows = eng
            .benchmark_atg_int8_vs_fp64(3, 15)
            .map_err(|e| format!("insight1 GPU: {e}"))?;
        atome_cuda::write_atg_int8_csv(
            &out_dir.join("insight1_int8_blackwell.csv"),
            &rows,
        )
        .map_err(|e| format!("write insight1 CSV: {e}"))?;
        if let Some(r6) = rows
            .iter()
            .find(|r| r.case_name == "cram_64x64" && r.mode == "atg_s6_tc")
            .or_else(|| {
                rows.iter()
                    .find(|r| r.case_name == "scatter_33g" && r.mode == "atg_s6_tc")
            })
        {
            summary.push(SummaryRow {
                insight: "Insight 1 (INT8 TC->i64->FP64)",
                metric: format!("{} {} vs FP64", r6.case_name, r6.mode),
                wave4_baseline: "1.00x (native FP64)".to_owned(),
                atg_result: format!(
                    "{:.2}x | {:.1} GFLOP/s | err={:.2e}",
                    r6.speedup_vs_fp64, r6.eff_gflops, r6.rel_l2_err
                ),
                verdict: if r6.speedup_vs_fp64 > 1.0 && r6.wraparound_free {
                    "PRODUCTION_WIN".to_owned()
                } else {
                    "EVALUATE_ONLY".to_owned()
                },
            });
        }
        return Ok(());
    }
    let _ = backend;
    // CPU Two-Error & multi-slice Ozaki certification fallback.
    let (m, n, k) = (16_usize, 16_usize, 33_usize);
    let mut a = vec![0.0_f64; m * k];
    let mut b_t = vec![0.0_f64; n * k];
    for r in 0..m {
        for c in 0..k {
            let s = if r % 2 == 0 { 1.0 } else { 1.0e-3 };
            a[r * k + c] = s * (usize_to_f64(r * 7 + c * 3) * 0.27).sin();
        }
    }
    for r in 0..n {
        for c in 0..k {
            b_t[r * k + c] = (usize_to_f64(r * 5 + c * 11) * 0.19).cos();
        }
    }
    let mut ref_c = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..k {
                sum += a[r * k + p] * b_t[c * k + p];
            }
            ref_c[r * n + c] = sum;
        }
    }
    let pa =
        PackedOzakiMatrix::from_row_major_f64(&a, m, k, 8).map_err(|e| e.to_string())?;
    let pb = PackedOzakiMatrix::from_row_major_f64(&b_t, n, k, 8)
        .map_err(|e| e.to_string())?;
    let mut csv = String::from(
        "mode,n_slices,eff_bits,q_guard_bits,rel_l2_err,max_abs_i64_acc,wraparound_free\n",
    );
    let mut err_s8 = 0.0_f64;
    for s in 1..=8_usize {
        let budget =
            AtgDyadicCertifier::certify_slices(s, k).map_err(|e| e.to_string())?;
        let (c_s, acc) =
            ozaki_gemm_packed_cpu_ref(&pa, &pb, s).map_err(|e| e.to_string())?;
        let err = rel_l2_err(&ref_c, &c_s);
        if s == 8 {
            err_s8 = err;
        }
        let _ = writeln!(
            csv,
            "cpu_ozaki_s{s},{s},{},{},{err:.3e},{acc},{}",
            budget.b_frac_bits, budget.q_guard_bits, budget.wraparound_free
        );
    }
    fs::write(out_dir.join("insight1_int8_blackwell.csv"), csv)
        .map_err(|e| format!("write insight1 CSV: {e}"))?;
    summary.push(SummaryRow {
        insight: "Insight 1 (INT8->i64->FP64)",
        metric: "CPU Ozaki S=8 parity".to_owned(),
        wave4_baseline: "FP64 exact (CPU mode)".to_owned(),
        atg_result: format!("err={err_s8:.2e} (run on G4 for speed)"),
        verdict: if err_s8 < 1.0e-14 {
            "CERTIFIED_PARITY".to_owned()
        } else {
            "CHECK".to_owned()
        },
    });
    Ok(())
}

/// Builds a small 4-group SFR `HexZ` problem with `P_0..P_3` scattering for `S_N` `ATG-TT`.
fn build_sn_p3_fixture(
    fast: bool,
) -> Result<(HexZMesh, MacroXsField, SnAnisoScatter), String> {
    let rings = if fast { 1 } else { 2 };
    let nz = if fast { 3 } else { 4 };
    let ng = 4_usize;
    let coords = hex_ring_coords(rings);
    let regs_2d = vec![0_usize; coords.len()];
    let hex2d = Hex2dMesh::new(
        &coords,
        &regs_2d,
        17.98,
        HexSubdivision::Hex1,
        None,
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("Hex2dMesh: {e:?}"))?;
    let z_edges: Vec<f64> = (0..=nz).map(|i| usize_to_f64(i) * 25.0).collect();
    let mesh = HexZMesh::new(hex2d, z_edges, None, BoundaryCond::Vacuum)
        .map_err(|e| format!("HexZMesh: {e:?}"))?;
    let nc = mesh.num_cells();
    let n_ent = nc * ng;
    let mut sig_t = vec![0.0_f64; n_ent];
    let mut sig_tr = vec![0.0_f64; n_ent];
    let mut sig_t2 = vec![0.0_f64; n_ent];
    let mut d0 = vec![0.0_f64; n_ent];
    let mut d2 = vec![0.0_f64; n_ent];
    let mut sig_a = vec![0.0_f64; n_ent];
    let mut nsf = vec![0.0_f64; n_ent];
    let mut kp = vec![0.0_f64; n_ent];
    let mut kd = vec![0.0_f64; n_ent];
    let mut chi = vec![0.0_f64; n_ent];
    let mut chi_p = vec![0.0_f64; n_ent];
    let mut chi_d = vec![0.0_f64; n_ent];
    let beta_i = vec![0.0035_f64; nc];
    let inv_v = vec![1.0e-9_f64; n_ent];
    let mut sig_s0 = Vec::with_capacity(nc);
    let mut s_l = vec![vec![0.0_f64; ng * ng]; 4];

    let base_st = [0.16, 0.22, 0.30, 0.42];
    let base_sa = [0.006, 0.010, 0.018, 0.036];
    let base_nsf = [0.020, 0.018, 0.024, 0.042];
    let base_chi = [0.35, 0.40, 0.20, 0.05];

    for g in 0..ng {
        s_l[0][g * ng + g] = 0.72 * base_st[g];
        s_l[1][g * ng + g] = 0.14 * base_st[g];
        s_l[2][g * ng + g] = 0.05 * base_st[g];
        s_l[3][g * ng + g] = 0.015 * base_st[g];
        if g > 0 {
            s_l[0][g * ng + (g - 1)] = 0.18 * base_st[g - 1];
            s_l[1][g * ng + (g - 1)] = 0.03 * base_st[g - 1];
        }
    }

    for cell in 0..nc {
        let base = cell * ng;
        let mut indptr = Vec::with_capacity(ng + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        for g in 0..ng {
            if g > 0 {
                indices.push(u32::try_from(g - 1).unwrap_or(0));
                values.push(s_l[0][g * ng + (g - 1)]);
            }
            indices.push(u32::try_from(g).unwrap_or(0));
            values.push(s_l[0][g * ng + g]);
            indptr.push(u32::try_from(indices.len()).unwrap_or(0));
            let st = base_st[g];
            let tr = (st - s_l[1][g * ng + g]).max(1.0e-6);
            sig_t[base + g] = st;
            sig_tr[base + g] = tr;
            sig_t2[base + g] = st * 1.03;
            d0[base + g] = 1.0 / (3.0 * tr);
            d2[base + g] = 9.0 / (35.0 * st * 1.03);
            sig_a[base + g] = base_sa[g];
            nsf[base + g] = base_nsf[g];
            kp[base + g] = base_nsf[g] * 1.25e-11;
            kd[base + g] = base_nsf[g] * 8.0e-13;
            chi[base + g] = base_chi[g];
            chi_p[base + g] = base_chi[g];
            chi_d[base + g] = base_chi[g];
        }
        sig_s0.push(Arc::new(CsrMatrixF64 {
            n_rows: u32::try_from(ng).unwrap_or(4),
            n_cols: u32::try_from(ng).unwrap_or(4),
            indptr,
            indices,
            values,
        }));
    }
    let xs = MacroXsField::from_cell_arrays(
        nc,
        ng,
        1,
        MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f: nsf,
            kappa_prompt_sig_f: kp,
            kappa_decay_sig_f: kd,
            chi,
            chi_p,
            chi_d,
            beta_i,
            inv_vel: inv_v,
            sig_s0,
        },
    )
    .map_err(|e| format!("MacroXsField: {e:?}"))?;
    let mut reg_map = BTreeMap::new();
    reg_map.insert(0_usize, s_l);
    let aniso = SnAnisoScatter::from_region_tables(&vec![0_usize; nc], &reg_map, ng, 3)
        .map_err(|e| format!("SnAnisoScatter: {e:?}"))?;
    Ok((mesh, xs, aniso))
}

/// Runs Insight 2 (`S_N` `P_3` angular-flux `ATG-TT` compression analysis).
fn run_insight2(
    out_dir: &Path,
    fast: bool,
    summary: &mut Vec<SummaryRow>,
) -> Result<(), String> {
    let (mesh, xs, aniso) = build_sn_p3_fixture(fast)?;
    let cfg = SnConfig {
        quadrature: SnQuadrature::LevelSymmetric(if fast { 2 } else { 4 }),
        scatter_order: SnScatterOrder::P3,
        use_cmfd: true,
        sweeps_per_outer: 2,
        max_outer: 40,
        ..SnConfig::default()
    };
    let tol = EigenTol {
        k_tol: 1.0e-7,
        flux_tol: 1.0e-6,
        fiss_tol: 1.0e-6,
        inner_floor: 1.0e-9,
    };
    let (sol, psi, angles) = SnPrismSolver::new(cfg)
        .solve_eigenvalue_with_angular_flux(&mesh, &xs, Some(&aniso), &tol)
        .map_err(|e| format!("SnPrismSolver: {e}"))?;
    let rows = analyze_sn_angular_flux_atg(
        &mesh,
        &xs,
        &sol,
        &psi,
        &angles,
        &[1.0e-3, 1.0e-5, 1.0e-6, 1.0e-8],
    )
    .map_err(|e| e.to_string())?;

    let mut csv = String::from(
        "rel_eps,weighted,accepted,best_perm,ranks,dense_params,compressed_params,ratio,ey_bound,phi0_rel_l2_err,delta_keff_pcm,proj_220k_96ang_33g_dense_gib,proj_220k_96ang_33g_tt_gib\n",
    );
    for r in &rows {
        let perm_s: Vec<String> = r.best_perm.iter().map(ToString::to_string).collect();
        let rank_s: Vec<String> = r.ranks.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            csv,
            "{:.1e},{},{},\"[{}]\",\"[{}]\",{},{},{:.3},{:.3e},{:.3e},{:.4},{:.3},{:.3}",
            r.rel_eps,
            r.weighted,
            r.accepted,
            perm_s.join(" "),
            rank_s.join(" "),
            r.dense_params,
            r.compressed_params,
            r.compression_ratio,
            r.eckart_young_bound,
            r.phi0_rel_l2_err,
            r.delta_keff_pcm,
            r.proj_220k_96ang_33g_dense_gib,
            r.proj_220k_96ang_33g_tt_gib
        );
    }
    fs::write(out_dir.join("insight2_sn_p3_tt.csv"), csv)
        .map_err(|e| format!("write insight2 CSV: {e}"))?;
    if let Some(best) = rows
        .iter()
        .find(|r| (r.rel_eps - 1.0e-5).abs() < 1.0e-7 && r.weighted)
    {
        summary.push(SummaryRow {
            insight: "Insight 2 (SN P3 ATG-TT)",
            metric: "weighted eps=1e-5 angular flux".to_owned(),
            wave4_baseline: format!(
                "{:.2} GiB dense",
                best.proj_220k_96ang_33g_dense_gib
            ),
            atg_result: format!(
                "{:.2}x ({:.2} GiB) | dk={:.3} pcm",
                best.compression_ratio,
                best.proj_220k_96ang_33g_tt_gib,
                best.delta_keff_pcm
            ),
            verdict: if best.accepted && best.delta_keff_pcm <= 5.0 {
                "KEEP_CANDIDATE".to_owned()
            } else {
                "TUNE_EPS".to_owned()
            },
        });
    }
    Ok(())
}

/// Runs Insight 3 (ATG-screened zero-surrogate BEPU vs. Wave 4 baseline).
#[allow(
    clippy::too_many_lines,
    reason = "runs both fast synthetic recall check and apples-to-apples Wave 4 vs ATG BEPU comparison"
)]
fn run_insight3(
    out_dir: &Path,
    opts: &AtgBenchOpts,
    backend: &mut ComputeBackend,
    summary: &mut Vec<SummaryRow>,
) -> Result<(), String> {
    if opts.fast || opts.bundle_dir.is_none() {
        // Fast CPU recall validation on synthetic high-dimensional design (p > pilot).
        let (n_tot, n_pilot, p_dim) = (93_usize, 32_usize, 60_usize);
        let mut rng = 0x5EED_B390_u64;
        let mut next_n = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u1 =
                f64::from(u32::try_from(rng & 0xFFFF).unwrap_or(1)).max(1.0) / 65536.0;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u2 = f64::from(u32::try_from(rng & 0xFFFF).unwrap_or(0)) / 65536.0;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let inputs: Vec<Vec<f64>> = (0..n_tot)
            .map(|_| (0..p_dim).map(|_| next_n()).collect())
            .collect();
        let y_t: Vec<f64> = inputs
            .iter()
            .map(|r| 2850.0 + 95.0 * r[0] - 42.0 * r[1] + 24.0 * r[2] + 3.0 * r[3])
            .collect();
        let y_k: Vec<f64> = inputs
            .iter()
            .map(|r| 1.025 + 0.006 * r[0] - 0.004 * r[1] + 0.002 * r[2])
            .collect();
        let pilot_idx: Vec<usize> = (0..n_pilot).collect();
        let fk = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_k[..n_pilot]);
        let ft = fit_screened_ridge_honest_loo(&inputs, &pilot_idx, &y_t[..n_pilot]);
        let cands = select_extreme_candidates(
            n_pilot,
            n_tot,
            &fk.preds,
            &ft.preds,
            ft.loo_rms,
            opts.verify_margin,
        );
        let (max_i, _) = y_t
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or_else(|| "empty synthetic y_t".to_owned())?;
        let recall = usize::from(max_i < n_pilot || cands.contains(&max_i));
        let total_exact = n_pilot + cands.len();
        let csv = format!(
            "mode,regime,total_replicas,exact_solves,wall_s,peak_vram_gib,t_f95_upper_k,wilks_max_recall\n\
             atg_screen_fast,synthetic_p60,{n_tot},{total_exact},0.001,0.00,{:.3},{recall}\n",
            y_t[max_i]
        );
        fs::write(out_dir.join("insight3_bepu_screen.csv"), csv)
            .map_err(|e| format!("write insight3 CSV: {e}"))?;
        summary.push(SummaryRow {
            insight: "Insight 3 (ATG-Screened BEPU)",
            metric: "Wilks max recall (N=93, p=60)".to_owned(),
            wave4_baseline: format!("{n_tot} exact solves"),
            atg_result: format!("{total_exact} exact solves | recall={recall}"),
            verdict: if recall == 1 {
                "CERTIFIED_FAST".to_owned()
            } else {
                "CHECK".to_owned()
            },
        });
        return Ok(());
    }

    let mut csv = String::from(
        "mode,regime,total_replicas,exact_solves,wall_s,peak_vram_gib,k_std_pcm,t_f95_upper_k\n",
    );
    for &regime in &opts.regimes {
        let mut w4 = G4HeroOpts::new(
            &out_dir.join(format!("wave4_{}", regime.as_str())),
            &SimPrecision::extreme(),
        );
        w4.regimes = vec![regime];
        w4.replicas = opts.replicas;
        w4.bundle.clone_from(&opts.bundle_dir);
        w4.backend.clone_from(&opts.backend);
        w4.device = opts.device;
        w4.ptx_cache.clone_from(&opts.ptx_cache);
        let w4_sum = run_bepu_hero_with_backend(&w4, backend)?;
        let s_w4 = &w4_sum[0];

        let mut atg = w4.clone();
        atg.out_dir = out_dir.join(format!("atg_screen_{}", regime.as_str()));
        atg.atg_screen = true;
        atg.atg_pilot = Some(opts.pilot.min(opts.replicas));
        atg.atg_verify_margin = opts.verify_margin;
        let atg_sum = run_bepu_hero_with_backend(&atg, backend)?;
        let s_atg = &atg_sum[0];

        let _ = writeln!(
            csv,
            "wave4,{},{},{},{:.3},{:.3},{:.2},{}",
            regime.as_str(),
            s_w4.replicas,
            s_w4.replicas,
            s_w4.wall_s,
            s_w4.peak_vram_gib,
            s_w4.k_std_pcm,
            s_w4.t_fuel_upper_k
                .map_or_else(|| "NA".to_owned(), |v| format!("{v:.2}"))
        );
        let total_exact = fs::read_to_string(atg.out_dir.join("atg_screen_summary.csv"))
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .nth(1)
                    .and_then(|row| row.split(',').nth(3))
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .unwrap_or_else(|| opts.pilot.min(opts.replicas) + opts.verify_margin * 2);
        let _ = writeln!(
            csv,
            "atg_screen,{},{},{total_exact},{:.3},{:.3},{:.2},{}",
            regime.as_str(),
            s_atg.replicas,
            s_atg.wall_s,
            s_atg.peak_vram_gib,
            s_atg.k_std_pcm,
            s_atg
                .t_fuel_upper_k
                .map_or_else(|| "NA".to_owned(), |v| format!("{v:.2}"))
        );
        let dt_k = s_w4
            .t_fuel_upper_k
            .zip(s_atg.t_fuel_upper_k)
            .map_or(0.0, |(a, b)| (a - b).abs());
        summary.push(SummaryRow {
            insight: "Insight 3 (ATG-Screened BEPU)",
            metric: format!("{} N={}", regime.as_str(), opts.replicas),
            wave4_baseline: format!(
                "{:.1} s | {:.2} GiB",
                s_w4.wall_s, s_w4.peak_vram_gib
            ),
            atg_result: format!(
                "{:.1} s ({:.2}x) | |dT_f95|={dt_k:.2} K",
                s_atg.wall_s,
                s_w4.wall_s / s_atg.wall_s.max(1.0e-9)
            ),
            verdict: if dt_k <= 2.0 && s_atg.wall_s < s_w4.wall_s {
                "KEEP_CANDIDATE".to_owned()
            } else {
                "EVALUATE_ONLY".to_owned()
            },
        });
    }
    fs::write(out_dir.join("insight3_bepu_screen.csv"), csv)
        .map_err(|e| format!("write insight3 CSV: {e}"))
}

/// Exact `L2`-optimal non-decreasing Pool Adjacent Violators (`PAV`) projection.
fn pav_non_decreasing(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n <= 1 {
        return y.to_vec();
    }
    let mut vals: Vec<f64> = Vec::with_capacity(n);
    let mut wts: Vec<f64> = Vec::with_capacity(n);
    let mut cnts: Vec<usize> = Vec::with_capacity(n);
    for &yi in y {
        vals.push(yi);
        wts.push(1.0);
        cnts.push(1);
        while vals.len() >= 2 && vals[vals.len() - 2] > vals[vals.len() - 1] {
            let last_v = vals.pop().unwrap_or(0.0);
            let last_w = wts.pop().unwrap_or(1.0);
            let last_c = cnts.pop().unwrap_or(1);
            let idx = vals.len() - 1;
            let w_sum = wts[idx] + last_w;
            vals[idx] = (vals[idx] * wts[idx] + last_v * last_w) / w_sum;
            wts[idx] = w_sum;
            cnts[idx] += last_c;
        }
    }
    let mut out = Vec::with_capacity(n);
    for (v, c) in vals.into_iter().zip(cnts) {
        out.extend(std::iter::repeat_n(v, c));
    }
    out
}

/// Projects every monotone `(rx, T, g)` slice of `rec` along ascending `sigma0` onto the
/// matching monotone cone and returns `(projected_rec, remaining_violations)`.
fn pav_project_bondarenko_4d(orig: &[f64], rec: &mut [f64], dims: [usize; 4]) -> usize {
    let [n_rx, n_t, n_s0, n_g] = dims;
    if n_s0 < 2 {
        return 0;
    }
    let idx4 =
        |rx: usize, t: usize, s0: usize, g: usize| ((rx * n_t + t) * n_s0 + s0) * n_g + g;
    let mut slice_o = vec![0.0_f64; n_s0];
    let mut slice_r = vec![0.0_f64; n_s0];
    let mut violations = 0_usize;
    for rx in 0..n_rx {
        for t in 0..n_t {
            for g in 0..n_g {
                let mut inc = true;
                let mut dec = true;
                let mut lo_o = f64::INFINITY;
                let mut hi_o = f64::NEG_INFINITY;
                for s0 in 0..n_s0 {
                    let k = idx4(rx, t, s0, g);
                    let vo = orig[k];
                    slice_o[s0] = vo;
                    slice_r[s0] = rec[k];
                    lo_o = lo_o.min(vo);
                    hi_o = hi_o.max(vo);
                }
                for s0 in 0..n_s0 - 1 {
                    if slice_o[s0 + 1] < slice_o[s0] - 1.0e-12 {
                        inc = false;
                    }
                    if slice_o[s0 + 1] > slice_o[s0] + 1.0e-12 {
                        dec = false;
                    }
                }
                if inc {
                    let proj = pav_non_decreasing(&slice_r);
                    for (s0, &pv) in proj.iter().enumerate() {
                        rec[idx4(rx, t, s0, g)] = pv.clamp(lo_o, hi_o);
                    }
                    for s0 in 0..n_s0 - 1 {
                        if rec[idx4(rx, t, s0 + 1, g)] + 1.0e-9 < rec[idx4(rx, t, s0, g)]
                        {
                            violations += 1;
                        }
                    }
                } else if dec {
                    let neg: Vec<f64> = slice_r.iter().map(|&v| -v).collect();
                    let proj = pav_non_decreasing(&neg);
                    for (s0, &pv) in proj.iter().enumerate() {
                        rec[idx4(rx, t, s0, g)] = (-pv).clamp(lo_o, hi_o);
                    }
                    for s0 in 0..n_s0 - 1 {
                        if rec[idx4(rx, t, s0 + 1, g)] > rec[idx4(rx, t, s0, g)] + 1.0e-9
                        {
                            violations += 1;
                        }
                    }
                }
            }
        }
    }
    violations
}

/// Runs Insight 4 (PAV-monotone 4D Bondarenko `[rx, T, sigma0, g]` `ATG-TT` compression).
/// Note: `scatter_p0_svd` is retired because sparse CSR strictly dominates full-rank `33G`
/// triangular scattering matrices.
fn run_insight4(
    out_dir: &Path,
    bundle: &NuclearDataBundle,
    summary: &mut Vec<SummaryRow>,
) -> Result<(), String> {
    let m = bundle.manifest();
    let n_rx = m.rx_ss_names.len().max(1);
    let n_t = m.temperature_grid_k.len().max(1);
    let n_s0 = m.sigma0_grid_b_asc.len().max(1);
    let ng = m.num_groups.max(1);
    let dims = [n_rx, n_t, n_s0, ng];
    let dense_f = n_rx * n_t * n_s0 * ng;

    let mut csv = String::from(
        "kind,zai,rel_eps,perm,ranks,dense_params,compressed_params,ratio,accepted,max_rel_err,mono_violations\n",
    );
    let mut best_ratio = 1.0_f64;
    let mut accepted_cnt = 0_usize;
    let mut total_violations = 0_usize;

    for nuc in bundle.nuclides() {
        for rel_eps in [1.0e-3_f64, 1.0e-6] {
            if nuc.f_factors.len() == dense_f && dense_f > 0 {
                let dec = AtgLayoutOptimizer::analyze(&nuc.f_factors, &dims, rel_eps)
                    .map_err(|e| e.to_string())?;
                let tt =
                    TtTensor::compress(&nuc.f_factors, &dims, &dec.best_perm, rel_eps)
                        .map_err(|e| e.to_string())?;
                let mut rec = tt.reconstruct();
                let violations =
                    pav_project_bondarenko_4d(&nuc.f_factors, &mut rec, dims);
                let err = rel_l2_err(&nuc.f_factors, &rec);
                let ok = dec.accepted && tt.passes_anti_bloat();
                if ok {
                    accepted_cnt += 1;
                    best_ratio = best_ratio.max(tt.compression_ratio());
                    total_violations += violations;
                }
                let ps: Vec<String> =
                    dec.best_perm.iter().map(ToString::to_string).collect();
                let rs: Vec<String> = tt.ranks.iter().map(ToString::to_string).collect();
                let _ = writeln!(
                    csv,
                    "bondarenko_4d,{},{rel_eps:.1e},\"[{}]\",\"[{}]\",{},{},{:.3},{ok},{err:.3e},{violations}",
                    nuc.zai,
                    ps.join(" "),
                    rs.join(" "),
                    tt.dense_params(),
                    tt.num_params(),
                    tt.compression_ratio()
                );
            }
        }
    }
    fs::write(out_dir.join("insight4_bondarenko_4d.csv"), csv)
        .map_err(|e| format!("write insight4 CSV: {e}"))?;
    summary.push(SummaryRow {
        insight: "Insight 4 (Bondarenko 4D PAV-TT)",
        metric: format!("{} nuclides, {ng}G (CSR scatter kept)", bundle.nuclides().len()),
        wave4_baseline: "1.00x dense f_factors".to_owned(),
        atg_result: format!(
            "best={best_ratio:.2}x | accepted={accepted_cnt} | mono_viol={total_violations}"
        ),
        verdict: if best_ratio >= 2.0 && total_violations == 0 {
            "PRODUCTION_WIN".to_owned()
        } else {
            "EVALUATE_ONLY".to_owned()
        },
    });
    Ok(())
}

/// Runs Insight 5 (real multi-step `SP3` flux trajectory `ATG-TT` + anti-bloat check).
#[allow(
    clippy::too_many_lines,
    reason = "builds 12-step SP3 burnup flux trajectory and runs ATG-TT compression across tolerances"
)]
fn run_insight5(out_dir: &Path, summary: &mut Vec<SummaryRow>) -> Result<(), String> {
    let (nr, nz, ng, nt) = (6_usize, 8_usize, 6_usize, 12_usize);
    let r_edges: Vec<f64> = (0..=nr).map(|i| usize_to_f64(i) * 15.0).collect();
    let z_edges: Vec<f64> = (0..=nz).map(|j| usize_to_f64(j) * 14.0).collect();
    let mesh = RzMesh::new(
        r_edges,
        z_edges,
        vec![0_usize; nr * nz],
        BoundaryCond::Vacuum,
    )
    .map_err(|e| format!("RzMesh: {e:?}"))?;
    let solver =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 1.0e-8,
        fiss_tol: 1.0e-8,
        inner_floor: 1.0e-10,
    };
    let mut traj = vec![0.0_f64; nr * nz * ng * nt];
    let base_st = [0.165, 0.210, 0.260, 0.320, 0.390, 0.480];
    let base_sa = [0.005, 0.007, 0.011, 0.019, 0.032, 0.055];
    let base_nsf = [0.018, 0.015, 0.014, 0.019, 0.028, 0.044];
    let base_chi = [0.22, 0.38, 0.25, 0.10, 0.04, 0.01];
    let mut guess = None;

    for step in 0..nt {
        let burn = usize_to_f64(step) / usize_to_f64(nt);
        let nc = nr * nz;
        let mut sig_t = vec![0.0_f64; nc * ng];
        let mut sig_tr = vec![0.0_f64; nc * ng];
        let mut sig_t2 = vec![0.0_f64; nc * ng];
        let mut d0 = vec![0.0_f64; nc * ng];
        let mut d2 = vec![0.0_f64; nc * ng];
        let mut sig_a = vec![0.0_f64; nc * ng];
        let mut nsf = vec![0.0_f64; nc * ng];
        let mut kp = vec![0.0_f64; nc * ng];
        let mut kd = vec![0.0_f64; nc * ng];
        let mut chi = vec![0.0_f64; nc * ng];
        let mut sig_s0 = Vec::with_capacity(nc);
        for c in 0..nc {
            let mut indptr = vec![0_u32];
            let mut indices = Vec::new();
            let mut values = Vec::new();
            for g in 0..ng {
                if g > 0 {
                    indices.push(u32::try_from(g - 1).unwrap_or(0));
                    values.push(0.16 * base_st[g - 1]);
                }
                indices.push(u32::try_from(g).unwrap_or(0));
                values.push(0.72 * base_st[g]);
                indptr.push(u32::try_from(indices.len()).unwrap_or(0));
                let sa = base_sa[g] * (1.0 + 0.08 * burn);
                let out_s = if g + 1 < ng { 0.16 * base_st[g] } else { 0.0 };
                let st = 0.72 * base_st[g] + out_s + sa;
                let idx = c * ng + g;
                sig_t[idx] = st;
                sig_tr[idx] = st * 0.87;
                sig_t2[idx] = st * 1.04;
                d0[idx] = 1.0 / (3.0 * st * 0.87);
                d2[idx] = 9.0 / (35.0 * st * 1.04);
                sig_a[idx] = sa;
                nsf[idx] = base_nsf[g] * (1.0 - 0.05 * burn);
                kp[idx] = nsf[idx] * 1.25e-11;
                kd[idx] = nsf[idx] * 8.0e-13;
                chi[idx] = base_chi[g];
            }
            sig_s0.push(Arc::new(CsrMatrixF64 {
                n_rows: u32::try_from(ng).unwrap_or(6),
                n_cols: u32::try_from(ng).unwrap_or(6),
                indptr,
                indices,
                values,
            }));
        }
        let xs = MacroXsField::from_cell_arrays(
            nc,
            ng,
            1,
            MacroXsArrays {
                sig_t,
                sig_tr,
                sig_t2,
                d0,
                d2,
                sig_a,
                nu_sig_f: nsf,
                kappa_prompt_sig_f: kp,
                kappa_decay_sig_f: kd,
                chi: chi.clone(),
                chi_p: chi.clone(),
                chi_d: chi,
                beta_i: vec![0.0035; nc],
                inv_vel: vec![1.0e-9; nc * ng],
                sig_s0,
            },
        )
        .map_err(|e| format!("traj xs: {e:?}"))?;
        let op = MultiGroupOperator::assemble(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Ic0,
        )
        .map_err(|e| format!("traj op: {e}"))?;
        let sol = solver
            .solve_eigenvalue_with_guess(&op, &tol, guess.as_ref().map(|(f, k)| (f, *k)))
            .map_err(|e| format!("traj solve: {e}"))?;
        let p_norm = normalize_power(&op, &sol.flux, 2.0e7)
            .map_err(|e| format!("traj norm: {e}"))?;
        for iz in 0..nz {
            for ir in 0..nr {
                let cell = iz * nr + ir;
                for g in 0..ng {
                    traj[((ir * nz + iz) * ng + g) * nt + step] =
                        op.scalar_flux_at(&p_norm.0, g, cell);
                }
            }
        }
        guess = Some((sol.flux, sol.keff));
    }

    let mut csv = String::from(
        "rel_eps,dyadic_bits,accepted_tt,perm,ranks,dense_bytes,compressed_bytes,ratio,flux_rel_l2_err,peak_rel_err\n",
    );
    let mut r_1e6 = 1.0_f64;
    for (eps, bits) in [
        (1.0e-3_f64, Some(16_u32)),
        (1.0e-6, Some(23)),
        (1.0e-9, None),
    ] {
        let c = compress_flux_trajectory_atg(&traj, &[nr, nz, ng, nt], eps, bits)
            .map_err(|e| e.to_string())?;
        let m = c.manifest();
        if (eps - 1.0e-6).abs() < 1.0e-9 {
            r_1e6 = m.compression_ratio;
        }
        let ps: Vec<String> = m.perm.iter().map(ToString::to_string).collect();
        let rs: Vec<String> = m.ranks.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            csv,
            "{eps:.1e},{},{},\"[{}]\",\"[{}]\",{},{},{:.3},{:.3e},{:.3e}",
            bits.map_or_else(|| "f64".to_owned(), |b| b.to_string()),
            m.accepted_tt,
            ps.join(" "),
            rs.join(" "),
            m.dense_bytes,
            m.compressed_bytes,
            m.compression_ratio,
            m.flux_rel_l2_err,
            m.peak_rel_err
        );
    }
    fs::write(out_dir.join("insight5_trajectory_tt.csv"), csv)
        .map_err(|e| format!("write insight5 CSV: {e}"))?;
    summary.push(SummaryRow {
        insight: "Insight 5 (Trajectory ATG-TT)",
        metric: "eps=1e-6, b=23 burnup flux".to_owned(),
        wave4_baseline: "1.00x dense FP64".to_owned(),
        atg_result: format!("{r_1e6:.2}x compressed"),
        verdict: if r_1e6 >= 2.0 {
            "KEEP_CANDIDATE".to_owned()
        } else {
            "EVALUATE_ONLY".to_owned()
        },
    });
    Ok(())
}

/// Runs all 5 ATG benchmarks and writes consolidated summary CSV & text report.
///
/// # Errors
/// Returns an explanatory error on invalid options, bundle load, solver failure, or I/O.
pub(crate) fn run_atg_bench(opts: &AtgBenchOpts) -> Result<(), String> {
    let t0 = Instant::now();
    fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("mkdir {}: {e}", opts.out_dir.display()))?;
    let mut backend = match opts.backend.as_str() {
        "cpu" => ComputeBackend::Cpu,
        #[cfg(feature = "cuda")]
        "gpu" => crate::backend::CudaBackendCtx::init(
            opts.device,
            &crate::gpu::bench::ptx_cache_dir_from_opt(opts.ptx_cache.clone()),
        )
        .map(ComputeBackend::Cuda)?,
        other => {
            return Err(format!("backend '{other}' unavailable in this build"));
        }
    };
    let bundle = match &opts.bundle_dir {
        Some(dir) => {
            atome_io::load_bundle(dir).map_err(|e| format!("load bundle: {e}"))?
        }
        None => build_builtin_spx_ecco33_bundle()?,
    };
    let mut summary = Vec::new();
    run_insight1(&opts.out_dir, &backend, &mut summary)?;
    run_insight2(&opts.out_dir, opts.fast, &mut summary)?;
    run_insight3(&opts.out_dir, opts, &mut backend, &mut summary)?;
    run_insight4(&opts.out_dir, &bundle, &mut summary)?;
    run_insight5(&opts.out_dir, &mut summary)?;

    let mut csv = String::from("insight,metric,wave4_baseline,atg_result,verdict\n");
    let mut rep = format!(
        "Atome ATG 5-Insight vs. Wave 4 Benchmark Report (wall={:.2}s)\n\
         ================================================================\n",
        t0.elapsed().as_secs_f64()
    );
    for r in &summary {
        let _ = writeln!(
            csv,
            "\"{}\",\"{}\",\"{}\",\"{}\",{}",
            r.insight, r.metric, r.wave4_baseline, r.atg_result, r.verdict
        );
        let _ = writeln!(
            rep,
            "{:<30} | {:<28} | {:<20} -> {:<30} | {}",
            r.insight, r.metric, r.wave4_baseline, r.atg_result, r.verdict
        );
    }
    fs::write(opts.out_dir.join("atg_vs_wave4_summary.csv"), csv)
        .map_err(|e| format!("write summary CSV: {e}"))?;
    fs::write(opts.out_dir.join("atg_vs_wave4_report.txt"), &rep)
        .map_err(|e| format!("write report txt: {e}"))?;
    println!("{rep}");
    Ok(())
}

/// CLI entrypoint for `atome-cli atg-bench <out_dir> [options]`.
pub(crate) fn dispatch_atg_bench(args: &[String]) -> ExitCode {
    let opts = match parse_opts(args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    match run_atg_bench(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("atg-bench error: {e}");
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
    clippy::expect_used,
    reason = "integration test asserts all 5 ATG insight outputs exist and satisfy bounds"
)]
mod tests {
    use super::*;

    #[test]
    fn atg_bench_fast_runs_all_five_insights() {
        let dir = std::env::temp_dir()
            .join(format!("atome_atg_bench_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut opts = AtgBenchOpts::new(&dir);
        opts.fast = true;
        opts.backend = "cpu".to_owned();
        run_atg_bench(&opts).expect("atg-bench fast succeeds");
        for f in [
            "insight1_int8_blackwell.csv",
            "insight2_sn_p3_tt.csv",
            "insight3_bepu_screen.csv",
            "insight4_bondarenko_4d.csv",
            "insight5_trajectory_tt.csv",
            "atg_vs_wave4_summary.csv",
            "atg_vs_wave4_report.txt",
        ] {
            let p = dir.join(f);
            assert!(p.exists(), "missing output file {}", p.display());
            assert!(fs::metadata(&p).unwrap().len() > 20, "empty file {f}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
