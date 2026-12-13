//! M8c coupled steady-state BEPU (`docs/M8C_DESIGN.md` §1, ROADMAP Milestone 8c): replicas of
//! the Superphénix hot-full-power state with perturbed nuclear data and thermal-hydraulic
//! closures.
//!
//! A replica is the M7a coupled state of `spx-bench` (Anderson–Picard between the `SP3` core on
//! the bundle's Bondarenko cross sections, with Doppler and sodium feedback, and the Tier-1
//! multi-channel TH), followed by the 117,493-pin reconstruction and the paired peak pins. The
//! replicas run one after the other on the backend (the GPU for the neutronics on CUDA builds).
//!
//! **Nuclear data.** Each replica solves on a perturbed copy of the bundle's nuclide data:
//! - with a schema `2.0.0` bundle, the multipliers are sampled from its `/uq/covariances/`
//!   (`JEFF-3.3` `ERRORR` covariances processed by Service A): per nuclide, `1 + L z` over every
//!   reaction and group (one seeded design per nuclide);
//! - otherwise, synthetic energy-flat relative uncertainties on the main reactions.
//!
//! The reaction multipliers act on the infinite-dilution data: capture, fission, `(n,2n)` (with
//! absorption, removal and total moved by the same amount), `nu` (production, prompt and
//! delayed), the scattering matrices by source group (elastic; the inelastic covariance is
//! folded into it only when there is no elastic one) and the prompt fission spectrum
//! (renormalized). The self-shielding factors are unchanged.
//!
//! **TH closures** (`atome_th::ClosureScales`): fuel conductivity, gap conductance, wall heat
//! transfer (Nusselt) and bundle friction.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use atome_data::{NuclearDataBundle, NuclideCovariance, NuclideData};
use atome_kernel::cast::usize_to_f64;
use atome_th::ClosureScales;
use atome_uq::{
    BatchSolver, CovarianceFactor, Design, EnsembleRun, Parameter, Scheme, UqError, run_ensemble,
};

use crate::backend::ComputeBackend;
use crate::precision::SimPrecision;
use crate::sfr_bench::{SpxBepuOut, SpxBepuSetup};

/// `MT` code of the prompt fission spectrum in the covariance tables (Service A convention).
pub(crate) const MT_CHI: u32 = 1018;

/// Replica outputs.
const OUTPUTS: [&str; 7] = [
    "k_hot",
    "t_fuel_peak_k",
    "t_clad_inner_peak_k",
    "t_na_out_max_k",
    "min_boil_margin_k",
    "peak_pin_w",
    "melt_margin_k",
];

/// The TH closure parameters and their relative standard deviations (usual SFR BEPU ranges:
/// about ±10 % on the fuel conductivity and ±30 % on the gap conductance at two sigma).
fn closure_params() -> Vec<Parameter> {
    vec![
        Parameter::new("fuel_conductivity", 0.05),
        Parameter::new("gap_conductance", 0.15),
        Parameter::new("wall_heat_transfer", 0.10),
        Parameter::new("bundle_friction", 0.10),
    ]
}

/// Synthetic energy-flat nuclear-data uncertainties (one relative standard deviation), used
/// without a covariance bundle: `(label, ZAI, MT, sigma)`.
const SYNTHETIC_ND: [(&str, u32, u32, f64); 12] = [
    ("u238_capture", 922_380, 102, 0.03),
    ("u238_fission", 922_380, 18, 0.05),
    ("pu239_fission", 942_390, 18, 0.02),
    ("pu239_capture", 942_390, 102, 0.08),
    ("pu239_nubar", 942_390, 452, 0.005),
    ("pu240_capture", 942_400, 102, 0.10),
    ("pu240_fission", 942_400, 18, 0.05),
    ("pu241_fission", 942_410, 18, 0.03),
    ("na23_elastic", 110_230, 2, 0.04),
    ("na23_capture", 110_230, 102, 0.10),
    ("fe56_elastic", 260_560, 2, 0.04),
    ("fe56_capture", 260_560, 102, 0.08),
];

/// Per-group multipliers of one reaction of one nuclide.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NdEdit {
    pub(crate) zai: u32,
    pub(crate) mt: u32,
    pub(crate) mult: Vec<f64>,
}

/// Rows of the bundle's `sigma_inf` reaction table, by name.
struct RxRows {
    total: Option<usize>,
    absorption: Option<usize>,
    capture: Option<usize>,
    fission: Option<usize>,
    n2n: Option<usize>,
    nu_fission: Option<usize>,
    dest: Option<usize>,
}

impl RxRows {
    fn of(bundle: &NuclearDataBundle) -> Self {
        let names = &bundle.manifest().rx_names;
        let find = |n: &str| names.iter().position(|x| x == n);
        Self {
            total: find("total"),
            absorption: find("absorption"),
            capture: find("capture"),
            fission: find("fission"),
            n2n: find("n2n"),
            nu_fission: find("nu_fission"),
            dest: find("dest"),
        }
    }
}

/// Adds `delta[g]` to row `row` of `sigma` (`[N_rx * G]`).
fn add_row(sigma: &mut [f64], row: Option<usize>, g: usize, delta: &[f64]) {
    if let Some(r) = row {
        for (v, d) in sigma[r * g..(r + 1) * g].iter_mut().zip(delta) {
            *v += d;
        }
    }
}

/// Applies the per-group multipliers `mult` of reaction `mt` to `nd` (see the module docs).
#[allow(
    clippy::cognitive_complexity,
    reason = "dispatches capture/fission vs n2n NJOY GROUPR closure edits per MT number"
)]
fn apply_edit(nd: &mut NuclideData, rows: &RxRows, g: usize, mt: u32, mult: &[f64]) {
    let m = |k: usize| mult.get(k).copied().unwrap_or(1.0);
    match mt {
        102 | 18 => {
            let row = if mt == 102 {
                rows.capture
            } else {
                rows.fission
            };
            let Some(r) = row else { return };
            let delta: Vec<f64> = (0..g)
                .map(|k| nd.sigma_inf[r * g + k] * (m(k) - 1.0))
                .collect();
            add_row(&mut nd.sigma_inf, Some(r), g, &delta);
            add_row(&mut nd.sigma_inf, rows.total, g, &delta);
            add_row(&mut nd.sigma_inf, rows.dest, g, &delta);
            add_row(&mut nd.sigma_inf, rows.absorption, g, &delta);
            if mt == 18
                && let Some(nf) = rows.nu_fission
            {
                for k in 0..g {
                    nd.sigma_inf[nf * g + k] *= m(k);
                }
            }
        }
        16 => {
            let Some(r) = rows.n2n else { return };
            let mut col_sum = vec![0.0_f64; g];
            for (&col, &val) in nd.scatter_l[0].indices.iter().zip(&nd.scatter_l[0].values) {
                let src = usize::try_from(col).unwrap_or(usize::MAX);
                if src < g {
                    col_sum[src] += val;
                }
            }
            let delta: Vec<f64> = (0..g)
                .map(|k| (nd.sigma_inf[r * g + k] * (m(k) - 1.0)).max(-0.5 * col_sum[k]))
                .collect();
            add_row(&mut nd.sigma_inf, Some(r), g, &delta);
            add_row(&mut nd.sigma_inf, rows.total, g, &delta);
            add_row(&mut nd.sigma_inf, rows.dest, g, &delta);
            // NJOY GROUPR closure: P0 column sum equals sig_t - sig_a + sig_n2n + 2*sig_n3n;
            // changing n2n by delta[k] moves both sig_t and sig_n2n, shifting the sum by 2*delta[k].
            let s0 = &mut nd.scatter_l[0];
            for (idx, &col) in s0.indices.iter().enumerate() {
                let src = usize::try_from(col).unwrap_or(usize::MAX);
                if src < g && delta[src] != 0.0 && col_sum[src] > 0.0 {
                    s0.values[idx] *= (col_sum[src] + 2.0 * delta[src]) / col_sum[src];
                }
            }
            for k in 0..g {
                if delta[k] > 0.0 && col_sum[k] == 0.0 {
                    let start = usize::try_from(s0.indptr[k]).unwrap_or(0);
                    let end = usize::try_from(s0.indptr[k + 1]).unwrap_or(start);
                    for idx in start..end {
                        if usize::try_from(s0.indices[idx]).unwrap_or(usize::MAX) == k {
                            s0.values[idx] += 2.0 * delta[k];
                        }
                    }
                }
            }
        }
        452 | 456 => {
            if let Some(nf) = rows.nu_fission {
                for k in 0..g {
                    nd.sigma_inf[nf * g + k] *= m(k);
                }
            }
            for (k, v) in nd.nu_prompt.iter_mut().enumerate() {
                *v *= m(k);
            }
            for (i, v) in nd.nu_delayed.iter_mut().enumerate() {
                *v *= m(i % g.max(1));
            }
        }
        2 | 4 => {
            // Scattering matrices: row = destination group, column = source group.
            let mut d_out = vec![0.0_f64; g];
            for (l, s) in nd.scatter_l.iter_mut().enumerate() {
                for (idx, &col) in s.indices.iter().enumerate() {
                    let src = usize::try_from(col).unwrap_or(usize::MAX);
                    if src >= g {
                        continue;
                    }
                    let old = s.values[idx];
                    s.values[idx] = old * m(src);
                    if l == 0 {
                        d_out[src] += old * (m(src) - 1.0);
                    }
                }
            }
            add_row(&mut nd.sigma_inf, rows.total, g, &d_out);
        }
        MT_CHI => {
            let before: f64 = nd.chi_prompt.iter().sum();
            for (k, v) in nd.chi_prompt.iter_mut().enumerate() {
                *v *= m(k);
            }
            let after: f64 = nd.chi_prompt.iter().sum();
            if after > 0.0 {
                nd.chi_prompt.iter_mut().for_each(|v| *v *= before / after);
            }
        }
        _ => {}
    }
}

/// A copy of `base` with the reaction multipliers `edits` applied.
///
/// # Errors
/// Returns an error if the perturbed bundle fails validation.
pub(crate) fn perturbed_bundle(
    base: &NuclearDataBundle,
    edits: &[NdEdit],
) -> Result<NuclearDataBundle, String> {
    let g = base.manifest().num_groups;
    let rows = RxRows::of(base);
    let mut nuclides = base.nuclides().to_vec();
    for e in edits {
        if let Some(nd) = nuclides.iter_mut().find(|n| n.zai == e.zai) {
            apply_edit(nd, &rows, g, e.mt, &e.mult);
        }
    }
    base.with_nuclides(nuclides)
        .map_err(|e| format!("perturbed bundle: {e:?}"))
}

/// The nuclear-data part of the design.
enum NdModel {
    /// Energy-flat synthetic uncertainties: `(label, ZAI, MT)` per parameter.
    Synthetic(Vec<(String, u32, u32)>),
    /// Bundle covariances: per nuclide, its covariance and its seeded multipliers
    /// `[replica][reaction * G + group]`.
    Covariance(Vec<(NuclideCovariance, Vec<Vec<f64>>)>),
}

/// Builds the nuclear-data model of `bundle` for `replicas` replicas: covariances when the
/// bundle has them, synthetic otherwise.
fn nd_model(bundle: &NuclearDataBundle, replicas: usize, seed: u64) -> Result<NdModel, String> {
    let g = bundle.manifest().num_groups;
    if bundle.covariances().is_empty() {
        let present: Vec<(String, u32, u32)> = SYNTHETIC_ND
            .iter()
            .filter(|(_, zai, _, _)| bundle.nuclide_by_zai(*zai).is_some())
            .map(|(l, z, mt, _)| ((*l).to_owned(), *z, *mt))
            .collect();
        return Ok(NdModel::Synthetic(present));
    }
    let mut per = Vec::new();
    for c in bundle.covariances() {
        let n = c.dim();
        let names: Vec<String> = (0..n)
            .map(|i| format!("{}_{}_g{}", c.zai, c.reactions[i / g], i % g))
            .collect();
        let factor = CovarianceFactor::from_relative_covariance(&names, &c.rel_cov)
            .map_err(|e| format!("covariance of ZAI {}: {e}", c.zai))?;
        let params = (0..n)
            .map(|i| Parameter::new(&names[i], c.rel_cov[i * n + i].max(0.0).sqrt()))
            .collect();
        // One design per nuclide (the covariances carry no cross-nuclide correlation); the seed
        // is offset by the ZAI so every nuclide has its own replayable streams.
        let design = Design::new(seed ^ u64::from(c.zai), replicas, params, Scheme::Random)
            .with_correlation(factor);
        let mult = design.multipliers().map_err(|e| e.to_string())?;
        per.push((c.clone(), mult));
    }
    Ok(NdModel::Covariance(per))
}

/// The design inputs of the ensemble table (synthetic: the sampled multipliers; covariance: the
/// group-averaged multiplier of each nuclide reaction) and the edits of each replica.
fn nd_inputs(
    model: &NdModel,
    g: usize,
    sampled: &[Vec<f64>],
) -> (Vec<String>, Vec<Vec<f64>>, Vec<Vec<NdEdit>>) {
    match model {
        NdModel::Synthetic(list) => {
            let names = list.iter().map(|(l, _, _)| l.clone()).collect();
            let inputs: Vec<Vec<f64>> = sampled.iter().map(|m| m[..list.len()].to_vec()).collect();
            let edits = inputs
                .iter()
                .map(|m| {
                    list.iter()
                        .zip(m)
                        .map(|((_, zai, mt), &x)| NdEdit {
                            zai: *zai,
                            mt: *mt,
                            mult: vec![x; g],
                        })
                        .collect()
                })
                .collect();
            (names, inputs, edits)
        }
        NdModel::Covariance(per) => {
            // The bundle has one scattering matrix: the inelastic covariance applies to it only
            // when the nuclide has no elastic one.
            let applied = |c: &NuclideCovariance, mt: u32| mt != 4 || !c.reactions.contains(&2);
            let mut names = Vec::new();
            for (c, _) in per {
                for &mt in &c.reactions {
                    if applied(c, mt) {
                        names.push(format!("{}_mt{mt}", c.zai));
                    }
                }
            }
            let n_rep = sampled.len();
            let mut inputs = vec![Vec::new(); n_rep];
            let mut edits = vec![Vec::new(); n_rep];
            for (c, mult) in per {
                for (rep, row) in mult.iter().enumerate().take(n_rep) {
                    for (r, mt) in c.reactions.iter().enumerate() {
                        if !applied(c, *mt) {
                            continue;
                        }
                        let m = row[r * g..(r + 1) * g].to_vec();
                        inputs[rep].push(m.iter().sum::<f64>() / usize_to_f64(g.max(1)));
                        edits[rep].push(NdEdit {
                            zai: c.zai,
                            mt: *mt,
                            mult: m,
                        });
                    }
                }
            }
            (names, inputs, edits)
        }
    }
}

/// The steady-state BEPU stage result.
#[derive(Clone, Debug)]
pub(crate) struct SteadyBepuResult {
    pub(crate) replicas: usize,
    pub(crate) mesh_label: String,
    pub(crate) cells: usize,
    pub(crate) covariances: bool,
    /// Replicas that failed (left out of the statistics, listed in `failed.csv`).
    pub(crate) failed: usize,
    pub(crate) wall_s: f64,
    pub(crate) nominal: SpxBepuOut,
    /// Upper 95/95 bound of the peak fuel temperature `[K]` (`None` below 59 replicas).
    pub(crate) t_fuel_upper_k: Option<f64>,
    /// Standard deviation of `k_hot` `[pcm]`.
    pub(crate) k_std_pcm: f64,
}

/// The ensemble's [`BatchSolver`]: the replicas of a batch one after the other on the backend.
struct SteadyBatch<'a> {
    setup: &'a SpxBepuSetup,
    backend: &'a mut ComputeBackend,
    edits: Vec<Vec<NdEdit>>,
    closures: Vec<ClosureScales>,
    /// Replicas that failed and why (their outputs are `NaN`).
    failed: Vec<(usize, String)>,
}

impl BatchSolver for SteadyBatch<'_> {
    fn output_names(&self) -> Vec<String> {
        OUTPUTS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_batch(&mut self, first: usize, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UqError> {
        let mut rows = Vec::with_capacity(inputs.len());
        for i in 0..inputs.len() {
            let r = first + i;
            let t = Instant::now();
            let solved = perturbed_bundle(&self.setup.bundle, &self.edits[r])
                .and_then(|b| self.setup.solve_replica(&b, self.closures[r], self.backend));
            // A replica beyond a model limit (e.g. the fuel conductivity domain past melting)
            // is recorded, not fatal: the statistics cover the replicas that solved.
            let o = match solved {
                Ok(o) => o,
                Err(e) => {
                    println!("[m8c_bench] steady replica {r} FAILED: {e}");
                    self.failed.push((r, e));
                    rows.push(vec![f64::NAN; OUTPUTS.len()]);
                    continue;
                }
            };
            println!(
                "[m8c_bench] steady replica {r}: k_hot={:.6} T_f,peak={:.1}K in {:.1}s",
                o.k_hot,
                o.t_fuel_peak_k,
                t.elapsed().as_secs_f64()
            );
            rows.push(out_row(&o));
        }
        Ok(rows)
    }
}

/// `failed.csv`: the replicas that failed and their errors.
pub(crate) fn failed_csv(failed: &[(usize, String)]) -> String {
    let mut csv = String::from("replica,error\n");
    for (r, e) in failed {
        let _ = writeln!(csv, "{r},\"{}\"", e.replace('"', "'"));
    }
    csv
}

fn out_row(o: &SpxBepuOut) -> Vec<f64> {
    vec![
        o.k_hot,
        o.t_fuel_peak_k,
        o.t_clad_inner_peak_k,
        o.t_na_out_max_k,
        o.min_boil_margin_k,
        o.peak_pin_w,
        o.melt_margin_k,
    ]
}

/// Runs the steady-state BEPU: `replicas` replicas (seeded by `seed`) of the coupled
/// hot-full-power state on the bundle of `bundle_dir` (the builtin two-group bundle when
/// `None`), and writes `nominal.csv`, `replicas.csv`, `summary.csv` and the empirical CDFs
/// `cdf_<output>.svg` into `out_dir`.
///
/// # Errors
/// Returns an error if the setup, a replica or an output fails.
pub(crate) fn run_steady_bepu(
    out_dir: &Path,
    prec: &SimPrecision,
    bundle_dir: Option<&Path>,
    replicas: usize,
    seed: u64,
    backend: &mut ComputeBackend,
) -> Result<SteadyBepuResult, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    // The setup solves the nominal coupled state (cold start); every replica starts from it.
    let t = Instant::now();
    let setup = SpxBepuSetup::new(prec, bundle_dir, backend)?;
    let nominal_s = t.elapsed().as_secs_f64();
    let nominal = setup.nominal;
    let g = setup.bundle.manifest().num_groups;
    println!(
        "[m8c_bench] steady nominal ({}, {} cells): k_hot={:.6} T_f,peak={:.1}K in {nominal_s:.1}s (setup included)",
        setup.label,
        setup.n_cells(),
        nominal.k_hot,
        nominal.t_fuel_peak_k
    );

    let model = nd_model(&setup.bundle, replicas, seed)?;
    let n_synth = match &model {
        NdModel::Synthetic(list) => list.len(),
        NdModel::Covariance(_) => 0,
    };
    let mut params: Vec<Parameter> = match &model {
        NdModel::Synthetic(list) => list
            .iter()
            .map(|(l, z, mt)| {
                let sigma = SYNTHETIC_ND
                    .iter()
                    .find(|(_, zz, mm, _)| zz == z && mm == mt)
                    .map_or(0.0, |x| x.3);
                Parameter::new(l, sigma)
            })
            .collect(),
        NdModel::Covariance(_) => Vec::new(),
    };
    let n_cl = closure_params().len();
    params.extend(closure_params());
    let design = Design::new(seed, replicas, params, Scheme::Random);
    let sampled = design.multipliers().map_err(|e| e.to_string())?;
    let (mut names, mut inputs, edits) = nd_inputs(&model, g, &sampled);
    let closures: Vec<ClosureScales> = sampled
        .iter()
        .map(|m| {
            let c = &m[n_synth..n_synth + n_cl];
            ClosureScales {
                k_fuel: c[0],
                h_gap: c[1],
                h_conv: c[2],
                friction: c[3],
            }
        })
        .collect();
    names.extend(closure_params().iter().map(|p| p.name.clone()));
    for (row, m) in inputs.iter_mut().zip(&sampled) {
        row.extend_from_slice(&m[n_synth..n_synth + n_cl]);
    }

    let mut solver = SteadyBatch {
        setup: &setup,
        backend,
        edits,
        closures,
        failed: Vec::new(),
    };
    let mut run = run_ensemble(&names, inputs, &mut solver).map_err(|e| e.to_string())?;
    let failed = run.summarize_finite();
    write_steady_outputs(out_dir, seed, &run, &nominal, &solver.failed)?;
    let wall_s = t0.elapsed().as_secs_f64();
    let res = SteadyBepuResult {
        replicas,
        mesh_label: setup.label.clone(),
        cells: setup.n_cells(),
        covariances: matches!(model, NdModel::Covariance(_)),
        failed,
        wall_s,
        nominal,
        t_fuel_upper_k: run.summary("t_fuel_peak_k").and_then(|s| s.wilks.upper),
        k_std_pcm: run
            .summary("k_hot")
            .map_or(f64::NAN, |s| s.moments.std * 1.0e5),
    };
    println!(
        "[m8c_bench] steady ({} replicas, {} failed, {}, {}) OK in {wall_s:.1}s | k_std={:.0}pcm T_f95={}",
        replicas,
        res.failed,
        res.mesh_label,
        if res.covariances {
            "bundle covariances"
        } else {
            "synthetic data uncertainties"
        },
        res.k_std_pcm,
        res.t_fuel_upper_k
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}K"))
    );
    Ok(res)
}

fn write_steady_outputs(
    out_dir: &Path,
    seed: u64,
    run: &EnsembleRun,
    nominal: &SpxBepuOut,
    failed: &[(usize, String)],
) -> Result<(), String> {
    let w = |name: &str, text: String| {
        fs::write(out_dir.join(name), text).map_err(|e| format!("write {name}: {e}"))
    };
    w("replicas.csv", run.replicas_csv(seed))?;
    w("summary.csv", run.summary_csv(seed))?;
    w("failed.csv", failed_csv(failed))?;
    let mut csv = format!("{}\n", OUTPUTS.join(","));
    let row: Vec<String> = out_row(nominal)
        .iter()
        .map(|v| format!("{v:.10e}"))
        .collect();
    let _ = writeln!(csv, "{}", row.join(","));
    w("nominal.csv", csv)?;
    let nominal_row = out_row(nominal);
    for (name, label) in crate::m8c_figures::STEADY_CDFS {
        let Some(values) = run.output(name) else {
            continue;
        };
        let col = OUTPUTS.iter().position(|o| *o == name);
        crate::m8c_figures::write_steady_cdf_svg(
            &out_dir.join(format!("cdf_{name}.svg")),
            &crate::m8c_figures::SteadyCdf {
                label,
                values: &values,
                nominal: col.and_then(|c| nominal_row.get(c).copied()),
                bounds: run
                    .summary(name)
                    .and_then(|s| Some((s.wilks.lower?, s.wilks.upper?))),
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::SimPrecision;
    use crate::sfr_bench::build_builtin_spx_v15_bundle;

    fn edit(zai: u32, mt: u32, m: f64, g: usize) -> NdEdit {
        NdEdit {
            zai,
            mt,
            mult: vec![m; g],
        }
    }

    #[test]
    fn unit_multipliers_leave_the_bundle_bit_identical() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let edits: Vec<NdEdit> = [102, 18, 16, 452, 2, MT_CHI]
            .iter()
            .map(|&mt| edit(942_390, mt, 1.0, g))
            .collect();
        let copy = perturbed_bundle(&base, &edits).unwrap();
        assert_eq!(copy.nuclides(), base.nuclides());
    }

    #[test]
    fn capture_multiplier_moves_absorption_removal_and_total_together() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let rows = RxRows::of(&base);
        let copy = perturbed_bundle(&base, &[edit(922_380, 102, 1.1, g)]).unwrap();
        let (a, b) = (
            base.nuclide_by_zai(922_380).unwrap(),
            copy.nuclide_by_zai(922_380).unwrap(),
        );
        let row = |nd: &NuclideData, r: Option<usize>, k: usize| nd.sigma_inf[r.unwrap() * g + k];
        for k in 0..g {
            let d_cap = row(b, rows.capture, k) - row(a, rows.capture, k);
            assert!((d_cap - 0.1 * row(a, rows.capture, k)).abs() <= 1.0e-15);
            for r in [rows.absorption, rows.total] {
                assert!((row(b, r, k) - row(a, r, k) - d_cap).abs() <= 1.0e-15);
            }
            assert_eq!(
                row(b, rows.fission, k).to_bits(),
                row(a, rows.fission, k).to_bits()
            );
        }
    }

    #[test]
    fn n2n_multiplier_preserves_groupr_scatter_closure() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let rows = RxRows::of(&base);
        let n2n_row = rows.n2n.unwrap();
        // Inject non-zero (n,2n) consistent with GROUPR P0 column closure on U-235.
        let mut nuclides = base.nuclides().to_vec();
        let u235 = nuclides.iter_mut().find(|n| n.zai == 922_350).unwrap();
        u235.sigma_inf[n2n_row * g] += 0.25;
        u235.sigma_inf[rows.total.unwrap() * g] += 0.25;
        u235.sigma_inf[rows.dest.unwrap() * g] += 0.25;
        let s0 = &mut u235.scatter_l[0];
        let end0 = usize::try_from(s0.indptr[1]).unwrap();
        for idx in 0..end0 {
            if s0.indices[idx] == 0 {
                s0.values[idx] += 0.5;
            }
        }
        let with_n2n = base.with_nuclides(nuclides).unwrap();
        let col0_sum = |bundle: &NuclearDataBundle| -> f64 {
            let s = &bundle.nuclide_by_zai(922_350).unwrap().scatter_l[0];
            s.indices
                .iter()
                .zip(&s.values)
                .filter(|&(&c, _)| c == 0)
                .map(|(_, &v)| v)
                .sum()
        };
        let base_n2n = with_n2n.nuclide_by_zai(922_350).unwrap().sigma_inf[n2n_row * g];
        let base_s0 = col0_sum(&with_n2n);
        for mult in [1.15_f64, 0.5_f64] {
            let pert = perturbed_bundle(&with_n2n, &[edit(922_350, 16, mult, g)]).unwrap();
            let d = base_n2n * (mult - 1.0);
            let pert_s0 = col0_sum(&pert);
            assert!((pert_s0 - (base_s0 + 2.0 * d)).abs() < 1.0e-12);
        }
    }

    #[test]
    fn nubar_scales_production_and_chi_stays_normalized() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let rows = RxRows::of(&base);
        let mut chi = vec![1.0; g];
        chi[0] = 1.2;
        let copy = perturbed_bundle(
            &base,
            &[
                edit(942_390, 452, 1.01, g),
                NdEdit {
                    zai: 942_390,
                    mt: MT_CHI,
                    mult: chi,
                },
            ],
        )
        .unwrap();
        let (a, b) = (
            base.nuclide_by_zai(942_390).unwrap(),
            copy.nuclide_by_zai(942_390).unwrap(),
        );
        let nf = rows.nu_fission.unwrap();
        for k in 0..g {
            let ratio = b.sigma_inf[nf * g + k] / a.sigma_inf[nf * g + k];
            assert!((ratio - 1.01).abs() < 1.0e-14);
        }
        let (sa, sb): (f64, f64) = (a.chi_prompt.iter().sum(), b.chi_prompt.iter().sum());
        assert!((sa - sb).abs() < 1.0e-14);
        assert!(b.chi_prompt[0] / b.chi_prompt[1] > a.chi_prompt[0] / a.chi_prompt[1]);
    }

    #[test]
    fn covariance_model_samples_every_applied_reaction() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let reactions = vec![2, 4, 18];
        let n = reactions.len() * g;
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = 0.01;
        }
        // Fission groups fully correlated.
        let (f0, f1) = (2 * g, 2 * g + 1);
        cov[f0 * n + f1] = 0.01;
        cov[f1 * n + f0] = 0.01;
        let bundle = base
            .with_covariances(vec![NuclideCovariance {
                zai: 942_390,
                reactions,
                n_groups: g,
                rel_cov: cov,
                factor: vec![0.0; n * n],
                clip_frobenius_rel: 0.0,
            }])
            .unwrap();
        let reps = 200;
        let model = nd_model(&bundle, reps, 5).unwrap();
        let (names, inputs, edits) = nd_inputs(&model, g, &vec![Vec::new(); reps]);
        // The inelastic covariance is not applied next to an elastic one.
        assert_eq!(
            names,
            vec!["942390_mt2".to_owned(), "942390_mt18".to_owned()]
        );
        assert_eq!((inputs.len(), edits.len()), (reps, reps));
        let fission: Vec<&NdEdit> = edits.iter().map(|e| &e[1]).collect();
        assert!(fission.iter().all(|e| e.mt == 18 && e.mult.len() == g));
        // Fully correlated groups move together; the spread is near the 10 % standard deviation.
        assert!(
            fission
                .iter()
                .all(|e| (e.mult[0] - e.mult[1]).abs() < 1.0e-9)
        );
        let mean = fission.iter().map(|e| e.mult[0]).sum::<f64>() / usize_to_f64(reps);
        let var = fission
            .iter()
            .map(|e| (e.mult[0] - mean).powi(2))
            .sum::<f64>()
            / usize_to_f64(reps - 1);
        assert!((var.sqrt() - 0.1).abs() < 0.02, "std {}", var.sqrt());
        // A perturbed copy of the bundle validates.
        assert!(perturbed_bundle(&bundle, &edits[0]).is_ok());
    }

    #[test]
    fn fast_steady_ensemble_solves_and_writes_its_tables() {
        let dir = std::env::temp_dir().join(format!("atome_m8c_steady_{}", std::process::id()));
        let prec = SimPrecision::fast();
        let mut cpu = ComputeBackend::Cpu;
        let res = run_steady_bepu(&dir, &prec, None, 2, 7, &mut cpu).unwrap();
        assert_eq!(res.replicas, 2);
        assert!(!res.covariances);
        assert!(res.nominal.k_hot > 0.9 && res.nominal.k_hot < 1.1);
        assert!(res.nominal.t_fuel_peak_k > res.nominal.t_na_out_max_k);
        for f in [
            "nominal.csv",
            "replicas.csv",
            "summary.csv",
            "cdf_t_fuel_peak_k.svg",
        ] {
            assert!(dir.join(f).is_file(), "{f} missing");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
