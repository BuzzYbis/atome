//! M8c Phase 1: Latin-hypercube ensembles of independent single-core solves
//! (`docs/M8C_DESIGN.md`).
//!
//! Every replica is the cold-started CPU solve of its own perturbed cross sections, so a replica
//! replays alone bit for bit and the ensemble is the exact oracle of the M8c batched kernels.
//! Draws come from `atome_kernel::uq_sampler` (`C19`), strata permutations are checked with
//! `C15`, and the tolerance bounds come from `atome_kernel::wilks` (`C20`). The cross sections are
//! the synthetic ECCO-33 tables until the `JEFF-3.3` covariances exist.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use atome_data::MacroXsField;
use atome_kernel::cast::{u64_to_usize, usize_to_f64, usize_to_u32, usize_to_u64};
use atome_kernel::perm::invert_permutation;
use atome_kernel::uq_sampler::{
    clamp_multiplier, draw_word, lhs_swap_index, lhs_uniform, stream_counter, uniform_draw,
};
use atome_kernel::wilks::{wilks_lower_95_95, wilks_order_95_95, wilks_upper_95_95};
use atome_mesh::{BoundaryCond, Hex2dMesh, HexSubdivision, HexZMesh, hex_ring_coords};
use atome_neutronics::{
    CmfdConfig, EigenConfig, EigenSolverKind, FvmNeutronicsSolver, MultiGroupOperator,
    NeutronicsOperator, PrecondKind, TransportMode,
};
use rayon::prelude::*;

use crate::precision::{SimPrecision, parse_precision_flag};
use crate::sfr_bench_m7b::{
    Ecco33RegionData, build_ecco33_region_data, build_hexz_core_regions, pack_ecco33_from_table,
};

/// Smallest and largest sampled cross-section multiplier (strictly positive, `C19`).
const MULT_LO: f64 = 0.5;
const MULT_HI: f64 = 1.5;
/// Random draws per `(replica, parameter)`: the in-stratum offset and the Fisher–Yates swap.
const DRAWS: u64 = 2;

/// Which cross section of a region a sampled multiplier scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UqKind {
    /// `nu Sigma_f` (fission production).
    Production,
    /// `Sigma_a`, with `Sigma_t` shifted by the same amount (scattering unchanged).
    Absorption,
}

/// One uncertain parameter: a relative standard deviation on one cross section of one region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UqParam {
    pub(crate) region: usize,
    pub(crate) kind: UqKind,
    pub(crate) rel_std: f64,
}

/// A Latin-hypercube ensemble on the ECCO-33 `Hex1` core of `rings` hexagon rings and `nz` planes.
#[derive(Clone, Debug)]
pub(crate) struct UqEnsembleConfig {
    pub(crate) n_replicas: usize,
    pub(crate) seed: u64,
    pub(crate) rings: usize,
    pub(crate) nz: usize,
    pub(crate) params: Vec<UqParam>,
}

impl UqEnsembleConfig {
    /// The default 59-replica (first-order Wilks) ensemble on the 546-cell ECCO-33 core, with
    /// synthetic uncertainties on the fuel, blanket and reflector cross sections.
    pub(crate) fn default_ecco33() -> Self {
        let p = |region, kind, rel_std| UqParam {
            region,
            kind,
            rel_std,
        };
        Self {
            n_replicas: 59,
            seed: 0x5EED_0812,
            rings: 5,
            nz: 6,
            params: vec![
                p(0, UqKind::Production, 0.015),
                p(0, UqKind::Absorption, 0.02),
                p(1, UqKind::Production, 0.03),
                p(1, UqKind::Absorption, 0.03),
                p(2, UqKind::Absorption, 0.05),
            ],
        }
    }
}

/// One solved replica.
#[derive(Clone, Debug)]
pub(crate) struct UqReplica {
    pub(crate) multipliers: Vec<f64>,
    pub(crate) keff: f64,
    pub(crate) cycles: usize,
}

/// Ensemble statistics.
#[derive(Clone, Debug)]
pub(crate) struct UqSummary {
    pub(crate) mean_k: f64,
    pub(crate) std_k: f64,
    pub(crate) wilks_order: usize,
    pub(crate) k_lower: Option<f64>,
    pub(crate) k_upper: Option<f64>,
    pub(crate) spearman: Vec<f64>,
    pub(crate) wall_s: f64,
}

/// Acklam's rational approximation of the standard normal quantile (relative error below
/// `1.2e-9` on `(0, 1)`).
pub(crate) fn inverse_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

fn to_u64(x: usize) -> Result<u64, String> {
    usize_to_u64(x).map_err(|e| format!("{e:?}"))
}

/// Strata permutation of parameter `p` (Fisher–Yates on its own draws), checked to be a bijection
/// of `0..n` by `C15`'s proved `invert_permutation`.
fn lhs_permutation(cfg: &UqEnsembleConfig, p: usize) -> Result<Vec<usize>, String> {
    let (n, n_params) = (to_u64(cfg.n_replicas)?, to_u64(cfg.params.len())?);
    let mut perm: Vec<usize> = (0..cfg.n_replicas).collect();
    for i in (1..cfg.n_replicas).rev() {
        let iu = to_u64(i)?;
        let c = stream_counter(iu, to_u64(p)?, 1, n, n_params, DRAWS)
            .ok_or_else(|| "LHS swap counter out of range".to_string())?;
        let j = u64_to_usize(lhs_swap_index(draw_word(cfg.seed, c), iu))
            .map_err(|e| format!("{e:?}"))?;
        perm.swap(i, j);
    }
    invert_permutation(&perm).map_err(|e| format!("LHS permutation: {e:?}"))?;
    Ok(perm)
}

/// The Latin-hypercube uniforms of every replica, `[replica][parameter]`: a pure function of the
/// seed, with exactly one replica per stratum of each parameter.
pub(crate) fn ensemble_uniforms(cfg: &UqEnsembleConfig) -> Result<Vec<Vec<f64>>, String> {
    let (n, n_params) = (to_u64(cfg.n_replicas)?, to_u64(cfg.params.len())?);
    let n_u32 = usize_to_u32(cfg.n_replicas).map_err(|e| format!("{e:?}"))?;
    let mut out = vec![Vec::with_capacity(cfg.params.len()); cfg.n_replicas];
    for p in 0..cfg.params.len() {
        let perm = lhs_permutation(cfg, p)?;
        for (r, row) in out.iter_mut().enumerate() {
            let c = stream_counter(to_u64(r)?, to_u64(p)?, 0, n, n_params, DRAWS)
                .ok_or_else(|| "LHS offset counter out of range".to_string())?;
            let stratum = usize_to_u32(perm[r]).map_err(|e| format!("{e:?}"))?;
            row.push(lhs_uniform(stratum, n_u32, uniform_draw(cfg.seed, c)));
        }
    }
    Ok(out)
}

/// The cross-section multipliers of every replica, `[replica][parameter]`: `1 + sigma z` with `z`
/// the normal quantile of the replica's uniform, clamped into `[MULT_LO, MULT_HI]`.
pub(crate) fn ensemble_multipliers(cfg: &UqEnsembleConfig) -> Result<Vec<Vec<f64>>, String> {
    Ok(ensemble_uniforms(cfg)?
        .into_iter()
        .map(|row| {
            row.iter()
                .zip(&cfg.params)
                .map(|(&u, param)| {
                    clamp_multiplier(
                        1.0 + param.rel_std * inverse_normal_cdf(u),
                        MULT_LO,
                        MULT_HI,
                    )
                })
                .collect()
        })
        .collect())
}

/// ECCO-33 region tables with replica multipliers applied.
fn perturbed_tables(
    base: &[Ecco33RegionData],
    params: &[UqParam],
    mult: &[f64],
) -> Vec<Ecco33RegionData> {
    let mut t = base.to_vec();
    for (param, &m) in params.iter().zip(mult) {
        let Some((st, sa, nsf, _, _)) = t.get_mut(param.region) else {
            continue;
        };
        match param.kind {
            UqKind::Production => nsf.iter_mut().for_each(|v| *v *= m),
            UqKind::Absorption => {
                for (t_g, a_g) in st.iter_mut().zip(sa.iter_mut()) {
                    let d = *a_g * (m - 1.0);
                    *a_g += d;
                    *t_g += d;
                }
            }
        }
    }
    t
}

/// The ensemble's shared problem: mesh, regions and unperturbed ECCO-33 tables.
pub(crate) struct UqProblem {
    mesh: HexZMesh,
    regions: Vec<usize>,
    base: Vec<Ecco33RegionData>,
    params: Vec<UqParam>,
}

impl UqProblem {
    pub(crate) fn new(cfg: &UqEnsembleConfig) -> Result<Self, String> {
        let coords = hex_ring_coords(cfg.rings);
        let ring_max = u32::try_from(cfg.rings).map_err(|e| format!("rings: {e}"))?;
        let regions = build_hexz_core_regions(
            &coords,
            cfg.nz,
            ring_max.saturating_sub(2),
            ring_max.saturating_sub(1),
        );
        let base_mesh = Hex2dMesh::new(
            &coords,
            &regions[..coords.len()],
            21.0,
            HexSubdivision::Hex1,
            None,
            BoundaryCond::Albedo(vec![0.0; 33]),
        )
        .map_err(|e| format!("mesh: {e:?}"))?;
        let z_edges: Vec<f64> = (0..=cfg.nz)
            .map(|i| 160.0 * usize_to_f64(i) / usize_to_f64(cfg.nz))
            .collect();
        let mesh = HexZMesh::new(
            base_mesh,
            z_edges,
            Some(regions.clone()),
            BoundaryCond::Albedo(vec![0.0; 33]),
        )
        .map_err(|e| format!("mesh: {e:?}"))?;
        let base = (0..3)
            .map(build_ecco33_region_data)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            mesh,
            regions,
            base,
            params: cfg.params.clone(),
        })
    }

    /// Cross sections and assembled operator of one set of multipliers.
    fn assemble(&self, mult: &[f64]) -> Result<(MacroXsField, MultiGroupOperator), String> {
        let tables = perturbed_tables(&self.base, &self.params, mult);
        let xs = pack_ecco33_from_table(&self.regions, &tables, 2);
        let op = FvmNeutronicsSolver::new(TransportMode::TransportSp3, eigen_config())
            .assemble_system(&self.mesh, &xs)
            .map_err(|e| format!("assemble: {e:?}"))?;
        Ok((xs, op))
    }

    /// Cold-started CPU solve of one replica's perturbed cross sections.
    pub(crate) fn solve(&self, mult: &[f64], prec: &SimPrecision) -> Result<UqReplica, String> {
        let (xs, op) = self.assemble(mult)?;
        let sol = atome_neutronics::solve_eigenvalue_cmfd(
            &self.mesh,
            &xs,
            &op,
            &eigen_config(),
            &CmfdConfig::default(),
            &prec.eigen_tol,
            None,
        )
        .map_err(|e| format!("replica solve: {e:?}"))?;
        Ok(UqReplica {
            multipliers: mult.to_vec(),
            keff: sol.solution.keff,
            cycles: sol.cmfd_cycles,
        })
    }

    /// First-order sensitivities `S_p = (dk / k) / dm_p` of the unperturbed core from the exact
    /// discrete adjoint `phi+` (`M^T phi+ = F^T phi+ / k`):
    /// `S_p = <phi+, (dF/dm_p - k dM/dm_p) phi> / <phi+, F phi>`, with the operator derivatives by
    /// central differences (exact for the production multipliers, on which `F` is linear).
    /// Returns `k`, the sensitivities and the relative eigen-residuals of the forward and adjoint
    /// pairs.
    pub(crate) fn adjoint_sensitivities(
        &self,
        prec: &SimPrecision,
    ) -> Result<(f64, Vec<f64>, [f64; 2]), String> {
        let ones = vec![1.0_f64; self.params.len()];
        let (xs, op) = self.assemble(&ones)?;
        let (cfg, cmfd, tol) = (eigen_config(), CmfdConfig::default(), &prec.eigen_tol);
        let fwd =
            atome_neutronics::solve_eigenvalue_cmfd(&self.mesh, &xs, &op, &cfg, &cmfd, tol, None)
                .map_err(|e| format!("forward solve: {e:?}"))?;
        let k = fwd.solution.keff;
        let phi = &fwd.solution.flux;
        let adj = atome_neutronics::solve_adjoint_cmfd(
            &self.mesh,
            &xs,
            &op,
            &cfg,
            &cmfd,
            tol,
            Some(k),
            Some((phi, k)),
        )
        .map_err(|e| format!("adjoint solve: {e:?}"))?;
        let phi_adj = &adj.solution.flux.0;
        let err = |e: atome_data::SolverErr| format!("operator: {e:?}");
        let f_phi = op.apply_f(&phi.0).map_err(err)?;
        let m_phi = op.apply_m(&phi.0).map_err(err)?;
        let ft_adj = op.apply_f_transpose(phi_adj).map_err(err)?;
        let mt_adj = op.apply_m_transpose(phi_adj).map_err(err)?;
        let residual = |a: &[f64], b: &[f64]| {
            let num = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y / k).powi(2))
                .sum::<f64>();
            let den = b.iter().map(|y| (y / k).powi(2)).sum::<f64>();
            (num / den.max(f64::MIN_POSITIVE)).sqrt()
        };
        let residuals = [residual(&m_phi, &f_phi), residual(&mt_adj, &ft_adj)];
        let norm = dot(phi_adj, &f_phi);
        let eps = 1.0e-4;
        let mut sens = Vec::with_capacity(self.params.len());
        for p in 0..self.params.len() {
            let (mut up, mut down) = (ones.clone(), ones.clone());
            up[p] += eps;
            down[p] -= eps;
            let (_, op_up) = self.assemble(&up)?;
            let (_, op_down) = self.assemble(&down)?;
            let diff = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y) / (2.0 * eps))
                    .collect()
            };
            let d_f = diff(
                op_up.apply_f(&phi.0).map_err(err)?,
                op_down.apply_f(&phi.0).map_err(err)?,
            );
            let d_m = diff(
                op_up.apply_m(&phi.0).map_err(err)?,
                op_down.apply_m(&phi.0).map_err(err)?,
            );
            let num: f64 = phi_adj
                .iter()
                .zip(d_f.iter().zip(&d_m))
                .map(|(w, (df, dm))| w * (df - k * dm))
                .sum();
            sens.push(num / norm);
        }
        Ok((k, sens, residuals))
    }
}

fn eigen_config() -> EigenConfig {
    EigenConfig {
        solver: EigenSolverKind::Wielandt,
        precond: PrecondKind::Ic0,
        ..EigenConfig::default()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Nonlinear ensemble against its adjoint linearization on the same samples.
#[derive(Clone, Debug)]
pub(crate) struct UqLinearCheck {
    /// Unperturbed `k`.
    pub(crate) k0: f64,
    /// Adjoint sensitivities `S_p`.
    pub(crate) sensitivities: Vec<f64>,
    /// Sample variance of `dk / k` from the replica solves.
    pub(crate) var_nonlinear: f64,
    /// Sample variance of the first-order prediction `sum_p S_p (m_p - 1)`.
    pub(crate) var_linear: f64,
    /// Largest replica deviation `|dk/k_solve - dk/k_linear|` over the linear standard deviation.
    pub(crate) max_dev_over_std: f64,
    /// Relative eigen-residuals of the forward and adjoint pairs.
    pub(crate) residuals: [f64; 2],
}

/// Runs the ensemble with every standard deviation scaled by `scale` and compares each replica's
/// `dk / k` with the first-order adjoint prediction (M8c: in the small-perturbation limit the
/// ensemble variance must reproduce the sandwich `S^T C S` within 1 %).
pub(crate) fn linear_cross_check(
    cfg: &UqEnsembleConfig,
    prec: &SimPrecision,
    scale: f64,
) -> Result<UqLinearCheck, String> {
    let mut small = cfg.clone();
    for p in &mut small.params {
        p.rel_std *= scale;
    }
    let problem = UqProblem::new(&small)?;
    let (k0, sens, residuals) = problem.adjoint_sensitivities(prec)?;
    let mut nonlinear = Vec::with_capacity(small.n_replicas);
    let mut linear = Vec::with_capacity(small.n_replicas);
    for mult in ensemble_multipliers(&small)? {
        nonlinear.push(problem.solve(&mult, prec)?.keff / k0 - 1.0);
        linear.push(
            sens.iter()
                .zip(&mult)
                .map(|(s, m)| s * (m - 1.0))
                .sum::<f64>(),
        );
    }
    let var = |v: &[f64]| {
        let n = usize_to_f64(v.len());
        let mean = v.iter().sum::<f64>() / n;
        v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    };
    let (var_nonlinear, var_linear) = (var(&nonlinear), var(&linear));
    let max_dev = nonlinear
        .iter()
        .zip(&linear)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    Ok(UqLinearCheck {
        k0,
        sensitivities: sens,
        var_nonlinear,
        var_linear,
        max_dev_over_std: max_dev / var_linear.sqrt().max(f64::MIN_POSITIVE),
        residuals,
    })
}

/// Solves every replica on its own (cold start). Replicas run in parallel: each solve is
/// deterministic, so the results are those of the replicas solved one by one, in replica order.
pub(crate) fn run_uq_ensemble(
    cfg: &UqEnsembleConfig,
    prec: &SimPrecision,
) -> Result<(Vec<UqReplica>, UqSummary), String> {
    let t0 = Instant::now();
    let problem = UqProblem::new(cfg)?;
    let replicas = ensemble_multipliers(cfg)?
        .par_iter()
        .map(|mult| problem.solve(mult, prec))
        .collect::<Result<Vec<_>, _>>()?;
    let summary = summarize(cfg, &replicas, t0.elapsed().as_secs_f64());
    Ok((replicas, summary))
}

/// Ranks `1..=n` of `v` (ties broken by position: continuous samples have none).
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut r = vec![0.0; v.len()];
    for (rank, &i) in idx.iter().enumerate() {
        r[i] = usize_to_f64(rank + 1);
    }
    r
}

/// Pearson correlation of two equal-length samples (`0` for a constant sample).
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = usize_to_f64(a.len().max(1));
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

fn summarize(cfg: &UqEnsembleConfig, replicas: &[UqReplica], wall_s: f64) -> UqSummary {
    let k: Vec<f64> = replicas.iter().map(|r| r.keff).collect();
    let n = usize_to_f64(k.len().max(1));
    let mean_k = k.iter().sum::<f64>() / n;
    let var = k.iter().map(|x| (x - mean_k) * (x - mean_k)).sum::<f64>() / (n - 1.0).max(1.0);
    let mut sorted = k.clone();
    sorted.sort_by(f64::total_cmp);
    let k_ranks = ranks(&k);
    let spearman = (0..cfg.params.len())
        .map(|p| {
            let m: Vec<f64> = replicas.iter().map(|r| r.multipliers[p]).collect();
            pearson(&ranks(&m), &k_ranks)
        })
        .collect();
    UqSummary {
        mean_k,
        std_k: var.sqrt(),
        wilks_order: wilks_order_95_95(sorted.len()),
        k_lower: wilks_lower_95_95(&sorted),
        k_upper: wilks_upper_95_95(&sorted),
        spearman,
        wall_s,
    }
}

fn write_outputs(
    out_dir: &Path,
    cfg: &UqEnsembleConfig,
    replicas: &[UqReplica],
    s: &UqSummary,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let mut csv = String::from("replica,seed");
    for (p, param) in cfg.params.iter().enumerate() {
        let _ = write!(csv, ",m{p}_region{}_{:?}", param.region, param.kind);
    }
    csv.push_str(",k_eff,cmfd_cycles\n");
    for (r, rep) in replicas.iter().enumerate() {
        let _ = write!(csv, "{r},{}", cfg.seed);
        for m in &rep.multipliers {
            let _ = write!(csv, ",{m:.12e}");
        }
        let _ = writeln!(csv, ",{:.12e},{}", rep.keff, rep.cycles);
    }
    fs::write(out_dir.join("uq_replicas.csv"), csv).map_err(|e| format!("write: {e}"))?;
    let bound = |b: Option<f64>| b.map_or_else(|| "NA".to_string(), |v| format!("{v:.10}"));
    let mut sum =
        String::from("n_replicas,seed,mean_k,std_pcm,wilks_order,k_lower_95_95,k_upper_95_95");
    for p in 0..cfg.params.len() {
        let _ = write!(sum, ",spearman_m{p}");
    }
    sum.push_str(",wall_s\n");
    let _ = write!(
        sum,
        "{},{},{:.10},{:.3},{},{},{}",
        replicas.len(),
        cfg.seed,
        s.mean_k,
        s.std_k * 1.0e5,
        s.wilks_order,
        bound(s.k_lower),
        bound(s.k_upper)
    );
    for r in &s.spearman {
        let _ = write!(sum, ",{r:.4}");
    }
    let _ = writeln!(sum, ",{:.3}", s.wall_s);
    fs::write(out_dir.join("uq_summary.csv"), sum).map_err(|e| format!("write: {e}"))
}

fn write_linear_check(out_dir: &Path, scale: f64, chk: &UqLinearCheck) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    let mut csv = String::from(
        "scale,k0,var_nonlinear,var_linear,variance_ratio,max_dev_over_std,fwd_residual,adj_residual",
    );
    for p in 0..chk.sensitivities.len() {
        let _ = write!(csv, ",sens_m{p}");
    }
    let _ = write!(
        csv,
        "\n{scale:e},{:.12},{:.6e},{:.6e},{:.8},{:.3e},{:.2e},{:.2e}",
        chk.k0,
        chk.var_nonlinear,
        chk.var_linear,
        chk.var_nonlinear / chk.var_linear,
        chk.max_dev_over_std,
        chk.residuals[0],
        chk.residuals[1]
    );
    for s in &chk.sensitivities {
        let _ = write!(csv, ",{s:.8e}");
    }
    csv.push('\n');
    fs::write(out_dir.join("uq_linear_check.csv"), csv).map_err(|e| format!("write: {e}"))
}

/// `atome-cli uq-ensemble <out_dir> [--precision <tier>] [--replicas N] [--seed S]
/// [--linear-check <scale>]`.
pub(crate) fn dispatch_uq_ensemble(args: &[String]) -> ExitCode {
    let Some(dir) = args.get(2) else {
        eprintln!(
            "usage: atome-cli uq-ensemble <out_dir> [--precision fast|standard|fine|ultra|extreme] [--replicas N] [--seed S] [--linear-check <scale>]"
        );
        return ExitCode::from(2);
    };
    let mut prec = SimPrecision::standard();
    let mut cfg = UqEnsembleConfig::default_ecco33();
    let mut linear_scale: Option<f64> = None;
    let mut i = 3_usize;
    while i < args.len() {
        let parsed = match args[i].as_str() {
            "--replicas" | "--seed" | "--linear-check" => {
                let flag = args[i].clone();
                let Some(v) = args.get(i + 1) else {
                    eprintln!("uq-ensemble: {flag} needs a value");
                    return ExitCode::from(2);
                };
                let ok = match flag.as_str() {
                    "--replicas" => v.parse().map(|n| cfg.n_replicas = n).is_ok(),
                    "--seed" => v.parse().map(|s| cfg.seed = s).is_ok(),
                    _ => v
                        .parse::<f64>()
                        .map(|x| linear_scale = Some(x))
                        .is_ok_and(|()| linear_scale.is_some_and(|x| x > 0.0)),
                };
                if !ok {
                    eprintln!("uq-ensemble: bad value '{v}' for {flag}");
                    return ExitCode::from(2);
                }
                i += 2;
                Ok(true)
            }
            _ => parse_precision_flag(args, &mut i, &mut prec),
        };
        match parsed {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("uq-ensemble: unknown flag '{}'", args[i]);
                return ExitCode::from(2);
            }
            Err(msg) => {
                eprintln!("uq-ensemble option error: {msg}");
                return ExitCode::from(2);
            }
        }
    }
    if cfg.n_replicas < 2 {
        eprintln!("uq-ensemble: at least 2 replicas are needed");
        return ExitCode::from(2);
    }
    if let Some(scale) = linear_scale {
        let chk = linear_cross_check(&cfg, &prec, scale)
            .and_then(|c| write_linear_check(Path::new(dir), scale, &c).map(|()| c));
        return match chk {
            Ok(c) => {
                println!(
                    "uq-ensemble linear check ok: k0 {:.9}, sigma x {scale:e}: variance ratio {:.6} (nonlinear / adjoint), max replica deviation {:.2e} std, residuals {:.1e}/{:.1e} -> {dir}",
                    c.k0,
                    c.var_nonlinear / c.var_linear,
                    c.max_dev_over_std,
                    c.residuals[0],
                    c.residuals[1]
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("uq-ensemble linear check error: {e}");
                ExitCode::from(1)
            }
        };
    }
    let run = run_uq_ensemble(&cfg, &prec)
        .and_then(|(reps, s)| write_outputs(Path::new(dir), &cfg, &reps, &s).map(|()| s));
    match run {
        Ok(s) => {
            let bound = |b: Option<f64>| b.map_or_else(|| "n/a".to_string(), |v| format!("{v:.6}"));
            println!(
                "uq-ensemble ok: {} replicas, k mean {:.6} std {:.1} pcm, Wilks 95/95 (order {}) [{}, {}] ({:.1}s) -> {dir}",
                cfg.n_replicas,
                s.mean_k,
                s.std_k * 1.0e5,
                s.wilks_order,
                bound(s.k_lower),
                bound(s.k_upper),
                s.wall_s
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("uq-ensemble error: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_normal_cdf_matches_reference_quantiles() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959_963_984_540_054),
            (0.025, -1.959_963_984_540_054),
            (0.841_344_746_068_542_9, 1.0),
            (0.001, -3.090_232_306_167_813),
            (0.999_999, 4.753_424_308_822_899),
        ] {
            let got = inverse_normal_cdf(p);
            assert!(
                (got - z).abs() <= 1.0e-8 * z.abs().max(1.0),
                "p {p}: {got} vs {z}"
            );
        }
    }

    #[test]
    fn draws_replay_and_fill_every_stratum_once() {
        let cfg = UqEnsembleConfig::default_ecco33();
        let u = ensemble_uniforms(&cfg).unwrap();
        let again = ensemble_uniforms(&cfg).unwrap();
        for (a, b) in u.iter().zip(&again) {
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        let n = usize_to_f64(cfg.n_replicas);
        for p in 0..cfg.params.len() {
            let perm = lhs_permutation(&cfg, p).unwrap();
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..cfg.n_replicas).collect::<Vec<_>>());
            for (r, row) in u.iter().enumerate() {
                let s = usize_to_f64(perm[r]);
                assert!(row[p] * n >= s - 1.0e-9 && row[p] * n <= s + 1.0 + 1.0e-9);
            }
        }
        for row in ensemble_multipliers(&cfg).unwrap() {
            assert!(row.iter().all(|&m| (MULT_LO..=MULT_HI).contains(&m)));
        }
        let other = UqEnsembleConfig {
            seed: cfg.seed + 1,
            ..cfg
        };
        assert_ne!(
            ensemble_uniforms(&other).unwrap()[0][0].to_bits(),
            u[0][0].to_bits()
        );
    }

    #[test]
    fn small_perturbation_ensemble_reproduces_the_adjoint_sandwich() {
        let cfg = UqEnsembleConfig {
            rings: 3,
            nz: 4,
            ..UqEnsembleConfig::default_ecco33()
        };
        let chk = linear_cross_check(&cfg, &SimPrecision::standard(), 1.0e-3).unwrap();
        let ratio = chk.var_nonlinear / chk.var_linear;
        assert!(
            chk.residuals[0] < 1.0e-9 && chk.residuals[1] < 1.0e-9,
            "{chk:?}"
        );
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "variance ratio {ratio}: {chk:?}"
        );
        assert!(chk.max_dev_over_std < 0.01, "{chk:?}");
        assert!(
            chk.sensitivities[0] > 0.0 && chk.sensitivities[1] < 0.0,
            "{chk:?}"
        );
    }

    #[test]
    fn small_ensemble_solves_and_bounds_k() {
        let cfg = UqEnsembleConfig {
            rings: 3,
            nz: 4,
            ..UqEnsembleConfig::default_ecco33()
        };
        let prec = SimPrecision::standard();
        let (reps, s) = run_uq_ensemble(&cfg, &prec).unwrap();
        assert_eq!(reps.len(), 59);
        assert_eq!(s.wilks_order, 1);
        let k_min = reps.iter().map(|r| r.keff).fold(f64::INFINITY, f64::min);
        let k_max = reps.iter().map(|r| r.keff).fold(0.0, f64::max);
        assert_eq!(s.k_upper, Some(k_max));
        assert_eq!(s.k_lower, Some(k_min));
        assert!(s.std_k > 0.0);
        // Fuel production drives k up, fuel absorption down.
        assert!(s.spearman[0] > 0.0, "spearman {:?}", s.spearman);
        assert!(s.spearman[1] < 0.0, "spearman {:?}", s.spearman);
        // A replica replays alone, bit for bit.
        let mult = ensemble_multipliers(&cfg).unwrap();
        let alone = UqProblem::new(&cfg)
            .unwrap()
            .solve(&mult[17], &prec)
            .unwrap();
        assert_eq!(alone.keff.to_bits(), reps[17].keff.to_bits());
    }
}
