// SPDX-License-Identifier: MIT

//! Coupled steady-state `BEPU` (`docs/BEPU_DESIGN.md` §1): replicas of
//! the Superphénix hot-full-power state with perturbed nuclear data and thermal-hydraulic
//! closures.
//!
//! A replica is the `M7a` coupled state of `spx-bench` (Anderson–Picard between the `SP3` core on
//! the bundle's Bondarenko cross sections, with Doppler and sodium feedback, and the Tier-1
//! multi-channel `TH`), followed by the 117,493-pin reconstruction and the paired peak pins. The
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
//! delayed), elastic (`MT=2`) and inelastic (`MT=4`) scattering matrices by source group
//! (partitioned cleanly via the `inelastic` `sigma_inf` row when present), and the prompt fission
//! spectrum (renormalized). The self-shielding factors are unchanged.
//!
//! **`TH` closures** (`atome_th::ClosureScales`): fuel conductivity, gap conductance, wall heat
//! transfer (Nusselt) and bundle friction.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use atome_data::{NuclearDataBundle, NuclideCovariance, NuclideData};
use atome_kernel::cast::usize_to_f64;
use atome_th::ClosureScales;
use atome_uq::{
    BatchSolver, CovarianceFactor, Design, EnsembleRun, Parameter, Scheme, UqError,
    run_ensemble,
};

use crate::backend::ComputeBackend;
use crate::benchmarks::spx_core::{SpxBepuOut, SpxBepuSetup};
use crate::precision::SimPrecision;

// - constants section                                                                - //
/// `MT` code of the prompt fission spectrum in the covariance tables (Service A convention).
pub(crate) const MT_CHI: u32 = 1018;

/// Replica outputs.
pub(crate) const OUTPUTS: [&str; 7] = [
    "k_hot",
    "t_fuel_peak_k",
    "t_clad_inner_peak_k",
    "t_na_out_max_k",
    "min_boil_margin_k",
    "peak_pin_w",
    "melt_margin_k",
];

// - functions section                                                                - //
/// The TH closure parameters and their relative standard deviations (usual SFR BEPU ranges:
/// about ±10 % on the fuel conductivity and ±30 % on the gap conductance at two sigma).
pub(crate) fn closure_params() -> Vec<Parameter> {
    vec![
        Parameter::new("fuel_conductivity", 0.05),
        Parameter::new("gap_conductance", 0.15),
        Parameter::new("wall_heat_transfer", 0.10),
        Parameter::new("bundle_friction", 0.10),
    ]
}

// - constants section                                                                - //
/// Synthetic energy-flat nuclear-data uncertainties (one relative standard deviation), used
/// without a covariance bundle: `(label, ZAI, MT, sigma)`.
pub(crate) const SYNTHETIC_ND: [(&str, u32, u32, f64); 12] = [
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

// - structures section                                                               - //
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
    inelastic: Option<usize>,
    nu_fission: Option<usize>,
    dest: Option<usize>,
}

impl RxRows {
    // functions
    /// Resolves reaction row indices from `bundle`'s manifest `rx_names`.
    fn of(bundle: &NuclearDataBundle) -> Self {
        let names = &bundle.manifest().rx_names;
        let find = |n: &str| names.iter().position(|x| x == n);
        Self {
            total: find("total"),
            absorption: find("absorption"),
            capture: find("capture"),
            fission: find("fission"),
            n2n: find("n2n"),
            inelastic: find("inelastic"),
            nu_fission: find("nu_fission"),
            dest: find("dest"),
        }
    }
}

// - functions section                                                                - //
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
            for (&col, &val) in
                nd.scatter_l[0].indices.iter().zip(&nd.scatter_l[0].values)
            {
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

/// Computes `(s0_diag[src], col_offdiag[src])` from the P0 scattering CSR matrix.
fn scatter_p0_diag_and_offdiag(nd: &NuclideData, g: usize) -> (Vec<f64>, Vec<f64>) {
    let mut diag = vec![0.0_f64; g];
    let mut off = vec![0.0_f64; g];
    let s0 = &nd.scatter_l[0];
    for dst in 0..g {
        let start = usize::try_from(s0.indptr[dst]).unwrap_or(0);
        let end = usize::try_from(s0.indptr[dst + 1]).unwrap_or(start);
        for idx in start..end {
            let src = usize::try_from(s0.indices[idx]).unwrap_or(usize::MAX);
            if src >= g {
                continue;
            }
            if dst == src {
                diag[src] += s0.values[idx];
            } else {
                off[src] += s0.values[idx];
            }
        }
    }
    (diag, off)
}

/// Applies joint elastic (`MT=2`) and inelastic (`MT=4`) source-group multipliers when
/// `sigma_inf` provides an `inelastic` row, partitioning off-diagonal and remainder diagonal
/// scattering fractions while conserving `P0` column totals.
fn apply_scatter_el_inel(
    nd: &mut NuclideData,
    rows: &RxRows,
    g: usize,
    m2: &[f64],
    m4: &[f64],
) {
    let (s0_diag, col_offdiag) = scatter_p0_diag_and_offdiag(nd, g);
    let sig_inel: Vec<f64> = (0..g)
        .map(|src| rows.inelastic.map_or(0.0, |r| nd.sigma_inf[r * g + src]))
        .collect();
    let inel_frac = |dst: usize, src: usize| -> f64 {
        if dst == src {
            let rem_inel = (sig_inel[src] - col_offdiag[src]).max(0.0);
            if s0_diag[src] > 0.0 {
                (rem_inel / s0_diag[src]).min(1.0)
            } else {
                0.0
            }
        } else if col_offdiag[src] > 0.0 {
            (sig_inel[src] / col_offdiag[src]).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let mut d_out = vec![0.0_f64; g];
    for (l, s) in nd.scatter_l.iter_mut().enumerate() {
        for dst in 0..g {
            let start = usize::try_from(s.indptr[dst]).unwrap_or(0);
            let end = usize::try_from(s.indptr[dst + 1]).unwrap_or(start);
            for idx in start..end {
                let src = usize::try_from(s.indices[idx]).unwrap_or(usize::MAX);
                if src >= g {
                    continue;
                }
                let f_inel = inel_frac(dst, src);
                let m2_v = m2.get(src).copied().unwrap_or(1.0);
                let m4_v = m4.get(src).copied().unwrap_or(1.0);
                let eff = (1.0 - f_inel) * m2_v + f_inel * m4_v;
                let old = s.values[idx];
                s.values[idx] = old * eff;
                if l == 0 {
                    d_out[src] += old * (eff - 1.0);
                }
            }
        }
    }
    add_row(&mut nd.sigma_inf, rows.total, g, &d_out);
    if let Some(r_in) = rows.inelastic {
        for src in 0..g {
            nd.sigma_inf[r_in * g + src] *= m4.get(src).copied().unwrap_or(1.0);
        }
    }
}

/// Applies `edits` to every matching nuclide table in `nuclides`. When `rows.inelastic` is
/// present, elastic (`MT=2`) and inelastic (`MT=4`) multipliers for the same nuclide are paired
/// into a single `apply_scatter_el_inel` call to preserve the `P0` scattering partition.
fn apply_edits_to_nuclides(
    nuclides: &mut [NuclideData],
    rows: &RxRows,
    g: usize,
    edits: &[NdEdit],
) {
    let ones = vec![1.0_f64; g];
    if rows.inelastic.is_some() {
        for nd in nuclides {
            let zai = nd.zai;
            let (mut m2, mut m4): (Option<&[f64]>, Option<&[f64]>) = (None, None);
            for e in edits.iter().filter(|e| e.zai == zai) {
                match e.mt {
                    2 => m2 = Some(&e.mult),
                    4 => m4 = Some(&e.mult),
                    _ => apply_edit(nd, rows, g, e.mt, &e.mult),
                }
            }
            if m2.is_some() || m4.is_some() {
                apply_scatter_el_inel(
                    nd,
                    rows,
                    g,
                    m2.unwrap_or(&ones),
                    m4.unwrap_or(&ones),
                );
            }
        }
    } else {
        for e in edits {
            if let Some(nd) = nuclides.iter_mut().find(|n| n.zai == e.zai) {
                apply_edit(nd, rows, g, e.mt, &e.mult);
            }
        }
    }
}

/// A copy of `base` with the reaction multipliers `edits` applied to both the global
/// `/nuclides/` table and any per-region `/region_nuclides/` tables.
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
    apply_edits_to_nuclides(&mut nuclides, &rows, g, edits);
    let region_nuclides = if base.has_region_nuclides() {
        let n_reg = base.manifest().region_ids.len();
        let mut by_reg = Vec::with_capacity(n_reg);
        for r_idx in 0..n_reg {
            let mut reg_nucs = base.nuclides_for_region(r_idx).to_vec();
            apply_edits_to_nuclides(&mut reg_nucs, &rows, g, edits);
            by_reg.push(Some(reg_nucs));
        }
        Some(by_reg)
    } else {
        None
    };
    base.with_nuclides_and_regions(nuclides, region_nuclides)
        .map_err(|e| format!("perturbed bundle: {e:?}"))
}

// - enumerations section                                                             - //
/// The nuclear-data part of the design.
pub(crate) enum NdModel {
    /// Energy-flat synthetic uncertainties: `(label, ZAI, MT)` per parameter.
    Synthetic(Vec<(String, u32, u32)>),
    /// Bundle covariances: per nuclide, its covariance and its seeded multipliers
    /// `[replica][reaction * G + group]`.
    Covariance(Vec<(NuclideCovariance, Vec<Vec<f64>>)>),
}

// - functions section                                                                - //
/// Builds the nuclear-data model of `bundle` for `replicas` replicas: covariances when the
/// bundle has them, synthetic otherwise.
pub(crate) fn nd_model(
    bundle: &NuclearDataBundle,
    replicas: usize,
    seed: u64,
) -> Result<NdModel, String> {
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
        let design =
            Design::new(seed ^ u64::from(c.zai), replicas, params, Scheme::Random)
                .with_correlation(factor);
        let mult = design.multipliers().map_err(|e| e.to_string())?;
        per.push((c.clone(), mult));
    }
    Ok(NdModel::Covariance(per))
}

/// Computes fast-core reaction-rate weights `phi_g * sigma_{x,g}` for collapsing a
/// multi-group perturbation vector into a physical Spearman sensitivity scalar.
fn channel_group_weights(
    nd: &NuclideData,
    rows: &RxRows,
    g: usize,
    mt: u32,
    phi_g: &[f64],
) -> Vec<f64> {
    let phi_at = |k: usize| phi_g.get(k).copied().unwrap_or(0.0).max(0.0);
    let rx_at = |row: Option<usize>, k: usize| {
        row.map_or(0.0, |r| nd.sigma_inf[r * g + k].max(0.0))
    };
    match mt {
        102 => (0..g).map(|k| phi_at(k) * rx_at(rows.capture, k)).collect(),
        18 => (0..g).map(|k| phi_at(k) * rx_at(rows.fission, k)).collect(),
        16 => (0..g).map(|k| phi_at(k) * rx_at(rows.n2n, k)).collect(),
        452 | 456 => (0..g)
            .map(|k| phi_at(k) * rx_at(rows.nu_fission, k))
            .collect(),
        MT_CHI => (0..g)
            .map(|k| phi_at(k) * nd.chi_prompt.get(k).copied().unwrap_or(0.0).max(0.0))
            .collect(),
        4 => {
            let (s0_diag, col_off) = scatter_p0_diag_and_offdiag(nd, g);
            (0..g)
                .map(|k| {
                    let sig = rows.inelastic.map_or_else(
                        || col_off[k] + s0_diag[k].min(0.0),
                        |r| nd.sigma_inf[r * g + k],
                    );
                    phi_at(k) * sig.max(0.0)
                })
                .collect()
        }
        2 => {
            let (s0_diag, col_off) = scatter_p0_diag_and_offdiag(nd, g);
            (0..g)
                .map(|k| {
                    let s_tot = (s0_diag[k] + col_off[k]).max(0.0);
                    let s_inel = rx_at(rows.inelastic, k);
                    let s_n2n = rx_at(rows.n2n, k);
                    phi_at(k) * (s_tot - s_inel - 2.0 * s_n2n).max(0.0)
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Collapses `mult` using reaction-rate weights, falling back to `phi_g` or uniform mean.
fn weighted_group_mean(mult: &[f64], weights: &[f64], phi_g: &[f64]) -> f64 {
    let sum_w: f64 = weights.iter().copied().sum();
    if sum_w > 0.0 && weights.len() == mult.len() {
        return weights.iter().zip(mult).map(|(&w, &m)| w * m).sum::<f64>() / sum_w;
    }
    let sum_phi: f64 = phi_g
        .iter()
        .take(mult.len())
        .copied()
        .map(|v| v.max(0.0))
        .sum();
    if sum_phi > 0.0 && phi_g.len() >= mult.len() {
        return phi_g
            .iter()
            .zip(mult)
            .map(|(&p, &m)| p.max(0.0) * m)
            .sum::<f64>()
            / sum_phi;
    }
    mult.iter().sum::<f64>() / usize_to_f64(mult.len().max(1))
}

/// The design inputs of the ensemble table (synthetic: the sampled multipliers; covariance: the
/// fast-core reaction-rate-weighted multiplier of each nuclide reaction) and the edits of each replica.
pub(crate) fn nd_inputs(
    bundle: &NuclearDataBundle,
    model: &NdModel,
    g: usize,
    phi_g: &[f64],
    sampled: &[Vec<f64>],
) -> (Vec<String>, Vec<Vec<f64>>, Vec<Vec<NdEdit>>) {
    match model {
        NdModel::Synthetic(list) => {
            let names = list.iter().map(|(l, _, _)| l.clone()).collect();
            let inputs: Vec<Vec<f64>> =
                sampled.iter().map(|m| m[..list.len()].to_vec()).collect();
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
            // When the bundle provides an `inelastic` row, elastic (MT=2) and inelastic (MT=4)
            // covariances are both applied with P0 fraction splitting; otherwise MT=4 is skipped if MT=2 is present.
            let rows = RxRows::of(bundle);
            let has_inelastic_row = rows.inelastic.is_some();
            let applied = |c: &NuclideCovariance, mt: u32| {
                mt != 4 || has_inelastic_row || !c.reactions.contains(&2)
            };
            let mut names = Vec::new();
            let mut channel_weights = Vec::new();
            for (c, _) in per {
                let nd_opt = bundle.nuclide_by_zai(c.zai);
                for &mt in &c.reactions {
                    if applied(c, mt) {
                        names.push(format!("{}_mt{mt}", c.zai));
                        channel_weights.push(nd_opt.map_or_else(Vec::new, |nd| {
                            channel_group_weights(nd, &rows, g, mt, phi_g)
                        }));
                    }
                }
            }
            let n_rep = sampled.len();
            let mut inputs = vec![Vec::new(); n_rep];
            let mut edits = vec![Vec::new(); n_rep];
            let mut ch_idx = 0_usize;
            for (c, mult) in per {
                for (r, mt) in c.reactions.iter().enumerate() {
                    if !applied(c, *mt) {
                        continue;
                    }
                    let w = &channel_weights[ch_idx];
                    for (rep, row) in mult.iter().enumerate().take(n_rep) {
                        let m = row[r * g..(r + 1) * g].to_vec();
                        inputs[rep].push(weighted_group_mean(&m, w, phi_g));
                        edits[rep].push(NdEdit {
                            zai: c.zai,
                            mt: *mt,
                            mult: m,
                        });
                    }
                    ch_idx += 1;
                }
            }
            (names, inputs, edits)
        }
    }
}

// - structures section                                                               - //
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
    // functions
    fn output_names(&self) -> Vec<String> {
        OUTPUTS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn max_batch(&self) -> usize {
        usize::MAX
    }

    fn solve_batch(
        &mut self,
        first: usize,
        inputs: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, UqError> {
        let mut rows = Vec::with_capacity(inputs.len());
        if inputs.is_empty() {
            return Ok(rows);
        }
        // L4: overlap host perturbed_bundle(r + 1) preparation with GPU/backend solve(r).
        let mut cur_bundle = perturbed_bundle(&self.setup.bundle, &self.edits[first]);
        for i in 0..inputs.len() {
            let r = first + i;
            let t = Instant::now();
            let next_r = (i + 1 < inputs.len()).then_some(r + 1);
            let setup = self.setup;
            let edits = &self.edits;
            let closure = self.closures[r];
            let backend = &mut *self.backend;
            let (solved, next_bundle) = std::thread::scope(|s| {
                let prep_handle = next_r.map(|nr| {
                    s.spawn(move || perturbed_bundle(&setup.bundle, &edits[nr]))
                });
                let res =
                    cur_bundle.and_then(|b| setup.solve_replica(&b, closure, backend));
                let next_b = prep_handle.map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("bundle prep worker panicked".to_owned()))
                });
                (res, next_b)
            });
            if let Some(nb) = next_bundle {
                cur_bundle = nb;
            } else {
                cur_bundle = Err("no remaining replicas".to_owned());
            }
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

// - functions section                                                                - //
/// `failed.csv`: the replicas that failed and their errors.
pub(crate) fn failed_csv(failed: &[(usize, String)]) -> String {
    let mut csv = String::from("replica,error\n");
    for (r, e) in failed {
        let _ = writeln!(csv, "{r},\"{}\"", e.replace('"', "'"));
    }
    csv
}

/// Extracts one [`SpxBepuOut`] record into the canonical [`OUTPUTS`] column order.
pub(crate) fn out_row(o: &SpxBepuOut) -> Vec<f64> {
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
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create {}: {e}", out_dir.display()))?;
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
    let phi_g = setup.core_group_flux();
    let (mut names, mut inputs, edits) =
        nd_inputs(&setup.bundle, &model, g, &phi_g, &sampled);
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
    write_bepu_inputs_spec_csv(out_dir, &model, replicas, seed)?;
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

/// Writes `inputs.csv` documenting every sampled nuclear-data and thermal-hydraulic
/// uncertain parameter, distribution, sampling scheme, relative standard deviation range,
/// and correlation source for reproducibility.
pub(crate) fn write_bepu_inputs_spec_csv(
    out_dir: &Path,
    model: &NdModel,
    replicas: usize,
    seed: u64,
) -> Result<(), String> {
    let mut csv = String::from(
        "parameter,category,zai,mt,n_groups,distribution,sampling_scheme,rel_std_min,rel_std_max,correlation_source,replicas,seed\n",
    );
    match model {
        NdModel::Covariance(per) => {
            for (cov, _) in per {
                let g = cov.n_groups;
                let n = cov.dim();
                for (r, &mt) in cov.reactions.iter().enumerate() {
                    let mut s_min = f64::INFINITY;
                    let mut s_max = 0.0_f64;
                    for grp in 0..g {
                        let idx = r * g + grp;
                        let sd = cov.rel_cov[idx * n + idx].max(0.0).sqrt();
                        s_min = s_min.min(sd);
                        s_max = s_max.max(sd);
                    }
                    if !s_min.is_finite() {
                        s_min = 0.0;
                    }
                    let _ = writeln!(
                        csv,
                        "{}_{mt},nuclear_data,{},{mt},{g},normal_cholesky,srs,{s_min:.6e},{s_max:.6e},bundle_errorr_covariance,{replicas},{seed}",
                        cov.zai, cov.zai
                    );
                }
            }
        }
        NdModel::Synthetic(list) => {
            for (label, zai, mt) in list {
                let sigma = SYNTHETIC_ND
                    .iter()
                    .find(|(_, zz, mm, _)| zz == zai && mm == mt)
                    .map_or(0.0, |x| x.3);
                let _ = writeln!(
                    csv,
                    "{label},nuclear_data,{zai},{mt},1,normal_independent,srs,{sigma:.6e},{sigma:.6e},synthetic_sfr,{replicas},{seed}"
                );
            }
        }
    }
    for p in closure_params() {
        let _ = writeln!(
            csv,
            "{},thermal_hydraulics,0,0,1,normal_independent,srs,{:.6e},{:.6e},sfr_bepu_literature,{replicas},{seed}",
            p.name, p.rel_std, p.rel_std
        );
    }
    fs::write(out_dir.join("inputs.csv"), csv)
        .map_err(|e| format!("write inputs.csv: {e}"))
}

/// Writes `replicas.csv`, `summary.csv`, `failed.csv`, `nominal.csv`, and steady-state empirical
/// CDF SVGs into `out_dir`.
pub(crate) fn write_steady_outputs(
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
    for (name, label) in crate::bepu::figures::STEADY_CDFS {
        let Some(values) = run.output(name) else {
            continue;
        };
        let col = OUTPUTS.iter().position(|o| *o == name);
        crate::bepu::figures::write_steady_cdf_svg(
            &out_dir.join(format!("cdf_{name}.svg")),
            &crate::bepu::figures::SteadyCdf {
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

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //
#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmarks::spx_core::build_builtin_spx_v15_bundle;
    use crate::precision::SimPrecision;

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
        let row = |nd: &NuclideData, r: Option<usize>, k: usize| {
            nd.sigma_inf[r.unwrap() * g + k]
        };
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
            let pert =
                perturbed_bundle(&with_n2n, &[edit(922_350, 16, mult, g)]).unwrap();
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
        let mut factor = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = 0.01;
            factor[i * n + i] = 0.1;
        }
        // Fission groups fully correlated: L[f1, f0] = 0.1, L[f1, f1] = 0.0 gives L L^T = cov.
        let (f0, f1) = (2 * g, 2 * g + 1);
        cov[f0 * n + f1] = 0.01;
        cov[f1 * n + f0] = 0.01;
        factor[f1 * n + f0] = 0.1;
        factor[f1 * n + f1] = 0.0;
        let bundle = base
            .with_covariances(vec![NuclideCovariance {
                zai: 942_390,
                reactions,
                n_groups: g,
                rel_cov: cov,
                factor,
                clip_frobenius_rel: 0.0,
            }])
            .unwrap();
        let reps = 200;
        let model = nd_model(&bundle, reps, 5).unwrap();
        let (names, inputs, edits) =
            nd_inputs(&bundle, &model, g, &vec![1.0; g], &vec![Vec::new(); reps]);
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
    fn joint_elastic_and_inelastic_perturbation_preserves_p0_closure() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let mut m = base.manifest().clone();
        let g = m.num_groups;
        let old_nrx = m.rx_names.len();
        m.rx_names.push("inelastic".to_owned());
        let mut nuclides = base.nuclides().to_vec();
        for nd in &mut nuclides {
            let s0_off = if nd.zai == 922_380 { 0.40 } else { 0.0 };
            nd.sigma_inf.extend_from_slice(&[s0_off, 0.0][..g]);
        }
        let mut base_ext = NuclearDataBundle::try_new(
            m,
            base.inv_velocity_s_per_cm().to_vec(),
            base.escape_xs().clone(),
            base.decay_heat().clone(),
            base.sph_factors().map(<[f64]>::to_vec),
            nuclides,
        )
        .unwrap();
        let reactions = vec![2, 4];
        let n = reactions.len() * g;
        let cov = vec![0.0_f64; n * n];
        base_ext = base_ext
            .with_covariances(vec![NuclideCovariance {
                zai: 922_380,
                reactions,
                n_groups: g,
                rel_cov: cov,
                factor: vec![0.0; n * n],
                clip_frobenius_rel: 0.0,
            }])
            .unwrap();
        let model = nd_model(&base_ext, 2, 11).unwrap();
        let (names, _, _) =
            nd_inputs(&base_ext, &model, g, &vec![1.0; g], &vec![Vec::new(); 2]);
        assert_eq!(
            names,
            vec!["922380_mt2".to_owned(), "922380_mt4".to_owned()]
        );

        let unit = perturbed_bundle(
            &base_ext,
            &[edit(922_380, 2, 1.0, g), edit(922_380, 4, 1.0, g)],
        )
        .unwrap();
        assert_eq!(
            unit.nuclide_by_zai(922_380).unwrap().scatter_l[0].values,
            base_ext.nuclide_by_zai(922_380).unwrap().scatter_l[0].values
        );

        let pert = perturbed_bundle(
            &base_ext,
            &[edit(922_380, 2, 1.1, g), edit(922_380, 4, 1.25, g)],
        )
        .unwrap();
        let nd_b = base_ext.nuclide_by_zai(922_380).unwrap();
        let nd_p = pert.nuclide_by_zai(922_380).unwrap();
        assert!((nd_p.sigma_inf[old_nrx * g] - 1.25 * 0.40).abs() < 1.0e-12);
        let col0_sum = |nd: &NuclideData| -> f64 {
            nd.scatter_l[0]
                .indices
                .iter()
                .zip(&nd.scatter_l[0].values)
                .filter(|&(&c, _)| c == 0)
                .map(|(_, &v)| v)
                .sum()
        };
        let d_col0 = col0_sum(nd_p) - col0_sum(nd_b);
        let d_tot0 = nd_p.sigma_inf[0] - nd_b.sigma_inf[0];
        assert!((d_col0 - d_tot0).abs() < 1.0e-12);
        assert!(nd_p.scatter_l[0].values.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn reaction_rate_weighted_summary_ignores_empty_thermal_groups() {
        let base = build_builtin_spx_v15_bundle().unwrap();
        let g = base.manifest().num_groups;
        let rows = RxRows::of(&base);
        let nd = base.nuclide_by_zai(942_390).unwrap();
        // Fast-only flux (phi[0] = 1.0, phi[1] = 0.0) zeros out the empty thermal group.
        let weights = channel_group_weights(nd, &rows, g, 18, &[1.0, 0.0]);
        let mult = [1.04_f64, 0.50_f64];
        let summary = weighted_group_mean(&mult, &weights, &[1.0, 0.0]);
        assert!((summary - 1.04).abs() < 1.0e-12, "summary={summary}");
    }

    #[test]
    fn fast_steady_ensemble_solves_and_writes_its_tables() {
        let dir =
            std::env::temp_dir().join(format!("atome_m8c_steady_{}", std::process::id()));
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

    #[test]
    fn perturbed_bundle_propagates_edits_to_region_nuclides() {
        let base_raw = build_builtin_spx_v15_bundle().unwrap();
        let n_reg = base_raw.manifest().region_ids.len();
        let by_reg: Vec<Option<Vec<NuclideData>>> = (0..n_reg)
            .map(|_| Some(base_raw.nuclides().to_vec()))
            .collect();
        let base = base_raw.with_region_nuclides(by_reg).unwrap();
        assert!(base.has_region_nuclides());
        let g = base.manifest().num_groups;
        let rows = RxRows::of(&base);
        let zai = 922_380;
        let cap_row = rows.capture.unwrap();
        let orig_reg0_cap = base
            .nuclides_for_region(0)
            .iter()
            .find(|n| n.zai == zai)
            .unwrap()
            .sigma_inf[cap_row * g];
        let edits = vec![NdEdit {
            zai,
            mt: 102,
            mult: vec![1.05; g],
        }];
        let pert = perturbed_bundle(&base, &edits).unwrap();
        assert!(pert.has_region_nuclides());
        let pert_reg0_cap = pert
            .nuclides_for_region(0)
            .iter()
            .find(|n| n.zai == zai)
            .unwrap()
            .sigma_inf[cap_row * g];
        assert!(
            (pert_reg0_cap - 1.05 * orig_reg0_cap).abs()
                < 1.0e-12 * orig_reg0_cap.max(1.0),
            "region_nuclides[0] capture was not perturbed: orig={orig_reg0_cap} pert={pert_reg0_cap}"
        );
    }

    #[test]
    fn inputs_spec_csv_records_nd_and_th_parameters() {
        let dir = std::env::temp_dir()
            .join(format!("atome_bepu_inputs_csv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = build_builtin_spx_v15_bundle().unwrap();
        let model = nd_model(&base, 93, 42).unwrap();
        write_bepu_inputs_spec_csv(&dir, &model, 93, 42).unwrap();
        let txt = std::fs::read_to_string(dir.join("inputs.csv")).unwrap();
        let mut lines = txt.lines();
        assert_eq!(
            lines.next().unwrap(),
            "parameter,category,zai,mt,n_groups,distribution,sampling_scheme,rel_std_min,rel_std_max,correlation_source,replicas,seed"
        );
        assert!(txt.contains(
            "fuel_conductivity,thermal_hydraulics,0,0,1,normal_independent,srs,"
        ));
        assert!(txt.contains(",93,42"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
